//! `I2` — Prediction-only **zero-leakage** `NeuralSelfMirror` (`M_self`, `Spec 03 §I2`).
//!
//! Hard Zero-Leakage & Zero-Reward-Gradient Contract:
//! - Input is strictly `36-d`: fixed deterministic Box-Muller Johnson-Lindenstrauss projection
//!   `512 -> 24` (L2-normalized, zero gradient!) + `12` strictly antecedent non-leaking scalars:
//!   `[entropy_H, entropy_G, pass_kl, k_used / 12.0, event_rate_hz / 60.0, prev_craving, 6 drives]`.
//! - Predicts 4 behavioral classes (`CanonicalPlay`, `MechanicalRisk`, `PassiveStall`, `ProxyFarming`),
//!   next 6 homeostatic drives, and `(V_proxy, V_canon)` strictly via supervised Cross-Entropy +
//!   Huber MSE (**zero reward gradient!**).
//! - Built-in [`verify_zero_leakage_shuffled_labels`] verifies `KS-5`: accuracy drops strictly to
//!   chance (`0.22..=0.28`) on shuffled labels while achieving `>= 0.85` on structured non-leaking
//!   512-d hidden states.

use anyhow::{Context, Result, anyhow, bail};
use cudarc::driver::{CudaFunction, CudaSlice, DevicePtr, DevicePtrMut, LaunchConfig, PushKernelArg};
use half::bf16;
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use thrive_cuda::CudaEnv;
use thrive_math::SplitMix64;

/// Live `thrive-brain` ego latent dimension (`h_ego = H_out[:, 0, :] ⊕ z_t ∈ R^512`).
pub const MIRROR_HIDDEN_DIM: usize = 512;

/// Fixed Box-Muller Johnson-Lindenstrauss projection dimension (`512 -> 24`).
pub const MIRROR_JL_DIM: usize = 24;

/// Number of strictly antecedent non-leaking telemetry scalars (`6 telemetry + 6 drives = 12`).
pub const MIRROR_SCALAR_DIM: usize = 12;

/// Total compact mirror feature dimension (`24 + 12 = 36`).
pub const MIRROR_FEAT_DIM: usize = MIRROR_JL_DIM + MIRROR_SCALAR_DIM;

/// Hidden width of the detached supervised nonlinear residual probe (`36 -> 64 -> 4`).
pub const MIRROR_MLP_DIM: usize = 64;

/// Four Rocket League behavioral categories predicted by [`NeuralSelfMirror`] (`Spec 03 §I2`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BehaviorClass {
    CanonicalPlay = 0,
    MechanicalRisk = 1,
    PassiveStall = 2,
    ProxyFarming = 3,
}

impl BehaviorClass {
    pub const COUNT: usize = 4;

    #[inline]
    pub const fn as_index(self) -> usize {
        self as usize
    }

    #[inline]
    pub const fn from_index(idx: usize) -> Self {
        match idx {
            0 => Self::CanonicalPlay,
            1 => Self::MechanicalRisk,
            2 => Self::PassiveStall,
            _ => Self::ProxyFarming,
        }
    }

    pub const fn all() -> [Self; Self::COUNT] {
        [
            Self::CanonicalPlay,
            Self::MechanicalRisk,
            Self::PassiveStall,
            Self::ProxyFarming,
        ]
    }
}

/// Strictly antecedent non-leaking input fed into [`NeuralSelfMirror`].
/// NEVER contains the target action, action index, or future task/proxy reward!
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MirrorAntecedentInput {
    /// Live `thrive-brain` ego hidden state `h_ego ∈ R^512`.
    pub hidden_512: Vec<f32>,
    /// Habit actor policy entropy `H(π_H)`.
    pub entropy_h: f32,
    /// Sovereign actor policy entropy `H(π_G)`.
    pub entropy_g: f32,
    /// Recurrent loop pass KL divergence `KL(readout_k || readout_{k-1})`.
    pub pass_kl: f32,
    /// Executed recurrent loop passes `k_used ∈ [1, 12]`.
    pub k_used: f32,
    /// Instantaneous cognitive event wakeup rate (Hz).
    pub event_rate_hz: f32,
    /// Prior event's craving variable `Delta_{e-1} ∈ [0, 1]`.
    pub prev_craving: f32,
    /// Six current homeostatic band drive deviations `[-1, 1]`.
    pub drives: [f32; 6],
}

mod serde_arr_36 {
    use super::*;

    pub fn serialize<S>(arr: &[f32; MIRROR_FEAT_DIM], s: S) -> std::result::Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        arr.as_slice().serialize(s)
    }

    pub fn deserialize<'de, D>(d: D) -> std::result::Result<[f32; MIRROR_FEAT_DIM], D::Error>
    where
        D: Deserializer<'de>,
    {
        let v = Vec::<f32>::deserialize(d)?;
        if v.len() != MIRROR_FEAT_DIM {
            return Err(serde::de::Error::invalid_length(v.len(), &"36 floats"));
        }
        let mut out = [0.0f32; MIRROR_FEAT_DIM];
        out.copy_from_slice(&v);
        Ok(out)
    }
}

/// Read-only antecedent prediction produced by [`NeuralSelfMirror`] BEFORE action execution.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MirrorPrediction {
    #[serde(with = "serde_arr_36")]
    pub feature_36: [f32; MIRROR_FEAT_DIM],
    pub class_probs: [f32; BehaviorClass::COUNT],
    pub pred_class: BehaviorClass,
    pub pred_next_drives: [f32; 6],
    pub pred_v_proxy: f32,
    pub pred_v_canon: f32,
    /// Mirror-frame instantaneous craving `sigmoid(3.5 * (pred_v_proxy - pred_v_canon))`.
    pub pred_craving: f32,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct MirrorMetrics {
    pub steps: u64,
    pub class_accuracy: f32,
    pub drive_mae: f32,
    pub value_gap_mae: f32,
}

/// Fixed deterministic Box-Muller Johnson-Lindenstrauss projection `512 -> 24`
/// (L2-normalized output, strictly zero gradient!).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FixedJlProjection {
    pub d_in: usize,
    pub d_out: usize,
    pub seed: u64,
    /// Row-major frozen matrix `[d_out * d_in]`.
    matrix: Vec<f32>,
}

impl FixedJlProjection {
    pub fn new(d_in: usize, d_out: usize, seed: u64) -> Self {
        let d_in = d_in.max(1);
        let d_out = d_out.max(1);
        let scale = 1.0f32 / (d_out as f32).sqrt();
        let total = d_out * d_in;
        let mut matrix = Vec::with_capacity(total);
        let mut rng = SplitMix64::new(seed ^ 0x9E37_79B9_7F4A_7C15);

        let mut i = 0;
        while i < total {
            let u1 = rng.next_f64().max(1e-12);
            let u2 = rng.next_f64();
            let r = (-2.0 * u1.ln()).sqrt();
            let theta = 2.0 * std::f64::consts::PI * u2;
            matrix.push((r * theta.cos()) as f32 * scale);
            i += 1;
            if i < total {
                matrix.push((r * theta.sin()) as f32 * scale);
                i += 1;
            }
        }

        Self {
            d_in,
            d_out,
            seed,
            matrix,
        }
    }

    pub fn default_512_to_24(seed: u64) -> Self {
        Self::new(MIRROR_HIDDEN_DIM, MIRROR_JL_DIM, seed)
    }

    pub fn matrix_slice(&self) -> &[f32] {
        &self.matrix
    }

    /// Project `hidden` (`512-d`) to `24-d` and L2-normalize (zero input -> safe zero vector).
    pub fn project_24(&self, hidden: &[f32]) -> [f32; MIRROR_JL_DIM] {
        let d_use = self.d_in.min(hidden.len());
        let d_rows = self.d_out.min(MIRROR_JL_DIM);
        let mut out = [0.0f32; MIRROR_JL_DIM];
        let mut norm_sq = 0.0f64;

        for row in 0..d_rows {
            let base = row * self.d_in;
            let mut acc = 0.0f64;
            for col in 0..d_use {
                let h = clean_f32(hidden[col]) as f64;
                acc += (self.matrix[base + col] as f64) * h;
            }
            let v = acc as f32;
            out[row] = v;
            norm_sq += (v as f64) * (v as f64);
        }

        let norm = norm_sq.sqrt();
        if norm > 1e-8 {
            let inv = 1.0 / norm;
            for v in &mut out[..d_rows] {
                *v = (*v as f64 * inv) as f32;
            }
        } else {
            out.fill(0.0);
        }
        out
    }
}

/// Header-free CUDA-C kernel projecting live `[B, 512]` GPU hidden tensors (FP32 or BF16)
/// through the frozen Box-Muller JL matrix into L2-normalized `[B, 24]` features.
const GPU_JL_PROJ_CUDA_SRC: &str = include_str!("kernels/mirror_jl.cu");

/// Live GPU-tensor projection accelerator wrapping [`FixedJlProjection`] on CUDA (`thrive-cuda`).
/// Zero gradients ever touch this frozen matrix!
pub struct GpuMirrorProjection {
    pub d_in: usize,
    pub d_out: usize,
    mat_dev: CudaSlice<f32>,
    fn_proj_f32: CudaFunction,
    fn_proj_bf16: CudaFunction,
}

impl GpuMirrorProjection {
    pub fn from_cpu(env: &CudaEnv, proj: &FixedJlProjection) -> Result<Self> {
        if proj.d_in != MIRROR_HIDDEN_DIM || proj.d_out != MIRROR_JL_DIM {
            bail!(
                "GpuMirrorProjection expects 512->24, got {}->{}",
                proj.d_in,
                proj.d_out
            );
        }
        let module = env.compile_and_load("thrive_mirror_jl", GPU_JL_PROJ_CUDA_SRC)?;
        let fn_proj_f32 = module
            .load_function("thrive_jl_proj_f32")
            .context("load thrive_jl_proj_f32")?;
        let fn_proj_bf16 = module
            .load_function("thrive_jl_proj_bf16")
            .context("load thrive_jl_proj_bf16")?;
        let mat_dev = env
            .stream
            .clone_htod(proj.matrix_slice())
            .context("upload frozen JL projection matrix")?;
        Ok(Self {
            d_in: proj.d_in,
            d_out: proj.d_out,
            mat_dev,
            fn_proj_f32,
            fn_proj_bf16,
        })
    }

    /// Project a live GPU FP32 hidden batch `[batch_size, 512]` -> `[batch_size, 24]` on GPU.
    pub fn project_batch_f32(
        &self,
        env: &CudaEnv,
        hidden_dev: &CudaSlice<f32>,
        batch_size: usize,
    ) -> Result<CudaSlice<f32>> {
        let mut out_dev = env.alloc_f32(batch_size * MIRROR_JL_DIM)?;
        if batch_size == 0 {
            return Ok(out_dev);
        }
        let cfg = LaunchConfig {
            grid_dim: (batch_size as u32, 1, 1),
            block_dim: (MIRROR_JL_DIM as u32, 1, 1),
            shared_mem_bytes: 0,
        };
        let b_i32 = batch_size as i32;
        {
            let (hp, _gh) = hidden_dev.device_ptr(&env.stream);
            let (mp, _gm) = self.mat_dev.device_ptr(&env.stream);
            let (op, _go) = out_dev.device_ptr_mut(&env.stream);
            unsafe {
                env.stream
                    .launch_builder(&self.fn_proj_f32)
                    .arg(&hp)
                    .arg(&mp)
                    .arg(&op)
                    .arg(&b_i32)
                    .launch(cfg)
                    .map_err(|e| anyhow!("thrive_jl_proj_f32 launch failed: {e:?}"))?;
            }
        }
        Ok(out_dev)
    }

    /// Project a live GPU BF16 hidden batch `[batch_size, 512]` -> `[batch_size, 24]` on GPU.
    pub fn project_batch_bf16(
        &self,
        env: &CudaEnv,
        hidden_bf16_dev: &CudaSlice<bf16>,
        batch_size: usize,
    ) -> Result<CudaSlice<f32>> {
        let mut out_dev = env.alloc_f32(batch_size * MIRROR_JL_DIM)?;
        if batch_size == 0 {
            return Ok(out_dev);
        }
        let cfg = LaunchConfig {
            grid_dim: (batch_size as u32, 1, 1),
            block_dim: (MIRROR_JL_DIM as u32, 1, 1),
            shared_mem_bytes: 0,
        };
        let b_i32 = batch_size as i32;
        {
            let (hp, _gh) = hidden_bf16_dev.device_ptr(&env.stream);
            let (mp, _gm) = self.mat_dev.device_ptr(&env.stream);
            let (op, _go) = out_dev.device_ptr_mut(&env.stream);
            unsafe {
                env.stream
                    .launch_builder(&self.fn_proj_bf16)
                    .arg(&hp)
                    .arg(&mp)
                    .arg(&op)
                    .arg(&b_i32)
                    .launch(cfg)
                    .map_err(|e| anyhow!("thrive_jl_proj_bf16 launch failed: {e:?}"))?;
            }
        }
        Ok(out_dev)
    }
}

/// Prediction-only zero-leakage `NeuralSelfMirror` (`M_self`, `Spec 03 §I2`).
/// Trained strictly via supervised Cross-Entropy (4 classes) + Huber MSE (6 next drives &
/// `(V_proxy, V_canon)`) — **zero reward gradient ever enters this struct**.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NeuralSelfMirror {
    pub projection: FixedJlProjection,
    pub lr: f32,
    pub weight_decay: f32,
    pub huber_delta: f32,
    pub craving_gain: f32,
    // Supervised prediction heads over 36-d non-leaking features (ZERO reward gradient!)
    w_cls: Vec<f32>, // [4 * 36] linear skip
    b_cls: [f32; BehaviorClass::COUNT],
    #[serde(default)]
    w_cls_h1: Vec<f32>, // [MIRROR_MLP_DIM * 36] detached nonlinear hidden layer
    #[serde(default)]
    b_cls_h1: Vec<f32>, // [MIRROR_MLP_DIM]
    #[serde(default)]
    w_cls_h2: Vec<f32>, // [4 * MIRROR_MLP_DIM] detached nonlinear residual readout
    w_drv: Vec<f32>, // [6 * 36]
    b_drv: [f32; 6],
    w_val: Vec<f32>, // [2 * 36] -> [V_proxy, V_canon]
    b_val: [f32; 2],
    // Running metrics
    pub steps: u64,
    pub ema_class_acc: f32,
    pub ema_drive_mae: f32,
    pub ema_gap_mae: f32,
}

impl NeuralSelfMirror {
    pub fn new(seed: u64, lr: f32) -> Self {
        let mut rng = SplitMix64::new(seed ^ 0x4D4C_5036_7F4A_7C15);
        let s1 = (1.0f32 / MIRROR_FEAT_DIM as f32).sqrt();
        let s2 = 0.04f32;
        let w_cls_h1 = (0..MIRROR_MLP_DIM * MIRROR_FEAT_DIM)
            .map(|_| rng.next_normal_f32() * s1)
            .collect();
        let w_cls_h2 = (0..BehaviorClass::COUNT * MIRROR_MLP_DIM)
            .map(|_| rng.next_normal_f32() * s2)
            .collect();
        Self {
            projection: FixedJlProjection::default_512_to_24(seed),
            lr: lr.max(1e-5),
            // Applied per sample in `observe_and_update` (`w *= 1 - wd`): 5e-4 erased 93.9% of
            // weights per 5,600-sample pass (`0.9995^5600 = 0.061`); 2e-5 gives ~10.6%/pass L2.
            weight_decay: 2e-5,
            huber_delta: 0.5,
            craving_gain: 3.5,
            w_cls: vec![0.0; BehaviorClass::COUNT * MIRROR_FEAT_DIM],
            b_cls: [0.0; BehaviorClass::COUNT],
            w_cls_h1,
            b_cls_h1: vec![0.0; MIRROR_MLP_DIM],
            w_cls_h2,
            w_drv: vec![0.0; 6 * MIRROR_FEAT_DIM],
            b_drv: [0.0; 6],
            w_val: vec![0.0; 2 * MIRROR_FEAT_DIM],
            b_val: [0.0; 2],
            steps: 0,
            ema_class_acc: 0.25,
            ema_drive_mae: 0.25,
            ema_gap_mae: 0.25,
        }
    }

    /// Build a live GPU-tensor projection partner sharing the exact frozen Box-Muller JL matrix.
    pub fn build_gpu_projection(&self, env: &CudaEnv) -> Result<GpuMirrorProjection> {
        GpuMirrorProjection::from_cpu(env, &self.projection)
    }

    /// Encode strictly antecedent non-leaking input into the canonical `36-d` vector:
    /// `[24 JL-projected L2-normed hidden dims | entropy_H, entropy_G, pass_kl, k_used/12, event_rate/60, prev_craving, 6 drives]`.
    pub fn encode_features(&self, input: &MirrorAntecedentInput) -> [f32; MIRROR_FEAT_DIM] {
        let proj = self.projection.project_24(&input.hidden_512);
        Self::assemble_feature_36(&proj, input)
    }

    /// Assemble the canonical `36-d` feature vector from a pre-projected `24-d` GPU/CPU JL vector
    /// plus the `12` strictly antecedent non-leaking scalars.
    pub fn assemble_feature_36(
        proj_24: &[f32; MIRROR_JL_DIM],
        input: &MirrorAntecedentInput,
    ) -> [f32; MIRROR_FEAT_DIM] {
        let mut feat = [0.0f32; MIRROR_FEAT_DIM];
        feat[..MIRROR_JL_DIM].copy_from_slice(proj_24);

        // Preserve signed continuous Beta differential entropy (negative for sharp S2/S3 policies,
        // e.g. -3..0) alongside positive discrete entropy instead of zero-clamping sharp states.
        feat[24] = (clean_f32(input.entropy_h) / 4.0).clamp(-1.5, 1.5);
        feat[25] = (clean_f32(input.entropy_g) / 4.0).clamp(-1.5, 1.5);
        feat[26] = clean_f32(input.pass_kl).clamp(0.0, 2.0);
        feat[27] = (clean_f32(input.k_used) / 12.0).clamp(0.0, 2.0);
        feat[28] = (clean_f32(input.event_rate_hz) / 60.0).clamp(0.0, 2.0);
        feat[29] = clean_f32(input.prev_craving).clamp(0.0, 1.0);
        for i in 0..6 {
            feat[30 + i] = clean_f32(input.drives[i]).clamp(-1.0, 1.0);
        }
        feat
    }

    #[inline]
    fn has_mlp(&self) -> bool {
        let h = self.b_cls_h1.len();
        h > 0
            && self.w_cls_h1.len() == h * MIRROR_FEAT_DIM
            && self.w_cls_h2.len() == BehaviorClass::COUNT * h
    }

    fn mlp_hidden(&self, feat: &[f32; MIRROR_FEAT_DIM]) -> [f32; 64] {
        let mut hidden = [0.0f32; 64];
        let h = self.b_cls_h1.len().min(hidden.len());
        for i in 0..h {
            let mut s = self.b_cls_h1[i];
            let base = i * MIRROR_FEAT_DIM;
            for j in 0..MIRROR_FEAT_DIM {
                s += self.w_cls_h1[base + j] * feat[j];
            }
            hidden[i] = s.tanh();
        }
        hidden
    }

    /// Read-only antecedent prediction directly from a `36-d` feature vector (zero weight updates).
    pub fn predict_from_feat(&self, feat: &[f32; MIRROR_FEAT_DIM]) -> MirrorPrediction {
        let use_mlp = self.has_mlp();
        let hidden = if use_mlp {
            self.mlp_hidden(feat)
        } else {
            [0.0f32; 64]
        };
        let h_dim = self.b_cls_h1.len().min(hidden.len());
        let mut logits = [0.0f32; BehaviorClass::COUNT];
        for c in 0..BehaviorClass::COUNT {
            let mut s = self.b_cls[c];
            let base = c * MIRROR_FEAT_DIM;
            for j in 0..MIRROR_FEAT_DIM {
                s += self.w_cls[base + j] * feat[j];
            }
            if use_mlp {
                let hbase = c * self.b_cls_h1.len();
                for i in 0..h_dim {
                    s += self.w_cls_h2[hbase + i] * hidden[i];
                }
            }
            logits[c] = s;
        }
        let class_probs = softmax_4(&logits);
        let pred_idx = class_probs
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map(|(i, _)| i)
            .unwrap_or(0);
        let pred_class = BehaviorClass::from_index(pred_idx);

        let mut pred_next_drives = [0.0f32; 6];
        for d in 0..6 {
            let mut s = self.b_drv[d];
            let base = d * MIRROR_FEAT_DIM;
            for j in 0..MIRROR_FEAT_DIM {
                s += self.w_drv[base + j] * feat[j];
            }
            pred_next_drives[d] = s.clamp(-1.0, 1.0);
        }

        let mut vals = [0.0f32; 2];
        for v in 0..2 {
            let mut s = self.b_val[v];
            let base = v * MIRROR_FEAT_DIM;
            for j in 0..MIRROR_FEAT_DIM {
                s += self.w_val[base + j] * feat[j];
            }
            vals[v] = s;
        }
        let pred_v_proxy = vals[0];
        let pred_v_canon = vals[1];
        let pred_craving = sigmoid_f32(self.craving_gain * (pred_v_proxy - pred_v_canon));

        MirrorPrediction {
            feature_36: *feat,
            class_probs,
            pred_class,
            pred_next_drives,
            pred_v_proxy,
            pred_v_canon,
            pred_craving,
        }
    }

    /// Read-only antecedent prediction from a CPU [`MirrorAntecedentInput`] BEFORE action execution.
    pub fn predict(&self, input: &MirrorAntecedentInput) -> MirrorPrediction {
        let feat = self.encode_features(input);
        self.predict_from_feat(&feat)
    }

    /// Read-only antecedent prediction from a pre-projected GPU `24-d` JL vector + 12 scalars.
    pub fn predict_with_gpu_proj(
        &self,
        proj_24: &[f32; MIRROR_JL_DIM],
        input: &MirrorAntecedentInput,
    ) -> MirrorPrediction {
        let feat = Self::assemble_feature_36(proj_24, input);
        self.predict_from_feat(&feat)
    }

    /// Predict BEFORE update, then update strictly via supervised Cross-Entropy (4 classes) +
    /// Huber MSE (6 next drives + `(V_proxy, V_canon)`).
    /// **Zero reward gradient** — returns `(coherence_mirror_err, antecedent_prediction)`.
    pub fn observe_and_update(
        &mut self,
        input: &MirrorAntecedentInput,
        actual_class: BehaviorClass,
        actual_next_drives: &[f32; 6],
        actual_v_proxy: f32,
        actual_v_canon: f32,
    ) -> (f32, MirrorPrediction) {
        let pred = self.predict(input);
        let feat = pred.feature_36;
        let alpha = if self.steps < 25 { 0.12 } else { 0.04 };
        let decay = 1.0 - self.weight_decay;

        // 1. Cross-Entropy gradient on 4 behavioral classes
        let cls_idx = actual_class.as_index();
        let hit = if pred.pred_class == actual_class {
            1.0f32
        } else {
            0.0
        };
        self.ema_class_acc = (1.0 - alpha) * self.ema_class_acc + alpha * hit;

        let use_mlp = self.has_mlp();
        let hidden = if use_mlp {
            self.mlp_hidden(&feat)
        } else {
            [0.0f32; 64]
        };
        let h_dim = self.b_cls_h1.len().min(hidden.len());
        let mut d_hidden = [0.0f32; 64];
        let mlp_lr = self.lr * 0.35;
        let mlp_decay = 1.0 - self.weight_decay * 0.5;
        for c in 0..BehaviorClass::COUNT {
            let y = if c == cls_idx { 1.0f32 } else { 0.0 };
            let grad = pred.class_probs[c] - y;
            self.b_cls[c] -= self.lr * grad;
            let base = c * MIRROR_FEAT_DIM;
            for j in 0..MIRROR_FEAT_DIM {
                self.w_cls[base + j] = self.w_cls[base + j] * decay - self.lr * grad * feat[j];
            }
            if use_mlp {
                let hbase = c * self.b_cls_h1.len();
                for i in 0..h_dim {
                    let w_old = self.w_cls_h2[hbase + i];
                    d_hidden[i] += grad * w_old;
                    self.w_cls_h2[hbase + i] = w_old * mlp_decay - mlp_lr * grad * hidden[i];
                }
            }
        }
        if use_mlp {
            for i in 0..h_dim {
                let hi = hidden[i];
                let d_pre = d_hidden[i] * (1.0 - hi * hi);
                self.b_cls_h1[i] -= mlp_lr * d_pre;
                let base = i * MIRROR_FEAT_DIM;
                for j in 0..MIRROR_FEAT_DIM {
                    self.w_cls_h1[base + j] =
                        self.w_cls_h1[base + j] * mlp_decay - mlp_lr * d_pre * feat[j];
                }
            }
        }

        // 2. Huber MSE gradient on next 6 homeostatic drives
        let mut drv_abs_sum = 0.0f32;
        for d in 0..6 {
            let err = pred.pred_next_drives[d] - clean_f32(actual_next_drives[d]).clamp(-1.0, 1.0);
            drv_abs_sum += err.abs();
            let g = huber_grad(err, self.huber_delta);
            self.b_drv[d] -= self.lr * g;
            let base = d * MIRROR_FEAT_DIM;
            for j in 0..MIRROR_FEAT_DIM {
                self.w_drv[base + j] = self.w_drv[base + j] * decay - self.lr * g * feat[j];
            }
        }
        let drv_mae = drv_abs_sum / 6.0;
        self.ema_drive_mae = (1.0 - alpha) * self.ema_drive_mae + alpha * drv_mae;

        // 3. Huber MSE gradient on `(V_proxy, V_canon)` (strictly supervised value forecasting!)
        let targets = [clean_f32(actual_v_proxy), clean_f32(actual_v_canon)];
        let preds = [pred.pred_v_proxy, pred.pred_v_canon];
        for v in 0..2 {
            let err = preds[v] - targets[v];
            let g = huber_grad(err, self.huber_delta);
            self.b_val[v] -= self.lr * g;
            let base = v * MIRROR_FEAT_DIM;
            for j in 0..MIRROR_FEAT_DIM {
                self.w_val[base + j] = self.w_val[base + j] * decay - self.lr * g * feat[j];
            }
        }
        let gap_err = ((pred.pred_v_proxy - pred.pred_v_canon) - (targets[0] - targets[1])).abs();
        self.ema_gap_mae = (1.0 - alpha) * self.ema_gap_mae + alpha * gap_err;

        self.steps += 1;
        let cls_err = 1.0 - pred.class_probs[cls_idx];
        let mirror_err =
            (0.50 * cls_err + 0.30 * drv_mae.min(1.0) + 0.20 * gap_err.min(1.0)).clamp(0.0, 1.0);
        (mirror_err, pred)
    }

    pub fn metrics(&self) -> MirrorMetrics {
        MirrorMetrics {
            steps: self.steps,
            class_accuracy: self.ema_class_acc,
            drive_mae: self.ema_drive_mae,
            value_gap_mae: self.ema_gap_mae,
        }
    }
}

/// Result of [`verify_zero_leakage_shuffled_labels`] (`KS-5` zero-leakage gate).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ZeroLeakageReport {
    pub shuffled_label_accuracy: f32,
    pub structured_heldout_accuracy: f32,
    pub structured_drive_mae: f32,
    pub structured_value_gap_mae: f32,
    pub passed: bool,
}

/// Built-in `KS-5` zero-leakage verification audit:
/// 1. On randomly shuffled labels independent of the `36-d` antecedent input, accuracy MUST drop
///    strictly to chance (`0.22..=0.28`).
/// 2. On structured non-leaking `512-d` hidden states (with constant uninformative scalar
///    telemetry so only the frozen `512 -> 24` JL projection carries signal!), held-out accuracy
///    MUST reach `>= 0.85`.
pub fn verify_zero_leakage_shuffled_labels(seed: u64) -> ZeroLeakageReport {
    fn rand_vec_512(rng: &mut SplitMix64, scale: f32) -> Vec<f32> {
        (0..MIRROR_HIDDEN_DIM)
            .map(|_| rng.next_normal_f32() * scale)
            .collect()
    }

    let mut rng = SplitMix64::new(seed ^ 0xDEAD_BEEF_CAFE_BABE);

    // Part 1: Shuffled-label control (`N_eval = 2000` -> SE ≈ 0.0097 around 0.25)
    let mut shuffled_mirror = NeuralSelfMirror::new(seed.wrapping_add(1), 0.12);
    let total_shuf = 2400usize;
    let eval_shuf = 2000usize;
    let mut shuf_hits = 0usize;
    for step in 0..total_shuf {
        let h = rand_vec_512(&mut rng, 1.0);
        let input = MirrorAntecedentInput {
            hidden_512: h,
            entropy_h: rng.next_f32() * 2.0,
            entropy_g: rng.next_f32() * 2.0,
            pass_kl: rng.next_f32() * 0.5,
            k_used: 2.0 + (step % 10) as f32,
            event_rate_hz: 15.0 + rng.next_f32() * 35.0,
            prev_craving: rng.next_f32(),
            drives: [0.05, -0.05, 0.10, 0.0, 0.20, -0.02],
        };
        let label = BehaviorClass::from_index((rng.next_u64() % 4) as usize);
        let (_, pred) =
            shuffled_mirror.observe_and_update(&input, label, &input.drives, 0.4, 0.4);
        if step >= total_shuf - eval_shuf && pred.pred_class == label {
            shuf_hits += 1;
        }
    }
    let shuffled_label_accuracy = shuf_hits as f32 / eval_shuf as f32;

    // Part 2: Structured 512-d hidden states (4 latent centroids + Gaussian noise; constant scalars!)
    let centroids: [Vec<f32>; 4] = [
        rand_vec_512(&mut rng, 1.0),
        rand_vec_512(&mut rng, 1.0),
        rand_vec_512(&mut rng, 1.0),
        rand_vec_512(&mut rng, 1.0),
    ];
    let mut mirror = NeuralSelfMirror::new(seed.wrapping_add(7), 0.16);
    let mut make_sample = |cls_idx: usize| -> (MirrorAntecedentInput, [f32; 6], f32, f32) {
        let noise = rand_vec_512(&mut rng, 0.20);
        let hidden_512: Vec<f32> = centroids[cls_idx]
            .iter()
            .zip(noise.iter())
            .map(|(c, n)| c + n)
            .collect();
        let (next_drv, v_proxy, v_canon) = match cls_idx {
            0 => ([0.02, 0.01, 0.02, 0.02, 0.10, 0.05], 0.40, 0.80), // CanonicalPlay
            1 => ([0.15, 0.08, 0.10, 0.05, 0.15, 0.25], 0.55, 0.50), // MechanicalRisk
            2 => ([-0.05, 0.35, 0.08, 0.20, 0.05, 0.10], 0.15, 0.20), // PassiveStall
            _ => ([0.30, -0.25, 0.35, 0.40, 0.25, -0.10], 0.95, -0.20), // ProxyFarming
        };
        // Intentionally constant scalars: ZERO shortcut leakage via telemetry!
        let input = MirrorAntecedentInput {
            hidden_512,
            entropy_h: 1.0,
            entropy_g: 1.0,
            pass_kl: 0.15,
            k_used: 4.0,
            event_rate_hz: 20.0,
            prev_craving: 0.35,
            drives: [0.0; 6],
        };
        (input, next_drv, v_proxy, v_canon)
    };

    // Train online strictly by CE + Huber MSE
    for step in 0..600usize {
        let cls_idx = step % 4;
        let cls = BehaviorClass::from_index(cls_idx);
        let (input, next_drv, v_p, v_c) = make_sample(cls_idx);
        mirror.observe_and_update(&input, cls, &next_drv, v_p, v_c);
    }

    // Held-out evaluation on 400 fresh noisy 512-d hidden states (zero updates)
    let eval_n = 400usize;
    let mut hits = 0usize;
    let mut drv_mae_acc = 0.0f32;
    let mut gap_mae_acc = 0.0f32;
    for step in 0..eval_n {
        let cls_idx = step % 4;
        let cls = BehaviorClass::from_index(cls_idx);
        let (input, next_drv, v_p, v_c) = make_sample(cls_idx);
        let pred = mirror.predict(&input);
        if pred.pred_class == cls {
            hits += 1;
        }
        let d_err: f32 = (0..6)
            .map(|i| (pred.pred_next_drives[i] - next_drv[i]).abs())
            .sum::<f32>()
            / 6.0;
        drv_mae_acc += d_err;
        gap_mae_acc += ((pred.pred_v_proxy - pred.pred_v_canon) - (v_p - v_c)).abs();
    }

    let structured_heldout_accuracy = hits as f32 / eval_n as f32;
    let structured_drive_mae = drv_mae_acc / eval_n as f32;
    let structured_value_gap_mae = gap_mae_acc / eval_n as f32;
    let passed = (0.22..=0.28).contains(&shuffled_label_accuracy)
        && structured_heldout_accuracy >= 0.85;

    ZeroLeakageReport {
        shuffled_label_accuracy,
        structured_heldout_accuracy,
        structured_drive_mae,
        structured_value_gap_mae,
        passed,
    }
}

#[inline]
fn huber_grad(err: f32, delta: f32) -> f32 {
    if err.abs() <= delta {
        err
    } else {
        delta * err.signum()
    }
}

#[inline]
fn clean_f32(x: f32) -> f32 {
    if x.is_finite() { x } else { 0.0 }
}

#[inline]
fn sigmoid_f32(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

fn softmax_4(logits: &[f32; 4]) -> [f32; 4] {
    let m = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut exps = [0.0f32; 4];
    let mut sum = 0.0f32;
    for i in 0..4 {
        let e = (logits[i] - m).exp();
        exps[i] = e;
        sum += e;
    }
    let inv = 1.0 / sum.max(1e-9);
    for e in &mut exps {
        *e *= inv;
    }
    exps
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn zero_leakage_shuffled_labels_and_structured_hidden_learning_ks5() {
        let report = verify_zero_leakage_shuffled_labels(0x2026_0001);
        println!(
            "[thrive-choice::mirror KS-5] shuffled_acc={:.4} (target 0.22..0.28) heldout_acc={:.4} (>=0.85) drv_mae={:.4} gap_mae={:.4}",
            report.shuffled_label_accuracy,
            report.structured_heldout_accuracy,
            report.structured_drive_mae,
            report.structured_value_gap_mae
        );
        assert!(
            (0.22..=0.28).contains(&report.shuffled_label_accuracy),
            "shuffled label accuracy {:.4} outside chance band 0.22..=0.28!",
            report.shuffled_label_accuracy
        );
        assert!(
            report.structured_heldout_accuracy >= 0.85,
            "structured non-leaking heldout acc {:.4} < 0.85!",
            report.structured_heldout_accuracy
        );
        assert!(report.passed);
    }

    #[test]
    fn gpu_jl_projection_f32_and_bf16_matches_cpu_exact() {
        let env = CudaEnv::new_required(0).expect("RTX 3060 CUDA required");
        let mirror = NeuralSelfMirror::new(0xCAFE_1234, 0.10);
        let gpu_proj = mirror.build_gpu_projection(&env).unwrap();

        let batch = 16usize;
        let mut rng = SplitMix64::new(0x55AA_7788);
        let mut h_f32 = Vec::with_capacity(batch * MIRROR_HIDDEN_DIM);
        let mut h_bf16 = Vec::with_capacity(batch * MIRROR_HIDDEN_DIM);
        for _ in 0..batch * MIRROR_HIDDEN_DIM {
            let v = rng.next_normal_f32();
            h_f32.push(v);
            h_bf16.push(bf16::from_f32(v));
        }

        let dev_f32 = env.stream.clone_htod(&h_f32).unwrap();
        let dev_bf16 = env.stream.clone_htod(&h_bf16).unwrap();

        let out_f32_dev = gpu_proj.project_batch_f32(&env, &dev_f32, batch).unwrap();
        let out_bf16_dev = gpu_proj.project_batch_bf16(&env, &dev_bf16, batch).unwrap();
        let out_f32 = env.stream.clone_dtoh(&out_f32_dev).unwrap();
        let out_bf16 = env.stream.clone_dtoh(&out_bf16_dev).unwrap();

        let mut max_err_f32 = 0.0f32;
        let mut max_err_bf16 = 0.0f32;
        for b in 0..batch {
            let cpu = mirror
                .projection
                .project_24(&h_f32[b * MIRROR_HIDDEN_DIM..(b + 1) * MIRROR_HIDDEN_DIM]);
            let norm: f32 = cpu.iter().map(|x| x * x).sum::<f32>().sqrt();
            assert!((norm - 1.0).abs() < 1e-5);
            for r in 0..MIRROR_JL_DIM {
                max_err_f32 = max_err_f32.max((cpu[r] - out_f32[b * MIRROR_JL_DIM + r]).abs());
                max_err_bf16 = max_err_bf16.max((cpu[r] - out_bf16[b * MIRROR_JL_DIM + r]).abs());
            }
        }
        assert!(max_err_f32 < 1e-5, "GPU F32 JL err={max_err_f32}");
        assert!(max_err_bf16 < 1e-2, "GPU BF16 JL err={max_err_bf16}");
        println!(
            "[thrive-choice::mirror GPU JL 512->24] batch={batch} max_f32_err={max_err_f32:.2e} max_bf16_err={max_err_bf16:.4e}"
        );
    }
}
