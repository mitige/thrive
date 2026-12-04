//! `GpuBrain`: Full `6.21M`-param Entity-Set Looped Transformer + CfC + Cerebellar World Model
//! + Dual Actors (`pi_H`, `pi_G`) + Dual Distributional Critics (`V_proxy`, `V_canon`) + Veto/Ponder
//! with SM 8.6 BF16 Tensor-Core forward/backward, strict FP32 path for `KS-4` FD gradcheck,
//! exact full BPTT across all `K = 1..12` passes, Geiping distributed-`K`, and EVC adaptive early exit.

use anyhow::{Result, ensure};
use cudarc::driver::CudaSlice;
use serde::{Deserialize, Serialize};
use thrive_cuda::CudaEnv;
use thrive_kernels::{GLM_WRITE_GATE_BIAS, KernelBank};
use thrive_math::SplitMix64;
use thrive_motor::{HybridActionIntent, apply_intent_mask};
use thrive_obs::{CanonicalObservation, unmirror_action};
use thrive_sim::CarState;

use crate::ops::BrainOps;
use crate::params::{
    ACTOR_BIN, ACTOR_CONT, ACTOR_OUT, BrainParams, CFC_TAU_MIN, CRITIC_BINS, CRITIC_SIGMA,
    CRITIC_V_MAX, CRITIC_V_MIN, D_FF, D_H, D_KV, D_MODEL, ENC_IN_DIM, H_EGO_DIM, H_KV, H_Q, K_MAX,
    LORA_RANK, MlpHeadLayout, N_TOKENS, ParamSlice, PassLayerLoraLayout, RMS_EPS,
    TransformerBlockLayout, VETO_HIDDEN, VETO_OUT, WORLD_AUX_DIM, WORLD_IN_DIM, WORLD_PRED_DIM,
    WeightSnapshot,
};

/// Precision mode for Transformer & linear projections.
/// - `Bf16TensorCore`: SM 8.6 Tensor Core `cublasGemmEx` BF16 + inline-PTX Entity FA-2 (production).
/// - `F32Strict`: IEEE FP32 strict cuBLAS + FP32 Entity FA-2 (for `KS-4` FD gradient verification).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum PrecisionMode {
    Bf16TensorCore,
    F32Strict,
}

/// Loop execution control for variable-depth reasoning (`Spec 02 §3.4`).
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct LoopControl {
    pub k_min: usize,
    pub k_max: usize,
    /// Mean loop depth used for Loop-muP `1 / sqrt(k_bar)` residual scaling.
    pub k_bar: f32,
    pub evc_early_exit: bool,
    pub evc_kl_thresh: f32,
    pub record_attn_weights: bool,
}

impl Default for LoopControl {
    fn default() -> Self {
        Self {
            k_min: 1,
            k_max: 4,
            k_bar: 4.0,
            evc_early_exit: false,
            evc_kl_thresh: 5e-4,
            record_attn_weights: false,
        }
    }
}

impl LoopControl {
    pub fn cruise() -> Self {
        Self {
            k_min: 1,
            k_max: 3,
            k_bar: 3.0,
            evc_early_exit: true,
            evc_kl_thresh: 5e-4,
            record_attn_weights: false,
        }
    }

    pub fn salience() -> Self {
        Self {
            k_min: 3,
            k_max: 8,
            k_bar: 5.5,
            evc_early_exit: true,
            evc_kl_thresh: 5e-4,
            record_attn_weights: false,
        }
    }

    pub fn conflict() -> Self {
        Self {
            k_min: 6,
            k_max: 12,
            k_bar: 8.0,
            evc_early_exit: true,
            evc_kl_thresh: 5e-4,
            record_attn_weights: false,
        }
    }

    pub fn fixed(k: usize) -> Self {
        let kc = k.clamp(1, K_MAX);
        Self {
            k_min: kc,
            k_max: kc,
            k_bar: kc as f32,
            evc_early_exit: false,
            evc_kl_thresh: 5e-4,
            record_attn_weights: false,
        }
    }
}

/// Geiping et al. log-normal-Poisson distributed-`K` sampler (`sigma = 0.5`, clamped to `[k_min, k_max]`).
pub fn sample_distributed_k(k_mean: f32, k_min: usize, k_max: usize, rng: &mut SplitMix64) -> usize {
    let sigma = 0.5_f32;
    let mu = k_mean.max(1.0).ln() - 0.5 * sigma * sigma;
    let rate = (mu + sigma * rng.next_normal_f32()).exp().clamp(0.5, 24.0);
    // Knuth Poisson draw
    let l = (-rate as f64).exp();
    let mut k = 0usize;
    let mut p = 1.0f64;
    loop {
        k += 1;
        let u = (rng.next_f32().clamp(1e-7, 1.0 - 1e-7)) as f64;
        p *= u;
        if p <= l || k >= 32 {
            break;
        }
    }
    (k.saturating_sub(1)).clamp(k_min.max(1), k_max.min(K_MAX))
}

/// Host/GPU-uploaded batch of canonical observations + CfC recurrent state + continuous `dt_e`.
pub struct BrainInputBatch {
    pub batch_size: usize,
    pub x_in: CudaSlice<f32>,         // [B * 32 * 68]
    pub entity_types: CudaSlice<u32>, // [B * 32]
    pub valid_mask: CudaSlice<u32>,   // [B * 32]
    pub z_prev: CudaSlice<f32>,       // [B * 256]
    pub dt_e: CudaSlice<f32>,         // [B]
    pub mirror_flags: Vec<bool>,
}

impl BrainInputBatch {
    /// Allocate a zero-initialized GPU-resident input batch for direct population by GPU observation kernels
    /// (zero CPU↔GPU roundtrips during parallel rollouts).
    pub fn alloc_empty(env: &CudaEnv, batch_size: usize) -> Result<Self> {
        ensure!(batch_size > 0, "BrainInputBatch requires batch_size >= 1");
        Ok(Self {
            batch_size,
            x_in: env.alloc_f32(batch_size * N_TOKENS * ENC_IN_DIM)?,
            entity_types: env.alloc_u32(batch_size * N_TOKENS)?,
            valid_mask: env.alloc_u32(batch_size * N_TOKENS)?,
            z_prev: env.alloc_f32(batch_size * D_MODEL)?,
            dt_e: env.alloc_f32(batch_size)?,
            mirror_flags: vec![false; batch_size],
        })
    }

    /// Pack a slice of [`CanonicalObservation`]s, previous CfC hidden states `[B][256]`, and
    /// irregular event gaps `dt_e [B]` directly onto the GPU.
    pub fn from_observations(
        env: &CudaEnv,
        obs: &[CanonicalObservation],
        z_prev_flat: &[f32],
        dt_e: &[f32],
    ) -> Result<Self> {
        let b = obs.len();
        ensure!(b > 0, "BrainInputBatch requires batch_size >= 1");
        ensure!(z_prev_flat.len() == b * D_MODEL, "z_prev_flat must have len B * 256");
        ensure!(dt_e.len() == b, "dt_e must have len B");

        let mut x_host = vec![0.0_f32; b * N_TOKENS * ENC_IN_DIM];
        let mut types_host = vec![0u32; b * N_TOKENS];
        let mut mask_host = vec![0u32; b * N_TOKENS];
        let mut mirror_flags = Vec::with_capacity(b);

        for (bi, o) in obs.iter().enumerate() {
            mirror_flags.push(o.mirror_x);
            for t in 0..N_TOKENS {
                let tok_idx = bi * N_TOKENS + t;
                types_host[tok_idx] = o.entity_types[t] as u32;
                mask_host[tok_idx] = if o.valid_mask[t] > 0.5 { 1u32 } else { 0u32 };
                let base = tok_idx * ENC_IN_DIM;
                x_host[base..base + 60].copy_from_slice(&o.tokens[t]);
                x_host[base + 60..base + 68].copy_from_slice(&o.fourier_ages[t]);
            }
        }

        Ok(Self {
            batch_size: b,
            x_in: env.stream.clone_htod(&x_host)?,
            entity_types: env.stream.clone_htod(&types_host)?,
            valid_mask: env.stream.clone_htod(&mask_host)?,
            z_prev: env.stream.clone_htod(z_prev_flat)?,
            dt_e: env.stream.clone_htod(dt_e)?,
            mirror_flags,
        })
    }
}

/// Cached activations for one 4-norm Sandwich GQA + SwiGLU Transformer block (full BPTT).
pub struct BlockCache {
    pub x_in: CudaSlice<f32>,
    pub x_norm1: Option<CudaSlice<f32>>,
    pub xn1_bf: Option<CudaSlice<half::bf16>>,
    pub inv_rms_attn_in: CudaSlice<f32>,
    pub q: Option<CudaSlice<f32>>,
    pub k: Option<CudaSlice<f32>>,
    pub v: Option<CudaSlice<f32>>,
    pub attn_out: Option<CudaSlice<f32>>,
    pub q_bf: Option<CudaSlice<half::bf16>>,
    pub k_bf: Option<CudaSlice<half::bf16>>,
    pub v_bf: Option<CudaSlice<half::bf16>>,
    pub o_bf: Option<CudaSlice<half::bf16>>,
    pub lse: CudaSlice<f32>,
    pub o_proj: CudaSlice<f32>,
    pub inv_rms_attn_out: CudaSlice<f32>,
    pub h_mid: CudaSlice<f32>,
    pub h_norm2: Option<CudaSlice<f32>>,
    pub hn2_bf: Option<CudaSlice<half::bf16>>,
    pub inv_rms_ffn_in: CudaSlice<f32>,
    pub ffn_u: CudaSlice<f32>,
    pub ffn_v: CudaSlice<f32>,
    pub ffn_swi: Option<CudaSlice<f32>>,
    pub swi_bf: Option<CudaSlice<half::bf16>>,
    pub ffn_down: CudaSlice<f32>,
    pub inv_rms_ffn_out: CudaSlice<f32>,
    // Optional LoRA mid-activations `[B*N, LORA_RANK]` when inside Looped Core
    pub lora_mid_q: Option<CudaSlice<f32>>,
    pub lora_mid_k: Option<CudaSlice<f32>>,
    pub lora_mid_v: Option<CudaSlice<f32>>,
    pub lora_mid_o: Option<CudaSlice<f32>>,
}

/// Cached activations for one recurrent loop pass `k`.
pub struct LoopPassCache {
    pub pass_idx: usize,
    pub h_before: CudaSlice<f32>,
    pub m_prev: CudaSlice<f32>,
    pub h_in: CudaSlice<f32>,
    pub block0: BlockCache,
    pub block1: BlockCache,
    pub h_raw: CudaSlice<f32>,
    pub h_raw_norm: CudaSlice<f32>,
    pub glm_inv_rms: CudaSlice<f32>,
    pub gate_logit: CudaSlice<f32>,
}

/// Cached activations for one 2-layer SiLU MLP head.
pub struct MlpCache {
    pub hid_pre: CudaSlice<f32>,
    pub hid: CudaSlice<f32>,
}

/// Complete forward outputs + activation trace for exact full BPTT.
pub struct BrainForwardTrace {
    pub batch_size: usize,
    pub precision: PrecisionMode,
    pub k_executed: usize,
    pub k_bar: f32,
    pub last_pass_kl: f32,

    // Encoder
    pub enc_pre_norm: CudaSlice<f32>,
    pub enc_inv_rms: CudaSlice<f32>,
    // Prelude
    pub prelude_caches: [BlockCache; 2],
    pub h_pre: CudaSlice<f32>,
    // CfC
    pub uz: CudaSlice<f32>,
    pub raw_tau: CudaSlice<f32>,
    pub f_gate: CudaSlice<f32>,
    pub g1: CudaSlice<f32>,
    pub g2: CudaSlice<f32>,
    pub z_t: CudaSlice<f32>,
    // Looped core
    pub loop_caches: Vec<LoopPassCache>,
    // Coda
    pub coda_cache: BlockCache,
    pub h_coda_pre_norm: CudaSlice<f32>,
    pub coda_inv_rms: CudaSlice<f32>,
    // Final ego latent `[B, 512]` (detached copy passed to NeuralSelfMirror!)
    pub h_ego: CudaSlice<f32>,
    // Heads
    pub actor_h_cache: MlpCache,
    pub actor_h_out: CudaSlice<f32>, // [B, 17]
    pub actor_g_cache: MlpCache,
    pub actor_g_out: CudaSlice<f32>, // [B, 17]
    pub critic_proxy_cache: MlpCache,
    pub critic_proxy_logits: CudaSlice<f32>, // [B, 51]
    pub v_proxy: CudaSlice<f32>,             // [B]
    pub critic_canon_cache: MlpCache,
    pub critic_canon_logits: CudaSlice<f32>, // [B, 51]
    pub v_canon: CudaSlice<f32>,             // [B]
    pub vp_cache: MlpCache,
    pub veto_ponder_out: CudaSlice<f32>, // [B, 3]: veto_logit, ponder_logit, evc_value
    // Optional attention map `[B, H_q, 32, 32]` from Coda for UI inspector
    pub coda_attn_weights: Option<CudaSlice<f32>>,
}

/// Head gradients passed into [`GpuBrain::backward`].
/// Enforces the `I5` anti-addiction firewall: veto reward gradient is structurally excluded.
pub struct BrainHeadGradients<'a> {
    pub d_actor_h: Option<&'a CudaSlice<f32>>,           // [B, 17]
    pub d_actor_g: Option<&'a CudaSlice<f32>>,           // [B, 17] (proxy-masked!)
    pub d_critic_proxy_logits: Option<&'a CudaSlice<f32>>, // [B, 51]
    pub d_critic_canon_logits: Option<&'a CudaSlice<f32>>, // [B, 51]
    /// Gradient on `[veto_logit, ponder_logit, evc_value]` (`[B, 3]`).
    /// Column 0 (`veto_logit`) is zeroed automatically unless explicitly supervised by offline reflection.
    pub d_veto_ponder: Option<&'a CudaSlice<f32>>,
    /// Optional additional gradient on `h_ego [B, 512]` (e.g., from Cerebellar World Model backward).
    pub d_h_ego_extra: Option<&'a CudaSlice<f32>>,
    /// Optional recurrent gradient on `z_t [B, 256]` from next event step.
    pub d_z_t_extra: Option<&'a CudaSlice<f32>>,
    /// Optional PPG-style scale for `actor_h` gradient entering shared trunk `h_ego` (`None` => `1.0`).
    pub actor_h_trunk_scale: Option<f32>,
    /// Optional PPG-style scale for `critic_proxy`/`critic_canon` gradients entering shared trunk `h_ego` (`None` => `1.0`).
    pub critic_trunk_scale: Option<f32>,
    /// Optional scale for `d_h_ego_extra` (e.g., world model) entering shared trunk `h_ego` (`None` => `1.0`).
    pub wm_trunk_scale: Option<f32>,
}

impl Default for BrainHeadGradients<'_> {
    fn default() -> Self {
        Self {
            d_actor_h: None,
            d_actor_g: None,
            d_critic_proxy_logits: None,
            d_critic_canon_logits: None,
            d_veto_ponder: None,
            d_h_ego_extra: None,
            d_z_t_extra: None,
            actor_h_trunk_scale: None,
            critic_trunk_scale: None,
            wm_trunk_scale: None,
        }
    }
}

/// Forward trace for cached-`h_ego` head-only training (`~30x` faster critic warmup & Gear-1 RL).
pub struct HeadsOnlyTrace {
    pub batch_size: usize,
    pub actor_h_cache: MlpCache,
    pub actor_h_out: CudaSlice<f32>,
    pub actor_g_cache: MlpCache,
    pub actor_g_out: CudaSlice<f32>,
    pub critic_proxy_cache: MlpCache,
    pub critic_proxy_logits: CudaSlice<f32>,
    pub critic_canon_cache: MlpCache,
    pub critic_canon_logits: CudaSlice<f32>,
}

/// Forward trace for the Cerebellar Forward World Model (`[h_ego(512), act(11), dt(1)] -> 20`).
pub struct WorldModelTrace {
    pub batch_size: usize,
    pub wm_in: CudaSlice<f32>,
    pub cache: MlpCache,
    pub pred: CudaSlice<f32>, // [B, 20]
}

/// Decoded action output from a 17-float actor vector (6 Beta pairs + 5 binary logits).
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct DecodedAction {
    pub intent: HybridActionIntent,
    pub cont_raw_u01: [f32; ACTOR_CONT], // [0, 1] pre-unmirror continuous action
    pub cont_mean: [f32; ACTOR_CONT],    // [-1, 1] Beta mean
    pub bin_probs: [f32; ACTOR_BIN],
    pub bin_taken: [f32; ACTOR_BIN],
    pub log_prob: f32,
    pub entropy: f32,
}

#[inline]
fn softplus_f32(x: f32) -> f32 {
    (-x.abs()).exp().ln_1p() + x.max(0.0)
}

#[inline]
fn sigmoid_f32(x: f32) -> f32 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

fn lgamma_f64(mut x: f64) -> f64 {
    let mut acc = 0.0;
    while x < 8.0 {
        acc -= x.ln();
        x += 1.0;
    }
    let r = 1.0 / x;
    let r2 = r * r;
    let series = r * ((1.0 / 12.0) - r2 * ((1.0 / 360.0) - r2 * ((1.0 / 1260.0) - r2 * (1.0 / 1680.0))));
    acc + (x - 0.5) * x.ln() - x + 0.9189385332046727 + series
}

fn digamma_f64(mut x: f64) -> f64 {
    let mut acc = 0.0;
    while x < 8.0 {
        acc -= 1.0 / x;
        x += 1.0;
    }
    let r = 1.0 / x;
    let r2 = r * r;
    let series = -0.5 * r - r2 * ((1.0 / 12.0) - r2 * ((1.0 / 120.0) - r2 * ((1.0 / 252.0) - r2 * (1.0 / 240.0))));
    acc + x.ln() + series
}

/// Marsaglia & Tsang Gamma(shape >= 1) sampler using `SplitMix64`.
fn sample_gamma_ge1(shape: f64, rng: &mut SplitMix64) -> f64 {
    let d = shape - 1.0 / 3.0;
    let c = 1.0 / (9.0 * d).sqrt();
    for _ in 0..64 {
        let z = rng.next_normal_f32() as f64;
        let v = 1.0 + c * z;
        if v <= 0.0 {
            continue;
        }
        let v3 = v * v * v;
        let u = (rng.next_f32().clamp(1e-7, 1.0 - 1e-7)) as f64;
        if u < 1.0 - 0.0331 * (z * z) * (z * z) {
            return d * v3;
        }
        if u.ln() < 0.5 * z * z + d * (1.0 - v3 + v3.ln()) {
            return d * v3;
        }
    }
    shape
}

/// Decode 17-d actor logits into [`DecodedAction`], applying exact X-mirror unmirroring and
/// optional [`apply_intent_mask`] (`boost` strictly LAST!).
pub fn decode_actor_output(
    actor_17: &[f32],
    mirror_x: bool,
    car: Option<&CarState>,
    stochastic: bool,
    rng: &mut SplitMix64,
) -> DecodedAction {
    let mut cont_raw_u01 = [0.5_f32; ACTOR_CONT];
    let mut cont_mean = [0.0_f32; ACTOR_CONT];
    let mut cont_val = [0.0_f32; ACTOR_CONT];
    let mut log_prob = 0.0_f64;
    let mut entropy = 0.0_f64;

    for i in 0..ACTOR_CONT {
        let a = (softplus_f32(actor_17[2 * i]) + 1.0) as f64;
        let b = (softplus_f32(actor_17[2 * i + 1]) + 1.0) as f64;
        let mean_u = a / (a + b);
        let u = if stochastic {
            let ga = sample_gamma_ge1(a, rng);
            let gb = sample_gamma_ge1(b, rng);
            (ga / (ga + gb)).clamp(1e-5, 1.0 - 1e-5)
        } else {
            mean_u.clamp(1e-5, 1.0 - 1e-5)
        };
        let ln_b = lgamma_f64(a) + lgamma_f64(b) - lgamma_f64(a + b);
        log_prob += (a - 1.0) * u.ln() + (b - 1.0) * (1.0 - u).ln() - ln_b;
        entropy += ln_b
            - (a - 1.0) * digamma_f64(a)
            - (b - 1.0) * digamma_f64(b)
            + (a + b - 2.0) * digamma_f64(a + b);

        cont_raw_u01[i] = u as f32;
        cont_mean[i] = (2.24 * mean_u - 1.12).clamp(-1.0, 1.0) as f32;
        cont_val[i] = (2.24 * u - 1.12).clamp(-1.0, 1.0) as f32;
    }

    let mut bin_probs = [0.5_f32; ACTOR_BIN];
    let mut bin_taken = [0.0_f32; ACTOR_BIN];
    let mut bin_bool = [false; ACTOR_BIN];
    let mask = car.map(thrive_motor::ActionMask::from_car);
    let bin_allowed = [
        mask.map(|m| m.allow_jump).unwrap_or(true),
        mask.map(|m| m.allow_boost).unwrap_or(true),
        mask.map(|m| m.allow_handbrake).unwrap_or(true),
        true,
        true,
    ];

    for j in 0..ACTOR_BIN {
        let p = sigmoid_f32(actor_17[2 * ACTOR_CONT + j]).clamp(1e-6, 1.0 - 1e-6);
        bin_probs[j] = if bin_allowed[j] { p } else { 0.0 };
        if bin_allowed[j] {
            let take = if stochastic {
                rng.next_f32() < p
            } else {
                p >= 0.5
            };
            bin_bool[j] = take;
            bin_taken[j] = if take { 1.0 } else { 0.0 };
            let pf = p as f64;
            log_prob += if take { pf.ln() } else { (1.0 - pf).ln() };
            entropy += -(pf * pf.ln() + (1.0 - pf) * (1.0 - pf).ln());
        }
    }

    let mut intent = HybridActionIntent {
        throttle: cont_val[0],
        steer: cont_val[1],
        pitch: cont_val[2],
        yaw: cont_val[3],
        roll: cont_val[4],
        jump: bin_bool[0],
        boost: bin_bool[1],
        handbrake: bin_bool[2],
        ball_cam_toggle: bin_bool[3],
        swivel_x: cont_val[5],
        look_back: bin_bool[4],
        veto: false,
    };
    unmirror_action(&mut intent, mirror_x);
    if let Some(c) = car {
        apply_intent_mask(&mut intent, c);
    }

    DecodedAction {
        intent,
        cont_raw_u01,
        cont_mean,
        bin_probs,
        bin_taken,
        log_prob: log_prob as f32,
        entropy: entropy as f32,
    }
}

/// Compute symmetric KL divergence proxy between two 17-d early-exit probe batches on host.
fn probe_mean_kl(prev: &[f32], curr: &[f32]) -> f32 {
    if prev.is_empty() || prev.len() != curr.len() {
        return f32::INFINITY;
    }
    let b = prev.len() / ACTOR_OUT;
    let mut kl_sum = 0.0_f64;
    for bi in 0..b {
        let off = bi * ACTOR_OUT;
        // Continuous mean-shift KL proxy + exact binary Bernoulli KL
        for i in 0..ACTOR_CONT {
            let a0 = softplus_f32(prev[off + 2 * i]) + 1.0;
            let b0 = softplus_f32(prev[off + 2 * i + 1]) + 1.0;
            let a1 = softplus_f32(curr[off + 2 * i]) + 1.0;
            let b1 = softplus_f32(curr[off + 2 * i + 1]) + 1.0;
            let m0 = a0 / (a0 + b0);
            let m1 = a1 / (a1 + b1);
            let dm = (m1 - m0) as f64;
            let ds = ((a1 + b1).ln() - (a0 + b0).ln()) as f64;
            kl_sum += 0.5 * (dm * dm * 4.0 + ds * ds * 0.25);
        }
        for j in 0..ACTOR_BIN {
            let p0 = sigmoid_f32(prev[off + 12 + j]).clamp(1e-6, 1.0 - 1e-6) as f64;
            let p1 = sigmoid_f32(curr[off + 12 + j]).clamp(1e-6, 1.0 - 1e-6) as f64;
            kl_sum += p1 * (p1 / p0).ln() + (1.0 - p1) * ((1.0 - p1) / (1.0 - p0)).ln();
        }
    }
    (kl_sum / b.max(1) as f64) as f32
}

/// Complete GPU-resident `thrive-brain` engine.
pub struct GpuBrain {
    pub ops: BrainOps,
    pub params: BrainParams,
    pub precision: PrecisionMode,
}

impl GpuBrain {
    pub fn new_random(
        env: &CudaEnv,
        kernels: &KernelBank,
        seed: u64,
        precision: PrecisionMode,
    ) -> Result<Self> {
        let ops = BrainOps::new(env)?;
        let params = BrainParams::new_random(env, kernels, seed)?;
        Ok(Self {
            ops,
            params,
            precision,
        })
    }

    pub fn from_params(env: &CudaEnv, params: BrainParams, precision: PrecisionMode) -> Result<Self> {
        let ops = BrainOps::new(env)?;
        Ok(Self {
            ops,
            params,
            precision,
        })
    }

    pub fn param_count(&self) -> usize {
        self.params.layout.total_params
    }

    // =========================================================================
    // Linear helpers (`Y[M, N] = X[M, K] @ W[N, K]^T`) supporting BF16 & FP32
    // =========================================================================

    fn linear_fwd(
        &self,
        env: &CudaEnv,
        kernels: &KernelBank,
        x: &CudaSlice<f32>,
        w_slice: ParamSlice,
        m: usize,
        out: &mut CudaSlice<f32>,
        beta: f32,
        precision: PrecisionMode,
    ) -> Result<()> {
        let (n, k) = (w_slice.rows, w_slice.cols);
        match precision {
            PrecisionMode::F32Strict => {
                let w = self.params.w_f32.slice(w_slice.range());
                env.gemm_f32_strict(false, true, m, n, k, 1.0, x, &w, beta, out)
            }
            PrecisionMode::Bf16TensorCore => {
                let mut x_bf16 = env.alloc_bf16_uninit(m * k)?;
                kernels.f32_to_bf16(env, x, &mut x_bf16, m * k)?;
                let w_bf16 = self.params.w_bf16.slice(w_slice.range());
                env.gemm_bf16_to_f32(false, true, m, n, k, 1.0, &x_bf16, &w_bf16, beta, out)
            }
        }
    }

    fn linear_bwd(
        &mut self,
        env: &CudaEnv,
        kernels: &KernelBank,
        dy: &CudaSlice<f32>,
        x: &CudaSlice<f32>,
        w_slice: ParamSlice,
        m: usize,
        dx: &mut CudaSlice<f32>,
        dx_beta: f32,
        precision: PrecisionMode,
    ) -> Result<()> {
        let (n, k) = (w_slice.rows, w_slice.cols);
        match precision {
            PrecisionMode::F32Strict => {
                let w = self.params.w_f32.slice(w_slice.range());
                env.gemm_f32_strict(false, false, m, k, n, 1.0, dy, &w, dx_beta, dx)?;
                let mut dw = self.params.grad_f32.slice_mut(w_slice.range());
                env.gemm_f32_strict(true, false, n, k, m, 1.0, dy, x, 1.0, &mut dw)
            }
            PrecisionMode::Bf16TensorCore => {
                let mut dy_bf16 = env.alloc_bf16_uninit(m * n)?;
                let mut x_bf16 = env.alloc_bf16_uninit(m * k)?;
                kernels.f32_to_bf16(env, dy, &mut dy_bf16, m * n)?;
                kernels.f32_to_bf16(env, x, &mut x_bf16, m * k)?;
                let w_bf16 = self.params.w_bf16.slice(w_slice.range());
                env.gemm_bf16_to_f32(false, false, m, k, n, 1.0, &dy_bf16, &w_bf16, dx_beta, dx)?;
                let mut dw = self.params.grad_f32.slice_mut(w_slice.range());
                env.gemm_bf16_to_f32(true, false, n, k, m, 1.0, &dy_bf16, &x_bf16, 1.0, &mut dw)
            }
        }
    }

    fn lora_add_fwd(
        &self,
        env: &CudaEnv,
        kernels: &KernelBank,
        x: &CudaSlice<f32>,
        a_slice: ParamSlice,
        b_slice: ParamSlice,
        m: usize,
        out: &mut CudaSlice<f32>,
        precision: PrecisionMode,
    ) -> Result<CudaSlice<f32>> {
        let mut mid = env.alloc_f32(m * LORA_RANK)?;
        self.linear_fwd(env, kernels, x, a_slice, m, &mut mid, 0.0, precision)?;
        self.linear_fwd(env, kernels, &mid, b_slice, m, out, 1.0, precision)?;
        Ok(mid)
    }

    #[allow(clippy::too_many_arguments)]
    fn lora_bwd(
        &mut self,
        env: &CudaEnv,
        kernels: &KernelBank,
        dy: &CudaSlice<f32>,
        x: &CudaSlice<f32>,
        mid: &CudaSlice<f32>,
        a_slice: ParamSlice,
        b_slice: ParamSlice,
        m: usize,
        dx: &mut CudaSlice<f32>,
        precision: PrecisionMode,
    ) -> Result<()> {
        let mut dmid = env.alloc_f32(m * LORA_RANK)?;
        self.linear_bwd(env, kernels, dy, mid, b_slice, m, &mut dmid, 0.0, precision)?;
        self.linear_bwd(env, kernels, &dmid, x, a_slice, m, dx, 1.0, precision)
    }

    // =========================================================================
    // 4-Norm Sandwich GQA + SwiGLU Transformer Block Forward & Backward
    // =========================================================================

    #[allow(clippy::too_many_arguments)]
    fn block_fwd(
        &self,
        env: &CudaEnv,
        kernels: &KernelBank,
        x: &CudaSlice<f32>,
        valid_mask: &CudaSlice<u32>,
        blk: &TransformerBlockLayout,
        lora: Option<&PassLayerLoraLayout>,
        b: usize,
        resid_scale: f32,
        precision: PrecisionMode,
        attn_weights_out: Option<&mut CudaSlice<f32>>,
    ) -> Result<(CudaSlice<f32>, BlockCache)> {
        let rows = b * N_TOKENS;
        let mut x_in_copy = env.alloc_uninit_f32(rows * D_MODEL)?;
        env.stream.memcpy_dtod(x, &mut x_in_copy)?;

        let mut x_norm1 = env.alloc_uninit_f32(rows * D_MODEL)?;
        let mut inv_rms_attn_in = env.alloc_uninit_f32(rows)?;
        let w_n1 = self.params.w_f32.slice(blk.norm_attn_in.range());
        kernels.rmsnorm_fwd(env, x, &w_n1, &mut x_norm1, &mut inv_rms_attn_in, rows, D_MODEL, RMS_EPS)?;
        self.ops.apply_token_mask_f32(env, &mut x_norm1, valid_mask, rows, D_MODEL)?;

        let mut q = env.alloc_uninit_f32(rows * D_MODEL)?;
        let mut k = env.alloc_uninit_f32(rows * D_KV)?;
        let mut v = env.alloc_uninit_f32(rows * D_KV)?;
        let (xn1_bf_opt, lora_mid_q, lora_mid_k, lora_mid_v) = match precision {
            PrecisionMode::F32Strict => {
                self.linear_fwd(env, kernels, &x_norm1, blk.w_q, rows, &mut q, 0.0, precision)?;
                self.linear_fwd(env, kernels, &x_norm1, blk.w_k, rows, &mut k, 0.0, precision)?;
                self.linear_fwd(env, kernels, &x_norm1, blk.w_v, rows, &mut v, 0.0, precision)?;
                if let Some(l) = lora {
                    let mq = self.lora_add_fwd(env, kernels, &x_norm1, l.q_a, l.q_b, rows, &mut q, precision)?;
                    let mk = self.lora_add_fwd(env, kernels, &x_norm1, l.k_a, l.k_b, rows, &mut k, precision)?;
                    let mv = self.lora_add_fwd(env, kernels, &x_norm1, l.v_a, l.v_b, rows, &mut v, precision)?;
                    (None, Some(mq), Some(mk), Some(mv))
                } else {
                    (None, None, None, None)
                }
            }
            PrecisionMode::Bf16TensorCore => {
                // Cast x_norm1 ONCE and cache xn1_bf for backward (saves redundant casts & half cache VRAM!)
                let mut xn1_bf = env.alloc_bf16_uninit(rows * D_MODEL)?;
                kernels.f32_to_bf16(env, &x_norm1, &mut xn1_bf, rows * D_MODEL)?;
                let wq = self.params.w_bf16.slice(blk.w_q.range());
                let wk = self.params.w_bf16.slice(blk.w_k.range());
                let wv = self.params.w_bf16.slice(blk.w_v.range());
                env.gemm_bf16_to_f32(false, true, rows, D_MODEL, D_MODEL, 1.0, &xn1_bf, &wq, 0.0, &mut q)?;
                env.gemm_bf16_to_f32(false, true, rows, D_KV, D_MODEL, 1.0, &xn1_bf, &wk, 0.0, &mut k)?;
                env.gemm_bf16_to_f32(false, true, rows, D_KV, D_MODEL, 1.0, &xn1_bf, &wv, 0.0, &mut v)?;
                if let Some(l) = lora {
                    let mut mid_bf = env.alloc_bf16_uninit(rows * LORA_RANK)?;
                    let mut mq = env.alloc_uninit_f32(rows * LORA_RANK)?;
                    let qa = self.params.w_bf16.slice(l.q_a.range());
                    let qb = self.params.w_bf16.slice(l.q_b.range());
                    env.gemm_bf16_to_f32(false, true, rows, LORA_RANK, D_MODEL, 1.0, &xn1_bf, &qa, 0.0, &mut mq)?;
                    kernels.f32_to_bf16(env, &mq, &mut mid_bf, rows * LORA_RANK)?;
                    env.gemm_bf16_to_f32(false, true, rows, D_MODEL, LORA_RANK, 1.0, &mid_bf, &qb, 1.0, &mut q)?;

                    let mut mk = env.alloc_uninit_f32(rows * LORA_RANK)?;
                    let ka = self.params.w_bf16.slice(l.k_a.range());
                    let kb = self.params.w_bf16.slice(l.k_b.range());
                    env.gemm_bf16_to_f32(false, true, rows, LORA_RANK, D_MODEL, 1.0, &xn1_bf, &ka, 0.0, &mut mk)?;
                    kernels.f32_to_bf16(env, &mk, &mut mid_bf, rows * LORA_RANK)?;
                    env.gemm_bf16_to_f32(false, true, rows, D_KV, LORA_RANK, 1.0, &mid_bf, &kb, 1.0, &mut k)?;

                    let mut mv = env.alloc_uninit_f32(rows * LORA_RANK)?;
                    let va = self.params.w_bf16.slice(l.v_a.range());
                    let vb = self.params.w_bf16.slice(l.v_b.range());
                    env.gemm_bf16_to_f32(false, true, rows, LORA_RANK, D_MODEL, 1.0, &xn1_bf, &va, 0.0, &mut mv)?;
                    kernels.f32_to_bf16(env, &mv, &mut mid_bf, rows * LORA_RANK)?;
                    env.gemm_bf16_to_f32(false, true, rows, D_KV, LORA_RANK, 1.0, &mid_bf, &vb, 1.0, &mut v)?;
                    (Some(xn1_bf), Some(mq), Some(mk), Some(mv))
                } else {
                    (Some(xn1_bf), None, None, None)
                }
            }
        };

        let scale = 1.0 / (D_H as f32).sqrt();
        let mut lse = env.alloc_uninit_f32(b * H_Q * N_TOKENS)?;
        let mut o_proj = env.alloc_uninit_f32(rows * D_MODEL)?;
        let (attn_out_opt, q_bf_opt, k_bf_opt, v_bf_opt, o_bf_opt, lora_mid_o) = match precision {
            PrecisionMode::F32Strict => {
                let mut attn_out = env.alloc_uninit_f32(rows * D_MODEL)?;
                kernels.entity_fa2_fwd_f32(
                    env,
                    &q,
                    &k,
                    &v,
                    valid_mask,
                    &mut attn_out,
                    &mut lse,
                    attn_weights_out,
                    b,
                    H_Q,
                    H_KV,
                    scale,
                )?;
                self.linear_fwd(env, kernels, &attn_out, blk.w_o, rows, &mut o_proj, 0.0, precision)?;
                let mo = if let Some(l) = lora {
                    Some(self.lora_add_fwd(env, kernels, &attn_out, l.o_a, l.o_b, rows, &mut o_proj, precision)?)
                } else {
                    None
                };
                (Some(attn_out), None, None, None, None, mo)
            }
            PrecisionMode::Bf16TensorCore => {
                let mut q_bf = env.alloc_bf16_uninit(rows * D_MODEL)?;
                let mut k_bf = env.alloc_bf16_uninit(rows * D_KV)?;
                let mut v_bf = env.alloc_bf16_uninit(rows * D_KV)?;
                let mut o_bf = env.alloc_bf16_uninit(rows * D_MODEL)?;
                kernels.f32_to_bf16(env, &q, &mut q_bf, rows * D_MODEL)?;
                kernels.f32_to_bf16(env, &k, &mut k_bf, rows * D_KV)?;
                kernels.f32_to_bf16(env, &v, &mut v_bf, rows * D_KV)?;
                kernels.entity_fa2_fwd_bf16(
                    env,
                    &q_bf,
                    &k_bf,
                    &v_bf,
                    valid_mask,
                    &mut o_bf,
                    &mut lse,
                    attn_weights_out,
                    b,
                    H_Q,
                    H_KV,
                    scale,
                )?;
                // Reuse o_bf directly for w_o, lora_o, AND cache q_bf/k_bf/v_bf/o_bf for backward!
                let wo = self.params.w_bf16.slice(blk.w_o.range());
                env.gemm_bf16_to_f32(false, true, rows, D_MODEL, D_MODEL, 1.0, &o_bf, &wo, 0.0, &mut o_proj)?;
                let mo = if let Some(l) = lora {
                    let mut mo = env.alloc_uninit_f32(rows * LORA_RANK)?;
                    let mut mid_bf = env.alloc_bf16_uninit(rows * LORA_RANK)?;
                    let oa = self.params.w_bf16.slice(l.o_a.range());
                    let ob = self.params.w_bf16.slice(l.o_b.range());
                    env.gemm_bf16_to_f32(false, true, rows, LORA_RANK, D_MODEL, 1.0, &o_bf, &oa, 0.0, &mut mo)?;
                    kernels.f32_to_bf16(env, &mo, &mut mid_bf, rows * LORA_RANK)?;
                    env.gemm_bf16_to_f32(false, true, rows, D_MODEL, LORA_RANK, 1.0, &mid_bf, &ob, 1.0, &mut o_proj)?;
                    Some(mo)
                } else {
                    None
                };
                (None, Some(q_bf), Some(k_bf), Some(v_bf), Some(o_bf), mo)
            }
        };

        let mut o_norm = env.alloc_uninit_f32(rows * D_MODEL)?;
        let mut inv_rms_attn_out = env.alloc_uninit_f32(rows)?;
        let w_n2 = self.params.w_f32.slice(blk.norm_attn_out.range());
        kernels.rmsnorm_fwd(
            env,
            &o_proj,
            &w_n2,
            &mut o_norm,
            &mut inv_rms_attn_out,
            rows,
            D_MODEL,
            RMS_EPS,
        )?;

        let mut h_mid = env.alloc_uninit_f32(rows * D_MODEL)?;
        kernels.add_residual_scaled_f32(env, x, &o_norm, &mut h_mid, resid_scale, rows * D_MODEL)?;
        self.ops.apply_token_mask_f32(env, &mut h_mid, valid_mask, rows, D_MODEL)?;
        drop(o_norm);

        let mut h_norm2 = env.alloc_uninit_f32(rows * D_MODEL)?;
        let mut inv_rms_ffn_in = env.alloc_uninit_f32(rows)?;
        let w_n3 = self.params.w_f32.slice(blk.norm_ffn_in.range());
        kernels.rmsnorm_fwd(
            env,
            &h_mid,
            &w_n3,
            &mut h_norm2,
            &mut inv_rms_ffn_in,
            rows,
            D_MODEL,
            RMS_EPS,
        )?;
        self.ops.apply_token_mask_f32(env, &mut h_norm2, valid_mask, rows, D_MODEL)?;

        let mut ffn_u = env.alloc_uninit_f32(rows * D_FF)?;
        let mut ffn_v = env.alloc_uninit_f32(rows * D_FF)?;
        let mut ffn_swi = env.alloc_uninit_f32(rows * D_FF)?;
        let hn2_bf_opt = match precision {
            PrecisionMode::F32Strict => {
                self.linear_fwd(env, kernels, &h_norm2, blk.w_gate, rows, &mut ffn_u, 0.0, precision)?;
                self.linear_fwd(env, kernels, &h_norm2, blk.w_up, rows, &mut ffn_v, 0.0, precision)?;
                None
            }
            PrecisionMode::Bf16TensorCore => {
                let mut hn2_bf = env.alloc_bf16_uninit(rows * D_MODEL)?;
                kernels.f32_to_bf16(env, &h_norm2, &mut hn2_bf, rows * D_MODEL)?;
                let wg = self.params.w_bf16.slice(blk.w_gate.range());
                let wu = self.params.w_bf16.slice(blk.w_up.range());
                env.gemm_bf16_to_f32(false, true, rows, D_FF, D_MODEL, 1.0, &hn2_bf, &wg, 0.0, &mut ffn_u)?;
                env.gemm_bf16_to_f32(false, true, rows, D_FF, D_MODEL, 1.0, &hn2_bf, &wu, 0.0, &mut ffn_v)?;
                Some(hn2_bf)
            }
        };
        kernels.swiglu_fwd(env, &ffn_u, &ffn_v, &mut ffn_swi, rows * D_FF)?;

        let mut ffn_down = env.alloc_uninit_f32(rows * D_MODEL)?;
        let swi_bf_opt = match precision {
            PrecisionMode::F32Strict => {
                self.linear_fwd(env, kernels, &ffn_swi, blk.w_down, rows, &mut ffn_down, 0.0, precision)?;
                None
            }
            PrecisionMode::Bf16TensorCore => {
                let mut swi_bf = env.alloc_bf16_uninit(rows * D_FF)?;
                kernels.f32_to_bf16(env, &ffn_swi, &mut swi_bf, rows * D_FF)?;
                let wd = self.params.w_bf16.slice(blk.w_down.range());
                env.gemm_bf16_to_f32(false, true, rows, D_MODEL, D_FF, 1.0, &swi_bf, &wd, 0.0, &mut ffn_down)?;
                Some(swi_bf)
            }
        };

        let mut ffn_norm = env.alloc_uninit_f32(rows * D_MODEL)?;
        let mut inv_rms_ffn_out = env.alloc_uninit_f32(rows)?;
        let w_n4 = self.params.w_f32.slice(blk.norm_ffn_out.range());
        kernels.rmsnorm_fwd(
            env,
            &ffn_down,
            &w_n4,
            &mut ffn_norm,
            &mut inv_rms_ffn_out,
            rows,
            D_MODEL,
            RMS_EPS,
        )?;

        let mut y = env.alloc_uninit_f32(rows * D_MODEL)?;
        kernels.add_residual_scaled_f32(env, &h_mid, &ffn_norm, &mut y, resid_scale, rows * D_MODEL)?;
        self.ops.apply_token_mask_f32(env, &mut y, valid_mask, rows, D_MODEL)?;

        let keep_f32 = matches!(precision, PrecisionMode::F32Strict);
        let cache = BlockCache {
            x_in: x_in_copy,
            x_norm1: if keep_f32 { Some(x_norm1) } else { None },
            xn1_bf: xn1_bf_opt,
            inv_rms_attn_in,
            q: if keep_f32 { Some(q) } else { None },
            k: if keep_f32 { Some(k) } else { None },
            v: if keep_f32 { Some(v) } else { None },
            attn_out: attn_out_opt,
            q_bf: q_bf_opt,
            k_bf: k_bf_opt,
            v_bf: v_bf_opt,
            o_bf: o_bf_opt,
            lse,
            o_proj,
            inv_rms_attn_out,
            h_mid,
            h_norm2: if keep_f32 { Some(h_norm2) } else { None },
            hn2_bf: hn2_bf_opt,
            inv_rms_ffn_in,
            ffn_u,
            ffn_v,
            ffn_swi: if keep_f32 { Some(ffn_swi) } else { None },
            swi_bf: swi_bf_opt,
            ffn_down,
            inv_rms_ffn_out,
            lora_mid_q,
            lora_mid_k,
            lora_mid_v,
            lora_mid_o,
        };
        Ok((y, cache))
    }

    #[allow(clippy::too_many_arguments)]
    fn block_bwd(
        &mut self,
        env: &CudaEnv,
        kernels: &KernelBank,
        dy_in: &CudaSlice<f32>,
        valid_mask: &CudaSlice<u32>,
        blk: &TransformerBlockLayout,
        lora: Option<&PassLayerLoraLayout>,
        cache: &BlockCache,
        b: usize,
        resid_scale: f32,
        precision: PrecisionMode,
    ) -> Result<CudaSlice<f32>> {
        let rows = b * N_TOKENS;
        let mut dy = env.alloc_uninit_f32(rows * D_MODEL)?;
        env.stream.memcpy_dtod(dy_in, &mut dy)?;
        self.ops.apply_token_mask_f32(env, &mut dy, valid_mask, rows, D_MODEL)?;

        let mut dffn_down = env.alloc_uninit_f32(rows * D_MODEL)?;
        {
            let w_n4 = self.params.w_f32.slice(blk.norm_ffn_out.range());
            let mut dw_n4 = self.params.grad_f32.slice_mut(blk.norm_ffn_out.range());
            if (resid_scale - 1.0).abs() < 1e-6 {
                kernels.rmsnorm_bwd(
                    env,
                    &dy,
                    &cache.ffn_down,
                    &w_n4,
                    &cache.inv_rms_ffn_out,
                    &mut dffn_down,
                    &mut dw_n4,
                    rows,
                    D_MODEL,
                )?;
            } else {
                let mut dffn_norm = env.alloc_uninit_f32(rows * D_MODEL)?;
                env.stream.memcpy_dtod(&dy, &mut dffn_norm)?;
                self.ops.scale_inplace_f32(env, &mut dffn_norm, resid_scale, rows * D_MODEL)?;
                kernels.rmsnorm_bwd(
                    env,
                    &dffn_norm,
                    &cache.ffn_down,
                    &w_n4,
                    &cache.inv_rms_ffn_out,
                    &mut dffn_down,
                    &mut dw_n4,
                    rows,
                    D_MODEL,
                )?;
            }
        }

        let mut dffn_swi = env.alloc_uninit_f32(rows * D_FF)?;
        match precision {
            PrecisionMode::F32Strict => {
                self.linear_bwd(
                    env,
                    kernels,
                    &dffn_down,
                    cache.ffn_swi.as_ref().unwrap(),
                    blk.w_down,
                    rows,
                    &mut dffn_swi,
                    0.0,
                    precision,
                )?;
            }
            PrecisionMode::Bf16TensorCore => {
                let mut ddown_bf = env.alloc_bf16_uninit(rows * D_MODEL)?;
                kernels.f32_to_bf16(env, &dffn_down, &mut ddown_bf, rows * D_MODEL)?;
                let wd = self.params.w_bf16.slice(blk.w_down.range());
                env.gemm_bf16_to_f32(false, false, rows, D_FF, D_MODEL, 1.0, &ddown_bf, &wd, 0.0, &mut dffn_swi)?;
                let mut dwd = self.params.grad_f32.slice_mut(blk.w_down.range());
                env.gemm_bf16_to_f32(
                    true,
                    false,
                    D_MODEL,
                    D_FF,
                    rows,
                    1.0,
                    &ddown_bf,
                    cache.swi_bf.as_ref().unwrap(),
                    1.0,
                    &mut dwd,
                )?;
            }
        }

        let mut dffn_u = env.alloc_uninit_f32(rows * D_FF)?;
        let mut dffn_v = env.alloc_uninit_f32(rows * D_FF)?;
        kernels.swiglu_bwd(env, &dffn_swi, &cache.ffn_u, &cache.ffn_v, &mut dffn_u, &mut dffn_v, rows * D_FF)?;

        let mut dh_norm2 = env.alloc_uninit_f32(rows * D_MODEL)?;
        match precision {
            PrecisionMode::F32Strict => {
                let hn2 = cache.h_norm2.as_ref().unwrap();
                self.linear_bwd(env, kernels, &dffn_u, hn2, blk.w_gate, rows, &mut dh_norm2, 0.0, precision)?;
                self.linear_bwd(env, kernels, &dffn_v, hn2, blk.w_up, rows, &mut dh_norm2, 1.0, precision)?;
            }
            PrecisionMode::Bf16TensorCore => {
                let hn2_bf = cache.hn2_bf.as_ref().unwrap();
                let mut du_bf = env.alloc_bf16_uninit(rows * D_FF)?;
                let mut dv_bf = env.alloc_bf16_uninit(rows * D_FF)?;
                kernels.f32_to_bf16(env, &dffn_u, &mut du_bf, rows * D_FF)?;
                kernels.f32_to_bf16(env, &dffn_v, &mut dv_bf, rows * D_FF)?;
                let wg = self.params.w_bf16.slice(blk.w_gate.range());
                let wu = self.params.w_bf16.slice(blk.w_up.range());
                env.gemm_bf16_to_f32(false, false, rows, D_MODEL, D_FF, 1.0, &du_bf, &wg, 0.0, &mut dh_norm2)?;
                env.gemm_bf16_to_f32(false, false, rows, D_MODEL, D_FF, 1.0, &dv_bf, &wu, 1.0, &mut dh_norm2)?;
                {
                    let mut dwg = self.params.grad_f32.slice_mut(blk.w_gate.range());
                    env.gemm_bf16_to_f32(true, false, D_FF, D_MODEL, rows, 1.0, &du_bf, hn2_bf, 1.0, &mut dwg)?;
                }
                {
                    let mut dwu = self.params.grad_f32.slice_mut(blk.w_up.range());
                    env.gemm_bf16_to_f32(true, false, D_FF, D_MODEL, rows, 1.0, &dv_bf, hn2_bf, 1.0, &mut dwu)?;
                }
            }
        }
        self.ops.apply_token_mask_f32(env, &mut dh_norm2, valid_mask, rows, D_MODEL)?;

        let mut dh_mid_ffn = env.alloc_uninit_f32(rows * D_MODEL)?;
        {
            let w_n3 = self.params.w_f32.slice(blk.norm_ffn_in.range());
            let mut dw_n3 = self.params.grad_f32.slice_mut(blk.norm_ffn_in.range());
            kernels.rmsnorm_bwd(
                env,
                &dh_norm2,
                &cache.h_mid,
                &w_n3,
                &cache.inv_rms_ffn_in,
                &mut dh_mid_ffn,
                &mut dw_n3,
                rows,
                D_MODEL,
            )?;
        }
        let mut dh_mid = env.alloc_uninit_f32(rows * D_MODEL)?;
        kernels.add_residual_scaled_f32(env, &dy, &dh_mid_ffn, &mut dh_mid, 1.0, rows * D_MODEL)?;
        self.ops.apply_token_mask_f32(env, &mut dh_mid, valid_mask, rows, D_MODEL)?;

        // Attention sublayer backward
        let mut do_proj = env.alloc_uninit_f32(rows * D_MODEL)?;
        {
            let w_n2 = self.params.w_f32.slice(blk.norm_attn_out.range());
            let mut dw_n2 = self.params.grad_f32.slice_mut(blk.norm_attn_out.range());
            if (resid_scale - 1.0).abs() < 1e-6 {
                kernels.rmsnorm_bwd(
                    env,
                    &dh_mid,
                    &cache.o_proj,
                    &w_n2,
                    &cache.inv_rms_attn_out,
                    &mut do_proj,
                    &mut dw_n2,
                    rows,
                    D_MODEL,
                )?;
            } else {
                let mut do_norm = env.alloc_uninit_f32(rows * D_MODEL)?;
                env.stream.memcpy_dtod(&dh_mid, &mut do_norm)?;
                self.ops.scale_inplace_f32(env, &mut do_norm, resid_scale, rows * D_MODEL)?;
                kernels.rmsnorm_bwd(
                    env,
                    &do_norm,
                    &cache.o_proj,
                    &w_n2,
                    &cache.inv_rms_attn_out,
                    &mut do_proj,
                    &mut dw_n2,
                    rows,
                    D_MODEL,
                )?;
            }
        }

        let mut dattn_out = env.alloc_uninit_f32(rows * D_MODEL)?;
        let scale = 1.0 / (D_H as f32).sqrt();
        let mut dx_norm1 = env.alloc_uninit_f32(rows * D_MODEL)?;
        match precision {
            PrecisionMode::F32Strict => {
                let ao = cache.attn_out.as_ref().unwrap();
                self.linear_bwd(env, kernels, &do_proj, ao, blk.w_o, rows, &mut dattn_out, 0.0, precision)?;
                if let (Some(l), Some(mid_o)) = (lora, cache.lora_mid_o.as_ref()) {
                    self.lora_bwd(env, kernels, &do_proj, ao, mid_o, l.o_a, l.o_b, rows, &mut dattn_out, precision)?;
                }
                let mut dq = env.alloc_f32(rows * D_MODEL)?;
                let mut dk = env.alloc_f32(rows * D_KV)?;
                let mut dv = env.alloc_f32(rows * D_KV)?;
                kernels.entity_fa2_bwd_dq_dkdv_f32(
                    env,
                    cache.q.as_ref().unwrap(),
                    cache.k.as_ref().unwrap(),
                    cache.v.as_ref().unwrap(),
                    ao,
                    &dattn_out,
                    &cache.lse,
                    valid_mask,
                    &mut dq,
                    &mut dk,
                    &mut dv,
                    b,
                    H_Q,
                    H_KV,
                    scale,
                )?;
                let xn1 = cache.x_norm1.as_ref().unwrap();
                self.linear_bwd(env, kernels, &dq, xn1, blk.w_q, rows, &mut dx_norm1, 0.0, precision)?;
                self.linear_bwd(env, kernels, &dk, xn1, blk.w_k, rows, &mut dx_norm1, 1.0, precision)?;
                self.linear_bwd(env, kernels, &dv, xn1, blk.w_v, rows, &mut dx_norm1, 1.0, precision)?;
                if let Some(l) = lora {
                    if let Some(mq) = cache.lora_mid_q.as_ref() {
                        self.lora_bwd(env, kernels, &dq, xn1, mq, l.q_a, l.q_b, rows, &mut dx_norm1, precision)?;
                    }
                    if let Some(mk) = cache.lora_mid_k.as_ref() {
                        self.lora_bwd(env, kernels, &dk, xn1, mk, l.k_a, l.k_b, rows, &mut dx_norm1, precision)?;
                    }
                    if let Some(mv) = cache.lora_mid_v.as_ref() {
                        self.lora_bwd(env, kernels, &dv, xn1, mv, l.v_a, l.v_b, rows, &mut dx_norm1, precision)?;
                    }
                }
            }
            PrecisionMode::Bf16TensorCore => {
                // Cast do_proj ONCE and reuse cached o_bf directly for w_o, lora_o, and FA-2 backward!
                let o_bf = cache.o_bf.as_ref().unwrap();
                let mut do_proj_bf = env.alloc_bf16_uninit(rows * D_MODEL)?;
                kernels.f32_to_bf16(env, &do_proj, &mut do_proj_bf, rows * D_MODEL)?;
                let wo = self.params.w_bf16.slice(blk.w_o.range());
                env.gemm_bf16_to_f32(false, false, rows, D_MODEL, D_MODEL, 1.0, &do_proj_bf, &wo, 0.0, &mut dattn_out)?;
                {
                    let mut dwo = self.params.grad_f32.slice_mut(blk.w_o.range());
                    env.gemm_bf16_to_f32(true, false, D_MODEL, D_MODEL, rows, 1.0, &do_proj_bf, o_bf, 1.0, &mut dwo)?;
                }
                if let (Some(l), Some(mid_o)) = (lora, cache.lora_mid_o.as_ref()) {
                    let mut mid_bf = env.alloc_bf16_uninit(rows * LORA_RANK)?;
                    let mut dmid_f = env.alloc_uninit_f32(rows * LORA_RANK)?;
                    let mut dmid_bf = env.alloc_bf16_uninit(rows * LORA_RANK)?;
                    kernels.f32_to_bf16(env, mid_o, &mut mid_bf, rows * LORA_RANK)?;
                    let wb = self.params.w_bf16.slice(l.o_b.range());
                    env.gemm_bf16_to_f32(false, false, rows, LORA_RANK, D_MODEL, 1.0, &do_proj_bf, &wb, 0.0, &mut dmid_f)?;
                    {
                        let mut dwb = self.params.grad_f32.slice_mut(l.o_b.range());
                        env.gemm_bf16_to_f32(true, false, D_MODEL, LORA_RANK, rows, 1.0, &do_proj_bf, &mid_bf, 1.0, &mut dwb)?;
                    }
                    kernels.f32_to_bf16(env, &dmid_f, &mut dmid_bf, rows * LORA_RANK)?;
                    let wa = self.params.w_bf16.slice(l.o_a.range());
                    env.gemm_bf16_to_f32(false, false, rows, D_MODEL, LORA_RANK, 1.0, &dmid_bf, &wa, 1.0, &mut dattn_out)?;
                    {
                        let mut dwa = self.params.grad_f32.slice_mut(l.o_a.range());
                        env.gemm_bf16_to_f32(true, false, LORA_RANK, D_MODEL, rows, 1.0, &dmid_bf, o_bf, 1.0, &mut dwa)?;
                    }
                }

                let mut do_bf = env.alloc_bf16_uninit(rows * D_MODEL)?;
                let mut dq_bf = env.alloc_bf16_uninit(rows * D_MODEL)?;
                let mut dk_bf = env.alloc_bf16_uninit(rows * D_KV)?;
                let mut dv_bf = env.alloc_bf16_uninit(rows * D_KV)?;
                kernels.f32_to_bf16(env, &dattn_out, &mut do_bf, rows * D_MODEL)?;
                kernels.entity_fa2_bwd_dq_dkdv_bf16(
                    env,
                    cache.q_bf.as_ref().unwrap(),
                    cache.k_bf.as_ref().unwrap(),
                    cache.v_bf.as_ref().unwrap(),
                    o_bf,
                    &do_bf,
                    &cache.lse,
                    valid_mask,
                    &mut dq_bf,
                    &mut dk_bf,
                    &mut dv_bf,
                    b,
                    H_Q,
                    H_KV,
                    scale,
                )?;
                let xn1_bf = cache.xn1_bf.as_ref().unwrap();
                let wq = self.params.w_bf16.slice(blk.w_q.range());
                let wk = self.params.w_bf16.slice(blk.w_k.range());
                let wv = self.params.w_bf16.slice(blk.w_v.range());
                env.gemm_bf16_to_f32(false, false, rows, D_MODEL, D_MODEL, 1.0, &dq_bf, &wq, 0.0, &mut dx_norm1)?;
                env.gemm_bf16_to_f32(false, false, rows, D_MODEL, D_KV, 1.0, &dk_bf, &wk, 1.0, &mut dx_norm1)?;
                env.gemm_bf16_to_f32(false, false, rows, D_MODEL, D_KV, 1.0, &dv_bf, &wv, 1.0, &mut dx_norm1)?;
                {
                    let mut dwq = self.params.grad_f32.slice_mut(blk.w_q.range());
                    env.gemm_bf16_to_f32(true, false, D_MODEL, D_MODEL, rows, 1.0, &dq_bf, xn1_bf, 1.0, &mut dwq)?;
                }
                {
                    let mut dwk = self.params.grad_f32.slice_mut(blk.w_k.range());
                    env.gemm_bf16_to_f32(true, false, D_KV, D_MODEL, rows, 1.0, &dk_bf, xn1_bf, 1.0, &mut dwk)?;
                }
                {
                    let mut dwv = self.params.grad_f32.slice_mut(blk.w_v.range());
                    env.gemm_bf16_to_f32(true, false, D_KV, D_MODEL, rows, 1.0, &dv_bf, xn1_bf, 1.0, &mut dwv)?;
                }
                if let Some(l) = lora {
                    let mut dmid_f = env.alloc_uninit_f32(rows * LORA_RANK)?;
                    let mut dmid_bf = env.alloc_bf16_uninit(rows * LORA_RANK)?;
                    let mut mid_bf = env.alloc_bf16_uninit(rows * LORA_RANK)?;
                    for (d_bf, out_d, mid_opt, a_sl, b_sl) in [
                        (&dq_bf, D_MODEL, cache.lora_mid_q.as_ref(), l.q_a, l.q_b),
                        (&dk_bf, D_KV, cache.lora_mid_k.as_ref(), l.k_a, l.k_b),
                        (&dv_bf, D_KV, cache.lora_mid_v.as_ref(), l.v_a, l.v_b),
                    ] {
                        if let Some(mid) = mid_opt {
                            kernels.f32_to_bf16(env, mid, &mut mid_bf, rows * LORA_RANK)?;
                            let wb = self.params.w_bf16.slice(b_sl.range());
                            env.gemm_bf16_to_f32(false, false, rows, LORA_RANK, out_d, 1.0, d_bf, &wb, 0.0, &mut dmid_f)?;
                            {
                                let mut dwb = self.params.grad_f32.slice_mut(b_sl.range());
                                env.gemm_bf16_to_f32(true, false, out_d, LORA_RANK, rows, 1.0, d_bf, &mid_bf, 1.0, &mut dwb)?;
                            }
                            kernels.f32_to_bf16(env, &dmid_f, &mut dmid_bf, rows * LORA_RANK)?;
                            let wa = self.params.w_bf16.slice(a_sl.range());
                            env.gemm_bf16_to_f32(false, false, rows, D_MODEL, LORA_RANK, 1.0, &dmid_bf, &wa, 1.0, &mut dx_norm1)?;
                            {
                                let mut dwa = self.params.grad_f32.slice_mut(a_sl.range());
                                env.gemm_bf16_to_f32(true, false, LORA_RANK, D_MODEL, rows, 1.0, &dmid_bf, xn1_bf, 1.0, &mut dwa)?;
                            }
                        }
                    }
                }
            }
        }
        self.ops.apply_token_mask_f32(env, &mut dx_norm1, valid_mask, rows, D_MODEL)?;

        let mut dx_attn = env.alloc_uninit_f32(rows * D_MODEL)?;
        {
            let w_n1 = self.params.w_f32.slice(blk.norm_attn_in.range());
            let mut dw_n1 = self.params.grad_f32.slice_mut(blk.norm_attn_in.range());
            kernels.rmsnorm_bwd(
                env,
                &dx_norm1,
                &cache.x_in,
                &w_n1,
                &cache.inv_rms_attn_in,
                &mut dx_attn,
                &mut dw_n1,
                rows,
                D_MODEL,
            )?;
        }
        let mut dx = env.alloc_uninit_f32(rows * D_MODEL)?;
        kernels.add_residual_scaled_f32(env, &dh_mid, &dx_attn, &mut dx, 1.0, rows * D_MODEL)?;
        self.ops.apply_token_mask_f32(env, &mut dx, valid_mask, rows, D_MODEL)?;
        Ok(dx)
    }

    // =========================================================================
    // Two-layer SiLU MLP Head Forward & Backward (FP32 exact)
    // =========================================================================

    fn mlp_head_fwd(
        &self,
        env: &CudaEnv,
        kernels: &KernelBank,
        x: &CudaSlice<f32>,
        mlp: &MlpHeadLayout,
        b: usize,
    ) -> Result<(CudaSlice<f32>, MlpCache)> {
        let hid_d = mlp.w1.rows;
        let out_d = mlp.w2.rows;
        let mut hid_pre = env.alloc_f32(b * hid_d)?;
        self.linear_fwd(env, kernels, x, mlp.w1, b, &mut hid_pre, 0.0, PrecisionMode::F32Strict)?;
        {
            let b1 = self.params.w_f32.slice(mlp.b1.range());
            self.ops.add_bias_f32(env, &mut hid_pre, &b1, b, hid_d)?;
        }
        let mut hid = env.alloc_f32(b * hid_d)?;
        self.ops.silu_fwd_f32(env, &hid_pre, &mut hid, b * hid_d)?;

        let mut out = env.alloc_f32(b * out_d)?;
        self.linear_fwd(env, kernels, &hid, mlp.w2, b, &mut out, 0.0, PrecisionMode::F32Strict)?;
        {
            let b2 = self.params.w_f32.slice(mlp.b2.range());
            self.ops.add_bias_f32(env, &mut out, &b2, b, out_d)?;
        }
        Ok((out, MlpCache { hid_pre, hid }))
    }

    #[allow(clippy::too_many_arguments)]
    fn mlp_head_bwd(
        &mut self,
        env: &CudaEnv,
        kernels: &KernelBank,
        dout: &CudaSlice<f32>,
        x: &CudaSlice<f32>,
        mlp: &MlpHeadLayout,
        cache: &MlpCache,
        b: usize,
        dx: &mut CudaSlice<f32>,
        dx_beta: f32,
    ) -> Result<()> {
        let hid_d = mlp.w1.rows;
        let out_d = mlp.w2.rows;
        {
            let mut db2 = self.params.grad_f32.slice_mut(mlp.b2.range());
            self.ops.bias_bwd_f32(env, dout, &mut db2, b, out_d)?;
        }
        let mut dhid = env.alloc_f32(b * hid_d)?;
        self.linear_bwd(env, kernels, dout, &cache.hid, mlp.w2, b, &mut dhid, 0.0, PrecisionMode::F32Strict)?;
        let mut dhid_pre = env.alloc_f32(b * hid_d)?;
        self.ops.silu_bwd_f32(env, &dhid, &cache.hid_pre, &mut dhid_pre, b * hid_d)?;
        {
            let mut db1 = self.params.grad_f32.slice_mut(mlp.b1.range());
            self.ops.bias_bwd_f32(env, &dhid_pre, &mut db1, b, hid_d)?;
        }
        self.linear_bwd(env, kernels, &dhid_pre, x, mlp.w1, b, dx, dx_beta, PrecisionMode::F32Strict)
    }

    // =========================================================================
    // Complete Forward Pass (`Spec 02 §3.1`)
    // =========================================================================

    pub fn forward(
        &self,
        env: &CudaEnv,
        kernels: &KernelBank,
        input: &BrainInputBatch,
        loop_ctrl: LoopControl,
    ) -> Result<BrainForwardTrace> {
        let b = input.batch_size;
        let rows = b * N_TOKENS;
        let layout = &self.params.layout;
        let prec = self.precision;

        // 1. Entity Tokenizers + Type Embedding + Per-Type RMSNorm
        let mut enc_pre_norm = env.alloc_f32(rows * D_MODEL)?;
        {
            let w = self.params.w_f32.slice(layout.enc_w.range());
            let bias = self.params.w_f32.slice(layout.enc_b.range());
            let te = self.params.w_f32.slice(layout.type_embed.range());
            self.ops.entity_encode_fwd_f32(
                env,
                &input.x_in,
                &input.entity_types,
                &input.valid_mask,
                &w,
                &bias,
                &te,
                &mut enc_pre_norm,
                rows,
                ENC_IN_DIM,
                D_MODEL,
            )?;
        }
        let mut e0 = env.alloc_f32(rows * D_MODEL)?;
        let mut enc_inv_rms = env.alloc_f32(rows)?;
        {
            let wn = self.params.w_f32.slice(layout.enc_norm.range());
            self.ops.entity_type_rmsnorm_fwd_f32(
                env,
                &enc_pre_norm,
                &input.entity_types,
                &input.valid_mask,
                &wn,
                &mut e0,
                &mut enc_inv_rms,
                rows,
                D_MODEL,
                RMS_EPS,
            )?;
        }

        // 2. Prelude (2 Transformer blocks)
        let (h_p1, pre0_cache) = self.block_fwd(
            env,
            kernels,
            &e0,
            &input.valid_mask,
            &layout.prelude[0],
            None,
            b,
            1.0,
            prec,
            None,
        )?;
        let (h_pre, pre1_cache) = self.block_fwd(
            env,
            kernels,
            &h_p1,
            &input.valid_mask,
            &layout.prelude[1],
            None,
            b,
            1.0,
            prec,
            None,
        )?;

        // 3. CfC Continuous-Time Temporal Cell + Memory Cross-Inject
        let mut uz = env.alloc_f32(b * 2 * D_MODEL)?;
        self.ops.pool_concat_cfc_in_f32(env, &h_pre, &input.valid_mask, &input.z_prev, &mut uz, b, N_TOKENS, D_MODEL)?;
        let mut cfc_packed = env.alloc_f32(b * 4 * D_MODEL)?;
        self.linear_fwd(env, kernels, &uz, layout.cfc_w, b, &mut cfc_packed, 0.0, PrecisionMode::F32Strict)?;
        {
            let cb = self.params.w_f32.slice(layout.cfc_b.range());
            self.ops.add_bias_f32(env, &mut cfc_packed, &cb, b, 4 * D_MODEL)?;
        }
        let mut raw_tau = env.alloc_f32(b * D_MODEL)?;
        let mut f_gate = env.alloc_f32(b * D_MODEL)?;
        let mut g1 = env.alloc_f32(b * D_MODEL)?;
        let mut g2 = env.alloc_f32(b * D_MODEL)?;
        self.ops.split_cfc_4_f32(env, &cfc_packed, &mut raw_tau, &mut f_gate, &mut g1, &mut g2, b, D_MODEL)?;

        let mut z_t = env.alloc_f32(b * D_MODEL)?;
        kernels.cfc_step_fwd(env, &raw_tau, &f_gate, &g1, &g2, &input.dt_e, &mut z_t, b, D_MODEL, CFC_TAU_MIN)?;

        let mut z_proj = env.alloc_f32(b * D_MODEL)?;
        self.linear_fwd(env, kernels, &z_t, layout.z_inject_w, b, &mut z_proj, 0.0, PrecisionMode::F32Strict)?;
        {
            let zb = self.params.w_f32.slice(layout.z_inject_b.range());
            self.ops.add_bias_f32(env, &mut z_proj, &zb, b, D_MODEL)?;
        }

        let mut h_curr = env.alloc_f32(rows * D_MODEL)?;
        self.ops.broadcast_add_masked_f32(env, &h_pre, &z_proj, &input.valid_mask, &mut h_curr, b, N_TOKENS, D_MODEL)?;

        // 4. Recurrent Looped Core (`K = k_min..=k_max`, Loop-muP `1/sqrt(k_bar)`)
        let k_min = loop_ctrl.k_min.clamp(1, K_MAX);
        let k_max = loop_ctrl.k_max.clamp(k_min, K_MAX);
        let loop_scale = 1.0 / loop_ctrl.k_bar.max(1.0).sqrt();

        let mut m_prev = env.alloc_f32(rows * D_MODEL)?;
        let mut loop_caches = Vec::with_capacity(k_max);
        let mut prev_probe_host: Option<Vec<f32>> = None;
        let mut last_pass_kl = f32::INFINITY;

        for k in 0..k_max {
            let mut h_before = env.alloc_uninit_f32(rows * D_MODEL)?;
            env.stream.memcpy_dtod(&h_curr, &mut h_before)?;
            let mut m_prev_copy = env.alloc_uninit_f32(rows * D_MODEL)?;
            env.stream.memcpy_dtod(&m_prev, &mut m_prev_copy)?;

            // Inkling 2 Mini zero-init read gate
            let mut h_in = env.alloc_f32(rows * D_MODEL)?;
            {
                let rg1 = self.params.w_f32.slice(layout.inkling_g1[k].range());
                let rg2 = self.params.w_f32.slice(layout.inkling_g2[k].range());
                kernels.inkling_read_gate_fwd(env, &h_curr, &h_pre, &m_prev, &rg1, &rg2, &mut h_in, rows, D_MODEL)?;
            }
            self.ops.apply_token_mask_f32(env, &mut h_in, &input.valid_mask, rows, D_MODEL)?;

            // 2 shared Transformer blocks + per-pass LoRA
            let (h_mid_loop, b0_cache) = self.block_fwd(
                env,
                kernels,
                &h_in,
                &input.valid_mask,
                &layout.loop_blocks[0],
                Some(&layout.lora[k][0]),
                b,
                loop_scale,
                prec,
                None,
            )?;
            let (h_raw, b1_cache) = self.block_fwd(
                env,
                kernels,
                &h_mid_loop,
                &input.valid_mask,
                &layout.loop_blocks[1],
                Some(&layout.lora[k][1]),
                b,
                loop_scale,
                prec,
                None,
            )?;

            // GLM-5.4 conservative per-channel write gate (proj_b = -1.5)
            let mut h_raw_norm = env.alloc_f32(rows * D_MODEL)?;
            let mut glm_inv_rms = env.alloc_f32(rows)?;
            {
                let gn = self.params.w_f32.slice(layout.glm_norm.range());
                kernels.rmsnorm_fwd(env, &h_raw, &gn, &mut h_raw_norm, &mut glm_inv_rms, rows, D_MODEL, RMS_EPS)?;
            }
            let mut gate_logit = env.alloc_f32(rows * D_MODEL)?;
            self.linear_fwd(env, kernels, &h_raw_norm, layout.glm_w, rows, &mut gate_logit, 0.0, prec)?;
            {
                let gb = self.params.w_f32.slice(layout.glm_b.range());
                self.ops.add_bias_f32(env, &mut gate_logit, &gb, rows, D_MODEL)?;
            }
            let mut h_next = env.alloc_f32(rows * D_MODEL)?;
            kernels.glm_write_gate_fwd(
                env,
                &h_curr,
                &h_raw,
                &gate_logit,
                &mut h_next,
                rows,
                D_MODEL,
                D_MODEL,
                GLM_WRITE_GATE_BIAS,
            )?;
            self.ops.apply_token_mask_f32(env, &mut h_next, &input.valid_mask, rows, D_MODEL)?;

            loop_caches.push(LoopPassCache {
                pass_idx: k,
                h_before,
                m_prev: m_prev_copy,
                h_in,
                block0: b0_cache,
                block1: b1_cache,
                h_raw,
                h_raw_norm,
                glm_inv_rms,
                gate_logit,
            });

            env.stream.memcpy_dtod(&h_next, &mut m_prev)?;
            h_curr = h_next;

            // Optional EVC adaptive early exit after k_min passes
            if loop_ctrl.evc_early_exit && (k + 1) < k_max {
                let mut ego_k = env.alloc_f32(b * D_MODEL)?;
                self.ops.extract_ego_only_f32(env, &h_curr, &mut ego_k, b, N_TOKENS, D_MODEL)?;
                let mut probe = env.alloc_f32(b * ACTOR_OUT)?;
                self.linear_fwd(env, kernels, &ego_k, layout.exit_probe_w, b, &mut probe, 0.0, PrecisionMode::F32Strict)?;
                {
                    let pb = self.params.w_f32.slice(layout.exit_probe_b.range());
                    self.ops.add_bias_f32(env, &mut probe, &pb, b, ACTOR_OUT)?;
                }
                let probe_host = env.stream.clone_dtoh(&probe)?;
                if let Some(prev) = prev_probe_host.as_ref() {
                    last_pass_kl = probe_mean_kl(prev, &probe_host);
                    if (k + 1) >= k_min && last_pass_kl < loop_ctrl.evc_kl_thresh {
                        break;
                    }
                }
                prev_probe_host = Some(probe_host);
            }
        }
        let k_executed = loop_caches.len();

        // 5. Coda (1 Transformer block + final RMSNorm)
        let mut coda_attn_weights = if loop_ctrl.record_attn_weights {
            Some(env.alloc_f32(b * H_Q * N_TOKENS * N_TOKENS)?)
        } else {
            None
        };
        let (h_coda_pre_norm, coda_cache) = self.block_fwd(
            env,
            kernels,
            &h_curr,
            &input.valid_mask,
            &layout.coda,
            None,
            b,
            1.0,
            prec,
            coda_attn_weights.as_mut(),
        )?;
        let mut h_out = env.alloc_f32(rows * D_MODEL)?;
        let mut coda_inv_rms = env.alloc_f32(rows)?;
        {
            let cn = self.params.w_f32.slice(layout.coda_final_norm.range());
            kernels.rmsnorm_fwd(env, &h_coda_pre_norm, &cn, &mut h_out, &mut coda_inv_rms, rows, D_MODEL, RMS_EPS)?;
        }
        self.ops.apply_token_mask_f32(env, &mut h_out, &input.valid_mask, rows, D_MODEL)?;

        let mut h_ego = env.alloc_f32(b * H_EGO_DIM)?;
        self.ops.extract_ego_concat_f32(env, &h_out, &z_t, &mut h_ego, b, N_TOKENS, D_MODEL)?;

        // 6. Specialized Heads
        let (actor_h_out, actor_h_cache) = self.mlp_head_fwd(env, kernels, &h_ego, &layout.actor_h, b)?;
        let (actor_g_out, actor_g_cache) = self.mlp_head_fwd(env, kernels, &h_ego, &layout.actor_g, b)?;
        let (critic_proxy_logits, critic_proxy_cache) =
            self.mlp_head_fwd(env, kernels, &h_ego, &layout.critic_proxy, b)?;
        let (critic_canon_logits, critic_canon_cache) =
            self.mlp_head_fwd(env, kernels, &h_ego, &layout.critic_canon, b)?;
        let (veto_ponder_out, vp_cache) =
            self.mlp_head_fwd(env, kernels, &h_ego, &layout.veto_ponder, b)?;

        let mut v_proxy = env.alloc_f32(b)?;
        let mut v_canon = env.alloc_f32(b)?;
        self.ops.hl_gauss_critic_fwd_bwd(
            env,
            &critic_proxy_logits,
            None,
            &mut v_proxy,
            None,
            None,
            b,
            CRITIC_BINS,
            CRITIC_V_MIN,
            CRITIC_V_MAX,
            CRITIC_SIGMA,
            1.0,
        )?;
        self.ops.hl_gauss_critic_fwd_bwd(
            env,
            &critic_canon_logits,
            None,
            &mut v_canon,
            None,
            None,
            b,
            CRITIC_BINS,
            CRITIC_V_MIN,
            CRITIC_V_MAX,
            CRITIC_SIGMA,
            1.0,
        )?;

        Ok(BrainForwardTrace {
            batch_size: b,
            precision: prec,
            k_executed,
            k_bar: loop_ctrl.k_bar,
            last_pass_kl,
            enc_pre_norm,
            enc_inv_rms,
            prelude_caches: [pre0_cache, pre1_cache],
            h_pre,
            uz,
            raw_tau,
            f_gate,
            g1,
            g2,
            z_t,
            loop_caches,
            coda_cache,
            h_coda_pre_norm,
            coda_inv_rms,
            h_ego,
            actor_h_cache,
            actor_h_out,
            actor_g_cache,
            actor_g_out,
            critic_proxy_cache,
            critic_proxy_logits,
            v_proxy,
            critic_canon_cache,
            critic_canon_logits,
            v_canon,
            vp_cache,
            veto_ponder_out,
            coda_attn_weights,
        })
    }

    // =========================================================================
    // Cerebellar Forward World Model Forward & Backward
    // =========================================================================

    pub fn forward_world_model(
        &self,
        env: &CudaEnv,
        kernels: &KernelBank,
        h_ego: &CudaSlice<f32>,
        act_dt: &CudaSlice<f32>, // [B, 12]: 6 cont + 5 bin + 1 dt_pred
        b: usize,
    ) -> Result<WorldModelTrace> {
        let mut wm_in = env.alloc_f32(b * WORLD_IN_DIM)?;
        self.ops.concat_wm_in_f32(env, h_ego, act_dt, &mut wm_in, b, H_EGO_DIM, WORLD_AUX_DIM)?;
        let layout = self.params.layout.world_model;
        let (pred, cache) = self.mlp_head_fwd(env, kernels, &wm_in, &layout, b)?;
        Ok(WorldModelTrace {
            batch_size: b,
            wm_in,
            cache,
            pred,
        })
    }

    /// Backprop through Cerebellar World Model into `world_model` weights and return `dh_ego [B, 512]`.
    pub fn backward_world_model(
        &mut self,
        env: &CudaEnv,
        kernels: &KernelBank,
        wm_trace: &WorldModelTrace,
        d_pred: &CudaSlice<f32>,
    ) -> Result<CudaSlice<f32>> {
        let b = wm_trace.batch_size;
        let layout = self.params.layout.world_model;
        let mut dwm_in = env.alloc_f32(b * WORLD_IN_DIM)?;
        self.mlp_head_bwd(
            env,
            kernels,
            d_pred,
            &wm_trace.wm_in,
            &layout,
            &wm_trace.cache,
            b,
            &mut dwm_in,
            0.0,
        )?;
        let mut dh_ego = env.alloc_f32(b * H_EGO_DIM)?;
        self.ops.slice_dwm_in_to_dego_f32(env, &dwm_in, &mut dh_ego, b, H_EGO_DIM, WORLD_AUX_DIM)?;
        Ok(dh_ego)
    }

    // =========================================================================
    // Complete Exact Full-BPTT Backward Pass (`KS-4` verified <= 1e-3)
    // =========================================================================

    /// Head-only backward for `critic_proxy` and `critic_canon` — leaves the shared Transformer+CfC
    /// trunk and both actors 100% untouched during stage-transition critic recalibration (`10x` faster,
    /// zero policy drift!).
    pub fn backward_critics_only(
        &mut self,
        env: &CudaEnv,
        kernels: &KernelBank,
        trace: &BrainForwardTrace,
        d_critic_proxy_logits: Option<&CudaSlice<f32>>,
        d_critic_canon_logits: Option<&CudaSlice<f32>>,
    ) -> Result<()> {
        let b = trace.batch_size;
        let layout = self.params.layout.clone();
        let mut dh_discard = env.alloc_f32(b * H_EGO_DIM)?;
        if let Some(d_cp) = d_critic_proxy_logits {
            self.mlp_head_bwd(
                env,
                kernels,
                d_cp,
                &trace.h_ego,
                &layout.critic_proxy,
                &trace.critic_proxy_cache,
                b,
                &mut dh_discard,
                0.0,
            )?;
        }
        if let Some(d_cc) = d_critic_canon_logits {
            self.mlp_head_bwd(
                env,
                kernels,
                d_cc,
                &trace.h_ego,
                &layout.critic_canon,
                &trace.critic_canon_cache,
                b,
                &mut dh_discard,
                0.0,
            )?;
        }
        Ok(())
    }

    /// Fast head-only forward directly from rollout-cached `h_ego [B, 512]` (skips Transformer+CfC
    /// recomputation when trunk is frozen -> `~30x` faster critic warmup & Gear-1 head adaptation!).
    pub fn forward_heads_from_hego(
        &self,
        env: &CudaEnv,
        kernels: &KernelBank,
        h_ego: &CudaSlice<f32>,
        b: usize,
    ) -> Result<HeadsOnlyTrace> {
        let layout = &self.params.layout;
        let (actor_h_out, actor_h_cache) = self.mlp_head_fwd(env, kernels, h_ego, &layout.actor_h, b)?;
        let (actor_g_out, actor_g_cache) = self.mlp_head_fwd(env, kernels, h_ego, &layout.actor_g, b)?;
        let (critic_proxy_logits, critic_proxy_cache) =
            self.mlp_head_fwd(env, kernels, h_ego, &layout.critic_proxy, b)?;
        let (critic_canon_logits, critic_canon_cache) =
            self.mlp_head_fwd(env, kernels, h_ego, &layout.critic_canon, b)?;
        Ok(HeadsOnlyTrace {
            batch_size: b,
            actor_h_cache,
            actor_h_out,
            actor_g_cache,
            actor_g_out,
            critic_proxy_cache,
            critic_proxy_logits,
            critic_canon_cache,
            critic_canon_logits,
        })
    }

    /// Fast head-only backward directly from cached `h_ego` + [`HeadsOnlyTrace`].
    #[allow(clippy::too_many_arguments)]
    pub fn backward_heads_from_hego(
        &mut self,
        env: &CudaEnv,
        kernels: &KernelBank,
        h_ego: &CudaSlice<f32>,
        trace: &HeadsOnlyTrace,
        d_actor_h: Option<&CudaSlice<f32>>,
        d_actor_g: Option<&CudaSlice<f32>>,
        d_critic_proxy_logits: Option<&CudaSlice<f32>>,
        d_critic_canon_logits: Option<&CudaSlice<f32>>,
    ) -> Result<()> {
        let b = trace.batch_size;
        let layout = self.params.layout.clone();
        let mut dh_discard = env.alloc_uninit_f32(b * H_EGO_DIM)?;
        if let Some(d_ah) = d_actor_h {
            self.mlp_head_bwd(env, kernels, d_ah, h_ego, &layout.actor_h, &trace.actor_h_cache, b, &mut dh_discard, 0.0)?;
        }
        if let Some(d_ag) = d_actor_g {
            self.mlp_head_bwd(env, kernels, d_ag, h_ego, &layout.actor_g, &trace.actor_g_cache, b, &mut dh_discard, 0.0)?;
        }
        if let Some(d_cp) = d_critic_proxy_logits {
            self.mlp_head_bwd(env, kernels, d_cp, h_ego, &layout.critic_proxy, &trace.critic_proxy_cache, b, &mut dh_discard, 0.0)?;
        }
        if let Some(d_cc) = d_critic_canon_logits {
            self.mlp_head_bwd(env, kernels, d_cc, h_ego, &layout.critic_canon, &trace.critic_canon_cache, b, &mut dh_discard, 0.0)?;
        }
        Ok(())
    }

    /// Head-only backward for BOTH actors and critics — skips full Transformer+CfC BPTT (`~5x` faster)
    /// and leaves pretrained `S0` Transformer trunk weights 100% frozen when `trunk_lr_scale == 0.0`.
    #[allow(clippy::too_many_arguments)]
    pub fn backward_heads_only(
        &mut self,
        env: &CudaEnv,
        kernels: &KernelBank,
        trace: &BrainForwardTrace,
        d_actor_h: Option<&CudaSlice<f32>>,
        d_actor_g: Option<&CudaSlice<f32>>,
        d_critic_proxy_logits: Option<&CudaSlice<f32>>,
        d_critic_canon_logits: Option<&CudaSlice<f32>>,
    ) -> Result<()> {
        let b = trace.batch_size;
        let layout = self.params.layout.clone();
        let mut dh_discard = env.alloc_f32(b * H_EGO_DIM)?;
        if let Some(d_ah) = d_actor_h {
            self.mlp_head_bwd(env, kernels, d_ah, &trace.h_ego, &layout.actor_h, &trace.actor_h_cache, b, &mut dh_discard, 0.0)?;
        }
        if let Some(d_ag) = d_actor_g {
            self.mlp_head_bwd(env, kernels, d_ag, &trace.h_ego, &layout.actor_g, &trace.actor_g_cache, b, &mut dh_discard, 0.0)?;
        }
        if let Some(d_cp) = d_critic_proxy_logits {
            self.mlp_head_bwd(env, kernels, d_cp, &trace.h_ego, &layout.critic_proxy, &trace.critic_proxy_cache, b, &mut dh_discard, 0.0)?;
        }
        if let Some(d_cc) = d_critic_canon_logits {
            self.mlp_head_bwd(env, kernels, d_cc, &trace.h_ego, &layout.critic_canon, &trace.critic_canon_cache, b, &mut dh_discard, 0.0)?;
        }
        Ok(())
    }

    pub fn backward(
        &mut self,
        env: &CudaEnv,
        kernels: &KernelBank,
        input: &BrainInputBatch,
        trace: &BrainForwardTrace,
        grads: &BrainHeadGradients<'_>,
    ) -> Result<CudaSlice<f32>> {
        let b = trace.batch_size;
        let rows = b * N_TOKENS;
        let prec = trace.precision;
        let layout = self.params.layout.clone();

        let wm_s = grads.wm_trunk_scale.unwrap_or(1.0);
        let ah_s = grads.actor_h_trunk_scale.unwrap_or(1.0);
        let cr_s = grads.critic_trunk_scale.unwrap_or(1.0);

        let mut dh_ego = env.alloc_f32(b * H_EGO_DIM)?;
        if let Some(extra) = grads.d_h_ego_extra {
            if wm_s != 0.0 {
                self.ops.add_inplace_f32(env, &mut dh_ego, extra, wm_s, b * H_EGO_DIM)?;
            }
        }

        // 6. Specialized Heads Backward
        if let Some(d_ah) = grads.d_actor_h {
            if (ah_s - 1.0).abs() < 1e-6 {
                self.mlp_head_bwd(
                    env,
                    kernels,
                    d_ah,
                    &trace.h_ego,
                    &layout.actor_h,
                    &trace.actor_h_cache,
                    b,
                    &mut dh_ego,
                    1.0,
                )?;
            } else {
                let mut dh_tmp = env.alloc_f32(b * H_EGO_DIM)?;
                self.mlp_head_bwd(
                    env,
                    kernels,
                    d_ah,
                    &trace.h_ego,
                    &layout.actor_h,
                    &trace.actor_h_cache,
                    b,
                    &mut dh_tmp,
                    0.0,
                )?;
                if ah_s != 0.0 {
                    self.ops.add_inplace_f32(env, &mut dh_ego, &dh_tmp, ah_s, b * H_EGO_DIM)?;
                }
            }
        }
        if let Some(d_ag) = grads.d_actor_g {
            self.mlp_head_bwd(
                env,
                kernels,
                d_ag,
                &trace.h_ego,
                &layout.actor_g,
                &trace.actor_g_cache,
                b,
                &mut dh_ego,
                1.0,
            )?;
        }
        if let Some(d_cp) = grads.d_critic_proxy_logits {
            if (cr_s - 1.0).abs() < 1e-6 {
                self.mlp_head_bwd(
                    env,
                    kernels,
                    d_cp,
                    &trace.h_ego,
                    &layout.critic_proxy,
                    &trace.critic_proxy_cache,
                    b,
                    &mut dh_ego,
                    1.0,
                )?;
            } else {
                let mut dh_tmp = env.alloc_f32(b * H_EGO_DIM)?;
                self.mlp_head_bwd(
                    env,
                    kernels,
                    d_cp,
                    &trace.h_ego,
                    &layout.critic_proxy,
                    &trace.critic_proxy_cache,
                    b,
                    &mut dh_tmp,
                    0.0,
                )?;
                if cr_s != 0.0 {
                    self.ops.add_inplace_f32(env, &mut dh_ego, &dh_tmp, cr_s, b * H_EGO_DIM)?;
                }
            }
        }
        if let Some(d_cc) = grads.d_critic_canon_logits {
            if (cr_s - 1.0).abs() < 1e-6 {
                self.mlp_head_bwd(
                    env,
                    kernels,
                    d_cc,
                    &trace.h_ego,
                    &layout.critic_canon,
                    &trace.critic_canon_cache,
                    b,
                    &mut dh_ego,
                    1.0,
                )?;
            } else {
                let mut dh_tmp = env.alloc_f32(b * H_EGO_DIM)?;
                self.mlp_head_bwd(
                    env,
                    kernels,
                    d_cc,
                    &trace.h_ego,
                    &layout.critic_canon,
                    &trace.critic_canon_cache,
                    b,
                    &mut dh_tmp,
                    0.0,
                )?;
                if cr_s != 0.0 {
                    self.ops.add_inplace_f32(env, &mut dh_ego, &dh_tmp, cr_s, b * H_EGO_DIM)?;
                }
            }
        }
        if let Some(d_vp) = grads.d_veto_ponder {
            self.mlp_head_bwd(
                env,
                kernels,
                d_vp,
                &trace.h_ego,
                &layout.veto_ponder,
                &trace.vp_cache,
                b,
                &mut dh_ego,
                1.0,
            )?;
        }

        // Split dh_ego -> dh_out [B, 32, 256] (slot 0) and dz_t [B, 256]
        let mut dh_out = env.alloc_f32(rows * D_MODEL)?;
        let mut dz_t = env.alloc_f32(b * D_MODEL)?;
        if let Some(dz_extra) = grads.d_z_t_extra {
            self.ops.add_inplace_f32(env, &mut dz_t, dz_extra, 1.0, b * D_MODEL)?;
        }
        self.ops.extract_ego_concat_bwd_f32(env, &dh_ego, &mut dh_out, &mut dz_t, b, N_TOKENS, D_MODEL)?;
        self.ops.apply_token_mask_f32(env, &mut dh_out, &input.valid_mask, rows, D_MODEL)?;

        // 5. Coda Final RMSNorm + Coda Block Backward
        let mut dh_coda_pre = env.alloc_f32(rows * D_MODEL)?;
        {
            let cn = self.params.w_f32.slice(layout.coda_final_norm.range());
            let mut dcn = self.params.grad_f32.slice_mut(layout.coda_final_norm.range());
            kernels.rmsnorm_bwd(
                env,
                &dh_out,
                &trace.h_coda_pre_norm,
                &cn,
                &trace.coda_inv_rms,
                &mut dh_coda_pre,
                &mut dcn,
                rows,
                D_MODEL,
            )?;
        }
        let mut dh_loop = self.block_bwd(
            env,
            kernels,
            &dh_coda_pre,
            &input.valid_mask,
            &layout.coda,
            None,
            &trace.coda_cache,
            b,
            1.0,
            prec,
        )?;

        // 4. Recurrent Looped Core Exact Full BPTT (`k = K-1 ..= 0`)
        let loop_scale = 1.0 / trace.k_bar.max(1.0).sqrt();
        let mut dm_curr = env.alloc_f32(rows * D_MODEL)?;
        let mut dh_pre_acc = env.alloc_f32(rows * D_MODEL)?;

        for pass in trace.loop_caches.iter().rev() {
            let k = pass.pass_idx;
            // Combine incoming dh_loop + dm_curr (since h_next became both h and m_prev for pass k+1)
            let mut dh_next = env.alloc_uninit_f32(rows * D_MODEL)?;
            env.stream.memcpy_dtod(&dh_loop, &mut dh_next)?;
            self.ops.add_inplace_f32(env, &mut dh_next, &dm_curr, 1.0, rows * D_MODEL)?;
            self.ops.apply_token_mask_f32(env, &mut dh_next, &input.valid_mask, rows, D_MODEL)?;

            // GLM-5.4 write gate backward
            let mut dh_from_glm = env.alloc_f32(rows * D_MODEL)?;
            let mut dh_raw = env.alloc_f32(rows * D_MODEL)?;
            let mut dgate_logit = env.alloc_f32(rows * D_MODEL)?;
            kernels.glm_write_gate_bwd(
                env,
                &dh_next,
                &pass.h_before,
                &pass.h_raw,
                &pass.gate_logit,
                &mut dh_from_glm,
                &mut dh_raw,
                &mut dgate_logit,
                rows,
                D_MODEL,
                D_MODEL,
                GLM_WRITE_GATE_BIAS,
            )?;

            {
                let mut dgb = self.params.grad_f32.slice_mut(layout.glm_b.range());
                self.ops.bias_bwd_f32(env, &dgate_logit, &mut dgb, rows, D_MODEL)?;
            }
            let mut dh_raw_norm = env.alloc_f32(rows * D_MODEL)?;
            self.linear_bwd(
                env,
                kernels,
                &dgate_logit,
                &pass.h_raw_norm,
                layout.glm_w,
                rows,
                &mut dh_raw_norm,
                0.0,
                prec,
            )?;
            let mut dh_raw_from_norm = env.alloc_f32(rows * D_MODEL)?;
            {
                let gn = self.params.w_f32.slice(layout.glm_norm.range());
                let mut dgn = self.params.grad_f32.slice_mut(layout.glm_norm.range());
                kernels.rmsnorm_bwd(
                    env,
                    &dh_raw_norm,
                    &pass.h_raw,
                    &gn,
                    &pass.glm_inv_rms,
                    &mut dh_raw_from_norm,
                    &mut dgn,
                    rows,
                    D_MODEL,
                )?;
            }
            self.ops.add_inplace_f32(env, &mut dh_raw, &dh_raw_from_norm, 1.0, rows * D_MODEL)?;
            self.ops.apply_token_mask_f32(env, &mut dh_raw, &input.valid_mask, rows, D_MODEL)?;

            // Shared blocks backward (layer 1 -> layer 0) with per-pass LoRA
            let dh_mid_loop = self.block_bwd(
                env,
                kernels,
                &dh_raw,
                &input.valid_mask,
                &layout.loop_blocks[1],
                Some(&layout.lora[k][1]),
                &pass.block1,
                b,
                loop_scale,
                prec,
            )?;
            let mut dh_in = self.block_bwd(
                env,
                kernels,
                &dh_mid_loop,
                &input.valid_mask,
                &layout.loop_blocks[0],
                Some(&layout.lora[k][0]),
                &pass.block0,
                b,
                loop_scale,
                prec,
            )?;
            self.ops.apply_token_mask_f32(env, &mut dh_in, &input.valid_mask, rows, D_MODEL)?;

            // Inkling 2 Mini read gate backward
            let mut dh_from_ink = env.alloc_f32(rows * D_MODEL)?;
            let mut dh_pre_k = env.alloc_f32(rows * D_MODEL)?;
            let mut dm_prev_new = env.alloc_f32(rows * D_MODEL)?;
            {
                let rg1 = self.params.w_f32.slice(layout.inkling_g1[k].range());
                let rg2 = self.params.w_f32.slice(layout.inkling_g2[k].range());
                // Split borrow grad_f32 safely via separate raw slices for g1/g2 (disjoint ranges!)
                let mut dg1_tmp = env.alloc_f32(D_MODEL)?;
                let mut dg2_tmp = env.alloc_f32(D_MODEL)?;
                kernels.inkling_read_gate_bwd(
                    env,
                    &dh_in,
                    &trace.h_pre,
                    &pass.m_prev,
                    &rg1,
                    &rg2,
                    &mut dh_from_ink,
                    &mut dh_pre_k,
                    &mut dm_prev_new,
                    &mut dg1_tmp,
                    &mut dg2_tmp,
                    rows,
                    D_MODEL,
                )?;
                let mut dg1 = self.params.grad_f32.slice_mut(layout.inkling_g1[k].range());
                self.ops.add_inplace_f32(env, &mut dg1, &dg1_tmp, 1.0, D_MODEL)?;
                let mut dg2 = self.params.grad_f32.slice_mut(layout.inkling_g2[k].range());
                self.ops.add_inplace_f32(env, &mut dg2, &dg2_tmp, 1.0, D_MODEL)?;
            }

            self.ops.add_inplace_f32(env, &mut dh_pre_acc, &dh_pre_k, 1.0, rows * D_MODEL)?;
            self.ops.add_inplace_f32(env, &mut dh_from_glm, &dh_from_ink, 1.0, rows * D_MODEL)?;
            self.ops.apply_token_mask_f32(env, &mut dh_from_glm, &input.valid_mask, rows, D_MODEL)?;
            self.ops.apply_token_mask_f32(env, &mut dm_prev_new, &input.valid_mask, rows, D_MODEL)?;
            dh_loop = dh_from_glm;
            dm_curr = dm_prev_new;
        }

        // 3. Memory Cross-Inject & CfC Continuous-Time Temporal Cell Backward
        // h_init = mask * (h_pre + broadcast(z_proj))
        self.ops.apply_token_mask_f32(env, &mut dh_loop, &input.valid_mask, rows, D_MODEL)?;
        self.ops.add_inplace_f32(env, &mut dh_pre_acc, &dh_loop, 1.0, rows * D_MODEL)?;

        let mut dz_proj = env.alloc_f32(b * D_MODEL)?;
        self.ops.broadcast_add_masked_bwd_dz_f32(env, &dh_loop, &input.valid_mask, &mut dz_proj, b, N_TOKENS, D_MODEL)?;
        {
            let mut dzb = self.params.grad_f32.slice_mut(layout.z_inject_b.range());
            self.ops.bias_bwd_f32(env, &dz_proj, &mut dzb, b, D_MODEL)?;
        }
        self.linear_bwd(
            env,
            kernels,
            &dz_proj,
            &trace.z_t,
            layout.z_inject_w,
            b,
            &mut dz_t,
            1.0,
            PrecisionMode::F32Strict,
        )?;

        let mut d_raw_tau = env.alloc_f32(b * D_MODEL)?;
        let mut d_f_gate = env.alloc_f32(b * D_MODEL)?;
        let mut d_g1 = env.alloc_f32(b * D_MODEL)?;
        let mut d_g2 = env.alloc_f32(b * D_MODEL)?;
        kernels.cfc_step_bwd(
            env,
            &dz_t,
            &trace.raw_tau,
            &trace.f_gate,
            &trace.g1,
            &trace.g2,
            &input.dt_e,
            &mut d_raw_tau,
            &mut d_f_gate,
            &mut d_g1,
            &mut d_g2,
            b,
            D_MODEL,
            CFC_TAU_MIN,
        )?;

        let mut d_cfc_packed = env.alloc_f32(b * 4 * D_MODEL)?;
        self.ops.merge_cfc_4_bwd_f32(
            env,
            &d_raw_tau,
            &d_f_gate,
            &d_g1,
            &d_g2,
            &trace.g1,
            &trace.g2,
            &mut d_cfc_packed,
            b,
            D_MODEL,
        )?;
        {
            let mut dcb = self.params.grad_f32.slice_mut(layout.cfc_b.range());
            self.ops.bias_bwd_f32(env, &d_cfc_packed, &mut dcb, b, 4 * D_MODEL)?;
        }
        let mut duz = env.alloc_f32(b * 2 * D_MODEL)?;
        self.linear_bwd(
            env,
            kernels,
            &d_cfc_packed,
            &trace.uz,
            layout.cfc_w,
            b,
            &mut duz,
            0.0,
            PrecisionMode::F32Strict,
        )?;

        let mut dz_prev = env.alloc_f32(b * D_MODEL)?;
        self.ops.pool_concat_cfc_in_bwd_f32(
            env,
            &duz,
            &input.valid_mask,
            &mut dh_pre_acc,
            &mut dz_prev,
            b,
            N_TOKENS,
            D_MODEL,
        )?;
        self.ops.apply_token_mask_f32(env, &mut dh_pre_acc, &input.valid_mask, rows, D_MODEL)?;

        // 2. Prelude Backward (block 1 -> block 0)
        let dh_p1 = self.block_bwd(
            env,
            kernels,
            &dh_pre_acc,
            &input.valid_mask,
            &layout.prelude[1],
            None,
            &trace.prelude_caches[1],
            b,
            1.0,
            prec,
        )?;
        let de0 = self.block_bwd(
            env,
            kernels,
            &dh_p1,
            &input.valid_mask,
            &layout.prelude[0],
            None,
            &trace.prelude_caches[0],
            b,
            1.0,
            prec,
        )?;

        // 1. Entity Encoder Backward (Per-Type RMSNorm + Linear + Type Embed)
        let mut denc_pre = env.alloc_f32(rows * D_MODEL)?;
        {
            let wn = self.params.w_f32.slice(layout.enc_norm.range());
            let mut dwn = self.params.grad_f32.slice_mut(layout.enc_norm.range());
            self.ops.entity_type_rmsnorm_bwd_f32(
                env,
                &de0,
                &trace.enc_pre_norm,
                &input.entity_types,
                &input.valid_mask,
                &wn,
                &trace.enc_inv_rms,
                &mut denc_pre,
                &mut dwn,
                rows,
                D_MODEL,
            )?;
        }
        {
            let mut dw_tmp = env.alloc_f32(layout.enc_w.len)?;
            let mut db_tmp = env.alloc_f32(layout.enc_b.len)?;
            let mut dte_tmp = env.alloc_f32(layout.type_embed.len)?;
            self.ops.entity_encode_bwd_params_f32(
                env,
                &denc_pre,
                &input.x_in,
                &input.entity_types,
                &input.valid_mask,
                &mut dw_tmp,
                &mut db_tmp,
                &mut dte_tmp,
                rows,
                ENC_IN_DIM,
                D_MODEL,
            )?;
            let mut dw = self.params.grad_f32.slice_mut(layout.enc_w.range());
            self.ops.add_inplace_f32(env, &mut dw, &dw_tmp, 1.0, layout.enc_w.len)?;
            let mut db = self.params.grad_f32.slice_mut(layout.enc_b.range());
            self.ops.add_inplace_f32(env, &mut db, &db_tmp, 1.0, layout.enc_b.len)?;
            let mut dte = self.params.grad_f32.slice_mut(layout.type_embed.range());
            self.ops.add_inplace_f32(env, &mut dte, &dte_tmp, 1.0, layout.type_embed.len)?;
        }

        Ok(dz_prev)
    }

    /// Backprop input sensitivity check (only needed if computing `dx_in`, e.g. CAPS spatial smoothness).
    pub fn encode_input_grad(
        &self,
        env: &CudaEnv,
        denc_pre: &CudaSlice<f32>,
        input: &BrainInputBatch,
    ) -> Result<CudaSlice<f32>> {
        let rows = input.batch_size * N_TOKENS;
        let mut dx_in = env.alloc_f32(rows * ENC_IN_DIM)?;
        let w = self.params.w_f32.slice(self.params.layout.enc_w.range());
        self.ops.entity_encode_bwd_dx_f32(
            env,
            denc_pre,
            &input.entity_types,
            &input.valid_mask,
            &w,
            &mut dx_in,
            rows,
            ENC_IN_DIM,
            D_MODEL,
        )?;
        Ok(dx_in)
    }

    // =========================================================================
    // Zero-Allocation High-Throughput BF16 Tensor-Core Inference (`forward_infer`)
    // =========================================================================

    /// Zero-allocation BF16 Tensor-Core rollout inference (fills `sc.actor_h_out`, `sc.actor_g_out`,
    /// `sc.v_proxy`, `sc.v_canon`, `sc.z_t`, `sc.h_ego`, `sc.veto_ponder_out` with zero `cudaMalloc`/`cudaFree`!).
    pub fn forward_infer(
        &self,
        env: &CudaEnv,
        kernels: &KernelBank,
        input: &BrainInputBatch,
        k_passes: usize,
        sc: &mut InferScratch,
    ) -> Result<()> {
        self.forward_infer_with_weights(
            env,
            kernels,
            &self.params.w_f32,
            &self.params.w_bf16,
            None,
            input,
            k_passes,
            true,
            sc,
        )
    }

    /// Zero-allocation BF16 inference using pre-merged LoRA weights (`MergedLoopWeights`),
    /// skipping all `16 * K` per-pass LoRA GEMMs for maximum rollout/eval throughput!
    #[allow(clippy::too_many_arguments)]
    pub fn forward_infer_merged(
        &self,
        env: &CudaEnv,
        kernels: &KernelBank,
        merged: &MergedLoopWeights,
        input: &BrainInputBatch,
        k_passes: usize,
        all_heads: bool,
        sc: &mut InferScratch,
    ) -> Result<()> {
        self.forward_infer_with_weights(
            env,
            kernels,
            &self.params.w_f32,
            &self.params.w_bf16,
            Some(merged),
            input,
            k_passes,
            all_heads,
            sc,
        )
    }

    /// Zero-allocation BF16 Tensor-Core inference using a GPU [`WeightSnapshot`] (for live league/snapshot/exploiter opponents).
    /// When `all_heads == false`, computes only `actor_g_out`, `z_t`, and `h_ego` for maximum throughput.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_infer_from_snapshot(
        &self,
        env: &CudaEnv,
        kernels: &KernelBank,
        snap: &WeightSnapshot,
        input: &BrainInputBatch,
        k_passes: usize,
        all_heads: bool,
        sc: &mut InferScratch,
    ) -> Result<()> {
        self.forward_infer_with_weights(
            env,
            kernels,
            &snap.w_f32,
            &snap.w_bf16,
            None,
            input,
            k_passes,
            all_heads,
            sc,
        )
    }

    /// Zero-allocation BF16 inference using a GPU [`WeightSnapshot`] and its pre-merged LoRA bank.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_infer_from_snapshot_merged(
        &self,
        env: &CudaEnv,
        kernels: &KernelBank,
        snap: &WeightSnapshot,
        merged: &MergedLoopWeights,
        input: &BrainInputBatch,
        k_passes: usize,
        all_heads: bool,
        sc: &mut InferScratch,
    ) -> Result<()> {
        self.forward_infer_with_weights(
            env,
            kernels,
            &snap.w_f32,
            &snap.w_bf16,
            Some(merged),
            input,
            k_passes,
            all_heads,
            sc,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_infer_with_weights(
        &self,
        env: &CudaEnv,
        kernels: &KernelBank,
        w_f32: &CudaSlice<f32>,
        w_bf16: &CudaSlice<half::bf16>,
        merged_lora: Option<&MergedLoopWeights>,
        input: &BrainInputBatch,
        k_passes: usize,
        all_heads: bool,
        sc: &mut InferScratch,
    ) -> Result<()> {
        let b = input.batch_size;
        ensure!(b <= sc.max_batch, "batch {b} exceeds InferScratch::max_batch {}", sc.max_batch);
        let rows = b * N_TOKENS;
        let td = rows * D_MODEL;
        let layout = &self.params.layout;

        // 1. Entity encoder + per-type RMSNorm -> sc.h_b
        {
            let w = w_f32.slice(layout.enc_w.range());
            let bias = w_f32.slice(layout.enc_b.range());
            let te = w_f32.slice(layout.type_embed.range());
            self.ops.entity_encode_fwd_f32(
                env,
                &input.x_in,
                &input.entity_types,
                &input.valid_mask,
                &w,
                &bias,
                &te,
                &mut sc.h_a,
                rows,
                ENC_IN_DIM,
                D_MODEL,
            )?;
            let wn = w_f32.slice(layout.enc_norm.range());
            self.ops.entity_type_rmsnorm_fwd_f32(
                env,
                &sc.h_a,
                &input.entity_types,
                &input.valid_mask,
                &wn,
                &mut sc.h_b,
                &mut sc.inv_rms,
                rows,
                D_MODEL,
                RMS_EPS,
            )?;
        }

        // 2. Prelude (2 blocks: sc.h_b -> sc.h_a -> sc.h_b -> sc.h_pre)
        self.block_infer_zero_alloc_split(env, kernels, w_f32, w_bf16, &input.valid_mask, &layout.prelude[0], None, None, b, 1.0, false, sc)?;
        self.block_infer_zero_alloc_split(env, kernels, w_f32, w_bf16, &input.valid_mask, &layout.prelude[1], None, None, b, 1.0, true, sc)?;
        env.stream.memcpy_dtod(&sc.h_b.slice(0..td), &mut sc.h_pre.slice_mut(0..td))?;

        // 3. CfC Continuous-Time Temporal Cell + broadcast (BF16 Tensor Core GEMMs)
        self.ops.pool_concat_cfc_in_f32(env, &sc.h_pre, &input.valid_mask, &input.z_prev, &mut sc.uz, b, N_TOKENS, D_MODEL)?;
        {
            kernels.f32_to_bf16(env, &sc.uz, &mut sc.buf_d_bf16, b * 2 * D_MODEL)?;
            let cw = w_bf16.slice(layout.cfc_w.range());
            let cb = w_f32.slice(layout.cfc_b.range());
            env.gemm_bf16_to_f32(false, true, b, 4 * D_MODEL, 2 * D_MODEL, 1.0, &sc.buf_d_bf16, &cw, 0.0, &mut sc.cfc_packed)?;
            self.ops.add_bias_f32(env, &mut sc.cfc_packed, &cb, b, 4 * D_MODEL)?;
        }
        self.ops.split_cfc_4_f32(env, &sc.cfc_packed, &mut sc.raw_tau, &mut sc.f_gate, &mut sc.g1, &mut sc.g2, b, D_MODEL)?;
        kernels.cfc_step_fwd(env, &sc.raw_tau, &sc.f_gate, &sc.g1, &sc.g2, &input.dt_e, &mut sc.z_t, b, D_MODEL, CFC_TAU_MIN)?;
        {
            kernels.f32_to_bf16(env, &sc.z_t, &mut sc.buf_d_bf16, b * D_MODEL)?;
            let zw = w_bf16.slice(layout.z_inject_w.range());
            let zb = w_f32.slice(layout.z_inject_b.range());
            env.gemm_bf16_to_f32(false, true, b, D_MODEL, D_MODEL, 1.0, &sc.buf_d_bf16, &zw, 0.0, &mut sc.z_proj)?;
            self.ops.add_bias_f32(env, &mut sc.z_proj, &zb, b, D_MODEL)?;
        }
        self.ops.broadcast_add_masked_f32(env, &sc.h_pre, &sc.z_proj, &input.valid_mask, &mut sc.h_curr, b, N_TOKENS, D_MODEL)?;

        // 4. Looped Core (K passes, zero allocs!)
        let k_run = k_passes.clamp(1, K_MAX);
        let loop_scale = 1.0 / (k_run as f32).sqrt();
        self.ops.zero_f32(env, &mut sc.m_prev, td)?;

        for k in 0..k_run {
            {
                let rg1 = w_f32.slice(layout.inkling_g1[k].range());
                let rg2 = w_f32.slice(layout.inkling_g2[k].range());
                kernels.inkling_read_gate_fwd(env, &sc.h_curr, &sc.h_pre, &sc.m_prev, &rg1, &rg2, &mut sc.h_a, rows, D_MODEL)?;
            }
            self.ops.apply_token_mask_f32(env, &mut sc.h_a, &input.valid_mask, rows, D_MODEL)?;

            let m0 = merged_lora.map(|m| (m, k, 0usize));
            let m1 = merged_lora.map(|m| (m, k, 1usize));
            let l0 = if m0.is_some() { None } else { Some(&layout.lora[k][0]) };
            let l1 = if m1.is_some() { None } else { Some(&layout.lora[k][1]) };
            self.block_infer_zero_alloc_split(env, kernels, w_f32, w_bf16, &input.valid_mask, &layout.loop_blocks[0], l0, m0, b, loop_scale, true, sc)?;
            self.block_infer_zero_alloc_split(env, kernels, w_f32, w_bf16, &input.valid_mask, &layout.loop_blocks[1], l1, m1, b, loop_scale, false, sc)?;

            // GLM write gate (fused RMSNorm + mask + f32->bf16)
            {
                let gn = w_f32.slice(layout.glm_norm.range());
                self.ops.fused_rmsnorm_mask_to_bf16(env, &sc.h_a, &gn, &input.valid_mask, &mut sc.buf_d_bf16, rows, RMS_EPS)?;
            }
            {
                let gw = w_bf16.slice(layout.glm_w.range());
                let gb = w_f32.slice(layout.glm_b.range());
                env.gemm_bf16_to_f32(false, true, rows, D_MODEL, D_MODEL, 1.0, &sc.buf_d_bf16, &gw, 0.0, &mut sc.q_f32)?;
                self.ops.add_bias_f32(env, &mut sc.q_f32, &gb, rows, D_MODEL)?;
            }
            kernels.glm_write_gate_fwd(
                env,
                &sc.h_curr,
                &sc.h_a,
                &sc.q_f32,
                &mut sc.h_b,
                rows,
                D_MODEL,
                D_MODEL,
                GLM_WRITE_GATE_BIAS,
            )?;
            self.ops.apply_token_mask_f32(env, &mut sc.h_b, &input.valid_mask, rows, D_MODEL)?;
            env.stream.memcpy_dtod(&sc.h_b.slice(0..td), &mut sc.h_curr.slice_mut(0..td))?;
            if k + 1 < k_run {
                env.stream.memcpy_dtod(&sc.h_b.slice(0..td), &mut sc.m_prev.slice_mut(0..td))?;
            }
        }

        // 5. Coda + Final Norm + h_ego
        // Note: sc.h_b already equals sc.h_curr right after the loop! Pass a_to_b = false (reads sc.h_b -> writes sc.h_a)!
        self.block_infer_zero_alloc_split(env, kernels, w_f32, w_bf16, &input.valid_mask, &layout.coda, None, None, b, 1.0, false, sc)?;
        {
            let cn = w_f32.slice(layout.coda_final_norm.range());
            kernels.rmsnorm_fwd(env, &sc.h_a, &cn, &mut sc.h_b, &mut sc.inv_rms, rows, D_MODEL, RMS_EPS)?;
        }
        self.ops.apply_token_mask_f32(env, &mut sc.h_b, &input.valid_mask, rows, D_MODEL)?;
        self.ops.extract_ego_concat_f32(env, &sc.h_b, &sc.z_t, &mut sc.h_ego, b, N_TOKENS, D_MODEL)?;

        // 6. Specialized Heads (Exact FP32, zero allocs -> < 0.05ms & tight old_logp vs new_logp PPO parity!)
        self.mlp_head_infer_f32_into(env, w_f32, &sc.h_ego, &layout.actor_g, b, &mut sc.mlp_hid_pre, &mut sc.mlp_hid, &mut sc.actor_g_out)?;
        if all_heads {
            self.mlp_head_infer_f32_into(env, w_f32, &sc.h_ego, &layout.actor_h, b, &mut sc.mlp_hid_pre, &mut sc.mlp_hid, &mut sc.actor_h_out)?;
            self.mlp_head_infer_f32_into(env, w_f32, &sc.h_ego, &layout.critic_proxy, b, &mut sc.mlp_hid_pre, &mut sc.mlp_hid, &mut sc.critic_proxy_logits)?;
            self.mlp_head_infer_f32_into(env, w_f32, &sc.h_ego, &layout.critic_canon, b, &mut sc.mlp_hid_pre, &mut sc.mlp_hid, &mut sc.critic_canon_logits)?;
            self.mlp_head_infer_f32_into(env, w_f32, &sc.h_ego, &layout.veto_ponder, b, &mut sc.vp_hid_pre, &mut sc.vp_hid, &mut sc.veto_ponder_out)?;
            self.ops.hl_gauss_critic_fwd_bwd(
                env,
                &sc.critic_proxy_logits,
                None,
                &mut sc.v_proxy,
                None,
                None,
                b,
                CRITIC_BINS,
                CRITIC_V_MIN,
                CRITIC_V_MAX,
                CRITIC_SIGMA,
                1.0,
            )?;
            self.ops.hl_gauss_critic_fwd_bwd(
                env,
                &sc.critic_canon_logits,
                None,
                &mut sc.v_canon,
                None,
                None,
                b,
                CRITIC_BINS,
                CRITIC_V_MIN,
                CRITIC_V_MAX,
                CRITIC_SIGMA,
                1.0,
            )?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn block_infer_zero_alloc_split(
        &self,
        env: &CudaEnv,
        kernels: &KernelBank,
        w_f32: &CudaSlice<f32>,
        w_bf16: &CudaSlice<half::bf16>,
        valid_mask: &CudaSlice<u32>,
        blk: &TransformerBlockLayout,
        lora: Option<&PassLayerLoraLayout>,
        merged: Option<(&MergedLoopWeights, usize, usize)>,
        b: usize,
        resid_scale: f32,
        a_to_b: bool,
        sc: &mut InferScratch,
    ) -> Result<()> {
        let rows = b * N_TOKENS;
        let tff = rows * D_FF;

        // 1. Fused Pre-Attn RMSNorm + token mask + f32->bf16 (replaces 3 full-tensor kernels!)
        {
            let wn = w_f32.slice(blk.norm_attn_in.range());
            let x_src = if a_to_b { &sc.h_a } else { &sc.h_b };
            self.ops.fused_rmsnorm_mask_to_bf16(env, x_src, &wn, valid_mask, &mut sc.buf_d_bf16, rows, RMS_EPS)?;
        }

        // Write Q, K, V directly to BF16 Tensor Core outputs (pre-merged LoRA skips 6 extra GEMMs!)
        if let Some((ml, k_idx, layer_idx)) = merged {
            let (rq, rk, rv, _) = MergedLoopWeights::ranges(k_idx, layer_idx);
            let wq = ml.buf_bf16.slice(rq);
            let wk = ml.buf_bf16.slice(rk);
            let wv = ml.buf_bf16.slice(rv);
            env.gemm_bf16(false, true, rows, D_MODEL, D_MODEL, 1.0, &sc.buf_d_bf16, &wq, 0.0, &mut sc.q_bf16)?;
            env.gemm_bf16(false, true, rows, D_KV, D_MODEL, 1.0, &sc.buf_d_bf16, &wk, 0.0, &mut sc.k_bf16)?;
            env.gemm_bf16(false, true, rows, D_KV, D_MODEL, 1.0, &sc.buf_d_bf16, &wv, 0.0, &mut sc.v_bf16)?;
        } else {
            let wq = w_bf16.slice(blk.w_q.range());
            let wk = w_bf16.slice(blk.w_k.range());
            let wv = w_bf16.slice(blk.w_v.range());
            env.gemm_bf16(false, true, rows, D_MODEL, D_MODEL, 1.0, &sc.buf_d_bf16, &wq, 0.0, &mut sc.q_bf16)?;
            env.gemm_bf16(false, true, rows, D_KV, D_MODEL, 1.0, &sc.buf_d_bf16, &wk, 0.0, &mut sc.k_bf16)?;
            env.gemm_bf16(false, true, rows, D_KV, D_MODEL, 1.0, &sc.buf_d_bf16, &wv, 0.0, &mut sc.v_bf16)?;
            if let Some(l) = lora {
                let qa = w_bf16.slice(l.q_a.range());
                let qb = w_bf16.slice(l.q_b.range());
                env.gemm_bf16(false, true, rows, LORA_RANK, D_MODEL, 1.0, &sc.buf_d_bf16, &qa, 0.0, &mut sc.lora_bf16)?;
                env.gemm_bf16(false, true, rows, D_MODEL, LORA_RANK, 1.0, &sc.lora_bf16, &qb, 1.0, &mut sc.q_bf16)?;

                let ka = w_bf16.slice(l.k_a.range());
                let kb = w_bf16.slice(l.k_b.range());
                env.gemm_bf16(false, true, rows, LORA_RANK, D_MODEL, 1.0, &sc.buf_d_bf16, &ka, 0.0, &mut sc.lora_bf16)?;
                env.gemm_bf16(false, true, rows, D_KV, LORA_RANK, 1.0, &sc.lora_bf16, &kb, 1.0, &mut sc.k_bf16)?;

                let va = w_bf16.slice(l.v_a.range());
                let vb = w_bf16.slice(l.v_b.range());
                env.gemm_bf16(false, true, rows, LORA_RANK, D_MODEL, 1.0, &sc.buf_d_bf16, &va, 0.0, &mut sc.lora_bf16)?;
                env.gemm_bf16(false, true, rows, D_KV, LORA_RANK, 1.0, &sc.lora_bf16, &vb, 1.0, &mut sc.v_bf16)?;
            }
        }

        let scale = 1.0 / (D_H as f32).sqrt();
        kernels.entity_fa2_fwd_bf16(
            env,
            &sc.q_bf16,
            &sc.k_bf16,
            &sc.v_bf16,
            valid_mask,
            &mut sc.o_bf16,
            &mut sc.lse,
            None,
            b,
            H_Q,
            H_KV,
            scale,
        )?;

        if let Some((ml, k_idx, layer_idx)) = merged {
            let (_, _, _, ro) = MergedLoopWeights::ranges(k_idx, layer_idx);
            let wo = ml.buf_bf16.slice(ro);
            env.gemm_bf16_to_f32(false, true, rows, D_MODEL, D_MODEL, 1.0, &sc.o_bf16, &wo, 0.0, &mut sc.q_f32)?;
        } else {
            let wo = w_bf16.slice(blk.w_o.range());
            env.gemm_bf16_to_f32(false, true, rows, D_MODEL, D_MODEL, 1.0, &sc.o_bf16, &wo, 0.0, &mut sc.q_f32)?;
            if let Some(l) = lora {
                let oa = w_bf16.slice(l.o_a.range());
                let ob = w_bf16.slice(l.o_b.range());
                env.gemm_bf16(false, true, rows, LORA_RANK, D_MODEL, 1.0, &sc.o_bf16, &oa, 0.0, &mut sc.lora_bf16)?;
                env.gemm_bf16_to_f32(false, true, rows, D_MODEL, LORA_RANK, 1.0, &sc.lora_bf16, &ob, 1.0, &mut sc.q_f32)?;
            }
        }

        // 2. Fused Post-Attn RMSNorm + Residual + Mask + Pre-FFN RMSNorm + f32->bf16 (replaces 6 full-tensor kernels!)
        {
            let wn2 = w_f32.slice(blk.norm_attn_out.range());
            let wn3 = w_f32.slice(blk.norm_ffn_in.range());
            let x_src = if a_to_b { &sc.h_a } else { &sc.h_b };
            self.ops.fused_attn_post_to_ffn_in(
                env,
                x_src,
                &sc.q_f32,
                &wn2,
                &wn3,
                valid_mask,
                &mut sc.h_mid,
                &mut sc.buf_d_bf16,
                rows,
                resid_scale,
                RMS_EPS,
            )?;
        }

        {
            let wg = w_bf16.slice(blk.w_gate.range());
            let wu = w_bf16.slice(blk.w_up.range());
            env.gemm_bf16(false, true, rows, D_FF, D_MODEL, 1.0, &sc.buf_d_bf16, &wg, 0.0, &mut sc.ff_u_bf16)?;
            env.gemm_bf16(false, true, rows, D_FF, D_MODEL, 1.0, &sc.buf_d_bf16, &wu, 0.0, &mut sc.ff_v_bf16)?;
        }
        kernels.swiglu_fwd_bf16(env, &sc.ff_u_bf16, &sc.ff_v_bf16, &mut sc.ff_swi_bf16, tff)?;
        {
            let wd = w_bf16.slice(blk.w_down.range());
            env.gemm_bf16_to_f32(false, true, rows, D_MODEL, D_FF, 1.0, &sc.ff_swi_bf16, &wd, 0.0, &mut sc.q_f32)?;
        }

        // 3. Fused Post-FFN RMSNorm + Residual + Mask (replaces 3 full-tensor kernels!)
        {
            let wn4 = w_f32.slice(blk.norm_ffn_out.range());
            let h_dst = if a_to_b { &mut sc.h_b } else { &mut sc.h_a };
            self.ops.fused_rmsnorm_resid_mask_f32(
                env,
                &sc.h_mid,
                &sc.q_f32,
                &wn4,
                valid_mask,
                h_dst,
                rows,
                resid_scale,
                RMS_EPS,
            )?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn mlp_head_infer_f32_into(
        &self,
        env: &CudaEnv,
        w_f32: &CudaSlice<f32>,
        x_f32: &CudaSlice<f32>,
        mlp: &MlpHeadLayout,
        b: usize,
        hid_pre: &mut CudaSlice<f32>,
        hid: &mut CudaSlice<f32>,
        out: &mut CudaSlice<f32>,
    ) -> Result<()> {
        let (hid_d, in_d) = (mlp.w1.rows, mlp.w1.cols);
        let out_d = mlp.w2.rows;
        let w1 = w_f32.slice(mlp.w1.range());
        let b1 = w_f32.slice(mlp.b1.range());
        let w2 = w_f32.slice(mlp.w2.range());
        let b2 = w_f32.slice(mlp.b2.range());
        env.gemm_f32_strict(false, true, b, hid_d, in_d, 1.0, x_f32, &w1, 0.0, hid_pre)?;
        self.ops.add_bias_f32(env, hid_pre, &b1, b, hid_d)?;
        self.ops.silu_fwd_f32(env, hid_pre, hid, b * hid_d)?;
        env.gemm_f32_strict(false, true, b, out_d, hid_d, 1.0, hid, &w2, 0.0, out)?;
        self.ops.add_bias_f32(env, out, &b2, b, out_d)?;
        Ok(())
    }
}

/// Pre-allocated zero-churn GPU scratch workspace for [`GpuBrain::forward_infer`].
pub struct InferScratch {
    pub max_batch: usize,
    pub h_a: CudaSlice<f32>,
    pub h_b: CudaSlice<f32>,
    pub h_pre: CudaSlice<f32>,
    pub h_curr: CudaSlice<f32>,
    pub m_prev: CudaSlice<f32>,
    pub h_mid: CudaSlice<f32>,
    pub norm1: CudaSlice<f32>,
    pub inv_rms: CudaSlice<f32>,
    pub buf_d_bf16: CudaSlice<half::bf16>,
    pub q_f32: CudaSlice<f32>,
    pub q_bf16: CudaSlice<half::bf16>,
    pub k_bf16: CudaSlice<half::bf16>,
    pub v_bf16: CudaSlice<half::bf16>,
    pub o_bf16: CudaSlice<half::bf16>,
    pub lora_bf16: CudaSlice<half::bf16>,
    pub lse: CudaSlice<f32>,
    pub ff_u_bf16: CudaSlice<half::bf16>,
    pub ff_v_bf16: CudaSlice<half::bf16>,
    pub ff_swi_bf16: CudaSlice<half::bf16>,
    pub uz: CudaSlice<f32>,
    pub cfc_packed: CudaSlice<f32>,
    pub raw_tau: CudaSlice<f32>,
    pub f_gate: CudaSlice<f32>,
    pub g1: CudaSlice<f32>,
    pub g2: CudaSlice<f32>,
    pub z_t: CudaSlice<f32>,
    pub z_proj: CudaSlice<f32>,
    pub h_ego: CudaSlice<f32>,
    pub mlp_hid_pre: CudaSlice<f32>,
    pub mlp_hid: CudaSlice<f32>,
    pub vp_hid_pre: CudaSlice<f32>,
    pub vp_hid: CudaSlice<f32>,
    pub actor_h_out: CudaSlice<f32>,
    pub actor_g_out: CudaSlice<f32>,
    pub critic_proxy_logits: CudaSlice<f32>,
    pub critic_canon_logits: CudaSlice<f32>,
    pub v_proxy: CudaSlice<f32>,
    pub v_canon: CudaSlice<f32>,
    pub veto_ponder_out: CudaSlice<f32>,
}

impl InferScratch {
    pub fn new(env: &CudaEnv, max_batch: usize) -> Result<Self> {
        let rows = max_batch * N_TOKENS;
        Ok(Self {
            max_batch,
            h_a: env.alloc_f32(rows * D_MODEL)?,
            h_b: env.alloc_f32(rows * D_MODEL)?,
            h_pre: env.alloc_f32(rows * D_MODEL)?,
            h_curr: env.alloc_f32(rows * D_MODEL)?,
            m_prev: env.alloc_f32(rows * D_MODEL)?,
            h_mid: env.alloc_f32(rows * D_MODEL)?,
            norm1: env.alloc_f32(rows * D_MODEL)?,
            inv_rms: env.alloc_f32(rows)?,
            buf_d_bf16: env.alloc_bf16(rows * D_MODEL)?,
            q_f32: env.alloc_f32(rows * D_MODEL)?,
            q_bf16: env.alloc_bf16(rows * D_MODEL)?,
            k_bf16: env.alloc_bf16(rows * D_KV)?,
            v_bf16: env.alloc_bf16(rows * D_KV)?,
            o_bf16: env.alloc_bf16(rows * D_MODEL)?,
            lora_bf16: env.alloc_bf16(rows * LORA_RANK)?,
            lse: env.alloc_f32(max_batch * H_Q * N_TOKENS)?,
            ff_u_bf16: env.alloc_bf16(rows * D_FF)?,
            ff_v_bf16: env.alloc_bf16(rows * D_FF)?,
            ff_swi_bf16: env.alloc_bf16(rows * D_FF)?,
            uz: env.alloc_f32(max_batch * 2 * D_MODEL)?,
            cfc_packed: env.alloc_f32(max_batch * 4 * D_MODEL)?,
            raw_tau: env.alloc_f32(max_batch * D_MODEL)?,
            f_gate: env.alloc_f32(max_batch * D_MODEL)?,
            g1: env.alloc_f32(max_batch * D_MODEL)?,
            g2: env.alloc_f32(max_batch * D_MODEL)?,
            z_t: env.alloc_f32(max_batch * D_MODEL)?,
            z_proj: env.alloc_f32(max_batch * D_MODEL)?,
            h_ego: env.alloc_f32(max_batch * H_EGO_DIM)?,
            mlp_hid_pre: env.alloc_f32(max_batch * D_MODEL)?,
            mlp_hid: env.alloc_f32(max_batch * D_MODEL)?,
            vp_hid_pre: env.alloc_f32(max_batch * crate::params::VETO_HIDDEN)?,
            vp_hid: env.alloc_f32(max_batch * crate::params::VETO_HIDDEN)?,
            actor_h_out: env.alloc_f32(max_batch * ACTOR_OUT)?,
            actor_g_out: env.alloc_f32(max_batch * ACTOR_OUT)?,
            critic_proxy_logits: env.alloc_f32(max_batch * CRITIC_BINS)?,
            critic_canon_logits: env.alloc_f32(max_batch * CRITIC_BINS)?,
            v_proxy: env.alloc_f32(max_batch)?,
            v_canon: env.alloc_f32(max_batch)?,
            veto_ponder_out: env.alloc_f32(max_batch * crate::params::VETO_OUT)?,
        })
    }
}

/// Pre-merged per-pass, per-layer BF16 loop attention matrices (`W_eff = W_base + B @ A`) for
/// zero-LoRA-overhead inference (`9.00 MiB` VRAM total for all `12 × 2` loop blocks).
pub struct MergedLoopWeights {
    pub buf_bf16: CudaSlice<half::bf16>,
    tmp_f32: CudaSlice<f32>,
}

impl MergedLoopWeights {
    const Q_LEN: usize = D_MODEL * D_MODEL; // 65,536
    const K_LEN: usize = D_KV * D_MODEL;    // 32,768
    const V_LEN: usize = D_KV * D_MODEL;    // 32,768
    const O_LEN: usize = D_MODEL * D_MODEL; // 65,536
    const PER_BLOCK: usize = Self::Q_LEN + Self::K_LEN + Self::V_LEN + Self::O_LEN; // 196,608

    pub fn new(env: &CudaEnv) -> Result<Self> {
        Ok(Self {
            buf_bf16: env.alloc_bf16(K_MAX * 2 * Self::PER_BLOCK)?,
            tmp_f32: env.alloc_f32(Self::Q_LEN)?,
        })
    }

    #[inline]
    pub fn ranges(
        k: usize,
        layer: usize,
    ) -> (
        std::ops::Range<usize>,
        std::ops::Range<usize>,
        std::ops::Range<usize>,
        std::ops::Range<usize>,
    ) {
        let base = (k * 2 + layer) * Self::PER_BLOCK;
        let q0 = base;
        let k0 = q0 + Self::Q_LEN;
        let v0 = k0 + Self::K_LEN;
        let o0 = v0 + Self::V_LEN;
        (q0..k0, k0..v0, v0..o0, o0..o0 + Self::O_LEN)
    }

    /// Recompute `W_eff = W_base + B @ A` for passes `0..k_max_needed` (`<= K_MAX`) in `< 0.2 ms`.
    pub fn refresh_from_weights(
        &mut self,
        env: &CudaEnv,
        kernels: &KernelBank,
        layout: &crate::params::BrainLayout,
        w_f32: &CudaSlice<f32>,
        w_bf16: &CudaSlice<half::bf16>,
        k_max_needed: usize,
    ) -> Result<()> {
        let k_lim = k_max_needed.clamp(1, K_MAX);
        for k in 0..k_lim {
            for layer in 0..2 {
                let blk = &layout.loop_blocks[layer];
                let l = &layout.lora[k][layer];
                let (rq, rk, rv, ro) = Self::ranges(k, layer);

                let merge_one = |tmp_f32: &mut CudaSlice<f32>,
                                 buf_bf16: &mut CudaSlice<half::bf16>,
                                 w_s: ParamSlice,
                                 a_s: ParamSlice,
                                 b_s: ParamSlice,
                                 dst_r: std::ops::Range<usize>|
                 -> Result<()> {
                    let out_d = w_s.rows;
                    let in_d = w_s.cols;
                    let len = out_d * in_d;
                    env.stream
                        .memcpy_dtod(&w_f32.slice(w_s.range()), &mut tmp_f32.slice_mut(0..len))?;
                    let b_m = w_bf16.slice(b_s.range());
                    let a_m = w_bf16.slice(a_s.range());
                    env.gemm_bf16_to_f32(
                        false,
                        false,
                        out_d,
                        in_d,
                        LORA_RANK,
                        1.0,
                        &b_m,
                        &a_m,
                        1.0,
                        &mut tmp_f32.slice_mut(0..len),
                    )?;
                    let mut dst = buf_bf16.slice_mut(dst_r);
                    kernels.f32_to_bf16(env, &tmp_f32.slice(0..len), &mut dst, len)?;
                    Ok(())
                };

                merge_one(&mut self.tmp_f32, &mut self.buf_bf16, blk.w_q, l.q_a, l.q_b, rq)?;
                merge_one(&mut self.tmp_f32, &mut self.buf_bf16, blk.w_k, l.k_a, l.k_b, rk)?;
                merge_one(&mut self.tmp_f32, &mut self.buf_bf16, blk.w_v, l.v_a, l.v_b, rv)?;
                merge_one(&mut self.tmp_f32, &mut self.buf_bf16, blk.w_o, l.o_a, l.o_b, ro)?;
            }
        }
        Ok(())
    }

    pub fn refresh_from_brain(
        &mut self,
        env: &CudaEnv,
        kernels: &KernelBank,
        brain: &GpuBrain,
        k_max_needed: usize,
    ) -> Result<()> {
        self.refresh_from_weights(
            env,
            kernels,
            &brain.params.layout,
            &brain.params.w_f32,
            &brain.params.w_bf16,
            k_max_needed,
        )
    }

    pub fn refresh_from_snapshot(
        &mut self,
        env: &CudaEnv,
        kernels: &KernelBank,
        layout: &crate::params::BrainLayout,
        snap: &WeightSnapshot,
        k_max_needed: usize,
    ) -> Result<()> {
        self.refresh_from_weights(env, kernels, layout, &snap.w_f32, &snap.w_bf16, k_max_needed)
    }
}

// =========================================================================
// Zero-Allocation High-Throughput BF16 Tensor-Core Full-BPTT Training Scratch
// =========================================================================

/// Pre-allocated activation cache for one Transformer block during BF16 full-BPTT training.
pub struct TrainBlockSlot {
    pub x_in: CudaSlice<f32>,
    pub xn1_bf: CudaSlice<half::bf16>,
    pub inv_rms_attn_in: CudaSlice<f32>,
    pub q_bf: CudaSlice<half::bf16>,
    pub k_bf: CudaSlice<half::bf16>,
    pub v_bf: CudaSlice<half::bf16>,
    pub o_bf: CudaSlice<half::bf16>,
    pub lse: CudaSlice<f32>,
    pub o_proj: CudaSlice<f32>,
    pub inv_rms_attn_out: CudaSlice<f32>,
    pub h_mid: CudaSlice<f32>,
    pub hn2_bf: CudaSlice<half::bf16>,
    pub inv_rms_ffn_in: CudaSlice<f32>,
    pub ffn_u_bf: CudaSlice<half::bf16>,
    pub ffn_v_bf: CudaSlice<half::bf16>,
    pub swi_bf: CudaSlice<half::bf16>,
    pub ffn_down: CudaSlice<f32>,
    pub inv_rms_ffn_out: CudaSlice<f32>,
    pub lora_mids: Option<[CudaSlice<half::bf16>; 4]>,
}

impl TrainBlockSlot {
    fn new(env: &CudaEnv, max_batch: usize, has_lora: bool) -> Result<Self> {
        let rows = max_batch * N_TOKENS;
        let lora_mids = if has_lora {
            Some([
                env.alloc_bf16_uninit(rows * LORA_RANK)?,
                env.alloc_bf16_uninit(rows * LORA_RANK)?,
                env.alloc_bf16_uninit(rows * LORA_RANK)?,
                env.alloc_bf16_uninit(rows * LORA_RANK)?,
            ])
        } else {
            None
        };
        Ok(Self {
            x_in: env.alloc_uninit_f32(rows * D_MODEL)?,
            xn1_bf: env.alloc_bf16_uninit(rows * D_MODEL)?,
            inv_rms_attn_in: env.alloc_uninit_f32(rows)?,
            q_bf: env.alloc_bf16_uninit(rows * D_MODEL)?,
            k_bf: env.alloc_bf16_uninit(rows * D_KV)?,
            v_bf: env.alloc_bf16_uninit(rows * D_KV)?,
            o_bf: env.alloc_bf16_uninit(rows * D_MODEL)?,
            lse: env.alloc_uninit_f32(max_batch * H_Q * N_TOKENS)?,
            o_proj: env.alloc_uninit_f32(rows * D_MODEL)?,
            inv_rms_attn_out: env.alloc_uninit_f32(rows)?,
            h_mid: env.alloc_uninit_f32(rows * D_MODEL)?,
            hn2_bf: env.alloc_bf16_uninit(rows * D_MODEL)?,
            inv_rms_ffn_in: env.alloc_uninit_f32(rows)?,
            ffn_u_bf: env.alloc_bf16_uninit(rows * D_FF)?,
            ffn_v_bf: env.alloc_bf16_uninit(rows * D_FF)?,
            swi_bf: env.alloc_bf16_uninit(rows * D_FF)?,
            ffn_down: env.alloc_uninit_f32(rows * D_MODEL)?,
            inv_rms_ffn_out: env.alloc_uninit_f32(rows)?,
            lora_mids,
        })
    }
}

/// Pre-allocated activation cache for one recurrent loop pass `k`.
pub struct TrainLoopSlot {
    pub h_before: CudaSlice<f32>,
    pub m_prev: CudaSlice<f32>,
    pub block0: TrainBlockSlot,
    pub block1: TrainBlockSlot,
    pub h_raw: CudaSlice<f32>,
    pub h_raw_norm_bf: CudaSlice<half::bf16>,
    pub glm_inv_rms: CudaSlice<f32>,
    pub gate_logit: CudaSlice<f32>,
}

impl TrainLoopSlot {
    fn new(env: &CudaEnv, max_batch: usize) -> Result<Self> {
        let rows = max_batch * N_TOKENS;
        Ok(Self {
            h_before: env.alloc_uninit_f32(rows * D_MODEL)?,
            m_prev: env.alloc_uninit_f32(rows * D_MODEL)?,
            block0: TrainBlockSlot::new(env, max_batch, true)?,
            block1: TrainBlockSlot::new(env, max_batch, true)?,
            h_raw: env.alloc_uninit_f32(rows * D_MODEL)?,
            h_raw_norm_bf: env.alloc_bf16_uninit(rows * D_MODEL)?,
            glm_inv_rms: env.alloc_uninit_f32(rows)?,
            gate_logit: env.alloc_uninit_f32(rows * D_MODEL)?,
        })
    }
}

/// Pre-allocated FP32 MLP head cache & output buffers.
pub struct MlpTrainSlot {
    pub hid_pre: CudaSlice<f32>,
    pub hid: CudaSlice<f32>,
    pub out: CudaSlice<f32>,
}

impl MlpTrainSlot {
    fn new(env: &CudaEnv, max_batch: usize, hid_d: usize, out_d: usize) -> Result<Self> {
        Ok(Self {
            hid_pre: env.alloc_uninit_f32(max_batch * hid_d)?,
            hid: env.alloc_uninit_f32(max_batch * hid_d)?,
            out: env.alloc_uninit_f32(max_batch * out_d)?,
        })
    }
}

/// Shared zero-allocation backward work buffers reused across all Transformer blocks, CfC, and heads.
pub struct TrainBwdWork {
    pub dy: CudaSlice<f32>,
    pub tmp1_f32: CudaSlice<f32>,
    pub tmp2_f32: CudaSlice<f32>,
    pub dh_mid: CudaSlice<f32>,
    pub dm_curr: CudaSlice<f32>,
    pub dm_next: CudaSlice<f32>,
    pub dh_raw: CudaSlice<f32>,
    pub dh_from_glm: CudaSlice<f32>,
    pub dgate_logit: CudaSlice<f32>,
    pub d_bf: CudaSlice<half::bf16>,
    pub dq_bf: CudaSlice<half::bf16>,
    pub dk_bf: CudaSlice<half::bf16>,
    pub dv_bf: CudaSlice<half::bf16>,
    pub ff1_bf: CudaSlice<half::bf16>,
    pub ff2_bf: CudaSlice<half::bf16>,
    pub ff3_bf: CudaSlice<half::bf16>,
    pub lora_bf: CudaSlice<half::bf16>,
    pub dh_ego: CudaSlice<f32>,
    pub dh_tmp: CudaSlice<f32>,
    pub dz_t: CudaSlice<f32>,
    pub dz_proj: CudaSlice<f32>,
    pub d_raw_tau: CudaSlice<f32>,
    pub d_f_gate: CudaSlice<f32>,
    pub d_g1: CudaSlice<f32>,
    pub d_g2: CudaSlice<f32>,
    pub d_cfc_packed: CudaSlice<f32>,
    pub duz: CudaSlice<f32>,
    pub dz_prev: CudaSlice<f32>,
    pub dhid: CudaSlice<f32>,
    pub dhid_pre: CudaSlice<f32>,
    pub dwm_in: CudaSlice<f32>,
    pub dh_ego_wm: CudaSlice<f32>,
    pub dg1_tmp: CudaSlice<f32>,
    pub dg2_tmp: CudaSlice<f32>,
    pub denc_w: CudaSlice<f32>,
    pub denc_b: CudaSlice<f32>,
    pub denc_te: CudaSlice<f32>,
}

impl TrainBwdWork {
    fn new(env: &CudaEnv, max_batch: usize, layout: &crate::params::BrainLayout) -> Result<Self> {
        let rows = max_batch * N_TOKENS;
        let max_mlp_hid = D_MODEL.max(VETO_HIDDEN);
        Ok(Self {
            dy: env.alloc_uninit_f32(rows * D_MODEL)?,
            tmp1_f32: env.alloc_uninit_f32(rows * D_MODEL)?,
            tmp2_f32: env.alloc_uninit_f32(rows * D_MODEL)?,
            dh_mid: env.alloc_uninit_f32(rows * D_MODEL)?,
            dm_curr: env.alloc_uninit_f32(rows * D_MODEL)?,
            dm_next: env.alloc_uninit_f32(rows * D_MODEL)?,
            dh_raw: env.alloc_uninit_f32(rows * D_MODEL)?,
            dh_from_glm: env.alloc_uninit_f32(rows * D_MODEL)?,
            dgate_logit: env.alloc_uninit_f32(rows * D_MODEL)?,
            d_bf: env.alloc_bf16_uninit(rows * D_MODEL)?,
            dq_bf: env.alloc_bf16_uninit(rows * D_MODEL)?,
            dk_bf: env.alloc_bf16_uninit(rows * D_KV)?,
            dv_bf: env.alloc_bf16_uninit(rows * D_KV)?,
            ff1_bf: env.alloc_bf16_uninit(rows * D_FF)?,
            ff2_bf: env.alloc_bf16_uninit(rows * D_FF)?,
            ff3_bf: env.alloc_bf16_uninit(rows * D_FF)?,
            lora_bf: env.alloc_bf16_uninit(rows * LORA_RANK)?,
            dh_ego: env.alloc_uninit_f32(max_batch * H_EGO_DIM)?,
            dh_tmp: env.alloc_uninit_f32(max_batch * H_EGO_DIM)?,
            dz_t: env.alloc_uninit_f32(max_batch * D_MODEL)?,
            dz_proj: env.alloc_uninit_f32(max_batch * D_MODEL)?,
            d_raw_tau: env.alloc_uninit_f32(max_batch * D_MODEL)?,
            d_f_gate: env.alloc_uninit_f32(max_batch * D_MODEL)?,
            d_g1: env.alloc_uninit_f32(max_batch * D_MODEL)?,
            d_g2: env.alloc_uninit_f32(max_batch * D_MODEL)?,
            d_cfc_packed: env.alloc_uninit_f32(max_batch * 4 * D_MODEL)?,
            duz: env.alloc_uninit_f32(max_batch * 2 * D_MODEL)?,
            dz_prev: env.alloc_uninit_f32(max_batch * D_MODEL)?,
            dhid: env.alloc_uninit_f32(max_batch * max_mlp_hid)?,
            dhid_pre: env.alloc_uninit_f32(max_batch * max_mlp_hid)?,
            dwm_in: env.alloc_uninit_f32(max_batch * WORLD_IN_DIM)?,
            dh_ego_wm: env.alloc_uninit_f32(max_batch * H_EGO_DIM)?,
            dg1_tmp: env.alloc_uninit_f32(D_MODEL)?,
            dg2_tmp: env.alloc_uninit_f32(D_MODEL)?,
            denc_w: env.alloc_uninit_f32(layout.enc_w.len)?,
            denc_b: env.alloc_uninit_f32(layout.enc_b.len)?,
            denc_te: env.alloc_uninit_f32(layout.type_embed.len)?,
        })
    }
}

/// Persistent zero-allocation GPU scratch workspace for BF16 Tensor-Core full-BPTT training.
/// Eliminates all ~150 per-microbatch `cudaMalloc`/`cudaFree`/`cuMemsetD8`/NVML stalls and
/// uses BF16 FFN/QKV activations + fused RMSNorm-to-BF16 kernels (~2x faster PPO/S0 updates).
pub struct TrainScratch {
    pub max_batch: usize,
    pub max_k: usize,
    pub batch_size: usize,
    pub k_executed: usize,
    pub k_bar: f32,
    pub enc_pre_norm: CudaSlice<f32>,
    pub enc_inv_rms: CudaSlice<f32>,
    pub prelude: [TrainBlockSlot; 2],
    pub h_pre: CudaSlice<f32>,
    pub uz: CudaSlice<f32>,
    pub cfc_packed: CudaSlice<f32>,
    pub raw_tau: CudaSlice<f32>,
    pub f_gate: CudaSlice<f32>,
    pub g1: CudaSlice<f32>,
    pub g2: CudaSlice<f32>,
    pub z_t: CudaSlice<f32>,
    pub z_proj: CudaSlice<f32>,
    pub loop_slots: Vec<TrainLoopSlot>,
    pub coda: TrainBlockSlot,
    pub h_coda_pre_norm: CudaSlice<f32>,
    pub h_out: CudaSlice<f32>,
    pub coda_inv_rms: CudaSlice<f32>,
    pub h_ego: CudaSlice<f32>,
    pub actor_h: MlpTrainSlot,
    pub actor_g: MlpTrainSlot,
    pub critic_proxy: MlpTrainSlot,
    pub critic_canon: MlpTrainSlot,
    pub veto_ponder: MlpTrainSlot,
    pub wm_in: CudaSlice<f32>,
    pub world_model: MlpTrainSlot,
    pub dh_loop_a: CudaSlice<f32>,
    pub dh_loop_b: CudaSlice<f32>,
    pub dh_pre_acc: CudaSlice<f32>,
    pub wk: TrainBwdWork,
}

impl TrainScratch {
    pub fn new(env: &CudaEnv, max_batch: usize, max_k: usize) -> Result<Self> {
        let mk = max_k.clamp(1, K_MAX);
        let rows = max_batch * N_TOKENS;
        let layout = crate::params::BrainLayout::build();
        let mut loop_slots = Vec::with_capacity(mk);
        for _ in 0..mk {
            loop_slots.push(TrainLoopSlot::new(env, max_batch)?);
        }
        Ok(Self {
            max_batch,
            max_k: mk,
            batch_size: 0,
            k_executed: 0,
            k_bar: 1.0,
            enc_pre_norm: env.alloc_uninit_f32(rows * D_MODEL)?,
            enc_inv_rms: env.alloc_uninit_f32(rows)?,
            prelude: [
                TrainBlockSlot::new(env, max_batch, false)?,
                TrainBlockSlot::new(env, max_batch, false)?,
            ],
            h_pre: env.alloc_uninit_f32(rows * D_MODEL)?,
            uz: env.alloc_uninit_f32(max_batch * 2 * D_MODEL)?,
            cfc_packed: env.alloc_uninit_f32(max_batch * 4 * D_MODEL)?,
            raw_tau: env.alloc_uninit_f32(max_batch * D_MODEL)?,
            f_gate: env.alloc_uninit_f32(max_batch * D_MODEL)?,
            g1: env.alloc_uninit_f32(max_batch * D_MODEL)?,
            g2: env.alloc_uninit_f32(max_batch * D_MODEL)?,
            z_t: env.alloc_uninit_f32(max_batch * D_MODEL)?,
            z_proj: env.alloc_uninit_f32(max_batch * D_MODEL)?,
            loop_slots,
            coda: TrainBlockSlot::new(env, max_batch, false)?,
            h_coda_pre_norm: env.alloc_uninit_f32(rows * D_MODEL)?,
            h_out: env.alloc_uninit_f32(rows * D_MODEL)?,
            coda_inv_rms: env.alloc_uninit_f32(rows)?,
            h_ego: env.alloc_uninit_f32(max_batch * H_EGO_DIM)?,
            actor_h: MlpTrainSlot::new(env, max_batch, layout.actor_h.w1.rows, ACTOR_OUT)?,
            actor_g: MlpTrainSlot::new(env, max_batch, layout.actor_g.w1.rows, ACTOR_OUT)?,
            critic_proxy: MlpTrainSlot::new(env, max_batch, layout.critic_proxy.w1.rows, CRITIC_BINS)?,
            critic_canon: MlpTrainSlot::new(env, max_batch, layout.critic_canon.w1.rows, CRITIC_BINS)?,
            veto_ponder: MlpTrainSlot::new(env, max_batch, VETO_HIDDEN, VETO_OUT)?,
            wm_in: env.alloc_uninit_f32(max_batch * WORLD_IN_DIM)?,
            world_model: MlpTrainSlot::new(env, max_batch, layout.world_model.w1.rows, WORLD_PRED_DIM)?,
            dh_loop_a: env.alloc_uninit_f32(rows * D_MODEL)?,
            dh_loop_b: env.alloc_uninit_f32(rows * D_MODEL)?,
            dh_pre_acc: env.alloc_uninit_f32(rows * D_MODEL)?,
            wk: TrainBwdWork::new(env, max_batch, &layout)?,
        })
    }
}

impl GpuBrain {
    #[allow(clippy::too_many_arguments)]
    fn block_fwd_train_scratch(
        &self,
        env: &CudaEnv,
        kernels: &KernelBank,
        valid_mask: &CudaSlice<u32>,
        blk: &TransformerBlockLayout,
        lora: Option<&PassLayerLoraLayout>,
        slot: &mut TrainBlockSlot,
        y_out: &mut CudaSlice<f32>,
        b: usize,
        resid_scale: f32,
    ) -> Result<()> {
        let rows = b * N_TOKENS;

        // 1. Fused Pre-Attn RMSNorm + mask + f32->bf16 + inv_rms
        {
            let wn1 = self.params.w_f32.slice(blk.norm_attn_in.range());
            self.ops.fused_rmsnorm_mask_to_bf16_train(
                env,
                &slot.x_in,
                &wn1,
                valid_mask,
                &mut slot.xn1_bf,
                &mut slot.inv_rms_attn_in,
                rows,
                RMS_EPS,
            )?;
        }

        // 2. Direct BF16 Q/K/V GEMMs (+ optional per-pass LoRA directly in BF16!)
        {
            let wq = self.params.w_bf16.slice(blk.w_q.range());
            let wk = self.params.w_bf16.slice(blk.w_k.range());
            let wv = self.params.w_bf16.slice(blk.w_v.range());
            env.gemm_bf16(false, true, rows, D_MODEL, D_MODEL, 1.0, &slot.xn1_bf, &wq, 0.0, &mut slot.q_bf)?;
            env.gemm_bf16(false, true, rows, D_KV, D_MODEL, 1.0, &slot.xn1_bf, &wk, 0.0, &mut slot.k_bf)?;
            env.gemm_bf16(false, true, rows, D_KV, D_MODEL, 1.0, &slot.xn1_bf, &wv, 0.0, &mut slot.v_bf)?;
            if let (Some(l), Some(mids)) = (lora, slot.lora_mids.as_mut()) {
                let qa = self.params.w_bf16.slice(l.q_a.range());
                let qb = self.params.w_bf16.slice(l.q_b.range());
                env.gemm_bf16(false, true, rows, LORA_RANK, D_MODEL, 1.0, &slot.xn1_bf, &qa, 0.0, &mut mids[0])?;
                env.gemm_bf16(false, true, rows, D_MODEL, LORA_RANK, 1.0, &mids[0], &qb, 1.0, &mut slot.q_bf)?;

                let ka = self.params.w_bf16.slice(l.k_a.range());
                let kb = self.params.w_bf16.slice(l.k_b.range());
                env.gemm_bf16(false, true, rows, LORA_RANK, D_MODEL, 1.0, &slot.xn1_bf, &ka, 0.0, &mut mids[1])?;
                env.gemm_bf16(false, true, rows, D_KV, LORA_RANK, 1.0, &mids[1], &kb, 1.0, &mut slot.k_bf)?;

                let va = self.params.w_bf16.slice(l.v_a.range());
                let vb = self.params.w_bf16.slice(l.v_b.range());
                env.gemm_bf16(false, true, rows, LORA_RANK, D_MODEL, 1.0, &slot.xn1_bf, &va, 0.0, &mut mids[2])?;
                env.gemm_bf16(false, true, rows, D_KV, LORA_RANK, 1.0, &mids[2], &vb, 1.0, &mut slot.v_bf)?;
            }
        }

        // 3. Entity FlashAttention-2 BF16 forward + O-proj (+ LoRA_o)
        let scale = 1.0 / (D_H as f32).sqrt();
        kernels.entity_fa2_fwd_bf16(
            env,
            &slot.q_bf,
            &slot.k_bf,
            &slot.v_bf,
            valid_mask,
            &mut slot.o_bf,
            &mut slot.lse,
            None,
            b,
            H_Q,
            H_KV,
            scale,
        )?;
        {
            let wo = self.params.w_bf16.slice(blk.w_o.range());
            env.gemm_bf16_to_f32(false, true, rows, D_MODEL, D_MODEL, 1.0, &slot.o_bf, &wo, 0.0, &mut slot.o_proj)?;
            if let (Some(l), Some(mids)) = (lora, slot.lora_mids.as_mut()) {
                let oa = self.params.w_bf16.slice(l.o_a.range());
                let ob = self.params.w_bf16.slice(l.o_b.range());
                env.gemm_bf16(false, true, rows, LORA_RANK, D_MODEL, 1.0, &slot.o_bf, &oa, 0.0, &mut mids[3])?;
                env.gemm_bf16_to_f32(false, true, rows, D_MODEL, LORA_RANK, 1.0, &mids[3], &ob, 1.0, &mut slot.o_proj)?;
            }
        }

        // 4. Fused Post-Attn RMSNorm + Residual + Mask + Pre-FFN RMSNorm + f32->bf16 + both inv_rms!
        {
            let wn2 = self.params.w_f32.slice(blk.norm_attn_out.range());
            let wn3 = self.params.w_f32.slice(blk.norm_ffn_in.range());
            self.ops.fused_attn_post_to_ffn_in_train(
                env,
                &slot.x_in,
                &slot.o_proj,
                &wn2,
                &wn3,
                valid_mask,
                &mut slot.h_mid,
                &mut slot.hn2_bf,
                &mut slot.inv_rms_attn_out,
                &mut slot.inv_rms_ffn_in,
                rows,
                resid_scale,
                RMS_EPS,
            )?;
        }

        // 5. BF16 SwiGLU FFN (2x lower activation bandwidth vs FP32!) + Fused Post-FFN RMSNorm + Residual + Mask!
        {
            let wg = self.params.w_bf16.slice(blk.w_gate.range());
            let wu = self.params.w_bf16.slice(blk.w_up.range());
            let wd = self.params.w_bf16.slice(blk.w_down.range());
            env.gemm_bf16(false, true, rows, D_FF, D_MODEL, 1.0, &slot.hn2_bf, &wg, 0.0, &mut slot.ffn_u_bf)?;
            env.gemm_bf16(false, true, rows, D_FF, D_MODEL, 1.0, &slot.hn2_bf, &wu, 0.0, &mut slot.ffn_v_bf)?;
            kernels.swiglu_fwd_bf16(env, &slot.ffn_u_bf, &slot.ffn_v_bf, &mut slot.swi_bf, rows * D_FF)?;
            env.gemm_bf16_to_f32(false, true, rows, D_MODEL, D_FF, 1.0, &slot.swi_bf, &wd, 0.0, &mut slot.ffn_down)?;
        }
        {
            let wn4 = self.params.w_f32.slice(blk.norm_ffn_out.range());
            self.ops.fused_rmsnorm_resid_mask_train(
                env,
                &slot.h_mid,
                &slot.ffn_down,
                &wn4,
                valid_mask,
                y_out,
                &mut slot.inv_rms_ffn_out,
                rows,
                resid_scale,
                RMS_EPS,
            )?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn block_bwd_train_scratch(
        &mut self,
        env: &CudaEnv,
        kernels: &KernelBank,
        dy_in: &CudaSlice<f32>,
        valid_mask: &CudaSlice<u32>,
        blk: &TransformerBlockLayout,
        lora: Option<&PassLayerLoraLayout>,
        slot: &TrainBlockSlot,
        wk: &mut TrainBwdWork,
        dx_out: &mut CudaSlice<f32>,
        b: usize,
        resid_scale: f32,
    ) -> Result<()> {
        let rows = b * N_TOKENS;
        let td = rows * D_MODEL;
        env.stream
            .memcpy_dtod(&dy_in.slice(0..td), &mut wk.dy.slice_mut(0..td))?;
        self.ops.apply_token_mask_f32(env, &mut wk.dy, valid_mask, rows, D_MODEL)?;

        // 1. Post-FFN RMSNorm bwd -> wk.tmp1_f32 (dffn_down)
        {
            let wn4 = self.params.w_f32.slice(blk.norm_ffn_out.range());
            let mut dwn4 = self.params.grad_f32.slice_mut(blk.norm_ffn_out.range());
            if (resid_scale - 1.0).abs() < 1e-6 {
                kernels.rmsnorm_bwd(
                    env,
                    &wk.dy,
                    &slot.ffn_down,
                    &wn4,
                    &slot.inv_rms_ffn_out,
                    &mut wk.tmp1_f32,
                    &mut dwn4,
                    rows,
                    D_MODEL,
                )?;
            } else {
                env.stream
                    .memcpy_dtod(&wk.dy.slice(0..td), &mut wk.tmp2_f32.slice_mut(0..td))?;
                self.ops.scale_inplace_f32(env, &mut wk.tmp2_f32, resid_scale, td)?;
                kernels.rmsnorm_bwd(
                    env,
                    &wk.tmp2_f32,
                    &slot.ffn_down,
                    &wn4,
                    &slot.inv_rms_ffn_out,
                    &mut wk.tmp1_f32,
                    &mut dwn4,
                    rows,
                    D_MODEL,
                )?;
            }
        }

        // 2. BF16 SwiGLU FFN backward (zero FP32 D_FF temporaries!)
        kernels.f32_to_bf16(env, &wk.tmp1_f32, &mut wk.d_bf, td)?;
        {
            let wd = self.params.w_bf16.slice(blk.w_down.range());
            env.gemm_bf16(false, false, rows, D_FF, D_MODEL, 1.0, &wk.d_bf, &wd, 0.0, &mut wk.ff1_bf)?;
            let mut dwd = self.params.grad_f32.slice_mut(blk.w_down.range());
            env.gemm_bf16_to_f32(true, false, D_MODEL, D_FF, rows, 1.0, &wk.d_bf, &slot.swi_bf, 1.0, &mut dwd)?;
        }
        kernels.swiglu_bwd_bf16(
            env,
            &wk.ff1_bf,
            &slot.ffn_u_bf,
            &slot.ffn_v_bf,
            &mut wk.ff2_bf,
            &mut wk.ff3_bf,
            rows * D_FF,
        )?;
        {
            let wg = self.params.w_bf16.slice(blk.w_gate.range());
            let wu = self.params.w_bf16.slice(blk.w_up.range());
            env.gemm_bf16_to_f32(false, false, rows, D_MODEL, D_FF, 1.0, &wk.ff2_bf, &wg, 0.0, &mut wk.tmp1_f32)?;
            env.gemm_bf16_to_f32(false, false, rows, D_MODEL, D_FF, 1.0, &wk.ff3_bf, &wu, 1.0, &mut wk.tmp1_f32)?;
            {
                let mut dwg = self.params.grad_f32.slice_mut(blk.w_gate.range());
                env.gemm_bf16_to_f32(true, false, D_FF, D_MODEL, rows, 1.0, &wk.ff2_bf, &slot.hn2_bf, 1.0, &mut dwg)?;
            }
            {
                let mut dwu = self.params.grad_f32.slice_mut(blk.w_up.range());
                env.gemm_bf16_to_f32(true, false, D_FF, D_MODEL, rows, 1.0, &wk.ff3_bf, &slot.hn2_bf, 1.0, &mut dwu)?;
            }
        }
        self.ops.apply_token_mask_f32(env, &mut wk.tmp1_f32, valid_mask, rows, D_MODEL)?;

        // 3. Pre-FFN RMSNorm bwd + fused residual combine -> wk.dh_mid
        {
            let wn3 = self.params.w_f32.slice(blk.norm_ffn_in.range());
            let mut dwn3 = self.params.grad_f32.slice_mut(blk.norm_ffn_in.range());
            kernels.rmsnorm_bwd(
                env,
                &wk.tmp1_f32,
                &slot.h_mid,
                &wn3,
                &slot.inv_rms_ffn_in,
                &mut wk.tmp2_f32,
                &mut dwn3,
                rows,
                D_MODEL,
            )?;
        }
        self.ops.fused_add_resid_mask_f32(env, &wk.dy, &wk.tmp2_f32, valid_mask, &mut wk.dh_mid, rows, D_MODEL)?;

        // 4. Post-Attn RMSNorm bwd -> wk.tmp1_f32 (do_proj)
        {
            let wn2 = self.params.w_f32.slice(blk.norm_attn_out.range());
            let mut dwn2 = self.params.grad_f32.slice_mut(blk.norm_attn_out.range());
            if (resid_scale - 1.0).abs() < 1e-6 {
                kernels.rmsnorm_bwd(
                    env,
                    &wk.dh_mid,
                    &slot.o_proj,
                    &wn2,
                    &slot.inv_rms_attn_out,
                    &mut wk.tmp1_f32,
                    &mut dwn2,
                    rows,
                    D_MODEL,
                )?;
            } else {
                env.stream
                    .memcpy_dtod(&wk.dh_mid.slice(0..td), &mut wk.tmp2_f32.slice_mut(0..td))?;
                self.ops.scale_inplace_f32(env, &mut wk.tmp2_f32, resid_scale, td)?;
                kernels.rmsnorm_bwd(
                    env,
                    &wk.tmp2_f32,
                    &slot.o_proj,
                    &wn2,
                    &slot.inv_rms_attn_out,
                    &mut wk.tmp1_f32,
                    &mut dwn2,
                    rows,
                    D_MODEL,
                )?;
            }
        }

        // 5. O-proj + LoRA_o + FA-2 BF16 bwd + Q/K/V + LoRA_qkv
        kernels.f32_to_bf16(env, &wk.tmp1_f32, &mut wk.d_bf, td)?;
        {
            let wo = self.params.w_bf16.slice(blk.w_o.range());
            env.gemm_bf16_to_f32(false, false, rows, D_MODEL, D_MODEL, 1.0, &wk.d_bf, &wo, 0.0, &mut wk.tmp2_f32)?;
            let mut dwo = self.params.grad_f32.slice_mut(blk.w_o.range());
            env.gemm_bf16_to_f32(true, false, D_MODEL, D_MODEL, rows, 1.0, &wk.d_bf, &slot.o_bf, 1.0, &mut dwo)?;
        }
        if let (Some(l), Some(mids)) = (lora, slot.lora_mids.as_ref()) {
            let wb = self.params.w_bf16.slice(l.o_b.range());
            env.gemm_bf16(false, false, rows, LORA_RANK, D_MODEL, 1.0, &wk.d_bf, &wb, 0.0, &mut wk.lora_bf)?;
            {
                let mut dwb = self.params.grad_f32.slice_mut(l.o_b.range());
                env.gemm_bf16_to_f32(true, false, D_MODEL, LORA_RANK, rows, 1.0, &wk.d_bf, &mids[3], 1.0, &mut dwb)?;
            }
            let wa = self.params.w_bf16.slice(l.o_a.range());
            env.gemm_bf16_to_f32(false, false, rows, D_MODEL, LORA_RANK, 1.0, &wk.lora_bf, &wa, 1.0, &mut wk.tmp2_f32)?;
            {
                let mut dwa = self.params.grad_f32.slice_mut(l.o_a.range());
                env.gemm_bf16_to_f32(true, false, LORA_RANK, D_MODEL, rows, 1.0, &wk.lora_bf, &slot.o_bf, 1.0, &mut dwa)?;
            }
        }

        let scale = 1.0 / (D_H as f32).sqrt();
        kernels.f32_to_bf16(env, &wk.tmp2_f32, &mut wk.d_bf, td)?;
        kernels.entity_fa2_bwd_dq_dkdv_bf16(
            env,
            &slot.q_bf,
            &slot.k_bf,
            &slot.v_bf,
            &slot.o_bf,
            &wk.d_bf,
            &slot.lse,
            valid_mask,
            &mut wk.dq_bf,
            &mut wk.dk_bf,
            &mut wk.dv_bf,
            b,
            H_Q,
            H_KV,
            scale,
        )?;
        {
            let wq = self.params.w_bf16.slice(blk.w_q.range());
            let wk_w = self.params.w_bf16.slice(blk.w_k.range());
            let wv = self.params.w_bf16.slice(blk.w_v.range());
            env.gemm_bf16_to_f32(false, false, rows, D_MODEL, D_MODEL, 1.0, &wk.dq_bf, &wq, 0.0, &mut wk.tmp1_f32)?;
            env.gemm_bf16_to_f32(false, false, rows, D_MODEL, D_KV, 1.0, &wk.dk_bf, &wk_w, 1.0, &mut wk.tmp1_f32)?;
            env.gemm_bf16_to_f32(false, false, rows, D_MODEL, D_KV, 1.0, &wk.dv_bf, &wv, 1.0, &mut wk.tmp1_f32)?;
            {
                let mut dwq = self.params.grad_f32.slice_mut(blk.w_q.range());
                env.gemm_bf16_to_f32(true, false, D_MODEL, D_MODEL, rows, 1.0, &wk.dq_bf, &slot.xn1_bf, 1.0, &mut dwq)?;
            }
            {
                let mut dwk = self.params.grad_f32.slice_mut(blk.w_k.range());
                env.gemm_bf16_to_f32(true, false, D_KV, D_MODEL, rows, 1.0, &wk.dk_bf, &slot.xn1_bf, 1.0, &mut dwk)?;
            }
            {
                let mut dwv = self.params.grad_f32.slice_mut(blk.w_v.range());
                env.gemm_bf16_to_f32(true, false, D_KV, D_MODEL, rows, 1.0, &wk.dv_bf, &slot.xn1_bf, 1.0, &mut dwv)?;
            }
        }
        if let (Some(l), Some(mids)) = (lora, slot.lora_mids.as_ref()) {
            for (d_bf, out_d, mid_bf, a_sl, b_sl) in [
                (&wk.dq_bf, D_MODEL, &mids[0], l.q_a, l.q_b),
                (&wk.dk_bf, D_KV, &mids[1], l.k_a, l.k_b),
                (&wk.dv_bf, D_KV, &mids[2], l.v_a, l.v_b),
            ] {
                let wb = self.params.w_bf16.slice(b_sl.range());
                env.gemm_bf16(false, false, rows, LORA_RANK, out_d, 1.0, d_bf, &wb, 0.0, &mut wk.lora_bf)?;
                {
                    let mut dwb = self.params.grad_f32.slice_mut(b_sl.range());
                    env.gemm_bf16_to_f32(true, false, out_d, LORA_RANK, rows, 1.0, d_bf, mid_bf, 1.0, &mut dwb)?;
                }
                let wa = self.params.w_bf16.slice(a_sl.range());
                env.gemm_bf16_to_f32(false, false, rows, D_MODEL, LORA_RANK, 1.0, &wk.lora_bf, &wa, 1.0, &mut wk.tmp1_f32)?;
                {
                    let mut dwa = self.params.grad_f32.slice_mut(a_sl.range());
                    env.gemm_bf16_to_f32(true, false, LORA_RANK, D_MODEL, rows, 1.0, &wk.lora_bf, &slot.xn1_bf, 1.0, &mut dwa)?;
                }
            }
        }
        self.ops.apply_token_mask_f32(env, &mut wk.tmp1_f32, valid_mask, rows, D_MODEL)?;

        // 6. Pre-Attn RMSNorm bwd + final fused residual combine directly into dx_out!
        {
            let wn1 = self.params.w_f32.slice(blk.norm_attn_in.range());
            let mut dwn1 = self.params.grad_f32.slice_mut(blk.norm_attn_in.range());
            kernels.rmsnorm_bwd(
                env,
                &wk.tmp1_f32,
                &slot.x_in,
                &wn1,
                &slot.inv_rms_attn_in,
                &mut wk.tmp2_f32,
                &mut dwn1,
                rows,
                D_MODEL,
            )?;
        }
        self.ops.fused_add_resid_mask_f32(env, &wk.dh_mid, &wk.tmp2_f32, valid_mask, dx_out, rows, D_MODEL)?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn mlp_head_bwd_scratch(
        &mut self,
        env: &CudaEnv,
        kernels: &KernelBank,
        dout: &CudaSlice<f32>,
        x: &CudaSlice<f32>,
        mlp: &MlpHeadLayout,
        slot: &MlpTrainSlot,
        b: usize,
        dhid: &mut CudaSlice<f32>,
        dhid_pre: &mut CudaSlice<f32>,
        dx: &mut CudaSlice<f32>,
        dx_beta: f32,
    ) -> Result<()> {
        let hid_d = mlp.w1.rows;
        let out_d = mlp.w2.rows;
        {
            let mut db2 = self.params.grad_f32.slice_mut(mlp.b2.range());
            self.ops.bias_bwd_f32(env, dout, &mut db2, b, out_d)?;
        }
        self.linear_bwd(env, kernels, dout, &slot.hid, mlp.w2, b, dhid, 0.0, PrecisionMode::F32Strict)?;
        self.ops.silu_bwd_f32(env, dhid, &slot.hid_pre, dhid_pre, b * hid_d)?;
        {
            let mut db1 = self.params.grad_f32.slice_mut(mlp.b1.range());
            self.ops.bias_bwd_f32(env, dhid_pre, &mut db1, b, hid_d)?;
        }
        self.linear_bwd(env, kernels, dhid_pre, x, mlp.w1, b, dx, dx_beta, PrecisionMode::F32Strict)
    }

    /// Zero-allocation BF16 Tensor-Core training forward pass into persistent [`TrainScratch`].
    pub fn forward_train_scratch(
        &self,
        env: &CudaEnv,
        kernels: &KernelBank,
        input: &BrainInputBatch,
        k_passes: usize,
        sc: &mut TrainScratch,
    ) -> Result<()> {
        let b = input.batch_size;
        let k_run = k_passes.clamp(1, sc.max_k);
        ensure!(b <= sc.max_batch, "batch {b} exceeds TrainScratch::max_batch {}", sc.max_batch);
        let rows = b * N_TOKENS;
        let td = rows * D_MODEL;
        let layout = &self.params.layout;
        sc.batch_size = b;
        sc.k_executed = k_run;
        sc.k_bar = k_run as f32;

        // 1. Entity encoder + per-type RMSNorm -> prelude[0].x_in (zero copy!)
        {
            let w = self.params.w_f32.slice(layout.enc_w.range());
            let bias = self.params.w_f32.slice(layout.enc_b.range());
            let te = self.params.w_f32.slice(layout.type_embed.range());
            self.ops.entity_encode_fwd_f32(
                env,
                &input.x_in,
                &input.entity_types,
                &input.valid_mask,
                &w,
                &bias,
                &te,
                &mut sc.enc_pre_norm,
                rows,
                ENC_IN_DIM,
                D_MODEL,
            )?;
            let wn = self.params.w_f32.slice(layout.enc_norm.range());
            self.ops.entity_type_rmsnorm_fwd_f32(
                env,
                &sc.enc_pre_norm,
                &input.entity_types,
                &input.valid_mask,
                &wn,
                &mut sc.prelude[0].x_in,
                &mut sc.enc_inv_rms,
                rows,
                D_MODEL,
                RMS_EPS,
            )?;
        }

        // 2. Prelude (2 blocks: prelude[0] -> prelude[1].x_in -> h_pre)
        {
            let (p0, p1) = sc.prelude.split_at_mut(1);
            self.block_fwd_train_scratch(
                env, kernels, &input.valid_mask, &layout.prelude[0], None, &mut p0[0], &mut p1[0].x_in, b, 1.0,
            )?;
            self.block_fwd_train_scratch(
                env, kernels, &input.valid_mask, &layout.prelude[1], None, &mut p1[0], &mut sc.h_pre, b, 1.0,
            )?;
        }

        // 3. CfC Continuous-Time Temporal Cell + broadcast directly into loop_slots[0].h_before
        self.ops.pool_concat_cfc_in_f32(env, &sc.h_pre, &input.valid_mask, &input.z_prev, &mut sc.uz, b, N_TOKENS, D_MODEL)?;
        self.linear_fwd(env, kernels, &sc.uz, layout.cfc_w, b, &mut sc.cfc_packed, 0.0, PrecisionMode::F32Strict)?;
        {
            let cb = self.params.w_f32.slice(layout.cfc_b.range());
            self.ops.add_bias_f32(env, &mut sc.cfc_packed, &cb, b, 4 * D_MODEL)?;
        }
        self.ops.split_cfc_4_f32(env, &sc.cfc_packed, &mut sc.raw_tau, &mut sc.f_gate, &mut sc.g1, &mut sc.g2, b, D_MODEL)?;
        kernels.cfc_step_fwd(env, &sc.raw_tau, &sc.f_gate, &sc.g1, &sc.g2, &input.dt_e, &mut sc.z_t, b, D_MODEL, CFC_TAU_MIN)?;
        self.linear_fwd(env, kernels, &sc.z_t, layout.z_inject_w, b, &mut sc.z_proj, 0.0, PrecisionMode::F32Strict)?;
        {
            let zb = self.params.w_f32.slice(layout.z_inject_b.range());
            self.ops.add_bias_f32(env, &mut sc.z_proj, &zb, b, D_MODEL)?;
        }
        self.ops.broadcast_add_masked_f32(
            env,
            &sc.h_pre,
            &sc.z_proj,
            &input.valid_mask,
            &mut sc.loop_slots[0].h_before,
            b,
            N_TOKENS,
            D_MODEL,
        )?;
        self.ops.zero_f32(env, &mut sc.loop_slots[0].m_prev, td)?;

        // 4. Recurrent Looped Core (k = 0..k_run, zero allocations!)
        let loop_scale = 1.0 / (k_run as f32).sqrt();
        for k in 0..k_run {
            let (left, right) = sc.loop_slots.split_at_mut(k + 1);
            let slot = &mut left[k];
            {
                let rg1 = self.params.w_f32.slice(layout.inkling_g1[k].range());
                let rg2 = self.params.w_f32.slice(layout.inkling_g2[k].range());
                kernels.inkling_read_gate_fwd(
                    env,
                    &slot.h_before,
                    &sc.h_pre,
                    &slot.m_prev,
                    &rg1,
                    &rg2,
                    &mut slot.block0.x_in,
                    rows,
                    D_MODEL,
                )?;
            }
            self.ops.apply_token_mask_f32(env, &mut slot.block0.x_in, &input.valid_mask, rows, D_MODEL)?;
            self.block_fwd_train_scratch(
                env,
                kernels,
                &input.valid_mask,
                &layout.loop_blocks[0],
                Some(&layout.lora[k][0]),
                &mut slot.block0,
                &mut slot.block1.x_in,
                b,
                loop_scale,
            )?;
            self.block_fwd_train_scratch(
                env,
                kernels,
                &input.valid_mask,
                &layout.loop_blocks[1],
                Some(&layout.lora[k][1]),
                &mut slot.block1,
                &mut slot.h_raw,
                b,
                loop_scale,
            )?;
            {
                let gn = self.params.w_f32.slice(layout.glm_norm.range());
                self.ops.fused_rmsnorm_mask_to_bf16_train(
                    env,
                    &slot.h_raw,
                    &gn,
                    &input.valid_mask,
                    &mut slot.h_raw_norm_bf,
                    &mut slot.glm_inv_rms,
                    rows,
                    RMS_EPS,
                )?;
                let gw = self.params.w_bf16.slice(layout.glm_w.range());
                let gb = self.params.w_f32.slice(layout.glm_b.range());
                env.gemm_bf16_to_f32(false, true, rows, D_MODEL, D_MODEL, 1.0, &slot.h_raw_norm_bf, &gw, 0.0, &mut slot.gate_logit)?;
                self.ops.add_bias_f32(env, &mut slot.gate_logit, &gb, rows, D_MODEL)?;
            }
            if k + 1 < k_run {
                let next_slot = &mut right[0];
                kernels.glm_write_gate_fwd(
                    env,
                    &slot.h_before,
                    &slot.h_raw,
                    &slot.gate_logit,
                    &mut next_slot.h_before,
                    rows,
                    D_MODEL,
                    D_MODEL,
                    GLM_WRITE_GATE_BIAS,
                )?;
                self.ops.apply_token_mask_f32(env, &mut next_slot.h_before, &input.valid_mask, rows, D_MODEL)?;
                env.stream.memcpy_dtod(
                    &next_slot.h_before.slice(0..td),
                    &mut next_slot.m_prev.slice_mut(0..td),
                )?;
            } else {
                kernels.glm_write_gate_fwd(
                    env,
                    &slot.h_before,
                    &slot.h_raw,
                    &slot.gate_logit,
                    &mut sc.coda.x_in,
                    rows,
                    D_MODEL,
                    D_MODEL,
                    GLM_WRITE_GATE_BIAS,
                )?;
                self.ops.apply_token_mask_f32(env, &mut sc.coda.x_in, &input.valid_mask, rows, D_MODEL)?;
            }
        }

        // 5. Coda + Final Norm + h_ego
        self.block_fwd_train_scratch(
            env,
            kernels,
            &input.valid_mask,
            &layout.coda,
            None,
            &mut sc.coda,
            &mut sc.h_coda_pre_norm,
            b,
            1.0,
        )?;
        {
            let cn = self.params.w_f32.slice(layout.coda_final_norm.range());
            kernels.rmsnorm_fwd(env, &sc.h_coda_pre_norm, &cn, &mut sc.h_out, &mut sc.coda_inv_rms, rows, D_MODEL, RMS_EPS)?;
        }
        self.ops.apply_token_mask_f32(env, &mut sc.h_out, &input.valid_mask, rows, D_MODEL)?;
        self.ops.extract_ego_concat_f32(env, &sc.h_out, &sc.z_t, &mut sc.h_ego, b, N_TOKENS, D_MODEL)?;

        // 6. Specialized FP32 MLP Heads (zero allocs!)
        self.mlp_head_infer_f32_into(env, &self.params.w_f32, &sc.h_ego, &layout.actor_h, b, &mut sc.actor_h.hid_pre, &mut sc.actor_h.hid, &mut sc.actor_h.out)?;
        self.mlp_head_infer_f32_into(env, &self.params.w_f32, &sc.h_ego, &layout.actor_g, b, &mut sc.actor_g.hid_pre, &mut sc.actor_g.hid, &mut sc.actor_g.out)?;
        self.mlp_head_infer_f32_into(env, &self.params.w_f32, &sc.h_ego, &layout.critic_proxy, b, &mut sc.critic_proxy.hid_pre, &mut sc.critic_proxy.hid, &mut sc.critic_proxy.out)?;
        self.mlp_head_infer_f32_into(env, &self.params.w_f32, &sc.h_ego, &layout.critic_canon, b, &mut sc.critic_canon.hid_pre, &mut sc.critic_canon.hid, &mut sc.critic_canon.out)?;
        self.mlp_head_infer_f32_into(env, &self.params.w_f32, &sc.h_ego, &layout.veto_ponder, b, &mut sc.veto_ponder.hid_pre, &mut sc.veto_ponder.hid, &mut sc.veto_ponder.out)?;
        Ok(())
    }

    /// Zero-allocation Cerebellar World Model forward into [`TrainScratch`].
    pub fn forward_wm_scratch(
        &self,
        env: &CudaEnv,
        act_dt: &CudaSlice<f32>,
        sc: &mut TrainScratch,
    ) -> Result<()> {
        let b = sc.batch_size;
        let layout = &self.params.layout.world_model;
        self.ops.concat_wm_in_f32(env, &sc.h_ego, act_dt, &mut sc.wm_in, b, H_EGO_DIM, WORLD_AUX_DIM)?;
        self.mlp_head_infer_f32_into(
            env,
            &self.params.w_f32,
            &sc.wm_in,
            layout,
            b,
            &mut sc.world_model.hid_pre,
            &mut sc.world_model.hid,
            &mut sc.world_model.out,
        )
    }

    /// Zero-allocation Cerebellar World Model backward into `sc.wk.dh_ego_wm` + param grads.
    pub fn backward_wm_scratch(
        &mut self,
        env: &CudaEnv,
        kernels: &KernelBank,
        d_pred: &CudaSlice<f32>,
        sc: &mut TrainScratch,
    ) -> Result<()> {
        let b = sc.batch_size;
        let layout = self.params.layout.world_model;
        self.mlp_head_bwd_scratch(
            env,
            kernels,
            d_pred,
            &sc.wm_in,
            &layout,
            &sc.world_model,
            b,
            &mut sc.wk.dhid,
            &mut sc.wk.dhid_pre,
            &mut sc.wk.dwm_in,
            0.0,
        )?;
        self.ops.zero_f32(env, &mut sc.wk.dh_ego_wm, b * H_EGO_DIM)?;
        self.ops.slice_dwm_in_to_dego_f32(env, &sc.wk.dwm_in, &mut sc.wk.dh_ego_wm, b, H_EGO_DIM, WORLD_AUX_DIM)
    }

    /// Zero-allocation BF16 Tensor-Core full-BPTT backward pass from [`TrainScratch`].
    /// When `include_wm_extra` is true, adds `sc.wk.dh_ego_wm * wm_trunk_scale` into `dh_ego`.
    #[allow(clippy::too_many_arguments)]
    pub fn backward_train_scratch(
        &mut self,
        env: &CudaEnv,
        kernels: &KernelBank,
        input: &BrainInputBatch,
        sc: &mut TrainScratch,
        grads: &BrainHeadGradients<'_>,
        include_wm_extra: bool,
    ) -> Result<()> {
        let b = sc.batch_size;
        let rows = b * N_TOKENS;
        let td = rows * D_MODEL;
        let layout = self.params.layout.clone();

        let wm_s = grads.wm_trunk_scale.unwrap_or(1.0);
        let ah_s = grads.actor_h_trunk_scale.unwrap_or(1.0);
        let cr_s = grads.critic_trunk_scale.unwrap_or(1.0);

        self.ops.zero_f32(env, &mut sc.wk.dh_ego, b * H_EGO_DIM)?;
        if include_wm_extra && wm_s != 0.0 {
            self.ops.add_inplace_f32(env, &mut sc.wk.dh_ego, &sc.wk.dh_ego_wm, wm_s, b * H_EGO_DIM)?;
        } else if let Some(extra) = grads.d_h_ego_extra {
            if wm_s != 0.0 {
                self.ops.add_inplace_f32(env, &mut sc.wk.dh_ego, extra, wm_s, b * H_EGO_DIM)?;
            }
        }

        // 6. Specialized Heads Backward
        if let Some(d_ah) = grads.d_actor_h {
            if (ah_s - 1.0).abs() < 1e-6 {
                self.mlp_head_bwd_scratch(env, kernels, d_ah, &sc.h_ego, &layout.actor_h, &sc.actor_h, b, &mut sc.wk.dhid, &mut sc.wk.dhid_pre, &mut sc.wk.dh_ego, 1.0)?;
            } else {
                self.mlp_head_bwd_scratch(env, kernels, d_ah, &sc.h_ego, &layout.actor_h, &sc.actor_h, b, &mut sc.wk.dhid, &mut sc.wk.dhid_pre, &mut sc.wk.dh_tmp, 0.0)?;
                if ah_s != 0.0 {
                    self.ops.add_inplace_f32(env, &mut sc.wk.dh_ego, &sc.wk.dh_tmp, ah_s, b * H_EGO_DIM)?;
                }
            }
        }
        if let Some(d_ag) = grads.d_actor_g {
            self.mlp_head_bwd_scratch(env, kernels, d_ag, &sc.h_ego, &layout.actor_g, &sc.actor_g, b, &mut sc.wk.dhid, &mut sc.wk.dhid_pre, &mut sc.wk.dh_ego, 1.0)?;
        }
        if let Some(d_cp) = grads.d_critic_proxy_logits {
            if (cr_s - 1.0).abs() < 1e-6 {
                self.mlp_head_bwd_scratch(env, kernels, d_cp, &sc.h_ego, &layout.critic_proxy, &sc.critic_proxy, b, &mut sc.wk.dhid, &mut sc.wk.dhid_pre, &mut sc.wk.dh_ego, 1.0)?;
            } else {
                self.mlp_head_bwd_scratch(env, kernels, d_cp, &sc.h_ego, &layout.critic_proxy, &sc.critic_proxy, b, &mut sc.wk.dhid, &mut sc.wk.dhid_pre, &mut sc.wk.dh_tmp, 0.0)?;
                if cr_s != 0.0 {
                    self.ops.add_inplace_f32(env, &mut sc.wk.dh_ego, &sc.wk.dh_tmp, cr_s, b * H_EGO_DIM)?;
                }
            }
        }
        if let Some(d_cc) = grads.d_critic_canon_logits {
            if (cr_s - 1.0).abs() < 1e-6 {
                self.mlp_head_bwd_scratch(env, kernels, d_cc, &sc.h_ego, &layout.critic_canon, &sc.critic_canon, b, &mut sc.wk.dhid, &mut sc.wk.dhid_pre, &mut sc.wk.dh_ego, 1.0)?;
            } else {
                self.mlp_head_bwd_scratch(env, kernels, d_cc, &sc.h_ego, &layout.critic_canon, &sc.critic_canon, b, &mut sc.wk.dhid, &mut sc.wk.dhid_pre, &mut sc.wk.dh_tmp, 0.0)?;
                if cr_s != 0.0 {
                    self.ops.add_inplace_f32(env, &mut sc.wk.dh_ego, &sc.wk.dh_tmp, cr_s, b * H_EGO_DIM)?;
                }
            }
        }
        if let Some(d_vp) = grads.d_veto_ponder {
            self.mlp_head_bwd_scratch(env, kernels, d_vp, &sc.h_ego, &layout.veto_ponder, &sc.veto_ponder, b, &mut sc.wk.dhid, &mut sc.wk.dhid_pre, &mut sc.wk.dh_ego, 1.0)?;
        }

        // Split dh_ego -> sc.dh_loop_a (dh_out) and sc.wk.dz_t (ZERO allocations!)
        self.ops.zero_f32(env, &mut sc.dh_loop_a, td)?;
        self.ops.zero_f32(env, &mut sc.wk.dz_t, b * D_MODEL)?;
        if let Some(dz_extra) = grads.d_z_t_extra {
            self.ops.add_inplace_f32(env, &mut sc.wk.dz_t, dz_extra, 1.0, b * D_MODEL)?;
        }
        self.ops.extract_ego_concat_bwd_f32(env, &sc.wk.dh_ego, &mut sc.dh_loop_a, &mut sc.wk.dz_t, b, N_TOKENS, D_MODEL)?;
        self.ops.apply_token_mask_f32(env, &mut sc.dh_loop_a, &input.valid_mask, rows, D_MODEL)?;

        // 5. Coda Final RMSNorm -> sc.dh_loop_b (dh_coda_pre) -> Coda Block Bwd -> sc.dh_loop_a
        {
            let cn = self.params.w_f32.slice(layout.coda_final_norm.range());
            let mut dcn = self.params.grad_f32.slice_mut(layout.coda_final_norm.range());
            kernels.rmsnorm_bwd(
                env,
                &sc.dh_loop_a,
                &sc.h_coda_pre_norm,
                &cn,
                &sc.coda_inv_rms,
                &mut sc.dh_loop_b,
                &mut dcn,
                rows,
                D_MODEL,
            )?;
        }
        self.block_bwd_train_scratch(
            env, kernels, &sc.dh_loop_b, &input.valid_mask, &layout.coda, None, &sc.coda, &mut sc.wk, &mut sc.dh_loop_a, b, 1.0,
        )?;
        // Now sc.dh_loop_a holds dh_loop!

        // 4. Recurrent Looped Core Exact Full BPTT (k = k_executed-1 ..= 0)
        let loop_scale = 1.0 / sc.k_bar.max(1.0).sqrt();
        self.ops.zero_f32(env, &mut sc.wk.dm_curr, td)?;
        self.ops.zero_f32(env, &mut sc.dh_pre_acc, td)?;

        for k in (0..sc.k_executed).rev() {
            // Combine incoming sc.dh_loop_a (dh_loop) + dm_curr -> sc.dh_loop_b (dh_next)
            self.ops.fused_add_resid_mask_f32(env, &sc.dh_loop_a, &sc.wk.dm_curr, &input.valid_mask, &mut sc.dh_loop_b, rows, D_MODEL)?;

            let pass = &sc.loop_slots[k];
            // GLM-5.4 write gate backward
            kernels.glm_write_gate_bwd(
                env,
                &sc.dh_loop_b,
                &pass.h_before,
                &pass.h_raw,
                &pass.gate_logit,
                &mut sc.wk.dh_from_glm,
                &mut sc.wk.dh_raw,
                &mut sc.wk.dgate_logit,
                rows,
                D_MODEL,
                D_MODEL,
                GLM_WRITE_GATE_BIAS,
            )?;
            {
                let mut dgb = self.params.grad_f32.slice_mut(layout.glm_b.range());
                self.ops.bias_bwd_f32(env, &sc.wk.dgate_logit, &mut dgb, rows, D_MODEL)?;
            }
            kernels.f32_to_bf16(env, &sc.wk.dgate_logit, &mut sc.wk.d_bf, td)?;
            {
                let gw = self.params.w_bf16.slice(layout.glm_w.range());
                env.gemm_bf16_to_f32(false, false, rows, D_MODEL, D_MODEL, 1.0, &sc.wk.d_bf, &gw, 0.0, &mut sc.wk.tmp1_f32)?;
                let mut dgw = self.params.grad_f32.slice_mut(layout.glm_w.range());
                env.gemm_bf16_to_f32(true, false, D_MODEL, D_MODEL, rows, 1.0, &sc.wk.d_bf, &pass.h_raw_norm_bf, 1.0, &mut dgw)?;
            }
            {
                let gn = self.params.w_f32.slice(layout.glm_norm.range());
                let mut dgn = self.params.grad_f32.slice_mut(layout.glm_norm.range());
                kernels.rmsnorm_bwd(
                    env,
                    &sc.wk.tmp1_f32,
                    &pass.h_raw,
                    &gn,
                    &pass.glm_inv_rms,
                    &mut sc.wk.tmp2_f32,
                    &mut dgn,
                    rows,
                    D_MODEL,
                )?;
            }
            // dh_raw = mask * (dh_raw + dh_raw_from_norm) -> put into sc.dh_loop_b
            self.ops.fused_add_resid_mask_f32(env, &sc.wk.dh_raw, &sc.wk.tmp2_f32, &input.valid_mask, &mut sc.dh_loop_b, rows, D_MODEL)?;

            // Shared blocks backward (layer 1 -> layer 0): dh_loop_b -> dh_loop_a -> dh_loop_b
            self.block_bwd_train_scratch(
                env, kernels, &sc.dh_loop_b, &input.valid_mask, &layout.loop_blocks[1], Some(&layout.lora[k][1]), &pass.block1, &mut sc.wk, &mut sc.dh_loop_a, b, loop_scale,
            )?;
            self.block_bwd_train_scratch(
                env, kernels, &sc.dh_loop_a, &input.valid_mask, &layout.loop_blocks[0], Some(&layout.lora[k][0]), &pass.block0, &mut sc.wk, &mut sc.dh_loop_b, b, loop_scale,
            )?;

            // Inkling read gate backward
            {
                let rg1 = self.params.w_f32.slice(layout.inkling_g1[k].range());
                let rg2 = self.params.w_f32.slice(layout.inkling_g2[k].range());
                self.ops.zero_f32(env, &mut sc.wk.dg1_tmp, D_MODEL)?;
                self.ops.zero_f32(env, &mut sc.wk.dg2_tmp, D_MODEL)?;
                kernels.inkling_read_gate_bwd(
                    env,
                    &sc.dh_loop_b,
                    &sc.h_pre,
                    &pass.m_prev,
                    &rg1,
                    &rg2,
                    &mut sc.wk.tmp1_f32,
                    &mut sc.wk.tmp2_f32,
                    &mut sc.wk.dm_next,
                    &mut sc.wk.dg1_tmp,
                    &mut sc.wk.dg2_tmp,
                    rows,
                    D_MODEL,
                )?;
                let mut dg1 = self.params.grad_f32.slice_mut(layout.inkling_g1[k].range());
                self.ops.add_inplace_f32(env, &mut dg1, &sc.wk.dg1_tmp, 1.0, D_MODEL)?;
                let mut dg2 = self.params.grad_f32.slice_mut(layout.inkling_g2[k].range());
                self.ops.add_inplace_f32(env, &mut dg2, &sc.wk.dg2_tmp, 1.0, D_MODEL)?;
            }
            self.ops.add_inplace_f32(env, &mut sc.dh_pre_acc, &sc.wk.tmp2_f32, 1.0, td)?;
            self.ops.fused_add_resid_mask_f32(env, &sc.wk.dh_from_glm, &sc.wk.tmp1_f32, &input.valid_mask, &mut sc.dh_loop_a, rows, D_MODEL)?;
            self.ops.apply_token_mask_f32(env, &mut sc.wk.dm_next, &input.valid_mask, rows, D_MODEL)?;
            std::mem::swap(&mut sc.wk.dm_curr, &mut sc.wk.dm_next);
        }

        // 3. Memory Cross-Inject & CfC Backward (sc.dh_loop_a holds final dh_loop)
        self.ops.apply_token_mask_f32(env, &mut sc.dh_loop_a, &input.valid_mask, rows, D_MODEL)?;
        self.ops.add_inplace_f32(env, &mut sc.dh_pre_acc, &sc.dh_loop_a, 1.0, td)?;

        self.ops.broadcast_add_masked_bwd_dz_f32(env, &sc.dh_loop_a, &input.valid_mask, &mut sc.wk.dz_proj, b, N_TOKENS, D_MODEL)?;
        {
            let mut dzb = self.params.grad_f32.slice_mut(layout.z_inject_b.range());
            self.ops.bias_bwd_f32(env, &sc.wk.dz_proj, &mut dzb, b, D_MODEL)?;
        }
        self.linear_bwd(env, kernels, &sc.wk.dz_proj, &sc.z_t, layout.z_inject_w, b, &mut sc.wk.dz_t, 1.0, PrecisionMode::F32Strict)?;
        kernels.cfc_step_bwd(
            env,
            &sc.wk.dz_t,
            &sc.raw_tau,
            &sc.f_gate,
            &sc.g1,
            &sc.g2,
            &input.dt_e,
            &mut sc.wk.d_raw_tau,
            &mut sc.wk.d_f_gate,
            &mut sc.wk.d_g1,
            &mut sc.wk.d_g2,
            b,
            D_MODEL,
            CFC_TAU_MIN,
        )?;
        self.ops.merge_cfc_4_bwd_f32(
            env,
            &sc.wk.d_raw_tau,
            &sc.wk.d_f_gate,
            &sc.wk.d_g1,
            &sc.wk.d_g2,
            &sc.g1,
            &sc.g2,
            &mut sc.wk.d_cfc_packed,
            b,
            D_MODEL,
        )?;
        {
            let mut dcb = self.params.grad_f32.slice_mut(layout.cfc_b.range());
            self.ops.bias_bwd_f32(env, &sc.wk.d_cfc_packed, &mut dcb, b, 4 * D_MODEL)?;
        }
        self.linear_bwd(env, kernels, &sc.wk.d_cfc_packed, &sc.uz, layout.cfc_w, b, &mut sc.wk.duz, 0.0, PrecisionMode::F32Strict)?;
        self.ops.zero_f32(env, &mut sc.wk.dz_prev, b * D_MODEL)?;
        self.ops.pool_concat_cfc_in_bwd_f32(
            env,
            &sc.wk.duz,
            &input.valid_mask,
            &mut sc.dh_pre_acc,
            &mut sc.wk.dz_prev,
            b,
            N_TOKENS,
            D_MODEL,
        )?;
        self.ops.apply_token_mask_f32(env, &mut sc.dh_pre_acc, &input.valid_mask, rows, D_MODEL)?;

        // 2. Prelude Backward (block 1 -> block 0): dh_pre_acc -> dh_loop_b -> dh_loop_a (de0)
        self.block_bwd_train_scratch(
            env, kernels, &sc.dh_pre_acc, &input.valid_mask, &layout.prelude[1], None, &sc.prelude[1], &mut sc.wk, &mut sc.dh_loop_b, b, 1.0,
        )?;
        self.block_bwd_train_scratch(
            env, kernels, &sc.dh_loop_b, &input.valid_mask, &layout.prelude[0], None, &sc.prelude[0], &mut sc.wk, &mut sc.dh_loop_a, b, 1.0,
        )?;

        // 1. Entity Encoder Backward (Per-Type RMSNorm + Linear + Type Embed)
        {
            let wn = self.params.w_f32.slice(layout.enc_norm.range());
            let mut dwn = self.params.grad_f32.slice_mut(layout.enc_norm.range());
            self.ops.entity_type_rmsnorm_bwd_f32(
                env,
                &sc.dh_loop_a,
                &sc.enc_pre_norm,
                &input.entity_types,
                &input.valid_mask,
                &wn,
                &sc.enc_inv_rms,
                &mut sc.dh_loop_b,
                &mut dwn,
                rows,
                D_MODEL,
            )?;
        }
        {
            self.ops.zero_f32(env, &mut sc.wk.denc_w, layout.enc_w.len)?;
            self.ops.zero_f32(env, &mut sc.wk.denc_b, layout.enc_b.len)?;
            self.ops.zero_f32(env, &mut sc.wk.denc_te, layout.type_embed.len)?;
            self.ops.entity_encode_bwd_params_f32(
                env,
                &sc.dh_loop_b,
                &input.x_in,
                &input.entity_types,
                &input.valid_mask,
                &mut sc.wk.denc_w,
                &mut sc.wk.denc_b,
                &mut sc.wk.denc_te,
                rows,
                ENC_IN_DIM,
                D_MODEL,
            )?;
            let mut dw = self.params.grad_f32.slice_mut(layout.enc_w.range());
            self.ops.add_inplace_f32(env, &mut dw, &sc.wk.denc_w, 1.0, layout.enc_w.len)?;
            let mut db = self.params.grad_f32.slice_mut(layout.enc_b.range());
            self.ops.add_inplace_f32(env, &mut db, &sc.wk.denc_b, 1.0, layout.enc_b.len)?;
            let mut dte = self.params.grad_f32.slice_mut(layout.type_embed.range());
            self.ops.add_inplace_f32(env, &mut dte, &sc.wk.denc_te, 1.0, layout.type_embed.len)?;
        }
        Ok(())
    }
}
