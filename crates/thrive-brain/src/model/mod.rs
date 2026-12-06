//! `GpuBrain`: Full `6.21M`-param Entity-Set Looped Transformer + `CfC` + Cerebellar World Model
//! + Dual Actors (`pi_H`, `pi_G`) + Dual Distributional Critics (`V_proxy`, `V_canon`) + Veto/Ponder
//! with SM 8.6 BF16 Tensor-Core forward/backward, strict FP32 path for `KS-4` FD gradcheck,
//! exact full BPTT across all `K = 1..12` passes, Geiping distributed-`K`, and EVC adaptive early exit.

use anyhow::{Result, ensure};
use cudarc::driver::CudaSlice;
use serde::{Deserialize, Serialize};
use thrive_cuda::CudaEnv;
use thrive_kernels::KernelBank;
use thrive_math::SplitMix64;
use thrive_motor::{HybridActionIntent, apply_intent_mask};
use thrive_obs::{CanonicalObservation, unmirror_action};
use thrive_sim::CarState;

use crate::ops::BrainOps;
use crate::params::{
    ACTOR_BIN, ACTOR_CONT, BrainParams, D_MODEL, ENC_IN_DIM, K_MAX, N_TOKENS,
    VETO_HIDDEN, VETO_OUT, WORLD_PRED_DIM,
};

mod backward;
mod compact_idx;
mod forward;
mod merged;
mod train_scratch;
mod train_scratch_fast;

pub use forward::InferScratch;
pub use merged::MergedLoopWeights;
pub use train_scratch::{FfnF16Mode, TrainScratch};

/// Whether the coda block runs as ego-query cross-attention.
///
/// The trunk reads only the ego token of its last block (`h_ego = H_out[:, 0, :] || z_t`), so the
/// coda's self-attention over all 32 tokens computes 31 rows nobody uses. Running it with the ego
/// token as the single query against all 32 keys/values gives the same `h_ego` and the same
/// gradients for a small fraction of the block's cost. This is on by default;
/// `THRIVE_CODA_SELF_ATTN=1` restores the original full block as an A/B reference.
pub fn coda_cross_attention_default() -> bool {
    static DEFAULT: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *DEFAULT.get_or_init(|| {
        !matches!(
            std::env::var("THRIVE_CODA_SELF_ATTN").as_deref(),
            Ok("1") | Ok("true") | Ok("TRUE")
        )
    })
}

/// Whether ego-query coda cross-attention uses weight absorption (`q_abs = q @ W_K`,
/// `mixed = softmax(q_abs @ X^T) @ X`, `o = mixed @ W_V^T`, inspired by DeepSeek MLA and
/// NitroLearn `_look_once`). On by default; `THRIVE_CODA_NO_ABSORB=1` selects standard ragged K/V.
pub fn coda_absorbed_default() -> bool {
    static DEFAULT: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *DEFAULT.get_or_init(|| {
        !matches!(
            std::env::var("THRIVE_CODA_NO_ABSORB").as_deref(),
            Ok("1") | Ok("true") | Ok("TRUE")
        )
    })
}

/// Default SM 8.6 full-rate `FP16`-accum (`CUBLAS_COMPUTE_16F`, 51.2 TFLOPS) SwiGLU FFN mode.
///
/// - Default: [`FfnF16Mode::All`] (zero-sync exact power-of-two dynamic gradient scaling on `dX`
///   and `dW`; beats legacy BF16 cosine vs strict FP32 on mature S3 checkpoints while keeping ALL
///   accumulated residual streams strictly IEEE FP32).
/// - `THRIVE_FFN_DW_F32=1`: [`FfnF16Mode::FwdDx`] (keeps `CUBLAS_COMPUTE_32F` for FFN `dW`).
/// - `THRIVE_FFN_BF16=1`: [`FfnF16Mode::Off`] (also disables `bf16_branch` so 7-bit BF16
///   `ffn_down` rounding is never enabled by fallback).
pub fn ffn_f16_default() -> FfnF16Mode {
    static DEFAULT: std::sync::OnceLock<FfnF16Mode> = std::sync::OnceLock::new();
    *DEFAULT.get_or_init(|| {
        let is_set = |k: &str| {
            matches!(
                std::env::var(k).as_deref(),
                Ok("1") | Ok("true") | Ok("TRUE")
            )
        };
        if is_set("THRIVE_FFN_BF16") {
            FfnF16Mode::Off
        } else if is_set("THRIVE_FFN_DW_F32") {
            FfnF16Mode::FwdDx
        } else {
            FfnF16Mode::All
        }
    })
}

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

/// Host/GPU-uploaded batch of canonical observations + `CfC` recurrent state + continuous `dt_e`.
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

    /// Pack a slice of [`CanonicalObservation`]s, previous `CfC` hidden states `[B][256]`, and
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

/// Cached activations for one 4-norm Sandwich GQA + `SwiGLU` Transformer block (full BPTT).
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

/// Cached activations for one 2-layer `SiLU` MLP head.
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

    // Sample legal binary buttons first so grounded cars mask pitch/yaw/roll unless jumping
    // (`!on_ground || jump`) and airborne cars mask steer, matching `vm_sample_actor_to_motor` 1:1.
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

    let cont_allowed = if let Some(c) = car {
        let air_or_jump = !c.on_ground || bin_bool[0];
        [true, c.on_ground, air_or_jump, air_or_jump, air_or_jump, true]
    } else {
        [true; ACTOR_CONT]
    };

    for i in 0..ACTOR_CONT {
        let a = (softplus_f32(actor_17[2 * i]) + 1.0) as f64;
        let b = (softplus_f32(actor_17[2 * i + 1]) + 1.0) as f64;
        let mean_u = a / (a + b);
        let u = if !cont_allowed[i] {
            0.5
        } else if stochastic {
            let ga = sample_gamma_ge1(a, rng);
            let gb = sample_gamma_ge1(b, rng);
            (ga / (ga + gb)).clamp(1e-5, 1.0 - 1e-5)
        } else {
            mean_u.clamp(1e-5, 1.0 - 1e-5)
        };
        if cont_allowed[i] {
            let ln_b = lgamma_f64(a) + lgamma_f64(b) - lgamma_f64(a + b);
            log_prob += (a - 1.0) * u.ln() + (b - 1.0) * (1.0 - u).ln() - ln_b;
            entropy += ln_b
                - (a - 1.0) * digamma_f64(a)
                - (b - 1.0) * digamma_f64(b)
                + (a + b - 2.0) * digamma_f64(a + b);
        }

        cont_raw_u01[i] = u as f32;
        cont_mean[i] = (2.24 * mean_u - 1.12).clamp(-1.0, 1.0) as f32;
        cont_val[i] = if cont_allowed[i] {
            (2.24 * u - 1.12).clamp(-1.0, 1.0) as f32
        } else {
            0.0
        };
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
}
