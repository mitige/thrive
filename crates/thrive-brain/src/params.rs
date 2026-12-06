//! Contiguous GPU parameter slab for `thrive-brain` (`6,204,592` params = `6.205M`, `12.41 MiB` BF16),
//! fused `AdamW` optimizer with compile-time type-state [`ResetOptimizerToken`] for mandatory Dusk
//! `reset_optimizer_state()`, and atomic [`WeightSnapshot`] for `KS-1` rollback.

use anyhow::{Result, ensure};
use cudarc::driver::CudaSlice;
use half::bf16;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use thrive_cuda::CudaEnv;
use thrive_kernels::{AdamWConfig, KernelBank};
use thrive_math::SplitMix64;
use thrive_obs::{ENTITY_TYPE_COUNT, FOURIER_AGE_DIM, PADDED_ENTITY_COUNT, RAW_ENTITY_FEAT_DIM};

use crate::ops::BrainOps;

// Exact architectural dimensions matching Spec 02 §3.3
pub const N_TOKENS: usize = PADDED_ENTITY_COUNT; // 32 (28 semantic + 4 warp pad)
pub const ENC_IN_DIM: usize = RAW_ENTITY_FEAT_DIM + FOURIER_AGE_DIM; // 60 + 8 = 68
pub const D_MODEL: usize = 256;
pub const H_Q: usize = 8;
pub const H_KV: usize = 4;
pub const D_H: usize = 32;
pub const D_KV: usize = H_KV * D_H; // 128
pub const D_FF: usize = 768;
pub const K_MAX: usize = 12;
pub const LORA_RANK: usize = 16;
pub const H_EGO_DIM: usize = D_MODEL * 2; // 512 (H_out[:,0,:] || z_t)
pub const ACTOR_CONT: usize = 6; // throttle, steer, pitch, yaw, roll, swivel_x -> 12 Beta params
pub const ACTOR_BIN: usize = 5; // jump, boost, handbrake, ball_cam_toggle, look_back
pub const ACTOR_OUT: usize = ACTOR_CONT * 2 + ACTOR_BIN; // 17
pub const CRITIC_BINS: usize = 51; // HL-Gauss distributional critic
pub const CRITIC_V_MIN: f32 = -15.0;
pub const CRITIC_V_MAX: f32 = 15.0;
pub const CRITIC_SIGMA: f32 = 0.75 * ((CRITIC_V_MAX - CRITIC_V_MIN) / (CRITIC_BINS as f32 - 1.0));
pub const WORLD_AUX_DIM: usize = 12; // 6 cont + 5 bin + 1 dt_pred
pub const WORLD_IN_DIM: usize = H_EGO_DIM + WORLD_AUX_DIM; // 524
pub const WORLD_PRED_DIM: usize = 20; // d_ball(6) + d_ego(6) + d_opp(6) + next_dt(1) + touch_logit(1)
pub const VETO_HIDDEN: usize = 128;
pub const VETO_OUT: usize = 3; // veto_logit, ponder_logit, evc_value
pub const RMS_EPS: f32 = 1e-5;
pub const CFC_TAU_MIN: f32 = 1e-3;

/// Descriptor of a contiguous parameter tensor inside the flat slab.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct ParamSlice {
    pub offset: usize,
    pub len: usize,
    pub rows: usize,
    pub cols: usize,
}

impl ParamSlice {
    #[inline]
    pub fn range(&self) -> std::ops::Range<usize> {
        self.offset..self.offset + self.len
    }
}

/// 4-norm Sandwich `RMSNorm` + GQA (8:4, Dh=32) + `SwiGLU` (`d_ff=768`) Transformer block.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct TransformerBlockLayout {
    pub norm_attn_in: ParamSlice,  // [256]
    pub w_q: ParamSlice,           // [256, 256]
    pub w_k: ParamSlice,           // [128, 256]
    pub w_v: ParamSlice,           // [128, 256]
    pub w_o: ParamSlice,           // [256, 256]
    pub norm_attn_out: ParamSlice, // [256]
    pub norm_ffn_in: ParamSlice,   // [256]
    pub w_gate: ParamSlice,        // [768, 256]
    pub w_up: ParamSlice,          // [768, 256]
    pub w_down: ParamSlice,        // [256, 768]
    pub norm_ffn_out: ParamSlice,  // [256]
}

impl TransformerBlockLayout {
    /// Contiguous parameter range covering `[w_gate; w_up]` (`[2 * D_FF, D_MODEL]`).
    #[inline]
    pub fn w_gate_up_range(&self) -> std::ops::Range<usize> {
        debug_assert_eq!(self.w_gate.offset + self.w_gate.len, self.w_up.offset);
        self.w_gate.offset..(self.w_up.offset + self.w_up.len)
    }

    /// Contiguous parameter range covering `[w_gate; w_up; w_down]` (`3 * D_FF * D_MODEL`).
    #[inline]
    pub fn w_ffn_all_range(&self) -> std::ops::Range<usize> {
        debug_assert_eq!(self.w_gate.offset + self.w_gate.len, self.w_up.offset);
        debug_assert_eq!(self.w_up.offset + self.w_up.len, self.w_down.offset);
        self.w_gate.offset..(self.w_down.offset + self.w_down.len)
    }
}

/// Per-pass, per-layer `LoRA` bank (`r = 16`) on `Q, K, V, O`.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct PassLayerLoraLayout {
    pub q_a: ParamSlice, // [16, 256]
    pub q_b: ParamSlice, // [256, 16]
    pub k_a: ParamSlice, // [16, 256]
    pub k_b: ParamSlice, // [128, 16]
    pub v_a: ParamSlice, // [16, 256]
    pub v_b: ParamSlice, // [128, 16]
    pub o_a: ParamSlice, // [16, 256]
    pub o_b: ParamSlice, // [256, 16]
}

/// Two-layer `SiLU` MLP head (`in -> hid -> out`).
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct MlpHeadLayout {
    pub w1: ParamSlice,
    pub b1: ParamSlice,
    pub w2: ParamSlice,
    pub b2: ParamSlice,
}

/// Complete deterministic layout of all `6,204,592` parameters in `thrive-brain`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BrainLayout {
    pub total_params: usize,
    // 1. Entity tokenizers + embeds
    pub enc_w: ParamSlice,        // [8 * 256, 68]
    pub enc_b: ParamSlice,        // [8, 256]
    pub enc_norm: ParamSlice,     // [8, 256]
    pub type_embed: ParamSlice,   // [8, 256]
    // 2. Prelude (2 Transformer blocks)
    pub prelude: [TransformerBlockLayout; 2],
    // 3. CfC Continuous-Time Temporal Cell + Broadcast
    pub cfc_w: ParamSlice,        // [1024, 512]
    pub cfc_b: ParamSlice,        // [1024]
    pub z_inject_w: ParamSlice,   // [256, 256]
    pub z_inject_b: ParamSlice,   // [256]
    // 4. Looped Core (2 shared blocks + GLM-5.4 write gate + Inkling read gates)
    pub loop_blocks: [TransformerBlockLayout; 2],
    pub glm_norm: ParamSlice,     // [256]
    pub glm_w: ParamSlice,        // [256, 256]
    pub glm_b: ParamSlice,        // [256]
    pub inkling_g1: [ParamSlice; K_MAX], // 12 x [256] (zero-init)
    pub inkling_g2: [ParamSlice; K_MAX], // 12 x [256] (zero-init)
    // 5. Per-pass LoRA bank (12 passes x 2 shared layers)
    pub lora: [[PassLayerLoraLayout; 2]; K_MAX],
    // 6. Coda (1 Transformer block + final norm)
    pub coda: TransformerBlockLayout,
    pub coda_final_norm: ParamSlice, // [256]
    // 7. Dual Actors + Dual Distributional Critics
    pub actor_h: MlpHeadLayout,      // 512 -> 256 -> 17 (Habit)
    pub actor_g: MlpHeadLayout,      // 512 -> 256 -> 17 (Sovereign, proxy-masked)
    pub critic_proxy: MlpHeadLayout, // 512 -> 256 -> 51
    pub critic_canon: MlpHeadLayout, // 512 -> 256 -> 51
    // 8. Cerebellar Forward World Model + Veto/Ponder + Early-Exit Probe
    pub world_model: MlpHeadLayout,  // 524 -> 256 -> 20
    pub veto_ponder: MlpHeadLayout,  // 512 -> 128 -> 3
    pub exit_probe_w: ParamSlice,    // [17, 256]
    pub exit_probe_b: ParamSlice,    // [17]
}

struct SlabAllocator {
    cursor: usize,
}

impl SlabAllocator {
    fn new() -> Self {
        Self { cursor: 0 }
    }

    fn alloc(&mut self, rows: usize, cols: usize) -> ParamSlice {
        let len = rows * cols;
        let s = ParamSlice {
            offset: self.cursor,
            len,
            rows,
            cols,
        };
        self.cursor += len;
        s
    }

    fn alloc_vec(&mut self, len: usize) -> ParamSlice {
        self.alloc(1, len)
    }

    fn alloc_block(&mut self) -> TransformerBlockLayout {
        TransformerBlockLayout {
            norm_attn_in: self.alloc_vec(D_MODEL),
            w_q: self.alloc(D_MODEL, D_MODEL),
            w_k: self.alloc(D_KV, D_MODEL),
            w_v: self.alloc(D_KV, D_MODEL),
            w_o: self.alloc(D_MODEL, D_MODEL),
            norm_attn_out: self.alloc_vec(D_MODEL),
            norm_ffn_in: self.alloc_vec(D_MODEL),
            w_gate: self.alloc(D_FF, D_MODEL),
            w_up: self.alloc(D_FF, D_MODEL),
            w_down: self.alloc(D_MODEL, D_FF),
            norm_ffn_out: self.alloc_vec(D_MODEL),
        }
    }

    fn alloc_lora_layer(&mut self) -> PassLayerLoraLayout {
        PassLayerLoraLayout {
            q_a: self.alloc(LORA_RANK, D_MODEL),
            q_b: self.alloc(D_MODEL, LORA_RANK),
            k_a: self.alloc(LORA_RANK, D_MODEL),
            k_b: self.alloc(D_KV, LORA_RANK),
            v_a: self.alloc(LORA_RANK, D_MODEL),
            v_b: self.alloc(D_KV, LORA_RANK),
            o_a: self.alloc(LORA_RANK, D_MODEL),
            o_b: self.alloc(D_MODEL, LORA_RANK),
        }
    }

    fn alloc_mlp(&mut self, in_d: usize, hid_d: usize, out_d: usize) -> MlpHeadLayout {
        MlpHeadLayout {
            w1: self.alloc(hid_d, in_d),
            b1: self.alloc_vec(hid_d),
            w2: self.alloc(out_d, hid_d),
            b2: self.alloc_vec(out_d),
        }
    }
}

impl BrainLayout {
    pub fn build() -> Self {
        let mut a = SlabAllocator::new();
        let enc_w = a.alloc(ENTITY_TYPE_COUNT * D_MODEL, ENC_IN_DIM);
        let enc_b = a.alloc(ENTITY_TYPE_COUNT, D_MODEL);
        let enc_norm = a.alloc(ENTITY_TYPE_COUNT, D_MODEL);
        let type_embed = a.alloc(ENTITY_TYPE_COUNT, D_MODEL);

        let prelude = [a.alloc_block(), a.alloc_block()];

        let cfc_w = a.alloc(4 * D_MODEL, 2 * D_MODEL);
        let cfc_b = a.alloc_vec(4 * D_MODEL);
        let z_inject_w = a.alloc(D_MODEL, D_MODEL);
        let z_inject_b = a.alloc_vec(D_MODEL);

        let loop_blocks = [a.alloc_block(), a.alloc_block()];
        let glm_norm = a.alloc_vec(D_MODEL);
        let glm_w = a.alloc(D_MODEL, D_MODEL);
        let glm_b = a.alloc_vec(D_MODEL);
        let inkling_g1 = std::array::from_fn(|_| a.alloc_vec(D_MODEL));
        let inkling_g2 = std::array::from_fn(|_| a.alloc_vec(D_MODEL));

        let lora = std::array::from_fn(|_| [a.alloc_lora_layer(), a.alloc_lora_layer()]);

        let coda = a.alloc_block();
        let coda_final_norm = a.alloc_vec(D_MODEL);

        let actor_h = a.alloc_mlp(H_EGO_DIM, D_MODEL, ACTOR_OUT);
        let actor_g = a.alloc_mlp(H_EGO_DIM, D_MODEL, ACTOR_OUT);
        let critic_proxy = a.alloc_mlp(H_EGO_DIM, D_MODEL, CRITIC_BINS);
        let critic_canon = a.alloc_mlp(H_EGO_DIM, D_MODEL, CRITIC_BINS);

        let world_model = a.alloc_mlp(WORLD_IN_DIM, D_MODEL, WORLD_PRED_DIM);
        let veto_ponder = a.alloc_mlp(H_EGO_DIM, VETO_HIDDEN, VETO_OUT);
        let exit_probe_w = a.alloc(ACTOR_OUT, D_MODEL);
        let exit_probe_b = a.alloc_vec(ACTOR_OUT);

        Self {
            total_params: a.cursor,
            enc_w,
            enc_b,
            enc_norm,
            type_embed,
            prelude,
            cfc_w,
            cfc_b,
            z_inject_w,
            z_inject_b,
            loop_blocks,
            glm_norm,
            glm_w,
            glm_b,
            inkling_g1,
            inkling_g2,
            lora,
            coda,
            coda_final_norm,
            actor_h,
            actor_g,
            critic_proxy,
            critic_canon,
            world_model,
            veto_ponder,
            exit_probe_w,
            exit_probe_b,
        }
    }

    /// Return all 2D matrix slices eligible for `EGGROLL` / `LOO-ROLL` low-rank ES perturbation.
    pub fn es_matrix_slices(&self) -> Vec<(&'static str, ParamSlice)> {
        let mut out = Vec::with_capacity(32);
        for (i, b) in self.prelude.iter().enumerate() {
            let tag = if i == 0 { "pre0" } else { "pre1" };
            let _ = tag;
            out.push(("prelude.w_q", b.w_q));
            out.push(("prelude.w_v", b.w_v));
            out.push(("prelude.w_o", b.w_o));
            out.push(("prelude.w_down", b.w_down));
        }
        for b in &self.loop_blocks {
            out.push(("loop.w_q", b.w_q));
            out.push(("loop.w_v", b.w_v));
            out.push(("loop.w_o", b.w_o));
            out.push(("loop.w_down", b.w_down));
        }
        out.push(("coda.w_q", self.coda.w_q));
        out.push(("coda.w_o", self.coda.w_o));
        out.push(("coda.w_down", self.coda.w_down));
        out.push(("actor_h.w1", self.actor_h.w1));
        out.push(("actor_h.w2", self.actor_h.w2));
        out.push(("actor_g.w1", self.actor_g.w1));
        out.push(("actor_g.w2", self.actor_g.w2));
        out
    }

    /// Exact BF16 weight footprint in MiB (`total_params * 2 / 1024^2`).
    pub fn bf16_mib(&self) -> f64 {
        (self.total_params * 2) as f64 / (1024.0 * 1024.0)
    }
}

fn fill_normal(buf: &mut [f32], s: ParamSlice, std: f32, rng: &mut SplitMix64) {
    for v in &mut buf[s.range()] {
        *v = rng.next_normal_f32() * std;
    }
}

fn fill_const(buf: &mut [f32], s: ParamSlice, val: f32) {
    for v in &mut buf[s.range()] {
        *v = val;
    }
}

fn init_block(buf: &mut [f32], b: &TransformerBlockLayout, rng: &mut SplitMix64, resid_scale: f32) {
    fill_const(buf, b.norm_attn_in, 1.0);
    fill_const(buf, b.norm_attn_out, 1.0);
    fill_const(buf, b.norm_ffn_in, 1.0);
    fill_const(buf, b.norm_ffn_out, 1.0);

    let std_d = (1.0 / D_MODEL as f32).sqrt();
    let std_ff = (1.0 / D_FF as f32).sqrt();
    fill_normal(buf, b.w_q, std_d, rng);
    fill_normal(buf, b.w_k, std_d, rng);
    fill_normal(buf, b.w_v, std_d, rng);
    fill_normal(buf, b.w_o, std_d * resid_scale, rng);
    fill_normal(buf, b.w_gate, std_d, rng);
    fill_normal(buf, b.w_up, std_d, rng);
    fill_normal(buf, b.w_down, std_ff * resid_scale, rng);
}

fn init_mlp(buf: &mut [f32], m: &MlpHeadLayout, rng: &mut SplitMix64, out_scale: f32) {
    fill_normal(buf, m.w1, (2.0 / m.w1.cols as f32).sqrt(), rng);
    fill_const(buf, m.b1, 0.0);
    fill_normal(buf, m.w2, (1.0 / m.w2.cols as f32).sqrt() * out_scale, rng);
    fill_const(buf, m.b2, 0.0);
}

/// Generate deterministic initial FP32 parameter vector for `BrainLayout`.
pub fn init_host_weights(layout: &BrainLayout, seed: u64) -> Vec<f32> {
    let mut rng = SplitMix64::new(seed);
    let mut w = vec![0.0_f32; layout.total_params];

    // Entity encoders & embeddings
    fill_normal(&mut w, layout.enc_w, (1.0 / ENC_IN_DIM as f32).sqrt(), &mut rng);
    fill_const(&mut w, layout.enc_b, 0.0);
    fill_const(&mut w, layout.enc_norm, 1.0);
    fill_normal(&mut w, layout.type_embed, 0.02, &mut rng);

    // Prelude (2 blocks)
    for b in &layout.prelude {
        init_block(&mut w, b, &mut rng, 0.5);
    }

    // CfC cell + z broadcast
    fill_normal(&mut w, layout.cfc_w, (1.0 / (2 * D_MODEL) as f32).sqrt(), &mut rng);
    fill_const(&mut w, layout.cfc_b, 0.0);
    // Initialize raw_tau bias slightly positive so tau starts around ~0.7 s
    for i in 0..D_MODEL {
        w[layout.cfc_b.offset + i] = 0.25;
    }
    fill_normal(&mut w, layout.z_inject_w, (1.0 / D_MODEL as f32).sqrt() * 0.25, &mut rng);
    fill_const(&mut w, layout.z_inject_b, 0.0);

    // Looped Core (2 shared blocks + GLM-5.4 write gate + Inkling zero-init read gates)
    for b in &layout.loop_blocks {
        init_block(&mut w, b, &mut rng, 0.35);
    }
    fill_const(&mut w, layout.glm_norm, 1.0);
    fill_normal(&mut w, layout.glm_w, (1.0 / D_MODEL as f32).sqrt() * 0.25, &mut rng);
    fill_const(&mut w, layout.glm_b, 0.0); // Kernel adds GLM_WRITE_GATE_BIAS = -1.5!
    for k in 0..K_MAX {
        fill_const(&mut w, layout.inkling_g1[k], 0.0);
        fill_const(&mut w, layout.inkling_g2[k], 0.0);
    }

    // Per-pass LoRA bank: Kaiming A, strictly zero B
    let std_a = (1.0 / D_MODEL as f32).sqrt();
    for k in 0..K_MAX {
        for layer in 0..2 {
            let l = &layout.lora[k][layer];
            fill_normal(&mut w, l.q_a, std_a, &mut rng);
            fill_const(&mut w, l.q_b, 0.0);
            fill_normal(&mut w, l.k_a, std_a, &mut rng);
            fill_const(&mut w, l.k_b, 0.0);
            fill_normal(&mut w, l.v_a, std_a, &mut rng);
            fill_const(&mut w, l.v_b, 0.0);
            fill_normal(&mut w, l.o_a, std_a, &mut rng);
            fill_const(&mut w, l.o_b, 0.0);
        }
    }

    // Coda
    init_block(&mut w, &layout.coda, &mut rng, 0.5);
    fill_const(&mut w, layout.coda_final_norm, 1.0);

    // Dual Actors (small output scale for smooth Beta(alpha≈1.7, beta≈1.7) at init)
    init_mlp(&mut w, &layout.actor_h, &mut rng, 0.05);
    init_mlp(&mut w, &layout.actor_g, &mut rng, 0.05);

    // Dual Distributional Critics
    init_mlp(&mut w, &layout.critic_proxy, &mut rng, 0.05);
    init_mlp(&mut w, &layout.critic_canon, &mut rng, 0.05);

    // World Model + Veto/Ponder + Early-Exit Probe
    init_mlp(&mut w, &layout.world_model, &mut rng, 0.1);
    init_mlp(&mut w, &layout.veto_ponder, &mut rng, 0.05);
    fill_normal(&mut w, layout.exit_probe_w, (1.0 / D_MODEL as f32).sqrt() * 0.1, &mut rng);
    fill_const(&mut w, layout.exit_probe_b, 0.0);

    w
}

/// GPU-resident weights (FP32 master + BF16 shadow) and FP32 gradient accumulator.
pub struct BrainParams {
    pub layout: BrainLayout,
    pub w_f32: CudaSlice<f32>,
    pub w_bf16: CudaSlice<bf16>,
    pub grad_f32: CudaSlice<f32>,
}

impl BrainParams {
    pub fn new_random(env: &CudaEnv, kernels: &KernelBank, seed: u64) -> Result<Self> {
        let layout = BrainLayout::build();
        let host = init_host_weights(&layout, seed);
        Self::from_host_f32(env, kernels, layout, &host)
    }

    pub fn from_host_f32(
        env: &CudaEnv,
        kernels: &KernelBank,
        layout: BrainLayout,
        host: &[f32],
    ) -> Result<Self> {
        ensure!(
            host.len() == layout.total_params,
            "BrainParams::from_host_f32 len mismatch: {} != {}",
            host.len(),
            layout.total_params
        );
        let w_f32 = env.stream.clone_htod(host)?;
        let mut w_bf16 = env.alloc_bf16(layout.total_params)?;
        kernels.f32_to_bf16(env, &w_f32, &mut w_bf16, layout.total_params)?;
        let grad_f32 = env.alloc_f32(layout.total_params)?;
        Ok(Self {
            layout,
            w_f32,
            w_bf16,
            grad_f32,
        })
    }

    pub fn from_host_bf16(
        env: &CudaEnv,
        kernels: &KernelBank,
        layout: BrainLayout,
        host: &[bf16],
    ) -> Result<Self> {
        ensure!(
            host.len() == layout.total_params,
            "BrainParams::from_host_bf16 len mismatch: {} != {}",
            host.len(),
            layout.total_params
        );
        let w_bf16 = env.stream.clone_htod(host)?;
        let mut w_f32 = env.alloc_f32(layout.total_params)?;
        kernels.bf16_to_f32(env, &w_bf16, &mut w_f32, layout.total_params)?;
        let grad_f32 = env.alloc_f32(layout.total_params)?;
        Ok(Self {
            layout,
            w_f32,
            w_bf16,
            grad_f32,
        })
    }

    /// Synchronize BF16 shadow weights from FP32 master weights on GPU.
    pub fn sync_bf16_from_f32(&mut self, env: &CudaEnv, kernels: &KernelBank) -> Result<()> {
        kernels.f32_to_bf16(env, &self.w_f32, &mut self.w_bf16, self.layout.total_params)
    }

    /// Zero all FP32 gradients on GPU in one launch.
    pub fn zero_grad(&mut self, env: &CudaEnv, ops: &BrainOps) -> Result<()> {
        ops.zero_f32(env, &mut self.grad_f32, self.layout.total_params)
    }

    /// Global L2 norm of gradients and optional in-place gradient clipping.
    pub fn clip_grad_norm(&mut self, env: &CudaEnv, ops: &BrainOps, max_norm: f32) -> Result<f32> {
        let norm = ops.l2_norm_f32(env, &self.grad_f32, self.layout.total_params)?;
        if norm.is_finite() && norm > max_norm && max_norm > 0.0 {
            ops.scale_inplace_f32(env, &mut self.grad_f32, max_norm / norm, self.layout.total_params)?;
        }
        Ok(norm)
    }

    /// Snapshot live GPU weights for atomic `KS-1` rollback (single GPU-to-GPU copy).
    pub fn snapshot_trainable(&self, env: &CudaEnv) -> Result<WeightSnapshot> {
        let mut f32_copy = env.alloc_uninit_f32(self.layout.total_params)?;
        let mut bf16_copy = env.alloc_bf16_uninit(self.layout.total_params)?;
        env.stream.memcpy_dtod(&self.w_f32, &mut f32_copy)?;
        env.stream.memcpy_dtod(&self.w_bf16, &mut bf16_copy)?;
        Ok(WeightSnapshot {
            w_f32: f32_copy,
            w_bf16: bf16_copy,
        })
    }

    /// Atomically restore live GPU weights from a [`WeightSnapshot`] (`KS-1` rollback).
    pub fn restore_snapshot(&mut self, env: &CudaEnv, snap: &WeightSnapshot) -> Result<()> {
        env.stream.memcpy_dtod(&snap.w_f32, &mut self.w_f32)?;
        env.stream.memcpy_dtod(&snap.w_bf16, &mut self.w_bf16)?;
        Ok(())
    }

    /// Apply Shrink-Perturb (`w <- alpha * w + beta * fresh_init(seed)`) on GPU (`MO-MF-PBT`).
    pub fn shrink_perturb(
        &mut self,
        env: &CudaEnv,
        ops: &BrainOps,
        alpha: f32,
        beta: f32,
        seed: u64,
    ) -> Result<()> {
        let fresh = init_host_weights(&self.layout, seed);
        let d_fresh = env.stream.clone_htod(&fresh)?;
        ops.shrink_perturb_f32(
            env,
            &mut self.w_f32,
            &mut self.w_bf16,
            &d_fresh,
            alpha,
            beta,
            self.layout.total_params,
        )
    }

    /// Compute canonical SHA-256 over the BF16 weight bytes (exact lineage identifier).
    pub fn weights_sha256_bf16(&self, env: &CudaEnv) -> Result<String> {
        let host = env.stream.clone_dtoh(&self.w_bf16)?;
        let mut hasher = Sha256::new();
        for &v in &host {
            hasher.update(v.to_bits().to_le_bytes());
        }
        Ok(hex::encode(hasher.finalize()))
    }

    /// Download BF16 weights to host (for checkpointing).
    pub fn download_bf16(&self, env: &CudaEnv) -> Result<Vec<bf16>> {
        Ok(env.stream.clone_dtoh(&self.w_bf16)?)
    }

    /// Download FP32 master weights to host.
    pub fn download_f32(&self, env: &CudaEnv) -> Result<Vec<f32>> {
        Ok(env.stream.clone_dtoh(&self.w_f32)?)
    }

    /// Copy live weights from another `BrainParams` (GPU-to-GPU).
    pub fn copy_weights_from(&mut self, env: &CudaEnv, src: &BrainParams) -> Result<()> {
        env.stream.memcpy_dtod(&src.w_f32, &mut self.w_f32)?;
        env.stream.memcpy_dtod(&src.w_bf16, &mut self.w_bf16)?;
        Ok(())
    }
}

/// GPU-resident atomic weight snapshot used by `thrive-dusk` for `KS-1` rollback
/// and by `thrive-evo` for zero-overhead GPU opponent/snapshot/exploiter inference.
pub struct WeightSnapshot {
    pub w_f32: CudaSlice<f32>,
    pub w_bf16: CudaSlice<bf16>,
}

impl WeightSnapshot {
    /// Upload host BF16 weights into a GPU-resident inference snapshot (`37.2 MiB` VRAM, no grads/optim).
    pub fn from_host_bf16(
        env: &CudaEnv,
        kernels: &KernelBank,
        host_bf16: &[bf16],
    ) -> Result<Self> {
        let n = host_bf16.len();
        let w_bf16 = env.stream.clone_htod(host_bf16)?;
        let mut w_f32 = env.alloc_uninit_f32(n)?;
        kernels.bf16_to_f32(env, &w_bf16, &mut w_f32, n)?;
        Ok(Self { w_f32, w_bf16 })
    }

    /// Overwrite an existing GPU snapshot in-place from host BF16 weights (zero `cudaMalloc`).
    pub fn copy_from_host_bf16(
        &mut self,
        env: &CudaEnv,
        kernels: &KernelBank,
        host_bf16: &[bf16],
    ) -> Result<()> {
        let n = host_bf16.len();
        ensure!(n == self.w_bf16.len(), "WeightSnapshot length mismatch: {} != {}", n, self.w_bf16.len());
        env.stream.memcpy_htod(host_bf16, &mut self.w_bf16)?;
        kernels.bf16_to_f32(env, &self.w_bf16, &mut self.w_f32, n)?;
        Ok(())
    }
}

/// Compile-time proof token that `BrainOptimizer::reset_optimizer_state()` has JUST executed.
///
/// `thrive-dusk` requires this token to enter Phase 4 consolidation (`quiddity` `R25-R40` invariant:
/// stale `AdamW` `v_t ≈ 1e-9` can never survive into Dusk!).
pub struct ResetOptimizerToken<'a> {
    pub optim: &'a mut BrainOptimizer,
}

/// Fused GPU `AdamW` optimizer for `BrainParams` (`m`, `v` in FP32, single-pass shadow BF16 sync).
pub struct BrainOptimizer {
    pub m: CudaSlice<f32>,
    pub v: CudaSlice<f32>,
    pub nonfinite_flag: CudaSlice<u32>,
    /// Max step counter across all parameter groups (kept in sync for display/lineage compatibility).
    pub step: u64,
    /// Per-group `AdamW` bias-correction step counter for trunk `[0 .. actor_h.w1.offset]`.
    pub step_trunk: u64,
    /// Per-group `AdamW` bias-correction step counter for dual actors `[actor_h.w1.offset .. critic_proxy.w1.offset]`.
    pub step_actor: u64,
    /// Per-group `AdamW` bias-correction step counter for dual critics `[critic_proxy.w1.offset .. world_model.w1.offset]`.
    pub step_critic: u64,
    /// Per-group `AdamW` bias-correction step counter for aux heads (`world_model`, `veto_ponder`, `exit_probe`).
    pub step_aux: u64,
    pub total_params: usize,
    pub lr: f32,
    pub beta1: f32,
    pub beta2: f32,
    pub eps: f32,
    pub weight_decay: f32,
    pub max_grad_norm: f32,
    /// Relative LR multiplier for the shared Transformer+CfC trunk (`[0..actor_h]`; `0.0` freezes trunk cleanly).
    pub trunk_lr_scale: f32,
    /// Relative LR multiplier for critics + world model + veto heads (`[critic_proxy..total]`).
    pub critic_lr_scale: f32,
}

impl BrainOptimizer {
    pub fn new(env: &CudaEnv, total_params: usize, lr: f32) -> Result<Self> {
        Ok(Self {
            m: env.alloc_f32(total_params)?,
            v: env.alloc_f32(total_params)?,
            nonfinite_flag: env.alloc_u32(1)?,
            step: 0,
            step_trunk: 0,
            step_actor: 0,
            step_critic: 0,
            step_aux: 0,
            total_params,
            lr,
            beta1: 0.9,
            beta2: 0.999,
            eps: 1e-8,
            weight_decay: 0.01,
            max_grad_norm: 1.0,
            trunk_lr_scale: 1.0,
            critic_lr_scale: 1.0,
        })
    }

    /// Snapshot all 5 `AdamW` step counters `[step, step_trunk, step_actor, step_critic, step_aux]`.
    pub fn step_counts(&self) -> [u64; 5] {
        [
            self.step,
            self.step_trunk,
            self.step_actor,
            self.step_critic,
            self.step_aux,
        ]
    }

    /// Restore all 5 `AdamW` step counters `[step, step_trunk, step_actor, step_critic, step_aux]`
    /// (e.g. when preserving main PPO optimizer state across Dusk consolidation).
    pub fn set_step_counts(&mut self, c: [u64; 5]) {
        self.step = c[0];
        self.step_trunk = c[1];
        self.step_actor = c[2];
        self.step_critic = c[3];
        self.step_aux = c[4];
    }

    /// Mandatory `reset_optimizer_state()`: zeroes GPU `m` and `v` buffers and resets all step counters to `0`.
    pub fn reset_optimizer_state(&mut self, env: &CudaEnv, kernels: &KernelBank) -> Result<()> {
        kernels.zero_optimizer_state(env, &mut self.m, &mut self.v, self.total_params)?;
        self.step = 0;
        self.step_trunk = 0;
        self.step_actor = 0;
        self.step_critic = 0;
        self.step_aux = 0;
        Ok(())
    }

    /// Type-state entry point required by `thrive-dusk::DuskSession::enter(...)`.
    pub fn reset_and_borrow<'a>(
        &'a mut self,
        env: &CudaEnv,
        kernels: &KernelBank,
    ) -> Result<ResetOptimizerToken<'a>> {
        self.reset_optimizer_state(env, kernels)?;
        Ok(ResetOptimizerToken { optim: self })
    }

    /// Single-pass fused `AdamW` step updating FP32 master weights + BF16 shadow weights + NaN/Inf check.
    /// Returns `(grad_norm, had_nonfinite)`.
    pub fn step_with_clip(
        &mut self,
        env: &CudaEnv,
        kernels: &KernelBank,
        ops: &BrainOps,
        params: &mut BrainParams,
        lr_override: Option<f32>,
    ) -> Result<(f32, bool)> {
        let base_lr = lr_override.unwrap_or(self.lr);
        if (self.trunk_lr_scale - 1.0).abs() > 1e-6 || (self.critic_lr_scale - 1.0).abs() > 1e-6 {
            return self.step_with_split_lr(
                env,
                kernels,
                ops,
                params,
                base_lr * self.trunk_lr_scale,
                base_lr,
                base_lr * self.critic_lr_scale,
            );
        }
        let steps_aligned = self.step_trunk == self.step_actor
            && self.step_actor == self.step_critic
            && self.step_critic == self.step_aux;
        if !steps_aligned {
            return self.step_with_4group_lr(
                env,
                kernels,
                ops,
                params,
                base_lr,
                base_lr,
                base_lr,
                base_lr,
            );
        }
        let grad_norm = params.clip_grad_norm(env, ops, self.max_grad_norm)?;
        if !grad_norm.is_finite() {
            return Ok((grad_norm, true));
        }
        self.step_trunk += 1;
        self.step_actor += 1;
        self.step_critic += 1;
        self.step_aux += 1;
        self.step = self.step_trunk;
        env.stream.memcpy_htod(&[0u32], &mut self.nonfinite_flag)?;
        let cfg = AdamWConfig {
            lr: base_lr,
            beta1: self.beta1,
            beta2: self.beta2,
            eps: self.eps,
            weight_decay: self.weight_decay,
            step: self.step,
            grad_scale: 1.0,
        };
        kernels.adamw_fused_bf16_shadow(
            env,
            &mut params.w_f32,
            Some(&mut params.w_bf16),
            &params.grad_f32,
            &mut self.m,
            &mut self.v,
            Some(&mut self.nonfinite_flag),
            self.total_params,
            cfg,
        )?;
        let flag = env.stream.clone_dtoh(&self.nonfinite_flag)?;
        Ok((grad_norm, flag[0] != 0))
    }

    /// Differential-LR fused `AdamW` step across the 4 contiguous parameter groups, each with its
    /// own bias-correction step counter (incremented ONLY when `lr_g > 0.0 && e > s`):
    /// - Group 0 (trunk): `[0 .. actor_h.w1.offset]` at `lr_trunk` (`step_trunk`)
    /// - Group 1 (actors): `[actor_h.w1.offset .. critic_proxy.w1.offset]` at `lr_actor` (`step_actor`)
    /// - Group 2 (critics only: `critic_proxy` + `critic_canon`): `[critic_proxy.w1.offset .. world_model.w1.offset]` at `lr_critic` (`step_critic`)
    /// - Group 3 (aux heads: `world_model` + `veto_ponder` + `exit_probe`): `[world_model.w1.offset .. total_params]` at `lr_aux` (`step_aux`)
    ///
    /// Skipped groups (`lr_g <= 0.0`) receive zero weight decay, zero `m`/`v` decay, and keep their
    /// bias-correction step counter intact.
    #[allow(clippy::too_many_arguments)]
    pub fn step_with_4group_lr(
        &mut self,
        env: &CudaEnv,
        kernels: &KernelBank,
        ops: &BrainOps,
        params: &mut BrainParams,
        lr_trunk: f32,
        lr_actor: f32,
        lr_critic: f32,
        lr_aux: f32,
    ) -> Result<(f32, bool)> {
        let grad_norm = params.clip_grad_norm(env, ops, self.max_grad_norm)?;
        if !grad_norm.is_finite() {
            return Ok((grad_norm, true));
        }
        env.stream.memcpy_htod(&[0u32], &mut self.nonfinite_flag)?;

        let trunk_end = params.layout.actor_h.w1.offset;
        let actor_end = params.layout.critic_proxy.w1.offset;
        let critic_end = params.layout.world_model.w1.offset;
        let total = self.total_params;
        debug_assert_eq!(
            params.layout.critic_canon.b2.offset + params.layout.critic_canon.b2.len,
            critic_end
        );

        let groups = [
            (0usize, trunk_end, lr_trunk, &mut self.step_trunk),
            (trunk_end, actor_end, lr_actor, &mut self.step_actor),
            (actor_end, critic_end, lr_critic, &mut self.step_critic),
            (critic_end, total, lr_aux, &mut self.step_aux),
        ];

        for (s, e, lr_g, step_ref) in groups {
            if lr_g <= 0.0 || e <= s {
                continue;
            }
            *step_ref += 1;
            let step_g = *step_ref;
            let n = e - s;
            let cfg = AdamWConfig {
                lr: lr_g,
                beta1: self.beta1,
                beta2: self.beta2,
                eps: self.eps,
                weight_decay: self.weight_decay,
                step: step_g,
                grad_scale: 1.0,
            };
            let mut p32 = params.w_f32.slice_mut(s..e);
            let mut p16 = params.w_bf16.slice_mut(s..e);
            let g = params.grad_f32.slice(s..e);
            let mut m = self.m.slice_mut(s..e);
            let mut v = self.v.slice_mut(s..e);
            kernels.adamw_fused_bf16_shadow_view(
                env,
                &mut p32,
                Some(&mut p16),
                &g,
                &mut m,
                &mut v,
                Some(&mut self.nonfinite_flag),
                n,
                cfg,
            )?;
        }
        self.step = self
            .step_trunk
            .max(self.step_actor)
            .max(self.step_critic)
            .max(self.step_aux);
        let flag = env.stream.clone_dtoh(&self.nonfinite_flag)?;
        Ok((grad_norm, flag[0] != 0))
    }

    /// Differential-LR fused `AdamW` step across the 3 logical groups (delegating to
    /// [`Self::step_with_4group_lr`] with `lr_aux = lr_critic` for backward compatibility):
    /// - Trunk `[0 .. actor_h.w1.offset]` at `lr_trunk` (skipped cleanly when `lr_trunk <= 0.0` -> zero weight decay!)
    /// - Actors `[actor_h.w1.offset .. critic_proxy.w1.offset]` at `lr_actor`
    /// - Critics & aux heads `[critic_proxy.w1.offset .. total_params]` at `lr_critic`
    #[allow(clippy::too_many_arguments)]
    pub fn step_with_split_lr(
        &mut self,
        env: &CudaEnv,
        kernels: &KernelBank,
        ops: &BrainOps,
        params: &mut BrainParams,
        lr_trunk: f32,
        lr_actor: f32,
        lr_critic: f32,
    ) -> Result<(f32, bool)> {
        self.step_with_4group_lr(
            env,
            kernels,
            ops,
            params,
            lr_trunk,
            lr_actor,
            lr_critic,
            lr_critic,
        )
    }
}
