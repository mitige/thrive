//! `GpuBrain` forward passes: linear/LoRA/block/MLP-head helpers, full training forward with
//! activation trace (`forward`), world-model & head-only forwards, and zero-allocation BF16
//! inference (`forward_infer*`, [`InferScratch`]).

use anyhow::{Result, ensure};
use cudarc::driver::CudaSlice;
use thrive_cuda::CudaEnv;
use thrive_kernels::{GLM_WRITE_GATE_BIAS, KernelBank};

use super::compact_idx::{CompactIndex, W_EFF_LAYER_LEN, opt_slice_bytes, slice_bytes, w_eff_ranges};
use super::{
    BlockCache, BrainForwardTrace, BrainInputBatch, FfnF16Mode, GpuBrain,
    HeadsOnlyTrace, LoopControl, LoopPassCache, MergedLoopWeights, MlpCache, PrecisionMode,
    WorldModelTrace, sigmoid_f32, softplus_f32,
};
use crate::params::{
    ACTOR_BIN, ACTOR_CONT, ACTOR_OUT, CFC_TAU_MIN, CRITIC_BINS, CRITIC_SIGMA, CRITIC_V_MAX,
    CRITIC_V_MIN, D_FF, D_H, D_KV, D_MODEL, ENC_IN_DIM, H_EGO_DIM, H_KV, H_Q, K_MAX, LORA_RANK,
    MlpHeadLayout, N_TOKENS, ParamSlice, PassLayerLoraLayout, RMS_EPS, TransformerBlockLayout,
    WORLD_AUX_DIM, WORLD_IN_DIM, WeightSnapshot,
};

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

impl GpuBrain {
    // =========================================================================
    // Linear helpers (`Y[M, N] = X[M, K] @ W[N, K]^T`) supporting BF16 & FP32
    // =========================================================================

    pub(super) fn linear_fwd(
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

    /// Zero-allocation BF16 inference using pre-merged `LoRA` weights (`MergedLoopWeights`),
    /// skipping all `16 * K` per-pass `LoRA` GEMMs for maximum rollout/eval throughput!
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

    /// Zero-allocation BF16 inference using a GPU [`WeightSnapshot`] and its pre-merged `LoRA` bank.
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
        self.forward_infer_with_weights_fast(
            env, kernels, w_f32, w_bf16, merged_lora, input, k_passes, all_heads, sc,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn block_infer_compact(
        &self,
        env: &CudaEnv,
        kernels: &KernelBank,
        w_f32: &CudaSlice<f32>,
        w_bf16: &CudaSlice<half::bf16>,
        blk: &TransformerBlockLayout,
        lora: Option<&PassLayerLoraLayout>,
        merged: Option<(&MergedLoopWeights, usize, usize)>,
        next_wn: Option<ParamSlice>,
        b: usize,
        n_valid: usize,
        rows_pad: usize,
        resid_scale: f32,
        a_to_b: bool,
        bf16_branch: bool,
        ffn_blk_idx: usize,
        sc: &mut InferScratch,
    ) -> Result<()> {
        let (rq, rk, rv, ro) = w_eff_ranges();
        let use_tmp_weff = merged.is_none() && lora.is_some();
        if let Some(l) = lora {
            if merged.is_none() {
                let wq = w_f32.slice(blk.w_q.range());
                let qa = w_f32.slice(l.q_a.range());
                let qb = w_f32.slice(l.q_b.range());
                let wk = w_f32.slice(blk.w_k.range());
                let ka = w_f32.slice(l.k_a.range());
                let kb = w_f32.slice(l.k_b.range());
                let wv = w_f32.slice(blk.w_v.range());
                let va = w_f32.slice(l.v_a.range());
                let vb = w_f32.slice(l.v_b.range());
                let wo = w_f32.slice(blk.w_o.range());
                let oa = w_f32.slice(l.o_a.range());
                let ob = w_f32.slice(l.o_b.range());
                self.ops.lora_merge_layer_to_bf16(
                    env, &wq, &qa, &qb, &wk, &ka, &kb, &wv, &va, &vb, &wo, &oa, &ob,
                    &mut sc.w_eff_tmp, LORA_RANK,
                )?;
            }
        }

        if let Some((ml, k_idx, layer_idx)) = merged {
            let (mq, mk, mv, _) = MergedLoopWeights::ranges(k_idx, layer_idx);
            let wq = ml.buf_bf16.slice(mq);
            let wk = ml.buf_bf16.slice(mk);
            let wv = ml.buf_bf16.slice(mv);
            env.gemm_bf16(false, true, rows_pad, D_MODEL, D_MODEL, 1.0, &sc.buf_d_bf16, &wq, 0.0, &mut sc.q_bf16)?;
            env.gemm_bf16(false, true, rows_pad, D_KV, D_MODEL, 1.0, &sc.buf_d_bf16, &wk, 0.0, &mut sc.k_bf16)?;
            env.gemm_bf16(false, true, rows_pad, D_KV, D_MODEL, 1.0, &sc.buf_d_bf16, &wv, 0.0, &mut sc.v_bf16)?;
        } else if use_tmp_weff {
            let wq = sc.w_eff_tmp.slice(rq);
            let wk = sc.w_eff_tmp.slice(rk);
            let wv = sc.w_eff_tmp.slice(rv);
            env.gemm_bf16(false, true, rows_pad, D_MODEL, D_MODEL, 1.0, &sc.buf_d_bf16, &wq, 0.0, &mut sc.q_bf16)?;
            env.gemm_bf16(false, true, rows_pad, D_KV, D_MODEL, 1.0, &sc.buf_d_bf16, &wk, 0.0, &mut sc.k_bf16)?;
            env.gemm_bf16(false, true, rows_pad, D_KV, D_MODEL, 1.0, &sc.buf_d_bf16, &wv, 0.0, &mut sc.v_bf16)?;
        } else {
            let wq = w_bf16.slice(blk.w_q.range());
            let wk = w_bf16.slice(blk.w_k.range());
            let wv = w_bf16.slice(blk.w_v.range());
            env.gemm_bf16(false, true, rows_pad, D_MODEL, D_MODEL, 1.0, &sc.buf_d_bf16, &wq, 0.0, &mut sc.q_bf16)?;
            env.gemm_bf16(false, true, rows_pad, D_KV, D_MODEL, 1.0, &sc.buf_d_bf16, &wk, 0.0, &mut sc.k_bf16)?;
            env.gemm_bf16(false, true, rows_pad, D_KV, D_MODEL, 1.0, &sc.buf_d_bf16, &wv, 0.0, &mut sc.v_bf16)?;
        }

        let scale = 1.0 / (D_H as f32).sqrt();
        kernels.entity_fa2_fwd_bf16_ragged(
            env,
            &sc.q_bf16,
            &sc.k_bf16,
            &sc.v_bf16,
            &sc.compact.sample_offsets,
            &mut sc.o_bf16,
            &mut sc.lse,
            b,
            H_Q,
            H_KV,
            n_valid,
            rows_pad,
            scale,
        )?;

        let wn2 = w_f32.slice(blk.norm_attn_out.range());
        let wn3 = w_f32.slice(blk.norm_ffn_in.range());
        let x_src = if a_to_b { &sc.h_a } else { &sc.h_b };
        if sc.ffn_f16_enabled {
            let fi = sc.ffn_f16.as_mut().expect("call InferScratch::enable_ffn_f16 first");
            if bf16_branch {
                if let Some((ml, k_idx, layer_idx)) = merged {
                    let (_, _, _, mo) = MergedLoopWeights::ranges(k_idx, layer_idx);
                    let wo = ml.buf_bf16.slice(mo);
                    env.gemm_bf16(false, true, rows_pad, D_MODEL, D_MODEL, 1.0, &sc.o_bf16, &wo, 0.0, &mut sc.q_bf16)?;
                } else if use_tmp_weff {
                    let wo = sc.w_eff_tmp.slice(ro);
                    env.gemm_bf16(false, true, rows_pad, D_MODEL, D_MODEL, 1.0, &sc.o_bf16, &wo, 0.0, &mut sc.q_bf16)?;
                } else {
                    let wo = w_bf16.slice(blk.w_o.range());
                    env.gemm_bf16(false, true, rows_pad, D_MODEL, D_MODEL, 1.0, &sc.o_bf16, &wo, 0.0, &mut sc.q_bf16)?;
                }
                self.ops.fused_post_to_next_in_compact_bf16_to_f16(
                    env, x_src, &sc.q_bf16, &wn2, &wn3, &mut sc.h_mid, &mut fi.buf_d_f16,
                    None, None, n_valid, rows_pad, resid_scale, RMS_EPS,
                )?;
            } else {
                let q_f32 = sc.q_f32.as_mut().expect("missing InferScratch::q_f32");
                if let Some((ml, k_idx, layer_idx)) = merged {
                    let (_, _, _, mo) = MergedLoopWeights::ranges(k_idx, layer_idx);
                    let wo = ml.buf_bf16.slice(mo);
                    env.gemm_bf16_to_f32(false, true, rows_pad, D_MODEL, D_MODEL, 1.0, &sc.o_bf16, &wo, 0.0, q_f32)?;
                } else if use_tmp_weff {
                    let wo = sc.w_eff_tmp.slice(ro);
                    env.gemm_bf16_to_f32(false, true, rows_pad, D_MODEL, D_MODEL, 1.0, &sc.o_bf16, &wo, 0.0, q_f32)?;
                } else {
                    let wo = w_bf16.slice(blk.w_o.range());
                    env.gemm_bf16_to_f32(false, true, rows_pad, D_MODEL, D_MODEL, 1.0, &sc.o_bf16, &wo, 0.0, q_f32)?;
                }
                self.ops.fused_post_to_next_in_compact_f32_to_f16(
                    env, x_src, q_f32, &wn2, &wn3, &mut sc.h_mid, &mut fi.buf_d_f16,
                    None, None, n_valid, rows_pad, resid_scale, RMS_EPS,
                )?;
            }
            let gu_len = 2 * D_FF * D_MODEL;
            let wf = if ffn_blk_idx < 4 {
                &fi.w_f16[ffn_blk_idx]
            } else {
                fi.w_f16_coda.as_ref().expect("missing InferFfnF16::w_f16_coda")
            };
            let wgu = wf.slice(0..gu_len);
            let wd = wf.slice(gu_len..(gu_len + D_MODEL * D_FF));
            env.gemm_f16_acc16(
                false, true, rows_pad, 2 * D_FF, D_MODEL, 1.0, &fi.buf_d_f16, &wgu, 0.0, &mut fi.ff_uv_f16,
            )?;
            self.ops.swiglu_fwd_paired_f16(env, &fi.ff_uv_f16, &mut fi.ff_swi_f16, rows_pad, D_FF)?;
            env.gemm_f16_acc16(
                false, true, rows_pad, D_MODEL, D_FF, 1.0, &fi.ff_swi_f16, &wd, 0.0, &mut fi.buf_d_f16,
            )?;
            let wn4 = w_f32.slice(blk.norm_ffn_out.range());
            let h_dst = if a_to_b { &mut sc.h_b } else { &mut sc.h_a };
            if let Some(wn_next_sl) = next_wn {
                let wn_next = w_f32.slice(wn_next_sl.range());
                self.ops.fused_post_to_next_in_compact_f16_raw(
                    env, &sc.h_mid, &fi.buf_d_f16, &wn4, &wn_next, h_dst, &mut sc.buf_d_bf16,
                    None, None, n_valid, rows_pad, resid_scale, RMS_EPS,
                )?;
            } else {
                self.ops.fused_rmsnorm_resid_compact_f16_raw(
                    env, &sc.h_mid, &fi.buf_d_f16, &wn4, h_dst, None, n_valid, resid_scale, RMS_EPS,
                )?;
            }
            return Ok(());
        }
        if bf16_branch {
            // Reuse sc.q_bf16 for transient BF16 O-proj output (free after FA-2).
            if let Some((ml, k_idx, layer_idx)) = merged {
                let (_, _, _, mo) = MergedLoopWeights::ranges(k_idx, layer_idx);
                let wo = ml.buf_bf16.slice(mo);
                env.gemm_bf16(false, true, rows_pad, D_MODEL, D_MODEL, 1.0, &sc.o_bf16, &wo, 0.0, &mut sc.q_bf16)?;
            } else if use_tmp_weff {
                let wo = sc.w_eff_tmp.slice(ro);
                env.gemm_bf16(false, true, rows_pad, D_MODEL, D_MODEL, 1.0, &sc.o_bf16, &wo, 0.0, &mut sc.q_bf16)?;
            } else {
                let wo = w_bf16.slice(blk.w_o.range());
                env.gemm_bf16(false, true, rows_pad, D_MODEL, D_MODEL, 1.0, &sc.o_bf16, &wo, 0.0, &mut sc.q_bf16)?;
            }
            self.ops.fused_post_to_next_in_compact_bf16_raw(
                env, x_src, &sc.q_bf16, &wn2, &wn3, &mut sc.h_mid, &mut sc.buf_d_bf16,
                None, None, n_valid, rows_pad, resid_scale, RMS_EPS,
            )?;
        } else {
            let q_f32 = sc.q_f32.as_mut().expect("missing InferScratch::q_f32");
            if let Some((ml, k_idx, layer_idx)) = merged {
                let (_, _, _, mo) = MergedLoopWeights::ranges(k_idx, layer_idx);
                let wo = ml.buf_bf16.slice(mo);
                env.gemm_bf16_to_f32(false, true, rows_pad, D_MODEL, D_MODEL, 1.0, &sc.o_bf16, &wo, 0.0, q_f32)?;
            } else if use_tmp_weff {
                let wo = sc.w_eff_tmp.slice(ro);
                env.gemm_bf16_to_f32(false, true, rows_pad, D_MODEL, D_MODEL, 1.0, &sc.o_bf16, &wo, 0.0, q_f32)?;
            } else {
                let wo = w_bf16.slice(blk.w_o.range());
                env.gemm_bf16_to_f32(false, true, rows_pad, D_MODEL, D_MODEL, 1.0, &sc.o_bf16, &wo, 0.0, q_f32)?;
            }
            self.ops.fused_post_to_next_in_compact_f32(
                env, x_src, q_f32, &wn2, &wn3, &mut sc.h_mid, &mut sc.buf_d_bf16,
                None, None, n_valid, rows_pad, resid_scale, RMS_EPS,
            )?;
        }

        // Fused gate+up SwiGLU FFN.
        {
            let wgu = w_bf16.slice(blk.w_gate_up_range());
            env.gemm_bf16(false, true, rows_pad, 2 * D_FF, D_MODEL, 1.0, &sc.buf_d_bf16, &wgu, 0.0, &mut sc.ff_uv_bf16)?;
            kernels.swiglu_fwd_paired_bf16(env, &sc.ff_uv_bf16, &mut sc.ff_swi_bf16, rows_pad, D_FF)?;
        }
        let wd = w_bf16.slice(blk.w_down.range());
        let wn4 = w_f32.slice(blk.norm_ffn_out.range());
        let h_dst = if a_to_b { &mut sc.h_b } else { &mut sc.h_a };
        if bf16_branch {
            env.gemm_bf16(false, true, rows_pad, D_MODEL, D_FF, 1.0, &sc.ff_swi_bf16, &wd, 0.0, &mut sc.q_bf16)?;
            if let Some(wn_next_sl) = next_wn {
                let wn_next = w_f32.slice(wn_next_sl.range());
                self.ops.fused_post_to_next_in_compact_bf16_raw(
                    env, &sc.h_mid, &sc.q_bf16, &wn4, &wn_next, h_dst, &mut sc.buf_d_bf16,
                    None, None, n_valid, rows_pad, resid_scale, RMS_EPS,
                )?;
            } else {
                self.ops.fused_rmsnorm_resid_compact_bf16_raw(
                    env, &sc.h_mid, &sc.q_bf16, &wn4, h_dst, None, n_valid, resid_scale, RMS_EPS,
                )?;
            }
        } else {
            let q_f32 = sc.q_f32.as_mut().expect("missing InferScratch::q_f32");
            env.gemm_bf16_to_f32(false, true, rows_pad, D_MODEL, D_FF, 1.0, &sc.ff_swi_bf16, &wd, 0.0, q_f32)?;
            if let Some(wn_next_sl) = next_wn {
                let wn_next = w_f32.slice(wn_next_sl.range());
                self.ops.fused_post_to_next_in_compact_f32(
                    env, &sc.h_mid, q_f32, &wn4, &wn_next, h_dst, &mut sc.buf_d_bf16,
                    None, None, n_valid, rows_pad, resid_scale, RMS_EPS,
                )?;
            } else {
                self.ops.fused_rmsnorm_resid_compact_f32(
                    env, &sc.h_mid, q_f32, &wn4, h_dst, None, n_valid, resid_scale, RMS_EPS,
                )?;
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_infer_with_weights_fast(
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
        sc.ensure_ready(env)?;
        let layout = &self.params.layout;
        let bf16_br = sc.bf16_branch;
        if sc.ffn_f16_enabled {
            let fi = sc.ffn_f16.as_mut().expect("missing InferFfnF16");
            let blks = [
                &layout.prelude[0],
                &layout.prelude[1],
                &layout.loop_blocks[0],
                &layout.loop_blocks[1],
            ];
            let w_len = 3 * D_FF * D_MODEL;
            for (i, blk) in blks.iter().enumerate() {
                let src = w_f32.slice(blk.w_ffn_all_range());
                self.ops.f32_to_f16_sat_vec(env, &src, &mut fi.w_f16[i], w_len)?;
            }
            if !sc.coda_cross {
                let src = w_f32.slice(layout.coda.w_ffn_all_range());
                let dst = fi.w_f16_coda.as_mut().expect("missing InferFfnF16::w_f16_coda");
                self.ops.f32_to_f16_sat_vec(env, &src, dst, w_len)?;
            }
        }

        let (n_valid, rows_pad) = sc.compact.build(
            env, &self.ops, &input.valid_mask, &input.entity_types, &mut sc.ego_mask, b,
        )?;

        if n_valid == 0 {
            self.ops.pool_concat_cfc_in_ragged_f32(
                env, &sc.h_pre, &sc.compact.sample_offsets, &sc.compact.ego_compact_idx,
                &input.z_prev, &mut sc.uz, b,
            )?;
            let cw = w_f32.slice(layout.cfc_w.range());
            let cb = w_f32.slice(layout.cfc_b.range());
            env.gemm_f32_strict(false, true, b, 4 * D_MODEL, 2 * D_MODEL, 1.0, &sc.uz, &cw, 0.0, &mut sc.cfc_packed)?;
            self.ops.add_bias_f32(env, &mut sc.cfc_packed, &cb, b, 4 * D_MODEL)?;
            self.ops.split_cfc_4_f32(env, &sc.cfc_packed, &mut sc.raw_tau, &mut sc.f_gate, &mut sc.g1, &mut sc.g2, b, D_MODEL)?;
            kernels.cfc_step_fwd(env, &sc.raw_tau, &sc.f_gate, &sc.g1, &sc.g2, &input.dt_e, &mut sc.z_t, b, D_MODEL, CFC_TAU_MIN)?;
            self.ops.extract_ego_concat_compact_f32(env, None, &sc.compact.ego_compact_idx, &sc.z_t, &mut sc.h_ego, b)?;
        } else {
            // 1. Fused entity encode + type RMSNorm + prelude[0] pre-attn norm -> sc.h_b + sc.buf_d_bf16.
            {
                let w = w_f32.slice(layout.enc_w.range());
                let bias = w_f32.slice(layout.enc_b.range());
                let te = w_f32.slice(layout.type_embed.range());
                let wnt = w_f32.slice(layout.enc_norm.range());
                let wnp = w_f32.slice(layout.prelude[0].norm_attn_in.range());
                self.ops.fused_entity_encode_compact_fwd(
                    env, &input.x_in, &sc.compact.compact_to_orig, &sc.compact.compact_types,
                    &w, &bias, &te, &wnt, &wnp, None, None, &mut sc.h_b, &mut sc.buf_d_bf16, None,
                    n_valid, rows_pad, ENC_IN_DIM, RMS_EPS,
                )?;
            }

            // 2. Prelude (sc.h_b -> sc.h_a -> sc.h_b; swap into sc.h_pre with zero memcpy!).
            self.block_infer_compact(
                env, kernels, w_f32, w_bf16, &layout.prelude[0], None, None,
                Some(layout.prelude[1].norm_attn_in), b, n_valid, rows_pad, 1.0, false, bf16_br, 0, sc,
            )?;
            self.block_infer_compact(
                env, kernels, w_f32, w_bf16, &layout.prelude[1], None, None,
                None, b, n_valid, rows_pad, 1.0, true, bf16_br, 1, sc,
            )?;
            std::mem::swap(&mut sc.h_b, &mut sc.h_pre);

            // 3. CfC Temporal Cell (strict FP32 to match TrainScratch bit-for-bit -> zero PPO ratio drift!).
            self.ops.pool_concat_cfc_in_ragged_f32(
                env, &sc.h_pre, &sc.compact.sample_offsets, &sc.compact.ego_compact_idx,
                &input.z_prev, &mut sc.uz, b,
            )?;
            {
                let cw = w_f32.slice(layout.cfc_w.range());
                let cb = w_f32.slice(layout.cfc_b.range());
                env.gemm_f32_strict(false, true, b, 4 * D_MODEL, 2 * D_MODEL, 1.0, &sc.uz, &cw, 0.0, &mut sc.cfc_packed)?;
                self.ops.add_bias_f32(env, &mut sc.cfc_packed, &cb, b, 4 * D_MODEL)?;
            }
            self.ops.split_cfc_4_f32(env, &sc.cfc_packed, &mut sc.raw_tau, &mut sc.f_gate, &mut sc.g1, &mut sc.g2, b, D_MODEL)?;
            kernels.cfc_step_fwd(env, &sc.raw_tau, &sc.f_gate, &sc.g1, &sc.g2, &input.dt_e, &mut sc.z_t, b, D_MODEL, CFC_TAU_MIN)?;
            {
                let zw = w_f32.slice(layout.z_inject_w.range());
                let zb = w_f32.slice(layout.z_inject_b.range());
                env.gemm_f32_strict(false, true, b, D_MODEL, D_MODEL, 1.0, &sc.z_t, &zw, 0.0, &mut sc.z_proj)?;
                self.ops.add_bias_f32(env, &mut sc.z_proj, &zb, b, D_MODEL)?;
            }
            self.ops.broadcast_add_compact_f32(
                env, &sc.h_pre, &sc.z_proj, &sc.compact.compact_to_sample, &mut sc.h_curr, n_valid,
            )?;

            // 4. Looped Core (zero m_prev, zero memcpy_dtod via swap!).
            let k_run = k_passes.clamp(1, K_MAX);
            let loop_scale = 1.0 / (k_run as f32).sqrt();
            for k in 0..k_run {
                {
                    let rg1 = w_f32.slice(layout.inkling_g1[k].range());
                    let rg2 = w_f32.slice(layout.inkling_g2[k].range());
                    let wn0 = w_f32.slice(layout.loop_blocks[0].norm_attn_in.range());
                    self.ops.fused_inkling_to_norm_bf16_compact(
                        env, &sc.h_curr, &sc.h_pre, &rg1, &rg2, &wn0,
                        &mut sc.h_a, &mut sc.buf_d_bf16, None, n_valid, rows_pad, k > 0, RMS_EPS,
                    )?;
                }
                let m0 = merged_lora.map(|m| (m, k, 0usize));
                let m1 = merged_lora.map(|m| (m, k, 1usize));
                let l0 = if m0.is_some() { None } else { Some(&layout.lora[k][0]) };
                let l1 = if m1.is_some() { None } else { Some(&layout.lora[k][1]) };
                self.block_infer_compact(
                    env, kernels, w_f32, w_bf16, &layout.loop_blocks[0], l0, m0,
                    Some(layout.loop_blocks[1].norm_attn_in), b, n_valid, rows_pad, loop_scale, true, bf16_br, 2, sc,
                )?;
                self.block_infer_compact(
                    env, kernels, w_f32, w_bf16, &layout.loop_blocks[1], l1, m1,
                    Some(layout.glm_norm), b, n_valid, rows_pad, loop_scale, false, bf16_br, 3, sc,
                )?;
                let gw = w_bf16.slice(layout.glm_w.range());
                let gb = w_f32.slice(layout.glm_b.range());
                let last = k + 1 == k_run;
                if bf16_br {
                    env.gemm_bf16(false, true, rows_pad, D_MODEL, D_MODEL, 1.0, &sc.buf_d_bf16, &gw, 0.0, &mut sc.q_bf16)?;
                    if last {
                        let wnc = w_f32.slice(layout.coda.norm_attn_in.range());
                        self.ops.fused_glm_write_bias_compact_bf16_fwd(
                            env, &sc.h_curr, &sc.h_a, &sc.q_bf16, &gb, Some(&wnc),
                            &mut sc.h_b, Some(&mut sc.buf_d_bf16), None,
                            n_valid, rows_pad, GLM_WRITE_GATE_BIAS, RMS_EPS,
                        )?;
                    } else {
                        self.ops.fused_glm_write_bias_compact_bf16_fwd::<_, _, _, _, cudarc::driver::CudaView<'_, f32>, _>(
                            env, &sc.h_curr, &sc.h_a, &sc.q_bf16, &gb, None,
                            &mut sc.h_b, None, None,
                            n_valid, rows_pad, GLM_WRITE_GATE_BIAS, RMS_EPS,
                        )?;
                        std::mem::swap(&mut sc.h_b, &mut sc.h_curr);
                    }
                } else {
                    let q_f32 = sc.q_f32.as_mut().expect("missing InferScratch::q_f32");
                    env.gemm_bf16_to_f32(false, true, rows_pad, D_MODEL, D_MODEL, 1.0, &sc.buf_d_bf16, &gw, 0.0, q_f32)?;
                    if last {
                        let wnc = w_f32.slice(layout.coda.norm_attn_in.range());
                        self.ops.fused_glm_write_bias_compact_fwd(
                            env, &sc.h_curr, &sc.h_a, q_f32, &gb, Some(&wnc),
                            &mut sc.h_b, Some(&mut sc.buf_d_bf16), None,
                            n_valid, rows_pad, GLM_WRITE_GATE_BIAS, RMS_EPS,
                        )?;
                    } else {
                        self.ops.fused_glm_write_bias_compact_fwd::<_, _, _, _, cudarc::driver::CudaView<'_, f32>, _>(
                            env, &sc.h_curr, &sc.h_a, q_f32, &gb, None,
                            &mut sc.h_b, None, None,
                            n_valid, rows_pad, GLM_WRITE_GATE_BIAS, RMS_EPS,
                        )?;
                        std::mem::swap(&mut sc.h_b, &mut sc.h_curr);
                    }
                }
            }

            // 5. Coda + Final Norm + h_ego (sc.h_b holds coda input, sc.buf_d_bf16 holds coda xn1_bf!).
            if sc.coda_cross {
                let blk = &layout.coda;
                self.ops.gather_ego_compact_f32_bf16(
                    env, &sc.h_b, &sc.buf_d_bf16, &sc.compact.ego_compact_idx,
                    &mut sc.x_ego, &mut sc.xn1_ego_bf16, b,
                )?;
                {
                    let wq = w_bf16.slice(blk.w_q.range());
                    env.gemm_bf16(false, true, b, D_MODEL, D_MODEL, 1.0, &sc.xn1_ego_bf16, &wq, 0.0, &mut sc.q_bf16)?;
                }
                let scale = 1.0 / (D_H as f32).sqrt();
                let wk = w_bf16.slice(blk.w_k.range());
                let wv = w_bf16.slice(blk.w_v.range());
                if sc.coda_absorbed {
                    for g in 0..2usize {
                        let q_sl = sc.q_bf16.slice((g * D_H)..);
                        let mut qa_sl = sc.q_abs_bf16.slice_mut((g * D_MODEL)..);
                        env.gemm_strided_batched_bf16_ld(
                            H_KV, false, false, b, D_MODEL, D_H, 1.0,
                            &q_sl, D_MODEL, 2 * D_H,
                            &wk, D_MODEL, D_H * D_MODEL,
                            0.0,
                            &mut qa_sl, H_Q * D_MODEL, 2 * D_MODEL,
                        )?;
                    }
                    kernels.entity_xattn_ego_absorbed_fwd_bf16_ragged(
                        env, &sc.q_abs_bf16, &sc.buf_d_bf16, &sc.compact.sample_offsets,
                        &sc.ego_mask, &mut sc.mixed_bf16, &mut sc.lse, b, scale,
                    )?;
                    for g in 0..2usize {
                        let mx_sl = sc.mixed_bf16.slice((g * D_MODEL)..);
                        let mut o_sl = sc.o_bf16.slice_mut((g * D_H)..);
                        env.gemm_strided_batched_bf16_ld(
                            H_KV, false, true, b, D_H, D_MODEL, 1.0,
                            &mx_sl, H_Q * D_MODEL, 2 * D_MODEL,
                            &wv, D_MODEL, D_H * D_MODEL,
                            0.0,
                            &mut o_sl, D_MODEL, 2 * D_H,
                        )?;
                    }
                } else {
                    env.gemm_bf16(false, true, rows_pad, D_KV, D_MODEL, 1.0, &sc.buf_d_bf16, &wk, 0.0, &mut sc.k_bf16)?;
                    env.gemm_bf16(false, true, rows_pad, D_KV, D_MODEL, 1.0, &sc.buf_d_bf16, &wv, 0.0, &mut sc.v_bf16)?;
                    kernels.entity_xattn_ego_fwd_bf16_ragged(
                        env, &sc.q_bf16, &sc.k_bf16, &sc.v_bf16, &sc.compact.sample_offsets,
                        &sc.ego_mask, &mut sc.o_bf16, &mut sc.lse, b, H_Q, H_KV, scale,
                    )?;
                }
                let wo = w_bf16.slice(blk.w_o.range());
                let wn2 = w_f32.slice(blk.norm_attn_out.range());
                let wn3 = w_f32.slice(blk.norm_ffn_in.range());
                if bf16_br {
                    env.gemm_bf16(false, true, b, D_MODEL, D_MODEL, 1.0, &sc.o_bf16, &wo, 0.0, &mut sc.q_bf16)?;
                    self.ops.fused_attn_post_to_ffn_in_train_bf16_raw(
                        env, &sc.x_ego, &sc.q_bf16, &wn2, &wn3, &sc.ego_mask,
                        &mut sc.h_mid, &mut sc.buf_d_bf16, None, None, b, 1.0, RMS_EPS,
                    )?;
                } else {
                    let q_f32 = sc.q_f32.as_mut().expect("missing InferScratch::q_f32");
                    env.gemm_bf16_to_f32(false, true, b, D_MODEL, D_MODEL, 1.0, &sc.o_bf16, &wo, 0.0, q_f32)?;
                    self.ops.fused_attn_post_to_ffn_in(
                        env, &sc.x_ego, q_f32, &wn2, &wn3, &sc.ego_mask,
                        &mut sc.h_mid, &mut sc.buf_d_bf16, b, 1.0, RMS_EPS,
                    )?;
                }
                {
                    let wgu = w_bf16.slice(blk.w_gate_up_range());
                    env.gemm_bf16(false, true, b, 2 * D_FF, D_MODEL, 1.0, &sc.buf_d_bf16, &wgu, 0.0, &mut sc.ff_uv_bf16)?;
                    kernels.swiglu_fwd_paired_bf16(env, &sc.ff_uv_bf16, &mut sc.ff_swi_bf16, b, D_FF)?;
                }
                let wd = w_bf16.slice(blk.w_down.range());
                let wn4 = w_f32.slice(blk.norm_ffn_out.range());
                if bf16_br {
                    env.gemm_bf16(false, true, b, D_MODEL, D_FF, 1.0, &sc.ff_swi_bf16, &wd, 0.0, &mut sc.q_bf16)?;
                    self.ops.fused_rmsnorm_resid_mask_train_bf16_raw(
                        env, &sc.h_mid, &sc.q_bf16, &wn4, &sc.ego_mask,
                        &mut sc.h_a, None, b, 1.0, RMS_EPS,
                    )?;
                } else {
                    let q_f32 = sc.q_f32.as_mut().expect("missing InferScratch::q_f32");
                    env.gemm_bf16_to_f32(false, true, b, D_MODEL, D_FF, 1.0, &sc.ff_swi_bf16, &wd, 0.0, q_f32)?;
                    self.ops.fused_rmsnorm_resid_mask_f32(
                        env, &sc.h_mid, q_f32, &wn4, &sc.ego_mask, &mut sc.h_a, b, 1.0, RMS_EPS,
                    )?;
                }
                {
                    let cn = w_f32.slice(layout.coda_final_norm.range());
                    kernels.rmsnorm_fwd(env, &sc.h_a, &cn, &mut sc.h_b, &mut sc.inv_rms, b, D_MODEL, RMS_EPS)?;
                }
                self.ops.apply_token_mask_f32(env, &mut sc.h_b, &sc.ego_mask, b, D_MODEL)?;
                self.ops.extract_ego_concat_f32(env, &sc.h_b, &sc.z_t, &mut sc.h_ego, b, 1, D_MODEL)?;
            } else {
                self.block_infer_compact(
                    env, kernels, w_f32, w_bf16, &layout.coda, None, None,
                    None, b, n_valid, rows_pad, 1.0, false, bf16_br, 4, sc,
                )?;
                {
                    let cn = w_f32.slice(layout.coda_final_norm.range());
                    kernels.rmsnorm_fwd(env, &sc.h_a, &cn, &mut sc.h_b, &mut sc.inv_rms, n_valid, D_MODEL, RMS_EPS)?;
                }
                self.ops.extract_ego_concat_compact_f32(
                    env, Some(&sc.h_b), &sc.compact.ego_compact_idx, &sc.z_t, &mut sc.h_ego, b,
                )?;
            }
        }

        // 6. Specialized Heads (Exact FP32).
        self.mlp_head_infer_f32_into(env, w_f32, &sc.h_ego, &layout.actor_g, b, &mut sc.mlp_hid_pre, &mut sc.mlp_hid, &mut sc.actor_g_out)?;
        if all_heads {
            self.mlp_head_infer_f32_into(env, w_f32, &sc.h_ego, &layout.actor_h, b, &mut sc.mlp_hid_pre, &mut sc.mlp_hid, &mut sc.actor_h_out)?;
            self.mlp_head_infer_f32_into(env, w_f32, &sc.h_ego, &layout.critic_proxy, b, &mut sc.mlp_hid_pre, &mut sc.mlp_hid, &mut sc.critic_proxy_logits)?;
            self.mlp_head_infer_f32_into(env, w_f32, &sc.h_ego, &layout.critic_canon, b, &mut sc.mlp_hid_pre, &mut sc.mlp_hid, &mut sc.critic_canon_logits)?;
            self.mlp_head_infer_f32_into(env, w_f32, &sc.h_ego, &layout.veto_ponder, b, &mut sc.vp_hid_pre, &mut sc.vp_hid, &mut sc.veto_ponder_out)?;
            self.ops.hl_gauss_critic_fwd_bwd(
                env, &sc.critic_proxy_logits, None, &mut sc.v_proxy, None, None, b,
                CRITIC_BINS, CRITIC_V_MIN, CRITIC_V_MAX, CRITIC_SIGMA, 1.0,
            )?;
            self.ops.hl_gauss_critic_fwd_bwd(
                env, &sc.critic_canon_logits, None, &mut sc.v_canon, None, None, b,
                CRITIC_BINS, CRITIC_V_MIN, CRITIC_V_MAX, CRITIC_SIGMA, 1.0,
            )?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn mlp_head_infer_f32_into(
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

/// SM 8.6 full-rate `FP16`-accum FFN workspace for [`InferScratch`].
pub struct InferFfnF16 {
    /// Packed `[w_gate; w_up; w_down]` for `[pre0, pre1, loop0, loop1]`.
    pub w_f16: [CudaSlice<half::f16>; 4],
    /// Optional packed coda FFN weights (allocated lazily only when `!coda_cross`).
    pub w_f16_coda: Option<CudaSlice<half::f16>>,
    pub buf_d_f16: CudaSlice<half::f16>,
    pub ff_uv_f16: CudaSlice<half::f16>,
    pub ff_swi_f16: CudaSlice<half::f16>,
}

impl InferFfnF16 {
    fn new(env: &CudaEnv, max_batch: usize, need_coda: bool) -> Result<Self> {
        let rows = max_batch * N_TOKENS;
        let w_len = 3 * D_FF * D_MODEL;
        Ok(Self {
            w_f16: [
                env.alloc_f16_uninit(w_len)?,
                env.alloc_f16_uninit(w_len)?,
                env.alloc_f16_uninit(w_len)?,
                env.alloc_f16_uninit(w_len)?,
            ],
            w_f16_coda: if need_coda { Some(env.alloc_f16_uninit(w_len)?) } else { None },
            buf_d_f16: env.alloc_f16_uninit(rows * D_MODEL)?,
            ff_uv_f16: env.alloc_f16_uninit(rows * 2 * D_FF)?,
            ff_swi_f16: env.alloc_f16_uninit(rows * D_FF)?,
        })
    }

    pub fn vram_bytes(&self) -> usize {
        self.w_f16.iter().map(slice_bytes).sum::<usize>()
            + opt_slice_bytes(&self.w_f16_coda)
            + slice_bytes(&self.buf_d_f16)
            + slice_bytes(&self.ff_uv_f16)
            + slice_bytes(&self.ff_swi_f16)
    }
}

/// Pre-allocated zero-churn GPU scratch workspace for [`GpuBrain::forward_infer`].
pub struct InferScratch {
    pub max_batch: usize,
    /// Run the coda as ego-query cross-attention (see `coda_cross_attention_default`).
    pub coda_cross: bool,
    /// Use weight-absorbed ego cross-attention in the coda (see `coda_absorbed_default`).
    pub coda_absorbed: bool,
    /// Keep transient branch outputs in BF16 (ALL accumulated residuals stay strict IEEE FP32).
    pub bf16_branch: bool,
    /// Run trunk SwiGLU FFN in SM 8.6 `FP16`-accum (`51.2 TFLOPS`, see `ffn_f16_default`).
    pub ffn_f16_enabled: bool,
    pub ffn_f16: Option<InferFfnF16>,
    pub compact: CompactIndex,
    pub w_eff_tmp: CudaSlice<half::bf16>,
    /// Ego-token residual input of the coda, `[B, D]`.
    pub x_ego: CudaSlice<f32>,
    pub xn1_ego_bf16: CudaSlice<half::bf16>,
    pub q_abs_bf16: CudaSlice<half::bf16>,
    pub mixed_bf16: CudaSlice<half::bf16>,
    /// Validity of each sample's ego token, `[B]`.
    pub ego_mask: CudaSlice<u32>,
    pub h_a: CudaSlice<f32>,
    pub h_b: CudaSlice<f32>,
    pub h_pre: CudaSlice<f32>,
    pub h_curr: CudaSlice<f32>,
    pub h_mid: CudaSlice<f32>,
    pub inv_rms: CudaSlice<f32>,
    pub buf_d_bf16: CudaSlice<half::bf16>,
    /// Lazily allocated only when `!bf16_branch`.
    pub q_f32: Option<CudaSlice<f32>>,
    pub q_bf16: CudaSlice<half::bf16>,
    pub k_bf16: CudaSlice<half::bf16>,
    pub v_bf16: CudaSlice<half::bf16>,
    pub o_bf16: CudaSlice<half::bf16>,
    pub lse: CudaSlice<f32>,
    /// Compact `[B, 2*D_FF]` for ego-coda FFN (grows to `[rows, 2*D_FF]` only if `!ffn_f16_enabled`).
    pub ff_uv_bf16: CudaSlice<half::bf16>,
    /// Compact `[B, D_FF]` for ego-coda FFN (grows to `[rows, D_FF]` only if `!ffn_f16_enabled`).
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
        let coda_cross = super::coda_cross_attention_default();
        let coda_absorbed = super::coda_absorbed_default();
        let ffn_f16_enabled = super::ffn_f16_default() != FfnF16Mode::Off;
        let bf16_branch = ffn_f16_enabled;
        let ff_bf_rows = if ffn_f16_enabled { max_batch } else { rows };
        let ffn_f16 = if ffn_f16_enabled {
            Some(InferFfnF16::new(env, max_batch, !coda_cross)?)
        } else {
            None
        };
        let q_f32 = if bf16_branch {
            None
        } else {
            Some(env.alloc_f32(rows * D_MODEL)?)
        };
        Ok(Self {
            max_batch,
            coda_cross,
            coda_absorbed,
            bf16_branch,
            ffn_f16_enabled,
            ffn_f16,
            compact: CompactIndex::new(env, max_batch, false)?,
            w_eff_tmp: env.alloc_bf16_uninit(W_EFF_LAYER_LEN)?,
            x_ego: env.alloc_f32(max_batch * D_MODEL)?,
            xn1_ego_bf16: env.alloc_bf16_uninit(max_batch * D_MODEL)?,
            q_abs_bf16: env.alloc_bf16_uninit(max_batch * H_Q * D_MODEL)?,
            mixed_bf16: env.alloc_bf16_uninit(max_batch * H_Q * D_MODEL)?,
            ego_mask: env.alloc_u32(max_batch)?,
            h_a: env.alloc_f32(rows * D_MODEL)?,
            h_b: env.alloc_f32(rows * D_MODEL)?,
            h_pre: env.alloc_f32(rows * D_MODEL)?,
            h_curr: env.alloc_f32(rows * D_MODEL)?,
            h_mid: env.alloc_f32(rows * D_MODEL)?,
            inv_rms: env.alloc_f32(rows)?,
            buf_d_bf16: env.alloc_bf16(rows * D_MODEL)?,
            q_f32,
            q_bf16: env.alloc_bf16(rows * D_MODEL)?,
            k_bf16: env.alloc_bf16(rows * D_KV)?,
            v_bf16: env.alloc_bf16(rows * D_KV)?,
            o_bf16: env.alloc_bf16(rows * D_MODEL)?,
            lse: env.alloc_f32(max_batch * H_Q * N_TOKENS)?,
            ff_uv_bf16: env.alloc_bf16(ff_bf_rows * 2 * D_FF)?,
            ff_swi_bf16: env.alloc_bf16(ff_bf_rows * D_FF)?,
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

    /// Lazily allocate any optional buffers needed by the current flags (no-op in steady state).
    pub fn ensure_ready(&mut self, env: &CudaEnv) -> Result<()> {
        let rows = self.max_batch * N_TOKENS;
        if !self.bf16_branch && self.q_f32.is_none() {
            self.q_f32 = Some(env.alloc_f32(rows * D_MODEL)?);
        }
        if self.ffn_f16_enabled {
            if let Some(fi) = self.ffn_f16.as_mut() {
                if !self.coda_cross && fi.w_f16_coda.is_none() {
                    fi.w_f16_coda = Some(env.alloc_f16_uninit(3 * D_FF * D_MODEL)?);
                }
            } else {
                self.ffn_f16 = Some(InferFfnF16::new(env, self.max_batch, !self.coda_cross)?);
            }
        } else {
            if self.ff_uv_bf16.len() < rows * 2 * D_FF {
                self.ff_uv_bf16 = env.alloc_bf16(rows * 2 * D_FF)?;
            }
            if self.ff_swi_bf16.len() < rows * D_FF {
                self.ff_swi_bf16 = env.alloc_bf16(rows * D_FF)?;
            }
        }
        Ok(())
    }

    pub fn enable_ffn_f16(&mut self, env: &CudaEnv, enabled: bool) -> Result<()> {
        self.ffn_f16_enabled = enabled;
        self.ensure_ready(env)
    }

    /// Exact tracked GPU allocation footprint of this workspace in bytes.
    pub fn vram_bytes(&self) -> usize {
        self.ffn_f16.as_ref().map_or(0, InferFfnF16::vram_bytes)
            + self.compact.vram_bytes()
            + slice_bytes(&self.w_eff_tmp)
            + slice_bytes(&self.x_ego)
            + slice_bytes(&self.xn1_ego_bf16)
            + slice_bytes(&self.q_abs_bf16)
            + slice_bytes(&self.mixed_bf16)
            + slice_bytes(&self.ego_mask)
            + slice_bytes(&self.h_a)
            + slice_bytes(&self.h_b)
            + slice_bytes(&self.h_pre)
            + slice_bytes(&self.h_curr)
            + slice_bytes(&self.h_mid)
            + slice_bytes(&self.inv_rms)
            + slice_bytes(&self.buf_d_bf16)
            + opt_slice_bytes(&self.q_f32)
            + slice_bytes(&self.q_bf16)
            + slice_bytes(&self.k_bf16)
            + slice_bytes(&self.v_bf16)
            + slice_bytes(&self.o_bf16)
            + slice_bytes(&self.lse)
            + slice_bytes(&self.ff_uv_bf16)
            + slice_bytes(&self.ff_swi_bf16)
            + slice_bytes(&self.uz)
            + slice_bytes(&self.cfc_packed)
            + slice_bytes(&self.raw_tau)
            + slice_bytes(&self.f_gate)
            + slice_bytes(&self.g1)
            + slice_bytes(&self.g2)
            + slice_bytes(&self.z_t)
            + slice_bytes(&self.z_proj)
            + slice_bytes(&self.h_ego)
            + slice_bytes(&self.mlp_hid_pre)
            + slice_bytes(&self.mlp_hid)
            + slice_bytes(&self.vp_hid_pre)
            + slice_bytes(&self.vp_hid)
            + slice_bytes(&self.actor_h_out)
            + slice_bytes(&self.actor_g_out)
            + slice_bytes(&self.critic_proxy_logits)
            + slice_bytes(&self.critic_canon_logits)
            + slice_bytes(&self.v_proxy)
            + slice_bytes(&self.v_canon)
            + slice_bytes(&self.veto_ponder_out)
    }
}
