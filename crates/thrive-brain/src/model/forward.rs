//! `GpuBrain` forward passes: linear/LoRA/block/MLP-head helpers, full training forward with
//! activation trace (`forward`), world-model & head-only forwards, and zero-allocation BF16
//! inference (`forward_infer*`, [`InferScratch`]).

use anyhow::{Result, ensure};
use cudarc::driver::CudaSlice;
use thrive_cuda::CudaEnv;
use thrive_kernels::{GLM_WRITE_GATE_BIAS, KernelBank};

use super::{
    BlockCache, BrainForwardTrace, BrainInputBatch, EGO_TOKEN, GpuBrain, HeadsOnlyTrace, LoopControl,
    LoopPassCache, MergedLoopWeights, MlpCache, PrecisionMode, WorldModelTrace, sigmoid_f32,
    softplus_f32,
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
        // Note: sc.h_b already equals sc.h_curr right after the loop!
        if sc.coda_cross {
            self.coda_ego_infer_zero_alloc(env, kernels, w_f32, w_bf16, &input.valid_mask, b, sc)?;
        } else {
            // Pass a_to_b = false (reads sc.h_b -> writes sc.h_a)!
            self.block_infer_zero_alloc_split(env, kernels, w_f32, w_bf16, &input.valid_mask, &layout.coda, None, None, b, 1.0, false, sc)?;
            {
                let cn = w_f32.slice(layout.coda_final_norm.range());
                kernels.rmsnorm_fwd(env, &sc.h_a, &cn, &mut sc.h_b, &mut sc.inv_rms, rows, D_MODEL, RMS_EPS)?;
            }
            self.ops.apply_token_mask_f32(env, &mut sc.h_b, &input.valid_mask, rows, D_MODEL)?;
            self.ops.extract_ego_concat_f32(env, &sc.h_b, &sc.z_t, &mut sc.h_ego, b, N_TOKENS, D_MODEL)?;
        }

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

    /// Coda block + final norm + `h_ego` as ego-query cross-attention (inference).
    /// Reads the coda input from `sc.h_b`; same function as the full coda block followed by the
    /// final norm and ego extraction, see `coda_ego_fwd_train_scratch`.
    #[allow(clippy::too_many_arguments)]
    fn coda_ego_infer_zero_alloc(
        &self,
        env: &CudaEnv,
        kernels: &KernelBank,
        w_f32: &CudaSlice<f32>,
        w_bf16: &CudaSlice<half::bf16>,
        valid_mask: &CudaSlice<u32>,
        b: usize,
        sc: &mut InferScratch,
    ) -> Result<()> {
        let rows = b * N_TOKENS;
        let ego_stride = N_TOKENS * D_MODEL;
        let layout = &self.params.layout;
        let blk = &layout.coda;

        // Pre-attention RMSNorm of every token; K, V for all tokens; Q for the ego token only.
        {
            let wn = w_f32.slice(blk.norm_attn_in.range());
            self.ops.fused_rmsnorm_mask_to_bf16(env, &sc.h_b, &wn, valid_mask, &mut sc.buf_d_bf16, rows, RMS_EPS)?;
        }
        {
            let wq = w_bf16.slice(blk.w_q.range());
            let wk = w_bf16.slice(blk.w_k.range());
            let wv = w_bf16.slice(blk.w_v.range());
            env.gemm_bf16(false, true, rows, D_KV, D_MODEL, 1.0, &sc.buf_d_bf16, &wk, 0.0, &mut sc.k_bf16)?;
            env.gemm_bf16(false, true, rows, D_KV, D_MODEL, 1.0, &sc.buf_d_bf16, &wv, 0.0, &mut sc.v_bf16)?;
            env.gemm_bf16_strided(
                false, true, b, D_MODEL, D_MODEL, 1.0, &sc.buf_d_bf16, ego_stride, &wq, 0, 0.0, &mut sc.q_bf16, 0,
            )?;
        }

        let scale = 1.0 / (D_H as f32).sqrt();
        kernels.entity_xattn_ego_fwd_bf16(
            env,
            &sc.q_bf16,
            &sc.k_bf16,
            &sc.v_bf16,
            valid_mask,
            &mut sc.o_bf16,
            &mut sc.lse,
            b,
            H_Q,
            H_KV,
            EGO_TOKEN,
            scale,
        )?;
        {
            let wo = w_bf16.slice(blk.w_o.range());
            env.gemm_bf16_to_f32(false, true, b, D_MODEL, D_MODEL, 1.0, &sc.o_bf16, &wo, 0.0, &mut sc.q_f32)?;
        }

        // Ego residual stream.
        self.ops.extract_ego_only_f32(env, &sc.h_b, &mut sc.x_ego, b, N_TOKENS, D_MODEL)?;
        self.ops.gather_ego_mask_u32(env, valid_mask, &mut sc.ego_mask, b, N_TOKENS)?;
        {
            let wn2 = w_f32.slice(blk.norm_attn_out.range());
            let wn3 = w_f32.slice(blk.norm_ffn_in.range());
            self.ops.fused_attn_post_to_ffn_in(
                env,
                &sc.x_ego,
                &sc.q_f32,
                &wn2,
                &wn3,
                &sc.ego_mask,
                &mut sc.h_mid,
                &mut sc.buf_d_bf16,
                b,
                1.0,
                RMS_EPS,
            )?;
        }
        {
            let wg = w_bf16.slice(blk.w_gate.range());
            let wu = w_bf16.slice(blk.w_up.range());
            env.gemm_bf16(false, true, b, D_FF, D_MODEL, 1.0, &sc.buf_d_bf16, &wg, 0.0, &mut sc.ff_u_bf16)?;
            env.gemm_bf16(false, true, b, D_FF, D_MODEL, 1.0, &sc.buf_d_bf16, &wu, 0.0, &mut sc.ff_v_bf16)?;
        }
        kernels.swiglu_fwd_bf16(env, &sc.ff_u_bf16, &sc.ff_v_bf16, &mut sc.ff_swi_bf16, b * D_FF)?;
        {
            let wd = w_bf16.slice(blk.w_down.range());
            env.gemm_bf16_to_f32(false, true, b, D_MODEL, D_FF, 1.0, &sc.ff_swi_bf16, &wd, 0.0, &mut sc.q_f32)?;
        }
        {
            let wn4 = w_f32.slice(blk.norm_ffn_out.range());
            self.ops.fused_rmsnorm_resid_mask_f32(
                env,
                &sc.h_mid,
                &sc.q_f32,
                &wn4,
                &sc.ego_mask,
                &mut sc.h_a,
                b,
                1.0,
                RMS_EPS,
            )?;
        }

        // Final norm of the ego row (compact [B, D] in sc.h_b) and h_ego = ego || z_t.
        {
            let cn = w_f32.slice(layout.coda_final_norm.range());
            kernels.rmsnorm_fwd(env, &sc.h_a, &cn, &mut sc.h_b, &mut sc.inv_rms, b, D_MODEL, RMS_EPS)?;
        }
        self.ops.apply_token_mask_f32(env, &mut sc.h_b, &sc.ego_mask, b, D_MODEL)?;
        self.ops.extract_ego_concat_f32(env, &sc.h_b, &sc.z_t, &mut sc.h_ego, b, 1, D_MODEL)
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

/// Pre-allocated zero-churn GPU scratch workspace for [`GpuBrain::forward_infer`].
pub struct InferScratch {
    pub max_batch: usize,
    /// Run the coda as ego-query cross-attention (see `coda_cross_attention_default`).
    pub coda_cross: bool,
    /// Ego-token residual input of the coda, `[B, D]`.
    pub x_ego: CudaSlice<f32>,
    /// Validity of each sample's ego token, `[B]`.
    pub ego_mask: CudaSlice<u32>,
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
            coda_cross: super::coda_cross_attention_default(),
            x_ego: env.alloc_f32(max_batch * D_MODEL)?,
            ego_mask: env.alloc_u32(max_batch)?,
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
