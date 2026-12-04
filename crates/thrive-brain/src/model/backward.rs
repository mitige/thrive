//! `GpuBrain` exact full-BPTT backward pass (`backward`), linear/LoRA/block/MLP-head backward
//! helpers, world-model backward and head-only (actor/critic loss-head) backwards.

use anyhow::Result;
use cudarc::driver::CudaSlice;
use thrive_cuda::CudaEnv;
use thrive_kernels::{GLM_WRITE_GATE_BIAS, KernelBank};

use super::{
    BlockCache, BrainForwardTrace, BrainHeadGradients, BrainInputBatch, GpuBrain, HeadsOnlyTrace,
    MlpCache, PrecisionMode, WorldModelTrace,
};
use crate::params::{
    CFC_TAU_MIN, D_FF, D_H, D_KV, D_MODEL, ENC_IN_DIM, H_EGO_DIM, H_KV, H_Q, LORA_RANK,
    MlpHeadLayout, N_TOKENS, ParamSlice, PassLayerLoraLayout, TransformerBlockLayout,
    WORLD_AUX_DIM, WORLD_IN_DIM,
};

impl GpuBrain {
    // =========================================================================
    // Linear helpers (`Y[M, N] = X[M, K] @ W[N, K]^T`) supporting BF16 & FP32
    // =========================================================================

    pub(super) fn linear_bwd(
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
    // Cerebellar Forward World Model Forward & Backward
    // =========================================================================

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
}
