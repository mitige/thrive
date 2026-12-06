//! Fast valid-token-compacted, merged-LoRA, fused-gate-up, weight-absorbed-coda,
//! and single-barrier fused-backward `TrainScratch` forward & backward passes.
//!
//! All residual streams (`x_in`, `h_mid`, `h_pre`, `h_before`, `h_raw`, `h_coda_pre_norm`, `h_out`)
//! remain STRICT IEEE FP32 (preventing the BF16 RN residual accumulation drift observed in commit
//! `768bb16`). Optional `bf16_branch` mode converts only the transient *branch* GEMM outputs
//! (`o_proj`, `ffn_down`, `gate_logit`) before their RMSNorm/sigmoid.

use anyhow::{Result, ensure};
use cudarc::driver::CudaSlice;
use half::bf16;
use thrive_cuda::CudaEnv;
use thrive_kernels::{GLM_WRITE_GATE_BIAS, KernelBank};

use super::compact_idx::{CompactIndex, w_eff_ranges, with_three_mut, with_two_mut};
use super::train_scratch::{FfnF16Mode, TrainBlockSlot, TrainBwdWork, TrainScratch};
use super::{BrainInputBatch, GpuBrain, PrecisionMode};
use crate::params::{
    BrainLayout, CFC_TAU_MIN, D_FF, D_H, D_KV, D_MODEL, ENC_IN_DIM, H_EGO_DIM, H_KV, H_Q,
    LORA_RANK, ParamSlice, PassLayerLoraLayout, RMS_EPS, TransformerBlockLayout,
};

impl GpuBrain {
    #[allow(clippy::too_many_arguments)]
    fn block_fwd_compact(
        &self,
        env: &CudaEnv,
        kernels: &KernelBank,
        cidx: &CompactIndex,
        blk: &TransformerBlockLayout,
        lora: Option<(&PassLayerLoraLayout, &mut CudaSlice<bf16>)>,
        slot: &mut TrainBlockSlot,
        y_out: &mut CudaSlice<f32>,
        pre_norm_done: bool,
        next_norm: Option<(ParamSlice, &mut CudaSlice<bf16>, &mut CudaSlice<f32>)>,
        b: usize,
        n_valid: usize,
        rows_pad: usize,
        resid_scale: f32,
        bf16_branch: bool,
        w_ffn_f16: Option<&CudaSlice<half::f16>>,
    ) -> Result<()> {
        if !pre_norm_done {
            let wn1 = self.params.w_f32.slice(blk.norm_attn_in.range());
            self.ops.fused_rmsnorm_to_bf16_compact(
                env,
                &slot.x_in,
                &wn1,
                &mut slot.xn1_bf,
                Some(&mut slot.inv_rms_attn_in),
                n_valid,
                rows_pad,
                RMS_EPS,
            )?;
        }

        // Exact FP32-merged LoRA: W_eff = bf16(W_base + B @ A) -> 1 launch eliminates 8 skinny GEMMs.
        let (rq, rk, rv, ro) = w_eff_ranges();
        let w_eff_opt = match lora {
            Some((l, w_eff_buf)) => {
                let wq = self.params.w_f32.slice(blk.w_q.range());
                let qa = self.params.w_f32.slice(l.q_a.range());
                let qb = self.params.w_f32.slice(l.q_b.range());
                let wk = self.params.w_f32.slice(blk.w_k.range());
                let ka = self.params.w_f32.slice(l.k_a.range());
                let kb = self.params.w_f32.slice(l.k_b.range());
                let wv = self.params.w_f32.slice(blk.w_v.range());
                let va = self.params.w_f32.slice(l.v_a.range());
                let vb = self.params.w_f32.slice(l.v_b.range());
                let wo = self.params.w_f32.slice(blk.w_o.range());
                let oa = self.params.w_f32.slice(l.o_a.range());
                let ob = self.params.w_f32.slice(l.o_b.range());
                self.ops.lora_merge_layer_to_bf16(
                    env, &wq, &qa, &qb, &wk, &ka, &kb, &wv, &va, &vb, &wo, &oa, &ob, w_eff_buf,
                    LORA_RANK,
                )?;
                Some(&*w_eff_buf)
            }
            None => None,
        };

        // Q, K, V projections on compact aligned rows_pad.
        let k_bf = slot.k_bf.as_mut().expect("missing k_bf");
        let v_bf = slot.v_bf.as_mut().expect("missing v_bf");
        if let Some(we) = w_eff_opt {
            let wq = we.slice(rq);
            let wk = we.slice(rk);
            let wv = we.slice(rv);
            env.gemm_bf16(false, true, rows_pad, D_MODEL, D_MODEL, 1.0, &slot.xn1_bf, &wq, 0.0, &mut slot.q_bf)?;
            env.gemm_bf16(false, true, rows_pad, D_KV, D_MODEL, 1.0, &slot.xn1_bf, &wk, 0.0, k_bf)?;
            env.gemm_bf16(false, true, rows_pad, D_KV, D_MODEL, 1.0, &slot.xn1_bf, &wv, 0.0, v_bf)?;
        } else {
            let wq = self.params.w_bf16.slice(blk.w_q.range());
            let wk = self.params.w_bf16.slice(blk.w_k.range());
            let wv = self.params.w_bf16.slice(blk.w_v.range());
            env.gemm_bf16(false, true, rows_pad, D_MODEL, D_MODEL, 1.0, &slot.xn1_bf, &wq, 0.0, &mut slot.q_bf)?;
            env.gemm_bf16(false, true, rows_pad, D_KV, D_MODEL, 1.0, &slot.xn1_bf, &wk, 0.0, k_bf)?;
            env.gemm_bf16(false, true, rows_pad, D_KV, D_MODEL, 1.0, &slot.xn1_bf, &wv, 0.0, v_bf)?;
        }

        // Ragged SM 8.6 Tensor-Core Entity FlashAttention-2 (also zeroes o_bf tail rows).
        let scale = 1.0 / (D_H as f32).sqrt();
        kernels.entity_fa2_fwd_bf16_ragged(
            env,
            &slot.q_bf,
            k_bf,
            v_bf,
            &cidx.sample_offsets,
            &mut slot.o_bf,
            &mut slot.lse,
            b,
            H_Q,
            H_KV,
            n_valid,
            rows_pad,
            scale,
        )?;

        // O-proj + fused Post-Attn RMSNorm + STRICT FP32 Residual + Pre-FFN RMSNorm.
        let wn2 = self.params.w_f32.slice(blk.norm_attn_out.range());
        let wn3 = self.params.w_f32.slice(blk.norm_ffn_in.range());
        if let Some(wf16) = w_ffn_f16 {
            let f16_slot = slot
                .ffn_f16
                .as_mut()
                .expect("missing FfnF16Slot");
            if bf16_branch {
                let o_bf_out = slot.o_proj_bf.as_mut().expect("missing o_proj_bf");
                if let Some(we) = w_eff_opt {
                    let wo = we.slice(ro);
                    env.gemm_bf16(false, true, rows_pad, D_MODEL, D_MODEL, 1.0, &slot.o_bf, &wo, 0.0, o_bf_out)?;
                } else {
                    let wo = self.params.w_bf16.slice(blk.w_o.range());
                    env.gemm_bf16(false, true, rows_pad, D_MODEL, D_MODEL, 1.0, &slot.o_bf, &wo, 0.0, o_bf_out)?;
                }
                self.ops.fused_post_to_next_in_compact_bf16_to_f16(
                    env, &slot.x_in, o_bf_out, &wn2, &wn3, &mut slot.h_mid, &mut f16_slot.hn2_f16,
                    Some(&mut slot.inv_rms_attn_out), Some(&mut slot.inv_rms_ffn_in),
                    n_valid, rows_pad, resid_scale, RMS_EPS,
                )?;
            } else {
                let o_f32_out = slot.o_proj.as_mut().expect("missing o_proj");
                if let Some(we) = w_eff_opt {
                    let wo = we.slice(ro);
                    env.gemm_bf16_to_f32(false, true, rows_pad, D_MODEL, D_MODEL, 1.0, &slot.o_bf, &wo, 0.0, o_f32_out)?;
                } else {
                    let wo = self.params.w_bf16.slice(blk.w_o.range());
                    env.gemm_bf16_to_f32(false, true, rows_pad, D_MODEL, D_MODEL, 1.0, &slot.o_bf, &wo, 0.0, o_f32_out)?;
                }
                self.ops.fused_post_to_next_in_compact_f32_to_f16(
                    env, &slot.x_in, o_f32_out, &wn2, &wn3, &mut slot.h_mid, &mut f16_slot.hn2_f16,
                    Some(&mut slot.inv_rms_attn_out), Some(&mut slot.inv_rms_ffn_in),
                    n_valid, rows_pad, resid_scale, RMS_EPS,
                )?;
            }

            // Full-rate SM 8.6 FP16-accum SwiGLU FFN (51.2 TFLOPS vs 25.5 TFLOPS!).
            let gu_len = 2 * D_FF * D_MODEL;
            let wgu_f16 = wf16.slice(0..gu_len);
            let wd_f16 = wf16.slice(gu_len..(gu_len + D_MODEL * D_FF));
            env.gemm_f16_acc16(
                false, true, rows_pad, 2 * D_FF, D_MODEL, 1.0, &f16_slot.hn2_f16, &wgu_f16, 0.0,
                &mut f16_slot.ffn_uv_f16,
            )?;
            self.ops.swiglu_fwd_paired_f16(
                env, &f16_slot.ffn_uv_f16, &mut f16_slot.swi_f16, rows_pad, D_FF,
            )?;
            env.gemm_f16_acc16(
                false, true, rows_pad, D_MODEL, D_FF, 1.0, &f16_slot.swi_f16, &wd_f16, 0.0,
                &mut f16_slot.ffn_down_f16,
            )?;

            let wn4 = self.params.w_f32.slice(blk.norm_ffn_out.range());
            if let Some((wn_next_sl, next_bf, next_ir)) = next_norm {
                let wn_next = self.params.w_f32.slice(wn_next_sl.range());
                self.ops.fused_post_to_next_in_compact_f16_raw(
                    env, &slot.h_mid, &f16_slot.ffn_down_f16, &wn4, &wn_next, y_out, next_bf,
                    Some(&mut slot.inv_rms_ffn_out), Some(next_ir), n_valid, rows_pad, resid_scale,
                    RMS_EPS,
                )?;
            } else {
                self.ops.fused_rmsnorm_resid_compact_f16_raw(
                    env, &slot.h_mid, &f16_slot.ffn_down_f16, &wn4, y_out,
                    Some(&mut slot.inv_rms_ffn_out), n_valid, resid_scale, RMS_EPS,
                )?;
            }
            return Ok(());
        }
        let bf_slot = slot.ffn_bf16.as_mut().expect("missing FfnBf16Slot");
        if bf16_branch {
            let o_bf_out = slot.o_proj_bf.as_mut().expect("missing o_proj_bf");
            if let Some(we) = w_eff_opt {
                let wo = we.slice(ro);
                env.gemm_bf16(false, true, rows_pad, D_MODEL, D_MODEL, 1.0, &slot.o_bf, &wo, 0.0, o_bf_out)?;
            } else {
                let wo = self.params.w_bf16.slice(blk.w_o.range());
                env.gemm_bf16(false, true, rows_pad, D_MODEL, D_MODEL, 1.0, &slot.o_bf, &wo, 0.0, o_bf_out)?;
            }
            self.ops.fused_post_to_next_in_compact_bf16_raw(
                env,
                &slot.x_in,
                o_bf_out,
                &wn2,
                &wn3,
                &mut slot.h_mid,
                &mut bf_slot.hn2_bf,
                Some(&mut slot.inv_rms_attn_out),
                Some(&mut slot.inv_rms_ffn_in),
                n_valid,
                rows_pad,
                resid_scale,
                RMS_EPS,
            )?;
        } else {
            let o_f32_out = slot.o_proj.as_mut().expect("missing o_proj");
            if let Some(we) = w_eff_opt {
                let wo = we.slice(ro);
                env.gemm_bf16_to_f32(false, true, rows_pad, D_MODEL, D_MODEL, 1.0, &slot.o_bf, &wo, 0.0, o_f32_out)?;
            } else {
                let wo = self.params.w_bf16.slice(blk.w_o.range());
                env.gemm_bf16_to_f32(false, true, rows_pad, D_MODEL, D_MODEL, 1.0, &slot.o_bf, &wo, 0.0, o_f32_out)?;
            }
            self.ops.fused_post_to_next_in_compact_f32(
                env,
                &slot.x_in,
                o_f32_out,
                &wn2,
                &wn3,
                &mut slot.h_mid,
                &mut bf_slot.hn2_bf,
                Some(&mut slot.inv_rms_attn_out),
                Some(&mut slot.inv_rms_ffn_in),
                n_valid,
                rows_pad,
                resid_scale,
                RMS_EPS,
            )?;
        }

        // Fused gate+up SwiGLU FFN: 1 GEMM [rows_pad, 256] @ [1536, 256]^T -> paired SwiGLU -> down.
        {
            let wgu = self.params.w_bf16.slice(blk.w_gate_up_range());
            env.gemm_bf16(
                false,
                true,
                rows_pad,
                2 * D_FF,
                D_MODEL,
                1.0,
                &bf_slot.hn2_bf,
                &wgu,
                0.0,
                &mut bf_slot.ffn_uv_bf,
            )?;
            kernels.swiglu_fwd_paired_bf16(env, &bf_slot.ffn_uv_bf, &mut bf_slot.swi_bf, rows_pad, D_FF)?;
        }

        let wd = self.params.w_bf16.slice(blk.w_down.range());
        let wn4 = self.params.w_f32.slice(blk.norm_ffn_out.range());
        if bf16_branch {
            let fd_bf = bf_slot.ffn_down_bf.as_mut().expect("missing ffn_down_bf");
            env.gemm_bf16(false, true, rows_pad, D_MODEL, D_FF, 1.0, &bf_slot.swi_bf, &wd, 0.0, fd_bf)?;
            if let Some((wn_next_sl, next_bf, next_ir)) = next_norm {
                let wn_next = self.params.w_f32.slice(wn_next_sl.range());
                self.ops.fused_post_to_next_in_compact_bf16_raw(
                    env,
                    &slot.h_mid,
                    fd_bf,
                    &wn4,
                    &wn_next,
                    y_out,
                    next_bf,
                    Some(&mut slot.inv_rms_ffn_out),
                    Some(next_ir),
                    n_valid,
                    rows_pad,
                    resid_scale,
                    RMS_EPS,
                )?;
            } else {
                self.ops.fused_rmsnorm_resid_compact_bf16_raw(
                    env,
                    &slot.h_mid,
                    fd_bf,
                    &wn4,
                    y_out,
                    Some(&mut slot.inv_rms_ffn_out),
                    n_valid,
                    resid_scale,
                    RMS_EPS,
                )?;
            }
        } else {
            let fd_f32 = bf_slot.ffn_down_f32.as_mut().expect("missing ffn_down_f32");
            env.gemm_bf16_to_f32(
                false,
                true,
                rows_pad,
                D_MODEL,
                D_FF,
                1.0,
                &bf_slot.swi_bf,
                &wd,
                0.0,
                fd_f32,
            )?;
            if let Some((wn_next_sl, next_bf, next_ir)) = next_norm {
                let wn_next = self.params.w_f32.slice(wn_next_sl.range());
                self.ops.fused_post_to_next_in_compact_f32(
                    env,
                    &slot.h_mid,
                    fd_f32,
                    &wn4,
                    &wn_next,
                    y_out,
                    next_bf,
                    Some(&mut slot.inv_rms_ffn_out),
                    Some(next_ir),
                    n_valid,
                    rows_pad,
                    resid_scale,
                    RMS_EPS,
                )?;
            } else {
                self.ops.fused_rmsnorm_resid_compact_f32(
                    env,
                    &slot.h_mid,
                    fd_f32,
                    &wn4,
                    y_out,
                    Some(&mut slot.inv_rms_ffn_out),
                    n_valid,
                    resid_scale,
                    RMS_EPS,
                )?;
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn fold_lora_dw(
        &mut self,
        env: &CudaEnv,
        dw_eff: &CudaSlice<f32>,
        w_sl: ParamSlice,
        a_sl: ParamSlice,
        b_sl: ParamSlice,
        out_d: usize,
    ) -> Result<()> {
        let a_w = self.params.w_f32.slice(a_sl.range());
        let b_w = self.params.w_f32.slice(b_sl.range());
        let ops = &self.ops;
        with_three_mut(
            &mut self.params.grad_f32,
            w_sl.range(),
            a_sl.range(),
            b_sl.range(),
            |mut dw_base, mut da, mut db| {
                ops.lora_fold_dw_f32(
                    env,
                    dw_eff,
                    &a_w,
                    &b_w,
                    &mut dw_base,
                    &mut da,
                    &mut db,
                    out_d,
                    LORA_RANK,
                )
            },
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn block_bwd_compact(
        &mut self,
        env: &CudaEnv,
        kernels: &KernelBank,
        cidx: &CompactIndex,
        dy_in: &CudaSlice<f32>,
        blk: &TransformerBlockLayout,
        lora: Option<(&PassLayerLoraLayout, &CudaSlice<bf16>)>,
        slot: &TrainBlockSlot,
        wk: &mut TrainBwdWork,
        dx_out: &mut CudaSlice<f32>,
        b: usize,
        n_valid: usize,
        rows_pad: usize,
        resid_scale: f32,
        bf16_branch: bool,
        ffn_f16_mode: FfnF16Mode,
        ffn_blk_idx: usize,
    ) -> Result<()> {
        // 1–3. Post-FFN RMSNorm bwd -> SwiGLU FFN bwd -> Pre-FFN RMSNorm bwd + residual -> wk.dh_mid.
        if ffn_f16_mode != FfnF16Mode::Off {
            let f16_slot = slot.ffn_f16.as_ref().expect("missing FfnF16Slot");
            let fw = wk.ffn_f16.as_mut().expect("missing FfnF16Work");
            let gu_len = 2 * D_FF * D_MODEL;
            let dn_len = D_MODEL * D_FF;
            let wf16 = if ffn_blk_idx < 4 {
                &fw.w_f16[ffn_blk_idx]
            } else {
                fw.w_f16_coda.as_ref().expect("missing FfnF16Work::w_f16_coda")
            };
            let wgu_f16 = wf16.slice(0..gu_len);
            let wd_f16 = wf16.slice(gu_len..(gu_len + dn_len));

            self.ops.compute_pow2_scale_f32(
                env, dy_in, &mut fw.block_max, &mut fw.scale_pair, n_valid * D_MODEL, resid_scale,
            )?;
            {
                let wn4 = self.params.w_f32.slice(blk.norm_ffn_out.range());
                let mut dwn4 = self.params.grad_f32.slice_mut(blk.norm_ffn_out.range());
                self.ops.rmsnorm_bwd_256_to_f16_f16_x_dyn(
                    env, kernels, dy_in, &f16_slot.ffn_down_f16, &wn4, &slot.inv_rms_ffn_out,
                    &fw.scale_pair, &mut fw.d_f16, &mut wk.partials_a, &mut dwn4,
                    n_valid, rows_pad, resid_scale,
                )?;
            }
            env.gemm_f16_acc16(
                false, false, rows_pad, D_FF, D_MODEL, 1.0, &fw.d_f16, &wd_f16, 0.0, &mut fw.ff1_f16,
            )?;
            {
                let mut dwd = self.params.grad_f32.slice_mut(blk.w_down.range());
                if ffn_f16_mode == FfnF16Mode::All {
                    let dw_f16 = fw.dw_tmp_f16.as_mut().expect("missing dw_tmp_f16");
                    let mut dw_sl = dw_f16.slice_mut(0..dn_len);
                    env.gemm_f16_acc16(
                        true, false, D_MODEL, D_FF, rows_pad, 1.0, &fw.d_f16, &f16_slot.swi_f16,
                        0.0, &mut dw_sl,
                    )?;
                    self.ops.accum_dev_scaled_f16_to_f32(
                        env, &mut dwd, &dw_sl, &fw.scale_pair, 1.0, dn_len,
                    )?;
                } else {
                    let dw_f32 = fw.dw_tmp_f32.as_mut().expect("missing dw_tmp_f32");
                    let mut dw_sl = dw_f32.slice_mut(0..dn_len);
                    env.gemm_f16_to_f32(
                        true, false, D_MODEL, D_FF, rows_pad, 1.0, &fw.d_f16, &f16_slot.swi_f16,
                        0.0, &mut dw_sl,
                    )?;
                    self.ops.accum_dev_scaled_f32(env, &mut dwd, &dw_sl, &fw.scale_pair, dn_len)?;
                }
            }
            self.ops.swiglu_bwd_paired_f16(
                env, &fw.ff1_f16, &f16_slot.ffn_uv_f16, &mut fw.ff_duv_f16, rows_pad, D_FF,
            )?;
            env.gemm_f16_acc16(
                false, false, rows_pad, D_MODEL, 2 * D_FF, 1.0, &fw.ff_duv_f16, &wgu_f16, 0.0,
                &mut fw.tmp_f16,
            )?;
            {
                let mut dwgu = self.params.grad_f32.slice_mut(blk.w_gate_up_range());
                if ffn_f16_mode == FfnF16Mode::All {
                    let dw_f16 = fw.dw_tmp_f16.as_mut().expect("missing dw_tmp_f16");
                    env.gemm_f16_acc16(
                        true, false, 2 * D_FF, D_MODEL, rows_pad, 1.0, &fw.ff_duv_f16,
                        &f16_slot.hn2_f16, 0.0, dw_f16,
                    )?;
                    self.ops.accum_dev_scaled_f16_to_f32(
                        env, &mut dwgu, dw_f16, &fw.scale_pair, 1.0, gu_len,
                    )?;
                } else {
                    let dw_f32 = fw.dw_tmp_f32.as_mut().expect("missing dw_tmp_f32");
                    env.gemm_f16_to_f32(
                        true, false, 2 * D_FF, D_MODEL, rows_pad, 1.0, &fw.ff_duv_f16,
                        &f16_slot.hn2_f16, 0.0, dw_f32,
                    )?;
                    self.ops.accum_dev_scaled_f32(
                        env, &mut dwgu, dw_f32, &fw.scale_pair, gu_len,
                    )?;
                }
            }
            {
                let wn3 = self.params.w_f32.slice(blk.norm_ffn_in.range());
                let mut dwn3 = self.params.grad_f32.slice_mut(blk.norm_ffn_in.range());
                self.ops.rmsnorm_bwd_256_add_resid_f16_dy_dyn(
                    env, kernels, &fw.tmp_f16, &slot.h_mid, &wn3, &slot.inv_rms_ffn_in, dy_in,
                    &fw.scale_pair, &mut wk.dh_mid, &mut wk.partials_a, &mut dwn3, n_valid,
                )?;
            }
        } else {
        let bf_slot = slot.ffn_bf16.as_ref().expect("missing FfnBf16Slot");
        // 1. Post-FFN RMSNorm bwd (built-in dy_scale = resid_scale, direct BF16 + tail zeroing).
        {
            let wn4 = self.params.w_f32.slice(blk.norm_ffn_out.range());
            let mut dwn4 = self.params.grad_f32.slice_mut(blk.norm_ffn_out.range());
            if bf16_branch {
                let fd_bf = bf_slot.ffn_down_bf.as_ref().expect("missing ffn_down_bf");
                self.ops.rmsnorm_bwd_256_to_bf16_bf16_x(
                    env, kernels, dy_in, fd_bf, &wn4, &slot.inv_rms_ffn_out, &mut wk.d_bf,
                    &mut wk.partials_a, &mut dwn4, n_valid, rows_pad, resid_scale,
                )?;
            } else {
                let fd_f32 = bf_slot.ffn_down_f32.as_ref().expect("missing ffn_down_f32");
                self.ops.rmsnorm_bwd_256_to_bf16_f32(
                    env, kernels, dy_in, fd_f32, &wn4, &slot.inv_rms_ffn_out, &mut wk.d_bf,
                    &mut wk.partials_a, &mut dwn4, n_valid, rows_pad, resid_scale,
                )?;
            }
        }

        // 2. SwiGLU FFN backward (fused gate+up -> 2 GEMMs instead of 4, zero beta=1 RMW!).
        {
            let wd = self.params.w_bf16.slice(blk.w_down.range());
            env.gemm_bf16(false, false, rows_pad, D_FF, D_MODEL, 1.0, &wk.d_bf, &wd, 0.0, &mut wk.ff1_bf)?;
            let mut dwd = self.params.grad_f32.slice_mut(blk.w_down.range());
            env.gemm_bf16_to_f32(true, false, D_MODEL, D_FF, rows_pad, 1.0, &wk.d_bf, &bf_slot.swi_bf, 1.0, &mut dwd)?;
        }
        kernels.swiglu_bwd_paired_bf16(env, &wk.ff1_bf, &bf_slot.ffn_uv_bf, &mut wk.ff_duv_bf, rows_pad, D_FF)?;
        {
            let wgu = self.params.w_bf16.slice(blk.w_gate_up_range());
            env.gemm_bf16_to_f32(
                false, false, rows_pad, D_MODEL, 2 * D_FF, 1.0, &wk.ff_duv_bf, &wgu, 0.0, &mut wk.tmp1_f32,
            )?;
            let mut dwgu = self.params.grad_f32.slice_mut(blk.w_gate_up_range());
            env.gemm_bf16_to_f32(
                true, false, 2 * D_FF, D_MODEL, rows_pad, 1.0, &wk.ff_duv_bf, &bf_slot.hn2_bf, 1.0, &mut dwgu,
            )?;
        }

        // 3. Pre-FFN RMSNorm bwd + fused residual add with dy_in -> wk.dh_mid.
        {
            let wn3 = self.params.w_f32.slice(blk.norm_ffn_in.range());
            let mut dwn3 = self.params.grad_f32.slice_mut(blk.norm_ffn_in.range());
            self.ops.rmsnorm_bwd_256_add_resid_f32(
                env, kernels, &wk.tmp1_f32, &slot.h_mid, &wn3, &slot.inv_rms_ffn_in, Some(dy_in),
                None, &mut wk.dh_mid, &mut wk.partials_a, &mut dwn3, n_valid,
            )?;
        }
        }

        // 4. Post-Attn RMSNorm bwd (built-in dy_scale, direct BF16 + tail zeroing).
        {
            let wn2 = self.params.w_f32.slice(blk.norm_attn_out.range());
            let mut dwn2 = self.params.grad_f32.slice_mut(blk.norm_attn_out.range());
            if bf16_branch {
                let op_bf = slot.o_proj_bf.as_ref().expect("missing o_proj_bf");
                self.ops.rmsnorm_bwd_256_to_bf16_bf16_x(
                    env, kernels, &wk.dh_mid, op_bf, &wn2, &slot.inv_rms_attn_out, &mut wk.d_bf,
                    &mut wk.partials_a, &mut dwn2, n_valid, rows_pad, resid_scale,
                )?;
            } else {
                let op_f32 = slot.o_proj.as_ref().expect("missing o_proj");
                self.ops.rmsnorm_bwd_256_to_bf16_f32(
                    env, kernels, &wk.dh_mid, op_f32, &wn2, &slot.inv_rms_attn_out, &mut wk.d_bf,
                    &mut wk.partials_a, &mut dwn2, n_valid, rows_pad, resid_scale,
                )?;
            }
        }

        // 5. O-proj backward directly into BF16 (wk.ff1_bf[0..rows_pad*256]) — zero f32_to_bf16!
        let (rq, rk, rv, ro) = w_eff_ranges();
        let do_len = rows_pad * D_MODEL;
        if let Some((l, we)) = lora {
            let wo = we.slice(ro);
            {
                let mut do_bf = wk.ff1_bf.slice_mut(0..do_len);
                env.gemm_bf16(false, false, rows_pad, D_MODEL, D_MODEL, 1.0, &wk.d_bf, &wo, 0.0, &mut do_bf)?;
            }
            env.gemm_bf16_to_f32(
                true, false, D_MODEL, D_MODEL, rows_pad, 1.0, &wk.d_bf, &slot.o_bf, 0.0, &mut wk.dw_eff_f32,
            )?;
            self.fold_lora_dw(env, &wk.dw_eff_f32, blk.w_o, l.o_a, l.o_b, D_MODEL)?;
        } else {
            let wo = self.params.w_bf16.slice(blk.w_o.range());
            {
                let mut do_bf = wk.ff1_bf.slice_mut(0..do_len);
                env.gemm_bf16(false, false, rows_pad, D_MODEL, D_MODEL, 1.0, &wk.d_bf, &wo, 0.0, &mut do_bf)?;
            }
            let mut dwo = self.params.grad_f32.slice_mut(blk.w_o.range());
            env.gemm_bf16_to_f32(true, false, D_MODEL, D_MODEL, rows_pad, 1.0, &wk.d_bf, &slot.o_bf, 1.0, &mut dwo)?;
        }

        // 6. Ragged FA-2 backward (zeroes dq/dk/dv alignment-tail rows [n_valid, rows_pad)).
        let scale = 1.0 / (D_H as f32).sqrt();
        {
            let k_bf = slot.k_bf.as_ref().expect("missing k_bf");
            let v_bf = slot.v_bf.as_ref().expect("missing v_bf");
            let do_bf = wk.ff1_bf.slice(0..do_len);
            kernels.entity_fa2_bwd_dq_dkdv_bf16_ragged(
                env,
                &slot.q_bf,
                k_bf,
                v_bf,
                &slot.o_bf,
                &do_bf,
                &slot.lse,
                &cidx.sample_offsets,
                &mut wk.dq_bf,
                &mut wk.dk_bf,
                &mut wk.dv_bf,
                b,
                H_Q,
                H_KV,
                n_valid,
                rows_pad,
                scale,
            )?;
        }

        // 7. Q, K, V backward (merged LoRA -> exact FP32 chain-rule fold on tiny 256x256/128x256 buffers).
        if let Some((l, we)) = lora {
            let wq = we.slice(rq);
            let wk_w = we.slice(rk);
            let wv = we.slice(rv);
            env.gemm_bf16_to_f32(false, false, rows_pad, D_MODEL, D_MODEL, 1.0, &wk.dq_bf, &wq, 0.0, &mut wk.tmp1_f32)?;
            env.gemm_bf16_to_f32(false, false, rows_pad, D_MODEL, D_KV, 1.0, &wk.dk_bf, &wk_w, 1.0, &mut wk.tmp1_f32)?;
            env.gemm_bf16_to_f32(false, false, rows_pad, D_MODEL, D_KV, 1.0, &wk.dv_bf, &wv, 1.0, &mut wk.tmp1_f32)?;

            env.gemm_bf16_to_f32(true, false, D_MODEL, D_MODEL, rows_pad, 1.0, &wk.dq_bf, &slot.xn1_bf, 0.0, &mut wk.dw_eff_f32)?;
            self.fold_lora_dw(env, &wk.dw_eff_f32, blk.w_q, l.q_a, l.q_b, D_MODEL)?;

            env.gemm_bf16_to_f32(true, false, D_KV, D_MODEL, rows_pad, 1.0, &wk.dk_bf, &slot.xn1_bf, 0.0, &mut wk.dw_eff_f32)?;
            self.fold_lora_dw(env, &wk.dw_eff_f32, blk.w_k, l.k_a, l.k_b, D_KV)?;

            env.gemm_bf16_to_f32(true, false, D_KV, D_MODEL, rows_pad, 1.0, &wk.dv_bf, &slot.xn1_bf, 0.0, &mut wk.dw_eff_f32)?;
            self.fold_lora_dw(env, &wk.dw_eff_f32, blk.w_v, l.v_a, l.v_b, D_KV)?;
        } else {
            let wq = self.params.w_bf16.slice(blk.w_q.range());
            let wk_w = self.params.w_bf16.slice(blk.w_k.range());
            let wv = self.params.w_bf16.slice(blk.w_v.range());
            env.gemm_bf16_to_f32(false, false, rows_pad, D_MODEL, D_MODEL, 1.0, &wk.dq_bf, &wq, 0.0, &mut wk.tmp1_f32)?;
            env.gemm_bf16_to_f32(false, false, rows_pad, D_MODEL, D_KV, 1.0, &wk.dk_bf, &wk_w, 1.0, &mut wk.tmp1_f32)?;
            env.gemm_bf16_to_f32(false, false, rows_pad, D_MODEL, D_KV, 1.0, &wk.dv_bf, &wv, 1.0, &mut wk.tmp1_f32)?;
            {
                let mut dwq = self.params.grad_f32.slice_mut(blk.w_q.range());
                env.gemm_bf16_to_f32(true, false, D_MODEL, D_MODEL, rows_pad, 1.0, &wk.dq_bf, &slot.xn1_bf, 1.0, &mut dwq)?;
            }
            {
                let mut dwk = self.params.grad_f32.slice_mut(blk.w_k.range());
                env.gemm_bf16_to_f32(true, false, D_KV, D_MODEL, rows_pad, 1.0, &wk.dk_bf, &slot.xn1_bf, 1.0, &mut dwk)?;
            }
            {
                let mut dwv = self.params.grad_f32.slice_mut(blk.w_v.range());
                env.gemm_bf16_to_f32(true, false, D_KV, D_MODEL, rows_pad, 1.0, &wk.dv_bf, &slot.xn1_bf, 1.0, &mut dwv)?;
            }
        }

        // 8. Pre-Attn RMSNorm bwd + fused residual add with wk.dh_mid -> dx_out.
        {
            let wn1 = self.params.w_f32.slice(blk.norm_attn_in.range());
            let mut dwn1 = self.params.grad_f32.slice_mut(blk.norm_attn_in.range());
            self.ops.rmsnorm_bwd_256_add_resid_f32(
                env, kernels, &wk.tmp1_f32, &slot.x_in, &wn1, &slot.inv_rms_attn_in,
                Some(&wk.dh_mid), None, dx_out, &mut wk.partials_a, &mut dwn1, n_valid,
            )?;
        }
        Ok(())
    }

    /// Compact ego-query cross-attention coda forward (weight-absorbed or ragged standard).
    /// Assumes `sc.coda.xn1_bf` and `sc.coda.inv_rms_attn_in` were ALREADY fused into the last
    /// GLM write-gate kernel.
    fn coda_ego_fwd_compact(
        &self,
        env: &CudaEnv,
        kernels: &KernelBank,
        sc: &mut TrainScratch,
        b: usize,
        rows_pad: usize,
        bf16_branch: bool,
    ) -> Result<()> {
        let layout = &self.params.layout;
        let blk = &layout.coda;
        let slot = &mut sc.coda;

        self.ops.gather_ego_compact_f32_bf16(
            env,
            &slot.x_in,
            &slot.xn1_bf,
            &sc.compact.ego_compact_idx,
            &mut sc.coda_x_ego,
            &mut sc.coda_xn1_ego_bf,
            b,
        )?;
        {
            let wq = self.params.w_bf16.slice(blk.w_q.range());
            env.gemm_bf16(
                false, true, b, D_MODEL, D_MODEL, 1.0, &sc.coda_xn1_ego_bf, &wq, 0.0, &mut slot.q_bf,
            )?;
        }

        let scale = 1.0 / (D_H as f32).sqrt();
        if sc.coda_absorbed {
            let wk = self.params.w_bf16.slice(blk.w_k.range());
            let wv = self.params.w_bf16.slice(blk.w_v.range());
            for g in 0..2usize {
                let q_sl = slot.q_bf.slice((g * D_H)..);
                let mut qa_sl = sc.coda_q_abs_bf.slice_mut((g * D_MODEL)..);
                env.gemm_strided_batched_bf16_ld(
                    H_KV, false, false, b, D_MODEL, D_H, 1.0,
                    &q_sl, D_MODEL, 2 * D_H,
                    &wk, D_MODEL, D_H * D_MODEL,
                    0.0,
                    &mut qa_sl, H_Q * D_MODEL, 2 * D_MODEL,
                )?;
            }
            kernels.entity_xattn_ego_absorbed_fwd_bf16_ragged(
                env,
                &sc.coda_q_abs_bf,
                &slot.xn1_bf,
                &sc.compact.sample_offsets,
                &sc.ego_mask,
                &mut sc.coda_mixed_bf,
                &mut slot.lse,
                b,
                scale,
            )?;
            for g in 0..2usize {
                let mx_sl = sc.coda_mixed_bf.slice((g * D_MODEL)..);
                let mut o_sl = slot.o_bf.slice_mut((g * D_H)..);
                env.gemm_strided_batched_bf16_ld(
                    H_KV, false, true, b, D_H, D_MODEL, 1.0,
                    &mx_sl, H_Q * D_MODEL, 2 * D_MODEL,
                    &wv, D_MODEL, D_H * D_MODEL,
                    0.0,
                    &mut o_sl, D_MODEL, 2 * D_H,
                )?;
            }
        } else {
            let k_bf = slot.k_bf.as_mut().expect("missing coda k_bf");
            let v_bf = slot.v_bf.as_mut().expect("missing coda v_bf");
            let wk = self.params.w_bf16.slice(blk.w_k.range());
            let wv = self.params.w_bf16.slice(blk.w_v.range());
            env.gemm_bf16(false, true, rows_pad, D_KV, D_MODEL, 1.0, &slot.xn1_bf, &wk, 0.0, k_bf)?;
            env.gemm_bf16(false, true, rows_pad, D_KV, D_MODEL, 1.0, &slot.xn1_bf, &wv, 0.0, v_bf)?;
            kernels.entity_xattn_ego_fwd_bf16_ragged(
                env,
                &slot.q_bf,
                k_bf,
                v_bf,
                &sc.compact.sample_offsets,
                &sc.ego_mask,
                &mut slot.o_bf,
                &mut slot.lse,
                b,
                H_Q,
                H_KV,
                scale,
            )?;
        }

        // Ego O-proj + post-attn norm + residual + pre-FFN norm (masked by ego_mask).
        let bf_slot = slot.ffn_bf16.as_mut().expect("missing coda FfnBf16Slot");
        let wo = self.params.w_bf16.slice(blk.w_o.range());
        let wn2 = self.params.w_f32.slice(blk.norm_attn_out.range());
        let wn3 = self.params.w_f32.slice(blk.norm_ffn_in.range());
        if bf16_branch {
            let op_bf = slot.o_proj_bf.as_mut().expect("missing coda o_proj_bf");
            env.gemm_bf16(false, true, b, D_MODEL, D_MODEL, 1.0, &slot.o_bf, &wo, 0.0, op_bf)?;
            self.ops.fused_attn_post_to_ffn_in_train_bf16_raw(
                env,
                &sc.coda_x_ego,
                op_bf,
                &wn2,
                &wn3,
                &sc.ego_mask,
                &mut slot.h_mid,
                &mut bf_slot.hn2_bf,
                Some(&mut slot.inv_rms_attn_out),
                Some(&mut slot.inv_rms_ffn_in),
                b,
                1.0,
                RMS_EPS,
            )?;
        } else {
            let op_f32 = slot.o_proj.as_mut().expect("missing coda o_proj");
            env.gemm_bf16_to_f32(false, true, b, D_MODEL, D_MODEL, 1.0, &slot.o_bf, &wo, 0.0, op_f32)?;
            self.ops.fused_attn_post_to_ffn_in_train(
                env,
                &sc.coda_x_ego,
                op_f32,
                &wn2,
                &wn3,
                &sc.ego_mask,
                &mut slot.h_mid,
                &mut bf_slot.hn2_bf,
                &mut slot.inv_rms_attn_out,
                &mut slot.inv_rms_ffn_in,
                b,
                1.0,
                RMS_EPS,
            )?;
        }

        // Ego fused gate+up SwiGLU FFN + post-FFN norm + residual.
        {
            let wgu = self.params.w_bf16.slice(blk.w_gate_up_range());
            env.gemm_bf16(false, true, b, 2 * D_FF, D_MODEL, 1.0, &bf_slot.hn2_bf, &wgu, 0.0, &mut bf_slot.ffn_uv_bf)?;
            kernels.swiglu_fwd_paired_bf16(env, &bf_slot.ffn_uv_bf, &mut bf_slot.swi_bf, b, D_FF)?;
        }
        let wd = self.params.w_bf16.slice(blk.w_down.range());
        let wn4 = self.params.w_f32.slice(blk.norm_ffn_out.range());
        if bf16_branch {
            let fd_bf = bf_slot.ffn_down_bf.as_mut().expect("missing coda ffn_down_bf");
            env.gemm_bf16(false, true, b, D_MODEL, D_FF, 1.0, &bf_slot.swi_bf, &wd, 0.0, fd_bf)?;
            self.ops.fused_rmsnorm_resid_mask_train_bf16_raw(
                env,
                &slot.h_mid,
                fd_bf,
                &wn4,
                &sc.ego_mask,
                &mut sc.h_coda_pre_norm,
                Some(&mut slot.inv_rms_ffn_out),
                b,
                1.0,
                RMS_EPS,
            )?;
        } else {
            let fd_f32 = bf_slot.ffn_down_f32.as_mut().expect("missing coda ffn_down_f32");
            env.gemm_bf16_to_f32(false, true, b, D_MODEL, D_FF, 1.0, &bf_slot.swi_bf, &wd, 0.0, fd_f32)?;
            self.ops.fused_rmsnorm_resid_mask_train(
                env,
                &slot.h_mid,
                fd_f32,
                &wn4,
                &sc.ego_mask,
                &mut sc.h_coda_pre_norm,
                &mut slot.inv_rms_ffn_out,
                b,
                1.0,
                RMS_EPS,
            )?;
        }

        // Final norm of ego row + concat z_t.
        {
            let cn = self.params.w_f32.slice(layout.coda_final_norm.range());
            kernels.rmsnorm_fwd(env, &sc.h_coda_pre_norm, &cn, &mut sc.h_out, &mut sc.coda_inv_rms, b, D_MODEL, RMS_EPS)?;
        }
        self.ops.apply_token_mask_f32(env, &mut sc.h_out, &sc.ego_mask, b, D_MODEL)?;
        self.ops.extract_ego_concat_f32(env, &sc.h_out, &sc.z_t, &mut sc.h_ego, b, 1, D_MODEL)
    }

    fn coda_ego_bwd_compact(
        &mut self,
        env: &CudaEnv,
        kernels: &KernelBank,
        layout: &BrainLayout,
        sc: &mut TrainScratch,
        b: usize,
        n_valid: usize,
        rows_pad: usize,
        bf16_branch: bool,
    ) -> Result<()> {
        let ed = b * D_MODEL;
        let blk = &layout.coda;
        let slot = &sc.coda;
        let wk = &mut sc.wk;

        self.ops.zero_f32(env, &mut sc.dh_loop_b, ed)?;
        self.ops.extract_ego_concat_bwd_f32(env, &wk.dh_ego, &mut sc.dh_loop_b, &mut wk.dz_t, b, 1, D_MODEL)?;

        // Final norm bwd (masked by ego_mask -> wk.coda_dy[0..b]).
        let bf_slot = slot.ffn_bf16.as_ref().expect("missing coda FfnBf16Slot");
        {
            let cn = self.params.w_f32.slice(layout.coda_final_norm.range());
            let mut dcn = self.params.grad_f32.slice_mut(layout.coda_final_norm.range());
            self.ops.rmsnorm_bwd_256_add_resid_f32(
                env, kernels, &sc.dh_loop_b, &sc.h_coda_pre_norm, &cn, &sc.coda_inv_rms, None,
                Some(&sc.ego_mask), &mut wk.coda_dy, &mut wk.partials_a, &mut dcn, b,
            )?;
        }

        // 1. Post-FFN norm bwd -> wk.d_bf[0..b].
        {
            let wn4 = self.params.w_f32.slice(blk.norm_ffn_out.range());
            let mut dwn4 = self.params.grad_f32.slice_mut(blk.norm_ffn_out.range());
            if bf16_branch {
                let fd_bf = bf_slot.ffn_down_bf.as_ref().expect("missing coda ffn_down_bf");
                self.ops.rmsnorm_bwd_256_to_bf16_bf16_x(
                    env, kernels, &wk.coda_dy, fd_bf, &wn4, &slot.inv_rms_ffn_out, &mut wk.d_bf,
                    &mut wk.partials_a, &mut dwn4, b, b, 1.0,
                )?;
            } else {
                let fd_f32 = bf_slot.ffn_down_f32.as_ref().expect("missing coda ffn_down_f32");
                self.ops.rmsnorm_bwd_256_to_bf16_f32(
                    env, kernels, &wk.coda_dy, fd_f32, &wn4, &slot.inv_rms_ffn_out, &mut wk.d_bf,
                    &mut wk.partials_a, &mut dwn4, b, b, 1.0,
                )?;
            }
        }

        // 2. Ego fused gate+up SwiGLU backward.
        {
            let wd = self.params.w_bf16.slice(blk.w_down.range());
            env.gemm_bf16(false, false, b, D_FF, D_MODEL, 1.0, &wk.d_bf, &wd, 0.0, &mut wk.ff1_bf)?;
            let mut dwd = self.params.grad_f32.slice_mut(blk.w_down.range());
            env.gemm_bf16_to_f32(true, false, D_MODEL, D_FF, b, 1.0, &wk.d_bf, &bf_slot.swi_bf, 1.0, &mut dwd)?;
        }
        kernels.swiglu_bwd_paired_bf16(env, &wk.ff1_bf, &bf_slot.ffn_uv_bf, &mut wk.ff_duv_bf, b, D_FF)?;
        {
            let wgu = self.params.w_bf16.slice(blk.w_gate_up_range());
            env.gemm_bf16_to_f32(
                false, false, b, D_MODEL, 2 * D_FF, 1.0, &wk.ff_duv_bf, &wgu, 0.0, &mut wk.tmp1_f32,
            )?;
            let mut dwgu = self.params.grad_f32.slice_mut(blk.w_gate_up_range());
            env.gemm_bf16_to_f32(
                true, false, 2 * D_FF, D_MODEL, b, 1.0, &wk.ff_duv_bf, &bf_slot.hn2_bf, 1.0, &mut dwgu,
            )?;
        }

        // 3. Pre-FFN norm bwd + ego residual -> wk.dh_mid[0..b].
        {
            let wn3 = self.params.w_f32.slice(blk.norm_ffn_in.range());
            let mut dwn3 = self.params.grad_f32.slice_mut(blk.norm_ffn_in.range());
            self.ops.rmsnorm_bwd_256_add_resid_f32(
                env, kernels, &wk.tmp1_f32, &slot.h_mid, &wn3, &slot.inv_rms_ffn_in,
                Some(&wk.coda_dy), Some(&sc.ego_mask), &mut wk.dh_mid, &mut wk.partials_a, &mut dwn3, b,
            )?;
        }

        // 4. Post-Attn norm bwd -> wk.d_bf[0..b].
        {
            let wn2 = self.params.w_f32.slice(blk.norm_attn_out.range());
            let mut dwn2 = self.params.grad_f32.slice_mut(blk.norm_attn_out.range());
            if bf16_branch {
                let op_bf = slot.o_proj_bf.as_ref().expect("missing coda o_proj_bf");
                self.ops.rmsnorm_bwd_256_to_bf16_bf16_x(
                    env, kernels, &wk.dh_mid, op_bf, &wn2, &slot.inv_rms_attn_out, &mut wk.d_bf,
                    &mut wk.partials_a, &mut dwn2, b, b, 1.0,
                )?;
            } else {
                let op_f32 = slot.o_proj.as_ref().expect("missing coda o_proj");
                self.ops.rmsnorm_bwd_256_to_bf16_f32(
                    env, kernels, &wk.dh_mid, op_f32, &wn2, &slot.inv_rms_attn_out, &mut wk.d_bf,
                    &mut wk.partials_a, &mut dwn2, b, b, 1.0,
                )?;
            }
        }

        // 5. O-proj backward directly to BF16 in wk.ff1_bf[0..ed].
        {
            let wo = self.params.w_bf16.slice(blk.w_o.range());
            {
                let mut do_bf = wk.ff1_bf.slice_mut(0..ed);
                env.gemm_bf16(false, false, b, D_MODEL, D_MODEL, 1.0, &wk.d_bf, &wo, 0.0, &mut do_bf)?;
            }
            let mut dwo = self.params.grad_f32.slice_mut(blk.w_o.range());
            env.gemm_bf16_to_f32(true, false, D_MODEL, D_MODEL, b, 1.0, &wk.d_bf, &slot.o_bf, 1.0, &mut dwo)?;
        }

        let scale = 1.0 / (D_H as f32).sqrt();
        if sc.coda_absorbed_executed {
            {
                let wv = self.params.w_bf16.slice(blk.w_v.range());
                for g in 0..2usize {
                    let do_sl = wk.ff1_bf.slice((g * D_H)..);
                    let mut dmx_sl = wk.coda_d_mixed_bf.slice_mut((g * D_MODEL)..);
                    env.gemm_strided_batched_bf16_ld(
                        H_KV, false, false, b, D_MODEL, D_H, 1.0,
                        &do_sl, D_MODEL, 2 * D_H,
                        &wv, D_MODEL, D_H * D_MODEL,
                        0.0,
                        &mut dmx_sl, H_Q * D_MODEL, 2 * D_MODEL,
                    )?;
                }
            }
            kernels.entity_xattn_ego_absorbed_bwd_bf16_ragged(
                env,
                &sc.coda_q_abs_bf,
                &slot.xn1_bf,
                &slot.lse,
                &wk.coda_d_mixed_bf,
                &sc.compact.sample_offsets,
                &sc.ego_mask,
                &mut wk.coda_d_q_abs_bf,
                &mut wk.tmp1_f32,
                b,
                n_valid,
                rows_pad,
                scale,
            )?;
            let wk_w = self.params.w_bf16.slice(blk.w_k.range());
            for g in 0..2usize {
                let dqa_sl = wk.coda_d_q_abs_bf.slice((g * D_MODEL)..);
                let mut dq_sl = wk.dq_bf.slice_mut((g * D_H)..);
                env.gemm_strided_batched_bf16_ld(
                    H_KV, false, true, b, D_H, D_MODEL, 1.0,
                    &dqa_sl, H_Q * D_MODEL, 2 * D_MODEL,
                    &wk_w, D_MODEL, D_H * D_MODEL,
                    0.0,
                    &mut dq_sl, D_MODEL, 2 * D_H,
                )?;
                let q_sl = slot.q_bf.slice((g * D_H)..);
                {
                    let mut dwk = self.params.grad_f32.slice_mut(blk.w_k.range());
                    env.gemm_strided_batched_bf16_to_f32_ld(
                        H_KV, true, false, D_H, D_MODEL, b, 1.0,
                        &q_sl, D_MODEL, 2 * D_H,
                        &dqa_sl, H_Q * D_MODEL, 2 * D_MODEL,
                        1.0,
                        &mut dwk, D_MODEL, D_H * D_MODEL,
                    )?;
                }
                let do_sl = wk.ff1_bf.slice((g * D_H)..);
                let mx_sl = sc.coda_mixed_bf.slice((g * D_MODEL)..);
                {
                    let mut dwv = self.params.grad_f32.slice_mut(blk.w_v.range());
                    env.gemm_strided_batched_bf16_to_f32_ld(
                        H_KV, true, false, D_H, D_MODEL, b, 1.0,
                        &do_sl, D_MODEL, 2 * D_H,
                        &mx_sl, H_Q * D_MODEL, 2 * D_MODEL,
                        1.0,
                        &mut dwv, D_MODEL, D_H * D_MODEL,
                    )?;
                }
            }
        } else {
            let k_bf = slot.k_bf.as_ref().expect("missing coda k_bf");
            let v_bf = slot.v_bf.as_ref().expect("missing coda v_bf");
            let do_bf = wk.ff1_bf.slice(0..ed);
            kernels.entity_xattn_ego_bwd_bf16_ragged(
                env,
                &slot.q_bf,
                k_bf,
                v_bf,
                &slot.lse,
                &do_bf,
                &sc.compact.sample_offsets,
                &sc.ego_mask,
                &mut wk.dq_bf,
                &mut wk.dk_bf,
                &mut wk.dv_bf,
                b,
                H_Q,
                H_KV,
                n_valid,
                rows_pad,
                scale,
            )?;
            let wk_w = self.params.w_bf16.slice(blk.w_k.range());
            let wv = self.params.w_bf16.slice(blk.w_v.range());
            env.gemm_bf16_to_f32(false, false, rows_pad, D_MODEL, D_KV, 1.0, &wk.dk_bf, &wk_w, 0.0, &mut wk.tmp1_f32)?;
            env.gemm_bf16_to_f32(false, false, rows_pad, D_MODEL, D_KV, 1.0, &wk.dv_bf, &wv, 1.0, &mut wk.tmp1_f32)?;
            {
                let mut dwk = self.params.grad_f32.slice_mut(blk.w_k.range());
                env.gemm_bf16_to_f32(true, false, D_KV, D_MODEL, rows_pad, 1.0, &wk.dk_bf, &slot.xn1_bf, 1.0, &mut dwk)?;
            }
            {
                let mut dwv = self.params.grad_f32.slice_mut(blk.w_v.range());
                env.gemm_bf16_to_f32(true, false, D_KV, D_MODEL, rows_pad, 1.0, &wk.dv_bf, &slot.xn1_bf, 1.0, &mut dwv)?;
            }
        }

        // Ego Q projection backward + scatter-add into compact wk.tmp1_f32.
        {
            let wq = self.params.w_bf16.slice(blk.w_q.range());
            env.gemm_bf16_to_f32(false, false, b, D_MODEL, D_MODEL, 1.0, &wk.dq_bf, &wq, 0.0, &mut wk.coda_dq_x_f32)?;
            self.ops.scatter_add_ego_compact_f32(
                env, &wk.coda_dq_x_f32, &sc.compact.ego_compact_idx, &mut wk.tmp1_f32, b,
            )?;
            let mut dwq = self.params.grad_f32.slice_mut(blk.w_q.range());
            env.gemm_bf16_to_f32(
                true, false, D_MODEL, D_MODEL, b, 1.0, &wk.dq_bf, &sc.coda_xn1_ego_bf, 1.0, &mut dwq,
            )?;
        }

        // 6. Coda Pre-Attn norm bwd + fused ego residual add -> sc.dh_loop_a[0..n_valid].
        {
            let wn1 = self.params.w_f32.slice(blk.norm_attn_in.range());
            let mut dwn1 = self.params.grad_f32.slice_mut(blk.norm_attn_in.range());
            self.ops.rmsnorm_bwd_256_add_ego_resid_f32(
                env,
                kernels,
                &wk.tmp1_f32,
                &slot.x_in,
                &wn1,
                &slot.inv_rms_attn_in,
                &wk.dh_mid,
                &sc.compact.compact_to_sample,
                &sc.compact.ego_compact_idx,
                &mut sc.dh_loop_a,
                &mut wk.partials_a,
                &mut dwn1,
                n_valid,
            )
        }
    }

    pub(super) fn forward_train_scratch_fast(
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
        sc.ensure_ready(env)?;
        let bf16_br = sc.bf16_branch;
        let f16_mode = sc.ffn_f16_mode;
        if f16_mode != FfnF16Mode::Off {
            let fw = sc.wk.ffn_f16.as_mut().expect("missing FfnF16Work");
            let blks = [
                &self.params.layout.prelude[0],
                &self.params.layout.prelude[1],
                &self.params.layout.loop_blocks[0],
                &self.params.layout.loop_blocks[1],
            ];
            let w_len = 3 * D_FF * D_MODEL;
            for (i, blk) in blks.iter().enumerate() {
                let src = self.params.w_f32.slice(blk.w_ffn_all_range());
                self.ops.f32_to_f16_sat_vec(env, &src, &mut fw.w_f16[i], w_len)?;
            }
            if !sc.coda_cross {
                let src = self.params.w_f32.slice(self.params.layout.coda.w_ffn_all_range());
                let dst = fw.w_f16_coda.as_mut().expect("missing coda w_f16");
                self.ops.f32_to_f16_sat_vec(env, &src, dst, w_len)?;
            }
        }
        let layout = &self.params.layout;
        sc.batch_size = b;
        sc.k_executed = k_run;
        sc.k_bar = k_run as f32;
        sc.bf16_branch_executed = bf16_br;
        sc.ffn_f16_executed = f16_mode;
        sc.coda_cross_executed = sc.coda_cross;
        sc.coda_absorbed_executed = sc.coda_absorbed;

        let (n_valid, rows_pad) = sc.compact.build(
            env,
            &self.ops,
            &input.valid_mask,
            &input.entity_types,
            &mut sc.ego_mask,
            b,
        )?;
        sc.n_valid = n_valid;
        sc.rows_pad = rows_pad;

        if n_valid == 0 {
            self.ops.pool_concat_cfc_in_ragged_f32(
                env, &sc.h_pre, &sc.compact.sample_offsets, &sc.compact.ego_compact_idx,
                &input.z_prev, &mut sc.uz, b,
            )?;
            self.linear_fwd(env, kernels, &sc.uz, layout.cfc_w, b, &mut sc.cfc_packed, 0.0, PrecisionMode::F32Strict)?;
            {
                let cb = self.params.w_f32.slice(layout.cfc_b.range());
                self.ops.add_bias_f32(env, &mut sc.cfc_packed, &cb, b, 4 * D_MODEL)?;
            }
            self.ops.split_cfc_4_f32(env, &sc.cfc_packed, &mut sc.raw_tau, &mut sc.f_gate, &mut sc.g1, &mut sc.g2, b, D_MODEL)?;
            kernels.cfc_step_fwd(env, &sc.raw_tau, &sc.f_gate, &sc.g1, &sc.g2, &input.dt_e, &mut sc.z_t, b, D_MODEL, CFC_TAU_MIN)?;
            self.ops.extract_ego_concat_compact_f32(env, None, &sc.compact.ego_compact_idx, &sc.z_t, &mut sc.h_ego, b)?;
        } else {
            // 1. Fused compact entity encode + type RMSNorm + prelude[0] pre-attn RMSNorm -> xn1_bf.
            {
                let w = self.params.w_f32.slice(layout.enc_w.range());
                let bias = self.params.w_f32.slice(layout.enc_b.range());
                let te = self.params.w_f32.slice(layout.type_embed.range());
                let wnt = self.params.w_f32.slice(layout.enc_norm.range());
                let wnp = self.params.w_f32.slice(layout.prelude[0].norm_attn_in.range());
                self.ops.fused_entity_encode_compact_fwd(
                    env,
                    &input.x_in,
                    &sc.compact.compact_to_orig,
                    &sc.compact.compact_types,
                    &w,
                    &bias,
                    &te,
                    &wnt,
                    &wnp,
                    Some(&mut sc.enc_pre_norm),
                    Some(&mut sc.enc_inv_rms),
                    &mut sc.prelude[0].x_in,
                    &mut sc.prelude[0].xn1_bf,
                    Some(&mut sc.prelude[0].inv_rms_attn_in),
                    n_valid,
                    rows_pad,
                    ENC_IN_DIM,
                    RMS_EPS,
                )?;
            }

            // 2. Prelude (2 blocks; fuse prelude[0] post-FFN with prelude[1] pre-attn!).
            {
                let wf0 = if f16_mode != FfnF16Mode::Off { sc.wk.ffn_f16.as_ref().map(|fw| &fw.w_f16[0]) } else { None };
                let wf1 = if f16_mode != FfnF16Mode::Off { sc.wk.ffn_f16.as_ref().map(|fw| &fw.w_f16[1]) } else { None };
                let (p0, p1) = sc.prelude.split_at_mut(1);
                let p1s = &mut p1[0];
                self.block_fwd_compact(
                    env,
                    kernels,
                    &sc.compact,
                    &layout.prelude[0],
                    None,
                    &mut p0[0],
                    &mut p1s.x_in,
                    true,
                    Some((layout.prelude[1].norm_attn_in, &mut p1s.xn1_bf, &mut p1s.inv_rms_attn_in)),
                    b,
                    n_valid,
                    rows_pad,
                    1.0,
                    bf16_br,
                    wf0,
                )?;
                self.block_fwd_compact(
                    env,
                    kernels,
                    &sc.compact,
                    &layout.prelude[1],
                    None,
                    p1s,
                    &mut sc.h_pre,
                    true,
                    None,
                    b,
                    n_valid,
                    rows_pad,
                    1.0,
                    bf16_br,
                    wf1,
                )?;
            }

            // 3. CfC Continuous-Time Temporal Cell + compact broadcast into loop_slots[0].h_before.
            self.ops.pool_concat_cfc_in_ragged_f32(
                env, &sc.h_pre, &sc.compact.sample_offsets, &sc.compact.ego_compact_idx,
                &input.z_prev, &mut sc.uz, b,
            )?;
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
            self.ops.broadcast_add_compact_f32(
                env, &sc.h_pre, &sc.z_proj, &sc.compact.compact_to_sample, &mut sc.loop_slots[0].h_before, n_valid,
            )?;

            // 4. Recurrent Looped Core (zero m_prev copies, fused block boundaries, merged LoRA!).
            let loop_scale = 1.0 / (k_run as f32).sqrt();
            for k in 0..k_run {
                let (left, right) = sc.loop_slots.split_at_mut(k + 1);
                let slot = &mut left[k];
                {
                    let rg1 = self.params.w_f32.slice(layout.inkling_g1[k].range());
                    let rg2 = self.params.w_f32.slice(layout.inkling_g2[k].range());
                    let wn0 = self.params.w_f32.slice(layout.loop_blocks[0].norm_attn_in.range());
                    self.ops.fused_inkling_to_norm_bf16_compact(
                        env,
                        &slot.h_before,
                        &sc.h_pre,
                        &rg1,
                        &rg2,
                        &wn0,
                        &mut slot.block0.x_in,
                        &mut slot.block0.xn1_bf,
                        Some(&mut slot.block0.inv_rms_attn_in),
                        n_valid,
                        rows_pad,
                        k > 0,
                        RMS_EPS,
                    )?;
                }
                let wf2 = if f16_mode != FfnF16Mode::Off { sc.wk.ffn_f16.as_ref().map(|fw| &fw.w_f16[2]) } else { None };
                let wf3 = if f16_mode != FfnF16Mode::Off { sc.wk.ffn_f16.as_ref().map(|fw| &fw.w_f16[3]) } else { None };
                self.block_fwd_compact(
                    env,
                    kernels,
                    &sc.compact,
                    &layout.loop_blocks[0],
                    Some((&layout.lora[k][0], &mut slot.w_eff_b0)),
                    &mut slot.block0,
                    &mut slot.block1.x_in,
                    true,
                    Some((
                        layout.loop_blocks[1].norm_attn_in,
                        &mut slot.block1.xn1_bf,
                        &mut slot.block1.inv_rms_attn_in,
                    )),
                    b,
                    n_valid,
                    rows_pad,
                    loop_scale,
                    bf16_br,
                    wf2,
                )?;
                self.block_fwd_compact(
                    env,
                    kernels,
                    &sc.compact,
                    &layout.loop_blocks[1],
                    Some((&layout.lora[k][1], &mut slot.w_eff_b1)),
                    &mut slot.block1,
                    &mut slot.h_raw,
                    true,
                    Some((layout.glm_norm, &mut slot.h_raw_norm_bf, &mut slot.glm_inv_rms)),
                    b,
                    n_valid,
                    rows_pad,
                    loop_scale,
                    bf16_br,
                    wf3,
                )?;
                let gw = self.params.w_bf16.slice(layout.glm_w.range());
                let gb = self.params.w_f32.slice(layout.glm_b.range());
                if bf16_br {
                    let gl_bf = slot.gate_logit_bf.as_mut().expect("missing gate_logit_bf");
                    env.gemm_bf16(false, true, rows_pad, D_MODEL, D_MODEL, 1.0, &slot.h_raw_norm_bf, &gw, 0.0, gl_bf)?;
                    if k + 1 < k_run {
                        let next_slot = &mut right[0];
                        self.ops.fused_glm_write_bias_compact_bf16_fwd::<_, _, _, _, cudarc::driver::CudaView<'_, f32>, _>(
                            env, &slot.h_before, &slot.h_raw, gl_bf, &gb, None,
                            &mut next_slot.h_before, None, None,
                            n_valid, rows_pad, GLM_WRITE_GATE_BIAS, RMS_EPS,
                        )?;
                    } else {
                        let wnc = self.params.w_f32.slice(layout.coda.norm_attn_in.range());
                        self.ops.fused_glm_write_bias_compact_bf16_fwd(
                            env, &slot.h_before, &slot.h_raw, gl_bf, &gb, Some(&wnc),
                            &mut sc.coda.x_in, Some(&mut sc.coda.xn1_bf), Some(&mut sc.coda.inv_rms_attn_in),
                            n_valid, rows_pad, GLM_WRITE_GATE_BIAS, RMS_EPS,
                        )?;
                    }
                } else {
                    let gl_f32 = slot.gate_logit.as_mut().expect("missing gate_logit");
                    env.gemm_bf16_to_f32(
                        false, true, rows_pad, D_MODEL, D_MODEL, 1.0, &slot.h_raw_norm_bf, &gw, 0.0, gl_f32,
                    )?;
                    if k + 1 < k_run {
                        let next_slot = &mut right[0];
                        self.ops.fused_glm_write_bias_compact_fwd::<_, _, _, _, cudarc::driver::CudaView<'_, f32>, _>(
                            env, &slot.h_before, &slot.h_raw, gl_f32, &gb, None,
                            &mut next_slot.h_before, None, None,
                            n_valid, rows_pad, GLM_WRITE_GATE_BIAS, RMS_EPS,
                        )?;
                    } else {
                        let wnc = self.params.w_f32.slice(layout.coda.norm_attn_in.range());
                        self.ops.fused_glm_write_bias_compact_fwd(
                            env, &slot.h_before, &slot.h_raw, gl_f32, &gb, Some(&wnc),
                            &mut sc.coda.x_in, Some(&mut sc.coda.xn1_bf), Some(&mut sc.coda.inv_rms_attn_in),
                            n_valid, rows_pad, GLM_WRITE_GATE_BIAS, RMS_EPS,
                        )?;
                    }
                }
            }

            // 5. Coda + Final Norm + h_ego.
            if sc.coda_cross {
                self.coda_ego_fwd_compact(env, kernels, sc, b, rows_pad, bf16_br)?;
            } else {
                let wf4 = if f16_mode != FfnF16Mode::Off { sc.wk.ffn_f16.as_ref().map(|fw| fw.block_w(4)) } else { None };
                self.block_fwd_compact(
                    env, kernels, &sc.compact, &layout.coda, None, &mut sc.coda,
                    &mut sc.h_coda_pre_norm, true, None, b, n_valid, rows_pad, 1.0, bf16_br, wf4,
                )?;
                {
                    let cn = self.params.w_f32.slice(layout.coda_final_norm.range());
                    kernels.rmsnorm_fwd(
                        env, &sc.h_coda_pre_norm, &cn, &mut sc.h_out, &mut sc.coda_inv_rms,
                        n_valid, D_MODEL, RMS_EPS,
                    )?;
                }
                self.ops.extract_ego_concat_compact_f32(
                    env, Some(&sc.h_out), &sc.compact.ego_compact_idx, &sc.z_t, &mut sc.h_ego, b,
                )?;
            }
        }

        // 6. Specialized FP32 MLP Heads.
        self.mlp_head_infer_f32_into(env, &self.params.w_f32, &sc.h_ego, &layout.actor_h, b, &mut sc.actor_h.hid_pre, &mut sc.actor_h.hid, &mut sc.actor_h.out)?;
        self.mlp_head_infer_f32_into(env, &self.params.w_f32, &sc.h_ego, &layout.actor_g, b, &mut sc.actor_g.hid_pre, &mut sc.actor_g.hid, &mut sc.actor_g.out)?;
        self.mlp_head_infer_f32_into(env, &self.params.w_f32, &sc.h_ego, &layout.critic_proxy, b, &mut sc.critic_proxy.hid_pre, &mut sc.critic_proxy.hid, &mut sc.critic_proxy.out)?;
        self.mlp_head_infer_f32_into(env, &self.params.w_f32, &sc.h_ego, &layout.critic_canon, b, &mut sc.critic_canon.hid_pre, &mut sc.critic_canon.hid, &mut sc.critic_canon.out)?;
        self.mlp_head_infer_f32_into(env, &self.params.w_f32, &sc.h_ego, &layout.veto_ponder, b, &mut sc.veto_ponder.hid_pre, &mut sc.veto_ponder.hid, &mut sc.veto_ponder.out)?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn backward_train_scratch_fast(
        &mut self,
        env: &CudaEnv,
        kernels: &KernelBank,
        input: &BrainInputBatch,
        sc: &mut TrainScratch,
        grads: &super::BrainHeadGradients<'_>,
        include_wm_extra: bool,
    ) -> Result<()> {
        let b = sc.batch_size;
        let n_valid = sc.n_valid;
        let rows_pad = sc.rows_pad;
        let bf16_br = sc.bf16_branch_executed;
        let f16_mode = sc.ffn_f16_executed;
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

        // 6. Specialized Heads Backward.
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

        self.ops.zero_f32(env, &mut sc.wk.dz_t, b * D_MODEL)?;
        if let Some(dz_extra) = grads.d_z_t_extra {
            self.ops.add_inplace_f32(env, &mut sc.wk.dz_t, dz_extra, 1.0, b * D_MODEL)?;
        }

        if n_valid == 0 {
            self.ops.extract_ego_concat_compact_bwd_f32(
                env, &sc.wk.dh_ego, &sc.compact.ego_compact_idx, None, &mut sc.wk.dz_t, b,
            )?;
            kernels.cfc_step_bwd(
                env, &sc.wk.dz_t, &sc.raw_tau, &sc.f_gate, &sc.g1, &sc.g2, &input.dt_e,
                &mut sc.wk.d_raw_tau, &mut sc.wk.d_f_gate, &mut sc.wk.d_g1, &mut sc.wk.d_g2,
                b, D_MODEL, CFC_TAU_MIN,
            )?;
            self.ops.merge_cfc_4_bwd_f32(
                env, &sc.wk.d_raw_tau, &sc.wk.d_f_gate, &sc.wk.d_g1, &sc.wk.d_g2,
                &sc.g1, &sc.g2, &mut sc.wk.d_cfc_packed, b, D_MODEL,
            )?;
            {
                let mut dcb = self.params.grad_f32.slice_mut(layout.cfc_b.range());
                self.ops.bias_bwd_f32(env, &sc.wk.d_cfc_packed, &mut dcb, b, 4 * D_MODEL)?;
            }
            self.linear_bwd(env, kernels, &sc.wk.d_cfc_packed, &sc.uz, layout.cfc_w, b, &mut sc.wk.duz, 0.0, PrecisionMode::F32Strict)?;
            self.ops.pool_concat_cfc_in_bwd_ragged_f32(
                env, &sc.wk.duz, &sc.compact.sample_offsets, &sc.compact.ego_compact_idx,
                &mut sc.dh_pre_acc, &mut sc.wk.dz_prev, b,
            )?;
            return Ok(());
        }

        // 5. Coda Backward -> sc.dh_loop_a[0..n_valid].
        if sc.coda_cross_executed {
            self.coda_ego_bwd_compact(env, kernels, &layout, sc, b, n_valid, rows_pad, bf16_br)?;
        } else {
            self.ops.zero_f32(env, &mut sc.dh_loop_a, n_valid * D_MODEL)?;
            self.ops.extract_ego_concat_compact_bwd_f32(
                env, &sc.wk.dh_ego, &sc.compact.ego_compact_idx, Some(&mut sc.dh_loop_a), &mut sc.wk.dz_t, b,
            )?;
            {
                let cn = self.params.w_f32.slice(layout.coda_final_norm.range());
                let mut dcn = self.params.grad_f32.slice_mut(layout.coda_final_norm.range());
                self.ops.rmsnorm_bwd_256_add_resid_f32(
                    env, kernels, &sc.dh_loop_a, &sc.h_coda_pre_norm, &cn, &sc.coda_inv_rms,
                    None, None, &mut sc.dh_loop_b, &mut sc.wk.partials_a, &mut dcn, n_valid,
                )?;
            }
            self.block_bwd_compact(
                env, kernels, &sc.compact, &sc.dh_loop_b, &layout.coda, None, &sc.coda,
                &mut sc.wk, &mut sc.dh_loop_a, b, n_valid, rows_pad, 1.0, bf16_br, f16_mode, 4,
            )?;
        }

        // 4. Recurrent Looped Core Exact Full BPTT (zero dm_curr/dm_next, fused GLM & Inkling!).
        let loop_scale = 1.0 / sc.k_bar.max(1.0).sqrt();
        for k in (0..sc.k_executed).rev() {
            let pass = &sc.loop_slots[k];
            {
                let gb = self.params.w_f32.slice(layout.glm_b.range());
                let mut dgb = self.params.grad_f32.slice_mut(layout.glm_b.range());
                if bf16_br {
                    let gl_bf = pass.gate_logit_bf.as_ref().expect("missing gate_logit_bf");
                    self.ops.fused_glm_write_bias_bwd_256_bf16_to_bf16(
                        env, kernels, &sc.dh_loop_a, &pass.h_before, &pass.h_raw, gl_bf, &gb,
                        &mut sc.wk.dh_from_glm, &mut sc.wk.dh_raw, &mut sc.wk.d_bf,
                        &mut sc.wk.partials_a, &mut dgb, n_valid, rows_pad, GLM_WRITE_GATE_BIAS,
                    )?;
                } else {
                    let gl_f32 = pass.gate_logit.as_ref().expect("missing gate_logit");
                    self.ops.fused_glm_write_bias_bwd_256_to_bf16(
                        env, kernels, &sc.dh_loop_a, &pass.h_before, &pass.h_raw, gl_f32, &gb,
                        &mut sc.wk.dh_from_glm, &mut sc.wk.dh_raw, &mut sc.wk.d_bf,
                        &mut sc.wk.partials_a, &mut dgb, n_valid, rows_pad, GLM_WRITE_GATE_BIAS,
                    )?;
                }
            }
            {
                let gw = self.params.w_bf16.slice(layout.glm_w.range());
                env.gemm_bf16_to_f32(
                    false, false, rows_pad, D_MODEL, D_MODEL, 1.0, &sc.wk.d_bf, &gw, 0.0, &mut sc.wk.tmp1_f32,
                )?;
                let mut dgw = self.params.grad_f32.slice_mut(layout.glm_w.range());
                env.gemm_bf16_to_f32(
                    true, false, D_MODEL, D_MODEL, rows_pad, 1.0, &sc.wk.d_bf, &pass.h_raw_norm_bf, 1.0, &mut dgw,
                )?;
            }
            {
                let gn = self.params.w_f32.slice(layout.glm_norm.range());
                let mut dgn = self.params.grad_f32.slice_mut(layout.glm_norm.range());
                self.ops.rmsnorm_bwd_256_add_resid_f32(
                    env, kernels, &sc.wk.tmp1_f32, &pass.h_raw, &gn, &pass.glm_inv_rms,
                    Some(&sc.wk.dh_raw), None, &mut sc.dh_loop_b, &mut sc.wk.partials_a, &mut dgn, n_valid,
                )?;
            }

            self.block_bwd_compact(
                env, kernels, &sc.compact, &sc.dh_loop_b, &layout.loop_blocks[1],
                Some((&layout.lora[k][1], &pass.w_eff_b1)), &pass.block1,
                &mut sc.wk, &mut sc.dh_loop_a, b, n_valid, rows_pad, loop_scale, bf16_br, f16_mode, 3,
            )?;
            self.block_bwd_compact(
                env, kernels, &sc.compact, &sc.dh_loop_a, &layout.loop_blocks[0],
                Some((&layout.lora[k][0], &pass.w_eff_b0)), &pass.block0,
                &mut sc.wk, &mut sc.dh_loop_b, b, n_valid, rows_pad, loop_scale, bf16_br, f16_mode, 2,
            )?;

            {
                let rg1 = self.params.w_f32.slice(layout.inkling_g1[k].range());
                let rg2 = self.params.w_f32.slice(layout.inkling_g2[k].range());
                let ops = &self.ops;
                with_two_mut(
                    &mut self.params.grad_f32,
                    layout.inkling_g1[k].range(),
                    layout.inkling_g2[k].range(),
                    |mut dg1, mut dg2| {
                        ops.fused_inkling_bwd_256(
                            env,
                            kernels,
                            &sc.dh_loop_b,
                            &sc.wk.dh_from_glm,
                            &sc.h_pre,
                            &pass.h_before,
                            &rg1,
                            &rg2,
                            &mut sc.dh_loop_a,
                            &mut sc.dh_pre_acc,
                            &mut sc.wk.partials_a,
                            &mut sc.wk.partials_b,
                            &mut dg1,
                            &mut dg2,
                            n_valid,
                            k > 0,
                            k + 1 == sc.k_executed,
                        )
                    },
                )?;
            }
        }

        // 3. Memory Cross-Inject & CfC Backward (folds dh_pre_acc += dh_loop_a!).
        self.ops.broadcast_add_bwd_dz_ragged_f32(
            env, &sc.dh_loop_a, &sc.compact.sample_offsets, &mut sc.wk.dz_proj, Some(&mut sc.dh_pre_acc), b,
        )?;
        {
            let mut dzb = self.params.grad_f32.slice_mut(layout.z_inject_b.range());
            self.ops.bias_bwd_f32(env, &sc.wk.dz_proj, &mut dzb, b, D_MODEL)?;
        }
        self.linear_bwd(env, kernels, &sc.wk.dz_proj, &sc.z_t, layout.z_inject_w, b, &mut sc.wk.dz_t, 1.0, PrecisionMode::F32Strict)?;
        kernels.cfc_step_bwd(
            env, &sc.wk.dz_t, &sc.raw_tau, &sc.f_gate, &sc.g1, &sc.g2, &input.dt_e,
            &mut sc.wk.d_raw_tau, &mut sc.wk.d_f_gate, &mut sc.wk.d_g1, &mut sc.wk.d_g2,
            b, D_MODEL, CFC_TAU_MIN,
        )?;
        self.ops.merge_cfc_4_bwd_f32(
            env, &sc.wk.d_raw_tau, &sc.wk.d_f_gate, &sc.wk.d_g1, &sc.wk.d_g2,
            &sc.g1, &sc.g2, &mut sc.wk.d_cfc_packed, b, D_MODEL,
        )?;
        {
            let mut dcb = self.params.grad_f32.slice_mut(layout.cfc_b.range());
            self.ops.bias_bwd_f32(env, &sc.wk.d_cfc_packed, &mut dcb, b, 4 * D_MODEL)?;
        }
        self.linear_bwd(env, kernels, &sc.wk.d_cfc_packed, &sc.uz, layout.cfc_w, b, &mut sc.wk.duz, 0.0, PrecisionMode::F32Strict)?;
        self.ops.pool_concat_cfc_in_bwd_ragged_f32(
            env, &sc.wk.duz, &sc.compact.sample_offsets, &sc.compact.ego_compact_idx,
            &mut sc.dh_pre_acc, &mut sc.wk.dz_prev, b,
        )?;

        // 2. Prelude Backward.
        self.block_bwd_compact(
            env, kernels, &sc.compact, &sc.dh_pre_acc, &layout.prelude[1], None, &sc.prelude[1],
            &mut sc.wk, &mut sc.dh_loop_b, b, n_valid, rows_pad, 1.0, bf16_br, f16_mode, 1,
        )?;
        self.block_bwd_compact(
            env, kernels, &sc.compact, &sc.dh_loop_b, &layout.prelude[0], None, &sc.prelude[0],
            &mut sc.wk, &mut sc.dh_loop_a, b, n_valid, rows_pad, 1.0, bf16_br, f16_mode, 0,
        )?;

        // 1. Bucketed Entity Encoder Backward (accumulates directly into grad_f32!).
        let type_offsets = sc.compact.type_offsets.as_ref().expect("missing type_offsets");
        let type_compact_idx = sc.compact.type_compact_idx.as_ref().expect("missing type_compact_idx");
        let type_orig_idx = sc.compact.type_orig_idx.as_ref().expect("missing type_orig_idx");
        {
            let wn = self.params.w_f32.slice(layout.enc_norm.range());
            let mut dwn = self.params.grad_f32.slice_mut(layout.enc_norm.range());
            self.ops.entity_type_rmsnorm_bwd_compact_bucketed_f32(
                env, &sc.dh_loop_a, &sc.enc_pre_norm, &sc.compact.compact_types, &wn,
                &sc.enc_inv_rms, type_offsets, type_compact_idx, &mut sc.dh_loop_b, &mut dwn, n_valid,
            )?;
        }
        {
            let ops = &self.ops;
            with_three_mut(
                &mut self.params.grad_f32,
                layout.enc_w.range(),
                layout.enc_b.range(),
                layout.type_embed.range(),
                |mut dw, mut db, mut dte| {
                    ops.entity_encode_bwd_params_bucketed_f32(
                        env, &sc.dh_loop_b, &input.x_in, type_offsets, type_compact_idx, type_orig_idx,
                        &mut dw, &mut db, &mut dte, n_valid, ENC_IN_DIM,
                    )
                },
            )?;
        }
        Ok(())
    }
}
