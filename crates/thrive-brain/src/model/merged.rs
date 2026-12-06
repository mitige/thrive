//! [`MergedLoopWeights`]: pre-merged `W_base + B @ A` `LoRA` loop weights for fused BF16 inference.

use anyhow::Result;
use cudarc::driver::CudaSlice;
use thrive_cuda::CudaEnv;
use thrive_kernels::KernelBank;

use super::GpuBrain;
use crate::params::{D_KV, D_MODEL, K_MAX, LORA_RANK, ParamSlice, WeightSnapshot};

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

    /// Recompute `W_eff = bf16(W_base + B @ A)` in exact FP32 for passes `0..k_max_needed` (`<= K_MAX`).
    pub fn refresh_from_weights(
        &mut self,
        env: &CudaEnv,
        kernels: &KernelBank,
        layout: &crate::params::BrainLayout,
        w_f32: &CudaSlice<f32>,
        _w_bf16: &CudaSlice<half::bf16>,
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
                    let b_m = w_f32.slice(b_s.range());
                    let a_m = w_f32.slice(a_s.range());
                    env.gemm_f32_strict(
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

    /// Recompute `W_eff = bf16(W_base + B @ A)` using the exact same single-launch FP32 kernel as
    /// [`TrainScratch`] (`1` launch per layer instead of `12`, bit-identical `W_eff` for PPO).
    pub fn refresh_from_brain(
        &mut self,
        env: &CudaEnv,
        _kernels: &KernelBank,
        brain: &GpuBrain,
        k_max_needed: usize,
    ) -> Result<()> {
        let k_lim = k_max_needed.clamp(1, K_MAX);
        let layout = &brain.params.layout;
        let w = &brain.params.w_f32;
        for k in 0..k_lim {
            for layer in 0..2 {
                let blk = &layout.loop_blocks[layer];
                let l = &layout.lora[k][layer];
                let base = (k * 2 + layer) * Self::PER_BLOCK;
                let mut dst = self.buf_bf16.slice_mut(base..(base + Self::PER_BLOCK));
                brain.ops.lora_merge_layer_to_bf16(
                    env,
                    &w.slice(blk.w_q.range()),
                    &w.slice(l.q_a.range()),
                    &w.slice(l.q_b.range()),
                    &w.slice(blk.w_k.range()),
                    &w.slice(l.k_a.range()),
                    &w.slice(l.k_b.range()),
                    &w.slice(blk.w_v.range()),
                    &w.slice(l.v_a.range()),
                    &w.slice(l.v_b.range()),
                    &w.slice(blk.w_o.range()),
                    &w.slice(l.o_a.range()),
                    &w.slice(l.o_b.range()),
                    &mut dst,
                    LORA_RANK,
                )?;
            }
        }
        Ok(())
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
