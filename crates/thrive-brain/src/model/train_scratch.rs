//! Zero-allocation compacted mixed-precision full-BPTT training scratch workspace.
//!
//! All accumulated residual streams (`x_in`, `h_mid`, `h_pre`, `h_before`, `h_raw`,
//! `h_coda_pre_norm`, `h_out`) remain **strict IEEE FP32** (preventing the BF16 RN residual
//! accumulation drift retired in commit `768bb16`). Trunk SwiGLU FFNs default to SM 8.6 full-rate
//! `FP16`-accum (`CUBLAS_COMPUTE_16F`, 51.2 TFLOPS) with zero-sync exact power-of-two dynamic
//! gradient scaling (`THRIVE_FFN_DW_F32=1` keeps `CUBLAS_COMPUTE_32F` for `dW`; `THRIVE_FFN_BF16=1`
//! falls back to BF16 FFN with FP32 `ffn_down` branch outputs).

use super::compact_idx::{CompactIndex, W_EFF_LAYER_LEN, opt_slice_bytes, slice_bytes};
use super::*;

use crate::ops::COMPACT_BWD_RPB;
use crate::params::{
    ACTOR_OUT, CRITIC_BINS, D_FF, D_KV, H_EGO_DIM, H_Q, MlpHeadLayout, WORLD_AUX_DIM, WORLD_IN_DIM,
};

// =========================================================================
// Zero-Allocation High-Throughput Mixed-Precision Full-BPTT Training Scratch
// =========================================================================

/// Controls SM 8.6 full-rate `FP16`-accum (`CUBLAS_COMPUTE_16F`, 51.2 TFLOPS) for the SwiGLU FFN.
/// Attention (`Q/K/V/O`, FA-2, LoRA) remains BF16 and ALL residual streams remain strict IEEE FP32.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FfnF16Mode {
    /// Standard BF16 FFN (`CUBLAS_COMPUTE_32F`).
    Off,
    /// `FP16` with `CUBLAS_COMPUTE_16F` for FFN forward + backward `dX` (zero-sync pow2 scale);
    /// FFN `dW` keeps strict `CUBLAS_COMPUTE_32F`.
    FwdDx,
    /// `FP16` with `CUBLAS_COMPUTE_16F` for all 6 FFN GEMMs (`fwd`, `dX`, and `dW`, zero-sync pow2 scale).
    All,
}

/// FP16 SwiGLU FFN activation cache for one Transformer block.
pub struct FfnF16Slot {
    pub hn2_f16: CudaSlice<half::f16>,
    pub ffn_uv_f16: CudaSlice<half::f16>,
    pub swi_f16: CudaSlice<half::f16>,
    pub ffn_down_f16: CudaSlice<half::f16>,
}

impl FfnF16Slot {
    fn new(env: &CudaEnv, rows: usize) -> Result<Self> {
        Ok(Self {
            hn2_f16: env.alloc_f16_uninit(rows * D_MODEL)?,
            ffn_uv_f16: env.alloc_f16_uninit(rows * 2 * D_FF)?,
            swi_f16: env.alloc_f16_uninit(rows * D_FF)?,
            ffn_down_f16: env.alloc_f16_uninit(rows * D_MODEL)?,
        })
    }

    pub fn vram_bytes(&self) -> usize {
        slice_bytes(&self.hn2_f16)
            + slice_bytes(&self.ffn_uv_f16)
            + slice_bytes(&self.swi_f16)
            + slice_bytes(&self.ffn_down_f16)
    }
}

/// BF16 SwiGLU FFN activation cache (used on compact ego-coda `[B, ...]` and lazily on trunk
/// blocks when `FfnF16Mode::Off` / `THRIVE_FFN_BF16=1`).
pub struct FfnBf16Slot {
    pub hn2_bf: CudaSlice<half::bf16>,
    pub ffn_uv_bf: CudaSlice<half::bf16>,
    pub swi_bf: CudaSlice<half::bf16>,
    pub ffn_down_bf: Option<CudaSlice<half::bf16>>,
    pub ffn_down_f32: Option<CudaSlice<f32>>,
}

impl FfnBf16Slot {
    fn new(env: &CudaEnv, rows: usize, bf16_down: bool) -> Result<Self> {
        let (ffn_down_bf, ffn_down_f32) = if bf16_down {
            (Some(env.alloc_bf16_uninit(rows * D_MODEL)?), None)
        } else {
            (None, Some(env.alloc_uninit_f32(rows * D_MODEL)?))
        };
        Ok(Self {
            hn2_bf: env.alloc_bf16_uninit(rows * D_MODEL)?,
            ffn_uv_bf: env.alloc_bf16_uninit(rows * 2 * D_FF)?,
            swi_bf: env.alloc_bf16_uninit(rows * D_FF)?,
            ffn_down_bf,
            ffn_down_f32,
        })
    }

    fn ensure_down(&mut self, env: &CudaEnv, rows: usize, bf16_down: bool) -> Result<()> {
        let need = rows * D_MODEL;
        if bf16_down {
            if self.ffn_down_bf.as_ref().is_none_or(|b| b.len() < need) {
                self.ffn_down_bf = Some(env.alloc_bf16_uninit(need)?);
            }
        } else if self.ffn_down_f32.as_ref().is_none_or(|b| b.len() < need) {
            self.ffn_down_f32 = Some(env.alloc_uninit_f32(need)?);
        }
        Ok(())
    }

    pub fn vram_bytes(&self) -> usize {
        slice_bytes(&self.hn2_bf)
            + slice_bytes(&self.ffn_uv_bf)
            + slice_bytes(&self.swi_bf)
            + opt_slice_bytes(&self.ffn_down_bf)
            + opt_slice_bytes(&self.ffn_down_f32)
    }
}

/// Shared SM 8.6 FP16 FFN weights & backward work scratch.
pub struct FfnF16Work {
    /// Packed `[w_gate; w_up; w_down]` (`3 * D_FF * D_MODEL`) for `[pre0, pre1, loop0, loop1]`.
    pub w_f16: [CudaSlice<half::f16>; 4],
    /// Optional packed FFN weights for `coda` (allocated only when `!coda_cross`).
    pub w_f16_coda: Option<CudaSlice<half::f16>>,
    pub d_f16: CudaSlice<half::f16>,
    pub tmp_f16: CudaSlice<half::f16>,
    pub ff1_f16: CudaSlice<half::f16>,
    pub ff_duv_f16: CudaSlice<half::f16>,
    pub dw_tmp_f32: Option<CudaSlice<f32>>,
    pub dw_tmp_f16: Option<CudaSlice<half::f16>>,
    pub block_max: CudaSlice<f32>,
    pub scale_pair: CudaSlice<f32>,
}

impl FfnF16Work {
    fn new(env: &CudaEnv, max_batch: usize, mode: FfnF16Mode, need_coda: bool) -> Result<Self> {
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
            d_f16: env.alloc_f16_uninit(rows * D_MODEL)?,
            tmp_f16: env.alloc_f16_uninit(rows * D_MODEL)?,
            ff1_f16: env.alloc_f16_uninit(rows * D_FF)?,
            ff_duv_f16: env.alloc_f16_uninit(rows * 2 * D_FF)?,
            dw_tmp_f32: if mode == FfnF16Mode::FwdDx {
                Some(env.alloc_uninit_f32(2 * D_FF * D_MODEL)?)
            } else {
                None
            },
            dw_tmp_f16: if mode == FfnF16Mode::All {
                Some(env.alloc_f16_uninit(2 * D_FF * D_MODEL)?)
            } else {
                None
            },
            block_max: env.alloc_uninit_f32(128)?,
            scale_pair: env.alloc_uninit_f32(2)?,
        })
    }

    fn ensure(&mut self, env: &CudaEnv, mode: FfnF16Mode, need_coda: bool) -> Result<()> {
        if need_coda && self.w_f16_coda.is_none() {
            self.w_f16_coda = Some(env.alloc_f16_uninit(3 * D_FF * D_MODEL)?);
        }
        match mode {
            FfnF16Mode::All if self.dw_tmp_f16.is_none() => {
                self.dw_tmp_f16 = Some(env.alloc_f16_uninit(2 * D_FF * D_MODEL)?);
            }
            FfnF16Mode::FwdDx if self.dw_tmp_f32.is_none() => {
                self.dw_tmp_f32 = Some(env.alloc_uninit_f32(2 * D_FF * D_MODEL)?);
            }
            _ => {}
        }
        Ok(())
    }

    #[inline]
    pub fn block_w(&self, idx: usize) -> &CudaSlice<half::f16> {
        if idx < 4 {
            &self.w_f16[idx]
        } else {
            self.w_f16_coda
                .as_ref()
                .expect("missing coda w_f16 (ensure_ready not called)")
        }
    }

    pub fn vram_bytes(&self) -> usize {
        self.w_f16.iter().map(slice_bytes).sum::<usize>()
            + opt_slice_bytes(&self.w_f16_coda)
            + slice_bytes(&self.d_f16)
            + slice_bytes(&self.tmp_f16)
            + slice_bytes(&self.ff1_f16)
            + slice_bytes(&self.ff_duv_f16)
            + opt_slice_bytes(&self.dw_tmp_f32)
            + opt_slice_bytes(&self.dw_tmp_f16)
            + slice_bytes(&self.block_max)
            + slice_bytes(&self.scale_pair)
    }
}

/// Pre-allocated activation cache for one Transformer block during mixed-precision full-BPTT.
pub struct TrainBlockSlot {
    pub x_in: CudaSlice<f32>,
    pub xn1_bf: CudaSlice<half::bf16>,
    pub inv_rms_attn_in: CudaSlice<f32>,
    pub q_bf: CudaSlice<half::bf16>,
    pub k_bf: Option<CudaSlice<half::bf16>>,
    pub v_bf: Option<CudaSlice<half::bf16>>,
    pub o_bf: CudaSlice<half::bf16>,
    /// Attention LSE (self-attn) or softmax weights `probs[B, H_q, N_TOKENS]` (ego cross-attn).
    pub lse: CudaSlice<f32>,
    pub o_proj: Option<CudaSlice<f32>>,
    pub o_proj_bf: Option<CudaSlice<half::bf16>>,
    pub inv_rms_attn_out: CudaSlice<f32>,
    pub h_mid: CudaSlice<f32>,
    pub inv_rms_ffn_in: CudaSlice<f32>,
    pub ffn_f16: Option<FfnF16Slot>,
    pub ffn_bf16: Option<FfnBf16Slot>,
    pub inv_rms_ffn_out: CudaSlice<f32>,
}

impl TrainBlockSlot {
    fn new(
        env: &CudaEnv,
        max_batch: usize,
        in_rows: usize,
        out_rows: usize,
        need_kv: bool,
        bf16_branch: bool,
        use_f16_ffn: bool,
    ) -> Result<Self> {
        let (k_bf, v_bf) = if need_kv {
            (
                Some(env.alloc_bf16_uninit(in_rows * D_KV)?),
                Some(env.alloc_bf16_uninit(in_rows * D_KV)?),
            )
        } else {
            (None, None)
        };
        let (o_proj_bf, o_proj) = if bf16_branch {
            (Some(env.alloc_bf16_uninit(out_rows * D_MODEL)?), None)
        } else {
            (None, Some(env.alloc_uninit_f32(out_rows * D_MODEL)?))
        };
        let (ffn_f16, ffn_bf16) = if use_f16_ffn {
            (Some(FfnF16Slot::new(env, out_rows)?), None)
        } else {
            (None, Some(FfnBf16Slot::new(env, out_rows, bf16_branch)?))
        };
        Ok(Self {
            x_in: env.alloc_uninit_f32(in_rows * D_MODEL)?,
            xn1_bf: env.alloc_bf16_uninit(in_rows * D_MODEL)?,
            inv_rms_attn_in: env.alloc_uninit_f32(in_rows)?,
            q_bf: env.alloc_bf16_uninit(out_rows * D_MODEL)?,
            k_bf,
            v_bf,
            o_bf: env.alloc_bf16_uninit(out_rows * D_MODEL)?,
            lse: env.alloc_uninit_f32(max_batch * H_Q * N_TOKENS)?,
            o_proj,
            o_proj_bf,
            inv_rms_attn_out: env.alloc_uninit_f32(out_rows)?,
            h_mid: env.alloc_uninit_f32(out_rows * D_MODEL)?,
            inv_rms_ffn_in: env.alloc_uninit_f32(out_rows)?,
            ffn_f16,
            ffn_bf16,
            inv_rms_ffn_out: env.alloc_uninit_f32(out_rows)?,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn ensure_config(
        &mut self,
        env: &CudaEnv,
        in_rows: usize,
        out_rows: usize,
        need_kv: bool,
        bf16_branch: bool,
        use_f16_ffn: bool,
    ) -> Result<()> {
        if need_kv {
            let kv_len = in_rows * D_KV;
            if self.k_bf.as_ref().is_none_or(|b| b.len() < kv_len) {
                self.k_bf = Some(env.alloc_bf16_uninit(kv_len)?);
            }
            if self.v_bf.as_ref().is_none_or(|b| b.len() < kv_len) {
                self.v_bf = Some(env.alloc_bf16_uninit(kv_len)?);
            }
        }
        let od = out_rows * D_MODEL;
        if self.q_bf.len() < od {
            self.q_bf = env.alloc_bf16_uninit(od)?;
            self.o_bf = env.alloc_bf16_uninit(od)?;
            self.inv_rms_attn_out = env.alloc_uninit_f32(out_rows)?;
            self.h_mid = env.alloc_uninit_f32(od)?;
            self.inv_rms_ffn_in = env.alloc_uninit_f32(out_rows)?;
            self.inv_rms_ffn_out = env.alloc_uninit_f32(out_rows)?;
        }
        if bf16_branch {
            if self.o_proj_bf.as_ref().is_none_or(|b| b.len() < od) {
                self.o_proj_bf = Some(env.alloc_bf16_uninit(od)?);
            }
        } else if self.o_proj.as_ref().is_none_or(|b| b.len() < od) {
            self.o_proj = Some(env.alloc_uninit_f32(od)?);
        }
        if use_f16_ffn {
            if self.ffn_f16.as_ref().is_none_or(|s| s.hn2_f16.len() < od) {
                self.ffn_f16 = Some(FfnF16Slot::new(env, out_rows)?);
            }
        } else {
            if self.ffn_bf16.as_ref().is_none_or(|s| s.hn2_bf.len() < od) {
                self.ffn_bf16 = Some(FfnBf16Slot::new(env, out_rows, bf16_branch)?);
            } else if let Some(s) = self.ffn_bf16.as_mut() {
                s.ensure_down(env, out_rows, bf16_branch)?;
            }
        }
        Ok(())
    }

    pub fn vram_bytes(&self) -> usize {
        slice_bytes(&self.x_in)
            + slice_bytes(&self.xn1_bf)
            + slice_bytes(&self.inv_rms_attn_in)
            + slice_bytes(&self.q_bf)
            + opt_slice_bytes(&self.k_bf)
            + opt_slice_bytes(&self.v_bf)
            + slice_bytes(&self.o_bf)
            + slice_bytes(&self.lse)
            + opt_slice_bytes(&self.o_proj)
            + opt_slice_bytes(&self.o_proj_bf)
            + slice_bytes(&self.inv_rms_attn_out)
            + slice_bytes(&self.h_mid)
            + slice_bytes(&self.inv_rms_ffn_in)
            + self.ffn_f16.as_ref().map_or(0, FfnF16Slot::vram_bytes)
            + self.ffn_bf16.as_ref().map_or(0, FfnBf16Slot::vram_bytes)
            + slice_bytes(&self.inv_rms_ffn_out)
    }
}

/// Pre-allocated activation cache for one recurrent loop pass `k` (zero `m_prev` copy).
pub struct TrainLoopSlot {
    pub h_before: CudaSlice<f32>,
    pub block0: TrainBlockSlot,
    pub block1: TrainBlockSlot,
    pub w_eff_b0: CudaSlice<half::bf16>,
    pub w_eff_b1: CudaSlice<half::bf16>,
    pub h_raw: CudaSlice<f32>,
    pub h_raw_norm_bf: CudaSlice<half::bf16>,
    pub glm_inv_rms: CudaSlice<f32>,
    pub gate_logit: Option<CudaSlice<f32>>,
    pub gate_logit_bf: Option<CudaSlice<half::bf16>>,
}

impl TrainLoopSlot {
    fn new(env: &CudaEnv, max_batch: usize, bf16_branch: bool, use_f16_ffn: bool) -> Result<Self> {
        let rows = max_batch * N_TOKENS;
        let (gate_logit_bf, gate_logit) = if bf16_branch {
            (Some(env.alloc_bf16_uninit(rows * D_MODEL)?), None)
        } else {
            (None, Some(env.alloc_uninit_f32(rows * D_MODEL)?))
        };
        Ok(Self {
            h_before: env.alloc_uninit_f32(rows * D_MODEL)?,
            block0: TrainBlockSlot::new(env, max_batch, rows, rows, true, bf16_branch, use_f16_ffn)?,
            block1: TrainBlockSlot::new(env, max_batch, rows, rows, true, bf16_branch, use_f16_ffn)?,
            w_eff_b0: env.alloc_bf16_uninit(W_EFF_LAYER_LEN)?,
            w_eff_b1: env.alloc_bf16_uninit(W_EFF_LAYER_LEN)?,
            h_raw: env.alloc_uninit_f32(rows * D_MODEL)?,
            h_raw_norm_bf: env.alloc_bf16_uninit(rows * D_MODEL)?,
            glm_inv_rms: env.alloc_uninit_f32(rows)?,
            gate_logit,
            gate_logit_bf,
        })
    }

    fn ensure_config(
        &mut self,
        env: &CudaEnv,
        rows: usize,
        bf16_branch: bool,
        use_f16_ffn: bool,
    ) -> Result<()> {
        self.block0
            .ensure_config(env, rows, rows, true, bf16_branch, use_f16_ffn)?;
        self.block1
            .ensure_config(env, rows, rows, true, bf16_branch, use_f16_ffn)?;
        let rd = rows * D_MODEL;
        if bf16_branch {
            if self.gate_logit_bf.is_none() {
                self.gate_logit_bf = Some(env.alloc_bf16_uninit(rd)?);
            }
        } else if self.gate_logit.is_none() {
            self.gate_logit = Some(env.alloc_uninit_f32(rd)?);
        }
        Ok(())
    }

    pub fn vram_bytes(&self) -> usize {
        slice_bytes(&self.h_before)
            + self.block0.vram_bytes()
            + self.block1.vram_bytes()
            + slice_bytes(&self.w_eff_b0)
            + slice_bytes(&self.w_eff_b1)
            + slice_bytes(&self.h_raw)
            + slice_bytes(&self.h_raw_norm_bf)
            + slice_bytes(&self.glm_inv_rms)
            + opt_slice_bytes(&self.gate_logit)
            + opt_slice_bytes(&self.gate_logit_bf)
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

    pub fn vram_bytes(&self) -> usize {
        slice_bytes(&self.hid_pre) + slice_bytes(&self.hid) + slice_bytes(&self.out)
    }
}

/// Shared zero-allocation backward work buffers reused across all Transformer blocks, CfC, and heads.
pub struct TrainBwdWork {
    /// Ego-row coda final-norm backward output `[max_batch, D_MODEL]`.
    pub coda_dy: CudaSlice<f32>,
    pub tmp1_f32: CudaSlice<f32>,
    /// Ego-row coda Q-projection `dX` scratch `[max_batch, D_MODEL]`.
    pub coda_dq_x_f32: CudaSlice<f32>,
    pub dh_mid: CudaSlice<f32>,
    pub dh_raw: CudaSlice<f32>,
    pub dh_from_glm: CudaSlice<f32>,
    pub d_bf: CudaSlice<half::bf16>,
    pub dq_bf: CudaSlice<half::bf16>,
    pub dk_bf: CudaSlice<half::bf16>,
    pub dv_bf: CudaSlice<half::bf16>,
    /// Holds `do_bf[rows, D_MODEL]` (and coda ego `d_swi[B, D_FF]`; grows to `rows * D_FF` only if
    /// `FfnF16Mode::Off`).
    pub ff1_bf: CudaSlice<half::bf16>,
    /// Holds packed coda ego `d_uv[B, 2*D_FF]` (grows to `rows * 2*D_FF` only if `FfnF16Mode::Off`).
    pub ff_duv_bf: CudaSlice<half::bf16>,
    pub dw_eff_f32: CudaSlice<f32>,
    pub partials_a: CudaSlice<f32>,
    pub partials_b: CudaSlice<f32>,
    pub coda_d_mixed_bf: CudaSlice<half::bf16>,
    pub coda_d_q_abs_bf: CudaSlice<half::bf16>,
    pub ffn_f16: Option<FfnF16Work>,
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
}

impl TrainBwdWork {
    fn new(env: &CudaEnv, max_batch: usize, f16_mode: FfnF16Mode, coda_cross: bool) -> Result<Self> {
        let rows = max_batch * N_TOKENS;
        let max_mlp_hid = D_MODEL.max(VETO_HIDDEN);
        let use_f16 = f16_mode != FfnF16Mode::Off;
        let ff1_len = if use_f16 {
            (rows * D_MODEL).max(max_batch * D_FF)
        } else {
            rows * D_FF
        };
        let ff_duv_len = if use_f16 {
            max_batch * 2 * D_FF
        } else {
            rows * 2 * D_FF
        };
        let ffn_f16 = if use_f16 {
            Some(FfnF16Work::new(env, max_batch, f16_mode, !coda_cross)?)
        } else {
            None
        };
        Ok(Self {
            coda_dy: env.alloc_uninit_f32(max_batch * D_MODEL)?,
            tmp1_f32: env.alloc_uninit_f32(rows * D_MODEL)?,
            coda_dq_x_f32: env.alloc_uninit_f32(max_batch * D_MODEL)?,
            dh_mid: env.alloc_uninit_f32(rows * D_MODEL)?,
            dh_raw: env.alloc_uninit_f32(rows * D_MODEL)?,
            dh_from_glm: env.alloc_uninit_f32(rows * D_MODEL)?,
            d_bf: env.alloc_bf16_uninit(rows * D_MODEL)?,
            dq_bf: env.alloc_bf16_uninit(rows * D_MODEL)?,
            dk_bf: env.alloc_bf16_uninit(rows * D_KV)?,
            dv_bf: env.alloc_bf16_uninit(rows * D_KV)?,
            ff1_bf: env.alloc_bf16_uninit(ff1_len)?,
            ff_duv_bf: env.alloc_bf16_uninit(ff_duv_len)?,
            dw_eff_f32: env.alloc_uninit_f32(D_MODEL * D_MODEL)?,
            partials_a: env.alloc_uninit_f32(rows.div_ceil(COMPACT_BWD_RPB).max(1) * D_MODEL)?,
            partials_b: env.alloc_uninit_f32(rows.div_ceil(COMPACT_BWD_RPB).max(1) * D_MODEL)?,
            coda_d_mixed_bf: env.alloc_bf16_uninit(max_batch * H_Q * D_MODEL)?,
            coda_d_q_abs_bf: env.alloc_bf16_uninit(max_batch * H_Q * D_MODEL)?,
            ffn_f16,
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
        })
    }

    fn ensure_config(
        &mut self,
        env: &CudaEnv,
        max_batch: usize,
        f16_mode: FfnF16Mode,
        coda_cross: bool,
    ) -> Result<()> {
        let rows = max_batch * N_TOKENS;
        if f16_mode == FfnF16Mode::Off {
            if self.ff1_bf.len() < rows * D_FF {
                self.ff1_bf = env.alloc_bf16_uninit(rows * D_FF)?;
            }
            if self.ff_duv_bf.len() < rows * 2 * D_FF {
                self.ff_duv_bf = env.alloc_bf16_uninit(rows * 2 * D_FF)?;
            }
        } else if let Some(fw) = self.ffn_f16.as_mut() {
            fw.ensure(env, f16_mode, !coda_cross)?;
        } else {
            self.ffn_f16 = Some(FfnF16Work::new(env, max_batch, f16_mode, !coda_cross)?);
        }
        Ok(())
    }

    pub fn vram_bytes(&self) -> usize {
        slice_bytes(&self.coda_dy)
            + slice_bytes(&self.tmp1_f32)
            + slice_bytes(&self.coda_dq_x_f32)
            + slice_bytes(&self.dh_mid)
            + slice_bytes(&self.dh_raw)
            + slice_bytes(&self.dh_from_glm)
            + slice_bytes(&self.d_bf)
            + slice_bytes(&self.dq_bf)
            + slice_bytes(&self.dk_bf)
            + slice_bytes(&self.dv_bf)
            + slice_bytes(&self.ff1_bf)
            + slice_bytes(&self.ff_duv_bf)
            + slice_bytes(&self.dw_eff_f32)
            + slice_bytes(&self.partials_a)
            + slice_bytes(&self.partials_b)
            + slice_bytes(&self.coda_d_mixed_bf)
            + slice_bytes(&self.coda_d_q_abs_bf)
            + self.ffn_f16.as_ref().map_or(0, FfnF16Work::vram_bytes)
            + slice_bytes(&self.dh_ego)
            + slice_bytes(&self.dh_tmp)
            + slice_bytes(&self.dz_t)
            + slice_bytes(&self.dz_proj)
            + slice_bytes(&self.d_raw_tau)
            + slice_bytes(&self.d_f_gate)
            + slice_bytes(&self.d_g1)
            + slice_bytes(&self.d_g2)
            + slice_bytes(&self.d_cfc_packed)
            + slice_bytes(&self.duz)
            + slice_bytes(&self.dz_prev)
            + slice_bytes(&self.dhid)
            + slice_bytes(&self.dhid_pre)
            + slice_bytes(&self.dwm_in)
            + slice_bytes(&self.dh_ego_wm)
    }
}

/// Persistent zero-allocation GPU scratch workspace for compacted mixed-precision full-BPTT.
///
/// Uses valid-token ragged compaction, merged-LoRA (`W_eff = bf16(W + B@A)`), fused `gate+up`
/// SwiGLU (`FP16`-accum `CUBLAS_COMPUTE_16F` by default with zero-sync exact power-of-two dynamic
/// scaling), weight-absorbed ego-query coda cross-attention, and single-barrier fused backward
/// norms while keeping **all accumulated residual streams strictly IEEE FP32**.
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
    /// Run the coda as ego-query cross-attention (see [`coda_cross_attention_default`]).
    pub coda_cross: bool,
    /// Which coda path the last forward took; backward mirrors it.
    pub coda_cross_executed: bool,
    /// Use weight-absorbed ego cross-attention in the coda (see [`coda_absorbed_default`]).
    pub coda_absorbed: bool,
    pub coda_absorbed_executed: bool,
    /// Store transient branch outputs (`o_proj`, `gate_logit`, ego-coda `ffn_down`) in BF16 while
    /// keeping ALL accumulated residual streams strictly IEEE FP32. Defaults to `true` when
    /// `ffn_f16_mode != Off`, and `false` under `THRIVE_FFN_BF16=1` so trunk 7-bit BF16 `ffn_down`
    /// rounding is never enabled by fallback.
    pub bf16_branch: bool,
    pub bf16_branch_executed: bool,
    /// SM 8.6 full-rate `FP16`-accum FFN mode (see [`ffn_f16_default`]).
    pub ffn_f16_mode: FfnF16Mode,
    pub ffn_f16_executed: FfnF16Mode,
    pub n_valid: usize,
    pub rows_pad: usize,
    pub compact: CompactIndex,
    /// Ego-token residual input of the coda, `[B, D]`.
    pub coda_x_ego: CudaSlice<f32>,
    /// Compact normalized ego query input `[B, D]` (BF16).
    pub coda_xn1_ego_bf: CudaSlice<half::bf16>,
    /// Weight-absorbed coda query `[B, H_q, D]` (BF16).
    pub coda_q_abs_bf: CudaSlice<half::bf16>,
    /// Weight-absorbed coda attention mix `[B, H_q, D]` (BF16).
    pub coda_mixed_bf: CudaSlice<half::bf16>,
    /// Validity of each sample's ego token, `[B]`.
    pub ego_mask: CudaSlice<u32>,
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
        let coda_cross = coda_cross_attention_default();
        let coda_absorbed = coda_absorbed_default();
        let ffn_f16_mode = ffn_f16_default();
        let use_f16 = ffn_f16_mode != FfnF16Mode::Off;
        // Pair `bf16_branch` with 10-bit FP16 trunk FFN; under `THRIVE_FFN_BF16=1` keep FP32 branch
        // outputs to avoid 7-bit BF16 `ffn_down` rounding loss on mature RL checkpoints.
        let bf16_branch = use_f16;
        let coda_out_rows = if coda_cross { max_batch } else { rows };
        let coda_need_kv = !coda_cross || !coda_absorbed;
        let coda_use_f16 = !coda_cross && use_f16;

        let mut loop_slots = Vec::with_capacity(mk);
        for _ in 0..mk {
            loop_slots.push(TrainLoopSlot::new(env, max_batch, bf16_branch, use_f16)?);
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
                TrainBlockSlot::new(env, max_batch, rows, rows, true, bf16_branch, use_f16)?,
                TrainBlockSlot::new(env, max_batch, rows, rows, true, bf16_branch, use_f16)?,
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
            coda: TrainBlockSlot::new(
                env,
                max_batch,
                rows,
                coda_out_rows,
                coda_need_kv,
                bf16_branch,
                coda_use_f16,
            )?,
            h_coda_pre_norm: env.alloc_uninit_f32(coda_out_rows * D_MODEL)?,
            h_out: env.alloc_uninit_f32(coda_out_rows * D_MODEL)?,
            coda_inv_rms: env.alloc_uninit_f32(coda_out_rows)?,
            coda_cross,
            coda_cross_executed: false,
            coda_absorbed,
            coda_absorbed_executed: false,
            bf16_branch,
            bf16_branch_executed: false,
            ffn_f16_mode,
            ffn_f16_executed: ffn_f16_mode,
            n_valid: 0,
            rows_pad: 0,
            compact: CompactIndex::new(env, max_batch, true)?,
            coda_x_ego: env.alloc_uninit_f32(max_batch * D_MODEL)?,
            coda_xn1_ego_bf: env.alloc_bf16_uninit(max_batch * D_MODEL)?,
            coda_q_abs_bf: env.alloc_bf16_uninit(max_batch * H_Q * D_MODEL)?,
            coda_mixed_bf: env.alloc_bf16_uninit(max_batch * H_Q * D_MODEL)?,
            ego_mask: env.alloc_u32(max_batch)?,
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
            wk: TrainBwdWork::new(env, max_batch, ffn_f16_mode, coda_cross)?,
        })
    }

    /// Lazily allocate any optional buffers required by the current mode flags (`coda_cross`,
    /// `coda_absorbed`, `bf16_branch`, `ffn_f16_mode`). Performs zero CUDA allocations in steady state.
    pub fn ensure_ready(&mut self, env: &CudaEnv) -> Result<()> {
        let rows = self.max_batch * N_TOKENS;
        let use_f16 = self.ffn_f16_mode != FfnF16Mode::Off;
        let br = self.bf16_branch;
        self.prelude[0].ensure_config(env, rows, rows, true, br, use_f16)?;
        self.prelude[1].ensure_config(env, rows, rows, true, br, use_f16)?;
        for slot in &mut self.loop_slots {
            slot.ensure_config(env, rows, br, use_f16)?;
        }
        let coda_out_rows = if self.coda_cross { self.max_batch } else { rows };
        let coda_need_kv = !self.coda_cross || !self.coda_absorbed;
        let coda_use_f16 = !self.coda_cross && use_f16;
        self.coda
            .ensure_config(env, rows, coda_out_rows, coda_need_kv, br, coda_use_f16)?;
        let cod_d = coda_out_rows * D_MODEL;
        if self.h_coda_pre_norm.len() < cod_d {
            self.h_coda_pre_norm = env.alloc_uninit_f32(cod_d)?;
            self.h_out = env.alloc_uninit_f32(cod_d)?;
            self.coda_inv_rms = env.alloc_uninit_f32(coda_out_rows)?;
        }
        self.wk
            .ensure_config(env, self.max_batch, self.ffn_f16_mode, self.coda_cross)
    }

    /// Toggle `self.bf16_branch` and ensure matching branch buffers exist.
    pub fn enable_bf16_branch(&mut self, env: &CudaEnv, enabled: bool) -> Result<()> {
        self.bf16_branch = enabled;
        self.ensure_ready(env)
    }

    /// Set SM 8.6 `FP16`-accum FFN mode and ensure matching FFN buffers exist.
    pub fn enable_ffn_f16(&mut self, env: &CudaEnv, mode: FfnF16Mode) -> Result<()> {
        self.ffn_f16_mode = mode;
        self.ensure_ready(env)
    }

    /// Exact tracked GPU allocation footprint of this workspace in bytes.
    pub fn vram_bytes(&self) -> usize {
        slice_bytes(&self.enc_pre_norm)
            + slice_bytes(&self.enc_inv_rms)
            + self.prelude[0].vram_bytes()
            + self.prelude[1].vram_bytes()
            + slice_bytes(&self.h_pre)
            + slice_bytes(&self.uz)
            + slice_bytes(&self.cfc_packed)
            + slice_bytes(&self.raw_tau)
            + slice_bytes(&self.f_gate)
            + slice_bytes(&self.g1)
            + slice_bytes(&self.g2)
            + slice_bytes(&self.z_t)
            + slice_bytes(&self.z_proj)
            + self.loop_slots.iter().map(TrainLoopSlot::vram_bytes).sum::<usize>()
            + self.coda.vram_bytes()
            + slice_bytes(&self.h_coda_pre_norm)
            + slice_bytes(&self.h_out)
            + slice_bytes(&self.coda_inv_rms)
            + self.compact.vram_bytes()
            + slice_bytes(&self.coda_x_ego)
            + slice_bytes(&self.coda_xn1_ego_bf)
            + slice_bytes(&self.coda_q_abs_bf)
            + slice_bytes(&self.coda_mixed_bf)
            + slice_bytes(&self.ego_mask)
            + slice_bytes(&self.h_ego)
            + self.actor_h.vram_bytes()
            + self.actor_g.vram_bytes()
            + self.critic_proxy.vram_bytes()
            + self.critic_canon.vram_bytes()
            + self.veto_ponder.vram_bytes()
            + slice_bytes(&self.wm_in)
            + self.world_model.vram_bytes()
            + slice_bytes(&self.dh_loop_a)
            + slice_bytes(&self.dh_loop_b)
            + slice_bytes(&self.dh_pre_acc)
            + self.wk.vram_bytes()
    }
}

impl GpuBrain {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn mlp_head_bwd_scratch(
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

    /// Zero-allocation mixed-precision training forward pass into persistent [`TrainScratch`].
    pub fn forward_train_scratch(
        &self,
        env: &CudaEnv,
        kernels: &KernelBank,
        input: &BrainInputBatch,
        k_passes: usize,
        sc: &mut TrainScratch,
    ) -> Result<()> {
        self.forward_train_scratch_fast(env, kernels, input, k_passes, sc)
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
        self.ops
            .concat_wm_in_f32(env, &sc.h_ego, act_dt, &mut sc.wm_in, b, H_EGO_DIM, WORLD_AUX_DIM)?;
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
        self.ops.slice_dwm_in_to_dego_f32(
            env,
            &sc.wk.dwm_in,
            &mut sc.wk.dh_ego_wm,
            b,
            H_EGO_DIM,
            WORLD_AUX_DIM,
        )
    }

    /// Zero-allocation mixed-precision full-BPTT backward pass from [`TrainScratch`].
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
        self.backward_train_scratch_fast(env, kernels, input, sc, grads, include_wm_extra)
    }
}
