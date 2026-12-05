//! Zero-allocation BF16 training scratch paths (local WIP replayed onto modular split).

use super::*;

use thrive_kernels::GLM_WRITE_GATE_BIAS;

use crate::params::{
    ACTOR_OUT, CFC_TAU_MIN, CRITIC_BINS, D_FF, D_H, D_KV, H_EGO_DIM, H_KV, H_Q, LORA_RANK,
    MlpHeadLayout, PassLayerLoraLayout, RMS_EPS, TransformerBlockLayout, WORLD_AUX_DIM,
    WORLD_IN_DIM,
};


// =========================================================================
// Zero-Allocation High-Throughput BF16 Tensor-Core Full-BPTT Training Scratch
// =========================================================================

/// Pre-allocated activation cache for one Transformer block during BF16 full-BPTT training.
/// Residual and branch activations are BF16; normalization statistics and all backward
/// gradient/parameter-accumulation buffers remain FP32.
pub struct TrainBlockSlot {
    pub x_in: CudaSlice<half::bf16>,
    pub xn1_bf: CudaSlice<half::bf16>,
    pub inv_rms_attn_in: CudaSlice<f32>,
    pub q_bf: CudaSlice<half::bf16>,
    pub k_bf: CudaSlice<half::bf16>,
    pub v_bf: CudaSlice<half::bf16>,
    pub o_bf: CudaSlice<half::bf16>,
    pub lse: CudaSlice<f32>,
    pub o_proj: CudaSlice<half::bf16>,
    pub inv_rms_attn_out: CudaSlice<f32>,
    pub h_mid: CudaSlice<half::bf16>,
    pub hn2_bf: CudaSlice<half::bf16>,
    pub inv_rms_ffn_in: CudaSlice<f32>,
    pub ffn_u_bf: CudaSlice<half::bf16>,
    pub ffn_v_bf: CudaSlice<half::bf16>,
    pub swi_bf: CudaSlice<half::bf16>,
    pub ffn_down: CudaSlice<half::bf16>,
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
            x_in: env.alloc_bf16_uninit(rows * D_MODEL)?,
            xn1_bf: env.alloc_bf16_uninit(rows * D_MODEL)?,
            inv_rms_attn_in: env.alloc_uninit_f32(rows)?,
            q_bf: env.alloc_bf16_uninit(rows * D_MODEL)?,
            k_bf: env.alloc_bf16_uninit(rows * D_KV)?,
            v_bf: env.alloc_bf16_uninit(rows * D_KV)?,
            o_bf: env.alloc_bf16_uninit(rows * D_MODEL)?,
            lse: env.alloc_uninit_f32(max_batch * H_Q * N_TOKENS)?,
            o_proj: env.alloc_bf16_uninit(rows * D_MODEL)?,
            inv_rms_attn_out: env.alloc_uninit_f32(rows)?,
            h_mid: env.alloc_bf16_uninit(rows * D_MODEL)?,
            hn2_bf: env.alloc_bf16_uninit(rows * D_MODEL)?,
            inv_rms_ffn_in: env.alloc_uninit_f32(rows)?,
            ffn_u_bf: env.alloc_bf16_uninit(rows * D_FF)?,
            ffn_v_bf: env.alloc_bf16_uninit(rows * D_FF)?,
            swi_bf: env.alloc_bf16_uninit(rows * D_FF)?,
            ffn_down: env.alloc_bf16_uninit(rows * D_MODEL)?,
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
    /// Run the coda as ego-query cross-attention (see [`coda_cross_attention_default`]). In that
    /// mode the coda's query/output/FFN buffers, `h_coda_pre_norm`, `h_out` and `coda_inv_rms`
    /// hold one compact row per sample (the ego token) instead of one per token.
    pub coda_cross: bool,
    /// Which coda path the last forward took; the backward must mirror it.
    pub coda_cross_executed: bool,
    /// Ego-token residual input of the coda, `[B, D]`.
    pub coda_x_ego: CudaSlice<half::bf16>,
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
            coda_cross: coda_cross_attention_default(),
            coda_cross_executed: false,
            coda_x_ego: env.alloc_bf16_uninit(max_batch * D_MODEL)?,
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
        y_out_bf16: Option<&mut CudaSlice<half::bf16>>,
        y_out_f32: Option<&mut CudaSlice<f32>>,
        b: usize,
        resid_scale: f32,
    ) -> Result<()> {
        ensure!(
            y_out_bf16.is_some() ^ y_out_f32.is_some(),
            "block_fwd_train_scratch requires exactly one output stream"
        );
        let rows = b * N_TOKENS;

        // 1. Fused Pre-Attn RMSNorm + mask over the BF16 residual stream + FP32 inv_rms
        {
            let wn1 = self.params.w_f32.slice(blk.norm_attn_in.range());
            self.ops.fused_rmsnorm_mask_bf16_train(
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
            env.gemm_bf16(false, true, rows, D_MODEL, D_MODEL, 1.0, &slot.o_bf, &wo, 0.0, &mut slot.o_proj)?;
            if let (Some(l), Some(mids)) = (lora, slot.lora_mids.as_mut()) {
                let oa = self.params.w_bf16.slice(l.o_a.range());
                let ob = self.params.w_bf16.slice(l.o_b.range());
                env.gemm_bf16(false, true, rows, LORA_RANK, D_MODEL, 1.0, &slot.o_bf, &oa, 0.0, &mut mids[3])?;
                env.gemm_bf16(false, true, rows, D_MODEL, LORA_RANK, 1.0, &mids[3], &ob, 1.0, &mut slot.o_proj)?;
            }
        }

        // 4. Fused Post-Attn RMSNorm + BF16 residual + mask + pre-FFN RMSNorm + both FP32 inv_rms
        {
            let wn2 = self.params.w_f32.slice(blk.norm_attn_out.range());
            let wn3 = self.params.w_f32.slice(blk.norm_ffn_in.range());
            self.ops.fused_attn_post_to_ffn_in_bf16_train(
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
            env.gemm_bf16(false, true, rows, D_MODEL, D_FF, 1.0, &slot.swi_bf, &wd, 0.0, &mut slot.ffn_down)?;
        }
        {
            let wn4 = self.params.w_f32.slice(blk.norm_ffn_out.range());
            if let Some(y_out) = y_out_bf16 {
                self.ops.fused_rmsnorm_resid_mask_bf16_train(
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
            } else if let Some(y_out) = y_out_f32 {
                self.ops.fused_rmsnorm_resid_mask_bf16_to_f32_train(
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
                kernels.rmsnorm_bwd_fused_xbf16(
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
                kernels.rmsnorm_bwd_fused_xbf16(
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
            kernels.rmsnorm_bwd_fused_xbf16(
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
                kernels.rmsnorm_bwd_fused_xbf16(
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
                kernels.rmsnorm_bwd_fused_xbf16(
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
            kernels.rmsnorm_bwd_fused_xbf16(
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

    /// Coda block + final norm + `h_ego` as ego-query cross-attention.
    ///
    /// Identical in function to `block_fwd_train_scratch(coda)` + final `RMSNorm` + ego extraction,
    /// because every step of a block except the attention itself is row-wise: the ego output
    /// depends on the other tokens only through their keys and values. So the pre-attention norm
    /// and the K/V projections run on all 32 tokens, while Q, the attention, the O projection, both
    /// residual/norm steps, the SwiGLU FFN and the final norm run on the ego row alone.
    fn coda_ego_fwd_train_scratch(
        &self,
        env: &CudaEnv,
        kernels: &KernelBank,
        valid_mask: &CudaSlice<u32>,
        sc: &mut TrainScratch,
        b: usize,
    ) -> Result<()> {
        let rows = b * N_TOKENS;
        let ego_stride = N_TOKENS * D_MODEL;
        let layout = &self.params.layout;
        let blk = &layout.coda;
        let slot = &mut sc.coda;

        // 1. Pre-attention RMSNorm of every token (the keys/values need all of them).
        {
            let wn1 = self.params.w_f32.slice(blk.norm_attn_in.range());
            self.ops.fused_rmsnorm_mask_bf16_train(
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

        // 2. K, V for all tokens; Q for the ego token only (row stride = one sample, no gather).
        {
            let wq = self.params.w_bf16.slice(blk.w_q.range());
            let wk = self.params.w_bf16.slice(blk.w_k.range());
            let wv = self.params.w_bf16.slice(blk.w_v.range());
            env.gemm_bf16(false, true, rows, D_KV, D_MODEL, 1.0, &slot.xn1_bf, &wk, 0.0, &mut slot.k_bf)?;
            env.gemm_bf16(false, true, rows, D_KV, D_MODEL, 1.0, &slot.xn1_bf, &wv, 0.0, &mut slot.v_bf)?;
            env.gemm_bf16_strided(
                false, true, b, D_MODEL, D_MODEL, 1.0, &slot.xn1_bf, ego_stride, &wq, 0, 0.0, &mut slot.q_bf, 0,
            )?;
        }

        // 3. One query row against 32 keys; `slot.lse` holds the probabilities [B, H_q, 32].
        let scale = 1.0 / (D_H as f32).sqrt();
        kernels.entity_xattn_ego_fwd_bf16(
            env,
            &slot.q_bf,
            &slot.k_bf,
            &slot.v_bf,
            valid_mask,
            &mut slot.o_bf,
            &mut slot.lse,
            b,
            H_Q,
            H_KV,
            EGO_TOKEN,
            scale,
        )?;
        {
            let wo = self.params.w_bf16.slice(blk.w_o.range());
            env.gemm_bf16(false, true, b, D_MODEL, D_MODEL, 1.0, &slot.o_bf, &wo, 0.0, &mut slot.o_proj)?;
        }

        // 4. Ego residual stream: post-attention norm + residual + pre-FFN norm.
        self.ops.extract_ego_only_bf16(env, &slot.x_in, &mut sc.coda_x_ego, b, N_TOKENS, D_MODEL)?;
        self.ops.gather_ego_mask_u32(env, valid_mask, &mut sc.ego_mask, b, N_TOKENS)?;
        {
            let wn2 = self.params.w_f32.slice(blk.norm_attn_out.range());
            let wn3 = self.params.w_f32.slice(blk.norm_ffn_in.range());
            self.ops.fused_attn_post_to_ffn_in_bf16_train(
                env,
                &sc.coda_x_ego,
                &slot.o_proj,
                &wn2,
                &wn3,
                &sc.ego_mask,
                &mut slot.h_mid,
                &mut slot.hn2_bf,
                &mut slot.inv_rms_attn_out,
                &mut slot.inv_rms_ffn_in,
                b,
                1.0,
                RMS_EPS,
            )?;
        }

        // 5. SwiGLU FFN + post-FFN norm + residual on the ego row.
        {
            let wg = self.params.w_bf16.slice(blk.w_gate.range());
            let wu = self.params.w_bf16.slice(blk.w_up.range());
            let wd = self.params.w_bf16.slice(blk.w_down.range());
            env.gemm_bf16(false, true, b, D_FF, D_MODEL, 1.0, &slot.hn2_bf, &wg, 0.0, &mut slot.ffn_u_bf)?;
            env.gemm_bf16(false, true, b, D_FF, D_MODEL, 1.0, &slot.hn2_bf, &wu, 0.0, &mut slot.ffn_v_bf)?;
            kernels.swiglu_fwd_bf16(env, &slot.ffn_u_bf, &slot.ffn_v_bf, &mut slot.swi_bf, b * D_FF)?;
            env.gemm_bf16(false, true, b, D_MODEL, D_FF, 1.0, &slot.swi_bf, &wd, 0.0, &mut slot.ffn_down)?;
        }
        {
            let wn4 = self.params.w_f32.slice(blk.norm_ffn_out.range());
            self.ops.fused_rmsnorm_resid_mask_bf16_to_f32_train(
                env,
                &slot.h_mid,
                &slot.ffn_down,
                &wn4,
                &sc.ego_mask,
                &mut sc.h_coda_pre_norm,
                &mut slot.inv_rms_ffn_out,
                b,
                1.0,
                RMS_EPS,
            )?;
        }

        // 6. Final norm of the ego row and h_ego = ego || z_t.
        {
            let cn = self.params.w_f32.slice(layout.coda_final_norm.range());
            kernels.rmsnorm_fwd(env, &sc.h_coda_pre_norm, &cn, &mut sc.h_out, &mut sc.coda_inv_rms, b, D_MODEL, RMS_EPS)?;
        }
        self.ops.apply_token_mask_f32(env, &mut sc.h_out, &sc.ego_mask, b, D_MODEL)?;
        self.ops.extract_ego_concat_f32(env, &sc.h_out, &sc.z_t, &mut sc.h_ego, b, 1, D_MODEL)
    }

    /// Exact backward of [`Self::coda_ego_fwd_train_scratch`]: `sc.wk.dh_ego` -> `sc.dh_loop_a`
    /// (gradient wrt the coda input, all tokens) and `sc.wk.dz_t` (accumulated), plus parameter
    /// gradients. The ego row receives gradient through its own residual stream and its query;
    /// every token receives gradient through its key and value.
    fn coda_ego_bwd_train_scratch(
        &mut self,
        env: &CudaEnv,
        kernels: &KernelBank,
        valid_mask: &CudaSlice<u32>,
        layout: &crate::params::BrainLayout,
        sc: &mut TrainScratch,
        b: usize,
    ) -> Result<()> {
        let rows = b * N_TOKENS;
        let ed = b * D_MODEL;
        let ego_stride = N_TOKENS * D_MODEL;
        let blk = &layout.coda;
        let slot = &sc.coda;
        let wk = &mut sc.wk;

        // h_ego = ego || z_t  ->  d(ego) in sc.dh_loop_b[..B], dz_t accumulated.
        self.ops.zero_f32(env, &mut sc.dh_loop_b, ed)?;
        self.ops.extract_ego_concat_bwd_f32(env, &wk.dh_ego, &mut sc.dh_loop_b, &mut wk.dz_t, b, 1, D_MODEL)?;
        self.ops.apply_token_mask_f32(env, &mut sc.dh_loop_b, &sc.ego_mask, b, D_MODEL)?;

        // Final RMSNorm bwd -> wk.dy (gradient wrt the coda block's ego output).
        {
            let cn = self.params.w_f32.slice(layout.coda_final_norm.range());
            let mut dcn = self.params.grad_f32.slice_mut(layout.coda_final_norm.range());
            kernels.rmsnorm_bwd_fused(
                env,
                &sc.dh_loop_b,
                &sc.h_coda_pre_norm,
                &cn,
                &sc.coda_inv_rms,
                &mut wk.dy,
                &mut dcn,
                b,
                D_MODEL,
            )?;
        }
        self.ops.apply_token_mask_f32(env, &mut wk.dy, &sc.ego_mask, b, D_MODEL)?;

        // 1. Post-FFN RMSNorm bwd -> wk.tmp1_f32 (dffn_down)
        {
            let wn4 = self.params.w_f32.slice(blk.norm_ffn_out.range());
            let mut dwn4 = self.params.grad_f32.slice_mut(blk.norm_ffn_out.range());
            kernels.rmsnorm_bwd_fused_xbf16(
                env,
                &wk.dy,
                &slot.ffn_down,
                &wn4,
                &slot.inv_rms_ffn_out,
                &mut wk.tmp1_f32,
                &mut dwn4,
                b,
                D_MODEL,
            )?;
        }

        // 2. SwiGLU FFN backward on the ego row
        kernels.f32_to_bf16(env, &wk.tmp1_f32, &mut wk.d_bf, ed)?;
        {
            let wd = self.params.w_bf16.slice(blk.w_down.range());
            env.gemm_bf16(false, false, b, D_FF, D_MODEL, 1.0, &wk.d_bf, &wd, 0.0, &mut wk.ff1_bf)?;
            let mut dwd = self.params.grad_f32.slice_mut(blk.w_down.range());
            env.gemm_bf16_to_f32(true, false, D_MODEL, D_FF, b, 1.0, &wk.d_bf, &slot.swi_bf, 1.0, &mut dwd)?;
        }
        kernels.swiglu_bwd_bf16(
            env,
            &wk.ff1_bf,
            &slot.ffn_u_bf,
            &slot.ffn_v_bf,
            &mut wk.ff2_bf,
            &mut wk.ff3_bf,
            b * D_FF,
        )?;
        {
            let wg = self.params.w_bf16.slice(blk.w_gate.range());
            let wu = self.params.w_bf16.slice(blk.w_up.range());
            env.gemm_bf16_to_f32(false, false, b, D_MODEL, D_FF, 1.0, &wk.ff2_bf, &wg, 0.0, &mut wk.tmp1_f32)?;
            env.gemm_bf16_to_f32(false, false, b, D_MODEL, D_FF, 1.0, &wk.ff3_bf, &wu, 1.0, &mut wk.tmp1_f32)?;
            {
                let mut dwg = self.params.grad_f32.slice_mut(blk.w_gate.range());
                env.gemm_bf16_to_f32(true, false, D_FF, D_MODEL, b, 1.0, &wk.ff2_bf, &slot.hn2_bf, 1.0, &mut dwg)?;
            }
            {
                let mut dwu = self.params.grad_f32.slice_mut(blk.w_up.range());
                env.gemm_bf16_to_f32(true, false, D_FF, D_MODEL, b, 1.0, &wk.ff3_bf, &slot.hn2_bf, 1.0, &mut dwu)?;
            }
        }
        self.ops.apply_token_mask_f32(env, &mut wk.tmp1_f32, &sc.ego_mask, b, D_MODEL)?;

        // 3. Pre-FFN RMSNorm bwd + residual combine -> wk.dh_mid (ego row)
        {
            let wn3 = self.params.w_f32.slice(blk.norm_ffn_in.range());
            let mut dwn3 = self.params.grad_f32.slice_mut(blk.norm_ffn_in.range());
            kernels.rmsnorm_bwd_fused_xbf16(
                env,
                &wk.tmp1_f32,
                &slot.h_mid,
                &wn3,
                &slot.inv_rms_ffn_in,
                &mut wk.tmp2_f32,
                &mut dwn3,
                b,
                D_MODEL,
            )?;
        }
        self.ops.fused_add_resid_mask_f32(env, &wk.dy, &wk.tmp2_f32, &sc.ego_mask, &mut wk.dh_mid, b, D_MODEL)?;

        // 4. Post-Attn RMSNorm bwd -> wk.tmp1_f32 (do_proj, ego row)
        {
            let wn2 = self.params.w_f32.slice(blk.norm_attn_out.range());
            let mut dwn2 = self.params.grad_f32.slice_mut(blk.norm_attn_out.range());
            kernels.rmsnorm_bwd_fused_xbf16(
                env,
                &wk.dh_mid,
                &slot.o_proj,
                &wn2,
                &slot.inv_rms_attn_out,
                &mut wk.tmp1_f32,
                &mut dwn2,
                b,
                D_MODEL,
            )?;
        }

        // 5. O-proj bwd, cross-attention bwd, Q (ego) / K, V (all tokens) projection bwd
        kernels.f32_to_bf16(env, &wk.tmp1_f32, &mut wk.d_bf, ed)?;
        {
            let wo = self.params.w_bf16.slice(blk.w_o.range());
            env.gemm_bf16_to_f32(false, false, b, D_MODEL, D_MODEL, 1.0, &wk.d_bf, &wo, 0.0, &mut wk.tmp2_f32)?;
            let mut dwo = self.params.grad_f32.slice_mut(blk.w_o.range());
            env.gemm_bf16_to_f32(true, false, D_MODEL, D_MODEL, b, 1.0, &wk.d_bf, &slot.o_bf, 1.0, &mut dwo)?;
        }
        let scale = 1.0 / (D_H as f32).sqrt();
        kernels.f32_to_bf16(env, &wk.tmp2_f32, &mut wk.d_bf, ed)?;
        kernels.entity_xattn_ego_bwd_bf16(
            env,
            &slot.q_bf,
            &slot.k_bf,
            &slot.v_bf,
            &slot.lse,
            &wk.d_bf,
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
            // d(xn1) for every token through K and V, plus the ego rows through Q.
            env.gemm_bf16_to_f32(false, false, rows, D_MODEL, D_KV, 1.0, &wk.dk_bf, &wk_w, 0.0, &mut wk.tmp1_f32)?;
            env.gemm_bf16_to_f32(false, false, rows, D_MODEL, D_KV, 1.0, &wk.dv_bf, &wv, 1.0, &mut wk.tmp1_f32)?;
            env.gemm_bf16_to_f32_strided(
                false, false, b, D_MODEL, D_MODEL, 1.0, &wk.dq_bf, 0, &wq, 0, 1.0, &mut wk.tmp1_f32, ego_stride,
            )?;
            {
                let mut dwq = self.params.grad_f32.slice_mut(blk.w_q.range());
                env.gemm_bf16_to_f32_strided(
                    true, false, D_MODEL, D_MODEL, b, 1.0, &wk.dq_bf, 0, &slot.xn1_bf, ego_stride, 1.0, &mut dwq, 0,
                )?;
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
        self.ops.apply_token_mask_f32(env, &mut wk.tmp1_f32, valid_mask, rows, D_MODEL)?;

        // 6. Pre-Attn RMSNorm bwd (all tokens) + ego residual -> sc.dh_loop_a
        {
            let wn1 = self.params.w_f32.slice(blk.norm_attn_in.range());
            let mut dwn1 = self.params.grad_f32.slice_mut(blk.norm_attn_in.range());
            kernels.rmsnorm_bwd_fused_xbf16(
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
        self.ops.fused_add_ego_resid_mask_f32(
            env,
            &wk.tmp2_f32,
            &wk.dh_mid,
            valid_mask,
            &mut sc.dh_loop_a,
            rows,
            N_TOKENS,
            D_MODEL,
        )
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

        // 1. Entity encoder + per-type RMSNorm -> one boundary cast into the BF16 residual stream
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
                &mut sc.h_pre,
                &mut sc.enc_inv_rms,
                rows,
                D_MODEL,
                RMS_EPS,
            )?;
            kernels.f32_to_bf16(env, &sc.h_pre, &mut sc.prelude[0].x_in, td)?;
        }

        // 2. Prelude (2 blocks: prelude[0] -> prelude[1].x_in -> h_pre)
        {
            let (p0, p1) = sc.prelude.split_at_mut(1);
            self.block_fwd_train_scratch(
                env, kernels, &input.valid_mask, &layout.prelude[0], None, &mut p0[0], Some(&mut p1[0].x_in), None, b, 1.0,
            )?;
            self.block_fwd_train_scratch(
                env, kernels, &input.valid_mask, &layout.prelude[1], None, &mut p1[0], None, Some(&mut sc.h_pre), b, 1.0,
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
                    &mut slot.h_raw,
                    rows,
                    D_MODEL,
                )?;
            }
            self.ops.apply_token_mask_f32(env, &mut slot.h_raw, &input.valid_mask, rows, D_MODEL)?;
            kernels.f32_to_bf16(env, &slot.h_raw, &mut slot.block0.x_in, td)?;
            self.block_fwd_train_scratch(
                env,
                kernels,
                &input.valid_mask,
                &layout.loop_blocks[0],
                Some(&layout.lora[k][0]),
                &mut slot.block0,
                Some(&mut slot.block1.x_in),
                None,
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
                None,
                Some(&mut slot.h_raw),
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
                    &mut sc.h_coda_pre_norm,
                    rows,
                    D_MODEL,
                    D_MODEL,
                    GLM_WRITE_GATE_BIAS,
                )?;
                self.ops.apply_token_mask_f32(env, &mut sc.h_coda_pre_norm, &input.valid_mask, rows, D_MODEL)?;
                kernels.f32_to_bf16(env, &sc.h_coda_pre_norm, &mut sc.coda.x_in, td)?;
            }
        }

        // 5. Coda + Final Norm + h_ego
        sc.coda_cross_executed = sc.coda_cross;
        if sc.coda_cross {
            self.coda_ego_fwd_train_scratch(env, kernels, &input.valid_mask, sc, b)?;
        } else {
            self.block_fwd_train_scratch(
                env,
                kernels,
                &input.valid_mask,
                &layout.coda,
                None,
                &mut sc.coda,
                None,
                Some(&mut sc.h_coda_pre_norm),
                b,
                1.0,
            )?;
            {
                let cn = self.params.w_f32.slice(layout.coda_final_norm.range());
                kernels.rmsnorm_fwd(env, &sc.h_coda_pre_norm, &cn, &mut sc.h_out, &mut sc.coda_inv_rms, rows, D_MODEL, RMS_EPS)?;
            }
            self.ops.apply_token_mask_f32(env, &mut sc.h_out, &input.valid_mask, rows, D_MODEL)?;
            self.ops.extract_ego_concat_f32(env, &sc.h_out, &sc.z_t, &mut sc.h_ego, b, N_TOKENS, D_MODEL)?;
        }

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

        // Split dh_ego -> dh_out (ego token) and sc.wk.dz_t, then Coda Final RMSNorm + Coda Block
        // backward -> sc.dh_loop_a (ZERO allocations!)
        self.ops.zero_f32(env, &mut sc.wk.dz_t, b * D_MODEL)?;
        if let Some(dz_extra) = grads.d_z_t_extra {
            self.ops.add_inplace_f32(env, &mut sc.wk.dz_t, dz_extra, 1.0, b * D_MODEL)?;
        }
        if sc.coda_cross_executed {
            self.coda_ego_bwd_train_scratch(env, kernels, &input.valid_mask, &layout, sc, b)?;
        } else {
            self.ops.zero_f32(env, &mut sc.dh_loop_a, td)?;
            self.ops.extract_ego_concat_bwd_f32(env, &sc.wk.dh_ego, &mut sc.dh_loop_a, &mut sc.wk.dz_t, b, N_TOKENS, D_MODEL)?;
            self.ops.apply_token_mask_f32(env, &mut sc.dh_loop_a, &input.valid_mask, rows, D_MODEL)?;

            // 5. Coda Final RMSNorm -> sc.dh_loop_b (dh_coda_pre) -> Coda Block Bwd -> sc.dh_loop_a
            {
                let cn = self.params.w_f32.slice(layout.coda_final_norm.range());
                let mut dcn = self.params.grad_f32.slice_mut(layout.coda_final_norm.range());
                kernels.rmsnorm_bwd_fused(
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
        }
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
                kernels.rmsnorm_bwd_fused(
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
