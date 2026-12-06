//! VRAM rollout buffer + dual CT-GAE, minibatch scratch, team/car index helpers, and
//! per-arena opponent specification for mixed-league GPU rollouts.

use anyhow::{Result, ensure};
use cudarc::driver::{CudaSlice, LaunchConfig, PushKernelArg};
use half::bf16;
use thrive_brain::{
    ACTOR_BIN, ACTOR_CONT, ACTOR_OUT, BrainInputBatch, CRITIC_BINS, D_MODEL, ENC_IN_DIM, H_EGO_DIM,
    MergedLoopWeights, N_TOKENS, WORLD_AUX_DIM, WORLD_PRED_DIM, WeightSnapshot,
};
use thrive_corpus::{ActionMode, CorpusModel};
use thrive_cuda::CudaEnv;
use thrive_kernels::KernelBank;
use thrive_sim::MAX_CARS_PER_ARENA;

use crate::trainer::{RHO_HABIT_DISCOUNT, RHO_SOVEREIGN_DISCOUNT};

use super::kernels::GpuRolloutOps;

/// VRAM-resident BF16 rollout buffer (`T × B_agents`, ~210 MiB for `32 × 1,024` transitions!).
pub struct GpuRolloutBuffer {
    pub t_steps: usize,
    pub b_agents: usize,
    pub vram_bytes: usize,

    pub x_bf16: CudaSlice<bf16>,          // [T * B * 32 * 68]
    pub types_u8: CudaSlice<u8>,          // [T * B * 32]
    pub mask_u8: CudaSlice<u8>,           // [T * B * 32]
    pub z_bf16: CudaSlice<bf16>,          // [T * B * 256]
    pub hego_bf16: CudaSlice<bf16>,       // [T * B * 512] (detached!)
    pub dt: CudaSlice<f32>,               // [T * B]
    pub cont_u01: CudaSlice<f32>,         // [T * B * 6]
    pub prev_mu: CudaSlice<f32>,          // [T * B * 6]
    pub cont_mask_u8: CudaSlice<u8>,      // [T * B * 6]
    pub bin_taken: CudaSlice<f32>,        // [T * B * 5]
    pub bin_mask_u8: CudaSlice<u8>,       // [T * B * 5]
    pub logp_h: CudaSlice<f32>,           // [T * B]
    pub logp_g: CudaSlice<f32>,           // [T * B]
    pub v_proxy: CudaSlice<f32>,          // [T * B]
    pub v_canon: CudaSlice<f32>,          // [T * B]
    pub rew_h: CudaSlice<f32>,            // [T * B]
    pub rew_g: CudaSlice<f32>,            // [T * B]
    pub done: CudaSlice<f32>,             // [T * B] (0=continue, 1=terminal goal/match_done, 2=timeout trunc)
    pub wm_mask: CudaSlice<f32>,          // [T * B]
    pub act_dt: CudaSlice<f32>,           // [T * B * 12]
    pub wm_tgt: CudaSlice<f32>,           // [T * B * 20]
    pub beh_cls: CudaSlice<u8>,           // [T * B]
    // On-policy Kickstarting RL teacher targets (~4.5 MiB VRAM; strictly unused when ks_teacher_coef == 0)
    pub ks_cont_u01: CudaSlice<f32>,      // [T * B * 6]
    pub ks_cmask_u8: CudaSlice<u8>,       // [T * B * 6]
    pub ks_bin_tgt: CudaSlice<f32>,       // [T * B * 5]
    pub ks_bmask_u8: CudaSlice<u8>,       // [T * B * 5]

    // GAE outputs in [T * B] layout + scratch [B * T] buffers
    pub adv_h: CudaSlice<f32>,
    pub ret_h: CudaSlice<f32>,
    pub adv_g: CudaSlice<f32>,
    pub ret_g: CudaSlice<f32>,
    bt_rew: CudaSlice<f32>,
    bt_val: CudaSlice<f32>,
    bt_done: CudaSlice<f32>,
    bt_dt: CudaSlice<f32>,
    bt_adv: CudaSlice<f32>,
    bt_ret: CudaSlice<f32>,
}

impl GpuRolloutBuffer {
    pub fn new(env: &CudaEnv, t_steps: usize, b_agents: usize) -> Result<Self> {
        let tb = t_steps * b_agents;
        let x_bf16 = env.alloc_bf16(tb * N_TOKENS * ENC_IN_DIM)?;
        let types_u8 = env.stream.alloc_zeros::<u8>(tb * N_TOKENS)?;
        let mask_u8 = env.stream.alloc_zeros::<u8>(tb * N_TOKENS)?;
        let z_bf16 = env.alloc_bf16(tb * D_MODEL)?;
        let hego_bf16 = env.alloc_bf16(tb * H_EGO_DIM)?;
        let dt = env.alloc_f32(tb)?;
        let cont_u01 = env.alloc_f32(tb * ACTOR_CONT)?;
        let prev_mu = env.alloc_f32(tb * ACTOR_CONT)?;
        let cont_mask_u8 = env.stream.alloc_zeros::<u8>(tb * ACTOR_CONT)?;
        let bin_taken = env.alloc_f32(tb * ACTOR_BIN)?;
        let bin_mask_u8 = env.stream.alloc_zeros::<u8>(tb * ACTOR_BIN)?;
        let logp_h = env.alloc_f32(tb)?;
        let logp_g = env.alloc_f32(tb)?;
        let v_proxy = env.alloc_f32(tb)?;
        let v_canon = env.alloc_f32(tb)?;
        let rew_h = env.alloc_f32(tb)?;
        let rew_g = env.alloc_f32(tb)?;
        let done = env.alloc_f32(tb)?;
        let wm_mask = env.alloc_f32(tb)?;
        let act_dt = env.alloc_f32(tb * WORLD_AUX_DIM)?;
        let wm_tgt = env.alloc_f32(tb * WORLD_PRED_DIM)?;
        let beh_cls = env.stream.alloc_zeros::<u8>(tb)?;
        let ks_cont_u01 = env.alloc_f32(tb * ACTOR_CONT)?;
        let ks_cmask_u8 = env.stream.alloc_zeros::<u8>(tb * ACTOR_CONT)?;
        let ks_bin_tgt = env.alloc_f32(tb * ACTOR_BIN)?;
        let ks_bmask_u8 = env.stream.alloc_zeros::<u8>(tb * ACTOR_BIN)?;

        let adv_h = env.alloc_f32(tb)?;
        let ret_h = env.alloc_f32(tb)?;
        let adv_g = env.alloc_f32(tb)?;
        let ret_g = env.alloc_f32(tb)?;
        let bt_rew = env.alloc_f32(tb)?;
        let bt_val = env.alloc_f32(tb)?;
        let bt_done = env.alloc_f32(tb)?;
        let bt_dt = env.alloc_f32(tb)?;
        let bt_adv = env.alloc_f32(tb)?;
        let bt_ret = env.alloc_f32(tb)?;

        let vram_bytes = tb
            * (N_TOKENS * ENC_IN_DIM * 2
                + N_TOKENS * 2
                + D_MODEL * 2
                + H_EGO_DIM * 2
                + (ACTOR_CONT * 2 + ACTOR_BIN + WORLD_AUX_DIM + WORLD_PRED_DIM + 20) * 4
                + ACTOR_BIN
                + 1);

        Ok(Self {
            t_steps,
            b_agents,
            vram_bytes,
            x_bf16,
            types_u8,
            mask_u8,
            z_bf16,
            hego_bf16,
            dt,
            cont_u01,
            prev_mu,
            cont_mask_u8,
            bin_taken,
            bin_mask_u8,
            logp_h,
            logp_g,
            v_proxy,
            v_canon,
            rew_h,
            rew_g,
            done,
            wm_mask,
            act_dt,
            wm_tgt,
            beh_cls,
            ks_cont_u01,
            ks_cmask_u8,
            ks_bin_tgt,
            ks_bmask_u8,
            adv_h,
            ret_h,
            adv_g,
            ret_g,
            bt_rew,
            bt_val,
            bt_done,
            bt_dt,
            bt_adv,
            bt_ret,
        })
    }

    pub fn total_transitions(&self) -> usize {
        self.t_steps * self.b_agents
    }

    pub fn vram_mib(&self) -> f64 {
        self.vram_bytes as f64 / (1024.0 * 1024.0)
    }

    /// Compute continuous-time variable-`dt` GAE (`exp(-rho * dt)`) in parallel for BOTH
    /// Habit (`rho_H = 0.25`) and Sovereign (`rho_G`, stage-scheduled to `0.015` in S4/S5!) on GPU
    /// across a contiguous `[slot_t_offset .. slot_t_offset + slot_t_steps]` slice of a ring buffer!
    #[allow(clippy::too_many_arguments)]
    pub fn compute_dual_ct_gae_slot_with_rho(
        &mut self,
        env: &CudaEnv,
        kernels: &KernelBank,
        ops: &GpuRolloutOps,
        slot_t_offset: usize,
        slot_t_steps: usize,
        bootstrap_v_proxy: &CudaSlice<f32>,
        bootstrap_v_canon: &CudaSlice<f32>,
        rho_g: f32,
        gae_lambda: f32,
        normalize_adv: bool,
    ) -> Result<()> {
        let (t, b) = (slot_t_steps, self.b_agents);
        ensure!(slot_t_offset + t <= self.t_steps, "GAE slot out of bounds");
        let r0 = slot_t_offset * b;
        let r1 = r0 + t * b;
        let bt_len = t * b;

        ops.transpose_tb_to_bt(env, t, b, &self.done.slice(r0..r1), &mut self.bt_done.slice_mut(0..bt_len))?;
        ops.transpose_tb_to_bt(env, t, b, &self.dt.slice(r0..r1), &mut self.bt_dt.slice_mut(0..bt_len))?;

        // Habit GAE (rho_H = 0.25)
        ops.transpose_tb_to_bt(env, t, b, &self.rew_h.slice(r0..r1), &mut self.bt_rew.slice_mut(0..bt_len))?;
        ops.transpose_tb_to_bt(env, t, b, &self.v_proxy.slice(r0..r1), &mut self.bt_val.slice_mut(0..bt_len))?;
        kernels.ct_gae_variable_dt(
            env,
            &self.bt_rew.slice(0..bt_len),
            &self.bt_val.slice(0..bt_len),
            bootstrap_v_proxy,
            &self.bt_done.slice(0..bt_len),
            &self.bt_dt.slice(0..bt_len),
            &mut self.bt_adv.slice_mut(0..bt_len),
            &mut self.bt_ret.slice_mut(0..bt_len),
            b,
            t,
            RHO_HABIT_DISCOUNT,
            gae_lambda,
        )?;
        ops.transpose_bt_to_tb(env, t, b, &self.bt_adv.slice(0..bt_len), &mut self.adv_h.slice_mut(r0..r1))?;
        ops.transpose_bt_to_tb(env, t, b, &self.bt_ret.slice(0..bt_len), &mut self.ret_h.slice_mut(r0..r1))?;

        // Sovereign GAE (stage-scheduled rho_G -> 0.015 in S4/S5, strictly proxy-masked!)
        ops.transpose_tb_to_bt(env, t, b, &self.rew_g.slice(r0..r1), &mut self.bt_rew.slice_mut(0..bt_len))?;
        ops.transpose_tb_to_bt(env, t, b, &self.v_canon.slice(r0..r1), &mut self.bt_val.slice_mut(0..bt_len))?;
        kernels.ct_gae_variable_dt(
            env,
            &self.bt_rew.slice(0..bt_len),
            &self.bt_val.slice(0..bt_len),
            bootstrap_v_canon,
            &self.bt_done.slice(0..bt_len),
            &self.bt_dt.slice(0..bt_len),
            &mut self.bt_adv.slice_mut(0..bt_len),
            &mut self.bt_ret.slice_mut(0..bt_len),
            b,
            t,
            rho_g,
            gae_lambda,
        )?;
        ops.transpose_bt_to_tb(env, t, b, &self.bt_adv.slice(0..bt_len), &mut self.adv_g.slice_mut(r0..r1))?;
        ops.transpose_bt_to_tb(env, t, b, &self.bt_ret.slice(0..bt_len), &mut self.ret_g.slice_mut(r0..r1))?;

        if normalize_adv {
            for adv in [&mut self.adv_h, &mut self.adv_g] {
                let mut view = adv.slice_mut(r0..r1);
                let host = env.stream.clone_dtoh(&view)?;
                let n = host.len().max(1) as f64;
                let mean = host.iter().map(|&v| v as f64).sum::<f64>() / n;
                let var = host.iter().map(|&v| (v as f64 - mean).powi(2)).sum::<f64>() / n;
                let inv_std = 1.0 / (var.sqrt() as f32 + 1e-6);
                let ni = host.len() as i32;
                let mean_f = mean as f32;
                let cfg = LaunchConfig {
                    grid_dim: (host.len().div_ceil(256) as u32, 1, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                };
                unsafe {
                    env.stream
                        .launch_builder(&ops.fn_norm_inplace)
                        .arg(&ni)
                        .arg(&mean_f)
                        .arg(&inv_std)
                        .arg(&mut view)
                        .launch(cfg)?;
                }
            }
        }
        Ok(())
    }

    /// Normalize `adv_h` and `adv_g` strictly WITHIN each opponent slice `(b_start..b_end)`
    /// so mixed-strength arenas (e.g. `SelfPlay` vs stronger boss) NEVER poison each other's advantage sign!
    pub fn normalize_adv_per_slice(
        &mut self,
        env: &CudaEnv,
        slot_t_offset: usize,
        slot_t_steps: usize,
        agent_ranges: &[(usize, usize)],
    ) -> Result<()> {
        let (t, b) = (slot_t_steps, self.b_agents);
        ensure!(slot_t_offset + t <= self.t_steps, "GAE norm slot out of bounds");
        let r0 = slot_t_offset * b;
        let r1 = r0 + t * b;
        for adv in [&mut self.adv_h, &mut self.adv_g] {
            let mut view = adv.slice_mut(r0..r1);
            let mut host = env.stream.clone_dtoh(&view)?;
            for &(b0, b1) in agent_ranges {
                let b0 = b0.min(b);
                let b1 = b1.min(b);
                if b1 <= b0 {
                    continue;
                }
                let mut sum = 0.0_f64;
                let mut cnt = 0usize;
                for ti in 0..t {
                    let row = ti * b;
                    for bi in b0..b1 {
                        sum += host[row + bi] as f64;
                        cnt += 1;
                    }
                }
                if cnt == 0 {
                    continue;
                }
                let mean = sum / cnt as f64;
                let mut var = 0.0_f64;
                for ti in 0..t {
                    let row = ti * b;
                    for bi in b0..b1 {
                        let d = host[row + bi] as f64 - mean;
                        var += d * d;
                    }
                }
                let inv_std = 1.0 / ((var / cnt as f64).sqrt() as f32 + 1e-6);
                let mean_f = mean as f32;
                for ti in 0..t {
                    let row = ti * b;
                    for bi in b0..b1 {
                        host[row + bi] = (host[row + bi] - mean_f) * inv_std;
                    }
                }
            }
            env.stream.memcpy_htod(&host, &mut view)?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn compute_dual_ct_gae_slot(
        &mut self,
        env: &CudaEnv,
        kernels: &KernelBank,
        ops: &GpuRolloutOps,
        slot_t_offset: usize,
        slot_t_steps: usize,
        bootstrap_v_proxy: &CudaSlice<f32>,
        bootstrap_v_canon: &CudaSlice<f32>,
        gae_lambda: f32,
        normalize_adv: bool,
    ) -> Result<()> {
        self.compute_dual_ct_gae_slot_with_rho(
            env,
            kernels,
            ops,
            slot_t_offset,
            slot_t_steps,
            bootstrap_v_proxy,
            bootstrap_v_canon,
            RHO_SOVEREIGN_DISCOUNT,
            gae_lambda,
            normalize_adv,
        )
    }

    /// Compute continuous-time variable-`dt` GAE (`exp(-rho * dt)`) in parallel for BOTH
    /// Habit (`rho_H = 0.25`) and Sovereign (`rho_G = 0.015`, strictly proxy-masked!) on GPU!
    pub fn compute_dual_ct_gae(
        &mut self,
        env: &CudaEnv,
        kernels: &KernelBank,
        ops: &GpuRolloutOps,
        bootstrap_v_proxy: &CudaSlice<f32>,
        bootstrap_v_canon: &CudaSlice<f32>,
        gae_lambda: f32,
        normalize_adv: bool,
    ) -> Result<()> {
        let t = self.t_steps;
        self.compute_dual_ct_gae_slot(
            env,
            kernels,
            ops,
            0,
            t,
            bootstrap_v_proxy,
            bootstrap_v_canon,
            gae_lambda,
            normalize_adv,
        )
    }
}

/// Pre-allocated GPU minibatch workspace for zero-churn S0 & CT-PPO training.
pub(crate) struct GpuMinibatchScratch {
    pub(crate) mb: usize,
    pub(crate) indices: CudaSlice<i32>,
    pub(crate) input: BrainInputBatch,
    pub(crate) hego: CudaSlice<f32>,
    pub(crate) cont_u01: CudaSlice<f32>,
    pub(crate) prev_mu: CudaSlice<f32>,
    pub(crate) cont_mask: CudaSlice<u32>,
    pub(crate) bin_taken: CudaSlice<f32>,
    pub(crate) bin_mask: CudaSlice<u32>,
    pub(crate) old_logp_h: CudaSlice<f32>,
    pub(crate) old_logp_g: CudaSlice<f32>,
    pub(crate) adv_h: CudaSlice<f32>,
    pub(crate) ret_h: CudaSlice<f32>,
    pub(crate) adv_g: CudaSlice<f32>,
    pub(crate) ret_g: CudaSlice<f32>,
    pub(crate) wm_mask: CudaSlice<f32>,
    pub(crate) act_dt: CudaSlice<f32>,
    pub(crate) wm_tgt: CudaSlice<f32>,
    pub(crate) raw_ab: CudaSlice<f32>,
    pub(crate) bin_logits: CudaSlice<f32>,
    pub(crate) d_raw_ab: CudaSlice<f32>,
    pub(crate) d_bin_logits: CudaSlice<f32>,
    pub(crate) d_actor_h: CudaSlice<f32>,
    pub(crate) d_actor_g: CudaSlice<f32>,
    pub(crate) d_cp: CudaSlice<f32>,
    pub(crate) d_cc: CudaSlice<f32>,
    pub(crate) d_wm: CudaSlice<f32>,
    pub(crate) ev_tmp: CudaSlice<f32>,
    pub(crate) loss_tmp: CudaSlice<f32>,
    pub(crate) logp_tmp: CudaSlice<f32>,
    pub(crate) ent_tmp: CudaSlice<f32>,
    pub(crate) clip_tmp: CudaSlice<f32>,
    pub(crate) ks_cont_u01: CudaSlice<f32>,
    pub(crate) ks_cmask: CudaSlice<u32>,
    pub(crate) ks_bin_tgt: CudaSlice<f32>,
    pub(crate) ks_bmask: CudaSlice<u32>,
}

impl GpuMinibatchScratch {
    pub(crate) fn new(env: &CudaEnv, mb: usize) -> Result<Self> {
        Ok(Self {
            mb,
            indices: env.stream.alloc_zeros::<i32>(mb)?,
            input: BrainInputBatch::alloc_empty(env, mb)?,
            hego: env.alloc_f32(mb * H_EGO_DIM)?,
            cont_u01: env.alloc_f32(mb * ACTOR_CONT)?,
            prev_mu: env.alloc_f32(mb * ACTOR_CONT)?,
            cont_mask: env.alloc_u32(mb * ACTOR_CONT)?,
            bin_taken: env.alloc_f32(mb * ACTOR_BIN)?,
            bin_mask: env.alloc_u32(mb * ACTOR_BIN)?,
            old_logp_h: env.alloc_f32(mb)?,
            old_logp_g: env.alloc_f32(mb)?,
            adv_h: env.alloc_f32(mb)?,
            ret_h: env.alloc_f32(mb)?,
            adv_g: env.alloc_f32(mb)?,
            ret_g: env.alloc_f32(mb)?,
            wm_mask: env.alloc_f32(mb)?,
            act_dt: env.alloc_f32(mb * WORLD_AUX_DIM)?,
            wm_tgt: env.alloc_f32(mb * WORLD_PRED_DIM)?,
            raw_ab: env.alloc_f32(mb * 2 * ACTOR_CONT)?,
            bin_logits: env.alloc_f32(mb * ACTOR_BIN)?,
            d_raw_ab: env.alloc_f32(mb * 2 * ACTOR_CONT)?,
            d_bin_logits: env.alloc_f32(mb * ACTOR_BIN)?,
            d_actor_h: env.alloc_f32(mb * ACTOR_OUT)?,
            d_actor_g: env.alloc_f32(mb * ACTOR_OUT)?,
            d_cp: env.alloc_f32(mb * CRITIC_BINS)?,
            d_cc: env.alloc_f32(mb * CRITIC_BINS)?,
            d_wm: env.alloc_f32(mb * WORLD_PRED_DIM)?,
            ev_tmp: env.alloc_f32(mb)?,
            loss_tmp: env.alloc_f32(mb)?,
            logp_tmp: env.alloc_f32(mb)?,
            ent_tmp: env.alloc_f32(mb)?,
            clip_tmp: env.alloc_f32(mb)?,
            ks_cont_u01: env.alloc_f32(mb * ACTOR_CONT)?,
            ks_cmask: env.alloc_u32(mb * ACTOR_CONT)?,
            ks_bin_tgt: env.alloc_f32(mb * ACTOR_BIN)?,
            ks_bmask: env.alloc_u32(mb * ACTOR_BIN)?,
        })
    }

    pub(crate) fn gather_ks_from(
        &mut self,
        env: &CudaEnv,
        ops: &GpuRolloutOps,
        buf: &GpuRolloutBuffer,
    ) -> Result<()> {
        let mbi = self.mb as i32;
        let cfg = LaunchConfig {
            grid_dim: (self.mb.div_ceil(128) as u32, 1, 1),
            block_dim: (128, 1, 1),
            shared_mem_bytes: 0,
        };
        unsafe {
            env.stream
                .launch_builder(&ops.fn_gather_ks_mb)
                .arg(&mbi)
                .arg(&self.indices)
                .arg(&buf.ks_cont_u01)
                .arg(&buf.ks_cmask_u8)
                .arg(&buf.ks_bin_tgt)
                .arg(&buf.ks_bmask_u8)
                .arg(&mut self.ks_cont_u01)
                .arg(&mut self.ks_cmask)
                .arg(&mut self.ks_bin_tgt)
                .arg(&mut self.ks_bmask)
                .launch(cfg)?;
        }
        Ok(())
    }

    pub(crate) fn gather_from(
        &mut self,
        env: &CudaEnv,
        ops: &GpuRolloutOps,
        buf: &GpuRolloutBuffer,
        host_idx: &[i32],
    ) -> Result<()> {
        ensure!(host_idx.len() == self.mb);
        env.stream.memcpy_htod(host_idx, &mut self.indices)?;
        let mbi = self.mb as i32;
        let cfg = LaunchConfig {
            grid_dim: (self.mb as u32, 1, 1),
            block_dim: (128, 1, 1),
            shared_mem_bytes: 0,
        };
        unsafe {
            env.stream
                .launch_builder(&ops.fn_gather_mb)
                .arg(&mbi)
                .arg(&self.indices)
                .arg(&buf.x_bf16)
                .arg(&buf.types_u8)
                .arg(&buf.mask_u8)
                .arg(&buf.z_bf16)
                .arg(&buf.hego_bf16)
                .arg(&buf.dt)
                .arg(&buf.cont_u01)
                .arg(&buf.prev_mu)
                .arg(&buf.cont_mask_u8)
                .arg(&buf.bin_taken)
                .arg(&buf.bin_mask_u8)
                .arg(&buf.logp_h)
                .arg(&buf.logp_g)
                .arg(&buf.adv_h)
                .arg(&buf.ret_h)
                .arg(&buf.adv_g)
                .arg(&buf.ret_g)
                .arg(&buf.wm_mask)
                .arg(&buf.act_dt)
                .arg(&buf.wm_tgt)
                .arg(&mut self.input.x_in)
                .arg(&mut self.input.entity_types)
                .arg(&mut self.input.valid_mask)
                .arg(&mut self.input.z_prev)
                .arg(&mut self.hego)
                .arg(&mut self.input.dt_e)
                .arg(&mut self.cont_u01)
                .arg(&mut self.prev_mu)
                .arg(&mut self.cont_mask)
                .arg(&mut self.bin_taken)
                .arg(&mut self.bin_mask)
                .arg(&mut self.old_logp_h)
                .arg(&mut self.old_logp_g)
                .arg(&mut self.adv_h)
                .arg(&mut self.ret_h)
                .arg(&mut self.adv_g)
                .arg(&mut self.ret_g)
                .arg(&mut self.wm_mask)
                .arg(&mut self.act_dt)
                .arg(&mut self.wm_tgt)
                .launch(cfg)?;
        }
        Ok(())
    }

    /// Head-only minibatch gather (`hego`, `ret_h`, `ret_g`) for cached-`h_ego` critic refinement;
    /// skips copying the `32×68` BF16 observation tokens and action/WM buffers (~4.8× less VRAM traffic).
    pub(crate) fn gather_hego_ret_from(
        &mut self,
        env: &CudaEnv,
        ops: &GpuRolloutOps,
        buf: &GpuRolloutBuffer,
        host_idx: &[i32],
    ) -> Result<()> {
        ensure!(host_idx.len() == self.mb);
        env.stream.memcpy_htod(host_idx, &mut self.indices)?;
        let mbi = self.mb as i32;
        let cfg = LaunchConfig {
            grid_dim: (self.mb as u32, 1, 1),
            block_dim: (128, 1, 1),
            shared_mem_bytes: 0,
        };
        unsafe {
            env.stream
                .launch_builder(&ops.fn_gather_hego_ret_mb)
                .arg(&mbi)
                .arg(&self.indices)
                .arg(&buf.hego_bf16)
                .arg(&buf.ret_h)
                .arg(&buf.ret_g)
                .arg(&mut self.hego)
                .arg(&mut self.ret_h)
                .arg(&mut self.ret_g)
                .launch(cfg)?;
        }
        Ok(())
    }
}

/// Active car index lists for a `GpuArenaBatch` (`Blue` = slots `0..ts`, `Orange` = slots `3..3+ts`).
pub fn collect_team_car_indices(team_sizes: &[u32]) -> (Vec<i32>, Vec<i32>) {
    let mut blue = Vec::with_capacity(team_sizes.len() * 2);
    let mut orange = Vec::with_capacity(team_sizes.len() * 2);
    for (a, &ts_raw) in team_sizes.iter().enumerate() {
        let ts = (ts_raw as usize).clamp(1, 3);
        for s in 0..ts {
            blue.push((a * MAX_CARS_PER_ARENA + s) as i32);
            orange.push((a * MAX_CARS_PER_ARENA + 3 + s) as i32);
        }
    }
    (blue, orange)
}

/// Build `70% 2v2 / 20% 1v1 / 10% 3v3` arena team sizes matching `GpuArenaBatch::new_curriculum_mix`.
pub fn curriculum_mix_team_sizes(n_arenas: usize) -> Vec<u32> {
    (0..n_arenas)
        .map(|i| {
            let p = i % 10;
            if p < 7 {
                2u32
            } else if p < 9 {
                1u32
            } else {
                3u32
            }
        })
        .collect()
}

// =========================================================================
// Opponent Specification for Parallel GPU Rollouts & Full 5-Min Evaluation
// =========================================================================

/// Opponent running on Orange team (or a slice of arenas) during GPU rollouts/evals.
pub enum GpuBrainOpponent<'a> {
    /// Calibrated GPU corpus boss (`requv7-apex`, `glaze-2s-147b`, `mechanoid-latest`, etc.)
    CorpusBoss {
        id: String,
        model: &'a CorpusModel,
        mode: ActionMode,
    },
    /// GPU `SupersonicTacticalBot`
    SupersonicTactical,
    /// Another `thrive` brain snapshot (self-play, historical snapshot, peer, or League Exploiter!)
    BrainSnapshot {
        id: String,
        snap: &'a WeightSnapshot,
        merged: &'a MergedLoopWeights,
        k_passes: usize,
        use_elite: bool,
    },
    /// Live self-play against the current training `GpuBrain` (using its merged weights)
    LiveSelfPlay { k_passes: usize },
}

impl GpuBrainOpponent<'_> {
    /// Short label for logs (`self-play`, `supersonic-tactical`, boss id, or snapshot id).
    pub fn label(&self) -> String {
        match self {
            Self::CorpusBoss { id, .. } => id.clone(),
            Self::SupersonicTactical => "supersonic-tactical".into(),
            Self::BrainSnapshot { id, .. } => id.clone(),
            Self::LiveSelfPlay { .. } => "self-play".into(),
        }
    }
}

/// Per-slice opponent assignment across arenas `[arena_start..arena_end)` for mixed league rollouts.
pub struct ArenaOpponentSlice<'a> {
    pub arena_start: usize,
    pub arena_end: usize,
    pub opponent: GpuBrainOpponent<'a>,
}
