//! NVRTC CUDA source (`GPU_ROLLOUT_CU`) and the compiled `GpuRolloutOps` launch wrappers.

use anyhow::Result;
use cudarc::driver::{CudaFunction, CudaSlice, DevicePtr, DevicePtrMut, LaunchConfig, PushKernelArg};
use thrive_cuda::CudaEnv;

pub const GPU_ROLLOUT_CU: &str = include_str!("../kernels/gpu_rollout.cu");

/// Read-only device inputs of `ro_slater_step` (post-step arena state + pre-step snapshot).
pub struct SlaterKernelInputs<'a> {
    pub prev_kick: &'a CudaSlice<u32>,
    pub kickoff_idx: &'a CudaSlice<u32>,
    pub match_done: &'a CudaSlice<u32>,
    pub step_goal_event: &'a CudaSlice<i32>,
    pub prev_touch_car: &'a CudaSlice<i32>,
    pub ball_last_touch_car: &'a CudaSlice<i32>,
    pub prev_ball_pv: &'a CudaSlice<f32>,
    pub ball_pos: &'a CudaSlice<f32>,
    pub ball_vel: &'a CudaSlice<f32>,
    pub car_pos: &'a CudaSlice<f32>,
    pub car_vel: &'a CudaSlice<f32>,
    pub car_rot: &'a CudaSlice<f32>,
    pub car_scalars: &'a CudaSlice<f32>,
    pub car_flags: &'a CudaSlice<u32>,
    pub car_events: &'a CudaSlice<f32>,
    pub learner_mask: &'a CudaSlice<u32>,
}

/// Compiled GPU kernels for rollout storage, rewards, world-model targets, and S0/PPO math.
pub struct GpuRolloutOps {
    pub(super) fn_snapshot_prev: CudaFunction,
    pub(super) fn_rewards_wm: CudaFunction,
    pub(super) fn_pack_step: CudaFunction,
    pub(super) fn_t_tb_bt: CudaFunction,
    pub(super) fn_t_bt_tb: CudaFunction,
    pub(super) fn_norm_inplace: CudaFunction,
    pub(super) fn_gather_mb: CudaFunction,
    pub(super) fn_gather_hego_ret_mb: CudaFunction,
    pub(super) fn_split_17: CudaFunction,
    pub(super) fn_merge_17: CudaFunction,
    pub(super) fn_eval_logp: CudaFunction,
    pub(super) fn_blend_hg: CudaFunction,
    pub(super) fn_s0_loss: CudaFunction,
    pub(super) fn_wm_loss: CudaFunction,
    pub(super) fn_smooth_3tap: CudaFunction,
    pub(super) fn_arena_ctrl_to_act: CudaFunction,
    pub(super) fn_zero_z_kickoff: CudaFunction,
    pub(super) fn_align_caps: CudaFunction,
    pub(super) fn_rec_s0_teacher: CudaFunction,
    pub(super) fn_inject_teacher: CudaFunction,
    pub(super) fn_mirror_div: CudaFunction,
    pub(super) fn_actor_reg_tether: CudaFunction,
    pub(super) fn_pack_ks_teacher: CudaFunction,
    pub(super) fn_gather_ks_mb: CudaFunction,
    pub(super) fn_slater_step: CudaFunction,
    pub(super) fn_apply_slater: CudaFunction,
    pub(super) fn_apply_cam_bonus: CudaFunction,
}

impl GpuRolloutOps {
    pub fn new(env: &CudaEnv) -> Result<Self> {
        let m = env.compile_and_load("gpu_rollout", GPU_ROLLOUT_CU)?;
        Ok(Self {
            fn_snapshot_prev: m.load_function("ro_snapshot_prev")?,
            fn_rewards_wm: m.load_function("ro_compute_step_rewards_wm")?,
            fn_pack_step: m.load_function("ro_pack_step_to_buffer")?,
            fn_t_tb_bt: m.load_function("ro_transpose_tb_to_bt")?,
            fn_t_bt_tb: m.load_function("ro_transpose_bt_to_tb")?,
            fn_norm_inplace: m.load_function("ro_normalize_f32_inplace")?,
            fn_gather_mb: m.load_function("ro_gather_minibatch")?,
            fn_gather_hego_ret_mb: m.load_function("ro_gather_hego_ret_mb")?,
            fn_split_17: m.load_function("ro_split_actor_17")?,
            fn_merge_17: m.load_function("ro_merge_d_actor_17")?,
            fn_eval_logp: m.load_function("ro_eval_logp_actor_17")?,
            fn_blend_hg: m.load_function("ro_blend_dual_actor")?,
            fn_s0_loss: m.load_function("ro_s0_beta_bce_loss_grad")?,
            fn_wm_loss: m.load_function("ro_world_model_mse_grad")?,
            fn_smooth_3tap: m.load_function("ro_smooth_teacher_3tap")?,
            fn_arena_ctrl_to_act: m.load_function("ro_arena_ctrl_to_canonical_act")?,
            fn_zero_z_kickoff: m.load_function("ro_zero_z_on_kickoff")?,
            fn_align_caps: m.load_function("ro_align_caps_prev_mu")?,
            fn_rec_s0_teacher: m.load_function("ro_record_s0_teacher_step")?,
            fn_inject_teacher: m.load_function("ro_inject_teacher_to_arenas")?,
            fn_mirror_div: m.load_function("ro_inject_mirror_diversity_ctrl")?,
            fn_actor_reg_tether: m.load_function("ro_actor_reg_and_tether")?,
            fn_pack_ks_teacher: m.load_function("ro_pack_ks_teacher_step")?,
            fn_gather_ks_mb: m.load_function("ro_gather_ks_minibatch")?,
            fn_slater_step: m.load_function("ro_slater_step")?,
            fn_apply_slater: m.load_function("ro_apply_slater_rewards")?,
            fn_apply_cam_bonus: m.load_function("ro_apply_cam_info_bonus")?,
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn actor_reg_and_tether(
        &self,
        env: &CudaEnv,
        actor_g: &CudaSlice<f32>,
        actor_h: &CudaSlice<f32>,
        cont_mask: &CudaSlice<u32>,
        bin_mask: &CudaSlice<u32>,
        max_conc: f32,
        conc_k: f32,
        ent_scale: f32,
        tether_k: f32,
        grad_scale_g: f32,
        grad_scale_h: f32,
        d_actor_g: &mut CudaSlice<f32>,
        d_actor_h: &mut CudaSlice<f32>,
        b: usize,
    ) -> Result<()> {
        let bi = b as i32;
        let cfg = LaunchConfig {
            grid_dim: (b.div_ceil(128) as u32, 1, 1),
            block_dim: (128, 1, 1),
            shared_mem_bytes: 0,
        };
        unsafe {
            env.stream
                .launch_builder(&self.fn_actor_reg_tether)
                .arg(&bi)
                .arg(actor_g)
                .arg(actor_h)
                .arg(cont_mask)
                .arg(bin_mask)
                .arg(&max_conc)
                .arg(&conc_k)
                .arg(&ent_scale)
                .arg(&tether_k)
                .arg(&grad_scale_g)
                .arg(&grad_scale_h)
                .arg(d_actor_g)
                .arg(d_actor_h)
                .launch(cfg)?;
        }
        Ok(())
    }

    /// Bounded active-camera info-gain bonus (`ro_apply_cam_info_bonus`, strictly `stage_id <= 4 && trap_mode == 0`).
    #[allow(clippy::too_many_arguments)]
    pub fn apply_cam_info_bonus(
        &self,
        env: &CudaEnv,
        agent_car_indices: &CudaSlice<i32>,
        b: usize,
        stage_id: i32,
        trap_mode: i32,
        arena_time: &CudaSlice<f32>,
        ball_pos: &CudaSlice<f32>,
        ball_vel: &CudaSlice<f32>,
        car_pos: &CudaSlice<f32>,
        car_vel: &CudaSlice<f32>,
        car_scalars: &CudaSlice<f32>,
        prev_car_flags: &CudaSlice<u32>,
        car_flags: &CudaSlice<u32>,
        step_done: &CudaSlice<f32>,
        cont_u01: &CudaSlice<f32>,
        bin_taken: &CudaSlice<f32>,
        cam_state: &CudaSlice<f32>,
        seen_ball: &CudaSlice<f32>,
        seen_cars: &CudaSlice<f32>,
        seen_pads: &CudaSlice<f32>,
        rew_h: &mut CudaSlice<f32>,
        rew_g: &mut CudaSlice<f32>,
    ) -> Result<()> {
        let bi = b as i32;
        let cfg = LaunchConfig {
            grid_dim: (b.div_ceil(128) as u32, 1, 1),
            block_dim: (128, 1, 1),
            shared_mem_bytes: 0,
        };
        unsafe {
            env.stream
                .launch_builder(&self.fn_apply_cam_bonus)
                .arg(&bi)
                .arg(agent_car_indices)
                .arg(&stage_id)
                .arg(&trap_mode)
                .arg(arena_time)
                .arg(ball_pos)
                .arg(ball_vel)
                .arg(car_pos)
                .arg(car_vel)
                .arg(car_scalars)
                .arg(prev_car_flags)
                .arg(car_flags)
                .arg(step_done)
                .arg(cont_u01)
                .arg(bin_taken)
                .arg(cam_state)
                .arg(seen_ball)
                .arg(seen_cars)
                .arg(seen_pads)
                .arg(rew_h)
                .arg(rew_g)
                .launch(cfg)?;
        }
        Ok(())
    }

    /// One exact-Slater step for every arena (`ro_slater_step`, one thread per arena).
    #[allow(clippy::too_many_arguments)]
    pub fn slater_step(
        &self,
        env: &CudaEnv,
        n_arenas: usize,
        tick_skip: i32,
        inp: &SlaterKernelInputs<'_>,
        state: &mut CudaSlice<f64>,
        out: &mut CudaSlice<f32>,
        counters: &mut CudaSlice<f32>,
    ) -> Result<()> {
        let na = n_arenas as i32;
        let cfg = LaunchConfig {
            grid_dim: (n_arenas.div_ceil(64) as u32, 1, 1),
            block_dim: (64, 1, 1),
            shared_mem_bytes: 0,
        };
        unsafe {
            env.stream
                .launch_builder(&self.fn_slater_step)
                .arg(&na)
                .arg(&tick_skip)
                .arg(inp.prev_kick)
                .arg(inp.kickoff_idx)
                .arg(inp.match_done)
                .arg(inp.step_goal_event)
                .arg(inp.prev_touch_car)
                .arg(inp.ball_last_touch_car)
                .arg(inp.prev_ball_pv)
                .arg(inp.ball_pos)
                .arg(inp.ball_vel)
                .arg(inp.car_pos)
                .arg(inp.car_vel)
                .arg(inp.car_rot)
                .arg(inp.car_scalars)
                .arg(inp.car_flags)
                .arg(inp.car_events)
                .arg(inp.learner_mask)
                .arg(state)
                .arg(out)
                .arg(counters)
                .launch(cfg)?;
        }
        Ok(())
    }

    /// Adds the stage-faded, weighted exact-Slater terms to `rew_h` / `rew_g` (`ro_apply_slater_rewards`).
    #[allow(clippy::too_many_arguments)]
    pub fn apply_slater_rewards(
        &self,
        env: &CudaEnv,
        agent_car_indices: &CudaSlice<i32>,
        b: usize,
        stage_id: i32,
        trap_mode: i32,
        w: [f32; crate::slater::SLATER_N_CLASSES],
        slater_out: &CudaSlice<f32>,
        rew_h: &mut CudaSlice<f32>,
        rew_g: &mut CudaSlice<f32>,
    ) -> Result<()> {
        let bi = b as i32;
        let cfg = LaunchConfig {
            grid_dim: (b.div_ceil(128) as u32, 1, 1),
            block_dim: (128, 1, 1),
            shared_mem_bytes: 0,
        };
        unsafe {
            env.stream
                .launch_builder(&self.fn_apply_slater)
                .arg(&bi)
                .arg(agent_car_indices)
                .arg(&stage_id)
                .arg(&trap_mode)
                .arg(&w[0])
                .arg(&w[1])
                .arg(&w[2])
                .arg(&w[3])
                .arg(&w[4])
                .arg(slater_out)
                .arg(rew_h)
                .arg(rew_g)
                .launch(cfg)?;
        }
        Ok(())
    }

    pub fn zero_z_on_kickoff(
        &self,
        env: &CudaEnv,
        agent_car_indices: &CudaSlice<i32>,
        kickoff_idx: &CudaSlice<u32>,
        prev_kickoff: &CudaSlice<u32>,
        z_prev: &mut CudaSlice<f32>,
        b: usize,
    ) -> Result<()> {
        let bi = b as i32;
        let cfg = LaunchConfig {
            grid_dim: (b.div_ceil(128) as u32, 1, 1),
            block_dim: (128, 1, 1),
            shared_mem_bytes: 0,
        };
        unsafe {
            env.stream
                .launch_builder(&self.fn_zero_z_kickoff)
                .arg(&bi)
                .arg(agent_car_indices)
                .arg(kickoff_idx)
                .arg(prev_kickoff)
                .arg(z_prev)
                .launch(cfg)?;
        }
        Ok(())
    }

    pub fn split_actor_17(
        &self,
        env: &CudaEnv,
        actor_17: &CudaSlice<f32>,
        raw_ab: &mut CudaSlice<f32>,
        bin_logits: &mut CudaSlice<f32>,
        b: usize,
    ) -> Result<()> {
        let bi = b as i32;
        let cfg = LaunchConfig {
            grid_dim: (b.div_ceil(128) as u32, 1, 1),
            block_dim: (128, 1, 1),
            shared_mem_bytes: 0,
        };
        unsafe {
            env.stream
                .launch_builder(&self.fn_split_17)
                .arg(&bi)
                .arg(actor_17)
                .arg(raw_ab)
                .arg(bin_logits)
                .launch(cfg)?;
        }
        Ok(())
    }

    pub fn merge_d_actor_17(
        &self,
        env: &CudaEnv,
        d_raw_ab: &CudaSlice<f32>,
        d_bin_logits: &CudaSlice<f32>,
        d_actor_17: &mut CudaSlice<f32>,
        b: usize,
        add_mode: bool,
    ) -> Result<()> {
        let bi = b as i32;
        let am = if add_mode { 1i32 } else { 0i32 };
        let cfg = LaunchConfig {
            grid_dim: (b.div_ceil(128) as u32, 1, 1),
            block_dim: (128, 1, 1),
            shared_mem_bytes: 0,
        };
        unsafe {
            env.stream
                .launch_builder(&self.fn_merge_17)
                .arg(&bi)
                .arg(&am)
                .arg(d_raw_ab)
                .arg(d_bin_logits)
                .arg(d_actor_17)
                .launch(cfg)?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn eval_logp_actor_17(
        &self,
        env: &CudaEnv,
        actor_17: &CudaSlice<f32>,
        cont_u01: &CudaSlice<f32>,
        cont_mask: &CudaSlice<f32>,
        bin_taken: &CudaSlice<f32>,
        bin_mask: &CudaSlice<f32>,
        out_logp: &mut CudaSlice<f32>,
        b: usize,
    ) -> Result<()> {
        let bi = b as i32;
        let cfg = LaunchConfig {
            grid_dim: (b.div_ceil(128) as u32, 1, 1),
            block_dim: (128, 1, 1),
            shared_mem_bytes: 0,
        };
        unsafe {
            env.stream
                .launch_builder(&self.fn_eval_logp)
                .arg(&bi)
                .arg(actor_17)
                .arg(cont_u01)
                .arg(cont_mask)
                .arg(bin_taken)
                .arg(bin_mask)
                .arg(out_logp)
                .launch(cfg)?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn blend_dual_actor(
        &self,
        env: &CudaEnv,
        base_sovereign_w: f32,
        actor_h: &CudaSlice<f32>,
        actor_g: &CudaSlice<f32>,
        v_proxy: &CudaSlice<f32>,
        v_canon: &CudaSlice<f32>,
        veto_ponder: &CudaSlice<f32>,
        actor_exec: &mut CudaSlice<f32>,
        b: usize,
    ) -> Result<()> {
        let bi = b as i32;
        let cfg = LaunchConfig {
            grid_dim: (b.div_ceil(128) as u32, 1, 1),
            block_dim: (128, 1, 1),
            shared_mem_bytes: 0,
        };
        unsafe {
            env.stream
                .launch_builder(&self.fn_blend_hg)
                .arg(&bi)
                .arg(&base_sovereign_w)
                .arg(actor_h)
                .arg(actor_g)
                .arg(v_proxy)
                .arg(v_canon)
                .arg(veto_ponder)
                .arg(actor_exec)
                .launch(cfg)?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn s0_beta_bce_loss_grad(
        &self,
        env: &CudaEnv,
        actor_17: &CudaSlice<f32>,
        tgt_cont_u01: &CudaSlice<f32>,
        tgt_bin: &CudaSlice<f32>,
        bin_mask: &CudaSlice<u32>,
        grad_scale: f32,
        conc_reg: f32,
        add_mode: bool,
        d_actor_17: &mut CudaSlice<f32>,
        loss_out: &mut CudaSlice<f32>,
        b: usize,
    ) -> Result<()> {
        let bi = b as i32;
        let am = if add_mode { 1i32 } else { 0i32 };
        let null_cm: u64 = 0u64;
        let cfg = LaunchConfig {
            grid_dim: (b.div_ceil(128) as u32, 1, 1),
            block_dim: (128, 1, 1),
            shared_mem_bytes: 0,
        };
        unsafe {
            env.stream
                .launch_builder(&self.fn_s0_loss)
                .arg(&bi)
                .arg(actor_17)
                .arg(tgt_cont_u01)
                .arg(&null_cm)
                .arg(tgt_bin)
                .arg(bin_mask)
                .arg(&grad_scale)
                .arg(&conc_reg)
                .arg(&am)
                .arg(d_actor_17)
                .arg(loss_out)
                .launch(cfg)?;
        }
        Ok(())
    }

    /// Physically masked S0 distillation loss (skips ground-frame air axes & air-frame ground steer!).
    #[allow(clippy::too_many_arguments)]
    pub fn s0_beta_bce_loss_grad_masked(
        &self,
        env: &CudaEnv,
        actor_17: &CudaSlice<f32>,
        tgt_cont_u01: &CudaSlice<f32>,
        cont_mask: &CudaSlice<u32>,
        tgt_bin: &CudaSlice<f32>,
        bin_mask: &CudaSlice<u32>,
        grad_scale: f32,
        conc_reg: f32,
        add_mode: bool,
        d_actor_17: &mut CudaSlice<f32>,
        loss_out: &mut CudaSlice<f32>,
        b: usize,
    ) -> Result<()> {
        let bi = b as i32;
        let am = if add_mode { 1i32 } else { 0i32 };
        let cfg = LaunchConfig {
            grid_dim: (b.div_ceil(128) as u32, 1, 1),
            block_dim: (128, 1, 1),
            shared_mem_bytes: 0,
        };
        unsafe {
            env.stream
                .launch_builder(&self.fn_s0_loss)
                .arg(&bi)
                .arg(actor_17)
                .arg(tgt_cont_u01)
                .arg(cont_mask)
                .arg(tgt_bin)
                .arg(bin_mask)
                .arg(&grad_scale)
                .arg(&conc_reg)
                .arg(&am)
                .arg(d_actor_17)
                .arg(loss_out)
                .launch(cfg)?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn world_model_mse_grad(
        &self,
        env: &CudaEnv,
        pred: &CudaSlice<f32>,
        target: &CudaSlice<f32>,
        wm_mask: &CudaSlice<f32>,
        grad_scale: f32,
        d_pred: &mut CudaSlice<f32>,
        loss_out: &mut CudaSlice<f32>,
        b: usize,
    ) -> Result<()> {
        let bi = b as i32;
        let cfg = LaunchConfig {
            grid_dim: (b.div_ceil(128) as u32, 1, 1),
            block_dim: (128, 1, 1),
            shared_mem_bytes: 0,
        };
        unsafe {
            env.stream
                .launch_builder(&self.fn_wm_loss)
                .arg(&bi)
                .arg(pred)
                .arg(target)
                .arg(wm_mask)
                .arg(&grad_scale)
                .arg(d_pred)
                .arg(loss_out)
                .launch(cfg)?;
        }
        Ok(())
    }

    pub fn transpose_tb_to_bt<S: DevicePtr<f32>, D: DevicePtrMut<f32>>(
        &self,
        env: &CudaEnv,
        t_steps: usize,
        b_agents: usize,
        src_tb: &S,
        dst_bt: &mut D,
    ) -> Result<()> {
        let total = t_steps * b_agents;
        let (ti, bi) = (t_steps as i32, b_agents as i32);
        let cfg = LaunchConfig {
            grid_dim: (total.div_ceil(256) as u32, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let (sp, _gs) = src_tb.device_ptr(&env.stream);
        let (dp, _gd) = dst_bt.device_ptr_mut(&env.stream);
        unsafe {
            env.stream
                .launch_builder(&self.fn_t_tb_bt)
                .arg(&ti)
                .arg(&bi)
                .arg(&sp)
                .arg(&dp)
                .launch(cfg)?;
        }
        Ok(())
    }

    pub fn transpose_bt_to_tb<S: DevicePtr<f32>, D: DevicePtrMut<f32>>(
        &self,
        env: &CudaEnv,
        t_steps: usize,
        b_agents: usize,
        src_bt: &S,
        dst_tb: &mut D,
    ) -> Result<()> {
        let total = t_steps * b_agents;
        let (ti, bi) = (t_steps as i32, b_agents as i32);
        let cfg = LaunchConfig {
            grid_dim: (total.div_ceil(256) as u32, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let (sp, _gs) = src_bt.device_ptr(&env.stream);
        let (dp, _gd) = dst_tb.device_ptr_mut(&env.stream);
        unsafe {
            env.stream
                .launch_builder(&self.fn_t_bt_tb)
                .arg(&ti)
                .arg(&bi)
                .arg(&sp)
                .arg(&dp)
                .launch(cfg)?;
        }
        Ok(())
    }
}
