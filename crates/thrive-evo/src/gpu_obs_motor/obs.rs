//! Rust side of the GPU canonical 28-entity X-mirror observation builder: perception delay ring,
//! `110°` FOV + occlusion active vision, and vision telemetry readback.

use anyhow::{Result, ensure};
use cudarc::driver::{CudaSlice, LaunchConfig, PushKernelArg};
use thrive_brain::BrainInputBatch;
use thrive_sim::GpuArenaBatch;

use super::GpuVisionMotorBatch;

impl GpuVisionMotorBatch {
    fn launch_push_ring(&mut self, arenas: &GpuArenaBatch, only_on_reset: bool) -> Result<()> {
        let n_arenas_i = self.n_arenas as i32;
        let only_reset_i = if only_on_reset { 1i32 } else { 0i32 };
        let cfg = LaunchConfig {
            grid_dim: (self.n_arenas.div_ceil(128) as u32, 1, 1),
            block_dim: (128, 1, 1),
            shared_mem_bytes: 0,
        };
        unsafe {
            self.env
                .stream
                .launch_builder(&self.fn_push_ring)
                .arg(&n_arenas_i)
                .arg(&only_reset_i)
                .arg(&arenas.arena_time)
                .arg(&arenas.kickoff_idx)
                .arg(&arenas.ball_pos)
                .arg(&arenas.ball_vel)
                .arg(&arenas.car_pos)
                .arg(&arenas.car_vel)
                .arg(&mut self.last_kickoff_seen)
                .arg(&mut self.ring_head)
                .arg(&mut self.ring_len)
                .arg(&mut self.ring_time)
                .arg(&mut self.ring_ball)
                .arg(&mut self.ring_cars)
                .arg(&mut self.cam_state)
                .arg(&mut self.own_glide)
                .arg(&mut self.seen_ball)
                .arg(&mut self.seen_cars)
                .arg(&mut self.seen_pads)
                .arg(&mut self.motor_axes)
                .arg(&mut self.motor_btns)
                .arg(&mut self.motor_meta)
                .launch(cfg)?;
        }
        Ok(())
    }

    /// Push live arena kinematics into the perception delay ring and handle kickoff resets.
    pub fn push_delay_ring(&mut self, arenas: &GpuArenaBatch) -> Result<()> {
        self.launch_push_ring(arenas, false)
    }

    /// Flush post-step kickoff/curriculum resets for any arena whose `kickoff_idx` advanced
    /// after the last `push_delay_ring` (e.g. on tick `k = 7`), without pushing a duplicate
    /// delay-ring frame for unchanged arenas.
    pub fn flush_post_step_resets(&mut self, arenas: &GpuArenaBatch) -> Result<()> {
        self.launch_push_ring(arenas, true)
    }

    /// Update active vision (`110°` FOV + occlusion + dual-channel delay ring when `self.use_elite`)
    /// and write canonical `[B, 32, 68]` observations directly into `brain_in` + `mirror_x_out`.
    #[allow(clippy::too_many_arguments)]
    pub fn update_vision_and_build_obs(
        &mut self,
        arenas: &GpuArenaBatch,
        agent_car_indices: &CudaSlice<i32>,
        n_agents: usize,
        dt_event_secs: f32,
        event_bucket: i32,
        brain_in: &mut BrainInputBatch,
        mirror_x_out: &mut CudaSlice<u32>,
    ) -> Result<()> {
        ensure!(n_agents <= brain_in.batch_size, "n_agents > brain_in.batch_size");
        ensure!(n_agents <= mirror_x_out.len(), "n_agents > mirror_x_out.len()");
        let n_agents_i = n_agents as i32;
        let elite_i = if self.use_elite { 1i32 } else { 0i32 };
        let read_only_i = 0i32;
        let auto_drives_i = if self.auto_perceived_drives { 1i32 } else { 0i32 };
        let cfg = LaunchConfig {
            grid_dim: (n_agents.div_ceil(64) as u32, 1, 1),
            block_dim: (64, 1, 1),
            shared_mem_bytes: 0,
        };
        unsafe {
            self.env
                .stream
                .launch_builder(&self.fn_vision_obs)
                .arg(&n_agents_i)
                .arg(agent_car_indices)
                .arg(&elite_i)
                .arg(&read_only_i)
                .arg(&auto_drives_i)
                .arg(&dt_event_secs)
                .arg(&event_bucket)
                .arg(&arenas.arena_team_sizes)
                .arg(&arenas.arena_time)
                .arg(&arenas.time_remaining)
                .arg(&arenas.scores)
                .arg(&arenas.in_overtime)
                .arg(&arenas.ball_pos)
                .arg(&arenas.ball_vel)
                .arg(&arenas.ball_ang)
                .arg(&arenas.ball_last_touch_car)
                .arg(&arenas.ball_last_touch_team)
                .arg(&arenas.pad_respawn_at)
                .arg(&arenas.car_pos)
                .arg(&arenas.car_vel)
                .arg(&arenas.car_rot)
                .arg(&arenas.car_ang)
                .arg(&arenas.car_surf_n)
                .arg(&arenas.car_flip_tq)
                .arg(&arenas.car_scalars)
                .arg(&arenas.car_flags)
                .arg(&self.ring_head)
                .arg(&self.ring_len)
                .arg(&self.ring_time)
                .arg(&self.ring_ball)
                .arg(&self.ring_cars)
                .arg(&mut self.cam_state)
                .arg(&mut self.own_glide)
                .arg(&mut self.seen_ball)
                .arg(&mut self.seen_cars)
                .arg(&mut self.seen_pads)
                .arg(&mut self.vis_telemetry)
                .arg(&self.motor_meta)
                .arg(&mut self.homeostatic_drives)
                .arg(&self.ccs_summary)
                .arg(&self.working_memory)
                .arg(&mut self.agent_rng)
                .arg(&mut brain_in.x_in)
                .arg(&mut brain_in.entity_types)
                .arg(&mut brain_in.valid_mask)
                .arg(&mut brain_in.dt_e)
                .arg(mirror_x_out)
                .launch(cfg)?;
        }
        Ok(())
    }

    /// Compute the exact same canonical `[B, 32, 68]` observation as `update_vision_and_build_obs`
    /// (for PPO bootstrap `V(s_T)`) without mutating `cam_state`, `vis_telemetry`, `own_glide`,
    /// `seen_ball`, `seen_cars`, `seen_pads`, or `agent_rng`.
    #[allow(clippy::too_many_arguments)]
    pub fn peek_vision_and_build_obs(
        &self,
        arenas: &GpuArenaBatch,
        agent_car_indices: &CudaSlice<i32>,
        n_agents: usize,
        dt_event_secs: f32,
        event_bucket: i32,
        brain_in: &mut BrainInputBatch,
        mirror_x_out: &mut CudaSlice<u32>,
    ) -> Result<()> {
        ensure!(n_agents <= brain_in.batch_size, "n_agents > brain_in.batch_size");
        ensure!(n_agents <= mirror_x_out.len(), "n_agents > mirror_x_out.len()");
        let n_agents_i = n_agents as i32;
        let elite_i = if self.use_elite { 1i32 } else { 0i32 };
        let read_only_i = 1i32;
        let auto_drives_i = if self.auto_perceived_drives { 1i32 } else { 0i32 };
        let cfg = LaunchConfig {
            grid_dim: (n_agents.div_ceil(64) as u32, 1, 1),
            block_dim: (64, 1, 1),
            shared_mem_bytes: 0,
        };
        unsafe {
            self.env
                .stream
                .launch_builder(&self.fn_vision_obs)
                .arg(&n_agents_i)
                .arg(agent_car_indices)
                .arg(&elite_i)
                .arg(&read_only_i)
                .arg(&auto_drives_i)
                .arg(&dt_event_secs)
                .arg(&event_bucket)
                .arg(&arenas.arena_team_sizes)
                .arg(&arenas.arena_time)
                .arg(&arenas.time_remaining)
                .arg(&arenas.scores)
                .arg(&arenas.in_overtime)
                .arg(&arenas.ball_pos)
                .arg(&arenas.ball_vel)
                .arg(&arenas.ball_ang)
                .arg(&arenas.ball_last_touch_car)
                .arg(&arenas.ball_last_touch_team)
                .arg(&arenas.pad_respawn_at)
                .arg(&arenas.car_pos)
                .arg(&arenas.car_vel)
                .arg(&arenas.car_rot)
                .arg(&arenas.car_ang)
                .arg(&arenas.car_surf_n)
                .arg(&arenas.car_flip_tq)
                .arg(&arenas.car_scalars)
                .arg(&arenas.car_flags)
                .arg(&self.ring_head)
                .arg(&self.ring_len)
                .arg(&self.ring_time)
                .arg(&self.ring_ball)
                .arg(&self.ring_cars)
                .arg(&self.cam_state)
                .arg(&self.own_glide)
                .arg(&self.seen_ball)
                .arg(&self.seen_cars)
                .arg(&self.seen_pads)
                .arg(&self.vis_telemetry)
                .arg(&self.motor_meta)
                .arg(&self.homeostatic_drives)
                .arg(&self.ccs_summary)
                .arg(&self.working_memory)
                .arg(&self.agent_rng)
                .arg(&mut brain_in.x_in)
                .arg(&mut brain_in.entity_types)
                .arg(&mut brain_in.valid_mask)
                .arg(&mut brain_in.dt_e)
                .arg(mirror_x_out)
                .launch(cfg)?;
        }
        Ok(())
    }

    /// Download vision telemetry `[total_secs, car_cam_secs, toggle_count, camera_check_count]`
    /// aggregated across active controlled agents.
    pub fn aggregate_vision_telemetry(&self, car_indices: &[i32]) -> Result<(f64, f64, f64)> {
        let host = self.env.stream.clone_dtoh(&self.vis_telemetry)?;
        let mut tot_s = 0.0_f64;
        let mut cc_s = 0.0_f64;
        let mut toggles = 0.0_f64;
        let mut checks = 0.0_f64;
        for &c in car_indices {
            let idx = (c as usize) * 4;
            if idx + 3 < host.len() {
                tot_s += host[idx] as f64;
                cc_s += host[idx + 1] as f64;
                toggles += host[idx + 2] as f64;
                checks += host[idx + 3] as f64;
            }
        }
        let cc_frac = if tot_s > 1e-6 { cc_s / tot_s } else { 0.0 };
        let checks_per_min = if tot_s > 1e-6 { checks * 60.0 / tot_s } else { 0.0 };
        let toggles_per_min = if tot_s > 1e-6 { toggles * 60.0 / tot_s } else { 0.0 };
        Ok((cc_frac, checks_per_min, toggles_per_min))
    }
}
