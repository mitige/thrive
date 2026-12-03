//! Rust side of the GPU `Profile::elite()` / `Profile::machine()` neuromuscular motor filter
//! (SCAN delay queue, minimum-jerk stick kinematics, tremor) and the Beta + causally masked
//! Bernoulli actor sampler (ground/air+jump masking lives in `vm_sample_actor_to_motor`).

use anyhow::{Result, ensure};
use cudarc::driver::{CudaSlice, LaunchConfig, PushKernelArg};
use thrive_brain::{ACTOR_BIN, ACTOR_CONT, ACTOR_OUT};
use thrive_cuda::CudaEnv;
use thrive_sim::{GpuArenaBatch, MAX_CARS_PER_ARENA};

use super::GpuVisionMotorBatch;

impl GpuVisionMotorBatch {
    /// Set which car slots `[n_arenas * 6]` are driven by `GpuMotorState` (1) vs external/boss (0).
    pub fn set_controlled_mask(&mut self, mask: &[u32]) -> Result<()> {
        ensure!(mask.len() == self.n_arenas * MAX_CARS_PER_ARENA);
        self.env.stream.memcpy_htod(mask, &mut self.controlled_mask)?;
        Ok(())
    }

    /// Step all controlled `GpuMotorState`s by `1/120 s` and write masked `CarControls` into `arenas.car_controls`.
    pub fn step_motor_tick(&mut self, arenas: &mut GpuArenaBatch) -> Result<()> {
        let n_arenas_i = self.n_arenas as i32;
        let total_cars = self.n_arenas * MAX_CARS_PER_ARENA;
        let cfg = LaunchConfig {
            grid_dim: (total_cars.div_ceil(128) as u32, 1, 1),
            block_dim: (128, 1, 1),
            shared_mem_bytes: 0,
        };
        unsafe {
            self.env
                .stream
                .launch_builder(&self.fn_step_motor)
                .arg(&n_arenas_i)
                .arg(&self.controlled_mask)
                .arg(&arenas.arena_time)
                .arg(&arenas.car_pos)
                .arg(&arenas.car_vel)
                .arg(&arenas.car_rot)
                .arg(&arenas.car_scalars)
                .arg(&arenas.car_flags)
                .arg(&self.motor_persona)
                .arg(&mut self.motor_axes)
                .arg(&mut self.motor_osc)
                .arg(&mut self.motor_btns)
                .arg(&mut self.motor_meta)
                .arg(&mut self.agent_rng)
                .arg(&mut arenas.car_controls)
                .launch(cfg)?;
        }
        Ok(())
    }

    /// Sample Beta + Masked Bernoulli actions directly on GPU from `actor_out[n_agents * 17]`,
    /// unmirror via `mirror_x`, feed `GpuMotorState`, and optionally write rollout action buffers
    /// (with `cont_mean_u01` strictly in `(0, 1)` for exact CAPS temporal smoothness!).
    #[allow(clippy::too_many_arguments)]
    pub fn sample_actor_to_motor(
        &mut self,
        arenas: &GpuArenaBatch,
        agent_car_indices: &CudaSlice<i32>,
        n_agents: usize,
        actor_out: &CudaSlice<f32>,
        mirror_x: &CudaSlice<u32>,
        stochastic: bool,
        timing_reactive: bool,
        mut rollout_out: Option<&mut GpuSampledActionStep>,
    ) -> Result<()> {
        ensure!(actor_out.len() >= n_agents * ACTOR_OUT);
        let n_agents_i = n_agents as i32;
        let stoch_i = if stochastic { 1i32 } else { 0i32 };
        let react_i = if timing_reactive { 1i32 } else { 0i32 };
        let cfg = LaunchConfig {
            grid_dim: (n_agents.div_ceil(128) as u32, 1, 1),
            block_dim: (128, 1, 1),
            shared_mem_bytes: 0,
        };

        use cudarc::driver::DevicePtrMut;
        let null_ptr: u64 = 0;
        if let Some(ro) = rollout_out.as_deref_mut() {
            ensure!(ro.cont_u01.len() >= n_agents * ACTOR_CONT);
            ensure!(ro.bin_taken.len() >= n_agents * ACTOR_BIN);
            let (p_u01, _g1) = ro.cont_u01.device_ptr_mut(&self.env.stream);
            let (p_mu, _g2) = ro.cont_mean_u01.device_ptr_mut(&self.env.stream);
            let (p_bt, _g3) = ro.bin_taken.device_ptr_mut(&self.env.stream);
            let (p_cm, _g2b) = ro.cont_mask.device_ptr_mut(&self.env.stream);
            let (p_bm, _g4) = ro.bin_mask.device_ptr_mut(&self.env.stream);
            let (p_lp, _g5) = ro.log_prob.device_ptr_mut(&self.env.stream);
            let (p_en, _g6) = ro.entropy.device_ptr_mut(&self.env.stream);
            unsafe {
                self.env
                    .stream
                    .launch_builder(&self.fn_sample_actor)
                    .arg(&n_agents_i)
                    .arg(agent_car_indices)
                    .arg(actor_out)
                    .arg(mirror_x)
                    .arg(&stoch_i)
                    .arg(&react_i)
                    .arg(&arenas.arena_time)
                    .arg(&arenas.car_pos)
                    .arg(&arenas.car_vel)
                    .arg(&arenas.car_rot)
                    .arg(&arenas.car_scalars)
                    .arg(&arenas.car_flags)
                    .arg(&self.motor_persona)
                    .arg(&mut self.motor_axes)
                    .arg(&mut self.motor_btns)
                    .arg(&mut self.motor_meta)
                    .arg(&mut self.agent_rng)
                    .arg(&p_u01)
                    .arg(&p_mu)
                    .arg(&p_cm)
                    .arg(&p_bt)
                    .arg(&p_bm)
                    .arg(&p_lp)
                    .arg(&p_en)
                    .launch(cfg)?;
            }
        } else {
            unsafe {
                self.env
                    .stream
                    .launch_builder(&self.fn_sample_actor)
                    .arg(&n_agents_i)
                    .arg(agent_car_indices)
                    .arg(actor_out)
                    .arg(mirror_x)
                    .arg(&stoch_i)
                    .arg(&react_i)
                    .arg(&arenas.arena_time)
                    .arg(&arenas.car_pos)
                    .arg(&arenas.car_vel)
                    .arg(&arenas.car_rot)
                    .arg(&arenas.car_scalars)
                    .arg(&arenas.car_flags)
                    .arg(&self.motor_persona)
                    .arg(&mut self.motor_axes)
                    .arg(&mut self.motor_btns)
                    .arg(&mut self.motor_meta)
                    .arg(&mut self.agent_rng)
                    .arg(&null_ptr)
                    .arg(&null_ptr)
                    .arg(&null_ptr)
                    .arg(&null_ptr)
                    .arg(&null_ptr)
                    .arg(&null_ptr)
                    .arg(&null_ptr)
                    .launch(cfg)?;
            }
        }
        Ok(())
    }
}

/// GPU output buffers for one sampled step of `B_agents` actions.
pub struct GpuSampledActionStep {
    pub cont_u01: CudaSlice<f32>,      // [B * 6]
    pub cont_mean_u01: CudaSlice<f32>, // [B * 6] strictly in (0, 1)
    pub cont_mask: CudaSlice<f32>,     // [B * 6] physically active continuous mask
    pub bin_taken: CudaSlice<f32>,     // [B * 5]
    pub bin_mask: CudaSlice<f32>,      // [B * 5]
    pub log_prob: CudaSlice<f32>,      // [B]
    pub entropy: CudaSlice<f32>,       // [B]
}

impl GpuSampledActionStep {
    pub fn new(env: &CudaEnv, n_agents: usize) -> Result<Self> {
        Ok(Self {
            cont_u01: env.alloc_f32(n_agents * ACTOR_CONT)?,
            cont_mean_u01: env.alloc_f32(n_agents * ACTOR_CONT)?,
            cont_mask: env.alloc_f32(n_agents * ACTOR_CONT)?,
            bin_taken: env.alloc_f32(n_agents * ACTOR_BIN)?,
            bin_mask: env.alloc_f32(n_agents * ACTOR_BIN)?,
            log_prob: env.alloc_f32(n_agents)?,
            entropy: env.alloc_f32(n_agents)?,
        })
    }
}
