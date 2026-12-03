//! End-to-end GPU-resident Active Vision (`110°` FOV + `Arena::raycast_surface` occlusion +
//! `ObjectPermanenceCache` + Dual-Channel Perception Delay Ring), `Profile::elite()` / `Profile::machine()`
//! SCAN Neuromuscular Motor Controller, Canonical 28-Entity (32-padded) Observation Tokenizer
//! (exact `KS-5` post-inversion X-mirror symmetry), and Beta+Masked-Bernoulli Actor Sampler.
//!
//! Zero `#include`, zero float atomics, `arch="compute_86"`, `use_fast_math=false`.

use anyhow::{Context, Result, ensure};
use cudarc::driver::{CudaFunction, CudaSlice, LaunchConfig, PushKernelArg};
use std::sync::Arc;
use thrive_brain::{ACTOR_BIN, ACTOR_CONT, ACTOR_OUT, BrainInputBatch, D_MODEL};
use thrive_cuda::CudaEnv;
use thrive_sim::{GpuArenaBatch, MAX_CARS_PER_ARENA};

pub const DELAY_RING_CAP: usize = 32;
pub const CAM_STATE_STRIDE: usize = 16;
pub const OWN_GLIDE_STRIDE: usize = 9;
pub const SEEN_BALL_STRIDE: usize = 14;
pub const SEEN_CAR_STRIDE: usize = 26;
pub const SEEN_PAD_STRIDE: usize = 5;
pub const MOTOR_PERSONA_STRIDE: usize = 8;
pub const MOTOR_AXIS_STRIDE: usize = 16;
pub const MOTOR_OSC_STRIDE: usize = 4;
pub const MOTOR_BTN_STRIDE: usize = 6;
pub const MOTOR_META_STRIDE: usize = 16;
pub const WM_SLOT_STRIDE: usize = 52; // valid, is_cue, age, conf, feat[48]
pub const WM_NUM_SLOTS: usize = 7;

pub const GPU_OBS_MOTOR_CU: &str = include_str!("kernels/gpu_obs_motor.cu");

/// GPU-resident Active Vision (`110°` FOV + occlusion + dual-channel delay ring),
/// `Profile::elite()` / `Profile::machine()` Neuromuscular Motor Controller, and Canonical Obs Builder.
pub struct GpuVisionMotorBatch {
    pub env: Arc<CudaEnv>,
    pub n_arenas: usize,
    pub use_elite: bool,
    pub vram_allocated_bytes: usize,

    fn_init_cars: CudaFunction,
    fn_push_ring: CudaFunction,
    fn_step_motor: CudaFunction,
    fn_vision_obs: CudaFunction,
    fn_sample_actor: CudaFunction,

    // Per-arena delay ring
    pub last_kickoff_seen: CudaSlice<u32>, // [n_arenas]
    pub ring_head: CudaSlice<i32>,         // [n_arenas]
    pub ring_len: CudaSlice<i32>,          // [n_arenas]
    pub ring_time: CudaSlice<f32>,         // [n_arenas * 32]
    pub ring_ball: CudaSlice<f32>,         // [n_arenas * 32 * 6]
    pub ring_cars: CudaSlice<f32>,         // [n_arenas * 32 * 6 * 6]

    // Per-car vision + motor state (n_arenas * 6)
    pub cam_state: CudaSlice<f32>,          // [n_cars * 16]
    pub own_glide: CudaSlice<f32>,          // [n_cars * 9]
    pub seen_ball: CudaSlice<f32>,          // [n_cars * 14]
    pub seen_cars: CudaSlice<f32>,          // [n_cars * 6 * 26]
    pub seen_pads: CudaSlice<f32>,          // [n_cars * 34 * 5]
    pub vis_telemetry: CudaSlice<f32>,      // [n_cars * 4]
    pub motor_persona: CudaSlice<f32>,      // [n_cars * 8]
    pub motor_axes: CudaSlice<f32>,         // [n_cars * 5 * 16]
    pub motor_osc: CudaSlice<f32>,          // [n_cars * 10 * 4]
    pub motor_btns: CudaSlice<f32>,         // [n_cars * 3 * 6]
    pub motor_meta: CudaSlice<f32>,         // [n_cars * 16]
    pub homeostatic_drives: CudaSlice<f32>, // [n_cars * 6]
    pub ccs_summary: CudaSlice<f32>,        // [n_cars * 4]
    pub working_memory: CudaSlice<f32>,     // [n_cars * 7 * 52]
    pub controlled_mask: CudaSlice<u32>,    // [n_cars] (1 = driven by GpuMotorState)
    pub agent_rng: CudaSlice<u64>,          // [n_cars]
}

impl GpuVisionMotorBatch {
    pub fn new(
        env: Arc<CudaEnv>,
        arenas: &GpuArenaBatch,
        use_elite: bool,
        seed: u64,
    ) -> Result<Self> {
        let n_arenas = arenas.n_arenas;
        let n_cars = n_arenas * MAX_CARS_PER_ARENA;

        let fn_init_cars = env.load_kernel("gpu_obs_motor", GPU_OBS_MOTOR_CU, "vm_init_cars")?;
        let fn_push_ring = env.load_kernel(
            "gpu_obs_motor",
            GPU_OBS_MOTOR_CU,
            "vm_push_ring_and_handle_resets",
        )?;
        let fn_step_motor =
            env.load_kernel("gpu_obs_motor", GPU_OBS_MOTOR_CU, "vm_step_motor_120hz")?;
        let fn_vision_obs = env.load_kernel(
            "gpu_obs_motor",
            GPU_OBS_MOTOR_CU,
            "vm_vision_and_canonical_obs",
        )?;
        let fn_sample_actor =
            env.load_kernel("gpu_obs_motor", GPU_OBS_MOTOR_CU, "vm_sample_actor_to_motor")?;

        let last_kickoff_seen = env.alloc_u32(n_arenas)?;
        let ring_head = env.stream.alloc_zeros::<i32>(n_arenas)?;
        let ring_len = env.stream.alloc_zeros::<i32>(n_arenas)?;
        let ring_time = env.alloc_f32(n_arenas * DELAY_RING_CAP)?;
        let ring_ball = env.alloc_f32(n_arenas * DELAY_RING_CAP * 6)?;
        let ring_cars = env.alloc_f32(n_arenas * DELAY_RING_CAP * MAX_CARS_PER_ARENA * 6)?;

        let cam_state = env.alloc_f32(n_cars * CAM_STATE_STRIDE)?;
        let own_glide = env.alloc_f32(n_cars * OWN_GLIDE_STRIDE)?;
        let seen_ball = env.alloc_f32(n_cars * SEEN_BALL_STRIDE)?;
        let seen_cars = env.alloc_f32(n_cars * MAX_CARS_PER_ARENA * SEEN_CAR_STRIDE)?;
        let seen_pads = env.alloc_f32(n_cars * 34 * SEEN_PAD_STRIDE)?;
        let vis_telemetry = env.alloc_f32(n_cars * 4)?;
        let motor_persona = env.alloc_f32(n_cars * MOTOR_PERSONA_STRIDE)?;
        let motor_axes = env.alloc_f32(n_cars * 5 * MOTOR_AXIS_STRIDE)?;
        let motor_osc = env.alloc_f32(n_cars * 10 * MOTOR_OSC_STRIDE)?;
        let motor_btns = env.alloc_f32(n_cars * 3 * MOTOR_BTN_STRIDE)?;
        let motor_meta = env.alloc_f32(n_cars * MOTOR_META_STRIDE)?;
        let homeostatic_drives = env.alloc_f32(n_cars * 6)?;
        let ccs_summary = env.alloc_f32(n_cars * 4)?;
        let working_memory = env.alloc_f32(n_cars * WM_NUM_SLOTS * WM_SLOT_STRIDE)?;
        let controlled_mask = env.alloc_u32(n_cars)?;
        let agent_rng = env.stream.alloc_zeros::<u64>(n_cars).context("alloc agent_rng")?;

        let vram_allocated_bytes = n_arenas * (3 * 4 + DELAY_RING_CAP * (1 + 6 + MAX_CARS_PER_ARENA * 6) * 4)
            + n_cars
                * ((CAM_STATE_STRIDE
                    + OWN_GLIDE_STRIDE
                    + SEEN_BALL_STRIDE
                    + MAX_CARS_PER_ARENA * SEEN_CAR_STRIDE
                    + 34 * SEEN_PAD_STRIDE
                    + 4
                    + MOTOR_PERSONA_STRIDE
                    + 5 * MOTOR_AXIS_STRIDE
                    + 10 * MOTOR_OSC_STRIDE
                    + 3 * MOTOR_BTN_STRIDE
                    + MOTOR_META_STRIDE
                    + 6
                    + 4
                    + WM_NUM_SLOTS * WM_SLOT_STRIDE)
                    * 4
                    + 4
                    + 8);

        let mut vm = Self {
            env,
            n_arenas,
            use_elite,
            vram_allocated_bytes,
            fn_init_cars,
            fn_push_ring,
            fn_step_motor,
            fn_vision_obs,
            fn_sample_actor,
            last_kickoff_seen,
            ring_head,
            ring_len,
            ring_time,
            ring_ball,
            ring_cars,
            cam_state,
            own_glide,
            seen_ball,
            seen_cars,
            seen_pads,
            vis_telemetry,
            motor_persona,
            motor_axes,
            motor_osc,
            motor_btns,
            motor_meta,
            homeostatic_drives,
            ccs_summary,
            working_memory,
            controlled_mask,
            agent_rng,
        };
        vm.reinit(arenas, use_elite, seed)?;
        Ok(vm)
    }

    pub fn reinit(&mut self, arenas: &GpuArenaBatch, use_elite: bool, seed: u64) -> Result<()> {
        ensure!(arenas.n_arenas == self.n_arenas, "arena count mismatch");
        self.use_elite = use_elite;
        let n_arenas_i = self.n_arenas as i32;
        let elite_i = if use_elite { 1i32 } else { 0i32 };
        let total_cars = self.n_arenas * MAX_CARS_PER_ARENA;
        let cfg = LaunchConfig {
            grid_dim: (total_cars.div_ceil(128) as u32, 1, 1),
            block_dim: (128, 1, 1),
            shared_mem_bytes: 0,
        };
        unsafe {
            self.env
                .stream
                .launch_builder(&self.fn_init_cars)
                .arg(&n_arenas_i)
                .arg(&elite_i)
                .arg(&seed)
                .arg(&arenas.ball_pos)
                .arg(&arenas.ball_vel)
                .arg(&arenas.ball_ang)
                .arg(&arenas.car_pos)
                .arg(&arenas.car_vel)
                .arg(&arenas.car_rot)
                .arg(&arenas.car_ang)
                .arg(&arenas.car_scalars)
                .arg(&arenas.car_flags)
                .arg(&arenas.arena_time)
                .arg(&arenas.kickoff_idx)
                .arg(&mut self.cam_state)
                .arg(&mut self.own_glide)
                .arg(&mut self.seen_ball)
                .arg(&mut self.seen_cars)
                .arg(&mut self.seen_pads)
                .arg(&mut self.vis_telemetry)
                .arg(&mut self.motor_persona)
                .arg(&mut self.motor_axes)
                .arg(&mut self.motor_osc)
                .arg(&mut self.motor_btns)
                .arg(&mut self.motor_meta)
                .arg(&mut self.last_kickoff_seen)
                .arg(&mut self.agent_rng)
                .arg(&mut self.ring_head)
                .arg(&mut self.ring_len)
                .launch(cfg)?;
        }
        Ok(())
    }

    /// Set which car slots `[n_arenas * 6]` are driven by `GpuMotorState` (1) vs external/boss (0).
    pub fn set_controlled_mask(&mut self, mask: &[u32]) -> Result<()> {
        ensure!(mask.len() == self.n_arenas * MAX_CARS_PER_ARENA);
        self.env.stream.memcpy_htod(mask, &mut self.controlled_mask)?;
        Ok(())
    }

    /// Push live arena kinematics into the perception delay ring and handle kickoff resets.
    pub fn push_delay_ring(&mut self, arenas: &GpuArenaBatch) -> Result<()> {
        let n_arenas_i = self.n_arenas as i32;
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
                .launch(cfg)?;
        }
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
                .arg(&self.homeostatic_drives)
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

/// Helper to upload an [`EventSimWorld`] directly into arena slot `a` of a [`GpuArenaBatch`]
/// (used for bit-exact CPU-vs-GPU observation & boss parity tests).
pub fn upload_cpu_world_to_gpu_arena(
    arenas: &mut GpuArenaBatch,
    arena_idx: usize,
    world: &thrive_sim::EventSimWorld,
) -> Result<()> {
    let env = &arenas.env;
    let a = arena_idx;
    ensure!(a < arenas.n_arenas, "arena_idx out of bounds");

    let mut bp = env.stream.clone_dtoh(&arenas.ball_pos)?;
    let mut bv = env.stream.clone_dtoh(&arenas.ball_vel)?;
    let mut bw = env.stream.clone_dtoh(&arenas.ball_ang)?;
    let mut blc = env.stream.clone_dtoh(&arenas.ball_last_touch_car)?;
    let mut blt = env.stream.clone_dtoh(&arenas.ball_last_touch_team)?;
    let mut pr = env.stream.clone_dtoh(&arenas.pad_respawn_at)?;
    let mut at = env.stream.clone_dtoh(&arenas.arena_time)?;
    let mut tr = env.stream.clone_dtoh(&arenas.time_remaining)?;
    let mut sc = env.stream.clone_dtoh(&arenas.scores)?;
    let mut ot = env.stream.clone_dtoh(&arenas.in_overtime)?;
    let mut ts = env.stream.clone_dtoh(&arenas.arena_team_sizes)?;

    let mut cp = env.stream.clone_dtoh(&arenas.car_pos)?;
    let mut cv = env.stream.clone_dtoh(&arenas.car_vel)?;
    let mut cr = env.stream.clone_dtoh(&arenas.car_rot)?;
    let mut ca = env.stream.clone_dtoh(&arenas.car_ang)?;
    let mut csn = env.stream.clone_dtoh(&arenas.car_surf_n)?;
    let mut cft = env.stream.clone_dtoh(&arenas.car_flip_tq)?;
    let mut csc = env.stream.clone_dtoh(&arenas.car_scalars)?;
    let mut cfl = env.stream.clone_dtoh(&arenas.car_flags)?;

    bp[a*3..a*3+3].copy_from_slice(&[world.ball.pos.x, world.ball.pos.y, world.ball.pos.z]);
    bv[a*3..a*3+3].copy_from_slice(&[world.ball.vel.x, world.ball.vel.y, world.ball.vel.z]);
    bw[a*3..a*3+3].copy_from_slice(&[world.ball.ang_vel.x, world.ball.ang_vel.y, world.ball.ang_vel.z]);
    blt[a] = match world.ball.last_touch_team {
        Some(thrive_sim::Team::Blue) => 0,
        Some(thrive_sim::Team::Orange) => 1,
        None => -1,
    };
    blc[a] = -1;
    at[a] = world.time as f32;
    tr[a] = world.time_remaining as f32;
    sc[a*2] = world.blue_score as i32;
    sc[a*2+1] = world.orange_score as i32;
    ot[a] = if world.phase == thrive_sim::MatchPhase::Overtime { 1 } else { 0 };

    for (i, pad) in world.arena.boost_pads.iter().enumerate().take(34) {
        pr[a*34 + i] = if pad.is_active { 0.0 } else { pad.respawn_at as f32 };
    }

    // Clear all 6 car slots in this arena first
    for s in 0..MAX_CARS_PER_ARENA {
        cfl[a * MAX_CARS_PER_ARENA + s] = 0;
    }

    let mut b_slot = 0usize;
    let mut o_slot = 3usize;
    for car in &world.cars {
        let s = match car.team {
            thrive_sim::Team::Blue => {
                let cur = b_slot;
                b_slot = (b_slot + 1).min(3);
                cur
            }
            thrive_sim::Team::Orange => {
                let cur = o_slot;
                o_slot = (o_slot + 1).min(6);
                cur
            }
        };
        if s >= 6 { continue; }
        if world.ball.last_touch_car == Some(car.id) {
            blc[a] = s as i32;
        }
        let cidx = a * MAX_CARS_PER_ARENA + s;
        cp[cidx*3..cidx*3+3].copy_from_slice(&[car.pos.x, car.pos.y, car.pos.z]);
        cv[cidx*3..cidx*3+3].copy_from_slice(&[car.vel.x, car.vel.y, car.vel.z]);
        for col in 0..3 {
            let v = car.rot.col(col);
            cr[cidx*9 + col*3 + 0] = v.x;
            cr[cidx*9 + col*3 + 1] = v.y;
            cr[cidx*9 + col*3 + 2] = v.z;
        }
        ca[cidx*3..cidx*3+3].copy_from_slice(&[car.ang_vel.x, car.ang_vel.y, car.ang_vel.z]);
        csn[cidx*3..cidx*3+3].copy_from_slice(&[car.surface_normal.x, car.surface_normal.y, car.surface_normal.z]);
        cft[cidx*3..cidx*3+3].copy_from_slice(&[car.flip_torque_local.x, car.flip_torque_local.y, car.flip_torque_local.z]);

        let sb = cidx * thrive_sim::CAR_SCALARS_STRIDE;
        csc[sb + 0] = car.boost;
        csc[sb + 1] = car.wheels_contact_avg;
        csc[sb + 2] = car.handbrake_blend;
        csc[sb + 3] = car.jump_time as f32;
        csc[sb + 4] = car.flip_timer as f32;
        csc[sb + 5] = car.flip_time as f32;
        csc[sb + 6] = car.air_time_since_jump as f32;
        csc[sb + 7] = car.boost_time as f32;
        csc[sb + 11] = car.respawn_at as f32;

        let mut fl = thrive_sim::CF_ACTIVE;
        if car.on_ground { fl |= thrive_sim::CF_ON_GROUND; }
        if car.has_jumped { fl |= thrive_sim::CF_HAS_JUMPED; }
        if car.is_holding_jump { fl |= thrive_sim::CF_IS_HOLDING_JUMP; }
        if car.has_double_jumped { fl |= thrive_sim::CF_HAS_DOUBLE_JUMPED; }
        if car.has_flipped { fl |= thrive_sim::CF_HAS_FLIPPED; }
        if car.can_flip { fl |= thrive_sim::CF_CAN_FLIP; }
        if car.is_flipping { fl |= thrive_sim::CF_IS_FLIPPING; }
        if car.got_flip_reset { fl |= thrive_sim::CF_GOT_FLIP_RESET; }
        if car.has_flip_reset { fl |= thrive_sim::CF_HAS_FLIP_RESET; }
        if car.is_boosting { fl |= thrive_sim::CF_IS_BOOSTING; }
        if car.is_supersonic { fl |= thrive_sim::CF_IS_SUPERSONIC; }
        if car.is_demolished { fl |= thrive_sim::CF_IS_DEMOLISHED; }
        cfl[cidx] = fl;
    }
    ts[a] = b_slot.max(o_slot - 3).clamp(1, 3) as u32;

    env.stream.memcpy_htod(&bp, &mut arenas.ball_pos)?;
    env.stream.memcpy_htod(&bv, &mut arenas.ball_vel)?;
    env.stream.memcpy_htod(&bw, &mut arenas.ball_ang)?;
    env.stream.memcpy_htod(&blc, &mut arenas.ball_last_touch_car)?;
    env.stream.memcpy_htod(&blt, &mut arenas.ball_last_touch_team)?;
    env.stream.memcpy_htod(&pr, &mut arenas.pad_respawn_at)?;
    env.stream.memcpy_htod(&at, &mut arenas.arena_time)?;
    env.stream.memcpy_htod(&tr, &mut arenas.time_remaining)?;
    env.stream.memcpy_htod(&sc, &mut arenas.scores)?;
    env.stream.memcpy_htod(&ot, &mut arenas.in_overtime)?;
    env.stream.memcpy_htod(&ts, &mut arenas.arena_team_sizes)?;

    env.stream.memcpy_htod(&cp, &mut arenas.car_pos)?;
    env.stream.memcpy_htod(&cv, &mut arenas.car_vel)?;
    env.stream.memcpy_htod(&cr, &mut arenas.car_rot)?;
    env.stream.memcpy_htod(&ca, &mut arenas.car_ang)?;
    env.stream.memcpy_htod(&csn, &mut arenas.car_surf_n)?;
    env.stream.memcpy_htod(&cft, &mut arenas.car_flip_tq)?;
    env.stream.memcpy_htod(&csc, &mut arenas.car_scalars)?;
    env.stream.memcpy_htod(&cfl, &mut arenas.car_flags)?;
    let _ = D_MODEL;
    Ok(())
}
