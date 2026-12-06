//! End-to-end GPU-resident Active Vision (`110°` FOV + `Arena::raycast_surface` occlusion +
//! `ObjectPermanenceCache` + Dual-Channel Perception Delay Ring), `Profile::elite()` / `Profile::machine()`
//! SCAN Neuromuscular Motor Controller, Canonical 28-Entity (32-padded) Observation Tokenizer
//! (exact `KS-5` post-inversion X-mirror symmetry), and Beta+Masked-Bernoulli Actor Sampler.
//!
//! Zero `#include`, zero float atomics, `arch="compute_86"`, `use_fast_math=false`.

mod motor;
mod obs;
mod parity;

pub use motor::GpuSampledActionStep;
pub use parity::upload_cpu_world_to_gpu_arena;

use anyhow::{Context, Result, ensure};
use cudarc::driver::{CudaFunction, CudaSlice, LaunchConfig, PushKernelArg};
use std::sync::Arc;
use thrive_cuda::CudaEnv;
use thrive_sim::{GpuArenaBatch, MAX_CARS_PER_ARENA};

pub const DELAY_RING_CAP: usize = 64;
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

pub const GPU_OBS_MOTOR_CU: &str = include_str!("../kernels/gpu_obs_motor.cu");

/// GPU-resident Active Vision (`110°` FOV + occlusion + dual-channel delay ring),
/// `Profile::elite()` / `Profile::machine()` Neuromuscular Motor Controller, and Canonical Obs Builder.
pub struct GpuVisionMotorBatch {
    pub env: Arc<CudaEnv>,
    pub n_arenas: usize,
    pub use_elite: bool,
    /// When `true` (default), `vm_vision_and_canonical_obs` computes the 6 homeostatic drive
    /// deviations directly from perceived `(ego, seen_ball)` (1:1 train/eval/ui/play parity,
    /// zero raw-ball FOV leak). Set `false` only to inject custom `homeostatic_drives` values.
    pub auto_perceived_drives: bool,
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
    pub ring_time: CudaSlice<f32>,         // [n_arenas * 64]
    pub ring_ball: CudaSlice<f32>,         // [n_arenas * 64 * 6]
    pub ring_cars: CudaSlice<f32>,         // [n_arenas * 64 * 6 * 6]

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

        // DIAGNOSTIC ONLY: `THRIVE_OBS_DIAG_NEARFIELD=1` compiles extra near-field ball features into
        // unused token slots (see `write_nearfield` in the kernel). Default source is unchanged.
        let obs_src = if std::env::var_os("THRIVE_OBS_DIAG_NEARFIELD").is_some() {
            format!("#define THRIVE_DIAG_NEARFIELD 1\n{GPU_OBS_MOTOR_CU}")
        } else {
            GPU_OBS_MOTOR_CU.to_string()
        };
        let fn_init_cars = env.load_kernel("gpu_obs_motor", obs_src.as_str(), "vm_init_cars")?;
        let fn_push_ring = env.load_kernel(
            "gpu_obs_motor",
            obs_src.as_str(),
            "vm_push_ring_and_handle_resets",
        )?;
        let fn_step_motor =
            env.load_kernel("gpu_obs_motor", obs_src.as_str(), "vm_step_motor_120hz")?;
        let fn_vision_obs = env.load_kernel(
            "gpu_obs_motor",
            obs_src.as_str(),
            "vm_vision_and_canonical_obs",
        )?;
        let fn_sample_actor =
            env.load_kernel("gpu_obs_motor", obs_src.as_str(), "vm_sample_actor_to_motor")?;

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
            auto_perceived_drives: true,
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
}
