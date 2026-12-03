//! 4,096-arena GPU-resident continuous-time event-driven (PDES) Rocket League simulator (`Spec 01 §5`).
//! Header-free NVRTC CUDA-C (`zero #include`, `zero float atomics`, `arch="compute_86", use_fast_math=false`).
//! Fits 4,096 concurrent 2v2 arenas (16,384 cars) strictly inside `< 200 MiB` VRAM on RTX 3060 12 GB.

use anyhow::{Context, Result};
use cudarc::driver::{CudaFunction, CudaSlice, LaunchConfig, PushKernelArg};
use std::sync::Arc;
use thrive_cuda::CudaEnv;

pub const DEFAULT_GPU_ARENAS: usize = 4_096;
pub const CARS_PER_ARENA: usize = 4; // 2v2
pub const PADS_PER_ARENA: usize = 34;
pub const QUEUE_CAP_GPU: usize = 16;

/// Header-free CUDA-C PDES physics kernels (`zero #include`, `zero float atomics`).
pub const PDES_SIM_CU: &str = include_str!("kernels/pdes_sim.cu");

#[derive(Debug, Clone)]
pub struct GpuSimBenchStats {
    pub n_arenas: usize,
    pub vram_allocated_mib: f64,
    pub total_events: u64,
    pub total_ball_steps: u64,
    pub total_car_steps: u64,
    pub total_zeno_trips: u64,
    pub wall_s: f64,
    pub agent_events_per_sec: f64,
    pub ballistic_step_reduction: f64,
}

/// GPU-resident `SoA` PDES simulation engine holding `n_arenas` concurrent 2v2 matches (`< 200 MiB`).
pub struct GpuSimBatch {
    pub env: Arc<CudaEnv>,
    pub n_arenas: usize,
    pub vram_allocated_bytes: usize,
    fn_init: CudaFunction,
    fn_wavefront: CudaFunction,
    fn_count_wakeups: CudaFunction,

    pub ball_pos: CudaSlice<f32>,
    pub ball_vel: CudaSlice<f32>,
    pub ball_ang: CudaSlice<f32>,
    pub ball_last_t: CudaSlice<f64>,
    pub car_pos: CudaSlice<f32>,
    pub car_vel: CudaSlice<f32>,
    pub car_yaw: CudaSlice<f32>,
    pub car_boost: CudaSlice<f32>,
    pub car_flags: CudaSlice<u32>,
    pub car_controls: CudaSlice<f32>,
    pub arena_time: CudaSlice<f64>,
    pub next_ball_toi: CudaSlice<f64>,
    pub next_car_t: CudaSlice<f64>,
    pub counters: CudaSlice<u32>,
    pub wakeup_mask: CudaSlice<u32>,
    pub block_counts: CudaSlice<u32>,
    pub scores: CudaSlice<i32>,
}

impl GpuSimBatch {
    pub fn new(env: Arc<CudaEnv>, n_arenas: usize, seed: u32) -> Result<Self> {
        let fn_init = env.load_kernel("pdes_sim", PDES_SIM_CU, "pdes_init_arenas")?;
        let fn_wavefront = env.load_kernel("pdes_sim", PDES_SIM_CU, "pdes_step_wavefront")?;
        let fn_count_wakeups =
            env.load_kernel("pdes_sim", PDES_SIM_CU, "pdes_count_wakeups_block")?;

        let n_cars = n_arenas * CARS_PER_ARENA;
        let blocks = n_arenas.div_ceil(256);

        let ball_pos = env.alloc_f32(n_arenas * 3)?;
        let ball_vel = env.alloc_f32(n_arenas * 3)?;
        let ball_ang = env.alloc_f32(n_arenas * 3)?;
        let ball_last_t = env.alloc_f64(n_arenas)?;
        let car_pos = env.alloc_f32(n_cars * 3)?;
        let car_vel = env.alloc_f32(n_cars * 3)?;
        let car_yaw = env.alloc_f32(n_cars)?;
        let car_boost = env.alloc_f32(n_cars)?;
        let car_flags = env.alloc_u32(n_cars)?;
        let car_controls = env.alloc_f32(n_cars * 8)?;
        let arena_time = env.alloc_f64(n_arenas)?;
        let next_ball_toi = env.alloc_f64(n_arenas)?;
        let next_car_t = env.alloc_f64(n_cars)?;
        let counters = env.alloc_u32(n_arenas * 4)?;
        let wakeup_mask = env.alloc_u32(n_arenas)?;
        let block_counts = env.alloc_u32(blocks)?;
        let scores = env
            .stream
            .alloc_zeros::<i32>(n_arenas * 2)
            .context("alloc scores")?;

        let vram_allocated_bytes = n_arenas * (9 * 4 + 3 * 8 + 4 * 4 + 4 + 2 * 4)
            + n_cars * (6 * 4 + 4 + 4 + 4 + 8 * 4 + 8)
            + blocks * 4;

        let mut batch = Self {
            env,
            n_arenas,
            vram_allocated_bytes,
            fn_init,
            fn_wavefront,
            fn_count_wakeups,
            ball_pos,
            ball_vel,
            ball_ang,
            ball_last_t,
            car_pos,
            car_vel,
            car_yaw,
            car_boost,
            car_flags,
            car_controls,
            arena_time,
            next_ball_toi,
            next_car_t,
            counters,
            wakeup_mask,
            block_counts,
            scores,
        };
        batch.reset(seed)?;
        Ok(batch)
    }

    pub fn vram_mib(&self) -> f64 {
        self.vram_allocated_bytes as f64 / (1024.0 * 1024.0)
    }

    pub fn reset(&mut self, seed: u32) -> Result<()> {
        let n = self.n_arenas as i32;
        let cfg = LaunchConfig {
            grid_dim: (self.n_arenas.div_ceil(256) as u32, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        unsafe {
            self.env
                .stream
                .launch_builder(&self.fn_init)
                .arg(&n)
                .arg(&mut self.ball_pos)
                .arg(&mut self.ball_vel)
                .arg(&mut self.ball_ang)
                .arg(&mut self.ball_last_t)
                .arg(&mut self.car_pos)
                .arg(&mut self.car_vel)
                .arg(&mut self.car_yaw)
                .arg(&mut self.car_boost)
                .arg(&mut self.car_flags)
                .arg(&mut self.arena_time)
                .arg(&mut self.next_ball_toi)
                .arg(&mut self.next_car_t)
                .arg(&mut self.counters)
                .arg(&seed)
                .launch(cfg)?;
        }
        self.env.sync()
    }

    pub fn step_wavefront(&mut self, horizon_dt: f64) -> Result<()> {
        let n = self.n_arenas as i32;
        let cfg = LaunchConfig {
            grid_dim: (self.n_arenas.div_ceil(256) as u32, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        unsafe {
            self.env
                .stream
                .launch_builder(&self.fn_wavefront)
                .arg(&n)
                .arg(&horizon_dt)
                .arg(&mut self.ball_pos)
                .arg(&mut self.ball_vel)
                .arg(&mut self.ball_ang)
                .arg(&mut self.ball_last_t)
                .arg(&mut self.car_pos)
                .arg(&mut self.car_vel)
                .arg(&mut self.car_yaw)
                .arg(&mut self.car_boost)
                .arg(&mut self.car_flags)
                .arg(&self.car_controls)
                .arg(&mut self.arena_time)
                .arg(&mut self.next_ball_toi)
                .arg(&mut self.next_car_t)
                .arg(&mut self.counters)
                .arg(&mut self.wakeup_mask)
                .arg(&mut self.scores)
                .launch(cfg)?;
        }
        unsafe {
            self.env
                .stream
                .launch_builder(&self.fn_count_wakeups)
                .arg(&n)
                .arg(&self.wakeup_mask)
                .arg(&mut self.block_counts)
                .launch(cfg)?;
        }
        Ok(())
    }

    /// Run `n_wavefronts` of `horizon_dt` seconds and return honest throughput & step-reduction stats (`T1`).
    pub fn benchmark(&mut self, n_wavefronts: usize, horizon_dt: f64) -> Result<GpuSimBenchStats> {
        // Warmup
        self.step_wavefront(horizon_dt)?;
        self.env.sync()?;
        self.reset(0x5448_5256)?;

        let t0 = std::time::Instant::now();
        for _ in 0..n_wavefronts {
            self.step_wavefront(horizon_dt)?;
        }
        self.env.sync()?;
        let wall_s = t0.elapsed().as_secs_f64();

        let counters = self.env.stream.clone_dtoh(&self.counters)?;
        let mut total_events = 0u64;
        let mut total_ball_steps = 0u64;
        let mut total_car_steps = 0u64;
        let mut total_zeno_trips = 0u64;
        for a in 0..self.n_arenas {
            total_events += counters[a * 4] as u64;
            total_ball_steps += counters[a * 4 + 1] as u64;
            total_car_steps += counters[a * 4 + 2] as u64;
            total_zeno_trips += counters[a * 4 + 3] as u64;
        }
        let sim_secs = n_wavefronts as f64 * horizon_dt;
        // Fixed 120 Hz would perform `120 * sim_secs * n_arenas` ball steps
        let fixed_120hz_ball_steps = 120.0 * sim_secs * self.n_arenas as f64;
        let ballistic_step_reduction =
            fixed_120hz_ball_steps / (total_ball_steps.max(1) as f64);
        // Agent-events = total car + ball physical events processed across all arenas
        let agent_events_per_sec = (total_events as f64) / wall_s.max(1e-9);

        Ok(GpuSimBenchStats {
            n_arenas: self.n_arenas,
            vram_allocated_mib: self.vram_mib(),
            total_events,
            total_ball_steps,
            total_car_steps,
            total_zeno_trips,
            wall_s,
            agent_events_per_sec,
            ballistic_step_reduction,
        })
    }
}
