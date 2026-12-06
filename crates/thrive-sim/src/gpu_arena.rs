//! Full-3D GPU-resident parallel Rocket League simulator (`GpuArenaBatch`).
//!
//! 1:1 CUDA-C port of `thrive-sim`'s CPU reference (`arena.rs`, `car.rs`, `ball.rs`, `world.rs`)
//! supporting `B = 1..4,096` concurrent `1v1`, `2v2`, and `3v3` arenas (`MAX_CARS_PER_ARENA = 6`:
//! slots `0..3` = Blue, `3..6` = Orange) with:
//! - Full 3D car kinematics (`Mat3` rotation, `ang_vel`, 4-wheel suspension raycasts on C1 arena SDF,
//!   floor/wall/ceiling driving, jump/hold-jump/double-jump/directional dodge/flip-cancel/wavedash/autoflip)
//! - Exact 34 Soccar boost pads, car-car bumps & supersonic demolitions
//! - Exact OBB-sphere car-ball collision with `ExtraForce` cooldown and 4-wheel mid-air flip-reset
//! - Training state-setter curriculum (kickoffs, aerials, walls/backboards, flip-reset setups,
//!   low-boost saves, ground dribbles/passes, boost scrambles) AND regulation 5-min + OT match mode
//! - Zero `#include`, zero float atomics, `arch="compute_86", use_fast_math=false`.

use anyhow::{Context, Result, ensure};
use cudarc::driver::{CudaFunction, CudaSlice, LaunchConfig, PushKernelArg};
use std::sync::Arc;
use thrive_cuda::CudaEnv;

use crate::{CarControls, EventSimWorld, Team};

pub const MAX_CARS_PER_ARENA: usize = 6;
pub const CAR_SCALARS_STRIDE: usize = 16;
pub const CAR_TIMERS_STRIDE: usize = 10;
pub const CAR_EVENTS_STRIDE: usize = 8;
pub const NUM_BOOST_PADS: usize = 34;

// Bitflags for `car_flags`
pub const CF_ON_GROUND: u32 = 1 << 0;
pub const CF_HAS_JUMPED: u32 = 1 << 1;
pub const CF_IS_HOLDING_JUMP: u32 = 1 << 2;
pub const CF_HAS_DOUBLE_JUMPED: u32 = 1 << 3;
pub const CF_HAS_FLIPPED: u32 = 1 << 4;
pub const CF_CAN_FLIP: u32 = 1 << 5;
pub const CF_IS_FLIPPING: u32 = 1 << 6;
pub const CF_PREV_JUMP_INPUT: u32 = 1 << 7;
pub const CF_GOT_FLIP_RESET: u32 = 1 << 8;
pub const CF_HAS_FLIP_RESET: u32 = 1 << 9;
pub const CF_IS_BOOSTING: u32 = 1 << 10;
pub const CF_IS_SUPERSONIC: u32 = 1 << 11;
pub const CF_IS_DEMOLISHED: u32 = 1 << 12;
pub const CF_ACTIVE: u32 = 1 << 13;

/// Simulation operating mode for an arena inside `GpuArenaBatch`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum ArenaRunMode {
    /// Training mode: resets on goal/episode timeout using rich Rocket League state-setting curriculum.
    TrainingCurriculum = 0,
    /// Full 5-minute (`300 s`) regulation + sudden-death overtime match mode with symmetric kickoffs.
    RegulationMatch = 1,
    /// Pure kickoff-only mode (deterministic/parity testing, never resets automatically unless called).
    ParityFixed = 2,
}

pub const GPU_ARENA_3D_CU: &str = include_str!("kernels/gpu_arena_3d.cu");

/// Full-3D GPU-resident parallel Rocket League simulator holding `n_arenas` concurrent
/// `1v1` / `2v2` / `3v3` arenas directly in VRAM (`~1.6 KiB` per arena = `< 4 MiB` for 2,048 arenas!).
pub struct GpuArenaBatch {
    pub env: Arc<CudaEnv>,
    pub n_arenas: usize,
    pub vram_allocated_bytes: usize,
    fn_init: CudaFunction,
    fn_clear_events: CudaFunction,
    fn_step_cars: CudaFunction,
    fn_step_world: CudaFunction,

    // Arena config
    pub arena_team_sizes: CudaSlice<u32>, // [n_arenas] in {1, 2, 3}
    pub arena_modes: CudaSlice<u32>,      // [n_arenas] ArenaRunMode

    // Ball state
    pub ball_pos: CudaSlice<f32>,            // [n_arenas * 3]
    pub ball_vel: CudaSlice<f32>,            // [n_arenas * 3]
    pub ball_ang: CudaSlice<f32>,            // [n_arenas * 3]
    pub ball_last_touch_car: CudaSlice<i32>, // [n_arenas] (-1 or 0..5)
    pub ball_last_touch_team: CudaSlice<i32>,// [n_arenas] (-1, 0=Blue, 1=Orange)

    // 34 Boost pads per arena (<= arena_time means active)
    pub pad_respawn_at: CudaSlice<f32>, // [n_arenas * 34]

    // Cars (6 slots per arena: 0..3 Blue, 3..6 Orange)
    pub car_pos: CudaSlice<f32>,       // [n_arenas * 6 * 3]
    pub car_vel: CudaSlice<f32>,       // [n_arenas * 6 * 3]
    pub car_rot: CudaSlice<f32>,       // [n_arenas * 6 * 9]
    pub car_ang: CudaSlice<f32>,       // [n_arenas * 6 * 3]
    pub car_surf_n: CudaSlice<f32>,    // [n_arenas * 6 * 3]
    pub car_flip_tq: CudaSlice<f32>,   // [n_arenas * 6 * 3]
    pub car_scalars: CudaSlice<f32>,   // [n_arenas * 6 * 16]
    pub car_timers: CudaSlice<f64>,    // [n_arenas * 6 * 10]
    pub car_flags: CudaSlice<u32>,     // [n_arenas * 6]
    pub car_controls: CudaSlice<f32>,  // [n_arenas * 6 * 8]
    pub car_events: CudaSlice<f32>,    // [n_arenas * 6 * 8]

    // Match clock & scoring state
    pub arena_time: CudaSlice<f32>,      // [n_arenas]
    pub time_remaining: CudaSlice<f32>,  // [n_arenas]
    pub scores: CudaSlice<i32>,          // [n_arenas * 2]
    pub step_goal_event: CudaSlice<i32>, // [n_arenas]
    pub match_done: CudaSlice<u32>,      // [n_arenas]
    pub kickoff_idx: CudaSlice<u32>,     // [n_arenas]
    pub in_overtime: CudaSlice<u32>,     // [n_arenas]
    pub step_tick: CudaSlice<u32>,       // [n_arenas]
    pub arena_rng: CudaSlice<u64>,       // [n_arenas]

    pub match_length_secs: f32,
    pub jitter_scale: f32,
    pub symmetric_tiebreak: bool,
    pub unlimited_boost: bool,
}

impl GpuArenaBatch {
    /// Allocate and initialize `n_arenas` full-3D Rocket League arenas on GPU.
    /// `team_sizes` must have length `n_arenas` with values in `1..=3`.
    pub fn new(
        env: Arc<CudaEnv>,
        team_sizes: &[u32],
        modes: &[ArenaRunMode],
        match_length_secs: f32,
        jitter_scale: f32,
        seed: u64,
    ) -> Result<Self> {
        let n_arenas = team_sizes.len();
        ensure!(n_arenas > 0, "GpuArenaBatch requires n_arenas >= 1");
        ensure!(modes.len() == n_arenas, "modes length must equal team_sizes length");

        let fn_init = env.load_kernel("gpu_arena_3d", GPU_ARENA_3D_CU, "arena3d_init")?;
        let fn_clear_events =
            env.load_kernel("gpu_arena_3d", GPU_ARENA_3D_CU, "arena3d_clear_step_events")?;
        let fn_step_cars = env.load_kernel("gpu_arena_3d", GPU_ARENA_3D_CU, "arena3d_step_cars")?;
        let fn_step_world =
            env.load_kernel("gpu_arena_3d", GPU_ARENA_3D_CU, "arena3d_step_world")?;

        let n_cars = n_arenas * MAX_CARS_PER_ARENA;
        let modes_u32: Vec<u32> = modes.iter().map(|m| *m as u32).collect();

        let arena_team_sizes = env.stream.clone_htod(team_sizes)?;
        let arena_modes = env.stream.clone_htod(&modes_u32)?;

        let ball_pos = env.alloc_f32(n_arenas * 3)?;
        let ball_vel = env.alloc_f32(n_arenas * 3)?;
        let ball_ang = env.alloc_f32(n_arenas * 3)?;
        let ball_last_touch_car = env.stream.alloc_zeros::<i32>(n_arenas)?;
        let ball_last_touch_team = env.stream.alloc_zeros::<i32>(n_arenas)?;
        let pad_respawn_at = env.alloc_f32(n_arenas * NUM_BOOST_PADS)?;

        let car_pos = env.alloc_f32(n_cars * 3)?;
        let car_vel = env.alloc_f32(n_cars * 3)?;
        let car_rot = env.alloc_f32(n_cars * 9)?;
        let car_ang = env.alloc_f32(n_cars * 3)?;
        let car_surf_n = env.alloc_f32(n_cars * 3)?;
        let car_flip_tq = env.alloc_f32(n_cars * 3)?;
        let car_scalars = env.alloc_f32(n_cars * CAR_SCALARS_STRIDE)?;
        let car_timers = env.alloc_f64(n_cars * CAR_TIMERS_STRIDE)?;
        let car_flags = env.alloc_u32(n_cars)?;
        let car_controls = env.alloc_f32(n_cars * 8)?;
        let car_events = env.alloc_f32(n_cars * CAR_EVENTS_STRIDE)?;

        let arena_time = env.alloc_f32(n_arenas)?;
        let time_remaining = env.alloc_f32(n_arenas)?;
        let scores = env.stream.alloc_zeros::<i32>(n_arenas * 2)?;
        let step_goal_event = env.stream.alloc_zeros::<i32>(n_arenas)?;
        let match_done = env.alloc_u32(n_arenas)?;
        let kickoff_idx = env.alloc_u32(n_arenas)?;
        let in_overtime = env.alloc_u32(n_arenas)?;
        let step_tick = env.alloc_u32(n_arenas)?;
        let arena_rng = env
            .stream
            .alloc_zeros::<u64>(n_arenas)
            .context("alloc arena_rng")?;

        let vram_allocated_bytes = n_arenas * ((9 + 34 + 2) * 4 + 5 * 4 + 6 * 4 + 8)
            + n_cars * ((24 + CAR_SCALARS_STRIDE + 8 + CAR_EVENTS_STRIDE) * 4 + CAR_TIMERS_STRIDE * 8 + 4);

        let mut batch = Self {
            env,
            n_arenas,
            vram_allocated_bytes,
            fn_init,
            fn_clear_events,
            fn_step_cars,
            fn_step_world,
            arena_team_sizes,
            arena_modes,
            ball_pos,
            ball_vel,
            ball_ang,
            ball_last_touch_car,
            ball_last_touch_team,
            pad_respawn_at,
            car_pos,
            car_vel,
            car_rot,
            car_ang,
            car_surf_n,
            car_flip_tq,
            car_scalars,
            car_timers,
            car_flags,
            car_controls,
            car_events,
            arena_time,
            time_remaining,
            scores,
            step_goal_event,
            match_done,
            kickoff_idx,
            in_overtime,
            step_tick,
            arena_rng,
            match_length_secs,
            jitter_scale,
            symmetric_tiebreak: true,
            unlimited_boost: false,
        };
        batch.reset_all(seed)?;
        Ok(batch)
    }

    /// Build the canonical mixed 70% 2v2 / 20% 1v1 / 10% 3v3 training curriculum batch.
    pub fn new_curriculum_mix(
        env: Arc<CudaEnv>,
        n_arenas: usize,
        episode_secs: f32,
        seed: u64,
    ) -> Result<Self> {
        let mut team_sizes = Vec::with_capacity(n_arenas);
        for i in 0..n_arenas {
            let p = i % 10;
            let ts = if p < 7 {
                2u32 // 70% 2v2
            } else if p < 9 {
                1u32 // 20% 1v1
            } else {
                3u32 // 10% 3v3
            };
            team_sizes.push(ts);
        }
        let modes = vec![ArenaRunMode::TrainingCurriculum; n_arenas];
        Self::new(env, &team_sizes, &modes, episode_secs, 1.0, seed)
    }

    /// Build a uniform evaluation batch (`team_size` ∈ {1, 2, 3}) in full 5-minute + OT mode.
    pub fn new_uniform_match_batch(
        env: Arc<CudaEnv>,
        n_arenas: usize,
        team_size: u32,
        match_secs: f32,
        jitter_scale: f32,
        seed: u64,
    ) -> Result<Self> {
        let team_sizes = vec![team_size.clamp(1, 3); n_arenas];
        let modes = vec![ArenaRunMode::RegulationMatch; n_arenas];
        Self::new(env, &team_sizes, &modes, match_secs, jitter_scale, seed)
    }

    pub fn vram_mib(&self) -> f64 {
        self.vram_allocated_bytes as f64 / (1024.0 * 1024.0)
    }

    /// Reset all arenas on GPU.
    pub fn reset_all(&mut self, seed: u64) -> Result<()> {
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
                .arg(&self.arena_team_sizes)
                .arg(&self.arena_modes)
                .arg(&self.match_length_secs)
                .arg(&self.jitter_scale)
                .arg(&seed)
                .arg(&mut self.ball_pos)
                .arg(&mut self.ball_vel)
                .arg(&mut self.ball_ang)
                .arg(&mut self.ball_last_touch_car)
                .arg(&mut self.ball_last_touch_team)
                .arg(&mut self.pad_respawn_at)
                .arg(&mut self.car_pos)
                .arg(&mut self.car_vel)
                .arg(&mut self.car_rot)
                .arg(&mut self.car_ang)
                .arg(&mut self.car_surf_n)
                .arg(&mut self.car_flip_tq)
                .arg(&mut self.car_scalars)
                .arg(&mut self.car_timers)
                .arg(&mut self.car_flags)
                .arg(&mut self.car_controls)
                .arg(&mut self.car_events)
                .arg(&mut self.arena_time)
                .arg(&mut self.time_remaining)
                .arg(&mut self.scores)
                .arg(&mut self.step_goal_event)
                .arg(&mut self.match_done)
                .arg(&mut self.kickoff_idx)
                .arg(&mut self.in_overtime)
                .arg(&mut self.step_tick)
                .arg(&mut self.arena_rng)
                .launch(cfg)?;
        }
        Ok(())
    }

    /// Zero accumulated per-step car & goal events before running a multi-tick decision interval.
    pub fn clear_step_events(&mut self) -> Result<()> {
        let n = self.n_arenas as i32;
        let total = (self.n_arenas * MAX_CARS_PER_ARENA * CAR_EVENTS_STRIDE).max(self.n_arenas);
        let cfg = LaunchConfig {
            grid_dim: (total.div_ceil(256).min(1024) as u32, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        unsafe {
            self.env
                .stream
                .launch_builder(&self.fn_clear_events)
                .arg(&n)
                .arg(&mut self.car_events)
                .arg(&mut self.step_goal_event)
                .arg(&mut self.car_flags)
                .launch(cfg)?;
        }
        Ok(())
    }

    /// Advance all `n_arenas` by `n_ticks` exact 120 Hz physics ticks on GPU (zero host sync!).
    pub fn step_ticks(&mut self, n_ticks: usize) -> Result<()> {
        let n = self.n_arenas as i32;
        let dt: f32 = 1.0 / 120.0;
        let dt_d: f64 = 1.0 / 120.0;
        let unlim: i32 = if self.unlimited_boost { 1 } else { 0 };
        let sym_tb: i32 = if self.symmetric_tiebreak { 1 } else { 0 };

        let car_cfg = LaunchConfig {
            grid_dim: ((self.n_arenas * MAX_CARS_PER_ARENA).div_ceil(256) as u32, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let arena_cfg = LaunchConfig {
            grid_dim: (self.n_arenas.div_ceil(256) as u32, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };

        for _ in 0..n_ticks {
            unsafe {
                self.env
                    .stream
                    .launch_builder(&self.fn_step_cars)
                    .arg(&n)
                    .arg(&dt_d)
                    .arg(&unlim)
                    .arg(&mut self.car_pos)
                    .arg(&mut self.car_vel)
                    .arg(&mut self.car_rot)
                    .arg(&mut self.car_ang)
                    .arg(&mut self.car_surf_n)
                    .arg(&mut self.car_flip_tq)
                    .arg(&mut self.car_scalars)
                    .arg(&mut self.car_timers)
                    .arg(&mut self.car_flags)
                    .arg(&self.car_controls)
                    .arg(&self.arena_time)
                    .arg(&self.match_done)
                    .launch(car_cfg)?;

                self.env
                    .stream
                    .launch_builder(&self.fn_step_world)
                    .arg(&n)
                    .arg(&dt)
                    .arg(&sym_tb)
                    .arg(&self.match_length_secs)
                    .arg(&self.jitter_scale)
                    .arg(&self.arena_team_sizes)
                    .arg(&self.arena_modes)
                    .arg(&mut self.ball_pos)
                    .arg(&mut self.ball_vel)
                    .arg(&mut self.ball_ang)
                    .arg(&mut self.ball_last_touch_car)
                    .arg(&mut self.ball_last_touch_team)
                    .arg(&mut self.pad_respawn_at)
                    .arg(&mut self.car_pos)
                    .arg(&mut self.car_vel)
                    .arg(&mut self.car_rot)
                    .arg(&mut self.car_ang)
                    .arg(&mut self.car_surf_n)
                    .arg(&mut self.car_flip_tq)
                    .arg(&mut self.car_scalars)
                    .arg(&mut self.car_timers)
                    .arg(&mut self.car_flags)
                    .arg(&mut self.car_events)
                    .arg(&mut self.arena_time)
                    .arg(&mut self.time_remaining)
                    .arg(&mut self.scores)
                    .arg(&mut self.step_goal_event)
                    .arg(&mut self.match_done)
                    .arg(&mut self.kickoff_idx)
                    .arg(&mut self.in_overtime)
                    .arg(&mut self.step_tick)
                    .arg(&mut self.arena_rng)
                    .launch(arena_cfg)?;
            }
        }
        Ok(())
    }

    /// Upload a CPU `EventSimWorld` into arena index `0` (for bit-tight parity & scenario tests).
    pub fn upload_world_to_arena0(&mut self, world: &EventSimWorld) -> Result<()> {
        let mut bp = self.env.stream.clone_dtoh(&self.ball_pos)?;
        let mut bv = self.env.stream.clone_dtoh(&self.ball_vel)?;
        let mut ba = self.env.stream.clone_dtoh(&self.ball_ang)?;
        bp[0] = world.ball.pos.x;
        bp[1] = world.ball.pos.y;
        bp[2] = world.ball.pos.z;
        bv[0] = world.ball.vel.x;
        bv[1] = world.ball.vel.y;
        bv[2] = world.ball.vel.z;
        ba[0] = world.ball.ang_vel.x;
        ba[1] = world.ball.ang_vel.y;
        ba[2] = world.ball.ang_vel.z;
        self.env.stream.memcpy_htod(&bp, &mut self.ball_pos)?;
        self.env.stream.memcpy_htod(&bv, &mut self.ball_vel)?;
        self.env.stream.memcpy_htod(&ba, &mut self.ball_ang)?;

        let mut pads = self.env.stream.clone_dtoh(&self.pad_respawn_at)?;
        for (pi, pad) in world.arena.boost_pads.iter().enumerate().take(34) {
            pads[pi] = if pad.is_active { 0.0 } else { pad.respawn_at as f32 };
        }
        self.env.stream.memcpy_htod(&pads, &mut self.pad_respawn_at)?;

        let mut cp = self.env.stream.clone_dtoh(&self.car_pos)?;
        let mut cv = self.env.stream.clone_dtoh(&self.car_vel)?;
        let mut cr = self.env.stream.clone_dtoh(&self.car_rot)?;
        let mut ca = self.env.stream.clone_dtoh(&self.car_ang)?;
        let mut csn = self.env.stream.clone_dtoh(&self.car_surf_n)?;
        let mut cft = self.env.stream.clone_dtoh(&self.car_flip_tq)?;
        let mut csc = self.env.stream.clone_dtoh(&self.car_scalars)?;
        let mut ctm = self.env.stream.clone_dtoh(&self.car_timers)?;
        let mut cfl = self.env.stream.clone_dtoh(&self.car_flags)?;
        for s in 0..6 {
            cfl[s] = 0;
        }
        let mut b_slot = 0usize;
        let mut o_slot = 3usize;
        let mut last_touch_slot: i32 = -1;
        for car in &world.cars {
            let slot = if car.team == Team::Blue {
                if b_slot >= 3 {
                    continue;
                }
                let x = b_slot;
                b_slot += 1;
                x
            } else {
                if o_slot >= 6 {
                    continue;
                }
                let x = o_slot;
                o_slot += 1;
                x
            };
            if world.ball.last_touch_car == Some(car.id) {
                last_touch_slot = slot as i32;
            }
            cp[slot * 3] = car.pos.x;
            cp[slot * 3 + 1] = car.pos.y;
            cp[slot * 3 + 2] = car.pos.z;
            cv[slot * 3] = car.vel.x;
            cv[slot * 3 + 1] = car.vel.y;
            cv[slot * 3 + 2] = car.vel.z;
            for col in 0..3 {
                let v = car.rot.col(col);
                cr[slot * 9 + col * 3] = v.x;
                cr[slot * 9 + col * 3 + 1] = v.y;
                cr[slot * 9 + col * 3 + 2] = v.z;
            }
            ca[slot * 3] = car.ang_vel.x;
            ca[slot * 3 + 1] = car.ang_vel.y;
            ca[slot * 3 + 2] = car.ang_vel.z;
            csn[slot * 3] = car.surface_normal.x;
            csn[slot * 3 + 1] = car.surface_normal.y;
            csn[slot * 3 + 2] = car.surface_normal.z;
            cft[slot * 3] = car.flip_torque_local.x;
            cft[slot * 3 + 1] = car.flip_torque_local.y;
            cft[slot * 3 + 2] = car.flip_torque_local.z;

            let sb = slot * CAR_SCALARS_STRIDE;
            csc[sb] = car.boost;
            csc[sb + 1] = car.wheels_contact_avg;
            csc[sb + 2] = car.handbrake_blend;
            csc[sb + 3] = car.jump_time as f32;
            csc[sb + 4] = car.flip_timer as f32;
            csc[sb + 5] = car.flip_time as f32;
            csc[sb + 6] = car.air_time_since_jump as f32;
            csc[sb + 7] = car.boost_time as f32;
            csc[sb + 8] = car.auto_flip_timer as f32;
            csc[sb + 9] = car.auto_flip_torque_scale;
            csc[sb + 10] = car.supersonic_timer as f32;
            csc[sb + 11] = car.respawn_at as f32;
            csc[sb + 12] = car.extra_force_ready_at as f32;
            csc[sb + 13] = car.dodge_deadzone;
            csc[sb + 14] = world.time as f32;
            csc[sb + 15] = car.bump_ready_at as f32;

            let tb = slot * CAR_TIMERS_STRIDE;
            ctm[tb] = car.jump_time;
            ctm[tb + 1] = car.flip_timer;
            ctm[tb + 2] = car.flip_time;
            ctm[tb + 3] = car.air_time_since_jump;
            ctm[tb + 4] = car.boost_time;
            ctm[tb + 5] = car.auto_flip_timer;
            ctm[tb + 6] = car.supersonic_timer;
            ctm[tb + 7] = car.respawn_at;
            ctm[tb + 8] = car.extra_force_ready_at;
            ctm[tb + 9] = world.time;

            let mut fl = CF_ACTIVE | (((car.wheels_on_surface as u32) & 7) << 16);
            if car.on_ground { fl |= CF_ON_GROUND; }
            if car.has_jumped { fl |= CF_HAS_JUMPED; }
            if car.is_holding_jump { fl |= CF_IS_HOLDING_JUMP; }
            if car.has_double_jumped { fl |= CF_HAS_DOUBLE_JUMPED; }
            if car.has_flipped { fl |= CF_HAS_FLIPPED; }
            if car.can_flip { fl |= CF_CAN_FLIP; }
            if car.is_flipping { fl |= CF_IS_FLIPPING; }
            if car.prev_jump_input { fl |= CF_PREV_JUMP_INPUT; }
            if car.got_flip_reset { fl |= CF_GOT_FLIP_RESET; }
            if car.has_flip_reset { fl |= CF_HAS_FLIP_RESET; }
            if car.is_boosting { fl |= CF_IS_BOOSTING; }
            if car.is_supersonic { fl |= CF_IS_SUPERSONIC; }
            if car.is_demolished { fl |= CF_IS_DEMOLISHED; }
            cfl[slot] = fl;
        }
        self.env.stream.memcpy_htod(&cp, &mut self.car_pos)?;
        self.env.stream.memcpy_htod(&cv, &mut self.car_vel)?;
        self.env.stream.memcpy_htod(&cr, &mut self.car_rot)?;
        self.env.stream.memcpy_htod(&ca, &mut self.car_ang)?;
        self.env.stream.memcpy_htod(&csn, &mut self.car_surf_n)?;
        self.env.stream.memcpy_htod(&cft, &mut self.car_flip_tq)?;
        self.env.stream.memcpy_htod(&csc, &mut self.car_scalars)?;
        self.env.stream.memcpy_htod(&ctm, &mut self.car_timers)?;
        self.env.stream.memcpy_htod(&cfl, &mut self.car_flags)?;

        let mut at = self.env.stream.clone_dtoh(&self.arena_time)?;
        at[0] = world.time as f32;
        self.env.stream.memcpy_htod(&at, &mut self.arena_time)?;
        let mut tr = self.env.stream.clone_dtoh(&self.time_remaining)?;
        tr[0] = world.time_remaining as f32;
        self.env.stream.memcpy_htod(&tr, &mut self.time_remaining)?;
        let mut ltc = self.env.stream.clone_dtoh(&self.ball_last_touch_car)?;
        let mut ltt = self.env.stream.clone_dtoh(&self.ball_last_touch_team)?;
        ltc[0] = last_touch_slot;
        ltt[0] = match world.ball.last_touch_team {
            Some(Team::Blue) => 0,
            Some(Team::Orange) => 1,
            None => -1,
        };
        self.env.stream.memcpy_htod(&ltc, &mut self.ball_last_touch_car)?;
        self.env.stream.memcpy_htod(&ltt, &mut self.ball_last_touch_team)?;
        Ok(())
    }

    /// Upload controls for arena 0 (slot layout: Blue 0..ts, Orange 3..3+ts).
    pub fn upload_controls_arena0(&mut self, slot_ctrls: &[(usize, CarControls)]) -> Result<()> {
        let mut ctrl = self.env.stream.clone_dtoh(&self.car_controls)?;
        for &(slot, c) in slot_ctrls {
            let b = slot * 8;
            ctrl[b] = c.throttle;
            ctrl[b + 1] = c.steer;
            ctrl[b + 2] = c.pitch;
            ctrl[b + 3] = c.yaw;
            ctrl[b + 4] = c.roll;
            ctrl[b + 5] = if c.jump { 1.0 } else { 0.0 };
            ctrl[b + 6] = if c.boost { 1.0 } else { 0.0 };
            ctrl[b + 7] = if c.handbrake { 1.0 } else { 0.0 };
        }
        self.env.stream.memcpy_htod(&ctrl, &mut self.car_controls)?;
        Ok(())
    }

    /// Download arena scores `(blue_score, orange_score)` for all `n_arenas`.
    pub fn download_scores(&self) -> Result<Vec<(i32, i32)>> {
        let s = self.env.stream.clone_dtoh(&self.scores)?;
        Ok((0..self.n_arenas).map(|a| (s[a * 2], s[a * 2 + 1])).collect())
    }

    /// Return how many arenas have finished (`match_done == 1`).
    pub fn count_done(&self) -> Result<usize> {
        let d = self.env.stream.clone_dtoh(&self.match_done)?;
        Ok(d.iter().filter(|&&v| v != 0).count())
    }
}
