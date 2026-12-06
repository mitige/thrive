//! `GpuRlWorkspace`: persistent VRAM allocation, shape invariants, and arena reset helpers.

use anyhow::Result;
use cudarc::driver::CudaSlice;
use std::sync::Arc;
use thrive_brain::{
    ACTOR_CONT, ACTOR_OUT, BrainInputBatch, D_MODEL, InferScratch, MergedLoopWeights,
    WORLD_AUX_DIM, WORLD_PRED_DIM, TrainScratch,
};
use thrive_cuda::CudaEnv;
use thrive_sim::{ArenaRunMode, GpuArenaBatch, MAX_CARS_PER_ARENA};

use crate::gpu_boss::GpuCorpusBossPool;
use crate::gpu_obs_motor::{GpuSampledActionStep, GpuVisionMotorBatch};

use super::kernels::GpuRolloutOps;
use super::rollout::{GpuMinibatchScratch, GpuRolloutBuffer, curriculum_mix_team_sizes};

/// Persistent GPU-resident RL rollout + PPO workspace (zero per-iteration allocations!).
pub struct GpuRlWorkspace {
    pub env: Arc<CudaEnv>,
    pub ops: GpuRolloutOps,
    pub n_arenas: usize,
    /// Prefix of arenas `[0..sp_both_teams_arenas)` where BOTH Blue & Orange cars train simultaneously
    /// in symmetric `LiveSelfPlay` (`2x` learner transitions per rollout, `0%` wasted GPU rollout compute!).
    pub sp_both_teams_arenas: usize,
    pub team_sizes: Vec<u32>,
    pub blue_cars_h: Vec<i32>,
    pub orange_cars_h: Vec<i32>,
    pub blue_cars_d: CudaSlice<i32>,
    pub orange_cars_d: CudaSlice<i32>,
    pub arenas: GpuArenaBatch,
    /// Single unified GPU vision/motor batch covering ALL 6 car slots per arena (Blue + Orange).
    pub vm: GpuVisionMotorBatch,
    pub boss_pool: GpuCorpusBossPool,
    pub buf: GpuRolloutBuffer,
    pub(crate) mb_sc: GpuMinibatchScratch,
    pub(super) fused_cap: usize,
    pub brain_in_b: BrainInputBatch,
    pub brain_in_o: BrainInputBatch,
    pub mirror_x_b: CudaSlice<u32>,
    pub mirror_x_o: CudaSlice<u32>,
    pub infer_sc: InferScratch,
    pub train_sc: Option<TrainScratch>,
    pub merged_self: MergedLoopWeights,
    pub sampled_b: GpuSampledActionStep,
    pub prev_mu_b: CudaSlice<f32>,
    pub prev_mir_b: CudaSlice<u32>,
    pub actor_exec_b: CudaSlice<f32>,
    pub logp_h_b: CudaSlice<f32>,
    pub logp_g_b: CudaSlice<f32>,
    pub(super) sp_actor_g_o: CudaSlice<f32>,
    pub(super) sp_mirror_o: CudaSlice<u32>,
    pub(crate) boot_vp: CudaSlice<f32>,
    pub(crate) boot_vc: CudaSlice<f32>,
    pub(super) prev_kick_z: CudaSlice<u32>,
    /// Pre-step `kickoff_idx` from step `t - 1` so CAPS detects resets on the FIRST step of a new episode.
    pub(super) prev_caps_kick: CudaSlice<u32>,
    /// Pre-step `car_flags` from step `t - 1` so CAPS masks `ground -> air` takeoff air-axis transitions.
    pub(super) prev_caps_flags: CudaSlice<u32>,
    pub(super) prev_ball_pv: CudaSlice<f32>,
    pub(super) prev_kick: CudaSlice<u32>,
    pub(super) prev_touch_car: CudaSlice<i32>,
    pub(super) prev_car_pvb: CudaSlice<f32>,
    pub(super) prev_car_flags: CudaSlice<u32>,
    pub(super) ks_ctrl8: CudaSlice<f32>,
    pub(super) step_rew_h: CudaSlice<f32>,
    pub(super) step_rew_g: CudaSlice<f32>,
    pub(super) step_done: CudaSlice<f32>,
    pub(super) step_wm_mask: CudaSlice<f32>,
    pub(super) step_act_dt: CudaSlice<f32>,
    pub(super) step_wm_tgt: CudaSlice<f32>,
    pub(super) step_beh_cls: CudaSlice<u32>,
    pub(super) perm: Vec<i32>,
    /// Per-slice persistent CfC `z_prev` for NON-FUSED neural opponent slices (hist snapshots,
    /// league exploiters, overflow self-play). Each slice owns its recurrent state across ticks;
    /// a shared `brain_in_o.z_prev` would let >=2 non-fused slices corrupt each other's state.
    pub(super) slice_z_prev: Vec<CudaSlice<f32>>,
    /// Last opponent identity `(label, snapshot_w_bf16_dev_ptr, arena_start, arena_end)` per slice;
    /// whenever a slice swaps to a different snapshot/opponent/range, its `slice_z_prev` is zeroed.
    pub(super) slice_opp_id: Vec<(String, u64, usize, usize)>,
    /// Exact-Slater per-arena state machines + shared receiver pass book (`slater.rs` layout).
    pub(super) slater_state: CudaSlice<f64>,
    /// Per-car `[dense, event] x 5 classes` of the current step.
    pub(super) slater_out: CudaSlice<f32>,
    /// Per-arena event counters / reward sums, accumulated over one rollout (learner cars only).
    pub(super) slater_cnt: CudaSlice<f32>,
    /// `1` for every learner-controlled car slot (`blue_cars_h`), `0` otherwise.
    pub(super) learner_mask: CudaSlice<u32>,
}

impl GpuRlWorkspace {
    pub fn new(
        env: Arc<CudaEnv>,
        n_arenas: usize,
        uniform_team_size: Option<u32>,
        rollout_steps: usize,
        minibatch_size: usize,
        episode_secs: f32,
        use_elite: bool,
        seed: u64,
    ) -> Result<Self> {
        Self::new_with_selfplay_arenas(
            env,
            n_arenas,
            uniform_team_size,
            0,
            rollout_steps,
            minibatch_size,
            episode_secs,
            use_elite,
            seed,
        )
    }

    /// Create a GPU RL workspace where arenas `[0..sp_both_teams_arenas)` train on BOTH Blue AND
    /// Orange cars simultaneously (`2x` real learner transitions for `0.0s` extra rollout time!).
    #[allow(clippy::too_many_arguments)]
    pub fn new_with_selfplay_arenas(
        env: Arc<CudaEnv>,
        n_arenas: usize,
        uniform_team_size: Option<u32>,
        sp_both_teams_arenas: usize,
        rollout_steps: usize,
        minibatch_size: usize,
        episode_secs: f32,
        use_elite: bool,
        seed: u64,
    ) -> Result<Self> {
        let ops = GpuRolloutOps::new(&env)?;
        let sp_both = sp_both_teams_arenas.min(n_arenas);
        let team_sizes = match uniform_team_size {
            Some(ts) => vec![ts.clamp(1, 3); n_arenas],
            None => curriculum_mix_team_sizes(n_arenas),
        };
        let modes = vec![ArenaRunMode::TrainingCurriculum; n_arenas];
        let arenas = GpuArenaBatch::new(env.clone(), &team_sizes, &modes, episode_secs, 1.0, seed)?;
        let mut blue_cars_h = Vec::with_capacity(n_arenas * 4);
        let mut orange_cars_h = Vec::with_capacity(n_arenas * 2);
        for (a, &ts_raw) in team_sizes.iter().enumerate() {
            let ts = (ts_raw as usize).clamp(1, 3);
            for s in 0..ts {
                blue_cars_h.push((a * MAX_CARS_PER_ARENA + s) as i32);
            }
            if a < sp_both {
                for s in 0..ts {
                    blue_cars_h.push((a * MAX_CARS_PER_ARENA + 3 + s) as i32);
                }
            } else {
                for s in 0..ts {
                    orange_cars_h.push((a * MAX_CARS_PER_ARENA + 3 + s) as i32);
                }
            }
        }
        let b_agents = blue_cars_h.len();
        let n_orange = orange_cars_h.len().max(1);
        let blue_cars_d = env.stream.clone_htod(&blue_cars_h)?;
        let orange_cars_d = if orange_cars_h.is_empty() {
            env.stream.alloc_zeros::<i32>(1)?
        } else {
            env.stream.clone_htod(&orange_cars_h)?
        };

        let mut vm = GpuVisionMotorBatch::new(env.clone(), &arenas, use_elite, seed ^ 0xB10E)?;
        let mut cm_b = vec![0u32; n_arenas * MAX_CARS_PER_ARENA];
        for &c in &blue_cars_h {
            cm_b[c as usize] = 1;
        }
        vm.set_controlled_mask(&cm_b)?;

        let mut boss_pool = GpuCorpusBossPool::new(env.clone(), n_arenas, b_agents.max(n_orange))?;
        boss_pool.reset_all_state(&arenas)?;

        let buf = GpuRolloutBuffer::new(&env, rollout_steps, b_agents)?;
        let mb_sc = GpuMinibatchScratch::new(&env, minibatch_size)?;
        // Fused Blue + LiveSelfPlay Orange inference capacity (keeps peak InferScratch tight for 12 GB RTX 3060!)
        let fused_cap = if n_arenas <= 640 {
            b_agents + n_orange
        } else {
            b_agents + (n_orange * 65).div_ceil(100)
        };
        let brain_in_b = BrainInputBatch::alloc_empty(&env, fused_cap)?;
        let brain_in_o = BrainInputBatch::alloc_empty(&env, n_orange)?;
        let mirror_x_b = env.alloc_u32(fused_cap)?;
        let mirror_x_o = env.alloc_u32(n_orange)?;
        let infer_sc = InferScratch::new(&env, fused_cap.max(n_orange))?;
        let merged_self = MergedLoopWeights::new(&env)?;
        let sampled_b = GpuSampledActionStep::new(&env, b_agents)?;
        let prev_mu_b = env.stream.clone_htod(&vec![0.5_f32; b_agents * ACTOR_CONT])?;
        let prev_mir_b = env.alloc_u32(b_agents)?;
        let actor_exec_b = env.alloc_f32(b_agents * ACTOR_OUT)?;
        let logp_h_b = env.alloc_f32(b_agents)?;
        let logp_g_b = env.alloc_f32(b_agents)?;
        let sp_actor_g_o = env.alloc_f32(n_orange * ACTOR_OUT)?;
        let sp_mirror_o = env.alloc_u32(n_orange)?;
        let boot_vp = env.alloc_f32(b_agents)?;
        let boot_vc = env.alloc_f32(b_agents)?;
        let mut prev_kick_z = env.alloc_u32(n_arenas)?;
        env.stream.memcpy_dtod(&arenas.kickoff_idx, &mut prev_kick_z)?;
        let mut prev_caps_kick = env.alloc_u32(n_arenas)?;
        env.stream.memcpy_dtod(&arenas.kickoff_idx, &mut prev_caps_kick)?;
        let mut prev_caps_flags = env.alloc_u32(n_arenas * MAX_CARS_PER_ARENA)?;
        env.stream.memcpy_dtod(&arenas.car_flags, &mut prev_caps_flags)?;

        let prev_ball_pv = env.alloc_f32(n_arenas * 6)?;
        let prev_kick = env.alloc_u32(n_arenas)?;
        let prev_touch_car = env.stream.alloc_zeros::<i32>(n_arenas)?;
        let prev_car_pvb = env.alloc_f32(n_arenas * MAX_CARS_PER_ARENA * 7)?;
        let prev_car_flags = env.alloc_u32(n_arenas * MAX_CARS_PER_ARENA)?;
        let ks_ctrl8 = env.alloc_f32(b_agents * 8)?;
        let step_rew_h = env.alloc_f32(b_agents)?;
        let step_rew_g = env.alloc_f32(b_agents)?;
        let step_done = env.alloc_f32(b_agents)?;
        let step_wm_mask = env.alloc_f32(b_agents)?;
        let step_act_dt = env.alloc_f32(b_agents * WORLD_AUX_DIM)?;
        let step_wm_tgt = env.alloc_f32(b_agents * WORLD_PRED_DIM)?;
        let step_beh_cls = env.alloc_u32(b_agents)?;
        let perm = (0..buf.total_transitions() as i32).collect();
        let slater_state = env
            .stream
            .alloc_zeros::<f64>(n_arenas * crate::slater::SLATER_ARENA_STRIDE)?;
        let slater_out = env
            .stream
            .alloc_zeros::<f32>(n_arenas * MAX_CARS_PER_ARENA * crate::slater::SLATER_OUT_PER_CAR)?;
        let slater_cnt = env
            .stream
            .alloc_zeros::<f32>(n_arenas * crate::slater::SLATER_N_COUNTERS)?;
        let mut learner_mask_h = vec![0u32; n_arenas * MAX_CARS_PER_ARENA];
        for &c in &blue_cars_h {
            learner_mask_h[c as usize] = 1;
        }
        let learner_mask = env.stream.clone_htod(&learner_mask_h)?;

        Ok(Self {
            env,
            ops,
            n_arenas,
            sp_both_teams_arenas: sp_both,
            team_sizes,
            blue_cars_h,
            orange_cars_h,
            blue_cars_d,
            orange_cars_d,
            arenas,
            vm,
            boss_pool,
            buf,
            mb_sc,
            fused_cap,
            brain_in_b,
            brain_in_o,
            mirror_x_b,
            mirror_x_o,
            infer_sc,
            train_sc: None,
            merged_self,
            sampled_b,
            prev_mu_b,
            prev_mir_b,
            actor_exec_b,
            logp_h_b,
            logp_g_b,
            sp_actor_g_o,
            sp_mirror_o,
            boot_vp,
            boot_vc,
            prev_kick_z,
            prev_caps_kick,
            prev_caps_flags,
            prev_ball_pv,
            prev_kick,
            prev_touch_car,
            prev_car_pvb,
            prev_car_flags,
            ks_ctrl8,
            step_rew_h,
            step_rew_g,
            step_done,
            step_wm_mask,
            step_act_dt,
            step_wm_tgt,
            step_beh_cls,
            perm,
            slice_z_prev: Vec::new(),
            slice_opp_id: Vec::new(),
            slater_state,
            slater_out,
            slater_cnt,
            learner_mask,
        })
    }

    pub fn b_agents(&self) -> usize {
        self.blue_cars_h.len()
    }

    /// Zero `slice_z_prev[si]` whenever opponent slice `si` swaps to a different snapshot id,
    /// GPU weight buffer pointer, or arena range between rollout iterations.
    pub(super) fn sync_slice_opponent_id(
        &mut self,
        si: usize,
        id: String,
        dev_ptr: u64,
        arena_start: usize,
        arena_end: usize,
    ) -> Result<()> {
        while self.slice_opp_id.len() <= si {
            self.slice_opp_id.push((String::new(), 0, 0, 0));
        }
        let cur = &self.slice_opp_id[si];
        if cur.0 != id || cur.1 != dev_ptr || cur.2 != arena_start || cur.3 != arena_end {
            if si < self.slice_z_prev.len() {
                self.env.stream.memset_zeros(&mut self.slice_z_prev[si])?;
            }
            self.slice_opp_id[si] = (id, dev_ptr, arena_start, arena_end);
        }
        Ok(())
    }

    /// Ensure opponent slice `si` owns a persistent `z_prev` buffer of `cnt * D_MODEL` floats and
    /// copy it into the shared `brain_in_o.z_prev` staging rows `[0..cnt)` before inference.
    /// Each non-fused neural slice keeps its OWN recurrent state across ticks (no cross-slice poison).
    pub(super) fn load_slice_z_prev(&mut self, si: usize, cnt: usize) -> Result<()> {
        let need = cnt * D_MODEL;
        while self.slice_z_prev.len() <= si {
            self.slice_z_prev.push(self.env.stream.alloc_zeros::<f32>(1)?);
        }
        if self.slice_z_prev[si].len() < need {
            self.slice_z_prev[si] = self.env.stream.alloc_zeros::<f32>(need)?;
        }
        if cnt > 0 {
            self.env.stream.memcpy_dtod(
                &self.slice_z_prev[si].slice(0..need),
                &mut self.brain_in_o.z_prev.slice_mut(0..need),
            )?;
        }
        Ok(())
    }

    pub fn reset_arenas(&mut self, seed: u64, use_elite: bool) -> Result<()> {
        self.arenas.reset_all(seed)?;
        self.vm.reinit(&self.arenas, use_elite, seed ^ 0xB10E)?;
        self.boss_pool.reset_all_state(&self.arenas)?;
        self.env.stream.memcpy_dtod(&self.arenas.kickoff_idx, &mut self.prev_kick_z)?;
        self.env.stream.memcpy_dtod(&self.arenas.kickoff_idx, &mut self.prev_caps_kick)?;
        self.env.stream.memcpy_dtod(&self.arenas.car_flags, &mut self.prev_caps_flags)?;
        // Fresh episodes start with ZERO recurrent CfC state for every agent (fused + per-slice);
        // `reset_all` re-seeds kickoff_idx, so the watermark alone would not trigger a z-reset.
        self.env.stream.memset_zeros(&mut self.brain_in_b.z_prev)?;
        self.env.stream.memset_zeros(&mut self.brain_in_o.z_prev)?;
        for z in &mut self.slice_z_prev {
            self.env.stream.memset_zeros(z)?;
        }
        self.slice_opp_id.clear();
        // Fresh episodes: every Slater book/attempt/aerial state machine starts empty (GigaLearn `Reset`).
        self.env.stream.memset_zeros(&mut self.slater_state)?;
        self.env.stream.memset_zeros(&mut self.slater_cnt)?;
        self.env
            .stream
            .memcpy_htod(&vec![0.5_f32; self.b_agents() * ACTOR_CONT], &mut self.prev_mu_b)?;
        Ok(())
    }
}
