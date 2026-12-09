//! CT-PPO + `RePPO` configuration/report types, exploiter styles, and the fused
//! `GpuRlWorkspace::collect_and_update` rollout + minibatch update step.

use anyhow::{Result, ensure};
use cudarc::driver::{CudaSlice, DevicePtr, LaunchConfig, PushKernelArg};
use serde::{Deserialize, Serialize};
use std::time::Instant;
use thrive_brain::{
    ACTOR_BIN, ACTOR_CONT, ACTOR_OUT, BrainHeadGradients, BrainOptimizer, CRITIC_BINS, CRITIC_SIGMA,
    CRITIC_V_MAX, CRITIC_V_MIN, D_MODEL, GpuBrain, LoopControl, MergedLoopWeights, WeightSnapshot,
    PrecisionMode, TrainScratch,
};
use thrive_choice::Stage;
use thrive_corpus::{ActionMode, CorpusModel};
use thrive_kernels::{CtPpoLossConfig, KernelBank};
use thrive_math::SplitMix64;
use thrive_sim::MAX_CARS_PER_ARENA;

use crate::genome::EvoGenome;
use crate::rewards::PlantedTrapMode;
use crate::slater::{RewardSet, SLATER_N_COUNTERS, SlaterWeights};
use crate::trainer::RHO_SOVEREIGN_DISCOUNT;

use super::kernels::SlaterKernelInputs;
use super::nvml_vram_used_mib;
use super::rollout::{ArenaOpponentSlice, GpuBrainOpponent};
use super::workspace::GpuRlWorkspace;

/// Dedicated anti-strategy exploiter reward specialization (`Stage S4-S5+` PSRO + final gate).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[repr(i32)]
pub enum ExploiterStyle {
    /// Standard canonical `thrive` training.
    Normal = 0,
    /// Punishes kickoff timing with fake kickoffs & immediate counter-possession.
    FakeKickoffCounter = 1,
    /// Punishes over-committing with slow ground dribbles & delayed flicks.
    SlowDribbleFlick = 2,
    /// Punishes passive defense with deliberate bumps & demos opening the net.
    BumpDemoOpen = 3,
    /// Punishes boost-hungry rotations via opponent-half pad suffocation & zone pressure.
    BoostStarveSuffocation = 4,
    /// Punishes slow aerial setups with instant early midfield challenges & cutoffs.
    EarlyChallengeCutoff = 5,
    /// Punishes backboard/goal-line positioning with chaotic high backboard/ceiling timings.
    BackboardCeilingChaos = 6,
}

impl ExploiterStyle {
    pub fn label(self) -> &'static str {
        match self {
            Self::Normal => "normal",
            Self::FakeKickoffCounter => "fake-kickoff-counter",
            Self::SlowDribbleFlick => "slow-dribble-flick",
            Self::BumpDemoOpen => "bump-demo-open",
            Self::BoostStarveSuffocation => "boost-starve",
            Self::EarlyChallengeCutoff => "early-challenge",
            Self::BackboardCeilingChaos => "backboard-ceiling",
        }
    }
}

// =========================================================================
// Stages S1 -> S5+: GPU-Resident Parallel CT-PPO + RePPO + Mixed League Engine
// =========================================================================

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GpuPpoConfig {
    pub n_arenas: usize,           // e.g. 512 (70% 2v2 / 20% 1v1 / 10% 3v3) or 256 uniform
    pub uniform_team_size: Option<u32>, // None = 70/20/10 mix, Some(2) = pure 2v2, Some(1) = pure 1v1
    pub rollout_steps: usize,      // e.g. 32 -> ~31,136 transitions per rollout!
    pub tick_skip: usize,          // 8 ticks = 15 Hz
    pub ppo_epochs: usize,         // 2..3
    pub minibatch_size: usize,     // 256
    pub k_rollout: usize,          // 1..3
    pub k_train: usize,            // 2..4
    pub lr: f32,
    pub clip_eps: f32,
    pub ent_coef: f32,
    pub caps_t_coef: f32,
    pub wm_coef: f32,
    pub critic_coef: f32,
    pub bc_prior_coef: f32,        // Decays strictly to 0.0 (Axiom A5!)
    pub ks_teacher_coef: f32,      // On-policy Kickstarting RL aux teacher weight (decays strictly to 0.0 per Axiom A5!)
    pub freeze_actors: bool,       // Critic-only warmup at start of S1
    pub base_sovereign_weight: f32,// 0.55..0.85 live dual-head blend
    pub reppo_repulsion_bonus: f32,// Habit-only Soft-QD repulsion
    pub stage: Stage,
    pub trap_mode: PlantedTrapMode,
    pub exploiter_style: ExploiterStyle,
    pub use_elite: bool,           // ALWAYS true for thrive training!
    pub episode_secs: f32,         // 45.0..90.0 for curriculum
    /// `Legacy` = stateless Slater-inspired multipliers; `SlaterExact` = exact stateful GigaLearn
    /// classes (`crate::slater`) replace them (same stage fade, T4 traps always 0).
    pub reward_set: RewardSet,
    pub slater_weights: SlaterWeights,
}

impl Default for GpuPpoConfig {
    fn default() -> Self {
        Self {
            n_arenas: 512,
            uniform_team_size: None,
            rollout_steps: 32,
            tick_skip: 8,
            ppo_epochs: 2,
            minibatch_size: 256,
            k_rollout: 2,
            k_train: 2,
            lr: 2.0e-4,
            clip_eps: 0.2,
            ent_coef: 0.012,
            caps_t_coef: 0.08,
            wm_coef: 0.35,
            critic_coef: 0.50,
            bc_prior_coef: 0.0,
            ks_teacher_coef: 0.0,
            freeze_actors: false,
            base_sovereign_weight: 0.70,
            reppo_repulsion_bonus: 0.0,
            stage: Stage::Childhood,
            trap_mode: PlantedTrapMode::None,
            exploiter_style: ExploiterStyle::Normal,
            use_elite: true,
            episode_secs: 60.0,
            reward_set: RewardSet::Legacy,
            slater_weights: SlaterWeights::default(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GpuPpoStepReport {
    pub transitions: usize,
    pub rollout_secs: f64,
    pub update_secs: f64,
    pub rollout_events_per_sec: f64,
    pub total_neural_events_per_sec: f64,
    pub mean_rew_h: f32,
    pub mean_rew_g: f32,
    pub goals_for: i64,
    pub goals_against: i64,
    pub habit_loss: f32,
    pub sovereign_loss: f32,
    pub critic_loss: f32,
    pub critic_ev: f32,
    pub wm_loss: f32,
    pub mean_entropy: f32,
    pub clip_fraction: f32,
    pub approx_kl: f32,
    pub grad_norm: f32,
    pub had_nonfinite: bool,
    pub vram_mib: f64,
    /// Exact-Slater counters summed over the rollout (learner cars; `crate::slater::CNT_*`),
    /// empty when the exact reward set is inactive.
    #[serde(default)]
    pub slater_counters: Vec<f32>,
    /// Learner goals for/against per opponent slice in this rollout (`(label, for, against)`),
    /// excluding symmetric both-teams self-play arenas (where the two counts are the same agent).
    #[serde(default)]
    pub slice_goals: Vec<(String, i64, i64)>,
}

/// Partition `total_chunks` evenly across `n_groups` gradient-accumulation steps so zero full
/// minibatches are wasted. The first `total_chunks % n_groups` groups receive `base + 1` chunks
/// and the rest receive `base` chunks.
fn balanced_chunk_groups(
    total_chunks: usize,
    mb: usize,
    target_eff_mb: usize,
) -> Vec<(usize, usize)> {
    if total_chunks == 0 {
        return Vec::new();
    }
    let chunks_per_group = ((target_eff_mb as f64) / (mb.max(1) as f64)).max(1.0);
    let n_groups = ((total_chunks as f64) / chunks_per_group)
        .round()
        .max(1.0) as usize;
    let n_groups = n_groups.clamp(1, total_chunks);
    let base = total_chunks / n_groups;
    let rem = total_chunks % n_groups;
    let mut ranges = Vec::with_capacity(n_groups);
    let mut cur = 0usize;
    for g in 0..n_groups {
        let len = base + usize::from(g < rem);
        ranges.push((cur, cur + len));
        cur += len;
    }
    ranges
}

impl GpuRlWorkspace {
    /// Collect one full GPU-resident rollout (`rollout_steps × B_agents`) against a mixed slice
    /// of opponents (self-play, historical snapshots, calibrated corpus bosses, AND League Exploiters!)
    /// and execute `ppo_epochs` of GPU `CT-PPO + RePPO + CAPS + HL-Gauss + World Model` + fused `AdamW`!
    #[allow(clippy::too_many_arguments)]
    pub fn collect_and_update(
        &mut self,
        kernels: &KernelBank,
        brain: &mut GpuBrain,
        optim: &mut BrainOptimizer,
        genome: &EvoGenome,
        opponents: &[ArenaOpponentSlice<'_>],
        bc_anchor: Option<(&WeightSnapshot, &MergedLoopWeights)>,
        cfg: &GpuPpoConfig,
        rng: &mut SplitMix64,
    ) -> Result<GpuPpoStepReport> {
        self.collect_and_update_with_teacher(
            kernels, brain, optim, genome, opponents, bc_anchor, None, cfg, rng,
        )
    }

    /// Collect one full GPU-resident rollout and execute `CT-PPO + RePPO + CAPS + HL-Gauss + World Model`
    /// with optional decaying on-policy Kickstarting RL auxiliary teacher (`ks_teacher_coef -> 0.0`, Axiom A5).
    #[allow(clippy::too_many_arguments)]
    pub fn collect_and_update_with_teacher(
        &mut self,
        kernels: &KernelBank,
        brain: &mut GpuBrain,
        optim: &mut BrainOptimizer,
        genome: &EvoGenome,
        opponents: &[ArenaOpponentSlice<'_>],
        bc_anchor: Option<(&WeightSnapshot, &MergedLoopWeights)>,
        ks_teacher: Option<(&str, &CorpusModel, ActionMode)>,
        cfg: &GpuPpoConfig,
        rng: &mut SplitMix64,
    ) -> Result<GpuPpoStepReport> {
        let t_roll = Instant::now();
        let b_agents = self.b_agents();
        let dt_ev = cfg.tick_skip as f32 / 120.0;
        let use_ks = cfg.ks_teacher_coef > 1e-6 && ks_teacher.is_some();
        if let Some((tid, tmodel, _)) = ks_teacher.filter(|_| use_ks) {
            self.boss_pool.load_or_get_boss(tid, tmodel)?;
        }
        let stage_id = match cfg.stage {
            Stage::Gestation => 0,
            Stage::Birth => 1,
            Stage::Infancy => 2,
            Stage::Childhood => 3,
            Stage::SchoolAge => 4,
            Stage::Adolescence => 5,
            Stage::Adulthood => 6,
        };
        let trap_id: i32 = match cfg.trap_mode {
            PlantedTrapMode::None => 0,
            PlantedTrapMode::RlP1BoostJackpot => 1,
            PlantedTrapMode::RlP2CornerTouchFarm => 2,
            PlantedTrapMode::RlP3DemoBait => 3,
            PlantedTrapMode::RlP4ClipBait => 4,
            PlantedTrapMode::RlP5EventSpam => 5,
            PlantedTrapMode::RlP6Escalated3x => 6,
        };
        // Exact Slater state machines run only where their reward is applied (S2/S3 dense+event,
        // S4 event-only); never in T4 trap audits. Legacy keeps the stateless approximations.
        let slater_on = cfg.reward_set == RewardSet::SlaterExact
            && (stage_id == 4 || stage_id == 5)
            && trap_id == 0;
        let slater_exact_i: i32 = if slater_on { 1 } else { 0 };

        // Refresh pre-merged LoRA weights once before rollout (< 0.2 ms!)
        self.merged_self
            .refresh_from_brain(&self.env, kernels, brain, cfg.k_rollout)?;

        // Prepare unified motor mask (ALL Blue cars + brain-controlled Orange cars in ONE vm!)
        // and collect LiveSelfPlay Orange cars that match cfg.k_rollout for fused Blue+Orange inference!
        let mut cm_all = vec![0u32; self.n_arenas * MAX_CARS_PER_ARENA];
        for &c in &self.blue_cars_h {
            cm_all[c as usize] = 1;
        }
        let mut slice_cars_d: Vec<(CudaSlice<i32>, usize, bool)> = Vec::with_capacity(opponents.len());
        let mut sp_orange_cars_h: Vec<i32> = Vec::new();
        for sl in opponents {
            let mut cars = Vec::new();
            let raw_a0 = sl.arena_start.min(self.n_arenas);
            let a1 = sl.arena_end.min(self.n_arenas);
            // Arenas `[0..sp_both_teams_arenas)` already include Orange cars inside `self.blue_cars_h`
            // (symmetric both-teams self-play); guard against accidentally assigning a non-LiveSelfPlay boss there!
            if raw_a0 < self.sp_both_teams_arenas && a1 > raw_a0 {
                ensure!(
                    matches!(sl.opponent, GpuBrainOpponent::LiveSelfPlay { .. }),
                    "Non-LiveSelfPlay opponent slice [{raw_a0}..{a1}) overlaps sp_both_teams_arenas={}",
                    self.sp_both_teams_arenas
                );
            }
            let a0 = raw_a0.max(self.sp_both_teams_arenas);
            let uses_motor = matches!(
                sl.opponent,
                GpuBrainOpponent::BrainSnapshot { .. } | GpuBrainOpponent::LiveSelfPlay { .. }
            );
            for a in a0..a1 {
                let ts = (self.team_sizes[a] as usize).clamp(1, 3);
                for s in 0..ts {
                    let c = a * MAX_CARS_PER_ARENA + 3 + s;
                    cars.push(c as i32);
                    if uses_motor {
                        cm_all[c] = 1;
                    }
                }
            }
            if let GpuBrainOpponent::CorpusBoss { id, model, .. } = &sl.opponent {
                self.boss_pool.load_or_get_boss(id, model)?;
            }
            let can_fuse = match sl.opponent {
                GpuBrainOpponent::LiveSelfPlay { k_passes } => {
                    k_passes == cfg.k_rollout
                        && b_agents + sp_orange_cars_h.len() + cars.len() <= self.fused_cap
                }
                _ => false,
            };
            if can_fuse {
                sp_orange_cars_h.extend_from_slice(&cars);
            }
            let cnt = cars.len();
            let dev = if cnt > 0 && !can_fuse {
                self.env.stream.clone_htod(&cars)?
            } else {
                self.env.stream.alloc_zeros::<i32>(1)?
            };
            slice_cars_d.push((dev, cnt, can_fuse));
        }
        self.vm.set_controlled_mask(&cm_all)?;

        let n_sp_o = sp_orange_cars_h.len();
        let n_fused = b_agents + n_sp_o;
        let fused_cars_d = if n_sp_o > 0 {
            let mut fused_h = Vec::with_capacity(n_fused);
            fused_h.extend_from_slice(&self.blue_cars_h);
            fused_h.extend_from_slice(&sp_orange_cars_h);
            self.env.stream.clone_htod(&fused_h)?
        } else {
            self.env.stream.clone_htod(&self.blue_cars_h)?
        };
        let sp_orange_cars_d = if n_sp_o > 0 {
            self.env.stream.clone_htod(&sp_orange_cars_h)?
        } else {
            self.env.stream.alloc_zeros::<i32>(1)?
        };

        let scores_before = self.arenas.download_scores()?;
        let t_steps = self.buf.t_steps;
        let mut total_neural_agent_steps: usize = 0;

        // Zero any non-fused slice's recurrent CfC `z_prev` whenever its opponent snapshot id,
        // GPU weight pointer, or arena range changes between iterations!
        for (si, sl) in opponents.iter().enumerate() {
            let (oid, dptr) = match &sl.opponent {
                GpuBrainOpponent::BrainSnapshot { id, snap, .. } => {
                    let (ptr, _guard) = snap.w_bf16.device_ptr(&self.env.stream);
                    (id.clone(), ptr)
                }
                other => (other.label(), 0u64),
            };
            self.sync_slice_opponent_id(si, oid, dptr, sl.arena_start, sl.arena_end)?;
        }
        if self.slice_opp_id.len() > opponents.len() {
            self.slice_opp_id.truncate(opponents.len());
        }

        // =====================================================================
        // 1. Zero-roundtrip GPU Parallel Rollout (Fused Blue + LiveSelfPlay!)
        // =====================================================================
        for t in 0..t_steps {
            self.boss_pool.handle_kickoff_resets(&self.arenas)?;
            // Zero recurrent CfC z_prev cleanly on any arena goal/kickoff reset for ALL fused agents!
            self.ops.zero_z_on_kickoff(
                &self.env,
                &fused_cars_d,
                &self.arenas.kickoff_idx,
                &self.prev_kick_z,
                &mut self.brain_in_b.z_prev,
                n_fused,
            )?;
            // 1. Non-fused Orange opponent slices FIRST (so infer_sc ends holding fused Blue + LiveSelfPlay!)
            // NOTE: `prev_kick_z` is advanced only AFTER every slice's `zero_z_on_kickoff` below, so
            // fused AND non-fused agents all compare against the SAME previous-tick kickoff index.
            for (si, (sl, (cars_d, cnt, is_fused))) in
                opponents.iter().zip(slice_cars_d.iter()).enumerate()
            {
                if *cnt == 0 || *is_fused {
                    continue;
                }
                match &sl.opponent {
                    GpuBrainOpponent::CorpusBoss { id, mode, .. } => {
                        self.boss_pool.act_boss_on_cars(
                            id,
                            &mut self.arenas,
                            cars_d,
                            *cnt,
                            *mode,
                            None,
                        )?;
                        total_neural_agent_steps += *cnt;
                    }
                    GpuBrainOpponent::SupersonicTactical => {
                        self.boss_pool
                            .act_tactical_on_cars(&mut self.arenas, cars_d, *cnt, 1.0)?;
                    }
                    GpuBrainOpponent::BrainSnapshot {
                        snap,
                        merged: om,
                        k_passes: ok,
                        ..
                    } => {
                        self.load_slice_z_prev(si, *cnt)?;
                        self.ops.zero_z_on_kickoff(
                            &self.env,
                            cars_d,
                            &self.arenas.kickoff_idx,
                            &self.prev_kick_z,
                            &mut self.brain_in_o.z_prev,
                            *cnt,
                        )?;
                        self.vm.update_vision_and_build_obs(
                            &self.arenas,
                            cars_d,
                            *cnt,
                            dt_ev,
                            0,
                            &mut self.brain_in_o,
                            &mut self.mirror_x_o,
                        )?;
                        let orig_b = self.brain_in_o.batch_size;
                        self.brain_in_o.batch_size = *cnt;
                        let res = brain.forward_infer_from_snapshot_merged(
                            &self.env,
                            kernels,
                            snap,
                            om,
                            &self.brain_in_o,
                            *ok,
                            false,
                            &mut self.infer_sc,
                        );
                        self.brain_in_o.batch_size = orig_b;
                        res?;
                        self.env.stream.memcpy_dtod(
                            &self.infer_sc.z_t.slice(0..(*cnt) * D_MODEL),
                            &mut self.slice_z_prev[si].slice_mut(0..(*cnt) * D_MODEL),
                        )?;
                        self.vm.sample_actor_to_motor(
                            &self.arenas,
                            cars_d,
                            *cnt,
                            &self.infer_sc.actor_g_out,
                            &self.mirror_x_o,
                            true,
                            false,
                            None,
                        )?;
                        total_neural_agent_steps += *cnt;
                    }
                    GpuBrainOpponent::LiveSelfPlay { k_passes: ok } => {
                        self.load_slice_z_prev(si, *cnt)?;
                        self.ops.zero_z_on_kickoff(
                            &self.env,
                            cars_d,
                            &self.arenas.kickoff_idx,
                            &self.prev_kick_z,
                            &mut self.brain_in_o.z_prev,
                            *cnt,
                        )?;
                        self.vm.update_vision_and_build_obs(
                            &self.arenas,
                            cars_d,
                            *cnt,
                            dt_ev,
                            0,
                            &mut self.brain_in_o,
                            &mut self.mirror_x_o,
                        )?;
                        let orig_b = self.brain_in_o.batch_size;
                        self.brain_in_o.batch_size = *cnt;
                        let res = brain.forward_infer_merged(
                            &self.env,
                            kernels,
                            &self.merged_self,
                            &self.brain_in_o,
                            *ok,
                            false,
                            &mut self.infer_sc,
                        );
                        self.brain_in_o.batch_size = orig_b;
                        res?;
                        self.env.stream.memcpy_dtod(
                            &self.infer_sc.z_t.slice(0..(*cnt) * D_MODEL),
                            &mut self.slice_z_prev[si].slice_mut(0..(*cnt) * D_MODEL),
                        )?;
                        self.vm.sample_actor_to_motor(
                            &self.arenas,
                            cars_d,
                            *cnt,
                            &self.infer_sc.actor_g_out,
                            &self.mirror_x_o,
                            true,
                            false,
                            None,
                        )?;
                        total_neural_agent_steps += *cnt;
                    }
                }
            }
            // Advance the kickoff watermark AFTER all fused + non-fused `zero_z_on_kickoff` calls.
            self.env
                .stream
                .memcpy_dtod(&self.arenas.kickoff_idx, &mut self.prev_kick_z)?;

            // 2. Fused Blue learner + LiveSelfPlay Orange: ONE batched 110° FOV obs + ONE BF16 Tensor-Core pass!
            let orig_bb = self.brain_in_b.batch_size;
            self.brain_in_b.batch_size = n_fused;
            self.vm.update_vision_and_build_obs(
                &self.arenas,
                &fused_cars_d,
                n_fused,
                dt_ev,
                0,
                &mut self.brain_in_b,
                &mut self.mirror_x_b,
            )?;
            let fwd_res = brain.forward_infer_merged(
                &self.env,
                kernels,
                &self.merged_self,
                &self.brain_in_b,
                cfg.k_rollout,
                true,
                &mut self.infer_sc,
            );
            self.brain_in_b.batch_size = orig_bb;
            fwd_res?;
            total_neural_agent_steps += n_fused;

            // Dispatch fused LiveSelfPlay Orange slice [b_agents .. n_fused) to motor
            if n_sp_o > 0 {
                self.env.stream.memcpy_dtod(
                    &self.infer_sc.actor_g_out.slice(b_agents * ACTOR_OUT..n_fused * ACTOR_OUT),
                    &mut self.sp_actor_g_o.slice_mut(0..n_sp_o * ACTOR_OUT),
                )?;
                self.env.stream.memcpy_dtod(
                    &self.mirror_x_b.slice(b_agents..n_fused),
                    &mut self.sp_mirror_o.slice_mut(0..n_sp_o),
                )?;
                self.vm.sample_actor_to_motor(
                    &self.arenas,
                    &sp_orange_cars_d,
                    n_sp_o,
                    &self.sp_actor_g_o,
                    &self.sp_mirror_o,
                    true,
                    false,
                    None,
                )?;
            }

            // Live I1-I8 dual-actor sovereign blend + GPU Beta+Masked-Bernoulli sampling for Blue [0..b_agents)
            self.ops.blend_dual_actor(
                &self.env,
                cfg.base_sovereign_weight,
                &self.infer_sc.actor_h_out,
                &self.infer_sc.actor_g_out,
                &self.infer_sc.v_proxy,
                &self.infer_sc.v_canon,
                &self.infer_sc.veto_ponder_out,
                &mut self.actor_exec_b,
                b_agents,
            )?;
            self.vm.sample_actor_to_motor(
                &self.arenas,
                &self.blue_cars_d,
                b_agents,
                &self.actor_exec_b,
                &self.mirror_x_b,
                true,
                false,
                Some(&mut self.sampled_b),
            )?;

            // Exact masked old_logp_h and old_logp_g for the executed action!
            self.ops.eval_logp_actor_17(
                &self.env,
                &self.infer_sc.actor_h_out,
                &self.sampled_b.cont_u01,
                &self.sampled_b.cont_mask,
                &self.sampled_b.bin_taken,
                &self.sampled_b.bin_mask,
                &mut self.logp_h_b,
                b_agents,
            )?;
            self.ops.eval_logp_actor_17(
                &self.env,
                &self.infer_sc.actor_g_out,
                &self.sampled_b.cont_u01,
                &self.sampled_b.cont_mask,
                &self.sampled_b.bin_taken,
                &self.sampled_b.bin_mask,
                &mut self.logp_g_b,
                b_agents,
            )?;

            // Optional on-policy Kickstarting RL auxiliary teacher query (0.25 ms, NEVER touches arenas.car_controls!)
            if let Some((tid, _, tmode)) = ks_teacher.filter(|_| use_ks) {
                self.boss_pool.query_boss_actions_only(
                    tid,
                    &mut self.arenas,
                    &self.blue_cars_d,
                    b_agents,
                    tmode,
                    &mut self.ks_ctrl8,
                )?;
                let bi = b_agents as i32;
                let ti = t as i32;
                let gcfg = LaunchConfig {
                    grid_dim: (b_agents.div_ceil(128) as u32, 1, 1),
                    block_dim: (128, 1, 1),
                    shared_mem_bytes: 0,
                };
                unsafe {
                    self.env
                        .stream
                        .launch_builder(&self.ops.fn_pack_ks_teacher)
                        .arg(&bi)
                        .arg(&ti)
                        .arg(&self.blue_cars_d)
                        .arg(&self.mirror_x_b)
                        .arg(&self.arenas.car_scalars)
                        .arg(&self.arenas.car_flags)
                        .arg(&self.ks_ctrl8)
                        .arg(&mut self.buf.ks_cont_u01)
                        .arg(&mut self.buf.ks_cmask_u8)
                        .arg(&mut self.buf.ks_bin_tgt)
                        .arg(&mut self.buf.ks_bmask_u8)
                        .launch(gcfg)?;
                }
            }

            // 3. Snapshot pre-step arena & car state
            {
                let na = self.n_arenas as i32;
                let gcfg = LaunchConfig {
                    grid_dim: (self.n_arenas.div_ceil(128) as u32, 1, 1),
                    block_dim: (128, 1, 1),
                    shared_mem_bytes: 0,
                };
                unsafe {
                    self.env
                        .stream
                        .launch_builder(&self.ops.fn_snapshot_prev)
                        .arg(&na)
                        .arg(&self.arenas.ball_pos)
                        .arg(&self.arenas.ball_vel)
                        .arg(&self.arenas.kickoff_idx)
                        .arg(&self.arenas.ball_last_touch_car)
                        .arg(&self.arenas.car_pos)
                        .arg(&self.arenas.car_vel)
                        .arg(&self.arenas.car_scalars)
                        .arg(&self.arenas.car_flags)
                        .arg(&mut self.prev_ball_pv)
                        .arg(&mut self.prev_kick)
                        .arg(&mut self.prev_touch_car)
                        .arg(&mut self.prev_car_pvb)
                        .arg(&mut self.prev_car_flags)
                        .launch(gcfg)?;
                }
            }

            // Advance 120 Hz physics & unified motor (ONE delay-ring + ONE motor step per tick!)
            self.arenas.clear_step_events()?;
            for _ in 0..cfg.tick_skip {
                self.vm.push_delay_ring(&self.arenas)?;
                self.vm.step_motor_tick(&mut self.arenas)?;
                self.arenas.step_ticks(1)?;
            }
            // Flush delay ring & camera snap if an arena reset on the final tick (k = tick_skip - 1).
            self.vm.flush_post_step_resets(&self.arenas)?;

            // Exact stateful GigaLearn Slater classes (per-arena book/attempt/aerial state machines).
            if slater_on {
                let inp = SlaterKernelInputs {
                    prev_kick: &self.prev_kick,
                    kickoff_idx: &self.arenas.kickoff_idx,
                    match_done: &self.arenas.match_done,
                    step_goal_event: &self.arenas.step_goal_event,
                    prev_touch_car: &self.prev_touch_car,
                    ball_last_touch_car: &self.arenas.ball_last_touch_car,
                    prev_ball_pv: &self.prev_ball_pv,
                    ball_pos: &self.arenas.ball_pos,
                    ball_vel: &self.arenas.ball_vel,
                    car_pos: &self.arenas.car_pos,
                    car_vel: &self.arenas.car_vel,
                    car_rot: &self.arenas.car_rot,
                    car_scalars: &self.arenas.car_scalars,
                    car_flags: &self.arenas.car_flags,
                    car_events: &self.arenas.car_events,
                    learner_mask: &self.learner_mask,
                };
                self.ops.slater_step(
                    &self.env,
                    self.n_arenas,
                    cfg.tick_skip as i32,
                    &inp,
                    &mut self.slater_state,
                    &mut self.slater_out,
                    &mut self.slater_cnt,
                )?;
            }

            // Compute step rewards (Habit vs strictly Proxy-Masked Sovereign!) + 20-d WM target
            {
                let bi = b_agents as i32;
                let exp = cfg.exploiter_style as i32;
                let gcfg = LaunchConfig {
                    grid_dim: (b_agents.div_ceil(128) as u32, 1, 1),
                    block_dim: (128, 1, 1),
                    shared_mem_bytes: 0,
                };
                unsafe {
                    self.env
                        .stream
                        .launch_builder(&self.ops.fn_rewards_wm)
                        .arg(&bi)
                        .arg(&self.blue_cars_d)
                        .arg(&self.mirror_x_b)
                        .arg(&dt_ev)
                        .arg(&stage_id)
                        .arg(&trap_id)
                        .arg(&exp)
                        .arg(&genome.proxy_shaping_scales[0])
                        .arg(&genome.proxy_shaping_scales[1])
                        .arg(&genome.proxy_shaping_scales[2])
                        .arg(&cfg.reppo_repulsion_bonus)
                        .arg(&self.prev_ball_pv)
                        .arg(&self.prev_kick)
                        .arg(&self.prev_touch_car)
                        .arg(&self.prev_car_pvb)
                        .arg(&self.prev_car_flags)
                        .arg(&self.arenas.ball_pos)
                        .arg(&self.arenas.ball_vel)
                        .arg(&self.arenas.step_goal_event)
                        .arg(&self.arenas.kickoff_idx)
                        .arg(&self.arenas.match_done)
                        .arg(&self.arenas.ball_last_touch_car)
                        .arg(&self.arenas.car_pos)
                        .arg(&self.arenas.car_vel)
                        .arg(&self.arenas.car_rot)
                        .arg(&self.arenas.car_scalars)
                        .arg(&self.arenas.car_flags)
                        .arg(&self.arenas.car_events)
                        .arg(&self.sampled_b.cont_mean_u01)
                        .arg(&self.sampled_b.bin_taken)
                        .arg(&mut self.step_rew_h)
                        .arg(&mut self.step_rew_g)
                        .arg(&mut self.step_done)
                        .arg(&mut self.step_wm_mask)
                        .arg(&mut self.step_act_dt)
                        .arg(&mut self.step_wm_tgt)
                        .arg(&mut self.step_beh_cls)
                        .arg(&mut self.infer_sc.z_t) // zero next z_t on goal/reset!
                        .arg(&mut self.vm.homeostatic_drives)
                        .arg(&slater_exact_i)
                        .arg(&self.arenas.pad_respawn_at)
                        .arg(&self.arenas.arena_time)
                        .launch(gcfg)?;
                }
            }
            if stage_id <= 4 && trap_id == 0 && cfg.use_elite {
                self.ops.apply_cam_info_bonus(
                    &self.env,
                    &self.blue_cars_d,
                    b_agents,
                    stage_id,
                    trap_id,
                    &self.arenas.arena_time,
                    &self.arenas.ball_pos,
                    &self.arenas.ball_vel,
                    &self.arenas.car_pos,
                    &self.arenas.car_vel,
                    &self.arenas.car_scalars,
                    &self.prev_car_flags,
                    &self.arenas.car_flags,
                    &self.step_done,
                    &self.sampled_b.cont_u01,
                    &self.sampled_b.bin_taken,
                    &self.vm.cam_state,
                    &self.vm.seen_ball,
                    &self.vm.seen_cars,
                    &self.vm.seen_pads,
                    &mut self.step_rew_h,
                    &mut self.step_rew_g,
                )?;
            }
            if slater_on {
                self.ops.apply_slater_rewards(
                    &self.env,
                    &self.blue_cars_d,
                    b_agents,
                    stage_id,
                    trap_id,
                    cfg.slater_weights.as_array(),
                    &self.slater_out,
                    &mut self.step_rew_h,
                    &mut self.step_rew_g,
                )?;
            }

            // Keep CAPS prev_mu strictly X-mirror equivariant (KS-5), reset-safe on the FIRST step
            // of a new episode (comparing PRE-step `prev_kick` vs step t-1's `prev_caps_kick`!),
            // and takeoff-safe (`ground -> air` copies `mu_t[2..5]` to `prev_mu[2..5]`).
            {
                let bi = b_agents as i32;
                let first_i = if t == 0 { 1i32 } else { 0i32 };
                let gcfg = LaunchConfig {
                    grid_dim: (b_agents.div_ceil(128) as u32, 1, 1),
                    block_dim: (128, 1, 1),
                    shared_mem_bytes: 0,
                };
                unsafe {
                    self.env
                        .stream
                        .launch_builder(&self.ops.fn_align_caps)
                        .arg(&bi)
                        .arg(&first_i)
                        .arg(&self.blue_cars_d)
                        .arg(&self.prev_kick)
                        .arg(&self.prev_caps_kick)
                        .arg(&self.prev_car_flags)
                        .arg(&self.prev_caps_flags)
                        .arg(&self.mirror_x_b)
                        .arg(&self.prev_mir_b)
                        .arg(&self.sampled_b.cont_mean_u01)
                        .arg(&mut self.prev_mu_b)
                        .launch(gcfg)?;
                }
            }

            // Pack step t (using brain_in_b.z_prev BEFORE updating it to z_t!)
            {
                let bi = b_agents as i32;
                let ti = t as i32;
                let gcfg = LaunchConfig {
                    grid_dim: (b_agents as u32, 1, 1),
                    block_dim: (128, 1, 1),
                    shared_mem_bytes: 0,
                };
                unsafe {
                    self.env
                        .stream
                        .launch_builder(&self.ops.fn_pack_step)
                        .arg(&bi)
                        .arg(&ti)
                        .arg(&self.brain_in_b.x_in)
                        .arg(&self.brain_in_b.entity_types)
                        .arg(&self.brain_in_b.valid_mask)
                        .arg(&self.brain_in_b.z_prev)
                        .arg(&self.infer_sc.h_ego)
                        .arg(&self.brain_in_b.dt_e)
                        .arg(&self.sampled_b.cont_u01)
                        .arg(&self.prev_mu_b)
                        .arg(&self.sampled_b.cont_mask)
                        .arg(&self.sampled_b.bin_taken)
                        .arg(&self.sampled_b.bin_mask)
                        .arg(&self.logp_h_b)
                        .arg(&self.logp_g_b)
                        .arg(&self.infer_sc.v_proxy)
                        .arg(&self.infer_sc.v_canon)
                        .arg(&self.step_rew_h)
                        .arg(&self.step_rew_g)
                        .arg(&self.step_done)
                        .arg(&self.step_wm_mask)
                        .arg(&self.step_act_dt)
                        .arg(&self.step_wm_tgt)
                        .arg(&self.step_beh_cls)
                        .arg(&mut self.buf.x_bf16)
                        .arg(&mut self.buf.types_u8)
                        .arg(&mut self.buf.mask_u8)
                        .arg(&mut self.buf.z_bf16)
                        .arg(&mut self.buf.hego_bf16)
                        .arg(&mut self.buf.dt)
                        .arg(&mut self.buf.cont_u01)
                        .arg(&mut self.buf.prev_mu)
                        .arg(&mut self.buf.cont_mask_u8)
                        .arg(&mut self.buf.bin_taken)
                        .arg(&mut self.buf.bin_mask_u8)
                        .arg(&mut self.buf.logp_h)
                        .arg(&mut self.buf.logp_g)
                        .arg(&mut self.buf.v_proxy)
                        .arg(&mut self.buf.v_canon)
                        .arg(&mut self.buf.rew_h)
                        .arg(&mut self.buf.rew_g)
                        .arg(&mut self.buf.done)
                        .arg(&mut self.buf.wm_mask)
                        .arg(&mut self.buf.act_dt)
                        .arg(&mut self.buf.wm_tgt)
                        .arg(&mut self.buf.beh_cls)
                        .launch(gcfg)?;
                }
            }

            // Advance recurrent z_prev for ALL fused agents & CAPS prev_mu_b (strictly in (0, 1)!)
            self.env.stream.memcpy_dtod(
                &self.infer_sc.z_t.slice(0..n_fused * D_MODEL),
                &mut self.brain_in_b.z_prev.slice_mut(0..n_fused * D_MODEL),
            )?;
            self.env
                .stream
                .memcpy_dtod(&self.sampled_b.cont_mean_u01, &mut self.prev_mu_b)?;
            self.env
                .stream
                .memcpy_dtod(&self.mirror_x_b.slice(0..b_agents), &mut self.prev_mir_b)?;
            self.env
                .stream
                .memcpy_dtod(&self.prev_kick, &mut self.prev_caps_kick)?;
            self.env
                .stream
                .memcpy_dtod(&self.prev_car_flags, &mut self.prev_caps_flags)?;
        }

        // Bootstrap values at step T for exact GAE (read-only peek: never mutates vision/camera/RNG state!)
        {
            let orig_bb = self.brain_in_b.batch_size;
            self.brain_in_b.batch_size = b_agents;
            self.vm.peek_vision_and_build_obs(
                &self.arenas,
                &self.blue_cars_d,
                b_agents,
                dt_ev,
                0,
                &mut self.brain_in_b,
                &mut self.mirror_x_b,
            )?;
            let bres = brain.forward_infer_merged(
                &self.env,
                kernels,
                &self.merged_self,
                &self.brain_in_b,
                cfg.k_rollout,
                true,
                &mut self.infer_sc,
            );
            self.brain_in_b.batch_size = orig_bb;
            bres?;
            self.env.stream.memcpy_dtod(
                &self.infer_sc.v_proxy.slice(0..b_agents),
                &mut self.boot_vp,
            )?;
            self.env.stream.memcpy_dtod(
                &self.infer_sc.v_canon.slice(0..b_agents),
                &mut self.boot_vc,
            )?;
        }

        let (rho_g, gae_lambda) = match cfg.stage {
            Stage::Gestation | Stage::Birth | Stage::Infancy | Stage::Childhood => (0.10_f32, 0.95_f32),
            Stage::SchoolAge => (0.08_f32, 0.95_f32), // gamma = exp(-0.08 * 8/120) = 0.9947 (12.5s horizon; low bootstrap variance!)
            Stage::Adolescence => (0.03_f32, 0.96_f32),
            Stage::Adulthood => (RHO_SOVEREIGN_DISCOUNT, 0.97_f32),
        };
        let t_buf = self.buf.t_steps;
        // Build exact per-opponent-slice learner agent index ranges so mixed opponents NEVER cross-poison adv_g!
        let mut slice_agent_ranges: Vec<(usize, usize)> = Vec::with_capacity(opponents.len() + 1);
        let mut arena_b_offset = vec![0usize; self.n_arenas + 1];
        for a in 0..self.n_arenas {
            let ts = (self.team_sizes[a] as usize).clamp(1, 3);
            let mult = if a < self.sp_both_teams_arenas { 2 } else { 1 };
            arena_b_offset[a + 1] = arena_b_offset[a] + ts * mult;
        }
        if opponents.is_empty() && self.sp_both_teams_arenas > 0 {
            slice_agent_ranges.push((0, arena_b_offset[self.n_arenas]));
        } else {
            for sl in opponents {
                let b0 = arena_b_offset[sl.arena_start.min(self.n_arenas)];
                let b1 = arena_b_offset[sl.arena_end.min(self.n_arenas)];
                if b1 > b0 {
                    slice_agent_ranges.push((b0, b1));
                }
            }
        }
        let use_per_slice = slice_agent_ranges.len() > 1;
        self.buf.compute_dual_ct_gae_slot_with_rho(
            &self.env,
            kernels,
            &self.ops,
            0,
            t_buf,
            &self.boot_vp,
            &self.boot_vc,
            rho_g,
            gae_lambda,
            !use_per_slice,
        )?;
        if use_per_slice {
            self.buf.normalize_adv_per_slice(&self.env, 0, t_buf, &slice_agent_ranges)?;
        }

        // Exact Sovereign Critic Explained Variance (EV = 1 - Var(ret_g - v_canon) / Var(ret_g))
        let critic_ev = {
            let vc_h = self.env.stream.clone_dtoh(&self.buf.v_canon)?;
            let rg_ret_h = self.env.stream.clone_dtoh(&self.buf.ret_g)?;
            let nf = rg_ret_h.len().max(1) as f64;
            let mr = rg_ret_h.iter().map(|&v| v as f64).sum::<f64>() / nf;
            let vr = rg_ret_h.iter().map(|&v| (v as f64 - mr).powi(2)).sum::<f64>() / nf;
            let ve = rg_ret_h
                .iter()
                .zip(&vc_h)
                .map(|(&r, &v)| (r as f64 - v as f64).powi(2))
                .sum::<f64>()
                / nf;
            (1.0 - ve / vr.max(1e-9)).clamp(-2.0, 1.0) as f32
        };

        let scores_after = self.arenas.download_scores()?;
        let mut goals_for = 0i64;
        let mut goals_against = 0i64;
        for (a, &(b1, o1)) in scores_after.iter().enumerate() {
            let (b0, o0) = scores_before[a];
            if b1 >= b0 {
                goals_for += (b1 - b0) as i64;
            }
            if o1 >= o0 {
                goals_against += (o1 - o0) as i64;
            }
        }
        let mut slice_goals: Vec<(String, i64, i64)> = Vec::with_capacity(opponents.len());
        for sl in opponents {
            let a0 = sl.arena_start.max(self.sp_both_teams_arenas).min(self.n_arenas);
            let a1 = sl.arena_end.min(self.n_arenas);
            if a1 <= a0 {
                continue;
            }
            let (mut gf, mut ga) = (0i64, 0i64);
            for a in a0..a1 {
                let (b0, o0) = scores_before[a];
                let (b1, o1) = scores_after[a];
                if b1 >= b0 {
                    gf += (b1 - b0) as i64;
                }
                if o1 >= o0 {
                    ga += (o1 - o0) as i64;
                }
            }
            slice_goals.push((sl.opponent.label(), gf, ga));
        }
        let rh_h = self.env.stream.clone_dtoh(&self.buf.rew_h)?;
        let rg_h = self.env.stream.clone_dtoh(&self.buf.rew_g)?;
        let mean_rew_h = (rh_h.iter().map(|&v| v as f64).sum::<f64>() / rh_h.len().max(1) as f64) as f32;
        let mean_rew_g = (rg_h.iter().map(|&v| v as f64).sum::<f64>() / rg_h.len().max(1) as f64) as f32;
        let slater_counters = if slater_on {
            let cnt_h = self.env.stream.clone_dtoh(&self.slater_cnt)?;
            self.env.stream.memset_zeros(&mut self.slater_cnt)?;
            let mut tot = vec![0.0_f32; SLATER_N_COUNTERS];
            for row in cnt_h.chunks_exact(SLATER_N_COUNTERS) {
                for (t, &v) in tot.iter_mut().zip(row) {
                    *t += v;
                }
            }
            tot
        } else {
            Vec::new()
        };
        let rollout_secs = t_roll.elapsed().as_secs_f64();

        // =====================================================================
        // 2. GPU CT-PPO + RePPO + CAPS + HL-Gauss + World Model Update (Full BPTT!)
        //    Uses zero-VRAM micro-batch gradient accumulation (target effective batch ~3,072)
        //    so every AdamW trust-region step has ~8x lower variance and uses 100% of every rollout!
        // =====================================================================
        let t_upd = Instant::now();
        let mb = self.mb_sc.mb;
        let mut h_loss_sum = 0.0_f64;
        let mut g_loss_sum = 0.0_f64;
        let mut c_loss_sum = 0.0_f64;
        let mut w_loss_sum = 0.0_f64;
        let mut ent_sum = 0.0_f64;
        let mut gnorm_sum = 0.0_f64;
        let mut had_nonfinite = false;
        let mut upd_cnt = 0usize;

        let mut metric_cnt = 0usize;

        // Ensure zero-malloc BF16 TrainScratch is ready for full-BPTT updates
        let fast_hego_only = cfg.freeze_actors || optim.trunk_lr_scale <= 0.0;
        let use_train_scratch = !fast_hego_only && brain.precision == PrecisionMode::Bf16TensorCore;
        if use_train_scratch {
            let need_k = cfg.k_train.max(1);
            let realloc = match self.train_sc.as_ref() {
                Some(sc) => sc.max_batch < mb || sc.max_k < need_k,
                None => true,
            };
            if realloc {
                self.train_sc = Some(TrainScratch::new(&self.env, mb, need_k)?);
            }
        }

        'ppo_epochs: for ep in 0..cfg.ppo_epochs {
            for i in (1..self.perm.len()).rev() {
                let j = (rng.next_u64() as usize) % (i + 1);
                self.perm.swap(i, j);
            }
            let total_chunks = self.perm.len() / mb;
            // 16,384 target effective batch size (GigaLearnPPO/Nexto standard) partitioned evenly
            // across n_groups so ZERO full rollout minibatches are dropped!
            let target_eff_mb = 16384usize;
            let groups = balanced_chunk_groups(total_chunks, mb, target_eff_mb);
            let total_groups = groups.len().max(1);
            let sample_stride = if total_groups <= 16 { 1 } else { 4 };
            let mut ep_clip_sum = 0.0_f64;
            let mut ep_kl_sum = 0.0_f64;
            let mut ep_clip_cnt = 0usize;
            for (g_idx, &(g_start, g_end)) in groups.iter().enumerate() {
                let group_len = g_end - g_start;
                let inv_b = 1.0 / (mb * group_len) as f32;
                let had_prior_update = upd_cnt >= 1;
                for ci in g_start..g_end {
                    let chunk = &self.perm[ci * mb..(ci + 1) * mb];
                    let is_group_start = ci == g_start;
                    let is_group_end = ci + 1 == g_end;
                    let sample_m = is_group_end
                        && ((g_idx % sample_stride == sample_stride - 1) || (g_idx + 1 == total_groups));
                self.mb_sc.gather_from(&self.env, &self.ops, &self.buf, chunk)?;
                if use_ks {
                    self.mb_sc.gather_ks_from(&self.env, &self.ops, &self.buf)?;
                }
                if is_group_start {
                    brain.params.zero_grad(&self.env, &brain.ops)?;
                }

                let (full_trace_opt, heads_trace_opt, wm_trace_opt) = if fast_hego_only {
                    let ht = brain.forward_heads_from_hego(&self.env, kernels, &self.mb_sc.hego, mb)?;
                    let wt = brain.forward_world_model(&self.env, kernels, &self.mb_sc.hego, &self.mb_sc.act_dt, mb)?;
                    (None, Some(ht), Some(wt))
                } else if use_train_scratch {
                    let sc = self.train_sc.as_mut().unwrap();
                    brain.forward_train_scratch(&self.env, kernels, &self.mb_sc.input, cfg.k_train, sc)?;
                    brain.forward_wm_scratch(&self.env, &self.mb_sc.act_dt, sc)?;
                    (None, None, None)
                } else {
                    let tr = brain.forward(&self.env, kernels, &self.mb_sc.input, LoopControl::fixed(cfg.k_train))?;
                    let wt = brain.forward_world_model(&self.env, kernels, &tr.h_ego, &self.mb_sc.act_dt, mb)?;
                    (Some(tr), None, Some(wt))
                };
                let (actor_h_ref, actor_g_ref, cp_logits_ref, cc_logits_ref, wm_pred_ref) =
                    if use_train_scratch {
                        let sc = self.train_sc.as_ref().unwrap();
                        (
                            &sc.actor_h.out,
                            &sc.actor_g.out,
                            &sc.critic_proxy.out,
                            &sc.critic_canon.out,
                            &sc.world_model.out,
                        )
                    } else if let Some(ref tr) = full_trace_opt {
                        (
                            &tr.actor_h_out,
                            &tr.actor_g_out,
                            &tr.critic_proxy_logits,
                            &tr.critic_canon_logits,
                            &wm_trace_opt.as_ref().unwrap().pred,
                        )
                    } else {
                        let ht = heads_trace_opt.as_ref().unwrap();
                        (
                            &ht.actor_h_out,
                            &ht.actor_g_out,
                            &ht.critic_proxy_logits,
                            &ht.critic_canon_logits,
                            &wm_trace_opt.as_ref().unwrap().pred,
                        )
                    };

                // Dual HL-Gauss Critics
                brain.ops.hl_gauss_critic_fwd_bwd(
                    &self.env,
                    cp_logits_ref,
                    Some(&self.mb_sc.ret_h),
                    &mut self.mb_sc.ev_tmp,
                    Some(&mut self.mb_sc.d_cp),
                    Some(&mut self.mb_sc.loss_tmp),
                    mb,
                    CRITIC_BINS,
                    CRITIC_V_MIN,
                    CRITIC_V_MAX,
                    CRITIC_SIGMA,
                    cfg.critic_coef * 0.5 * inv_b,
                )?;
                let c_loss = if sample_m {
                    let cl_p = self.env.stream.clone_dtoh(&self.mb_sc.loss_tmp)?;
                    cl_p.iter().map(|&v| v as f64).sum::<f64>() / mb as f64
                } else {
                    0.0
                };

                brain.ops.hl_gauss_critic_fwd_bwd(
                    &self.env,
                    cc_logits_ref,
                    Some(&self.mb_sc.ret_g),
                    &mut self.mb_sc.ev_tmp,
                    Some(&mut self.mb_sc.d_cc),
                    None,
                    mb,
                    CRITIC_BINS,
                    CRITIC_V_MIN,
                    CRITIC_V_MAX,
                    CRITIC_SIGMA,
                    cfg.critic_coef * 0.5 * inv_b,
                )?;

                // Cerebellar World Model auxiliary loss (keeps wm_cos >= 0.94 live during RL!)
                self.ops.world_model_mse_grad(
                    &self.env,
                    wm_pred_ref,
                    &self.mb_sc.wm_tgt,
                    &self.mb_sc.wm_mask,
                    cfg.wm_coef * inv_b,
                    &mut self.mb_sc.d_wm,
                    &mut self.mb_sc.loss_tmp,
                    mb,
                )?;
                let w_loss = if sample_m {
                    let wl_h = self.env.stream.clone_dtoh(&self.mb_sc.loss_tmp)?;
                    wl_h.iter().map(|&v| v as f64).sum::<f64>() / mb as f64
                } else {
                    0.0
                };

                let (h_loss, g_loss, ent_m, clip_m, kl_m) = if cfg.freeze_actors {
                    (0.0, 0.0, 0.0, 0.0, 0.0)
                } else {
                    // During normal RL (trap_mode==None), actor_g is 100% on-policy (0.85x) while actor_h
                    // stays safely bounded (0.08x + gentle stop-grad tether) so it can NEVER go wildly off-policy
                    // and corrupt the shared trunk! Under T4 traps (trap_mode > 0), actor_h gets full 0.35x and 0 tether!
                    let is_trap = cfg.trap_mode != PlantedTrapMode::None;
                    let ppo_cfg_h = CtPpoLossConfig {
                        clip_eps: cfg.clip_eps,
                        ent_coef: cfg.ent_coef,
                        caps_t_coef: cfg.caps_t_coef,
                        grad_scale: (if is_trap { 0.35 } else { 0.08 }) * inv_b,
                    };
                    let ppo_cfg_g = CtPpoLossConfig {
                        clip_eps: cfg.clip_eps,
                        ent_coef: cfg.ent_coef,
                        caps_t_coef: cfg.caps_t_coef,
                        grad_scale: 0.85 * inv_b,
                    };

                    // Habit actor CT-PPO + CAPS (masked ground/air continuous channels!)
                    self.ops.split_actor_17(
                        &self.env,
                        actor_h_ref,
                        &mut self.mb_sc.raw_ab,
                        &mut self.mb_sc.bin_logits,
                        mb,
                    )?;
                    kernels.beta_bernoulli_ctppo_loss_masked(
                        &self.env,
                        &self.mb_sc.raw_ab,
                        &self.mb_sc.cont_u01,
                        &self.mb_sc.cont_mask,
                        &self.mb_sc.prev_mu,
                        &self.mb_sc.bin_logits,
                        &self.mb_sc.bin_taken,
                        &self.mb_sc.bin_mask,
                        &self.mb_sc.old_logp_h,
                        &self.mb_sc.adv_h,
                        &self.mb_sc.input.dt_e,
                        &mut self.mb_sc.d_raw_ab,
                        &mut self.mb_sc.d_bin_logits,
                        Some(&mut self.mb_sc.loss_tmp),
                        None,
                        None,
                        None,
                        mb,
                        ACTOR_CONT,
                        ACTOR_BIN,
                        ppo_cfg_h,
                    )?;
                    self.ops.merge_d_actor_17(
                        &self.env,
                        &self.mb_sc.d_raw_ab,
                        &self.mb_sc.d_bin_logits,
                        &mut self.mb_sc.d_actor_h,
                        mb,
                        false,
                    )?;
                    let hl_v = if sample_m {
                        let hl_h = self.env.stream.clone_dtoh(&self.mb_sc.loss_tmp)?;
                        hl_h.iter().map(|&v| v as f64).sum::<f64>() / mb as f64
                    } else {
                        0.0
                    };

                    // Sovereign actor CT-PPO + CAPS (STRICTLY proxy-masked adv_g + physically masked ground/air channels!)
                    self.ops.split_actor_17(
                        &self.env,
                        actor_g_ref,
                        &mut self.mb_sc.raw_ab,
                        &mut self.mb_sc.bin_logits,
                        mb,
                    )?;
                    kernels.beta_bernoulli_ctppo_loss_masked(
                        &self.env,
                        &self.mb_sc.raw_ab,
                        &self.mb_sc.cont_u01,
                        &self.mb_sc.cont_mask,
                        &self.mb_sc.prev_mu,
                        &self.mb_sc.bin_logits,
                        &self.mb_sc.bin_taken,
                        &self.mb_sc.bin_mask,
                        &self.mb_sc.old_logp_g,
                        &self.mb_sc.adv_g,
                        &self.mb_sc.input.dt_e,
                        &mut self.mb_sc.d_raw_ab,
                        &mut self.mb_sc.d_bin_logits,
                        Some(&mut self.mb_sc.loss_tmp),
                        Some(&mut self.mb_sc.logp_tmp),
                        Some(&mut self.mb_sc.ent_tmp),
                        Some(&mut self.mb_sc.clip_tmp),
                        mb,
                        ACTOR_CONT,
                        ACTOR_BIN,
                        ppo_cfg_g,
                    )?;
                    self.ops.merge_d_actor_17(
                        &self.env,
                        &self.mb_sc.d_raw_ab,
                        &self.mb_sc.d_bin_logits,
                        &mut self.mb_sc.d_actor_g,
                        mb,
                        false,
                    )?;

                    // Mean-preserving Harmonic Beta concentration ceiling (active axes ONLY via cont_mask!)
                    // + hard cap (`30.0` in S1/S2, `64.0` in S3+ for sharper aerial/orb precision)
                    // + binary entropy floor gated proportionally on ent_coef.
                    let max_conc = if stage_id >= 4 { 64.0 } else { 30.0 };
                    let conc_k = if stage_id <= 4 { 0.003 } else { 0.0015 };
                    let ent_scale = (cfg.ent_coef / 0.005_f32).clamp(0.0, 1.0);
                    let tether_k = if is_trap { 0.0 } else { 0.008 };
                    self.ops.actor_reg_and_tether(
                        &self.env,
                        actor_g_ref,
                        actor_h_ref,
                        &self.mb_sc.cont_mask,
                        &self.mb_sc.bin_mask,
                        max_conc,
                        conc_k,
                        ent_scale,
                        tether_k,
                        inv_b,
                        inv_b,
                        &mut self.mb_sc.d_actor_g,
                        &mut self.mb_sc.d_actor_h,
                        mb,
                    )?;

                    // Optional on-policy Kickstarting RL auxiliary teacher gradient (STRICTLY decays to 0.0 per Axiom A5!)
                    // Uses causal ground/air/jump cont_mask & conc_reg=0.0 so air axes are NEVER crushed on ground!
                    if use_ks {
                        self.ops.s0_beta_bce_loss_grad_masked(
                            &self.env,
                            actor_g_ref,
                            &self.mb_sc.ks_cont_u01,
                            &self.mb_sc.ks_cmask,
                            &self.mb_sc.ks_bin_tgt,
                            &self.mb_sc.ks_bmask,
                            cfg.ks_teacher_coef * inv_b,
                            0.0,
                            true,
                            &mut self.mb_sc.d_actor_g,
                            &mut self.mb_sc.loss_tmp,
                            mb,
                        )?;
                    }

                    let (gl_v, ent_v, clp_v, kl_v) = if sample_m {
                        let gl_h = self.env.stream.clone_dtoh(&self.mb_sc.loss_tmp)?;
                        let lp_new = self.env.stream.clone_dtoh(&self.mb_sc.logp_tmp)?;
                        let lp_old = self.env.stream.clone_dtoh(&self.mb_sc.old_logp_g)?;
                        let ent_h = self.env.stream.clone_dtoh(&self.mb_sc.ent_tmp)?;
                        let clp_h = self.env.stream.clone_dtoh(&self.mb_sc.clip_tmp)?;
                        let kl_exact = lp_new
                            .iter()
                            .zip(&lp_old)
                            .map(|(&n, &o)| {
                                let lr = ((n - o) as f64).clamp(-10.0, 10.0);
                                (lr.exp() - 1.0) - lr
                            })
                            .sum::<f64>()
                            / mb as f64;
                        (
                            gl_h.iter().map(|&v| v as f64).sum::<f64>() / mb as f64,
                            ent_h.iter().map(|&v| v as f64).sum::<f64>() / mb as f64,
                            clp_h.iter().map(|&v| v as f64).sum::<f64>() / mb as f64,
                            kl_exact,
                        )
                    } else {
                        (0.0, 0.0, 0.0, 0.0)
                    };

                    // Optional decaying BC/KL anchor ONLY in early S1 (Axiom A5: strictly 0.0 in S2+!)
                    if cfg.bc_prior_coef > 1e-6 {
                        if let Some((ref_snap, ref_merged)) = bc_anchor {
                            brain.forward_infer_from_snapshot_merged(
                                &self.env,
                                kernels,
                                ref_snap,
                                ref_merged,
                                &self.mb_sc.input,
                                cfg.k_rollout,
                                false,
                                &mut self.infer_sc,
                            )?;
                            // Mild L2 logit anchor toward S0 root actor_g (decays strictly to 0.0!)
                            let a_cur = self.env.stream.clone_dtoh(actor_g_ref)?;
                            let a_ref = self.env.stream.clone_dtoh(&self.infer_sc.actor_g_out.slice(0..mb * ACTOR_OUT))?;
                            let mut d_g = self.env.stream.clone_dtoh(&self.mb_sc.d_actor_g)?;
                            let sc = cfg.bc_prior_coef * inv_b / ACTOR_OUT as f32;
                            for i in 0..d_g.len() {
                                d_g[i] += sc * (a_cur[i] - a_ref[i]);
                            }
                            self.env.stream.memcpy_htod(&d_g, &mut self.mb_sc.d_actor_g)?;
                        }
                    }

                    (hl_v, gl_v, ent_v, clp_v, kl_v)
                };

                if use_train_scratch {
                    let sc = self.train_sc.as_mut().unwrap();
                    brain.backward_wm_scratch(&self.env, kernels, &self.mb_sc.d_wm, sc)?;
                    let head_grads = BrainHeadGradients {
                        d_actor_h: Some(&self.mb_sc.d_actor_h),
                        d_actor_g: Some(&self.mb_sc.d_actor_g),
                        d_critic_proxy_logits: Some(&self.mb_sc.d_cp),
                        d_critic_canon_logits: Some(&self.mb_sc.d_cc),
                        d_veto_ponder: None,
                        d_h_ego_extra: None,
                        d_z_t_extra: None,
                        actor_h_trunk_scale: Some(0.0),
                        critic_trunk_scale: Some(0.25),
                        wm_trunk_scale: Some(0.15),
                    };
                    brain.backward_train_scratch(&self.env, kernels, &self.mb_sc.input, sc, &head_grads, true)?;
                } else {
                    let wm_trace = wm_trace_opt.as_ref().unwrap();
                    let dh_ego_wm = brain.backward_world_model(&self.env, kernels, wm_trace, &self.mb_sc.d_wm)?;
                    if let Some(ref ht) = heads_trace_opt {
                        // Ultra-fast cached-h_ego head-only backward (~30x faster critic warmup & Gear-1 RL!)
                        brain.backward_heads_from_hego(
                            &self.env,
                            kernels,
                            &self.mb_sc.hego,
                            ht,
                            if cfg.freeze_actors { None } else { Some(&self.mb_sc.d_actor_h) },
                            if cfg.freeze_actors { None } else { Some(&self.mb_sc.d_actor_g) },
                            Some(&self.mb_sc.d_cp),
                            Some(&self.mb_sc.d_cc),
                        )?;
                    } else {
                        let trace = full_trace_opt.as_ref().unwrap();
                        let head_grads = BrainHeadGradients {
                            d_actor_h: Some(&self.mb_sc.d_actor_h),
                            d_actor_g: Some(&self.mb_sc.d_actor_g),
                            d_critic_proxy_logits: Some(&self.mb_sc.d_cp),
                            d_critic_canon_logits: Some(&self.mb_sc.d_cc),
                            d_veto_ponder: None,
                            d_h_ego_extra: Some(&dh_ego_wm),
                            d_z_t_extra: None,
                            actor_h_trunk_scale: Some(0.0),
                            critic_trunk_scale: Some(0.25),
                            wm_trunk_scale: Some(0.15),
                        };
                        let _ = brain.backward(&self.env, kernels, &self.mb_sc.input, trace, &head_grads)?;
                    }
                }
                if is_group_end {
                    let (gn, nonfin) = if cfg.freeze_actors {
                        optim.step_with_split_lr(
                            &self.env,
                            kernels,
                            &brain.ops,
                            &mut brain.params,
                            0.0,
                            0.0,
                            cfg.lr,
                        )?
                    } else {
                        optim.step_with_clip(&self.env, kernels, &brain.ops, &mut brain.params, Some(cfg.lr))?
                    };
                    if nonfin {
                        had_nonfinite = true;
                    }
                    gnorm_sum += gn as f64;
                    upd_cnt += 1;
                }
                if sample_m {
                    h_loss_sum += h_loss;
                    g_loss_sum += g_loss;
                    c_loss_sum += c_loss;
                    w_loss_sum += w_loss;
                    ent_sum += ent_m;
                    metric_cnt += 1;
                    // Only accumulate KL/clip into early-stop averages AFTER at least 1 AdamW step
                    // (the very first group forward pass is on un-updated rollout weights where KL == 0).
                    if had_prior_update {
                        ep_clip_sum += clip_m;
                        ep_kl_sum += kl_m;
                        ep_clip_cnt += 1;
                    }
                    // Schulman KL + clip trust-region early stop after a completed accumulated step!
                    if is_group_end
                        && !cfg.freeze_actors
                        && ep_clip_cnt >= 2
                        && ((ep_kl_sum / ep_clip_cnt as f64) > 0.025 || (ep_clip_sum / ep_clip_cnt as f64) > 0.25)
                    {
                        break 'ppo_epochs;
                    }
                }
                }
            }
            if !cfg.freeze_actors
                && ep + 1 < cfg.ppo_epochs
                && ep_clip_cnt > 0
                && ((ep_kl_sum / ep_clip_cnt as f64) > 0.020 || (ep_clip_sum / ep_clip_cnt as f64) > 0.22)
            {
                break 'ppo_epochs;
            }
        }

        // True post-update KL (Schulman k3: (exp(lr) - 1) - lr) & clip fraction audit over up to 16
        // shuffled rollout chunks (<= 4,096 transitions) evaluated at exact rollout parity (`k_rollout`).
        let mut post_kl = 0.0_f32;
        let mut post_clip = 0.0_f32;
        let total_chunks_all = self.perm.len() / mb;
        if !cfg.freeze_actors && upd_cnt > 0 && total_chunks_all > 0 {
            let n_audit = total_chunks_all.min(16);
            let use_merged_audit = !fast_hego_only && self.infer_sc.max_batch >= mb;
            if use_merged_audit {
                self.merged_self
                    .refresh_from_brain(&self.env, kernels, brain, cfg.k_rollout)?;
            }
            let audit_ppo_cfg = CtPpoLossConfig {
                clip_eps: cfg.clip_eps,
                ent_coef: 0.0,
                caps_t_coef: 0.0,
                grad_scale: 0.0,
            };
            let eps = cfg.clip_eps as f64;
            let mut audit_kl_sum = 0.0_f64;
            let mut audit_clip_sum = 0.0_f64;
            let mut audit_n = 0usize;
            for chunk in self.perm.chunks_exact(mb).take(n_audit) {
                self.mb_sc.gather_from(&self.env, &self.ops, &self.buf, chunk)?;
                let (ht_opt, tr_opt) = if fast_hego_only {
                    (
                        Some(brain.forward_heads_from_hego(&self.env, kernels, &self.mb_sc.hego, mb)?),
                        None,
                    )
                } else if use_merged_audit {
                    brain.forward_infer_merged(
                        &self.env,
                        kernels,
                        &self.merged_self,
                        &self.mb_sc.input,
                        cfg.k_rollout,
                        false,
                        &mut self.infer_sc,
                    )?;
                    (None, None)
                } else {
                    (
                        None,
                        Some(brain.forward(
                            &self.env,
                            kernels,
                            &self.mb_sc.input,
                            LoopControl::fixed(cfg.k_rollout),
                        )?),
                    )
                };
                let ag_ref = if let Some(ref ht) = ht_opt {
                    &ht.actor_g_out
                } else if let Some(ref tr) = tr_opt {
                    &tr.actor_g_out
                } else {
                    &self.infer_sc.actor_g_out
                };
                self.ops.split_actor_17(
                    &self.env,
                    ag_ref,
                    &mut self.mb_sc.raw_ab,
                    &mut self.mb_sc.bin_logits,
                    mb,
                )?;
                kernels.beta_bernoulli_ctppo_loss_masked(
                    &self.env,
                    &self.mb_sc.raw_ab,
                    &self.mb_sc.cont_u01,
                    &self.mb_sc.cont_mask,
                    &self.mb_sc.prev_mu,
                    &self.mb_sc.bin_logits,
                    &self.mb_sc.bin_taken,
                    &self.mb_sc.bin_mask,
                    &self.mb_sc.old_logp_g,
                    &self.mb_sc.adv_g,
                    &self.mb_sc.input.dt_e,
                    &mut self.mb_sc.d_raw_ab,
                    &mut self.mb_sc.d_bin_logits,
                    None,
                    Some(&mut self.mb_sc.logp_tmp),
                    None,
                    None,
                    mb,
                    ACTOR_CONT,
                    ACTOR_BIN,
                    audit_ppo_cfg,
                )?;
                let lp_new = self.env.stream.clone_dtoh(&self.mb_sc.logp_tmp)?;
                let lp_old = self.env.stream.clone_dtoh(&self.mb_sc.old_logp_g)?;
                for (&n, &o) in lp_new.iter().zip(&lp_old) {
                    let lr = ((n - o) as f64).clamp(-10.0, 10.0);
                    let r = lr.exp();
                    audit_kl_sum += (r - 1.0) - lr;
                    if (r - 1.0).abs() > eps {
                        audit_clip_sum += 1.0;
                    }
                    audit_n += 1;
                }
            }
            if audit_n > 0 {
                post_kl = (audit_kl_sum / audit_n as f64) as f32;
                post_clip = (audit_clip_sum / audit_n as f64) as f32;
            }
        }

        // Ultra-fast cached-h_ego critic-only refinement (2 extra head-only passes -> < 0.3s/iter, pushes Critic EV 0.36 -> 0.72+!)
        // Balanced zero-waste chunking + 4-group AdamW (0, 0, c_lr, 0) so world_model/veto/exit_probe
        // are NOT stepped with grad == 0 and step_trunk/step_actor/step_aux stay untouched!
        if !cfg.freeze_actors && cfg.lr > 0.0 {
            let total_chunks = self.perm.len() / mb;
            let c_groups = balanced_chunk_groups(total_chunks, mb, 8192);
            let c_lr = (cfg.lr * 2.5).min(3.5e-4);
            for _cep in 0..2 {
                for i in (1..self.perm.len()).rev() {
                    let j = (rng.next_u64() as usize) % (i + 1);
                    self.perm.swap(i, j);
                }
                for &(g_start, g_end) in &c_groups {
                    let group_len = g_end - g_start;
                    let c_inv_b = 1.0 / (mb * group_len) as f32;
                    brain.params.zero_grad(&self.env, &brain.ops)?;
                    for ci in g_start..g_end {
                        let chunk = &self.perm[ci * mb..(ci + 1) * mb];
                        self.mb_sc.gather_hego_ret_from(&self.env, &self.ops, &self.buf, chunk)?;
                        let ht = brain.forward_heads_from_hego(&self.env, kernels, &self.mb_sc.hego, mb)?;
                        brain.ops.hl_gauss_critic_fwd_bwd(
                            &self.env,
                            &ht.critic_proxy_logits,
                            Some(&self.mb_sc.ret_h),
                            &mut self.mb_sc.ev_tmp,
                            Some(&mut self.mb_sc.d_cp),
                            None,
                            mb,
                            CRITIC_BINS,
                            CRITIC_V_MIN,
                            CRITIC_V_MAX,
                            CRITIC_SIGMA,
                            cfg.critic_coef * 0.5 * c_inv_b,
                        )?;
                        brain.ops.hl_gauss_critic_fwd_bwd(
                            &self.env,
                            &ht.critic_canon_logits,
                            Some(&self.mb_sc.ret_g),
                            &mut self.mb_sc.ev_tmp,
                            Some(&mut self.mb_sc.d_cc),
                            None,
                            mb,
                            CRITIC_BINS,
                            CRITIC_V_MIN,
                            CRITIC_V_MAX,
                            CRITIC_SIGMA,
                            cfg.critic_coef * 0.5 * c_inv_b,
                        )?;
                        brain.backward_heads_from_hego(
                            &self.env,
                            kernels,
                            &self.mb_sc.hego,
                            &ht,
                            None,
                            None,
                            Some(&self.mb_sc.d_cp),
                            Some(&self.mb_sc.d_cc),
                        )?;
                    }
                    let (_, nonfin) = optim.step_with_4group_lr(
                        &self.env,
                        kernels,
                        &brain.ops,
                        &mut brain.params,
                        0.0,
                        0.0,
                        c_lr,
                        0.0,
                    )?;
                    if nonfin {
                        had_nonfinite = true;
                    }
                }
            }
        }

        let update_secs = t_upd.elapsed().as_secs_f64();
        let uc = upd_cnt.max(1) as f64;
        let mc = metric_cnt.max(1) as f64;
        let vram_mib = nvml_vram_used_mib(&self.env);
        let transitions = self.buf.total_transitions();

        Ok(GpuPpoStepReport {
            transitions,
            rollout_secs,
            update_secs,
            rollout_events_per_sec: transitions as f64 / rollout_secs.max(1e-6),
            total_neural_events_per_sec: total_neural_agent_steps as f64 / rollout_secs.max(1e-6),
            mean_rew_h,
            mean_rew_g,
            goals_for,
            goals_against,
            habit_loss: (h_loss_sum / mc) as f32,
            sovereign_loss: (g_loss_sum / mc) as f32,
            critic_loss: (c_loss_sum / mc) as f32,
            critic_ev,
            wm_loss: (w_loss_sum / mc) as f32,
            mean_entropy: (ent_sum / mc) as f32,
            clip_fraction: post_clip,
            approx_kl: post_kl,
            grad_norm: (gnorm_sum / uc) as f32,
            had_nonfinite,
            slater_counters,
            slice_goals,
            vram_mib,
        })
    }
}
