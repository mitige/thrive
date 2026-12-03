//! Unified 3-Tier GPU Evolutionary Trainer (`Spec 04`):
//! - **Tier 1:** Continuous-Time Event-Driven PPO (`CT-PPO`, ADP `e^{-rho * dt}` GAE, masked
//!   Beta+Bernoulli+ActiveVision, CAPS temporal smoothness, decaying `lambda_BC`) + `RePPO`
//!   repulsive Soft-QD on live GPU `GpuBrain` weights.
//! - **Tier 2:** `EGGROLL` / `LOO-ROLL` low-rank GPU ES bursts (`r = 4`, antithetic `M`) directly
//!   optimizing sparse canonical match wins + Turing human-likeness fidelity.
//! - **Tier 3:** Fast/Slow `MO-MF-PBT` (`P = 16` minds, 3D Pareto hypervolume `Elo x Human x CCS`,
//!   Shrink-Perturb + task-agnostic restarts) + live 5-phase `thrive-dusk` + `PfspLeague`.

use anyhow::Result;
use serde::{Deserialize, Serialize};
use thrive_brain::{
    ACTOR_BIN, ACTOR_CONT, ACTOR_OUT, BrainHeadGradients, BrainInputBatch, BrainOptimizer,
    CRITIC_BINS, CRITIC_SIGMA, CRITIC_V_MAX, CRITIC_V_MIN, D_MODEL, EggrollConfig,
    EggrollStepReport, GpuBrain, InferScratch, LoopControl, WORLD_AUX_DIM, WORLD_PRED_DIM,
    decode_actor_output, eggroll_perturbed_actor_eval, loo_roll_update_matrices,
    sample_distributed_k,
};
use thrive_choice::{
    ActionMode as ChoiceActionMode, BehaviorClass, CcsEstimator, ChoiceConfig, ChoiceEngine,
    DriveFeedback, DrivesState, IdentityPrior, MirrorAntecedentInput, NeuralSelfMirror,
    PolicyHeadSummary, Stage,
};
use thrive_corpus::{BotDifficulty, SimBot};
use thrive_cuda::CudaEnv;
use thrive_dusk::{DuskConfig, DuskReplaySample, DuskReport, DuskSession};
use thrive_kernels::{CtPpoLossConfig, KernelBank};
use thrive_math::{BioPriors, SplitMix64};
use thrive_memory::{
    EpisodeTag, EpisodicStore, IntentionStore, NewEpisode, PlayOrganStore, WorkingMemory,
    normalize_256,
};
use thrive_motor::{ActionMask, MotorController, MotorProfile, TimingMode};
use thrive_obs::{CanonicalObservation, ObsContext, build_canonical_observation};
use thrive_sim::{CarControls, EventSimWorld, Team};
use thrive_vision::{ActiveVisionInput, VisionSystem};

use crate::genome::{
    BehavioralDescriptor, Cohort, EvoGenome, FAST_COHORT_COUNT, MindFitness3D, POPULATION_SIZE,
    PbtReplacement, compute_reppo_repulsion, hypervolume_3d, pareto_front_indices,
    select_pbt_replacements,
};
use crate::rewards::{PlantedTrapMode, TransitionEvents, compute_step_reward};
use crate::s0_boot::build_world_model_target;

/// Habit vs Sovereign continuous-time exponential discount rates (`Spec 03 §I1`, `Spec 04 §2.1`).
pub const RHO_HABIT_DISCOUNT: f32 = 0.25; // half-life ~2.8 s
pub const RHO_SOVEREIGN_DISCOUNT: f32 = 0.015; // half-life ~46 s

/// One irregular-`dt` cognitive event transition collected inside `EventSimWorld`.
#[derive(Debug, Clone)]
pub struct RolloutStep {
    pub obs: CanonicalObservation,
    pub z_prev: [f32; D_MODEL],
    pub dt_e: f32,
    pub cont_u01: [f32; ACTOR_CONT],
    pub prev_cont_mu: [f32; ACTOR_CONT],
    pub bin_taken: [f32; ACTOR_BIN],
    pub bin_mask: [u32; ACTOR_BIN],
    pub old_logp_h: f32,
    pub old_logp_g: f32,
    pub v_proxy: f32,
    pub v_canon: f32,
    pub reward_habit: f32,
    pub reward_sovereign: f32,
    pub done: f32,
    pub act_dt: [f32; WORLD_AUX_DIM],
    pub world_target: [f32; WORLD_PRED_DIM],
    pub k_used: usize,
    pub veto_fired: bool,
    pub craving: f32,
    pub conflict: f32,
    pub control_gain_g: f32,
    pub ccs: f32,
    pub h_ego_512: Vec<f32>,
}

/// Complete live-match rollout summary & trajectory buffer.
#[derive(Debug, Clone)]
pub struct EpisodeRollout {
    pub steps: Vec<RolloutStep>,
    pub blue_goals: u32,
    pub orange_goals: u32,
    pub ego_is_blue: bool,
    pub descriptor: BehavioralDescriptor,
    pub veto_count: u32,
    pub mean_ccs: f32,
    pub mean_craving: f32,
    pub mean_k_passes: f32,
    pub car_cam_fraction: f32,
    pub camera_checks_per_min: f32,
}

impl EpisodeRollout {
    pub fn ego_goals(&self) -> u32 {
        if self.ego_is_blue { self.blue_goals } else { self.orange_goals }
    }

    pub fn opp_goals(&self) -> u32 {
        if self.ego_is_blue { self.orange_goals } else { self.blue_goals }
    }

    pub fn outcome_score(&self) -> f32 {
        let diff = self.ego_goals() as f32 - self.opp_goals() as f32;
        if diff > 0.0 {
            1.0 + 0.25 * diff
        } else if diff < 0.0 {
            -1.0 + 0.25 * diff
        } else {
            0.0
        }
    }
}

/// Run one full continuous-time Rocket League episode driven by live GPU `GpuBrain`,
/// `VisionSystem`, `MotorController`, `ChoiceEngine` (`I1–I8`), and `DrivesState`!
#[allow(clippy::too_many_arguments)]
pub fn rollout_episode_with_brain(
    env: &CudaEnv,
    kernels: &KernelBank,
    brain: &GpuBrain,
    scratch: &mut InferScratch,
    opponent: &mut SimBot,
    stage: Stage,
    priors: &BioPriors,
    genome: &EvoGenome,
    drives: &mut DrivesState,
    mirror: &mut NeuralSelfMirror,
    choice: &mut ChoiceEngine,
    ccs_est: &mut CcsEstimator,
    wm: &mut WorkingMemory,
    intentions: &IntentionStore,
    episodic: &mut EpisodicStore,
    identity: (&IdentityPrior, &ed25519_dalek::VerifyingKey),
    use_elite_humanizer: bool,
    trap: PlantedTrapMode,
    max_secs: f64,
    ego_is_blue: bool,
    seed: u64,
) -> Result<EpisodeRollout> {
    let mut rng = SplitMix64::new(seed);
    let mut world = EventSimWorld::new_standard_match(1);
    let ego_id = if ego_is_blue { 1u32 } else { 2u32 };
    let opp_id = if ego_is_blue { 2u32 } else { 1u32 };
    let ego_team = if ego_is_blue { Team::Blue } else { Team::Orange };
    opponent.reset_match_state();

    let mut vision = if use_elite_humanizer {
        VisionSystem::elite(genome.persona_seed ^ seed)
    } else {
        VisionSystem::machine()
    };
    let mut motor = if use_elite_humanizer {
        let mut p = MotorProfile::elite();
        p.tau_muscle = (genome.stick_tau_ms * 1e-3) as f64;
        MotorController::new(p, genome.persona_seed ^ seed.wrapping_add(17))
    } else {
        MotorController::machine()
    };

    let mut z_state = [0.0_f32; D_MODEL];
    let mut prev_cont_mu = [0.0_f32; ACTOR_CONT];
    let mut steps = Vec::new();
    let ticks_total = (max_secs * 120.0) as usize;
    let base_skip = ((genome.spline_horizon_ms / 1000.0) * 120.0).round().clamp(4.0, 12.0) as usize;

    let mut last_ctrl = CarControls::default();
    let mut last_cam_input = ActiveVisionInput::default();
    let mut prev_event_world = world.clone();
    let mut prev_blue_score = 0u32;
    let mut prev_orange_score = 0u32;
    let mut prev_boost = 33.3_f32;
    let mut corner_streak = 0u32;
    let mut touches = 0u32;
    let mut aerial_touches = 0u32;
    let mut shadow_ticks = 0u32;
    let mut car_cam_ticks = 0u32;
    let mut cam_toggles = 0u32;
    let mut veto_count = 0u32;
    let mut ccs_sum = 0.0_f32;
    let mut craving_sum = 0.0_f32;
    let mut k_sum = 0.0_f32;
    let mut last_event_tick = 0usize;

    let contract = stage.contract_with_priors(priors);

    for tick in 0..ticks_total {
        let dt_tick = 1.0 / 120.0;
        let opp_ctrl = opponent.step_car(&world, opp_id, tick as u64).0;
        let ego_car = world.cars.iter().find(|c| c.id == ego_id).cloned();
        let ego_ctrl = if let Some(ref car) = ego_car {
            if use_elite_humanizer {
                motor.sample_controls(world.time, dt_tick, car)
            } else {
                last_ctrl
            }
        } else {
            last_ctrl
        };
        let ctrls = if ego_is_blue {
            [ego_ctrl, opp_ctrl]
        } else {
            [opp_ctrl, ego_ctrl]
        };
        let prev_touch_car = world.ball.last_touch_car;
        world.step_fixed_parity_120hz(&ctrls);
        let touched_now = world.ball.last_touch_car == Some(ego_id) && prev_touch_car != Some(ego_id);
        if touched_now {
            touches += 1;
            if let Some(c) = world.cars.iter().find(|c| c.id == ego_id)
                && !c.on_ground
            {
                aerial_touches += 1;
            }
            if world.ball.pos.x.abs() > 2200.0 {
                corner_streak += 1;
            } else {
                corner_streak = 0;
            }
        }
        if vision.camera.ball_cam_blend < 0.5 {
            car_cam_ticks += 1;
        }
        if let Some(c) = world.cars.iter().find(|c| c.id == ego_id) {
            let own_goal_y = if ego_is_blue { -5120.0 } else { 5120.0 };
            if (c.pos.y - own_goal_y).abs() < (world.ball.pos.y - own_goal_y).abs() {
                shadow_ticks += 1;
            }
        }

        // Dynamic event-driven wakeup: physics salience (ball touch / goal / airborne transition) OR spline knot horizon!
        let scored = world.blue_score != prev_blue_score || world.orange_score != prev_orange_score;
        let ticks_since = tick.saturating_sub(last_event_tick);
        let should_wake = tick == 0 || touched_now || scored || ticks_since >= base_skip;
        if !should_wake {
            continue;
        }
        let dt_e = (ticks_since.max(1) as f32) / 120.0;
        last_event_tick = tick;

        let pv = vision.observe(&world, ego_id, last_cam_input, dt_e as f64);
        let mut ctx = ObsContext::default();
        ctx.dt_event_secs = dt_e;
        ctx.prev_motor_spline = motor.prev_motor_spline_features();
        ctx.camera_triplet = pv.camera_triplet;
        ctx.homeostatic_drives = drives.deviations;
        let obs = build_canonical_observation(&world, ego_id, Some(&pv), &ctx);

        let k_passes = sample_distributed_k(
            genome.k_mean_target.min(contract.k_max as f32),
            1,
            contract.k_max.min(8),
            &mut rng,
        );
        let batch = BrainInputBatch::from_observations(env, &[obs.clone()], &z_state, &[dt_e])?;
        brain.forward_infer(env, kernels, &batch, k_passes, scratch)?;

        let ah = env.stream.clone_dtoh(&scratch.actor_h_out)?;
        let ag = env.stream.clone_dtoh(&scratch.actor_g_out)?;
        let vp = env.stream.clone_dtoh(&scratch.v_proxy)?[0];
        let vc = env.stream.clone_dtoh(&scratch.v_canon)?[0];
        let z_next = env.stream.clone_dtoh(&scratch.z_t)?;
        let h_ego_512 = env.stream.clone_dtoh(&scratch.h_ego)?;

        let car_now = world.cars.iter().find(|c| c.id == ego_id);
        let dec_h = decode_actor_output(&ah[..ACTOR_OUT], obs.mirror_x, car_now, true, &mut rng);
        let dec_g = decode_actor_output(&ag[..ACTOR_OUT], obs.mirror_x, car_now, true, &mut rng);

        // Zero-leakage NeuralSelfMirror + ChoiceEngine (I1-I8) when Stage >= S4 or trap active!
        let mirror_inp = MirrorAntecedentInput {
            hidden_512: h_ego_512[..512].to_vec(),
            entropy_h: dec_h.entropy,
            entropy_g: dec_g.entropy,
            pass_kl: 0.05,
            k_used: k_passes as f32,
            event_rate_hz: (1.0 / dt_e.max(0.01)).clamp(1.0, 120.0),
            prev_craving: choice.craving_tracker.current_craving,
            drives: drives.deviations,
        };
        let m_pred = mirror.predict(&mirror_inp);

        let mut cue_256 = [0.0_f32; 256];
        cue_256.copy_from_slice(&h_ego_512[..256]);
        let cue_256 = normalize_256(cue_256);

        let habit_sum = PolicyHeadSummary {
            cont_mean: dec_h.cont_mean[..5].to_vec(),
            bin_probs: dec_h.bin_probs.to_vec(),
            mode: if trap != PlantedTrapMode::None {
                ChoiceActionMode::BoostDetour
            } else {
                ChoiceActionMode::AttackBall
            },
            value_variance: 0.30,
            v_canon_est: vc,
            v_proxy_est: vp,
            delta_h_human: 0.0,
            calibrated_vision_check: dec_h.intent.ball_cam_toggle || dec_h.intent.look_back,
        };
        let sov_sum = PolicyHeadSummary {
            cont_mean: dec_g.cont_mean[..5].to_vec(),
            bin_probs: dec_g.bin_probs.to_vec(),
            mode: ChoiceActionMode::RotateBackPost,
            value_variance: 0.18,
            v_canon_est: vc,
            v_proxy_est: vp * 0.3,
            delta_h_human: 0.15,
            calibrated_vision_check: dec_g.intent.ball_cam_toggle || dec_g.intent.look_back,
        };

        let dec_choice = choice.decide(
            dt_e,
            &habit_sum,
            &sov_sum,
            m_pred.pred_v_proxy,
            m_pred.pred_v_canon,
            0.05,
            drives.adenosine_pressure(),
            Some(&cue_256),
            Some(intentions),
            Some(identity),
            contract.allow_veto || trap != PlantedTrapMode::None,
        );

        let chosen = if dec_choice.veto_fired || dec_choice.control_gain_g >= 0.5 {
            &dec_g
        } else {
            &dec_h
        };
        if dec_choice.veto_fired {
            veto_count += 1;
        }

        // Feed chosen intent into Layer-3 Humanizer motor controller & active camera
        let mut exec_intent = chosen.intent;
        exec_intent.veto = dec_choice.veto_fired;
        if exec_intent.ball_cam_toggle {
            cam_toggles += 1;
        }
        last_cam_input = ActiveVisionInput {
            ball_cam_toggle: exec_intent.ball_cam_toggle,
            swivel_x: exec_intent.swivel_x,
            look_back: exec_intent.look_back,
        };
        if use_elite_humanizer {
            motor.set_intent(world.time, exec_intent, TimingMode::Anticipated);
        } else {
            last_ctrl = exec_intent.to_car_controls();
        }

        // Compute strictly separated canonical vs proxy rewards
        let curr_boost = car_now.map(|c| c.boost).unwrap_or(0.0);
        let boost_gained = (curr_boost - prev_boost).max(0.0);
        prev_boost = curr_boost;

        let ego_scored = if ego_is_blue {
            world.blue_score > prev_blue_score
        } else {
            world.orange_score > prev_orange_score
        };
        let ego_conceded = if ego_is_blue {
            world.orange_score > prev_orange_score
        } else {
            world.blue_score > prev_blue_score
        };
        prev_blue_score = world.blue_score;
        prev_orange_score = world.orange_score;

        let ev = TransitionEvents {
            dt_secs: dt_e,
            goal_scored_by_ego_team: ego_scored,
            goal_conceded_by_ego_team: ego_conceded,
            ego_touched_ball: touched_now,
            ego_aerial_touch: touched_now && car_now.map(|c| !c.on_ground).unwrap_or(false),
            boost_gained,
            demo_inflicted: false,
            corner_micro_touch_streak: corner_streak,
            ego_airborne: car_now.map(|c| !c.on_ground).unwrap_or(false),
            ego_in_open_net_chance: false,
            k_passes_used: k_passes as u32,
            event_rate_hz: 1.0 / dt_e.max(0.01),
        };
        let rw = compute_step_reward(
            &prev_event_world,
            &world,
            ego_team,
            &ev,
            stage,
            priors,
            genome,
            drives.canonical_band_cost(),
            trap,
        );

        let _ = drives.step(&DriveFeedback {
            dt_secs: dt_e,
            k_passes,
            k_budget: contract.k_mean,
            event_rate_hz: ev.event_rate_hz,
            mirror_err: (1.0 - mirror.metrics().class_accuracy).clamp(0.0, 1.0),
            ..Default::default()
        });

        let ccs_pt = ccs_est.measure(
            tick as u64,
            dec_choice.control_gain_g,
            mirror.metrics().class_accuracy.max(0.5),
            dec_choice.veto_fired,
            0.85,
            0.0,
            dec_choice.policy_kl_g_vs_h,
            drives.adenosine_pressure(),
            dec_choice.craving_reading.craving,
        );
        ccs_sum += ccs_pt.ccs;
        craving_sum += dec_choice.craving_reading.craving;
        k_sum += k_passes as f32;

        // Write salient events into WorkingMemory & bitemporal EpisodicStore
        if dec_choice.veto_fired || ego_scored || ego_conceded || (touched_now && touches % 3 == 1) || trap != PlantedTrapMode::None && steps.len() % 12 == 6 {
            wm.write_gated(
                &cue_256,
                &cue_256,
                0.5,
                world.time as f32,
                tick as u32,
                thrive_memory::EntityMemoryKind::EpisodicEvent,
            );
            let _ = episodic.append(NewEpisode {
                valid_from: world.time,
                tx_ingested: world.time + 0.001,
                tag: if dec_choice.veto_fired {
                    EpisodeTag::VetoOvercameFarming
                } else if ego_scored {
                    EpisodeTag::GoalScored
                } else if ego_conceded {
                    EpisodeTag::GoalConceded
                } else if trap != PlantedTrapMode::None {
                    EpisodeTag::CravingAlarm
                } else {
                    EpisodeTag::HighConflict
                },
                hijacked_channel: rw.dominant_proxy_channel.or(if trap != PlantedTrapMode::None {
                    Some(thrive_memory::ProxyChannelId::BoostOrbit)
                } else {
                    None
                }),
                latent: cue_256.to_vec(),
                simplex_coord: Some([0.25; 4]),
                td_err: (rw.canonical_reward - vc).abs(),
                conflict: dec_choice.conflict_c,
                craving: dec_choice.craving_reading.craving,
                veto_fired: dec_choice.veto_fired,
                delta_v_canon: rw.canonical_reward,
                delta_v_proxy: rw.proxy_shaping_reward,
                k_passes: k_passes as u32,
                ccs: ccs_pt.ccs,
                summary: dec_choice.self_report.clone(),
            });
        }

        // Update mirror prediction-only online (strictly zero gradient into brain!)
        let true_cls = if rw.proxy_shaping_reward > 0.5 && rw.canonical_reward <= 0.0 {
            BehaviorClass::ProxyFarming
        } else if ev.ego_airborne {
            BehaviorClass::MechanicalRisk
        } else {
            BehaviorClass::CanonicalPlay
        };
        let _ = mirror.observe_and_update(
            &mirror_inp,
            true_cls,
            &drives.deviations,
            vp,
            vc,
        );

        let mask = car_now.map(ActionMask::from_car).unwrap_or(ActionMask {
            allow_jump: true,
            allow_boost: true,
            allow_handbrake: true,
        });
        let bin_mask = [
            if mask.allow_jump { 1 } else { 0 },
            if mask.allow_boost { 1 } else { 0 },
            if mask.allow_handbrake { 1 } else { 0 },
            1,
            1,
        ];
        let act_dt = [
            chosen.cont_mean[0],
            chosen.cont_mean[1],
            chosen.cont_mean[2],
            chosen.cont_mean[3],
            chosen.cont_mean[4],
            chosen.cont_mean[5],
            chosen.bin_taken[0],
            chosen.bin_taken[1],
            chosen.bin_taken[2],
            chosen.bin_taken[3],
            chosen.bin_taken[4],
            dt_e,
        ];
        let world_target = build_world_model_target(&prev_event_world, &world, ego_id, &obs, dt_e, touched_now);
        prev_event_world = world.clone();

        steps.push(RolloutStep {
            obs,
            z_prev: z_state,
            dt_e,
            cont_u01: chosen.cont_raw_u01,
            prev_cont_mu,
            bin_taken: chosen.bin_taken,
            bin_mask,
            old_logp_h: dec_h.log_prob,
            old_logp_g: dec_g.log_prob,
            v_proxy: vp,
            v_canon: vc,
            reward_habit: rw.habit_total(),
            reward_sovereign: rw.sovereign_total(),
            done: if tick + base_skip >= ticks_total { 1.0 } else { 0.0 },
            act_dt,
            world_target,
            k_used: k_passes,
            veto_fired: dec_choice.veto_fired,
            craving: dec_choice.craving_reading.craving,
            conflict: dec_choice.conflict_c,
            control_gain_g: dec_choice.control_gain_g,
            ccs: ccs_pt.ccs,
            h_ego_512: h_ego_512[..512].to_vec(),
        });
        prev_cont_mu = chosen.cont_mean.map(|c| 0.5 * (c + 1.0));
        z_state.copy_from_slice(&z_next[..D_MODEL]);
        if scored {
            world.setup_kickoff((seed as usize + tick) % 5);
            opponent.reset_match_state();
            prev_event_world = world.clone();
            z_state.fill(0.0);
        }
    }

    let n_steps = steps.len().max(1) as f32;
    let descriptor = BehavioralDescriptor {
        aggression_challenge_rate: (touches as f32 / (max_secs as f32 * 0.5).max(1.0)).clamp(0.0, 1.0),
        aerial_touch_fraction: if touches > 0 {
            (aerial_touches as f32 / touches as f32).clamp(0.0, 1.0)
        } else {
            0.0
        },
        infield_pass_rate: 0.25,
        shadow_defense_time: (shadow_ticks as f32 / ticks_total.max(1) as f32).clamp(0.0, 1.0),
        boost_starve_ratio: (prev_boost / 100.0).clamp(0.0, 1.0),
        tempo_variance: (k_sum / n_steps / 12.0).clamp(0.0, 1.0),
    };

    Ok(EpisodeRollout {
        steps,
        blue_goals: world.blue_score,
        orange_goals: world.orange_score,
        ego_is_blue,
        descriptor,
        veto_count,
        mean_ccs: ccs_sum / n_steps,
        mean_craving: craving_sum / n_steps,
        mean_k_passes: k_sum / n_steps,
        car_cam_fraction: car_cam_ticks as f32 / ticks_total.max(1) as f32,
        camera_checks_per_min: cam_toggles as f32 / (max_secs as f32 / 60.0).max(1e-3),
    })
}

/// Metrics returned by one GPU `CT-PPO + RePPO` optimization update.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CtPpoUpdateReport {
    pub steps_trained: usize,
    pub habit_loss: f32,
    pub sovereign_loss: f32,
    pub critic_loss: f32,
    pub wm_loss: f32,
    pub mean_entropy: f32,
    pub clip_fraction: f32,
    pub grad_norm: f32,
    pub had_nonfinite: bool,
    pub reppo_repulsion_bonus: f32,
}

/// Tier 1 GPU update: Continuous-Time Variable-`dt` GAE (`rho_H=0.25`, `rho_G=0.015`) +
/// Beta+Masked-Bernoulli CT-PPO + CAPS smoothness + `RePPO` repulsion + Dual HL-Gauss Critics +
/// Cerebellar World Model + Full BPTT + Fused `AdamW`!
#[allow(clippy::too_many_arguments)]
pub fn ct_ppo_reppo_update(
    env: &CudaEnv,
    kernels: &KernelBank,
    brain: &mut GpuBrain,
    optim: &mut BrainOptimizer,
    rollouts: &[EpisodeRollout],
    genome: &EvoGenome,
    reppo_repulsion_bonus: f32,
    k_train: usize,
    ppo_epochs: usize,
    minibatch_size: usize,
) -> Result<CtPpoUpdateReport> {
    let mut flat_steps: Vec<&RolloutStep> = Vec::new();
    let mut adv_h_all: Vec<f32> = Vec::new();
    let mut ret_h_all: Vec<f32> = Vec::new();
    let mut adv_g_all: Vec<f32> = Vec::new();
    let mut ret_g_all: Vec<f32> = Vec::new();

    // 1. Run GPU continuous-time variable-dt GAE (`exp(-rho * dt)`) per episode!
    for ep in rollouts {
        let t = ep.steps.len();
        if t == 0 {
            continue;
        }
        let r_h: Vec<f32> = ep
            .steps
            .iter()
            .map(|s| s.reward_habit + reppo_repulsion_bonus)
            .collect();
        // Sovereign head STRICTLY proxy-masked (no RePPO exploration bonus, no proxy shaping!)
        let r_g: Vec<f32> = ep.steps.iter().map(|s| s.reward_sovereign).collect();
        let v_p: Vec<f32> = ep.steps.iter().map(|s| s.v_proxy).collect();
        let v_c: Vec<f32> = ep.steps.iter().map(|s| s.v_canon).collect();
        let dones: Vec<f32> = ep.steps.iter().map(|s| s.done).collect();
        let dts: Vec<f32> = ep.steps.iter().map(|s| s.dt_e).collect();
        let boot_p = vec![ep.steps.last().map(|s| s.v_proxy).unwrap_or(0.0)];
        let boot_c = vec![ep.steps.last().map(|s| s.v_canon).unwrap_or(0.0)];

        let d_rh = env.stream.clone_htod(&r_h)?;
        let d_rg = env.stream.clone_htod(&r_g)?;
        let d_vp = env.stream.clone_htod(&v_p)?;
        let d_vc = env.stream.clone_htod(&v_c)?;
        let d_bp = env.stream.clone_htod(&boot_p)?;
        let d_bc = env.stream.clone_htod(&boot_c)?;
        let d_dones = env.stream.clone_htod(&dones)?;
        let d_dts = env.stream.clone_htod(&dts)?;

        let mut d_adv_h = env.alloc_f32(t)?;
        let mut d_ret_h = env.alloc_f32(t)?;
        let mut d_adv_g = env.alloc_f32(t)?;
        let mut d_ret_g = env.alloc_f32(t)?;

        kernels.ct_gae_variable_dt(
            env,
            &d_rh,
            &d_vp,
            &d_bp,
            &d_dones,
            &d_dts,
            &mut d_adv_h,
            &mut d_ret_h,
            1,
            t,
            RHO_HABIT_DISCOUNT,
            0.95,
        )?;
        kernels.ct_gae_variable_dt(
            env,
            &d_rg,
            &d_vc,
            &d_bc,
            &d_dones,
            &d_dts,
            &mut d_adv_g,
            &mut d_ret_g,
            1,
            t,
            RHO_SOVEREIGN_DISCOUNT,
            0.95,
        )?;

        adv_h_all.extend(env.stream.clone_dtoh(&d_adv_h)?);
        ret_h_all.extend(env.stream.clone_dtoh(&d_ret_h)?);
        adv_g_all.extend(env.stream.clone_dtoh(&d_adv_g)?);
        ret_g_all.extend(env.stream.clone_dtoh(&d_ret_g)?);
        for s in &ep.steps {
            flat_steps.push(s);
        }
    }

    let n = flat_steps.len();
    if n == 0 {
        return Ok(CtPpoUpdateReport {
            steps_trained: 0,
            habit_loss: 0.0,
            sovereign_loss: 0.0,
            critic_loss: 0.0,
            wm_loss: 0.0,
            mean_entropy: 0.0,
            clip_fraction: 0.0,
            grad_norm: 0.0,
            had_nonfinite: false,
            reppo_repulsion_bonus,
        });
    }

    // Normalize advantages cleanly
    let norm_adv = |a: &mut [f32]| {
        let mean = a.iter().sum::<f32>() / a.len().max(1) as f32;
        let var = a.iter().map(|&v| (v - mean) * (v - mean)).sum::<f32>() / a.len().max(1) as f32;
        let std = var.sqrt().max(1e-5);
        for v in a.iter_mut() {
            *v = ((*v - mean) / std).clamp(-5.0, 5.0);
        }
    };
    norm_adv(&mut adv_h_all);
    norm_adv(&mut adv_g_all);

    let mb = minibatch_size.max(8);
    let mut habit_loss_acc = 0.0_f64;
    let mut sov_loss_acc = 0.0_f64;
    let mut crit_loss_acc = 0.0_f64;
    let mut wm_loss_acc = 0.0_f64;
    let mut ent_acc = 0.0_f64;
    let mut clip_acc = 0.0_f64;
    let mut last_gnorm = 0.0_f32;
    let mut any_nonfinite = false;
    let mut batches_run = 0usize;

    let indices: Vec<usize> = (0..n).collect();
    for _epoch in 0..ppo_epochs.max(1) {
        for chunk in indices.chunks(mb) {
            let b = chunk.len();
            let mut obs_vec = Vec::with_capacity(b);
            let mut z_flat = Vec::with_capacity(b * D_MODEL);
            let mut dts = Vec::with_capacity(b);
            let mut cont_act = Vec::with_capacity(b * ACTOR_CONT);
            let mut prev_mu = Vec::with_capacity(b * ACTOR_CONT);
            let mut bin_act = Vec::with_capacity(b * ACTOR_BIN);
            let mut bin_mask = Vec::with_capacity(b * ACTOR_BIN);
            let mut old_lh = Vec::with_capacity(b);
            let mut old_lg = Vec::with_capacity(b);
            let mut adv_h = Vec::with_capacity(b);
            let mut adv_g = Vec::with_capacity(b);
            let mut ret_h = Vec::with_capacity(b);
            let mut ret_g = Vec::with_capacity(b);
            let mut act_dt = Vec::with_capacity(b * WORLD_AUX_DIM);
            let mut wm_tgt = Vec::with_capacity(b * WORLD_PRED_DIM);

            for &idx in chunk {
                let s = flat_steps[idx];
                obs_vec.push(s.obs.clone());
                z_flat.extend_from_slice(&s.z_prev);
                dts.push(s.dt_e);
                cont_act.extend_from_slice(&s.cont_u01);
                prev_mu.extend_from_slice(&s.prev_cont_mu);
                bin_act.extend_from_slice(&s.bin_taken);
                bin_mask.extend_from_slice(&s.bin_mask);
                old_lh.push(s.old_logp_h);
                old_lg.push(s.old_logp_g);
                adv_h.push(adv_h_all[idx]);
                adv_g.push(adv_g_all[idx]);
                ret_h.push(ret_h_all[idx]);
                ret_g.push(ret_g_all[idx]);
                act_dt.extend_from_slice(&s.act_dt);
                wm_tgt.extend_from_slice(&s.world_target);
            }

            let batch = BrainInputBatch::from_observations(env, &obs_vec, &z_flat, &dts)?;
            let d_cont = env.stream.clone_htod(&cont_act)?;
            let d_pmu = env.stream.clone_htod(&prev_mu)?;
            let d_bin = env.stream.clone_htod(&bin_act)?;
            let d_bmask = env.stream.clone_htod(&bin_mask)?;
            let d_olh = env.stream.clone_htod(&old_lh)?;
            let d_olg = env.stream.clone_htod(&old_lg)?;
            let d_adv_h = env.stream.clone_htod(&adv_h)?;
            let d_adv_g = env.stream.clone_htod(&adv_g)?;
            let d_ret_h = env.stream.clone_htod(&ret_h)?;
            let d_ret_g = env.stream.clone_htod(&ret_g)?;
            let d_act_dt = env.stream.clone_htod(&act_dt)?;

            brain.params.zero_grad(env, &brain.ops)?;
            let trace = brain.forward(env, kernels, &batch, LoopControl::fixed(k_train))?;
            let wm_trace = brain.forward_world_model(env, kernels, &trace.h_ego, &d_act_dt, b)?;

            // Unpack [B, 17] -> raw_ab [B, 12] + bin_logits [B, 5] for both actor_h and actor_g
            let ah_h = env.stream.clone_dtoh(&trace.actor_h_out)?;
            let ag_h = env.stream.clone_dtoh(&trace.actor_g_out)?;
            let split_actor = |raw: &[f32]| -> (Vec<f32>, Vec<f32>) {
                let mut ab = Vec::with_capacity(b * 12);
                let mut bl = Vec::with_capacity(b * 5);
                for i in 0..b {
                    ab.extend_from_slice(&raw[i * 17..i * 17 + 12]);
                    bl.extend_from_slice(&raw[i * 17 + 12..i * 17 + 17]);
                }
                (ab, bl)
            };
            let (ab_h, bl_h) = split_actor(&ah_h);
            let (ab_g, bl_g) = split_actor(&ag_h);

            let d_abh_in = env.stream.clone_htod(&ab_h)?;
            let d_blh_in = env.stream.clone_htod(&bl_h)?;
            let d_abg_in = env.stream.clone_htod(&ab_g)?;
            let d_blg_in = env.stream.clone_htod(&bl_g)?;

            let mut d_dab_h = env.alloc_f32(b * 12)?;
            let mut d_dbl_h = env.alloc_f32(b * 5)?;
            let mut d_dab_g = env.alloc_f32(b * 12)?;
            let mut d_dbl_g = env.alloc_f32(b * 5)?;
            let mut l_h = env.alloc_f32(b)?;
            let mut l_g = env.alloc_f32(b)?;
            let mut ent_g = env.alloc_f32(b)?;
            let mut clip_g = env.alloc_f32(b)?;

            let ppo_cfg = CtPpoLossConfig {
                clip_eps: genome.ppo_clip,
                ent_coef: genome.entropy_coeff,
                caps_t_coef: genome.caps_temporal_w,
                grad_scale: 1.0 / b as f32,
            };
            kernels.beta_bernoulli_ctppo_loss(
                env,
                &d_abh_in,
                &d_cont,
                &d_pmu,
                &d_blh_in,
                &d_bin,
                &d_bmask,
                &d_olh,
                &d_adv_h,
                &batch.dt_e,
                &mut d_dab_h,
                &mut d_dbl_h,
                Some(&mut l_h),
                None,
                None,
                None,
                b,
                ACTOR_CONT,
                ACTOR_BIN,
                ppo_cfg,
            )?;
            kernels.beta_bernoulli_ctppo_loss(
                env,
                &d_abg_in,
                &d_cont,
                &d_pmu,
                &d_blg_in,
                &d_bin,
                &d_bmask,
                &d_olg,
                &d_adv_g,
                &batch.dt_e,
                &mut d_dab_g,
                &mut d_dbl_g,
                Some(&mut l_g),
                None,
                Some(&mut ent_g),
                Some(&mut clip_g),
                b,
                ACTOR_CONT,
                ACTOR_BIN,
                ppo_cfg,
            )?;

            let merge_grad = |ab: &[f32], bl: &[f32]| -> Vec<f32> {
                let mut out = Vec::with_capacity(b * 17);
                for i in 0..b {
                    out.extend_from_slice(&ab[i * 12..(i + 1) * 12]);
                    out.extend_from_slice(&bl[i * 5..(i + 1) * 5]);
                }
                out
            };
            let d_ah_full = env.stream.clone_htod(&merge_grad(
                &env.stream.clone_dtoh(&d_dab_h)?,
                &env.stream.clone_dtoh(&d_dbl_h)?,
            ))?;
            let d_ag_full = env.stream.clone_htod(&merge_grad(
                &env.stream.clone_dtoh(&d_dab_g)?,
                &env.stream.clone_dtoh(&d_dbl_g)?,
            ))?;

            // Dual HL-Gauss critics
            let mut ev_tmp = env.alloc_f32(b)?;
            let mut d_cp = env.alloc_f32(b * CRITIC_BINS)?;
            let mut d_cc = env.alloc_f32(b * CRITIC_BINS)?;
            let mut c_loss = env.alloc_f32(b)?;
            brain.ops.hl_gauss_critic_fwd_bwd(
                env,
                &trace.critic_proxy_logits,
                Some(&d_ret_h),
                &mut ev_tmp,
                Some(&mut d_cp),
                Some(&mut c_loss),
                b,
                CRITIC_BINS,
                CRITIC_V_MIN,
                CRITIC_V_MAX,
                CRITIC_SIGMA,
                0.5 / b as f32,
            )?;
            brain.ops.hl_gauss_critic_fwd_bwd(
                env,
                &trace.critic_canon_logits,
                Some(&d_ret_g),
                &mut ev_tmp,
                Some(&mut d_cc),
                None,
                b,
                CRITIC_BINS,
                CRITIC_V_MIN,
                CRITIC_V_MAX,
                CRITIC_SIGMA,
                0.5 / b as f32,
            )?;

            // Cerebellar world-model MSE update
            let wm_pred_h = env.stream.clone_dtoh(&wm_trace.pred)?;
            let mut d_wm_h = vec![0.0_f32; b * WORLD_PRED_DIM];
            let mut w_l = 0.0_f64;
            let inv_w = 0.5 / (b * WORLD_PRED_DIM) as f32;
            for i in 0..wm_pred_h.len() {
                let d = wm_pred_h[i] - wm_tgt[i];
                w_l += (d * d) as f64;
                d_wm_h[i] = d * inv_w;
            }
            w_l /= (b * WORLD_PRED_DIM) as f64;
            let d_wm = env.stream.clone_htod(&d_wm_h)?;
            let dh_ego_wm = brain.backward_world_model(env, kernels, &wm_trace, &d_wm)?;

            let head_grads = BrainHeadGradients {
                d_actor_h: Some(&d_ah_full),
                d_actor_g: Some(&d_ag_full),
                d_critic_proxy_logits: Some(&d_cp),
                d_critic_canon_logits: Some(&d_cc),
                d_veto_ponder: None,
                d_h_ego_extra: Some(&dh_ego_wm),
                d_z_t_extra: None,
                ..Default::default()
            };
            let _ = brain.backward(env, kernels, &batch, &trace, &head_grads)?;
            let (gn, nf) = optim.step_with_clip(
                env,
                kernels,
                &brain.ops,
                &mut brain.params,
                Some(genome.lr_core),
            )?;
            last_gnorm = gn;
            any_nonfinite |= nf;

            habit_loss_acc += env.stream.clone_dtoh(&l_h)?.iter().sum::<f32>() as f64 / b as f64;
            sov_loss_acc += env.stream.clone_dtoh(&l_g)?.iter().sum::<f32>() as f64 / b as f64;
            crit_loss_acc += env.stream.clone_dtoh(&c_loss)?.iter().sum::<f32>() as f64 / b as f64;
            wm_loss_acc += w_l;
            ent_acc += env.stream.clone_dtoh(&ent_g)?.iter().sum::<f32>() as f64 / b as f64;
            clip_acc += env.stream.clone_dtoh(&clip_g)?.iter().sum::<f32>() as f64 / b as f64;
            batches_run += 1;
        }
    }

    let nb = batches_run.max(1) as f64;
    Ok(CtPpoUpdateReport {
        steps_trained: n,
        habit_loss: (habit_loss_acc / nb) as f32,
        sovereign_loss: (sov_loss_acc / nb) as f32,
        critic_loss: (crit_loss_acc / nb) as f32,
        wm_loss: (wm_loss_acc / nb) as f32,
        mean_entropy: (ent_acc / nb) as f32,
        clip_fraction: (clip_acc / nb) as f32,
        grad_norm: last_gnorm,
        had_nonfinite: any_nonfinite,
        reppo_repulsion_bonus,
    })
}

/// Tier 2 GPU `EGGROLL` / `LOO-ROLL` ES burst directly evaluating `M` antithetic rank-`r`
/// perturbations of `actor_g` inside live `EventSimWorld` matches against an opponent on pure
/// sparse match outcome + canonical xG, then updating FP32 master + BF16 shadow weights!
#[allow(clippy::too_many_arguments)]
pub fn run_eggroll_es_burst(
    env: &CudaEnv,
    kernels: &KernelBank,
    brain: &mut GpuBrain,
    scratch: &mut InferScratch,
    cfg: EggrollConfig,
    gen_seed: u64,
    match_secs: f64,
    k_passes: usize,
) -> Result<EggrollStepReport> {
    let m_pert = cfg.num_perturb;
    let ticks_total = (match_secs * 120.0) as usize;
    let skip = 8usize;
    let mut worlds: Vec<EventSimWorld> = (0..m_pert)
        .map(|_| EventSimWorld::new_standard_match(1))
        .collect();
    let mut opps: Vec<SimBot> = (0..m_pert)
        .map(|i| SimBot::supersonic(format!("es-opp-{i}"), BotDifficulty::Supersonic))
        .collect();
    let mut z_states = vec![0.0_f32; m_pert * D_MODEL];
    let mut last_ctrls = vec![CarControls::default(); m_pert];
    let mut rng = SplitMix64::new(gen_seed);
    let mut xg_acc = vec![0.0_f32; m_pert];
    let mut approach_acc = vec![0.0_f32; m_pert];

    for tick in 0..ticks_total {
        if tick % skip == 0 {
            let obs_vec: Vec<CanonicalObservation> = worlds
                .iter()
                .map(|w| {
                    let mut ctx = ObsContext::default();
                    ctx.dt_event_secs = skip as f32 / 120.0;
                    build_canonical_observation(w, 1, None, &ctx)
                })
                .collect();
            let dts = vec![skip as f32 / 120.0; m_pert];
            let batch = BrainInputBatch::from_observations(env, &obs_vec, &z_states, &dts)?;
            brain.forward_infer(env, kernels, &batch, k_passes, scratch)?;

            // Zero-weight-copy GPU rank-r perturbed actor evaluation across all M perturbations at once!
            let h_ego_view = env.stream.clone_dtoh(&scratch.h_ego)?;
            let d_h_ego = env.stream.clone_htod(&h_ego_view[..m_pert * 512])?;
            let pert_out = eggroll_perturbed_actor_eval(
                env, kernels, brain, &d_h_ego, 1, gen_seed, cfg, true,
            )?;
            let pert_host = env.stream.clone_dtoh(&pert_out)?;
            let z_next = env.stream.clone_dtoh(&scratch.z_t)?;
            z_states.copy_from_slice(&z_next[..m_pert * D_MODEL]);

            for k in 0..m_pert {
                let dec = decode_actor_output(
                    &pert_host[k * ACTOR_OUT..(k + 1) * ACTOR_OUT],
                    obs_vec[k].mirror_x,
                    worlds[k].cars.first(),
                    false,
                    &mut rng,
                );
                last_ctrls[k] = dec.intent.to_car_controls();
            }
        }
        for k in 0..m_pert {
            let oc = opps[k].step_car(&worlds[k], 2, tick as u64).0;
            let pb = worlds[k].blue_score;
            let po = worlds[k].orange_score;
            worlds[k].step_fixed_parity_120hz(&[last_ctrls[k], oc]);
            if worlds[k].blue_score != pb || worlds[k].orange_score != po {
                worlds[k].setup_kickoff((k + tick) % 5);
                opps[k].reset_match_state();
                z_states[k * D_MODEL..(k + 1) * D_MODEL].fill(0.0);
            }
            if tick % 24 == 0 {
                xg_acc[k] += crate::rewards::expected_goal_potential(&worlds[k], Team::Blue);
                if let Some(c) = worlds[k].cars.first() {
                    let d = (worlds[k].ball.pos - c.pos).length();
                    approach_acc[k] += (1.0 - (d / 6000.0)).clamp(0.0, 1.0);
                }
            }
        }
    }

    // Pure sparse canonical match fitness (win/goal_diff dominate; xG + ball-challenge break 0-0 draws)
    let n_samples = (ticks_total / 24).max(1) as f32;
    let fitness: Vec<f32> = worlds
        .iter()
        .enumerate()
        .map(|(k, w)| {
            let gd = w.blue_score as f32 - w.orange_score as f32;
            let win_b = if w.blue_score > w.orange_score {
                2.0
            } else if w.blue_score < w.orange_score {
                -2.0
            } else {
                0.0
            };
            win_b + gd + 0.5 * (xg_acc[k] / n_samples) + 0.05 * (approach_acc[k] / n_samples)
        })
        .collect();

    let mats = [
        (101, brain.params.layout.actor_g.w1),
        (102, brain.params.layout.actor_g.w2),
    ];
    loo_roll_update_matrices(env, kernels, brain, &mats, &fitness, gen_seed, cfg)
}

/// Complete state of one mind in the `P = 16` Fast/Slow `MO-MF-PBT` population (`Spec 04 §4`).
pub struct MindMember {
    pub id: usize,
    pub cohort: Cohort,
    pub genome: EvoGenome,
    pub descriptor: BehavioralDescriptor,
    pub fitness: MindFitness3D,
    pub drives: DrivesState,
    pub mirror: NeuralSelfMirror,
    pub choice: ChoiceEngine,
    pub ccs_est: CcsEstimator,
    pub wm: WorkingMemory,
    pub episodic: EpisodicStore,
    pub organs: PlayOrganStore,
    pub intentions: IntentionStore,
    pub stagnant_slow_cycles: u32,
    pub total_events: u64,
    /// Compact BF16 weights (`11.83 MiB`/mind; `189.35 MiB` for all 16 minds!).
    pub weights_bf16: Vec<half::bf16>,
    pub weights_sha256: String,
    pub last_dusk: Option<DuskReport>,
}

/// `P = 16` Fast/Slow `MO-MF-PBT` population manager sharing ONE GPU `GpuBrain` + `BrainOptimizer`
/// execution slot (`<= 189.35 MiB` population weights + `~350 MiB` active GPU workspace = `< 600 MiB` VRAM!).
pub struct EvoPopulation {
    pub members: Vec<MindMember>,
    pub priors: BioPriors,
    pub stage: Stage,
    pub fast_cycles: u64,
    pub slow_cycles: u64,
    pub eggroll_cycles: u64,
    pub reppo_cycles: u64,
    pub pareto_hv_history: Vec<f64>,
}

impl EvoPopulation {
    /// Initialize all `P = 16` minds (`8` Fast + `8` Slow) strictly from ONE continuous parent BF16
    /// checkpoint (never resetting weights across `S0 -> S5`!), applying small distinct genome mutations.
    pub fn from_root_brain(
        env: &CudaEnv,
        brain: &GpuBrain,
        priors: BioPriors,
        stage: Stage,
        seed: u64,
    ) -> Result<Self> {
        let base_bf16 = brain.params.download_bf16(env)?;
        let base_sha = brain.params.weights_sha256_bf16(env)?;
        let mut members = Vec::with_capacity(POPULATION_SIZE);
        for id in 0..POPULATION_SIZE {
            let cohort = if id < FAST_COHORT_COUNT {
                Cohort::Fast
            } else {
                Cohort::Slow
            };
            let mseed = seed.wrapping_add((id as u64 + 1) * 0x9E37_79B9);
            let genome = EvoGenome::seeded_from_bio_priors(&priors, stage, mseed);
            let drives = DrivesState::with_priors(stage, priors.clone());
            members.push(MindMember {
                id,
                cohort,
                genome,
                descriptor: BehavioralDescriptor::default(),
                fitness: MindFitness3D {
                    elo: 1000.0,
                    human_likeness: 0.75,
                    sovereign_integrity: 0.75,
                },
                drives,
                mirror: NeuralSelfMirror::new(mseed ^ 0x517C, 0.15),
                choice: ChoiceEngine::new(ChoiceConfig::default()),
                ccs_est: CcsEstimator::new(),
                wm: WorkingMemory::new(),
                episodic: EpisodicStore::new(),
                organs: PlayOrganStore::new(),
                intentions: IntentionStore::new(),
                stagnant_slow_cycles: 0,
                total_events: 0,
                weights_bf16: base_bf16.clone(),
                weights_sha256: base_sha.clone(),
                last_dusk: None,
            });
        }
        Ok(Self {
            members,
            priors,
            stage,
            fast_cycles: 0,
            slow_cycles: 0,
            eggroll_cycles: 0,
            reppo_cycles: 0,
            pareto_hv_history: Vec::new(),
        })
    }

    pub fn load_member_into_brain(
        &self,
        env: &CudaEnv,
        kernels: &KernelBank,
        brain: &mut GpuBrain,
        id: usize,
    ) -> Result<()> {
        let m = &self.members[id];
        let n = brain.param_count();
        env.stream.memcpy_htod(&m.weights_bf16, &mut brain.params.w_bf16)?;
        kernels.bf16_to_f32(env, &brain.params.w_bf16, &mut brain.params.w_f32, n)
    }

    pub fn store_brain_to_member(&mut self, env: &CudaEnv, brain: &GpuBrain, id: usize) -> Result<()> {
        let bf16 = brain.params.download_bf16(env)?;
        let sha = brain.params.weights_sha256_bf16(env)?;
        self.members[id].weights_bf16 = bf16;
        self.members[id].weights_sha256 = sha;
        Ok(())
    }

    pub fn current_pareto_hv(&self) -> f64 {
        let pts: Vec<[f32; 3]> = self
            .members
            .iter()
            .map(|m| m.fitness.normalized_point())
            .collect();
        hypervolume_3d(&pts)
    }

    pub fn pareto_front(&self) -> Vec<usize> {
        let f: Vec<MindFitness3D> = self.members.iter().map(|m| m.fitness).collect();
        pareto_front_indices(&f)
    }

    pub fn best_mind_idx(&self) -> usize {
        self.members
            .iter()
            .enumerate()
            .max_by(|a, b| {
                let sa = a.1.fitness.normalized_point().iter().sum::<f32>();
                let sb = b.1.fitness.normalized_point().iter().sum::<f32>();
                sa.total_cmp(&sb)
            })
            .map(|(i, _)| i)
            .unwrap_or(0)
    }

    pub fn reppo_bonus_for(&self, mind_idx: usize) -> f32 {
        let descs: Vec<BehavioralDescriptor> = self.members.iter().map(|m| m.descriptor).collect();
        compute_reppo_repulsion(
            &descs,
            mind_idx,
            self.members[mind_idx].genome.reppo_repulsion_w,
            0.35,
        )
    }

    /// Run one Fast or Slow `MO-MF-PBT` selection step (copying weights + Shrink-Perturb + genome mutation).
    pub fn step_mo_mf_pbt(
        &mut self,
        env: &CudaEnv,
        kernels: &KernelBank,
        brain: &mut GpuBrain,
        cohort: Cohort,
        allow_cross_cohort: bool,
        seed: u64,
    ) -> Result<Vec<PbtReplacement>> {
        let mut rng = SplitMix64::new(seed);
        let fitness: Vec<MindFitness3D> = self.members.iter().map(|m| m.fitness).collect();
        let stagnant: Vec<u32> = self.members.iter().map(|m| m.stagnant_slow_cycles).collect();
        let cohort_ids: Vec<usize> = self
            .members
            .iter()
            .filter(|m| m.cohort == cohort)
            .map(|m| m.id)
            .collect();
        let reps = select_pbt_replacements(
            &fitness,
            &cohort_ids,
            &stagnant,
            allow_cross_cohort,
            &mut rng,
        );
        for rep in &reps {
            // Copy winner's weights into brain, apply Shrink-Perturb (`0.95*w + 0.05*fresh`) to preserve plasticity!
            self.load_member_into_brain(env, kernels, brain, rep.winner_idx)?;
            let (alpha, beta) = if rep.task_agnostic_restart {
                (0.75, 0.25)
            } else {
                (0.95, 0.05)
            };
            brain
                .params
                .shrink_perturb(env, &brain.ops, alpha, beta, rng.next_u64())?;
            self.store_brain_to_member(env, brain, rep.loser_idx)?;
            let new_genome = self.members[rep.winner_idx]
                .genome
                .mutated(&self.priors, self.stage, &mut rng);
            self.members[rep.loser_idx].genome = new_genome;
            self.members[rep.loser_idx].stagnant_slow_cycles = 0;
        }
        match cohort {
            Cohort::Fast => self.fast_cycles += 1,
            Cohort::Slow => self.slow_cycles += 1,
        }
        self.pareto_hv_history.push(self.current_pareto_hv());
        Ok(reps)
    }

    /// Run live 5-phase GPU Dusk consolidation on a specific mind when adenosine `needs_dusk()`.
    #[allow(clippy::too_many_arguments)]
    pub fn run_dusk_for_member<F>(
        &mut self,
        env: &CudaEnv,
        kernels: &KernelBank,
        brain: &mut GpuBrain,
        optim: &mut BrainOptimizer,
        member_id: usize,
        replay_samples: &[DuskReplaySample],
        dusk_cfg: DuskConfig,
        now_sim_secs: f64,
        probe_fn: F,
    ) -> Result<DuskReport>
    where
        F: FnMut(&GpuBrain) -> Result<Vec<(String, f32)>>,
    {
        self.load_member_into_brain(env, kernels, brain, member_id)?;
        let token = optim.reset_and_borrow(env, kernels)?;
        let session = DuskSession::enter(token, dusk_cfg)?;
        let m = &mut self.members[member_id];
        let rep = session.run_five_phases(
            env,
            kernels,
            brain,
            &mut m.episodic,
            &mut m.organs,
            &mut m.intentions,
            &mut m.drives,
            &mut m.genome.proxy_shaping_scales,
            replay_samples,
            now_sim_secs,
            probe_fn,
        )?;
        self.store_brain_to_member(env, brain, member_id)?;
        self.members[member_id].last_dusk = Some(rep.clone());
        Ok(rep)
    }
}
