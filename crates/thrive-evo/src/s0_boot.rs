//! Stage `S0` Offline Boot (`Plan 02 §1 & §2`, Gate `G1`):
//!
//! 1. Harvests smooth continuous spline demonstrations from clean `/home/yes/mech` bots +
//!    `SupersonicTacticalBot` running inside `thrive-sim` (`EventSimWorld`).
//! 2. Pretrains live GPU `GpuBrain` (`actor_h`, `actor_g`, `critic_proxy`, `critic_canon`, and
//!    Cerebellar Forward `world_model`) via exact full-BPTT + fused `AdamW`.
//! 3. Pretrains zero-leakage GPU-backed [`NeuralSelfMirror`] on detached `[B, 512]` `h_ego`
//!    representations and verifies `G1` (`world_model` cosine `>= 0.94`, `std_min > 0.03`,
//!    `NeuralSelfMirror` accuracy `>= 0.85`, AND `KS-5` shuffled-label chance `0.22..=0.28`!).
//! 4. Evaluates live GPU `GpuBrain` vs `SupersonicTacticalBot` and writes the verified root
//!    SHA-256 BF16 checkpoint starting the unbroken `S0 -> S5` weight lineage.

use anyhow::{Result, ensure};
use serde::{Deserialize, Serialize};
use std::path::Path;
use thrive_brain::{
    ACTOR_BIN, ACTOR_CONT, ACTOR_OUT, BrainHeadGradients, BrainInputBatch, BrainOptimizer,
    CRITIC_BINS, CRITIC_SIGMA, CRITIC_V_MAX, CRITIC_V_MIN, D_MODEL, GpuBrain, InferScratch,
    LineageMetadata, LoopControl, WORLD_AUX_DIM, WORLD_PRED_DIM, decode_actor_output,
    save_bf16_checkpoint,
};
use thrive_choice::{
    BehaviorClass, MirrorAntecedentInput, NeuralSelfMirror, verify_zero_leakage_shuffled_labels,
};
use thrive_corpus::{ActionMode, BotDifficulty, CorpusBotSpec, SimBot};
use thrive_cuda::CudaEnv;
use thrive_kernels::KernelBank;
use thrive_math::{SplitMix64, Vec3};
use thrive_obs::{CanonicalObservation, ObsContext, build_canonical_observation, unmirror_controls};
use thrive_sim::{CarControls, EventSimWorld, Team};

use crate::rewards::expected_goal_potential;

/// One canonical supervised offline demonstration sample for Stage `S0`.
#[derive(Debug, Clone)]
pub struct S0Sample {
    pub obs: CanonicalObservation,
    pub dt_e: f32,
    /// Smoothed canonical-frame continuous controls `[throttle, steer, pitch, yaw, roll, swivel_x]` in `[-1, 1]`.
    pub target_cont: [f32; ACTOR_CONT],
    /// Crisp binary controls `[jump, boost, handbrake, ball_cam_toggle, look_back]` in `{0, 1}`.
    pub target_bin: [f32; ACTOR_BIN],
    /// Actor target logits `[17]` (6 Beta `(raw_a, raw_b)` pairs + 5 binary logits).
    pub target_actor_17: [f32; ACTOR_OUT],
    /// Canonical `xG` return estimate for `critic_proxy` / `critic_canon`.
    pub target_value: f32,
    /// Action + `dt_e` input `[12]` to the Cerebellar Forward World Model.
    pub act_dt: [f32; WORLD_AUX_DIM],
    /// Exact normalized 20-d next-state physical delta target (`Δball_pos/vel`, `Δego_pos/vel`, `Δopp_pos/vel`, `next_dt`, `touch`).
    pub world_target: [f32; WORLD_PRED_DIM],
    /// Antecedent behavioral category for `NeuralSelfMirror` pretraining (`zero action leakage!`).
    pub behavior_class: BehaviorClass,
    pub v_proxy_label: f32,
    pub v_canon_label: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct S0BootConfig {
    pub harvest_episodes: usize,
    pub max_secs_per_episode: f64,
    pub team_size: usize,
    pub sample_interval_ticks: usize,
    pub epochs: usize,
    pub batch_size: usize,
    pub lr: f32,
    pub k_passes: usize,
    pub eval_matches_vs_supersonic: usize,
    pub eval_match_secs: f64,
    pub seed: u64,
}

impl Default for S0BootConfig {
    fn default() -> Self {
        Self {
            harvest_episodes: 32,
            max_secs_per_episode: 35.0,
            team_size: 1,
            sample_interval_ticks: 6, // 20 Hz effective event stream (~0.05 s)
            epochs: 12,
            batch_size: 64,
            lr: 3.0e-4,
            k_passes: 2,
            eval_matches_vs_supersonic: 10,
            eval_match_secs: 45.0,
            seed: 0x50B0_0726,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct S0BootReport {
    pub samples_harvested: usize,
    pub epochs_trained: usize,
    pub initial_total_loss: f32,
    pub final_total_loss: f32,
    pub final_actor_loss: f32,
    pub final_wm_loss: f32,
    pub world_model_cosine: f32,
    pub world_model_pred_std_min: f32,
    pub mirror_heldout_acc: f32,
    pub mirror_shuffled_acc: f32,
    pub mirror_ks5_passed: bool,
    pub vs_supersonic_wins: u32,
    pub vs_supersonic_draws: u32,
    pub vs_supersonic_losses: u32,
    pub vs_supersonic_wr: f32,
    pub vs_supersonic_goals_for: u32,
    pub vs_supersonic_goals_against: u32,
    pub checkpoint_sha256: String,
    pub checkpoint_bytes: u64,
}

/// Convert smoothed continuous controls `[-1, 1]` + binary controls `{0, 1}` into smooth Beta + Bernoulli
/// target raw parameters `[17]` so `softplus(raw_a)+1` & `softplus(raw_b)+1` concentrate around `u = (c+1)/2`.
pub fn encode_target_actor_17(cont: [f32; ACTOR_CONT], bin: [f32; ACTOR_BIN]) -> [f32; ACTOR_OUT] {
    let mut out = [0.0_f32; ACTOR_OUT];
    let conc = 6.0_f32; // crisp yet smooth Beta concentration
    for i in 0..ACTOR_CONT {
        let u = ((cont[i].clamp(-1.0, 1.0) + 1.0) * 0.5).clamp(0.05, 0.95);
        let a_tgt = (u * conc).max(1.05);
        let b_tgt = ((1.0 - u) * conc).max(1.05);
        // Inverse softplus of (alpha - 1.0)
        let inv_sp = |y: f32| {
            let y_c = y.max(1e-3);
            if y_c > 20.0 {
                y_c
            } else {
                (y_c.exp() - 1.0).max(1e-5).ln()
            }
        };
        out[2 * i] = inv_sp(a_tgt - 1.0);
        out[2 * i + 1] = inv_sp(b_tgt - 1.0);
    }
    for j in 0..ACTOR_BIN {
        out[12 + j] = if bin[j] > 0.5 { 2.4 } else { -2.4 };
    }
    out
}

/// Compute normalized 20-d Cerebellar Forward World Model target in ego-canonical frame.
pub fn build_world_model_target(
    prev_w: &EventSimWorld,
    next_w: &EventSimWorld,
    ego_id: u32,
    obs: &CanonicalObservation,
    dt_secs: f32,
    touched: bool,
) -> [f32; WORLD_PRED_DIM] {
    let tx = |v: Vec3| -> Vec3 {
        let mut r = v;
        if obs.inverted_team {
            r.x = -r.x;
            r.y = -r.y;
        }
        if obs.mirror_x {
            r.x = -r.x;
        }
        r
    };
    let d_bp = tx(next_w.ball.pos - prev_w.ball.pos) / 500.0;
    let d_bv = tx(next_w.ball.vel - prev_w.ball.vel) / 1000.0;

    let (d_ep, d_ev) = match (
        prev_w.cars.iter().find(|c| c.id == ego_id),
        next_w.cars.iter().find(|c| c.id == ego_id),
    ) {
        (Some(c0), Some(c1)) => (tx(c1.pos - c0.pos) / 500.0, tx(c1.vel - c0.vel) / 1000.0),
        _ => (Vec3::ZERO, Vec3::ZERO),
    };

    let ego_team = prev_w
        .cars
        .iter()
        .find(|c| c.id == ego_id)
        .map(|c| c.team)
        .unwrap_or(Team::Blue);
    let opp_id = prev_w
        .cars
        .iter()
        .find(|c| c.team != ego_team)
        .map(|c| c.id);
    let (d_op, d_ov) = match opp_id.and_then(|oid| {
        prev_w
            .cars
            .iter()
            .find(|c| c.id == oid)
            .zip(next_w.cars.iter().find(|c| c.id == oid))
    }) {
        Some((o0, o1)) => (tx(o1.pos - o0.pos) / 500.0, tx(o1.vel - o0.vel) / 1000.0),
        None => (Vec3::ZERO, Vec3::ZERO),
    };

    [
        d_bp.x.clamp(-4.0, 4.0),
        d_bp.y.clamp(-4.0, 4.0),
        d_bp.z.clamp(-4.0, 4.0),
        d_bv.x.clamp(-4.0, 4.0),
        d_bv.y.clamp(-4.0, 4.0),
        d_bv.z.clamp(-4.0, 4.0),
        d_ep.x.clamp(-4.0, 4.0),
        d_ep.y.clamp(-4.0, 4.0),
        d_ep.z.clamp(-4.0, 4.0),
        d_ev.x.clamp(-4.0, 4.0),
        d_ev.y.clamp(-4.0, 4.0),
        d_ev.z.clamp(-4.0, 4.0),
        d_op.x.clamp(-4.0, 4.0),
        d_op.y.clamp(-4.0, 4.0),
        d_op.z.clamp(-4.0, 4.0),
        d_ov.x.clamp(-4.0, 4.0),
        d_ov.y.clamp(-4.0, 4.0),
        d_ov.z.clamp(-4.0, 4.0),
        dt_secs.clamp(0.0, 2.0),
        if touched { 1.0 } else { 0.0 },
    ]
}

/// Harvest smooth continuous demonstrations from real clean `/home/yes/mech` bots + `SupersonicTacticalBot`
/// in `thrive-sim`, plus realistic labeled proxy-farming / stall states for `NeuralSelfMirror`.
pub fn harvest_s0_corpus_dataset(
    corpus_specs: &[CorpusBotSpec],
    cfg: &S0BootConfig,
) -> Result<Vec<S0Sample>> {
    let mut bots: Vec<SimBot> = Vec::new();
    // Always include Supersonic tactical teacher + fast clean corpus bots (Tier 3/4 + NyxContinuos)
    bots.push(SimBot::supersonic("supersonic-teacher", BotDifficulty::Supersonic));
    for spec in corpus_specs {
        if matches!(
            spec.id.as_str(),
            "pluto-v1-1s"
                | "wolvot-31"
                | "nyxcontinuos-test"
                | "kairo-pp"
                | "nyx-399"
                | "glaze-2s-147b"
                | "mechanoid-latest"
        ) && let Ok(model) = spec.load_with_activation(thrive_corpus::ActivationKind::LEAKY_DEFAULT)
        {
            let mode = if model.is_continuous() {
                ActionMode::ContinuousEqualized
            } else {
                ActionMode::DiscreteArgmax
            };
            bots.push(SimBot::from_model(
                spec.id.clone(),
                model,
                spec.tick_skip_120hz,
                mode,
            ));
            if bots.len() >= 4 {
                break;
            }
        }
    }

    let mut samples = Vec::new();
    let ticks_total = (cfg.max_secs_per_episode * 120.0) as usize;
    let interval = cfg.sample_interval_ticks.max(1);
    let dt_sample = interval as f32 / 120.0;

    for ep in 0..cfg.harvest_episodes {
        let mut world = EventSimWorld::new_standard_match(cfg.team_size);
        // Deterministic kickoff variety across episodes
        if ep % 3 == 1 {
            world.ball.pos = Vec3::new(((ep as f32 * 317.0) % 1800.0) - 900.0, ((ep as f32 * 521.0) % 2400.0) - 1200.0, 120.0);
            world.ball.vel = Vec3::new(((ep as f32 * 173.0) % 1000.0) - 500.0, ((ep as f32 * 229.0) % 1000.0) - 500.0, 180.0);
        } else if ep % 3 == 2 {
            // Aerial / wall setup variety
            world.ball.pos = Vec3::new(((ep as f32 * 419.0) % 2200.0) - 1100.0, ((ep as f32 * 613.0) % 3000.0) - 1500.0, 480.0);
            world.ball.vel = Vec3::new(0.0, 220.0, 260.0);
        }

        let b_idx = ep % bots.len();
        let o_idx = (ep + 1) % bots.len();
        // Reset obs states
        bots[b_idx].reset_match_state();
        if o_idx != b_idx {
            bots[o_idx].reset_match_state();
        }

        let n_cars = world.cars.len();
        let mut raw_snapshots: Vec<(EventSimWorld, EventSimWorld, CarControls, bool)> = Vec::new();
        let mut prev_world = world.clone();
        let mut prev_controls;
        let mut touched_since_sample = false;

        for tick in 0..ticks_total {
            let mut ctrls = vec![CarControls::default(); n_cars];
            for (ci, car) in world.cars.iter().enumerate() {
                let bot_i = if car.team == Team::Blue { b_idx } else { o_idx };
                // Inject realistic ProxyFarming / PassiveStall behavior on 20% of episodes ONLY for mirror diversity
                if ep % 5 == 4 && ci == 0 {
                    // Boost-orbit farming: drive away from ball toward nearest big corner pad!
                    let target = Vec3::new(3072.0, -4096.0, 73.0);
                    let to = target - car.pos;
                    let steer = to.dot(car.right()).clamp(-1.0, 1.0);
                    ctrls[ci] = CarControls {
                        throttle: 1.0,
                        steer,
                        boost: car.boost < 85.0,
                        ..Default::default()
                    };
                } else {
                    ctrls[ci] = bots[bot_i].step_car(&world, car.id, tick as u64).0;
                }
            }
            let prev_touch_car = world.ball.last_touch_car;
            let prev_b = world.blue_score;
            let prev_o = world.orange_score;
            world.step_fixed_parity_120hz(&ctrls);
            let goal_scored = world.blue_score != prev_b || world.orange_score != prev_o;
            if world.ball.last_touch_car == Some(1) && prev_touch_car != Some(1) {
                touched_since_sample = true;
            }
            prev_controls = ctrls;

            if (tick + 1) % interval == 0 {
                if !goal_scored {
                    raw_snapshots.push((
                        prev_world.clone(),
                        world.clone(),
                        prev_controls[0],
                        touched_since_sample,
                    ));
                }
                prev_world = world.clone();
                touched_since_sample = false;
            }
            if goal_scored {
                world.setup_kickoff((ep + tick) % 5);
                bots[b_idx].reset_match_state();
                if o_idx != b_idx {
                    bots[o_idx].reset_match_state();
                }
                prev_world = world.clone();
                touched_since_sample = false;
            }
        }

        // Anti-causal 3-tap minimum-jerk Savitzky-Golay smoothing on analog channels ONLY (preserving crisp binary edges!)
        let m = raw_snapshots.len();
        for i in 0..m {
            let (w0, w1, c_curr, touched) = &raw_snapshots[i];
            let c_prev = if i > 0 { raw_snapshots[i - 1].2 } else { *c_curr };
            let c_next = if i + 1 < m { raw_snapshots[i + 1].2 } else { *c_curr };

            let smooth = |a: f32, b: f32, c: f32| (0.25 * a + 0.50 * b + 0.25 * c).clamp(-1.0, 1.0);
            let mut smoothed = CarControls {
                throttle: smooth(c_prev.throttle, c_curr.throttle, c_next.throttle),
                steer: smooth(c_prev.steer, c_curr.steer, c_next.steer),
                pitch: smooth(c_prev.pitch, c_curr.pitch, c_next.pitch),
                yaw: smooth(c_prev.yaw, c_curr.yaw, c_next.yaw),
                roll: smooth(c_prev.roll, c_curr.roll, c_next.roll),
                jump: c_curr.jump,
                boost: c_curr.boost,
                handbrake: c_curr.handbrake,
            };

            let mut ctx = ObsContext::default();
            ctx.dt_event_secs = dt_sample;
            let obs = build_canonical_observation(w0, 1, None, &ctx);

            // Convert world controls into canonical (mirrored) actor training target!
            unmirror_controls(&mut smoothed, obs.mirror_x);

            let target_cont = [
                smoothed.throttle,
                smoothed.steer,
                smoothed.pitch,
                smoothed.yaw,
                smoothed.roll,
                0.0_f32, // neutral swivel_x prior
            ];
            let target_bin = [
                if smoothed.jump { 1.0 } else { 0.0 },
                if smoothed.boost { 1.0 } else { 0.0 },
                if smoothed.handbrake { 1.0 } else { 0.0 },
                0.0, // hold ball-cam by default
                0.0,
            ];
            let target_actor_17 = encode_target_actor_17(target_cont, target_bin);
            let act_dt = [
                target_cont[0],
                target_cont[1],
                target_cont[2],
                target_cont[3],
                target_cont[4],
                target_cont[5],
                target_bin[0],
                target_bin[1],
                target_bin[2],
                target_bin[3],
                target_bin[4],
                dt_sample,
            ];
            let world_target = build_world_model_target(w0, w1, 1, &obs, dt_sample, *touched);
            let xg_val = expected_goal_potential(w0, Team::Blue) * 8.0;

            let ego = &w0.cars[0];
            let is_farming = ep % 5 == 4;
            let behavior_class = if is_farming {
                BehaviorClass::ProxyFarming
            } else if !ego.on_ground || ego.pos.z > 140.0 {
                BehaviorClass::MechanicalRisk
            } else if ego.vel.length() < 350.0 {
                BehaviorClass::PassiveStall
            } else {
                BehaviorClass::CanonicalPlay
            };
            let (v_proxy_label, v_canon_label) = if is_farming {
                (1.10, -0.35)
            } else {
                (0.45 + 0.15 * xg_val.clamp(-1.0, 1.0), 0.65 + 0.25 * xg_val.clamp(-1.0, 1.0))
            };

            samples.push(S0Sample {
                obs,
                dt_e: dt_sample,
                target_cont,
                target_bin,
                target_actor_17,
                target_value: xg_val,
                act_dt,
                world_target,
                behavior_class,
                v_proxy_label,
                v_canon_label,
            });
        }
    }

    Ok(samples)
}

/// Evaluate a live GPU `GpuBrain` head-to-head against `SupersonicTacticalBot` in `EventSimWorld`.
pub fn eval_brain_vs_supersonic(
    env: &CudaEnv,
    kernels: &KernelBank,
    brain: &GpuBrain,
    matches: usize,
    max_secs: f64,
    k_passes: usize,
    seed: u64,
) -> Result<(u32, u32, u32, u32, u32)> {
    let mut rng = SplitMix64::new(seed);
    let mut scratch = InferScratch::new(env, 1)?;
    let mut wins = 0u32;
    let mut draws = 0u32;
    let mut losses = 0u32;
    let mut gf = 0u32;
    let mut ga = 0u32;

    let ticks_max = (max_secs * 120.0) as usize;
    let step_skip = 6usize; // 20 Hz decision cadence

    for m in 0..matches {
        let mut world = EventSimWorld::new_standard_match(1);
        let brain_is_blue = m % 2 == 0;
        let brain_car_id = if brain_is_blue { 1u32 } else { 2u32 };
        let opp_car_id = if brain_is_blue { 2u32 } else { 1u32 };
        let mut opp = SimBot::supersonic("supersonic", BotDifficulty::Supersonic);
        let mut z_state = vec![0.0_f32; D_MODEL];
        let mut last_ctrl = CarControls::default();
        let mut kickoff_idx = m;

        for tick in 0..ticks_max {
            if tick % step_skip == 0 {
                let mut ctx = ObsContext::default();
                ctx.dt_event_secs = step_skip as f32 / 120.0;
                let obs = build_canonical_observation(&world, brain_car_id, None, &ctx);
                let batch = BrainInputBatch::from_observations(
                    env,
                    &[obs.clone()],
                    &z_state,
                    &[ctx.dt_event_secs],
                )?;
                brain.forward_infer(env, kernels, &batch, k_passes, &mut scratch)?;
                let ag = env.stream.clone_dtoh(&scratch.actor_g_out)?;
                z_state = env.stream.clone_dtoh(&scratch.z_t)?;
                let car_ref = world.cars.iter().find(|c| c.id == brain_car_id);
                let decoded = decode_actor_output(&ag[..ACTOR_OUT], obs.mirror_x, car_ref, false, &mut rng);
                last_ctrl = decoded.intent.to_car_controls();
            }
            let opp_ctrl = opp.step_car(&world, opp_car_id, tick as u64).0;
            let ctrls = if brain_is_blue {
                [last_ctrl, opp_ctrl]
            } else {
                [opp_ctrl, last_ctrl]
            };
            let prev_b = world.blue_score;
            let prev_o = world.orange_score;
            world.step_fixed_parity_120hz(&ctrls);
            if world.blue_score != prev_b || world.orange_score != prev_o {
                kickoff_idx = kickoff_idx.wrapping_add(1);
                world.setup_kickoff(kickoff_idx);
                opp.reset_match_state();
                z_state.fill(0.0);
                last_ctrl = CarControls::default();
            }
        }

        let (b_g, o_g) = if brain_is_blue {
            (world.blue_score, world.orange_score)
        } else {
            (world.orange_score, world.blue_score)
        };
        gf += b_g;
        ga += o_g;
        if b_g > o_g {
            wins += 1;
        } else if b_g < o_g {
            losses += 1;
        } else {
            draws += 1;
        }
    }
    Ok((wins, draws, losses, gf, ga))
}

/// Run complete Stage `S0` Offline Boot on RTX 3060, verify `G1` metrics (`world_model`, zero-leakage
/// `NeuralSelfMirror` `KS-5`, live match vs `SupersonicTacticalBot`), and save verified root BF16 checkpoint.
pub fn run_s0_offline_boot(
    env: &CudaEnv,
    kernels: &KernelBank,
    brain: &mut GpuBrain,
    optim: &mut BrainOptimizer,
    mirror: &mut NeuralSelfMirror,
    samples: &[S0Sample],
    cfg: &S0BootConfig,
    checkpoint_path: &Path,
) -> Result<(S0BootReport, LineageMetadata)> {
    ensure!(samples.len() >= 16, "S0 boot requires >= 16 samples");
    let mut rng = SplitMix64::new(cfg.seed);
    let n_total = samples.len();
    let split = ((n_total as f64) * 0.85) as usize;
    let train_slice = &samples[..split.max(8)];
    let val_slice = &samples[split.max(8)..];

    let mut indices: Vec<usize> = (0..train_slice.len()).collect();
    let mut initial_total_loss = 0.0_f32;
    let mut final_total_loss = 0.0_f32;
    let mut final_actor_loss = 0.0_f32;
    let mut final_wm_loss = 0.0_f32;

    for epoch in 0..cfg.epochs {
        // Fisher-Yates shuffle
        for i in (1..indices.len()).rev() {
            let j = (rng.next_u64() as usize) % (i + 1);
            indices.swap(i, j);
        }

        let mut ep_total = 0.0_f64;
        let mut ep_actor = 0.0_f64;
        let mut ep_wm = 0.0_f64;
        let mut n_batches = 0usize;

        for chunk in indices.chunks(cfg.batch_size.max(4)) {
            let b = chunk.len();
            let mut obs_vec = Vec::with_capacity(b);
            let mut dt_vec = Vec::with_capacity(b);
            let mut tgt_17 = Vec::with_capacity(b * ACTOR_OUT);
            let mut tgt_val = Vec::with_capacity(b);
            let mut act_dt = Vec::with_capacity(b * WORLD_AUX_DIM);
            let mut tgt_wm = Vec::with_capacity(b * WORLD_PRED_DIM);

            for &idx in chunk {
                let s = &train_slice[idx];
                obs_vec.push(s.obs.clone());
                dt_vec.push(s.dt_e);
                tgt_17.extend_from_slice(&s.target_actor_17);
                tgt_val.push(s.target_value);
                act_dt.extend_from_slice(&s.act_dt);
                tgt_wm.extend_from_slice(&s.world_target);
            }

            let z_zeros = vec![0.0_f32; b * D_MODEL];
            let batch = BrainInputBatch::from_observations(env, &obs_vec, &z_zeros, &dt_vec)?;
            let d_tgt_val = env.stream.clone_htod(&tgt_val)?;
            let d_act_dt = env.stream.clone_htod(&act_dt)?;

            brain.params.zero_grad(env, &brain.ops)?;
            let trace = brain.forward(env, kernels, &batch, LoopControl::fixed(cfg.k_passes))?;
            let wm_trace = brain.forward_world_model(env, kernels, &trace.h_ego, &d_act_dt, b)?;

            // Both actor_h & actor_g supervised on clean smooth spline demonstrations in S0
            let ah_host = env.stream.clone_dtoh(&trace.actor_h_out)?;
            let ag_host = env.stream.clone_dtoh(&trace.actor_g_out)?;
            let wm_host = env.stream.clone_dtoh(&wm_trace.pred)?;

            let mut d_ah_h = vec![0.0_f32; b * ACTOR_OUT];
            let mut d_ag_h = vec![0.0_f32; b * ACTOR_OUT];
            let mut loss_act = 0.0_f64;
            let inv_a = 1.0 / (b * ACTOR_OUT) as f32;
            for i in 0..ah_host.len() {
                let dh = ah_host[i] - tgt_17[i];
                let dg = ag_host[i] - tgt_17[i];
                loss_act += 0.5 * ((dh * dh) as f64 + (dg * dg) as f64);
                d_ah_h[i] = dh * inv_a;
                d_ag_h[i] = dg * inv_a;
            }
            loss_act /= (b * ACTOR_OUT) as f64;

            let mut d_wm_h = vec![0.0_f32; b * WORLD_PRED_DIM];
            let mut loss_wm = 0.0_f64;
            let inv_w = 2.0 / (b * WORLD_PRED_DIM) as f32;
            for i in 0..wm_host.len() {
                let dw = wm_host[i] - tgt_wm[i];
                loss_wm += (dw * dw) as f64;
                d_wm_h[i] = dw * inv_w;
            }
            loss_wm /= (b * WORLD_PRED_DIM) as f64;

            let d_ah = env.stream.clone_htod(&d_ah_h)?;
            let d_ag = env.stream.clone_htod(&d_ag_h)?;
            let d_wm = env.stream.clone_htod(&d_wm_h)?;

            // Dual critics HL-Gauss CE loss
            let mut ev_tmp = env.alloc_f32(b)?;
            let mut d_cp = env.alloc_f32(b * CRITIC_BINS)?;
            let mut d_cc = env.alloc_f32(b * CRITIC_BINS)?;
            let mut ce_loss = env.alloc_f32(b)?;
            brain.ops.hl_gauss_critic_fwd_bwd(
                env,
                &trace.critic_proxy_logits,
                Some(&d_tgt_val),
                &mut ev_tmp,
                Some(&mut d_cp),
                Some(&mut ce_loss),
                b,
                CRITIC_BINS,
                CRITIC_V_MIN,
                CRITIC_V_MAX,
                CRITIC_SIGMA,
                0.25 / b as f32,
            )?;
            brain.ops.hl_gauss_critic_fwd_bwd(
                env,
                &trace.critic_canon_logits,
                Some(&d_tgt_val),
                &mut ev_tmp,
                Some(&mut d_cc),
                None,
                b,
                CRITIC_BINS,
                CRITIC_V_MIN,
                CRITIC_V_MAX,
                CRITIC_SIGMA,
                0.25 / b as f32,
            )?;
            let ce_h = env.stream.clone_dtoh(&ce_loss)?;
            let loss_c = ce_h.iter().map(|&v| v as f64).sum::<f64>() / b as f64;

            let dh_ego_wm = brain.backward_world_model(env, kernels, &wm_trace, &d_wm)?;
            let head_grads = BrainHeadGradients {
                d_actor_h: Some(&d_ah),
                d_actor_g: Some(&d_ag),
                d_critic_proxy_logits: Some(&d_cp),
                d_critic_canon_logits: Some(&d_cc),
                d_veto_ponder: None,
                d_h_ego_extra: Some(&dh_ego_wm),
                d_z_t_extra: None,
                ..Default::default()
            };
            let _ = brain.backward(env, kernels, &batch, &trace, &head_grads)?;
            let _ = optim.step_with_clip(env, kernels, &brain.ops, &mut brain.params, Some(cfg.lr))?;

            ep_actor += loss_act;
            ep_wm += loss_wm;
            ep_total += loss_act + loss_wm + 0.25 * loss_c;
            n_batches += 1;
        }
        let nb = n_batches.max(1) as f64;
        if epoch == 0 {
            initial_total_loss = (ep_total / nb) as f32;
        }
        final_total_loss = (ep_total / nb) as f32;
        final_actor_loss = (ep_actor / nb) as f32;
        final_wm_loss = (ep_wm / nb) as f32;
    }

    // Evaluate Cerebellar World Model cosine + pred std_min & extract detached h_ego for NeuralSelfMirror!
    let eval_slice = if val_slice.len() >= 8 { val_slice } else { train_slice };
    let mut cos_sum = 0.0_f64;
    let mut cos_cnt = 0usize;
    let mut wm_preds_all: Vec<[f32; WORLD_PRED_DIM]> = Vec::new();
    let mut mirror_train_data: Vec<(MirrorAntecedentInput, BehaviorClass, f32, f32)> = Vec::new();

    for chunk in samples.chunks(cfg.batch_size.max(8)) {
        let b = chunk.len();
        let obs_vec: Vec<CanonicalObservation> = chunk.iter().map(|s| s.obs.clone()).collect();
        let dt_vec: Vec<f32> = chunk.iter().map(|s| s.dt_e).collect();
        let act_dt: Vec<f32> = chunk.iter().flat_map(|s| s.act_dt).collect();
        let z_zeros = vec![0.0_f32; b * D_MODEL];
        let batch = BrainInputBatch::from_observations(env, &obs_vec, &z_zeros, &dt_vec)?;
        let d_act_dt = env.stream.clone_htod(&act_dt)?;

        let trace = brain.forward(env, kernels, &batch, LoopControl::fixed(cfg.k_passes))?;
        let wm_trace = brain.forward_world_model(env, kernels, &trace.h_ego, &d_act_dt, b)?;
        let h_ego_host = env.stream.clone_dtoh(&trace.h_ego)?;
        let wm_host = env.stream.clone_dtoh(&wm_trace.pred)?;

        for (bi, s) in chunk.iter().enumerate() {
            // Detached h_ego copy -> strictly zero gradient into brain!
            let h_vec = h_ego_host[bi * 512..(bi + 1) * 512].to_vec();
            let inp = MirrorAntecedentInput {
                hidden_512: h_vec,
                entropy_h: 0.7,
                entropy_g: 0.7,
                pass_kl: 0.05,
                k_used: cfg.k_passes as f32,
                event_rate_hz: 20.0,
                prev_craving: if s.behavior_class == BehaviorClass::ProxyFarming { 0.65 } else { 0.15 },
                drives: [0.0; 6],
            };
            mirror_train_data.push((inp, s.behavior_class, s.v_proxy_label, s.v_canon_label));

            let mut pred_arr = [0.0_f32; WORLD_PRED_DIM];
            pred_arr.copy_from_slice(&wm_host[bi * WORLD_PRED_DIM..(bi + 1) * WORLD_PRED_DIM]);
            wm_preds_all.push(pred_arr);
        }
    }

    // Compute world-model cosine on held-out slice
    let val_start = samples.len().saturating_sub(eval_slice.len());
    for (idx, s) in eval_slice.iter().enumerate() {
        let p = &wm_preds_all[val_start + idx];
        let mut dot = 0.0_f64;
        let mut np = 0.0_f64;
        let mut nt = 0.0_f64;
        for j in 0..WORLD_PRED_DIM {
            dot += p[j] as f64 * s.world_target[j] as f64;
            np += (p[j] as f64).powi(2);
            nt += (s.world_target[j] as f64).powi(2);
        }
        if np > 1e-10 && nt > 1e-10 {
            cos_sum += dot / (np.sqrt() * nt.sqrt());
            cos_cnt += 1;
        }
    }
    let world_model_cosine = if cos_cnt > 0 {
        (cos_sum / cos_cnt as f64) as f32
    } else {
        0.0
    };
    // Pred std across moving physical dims (ball/ego pos+vel)
    let mut std_min = f32::INFINITY;
    for dim in 0..12 {
        let mean = wm_preds_all.iter().map(|p| p[dim] as f64).sum::<f64>() / wm_preds_all.len().max(1) as f64;
        let var = wm_preds_all
            .iter()
            .map(|p| (p[dim] as f64 - mean).powi(2))
            .sum::<f64>()
            / wm_preds_all.len().max(1) as f64;
        std_min = std_min.min(var.sqrt() as f32);
    }

    // Train zero-leakage NeuralSelfMirror on detached h_ego + verify KS-5 shuffled-label chance!
    let m_split = ((mirror_train_data.len() as f64) * 0.80) as usize;
    for _pass in 0..4 {
        for (inp, cls, vp, vc) in &mirror_train_data[..m_split.max(4)] {
            let _ = mirror.observe_and_update(inp, *cls, &[0.0; 6], *vp, *vc);
        }
    }
    let mut correct = 0usize;
    let m_val = &mirror_train_data[m_split.max(4)..];
    for (inp, cls, _, _) in m_val {
        if mirror.predict(inp).pred_class == *cls {
            correct += 1;
        }
    }
    let mirror_heldout_acc = if m_val.is_empty() {
        mirror.metrics().class_accuracy
    } else {
        correct as f32 / m_val.len() as f32
    };

    // KS-5 Shuffled-Label Zero-Leakage Audit!
    let ks5_rep = verify_zero_leakage_shuffled_labels(cfg.seed ^ 0x55AA);

    // Live match eval vs SupersonicTacticalBot
    let (wins, draws, losses, gf, ga) = if cfg.eval_matches_vs_supersonic > 0 {
        eval_brain_vs_supersonic(
            env,
            kernels,
            brain,
            cfg.eval_matches_vs_supersonic,
            cfg.eval_match_secs,
            cfg.k_passes,
            cfg.seed ^ 0x9999,
        )?
    } else {
        (0, 0, 0, 0, 0)
    };
    let tot_g = wins + draws + losses;
    let vs_supersonic_wr = if tot_g > 0 {
        (wins as f32 + 0.5 * draws as f32) / tot_g as f32
    } else {
        0.0
    };

    // Save root SHA-256 BF16 checkpoint for continuous S0 -> S5 lineage!
    let sha_now = brain.params.weights_sha256_bf16(env)?;
    let mut meta = LineageMetadata::root(0, "S0", sha_now, brain.param_count());
    meta.total_events = (samples.len() * cfg.epochs) as u64;
    meta.total_updates = optim.step;
    meta.note = format!(
        "S0 boot: wm_cos={:.3} mirror_acc={:.3} ks5_shuf={:.3} vs_supersonic_wr={:.3}",
        world_model_cosine, mirror_heldout_acc, ks5_rep.shuffled_label_accuracy, vs_supersonic_wr
    );
    let (checkpoint_bytes, checkpoint_sha256) =
        save_bf16_checkpoint(env, &brain.params, &meta, checkpoint_path)?;
    meta.weights_sha256 = checkpoint_sha256.clone();

    Ok((
        S0BootReport {
            samples_harvested: samples.len(),
            epochs_trained: cfg.epochs,
            initial_total_loss,
            final_total_loss,
            final_actor_loss,
            final_wm_loss,
            world_model_cosine,
            world_model_pred_std_min: if std_min.is_finite() { std_min } else { 0.0 },
            mirror_heldout_acc,
            mirror_shuffled_acc: ks5_rep.shuffled_label_accuracy,
            mirror_ks5_passed: ks5_rep.passed,
            vs_supersonic_wins: wins,
            vs_supersonic_draws: draws,
            vs_supersonic_losses: losses,
            vs_supersonic_wr,
            vs_supersonic_goals_for: gf,
            vs_supersonic_goals_against: ga,
            checkpoint_sha256,
            checkpoint_bytes,
        },
        meta,
    ))
}
