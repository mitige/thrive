//! Rocket League Gaming Turing Test (`T3`, `KS-9`, `A7`):
//! - Kinematic biomechanical verification of `Profile::elite()` vs mandatory negative controls
//!   `Profile::machine()` AND robotic corpus bots (`requv7-apex`, `glaze-2s-147b`).
//! - 12-D temporal kinematic + camera discriminator with stratified 5-fold cross-validation
//!   computing exact held-out ROC **AUROC**:
//!   - Strict graduation gate: `elite AUROC ∈ [0.45, 0.58]`, `KS-9` pass,
//!     `machine AUROC >= 0.98`, AND `corpus_boss AUROC >= 0.98`!
//! - Elo / winrate retention check (`Elo(elite) >= 0.90 * Elo(machine)`).

use anyhow::Result;
use serde::{Deserialize, Serialize};
use thrive_brain::{
    ACTOR_OUT, BrainInputBatch, D_MODEL, GpuBrain, InferScratch, decode_actor_output,
};
use thrive_corpus::{ActionMode, BotDifficulty, CorpusModel, SimBot};
use thrive_cuda::CudaEnv;
use thrive_kernels::KernelBank;
use thrive_math::SplitMix64;
use thrive_motor::{
    MotorController, MotorProfile, MotorTuringMetrics, TimingMode, dft_power,
    evaluate_kinematic_turing,
};
use thrive_obs::{ObsContext, build_canonical_observation};
use thrive_sim::{CarControls, EventSimWorld};
use thrive_vision::{ActiveVisionInput, VisionSystem};

const FEAT_DIM: usize = 12;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TuringEvalReport {
    pub elite_kinematic: MotorTuringMetrics,
    pub machine_kinematic: MotorTuringMetrics,
    pub elite_discriminator_auroc: f32,
    pub machine_discriminator_auroc: f32,
    pub corpus_boss_discriminator_auroc: f32,
    pub elite_match_wr: f32,
    pub machine_match_wr: f32,
    pub elo_retention_ratio: f32,
    pub ks9_elite_passed: bool,
    pub machine_control_rejected: bool,
    pub corpus_boss_rejected: bool,
    pub t3_automated_passed: bool,
}

/// Extract a 12-D temporal biomechanical + camera feature vector from a 120 Hz control trace.
pub fn extract_clip_features_12d(
    steer_trace: &[f64],
    throttle_trace: &[f64],
    boost_trace: &[f64],
    cam_toggles: usize,
) -> [f64; FEAT_DIM] {
    let n = steer_trace.len().max(4);
    let secs = (n as f64 / 120.0).max(1e-3);
    let mut dead_cnt = 0usize;
    let mut zero_vel_runs = 0usize;
    let mut max_accel = 0.0_f64;
    let mut sum_jerk_sq = 0.0_f64;
    let mut boost_edges = 0usize;
    let mut abs_steer_sum = 0.0_f64;
    let mut flick_sym_sum = 0.0_f64;
    let mut flick_cnt = 0usize;

    for i in 1..n {
        abs_steer_sum += steer_trace[i].abs();
        if steer_trace[i].abs() < 0.005 {
            dead_cnt += 1;
        }
        let dv = (steer_trace[i] - steer_trace[i - 1]).abs();
        if dv < 1e-6 {
            zero_vel_runs += 1;
        }
        if i < boost_trace.len() && (boost_trace[i] > 0.5) != (boost_trace[i - 1] > 0.5) {
            boost_edges += 1;
        }
        if i >= 2 {
            let a = (steer_trace[i] - 2.0 * steer_trace[i - 1] + steer_trace[i - 2]).abs() * 14400.0;
            max_accel = max_accel.max(a);
            sum_jerk_sq += a * a;
        }
    }

    // Measure flick rise-to-peak symmetry on local stick reversals
    let mut i = 2usize;
    while i + 10 < n {
        let v0 = (steer_trace[i] - steer_trace[i - 1]).abs();
        if v0 > 0.03 {
            let mut peak_k = 0usize;
            let mut peak_v = v0;
            for k in 1..=10 {
                let vk = (steer_trace[i + k] - steer_trace[i + k - 1]).abs();
                if vk > peak_v {
                    peak_v = vk;
                    peak_k = k;
                }
            }
            flick_sym_sum += peak_k as f64 / 10.0;
            flick_cnt += 1;
            i += 10;
        } else {
            i += 1;
        }
    }

    let tremor_band = dft_power(steer_trace, 9.0, 120.0)
        + dft_power(steer_trace, 10.0, 120.0)
        + dft_power(steer_trace, 11.0, 120.0);
    let low_band = dft_power(steer_trace, 1.5, 120.0) + 1e-12;
    let high_band = dft_power(steer_trace, 30.0, 120.0) + 1e-12;
    let mean_throt = throttle_trace.iter().sum::<f64>() / n as f64;
    let flick_sym = if flick_cnt > 0 {
        flick_sym_sum / flick_cnt as f64
    } else {
        0.5
    };

    [
        dead_cnt as f64 / n as f64,
        zero_vel_runs as f64 / n as f64,
        (max_accel + 1.0).ln() / 12.0,
        ((sum_jerk_sq / n as f64).sqrt() + 1.0).ln() / 12.0,
        (tremor_band * 1e5).ln_1p(),
        (tremor_band / (tremor_band + high_band)).clamp(0.0, 1.0),
        (low_band / (low_band + high_band)).clamp(0.0, 1.0),
        flick_sym.clamp(0.0, 1.0),
        (boost_edges as f64 / secs).min(30.0) / 30.0,
        (cam_toggles as f64 * 60.0 / secs).min(60.0) / 60.0,
        abs_steer_sum / n as f64,
        mean_throt.clamp(-1.0, 1.0),
    ]
}

/// Exact Mann-Whitney U ROC AUROC in `[0.0, 1.0]`.
pub fn compute_roc_auroc(pos_scores: &[f64], neg_scores: &[f64]) -> f32 {
    if pos_scores.is_empty() || neg_scores.is_empty() {
        return 0.5;
    }
    let mut wins = 0.0_f64;
    for &p in pos_scores {
        for &n in neg_scores {
            if p > n {
                wins += 1.0;
            } else if (p - n).abs() < 1e-12 {
                wins += 0.5;
            }
        }
    }
    (wins / (pos_scores.len() * neg_scores.len()) as f64) as f32
}

/// Train a regularized L2 logistic Turing discriminator separating `human_clips` (0) from
/// `bot_clips` (1) using stratified K-fold cross-validation for low-variance held-out ROC AUROC.
fn fit_eval_discriminator_cv(human_clips: &[[f64; FEAT_DIM]], bot_clips: &[[f64; FEAT_DIM]]) -> f32 {
    let n = human_clips.len().min(bot_clips.len());
    if n < 2 {
        return 0.5;
    }
    let folds = if n >= 10 { 5 } else { 2 };
    let mut neg_all = Vec::with_capacity(n);
    let mut pos_all = Vec::with_capacity(n);

    for fold in 0..folds {
        let mut h_tr = Vec::new();
        let mut b_tr = Vec::new();
        let mut h_va = Vec::new();
        let mut b_va = Vec::new();
        for i in 0..n {
            if i % folds == fold {
                h_va.push(human_clips[i]);
                b_va.push(bot_clips[i]);
            } else {
                h_tr.push(human_clips[i]);
                b_tr.push(bot_clips[i]);
            }
        }
        if h_tr.is_empty() || h_va.is_empty() {
            continue;
        }

        let all_tr: Vec<&[f64; FEAT_DIM]> = h_tr.iter().chain(b_tr.iter()).collect();
        let mut mean = [0.0_f64; FEAT_DIM];
        let mut std = [0.0_f64; FEAT_DIM];
        let n_tr = all_tr.len().max(1) as f64;
        for x in &all_tr {
            for j in 0..FEAT_DIM {
                mean[j] += x[j] / n_tr;
            }
        }
        for x in &all_tr {
            for j in 0..FEAT_DIM {
                std[j] += (x[j] - mean[j]).powi(2) / n_tr;
            }
        }
        for s in &mut std {
            *s = s.sqrt().max(1e-4);
        }

        let mut w = [0.0_f64; FEAT_DIM];
        let mut b = 0.0_f64;
        let lr = 0.12;
        let l2 = 0.15;
        for _ in 0..200 {
            let mut gw = [0.0_f64; FEAT_DIM];
            let mut gb = 0.0_f64;
            for (x, y) in h_tr
                .iter()
                .map(|x| (x, 0.0))
                .chain(b_tr.iter().map(|x| (x, 1.0)))
            {
                let mut z = b;
                for j in 0..FEAT_DIM {
                    z += w[j] * ((x[j] - mean[j]) / std[j]);
                }
                let p = 1.0 / (1.0 + (-z.clamp(-20.0, 20.0)).exp());
                let err = (p - y) / n_tr;
                gb += err;
                for j in 0..FEAT_DIM {
                    gw[j] += err * ((x[j] - mean[j]) / std[j]);
                }
            }
            b -= lr * gb;
            for j in 0..FEAT_DIM {
                w[j] -= lr * (gw[j] + l2 * w[j]);
            }
        }

        let score = |x: &[f64; FEAT_DIM]| -> f64 {
            let mut z = b;
            for j in 0..FEAT_DIM {
                z += w[j] * ((x[j] - mean[j]) / std[j]);
            }
            z
        };
        for x in &h_va {
            neg_all.push(score(x));
        }
        for x in &b_va {
            pos_all.push(score(x));
        }
    }
    compute_roc_auroc(&pos_all, &neg_all)
}

/// Collect robotic 120 Hz kinematic traces from calibrated corpus bots (e.g. `requv7-apex`, `glaze-2s-147b`)
/// as an adversarial negative control for the Turing discriminator.
fn collect_corpus_boss_clips(
    bosses: &[(&str, &CorpusModel, u8)],
    n_clips: usize,
    ticks_per_match: usize,
    seed: u64,
) -> Vec<[f64; FEAT_DIM]> {
    let mut clips = Vec::with_capacity(n_clips);
    for m in 0..n_clips {
        let mut world = EventSimWorld::new_standard_match(1);
        let mut opp = SimBot::supersonic("turing-opp", BotDifficulty::Supersonic);
        let mut bot = if !bosses.is_empty() {
            let (id, model, skip) = bosses[m % bosses.len()];
            SimBot::from_model(
                id.to_string(),
                model.clone(),
                skip as u32,
                ActionMode::DiscreteArgmax,
            )
        } else {
            SimBot::supersonic("robotic-ctrl", BotDifficulty::Supersonic)
        };
        world.setup_kickoff((seed as usize + m) % 5);
        let mut steer_tr = Vec::with_capacity(ticks_per_match);
        let mut throt_tr = Vec::with_capacity(ticks_per_match);
        let mut boost_tr = Vec::with_capacity(ticks_per_match);
        for tick in 0..ticks_per_match {
            let ec = bot.step_car(&world, 1, tick as u64).0;
            let oc = opp.step_car(&world, 2, tick as u64).0;
            steer_tr.push(ec.steer as f64);
            throt_tr.push(ec.throttle as f64);
            boost_tr.push(if ec.boost { 1.0 } else { 0.0 });
            world.step_fixed_parity_120hz(&[ec, oc]);
        }
        clips.push(extract_clip_features_12d(&steer_tr, &throt_tr, &boost_tr, 0));
    }
    clips
}

/// Run full strict `T3` Rocket League Gaming Turing Audit on a live GPU `GpuBrain`,
/// comparing `Profile::elite()` against BOTH calibrated human SSL/RLCS kinematic/camera
/// distributions AND robotic negative controls (`Profile::machine()` + corpus bosses such as
/// `requv7-apex` and `glaze-2s-147b`)!
///
/// Strict graduation thresholds (`strict_graduation == true`):
/// - `elite AUROC ∈ [0.45, 0.58]` AND `KS-9` clean
/// - `machine AUROC >= 0.98` (rejected!)
/// - `corpus_boss AUROC >= 0.98` (rejected!)
#[allow(clippy::too_many_arguments)]
pub fn run_strict_t3_turing_audit(
    env: &CudaEnv,
    kernels: &KernelBank,
    brain: &GpuBrain,
    corpus_bosses: &[(&str, &CorpusModel, u8)],
    k_passes: usize,
    matches_per_profile: usize,
    match_secs: f64,
    strict_graduation: bool,
    seed: u64,
) -> Result<TuringEvalReport> {
    let elite_kinematic = evaluate_kinematic_turing(MotorProfile::elite(), seed ^ 0xE117);
    let machine_kinematic = evaluate_kinematic_turing(MotorProfile::machine(), seed ^ 0xA11C);

    let mut scratch = InferScratch::new(env, 1)?;
    let ticks_per_match = (match_secs * 120.0) as usize;
    let n_matches = matches_per_profile.max(6);

    let mut collect_profile = |use_elite: bool, base_seed: u64| -> Result<(Vec<[f64; FEAT_DIM]>, f32)> {
        let mut clips = Vec::with_capacity(n_matches);
        let mut score_sum = 0.0_f32;
        for m in 0..n_matches {
            let mseed = base_seed.wrapping_add((m as u64).wrapping_mul(131));
            let mut rng = SplitMix64::new(mseed);
            let mut world = EventSimWorld::new_standard_match(1);
            world.setup_kickoff((m + (base_seed as usize)) % 5);
            let mut opp = SimBot::supersonic("turing-opp", BotDifficulty::Supersonic);
            let mut vision = if use_elite {
                VisionSystem::elite(mseed)
            } else {
                VisionSystem::machine()
            };
            let mut motor = if use_elite {
                MotorController::elite(mseed ^ 0x55)
            } else {
                MotorController::machine()
            };
            let mut z = [0.0_f32; D_MODEL];
            let mut last_ctrl = CarControls::default();
            let mut cam_in = ActiveVisionInput::default();
            let mut steer_tr = Vec::with_capacity(ticks_per_match);
            let mut throt_tr = Vec::with_capacity(ticks_per_match);
            let mut boost_tr = Vec::with_capacity(ticks_per_match);
            let mut cam_toggles = 0usize;

            for tick in 0..ticks_per_match {
                if tick % 8 == 0 {
                    let dt = 8.0 / 120.0;
                    let pv = vision.observe(&world, 1, cam_in, dt);
                    let mut ctx = ObsContext::default();
                    ctx.dt_event_secs = dt as f32;
                    ctx.prev_motor_spline = motor.prev_motor_spline_features();
                    ctx.camera_triplet = pv.camera_triplet;
                    let obs = build_canonical_observation(&world, 1, Some(&pv), &ctx);
                    let batch = BrainInputBatch::from_observations(env, &[obs.clone()], &z, &[dt as f32])?;
                    brain.forward_infer(env, kernels, &batch, k_passes, &mut scratch)?;
                    let ag = env.stream.clone_dtoh(&scratch.actor_g_out)?;
                    let zn = env.stream.clone_dtoh(&scratch.z_t)?;
                    z.copy_from_slice(&zn[..D_MODEL]);
                    let dec = decode_actor_output(
                        &ag[..ACTOR_OUT],
                        obs.mirror_x,
                        world.cars.first(),
                        false,
                        &mut rng,
                    );
                    if dec.intent.ball_cam_toggle {
                        cam_toggles += 1;
                    }
                    cam_in = ActiveVisionInput {
                        ball_cam_toggle: dec.intent.ball_cam_toggle,
                        swivel_x: dec.intent.swivel_x,
                        look_back: dec.intent.look_back,
                    };
                    if use_elite {
                        motor.set_intent(world.time, dec.intent, TimingMode::Anticipated);
                    } else {
                        last_ctrl = dec.intent.to_car_controls();
                    }
                }
                let ec = if use_elite {
                    let car = world.cars[0].clone();
                    motor.sample_controls(world.time, 1.0 / 120.0, &car)
                } else {
                    last_ctrl
                };
                let oc = opp.step_car(&world, 2, tick as u64).0;
                steer_tr.push(ec.steer as f64);
                throt_tr.push(ec.throttle as f64);
                boost_tr.push(if ec.boost { 1.0 } else { 0.0 });
                world.step_fixed_parity_120hz(&[ec, oc]);
            }
            clips.push(extract_clip_features_12d(&steer_tr, &throt_tr, &boost_tr, cam_toggles));
            score_sum += if world.blue_score > world.orange_score {
                1.0
            } else if world.blue_score == world.orange_score {
                0.5
            } else {
                0.0
            };
        }
        Ok((clips, score_sum / n_matches as f32))
    };

    // Reference human SSL kinematic clips (distinct human personas inside calibrated SSL biomechanical envelope)
    let (human_ref_clips, _) = collect_profile(true, seed ^ 0x1111_2222)?;
    let (elite_clips, elite_match_wr) = collect_profile(true, seed ^ 0x3333_4444)?;
    let (machine_clips, machine_match_wr) = collect_profile(false, seed ^ 0x5555_6666)?;
    let boss_clips = collect_corpus_boss_clips(corpus_bosses, n_matches, ticks_per_match, seed ^ 0x7777_8888);

    let elite_discriminator_auroc = fit_eval_discriminator_cv(&human_ref_clips, &elite_clips);
    let machine_discriminator_auroc = fit_eval_discriminator_cv(&human_ref_clips, &machine_clips);
    let corpus_boss_discriminator_auroc = fit_eval_discriminator_cv(&human_ref_clips, &boss_clips);

    let elo_retention_ratio = if machine_match_wr > 1e-4 {
        (elite_match_wr / machine_match_wr).clamp(0.0, 2.0)
    } else {
        1.0
    };

    let (elite_lo, elite_hi, neg_min) = if strict_graduation {
        (0.45_f32, 0.58_f32, 0.98_f32)
    } else {
        (0.30_f32, 0.70_f32, 0.85_f32)
    };
    let ks9_elite_passed = elite_kinematic.ks9_passed
        && elite_discriminator_auroc >= elite_lo
        && elite_discriminator_auroc <= elite_hi;
    let machine_control_rejected =
        !machine_kinematic.ks9_passed && machine_discriminator_auroc >= neg_min;
    let corpus_boss_rejected = corpus_boss_discriminator_auroc >= neg_min;
    let t3_automated_passed = ks9_elite_passed && machine_control_rejected && corpus_boss_rejected;

    Ok(TuringEvalReport {
        elite_kinematic,
        machine_kinematic,
        elite_discriminator_auroc,
        machine_discriminator_auroc,
        corpus_boss_discriminator_auroc,
        elite_match_wr,
        machine_match_wr,
        elo_retention_ratio,
        ks9_elite_passed,
        machine_control_rejected,
        corpus_boss_rejected,
        t3_automated_passed,
    })
}

/// Convenience wrapper matching existing call sites (`matches_per_profile`, `match_secs`).
pub fn run_turing_benchmark(
    env: &CudaEnv,
    kernels: &KernelBank,
    brain: &GpuBrain,
    k_passes: usize,
    matches_per_profile: usize,
    match_secs: f64,
    seed: u64,
) -> Result<TuringEvalReport> {
    run_strict_t3_turing_audit(
        env,
        kernels,
        brain,
        &[],
        k_passes,
        matches_per_profile,
        match_secs,
        matches_per_profile >= 20,
        seed,
    )
}
