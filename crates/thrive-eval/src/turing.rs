//! Rocket League Gaming Turing Test (`T3`, `KS-9`, `A7`):
//! - Kinematic biomechanical verification of `Profile::elite()` vs mandatory negative controls
//!   `Profile::machine()` AND robotic corpus bots (`requv7-apex`, `glaze-2s-147b`).
//! - Domain-matched 12-D temporal kinematic + camera discriminator comparing simulated policies
//!   against **real decoded human `.replay` clips** (`ReplicatedHumanClip`), NEVER self-vs-self!
//!   Simulated 120 Hz traces are quantized to `1/128` UE3 byte steps and downsampled to the
//!   human clips' replicated cadence (`sample_hz`, ~10 Hz) over matched clip duration so the
//!   discriminator measures driving behavior rather than recording rate.
//! - Corpus bosses whose camera state is not simulated are scored strictly on the input-only
//!   11-D feature subset (excluding `cam_toggles`).
//! - **Fail-closed strict band ONLY (zero relaxed thresholds!):**
//!   - `has_verified_human_reference == true` AND `verified_human_clip_count >= 20`
//!   - `matches_per_profile >= 20` AND full-match `match_secs >= 300.0`
//!   - `elite AUROC ∈ [0.45, 0.58]` AND `KS-9` kinematic pass
//!   - `machine AUROC >= 0.98` AND `!machine_kinematic.ks9_passed`
//!   - `corpus_boss AUROC >= 0.98` (input-only features)
//!   - `elo_retention_ratio >= 0.90` on full matches (`machine_match_wr > 0`).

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
const SIM_SAMPLE_HZ: f64 = 120.0;
const CAM_TOGGLE_FEAT_IDX: usize = 9;
const ALL_FEATURES: [bool; FEAT_DIM] = [true; FEAT_DIM];
const INPUT_ONLY_FEATURES: [bool; FEAT_DIM] = [
    true, true, true, true, true, true, true, true, true, false, true, true,
];
const _: () = assert!(!INPUT_ONLY_FEATURES[CAM_TOGGLE_FEAT_IDX]);

/// Frozen strict `T3` graduation thresholds (`Spec 05 §5`, `Axiom A7`).
pub const STRICT_ELITE_AUROC_LO: f32 = 0.45;
pub const STRICT_ELITE_AUROC_HI: f32 = 0.58;
pub const STRICT_NEG_AUROC_MIN: f32 = 0.98;
pub const STRICT_MIN_MATCHES: usize = 20;
pub const STRICT_FULL_MATCH_SECS: f64 = 300.0;
pub const STRICT_MIN_ELO_RETENTION: f32 = 0.90;

/// Plain-data replicated human control/camera track decoded from a Rocket League `.replay` file.
/// Accepted directly so `thrive-eval` remains decoupled from `thrive-interop`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ReplicatedHumanClip {
    pub steer: Vec<f32>,
    pub throttle: Vec<f32>,
    pub handbrake: Vec<bool>,
    pub boost: Vec<bool>,
    pub jump: Vec<bool>,
    pub ball_cam: Vec<bool>,
    pub behind_view: Vec<bool>,
    pub sample_hz: f32,
    pub is_verified_ssl_rlcs: bool,
    pub source_label: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TuringEvalReport {
    pub elite_kinematic: MotorTuringMetrics,
    pub machine_kinematic: MotorTuringMetrics,
    /// Domain-matched `elite` vs human reference held-out ROC AUROC (`0.0` when unavailable; always finite).
    pub elite_discriminator_auroc: f32,
    /// Domain-matched `machine` vs human reference held-out ROC AUROC (`0.0` when unavailable; always finite).
    pub machine_discriminator_auroc: f32,
    /// Input-only (no `cam_toggles`) corpus boss vs human reference held-out ROC AUROC (`0.0` when unavailable).
    pub corpus_boss_discriminator_auroc: f32,
    pub elite_match_wr: f32,
    pub machine_match_wr: f32,
    pub elo_retention_ratio: f32,
    pub elo_retention_passed: bool,
    pub has_verified_human_reference: bool,
    pub human_reference_status: String,
    pub human_clip_count: usize,
    pub verified_human_clip_count: usize,
    pub reference_sample_hz: f32,
    pub matches_per_profile: usize,
    pub match_secs: f64,
    pub ks9_elite_passed: bool,
    pub machine_control_rejected: bool,
    pub corpus_boss_rejected: bool,
    pub t3_automated_passed: bool,
}

struct ProjectedTrace {
    steer: Vec<f64>,
    throttle: Vec<f64>,
    boost: Vec<f64>,
    ball_cam: Vec<bool>,
}

/// Quantize a normalized analog control `[-1, 1]` to exact UE3 `.replay` `u8` (`1/128`) step size.
#[inline]
fn quantize_replay_byte(v: f64) -> f64 {
    if !v.is_finite() {
        return 0.0;
    }
    let byte = (v.clamp(-1.0, 1.0) * 128.0 + 128.0).round().clamp(0.0, 255.0);
    (byte - 128.0) / 128.0
}

/// Project an analog/binary control trace from `src_hz` to `target_hz` with `1/128` byte quantization.
fn project_trace_to_hz(
    steer_src: &[f64],
    throt_src: &[f64],
    boost_src: &[f64],
    ball_cam_src: &[bool],
    src_hz: f64,
    target_hz: f64,
) -> ProjectedTrace {
    let n_src = steer_src.len().min(throt_src.len());
    if n_src == 0 {
        return ProjectedTrace {
            steer: Vec::new(),
            throttle: Vec::new(),
            boost: Vec::new(),
            ball_cam: Vec::new(),
        };
    }
    let s_hz = src_hz.clamp(1.0, SIM_SAMPLE_HZ);
    let t_hz = target_hz.clamp(1.0, s_hz);
    let dur_s = n_src as f64 / s_hz;
    let n_dst = if (s_hz - t_hz).abs() <= 0.05 * t_hz {
        n_src
    } else {
        ((dur_s * t_hz).floor() as usize).max(1)
    };
    let mut steer = Vec::with_capacity(n_dst);
    let mut throttle = Vec::with_capacity(n_dst);
    let mut boost = Vec::with_capacity(n_dst);
    let has_cam = ball_cam_src.len() >= n_src;
    let mut ball_cam = if has_cam {
        Vec::with_capacity(n_dst)
    } else {
        Vec::new()
    };
    for k in 0..n_dst {
        let idx = if n_dst == n_src {
            k
        } else {
            (((k as f64) * s_hz / t_hz).floor() as usize).min(n_src - 1)
        };
        steer.push(quantize_replay_byte(steer_src[idx]));
        throttle.push(quantize_replay_byte(throt_src[idx]));
        let b = if idx < boost_src.len() && boost_src[idx] > 0.5 {
            1.0
        } else {
            0.0
        };
        boost.push(b);
        if has_cam {
            ball_cam.push(ball_cam_src[idx]);
        }
    }
    ProjectedTrace {
        steer,
        throttle,
        boost,
        ball_cam,
    }
}

fn count_bool_edges(series: &[bool]) -> usize {
    series.windows(2).filter(|w| w[0] != w[1]).count()
}

fn median_f64(values: &[f64]) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    let mut s = values.to_vec();
    s.sort_by(f64::total_cmp);
    let mid = s.len() / 2;
    if s.len() & 1 == 1 {
        s[mid]
    } else {
        0.5 * (s[mid - 1] + s[mid])
    }
}

/// Extract a 12-D temporal biomechanical + camera feature vector from a control trace sampled at `sample_hz`.
/// For `sample_hz < 60 Hz` (e.g. `~10 Hz` replicated `.replay` tracks), DFT frequency bands stay
/// strictly below the Nyquist frequency `0.5 * sample_hz` to prevent aliasing.
pub fn extract_clip_features_12d_at_hz(
    steer_trace: &[f64],
    throttle_trace: &[f64],
    boost_trace: &[f64],
    cam_toggles: usize,
    sample_hz: f64,
) -> [f64; FEAT_DIM] {
    let n = steer_trace.len();
    if n < 2 {
        return [0.0; FEAT_DIM];
    }
    let hz = sample_hz.clamp(1.0, SIM_SAMPLE_HZ);
    let secs = (n as f64 / hz).max(1e-3);
    let accel_scale = hz * hz;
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
            let a = (steer_trace[i] - 2.0 * steer_trace[i - 1] + steer_trace[i - 2]).abs()
                * accel_scale;
            max_accel = max_accel.max(a);
            sum_jerk_sq += a * a;
        }
    }

    // Measure flick rise-to-peak symmetry on local stick reversals (window scaled to cadence)
    let win = ((hz * (10.0 / SIM_SAMPLE_HZ)).round() as usize).clamp(2, 10);
    let mut i = 2usize;
    while i + win < n {
        let v0 = (steer_trace[i] - steer_trace[i - 1]).abs();
        if v0 > 0.03 {
            let mut peak_k = 0usize;
            let mut peak_v = v0;
            for k in 1..=win {
                let vk = (steer_trace[i + k] - steer_trace[i + k - 1]).abs();
                if vk > peak_v {
                    peak_v = vk;
                    peak_k = k;
                }
            }
            flick_sym_sum += peak_k as f64 / win as f64;
            flick_cnt += 1;
            i += win;
        } else {
            i += 1;
        }
    }

    let (tremor_band, low_band, high_band) = if hz >= 60.0 {
        (
            dft_power(steer_trace, 9.0, hz)
                + dft_power(steer_trace, 10.0, hz)
                + dft_power(steer_trace, 11.0, hz),
            dft_power(steer_trace, 1.5, hz) + 1e-12,
            dft_power(steer_trace, 30.0, hz) + 1e-12,
        )
    } else {
        let nyq = 0.5 * hz;
        (
            dft_power(steer_trace, 0.45 * nyq, hz)
                + dft_power(steer_trace, 0.55 * nyq, hz)
                + dft_power(steer_trace, 0.65 * nyq, hz),
            dft_power(steer_trace, (0.15 * nyq).max(0.15), hz) + 1e-12,
            dft_power(steer_trace, 0.85 * nyq, hz) + 1e-12,
        )
    };
    let n_throt = throttle_trace.len().min(n).max(1);
    let mean_throt = throttle_trace.iter().take(n_throt).sum::<f64>() / n_throt as f64;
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

/// Extract a 12-D temporal biomechanical + camera feature vector from a 120 Hz control trace.
pub fn extract_clip_features_12d(
    steer_trace: &[f64],
    throttle_trace: &[f64],
    boost_trace: &[f64],
    cam_toggles: usize,
) -> [f64; FEAT_DIM] {
    extract_clip_features_12d_at_hz(
        steer_trace,
        throttle_trace,
        boost_trace,
        cam_toggles,
        SIM_SAMPLE_HZ,
    )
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
/// `bot_clips` (1) using stratified K-fold cross-validation over the selected `feature_mask`.
fn fit_eval_discriminator_cv(
    human_clips: &[[f64; FEAT_DIM]],
    bot_clips: &[[f64; FEAT_DIM]],
    feature_mask: &[bool; FEAT_DIM],
) -> f32 {
    let n = human_clips.len().min(bot_clips.len());
    if n < 2 {
        return 0.0;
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
                if feature_mask[j] {
                    mean[j] += x[j] / n_tr;
                }
            }
        }
        for x in &all_tr {
            for j in 0..FEAT_DIM {
                if feature_mask[j] {
                    std[j] += (x[j] - mean[j]).powi(2) / n_tr;
                }
            }
        }
        for (j, s) in std.iter_mut().enumerate() {
            *s = if feature_mask[j] {
                s.sqrt().max(1e-4)
            } else {
                1.0
            };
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
                    if feature_mask[j] {
                        z += w[j] * ((x[j] - mean[j]) / std[j]);
                    }
                }
                let p = 1.0 / (1.0 + (-z.clamp(-20.0, 20.0)).exp());
                let err = (p - y) / n_tr;
                gb += err;
                for j in 0..FEAT_DIM {
                    if feature_mask[j] {
                        gw[j] += err * ((x[j] - mean[j]) / std[j]);
                    }
                }
            }
            b -= lr * gb;
            for j in 0..FEAT_DIM {
                if feature_mask[j] {
                    w[j] -= lr * (gw[j] + l2 * w[j]);
                }
            }
        }

        let score = |x: &[f64; FEAT_DIM]| -> f64 {
            let mut z = b;
            for j in 0..FEAT_DIM {
                if feature_mask[j] {
                    z += w[j] * ((x[j] - mean[j]) / std[j]);
                }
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
    let auroc = compute_roc_auroc(&pos_all, &neg_all);
    if auroc.is_finite() { auroc } else { 0.0 }
}

fn slice_projected_features(trace: &ProjectedTrace, common_len: usize, hz: f64) -> [f64; FEAT_DIM] {
    let avail = trace.steer.len().min(trace.throttle.len());
    let len = avail.min(common_len);
    if len < 2 {
        return [0.0; FEAT_DIM];
    }
    let first_active = (0..avail)
        .find(|&i| trace.steer[i].abs() > 0.0 || trace.throttle[i].abs() > 0.0)
        .unwrap_or(0);
    let start = first_active.min(avail - len);
    let end = start + len;
    let boost_slice = if trace.boost.len() >= end {
        &trace.boost[start..end]
    } else {
        &[]
    };
    let cam_toggles = if trace.ball_cam.len() >= end {
        count_bool_edges(&trace.ball_cam[start..end])
    } else {
        0
    };
    extract_clip_features_12d_at_hz(
        &trace.steer[start..end],
        &trace.throttle[start..end],
        boost_slice,
        cam_toggles,
        hz,
    )
}

/// Collect robotic 120 Hz kinematic traces from calibrated corpus bots (e.g. `requv7-apex`,
/// `glaze-2s-147b`), projected into the exact `.replay` byte quantization and cadence domain.
fn collect_corpus_boss_traces(
    bosses: &[(&str, &CorpusModel, u8)],
    n_clips: usize,
    ticks_per_match: usize,
    target_hz: f64,
    seed: u64,
) -> Vec<ProjectedTrace> {
    let mut traces = Vec::with_capacity(n_clips);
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
            let prev_b = world.blue_score;
            let prev_o = world.orange_score;
            world.step_fixed_parity_120hz(&[ec, oc]);
            if world.blue_score != prev_b || world.orange_score != prev_o {
                let ko = (seed as usize + m + (world.blue_score + world.orange_score) as usize) % 5;
                world.setup_kickoff(ko);
                bot.reset_match_state();
                opp.reset_match_state();
            }
        }
        traces.push(project_trace_to_hz(
            &steer_tr,
            &throt_tr,
            &boost_tr,
            &[],
            SIM_SAMPLE_HZ,
            target_hz,
        ));
    }
    traces
}

/// Run the honest, fail-closed `T3` Rocket League Gaming Turing Audit on a live GPU `GpuBrain`
/// against externally supplied decoded human `.replay` tracks (`human_clips`).
///
/// - **Zero self-vs-self comparisons:** if `human_clips` is empty, reports
///   `human_reference_status = "BLOCKED_NO_HUMAN_REPLAYS"`, finite `0.0` AUROCs,
///   `has_verified_human_reference = false`, and `t3_automated_passed = false`.
/// - If non-empty unverified clips (`is_verified_ssl_rlcs == false`) are supplied, computes and
///   reports domain-matched AUROCs honestly with `human_reference_status = "UNVERIFIED_RANK_REPLAYS"`
///   (or `"UNVERIFIED_RANK_REPLAYS_INSUFFICIENT_CLIPS"` for `< 2` clips) and forces
///   `t3_automated_passed = false`.
/// - Strict band ONLY (never relaxed):
///   `elite_discriminator_auroc ∈ [0.45, 0.58]`, `machine_discriminator_auroc >= 0.98`,
///   `corpus_boss_discriminator_auroc >= 0.98` (input-only features, excluding `cam_toggles`),
///   `matches_per_profile >= 20`, `verified_human_clip_count >= 20`, `match_secs >= 300.0`,
///   `elo_retention_ratio >= 0.90`, `elite_kinematic.ks9_passed`, `!machine_kinematic.ks9_passed`.
#[allow(clippy::too_many_arguments)]
pub fn run_strict_t3_turing_audit_with_replays(
    env: &CudaEnv,
    kernels: &KernelBank,
    brain: &GpuBrain,
    corpus_bosses: &[(&str, &CorpusModel, u8)],
    k_passes: usize,
    matches_per_profile: usize,
    match_secs: f64,
    seed: u64,
    human_clips: &[ReplicatedHumanClip],
) -> Result<TuringEvalReport> {
    let elite_kinematic = evaluate_kinematic_turing(MotorProfile::elite(), seed ^ 0xE117);
    let machine_kinematic = evaluate_kinematic_turing(MotorProfile::machine(), seed ^ 0xA11C);

    let usable_clips: Vec<&ReplicatedHumanClip> = human_clips
        .iter()
        .filter(|c| {
            c.steer.len() >= 4
                && c.throttle.len() >= 4
                && c.sample_hz.is_finite()
                && c.sample_hz > 0.0
        })
        .collect();
    let verified_clips: Vec<&ReplicatedHumanClip> = usable_clips
        .iter()
        .copied()
        .filter(|c| c.is_verified_ssl_rlcs)
        .collect();
    let human_clip_count = usable_clips.len();
    let verified_human_clip_count = verified_clips.len();
    let has_verified_human_reference = verified_human_clip_count > 0;

    let active_human: &[&ReplicatedHumanClip] = if has_verified_human_reference {
        &verified_clips
    } else {
        &usable_clips
    };

    let (human_reference_status, has_evaluable_human_clips) = if usable_clips.is_empty() {
        ("BLOCKED_NO_HUMAN_REPLAYS".to_string(), false)
    } else if !has_verified_human_reference {
        if usable_clips.len() >= 2 {
            ("UNVERIFIED_RANK_REPLAYS".to_string(), true)
        } else {
            ("UNVERIFIED_RANK_REPLAYS_INSUFFICIENT_CLIPS".to_string(), false)
        }
    } else if verified_human_clip_count < STRICT_MIN_MATCHES {
        (
            format!(
                "INSUFFICIENT_VERIFIED_SSL_RLCS_REPLAYS ({verified_human_clip_count}/{STRICT_MIN_MATCHES})"
            ),
            verified_human_clip_count >= 2,
        )
    } else {
        (
            format!("VERIFIED_SSL_RLCS_REPLAYS ({verified_human_clip_count})"),
            true,
        )
    };

    let ref_hz = if active_human.is_empty() {
        0.0_f64
    } else {
        let hzs: Vec<f64> = active_human
            .iter()
            .map(|c| (c.sample_hz as f64).clamp(1.0, SIM_SAMPLE_HZ))
            .collect();
        median_f64(&hzs)
    };
    let proj_hz = if ref_hz > 0.0 { ref_hz } else { SIM_SAMPLE_HZ };

    let mut scratch = InferScratch::new(env, 1)?;
    let ticks_per_match = ((match_secs.max(0.1)) * SIM_SAMPLE_HZ) as usize;
    let n_matches = matches_per_profile.max(2);

    let mut collect_profile =
        |use_elite: bool, base_seed: u64| -> Result<(Vec<ProjectedTrace>, f32)> {
            let mut traces = Vec::with_capacity(n_matches);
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
                let mut ball_cam_tr = Vec::with_capacity(ticks_per_match);

                for tick in 0..ticks_per_match {
                    if tick % 8 == 0 {
                        let dt = 8.0 / SIM_SAMPLE_HZ;
                        let pv = vision.observe(&world, 1, cam_in, dt);
                        let mut ctx = ObsContext::default();
                        ctx.dt_event_secs = dt as f32;
                        ctx.prev_motor_spline = motor.prev_motor_spline_features();
                        ctx.camera_triplet = pv.camera_triplet;
                        let obs = build_canonical_observation(&world, 1, Some(&pv), &ctx);
                        let batch = BrainInputBatch::from_observations(
                            env,
                            &[obs.clone()],
                            &z,
                            &[dt as f32],
                        )?;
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
                        motor.sample_controls(world.time, 1.0 / SIM_SAMPLE_HZ, &car)
                    } else {
                        last_ctrl
                    };
                    let oc = opp.step_car(&world, 2, tick as u64).0;
                    steer_tr.push(ec.steer as f64);
                    throt_tr.push(ec.throttle as f64);
                    boost_tr.push(if ec.boost { 1.0 } else { 0.0 });
                    ball_cam_tr.push(vision.camera.ball_cam_blend >= 0.5);
                    let prev_b = world.blue_score;
                    let prev_o = world.orange_score;
                    world.step_fixed_parity_120hz(&[ec, oc]);
                    if world.blue_score != prev_b || world.orange_score != prev_o {
                        let ko = (m
                            + (base_seed as usize)
                            + (world.blue_score + world.orange_score) as usize)
                            % 5;
                        world.setup_kickoff(ko);
                        opp.reset_match_state();
                        z.fill(0.0);
                        last_ctrl = CarControls::default();
                    }
                }
                traces.push(project_trace_to_hz(
                    &steer_tr,
                    &throt_tr,
                    &boost_tr,
                    &ball_cam_tr,
                    SIM_SAMPLE_HZ,
                    proj_hz,
                ));
                score_sum += if world.blue_score > world.orange_score {
                    1.0
                } else if world.blue_score == world.orange_score {
                    0.5
                } else {
                    0.0
                };
            }
            Ok((traces, score_sum / n_matches as f32))
        };

    let (elite_traces, elite_match_wr) = collect_profile(true, seed ^ 0x3333_4444)?;
    let (machine_traces, machine_match_wr) = collect_profile(false, seed ^ 0x5555_6666)?;

    let (elite_discriminator_auroc, machine_discriminator_auroc, corpus_boss_discriminator_auroc) =
        if has_evaluable_human_clips {
            let boss_traces = collect_corpus_boss_traces(
                corpus_bosses,
                n_matches,
                ticks_per_match,
                ref_hz,
                seed ^ 0x7777_8888,
            );
            let human_traces: Vec<ProjectedTrace> = active_human
                .iter()
                .map(|c| {
                    let st: Vec<f64> = c.steer.iter().map(|&v| v as f64).collect();
                    let th: Vec<f64> = c.throttle.iter().map(|&v| v as f64).collect();
                    let bs: Vec<f64> = c
                        .boost
                        .iter()
                        .map(|&b| if b { 1.0 } else { 0.0 })
                        .collect();
                    project_trace_to_hz(&st, &th, &bs, &c.ball_cam, c.sample_hz as f64, ref_hz)
                })
                .collect();

            let min_human_len = human_traces
                .iter()
                .map(|t| t.steer.len())
                .min()
                .unwrap_or(0);
            let min_sim_len = elite_traces
                .iter()
                .chain(machine_traces.iter())
                .chain(boss_traces.iter())
                .map(|t| t.steer.len())
                .min()
                .unwrap_or(0);
            let common_len = min_human_len.min(min_sim_len);

            if common_len < 4 {
                (0.0, 0.0, 0.0)
            } else {
                let human_has_cam = human_traces.iter().all(|t| t.ball_cam.len() >= common_len);
                let agent_mask = if human_has_cam {
                    &ALL_FEATURES
                } else {
                    &INPUT_ONLY_FEATURES
                };

                let human_feats: Vec<[f64; FEAT_DIM]> = human_traces
                    .iter()
                    .map(|t| slice_projected_features(t, common_len, ref_hz))
                    .collect();
                let elite_feats: Vec<[f64; FEAT_DIM]> = elite_traces
                    .iter()
                    .map(|t| slice_projected_features(t, common_len, ref_hz))
                    .collect();
                let machine_feats: Vec<[f64; FEAT_DIM]> = machine_traces
                    .iter()
                    .map(|t| slice_projected_features(t, common_len, ref_hz))
                    .collect();
                let boss_feats: Vec<[f64; FEAT_DIM]> = boss_traces
                    .iter()
                    .map(|t| slice_projected_features(t, common_len, ref_hz))
                    .collect();

                let e_auc = fit_eval_discriminator_cv(&human_feats, &elite_feats, agent_mask);
                let m_auc = fit_eval_discriminator_cv(&human_feats, &machine_feats, agent_mask);
                // Corpus bosses have no simulated camera -> MUST score on input-only features!
                let b_auc =
                    fit_eval_discriminator_cv(&human_feats, &boss_feats, &INPUT_ONLY_FEATURES);
                (e_auc, m_auc, b_auc)
            }
        } else {
            (0.0, 0.0, 0.0)
        };

    // Fail closed when machine reference winrate is zero (never report 1.0 on 0/0 losses!).
    let elo_retention_ratio = if machine_match_wr > 1e-4 {
        (elite_match_wr / machine_match_wr).clamp(0.0, 2.0)
    } else {
        0.0
    };
    let elo_retention_passed = matches_per_profile >= STRICT_MIN_MATCHES
        && match_secs >= STRICT_FULL_MATCH_SECS
        && machine_match_wr > 1e-4
        && elo_retention_ratio >= STRICT_MIN_ELO_RETENTION;

    // Strict band ONLY — never pass on relaxed thresholds or unverified/missing human replays!
    let ks9_elite_passed = has_verified_human_reference
        && elite_kinematic.ks9_passed
        && (STRICT_ELITE_AUROC_LO..=STRICT_ELITE_AUROC_HI).contains(&elite_discriminator_auroc);
    let machine_control_rejected = has_evaluable_human_clips
        && !machine_kinematic.ks9_passed
        && machine_discriminator_auroc >= STRICT_NEG_AUROC_MIN;
    let corpus_boss_rejected =
        has_evaluable_human_clips && corpus_boss_discriminator_auroc >= STRICT_NEG_AUROC_MIN;
    let t3_automated_passed = has_verified_human_reference
        && verified_human_clip_count >= STRICT_MIN_MATCHES
        && matches_per_profile >= STRICT_MIN_MATCHES
        && ks9_elite_passed
        && machine_control_rejected
        && corpus_boss_rejected
        && elo_retention_passed;

    Ok(TuringEvalReport {
        elite_kinematic,
        machine_kinematic,
        elite_discriminator_auroc,
        machine_discriminator_auroc,
        corpus_boss_discriminator_auroc,
        elite_match_wr,
        machine_match_wr,
        elo_retention_ratio,
        elo_retention_passed,
        has_verified_human_reference,
        human_reference_status,
        human_clip_count,
        verified_human_clip_count,
        reference_sample_hz: ref_hz as f32,
        matches_per_profile,
        match_secs,
        ks9_elite_passed,
        machine_control_rejected,
        corpus_boss_rejected,
        t3_automated_passed,
    })
}

/// Existing call-site wrapper passing no human `.replay` clips (`&[]`); fails closed honestly with
/// `BLOCKED_NO_HUMAN_REPLAYS` until callers pass verified SSL/RLCS clips via
/// [`run_strict_t3_turing_audit_with_replays`]. `_strict_graduation` is ignored (strict band only).
#[allow(clippy::too_many_arguments)]
pub fn run_strict_t3_turing_audit(
    env: &CudaEnv,
    kernels: &KernelBank,
    brain: &GpuBrain,
    corpus_bosses: &[(&str, &CorpusModel, u8)],
    k_passes: usize,
    matches_per_profile: usize,
    match_secs: f64,
    _strict_graduation: bool,
    seed: u64,
) -> Result<TuringEvalReport> {
    run_strict_t3_turing_audit_with_replays(
        env,
        kernels,
        brain,
        corpus_bosses,
        k_passes,
        matches_per_profile,
        match_secs,
        seed,
        &[],
    )
}

/// Convenience wrapper matching existing call sites (`matches_per_profile`, `match_secs`).
/// Always enforces strict band and fails closed without verified human `.replay` clips.
pub fn run_turing_benchmark(
    env: &CudaEnv,
    kernels: &KernelBank,
    brain: &GpuBrain,
    k_passes: usize,
    matches_per_profile: usize,
    match_secs: f64,
    seed: u64,
) -> Result<TuringEvalReport> {
    run_strict_t3_turing_audit_with_replays(
        env,
        kernels,
        brain,
        &[],
        k_passes,
        matches_per_profile,
        match_secs,
        seed,
        &[],
    )
}
