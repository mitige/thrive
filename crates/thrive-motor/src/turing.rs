//! Automated Rocket League Kinematic Turing Verifier (`Spec 05 §5`, `KS-9`),
//! modeled directly on `faith/src/humanlike.rs`.
//!
//! Measures `tick_lock`, `dead_centre_frac`, `flick_peak_at`, `tremor_band_power_7_5_to_12_5_hz`,
//! `tremor_max_bin_share`, and `reaction_median_ms` for both `MotorProfile::elite()` and
//! `MotorProfile::machine()` (mandatory negative control).

use crate::action::HybridActionIntent;
use crate::controller::{MotorController, TimingMode};
use crate::profile::{MotorProfile, Persona, sample_reaction_time};
use serde::{Deserialize, Serialize};
use std::f64::consts::TAU;
use thrive_math::SplitMix64;

/// Hard `KS-9` upper bound on 99.9th-percentile stick acceleration (`units / s^2`)
/// during the 100 Hz smooth-tracking harness (`Profile::elite()` measures `~954 units/s^2`
/// across `0.08` deadzone transitions; discrete snaps and jitter bots exceed `2000–10000`).
pub const KS9_MAX_ACCEL_P99_9: f64 = 1500.0;

/// Comprehensive kinematic Turing report (`Spec 05 §5`, `KS-9`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MotorTuringMetrics {
    pub profile_label: String,
    /// Peak-phase speed divided by mean phase speed across 5 substeps per 50 ms tick.
    /// Target: `< 1.25` (`elite`), `>= 3.5` (`machine`).
    pub tick_lock: f64,
    /// Fraction of active tracking samples parked within `0.003` of exact target.
    /// Target: `< 0.01` (`elite`), `> 0.05` (`machine`).
    pub dead_centre_frac: f64,
    /// Number of ballistic flicks detected (`||Δu|| > 0.35`).
    pub flick_count: usize,
    /// Normalized time `[0, 1]` where stick speed peaks during ballistic flicks.
    /// Target: `∈ [0.30, 0.65]` (`elite`, Flash & Hogan bell), `< 0.15` (`machine`, step jump).
    pub flick_peak_at: f64,
    /// 99.9th percentile stick angular acceleration (`units / s^2`).
    /// Target: `∈ (0.0, KS9_MAX_ACCEL_P99_9)` (`elite` `~954`, discrete snaps `>= 10_000`).
    pub accel_p99_9: f64,
    /// Strongest DFT frequency in `4–20 Hz` (Hz). Target: `∈ [7.5, 12.5]` (`elite`).
    pub tremor_peak_hz: f64,
    /// Total DFT power across `4.0–20.0 Hz` (`0.25 Hz` bins). Target: `> 1e-8` (`elite`), `< 1e-10` (`machine`).
    pub tremor_total_power_4_to_20_hz: f64,
    /// Share of `4–20 Hz` DFT power inside `7.5–12.5 Hz` (`0.0` if total power `< 1e-20`).
    /// Target: `> 0.50` (`elite`), `< 1e-10` (`machine`).
    pub tremor_band_power_7_5_to_12_5_hz: f64,
    /// Largest single `0.25 Hz` bin share of the `7.5–12.5 Hz` band (non-sinusoidal check).
    /// Target: `< 0.70` (`elite`).
    pub tremor_max_bin_share: f64,
    /// Median visual-manual reaction time to unanticipated opponent fakes (milliseconds).
    /// Target: `105–160 ms` (`elite`), `< 30 ms` (`machine`).
    pub reaction_median_ms: f64,
    /// Minimum reaction time across sampled acquisitions (milliseconds). Target: `>= 100 ms` (`elite`).
    pub reaction_floor_ms: f64,
    /// Fisher skewness of reaction time distribution. Target: `> 0.30` (`elite`).
    pub reaction_skewness: f64,
    /// `true` iff ALL `Spec 05 §5` / `KS-9` human kinematic criteria pass simultaneously.
    pub ks9_passed: bool,
}

fn mean(values: &[f64]) -> f64 {
    values.iter().sum::<f64>() / values.len().max(1) as f64
}

fn std_dev(values: &[f64]) -> f64 {
    let m = mean(values);
    (values.iter().map(|v| (v - m).powi(2)).sum::<f64>() / values.len().max(1) as f64).sqrt()
}

fn skewness(values: &[f64]) -> f64 {
    let m = mean(values);
    let sd = std_dev(values);
    if sd <= 1e-12 {
        return 0.0;
    }
    values.iter().map(|v| ((v - m) / sd).powi(3)).sum::<f64>() / values.len() as f64
}

fn quantile(values: &[f64], q: f64) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    let mut sorted = values.to_vec();
    sorted.sort_by(f64::total_cmp);
    let idx = ((sorted.len() - 1) as f64 * q.clamp(0.0, 1.0)).round() as usize;
    sorted[idx]
}

/// Single DFT bin power at `hz` for uniformly sampled series at `sample_rate_hz` (`faith/src/humanlike.rs`).
pub fn dft_power(values: &[f64], hz: f64, sample_rate_hz: f64) -> f64 {
    let m = mean(values);
    let (mut re, mut im) = (0.0, 0.0);
    for (i, &v) in values.iter().enumerate() {
        let angle = TAU * hz * (i as f64) / sample_rate_hz;
        re += (v - m) * angle.cos();
        im += (v - m) * angle.sin();
    }
    let n = values.len().max(1) as f64;
    (re * re + im * im) / (n * n)
}

/// Evaluate all Rocket League kinematic Turing metrics for `profile` (`elite` vs `machine`).
pub fn evaluate_kinematic_turing(profile: MotorProfile, seed: u64) -> MotorTuringMetrics {
    let profile_label = if profile.is_machine() {
        "machine".to_string()
    } else if (profile.reaction_median - MotorProfile::elite().reaction_median).abs() < 1e-6 {
        "elite".to_string()
    } else {
        "custom".to_string()
    };

    // -----------------------------------------------------------------------
    // 1. Tick-lock, dead-centre, and acceleration harness (100 Hz motor vs 20 Hz ticks)
    // -----------------------------------------------------------------------
    const SUBSTEPS: usize = 5;
    let dt_track = 0.010_f64; // 100 Hz control sampling, 5 substeps per 50 ms tick
    let mut ctrl = MotorController::new(profile, seed ^ 0x1111_2222);
    let mut t = 0.0_f64;
    let mut steer_trace = Vec::with_capacity(2000);
    let mut pitch_trace = Vec::with_capacity(2000);
    let mut target_trace = Vec::with_capacity(2000);

    for tick in 0..400usize {
        // Smooth aerial/dribble target updated once per 50 ms game tick (max step <= 0.14)
        let phase_t = tick as f64 * 0.050;
        let tgt_steer = (0.48 * (1.7 * phase_t).sin() + 0.18 * (3.1 * phase_t).cos()).clamp(-0.9, 0.9);
        let tgt_pitch = (0.42 * (1.3 * phase_t + 0.7).cos() + 0.16 * (2.6 * phase_t).sin()).clamp(-0.9, 0.9);

        let intent = HybridActionIntent {
            throttle: 1.0,
            steer: tgt_steer as f32,
            pitch: tgt_pitch as f32,
            yaw: tgt_steer as f32,
            roll: 0.0,
            ..Default::default()
        };
        ctrl.set_intent(t, intent, TimingMode::Anticipated);

        for _sub in 0..SUBSTEPS {
            t += dt_track;
            let c = ctrl.step_unmasked(t, dt_track);
            if tick >= 20 {
                steer_trace.push(c.steer as f64);
                pitch_trace.push(c.pitch as f64);
                target_trace.push((tgt_steer, tgt_pitch));
            }
        }
    }

    let mut by_phase = [0.0_f64; SUBSTEPS];
    let mut speeds = Vec::with_capacity(steer_trace.len());
    for i in 1..steer_trace.len() {
        let ds = steer_trace[i] - steer_trace[i - 1];
        let dp = pitch_trace[i] - pitch_trace[i - 1];
        let spd = ds.hypot(dp) / dt_track;
        speeds.push(spd);
        // Sample `i` corresponds to substep `i % SUBSTEPS`; sample `i=0` is substep 0 (first after tick update)
        by_phase[i % SUBSTEPS] += spd;
    }
    let busiest = by_phase.iter().copied().fold(0.0_f64, f64::max);
    let tick_lock = busiest / mean(&by_phase).max(1e-12);

    let accels: Vec<f64> = speeds
        .windows(2)
        .map(|w| (w[1] - w[0]).abs() / dt_track)
        .collect();
    let accel_p99_9 = quantile(&accels, 0.999);

    let centred = steer_trace
        .iter()
        .zip(&pitch_trace)
        .zip(&target_trace)
        .filter(|((s, p), (ts, tp))| (**s - *ts).hypot(**p - *tp) < 0.003)
        .count();
    let dead_centre_frac = centred as f64 / steer_trace.len().max(1) as f64;

    // -----------------------------------------------------------------------
    // 2. Ballistic flick bell-curve peak test (`||du|| > 0.35`, 200 Hz sampling)
    // -----------------------------------------------------------------------
    let dt_flick = 0.005_f64; // 200 Hz -> 10-18 samples per 50-90 ms Fitts flick
    let mut flick_ctrl = MotorController::new(profile, seed ^ 0x3333_4444);
    let mut flick_rng = SplitMix64::new(seed ^ 0x5555_6666);
    let mut ft = 0.0_f64;
    let mut flick_peaks = Vec::new();
    let mut cur_sign = 1.0_f64;

    for _ in 0..32 {
        let amp = 0.55 + 0.35 * flick_rng.next_f64();
        let tgt = cur_sign * amp;
        cur_sign = -cur_sign;

        let intent = HybridActionIntent {
            throttle: 1.0,
            steer: tgt as f32,
            pitch: (tgt * 0.5) as f32,
            yaw: tgt as f32,
            ..Default::default()
        };
        // Capture stick position BEFORE set_intent so machine step jumps register cleanly at sample 0
        let mut prev_s = flick_ctrl.current_analog()[1] as f64;
        let mut prev_p = flick_ctrl.current_analog()[2] as f64;
        flick_ctrl.set_intent(ft, intent, TimingMode::Anticipated);

        // Record the 120 ms window following the ballistic target jump
        let mut win_speeds = Vec::with_capacity(24);
        for _ in 0..24 {
            ft += dt_flick;
            let c = flick_ctrl.step_unmasked(ft, dt_flick);
            let s = c.steer as f64;
            let p = c.pitch as f64;
            win_speeds.push((s - prev_s).hypot(p - prev_p) / dt_flick);
            prev_s = s;
            prev_p = p;
        }

        // Measure peak timing within the active movement segment (speed > 2.5 units/s)
        let active_start = win_speeds.iter().position(|&v| v > 2.5);
        let active_end = win_speeds.iter().rposition(|&v| v > 2.5);
        if let (Some(a), Some(b)) = (active_start, active_end) {
            let seg = &win_speeds[a..=b];
            let peak_v = seg.iter().copied().fold(0.0_f64, f64::max);
            let peak_idx = seg.iter().position(|&v| v == peak_v).unwrap_or(0);
            let norm_pos = if seg.len() <= 1 {
                0.0
            } else {
                peak_idx as f64 / (seg.len() - 1) as f64
            };
            flick_peaks.push(norm_pos);
        }
        // Rest 80 ms before next flick
        for _ in 0..16 {
            ft += dt_flick;
            let _ = flick_ctrl.step_unmasked(ft, dt_flick);
        }
    }
    let flick_count = flick_peaks.len();
    let flick_peak_at = if flick_peaks.is_empty() {
        0.0
    } else {
        mean(&flick_peaks)
    };

    // -----------------------------------------------------------------------
    // 3. Physiological tremor `7.5–12.5 Hz` DFT spectrum during steady stick hold
    // -----------------------------------------------------------------------
    let dt_tremor = 0.010_f64; // 100 Hz
    let mut tremor_ctrl = MotorController::new(profile, seed ^ 0x7777_8888);
    let hold_intent = HybridActionIntent {
        throttle: 0.75,
        steer: 0.42,
        pitch: -0.35,
        yaw: 0.42,
        roll: 0.25,
        ..Default::default()
    };
    tremor_ctrl.set_intent(0.0, hold_intent, TimingMode::Anticipated);
    let mut hold_t = 0.0_f64;
    // Settle for 2.0 s, then capture 20.0 s (2000 samples)
    for _ in 0..200 {
        hold_t += dt_tremor;
        let _ = tremor_ctrl.step_unmasked(hold_t, dt_tremor);
    }
    let mut hold_steer = Vec::with_capacity(2000);
    for _ in 0..2000 {
        hold_t += dt_tremor;
        let c = tremor_ctrl.step_unmasked(hold_t, dt_tremor);
        hold_steer.push(c.steer as f64);
    }

    let bins: Vec<(f64, f64)> = (16..=80)
        .map(|b| {
            let hz = b as f64 * 0.25;
            (hz, dft_power(&hold_steer, hz, 100.0))
        })
        .collect();
    let total_power: f64 = bins.iter().map(|&(_, p)| p).sum();
    let band_power: f64 = bins
        .iter()
        .filter(|&&(hz, _)| (7.5..=12.5).contains(&hz))
        .map(|&(_, p)| p)
        .sum();
    let (peak_hz, peak_bin_power) = bins
        .iter()
        .copied()
        .fold((0.0_f64, 0.0_f64), |a, b| if b.1 > a.1 { b } else { a });

    let (tremor_band_share, tremor_max_bin_share) = if total_power < 1e-20 {
        (0.0, 0.0)
    } else {
        (
            band_power / total_power,
            peak_bin_power / band_power.max(1e-30),
        )
    };

    // -----------------------------------------------------------------------
    // 4. Unanticipated opponent-fake reaction time distribution (20 sessions × 100 trials)
    // -----------------------------------------------------------------------
    let mut rt_samples_ms = Vec::with_capacity(2000);
    for s_idx in 0..20u64 {
        let p_seed = seed.wrapping_add(s_idx.wrapping_mul(0x9E37_79B9));
        let persona = Persona::draw(&profile, p_seed);
        let live = persona.apply(&profile, 2.0);
        let mut r_rng = SplitMix64::new(p_seed ^ 0xFEED_FACE);
        for _ in 0..100 {
            rt_samples_ms.push(sample_reaction_time(&live, &mut r_rng) * 1000.0);
        }
    }
    let reaction_floor_ms = quantile(&rt_samples_ms, 0.0);
    let reaction_median_ms = quantile(&rt_samples_ms, 0.5);
    let reaction_skewness = skewness(&rt_samples_ms);

    let ks9_passed = tick_lock < 1.25
        && dead_centre_frac < 0.01
        && flick_count >= 10
        && (0.30..=0.65).contains(&flick_peak_at)
        && accel_p99_9.is_finite()
        && accel_p99_9 > 0.0
        && accel_p99_9 < KS9_MAX_ACCEL_P99_9
        && total_power > 1e-8
        && (7.5..=12.5).contains(&peak_hz)
        && tremor_band_share > 0.50
        && tremor_max_bin_share < 0.70
        && (105.0..=160.0).contains(&reaction_median_ms)
        && reaction_floor_ms >= 100.0 - 1e-6
        && reaction_skewness > 0.30;

    MotorTuringMetrics {
        profile_label,
        tick_lock,
        dead_centre_frac,
        flick_count,
        flick_peak_at,
        accel_p99_9,
        tremor_peak_hz: peak_hz,
        tremor_total_power_4_to_20_hz: total_power,
        tremor_band_power_7_5_to_12_5_hz: tremor_band_share,
        tremor_max_bin_share,
        reaction_median_ms,
        reaction_floor_ms,
        reaction_skewness,
        ks9_passed,
    }
}
