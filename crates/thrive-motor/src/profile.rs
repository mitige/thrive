//! Unified `MotorProfile::elite()` / `MotorProfile::machine()`, `SplitMix64` `Persona`,
//! session `warmup(minutes)`, Flash & Hogan minimum-jerk, Fitts's law, and reaction-time sampling.
//!
//! Ported directly in philosophy and statistical guarantees from `faith/src/aim/human.rs` (`Spec 05 §3.1`).

use serde::{Deserialize, Serialize};
use thrive_math::SplitMix64;

/// Hard human visual-manual reaction floor (`100 ms`).
pub const REACTION_FLOOR_SECS: f64 = 0.100;

/// Fitts's law flick duration bounds (`[28 ms, 95 ms]`, `Spec 05 §3.2`).
pub const FLICK_DURATION_MIN_SECS: f64 = 0.028;
pub const FLICK_DURATION_MAX_SECS: f64 = 0.095;

/// Ballistic flick trigger threshold `||Δu|| > 0.35` (`Spec 05 §3.2`).
pub const FLICK_NORM_THRESHOLD: f64 = 0.35;

/// Neuromuscular muscle low-pass time constant bounds (`[14 ms, 22 ms]`, default `17 ms`).
pub const MUSCLE_TAU_DEFAULT_SECS: f64 = 0.017;
pub const MUSCLE_TAU_MIN_SECS: f64 = 0.014;
pub const MUSCLE_TAU_MAX_SECS: f64 = 0.022;

/// Harris & Wolpert (1998) signal-dependent OU motor noise (`sigma = 0.038`, `tau = 40 ms`).
pub const HW_NOISE_SIGMA: f64 = 0.038;
pub const HW_NOISE_TAU_SECS: f64 = 0.040;

/// Physiological `8–12 Hz` hand tremor constants (`Spec 05 §3.2`).
pub const TREMOR_DEFAULT_AMPLITUDE: f64 = 0.014;
pub const TREMOR_PHASE_DIFFUSION: f64 = 1.8;
pub const TREMOR_SWELL_TAU_SECS: f64 = 0.9;
pub const TREMOR_FLICK_SCALE: f64 = 0.35;

/// Controller thumb-stick deadzone (`despair-input` parity).
pub const STICK_DEADZONE: f64 = 0.08;

/// Button biomechanics: reactive inter-tap floor (`38 ms`) & cerebellar anticipation jitter (`±4 ms`).
pub const REACTIVE_BUTTON_FLOOR_SECS: f64 = 0.038;
pub const ANTICIPATED_JITTER_STD_SECS: f64 = 0.004;
pub const LATE_TAP_PROB_ELITE: f64 = 0.020;

/// Unified motor & perception-linked human profile (`Spec 05 §3.1`).
///
/// Every human field is strictly `0.0` or `false` in [`MotorProfile::machine()`] so negative-control
/// evaluations measure the exact Elo cost of human-likeness.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct MotorProfile {
    /// Whether 110° FOV masking & dual-channel visual delay are active.
    pub fov_mask: bool,
    /// Enable minimum-jerk flicks, 17 ms muscle low-pass, HW noise, and tremor (`false` in `machine`).
    pub kinematic: bool,
    /// Median visual-manual reaction time to unanticipated surprise triggers (seconds).
    pub reaction_median: f64,
    /// Log-normal spread of the reaction slow tail (`0.0` disables tail).
    pub reaction_spread: f64,
    /// Hard reaction floor (`0.100 s` for human, `0.0` for machine).
    pub reaction_floor: f64,
    /// Fitts's law intercept `a_F` (seconds).
    pub fitts_a: f64,
    /// Fitts's law slope `b_F` (seconds/bit).
    pub fitts_b: f64,
    /// Fitts's law target tolerance width `W_tol` in stick units.
    pub fitts_w: f64,
    /// Minimum stick delta norm `||Δu||` triggering a ballistic flick (`0.35`).
    pub flick_threshold: f64,
    /// Smooth-tracking neuromuscular low-pass time constant `tau_muscle` (`0.017 s`).
    pub tau_muscle: f64,
    /// Proprioceptive target smoothstep glide window (`0.030 s` for human, `0.0` for machine).
    pub target_glide_secs: f64,
    /// Harris & Wolpert signal-dependent motor noise scale (`0.038`).
    pub hw_noise_sigma: f64,
    /// Harris & Wolpert OU correlation time (`0.040 s`).
    pub hw_noise_tau: f64,
    /// Full-scale physiological hand tremor amplitude (`0.014`).
    pub tremor_amplitude: f64,
    /// Physiological tremor oscillator frequency band `(lo_hz, hi_hz)` (`(8.0, 12.0)`).
    pub tremor_hz: (f64, f64),
    /// Phase diffusion coefficient (`1.8 rad / sqrt(s)`).
    pub tremor_phase_diff: f64,
    /// OU tremor amplitude swell correlation time (`0.9 s`).
    pub tremor_swell_tau: f64,
    /// Tremor attenuation factor during committed ballistic flicks (`0.35`).
    pub tremor_flick_scale: f64,
    /// Controller neutral deadzone (`0.08` for human, `0.0` for machine).
    pub deadzone: f64,
    /// Minimum reactive button inter-tap interval (`0.038 s` = `38 ms`).
    pub reactive_button_floor: f64,
    /// Standard deviation of cerebellar anticipated button timing jitter (`0.004 s` = `±4 ms`).
    pub anticipated_jitter_std: f64,
    /// Probability an anticipated mechanical tap is slightly delayed (`0.020`).
    pub late_tap_prob: f64,
    /// Per-session persona log-spread (`0.07` for elite).
    pub session_spread: f64,
}

impl Default for MotorProfile {
    fn default() -> Self {
        Self::elite()
    }
}

impl MotorProfile {
    /// Default top-human SSL profile (`Spec 05 §3.1`, matching `faith` 5.0 `Profile::elite()`).
    pub const fn elite() -> Self {
        Self {
            fov_mask: true,
            kinematic: true,
            reaction_median: 0.125,
            reaction_spread: 0.22,
            reaction_floor: REACTION_FLOOR_SECS,
            fitts_a: 0.022,
            fitts_b: 0.016,
            fitts_w: 0.12,
            flick_threshold: FLICK_NORM_THRESHOLD,
            tau_muscle: MUSCLE_TAU_DEFAULT_SECS,
            target_glide_secs: 0.030,
            hw_noise_sigma: HW_NOISE_SIGMA,
            hw_noise_tau: HW_NOISE_TAU_SECS,
            tremor_amplitude: TREMOR_DEFAULT_AMPLITUDE,
            tremor_hz: (8.0, 12.0),
            tremor_phase_diff: TREMOR_PHASE_DIFFUSION,
            tremor_swell_tau: TREMOR_SWELL_TAU_SECS,
            tremor_flick_scale: TREMOR_FLICK_SCALE,
            deadzone: STICK_DEADZONE,
            reactive_button_floor: REACTIVE_BUTTON_FLOOR_SECS,
            anticipated_jitter_std: ANTICIPATED_JITTER_STD_SECS,
            late_tap_prob: LATE_TAP_PROB_ELITE,
            session_spread: 0.07,
        }
    }

    /// Competent average human player profile (slower, noisier, for ablation studies).
    pub const fn average() -> Self {
        Self {
            fov_mask: true,
            kinematic: true,
            reaction_median: 0.200,
            reaction_spread: 0.28,
            reaction_floor: REACTION_FLOOR_SECS,
            fitts_a: 0.035,
            fitts_b: 0.024,
            fitts_w: 0.14,
            flick_threshold: FLICK_NORM_THRESHOLD,
            tau_muscle: 0.022,
            target_glide_secs: 0.030,
            hw_noise_sigma: 0.075,
            hw_noise_tau: HW_NOISE_TAU_SECS,
            tremor_amplitude: 0.024,
            tremor_hz: (7.5, 11.5),
            tremor_phase_diff: TREMOR_PHASE_DIFFUSION,
            tremor_swell_tau: TREMOR_SWELL_TAU_SECS,
            tremor_flick_scale: 0.45,
            deadzone: STICK_DEADZONE,
            reactive_button_floor: 0.055,
            anticipated_jitter_std: 0.010,
            late_tap_prob: 0.06,
            session_spread: 0.12,
        }
    }

    /// Mandatory negative control: every single human parameter strictly `0.0` or `false` (`Spec 05 §3.1`).
    pub const fn machine() -> Self {
        Self {
            fov_mask: false,
            kinematic: false,
            reaction_median: 0.0,
            reaction_spread: 0.0,
            reaction_floor: 0.0,
            fitts_a: 0.0,
            fitts_b: 0.0,
            fitts_w: 0.0,
            flick_threshold: 0.0,
            tau_muscle: 0.0,
            target_glide_secs: 0.0,
            hw_noise_sigma: 0.0,
            hw_noise_tau: 0.0,
            tremor_amplitude: 0.0,
            tremor_hz: (0.0, 0.0),
            tremor_phase_diff: 0.0,
            tremor_swell_tau: 0.0,
            tremor_flick_scale: 0.0,
            deadzone: 0.0,
            reactive_button_floor: 0.0,
            anticipated_jitter_std: 0.0,
            late_tap_prob: 0.0,
            session_spread: 0.0,
        }
    }

    #[inline]
    pub const fn is_human(&self) -> bool {
        self.kinematic || self.fov_mask
    }

    #[inline]
    pub const fn is_machine(&self) -> bool {
        !self.is_human()
    }
}

/// Within-session warmup & fatigue drift (`Spec 05 §3.1`, ported verbatim from `faith/src/aim/human.rs`):
/// `warmup(m) = 1.0 + 0.09 * exp(-m / 1.2) + 0.05 * min(m / 30.0, 1.0)`.
#[inline]
pub fn warmup(minutes: f64) -> f64 {
    let m = if minutes.is_finite() {
        minutes.max(0.0)
    } else {
        0.0
    };
    1.0 + 0.09 * (-m / 1.2).exp() + 0.05 * (m / 30.0).min(1.0)
}

/// Deterministic `SplitMix64`-seeded per-session player persona (`Spec 05 §3.1`).
///
/// Same seed reproduces the session bit-for-bit; distinct seeds yield distinct micro-signatures.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Persona {
    pub seed: u64,
    pub reaction: f64,
    pub tau_muscle: f64,
    pub tremor: f64,
    pub fitts: f64,
    pub noise: f64,
}

impl Persona {
    /// Identity persona that leaves profile parameters untouched.
    pub const fn neutral() -> Self {
        Self {
            seed: 0,
            reaction: 1.0,
            tau_muscle: 1.0,
            tremor: 1.0,
            fitts: 1.0,
            noise: 1.0,
        }
    }

    /// Draw a deterministic persona from `profile.session_spread` using `SplitMix64`.
    /// Returns [`Persona::neutral()`] for [`MotorProfile::machine()`].
    pub fn draw(profile: &MotorProfile, seed: u64) -> Self {
        if profile.is_machine() || profile.session_spread <= 0.0 {
            return Self::neutral();
        }
        let mut rng = SplitMix64::new(seed ^ 0x9E37_79B9_7F4A_7C15);
        let spread = profile.session_spread.max(0.0);
        let mut factor = |w: f64| {
            let z = (rng.next_normal_f32() as f64).clamp(-3.0, 3.0);
            (spread * w * z).exp()
        };
        Self {
            seed,
            reaction: factor(1.0),
            tau_muscle: factor(0.8),
            tremor: factor(1.3),
            fitts: factor(1.0),
            noise: factor(1.3),
        }
    }

    /// Apply this persona and within-session [`warmup(minutes)`] to `profile`.
    pub fn apply(&self, profile: &MotorProfile, minutes: f64) -> MotorProfile {
        if profile.is_machine() {
            return *profile;
        }
        let slow = warmup(minutes);
        MotorProfile {
            reaction_median: profile.reaction_median * self.reaction * slow,
            tau_muscle: (profile.tau_muscle * self.tau_muscle)
                .clamp(MUSCLE_TAU_MIN_SECS, MUSCLE_TAU_MAX_SECS),
            tremor_amplitude: profile.tremor_amplitude * self.tremor * (0.5 + 0.5 * slow),
            fitts_a: profile.fitts_a * self.fitts * slow,
            fitts_b: profile.fitts_b * self.fitts * slow,
            hw_noise_sigma: profile.hw_noise_sigma * self.noise * slow,
            ..*profile
        }
    }
}

/// Flash & Hogan (1985) minimum-jerk position profile: `p(s) = s^3 * (10 - 15s + 6s^2)`.
/// Velocity derivative `p'(s) = 30 s^2 (1 - s)^2` peaks symmetrically at `s = 0.5` (`1.875x` mean).
#[inline]
pub fn min_jerk(s: f64) -> f64 {
    let s = s.clamp(0.0, 1.0);
    s * s * s * (10.0 - 15.0 * s + 6.0 * s * s)
}

/// Fitts's law flick duration: `clamp(a + b * log2(||du|| / W + 1), 0.028, 0.095)` seconds.
#[inline]
pub fn fitts_flick_duration(profile: &MotorProfile, delta_norm: f64) -> f64 {
    if !profile.kinematic || profile.fitts_b <= 0.0 {
        return 0.0;
    }
    let w = profile.fitts_w.max(0.02);
    let bits = (delta_norm.abs() / w + 1.0).log2();
    (profile.fitts_a + profile.fitts_b * bits).clamp(FLICK_DURATION_MIN_SECS, FLICK_DURATION_MAX_SECS)
}

/// Sample one right-skewed log-normal visual-manual reaction time with hard `100 ms` floor (`faith` 5.0).
pub fn sample_reaction_time(profile: &MotorProfile, rng: &mut SplitMix64) -> f64 {
    if profile.reaction_median <= 0.0 {
        return 0.0;
    }
    if profile.reaction_spread <= 0.0 {
        return profile.reaction_median.max(profile.reaction_floor);
    }
    let z = rng.next_normal_f32() as f64;
    let factor = (profile.reaction_spread * z).exp();
    let floor = (profile.reaction_median * 0.55).max(profile.reaction_floor);
    let ceil = floor.max(profile.reaction_median * 2.2);
    (profile.reaction_median * factor).clamp(floor, ceil)
}
