//! Continuous thumb-stick, trigger, and button biomechanics (`Spec 05 §3.2`):
//! - Ballistic flicks (`||du|| > 0.35`): Fitts's law + Flash & Hogan (1985) minimum-jerk splines
//! - Smooth tracking (`||du|| <= 0.35`): `17 ms` exact exponential muscle low-pass + Harris & Wolpert
//!   signal-dependent OU noise (`sigma = 0.038`, `tau = 40 ms`) + `30 ms` Hermite target glide
//! - Physiological `8–12 Hz` hand tremor (2 oscillators/axis, diffusing phase `1.8 sqrt(dt) N(0,1)`,
//!   OU swell `tau = 0.9 s`, scaled `0.35x` during committed flicks)
//! - Anticipated (`±4 ms` cerebellar jitter) vs reactive (`38 ms` floor) button timing.

use crate::action::{HybridActionIntent, apply_action_mask};
use crate::profile::{
    MotorProfile, Persona, fitts_flick_duration, min_jerk, sample_reaction_time,
};
use serde::{Deserialize, Serialize};
use std::f64::consts::TAU;
use thrive_math::SplitMix64;
use thrive_sim::{CarControls, CarState};

/// Indices of the 5 continuous analog channels.
pub const AXIS_THROTTLE: usize = 0;
pub const AXIS_STEER: usize = 1;
pub const AXIS_PITCH: usize = 2;
pub const AXIS_YAW: usize = 3;
pub const AXIS_ROLL: usize = 4;

/// Indices of the 3 binary button channels.
pub const BTN_JUMP: usize = 0;
pub const BTN_BOOST: usize = 1;
pub const BTN_HANDBRAKE: usize = 2;

/// Whether a brain command is cerebellarily anticipated (e.g. speedflip, double-jump, wavedash)
/// or reactive to an unanticipated external surprise stimulus.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum TimingMode {
    /// Cerebellar rhythm countdown (`±4 ms` timing jitter, `late_tap = 0.020`, never dropped).
    #[default]
    Anticipated,
    /// Unanticipated external surprise (`38 ms` inter-tap floor + reaction-time gating).
    Reactive,
}

#[derive(Debug, Clone, Copy, Default)]
struct Oscillator {
    phase: f64,
    hz: f64,
    amp: f64,
    swell: f64,
}

/// Non-sinusoidal diffusing `8–12 Hz` physiological hand tremor bank + slow OU interior drift:
/// 2 independent oscillators per analog axis (`5 × 2 = 10` oscillators total) plus a slow
/// low-frequency (< 2 Hz) mean-reverting OU thumb wander (`faith` 5.0 `Tremor::step_parts`).
#[derive(Debug, Clone)]
pub struct TremorBank {
    osc: [[Oscillator; 2]; 5],
    drift: [f64; 5],
    drift_vel: [f64; 5],
    seeded: bool,
}

impl Default for TremorBank {
    fn default() -> Self {
        Self {
            osc: [[Oscillator::default(); 2]; 5],
            drift: [0.0; 5],
            drift_vel: [0.0; 5],
            seeded: false,
        }
    }
}

impl TremorBank {
    pub fn reseed(&mut self, rng: &mut SplitMix64, profile: &MotorProfile) {
        if !profile.kinematic || profile.tremor_amplitude <= 0.0 {
            self.osc = [[Oscillator::default(); 2]; 5];
            self.drift = [0.0; 5];
            self.drift_vel = [0.0; 5];
            self.seeded = false;
            return;
        }
        let lo = profile.tremor_hz.0;
        let hi = profile.tremor_hz.1.max(lo);
        let span = hi - lo;
        for axis in 0..5 {
            // Draw two distinct frequencies cleanly inside [lo, hi] so phase diffusion stays inside 7.5–12.5 Hz
            let f0 = lo + span * (0.12 + 0.36 * rng.next_f64());
            let f1 = lo + span * (0.52 + 0.36 * rng.next_f64());
            let a0 = profile.tremor_amplitude * 0.68 * (0.85 + 0.30 * rng.next_f64());
            let a1 = profile.tremor_amplitude * 0.50 * (0.85 + 0.30 * rng.next_f64());
            self.osc[axis][0] = Oscillator {
                phase: rng.next_f64() * TAU,
                hz: f0,
                amp: a0,
                swell: 0.0,
            };
            self.osc[axis][1] = Oscillator {
                phase: rng.next_f64() * TAU,
                hz: f1,
                amp: a1,
                swell: 0.0,
            };
            self.drift[axis] = 0.0;
            self.drift_vel[axis] = 0.0;
        }
        self.seeded = true;
    }

    /// Advance all 10 diffusing oscillators + slow OU thumb drift by `dt` and return per-axis offsets.
    pub fn step(
        &mut self,
        dt: f64,
        profile: &MotorProfile,
        rng: &mut SplitMix64,
        axis_scales: [f64; 5],
    ) -> [f64; 5] {
        if !self.seeded || !profile.kinematic || profile.tremor_amplitude <= 0.0 || dt <= 0.0 {
            return [0.0; 5];
        }
        let sqrt_dt = dt.sqrt();
        let swell_alpha = if profile.tremor_swell_tau > 1e-6 {
            (-dt / profile.tremor_swell_tau).exp()
        } else {
            0.0
        };
        let swell_sigma = 0.42 * (1.0 - swell_alpha * swell_alpha).max(0.0).sqrt();
        let drift_limit = profile.tremor_amplitude * 1.4;
        let mut out = [0.0; 5];

        for axis in 0..5 {
            let scale = axis_scales[axis].clamp(0.0, 1.0);
            let mut sum = 0.0;
            for k in 0..2 {
                let o = &mut self.osc[axis][k];
                let z_phase = rng.next_normal_f32() as f64;
                let z_swell = rng.next_normal_f32() as f64;
                o.phase = (o.phase + TAU * o.hz * dt + profile.tremor_phase_diff * sqrt_dt * z_phase)
                    .rem_euclid(TAU);
                o.swell = (o.swell * swell_alpha + swell_sigma * z_swell).clamp(-0.6, 0.6);
                sum += o.amp * (1.0 + o.swell) * o.phase.sin();
            }
            // Slow damped OU interior wander (< 2 Hz, below the 4-20 Hz tremor band) preventing robotic dead-centre
            let kick = (drift_limit * 1.8) * sqrt_dt * (rng.next_normal_f32() as f64);
            self.drift_vel[axis] += (-4.5 * self.drift[axis] - 4.0 * self.drift_vel[axis]) * dt + kick;
            self.drift[axis] = (self.drift[axis] + self.drift_vel[axis] * dt).clamp(-drift_limit, drift_limit);

            out[axis] = (sum + self.drift[axis]) * scale;
        }
        out
    }
}

#[derive(Debug, Clone, Copy)]
struct AxisFlick {
    start_time: f64,
    duration: f64,
    start_val: f64,
    delta: f64,
}

impl AxisFlick {
    #[inline]
    fn eval(&self, now: f64) -> (f64, f64, bool) {
        let s = ((now - self.start_time) / self.duration.max(1e-6)).clamp(0.0, 1.0);
        let val = self.start_val + self.delta * min_jerk(s);
        (val, s, s >= 1.0)
    }
}

/// Continuous target glide eliminating fixed-tick velocity spikes (`faith` 5.0 `Glide`).
/// Adapts smoothly to the observed inter-update period (`10–55 ms`) so sub-tick movement
/// carries zero tick-locked speed bursts.
#[derive(Debug, Clone, Copy, Default)]
struct TargetGlide {
    older: f64,
    newer: f64,
    changed: f64,
    period: f64,
    init: bool,
}

impl TargetGlide {
    fn set(&mut self, now: f64, val: f64, max_glide: f64) {
        if !self.init || max_glide <= 0.0 || now < self.changed {
            self.older = val;
            self.newer = val;
            self.changed = now;
            self.period = max_glide.max(0.010);
            self.init = true;
            return;
        }
        if (val - self.newer).abs() < 1e-9 {
            return;
        }
        let cur = self.eval(now, max_glide);
        let max_p = max_glide.max(0.050);
        self.period = (now - self.changed).clamp(0.010, max_p);
        self.older = cur;
        self.newer = val;
        self.changed = now;
    }

    fn snap(&mut self, now: f64, val: f64) {
        self.older = val;
        self.newer = val;
        self.changed = now;
        self.period = 0.030;
        self.init = true;
    }

    #[inline]
    fn eval(&self, now: f64, max_glide: f64) -> f64 {
        if !self.init || max_glide <= 0.0 {
            return self.newer;
        }
        let p = self.period.max(0.010);
        let u = ((now - self.changed) / p).clamp(0.0, 1.0);
        self.older + (self.newer - self.older) * u
    }
}

/// Single binary button channel with anticipated (`±4 ms`) vs reactive (`38 ms` floor) timing.
#[derive(Debug, Clone, Copy, Default)]
struct ButtonChannel {
    state: bool,
    desired: bool,
    pending_state: Option<bool>,
    pending_at: f64,
    last_transition_at: f64,
}

impl ButtonChannel {
    fn command(
        &mut self,
        now: f64,
        want: bool,
        mode: TimingMode,
        profile: &MotorProfile,
        rng: &mut SplitMix64,
    ) {
        if !profile.kinematic {
            self.state = want;
            self.desired = want;
            self.pending_state = None;
            self.last_transition_at = now;
            return;
        }
        if want == self.desired {
            return;
        }
        self.desired = want;
        let delay = match mode {
            TimingMode::Anticipated => {
                // Cerebellar countdown: ±4 ms jitter (clamped >= 0), rare 2% late tap (+8 ms)
                let jitter = (rng.next_normal_f32() as f64 * profile.anticipated_jitter_std)
                    .clamp(-0.008, 0.012);
                let late = if rng.next_f64() < profile.late_tap_prob {
                    0.008
                } else {
                    0.0
                };
                (jitter + late).max(0.0)
            }
            TimingMode::Reactive => {
                // Reactive edge obeys the 38 ms inter-tap floor
                let since_last = (now - self.last_transition_at).max(0.0);
                let floor_wait = (profile.reactive_button_floor - since_last).max(0.0);
                let extra = 0.006 * rng.next_f64();
                floor_wait + extra
            }
        };
        if delay <= 1e-6 {
            self.state = want;
            self.pending_state = None;
            self.last_transition_at = now;
        } else {
            self.pending_state = Some(want);
            self.pending_at = now + delay;
        }
    }

    fn advance(&mut self, now: f64) -> bool {
        if let Some(next_val) = self.pending_state
            && now + 1e-9 >= self.pending_at
        {
            self.state = next_val;
            self.pending_state = None;
            self.last_transition_at = now;
        }
        self.state
    }
}

/// Complete SCAN neuromuscular motor controller for one Rocket League agent (`Spec 05 §3.2`).
#[derive(Debug, Clone)]
pub struct MotorController {
    pub base_profile: MotorProfile,
    pub persona: Persona,
    pub live_profile: MotorProfile,
    rng: SplitMix64,
    pub session_minutes: f64,
    pub now: f64,

    // Continuous 5-axis stick/pedal state
    stick_base: [f64; 5],
    stick_target: [f64; 5],
    stick_out: [f64; 5],
    target_glide: [TargetGlide; 5],
    hw_ou: [f64; 5],
    flicks: [Option<AxisFlick>; 5],
    tremor: TremorBank,

    // Binary 3-button channels
    buttons: [ButtonChannel; 3],

    // Active vision & veto passthrough
    last_intent: HybridActionIntent,
    /// Reaction-time gating end timestamp when reacting to a novel surprise stimulus.
    reaction_until: f64,
    /// Total ballistic flicks executed.
    pub flick_count: u64,
}

impl MotorController {
    pub fn new(profile: MotorProfile, seed: u64) -> Self {
        let persona = Persona::draw(&profile, seed);
        let live_profile = persona.apply(&profile, 0.0);
        let mut rng = SplitMix64::new(seed ^ 0x4D4F_544F_525F_3031);
        let mut tremor = TremorBank::default();
        tremor.reseed(&mut rng, &live_profile);

        Self {
            base_profile: profile,
            persona,
            live_profile,
            rng,
            session_minutes: 0.0,
            now: 0.0,
            stick_base: [0.0; 5],
            stick_target: [0.0; 5],
            stick_out: [0.0; 5],
            target_glide: [TargetGlide::default(); 5],
            hw_ou: [0.0; 5],
            flicks: [None; 5],
            tremor,
            buttons: [ButtonChannel::default(); 3],
            last_intent: HybridActionIntent::default(),
            reaction_until: 0.0,
            flick_count: 0,
        }
    }

    pub fn elite(seed: u64) -> Self {
        Self::new(MotorProfile::elite(), seed)
    }

    pub fn machine() -> Self {
        Self::new(MotorProfile::machine(), 0)
    }

    /// Update within-session warmup/fatigue time (`minutes` since session start or last `dusk`).
    pub fn set_session_minutes(&mut self, minutes: f64) {
        self.session_minutes = minutes.max(0.0);
        self.live_profile = self.persona.apply(&self.base_profile, self.session_minutes);
    }

    /// Trigger a visual-manual surprise reaction gate (e.g., sudden unanticipated opponent fake).
    /// Returns the drawn reaction interval in seconds (`0.0` for `MotorProfile::machine()`).
    pub fn trigger_surprise_reaction(&mut self, now: f64) -> f64 {
        let rt = sample_reaction_time(&self.live_profile, &mut self.rng);
        if rt > 0.0 {
            self.reaction_until = self.reaction_until.max(now + rt);
        }
        rt
    }

    /// Submit a new [`HybridActionIntent`] from `thrive-brain` at timestamp `now`.
    pub fn set_intent(&mut self, now: f64, intent: HybridActionIntent, mode: TimingMode) {
        let intent = intent.sanitized();
        self.now = now;
        self.last_intent = intent;

        let targets = [
            intent.throttle as f64,
            intent.steer as f64,
            intent.pitch as f64,
            intent.yaw as f64,
            intent.roll as f64,
        ];

        // Machine negative control: immediate zero-lag exact passthrough
        if !self.live_profile.kinematic {
            self.stick_target = targets;
            self.stick_base = targets;
            self.stick_out = targets;
            self.flicks = [None; 5];
            for (b_idx, &want) in intent.binary_array().iter().enumerate() {
                self.buttons[b_idx].command(now, want, mode, &self.live_profile, &mut self.rng);
            }
            return;
        }

        // Compute coupled left-stick norm `||du||` across `(steer, pitch, yaw)` and scalar norms for throttle/roll
        let d = std::array::from_fn::<f64, 5, _>(|i| targets[i] - self.stick_base[i]);
        let stick_norm = (d[AXIS_STEER] * d[AXIS_STEER]
            + d[AXIS_PITCH] * d[AXIS_PITCH]
            + d[AXIS_YAW] * d[AXIS_YAW])
            .sqrt();

        let thresh = self.live_profile.flick_threshold;
        for axis in 0..5 {
            self.stick_target[axis] = targets[axis];
            let axis_norm = match axis {
                AXIS_STEER | AXIS_PITCH | AXIS_YAW => stick_norm,
                _ => d[axis].abs(),
            };

            let active_flick = self.flicks[axis].filter(|fl| now < fl.start_time + fl.duration);
            let in_active_flick = active_flick.is_some();
            // Match GPU `vm_sample_actor_to_motor`: preempt a stale flick on large reversal
            // (e.g. flip-cancel pitch +1 -> -1 or sudden air-recovery correction) with a fresh
            // C2 minimum-jerk spline from current physical stick `stick_base[axis]`.
            let preempt_flick = active_flick
                .is_some_and(|fl| (targets[axis] - (fl.start_val + fl.delta)).abs() > 0.5);

            if (!in_active_flick || preempt_flick) && axis_norm > thresh && d[axis].abs() > 0.05 {
                let dur = fitts_flick_duration(&self.live_profile, axis_norm);
                self.flicks[axis] = Some(AxisFlick {
                    start_time: now,
                    duration: dur,
                    start_val: self.stick_base[axis],
                    delta: d[axis],
                });
                self.target_glide[axis].snap(now, targets[axis]);
                self.flick_count += 1;
            } else if !in_active_flick || preempt_flick {
                if preempt_flick {
                    self.flicks[axis] = None;
                    self.target_glide[axis].snap(now, self.stick_base[axis]);
                }
                self.target_glide[axis].set(now, targets[axis], self.live_profile.target_glide_secs);
            }
        }

        for (b_idx, &want) in intent.binary_array().iter().enumerate() {
            self.buttons[b_idx].command(now, want, mode, &self.live_profile, &mut self.rng);
        }
    }

    /// Advance neuromuscular dynamics by `dt` to timestamp `now`, apply exact action masking
    /// (`boost` masked strictly LAST), and return the final [`CarControls`].
    pub fn sample_controls(&mut self, now: f64, dt: f64, car: &CarState) -> CarControls {
        let mut ctrl = self.step_unmasked(now, dt);
        apply_action_mask(&mut ctrl, car);
        ctrl.sanitized()
    }

    /// Advance neuromuscular dynamics by `dt` without car-specific masking (useful for offline
    /// kinematic verification and spline sampling).
    pub fn step_unmasked(&mut self, now: f64, dt: f64) -> CarControls {
        self.now = now;
        let dt = dt.max(0.0);

        if !self.live_profile.kinematic {
            self.stick_base = self.stick_target;
            self.stick_out = self.stick_target;
            return CarControls {
                throttle: self.stick_out[AXIS_THROTTLE] as f32,
                steer: self.stick_out[AXIS_STEER] as f32,
                pitch: self.stick_out[AXIS_PITCH] as f32,
                yaw: self.stick_out[AXIS_YAW] as f32,
                roll: self.stick_out[AXIS_ROLL] as f32,
                jump: self.buttons[BTN_JUMP].state,
                boost: self.buttons[BTN_BOOST].state,
                handbrake: self.buttons[BTN_HANDBRAKE].state,
            }
            .sanitized();
        }

        let reacting = now < self.reaction_until;
        let mut tremor_scales = [1.0_f64; 5];

        // Harris & Wolpert OU noise update parameters (exact stationary variance = 1.0)
        let alpha_xi = if dt > 0.0 && self.live_profile.hw_noise_tau > 1e-6 {
            (-dt / self.live_profile.hw_noise_tau).exp()
        } else {
            1.0
        };
        let sigma_xi = (1.0 - alpha_xi * alpha_xi).max(0.0).sqrt();

        // Exact exponential muscle filter factor `exp(-dt / tau_muscle)`
        let alpha_m = if dt > 0.0 && self.live_profile.tau_muscle > 1e-6 {
            (-dt / self.live_profile.tau_muscle).exp()
        } else {
            0.0
        };

        for axis in 0..5 {
            self.hw_ou[axis] = (self.hw_ou[axis] * alpha_xi
                + sigma_xi * (self.rng.next_normal_f32() as f64))
                .clamp(-3.0, 3.0);

            if reacting {
                // During visual surprise reaction delay: hand rests where it was & exhibits tremor
                tremor_scales[axis] = if self.stick_base[axis].abs() < self.live_profile.deadzone {
                    0.0
                } else {
                    1.0
                };
                continue;
            }

            if let Some(flick) = self.flicks[axis] {
                let (val, _s, finished) = flick.eval(now);
                self.stick_base[axis] = val;
                tremor_scales[axis] = self.live_profile.tremor_flick_scale;
                if finished {
                    self.flicks[axis] = None;
                    self.target_glide[axis].snap(now, self.stick_base[axis]);
                }
            } else {
                // Smooth tracking: exact exponential 17 ms muscle low-pass + Harris & Wolpert signal-dependent noise
                let glided_target =
                    self.target_glide[axis].eval(now, self.live_profile.target_glide_secs);
                let prev = self.stick_base[axis];
                let det_next = glided_target + (prev - glided_target) * alpha_m;
                let du_det = det_next - prev;
                let noise = self.live_profile.hw_noise_sigma * du_det.abs() * self.hw_ou[axis];
                self.stick_base[axis] = (det_next + noise).clamp(-1.0, 1.0);

                // Deadzone rest vs active hold
                if self.stick_target[axis].abs() < self.live_profile.deadzone
                    && self.stick_base[axis].abs() < self.live_profile.deadzone
                {
                    tremor_scales[axis] = 0.0;
                } else {
                    tremor_scales[axis] = 1.0;
                }
            }
        }

        let tremor = self
            .tremor
            .step(dt, &self.live_profile, &mut self.rng, tremor_scales);

        for axis in 0..5 {
            let raw = self.stick_base[axis] + tremor[axis];
            // Snap cleanly through controller deadzone when resting at neutral
            let val = if tremor_scales[axis] == 0.0 && raw.abs() < self.live_profile.deadzone {
                0.0
            } else {
                raw.clamp(-1.0, 1.0)
            };
            self.stick_out[axis] = val;
        }

        let jump = self.buttons[BTN_JUMP].advance(now);
        let boost = self.buttons[BTN_BOOST].advance(now);
        let handbrake = self.buttons[BTN_HANDBRAKE].advance(now);

        CarControls {
            throttle: self.stick_out[AXIS_THROTTLE] as f32,
            steer: self.stick_out[AXIS_STEER] as f32,
            pitch: self.stick_out[AXIS_PITCH] as f32,
            yaw: self.stick_out[AXIS_YAW] as f32,
            roll: self.stick_out[AXIS_ROLL] as f32,
            jump,
            boost,
            handbrake,
        }
        .sanitized()
    }

    /// Current 11-float motor spline state for `thrive-obs`'s Ego Token (`Spec 02 §2.2`):
    /// `[throttle, steer, pitch, yaw, roll, jump, boost, handbrake, flick_progress, flick_rem_s, any_flick]`.
    pub fn prev_motor_spline_features(&self) -> [f32; 11] {
        let mut max_prog = 0.0_f64;
        let mut max_rem = 0.0_f64;
        let mut any_flick = 0.0_f32;
        for fl in self.flicks.iter().flatten() {
            let s = ((self.now - fl.start_time) / fl.duration.max(1e-6)).clamp(0.0, 1.0);
            let rem = (fl.start_time + fl.duration - self.now).max(0.0);
            max_prog = max_prog.max(s);
            max_rem = max_rem.max(rem);
            any_flick = 1.0;
        }
        [
            self.stick_out[AXIS_THROTTLE] as f32,
            self.stick_out[AXIS_STEER] as f32,
            self.stick_out[AXIS_PITCH] as f32,
            self.stick_out[AXIS_YAW] as f32,
            self.stick_out[AXIS_ROLL] as f32,
            if self.buttons[BTN_JUMP].state { 1.0 } else { 0.0 },
            if self.buttons[BTN_BOOST].state { 1.0 } else { 0.0 },
            if self.buttons[BTN_HANDBRAKE].state { 1.0 } else { 0.0 },
            max_prog as f32,
            (max_rem / 0.1).min(1.0) as f32,
            any_flick,
        ]
    }

    #[inline]
    pub fn last_intent(&self) -> HybridActionIntent {
        self.last_intent
    }

    #[inline]
    pub fn current_analog(&self) -> [f32; 5] {
        std::array::from_fn(|i| self.stick_out[i] as f32)
    }
}
