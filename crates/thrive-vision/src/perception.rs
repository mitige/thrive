//! Dual-Channel 64-entry continuous-time Perception Delay Ring (`Spec 05 §2.2`),
//! adapted from `faith` 5.0 `Glide` + `Percept` + `Miura & Scanziani (Nature 2022)` saccade suppression.

use serde::{Deserialize, Serialize};
use thrive_math::{Mat3, SplitMix64, Vec3, advance_ballistic_drag};
use thrive_sim::{BALL_DRAG, BALL_MAX_SPEED, BallState};

/// Fixed 64-entry continuous-time perception history ring (`~640 ms` window at 100 Hz).
pub const PERCEPTION_RING_CAP: usize = 64;

/// Channel A: maximum proprioceptive Hermite smoothstep glide period (`30 ms`, `faith` 5.0 `drawn_own`).
pub const OWN_EYE_GLIDE_MAX_SECS: f64 = 0.030;
pub const OWN_EYE_GLIDE_MIN_SECS: f64 = 0.010;

/// Channel A: ballistic residual factor (`0.25x` of visual delay for Newtonian arcs).
pub const BALLISTIC_RESIDUAL_SCALE: f64 = 0.25;

/// Channel B: OU attention correlation time constant (`0.8 s`).
pub const OU_ATTENTION_TAU_SECS: f64 = 0.8;

/// Channel B: `Profile::elite()` median visual delay (`115 ms`).
pub const ELITE_DELAY_MEDIAN_SECS: f64 = 0.115;

/// Channel B: log-spread of attention-modulated delay (`0.15`).
pub const ELITE_DELAY_SPREAD: f64 = 0.15;

/// Channel B: visual delay clamp range `[0.085, 0.240]` s (`Spec 05 §2.2`).
pub const VISUAL_DELAY_MIN_SECS: f64 = 0.085;
pub const VISUAL_DELAY_MAX_SECS: f64 = 0.240;

/// Hard human visual reaction floor (`100 ms`).
pub const REACTION_FLOOR_SECS: f64 = 0.100;

/// Reversal-aware `steadiness` velocity comparison lookback (`60 ms`).
pub const STEADINESS_LOOKBACK_SECS: f64 = 0.060;

/// Finite-difference velocity window inside the perception ring (`40 ms`).
const VELOCITY_WINDOW_SECS: f64 = 0.040;

/// Vision perception profile (`elite` human SSL vs `machine` zero-delay omniscient negative control).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct VisionProfile {
    /// Whether the 110° frustum + arena occlusion mask is active.
    pub fov_mask: bool,
    /// Median Channel-B opponent perception delay `d_med` (seconds).
    pub d_med: f64,
    /// Attention log-spread multiplying `A_OU(t)`.
    pub d_spread: f64,
    /// Lower clamp on `d_vis(t)`.
    pub d_min: f64,
    /// Upper clamp on `d_vis(t)`.
    pub d_max: f64,
    /// Ornstein-Uhlenbeck attention correlation time `tau_A` (seconds).
    pub tau_attention: f64,
    /// Channel-A own-eye Hermite glide period (seconds; `0.030` for elite, `0.0` for machine).
    pub own_glide_secs: f64,
    /// Channel-A ballistic residual multiplier (`0.25` for elite, `0.0` for machine).
    pub ballistic_residual: f64,
    /// Visual surprise reaction floor (`0.100` for elite, `0.0` for machine).
    pub reaction_floor: f64,
}

impl Default for VisionProfile {
    fn default() -> Self {
        Self::elite()
    }
}

impl VisionProfile {
    /// Default top-human SSL perception profile (`Spec 05 §2.2`).
    pub const fn elite() -> Self {
        Self {
            fov_mask: true,
            d_med: ELITE_DELAY_MEDIAN_SECS,
            d_spread: ELITE_DELAY_SPREAD,
            d_min: VISUAL_DELAY_MIN_SECS,
            d_max: VISUAL_DELAY_MAX_SECS,
            tau_attention: OU_ATTENTION_TAU_SECS,
            own_glide_secs: OWN_EYE_GLIDE_MAX_SECS,
            ballistic_residual: BALLISTIC_RESIDUAL_SCALE,
            reaction_floor: REACTION_FLOOR_SECS,
        }
    }

    /// Mandatory negative control: zero FOV masking, zero delay, zero glide (`Profile::machine()`).
    pub const fn machine() -> Self {
        Self {
            fov_mask: false,
            d_med: 0.0,
            d_spread: 0.0,
            d_min: 0.0,
            d_max: 0.0,
            tau_attention: 0.0,
            own_glide_secs: 0.0,
            ballistic_residual: 0.0,
            reaction_floor: 0.0,
        }
    }

    #[inline]
    pub fn is_machine(&self) -> bool {
        !self.fov_mask && self.d_med <= 0.0 && self.own_glide_secs <= 0.0
    }
}

/// Channel-A 30 ms Hermite smoothstep own-eye glide (`s = u^2 * (3 - 2u)`, `faith` 5.0 `Glide::drawn_own`).
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct OwnEyeGlide {
    older: Vec3,
    newer: Vec3,
    changed: f64,
    period: f64,
    initialized: bool,
}

impl Default for OwnEyeGlide {
    fn default() -> Self {
        Self {
            older: Vec3::ZERO,
            newer: Vec3::ZERO,
            changed: 0.0,
            period: OWN_EYE_GLIDE_MAX_SECS,
            initialized: false,
        }
    }
}

impl OwnEyeGlide {
    pub const fn at(t: f64, pos: Vec3) -> Self {
        Self {
            older: pos,
            newer: pos,
            changed: t,
            period: OWN_EYE_GLIDE_MAX_SECS,
            initialized: true,
        }
    }

    /// Evaluate the Hermite smoothstep glide `s = u^2 * (3 - 2u)` at continuous time `t`.
    /// When `max_glide_secs <= 0.0` (machine bypass), returns the latest position immediately.
    #[inline]
    pub fn drawn_own(&self, t: f64, max_glide_secs: f64) -> Vec3 {
        if !self.initialized || max_glide_secs <= 0.0 {
            return self.newer;
        }
        let fast_period = self.period.min(max_glide_secs).max(OWN_EYE_GLIDE_MIN_SECS);
        let u = ((t - self.changed) / fast_period).clamp(0.0, 1.0);
        let s = (u * u * (3.0 - 2.0 * u)) as f32;
        self.older.lerp(self.newer, s)
    }

    /// Push a new proprioceptive position sample. Returns `false` on teleport/kickoff reset.
    pub fn update_own(&mut self, t: f64, pos: Vec3, max_glide_secs: f64) -> bool {
        if !self.initialized || t < self.changed {
            *self = Self::at(t, pos);
            return false;
        }
        if (pos - self.newer).length_sq() < 1e-6 {
            return true;
        }
        // Kickoff / demo teleport (> 600 uu in a single jump) resets glide immediately
        if pos.distance(self.newer) > 600.0 {
            *self = Self::at(t, pos);
            return false;
        }
        let drawn = self.drawn_own(t, max_glide_secs);
        self.period = (t - self.changed).clamp(OWN_EYE_GLIDE_MIN_SECS, max_glide_secs.max(OWN_EYE_GLIDE_MIN_SECS));
        self.older = drawn;
        self.newer = pos;
        self.changed = t;
        true
    }

    /// Advance and read the smooth proprioceptive position across elapsed step `dt = t - prev_t`.
    /// Interpolates from the previously drawn position toward `pos` by
    /// `alpha = clamp(dt / fp, 0, 1)` (`fp = max_glide_secs.max(OWN_EYE_GLIDE_MIN_SECS)`):
    /// high-rate 120 Hz steps (8.33 ms) glide smoothly with ~22 ms lag, while coarse decision
    /// steps (`dt >= 30 ms`, e.g. 15 Hz = 66.7 ms) arrive at `pos` with zero stale offset.
    /// Matches `gpu_obs_motor.cu` Channel-A `OwnEyeGlide` identically.
    pub fn step_and_drawn_own(&mut self, t: f64, pos: Vec3, max_glide_secs: f64) -> Vec3 {
        if !self.initialized || t < self.changed || max_glide_secs <= 0.0 {
            *self = Self::at(t, pos);
            return pos;
        }
        // Kickoff / demo teleport (> 600 uu in a single jump) resets glide immediately
        if pos.distance(self.newer) > 600.0 {
            *self = Self::at(t, pos);
            return pos;
        }
        let fp = max_glide_secs.max(OWN_EYE_GLIDE_MIN_SECS);
        let dt = (t - self.changed).max(0.0);
        let alpha = (dt / fp).clamp(0.0, 1.0) as f32;
        let drawn = self.older.lerp(pos, alpha);
        self.older = drawn;
        self.newer = pos;
        self.period = fp;
        self.changed = t;
        drawn
    }
}

/// 64-entry continuous-time perception ring buffer storing timestamped `(pos, vel)` samples.
#[derive(Debug, Clone, Copy)]
pub struct PerceptionRing {
    times: [f64; PERCEPTION_RING_CAP],
    positions: [Vec3; PERCEPTION_RING_CAP],
    velocities: [Vec3; PERCEPTION_RING_CAP],
    head: usize,
    len: usize,
}

impl Default for PerceptionRing {
    fn default() -> Self {
        Self::new()
    }
}

impl PerceptionRing {
    pub const fn new() -> Self {
        Self {
            times: [0.0; PERCEPTION_RING_CAP],
            positions: [Vec3::ZERO; PERCEPTION_RING_CAP],
            velocities: [Vec3::ZERO; PERCEPTION_RING_CAP],
            head: 0,
            len: 0,
        }
    }

    #[inline]
    pub const fn capacity(&self) -> usize {
        PERCEPTION_RING_CAP
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn clear(&mut self) {
        self.head = 0;
        self.len = 0;
    }

    /// Append a continuous-time `(t, pos, vel)` sample. Automatically resets on non-monotonic jump.
    pub fn push(&mut self, t: f64, pos: Vec3, vel: Vec3) {
        if self.len == 0 || t < self.times[self.head] {
            self.times[0] = t;
            self.positions[0] = pos;
            self.velocities[0] = vel;
            self.head = 0;
            self.len = 1;
            return;
        }
        if (t - self.times[self.head]).abs() < 1e-7 {
            self.positions[self.head] = pos;
            self.velocities[self.head] = vel;
            return;
        }
        self.head = (self.head + 1) % PERCEPTION_RING_CAP;
        self.times[self.head] = t;
        self.positions[self.head] = pos;
        self.velocities[self.head] = vel;
        self.len = (self.len + 1).min(PERCEPTION_RING_CAP);
    }

    #[inline]
    pub fn oldest_time(&self) -> Option<f64> {
        if self.len == 0 {
            None
        } else {
            let idx = (self.head + PERCEPTION_RING_CAP + 1 - self.len) % PERCEPTION_RING_CAP;
            Some(self.times[idx])
        }
    }

    #[inline]
    pub fn latest_time(&self) -> Option<f64> {
        if self.len == 0 {
            None
        } else {
            Some(self.times[self.head])
        }
    }

    /// Interpolate `(pos, vel)` at arbitrary continuous timestamp `t`.
    pub fn sample_at(&self, t: f64) -> Option<(Vec3, Vec3)> {
        if self.len == 0 {
            return None;
        }
        let mut newer = self.head;
        for back in 0..self.len {
            let idx = (self.head + PERCEPTION_RING_CAP - back) % PERCEPTION_RING_CAP;
            if self.times[idx] <= t {
                if back == 0 {
                    return Some((self.positions[idx], self.velocities[idx]));
                }
                let span = self.times[newer] - self.times[idx];
                let s = if span > 1e-9 {
                    ((t - self.times[idx]) / span).clamp(0.0, 1.0) as f32
                } else {
                    0.0
                };
                return Some((
                    self.positions[idx].lerp(self.positions[newer], s),
                    self.velocities[idx].lerp(self.velocities[newer], s),
                ));
            }
            newer = idx;
        }
        Some((self.positions[newer], self.velocities[newer]))
    }

    /// Estimate `(seen_pos, finite_diff_vel)` at `t - delay`.
    pub fn estimate(&self, t: f64, delay: f64) -> Option<(Vec3, Vec3)> {
        let oldest = self.oldest_time()?;
        let then = (t - delay.max(0.0)).max(oldest);
        let (seen_pos, seen_vel) = self.sample_at(then)?;
        let span = VELOCITY_WINDOW_SECS.min(then - oldest);
        if span < 0.010 {
            return Some((seen_pos, seen_vel));
        }
        let (before_pos, _) = self.sample_at(then - span)?;
        let inv_span = (1.0 / span) as f32;
        let est_vel = ((seen_pos - before_pos) * inv_span).clamp_length(6000.0);
        Some((seen_pos, est_vel))
    }

    /// Reversal-aware `steadiness ∈ [0.35, 1.0]` (`Spec 05 §2.2`, ported from `faith` 5.0).
    ///
    /// Compares horizontal (`XY`) velocity at `t - d_vis` versus `t - d_vis - 0.060`:
    /// - Steady linear movement returns `~1.0`
    /// - Sharp direction reversal / fake damps down toward `0.35` so extrapolation does not overshoot.
    pub fn steadiness(&self, t: f64, d_vis: f64) -> f32 {
        let Some((_, cur)) = self.estimate(t, d_vis) else {
            return 1.0;
        };
        let Some((_, prev)) = self.estimate(t, d_vis + STEADINESS_LOOKBACK_SECS) else {
            return 1.0;
        };
        let dv = ((cur.x - prev.x).hypot(cur.y - prev.y)) as f64;
        let speed = (cur.x.hypot(cur.y).max(prev.x.hypot(prev.y)) as f64).max(150.0);
        (1.0 - (dv / (speed * 1.4)).clamp(0.0, 0.65)).clamp(0.35, 1.0) as f32
    }
}

/// Perceived opponent state produced by Channel B of the dual-channel delay ring.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct PerceivedEntity {
    pub pos: Vec3,
    pub vel: Vec3,
    pub steadiness: f32,
    pub delay_secs: f64,
}

/// Dual-channel continuous-time perception engine per agent (`Spec 05 §2.2`).
#[derive(Debug, Clone)]
pub struct DualChannelPerception {
    pub profile: VisionProfile,
    rng: SplitMix64,
    /// Ornstein-Uhlenbeck attention state `A_OU(t)` (`tau_A = 0.8 s`, stationary std = 1.0).
    pub attention_ou: f64,
    /// Current Channel-B visual delay `d_vis(t)` in seconds (`0.0` for machine profile).
    pub current_delay_secs: f64,
    /// Channel-A 30 ms Hermite smoothstep own-eye glide.
    pub own_glide: OwnEyeGlide,
    /// Channel-A/B 64-entry ball history ring.
    pub ball_ring: PerceptionRing,
    /// Channel-B 64-entry per-car history rings `(car_id, ring)`.
    car_rings: Vec<(u32, PerceptionRing)>,
}

impl DualChannelPerception {
    pub fn new(profile: VisionProfile, seed: u64) -> Self {
        let init_delay = if profile.is_machine() { 0.0 } else { profile.d_med };
        Self {
            profile,
            rng: SplitMix64::new(seed ^ 0x5649_5349_4F4E_3031),
            attention_ou: 0.0,
            current_delay_secs: init_delay,
            own_glide: OwnEyeGlide::default(),
            ball_ring: PerceptionRing::new(),
            car_rings: Vec::with_capacity(6),
        }
    }

    pub fn reset(&mut self) {
        self.attention_ou = 0.0;
        self.current_delay_secs = if self.profile.is_machine() {
            0.0
        } else {
            self.profile.d_med
        };
        self.own_glide = OwnEyeGlide::default();
        self.ball_ring.clear();
        self.car_rings.clear();
    }

    /// Advance the OU attention process (`tau_A = 0.8 s`) and return updated `d_vis(t)`.
    ///
    /// - `Profile::machine()` / `fov_mask == false`: returns strictly `0.0`.
    /// - `Profile::elite()`: `clamp(d_med * exp(0.15 * A_OU(t)), 0.085, 0.240)`.
    pub fn step_attention(&mut self, dt: f64) -> f64 {
        if !self.profile.fov_mask || self.profile.d_med <= 0.0 {
            self.attention_ou = 0.0;
            self.current_delay_secs = 0.0;
            return 0.0;
        }
        let dt = dt.max(0.0);
        if dt > 0.0 && self.profile.tau_attention > 1e-6 {
            let alpha = (-dt / self.profile.tau_attention).exp();
            let sigma = (1.0 - alpha * alpha).max(0.0).sqrt();
            let z = self.rng.next_normal_f32() as f64;
            self.attention_ou = (self.attention_ou * alpha + sigma * z).clamp(-2.5, 2.5);
        }
        let raw = self.profile.d_med * (self.profile.d_spread * self.attention_ou).exp();
        self.current_delay_secs = raw.clamp(self.profile.d_min, self.profile.d_max);
        self.current_delay_secs
    }

    /// Channel A: update and read the smooth-glided own car / eye position (`30 ms` glide cap;
    /// completes arrival without stale 1-step lag whenever elapsed `dt >= own_glide_secs`).
    pub fn perceive_own_position(&mut self, t: f64, live_pos: Vec3) -> Vec3 {
        if !self.profile.fov_mask || self.profile.own_glide_secs <= 0.0 {
            self.own_glide = OwnEyeGlide::at(t, live_pos);
            return live_pos;
        }
        self.own_glide
            .step_and_drawn_own(t, live_pos, self.profile.own_glide_secs)
    }

    /// Channel A: push ball sample and compute cerebellar-anticipated ball `(pos, vel)` with
    /// `0.25x` ballistic residual lag (`0.0` lag in `Profile::machine()`).
    ///
    /// During an active camera saccade (`in_saccade_transition`), ego-saccade motion subtraction
    /// suppresses spurious velocity spikes (`Miura & Scanziani 2022`).
    pub fn perceive_ball(
        &mut self,
        t: f64,
        ball: &BallState,
        gravity_z: f64,
        in_saccade_transition: bool,
    ) -> PerceivedEntity {
        self.ball_ring.push(t, ball.pos, ball.vel);
        if !self.profile.fov_mask || self.profile.d_med <= 0.0 {
            return PerceivedEntity {
                pos: ball.pos,
                vel: ball.vel,
                steadiness: 1.0,
                delay_secs: 0.0,
            };
        }
        let residual_delay = (self.current_delay_secs * self.profile.ballistic_residual).min(t.max(0.0));
        let Some((seen_pos, seen_vel)) = self.ball_ring.sample_at(t - residual_delay) else {
            return PerceivedEntity {
                pos: ball.pos,
                vel: ball.vel,
                steadiness: 1.0,
                delay_secs: residual_delay,
            };
        };
        // Cerebellar forward anticipation over the predictable ballistic arc (damped slightly on saccade)
        let pred_dt = if in_saccade_transition {
            residual_delay * 0.5
        } else {
            residual_delay
        };
        let (pred_pos, pred_vel, _) = advance_ballistic_drag(
            seen_pos,
            seen_vel,
            Vec3::ZERO,
            Mat3::IDENTITY,
            gravity_z,
            BALL_DRAG as f64,
            BALL_MAX_SPEED as f64,
            pred_dt,
        );
        PerceivedEntity {
            pos: pred_pos,
            vel: pred_vel,
            steadiness: 1.0,
            delay_secs: residual_delay,
        }
    }

    /// Channel B: push an opponent/teammate sample and return delayed, reversal-damped perception.
    pub fn perceive_car(
        &mut self,
        t: f64,
        car_id: u32,
        live_pos: Vec3,
        live_vel: Vec3,
    ) -> PerceivedEntity {
        let fov_mask = self.profile.fov_mask;
        let d_med = self.profile.d_med;
        let d_vis = self.current_delay_secs;
        let ring = self.car_ring_mut(car_id);
        ring.push(t, live_pos, live_vel);

        if !fov_mask || d_med <= 0.0 {
            return PerceivedEntity {
                pos: live_pos,
                vel: live_vel,
                steadiness: 1.0,
                delay_secs: 0.0,
            };
        }

        let steadiness = ring.steadiness(t, d_vis);
        let Some((seen_pos, seen_vel)) = ring.estimate(t, d_vis) else {
            return PerceivedEntity {
                pos: live_pos,
                vel: live_vel,
                steadiness: 1.0,
                delay_secs: d_vis,
            };
        };
        // Extrapolate across d_vis weighted by reversal-aware steadiness
        let extrap_t = (d_vis * steadiness as f64) as f32;
        let perceived_pos = seen_pos + seen_vel * extrap_t;
        PerceivedEntity {
            pos: perceived_pos,
            vel: seen_vel,
            steadiness,
            delay_secs: d_vis,
        }
    }

    /// Read latest reversal-aware `steadiness ∈ [0.35, 1.0]` for `car_id` (`1.0` if machine or unseen).
    pub fn car_steadiness(&self, t: f64, car_id: u32) -> f32 {
        if !self.profile.fov_mask || self.profile.d_med <= 0.0 {
            return 1.0;
        }
        self.car_rings
            .iter()
            .find(|(id, _)| *id == car_id)
            .map(|(_, r)| r.steadiness(t, self.current_delay_secs))
            .unwrap_or(1.0)
    }

    /// Inspect the raw 64-entry ring for `car_id`, if present.
    pub fn car_ring(&self, car_id: u32) -> Option<&PerceptionRing> {
        self.car_rings.iter().find(|(id, _)| *id == car_id).map(|(_, r)| r)
    }

    fn car_ring_mut(&mut self, car_id: u32) -> &mut PerceptionRing {
        if let Some(pos) = self.car_rings.iter().position(|(id, _)| *id == car_id) {
            return &mut self.car_rings[pos].1;
        }
        self.car_rings.push((car_id, PerceptionRing::new()));
        &mut self.car_rings.last_mut().expect("pushed ring").1
    }
}
