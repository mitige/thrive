//! Rocket League Ball Cam, Car Cam, Goal Replay, Director, and active-vision camera controller.
//!
//! Ported from `despair-camera/src/lib.rs` and extended with `Spec 05 §2.1` active-vision controls
//! (`ball_cam_toggle` with 180 ms human toggle cooldown, `swivel_x`, `look_back`, wall anti-clip
//! raycast via `thrive_sim::Arena::raycast_surface`, and saccade-transition tracking).

use serde::{Deserialize, Serialize};
use thrive_math::{Mat4, Vec3, clamp, lerp, sim_to_render_pos};
use thrive_sim::{Arena, BallState, CarState, EventSimWorld, MatchPhase};

/// Minimum cooldown between human Ball-Cam / Car-Cam toggles (`180 ms`, `Spec 05 §2.1`).
pub const BALL_CAM_TOGGLE_COOLDOWN_SECS: f64 = 0.180;

/// Maximum horizontal right-stick swivel angle in radians (`Spec 05 §2.1`).
pub const MAX_SWIVEL_YAW_RAD: f32 = 1.45;

/// Physical controller right-stick deadzone for camera swivel (prevents BF16 Beta residuals
/// from permanently disengaging Ball-Cam vertical pitch tracking).
pub const SWIVEL_DEADZONE: f32 = 0.12;

/// Antisymmetric right-stick swivel deadzone remapping `[-1, 1] -> [-1, 1]` (preserves KS-5 symmetry).
#[inline]
pub fn apply_swivel_deadzone(raw: f32) -> f32 {
    let a = raw.abs();
    if a <= SWIVEL_DEADZONE {
        0.0
    } else {
        let mag = clamp((a - SWIVEL_DEADZONE) / (1.0 - SWIVEL_DEADZONE), 0.0, 1.0);
        if raw < 0.0 { -mag } else { mag }
    }
}

/// Default 16:9 viewport aspect ratio for Rocket League 110° horizontal FOV projection.
pub const DEFAULT_ASPECT_RATIO: f32 = 16.0 / 9.0;

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CameraSettings {
    /// Horizontal field of view in degrees (Rocket League range: `60..=110`, default `110.0`).
    pub fov_deg: f32,
    /// Follow distance behind car in Unreal Units (`100..=400`, default `270.0`).
    pub distance: f32,
    /// Camera height above car in Unreal Units (`40..=200`, default `100.0`).
    pub height: f32,
    /// Pitch angle in degrees (`-15..=0`, default `-4.0`).
    pub angle_deg: f32,
    /// Tracking stiffness (`0.0` = loose, `1.0` = rigid, default `0.45`).
    pub stiffness: f32,
    /// Manual swivel speed multiplier (`1.0..=10.0`, default `5.0`).
    pub swivel_speed: f32,
    /// Ball Cam <-> Car Cam transition speed (`1.0..=2.0`, default `1.5`).
    pub transition_speed: f32,
    pub camera_shake: bool,
    /// Viewport aspect ratio (default `16.0 / 9.0`).
    pub aspect: f32,
}

impl Default for CameraSettings {
    fn default() -> Self {
        Self {
            fov_deg: 110.0,
            distance: 270.0,
            height: 100.0,
            angle_deg: -4.0,
            stiffness: 0.45,
            swivel_speed: 5.0,
            transition_speed: 1.5,
            camera_shake: false,
            aspect: DEFAULT_ASPECT_RATIO,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum CameraMode {
    BallCam,
    CarCam,
    GoalReplay,
    Director,
    GarageTurntable,
}

/// Active-vision outputs emitted by `thrive-brain` (`Spec 05 §2.1`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct ActiveVisionInput {
    /// Request toggling between Ball Cam and Car Cam (enforces `180 ms` cooldown).
    pub ball_cam_toggle: bool,
    /// Horizontal right-stick swivel input in `[-1.0, 1.0]` (`±1.45 rad`).
    pub swivel_x: f32,
    /// Mirror camera in front of car looking backward behind car.
    pub look_back: bool,
}

impl ActiveVisionInput {
    #[inline]
    pub fn sanitized(self) -> Self {
        Self {
            ball_cam_toggle: self.ball_cam_toggle,
            swivel_x: if self.swivel_x.is_finite() {
                clamp(self.swivel_x, -1.0, 1.0)
            } else {
                0.0
            },
            look_back: self.look_back,
        }
    }
}

/// Active-vision behavioral telemetry for `T3` Turing verification.
#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize)]
pub struct ActiveVisionTelemetry {
    pub total_secs: f64,
    pub car_cam_secs: f64,
    pub toggle_count: u64,
    pub camera_check_count: u64,
}

impl ActiveVisionTelemetry {
    pub fn car_cam_fraction(&self) -> f64 {
        if self.total_secs <= 1e-6 {
            0.0
        } else {
            self.car_cam_secs / self.total_secs
        }
    }

    pub fn camera_checks_per_min(&self) -> f64 {
        if self.total_secs <= 1e-6 {
            0.0
        } else {
            (self.camera_check_count as f64) * 60.0 / self.total_secs
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CameraController {
    pub settings: CameraSettings,
    pub mode: CameraMode,
    /// Current camera eye position in simulation space (Z-up, Unreal Units).
    pub eye_sim: Vec3,
    /// Current look-at target in simulation space (Z-up, Unreal Units).
    pub target_sim: Vec3,
    /// Smoothly blended focus direction (`0.0 = CarCam`, `1.0 = BallCam`).
    pub ball_cam_blend: f32,
    /// Current swivel yaw angle in radians (`[-1.45, +1.45]`).
    pub swivel_yaw_rad: f32,
    pub look_back: bool,
    pub shake_intensity: f32,
    pub turntable_angle: f32,
    /// Timestamp of the last accepted Ball-Cam toggle (`-1.0` before any toggle).
    pub last_toggle_time: f64,
    /// Previous toggle button state for rising-edge detection.
    prev_toggle_input: bool,
    /// Previous swivel/look-back check state for counting discrete camera checks.
    prev_checking: bool,
    /// True during active Ball-Cam <-> Car-Cam saccade sweep (`Miura & Scanziani 2022`).
    pub in_saccade_transition: bool,
    /// Frame-to-frame camera eye displacement (for ego-saccade motion subtraction).
    pub last_eye_delta: Vec3,
    pub telemetry: ActiveVisionTelemetry,
    initialized: bool,
}

impl Default for CameraController {
    fn default() -> Self {
        Self::new(CameraSettings::default())
    }
}

impl CameraController {
    pub fn new(settings: CameraSettings) -> Self {
        Self {
            settings,
            mode: CameraMode::BallCam,
            eye_sim: Vec3::new(0.0, -3200.0, 260.0),
            target_sim: Vec3::new(0.0, 0.0, 120.0),
            ball_cam_blend: 1.0,
            swivel_yaw_rad: 0.0,
            look_back: false,
            shake_intensity: 0.0,
            turntable_angle: 0.55,
            last_toggle_time: -1.0,
            prev_toggle_input: false,
            prev_checking: false,
            in_saccade_transition: false,
            last_eye_delta: Vec3::ZERO,
            telemetry: ActiveVisionTelemetry::default(),
            initialized: false,
        }
    }

    /// Unconditionally toggle between `BallCam` and `CarCam`.
    pub fn toggle_ball_cam(&mut self) {
        self.mode = match self.mode {
            CameraMode::BallCam => CameraMode::CarCam,
            _ => CameraMode::BallCam,
        };
    }

    /// Toggle `BallCam <-> CarCam` while enforcing the `180 ms` human toggle cooldown.
    /// Returns `true` if the toggle took effect.
    pub fn try_toggle_ball_cam(&mut self, now: f64) -> bool {
        if self.last_toggle_time >= 0.0 && (now - self.last_toggle_time) < BALL_CAM_TOGGLE_COOLDOWN_SECS - 1e-9 {
            return false;
        }
        self.toggle_ball_cam();
        self.last_toggle_time = now;
        self.telemetry.toggle_count += 1;
        true
    }

    pub fn add_shake(&mut self, amount: f32) {
        if self.settings.camera_shake {
            self.shake_intensity = (self.shake_intensity + amount).min(1.0);
        }
    }

    /// Advance camera state for one simulation interval `dt` given `world`, focused car, and active vision input.
    pub fn update_match(
        &mut self,
        world: &EventSimWorld,
        focus_car_id: Option<u32>,
        input: ActiveVisionInput,
        dt: f32,
    ) {
        let input = input.sanitized();
        let dt_f64 = (dt.max(0.0)) as f64;
        let prev_eye = self.eye_sim;

        // Rising-edge or cooldown-gated Ball-Cam toggle
        let toggle_edge = input.ball_cam_toggle && !self.prev_toggle_input;
        self.prev_toggle_input = input.ball_cam_toggle;
        if toggle_edge {
            let _ = self.try_toggle_ball_cam(world.time);
        }

        // Track active vision telemetry (CarCam fraction + discrete swivel/look-back checks)
        self.telemetry.total_secs += dt_f64;
        if self.mode == CameraMode::CarCam {
            self.telemetry.car_cam_secs += dt_f64;
        }
        let is_checking = input.look_back || input.swivel_x.abs() > 0.35;
        if is_checking && !self.prev_checking {
            self.telemetry.camera_check_count += 1;
        }
        self.prev_checking = is_checking;

        self.look_back = input.look_back;
        self.shake_intensity = (self.shake_intensity - dt * 2.8).max(0.0);

        if world.phase == MatchPhase::GoalScored {
            self.update_director(&world.ball, &world.arena, dt);
            self.last_eye_delta = self.eye_sim - prev_eye;
            self.in_saccade_transition = false;
            return;
        }

        let Some(car) = focus_car_id
            .and_then(|id| world.cars.iter().find(|c| c.id == id))
            .or_else(|| world.cars.first())
        else {
            self.update_director(&world.ball, &world.arena, dt);
            self.last_eye_delta = self.eye_sim - prev_eye;
            self.in_saccade_transition = false;
            return;
        };

        if car.is_demolished || self.mode == CameraMode::Director {
            self.update_director(&world.ball, &world.arena, dt);
            self.last_eye_delta = self.eye_sim - prev_eye;
            self.in_saccade_transition = false;
            return;
        }

        let target_blend = if self.mode == CameraMode::BallCam { 1.0 } else { 0.0 };
        let blend_rate = clamp(self.settings.transition_speed * 6.5 * dt, 0.0, 1.0);
        self.ball_cam_blend = lerp(self.ball_cam_blend, target_blend, blend_rate);
        self.in_saccade_transition = (self.ball_cam_blend - target_blend).abs() > 0.05;

        // Swivel smoothing (±1.45 rad right-stick horizontal look) with controller deadzone & snap-to-zero.
        let desired_swivel = apply_swivel_deadzone(input.swivel_x) * MAX_SWIVEL_YAW_RAD;
        self.swivel_yaw_rad = lerp(
            self.swivel_yaw_rad,
            desired_swivel,
            clamp(self.settings.swivel_speed * 2.5 * dt, 0.0, 1.0),
        );
        if desired_swivel == 0.0 && self.swivel_yaw_rad.abs() < 1e-3 {
            self.swivel_yaw_rad = 0.0;
        }

        let (car_eye, car_target) = self.compute_car_cam(car);
        let (ball_eye, ball_target) = self.compute_ball_cam(car, &world.ball);

        let mut desired_eye = car_eye.lerp(ball_eye, self.ball_cam_blend);
        let mut desired_target = car_target.lerp(ball_target, self.ball_cam_blend);

        // Apply look-back mirror horizontally around car so both CarCam & BallCam cleanly view behind car
        if self.look_back {
            let eye_off = desired_eye - car.pos;
            desired_eye = car.pos - Vec3::new(eye_off.x, eye_off.y, -eye_off.z);
            let tgt_off = desired_target - car.pos;
            desired_target = car.pos - Vec3::new(tgt_off.x, tgt_off.y, -tgt_off.z);
        }

        // Anti-clip raycast against arena walls/ceiling/floor
        let anchor = car.pos + Vec3::new(0.0, 0.0, 32.0);
        let clamped_eye = self.prevent_wall_clip(&world.arena, anchor, desired_eye);

        // Stiffness-controlled camera follow smoothing
        let follow_alpha = if !self.initialized {
            self.initialized = true;
            1.0
        } else {
            let rate = 8.0 + clamp(self.settings.stiffness, 0.0, 1.0) * 28.0;
            clamp(1.0 - (-rate * dt).exp(), 0.05, 1.0)
        };

        self.eye_sim = self.eye_sim.lerp(clamped_eye, follow_alpha);
        self.target_sim = self.target_sim.lerp(desired_target, clamp(follow_alpha * 1.3, 0.1, 1.0));

        if self.shake_intensity > 1e-3 {
            let t = (world.time * 60.0) as f32 * 0.73;
            let amp = self.shake_intensity * 18.0;
            self.eye_sim += Vec3::new(
                t.sin() * amp,
                (t * 1.37).cos() * amp,
                (t * 2.11).sin() * amp * 0.6,
            );
        }

        self.last_eye_delta = self.eye_sim - prev_eye;
    }

    /// Snap camera immediately to the exact pose for `(car, ball, arena)` with zero lag (e.g. kickoff reset).
    pub fn snap_to_car(&mut self, world: &EventSimWorld, focus_car_id: Option<u32>) {
        self.initialized = false;
        self.swivel_yaw_rad = 0.0;
        self.look_back = false;
        self.ball_cam_blend = if self.mode == CameraMode::BallCam { 1.0 } else { 0.0 };
        self.update_match(world, focus_car_id, ActiveVisionInput::default(), 1.0 / 120.0);
        self.last_eye_delta = Vec3::ZERO;
    }

    fn compute_car_cam(&self, car: &CarState) -> (Vec3, Vec3) {
        let horiz_vel = Vec3::new(car.vel.x, car.vel.y, 0.0);
        let mut dir = if horiz_vel.length() > 140.0 {
            horiz_vel.normalized_or(car.forward())
        } else {
            Vec3::new(car.forward().x, car.forward().y, 0.0).normalized_or(Vec3::Y)
        };

        if self.swivel_yaw_rad.abs() > 1e-3 {
            let (s, c) = self.swivel_yaw_rad.sin_cos();
            dir = Vec3::new(dir.x * c - dir.y * s, dir.x * s + dir.y * c, 0.0).normalized_or(dir);
        }

        let speed_pullback = (car.vel.length() / 2300.0) * (1.0 - self.settings.stiffness) * 55.0;
        let dist = self.settings.distance + speed_pullback;
        let eye = car.pos - dir * dist + Vec3::new(0.0, 0.0, self.settings.height);

        let pitch_rad = self.settings.angle_deg.to_radians();
        let look_ahead =
            dir * 240.0 + Vec3::new(0.0, 0.0, self.settings.height + 240.0 * pitch_rad.tan());
        let target = car.pos + look_ahead;
        (eye, target)
    }

    fn compute_ball_cam(&self, car: &CarState, ball: &BallState) -> (Vec3, Vec3) {
        let to_ball = ball.pos - car.pos;
        let flat = Vec3::new(to_ball.x, to_ball.y, 0.0);
        let mut dir = if flat.length() > 45.0 {
            flat.normalized_or(car.forward())
        } else {
            Vec3::new(car.forward().x, car.forward().y, 0.0).normalized_or(Vec3::Y)
        };

        // Allow right-stick horizontal swivel even while in BallCam (matches Rocket League behavior)
        if self.swivel_yaw_rad.abs() > 1e-3 {
            let (s, c) = self.swivel_yaw_rad.sin_cos();
            dir = Vec3::new(dir.x * c - dir.y * s, dir.x * s + dir.y * c, 0.0).normalized_or(dir);
        }

        let speed_pullback = (car.vel.length() / 2300.0) * (1.0 - self.settings.stiffness) * 45.0;
        let dist = self.settings.distance + speed_pullback;
        let ball_elev = clamp((ball.pos.z - car.pos.z) / 1400.0, 0.0, 1.0);
        let height = lerp(self.settings.height, self.settings.height * 0.42, ball_elev);
        let eye = car.pos - dir * dist + Vec3::new(0.0, 0.0, height.max(30.0));
        let ball_lock_target = ball.pos.lerp(car.pos + Vec3::new(0.0, 0.0, 60.0), 0.14);
        let swiv_abs = self.swivel_yaw_rad.abs();
        let target = if swiv_abs > 0.05 {
            let pitch_rad = self.settings.angle_deg.to_radians();
            let swiv_target =
                car.pos + dir * 240.0 + Vec3::new(0.0, 0.0, height + 240.0 * pitch_rad.tan());
            let swiv_blend = clamp((swiv_abs - 0.05) / 0.40, 0.0, 1.0);
            ball_lock_target.lerp(swiv_target, swiv_blend)
        } else {
            ball_lock_target
        };
        (eye, target)
    }

    fn update_director(&mut self, ball: &BallState, arena: &Arena, dt: f32) {
        let desired_eye = Vec3::new(
            (ball.pos.x * 0.65).clamp(-arena.half_width + 320.0, arena.half_width - 320.0),
            (ball.pos.y - 1150.0).clamp(-arena.half_length + 320.0, arena.half_length - 320.0),
            (ball.pos.z + 520.0).clamp(320.0, arena.ceiling_z - 200.0),
        );
        let alpha = clamp(1.0 - (-5.0 * dt).exp(), 0.05, 1.0);
        self.eye_sim = self.eye_sim.lerp(desired_eye, alpha);
        self.target_sim = self.target_sim.lerp(ball.pos, alpha);
    }

    /// Wall/ceiling/floor anti-clip raycast via `thrive_sim::Arena::raycast_surface`.
    pub fn prevent_wall_clip(&self, arena: &Arena, anchor: Vec3, desired_eye: Vec3) -> Vec3 {
        let diff = desired_eye - anchor;
        let dist = diff.length();
        if dist > 10.0 {
            let dir = diff / dist;
            if let Some((hit_t, _pt, _n)) = arena.raycast_surface(anchor, dir, dist) {
                let safe_t = (hit_t - 24.0).max(40.0).min(dist);
                return anchor + dir * safe_t;
            }
        }
        Vec3::new(
            desired_eye.x.clamp(-arena.half_width + 36.0, arena.half_width - 36.0),
            desired_eye.y.clamp(-arena.half_length + 36.0, arena.half_length - 36.0),
            desired_eye.z.clamp(28.0, arena.ceiling_z - 36.0),
        )
    }

    /// Compute render-space `(view, proj, view_proj, eye_render)` using exact horizontal-to-vertical
    /// 110° FOV conversion (`Spec 05 §2.1`).
    pub fn matrices(&self, aspect: f32) -> (Mat4, Mat4, Mat4, Vec3) {
        let eye_r = sim_to_render_pos(self.eye_sim);
        let target_r = sim_to_render_pos(self.target_sim);
        let view = Mat4::look_at_rh(eye_r, target_r, Vec3::Y);
        let aspect = aspect.max(0.25);
        let h_fov = clamp(self.settings.fov_deg, 60.0, 120.0).to_radians();
        let v_fov = 2.0 * ((h_fov * 0.5).tan() / aspect).atan();
        let proj = Mat4::perspective_rh_vk(v_fov.clamp(0.45, 1.65), aspect, 0.15, 450.0);
        (view, proj, proj * view, eye_r)
    }

    /// Active camera state triplet `(ball_cam_blend, swivel_yaw_rad, look_back_f32)` for `thrive-obs`.
    #[inline]
    pub fn obs_camera_triplet(&self) -> [f32; 3] {
        [
            self.ball_cam_blend,
            self.swivel_yaw_rad,
            if self.look_back { 1.0 } else { 0.0 },
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::frustum::is_entity_visible_with_vp;

    #[test]
    fn ball_cam_deadzone_keeps_high_aerial_ball_visible() {
        let mut world = EventSimWorld::new_standard_match(1);
        world.cars[0].pos = Vec3::new(0.0, 0.0, 17.0);
        world.cars[0].vel = Vec3::ZERO;
        world.ball.pos = Vec3::new(0.0, 700.0, 1400.0);
        world.ball.vel = Vec3::ZERO;

        let mut cam = CameraController::default();
        cam.snap_to_car(&world, Some(world.cars[0].id));
        // Previously any tiny BF16 Beta residual (> 0.0007) dropped BallCam vertical pitch to -1.88 deg,
        // hiding every high aerial ball above the top of the 110 deg frustum.
        let dt = 8.0 / 120.0;
        for _ in 0..8 {
            world.time += dt as f64;
            cam.update_match(
                &world,
                Some(world.cars[0].id),
                ActiveVisionInput {
                    ball_cam_toggle: false,
                    swivel_x: 0.04,
                    look_back: false,
                },
                dt,
            );
        }
        assert_eq!(cam.swivel_yaw_rad, 0.0);
        let (_, _, vp, _) = cam.matrices(DEFAULT_ASPECT_RATIO);
        let vis = is_entity_visible_with_vp(
            cam.eye_sim,
            &vp,
            &world.arena,
            world.ball.pos,
            world.ball.radius + 8.0,
        );
        assert!(vis.in_fov, "high aerial ball must stay visible in BallCam inside deadzone");
    }

    #[test]
    fn swivel_deadzone_is_antisymmetric_and_snaps_back() {
        assert_eq!(apply_swivel_deadzone(0.0), 0.0);
        assert_eq!(apply_swivel_deadzone(SWIVEL_DEADZONE), 0.0);
        assert_eq!(apply_swivel_deadzone(-SWIVEL_DEADZONE), 0.0);
        let p = apply_swivel_deadzone(0.56);
        let n = apply_swivel_deadzone(-0.56);
        assert!((p + n).abs() < 1e-6 && (p - 0.5).abs() < 1e-6);
        assert!((apply_swivel_deadzone(1.0) - 1.0).abs() < 1e-6);

        let mut world = EventSimWorld::new_standard_match(1);
        let mut cam = CameraController::default();
        cam.snap_to_car(&world, Some(world.cars[0].id));
        let dt = 8.0 / 120.0;
        cam.update_match(
            &world,
            Some(world.cars[0].id),
            ActiveVisionInput {
                ball_cam_toggle: false,
                swivel_x: 0.9,
                look_back: false,
            },
            dt,
        );
        assert!(cam.swivel_yaw_rad > 0.5);
        for _ in 0..10 {
            world.time += dt as f64;
            cam.update_match(&world, Some(world.cars[0].id), ActiveVisionInput::default(), dt);
        }
        assert_eq!(cam.swivel_yaw_rad, 0.0);
    }
}
