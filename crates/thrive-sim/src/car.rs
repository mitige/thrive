use crate::arena::{Arena, Team};
use crate::constants::*;
use serde::{Deserialize, Serialize};
use thrive_math::{Mat3, Obb, Vec3, clamp, exp_so3};

/// Continuous + binary Rocket League car controls.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct CarControls {
    pub throttle: f32,
    pub steer: f32,
    pub pitch: f32,
    pub yaw: f32,
    pub roll: f32,
    pub jump: bool,
    pub boost: bool,
    pub handbrake: bool,
}

impl CarControls {
    #[inline]
    pub fn sanitized(self) -> Self {
        let clean = |v: f32| if v.is_finite() { clamp(v, -1.0, 1.0) } else { 0.0 };
        Self {
            throttle: clean(self.throttle),
            steer: clean(self.steer),
            pitch: clean(self.pitch),
            yaw: clean(self.yaw),
            roll: clean(self.roll),
            jump: self.jump,
            boost: self.boost,
            handbrake: self.handbrake,
        }
    }
}

/// Event-driven contact regime (`Spec 01 §4.2`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[repr(u8)]
pub enum ContactMode {
    /// Airborne and clear of arena/ball: long analytical / Rodrigues-midpoint jumps!
    Ballistic = 0,
    /// Four wheels on flat floor with low steering: relaxed contact cadence.
    FlatCruise = 1,
    /// Turning, climbing 256 uu coves, dribbling, wavedashing, or colliding: curvature-adaptive micro-step.
    #[default]
    ActiveContact = 2,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CarState {
    pub id: u32,
    pub team: Team,
    pub hitbox: HitboxPreset,

    // Kinematics
    pub pos: Vec3,
    pub vel: Vec3,
    pub rot: Mat3,
    pub ang_vel: Vec3,

    // Contact / suspension
    pub on_ground: bool,
    pub wheels_on_surface: u8,
    pub surface_normal: Vec3,
    pub contact_mode: ContactMode,
    pub wheels_contact_avg: f32,

    // Continuous-time jump / dodge / flip-reset mechanics
    pub has_jumped: bool,
    pub is_holding_jump: bool,
    pub jump_time: f64,
    pub has_double_jumped: bool,
    pub has_flipped: bool,
    pub can_flip: bool,
    /// Counts up to `CAR_FLIP_TIMER_MAX` (1.25s) after jump release; `< 0.0` means unlimited (ceiling / flip reset).
    pub flip_timer: f64,
    pub is_flipping: bool,
    pub flip_time: f64,
    pub flip_torque_local: Vec3,
    pub prev_jump_input: bool,
    pub got_flip_reset: bool,
    pub has_flip_reset: bool,
    pub air_time_since_jump: f64,
    pub boost_time: f64,
    pub auto_flip_timer: f64,
    pub auto_flip_torque_scale: f32,
    pub dodge_deadzone: f32,

    // Boost / supersonic / handbrake
    pub boost: f32,
    pub is_boosting: bool,
    pub is_supersonic: bool,
    pub supersonic_timer: f64,
    pub handbrake_blend: f32,

    // Demolition / respawn
    pub is_demolished: bool,
    pub respawn_at: f64,

    // Continuous-time `ExtraForce` cooldown timestamp (`Spec 01 §3.3`)
    pub extra_force_ready_at: f64,
    /// RocketSim `BUMP_COOLDOWN_TIME = 0.25 s` per-attacker bump cooldown timestamp.
    pub bump_ready_at: f64,
    pub last_time: f64,
    pub controls: CarControls,
}

impl CarState {
    pub fn new(id: u32, team: Team, hitbox: HitboxPreset) -> Self {
        Self {
            id,
            team,
            hitbox,
            pos: Vec3::new(0.0, 0.0, hitbox.resting_height()),
            vel: Vec3::ZERO,
            rot: Mat3::IDENTITY,
            ang_vel: Vec3::ZERO,
            on_ground: true,
            wheels_on_surface: 4,
            surface_normal: Vec3::Z,
            contact_mode: ContactMode::ActiveContact,
            wheels_contact_avg: 1.0,
            has_jumped: false,
            is_holding_jump: false,
            jump_time: 0.0,
            has_double_jumped: false,
            has_flipped: false,
            can_flip: true,
            flip_timer: -1.0,
            is_flipping: false,
            flip_time: 0.0,
            flip_torque_local: Vec3::ZERO,
            prev_jump_input: false,
            got_flip_reset: false,
            has_flip_reset: false,
            air_time_since_jump: 0.0,
            boost_time: 0.0,
            auto_flip_timer: 0.0,
            auto_flip_torque_scale: 0.0,
            dodge_deadzone: CAR_DODGE_DEADZONE,
            boost: CAR_BOOST_START,
            is_boosting: false,
            is_supersonic: false,
            supersonic_timer: 0.0,
            handbrake_blend: 0.0,
            is_demolished: false,
            respawn_at: 0.0,
            extra_force_ready_at: 0.0,
            bump_ready_at: 0.0,
            last_time: 0.0,
            controls: CarControls::default(),
        }
    }

    pub fn spawn_at(&mut self, pos: Vec3, yaw: f32, start_boost: f32, now: f64) {
        self.pos = Vec3::new(pos.x, pos.y, self.hitbox.resting_height().max(pos.z));
        self.vel = Vec3::ZERO;
        self.rot = Mat3::from_yaw(yaw);
        self.ang_vel = Vec3::ZERO;
        self.on_ground = true;
        self.wheels_on_surface = 4;
        self.surface_normal = Vec3::Z;
        self.contact_mode = ContactMode::ActiveContact;
        self.wheels_contact_avg = 1.0;
        self.has_jumped = false;
        self.is_holding_jump = false;
        self.jump_time = 0.0;
        self.has_double_jumped = false;
        self.has_flipped = false;
        self.can_flip = true;
        self.flip_timer = -1.0;
        self.is_flipping = false;
        self.flip_time = 0.0;
        self.flip_torque_local = Vec3::ZERO;
        self.prev_jump_input = false;
        self.got_flip_reset = false;
        self.has_flip_reset = false;
        self.air_time_since_jump = 0.0;
        self.boost_time = 0.0;
        self.auto_flip_timer = 0.0;
        self.auto_flip_torque_scale = 0.0;
        self.boost = clamp(start_boost, 0.0, CAR_BOOST_MAX);
        self.is_boosting = false;
        self.is_supersonic = false;
        self.supersonic_timer = 0.0;
        self.handbrake_blend = 0.0;
        self.is_demolished = false;
        self.respawn_at = 0.0;
        self.extra_force_ready_at = 0.0;
        self.bump_ready_at = 0.0;
        self.last_time = now;
    }

    #[inline]
    pub fn obb(&self) -> Obb {
        let offset_world = self.rot.mul_vec3(self.hitbox.hitbox_offset());
        Obb {
            center: self.pos + offset_world,
            half_extents: self.hitbox.half_extents(),
            rot: self.rot,
        }
    }

    #[inline]
    pub fn forward(&self) -> Vec3 {
        self.rot.col(0)
    }

    #[inline]
    pub fn left(&self) -> Vec3 {
        self.rot.col(1)
    }

    #[inline]
    pub fn right(&self) -> Vec3 {
        -self.rot.col(1)
    }

    #[inline]
    pub fn up(&self) -> Vec3 {
        self.rot.col(2)
    }

    #[inline]
    pub fn forward_speed(&self) -> f32 {
        self.vel.dot(self.forward())
    }

    pub fn grant_flip_reset(&mut self) {
        self.has_jumped = false;
        self.has_double_jumped = false;
        self.has_flipped = false;
        self.can_flip = true;
        self.flip_timer = -1.0;
        self.air_time_since_jump = 0.0;
        self.got_flip_reset = true;
        self.has_flip_reset = true;
    }

    /// Exact REA-verified (`0x140e735f0`) continuous linear flip-cancel factor.
    #[inline]
    pub fn flip_cancel_scale(dodge_pitch_torque: f32, pitch_input: f32) -> f32 {
        if dodge_pitch_torque < 0.0 {
            1.0 - pitch_input.clamp(0.0, 1.0)
        } else if dodge_pitch_torque > 0.0 {
            1.0 + pitch_input.clamp(-1.0, 0.0)
        } else {
            1.0
        }
    }

    /// Compute the next exact scheduled mechanics timer boundary (`Spec 01 §4`), if any.
    pub fn next_mechanics_boundary(&self, now: f64) -> Option<(f64, crate::event::EventKind)> {
        use crate::event::EventKind;
        let mut best: Option<(f64, EventKind)> = None;
        let mut consider = |rem: f64, kind: EventKind| {
            if rem > 1e-6 {
                let t = now + rem;
                if best.map(|(bt, _)| t < bt).unwrap_or(true) {
                    best = Some((t, kind));
                }
            }
        };

        if self.is_demolished && self.respawn_at > now {
            consider(self.respawn_at - now, EventKind::DemoRespawn);
            return best;
        }
        if self.is_holding_jump {
            if self.jump_time < CAR_JUMP_MIN_TIME {
                consider(CAR_JUMP_MIN_TIME - self.jump_time, EventKind::JumpMinEnd);
            }
            if self.jump_time < CAR_JUMP_HOLD_MAX_TIME {
                consider(CAR_JUMP_HOLD_MAX_TIME - self.jump_time, EventKind::JumpHoldEnd);
            }
        }
        if self.has_jumped && !self.is_holding_jump && self.can_flip && self.flip_timer >= 0.0 {
            consider(CAR_FLIP_TIMER_MAX - self.flip_timer, EventKind::FlipWindowExpire);
        }
        if self.has_flipped {
            if self.flip_time < CAR_DODGE_Z_DAMP_START {
                consider(CAR_DODGE_Z_DAMP_START - self.flip_time, EventKind::DodgeZDampStart);
            } else if self.flip_time < CAR_DODGE_Z_DAMP_END {
                consider(CAR_DODGE_Z_DAMP_END - self.flip_time, EventKind::DodgeZDampEnd);
            }
            if self.flip_time < CAR_DODGE_TORQUE_TIME {
                consider(CAR_DODGE_TORQUE_TIME - self.flip_time, EventKind::DodgeTorqueEnd);
            }
            let pitchlock_end = CAR_DODGE_TORQUE_TIME + CAR_FLIP_PITCHLOCK_EXTRA_TIME;
            if self.flip_time < pitchlock_end {
                consider(pitchlock_end - self.flip_time, EventKind::FlipPitchlockEnd);
            }
        }
        if self.is_boosting {
            if self.boost_time < CAR_BOOST_MIN_TIME {
                consider(CAR_BOOST_MIN_TIME - self.boost_time, EventKind::BoostMinEnd);
            }
            if self.boost > 0.05 {
                consider(
                    (self.boost / CAR_BOOST_CONSUMPTION) as f64,
                    EventKind::BoostEmpty,
                );
            }
        }
        // RocketSim count-up hysteresis: the 2100-maintain window ends when the supersonic
        // timer reaches CAR_SUPERSONIC_GRACE_TIME (1 s), not a countdown from entry.
        if self.is_supersonic
            && self.vel.length() < CAR_SUPERSONIC_ENTER
            && self.supersonic_timer < CAR_SUPERSONIC_GRACE_TIME
        {
            consider(CAR_SUPERSONIC_GRACE_TIME - self.supersonic_timer, EventKind::SupersonicGraceEnd);
        }
        if self.auto_flip_timer > 0.0 {
            consider(self.auto_flip_timer, EventKind::AutoFlipEnd);
        }
        best
    }

    /// Adaptive contact-island step size (`Spec 01 §4.2`).
    /// Airborne cars clear of the arena jump up to `25–150 ms` analytically!
    pub fn recommended_step_dt(&self, arena: &Arena, ball_pos: Vec3) -> f64 {
        if self.is_demolished {
            return 0.5;
        }
        let speed = (self.vel.length() as f64).max(100.0);
        let (d_arena, _, local_r) = arena.sdf_clearance_and_normal(self.pos);
        let d_ball = self.pos.distance(ball_pos) - BALL_RADIUS_SOCCAR - self.hitbox.half_extents().length();
        let clearance = d_arena.min(d_ball);

        if !self.on_ground && clearance > 90.0 && !self.is_holding_jump && !self.is_flipping && self.auto_flip_timer <= 0.0 {
            // Pure ballistic flight far from contacts: analytical Rodrigues-midpoint sub-window
            let ang_mag = self.ang_vel.length() as f64;
            let rot_bound: f64 = if ang_mag > 0.5 { 0.035 } else { 0.120 };
            let toi_bound = ((clearance as f64 - 60.0) / (speed + 650.0)).max(0.008_333);
            return rot_bound.min(toi_bound).clamp(0.008_333, 0.120);
        }

        if self.on_ground && self.surface_normal.z > 0.99 && self.controls.steer.abs() < 0.02 && d_ball > 250.0 {
            // Flat straight cruise
            return 0.008_333;
        }

        // Active contact island (curvature-adaptive for 256 uu wall coves!)
        let r_local = (local_r as f64).max(120.0);
        let dt_curv = r_local / (40.0 * speed);
        dt_curv.min(0.008_333).clamp(0.001, 0.008_333)
    }

    /// Exact analytical exponential update for a single angular axis `dw/dt = a - d * w`.
    #[inline]
    fn exp_axis(w0: f32, accel: f32, damp: f32, dt: f32) -> f32 {
        if damp > 1e-6 {
            let eq = accel / damp;
            eq + (w0 - eq) * (-damp * dt).exp()
        } else {
            w0 + accel * dt
        }
    }

    /// Advance car physics across continuous interval `dt_f64` using semigroup-exact `exp(-k*dt)`
    /// integrators and REA-verified Rocket League mechanics. Returns `(did_jump, did_dodge)`.
    pub fn step_continuous(
        &mut self,
        mut ctrl: CarControls,
        arena: &Arena,
        curves: &PhysicsCurves,
        gravity_z: f32,
        unlimited_boost: bool,
        kickoff_frozen: bool,
        dt_f64: f64,
    ) -> (bool, bool) {
        self.got_flip_reset = false;
        let dt = dt_f64 as f32;
        self.last_time += dt_f64;

        if self.is_demolished || dt <= 0.0 {
            self.is_boosting = false;
            return (false, false);
        }

        ctrl = ctrl.sanitized();
        if kickoff_frozen {
            self.controls = ctrl;
            self.is_boosting = false;
            return (false, false);
        }
        self.controls = ctrl;

        let mut did_jump = false;
        let mut did_dodge = false;

        // 1. 4-Wheel suspension raycasts (`RAY_HEADROOM = 24 uu`)
        let anchors = self.hitbox.wheel_anchors();
        let rest_h = self.hitbox.resting_height();
        let was_on_ground = self.on_ground;
        let up_now = self.up();
        let on_ceiling = was_on_ground && up_now.z < -0.5;
        let susp_len = if on_ceiling {
            rest_h + 5.0
        } else if was_on_ground {
            rest_h + 22.0
        } else {
            rest_h + 2.0
        };
        let max_chassis_h = if on_ceiling {
            rest_h + 6.0
        } else if was_on_ground {
            rest_h + 24.0
        } else {
            rest_h + 4.2
        };
        let max_outward_vn = if was_on_ground && !self.has_jumped { 320.0 } else { 60.0 };
        let min_up_dot = if was_on_ground { 0.25 } else { 0.55 };
        let down = -up_now;
        let mut contact_count: u8 = 0;
        let mut avg_normal = Vec3::ZERO;
        let mut sum_height = 0.0_f32;
        let mut min_height = f32::INFINITY;
        let mut wheel_contacts = [(false, Vec3::ZERO); 4];

        let launching_away = (self.is_holding_jump && self.jump_time < 0.08 && self.vel.dot(up_now) > 20.0)
            || (self.has_jumped && self.air_time_since_jump < 0.04 && self.vel.dot(up_now) > 20.0);
        if !launching_away && self.auto_flip_timer <= 0.0 {
            for (w_idx, local_anchor) in anchors.iter().copied().enumerate() {
                let world_anchor = self.pos + self.rot.mul_vec3(local_anchor);
                let ray_origin = world_anchor + up_now * RAY_HEADROOM;
                if let Some((raw_dist, _pt, normal)) =
                    arena.raycast_surface(ray_origin, down, susp_len + RAY_HEADROOM)
                {
                    let dist = raw_dist - RAY_HEADROOM;
                    let outward_vn = if was_on_ground {
                        self.vel.dot(up_now)
                    } else {
                        self.vel.dot(normal)
                    };
                    if normal.dot(up_now) > min_up_dot && outward_vn <= max_outward_vn {
                        let chassis_h = dist + 2.0 - local_anchor.z;
                        if chassis_h <= max_chassis_h {
                            contact_count += 1;
                            avg_normal += normal;
                            sum_height += chassis_h;
                            wheel_contacts[w_idx] = (true, normal);
                            if chassis_h < min_height {
                                min_height = chassis_h;
                            }
                        }
                    }
                }
            }
        }

        self.wheels_on_surface = contact_count;
        self.wheels_contact_avg =
            0.7 * self.wheels_contact_avg + 0.3 * (contact_count as f32 * 0.25);
        self.on_ground = contact_count >= 3;

        let mut curve_ang_vel = Vec3::ZERO;
        if self.on_ground {
            let n = avg_normal.normalized_or(Vec3::Z);
            self.surface_normal = n;
            self.has_jumped = false;
            self.is_holding_jump = false;
            self.jump_time = 0.0;
            self.has_double_jumped = false;
            self.has_flipped = false;
            self.can_flip = true;
            self.flip_timer = -1.0;
            self.is_flipping = false;
            self.flip_time = 0.0;
            self.flip_torque_local = Vec3::ZERO;
            self.air_time_since_jump = 0.0;
            self.auto_flip_timer = 0.0;
            self.has_flip_reset = false;

            let target_h = if min_height < rest_h {
                min_height
            } else {
                sum_height / (contact_count as f32)
            };
            let height_err = rest_h - target_h;
            if height_err > 0.0 || n.z > -0.35 {
                let snap_rate = if height_err > 0.0 { 110.0 } else { 58.0 };
                let snap = 1.0 - (-snap_rate * dt).exp();
                self.pos += n * (height_err * snap);
            }

            let vel_into = self.vel.dot(n);
            if vel_into < 0.0
                || (n.z > -0.35
                    && ((!was_on_ground && vel_into < 45.0)
                        || (was_on_ground && vel_into < 160.0)))
            {
                self.vel -= n * vel_into;
            }

            // Continuous-time surface alignment (eliminating `step_angle / dt` singularity!)
            let old_up = self.up();
            let dot_up = clamp(old_up.dot(n), -1.0, 1.0);
            if dot_up < 0.99999 {
                let full_angle = dot_up.acos();
                let axis = old_up.cross(n).normalized_or(self.left());
                let align_rate = if was_on_ground { 240.0 } else { 64.0 };
                let step_angle = full_angle * (1.0 - (-align_rate * dt).exp());
                let align_rot = Mat3::from_axis_angle(axis, step_angle);
                self.rot = (align_rot * self.rot).orthonormalize();
                if was_on_ground && n.z > -0.35 {
                    self.vel = align_rot.mul_vec3(self.vel);
                }
                if was_on_ground {
                    curve_ang_vel =
                        (axis * (align_rate * full_angle)).clamp_length(CAR_MAX_ANG_VEL);
                }
            }
            let new_up = self.up();
            let yaw_keep = self.ang_vel.dot(new_up);
            self.ang_vel = (new_up * (yaw_keep * (-10.0 * dt).exp()) + curve_ang_vel)
                .clamp_length(CAR_MAX_ANG_VEL);
        } else if was_on_ground && !self.has_jumped {
            self.flip_timer = -1.0;
            self.can_flip = true;
        }

        // 2. Handbrake blend (RocketSim POWERSLIDE_RISE_RATE = 5, FALL_RATE = 2)
        let hb_rate = if ctrl.handbrake { POWERSLIDE_RISE_RATE } else { -POWERSLIDE_FALL_RATE };
        self.handbrake_blend = clamp(self.handbrake_blend + hb_rate * dt, 0.0, 1.0);

        // 3. Jump / Hold-Jump / FlipCar / Double Jump / Directional Dodge
        let jump_pressed = ctrl.jump && !self.prev_jump_input;
        self.prev_jump_input = ctrl.jump;

        let pre_obb = self.obb();
        let pre_eff_z = pre_obb.rot.col(0).z.abs() * pre_obb.half_extents.x
            + pre_obb.rot.col(1).z.abs() * pre_obb.half_extents.y
            + pre_obb.rot.col(2).z.abs() * pre_obb.half_extents.z;
        let roof_or_side_near_floor = !self.on_ground
            && !self.is_flipping
            && self.up().z < 0.08
            && pre_obb.center.z <= pre_eff_z + 4.5
            && self.vel.z.abs() < 45.0
            && (!self.has_jumped
                || !self.can_flip
                || self.air_time_since_jump > 0.25
                || self.up().z < -0.35);

        let mut jump_fired = false;
        if self.on_ground {
            if jump_pressed {
                self.vel += self.up() * CAR_JUMP_IMMEDIATE_VEL;
                self.vel += self.up() * (CAR_JUMP_ACCEL * CAR_JUMP_PRE_MIN_ACCEL_SCALE * dt);
                self.on_ground = false;
                self.wheels_on_surface = 0;
                jump_fired = true;
                self.has_jumped = true;
                self.is_holding_jump = true;
                self.jump_time = dt_f64;
                self.flip_timer = 0.0;
                self.air_time_since_jump = 0.0;
                self.can_flip = true;
                did_jump = true;
            }
        } else {
            if self.is_holding_jump {
                if (ctrl.jump || self.jump_time < CAR_JUMP_MIN_TIME)
                    && self.jump_time < CAR_JUMP_HOLD_MAX_TIME
                {
                    let hold_dt = dt_f64.min(CAR_JUMP_HOLD_MAX_TIME - self.jump_time);
                    let scale = if self.jump_time < CAR_JUMP_MIN_TIME {
                        CAR_JUMP_PRE_MIN_ACCEL_SCALE
                    } else {
                        1.0
                    };
                    self.vel += self.up() * (CAR_JUMP_ACCEL * scale * hold_dt as f32);
                    self.jump_time += dt_f64;
                    if self.jump_time >= CAR_JUMP_HOLD_MAX_TIME {
                        self.is_holding_jump = false;
                    }
                } else {
                    self.is_holding_jump = false;
                }
            } else if self.has_jumped {
                self.jump_time += dt_f64;
            }

            if self.has_jumped && !self.is_holding_jump && self.flip_timer >= 0.0 {
                self.flip_timer += dt_f64;
                self.air_time_since_jump += dt_f64;
                if self.flip_timer > CAR_FLIP_TIMER_MAX {
                    self.can_flip = false;
                }
            }

            // RocketSim `Car::_UpdateAutoFlip`: chassis world contact (near-floor proxy) +
            // genuinely roof-down (`up.z < -0.5`, preventing gimbal-lock nose-stand misfires
            // where `atan2(0, -0.09) = π`) + `|roll| > 2.8 rad` + jump press → impulse 200 along
            // `-up`, timer `0.4 * |roll| / π`, constant 50 rad/s^2 roll torque back toward upright.
            let roll_now = self.left().z.atan2(self.up().z);
            if roof_or_side_near_floor
                && jump_pressed
                && self.auto_flip_timer <= 0.0
                && self.up().z < -0.5
                && roll_now.abs() > CAR_AUTOFLIP_ROLL_THRESH
            {
                self.vel -= self.up() * CAR_AUTOFLIP_IMPULSE;
                self.is_flipping = false;
                // Expire any prior flip instead of resetting to 0.0 so finishing auto-flip
                // never re-triggers a phantom second dodge-torque spiral when `has_flipped`.
                self.flip_time = CAR_DODGE_TORQUE_TIME + CAR_FLIP_PITCHLOCK_EXTRA_TIME;
                self.flip_torque_local = Vec3::ZERO;
                self.is_holding_jump = false;
                self.auto_flip_timer =
                    CAR_AUTOFLIP_TIME * (roll_now.abs() as f64 / core::f64::consts::PI);
                // thrive frame is Y-left: positive local roll rate lifts the LEFT side,
                // so correcting roll θ needs local_ang.x of sign -θ (RocketSim uses +θ in Y-right).
                self.auto_flip_torque_scale = if roll_now > 0.0 { -1.0 } else { 1.0 };
                did_jump = true;
            } else if jump_pressed
                && self.auto_flip_timer <= 0.0
                && self.can_flip
                && !self.has_double_jumped
                && !self.has_flipped
            {
                self.is_holding_jump = false;
                self.has_flip_reset = false;
                let dodge_input_mag = ctrl.pitch.abs() + ctrl.yaw.abs() + ctrl.roll.abs();
                let deadzone = self.dodge_deadzone.clamp(0.1, 0.95);
                if dodge_input_mag >= deadzone {
                    let side_sum = ctrl.yaw + ctrl.roll;
                    let is_stall = side_sum.abs() < 0.1 && ctrl.pitch.abs() < 0.1;
                    let mut dodge_dir_2d = if is_stall {
                        Vec3::ZERO
                    } else {
                        Vec3::new(ctrl.pitch, -side_sum, 0.0).normalized_or(Vec3::ZERO)
                    };
                    let flip_axis = if is_stall {
                        Vec3::ZERO
                    } else {
                        Vec3::new(side_sum, ctrl.pitch, 0.0).normalized_or(Vec3::ZERO)
                    };
                    if dodge_dir_2d.x.abs() < 0.1 {
                        dodge_dir_2d.x = 0.0;
                    }
                    if dodge_dir_2d.y.abs() < 0.1 {
                        dodge_dir_2d.y = 0.0;
                    }

                    if dodge_dir_2d.length_sq() > 1e-4 {
                        let flat_fwd = if self.forward().length_xy() > 0.05 {
                            Vec3::new(self.forward().x, self.forward().y, 0.0)
                                .normalized_or(Vec3::X)
                        } else {
                            Vec3::new(self.up().x, self.up().y, 0.0).normalized_or(Vec3::X)
                        };
                        let flat_left = Vec3::new(-flat_fwd.y, flat_fwd.x, 0.0);

                        let fwd_speed = self.vel.dot(flat_fwd);
                        let speed_ratio = (fwd_speed.abs() / CAR_MAX_SPEED).clamp(0.0, 1.0);
                        let backward_dodge = if fwd_speed.abs() < 100.0 {
                            dodge_dir_2d.x < 0.0
                        } else {
                            (dodge_dir_2d.x >= 0.0) != (fwd_speed >= 0.0)
                        };
                        let fwd_scale = if backward_dodge {
                            (1.0 + (FLIP_BACKWARD_IMPULSE_MAX_SPEED_SCALE - 1.0) * speed_ratio)
                                * FLIP_BACKWARD_IMPULSE_SCALE_X
                        } else {
                            1.0 + (FLIP_FORWARD_IMPULSE_MAX_SPEED_SCALE - 1.0) * speed_ratio
                        };
                        let side_scale =
                            1.0 + (FLIP_SIDE_IMPULSE_MAX_SPEED_SCALE - 1.0) * speed_ratio;
                        let impulse_vec = flat_fwd * (dodge_dir_2d.x * CAR_DODGE_IMPULSE * fwd_scale)
                            + flat_left * (dodge_dir_2d.y * CAR_DODGE_IMPULSE * side_scale);
                        self.vel += impulse_vec;
                    }

                    self.is_flipping = true;
                    self.flip_time = 0.0;
                    self.flip_torque_local = flip_axis;
                    self.has_flipped = true;
                    self.can_flip = false;
                    did_dodge = true;
                } else {
                    self.vel += self.up() * CAR_DOUBLE_JUMP_VEL;
                    self.has_double_jumped = true;
                    self.can_flip = false;
                    did_jump = true;
                }
            }
        }

        // 4. Gravity + RocketSim sticky force:
        //    scale = 0.5 + (full_stick ? (1 - |n.z|) : 0); accel = gravity_z * scale along n.
        //    full_stick = effective throttle != 0 (boost forces throttle 1) OR |forward speed| > 25.
        //    Floor/ceiling: 325 uu/s^2; vertical wall at speed/throttle: 975 uu/s^2.
        let old_vel = self.vel;
        if self.on_ground {
            let grav = Vec3::new(0.0, 0.0, gravity_z);
            let boosting_with_fuel = (ctrl.boost
                || (self.is_boosting && self.boost_time < CAR_BOOST_MIN_TIME))
                && (unlimited_boost || self.boost > 0.05);
            let real_throttle = if boosting_with_fuel { 1.0 } else { ctrl.throttle };
            let full_stick = real_throttle.abs() > 0.01
                || self.vel.dot(self.forward()).abs() > STICKY_FULL_STICK_SPEED;
            let sticky_scale = STICKY_BASE_SCALE
                + if full_stick { 1.0 - self.surface_normal.z.abs() } else { 0.0 };
            let sticky_mag = -gravity_z * sticky_scale;
            self.vel += (grav - self.surface_normal * sticky_mag) * dt;
        } else {
            self.vel.z += gravity_z * dt;
        }

        // 5. Ground driving vs Aerial control (all semigroup-exact exponential decays!)
        let fwd = self.forward();
        let left = self.left();
        let up = self.up();
        let fwd_speed = self.vel.dot(fwd);
        let lat_speed = self.vel.dot(left);

        if self.on_ground {
            let boosting_with_fuel = (ctrl.boost
                || (self.is_boosting && self.boost_time < CAR_BOOST_MIN_TIME))
                && (unlimited_boost || self.boost > 0.05);
            let th = if boosting_with_fuel { 1.0 } else { ctrl.throttle };
            if th.abs() > 0.01 {
                if fwd_speed * th < -50.0 {
                    self.vel += fwd * (th.signum() * CAR_BRAKE_ACCEL * dt);
                } else if fwd_speed.abs() < CAR_MAX_THROTTLE_SPEED || (fwd_speed * th < 0.0) {
                    let accel = curves.throttle_accel.eval(fwd_speed.abs());
                    let next_fwd = fwd_speed + th * accel * dt;
                    let clamped_delta = if th > 0.0 {
                        next_fwd.min(CAR_MAX_THROTTLE_SPEED.max(fwd_speed)) - fwd_speed
                    } else {
                        next_fwd.max((-CAR_MAX_THROTTLE_SPEED).min(fwd_speed)) - fwd_speed
                    };
                    self.vel += fwd * clamped_delta;
                }
            } else {
                let decel = (CAR_COAST_DECEL * dt).min(fwd_speed.abs());
                self.vel -= fwd * (fwd_speed.signum() * decel);
            }

            let grip = 26.0 * (1.0 - self.handbrake_blend * 0.88);
            let lat_damped = lat_speed * (-grip * dt).exp();
            self.vel += left * (lat_damped - lat_speed);

            let speed_abs = fwd_speed.abs();
            let norm_curv = curves.steer_curvature.eval(speed_abs);
            let drift_curv = curves.drift_curvature.eval(speed_abs);
            let curv = norm_curv + (drift_curv - norm_curv) * self.handbrake_blend;
            let dir_sign = if fwd_speed >= -10.0 { 1.0 } else { -1.0 };
            let target_yaw_rate = (-ctrl.steer * curv * speed_abs.min(CAR_MAX_SPEED) * dir_sign)
                .clamp(-CAR_MAX_ANG_VEL, CAR_MAX_ANG_VEL);
            let cur_yaw_rate = self.ang_vel.dot(up);
            let steer_blend = 1.0 - (-95.0 * dt).exp();
            let yaw_rate = cur_yaw_rate + (target_yaw_rate - cur_yaw_rate) * steer_blend;
            let steer_rot = Mat3::from_axis_angle(up, yaw_rate * dt);
            self.rot = (steer_rot * self.rot).orthonormalize();
            let ang_blend = 1.0 - (-32.0 * dt).exp();
            let reported_yaw = cur_yaw_rate + (target_yaw_rate - cur_yaw_rate) * ang_blend;
            self.ang_vel = (up * reported_yaw + curve_ang_vel).clamp_length(CAR_MAX_ANG_VEL);
            let vel_track = 1.0 - self.handbrake_blend * 0.90;
            if vel_track > 0.01 && yaw_rate.abs() > 1e-5 {
                let vel_rot = Mat3::from_axis_angle(up, yaw_rate * dt * vel_track);
                self.vel = vel_rot.mul_vec3(self.vel);
            }
        } else {
            let mut local_ang = self.rot.transpose_mul_vec3(self.ang_vel);
            let max_ang_vel = CAR_MAX_ANG_VEL;
            let was_auto_flipping = self.auto_flip_timer > 0.0;

            let roll_in = if ctrl.roll.abs() > 0.05 {
                ctrl.roll
            } else if ctrl.handbrake {
                ctrl.yaw
            } else {
                0.0
            };
            let yaw_in = if ctrl.handbrake && ctrl.roll.abs() <= 0.05 {
                0.0
            } else {
                ctrl.yaw
            };

            let flip_total_time = CAR_DODGE_TORQUE_TIME + CAR_FLIP_PITCHLOCK_EXTRA_TIME;
            // RocketSim: stick air control & air throttle only run with ZERO wheels in contact
            // (`updateAirControl = numWheelsInContact == 0`); flip dodge torque is exempt.
            let air_control_ok = contact_count == 0;
            if self.auto_flip_timer > 0.0 {
                // RocketSim: constant 50 rad/s^2 roll torque for the full timer, no air control,
                // no early exit, standard 5.5 rad/s clamp.
                self.auto_flip_timer = (self.auto_flip_timer - dt_f64).max(0.0);
                local_ang.x += self.auto_flip_torque_scale * CAR_AUTOFLIP_TORQUE * dt;
            } else if self.has_flipped && self.flip_time < flip_total_time {
                self.flip_time += dt_f64;
                self.is_flipping = self.flip_time < CAR_DODGE_TORQUE_TIME;

                // Semigroup-exact dodge Z damping: `exp(-51.693954 * dt)`
                if self.flip_time <= CAR_DODGE_TORQUE_TIME
                    && self.flip_time >= CAR_DODGE_Z_DAMP_START
                    && (self.vel.z < 0.0 || self.flip_time < CAR_DODGE_Z_DAMP_END)
                {
                    self.vel.z *= (-CAR_DODGE_Z_DAMP_RATE * dt_f64).exp() as f32;
                }

                // Wavedash wheel-slam arrest
                let mut wavedash_arrested = false;
                if self.is_flipping && contact_count >= 1 && self.flip_time < 0.20 {
                    let avg_n = avg_normal.normalized_or(Vec3::Z);
                    if self.up().dot(avg_n) > 0.65 {
                        let n_local = self.rot.transpose_mul_vec3(avg_n);
                        let mut slam_count = 0u8;
                        for (w_idx, &(hit, _)) in wheel_contacts.iter().enumerate() {
                            if hit && local_ang.cross(anchors[w_idx]).dot(n_local) < -25.0 {
                                slam_count += 1;
                            }
                        }
                        if slam_count >= 1 {
                            wavedash_arrested = true;
                            self.is_flipping = false;
                            self.flip_time = flip_total_time;
                            let level_axis_local =
                                self.rot.transpose_mul_vec3(self.up().cross(avg_n));
                            local_ang.x = (level_axis_local.x * 16.0).clamp(-4.5, 4.5);
                            local_ang.y = (level_axis_local.y * 16.0).clamp(-4.5, 4.5);
                            if self.vel.dot(avg_n) > -220.0 {
                                self.vel -= avg_n * (220.0 * dt).min(28.0);
                            }
                        }
                    }
                }

                if !wavedash_arrested {
                    let flip_dir = self.flip_torque_local;
                    let is_stall = flip_dir.length_sq() < 0.01;
                    if is_stall {
                        // Stall = full normal air control (still gated on zero wheel contact).
                        if air_control_ok {
                            local_ang.x = Self::exp_axis(local_ang.x, roll_in * AIR_ACCEL_ROLL, AIR_DAMP_ROLL, dt);
                            local_ang.y = Self::exp_axis(local_ang.y, ctrl.pitch * AIR_ACCEL_PITCH, AIR_DAMP_PITCH * (1.0 - ctrl.pitch.abs()), dt);
                            local_ang.z = Self::exp_axis(local_ang.z, -yaw_in * AIR_ACCEL_YAW, AIR_DAMP_YAW * (1.0 - yaw_in.abs()), dt);
                        }
                    } else if self.is_flipping {
                        let cancel = Self::flip_cancel_scale(flip_dir.y, ctrl.pitch);
                        // Dodge torque applies regardless of wheel contact (RocketSim).
                        if flip_dir.x.abs() > 0.05 {
                            local_ang.x += flip_dir.x * 260.0 * dt;
                        } else if air_control_ok {
                            local_ang.x = Self::exp_axis(local_ang.x, roll_in * AIR_ACCEL_ROLL, AIR_DAMP_ROLL, dt);
                        }
                        if flip_dir.y.abs() > 0.05 {
                            if cancel < 0.05 {
                                if air_control_ok {
                                    local_ang.y *= (-36.0 * dt).exp();
                                }
                            } else {
                                local_ang.y += flip_dir.y * 224.0 * cancel * dt;
                            }
                        } else if air_control_ok {
                            local_ang.y = Self::exp_axis(local_ang.y, ctrl.pitch * AIR_ACCEL_PITCH, AIR_DAMP_PITCH * (1.0 - ctrl.pitch.abs()), dt);
                        }
                        if air_control_ok {
                            local_ang.z = Self::exp_axis(local_ang.z, -yaw_in * AIR_ACCEL_YAW, AIR_DAMP_YAW * (1.0 - yaw_in.abs()), dt);
                        }
                    } else {
                        if air_control_ok {
                            local_ang.x = Self::exp_axis(local_ang.x, roll_in * AIR_ACCEL_ROLL, AIR_DAMP_ROLL, dt);
                        }
                        if flip_dir.y.abs() > 0.05 && air_control_ok {
                            let cancel = Self::flip_cancel_scale(flip_dir.y, ctrl.pitch);
                            if cancel < 0.25 {
                                local_ang.y *= (-24.0 * dt).exp();
                            } else {
                                local_ang.y *= (-AIR_DAMP_PITCH * dt).exp();
                            }
                        } else if air_control_ok {
                            local_ang.y = Self::exp_axis(local_ang.y, ctrl.pitch * AIR_ACCEL_PITCH, AIR_DAMP_PITCH * (1.0 - ctrl.pitch.abs()), dt);
                        }
                        if air_control_ok {
                            local_ang.z = Self::exp_axis(local_ang.z, -yaw_in * AIR_ACCEL_YAW, AIR_DAMP_YAW * (1.0 - yaw_in.abs()), dt);
                        }
                    }
                }
            } else {
                self.is_flipping = false;
                if roof_or_side_near_floor && self.up().z < -0.7 && roll_in.abs() > 0.1 && self.vel.z < 12.0 {
                    self.vel.z += 160.0 * dt;
                }
                if air_control_ok {
                    local_ang.x = Self::exp_axis(local_ang.x, roll_in * AIR_ACCEL_ROLL, AIR_DAMP_ROLL, dt);
                    local_ang.y = Self::exp_axis(local_ang.y, ctrl.pitch * AIR_ACCEL_PITCH, AIR_DAMP_PITCH * (1.0 - ctrl.pitch.abs()), dt);
                    local_ang.z = Self::exp_axis(local_ang.z, -yaw_in * AIR_ACCEL_YAW, AIR_DAMP_YAW * (1.0 - yaw_in.abs()), dt);
                }
            }

            // Bullet contact-torque / `btRaycastVehicle` partial-wheel suspension substitutes
            // (active during both normal landings and the post-flip pitchlock tail `[0.65, 0.95)`,
            // strictly suppressed during active flip torque, auto-flip, and the jump takeoff tick).
            if !was_auto_flipping && self.auto_flip_timer <= 0.0 && !self.is_flipping && !jump_fired {
                if contact_count >= 1 {
                    let n_w = avg_normal.normalized_or(Vec3::Z);
                    if self.up().dot(n_w) > 0.55 {
                        let lvl_local = self.rot.transpose_mul_vec3(self.up().cross(n_w));
                        local_ang.x = Self::exp_axis(
                            local_ang.x,
                            (lvl_local.x * 48.0).clamp(-38.0, 38.0),
                            8.0,
                            dt,
                        );
                        local_ang.y = Self::exp_axis(
                            local_ang.y,
                            (lvl_local.y * 44.0).clamp(-34.0, 34.0),
                            8.0,
                            dt,
                        );
                        let vn_w = self.vel.dot(n_w);
                        if vn_w < 0.0 {
                            let absorb = 1.0 - (-18.0 * dt).exp();
                            self.vel -= n_w * (vn_w * absorb);
                        }
                    }
                } else {
                    let chassis_touching_floor =
                        pre_obb.center.z <= pre_eff_z + 3.0 && self.vel.z < 60.0;
                    if chassis_touching_floor {
                        let uz = self.up().z;
                        if uz > -0.08 && uz < 0.996 {
                            let right_z = self.right().z;
                            if roll_in.abs() < 0.15 || uz < 0.55 || right_z * roll_in > 0.0 {
                                local_ang.x += (right_z * 3.0).clamp(-1.0, 1.0) * 26.0 * dt;
                            }
                            if ctrl.pitch.abs() < 0.15 || uz < 0.55 || self.forward().z * ctrl.pitch > 0.0 {
                                local_ang.y += (self.forward().z * 2.8).clamp(-1.0, 1.0) * 24.0 * dt;
                            }
                        } else if uz <= -0.08 && uz > -0.992 && self.vel.z.abs() < 60.0 {
                            // Gravity tipping torque settles a car perched on a 95°–173° roof/side
                            // edge flat onto its roof (`|roll| > 2.8`) so authentic AutoFlip works;
                            // weak enough (14 rad/s^2) that active air-roll (38.3 rad/s^2) dominates.
                            let tip_local = self.rot.transpose_mul_vec3(self.up().cross(-Vec3::Z));
                            let tx = (tip_local.x * 3.0).clamp(-1.0, 1.0) * 14.0;
                            let ty = (tip_local.y * 3.0).clamp(-1.0, 1.0) * 14.0;
                            if roll_in.abs() < 0.15 {
                                local_ang.x = Self::exp_axis(local_ang.x, tx, 5.0, dt);
                            } else {
                                local_ang.x += tx * dt;
                            }
                            if ctrl.pitch.abs() < 0.15 {
                                local_ang.y = Self::exp_axis(local_ang.y, ty, 5.0, dt);
                            } else {
                                local_ang.y += ty * dt;
                            }
                        }
                    }
                }
            }

            // RocketSim applies air throttle inside the `doAirControl` block: zero wheel
            // contact, no auto-flip, and no active non-stall flip torque phase.
            let active_flip_torque = self.is_flipping && self.flip_torque_local.length_sq() >= 0.01;
            if air_control_ok && !was_auto_flipping && !active_flip_torque {
                self.vel += fwd * (ctrl.throttle * CAR_THROTTLE_AIR_ACCEL * dt);
            }

            let step_ang_world = self.rot.mul_vec3(local_ang);
            self.rot = (exp_so3(step_ang_world, dt) * self.rot).orthonormalize();
            local_ang = local_ang.clamp_length(max_ang_vel);
            self.ang_vel = self.rot.mul_vec3(local_ang);
        }

        // 6. Rocket Boost (`CAR_BOOST_MIN_TIME = 0.1s`)
        let has_fuel = unlimited_boost || self.boost > 0.05;
        let must_keep_boosting = self.is_boosting && self.boost_time < CAR_BOOST_MIN_TIME && has_fuel;
        let can_boost = (ctrl.boost || must_keep_boosting) && has_fuel;
        if can_boost {
            if !self.is_boosting {
                self.boost_time = 0.0;
            }
            self.boost_time += dt_f64;
            self.is_boosting = true;
            let base_accel = if self.on_ground {
                CAR_BOOST_ACCEL_GROUND
            } else {
                CAR_BOOST_ACCEL_AIR
            };
            self.vel += self.forward() * (base_accel * dt);
            if !unlimited_boost {
                self.boost = (self.boost - CAR_BOOST_CONSUMPTION * dt).max(0.0);
            }
        } else {
            self.is_boosting = false;
            self.boost_time = 0.0;
        }

        // 7. Speed cap & supersonic hysteresis (exact RocketSim `_PostTickUpdate`):
        // during the FIRST second of supersonic time the maintain threshold is 2100 uu/s;
        // afterwards (or when not supersonic) the entry threshold 2200 uu/s applies.
        // The timer counts UP while supersonic and resets to 0 on exit.
        self.vel = self.vel.clamp_length(CAR_MAX_SPEED);
        let speed = self.vel.length();
        if self.is_supersonic && self.supersonic_timer < CAR_SUPERSONIC_GRACE_TIME {
            self.is_supersonic = speed >= CAR_SUPERSONIC_EXIT;
        } else {
            self.is_supersonic = speed >= CAR_SUPERSONIC_ENTER;
        }
        if self.is_supersonic {
            self.supersonic_timer += dt_f64;
        } else {
            self.supersonic_timer = 0.0;
        }

        // 8. Position integration: midpoint quadrature for multi-tick ballistic jumps, semi-implicit on 120Hz parity
        if !self.on_ground && dt_f64 > PARITY_DT * 1.25 {
            self.pos += (old_vel + self.vel) * (0.5 * dt);
        } else {
            self.pos += self.vel * dt;
        }

        // OBB vs Arena collision (RocketSim e=0.3 on chassis hits; wheel-cushioned on upright landing)
        let obb = self.obb();
        let probe_r = obb.half_extents.length();
        let hits = arena.collide_sphere(obb.center, probe_r);
        for hit in hits {
            let signed_dist = probe_r - hit.penetration;
            let driving_surface = self.on_ground && hit.normal.dot(self.surface_normal) > 0.35;
            let hx = if driving_surface { obb.half_extents.x * 0.45 } else { obb.half_extents.x };
            let hy = if driving_surface { obb.half_extents.y * 0.70 } else { obb.half_extents.y };
            let eff_r = hit.normal.dot(obb.rot.col(0)).abs() * hx
                + hit.normal.dot(obb.rot.col(1)).abs() * hy
                + hit.normal.dot(obb.rot.col(2)).abs() * obb.half_extents.z;
            let exact_pen = eff_r - signed_dist;
            if exact_pen > 0.0 {
                self.pos += hit.normal * exact_pen;
                let vn = self.vel.dot(hit.normal);
                if vn < 0.0 && !driving_surface {
                    // RocketSim `CARWORLD_COLLISION_RESTITUTION = 0.3` on pure chassis/wall/roof
                    // impacts; cushion upright grazes where 1-2 wheel springs already catch the car.
                    let impact = -vn;
                    let up_dot = hit.normal.dot(self.up());
                    let eff_rest = if !self.on_ground && !jump_fired && contact_count >= 1 && up_dot > 0.55 {
                        if contact_count >= 2 && up_dot > 0.70 { 0.0 } else { 0.08 }
                    } else {
                        CAR_WORLD_RESTITUTION
                    };
                    self.vel -= hit.normal * (vn * (1.0 + eff_rest));
                    if !self.on_ground {
                        // Coulomb sliding friction with combined `CARWORLD_COLLISION_FRICTION = 0.3`
                        // (was heuristic 0.04 / 0.10 / 0.28). The 0.65 tangential cap and the
                        // impact angular damping remain as documented Bullet-solver substitutes.
                        let v_tan = self.vel - hit.normal * self.vel.dot(hit.normal);
                        let tan_spd = v_tan.length();
                        if tan_spd > 1e-4 {
                            let j_n = (1.0 + eff_rest) * impact;
                            let j_fric = (CAR_WORLD_FRICTION * j_n).min(tan_spd * 0.65);
                            self.vel -= (v_tan / tan_spd) * j_fric;
                        }
                        if impact > 60.0 {
                            let damp = ((impact - 60.0) / 1400.0).clamp(0.0, 0.35);
                            self.ang_vel *= 1.0 - damp;
                        }
                        if !self.is_flipping
                            && self.auto_flip_timer <= 0.0
                            && !jump_fired
                            && contact_count == 0
                            && up_dot > 0.35
                            && impact > 40.0
                        {
                            // Off-center bumper/skirt contact torque slapping high wheels down.
                            let lvl_local = self.rot.transpose_mul_vec3(self.up().cross(hit.normal));
                            let mut la = self.rot.transpose_mul_vec3(self.ang_vel);
                            let sc = impact / 220.0;
                            la.x += (lvl_local.x * sc).clamp(-2.2, 2.2);
                            la.y += (lvl_local.y * sc).clamp(-2.2, 2.2);
                            self.ang_vel = self.rot.mul_vec3(la.clamp_length(CAR_MAX_ANG_VEL));
                        }
                    }
                }
            }
        }

        if !self.pos.is_finite() || !self.vel.is_finite() {
            self.pos = Vec3::new(0.0, 0.0, self.hitbox.resting_height());
            self.vel = Vec3::ZERO;
            self.ang_vel = Vec3::ZERO;
        }

        // Update ContactMode for next event scheduling
        self.contact_mode = if !self.on_ground {
            ContactMode::Ballistic
        } else if self.surface_normal.z > 0.99 && ctrl.steer.abs() < 0.02 {
            ContactMode::FlatCruise
        } else {
            ContactMode::ActiveContact
        };

        (did_jump, did_dodge)
    }
}
