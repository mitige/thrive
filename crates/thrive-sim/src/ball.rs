use crate::arena::{Arena, Team};
use crate::car::CarState;
use crate::constants::*;
use serde::{Deserialize, Serialize};
use thrive_math::{Mat3, Sphere, Vec3, advance_ballistic_drag};

/// Analytical ball trajectory slice for `thrive-obs` (`Spec 02 §2.2`).
#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize)]
pub struct BallPreviewSlice {
    pub dt: f32,
    pub pos: Vec3,
    pub vel: Vec3,
    pub normal: Vec3,
    pub has_bounce: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BallState {
    pub radius: f32,
    pub pos: Vec3,
    pub vel: Vec3,
    pub rot: Mat3,
    pub ang_vel: Vec3,
    pub last_touch_car: Option<u32>,
    pub assist_touch_car: Option<u32>,
    pub last_touch_team: Option<Team>,
    pub last_touch_time: f64,
    /// Last continuous simulation time this ball's state was advanced to.
    pub last_time: f64,
}

impl Default for BallState {
    fn default() -> Self {
        Self::new()
    }
}

impl BallState {
    pub fn new() -> Self {
        Self {
            radius: BALL_RADIUS_SOCCAR,
            pos: Vec3::new(0.0, 0.0, BALL_RADIUS_SOCCAR),
            vel: Vec3::ZERO,
            rot: Mat3::IDENTITY,
            ang_vel: Vec3::ZERO,
            last_touch_car: None,
            assist_touch_car: None,
            last_touch_team: None,
            last_touch_time: -1.0,
            last_time: 0.0,
        }
    }

    pub fn reset_center(&mut self, now: f64) {
        self.pos = Vec3::new(0.0, 0.0, self.radius);
        self.vel = Vec3::ZERO;
        self.rot = Mat3::IDENTITY;
        self.ang_vel = Vec3::ZERO;
        self.last_touch_car = None;
        self.assist_touch_car = None;
        self.last_touch_team = None;
        self.last_touch_time = -1.0;
        self.last_time = now;
    }

    #[inline]
    pub fn on_ground(&self) -> bool {
        self.pos.z <= self.radius + 3.0 && self.vel.z.abs() < 40.0
    }

    pub fn record_touch(&mut self, car_id: u32, team: Team, now: f64) {
        if self.last_touch_car != Some(car_id) {
            if self.last_touch_team == Some(team) {
                self.assist_touch_car = self.last_touch_car;
            } else {
                self.assist_touch_car = None;
            }
        }
        self.last_touch_car = Some(car_id);
        self.last_touch_team = Some(team);
        self.last_touch_time = now;
    }

    /// Semigroup-exact analytical free-flight advancement (`Spec 01 §3.1`) over arbitrary `dt`.
    pub fn advance_analytical(&mut self, dt: f64, gravity_z: f64) {
        if dt <= 0.0 {
            return;
        }
        let (p, v, r) = advance_ballistic_drag(
            self.pos,
            self.vel,
            self.ang_vel,
            self.rot,
            gravity_z,
            BALL_DRAG as f64,
            BALL_MAX_SPEED as f64,
            dt,
        );
        self.pos = p;
        self.vel = v;
        self.rot = r;
        self.ang_vel = self.ang_vel.clamp_length(BALL_MAX_ANG_VEL);
        self.last_time += dt;
    }

    /// Semigroup-exact drag + Bullet symplectic velocity-first position step matching
    /// Rocket League / `despair-physics` `120 Hz` servers (`FixedGridParityAdapter`, `KS-3`).
    pub fn advance_parity_120hz(&mut self, dt: f64, gravity_z: f64) {
        if dt <= 0.0 {
            return;
        }
        let dtf = dt as f32;
        self.vel.z += (gravity_z * dt) as f32;
        self.vel *= (-(BALL_DRAG as f64) * dt).exp() as f32;
        self.vel = self.vel.clamp_length(BALL_MAX_SPEED);
        self.ang_vel = self.ang_vel.clamp_length(BALL_MAX_ANG_VEL);
        self.pos += self.vel * dtf;
        let ang_spd = self.ang_vel.length();
        if ang_spd > 1e-5 {
            let d_rot = Mat3::from_axis_angle(self.ang_vel / ang_spd, ang_spd * dtf);
            self.rot = (d_rot * self.rot).orthonormalize();
        }
        self.last_time += dt;
    }

    /// Swept Conservative Advancement TOI for the ball against the C1 arena SDF (`Spec 01 §4.1`).
    /// Returns `Some((dt_toi, impact_pos, impact_vel, normal))` if a bounce occurs within `max_horizon`.
    pub fn predict_arena_toi(
        &self,
        arena: &Arena,
        gravity_z: f64,
        max_horizon: f64,
    ) -> Option<(f64, Vec3, Vec3, Vec3)> {
        let mut t = 0.0_f64;
        let mut p = self.pos;
        let mut v = self.vel;
        let r = self.radius;

        // Upper speed bound over remaining horizon (includes gravity acceleration)
        for _ in 0..32 {
            let (d_sdf, n, _) = arena.sdf_clearance_and_normal(p);
            let gap = d_sdf - r;
            if gap <= 1e-2 {
                // Only report a TOI if moving into the surface or already penetrating
                if v.dot(n) < -1.0 || gap < -1e-2 {
                    return Some((t, p, v, n));
                }
                // Moving away from or rolling tangent to floor: advance slightly
                let step = 0.004_f64.min(max_horizon - t);
                if step <= 1e-6 {
                    return None;
                }
                let (np, nv, _) = advance_ballistic_drag(
                    p, v, Vec3::ZERO, Mat3::IDENTITY, gravity_z, BALL_DRAG as f64, BALL_MAX_SPEED as f64, step,
                );
                p = np;
                v = nv;
                t += step;
                continue;
            }
            let rem = max_horizon - t;
            if rem <= 1e-6 {
                return None;
            }
            let v_mag = v.length() as f64;
            let v_upper = (v_mag + gravity_z.abs() * rem.min(0.5)).max(150.0).min(BALL_MAX_SPEED as f64);
            let dt_safe = ((gap as f64) / v_upper).max(1e-4).min(rem);
            let (np, nv, _) = advance_ballistic_drag(
                p, v, Vec3::ZERO, Mat3::IDENTITY, gravity_z, BALL_DRAG as f64, BALL_MAX_SPEED as f64, dt_safe,
            );
            p = np;
            v = nv;
            t += dt_safe;
            if t >= max_horizon {
                return None;
            }
        }
        None
    }

    /// Compute the 3 analytical trajectory preview slices (`t+0.4s`, `t+1.0s`, `next_bounce_toi`)
    /// directly for `thrive-obs` (`Spec 02 §2.2`).
    pub fn preview_slices(&self, arena: &Arena, gravity_z: f64) -> [BallPreviewSlice; 3] {
        let bounce = self.predict_arena_toi(arena, gravity_z, 3.0);
        let slice_at = |target_dt: f64| -> BallPreviewSlice {
            if let Some((toi, bp, bv, bn)) = bounce
                && toi < target_dt
            {
                // One bounce reflection then analytical continuation
                let mut tmp = self.clone();
                tmp.pos = bp;
                tmp.vel = bv;
                let _ = tmp.resolve_arena_contacts(arena, 1.0);
                tmp.advance_analytical(target_dt - toi, gravity_z);
                return BallPreviewSlice {
                    dt: target_dt as f32,
                    pos: tmp.pos,
                    vel: tmp.vel,
                    normal: bn,
                    has_bounce: true,
                };
            }
            let (p, v, _) = advance_ballistic_drag(
                self.pos,
                self.vel,
                self.ang_vel,
                self.rot,
                gravity_z,
                BALL_DRAG as f64,
                BALL_MAX_SPEED as f64,
                target_dt,
            );
            BallPreviewSlice {
                dt: target_dt as f32,
                pos: p,
                vel: v,
                normal: Vec3::Z,
                has_bounce: false,
            }
        };

        let s0 = slice_at(0.4);
        let s1 = slice_at(1.0);
        let s2 = match bounce {
            Some((toi, bp, bv, bn)) => BallPreviewSlice {
                dt: toi as f32,
                pos: bp,
                vel: bv,
                normal: bn,
                has_bounce: true,
            },
            None => slice_at(2.0),
        };
        [s0, s1, s2]
    }

    /// Resolve arena surface contacts with exact Bullet sphere bounce & Coulomb friction (`mu = 0.21`).
    /// Returns maximum normal impact speed (`> 0` if bounced).
    pub fn resolve_arena_contacts(&mut self, arena: &Arena, bounciness: f32) -> f32 {
        let restitution = BALL_RESTITUTION * bounciness;
        let hits = arena.collide_sphere(self.pos, self.radius);
        let mut max_impact = 0.0_f32;
        for hit in hits {
            if hit.penetration <= 0.0 {
                continue;
            }
            self.pos += hit.normal * hit.penetration;
            let vn = self.vel.dot(hit.normal);
            if vn < 0.0 {
                let impact = -vn;
                if impact > max_impact {
                    max_impact = impact;
                }
                let v_normal = hit.normal * vn;
                let v_tangent = self.vel - v_normal;
                let surface_vel = v_tangent + self.ang_vel.cross(-hit.normal * self.radius);
                let surf_spd = surface_vel.length();
                let eff_restitution = if impact < BALL_REST_IMPACT_THRESHOLD { 0.0 } else { restitution };
                let j_n = (1.0 + eff_restitution) * impact;
                if surf_spd > 1e-4 {
                    let j_t_mag = ((2.0 / 7.0) * surf_spd).min(BALL_COULOMB_MU * j_n);
                    let j_t = (surface_vel / surf_spd) * j_t_mag;
                    self.vel = (v_tangent - j_t) - v_normal * eff_restitution;
                    let dw = hit.normal.cross(j_t) / (0.4 * self.radius.max(1.0));
                    self.ang_vel = (self.ang_vel + dw).clamp_length(BALL_MAX_ANG_VEL);
                } else {
                    self.vel = v_tangent - v_normal * eff_restitution;
                }
            }
        }
        if !self.pos.is_finite() || !self.vel.is_finite() {
            self.reset_center(self.last_time);
        }
        max_impact
    }

    /// Resolve Rocket League car-vs-ball collision with continuous-time `ExtraForce` cooldown (`0.025 s`)
    /// and mid-air 4-wheel flip-reset detection. Returns `Some((hit_speed, got_flip_reset))`.
    pub fn collide_with_car(
        &mut self,
        car: &mut CarState,
        curves: &PhysicsCurves,
        now: f64,
    ) -> Option<(f32, bool)> {
        if car.is_demolished {
            return None;
        }
        let obb = car.obb();
        let sphere = Sphere { center: self.pos, radius: self.radius };
        let (contact_pt, normal, depth) = obb.intersect_sphere(&sphere)?;

        self.pos += normal * (depth + 0.5);

        let mut got_flip_reset = false;
        if !car.on_ground && (car.has_jumped || !car.can_flip || car.flip_timer >= 0.0) {
            let anchors = car.hitbox.wheel_anchors();
            let wheel_down = -car.up();
            let front_r = car.hitbox.front_wheel_radius();
            let rear_r = car.hitbox.rear_wheel_radius();
            let max_ray = car.hitbox.resting_height() + 18.0;
            let mut wheels_touching = 0u8;
            for (idx, local_anchor) in anchors.iter().enumerate() {
                let w_origin = car.pos + car.rot.mul_vec3(*local_anchor);
                let w_rad = if idx < 2 { front_r } else { rear_r };
                let to_ball = self.pos - w_origin;
                let proj = to_ball.dot(wheel_down).clamp(0.0, max_ray);
                let closest = w_origin + wheel_down * proj;
                let dist_sq = (self.pos - closest).length_sq();
                let touch_r = self.radius + w_rad + 6.0;
                if dist_sq <= touch_r * touch_r {
                    wheels_touching += 1;
                }
            }
            if wheels_touching == 4 {
                car.grant_flip_reset();
                got_flip_reset = true;
            }
        }

        let car_contact_vel = if !car.on_ground {
            car.vel + car.ang_vel.cross(contact_pt - car.pos)
        } else {
            car.vel
        };
        let rel_vel_com = car.vel - self.vel;
        let rel_speed = rel_vel_com.length().min(BALL_EXTRA_IMPULSE_MAX_DELTA_VEL);
        let approaching = (car_contact_vel - self.vel).dot(normal);

        if approaching > 0.0 {
            // Bullet car-ball: restitution 0, mass ratio 180/(180+30) = 0.857 (6/7).
            let base_j = approaching * (CAR_MASS / (CAR_MASS + BALL_MASS));
            self.vel += normal * base_j;
            // Full momentum-conserving car recoil (was damped by a non-RL 0.14 factor).
            // Grounded downward recoil is still absorbed by the suspension substitute.
            let mut car_recoil = normal * (base_j * (BALL_MASS / CAR_MASS));
            if car.on_ground && car_recoil.z < 0.0 {
                car_recoil.z = 0.0;
            }
            car.vel -= car_recoil;
        }

        let extra_ready = now + 1e-6 >= car.extra_force_ready_at;
        let mut extra_vel = 0.0_f32;
        // RocketSim `Ball::_OnHit`: extra impulse fires whenever the capped relative COM speed
        // is positive and the per-car cooldown elapsed (no `approaching > 5` gate).
        if extra_ready && rel_speed > 0.0 {
            // Exact RocketSim order: z-scale the raw direction, normalize, THEN remove the
            // forward projection and renormalize (was: project first, z-scale after).
            let raw_dir = self.pos - car.pos;
            let scaled = Vec3::new(raw_dir.x, raw_dir.y, raw_dir.z * BALL_EXTRA_IMPULSE_Z_SCALE);
            let hit_dir = scaled.normalized_or(normal);
            let fwd_adj =
                car.forward() * (hit_dir.dot(car.forward()) * (1.0 - BALL_EXTRA_IMPULSE_FORWARD_SCALE));
            let dir_to_ball = (hit_dir - fwd_adj).normalized_or(normal);

            let factor = curves.ball_extra_hit_factor.eval(rel_speed);
            extra_vel = rel_speed * factor;
            self.vel += dir_to_ball * extra_vel;
            self.vel = self.vel.clamp_length(BALL_MAX_SPEED);
        }

        let lever = contact_pt - self.pos;
        let spin_impulse = lever.cross(car.vel - self.vel) * 0.00012;
        self.ang_vel = (self.ang_vel + spin_impulse).clamp_length(BALL_MAX_ANG_VEL);

        if extra_vel > 0.0 || car.extra_force_ready_at <= 0.0 {
            car.extra_force_ready_at = now + EXTRA_FORCE_COOLDOWN_SECS;
        }
        self.record_touch(car.id, car.team, now);
        Some((rel_speed + extra_vel, got_flip_reset))
    }
}
