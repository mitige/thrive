use crate::{Mat3, Vec3};
use serde::{Deserialize, Serialize};

/// Exact continuous simulation timestamp in seconds (`f64`).
#[derive(Debug, Clone, Copy, Default, PartialEq, PartialOrd, Serialize, Deserialize)]
pub struct SimTime(pub f64);

impl SimTime {
    pub const ZERO: Self = Self(0.0);

    #[inline]
    pub const fn new(secs: f64) -> Self {
        Self(secs)
    }

    #[inline]
    pub const fn secs(self) -> f64 {
        self.0
    }

    #[inline]
    pub fn advance(self, dt: f64) -> Self {
        Self(self.0 + dt)
    }

    #[inline]
    pub fn delta_since(self, earlier: Self) -> f64 {
        (self.0 - earlier.0).max(0.0)
    }
}

/// Exact semigroup-invariant exponential decay `val * exp(-rate * dt)`.
#[inline]
pub fn exp_decay(val: f32, rate: f32, dt: f32) -> f32 {
    if dt <= 0.0 || rate <= 0.0 {
        val
    } else {
        val * (-rate * dt).exp()
    }
}

#[inline]
pub fn exp_decay_f64(val: f64, rate: f64, dt: f64) -> f64 {
    if dt <= 0.0 || rate <= 0.0 {
        val
    } else {
        val * (-rate * dt).exp()
    }
}

/// Exact closed-form analytical free-flight ball integration with linear drag `k_drag`
/// and gravity `g_z` over arbitrary interval `dt` (`Spec 01 §3.1`).
///
/// Semigroup invariant: `advance(advance(s, dt1), dt2) == advance(s, dt1 + dt2)` to floating precision.
pub fn advance_ballistic_drag(
    pos: Vec3,
    vel: Vec3,
    ang_vel: Vec3,
    rot: Mat3,
    g_z: f64,
    k_drag: f64,
    max_speed: f64,
    dt: f64,
) -> (Vec3, Vec3, Mat3) {
    if dt <= 0.0 {
        return (pos, vel, rot);
    }
    let (new_pos, mut new_vel) = if k_drag.abs() < 1e-12 {
        let px = pos.x as f64 + vel.x as f64 * dt;
        let py = pos.y as f64 + vel.y as f64 * dt;
        let pz = pos.z as f64 + vel.z as f64 * dt + 0.5 * g_z * dt * dt;
        let vz = vel.z as f64 + g_z * dt;
        (
            Vec3::new(px as f32, py as f32, pz as f32),
            Vec3::new(vel.x, vel.y, vz as f32),
        )
    } else {
        let v_inf_z = g_z / k_drag;
        let e = (-k_drag * dt).exp();
        // Use -expm1(-k*dt)/k for high numerical accuracy as dt -> 0
        let coeff = -((-k_drag * dt).exp_m1()) / k_drag;

        let vx0 = vel.x as f64;
        let vy0 = vel.y as f64;
        let vz0 = vel.z as f64;

        let vx1 = vx0 * e;
        let vy1 = vy0 * e;
        let vz1 = v_inf_z + (vz0 - v_inf_z) * e;

        let px1 = pos.x as f64 + coeff * vx0;
        let py1 = pos.y as f64 + coeff * vy0;
        let pz1 = pos.z as f64 + v_inf_z * dt + coeff * (vz0 - v_inf_z);

        (
            Vec3::new(px1 as f32, py1 as f32, pz1 as f32),
            Vec3::new(vx1 as f32, vy1 as f32, vz1 as f32),
        )
    };

    let speed_sq = (new_vel.x as f64).powi(2) + (new_vel.y as f64).powi(2) + (new_vel.z as f64).powi(2);
    if speed_sq > max_speed * max_speed {
        let scale = (max_speed / speed_sq.sqrt()) as f32;
        new_vel *= scale;
    }

    let new_rot = exp_so3(ang_vel, dt as f32) * rot;
    (new_pos, new_vel, new_rot.orthonormalize())
}

/// Exact Rodrigues exponential map `exp([omega]_x * dt)`.
#[inline]
pub fn exp_so3(omega: Vec3, dt: f32) -> Mat3 {
    let speed = omega.length();
    let angle = speed * dt;
    if speed > 1e-7 && angle.abs() > 1e-8 {
        Mat3::from_axis_angle(omega / speed, angle)
    } else {
        Mat3::IDENTITY
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ballistic_drag_is_semigroup_exact() {
        let p0 = Vec3::new(120.0, -450.0, 500.0);
        let v0 = Vec3::new(850.0, 1200.0, 620.0);
        let w0 = Vec3::new(1.5, -2.1, 0.8);
        let r0 = Mat3::IDENTITY;
        let g = -650.0;
        let k = 0.0305;

        let (p_full, v_full, r_full) = advance_ballistic_drag(p0, v0, w0, r0, g, k, 6000.0, 0.75);
        let (p_mid, v_mid, r_mid) = advance_ballistic_drag(p0, v0, w0, r0, g, k, 6000.0, 0.25);
        let (p_split, v_split, r_split) = advance_ballistic_drag(p_mid, v_mid, w0, r_mid, g, k, 6000.0, 0.50);

        assert!(p_full.distance(p_split) < 1e-3, "pos err={}", p_full.distance(p_split));
        assert!(v_full.distance(v_split) < 1e-3, "vel err={}", v_full.distance(v_split));
        assert!(r_full.angular_distance_rad(&r_split) < 1e-4);
    }
}
