//! Exact Dual-Symmetry Canonicalization (`Spec 02 §2.1`, fixing `obstnt.cpp` L139):
//! 1. **Team Inversion (First):** If `ego.team == Team::Orange`, rotate world XY by 180° around `+Z`
//!    (`x' = -x, y' = -y, z' = +z`) and reverse boost pads `33 - i`.
//! 2. **Post-Inversion X-Mirror (Strictly Second!):** Evaluate `mirror_x = (ball_pos_inv.x < 0.0)`
//!    (falling back to `ego_pos_inv.x < 0.0` at kickoff when `|ball_pos_inv.x| <= 1e-3`),
//!    negate X positions/velocities/normals, reflect rotation basis cleanly preserving `det = +1`,
//!    reflect angular velocities (`+w.x, -w.y, -w.z` — negating Y and Z world pseudovector axes),
//!    remap boost pads via `MIRROR_X_PAD_MAP[34]`, and equivariantly unmirror `[steer, yaw, roll, swivel_x]`.

use thrive_math::{MIRROR_X_PAD_MAP, Mat3, Vec3};
use thrive_motor::HybridActionIntent;
use thrive_sim::{CarControls, Team};

/// Eliminate IEEE-754 `-0.0` so mirrored tensors match bit-for-bit (`to_bits()`).
#[inline]
pub fn canonical_zero(v: f32) -> f32 {
    if v == 0.0 { 0.0 } else { v }
}

/// Step 1: Rotate world vector by 180° around `+Z` when `invert_team == true` (`Orange -> Blue`).
#[inline]
pub fn invert_team_vec(v: Vec3, invert_team: bool) -> Vec3 {
    if invert_team {
        Vec3::new(canonical_zero(-v.x), canonical_zero(-v.y), canonical_zero(v.z))
    } else {
        Vec3::new(canonical_zero(v.x), canonical_zero(v.y), canonical_zero(v.z))
    }
}

/// Step 1: Rotate right-handed rotation matrix `[fwd, left, up]` by 180° around `+Z` (`det = +1`).
#[inline]
pub fn invert_team_rot(r: Mat3, invert_team: bool) -> Mat3 {
    if invert_team {
        Mat3::from_cols(
            invert_team_vec(r.col(0), true),
            invert_team_vec(r.col(1), true),
            invert_team_vec(r.col(2), true),
        )
    } else {
        r
    }
}

/// Step 1: Rotate angular velocity pseudovector by 180° around `+Z` (proper rotation, `det = +1`).
#[inline]
pub fn invert_team_ang_vel(w: Vec3, invert_team: bool) -> Vec3 {
    invert_team_vec(w, invert_team)
}

/// Step 2 trigger evaluated **strictly after** Step 1 team inversion (`Spec 02 §2.1`).
#[inline]
pub fn should_mirror_x(ball_pos_inv: Vec3, ego_pos_inv: Vec3) -> bool {
    if ball_pos_inv.x.abs() > 1e-3 {
        ball_pos_inv.x < 0.0
    } else {
        ego_pos_inv.x < 0.0
    }
}

/// Step 2: Negate X of world position, velocity, or surface normal (`M_x = diag(-1, +1, +1)`).
#[inline]
pub fn mirror_x_vec(v: Vec3, mirror_x: bool) -> Vec3 {
    if mirror_x {
        Vec3::new(canonical_zero(-v.x), canonical_zero(v.y), canonical_zero(v.z))
    } else {
        Vec3::new(canonical_zero(v.x), canonical_zero(v.y), canonical_zero(v.z))
    }
}

/// Step 2: Reflect right-handed car orientation matrix `[fwd, left, up]` across YZ plane (`x -> -x`).
///
/// Reflects `fwd` and `up` via `M_x`, and maps `left -> -M_x left = (+left.x, -left.y, -left.z)` so
/// the reflected basis remains strictly right-handed (`fwd' × left' = up'`, `det = +1`).
#[inline]
pub fn mirror_x_rot(r: Mat3, mirror_x: bool) -> Mat3 {
    if mirror_x {
        let f = r.col(0);
        let l = r.col(1);
        let u = r.col(2);
        Mat3::from_cols(
            Vec3::new(canonical_zero(-f.x), canonical_zero(f.y), canonical_zero(f.z)),
            Vec3::new(canonical_zero(l.x), canonical_zero(-l.y), canonical_zero(-l.z)),
            Vec3::new(canonical_zero(-u.x), canonical_zero(u.y), canonical_zero(u.z)),
        )
    } else {
        r
    }
}

/// Step 2: Reflect angular velocity pseudovector across YZ plane (`det(M_x) * M_x = diag(+1, -1, -1)`).
///
/// Negates world `y` and `z` angular velocity components so in body frame `w_body = R^T w`
/// cleanly transforms as `(-roll_rate, +pitch_rate, -yaw_rate)`.
#[inline]
pub fn mirror_x_ang_vel(w: Vec3, mirror_x: bool) -> Vec3 {
    if mirror_x {
        Vec3::new(canonical_zero(w.x), canonical_zero(-w.y), canonical_zero(-w.z))
    } else {
        Vec3::new(canonical_zero(w.x), canonical_zero(w.y), canonical_zero(w.z))
    }
}

/// Combined dual-symmetry helper encapsulating `(invert_team, mirror_x)` for one observation build.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SymmetryTransform {
    pub invert_team: bool,
    pub mirror_x: bool,
}

impl SymmetryTransform {
    /// Construct transform from ego team and raw (pre-inversion) ball & ego positions.
    pub fn from_raw(ego_team: Team, ball_pos_raw: Vec3, ego_pos_raw: Vec3) -> Self {
        let invert_team = ego_team == Team::Orange;
        let ball_inv = invert_team_vec(ball_pos_raw, invert_team);
        let ego_inv = invert_team_vec(ego_pos_raw, invert_team);
        let mirror_x = should_mirror_x(ball_inv, ego_inv);
        Self {
            invert_team,
            mirror_x,
        }
    }

    #[inline]
    pub fn vec(&self, v: Vec3) -> Vec3 {
        mirror_x_vec(invert_team_vec(v, self.invert_team), self.mirror_x)
    }

    #[inline]
    pub fn rot(&self, r: Mat3) -> Mat3 {
        mirror_x_rot(invert_team_rot(r, self.invert_team), self.mirror_x)
    }

    #[inline]
    pub fn ang_vel(&self, w: Vec3) -> Vec3 {
        mirror_x_ang_vel(invert_team_ang_vel(w, self.invert_team), self.mirror_x)
    }

    /// Map a canonical pad index `canon_idx ∈ 0..34` back to the corresponding raw arena pad index:
    /// Step 1 reverses `33 - i` for Orange, Step 2 applies `MIRROR_X_PAD_MAP[34]` when `mirror_x`.
    #[inline]
    pub fn raw_pad_index(&self, canon_idx: usize) -> usize {
        let post_inv = if self.mirror_x {
            MIRROR_X_PAD_MAP[canon_idx]
        } else {
            canon_idx
        };
        if self.invert_team {
            33 - post_inv
        } else {
            post_inv
        }
    }

    /// Canonicalize the 11-float previous motor spline (`[throttle, steer, pitch, yaw, roll, ...]`).
    #[inline]
    pub fn motor_spline(&self, mut s: [f32; 11]) -> [f32; 11] {
        if self.mirror_x {
            s[1] = canonical_zero(-s[1]); // steer
            s[3] = canonical_zero(-s[3]); // yaw
            s[4] = canonical_zero(-s[4]); // roll
        }
        for x in &mut s {
            *x = canonical_zero(*x);
        }
        s
    }

    /// Canonicalize active camera state `(ball_cam_blend, swivel_yaw_rad, look_back)`.
    #[inline]
    pub fn camera_triplet(&self, mut cam: [f32; 3]) -> [f32; 3] {
        if self.mirror_x {
            cam[1] = canonical_zero(-cam[1]); // swivel_yaw_rad
        }
        for x in &mut cam {
            *x = canonical_zero(*x);
        }
        cam
    }

    /// Canonicalize `flip_torque_local` (`x` = side roll/yaw axis, `y` = pitch axis).
    #[inline]
    pub fn flip_dir_xy(&self, flip_torque_local: Vec3) -> [f32; 2] {
        let x = if self.mirror_x {
            canonical_zero(-flip_torque_local.x)
        } else {
            canonical_zero(flip_torque_local.x)
        };
        [x, canonical_zero(flip_torque_local.y)]
    }
}

/// Equivariantly unmirror a decoded [`HybridActionIntent`] back to physical world controls
/// when `mirror_x == true` (`Spec 02 §2.1`), negating `[steer, yaw, roll, swivel_x]`.
#[inline]
pub fn unmirror_action(intent: &mut HybridActionIntent, mirror_x: bool) {
    if mirror_x {
        intent.steer = canonical_zero(-intent.steer);
        intent.yaw = canonical_zero(-intent.yaw);
        intent.roll = canonical_zero(-intent.roll);
        intent.swivel_x = canonical_zero(-intent.swivel_x);
    }
}

/// Equivariantly unmirror physical [`CarControls`] when `mirror_x == true`, negating `[steer, yaw, roll]`.
#[inline]
pub fn unmirror_controls(controls: &mut CarControls, mirror_x: bool) {
    if mirror_x {
        controls.steer = canonical_zero(-controls.steer);
        controls.yaw = canonical_zero(-controls.yaw);
        controls.roll = canonical_zero(-controls.roll);
    }
}
