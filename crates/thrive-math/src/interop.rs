use crate::{Mat3, Vec3};

/// Exact 34-pad X-mirror involution between native Rocket League / `RLBot` left-handed
/// (`+X = Blue's left`) and right-handed `thrive-sim` (`+X = Blue's right`) Soccar pads.
pub const RL_TO_THRIVE_BOOST_PAD: [usize; 34] = [
    0, 2, 1, 4, 3, 6, 5, 7, 9, 8, 11, 10, 14, 13, 12, 18, 17, 16, 15, 21, 20, 19, 23, 22, 25, 24,
    26, 28, 27, 30, 29, 32, 31, 33,
];

/// Exact 34-pad X-mirror involution used for post-inversion X-mirror canonicalization (`Spec 02 §2.1`).
/// Since RL↔thrive is itself `X -> -X`, the pad involution is identical.
pub const MIRROR_X_PAD_MAP: [usize; 34] = RL_TO_THRIVE_BOOST_PAD;

/// Convert native Rocket League / `RLBot` left-handed vector (`+X = Blue's left, +Y = Orange, +Z = Up`)
/// to right-handed `thrive` vector (`+X = Blue's right, +Y = Orange, +Z = Up`) via `M = diag(-1, 1, 1)`.
#[inline]
pub fn rl_to_thrive_vec(v: [f32; 3]) -> Vec3 {
    Vec3::new(-v[0], v[1], v[2])
}

/// Inverse of `rl_to_thrive_vec` (involution).
#[inline]
pub fn thrive_to_rl_vec(v: Vec3) -> [f32; 3] {
    [-v.x, v.y, v.z]
}

/// Convert native RL left-handed angular velocity pseudovector to right-handed `thrive` angular velocity
/// via `det(M) * M = diag(+1, -1, -1)`.
#[inline]
pub fn rl_to_thrive_ang_vel(w: [f32; 3]) -> Vec3 {
    Vec3::new(w[0], -w[1], -w[2])
}

#[inline]
pub fn thrive_to_rl_ang_vel(w: Vec3) -> [f32; 3] {
    [w.x, -w.y, -w.z]
}

/// Convert native RL / UE3 `(pitch, yaw, roll)` radians directly into a right-handed
/// `thrive` `[forward, left, up]` rotation matrix.
pub fn rl_pyr_to_thrive_rot(pyr: [f32; 3]) -> Mat3 {
    let (sp, cp) = pyr[0].sin_cos();
    let (sy, cy) = pyr[1].sin_cos();
    let (sr, cr) = pyr[2].sin_cos();

    let fwd_rl = [cp * cy, cp * sy, sp];
    let right_rl = [cy * sp * sr - cr * sy, sy * sp * sr + cr * cy, -cp * sr];
    let up_rl = [-cr * cy * sp - sr * sy, -cr * sy * sp + sr * cy, cp * cr];

    let fwd = rl_to_thrive_vec(fwd_rl);
    let left = -rl_to_thrive_vec(right_rl);
    let up = rl_to_thrive_vec(up_rl);
    Mat3::from_cols(fwd, left, up).orthonormalize()
}

/// Convert right-handed `thrive` `[forward, left, up]` rotation matrix back to native RL `(pitch, yaw, roll)`.
pub fn thrive_rot_to_rl_pyr(rot: &Mat3) -> [f32; 3] {
    let fwd_rl = thrive_to_rl_vec(rot.forward());
    let right_rl = thrive_to_rl_vec(-rot.left());
    let up_rl = thrive_to_rl_vec(rot.up());

    let pitch = fwd_rl[2].clamp(-1.0, 1.0).asin();
    let yaw = fwd_rl[1].atan2(fwd_rl[0]);
    let roll = (-right_rl[2]).atan2(up_rl[2]);
    [pitch, yaw, roll]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rl_interop_is_exact_involution() {
        for (i, &m) in RL_TO_THRIVE_BOOST_PAD.iter().enumerate() {
            assert_eq!(RL_TO_THRIVE_BOOST_PAD[m], i);
        }
        let pyr = [0.32f32, -1.14, 0.58];
        let rot = rl_pyr_to_thrive_rot(pyr);
        let back = thrive_rot_to_rl_pyr(&rot);
        for k in 0..3 {
            assert!((pyr[k] - back[k]).abs() < 1e-5, "k={k} {} vs {}", pyr[k], back[k]);
        }
        // Det must be +1 (right-handed)
        let det = rot.col(0).cross(rot.col(1)).dot(rot.col(2));
        assert!((det - 1.0).abs() < 1e-5);
    }
}
