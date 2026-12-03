use crate::vec::{Vec3, Vec4};
use bytemuck::{Pod, Zeroable};
use serde::{Deserialize, Serialize};
use std::ops::Mul;

/// 3x3 column-major rotation matrix `[forward, left, up]` in right-handed Z-up frame.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, Pod, Zeroable)]
pub struct Mat3 {
    pub cols: [[f32; 3]; 3],
}

impl Default for Mat3 {
    fn default() -> Self {
        Self::IDENTITY
    }
}

impl Mat3 {
    pub const IDENTITY: Self = Self {
        cols: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
    };

    #[inline]
    pub const fn from_cols(c0: Vec3, c1: Vec3, c2: Vec3) -> Self {
        Self {
            cols: [c0.to_array(), c1.to_array(), c2.to_array()],
        }
    }

    #[inline]
    pub const fn col(&self, i: usize) -> Vec3 {
        let c = self.cols[i];
        Vec3::new(c[0], c[1], c[2])
    }

    #[inline]
    pub const fn forward(&self) -> Vec3 {
        self.col(0)
    }

    /// Note: col(1) is local `+Y` (`left`) in our right-handed Z-up basis (`X × Y = Z`).
    #[inline]
    pub const fn left(&self) -> Vec3 {
        self.col(1)
    }

    /// Legacy alias matching `despair-physics` (`col(1)`).
    #[inline]
    pub const fn right(&self) -> Vec3 {
        self.col(1)
    }

    #[inline]
    pub const fn up(&self) -> Vec3 {
        self.col(2)
    }

    #[inline]
    pub const fn transpose(&self) -> Self {
        Self {
            cols: [
                [self.cols[0][0], self.cols[1][0], self.cols[2][0]],
                [self.cols[0][1], self.cols[1][1], self.cols[2][1]],
                [self.cols[0][2], self.cols[1][2], self.cols[2][2]],
            ],
        }
    }

    #[inline]
    pub fn mul_vec3(&self, v: Vec3) -> Vec3 {
        self.col(0) * v.x + self.col(1) * v.y + self.col(2) * v.z
    }

    #[inline]
    pub fn transpose_mul_vec3(&self, v: Vec3) -> Vec3 {
        Vec3::new(self.col(0).dot(v), self.col(1).dot(v), self.col(2).dot(v))
    }

    pub fn from_yaw(yaw_rad: f32) -> Self {
        let (s, c) = yaw_rad.sin_cos();
        Self::from_cols(Vec3::new(c, s, 0.0), Vec3::new(-s, c, 0.0), Vec3::Z)
    }

    pub fn from_axis_angle(axis: Vec3, angle: f32) -> Self {
        let a = axis.normalized_or_zero();
        if a.length_sq() < 1e-12 || angle.abs() < 1e-8 {
            return Self::IDENTITY;
        }
        let (s, c) = angle.sin_cos();
        let t = 1.0 - c;
        let (x, y, z) = (a.x, a.y, a.z);
        Self::from_cols(
            Vec3::new(t * x * x + c, t * x * y + s * z, t * x * z - s * y),
            Vec3::new(t * x * y - s * z, t * y * y + c, t * y * z + s * x),
            Vec3::new(t * x * z + s * y, t * y * z - s * x, t * z * z + c),
        )
    }

    pub fn from_forward_up(forward: Vec3, up_hint: Vec3) -> Self {
        let f = forward.normalized_or(Vec3::X);
        let mut l = up_hint.cross(f);
        if l.length_sq() < 1e-8 {
            let fallback = if f.z.abs() < 0.9 { Vec3::Z } else { Vec3::Y };
            l = fallback.cross(f);
        }
        let l = l.normalized_or(Vec3::Y);
        let u = f.cross(l).normalized_or(Vec3::Z);
        Self::from_cols(f, l, u)
    }

    pub fn orthonormalize(&self) -> Self {
        let f = self.col(0).normalized_or(Vec3::X);
        let u_raw = self.col(2) - f * self.col(2).dot(f);
        let u = u_raw.normalized_or(Vec3::Z);
        let l = u.cross(f).normalized_or(Vec3::Y);
        let u2 = f.cross(l).normalized_or(Vec3::Z);
        Self::from_cols(f, l, u2)
    }

    pub fn to_euler_pyr(&self) -> (f32, f32, f32) {
        let f = self.col(0);
        let u = self.col(2);
        let pitch = f.z.clamp(-1.0, 1.0).asin();
        let yaw = f.y.atan2(f.x);
        let right = f.cross(Vec3::Z).normalized_or(Vec3::Y);
        let roll = (-u.dot(right)).atan2(u.z);
        (pitch, yaw, roll)
    }

    /// Geodesic rotation angle between two rotation matrices in radians (`[0, pi]`).
    pub fn angular_distance_rad(&self, other: &Self) -> f32 {
        let rel = self.transpose() * *other;
        let tr = rel.cols[0][0] + rel.cols[1][1] + rel.cols[2][2];
        (((tr - 1.0) * 0.5).clamp(-1.0, 1.0)).acos()
    }
}

impl Mul for Mat3 {
    type Output = Self;
    #[inline]
    fn mul(self, rhs: Self) -> Self {
        Self::from_cols(
            self.mul_vec3(rhs.col(0)),
            self.mul_vec3(rhs.col(1)),
            self.mul_vec3(rhs.col(2)),
        )
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, Pod, Zeroable)]
pub struct Mat4 {
    pub cols: [[f32; 4]; 4],
}

impl Default for Mat4 {
    fn default() -> Self {
        Self::IDENTITY
    }
}

impl Mat4 {
    pub const IDENTITY: Self = Self {
        cols: [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
    };

    #[inline]
    pub const fn from_cols(c0: Vec4, c1: Vec4, c2: Vec4, c3: Vec4) -> Self {
        Self {
            cols: [c0.to_array(), c1.to_array(), c2.to_array(), c3.to_array()],
        }
    }

    #[inline]
    pub const fn from_translation(t: Vec3) -> Self {
        Self::from_cols(
            Vec4::new(1.0, 0.0, 0.0, 0.0),
            Vec4::new(0.0, 1.0, 0.0, 0.0),
            Vec4::new(0.0, 0.0, 1.0, 0.0),
            Vec4::new(t.x, t.y, t.z, 1.0),
        )
    }

    #[inline]
    pub const fn from_scale(s: Vec3) -> Self {
        Self::from_cols(
            Vec4::new(s.x, 0.0, 0.0, 0.0),
            Vec4::new(0.0, s.y, 0.0, 0.0),
            Vec4::new(0.0, 0.0, s.z, 0.0),
            Vec4::new(0.0, 0.0, 0.0, 1.0),
        )
    }

    pub fn look_at_rh(eye: Vec3, center: Vec3, up: Vec3) -> Self {
        let f = (center - eye).normalized_or(Vec3::new(0.0, 0.0, -1.0));
        let s = f.cross(up).normalized_or(Vec3::X);
        let u = s.cross(f);
        Self::from_cols(
            Vec4::new(s.x, u.x, -f.x, 0.0),
            Vec4::new(s.y, u.y, -f.y, 0.0),
            Vec4::new(s.z, u.z, -f.z, 0.0),
            Vec4::new(-s.dot(eye), -u.dot(eye), f.dot(eye), 1.0),
        )
    }

    pub fn perspective_rh_vk(fov_y_rad: f32, aspect: f32, near: f32, far: f32) -> Self {
        let f = 1.0 / (fov_y_rad * 0.5).tan();
        let inv_range = 1.0 / (near - far);
        Self::from_cols(
            Vec4::new(f / aspect.max(1e-4), 0.0, 0.0, 0.0),
            Vec4::new(0.0, f, 0.0, 0.0),
            Vec4::new(0.0, 0.0, far * inv_range, -1.0),
            Vec4::new(0.0, 0.0, near * far * inv_range, 0.0),
        )
    }

    #[inline]
    pub fn mul_vec4(&self, v: Vec4) -> Vec4 {
        let c = &self.cols;
        Vec4::new(
            c[0][0] * v.x + c[1][0] * v.y + c[2][0] * v.z + c[3][0] * v.w,
            c[0][1] * v.x + c[1][1] * v.y + c[2][1] * v.z + c[3][1] * v.w,
            c[0][2] * v.x + c[1][2] * v.y + c[2][2] * v.z + c[3][2] * v.w,
            c[0][3] * v.x + c[1][3] * v.y + c[2][3] * v.z + c[3][3] * v.w,
        )
    }
}

impl Mul for Mat4 {
    type Output = Self;
    #[inline]
    fn mul(self, rhs: Self) -> Self {
        let c0 = self.mul_vec4(Vec4::new(
            rhs.cols[0][0],
            rhs.cols[0][1],
            rhs.cols[0][2],
            rhs.cols[0][3],
        ));
        let c1 = self.mul_vec4(Vec4::new(
            rhs.cols[1][0],
            rhs.cols[1][1],
            rhs.cols[1][2],
            rhs.cols[1][3],
        ));
        let c2 = self.mul_vec4(Vec4::new(
            rhs.cols[2][0],
            rhs.cols[2][1],
            rhs.cols[2][2],
            rhs.cols[2][3],
        ));
        let c3 = self.mul_vec4(Vec4::new(
            rhs.cols[3][0],
            rhs.cols[3][1],
            rhs.cols[3][2],
            rhs.cols[3][3],
        ));
        Self::from_cols(c0, c1, c2, c3)
    }
}
