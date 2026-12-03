use crate::{Mat3, Vec3};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct Aabb {
    pub min: Vec3,
    pub max: Vec3,
}

impl Aabb {
    pub const fn new(min: Vec3, max: Vec3) -> Self {
        Self { min, max }
    }

    pub fn contains(&self, p: Vec3) -> bool {
        p.x >= self.min.x
            && p.x <= self.max.x
            && p.y >= self.min.y
            && p.y <= self.max.y
            && p.z >= self.min.z
            && p.z <= self.max.z
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct Obb {
    pub center: Vec3,
    pub half_extents: Vec3,
    pub rot: Mat3,
}

impl Obb {
    pub fn closest_point(&self, point: Vec3) -> Vec3 {
        let rel = point - self.center;
        let local = self.rot.transpose_mul_vec3(rel);
        let clamped = Vec3::new(
            local.x.clamp(-self.half_extents.x, self.half_extents.x),
            local.y.clamp(-self.half_extents.y, self.half_extents.y),
            local.z.clamp(-self.half_extents.z, self.half_extents.z),
        );
        self.center + self.rot.mul_vec3(clamped)
    }

    pub fn distance_to_point(&self, point: Vec3) -> f32 {
        let rel = point - self.center;
        let local = self.rot.transpose_mul_vec3(rel);
        let clamped = Vec3::new(
            local.x.clamp(-self.half_extents.x, self.half_extents.x),
            local.y.clamp(-self.half_extents.y, self.half_extents.y),
            local.z.clamp(-self.half_extents.z, self.half_extents.z),
        );
        (local - clamped).length()
    }

    pub fn intersect_sphere(&self, sphere: &Sphere) -> Option<(Vec3, Vec3, f32)> {
        let rel = sphere.center - self.center;
        let local = self.rot.transpose_mul_vec3(rel);
        let clamped = Vec3::new(
            local.x.clamp(-self.half_extents.x, self.half_extents.x),
            local.y.clamp(-self.half_extents.y, self.half_extents.y),
            local.z.clamp(-self.half_extents.z, self.half_extents.z),
        );
        let diff_local = local - clamped;
        let dist_sq = diff_local.length_sq();
        if dist_sq > sphere.radius * sphere.radius {
            return None;
        }
        let contact_world = self.center + self.rot.mul_vec3(clamped);
        if dist_sq > 1e-8 {
            let dist = dist_sq.sqrt();
            let normal_local = diff_local / dist;
            let normal_world = self.rot.mul_vec3(normal_local).normalized_or(Vec3::Z);
            Some((contact_world, normal_world, sphere.radius - dist))
        } else {
            let dx = self.half_extents.x - local.x.abs();
            let dy = self.half_extents.y - local.y.abs();
            let dz = self.half_extents.z - local.z.abs();
            let (normal_local, depth) = if dx <= dy && dx <= dz {
                (
                    Vec3::new(if local.x >= 0.0 { 1.0 } else { -1.0 }, 0.0, 0.0),
                    dx + sphere.radius,
                )
            } else if dy <= dz {
                (
                    Vec3::new(0.0, if local.y >= 0.0 { 1.0 } else { -1.0 }, 0.0),
                    dy + sphere.radius,
                )
            } else {
                (
                    Vec3::new(0.0, 0.0, if local.z >= 0.0 { 1.0 } else { -1.0 }),
                    dz + sphere.radius,
                )
            };
            let normal_world = self.rot.mul_vec3(normal_local).normalized_or(Vec3::Z);
            Some((contact_world, normal_world, depth))
        }
    }

    pub fn corners(&self) -> [Vec3; 8] {
        let ex = self.rot.col(0) * self.half_extents.x;
        let ey = self.rot.col(1) * self.half_extents.y;
        let ez = self.rot.col(2) * self.half_extents.z;
        [
            self.center - ex - ey - ez,
            self.center + ex - ey - ez,
            self.center - ex + ey - ez,
            self.center + ex + ey - ez,
            self.center - ex - ey + ez,
            self.center + ex - ey + ez,
            self.center - ex + ey + ez,
            self.center + ex + ey + ez,
        ]
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct Sphere {
    pub center: Vec3,
    pub radius: f32,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct Plane {
    pub normal: Vec3,
    pub d: f32,
}

impl Plane {
    pub fn from_point_normal(point: Vec3, normal: Vec3) -> Self {
        let n = normal.normalized_or(Vec3::Z);
        Self { normal: n, d: n.dot(point) }
    }

    #[inline]
    pub fn signed_distance(&self, p: Vec3) -> f32 {
        self.normal.dot(p) - self.d
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct Ray {
    pub origin: Vec3,
    pub dir: Vec3,
}

impl Ray {
    pub fn new(origin: Vec3, dir: Vec3) -> Self {
        Self { origin, dir: dir.normalized_or(Vec3::X) }
    }

    #[inline]
    pub fn at(&self, t: f32) -> Vec3 {
        self.origin + self.dir * t
    }
}
