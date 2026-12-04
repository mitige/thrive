use crate::constants::*;
use serde::{Deserialize, Serialize};
use thrive_math::Vec3;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[repr(u8)]
pub enum Team {
    Blue = 0,
    Orange = 1,
}

impl Team {
    #[inline]
    pub const fn opposite(self) -> Self {
        match self {
            Team::Blue => Team::Orange,
            Team::Orange => Team::Blue,
        }
    }

    #[inline]
    pub const fn sign_y(self) -> f32 {
        match self {
            Team::Blue => -1.0,
            Team::Orange => 1.0,
        }
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct BoostPad {
    pub id: usize,
    pub pos: Vec3,
    pub is_big: bool,
    pub is_active: bool,
    /// Continuous simulation timestamp when the pad respawns (`<= now` if active).
    pub respawn_at: f64,
}

impl BoostPad {
    #[inline]
    pub fn remaining_cooldown(&self, now: f64) -> f32 {
        if self.is_active {
            0.0
        } else {
            (self.respawn_at - now).max(0.0) as f32
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct SurfaceHit {
    pub penetration: f32,
    pub normal: Vec3,
    pub point: Vec3,
}

/// Canonical 34 Soccar boost pads in exact Y-symmetric RLGym/RLBot order
/// (fixing `despair-physics/arena.rs:206`'s `3310 -> 3308` Y typo).
pub const SOCCAR_PAD_COORDS: [(f32, f32, f32, bool); 34] = [
    (0.0, -4240.0, 70.0, false),
    (-1792.0, -4184.0, 70.0, false),
    (1792.0, -4184.0, 70.0, false),
    (-3072.0, -4096.0, 73.0, true),
    (3072.0, -4096.0, 73.0, true),
    (-940.0, -3308.0, 70.0, false),
    (940.0, -3308.0, 70.0, false),
    (0.0, -2816.0, 70.0, false),
    (-3584.0, -2484.0, 70.0, false),
    (3584.0, -2484.0, 70.0, false),
    (-1788.0, -2300.0, 70.0, false),
    (1788.0, -2300.0, 70.0, false),
    (-2048.0, -1036.0, 70.0, false),
    (0.0, -1024.0, 70.0, false),
    (2048.0, -1036.0, 70.0, false),
    (-3584.0, 0.0, 73.0, true),
    (-1024.0, 0.0, 70.0, false),
    (1024.0, 0.0, 70.0, false),
    (3584.0, 0.0, 73.0, true),
    (-2048.0, 1036.0, 70.0, false),
    (0.0, 1024.0, 70.0, false),
    (2048.0, 1036.0, 70.0, false),
    (-1788.0, 2300.0, 70.0, false),
    (1788.0, 2300.0, 70.0, false),
    (-3584.0, 2484.0, 70.0, false),
    (3584.0, 2484.0, 70.0, false),
    (0.0, 2816.0, 70.0, false),
    (-940.0, 3308.0, 70.0, false),
    (940.0, 3308.0, 70.0, false),
    (-3072.0, 4096.0, 73.0, true),
    (3072.0, 4096.0, 73.0, true),
    (-1792.0, 4184.0, 70.0, false),
    (1792.0, 4184.0, 70.0, false),
    (0.0, 4240.0, 70.0, false),
];

/// Big boost pad indices in canonical 34-pad ordering.
pub const BIG_PAD_INDICES: [usize; 6] = [3, 4, 15, 18, 29, 30];

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Arena {
    pub half_width: f32,
    pub half_length: f32,
    pub ceiling_z: f32,
    pub corner_bevel: f32,
    pub goal_half_width: f32,
    pub goal_height: f32,
    pub goal_depth: f32,
    pub boost_pads: Vec<BoostPad>,
}

impl Default for Arena {
    fn default() -> Self {
        Self::soccar()
    }
}

impl Arena {
    pub fn soccar() -> Self {
        let boost_pads = SOCCAR_PAD_COORDS
            .iter()
            .enumerate()
            .map(|(id, &(x, y, z, is_big))| BoostPad {
                id,
                pos: Vec3::new(x, y, z),
                is_big,
                is_active: true,
                respawn_at: 0.0,
            })
            .collect();
        Self {
            half_width: FIELD_HALF_WIDTH,
            half_length: FIELD_HALF_LENGTH,
            ceiling_z: FIELD_CEILING_Z,
            corner_bevel: CORNER_BEVEL_SIZE,
            goal_half_width: GOAL_HALF_WIDTH,
            goal_height: GOAL_HEIGHT,
            goal_depth: GOAL_DEPTH,
            boost_pads,
        }
    }

    pub fn reset_pads(&mut self) {
        for pad in &mut self.boost_pads {
            pad.is_active = true;
            pad.respawn_at = 0.0;
        }
    }

    /// Standard Rocket League 5 symmetric Soccar kickoff spawns `(pos, yaw_rad)`.
    pub fn kickoff_spawn(&self, team: Team, slot: usize) -> (Vec3, f32) {
        let s = team.sign_y();
        let (x, y, yaw) = match slot % 5 {
            0 => (-2048.0 * s, 2560.0 * s, if team == Team::Blue { 2.356_194_5 } else { -0.785_398_2 }),
            1 => (2048.0 * s, 2560.0 * s, if team == Team::Blue { 0.785_398_2 } else { -2.356_194_5 }),
            2 => (-256.0 * s, 3840.0 * s, if team == Team::Blue { core::f32::consts::FRAC_PI_2 } else { -core::f32::consts::FRAC_PI_2 }),
            3 => (256.0 * s, 3840.0 * s, if team == Team::Blue { core::f32::consts::FRAC_PI_2 } else { -core::f32::consts::FRAC_PI_2 }),
            _ => (0.0, 4608.0 * s, if team == Team::Blue { core::f32::consts::FRAC_PI_2 } else { -core::f32::consts::FRAC_PI_2 }),
        };
        (Vec3::new(x, y, 18.0), yaw)
    }

    pub fn demo_respawn(&self, team: Team, right_side: bool) -> (Vec3, f32) {
        let s = team.sign_y();
        let x = if right_side { 2304.0 } else { -2304.0 } * (-s);
        let y = (self.half_length - 512.0) * s;
        let yaw = if team == Team::Blue {
            core::f32::consts::FRAC_PI_2
        } else {
            -core::f32::consts::FRAC_PI_2
        };
        (Vec3::new(x, y, 18.0), yaw)
    }

    #[inline]
    pub fn in_goal_opening_xy(&self, p: Vec3) -> bool {
        p.x.abs() < self.goal_half_width && p.z < self.goal_height
    }

    /// Check if ball crossed goal plane; returns scoring team.
    /// RocketSim `IsBallScored`: |ball_y| > `SOCCAR_GOAL_SCORE_BASE_THRESHOLD_Y` (5124.25)
    /// + ball radius — the scoring plane sits 4.25 uu behind the back-wall plane.
    #[inline]
    pub fn check_goal_scored(&self, ball_pos: Vec3, ball_radius: f32) -> Option<Team> {
        if ball_pos.x.abs() < self.goal_half_width && ball_pos.z < self.goal_height {
            if ball_pos.y > GOAL_SCORE_THRESHOLD_Y + ball_radius {
                return Some(Team::Blue);
            }
            if ball_pos.y < -(GOAL_SCORE_THRESHOLD_Y + ball_radius) {
                return Some(Team::Orange);
            }
        }
        None
    }

    /// Exact C1-smooth horizontal perimeter clearance `(d_wall, inward_normal, faces_back_wall)`.
    pub fn perimeter_wall_clearance_xy(&self, pos: Vec3) -> (f32, Vec3, bool) {
        let sx = if pos.x >= 0.0 { 1.0_f32 } else { -1.0_f32 };
        let sy = if pos.y >= 0.0 { 1.0_f32 } else { -1.0_f32 };
        let ax = pos.x.abs();
        let ay = pos.y.abs();
        let w = self.half_width;
        let l = self.half_length;
        let b = self.corner_bevel;

        let rf = FLOOR_WALL_CURVE_R.min(b * 0.45);
        let t = rf * (core::f32::consts::SQRT_2 - 1.0);
        let c1x = w - rf;
        let c1y = l - b - t;
        let c2x = w - b - t;
        let c2y = l - rf;

        if rf > 1.0 && ax > c1x && ay > c1y && (ay - c1y) < (ax - c1x) {
            let dx = ax - c1x;
            let dy = ay - c1y;
            let r = (dx * dx + dy * dy).sqrt().max(1e-5);
            return (rf - r, Vec3::new(-sx * (dx / r), -sy * (dy / r), 0.0), false);
        }
        if rf > 1.0 && ax > c2x && ay > c2y && (ax - c2x) < (ay - c2y) {
            let dx = ax - c2x;
            let dy = ay - c2y;
            let r = (dx * dx + dy * dy).sqrt().max(1e-5);
            return (rf - r, Vec3::new(-sx * (dx / r), -sy * (dy / r), 0.0), false);
        }

        let d_side = w - ax;
        let d_back = l - ay;
        let d_corner = ((w + l - b) - (ax + ay)) * core::f32::consts::FRAC_1_SQRT_2;

        if d_corner <= d_side && d_corner <= d_back {
            (
                d_corner,
                Vec3::new(-sx, -sy, 0.0) * core::f32::consts::FRAC_1_SQRT_2,
                false,
            )
        } else if d_side <= d_back {
            (d_side, Vec3::new(-sx, 0.0, 0.0), false)
        } else {
            (d_back, Vec3::new(0.0, -sy, 0.0), true)
        }
    }

    /// Signed interior clearance `d >= 0` from point `pos` to nearest arena surface + inward normal
    /// + local radius of curvature (`256 uu` in coves/fillets, `1e6` on flats) for Conservative Advancement TOI
    /// and adaptive contact-island step sizing.
    pub fn sdf_clearance_and_normal(&self, pos: Vec3) -> (f32, Vec3, f32) {
        let in_goal_mouth = self.in_goal_opening_xy(pos);
        let deep_in_goal = pos.y.abs() > self.half_length + 10.0 && in_goal_mouth;

        let mut best_d = f32::INFINITY;
        let mut best_n = Vec3::Z;
        let mut local_r = 1e6_f32;

        let mut consider = |d: f32, n: Vec3, r: f32| {
            if d < best_d {
                best_d = d;
                best_n = n;
                local_r = r;
            }
        };

        if deep_in_goal {
            consider(pos.z, Vec3::Z, 1e6);
            consider(self.goal_height - pos.z, -Vec3::Z, 1e6);
            consider(self.goal_half_width - pos.x, -Vec3::X, 1e6);
            consider(pos.x + self.goal_half_width, Vec3::X, 1e6);
            let max_y = self.half_length + self.goal_depth;
            consider(max_y - pos.y, -Vec3::Y, 1e6);
            consider(pos.y + max_y, Vec3::Y, 1e6);
        } else {
            let (d_wall, n_wall, faces_back) = self.perimeter_wall_clearance_xy(pos);
            let wall_open_for_goal = faces_back && in_goal_mouth;
            let r_c = FLOOR_WALL_CURVE_R;
            let in_floor_cove = !wall_open_for_goal && pos.z < r_c && d_wall < r_c;
            let in_ceil_cove = !wall_open_for_goal && pos.z > self.ceiling_z - r_c && d_wall < r_c;

            if in_floor_cove {
                let u = r_c - d_wall;
                let v = r_c - pos.z;
                let radial = (u * u + v * v).sqrt().max(1e-4);
                let n = (n_wall * (u / radial) + Vec3::Z * (v / radial)).normalized_or(Vec3::Z);
                consider(r_c - radial, n, r_c);
            } else if in_ceil_cove {
                let u = r_c - d_wall;
                let v = pos.z - (self.ceiling_z - r_c);
                let radial = (u * u + v * v).sqrt().max(1e-4);
                let n = (n_wall * (u / radial) - Vec3::Z * (v / radial)).normalized_or(-Vec3::Z);
                consider(r_c - radial, n, r_c);
            } else {
                consider(pos.z, Vec3::Z, 1e6);
                consider(self.ceiling_z - pos.z, -Vec3::Z, 1e6);
                if !wall_open_for_goal {
                    consider(d_wall, n_wall, 1e6);
                }
            }

            if wall_open_for_goal && pos.y.abs() > self.half_length - 200.0 {
                consider(self.goal_height - pos.z, -Vec3::Z, 1e6);
                consider(self.goal_half_width - pos.x, -Vec3::X, 1e6);
                consider(pos.x + self.goal_half_width, Vec3::X, 1e6);
            }
        }

        // Goalposts & crossbar cylindrical edges
        for &goal_y in &[-self.half_length, self.half_length] {
            let cx = pos.x.clamp(-self.goal_half_width, self.goal_half_width);
            let diff = pos - Vec3::new(cx, goal_y, self.goal_height);
            let dist = diff.length();
            if dist > 1e-4 {
                consider(dist - GOAL_POST_RADIUS, diff / dist, GOAL_POST_RADIUS);
            }
            for &post_x in &[-self.goal_half_width, self.goal_half_width] {
                let cz = pos.z.clamp(0.0, self.goal_height);
                let diff = pos - Vec3::new(post_x, goal_y, cz);
                let dist = diff.length();
                if dist > 1e-4 {
                    consider(dist - GOAL_POST_RADIUS, diff / dist, GOAL_POST_RADIUS);
                }
            }
        }

        (best_d, best_n, local_r)
    }

    /// Evaluate all active surface contacts for a sphere of `radius` at `pos`
    /// (exact 1:1 parity with `despair-physics/src/arena.rs::collide_sphere`).
    pub fn collide_sphere(&self, pos: Vec3, radius: f32) -> Vec<SurfaceHit> {
        let mut hits = Vec::with_capacity(6);
        let in_goal_mouth = self.in_goal_opening_xy(pos);
        let deep_in_goal = pos.y.abs() > self.half_length + 10.0 && in_goal_mouth;
        let r_curve = FLOOR_WALL_CURVE_R;
        let r_ceil = WALL_CEILING_CURVE_R;

        if deep_in_goal {
            if pos.z < radius {
                hits.push(SurfaceHit {
                    penetration: radius - pos.z,
                    normal: Vec3::Z,
                    point: Vec3::new(pos.x, pos.y, 0.0),
                });
            }
            if pos.z + radius > self.goal_height {
                hits.push(SurfaceHit {
                    penetration: (pos.z + radius) - self.goal_height,
                    normal: -Vec3::Z,
                    point: Vec3::new(pos.x, pos.y, self.goal_height),
                });
            }
            if pos.x + radius > self.goal_half_width {
                hits.push(SurfaceHit {
                    penetration: (pos.x + radius) - self.goal_half_width,
                    normal: -Vec3::X,
                    point: Vec3::new(self.goal_half_width, pos.y, pos.z),
                });
            }
            if pos.x - radius < -self.goal_half_width {
                hits.push(SurfaceHit {
                    penetration: -self.goal_half_width - (pos.x - radius),
                    normal: Vec3::X,
                    point: Vec3::new(-self.goal_half_width, pos.y, pos.z),
                });
            }
            let max_goal_y = self.half_length + self.goal_depth;
            if pos.y + radius > max_goal_y {
                hits.push(SurfaceHit {
                    penetration: (pos.y + radius) - max_goal_y,
                    normal: -Vec3::Y,
                    point: Vec3::new(pos.x, max_goal_y, pos.z),
                });
            }
            if pos.y - radius < -max_goal_y {
                hits.push(SurfaceHit {
                    penetration: -max_goal_y - (pos.y - radius),
                    normal: Vec3::Y,
                    point: Vec3::new(pos.x, -max_goal_y, pos.z),
                });
            }
        } else {
            let (d_wall, n_wall, faces_back) = self.perimeter_wall_clearance_xy(pos);
            let wall_open_for_goal = faces_back && in_goal_mouth;

            let in_floor_cove = !wall_open_for_goal && pos.z < r_curve && d_wall < r_curve;
            let in_ceil_cove = !wall_open_for_goal && pos.z > self.ceiling_z - r_ceil && d_wall < r_ceil;

            if in_floor_cove {
                let u = r_curve - d_wall;
                let v = r_curve - pos.z;
                let radial = (u * u + v * v).sqrt();
                if radial + radius > r_curve && radial > 1e-4 {
                    let pen = (radial + radius) - r_curve;
                    let n = (n_wall * (u / radial) + Vec3::Z * (v / radial)).normalized_or(Vec3::Z);
                    hits.push(SurfaceHit {
                        penetration: pen,
                        normal: n,
                        point: pos - n * (radius - pen),
                    });
                }
            } else if in_ceil_cove {
                let u = r_ceil - d_wall;
                let v = pos.z - (self.ceiling_z - r_ceil);
                let radial = (u * u + v * v).sqrt();
                if radial + radius > r_ceil && radial > 1e-4 {
                    let pen = (radial + radius) - r_ceil;
                    let n = (n_wall * (u / radial) - Vec3::Z * (v / radial)).normalized_or(-Vec3::Z);
                    hits.push(SurfaceHit {
                        penetration: pen,
                        normal: n,
                        point: pos - n * (radius - pen),
                    });
                }
            } else {
                if pos.z < radius {
                    hits.push(SurfaceHit {
                        penetration: radius - pos.z,
                        normal: Vec3::Z,
                        point: Vec3::new(pos.x, pos.y, 0.0),
                    });
                }
                if pos.z + radius > self.ceiling_z {
                    hits.push(SurfaceHit {
                        penetration: (pos.z + radius) - self.ceiling_z,
                        normal: -Vec3::Z,
                        point: Vec3::new(pos.x, pos.y, self.ceiling_z),
                    });
                }
                if !wall_open_for_goal && d_wall < radius {
                    let pen = radius - d_wall;
                    hits.push(SurfaceHit {
                        penetration: pen,
                        normal: n_wall,
                        point: pos - n_wall * d_wall,
                    });
                }
            }

            if wall_open_for_goal && pos.y.abs() + radius > self.half_length {
                if pos.z + radius > self.goal_height {
                    hits.push(SurfaceHit {
                        penetration: (pos.z + radius) - self.goal_height,
                        normal: -Vec3::Z,
                        point: Vec3::new(pos.x, pos.y, self.goal_height),
                    });
                }
                if pos.x + radius > self.goal_half_width {
                    hits.push(SurfaceHit {
                        penetration: (pos.x + radius) - self.goal_half_width,
                        normal: -Vec3::X,
                        point: Vec3::new(self.goal_half_width, pos.y, pos.z),
                    });
                }
                if pos.x - radius < -self.goal_half_width {
                    hits.push(SurfaceHit {
                        penetration: -self.goal_half_width - (pos.x - radius),
                        normal: Vec3::X,
                        point: Vec3::new(-self.goal_half_width, pos.y, pos.z),
                    });
                }
            }
        }

        // Goalposts & crossbar
        let post_r = GOAL_POST_RADIUS;
        for &goal_y in &[-self.half_length, self.half_length] {
            let cx = pos.x.clamp(-self.goal_half_width, self.goal_half_width);
            let bar_pt = Vec3::new(cx, goal_y, self.goal_height);
            let diff = pos - bar_pt;
            let dist = diff.length();
            if dist < radius + post_r && dist > 1e-4 {
                hits.push(SurfaceHit {
                    penetration: radius + post_r - dist,
                    normal: diff / dist,
                    point: bar_pt,
                });
            }
            for &post_x in &[-self.goal_half_width, self.goal_half_width] {
                let cz = pos.z.clamp(0.0, self.goal_height);
                let post_pt = Vec3::new(post_x, goal_y, cz);
                let diff = pos - post_pt;
                let dist = diff.length();
                if dist < radius + post_r && dist > 1e-4 {
                    hits.push(SurfaceHit {
                        penetration: radius + post_r - dist,
                        normal: diff / dist,
                        point: post_pt,
                    });
                }
            }
        }

        hits
    }

    /// Bounded-step deterministic raycast against the C1 arena SDF (21 evaluations max).
    pub fn raycast_surface(&self, origin: Vec3, dir: Vec3, max_dist: f32) -> Option<(f32, Vec3, Vec3)> {
        let dir = dir.normalized_or_zero();
        if dir.length_sq() < 1e-6 || max_dist <= 0.0 {
            return None;
        }
        let steps = 16;
        let step_len = max_dist / steps as f32;
        let probe_r = 2.0;
        let init_hits = self.collide_sphere(origin, probe_r);
        if let Some(best) = init_hits
            .iter()
            .max_by(|a, b| a.penetration.total_cmp(&b.penetration))
        {
            return Some((0.0, best.point, best.normal));
        }
        let mut prev_t = 0.0;
        for i in 1..=steps {
            let t = i as f32 * step_len;
            let p = origin + dir * t;
            let hits = self.collide_sphere(p, probe_r);
            if let Some(best) = hits
                .iter()
                .max_by(|a, b| a.penetration.total_cmp(&b.penetration))
            {
                let mut lo = prev_t;
                let mut hi = t;
                let mut best_hit = *best;
                for _ in 0..5 {
                    let mid = 0.5 * (lo + hi);
                    let pm = origin + dir * mid;
                    let mh = self.collide_sphere(pm, probe_r);
                    if let Some(h) = mh
                        .iter()
                        .max_by(|a, b| a.penetration.total_cmp(&b.penetration))
                    {
                        hi = mid;
                        best_hit = *h;
                    } else {
                        lo = mid;
                    }
                }
                return Some((hi, best_hit.point, best_hit.normal));
            }
            prev_t = t;
        }
        None
    }
}
