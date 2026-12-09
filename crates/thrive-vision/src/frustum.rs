//! Exact 110° egocentric frustum projection, `Arena::raycast_surface` line-of-sight occlusion,
//! and object-permanence last-seen cache (`Spec 05 §2.1`).

use crate::camera::CameraController;
use serde::{Deserialize, Serialize};
use thrive_math::{Mat3, Mat4, Vec3, Vec4, sim_to_render_pos};
use thrive_sim::{Arena, BallState, CarState, EventSimWorld, Team};

/// Per-entity frustum + occlusion visibility verdict.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct VisibilityStatus {
    /// `true` iff projected inside `[-1, 1]^2` NDC, depth `[0, 1]`, and unobstructed line-of-sight.
    pub in_fov: bool,
    /// `true` if inside the frustum cone but blocked by an arena wall, cove, or goalpost.
    pub occluded: bool,
    /// Normalized device coordinates `[ndc_x, ndc_y, ndc_z]` when inside frustum.
    pub ndc: Option<[f32; 3]>,
    /// Straight-line distance from camera eye to entity (Unreal Units).
    pub distance: f32,
    /// Elapsed time since this entity was last directly observed (`0.0` when `in_fov`).
    pub obs_age_secs: f32,
}

/// Project a simulation-space 3D point into Vulkan clip/NDC space (`ndc_x, ndc_y ∈ [-1, 1]`, `ndc_z ∈ [0, 1]`).
#[inline]
pub fn project_sim_to_ndc(world_sim: Vec3, view_proj: &Mat4) -> Option<[f32; 3]> {
    if !world_sim.is_finite() {
        return None;
    }
    let r = sim_to_render_pos(world_sim);
    let clip = view_proj.mul_vec4(Vec4::new(r.x, r.y, r.z, 1.0));
    if !clip.is_finite() || clip.w <= 1e-4 {
        return None;
    }
    let inv_w = 1.0 / clip.w;
    let ndc_x = clip.x * inv_w;
    let ndc_y = clip.y * inv_w;
    let ndc_z = clip.z * inv_w;
    if (-1.0..=1.0).contains(&ndc_x)
        && (-1.0..=1.0).contains(&ndc_y)
        && (0.0..=1.0).contains(&ndc_z)
    {
        Some([ndc_x, ndc_y, ndc_z])
    } else {
        None
    }
}

/// Exact 110° frustum projection + `arena.raycast_surface` line-of-sight occlusion check (`Spec 05 §2.1`).
///
/// `target_clearance_uu` stops the occlusion probe just before the entity surface so a car/ball
/// hugging a wall or floor is not falsely self-occluded by the surface behind it.
pub fn is_entity_visible(
    camera: &CameraController,
    arena: &Arena,
    target_sim: Vec3,
    target_clearance_uu: f32,
) -> VisibilityStatus {
    let (_, _, vp, _) = camera.matrices(camera.settings.aspect);
    is_entity_visible_with_vp(camera.eye_sim, &vp, arena, target_sim, target_clearance_uu)
}

/// Precomputed-matrix variant of [`is_entity_visible`] for zero redundant matrix rebuilds per frame.
pub fn is_entity_visible_with_vp(
    eye_sim: Vec3,
    view_proj: &Mat4,
    arena: &Arena,
    target_sim: Vec3,
    target_clearance_uu: f32,
) -> VisibilityStatus {
    let diff = target_sim - eye_sim;
    let distance = diff.length();

    let Some(ndc) = project_sim_to_ndc(target_sim, view_proj) else {
        return VisibilityStatus {
            in_fov: false,
            occluded: false,
            ndc: None,
            distance,
            obs_age_secs: 0.0,
        };
    };

    let ray_len = (distance - target_clearance_uu.max(12.0)).max(0.0);
    if ray_len > 20.0 {
        let dir = diff / distance;
        // Start slightly forward of the eye to avoid grazing the wall behind the camera
        let start = eye_sim + dir * 8.0;
        let test_len = (ray_len - 8.0).max(0.0);
        if test_len > 4.0 && arena.raycast_surface(start, dir, test_len).is_some() {
            return VisibilityStatus {
                in_fov: false,
                occluded: true,
                ndc: Some(ndc),
                distance,
                obs_age_secs: 0.0,
            };
        }
    }

    VisibilityStatus {
        in_fov: true,
        occluded: false,
        ndc: Some(ndc),
        distance,
        obs_age_secs: 0.0,
    }
}

/// Last-seen ball snapshot for object permanence under 110° FOV occlusion.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct SeenBall {
    pub pos: Vec3,
    pub vel: Vec3,
    pub ang_vel: Vec3,
    pub last_touch_car: Option<u32>,
    pub last_touch_team: Option<Team>,
    pub in_fov: bool,
    pub obs_age_secs: f32,
    pub last_seen_time: f64,
}

impl Default for SeenBall {
    fn default() -> Self {
        Self {
            pos: Vec3::new(0.0, 0.0, 91.25),
            vel: Vec3::ZERO,
            ang_vel: Vec3::ZERO,
            last_touch_car: None,
            last_touch_team: None,
            in_fov: true,
            obs_age_secs: 0.0,
            last_seen_time: 0.0,
        }
    }
}

/// Last-seen car snapshot (teammate or opponent) for object permanence under 110° FOV occlusion.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct SeenCar {
    pub id: u32,
    pub team: Team,
    pub pos: Vec3,
    pub vel: Vec3,
    pub rot: Mat3,
    pub ang_vel: Vec3,
    pub boost: f32,
    pub on_ground: bool,
    pub is_supersonic: bool,
    pub has_flip_reset: bool,
    pub is_demolished: bool,
    pub respawn_at: f64,
    pub in_fov: bool,
    pub obs_age_secs: f32,
    pub last_seen_time: f64,
    pub has_been_seen: bool,
}

impl SeenCar {
    pub fn from_live(car: &CarState, now: f64, in_fov: bool) -> Self {
        Self {
            id: car.id,
            team: car.team,
            pos: car.pos,
            vel: car.vel,
            rot: car.rot,
            ang_vel: car.ang_vel,
            boost: car.boost,
            on_ground: car.on_ground,
            is_supersonic: car.is_supersonic,
            has_flip_reset: car.has_flip_reset,
            is_demolished: car.is_demolished,
            respawn_at: car.respawn_at,
            in_fov,
            obs_age_secs: 0.0,
            last_seen_time: now,
            has_been_seen: in_fov,
        }
    }
}

/// Last-seen state for one of the 34 Soccar boost pads.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct SeenBoostPad {
    pub id: usize,
    pub pos: Vec3,
    pub is_big: bool,
    pub is_active: bool,
    pub respawn_at: f64,
    pub in_fov: bool,
    pub obs_age_secs: f32,
    pub last_seen_time: f64,
}

impl SeenBoostPad {
    /// Estimated remaining cooldown at `now` based strictly on what was last seen.
    #[inline]
    pub fn estimated_cooldown(&self, now: f64) -> f32 {
        if self.is_active {
            0.0
        } else {
            (self.respawn_at - now).max(0.0) as f32
        }
    }

    /// Estimated availability flag at `now` (if a pad was seen empty and its timer elapsed, it's estimated ready).
    #[inline]
    pub fn estimated_active(&self, now: f64) -> bool {
        self.is_active || now >= self.respawn_at
    }
}

/// Per-agent object-permanence last-seen cache for occluded opponents, teammates, ball, and boost pads.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ObjectPermanenceCache {
    pub ball: SeenBall,
    pub cars: Vec<SeenCar>,
    pub boost_pads: Vec<SeenBoostPad>,
}

impl Default for ObjectPermanenceCache {
    fn default() -> Self {
        Self::new(&Arena::soccar(), 0.0)
    }
}

impl ObjectPermanenceCache {
    pub fn new(arena: &Arena, now: f64) -> Self {
        let boost_pads = arena
            .boost_pads
            .iter()
            .map(|p| SeenBoostPad {
                id: p.id,
                pos: p.pos,
                is_big: p.is_big,
                is_active: p.is_active,
                respawn_at: p.respawn_at,
                in_fov: true,
                obs_age_secs: 0.0,
                last_seen_time: now,
            })
            .collect();
        Self {
            ball: SeenBall {
                last_seen_time: now,
                ..Default::default()
            },
            cars: Vec::with_capacity(6),
            boost_pads,
        }
    }

    /// Update all cached entities from `world` under `camera` (`fov_mask = false` gives full omniscience
    /// for `Profile::machine()`).
    pub fn update_from_world(
        &mut self,
        world: &EventSimWorld,
        ego_car_id: u32,
        camera: &CameraController,
        fov_mask: bool,
    ) {
        let now = world.time;
        let (_, _, vp, _) = camera.matrices(camera.settings.aspect);

        // 1. Ball visibility & cache
        let ball_vis = if !fov_mask {
            VisibilityStatus {
                in_fov: true,
                occluded: false,
                ndc: None,
                distance: camera.eye_sim.distance(world.ball.pos),
                obs_age_secs: 0.0,
            }
        } else {
            is_entity_visible_with_vp(
                camera.eye_sim,
                &vp,
                &world.arena,
                world.ball.pos,
                world.ball.radius + 8.0,
            )
        };
        if ball_vis.in_fov {
            self.ball = SeenBall {
                pos: world.ball.pos,
                vel: world.ball.vel,
                ang_vel: world.ball.ang_vel,
                last_touch_car: world.ball.last_touch_car,
                last_touch_team: world.ball.last_touch_team,
                in_fov: true,
                obs_age_secs: 0.0,
                last_seen_time: now,
            };
        } else {
            self.ball.in_fov = false;
            self.ball.obs_age_secs = (now - self.ball.last_seen_time).max(0.0) as f32;
        }

        // 2. Cars (ego is always proprioceptively known; teammates & opponents are FOV-masked)
        let active_ids: Vec<u32> = world.cars.iter().map(|c| c.id).collect();
        self.cars.retain(|c| active_ids.contains(&c.id));

        for car in &world.cars {
            let visible = if !fov_mask || car.id == ego_car_id {
                true
            } else {
                let probe_pos = car.pos + car.up() * 24.0;
                is_entity_visible_with_vp(camera.eye_sim, &vp, &world.arena, probe_pos, 55.0).in_fov
            };

            if let Some(slot) = self.cars.iter_mut().find(|c| c.id == car.id) {
                if visible {
                    *slot = SeenCar::from_live(car, now, true);
                } else {
                    // Strictly mask live state! Retain last-seen position/vel/boost & increment obs_age_secs.
                    slot.in_fov = false;
                    slot.obs_age_secs = (now - slot.last_seen_time).max(0.0) as f32;
                }
            } else if visible {
                self.cars.push(SeenCar::from_live(car, now, true));
            } else {
                // Never seen yet: create a masked placeholder without leaking exact live kinematics.
                // Facing midfield `(0, -sign_y, 0)` with right-handed columns is invariant under both
                // 180-deg Blue<->Orange team inversion and KS-5 post-inversion X-mirror symmetry.
                let sy = car.team.sign_y();
                self.cars.push(SeenCar {
                    id: car.id,
                    team: car.team,
                    pos: Vec3::new(0.0, sy * 3000.0, 18.0),
                    vel: Vec3::ZERO,
                    rot: Mat3 {
                        cols: [[0.0, -sy, 0.0], [sy, 0.0, 0.0], [0.0, 0.0, 1.0]],
                    },
                    ang_vel: Vec3::ZERO,
                    boost: 33.333,
                    on_ground: true,
                    is_supersonic: false,
                    has_flip_reset: false,
                    is_demolished: false,
                    respawn_at: 0.0,
                    in_fov: false,
                    obs_age_secs: (now.max(1.0)) as f32,
                    last_seen_time: 0.0,
                    has_been_seen: false,
                });
            }
        }

        // 3. Boost pads
        if self.boost_pads.len() != world.arena.boost_pads.len() {
            *self = Self::new(&world.arena, now);
            return self.update_from_world(world, ego_car_id, camera, fov_mask);
        }
        let ego_pos_opt = world.cars.iter().find(|c| c.id == ego_car_id).map(|c| c.pos);
        for (i, live_pad) in world.arena.boost_pads.iter().enumerate() {
            let visible = if !fov_mask {
                true
            } else {
                is_entity_visible_with_vp(
                    camera.eye_sim,
                    &vp,
                    &world.arena,
                    live_pad.pos,
                    48.0,
                )
                .in_fov
            };
            // Proprioceptive pad awareness: driving directly over a pad reveals its state even off-FOV
            // without falsely marking `in_fov = true`.
            let ego_on_pad = ego_pos_opt.is_some_and(|ep| {
                let rad = if live_pad.is_big { 215.0_f32 } else { 150.0_f32 };
                let dx = ep.x - live_pad.pos.x;
                let dy = ep.y - live_pad.pos.y;
                (dx * dx + dy * dy) <= rad * rad && (ep.z - live_pad.pos.z).abs() <= 120.0
            });
            let slot = &mut self.boost_pads[i];
            slot.pos = live_pad.pos;
            slot.is_big = live_pad.is_big;
            if visible || ego_on_pad {
                slot.is_active = live_pad.is_active;
                slot.respawn_at = live_pad.respawn_at;
                slot.in_fov = visible;
                slot.obs_age_secs = 0.0;
                slot.last_seen_time = now;
            } else {
                slot.in_fov = false;
                slot.obs_age_secs = (now - slot.last_seen_time).max(0.0) as f32;
            }
        }
    }

    pub fn car(&self, car_id: u32) -> Option<&SeenCar> {
        self.cars.iter().find(|c| c.id == car_id)
    }

    pub fn seed_ball(&mut self, ball: &BallState, now: f64) {
        self.ball = SeenBall {
            pos: ball.pos,
            vel: ball.vel,
            ang_vel: ball.ang_vel,
            last_touch_car: ball.last_touch_car,
            last_touch_team: ball.last_touch_team,
            in_fov: true,
            obs_age_secs: 0.0,
            last_seen_time: now,
        };
    }
}
