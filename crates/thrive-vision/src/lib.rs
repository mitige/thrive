#![forbid(unsafe_code)]

//! `thrive-vision`: 110° Ball/Car-Cam frustum, `Arena::raycast_surface` occlusion masking,
//! active vision (`ball_cam_toggle` with 180 ms cooldown, `swivel_x`, `look_back`),
//! object-permanence last-seen cache, and Dual-Channel 64-entry continuous-time Perception Delay Ring.

pub mod camera;
pub mod frustum;
pub mod perception;

pub use camera::{
    ActiveVisionInput, ActiveVisionTelemetry, BALL_CAM_TOGGLE_COOLDOWN_SECS, CameraController,
    CameraMode, CameraSettings, DEFAULT_ASPECT_RATIO, MAX_SWIVEL_YAW_RAD,
};
pub use frustum::{
    ObjectPermanenceCache, SeenBall, SeenBoostPad, SeenCar, VisibilityStatus, is_entity_visible,
    is_entity_visible_with_vp, project_sim_to_ndc,
};
pub use perception::{
    BALLISTIC_RESIDUAL_SCALE, DualChannelPerception, ELITE_DELAY_MEDIAN_SECS, ELITE_DELAY_SPREAD,
    OU_ATTENTION_TAU_SECS, OWN_EYE_GLIDE_MAX_SECS, OwnEyeGlide, PERCEPTION_RING_CAP,
    PerceivedEntity, PerceptionRing, REACTION_FLOOR_SECS, STEADINESS_LOOKBACK_SECS,
    VISUAL_DELAY_MAX_SECS, VISUAL_DELAY_MIN_SECS, VisionProfile,
};

use thrive_math::Vec3;
use thrive_sim::EventSimWorld;

/// Per-agent vision pipeline combining active camera control, 110° FOV object-permanence cache,
/// and the dual-channel 64-entry continuous-time perception delay ring.
#[derive(Debug, Clone)]
pub struct VisionSystem {
    pub camera: CameraController,
    pub cache: ObjectPermanenceCache,
    pub perception: DualChannelPerception,
}

/// Complete perceived world view passed directly into `thrive-obs`.
#[derive(Debug, Clone)]
pub struct PerceivedWorldView {
    pub time: f64,
    pub ego_car_id: u32,
    pub ego_glided_pos: Vec3,
    pub camera_triplet: [f32; 3],
    pub visual_delay_secs: f64,
    pub ball: SeenBall,
    pub cars: Vec<PerceivedCarView>,
    pub boost_pads: Vec<SeenBoostPad>,
}

/// Combined object-permanence + Channel-B delayed perception for one non-ego car.
#[derive(Debug, Clone, Copy)]
pub struct PerceivedCarView {
    pub seen: SeenCar,
    pub steadiness: f32,
}

impl VisionSystem {
    pub fn new(settings: CameraSettings, profile: VisionProfile, seed: u64) -> Self {
        Self {
            camera: CameraController::new(settings),
            cache: ObjectPermanenceCache::default(),
            perception: DualChannelPerception::new(profile, seed),
        }
    }

    pub fn elite(seed: u64) -> Self {
        Self::new(CameraSettings::default(), VisionProfile::elite(), seed)
    }

    pub fn machine() -> Self {
        Self::new(CameraSettings::default(), VisionProfile::machine(), 0)
    }

    /// Advance active camera, FOV occlusion cache, and dual-channel delay ring for one event gap `dt`.
    pub fn observe(
        &mut self,
        world: &EventSimWorld,
        ego_car_id: u32,
        input: ActiveVisionInput,
        dt: f64,
    ) -> PerceivedWorldView {
        let dt_f32 = dt.max(0.0) as f32;
        self.camera
            .update_match(world, Some(ego_car_id), input, dt_f32);
        let d_vis = self.perception.step_attention(dt);
        let fov_mask = self.perception.profile.fov_mask;

        self.cache
            .update_from_world(world, ego_car_id, &self.camera, fov_mask);

        let ego_live_pos = world
            .cars
            .iter()
            .find(|c| c.id == ego_car_id)
            .map(|c| c.pos)
            .unwrap_or(Vec3::ZERO);
        let ego_glided_pos = self.perception.perceive_own_position(world.time, ego_live_pos);

        // Channel A ball perception when visible; otherwise keep cached object-permanence ball
        let mut seen_ball = self.cache.ball;
        if seen_ball.in_fov {
            let p_ball = self.perception.perceive_ball(
                world.time,
                &world.ball,
                world.gravity_z as f64,
                self.camera.in_saccade_transition,
            );
            seen_ball.pos = p_ball.pos;
            seen_ball.vel = p_ball.vel;
        }

        // Channel B per-car perception when visible; otherwise hold object-permanence memory
        let mut cars = Vec::with_capacity(self.cache.cars.len());
        for &seen in &self.cache.cars {
            if seen.id == ego_car_id {
                cars.push(PerceivedCarView {
                    seen,
                    steadiness: 1.0,
                });
                continue;
            }
            let mut adjusted = seen;
            let steadiness = if seen.in_fov {
                let p = self
                    .perception
                    .perceive_car(world.time, seen.id, seen.pos, seen.vel);
                adjusted.pos = p.pos;
                adjusted.vel = p.vel;
                p.steadiness
            } else {
                self.perception.car_steadiness(world.time, seen.id)
            };
            cars.push(PerceivedCarView {
                seen: adjusted,
                steadiness,
            });
        }

        PerceivedWorldView {
            time: world.time,
            ego_car_id,
            ego_glided_pos,
            camera_triplet: self.camera.obs_camera_triplet(),
            visual_delay_secs: d_vis,
            ball: seen_ball,
            cars,
            boost_pads: self.cache.boost_pads.clone(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use thrive_sim::{CarState, HitboxPreset, Team};

    #[test]
    fn camera_defaults_cooldown_and_wall_anti_clip() {
        let s = CameraSettings::default();
        assert_eq!(s.fov_deg, 110.0);
        assert_eq!(s.distance, 270.0);
        assert_eq!(s.height, 100.0);
        assert_eq!(s.angle_deg, -4.0);
        assert_eq!(s.stiffness, 0.45);
        assert_eq!(s.swivel_speed, 5.0);
        assert_eq!(s.transition_speed, 1.5);

        let mut world = EventSimWorld::new(300.0);
        let mut car = CarState::new(1, Team::Blue, HitboxPreset::Octane);
        car.spawn_at(Vec3::new(4050.0, 0.0, 18.0), 0.0, 100.0, 0.0);
        world.cars.push(car);

        let mut cam = CameraController::default();
        assert!(cam.try_toggle_ball_cam(0.0));
        assert_eq!(cam.mode, CameraMode::CarCam);
        // Must reject second toggle within 180 ms cooldown
        assert!(!cam.try_toggle_ball_cam(0.100));
        assert!(!cam.try_toggle_ball_cam(0.179));
        assert_eq!(cam.mode, CameraMode::CarCam);
        // Must accept after >= 180 ms
        assert!(cam.try_toggle_ball_cam(0.181));
        assert_eq!(cam.mode, CameraMode::BallCam);

        for _ in 0..30 {
            world.time += 1.0 / 60.0;
            cam.update_match(&world, Some(1), ActiveVisionInput::default(), 1.0 / 60.0);
        }
        assert!(cam.eye_sim.x.abs() <= world.arena.half_width);
        assert!(cam.eye_sim.y.abs() <= world.arena.half_length);
        assert!(cam.eye_sim.z >= 20.0);
    }

    #[test]
    fn frustum_visibility_occlusion_and_object_permanence() {
        let mut world = EventSimWorld::new(300.0);
        let mut ego = CarState::new(1, Team::Blue, HitboxPreset::Octane);
        ego.spawn_at(Vec3::new(0.0, -2000.0, 18.0), std::f32::consts::FRAC_PI_2, 100.0, 0.0);
        let mut opp_behind = CarState::new(2, Team::Orange, HitboxPreset::Octane);
        opp_behind.spawn_at(Vec3::new(0.0, -3500.0, 18.0), -std::f32::consts::FRAC_PI_2, 50.0, 0.0);
        world.cars.push(ego);
        world.cars.push(opp_behind);
        world.ball.pos = Vec3::new(0.0, 0.0, 91.25);

        let mut vision = VisionSystem::elite(42);
        vision.camera.snap_to_car(&world, Some(1));

        // Ball straight ahead is visible; opponent directly behind is NOT in 110 deg frustum
        let ball_vis = is_entity_visible(&vision.camera, &world.arena, world.ball.pos, 95.0);
        let opp_vis = is_entity_visible(&vision.camera, &world.arena, world.cars[1].pos + Vec3::new(0.0, 0.0, 24.0), 55.0);
        assert!(ball_vis.in_fov, "ball ahead must be visible");
        assert!(!opp_vis.in_fov, "opponent behind must be out of 110 deg FOV");

        // Wall occlusion check: target placed behind the solid back-wall outside goal mouth
        let occluded_pt = Vec3::new(2600.0, 5600.0, 150.0);
        let occ = is_entity_visible(&vision.camera, &world.arena, occluded_pt, 20.0);
        assert!(!occ.in_fov, "point behind arena back-wall must be occluded");

        // Look-back reveals opponent behind car!
        let mut look_back_vis = VisionSystem::elite(42);
        look_back_vis.camera.snap_to_car(&world, Some(1));
        for _ in 0..25 {
            world.time += 1.0 / 60.0;
            let _ = look_back_vis.observe(
                &world,
                1,
                ActiveVisionInput {
                    look_back: true,
                    ..Default::default()
                },
                1.0 / 60.0,
            );
        }
        let opp_seen_back = look_back_vis.cache.car(2).expect("opp cached");
        assert!(opp_seen_back.in_fov, "look_back must bring opponent behind car into FOV");
        assert!(opp_seen_back.obs_age_secs < 1e-4);

        // Release look_back and let camera swing forward so opponent leaves 110 deg FOV
        for _ in 0..20 {
            world.time += 1.0 / 60.0;
            let _ = look_back_vis.observe(&world, 1, ActiveVisionInput::default(), 1.0 / 60.0);
        }
        let opp_just_occluded = look_back_vis.cache.car(2).expect("opp cached");
        assert!(!opp_just_occluded.in_fov, "opponent behind must leave FOV after releasing look_back");
        let last_seen_pos = opp_just_occluded.pos;

        // Now move opponent while strictly out of FOV: object permanence must mask live state!
        world.cars[1].pos = Vec3::new(900.0, -3900.0, 18.0);
        for _ in 0..25 {
            world.time += 1.0 / 60.0;
            let _ = look_back_vis.observe(&world, 1, ActiveVisionInput::default(), 1.0 / 60.0);
        }
        let opp_occluded = look_back_vis.cache.car(2).expect("opp cached");
        assert!(!opp_occluded.in_fov);
        assert!(opp_occluded.obs_age_secs > 0.35);
        assert_eq!(opp_occluded.pos, last_seen_pos, "occluded car live state must be strictly masked");

        // Machine profile bypasses FOV masking completely
        let mut machine_vis = VisionSystem::machine();
        let m_view = machine_vis.observe(&world, 1, ActiveVisionInput::default(), 1.0 / 60.0);
        let m_opp = m_view.cars.iter().find(|c| c.seen.id == 2).unwrap();
        assert!(m_opp.seen.in_fov);
        assert_eq!(m_opp.seen.obs_age_secs, 0.0);
        assert_eq!(m_opp.seen.pos, world.cars[1].pos);
        assert_eq!(m_view.visual_delay_secs, 0.0);
    }

    #[test]
    fn dual_channel_perception_ring_ou_delay_glide_and_steadiness() {
        let mut perc = DualChannelPerception::new(VisionProfile::elite(), 777);
        let mut min_d = f64::INFINITY;
        let mut max_d = 0.0_f64;

        // 1. OU delay stays strictly in [0.085, 0.240] and varies organically
        for _ in 0..500 {
            let d = perc.step_attention(0.01);
            assert!(
                (VISUAL_DELAY_MIN_SECS..=VISUAL_DELAY_MAX_SECS).contains(&d),
                "d_vis={d} out of [0.085, 0.240]"
            );
            min_d = min_d.min(d);
            max_d = max_d.max(d);
        }
        assert!(max_d - min_d > 0.02, "OU delay should wander: {min_d}..{max_d}");

        // 2. Channel A 30 ms Hermite smoothstep own-eye glide
        let mut glide = OwnEyeGlide::at(0.0, Vec3::ZERO);
        glide.update_own(0.030, Vec3::new(100.0, 0.0, 0.0), OWN_EYE_GLIDE_MAX_SECS);
        let mid = glide.drawn_own(0.045, OWN_EYE_GLIDE_MAX_SECS); // u = 0.5 -> s = 0.5
        assert!((mid.x - 50.0).abs() < 1e-3, "mid.x={}", mid.x);
        let qtr = glide.drawn_own(0.0375, OWN_EYE_GLIDE_MAX_SECS); // u = 0.25 -> s = 0.15625
        assert!((qtr.x - 15.625).abs() < 1e-3, "qtr.x={}", qtr.x);
        let end = glide.drawn_own(0.060, OWN_EYE_GLIDE_MAX_SECS);
        assert!((end.x - 100.0).abs() < 1e-3);

        // 3. Channel B reversal-aware steadiness ∈ [0.35, 1.0]
        let mut ring = PerceptionRing::new();
        assert_eq!(ring.capacity(), 64);
        // Steady linear travel for 0.40 s at +1200 uu/s
        for i in 0..40 {
            let t = i as f64 * 0.01;
            ring.push(t, Vec3::new(1200.0 * t as f32, 0.0, 18.0), Vec3::new(1200.0, 0.0, 0.0));
        }
        let steady_linear = ring.steadiness(0.39, 0.115);
        assert!(steady_linear > 0.95, "steady linear should be ~1.0, got {steady_linear}");

        // Sudden opponent juke/reversal to -1200 uu/s at t = 0.40 s
        let turn_x = 1200.0 * 0.39_f32;
        for i in 40..62 {
            let t = i as f64 * 0.01;
            let dt_after = (t - 0.39) as f32;
            ring.push(
                t,
                Vec3::new(turn_x - 1200.0 * dt_after, 0.0, 18.0),
                Vec3::new(-1200.0, 0.0, 0.0),
            );
        }
        // At t = 0.55 with d_vis = 0.115 -> t - d_vis = 0.435 (post-reversal) vs 0.375 (pre-reversal)
        let steady_rev = ring.steadiness(0.55, 0.115);
        assert!(
            (0.35..=0.55).contains(&steady_rev),
            "reversal steadiness should damp toward 0.35, got {steady_rev}"
        );

        // 4. Machine profile has strictly 0.0 delay and 1.0 steadiness
        let mut mach = DualChannelPerception::new(VisionProfile::machine(), 777);
        assert_eq!(mach.step_attention(0.01), 0.0);
        let p = mach.perceive_car(0.5, 9, Vec3::new(123.0, 456.0, 18.0), Vec3::new(500.0, 0.0, 0.0));
        assert_eq!(p.delay_secs, 0.0);
        assert_eq!(p.steadiness, 1.0);
        assert_eq!(p.pos, Vec3::new(123.0, 456.0, 18.0));
    }
}
