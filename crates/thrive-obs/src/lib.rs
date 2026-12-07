#![forbid(unsafe_code)]

//! `thrive-obs`: Post-inversion X-mirror canonical 28-entity (32-padded, 60-dim) observation tokenizer
//! with Fourier staleness encoding `phi(obs_age_secs)` and exact `KS-5` dual-symmetry equivariance.

pub mod symmetry;
pub mod tokenizer;

pub use symmetry::{
    SymmetryTransform, canonical_zero, invert_team_ang_vel, invert_team_rot, invert_team_vec,
    mirror_x_ang_vel, mirror_x_rot, mirror_x_vec, should_mirror_x, unmirror_action,
    unmirror_controls,
};
pub use tokenizer::{
    CanonicalObservation, ENTITY_COUNT, ENTITY_TYPE_COUNT, EntityType, FOURIER_AGE_DIM,
    IDX_BALL_START, IDX_BIG_PAD_START, IDX_EGO, IDX_GLOBAL, IDX_OPPONENT_START,
    IDX_SMALL_ZONE_START, IDX_TEAMMATE_START, IDX_WM_START, ObsContext, PADDED_ENTITY_COUNT,
    RAW_ENTITY_FEAT_DIM, WorkingMemorySlot, build_canonical_observation, fourier_staleness_encode,
    invert_world_teams, max_observation_diff, mirror_world_x, norm_obs_age,
    perceived_homeostatic_drives,
};

#[cfg(test)]
mod tests {
    use super::*;
    use thrive_math::{Mat3, Vec3};
    use thrive_motor::HybridActionIntent;
    use thrive_sim::{EventSimWorld, Team};
    use thrive_vision::{ActiveVisionInput, VisionSystem};

    fn make_asymmetric_2v2_world() -> EventSimWorld {
        let mut w = EventSimWorld::new(300.0);
        w.time = 42.5;
        w.blue_score = 3;
        w.orange_score = 1;
        w.time_remaining = 185.0;

        // Asymmetric ball with 3D spin and velocity (positive X so Blue does not mirror)
        w.ball.pos = Vec3::new(1140.0, 820.0, 540.0);
        w.ball.vel = Vec3::new(-930.0, 1280.0, 410.0);
        w.ball.ang_vel = Vec3::new(1.8, -2.4, 3.1);
        w.ball.last_touch_car = Some(1);
        w.ball.last_touch_team = Some(Team::Blue);

        // Non-trivial 3D car orientations
        let r1 = (Mat3::from_yaw(0.62)
            * Mat3::from_axis_angle(Vec3::Y, -0.35)
            * Mat3::from_axis_angle(Vec3::X, 0.48))
        .orthonormalize();
        let r2 = Mat3::from_yaw(1.95);
        let r3 = (Mat3::from_yaw(-1.12) * Mat3::from_axis_angle(Vec3::X, -0.22)).orthonormalize();
        let r4 = Mat3::from_yaw(-2.40);

        let mut c1 = tokenizer::sample_test_car(
            1,
            Team::Blue,
            Vec3::new(-780.0, -1450.0, 320.0),
            Vec3::new(820.0, 1140.0, 210.0),
            r1,
            Vec3::new(1.2, -1.7, 2.3),
            64.0,
        );
        c1.has_jumped = true;
        c1.flip_timer = 0.42;
        c1.flip_torque_local = Vec3::new(0.6, -0.8, 0.0);
        c1.surface_normal = Vec3::new(-0.3, 0.2, 0.9327).normalized_or(Vec3::Z);

        let c2 = tokenizer::sample_test_car(
            2,
            Team::Blue,
            Vec3::new(1520.0, -2900.0, 17.01),
            Vec3::new(-450.0, 980.0, 0.0),
            r2,
            Vec3::new(0.0, 0.0, 1.4),
            28.0,
        );
        let c3 = tokenizer::sample_test_car(
            3,
            Team::Orange,
            Vec3::new(640.0, 1920.0, 410.0),
            Vec3::new(-610.0, -1320.0, -120.0),
            r3,
            Vec3::new(-0.9, 1.5, -1.8),
            88.0,
        );
        let c4 = tokenizer::sample_test_car(
            4,
            Team::Orange,
            Vec3::new(-2100.0, 3400.0, 17.01),
            Vec3::new(720.0, -640.0, 0.0),
            r4,
            Vec3::new(0.0, 0.0, -0.8),
            12.0,
        );
        w.cars = vec![c1, c2, c3, c4];

        // Asymmetric boost pad cooldowns (big & small pads)
        w.arena.boost_pads[3].is_active = false;
        w.arena.boost_pads[3].respawn_at = w.time + 7.2;
        w.arena.boost_pads[15].is_active = false;
        w.arena.boost_pads[15].respawn_at = w.time + 3.4;
        w.arena.boost_pads[6].is_active = false;
        w.arena.boost_pads[6].respawn_at = w.time + 2.1;
        w.arena.boost_pads[23].is_active = false;
        w.arena.boost_pads[23].respawn_at = w.time + 1.5;
        w
    }

    #[test]
    fn ks5_exact_blue_vs_orange_and_post_inversion_x_mirror_equivariance() {
        let world_blue = make_asymmetric_2v2_world();
        let world_orange = invert_world_teams(&world_blue);
        let world_blue_mir = mirror_world_x(&world_blue);
        let world_orange_mir = mirror_world_x(&world_orange);

        let mut ctx_orig = ObsContext::default();
        ctx_orig.prev_motor_spline = [0.9, 0.45, -0.3, 0.65, -0.5, 1.0, 1.0, 0.0, 0.4, 0.2, 1.0];
        ctx_orig.camera_triplet = [0.85, 0.72, 0.0];
        ctx_orig.homeostatic_drives = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6];
        ctx_orig.working_memory[0] = WorkingMemorySlot {
            valid: true,
            is_intention_cue: true,
            age_secs: 0.25,
            confidence: 0.92,
            features: [0.33; 48],
        };

        let mut ctx_mir = ctx_orig.clone();
        ctx_mir.prev_motor_spline[1] = -ctx_orig.prev_motor_spline[1];
        ctx_mir.prev_motor_spline[3] = -ctx_orig.prev_motor_spline[3];
        ctx_mir.prev_motor_spline[4] = -ctx_orig.prev_motor_spline[4];
        ctx_mir.camera_triplet[1] = -ctx_orig.camera_triplet[1];

        let obs_b = build_canonical_observation(&world_blue, 1, None, &ctx_orig);
        let obs_o = build_canonical_observation(&world_orange, 1, None, &ctx_orig);
        let obs_bm = build_canonical_observation(&world_blue_mir, 1, None, &ctx_mir);
        let obs_om = build_canonical_observation(&world_orange_mir, 1, None, &ctx_mir);

        // Verify post-inversion X-mirror flags (explicitly catching obstnt.cpp L139!)
        assert!(!obs_b.inverted_team && !obs_b.mirror_x);
        assert!(obs_o.inverted_team && !obs_o.mirror_x);
        assert!(!obs_bm.inverted_team && obs_bm.mirror_x);
        assert!(obs_om.inverted_team && obs_om.mirror_x);

        let diff_bo = max_observation_diff(&obs_b, &obs_o);
        let diff_bm = max_observation_diff(&obs_b, &obs_bm);
        let diff_om = max_observation_diff(&obs_b, &obs_om);

        println!(
            "[KS-5] Blue-vs-Orange max_diff={:.3e} | Blue-X-Mirror max_diff={:.3e} | Orange-PostInv-X-Mirror max_diff={:.3e} | valid_tokens={}/{}",
            diff_bo,
            diff_bm,
            diff_om,
            obs_b.valid_token_count(),
            ENTITY_COUNT
        );

        // Bit-exact tensor equality!
        assert_eq!(obs_b.tokens, obs_o.tokens, "Blue vs Orange must be bit-exact (diff={diff_bo})");
        assert_eq!(obs_b.tokens, obs_bm.tokens, "Blue vs X-mirrored Blue must be bit-exact (diff={diff_bm})");
        assert_eq!(obs_b.tokens, obs_om.tokens, "Blue vs X-mirrored Orange must be bit-exact (diff={diff_om})");
        assert_eq!(obs_b.valid_mask, obs_o.valid_mask);
        assert_eq!(obs_b.valid_mask, obs_bm.valid_mask);
        assert_eq!(obs_b.valid_mask, obs_om.valid_mask);

        // Verify padding slots 28..32 are strictly masked out
        for i in ENTITY_COUNT..PADDED_ENTITY_COUNT {
            assert_eq!(obs_b.valid_mask[i], 0.0);
        }

        // Verify equivariant action unmirroring negates [steer, yaw, roll, swivel_x] only
        let mut act = HybridActionIntent {
            throttle: 0.9,
            steer: 0.6,
            pitch: -0.4,
            yaw: 0.7,
            roll: -0.8,
            jump: true,
            boost: true,
            handbrake: false,
            ball_cam_toggle: true,
            swivel_x: 0.55,
            look_back: false,
            veto: false,
        };
        let orig = act;
        unmirror_action(&mut act, true);
        assert_eq!(act.throttle, orig.throttle);
        assert_eq!(act.pitch, orig.pitch);
        assert_eq!(act.steer, -orig.steer);
        assert_eq!(act.yaw, -orig.yaw);
        assert_eq!(act.roll, -orig.roll);
        assert_eq!(act.swivel_x, -orig.swivel_x);
        unmirror_action(&mut act, true);
        assert_eq!(act, orig);
    }

    #[test]
    fn observation_integrates_vision_occlusion_and_fourier_staleness() {
        let mut world = make_asymmetric_2v2_world();
        let mut vision = VisionSystem::elite(7);
        vision.camera.snap_to_car(&world, Some(1));
        world.time += 0.5;
        let pv = vision.observe(&world, 1, ActiveVisionInput::default(), 0.5);
        let obs = build_canonical_observation(&world, 1, Some(&pv), &ObsContext::default());
        assert_eq!(obs.tokens.len(), PADDED_ENTITY_COUNT);
        assert_eq!(obs.tokens[0].len(), RAW_ENTITY_FEAT_DIM);
        // Fourier staleness encoding must be unit-bounded and distinct for age 0 vs 1.5 s
        let f0 = fourier_staleness_encode(0.0);
        let f1 = fourier_staleness_encode(1.5);
        assert_ne!(f0, f1);
        for &v in f0.iter().chain(f1.iter()) {
            assert!((-1.0..=1.0).contains(&v));
        }
    }
}
