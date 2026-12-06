//! `thrive-sim`: Event-driven (*événement*) continuous-time Rocket League physics engine
//! (bit-exact serial CPU reference + 4,096-arena GPU-resident CUDA PDES engine + `FixedGridParityAdapter`).

pub mod arena;
pub mod ball;
pub mod car;
pub mod constants;
pub mod event;
pub mod gpu_arena;
pub mod gpu_pdes;
pub mod parity;
pub mod world;

pub use arena::{Arena, BIG_PAD_INDICES, BoostPad, SOCCAR_PAD_COORDS, SurfaceHit, Team};
pub use ball::{BallPreviewSlice, BallState};
pub use car::{CarControls, CarState, ContactMode};
pub use constants::*;
pub use event::{ACTOR_BALL, ACTOR_WORLD, EventKind, EventQueue, SimEvent};
pub use gpu_arena::{
    ArenaRunMode, CAR_EVENTS_STRIDE, CAR_SCALARS_STRIDE, CF_ACTIVE, CF_CAN_FLIP, CF_GOT_FLIP_RESET,
    CF_HAS_DOUBLE_JUMPED, CF_HAS_FLIPPED, CF_HAS_FLIP_RESET, CF_HAS_JUMPED, CF_IS_BOOSTING,
    CF_IS_DEMOLISHED, CF_IS_FLIPPING, CF_IS_HOLDING_JUMP, CF_IS_SUPERSONIC, CF_ON_GROUND,
    CF_PREV_JUMP_INPUT, GpuArenaBatch, MAX_CARS_PER_ARENA, NUM_BOOST_PADS,
};
pub use gpu_pdes::{CARS_PER_ARENA, DEFAULT_GPU_ARENAS, GpuSimBatch, GpuSimBenchStats};
pub use parity::{ParityReport, frozen_parity_suite_sha256, run_frozen_parity_suite};
pub use world::{EventSimWorld, MatchPhase, SimCounters, SimOutcomeEvent};

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;
    use thrive_cuda::CudaEnv;
    use thrive_math::Vec3;

    #[test]
    fn t1_cpu_frozen_parity_suite_and_step_reduction() {
        let rep = run_frozen_parity_suite();
        println!(
            "[R04/KS-3] FrozenParitySuite (100x10s, sha={}): ball_pos={:.4}uu ball_rot={:.4}deg car_pos={:.4}uu car_rot={:.4}deg ballistic_reduction={:.1}x zeno_ok={}",
            &rep.suite_sha256[..16],
            rep.max_ball_pos_err_uu,
            rep.max_ball_rot_err_deg,
            rep.max_car_pos_err_uu,
            rep.max_car_rot_err_deg,
            rep.mean_ballistic_step_reduction,
            rep.zeno_guard_verified
        );
        assert!(rep.max_ball_pos_err_uu < 1.0, "ball pos err {:.4} >= 1.0 uu", rep.max_ball_pos_err_uu);
        assert!(rep.max_ball_rot_err_deg < 0.5, "ball rot err {:.4} >= 0.5 deg", rep.max_ball_rot_err_deg);
        assert!(rep.mean_ballistic_step_reduction >= 3.5, "step reduction {:.2}x < 3.5x", rep.mean_ballistic_step_reduction);
        assert!(rep.zeno_guard_verified, "KS-10 Zeno guard failed");
        assert!(rep.ks3_passed);
    }

    #[test]
    fn wall_climb_at_2300_uu_has_zero_snag_and_flip_reset_works() {
        let mut world = EventSimWorld::new(300.0);
        let mut car = CarState::new(1, Team::Blue, HitboxPreset::Octane);
        car.spawn_at(Vec3::new(3000.0, 0.0, 17.01), 0.0, 100.0, 0.0);
        car.vel = Vec3::new(2250.0, 0.0, 0.0);
        world.cars.push(car);
        let ctrl = [CarControls { throttle: 1.0, boost: true, ..Default::default() }];
        for _ in 0..90 {
            world.step_fixed_parity_120hz(&ctrl);
        }
        // Car must smoothly climb the right wall (`z > 400`) while staying fast (`> 1800 uu/s`)
        assert!(world.cars[0].pos.z > 400.0, "z={}", world.cars[0].pos.z);
        assert!(world.cars[0].vel.length() > 1800.0, "speed={}", world.cars[0].vel.length());

        // Mid-air 4-wheel flip reset check
        let mut air_car = CarState::new(2, Team::Blue, HitboxPreset::Octane);
        air_car.on_ground = false;
        air_car.has_jumped = true;
        air_car.can_flip = false;
        air_car.flip_timer = 1.5;
        air_car.pos = Vec3::new(0.0, 0.0, 600.0);
        air_car.vel = Vec3::new(0.0, 0.0, -100.0);
        let mut ball = BallState::new();
        // Octane hitbox bottom is at z = 600 + 20.75 - 18.08 = 602.67; place ball contacting underside wheels
        ball.pos = Vec3::new(10.0, 0.0, 602.67 - BALL_RADIUS_SOCCAR + 2.0);
        let curves = PhysicsCurves::default();
        let res = ball.collide_with_car(&mut air_car, &curves, 1.0);
        assert!(res.is_some());
        assert!(res.unwrap().1, "4-wheel contact must grant flip reset");
        assert!(air_car.can_flip && air_car.flip_timer < 0.0);
    }

    #[test]
    fn t1_gpu_pdes_4096_arenas_throughput_and_vram_budget() {
        let env = Arc::new(CudaEnv::new_required(0).expect("CUDA init"));
        let mut batch = GpuSimBatch::new(env.clone(), DEFAULT_GPU_ARENAS, 0x2026_1202)
            .expect("4,096-arena GPU PDES init");
        assert!(
            batch.vram_mib() < 200.0,
            "4,096 arenas VRAM {:.2} MiB >= 200 MiB",
            batch.vram_mib()
        );
        let stats = batch.benchmark(200, 0.10).expect("GPU PDES benchmark");
        println!(
            "[R06/T1] GPU PDES {} arenas: vram={:.2} MiB | events={} | wall={:.4}s | throughput={:.2}M agent-ev/s | ball_step_reduction={:.1}x | zeno_trips={}",
            stats.n_arenas,
            stats.vram_allocated_mib,
            stats.total_events,
            stats.wall_s,
            stats.agent_events_per_sec / 1e6,
            stats.ballistic_step_reduction,
            stats.total_zeno_trips
        );
        assert!(
            stats.agent_events_per_sec >= 1_200_000.0,
            "throughput {:.2}M < 1.2M agent-events/s",
            stats.agent_events_per_sec / 1e6
        );
        assert!(
            stats.ballistic_step_reduction >= 3.5,
            "ballistic reduction {:.2}x < 3.5x",
            stats.ballistic_step_reduction
        );
    }

    #[test]
    fn gpu_arena_3d_matches_cpu_reference_and_runs_fast() {
        let env = Arc::new(CudaEnv::new_required(0).expect("CUDA init"));
        let mut gpu = GpuArenaBatch::new(
            env.clone(),
            &[2u32],
            &[ArenaRunMode::ParityFixed],
            300.0,
            0.0,
            42,
        )
        .expect("GpuArenaBatch init");
        gpu.symmetric_tiebreak = false; // exact CPU car order for bit-tight parity

        let mut cpu = EventSimWorld::new_standard_match(2);
        // Set dynamic non-trivial state (aerial ball + angled cars)
        cpu.ball.pos = Vec3::new(320.0, -400.0, 260.0);
        cpu.ball.vel = Vec3::new(650.0, 920.0, 420.0);
        gpu.upload_world_to_arena0(&cpu).expect("upload");

        let mut max_ball_err = 0.0_f32;
        let mut max_car_pos_err = 0.0_f32;
        let mut max_car_rot_err_deg = 0.0_f32;

        // 240 ticks (2.0 s) covering kickoff sprint, jump+hold, diagonal dodge+flip-cancel, aerial pitch/roll, wall/pad
        for tick in 0..240usize {
            let c0 = CarControls {
                throttle: 1.0,
                steer: if tick < 40 { 0.35 } else { -0.25 },
                pitch: if (60..120).contains(&tick) { -0.8 } else { 0.4 },
                yaw: if (70..130).contains(&tick) { 0.6 } else { -0.2 },
                roll: if (80..160).contains(&tick) { 0.7 } else { 0.0 },
                jump: (45..58).contains(&tick) || (64..68).contains(&tick),
                boost: tick < 180,
                handbrake: (20..35).contains(&tick),
            };
            let c1 = CarControls {
                throttle: 1.0,
                steer: -0.4,
                boost: true,
                ..Default::default()
            };
            let c2 = CarControls {
                throttle: 1.0,
                steer: 0.25,
                jump: (30..36).contains(&tick),
                boost: true,
                ..Default::default()
            };
            let c3 = CarControls {
                throttle: 0.8,
                steer: -0.15,
                handbrake: (50..70).contains(&tick),
                ..Default::default()
            };
            cpu.step_fixed_parity_120hz(&[c0, c1, c2, c3]);
            gpu.upload_controls_arena0(&[(0, c0), (1, c1), (3, c2), (4, c3)])
                .unwrap();
            gpu.step_ticks(1).unwrap();
            env.sync().unwrap();

            let bp = env.stream.clone_dtoh(&gpu.ball_pos).unwrap();
            let b_err = (Vec3::new(bp[0], bp[1], bp[2]) - cpu.ball.pos).length();
            max_ball_err = max_ball_err.max(b_err);

            let cp = env.stream.clone_dtoh(&gpu.car_pos).unwrap();
            let cr = env.stream.clone_dtoh(&gpu.car_rot).unwrap();
            for (ci, slot) in [(0usize, 0usize), (1, 1), (2, 3), (3, 4)] {
                let gpos = Vec3::new(cp[slot * 3], cp[slot * 3 + 1], cp[slot * 3 + 2]);
                let pe = (gpos - cpu.cars[ci].pos).length();
                max_car_pos_err = max_car_pos_err.max(pe);
                let grot = thrive_math::Mat3::from_cols(
                    Vec3::new(cr[slot * 9], cr[slot * 9 + 1], cr[slot * 9 + 2]),
                    Vec3::new(cr[slot * 9 + 3], cr[slot * 9 + 4], cr[slot * 9 + 5]),
                    Vec3::new(cr[slot * 9 + 6], cr[slot * 9 + 7], cr[slot * 9 + 8]),
                );
                let deg = grot.angular_distance_rad(&cpu.cars[ci].rot).to_degrees();
                max_car_rot_err_deg = max_car_rot_err_deg.max(deg);
            }
        }
        println!(
            "[GpuArenaBatch Parity 240t] ball_err={max_ball_err:.4}uu car_pos_err={max_car_pos_err:.4}uu car_rot_err={max_car_rot_err_deg:.4}deg"
        );
        assert!(max_ball_err < 0.5, "GPU ball pos parity err {max_ball_err} >= 0.5 uu");
        assert!(max_car_pos_err < 1.0, "GPU car pos parity err {max_car_pos_err} >= 1.0 uu");
        assert!(max_car_rot_err_deg < 0.5, "GPU car rot parity err {max_car_rot_err_deg} >= 0.5 deg");

        // Throughput check on 1,024 parallel 2v2/1v1/3v3 curriculum arenas
        let mut big = GpuArenaBatch::new_curriculum_mix(env.clone(), 1024, 30.0, 0xCAFE).unwrap();
        big.step_ticks(8).unwrap();
        env.sync().unwrap();
        let t0 = std::time::Instant::now();
        big.step_ticks(240).unwrap();
        env.sync().unwrap();
        let dt = t0.elapsed().as_secs_f64();
        let car_ticks_per_s = (1024.0 * 4.0 * 240.0) / dt;
        println!(
            "[GpuArenaBatch 1024 arenas] vram={:.2} MiB | 240 ticks in {:.4}s ({:.2}M car-ticks/s)",
            big.vram_mib(),
            dt,
            car_ticks_per_s / 1e6
        );
        assert!(big.vram_mib() < 16.0);
        assert!(car_ticks_per_s > 2_000_000.0);
    }

    #[test]
    fn jump_flip_landing_and_autoflip_recovery_parity() {
        let arena = Arena::soccar();
        let curves = PhysicsCurves::default();

        // 1. Post-flip AutoFlip MUST NOT re-trigger a phantom second flip when auto_flip_timer ends!
        let mut af_car = CarState::new(1, Team::Blue, HitboxPreset::Octane);
        af_car.rot = thrive_math::Mat3::from_axis_angle(Vec3::X, 3.05); // ~175 deg upside down
        let eff_z = af_car.rot.col(0).z.abs() * af_car.hitbox.half_extents().x
            + af_car.rot.col(1).z.abs() * af_car.hitbox.half_extents().y
            + af_car.rot.col(2).z.abs() * af_car.hitbox.half_extents().z;
        let off_z = af_car.rot.mul_vec3(af_car.hitbox.hitbox_offset()).z;
        af_car.pos = Vec3::new(0.0, 0.0, eff_z - off_z);
        af_car.vel = Vec3::ZERO;
        af_car.on_ground = false;
        af_car.has_jumped = true;
        af_car.has_flipped = true;
        af_car.can_flip = false;
        af_car.flip_time = CAR_DODGE_TORQUE_TIME + CAR_FLIP_PITCHLOCK_EXTRA_TIME + 0.2;
        af_car.flip_torque_local = Vec3::new(0.0, 1.0, 0.0); // prior front flip!

        let mut phantom_flip = false;
        let mut af_landed = false;
        for k in 0..240usize {
            let ctrl = CarControls { jump: k == 1, ..Default::default() };
            af_car.step_continuous(ctrl, &arena, &curves, GRAVITY_Z, false, false, PARITY_DT);
            if af_car.is_flipping {
                phantom_flip = true;
            }
            if k > 20 && af_car.on_ground && af_car.up().z > 0.95 {
                af_landed = true;
                break;
            }
        }
        assert!(!phantom_flip, "AutoFlip re-triggered phantom dodge torque from stale has_flipped!");
        assert!(af_landed, "AutoFlip failed to recover upright: up.z={:.3}", af_car.up().z);
        assert_eq!(af_car.flip_torque_local, Vec3::ZERO, "stale flip_torque_local not cleared on landing");

        // 2. Vertical 95 deg nose-stand MUST NOT trigger horizontal AutoFlip misfire.
        let mut nose_car = CarState::new(2, Team::Blue, HitboxPreset::Octane);
        nose_car.rot = thrive_math::Mat3::from_axis_angle(Vec3::Y, 95.0_f32.to_radians());
        let neff = nose_car.rot.col(0).z.abs() * nose_car.hitbox.half_extents().x
            + nose_car.rot.col(1).z.abs() * nose_car.hitbox.half_extents().y
            + nose_car.rot.col(2).z.abs() * nose_car.hitbox.half_extents().z;
        let noff = nose_car.rot.mul_vec3(nose_car.hitbox.hitbox_offset()).z;
        nose_car.pos = Vec3::new(0.0, 0.0, neff - noff);
        nose_car.on_ground = false;
        nose_car.has_jumped = true;
        nose_car.can_flip = false;
        nose_car.step_continuous(
            CarControls { jump: true, ..Default::default() },
            &arena,
            &curves,
            GRAVITY_Z,
            false,
            false,
            PARITY_DT,
        );
        assert_eq!(nose_car.auto_flip_timer, 0.0, "95-deg nose-stand falsely triggered AutoFlip!");

        // 3. Side-flip lands cleanly without pogo-bouncing back up into the air.
        let mut sf_car = CarState::new(3, Team::Blue, HitboxPreset::Octane);
        sf_car.spawn_at(Vec3::new(0.0, -500.0, 17.01), 0.0, 50.0, 0.0);
        let mut sf_landed_tick = None;
        let mut max_rebound_vz = 0.0_f32;
        for k in 0..300usize {
            let ctrl = CarControls {
                throttle: 1.0,
                jump: (1..=12).contains(&k) || k == 20,
                roll: if k == 20 { 1.0 } else { 0.0 },
                ..Default::default()
            };
            sf_car.step_continuous(ctrl, &arena, &curves, GRAVITY_Z, false, false, PARITY_DT);
            if k > 80 && sf_car.pos.z < 50.0 && sf_car.vel.z > max_rebound_vz {
                max_rebound_vz = sf_car.vel.z;
            }
            if k > 40 && sf_car.on_ground && sf_landed_tick.is_none() {
                sf_landed_tick = Some(k);
            }
        }
        assert!(sf_landed_tick.is_some_and(|t| t <= 195), "side-flip slow landing: {sf_landed_tick:?}");
        assert!(max_rebound_vz < 40.0, "side-flip pogo-bounced: max_rebound_vz={max_rebound_vz:.1}");

        // 4. Roof-edge 130 deg drop settles onto roof under gravity and recovers via AutoFlip.
        let mut edge_car = CarState::new(4, Team::Blue, HitboxPreset::Octane);
        edge_car.rot = thrive_math::Mat3::from_axis_angle(Vec3::X, 130.0_f32.to_radians());
        edge_car.pos = Vec3::new(0.0, 0.0, 140.0);
        edge_car.on_ground = false;
        edge_car.has_jumped = true;
        edge_car.can_flip = false;
        let mut edge_landed = false;
        for k in 0..420usize {
            let roll_now = edge_car.left().z.atan2(edge_car.up().z);
            let want_j = edge_car.up().z < -0.5 && roll_now.abs() > CAR_AUTOFLIP_ROLL_THRESH && k % 16 == 0;
            edge_car.step_continuous(
                CarControls { jump: want_j, ..Default::default() },
                &arena,
                &curves,
                GRAVITY_Z,
                false,
                false,
                PARITY_DT,
            );
            if k > 30 && edge_car.on_ground && edge_car.up().z > 0.95 {
                edge_landed = true;
                break;
            }
        }
        assert!(edge_landed, "130-deg roof-edge car got stuck: up.z={:.3}", edge_car.up().z);

        // 5. Instant jump on a tilted first-landing tick must NOT inherit fake 5.5 rad/s snap spin.
        let mut hop_car = CarState::new(5, Team::Blue, HitboxPreset::Octane);
        hop_car.rot = thrive_math::Mat3::from_axis_angle(Vec3::Y, 8.0_f32.to_radians());
        hop_car.pos = Vec3::new(0.0, 0.0, 15.0);
        hop_car.vel = Vec3::new(0.0, 0.0, -120.0);
        hop_car.on_ground = false;
        hop_car.has_jumped = true;
        hop_car.step_continuous(
            CarControls { jump: true, ..Default::default() },
            &arena,
            &curves,
            GRAVITY_Z,
            false,
            false,
            PARITY_DT,
        );
        assert!(
            hop_car.ang_vel.length() < 1.0,
            "instant jump on landing inherited bogus snap spin: {:.2} rad/s",
            hop_car.ang_vel.length()
        );

        // 6. Exact CPU<->GPU parity across side-flip, angled drop, roof-edge settle, and post-flip AutoFlip.
        let env = Arc::new(CudaEnv::new_required(0).expect("CUDA init"));
        let mut gpu = GpuArenaBatch::new(
            env.clone(),
            &[2u32],
            &[ArenaRunMode::ParityFixed],
            300.0,
            0.0,
            77,
        )
        .expect("GpuArenaBatch init");
        gpu.symmetric_tiebreak = false;
        let mut cpu = EventSimWorld::new_standard_match(2);
        cpu.cars[0].spawn_at(Vec3::new(-900.0, -1200.0, 17.01), 0.2, 100.0, 0.0);
        // Car 1: 25 deg angled pitch drop
        cpu.cars[1].pos = Vec3::new(900.0, -1200.0, 160.0);
        cpu.cars[1].rot = thrive_math::Mat3::from_axis_angle(Vec3::Y, 25.0_f32.to_radians());
        cpu.cars[1].on_ground = false;
        cpu.cars[1].has_jumped = true;
        cpu.cars[1].can_flip = false;
        // Car 2: 130 deg roof-edge drop + AutoFlip
        cpu.cars[2].pos = Vec3::new(-900.0, 1200.0, 120.0);
        cpu.cars[2].rot = thrive_math::Mat3::from_axis_angle(Vec3::X, 130.0_f32.to_radians());
        cpu.cars[2].on_ground = false;
        cpu.cars[2].has_jumped = true;
        cpu.cars[2].can_flip = false;
        // Car 3: post-flip upside-down AutoFlip
        cpu.cars[3].rot = thrive_math::Mat3::from_axis_angle(Vec3::X, 3.05);
        cpu.cars[3].pos = Vec3::new(900.0, 1200.0, eff_z - off_z);
        cpu.cars[3].on_ground = false;
        cpu.cars[3].has_jumped = true;
        cpu.cars[3].has_flipped = true;
        cpu.cars[3].can_flip = false;
        cpu.cars[3].flip_time = 1.1;
        cpu.cars[3].flip_torque_local = Vec3::new(0.0, 1.0, 0.0);
        gpu.upload_world_to_arena0(&cpu).expect("upload");

        let mut max_pe = 0.0_f32;
        let mut max_re = 0.0_f32;
        for k in 0..260usize {
            let c0 = CarControls {
                throttle: 1.0,
                jump: (2..=12).contains(&k) || k == 20,
                roll: if k == 20 { 1.0 } else { 0.0 },
                ..Default::default()
            };
            let c1 = CarControls::default();
            let c2 = CarControls { jump: k % 16 == 8, ..Default::default() };
            let c3 = CarControls { jump: k == 2, ..Default::default() };
            cpu.step_fixed_parity_120hz(&[c0, c1, c2, c3]);
            gpu.upload_controls_arena0(&[(0, c0), (1, c1), (3, c2), (4, c3)]).unwrap();
            gpu.step_ticks(1).unwrap();
            env.sync().unwrap();

            let cp = env.stream.clone_dtoh(&gpu.car_pos).unwrap();
            let cr = env.stream.clone_dtoh(&gpu.car_rot).unwrap();
            for (ci, slot) in [(0usize, 0usize), (1, 1), (2, 3), (3, 4)] {
                let gp = Vec3::new(cp[slot * 3], cp[slot * 3 + 1], cp[slot * 3 + 2]);
                max_pe = max_pe.max((gp - cpu.cars[ci].pos).length());
                let gr = thrive_math::Mat3::from_cols(
                    Vec3::new(cr[slot * 9], cr[slot * 9 + 1], cr[slot * 9 + 2]),
                    Vec3::new(cr[slot * 9 + 3], cr[slot * 9 + 4], cr[slot * 9 + 5]),
                    Vec3::new(cr[slot * 9 + 6], cr[slot * 9 + 7], cr[slot * 9 + 8]),
                );
                max_re = max_re.max(gr.angular_distance_rad(&cpu.cars[ci].rot).to_degrees());
            }
        }
        println!("[Jump/Landing/AutoFlip CPU<->GPU 260t] max_pos_err={max_pe:.4}uu max_rot_err={max_re:.4}deg");
        assert!(max_pe < 0.5, "CPU<->GPU jump recovery pos err {max_pe:.4} >= 0.5 uu");
        assert!(max_re < 0.5, "CPU<->GPU jump recovery rot err {max_re:.4} >= 0.5 deg");
    }
}
