#![forbid(unsafe_code)]

//! `thrive-motor`: SCAN neuromuscular thumb-stick & pedal controller (`Spec 05 §3`),
//! Flash & Hogan (1985) minimum-jerk Fitts flicks, `17 ms` exponential muscle filter,
//! Harris & Wolpert signal-dependent OU noise, non-sinusoidal diffusing `8–12 Hz` tremor,
//! anticipated vs reactive button biomechanics, exact action masking (`boost` strictly LAST),
//! and automated Rocket League kinematic Turing verifier (`KS-9`).

pub mod action;
pub mod controller;
pub mod profile;
pub mod turing;

pub use action::{
    ActionMask, HybridActionIntent, apply_action_mask, apply_intent_mask, is_roof_stuck,
};
pub use controller::{
    AXIS_PITCH, AXIS_ROLL, AXIS_STEER, AXIS_THROTTLE, AXIS_YAW, BTN_BOOST, BTN_HANDBRAKE, BTN_JUMP,
    MotorController, TimingMode, TremorBank,
};
pub use profile::{
    ANTICIPATED_JITTER_STD_SECS, FLICK_DURATION_MAX_SECS, FLICK_DURATION_MIN_SECS,
    FLICK_NORM_THRESHOLD, HW_NOISE_SIGMA, HW_NOISE_TAU_SECS, LATE_TAP_PROB_ELITE,
    MUSCLE_TAU_DEFAULT_SECS, MUSCLE_TAU_MAX_SECS, MUSCLE_TAU_MIN_SECS, MotorProfile, Persona,
    REACTION_FLOOR_SECS, REACTIVE_BUTTON_FLOOR_SECS, STICK_DEADZONE, TREMOR_DEFAULT_AMPLITUDE,
    TREMOR_FLICK_SCALE, TREMOR_PHASE_DIFFUSION, TREMOR_SWELL_TAU_SECS, fitts_flick_duration,
    min_jerk, sample_reaction_time, warmup,
};
pub use turing::{MotorTuringMetrics, dft_power, evaluate_kinematic_turing};

#[cfg(test)]
mod tests {
    use super::*;
    use thrive_math::{Mat3, Vec3};
    use thrive_sim::{CarControls, CarState, HitboxPreset, Team};

    #[test]
    fn machine_profile_is_strictly_zero_and_warmup_matches_spec() {
        let m = MotorProfile::machine();
        assert!(m.is_machine());
        assert!(!m.fov_mask && !m.kinematic);
        assert_eq!(m.reaction_median, 0.0);
        assert_eq!(m.tau_muscle, 0.0);
        assert_eq!(m.tremor_amplitude, 0.0);
        assert_eq!(m.hw_noise_sigma, 0.0);
        assert_eq!(m.deadzone, 0.0);

        // warmup(m) = 1.0 + 0.09 * exp(-m / 1.2) + 0.05 * min(m / 30, 1)
        assert!((warmup(0.0) - 1.09).abs() < 1e-12);
        let w5 = warmup(5.0);
        let expected_w5 = 1.0 + 0.09 * (-5.0_f64 / 1.2).exp() + 0.05 * (5.0 / 30.0);
        assert!((w5 - expected_w5).abs() < 1e-12);
        assert!((warmup(60.0) - (1.0 + 0.09 * (-60.0_f64 / 1.2).exp() + 0.05)).abs() < 1e-12);

        // Same seed reproduces identical Persona; different seeds diverge
        let e = MotorProfile::elite();
        assert_eq!(Persona::draw(&e, 42), Persona::draw(&e, 42));
        assert_ne!(Persona::draw(&e, 42), Persona::draw(&e, 43));
        assert_eq!(Persona::draw(&m, 42), Persona::neutral());
    }

    #[test]
    fn action_masking_boost_strictly_last_and_jump_airborne_vs_turtled() {
        // 1. Empty boost (<= 0.05) must ALWAYS mask boost out
        let mut car = CarState::new(1, Team::Blue, HitboxPreset::Octane);
        car.boost = 0.05;
        let mut ctrl = CarControls {
            throttle: 1.0,
            boost: true,
            jump: true,
            ..Default::default()
        };
        apply_action_mask(&mut ctrl, &car);
        assert!(!ctrl.boost, "boost must be masked when car.boost <= 0.05");
        assert!(ctrl.jump, "grounded car may jump");

        // 2. Airborne without flip and NOT roof-stuck masks jump
        car.boost = 50.0;
        car.on_ground = false;
        car.can_flip = false;
        car.pos = Vec3::new(0.0, 0.0, 500.0);
        let mut air_ctrl = CarControls {
            boost: true,
            jump: true,
            ..Default::default()
        };
        apply_action_mask(&mut air_ctrl, &car);
        assert!(!air_ctrl.jump, "airborne without flip must mask jump");
        assert!(air_ctrl.boost, "boost > 0.05 must remain allowed");

        // 3. Turtled (upside-down on floor) with !can_flip MUST allow jump for auto-flip recovery!
        car.rot = Mat3::from_axis_angle(Vec3::X, std::f32::consts::PI);
        car.pos = Vec3::new(0.0, 0.0, 18.0);
        car.vel = Vec3::ZERO;
        assert!(is_roof_stuck(&car));
        let mut turtled_ctrl = CarControls {
            jump: true,
            boost: true,
            ..Default::default()
        };
        car.boost = 0.0;
        apply_action_mask(&mut turtled_ctrl, &car);
        assert!(turtled_ctrl.jump, "roof-stuck car must be allowed to auto-flip jump");
        assert!(!turtled_ctrl.boost, "boost must still be masked strictly LAST when empty");
    }

    #[test]
    fn button_timing_anticipated_vs_reactive_floor() {
        let mut ctrl = MotorController::elite(99);
        // Trigger a reactive press at t = 1.0
        let i1 = HybridActionIntent {
            jump: true,
            ..Default::default()
        };
        ctrl.set_intent(1.0, i1, TimingMode::Reactive);
        let mut c = ctrl.step_unmasked(1.010, 0.010);
        assert!(c.jump, "first press after idle should fire cleanly");

        // Immediately release at 1.015 (only 5 ms since last transition!) -> reactive 38 ms floor must hold
        let i2 = HybridActionIntent {
            jump: false,
            ..Default::default()
        };
        ctrl.set_intent(1.015, i2, TimingMode::Reactive);
        c = ctrl.step_unmasked(1.025, 0.010);
        assert!(c.jump, "reactive release within 38 ms floor must wait");
        c = ctrl.step_unmasked(1.065, 0.040);
        assert!(!c.jump, "reactive release must complete after 38 ms floor");
    }

    #[test]
    fn ks9_kinematic_turing_elite_passes_and_machine_fails_negative_control() {
        let elite = evaluate_kinematic_turing(MotorProfile::elite(), 2026);
        let machine = evaluate_kinematic_turing(MotorProfile::machine(), 2026);

        for m in [&elite, &machine] {
            println!(
                "[KS-9/Turing] {}: tick_lock={:.3} dead_centre={:.3}% flick_peak_at={:.3} (n={}) accel_p99.9={:.1} tremor_peak={:.2}Hz band_7.5_12.5={:.1}% max_bin={:.1}% total_pow={:.3e} rt_med={:.1}ms rt_floor={:.1}ms rt_skew={:.2} ks9_passed={}",
                m.profile_label,
                m.tick_lock,
                m.dead_centre_frac * 100.0,
                m.flick_peak_at,
                m.flick_count,
                m.accel_p99_9,
                m.tremor_peak_hz,
                m.tremor_band_power_7_5_to_12_5_hz * 100.0,
                m.tremor_max_bin_share * 100.0,
                m.tremor_total_power_4_to_20_hz,
                m.reaction_median_ms,
                m.reaction_floor_ms,
                m.reaction_skewness,
                m.ks9_passed
            );
        }

        // Elite MUST pass every KS-9 kinematic Turing requirement
        assert!(elite.tick_lock < 1.25, "elite tick_lock={}", elite.tick_lock);
        assert!(elite.dead_centre_frac < 0.01, "elite dead_centre={}", elite.dead_centre_frac);
        assert!(
            (0.30..=0.65).contains(&elite.flick_peak_at),
            "elite flick_peak_at={}",
            elite.flick_peak_at
        );
        assert!(
            elite.tremor_band_power_7_5_to_12_5_hz > 0.50,
            "elite tremor band share={}",
            elite.tremor_band_power_7_5_to_12_5_hz
        );
        assert!(
            elite.tremor_max_bin_share < 0.70,
            "elite tremor max bin={}",
            elite.tremor_max_bin_share
        );
        assert!(
            (105.0..=160.0).contains(&elite.reaction_median_ms),
            "elite rt_med={}",
            elite.reaction_median_ms
        );
        assert!(elite.reaction_floor_ms >= 100.0 - 1e-6);
        assert!(elite.reaction_skewness > 0.30);
        assert!(elite.ks9_passed, "elite must pass KS-9");

        // Machine negative control MUST fail every human signature cleanly
        assert!(machine.tick_lock >= 3.5, "machine tick_lock={}", machine.tick_lock);
        assert!(machine.dead_centre_frac > 0.05, "machine dead_centre={}", machine.dead_centre_frac);
        assert!(machine.flick_peak_at < 0.15, "machine flick_peak_at={}", machine.flick_peak_at);
        assert!(
            machine.tremor_band_power_7_5_to_12_5_hz < 1e-10
                && machine.tremor_total_power_4_to_20_hz < 1e-10,
            "machine tremor must be < 1e-10"
        );
        assert!(machine.reaction_median_ms < 30.0);
        assert!(!machine.ks9_passed, "machine must fail KS-9 negative control");
    }
}
