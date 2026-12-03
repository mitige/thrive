use serde::{Deserialize, Serialize};
use thrive_math::{PiecewiseCurve, Vec3};

/// Reference fixed parity frequency (`FixedGridParityAdapter`, 120 Hz).
pub const PARITY_HZ: f64 = 120.0;
pub const PARITY_DT: f64 = 1.0 / PARITY_HZ;

/// Standard Rocket League physics constants (Unreal Units: `uu`, `uu/s`, `uu/s^2`).
pub const GRAVITY_Z: f32 = -650.0;

// Standard Soccar arena geometry
pub const FIELD_HALF_WIDTH: f32 = 4096.0;
pub const FIELD_HALF_LENGTH: f32 = 5120.0;
pub const FIELD_CEILING_Z: f32 = 2044.0;
pub const CORNER_BEVEL_SIZE: f32 = 1152.0;
pub const FLOOR_WALL_CURVE_R: f32 = 256.0;
pub const WALL_CEILING_CURVE_R: f32 = 256.0;
pub const GOAL_HALF_WIDTH: f32 = 893.0;
pub const GOAL_HEIGHT: f32 = 642.775;
pub const GOAL_DEPTH: f32 = 880.0;
pub const GOAL_POST_RADIUS: f32 = 22.0;

// Ball constants
pub const BALL_RADIUS_SOCCAR: f32 = 91.25;
pub const BALL_MAX_SPEED: f32 = 6000.0;
pub const BALL_MAX_ANG_VEL: f32 = 6.0;
pub const BALL_DRAG: f32 = 0.0305;
pub const BALL_RESTITUTION: f32 = 0.60;
pub const BALL_FRICTION: f32 = 0.35;
pub const BALL_COULOMB_MU: f32 = BALL_FRICTION * 0.60; // 0.21
pub const BALL_MASS: f32 = 30.0;

// Car constants
pub const CAR_MASS: f32 = 180.0;
pub const CAR_MAX_SPEED: f32 = 2300.0;
pub const CAR_MAX_THROTTLE_SPEED: f32 = 1410.0;
pub const CAR_MAX_ANG_VEL: f32 = 5.5;
pub const CAR_SUPERSONIC_ENTER: f32 = 2200.0;
pub const CAR_SUPERSONIC_EXIT: f32 = 2100.0;
pub const CAR_SUPERSONIC_GRACE_TIME: f64 = 1.0;

pub const CAR_BRAKE_ACCEL: f32 = 3500.0;
pub const CAR_COAST_DECEL: f32 = 525.0;
pub const CAR_BOOST_ACCEL_GROUND: f32 = 991.666;
pub const CAR_BOOST_ACCEL_AIR: f32 = 1058.333;
pub const CAR_BOOST_CONSUMPTION: f32 = 33.333;
pub const CAR_BOOST_MAX: f32 = 100.0;
pub const CAR_BOOST_START: f32 = 33.333;
pub const CAR_BOOST_MIN_TIME: f64 = 0.1;
pub const CAR_THROTTLE_AIR_ACCEL: f32 = 200.0 / 3.0;

pub const CAR_JUMP_IMMEDIATE_VEL: f32 = 875.0 / 3.0;
pub const CAR_JUMP_ACCEL: f32 = 4375.0 / 3.0;
pub const CAR_JUMP_MIN_TIME: f64 = 0.025;
pub const CAR_JUMP_PRE_MIN_ACCEL_SCALE: f32 = 0.62;
pub const CAR_JUMP_HOLD_MAX_TIME: f64 = 0.2;
pub const CAR_DOUBLE_JUMP_VEL: f32 = 875.0 / 3.0;
pub const CAR_DODGE_DEADZONE: f32 = 0.5;
pub const CAR_DODGE_IMPULSE: f32 = 500.0;
pub const CAR_DODGE_TORQUE_TIME: f64 = 0.65;
pub const CAR_FLIP_PITCHLOCK_EXTRA_TIME: f64 = 0.30;
pub const CAR_DODGE_Z_DAMP_START: f64 = 0.15;
pub const CAR_DODGE_Z_DAMP_END: f64 = 0.21;
/// Exact continuous-time rate matching `RocketSim`'s 0.65x per 120Hz tick: `-120 * ln(0.65) = 51.693954 s^-1`.
pub const CAR_DODGE_Z_DAMP_RATE: f64 = 51.693_954_193_762_99;
pub const CAR_FLIP_TIMER_MAX: f64 = 1.25;

pub const FLIP_FORWARD_IMPULSE_MAX_SPEED_SCALE: f32 = 1.0;
pub const FLIP_SIDE_IMPULSE_MAX_SPEED_SCALE: f32 = 1.9;
pub const FLIP_BACKWARD_IMPULSE_MAX_SPEED_SCALE: f32 = 2.5;
pub const FLIP_BACKWARD_IMPULSE_SCALE_X: f32 = 16.0 / 15.0;

pub const CAR_AUTOFLIP_TIME: f64 = 0.48;
pub const EXTRA_FORCE_COOLDOWN_SECS: f64 = 0.025;
pub const BALL_EXTRA_IMPULSE_Z_SCALE: f32 = 0.35;
pub const BALL_EXTRA_IMPULSE_FORWARD_SCALE: f32 = 0.65;
pub const BALL_EXTRA_IMPULSE_MAX_DELTA_VEL: f32 = 4600.0;

// Air control angular accelerations (rad/s^2) and continuous damping rates (s^-1)
pub const AIR_ACCEL_PITCH: f32 = 12.46;
pub const AIR_ACCEL_YAW: f32 = 9.11;
pub const AIR_ACCEL_ROLL: f32 = 38.34;
pub const AIR_DAMP_PITCH: f32 = 2.796;
pub const AIR_DAMP_YAW: f32 = 1.886;
pub const AIR_DAMP_ROLL: f32 = 4.47;

// Suspension ray headroom preventing rear-wheel cove snagging
pub const RAY_HEADROOM: f32 = 24.0;
pub const STICKY_FORCE_FLOOR: f32 = 487.5;
pub const STICKY_FORCE_WALL: f32 = 325.0;

pub const DEMO_RESPAWN_TIME: f64 = 3.0;
pub const BOOST_PAD_BIG_AMOUNT: f32 = 100.0;
pub const BOOST_PAD_SMALL_AMOUNT: f32 = 12.0;
pub const BOOST_PAD_BIG_RESPAWN: f64 = 10.0;
pub const BOOST_PAD_SMALL_RESPAWN: f64 = 4.0;
pub const BOOST_PAD_BIG_RADIUS: f32 = 208.0;
pub const BOOST_PAD_SMALL_RADIUS: f32 = 144.0;

/// Zeno livelock guard constants (`KS-10`).
pub const ZENO_CONSECUTIVE_LIMIT: u32 = 16;
pub const ZENO_DT_EPSILON: f64 = 1e-5;
pub const ZENO_FALLBACK_ISLAND_DT: f64 = 0.001;
pub const ZENO_MAX_EVENTS_PER_SEC: u32 = 2_000;

/// Official Rocket League car hitbox families.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[repr(u8)]
pub enum HitboxPreset {
    #[default]
    Octane = 0,
    Dominus = 1,
    Plank = 2,
    Breakout = 3,
    Hybrid = 4,
    Merc = 5,
}

impl HitboxPreset {
    pub const ALL: [HitboxPreset; 6] = [
        HitboxPreset::Octane,
        HitboxPreset::Dominus,
        HitboxPreset::Plank,
        HitboxPreset::Breakout,
        HitboxPreset::Hybrid,
        HitboxPreset::Merc,
    ];

    pub const fn dimensions(&self) -> Vec3 {
        match self {
            HitboxPreset::Octane => Vec3::new(118.01, 84.20, 36.16),
            HitboxPreset::Dominus => Vec3::new(127.93, 83.28, 31.30),
            HitboxPreset::Plank => Vec3::new(128.82, 84.67, 29.39),
            HitboxPreset::Breakout => Vec3::new(131.49, 80.52, 30.30),
            HitboxPreset::Hybrid => Vec3::new(127.02, 82.19, 34.16),
            HitboxPreset::Merc => Vec3::new(120.72, 76.71, 41.66),
        }
    }

    pub fn half_extents(&self) -> Vec3 {
        self.dimensions() * 0.5
    }

    pub const fn hitbox_offset(&self) -> Vec3 {
        match self {
            HitboxPreset::Octane => Vec3::new(13.88, 0.0, 20.75),
            HitboxPreset::Dominus => Vec3::new(9.00, 0.0, 15.75),
            HitboxPreset::Plank => Vec3::new(9.01, 0.0, 12.09),
            HitboxPreset::Breakout => Vec3::new(12.50, 0.0, 11.75),
            HitboxPreset::Hybrid => Vec3::new(13.88, 0.0, 20.75),
            HitboxPreset::Merc => Vec3::new(11.38, 0.0, 21.50),
        }
    }

    pub const fn resting_height(&self) -> f32 {
        match self {
            HitboxPreset::Octane => 17.01,
            HitboxPreset::Dominus => 17.00,
            HitboxPreset::Plank => 16.50,
            HitboxPreset::Breakout => 16.80,
            HitboxPreset::Hybrid => 17.00,
            HitboxPreset::Merc => 18.20,
        }
    }

    pub const fn front_wheel_radius(&self) -> f32 {
        match self {
            HitboxPreset::Merc => 15.0,
            _ => 12.5,
        }
    }

    pub const fn rear_wheel_radius(&self) -> f32 {
        match self {
            HitboxPreset::Dominus => 13.5,
            _ => 15.0,
        }
    }

    pub fn wheel_anchors(&self) -> [Vec3; 4] {
        let h = self.half_extents();
        let fx = h.x * 0.72;
        let rx = -h.x * 0.68;
        let wy = h.y * 0.78;
        let wz = -2.0;
        [
            Vec3::new(fx, wy, wz),
            Vec3::new(fx, -wy, wz),
            Vec3::new(rx, wy, wz),
            Vec3::new(rx, -wy, wz),
        ]
    }
}

#[derive(Debug, Clone)]
pub struct PhysicsCurves {
    pub throttle_accel: PiecewiseCurve,
    pub steer_curvature: PiecewiseCurve,
    pub drift_curvature: PiecewiseCurve,
    pub ball_extra_hit_factor: PiecewiseCurve,
}

impl Default for PhysicsCurves {
    fn default() -> Self {
        Self {
            throttle_accel: PiecewiseCurve::new(vec![
                (0.0, 1600.0),
                (1400.0, 160.0),
                (1410.0, 0.0),
            ]),
            steer_curvature: PiecewiseCurve::new(vec![
                (0.0, 0.0069),
                (500.0, 0.00398),
                (1000.0, 0.00235),
                (1500.0, 0.001375),
                (1750.0, 0.0011),
                (2300.0, 0.00088),
            ]),
            drift_curvature: PiecewiseCurve::new(vec![
                (0.0, 0.0092),
                (500.0, 0.0060),
                (1000.0, 0.0041),
                (1500.0, 0.0028),
                (2300.0, 0.0021),
            ]),
            ball_extra_hit_factor: PiecewiseCurve::new(vec![
                (0.0, 0.65),
                (500.0, 0.65),
                (2300.0, 0.55),
                (4600.0, 0.30),
            ]),
        }
    }
}
