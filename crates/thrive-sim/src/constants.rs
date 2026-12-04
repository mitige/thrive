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
/// RLBot wiki / RocketSim: goal center-to-post = 892.755 uu (was 893.0).
pub const GOAL_HALF_WIDTH: f32 = 892.755;
pub const GOAL_HEIGHT: f32 = 642.775;
pub const GOAL_DEPTH: f32 = 880.0;
pub const GOAL_POST_RADIUS: f32 = 22.0;
/// RocketSim `SOCCAR_GOAL_SCORE_BASE_THRESHOLD_Y`: goal plane for scoring sits at
/// |y| = 5124.25 (ball fully past it scores), not the wall plane 5120.
pub const GOAL_SCORE_THRESHOLD_Y: f32 = 5124.25;

// Ball constants
pub const BALL_RADIUS_SOCCAR: f32 = 91.25;
pub const BALL_MAX_SPEED: f32 = 6000.0;
pub const BALL_MAX_ANG_VEL: f32 = 6.0;
/// Exact continuous-time rate of Bullet's per-tick linear damping `vel *= pow(1 - 0.03, dt)`
/// (RocketSim `BALL_DRAG = 0.03` set as `m_linearDamping`): `-ln(0.97) = 0.0304592074847…`.
/// The old `0.0305` was a 4-decimal rounding of this rate (0.13 % too strong).
/// With `exp(-BALL_DRAG * dt)` thrive reproduces Bullet's damping exactly at any `dt`.
pub const BALL_DRAG: f32 = 0.030459207;
pub const BALL_RESTITUTION: f32 = 0.60;
pub const BALL_FRICTION: f32 = 0.35;
pub const BALL_COULOMB_MU: f32 = BALL_FRICTION * 0.60; // 0.21 (Bullet multiplies body frictions; arena base 0.6)
pub const BALL_MASS: f32 = 30.0;
/// Bullet default `restitutionVelocityThreshold = 0.2` BT units = 20 uu/s: below this
/// closing speed no restitution is applied (was heuristic 35 uu/s).
pub const BALL_REST_IMPACT_THRESHOLD: f32 = 20.0;

// Car constants
pub const CAR_MASS: f32 = 180.0;
pub const CAR_MAX_SPEED: f32 = 2300.0;
pub const CAR_MAX_THROTTLE_SPEED: f32 = 1410.0;
pub const CAR_MAX_ANG_VEL: f32 = 5.5;
pub const CAR_SUPERSONIC_ENTER: f32 = 2200.0;
pub const CAR_SUPERSONIC_EXIT: f32 = 2100.0;
/// RocketSim `SUPERSONIC_MAINTAIN_MAX_TIME`: the 2100 uu/s maintain threshold only applies
/// during the FIRST second of supersonic time (timer counts UP while supersonic, resets on exit).
pub const CAR_SUPERSONIC_GRACE_TIME: f64 = 1.0;

pub const CAR_BRAKE_ACCEL: f32 = 3500.0;
pub const CAR_COAST_DECEL: f32 = 525.0;
// Exact RocketSim / RL fractions (were truncated decimals 991.666 / 1058.333 / 33.333).
pub const CAR_BOOST_ACCEL_GROUND: f32 = 2975.0 / 3.0; // 991.6667
pub const CAR_BOOST_ACCEL_AIR: f32 = 3175.0 / 3.0; // 1058.3333
pub const CAR_BOOST_CONSUMPTION: f32 = 100.0 / 3.0; // 33.3333
pub const CAR_BOOST_MAX: f32 = 100.0;
pub const CAR_BOOST_START: f32 = 100.0 / 3.0;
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

/// RocketSim `CAR_AUTOFLIP_TIME = 0.4` (was 0.48); actual timer = 0.4 * |roll| / π.
pub const CAR_AUTOFLIP_TIME: f64 = 0.4;
/// RocketSim `CAR_AUTOFLIP_IMPULSE = 200` uu/s along `-up` (was heuristic +280 z & +5 z teleport).
pub const CAR_AUTOFLIP_IMPULSE: f32 = 200.0;
/// RocketSim `CAR_AUTOFLIP_TORQUE = 50` rad/s^2 roll torque (was heuristic blend to 7.8 rad/s).
pub const CAR_AUTOFLIP_TORQUE: f32 = 50.0;
/// RocketSim `CAR_AUTOFLIP_ROLL_THRESH = 2.8` rad: auto-flip only when nearly upside-down.
pub const CAR_AUTOFLIP_ROLL_THRESH: f32 = 2.8;
pub const EXTRA_FORCE_COOLDOWN_SECS: f64 = 0.025;
pub const BALL_EXTRA_IMPULSE_Z_SCALE: f32 = 0.35;
pub const BALL_EXTRA_IMPULSE_FORWARD_SCALE: f32 = 0.65;
pub const BALL_EXTRA_IMPULSE_MAX_DELTA_VEL: f32 = 4600.0;

// Air control: exact RocketSim / RL torque units. RLConst CAR_AIR_CONTROL_TORQUE = (130, 95, 400),
// CAR_AIR_CONTROL_DAMPING = (30, 20, 50), converted by CAR_TORQUE_SCALE = 2π/65536 * 1000.
// (Were rounded 12.46/9.11/38.34 and non-RL damping 2.796/1.886/4.47.)
pub const AIR_TORQUE_SCALE: f32 = 2.0 * core::f32::consts::PI / 65536.0 * 1000.0;
pub const AIR_ACCEL_PITCH: f32 = 130.0 * AIR_TORQUE_SCALE; // 12.4636 rad/s^2
pub const AIR_ACCEL_YAW: f32 = 95.0 * AIR_TORQUE_SCALE; // 9.10801 rad/s^2
pub const AIR_ACCEL_ROLL: f32 = 400.0 * AIR_TORQUE_SCALE; // 38.3495 rad/s^2
pub const AIR_DAMP_PITCH: f32 = 30.0 * AIR_TORQUE_SCALE; // 2.87621 s^-1
pub const AIR_DAMP_YAW: f32 = 20.0 * AIR_TORQUE_SCALE; // 1.91748 s^-1
pub const AIR_DAMP_ROLL: f32 = 50.0 * AIR_TORQUE_SCALE; // 4.79369 s^-1

// Suspension ray headroom preventing rear-wheel cove snagging
pub const RAY_HEADROOM: f32 = 24.0;
/// RocketSim sticky force: `accel = gravity_z * (0.5 + (full_stick ? (1 - |n.z|) : 0))` along the
/// surface normal → 325 uu/s^2 on floor/ceiling, up to 975 uu/s^2 on walls at speed/throttle.
/// (Were non-RL 487.5 floor / 325 wall.)
pub const STICKY_BASE_SCALE: f32 = 0.5;
/// RocketSim `STOPPING_FORWARD_VEL`: full stick engages above this forward speed or with throttle.
pub const STICKY_FULL_STICK_SPEED: f32 = 25.0;

/// RocketSim `POWERSLIDE_RISE_RATE = 5` / `FALL_RATE = 2` (rise was 6).
pub const POWERSLIDE_RISE_RATE: f32 = 5.0;
pub const POWERSLIDE_FALL_RATE: f32 = 2.0;

/// RocketSim `CARWORLD_COLLISION_RESTITUTION / FRICTION` (were 0.0 / heuristic 0.04–0.28).
pub const CAR_WORLD_RESTITUTION: f32 = 0.3;
pub const CAR_WORLD_FRICTION: f32 = 0.3;

/// RocketSim bump mechanics: per-attacker cooldown 0.25 s, front-bumper contact beyond 64.5 uu.
pub const BUMP_COOLDOWN_SECS: f64 = 0.25;
pub const BUMP_MIN_FORWARD_DIST: f32 = 64.5;

pub const DEMO_RESPAWN_TIME: f64 = 3.0;
pub const BOOST_PAD_BIG_AMOUNT: f32 = 100.0;
pub const BOOST_PAD_SMALL_AMOUNT: f32 = 12.0;
pub const BOOST_PAD_BIG_RESPAWN: f64 = 10.0;
pub const BOOST_PAD_SMALL_RESPAWN: f64 = 4.0;
pub const BOOST_PAD_BIG_RADIUS: f32 = 208.0;
pub const BOOST_PAD_SMALL_RADIUS: f32 = 144.0;
/// RocketSim `BoostPads::CYL_HEIGHT = 95`: pickup requires |car_z - pad_z| < 95 (was 120).
pub const BOOST_PAD_CYL_HEIGHT: f32 = 95.0;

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

    /// Rest heights per RLBot wiki "Elevation of Objects at Rest" (Octane 17.01, Hybrid 17.00,
    /// Dominus 17.05, Breakout 18.33, Plank 18.65). Merc 18.20 is unverified (no public datum).
    pub const fn resting_height(&self) -> f32 {
        match self {
            HitboxPreset::Octane => 17.01,
            HitboxPreset::Dominus => 17.05,
            HitboxPreset::Plank => 18.65,
            HitboxPreset::Breakout => 18.33,
            HitboxPreset::Hybrid => 17.00,
            HitboxPreset::Merc => 18.20,
        }
    }

    /// RocketSim `CarConfig.cpp` FRONT_WHEEL_RADS: {12.5, 12.0, 12.5, 13.5, 12.5, 15.0}.
    pub const fn front_wheel_radius(&self) -> f32 {
        match self {
            HitboxPreset::Dominus => 12.0,
            HitboxPreset::Breakout => 13.5,
            HitboxPreset::Merc => 15.0,
            _ => 12.5,
        }
    }

    /// RocketSim `CarConfig.cpp` BACK_WHEEL_RADS: {15.0, 13.5, 17.0, 15.0, 15.0, 15.0}.
    pub const fn rear_wheel_radius(&self) -> f32 {
        match self {
            HitboxPreset::Dominus => 13.5,
            HitboxPreset::Plank => 17.0,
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
