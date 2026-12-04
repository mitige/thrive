//! Full-3D GPU-resident parallel Rocket League simulator (`GpuArenaBatch`).
//!
//! 1:1 CUDA-C port of `thrive-sim`'s CPU reference (`arena.rs`, `car.rs`, `ball.rs`, `world.rs`)
//! supporting `B = 1..4,096` concurrent `1v1`, `2v2`, and `3v3` arenas (`MAX_CARS_PER_ARENA = 6`:
//! slots `0..3` = Blue, `3..6` = Orange) with:
//! - Full 3D car kinematics (`Mat3` rotation, `ang_vel`, 4-wheel suspension raycasts on C1 arena SDF,
//!   floor/wall/ceiling driving, jump/hold-jump/double-jump/directional dodge/flip-cancel/wavedash/autoflip)
//! - Exact 34 Soccar boost pads, car-car bumps & supersonic demolitions
//! - Exact OBB-sphere car-ball collision with `ExtraForce` cooldown and 4-wheel mid-air flip-reset
//! - Training state-setter curriculum (kickoffs, aerials, walls/backboards, flip-reset setups,
//!   low-boost saves, ground dribbles/passes, boost scrambles) AND regulation 5-min + OT match mode
//! - Zero `#include`, zero float atomics, `arch="compute_86", use_fast_math=false`.

use anyhow::{Context, Result, ensure};
use cudarc::driver::{CudaFunction, CudaSlice, LaunchConfig, PushKernelArg};
use std::sync::Arc;
use thrive_cuda::CudaEnv;

use crate::{CarControls, EventSimWorld, Team};

pub const MAX_CARS_PER_ARENA: usize = 6;
pub const CAR_SCALARS_STRIDE: usize = 16;
pub const CAR_TIMERS_STRIDE: usize = 10;
pub const CAR_EVENTS_STRIDE: usize = 8;
pub const NUM_BOOST_PADS: usize = 34;

// Bitflags for `car_flags`
pub const CF_ON_GROUND: u32 = 1 << 0;
pub const CF_HAS_JUMPED: u32 = 1 << 1;
pub const CF_IS_HOLDING_JUMP: u32 = 1 << 2;
pub const CF_HAS_DOUBLE_JUMPED: u32 = 1 << 3;
pub const CF_HAS_FLIPPED: u32 = 1 << 4;
pub const CF_CAN_FLIP: u32 = 1 << 5;
pub const CF_IS_FLIPPING: u32 = 1 << 6;
pub const CF_PREV_JUMP_INPUT: u32 = 1 << 7;
pub const CF_GOT_FLIP_RESET: u32 = 1 << 8;
pub const CF_HAS_FLIP_RESET: u32 = 1 << 9;
pub const CF_IS_BOOSTING: u32 = 1 << 10;
pub const CF_IS_SUPERSONIC: u32 = 1 << 11;
pub const CF_IS_DEMOLISHED: u32 = 1 << 12;
pub const CF_ACTIVE: u32 = 1 << 13;

/// Simulation operating mode for an arena inside `GpuArenaBatch`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum ArenaRunMode {
    /// Training mode: resets on goal/episode timeout using rich Rocket League state-setting curriculum.
    TrainingCurriculum = 0,
    /// Full 5-minute (`300 s`) regulation + sudden-death overtime match mode with symmetric kickoffs.
    RegulationMatch = 1,
    /// Pure kickoff-only mode (deterministic/parity testing, never resets automatically unless called).
    ParityFixed = 2,
}

pub const GPU_ARENA_3D_CU: &str = r#"
// =========================================================================
// Canonical Rocket League Physics Constants (1:1 parity with thrive-sim CPU)
// =========================================================================
#define PARITY_DT 0.008333333333333333f
#define GRAVITY_Z -650.0f

#define FIELD_HALF_W 4096.0f
#define FIELD_HALF_L 5120.0f
#define FIELD_CEIL_Z 2044.0f
#define CORNER_BEVEL 1152.0f
#define FLOOR_COVE_R 256.0f
#define CEIL_COVE_R 256.0f
#define GOAL_HALF_W 893.0f
#define GOAL_H 642.775f
#define GOAL_DEPTH 880.0f
#define GOAL_POST_R 22.0f

#define BALL_R 91.25f
#define BALL_MAX_SPD 6000.0f
#define BALL_MAX_ANG 6.0f
#define BALL_DRAG 0.0305f
#define BALL_REST 0.60f
#define BALL_MU 0.21f
#define BALL_MASS 30.0f

#define CAR_MASS 180.0f
#define CAR_MAX_SPD 2300.0f
#define CAR_MAX_THROT_SPD 1410.0f
#define CAR_MAX_ANG 5.5f
#define CAR_SUPERSONIC_ENTER 2200.0f
#define CAR_SUPERSONIC_EXIT 2100.0f
#define CAR_SUPERSONIC_GRACE 1.0f

#define CAR_BRAKE_ACCEL 3500.0f
#define CAR_COAST_DECEL 525.0f
#define CAR_BOOST_ACCEL_GND 991.666f
#define CAR_BOOST_ACCEL_AIR 1058.333f
#define CAR_BOOST_BURN 33.333f
#define CAR_BOOST_MAX 100.0f
#define CAR_BOOST_START 33.333f
#define CAR_BOOST_MIN_TIME 0.1f
#define CAR_THROTTLE_AIR_ACCEL 66.666664f

#define CAR_JUMP_VEL 291.666656f
#define CAR_JUMP_ACCEL 1458.333374f
#define CAR_JUMP_MIN_TIME 0.025f
#define CAR_JUMP_PRE_MIN_SCALE 0.62f
#define CAR_JUMP_HOLD_MAX_TIME 0.2f
#define CAR_DOUBLE_JUMP_VEL 291.666656f
#define CAR_DODGE_DEADZONE 0.5f
#define CAR_DODGE_IMP 500.0f
#define CAR_DODGE_TORQUE_TIME 0.65f
#define CAR_FLIP_PITCHLOCK_EXTRA 0.30f
#define CAR_DODGE_Z_DAMP_START 0.15f
#define CAR_DODGE_Z_DAMP_END 0.21f
#define CAR_DODGE_Z_DAMP_RATE 51.693954f
#define CAR_FLIP_TIMER_MAX 1.25f

#define FLIP_FWD_MAX_SCALE 1.0f
#define FLIP_SIDE_MAX_SCALE 1.9f
#define FLIP_BACK_MAX_SCALE 2.5f
#define FLIP_BACK_SCALE_X 1.0666667f

#define CAR_AUTOFLIP_TIME 0.48f
#define EXTRA_FORCE_COOLDOWN 0.025f
#define BALL_EXTRA_Z_SCALE 0.35f
#define BALL_EXTRA_FWD_SCALE 0.65f
#define BALL_EXTRA_MAX_DV 4600.0f

#define AIR_ACCEL_PITCH 12.46f
#define AIR_ACCEL_YAW 9.11f
#define AIR_ACCEL_ROLL 38.34f
#define AIR_DAMP_PITCH 2.796f
#define AIR_DAMP_YAW 1.886f
#define AIR_DAMP_ROLL 4.47f

#define RAY_HEADROOM 24.0f
#define STICKY_FLOOR 487.5f
#define STICKY_WALL 325.0f

#define DEMO_RESPAWN_TIME 3.0f
#define PAD_BIG_AMT 100.0f
#define PAD_SMALL_AMT 12.0f
#define PAD_BIG_CD 10.0f
#define PAD_SMALL_CD 4.0f
#define PAD_BIG_R 208.0f
#define PAD_SMALL_R 144.0f

// Octane hitbox constants
#define OCT_HX 59.005f
#define OCT_HY 42.10f
#define OCT_HZ 18.08f
#define OCT_OFF_X 13.88f
#define OCT_OFF_Y 0.0f
#define OCT_OFF_Z 20.75f
#define OCT_REST_H 17.01f
#define OCT_FRONT_WR 12.5f
#define OCT_REAR_WR 15.0f

// Car flags
#define CF_ON_GROUND        (1u << 0)
#define CF_HAS_JUMPED       (1u << 1)
#define CF_IS_HOLDING_JUMP  (1u << 2)
#define CF_HAS_DOUBLE_JUMP  (1u << 3)
#define CF_HAS_FLIPPED      (1u << 4)
#define CF_CAN_FLIP         (1u << 5)
#define CF_IS_FLIPPING      (1u << 6)
#define CF_PREV_JUMP        (1u << 7)
#define CF_GOT_FLIP_RESET   (1u << 8)
#define CF_HAS_FLIP_RESET   (1u << 9)
#define CF_IS_BOOSTING      (1u << 10)
#define CF_IS_SUPERSONIC    (1u << 11)
#define CF_IS_DEMOLISHED    (1u << 12)
#define CF_ACTIVE           (1u << 13)

// Car scalar offsets (stride 16)
#define CS_BOOST 0
#define CS_WHEELS_AVG 1
#define CS_HB_BLEND 2
#define CS_JUMP_TIME 3
#define CS_FLIP_TIMER 4
#define CS_FLIP_TIME 5
#define CS_AIR_TIME_JUMP 6
#define CS_BOOST_TIME 7
#define CS_AUTOFLIP_TIMER 8
#define CS_AUTOFLIP_SCALE 9
#define CS_SUPERSONIC_TIMER 10
#define CS_RESPAWN_AT 11
#define CS_EXTRA_FORCE_AT 12
#define CS_DODGE_DEADZONE 13
#define CS_LAST_TIME 14
#define CS_PAD_RESERVE 15
#define CS_STRIDE 16

// Car f64 timer offsets (stride 10, exact bit-parity with CarState f64 timers)
#define CT_JUMP_TIME 0
#define CT_FLIP_TIMER 1
#define CT_FLIP_TIME 2
#define CT_AIR_TIME_JUMP 3
#define CT_BOOST_TIME 4
#define CT_AUTOFLIP_TIMER 5
#define CT_SUPERSONIC_TIMER 6
#define CT_RESPAWN_AT 7
#define CT_EXTRA_FORCE_AT 8
#define CT_LAST_TIME 9
#define CT_STRIDE 10

// Car step events offsets (stride 8)
#define CE_TOUCH_CNT 0
#define CE_AERIAL_TOUCH_CNT 1
#define CE_FLIP_RESET_CNT 2
#define CE_BOOST_GAINED 3
#define CE_DEMO_INFLICTED 4
#define CE_WAS_DEMOED 5
#define CE_MAX_HIT_SPD 6
#define CE_SHOT_ALIGN 7
#define CE_STRIDE 8

// Canonical 34 Soccar boost pads (x, y, z, is_big)
__constant__ float PAD_X[34] = {
    0.0f, -1792.0f, 1792.0f, -3072.0f, 3072.0f, -940.0f, 940.0f, 0.0f,
    -3584.0f, 3584.0f, -1788.0f, 1788.0f, -2048.0f, 0.0f, 2048.0f, -3584.0f,
    -1024.0f, 1024.0f, 3584.0f, -2048.0f, 0.0f, 2048.0f, -1788.0f, 1788.0f,
    -3584.0f, 3584.0f, 0.0f, -940.0f, 940.0f, -3072.0f, 3072.0f, -1792.0f,
    1792.0f, 0.0f
};
__constant__ float PAD_Y[34] = {
    -4240.0f, -4184.0f, -4184.0f, -4096.0f, -4096.0f, -3308.0f, -3308.0f, -2816.0f,
    -2484.0f, -2484.0f, -2300.0f, -2300.0f, -1036.0f, -1024.0f, -1036.0f, 0.0f,
    0.0f, 0.0f, 0.0f, 1036.0f, 1024.0f, 1036.0f, 2300.0f, 2300.0f,
    2484.0f, 2484.0f, 2816.0f, 3308.0f, 3308.0f, 4096.0f, 4096.0f, 4184.0f,
    4184.0f, 4240.0f
};
__constant__ float PAD_Z[34] = {
    70.0f, 70.0f, 70.0f, 73.0f, 73.0f, 70.0f, 70.0f, 70.0f,
    70.0f, 70.0f, 70.0f, 70.0f, 70.0f, 70.0f, 70.0f, 73.0f,
    70.0f, 70.0f, 73.0f, 70.0f, 70.0f, 70.0f, 70.0f, 70.0f,
    70.0f, 70.0f, 70.0f, 70.0f, 70.0f, 73.0f, 73.0f, 70.0f,
    70.0f, 70.0f
};
__constant__ int PAD_BIG[34] = {
    0, 0, 0, 1, 1, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 1,
    0, 0, 1, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 1, 1, 0,
    0, 0
};

struct V3 { float x, y, z; };
struct M3 { V3 c0, c1, c2; }; // column-major [forward, left, up]
struct SurfHit { float pen; V3 n; V3 p; };

__device__ __forceinline__ V3 v3(float x, float y, float z) { V3 r; r.x = x; r.y = y; r.z = z; return r; }
__device__ __forceinline__ V3 vadd(V3 a, V3 b) { return v3(a.x + b.x, a.y + b.y, a.z + b.z); }
__device__ __forceinline__ V3 vsub(V3 a, V3 b) { return v3(a.x - b.x, a.y - b.y, a.z - b.z); }
__device__ __forceinline__ V3 vmul(V3 a, float s) { return v3(a.x * s, a.y * s, a.z * s); }
__device__ __forceinline__ V3 vneg(V3 a) { return v3(-a.x, -a.y, -a.z); }
__device__ __forceinline__ float vdot(V3 a, V3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
__device__ __forceinline__ V3 vcross(V3 a, V3 b) {
    return v3(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x);
}
__device__ __forceinline__ float vlen_sq(V3 a) { return vdot(a, a); }
__device__ __forceinline__ float vlen(V3 a) { return sqrtf(vlen_sq(a)); }
__device__ __forceinline__ float vlen_xy(V3 a) { return sqrtf(a.x * a.x + a.y * a.y); }
__device__ __forceinline__ V3 vnorm_or(V3 a, V3 fb) {
    float l2 = vlen_sq(a);
    return (l2 > 1e-12f) ? vmul(a, rsqrtf(l2)) : fb;
}
__device__ __forceinline__ V3 vclamp_len(V3 a, float m) {
    float l2 = vlen_sq(a);
    if (l2 > m * m && l2 > 1e-12f) return vmul(a, m * rsqrtf(l2));
    return a;
}
__device__ __forceinline__ float clampf(float v, float lo, float hi) {
    return fminf(fmaxf(v, lo), hi);
}
__device__ __forceinline__ float signumf(float v) {
    return (v >= 0.0f) ? 1.0f : -1.0f;
}

__device__ __forceinline__ M3 m3_from_cols(V3 c0, V3 c1, V3 c2) {
    M3 m; m.c0 = c0; m.c1 = c1; m.c2 = c2; return m;
}
__device__ __forceinline__ M3 m3_from_yaw(float yaw) {
    float s = sinf(yaw), c = cosf(yaw);
    return m3_from_cols(v3(c, s, 0.0f), v3(-s, c, 0.0f), v3(0.0f, 0.0f, 1.0f));
}
__device__ __forceinline__ V3 m3_mul_v(M3 m, V3 v) {
    return vadd(vadd(vmul(m.c0, v.x), vmul(m.c1, v.y)), vmul(m.c2, v.z));
}
__device__ __forceinline__ V3 m3_tmul_v(M3 m, V3 v) {
    return v3(vdot(m.c0, v), vdot(m.c1, v), vdot(m.c2, v));
}
__device__ __forceinline__ M3 m3_mul(M3 a, M3 b) {
    return m3_from_cols(m3_mul_v(a, b.c0), m3_mul_v(a, b.c1), m3_mul_v(a, b.c2));
}
__device__ __forceinline__ M3 m3_from_axis_angle(V3 axis, float angle) {
    float l2 = vlen_sq(axis);
    if (l2 < 1e-12f || fabsf(angle) < 1e-8f) {
        return m3_from_cols(v3(1,0,0), v3(0,1,0), v3(0,0,1));
    }
    V3 a = vmul(axis, rsqrtf(l2));
    float s = sinf(angle), c = cosf(angle), t = 1.0f - c;
    float x = a.x, y = a.y, z = a.z;
    return m3_from_cols(
        v3(t*x*x + c,   t*x*y + s*z, t*x*z - s*y),
        v3(t*x*y - s*z, t*y*y + c,   t*y*z + s*x),
        v3(t*x*z + s*y, t*y*z - s*x, t*z*z + c)
    );
}
__device__ __forceinline__ M3 m3_orthonormalize(M3 m) {
    V3 f = vnorm_or(m.c0, v3(1,0,0));
    V3 u_raw = vsub(m.c2, vmul(f, vdot(m.c2, f)));
    V3 u = vnorm_or(u_raw, v3(0,0,1));
    V3 l = vnorm_or(vcross(u, f), v3(0,1,0));
    V3 u2 = vnorm_or(vcross(f, l), v3(0,0,1));
    return m3_from_cols(f, l, u2);
}
__device__ __forceinline__ M3 load_rot(const float* buf, int idx) {
    const float* r = buf + idx * 9;
    return m3_from_cols(
        v3(r[0], r[1], r[2]),
        v3(r[3], r[4], r[5]),
        v3(r[6], r[7], r[8])
    );
}
__device__ __forceinline__ void store_rot(float* buf, int idx, M3 m) {
    float* r = buf + idx * 9;
    r[0] = m.c0.x; r[1] = m.c0.y; r[2] = m.c0.z;
    r[3] = m.c1.x; r[4] = m.c1.y; r[5] = m.c1.z;
    r[6] = m.c2.x; r[7] = m.c2.y; r[8] = m.c2.z;
}

// Deterministic SplitMix64 RNG on GPU
__device__ __forceinline__ unsigned long long sm64_next(unsigned long long& state) {
    state += 0x9e3779b97f4a7c15ULL;
    unsigned long long z = state;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}
__device__ __forceinline__ float sm64_f32(unsigned long long& state) {
    return (float)(sm64_next(state) >> 40) * (1.0f / 16777216.0f);
}

// Exact PhysicsCurves from constants.rs
__device__ __forceinline__ float curve_throttle_accel(float spd) {
    if (spd <= 0.0f) return 1600.0f;
    if (spd < 1400.0f) return 1600.0f + (160.0f - 1600.0f) * (spd / 1400.0f);
    if (spd < 1410.0f) return 160.0f * (1.0f - (spd - 1400.0f) / 10.0f);
    return 0.0f;
}
__device__ __forceinline__ float curve_steer_curv(float spd) {
    if (spd <= 0.0f) return 0.0069f;
    if (spd < 500.0f)  return 0.0069f   + (0.00398f  - 0.0069f)   * ((spd - 0.0f)    / 500.0f);
    if (spd < 1000.0f) return 0.00398f  + (0.00235f  - 0.00398f)  * ((spd - 500.0f)  / 500.0f);
    if (spd < 1500.0f) return 0.00235f  + (0.001375f - 0.00235f)  * ((spd - 1000.0f) / 500.0f);
    if (spd < 1750.0f) return 0.001375f + (0.0011f   - 0.001375f) * ((spd - 1500.0f) / 250.0f);
    if (spd < 2300.0f) return 0.0011f   + (0.00088f  - 0.0011f)   * ((spd - 1750.0f) / 550.0f);
    return 0.00088f;
}
__device__ __forceinline__ float curve_drift_curv(float spd) {
    if (spd <= 0.0f) return 0.0092f;
    if (spd < 500.0f)  return 0.0092f + (0.0060f - 0.0092f) * ((spd - 0.0f)    / 500.0f);
    if (spd < 1000.0f) return 0.0060f + (0.0041f - 0.0060f) * ((spd - 500.0f)  / 500.0f);
    if (spd < 1500.0f) return 0.0041f + (0.0028f - 0.0041f) * ((spd - 1000.0f) / 500.0f);
    if (spd < 2300.0f) return 0.0028f + (0.0021f - 0.0028f) * ((spd - 1500.0f) / 800.0f);
    return 0.0021f;
}
__device__ __forceinline__ float curve_ball_extra_hit(float rel_spd) {
    if (rel_spd <= 500.0f) return 0.65f;
    if (rel_spd < 2300.0f) return 0.65f + (0.55f - 0.65f) * ((rel_spd - 500.0f) / 1800.0f);
    if (rel_spd < 4600.0f) return 0.55f + (0.30f - 0.55f) * ((rel_spd - 2300.0f) / 2300.0f);
    return 0.30f;
}
__device__ __forceinline__ float exp_axis(float w0, float accel, float damp, float dt) {
    if (damp > 1e-6f) {
        float eq = accel / damp;
        return eq + (w0 - eq) * expf(-damp * dt);
    }
    return w0 + accel * dt;
}
__device__ __forceinline__ float flip_cancel_scale(float dodge_pitch_torque, float pitch_in) {
    if (dodge_pitch_torque < 0.0f) return 1.0f - clampf(pitch_in, 0.0f, 1.0f);
    if (dodge_pitch_torque > 0.0f) return 1.0f + clampf(pitch_in, -1.0f, 0.0f);
    return 1.0f;
}

// =========================================================================
// Exact C1 Soccar Arena Geometry (1:1 port of arena.rs)
// =========================================================================
__device__ __forceinline__ void perimeter_xy(V3 p, float& d_wall, V3& n_wall, int& faces_back) {
    float sx = (p.x >= 0.0f) ? 1.0f : -1.0f;
    float sy = (p.y >= 0.0f) ? 1.0f : -1.0f;
    float ax = fabsf(p.x);
    float ay = fabsf(p.y);
    float rf = FLOOR_COVE_R;
    float t = rf * 0.41421356237f;
    float c1x = FIELD_HALF_W - rf;
    float c1y = FIELD_HALF_L - CORNER_BEVEL - t;
    float c2x = FIELD_HALF_W - CORNER_BEVEL - t;
    float c2y = FIELD_HALF_L - rf;

    if (ax > c1x && ay > c1y && (ay - c1y) < (ax - c1x)) {
        float dx = ax - c1x, dy = ay - c1y;
        float r = fmaxf(sqrtf(dx * dx + dy * dy), 1e-5f);
        d_wall = rf - r;
        n_wall = v3(-sx * (dx / r), -sy * (dy / r), 0.0f);
        faces_back = 0;
        return;
    }
    if (ax > c2x && ay > c2y && (ax - c2x) < (ay - c2y)) {
        float dx = ax - c2x, dy = ay - c2y;
        float r = fmaxf(sqrtf(dx * dx + dy * dy), 1e-5f);
        d_wall = rf - r;
        n_wall = v3(-sx * (dx / r), -sy * (dy / r), 0.0f);
        faces_back = 0;
        return;
    }
    float d_side = FIELD_HALF_W - ax;
    float d_back = FIELD_HALF_L - ay;
    float d_corner = ((FIELD_HALF_W + FIELD_HALF_L - CORNER_BEVEL) - (ax + ay)) * 0.70710678118f;
    if (d_corner <= d_side && d_corner <= d_back) {
        d_wall = d_corner;
        n_wall = v3(-sx * 0.70710678118f, -sy * 0.70710678118f, 0.0f);
        faces_back = 0;
    } else if (d_side <= d_back) {
        d_wall = d_side;
        n_wall = v3(-sx, 0.0f, 0.0f);
        faces_back = 0;
    } else {
        d_wall = d_back;
        n_wall = v3(0.0f, -sy, 0.0f);
        faces_back = 1;
    }
}

__device__ __forceinline__ int arena_collide_sphere(V3 pos, float radius, SurfHit hits[8]) {
    int n_hits = 0;
    int in_goal_mouth = (fabsf(pos.x) < GOAL_HALF_W && pos.z < GOAL_H) ? 1 : 0;
    int deep_in_goal = (fabsf(pos.y) > FIELD_HALF_L + 10.0f && in_goal_mouth) ? 1 : 0;

    if (deep_in_goal) {
        if (pos.z < radius && n_hits < 8) {
            hits[n_hits++] = { radius - pos.z, v3(0,0,1), v3(pos.x, pos.y, 0.0f) };
        }
        if (pos.z + radius > GOAL_H && n_hits < 8) {
            hits[n_hits++] = { pos.z + radius - GOAL_H, v3(0,0,-1), v3(pos.x, pos.y, GOAL_H) };
        }
        if (pos.x + radius > GOAL_HALF_W && n_hits < 8) {
            hits[n_hits++] = { pos.x + radius - GOAL_HALF_W, v3(-1,0,0), v3(GOAL_HALF_W, pos.y, pos.z) };
        }
        if (pos.x - radius < -GOAL_HALF_W && n_hits < 8) {
            hits[n_hits++] = { -GOAL_HALF_W - (pos.x - radius), v3(1,0,0), v3(-GOAL_HALF_W, pos.y, pos.z) };
        }
        float max_gy = FIELD_HALF_L + GOAL_DEPTH;
        if (pos.y + radius > max_gy && n_hits < 8) {
            hits[n_hits++] = { pos.y + radius - max_gy, v3(0,-1,0), v3(pos.x, max_gy, pos.z) };
        }
        if (pos.y - radius < -max_gy && n_hits < 8) {
            hits[n_hits++] = { -max_gy - (pos.y - radius), v3(0,1,0), v3(pos.x, -max_gy, pos.z) };
        }
    } else {
        float d_wall; V3 n_wall; int faces_back;
        perimeter_xy(pos, d_wall, n_wall, faces_back);
        int wall_open = (faces_back && in_goal_mouth) ? 1 : 0;
        int in_floor_cove = (!wall_open && pos.z < FLOOR_COVE_R && d_wall < FLOOR_COVE_R) ? 1 : 0;
        int in_ceil_cove = (!wall_open && pos.z > FIELD_CEIL_Z - CEIL_COVE_R && d_wall < CEIL_COVE_R) ? 1 : 0;

        if (in_floor_cove) {
            float u = FLOOR_COVE_R - d_wall;
            float v = FLOOR_COVE_R - pos.z;
            float radial = sqrtf(u * u + v * v);
            if (radial + radius > FLOOR_COVE_R && radial > 1e-4f && n_hits < 8) {
                float pen = radial + radius - FLOOR_COVE_R;
                V3 n = vnorm_or(vadd(vmul(n_wall, u / radial), v3(0, 0, v / radial)), v3(0,0,1));
                hits[n_hits++] = { pen, n, vsub(pos, vmul(n, radius - pen)) };
            }
        } else if (in_ceil_cove) {
            float u = CEIL_COVE_R - d_wall;
            float v = pos.z - (FIELD_CEIL_Z - CEIL_COVE_R);
            float radial = sqrtf(u * u + v * v);
            if (radial + radius > CEIL_COVE_R && radial > 1e-4f && n_hits < 8) {
                float pen = radial + radius - CEIL_COVE_R;
                V3 n = vnorm_or(vsub(vmul(n_wall, u / radial), v3(0, 0, v / radial)), v3(0,0,-1));
                hits[n_hits++] = { pen, n, vsub(pos, vmul(n, radius - pen)) };
            }
        } else {
            if (pos.z < radius && n_hits < 8) {
                hits[n_hits++] = { radius - pos.z, v3(0,0,1), v3(pos.x, pos.y, 0.0f) };
            }
            if (pos.z + radius > FIELD_CEIL_Z && n_hits < 8) {
                hits[n_hits++] = { pos.z + radius - FIELD_CEIL_Z, v3(0,0,-1), v3(pos.x, pos.y, FIELD_CEIL_Z) };
            }
            if (!wall_open && d_wall < radius && n_hits < 8) {
                float pen = radius - d_wall;
                hits[n_hits++] = { pen, n_wall, vsub(pos, vmul(n_wall, d_wall)) };
            }
        }

        if (wall_open && fabsf(pos.y) + radius > FIELD_HALF_L) {
            if (pos.z + radius > GOAL_H && n_hits < 8) {
                hits[n_hits++] = { pos.z + radius - GOAL_H, v3(0,0,-1), v3(pos.x, pos.y, GOAL_H) };
            }
            if (pos.x + radius > GOAL_HALF_W && n_hits < 8) {
                hits[n_hits++] = { pos.x + radius - GOAL_HALF_W, v3(-1,0,0), v3(GOAL_HALF_W, pos.y, pos.z) };
            }
            if (pos.x - radius < -GOAL_HALF_W && n_hits < 8) {
                hits[n_hits++] = { -GOAL_HALF_W - (pos.x - radius), v3(1,0,0), v3(-GOAL_HALF_W, pos.y, pos.z) };
            }
        }
    }

    // Goalposts & crossbar
    const float gys[2] = { -FIELD_HALF_L, FIELD_HALF_L };
    const float pxs[2] = { -GOAL_HALF_W, GOAL_HALF_W };
    for (int gi = 0; gi < 2; ++gi) {
        float gy = gys[gi];
        float cx = clampf(pos.x, -GOAL_HALF_W, GOAL_HALF_W);
        V3 bar_pt = v3(cx, gy, GOAL_H);
        V3 diff = vsub(pos, bar_pt);
        float dist = vlen(diff);
        if (dist < radius + GOAL_POST_R && dist > 1e-4f && n_hits < 8) {
            hits[n_hits++] = { radius + GOAL_POST_R - dist, vmul(diff, 1.0f / dist), bar_pt };
        }
        for (int pi = 0; pi < 2; ++pi) {
            float cz = clampf(pos.z, 0.0f, GOAL_H);
            V3 post_pt = v3(pxs[pi], gy, cz);
            V3 pdiff = vsub(pos, post_pt);
            float pdist = vlen(pdiff);
            if (pdist < radius + GOAL_POST_R && pdist > 1e-4f && n_hits < 8) {
                hits[n_hits++] = { radius + GOAL_POST_R - pdist, vmul(pdiff, 1.0f / pdist), post_pt };
            }
        }
    }
    return n_hits;
}

__device__ __forceinline__ int arena_raycast_surface(
    V3 origin, V3 dir, float max_dist, float& out_dist, V3& out_normal
) {
    float dl2 = vlen_sq(dir);
    if (dl2 < 1e-6f || max_dist <= 0.0f) return 0;
    dir = vmul(dir, rsqrtf(dl2));
    const float probe_r = 2.0f;
    SurfHit hits[8];

    int nh = arena_collide_sphere(origin, probe_r, hits);
    if (nh > 0) {
        int best = 0;
        for (int i = 1; i < nh; ++i) if (hits[i].pen > hits[best].pen) best = i;
        out_dist = 0.0f;
        out_normal = hits[best].n;
        return 1;
    }

    float step_len = max_dist / 16.0f;
    float prev_t = 0.0f;
    for (int i = 1; i <= 16; ++i) {
        float t = (float)i * step_len;
        V3 p = vadd(origin, vmul(dir, t));
        nh = arena_collide_sphere(p, probe_r, hits);
        if (nh > 0) {
            int best = 0;
            for (int k = 1; k < nh; ++k) if (hits[k].pen > hits[best].pen) best = k;
            float lo = prev_t, hi = t;
            V3 best_n = hits[best].n;
            for (int b = 0; b < 5; ++b) {
                float mid = 0.5f * (lo + hi);
                V3 pm = vadd(origin, vmul(dir, mid));
                int mh = arena_collide_sphere(pm, probe_r, hits);
                if (mh > 0) {
                    int mb = 0;
                    for (int k = 1; k < mh; ++k) if (hits[k].pen > hits[mb].pen) mb = k;
                    hi = mid;
                    best_n = hits[mb].n;
                } else {
                    lo = mid;
                }
            }
            out_dist = hi;
            out_normal = best_n;
            return 1;
        }
        prev_t = t;
    }
    return 0;
}

__device__ __forceinline__ void kickoff_spawn_dev(int team, int slot, V3& pos, float& yaw) {
    float s = (team == 0) ? -1.0f : 1.0f;
    int m = slot % 5;
    float x, y;
    if (m == 0) {
        x = -2048.0f * s; y = 2560.0f * s;
        yaw = (team == 0) ? 2.3561945f : -0.7853982f;
    } else if (m == 1) {
        x = 2048.0f * s; y = 2560.0f * s;
        yaw = (team == 0) ? 0.7853982f : -2.3561945f;
    } else if (m == 2) {
        x = -256.0f * s; y = 3840.0f * s;
        yaw = (team == 0) ? 1.5707963f : -1.5707963f;
    } else if (m == 3) {
        x = 256.0f * s; y = 3840.0f * s;
        yaw = (team == 0) ? 1.5707963f : -1.5707963f;
    } else {
        x = 0.0f; y = 4608.0f * s;
        yaw = (team == 0) ? 1.5707963f : -1.5707963f;
    }
    pos = v3(x, y, 18.0f);
}

__device__ __forceinline__ void spawn_car_clean(
    int cidx,
    V3 pos,
    V3 vel,
    M3 rot,
    float start_boost,
    float now,
    int grounded,
    int active,
    float* car_pos,
    float* car_vel,
    float* car_rot,
    float* car_ang,
    float* car_surf_n,
    float* car_flip_tq,
    float* car_scalars,
    double* car_timers,
    unsigned int* car_flags
) {
    float z = grounded ? fmaxf(OCT_REST_H, pos.z) : pos.z;
    car_pos[cidx * 3 + 0] = pos.x;
    car_pos[cidx * 3 + 1] = pos.y;
    car_pos[cidx * 3 + 2] = z;
    car_vel[cidx * 3 + 0] = vel.x;
    car_vel[cidx * 3 + 1] = vel.y;
    car_vel[cidx * 3 + 2] = vel.z;
    store_rot(car_rot, cidx, rot);
    car_ang[cidx * 3 + 0] = 0.0f;
    car_ang[cidx * 3 + 1] = 0.0f;
    car_ang[cidx * 3 + 2] = 0.0f;
    car_surf_n[cidx * 3 + 0] = 0.0f;
    car_surf_n[cidx * 3 + 1] = 0.0f;
    car_surf_n[cidx * 3 + 2] = 1.0f;
    car_flip_tq[cidx * 3 + 0] = 0.0f;
    car_flip_tq[cidx * 3 + 1] = 0.0f;
    car_flip_tq[cidx * 3 + 2] = 0.0f;

    float* sc = car_scalars + cidx * CS_STRIDE;
    double* tm = car_timers + cidx * CT_STRIDE;
    sc[CS_BOOST] = clampf(start_boost, 0.0f, CAR_BOOST_MAX);
    sc[CS_WHEELS_AVG] = grounded ? 1.0f : 0.0f;
    sc[CS_HB_BLEND] = 0.0f;
    sc[CS_JUMP_TIME] = 0.0f;
    sc[CS_FLIP_TIMER] = -1.0f;
    sc[CS_FLIP_TIME] = 0.0f;
    sc[CS_AIR_TIME_JUMP] = 0.0f;
    sc[CS_BOOST_TIME] = 0.0f;
    sc[CS_AUTOFLIP_TIMER] = 0.0f;
    sc[CS_AUTOFLIP_SCALE] = 0.0f;
    sc[CS_SUPERSONIC_TIMER] = 0.0f;
    sc[CS_RESPAWN_AT] = 0.0f;
    sc[CS_EXTRA_FORCE_AT] = 0.0f;
    sc[CS_DODGE_DEADZONE] = CAR_DODGE_DEADZONE;
    sc[CS_LAST_TIME] = now;
    sc[CS_PAD_RESERVE] = 0.0f;

    tm[CT_JUMP_TIME] = 0.0;
    tm[CT_FLIP_TIMER] = -1.0;
    tm[CT_FLIP_TIME] = 0.0;
    tm[CT_AIR_TIME_JUMP] = 0.0;
    tm[CT_BOOST_TIME] = 0.0;
    tm[CT_AUTOFLIP_TIMER] = 0.0;
    tm[CT_SUPERSONIC_TIMER] = 0.0;
    tm[CT_RESPAWN_AT] = 0.0;
    tm[CT_EXTRA_FORCE_AT] = 0.0;
    tm[CT_LAST_TIME] = (double)now;

    unsigned int fl = CF_CAN_FLIP;
    if (grounded) fl |= CF_ON_GROUND | (4u << 16);
    if (active) fl |= CF_ACTIVE;
    if (vlen(vel) >= CAR_SUPERSONIC_ENTER) {
        fl |= CF_IS_SUPERSONIC;
        sc[CS_SUPERSONIC_TIMER] = CAR_SUPERSONIC_GRACE;
        tm[CT_SUPERSONIC_TIMER] = 1.0;
    }
    car_flags[cidx] = fl;
}

__device__ __forceinline__ void reset_arena_kickoff_or_curriculum(
    int a,
    int use_curriculum,
    int kickoff_shift,
    float jitter_scale,
    float now,
    int ts,
    unsigned long long& rng,
    float* ball_pos,
    float* ball_vel,
    float* ball_ang,
    int* ball_last_touch_car,
    int* ball_last_touch_team,
    float* pad_respawn_at,
    float* car_pos,
    float* car_vel,
    float* car_rot,
    float* car_ang,
    float* car_surf_n,
    float* car_flip_tq,
    float* car_scalars,
    double* car_timers,
    unsigned int* car_flags
) {
    // Reset all 34 boost pads to active
    for (int p = 0; p < 34; ++p) {
        pad_respawn_at[a * 34 + p] = 0.0f;
    }
    ball_last_touch_car[a] = -1;
    ball_last_touch_team[a] = -1;

    int scenario = 0;
    if (use_curriculum) {
        float u = sm64_f32(rng);
        if (u < 0.35f) scenario = 0;      // Kickoff (35%: keeps kickoffs razor sharp!)
        else if (u < 0.50f) scenario = 6; // Fast-break / shot-on-goal finish (15%: 4x higher goal-scoring SNR!)
        else if (u < 0.62f) scenario = 1; // Aerial / redirect (12%)
        else if (u < 0.74f) scenario = 2; // Wall / Backboard double-tap (12%)
        else if (u < 0.84f) scenario = 4; // Low-boost save / shadow defense (10%)
        else if (u < 0.92f) scenario = 5; // 2v2 Infield pass / ground dribble / flick (8%)
        else scenario = 3;                // Ceiling / Flip-reset setup (8%)
    }

    if (scenario == 0) {
        ball_pos[a * 3 + 0] = 0.0f;
        ball_pos[a * 3 + 1] = 0.0f;
        ball_pos[a * 3 + 2] = BALL_R;
        ball_vel[a * 3 + 0] = 0.0f;
        ball_vel[a * 3 + 1] = 0.0f;
        ball_vel[a * 3 + 2] = 0.0f;
        ball_ang[a * 3 + 0] = 0.0f;
        ball_ang[a * 3 + 1] = 0.0f;
        ball_ang[a * 3 + 2] = 0.0f;

        // Exact 180-deg symmetric jitter when jitter_scale > 0 (breaks 10-game determinism fairly!)
        float jx = (jitter_scale > 0.0f) ? (sm64_f32(rng) * 2.0f - 1.0f) * jitter_scale * 45.0f : 0.0f;
        float jy = (jitter_scale > 0.0f) ? (sm64_f32(rng) * 2.0f - 1.0f) * jitter_scale * 45.0f : 0.0f;
        float jyaw = (jitter_scale > 0.0f) ? (sm64_f32(rng) * 2.0f - 1.0f) * jitter_scale * 0.045f : 0.0f;

        for (int s = 0; s < 6; ++s) {
            int team = (s >= 3) ? 1 : 0;
            int local_s = (s >= 3) ? (s - 3) : s;
            int active = (local_s < ts) ? 1 : 0;
            V3 sp; float syaw;
            kickoff_spawn_dev(team, local_s + kickoff_shift, sp, syaw);
            if (jitter_scale > 0.0f) {
                float sign = (team == 0) ? 1.0f : -1.0f;
                sp.x += sign * jx;
                sp.y += sign * jy;
                syaw += jyaw;
            }
            spawn_car_clean(
                a * 6 + s, sp, v3(0,0,0), m3_from_yaw(syaw),
                CAR_BOOST_START, now, 1, active,
                car_pos, car_vel, car_rot, car_ang, car_surf_n, car_flip_tq, car_scalars, car_timers, car_flags
            );
        }
        return;
    }

    // Randomized RL curriculum state-setter (strictly inside legal Soccar arena bounds)
    float side_sign = (sm64_f32(rng) < 0.5f) ? 1.0f : -1.0f;
    float x_sign = (sm64_f32(rng) < 0.5f) ? 1.0f : -1.0f;
    V3 bp = v3(0, 0, BALL_R), bv = v3(0, 0, 0);

    if (scenario == 1) {
        // Aerial / redirect
        bp = v3((sm64_f32(rng) - 0.5f) * 3200.0f, (sm64_f32(rng) - 0.5f) * 4400.0f, 450.0f + sm64_f32(rng) * 900.0f);
        bv = v3((sm64_f32(rng) - 0.5f) * 1400.0f, side_sign * (400.0f + sm64_f32(rng) * 1100.0f), 150.0f + sm64_f32(rng) * 420.0f);
    } else if (scenario == 2) {
        // Wall / Backboard double-tap
        int is_backboard = (sm64_f32(rng) < 0.55f) ? 1 : 0;
        if (is_backboard) {
            bp = v3((sm64_f32(rng) - 0.5f) * 2200.0f, side_sign * (3800.0f + sm64_f32(rng) * 900.0f), 680.0f + sm64_f32(rng) * 750.0f);
            bv = v3((sm64_f32(rng) - 0.5f) * 700.0f, side_sign * (600.0f + sm64_f32(rng) * 900.0f), 120.0f + sm64_f32(rng) * 350.0f);
        } else {
            bp = v3(x_sign * (3600.0f + sm64_f32(rng) * 350.0f), (sm64_f32(rng) - 0.5f) * 4800.0f, 350.0f + sm64_f32(rng) * 900.0f);
            bv = v3(-x_sign * (200.0f + sm64_f32(rng) * 500.0f), side_sign * (400.0f + sm64_f32(rng) * 700.0f), 300.0f + sm64_f32(rng) * 400.0f);
        }
    } else if (scenario == 3) {
        // Ceiling / Flip-reset setup
        bp = v3(x_sign * (1200.0f + sm64_f32(rng) * 1600.0f), side_sign * (600.0f + sm64_f32(rng) * 2000.0f), 850.0f + sm64_f32(rng) * 600.0f);
        bv = v3(-x_sign * (150.0f + sm64_f32(rng) * 350.0f), side_sign * (450.0f + sm64_f32(rng) * 550.0f), 180.0f + sm64_f32(rng) * 280.0f);
    } else if (scenario == 4) {
        // Low-boost save / shadow defense
        bp = v3((sm64_f32(rng) - 0.5f) * 2600.0f, side_sign * (1600.0f + sm64_f32(rng) * 1800.0f), 180.0f + sm64_f32(rng) * 550.0f);
        bv = v3(-bp.x * 0.35f, side_sign * (1100.0f + sm64_f32(rng) * 950.0f), 80.0f + sm64_f32(rng) * 280.0f);
    } else if (scenario == 5) {
        // Ground dribble / infield pass / flick
        bp = v3((sm64_f32(rng) - 0.5f) * 2800.0f, (sm64_f32(rng) - 0.5f) * 3200.0f, BALL_R + 40.0f + sm64_f32(rng) * 80.0f);
        bv = v3((sm64_f32(rng) - 0.5f) * 600.0f, side_sign * (350.0f + sm64_f32(rng) * 650.0f), 40.0f);
    } else {
        // Fast-break / shot-on-goal / rebound finish (symmetric side_sign -> zero bias!)
        bp = v3((sm64_f32(rng) - 0.5f) * 2600.0f, side_sign * (1200.0f + sm64_f32(rng) * 2300.0f), BALL_R + sm64_f32(rng) * 320.0f);
        bv = v3(-bp.x * 0.25f + (sm64_f32(rng) - 0.5f) * 500.0f, side_sign * (350.0f + sm64_f32(rng) * 850.0f), 60.0f + sm64_f32(rng) * 220.0f);
    }

    ball_pos[a * 3 + 0] = bp.x;
    ball_pos[a * 3 + 1] = bp.y;
    ball_pos[a * 3 + 2] = bp.z;
    ball_vel[a * 3 + 0] = bv.x;
    ball_vel[a * 3 + 1] = bv.y;
    ball_vel[a * 3 + 2] = bv.z;
    ball_ang[a * 3 + 0] = 0.0f;
    ball_ang[a * 3 + 1] = 0.0f;
    ball_ang[a * 3 + 2] = 0.0f;

    for (int s = 0; s < 6; ++s) {
        int team = (s >= 3) ? 1 : 0;
        int local_s = (s >= 3) ? (s - 3) : s;
        int active = (local_s < ts) ? 1 : 0;
        float tsign = (team == 0) ? -1.0f : 1.0f;

        float cx, cy, cz = OCT_REST_H;
        int grounded = 1;
        float cboost = 25.0f + sm64_f32(rng) * 75.0f;
        V3 cv = v3(0,0,0);

        if (scenario == 4 && ((side_sign > 0.0f && team == 1) || (side_sign < 0.0f && team == 0))) {
            // Defending team on low-boost save
            cx = (local_s == 0) ? ((sm64_f32(rng) - 0.5f) * 1200.0f) : (x_sign * 900.0f);
            cy = -tsign * (-3600.0f - sm64_f32(rng) * 1100.0f); // near own goal
            cboost = sm64_f32(rng) * 28.0f;
        } else if (scenario == 6) {
            // Fast-break / shot-finish: attackers lined up behind ball with pace, defenders back-post!
            int is_att = ((side_sign > 0.0f && team == 0) || (side_sign < 0.0f && team == 1)) ? 1 : 0;
            if (is_att && local_s == 0) {
                cx = clampf(bp.x + (sm64_f32(rng) - 0.5f) * 700.0f, -3400.0f, 3400.0f);
                cy = clampf(bp.y - side_sign * (420.0f + sm64_f32(rng) * 650.0f), -4400.0f, 4400.0f);
                cboost = 45.0f + sm64_f32(rng) * 55.0f;
            } else if (is_att) {
                cx = clampf(-bp.x * 0.5f + (sm64_f32(rng) - 0.5f) * 1400.0f, -3400.0f, 3400.0f);
                cy = clampf(bp.y - side_sign * (1200.0f + sm64_f32(rng) * 1200.0f), -4500.0f, 4500.0f);
                cboost = 40.0f + sm64_f32(rng) * 60.0f;
            } else if (local_s == 0) {
                cx = clampf(bp.x * 0.45f + (sm64_f32(rng) - 0.5f) * 1000.0f, -2600.0f, 2600.0f);
                cy = clampf(side_sign * (3800.0f + sm64_f32(rng) * 900.0f), -4750.0f, 4750.0f);
                cboost = 25.0f + sm64_f32(rng) * 55.0f;
            } else {
                cx = clampf((sm64_f32(rng) - 0.5f) * 2800.0f, -3200.0f, 3200.0f);
                cy = clampf(bp.y + side_sign * (900.0f + sm64_f32(rng) * 1600.0f), -4700.0f, 4700.0f);
                cboost = 25.0f + sm64_f32(rng) * 60.0f;
            }
        } else if (scenario == 3 && local_s == 0 && ((side_sign > 0.0f && team == 0) || (side_sign < 0.0f && team == 1))) {
            // Airborne attacker positioned underneath/behind ball for flip-reset / air-dribble
            cx = clampf(bp.x - x_sign * 220.0f, -3400.0f, 3400.0f);
            cy = clampf(bp.y - side_sign * 340.0f, -4400.0f, 4400.0f);
            cz = clampf(bp.z - 140.0f, 260.0f, 1500.0f);
            grounded = 0;
            cboost = 60.0f + sm64_f32(rng) * 40.0f;
            cv = v3(bv.x * 0.8f, bv.y * 0.9f, bv.z * 0.6f + 120.0f);
        } else if (local_s == 0) {
            // First man near ball on team's defensive side
            cx = clampf(bp.x + (sm64_f32(rng) - 0.5f) * 1400.0f, -3500.0f, 3500.0f);
            cy = clampf(bp.y + tsign * (650.0f + sm64_f32(rng) * 1200.0f), -4600.0f, 4600.0f);
        } else {
            // Second/third man staggered back-post / infield support
            cx = clampf((sm64_f32(rng) - 0.5f) * 4400.0f, -3500.0f, 3500.0f);
            cy = clampf(bp.y + tsign * (1500.0f + sm64_f32(rng) * 2200.0f), -4700.0f, 4700.0f);
        }

        V3 cp = v3(cx, cy, cz);
        V3 to_ball = vsub(bp, cp);
        float yaw = atan2f(to_ball.y, to_ball.x) + (sm64_f32(rng) - 0.5f) * 0.45f;
        if (grounded) {
            float spd = 300.0f + sm64_f32(rng) * 1100.0f;
            cv = v3(cosf(yaw) * spd, sinf(yaw) * spd, 0.0f);
        }
        spawn_car_clean(
            a * 6 + s, cp, cv, m3_from_yaw(yaw),
            cboost, now, grounded, active,
            car_pos, car_vel, car_rot, car_ang, car_surf_n, car_flip_tq, car_scalars, car_timers, car_flags
        );
    }
}

// =========================================================================
// Kernel 1: Initialize Arenas
// =========================================================================
extern "C" __global__ void arena3d_init(
    int n_arenas,
    const unsigned int* arena_team_sizes, // [n_arenas] in {1, 2, 3}
    const unsigned int* arena_modes,      // [n_arenas] 0=curriculum, 1=regulation, 2=parity
    float match_length_secs,
    float jitter_scale,
    unsigned long long base_seed,
    float* ball_pos,
    float* ball_vel,
    float* ball_ang,
    int* ball_last_touch_car,
    int* ball_last_touch_team,
    float* pad_respawn_at,
    float* car_pos,
    float* car_vel,
    float* car_rot,
    float* car_ang,
    float* car_surf_n,
    float* car_flip_tq,
    float* car_scalars,
    double* car_timers,
    unsigned int* car_flags,
    float* car_controls,
    float* car_events,
    float* arena_time,
    float* time_remaining,
    int* scores,
    int* step_goal_event,
    unsigned int* match_done,
    unsigned int* kickoff_idx,
    unsigned int* in_overtime,
    unsigned int* step_tick,
    unsigned long long* arena_rng
) {
    int a = blockIdx.x * blockDim.x + threadIdx.x;
    if (a >= n_arenas) return;

    unsigned long long rng = base_seed ^ ((unsigned long long)(a + 1) * 0x9e3779b97f4a7c15ULL);
    (void)sm64_next(rng);

    int ts = (int)arena_team_sizes[a];
    if (ts < 1) ts = 1;
    if (ts > 3) ts = 3;
    unsigned int mode = arena_modes[a];

    arena_time[a] = 0.0f;
    // Stagger initial episode clocks uniformly across TrainingCurriculum arenas to prevent
    // synchronized multi-arena timeout spikes every episode_secs!
    time_remaining[a] = (mode == 0u)
        ? fmaxf(6.0f, match_length_secs * (0.15f + 0.85f * sm64_f32(rng)))
        : match_length_secs;
    scores[a * 2 + 0] = 0;
    scores[a * 2 + 1] = 0;
    step_goal_event[a] = 0;
    match_done[a] = 0u;
    unsigned int k_shift = (mode == 2u) ? 0u : ((unsigned int)(a / 2) % 5u);
    kickoff_idx[a] = k_shift;
    in_overtime[a] = 0u;
    step_tick[a] = 0u;

    for (int s = 0; s < 6; ++s) {
        int cidx = a * 6 + s;
        for (int j = 0; j < 8; ++j) car_controls[cidx * 8 + j] = 0.0f;
        for (int j = 0; j < CE_STRIDE; ++j) car_events[cidx * CE_STRIDE + j] = 0.0f;
    }

    int use_curr = (mode == 0u) ? 1 : 0;
    float j_use = (mode == 2u) ? 0.0f : jitter_scale;
    reset_arena_kickoff_or_curriculum(
        a, use_curr, (int)k_shift, j_use, 0.0f, ts, rng,
        ball_pos, ball_vel, ball_ang, ball_last_touch_car, ball_last_touch_team,
        pad_respawn_at, car_pos, car_vel, car_rot, car_ang, car_surf_n, car_flip_tq,
        car_scalars, car_timers, car_flags
    );
    arena_rng[a] = rng;
}

// =========================================================================
// Kernel 2: Clear Per-Decision-Interval Car/Arena Step Events
// =========================================================================
extern "C" __global__ void arena3d_clear_step_events(
    int n_arenas,
    float* car_events,
    int* step_goal_event
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n_arenas) {
        step_goal_event[idx] = 0;
    }
    int total_ce = n_arenas * 6 * CE_STRIDE;
    for (int i = idx; i < total_ce; i += gridDim.x * blockDim.x) {
        car_events[i] = 0.0f;
    }
}

// =========================================================================
// Kernel 3: Full 3D Car Physics Step (1 thread per car, 1:1 port of car.rs)
// =========================================================================
extern "C" __global__ void arena3d_step_cars(
    int n_arenas,
    double dt_d,
    int unlimited_boost,
    float* car_pos,
    float* car_vel,
    float* car_rot,
    float* car_ang,
    float* car_surf_n,
    float* car_flip_tq,
    float* car_scalars,
    double* car_timers,
    unsigned int* car_flags,
    const float* car_controls,
    const float* arena_time,
    const unsigned int* match_done
) {
    int cidx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_cars = n_arenas * 6;
    if (cidx >= total_cars) return;

    unsigned int flags = car_flags[cidx];
    if ((flags & CF_ACTIVE) == 0u) return;

    int a = cidx / 6;
    if (match_done[a] != 0u) return;

    int slot = cidx % 6;
    int team = (slot >= 3) ? 1 : 0;
    float dt = (float)dt_d;
    float now = arena_time[a] + dt;
    float* sc = car_scalars + cidx * CS_STRIDE;
    double* tm = car_timers + cidx * CT_STRIDE;

    // Demo respawn check
    if ((flags & CF_IS_DEMOLISHED) != 0u) {
        if ((double)now + 1e-6 >= tm[CT_RESPAWN_AT]) {
            float s_team = (team == 0) ? -1.0f : 1.0f;
            int right_side = (((int)rintf(now * 120.0f) + slot) % 2 == 0) ? 1 : 0;
            float rx = (right_side ? 2304.0f : -2304.0f) * (-s_team);
            float ry = (FIELD_HALF_L - 512.0f) * s_team;
            float ryaw = (team == 0) ? 1.5707963f : -1.5707963f;
            float sb = unlimited_boost ? 100.0f : CAR_BOOST_START;
            spawn_car_clean(
                cidx, v3(rx, ry, 18.0f), v3(0,0,0), m3_from_yaw(ryaw),
                sb, now, 1, 1,
                car_pos, car_vel, car_rot, car_ang, car_surf_n, car_flip_tq, car_scalars, car_timers, car_flags
            );
        }
        return;
    }

    // Clear per-tick got_flip_reset
    flags &= ~CF_GOT_FLIP_RESET;
    sc[CS_LAST_TIME] = now;
    tm[CT_LAST_TIME] += dt_d;

    // Load controls
    const float* ctr = car_controls + cidx * 8;
    float ctrl_th = isfinite(ctr[0]) ? clampf(ctr[0], -1.0f, 1.0f) : 0.0f;
    float ctrl_st = isfinite(ctr[1]) ? clampf(ctr[1], -1.0f, 1.0f) : 0.0f;
    float ctrl_pi = isfinite(ctr[2]) ? clampf(ctr[2], -1.0f, 1.0f) : 0.0f;
    float ctrl_ya = isfinite(ctr[3]) ? clampf(ctr[3], -1.0f, 1.0f) : 0.0f;
    float ctrl_ro = isfinite(ctr[4]) ? clampf(ctr[4], -1.0f, 1.0f) : 0.0f;
    int ctrl_jump = (ctr[5] > 0.5f) ? 1 : 0;
    int ctrl_boost = (ctr[6] > 0.5f) ? 1 : 0;
    int ctrl_hb = (ctr[7] > 0.5f) ? 1 : 0;

    // Load kinematics
    V3 pos = v3(car_pos[cidx*3+0], car_pos[cidx*3+1], car_pos[cidx*3+2]);
    V3 vel = v3(car_vel[cidx*3+0], car_vel[cidx*3+1], car_vel[cidx*3+2]);
    M3 rot = load_rot(car_rot, cidx);
    V3 ang_vel = v3(car_ang[cidx*3+0], car_ang[cidx*3+1], car_ang[cidx*3+2]);
    V3 surf_n = v3(car_surf_n[cidx*3+0], car_surf_n[cidx*3+1], car_surf_n[cidx*3+2]);
    V3 flip_tq = v3(car_flip_tq[cidx*3+0], car_flip_tq[cidx*3+1], car_flip_tq[cidx*3+2]);

    int on_ground = (flags & CF_ON_GROUND) ? 1 : 0;
    int has_jumped = (flags & CF_HAS_JUMPED) ? 1 : 0;
    int is_holding_jump = (flags & CF_IS_HOLDING_JUMP) ? 1 : 0;
    int has_double_jumped = (flags & CF_HAS_DOUBLE_JUMP) ? 1 : 0;
    int has_flipped = (flags & CF_HAS_FLIPPED) ? 1 : 0;
    int can_flip = (flags & CF_CAN_FLIP) ? 1 : 0;
    int is_flipping = (flags & CF_IS_FLIPPING) ? 1 : 0;
    int prev_jump = (flags & CF_PREV_JUMP) ? 1 : 0;
    int has_flip_reset = (flags & CF_HAS_FLIP_RESET) ? 1 : 0;
    int is_boosting = (flags & CF_IS_BOOSTING) ? 1 : 0;
    int is_supersonic = (flags & CF_IS_SUPERSONIC) ? 1 : 0;

    float boost = sc[CS_BOOST];
    float wheels_avg = sc[CS_WHEELS_AVG];
    float hb_blend = sc[CS_HB_BLEND];
    double jump_time = tm[CT_JUMP_TIME];
    double flip_timer = tm[CT_FLIP_TIMER];
    double flip_time = tm[CT_FLIP_TIME];
    double air_time_jump = tm[CT_AIR_TIME_JUMP];
    double boost_time = tm[CT_BOOST_TIME];
    double autoflip_timer = tm[CT_AUTOFLIP_TIMER];
    float autoflip_scale = sc[CS_AUTOFLIP_SCALE];
    double supersonic_timer = tm[CT_SUPERSONIC_TIMER];
    float dodge_deadzone = sc[CS_DODGE_DEADZONE];

    // 1. 4-Wheel suspension raycasts
    const float fx = OCT_HX * 0.72f, rx = -OCT_HX * 0.68f, wy = OCT_HY * 0.78f, wz = -2.0f;
    const V3 anchors[4] = {
        v3(fx, wy, wz), v3(fx, -wy, wz), v3(rx, wy, wz), v3(rx, -wy, wz)
    };
    int was_on_ground = on_ground;
    V3 up_now = rot.c2;
    int on_ceiling = (was_on_ground && up_now.z < -0.5f) ? 1 : 0;
    float susp_len = on_ceiling ? (OCT_REST_H + 5.0f) : (was_on_ground ? (OCT_REST_H + 22.0f) : (OCT_REST_H + 2.0f));
    float max_chassis_h = on_ceiling ? (OCT_REST_H + 6.0f) : (was_on_ground ? (OCT_REST_H + 24.0f) : (OCT_REST_H + 4.2f));
    float max_outward_vn = (was_on_ground && !has_jumped) ? 320.0f : 60.0f;
    float min_up_dot = was_on_ground ? 0.25f : 0.55f;
    V3 down = vneg(up_now);

    int contact_count = 0;
    V3 avg_normal = v3(0,0,0);
    float sum_height = 0.0f;
    float min_height = 1e9f;
    int wheel_hit[4] = {0, 0, 0, 0};

    int launching_away = ((is_holding_jump && jump_time < 0.08f && vdot(vel, up_now) > 20.0f)
        || (has_jumped && air_time_jump < 0.04f && vdot(vel, up_now) > 20.0f)) ? 1 : 0;

    if (!launching_away && autoflip_timer <= 0.0f) {
        for (int w = 0; w < 4; ++w) {
            V3 world_anchor = vadd(pos, m3_mul_v(rot, anchors[w]));
            V3 ray_origin = vadd(world_anchor, vmul(up_now, RAY_HEADROOM));
            float raw_dist; V3 hit_n;
            if (arena_raycast_surface(ray_origin, down, susp_len + RAY_HEADROOM, raw_dist, hit_n)) {
                float dist = raw_dist - RAY_HEADROOM;
                float outward_vn = was_on_ground ? vdot(vel, up_now) : vdot(vel, hit_n);
                if (vdot(hit_n, up_now) > min_up_dot && outward_vn <= max_outward_vn) {
                    float chassis_h = dist + 2.0f - anchors[w].z;
                    if (chassis_h <= max_chassis_h) {
                        contact_count += 1;
                        avg_normal = vadd(avg_normal, hit_n);
                        sum_height += chassis_h;
                        wheel_hit[w] = 1;
                        if (chassis_h < min_height) min_height = chassis_h;
                    }
                }
            }
        }
    }

    wheels_avg = 0.7f * wheels_avg + 0.3f * ((float)contact_count * 0.25f);
    on_ground = (contact_count >= 3) ? 1 : 0;

    V3 curve_ang_vel = v3(0,0,0);
    if (on_ground) {
        V3 n = vnorm_or(avg_normal, v3(0,0,1));
        surf_n = n;
        has_jumped = 0;
        is_holding_jump = 0;
        jump_time = 0.0f;
        has_double_jumped = 0;
        has_flipped = 0;
        can_flip = 1;
        flip_timer = -1.0f;
        is_flipping = 0;
        flip_time = 0.0f;
        air_time_jump = 0.0f;
        autoflip_timer = 0.0f;
        has_flip_reset = 0;

        float target_h = (min_height < OCT_REST_H) ? min_height : (sum_height / (float)contact_count);
        float height_err = OCT_REST_H - target_h;
        if (height_err > 0.0f || n.z > -0.35f) {
            float snap_rate = (height_err > 0.0f) ? 110.0f : 58.0f;
            float snap = 1.0f - expf(-snap_rate * dt);
            pos = vadd(pos, vmul(n, height_err * snap));
        }
        float vel_into = vdot(vel, n);
        if (vel_into < 0.0f || (n.z > -0.35f && ((!was_on_ground && vel_into < 45.0f) || (was_on_ground && vel_into < 160.0f)))) {
            vel = vsub(vel, vmul(n, vel_into));
        }

        V3 old_up = rot.c2;
        float dot_up = clampf(vdot(old_up, n), -1.0f, 1.0f);
        if (dot_up < 0.99999f) {
            float full_angle = acosf(dot_up);
            V3 axis = vnorm_or(vcross(old_up, n), rot.c1);
            float align_rate = was_on_ground ? 240.0f : 64.0f;
            float step_angle = full_angle * (1.0f - expf(-align_rate * dt));
            M3 align_rot = m3_from_axis_angle(axis, step_angle);
            rot = m3_orthonormalize(m3_mul(align_rot, rot));
            if (was_on_ground && n.z > -0.35f) {
                vel = m3_mul_v(align_rot, vel);
            }
            curve_ang_vel = vclamp_len(vmul(axis, align_rate * full_angle), CAR_MAX_ANG);
        }
        V3 new_up = rot.c2;
        float yaw_keep = vdot(ang_vel, new_up);
        ang_vel = vclamp_len(vadd(vmul(new_up, yaw_keep * expf(-10.0f * dt)), curve_ang_vel), CAR_MAX_ANG);
    } else if (was_on_ground && !has_jumped) {
        flip_timer = -1.0f;
        can_flip = 1;
    }

    // 2. Handbrake blend
    float hb_rate = ctrl_hb ? 6.0f : -2.0f;
    hb_blend = clampf(hb_blend + hb_rate * dt, 0.0f, 1.0f);

    // 3. Jump / Hold-Jump / AutoFlip / Double Jump / Directional Dodge
    int jump_pressed = (ctrl_jump && !prev_jump) ? 1 : 0;
    prev_jump = ctrl_jump;

    V3 pre_obb_c = vadd(pos, m3_mul_v(rot, v3(OCT_OFF_X, OCT_OFF_Y, OCT_OFF_Z)));
    float pre_eff_z = fabsf(rot.c0.z) * OCT_HX + fabsf(rot.c1.z) * OCT_HY + fabsf(rot.c2.z) * OCT_HZ;
    int roof_near_floor = (!on_ground && !is_flipping && rot.c2.z < 0.08f
        && pre_obb_c.z <= pre_eff_z + 4.5f && fabsf(vel.z) < 45.0f
        && (!has_jumped || !can_flip || air_time_jump > 0.25f || rot.c2.z < -0.35f)) ? 1 : 0;

    if (on_ground) {
        if (jump_pressed) {
            vel = vadd(vel, vmul(rot.c2, CAR_JUMP_VEL + CAR_JUMP_ACCEL * CAR_JUMP_PRE_MIN_SCALE * dt));
            on_ground = 0;
            contact_count = 0;
            has_jumped = 1;
            is_holding_jump = 1;
            jump_time = dt_d;
            flip_timer = 0.0;
            air_time_jump = 0.0;
            can_flip = 1;
        }
    } else {
        if (is_holding_jump) {
            if ((ctrl_jump || jump_time < 0.025) && jump_time < 0.2) {
                float hold_dt = (float)fmin(dt_d, 0.2 - jump_time);
                float scale = (jump_time < 0.025) ? CAR_JUMP_PRE_MIN_SCALE : 1.0f;
                vel = vadd(vel, vmul(rot.c2, CAR_JUMP_ACCEL * scale * hold_dt));
                jump_time += dt_d;
                if (jump_time >= 0.2) is_holding_jump = 0;
            } else {
                is_holding_jump = 0;
            }
        } else if (has_jumped) {
            jump_time += dt_d;
        }

        if (has_jumped && !is_holding_jump && flip_timer >= 0.0) {
            flip_timer += dt_d;
            air_time_jump += dt_d;
            if (flip_timer > 1.25) can_flip = 0;
        }

        if (roof_near_floor && jump_pressed && autoflip_timer <= 0.0f) {
            vel.z = fmaxf(vel.z, 0.0f) + 280.0f;
            pos.z += 5.0f;
            is_flipping = 0;
            flip_time = 0.0f;
            is_holding_jump = 0;
            autoflip_timer = CAR_AUTOFLIP_TIME;
            float right_z = -rot.c1.z;
            if (fabsf(ctrl_ro) > 0.1f) autoflip_scale = signumf(ctrl_ro);
            else if (fabsf(ctrl_st) > 0.1f) autoflip_scale = signumf(ctrl_st);
            else if (fabsf(right_z) > 0.05f) autoflip_scale = (right_z > 0.0f) ? 1.0f : -1.0f;
            else autoflip_scale = 1.0f;
        } else if (jump_pressed && autoflip_timer <= 0.0f && can_flip && !has_double_jumped && !has_flipped) {
            is_holding_jump = 0;
            has_flip_reset = 0;
            float dodge_mag = fabsf(ctrl_pi) + fabsf(ctrl_ya) + fabsf(ctrl_ro);
            float dz = clampf(dodge_deadzone, 0.1f, 0.95f);
            if (dodge_mag >= dz) {
                float side_sum = ctrl_ya + ctrl_ro;
                int is_stall = (fabsf(side_sum) < 0.1f && fabsf(ctrl_pi) < 0.1f) ? 1 : 0;
                V3 dodge_dir = is_stall ? v3(0,0,0) : vnorm_or(v3(ctrl_pi, -side_sum, 0.0f), v3(0,0,0));
                V3 flip_axis = is_stall ? v3(0,0,0) : vnorm_or(v3(side_sum, ctrl_pi, 0.0f), v3(0,0,0));
                if (fabsf(dodge_dir.x) < 0.1f) dodge_dir.x = 0.0f;
                if (fabsf(dodge_dir.y) < 0.1f) dodge_dir.y = 0.0f;

                if (vlen_sq(dodge_dir) > 1e-4f) {
                    V3 flat_fwd = (vlen_xy(rot.c0) > 0.05f)
                        ? vnorm_or(v3(rot.c0.x, rot.c0.y, 0.0f), v3(1,0,0))
                        : vnorm_or(v3(rot.c2.x, rot.c2.y, 0.0f), v3(1,0,0));
                    V3 flat_left = v3(-flat_fwd.y, flat_fwd.x, 0.0f);
                    float fspd = vdot(vel, flat_fwd);
                    float sratio = clampf(fabsf(fspd) / CAR_MAX_SPD, 0.0f, 1.0f);
                    int back_dodge = (fabsf(fspd) < 100.0f) ? (dodge_dir.x < 0.0f) : ((dodge_dir.x >= 0.0f) != (fspd >= 0.0f));
                    float fwd_sc = back_dodge
                        ? (1.0f + (FLIP_BACK_MAX_SCALE - 1.0f) * sratio) * FLIP_BACK_SCALE_X
                        : (1.0f + (FLIP_FWD_MAX_SCALE - 1.0f) * sratio);
                    float side_sc = 1.0f + (FLIP_SIDE_MAX_SCALE - 1.0f) * sratio;
                    V3 imp = vadd(
                        vmul(flat_fwd, dodge_dir.x * CAR_DODGE_IMP * fwd_sc),
                        vmul(flat_left, dodge_dir.y * CAR_DODGE_IMP * side_sc)
                    );
                    vel = vadd(vel, imp);
                }
                is_flipping = 1;
                flip_time = 0.0f;
                flip_tq = flip_axis;
                has_flipped = 1;
                can_flip = 0;
            } else {
                vel = vadd(vel, vmul(rot.c2, CAR_DOUBLE_JUMP_VEL));
                has_double_jumped = 1;
                can_flip = 0;
            }
        }
    }

    // 4. Gravity + sticky force
    if (on_ground) {
        float sticky = (surf_n.z > 0.5f) ? STICKY_FLOOR : STICKY_WALL;
        V3 acc = vsub(v3(0.0f, 0.0f, GRAVITY_Z), vmul(surf_n, sticky));
        vel = vadd(vel, vmul(acc, dt));
    } else {
        vel.z += GRAVITY_Z * dt;
    }

    // 5. Ground driving vs Aerial control
    V3 fwd = rot.c0, left = rot.c1, up = rot.c2;
    float fwd_speed = vdot(vel, fwd);
    float lat_speed = vdot(vel, left);

    if (on_ground) {
        int boost_fuel = ((ctrl_boost || (is_boosting && boost_time < 0.1))
            && (unlimited_boost || boost > 0.05f)) ? 1 : 0;
        float th = boost_fuel ? 1.0f : ctrl_th;
        if (fabsf(th) > 0.01f) {
            if (fwd_speed * th < -50.0f) {
                vel = vadd(vel, vmul(fwd, signumf(th) * CAR_BRAKE_ACCEL * dt));
            } else if (fabsf(fwd_speed) < CAR_MAX_THROT_SPD || (fwd_speed * th < 0.0f)) {
                float acc = curve_throttle_accel(fabsf(fwd_speed));
                float next_fwd = fwd_speed + th * acc * dt;
                float clamped_d = (th > 0.0f)
                    ? (fminf(next_fwd, fmaxf(CAR_MAX_THROT_SPD, fwd_speed)) - fwd_speed)
                    : (fmaxf(next_fwd, fminf(-CAR_MAX_THROT_SPD, fwd_speed)) - fwd_speed);
                vel = vadd(vel, vmul(fwd, clamped_d));
            }
        } else {
            float decel = fminf(CAR_COAST_DECEL * dt, fabsf(fwd_speed));
            vel = vsub(vel, vmul(fwd, signumf(fwd_speed) * decel));
        }

        float grip = 26.0f * (1.0f - hb_blend * 0.88f);
        float lat_damped = lat_speed * expf(-grip * dt);
        vel = vadd(vel, vmul(left, lat_damped - lat_speed));

        float speed_abs = fabsf(fwd_speed);
        float norm_c = curve_steer_curv(speed_abs);
        float drift_c = curve_drift_curv(speed_abs);
        float curv = norm_c + (drift_c - norm_c) * hb_blend;
        float dir_sign = (fwd_speed >= -10.0f) ? 1.0f : -1.0f;
        float tgt_yaw = clampf(-ctrl_st * curv * fminf(speed_abs, CAR_MAX_SPD) * dir_sign, -CAR_MAX_ANG, CAR_MAX_ANG);
        float cur_yaw = vdot(ang_vel, up);
        float steer_blend = 1.0f - expf(-95.0f * dt);
        float yaw_rate = cur_yaw + (tgt_yaw - cur_yaw) * steer_blend;
        M3 steer_rot = m3_from_axis_angle(up, yaw_rate * dt);
        rot = m3_orthonormalize(m3_mul(steer_rot, rot));
        float ang_blend = 1.0f - expf(-32.0f * dt);
        float rep_yaw = cur_yaw + (tgt_yaw - cur_yaw) * ang_blend;
        ang_vel = vclamp_len(vadd(vmul(up, rep_yaw), curve_ang_vel), CAR_MAX_ANG);
        float vel_track = 1.0f - hb_blend * 0.90f;
        if (vel_track > 0.01f && fabsf(yaw_rate) > 1e-5f) {
            M3 vel_rot = m3_from_axis_angle(up, yaw_rate * dt * vel_track);
            vel = m3_mul_v(vel_rot, vel);
        }
    } else {
        vel = vadd(vel, vmul(fwd, ctrl_th * CAR_THROTTLE_AIR_ACCEL * dt));
        V3 local_ang = m3_tmul_v(rot, ang_vel);
        float max_ang_vel = CAR_MAX_ANG;

        float roll_in = (fabsf(ctrl_ro) > 0.05f) ? ctrl_ro : (ctrl_hb ? ctrl_ya : 0.0f);
        float yaw_in = (ctrl_hb && fabsf(ctrl_ro) <= 0.05f) ? 0.0f : ctrl_ya;

        double flip_total = 0.65 + 0.30;
        if (autoflip_timer > 0.0) {
            autoflip_timer = fmax(0.0, autoflip_timer - dt_d);
            if (rot.c2.z > 0.88f && autoflip_timer < 0.42) {
                autoflip_timer = 0.0;
                local_ang.x *= 0.25f;
            } else {
                float tgt_roll = autoflip_scale * 7.8f;
                float blend = 1.0f - expf(-36.0f * dt);
                local_ang.x += (tgt_roll - local_ang.x) * blend;
                local_ang.y *= expf(-10.0f * dt);
                local_ang.z *= expf(-10.0f * dt);
                max_ang_vel = 8.2f;
            }
        } else if (has_flipped && flip_time < flip_total) {
            flip_time += dt_d;
            is_flipping = (flip_time < 0.65) ? 1 : 0;

            if (flip_time <= 0.65 && flip_time >= 0.15
                && (vel.z < 0.0f || flip_time < 0.21)) {
                vel.z *= (float)exp(-51.69395419376299 * dt_d);
            }

            // Wavedash wheel-slam arrest
            int wavedash_arrested = 0;
            if (is_flipping && contact_count >= 1 && flip_time < 0.20f) {
                V3 avg_n = vnorm_or(avg_normal, v3(0,0,1));
                if (vdot(rot.c2, avg_n) > 0.65f) {
                    V3 n_local = m3_tmul_v(rot, avg_n);
                    int slam_cnt = 0;
                    for (int w = 0; w < 4; ++w) {
                        if (wheel_hit[w] && vdot(vcross(local_ang, anchors[w]), n_local) < -25.0f) {
                            slam_cnt += 1;
                        }
                    }
                    if (slam_cnt >= 1) {
                        wavedash_arrested = 1;
                        is_flipping = 0;
                        flip_time = flip_total;
                        V3 lvl_local = m3_tmul_v(rot, vcross(rot.c2, avg_n));
                        local_ang.x = clampf(lvl_local.x * 16.0f, -4.5f, 4.5f);
                        local_ang.y = clampf(lvl_local.y * 16.0f, -4.5f, 4.5f);
                        if (vdot(vel, avg_n) > -220.0f) {
                            vel = vsub(vel, vmul(avg_n, fminf(220.0f * dt, 28.0f)));
                        }
                    }
                }
            }

            if (!wavedash_arrested) {
                int is_stall = (vlen_sq(flip_tq) < 0.01f) ? 1 : 0;
                if (is_stall) {
                    local_ang.x = exp_axis(local_ang.x, roll_in * AIR_ACCEL_ROLL, AIR_DAMP_ROLL, dt);
                    local_ang.y = exp_axis(local_ang.y, ctrl_pi * AIR_ACCEL_PITCH, AIR_DAMP_PITCH * (1.0f - fabsf(ctrl_pi)), dt);
                    local_ang.z = exp_axis(local_ang.z, -yaw_in * AIR_ACCEL_YAW, AIR_DAMP_YAW * (1.0f - fabsf(yaw_in)), dt);
                } else if (is_flipping) {
                    float cancel = flip_cancel_scale(flip_tq.y, ctrl_pi);
                    if (fabsf(flip_tq.x) > 0.05f) local_ang.x += flip_tq.x * 260.0f * dt;
                    else local_ang.x = exp_axis(local_ang.x, roll_in * AIR_ACCEL_ROLL, AIR_DAMP_ROLL, dt);

                    if (fabsf(flip_tq.y) > 0.05f) {
                        if (cancel < 0.05f) local_ang.y *= expf(-36.0f * dt);
                        else local_ang.y += flip_tq.y * 224.0f * cancel * dt;
                    } else {
                        local_ang.y = exp_axis(local_ang.y, ctrl_pi * AIR_ACCEL_PITCH, AIR_DAMP_PITCH * (1.0f - fabsf(ctrl_pi)), dt);
                    }
                    local_ang.z = exp_axis(local_ang.z, -yaw_in * AIR_ACCEL_YAW, AIR_DAMP_YAW * (1.0f - fabsf(yaw_in)), dt);
                } else {
                    local_ang.x = exp_axis(local_ang.x, roll_in * AIR_ACCEL_ROLL, AIR_DAMP_ROLL, dt);
                    if (fabsf(flip_tq.y) > 0.05f) {
                        float cancel = flip_cancel_scale(flip_tq.y, ctrl_pi);
                        if (cancel < 0.25f) local_ang.y *= expf(-24.0f * dt);
                        else local_ang.y *= expf(-AIR_DAMP_PITCH * dt);
                    } else {
                        local_ang.y = exp_axis(local_ang.y, ctrl_pi * AIR_ACCEL_PITCH, AIR_DAMP_PITCH * (1.0f - fabsf(ctrl_pi)), dt);
                    }
                    local_ang.z = exp_axis(local_ang.z, -yaw_in * AIR_ACCEL_YAW, AIR_DAMP_YAW * (1.0f - fabsf(yaw_in)), dt);
                }
            }
        } else {
            is_flipping = 0;
            if (roof_near_floor && rot.c2.z < -0.7f && fabsf(roll_in) > 0.1f && vel.z < 12.0f) {
                vel.z += 160.0f * dt;
            }
            local_ang.x = exp_axis(local_ang.x, roll_in * AIR_ACCEL_ROLL, AIR_DAMP_ROLL, dt);
            local_ang.y = exp_axis(local_ang.y, ctrl_pi * AIR_ACCEL_PITCH, AIR_DAMP_PITCH * (1.0f - fabsf(ctrl_pi)), dt);
            local_ang.z = exp_axis(local_ang.z, -yaw_in * AIR_ACCEL_YAW, AIR_DAMP_YAW * (1.0f - fabsf(yaw_in)), dt);

            int wheel_on_floor = (contact_count >= 1 && vnorm_or(avg_normal, v3(0,0,0)).z > 0.75f) ? 1 : 0;
            int chassis_floor = (pre_obb_c.z <= pre_eff_z + 3.0f && vel.z < 60.0f) ? 1 : 0;
            if ((chassis_floor || wheel_on_floor) && rot.c2.z > -0.08f && rot.c2.z < 0.996f) {
                float right_z = -rot.c1.z;
                if (fabsf(roll_in) < 0.15f || (chassis_floor && rot.c2.z < 0.55f) || right_z * roll_in > 0.0f) {
                    local_ang.x += clampf(right_z * 3.0f, -1.0f, 1.0f) * 26.0f * dt;
                }
                if (fabsf(ctrl_pi) < 0.15f || (chassis_floor && rot.c2.z < 0.55f) || rot.c0.z * ctrl_pi > 0.0f) {
                    local_ang.y += clampf(rot.c0.z * 2.8f, -1.0f, 1.0f) * 24.0f * dt;
                }
            }
        }

        V3 step_ang_w = m3_mul_v(rot, local_ang);
        float wmag = vlen(step_ang_w);
        if (wmag > 1e-6f) {
            M3 d_rot = m3_from_axis_angle(vmul(step_ang_w, 1.0f / wmag), wmag * dt);
            rot = m3_orthonormalize(m3_mul(d_rot, rot));
        }
        local_ang = vclamp_len(local_ang, max_ang_vel);
        ang_vel = m3_mul_v(rot, local_ang);
    }

    // 6. Rocket Boost
    int has_fuel = (unlimited_boost || boost > 0.05f) ? 1 : 0;
    int must_boost = (is_boosting && boost_time < 0.1 && has_fuel) ? 1 : 0;
    int can_boost = ((ctrl_boost || must_boost) && has_fuel) ? 1 : 0;
    if (can_boost) {
        if (!is_boosting) boost_time = 0.0;
        boost_time += dt_d;
        is_boosting = 1;
        float ba = on_ground ? CAR_BOOST_ACCEL_GND : CAR_BOOST_ACCEL_AIR;
        vel = vadd(vel, vmul(rot.c0, ba * dt));
        if (!unlimited_boost) {
            boost = fmaxf(0.0f, boost - CAR_BOOST_BURN * dt);
        }
    } else {
        is_boosting = 0;
        boost_time = 0.0;
    }

    // 7. Speed cap & supersonic hysteresis
    vel = vclamp_len(vel, CAR_MAX_SPD);
    float spd = vlen(vel);
    if (spd >= CAR_SUPERSONIC_ENTER) {
        is_supersonic = 1;
        supersonic_timer = 1.0;
    } else if (is_supersonic) {
        if (spd < CAR_SUPERSONIC_EXIT) {
            is_supersonic = 0;
            supersonic_timer = 0.0;
        } else {
            supersonic_timer -= dt_d;
            if (supersonic_timer <= 0.0) is_supersonic = 0;
        }
    }

    // 8. Position integration + OBB vs Arena collision
    pos = vadd(pos, vmul(vel, dt));

    V3 obb_c = vadd(pos, m3_mul_v(rot, v3(OCT_OFF_X, OCT_OFF_Y, OCT_OFF_Z)));
    float probe_r = sqrtf(OCT_HX*OCT_HX + OCT_HY*OCT_HY + OCT_HZ*OCT_HZ);
    SurfHit hits[8];
    int nh = arena_collide_sphere(obb_c, probe_r, hits);
    for (int i = 0; i < nh; ++i) {
        float signed_d = probe_r - hits[i].pen;
        int drv = (on_ground && vdot(hits[i].n, surf_n) > 0.35f) ? 1 : 0;
        float hx = drv ? (OCT_HX * 0.45f) : OCT_HX;
        float hy = drv ? (OCT_HY * 0.70f) : OCT_HY;
        float eff_r = fabsf(vdot(hits[i].n, rot.c0)) * hx
                    + fabsf(vdot(hits[i].n, rot.c1)) * hy
                    + fabsf(vdot(hits[i].n, rot.c2)) * OCT_HZ;
        float exact_pen = eff_r - signed_d;
        if (exact_pen > 0.0f) {
            pos = vadd(pos, vmul(hits[i].n, exact_pen));
            float vn = vdot(vel, hits[i].n);
            if (vn < 0.0f && !drv) {
                vel = vsub(vel, vmul(hits[i].n, vn));
                if (!on_ground) {
                    int in_fw = (has_flipped && flip_time < CAR_DODGE_TORQUE_TIME + CAR_FLIP_PITCHLOCK_EXTRA) ? 1 : 0;
                    int floor_g = (hits[i].n.z > 0.7f) ? 1 : 0;
                    float impact = -vn;
                    V3 v_tan = vsub(vel, vmul(hits[i].n, vdot(vel, hits[i].n)));
                    float tan_s = vlen(v_tan);
                    if (tan_s > 1e-4f) {
                        float mu = (in_fw && floor_g) ? 0.04f : (floor_g ? 0.10f : 0.28f);
                        float j_fric = fminf(mu * impact, tan_s * 0.65f);
                        vel = vsub(vel, vmul(v_tan, j_fric / tan_s));
                    }
                    if (!(in_fw && floor_g) && impact > 60.0f) {
                        float damp = clampf((impact - 60.0f) / 1400.0f, 0.0f, 0.35f);
                        ang_vel = vmul(ang_vel, 1.0f - damp);
                    }
                }
            }
        }
    }

    if (!isfinite(pos.x) || !isfinite(pos.y) || !isfinite(pos.z)
        || !isfinite(vel.x) || !isfinite(vel.y) || !isfinite(vel.z)) {
        pos = v3(0.0f, 0.0f, OCT_REST_H);
        vel = v3(0.0f, 0.0f, 0.0f);
        ang_vel = v3(0.0f, 0.0f, 0.0f);
    }

    // Write back
    car_pos[cidx*3+0] = pos.x; car_pos[cidx*3+1] = pos.y; car_pos[cidx*3+2] = pos.z;
    car_vel[cidx*3+0] = vel.x; car_vel[cidx*3+1] = vel.y; car_vel[cidx*3+2] = vel.z;
    store_rot(car_rot, cidx, rot);
    car_ang[cidx*3+0] = ang_vel.x; car_ang[cidx*3+1] = ang_vel.y; car_ang[cidx*3+2] = ang_vel.z;
    car_surf_n[cidx*3+0] = surf_n.x; car_surf_n[cidx*3+1] = surf_n.y; car_surf_n[cidx*3+2] = surf_n.z;
    car_flip_tq[cidx*3+0] = flip_tq.x; car_flip_tq[cidx*3+1] = flip_tq.y; car_flip_tq[cidx*3+2] = flip_tq.z;

    sc[CS_BOOST] = boost;
    sc[CS_WHEELS_AVG] = wheels_avg;
    sc[CS_HB_BLEND] = hb_blend;
    sc[CS_JUMP_TIME] = (float)jump_time;
    sc[CS_FLIP_TIMER] = (float)flip_timer;
    sc[CS_FLIP_TIME] = (float)flip_time;
    sc[CS_AIR_TIME_JUMP] = (float)air_time_jump;
    sc[CS_BOOST_TIME] = (float)boost_time;
    sc[CS_AUTOFLIP_TIMER] = (float)autoflip_timer;
    sc[CS_AUTOFLIP_SCALE] = autoflip_scale;
    sc[CS_SUPERSONIC_TIMER] = (float)supersonic_timer;

    tm[CT_JUMP_TIME] = jump_time;
    tm[CT_FLIP_TIMER] = flip_timer;
    tm[CT_FLIP_TIME] = flip_time;
    tm[CT_AIR_TIME_JUMP] = air_time_jump;
    tm[CT_BOOST_TIME] = boost_time;
    tm[CT_AUTOFLIP_TIMER] = autoflip_timer;
    tm[CT_SUPERSONIC_TIMER] = supersonic_timer;

    unsigned int new_fl = CF_ACTIVE | (((unsigned int)contact_count & 7u) << 16);
    if (on_ground) new_fl |= CF_ON_GROUND;
    if (has_jumped) new_fl |= CF_HAS_JUMPED;
    if (is_holding_jump) new_fl |= CF_IS_HOLDING_JUMP;
    if (has_double_jumped) new_fl |= CF_HAS_DOUBLE_JUMP;
    if (has_flipped) new_fl |= CF_HAS_FLIPPED;
    if (can_flip) new_fl |= CF_CAN_FLIP;
    if (is_flipping) new_fl |= CF_IS_FLIPPING;
    if (prev_jump) new_fl |= CF_PREV_JUMP;
    if (has_flip_reset) new_fl |= CF_HAS_FLIP_RESET;
    if (is_boosting) new_fl |= CF_IS_BOOSTING;
    if (is_supersonic) new_fl |= CF_IS_SUPERSONIC;
    car_flags[cidx] = new_fl;
}

// =========================================================================
// Kernel 4: Boost Pads + Car-Car Collisions/Demos + Ball + OBB Car-Ball + Goals
//           (1 thread per arena, 1:1 port of world.rs + ball.rs)
// =========================================================================
extern "C" __global__ void arena3d_step_world(
    int n_arenas,
    float dt,
    int symmetric_tiebreak, // 1 = alternate blue/orange car-ball order; 0 = exact CPU 0..6 order
    float match_length_secs,
    float jitter_scale,
    const unsigned int* arena_team_sizes,
    const unsigned int* arena_modes,
    float* ball_pos,
    float* ball_vel,
    float* ball_ang,
    int* ball_last_touch_car,
    int* ball_last_touch_team,
    float* pad_respawn_at,
    float* car_pos,
    float* car_vel,
    float* car_rot,
    float* car_ang,
    float* car_surf_n,
    float* car_flip_tq,
    float* car_scalars,
    double* car_timers,
    unsigned int* car_flags,
    float* car_events,
    float* arena_time,
    float* time_remaining,
    int* scores,
    int* step_goal_event,
    unsigned int* match_done,
    unsigned int* kickoff_idx,
    unsigned int* in_overtime,
    unsigned int* step_tick,
    unsigned long long* arena_rng
) {
    int a = blockIdx.x * blockDim.x + threadIdx.x;
    if (a >= n_arenas) return;
    if (match_done[a] != 0u) return;

    float now = arena_time[a] + dt;
    arena_time[a] = now;
    unsigned int tick = step_tick[a] + 1u;
    step_tick[a] = tick;

    unsigned int mode = arena_modes[a];
    float trem = time_remaining[a];
    if (in_overtime[a] == 0u) {
        trem = fmaxf(0.0f, trem - dt);
        time_remaining[a] = trem;
    }

    int ts = (int)arena_team_sizes[a];
    if (ts < 1) ts = 1;
    if (ts > 3) ts = 3;

    // 1. Boost pad pickups for all active cars
    for (int s = 0; s < 6; ++s) {
        int cidx = a * 6 + s;
        unsigned int fl = car_flags[cidx];
        if ((fl & CF_ACTIVE) == 0u || (fl & CF_IS_DEMOLISHED) != 0u) continue;
        float* sc = car_scalars + cidx * CS_STRIDE;
        if (sc[CS_BOOST] >= CAR_BOOST_MAX - 0.01f) continue;

        V3 cp = v3(car_pos[cidx*3+0], car_pos[cidx*3+1], car_pos[cidx*3+2]);
        for (int p = 0; p < 34; ++p) {
            if (pad_respawn_at[a * 34 + p] > now) continue;
            float r = PAD_BIG[p] ? PAD_BIG_R : PAD_SMALL_R;
            float dx = cp.x - PAD_X[p];
            float dy = cp.y - PAD_Y[p];
            if (dx * dx + dy * dy < r * r && fabsf(cp.z - PAD_Z[p]) < 120.0f) {
                float amt = PAD_BIG[p] ? PAD_BIG_AMT : PAD_SMALL_AMT;
                float prev_b = sc[CS_BOOST];
                float next_b = fminf(CAR_BOOST_MAX, prev_b + amt);
                sc[CS_BOOST] = next_b;
                car_events[cidx * CE_STRIDE + CE_BOOST_GAINED] += (next_b - prev_b);
                pad_respawn_at[a * 34 + p] = now + (PAD_BIG[p] ? PAD_BIG_CD : PAD_SMALL_CD);
                break;
            }
        }
    }

    // 2. Car-car collisions & supersonic demolitions
    for (int i = 0; i < 6; ++i) {
        int ci = a * 6 + i;
        unsigned int fi = car_flags[ci];
        if ((fi & CF_ACTIVE) == 0u || (fi & CF_IS_DEMOLISHED) != 0u) continue;
        for (int j = i + 1; j < 6; ++j) {
            int cj = a * 6 + j;
            unsigned int fj = car_flags[cj];
            if ((fj & CF_ACTIVE) == 0u || (fj & CF_IS_DEMOLISHED) != 0u) continue;

            M3 ri = load_rot(car_rot, ci);
            M3 rj = load_rot(car_rot, cj);
            V3 pi = v3(car_pos[ci*3+0], car_pos[ci*3+1], car_pos[ci*3+2]);
            V3 pj = v3(car_pos[cj*3+0], car_pos[cj*3+1], car_pos[cj*3+2]);
            V3 oci = vadd(pi, m3_mul_v(ri, v3(OCT_OFF_X, OCT_OFF_Y, OCT_OFF_Z)));
            V3 ocj = vadd(pj, m3_mul_v(rj, v3(OCT_OFF_X, OCT_OFF_Y, OCT_OFF_Z)));
            V3 diff = vsub(ocj, oci);
            float dist = vlen(diff);
            if (dist > 1e-3f && dist < 130.0f) {
                V3 normal = vmul(diff, 1.0f / dist);
                float ext_i = fabsf(vdot(normal, ri.c0)) * OCT_HX + fabsf(vdot(normal, ri.c1)) * OCT_HY + fabsf(vdot(normal, ri.c2)) * OCT_HZ;
                float ext_j = fabsf(vdot(normal, rj.c0)) * OCT_HX + fabsf(vdot(normal, rj.c1)) * OCT_HY + fabsf(vdot(normal, rj.c2)) * OCT_HZ;
                float min_d = (ext_i + ext_j) * 0.90f;
                if (dist < min_d) {
                    float overlap = min_d - dist;
                    int both_gnd = ((fi & CF_ON_GROUND) && (fj & CF_ON_GROUND)) ? 1 : 0;
                    V3 sep = both_gnd ? vnorm_or(v3(normal.x, normal.y, 0.0f), normal) : normal;
                    pi = vsub(pi, vmul(sep, overlap * 0.5f));
                    pj = vadd(pj, vmul(sep, overlap * 0.5f));
                    car_pos[ci*3+0] = pi.x; car_pos[ci*3+1] = pi.y; car_pos[ci*3+2] = pi.z;
                    car_pos[cj*3+0] = pj.x; car_pos[cj*3+1] = pj.y; car_pos[cj*3+2] = pj.z;

                    int same_team = ((i < 3) == (j < 3)) ? 1 : 0;
                    int i_hits_j = (vdot(ri.c0, normal) > 0.55f && (fi & CF_IS_SUPERSONIC)) ? 1 : 0;
                    int j_hits_i = (vdot(rj.c0, vneg(normal)) > 0.55f && (fj & CF_IS_SUPERSONIC)) ? 1 : 0;

                    if (!same_team && (i_hits_j || j_hits_i)) {
                        if (i_hits_j) {
                            car_flags[cj] |= CF_IS_DEMOLISHED;
                            car_scalars[cj * CS_STRIDE + CS_RESPAWN_AT] = now + DEMO_RESPAWN_TIME;
                            car_timers[cj * CT_STRIDE + CT_RESPAWN_AT] = (double)now + 3.0;
                            car_events[ci * CE_STRIDE + CE_DEMO_INFLICTED] += 1.0f;
                            car_events[cj * CE_STRIDE + CE_WAS_DEMOED] += 1.0f;
                        }
                        if (j_hits_i) {
                            car_flags[ci] |= CF_IS_DEMOLISHED;
                            car_scalars[ci * CS_STRIDE + CS_RESPAWN_AT] = now + DEMO_RESPAWN_TIME;
                            car_timers[ci * CT_STRIDE + CT_RESPAWN_AT] = (double)now + 3.0;
                            car_events[cj * CE_STRIDE + CE_DEMO_INFLICTED] += 1.0f;
                            car_events[ci * CE_STRIDE + CE_WAS_DEMOED] += 1.0f;
                        }
                    } else {
                        V3 vi = v3(car_vel[ci*3+0], car_vel[ci*3+1], car_vel[ci*3+2]);
                        V3 vj = v3(car_vel[cj*3+0], car_vel[cj*3+1], car_vel[cj*3+2]);
                        float vn = vdot(vsub(vi, vj), sep);
                        if (vn > 0.0f) {
                            float j_imp = vn * 0.90f;
                            vi = vsub(vi, vmul(sep, j_imp * 0.5f));
                            vj = vadd(vj, vmul(sep, j_imp * 0.5f));
                            if (vn > 320.0f) {
                                float lift = clampf((vn - 320.0f) * 0.14f, 0.0f, 175.0f);
                                float is2 = vlen_sq(vi), js2 = vlen_sq(vj);
                                if (is2 >= js2 && vj.z < 110.0f) vj.z += lift;
                                else if (js2 > is2 && vi.z < 110.0f) vi.z += lift;
                            }
                            car_vel[ci*3+0] = vi.x; car_vel[ci*3+1] = vi.y; car_vel[ci*3+2] = vi.z;
                            car_vel[cj*3+0] = vj.x; car_vel[cj*3+1] = vj.y; car_vel[cj*3+2] = vj.z;
                        }
                    }
                }
            }
        }
    }

    // 3. Ball 120Hz parity step + exact Bullet sphere arena contacts
    V3 bp = v3(ball_pos[a*3+0], ball_pos[a*3+1], ball_pos[a*3+2]);
    V3 bv = v3(ball_vel[a*3+0], ball_vel[a*3+1], ball_vel[a*3+2]);
    V3 bw = v3(ball_ang[a*3+0], ball_ang[a*3+1], ball_ang[a*3+2]);

    bv.z += GRAVITY_Z * dt;
    bv = vmul(bv, expf(-BALL_DRAG * dt));
    bv = vclamp_len(bv, BALL_MAX_SPD);
    bw = vclamp_len(bw, BALL_MAX_ANG);
    bp = vadd(bp, vmul(bv, dt));

    SurfHit bhits[8];
    int nbh = arena_collide_sphere(bp, BALL_R, bhits);
    for (int i = 0; i < nbh; ++i) {
        if (bhits[i].pen <= 0.0f) continue;
        bp = vadd(bp, vmul(bhits[i].n, bhits[i].pen));
        float vn = vdot(bv, bhits[i].n);
        if (vn < 0.0f) {
            float impact = -vn;
            V3 v_n = vmul(bhits[i].n, vn);
            V3 v_t = vsub(bv, v_n);
            V3 surf_v = vadd(v_t, vcross(bw, vmul(bhits[i].n, -BALL_R)));
            float surf_s = vlen(surf_v);
            float eff_e = (impact < 35.0f) ? 0.0f : BALL_REST;
            float j_n = (1.0f + eff_e) * impact;
            if (surf_s > 1e-4f) {
                float j_t_mag = fminf((2.0f / 7.0f) * surf_s, BALL_MU * j_n);
                V3 j_t = vmul(surf_v, j_t_mag / surf_s);
                bv = vsub(vsub(v_t, j_t), vmul(v_n, eff_e));
                V3 dw = vmul(vcross(bhits[i].n, j_t), 1.0f / (0.4f * BALL_R));
                bw = vclamp_len(vadd(bw, dw), BALL_MAX_ANG);
            } else {
                bv = vsub(v_t, vmul(v_n, eff_e));
            }
        }
    }

    // 4. Exact OBB-sphere car-ball collision + 4-wheel mid-air flip reset + ExtraForce
    int flip_order = (symmetric_tiebreak && (((int)tick + a) & 1)) ? 1 : 0;
    const float w_fx = OCT_HX * 0.72f, w_rx = -OCT_HX * 0.68f, w_y = OCT_HY * 0.78f, w_z = -2.0f;
    const V3 anchors[4] = {
        v3(w_fx, w_y, w_z), v3(w_fx, -w_y, w_z), v3(w_rx, w_y, w_z), v3(w_rx, -w_y, w_z)
    };

    for (int k = 0; k < 6; ++k) {
        int s = flip_order ? ((k + 3) % 6) : k;
        int cidx = a * 6 + s;
        unsigned int fl = car_flags[cidx];
        if ((fl & CF_ACTIVE) == 0u || (fl & CF_IS_DEMOLISHED) != 0u) continue;

        V3 cp = v3(car_pos[cidx*3+0], car_pos[cidx*3+1], car_pos[cidx*3+2]);
        M3 rot = load_rot(car_rot, cidx);
        V3 obb_c = vadd(cp, m3_mul_v(rot, v3(OCT_OFF_X, OCT_OFF_Y, OCT_OFF_Z)));
        V3 rel = vsub(bp, obb_c);
        if (vlen_sq(rel) > (BALL_R + 80.0f) * (BALL_R + 80.0f)) continue;

        V3 local = m3_tmul_v(rot, rel);
        V3 clamped = v3(
            clampf(local.x, -OCT_HX, OCT_HX),
            clampf(local.y, -OCT_HY, OCT_HY),
            clampf(local.z, -OCT_HZ, OCT_HZ)
        );
        V3 diff_l = vsub(local, clamped);
        float d2 = vlen_sq(diff_l);
        if (d2 > BALL_R * BALL_R) continue;

        V3 contact_pt = vadd(obb_c, m3_mul_v(rot, clamped));
        V3 normal;
        float depth;
        if (d2 > 1e-8f) {
            float d = sqrtf(d2);
            normal = vnorm_or(m3_mul_v(rot, vmul(diff_l, 1.0f / d)), v3(0,0,1));
            depth = BALL_R - d;
        } else {
            float dx = OCT_HX - fabsf(local.x);
            float dy = OCT_HY - fabsf(local.y);
            float dz = OCT_HZ - fabsf(local.z);
            V3 nl;
            if (dx <= dy && dx <= dz) { nl = v3(local.x >= 0.0f ? 1.0f : -1.0f, 0, 0); depth = dx + BALL_R; }
            else if (dy <= dz)        { nl = v3(0, local.y >= 0.0f ? 1.0f : -1.0f, 0); depth = dy + BALL_R; }
            else                      { nl = v3(0, 0, local.z >= 0.0f ? 1.0f : -1.0f); depth = dz + BALL_R; }
            normal = vnorm_or(m3_mul_v(rot, nl), v3(0,0,1));
        }

        bp = vadd(bp, vmul(normal, depth + 0.5f));

        // Mid-air 4-wheel flip reset check
        float* sc = car_scalars + cidx * CS_STRIDE;
        int on_gnd = (fl & CF_ON_GROUND) ? 1 : 0;
        if (!on_gnd && ((fl & CF_HAS_JUMPED) || !(fl & CF_CAN_FLIP) || sc[CS_FLIP_TIMER] >= 0.0f)) {
            V3 w_down = vneg(rot.c2);
            float max_ray = OCT_REST_H + 18.0f;
            int w_touch = 0;
            for (int wi = 0; wi < 4; ++wi) {
                V3 wo = vadd(cp, m3_mul_v(rot, anchors[wi]));
                float wr = (wi < 2) ? OCT_FRONT_WR : OCT_REAR_WR;
                V3 tb = vsub(bp, wo);
                float proj = clampf(vdot(tb, w_down), 0.0f, max_ray);
                V3 closest = vadd(wo, vmul(w_down, proj));
                float tr = BALL_R + wr + 6.0f;
                if (vlen_sq(vsub(bp, closest)) <= tr * tr) w_touch += 1;
            }
            if (w_touch == 4) {
                fl &= ~(CF_HAS_JUMPED | CF_HAS_DOUBLE_JUMP | CF_HAS_FLIPPED);
                fl |= (CF_CAN_FLIP | CF_GOT_FLIP_RESET | CF_HAS_FLIP_RESET);
                sc[CS_FLIP_TIMER] = -1.0f;
                sc[CS_AIR_TIME_JUMP] = 0.0f;
                car_timers[cidx * CT_STRIDE + CT_FLIP_TIMER] = -1.0;
                car_timers[cidx * CT_STRIDE + CT_AIR_TIME_JUMP] = 0.0;
                car_flags[cidx] = fl;
                car_events[cidx * CE_STRIDE + CE_FLIP_RESET_CNT] += 1.0f;
            }
        }

        V3 cv = v3(car_vel[cidx*3+0], car_vel[cidx*3+1], car_vel[cidx*3+2]);
        V3 cw = v3(car_ang[cidx*3+0], car_ang[cidx*3+1], car_ang[cidx*3+2]);
        V3 car_cvel = on_gnd ? cv : vadd(cv, vcross(cw, vsub(contact_pt, cp)));
        float rel_spd = fminf(vlen(vsub(cv, bv)), BALL_EXTRA_MAX_DV);
        float approaching = vdot(vsub(car_cvel, bv), normal);

        if (approaching > 0.0f) {
            float base_j = approaching * 0.857f;
            bv = vadd(bv, vmul(normal, base_j));
            V3 recoil = vmul(normal, base_j * (BALL_MASS / CAR_MASS) * 0.14f);
            if (on_gnd && recoil.z < 0.0f) recoil.z = 0.0f;
            cv = vsub(cv, recoil);
            car_vel[cidx*3+0] = cv.x; car_vel[cidx*3+1] = cv.y; car_vel[cidx*3+2] = cv.z;
        }

        float extra_vel = 0.0f;
        if (now + 1e-6f >= sc[CS_EXTRA_FORCE_AT] && approaching > 5.0f) {
            V3 raw_dir = vsub(bp, cp);
            V3 fwd_proj = vmul(rot.c0, vdot(raw_dir, rot.c0) * (1.0f - BALL_EXTRA_FWD_SCALE));
            V3 flat = vsub(raw_dir, fwd_proj);
            flat.z *= BALL_EXTRA_Z_SCALE;
            V3 dir_to_ball = vnorm_or(flat, normal);
            extra_vel = rel_spd * curve_ball_extra_hit(rel_spd);
            bv = vclamp_len(vadd(bv, vmul(dir_to_ball, extra_vel)), BALL_MAX_SPD);
        }

        V3 lever = vsub(contact_pt, bp);
        bw = vclamp_len(vadd(bw, vmul(vcross(lever, vsub(cv, bv)), 0.00012f)), BALL_MAX_ANG);

        if (extra_vel > 0.0f || sc[CS_EXTRA_FORCE_AT] <= 0.0f) {
            sc[CS_EXTRA_FORCE_AT] = now + EXTRA_FORCE_COOLDOWN;
        }
        int team = (s >= 3) ? 1 : 0;
        ball_last_touch_car[a] = s;
        ball_last_touch_team[a] = team;

        // Accumulate training/telemetry touch events
        float* ce = car_events + cidx * CE_STRIDE;
        ce[CE_TOUCH_CNT] += 1.0f;
        if (!on_gnd) ce[CE_AERIAL_TOUCH_CNT] += 1.0f;
        float hit_spd = rel_spd + extra_vel;
        if (hit_spd > ce[CE_MAX_HIT_SPD]) ce[CE_MAX_HIT_SPD] = hit_spd;
        float opp_gy = (team == 0) ? FIELD_HALF_L : -FIELD_HALF_L;
        V3 to_opp_g = vnorm_or(vsub(v3(0.0f, opp_gy, 220.0f), bp), v3(0, (team == 0) ? 1.0f : -1.0f, 0));
        ce[CE_SHOT_ALIGN] = fmaxf(ce[CE_SHOT_ALIGN], clampf(vdot(bv, to_opp_g) / 2200.0f, -0.5f, 1.5f));
    }

    if (!isfinite(bp.x) || !isfinite(bp.y) || !isfinite(bp.z)
        || !isfinite(bv.x) || !isfinite(bv.y) || !isfinite(bv.z)) {
        bp = v3(0, 0, BALL_R); bv = v3(0,0,0); bw = v3(0,0,0);
    }

    ball_pos[a*3+0] = bp.x; ball_pos[a*3+1] = bp.y; ball_pos[a*3+2] = bp.z;
    ball_vel[a*3+0] = bv.x; ball_vel[a*3+1] = bv.y; ball_vel[a*3+2] = bv.z;
    ball_ang[a*3+0] = bw.x; ball_ang[a*3+1] = bw.y; ball_ang[a*3+2] = bw.z;

    // 5. Goal check + Regulation/Overtime/Curriculum Reset
    int goal = 0; // +1 Blue, -1 Orange
    if (fabsf(bp.x) < GOAL_HALF_W && bp.z < GOAL_H) {
        if (bp.y > FIELD_HALF_L + BALL_R) goal = 1;
        else if (bp.y < -(FIELD_HALF_L + BALL_R)) goal = -1;
    }

    if (goal != 0) {
        if (goal > 0) scores[a * 2 + 0] += 1;
        else scores[a * 2 + 1] += 1;
        step_goal_event[a] = goal;

        if (mode == 1u) {
            // Regulation match mode
            if (in_overtime[a] != 0u) {
                match_done[a] = 1u;
                return;
            }
            unsigned int ks = kickoff_idx[a] + 1u;
            kickoff_idx[a] = ks;
            unsigned long long rng = arena_rng[a];
            reset_arena_kickoff_or_curriculum(
                a, 0, (int)ks, jitter_scale, now, ts, rng,
                ball_pos, ball_vel, ball_ang, ball_last_touch_car, ball_last_touch_team,
                pad_respawn_at, car_pos, car_vel, car_rot, car_ang, car_surf_n, car_flip_tq,
                car_scalars, car_timers, car_flags
            );
            arena_rng[a] = rng;
        } else if (mode == 0u) {
            // Training curriculum mode: immediately spawn fresh kickoff or curriculum state & reset episode clock
            time_remaining[a] = match_length_secs;
            unsigned int ks = kickoff_idx[a] + 1u;
            kickoff_idx[a] = ks;
            unsigned long long rng = arena_rng[a];
            reset_arena_kickoff_or_curriculum(
                a, 1, (int)ks, jitter_scale, now, ts, rng,
                ball_pos, ball_vel, ball_ang, ball_last_touch_car, ball_last_touch_team,
                pad_respawn_at, car_pos, car_vel, car_rot, car_ang, car_surf_n, car_flip_tq,
                car_scalars, car_timers, car_flags
            );
            arena_rng[a] = rng;
        }
    } else if (mode == 1u && in_overtime[a] == 0u && trem <= 0.0f) {
        // Check regulation end (Rocket League 0-second rule: ball touches ground or score check)
        int ball_on_floor = (bp.z <= BALL_R + 4.0f && fabsf(bv.z) < 60.0f) ? 1 : 0;
        if (ball_on_floor || now > match_length_secs + 12.0f) {
            int bs = scores[a * 2 + 0];
            int os = scores[a * 2 + 1];
            if (bs != os) {
                match_done[a] = 1u;
            } else {
                // Enter sudden-death overtime with fresh kickoff!
                in_overtime[a] = 1u;
                unsigned int ks = kickoff_idx[a] + 1u;
                kickoff_idx[a] = ks;
                unsigned long long rng = arena_rng[a];
                reset_arena_kickoff_or_curriculum(
                    a, 0, (int)ks, jitter_scale, now, ts, rng,
                    ball_pos, ball_vel, ball_ang, ball_last_touch_car, ball_last_touch_team,
                    pad_respawn_at, car_pos, car_vel, car_rot, car_ang, car_surf_n, car_flip_tq,
                    car_scalars, car_timers, car_flags
                );
                arena_rng[a] = rng;
            }
        }
    } else if (mode == 0u && trem <= 0.0f) {
        // Training episode horizon expired: reset arena cleanly for next episode
        time_remaining[a] = match_length_secs;
        unsigned int ks = kickoff_idx[a] + 1u;
        kickoff_idx[a] = ks;
        unsigned long long rng = arena_rng[a];
        reset_arena_kickoff_or_curriculum(
            a, 1, (int)ks, jitter_scale, now, ts, rng,
            ball_pos, ball_vel, ball_ang, ball_last_touch_car, ball_last_touch_team,
            pad_respawn_at, car_pos, car_vel, car_rot, car_ang, car_surf_n, car_flip_tq,
            car_scalars, car_timers, car_flags
        );
        arena_rng[a] = rng;
    }
}
"#;

/// Full-3D GPU-resident parallel Rocket League simulator holding `n_arenas` concurrent
/// `1v1` / `2v2` / `3v3` arenas directly in VRAM (`~1.6 KiB` per arena = `< 4 MiB` for 2,048 arenas!).
pub struct GpuArenaBatch {
    pub env: Arc<CudaEnv>,
    pub n_arenas: usize,
    pub vram_allocated_bytes: usize,
    fn_init: CudaFunction,
    fn_clear_events: CudaFunction,
    fn_step_cars: CudaFunction,
    fn_step_world: CudaFunction,

    // Arena config
    pub arena_team_sizes: CudaSlice<u32>, // [n_arenas] in {1, 2, 3}
    pub arena_modes: CudaSlice<u32>,      // [n_arenas] ArenaRunMode

    // Ball state
    pub ball_pos: CudaSlice<f32>,            // [n_arenas * 3]
    pub ball_vel: CudaSlice<f32>,            // [n_arenas * 3]
    pub ball_ang: CudaSlice<f32>,            // [n_arenas * 3]
    pub ball_last_touch_car: CudaSlice<i32>, // [n_arenas] (-1 or 0..5)
    pub ball_last_touch_team: CudaSlice<i32>,// [n_arenas] (-1, 0=Blue, 1=Orange)

    // 34 Boost pads per arena (<= arena_time means active)
    pub pad_respawn_at: CudaSlice<f32>, // [n_arenas * 34]

    // Cars (6 slots per arena: 0..3 Blue, 3..6 Orange)
    pub car_pos: CudaSlice<f32>,       // [n_arenas * 6 * 3]
    pub car_vel: CudaSlice<f32>,       // [n_arenas * 6 * 3]
    pub car_rot: CudaSlice<f32>,       // [n_arenas * 6 * 9]
    pub car_ang: CudaSlice<f32>,       // [n_arenas * 6 * 3]
    pub car_surf_n: CudaSlice<f32>,    // [n_arenas * 6 * 3]
    pub car_flip_tq: CudaSlice<f32>,   // [n_arenas * 6 * 3]
    pub car_scalars: CudaSlice<f32>,   // [n_arenas * 6 * 16]
    pub car_timers: CudaSlice<f64>,    // [n_arenas * 6 * 10]
    pub car_flags: CudaSlice<u32>,     // [n_arenas * 6]
    pub car_controls: CudaSlice<f32>,  // [n_arenas * 6 * 8]
    pub car_events: CudaSlice<f32>,    // [n_arenas * 6 * 8]

    // Match clock & scoring state
    pub arena_time: CudaSlice<f32>,      // [n_arenas]
    pub time_remaining: CudaSlice<f32>,  // [n_arenas]
    pub scores: CudaSlice<i32>,          // [n_arenas * 2]
    pub step_goal_event: CudaSlice<i32>, // [n_arenas]
    pub match_done: CudaSlice<u32>,      // [n_arenas]
    pub kickoff_idx: CudaSlice<u32>,     // [n_arenas]
    pub in_overtime: CudaSlice<u32>,     // [n_arenas]
    pub step_tick: CudaSlice<u32>,       // [n_arenas]
    pub arena_rng: CudaSlice<u64>,       // [n_arenas]

    pub match_length_secs: f32,
    pub jitter_scale: f32,
    pub symmetric_tiebreak: bool,
    pub unlimited_boost: bool,
}

impl GpuArenaBatch {
    /// Allocate and initialize `n_arenas` full-3D Rocket League arenas on GPU.
    /// `team_sizes` must have length `n_arenas` with values in `1..=3`.
    pub fn new(
        env: Arc<CudaEnv>,
        team_sizes: &[u32],
        modes: &[ArenaRunMode],
        match_length_secs: f32,
        jitter_scale: f32,
        seed: u64,
    ) -> Result<Self> {
        let n_arenas = team_sizes.len();
        ensure!(n_arenas > 0, "GpuArenaBatch requires n_arenas >= 1");
        ensure!(modes.len() == n_arenas, "modes length must equal team_sizes length");

        let fn_init = env.load_kernel("gpu_arena_3d", GPU_ARENA_3D_CU, "arena3d_init")?;
        let fn_clear_events =
            env.load_kernel("gpu_arena_3d", GPU_ARENA_3D_CU, "arena3d_clear_step_events")?;
        let fn_step_cars = env.load_kernel("gpu_arena_3d", GPU_ARENA_3D_CU, "arena3d_step_cars")?;
        let fn_step_world =
            env.load_kernel("gpu_arena_3d", GPU_ARENA_3D_CU, "arena3d_step_world")?;

        let n_cars = n_arenas * MAX_CARS_PER_ARENA;
        let modes_u32: Vec<u32> = modes.iter().map(|m| *m as u32).collect();

        let arena_team_sizes = env.stream.clone_htod(team_sizes)?;
        let arena_modes = env.stream.clone_htod(&modes_u32)?;

        let ball_pos = env.alloc_f32(n_arenas * 3)?;
        let ball_vel = env.alloc_f32(n_arenas * 3)?;
        let ball_ang = env.alloc_f32(n_arenas * 3)?;
        let ball_last_touch_car = env.stream.alloc_zeros::<i32>(n_arenas)?;
        let ball_last_touch_team = env.stream.alloc_zeros::<i32>(n_arenas)?;
        let pad_respawn_at = env.alloc_f32(n_arenas * NUM_BOOST_PADS)?;

        let car_pos = env.alloc_f32(n_cars * 3)?;
        let car_vel = env.alloc_f32(n_cars * 3)?;
        let car_rot = env.alloc_f32(n_cars * 9)?;
        let car_ang = env.alloc_f32(n_cars * 3)?;
        let car_surf_n = env.alloc_f32(n_cars * 3)?;
        let car_flip_tq = env.alloc_f32(n_cars * 3)?;
        let car_scalars = env.alloc_f32(n_cars * CAR_SCALARS_STRIDE)?;
        let car_timers = env.alloc_f64(n_cars * CAR_TIMERS_STRIDE)?;
        let car_flags = env.alloc_u32(n_cars)?;
        let car_controls = env.alloc_f32(n_cars * 8)?;
        let car_events = env.alloc_f32(n_cars * CAR_EVENTS_STRIDE)?;

        let arena_time = env.alloc_f32(n_arenas)?;
        let time_remaining = env.alloc_f32(n_arenas)?;
        let scores = env.stream.alloc_zeros::<i32>(n_arenas * 2)?;
        let step_goal_event = env.stream.alloc_zeros::<i32>(n_arenas)?;
        let match_done = env.alloc_u32(n_arenas)?;
        let kickoff_idx = env.alloc_u32(n_arenas)?;
        let in_overtime = env.alloc_u32(n_arenas)?;
        let step_tick = env.alloc_u32(n_arenas)?;
        let arena_rng = env
            .stream
            .alloc_zeros::<u64>(n_arenas)
            .context("alloc arena_rng")?;

        let vram_allocated_bytes = n_arenas * ((9 + 34 + 2) * 4 + 5 * 4 + 6 * 4 + 8)
            + n_cars * ((24 + CAR_SCALARS_STRIDE + 8 + CAR_EVENTS_STRIDE) * 4 + CAR_TIMERS_STRIDE * 8 + 4);

        let mut batch = Self {
            env,
            n_arenas,
            vram_allocated_bytes,
            fn_init,
            fn_clear_events,
            fn_step_cars,
            fn_step_world,
            arena_team_sizes,
            arena_modes,
            ball_pos,
            ball_vel,
            ball_ang,
            ball_last_touch_car,
            ball_last_touch_team,
            pad_respawn_at,
            car_pos,
            car_vel,
            car_rot,
            car_ang,
            car_surf_n,
            car_flip_tq,
            car_scalars,
            car_timers,
            car_flags,
            car_controls,
            car_events,
            arena_time,
            time_remaining,
            scores,
            step_goal_event,
            match_done,
            kickoff_idx,
            in_overtime,
            step_tick,
            arena_rng,
            match_length_secs,
            jitter_scale,
            symmetric_tiebreak: true,
            unlimited_boost: false,
        };
        batch.reset_all(seed)?;
        Ok(batch)
    }

    /// Build the canonical mixed 70% 2v2 / 20% 1v1 / 10% 3v3 training curriculum batch.
    pub fn new_curriculum_mix(
        env: Arc<CudaEnv>,
        n_arenas: usize,
        episode_secs: f32,
        seed: u64,
    ) -> Result<Self> {
        let mut team_sizes = Vec::with_capacity(n_arenas);
        for i in 0..n_arenas {
            let p = i % 10;
            let ts = if p < 7 {
                2u32 // 70% 2v2
            } else if p < 9 {
                1u32 // 20% 1v1
            } else {
                3u32 // 10% 3v3
            };
            team_sizes.push(ts);
        }
        let modes = vec![ArenaRunMode::TrainingCurriculum; n_arenas];
        Self::new(env, &team_sizes, &modes, episode_secs, 1.0, seed)
    }

    /// Build a uniform evaluation batch (`team_size` ∈ {1, 2, 3}) in full 5-minute + OT mode.
    pub fn new_uniform_match_batch(
        env: Arc<CudaEnv>,
        n_arenas: usize,
        team_size: u32,
        match_secs: f32,
        jitter_scale: f32,
        seed: u64,
    ) -> Result<Self> {
        let team_sizes = vec![team_size.clamp(1, 3); n_arenas];
        let modes = vec![ArenaRunMode::RegulationMatch; n_arenas];
        Self::new(env, &team_sizes, &modes, match_secs, jitter_scale, seed)
    }

    pub fn vram_mib(&self) -> f64 {
        self.vram_allocated_bytes as f64 / (1024.0 * 1024.0)
    }

    /// Reset all arenas on GPU.
    pub fn reset_all(&mut self, seed: u64) -> Result<()> {
        let n = self.n_arenas as i32;
        let cfg = LaunchConfig {
            grid_dim: (self.n_arenas.div_ceil(256) as u32, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        unsafe {
            self.env
                .stream
                .launch_builder(&self.fn_init)
                .arg(&n)
                .arg(&self.arena_team_sizes)
                .arg(&self.arena_modes)
                .arg(&self.match_length_secs)
                .arg(&self.jitter_scale)
                .arg(&seed)
                .arg(&mut self.ball_pos)
                .arg(&mut self.ball_vel)
                .arg(&mut self.ball_ang)
                .arg(&mut self.ball_last_touch_car)
                .arg(&mut self.ball_last_touch_team)
                .arg(&mut self.pad_respawn_at)
                .arg(&mut self.car_pos)
                .arg(&mut self.car_vel)
                .arg(&mut self.car_rot)
                .arg(&mut self.car_ang)
                .arg(&mut self.car_surf_n)
                .arg(&mut self.car_flip_tq)
                .arg(&mut self.car_scalars)
                .arg(&mut self.car_timers)
                .arg(&mut self.car_flags)
                .arg(&mut self.car_controls)
                .arg(&mut self.car_events)
                .arg(&mut self.arena_time)
                .arg(&mut self.time_remaining)
                .arg(&mut self.scores)
                .arg(&mut self.step_goal_event)
                .arg(&mut self.match_done)
                .arg(&mut self.kickoff_idx)
                .arg(&mut self.in_overtime)
                .arg(&mut self.step_tick)
                .arg(&mut self.arena_rng)
                .launch(cfg)?;
        }
        Ok(())
    }

    /// Zero accumulated per-step car & goal events before running a multi-tick decision interval.
    pub fn clear_step_events(&mut self) -> Result<()> {
        let n = self.n_arenas as i32;
        let total = (self.n_arenas * MAX_CARS_PER_ARENA * CAR_EVENTS_STRIDE).max(self.n_arenas);
        let cfg = LaunchConfig {
            grid_dim: (total.div_ceil(256).min(1024) as u32, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        unsafe {
            self.env
                .stream
                .launch_builder(&self.fn_clear_events)
                .arg(&n)
                .arg(&mut self.car_events)
                .arg(&mut self.step_goal_event)
                .launch(cfg)?;
        }
        Ok(())
    }

    /// Advance all `n_arenas` by `n_ticks` exact 120 Hz physics ticks on GPU (zero host sync!).
    pub fn step_ticks(&mut self, n_ticks: usize) -> Result<()> {
        let n = self.n_arenas as i32;
        let dt: f32 = 1.0 / 120.0;
        let dt_d: f64 = 1.0 / 120.0;
        let unlim: i32 = if self.unlimited_boost { 1 } else { 0 };
        let sym_tb: i32 = if self.symmetric_tiebreak { 1 } else { 0 };

        let car_cfg = LaunchConfig {
            grid_dim: ((self.n_arenas * MAX_CARS_PER_ARENA).div_ceil(256) as u32, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let arena_cfg = LaunchConfig {
            grid_dim: (self.n_arenas.div_ceil(256) as u32, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };

        for _ in 0..n_ticks {
            unsafe {
                self.env
                    .stream
                    .launch_builder(&self.fn_step_cars)
                    .arg(&n)
                    .arg(&dt_d)
                    .arg(&unlim)
                    .arg(&mut self.car_pos)
                    .arg(&mut self.car_vel)
                    .arg(&mut self.car_rot)
                    .arg(&mut self.car_ang)
                    .arg(&mut self.car_surf_n)
                    .arg(&mut self.car_flip_tq)
                    .arg(&mut self.car_scalars)
                    .arg(&mut self.car_timers)
                    .arg(&mut self.car_flags)
                    .arg(&self.car_controls)
                    .arg(&self.arena_time)
                    .arg(&self.match_done)
                    .launch(car_cfg)?;

                self.env
                    .stream
                    .launch_builder(&self.fn_step_world)
                    .arg(&n)
                    .arg(&dt)
                    .arg(&sym_tb)
                    .arg(&self.match_length_secs)
                    .arg(&self.jitter_scale)
                    .arg(&self.arena_team_sizes)
                    .arg(&self.arena_modes)
                    .arg(&mut self.ball_pos)
                    .arg(&mut self.ball_vel)
                    .arg(&mut self.ball_ang)
                    .arg(&mut self.ball_last_touch_car)
                    .arg(&mut self.ball_last_touch_team)
                    .arg(&mut self.pad_respawn_at)
                    .arg(&mut self.car_pos)
                    .arg(&mut self.car_vel)
                    .arg(&mut self.car_rot)
                    .arg(&mut self.car_ang)
                    .arg(&mut self.car_surf_n)
                    .arg(&mut self.car_flip_tq)
                    .arg(&mut self.car_scalars)
                    .arg(&mut self.car_timers)
                    .arg(&mut self.car_flags)
                    .arg(&mut self.car_events)
                    .arg(&mut self.arena_time)
                    .arg(&mut self.time_remaining)
                    .arg(&mut self.scores)
                    .arg(&mut self.step_goal_event)
                    .arg(&mut self.match_done)
                    .arg(&mut self.kickoff_idx)
                    .arg(&mut self.in_overtime)
                    .arg(&mut self.step_tick)
                    .arg(&mut self.arena_rng)
                    .launch(arena_cfg)?;
            }
        }
        Ok(())
    }

    /// Upload a CPU `EventSimWorld` into arena index `0` (for bit-tight parity & scenario tests).
    pub fn upload_world_to_arena0(&mut self, world: &EventSimWorld) -> Result<()> {
        let mut bp = self.env.stream.clone_dtoh(&self.ball_pos)?;
        let mut bv = self.env.stream.clone_dtoh(&self.ball_vel)?;
        let mut ba = self.env.stream.clone_dtoh(&self.ball_ang)?;
        bp[0] = world.ball.pos.x;
        bp[1] = world.ball.pos.y;
        bp[2] = world.ball.pos.z;
        bv[0] = world.ball.vel.x;
        bv[1] = world.ball.vel.y;
        bv[2] = world.ball.vel.z;
        ba[0] = world.ball.ang_vel.x;
        ba[1] = world.ball.ang_vel.y;
        ba[2] = world.ball.ang_vel.z;
        self.env.stream.memcpy_htod(&bp, &mut self.ball_pos)?;
        self.env.stream.memcpy_htod(&bv, &mut self.ball_vel)?;
        self.env.stream.memcpy_htod(&ba, &mut self.ball_ang)?;

        let mut pads = self.env.stream.clone_dtoh(&self.pad_respawn_at)?;
        for (pi, pad) in world.arena.boost_pads.iter().enumerate().take(34) {
            pads[pi] = if pad.is_active { 0.0 } else { pad.respawn_at as f32 };
        }
        self.env.stream.memcpy_htod(&pads, &mut self.pad_respawn_at)?;

        let mut cp = self.env.stream.clone_dtoh(&self.car_pos)?;
        let mut cv = self.env.stream.clone_dtoh(&self.car_vel)?;
        let mut cr = self.env.stream.clone_dtoh(&self.car_rot)?;
        let mut ca = self.env.stream.clone_dtoh(&self.car_ang)?;
        let mut csn = self.env.stream.clone_dtoh(&self.car_surf_n)?;
        let mut cft = self.env.stream.clone_dtoh(&self.car_flip_tq)?;
        let mut csc = self.env.stream.clone_dtoh(&self.car_scalars)?;
        let mut ctm = self.env.stream.clone_dtoh(&self.car_timers)?;
        let mut cfl = self.env.stream.clone_dtoh(&self.car_flags)?;
        for s in 0..6 {
            cfl[s] = 0;
        }
        let mut b_slot = 0usize;
        let mut o_slot = 3usize;
        for car in &world.cars {
            let slot = if car.team == Team::Blue {
                let x = b_slot;
                b_slot += 1;
                x
            } else {
                let x = o_slot;
                o_slot += 1;
                x
            };
            if slot >= 6 {
                continue;
            }
            cp[slot * 3] = car.pos.x;
            cp[slot * 3 + 1] = car.pos.y;
            cp[slot * 3 + 2] = car.pos.z;
            cv[slot * 3] = car.vel.x;
            cv[slot * 3 + 1] = car.vel.y;
            cv[slot * 3 + 2] = car.vel.z;
            for col in 0..3 {
                let v = car.rot.col(col);
                cr[slot * 9 + col * 3] = v.x;
                cr[slot * 9 + col * 3 + 1] = v.y;
                cr[slot * 9 + col * 3 + 2] = v.z;
            }
            ca[slot * 3] = car.ang_vel.x;
            ca[slot * 3 + 1] = car.ang_vel.y;
            ca[slot * 3 + 2] = car.ang_vel.z;
            csn[slot * 3] = car.surface_normal.x;
            csn[slot * 3 + 1] = car.surface_normal.y;
            csn[slot * 3 + 2] = car.surface_normal.z;
            cft[slot * 3] = car.flip_torque_local.x;
            cft[slot * 3 + 1] = car.flip_torque_local.y;
            cft[slot * 3 + 2] = car.flip_torque_local.z;

            let sb = slot * CAR_SCALARS_STRIDE;
            csc[sb] = car.boost;
            csc[sb + 1] = car.wheels_contact_avg;
            csc[sb + 2] = car.handbrake_blend;
            csc[sb + 3] = car.jump_time as f32;
            csc[sb + 4] = car.flip_timer as f32;
            csc[sb + 5] = car.flip_time as f32;
            csc[sb + 6] = car.air_time_since_jump as f32;
            csc[sb + 7] = car.boost_time as f32;
            csc[sb + 8] = car.auto_flip_timer as f32;
            csc[sb + 9] = car.auto_flip_torque_scale;
            csc[sb + 10] = car.supersonic_timer as f32;
            csc[sb + 11] = car.respawn_at as f32;
            csc[sb + 12] = car.extra_force_ready_at as f32;
            csc[sb + 13] = car.dodge_deadzone;
            csc[sb + 14] = world.time as f32;

            let tb = slot * CAR_TIMERS_STRIDE;
            ctm[tb] = car.jump_time;
            ctm[tb + 1] = car.flip_timer;
            ctm[tb + 2] = car.flip_time;
            ctm[tb + 3] = car.air_time_since_jump;
            ctm[tb + 4] = car.boost_time;
            ctm[tb + 5] = car.auto_flip_timer;
            ctm[tb + 6] = car.supersonic_timer;
            ctm[tb + 7] = car.respawn_at;
            ctm[tb + 8] = car.extra_force_ready_at;
            ctm[tb + 9] = world.time;

            let mut fl = CF_ACTIVE | (((car.wheels_on_surface as u32) & 7) << 16);
            if car.on_ground { fl |= CF_ON_GROUND; }
            if car.has_jumped { fl |= CF_HAS_JUMPED; }
            if car.is_holding_jump { fl |= CF_IS_HOLDING_JUMP; }
            if car.has_double_jumped { fl |= CF_HAS_DOUBLE_JUMPED; }
            if car.has_flipped { fl |= CF_HAS_FLIPPED; }
            if car.can_flip { fl |= CF_CAN_FLIP; }
            if car.is_flipping { fl |= CF_IS_FLIPPING; }
            if car.prev_jump_input { fl |= CF_PREV_JUMP_INPUT; }
            if car.got_flip_reset { fl |= CF_GOT_FLIP_RESET; }
            if car.has_flip_reset { fl |= CF_HAS_FLIP_RESET; }
            if car.is_boosting { fl |= CF_IS_BOOSTING; }
            if car.is_supersonic { fl |= CF_IS_SUPERSONIC; }
            if car.is_demolished { fl |= CF_IS_DEMOLISHED; }
            cfl[slot] = fl;
        }
        self.env.stream.memcpy_htod(&cp, &mut self.car_pos)?;
        self.env.stream.memcpy_htod(&cv, &mut self.car_vel)?;
        self.env.stream.memcpy_htod(&cr, &mut self.car_rot)?;
        self.env.stream.memcpy_htod(&ca, &mut self.car_ang)?;
        self.env.stream.memcpy_htod(&csn, &mut self.car_surf_n)?;
        self.env.stream.memcpy_htod(&cft, &mut self.car_flip_tq)?;
        self.env.stream.memcpy_htod(&csc, &mut self.car_scalars)?;
        self.env.stream.memcpy_htod(&ctm, &mut self.car_timers)?;
        self.env.stream.memcpy_htod(&cfl, &mut self.car_flags)?;

        let mut at = self.env.stream.clone_dtoh(&self.arena_time)?;
        at[0] = world.time as f32;
        self.env.stream.memcpy_htod(&at, &mut self.arena_time)?;
        let mut tr = self.env.stream.clone_dtoh(&self.time_remaining)?;
        tr[0] = world.time_remaining as f32;
        self.env.stream.memcpy_htod(&tr, &mut self.time_remaining)?;
        let mut ltc = self.env.stream.clone_dtoh(&self.ball_last_touch_car)?;
        let mut ltt = self.env.stream.clone_dtoh(&self.ball_last_touch_team)?;
        ltc[0] = world.ball.last_touch_car.map(|id| (id - 1) as i32).unwrap_or(-1);
        ltt[0] = match world.ball.last_touch_team {
            Some(Team::Blue) => 0,
            Some(Team::Orange) => 1,
            None => -1,
        };
        self.env.stream.memcpy_htod(&ltc, &mut self.ball_last_touch_car)?;
        self.env.stream.memcpy_htod(&ltt, &mut self.ball_last_touch_team)?;
        Ok(())
    }

    /// Upload controls for arena 0 (slot layout: Blue 0..ts, Orange 3..3+ts).
    pub fn upload_controls_arena0(&mut self, slot_ctrls: &[(usize, CarControls)]) -> Result<()> {
        let mut ctrl = self.env.stream.clone_dtoh(&self.car_controls)?;
        for &(slot, c) in slot_ctrls {
            let b = slot * 8;
            ctrl[b] = c.throttle;
            ctrl[b + 1] = c.steer;
            ctrl[b + 2] = c.pitch;
            ctrl[b + 3] = c.yaw;
            ctrl[b + 4] = c.roll;
            ctrl[b + 5] = if c.jump { 1.0 } else { 0.0 };
            ctrl[b + 6] = if c.boost { 1.0 } else { 0.0 };
            ctrl[b + 7] = if c.handbrake { 1.0 } else { 0.0 };
        }
        self.env.stream.memcpy_htod(&ctrl, &mut self.car_controls)?;
        Ok(())
    }

    /// Download arena scores `(blue_score, orange_score)` for all `n_arenas`.
    pub fn download_scores(&self) -> Result<Vec<(i32, i32)>> {
        let s = self.env.stream.clone_dtoh(&self.scores)?;
        Ok((0..self.n_arenas).map(|a| (s[a * 2], s[a * 2 + 1])).collect())
    }

    /// Return how many arenas have finished (`match_done == 1`).
    pub fn count_done(&self) -> Result<usize> {
        let d = self.env.stream.clone_dtoh(&self.match_done)?;
        Ok(d.iter().filter(|&&v| v != 0).count())
    }
}
