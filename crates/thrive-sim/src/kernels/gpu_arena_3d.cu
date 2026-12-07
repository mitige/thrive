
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
#define GOAL_HALF_W 892.755f
#define GOAL_H 642.775f
#define GOAL_DEPTH 880.0f
#define GOAL_POST_R 22.0f
#define GOAL_SCORE_Y 5124.25f

#define BALL_R 91.25f
#define BALL_MAX_SPD 6000.0f
#define BALL_MAX_ANG 6.0f
// -ln(0.97): exact continuous rate of Bullet pow(0.97, dt) linear damping (RocketSim BALL_DRAG=0.03)
#define BALL_DRAG 0.030459207f
#define BALL_REST 0.60f
#define BALL_REST_THRESH 20.0f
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
#define CAR_BOOST_ACCEL_GND (2975.0f / 3.0f)
#define CAR_BOOST_ACCEL_AIR (3175.0f / 3.0f)
#define CAR_BOOST_BURN (100.0f / 3.0f)
#define CAR_BOOST_MAX 100.0f
#define CAR_BOOST_START (100.0f / 3.0f)
#define CAR_BOOST_MIN_TIME 0.1f
#define CAR_THROTTLE_AIR_ACCEL (200.0f / 3.0f)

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

#define CAR_AUTOFLIP_TIME 0.4f
#define CAR_AUTOFLIP_IMPULSE 200.0f
#define CAR_AUTOFLIP_TORQUE 50.0f
#define CAR_AUTOFLIP_ROLL_THRESH 2.8f
#define EXTRA_FORCE_COOLDOWN 0.025f
#define BALL_EXTRA_Z_SCALE 0.35f
#define BALL_EXTRA_FWD_SCALE 0.65f
#define BALL_EXTRA_MAX_DV 4600.0f

// Exact RocketSim RLConst torque units: (130,95,400) / (30,20,50) x 2pi/65536*1000
#define AIR_TORQUE_SCALE (2.0f * 3.14159265358979323846f / 65536.0f * 1000.0f)
#define AIR_ACCEL_PITCH (130.0f * AIR_TORQUE_SCALE)
#define AIR_ACCEL_YAW (95.0f * AIR_TORQUE_SCALE)
#define AIR_ACCEL_ROLL (400.0f * AIR_TORQUE_SCALE)
#define AIR_DAMP_PITCH (30.0f * AIR_TORQUE_SCALE)
#define AIR_DAMP_YAW (20.0f * AIR_TORQUE_SCALE)
#define AIR_DAMP_ROLL (50.0f * AIR_TORQUE_SCALE)

#define RAY_HEADROOM 24.0f
#define STICKY_BASE_SCALE 0.5f
#define STICKY_FULL_SPEED 25.0f

#define POWERSLIDE_RISE 5.0f
#define POWERSLIDE_FALL 2.0f
#define CAR_WORLD_REST 0.3f
#define CAR_WORLD_FRIC 0.3f
#define BUMP_COOLDOWN 0.25f
#define BUMP_MIN_FWD 64.5f

#define DEMO_RESPAWN_TIME 3.0f
#define PAD_BIG_AMT 100.0f
#define PAD_SMALL_AMT 12.0f
#define PAD_BIG_CD 10.0f
#define PAD_SMALL_CD 4.0f
#define PAD_BIG_R 208.0f
#define PAD_SMALL_R 144.0f
#define PAD_CYL_H 95.0f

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
#define CS_BUMP_READY_AT 15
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
__device__ __forceinline__ M3 m3_from_fwd_up(V3 fwd_hint, V3 up_dir, V3 fallback_fwd) {
    V3 u = vnorm_or(up_dir, v3(0.0f, 0.0f, 1.0f));
    V3 f_proj = vsub(fwd_hint, vmul(u, vdot(fwd_hint, u)));
    V3 f = vnorm_or(f_proj, fallback_fwd);
    V3 l = vnorm_or(vcross(u, f), v3(0.0f, 1.0f, 0.0f));
    f = vnorm_or(vcross(l, u), fallback_fwd);
    return m3_from_cols(f, l, u);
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
    sc[CS_BUMP_READY_AT] = 0.0f;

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
    // CPU spawn_at never pre-sets supersonic; the first tick's hysteresis decides.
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
        if (u < 0.35f) scenario = 0;      // Kickoff (35%: sharp kickoffs + 2nd-man corner-orb reps!)
        else if (u < 0.50f) scenario = 7; // Off-ball big-orb rotation & transition (15%: close+mid orb pickups!)
        else if (u < 0.62f) scenario = 6; // Fast-break / shot-on-goal finish (12%)
        else if (u < 0.72f) scenario = 1; // Aerial / redirect (10%)
        else if (u < 0.82f) scenario = 2; // Wall / Backboard double-tap (10%)
        else if (u < 0.90f) scenario = 4; // Low-boost save / shadow defense (8%)
        else if (u < 0.95f) scenario = 5; // 2v2 Infield pass / ground dribble / flick (5%)
        else scenario = 3;                // Ceiling / Flip-reset setup (5%)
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
    int s2_is_backboard = 0;
    int s3_is_ceiling = 0;

    if (scenario == 1) {
        // Aerial / redirect
        bp = v3((sm64_f32(rng) - 0.5f) * 3200.0f, (sm64_f32(rng) - 0.5f) * 4400.0f, 450.0f + sm64_f32(rng) * 900.0f);
        bv = v3((sm64_f32(rng) - 0.5f) * 1400.0f, side_sign * (400.0f + sm64_f32(rng) * 1100.0f), 150.0f + sm64_f32(rng) * 420.0f);
    } else if (scenario == 2) {
        // Wall / Backboard double-tap
        s2_is_backboard = (sm64_f32(rng) < 0.55f) ? 1 : 0;
        if (s2_is_backboard) {
            bp = v3((sm64_f32(rng) - 0.5f) * 2200.0f, side_sign * (3800.0f + sm64_f32(rng) * 900.0f), 680.0f + sm64_f32(rng) * 750.0f);
            bv = v3((sm64_f32(rng) - 0.5f) * 700.0f, side_sign * (600.0f + sm64_f32(rng) * 900.0f), 120.0f + sm64_f32(rng) * 350.0f);
        } else {
            bp = v3(x_sign * (3600.0f + sm64_f32(rng) * 350.0f), (sm64_f32(rng) - 0.5f) * 4800.0f, 350.0f + sm64_f32(rng) * 900.0f);
            bv = v3(-x_sign * (200.0f + sm64_f32(rng) * 500.0f), side_sign * (400.0f + sm64_f32(rng) * 700.0f), 300.0f + sm64_f32(rng) * 400.0f);
        }
    } else if (scenario == 3) {
        // Ceiling drop (50%) / Flip-reset setup (50%)
        s3_is_ceiling = (sm64_f32(rng) < 0.50f) ? 1 : 0;
        if (s3_is_ceiling) {
            bp = v3(x_sign * (600.0f + sm64_f32(rng) * 1400.0f), side_sign * (600.0f + sm64_f32(rng) * 1800.0f), 1400.0f + sm64_f32(rng) * 320.0f);
            bv = v3(-x_sign * (120.0f + sm64_f32(rng) * 280.0f), side_sign * (450.0f + sm64_f32(rng) * 500.0f), -60.0f + sm64_f32(rng) * 180.0f);
        } else {
            bp = v3(x_sign * (1200.0f + sm64_f32(rng) * 1600.0f), side_sign * (600.0f + sm64_f32(rng) * 2000.0f), 850.0f + sm64_f32(rng) * 600.0f);
            bv = v3(-x_sign * (150.0f + sm64_f32(rng) * 350.0f), side_sign * (450.0f + sm64_f32(rng) * 550.0f), 180.0f + sm64_f32(rng) * 280.0f);
        }
    } else if (scenario == 4) {
        // Low-boost save / shadow defense
        bp = v3((sm64_f32(rng) - 0.5f) * 2600.0f, side_sign * (1600.0f + sm64_f32(rng) * 1800.0f), 180.0f + sm64_f32(rng) * 550.0f);
        bv = v3(-bp.x * 0.35f, side_sign * (1100.0f + sm64_f32(rng) * 950.0f), 80.0f + sm64_f32(rng) * 280.0f);
    } else if (scenario == 5) {
        // Ground dribble / infield pass / flick
        bp = v3((sm64_f32(rng) - 0.5f) * 2800.0f, (sm64_f32(rng) - 0.5f) * 3200.0f, BALL_R + 40.0f + sm64_f32(rng) * 80.0f);
        bv = v3((sm64_f32(rng) - 0.5f) * 600.0f, side_sign * (350.0f + sm64_f32(rng) * 650.0f), 40.0f);
    } else if (scenario == 7) {
        // Off-ball big-orb rotation & transition: ball active in midfield/wing (symmetric via x_sign/side_sign)
        bp = v3(x_sign * (400.0f + sm64_f32(rng) * 2600.0f), (sm64_f32(rng) - 0.5f) * 5200.0f, BALL_R + sm64_f32(rng) * 320.0f);
        bv = v3(-x_sign * (150.0f + sm64_f32(rng) * 500.0f), side_sign * (300.0f + sm64_f32(rng) * 700.0f), 40.0f + sm64_f32(rng) * 140.0f);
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
        int is_att = ((side_sign > 0.0f && team == 0) || (side_sign < 0.0f && team == 1)) ? 1 : 0;

        float cx, cy, cz = OCT_REST_H;
        int grounded = 1;
        int set_has_jumped = 0;
        float init_flip_timer = -1.0f;
        int custom_rot = 0;
        M3 crot = m3_from_yaw(0.0f);
        int custom_surf = 0;
        V3 csurf_n = v3(0.0f, 0.0f, 1.0f);
        float cboost = 10.0f + sm64_f32(rng) * 60.0f;
        V3 cv = v3(0,0,0);

        if (scenario == 1 && is_att && local_s == 0 && sm64_f32(rng) < 0.60f) {
            // Primary attacker spawned airborne (60%), pitched toward ball with active dodge window
            cx = clampf(bp.x + (sm64_f32(rng) - 0.5f) * 700.0f, -3400.0f, 3400.0f);
            cy = clampf(bp.y - side_sign * (420.0f + sm64_f32(rng) * 580.0f), -4400.0f, 4400.0f);
            cz = clampf(bp.z - 120.0f + (sm64_f32(rng) - 0.5f) * 260.0f, 350.0f, 950.0f);
            V3 to_b = vsub(bp, v3(cx, cy, cz));
            V3 aim = vnorm_or(
                v3(to_b.x + (sm64_f32(rng) - 0.5f) * 180.0f, to_b.y, fmaxf(to_b.z, 80.0f)),
                v3(0.0f, side_sign, 0.30f)
            );
            V3 up_h = (fabsf(aim.z) > 0.95f) ? v3(1.0f, 0.0f, 0.0f) : v3(0.0f, 0.0f, 1.0f);
            crot = m3_orthonormalize(m3_from_cols(aim, v3(0.0f, 1.0f, 0.0f), up_h));
            custom_rot = 1;
            float aspd = 700.0f + sm64_f32(rng) * 650.0f;
            cv = vclamp_len(vadd(vmul(aim, aspd), v3(0.0f, 0.0f, 120.0f)), 1650.0f);
            grounded = 0;
            set_has_jumped = 1;
            init_flip_timer = 0.15f + sm64_f32(rng) * 0.45f;
            cboost = 45.0f + sm64_f32(rng) * 50.0f;
        } else if (scenario == 2 && is_att && local_s == 0 && sm64_f32(rng) < 0.50f) {
            // Primary attacker spawned flush on flat side wall or backboard (50%), strictly clear
            // of corner bevels, floor/ceiling coves, and goal opening/crossbar.
            V3 wall_n;
            V3 fb_fwd;
            if (s2_is_backboard) {
                wall_n = v3(0.0f, -side_sign, 0.0f);
                fb_fwd = v3(0.0f, 0.0f, 1.0f);
                cx = clampf(bp.x + (sm64_f32(rng) - 0.5f) * 900.0f, -2400.0f, 2400.0f);
                cy = side_sign * (FIELD_HALF_L - 18.0f);
                float min_cz = (fabsf(cx) < GOAL_HALF_W + 120.0f) ? 760.0f : 450.0f;
                cz = clampf(bp.z - 80.0f + (sm64_f32(rng) - 0.5f) * 240.0f, min_cz, 1150.0f);
            } else {
                wall_n = v3(-x_sign, 0.0f, 0.0f);
                fb_fwd = v3(0.0f, side_sign, 0.0f);
                cx = x_sign * (FIELD_HALF_W - 18.0f);
                cy = clampf(bp.y - side_sign * (350.0f + sm64_f32(rng) * 450.0f), -3200.0f, 3200.0f);
                cz = clampf(bp.z - 60.0f + (sm64_f32(rng) - 0.5f) * 260.0f, 450.0f, 1150.0f);
            }
            V3 fwd_h = vsub(bp, v3(cx, cy, cz));
            crot = m3_from_fwd_up(fwd_h, wall_n, fb_fwd);
            custom_rot = 1;
            custom_surf = 1;
            csurf_n = wall_n;
            float wspd = 500.0f + sm64_f32(rng) * 750.0f;
            cv = vmul(crot.c0, wspd);
            grounded = 1;
            cboost = 50.0f + sm64_f32(rng) * 50.0f;
        } else if (scenario == 4 && !is_att) {
            // Defending team on low-boost save (separate local_s == 1 and 2 in 3v3)
            if (local_s == 0) {
                cx = (sm64_f32(rng) - 0.5f) * 1200.0f;
            } else if (local_s == 1) {
                cx = x_sign * 750.0f;
            } else {
                cx = -x_sign * 750.0f;
            }
            cy = -tsign * (-3600.0f - sm64_f32(rng) * 1100.0f); // near own goal
            cboost = sm64_f32(rng) * 28.0f;
        } else if (scenario == 7 && (local_s >= 1 || (ts == 1 && !is_att))) {
            // Pure-RL off-ball big-orb transition spawn (zero teacher / zero BC): place low-boost
            // rotating car 500..1350 uu inward from an active own-corner or midfield 100-orb, moving
            // roughly toward it so the agent experiences real 0->100 orb pickups -> full-boost play.
            float orb_y = (sm64_f32(rng) < 0.65f) ? (tsign * 4096.0f) : 0.0f;
            float orb_x_abs = (fabsf(orb_y) < 1.0f) ? 3584.0f : 3072.0f;
            float orb_x_sgn = (sm64_f32(rng) < 0.5f) ? 1.0f : -1.0f;
            float orb_x = orb_x_sgn * orb_x_abs;
            // Inward direction from orb toward arena center / opposite wing (always clear of walls & bevels)
            float in_dx = -orb_x_sgn * (0.55f + 0.45f * sm64_f32(rng));
            float in_dy = (fabsf(orb_y) > 1.0f)
                ? (-tsign * (0.20f + 0.65f * sm64_f32(rng)))
                : ((sm64_f32(rng) - 0.5f) * 1.4f);
            float in_len = fmaxf(sqrtf(in_dx * in_dx + in_dy * in_dy), 1e-4f);
            // 50% close approach (250..540 uu, +-0.22 rad) guarantees real 0->100 orb pickups into
            // full-boost play; 50% mid approach (540..1200 uu, +-0.42 rad) trains active orb steering.
            int close_orb = (sm64_f32(rng) < 0.50f) ? 1 : 0;
            float off_d = close_orb ? (250.0f + sm64_f32(rng) * 290.0f) : (540.0f + sm64_f32(rng) * 660.0f);
            cx = clampf(orb_x + (in_dx / in_len) * off_d, -3550.0f, 3550.0f);
            cy = clampf(orb_y + (in_dy / in_len) * off_d, -4600.0f, 4600.0f);
            float yaw_jit = close_orb ? 0.44f : 0.84f;
            float to_orb_yaw = atan2f(orb_y - cy, orb_x - cx) + (sm64_f32(rng) - 0.5f) * yaw_jit;
            crot = m3_from_yaw(to_orb_yaw);
            custom_rot = 1;
            float rspd = 550.0f + sm64_f32(rng) * 750.0f;
            cv = v3(cosf(to_orb_yaw) * rspd, sinf(to_orb_yaw) * rspd, 0.0f);
            grounded = 1;
            cboost = sm64_f32(rng) * 26.0f;
        } else if (scenario == 6) {
            // Fast-break / shot-finish: attackers lined up behind ball with pace, defenders back-post!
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
        } else if (scenario == 3 && local_s == 0 && is_att) {
            grounded = 0;
            cboost = 60.0f + sm64_f32(rng) * 40.0f;
            if (s3_is_ceiling) {
                // Ceiling drop / ceiling shot: inverted under ceiling with infinite flip timer
                cx = clampf(bp.x - x_sign * 140.0f, -3200.0f, 3200.0f);
                cy = clampf(bp.y - side_sign * 260.0f, -4000.0f, 4000.0f);
                cz = FIELD_CEIL_Z - 22.0f;
                V3 fwd_h = v3(bp.x - cx, bp.y - cy, 0.0f);
                crot = m3_from_fwd_up(fwd_h, v3(0.0f, 0.0f, -1.0f), v3(0.0f, side_sign, 0.0f));
                custom_rot = 1;
                cv = v3(bv.x * 0.85f, bv.y * 0.95f, -40.0f);
                set_has_jumped = 0;
                init_flip_timer = -1.0f;
            } else {
                // Airborne attacker underneath/behind ball for flip-reset / air-dribble
                cx = clampf(bp.x - x_sign * 220.0f, -3400.0f, 3400.0f);
                cy = clampf(bp.y - side_sign * 340.0f, -4400.0f, 4400.0f);
                cz = clampf(bp.z - 140.0f, 260.0f, 1500.0f);
                V3 aim = vnorm_or(vsub(bp, v3(cx, cy, cz)), v3(0.0f, side_sign, 0.25f));
                V3 up_h = (fabsf(aim.z) > 0.95f) ? v3(1.0f, 0.0f, 0.0f) : v3(0.0f, 0.0f, 1.0f);
                crot = m3_orthonormalize(m3_from_cols(aim, v3(0.0f, 1.0f, 0.0f), up_h));
                custom_rot = 1;
                cv = vclamp_len(
                    v3(bv.x * 0.85f + aim.x * 160.0f, bv.y * 0.92f + aim.y * 160.0f, bv.z * 0.65f + 130.0f),
                    1750.0f
                );
                set_has_jumped = 1;
                init_flip_timer = 0.40f + sm64_f32(rng) * 0.55f;
            }
        } else if (local_s == 0) {
            // First man near ball on team's defensive side
            cx = clampf(bp.x + (sm64_f32(rng) - 0.5f) * 1400.0f, -3500.0f, 3500.0f);
            cy = clampf(bp.y + tsign * (650.0f + sm64_f32(rng) * 1200.0f), -4600.0f, 4600.0f);
        } else {
            // Second/third man staggered back-post / infield support
            cx = clampf((sm64_f32(rng) - 0.5f) * 4400.0f, -3500.0f, 3500.0f);
            cy = clampf(bp.y + tsign * (1500.0f + sm64_f32(rng) * 2200.0f), -4700.0f, 4700.0f);
        }

        // Project inside 45-deg corner-bevel perimeter (`|x| + |y| <= 7900 < 8064`)
        float sum_xy = fabsf(cx) + fabsf(cy);
        if (sum_xy > 7900.0f) {
            float sc_xy = 7900.0f / sum_xy;
            cx *= sc_xy;
            cy *= sc_xy;
        }

        V3 cp = v3(cx, cy, cz);
        M3 rot_use = crot;
        if (!custom_rot) {
            V3 to_ball = vsub(bp, cp);
            float yaw = atan2f(to_ball.y, to_ball.x) + (sm64_f32(rng) - 0.5f) * 0.45f;
            rot_use = m3_from_yaw(yaw);
            if (grounded) {
                float spd = 300.0f + sm64_f32(rng) * 1100.0f;
                cv = v3(cosf(yaw) * spd, sinf(yaw) * spd, 0.0f);
            }
        }
        int cidx = a * 6 + s;
        spawn_car_clean(
            cidx, cp, cv, rot_use,
            cboost, now, grounded, active,
            car_pos, car_vel, car_rot, car_ang, car_surf_n, car_flip_tq, car_scalars, car_timers, car_flags
        );
        if (custom_surf) {
            car_surf_n[cidx * 3 + 0] = csurf_n.x;
            car_surf_n[cidx * 3 + 1] = csurf_n.y;
            car_surf_n[cidx * 3 + 2] = csurf_n.z;
        }
        if (set_has_jumped) {
            car_flags[cidx] |= CF_HAS_JUMPED;
            car_scalars[cidx * CS_STRIDE + CS_FLIP_TIMER] = init_flip_timer;
            car_timers[cidx * CT_STRIDE + CT_FLIP_TIMER] = (double)init_flip_timer;
        }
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
    int* step_goal_event,
    unsigned int* car_flags
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n_arenas) {
        step_goal_event[idx] = 0;
    }
    int total_cars = n_arenas * 6;
    for (int c = idx; c < total_cars; c += gridDim.x * blockDim.x) {
        car_flags[c] &= ~CF_GOT_FLIP_RESET;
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

    // Latch CF_GOT_FLIP_RESET across multi-tick decision intervals; cleared in arena3d_clear_step_events
    int got_flip_reset = (flags & CF_GOT_FLIP_RESET) ? 1 : 0;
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
        flip_tq = v3(0.0f, 0.0f, 0.0f);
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
            if (was_on_ground) {
                curve_ang_vel = vclamp_len(vmul(axis, align_rate * full_angle), CAR_MAX_ANG);
            }
        }
        V3 new_up = rot.c2;
        float yaw_keep = vdot(ang_vel, new_up);
        ang_vel = vclamp_len(vadd(vmul(new_up, yaw_keep * expf(-10.0f * dt)), curve_ang_vel), CAR_MAX_ANG);
    } else if (was_on_ground && !has_jumped) {
        flip_timer = -1.0f;
        can_flip = 1;
    }

    // 2. Handbrake blend (RocketSim rise 5 / fall 2)
    float hb_rate = ctrl_hb ? POWERSLIDE_RISE : -POWERSLIDE_FALL;
    hb_blend = clampf(hb_blend + hb_rate * dt, 0.0f, 1.0f);

    // 3. Jump / Hold-Jump / AutoFlip / Double Jump / Directional Dodge
    int jump_pressed = (ctrl_jump && !prev_jump) ? 1 : 0;
    prev_jump = ctrl_jump;

    V3 pre_obb_c = vadd(pos, m3_mul_v(rot, v3(OCT_OFF_X, OCT_OFF_Y, OCT_OFF_Z)));
    float pre_eff_z = fabsf(rot.c0.z) * OCT_HX + fabsf(rot.c1.z) * OCT_HY + fabsf(rot.c2.z) * OCT_HZ;
    int roof_near_floor = (!on_ground && !is_flipping && rot.c2.z < 0.08f
        && pre_obb_c.z <= pre_eff_z + 4.5f && fabsf(vel.z) < 45.0f
        && (!has_jumped || !can_flip || air_time_jump > 0.25f || rot.c2.z < -0.35f)) ? 1 : 0;

    int jump_fired = 0;
    if (on_ground) {
        if (jump_pressed) {
            vel = vadd(vel, vmul(rot.c2, CAR_JUMP_VEL + CAR_JUMP_ACCEL * CAR_JUMP_PRE_MIN_SCALE * dt));
            on_ground = 0;
            // NOTE: keep `contact_count` at its tick-start value for the air-control gate
            // (RocketSim computes air torque from tick-start wheel contacts, before the jump);
            // only the reported wheels_on_surface becomes 0, matching CPU car.rs.
            jump_fired = 1;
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

        // RocketSim _UpdateAutoFlip: near-floor chassis contact + roof-down (up.z < -0.5,
        // preventing nose-stand gimbal-lock misfires) + |roll| > 2.8 rad + jump press
        // -> impulse 200 along -up, timer 0.4*|roll|/pi, constant 50 rad/s^2 roll torque.
        float roll_now = atan2f(rot.c1.z, rot.c2.z);
        if (roof_near_floor && jump_pressed && autoflip_timer <= 0.0f
            && rot.c2.z < -0.5f && fabsf(roll_now) > CAR_AUTOFLIP_ROLL_THRESH) {
            vel = vsub(vel, vmul(rot.c2, CAR_AUTOFLIP_IMPULSE));
            is_flipping = 0;
            // Expire any prior flip instead of resetting to 0.0 so finishing auto-flip
            // never re-triggers a phantom second dodge-torque spiral when has_flipped == 1.
            flip_time = 0.65 + 0.30;
            flip_tq = v3(0.0f, 0.0f, 0.0f);
            is_holding_jump = 0;
            autoflip_timer = (double)CAR_AUTOFLIP_TIME * ((double)fabsf(roll_now) / 3.14159265358979323846);
            // Y-left frame: correcting roll theta needs local roll rate of sign -theta.
            autoflip_scale = (roll_now > 0.0f) ? -1.0f : 1.0f;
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

    // 4. Gravity + RocketSim sticky force: scale = 0.5 + (full_stick ? (1-|n.z|) : 0)
    if (on_ground) {
        int boost_fuel_sticky = ((ctrl_boost || (is_boosting && boost_time < 0.1))
            && (unlimited_boost || boost > 0.05f)) ? 1 : 0;
        float real_th = boost_fuel_sticky ? 1.0f : ctrl_th;
        int full_stick = (fabsf(real_th) > 0.01f
            || fabsf(vdot(vel, rot.c0)) > STICKY_FULL_SPEED) ? 1 : 0;
        float sticky_scale = STICKY_BASE_SCALE
            + (full_stick ? (1.0f - fabsf(surf_n.z)) : 0.0f);
        float sticky = -GRAVITY_Z * sticky_scale;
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
        V3 local_ang = m3_tmul_v(rot, ang_vel);
        float max_ang_vel = CAR_MAX_ANG;
        int was_auto_flipping = (autoflip_timer > 0.0) ? 1 : 0;

        float roll_in = (fabsf(ctrl_ro) > 0.05f) ? ctrl_ro : (ctrl_hb ? ctrl_ya : 0.0f);
        float yaw_in = (ctrl_hb && fabsf(ctrl_ro) <= 0.05f) ? 0.0f : ctrl_ya;

        double flip_total = 0.65 + 0.30;
        // RocketSim: stick air control & air throttle require ZERO wheels in contact.
        int air_control_ok = (contact_count == 0) ? 1 : 0;
        if (autoflip_timer > 0.0) {
            autoflip_timer = fmax(0.0, autoflip_timer - dt_d);
            local_ang.x += autoflip_scale * CAR_AUTOFLIP_TORQUE * dt;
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
                    if (air_control_ok) {
                        local_ang.x = exp_axis(local_ang.x, roll_in * AIR_ACCEL_ROLL, AIR_DAMP_ROLL, dt);
                        local_ang.y = exp_axis(local_ang.y, ctrl_pi * AIR_ACCEL_PITCH, AIR_DAMP_PITCH * (1.0f - fabsf(ctrl_pi)), dt);
                        local_ang.z = exp_axis(local_ang.z, -yaw_in * AIR_ACCEL_YAW, AIR_DAMP_YAW * (1.0f - fabsf(yaw_in)), dt);
                    }
                } else if (is_flipping) {
                    float cancel = flip_cancel_scale(flip_tq.y, ctrl_pi);
                    if (fabsf(flip_tq.x) > 0.05f) local_ang.x += flip_tq.x * 260.0f * dt;
                    else if (air_control_ok) local_ang.x = exp_axis(local_ang.x, roll_in * AIR_ACCEL_ROLL, AIR_DAMP_ROLL, dt);

                    if (fabsf(flip_tq.y) > 0.05f) {
                        if (cancel < 0.05f) {
                            if (air_control_ok) local_ang.y *= expf(-36.0f * dt);
                        } else {
                            local_ang.y += flip_tq.y * 224.0f * cancel * dt;
                        }
                    } else if (air_control_ok) {
                        local_ang.y = exp_axis(local_ang.y, ctrl_pi * AIR_ACCEL_PITCH, AIR_DAMP_PITCH * (1.0f - fabsf(ctrl_pi)), dt);
                    }
                    if (air_control_ok) local_ang.z = exp_axis(local_ang.z, -yaw_in * AIR_ACCEL_YAW, AIR_DAMP_YAW * (1.0f - fabsf(yaw_in)), dt);
                } else {
                    if (air_control_ok) local_ang.x = exp_axis(local_ang.x, roll_in * AIR_ACCEL_ROLL, AIR_DAMP_ROLL, dt);
                    if (fabsf(flip_tq.y) > 0.05f && air_control_ok) {
                        float cancel = flip_cancel_scale(flip_tq.y, ctrl_pi);
                        if (cancel < 0.25f) local_ang.y *= expf(-24.0f * dt);
                        else local_ang.y *= expf(-AIR_DAMP_PITCH * dt);
                    } else if (air_control_ok) {
                        local_ang.y = exp_axis(local_ang.y, ctrl_pi * AIR_ACCEL_PITCH, AIR_DAMP_PITCH * (1.0f - fabsf(ctrl_pi)), dt);
                    }
                    if (air_control_ok) local_ang.z = exp_axis(local_ang.z, -yaw_in * AIR_ACCEL_YAW, AIR_DAMP_YAW * (1.0f - fabsf(yaw_in)), dt);
                }
            }
        } else {
            is_flipping = 0;
            if (roof_near_floor && rot.c2.z < -0.7f && fabsf(roll_in) > 0.1f && vel.z < 12.0f) {
                vel.z += 160.0f * dt;
            }
            if (air_control_ok) {
                local_ang.x = exp_axis(local_ang.x, roll_in * AIR_ACCEL_ROLL, AIR_DAMP_ROLL, dt);
                local_ang.y = exp_axis(local_ang.y, ctrl_pi * AIR_ACCEL_PITCH, AIR_DAMP_PITCH * (1.0f - fabsf(ctrl_pi)), dt);
                local_ang.z = exp_axis(local_ang.z, -yaw_in * AIR_ACCEL_YAW, AIR_DAMP_YAW * (1.0f - fabsf(yaw_in)), dt);
            }
        }

        // Bullet contact-torque / btRaycastVehicle partial-wheel suspension substitutes
        // (1:1 mirror of car.rs: active on normal landings and post-flip tail [0.65, 0.95),
        // strictly suppressed during active flip torque, auto-flip, and jump takeoff tick).
        if (!was_auto_flipping && autoflip_timer <= 0.0 && !is_flipping && !jump_fired) {
            if (contact_count >= 1) {
                V3 n_w = vnorm_or(avg_normal, v3(0.0f, 0.0f, 1.0f));
                if (vdot(rot.c2, n_w) > 0.55f) {
                    V3 lvl_local = m3_tmul_v(rot, vcross(rot.c2, n_w));
                    local_ang.x = exp_axis(local_ang.x, clampf(lvl_local.x * 48.0f, -38.0f, 38.0f), 8.0f, dt);
                    local_ang.y = exp_axis(local_ang.y, clampf(lvl_local.y * 44.0f, -34.0f, 34.0f), 8.0f, dt);
                    float vn_w = vdot(vel, n_w);
                    if (vn_w < 0.0f) {
                        float absorb = 1.0f - expf(-18.0f * dt);
                        vel = vsub(vel, vmul(n_w, vn_w * absorb));
                    }
                }
            } else {
                int chassis_floor = (pre_obb_c.z <= pre_eff_z + 3.0f && vel.z < 60.0f) ? 1 : 0;
                if (chassis_floor) {
                    float uz = rot.c2.z;
                    if (uz > -0.08f && uz < 0.996f) {
                        float right_z = -rot.c1.z;
                        if (fabsf(roll_in) < 0.15f || uz < 0.55f || right_z * roll_in > 0.0f) {
                            local_ang.x += clampf(right_z * 3.0f, -1.0f, 1.0f) * 26.0f * dt;
                        }
                        if (fabsf(ctrl_pi) < 0.15f || uz < 0.55f || rot.c0.z * ctrl_pi > 0.0f) {
                            local_ang.y += clampf(rot.c0.z * 2.8f, -1.0f, 1.0f) * 24.0f * dt;
                        }
                    } else if (uz <= -0.08f && uz > -0.992f && fabsf(vel.z) < 60.0f) {
                        V3 tip_local = m3_tmul_v(rot, vcross(rot.c2, v3(0.0f, 0.0f, -1.0f)));
                        float tx = clampf(tip_local.x * 3.0f, -1.0f, 1.0f) * 14.0f;
                        float ty = clampf(tip_local.y * 3.0f, -1.0f, 1.0f) * 14.0f;
                        if (fabsf(roll_in) < 0.15f) {
                            local_ang.x = exp_axis(local_ang.x, tx, 5.0f, dt);
                        } else {
                            local_ang.x += tx * dt;
                        }
                        if (fabsf(ctrl_pi) < 0.15f) {
                            local_ang.y = exp_axis(local_ang.y, ty, 5.0f, dt);
                        } else {
                            local_ang.y += ty * dt;
                        }
                    }
                }
            }
        }

        // RocketSim: air throttle inside doAirControl (0 wheels, no autoflip, no active flip torque).
        int active_flip_torque = (is_flipping && vlen_sq(flip_tq) >= 0.01f) ? 1 : 0;
        if (air_control_ok && !was_auto_flipping && !active_flip_torque) {
            vel = vadd(vel, vmul(fwd, ctrl_th * CAR_THROTTLE_AIR_ACCEL * dt));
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

    // 7. Speed cap & supersonic hysteresis (RocketSim count-up: 2100-maintain only in first second)
    vel = vclamp_len(vel, CAR_MAX_SPD);
    float spd = vlen(vel);
    if (is_supersonic && supersonic_timer < (double)CAR_SUPERSONIC_GRACE) {
        is_supersonic = (spd >= CAR_SUPERSONIC_EXIT) ? 1 : 0;
    } else {
        is_supersonic = (spd >= CAR_SUPERSONIC_ENTER) ? 1 : 0;
    }
    if (is_supersonic) {
        supersonic_timer += dt_d;
    } else {
        supersonic_timer = 0.0;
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
                // RocketSim CARWORLD_COLLISION_RESTITUTION = 0.3 on pure chassis/wall/roof
                // impacts; cushion upright grazes where 1-2 wheel springs already catch the car.
                float impact = -vn;
                float up_dot = vdot(hits[i].n, rot.c2);
                float eff_rest = (!on_ground && !jump_fired && contact_count >= 1 && up_dot > 0.55f)
                    ? ((contact_count >= 2 && up_dot > 0.70f) ? 0.0f : 0.08f)
                    : CAR_WORLD_REST;
                vel = vsub(vel, vmul(hits[i].n, vn * (1.0f + eff_rest)));
                if (!on_ground) {
                    // Combined CARWORLD_COLLISION_FRICTION = 0.3 (was heuristic 0.04/0.10/0.28)
                    V3 v_tan = vsub(vel, vmul(hits[i].n, vdot(vel, hits[i].n)));
                    float tan_s = vlen(v_tan);
                    if (tan_s > 1e-4f) {
                        float j_n = (1.0f + eff_rest) * impact;
                        float j_fric = fminf(CAR_WORLD_FRIC * j_n, tan_s * 0.65f);
                        vel = vsub(vel, vmul(v_tan, j_fric / tan_s));
                    }
                    if (impact > 60.0f) {
                        float damp = clampf((impact - 60.0f) / 1400.0f, 0.0f, 0.35f);
                        ang_vel = vmul(ang_vel, 1.0f - damp);
                    }
                    if (!is_flipping && autoflip_timer <= 0.0 && !jump_fired
                        && contact_count == 0 && up_dot > 0.35f && impact > 40.0f) {
                        V3 lvl_local = m3_tmul_v(rot, vcross(rot.c2, hits[i].n));
                        V3 la = m3_tmul_v(rot, ang_vel);
                        float sc = impact / 220.0f;
                        la.x += clampf(lvl_local.x * sc, -2.2f, 2.2f);
                        la.y += clampf(lvl_local.y * sc, -2.2f, 2.2f);
                        ang_vel = m3_mul_v(rot, vclamp_len(la, CAR_MAX_ANG));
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

    unsigned int wheels_reported = jump_fired ? 0u : ((unsigned int)contact_count & 7u);
    unsigned int new_fl = CF_ACTIVE | (wheels_reported << 16);
    if (on_ground) new_fl |= CF_ON_GROUND;
    if (has_jumped) new_fl |= CF_HAS_JUMPED;
    if (is_holding_jump) new_fl |= CF_IS_HOLDING_JUMP;
    if (has_double_jumped) new_fl |= CF_HAS_DOUBLE_JUMP;
    if (has_flipped) new_fl |= CF_HAS_FLIPPED;
    if (can_flip) new_fl |= CF_CAN_FLIP;
    if (is_flipping) new_fl |= CF_IS_FLIPPING;
    if (prev_jump) new_fl |= CF_PREV_JUMP;
    if (got_flip_reset) new_fl |= CF_GOT_FLIP_RESET;
    if (has_flip_reset) new_fl |= CF_HAS_FLIP_RESET;
    if (is_boosting) new_fl |= CF_IS_BOOSTING;
    if (is_supersonic) new_fl |= CF_IS_SUPERSONIC;
    car_flags[cidx] = new_fl;
}

// RocketSim BUMP_VEL_AMOUNT_GROUND/AIR_CURVE {0:5/6, 1400:1100|1390, 2200:1530|1945}
__device__ __forceinline__ float bump_vel_curve_dev(float speed, int vic_ground) {
    float mid = vic_ground ? 1100.0f : 1390.0f;
    float hi = vic_ground ? 1530.0f : 1945.0f;
    float lo = 5.0f / 6.0f;
    if (speed <= 0.0f) return lo;
    if (speed < 1400.0f) return lo + (mid - lo) * (speed / 1400.0f);
    if (speed < 2200.0f) return mid + (hi - mid) * ((speed - 1400.0f) / 800.0f);
    return hi;
}
// RocketSim BUMP_UPWARD_VEL_AMOUNT_CURVE {0:2/6, 1400:278, 2200:417}
__device__ __forceinline__ float bump_up_curve_dev(float speed) {
    float lo = 2.0f / 6.0f;
    if (speed <= 0.0f) return lo;
    if (speed < 1400.0f) return lo + (278.0f - lo) * (speed / 1400.0f);
    if (speed < 2200.0f) return 278.0f + (417.0f - 278.0f) * ((speed - 1400.0f) / 800.0f);
    return 417.0f;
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
            if (dx * dx + dy * dy < r * r && fabsf(cp.z - PAD_Z[p]) < PAD_CYL_H) {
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

                    // RocketSim _BtCallback_OnCarCarCollision: test both directions; attacker
                    // must close faster than victim flees, front-bumper contact (local x > 64.5),
                    // 0.25 s attacker cooldown; supersonic + opposing team = demo, else bump curves.
                    for (int dir = 0; dir < 2; ++dir) {
                        int ai = dir ? j : i;
                        int vi2 = dir ? i : j;
                        int ca = a * 6 + ai;
                        int cv = a * 6 + vi2;
                        unsigned int fa = car_flags[ca];
                        unsigned int fv = car_flags[cv];
                        if ((fa & CF_ACTIVE) == 0u || (fa & CF_IS_DEMOLISHED) != 0u) continue;
                        if ((fv & CF_ACTIVE) == 0u || (fv & CF_IS_DEMOLISHED) != 0u) continue;
                        float* sca = car_scalars + ca * CS_STRIDE;
                        if (sca[CS_BUMP_READY_AT] > now) continue;
                        V3 pa = v3(car_pos[ca*3+0], car_pos[ca*3+1], car_pos[ca*3+2]);
                        V3 pv = v3(car_pos[cv*3+0], car_pos[cv*3+1], car_pos[cv*3+2]);
                        V3 va = v3(car_vel[ca*3+0], car_vel[ca*3+1], car_vel[ca*3+2]);
                        V3 vv = v3(car_vel[cv*3+0], car_vel[cv*3+1], car_vel[cv*3+2]);
                        V3 delta = vsub(pv, pa);
                        if (vdot(va, delta) <= 0.0f) continue;
                        V3 vel_dir = vnorm_or(va, v3(0,0,0));
                        V3 dir_to = vnorm_or(delta, v3(0,0,0));
                        if (vlen_sq(vel_dir) < 1e-8f || vlen_sq(dir_to) < 1e-8f) continue;
                        float speed_towards = vdot(va, dir_to);
                        float other_away = vdot(vv, vel_dir);
                        if (speed_towards <= other_away) continue;
                        M3 ra = load_rot(car_rot, ca);
                        M3 rv = load_rot(car_rot, cv);
                        V3 att_off = v3(OCT_OFF_X, OCT_OFF_Y, OCT_OFF_Z);
                        V3 att_obb_c = vadd(pa, m3_mul_v(ra, att_off));
                        V3 vic_obb_c = vadd(pv, m3_mul_v(rv, att_off));
                        V3 rel_local = m3_tmul_v(ra, vsub(vic_obb_c, att_obb_c));
                        float local_contact_x = clampf(rel_local.x, -OCT_HX, OCT_HX);
                        float local_dir_x = vdot(dir_to, ra.c0);
                        if (OCT_OFF_X + local_contact_x <= BUMP_MIN_FWD || local_dir_x <= 0.35f) continue;
                        int same_team = ((ai < 3) == (vi2 < 3)) ? 1 : 0;
                        if ((fa & CF_IS_SUPERSONIC) && !same_team) {
                            car_flags[cv] |= CF_IS_DEMOLISHED;
                            car_scalars[cv * CS_STRIDE + CS_RESPAWN_AT] = now + DEMO_RESPAWN_TIME;
                            car_timers[cv * CT_STRIDE + CT_RESPAWN_AT] = (double)now + 3.0;
                            car_events[ca * CE_STRIDE + CE_DEMO_INFLICTED] += 1.0f;
                            car_events[cv * CE_STRIDE + CE_WAS_DEMOED] += 1.0f;
                        } else {
                            int vic_ground = (fv & CF_ON_GROUND) ? 1 : 0;
                            float base = bump_vel_curve_dev(speed_towards, vic_ground);
                            float up_amt = bump_up_curve_dev(speed_towards);
                            V3 hit_up = vic_ground ? rv.c2 : v3(0,0,1);
                            V3 nvel = vadd(vv, vadd(vmul(vel_dir, base), vmul(hit_up, up_amt)));
                            car_vel[cv*3+0] = nvel.x; car_vel[cv*3+1] = nvel.y; car_vel[cv*3+2] = nvel.z;
                        }
                        sca[CS_BUMP_READY_AT] = now + BUMP_COOLDOWN;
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
            float eff_e = (impact < BALL_REST_THRESH) ? 0.0f : BALL_REST;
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
            // Bullet car-ball: e=0, mass ratio 180/210; full momentum-conserving car recoil.
            float base_j = approaching * (CAR_MASS / (CAR_MASS + BALL_MASS));
            bv = vadd(bv, vmul(normal, base_j));
            V3 recoil = vmul(normal, base_j * (BALL_MASS / CAR_MASS));
            if (on_gnd && recoil.z < 0.0f) recoil.z = 0.0f;
            cv = vsub(cv, recoil);
            car_vel[cidx*3+0] = cv.x; car_vel[cidx*3+1] = cv.y; car_vel[cidx*3+2] = cv.z;
        }

        float extra_vel = 0.0f;
        // RocketSim Ball::_OnHit: fires when capped relative COM speed > 0 and cooldown elapsed.
        if (now + 1e-6f >= sc[CS_EXTRA_FORCE_AT] && rel_spd > 0.0f) {
            // Exact RocketSim order: z-scale, normalize, then forward-projection removal.
            V3 raw_dir = vsub(bp, cp);
            V3 scaled = v3(raw_dir.x, raw_dir.y, raw_dir.z * BALL_EXTRA_Z_SCALE);
            V3 hit_dir = vnorm_or(scaled, normal);
            V3 fwd_adj = vmul(rot.c0, vdot(hit_dir, rot.c0) * (1.0f - BALL_EXTRA_FWD_SCALE));
            V3 dir_to_ball = vnorm_or(vsub(hit_dir, fwd_adj), normal);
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
        if (bp.y > GOAL_SCORE_Y + BALL_R) goal = 1;
        else if (bp.y < -(GOAL_SCORE_Y + BALL_R)) goal = -1;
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
