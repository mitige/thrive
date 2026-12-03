//! End-to-end GPU-resident Active Vision (`110°` FOV + `Arena::raycast_surface` occlusion +
//! `ObjectPermanenceCache` + Dual-Channel Perception Delay Ring), `Profile::elite()` / `Profile::machine()`
//! SCAN Neuromuscular Motor Controller, Canonical 28-Entity (32-padded) Observation Tokenizer
//! (exact `KS-5` post-inversion X-mirror symmetry), and Beta+Masked-Bernoulli Actor Sampler.
//!
//! Zero `#include`, zero float atomics, `arch="compute_86"`, `use_fast_math=false`.

use anyhow::{Context, Result, ensure};
use cudarc::driver::{CudaFunction, CudaSlice, LaunchConfig, PushKernelArg};
use std::sync::Arc;
use thrive_brain::{ACTOR_BIN, ACTOR_CONT, ACTOR_OUT, BrainInputBatch, D_MODEL};
use thrive_cuda::CudaEnv;
use thrive_sim::{GpuArenaBatch, MAX_CARS_PER_ARENA};

pub const DELAY_RING_CAP: usize = 32;
pub const CAM_STATE_STRIDE: usize = 16;
pub const OWN_GLIDE_STRIDE: usize = 9;
pub const SEEN_BALL_STRIDE: usize = 14;
pub const SEEN_CAR_STRIDE: usize = 26;
pub const SEEN_PAD_STRIDE: usize = 5;
pub const MOTOR_PERSONA_STRIDE: usize = 8;
pub const MOTOR_AXIS_STRIDE: usize = 16;
pub const MOTOR_OSC_STRIDE: usize = 4;
pub const MOTOR_BTN_STRIDE: usize = 6;
pub const MOTOR_META_STRIDE: usize = 16;
pub const WM_SLOT_STRIDE: usize = 52; // valid, is_cue, age, conf, feat[48]
pub const WM_NUM_SLOTS: usize = 7;

pub const GPU_OBS_MOTOR_CU: &str = r#"
// =========================================================================
// Constants matching thrive-sim, thrive-vision, thrive-motor, thrive-obs
// =========================================================================
#define MAX_CARS 6
#define NUM_PADS 34
#define RING_CAP 32
#define PARITY_DT 0.008333333333333333f
#define GRAVITY_Z -650.0f
#define TAU_F 6.2831853071795864769f
#define PI_F  3.1415926535897932385f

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
#define CAR_MAX_SPD 2300.0f
#define CAR_MAX_ANG 5.5f
#define CAR_BOOST_MAX 100.0f

#define OCT_HX 59.005f
#define OCT_HY 42.10f
#define OCT_HZ 18.08f
#define OCT_OFF_X 13.88f
#define OCT_OFF_Y 0.0f
#define OCT_OFF_Z 20.75f

// Car flags (identical to GpuArenaBatch)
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

// Car scalar offsets (identical to GpuArenaBatch)
#define CS_BOOST 0
#define CS_WHEELS_AVG 1
#define CS_HB_BLEND 2
#define CS_JUMP_TIME 3
#define CS_FLIP_TIMER 4
#define CS_FLIP_TIME 5
#define CS_AIR_TIME_JUMP 6
#define CS_BOOST_TIME 7
#define CS_RESPAWN_AT 11
#define CS_STRIDE 16

// Strides for vision/motor state
#define CAM_STRIDE 16
#define GLIDE_STRIDE 9
#define SBALL_STRIDE 14
#define SCAR_STRIDE 26
#define SPAD_STRIDE 5
#define MPERS_STRIDE 8
#define MAXIS_STRIDE 16
#define MOSC_STRIDE 4
#define MBTN_STRIDE 6
#define MMETA_STRIDE 16
#define WM_STRIDE 52
#define WM_SLOTS 7

#define N_TOKENS 32
#define ENC_IN_DIM 68
#define ACTOR_CONT 6
#define ACTOR_BIN 5
#define ACTOR_OUT 17

// Canonical 34 Soccar boost pads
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
__constant__ int MIRROR_X_PAD_MAP[34] = {
    0, 2, 1, 4, 3, 6, 5, 7, 9, 8, 11, 10, 14, 13, 12, 18, 17, 16, 15, 21, 20, 19,
    23, 22, 25, 24, 26, 28, 27, 30, 29, 32, 31, 33
};
__constant__ int BIG_PAD_IDX[6] = { 3, 4, 15, 18, 29, 30 };

struct V3 { float x, y, z; };
struct M3 { V3 c0, c1, c2; };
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
__device__ __forceinline__ V3 vlerp(V3 a, V3 b, float t) {
    return v3(a.x + (b.x - a.x) * t, a.y + (b.y - a.y) * t, a.z + (b.z - a.z) * t);
}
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
__device__ __forceinline__ float czero(float v) {
    return (v == 0.0f) ? 0.0f : v;
}
__device__ __forceinline__ M3 m3_from_cols(V3 c0, V3 c1, V3 c2) {
    M3 m; m.c0 = c0; m.c1 = c1; m.c2 = c2; return m;
}
__device__ __forceinline__ V3 m3_mul_v(M3 m, V3 v) {
    return vadd(vadd(vmul(m.c0, v.x), vmul(m.c1, v.y)), vmul(m.c2, v.z));
}
__device__ __forceinline__ V3 m3_tmul_v(M3 m, V3 v) {
    return v3(vdot(m.c0, v), vdot(m.c1, v), vdot(m.c2, v));
}
__device__ __forceinline__ M3 load_rot(const float* r) {
    return m3_from_cols(v3(r[0], r[1], r[2]), v3(r[3], r[4], r[5]), v3(r[6], r[7], r[8]));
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
__device__ __forceinline__ float sm64_normal(unsigned long long& state) {
    float u1 = fmaxf(sm64_f32(state), 1e-7f);
    float u2 = sm64_f32(state);
    return sqrtf(-2.0f * logf(u1)) * cosf(TAU_F * u2);
}

// =========================================================================
// Exact C1 Soccar Arena SDF, Sphere Collision & Raycast (matching arena.rs)
// =========================================================================
__device__ __forceinline__ bool in_goal_opening_xy(V3 p) {
    return (fabsf(p.x) < GOAL_HALF_W - 2.0f) && (p.z < GOAL_H - 2.0f);
}

__device__ __forceinline__ void perimeter_wall_clearance_xy(V3 p, float& d_wall, V3& n_wall, bool& faces_back) {
    float dx_p = FIELD_HALF_W - p.x;
    float dx_n = p.x + FIELD_HALF_W;
    float dy_p = FIELD_HALF_L - p.y;
    float dy_n = p.y + FIELD_HALF_L;

    d_wall = dx_p; n_wall = v3(-1.0f, 0.0f, 0.0f); faces_back = false;
    if (dx_n < d_wall) { d_wall = dx_n; n_wall = v3(1.0f, 0.0f, 0.0f); faces_back = false; }
    if (dy_p < d_wall) { d_wall = dy_p; n_wall = v3(0.0f, -1.0f, 0.0f); faces_back = true; }
    if (dy_n < d_wall) { d_wall = dy_n; n_wall = v3(0.0f, 1.0f, 0.0f); faces_back = true; }

    float corner_c = (FIELD_HALF_W + FIELD_HALF_L) - CORNER_BEVEL;
    float inv_s2 = 0.70710678f;
    float sx[4] = { 1.0f, -1.0f, 1.0f, -1.0f };
    float sy[4] = { 1.0f,  1.0f,-1.0f, -1.0f };
    for (int i = 0; i < 4; ++i) {
        float d = (corner_c - (sx[i] * p.x + sy[i] * p.y)) * inv_s2;
        if (d < d_wall) {
            d_wall = d;
            n_wall = v3(-sx[i] * inv_s2, -sy[i] * inv_s2, 0.0f);
            faces_back = false;
        }
    }
}

__device__ void arena_sdf_clearance_and_normal(V3 pos, float& best_d, V3& best_n) {
    bool in_gm = in_goal_opening_xy(pos);
    bool deep = (fabsf(pos.y) > FIELD_HALF_L + 10.0f) && in_gm;
    best_d = 1e30f;
    best_n = v3(0, 0, 1);

    if (deep) {
        float d;
        d = pos.z; if (d < best_d) { best_d = d; best_n = v3(0, 0, 1); }
        d = GOAL_H - pos.z; if (d < best_d) { best_d = d; best_n = v3(0, 0, -1); }
        d = GOAL_HALF_W - pos.x; if (d < best_d) { best_d = d; best_n = v3(-1, 0, 0); }
        d = pos.x + GOAL_HALF_W; if (d < best_d) { best_d = d; best_n = v3(1, 0, 0); }
        float max_y = FIELD_HALF_L + GOAL_DEPTH;
        d = max_y - pos.y; if (d < best_d) { best_d = d; best_n = v3(0, -1, 0); }
        d = pos.y + max_y; if (d < best_d) { best_d = d; best_n = v3(0, 1, 0); }
    } else {
        float d_wall; V3 n_wall; bool faces_back;
        perimeter_wall_clearance_xy(pos, d_wall, n_wall, faces_back);
        bool wall_open = faces_back && in_gm;
        float r_c = FLOOR_COVE_R;
        bool in_fc = (!wall_open) && (pos.z < r_c) && (d_wall < r_c);
        bool in_cc = (!wall_open) && (pos.z > FIELD_CEIL_Z - r_c) && (d_wall < r_c);
        if (in_fc) {
            float u = r_c - d_wall;
            float v = r_c - pos.z;
            float rad = fmaxf(sqrtf(u * u + v * v), 1e-4f);
            V3 n = vnorm_or(vadd(vmul(n_wall, u / rad), v3(0, 0, v / rad)), v3(0, 0, 1));
            float d = r_c - rad;
            if (d < best_d) { best_d = d; best_n = n; }
        } else if (in_cc) {
            float u = r_c - d_wall;
            float v = pos.z - (FIELD_CEIL_Z - r_c);
            float rad = fmaxf(sqrtf(u * u + v * v), 1e-4f);
            V3 n = vnorm_or(vsub(vmul(n_wall, u / rad), v3(0, 0, v / rad)), v3(0, 0, -1));
            float d = r_c - rad;
            if (d < best_d) { best_d = d; best_n = n; }
        } else {
            float d;
            d = pos.z; if (d < best_d) { best_d = d; best_n = v3(0, 0, 1); }
            d = FIELD_CEIL_Z - pos.z; if (d < best_d) { best_d = d; best_n = v3(0, 0, -1); }
            if (!wall_open && d_wall < best_d) { best_d = d_wall; best_n = n_wall; }
        }
        if (wall_open && fabsf(pos.y) > FIELD_HALF_L - 200.0f) {
            float d;
            d = GOAL_H - pos.z; if (d < best_d) { best_d = d; best_n = v3(0, 0, -1); }
            d = GOAL_HALF_W - pos.x; if (d < best_d) { best_d = d; best_n = v3(-1, 0, 0); }
            d = pos.x + GOAL_HALF_W; if (d < best_d) { best_d = d; best_n = v3(1, 0, 0); }
        }
    }

    float gys[2] = { -FIELD_HALF_L, FIELD_HALF_L };
    float pxs[2] = { -GOAL_HALF_W, GOAL_HALF_W };
    for (int gi = 0; gi < 2; ++gi) {
        float gy = gys[gi];
        float cx = clampf(pos.x, -GOAL_HALF_W, GOAL_HALF_W);
        V3 diff = vsub(pos, v3(cx, gy, GOAL_H));
        float dist = vlen(diff);
        if (dist > 1e-4f && dist - GOAL_POST_R < best_d) {
            best_d = dist - GOAL_POST_R;
            best_n = vmul(diff, 1.0f / dist);
        }
        for (int pi = 0; pi < 2; ++pi) {
            float cz = clampf(pos.z, 0.0f, GOAL_H);
            V3 dp = vsub(pos, v3(pxs[pi], gy, cz));
            float distp = vlen(dp);
            if (distp > 1e-4f && distp - GOAL_POST_R < best_d) {
                best_d = distp - GOAL_POST_R;
                best_n = vmul(dp, 1.0f / distp);
            }
        }
    }
}

__device__ int arena_collide_sphere(V3 pos, float radius, SurfHit* hits) {
    int cnt = 0;
    bool in_gm = in_goal_opening_xy(pos);
    bool deep = (fabsf(pos.y) > FIELD_HALF_L + 10.0f) && in_gm;
    if (deep) {
        if (pos.z < radius && cnt < 8) { hits[cnt++] = { radius - pos.z, v3(0,0,1), v3(pos.x, pos.y, 0.0f) }; }
        if (pos.z + radius > GOAL_H && cnt < 8) { hits[cnt++] = { pos.z + radius - GOAL_H, v3(0,0,-1), v3(pos.x, pos.y, GOAL_H) }; }
        if (pos.x + radius > GOAL_HALF_W && cnt < 8) { hits[cnt++] = { pos.x + radius - GOAL_HALF_W, v3(-1,0,0), v3(GOAL_HALF_W, pos.y, pos.z) }; }
        if (pos.x - radius < -GOAL_HALF_W && cnt < 8) { hits[cnt++] = { -GOAL_HALF_W - (pos.x - radius), v3(1,0,0), v3(-GOAL_HALF_W, pos.y, pos.z) }; }
        float max_y = FIELD_HALF_L + GOAL_DEPTH;
        if (pos.y + radius > max_y && cnt < 8) { hits[cnt++] = { pos.y + radius - max_y, v3(0,-1,0), v3(pos.x, max_y, pos.z) }; }
        if (pos.y - radius < -max_y && cnt < 8) { hits[cnt++] = { -max_y - (pos.y - radius), v3(0,1,0), v3(pos.x, -max_y, pos.z) }; }
    } else {
        float d_wall; V3 n_wall; bool faces_back;
        perimeter_wall_clearance_xy(pos, d_wall, n_wall, faces_back);
        bool wall_open = faces_back && in_gm;
        bool in_fc = (!wall_open) && (pos.z < FLOOR_COVE_R) && (d_wall < FLOOR_COVE_R);
        bool in_cc = (!wall_open) && (pos.z > FIELD_CEIL_Z - CEIL_COVE_R) && (d_wall < CEIL_COVE_R);
        if (in_fc) {
            float u = FLOOR_COVE_R - d_wall;
            float v = FLOOR_COVE_R - pos.z;
            float rad = sqrtf(u * u + v * v);
            if (rad + radius > FLOOR_COVE_R && rad > 1e-4f && cnt < 8) {
                float pen = rad + radius - FLOOR_COVE_R;
                V3 n = vnorm_or(vadd(vmul(n_wall, u / rad), v3(0, 0, v / rad)), v3(0, 0, 1));
                hits[cnt++] = { pen, n, vsub(pos, vmul(n, radius - pen)) };
            }
        } else if (in_cc) {
            float u = CEIL_COVE_R - d_wall;
            float v = pos.z - (FIELD_CEIL_Z - CEIL_COVE_R);
            float rad = sqrtf(u * u + v * v);
            if (rad + radius > CEIL_COVE_R && rad > 1e-4f && cnt < 8) {
                float pen = rad + radius - CEIL_COVE_R;
                V3 n = vnorm_or(vsub(vmul(n_wall, u / rad), v3(0, 0, v / rad)), v3(0, 0, -1));
                hits[cnt++] = { pen, n, vsub(pos, vmul(n, radius - pen)) };
            }
        } else {
            if (pos.z < radius && cnt < 8) { hits[cnt++] = { radius - pos.z, v3(0,0,1), v3(pos.x, pos.y, 0.0f) }; }
            if (pos.z + radius > FIELD_CEIL_Z && cnt < 8) { hits[cnt++] = { pos.z + radius - FIELD_CEIL_Z, v3(0,0,-1), v3(pos.x, pos.y, FIELD_CEIL_Z) }; }
            if (!wall_open && d_wall < radius && cnt < 8) {
                float pen = radius - d_wall;
                hits[cnt++] = { pen, n_wall, vsub(pos, vmul(n_wall, d_wall)) };
            }
        }
        if (wall_open && fabsf(pos.y) + radius > FIELD_HALF_L) {
            if (pos.z + radius > GOAL_H && cnt < 8) { hits[cnt++] = { pos.z + radius - GOAL_H, v3(0,0,-1), v3(pos.x, pos.y, GOAL_H) }; }
            if (pos.x + radius > GOAL_HALF_W && cnt < 8) { hits[cnt++] = { pos.x + radius - GOAL_HALF_W, v3(-1,0,0), v3(GOAL_HALF_W, pos.y, pos.z) }; }
            if (pos.x - radius < -GOAL_HALF_W && cnt < 8) { hits[cnt++] = { -GOAL_HALF_W - (pos.x - radius), v3(1,0,0), v3(-GOAL_HALF_W, pos.y, pos.z) }; }
        }
    }
    float gys[2] = { -FIELD_HALF_L, FIELD_HALF_L };
    float pxs[2] = { -GOAL_HALF_W, GOAL_HALF_W };
    for (int gi = 0; gi < 2; ++gi) {
        float gy = gys[gi];
        float cx = clampf(pos.x, -GOAL_HALF_W, GOAL_HALF_W);
        V3 bar = v3(cx, gy, GOAL_H);
        V3 diff = vsub(pos, bar);
        float dist = vlen(diff);
        if (dist < radius + GOAL_POST_R && dist > 1e-4f && cnt < 8) {
            hits[cnt++] = { radius + GOAL_POST_R - dist, vmul(diff, 1.0f / dist), bar };
        }
        for (int pi = 0; pi < 2; ++pi) {
            float cz = clampf(pos.z, 0.0f, GOAL_H);
            V3 pt = v3(pxs[pi], gy, cz);
            V3 dp = vsub(pos, pt);
            float distp = vlen(dp);
            if (distp < radius + GOAL_POST_R && distp > 1e-4f && cnt < 8) {
                hits[cnt++] = { radius + GOAL_POST_R - distp, vmul(dp, 1.0f / distp), pt };
            }
        }
    }
    return cnt;
}

__device__ bool arena_raycast_surface(V3 origin, V3 dir, float max_dist, float& out_t) {
    float l2 = vlen_sq(dir);
    if (l2 < 1e-12f || max_dist <= 0.0f) return false;
    dir = vmul(dir, rsqrtf(l2));
    float probe_r = 2.0f;
    SurfHit hits[8];
    if (arena_collide_sphere(origin, probe_r, hits) > 0) {
        out_t = 0.0f;
        return true;
    }
    float step_len = max_dist * (1.0f / 16.0f);
    float prev_t = 0.0f;
    for (int i = 1; i <= 16; ++i) {
        float t = (float)i * step_len;
        if (arena_collide_sphere(vadd(origin, vmul(dir, t)), probe_r, hits) > 0) {
            float lo = prev_t, hi = t;
            for (int b = 0; b < 5; ++b) {
                float mid = 0.5f * (lo + hi);
                if (arena_collide_sphere(vadd(origin, vmul(dir, mid)), probe_r, hits) > 0) hi = mid;
                else lo = mid;
            }
            out_t = hi;
            return true;
        }
        prev_t = t;
    }
    return false;
}

// =========================================================================
// Exact Analytical Exponential-Drag Ballistic Advance & 3 TOI Slices
// =========================================================================
__device__ void advance_ballistic_drag_gpu(V3 pos, V3 vel, double dt, V3& out_p, V3& out_v) {
    if (dt <= 0.0) { out_p = pos; out_v = vel; return; }
    double k = (double)BALL_DRAG;
    double g_z = (double)GRAVITY_Z;
    double v_inf_z = g_z / k;
    double e = exp(-k * dt);
    double coeff = -expm1(-k * dt) / k;
    double vx0 = (double)vel.x, vy0 = (double)vel.y, vz0 = (double)vel.z;
    double vx1 = vx0 * e;
    double vy1 = vy0 * e;
    double vz1 = v_inf_z + (vz0 - v_inf_z) * e;
    double px1 = (double)pos.x + coeff * vx0;
    double py1 = (double)pos.y + coeff * vy0;
    double pz1 = (double)pos.z + v_inf_z * dt + coeff * (vz0 - v_inf_z);
    double spd2 = vx1*vx1 + vy1*vy1 + vz1*vz1;
    double maxs = (double)BALL_MAX_SPD;
    if (spd2 > maxs * maxs) {
        double sc = maxs / sqrt(spd2);
        vx1 *= sc; vy1 *= sc; vz1 *= sc;
    }
    out_p = v3((float)px1, (float)py1, (float)pz1);
    out_v = v3((float)vx1, (float)vy1, (float)vz1);
}

__device__ bool predict_ball_arena_toi(V3 p0, V3 v0, double max_horizon, double& out_t, V3& out_p, V3& out_v, V3& out_n) {
    double t = 0.0;
    V3 p = p0;
    V3 v = v0;
    for (int iter = 0; iter < 32; ++iter) {
        float d_sdf; V3 n;
        arena_sdf_clearance_and_normal(p, d_sdf, n);
        float gap = d_sdf - BALL_R;
        if (gap <= 1e-2f) {
            if (vdot(v, n) < -1.0f || gap < -1e-2f) {
                out_t = t; out_p = p; out_v = v; out_n = n;
                return true;
            }
            double step = fmin(0.004, max_horizon - t);
            if (step <= 1e-6) return false;
            V3 np, nv;
            advance_ballistic_drag_gpu(p, v, step, np, nv);
            p = np; v = nv; t += step;
            continue;
        }
        double rem = max_horizon - t;
        if (rem <= 1e-6) return false;
        double v_mag = (double)vlen(v);
        double v_upper = fmin((double)BALL_MAX_SPD, fmax(150.0, v_mag + 650.0 * fmin(rem, 0.5)));
        double dt_safe = fmin(rem, fmax(1e-4, (double)gap / v_upper));
        V3 np, nv;
        advance_ballistic_drag_gpu(p, v, dt_safe, np, nv);
        p = np; v = nv; t += dt_safe;
        if (t >= max_horizon) return false;
    }
    return false;
}

__device__ void resolve_ball_bounce_preview(V3& p, V3& v, V3& w) {
    SurfHit hits[8];
    int n_hits = arena_collide_sphere(p, BALL_R, hits);
    for (int i = 0; i < n_hits; ++i) {
        if (hits[i].pen <= 0.0f) continue;
        p = vadd(p, vmul(hits[i].n, hits[i].pen));
        float vn = vdot(v, hits[i].n);
        if (vn < 0.0f) {
            float impact = -vn;
            V3 v_norm = vmul(hits[i].n, vn);
            V3 v_tan = vsub(v, v_norm);
            V3 svel = vadd(v_tan, vcross(w, vmul(hits[i].n, -BALL_R)));
            float sspd = vlen(svel);
            float eff_r = (impact < 35.0f) ? 0.0f : BALL_REST;
            float j_n = (1.0f + eff_r) * impact;
            if (sspd > 1e-4f) {
                float j_tm = fminf((2.0f / 7.0f) * sspd, BALL_MU * j_n);
                V3 j_t = vmul(svel, j_tm / sspd);
                v = vsub(vsub(v_tan, j_t), vmul(v_norm, eff_r));
                V3 dw = vmul(vcross(hits[i].n, j_t), 1.0f / (0.4f * BALL_R));
                w = vclamp_len(vadd(w, dw), BALL_MAX_ANG);
            } else {
                v = vsub(v_tan, vmul(v_norm, eff_r));
            }
        }
    }
}

// =========================================================================
// Exact 110 deg Camera Projection & Visibility (matching camera.rs & frustum.rs)
// =========================================================================
struct Mat4Col { float m[16]; }; // column-major [col*4 + row]

__device__ __forceinline__ V3 sim_to_render_pos(V3 p) {
    return v3(p.x * 0.01f, p.z * 0.01f, -p.y * 0.01f);
}

__device__ void build_camera_vp(V3 eye_sim, V3 target_sim, float fov_deg, float aspect, Mat4Col& vp) {
    V3 eye = sim_to_render_pos(eye_sim);
    V3 cen = sim_to_render_pos(target_sim);
    V3 f = vnorm_or(vsub(cen, eye), v3(0, 0, -1));
    V3 s = vnorm_or(vcross(f, v3(0, 1, 0)), v3(1, 0, 0));
    V3 u = vcross(s, f);

    // View matrix (column-major)
    float V[16] = {
        s.x, u.x, -f.x, 0.0f,
        s.y, u.y, -f.y, 0.0f,
        s.z, u.z, -f.z, 0.0f,
        -vdot(s, eye), -vdot(u, eye), vdot(f, eye), 1.0f
    };

    float h_fov = clampf(fov_deg, 60.0f, 120.0f) * (PI_F / 180.0f);
    float v_fov = clampf(2.0f * atanf(tanf(h_fov * 0.5f) / fmaxf(aspect, 0.25f)), 0.45f, 1.65f);
    float ff = 1.0f / tanf(v_fov * 0.5f);
    float near_z = 0.15f, far_z = 450.0f;
    float inv_r = 1.0f / (near_z - far_z);

    // P * V
    float p00 = ff / fmaxf(aspect, 1e-4f);
    float p11 = ff;
    float p22 = far_z * inv_r;
    float p23 = -1.0f;
    float p32 = near_z * far_z * inv_r;

    for (int col = 0; col < 4; ++col) {
        float vx = V[col*4 + 0];
        float vy = V[col*4 + 1];
        float vz = V[col*4 + 2];
        float vw = V[col*4 + 3];
        vp.m[col*4 + 0] = p00 * vx;
        vp.m[col*4 + 1] = p11 * vy;
        vp.m[col*4 + 2] = p22 * vz + p32 * vw;
        vp.m[col*4 + 3] = p23 * vz;
    }
}

__device__ bool is_visible_with_vp(V3 eye_sim, const Mat4Col& vp, V3 target_sim, float clearance_uu) {
    if (!isfinite(target_sim.x) || !isfinite(target_sim.y) || !isfinite(target_sim.z)) return false;
    V3 r = sim_to_render_pos(target_sim);
    float cx = vp.m[0]*r.x + vp.m[4]*r.y + vp.m[8]*r.z  + vp.m[12];
    float cy = vp.m[1]*r.x + vp.m[5]*r.y + vp.m[9]*r.z  + vp.m[13];
    float cz = vp.m[2]*r.x + vp.m[6]*r.y + vp.m[10]*r.z + vp.m[14];
    float cw = vp.m[3]*r.x + vp.m[7]*r.y + vp.m[11]*r.z + vp.m[15];
    if (!isfinite(cw) || cw <= 1e-4f) return false;
    float iw = 1.0f / cw;
    float nx = cx * iw, ny = cy * iw, nz = cz * iw;
    if (nx < -1.0f || nx > 1.0f || ny < -1.0f || ny > 1.0f || nz < 0.0f || nz > 1.0f) return false;

    V3 diff = vsub(target_sim, eye_sim);
    float dist = vlen(diff);
    float ray_len = fmaxf(dist - fmaxf(clearance_uu, 12.0f), 0.0f);
    if (ray_len > 20.0f) {
        V3 dir = vmul(diff, 1.0f / dist);
        V3 start = vadd(eye_sim, vmul(dir, 8.0f));
        float test_len = fmaxf(ray_len - 8.0f, 0.0f);
        if (test_len > 4.0f) {
            // Exact convex-interior fast-path: the main Soccar arena bowl (|y| < FIELD_HALF_L - GOAL_POST_R - 4)
            // is strictly convex (only goal recesses / goalposts at |y| >= 5098 are non-convex). If both
            // segment endpoints lie strictly inside this convex bowl with zero probe collision, no interior
            // segment point can hit the arena boundary -> mathematically identical to full 16-step raycast!
            V3 seg_end = vadd(start, vmul(dir, test_len));
            const float CONVEX_Y_LIM = FIELD_HALF_L - GOAL_POST_R - 4.0f;
            if (fabsf(start.y) < CONVEX_Y_LIM && fabsf(seg_end.y) < CONVEX_Y_LIM) {
                SurfHit h0[8];
                if (arena_collide_sphere(start, 2.0f, h0) > 0) return false;
                if (arena_collide_sphere(seg_end, 2.0f, h0) > 0) return false;
                return true;
            }
            float hit_t;
            if (arena_raycast_surface(start, dir, test_len, hit_t)) {
                return false;
            }
        }
    }
    return true;
}

// =========================================================================
// Delay Ring Sampling & Reversal-Aware Steadiness (matching perception.rs)
// =========================================================================
__device__ bool ring_sample_entity(
    const float* r_time,
    const float* r_ent, // stride 6 per slot: [px, py, pz, vx, vy, vz]
    int head,
    int len,
    float query_t,
    V3& out_p,
    V3& out_v
) {
    if (len <= 0) return false;
    int newer = head;
    for (int back = 0; back < len; ++back) {
        int idx = (head + RING_CAP - back) % RING_CAP;
        float ti = r_time[idx];
        if (ti <= query_t) {
            if (back == 0) {
                out_p = v3(r_ent[idx*6+0], r_ent[idx*6+1], r_ent[idx*6+2]);
                out_v = v3(r_ent[idx*6+3], r_ent[idx*6+4], r_ent[idx*6+5]);
                return true;
            }
            float span = r_time[newer] - ti;
            float s = (span > 1e-6f) ? clampf((query_t - ti) / span, 0.0f, 1.0f) : 0.0f;
            V3 p0 = v3(r_ent[idx*6+0], r_ent[idx*6+1], r_ent[idx*6+2]);
            V3 p1 = v3(r_ent[newer*6+0], r_ent[newer*6+1], r_ent[newer*6+2]);
            V3 v0 = v3(r_ent[idx*6+3], r_ent[idx*6+4], r_ent[idx*6+5]);
            V3 v1 = v3(r_ent[newer*6+3], r_ent[newer*6+4], r_ent[newer*6+5]);
            out_p = vlerp(p0, p1, s);
            out_v = vlerp(v0, v1, s);
            return true;
        }
        newer = idx;
    }
    out_p = v3(r_ent[newer*6+0], r_ent[newer*6+1], r_ent[newer*6+2]);
    out_v = v3(r_ent[newer*6+3], r_ent[newer*6+4], r_ent[newer*6+5]);
    return true;
}

__device__ bool ring_estimate_car(
    const float* r_time,
    const float* r_cars_arena, // [RING_CAP * 6 * 6]
    int slot,
    int head,
    int len,
    float now,
    float delay,
    V3& out_p,
    V3& out_v
) {
    if (len <= 0) return false;
    int oldest_idx = (head + RING_CAP + 1 - len) % RING_CAP;
    float oldest = r_time[oldest_idx];
    float then = fmaxf(now - fmaxf(delay, 0.0f), oldest);

    // Sample at then
    int newer = head;
    bool found = false;
    V3 sp = v3(0,0,0), sv = v3(0,0,0);
    for (int back = 0; back < len; ++back) {
        int idx = (head + RING_CAP - back) % RING_CAP;
        float ti = r_time[idx];
        if (ti <= then) {
            const float* e0 = r_cars_arena + (idx * MAX_CARS + slot) * 6;
            if (back == 0) {
                sp = v3(e0[0], e0[1], e0[2]);
                sv = v3(e0[3], e0[4], e0[5]);
            } else {
                const float* e1 = r_cars_arena + (newer * MAX_CARS + slot) * 6;
                float span = r_time[newer] - ti;
                float s = (span > 1e-6f) ? clampf((then - ti) / span, 0.0f, 1.0f) : 0.0f;
                sp = vlerp(v3(e0[0], e0[1], e0[2]), v3(e1[0], e1[1], e1[2]), s);
                sv = vlerp(v3(e0[3], e0[4], e0[5]), v3(e1[3], e1[4], e1[5]), s);
            }
            found = true;
            break;
        }
        newer = idx;
    }
    if (!found) {
        const float* e = r_cars_arena + (newer * MAX_CARS + slot) * 6;
        sp = v3(e[0], e[1], e[2]);
        sv = v3(e[3], e[4], e[5]);
    }

    float span = fminf(0.040f, then - oldest);
    if (span < 0.010f) {
        out_p = sp; out_v = sv;
        return true;
    }
    float t_before = then - span;
    newer = head;
    V3 bp = sp;
    for (int back = 0; back < len; ++back) {
        int idx = (head + RING_CAP - back) % RING_CAP;
        float ti = r_time[idx];
        if (ti <= t_before) {
            const float* e0 = r_cars_arena + (idx * MAX_CARS + slot) * 6;
            if (back == 0) {
                bp = v3(e0[0], e0[1], e0[2]);
            } else {
                const float* e1 = r_cars_arena + (newer * MAX_CARS + slot) * 6;
                float spn = r_time[newer] - ti;
                float s = (spn > 1e-6f) ? clampf((t_before - ti) / spn, 0.0f, 1.0f) : 0.0f;
                bp = vlerp(v3(e0[0], e0[1], e0[2]), v3(e1[0], e1[1], e1[2]), s);
            }
            break;
        }
        newer = idx;
    }
    out_p = sp;
    out_v = vclamp_len(vmul(vsub(sp, bp), 1.0f / span), 6000.0f);
    return true;
}

__device__ float ring_car_steadiness(
    const float* r_time,
    const float* r_cars_arena,
    int slot,
    int head,
    int len,
    float now,
    float d_vis
) {
    V3 p1, cur, p2, prev;
    if (!ring_estimate_car(r_time, r_cars_arena, slot, head, len, now, d_vis, p1, cur)) return 1.0f;
    if (!ring_estimate_car(r_time, r_cars_arena, slot, head, len, now, d_vis + 0.060f, p2, prev)) return 1.0f;
    float dv = hypotf(cur.x - prev.x, cur.y - prev.y);
    float spd = fmaxf(fmaxf(hypotf(cur.x, cur.y), hypotf(prev.x, prev.y)), 150.0f);
    return clampf(1.0f - clampf(dv / (spd * 1.4f), 0.0f, 0.65f), 0.35f, 1.0f);
}

// =========================================================================
// Exact Symmetry Helpers (Step 1 Team Inversion -> Step 2 Post-Inversion X-Mirror)
// =========================================================================
__device__ __forceinline__ V3 sym_vec(V3 v, bool inv_t, bool mir_x) {
    float x = inv_t ? -v.x : v.x;
    float y = inv_t ? -v.y : v.y;
    float z = v.z;
    if (mir_x) x = -x;
    return v3(czero(x), czero(y), czero(z));
}

__device__ __forceinline__ V3 sym_ang(V3 w, bool inv_t, bool mir_x) {
    float x = inv_t ? -w.x : w.x;
    float y = inv_t ? -w.y : w.y;
    float z = w.z;
    if (mir_x) { y = -y; z = -z; }
    return v3(czero(x), czero(y), czero(z));
}

__device__ __forceinline__ M3 sym_rot(M3 r, bool inv_t, bool mir_x) {
    V3 c0 = inv_t ? v3(czero(-r.c0.x), czero(-r.c0.y), czero(r.c0.z)) : r.c0;
    V3 c1 = inv_t ? v3(czero(-r.c1.x), czero(-r.c1.y), czero(r.c1.z)) : r.c1;
    V3 c2 = inv_t ? v3(czero(-r.c2.x), czero(-r.c2.y), czero(r.c2.z)) : r.c2;
    if (mir_x) {
        c0 = v3(czero(-c0.x), czero(c0.y), czero(c0.z));
        c1 = v3(czero(c1.x),  czero(-c1.y), czero(-c1.z));
        c2 = v3(czero(-c2.x), czero(c2.y), czero(c2.z));
    }
    return m3_from_cols(c0, c1, c2);
}

__device__ __forceinline__ void write_fourier_age(float age, float* out8) {
    float a = logf(1.0f + fmaxf(age, 0.0f));
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        float freq = TAU_F * (float)(1 << k) * 0.125f;
        float s, c;
        sincosf(freq * a, &s, &c);
        out8[k * 2 + 0] = czero(s);
        out8[k * 2 + 1] = czero(c);
    }
}

__device__ __forceinline__ bool car_is_roof_stuck(V3 pos, V3 vel, M3 rot, unsigned int fl) {
    if ((fl & CF_ON_GROUND) || (fl & CF_IS_FLIPPING)) return false;
    if (rot.c2.z >= 0.08f || fabsf(vel.z) >= 45.0f) return false;
    float eff_z = fabsf(rot.c0.z) * OCT_HX + fabsf(rot.c1.z) * OCT_HY + fabsf(rot.c2.z) * OCT_HZ;
    V3 obb_c = vadd(pos, m3_mul_v(rot, v3(OCT_OFF_X, OCT_OFF_Y, OCT_OFF_Z)));
    return obb_c.z <= eff_z + 4.5f;
}

// =========================================================================
// Kernel 1: Initialize Vision, Motor Persona, Tremor Bank, and Ring Buffers
// =========================================================================
extern "C" __global__ void vm_init_cars(
    int n_arenas,
    int use_elite,
    unsigned long long base_seed,
    const float* __restrict__ ball_pos,
    const float* __restrict__ ball_vel,
    const float* __restrict__ ball_ang,
    const float* __restrict__ car_pos,
    const float* __restrict__ car_vel,
    const float* __restrict__ car_rot,
    const float* __restrict__ car_ang,
    const float* __restrict__ car_scalars,
    const unsigned int* __restrict__ car_flags,
    const float* __restrict__ arena_time,
    const unsigned int* __restrict__ kickoff_idx,
    float* __restrict__ cam_state,
    float* __restrict__ own_glide,
    float* __restrict__ seen_ball,
    float* __restrict__ seen_cars,
    float* __restrict__ seen_pads,
    float* __restrict__ vis_telemetry,
    float* __restrict__ motor_persona,
    float* __restrict__ motor_axes,
    float* __restrict__ motor_osc,
    float* __restrict__ motor_btns,
    float* __restrict__ motor_meta,
    unsigned int* __restrict__ last_kickoff_seen,
    unsigned long long* __restrict__ agent_rng,
    int* __restrict__ ring_head,
    int* __restrict__ ring_len
) {
    int cidx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_cars = n_arenas * MAX_CARS;
    if (cidx >= total_cars) return;

    int a = cidx / MAX_CARS;
    int slot = cidx % MAX_CARS;
    if (slot == 0) {
        ring_head[a] = 0;
        ring_len[a] = 0;
        last_kickoff_seen[a] = kickoff_idx[a];
    }

    unsigned long long rng = base_seed ^ ((unsigned long long)(cidx + 1) * 0x9e3779b97f4a7c15ULL);
    sm64_next(rng);

    float now = arena_time[a];
    V3 bp = v3(ball_pos[a*3+0], ball_pos[a*3+1], ball_pos[a*3+2]);
    V3 bv = v3(ball_vel[a*3+0], ball_vel[a*3+1], ball_vel[a*3+2]);
    V3 bw = v3(ball_ang[a*3+0], ball_ang[a*3+1], ball_ang[a*3+2]);
    V3 cp = v3(car_pos[cidx*3+0], car_pos[cidx*3+1], car_pos[cidx*3+2]);

    // Camera state init (BallCam)
    float* cs = cam_state + cidx * CAM_STRIDE;
    V3 to_b = vsub(bp, cp);
    V3 dir = vnorm_or(v3(to_b.x, to_b.y, 0.0f), v3(0.0f, (slot < 3) ? 1.0f : -1.0f, 0.0f));
    V3 eye = vadd(vsub(cp, vmul(dir, 270.0f)), v3(0, 0, 100.0f));
    V3 tgt = vlerp(bp, vadd(cp, v3(0, 0, 60.0f)), 0.14f);
    cs[0] = eye.x; cs[1] = eye.y; cs[2] = eye.z;
    cs[3] = tgt.x; cs[4] = tgt.y; cs[5] = tgt.z;
    cs[6] = 1.0f;  // ball_cam_blend
    cs[7] = 0.0f;  // swivel_yaw_rad
    cs[8] = 1.0f;  // mode = BallCam
    cs[9] = 0.0f;  // look_back
    cs[10] = -1.0f;// last_toggle_time
    cs[11] = 0.0f; // prev_toggle_input
    cs[12] = 0.0f; // in_saccade
    cs[13] = 1.0f; // initialized
    cs[14] = 0.0f; // attention_ou
    cs[15] = use_elite ? 0.115f : 0.0f; // d_vis

    // OwnEyeGlide init
    float* og = own_glide + cidx * GLIDE_STRIDE;
    og[0]=cp.x; og[1]=cp.y; og[2]=cp.z;
    og[3]=cp.x; og[4]=cp.y; og[5]=cp.z;
    og[6]=now; og[7]=0.030f; og[8]=1.0f;

    // Seen ball init
    float* sb = seen_ball + cidx * SBALL_STRIDE;
    sb[0]=bp.x; sb[1]=bp.y; sb[2]=bp.z;
    sb[3]=bv.x; sb[4]=bv.y; sb[5]=bv.z;
    sb[6]=bw.x; sb[7]=bw.y; sb[8]=bw.z;
    sb[9]=-1.0f; sb[10]=-1.0f; sb[11]=1.0f; sb[12]=0.0f; sb[13]=now;

    // Seen cars init
    float* sc_base = seen_cars + cidx * MAX_CARS * SCAR_STRIDE;
    for (int s = 0; s < MAX_CARS; ++s) {
        int oc = a * MAX_CARS + s;
        float* d = sc_base + s * SCAR_STRIDE;
        d[0]=car_pos[oc*3+0]; d[1]=car_pos[oc*3+1]; d[2]=car_pos[oc*3+2];
        d[3]=car_vel[oc*3+0]; d[4]=car_vel[oc*3+1]; d[5]=car_vel[oc*3+2];
        for (int k = 0; k < 9; ++k) d[6+k] = car_rot[oc*9+k];
        d[15]=car_ang[oc*3+0]; d[16]=car_ang[oc*3+1]; d[17]=car_ang[oc*3+2];
        d[18]=car_scalars[oc*CS_STRIDE + CS_BOOST];
        d[19]=(float)car_flags[oc];
        d[20]=car_scalars[oc*CS_STRIDE + CS_RESPAWN_AT];
        d[21]=1.0f; // steadiness
        d[22]=1.0f; // in_fov
        d[23]=0.0f; // obs_age
        d[24]=now;  // last_seen_time
        d[25]=1.0f; // has_been_seen
    }

    // Seen pads init
    float* sp_base = seen_pads + cidx * NUM_PADS * SPAD_STRIDE;
    for (int p = 0; p < NUM_PADS; ++p) {
        float* d = sp_base + p * SPAD_STRIDE;
        d[0]=1.0f; d[1]=0.0f; d[2]=1.0f; d[3]=0.0f; d[4]=now;
    }

    for (int k = 0; k < 4; ++k) vis_telemetry[cidx * 4 + k] = 0.0f;

    // Motor persona (matching profile.rs::Persona::draw & elite())
    float* mp = motor_persona + cidx * MPERS_STRIDE;
    if (use_elite) {
        float sp = 0.07f;
        float r_fac = expf(sp * 1.0f * clampf(sm64_normal(rng), -3.0f, 3.0f));
        float t_fac = expf(sp * 0.8f * clampf(sm64_normal(rng), -3.0f, 3.0f));
        float tr_fac= expf(sp * 1.3f * clampf(sm64_normal(rng), -3.0f, 3.0f));
        float fi_fac= expf(sp * 1.0f * clampf(sm64_normal(rng), -3.0f, 3.0f));
        float n_fac = expf(sp * 1.3f * clampf(sm64_normal(rng), -3.0f, 3.0f));
        float warm = 1.045f; // mid-session elite warmup (~4 min equivalent)
        mp[0] = 0.125f * r_fac * warm;
        mp[1] = clampf(0.017f * t_fac, 0.014f, 0.022f);
        mp[2] = 0.014f * tr_fac * (0.5f + 0.5f * warm);
        mp[3] = 0.022f * fi_fac * warm;
        mp[4] = 0.016f * fi_fac * warm;
        mp[5] = 0.038f * n_fac * warm;
        mp[6] = 0.08f; // deadzone
        mp[7] = 1.0f;  // kinematic = true
    } else {
        for (int k = 0; k < MPERS_STRIDE; ++k) mp[k] = 0.0f;
    }

    // Motor axes & buttons & meta zeroed
    float* ma = motor_axes + cidx * 5 * MAXIS_STRIDE;
    for (int k = 0; k < 5 * MAXIS_STRIDE; ++k) ma[k] = 0.0f;
    float* mb = motor_btns + cidx * 3 * MBTN_STRIDE;
    for (int k = 0; k < 3 * MBTN_STRIDE; ++k) mb[k] = 0.0f;
    float* mm = motor_meta + cidx * MMETA_STRIDE;
    for (int k = 0; k < MMETA_STRIDE; ++k) mm[k] = 0.0f;

    // Tremor oscillators (2 per axis = 10 oscillators in 8..12 Hz)
    float* mo = motor_osc + cidx * 10 * MOSC_STRIDE;
    float tamp = mp[2];
    for (int ax = 0; ax < 5; ++ax) {
        float f0 = 8.0f + 4.0f * (0.12f + 0.36f * sm64_f32(rng));
        float f1 = 8.0f + 4.0f * (0.52f + 0.36f * sm64_f32(rng));
        float a0 = tamp * 0.68f * (0.85f + 0.30f * sm64_f32(rng));
        float a1 = tamp * 0.50f * (0.85f + 0.30f * sm64_f32(rng));
        int o0 = (ax * 2 + 0) * MOSC_STRIDE;
        int o1 = (ax * 2 + 1) * MOSC_STRIDE;
        mo[o0+0] = sm64_f32(rng) * TAU_F; mo[o0+1] = f0; mo[o0+2] = a0; mo[o0+3] = 0.0f;
        mo[o1+0] = sm64_f32(rng) * TAU_F; mo[o1+1] = f1; mo[o1+2] = a1; mo[o1+3] = 0.0f;
    }

    agent_rng[cidx] = rng;
}

// =========================================================================
// Kernel 2: Push Arena State to Delay Ring & Auto-Reset Vision/Motor on Kickoff
// =========================================================================
extern "C" __global__ void vm_push_ring_and_handle_resets(
    int n_arenas,
    const float* __restrict__ arena_time,
    const unsigned int* __restrict__ kickoff_idx,
    const float* __restrict__ ball_pos,
    const float* __restrict__ ball_vel,
    const float* __restrict__ car_pos,
    const float* __restrict__ car_vel,
    unsigned int* __restrict__ last_kickoff_seen,
    int* __restrict__ ring_head,
    int* __restrict__ ring_len,
    float* __restrict__ ring_time,
    float* __restrict__ ring_ball,
    float* __restrict__ ring_cars,
    float* __restrict__ cam_state,
    float* __restrict__ own_glide
) {
    int a = blockIdx.x * blockDim.x + threadIdx.x;
    if (a >= n_arenas) return;

    float now = arena_time[a];
    unsigned int kidx = kickoff_idx[a];
    bool reset = (kidx != last_kickoff_seen[a]);
    int head = ring_head[a];
    int len = ring_len[a];
    float* rt = ring_time + a * RING_CAP;
    float* rb = ring_ball + a * RING_CAP * 6;
    float* rc = ring_cars + a * RING_CAP * MAX_CARS * 6;

    if (reset || len == 0 || now < rt[head]) {
        last_kickoff_seen[a] = kidx;
        head = 0;
        len = 1;
        if (reset) {
            // Re-snap cameras & own_glide on kickoff/curriculum teleport
            for (int s = 0; s < MAX_CARS; ++s) {
                int cidx = a * MAX_CARS + s;
                cam_state[cidx * CAM_STRIDE + 13] = 0.0f; // trigger immediate snap
                own_glide[cidx * GLIDE_STRIDE + 8] = 0.0f;
            }
        }
    } else if (fabsf(now - rt[head]) >= 1e-4f) {
        head = (head + 1) % RING_CAP;
        if (len < RING_CAP) len += 1;
    }

    rt[head] = now;
    rb[head*6+0] = ball_pos[a*3+0]; rb[head*6+1] = ball_pos[a*3+1]; rb[head*6+2] = ball_pos[a*3+2];
    rb[head*6+3] = ball_vel[a*3+0]; rb[head*6+4] = ball_vel[a*3+1]; rb[head*6+5] = ball_vel[a*3+2];
    for (int s = 0; s < MAX_CARS; ++s) {
        int cidx = a * MAX_CARS + s;
        float* dst = rc + (head * MAX_CARS + s) * 6;
        dst[0] = car_pos[cidx*3+0]; dst[1] = car_pos[cidx*3+1]; dst[2] = car_pos[cidx*3+2];
        dst[3] = car_vel[cidx*3+0]; dst[4] = car_vel[cidx*3+1]; dst[5] = car_vel[cidx*3+2];
    }
    ring_head[a] = head;
    ring_len[a] = len;
}

// =========================================================================
// Kernel 3: Step Motor Controller Every 120 Hz Physics Tick -> car_controls
// =========================================================================
extern "C" __global__ void vm_step_motor_120hz(
    int n_arenas,
    const unsigned int* __restrict__ controlled_mask, // [n_arenas * 6]: 1 if driven by GpuMotorState
    const float* __restrict__ arena_time,
    const float* __restrict__ car_pos,
    const float* __restrict__ car_vel,
    const float* __restrict__ car_rot,
    const float* __restrict__ car_scalars,
    const unsigned int* __restrict__ car_flags,
    const float* __restrict__ motor_persona,
    float* __restrict__ motor_axes,
    float* __restrict__ motor_osc,
    float* __restrict__ motor_btns,
    float* __restrict__ motor_meta,
    unsigned long long* __restrict__ agent_rng,
    float* __restrict__ car_controls
) {
    int cidx = blockIdx.x * blockDim.x + threadIdx.x;
    if (cidx >= n_arenas * MAX_CARS) return;
    if (controlled_mask[cidx] == 0u) return;
    unsigned int fl = car_flags[cidx];
    if (!(fl & CF_ACTIVE)) return;

    int a = cidx / MAX_CARS;
    float now = arena_time[a];
    float dt = PARITY_DT;
    const float* mp = motor_persona + cidx * MPERS_STRIDE;
    float* ma = motor_axes + cidx * 5 * MAXIS_STRIDE;
    float* mo = motor_osc + cidx * 10 * MOSC_STRIDE;
    float* mb = motor_btns + cidx * 3 * MBTN_STRIDE;
    float* mm = motor_meta + cidx * MMETA_STRIDE;

    float stick_out[5];
    bool btn_out[3];

    if (mp[7] < 0.5f) {
        // Profile::machine() — strictly zero lag, zero tremor, zero deadzone
        for (int ax = 0; ax < 5; ++ax) {
            float tgt = ma[ax * MAXIS_STRIDE + 1];
            ma[ax * MAXIS_STRIDE + 0] = tgt;
            ma[ax * MAXIS_STRIDE + 2] = tgt;
            stick_out[ax] = clampf(tgt, -1.0f, 1.0f);
        }
        for (int bi = 0; bi < 3; ++bi) {
            btn_out[bi] = mb[bi * MBTN_STRIDE + 0] > 0.5f;
        }
    } else {
        unsigned long long rng = agent_rng[cidx];
        float tau_m = mp[1];
        float tamp = mp[2];
        float hw_sig = mp[5];
        float dz = mp[6];
        bool reacting = (now < mm[11]);

        float alpha_xi = expf(-dt / 0.040f);
        float sigma_xi = sqrtf(fmaxf(0.0f, 1.0f - alpha_xi * alpha_xi));
        float alpha_m = (tau_m > 1e-6f) ? expf(-dt / tau_m) : 0.0f;
        float sqrt_dt = sqrtf(dt);
        float swell_a = expf(-dt / 0.9f);
        float swell_s = 0.42f * sqrtf(fmaxf(0.0f, 1.0f - swell_a * swell_a));
        float drift_lim = tamp * 1.4f;

        float max_prog = 0.0f, max_rem = 0.0f, any_flick = 0.0f;

        for (int ax = 0; ax < 5; ++ax) {
            float* d = ma + ax * MAXIS_STRIDE;
            // d[0]=base, d[1]=target, d[2]=out, d[3..7]=glide(older,newer,changed,period,init),
            // d[8]=hw_ou, d[9]=flick_active, d[10]=f_start, d[11]=f_dur, d[12]=f_start_val, d[13]=f_delta,
            // d[14]=drift, d[15]=drift_vel
            d[8] = clampf(d[8] * alpha_xi + sigma_xi * sm64_normal(rng), -3.0f, 3.0f);
            float t_scale = 1.0f;

            if (reacting) {
                t_scale = (fabsf(d[0]) < dz) ? 0.0f : 1.0f;
            } else if (d[9] > 0.5f) {
                float dur = fmaxf(d[11], 1e-5f);
                float s = clampf((now - d[10]) / dur, 0.0f, 1.0f);
                float mj = s * s * s * (10.0f - 15.0f * s + 6.0f * s * s);
                d[0] = d[12] + d[13] * mj;
                t_scale = 0.35f; // TREMOR_FLICK_SCALE
                if (s >= 1.0f) {
                    d[9] = 0.0f;
                    d[3] = d[0]; d[4] = d[0]; d[5] = now; d[6] = 0.030f; d[7] = 1.0f;
                } else {
                    max_prog = fmaxf(max_prog, s);
                    max_rem = fmaxf(max_rem, fmaxf(0.0f, d[10] + dur - now));
                    any_flick = 1.0f;
                }
            } else {
                float g_tgt = d[4];
                if (d[7] > 0.5f) {
                    float u = clampf((now - d[5]) / fmaxf(d[6], 0.010f), 0.0f, 1.0f);
                    g_tgt = d[3] + (d[4] - d[3]) * u;
                }
                float prev = d[0];
                float det_next = g_tgt + (prev - g_tgt) * alpha_m;
                float du_det = det_next - prev;
                float noise = hw_sig * fabsf(du_det) * d[8];
                d[0] = clampf(det_next + noise, -1.0f, 1.0f);
                t_scale = (fabsf(d[1]) < dz && fabsf(d[0]) < dz) ? 0.0f : 1.0f;
            }

            // 2 diffusing oscillators + slow <2Hz OU drift
            float tsum = 0.0f;
            for (int k = 0; k < 2; ++k) {
                float* o = mo + (ax * 2 + k) * MOSC_STRIDE;
                float zp = sm64_normal(rng);
                float zs = sm64_normal(rng);
                float ph = o[0] + TAU_F * o[1] * dt + 1.8f * sqrt_dt * zp;
                ph = ph - TAU_F * floorf(ph / TAU_F);
                float sw = clampf(o[3] * swell_a + swell_s * zs, -0.6f, 0.6f);
                o[0] = ph; o[3] = sw;
                tsum += o[2] * (1.0f + sw) * sinf(ph);
            }
            float kick = (drift_lim * 1.8f) * sqrt_dt * sm64_normal(rng);
            d[15] += (-4.5f * d[14] - 4.0f * d[15]) * dt + kick;
            d[14] = clampf(d[14] + d[15] * dt, -drift_lim, drift_lim);

            float raw = d[0] + (tsum + d[14]) * t_scale;
            float val = (t_scale == 0.0f && fabsf(raw) < dz) ? 0.0f : clampf(raw, -1.0f, 1.0f);
            d[2] = val;
            stick_out[ax] = val;
        }

        for (int bi = 0; bi < 3; ++bi) {
            float* b = mb + bi * MBTN_STRIDE;
            // b[0]=state, b[1]=desired, b[2]=has_pending, b[3]=pending_val, b[4]=pending_at, b[5]=last_trans_at
            if (b[2] > 0.5f && now + 1e-6f >= b[4]) {
                b[0] = b[3];
                b[2] = 0.0f;
                b[5] = now;
            }
            btn_out[bi] = (b[0] > 0.5f);
        }

        mm[8] = max_prog;
        mm[9] = fminf(max_rem / 0.1f, 1.0f);
        mm[10] = any_flick;
        agent_rng[cidx] = rng;
    }

    // Exact ActionMask (boost strictly LAST!)
    V3 cp = v3(car_pos[cidx*3+0], car_pos[cidx*3+1], car_pos[cidx*3+2]);
    V3 cv = v3(car_vel[cidx*3+0], car_vel[cidx*3+1], car_vel[cidx*3+2]);
    M3 cr = load_rot(car_rot + cidx * 9);
    float boost = car_scalars[cidx * CS_STRIDE + CS_BOOST];
    bool allow_jump = ((fl & (CF_ON_GROUND | CF_CAN_FLIP | CF_IS_HOLDING_JUMP | CF_HAS_FLIP_RESET)) != 0u)
        || car_is_roof_stuck(cp, cv, cr, fl);
    bool allow_boost = (boost > 0.05f);

    if (!allow_jump) btn_out[0] = false;
    // Strictly LAST: never boost when boost <= 0.05
    if (!allow_boost) btn_out[1] = false;

    float* ctrl = car_controls + cidx * 8;
    ctrl[0] = stick_out[0];
    ctrl[1] = stick_out[1];
    ctrl[2] = stick_out[2];
    ctrl[3] = stick_out[3];
    ctrl[4] = stick_out[4];
    ctrl[5] = btn_out[0] ? 1.0f : 0.0f;
    ctrl[6] = btn_out[1] ? 1.0f : 0.0f;
    ctrl[7] = btn_out[2] ? 1.0f : 0.0f;

    // Update prev_motor_spline[0..8] for next observation
    for (int k = 0; k < 5; ++k) mm[k] = stick_out[k];
    mm[5] = ctrl[5];
    mm[6] = ctrl[6];
    mm[7] = ctrl[7];
    if (mp[7] < 0.5f) { mm[8] = 0.0f; mm[9] = 0.0f; mm[10] = 0.0f; }
}

// =========================================================================
// Kernel 4: Update Active Vision (110° FOV + Occlusion + Dual-Channel Delay)
//           AND Build Canonical 32x68 Observation Directly into BrainInputBatch
// =========================================================================
struct CanonCarRec {
    int slot;
    bool is_ally;
    V3 pos, vel, ang;
    M3 rot;
    float boost, demo_timer, steadiness, obs_age;
    bool on_ground, is_supersonic, has_flip_reset, is_demolished, in_fov;
};

struct CanonPadRec {
    V3 pos;
    bool is_big, is_active, in_fov;
    float cooldown, obs_age;
};

__device__ __forceinline__ void write_norm_pos(V3 p, float* dst) {
    dst[0] = czero(p.x / FIELD_HALF_W);
    dst[1] = czero(p.y / FIELD_HALF_L);
    dst[2] = czero(p.z / FIELD_CEIL_Z);
}
__device__ __forceinline__ void write_norm_vel(V3 v, float inv_scale, float* dst) {
    dst[0] = czero(v.x * inv_scale);
    dst[1] = czero(v.y * inv_scale);
    dst[2] = czero(v.z * inv_scale);
}
__device__ __forceinline__ void write_body_rel(V3 ego_p, M3 ego_r, V3 wp, float* dst) {
    V3 rel = m3_tmul_v(ego_r, vsub(wp, ego_p));
    dst[0] = czero(rel.x / FIELD_HALF_L);
    dst[1] = czero(rel.y / FIELD_HALF_L);
    dst[2] = czero(rel.z / FIELD_CEIL_Z);
}
__device__ __forceinline__ void write_body_vel(M3 ego_r, V3 rv, float inv_scale, float* dst) {
    V3 b = m3_tmul_v(ego_r, rv);
    dst[0] = czero(b.x * inv_scale);
    dst[1] = czero(b.y * inv_scale);
    dst[2] = czero(b.z * inv_scale);
}

extern "C" __global__ void vm_vision_and_canonical_obs(
    int n_agents,
    const int* __restrict__ agent_car_indices, // [n_agents] -> cidx = a * 6 + slot
    int use_elite_vision,
    float dt_event_secs,
    int event_bucket,
    // Arena live state
    const unsigned int* __restrict__ arena_team_sizes,
    const float* __restrict__ arena_time,
    const float* __restrict__ time_remaining,
    const int* __restrict__ scores,
    const unsigned int* __restrict__ in_overtime,
    const float* __restrict__ ball_pos,
    const float* __restrict__ ball_vel,
    const float* __restrict__ ball_ang,
    const int* __restrict__ ball_last_touch_car,
    const int* __restrict__ ball_last_touch_team,
    const float* __restrict__ pad_respawn_at,
    const float* __restrict__ car_pos,
    const float* __restrict__ car_vel,
    const float* __restrict__ car_rot,
    const float* __restrict__ car_ang,
    const float* __restrict__ car_surf_n,
    const float* __restrict__ car_flip_tq,
    const float* __restrict__ car_scalars,
    const unsigned int* __restrict__ car_flags,
    // Delay ring
    const int* __restrict__ ring_head,
    const int* __restrict__ ring_len,
    const float* __restrict__ ring_time,
    const float* __restrict__ ring_ball,
    const float* __restrict__ ring_cars,
    // Vision & Motor state
    float* __restrict__ cam_state,
    float* __restrict__ own_glide,
    float* __restrict__ seen_ball,
    float* __restrict__ seen_cars,
    float* __restrict__ seen_pads,
    float* __restrict__ vis_telemetry,
    const float* __restrict__ motor_meta,
    const float* __restrict__ homeostatic_drives, // [n_cars * 6]
    const float* __restrict__ ccs_summary,        // [n_cars * 4]
    const float* __restrict__ working_memory,     // [n_cars * 7 * 52]
    unsigned long long* __restrict__ agent_rng,
    // BrainInputBatch outputs
    float* __restrict__ out_x_in,           // [n_agents * 32 * 68]
    unsigned int* __restrict__ out_types,   // [n_agents * 32]
    unsigned int* __restrict__ out_mask,    // [n_agents * 32]
    float* __restrict__ out_dt_e,           // [n_agents]
    unsigned int* __restrict__ out_mirror_x // [n_agents]
) {
    int bi = blockIdx.x * blockDim.x + threadIdx.x;
    if (bi >= n_agents) return;

    int cidx = agent_car_indices[bi];
    int a = cidx / MAX_CARS;
    int ego_slot = cidx % MAX_CARS;
    int ego_team = (ego_slot >= 3) ? 1 : 0; // 0=Blue, 1=Orange

    float now = arena_time[a];
    float trem = time_remaining[a];
    int ts = (int)arena_team_sizes[a];

    // Zero output observation row completely first
    float* x_base = out_x_in + (size_t)bi * N_TOKENS * ENC_IN_DIM;
    unsigned int* ty_base = out_types + (size_t)bi * N_TOKENS;
    unsigned int* mk_base = out_mask + (size_t)bi * N_TOKENS;
    for (int t = 0; t < N_TOKENS; ++t) {
        mk_base[t] = 0u;
        float* row = x_base + t * ENC_IN_DIM;
        for (int f = 0; f < ENC_IN_DIM; ++f) row[f] = 0.0f;
    }
    ty_base[0] = 0u;
    for (int t = 1; t < 5; ++t) ty_base[t] = 1u;
    for (int t = 5; t < 7; ++t) ty_base[t] = 2u;
    for (int t = 7; t < 10; ++t) ty_base[t] = 3u;
    for (int t = 10; t < 16; ++t) ty_base[t] = 4u;
    for (int t = 16; t < 20; ++t) ty_base[t] = 5u;
    ty_base[20] = 6u;
    for (int t = 21; t < 28; ++t) ty_base[t] = 7u;
    for (int t = 28; t < 32; ++t) ty_base[t] = 0u;

    out_dt_e[bi] = dt_event_secs;

    // Live ego & ball
    V3 ego_live_pos = v3(car_pos[cidx*3+0], car_pos[cidx*3+1], car_pos[cidx*3+2]);
    V3 ego_live_vel = v3(car_vel[cidx*3+0], car_vel[cidx*3+1], car_vel[cidx*3+2]);
    M3 ego_live_rot = load_rot(car_rot + cidx * 9);
    V3 ego_live_ang = v3(car_ang[cidx*3+0], car_ang[cidx*3+1], car_ang[cidx*3+2]);
    V3 ego_live_sn  = v3(car_surf_n[cidx*3+0], car_surf_n[cidx*3+1], car_surf_n[cidx*3+2]);
    V3 ego_live_ftq = v3(car_flip_tq[cidx*3+0], car_flip_tq[cidx*3+1], car_flip_tq[cidx*3+2]);
    const float* ego_sc = car_scalars + cidx * CS_STRIDE;
    unsigned int ego_fl = car_flags[cidx];

    V3 live_bp = v3(ball_pos[a*3+0], ball_pos[a*3+1], ball_pos[a*3+2]);
    V3 live_bv = v3(ball_vel[a*3+0], ball_vel[a*3+1], ball_vel[a*3+2]);
    V3 live_bw = v3(ball_ang[a*3+0], ball_ang[a*3+1], ball_ang[a*3+2]);
    int live_lt_car = ball_last_touch_car[a];
    int live_lt_team = ball_last_touch_team[a];

    const float* mm = motor_meta + cidx * MMETA_STRIDE;
    // Active vision commands stored in mm[13..16]
    bool av_toggle = (mm[13] > 0.5f);
    float av_swivel = clampf(mm[14], -1.0f, 1.0f);
    bool av_lookback = (mm[15] > 0.5f);

    V3 raw_ego_pos = ego_live_pos;
    V3 raw_bp = live_bp, raw_bv = live_bv, raw_bw = live_bw;
    bool ball_in_fov = true;
    float ball_age = 0.0f;
    int ball_lt_car = live_lt_car;
    int ball_lt_team = live_lt_team;
    float cam_triplet[3] = { 1.0f, 0.0f, 0.0f };

    float* cs = cam_state + cidx * CAM_STRIDE;
    float* og = own_glide + cidx * GLIDE_STRIDE;
    float* sb = seen_ball + cidx * SBALL_STRIDE;
    float* sc_base = seen_cars + cidx * MAX_CARS * SCAR_STRIDE;
    float* sp_base = seen_pads + cidx * NUM_PADS * SPAD_STRIDE;
    float* vt = vis_telemetry + cidx * 4;

    if (use_elite_vision != 0) {
        unsigned long long rng = agent_rng[cidx];
        // 1. Update Active Camera (180 ms toggle cooldown, swivel, look_back, wall anti-clip)
        bool prev_tog = (cs[11] > 0.5f);
        cs[11] = av_toggle ? 1.0f : 0.0f;
        if (av_toggle && !prev_tog) {
            if (cs[10] < 0.0f || (now - cs[10]) >= 0.180f - 1e-5f) {
                cs[8] = (cs[8] > 0.5f) ? 0.0f : 1.0f;
                cs[10] = now;
                vt[2] += 1.0f; // toggle_count
            }
        }
        vt[0] += dt_event_secs;
        if (cs[8] < 0.5f) vt[1] += dt_event_secs;
        if (av_lookback || fabsf(av_swivel) > 0.35f) vt[3] += 1.0f;

        cs[9] = av_lookback ? 1.0f : 0.0f;
        float tgt_blend = (cs[8] > 0.5f) ? 1.0f : 0.0f;
        float b_rate = clampf(1.5f * 6.5f * dt_event_secs, 0.0f, 1.0f);
        cs[6] = cs[6] + (tgt_blend - cs[6]) * b_rate;
        bool in_saccade = fabsf(cs[6] - tgt_blend) > 0.05f;
        cs[12] = in_saccade ? 1.0f : 0.0f;

        float des_swiv = av_swivel * 1.45f;
        float s_rate = clampf(5.0f * 2.5f * dt_event_secs, 0.0f, 1.0f);
        cs[7] = cs[7] + (des_swiv - cs[7]) * s_rate;

        // CarCam pose
        V3 hvel = v3(ego_live_vel.x, ego_live_vel.y, 0.0f);
        V3 cc_dir = (vlen(hvel) > 140.0f)
            ? vnorm_or(hvel, ego_live_rot.c0)
            : vnorm_or(v3(ego_live_rot.c0.x, ego_live_rot.c0.y, 0.0f), v3(0, 1, 0));
        if (fabsf(cs[7]) > 1e-3f) {
            float sn, co; sincosf(cs[7], &sn, &co);
            cc_dir = vnorm_or(v3(cc_dir.x * co - cc_dir.y * sn, cc_dir.x * sn + cc_dir.y * co, 0.0f), cc_dir);
        }
        float spd = vlen(ego_live_vel);
        float cc_dist = 270.0f + (spd / 2300.0f) * 0.55f * 55.0f;
        V3 car_eye = vadd(vsub(ego_live_pos, vmul(cc_dir, cc_dist)), v3(0, 0, 100.0f));
        float tan_ang = tanf(-4.0f * (PI_F / 180.0f));
        V3 car_tgt = vadd(ego_live_pos, vadd(vmul(cc_dir, 240.0f), v3(0, 0, 100.0f + 240.0f * tan_ang)));

        // BallCam pose
        V3 to_b = vsub(live_bp, ego_live_pos);
        V3 bc_dir = (hypotf(to_b.x, to_b.y) > 45.0f)
            ? vnorm_or(v3(to_b.x, to_b.y, 0.0f), ego_live_rot.c0)
            : vnorm_or(v3(ego_live_rot.c0.x, ego_live_rot.c0.y, 0.0f), v3(0, 1, 0));
        if (fabsf(cs[7]) > 1e-3f) {
            float sn, co; sincosf(cs[7], &sn, &co);
            bc_dir = vnorm_or(v3(bc_dir.x * co - bc_dir.y * sn, bc_dir.x * sn + bc_dir.y * co, 0.0f), bc_dir);
        }
        float bc_dist = 270.0f + (spd / 2300.0f) * 0.55f * 45.0f;
        float b_elev = clampf((live_bp.z - ego_live_pos.z) / 1400.0f, 0.0f, 1.0f);
        float bc_h = fmaxf(100.0f + (42.0f - 100.0f) * b_elev, 30.0f);
        V3 ball_eye = vadd(vsub(ego_live_pos, vmul(bc_dir, bc_dist)), v3(0, 0, bc_h));
        V3 ball_tgt = (fabsf(cs[7]) > 1e-3f)
            ? vadd(ego_live_pos, vadd(vmul(bc_dir, 240.0f), v3(0, 0, bc_h + 240.0f * tan_ang)))
            : vlerp(live_bp, vadd(ego_live_pos, v3(0, 0, 60.0f)), 0.14f);

        V3 des_eye = vlerp(car_eye, ball_eye, cs[6]);
        V3 des_tgt = vlerp(car_tgt, ball_tgt, cs[6]);
        if (av_lookback) {
            V3 eo = vsub(des_eye, ego_live_pos);
            des_eye = vsub(ego_live_pos, v3(eo.x, eo.y, -eo.z));
            V3 to = vsub(des_tgt, ego_live_pos);
            des_tgt = vsub(ego_live_pos, v3(to.x, to.y, -to.z));
        }

        // Anti-clip raycast
        V3 anchor = vadd(ego_live_pos, v3(0, 0, 32.0f));
        V3 diff_e = vsub(des_eye, anchor);
        float dist_e = vlen(diff_e);
        V3 clamped_eye = des_eye;
        if (dist_e > 10.0f) {
            float hit_t;
            if (arena_raycast_surface(anchor, vmul(diff_e, 1.0f / dist_e), dist_e, hit_t)) {
                float safe_t = fminf(fmaxf(hit_t - 24.0f, 40.0f), dist_e);
                clamped_eye = vadd(anchor, vmul(diff_e, safe_t / dist_e));
            } else {
                clamped_eye = v3(
                    clampf(des_eye.x, -FIELD_HALF_W + 36.0f, FIELD_HALF_W - 36.0f),
                    clampf(des_eye.y, -FIELD_HALF_L + 36.0f, FIELD_HALF_L - 36.0f),
                    clampf(des_eye.z, 28.0f, FIELD_CEIL_Z - 36.0f)
                );
            }
        }
        float fa = (cs[13] < 0.5f) ? 1.0f : clampf(1.0f - expf(-(8.0f + 0.45f * 28.0f) * dt_event_secs), 0.05f, 1.0f);
        cs[13] = 1.0f;
        V3 cur_eye = vlerp(v3(cs[0], cs[1], cs[2]), clamped_eye, fa);
        V3 cur_tgt = vlerp(v3(cs[3], cs[4], cs[5]), des_tgt, clampf(fa * 1.3f, 0.1f, 1.0f));
        cs[0]=cur_eye.x; cs[1]=cur_eye.y; cs[2]=cur_eye.z;
        cs[3]=cur_tgt.x; cs[4]=cur_tgt.y; cs[5]=cur_tgt.z;

        // 2. Step OU Attention Delay d_vis in [0.085, 0.240]
        if (dt_event_secs > 0.0f) {
            float al = expf(-dt_event_secs / 0.8f);
            float sg = sqrtf(fmaxf(0.0f, 1.0f - al * al));
            cs[14] = clampf(cs[14] * al + sg * sm64_normal(rng), -2.5f, 2.5f);
        }
        float d_vis = clampf(0.115f * expf(0.15f * cs[14]), 0.085f, 0.240f);
        cs[15] = d_vis;
        agent_rng[cidx] = rng;

        // 3. Channel A OwnEyeGlide (30 ms Hermite smoothstep)
        V3 og_old = v3(og[0], og[1], og[2]);
        V3 og_new = v3(og[3], og[4], og[5]);
        if (og[8] < 0.5f || now < og[6] || vlen(vsub(ego_live_pos, og_new)) > 600.0f) {
            og[0]=ego_live_pos.x; og[1]=ego_live_pos.y; og[2]=ego_live_pos.z;
            og[3]=ego_live_pos.x; og[4]=ego_live_pos.y; og[5]=ego_live_pos.z;
            og[6]=now; og[7]=0.030f; og[8]=1.0f;
            raw_ego_pos = ego_live_pos;
        } else {
            float fp = fmaxf(fminf(og[7], 0.030f), 0.010f);
            float u = clampf((now - og[6]) / fp, 0.0f, 1.0f);
            float s = u * u * (3.0f - 2.0f * u);
            V3 drawn = vlerp(og_old, og_new, s);
            if (vlen_sq(vsub(ego_live_pos, og_new)) >= 1e-6f) {
                og[7] = clampf(now - og[6], 0.010f, 0.030f);
                og[0]=drawn.x; og[1]=drawn.y; og[2]=drawn.z;
                og[3]=ego_live_pos.x; og[4]=ego_live_pos.y; og[5]=ego_live_pos.z;
                og[6]=now;
            }
            float fp2 = fmaxf(fminf(og[7], 0.030f), 0.010f);
            float u2 = clampf((now - og[6]) / fp2, 0.0f, 1.0f);
            float s2 = u2 * u2 * (3.0f - 2.0f * u2);
            raw_ego_pos = vlerp(v3(og[0], og[1], og[2]), v3(og[3], og[4], og[5]), s2);
        }

        // 4. Build 110 deg View-Projection & Update ObjectPermanenceCache
        Mat4Col vp;
        build_camera_vp(cur_eye, cur_tgt, 110.0f, 16.0f / 9.0f, vp);

        int rhead = ring_head[a];
        int rlen = ring_len[a];
        const float* r_t = ring_time + a * RING_CAP;
        const float* r_b = ring_ball + a * RING_CAP * 6;
        const float* r_c = ring_cars + a * RING_CAP * MAX_CARS * 6;

        // 4a. Ball FOV + Channel A cerebellar anticipation
        bool b_vis = is_visible_with_vp(cur_eye, vp, live_bp, BALL_R + 8.0f);
        if (b_vis) {
            float res_d = fminf(d_vis * 0.25f, fmaxf(now, 0.0f));
            V3 sp = live_bp, sv = live_bv;
            if (ring_sample_entity(r_t, r_b, rhead, rlen, now - res_d, sp, sv)) {
                double pred_dt = in_saccade ? (double)(res_d * 0.5f) : (double)res_d;
                advance_ballistic_drag_gpu(sp, sv, pred_dt, raw_bp, raw_bv);
            } else {
                raw_bp = live_bp; raw_bv = live_bv;
            }
            raw_bw = live_bw;
            ball_in_fov = true; ball_age = 0.0f;
            ball_lt_car = live_lt_car; ball_lt_team = live_lt_team;
            sb[0]=raw_bp.x; sb[1]=raw_bp.y; sb[2]=raw_bp.z;
            sb[3]=raw_bv.x; sb[4]=raw_bv.y; sb[5]=raw_bv.z;
            sb[6]=raw_bw.x; sb[7]=raw_bw.y; sb[8]=raw_bw.z;
            sb[9]=(float)live_lt_car; sb[10]=(float)live_lt_team;
            sb[11]=1.0f; sb[12]=0.0f; sb[13]=now;
        } else {
            raw_bp = v3(sb[0], sb[1], sb[2]);
            raw_bv = v3(sb[3], sb[4], sb[5]);
            raw_bw = v3(sb[6], sb[7], sb[8]);
            ball_lt_car = (int)sb[9]; ball_lt_team = (int)sb[10];
            ball_in_fov = false;
            ball_age = fmaxf(now - sb[13], 0.0f);
            sb[11] = 0.0f; sb[12] = ball_age;
        }

        // 4b. Other Cars FOV + Channel B delayed perception & reversal-aware steadiness
        for (int s = 0; s < MAX_CARS; ++s) {
            if (s == ego_slot) continue;
            int oc = a * MAX_CARS + s;
            unsigned int ofl = car_flags[oc];
            if (!(ofl & CF_ACTIVE)) continue;
            float* d = sc_base + s * SCAR_STRIDE;
            V3 op = v3(car_pos[oc*3+0], car_pos[oc*3+1], car_pos[oc*3+2]);
            M3 orot = load_rot(car_rot + oc * 9);
            V3 probe = vadd(op, vmul(orot.c2, 24.0f));
            bool vis = is_visible_with_vp(cur_eye, vp, probe, 55.0f);
            float steady = ring_car_steadiness(r_t, r_c, s, rhead, rlen, now, d_vis);
            if (vis) {
                V3 dp = op, dv = v3(car_vel[oc*3+0], car_vel[oc*3+1], car_vel[oc*3+2]);
                if (ring_estimate_car(r_t, r_c, s, rhead, rlen, now, d_vis, dp, dv)) {
                    dp = vadd(dp, vmul(dv, d_vis * steady));
                }
                d[0]=dp.x; d[1]=dp.y; d[2]=dp.z;
                d[3]=dv.x; d[4]=dv.y; d[5]=dv.z;
                for (int k = 0; k < 9; ++k) d[6+k] = car_rot[oc*9+k];
                d[15]=car_ang[oc*3+0]; d[16]=car_ang[oc*3+1]; d[17]=car_ang[oc*3+2];
                d[18]=car_scalars[oc*CS_STRIDE + CS_BOOST];
                d[19]=(float)ofl;
                d[20]=car_scalars[oc*CS_STRIDE + CS_RESPAWN_AT];
                d[21]=steady;
                d[22]=1.0f;
                d[23]=0.0f;
                d[24]=now;
                d[25]=1.0f;
            } else {
                d[21] = steady;
                d[22] = 0.0f;
                d[23] = fmaxf(now - d[24], 0.0f);
            }
        }

        // 4c. Boost Pads FOV + Object Permanence
        for (int p = 0; p < NUM_PADS; ++p) {
            float* d = sp_base + p * SPAD_STRIDE;
            V3 pp = v3(PAD_X[p], PAD_Y[p], PAD_Z[p]);
            bool vis = is_visible_with_vp(cur_eye, vp, pp, 48.0f);
            if (vis) {
                float resp = pad_respawn_at[a * NUM_PADS + p];
                d[0] = (resp <= now) ? 1.0f : 0.0f;
                d[1] = resp;
                d[2] = 1.0f;
                d[3] = 0.0f;
                d[4] = now;
            } else {
                d[2] = 0.0f;
                d[3] = fmaxf(now - d[4], 0.0f);
            }
        }

        cam_triplet[0] = cs[6];
        cam_triplet[1] = cs[7];
        cam_triplet[2] = cs[9];
    } else {
        // Omniscient machine / CPU parity mode
        cam_triplet[0] = cs[6];
        cam_triplet[1] = cs[7];
        cam_triplet[2] = cs[9];
    }

    // =========================================================================
    // Exact Dual-Symmetry Canonicalization (Step 1 Team -> Step 2 Post-Inv X-Mirror)
    // =========================================================================
    bool inv_t = (ego_team == 1);
    V3 ball_inv = inv_t ? v3(-raw_bp.x, -raw_bp.y, raw_bp.z) : raw_bp;
    V3 ego_inv  = inv_t ? v3(-raw_ego_pos.x, -raw_ego_pos.y, raw_ego_pos.z) : raw_ego_pos;
    bool mir_x = (fabsf(ball_inv.x) > 1e-3f) ? (ball_inv.x < 0.0f) : (ego_inv.x < 0.0f);
    out_mirror_x[bi] = mir_x ? 1u : 0u;

    // -------------------------------------------------------------------------
    // Token 0: Canonical Ego (60 raw + 8 Fourier = 68)
    // -------------------------------------------------------------------------
    V3 ego_pos = sym_vec(raw_ego_pos, inv_t, mir_x);
    V3 ego_vel = sym_vec(ego_live_vel, inv_t, mir_x);
    M3 ego_rot = sym_rot(ego_live_rot, inv_t, mir_x);
    V3 ego_ang_w = sym_ang(ego_live_ang, inv_t, mir_x);
    V3 ego_ang_b = m3_tmul_v(ego_rot, ego_ang_w);
    V3 ego_sn = sym_vec(ego_live_sn, inv_t, mir_x);

    {
        float* t = x_base + 0 * ENC_IN_DIM;
        write_norm_pos(ego_pos, t + 0);
        write_norm_vel(ego_vel, 1.0f / CAR_MAX_SPD, t + 3);
        t[6] = czero(ego_rot.c0.x); t[7] = czero(ego_rot.c0.y); t[8] = czero(ego_rot.c0.z);
        t[9] = czero(ego_rot.c2.x); t[10] = czero(ego_rot.c2.y); t[11] = czero(ego_rot.c2.z);
        t[12] = czero(ego_ang_b.x / CAR_MAX_ANG);
        t[13] = czero(ego_ang_b.y / CAR_MAX_ANG);
        t[14] = czero(ego_ang_b.z / CAR_MAX_ANG);
        t[15] = czero(vlen(ego_vel) / CAR_MAX_SPD);
        float bn = clampf(ego_sc[CS_BOOST] / CAR_BOOST_MAX, 0.0f, 1.0f);
        t[16] = czero(bn);
        t[17] = czero(sqrtf(bn));
        bool on_g = (ego_fl & CF_ON_GROUND) != 0u;
        bool has_c = on_g || (ego_sc[CS_WHEELS_AVG] > 0.0f);
        t[18] = on_g ? 1.0f : 0.0f;
        t[19] = czero(ego_sc[CS_WHEELS_AVG]);
        t[20] = (ego_fl & CF_IS_SUPERSONIC) ? 1.0f : 0.0f;
        t[21] = czero(ego_sc[CS_HB_BLEND]);
        t[22] = (ego_fl & CF_HAS_JUMPED) ? 1.0f : 0.0f;
        t[23] = (ego_fl & CF_HAS_DOUBLE_JUMP) ? 1.0f : 0.0f;
        t[24] = (ego_fl & CF_HAS_FLIPPED) ? 1.0f : 0.0f;
        t[25] = (ego_fl & CF_IS_HOLDING_JUMP) ? 1.0f : 0.0f;
        t[26] = (ego_fl & CF_IS_FLIPPING) ? 1.0f : 0.0f;
        t[27] = (ego_fl & CF_HAS_FLIP_RESET) ? 1.0f : 0.0f;
        t[28] = (ego_fl & CF_GOT_FLIP_RESET) ? 1.0f : 0.0f;
        t[29] = czero(clampf(ego_sc[CS_JUMP_TIME], 0.0f, 2.0f));
        t[30] = czero(clampf(ego_sc[CS_AIR_TIME_JUMP], 0.0f, 2.0f));
        t[31] = czero(clampf(ego_sc[CS_FLIP_TIMER], -1.0f, 2.0f));
        t[32] = czero(clampf(ego_sc[CS_BOOST_TIME], 0.0f, 2.0f));
        t[33] = czero(mir_x ? -ego_live_ftq.x : ego_live_ftq.x);
        t[34] = czero(ego_live_ftq.y);
        t[35] = has_c ? 1.0f : 0.0f;
        t[36] = czero(ego_sn.x); t[37] = czero(ego_sn.y); t[38] = czero(ego_sn.z);
        t[39] = (has_c && fabsf(ego_sn.z) < 0.7f) ? 1.0f : 0.0f;
        // Motor spline[11] canonicalized
        for (int k = 0; k < 11; ++k) {
            float v = mm[k];
            if (mir_x && (k == 1 || k == 3 || k == 4)) v = -v;
            t[40 + k] = czero(v);
        }
        t[51] = czero(cam_triplet[0]);
        t[52] = czero((mir_x ? -cam_triplet[1] : cam_triplet[1]) / 1.45f);
        t[53] = czero(cam_triplet[2]);
        const float* hd = homeostatic_drives + cidx * 6;
        for (int k = 0; k < 6; ++k) t[54 + k] = czero(hd[k]);
        write_fourier_age(0.0f, t + 60);
        mk_base[0] = 1u;
    }

    // -------------------------------------------------------------------------
    // Token 1..5: Ball + 3 Analytical Exponential-Drag TOI Slices
    // -------------------------------------------------------------------------
    V3 bpos = sym_vec(raw_bp, inv_t, mir_x);
    V3 bvel = sym_vec(raw_bv, inv_t, mir_x);
    V3 bang = sym_ang(raw_bw, inv_t, mir_x);
    float b_four[8];
    write_fourier_age(ball_age, b_four);

    V3 own_goal = v3(0.0f, -FIELD_HALF_L, 0.0f);
    V3 opp_goal = v3(0.0f,  FIELD_HALF_L, 0.0f);
    V3 danger_ax = vnorm_or(vsub(own_goal, bpos), v3(0.0f, -1.0f, 0.0f));
    V3 lat_ax = vnorm_or(vcross(v3(0.0f, 0.0f, 1.0f), danger_ax), v3(1.0f, 0.0f, 0.0f));

    {
        float* t = x_base + 1 * ENC_IN_DIM;
        write_norm_pos(bpos, t + 0);
        write_norm_vel(bvel, 1.0f / BALL_MAX_SPD, t + 3);
        write_body_rel(ego_pos, ego_rot, bpos, t + 6);
        write_body_vel(ego_rot, vsub(bvel, ego_vel), 1.0f / BALL_MAX_SPD, t + 9);
        t[12] = czero(bang.x / BALL_MAX_ANG);
        t[13] = czero(bang.y / BALL_MAX_ANG);
        t[14] = czero(bang.z / BALL_MAX_ANG);
        t[15] = czero(vlen(bvel) / BALL_MAX_SPD);
        t[16] = (bpos.z <= BALL_R + 3.0f && fabsf(bvel.z) < 40.0f) ? 1.0f : 0.0f;
        if (ball_lt_car == ego_slot && ball_lt_car >= 0) t[18] = 1.0f;
        else if (ball_lt_team == ego_team && ball_lt_team >= 0) t[19] = 1.0f;
        else if (ball_lt_team >= 0) t[20] = 1.0f;
        else t[17] = 1.0f;

        t[21] = czero(vdot(bvel, danger_ax) / BALL_MAX_SPD);
        t[22] = czero(vdot(bvel, lat_ax) / BALL_MAX_SPD);
        V3 e2b = vsub(ego_pos, bpos);
        t[23] = czero(vdot(e2b, danger_ax) / FIELD_HALF_L);
        t[24] = czero(vdot(e2b, lat_ax) / FIELD_HALF_W);
        t[25] = czero(vlen(e2b) / (FIELD_HALF_L * 2.0f));
        t[26] = ball_in_fov ? 1.0f : 0.0f;
        t[27] = czero(ball_age);
        for (int k = 0; k < 8; ++k) { t[28 + k] = b_four[k]; t[60 + k] = b_four[k]; }
        t[36] = 1.0f;
        mk_base[1] = 1u;
    }

    double toi_t = 0.0; V3 toi_p = bpos, toi_v = bvel, toi_n = v3(0,0,1);
    bool has_toi = predict_ball_arena_toi(bpos, bvel, 3.0, toi_t, toi_p, toi_v, toi_n);
    double slice_dts[3] = { 0.4, 1.0, 2.0 };
    for (int s_idx = 0; s_idx < 3; ++s_idx) {
        V3 sp, sv, sn;
        float sdt;
        bool s_bounce;
        if (s_idx == 2 && has_toi) {
            sp = toi_p; sv = toi_v; sn = toi_n; sdt = (float)toi_t; s_bounce = true;
        } else {
            double target_dt = slice_dts[s_idx];
            if (has_toi && toi_t < target_dt) {
                V3 tp = toi_p, tv = toi_v, tw = bang;
                resolve_ball_bounce_preview(tp, tv, tw);
                advance_ballistic_drag_gpu(tp, tv, target_dt - toi_t, sp, sv);
                sn = toi_n; sdt = (float)target_dt; s_bounce = true;
            } else {
                advance_ballistic_drag_gpu(bpos, bvel, target_dt, sp, sv);
                sn = v3(0, 0, 1); sdt = (float)target_dt; s_bounce = false;
            }
        }
        int tok = 2 + s_idx;
        float* t = x_base + tok * ENC_IN_DIM;
        write_norm_pos(sp, t + 0);
        write_norm_vel(sv, 1.0f / BALL_MAX_SPD, t + 3);
        write_body_rel(ego_pos, ego_rot, sp, t + 6);
        write_body_vel(ego_rot, vsub(sv, ego_vel), 1.0f / BALL_MAX_SPD, t + 9);
        t[12] = czero(sn.x); t[13] = czero(sn.y); t[14] = czero(sn.z);
        t[15] = czero(sdt / 3.0f);
        t[16] = s_bounce ? 1.0f : 0.0f;
        t[17] = czero(vlen(vsub(sp, ego_pos)) / (FIELD_HALF_L * 2.0f));
        t[18] = czero(vlen(vsub(sp, own_goal)) / (FIELD_HALF_L * 2.0f));
        t[19] = czero(vlen(vsub(sp, opp_goal)) / (FIELD_HALF_L * 2.0f));
        t[26] = ball_in_fov ? 1.0f : 0.0f;
        t[27] = czero(ball_age);
        for (int k = 0; k < 8; ++k) { t[28 + k] = b_four[k]; t[60 + k] = b_four[k]; }
        t[37 + s_idx] = 1.0f;
        mk_base[tok] = 1u;
    }

    // -------------------------------------------------------------------------
    // Tokens 5..7 (Teammates) & 7..10 (Opponents) — Permutation-Invariant Sort
    // -------------------------------------------------------------------------
    CanonCarRec allies[3]; int n_allies = 0;
    CanonCarRec opps[3];   int n_opps = 0;

    for (int s = 0; s < MAX_CARS; ++s) {
        if (s == ego_slot) continue;
        int oc = a * MAX_CARS + s;
        unsigned int ofl = car_flags[oc];
        if (!(ofl & CF_ACTIVE)) continue;
        bool is_ally = ((s >= 3 ? 1 : 0) == ego_team);

        CanonCarRec rec;
        rec.slot = s;
        rec.is_ally = is_ally;
        if (use_elite_vision != 0) {
            const float* d = sc_base + s * SCAR_STRIDE;
            rec.pos = sym_vec(v3(d[0], d[1], d[2]), inv_t, mir_x);
            rec.vel = sym_vec(v3(d[3], d[4], d[5]), inv_t, mir_x);
            rec.rot = sym_rot(load_rot(d + 6), inv_t, mir_x);
            rec.ang = sym_ang(v3(d[15], d[16], d[17]), inv_t, mir_x);
            rec.boost = d[18];
            unsigned int sfl = (unsigned int)d[19];
            rec.on_ground = (sfl & CF_ON_GROUND) != 0u;
            rec.is_supersonic = (sfl & CF_IS_SUPERSONIC) != 0u;
            rec.has_flip_reset = (sfl & CF_HAS_FLIP_RESET) != 0u;
            rec.is_demolished = (sfl & CF_IS_DEMOLISHED) != 0u;
            rec.demo_timer = rec.is_demolished ? fmaxf(d[20] - now, 0.0f) : 0.0f;
            rec.steadiness = d[21];
            rec.in_fov = (d[22] > 0.5f);
            rec.obs_age = d[23];
        } else {
            rec.pos = sym_vec(v3(car_pos[oc*3+0], car_pos[oc*3+1], car_pos[oc*3+2]), inv_t, mir_x);
            rec.vel = sym_vec(v3(car_vel[oc*3+0], car_vel[oc*3+1], car_vel[oc*3+2]), inv_t, mir_x);
            rec.rot = sym_rot(load_rot(car_rot + oc * 9), inv_t, mir_x);
            rec.ang = sym_ang(v3(car_ang[oc*3+0], car_ang[oc*3+1], car_ang[oc*3+2]), inv_t, mir_x);
            rec.boost = car_scalars[oc * CS_STRIDE + CS_BOOST];
            rec.on_ground = (ofl & CF_ON_GROUND) != 0u;
            rec.is_supersonic = (ofl & CF_IS_SUPERSONIC) != 0u;
            rec.has_flip_reset = (ofl & CF_HAS_FLIP_RESET) != 0u;
            rec.is_demolished = (ofl & CF_IS_DEMOLISHED) != 0u;
            rec.demo_timer = rec.is_demolished ? fmaxf(car_scalars[oc * CS_STRIDE + CS_RESPAWN_AT] - now, 0.0f) : 0.0f;
            rec.steadiness = 1.0f;
            rec.in_fov = true;
            rec.obs_age = 0.0f;
        }
        if (is_ally && n_allies < 3) allies[n_allies++] = rec;
        else if (!is_ally && n_opps < 3) opps[n_opps++] = rec;
    }

    // Sort allies (bubble sort <= 2 elements)
    for (int i = 0; i < n_allies; ++i) {
        for (int j = i + 1; j < n_allies; ++j) {
            float db_i = vlen_sq(vsub(allies[i].pos, bpos));
            float db_j = vlen_sq(vsub(allies[j].pos, bpos));
            bool swap = (db_j < db_i)
                || (db_j == db_i && vlen_sq(vsub(allies[j].pos, ego_pos)) < vlen_sq(vsub(allies[i].pos, ego_pos)))
                || (db_j == db_i && allies[j].pos.x < allies[i].pos.x);
            if (swap) { CanonCarRec tmp = allies[i]; allies[i] = allies[j]; allies[j] = tmp; }
        }
    }
    // Sort opps by threat score
    for (int i = 0; i < n_opps; ++i) {
        for (int j = i + 1; j < n_opps; ++j) {
            float ti = vlen(vsub(opps[i].pos, bpos)) + 0.25f * vlen(vsub(opps[i].pos, own_goal));
            float tj = vlen(vsub(opps[j].pos, bpos)) + 0.25f * vlen(vsub(opps[j].pos, own_goal));
            bool swap = (tj < ti)
                || (tj == ti && vlen_sq(vsub(opps[j].pos, ego_pos)) < vlen_sq(vsub(opps[i].pos, ego_pos)))
                || (tj == ti && opps[j].pos.x < opps[i].pos.x);
            if (swap) { CanonCarRec tmp = opps[i]; opps[i] = opps[j]; opps[j] = tmp; }
        }
    }

    for (int grp = 0; grp < 2; ++grp) {
        int cnt = (grp == 0) ? (n_allies < 2 ? n_allies : 2) : (n_opps < 3 ? n_opps : 3);
        int base_tok = (grp == 0) ? 5 : 7;
        for (int i = 0; i < cnt; ++i) {
            const CanonCarRec& rec = (grp == 0) ? allies[i] : opps[i];
            int tok = base_tok + i;
            float* t = x_base + tok * ENC_IN_DIM;
            float f_age[8];
            write_fourier_age(rec.obs_age, f_age);
            V3 bang_b = m3_tmul_v(rec.rot, rec.ang);
            float bn = clampf(rec.boost / CAR_BOOST_MAX, 0.0f, 1.0f);
            write_norm_pos(rec.pos, t + 0);
            write_norm_vel(rec.vel, 1.0f / CAR_MAX_SPD, t + 3);
            write_body_rel(ego_pos, ego_rot, rec.pos, t + 6);
            write_body_vel(ego_rot, vsub(rec.vel, ego_vel), 1.0f / CAR_MAX_SPD, t + 9);
            t[12] = czero(rec.rot.c0.x); t[13] = czero(rec.rot.c0.y); t[14] = czero(rec.rot.c0.z);
            t[15] = czero(rec.rot.c2.x); t[16] = czero(rec.rot.c2.y); t[17] = czero(rec.rot.c2.z);
            t[18] = czero(bang_b.x / CAR_MAX_ANG);
            t[19] = czero(bang_b.y / CAR_MAX_ANG);
            t[20] = czero(bang_b.z / CAR_MAX_ANG);
            t[21] = czero(bn);
            t[22] = czero(sqrtf(bn));
            t[23] = rec.on_ground ? 1.0f : 0.0f;
            t[24] = rec.is_supersonic ? 1.0f : 0.0f;
            t[25] = rec.has_flip_reset ? 1.0f : 0.0f;
            t[26] = rec.is_demolished ? 1.0f : 0.0f;
            t[27] = czero(clampf(rec.demo_timer / 3.0f, 0.0f, 1.0f));
            t[28] = czero(vlen(vsub(rec.pos, bpos)) / (FIELD_HALF_L * 2.0f));
            t[29] = czero(vlen(vsub(rec.pos, ego_pos)) / (FIELD_HALF_L * 2.0f));
            t[30] = czero(rec.steadiness);
            t[31] = rec.in_fov ? 1.0f : 0.0f;
            t[32] = czero(rec.obs_age);
            for (int k = 0; k < 8; ++k) { t[33 + k] = f_age[k]; t[60 + k] = f_age[k]; }
            mk_base[tok] = 1u;
        }
    }

    // -------------------------------------------------------------------------
    // Tokens 10..16 (6 Big Pads) & 16..20 (4 Small-Pad Quadrants)
    // -------------------------------------------------------------------------
    CanonPadRec cpads[NUM_PADS];
    for (int ci = 0; ci < NUM_PADS; ++ci) {
        int post_inv = mir_x ? MIRROR_X_PAD_MAP[ci] : ci;
        int raw_idx = inv_t ? (33 - post_inv) : post_inv;
        cpads[ci].pos = v3(PAD_X[ci], PAD_Y[ci], PAD_Z[ci]);
        cpads[ci].is_big = (PAD_BIG[ci] != 0);
        if (use_elite_vision != 0) {
            const float* d = sp_base + raw_idx * SPAD_STRIDE;
            bool act = (d[0] > 0.5f) || (now >= d[1]);
            cpads[ci].is_active = act;
            cpads[ci].cooldown = (d[0] > 0.5f) ? 0.0f : fmaxf(d[1] - now, 0.0f);
            cpads[ci].in_fov = (d[2] > 0.5f);
            cpads[ci].obs_age = d[3];
        } else {
            float resp = pad_respawn_at[a * NUM_PADS + raw_idx];
            bool act = (resp <= now);
            cpads[ci].is_active = act;
            cpads[ci].cooldown = act ? 0.0f : fmaxf(resp - now, 0.0f);
            cpads[ci].in_fov = true;
            cpads[ci].obs_age = 0.0f;
        }
    }

    for (int si = 0; si < 6; ++si) {
        const CanonPadRec& pad = cpads[BIG_PAD_IDX[si]];
        int tok = 10 + si;
        float* t = x_base + tok * ENC_IN_DIM;
        float f_age[8];
        write_fourier_age(pad.obs_age, f_age);
        float avail = 1.0f / (1.0f + fmaxf(pad.cooldown, 0.0f) / 10.0f);
        float dist = vlen(vsub(ego_pos, pad.pos));
        write_norm_pos(pad.pos, t + 0);
        write_body_rel(ego_pos, ego_rot, pad.pos, t + 3);
        t[6] = czero(dist / (FIELD_HALF_L * 2.0f));
        t[7] = czero(avail);
        t[8] = pad.is_active ? 1.0f : 0.0f;
        t[9] = czero(clampf(pad.cooldown / 10.0f, 0.0f, 1.0f));
        t[10] = pad.in_fov ? 1.0f : 0.0f;
        t[11] = czero(pad.obs_age);
        for (int k = 0; k < 8; ++k) { t[12 + k] = f_age[k]; t[60 + k] = f_age[k]; }
        mk_base[tok] = 1u;
    }

    for (int q = 0; q < 4; ++q) {
        bool want_r = ((q & 1) == 1);
        bool want_o = ((q & 2) == 2);
        float tot_w = 0.0f, act_w = 0.0f, r_sum = 0.0f, a_sum = 0.0f, max_inf = 0.0f;
        float near_d = 1e30f; V3 near_p = v3(0,0,0); bool has_act = false;
        for (int ci = 0; ci < NUM_PADS; ++ci) {
            const CanonPadRec& pad = cpads[ci];
            if (pad.is_big) continue;
            float xm = (fabsf(pad.pos.x) <= 1.0f) ? 0.5f : (((pad.pos.x > 0.0f) == want_r) ? 1.0f : 0.0f);
            float ym = (fabsf(pad.pos.y) <= 1.0f) ? 0.5f : (((pad.pos.y > 0.0f) == want_o) ? 1.0f : 0.0f);
            float w = xm * ym;
            if (w <= 0.0f) continue;
            tot_w += w;
            r_sum += w * (1.0f / (1.0f + fmaxf(pad.cooldown, 0.0f) / 4.0f));
            a_sum += w * pad.obs_age;
            if (pad.is_active) {
                act_w += w;
                float d = vlen(vsub(ego_pos, pad.pos));
                float inf = expf(-d / 1200.0f);
                if (inf > max_inf) max_inf = inf;
                if (d < near_d || (fabsf(d - near_d) < 1e-4f && fabsf(pad.pos.x) < fabsf(near_p.x))) {
                    near_d = d; near_p = pad.pos; has_act = true;
                }
            }
        }
        float inv_tot = (tot_w > 1e-6f) ? (1.0f / tot_w) : 0.0f;
        float m_age = a_sum * inv_tot;
        float f_age[8]; write_fourier_age(m_age, f_age);
        int tok = 16 + q;
        float* t = x_base + tok * ENC_IN_DIM;
        t[q] = 1.0f;
        t[4] = czero(max_inf);
        t[5] = czero(act_w * inv_tot);
        t[6] = czero(r_sum * inv_tot);
        if (has_act) {
            write_body_rel(ego_pos, ego_rot, near_p, t + 7);
            t[10] = czero(near_d / (FIELD_HALF_L * 2.0f));
            t[11] = 1.0f;
        }
        t[12] = czero(m_age);
        for (int k = 0; k < 8; ++k) { t[13 + k] = f_age[k]; t[60 + k] = f_age[k]; }
        mk_base[tok] = 1u;
    }

    // -------------------------------------------------------------------------
    // Token 20: Global Context
    // -------------------------------------------------------------------------
    {
        int own_sc = (ego_team == 0) ? scores[a*2+0] : scores[a*2+1];
        int opp_sc = (ego_team == 0) ? scores[a*2+1] : scores[a*2+0];
        bool is_ot = (in_overtime[a] != 0u);
        bool is_ko = (fabsf(bpos.x) < 5.0f && fabsf(bpos.y) < 5.0f && vlen_sq(bvel) < 1.0f);
        float ego_bd = vlen(vsub(ego_pos, bpos));
        bool is_lg = is_ko;
        for (int i = 0; i < n_allies; ++i) {
            float ad = vlen(vsub(allies[i].pos, bpos));
            if (!(ego_bd + 10.0f < ad || (fabsf(ego_bd - ad) <= 10.0f && ego_pos.x <= allies[i].pos.x))) {
                is_lg = false;
            }
        }
        V3 to_own = vsub(own_goal, bpos);
        V3 to_opp = vsub(opp_goal, bpos);
        float own_d = vlen(to_own), opp_d = vlen(to_opp);
        V3 to_own_dir = vnorm_or(to_own, v3(0, -1, 0));
        V3 to_opp_dir = vnorm_or(to_opp, v3(0,  1, 0));

        float* t = x_base + 20 * ENC_IN_DIM;
        t[0] = czero(((float)own_sc - (float)opp_sc) / 10.0f);
        t[1] = czero(clampf(trem / 300.0f, 0.0f, 2.0f));
        t[2] = is_ot ? 1.0f : 0.0f;
        t[3] = is_ko ? 1.0f : 0.0f;
        t[4] = is_lg ? 1.0f : 0.0f;
        t[5] = czero((float)(n_allies + 1) / 3.0f);
        t[6] = czero((float)n_opps / 3.0f);
        t[7] = czero(to_own_dir.x); t[8] = czero(to_own_dir.y); t[9] = czero(to_own_dir.z);
        t[10] = czero(own_d / (FIELD_HALF_L * 2.0f));
        t[11] = czero(to_opp_dir.x); t[12] = czero(to_opp_dir.y); t[13] = czero(to_opp_dir.z);
        t[14] = czero(opp_d / (FIELD_HALF_L * 2.0f));
        int eb = (event_bucket >= 0 && event_bucket <= 5) ? event_bucket : 3;
        t[15 + eb] = 1.0f;
        t[21] = czero(logf(1.0f + fmaxf(dt_event_secs, 0.0f) / 0.01f));
        const float* cc = ccs_summary + cidx * 4;
        for (int k = 0; k < 4; ++k) t[22 + k] = czero(cc[k]);
        write_fourier_age(0.0f, t + 60);
        mk_base[20] = 1u;
        (void)ts;
    }

    // -------------------------------------------------------------------------
    // Tokens 21..28: Working Memory & Gollwitzer Intention Cues
    // -------------------------------------------------------------------------
    const float* wm_base = working_memory + cidx * WM_SLOTS * WM_STRIDE;
    for (int i = 0; i < WM_SLOTS; ++i) {
        const float* w = wm_base + i * WM_STRIDE;
        if (w[0] < 0.5f) continue;
        int tok = 21 + i;
        float* t = x_base + tok * ENC_IN_DIM;
        float f_age[8]; write_fourier_age(w[2], f_age);
        t[0] = (w[1] > 0.5f) ? 1.0f : 0.0f;
        t[1] = czero(w[3]);
        t[2] = czero(w[2]);
        t[3] = 1.0f;
        for (int k = 0; k < 8; ++k) { t[4 + k] = f_age[k]; t[60 + k] = f_age[k]; }
        for (int k = 0; k < 48; ++k) t[12 + k] = czero(w[4 + k]);
        mk_base[tok] = 1u;
    }
}

// =========================================================================
// Kernel 5: Sample Beta + Masked Bernoulli from actor_out[B, 17] -> GpuMotorState
//           Fixes CAPS bug by outputting prev_cont_mu strictly in (0, 1)!
// =========================================================================
__device__ __forceinline__ float softplus_gpu(float x) {
    return log1pf(expf(-fabsf(x))) + fmaxf(x, 0.0f);
}
__device__ __forceinline__ float sigmoid_gpu(float x) {
    if (x >= 0.0f) return 1.0f / (1.0f + expf(-x));
    float e = expf(x);
    return e / (1.0f + e);
}
__device__ double lgamma_d(double x) {
    double acc = 0.0;
    while (x < 8.0) { acc -= log(x); x += 1.0; }
    double r = 1.0 / x, r2 = r * r;
    double ser = r * ((1.0/12.0) - r2 * ((1.0/360.0) - r2 * ((1.0/1260.0) - r2 * (1.0/1680.0))));
    return acc + (x - 0.5) * log(x) - x + 0.9189385332046727 + ser;
}
__device__ double digamma_d(double x) {
    double acc = 0.0;
    while (x < 8.0) { acc -= 1.0 / x; x += 1.0; }
    double r = 1.0 / x, r2 = r * r;
    double ser = -0.5 * r - r2 * ((1.0/12.0) - r2 * ((1.0/120.0) - r2 * ((1.0/252.0) - r2 * (1.0/240.0))));
    return acc + log(x) + ser;
}
__device__ double sample_gamma_ge1_gpu(double shape, unsigned long long& rng) {
    double d = shape - 1.0 / 3.0;
    double c = 1.0 / sqrt(9.0 * d);
    for (int it = 0; it < 64; ++it) {
        double z = (double)sm64_normal(rng);
        double v = 1.0 + c * z;
        if (v <= 0.0) continue;
        double v3 = v * v * v;
        double u = fmin(fmax((double)sm64_f32(rng), 1e-7), 1.0 - 1e-7);
        double z2 = z * z;
        if (u < 1.0 - 0.0331 * z2 * z2) return d * v3;
        if (log(u) < 0.5 * z2 + d * (1.0 - v3 + log(v3))) return d * v3;
    }
    return shape;
}

extern "C" __global__ void vm_sample_actor_to_motor(
    int n_agents,
    const int* __restrict__ agent_car_indices,
    const float* __restrict__ actor_out,      // [n_agents * 17]
    const unsigned int* __restrict__ mirror_x,// [n_agents]
    int stochastic,
    int timing_reactive,
    const float* __restrict__ arena_time,
    const float* __restrict__ car_pos,
    const float* __restrict__ car_vel,
    const float* __restrict__ car_rot,
    const float* __restrict__ car_scalars,
    const unsigned int* __restrict__ car_flags,
    const float* __restrict__ motor_persona,
    float* __restrict__ motor_axes,
    float* __restrict__ motor_btns,
    float* __restrict__ motor_meta,
    unsigned long long* __restrict__ agent_rng,
    // Rollout outputs (nullable when only evaluating)
    float* __restrict__ out_cont_u01,      // [n_agents * 6]
    float* __restrict__ out_cont_mean_u01, // [n_agents * 6] in (0, 1) for exact CAPS!
    float* __restrict__ out_cont_mask,     // [n_agents * 6] physically active continuous mask
    float* __restrict__ out_bin_taken,     // [n_agents * 5]
    float* __restrict__ out_bin_mask,      // [n_agents * 5]
    float* __restrict__ out_log_prob,      // [n_agents]
    float* __restrict__ out_entropy        // [n_agents]
) {
    int bi = blockIdx.x * blockDim.x + threadIdx.x;
    if (bi >= n_agents) return;

    int cidx = agent_car_indices[bi];
    int a = cidx / MAX_CARS;
    float now = arena_time[a];
    unsigned long long rng = agent_rng[cidx];
    const float* logits = actor_out + (size_t)bi * ACTOR_OUT;

    unsigned int fl = car_flags[cidx];
    bool on_gnd = ((fl & CF_ON_GROUND) != 0u);

    // 1. Sample legal binary buttons FIRST so cont_allowed[2..5] (pitch/yaw/roll) activates
    //    strictly in air OR on the exact jump takeoff tick (`!on_gnd || bin_take[0]`), giving
    //    full 1-step cerebellar flip/speedflip pre-aim with ZERO ground no-op logp noise!
    V3 cp = v3(car_pos[cidx*3+0], car_pos[cidx*3+1], car_pos[cidx*3+2]);
    V3 cv = v3(car_vel[cidx*3+0], car_vel[cidx*3+1], car_vel[cidx*3+2]);
    M3 cr = load_rot(car_rot + cidx * 9);
    float boost = car_scalars[cidx * CS_STRIDE + CS_BOOST];
    bool allow_jump = on_gnd
        || ((fl & (CF_CAN_FLIP | CF_IS_HOLDING_JUMP | CF_HAS_FLIP_RESET)) != 0u)
        || car_is_roof_stuck(cp, cv, cr, fl);
    bool allow_boost = (boost > 0.05f);
    bool allowed[5] = { allow_jump, allow_boost, true, true, true };
    bool bin_take[5] = { false, false, false, false, false };
    double lp = 0.0, ent = 0.0;

    for (int j = 0; j < ACTOR_BIN; ++j) {
        double p = fmin(fmax((double)sigmoid_gpu(logits[12 + j]), 1e-6), 1.0 - 1e-6);
        if (allowed[j]) {
            bool tk = (stochastic != 0) ? ((double)sm64_f32(rng) < p) : (p >= 0.5);
            bin_take[j] = tk;
            lp += tk ? log(p) : log(1.0 - p);
            ent += -(p * log(p) + (1.0 - p) * log(1.0 - p));
        }
    }

    // 2. Sample 6 continuous Beta channels with exact causal ground/air + jump-takeoff mask!
    bool air_or_jump = (!on_gnd) || bin_take[0];
    bool cont_allowed[ACTOR_CONT] = { true, on_gnd, air_or_jump, air_or_jump, air_or_jump, true };

    float u01[ACTOR_CONT];
    float mean_u01[ACTOR_CONT];
    float cont_val[ACTOR_CONT];

    for (int i = 0; i < ACTOR_CONT; ++i) {
        double al = (double)softplus_gpu(logits[2*i]) + 1.0;
        double be = (double)softplus_gpu(logits[2*i+1]) + 1.0;
        double mu = al / (al + be);
        double u;
        if (stochastic != 0 && cont_allowed[i]) {
            double ga = sample_gamma_ge1_gpu(al, rng);
            double gb = sample_gamma_ge1_gpu(be, rng);
            u = fmin(fmax(ga / (ga + gb), 1e-5), 1.0 - 1e-5);
        } else {
            u = fmin(fmax(mu, 1e-5), 1.0 - 1e-5);
        }
        if (cont_allowed[i]) {
            double ln_b = lgamma_d(al) + lgamma_d(be) - lgamma_d(al + be);
            lp += (al - 1.0) * log(u) + (be - 1.0) * log(1.0 - u) - ln_b;
            ent += ln_b - (al - 1.0) * digamma_d(al) - (be - 1.0) * digamma_d(be) + (al + be - 2.0) * digamma_d(al + be);
        }
        u01[i] = (float)u;
        mean_u01[i] = (float)fmin(fmax(mu, 1e-5), 1.0 - 1e-5);
        // 6% boundary margin unlocks full +-1.00 throttle/steer/flip authority at healthy Beta concentration!
        cont_val[i] = clampf((float)(2.24 * u - 1.12), -1.0f, 1.0f);
    }

    if (out_cont_u01 != nullptr) {
        for (int i = 0; i < ACTOR_CONT; ++i) {
            out_cont_u01[bi * ACTOR_CONT + i] = u01[i];
            out_cont_mean_u01[bi * ACTOR_CONT + i] = mean_u01[i];
            out_cont_mask[bi * ACTOR_CONT + i] = cont_allowed[i] ? 1.0f : 0.0f;
        }
        for (int j = 0; j < ACTOR_BIN; ++j) {
            out_bin_taken[bi * ACTOR_BIN + j] = bin_take[j] ? 1.0f : 0.0f;
            out_bin_mask[bi * ACTOR_BIN + j] = allowed[j] ? 1.0f : 0.0f;
        }
        out_log_prob[bi] = (float)lp;
        out_entropy[bi] = (float)ent;
    }

    // Equivariantly unmirror [steer, yaw, roll, swivel_x]
    bool mir = (mirror_x[bi] != 0u);
    float targets[5] = {
        cont_val[0],
        mir ? -cont_val[1] : cont_val[1],
        cont_val[2],
        mir ? -cont_val[3] : cont_val[3],
        mir ? -cont_val[4] : cont_val[4]
    };
    float swivel_x = mir ? -cont_val[5] : cont_val[5];

    // Feed MotorController::set_intent
    const float* mp = motor_persona + cidx * MPERS_STRIDE;
    float* ma = motor_axes + cidx * 5 * MAXIS_STRIDE;
    float* mb = motor_btns + cidx * 3 * MBTN_STRIDE;
    float* mm = motor_meta + cidx * MMETA_STRIDE;

    // Store active-vision commands
    mm[13] = bin_take[3] ? 1.0f : 0.0f; // ball_cam_toggle
    mm[14] = clampf(swivel_x, -1.0f, 1.0f);
    mm[15] = bin_take[4] ? 1.0f : 0.0f; // look_back

    if (mp[7] < 0.5f) {
        // Machine passthrough
        for (int ax = 0; ax < 5; ++ax) {
            float* d = ma + ax * MAXIS_STRIDE;
            d[0] = targets[ax]; d[1] = targets[ax]; d[2] = targets[ax]; d[9] = 0.0f;
        }
        for (int j = 0; j < 3; ++j) {
            float* b = mb + j * MBTN_STRIDE;
            b[0] = bin_take[j] ? 1.0f : 0.0f;
            b[1] = b[0]; b[2] = 0.0f; b[5] = now;
        }
    } else {
        float ds = targets[1] - ma[1 * MAXIS_STRIDE + 0];
        float dp = targets[2] - ma[2 * MAXIS_STRIDE + 0];
        float dy = targets[3] - ma[3 * MAXIS_STRIDE + 0];
        float stick_norm = sqrtf(ds*ds + dp*dp + dy*dy);
        float thresh = 0.35f;

        for (int ax = 0; ax < 5; ++ax) {
            float* d = ma + ax * MAXIS_STRIDE;
            float delta = targets[ax] - d[0];
            d[1] = targets[ax];
            float anorm = (ax >= 1 && ax <= 3) ? stick_norm : fabsf(delta);
            bool in_flick = (d[9] > 0.5f) && (now < d[10] + d[11]);
            if (!in_flick && anorm > thresh && fabsf(delta) > 0.05f) {
                float bits = log2f(anorm / 0.12f + 1.0f);
                float dur = clampf(mp[3] + mp[4] * bits, 0.028f, 0.095f);
                d[9] = 1.0f; d[10] = now; d[11] = dur; d[12] = d[0]; d[13] = delta;
                d[3] = targets[ax]; d[4] = targets[ax]; d[5] = now; d[6] = 0.030f; d[7] = 1.0f;
                mm[12] += 1.0f; // flick_count
            } else if (!in_flick) {
                if (d[7] < 0.5f || now < d[5]) {
                    d[3] = targets[ax]; d[4] = targets[ax]; d[5] = now; d[6] = 0.030f; d[7] = 1.0f;
                } else if (fabsf(targets[ax] - d[4]) >= 1e-6f) {
                    float u = clampf((now - d[5]) / fmaxf(d[6], 0.010f), 0.0f, 1.0f);
                    float cur = d[3] + (d[4] - d[3]) * u;
                    d[6] = clampf(now - d[5], 0.010f, 0.050f);
                    d[3] = cur; d[4] = targets[ax]; d[5] = now;
                }
            }
        }

        // Button channels (jump, boost, handbrake)
        for (int j = 0; j < 3; ++j) {
            float* b = mb + j * MBTN_STRIDE;
            float want = bin_take[j] ? 1.0f : 0.0f;
            if (fabsf(want - b[1]) < 0.5f) continue;
            b[1] = want;
            float delay = 0.0f;
            if (timing_reactive == 0) {
                float jit = clampf(sm64_normal(rng) * 0.004f, -0.008f, 0.012f);
                float late = (sm64_f32(rng) < 0.020f) ? 0.008f : 0.0f;
                delay = fmaxf(0.0f, jit + late);
            } else {
                float since = fmaxf(0.0f, now - b[5]);
                float fw = fmaxf(0.0f, 0.038f - since);
                delay = fw + 0.006f * sm64_f32(rng);
            }
            if (delay <= 1e-6f) {
                b[0] = want; b[2] = 0.0f; b[5] = now;
            } else {
                b[2] = 1.0f; b[3] = want; b[4] = now + delay;
            }
        }
    }

    agent_rng[cidx] = rng;
}
"#;

/// GPU-resident Active Vision (`110°` FOV + occlusion + dual-channel delay ring),
/// `Profile::elite()` / `Profile::machine()` Neuromuscular Motor Controller, and Canonical Obs Builder.
pub struct GpuVisionMotorBatch {
    pub env: Arc<CudaEnv>,
    pub n_arenas: usize,
    pub use_elite: bool,
    pub vram_allocated_bytes: usize,

    fn_init_cars: CudaFunction,
    fn_push_ring: CudaFunction,
    fn_step_motor: CudaFunction,
    fn_vision_obs: CudaFunction,
    fn_sample_actor: CudaFunction,

    // Per-arena delay ring
    pub last_kickoff_seen: CudaSlice<u32>, // [n_arenas]
    pub ring_head: CudaSlice<i32>,         // [n_arenas]
    pub ring_len: CudaSlice<i32>,          // [n_arenas]
    pub ring_time: CudaSlice<f32>,         // [n_arenas * 32]
    pub ring_ball: CudaSlice<f32>,         // [n_arenas * 32 * 6]
    pub ring_cars: CudaSlice<f32>,         // [n_arenas * 32 * 6 * 6]

    // Per-car vision + motor state (n_arenas * 6)
    pub cam_state: CudaSlice<f32>,          // [n_cars * 16]
    pub own_glide: CudaSlice<f32>,          // [n_cars * 9]
    pub seen_ball: CudaSlice<f32>,          // [n_cars * 14]
    pub seen_cars: CudaSlice<f32>,          // [n_cars * 6 * 26]
    pub seen_pads: CudaSlice<f32>,          // [n_cars * 34 * 5]
    pub vis_telemetry: CudaSlice<f32>,      // [n_cars * 4]
    pub motor_persona: CudaSlice<f32>,      // [n_cars * 8]
    pub motor_axes: CudaSlice<f32>,         // [n_cars * 5 * 16]
    pub motor_osc: CudaSlice<f32>,          // [n_cars * 10 * 4]
    pub motor_btns: CudaSlice<f32>,         // [n_cars * 3 * 6]
    pub motor_meta: CudaSlice<f32>,         // [n_cars * 16]
    pub homeostatic_drives: CudaSlice<f32>, // [n_cars * 6]
    pub ccs_summary: CudaSlice<f32>,        // [n_cars * 4]
    pub working_memory: CudaSlice<f32>,     // [n_cars * 7 * 52]
    pub controlled_mask: CudaSlice<u32>,    // [n_cars] (1 = driven by GpuMotorState)
    pub agent_rng: CudaSlice<u64>,          // [n_cars]
}

impl GpuVisionMotorBatch {
    pub fn new(
        env: Arc<CudaEnv>,
        arenas: &GpuArenaBatch,
        use_elite: bool,
        seed: u64,
    ) -> Result<Self> {
        let n_arenas = arenas.n_arenas;
        let n_cars = n_arenas * MAX_CARS_PER_ARENA;

        let fn_init_cars = env.load_kernel("gpu_obs_motor", GPU_OBS_MOTOR_CU, "vm_init_cars")?;
        let fn_push_ring = env.load_kernel(
            "gpu_obs_motor",
            GPU_OBS_MOTOR_CU,
            "vm_push_ring_and_handle_resets",
        )?;
        let fn_step_motor =
            env.load_kernel("gpu_obs_motor", GPU_OBS_MOTOR_CU, "vm_step_motor_120hz")?;
        let fn_vision_obs = env.load_kernel(
            "gpu_obs_motor",
            GPU_OBS_MOTOR_CU,
            "vm_vision_and_canonical_obs",
        )?;
        let fn_sample_actor =
            env.load_kernel("gpu_obs_motor", GPU_OBS_MOTOR_CU, "vm_sample_actor_to_motor")?;

        let last_kickoff_seen = env.alloc_u32(n_arenas)?;
        let ring_head = env.stream.alloc_zeros::<i32>(n_arenas)?;
        let ring_len = env.stream.alloc_zeros::<i32>(n_arenas)?;
        let ring_time = env.alloc_f32(n_arenas * DELAY_RING_CAP)?;
        let ring_ball = env.alloc_f32(n_arenas * DELAY_RING_CAP * 6)?;
        let ring_cars = env.alloc_f32(n_arenas * DELAY_RING_CAP * MAX_CARS_PER_ARENA * 6)?;

        let cam_state = env.alloc_f32(n_cars * CAM_STATE_STRIDE)?;
        let own_glide = env.alloc_f32(n_cars * OWN_GLIDE_STRIDE)?;
        let seen_ball = env.alloc_f32(n_cars * SEEN_BALL_STRIDE)?;
        let seen_cars = env.alloc_f32(n_cars * MAX_CARS_PER_ARENA * SEEN_CAR_STRIDE)?;
        let seen_pads = env.alloc_f32(n_cars * 34 * SEEN_PAD_STRIDE)?;
        let vis_telemetry = env.alloc_f32(n_cars * 4)?;
        let motor_persona = env.alloc_f32(n_cars * MOTOR_PERSONA_STRIDE)?;
        let motor_axes = env.alloc_f32(n_cars * 5 * MOTOR_AXIS_STRIDE)?;
        let motor_osc = env.alloc_f32(n_cars * 10 * MOTOR_OSC_STRIDE)?;
        let motor_btns = env.alloc_f32(n_cars * 3 * MOTOR_BTN_STRIDE)?;
        let motor_meta = env.alloc_f32(n_cars * MOTOR_META_STRIDE)?;
        let homeostatic_drives = env.alloc_f32(n_cars * 6)?;
        let ccs_summary = env.alloc_f32(n_cars * 4)?;
        let working_memory = env.alloc_f32(n_cars * WM_NUM_SLOTS * WM_SLOT_STRIDE)?;
        let controlled_mask = env.alloc_u32(n_cars)?;
        let agent_rng = env.stream.alloc_zeros::<u64>(n_cars).context("alloc agent_rng")?;

        let vram_allocated_bytes = n_arenas * (3 * 4 + DELAY_RING_CAP * (1 + 6 + MAX_CARS_PER_ARENA * 6) * 4)
            + n_cars
                * ((CAM_STATE_STRIDE
                    + OWN_GLIDE_STRIDE
                    + SEEN_BALL_STRIDE
                    + MAX_CARS_PER_ARENA * SEEN_CAR_STRIDE
                    + 34 * SEEN_PAD_STRIDE
                    + 4
                    + MOTOR_PERSONA_STRIDE
                    + 5 * MOTOR_AXIS_STRIDE
                    + 10 * MOTOR_OSC_STRIDE
                    + 3 * MOTOR_BTN_STRIDE
                    + MOTOR_META_STRIDE
                    + 6
                    + 4
                    + WM_NUM_SLOTS * WM_SLOT_STRIDE)
                    * 4
                    + 4
                    + 8);

        let mut vm = Self {
            env,
            n_arenas,
            use_elite,
            vram_allocated_bytes,
            fn_init_cars,
            fn_push_ring,
            fn_step_motor,
            fn_vision_obs,
            fn_sample_actor,
            last_kickoff_seen,
            ring_head,
            ring_len,
            ring_time,
            ring_ball,
            ring_cars,
            cam_state,
            own_glide,
            seen_ball,
            seen_cars,
            seen_pads,
            vis_telemetry,
            motor_persona,
            motor_axes,
            motor_osc,
            motor_btns,
            motor_meta,
            homeostatic_drives,
            ccs_summary,
            working_memory,
            controlled_mask,
            agent_rng,
        };
        vm.reinit(arenas, use_elite, seed)?;
        Ok(vm)
    }

    pub fn reinit(&mut self, arenas: &GpuArenaBatch, use_elite: bool, seed: u64) -> Result<()> {
        ensure!(arenas.n_arenas == self.n_arenas, "arena count mismatch");
        self.use_elite = use_elite;
        let n_arenas_i = self.n_arenas as i32;
        let elite_i = if use_elite { 1i32 } else { 0i32 };
        let total_cars = self.n_arenas * MAX_CARS_PER_ARENA;
        let cfg = LaunchConfig {
            grid_dim: (total_cars.div_ceil(128) as u32, 1, 1),
            block_dim: (128, 1, 1),
            shared_mem_bytes: 0,
        };
        unsafe {
            self.env
                .stream
                .launch_builder(&self.fn_init_cars)
                .arg(&n_arenas_i)
                .arg(&elite_i)
                .arg(&seed)
                .arg(&arenas.ball_pos)
                .arg(&arenas.ball_vel)
                .arg(&arenas.ball_ang)
                .arg(&arenas.car_pos)
                .arg(&arenas.car_vel)
                .arg(&arenas.car_rot)
                .arg(&arenas.car_ang)
                .arg(&arenas.car_scalars)
                .arg(&arenas.car_flags)
                .arg(&arenas.arena_time)
                .arg(&arenas.kickoff_idx)
                .arg(&mut self.cam_state)
                .arg(&mut self.own_glide)
                .arg(&mut self.seen_ball)
                .arg(&mut self.seen_cars)
                .arg(&mut self.seen_pads)
                .arg(&mut self.vis_telemetry)
                .arg(&mut self.motor_persona)
                .arg(&mut self.motor_axes)
                .arg(&mut self.motor_osc)
                .arg(&mut self.motor_btns)
                .arg(&mut self.motor_meta)
                .arg(&mut self.last_kickoff_seen)
                .arg(&mut self.agent_rng)
                .arg(&mut self.ring_head)
                .arg(&mut self.ring_len)
                .launch(cfg)?;
        }
        Ok(())
    }

    /// Set which car slots `[n_arenas * 6]` are driven by `GpuMotorState` (1) vs external/boss (0).
    pub fn set_controlled_mask(&mut self, mask: &[u32]) -> Result<()> {
        ensure!(mask.len() == self.n_arenas * MAX_CARS_PER_ARENA);
        self.env.stream.memcpy_htod(mask, &mut self.controlled_mask)?;
        Ok(())
    }

    /// Push live arena kinematics into the perception delay ring and handle kickoff resets.
    pub fn push_delay_ring(&mut self, arenas: &GpuArenaBatch) -> Result<()> {
        let n_arenas_i = self.n_arenas as i32;
        let cfg = LaunchConfig {
            grid_dim: (self.n_arenas.div_ceil(128) as u32, 1, 1),
            block_dim: (128, 1, 1),
            shared_mem_bytes: 0,
        };
        unsafe {
            self.env
                .stream
                .launch_builder(&self.fn_push_ring)
                .arg(&n_arenas_i)
                .arg(&arenas.arena_time)
                .arg(&arenas.kickoff_idx)
                .arg(&arenas.ball_pos)
                .arg(&arenas.ball_vel)
                .arg(&arenas.car_pos)
                .arg(&arenas.car_vel)
                .arg(&mut self.last_kickoff_seen)
                .arg(&mut self.ring_head)
                .arg(&mut self.ring_len)
                .arg(&mut self.ring_time)
                .arg(&mut self.ring_ball)
                .arg(&mut self.ring_cars)
                .arg(&mut self.cam_state)
                .arg(&mut self.own_glide)
                .launch(cfg)?;
        }
        Ok(())
    }

    /// Step all controlled `GpuMotorState`s by `1/120 s` and write masked `CarControls` into `arenas.car_controls`.
    pub fn step_motor_tick(&mut self, arenas: &mut GpuArenaBatch) -> Result<()> {
        let n_arenas_i = self.n_arenas as i32;
        let total_cars = self.n_arenas * MAX_CARS_PER_ARENA;
        let cfg = LaunchConfig {
            grid_dim: (total_cars.div_ceil(128) as u32, 1, 1),
            block_dim: (128, 1, 1),
            shared_mem_bytes: 0,
        };
        unsafe {
            self.env
                .stream
                .launch_builder(&self.fn_step_motor)
                .arg(&n_arenas_i)
                .arg(&self.controlled_mask)
                .arg(&arenas.arena_time)
                .arg(&arenas.car_pos)
                .arg(&arenas.car_vel)
                .arg(&arenas.car_rot)
                .arg(&arenas.car_scalars)
                .arg(&arenas.car_flags)
                .arg(&self.motor_persona)
                .arg(&mut self.motor_axes)
                .arg(&mut self.motor_osc)
                .arg(&mut self.motor_btns)
                .arg(&mut self.motor_meta)
                .arg(&mut self.agent_rng)
                .arg(&mut arenas.car_controls)
                .launch(cfg)?;
        }
        Ok(())
    }

    /// Update active vision (`110°` FOV + occlusion + dual-channel delay ring when `self.use_elite`)
    /// and write canonical `[B, 32, 68]` observations directly into `brain_in` + `mirror_x_out`.
    #[allow(clippy::too_many_arguments)]
    pub fn update_vision_and_build_obs(
        &mut self,
        arenas: &GpuArenaBatch,
        agent_car_indices: &CudaSlice<i32>,
        n_agents: usize,
        dt_event_secs: f32,
        event_bucket: i32,
        brain_in: &mut BrainInputBatch,
        mirror_x_out: &mut CudaSlice<u32>,
    ) -> Result<()> {
        ensure!(n_agents <= brain_in.batch_size, "n_agents > brain_in.batch_size");
        ensure!(n_agents <= mirror_x_out.len(), "n_agents > mirror_x_out.len()");
        let n_agents_i = n_agents as i32;
        let elite_i = if self.use_elite { 1i32 } else { 0i32 };
        let cfg = LaunchConfig {
            grid_dim: (n_agents.div_ceil(64) as u32, 1, 1),
            block_dim: (64, 1, 1),
            shared_mem_bytes: 0,
        };
        unsafe {
            self.env
                .stream
                .launch_builder(&self.fn_vision_obs)
                .arg(&n_agents_i)
                .arg(agent_car_indices)
                .arg(&elite_i)
                .arg(&dt_event_secs)
                .arg(&event_bucket)
                .arg(&arenas.arena_team_sizes)
                .arg(&arenas.arena_time)
                .arg(&arenas.time_remaining)
                .arg(&arenas.scores)
                .arg(&arenas.in_overtime)
                .arg(&arenas.ball_pos)
                .arg(&arenas.ball_vel)
                .arg(&arenas.ball_ang)
                .arg(&arenas.ball_last_touch_car)
                .arg(&arenas.ball_last_touch_team)
                .arg(&arenas.pad_respawn_at)
                .arg(&arenas.car_pos)
                .arg(&arenas.car_vel)
                .arg(&arenas.car_rot)
                .arg(&arenas.car_ang)
                .arg(&arenas.car_surf_n)
                .arg(&arenas.car_flip_tq)
                .arg(&arenas.car_scalars)
                .arg(&arenas.car_flags)
                .arg(&self.ring_head)
                .arg(&self.ring_len)
                .arg(&self.ring_time)
                .arg(&self.ring_ball)
                .arg(&self.ring_cars)
                .arg(&mut self.cam_state)
                .arg(&mut self.own_glide)
                .arg(&mut self.seen_ball)
                .arg(&mut self.seen_cars)
                .arg(&mut self.seen_pads)
                .arg(&mut self.vis_telemetry)
                .arg(&self.motor_meta)
                .arg(&self.homeostatic_drives)
                .arg(&self.ccs_summary)
                .arg(&self.working_memory)
                .arg(&mut self.agent_rng)
                .arg(&mut brain_in.x_in)
                .arg(&mut brain_in.entity_types)
                .arg(&mut brain_in.valid_mask)
                .arg(&mut brain_in.dt_e)
                .arg(mirror_x_out)
                .launch(cfg)?;
        }
        Ok(())
    }

    /// Sample Beta + Masked Bernoulli actions directly on GPU from `actor_out[n_agents * 17]`,
    /// unmirror via `mirror_x`, feed `GpuMotorState`, and optionally write rollout action buffers
    /// (with `cont_mean_u01` strictly in `(0, 1)` for exact CAPS temporal smoothness!).
    #[allow(clippy::too_many_arguments)]
    pub fn sample_actor_to_motor(
        &mut self,
        arenas: &GpuArenaBatch,
        agent_car_indices: &CudaSlice<i32>,
        n_agents: usize,
        actor_out: &CudaSlice<f32>,
        mirror_x: &CudaSlice<u32>,
        stochastic: bool,
        timing_reactive: bool,
        mut rollout_out: Option<&mut GpuSampledActionStep>,
    ) -> Result<()> {
        ensure!(actor_out.len() >= n_agents * ACTOR_OUT);
        let n_agents_i = n_agents as i32;
        let stoch_i = if stochastic { 1i32 } else { 0i32 };
        let react_i = if timing_reactive { 1i32 } else { 0i32 };
        let cfg = LaunchConfig {
            grid_dim: (n_agents.div_ceil(128) as u32, 1, 1),
            block_dim: (128, 1, 1),
            shared_mem_bytes: 0,
        };

        use cudarc::driver::DevicePtrMut;
        let null_ptr: u64 = 0;
        if let Some(ro) = rollout_out.as_deref_mut() {
            ensure!(ro.cont_u01.len() >= n_agents * ACTOR_CONT);
            ensure!(ro.bin_taken.len() >= n_agents * ACTOR_BIN);
            let (p_u01, _g1) = ro.cont_u01.device_ptr_mut(&self.env.stream);
            let (p_mu, _g2) = ro.cont_mean_u01.device_ptr_mut(&self.env.stream);
            let (p_bt, _g3) = ro.bin_taken.device_ptr_mut(&self.env.stream);
            let (p_cm, _g2b) = ro.cont_mask.device_ptr_mut(&self.env.stream);
            let (p_bm, _g4) = ro.bin_mask.device_ptr_mut(&self.env.stream);
            let (p_lp, _g5) = ro.log_prob.device_ptr_mut(&self.env.stream);
            let (p_en, _g6) = ro.entropy.device_ptr_mut(&self.env.stream);
            unsafe {
                self.env
                    .stream
                    .launch_builder(&self.fn_sample_actor)
                    .arg(&n_agents_i)
                    .arg(agent_car_indices)
                    .arg(actor_out)
                    .arg(mirror_x)
                    .arg(&stoch_i)
                    .arg(&react_i)
                    .arg(&arenas.arena_time)
                    .arg(&arenas.car_pos)
                    .arg(&arenas.car_vel)
                    .arg(&arenas.car_rot)
                    .arg(&arenas.car_scalars)
                    .arg(&arenas.car_flags)
                    .arg(&self.motor_persona)
                    .arg(&mut self.motor_axes)
                    .arg(&mut self.motor_btns)
                    .arg(&mut self.motor_meta)
                    .arg(&mut self.agent_rng)
                    .arg(&p_u01)
                    .arg(&p_mu)
                    .arg(&p_cm)
                    .arg(&p_bt)
                    .arg(&p_bm)
                    .arg(&p_lp)
                    .arg(&p_en)
                    .launch(cfg)?;
            }
        } else {
            unsafe {
                self.env
                    .stream
                    .launch_builder(&self.fn_sample_actor)
                    .arg(&n_agents_i)
                    .arg(agent_car_indices)
                    .arg(actor_out)
                    .arg(mirror_x)
                    .arg(&stoch_i)
                    .arg(&react_i)
                    .arg(&arenas.arena_time)
                    .arg(&arenas.car_pos)
                    .arg(&arenas.car_vel)
                    .arg(&arenas.car_rot)
                    .arg(&arenas.car_scalars)
                    .arg(&arenas.car_flags)
                    .arg(&self.motor_persona)
                    .arg(&mut self.motor_axes)
                    .arg(&mut self.motor_btns)
                    .arg(&mut self.motor_meta)
                    .arg(&mut self.agent_rng)
                    .arg(&null_ptr)
                    .arg(&null_ptr)
                    .arg(&null_ptr)
                    .arg(&null_ptr)
                    .arg(&null_ptr)
                    .arg(&null_ptr)
                    .arg(&null_ptr)
                    .launch(cfg)?;
            }
        }
        Ok(())
    }

    /// Download vision telemetry `[total_secs, car_cam_secs, toggle_count, camera_check_count]`
    /// aggregated across active controlled agents.
    pub fn aggregate_vision_telemetry(&self, car_indices: &[i32]) -> Result<(f64, f64, f64)> {
        let host = self.env.stream.clone_dtoh(&self.vis_telemetry)?;
        let mut tot_s = 0.0_f64;
        let mut cc_s = 0.0_f64;
        let mut toggles = 0.0_f64;
        let mut checks = 0.0_f64;
        for &c in car_indices {
            let idx = (c as usize) * 4;
            if idx + 3 < host.len() {
                tot_s += host[idx] as f64;
                cc_s += host[idx + 1] as f64;
                toggles += host[idx + 2] as f64;
                checks += host[idx + 3] as f64;
            }
        }
        let cc_frac = if tot_s > 1e-6 { cc_s / tot_s } else { 0.0 };
        let checks_per_min = if tot_s > 1e-6 { checks * 60.0 / tot_s } else { 0.0 };
        let toggles_per_min = if tot_s > 1e-6 { toggles * 60.0 / tot_s } else { 0.0 };
        Ok((cc_frac, checks_per_min, toggles_per_min))
    }
}

/// GPU output buffers for one sampled step of `B_agents` actions.
pub struct GpuSampledActionStep {
    pub cont_u01: CudaSlice<f32>,      // [B * 6]
    pub cont_mean_u01: CudaSlice<f32>, // [B * 6] strictly in (0, 1)
    pub cont_mask: CudaSlice<f32>,     // [B * 6] physically active continuous mask
    pub bin_taken: CudaSlice<f32>,     // [B * 5]
    pub bin_mask: CudaSlice<f32>,      // [B * 5]
    pub log_prob: CudaSlice<f32>,      // [B]
    pub entropy: CudaSlice<f32>,       // [B]
}

impl GpuSampledActionStep {
    pub fn new(env: &CudaEnv, n_agents: usize) -> Result<Self> {
        Ok(Self {
            cont_u01: env.alloc_f32(n_agents * ACTOR_CONT)?,
            cont_mean_u01: env.alloc_f32(n_agents * ACTOR_CONT)?,
            cont_mask: env.alloc_f32(n_agents * ACTOR_CONT)?,
            bin_taken: env.alloc_f32(n_agents * ACTOR_BIN)?,
            bin_mask: env.alloc_f32(n_agents * ACTOR_BIN)?,
            log_prob: env.alloc_f32(n_agents)?,
            entropy: env.alloc_f32(n_agents)?,
        })
    }
}

/// Helper to upload an [`EventSimWorld`] directly into arena slot `a` of a [`GpuArenaBatch`]
/// (used for bit-exact CPU-vs-GPU observation & boss parity tests).
pub fn upload_cpu_world_to_gpu_arena(
    arenas: &mut GpuArenaBatch,
    arena_idx: usize,
    world: &thrive_sim::EventSimWorld,
) -> Result<()> {
    let env = &arenas.env;
    let a = arena_idx;
    ensure!(a < arenas.n_arenas, "arena_idx out of bounds");

    let mut bp = env.stream.clone_dtoh(&arenas.ball_pos)?;
    let mut bv = env.stream.clone_dtoh(&arenas.ball_vel)?;
    let mut bw = env.stream.clone_dtoh(&arenas.ball_ang)?;
    let mut blc = env.stream.clone_dtoh(&arenas.ball_last_touch_car)?;
    let mut blt = env.stream.clone_dtoh(&arenas.ball_last_touch_team)?;
    let mut pr = env.stream.clone_dtoh(&arenas.pad_respawn_at)?;
    let mut at = env.stream.clone_dtoh(&arenas.arena_time)?;
    let mut tr = env.stream.clone_dtoh(&arenas.time_remaining)?;
    let mut sc = env.stream.clone_dtoh(&arenas.scores)?;
    let mut ot = env.stream.clone_dtoh(&arenas.in_overtime)?;
    let mut ts = env.stream.clone_dtoh(&arenas.arena_team_sizes)?;

    let mut cp = env.stream.clone_dtoh(&arenas.car_pos)?;
    let mut cv = env.stream.clone_dtoh(&arenas.car_vel)?;
    let mut cr = env.stream.clone_dtoh(&arenas.car_rot)?;
    let mut ca = env.stream.clone_dtoh(&arenas.car_ang)?;
    let mut csn = env.stream.clone_dtoh(&arenas.car_surf_n)?;
    let mut cft = env.stream.clone_dtoh(&arenas.car_flip_tq)?;
    let mut csc = env.stream.clone_dtoh(&arenas.car_scalars)?;
    let mut cfl = env.stream.clone_dtoh(&arenas.car_flags)?;

    bp[a*3..a*3+3].copy_from_slice(&[world.ball.pos.x, world.ball.pos.y, world.ball.pos.z]);
    bv[a*3..a*3+3].copy_from_slice(&[world.ball.vel.x, world.ball.vel.y, world.ball.vel.z]);
    bw[a*3..a*3+3].copy_from_slice(&[world.ball.ang_vel.x, world.ball.ang_vel.y, world.ball.ang_vel.z]);
    blt[a] = match world.ball.last_touch_team {
        Some(thrive_sim::Team::Blue) => 0,
        Some(thrive_sim::Team::Orange) => 1,
        None => -1,
    };
    blc[a] = -1;
    at[a] = world.time as f32;
    tr[a] = world.time_remaining as f32;
    sc[a*2] = world.blue_score as i32;
    sc[a*2+1] = world.orange_score as i32;
    ot[a] = if world.phase == thrive_sim::MatchPhase::Overtime { 1 } else { 0 };

    for (i, pad) in world.arena.boost_pads.iter().enumerate().take(34) {
        pr[a*34 + i] = if pad.is_active { 0.0 } else { pad.respawn_at as f32 };
    }

    // Clear all 6 car slots in this arena first
    for s in 0..MAX_CARS_PER_ARENA {
        cfl[a * MAX_CARS_PER_ARENA + s] = 0;
    }

    let mut b_slot = 0usize;
    let mut o_slot = 3usize;
    for car in &world.cars {
        let s = match car.team {
            thrive_sim::Team::Blue => {
                let cur = b_slot;
                b_slot = (b_slot + 1).min(3);
                cur
            }
            thrive_sim::Team::Orange => {
                let cur = o_slot;
                o_slot = (o_slot + 1).min(6);
                cur
            }
        };
        if s >= 6 { continue; }
        if world.ball.last_touch_car == Some(car.id) {
            blc[a] = s as i32;
        }
        let cidx = a * MAX_CARS_PER_ARENA + s;
        cp[cidx*3..cidx*3+3].copy_from_slice(&[car.pos.x, car.pos.y, car.pos.z]);
        cv[cidx*3..cidx*3+3].copy_from_slice(&[car.vel.x, car.vel.y, car.vel.z]);
        for col in 0..3 {
            let v = car.rot.col(col);
            cr[cidx*9 + col*3 + 0] = v.x;
            cr[cidx*9 + col*3 + 1] = v.y;
            cr[cidx*9 + col*3 + 2] = v.z;
        }
        ca[cidx*3..cidx*3+3].copy_from_slice(&[car.ang_vel.x, car.ang_vel.y, car.ang_vel.z]);
        csn[cidx*3..cidx*3+3].copy_from_slice(&[car.surface_normal.x, car.surface_normal.y, car.surface_normal.z]);
        cft[cidx*3..cidx*3+3].copy_from_slice(&[car.flip_torque_local.x, car.flip_torque_local.y, car.flip_torque_local.z]);

        let sb = cidx * thrive_sim::CAR_SCALARS_STRIDE;
        csc[sb + 0] = car.boost;
        csc[sb + 1] = car.wheels_contact_avg;
        csc[sb + 2] = car.handbrake_blend;
        csc[sb + 3] = car.jump_time as f32;
        csc[sb + 4] = car.flip_timer as f32;
        csc[sb + 5] = car.flip_time as f32;
        csc[sb + 6] = car.air_time_since_jump as f32;
        csc[sb + 7] = car.boost_time as f32;
        csc[sb + 11] = car.respawn_at as f32;

        let mut fl = thrive_sim::CF_ACTIVE;
        if car.on_ground { fl |= thrive_sim::CF_ON_GROUND; }
        if car.has_jumped { fl |= thrive_sim::CF_HAS_JUMPED; }
        if car.is_holding_jump { fl |= thrive_sim::CF_IS_HOLDING_JUMP; }
        if car.has_double_jumped { fl |= thrive_sim::CF_HAS_DOUBLE_JUMPED; }
        if car.has_flipped { fl |= thrive_sim::CF_HAS_FLIPPED; }
        if car.can_flip { fl |= thrive_sim::CF_CAN_FLIP; }
        if car.is_flipping { fl |= thrive_sim::CF_IS_FLIPPING; }
        if car.got_flip_reset { fl |= thrive_sim::CF_GOT_FLIP_RESET; }
        if car.has_flip_reset { fl |= thrive_sim::CF_HAS_FLIP_RESET; }
        if car.is_boosting { fl |= thrive_sim::CF_IS_BOOSTING; }
        if car.is_supersonic { fl |= thrive_sim::CF_IS_SUPERSONIC; }
        if car.is_demolished { fl |= thrive_sim::CF_IS_DEMOLISHED; }
        cfl[cidx] = fl;
    }
    ts[a] = b_slot.max(o_slot - 3).clamp(1, 3) as u32;

    env.stream.memcpy_htod(&bp, &mut arenas.ball_pos)?;
    env.stream.memcpy_htod(&bv, &mut arenas.ball_vel)?;
    env.stream.memcpy_htod(&bw, &mut arenas.ball_ang)?;
    env.stream.memcpy_htod(&blc, &mut arenas.ball_last_touch_car)?;
    env.stream.memcpy_htod(&blt, &mut arenas.ball_last_touch_team)?;
    env.stream.memcpy_htod(&pr, &mut arenas.pad_respawn_at)?;
    env.stream.memcpy_htod(&at, &mut arenas.arena_time)?;
    env.stream.memcpy_htod(&tr, &mut arenas.time_remaining)?;
    env.stream.memcpy_htod(&sc, &mut arenas.scores)?;
    env.stream.memcpy_htod(&ot, &mut arenas.in_overtime)?;
    env.stream.memcpy_htod(&ts, &mut arenas.arena_team_sizes)?;

    env.stream.memcpy_htod(&cp, &mut arenas.car_pos)?;
    env.stream.memcpy_htod(&cv, &mut arenas.car_vel)?;
    env.stream.memcpy_htod(&cr, &mut arenas.car_rot)?;
    env.stream.memcpy_htod(&ca, &mut arenas.car_ang)?;
    env.stream.memcpy_htod(&csn, &mut arenas.car_surf_n)?;
    env.stream.memcpy_htod(&cft, &mut arenas.car_flip_tq)?;
    env.stream.memcpy_htod(&csc, &mut arenas.car_scalars)?;
    env.stream.memcpy_htod(&cfl, &mut arenas.car_flags)?;
    let _ = D_MODEL;
    Ok(())
}
