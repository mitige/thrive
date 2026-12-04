//! GPU-Batched `cublasGemmEx` BF16 Corpus Boss Runner (`<= 4` simultaneously resident bosses,
//! `~145–165 MiB` VRAM) + GPU Legacy Observation Builders (`109, 167, 225, 237, 399, 483`) +
//! GPU `AttentionSharedHead` (`nyxcontinuos-test`) + GPU `SupersonicTacticalBot`.
//!
//! Zero `#include`, zero float atomics, `arch="compute_86"`, `use_fast_math=false`.

use anyhow::{Result, anyhow, ensure};
use cudarc::driver::{CudaFunction, CudaSlice, LaunchConfig, PushKernelArg};
use half::bf16;
use std::collections::HashMap;
use std::sync::Arc;
use std::time::Instant;
use thrive_corpus::{
    ActionMode, ActivationKind, AttentionSharedHead, CorpusModel, LegacyObsKind, LinearLnActBlock,
    NUM_LOOKUP_ACTIONS, PolicyHead, make_lookup_table_90,
};
use thrive_cuda::CudaEnv;
use thrive_sim::{ArenaRunMode, GpuArenaBatch, MAX_CARS_PER_ARENA};

pub const MAX_RESIDENT_BOSSES: usize = 4;
pub const LEGACY_TIMER_STRIDE: usize = 24;

pub const GPU_BOSS_CU: &str = r#"
#define MAX_CARS 6
#define NUM_PADS 34
#define CS_STRIDE 16
#define CS_BOOST 0
#define CS_WHEELS_AVG 1
#define CS_HB_BLEND 2
#define CS_JUMP_TIME 3
#define CS_FLIP_TIMER 4
#define CS_FLIP_TIME 5
#define CS_AIR_TIME_JUMP 6
#define CS_BOOST_TIME 7
#define CS_RESPAWN_AT 11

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

#define LT_STRIDE 24
#define PI_F 3.1415926535897932385f
#define FIELD_HALF_W 4096.0f
#define FIELD_HALF_L 5120.0f
#define FIELD_CEIL_Z 2044.0f
#define BALL_R 91.25f

__constant__ int RL_TO_THRIVE_PAD[34] = {
    0, 2, 1, 4, 3, 6, 5, 7, 9, 8, 11, 10, 14, 13, 12, 18, 17, 16, 15, 21, 20, 19,
    23, 22, 25, 24, 26, 28, 27, 30, 29, 32, 31, 33
};
__constant__ float RL_PAD_X[34] = {
    0.0f, -1792.0f, 1792.0f, -3072.0f, 3072.0f, -940.0f, 940.0f, 0.0f,
    -3584.0f, 3584.0f, -1788.0f, 1788.0f, -2048.0f, 0.0f, 2048.0f, -3584.0f,
    -1024.0f, 1024.0f, 3584.0f, -2048.0f, 0.0f, 2048.0f, -1788.0f, 1788.0f,
    -3584.0f, 3584.0f, 0.0f, -940.0f, 940.0f, -3072.0f, 3072.0f, -1792.0f,
    1792.0f, 0.0f
};
__constant__ float RL_PAD_Y[34] = {
    -4240.0f, -4184.0f, -4184.0f, -4096.0f, -4096.0f, -3308.0f, -3308.0f, -2816.0f,
    -2484.0f, -2484.0f, -2300.0f, -2300.0f, -1036.0f, -1024.0f, -1036.0f, 0.0f,
    0.0f, 0.0f, 0.0f, 1036.0f, 1024.0f, 1036.0f, 2300.0f, 2300.0f,
    2484.0f, 2484.0f, 2816.0f, 3308.0f, 3308.0f, 4096.0f, 4096.0f, 4184.0f,
    4184.0f, 4240.0f
};
__constant__ float RL_PAD_Z[34] = {
    70.0f, 70.0f, 70.0f, 73.0f, 73.0f, 70.0f, 70.0f, 70.0f,
    70.0f, 70.0f, 70.0f, 70.0f, 70.0f, 70.0f, 70.0f, 73.0f,
    70.0f, 70.0f, 73.0f, 70.0f, 70.0f, 70.0f, 70.0f, 70.0f,
    70.0f, 70.0f, 70.0f, 70.0f, 70.0f, 73.0f, 73.0f, 70.0f,
    70.0f, 70.0f
};
__constant__ int RL_PAD_BIG[34] = {
    0, 0, 0, 1, 1, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 1,
    0, 0, 1, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 1, 1, 0,
    0, 0
};

struct V3 { float x, y, z; };
struct M3 { V3 c0, c1, c2; };
struct RlPhys { V3 pos, vel, ang; M3 rot; };

__device__ __forceinline__ V3 v3(float x, float y, float z) { V3 r; r.x = x; r.y = y; r.z = z; return r; }
__device__ __forceinline__ V3 vadd(V3 a, V3 b) { return v3(a.x+b.x, a.y+b.y, a.z+b.z); }
__device__ __forceinline__ V3 vsub(V3 a, V3 b) { return v3(a.x-b.x, a.y-b.y, a.z-b.z); }
__device__ __forceinline__ V3 vmul(V3 a, float s) { return v3(a.x*s, a.y*s, a.z*s); }
__device__ __forceinline__ float vdot(V3 a, V3 b) { return a.x*b.x + a.y*b.y + a.z*b.z; }
__device__ __forceinline__ float vlen_sq(V3 a) { return vdot(a, a); }
__device__ __forceinline__ float vlen(V3 a) { return sqrtf(vlen_sq(a)); }
__device__ __forceinline__ V3 vnorm_or(V3 a, V3 fb) {
    float l2 = vlen_sq(a);
    return (l2 > 1e-12f) ? vmul(a, rsqrtf(l2)) : fb;
}
__device__ __forceinline__ float clampf(float v, float lo, float hi) { return fminf(fmaxf(v, lo), hi); }
__device__ __forceinline__ V3 m3_tmul_v(M3 m, V3 v) { return v3(vdot(m.c0, v), vdot(m.c1, v), vdot(m.c2, v)); }
__device__ __forceinline__ M3 load_rot(const float* r) {
    M3 m;
    m.c0 = v3(r[0], r[1], r[2]);
    m.c1 = v3(r[3], r[4], r[5]);
    m.c2 = v3(r[6], r[7], r[8]);
    return m;
}
__device__ __forceinline__ unsigned short f32_to_bf16_rn(float f) {
    unsigned short res;
    asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(res) : "f"(f));
    return res;
}

__device__ __forceinline__ V3 to_rl_vec(V3 v) { return v3(-v.x, v.y, v.z); }
__device__ __forceinline__ V3 to_rl_ang(V3 w) { return v3(w.x, -w.y, -w.z); }
__device__ __forceinline__ V3 inv_v(V3 v) { return v3(-v.x, -v.y, v.z); }

__device__ __forceinline__ RlPhys canonical_car_rl(
    const float* car_pos, const float* car_vel, const float* car_rot, const float* car_ang,
    int cidx, bool inv
) {
    V3 p = to_rl_vec(v3(car_pos[cidx*3+0], car_pos[cidx*3+1], car_pos[cidx*3+2]));
    V3 v = to_rl_vec(v3(car_vel[cidx*3+0], car_vel[cidx*3+1], car_vel[cidx*3+2]));
    V3 w = to_rl_ang(v3(car_ang[cidx*3+0], car_ang[cidx*3+1], car_ang[cidx*3+2]));
    M3 tr = load_rot(car_rot + cidx * 9);
    // RL rot columns = [forward, right, up] where right_thrive = -left_thrive
    V3 f = to_rl_vec(tr.c0);
    V3 r = to_rl_vec(v3(-tr.c1.x, -tr.c1.y, -tr.c1.z));
    V3 u = to_rl_vec(tr.c2);
    RlPhys out;
    if (inv) {
        out.pos = inv_v(p); out.vel = inv_v(v); out.ang = inv_v(w);
        out.rot.c0 = inv_v(f); out.rot.c1 = inv_v(r); out.rot.c2 = inv_v(u);
    } else {
        out.pos = p; out.vel = v; out.ang = w;
        out.rot.c0 = f; out.rot.c1 = r; out.rot.c2 = u;
    }
    return out;
}

__device__ __forceinline__ RlPhys canonical_ball_rl(
    const float* ball_pos, const float* ball_vel, const float* ball_ang, int a, bool inv
) {
    V3 p = to_rl_vec(v3(ball_pos[a*3+0], ball_pos[a*3+1], ball_pos[a*3+2]));
    V3 v = to_rl_vec(v3(ball_vel[a*3+0], ball_vel[a*3+1], ball_vel[a*3+2]));
    V3 w = to_rl_ang(v3(ball_ang[a*3+0], ball_ang[a*3+1], ball_ang[a*3+2]));
    RlPhys out;
    out.pos = inv ? inv_v(p) : p;
    out.vel = inv ? inv_v(v) : v;
    out.ang = inv ? inv_v(w) : w;
    out.rot.c0 = v3(1,0,0); out.rot.c1 = v3(0,1,0); out.rot.c2 = v3(0,0,1);
    return out;
}

__device__ __forceinline__ bool car_has_flip_or_jump(unsigned int fl) {
    return ((fl & CF_ON_GROUND) != 0u)
        || (((fl & CF_CAN_FLIP) != 0u) && ((fl & CF_HAS_DOUBLE_JUMP) == 0u) && ((fl & CF_HAS_FLIPPED) == 0u));
}

__device__ __forceinline__ bool car_has_flip_reset_fn(unsigned int fl, float flip_timer) {
    return ((fl & CF_HAS_FLIP_RESET) != 0u)
        || (((fl & CF_ON_GROUND) == 0u) && ((fl & CF_CAN_FLIP) != 0u) && (flip_timer < 0.0f));
}

__device__ __forceinline__ void write_adv_player_29(
    float* dst,
    const float* car_pos, const float* car_vel, const float* car_rot, const float* car_ang,
    const float* car_scalars, const unsigned int* car_flags,
    int cidx, bool inv, const RlPhys& ball
) {
    const float POS_C = 1.0f / 5000.0f;
    const float VEL_C = 1.0f / 2300.0f;
    const float ANG_C = 1.0f / 3.0f;
    RlPhys cp = canonical_car_rl(car_pos, car_vel, car_rot, car_ang, cidx, inv);
    V3 lang = m3_tmul_v(cp.rot, cp.ang);
    V3 lbpos = m3_tmul_v(cp.rot, vsub(ball.pos, cp.pos));
    V3 lbvel = m3_tmul_v(cp.rot, vsub(ball.vel, cp.vel));
    unsigned int fl = car_flags[cidx];
    float boost = clampf(car_scalars[cidx * CS_STRIDE + CS_BOOST] * 0.01f, 0.0f, 1.0f);

    dst[0] = cp.pos.x * POS_C; dst[1] = cp.pos.y * POS_C; dst[2] = cp.pos.z * POS_C;
    dst[3] = cp.rot.c0.x; dst[4] = cp.rot.c0.y; dst[5] = cp.rot.c0.z;
    dst[6] = cp.rot.c2.x; dst[7] = cp.rot.c2.y; dst[8] = cp.rot.c2.z;
    dst[9] = cp.vel.x * VEL_C; dst[10] = cp.vel.y * VEL_C; dst[11] = cp.vel.z * VEL_C;
    dst[12] = cp.ang.x * ANG_C; dst[13] = cp.ang.y * ANG_C; dst[14] = cp.ang.z * ANG_C;
    dst[15] = lang.x * ANG_C; dst[16] = lang.y * ANG_C; dst[17] = lang.z * ANG_C;
    dst[18] = lbpos.x * POS_C; dst[19] = lbpos.y * POS_C; dst[20] = lbpos.z * POS_C;
    dst[21] = lbvel.x * VEL_C; dst[22] = lbvel.y * VEL_C; dst[23] = lbvel.z * VEL_C;
    dst[24] = boost;
    dst[25] = (fl & CF_ON_GROUND) ? 1.0f : 0.0f;
    dst[26] = car_has_flip_or_jump(fl) ? 1.0f : 0.0f;
    dst[27] = (fl & CF_IS_DEMOLISHED) ? 1.0f : 0.0f;
    dst[28] = (fl & CF_HAS_JUMPED) ? 1.0f : 0.0f;
}

__device__ __forceinline__ RlPhys write_ggl_player_26(
    float* dst,
    const float* car_pos, const float* car_vel, const float* car_rot, const float* car_ang,
    const float* car_scalars, const unsigned int* car_flags,
    int cidx, bool inv, const RlPhys& ball
) {
    const float INV_P = 1.0f / 2300.0f;
    const float INV_A = 1.0f / PI_F;
    RlPhys cp = canonical_car_rl(car_pos, car_vel, car_rot, car_ang, cidx, inv);
    V3 rp = vsub(ball.pos, cp.pos);
    V3 rv = vsub(ball.vel, cp.vel);
    unsigned int fl = car_flags[cidx];
    bool has_flip = ((fl & CF_CAN_FLIP) != 0u) && ((fl & CF_HAS_DOUBLE_JUMP) == 0u) && ((fl & CF_HAS_FLIPPED) == 0u);
    bool has_jump = ((fl & CF_HAS_JUMPED) == 0u) && ((fl & CF_ON_GROUND) != 0u);

    dst[0] = rp.x * INV_P; dst[1] = rp.y * INV_P; dst[2] = rp.z * INV_P;
    dst[3] = rv.x * INV_P; dst[4] = rv.y * INV_P; dst[5] = rv.z * INV_P;
    dst[6] = cp.pos.x * INV_P; dst[7] = cp.pos.y * INV_P; dst[8] = cp.pos.z * INV_P;
    dst[9] = cp.rot.c0.x; dst[10] = cp.rot.c0.y; dst[11] = cp.rot.c0.z;
    dst[12] = cp.rot.c2.x; dst[13] = cp.rot.c2.y; dst[14] = cp.rot.c2.z;
    dst[15] = cp.vel.x * INV_P; dst[16] = cp.vel.y * INV_P; dst[17] = cp.vel.z * INV_P;
    dst[18] = cp.ang.x * INV_A; dst[19] = cp.ang.y * INV_A; dst[20] = cp.ang.z * INV_A;
    dst[21] = clampf(car_scalars[cidx * CS_STRIDE + CS_BOOST] * 0.01f, 0.0f, 1.0f);
    dst[22] = (fl & CF_ON_GROUND) ? 1.0f : 0.0f;
    dst[23] = has_flip ? 1.0f : 0.0f;
    dst[24] = (fl & CF_IS_DEMOLISHED) ? 1.0f : 0.0f;
    dst[25] = has_jump ? 1.0f : 0.0f;
    return cp;
}

__device__ void sort_other_cars_by_ball_dist(
    const float* car_pos, const unsigned int* car_flags, V3 live_bp,
    int a, int ego_slot, int ego_team,
    int* mates, int& n_mates, int* opps, int& n_opps
) {
    float md[3], od[3];
    n_mates = 0; n_opps = 0;
    for (int s = 0; s < MAX_CARS; ++s) {
        if (s == ego_slot) continue;
        int oc = a * MAX_CARS + s;
        unsigned int fl = car_flags[oc];
        if (!(fl & CF_ACTIVE)) continue;
        float dist = (fl & CF_IS_DEMOLISHED)
            ? 1e30f
            : vlen(vsub(v3(car_pos[oc*3+0], car_pos[oc*3+1], car_pos[oc*3+2]), live_bp));
        int tm = (s >= 3) ? 1 : 0;
        if (tm == ego_team) {
            if (n_mates < 3) { mates[n_mates] = oc; md[n_mates] = dist; n_mates++; }
        } else {
            if (n_opps < 3) { opps[n_opps] = oc; od[n_opps] = dist; n_opps++; }
        }
    }
    for (int i = 0; i < n_mates; ++i)
        for (int j = i + 1; j < n_mates; ++j)
            if (md[j] < md[i]) { float td = md[i]; md[i] = md[j]; md[j] = td; int ti = mates[i]; mates[i] = mates[j]; mates[j] = ti; }
    for (int i = 0; i < n_opps; ++i)
        for (int j = i + 1; j < n_opps; ++j)
            if (od[j] < od[i]) { float td = od[i]; od[i] = od[j]; od[j] = td; int ti = opps[i]; opps[i] = opps[j]; opps[j] = ti; }
}

// Update stateful Coyote/Kairo timers per car (LT_STRIDE = 24)
// lt[0]=boost_time, [1]=jump_time, [2]=flip_time, [3]=air_time, [4]=handbrake_time,
// [5]=demo_timer, [6]=is_jumping, [7]=has_jumped, [8]=has_dj, [9]=has_flipped,
// [10]=on_ground, [11]=was_demoed, [12]=flip_dir_x, [13]=flip_dir_y,
// [14..22]=prev_prev_action[8], [22]=last_time, [23]=initialized
__device__ void update_coyote_timers(
    float* lt, unsigned int fl, float respawn_at, float now,
    const float* prev_act, float dt_step, float dodge_dz
) {
    bool on_g = (fl & CF_ON_GROUND) != 0u;
    bool demo = (fl & CF_IS_DEMOLISHED) != 0u;
    if (lt[23] < 0.5f || now < lt[22]) {
        for (int k = 0; k < LT_STRIDE; ++k) lt[k] = 0.0f;
        lt[10] = on_g ? 1.0f : 0.0f;
        lt[22] = -1.0f;
        lt[23] = 1.0f;
    }
    if (fabsf(lt[22] - now) < 1e-6f) return;
    float elapsed = (lt[22] < 0.0f) ? dt_step : clampf(now - lt[22], 0.0f, 0.25f);
    lt[22] = now;

    if (demo) {
        if (lt[11] < 0.5f) {
            float dt_rem = clampf(respawn_at - now, 0.0f, 3.0f);
            lt[5] = (dt_rem <= 0.0f) ? 3.0f : dt_rem;
            lt[11] = 1.0f;
        } else {
            lt[5] = fmaxf(lt[5] - elapsed, 0.0f);
        }
    } else {
        lt[5] = 0.0f; lt[11] = 0.0f;
    }

    float tick_sc = dt_step * 120.0f;
    bool bp = prev_act[6] > 0.5f;
    bool jh = prev_act[5] > 0.5f;
    bool jpr = lt[14 + 5] <= 0.5f;
    bool hb = prev_act[7] > 0.5f;

    if (!bp && lt[0] >= 12.0f) lt[0] = 0.0f;
    else lt[0] = fminf(lt[0] + tick_sc, 12.0f);

    if (lt[10] > 0.5f && lt[6] < 0.5f) lt[7] = 0.0f;
    if (lt[6] > 0.5f) {
        lt[6] = (lt[1] < 3.0f || (jh && lt[1] < 24.0f)) ? 1.0f : 0.0f;
    } else if (jh && jpr && lt[10] > 0.5f) {
        lt[6] = 1.0f; lt[1] = 0.0f;
    }
    if (lt[6] > 0.5f) { lt[7] = 1.0f; lt[1] = fminf(lt[1] + tick_sc, 24.0f); }
    else lt[1] = 0.0f;

    if (on_g) {
        lt[8] = 0.0f; lt[9] = 0.0f; lt[3] = 0.0f; lt[2] = 0.0f;
        lt[12] = 0.0f; lt[13] = 0.0f; lt[10] = 1.0f;
    } else {
        lt[3] = (lt[7] > 0.5f && lt[6] < 0.5f) ? fminf(lt[3] + tick_sc, 150.0f) : 0.0f;
        if (lt[7] > 0.5f && jh && jpr && lt[3] < 150.0f && lt[8] < 0.5f && lt[9] < 0.5f) {
            float am = fmaxf(fabsf(prev_act[2]), fmaxf(fabsf(prev_act[3]), fabsf(prev_act[4])));
            if (am >= dodge_dz) {
                lt[2] = 0.0f; lt[9] = 1.0f;
                float fx = -prev_act[3], fy = prev_act[2];
                float n = sqrtf(fx*fx + fy*fy);
                if (n > 1e-6f) { lt[12] = fx / n; lt[13] = fy / n; }
                else { lt[12] = 0.0f; lt[13] = 0.0f; }
            } else {
                lt[8] = 1.0f;
            }
        }
        lt[10] = 0.0f;
    }
    if (lt[9] > 0.5f) lt[2] = fminf(lt[2] + tick_sc, 78.0f);
    if (hb) lt[4] = fminf(lt[4] + 5.0f * dt_step, 1.0f);
    else lt[4] = fmaxf(lt[4] - 2.0f * dt_step, 0.0f);

    for (int k = 0; k < 8; ++k) lt[14 + k] = prev_act[k];
}

// =========================================================================
// Kernel 1: Build Legacy Observations (109, 167, 225, 237, 399, 483) -> BF16
// kind_id: 0=109, 1=167, 2=225, 3=237, 5=399, 7=483
// =========================================================================
extern "C" __global__ void boss_build_legacy_obs(
    int n_agents,
    const int* __restrict__ agent_car_indices,
    int kind_id,
    int obs_dim,
    const float* __restrict__ arena_time,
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
    const float* __restrict__ car_scalars,
    const unsigned int* __restrict__ car_flags,
    const float* __restrict__ prev_actions,    // [n_cars * 8]
    float* __restrict__ legacy_timers,         // [n_cars * LT_STRIDE]
    float* __restrict__ out_obs_f32,           // [n_agents * obs_dim]
    unsigned short* __restrict__ out_obs_bf16  // [n_agents * obs_dim]
) {
    int bi = blockIdx.x * blockDim.x + threadIdx.x;
    if (bi >= n_agents) return;

    int cidx = agent_car_indices[bi];
    int a = cidx / MAX_CARS;
    int ego_slot = cidx % MAX_CARS;
    int ego_team = (ego_slot >= 3) ? 1 : 0;
    bool inv = (ego_team == 1);
    float now = arena_time[a];

    float* out = out_obs_f32 + (size_t)bi * obs_dim;
    for (int i = 0; i < obs_dim; ++i) out[i] = 0.0f;

    V3 live_bp = v3(ball_pos[a*3+0], ball_pos[a*3+1], ball_pos[a*3+2]);
    RlPhys ball = canonical_ball_rl(ball_pos, ball_vel, ball_ang, a, inv);
    const float* pact = prev_actions + cidx * 8;

    int mates[3], opps[3], n_mates = 0, n_opps = 0;
    sort_other_cars_by_ball_dist(car_pos, car_flags, live_bp, a, ego_slot, ego_team, mates, n_mates, opps, n_opps);

    if (kind_id == 0 || kind_id == 1 || kind_id == 2) {
        // AdvancedObs common: 109 (0,1), 167 (1,2), 225 (2,3)
        int tm_slots = (kind_id == 0) ? 0 : ((kind_id == 1) ? 1 : 2);
        int opp_slots = (kind_id == 0) ? 1 : ((kind_id == 1) ? 2 : 3);
        const float POS_C = 1.0f / 5000.0f, VEL_C = 1.0f / 2300.0f, ANG_C = 1.0f / 3.0f;
        int off = 0;
        out[off++]=ball.pos.x*POS_C; out[off++]=ball.pos.y*POS_C; out[off++]=ball.pos.z*POS_C;
        out[off++]=ball.vel.x*VEL_C; out[off++]=ball.vel.y*VEL_C; out[off++]=ball.vel.z*VEL_C;
        out[off++]=ball.ang.x*ANG_C; out[off++]=ball.ang.y*ANG_C; out[off++]=ball.ang.z*ANG_C;
        for (int k = 0; k < 8; ++k) out[off++] = pact[k];
        for (int i = 0; i < 34; ++i) {
            int rl_idx = inv ? (33 - i) : i;
            int pad_idx = RL_TO_THRIVE_PAD[rl_idx];
            float resp = pad_respawn_at[a * NUM_PADS + pad_idx];
            float cd = fmaxf(resp - now, 0.0f);
            out[off++] = (cd <= 0.0f) ? 1.0f : (1.0f / (1.0f + cd));
        }
        write_adv_player_29(out + off, car_pos, car_vel, car_rot, car_ang, car_scalars, car_flags, cidx, inv, ball);
        off += 29;
        for (int i = 0; i < tm_slots; ++i) {
            if (i < n_mates) write_adv_player_29(out + off, car_pos, car_vel, car_rot, car_ang, car_scalars, car_flags, mates[i], inv, ball);
            off += 29;
        }
        for (int i = 0; i < opp_slots; ++i) {
            if (i < n_opps) write_adv_player_29(out + off, car_pos, car_vel, car_rot, car_ang, car_scalars, car_flags, opps[i], inv, ball);
            off += 29;
        }
    } else if (kind_id == 3) {
        // AdvancedPadderGgl237 (glaze-2s-147b, pluto-v1-1s)
        const float INV_P = 1.0f / 2300.0f, INV_A = 1.0f / PI_F;
        int off = 0;
        out[off++]=ball.pos.x*INV_P; out[off++]=ball.pos.y*INV_P; out[off++]=ball.pos.z*INV_P;
        out[off++]=ball.vel.x*INV_P; out[off++]=ball.vel.y*INV_P; out[off++]=ball.vel.z*INV_P;
        out[off++]=ball.ang.x*INV_A; out[off++]=ball.ang.y*INV_A; out[off++]=ball.ang.z*INV_A;
        for (int k = 0; k < 8; ++k) out[off++] = pact[k];
        for (int i = 0; i < 34; ++i) {
            int rl_idx = inv ? (33 - i) : i;
            int pad_idx = RL_TO_THRIVE_PAD[rl_idx];
            float resp = pad_respawn_at[a * NUM_PADS + pad_idx];
            out[off++] = (resp <= now) ? 1.0f : 0.0f;
        }
        RlPhys sp = write_ggl_player_26(out + off, car_pos, car_vel, car_rot, car_ang, car_scalars, car_flags, cidx, inv, ball);
        off += 26;
        for (int i = 0; i < 2; ++i) {
            if (i < n_mates) {
                RlPhys op = write_ggl_player_26(out + off, car_pos, car_vel, car_rot, car_ang, car_scalars, car_flags, mates[i], inv, ball);
                V3 dp = vsub(op.pos, sp.pos); V3 dv = vsub(op.vel, sp.vel);
                out[off+26]=dp.x*INV_P; out[off+27]=dp.y*INV_P; out[off+28]=dp.z*INV_P;
                out[off+29]=dv.x*INV_P; out[off+30]=dv.y*INV_P; out[off+31]=dv.z*INV_P;
            }
            off += 32;
        }
        for (int i = 0; i < 3; ++i) {
            if (i < n_opps) {
                RlPhys op = write_ggl_player_26(out + off, car_pos, car_vel, car_rot, car_ang, car_scalars, car_flags, opps[i], inv, ball);
                V3 dp = vsub(op.pos, sp.pos); V3 dv = vsub(op.vel, sp.vel);
                out[off+26]=dp.x*INV_P; out[off+27]=dp.y*INV_P; out[off+28]=dp.z*INV_P;
                out[off+29]=dv.x*INV_P; out[off+30]=dv.y*INV_P; out[off+31]=dv.z*INV_P;
            }
            off += 32;
        }
    } else if (kind_id == 5) {
        // Coyote399 (nyx-399)
        const float PV_C = 1.0f / 2300.0f, ANG_C = 1.0f / 5.5f, DEMO_C = 1.0f / 3.0f;
        float* lt = legacy_timers + cidx * LT_STRIDE;
        unsigned int fl = car_flags[cidx];
        update_coyote_timers(lt, fl, car_scalars[cidx*CS_STRIDE + CS_RESPAWN_AT], now, pact, 8.0f/120.0f, 0.5f);
        RlPhys sp = canonical_car_rl(car_pos, car_vel, car_rot, car_ang, cidx, inv);
        int off = 0;
        // Self (43)
        out[off++]=sp.pos.x*PV_C; out[off++]=sp.pos.y*PV_C; out[off++]=sp.pos.z*PV_C;
        out[off++]=sp.vel.x*PV_C; out[off++]=sp.vel.y*PV_C; out[off++]=sp.vel.z*PV_C;
        out[off++]=sp.ang.x*ANG_C; out[off++]=sp.ang.y*ANG_C; out[off++]=sp.ang.z*ANG_C;
        out[off++]=(ball.pos.x-sp.pos.x)*PV_C; out[off++]=(ball.pos.y-sp.pos.y)*PV_C; out[off++]=(ball.pos.z-sp.pos.z)*PV_C;
        out[off++]=(ball.vel.x-sp.vel.x)*PV_C; out[off++]=(ball.vel.y-sp.vel.y)*PV_C; out[off++]=(ball.vel.z-sp.vel.z)*PV_C;
        out[off++]=sp.rot.c0.x; out[off++]=sp.rot.c0.y; out[off++]=sp.rot.c0.z;
        out[off++]=sp.rot.c2.x; out[off++]=sp.rot.c2.y; out[off++]=sp.rot.c2.z;
        out[off++]=vlen(sp.vel)*PV_C;
        out[off++]=clampf(car_scalars[cidx*CS_STRIDE + CS_BOOST]*0.01f, 0.0f, 1.0f);
        out[off++]=(fl & CF_ON_GROUND) ? 1.0f : 0.0f;
        out[off++]=car_has_flip_or_jump(fl) ? 1.0f : 0.0f;
        out[off++]=(fl & CF_IS_DEMOLISHED) ? 1.0f : 0.0f;
        out[off++]=(fl & CF_HAS_JUMPED) ? 1.0f : 0.0f;
        out[off++]=lt[5] * DEMO_C;
        for (int k = 0; k < 8; ++k) out[off++] = pact[k];
        out[off++]=lt[0]/12.0f; out[off++]=lt[1]/24.0f; out[off++]=lt[3]/150.0f; out[off++]=lt[2]/78.0f;
        out[off++]=lt[4]; out[off++]=lt[12]; out[off++]=lt[13];
        // Ball (11)
        out[off++]=ball.pos.x*PV_C; out[off++]=ball.pos.y*PV_C; out[off++]=ball.pos.z*PV_C;
        out[off++]=ball.vel.x*PV_C; out[off++]=ball.vel.y*PV_C; out[off++]=ball.vel.z*PV_C;
        out[off++]=ball.ang.x*ANG_C; out[off++]=ball.ang.y*ANG_C; out[off++]=ball.ang.z*ANG_C;
        out[off++]=vlen(ball.vel)*PV_C;
        out[off++]=(ball.pos.z <= 100.0f) ? 1.0f : 0.0f;
        // 2 TM + 3 OPP (35 each)
        for (int g = 0; g < 2; ++g) {
            int max_n = (g == 0) ? 2 : 3;
            int cnt = (g == 0) ? n_mates : n_opps;
            const int* arr = (g == 0) ? mates : opps;
            for (int i = 0; i < max_n; ++i) {
                if (i < cnt) {
                    int oc = arr[i];
                    RlPhys op = canonical_car_rl(car_pos, car_vel, car_rot, car_ang, oc, inv);
                    unsigned int ofl = car_flags[oc];
                    V3 diff = vsub(op.pos, sp.pos);
                    float drem = (ofl & CF_IS_DEMOLISHED) ? clampf(car_scalars[oc*CS_STRIDE + CS_RESPAWN_AT] - now, 0.0f, 3.0f) : 0.0f;
                    int o = off;
                    out[o++]=op.pos.x*PV_C; out[o++]=op.pos.y*PV_C; out[o++]=op.pos.z*PV_C;
                    out[o++]=op.vel.x*PV_C; out[o++]=op.vel.y*PV_C; out[o++]=op.vel.z*PV_C;
                    out[o++]=op.ang.x*ANG_C; out[o++]=op.ang.y*ANG_C; out[o++]=op.ang.z*ANG_C;
                    out[o++]=diff.x*PV_C; out[o++]=diff.y*PV_C; out[o++]=diff.z*PV_C;
                    out[o++]=(op.vel.x-sp.vel.x)*PV_C; out[o++]=(op.vel.y-sp.vel.y)*PV_C; out[o++]=(op.vel.z-sp.vel.z)*PV_C;
                    out[o++]=(ball.pos.x-op.pos.x)*PV_C; out[o++]=(ball.pos.y-op.pos.y)*PV_C; out[o++]=(ball.pos.z-op.pos.z)*PV_C;
                    out[o++]=(ball.vel.x-op.vel.x)*PV_C; out[o++]=(ball.vel.y-op.vel.y)*PV_C; out[o++]=(ball.vel.z-op.vel.z)*PV_C;
                    out[o++]=op.rot.c0.x; out[o++]=op.rot.c0.y; out[o++]=op.rot.c0.z;
                    out[o++]=op.rot.c2.x; out[o++]=op.rot.c2.y; out[o++]=op.rot.c2.z;
                    out[o++]=clampf(car_scalars[oc*CS_STRIDE + CS_BOOST]*0.01f, 0.0f, 1.0f);
                    out[o++]=(ofl & CF_ON_GROUND) ? 1.0f : 0.0f;
                    out[o++]=car_has_flip_or_jump(ofl) ? 1.0f : 0.0f;
                    out[o++]=(ofl & CF_IS_DEMOLISHED) ? 1.0f : 0.0f;
                    out[o++]=(ofl & CF_HAS_JUMPED) ? 1.0f : 0.0f;
                    out[o++]=vlen(diff)*PV_C;
                    out[o++]=(g == 0) ? 1.0f : 0.0f;
                    out[o++]=drem * DEMO_C;
                } else if (g == 0) {
                    out[off + 33] = 1.0f;
                }
                off += 35;
            }
        }
        // Boost pads (34 * 5 = 170)
        for (int i = 0; i < 34; ++i) {
            int pad_idx = inv ? (33 - i) : i;
            float lx = RL_PAD_X[pad_idx], ly = RL_PAD_Y[pad_idx], lz = RL_PAD_Z[pad_idx];
            if (inv) { lx = -lx; ly = -ly; }
            V3 d = vsub(v3(lx, ly, lz), sp.pos);
            float resp = pad_respawn_at[a * NUM_PADS + RL_TO_THRIVE_PAD[pad_idx]];
            float val = (resp <= now) ? (RL_PAD_BIG[pad_idx] ? 1.0f : 0.12f) : 0.0f;
            out[off++]=d.x*PV_C; out[off++]=d.y*PV_C; out[off++]=d.z*PV_C;
            out[off++]=val; out[off++]=vlen(d)*PV_C;
        }
    } else if (kind_id == 7) {
        // KairoV3_483 (kairo-pp)
        const float PV_C = 1.0f / 2300.0f, ANG_C = 1.0f / 5.5f, DEMO_C = 1.0f / 3.0f;
        float* lt = legacy_timers + cidx * LT_STRIDE;
        unsigned int fl = car_flags[cidx];
        update_coyote_timers(lt, fl, car_scalars[cidx*CS_STRIDE + CS_RESPAWN_AT], now, pact, 6.0f/120.0f, 0.8f);
        RlPhys sp = canonical_car_rl(car_pos, car_vel, car_rot, car_ang, cidx, inv);
        V3 pdiff = vsub(ball.pos, sp.pos);
        V3 vdiff = vsub(ball.vel, sp.vel);
        V3 brp = m3_tmul_v(sp.rot, pdiff);
        V3 brv = m3_tmul_v(sp.rot, vdiff);
        V3 angb = m3_tmul_v(sp.rot, sp.ang);
        bool on_g = (fl & CF_ON_GROUND) != 0u;
        float wavg = car_scalars[cidx*CS_STRIDE + CS_WHEELS_AVG];
        bool has_c = on_g || (wavg > 0.0f);
        V3 cn = v3(0,0,0);
        if (has_c) {
            cn = to_rl_vec(v3(car_surf_n[cidx*3+0], car_surf_n[cidx*3+1], car_surf_n[cidx*3+2]));
            if (inv) cn = inv_v(cn);
        }
        bool is_wall = has_c && (cn.z < 0.7f);
        float rrem = (fl & CF_IS_DEMOLISHED) ? fmaxf(car_scalars[cidx*CS_STRIDE + CS_RESPAWN_AT] - now, 0.0f) * DEMO_C : 0.0f;
        int off = 0;
        // Player packet (68)
        out[off++]=sp.pos.x*PV_C; out[off++]=sp.pos.y*PV_C; out[off++]=sp.pos.z*PV_C;
        out[off++]=sp.vel.x*PV_C; out[off++]=sp.vel.y*PV_C; out[off++]=sp.vel.z*PV_C;
        out[off++]=sp.ang.x*ANG_C; out[off++]=sp.ang.y*ANG_C; out[off++]=sp.ang.z*ANG_C;
        out[off++]=pdiff.x*PV_C; out[off++]=pdiff.y*PV_C; out[off++]=pdiff.z*PV_C;
        out[off++]=vdiff.x*PV_C; out[off++]=vdiff.y*PV_C; out[off++]=vdiff.z*PV_C;
        out[off++]=sp.rot.c0.x; out[off++]=sp.rot.c0.y; out[off++]=sp.rot.c0.z;
        out[off++]=sp.rot.c2.x; out[off++]=sp.rot.c2.y; out[off++]=sp.rot.c2.z;
        out[off++]=brp.x*PV_C; out[off++]=brp.y*PV_C; out[off++]=brp.z*PV_C;
        out[off++]=brv.x*PV_C; out[off++]=brv.y*PV_C; out[off++]=brv.z*PV_C;
        out[off++]=angb.x*ANG_C; out[off++]=angb.y*ANG_C; out[off++]=angb.z*ANG_C;
        out[off++]=vlen(sp.vel)*PV_C;
        out[off++]=clampf(car_scalars[cidx*CS_STRIDE + CS_BOOST]*0.01f, 0.0f, 1.0f);
        out[off++]=on_g ? 1.0f : 0.0f;
        out[off++]=car_has_flip_or_jump(fl) ? 1.0f : 0.0f;
        out[off++]=(fl & CF_IS_DEMOLISHED) ? 1.0f : 0.0f;
        out[off++]=(fl & CF_HAS_JUMPED) ? 1.0f : 0.0f;
        out[off++]=(fl & CF_IS_SUPERSONIC) ? 1.0f : 0.0f;
        out[off++]=clampf(wavg, 0.0f, 1.0f);
        out[off++]=(fl & CF_HAS_DOUBLE_JUMP) ? 1.0f : 0.0f;
        out[off++]=(fl & CF_HAS_FLIPPED) ? 1.0f : 0.0f;
        out[off++]=car_has_flip_reset_fn(fl, car_scalars[cidx*CS_STRIDE + CS_FLIP_TIMER]) ? 1.0f : 0.0f;
        out[off++]=(fl & CF_GOT_FLIP_RESET) ? 1.0f : 0.0f;
        out[off++]=(fl & CF_IS_HOLDING_JUMP) ? 1.0f : 0.0f;
        out[off++]=(fl & CF_IS_FLIPPING) ? 1.0f : 0.0f;
        out[off++]=car_scalars[cidx*CS_STRIDE + CS_HB_BLEND];
        out[off++]=(fl & CF_IS_BOOSTING) ? 1.0f : 0.0f;
        out[off++]=lt[5] * DEMO_C;
        out[off++]=has_c ? 1.0f : 0.0f;
        out[off++]=cn.x; out[off++]=cn.y; out[off++]=cn.z;
        out[off++]=is_wall ? 1.0f : 0.0f;
        out[off++]=rrem;
        for (int k = 0; k < 8; ++k) out[off++] = pact[k];
        out[off++]=lt[0]/12.0f; out[off++]=lt[1]/24.0f; out[off++]=lt[3]/150.0f; out[off++]=lt[2]/78.0f;
        out[off++]=lt[4]; out[off++]=lt[12]; out[off++]=lt[13];
        // Ball (11)
        out[off++]=ball.pos.x*PV_C; out[off++]=ball.pos.y*PV_C; out[off++]=ball.pos.z*PV_C;
        out[off++]=ball.vel.x*PV_C; out[off++]=ball.vel.y*PV_C; out[off++]=ball.vel.z*PV_C;
        out[off++]=ball.ang.x*ANG_C; out[off++]=ball.ang.y*ANG_C; out[off++]=ball.ang.z*ANG_C;
        out[off++]=vlen(ball.vel)*PV_C;
        out[off++]=(ball.pos.z <= 100.0f) ? 1.0f : 0.0f;
        // Cars (2 TM + 3 OPP x 39)
        for (int g = 0; g < 2; ++g) {
            int max_n = (g == 0) ? 2 : 3;
            int cnt = (g == 0) ? n_mates : n_opps;
            const int* arr = (g == 0) ? mates : opps;
            for (int i = 0; i < max_n; ++i) {
                if (i < cnt) {
                    int oc = arr[i];
                    RlPhys op = canonical_car_rl(car_pos, car_vel, car_rot, car_ang, oc, inv);
                    unsigned int ofl = car_flags[oc];
                    V3 diff = vsub(op.pos, sp.pos);
                    float drem = (ofl & CF_IS_DEMOLISHED) ? clampf(car_scalars[oc*CS_STRIDE + CS_RESPAWN_AT] - now, 0.0f, 3.0f) : 0.0f;
                    int o = off;
                    out[o++]=op.pos.x*PV_C; out[o++]=op.pos.y*PV_C; out[o++]=op.pos.z*PV_C;
                    out[o++]=op.vel.x*PV_C; out[o++]=op.vel.y*PV_C; out[o++]=op.vel.z*PV_C;
                    out[o++]=op.ang.x*ANG_C; out[o++]=op.ang.y*ANG_C; out[o++]=op.ang.z*ANG_C;
                    out[o++]=diff.x*PV_C; out[o++]=diff.y*PV_C; out[o++]=diff.z*PV_C;
                    out[o++]=(op.vel.x-sp.vel.x)*PV_C; out[o++]=(op.vel.y-sp.vel.y)*PV_C; out[o++]=(op.vel.z-sp.vel.z)*PV_C;
                    out[o++]=(ball.pos.x-op.pos.x)*PV_C; out[o++]=(ball.pos.y-op.pos.y)*PV_C; out[o++]=(ball.pos.z-op.pos.z)*PV_C;
                    out[o++]=(ball.vel.x-op.vel.x)*PV_C; out[o++]=(ball.vel.y-op.vel.y)*PV_C; out[o++]=(ball.vel.z-op.vel.z)*PV_C;
                    out[o++]=op.rot.c0.x; out[o++]=op.rot.c0.y; out[o++]=op.rot.c0.z;
                    out[o++]=op.rot.c2.x; out[o++]=op.rot.c2.y; out[o++]=op.rot.c2.z;
                    out[o++]=clampf(car_scalars[oc*CS_STRIDE + CS_BOOST]*0.01f, 0.0f, 1.0f);
                    out[o++]=(ofl & CF_ON_GROUND) ? 1.0f : 0.0f;
                    out[o++]=car_has_flip_or_jump(ofl) ? 1.0f : 0.0f;
                    out[o++]=(ofl & CF_IS_DEMOLISHED) ? 1.0f : 0.0f;
                    out[o++]=(ofl & CF_HAS_JUMPED) ? 1.0f : 0.0f;
                    out[o++]=vlen(diff)*PV_C;
                    out[o++]=(g == 0) ? 1.0f : 0.0f;
                    out[o++]=drem * DEMO_C;
                    out[o++]=(ofl & CF_IS_SUPERSONIC) ? 1.0f : 0.0f;
                    out[o++]=car_has_flip_reset_fn(ofl, car_scalars[oc*CS_STRIDE + CS_FLIP_TIMER]) ? 1.0f : 0.0f;
                    out[o++]=(ofl & CF_IS_FLIPPING) ? 1.0f : 0.0f;
                    out[o++]=car_scalars[oc*CS_STRIDE + CS_HB_BLEND];
                } else if (g == 0) {
                    out[off + 33] = 1.0f;
                }
                off += 39;
            }
        }
        // Boost pads (34 * 6 = 204)
        for (int i = 0; i < 34; ++i) {
            int pad_idx = inv ? (33 - i) : i;
            float lx = RL_PAD_X[pad_idx], ly = RL_PAD_Y[pad_idx], lz = RL_PAD_Z[pad_idx];
            if (inv) { lx = -lx; ly = -ly; }
            V3 rel = vsub(v3(lx, ly, lz), sp.pos);
            float resp = pad_respawn_at[a * NUM_PADS + RL_TO_THRIVE_PAD[pad_idx]];
            bool avail = (resp <= now);
            bool big = (RL_PAD_BIG[pad_idx] != 0);
            float val = avail ? (big ? 1.0f : 0.12f) : 0.0f;
            float tmax = big ? 10.0f : 4.0f;
            float cd = fmaxf(resp - now, 0.0f);
            float dec = avail ? 0.0f : (1.0f / (1.0f + cd / tmax));
            out[off++]=rel.x*PV_C; out[off++]=rel.y*PV_C; out[off++]=rel.z*PV_C;
            out[off++]=val; out[off++]=vlen(rel)*PV_C; out[off++]=dec;
        }
        // Global tail (5)
        int ltc = ball_last_touch_car[a];
        int ltt = ball_last_touch_team[a];
        int cls = -1;
        if (ltc == ego_slot && ltc >= 0) cls = 0;
        else if (ltc >= 0 && ltt == ego_team) cls = 1;
        else if (ltc >= 0) cls = 2;
        int bc = 0, oc_n = 0;
        for (int s = 0; s < 3; ++s) if (car_flags[a*MAX_CARS + s] & CF_ACTIVE) bc++;
        for (int s = 3; s < 6; ++s) if (car_flags[a*MAX_CARS + s] & CF_ACTIVE) oc_n++;
        out[off++] = (cls == 0) ? 1.0f : 0.0f;
        out[off++] = (cls == 1) ? 1.0f : 0.0f;
        out[off++] = (cls == 2) ? 1.0f : 0.0f;
        out[off++] = (float)bc / 3.0f;
        out[off++] = (float)oc_n / 3.0f;
    }

    // Write BF16 copy for immediate Tensor-Core GEMM
    unsigned short* ob = out_obs_bf16 + (size_t)bi * obs_dim;
    for (int i = 0; i < obs_dim; ++i) {
        ob[i] = f32_to_bf16_rn(out[i]);
    }
}

// =========================================================================
// Kernel 2: Fused Bias + LayerNorm(eps=1e-5) + (Leaky)ReLU -> BF16 (and optional F32)
// gridDim.x = batch, blockDim.x = 256
// =========================================================================
__device__ __forceinline__ float block_reduce_sum_256(float val) {
    __shared__ float ws[8];
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    val += __shfl_xor_sync(0xffffffffu, val, 16);
    val += __shfl_xor_sync(0xffffffffu, val, 8);
    val += __shfl_xor_sync(0xffffffffu, val, 4);
    val += __shfl_xor_sync(0xffffffffu, val, 2);
    val += __shfl_xor_sync(0xffffffffu, val, 1);
    if (lane == 0) ws[warp] = val;
    __syncthreads();
    float tot = (threadIdx.x < 8) ? ws[threadIdx.x] : 0.0f;
    if (warp == 0) {
        tot += __shfl_xor_sync(0xffffffffu, tot, 4);
        tot += __shfl_xor_sync(0xffffffffu, tot, 2);
        tot += __shfl_xor_sync(0xffffffffu, tot, 1);
        if (lane == 0) ws[0] = tot;
    }
    __syncthreads();
    return ws[0];
}

extern "C" __global__ void boss_bias_ln_act_to_bf16(
    float* __restrict__ y_f32,          // [B, D] in-place GEMM output
    const float* __restrict__ bias,     // [D]
    const float* __restrict__ ln_w,     // [D]
    const float* __restrict__ ln_b,     // [D]
    unsigned short* __restrict__ y_bf16,// [B, D] output BF16
    int B,
    int D,
    float leaky_slope
) {
    int b = blockIdx.x;
    if (b >= B) return;
    float* row = y_f32 + (size_t)b * D;
    unsigned short* brow = y_bf16 + (size_t)b * D;

    float sum = 0.0f;
    for (int d = threadIdx.x; d < D; d += 256) {
        float v = row[d] + bias[d];
        row[d] = v;
        sum += v;
    }
    float mean = block_reduce_sum_256(sum) / (float)D;

    float var = 0.0f;
    for (int d = threadIdx.x; d < D; d += 256) {
        float diff = row[d] - mean;
        var += diff * diff;
    }
    float inv_std = rsqrtf(block_reduce_sum_256(var) / (float)D + 1e-5f);

    for (int d = threadIdx.x; d < D; d += 256) {
        float n = (row[d] - mean) * inv_std * ln_w[d] + ln_b[d];
        float act = (n >= 0.0f) ? n : (n * leaky_slope);
        row[d] = act;
        brow[d] = f32_to_bf16_rn(act);
    }
}

// Pre-LN -> BF16 (for AttentionSharedHead)
extern "C" __global__ void boss_pre_ln_to_bf16(
    const float* __restrict__ x_f32,
    const float* __restrict__ ln_w,
    const float* __restrict__ ln_b,
    unsigned short* __restrict__ y_bf16,
    int B,
    int D
) {
    int b = blockIdx.x;
    if (b >= B) return;
    const float* row = x_f32 + (size_t)b * D;
    unsigned short* brow = y_bf16 + (size_t)b * D;
    float sum = 0.0f;
    for (int d = threadIdx.x; d < D; d += 256) sum += row[d];
    float mean = block_reduce_sum_256(sum) / (float)D;
    float var = 0.0f;
    for (int d = threadIdx.x; d < D; d += 256) { float diff = row[d] - mean; var += diff * diff; }
    float inv_std = rsqrtf(block_reduce_sum_256(var) / (float)D + 1e-5f);
    for (int d = threadIdx.x; d < D; d += 256) {
        float n = (row[d] - mean) * inv_std * ln_w[d] + ln_b[d];
        brow[d] = f32_to_bf16_rn(n);
    }
}

extern "C" __global__ void boss_add_bias_relu_to_bf16(
    const float* __restrict__ x_f32,
    const float* __restrict__ bias,
    unsigned short* __restrict__ y_bf16,
    int B,
    int D,
    int apply_relu
) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)B * D;
    if (idx >= total) return;
    float v = x_f32[idx] + bias[idx % D];
    if (apply_relu != 0 && v < 0.0f) v = 0.0f;
    y_bf16[idx] = f32_to_bf16_rn(v);
}

extern "C" __global__ void boss_add_bias_resid_f32(
    const float* __restrict__ x_f32,
    const float* __restrict__ bias,
    float* __restrict__ resid_f32,
    int B,
    int D
) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)B * D;
    if (idx >= total) return;
    resid_f32[idx] += x_f32[idx] + bias[idx % D];
}

extern "C" __global__ void boss_add_bias_inplace_f32(
    float* __restrict__ y_f32,
    const float* __restrict__ bias,
    int B,
    int D
) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)B * D;
    if (idx >= total) return;
    y_f32[idx] += bias[idx % D];
}

// =========================================================================
// Kernel 3: Decode 90-Action Logits OR 13-d NativeContinuous -> car_controls
// =========================================================================
extern "C" __global__ void boss_decode_to_controls(
    int n_agents,
    const int* __restrict__ agent_car_indices,
    const float* __restrict__ raw_out,        // [n_agents * out_dim]
    int out_dim,
    int is_continuous,
    int continuous_equalized,                 // 1 = Boltzmann smooth continuous (for S0 harvest)
    const float* __restrict__ lookup_90,      // [90 * 8]
    float* __restrict__ prev_actions,         // [n_cars * 8] updated with RL row
    float* __restrict__ car_controls,         // [n_cars * 8] written in thrive sign convention
    float* __restrict__ out_thrive_actions    // nullable [n_agents * 8] for S0 harvest
) {
    int bi = blockIdx.x * blockDim.x + threadIdx.x;
    if (bi >= n_agents) return;
    int cidx = agent_car_indices[bi];
    const float* logits = raw_out + (size_t)bi * out_dim;

    float rl_disc[8] = {0,0,0,0,0,0,0,0};
    float rl_chosen[8] = {0,0,0,0,0,0,0,0};

    if (is_continuous == 0) {
        // 90-action LookupAction
        int best = 0;
        float max_l = -1e30f;
        for (int a = 0; a < 90; ++a) {
            float l = logits[a];
            if (isfinite(l) && l > max_l) { max_l = l; best = a; }
        }
        for (int k = 0; k < 8; ++k) {
            rl_disc[k] = lookup_90[best * 8 + k];
            rl_chosen[k] = rl_disc[k];
        }
        if (continuous_equalized != 0 && max_l > -1e29f) {
            float inv_t = 1.0f / 0.85f;
            float w[90];
            float z = 0.0f;
            for (int a = 0; a < 90; ++a) {
                float l = logits[a];
                float wa = isfinite(l) ? expf((l - max_l) * inv_t) : 0.0f;
                w[a] = wa; z += wa;
            }
            float inv_z = 1.0f / fmaxf(z, 1e-6f);
            float thr = w[best] * inv_z * 0.08f;
            bool b_air = (best >= 24);
            bool b_j = rl_disc[5] > 0.5f, b_b = rl_disc[6] > 0.5f, b_h = rl_disc[7] > 0.5f;
            float msum = 0.0f;
            float ax[5] = {0,0,0,0,0};
            for (int j = 0; j < 90; ++j) {
                float p = w[j] * inv_z;
                if (p < thr) continue;
                bool air = (j >= 24);
                const float* row = lookup_90 + j * 8;
                if (air != b_air || (row[5]>0.5f)!=b_j || (row[6]>0.5f)!=b_b || (row[7]>0.5f)!=b_h) continue;
                msum += p;
                for (int d = 0; d < 5; ++d) ax[d] += p * row[d];
            }
            if (msum > 1e-6f) {
                float im = 1.0f / msum;
                for (int d = 0; d < 5; ++d) rl_chosen[d] = clampf(ax[d] * im, -1.0f, 1.0f);
            }
            if (!b_air && b_b && rl_disc[0] > 0.5f) rl_chosen[0] = fmaxf(rl_chosen[0], 0.85f);
            if (b_j) {
                float bmag = sqrtf(rl_disc[2]*rl_disc[2] + rl_disc[3]*rl_disc[3] + rl_disc[4]*rl_disc[4]);
                if (bmag > 0.5f) {
                    float mag = sqrtf(rl_chosen[2]*rl_chosen[2] + rl_chosen[3]*rl_chosen[3] + rl_chosen[4]*rl_chosen[4]);
                    if (mag < 0.78f) {
                        if (mag > 0.12f) {
                            float sc = 0.78f / mag;
                            rl_chosen[2] = clampf(rl_chosen[2]*sc, -1.0f, 1.0f);
                            rl_chosen[3] = clampf(rl_chosen[3]*sc, -1.0f, 1.0f);
                            rl_chosen[4] = clampf(rl_chosen[4]*sc, -1.0f, 1.0f);
                        } else {
                            rl_chosen[2] = rl_disc[2]; rl_chosen[3] = rl_disc[3]; rl_chosen[4] = rl_disc[4];
                        }
                    }
                }
            }
        }
    } else {
        // GGL-ContinuousV2 (13-output NyxContinuos/test or 16/8-output)
        for (int i = 0; i < 5 && i < out_dim; ++i) {
            float m = isfinite(logits[i]) ? clampf(logits[i], -4.0f, 4.0f) : 0.0f;
            rl_chosen[i] = tanhf(m);
            rl_disc[i] = rl_chosen[i];
        }
        int bin_off = (out_dim == 13) ? 10 : 5;
        for (int i = 0; i < 3 && (bin_off + i) < out_dim; ++i) {
            float l = isfinite(logits[bin_off + i]) ? logits[bin_off + i] : 0.0f;
            rl_chosen[5 + i] = (l > 0.0f) ? 1.0f : 0.0f;
            rl_disc[5 + i] = rl_chosen[5 + i];
        }
    }

    // Store RL prev_action (matches CorpusModel::act)
    float* pa = prev_actions + cidx * 8;
    for (int k = 0; k < 8; ++k) pa[k] = rl_disc[k];

    // Write thrive-sim CarControls (exact pitch negation: pitch_thrive = -pitch_rl!)
    float th_ctrl[8];
    th_ctrl[0] = clampf(rl_chosen[0], -1.0f, 1.0f);
    th_ctrl[1] = clampf(rl_chosen[1], -1.0f, 1.0f);
    th_ctrl[2] = clampf(-rl_chosen[2], -1.0f, 1.0f);
    th_ctrl[3] = clampf(rl_chosen[3], -1.0f, 1.0f);
    th_ctrl[4] = clampf(rl_chosen[4], -1.0f, 1.0f);
    th_ctrl[5] = (rl_chosen[5] > 0.5f) ? 1.0f : 0.0f;
    th_ctrl[6] = (rl_chosen[6] > 0.5f) ? 1.0f : 0.0f;
    th_ctrl[7] = (rl_chosen[7] > 0.5f) ? 1.0f : 0.0f;

    if (car_controls != nullptr) {
        float* ctrl = car_controls + cidx * 8;
        for (int k = 0; k < 8; ++k) ctrl[k] = th_ctrl[k];
    }

    if (out_thrive_actions != nullptr) {
        float* oa = out_thrive_actions + (size_t)bi * 8;
        for (int k = 0; k < 8; ++k) oa[k] = th_ctrl[k];
    }
}

// =========================================================================
// Kernel 4: Reset prev_actions & legacy_timers on Arena Kickoff/Reset
// =========================================================================
extern "C" __global__ void boss_handle_kickoff_resets(
    int n_arenas,
    const unsigned int* __restrict__ kickoff_idx,
    unsigned int* __restrict__ last_kickoff_seen,
    float* __restrict__ prev_actions,
    float* __restrict__ legacy_timers
) {
    int a = blockIdx.x * blockDim.x + threadIdx.x;
    if (a >= n_arenas) return;
    unsigned int kidx = kickoff_idx[a];
    if (kidx == last_kickoff_seen[a]) return;
    last_kickoff_seen[a] = kidx;
    for (int s = 0; s < MAX_CARS; ++s) {
        int cidx = a * MAX_CARS + s;
        for (int k = 0; k < 8; ++k) prev_actions[cidx * 8 + k] = 0.0f;
        for (int k = 0; k < LT_STRIDE; ++k) legacy_timers[cidx * LT_STRIDE + k] = 0.0f;
    }
}

// =========================================================================
// Kernel 5: GPU SupersonicTacticalBot (1:1 port of thrive-corpus/src/tactical.rs)
// =========================================================================
extern "C" __global__ void boss_tactical_to_controls(
    int n_agents,
    const int* __restrict__ agent_car_indices,
    float skill,
    const float* __restrict__ arena_time,
    const float* __restrict__ ball_pos,
    const float* __restrict__ ball_vel,
    const float* __restrict__ pad_respawn_at,
    const float* __restrict__ car_pos,
    const float* __restrict__ car_vel,
    const float* __restrict__ car_rot,
    const float* __restrict__ car_scalars,
    const unsigned int* __restrict__ car_flags,
    float* __restrict__ car_controls
) {
    int bi = blockIdx.x * blockDim.x + threadIdx.x;
    if (bi >= n_agents) return;
    int cidx = agent_car_indices[bi];
    int a = cidx / MAX_CARS;
    int slot = cidx % MAX_CARS;
    unsigned int fl = car_flags[cidx];
    float* ctrl = car_controls + cidx * 8;
    for (int k = 0; k < 8; ++k) ctrl[k] = 0.0f;
    if (!(fl & CF_ACTIVE) || (fl & CF_IS_DEMOLISHED)) return;

    float now = arena_time[a];
    float team_sy = (slot < 3) ? -1.0f : 1.0f;
    V3 opp_goal = v3(0.0f, -team_sy * FIELD_HALF_L, 240.0f);
    V3 own_goal = v3(0.0f,  team_sy * FIELD_HALF_L, 120.0f);

    V3 cp = v3(car_pos[cidx*3+0], car_pos[cidx*3+1], car_pos[cidx*3+2]);
    V3 cv = v3(car_vel[cidx*3+0], car_vel[cidx*3+1], car_vel[cidx*3+2]);
    M3 cr = load_rot(car_rot + cidx * 9);
    float boost = car_scalars[cidx * CS_STRIDE + CS_BOOST];
    V3 bp = v3(ball_pos[a*3+0], ball_pos[a*3+1], ball_pos[a*3+2]);
    V3 bv = v3(ball_vel[a*3+0], ball_vel[a*3+1], ball_vel[a*3+2]);

    float dist_b = vlen(vsub(cp, bp));
    float est_spd = clampf(vlen(cv) + (boost > 15.0f ? 650.0f : 220.0f), 1250.0f, boost > 15.0f ? 2200.0f : 1410.0f);
    float lead_t = clampf(dist_b / est_spd, 0.03f, 1.15f * skill);
    V3 pred = bp;
    for (int it = 0; it < 3; ++it) {
        // Fast analytical ball prediction with simple wall/floor bounce reflection
        V3 p = bp, v = bv;
        float dt = lead_t * 0.125f;
        for (int st = 0; st < 8; ++st) {
            v.z += -650.0f * dt;
            float e = expf(-0.0305f * dt);
            v = vmul(v, e);
            p = vadd(p, vmul(v, dt));
            if (p.z < BALL_R) { p.z = BALL_R; if (v.z < 0.0f) v.z = -v.z * 0.6f; }
            if (p.z > FIELD_CEIL_Z - BALL_R) { p.z = FIELD_CEIL_Z - BALL_R; if (v.z > 0.0f) v.z = -v.z * 0.6f; }
            if (p.x > FIELD_HALF_W - BALL_R) { p.x = FIELD_HALF_W - BALL_R; if (v.x > 0.0f) v.x = -v.x * 0.6f; }
            if (p.x < -FIELD_HALF_W + BALL_R) { p.x = -FIELD_HALF_W + BALL_R; if (v.x < 0.0f) v.x = -v.x * 0.6f; }
            if (p.y > FIELD_HALF_L - BALL_R && fabsf(p.x) > 893.0f) { p.y = FIELD_HALF_L - BALL_R; if (v.y > 0.0f) v.y = -v.y * 0.6f; }
            if (p.y < -FIELD_HALF_L + BALL_R && fabsf(p.x) > 893.0f) { p.y = -FIELD_HALF_L + BALL_R; if (v.y < 0.0f) v.y = -v.y * 0.6f; }
        }
        pred = p;
        lead_t = clampf(vlen(vsub(cp, pred)) / est_spd, 0.03f, 1.15f * skill);
    }

    bool ball_toward_own = (bv.y * team_sy > 350.0f) && (bp.y * team_sy > 1000.0f || vlen(vsub(pred, own_goal)) < 2600.0f);
    V3 b2o = vnorm_or(vsub(opp_goal, pred), v3(0, 1, 0));
    V3 c2b_dir = vnorm_or(vsub(pred, cp), b2o);
    float s_align = vdot(c2b_dir, b2o);

    V3 target;
    if (ball_toward_own) {
        float cx = (pred.x >= 0.0f) ? 1.0f : -1.0f;
        V3 cdir = vnorm_or(v3(cx * 0.65f, -team_sy * 0.76f, 0.0f), b2o);
        target = vsub(pred, vmul(cdir, clampf(dist_b * 0.08f, 25.0f, 120.0f)));
    } else if (s_align > 0.15f) {
        float os = clampf(1.0f - s_align, 0.0f, 1.0f);
        float bo = clampf(95.0f + dist_b * (0.06f + 0.16f * os), 95.0f, 280.0f);
        target = vsub(pred, vmul(b2o, bo));
    } else if (s_align > -0.25f) {
        V3 sn = vnorm_or(v3(-b2o.y, b2o.x, 0.0f), v3(1, 0, 0));
        float ss = (vdot(vsub(cp, pred), sn) >= 0.0f) ? 1.0f : -1.0f;
        target = vadd(vsub(pred, vmul(b2o, clampf(dist_b * 0.22f, 120.0f, 360.0f))), vmul(sn, ss * 210.0f));
    } else {
        float sh = (cp.x >= pred.x) ? 380.0f : -380.0f;
        target = v3(
            clampf(pred.x * 0.55f + sh, -FIELD_HALF_W + 450.0f, FIELD_HALF_W - 450.0f),
            clampf(pred.y + team_sy * 820.0f, -FIELD_HALF_L + 450.0f, FIELD_HALF_L - 450.0f),
            20.0f
        );
    }
    bool behind_ball = (s_align > 0.15f) || ball_toward_own;

    // Grab nearby big boost pad when low on boost
    if (boost < 28.0f && dist_b > 1500.0f && vlen(vsub(pred, own_goal)) > 2200.0f) {
        int big_idx[6] = { 3, 4, 15, 18, 29, 30 };
        float best_d = 1600.0f;
        for (int k = 0; k < 6; ++k) {
            int pi = big_idx[k];
            if (pad_respawn_at[a * NUM_PADS + pi] <= now) {
                V3 pp = v3(RL_PAD_X[RL_TO_THRIVE_PAD[pi]], RL_PAD_Y[RL_TO_THRIVE_PAD[pi]], 73.0f);
                // Note: Soccar big pad coords in thrive frame are exact mirror of RL big pads (which are X-symmetric!)
                float d = vlen(vsub(pp, cp));
                if (d < best_d) { best_d = d; target = pp; }
            }
        }
    }

    V3 to_t = vsub(target, cp);
    V3 loc = m3_tmul_v(cr, to_t);
    float flat_ang = atan2f(-loc.y, loc.x);
    float cspd = vlen(cv);

    if (fl & CF_ON_GROUND) {
        ctrl[1] = clampf(flat_ang * 2.6f, -1.0f, 1.0f);
        ctrl[0] = (fabsf(flat_ang) > 2.35f && vlen(to_t) < 550.0f) ? -1.0f : 1.0f;
        ctrl[7] = (fabsf(flat_ang) > 1.35f && cspd > 650.0f) ? 1.0f : 0.0f;
        ctrl[6] = (fabsf(flat_ang) < 0.28f && cspd < 2180.0f && vlen(to_t) > 420.0f && skill > 0.5f && boost > 0.05f) ? 1.0f : 0.0f;
        if (dist_b < 340.0f && fabsf(flat_ang) < 0.35f && pred.z < 240.0f && behind_ball && skill >= 0.7f) {
            ctrl[5] = 1.0f; ctrl[2] = 1.0f;
        } else if (pred.z > 240.0f && pred.z < 900.0f && dist_b < 950.0f && fabsf(flat_ang) < 0.25f && boost > 30.0f && skill >= 0.85f) {
            ctrl[5] = 1.0f; ctrl[2] = -0.7f; ctrl[6] = 1.0f;
        }
    } else if (cr.c2.z < 0.35f && cp.z < 68.0f) {
        ctrl[5] = ((fl & CF_PREV_JUMP) == 0u) ? 1.0f : 0.0f;
        float right_z = -cr.c1.z;
        ctrl[4] = (right_z >= 0.0f) ? 1.0f : -1.0f;
        ctrl[1] = ctrl[4];
    } else if (dist_b < 320.0f && (fl & CF_CAN_FLIP) && !(fl & CF_HAS_FLIPPED)
               && (!(fl & CF_HAS_JUMPED) || car_scalars[cidx*CS_STRIDE + CS_JUMP_TIME] >= 0.06f)
               && loc.x > 40.0f && fabsf(flat_ang) < 0.45f) {
        ctrl[5] = ((fl & CF_PREV_JUMP) == 0u) ? 1.0f : 0.0f;
        ctrl[2] = 1.0f;
        ctrl[3] = clampf(-loc.y / 250.0f, -1.0f, 1.0f);
    } else {
        V3 ldir = m3_tmul_v(cr, vnorm_or(to_t, cr.c0));
        ctrl[3] = clampf(-ldir.y * 2.5f, -1.0f, 1.0f);
        ctrl[2] = clampf(-ldir.z * 2.5f, -1.0f, 1.0f);
        float right_z = -cr.c1.z;
        ctrl[4] = (cr.c2.z < -0.35f) ? ((right_z >= 0.0f) ? 1.0f : -1.0f) : clampf(right_z * 2.2f, -1.0f, 1.0f);
        ctrl[6] = (ldir.x > 0.72f && cp.z < pred.z + 60.0f && boost > 5.0f) ? 1.0f : 0.0f;
        ctrl[0] = 1.0f;
    }
}
"#;

struct GpuLnActBlock {
    in_dim: usize,
    out_dim: usize,
    w_bf16: CudaSlice<bf16>,
    bias: CudaSlice<f32>,
    ln_w: CudaSlice<f32>,
    ln_b: CudaSlice<f32>,
}

impl GpuLnActBlock {
    fn from_cpu(env: &CudaEnv, blk: &LinearLnActBlock) -> Result<(Self, usize)> {
        let w_host: Vec<bf16> = blk.weight.iter().map(|&v| bf16::from_f32(v)).collect();
        let bytes = w_host.len() * 2 + blk.out_dim * 3 * 4;
        Ok((
            Self {
                in_dim: blk.in_dim,
                out_dim: blk.out_dim,
                w_bf16: env.stream.clone_htod(&w_host)?,
                bias: env.stream.clone_htod(&blk.bias)?,
                ln_w: env.stream.clone_htod(&blk.ln_weight)?,
                ln_b: env.stream.clone_htod(&blk.ln_bias)?,
            },
            bytes,
        ))
    }
}

struct GpuAttnRefine {
    ff_dim: usize,
    v_w: CudaSlice<bf16>,
    v_b: CudaSlice<f32>,
    out_w: CudaSlice<bf16>,
    out_b: CudaSlice<f32>,
    l1_w: CudaSlice<bf16>,
    l1_b: CudaSlice<f32>,
    l2_w: CudaSlice<bf16>,
    l2_b: CudaSlice<f32>,
    nkv_w: CudaSlice<f32>,
    nkv_b: CudaSlice<f32>,
    nff_w: CudaSlice<f32>,
    nff_b: CudaSlice<f32>,
}

struct GpuAttnThink {
    think_dim: usize,
    exp_w: CudaSlice<bf16>,
    exp_b: CudaSlice<f32>,
    con_w: CudaSlice<bf16>,
    con_b: CudaSlice<f32>,
    norm_w: CudaSlice<f32>,
    norm_b: CudaSlice<f32>,
}

struct GpuAttnTrunk {
    dim: usize,
    q_pre: GpuLnActBlock,
    kv_pre: GpuLnActBlock,
    refines: Vec<GpuAttnRefine>,
    thinks: Vec<GpuAttnThink>,
    post: Option<(CudaSlice<bf16>, CudaSlice<f32>)>,
}

impl GpuAttnTrunk {
    fn from_cpu(env: &CudaEnv, attn: &AttentionSharedHead) -> Result<(Self, usize)> {
        let mut bytes = 0usize;
        let (q_pre, b1) = GpuLnActBlock::from_cpu(env, &attn.query_preprocess)?;
        let (kv_pre, b2) = GpuLnActBlock::from_cpu(env, &attn.kv_preprocess)?;
        bytes += b1 + b2;

        let to_bf = |v: &[f32]| -> Result<(CudaSlice<bf16>, usize)> {
            let h: Vec<bf16> = v.iter().map(|&x| bf16::from_f32(x)).collect();
            let b = h.len() * 2;
            Ok((env.stream.clone_htod(&h)?, b))
        };

        let mut refines = Vec::with_capacity(attn.refinement_blocks.len());
        for r in &attn.refinement_blocks {
            let (v_w, bv) = to_bf(&r.v_weight)?;
            let (out_w, bo) = to_bf(&r.out_proj_w)?;
            let (l1_w, b1) = to_bf(&r.linear1_w)?;
            let (l2_w, b2) = to_bf(&r.linear2_w)?;
            bytes += bv + bo + b1 + b2 + (r.v_bias.len() + r.out_proj_b.len() + r.linear1_b.len() + r.linear2_b.len() + attn.dim * 4) * 4;
            refines.push(GpuAttnRefine {
                ff_dim: r.ff_dim,
                v_w,
                v_b: env.stream.clone_htod(&r.v_bias)?,
                out_w,
                out_b: env.stream.clone_htod(&r.out_proj_b)?,
                l1_w,
                l1_b: env.stream.clone_htod(&r.linear1_b)?,
                l2_w,
                l2_b: env.stream.clone_htod(&r.linear2_b)?,
                nkv_w: env.stream.clone_htod(&r.norm_kv_w)?,
                nkv_b: env.stream.clone_htod(&r.norm_kv_b)?,
                nff_w: env.stream.clone_htod(&r.norm_ff_w)?,
                nff_b: env.stream.clone_htod(&r.norm_ff_b)?,
            });
        }

        let mut thinks = Vec::with_capacity(attn.think_blocks.len());
        for t in &attn.think_blocks {
            let (exp_w, be) = to_bf(&t.expand_w)?;
            let (con_w, bc) = to_bf(&t.contract_w)?;
            bytes += be + bc + (t.expand_b.len() + t.contract_b.len() + attn.dim * 2) * 4;
            thinks.push(GpuAttnThink {
                think_dim: t.think_dim,
                exp_w,
                exp_b: env.stream.clone_htod(&t.expand_b)?,
                con_w,
                con_b: env.stream.clone_htod(&t.contract_b)?,
                norm_w: env.stream.clone_htod(&t.norm_w)?,
                norm_b: env.stream.clone_htod(&t.norm_b)?,
            });
        }

        let post = if let Some((pw, pb)) = &attn.postprocess {
            let (w_bf, bp) = to_bf(pw)?;
            bytes += bp + pb.len() * 4;
            Some((w_bf, env.stream.clone_htod(pb)?))
        } else {
            None
        };

        Ok((
            Self {
                dim: attn.dim,
                q_pre,
                kv_pre,
                refines,
                thinks,
                post,
            },
            bytes,
        ))
    }
}

enum GpuBossTrunk {
    Mlp(Vec<GpuLnActBlock>),
    Attention(GpuAttnTrunk),
}

/// One corpus boss resident in GPU BF16 VRAM (`57.2 MiB` for `requv7-apex`, `14.7 MiB` for `glaze-2s-147b`).
pub struct GpuCorpusBoss {
    pub id: String,
    pub obs_kind: LegacyObsKind,
    pub obs_dim: usize,
    pub out_dim: usize,
    pub is_continuous: bool,
    pub activation: ActivationKind,
    pub max_hidden: usize,
    pub vram_bytes: usize,
    trunk: GpuBossTrunk,
    policy_blocks: Vec<GpuLnActBlock>,
    head_in_dim: usize,
    head_w_bf16: CudaSlice<bf16>,
    head_bias: CudaSlice<f32>,
}

impl GpuCorpusBoss {
    pub fn from_corpus_model(env: &CudaEnv, id: impl Into<String>, model: &CorpusModel) -> Result<Self> {
        let mut vram_bytes = 0usize;
        let mut max_hidden = model.max_hidden;
        let trunk = if let Some(mlp) = model.shared_mlp_blocks() {
            let mut blocks = Vec::with_capacity(mlp.len());
            for blk in mlp {
                let (gb, b) = GpuLnActBlock::from_cpu(env, blk)?;
                vram_bytes += b;
                max_hidden = max_hidden.max(gb.out_dim);
                blocks.push(gb);
            }
            GpuBossTrunk::Mlp(blocks)
        } else if let Some(attn) = model.attention_trunk() {
            let (ga, b) = GpuAttnTrunk::from_cpu(env, attn)?;
            vram_bytes += b;
            for r in &ga.refines {
                max_hidden = max_hidden.max(r.ff_dim);
            }
            for t in &ga.thinks {
                max_hidden = max_hidden.max(t.think_dim);
            }
            GpuBossTrunk::Attention(ga)
        } else {
            return Err(anyhow!("unsupported CorpusModel trunk"));
        };

        let mut policy_blocks = Vec::with_capacity(model.policy_blocks().len());
        for blk in model.policy_blocks() {
            let (gb, b) = GpuLnActBlock::from_cpu(env, blk)?;
            vram_bytes += b;
            max_hidden = max_hidden.max(gb.out_dim);
            policy_blocks.push(gb);
        }

        let (head_in_dim, out_dim, is_continuous, hw, hb) = match model.policy_head() {
            PolicyHead::DiscreteLookup90 { in_dim, weight, bias } => {
                (*in_dim, NUM_LOOKUP_ACTIONS, false, weight.as_slice(), bias.as_slice())
            }
            PolicyHead::NativeContinuous { in_dim, out_dim, weight, bias } => {
                (*in_dim, *out_dim, true, weight.as_slice(), bias.as_slice())
            }
        };
        let hw_bf: Vec<bf16> = hw.iter().map(|&v| bf16::from_f32(v)).collect();
        vram_bytes += hw_bf.len() * 2 + hb.len() * 4;

        Ok(Self {
            id: id.into(),
            obs_kind: model.obs_kind,
            obs_dim: model.obs_dim,
            out_dim,
            is_continuous,
            activation: model.activation,
            max_hidden,
            vram_bytes,
            trunk,
            policy_blocks,
            head_in_dim,
            head_w_bf16: env.stream.clone_htod(&hw_bf)?,
            head_bias: env.stream.clone_htod(hb)?,
        })
    }

    pub fn set_activation(&mut self, act: ActivationKind) {
        self.activation = act;
    }
}

/// Shared zero-allocation GPU scratch workspace for batched boss inference (`<= 20 MiB`).
pub struct BossInferScratch {
    pub max_batch: usize,
    pub max_hidden: usize,
    pub obs_f32: CudaSlice<f32>,
    pub obs_bf16: CudaSlice<bf16>,
    pub buf_a_f32: CudaSlice<f32>,
    pub buf_a_bf16: CudaSlice<bf16>,
    pub buf_b_f32: CudaSlice<f32>,
    pub buf_b_bf16: CudaSlice<bf16>,
    pub attn_q_f32: CudaSlice<f32>,
    pub attn_kv_f32: CudaSlice<f32>,
    pub out_f32: CudaSlice<f32>,
    pub zero_512: CudaSlice<f32>,
}

impl BossInferScratch {
    pub fn new(env: &CudaEnv, max_batch: usize, max_hidden: usize) -> Result<Self> {
        let mh = max_hidden.max(2048);
        Ok(Self {
            max_batch,
            max_hidden: mh,
            obs_f32: env.alloc_f32(max_batch * 512)?,
            obs_bf16: env.alloc_bf16(max_batch * 512)?,
            buf_a_f32: env.alloc_f32(max_batch * mh)?,
            buf_a_bf16: env.alloc_bf16(max_batch * mh)?,
            buf_b_f32: env.alloc_f32(max_batch * mh)?,
            buf_b_bf16: env.alloc_bf16(max_batch * mh)?,
            attn_q_f32: env.alloc_f32(max_batch * 512)?,
            attn_kv_f32: env.alloc_f32(max_batch * 512)?,
            out_f32: env.alloc_f32(max_batch * 96)?,
            zero_512: env.alloc_f32(512)?,
        })
    }
}

/// GPU-Batched Corpus Boss Pool supporting up to `MAX_RESIDENT_BOSSES = 4` simultaneously
/// resident BF16 bosses (`<= 165 MiB` VRAM), LRU eviction, and GPU `SupersonicTacticalBot`.
pub struct GpuCorpusBossPool {
    pub env: Arc<CudaEnv>,
    pub n_arenas: usize,
    pub scratch: BossInferScratch,

    fn_build_obs: CudaFunction,
    fn_bias_ln_act: CudaFunction,
    fn_pre_ln: CudaFunction,
    fn_bias_relu_bf16: CudaFunction,
    fn_bias_resid: CudaFunction,
    fn_bias_inplace: CudaFunction,
    fn_decode: CudaFunction,
    fn_reset_kickoff: CudaFunction,
    fn_tactical: CudaFunction,

    lookup_90_dev: CudaSlice<f32>,
    pub prev_actions: CudaSlice<f32>,      // [n_arenas * 6 * 8]
    pub legacy_timers: CudaSlice<f32>,     // [n_arenas * 6 * 24]
    pub last_kickoff_seen: CudaSlice<u32>, // [n_arenas]

    resident: HashMap<String, (u64, GpuCorpusBoss)>,
    lru_clock: u64,
}

impl GpuCorpusBossPool {
    pub fn new(env: Arc<CudaEnv>, n_arenas: usize, max_batch: usize) -> Result<Self> {
        let fn_build_obs = env.load_kernel("gpu_boss", GPU_BOSS_CU, "boss_build_legacy_obs")?;
        let fn_bias_ln_act =
            env.load_kernel("gpu_boss", GPU_BOSS_CU, "boss_bias_ln_act_to_bf16")?;
        let fn_pre_ln = env.load_kernel("gpu_boss", GPU_BOSS_CU, "boss_pre_ln_to_bf16")?;
        let fn_bias_relu_bf16 =
            env.load_kernel("gpu_boss", GPU_BOSS_CU, "boss_add_bias_relu_to_bf16")?;
        let fn_bias_resid =
            env.load_kernel("gpu_boss", GPU_BOSS_CU, "boss_add_bias_resid_f32")?;
        let fn_bias_inplace =
            env.load_kernel("gpu_boss", GPU_BOSS_CU, "boss_add_bias_inplace_f32")?;
        let fn_decode = env.load_kernel("gpu_boss", GPU_BOSS_CU, "boss_decode_to_controls")?;
        let fn_reset_kickoff =
            env.load_kernel("gpu_boss", GPU_BOSS_CU, "boss_handle_kickoff_resets")?;
        let fn_tactical = env.load_kernel("gpu_boss", GPU_BOSS_CU, "boss_tactical_to_controls")?;

        let tbl = make_lookup_table_90();
        let mut tbl_flat = Vec::with_capacity(NUM_LOOKUP_ACTIONS * 8);
        for row in &tbl {
            tbl_flat.extend_from_slice(row);
        }
        let lookup_90_dev = env.stream.clone_htod(&tbl_flat)?;

        let n_cars = n_arenas * MAX_CARS_PER_ARENA;
        let scratch = BossInferScratch::new(&env, max_batch, 2048)?;
        let prev_actions = env.alloc_f32(n_cars * 8)?;
        let legacy_timers = env.alloc_f32(n_cars * LEGACY_TIMER_STRIDE)?;
        let last_kickoff_seen = env.alloc_u32(n_arenas)?;
        Ok(Self {
            scratch,
            env,
            n_arenas,
            fn_build_obs,
            fn_bias_ln_act,
            fn_pre_ln,
            fn_bias_relu_bf16,
            fn_bias_resid,
            fn_bias_inplace,
            fn_decode,
            fn_reset_kickoff,
            fn_tactical,
            lookup_90_dev,
            prev_actions,
            legacy_timers,
            last_kickoff_seen,
            resident: HashMap::new(),
            lru_clock: 0,
        })
    }

    pub fn resident_vram_bytes(&self) -> usize {
        self.resident.values().map(|(_, b)| b.vram_bytes).sum()
    }

    pub fn resident_count(&self) -> usize {
        self.resident.len()
    }

    /// Ensure boss `id` is resident in GPU VRAM (evicting LRU slot if `resident.len() == MAX_RESIDENT_BOSSES`).
    pub fn load_or_get_boss(&mut self, id: &str, model: &CorpusModel) -> Result<()> {
        self.lru_clock += 1;
        if let Some((ts, boss)) = self.resident.get_mut(id) {
            *ts = self.lru_clock;
            boss.set_activation(model.activation);
            return Ok(());
        }
        if self.resident.len() >= MAX_RESIDENT_BOSSES {
            if let Some(oldest_key) = self
                .resident
                .iter()
                .min_by_key(|(_, (ts, _))| *ts)
                .map(|(k, _)| k.clone())
            {
                self.resident.remove(&oldest_key);
            }
        }
        let gpu_boss = GpuCorpusBoss::from_corpus_model(&self.env, id, model)?;
        self.resident.insert(id.to_string(), (self.lru_clock, gpu_boss));
        Ok(())
    }

    pub fn set_boss_activation(&mut self, id: &str, act: ActivationKind) -> Result<()> {
        let (_, boss) = self
            .resident
            .get_mut(id)
            .ok_or_else(|| anyhow!("boss '{id}' not resident in GpuCorpusBossPool"))?;
        boss.set_activation(act);
        Ok(())
    }

    pub fn reset_all_state(&mut self, arenas: &GpuArenaBatch) -> Result<()> {
        let n_cars = self.n_arenas * MAX_CARS_PER_ARENA;
        self.env.stream.memcpy_htod(&vec![0.0_f32; n_cars * 8], &mut self.prev_actions)?;
        self.env
            .stream
            .memcpy_htod(&vec![0.0_f32; n_cars * LEGACY_TIMER_STRIDE], &mut self.legacy_timers)?;
        self.env.stream.memcpy_dtod(&arenas.kickoff_idx, &mut self.last_kickoff_seen)?;
        Ok(())
    }

    pub fn handle_kickoff_resets(&mut self, arenas: &GpuArenaBatch) -> Result<()> {
        let n_i = self.n_arenas as i32;
        let cfg = LaunchConfig {
            grid_dim: (self.n_arenas.div_ceil(128) as u32, 1, 1),
            block_dim: (128, 1, 1),
            shared_mem_bytes: 0,
        };
        unsafe {
            self.env
                .stream
                .launch_builder(&self.fn_reset_kickoff)
                .arg(&n_i)
                .arg(&arenas.kickoff_idx)
                .arg(&mut self.last_kickoff_seen)
                .arg(&mut self.prev_actions)
                .arg(&mut self.legacy_timers)
                .launch(cfg)?;
        }
        Ok(())
    }

    fn legacy_kind_id(kind: LegacyObsKind) -> Result<i32> {
        match kind {
            LegacyObsKind::Advanced1v1_109 => Ok(0),
            LegacyObsKind::Advanced2v2_167 => Ok(1),
            LegacyObsKind::AdvancedPadded225 => Ok(2),
            LegacyObsKind::AdvancedPadderGgl237 => Ok(3),
            LegacyObsKind::Coyote399 => Ok(5),
            LegacyObsKind::KairoV3_483 => Ok(7),
            other => Err(anyhow!("GPU legacy obs kind not implemented for {other:?}")),
        }
    }

    fn launch_bias_ln_act_raw(
        env: &CudaEnv,
        fn_bias_ln_act: &CudaFunction,
        y_f32: &mut CudaSlice<f32>,
        blk: &GpuLnActBlock,
        y_bf16: &mut CudaSlice<bf16>,
        batch: usize,
        slope: f32,
    ) -> Result<()> {
        let bi = batch as i32;
        let di = blk.out_dim as i32;
        let cfg = LaunchConfig {
            grid_dim: (batch as u32, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        unsafe {
            env.stream
                .launch_builder(fn_bias_ln_act)
                .arg(y_f32)
                .arg(&blk.bias)
                .arg(&blk.ln_w)
                .arg(&blk.ln_b)
                .arg(y_bf16)
                .arg(&bi)
                .arg(&di)
                .arg(&slope)
                .launch(cfg)?;
        }
        Ok(())
    }

    /// Run a resident GPU corpus boss on `car_indices[0..n_agents]`, writing physical controls
    /// directly into `arenas.car_controls` (zero host roundtrips!).
    /// Optionally also writes the decoded `[n_agents * 8]` thrive-convention actions to `out_thrive_actions`.
    #[allow(clippy::too_many_arguments)]
    pub fn act_boss_on_cars(
        &mut self,
        id: &str,
        arenas: &mut GpuArenaBatch,
        car_indices: &CudaSlice<i32>,
        n_agents: usize,
        mode: ActionMode,
        out_thrive_actions: Option<&mut CudaSlice<f32>>,
    ) -> Result<()> {
        self.run_boss_on_cars_inner(id, arenas, car_indices, n_agents, mode, true, out_thrive_actions)
    }

    /// Query a resident GPU corpus boss on `car_indices[0..n_agents]` and write ONLY `[n_agents * 8]`
    /// thrive-convention actions into `out_thrive_actions` WITHOUT modifying `arenas.car_controls`
    /// (used for on-policy Kickstarting RL auxiliary guidance!).
    #[allow(clippy::too_many_arguments)]
    pub fn query_boss_actions_only(
        &mut self,
        id: &str,
        arenas: &mut GpuArenaBatch,
        car_indices: &CudaSlice<i32>,
        n_agents: usize,
        mode: ActionMode,
        out_thrive_actions: &mut CudaSlice<f32>,
    ) -> Result<()> {
        self.run_boss_on_cars_inner(id, arenas, car_indices, n_agents, mode, false, Some(out_thrive_actions))
    }

    #[allow(clippy::too_many_arguments)]
    fn run_boss_on_cars_inner(
        &mut self,
        id: &str,
        arenas: &mut GpuArenaBatch,
        car_indices: &CudaSlice<i32>,
        n_agents: usize,
        mode: ActionMode,
        write_arena_controls: bool,
        mut out_thrive_actions: Option<&mut CudaSlice<f32>>,
    ) -> Result<()> {
        if n_agents == 0 {
            return Ok(());
        }
        ensure!(n_agents <= self.scratch.max_batch, "n_agents {n_agents} > max_batch {}", self.scratch.max_batch);
        self.lru_clock += 1;
        let (ts, boss) = self
            .resident
            .get_mut(id)
            .ok_or_else(|| anyhow!("boss '{id}' not loaded in GpuCorpusBossPool"))?;
        *ts = self.lru_clock;

        let kind_id = Self::legacy_kind_id(boss.obs_kind)?;
        let obs_dim = boss.obs_dim;
        let out_dim = boss.out_dim;
        let is_cont = boss.is_continuous;
        let slope = boss.activation.negative_slope();

        // 1. Build legacy obs directly on GPU (F32 + BF16)
        {
            let ni = n_agents as i32;
            let odi = obs_dim as i32;
            let cfg = LaunchConfig {
                grid_dim: (n_agents.div_ceil(128) as u32, 1, 1),
                block_dim: (128, 1, 1),
                shared_mem_bytes: 0,
            };
            unsafe {
                self.env
                    .stream
                    .launch_builder(&self.fn_build_obs)
                    .arg(&ni)
                    .arg(car_indices)
                    .arg(&kind_id)
                    .arg(&odi)
                    .arg(&arenas.arena_time)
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
                    .arg(&arenas.car_scalars)
                    .arg(&arenas.car_flags)
                    .arg(&self.prev_actions)
                    .arg(&mut self.legacy_timers)
                    .arg(&mut self.scratch.obs_f32)
                    .arg(&mut self.scratch.obs_bf16)
                    .launch(cfg)?;
            }
        }

        // 2. Forward pass through shared trunk + policy blocks using BF16 Tensor Core GEMMs (100% zero-alloc!)
        let boss = &self.resident.get(id).unwrap().1;
        let env = &self.env;
        let sc = &mut self.scratch;
        let mut cur_in_a = true;

        match &boss.trunk {
            GpuBossTrunk::Mlp(blocks) => {
                let first = &blocks[0];
                env.gemm_bf16_to_f32(
                    false,
                    true,
                    n_agents,
                    first.out_dim,
                    first.in_dim,
                    1.0,
                    &sc.obs_bf16,
                    &first.w_bf16,
                    0.0,
                    &mut sc.buf_a_f32,
                )?;
                Self::launch_bias_ln_act_raw(env, &self.fn_bias_ln_act, &mut sc.buf_a_f32, first, &mut sc.buf_a_bf16, n_agents, slope)?;

                for blk in blocks.iter().skip(1) {
                    if cur_in_a {
                        env.gemm_bf16_to_f32(false, true, n_agents, blk.out_dim, blk.in_dim, 1.0, &sc.buf_a_bf16, &blk.w_bf16, 0.0, &mut sc.buf_b_f32)?;
                        Self::launch_bias_ln_act_raw(env, &self.fn_bias_ln_act, &mut sc.buf_b_f32, blk, &mut sc.buf_b_bf16, n_agents, slope)?;
                    } else {
                        env.gemm_bf16_to_f32(false, true, n_agents, blk.out_dim, blk.in_dim, 1.0, &sc.buf_b_bf16, &blk.w_bf16, 0.0, &mut sc.buf_a_f32)?;
                        Self::launch_bias_ln_act_raw(env, &self.fn_bias_ln_act, &mut sc.buf_a_f32, blk, &mut sc.buf_a_bf16, n_agents, slope)?;
                    }
                    cur_in_a = !cur_in_a;
                }
            }
            GpuBossTrunk::Attention(attn) => {
                let d = attn.dim;
                let bi = n_agents as i32;
                let di = d as i32;
                let cfg_ln = LaunchConfig {
                    grid_dim: (n_agents as u32, 1, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                };
                env.gemm_bf16_to_f32(false, true, n_agents, d, attn.q_pre.in_dim, 1.0, &sc.obs_bf16, &attn.q_pre.w_bf16, 0.0, &mut sc.attn_q_f32)?;
                Self::launch_bias_ln_act_raw(env, &self.fn_bias_ln_act, &mut sc.attn_q_f32, &attn.q_pre, &mut sc.buf_a_bf16, n_agents, slope)?;
                env.gemm_bf16_to_f32(false, true, n_agents, d, attn.kv_pre.in_dim, 1.0, &sc.obs_bf16, &attn.kv_pre.w_bf16, 0.0, &mut sc.attn_kv_f32)?;
                Self::launch_bias_ln_act_raw(env, &self.fn_bias_ln_act, &mut sc.attn_kv_f32, &attn.kv_pre, &mut sc.buf_b_bf16, n_agents, slope)?;

                for (rblk, tblk) in attn.refines.iter().zip(attn.thinks.iter()) {
                    // 1. Pre-LN cross-attn: LN(kv) -> v_proj -> out_proj -> +q
                    unsafe {
                        env.stream.launch_builder(&self.fn_pre_ln)
                            .arg(&sc.attn_kv_f32).arg(&rblk.nkv_w).arg(&rblk.nkv_b)
                            .arg(&mut sc.buf_a_bf16).arg(&bi).arg(&di).launch(cfg_ln)?;
                    }
                    env.gemm_bf16_to_f32(false, true, n_agents, d, d, 1.0, &sc.buf_a_bf16, &rblk.v_w, 0.0, &mut sc.buf_a_f32)?;
                    {
                        let cfg1 = LaunchConfig { grid_dim: ((n_agents * d).div_ceil(256) as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
                        let relu0 = 0i32;
                        unsafe {
                            env.stream.launch_builder(&self.fn_bias_relu_bf16)
                                .arg(&sc.buf_a_f32).arg(&rblk.v_b).arg(&mut sc.buf_b_bf16)
                                .arg(&bi).arg(&di).arg(&relu0).launch(cfg1)?;
                        }
                    }
                    env.gemm_bf16_to_f32(false, true, n_agents, d, d, 1.0, &sc.buf_b_bf16, &rblk.out_w, 0.0, &mut sc.buf_a_f32)?;
                    {
                        let cfg1 = LaunchConfig { grid_dim: ((n_agents * d).div_ceil(256) as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
                        unsafe {
                            env.stream.launch_builder(&self.fn_bias_resid)
                                .arg(&sc.buf_a_f32).arg(&rblk.out_b).arg(&mut sc.attn_q_f32)
                                .arg(&bi).arg(&di).launch(cfg1)?;
                        }
                    }

                    // 2. Pre-LN FFN: LN(q) -> linear1 + ReLU -> linear2 -> +q
                    unsafe {
                        env.stream.launch_builder(&self.fn_pre_ln)
                            .arg(&sc.attn_q_f32).arg(&rblk.nff_w).arg(&rblk.nff_b)
                            .arg(&mut sc.buf_a_bf16).arg(&bi).arg(&di).launch(cfg_ln)?;
                    }
                    let ff = rblk.ff_dim;
                    let ffi = ff as i32;
                    env.gemm_bf16_to_f32(false, true, n_agents, ff, d, 1.0, &sc.buf_a_bf16, &rblk.l1_w, 0.0, &mut sc.buf_a_f32)?;
                    {
                        let cfg1 = LaunchConfig { grid_dim: ((n_agents * ff).div_ceil(256) as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
                        let relu1 = 1i32;
                        unsafe {
                            env.stream.launch_builder(&self.fn_bias_relu_bf16)
                                .arg(&sc.buf_a_f32).arg(&rblk.l1_b).arg(&mut sc.buf_b_bf16)
                                .arg(&bi).arg(&ffi).arg(&relu1).launch(cfg1)?;
                        }
                    }
                    env.gemm_bf16_to_f32(false, true, n_agents, d, ff, 1.0, &sc.buf_b_bf16, &rblk.l2_w, 0.0, &mut sc.buf_a_f32)?;
                    {
                        let cfg1 = LaunchConfig { grid_dim: ((n_agents * d).div_ceil(256) as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
                        unsafe {
                            env.stream.launch_builder(&self.fn_bias_resid)
                                .arg(&sc.buf_a_f32).arg(&rblk.l2_b).arg(&mut sc.attn_q_f32)
                                .arg(&bi).arg(&di).launch(cfg1)?;
                        }
                    }

                    // 3. Pre-LN ThinkBlock: LN(q) -> expand + ReLU -> contract -> +q
                    unsafe {
                        env.stream.launch_builder(&self.fn_pre_ln)
                            .arg(&sc.attn_q_f32).arg(&tblk.norm_w).arg(&tblk.norm_b)
                            .arg(&mut sc.buf_a_bf16).arg(&bi).arg(&di).launch(cfg_ln)?;
                    }
                    let td = tblk.think_dim;
                    let tdi = td as i32;
                    env.gemm_bf16_to_f32(false, true, n_agents, td, d, 1.0, &sc.buf_a_bf16, &tblk.exp_w, 0.0, &mut sc.buf_a_f32)?;
                    {
                        let cfg1 = LaunchConfig { grid_dim: ((n_agents * td).div_ceil(256) as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
                        let relu1 = 1i32;
                        unsafe {
                            env.stream.launch_builder(&self.fn_bias_relu_bf16)
                                .arg(&sc.buf_a_f32).arg(&tblk.exp_b).arg(&mut sc.buf_b_bf16)
                                .arg(&bi).arg(&tdi).arg(&relu1).launch(cfg1)?;
                        }
                    }
                    env.gemm_bf16_to_f32(false, true, n_agents, d, td, 1.0, &sc.buf_b_bf16, &tblk.con_w, 0.0, &mut sc.buf_a_f32)?;
                    {
                        let cfg1 = LaunchConfig { grid_dim: ((n_agents * d).div_ceil(256) as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
                        unsafe {
                            env.stream.launch_builder(&self.fn_bias_resid)
                                .arg(&sc.buf_a_f32).arg(&tblk.con_b).arg(&mut sc.attn_q_f32)
                                .arg(&bi).arg(&di).launch(cfg1)?;
                        }
                    }
                }

                // Optional postprocess or direct convert attn_q_f32 -> buf_a_bf16
                let cfg1 = LaunchConfig { grid_dim: ((n_agents * d).div_ceil(256) as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
                let relu0 = 0i32;
                if let Some((pw, pb)) = &attn.post {
                    unsafe {
                        env.stream.launch_builder(&self.fn_bias_relu_bf16)
                            .arg(&sc.attn_q_f32).arg(&sc.zero_512).arg(&mut sc.buf_b_bf16)
                            .arg(&bi).arg(&di).arg(&relu0).launch(cfg1)?;
                    }
                    env.gemm_bf16_to_f32(false, true, n_agents, d, d, 1.0, &sc.buf_b_bf16, pw, 0.0, &mut sc.buf_a_f32)?;
                    unsafe {
                        env.stream.launch_builder(&self.fn_bias_relu_bf16)
                            .arg(&sc.buf_a_f32).arg(pb).arg(&mut sc.buf_a_bf16)
                            .arg(&bi).arg(&di).arg(&relu0).launch(cfg1)?;
                    }
                } else {
                    unsafe {
                        env.stream.launch_builder(&self.fn_bias_relu_bf16)
                            .arg(&sc.attn_q_f32).arg(&sc.zero_512).arg(&mut sc.buf_a_bf16)
                            .arg(&bi).arg(&di).arg(&relu0).launch(cfg1)?;
                    }
                }
                cur_in_a = true;
            }
        }

        // Policy blocks
        for blk in &boss.policy_blocks {
            if cur_in_a {
                env.gemm_bf16_to_f32(false, true, n_agents, blk.out_dim, blk.in_dim, 1.0, &sc.buf_a_bf16, &blk.w_bf16, 0.0, &mut sc.buf_b_f32)?;
                Self::launch_bias_ln_act_raw(env, &self.fn_bias_ln_act, &mut sc.buf_b_f32, blk, &mut sc.buf_b_bf16, n_agents, slope)?;
            } else {
                env.gemm_bf16_to_f32(false, true, n_agents, blk.out_dim, blk.in_dim, 1.0, &sc.buf_b_bf16, &blk.w_bf16, 0.0, &mut sc.buf_a_f32)?;
                Self::launch_bias_ln_act_raw(env, &self.fn_bias_ln_act, &mut sc.buf_a_f32, blk, &mut sc.buf_a_bf16, n_agents, slope)?;
            }
            cur_in_a = !cur_in_a;
        }

        // Final bare Linear head -> sc.out_f32 [n_agents, out_dim]
        {
            let final_bf16 = if cur_in_a { &sc.buf_a_bf16 } else { &sc.buf_b_bf16 };
            env.gemm_bf16_to_f32(false, true, n_agents, out_dim, boss.head_in_dim, 1.0, final_bf16, &boss.head_w_bf16, 0.0, &mut sc.out_f32)?;
            let bi = n_agents as i32;
            let odi = out_dim as i32;
            let cfg_b = LaunchConfig {
                grid_dim: ((n_agents * out_dim).div_ceil(256) as u32, 1, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            };
            unsafe {
                env.stream.launch_builder(&self.fn_bias_inplace)
                    .arg(&mut sc.out_f32).arg(&boss.head_bias).arg(&bi).arg(&odi).launch(cfg_b)?;
            }
        }

        // 3. Decode logits -> arenas.car_controls + prev_actions (zero host roundtrip!)
        {
            use cudarc::driver::DevicePtrMut;
            let ni = n_agents as i32;
            let odi = out_dim as i32;
            let cont_i = if is_cont { 1i32 } else { 0i32 };
            let eq_i = if mode == ActionMode::ContinuousEqualized { 1i32 } else { 0i32 };
            let cfg_d = LaunchConfig {
                grid_dim: (n_agents.div_ceil(128) as u32, 1, 1),
                block_dim: (128, 1, 1),
                shared_mem_bytes: 0,
            };
            let ctrl_guard = if write_arena_controls {
                Some(arenas.car_controls.device_ptr_mut(&self.env.stream))
            } else {
                None
            };
            let ctrl_ptr: u64 = ctrl_guard.as_ref().map(|(p, _)| *p).unwrap_or(0);
            let out_guard = out_thrive_actions.as_deref_mut().map(|s| s.device_ptr_mut(&self.env.stream));
            let out_ptr: u64 = out_guard.as_ref().map(|(p, _)| *p).unwrap_or(0);
            unsafe {
                self.env
                    .stream
                    .launch_builder(&self.fn_decode)
                    .arg(&ni)
                    .arg(car_indices)
                    .arg(&self.scratch.out_f32)
                    .arg(&odi)
                    .arg(&cont_i)
                    .arg(&eq_i)
                    .arg(&self.lookup_90_dev)
                    .arg(&mut self.prev_actions)
                    .arg(&ctrl_ptr)
                    .arg(&out_ptr)
                    .launch(cfg_d)?;
            }
        }
        Ok(())
    }

    /// Run GPU `SupersonicTacticalBot` on `car_indices[0..n_agents]`, writing directly into `arenas.car_controls`.
    pub fn act_tactical_on_cars(
        &self,
        arenas: &mut GpuArenaBatch,
        car_indices: &CudaSlice<i32>,
        n_agents: usize,
        skill: f32,
    ) -> Result<()> {
        if n_agents == 0 {
            return Ok(());
        }
        let ni = n_agents as i32;
        let cfg = LaunchConfig {
            grid_dim: (n_agents.div_ceil(128) as u32, 1, 1),
            block_dim: (128, 1, 1),
            shared_mem_bytes: 0,
        };
        unsafe {
            self.env
                .stream
                .launch_builder(&self.fn_tactical)
                .arg(&ni)
                .arg(car_indices)
                .arg(&skill)
                .arg(&arenas.arena_time)
                .arg(&arenas.ball_pos)
                .arg(&arenas.ball_vel)
                .arg(&arenas.pad_respawn_at)
                .arg(&arenas.car_pos)
                .arg(&arenas.car_vel)
                .arg(&arenas.car_rot)
                .arg(&arenas.car_scalars)
                .arg(&arenas.car_flags)
                .arg(&mut arenas.car_controls)
                .launch(cfg)?;
        }
        Ok(())
    }
}

/// Summary of a GPU-batched regulation match series (symmetric Blue/Orange side-swapped pairs!).
#[derive(Debug, Clone)]
pub struct GpuMatchSeriesResult {
    pub a_id: String,
    pub b_id: String,
    pub n_games: usize,
    pub team_size: usize,
    pub match_secs: f32,
    pub a_wins: usize,
    pub b_wins: usize,
    pub draws: usize,
    pub a_goals: u64,
    pub b_goals: u64,
    pub a_win_rate: f64,
    pub wilson_ci95: (f64, f64),
    pub wall_secs: f64,
}

pub fn wilson_ci_95(wins: f64, total: f64) -> (f64, f64) {
    if total <= 0.0 {
        return (0.0, 1.0);
    }
    let z = 1.959963984540054_f64;
    let p = (wins / total).clamp(0.0, 1.0);
    let denom = 1.0 + z * z / total;
    let center = (p + z * z / (2.0 * total)) / denom;
    let half = z * ((p * (1.0 - p) + z * z / (4.0 * total)) / total).sqrt() / denom;
    ((center - half).clamp(0.0, 1.0), (center + half).clamp(0.0, 1.0))
}

/// Competitor specification for GPU-batched regulation match series.
pub enum GpuCompetitor<'a> {
    CorpusBoss {
        model: &'a CorpusModel,
        tick_skip: usize,
        mode: ActionMode,
    },
    Tactical {
        skill: f32,
        tick_skip: usize,
    },
}

/// Run `n_games` parallel regulation + sudden-death OT matches on GPU between two competitors
/// (`n_games` even: half have A=Blue/B=Orange, half have A=Orange/B=Blue with distinct kickoff seeds!).
#[allow(clippy::too_many_arguments)]
pub fn gpu_run_competitor_series(
    env: Arc<CudaEnv>,
    a_id: &str,
    a_comp: GpuCompetitor<'_>,
    b_id: &str,
    b_comp: GpuCompetitor<'_>,
    n_games: usize,
    team_size: usize,
    match_secs: f32,
    seed: u64,
) -> Result<GpuMatchSeriesResult> {
    let t0 = Instant::now();
    let n_games = n_games.max(2);
    let half = n_games / 2;
    let ts = team_size.clamp(1, 3) as u32;

    let mut arenas = GpuArenaBatch::new(
        env.clone(),
        &vec![ts; n_games],
        &vec![ArenaRunMode::RegulationMatch; n_games],
        match_secs,
        1.0,
        seed,
    )?;
    let max_agents = n_games * (ts as usize);
    let mut pool = GpuCorpusBossPool::new(env.clone(), n_games, max_agents)?;
    if let GpuCompetitor::CorpusBoss { model, .. } = &a_comp {
        pool.load_or_get_boss("boss_a", model)?;
    }
    if let GpuCompetitor::CorpusBoss { model, .. } = &b_comp {
        pool.load_or_get_boss("boss_b", model)?;
    }
    pool.reset_all_state(&arenas)?;

    let mut a_cars = Vec::with_capacity(max_agents);
    let mut b_cars = Vec::with_capacity(max_agents);
    for g in 0..n_games {
        let a_is_blue = g < half;
        for s in 0..(ts as usize) {
            let blue_c = (g * MAX_CARS_PER_ARENA + s) as i32;
            let orange_c = (g * MAX_CARS_PER_ARENA + 3 + s) as i32;
            if a_is_blue {
                a_cars.push(blue_c);
                b_cars.push(orange_c);
            } else {
                b_cars.push(blue_c);
                a_cars.push(orange_c);
            }
        }
    }
    let d_a_cars = env.stream.clone_htod(&a_cars)?;
    let d_b_cars = env.stream.clone_htod(&b_cars)?;

    let a_skip = match &a_comp {
        GpuCompetitor::CorpusBoss { tick_skip, .. } | GpuCompetitor::Tactical { tick_skip, .. } => (*tick_skip).max(1),
    };
    let b_skip = match &b_comp {
        GpuCompetitor::CorpusBoss { tick_skip, .. } | GpuCompetitor::Tactical { tick_skip, .. } => (*tick_skip).max(1),
    };
    let max_ticks = ((match_secs + 120.0) * 120.0) as usize;

    for tick in 0..max_ticks {
        if tick % 2 == 0 {
            pool.handle_kickoff_resets(&arenas)?;
        }
        if tick % a_skip == 0 {
            match &a_comp {
                GpuCompetitor::CorpusBoss { mode, .. } => {
                    pool.act_boss_on_cars("boss_a", &mut arenas, &d_a_cars, a_cars.len(), *mode, None)?;
                }
                GpuCompetitor::Tactical { skill, .. } => {
                    pool.act_tactical_on_cars(&mut arenas, &d_a_cars, a_cars.len(), *skill)?;
                }
            }
        }
        if tick % b_skip == 0 {
            match &b_comp {
                GpuCompetitor::CorpusBoss { mode, .. } => {
                    pool.act_boss_on_cars("boss_b", &mut arenas, &d_b_cars, b_cars.len(), *mode, None)?;
                }
                GpuCompetitor::Tactical { skill, .. } => {
                    pool.act_tactical_on_cars(&mut arenas, &d_b_cars, b_cars.len(), *skill)?;
                }
            }
        }
        arenas.step_ticks(1)?;

        if tick >= (match_secs * 120.0) as usize && tick % 480 == 0 {
            let done = env.stream.clone_dtoh(&arenas.match_done)?;
            if done.iter().all(|&d| d != 0) {
                break;
            }
        }
    }
    env.sync()?;

    let scores = env.stream.clone_dtoh(&arenas.scores)?;
    let mut a_wins = 0usize;
    let mut b_wins = 0usize;
    let mut draws = 0usize;
    let mut a_goals = 0u64;
    let mut b_goals = 0u64;
    for g in 0..n_games {
        let bs = scores[g * 2] as u64;
        let os = scores[g * 2 + 1] as u64;
        let (ag, bg) = if g < half { (bs, os) } else { (os, bs) };
        a_goals += ag;
        b_goals += bg;
        if ag > bg {
            a_wins += 1;
        } else if bg > ag {
            b_wins += 1;
        } else {
            draws += 1;
        }
    }
    let eff = a_wins as f64 + 0.5 * draws as f64;
    let wr = eff / n_games as f64;
    let ci = wilson_ci_95(eff, n_games as f64);
    Ok(GpuMatchSeriesResult {
        a_id: a_id.to_string(),
        b_id: b_id.to_string(),
        n_games,
        team_size: ts as usize,
        match_secs,
        a_wins,
        b_wins,
        draws,
        a_goals,
        b_goals,
        a_win_rate: wr,
        wilson_ci95: ci,
        wall_secs: t0.elapsed().as_secs_f64(),
    })
}

/// Run `n_games` parallel regulation + sudden-death OT matches on GPU between two corpus models.
#[allow(clippy::too_many_arguments)]
pub fn gpu_run_boss_series(
    env: Arc<CudaEnv>,
    a_id: &str,
    a_model: &CorpusModel,
    a_tick_skip: usize,
    b_id: &str,
    b_model: &CorpusModel,
    b_tick_skip: usize,
    n_games: usize,
    team_size: usize,
    match_secs: f32,
    seed: u64,
) -> Result<GpuMatchSeriesResult> {
    let a_mode = if a_model.is_continuous() {
        ActionMode::ContinuousEqualized
    } else {
        ActionMode::DiscreteArgmax
    };
    let b_mode = if b_model.is_continuous() {
        ActionMode::ContinuousEqualized
    } else {
        ActionMode::DiscreteArgmax
    };
    gpu_run_competitor_series(
        env,
        a_id,
        GpuCompetitor::CorpusBoss {
            model: a_model,
            tick_skip: a_tick_skip,
            mode: a_mode,
        },
        b_id,
        GpuCompetitor::CorpusBoss {
            model: b_model,
            tick_skip: b_tick_skip,
            mode: b_mode,
        },
        n_games,
        team_size,
        match_secs,
        seed,
    )
}

/// Run a 100-game (50 distinct 180°-symmetric side-swapped pairs) GPU calibration of
/// `LeakyReLU(0.01)` vs `ReLU` for a corpus boss so it runs at its verified peak strength!
pub fn gpu_calibrate_activation_100_games(
    env: Arc<CudaEnv>,
    bot_id: &str,
    base_model: &CorpusModel,
    team_size: usize,
    match_secs: f32,
    tick_skip: usize,
    seed: u64,
) -> Result<(ActivationKind, GpuMatchSeriesResult)> {
    let mut m_leaky = base_model.clone();
    m_leaky.set_activation(ActivationKind::LEAKY_DEFAULT);
    let mut m_relu = base_model.clone();
    m_relu.set_activation(ActivationKind::ReLU);

    let res = gpu_run_boss_series(
        env,
        &format!("{bot_id}[leaky]"),
        &m_leaky,
        tick_skip,
        &format!("{bot_id}[relu]"),
        &m_relu,
        tick_skip,
        100,
        team_size,
        match_secs,
        seed,
    )?;
    let winner = if res.a_wins > res.b_wins || (res.a_wins == res.b_wins && res.a_goals > res.b_goals) {
        ActivationKind::LEAKY_DEFAULT
    } else {
        ActivationKind::ReLU
    };
    Ok((winner, res))
}
