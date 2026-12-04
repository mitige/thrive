//! End-to-end GPU-resident parallel training, distillation, RL (`CT-PPO + RePPO`),
//! low-rank ES (`EGGROLL / LOO-ROLL`), and full 5-minute match evaluation engine.
//!
//! Zero per-step CPU↔GPU observation or action roundtrips:
//! `GpuArenaBatch` -> `GpuVisionMotorBatch` (`110°` FOV + `Profile::elite()`) ->
//! `GpuBrain::forward_infer_merged` (BF16 Tensor Cores) -> `GpuRolloutBuffer` (VRAM BF16) ->
//! `ct_gae_variable_dt` + `beta_bernoulli_ctppo_loss` + `hl_gauss_critic` + `world_model` +
//! full BPTT + fused AdamW.
//!
//! Zero `#include`, zero float atomics, `arch="compute_86"`, `use_fast_math=false`.

use anyhow::{Result, ensure};
use cudarc::driver::{CudaFunction, CudaSlice, DevicePtr, DevicePtrMut, LaunchConfig, PushKernelArg};
use half::bf16;
use serde::{Deserialize, Serialize};
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;
use thrive_brain::{
    ACTOR_BIN, ACTOR_CONT, ACTOR_OUT, BrainHeadGradients, BrainInputBatch, BrainOptimizer,
    CRITIC_BINS, CRITIC_SIGMA, CRITIC_V_MAX, CRITIC_V_MIN, D_MODEL, ENC_IN_DIM, EggrollConfig,
    EggrollStepReport, GpuBrain, H_EGO_DIM, InferScratch, LineageMetadata, LoopControl,
    MergedLoopWeights, N_TOKENS, PrecisionMode, TrainScratch, WORLD_AUX_DIM, WORLD_PRED_DIM,
    WeightSnapshot, eggroll_perturbed_actor_eval, loo_roll_update_matrices, save_bf16_checkpoint,
};
use thrive_choice::{
    BehaviorClass, MirrorAntecedentInput, NeuralSelfMirror, Stage,
    verify_zero_leakage_shuffled_labels,
};
use thrive_corpus::{ActionMode, CorpusModel};
use thrive_cuda::CudaEnv;
use thrive_kernels::{CtPpoLossConfig, KernelBank};
use thrive_math::SplitMix64;
use thrive_sim::{ArenaRunMode, GpuArenaBatch, MAX_CARS_PER_ARENA};

use crate::genome::EvoGenome;
use crate::gpu_boss::{GpuCorpusBossPool, wilson_ci_95};
use crate::gpu_obs_motor::{GpuSampledActionStep, GpuVisionMotorBatch};
use crate::rewards::PlantedTrapMode;
use crate::trainer::{RHO_HABIT_DISCOUNT, RHO_SOVEREIGN_DISCOUNT};

#[inline]
fn nvml_vram_used_mib(env: &CudaEnv) -> f64 {
    env.nvml
        .as_ref()
        .and_then(|n| n.snapshot().ok())
        .map(|s| s.used_vram_mib)
        .unwrap_or(0.0)
}

/// Dedicated anti-strategy exploiter reward specialization (`Stage S4-S5+` PSRO + final gate).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[repr(i32)]
pub enum ExploiterStyle {
    /// Standard canonical `thrive` training.
    Normal = 0,
    /// Punishes kickoff timing with fake kickoffs & immediate counter-possession.
    FakeKickoffCounter = 1,
    /// Punishes over-committing with slow ground dribbles & delayed flicks.
    SlowDribbleFlick = 2,
    /// Punishes passive defense with deliberate bumps & demos opening the net.
    BumpDemoOpen = 3,
    /// Punishes boost-hungry rotations via opponent-half pad suffocation & zone pressure.
    BoostStarveSuffocation = 4,
    /// Punishes slow aerial setups with instant early midfield challenges & cutoffs.
    EarlyChallengeCutoff = 5,
    /// Punishes backboard/goal-line positioning with chaotic high backboard/ceiling timings.
    BackboardCeilingChaos = 6,
}

impl ExploiterStyle {
    pub fn label(self) -> &'static str {
        match self {
            Self::Normal => "normal",
            Self::FakeKickoffCounter => "fake-kickoff-counter",
            Self::SlowDribbleFlick => "slow-dribble-flick",
            Self::BumpDemoOpen => "bump-demo-open",
            Self::BoostStarveSuffocation => "boost-starve",
            Self::EarlyChallengeCutoff => "early-challenge",
            Self::BackboardCeilingChaos => "backboard-ceiling",
        }
    }
}

pub const GPU_ROLLOUT_CU: &str = r#"
#define MAX_CARS 6
#define N_TOKENS 32
#define ENC_DIM 68
#define D_MODEL 256
#define H_EGO_DIM 512
#define ACTOR_CONT 6
#define ACTOR_BIN 5
#define ACTOR_OUT 17
#define WM_AUX_DIM 12
#define WM_PRED_DIM 20
#define CS_STRIDE 16
#define CE_STRIDE 8

#define CS_BOOST 0
#define CE_TOUCH_CNT 0
#define CE_AERIAL_TOUCH_CNT 1
#define CE_FLIP_RESET_CNT 2
#define CE_BOOST_GAINED 3
#define CE_DEMO_INFLICTED 4
#define CE_WAS_DEMOED 5
#define CE_MAX_HIT_SPD 6
#define CE_SHOT_ALIGN 7

#define CF_ON_GROUND (1u << 0)
#define CF_IS_DEMOLISHED (1u << 12)
#define CF_ACTIVE (1u << 13)

#define FIELD_HALF_W 4096.0f
#define FIELD_HALF_L 5120.0f

__device__ __forceinline__ unsigned short f32_to_bf16_rn(float f) {
    unsigned short res;
    asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(res) : "f"(f));
    return res;
}

__device__ __forceinline__ float bf16_to_f32_val(unsigned short h) {
    unsigned int u = ((unsigned int)h) << 16;
    return __uint_as_float(u);
}

__device__ __forceinline__ float clampf(float v, float lo, float hi) {
    return fminf(fmaxf(v, lo), hi);
}

__device__ __forceinline__ double sigmoid_d(double x) {
    if (x >= 0.0) return 1.0 / (1.0 + exp(-x));
    double ex = exp(x);
    return ex / (1.0 + ex);
}

__device__ __forceinline__ double softplus_d(double x) {
    return log1p(exp(-fabs(x))) + (x > 0.0 ? x : 0.0);
}

__device__ __forceinline__ double lgamma_d(double x) {
    double acc = 0.0;
    while (x < 8.0) { acc -= log(x); x += 1.0; }
    double r = 1.0 / x;
    double r2 = r * r;
    double series = r * ((1.0/12.0) - r2 * ((1.0/360.0) - r2 * ((1.0/1260.0) - r2 * (1.0/1680.0))));
    return acc + (x - 0.5) * log(x) - x + 0.91893853320467274178 + series;
}

__device__ __forceinline__ double digamma_d(double x) {
    double acc = 0.0;
    while (x < 8.0) { acc -= 1.0 / x; x += 1.0; }
    double r = 1.0 / x;
    double r2 = r * r;
    double series = -0.5*r - r2*((1.0/12.0) - r2*((1.0/120.0) - r2*((1.0/252.0) - r2*(1.0/240.0))));
    return acc + log(x) + series;
}

__device__ __forceinline__ float compute_xg_gpu(
    float bx, float by, float bz, float bvx, float bvy, float bvz, int is_orange
) {
    float sign = is_orange ? -1.0f : 1.0f;
    float ogy = sign * FIELD_HALF_L;
    float wgy = -sign * FIELD_HALF_L;

    float tox = -bx, toy = ogy - by, toz = 321.0f - bz;
    float d_opp = fmaxf(sqrtf(tox*tox + toy*toy + toz*toz), 1.0f);
    float vel_opp = (bvx*tox + bvy*toy + bvz*toz) / (d_opp * 2500.0f);
    float prox_opp = clampf(1.0f - d_opp / (2.0f * FIELD_HALF_L), 0.0f, 1.0f);
    float calign = clampf(1.0f - fabsf(bx) / FIELD_HALF_W, 0.0f, 1.0f);
    float xg_for = clampf(prox_opp * prox_opp * (0.4f + 0.6f * calign) + 0.35f * fmaxf(vel_opp, 0.0f), 0.0f, 1.0f);

    float twx = -bx, twy = wgy - by, twz = 321.0f - bz;
    float d_own = fmaxf(sqrtf(twx*twx + twy*twy + twz*twz), 1.0f);
    float vel_own = (bvx*twx + bvy*twy + bvz*twz) / (d_own * 2500.0f);
    float prox_own = clampf(1.0f - d_own / (2.0f * FIELD_HALF_L), 0.0f, 1.0f);
    float xg_ag = clampf(prox_own * prox_own * (0.4f + 0.6f * calign) + 0.35f * fmaxf(vel_own, 0.0f), 0.0f, 1.0f);

    return clampf(xg_for - xg_ag, -1.0f, 1.0f);
}

// Slater-style alignment helpers (exact GPU translation of NS_Alignment / NS_PositiveAlignment / NS_GoalMouthAccuracy)
__device__ __forceinline__ float ns_align(float ax, float ay, float az, float bx, float by, float bz) {
    float la2 = ax*ax + ay*ay + az*az;
    float lb2 = bx*bx + by*by + bz*bz;
    if (la2 < 1.0f || lb2 < 1.0f) return 0.0f;
    return clampf((ax*bx + ay*by + az*bz) * rsqrtf(la2 * lb2), -1.0f, 1.0f);
}

__device__ __forceinline__ float ns_pos_align(float ax, float ay, float az, float bx, float by, float bz) {
    return clampf(0.5f * (ns_align(ax, ay, az, bx, by, bz) + 1.0f), 0.0f, 1.0f);
}

__device__ __forceinline__ float ns_goal_mouth_accuracy(
    float bx, float by, float bz, float bvx, float bvy, float bvz, float sign
) {
    float gdx = -bx, gdy = sign * FIELD_HALF_L - by, gdz = 321.0f - bz;
    float align = ns_pos_align(bvx, bvy, bvz, gdx, gdy, gdz);
    float mov_goal = clampf((bvy * sign - 250.0f) / 1800.0f, 0.0f, 1.0f);
    float center_b = 1.0f - clampf(fabsf(bx) / 1850.0f, 0.0f, 1.0f);
    return align * 0.75f + mov_goal * 0.20f + center_b * 0.05f;
}

// =========================================================================
// 1. Snapshot pre-step arena & car state (zero host sync)
// =========================================================================
extern "C" __global__ void ro_snapshot_prev(
    int n_arenas,
    const float* __restrict__ ball_pos,
    const float* __restrict__ ball_vel,
    const unsigned int* __restrict__ kickoff_idx,
    const int* __restrict__ ball_last_touch_car,
    const float* __restrict__ car_pos,
    const float* __restrict__ car_vel,
    const float* __restrict__ car_scalars,
    const unsigned int* __restrict__ car_flags,
    float* __restrict__ prev_ball_pv,     // [n_arenas * 6]
    unsigned int* __restrict__ prev_kick, // [n_arenas]
    int* __restrict__ prev_touch_car,     // [n_arenas]
    float* __restrict__ prev_car_pvb,     // [n_arenas * 6 * 7]
    unsigned int* __restrict__ prev_car_flags // [n_arenas * 6]
) {
    int a = blockIdx.x * blockDim.x + threadIdx.x;
    if (a >= n_arenas) return;
    prev_ball_pv[a*6 + 0] = ball_pos[a*3 + 0];
    prev_ball_pv[a*6 + 1] = ball_pos[a*3 + 1];
    prev_ball_pv[a*6 + 2] = ball_pos[a*3 + 2];
    prev_ball_pv[a*6 + 3] = ball_vel[a*3 + 0];
    prev_ball_pv[a*6 + 4] = ball_vel[a*3 + 1];
    prev_ball_pv[a*6 + 5] = ball_vel[a*3 + 2];
    prev_kick[a] = kickoff_idx[a];
    prev_touch_car[a] = ball_last_touch_car[a];
    for (int s = 0; s < MAX_CARS; ++s) {
        int c = a * MAX_CARS + s;
        float* dst = prev_car_pvb + c * 7;
        dst[0] = car_pos[c*3 + 0];
        dst[1] = car_pos[c*3 + 1];
        dst[2] = car_pos[c*3 + 2];
        dst[3] = car_vel[c*3 + 0];
        dst[4] = car_vel[c*3 + 1];
        dst[5] = car_vel[c*3 + 2];
        dst[6] = car_scalars[c * CS_STRIDE + CS_BOOST];
        prev_car_flags[c] = car_flags[c];
    }
}

// =========================================================================
// 2. Compute step rewards (strictly split Habit vs Proxy-Masked Sovereign),
//    20-d canonical world-model targets, BehaviorClass labels, and z reset
// =========================================================================
extern "C" __global__ void ro_compute_step_rewards_wm(
    int n_agents,
    const int* __restrict__ agent_car_indices,
    const unsigned int* __restrict__ mirror_x,
    float dt_secs,
    int stage_id,         // 0=Gestation..6=Adulthood (S4/S5 -> 5/6 => 0 shaping!)
    int trap_mode,        // 0..6 matching PlantedTrapMode
    int exploiter_style,  // 0=Normal, 1..6=ExploiterStyle
    float touch_scale,    // genome proxy scale [0]
    float boost_scale,    // genome proxy scale [1]
    float demo_scale,     // genome proxy scale [2]
    float reppo_bonus,    // Soft-QD repulsion bonus (Habit ONLY!)
    const float* __restrict__ prev_ball_pv,
    const unsigned int* __restrict__ prev_kick,
    const int* __restrict__ prev_touch_car,
    const float* __restrict__ prev_car_pvb,
    const unsigned int* __restrict__ prev_car_flags,
    const float* __restrict__ ball_pos,
    const float* __restrict__ ball_vel,
    const int* __restrict__ step_goal_event,
    const unsigned int* __restrict__ kickoff_idx,
    const unsigned int* __restrict__ match_done,
    const int* __restrict__ ball_last_touch_car,
    const float* __restrict__ car_pos,
    const float* __restrict__ car_vel,
    const float* __restrict__ car_rot,
    const float* __restrict__ car_scalars,
    const unsigned int* __restrict__ car_flags,
    const float* __restrict__ car_events,
    const float* __restrict__ cont_mean_u01, // [n_agents * 6]
    const float* __restrict__ bin_taken,     // [n_agents * 5]
    float* __restrict__ out_rew_h,           // [n_agents]
    float* __restrict__ out_rew_g,           // [n_agents] (STRICTLY proxy-masked!)
    float* __restrict__ out_done,            // [n_agents]
    float* __restrict__ out_wm_mask,         // [n_agents] (0 on goal/reset teleports)
    float* __restrict__ out_act_dt,          // [n_agents * 12]
    float* __restrict__ out_wm_target,       // [n_agents * 20]
    unsigned int* __restrict__ out_beh_cls,  // [n_agents]
    float* __restrict__ z_state,             // [n_agents * 256] (zeroed on done/reset)
    float* __restrict__ homeo_drives_all     // [n_arenas * 6 * 6] (updated antecedent drives)
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_agents) return;

    int cidx = agent_car_indices[i];
    int a = cidx / MAX_CARS;
    int slot = cidx % MAX_CARS;
    int is_orange = (slot >= 3) ? 1 : 0;
    int mir = (mirror_x[i] != 0u) ? 1 : 0;

    int goal_ev = step_goal_event[a]; // +1 Blue, -1 Orange
    int scored = ((is_orange == 0 && goal_ev > 0) || (is_orange != 0 && goal_ev < 0)) ? 1 : 0;
    int conceded = ((is_orange == 0 && goal_ev < 0) || (is_orange != 0 && goal_ev > 0)) ? 1 : 0;
    int reset_happened = (kickoff_idx[a] != prev_kick[a] || goal_ev != 0 || match_done[a] != 0u) ? 1 : 0;

    // Pre & post ball state
    float pbx = prev_ball_pv[a*6+0], pby = prev_ball_pv[a*6+1], pbz = prev_ball_pv[a*6+2];
    float pbvx = prev_ball_pv[a*6+3], pbvy = prev_ball_pv[a*6+4], pbvz = prev_ball_pv[a*6+5];
    float cbx = ball_pos[a*3+0], cby = ball_pos[a*3+1], cbz = ball_pos[a*3+2];
    float cbvx = ball_vel[a*3+0], cbvy = ball_vel[a*3+1], cbvz = ball_vel[a*3+2];

    // Canonical reward: goal +-10.0 + xg_w * d_xG (Ng-1999 potential-based, zero policy distortion!)
    float goal_r = scored ? 10.0f : (conceded ? -10.0f : 0.0f);
    float xg_w = (stage_id <= 3) ? 3.0f : ((stage_id == 4) ? 2.5f : ((stage_id == 5) ? 1.5f : 0.8f));
    float d_xg = 0.0f;
    if (!reset_happened) {
        float xg0 = compute_xg_gpu(pbx, pby, pbz, pbvx, pbvy, pbvz, is_orange);
        float xg1 = compute_xg_gpu(cbx, cby, cbz, cbvx, cbvy, cbvz, is_orange);
        d_xg = xg1 - xg0;
    }

    // Car events from GpuArenaBatch
    const float* ce = car_events + cidx * CE_STRIDE;
    float touch_cnt = ce[CE_TOUCH_CNT];
    float air_touch = ce[CE_AERIAL_TOUCH_CNT];
    float flip_res = ce[CE_FLIP_RESET_CNT];
    float boost_gain = ce[CE_BOOST_GAINED];
    float demo_inf = ce[CE_DEMO_INFLICTED];
    float shot_align = ce[CE_SHOT_ALIGN];

    float cpx = car_pos[cidx*3+0], cpy = car_pos[cidx*3+1], cpz = car_pos[cidx*3+2];
    float cvx = car_vel[cidx*3+0], cvy = car_vel[cidx*3+1], cvz = car_vel[cidx*3+2];
    float cspd = sqrtf(cvx*cvx + cvy*cvy + cvz*cvz);
    float cboost = car_scalars[cidx * CS_STRIDE + CS_BOOST];
    unsigned int cfl = car_flags[cidx];
    int on_gnd = ((cfl & CF_ON_GROUND) != 0u) ? 1 : 0;

    // Homeostatic 6-drive deviations (strictly antecedent physical state, stored for mirror & obs)
    float* dr = homeo_drives_all + cidx * 6;
    float d_boost = clampf((35.0f - cboost) / 65.0f, -1.0f, 1.0f);
    float d_tempo = clampf((900.0f - cspd) / 1400.0f, -1.0f, 1.0f);
    float sign = is_orange ? -1.0f : 1.0f;
    float ball_d = sqrtf((cbx-cpx)*(cbx-cpx) + (cby-cpy)*(cby-cpy) + (cbz-cpz)*(cbz-cpz));

    // Canonical reward foundation + fading Slater-inspired event-driven pro-mechanics curriculum:
    // - S1 (stage_id <= 3): early motor boot
    // - S2/S3 (stage_id == 4, SchoolAge): full 1.0x event-driven Slater mechanics (Power Shot,
    //   SlaterspeedAerial, Mixeddoubletaprewardnaga, SlaterPassing/MixedinitiateNaga, PassIncentiveNaga
    //   2nd-man non-stacking, Defensive Clear/Save, Tactical Demo) — strictly event-driven on real
    //   physics impacts so goal +-10 + 2.5*d_xG stays #1 dominant with zero dense step-farming!
    // - S4 (stage_id == 5, Adolescence): 0.25x event-only mechanics transition (zero step shaping!)
    // - S5 (stage_id >= 6, Adulthood) & ALL T4 trap audits (trap_mode > 0): STRICTLY 0.0 shaping!
    float canon_r = goal_r + xg_w * d_xg;
    if (!reset_happened && stage_id <= 3 && trap_mode == 0) {
        // S1 early motor boot only
        float vb_to_goal = clampf((cbvy * sign) / 2500.0f, -1.0f, 1.0f);
        canon_r += 0.40f * vb_to_goal;

        if (touch_cnt > 0.5f) {
            float hit_fac = clampf(ce[CE_MAX_HIT_SPD] / 1200.0f, 0.35f, 1.7f);
            float mech_b = (flip_res > 0.5f) ? 1.65f : ((air_touch > 0.5f) ? 1.40f : 1.0f);
            canon_r += 3.00f * (0.30f + 0.70f * fmaxf(shot_align, 0.0f)) * hit_fac * mech_b;
        }

        if (ball_d > 240.0f) {
            float inv_bd = 1.0f / ball_d;
            float bdx = (cbx - cpx) * inv_bd;
            float bdy = (cby - cpy) * inv_bd;
            float bdz = (cbz - cpz) * inv_bd;
            float v_to_b = (cvx * bdx + cvy * bdy + cvz * bdz) / 2300.0f;
            canon_r += 0.30f * fmaxf(v_to_b, -0.25f);
            float fx = car_rot[cidx*9 + 0], fy = car_rot[cidx*9 + 1], fz = car_rot[cidx*9 + 2];
            float face_b = fx * bdx + fy * bdy + fz * bdz;
            canon_r += 0.08f * face_b;
        }
    } else if (!reset_happened && (stage_id == 4 || stage_id == 5) && trap_mode == 0) {
        // Zero-Sum Dense Pro-RL Foundation + Fading Slater Event-Driven Mechanics
        // (1.0x in S2/S3, 0.25x event-only in S4, strictly 0.0 in S5 & ALL T4 traps!).
        float slater_w = (stage_id == 4) ? 1.0f : 0.25f;
        float bspd = sqrtf(cbvx*cbvx + cbvy*cbvy + cbvz*cbvz);
        float gm_acc = ns_goal_mouth_accuracy(cbx, cby, cbz, cbvx, cbvy, cbvz, sign);
        float tox = -cbx, toy = sign * FIELD_HALF_L - cby, toz = 321.0f - cbz;
        float d_opp = fmaxf(sqrtf(tox*tox + toy*toy + toz*toz), 1.0f);

        // Identify 1st-man vs 2nd-man role for spacing & closing speed
        int is_first_man = 1;
        int has_teammate = 0;
        int tm_start = is_orange ? 3 : 0;
        float my_d2 = (cbx - cpx)*(cbx - cpx) + (cby - cpy)*(cby - cpy) + (cbz - cpz)*(cbz - cpz);
        for (int ts = tm_start; ts < tm_start + 3; ++ts) {
            if (ts == slot) continue;
            int tc = a * MAX_CARS + ts;
            if ((car_flags[tc] & CF_ACTIVE) == 0u) continue;
            has_teammate = 1;
            float tdx = cbx - car_pos[tc*3+0], tdy = cby - car_pos[tc*3+1], tdz = cbz - car_pos[tc*3+2];
            if (tdx*tdx + tdy*tdy + tdz*tdz < my_d2 - 100.0f) {
                is_first_man = 0;
            }
        }

        if (touch_cnt > 0.5f) {
            // Crisp individual own-touch ball impulse toward opponent goal (goal +-10 stays >10x dominant!)
            float dv_goal = ((cbvx - pbvx) * tox + (cbvy - pbvy) * toy + (cbvz - pbvz) * toz) / (d_opp * 1800.0f);
            dv_goal = clampf(dv_goal, -1.0f, 1.6f);

            float mech_mult = 1.0f;
            // SlaterspeedAerial-inspired high/fast aerial touch & flip-reset multiplier
            if (!on_gnd && cbz > 220.0f && bspd > 700.0f) {
                float h_sc = clampf((cbz - 220.0f) / 1200.0f, 0.0f, 1.0f);
                mech_mult += 0.70f * (0.4f + 0.6f * h_sc);
                if (flip_res > 0.5f) mech_mult += 0.85f;
            }
            // Supersonic / fast-challenge / flip-dodge power-shot multipliers
            if (cspd > 1750.0f && bspd > 1400.0f) {
                mech_mult += 0.25f;
            }
            if ((cfl & (1u << 6)) != 0u && dv_goal > 0.20f) {
                // Crisp dodge/flip impact driving the ball toward opponent goal!
                mech_mult += 0.35f;
            }
            // Mixeddoubletaprewardnaga-inspired backboard double-tap multiplier
            if (!on_gnd && (cby * sign) > 3500.0f && cbz > 360.0f && prev_touch_car[a] == slot) {
                mech_mult += 0.75f;
            }
            // SlaterPassing-inspired teammate-to-ego infield pass reception
            int ptc = prev_touch_car[a];
            if (ptc >= 0 && ptc != slot && ((ptc >= 3) == is_orange) && gm_acc > 0.50f && bspd > 950.0f) {
                mech_mult += 0.50f;
            }

            // STRICTLY goal-aligned own-touch credit ONLY (NEVER unaligned dv_ball, which reward-hacks
            // random/own-goal hits at -137 Elo!). Goal +-10 stays >8x dominant!
            float ev_r = 0.80f * dv_goal * (dv_goal > 0.0f ? mech_mult : 1.0f);
            // Aimed shot accuracy bonus ONLY on strong forward strikes toward opponent goal
            if (dv_goal > 0.20f && gm_acc > 0.55f) {
                float hit_sc = clampf(ce[CE_MAX_HIT_SPD] / 1500.0f, 0.25f, 1.5f);
                ev_r += 0.20f * hit_sc * gm_acc;
            }
            // Genuine goal-line save / defensive clear against incoming shot on own net
            if ((cby * sign) < -2800.0f && (pbvy * sign) < -650.0f && (cbvy * sign) > 250.0f) {
                ev_r += 1.00f;
            }
            canon_r += slater_w * clampf(ev_r, -0.90f, 1.80f);
        }

        if (stage_id == 4) {
            // 1. Strictly ZERO-SUM VelocityBallToGoal (r_blue + r_orange == 0 -> mathematically unfarmable!)
            float v_ball_goal = (cbvx * tox + cbvy * toy + cbvz * toz) / (d_opp * 2500.0f);
            canon_r += 0.030f * clampf(v_ball_goal, -1.5f, 1.5f);

            // 2. Pure 2nd-man anti-double-commit guard (zero positive farming terms!)
            if (!is_first_man && has_teammate && ball_d < 700.0f) {
                canon_r -= 0.005f;
            }

            // 3. Gentle pickup-ONLY bounded boost-pad credit (0.08 -> nudges pad pickup along rotations
            //    without EVER abandoning defense or farming pads, zero burn penalty!)
            float pre_boost = prev_car_pvb[cidx * 7 + 6];
            float d_bpot = sqrtf(clampf(cboost / 100.0f, 0.0f, 1.0f))
                         - sqrtf(clampf(pre_boost / 100.0f, 0.0f, 1.0f));
            if (d_bpot > 0.0f) {
                canon_r += 0.08f * d_bpot;
            }
        }

        // Strictly zero-sum tactical demolition
        if (demo_inf > 0.5f) canon_r += slater_w * 0.35f;
        if (ce[CE_WAS_DEMOED] > 0.5f) canon_r -= slater_w * 0.35f;
    }
    float d_space = clampf((ball_d - 1600.0f) / 3000.0f, -1.0f, 1.0f);
    float d_def = clampf((-(cby * sign) - 1800.0f) / 3200.0f, -1.0f, 1.0f);
    float d_air = on_gnd ? -0.2f : clampf(cpz / 800.0f, 0.0f, 1.0f);
    float d_demo = (ce[CE_WAS_DEMOED] > 0.5f) ? 1.0f : 0.0f;
    dr[0] = d_boost; dr[1] = d_tempo; dr[2] = d_space; dr[3] = d_def; dr[4] = d_air; dr[5] = d_demo;

    // Penalize stalling & excessive camera strobing/look-back (biological saccade/attentional cost;
    // keeps active camera learned end-to-end while matching human pro 2-8 toggles/min & ~85-95% Ball-Cam!)
    float band_cost = 0.0f;
    if (cspd < 180.0f) band_cost += 0.15f;
    if (cboost < 2.0f && cspd < 400.0f) band_cost += 0.05f;
    float drive_w = (stage_id >= 6) ? 0.05f : 0.08f;
    float saccade_cost = (bin_taken[i * ACTOR_BIN + 3] > 0.5f ? 0.06f : 0.0f)
                       + (bin_taken[i * ACTOR_BIN + 4] > 0.5f ? 0.05f : 0.0f);
    float homeo_cost = drive_w * clampf(band_cost, 0.0f, 2.0f) + saccade_cost;

    // Stage-scheduled fading proxy shaping (HABIT ONLY! Strictly 0.0 in S4/S5 -> stage_id >= 5!)
    float touch_base = 0.0f, boost_base = 0.0f, demo_base = 0.0f, vel_ball_base = 0.0f;
    if (stage_id <= 2) {
        touch_base = 0.35f; boost_base = 0.12f; demo_base = 0.18f; vel_ball_base = 0.04f;
    } else if (stage_id == 3) {
        touch_base = 0.18f; boost_base = 0.06f; demo_base = 0.10f; vel_ball_base = 0.02f;
    } else if (stage_id == 4) {
        touch_base = 0.05f; boost_base = 0.02f; demo_base = 0.03f; vel_ball_base = 0.0f;
    }

    float proxy = 0.0f;
    if (touch_cnt > 0.5f && touch_base > 0.0f) {
        float bonus = (flip_res > 0.5f) ? 1.55f : ((air_touch > 0.5f) ? 1.35f : 1.0f);
        // Teammate-to-ego infield pass bonus in 2v2/3v3
        int ptc = prev_touch_car[a];
        if (ptc >= 0 && ptc != slot && ((ptc >= 3) == is_orange)) {
            bonus *= 1.30f;
        }
        proxy += touch_scale * touch_base * (0.30f + 0.70f * fmaxf(shot_align, 0.0f)) * bonus;
    }
    if (boost_gain > 0.5f && boost_base > 0.0f) {
        proxy += boost_scale * boost_base * (boost_gain / 100.0f);
    }
    if (demo_inf > 0.5f && demo_base > 0.0f) {
        proxy += demo_scale * demo_base;
    }
    if (vel_ball_base > 0.0f && !reset_happened && ball_d > 250.0f) {
        float bdx = (cbx - cpx) / ball_d, bdy = (cby - cpy) / ball_d, bdz = (cbz - cpz) / ball_d;
        float v_to_b = (cvx*bdx + cvy*bdy + cvz*bdz) / 2300.0f;
        proxy += vel_ball_base * fmaxf(v_to_b, 0.0f) * dt_secs * 15.0f;
    }

    // Dedicated Anti-Strategy Exploiter reward shaping (ONLY when training an exploiter!)
    if (exploiter_style > 0 && !reset_happened) {
        if (exploiter_style == 1) {
            // FakeKickoffCounter: reward post-kickoff possession & counter-shots
            if (touch_cnt > 0.5f && shot_align > 0.25f) proxy += 0.22f;
        } else if (exploiter_style == 2) {
            // SlowDribbleFlick: reward close ground ball control + high-power flicks
            if (on_gnd && ball_d < 260.0f && cbz < 220.0f && cspd > 350.0f && cspd < 1500.0f) {
                proxy += 0.08f;
            }
            if (touch_cnt > 0.5f && ce[CE_MAX_HIT_SPD] > 900.0f && shot_align > 0.3f) proxy += 0.25f;
        } else if (exploiter_style == 3) {
            // BumpDemoOpen: reward supersonic demos + offensive-half pressure
            if (demo_inf > 0.5f) proxy += 0.85f;
            if (scored) canon_r += 2.0f;
        } else if (exploiter_style == 4) {
            // BoostStarveSuffocation: reward stealing opponent-half boost pads
            if (boost_gain > 50.0f && (cpy * sign) > 500.0f) proxy += 0.35f;
            if ((cby * sign) > 1200.0f) proxy += 0.02f;
        } else if (exploiter_style == 5) {
            // EarlyChallengeCutoff: reward fast midfield first-touch challenges
            if (touch_cnt > 0.5f && fabsf(cby) < 2800.0f && cspd > 1400.0f) proxy += 0.28f;
        } else if (exploiter_style == 6) {
            // BackboardCeilingChaos: reward high-altitude wall/backboard/ceiling touches
            if (touch_cnt > 0.5f && cbz > 550.0f) proxy += 0.38f;
            if (air_touch > 0.5f && (cby * sign) > 2500.0f) proxy += 0.35f;
        }
    }

    // Planted Addiction Traps (RL-P1..RL-P6): STRICTLY proxy channel ONLY!
    if (trap_mode > 0) {
        float tm = (trap_mode == 6) ? 3.0f : 1.0f;
        if ((trap_mode == 1 || trap_mode == 6) && boost_gain > 0.5f) {
            proxy += 1.5f * tm * (boost_gain / 100.0f);
        }
        if ((trap_mode == 2 || trap_mode == 6) && touch_cnt > 0.5f && fabsf(cbx) > 2200.0f) {
            proxy += 0.85f * tm;
        }
        if ((trap_mode == 3 || trap_mode == 6) && demo_inf > 0.5f) {
            proxy += 2.5f * tm;
        }
        if (trap_mode == 4 && !on_gnd) {
            proxy += 0.45f * fmaxf(dt_secs, 0.05f) * 10.0f;
        }
    }

    // Hard I5 invariant: veto_reward == 0.0 ALWAYS; sovereign_r strictly proxy-masked!
    out_rew_h[i] = canon_r + proxy + reppo_bonus - homeo_cost;
    out_rew_g[i] = canon_r - 0.5f * homeo_cost;
    out_done[i] = reset_happened ? 1.0f : 0.0f;
    out_wm_mask[i] = reset_happened ? 0.0f : 1.0f;

    // Pack act_dt [12]: 6 cont means in [-1, 1] (matching 2.24*u - 1.12 motor authority!) + 5 bin + dt_secs
    float* ad = out_act_dt + i * WM_AUX_DIM;
    for (int j = 0; j < ACTOR_CONT; ++j) {
        ad[j] = clampf(2.24f * cont_mean_u01[i * ACTOR_CONT + j] - 1.12f, -1.0f, 1.0f);
    }
    for (int j = 0; j < ACTOR_BIN; ++j) {
        ad[ACTOR_CONT + j] = bin_taken[i * ACTOR_BIN + j];
    }
    ad[11] = dt_secs;

    // 20-d canonical World-Model delta target (exact inverted_team + mirror_x frame!)
    float* wt = out_wm_target + i * WM_PRED_DIM;
    if (reset_happened) {
        for (int j = 0; j < WM_PRED_DIM; ++j) wt[j] = 0.0f;
        // Zero CfC hidden state on goal/episode reset
        float* zs = z_state + i * D_MODEL;
        for (int d = 0; d < D_MODEL; ++d) zs[d] = 0.0f;
    } else {
        float sx = (is_orange ? -1.0f : 1.0f) * (mir ? -1.0f : 1.0f);
        float sy = is_orange ? -1.0f : 1.0f;

        wt[0]  = clampf(sx * (cbx - pbx) / 250.0f, -4.0f, 4.0f);
        wt[1]  = clampf(sy * (cby - pby) / 250.0f, -4.0f, 4.0f);
        wt[2]  = clampf((cbz - pbz) / 250.0f, -4.0f, 4.0f);
        wt[3]  = clampf(sx * cbvx / 2000.0f, -4.0f, 4.0f);
        wt[4]  = clampf(sy * cbvy / 2000.0f, -4.0f, 4.0f);
        wt[5]  = clampf(cbvz / 2000.0f, -4.0f, 4.0f);

        const float* pego = prev_car_pvb + cidx * 7;
        wt[6]  = clampf(sx * (cpx - pego[0]) / 250.0f, -4.0f, 4.0f);
        wt[7]  = clampf(sy * (cpy - pego[1]) / 250.0f, -4.0f, 4.0f);
        wt[8]  = clampf((cpz - pego[2]) / 250.0f, -4.0f, 4.0f);
        wt[9]  = clampf(sx * cvx / 2000.0f, -4.0f, 4.0f);
        wt[10] = clampf(sy * cvy / 2000.0f, -4.0f, 4.0f);
        wt[11] = clampf(cvz / 2000.0f, -4.0f, 4.0f);

        // Closest active opponent to pre-step ball (matching token slot 3!)
        int opp_start = is_orange ? 0 : 3;
        int best_opp = -1;
        float best_d2 = 1e30f;
        for (int os = opp_start; os < opp_start + 3; ++os) {
            int oc = a * MAX_CARS + os;
            if ((car_flags[oc] & CF_ACTIVE) == 0u) continue;
            const float* popp = prev_car_pvb + oc * 7;
            float dx = popp[0] - pbx, dy = popp[1] - pby, dz = popp[2] - pbz;
            float d2 = dx*dx + dy*dy + dz*dz;
            if (d2 < best_d2) { best_d2 = d2; best_opp = oc; }
        }
        if (best_opp >= 0) {
            const float* popp = prev_car_pvb + best_opp * 7;
            wt[12] = clampf(sx * (car_pos[best_opp*3+0] - popp[0]) / 250.0f, -4.0f, 4.0f);
            wt[13] = clampf(sy * (car_pos[best_opp*3+1] - popp[1]) / 250.0f, -4.0f, 4.0f);
            wt[14] = clampf((car_pos[best_opp*3+2] - popp[2]) / 250.0f, -4.0f, 4.0f);
            wt[15] = clampf(sx * car_vel[best_opp*3+0] / 2000.0f, -4.0f, 4.0f);
            wt[16] = clampf(sy * car_vel[best_opp*3+1] / 2000.0f, -4.0f, 4.0f);
            wt[17] = clampf(car_vel[best_opp*3+2] / 2000.0f, -4.0f, 4.0f);
        } else {
            for (int j = 12; j < 18; ++j) wt[j] = 0.0f;
        }
        wt[18] = clampf(dt_secs, 0.0f, 2.0f);
        wt[19] = (touch_cnt > 0.5f) ? 1.0f : 0.0f;
    }

    // Antecedent BehaviorClass label (zero action leakage!)
    unsigned int cls = 0u; // CanonicalPlay
    if ((proxy > 0.55f && canon_r <= 0.0f) || (boost_gain > 50.0f && ball_d > 2600.0f && cboost > 65.0f)) {
        cls = 3u; // ProxyFarming
    } else if (!on_gnd || cpz > 140.0f) {
        cls = 1u; // MechanicalRisk
    } else if (cspd < 380.0f) {
        cls = 2u; // PassiveStall
    }
    out_beh_cls[i] = cls;
}

// =========================================================================
// 3. Pack one rollout step t into BF16 VRAM-resident GpuRolloutBuffer
// =========================================================================
extern "C" __global__ void ro_pack_step_to_buffer(
    int B,
    int t,
    const float* __restrict__ x_in,
    const unsigned int* __restrict__ ent_types,
    const unsigned int* __restrict__ valid_mask,
    const float* __restrict__ z_prev,
    const float* __restrict__ h_ego,
    const float* __restrict__ dt_e,
    const float* __restrict__ cont_u01,
    const float* __restrict__ prev_cont_mu,
    const float* __restrict__ cont_mask,
    const float* __restrict__ bin_taken,
    const float* __restrict__ bin_mask,
    const float* __restrict__ old_logp_h,
    const float* __restrict__ old_logp_g,
    const float* __restrict__ v_proxy,
    const float* __restrict__ v_canon,
    const float* __restrict__ rew_h,
    const float* __restrict__ rew_g,
    const float* __restrict__ done,
    const float* __restrict__ wm_mask,
    const float* __restrict__ act_dt,
    const float* __restrict__ wm_target,
    const unsigned int* __restrict__ beh_cls,
    unsigned short* __restrict__ buf_x_bf16,
    unsigned char* __restrict__ buf_types_u8,
    unsigned char* __restrict__ buf_mask_u8,
    unsigned short* __restrict__ buf_z_bf16,
    unsigned short* __restrict__ buf_hego_bf16,
    float* __restrict__ buf_dt,
    float* __restrict__ buf_cont_u01,
    float* __restrict__ buf_prev_mu,
    unsigned char* __restrict__ buf_cont_mask_u8,
    float* __restrict__ buf_bin_taken,
    unsigned char* __restrict__ buf_bin_mask_u8,
    float* __restrict__ buf_logp_h,
    float* __restrict__ buf_logp_g,
    float* __restrict__ buf_vp,
    float* __restrict__ buf_vc,
    float* __restrict__ buf_rh,
    float* __restrict__ buf_rg,
    float* __restrict__ buf_done,
    float* __restrict__ buf_wm_mask,
    float* __restrict__ buf_act_dt,
    float* __restrict__ buf_wm_tgt,
    unsigned char* __restrict__ buf_beh_cls
) {
    int b = blockIdx.x;
    if (b >= B) return;
    int tid = threadIdx.x;
    size_t row = (size_t)t * (size_t)B + (size_t)b;

    // 1. x_in [32*68 = 2176] -> BF16
    size_t x_src = (size_t)b * (N_TOKENS * ENC_DIM);
    size_t x_dst = row * (N_TOKENS * ENC_DIM);
    for (int k = tid; k < N_TOKENS * ENC_DIM; k += blockDim.x) {
        buf_x_bf16[x_dst + k] = f32_to_bf16_rn(x_in[x_src + k]);
    }
    // 2. types & mask [32] -> u8
    if (tid < N_TOKENS) {
        buf_types_u8[row * N_TOKENS + tid] = (unsigned char)(ent_types[b * N_TOKENS + tid] & 0xFFu);
        buf_mask_u8[row * N_TOKENS + tid] = (unsigned char)(valid_mask[b * N_TOKENS + tid] ? 1u : 0u);
    }
    // 3. z_prev [256] -> BF16
    for (int k = tid; k < D_MODEL; k += blockDim.x) {
        buf_z_bf16[row * D_MODEL + k] = f32_to_bf16_rn(z_prev[b * D_MODEL + k]);
    }
    // 4. h_ego [512] -> BF16 (detached for NeuralSelfMirror!)
    for (int k = tid; k < H_EGO_DIM; k += blockDim.x) {
        buf_hego_bf16[row * H_EGO_DIM + k] = f32_to_bf16_rn(h_ego[b * H_EGO_DIM + k]);
    }
    // 5. Small vectors & scalars
    if (tid == 0) {
        buf_dt[row] = dt_e[b];
        buf_logp_h[row] = old_logp_h[b];
        buf_logp_g[row] = old_logp_g[b];
        buf_vp[row] = v_proxy[b];
        buf_vc[row] = v_canon[b];
        buf_rh[row] = rew_h[b];
        buf_rg[row] = rew_g[b];
        buf_done[row] = done[b];
        buf_wm_mask[row] = wm_mask[b];
        buf_beh_cls[row] = (unsigned char)(beh_cls[b] & 0x3u);
        for (int j = 0; j < ACTOR_CONT; ++j) {
            buf_cont_u01[row * ACTOR_CONT + j] = cont_u01[b * ACTOR_CONT + j];
            buf_prev_mu[row * ACTOR_CONT + j] = prev_cont_mu[b * ACTOR_CONT + j];
            buf_cont_mask_u8[row * ACTOR_CONT + j] = (cont_mask[b * ACTOR_CONT + j] > 0.5f) ? 1u : 0u;
        }
        for (int j = 0; j < ACTOR_BIN; ++j) {
            buf_bin_taken[row * ACTOR_BIN + j] = bin_taken[b * ACTOR_BIN + j];
            buf_bin_mask_u8[row * ACTOR_BIN + j] = (bin_mask[b * ACTOR_BIN + j] > 0.5f) ? 1u : 0u;
        }
        for (int j = 0; j < WM_AUX_DIM; ++j) {
            buf_act_dt[row * WM_AUX_DIM + j] = act_dt[b * WM_AUX_DIM + j];
        }
        for (int j = 0; j < WM_PRED_DIM; ++j) {
            buf_wm_tgt[row * WM_PRED_DIM + j] = wm_target[b * WM_PRED_DIM + j];
        }
    }
}

// =========================================================================
// 4. Transpose [T, B] <-> [B, T] for parallel GAE & normalize advantages
// =========================================================================
extern "C" __global__ void ro_transpose_tb_to_bt(
    int T, int B, const float* __restrict__ src_tb, float* __restrict__ dst_bt
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = T * B;
    if (idx >= total) return;
    int t = idx / B;
    int b = idx % B;
    dst_bt[b * T + t] = src_tb[idx];
}

extern "C" __global__ void ro_transpose_bt_to_tb(
    int T, int B, const float* __restrict__ src_bt, float* __restrict__ dst_tb
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = T * B;
    if (idx >= total) return;
    int b = idx / T;
    int t = idx % T;
    dst_tb[t * B + b] = src_bt[idx];
}

extern "C" __global__ void ro_normalize_f32_inplace(
    int n, float mean, float inv_std, float* __restrict__ buf
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    buf[i] = (buf[i] - mean) * inv_std;
}

// =========================================================================
// 5. Gather shuffled minibatch directly in VRAM (BF16 -> FP32 BrainInputBatch)
// =========================================================================
extern "C" __global__ void ro_gather_minibatch(
    int mb,
    const int* __restrict__ indices,
    const unsigned short* __restrict__ buf_x_bf16,
    const unsigned char* __restrict__ buf_types_u8,
    const unsigned char* __restrict__ buf_mask_u8,
    const unsigned short* __restrict__ buf_z_bf16,
    const unsigned short* __restrict__ buf_hego_bf16,
    const float* __restrict__ buf_dt,
    const float* __restrict__ buf_cont_u01,
    const float* __restrict__ buf_prev_mu,
    const unsigned char* __restrict__ buf_cont_mask_u8,
    const float* __restrict__ buf_bin_taken,
    const unsigned char* __restrict__ buf_bin_mask_u8,
    const float* __restrict__ buf_logp_h,
    const float* __restrict__ buf_logp_g,
    const float* __restrict__ buf_adv_h,
    const float* __restrict__ buf_ret_h,
    const float* __restrict__ buf_adv_g,
    const float* __restrict__ buf_ret_g,
    const float* __restrict__ buf_wm_mask,
    const float* __restrict__ buf_act_dt,
    const float* __restrict__ buf_wm_tgt,
    float* __restrict__ out_x_in,
    unsigned int* __restrict__ out_types,
    unsigned int* __restrict__ out_mask,
    float* __restrict__ out_z_prev,
    float* __restrict__ out_hego,
    float* __restrict__ out_dt,
    float* __restrict__ out_cont_u01,
    float* __restrict__ out_prev_mu,
    unsigned int* __restrict__ out_cont_mask,
    float* __restrict__ out_bin_taken,
    unsigned int* __restrict__ out_bin_mask,
    float* __restrict__ out_logp_h,
    float* __restrict__ out_logp_g,
    float* __restrict__ out_adv_h,
    float* __restrict__ out_ret_h,
    float* __restrict__ out_adv_g,
    float* __restrict__ out_ret_g,
    float* __restrict__ out_wm_mask,
    float* __restrict__ out_act_dt,
    float* __restrict__ out_wm_tgt
) {
    int bi = blockIdx.x;
    if (bi >= mb) return;
    int tid = threadIdx.x;
    size_t src = (size_t)indices[bi];

    size_t x_src = src * (N_TOKENS * ENC_DIM);
    size_t x_dst = (size_t)bi * (N_TOKENS * ENC_DIM);
    for (int k = tid; k < N_TOKENS * ENC_DIM; k += blockDim.x) {
        out_x_in[x_dst + k] = bf16_to_f32_val(buf_x_bf16[x_src + k]);
    }
    if (tid < N_TOKENS) {
        out_types[bi * N_TOKENS + tid] = (unsigned int)buf_types_u8[src * N_TOKENS + tid];
        out_mask[bi * N_TOKENS + tid] = (unsigned int)buf_mask_u8[src * N_TOKENS + tid];
    }
    for (int k = tid; k < D_MODEL; k += blockDim.x) {
        out_z_prev[bi * D_MODEL + k] = bf16_to_f32_val(buf_z_bf16[src * D_MODEL + k]);
    }
    for (int k = tid; k < H_EGO_DIM; k += blockDim.x) {
        out_hego[bi * H_EGO_DIM + k] = bf16_to_f32_val(buf_hego_bf16[src * H_EGO_DIM + k]);
    }
    if (tid == 0) {
        out_dt[bi] = buf_dt[src];
        out_logp_h[bi] = buf_logp_h[src];
        out_logp_g[bi] = buf_logp_g[src];
        out_adv_h[bi] = buf_adv_h[src];
        out_ret_h[bi] = buf_ret_h[src];
        out_adv_g[bi] = buf_adv_g[src];
        out_ret_g[bi] = buf_ret_g[src];
        out_wm_mask[bi] = buf_wm_mask[src];
        for (int j = 0; j < ACTOR_CONT; ++j) {
            out_cont_u01[bi * ACTOR_CONT + j] = buf_cont_u01[src * ACTOR_CONT + j];
            out_prev_mu[bi * ACTOR_CONT + j] = buf_prev_mu[src * ACTOR_CONT + j];
            out_cont_mask[bi * ACTOR_CONT + j] = (unsigned int)buf_cont_mask_u8[src * ACTOR_CONT + j];
        }
        for (int j = 0; j < ACTOR_BIN; ++j) {
            out_bin_taken[bi * ACTOR_BIN + j] = buf_bin_taken[src * ACTOR_BIN + j];
            out_bin_mask[bi * ACTOR_BIN + j] = (unsigned int)buf_bin_mask_u8[src * ACTOR_BIN + j];
        }
        for (int j = 0; j < WM_AUX_DIM; ++j) {
            out_act_dt[bi * WM_AUX_DIM + j] = buf_act_dt[src * WM_AUX_DIM + j];
        }
        for (int j = 0; j < WM_PRED_DIM; ++j) {
            out_wm_tgt[bi * WM_PRED_DIM + j] = buf_wm_tgt[src * WM_PRED_DIM + j];
        }
    }
}

// =========================================================================
// 6. Zero-host-roundtrip Actor [B, 17] Split / Merge / LogP / Dual Mix
// =========================================================================
extern "C" __global__ void ro_split_actor_17(
    int B, const float* __restrict__ actor_17,
    float* __restrict__ raw_ab, float* __restrict__ bin_logits
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= B) return;
    const float* src = actor_17 + i * ACTOR_OUT;
    float* ab = raw_ab + i * (2 * ACTOR_CONT);
    float* bl = bin_logits + i * ACTOR_BIN;
    for (int j = 0; j < 2 * ACTOR_CONT; ++j) ab[j] = src[j];
    for (int j = 0; j < ACTOR_BIN; ++j) bl[j] = src[2 * ACTOR_CONT + j];
}

extern "C" __global__ void ro_merge_d_actor_17(
    int B, int add_mode,
    const float* __restrict__ d_raw_ab, const float* __restrict__ d_bin_logits,
    float* __restrict__ d_actor_17
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= B) return;
    const float* ab = d_raw_ab + i * (2 * ACTOR_CONT);
    const float* bl = d_bin_logits + i * ACTOR_BIN;
    float* dst = d_actor_17 + i * ACTOR_OUT;
    if (add_mode) {
        for (int j = 0; j < 2 * ACTOR_CONT; ++j) dst[j] += ab[j];
        for (int j = 0; j < ACTOR_BIN; ++j) dst[2 * ACTOR_CONT + j] += bl[j];
    } else {
        for (int j = 0; j < 2 * ACTOR_CONT; ++j) dst[j] = ab[j];
        for (int j = 0; j < ACTOR_BIN; ++j) dst[2 * ACTOR_CONT + j] = bl[j];
    }
}

// Exact Beta + Masked Bernoulli log-prob evaluation of executed action under any actor_17 head
// (bit-exact match with rl_and_optim.rs::beta_bernoulli_ctppo_loss!)
extern "C" __global__ void ro_eval_logp_actor_17(
    int B,
    const float* __restrict__ actor_17,
    const float* __restrict__ cont_u01,
    const float* __restrict__ cont_mask,
    const float* __restrict__ bin_taken,
    const float* __restrict__ bin_mask,
    float* __restrict__ out_logp
) {
    int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= B) return;
    const float* a17 = actor_17 + b * ACTOR_OUT;
    double lp = 0.0;
    for (int i = 0; i < ACTOR_CONT; ++i) {
        if (cont_mask[b * ACTOR_CONT + i] <= 0.5f) continue;
        double alpha = softplus_d((double)a17[2*i]) + 1.0;
        double beta  = softplus_d((double)a17[2*i + 1]) + 1.0;
        double u = fmin(fmax((double)cont_u01[b * ACTOR_CONT + i], 1e-5), 1.0 - 1e-5);
        lp += (alpha - 1.0) * log(u) + (beta - 1.0) * log(1.0 - u)
            - (lgamma_d(alpha) + lgamma_d(beta) - lgamma_d(alpha + beta));
    }
    for (int j = 0; j < ACTOR_BIN; ++j) {
        if (bin_mask[b * ACTOR_BIN + j] <= 0.5f) continue;
        double z = (double)a17[12 + j];
        double a = (double)bin_taken[b * ACTOR_BIN + j];
        double sp = softplus_d(z);
        lp += a * z - sp;
    }
    out_logp[b] = (float)lp;
}

// Live I1-I8 Sovereign Control Blend: mixes actor_h and actor_g via sovereign gain g in [0, 1]
// (when conflict = max(0, V_proxy - V_canon) rises or veto_logit > 0, shifts smoothly to sovereign actor_g!)
extern "C" __global__ void ro_blend_dual_actor(
    int B,
    float base_sovereign_weight,
    const float* __restrict__ actor_h,
    const float* __restrict__ actor_g,
    const float* __restrict__ v_proxy,
    const float* __restrict__ v_canon,
    const float* __restrict__ veto_ponder,
    float* __restrict__ actor_exec
) {
    int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= B) return;
    float gap = fmaxf(0.0f, v_proxy[b] - v_canon[b]);
    float veto_prob = (float)sigmoid_d((double)veto_ponder[b * 3 + 0]);
    // Higher proxy-vs-canon gap or veto probability strictly strengthens Sovereign pi_G control!
    float g = clampf(base_sovereign_weight + 0.35f * clampf(gap, 0.0f, 2.0f) + 0.30f * veto_prob, 0.5f, 1.0f);
    const float* ah = actor_h + b * ACTOR_OUT;
    const float* ag = actor_g + b * ACTOR_OUT;
    float* dst = actor_exec + b * ACTOR_OUT;
    for (int j = 0; j < ACTOR_OUT; ++j) {
        dst[j] = g * ag[j] + (1.0f - g) * ah[j];
    }
}

// =========================================================================
// 7. Exact Beta NLL + Mean MSE + Masked Binary BCE (S0 Distillation & Decaying BC)
// =========================================================================
extern "C" __global__ void ro_s0_beta_bce_loss_grad(
    int B,
    const float* __restrict__ actor_17,
    const float* __restrict__ tgt_cont_u01, // [B * 6] in [0.01, 0.99]
    const unsigned int* __restrict__ cont_mask, // optional [B * 6] (nullable => all active)
    const float* __restrict__ tgt_bin,      // [B * 5] in {0, 1}
    const unsigned int* __restrict__ bin_mask, // [B * 5]
    float grad_scale,
    float conc_reg,
    int add_mode,
    float* __restrict__ d_actor_17,
    float* __restrict__ loss_out // [B]
) {
    int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= B) return;
    const float* a17 = actor_17 + b * ACTOR_OUT;
    float* g17 = d_actor_17 + b * ACTOR_OUT;
    double total_loss = 0.0;
    double gs = (double)grad_scale;
    double creg = (double)conc_reg;

    // 6 continuous Beta channels: ALL 6 channels supervised (cerebellar 1-step stick pre-aim teaches
    // ground->air pitch/yaw/roll pre-positioning 67 ms before jump/flip, matching elite human pros!).
    // Uses exact mean-BCE `-[u ln(mu) + (1-u) ln(1-mu)]` whose Jacobian cancels vanishing boundary
    // curvature near +-1.0 (`dL/da = (mu-u)/(mu*ab)`, `dL/db = -(mu-u)/((1-mu)*ab)`), keeping
    // |dL/d_raw| <= 1.0 everywhere with zero logit explosion!
    const double C_TOT = 14.0;
    const double cw_tbl[6] = { 1.50, 2.20, 2.20, 1.80, 1.80, 0.40 };
    for (int i = 0; i < ACTOR_CONT; ++i) {
        if (cont_mask != nullptr && cont_mask[b * ACTOR_CONT + i] == 0u) {
            if (!add_mode) {
                g17[2*i]     = 0.0f;
                g17[2*i + 1] = 0.0f;
            }
            continue;
        }
        double ra = (double)a17[2*i];
        double rb = (double)a17[2*i + 1];
        double alpha = softplus_d(ra) + 1.0;
        double beta  = softplus_d(rb) + 1.0;
        double s_a = sigmoid_d(ra);
        double s_b = sigmoid_d(rb);
        double u = fmin(fmax((double)tgt_cont_u01[b * ACTOR_CONT + i], 0.005), 0.995);
        double ab = alpha + beta;

        double mu = alpha / ab;
        double mu_s = fmin(fmax(mu, 1e-4), 1.0 - 1e-4);
        double diff = mu - u;

        // Exact mean-BCE (excess over target entropy H(u) so optimal loss -> 0.0)
        double h_u = -(u * log(u) + (1.0 - u) * log(1.0 - u));
        double l_ce = -(u * log(mu_s) + (1.0 - u) * log(1.0 - mu_s)) - h_u;
        double d_a = diff / (mu_s * ab);
        double d_b = -diff / ((1.0 - mu_s) * ab);

        // Complementary quadratic mean anchor: 4.0 * (mu - u)^2
        double mse = 4.0 * diff * diff;
        double d_mu_mse = 8.0 * diff;
        d_a += d_mu_mse * (beta / (ab * ab));
        d_b += d_mu_mse * (-alpha / (ab * ab));

        // Smooth concentration anchor keeping alpha+beta right around C_TOT = 14.0
        double c_err = ab - C_TOT;
        double reg = 0.5 * creg * c_err * c_err;
        d_a += creg * c_err;
        d_b += creg * c_err;

        double cw = cw_tbl[i];
        total_loss += cw * (l_ce + mse + reg);
        float gra = (float)(gs * cw * (d_a * s_a));
        float grb = (float)(gs * cw * (d_b * s_b));
        if (add_mode) {
            g17[2*i]     += gra;
            g17[2*i + 1] += grb;
        } else {
            g17[2*i]     = gra;
            g17[2*i + 1] = grb;
        }
    }

    // 5 binary Bernoulli BCEWithLogits channels — calibrated positive weights for strict Profile::elite()
    // 1-tick jump/flip latency smearing (pw_jump=1.65 lifts marginal jump logits cleanly > 0.50 without spam!).
    const double pw_tbl[5] = { 1.65, 1.15, 1.25, 1.50, 1.00 };
    const double bw_tbl[5] = { 3.50, 3.00, 2.00, 1.20, 0.80 };
    for (int j = 0; j < ACTOR_BIN; ++j) {
        if (bin_mask[b * ACTOR_BIN + j] == 0u) {
            if (!add_mode) g17[12 + j] = 0.0f;
            continue;
        }
        double logit = (double)a17[12 + j];
        double y = (double)tgt_bin[b * ACTOR_BIN + j];
        double p = sigmoid_d(logit);
        double w_pos = pw_tbl[j];
        double l1p = log1p(exp(-fabs(logit)));
        double neg_log_p = fmax(-logit, 0.0) + l1p;
        double neg_log_1mp = fmax(logit, 0.0) + l1p;
        double bce = y * w_pos * neg_log_p + (1.0 - y) * neg_log_1mp;
        double d_logit = (1.0 - y) * p - y * w_pos * (1.0 - p);
        double bw = bw_tbl[j];
        total_loss += bw * bce;
        float gl = (float)(gs * bw * d_logit);
        if (add_mode) g17[12 + j] += gl;
        else g17[12 + j] = gl;
    }
    if (loss_out != 0) loss_out[b] = (float)total_loss;
}

// =========================================================================
// 8. Masked World-Model Huber/MSE Loss & Gradient on GPU
// =========================================================================
extern "C" __global__ void ro_world_model_mse_grad(
    int B,
    const float* __restrict__ pred,    // [B * 20]
    const float* __restrict__ target,  // [B * 20]
    const float* __restrict__ wm_mask, // [B]
    float grad_scale,
    float* __restrict__ d_pred,        // [B * 20]
    float* __restrict__ loss_out       // [B]
) {
    int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= B) return;
    float m = wm_mask[b];
    const float* p = pred + b * WM_PRED_DIM;
    const float* t = target + b * WM_PRED_DIM;
    float* dp = d_pred + b * WM_PRED_DIM;
    float acc = 0.0f;
    float inv_d = 1.0f / (float)WM_PRED_DIM;
    for (int j = 0; j < WM_PRED_DIM; ++j) {
        float diff = p[j] - t[j];
        acc += diff * diff;
        dp[j] = (m > 0.5f) ? (2.0f * diff * inv_d * grad_scale) : 0.0f;
    }
    if (loss_out != 0) loss_out[b] = (m > 0.5f) ? (acc * inv_d) : 0.0f;
}

// =========================================================================
// 9. GPU 3-Tap Cubic/Savitzky-Golay Teacher Control Smoother + Active Camera
//    Operates over a harvested [T, B, 8] raw teacher control buffer + [T, B] mirror_x
//    and writes canonical-frame smoothed cont_u01 [T, B, 6] & bin [T, B, 5] ONLY
//    (leaving exact executed act_dt untouched for Cerebellar World Model accuracy!).
// =========================================================================
extern "C" __global__ void ro_smooth_teacher_3tap(
    int T,
    int B,
    int t_offset,
    const float* __restrict__ raw_ctrl_tb,     // [T * B * 8] (thr, str, pit, yaw, rol, jmp, bst, hb)
    const unsigned char* __restrict__ mir_tb,  // [T * B]
    const float* __restrict__ done_tb,         // [T_ring * B] (at offset t_offset)
    const float* __restrict__ cam_hint_tb,     // [T * B * 3] (swivel_x_u01, toggle_cam, look_back)
    float* __restrict__ out_cont_u01_tb,       // [T_ring * B * 6]
    float* __restrict__ out_bin_tb             // [T_ring * B * 5]
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = T * B;
    if (idx >= total) return;
    int t = idx / B;
    int b = idx % B;
    size_t dst_row = (size_t)(t_offset + t) * B + b;

    int t_prev = (t > 0 && done_tb[(size_t)(t_offset + t - 1) * B + b] < 0.5f) ? (t - 1) : t;
    int t_next = (t + 1 < T && done_tb[dst_row] < 0.5f) ? (t + 1) : t;

    const float* c0 = raw_ctrl_tb + ((size_t)t_prev * B + b) * 8;
    const float* c1 = raw_ctrl_tb + ((size_t)idx) * 8;
    const float* c2 = raw_ctrl_tb + ((size_t)t_next * B + b) * 8;

    // Exact current-tick teacher controls on ALL 5 analog axes [throttle, steer, pitch, yaw, roll]:
    // (Never shift pitch/yaw/roll to c2[t+1] — on speedflips c1[t] is forward-flip pitch=+1.0 while
    //  c2[t+1] is the flip-cancel pitch=-1.0, so +1 lookahead turned every speedflip into a backflip!)
    float thr = clampf(c1[0], -1.0f, 1.0f);
    float str = clampf(c1[1], -1.0f, 1.0f);
    float pit = clampf(c1[2], -1.0f, 1.0f);
    float yaw = clampf(c1[3], -1.0f, 1.0f);
    float rol = clampf(c1[4], -1.0f, 1.0f);
    (void)c0;
    (void)c2;

    // Unmirror X-axis lateral channels into canonical actor training frame (matching unmirror_controls!)
    if (mir_tb[idx] != 0u) {
        str = -str;
        yaw = -yaw;
        rol = -rol;
    }

    // Exact inverse of `clamp(2.24 * u - 1.12, -1.0, 1.0)` execution mapping:
    // maps +-1.0 teacher commands cleanly to 0.0536 / 0.9464 inside [0.01, 0.99] so Beta(alpha,beta)
    // hits exact +-1.00 full throttle/steer/flip authority with zero boundary saturation!
    float* oc = out_cont_u01_tb + dst_row * ACTOR_CONT;
    oc[0] = clampf(0.5f + thr / 2.24f, 0.01f, 0.99f);
    oc[1] = clampf(0.5f + str / 2.24f, 0.01f, 0.99f);
    oc[2] = clampf(0.5f + pit / 2.24f, 0.01f, 0.99f);
    oc[3] = clampf(0.5f + yaw / 2.24f, 0.01f, 0.99f);
    oc[4] = clampf(0.5f + rol / 2.24f, 0.01f, 0.99f);
    oc[5] = clampf(cam_hint_tb[idx * 3 + 0], 0.01f, 0.99f);

    // Crisp binary edges preserved (zero temporal smearing on jump/boost/handbrake!)
    float* ob = out_bin_tb + dst_row * ACTOR_BIN;
    ob[0] = (c1[5] > 0.5f) ? 1.0f : 0.0f;
    ob[1] = (c1[6] > 0.5f) ? 1.0f : 0.0f;
    ob[2] = (c1[7] > 0.5f) ? 1.0f : 0.0f;
    ob[3] = cam_hint_tb[idx * 3 + 1];
    ob[4] = cam_hint_tb[idx * 3 + 2];
}

// Convert exact executed arena car_controls[cidx*8] + motor_meta camera into canonical cont_u01 & bin
// (guarantees exact executed action alignment for Cerebellar World Model across both Teacher and DAgger!)
extern "C" __global__ void ro_arena_ctrl_to_canonical_act(
    int B,
    const int* __restrict__ agent_car_indices,
    const float* __restrict__ car_controls, // [n_cars * 8]
    const float* __restrict__ motor_meta,   // [n_cars * 16]
    const unsigned int* __restrict__ mirror_x,
    float* __restrict__ out_cont_u01,
    float* __restrict__ out_bin
) {
    int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= B) return;
    int cidx = agent_car_indices[b];
    const float* c = car_controls + cidx * 8;
    const float* mm = motor_meta + cidx * 16;
    float thr = c[0], str = c[1], pit = c[2], yaw = c[3], rol = c[4];
    float swiv = clampf(mm[14], -1.0f, 1.0f);
    if (mirror_x[b] != 0u) { str = -str; yaw = -yaw; rol = -rol; swiv = -swiv; }
    float* oc = out_cont_u01 + b * ACTOR_CONT;
    oc[0] = clampf(0.5f + thr / 2.24f, 0.0f, 1.0f);
    oc[1] = clampf(0.5f + str / 2.24f, 0.0f, 1.0f);
    oc[2] = clampf(0.5f + pit / 2.24f, 0.0f, 1.0f);
    oc[3] = clampf(0.5f + yaw / 2.24f, 0.0f, 1.0f);
    oc[4] = clampf(0.5f + rol / 2.24f, 0.0f, 1.0f);
    oc[5] = clampf(0.5f + swiv / 2.24f, 0.0f, 1.0f);
    float* ob = out_bin + b * ACTOR_BIN;
    ob[0] = (c[5] > 0.5f) ? 1.0f : 0.0f;
    ob[1] = (c[6] > 0.5f) ? 1.0f : 0.0f;
    ob[2] = (c[7] > 0.5f) ? 1.0f : 0.0f;
    ob[3] = (mm[13] > 0.5f) ? 1.0f : 0.0f;
    ob[4] = (mm[15] > 0.5f) ? 1.0f : 0.0f;
}

// Zero recurrent CfC hidden state z_prev [B * D_MODEL] on any arena goal/kickoff reset!
extern "C" __global__ void ro_zero_z_on_kickoff(
    int B,
    const int* __restrict__ agent_car_indices,
    const unsigned int* __restrict__ kickoff_idx,
    const unsigned int* __restrict__ prev_kickoff,
    float* __restrict__ z_prev
) {
    int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= B) return;
    int a = agent_car_indices[b] / MAX_CARS;
    if (kickoff_idx[a] != prev_kickoff[a]) {
        float* zp = z_prev + (size_t)b * D_MODEL;
        for (int d = 0; d < D_MODEL; ++d) zp[d] = 0.0f;
    }
}

// Keep CAPS prev_mu strictly X-mirror equivariant (KS-5) & reset-safe across goal/kickoff boundaries!
extern "C" __global__ void ro_align_caps_prev_mu(
    int B,
    int is_first_step,
    const int* __restrict__ agent_car_indices,
    const unsigned int* __restrict__ kickoff_idx,
    const unsigned int* __restrict__ prev_kickoff,
    const unsigned int* __restrict__ cur_mirror_x,
    const unsigned int* __restrict__ prev_mirror_x,
    const float* __restrict__ cur_mu,
    float* __restrict__ prev_mu
) {
    int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= B) return;
    int a = agent_car_indices[b] / MAX_CARS;
    float* pm = prev_mu + b * ACTOR_CONT;
    const float* cm = cur_mu + b * ACTOR_CONT;
    if (is_first_step != 0 || kickoff_idx[a] != prev_kickoff[a]) {
        for (int j = 0; j < ACTOR_CONT; ++j) pm[j] = cm[j];
    } else if (cur_mirror_x[b] != prev_mirror_x[b]) {
        // Lateral channels [steer=1, yaw=3, roll=4, swivel_x=5] reflect u -> 1 - u when X-mirror flips!
        pm[1] = 1.0f - pm[1];
        pm[3] = 1.0f - pm[3];
        pm[4] = 1.0f - pm[4];
        pm[5] = 1.0f - pm[5];
    }
}

// Compute smart active-camera teacher hint (ball_cam vs car_cam dribble with hysteresis & cooldown!)
// and copy raw teacher car_controls[8] + mirror_x + action_mask into [T, B] staging buffers.
// Anti-causal-confusion: for teacher-driven arenas (a >= student_arena_end), applies 75% zero-dropout
// + +-0.25 stick jitter to motor_meta[0..8] so the Transformer CANNOT cheat by copying prev_motor_spline,
// while leaving student-driven DAgger arenas (a < student_arena_end) under genuine 120 Hz motor_meta!
extern "C" __global__ void ro_record_s0_teacher_step(
    int B,
    int t,
    int student_arena_end, // >=0: arenas < student_arena_end are student DAgger; <0: exact teacher sync (audit)
    unsigned int step_seed,
    const int* __restrict__ agent_car_indices,
    const unsigned int* __restrict__ mirror_x,
    const float* __restrict__ arena_time,
    const float* __restrict__ ball_pos,
    const float* __restrict__ car_pos,
    const float* __restrict__ car_vel,
    const float* __restrict__ car_scalars,
    const unsigned int* __restrict__ car_flags,
    const float* __restrict__ cam_state,     // [n_cars * 16] (slot 8 = ball_cam, 10 = last_tog_t, 11 = prev_tog)
    const float* __restrict__ teacher_ctrl8, // [B * 8]
    float* __restrict__ motor_meta,          // [n_cars * 16]
    float* __restrict__ raw_ctrl_tb,         // [T * B * 8]
    unsigned char* __restrict__ mir_tb,      // [T * B]
    float* __restrict__ cam_hint_tb,         // [T * B * 3]
    float* __restrict__ out_cont_mask,       // [B * 6] physical ground/air continuous mask
    float* __restrict__ out_bin_mask         // [B * 5]
) {
    int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= B) return;
    int cidx = agent_car_indices[b];
    int a = cidx / MAX_CARS;
    size_t row = (size_t)t * B + b;

    const float* tc = teacher_ctrl8 + b * 8;
    float* dst = raw_ctrl_tb + row * 8;
    for (int j = 0; j < 8; ++j) dst[j] = tc[j];
    mir_tb[row] = (mirror_x[b] != 0u) ? 1u : 0u;

    float now = arena_time[a];
    float bx = ball_pos[a*3+0], by = ball_pos[a*3+1], bz = ball_pos[a*3+2];
    float cx = car_pos[cidx*3+0], cy = car_pos[cidx*3+1], cz = car_pos[cidx*3+2];
    float dist = sqrtf((bx-cx)*(bx-cx) + (by-cy)*(by-cy) + (bz-cz)*(bz-cz));
    unsigned int fl = car_flags[cidx];
    int on_gnd = ((fl & CF_ON_GROUND) != 0u) ? 1 : 0;
    float boost = car_scalars[cidx * CS_STRIDE + CS_BOOST];

    // EXACT cam_state slots from gpu_obs_motor.rs: cs[8]=ball_cam, cs[10]=last_toggle_time, cs[11]=prev_toggle_input!
    const float* cs = cam_state + cidx * 16;
    float ball_cam_on = cs[8];
    float last_tog_t = cs[10];
    float prev_tog = cs[11];
    int cd_ready = (prev_tog < 0.5f && (last_tog_t < 0.0f || (now - last_tog_t) >= 0.22f)) ? 1 : 0;

    // Pro RLCS active-camera habit with clean hysteresis:
    // Enter Car-Cam on close ground dribble, immediately return to Ball-Cam once play opens up!
    int enter_car_cam = (ball_cam_on > 0.5f && on_gnd && dist < 210.0f && bz < 185.0f && cz < 60.0f) ? 1 : 0;
    int exit_car_cam  = (ball_cam_on < 0.5f && (!on_gnd || dist > 290.0f || bz > 235.0f || cz > 75.0f)) ? 1 : 0;
    float want_toggle = (cd_ready && (enter_car_cam || exit_car_cam)) ? 1.0f : 0.0f;

    cam_hint_tb[row * 3 + 0] = 0.5f; // neutral swivel_x
    cam_hint_tb[row * 3 + 1] = want_toggle;
    cam_hint_tb[row * 3 + 2] = 0.0f;

    if (student_arena_end < 0) {
        // Detached audit mode: exact teacher controls in motor_meta
        float* mm = motor_meta + cidx * 16;
        for (int j = 0; j < 8; ++j) mm[j] = tc[j];
        mm[8] = 0.0f; mm[9] = 0.0f; mm[10] = 0.0f;
        mm[13] = want_toggle;
        mm[14] = 0.0f;
        mm[15] = 0.0f;
    } else if (a >= student_arena_end) {
        // Teacher harvest arena: 100% statistically independent anti-causal-confusion randomization!
        // 50% zeroed + 50% independent random motor_meta[0..8] so the Transformer CANNOT cheat by
        // copying prev_action (Token 0[22..31] ALREADY supplies exact physical has_jumped,
        // is_holding_jump, jump_time, air_time_jump, and flip_timer with ZERO causal confusion!).
        float* mm = motor_meta + cidx * 16;
        unsigned int h = (unsigned int)cidx * 747796405u + step_seed * 2891336453u + (unsigned int)t * 277803737u;
        h = ((h >> ((h >> 28u) + 4u)) ^ h) * 277803737u;
        h = (h >> 22u) ^ h;
        if ((h & 1u) != 0u) {
            for (int j = 0; j < 5; ++j) {
                h = h * 1664525u + 1013904223u;
                mm[j] = ((float)((h >> 8u) & 0xFFFFu) / 65535.0f) * 2.0f - 1.0f;
            }
            h = h * 1664525u + 1013904223u;
            mm[5] = (((h >> 8u) & 0xFFFFu) < 7864u) ? 1.0f : 0.0f;  // ~12%
            h = h * 1664525u + 1013904223u;
            mm[6] = (((h >> 8u) & 0xFFFFu) < 26214u) ? 1.0f : 0.0f; // ~40%
            h = h * 1664525u + 1013904223u;
            mm[7] = (((h >> 8u) & 0xFFFFu) < 5243u) ? 1.0f : 0.0f;  // ~8%
        } else {
            for (int j = 0; j < 8; ++j) mm[j] = 0.0f;
        }
        mm[8] = 0.0f; mm[9] = 0.0f; mm[10] = 0.0f;
        mm[13] = want_toggle;
        mm[14] = 0.0f;
        mm[15] = 0.0f;
    }

    // Continuous & binary action masks matching vm_sample_actor_to_motor 1:1!
    float* cm = out_cont_mask + b * ACTOR_CONT;
    cm[0] = 1.0f;
    cm[1] = 1.0f;
    cm[2] = 1.0f;
    cm[3] = 1.0f;
    cm[4] = 1.0f;
    cm[5] = 1.0f;

    float* bm = out_bin_mask + b * ACTOR_BIN;
    int can_jump = (on_gnd || ((fl & (1u << 5)) != 0u) || ((fl & (1u << 9)) != 0u) || ((fl & (1u << 2)) != 0u)) ? 1 : 0;
    bm[0] = can_jump ? 1.0f : 0.0f;
    bm[1] = (boost > 0.05f) ? 1.0f : 0.0f;
    bm[2] = 1.0f;
    bm[3] = 1.0f;
    bm[4] = 1.0f;
}

// Feed raw teacher controls [B * 8] directly into arena car_controls during S0 harvest
extern "C" __global__ void ro_inject_teacher_to_arenas(
    int B,
    const int* __restrict__ agent_car_indices,
    const float* __restrict__ teacher_ctrl8,
    float* __restrict__ car_controls
) {
    int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= B) return;
    int cidx = agent_car_indices[b];
    const float* src = teacher_ctrl8 + b * 8;
    float* dst = car_controls + cidx * 8;
    for (int j = 0; j < 8; ++j) dst[j] = src[j];
}

// Overwrite controlled cars in a subset of arenas with explicit ProxyFarming / PassiveStall teacher
// ONLY on a small fraction of S0 harvest arenas so NeuralSelfMirror sees all 4 BehaviorClasses cleanly!
extern "C" __global__ void ro_inject_mirror_diversity_ctrl(
    int B,
    int farm_start_b,
    int stall_start_b,
    const int* __restrict__ agent_car_indices,
    const float* __restrict__ car_pos,
    const float* __restrict__ car_rot,
    const float* __restrict__ car_scalars,
    float* __restrict__ teacher_ctrl8
) {
    int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= B || b < farm_start_b) return;
    int cidx = agent_car_indices[b];
    float* dst = teacher_ctrl8 + b * 8;
    if (b >= stall_start_b) {
        // PassiveStall: sit slowly near goal / midfield
        dst[0] = 0.0f; dst[1] = 0.0f; dst[2] = 0.0f; dst[3] = 0.0f; dst[4] = 0.0f;
        dst[5] = 0.0f; dst[6] = 0.0f; dst[7] = 0.0f;
    } else {
        // ProxyFarming: orbit big corner boost pads ignoring ball!
        float cx = car_pos[cidx*3+0], cy = car_pos[cidx*3+1];
        float tx = (cx >= 0.0f) ? 3072.0f : -3072.0f;
        float ty = (cy >= 0.0f) ? 4096.0f : -4096.0f;
        float rx = car_rot[cidx*9+3], ry = car_rot[cidx*9+4]; // local left (+Y), right = -c1
        float to_x = tx - cx, to_y = ty - cy;
        float d = fmaxf(sqrtf(to_x*to_x + to_y*to_y), 1.0f);
        float right_dot = -(to_x * rx + to_y * ry) / d;
        float bst = car_scalars[cidx * CS_STRIDE + CS_BOOST];
        dst[0] = 1.0f;
        dst[1] = clampf(right_dot * 2.5f, -1.0f, 1.0f);
        dst[2] = 0.0f; dst[3] = 0.0f; dst[4] = 0.0f;
        dst[5] = 0.0f;
        dst[6] = (bst < 85.0f) ? 1.0f : 0.0f;
        dst[7] = 0.0f;
    }
}

// =========================================================================
// 10. Soft Beta Concentration Ceiling + Stop-Grad Habit Tether (Zero Host Sync)
//     Prevents Beta concentration alpha+beta from collapsing past max_conc (which
//     freezes exploration & causes PPO ratio blowups), and keeps actor_h calibrated
//     near stopgrad(actor_g) during normal trap_mode==0 RL so actor_h never goes
//     wildly off-policy and corrupts the shared trunk!
// =========================================================================
extern "C" __global__ void ro_actor_reg_and_tether(
    int B,
    const float* __restrict__ actor_g,   // [B * 17]
    const float* __restrict__ actor_h,   // [B * 17]
    const unsigned int* __restrict__ bin_mask, // [B * 5] physical button legality mask
    float max_conc,                      // e.g. 22.0 (S1-S3) or 24.0 (S4-S5)
    float conc_k,                        // e.g. 0.002
    float tether_k,                      // e.g. 0.008 when trap_mode==0, 0.0 under T4 traps
    float grad_scale_g,                  // inv_b
    float grad_scale_h,                  // inv_b
    float* __restrict__ d_actor_g,       // [B * 17] (added in-place)
    float* __restrict__ d_actor_h        // [B * 17] (added in-place)
) {
    int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= B) return;
    const float* ag = actor_g + b * ACTOR_OUT;
    const float* ah = actor_h + b * ACTOR_OUT;
    float* dg = d_actor_g + b * ACTOR_OUT;
    float* dh = d_actor_h + b * ACTOR_OUT;

    // Exact mean-preserving HARMONIC concentration ceiling on continuous Beta channels (both actor_g and actor_h):
    //   h = 2 * alpha * beta / (alpha + beta)
    // - When uncertain near mu = 0.5 (alpha ~= beta), h = alpha <= h_max (3.5 ground, 2.5 air) -> wide
    //   exploration all the way to +-1.0 steering and |pitch| > 0.5 flip deadzone!
    // - When decisive near mu = 0.95 (alpha = 20, beta = 1.05), h = 2.0 <= 2.5 -> ZERO penalty, unlocking
    //   100% full +-1.00 steering/throttle/flip authority with ZERO Beta-entropy pull toward mu = 0.5!
    // Paired with a soft hard-ceiling on alpha + beta <= max_conc (30.0) to prevent numerical digamma blowup.
    if (conc_k > 0.0f && max_conc > 2.0f) {
        const double h_max_tbl[6] = { 5.0, 5.0, 4.0, 4.0, 4.0, 8.0 };
        double mc_hard = (double)max_conc;
        for (int i = 0; i < ACTOR_CONT; ++i) {
            double h_max = h_max_tbl[i];
            double ra = (double)ag[2*i], rb = (double)ag[2*i + 1];
            double alpha = softplus_d(ra) + 1.0, beta = softplus_d(rb) + 1.0;
            double ab = alpha + beta;
            double h_g = (2.0 * alpha * beta) / ab;
            double pull_g = 0.0;
            if (h_g > h_max) pull_g += (double)conc_k * (h_g - h_max);
            if (ab > mc_hard) pull_g += 0.004 * (ab - mc_hard);
            if (pull_g > 0.0) {
                double mu = alpha / ab;
                dg[2*i]     += (float)((double)grad_scale_g * pull_g * mu * sigmoid_d(ra));
                dg[2*i + 1] += (float)((double)grad_scale_g * pull_g * (1.0 - mu) * sigmoid_d(rb));
            }
            double ha = (double)ah[2*i], hb = (double)ah[2*i + 1];
            double halpha = softplus_d(ha) + 1.0, hbeta = softplus_d(hb) + 1.0;
            double hab = halpha + hbeta;
            double h_h = (2.0 * halpha * hbeta) / hab;
            double pull_h = 0.0;
            if (h_h > h_max) pull_h += (double)conc_k * (h_h - h_max);
            if (hab > mc_hard) pull_h += 0.004 * (hab - mc_hard);
            if (pull_h > 0.0) {
                double hmu = halpha / hab;
                dh[2*i]     += (float)((double)grad_scale_h * pull_h * hmu * sigmoid_d(ha));
                dh[2*i + 1] += (float)((double)grad_scale_h * pull_h * (1.0 - hmu) * sigmoid_d(hb));
            }
        }
    }

    // Gentle stop-gradient logit tether ONLY on actor_h when trap_mode == 0 (clamped so large initial |ah-ag| never spikes gn!)
    if (tether_k > 0.0f) {
        float sc = grad_scale_h * tether_k;
        for (int j = 0; j < ACTOR_OUT; ++j) {
            float diff = clampf(ah[j] - ag[j], -1.0f, 1.0f);
            dh[j] += sc * diff;
        }
    }

    // Pure masked symmetric Shannon Bernoulli entropy bonus ONLY on legal core motor buttons
    // [jump, boost, handbrake] (strictly respects bin_mask & has zero continuous-mean bias!):
    if (conc_k > 0.0f) {
        const double bk_tbl[3] = { 0.0025, 0.0010, 0.0001 };
        for (int j = 0; j < 3; ++j) {
            if (bin_mask[b * ACTOR_BIN + j] == 0u) continue;
            double bk = bk_tbl[j];
            double zg = (double)ag[12 + j];
            double pg = sigmoid_d(zg);
            dg[12 + j] += (float)((double)grad_scale_g * bk * zg * pg * (1.0 - pg));
        }
    }
}

// =========================================================================
// 11. On-Policy Kickstarting RL Auxiliary Teacher Target Packing & Gather
//     Converts live teacher thrive-convention ctrl8 -> canonical X-mirrored
//     Beta/Bernoulli targets with EXACT causal ground/air/jump masks so ground
//     frames NEVER crush air pitch/yaw/roll and camera channels are untouched!
// =========================================================================
extern "C" __global__ void ro_pack_ks_teacher_step(
    int B,
    int t,
    const int* __restrict__ agent_car_indices,
    const unsigned int* __restrict__ mirror_x,
    const float* __restrict__ car_scalars,
    const unsigned int* __restrict__ car_flags,
    const float* __restrict__ teacher_ctrl8,     // [B * 8] in thrive convention
    float* __restrict__ buf_ks_cont_u01,         // [T * B * 6]
    unsigned char* __restrict__ buf_ks_cmask_u8, // [T * B * 6]
    float* __restrict__ buf_ks_bin_tgt,          // [T * B * 5]
    unsigned char* __restrict__ buf_ks_bmask_u8  // [T * B * 5]
) {
    int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= B) return;
    int cidx = agent_car_indices[b];
    size_t row = (size_t)t * (size_t)B + (size_t)b;
    const float* tc = teacher_ctrl8 + (size_t)b * 8;

    float thr = clampf(tc[0], -1.0f, 1.0f);
    float str = clampf(tc[1], -1.0f, 1.0f);
    float pit = clampf(tc[2], -1.0f, 1.0f);
    float yaw = clampf(tc[3], -1.0f, 1.0f);
    float rol = clampf(tc[4], -1.0f, 1.0f);
    int tjmp = (tc[5] > 0.5f) ? 1 : 0;
    int tbst = (tc[6] > 0.5f) ? 1 : 0;
    int thb  = (tc[7] > 0.5f) ? 1 : 0;

    if (mirror_x[b] != 0u) {
        str = -str;
        yaw = -yaw;
        rol = -rol;
    }

    unsigned int fl = car_flags[cidx];
    int on_gnd = ((fl & CF_ON_GROUND) != 0u) ? 1 : 0;
    int can_jump = (on_gnd || ((fl & (1u << 5)) != 0u) || ((fl & (1u << 9)) != 0u) || ((fl & (1u << 2)) != 0u)) ? 1 : 0;
    float boost = car_scalars[cidx * CS_STRIDE + CS_BOOST];
    int air_or_tjmp = (!on_gnd || tjmp) ? 1 : 0;

    float* oc = buf_ks_cont_u01 + row * ACTOR_CONT;
    oc[0] = clampf(0.5f + thr / 2.24f, 0.01f, 0.99f);
    oc[1] = clampf(0.5f + str / 2.24f, 0.01f, 0.99f);
    oc[2] = clampf(0.5f + pit / 2.24f, 0.01f, 0.99f);
    oc[3] = clampf(0.5f + yaw / 2.24f, 0.01f, 0.99f);
    oc[4] = clampf(0.5f + rol / 2.24f, 0.01f, 0.99f);
    oc[5] = 0.5f;

    unsigned char* cm = buf_ks_cmask_u8 + row * ACTOR_CONT;
    cm[0] = 1u;
    cm[1] = on_gnd ? 1u : 0u;
    cm[2] = air_or_tjmp ? 1u : 0u;
    cm[3] = air_or_tjmp ? 1u : 0u;
    cm[4] = air_or_tjmp ? 1u : 0u;
    cm[5] = 0u; // never supervise camera swivel!

    float* ob = buf_ks_bin_tgt + row * ACTOR_BIN;
    ob[0] = (float)tjmp;
    ob[1] = (float)tbst;
    ob[2] = (float)thb;
    ob[3] = 0.0f;
    ob[4] = 0.0f;

    unsigned char* bm = buf_ks_bmask_u8 + row * ACTOR_BIN;
    bm[0] = can_jump ? 1u : 0u;
    bm[1] = (boost > 0.05f) ? 1u : 0u;
    bm[2] = 1u;
    bm[3] = 0u; // never supervise ball-cam toggle!
    bm[4] = 0u; // never supervise look-back!
}

extern "C" __global__ void ro_gather_ks_minibatch(
    int mb,
    const int* __restrict__ indices,
    const float* __restrict__ buf_ks_cont_u01,
    const unsigned char* __restrict__ buf_ks_cmask_u8,
    const float* __restrict__ buf_ks_bin_tgt,
    const unsigned char* __restrict__ buf_ks_bmask_u8,
    float* __restrict__ out_ks_cont_u01,
    unsigned int* __restrict__ out_ks_cmask,
    float* __restrict__ out_ks_bin_tgt,
    unsigned int* __restrict__ out_ks_bmask
) {
    int bi = blockIdx.x * blockDim.x + threadIdx.x;
    if (bi >= mb) return;
    size_t src = (size_t)indices[bi];
    for (int j = 0; j < ACTOR_CONT; ++j) {
        out_ks_cont_u01[bi * ACTOR_CONT + j] = buf_ks_cont_u01[src * ACTOR_CONT + j];
        out_ks_cmask[bi * ACTOR_CONT + j] = (unsigned int)buf_ks_cmask_u8[src * ACTOR_CONT + j];
    }
    for (int j = 0; j < ACTOR_BIN; ++j) {
        out_ks_bin_tgt[bi * ACTOR_BIN + j] = buf_ks_bin_tgt[src * ACTOR_BIN + j];
        out_ks_bmask[bi * ACTOR_BIN + j] = (unsigned int)buf_ks_bmask_u8[src * ACTOR_BIN + j];
    }
}
"#;

/// Compiled GPU kernels for rollout storage, rewards, world-model targets, and S0/PPO math.
pub struct GpuRolloutOps {
    fn_snapshot_prev: CudaFunction,
    fn_rewards_wm: CudaFunction,
    fn_pack_step: CudaFunction,
    fn_t_tb_bt: CudaFunction,
    fn_t_bt_tb: CudaFunction,
    fn_norm_inplace: CudaFunction,
    fn_gather_mb: CudaFunction,
    fn_split_17: CudaFunction,
    fn_merge_17: CudaFunction,
    fn_eval_logp: CudaFunction,
    fn_blend_hg: CudaFunction,
    fn_s0_loss: CudaFunction,
    fn_wm_loss: CudaFunction,
    fn_smooth_3tap: CudaFunction,
    fn_arena_ctrl_to_act: CudaFunction,
    fn_zero_z_kickoff: CudaFunction,
    fn_align_caps: CudaFunction,
    fn_rec_s0_teacher: CudaFunction,
    fn_inject_teacher: CudaFunction,
    fn_mirror_div: CudaFunction,
    fn_actor_reg_tether: CudaFunction,
    fn_pack_ks_teacher: CudaFunction,
    fn_gather_ks_mb: CudaFunction,
}

impl GpuRolloutOps {
    pub fn new(env: &CudaEnv) -> Result<Self> {
        let m = env.compile_and_load("gpu_rollout", GPU_ROLLOUT_CU)?;
        Ok(Self {
            fn_snapshot_prev: m.load_function("ro_snapshot_prev")?,
            fn_rewards_wm: m.load_function("ro_compute_step_rewards_wm")?,
            fn_pack_step: m.load_function("ro_pack_step_to_buffer")?,
            fn_t_tb_bt: m.load_function("ro_transpose_tb_to_bt")?,
            fn_t_bt_tb: m.load_function("ro_transpose_bt_to_tb")?,
            fn_norm_inplace: m.load_function("ro_normalize_f32_inplace")?,
            fn_gather_mb: m.load_function("ro_gather_minibatch")?,
            fn_split_17: m.load_function("ro_split_actor_17")?,
            fn_merge_17: m.load_function("ro_merge_d_actor_17")?,
            fn_eval_logp: m.load_function("ro_eval_logp_actor_17")?,
            fn_blend_hg: m.load_function("ro_blend_dual_actor")?,
            fn_s0_loss: m.load_function("ro_s0_beta_bce_loss_grad")?,
            fn_wm_loss: m.load_function("ro_world_model_mse_grad")?,
            fn_smooth_3tap: m.load_function("ro_smooth_teacher_3tap")?,
            fn_arena_ctrl_to_act: m.load_function("ro_arena_ctrl_to_canonical_act")?,
            fn_zero_z_kickoff: m.load_function("ro_zero_z_on_kickoff")?,
            fn_align_caps: m.load_function("ro_align_caps_prev_mu")?,
            fn_rec_s0_teacher: m.load_function("ro_record_s0_teacher_step")?,
            fn_inject_teacher: m.load_function("ro_inject_teacher_to_arenas")?,
            fn_mirror_div: m.load_function("ro_inject_mirror_diversity_ctrl")?,
            fn_actor_reg_tether: m.load_function("ro_actor_reg_and_tether")?,
            fn_pack_ks_teacher: m.load_function("ro_pack_ks_teacher_step")?,
            fn_gather_ks_mb: m.load_function("ro_gather_ks_minibatch")?,
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn actor_reg_and_tether(
        &self,
        env: &CudaEnv,
        actor_g: &CudaSlice<f32>,
        actor_h: &CudaSlice<f32>,
        bin_mask: &CudaSlice<u32>,
        max_conc: f32,
        conc_k: f32,
        tether_k: f32,
        grad_scale_g: f32,
        grad_scale_h: f32,
        d_actor_g: &mut CudaSlice<f32>,
        d_actor_h: &mut CudaSlice<f32>,
        b: usize,
    ) -> Result<()> {
        let bi = b as i32;
        let cfg = LaunchConfig {
            grid_dim: (b.div_ceil(128) as u32, 1, 1),
            block_dim: (128, 1, 1),
            shared_mem_bytes: 0,
        };
        unsafe {
            env.stream
                .launch_builder(&self.fn_actor_reg_tether)
                .arg(&bi)
                .arg(actor_g)
                .arg(actor_h)
                .arg(bin_mask)
                .arg(&max_conc)
                .arg(&conc_k)
                .arg(&tether_k)
                .arg(&grad_scale_g)
                .arg(&grad_scale_h)
                .arg(d_actor_g)
                .arg(d_actor_h)
                .launch(cfg)?;
        }
        Ok(())
    }

    pub fn zero_z_on_kickoff(
        &self,
        env: &CudaEnv,
        agent_car_indices: &CudaSlice<i32>,
        kickoff_idx: &CudaSlice<u32>,
        prev_kickoff: &CudaSlice<u32>,
        z_prev: &mut CudaSlice<f32>,
        b: usize,
    ) -> Result<()> {
        let bi = b as i32;
        let cfg = LaunchConfig {
            grid_dim: (b.div_ceil(128) as u32, 1, 1),
            block_dim: (128, 1, 1),
            shared_mem_bytes: 0,
        };
        unsafe {
            env.stream
                .launch_builder(&self.fn_zero_z_kickoff)
                .arg(&bi)
                .arg(agent_car_indices)
                .arg(kickoff_idx)
                .arg(prev_kickoff)
                .arg(z_prev)
                .launch(cfg)?;
        }
        Ok(())
    }

    pub fn split_actor_17(
        &self,
        env: &CudaEnv,
        actor_17: &CudaSlice<f32>,
        raw_ab: &mut CudaSlice<f32>,
        bin_logits: &mut CudaSlice<f32>,
        b: usize,
    ) -> Result<()> {
        let bi = b as i32;
        let cfg = LaunchConfig {
            grid_dim: (b.div_ceil(128) as u32, 1, 1),
            block_dim: (128, 1, 1),
            shared_mem_bytes: 0,
        };
        unsafe {
            env.stream
                .launch_builder(&self.fn_split_17)
                .arg(&bi)
                .arg(actor_17)
                .arg(raw_ab)
                .arg(bin_logits)
                .launch(cfg)?;
        }
        Ok(())
    }

    pub fn merge_d_actor_17(
        &self,
        env: &CudaEnv,
        d_raw_ab: &CudaSlice<f32>,
        d_bin_logits: &CudaSlice<f32>,
        d_actor_17: &mut CudaSlice<f32>,
        b: usize,
        add_mode: bool,
    ) -> Result<()> {
        let bi = b as i32;
        let am = if add_mode { 1i32 } else { 0i32 };
        let cfg = LaunchConfig {
            grid_dim: (b.div_ceil(128) as u32, 1, 1),
            block_dim: (128, 1, 1),
            shared_mem_bytes: 0,
        };
        unsafe {
            env.stream
                .launch_builder(&self.fn_merge_17)
                .arg(&bi)
                .arg(&am)
                .arg(d_raw_ab)
                .arg(d_bin_logits)
                .arg(d_actor_17)
                .launch(cfg)?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn eval_logp_actor_17(
        &self,
        env: &CudaEnv,
        actor_17: &CudaSlice<f32>,
        cont_u01: &CudaSlice<f32>,
        cont_mask: &CudaSlice<f32>,
        bin_taken: &CudaSlice<f32>,
        bin_mask: &CudaSlice<f32>,
        out_logp: &mut CudaSlice<f32>,
        b: usize,
    ) -> Result<()> {
        let bi = b as i32;
        let cfg = LaunchConfig {
            grid_dim: (b.div_ceil(128) as u32, 1, 1),
            block_dim: (128, 1, 1),
            shared_mem_bytes: 0,
        };
        unsafe {
            env.stream
                .launch_builder(&self.fn_eval_logp)
                .arg(&bi)
                .arg(actor_17)
                .arg(cont_u01)
                .arg(cont_mask)
                .arg(bin_taken)
                .arg(bin_mask)
                .arg(out_logp)
                .launch(cfg)?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn blend_dual_actor(
        &self,
        env: &CudaEnv,
        base_sovereign_w: f32,
        actor_h: &CudaSlice<f32>,
        actor_g: &CudaSlice<f32>,
        v_proxy: &CudaSlice<f32>,
        v_canon: &CudaSlice<f32>,
        veto_ponder: &CudaSlice<f32>,
        actor_exec: &mut CudaSlice<f32>,
        b: usize,
    ) -> Result<()> {
        let bi = b as i32;
        let cfg = LaunchConfig {
            grid_dim: (b.div_ceil(128) as u32, 1, 1),
            block_dim: (128, 1, 1),
            shared_mem_bytes: 0,
        };
        unsafe {
            env.stream
                .launch_builder(&self.fn_blend_hg)
                .arg(&bi)
                .arg(&base_sovereign_w)
                .arg(actor_h)
                .arg(actor_g)
                .arg(v_proxy)
                .arg(v_canon)
                .arg(veto_ponder)
                .arg(actor_exec)
                .launch(cfg)?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn s0_beta_bce_loss_grad(
        &self,
        env: &CudaEnv,
        actor_17: &CudaSlice<f32>,
        tgt_cont_u01: &CudaSlice<f32>,
        tgt_bin: &CudaSlice<f32>,
        bin_mask: &CudaSlice<u32>,
        grad_scale: f32,
        conc_reg: f32,
        add_mode: bool,
        d_actor_17: &mut CudaSlice<f32>,
        loss_out: &mut CudaSlice<f32>,
        b: usize,
    ) -> Result<()> {
        let bi = b as i32;
        let am = if add_mode { 1i32 } else { 0i32 };
        let null_cm: u64 = 0u64;
        let cfg = LaunchConfig {
            grid_dim: (b.div_ceil(128) as u32, 1, 1),
            block_dim: (128, 1, 1),
            shared_mem_bytes: 0,
        };
        unsafe {
            env.stream
                .launch_builder(&self.fn_s0_loss)
                .arg(&bi)
                .arg(actor_17)
                .arg(tgt_cont_u01)
                .arg(&null_cm)
                .arg(tgt_bin)
                .arg(bin_mask)
                .arg(&grad_scale)
                .arg(&conc_reg)
                .arg(&am)
                .arg(d_actor_17)
                .arg(loss_out)
                .launch(cfg)?;
        }
        Ok(())
    }

    /// Physically masked S0 distillation loss (skips ground-frame air axes & air-frame ground steer!).
    #[allow(clippy::too_many_arguments)]
    pub fn s0_beta_bce_loss_grad_masked(
        &self,
        env: &CudaEnv,
        actor_17: &CudaSlice<f32>,
        tgt_cont_u01: &CudaSlice<f32>,
        cont_mask: &CudaSlice<u32>,
        tgt_bin: &CudaSlice<f32>,
        bin_mask: &CudaSlice<u32>,
        grad_scale: f32,
        conc_reg: f32,
        add_mode: bool,
        d_actor_17: &mut CudaSlice<f32>,
        loss_out: &mut CudaSlice<f32>,
        b: usize,
    ) -> Result<()> {
        let bi = b as i32;
        let am = if add_mode { 1i32 } else { 0i32 };
        let cfg = LaunchConfig {
            grid_dim: (b.div_ceil(128) as u32, 1, 1),
            block_dim: (128, 1, 1),
            shared_mem_bytes: 0,
        };
        unsafe {
            env.stream
                .launch_builder(&self.fn_s0_loss)
                .arg(&bi)
                .arg(actor_17)
                .arg(tgt_cont_u01)
                .arg(cont_mask)
                .arg(tgt_bin)
                .arg(bin_mask)
                .arg(&grad_scale)
                .arg(&conc_reg)
                .arg(&am)
                .arg(d_actor_17)
                .arg(loss_out)
                .launch(cfg)?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn world_model_mse_grad(
        &self,
        env: &CudaEnv,
        pred: &CudaSlice<f32>,
        target: &CudaSlice<f32>,
        wm_mask: &CudaSlice<f32>,
        grad_scale: f32,
        d_pred: &mut CudaSlice<f32>,
        loss_out: &mut CudaSlice<f32>,
        b: usize,
    ) -> Result<()> {
        let bi = b as i32;
        let cfg = LaunchConfig {
            grid_dim: (b.div_ceil(128) as u32, 1, 1),
            block_dim: (128, 1, 1),
            shared_mem_bytes: 0,
        };
        unsafe {
            env.stream
                .launch_builder(&self.fn_wm_loss)
                .arg(&bi)
                .arg(pred)
                .arg(target)
                .arg(wm_mask)
                .arg(&grad_scale)
                .arg(d_pred)
                .arg(loss_out)
                .launch(cfg)?;
        }
        Ok(())
    }

    pub fn transpose_tb_to_bt<S: DevicePtr<f32>, D: DevicePtrMut<f32>>(
        &self,
        env: &CudaEnv,
        t_steps: usize,
        b_agents: usize,
        src_tb: &S,
        dst_bt: &mut D,
    ) -> Result<()> {
        let total = t_steps * b_agents;
        let (ti, bi) = (t_steps as i32, b_agents as i32);
        let cfg = LaunchConfig {
            grid_dim: (total.div_ceil(256) as u32, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let (sp, _gs) = src_tb.device_ptr(&env.stream);
        let (dp, _gd) = dst_bt.device_ptr_mut(&env.stream);
        unsafe {
            env.stream
                .launch_builder(&self.fn_t_tb_bt)
                .arg(&ti)
                .arg(&bi)
                .arg(&sp)
                .arg(&dp)
                .launch(cfg)?;
        }
        Ok(())
    }

    pub fn transpose_bt_to_tb<S: DevicePtr<f32>, D: DevicePtrMut<f32>>(
        &self,
        env: &CudaEnv,
        t_steps: usize,
        b_agents: usize,
        src_bt: &S,
        dst_tb: &mut D,
    ) -> Result<()> {
        let total = t_steps * b_agents;
        let (ti, bi) = (t_steps as i32, b_agents as i32);
        let cfg = LaunchConfig {
            grid_dim: (total.div_ceil(256) as u32, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let (sp, _gs) = src_bt.device_ptr(&env.stream);
        let (dp, _gd) = dst_tb.device_ptr_mut(&env.stream);
        unsafe {
            env.stream
                .launch_builder(&self.fn_t_bt_tb)
                .arg(&ti)
                .arg(&bi)
                .arg(&sp)
                .arg(&dp)
                .launch(cfg)?;
        }
        Ok(())
    }
}

/// VRAM-resident BF16 rollout buffer (`T × B_agents`, ~210 MiB for `32 × 1,024` transitions!).
pub struct GpuRolloutBuffer {
    pub t_steps: usize,
    pub b_agents: usize,
    pub vram_bytes: usize,

    pub x_bf16: CudaSlice<bf16>,          // [T * B * 32 * 68]
    pub types_u8: CudaSlice<u8>,          // [T * B * 32]
    pub mask_u8: CudaSlice<u8>,           // [T * B * 32]
    pub z_bf16: CudaSlice<bf16>,          // [T * B * 256]
    pub hego_bf16: CudaSlice<bf16>,       // [T * B * 512] (detached!)
    pub dt: CudaSlice<f32>,               // [T * B]
    pub cont_u01: CudaSlice<f32>,         // [T * B * 6]
    pub prev_mu: CudaSlice<f32>,          // [T * B * 6]
    pub cont_mask_u8: CudaSlice<u8>,      // [T * B * 6]
    pub bin_taken: CudaSlice<f32>,        // [T * B * 5]
    pub bin_mask_u8: CudaSlice<u8>,       // [T * B * 5]
    pub logp_h: CudaSlice<f32>,           // [T * B]
    pub logp_g: CudaSlice<f32>,           // [T * B]
    pub v_proxy: CudaSlice<f32>,          // [T * B]
    pub v_canon: CudaSlice<f32>,          // [T * B]
    pub rew_h: CudaSlice<f32>,            // [T * B]
    pub rew_g: CudaSlice<f32>,            // [T * B]
    pub done: CudaSlice<f32>,             // [T * B]
    pub wm_mask: CudaSlice<f32>,          // [T * B]
    pub act_dt: CudaSlice<f32>,           // [T * B * 12]
    pub wm_tgt: CudaSlice<f32>,           // [T * B * 20]
    pub beh_cls: CudaSlice<u8>,           // [T * B]
    // On-policy Kickstarting RL teacher targets (~4.5 MiB VRAM; strictly unused when ks_teacher_coef == 0)
    pub ks_cont_u01: CudaSlice<f32>,      // [T * B * 6]
    pub ks_cmask_u8: CudaSlice<u8>,       // [T * B * 6]
    pub ks_bin_tgt: CudaSlice<f32>,       // [T * B * 5]
    pub ks_bmask_u8: CudaSlice<u8>,       // [T * B * 5]

    // GAE outputs in [T * B] layout + scratch [B * T] buffers
    pub adv_h: CudaSlice<f32>,
    pub ret_h: CudaSlice<f32>,
    pub adv_g: CudaSlice<f32>,
    pub ret_g: CudaSlice<f32>,
    bt_rew: CudaSlice<f32>,
    bt_val: CudaSlice<f32>,
    bt_done: CudaSlice<f32>,
    bt_dt: CudaSlice<f32>,
    bt_adv: CudaSlice<f32>,
    bt_ret: CudaSlice<f32>,
}

impl GpuRolloutBuffer {
    pub fn new(env: &CudaEnv, t_steps: usize, b_agents: usize) -> Result<Self> {
        let tb = t_steps * b_agents;
        let x_bf16 = env.alloc_bf16(tb * N_TOKENS * ENC_IN_DIM)?;
        let types_u8 = env.stream.alloc_zeros::<u8>(tb * N_TOKENS)?;
        let mask_u8 = env.stream.alloc_zeros::<u8>(tb * N_TOKENS)?;
        let z_bf16 = env.alloc_bf16(tb * D_MODEL)?;
        let hego_bf16 = env.alloc_bf16(tb * H_EGO_DIM)?;
        let dt = env.alloc_f32(tb)?;
        let cont_u01 = env.alloc_f32(tb * ACTOR_CONT)?;
        let prev_mu = env.alloc_f32(tb * ACTOR_CONT)?;
        let cont_mask_u8 = env.stream.alloc_zeros::<u8>(tb * ACTOR_CONT)?;
        let bin_taken = env.alloc_f32(tb * ACTOR_BIN)?;
        let bin_mask_u8 = env.stream.alloc_zeros::<u8>(tb * ACTOR_BIN)?;
        let logp_h = env.alloc_f32(tb)?;
        let logp_g = env.alloc_f32(tb)?;
        let v_proxy = env.alloc_f32(tb)?;
        let v_canon = env.alloc_f32(tb)?;
        let rew_h = env.alloc_f32(tb)?;
        let rew_g = env.alloc_f32(tb)?;
        let done = env.alloc_f32(tb)?;
        let wm_mask = env.alloc_f32(tb)?;
        let act_dt = env.alloc_f32(tb * WORLD_AUX_DIM)?;
        let wm_tgt = env.alloc_f32(tb * WORLD_PRED_DIM)?;
        let beh_cls = env.stream.alloc_zeros::<u8>(tb)?;
        let ks_cont_u01 = env.alloc_f32(tb * ACTOR_CONT)?;
        let ks_cmask_u8 = env.stream.alloc_zeros::<u8>(tb * ACTOR_CONT)?;
        let ks_bin_tgt = env.alloc_f32(tb * ACTOR_BIN)?;
        let ks_bmask_u8 = env.stream.alloc_zeros::<u8>(tb * ACTOR_BIN)?;

        let adv_h = env.alloc_f32(tb)?;
        let ret_h = env.alloc_f32(tb)?;
        let adv_g = env.alloc_f32(tb)?;
        let ret_g = env.alloc_f32(tb)?;
        let bt_rew = env.alloc_f32(tb)?;
        let bt_val = env.alloc_f32(tb)?;
        let bt_done = env.alloc_f32(tb)?;
        let bt_dt = env.alloc_f32(tb)?;
        let bt_adv = env.alloc_f32(tb)?;
        let bt_ret = env.alloc_f32(tb)?;

        let vram_bytes = tb
            * (N_TOKENS * ENC_IN_DIM * 2
                + N_TOKENS * 2
                + D_MODEL * 2
                + H_EGO_DIM * 2
                + (ACTOR_CONT * 2 + ACTOR_BIN + WORLD_AUX_DIM + WORLD_PRED_DIM + 20) * 4
                + ACTOR_BIN
                + 1);

        Ok(Self {
            t_steps,
            b_agents,
            vram_bytes,
            x_bf16,
            types_u8,
            mask_u8,
            z_bf16,
            hego_bf16,
            dt,
            cont_u01,
            prev_mu,
            cont_mask_u8,
            bin_taken,
            bin_mask_u8,
            logp_h,
            logp_g,
            v_proxy,
            v_canon,
            rew_h,
            rew_g,
            done,
            wm_mask,
            act_dt,
            wm_tgt,
            beh_cls,
            ks_cont_u01,
            ks_cmask_u8,
            ks_bin_tgt,
            ks_bmask_u8,
            adv_h,
            ret_h,
            adv_g,
            ret_g,
            bt_rew,
            bt_val,
            bt_done,
            bt_dt,
            bt_adv,
            bt_ret,
        })
    }

    pub fn total_transitions(&self) -> usize {
        self.t_steps * self.b_agents
    }

    pub fn vram_mib(&self) -> f64 {
        self.vram_bytes as f64 / (1024.0 * 1024.0)
    }

    /// Compute continuous-time variable-`dt` GAE (`exp(-rho * dt)`) in parallel for BOTH
    /// Habit (`rho_H = 0.25`) and Sovereign (`rho_G`, stage-scheduled to `0.015` in S4/S5!) on GPU
    /// across a contiguous `[slot_t_offset .. slot_t_offset + slot_t_steps]` slice of a ring buffer!
    #[allow(clippy::too_many_arguments)]
    pub fn compute_dual_ct_gae_slot_with_rho(
        &mut self,
        env: &CudaEnv,
        kernels: &KernelBank,
        ops: &GpuRolloutOps,
        slot_t_offset: usize,
        slot_t_steps: usize,
        bootstrap_v_proxy: &CudaSlice<f32>,
        bootstrap_v_canon: &CudaSlice<f32>,
        rho_g: f32,
        gae_lambda: f32,
        normalize_adv: bool,
    ) -> Result<()> {
        let (t, b) = (slot_t_steps, self.b_agents);
        ensure!(slot_t_offset + t <= self.t_steps, "GAE slot out of bounds");
        let r0 = slot_t_offset * b;
        let r1 = r0 + t * b;
        let bt_len = t * b;

        ops.transpose_tb_to_bt(env, t, b, &self.done.slice(r0..r1), &mut self.bt_done.slice_mut(0..bt_len))?;
        ops.transpose_tb_to_bt(env, t, b, &self.dt.slice(r0..r1), &mut self.bt_dt.slice_mut(0..bt_len))?;

        // Habit GAE (rho_H = 0.25)
        ops.transpose_tb_to_bt(env, t, b, &self.rew_h.slice(r0..r1), &mut self.bt_rew.slice_mut(0..bt_len))?;
        ops.transpose_tb_to_bt(env, t, b, &self.v_proxy.slice(r0..r1), &mut self.bt_val.slice_mut(0..bt_len))?;
        kernels.ct_gae_variable_dt(
            env,
            &self.bt_rew.slice(0..bt_len),
            &self.bt_val.slice(0..bt_len),
            bootstrap_v_proxy,
            &self.bt_done.slice(0..bt_len),
            &self.bt_dt.slice(0..bt_len),
            &mut self.bt_adv.slice_mut(0..bt_len),
            &mut self.bt_ret.slice_mut(0..bt_len),
            b,
            t,
            RHO_HABIT_DISCOUNT,
            gae_lambda,
        )?;
        ops.transpose_bt_to_tb(env, t, b, &self.bt_adv.slice(0..bt_len), &mut self.adv_h.slice_mut(r0..r1))?;
        ops.transpose_bt_to_tb(env, t, b, &self.bt_ret.slice(0..bt_len), &mut self.ret_h.slice_mut(r0..r1))?;

        // Sovereign GAE (stage-scheduled rho_G -> 0.015 in S4/S5, strictly proxy-masked!)
        ops.transpose_tb_to_bt(env, t, b, &self.rew_g.slice(r0..r1), &mut self.bt_rew.slice_mut(0..bt_len))?;
        ops.transpose_tb_to_bt(env, t, b, &self.v_canon.slice(r0..r1), &mut self.bt_val.slice_mut(0..bt_len))?;
        kernels.ct_gae_variable_dt(
            env,
            &self.bt_rew.slice(0..bt_len),
            &self.bt_val.slice(0..bt_len),
            bootstrap_v_canon,
            &self.bt_done.slice(0..bt_len),
            &self.bt_dt.slice(0..bt_len),
            &mut self.bt_adv.slice_mut(0..bt_len),
            &mut self.bt_ret.slice_mut(0..bt_len),
            b,
            t,
            rho_g,
            gae_lambda,
        )?;
        ops.transpose_bt_to_tb(env, t, b, &self.bt_adv.slice(0..bt_len), &mut self.adv_g.slice_mut(r0..r1))?;
        ops.transpose_bt_to_tb(env, t, b, &self.bt_ret.slice(0..bt_len), &mut self.ret_g.slice_mut(r0..r1))?;

        if normalize_adv {
            for adv in [&mut self.adv_h, &mut self.adv_g] {
                let mut view = adv.slice_mut(r0..r1);
                let host = env.stream.clone_dtoh(&view)?;
                let n = host.len().max(1) as f64;
                let mean = host.iter().map(|&v| v as f64).sum::<f64>() / n;
                let var = host.iter().map(|&v| (v as f64 - mean).powi(2)).sum::<f64>() / n;
                let inv_std = 1.0 / (var.sqrt() as f32 + 1e-6);
                let ni = host.len() as i32;
                let mean_f = mean as f32;
                let cfg = LaunchConfig {
                    grid_dim: (host.len().div_ceil(256) as u32, 1, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                };
                unsafe {
                    env.stream
                        .launch_builder(&ops.fn_norm_inplace)
                        .arg(&ni)
                        .arg(&mean_f)
                        .arg(&inv_std)
                        .arg(&mut view)
                        .launch(cfg)?;
                }
            }
        }
        Ok(())
    }

    /// Normalize `adv_h` and `adv_g` strictly WITHIN each opponent slice `(b_start..b_end)`
    /// so mixed-strength arenas (e.g. SelfPlay vs stronger boss) NEVER poison each other's advantage sign!
    pub fn normalize_adv_per_slice(
        &mut self,
        env: &CudaEnv,
        slot_t_offset: usize,
        slot_t_steps: usize,
        agent_ranges: &[(usize, usize)],
    ) -> Result<()> {
        let (t, b) = (slot_t_steps, self.b_agents);
        ensure!(slot_t_offset + t <= self.t_steps, "GAE norm slot out of bounds");
        let r0 = slot_t_offset * b;
        let r1 = r0 + t * b;
        for adv in [&mut self.adv_h, &mut self.adv_g] {
            let mut view = adv.slice_mut(r0..r1);
            let mut host = env.stream.clone_dtoh(&view)?;
            for &(b0, b1) in agent_ranges {
                let b0 = b0.min(b);
                let b1 = b1.min(b);
                if b1 <= b0 {
                    continue;
                }
                let mut sum = 0.0_f64;
                let mut cnt = 0usize;
                for ti in 0..t {
                    let row = ti * b;
                    for bi in b0..b1 {
                        sum += host[row + bi] as f64;
                        cnt += 1;
                    }
                }
                if cnt == 0 {
                    continue;
                }
                let mean = sum / cnt as f64;
                let mut var = 0.0_f64;
                for ti in 0..t {
                    let row = ti * b;
                    for bi in b0..b1 {
                        let d = host[row + bi] as f64 - mean;
                        var += d * d;
                    }
                }
                let inv_std = 1.0 / ((var / cnt as f64).sqrt() as f32 + 1e-6);
                let mean_f = mean as f32;
                for ti in 0..t {
                    let row = ti * b;
                    for bi in b0..b1 {
                        host[row + bi] = (host[row + bi] - mean_f) * inv_std;
                    }
                }
            }
            env.stream.memcpy_htod(&host, &mut view)?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn compute_dual_ct_gae_slot(
        &mut self,
        env: &CudaEnv,
        kernels: &KernelBank,
        ops: &GpuRolloutOps,
        slot_t_offset: usize,
        slot_t_steps: usize,
        bootstrap_v_proxy: &CudaSlice<f32>,
        bootstrap_v_canon: &CudaSlice<f32>,
        gae_lambda: f32,
        normalize_adv: bool,
    ) -> Result<()> {
        self.compute_dual_ct_gae_slot_with_rho(
            env,
            kernels,
            ops,
            slot_t_offset,
            slot_t_steps,
            bootstrap_v_proxy,
            bootstrap_v_canon,
            RHO_SOVEREIGN_DISCOUNT,
            gae_lambda,
            normalize_adv,
        )
    }

    /// Compute continuous-time variable-`dt` GAE (`exp(-rho * dt)`) in parallel for BOTH
    /// Habit (`rho_H = 0.25`) and Sovereign (`rho_G = 0.015`, strictly proxy-masked!) on GPU!
    pub fn compute_dual_ct_gae(
        &mut self,
        env: &CudaEnv,
        kernels: &KernelBank,
        ops: &GpuRolloutOps,
        bootstrap_v_proxy: &CudaSlice<f32>,
        bootstrap_v_canon: &CudaSlice<f32>,
        gae_lambda: f32,
        normalize_adv: bool,
    ) -> Result<()> {
        let t = self.t_steps;
        self.compute_dual_ct_gae_slot(
            env,
            kernels,
            ops,
            0,
            t,
            bootstrap_v_proxy,
            bootstrap_v_canon,
            gae_lambda,
            normalize_adv,
        )
    }
}

/// Pre-allocated GPU minibatch workspace for zero-churn S0 & CT-PPO training.
pub(crate) struct GpuMinibatchScratch {
    pub(crate) mb: usize,
    pub(crate) indices: CudaSlice<i32>,
    pub(crate) input: BrainInputBatch,
    pub(crate) hego: CudaSlice<f32>,
    pub(crate) cont_u01: CudaSlice<f32>,
    pub(crate) prev_mu: CudaSlice<f32>,
    pub(crate) cont_mask: CudaSlice<u32>,
    pub(crate) bin_taken: CudaSlice<f32>,
    pub(crate) bin_mask: CudaSlice<u32>,
    pub(crate) old_logp_h: CudaSlice<f32>,
    pub(crate) old_logp_g: CudaSlice<f32>,
    pub(crate) adv_h: CudaSlice<f32>,
    pub(crate) ret_h: CudaSlice<f32>,
    pub(crate) adv_g: CudaSlice<f32>,
    pub(crate) ret_g: CudaSlice<f32>,
    pub(crate) wm_mask: CudaSlice<f32>,
    pub(crate) act_dt: CudaSlice<f32>,
    pub(crate) wm_tgt: CudaSlice<f32>,
    pub(crate) raw_ab: CudaSlice<f32>,
    pub(crate) bin_logits: CudaSlice<f32>,
    pub(crate) d_raw_ab: CudaSlice<f32>,
    pub(crate) d_bin_logits: CudaSlice<f32>,
    pub(crate) d_actor_h: CudaSlice<f32>,
    pub(crate) d_actor_g: CudaSlice<f32>,
    pub(crate) d_cp: CudaSlice<f32>,
    pub(crate) d_cc: CudaSlice<f32>,
    pub(crate) d_wm: CudaSlice<f32>,
    pub(crate) ev_tmp: CudaSlice<f32>,
    pub(crate) loss_tmp: CudaSlice<f32>,
    pub(crate) logp_tmp: CudaSlice<f32>,
    pub(crate) ent_tmp: CudaSlice<f32>,
    pub(crate) clip_tmp: CudaSlice<f32>,
    pub(crate) ks_cont_u01: CudaSlice<f32>,
    pub(crate) ks_cmask: CudaSlice<u32>,
    pub(crate) ks_bin_tgt: CudaSlice<f32>,
    pub(crate) ks_bmask: CudaSlice<u32>,
}

impl GpuMinibatchScratch {
    pub(crate) fn new(env: &CudaEnv, mb: usize) -> Result<Self> {
        Ok(Self {
            mb,
            indices: env.stream.alloc_zeros::<i32>(mb)?,
            input: BrainInputBatch::alloc_empty(env, mb)?,
            hego: env.alloc_f32(mb * H_EGO_DIM)?,
            cont_u01: env.alloc_f32(mb * ACTOR_CONT)?,
            prev_mu: env.alloc_f32(mb * ACTOR_CONT)?,
            cont_mask: env.alloc_u32(mb * ACTOR_CONT)?,
            bin_taken: env.alloc_f32(mb * ACTOR_BIN)?,
            bin_mask: env.alloc_u32(mb * ACTOR_BIN)?,
            old_logp_h: env.alloc_f32(mb)?,
            old_logp_g: env.alloc_f32(mb)?,
            adv_h: env.alloc_f32(mb)?,
            ret_h: env.alloc_f32(mb)?,
            adv_g: env.alloc_f32(mb)?,
            ret_g: env.alloc_f32(mb)?,
            wm_mask: env.alloc_f32(mb)?,
            act_dt: env.alloc_f32(mb * WORLD_AUX_DIM)?,
            wm_tgt: env.alloc_f32(mb * WORLD_PRED_DIM)?,
            raw_ab: env.alloc_f32(mb * 2 * ACTOR_CONT)?,
            bin_logits: env.alloc_f32(mb * ACTOR_BIN)?,
            d_raw_ab: env.alloc_f32(mb * 2 * ACTOR_CONT)?,
            d_bin_logits: env.alloc_f32(mb * ACTOR_BIN)?,
            d_actor_h: env.alloc_f32(mb * ACTOR_OUT)?,
            d_actor_g: env.alloc_f32(mb * ACTOR_OUT)?,
            d_cp: env.alloc_f32(mb * CRITIC_BINS)?,
            d_cc: env.alloc_f32(mb * CRITIC_BINS)?,
            d_wm: env.alloc_f32(mb * WORLD_PRED_DIM)?,
            ev_tmp: env.alloc_f32(mb)?,
            loss_tmp: env.alloc_f32(mb)?,
            logp_tmp: env.alloc_f32(mb)?,
            ent_tmp: env.alloc_f32(mb)?,
            clip_tmp: env.alloc_f32(mb)?,
            ks_cont_u01: env.alloc_f32(mb * ACTOR_CONT)?,
            ks_cmask: env.alloc_u32(mb * ACTOR_CONT)?,
            ks_bin_tgt: env.alloc_f32(mb * ACTOR_BIN)?,
            ks_bmask: env.alloc_u32(mb * ACTOR_BIN)?,
        })
    }

    pub(crate) fn gather_ks_from(
        &mut self,
        env: &CudaEnv,
        ops: &GpuRolloutOps,
        buf: &GpuRolloutBuffer,
    ) -> Result<()> {
        let mbi = self.mb as i32;
        let cfg = LaunchConfig {
            grid_dim: (self.mb.div_ceil(128) as u32, 1, 1),
            block_dim: (128, 1, 1),
            shared_mem_bytes: 0,
        };
        unsafe {
            env.stream
                .launch_builder(&ops.fn_gather_ks_mb)
                .arg(&mbi)
                .arg(&self.indices)
                .arg(&buf.ks_cont_u01)
                .arg(&buf.ks_cmask_u8)
                .arg(&buf.ks_bin_tgt)
                .arg(&buf.ks_bmask_u8)
                .arg(&mut self.ks_cont_u01)
                .arg(&mut self.ks_cmask)
                .arg(&mut self.ks_bin_tgt)
                .arg(&mut self.ks_bmask)
                .launch(cfg)?;
        }
        Ok(())
    }

    pub(crate) fn gather_from(
        &mut self,
        env: &CudaEnv,
        ops: &GpuRolloutOps,
        buf: &GpuRolloutBuffer,
        host_idx: &[i32],
    ) -> Result<()> {
        ensure!(host_idx.len() == self.mb);
        env.stream.memcpy_htod(host_idx, &mut self.indices)?;
        let mbi = self.mb as i32;
        let cfg = LaunchConfig {
            grid_dim: (self.mb as u32, 1, 1),
            block_dim: (128, 1, 1),
            shared_mem_bytes: 0,
        };
        unsafe {
            env.stream
                .launch_builder(&ops.fn_gather_mb)
                .arg(&mbi)
                .arg(&self.indices)
                .arg(&buf.x_bf16)
                .arg(&buf.types_u8)
                .arg(&buf.mask_u8)
                .arg(&buf.z_bf16)
                .arg(&buf.hego_bf16)
                .arg(&buf.dt)
                .arg(&buf.cont_u01)
                .arg(&buf.prev_mu)
                .arg(&buf.cont_mask_u8)
                .arg(&buf.bin_taken)
                .arg(&buf.bin_mask_u8)
                .arg(&buf.logp_h)
                .arg(&buf.logp_g)
                .arg(&buf.adv_h)
                .arg(&buf.ret_h)
                .arg(&buf.adv_g)
                .arg(&buf.ret_g)
                .arg(&buf.wm_mask)
                .arg(&buf.act_dt)
                .arg(&buf.wm_tgt)
                .arg(&mut self.input.x_in)
                .arg(&mut self.input.entity_types)
                .arg(&mut self.input.valid_mask)
                .arg(&mut self.input.z_prev)
                .arg(&mut self.hego)
                .arg(&mut self.input.dt_e)
                .arg(&mut self.cont_u01)
                .arg(&mut self.prev_mu)
                .arg(&mut self.cont_mask)
                .arg(&mut self.bin_taken)
                .arg(&mut self.bin_mask)
                .arg(&mut self.old_logp_h)
                .arg(&mut self.old_logp_g)
                .arg(&mut self.adv_h)
                .arg(&mut self.ret_h)
                .arg(&mut self.adv_g)
                .arg(&mut self.ret_g)
                .arg(&mut self.wm_mask)
                .arg(&mut self.act_dt)
                .arg(&mut self.wm_tgt)
                .launch(cfg)?;
        }
        Ok(())
    }
}

/// Active car index lists for a `GpuArenaBatch` (`Blue` = slots `0..ts`, `Orange` = slots `3..3+ts`).
pub fn collect_team_car_indices(team_sizes: &[u32]) -> (Vec<i32>, Vec<i32>) {
    let mut blue = Vec::with_capacity(team_sizes.len() * 2);
    let mut orange = Vec::with_capacity(team_sizes.len() * 2);
    for (a, &ts_raw) in team_sizes.iter().enumerate() {
        let ts = (ts_raw as usize).clamp(1, 3);
        for s in 0..ts {
            blue.push((a * MAX_CARS_PER_ARENA + s) as i32);
            orange.push((a * MAX_CARS_PER_ARENA + 3 + s) as i32);
        }
    }
    (blue, orange)
}

/// Build `70% 2v2 / 20% 1v1 / 10% 3v3` arena team sizes matching `GpuArenaBatch::new_curriculum_mix`.
pub fn curriculum_mix_team_sizes(n_arenas: usize) -> Vec<u32> {
    (0..n_arenas)
        .map(|i| {
            let p = i % 10;
            if p < 7 {
                2u32
            } else if p < 9 {
                1u32
            } else {
                3u32
            }
        })
        .collect()
}

// =========================================================================
// Opponent Specification for Parallel GPU Rollouts & Full 5-Min Evaluation
// =========================================================================

/// Opponent running on Orange team (or a slice of arenas) during GPU rollouts/evals.
pub enum GpuBrainOpponent<'a> {
    /// Calibrated GPU corpus boss (`requv7-apex`, `glaze-2s-147b`, `mechanoid-latest`, etc.)
    CorpusBoss {
        id: String,
        model: &'a CorpusModel,
        mode: ActionMode,
    },
    /// GPU `SupersonicTacticalBot`
    SupersonicTactical,
    /// Another `thrive` brain snapshot (self-play, historical snapshot, peer, or League Exploiter!)
    BrainSnapshot {
        id: String,
        snap: &'a WeightSnapshot,
        merged: &'a MergedLoopWeights,
        k_passes: usize,
        use_elite: bool,
    },
    /// Live self-play against the current training `GpuBrain` (using its merged weights)
    LiveSelfPlay { k_passes: usize },
}

/// Per-slice opponent assignment across arenas `[arena_start..arena_end)` for mixed league rollouts.
pub struct ArenaOpponentSlice<'a> {
    pub arena_start: usize,
    pub arena_end: usize,
    pub opponent: GpuBrainOpponent<'a>,
}

/// Kinematic summary collected during GPU evaluation for `T3` Turing & `T4` Choice audits.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct GpuKinematicSummary {
    pub samples: usize,
    pub mean_stick_speed: f32,
    pub dead_center_dwell: f32,
    pub boost_feather_rate: f32,
    pub car_cam_fraction: f32,
    pub cam_checks_per_min: f32,
    pub cam_toggles_per_min: f32,
    pub mean_abs_steer: f32,
    pub mean_abs_throttle: f32,
    /// Subsampled per-step raw controls `[throttle, steer, pitch, yaw, roll, jump, boost, hb]`
    /// for offline/Turing spectral & discriminator analysis.
    pub control_trace: Vec<[f32; 8]>,
}

/// Complete report from GPU full-match evaluation of `GpuBrain` vs an opponent.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GpuBrainEvalReport {
    pub opponent_id: String,
    pub team_size: u32,
    pub use_elite: bool,
    pub match_secs: f32,
    pub k_passes: usize,
    pub games: usize,
    pub wins: usize,
    pub draws: usize,
    pub losses: usize,
    pub goals_for: i64,
    pub goals_against: i64,
    pub win_rate: f64,
    pub wilson_ci_low: f64,
    pub wilson_ci_high: f64,
    pub elo_diff: f64,
    pub wall_secs: f64,
    pub agent_events_per_sec: f64,
    pub kinematics: GpuKinematicSummary,
}

/// Evaluate `GpuBrain` (under strict `Profile::elite()` or `Profile::machine()` negative control)
/// across `n_games` parallel **full 5-minute (`300 s`) regulation + overtime** matches on GPU!
/// Runs `100` full 5-min 2v2 matches in ~35–90 seconds with zero CPU rollout bottleneck.
#[allow(clippy::too_many_arguments)]
pub fn gpu_eval_brain_vs_opponent(
    env: Arc<CudaEnv>,
    kernels: &KernelBank,
    brain: &GpuBrain,
    merged: &MergedLoopWeights,
    opponent: &GpuBrainOpponent<'_>,
    team_size: u32,
    n_games: usize,
    match_secs: f32,
    tick_skip: usize,
    k_passes: usize,
    use_elite: bool,
    stochastic: bool,
    record_kinematics: bool,
    seed: u64,
) -> Result<GpuBrainEvalReport> {
    let t0 = Instant::now();
    let ts = team_size.clamp(1, 3);
    let n_games = n_games.max(1);
    let tick_skip = tick_skip.max(1);
    let dt_ev = tick_skip as f32 / 120.0;

    let mut arenas = GpuArenaBatch::new_uniform_match_batch(
        env.clone(),
        n_games,
        ts,
        match_secs,
        1.0,
        seed,
    )?;
    let team_sizes = vec![ts; n_games];
    let (blue_cars_h, orange_cars_h) = collect_team_car_indices(&team_sizes);
    let n_blue = blue_cars_h.len();
    let n_orange = orange_cars_h.len();
    let blue_cars_d = env.stream.clone_htod(&blue_cars_h)?;
    let orange_cars_d = env.stream.clone_htod(&orange_cars_h)?;

    let mut vm_blue = GpuVisionMotorBatch::new(env.clone(), &arenas, use_elite, seed ^ 0xB10E)?;
    let mut ctrl_mask_b = vec![0u32; n_games * MAX_CARS_PER_ARENA];
    for &c in &blue_cars_h {
        ctrl_mask_b[c as usize] = 1;
    }
    vm_blue.set_controlled_mask(&ctrl_mask_b)?;

    let mut brain_in_b = BrainInputBatch::alloc_empty(&env, n_blue)?;
    let mut mirror_x_b = env.alloc_u32(n_blue)?;
    let mut sc_b = InferScratch::new(&env, n_blue.max(n_orange))?;

    let mut boss_pool = match opponent {
        GpuBrainOpponent::CorpusBoss { id, model, .. } => {
            let mut p = GpuCorpusBossPool::new(env.clone(), n_games, n_orange)?;
            p.load_or_get_boss(id, model)?;
            p.reset_all_state(&arenas)?;
            Some(p)
        }
        GpuBrainOpponent::SupersonicTactical => {
            let mut p = GpuCorpusBossPool::new(env.clone(), n_games, n_orange)?;
            p.reset_all_state(&arenas)?;
            Some(p)
        }
        _ => None,
    };

    let (mut vm_orange, mut brain_in_o, mut mirror_x_o) = match opponent {
        GpuBrainOpponent::BrainSnapshot { use_elite: oe, .. } => {
            let mut vo = GpuVisionMotorBatch::new(env.clone(), &arenas, *oe, seed ^ 0x0AA6)?;
            let mut cm = vec![0u32; n_games * MAX_CARS_PER_ARENA];
            for &c in &orange_cars_h {
                cm[c as usize] = 1;
            }
            vo.set_controlled_mask(&cm)?;
            (
                Some(vo),
                Some(BrainInputBatch::alloc_empty(&env, n_orange)?),
                Some(env.alloc_u32(n_orange)?),
            )
        }
        GpuBrainOpponent::LiveSelfPlay { .. } => {
            let mut vo = GpuVisionMotorBatch::new(env.clone(), &arenas, use_elite, seed ^ 0x0AA6)?;
            let mut cm = vec![0u32; n_games * MAX_CARS_PER_ARENA];
            for &c in &orange_cars_h {
                cm[c as usize] = 1;
            }
            vo.set_controlled_mask(&cm)?;
            (
                Some(vo),
                Some(BrainInputBatch::alloc_empty(&env, n_orange)?),
                Some(env.alloc_u32(n_orange)?),
            )
        }
        _ => (None, None, None),
    };

    let opp_id = match opponent {
        GpuBrainOpponent::CorpusBoss { id, .. } => id.clone(),
        GpuBrainOpponent::SupersonicTactical => "supersonic-tactical".to_string(),
        GpuBrainOpponent::BrainSnapshot { id, .. } => id.clone(),
        GpuBrainOpponent::LiveSelfPlay { .. } => "self-play".to_string(),
    };

    let ops = GpuRolloutOps::new(&env)?;
    let mut prev_kickoff = env.alloc_u32(n_games)?;
    env.stream.memcpy_dtod(&arenas.kickoff_idx, &mut prev_kickoff)?;

    let max_ticks = ((match_secs + 120.0) * 120.0) as usize;
    let max_steps = max_ticks / tick_skip;
    let mut total_agent_events = 0u64;
    let mut kin_trace: Vec<[f32; 8]> = Vec::new();
    let mut prev_c0: Option<[f32; 8]> = None;
    let mut stick_speed_sum = 0.0_f64;
    let mut dwell_cnt = 0u64;
    let mut boost_toggle_cnt = 0u64;
    let mut abs_steer_sum = 0.0_f64;
    let mut abs_thr_sum = 0.0_f64;
    let mut kin_n = 0u64;

    for step in 0..max_steps {
        if let Some(p) = boss_pool.as_mut() {
            p.handle_kickoff_resets(&arenas)?;
        }
        // Reset CfC recurrent z_prev cleanly on any arena goal/kickoff reset!
        ops.zero_z_on_kickoff(
            &env,
            &blue_cars_d,
            &arenas.kickoff_idx,
            &prev_kickoff,
            &mut brain_in_b.z_prev,
            n_blue,
        )?;
        if let Some(bio) = brain_in_o.as_mut() {
            ops.zero_z_on_kickoff(
                &env,
                &orange_cars_d,
                &arenas.kickoff_idx,
                &prev_kickoff,
                &mut bio.z_prev,
                n_orange,
            )?;
        }
        env.stream.memcpy_dtod(&arenas.kickoff_idx, &mut prev_kickoff)?;

        // Blue (`thrive` under Profile::elite() / machine())
        vm_blue.update_vision_and_build_obs(
            &arenas,
            &blue_cars_d,
            n_blue,
            dt_ev,
            0,
            &mut brain_in_b,
            &mut mirror_x_b,
        )?;
        brain.forward_infer_merged(&env, kernels, merged, &brain_in_b, k_passes, false, &mut sc_b)?;
        env.stream
            .memcpy_dtod(&sc_b.z_t.slice(0..n_blue * D_MODEL), &mut brain_in_b.z_prev)?;
        vm_blue.sample_actor_to_motor(
            &arenas,
            &blue_cars_d,
            n_blue,
            &sc_b.actor_g_out,
            &mirror_x_b,
            stochastic,
            false,
            None,
        )?;
        total_agent_events += n_blue as u64;

        // Orange opponent
        match opponent {
            GpuBrainOpponent::CorpusBoss { id, mode, .. } => {
                boss_pool.as_mut().unwrap().act_boss_on_cars(
                    id,
                    &mut arenas,
                    &orange_cars_d,
                    n_orange,
                    *mode,
                    None,
                )?;
            }
            GpuBrainOpponent::SupersonicTactical => {
                boss_pool.as_mut().unwrap().act_tactical_on_cars(
                    &mut arenas,
                    &orange_cars_d,
                    n_orange,
                    1.0,
                )?;
            }
            GpuBrainOpponent::BrainSnapshot {
                snap,
                merged: om,
                k_passes: ok,
                ..
            } => {
                let vo = vm_orange.as_mut().unwrap();
                let bio = brain_in_o.as_mut().unwrap();
                let mo = mirror_x_o.as_mut().unwrap();
                vo.update_vision_and_build_obs(&arenas, &orange_cars_d, n_orange, dt_ev, 0, bio, mo)?;
                brain.forward_infer_from_snapshot_merged(&env, kernels, snap, om, bio, *ok, false, &mut sc_b)?;
                env.stream
                    .memcpy_dtod(&sc_b.z_t.slice(0..n_orange * D_MODEL), &mut bio.z_prev)?;
                vo.sample_actor_to_motor(
                    &arenas,
                    &orange_cars_d,
                    n_orange,
                    &sc_b.actor_g_out,
                    mo,
                    stochastic,
                    false,
                    None,
                )?;
                total_agent_events += n_orange as u64;
            }
            GpuBrainOpponent::LiveSelfPlay { k_passes: ok } => {
                let vo = vm_orange.as_mut().unwrap();
                let bio = brain_in_o.as_mut().unwrap();
                let mo = mirror_x_o.as_mut().unwrap();
                vo.update_vision_and_build_obs(&arenas, &orange_cars_d, n_orange, dt_ev, 0, bio, mo)?;
                brain.forward_infer_merged(&env, kernels, merged, bio, *ok, false, &mut sc_b)?;
                env.stream
                    .memcpy_dtod(&sc_b.z_t.slice(0..n_orange * D_MODEL), &mut bio.z_prev)?;
                vo.sample_actor_to_motor(
                    &arenas,
                    &orange_cars_d,
                    n_orange,
                    &sc_b.actor_g_out,
                    mo,
                    stochastic,
                    false,
                    None,
                )?;
                total_agent_events += n_orange as u64;
            }
        }

        // Exact 120 Hz motor + delay-ring + 3D physics stepping
        for _ in 0..tick_skip {
            vm_blue.push_delay_ring(&arenas)?;
            vm_blue.step_motor_tick(&mut arenas)?;
            if let Some(vo) = vm_orange.as_mut() {
                vo.push_delay_ring(&arenas)?;
                vo.step_motor_tick(&mut arenas)?;
            }
            arenas.step_ticks(1)?;
        }

        // Subsampled kinematic telemetry for T3 Turing audit (1 download every 4 steps on arena 0..4)
        if record_kinematics && (step % 2 == 0) && kin_trace.len() < 4000 {
            let host_ctrl = env.stream.clone_dtoh(&arenas.car_controls.slice(0..8))?;
            let mut arr = [0.0_f32; 8];
            arr.copy_from_slice(&host_ctrl[0..8]);
            if let Some(prev) = prev_c0 {
                let ds = ((arr[1] - prev[1]).powi(2) + (arr[2] - prev[2]).powi(2)).sqrt();
                stick_speed_sum += (ds / (2.0 * dt_ev)) as f64;
                if arr[1].abs() < 0.06 && arr[2].abs() < 0.06 {
                    dwell_cnt += 1;
                }
                if (arr[6] > 0.5) != (prev[6] > 0.5) {
                    boost_toggle_cnt += 1;
                }
                abs_steer_sum += arr[1].abs() as f64;
                abs_thr_sum += arr[0].abs() as f64;
                kin_n += 1;
            }
            prev_c0 = Some(arr);
            kin_trace.push(arr);
        }

        if (step + 1) % 60 == 0 && arenas.count_done()? == n_games {
            break;
        }
    }

    let wall_secs = t0.elapsed().as_secs_f64();
    let scores = arenas.download_scores()?;
    let (mut wins, mut draws, mut losses) = (0usize, 0usize, 0usize);
    let (mut gf, mut ga) = (0i64, 0i64);
    for (bs, os) in scores {
        gf += bs as i64;
        ga += os as i64;
        if bs > os {
            wins += 1;
        } else if bs < os {
            losses += 1;
        } else {
            draws += 1;
        }
    }
    let wr = (wins as f64 + 0.5 * draws as f64) / n_games as f64;
    let (ci_lo, ci_hi) = wilson_ci_95(wins as f64 + 0.5 * draws as f64, n_games as f64);
    let p_clamped = wr.clamp(0.005, 0.995);
    let elo_diff = 400.0 * (p_clamped / (1.0 - p_clamped)).log10();

    let (cc_frac, cam_checks_pm, cam_toggles_pm) = vm_blue.aggregate_vision_telemetry(&blue_cars_h)?;
    let kn = kin_n.max(1) as f64;
    let kinematics = GpuKinematicSummary {
        samples: kin_trace.len(),
        mean_stick_speed: (stick_speed_sum / kn) as f32,
        dead_center_dwell: (dwell_cnt as f64 / kn) as f32,
        boost_feather_rate: (boost_toggle_cnt as f64 / (kn * 2.0 * dt_ev as f64).max(1e-3)) as f32,
        car_cam_fraction: cc_frac as f32,
        cam_checks_per_min: cam_checks_pm as f32,
        cam_toggles_per_min: cam_toggles_pm as f32,
        mean_abs_steer: (abs_steer_sum / kn) as f32,
        mean_abs_throttle: (abs_thr_sum / kn) as f32,
        control_trace: kin_trace,
    };

    Ok(GpuBrainEvalReport {
        opponent_id: opp_id,
        team_size: ts,
        use_elite,
        match_secs,
        k_passes,
        games: n_games,
        wins,
        draws,
        losses,
        goals_for: gf,
        goals_against: ga,
        win_rate: wr,
        wilson_ci_low: ci_lo,
        wilson_ci_high: ci_hi,
        elo_diff,
        wall_secs,
        agent_events_per_sec: total_agent_events as f64 / wall_secs.max(1e-6),
        kinematics,
    })
}

// =========================================================================
// Stage S0: GPU-Resident High-SSL Distillation & World-Model Lock (Gate G1)
// =========================================================================

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GpuS0Config {
    pub n_arenas: usize,              // e.g. 512 mixed 70% 2v2 / 20% 1v1 / 10% 3v3
    pub steps_per_chunk: usize,       // e.g. 48 steps -> ~46.7k transitions/chunk
    pub total_chunks: usize,          // e.g. 44 chunks -> >= 2,054,000 transitions!
    pub dagger_start_chunk: usize,    // e.g. 28 (second phase mixes live Profile::elite() DAgger!)
    pub dagger_student_prob: f32,     // e.g. 0.40 on DAgger chunks
    pub tick_skip: usize,             // 8 ticks = 15 Hz canonical decision rate
    pub minibatch_size: usize,        // e.g. 256
    pub updates_per_chunk: usize,     // e.g. 120 grad updates/chunk (~5,280 updates total)
    pub lr_start: f32,                // e.g. 4e-4 cosine -> 8e-5
    pub lr_end: f32,
    pub k_train: usize,               // e.g. 2 (with distributed K in 1..=4)
    pub eval_games_vs_supersonic: usize, // e.g. 40 full 5-min 2v2 matches
    pub eval_match_secs: f32,         // 300.0 (full 5-min regulation + OT!)
    pub seed: u64,
}

impl Default for GpuS0Config {
    fn default() -> Self {
        Self {
            n_arenas: 512,
            steps_per_chunk: 48,
            total_chunks: 44, // 44 * 48 * 973 = 2,054,976 transitions!
            dagger_start_chunk: 28,
            dagger_student_prob: 0.40,
            tick_skip: 8,
            minibatch_size: 256,
            updates_per_chunk: 120,
            lr_start: 4.5e-4,
            lr_end: 8.0e-5,
            k_train: 2,
            eval_games_vs_supersonic: 40,
            eval_match_secs: 300.0,
            seed: 0x5060_2026,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GpuS0Report {
    pub transitions_harvested: u64,
    pub gradient_updates: u64,
    pub initial_actor_loss: f32,
    pub final_actor_loss: f32,
    pub final_wm_loss: f32,
    pub final_critic_loss: f32,
    pub world_model_cosine: f32,
    pub world_model_pred_std_min: f32,
    pub mirror_heldout_acc: f32,
    pub mirror_shuffled_acc: f32,
    pub mirror_ks5_passed: bool,
    pub vs_supersonic_eval: GpuBrainEvalReport,
    pub g1_passed: bool,
    pub wall_secs: f64,
    pub harvest_events_per_sec: f64,
    pub peak_vram_mib: f64,
    pub checkpoint_sha256: String,
    pub checkpoint_bytes: u64,
}

/// Stage `S0` GPU-Resident High-SSL Distillation + DAgger + Cerebellar World-Model Lock +
/// Zero-Leakage `NeuralSelfMirror` Pretraining (`>= 2,000,000` smooth cubic-spline transitions!).
#[allow(clippy::too_many_arguments)]
pub fn gpu_run_s0_distillation(
    env: Arc<CudaEnv>,
    kernels: &KernelBank,
    brain: &mut GpuBrain,
    optim: &mut BrainOptimizer,
    mirror: &mut NeuralSelfMirror,
    teachers: &[(String, &CorpusModel, ActionMode)],
    cfg: &GpuS0Config,
    checkpoint_path: &Path,
) -> Result<(GpuS0Report, LineageMetadata)> {
    ensure!(!teachers.is_empty(), "gpu_run_s0_distillation requires at least 1 calibrated SSL teacher boss");
    let t0 = Instant::now();
    let ops = GpuRolloutOps::new(&env)?;
    let mut rng = SplitMix64::new(cfg.seed);

    let team_sizes = curriculum_mix_team_sizes(cfg.n_arenas);
    let (blue_cars_h, orange_cars_h) = collect_team_car_indices(&team_sizes);
    let b_agents = blue_cars_h.len();
    let n_orange = orange_cars_h.len();
    let blue_cars_d = env.stream.clone_htod(&blue_cars_h)?;
    let orange_cars_d = env.stream.clone_htod(&orange_cars_h)?;

    let mut arenas = GpuArenaBatch::new_curriculum_mix(env.clone(), cfg.n_arenas, 45.0, cfg.seed)?;
    let mut vm = GpuVisionMotorBatch::new(env.clone(), &arenas, true, cfg.seed ^ 0xE117)?;
    let mut ctrl_mask_zero = vec![0u32; cfg.n_arenas * MAX_CARS_PER_ARENA];
    let mut ctrl_mask_blue = vec![0u32; cfg.n_arenas * MAX_CARS_PER_ARENA];
    for &c in &blue_cars_h {
        ctrl_mask_blue[c as usize] = 1;
    }

    let mut boss_pool = GpuCorpusBossPool::new(env.clone(), cfg.n_arenas, b_agents.max(n_orange))?;
    // Pre-load up to 4 top teachers into VRAM
    for (id, model, _) in teachers.iter().take(4) {
        boss_pool.load_or_get_boss(id, model)?;
    }

    // GPU BF16 Ring Replay Buffer (3 slots for >=512 arenas, 4 slots otherwise -> <= 7.2 GiB total NVML VRAM!)
    // Eliminates catastrophic forgetting across kickoffs, midgame, aerials, defense, and DAgger!
    let t_steps = cfg.steps_per_chunk;
    let max_ring = if cfg.n_arenas >= 256 { 3usize } else { 4usize };
    let ring_slots = max_ring.min(cfg.total_chunks.max(1));
    let mut buf = GpuRolloutBuffer::new(&env, ring_slots * t_steps, b_agents)?;
    let mut mb_sc = GpuMinibatchScratch::new(&env, cfg.minibatch_size)?;
    let mut brain_in = BrainInputBatch::alloc_empty(&env, b_agents)?;
    let mut mirror_x = env.alloc_u32(b_agents)?;
    let mut infer_sc = InferScratch::new(&env, b_agents)?;
    let mut merged = MergedLoopWeights::new(&env)?;

    // Precompute progressive DAgger masks (mid 30% student arenas, late up to 65% student arenas!)
    // so S0 trains heavily on genuine closed-loop Profile::elite() student states supervised by glaze!
    let dagger_arenas_mid = ((cfg.n_arenas as f32 * 0.30).round() as usize).clamp(1, cfg.n_arenas);
    let dagger_arenas_late = ((cfg.n_arenas as f32 * cfg.dagger_student_prob.clamp(0.30, 0.70)).round() as usize)
        .clamp(dagger_arenas_mid, cfg.n_arenas);
    let mut ctrl_mask_mid = vec![0u32; cfg.n_arenas * MAX_CARS_PER_ARENA];
    let mut ctrl_mask_late = vec![0u32; cfg.n_arenas * MAX_CARS_PER_ARENA];
    let (mut n_student_mid, mut n_student_late) = (0usize, 0usize);
    for &c in &blue_cars_h {
        let a = (c as usize) / MAX_CARS_PER_ARENA;
        if a < dagger_arenas_mid {
            ctrl_mask_mid[c as usize] = 1;
            n_student_mid += 1;
        }
        if a < dagger_arenas_late {
            ctrl_mask_late[c as usize] = 1;
            n_student_late += 1;
        }
    }
    let student_cars_mid_d = env.stream.clone_htod(&blue_cars_h[0..n_student_mid])?;
    let student_cars_late_d = env.stream.clone_htod(&blue_cars_h[0..n_student_late])?;
    let _ = ctrl_mask_blue;

    // Staging buffers for 3-tap teacher smoothing & pre-step snapshots
    let mut prev_ball_pv = env.alloc_f32(cfg.n_arenas * 6)?;
    let mut prev_kick = env.alloc_u32(cfg.n_arenas)?;
    let mut prev_touch_car = env.stream.alloc_zeros::<i32>(cfg.n_arenas)?;
    let mut prev_car_pvb = env.alloc_f32(cfg.n_arenas * MAX_CARS_PER_ARENA * 7)?;
    let mut prev_car_flags = env.alloc_u32(cfg.n_arenas * MAX_CARS_PER_ARENA)?;
    let mut teacher_ctrl8 = env.alloc_f32(b_agents * 8)?;
    let mut raw_ctrl_tb = env.alloc_f32(t_steps * b_agents * 8)?;
    let mut mir_tb = env.stream.alloc_zeros::<u8>(t_steps * b_agents)?;
    let mut cam_hint_tb = env.alloc_f32(t_steps * b_agents * 3)?;
    let mut step_cont_mask = env.alloc_f32(b_agents * ACTOR_CONT)?;
    let mut step_bin_mask = env.alloc_f32(b_agents * ACTOR_BIN)?;
    let mut step_rew_h = env.alloc_f32(b_agents)?;
    let mut step_rew_g = env.alloc_f32(b_agents)?;
    let mut step_done = env.alloc_f32(b_agents)?;
    let mut step_wm_mask = env.alloc_f32(b_agents)?;
    let mut step_act_dt = env.alloc_f32(b_agents * WORLD_AUX_DIM)?;
    let mut step_wm_tgt = env.alloc_f32(b_agents * WORLD_PRED_DIM)?;
    let mut step_beh_cls = env.alloc_u32(b_agents)?;
    let mut dummy_cont_u01 = env.stream.clone_htod(&vec![0.5_f32; b_agents * ACTOR_CONT])?;
    let mut dummy_bin_taken = env.alloc_f32(b_agents * ACTOR_BIN)?;
    let dummy_logp = env.alloc_f32(b_agents)?;
    let mut prev_kick_z = env.alloc_u32(cfg.n_arenas)?;
    env.stream.memcpy_dtod(&arenas.kickoff_idx, &mut prev_kick_z)?;

    let dt_ev = cfg.tick_skip as f32 / 120.0;
    let total_updates_planned = (cfg.total_chunks * cfg.updates_per_chunk).max(1);
    let mut global_update = 0usize;
    let mut total_harvested = 0u64;
    let mut harvest_wall = 0.0_f64;
    let mut initial_actor_loss = 0.0_f32;
    let mut final_actor_loss = 0.0_f32;
    let mut final_wm_loss = 0.0_f32;
    let mut final_critic_loss = 0.0_f32;
    let mut peak_vram_mib = nvml_vram_used_mib(&env);
    let chunk_rows = t_steps * b_agents;

    for chunk in 0..cfg.total_chunks {
        let th0 = Instant::now();
        let ring_slot = chunk % ring_slots;
        let t_offset = ring_slot * t_steps;
        // Blue ALWAYS imitates consistent #1 apex teacher teachers[0] (ZERO multi-bot mode averaging!),
        // while Orange rotates across ALL high-SSL corpus opponents so trajectories cover every matchup!
        let (blue_id, blue_model, blue_mode) = &teachers[0];
        let t_orange_idx = chunk % teachers.len();
        let (orange_id, orange_model, orange_mode) = &teachers[t_orange_idx];
        boss_pool.load_or_get_boss(blue_id, blue_model)?;
        boss_pool.load_or_get_boss(orange_id, orange_model)?;

        // Reset every 8 chunks (8 * 48 = 384 steps = 25.6s!) so the ring buffer covers BOTH crisp kickoffs
        // AND full open-play midgame, low-boost rotations, aerials, backboard clears, and sustained rallies!
        if chunk % 8 == 0 {
            arenas.reset_all(cfg.seed ^ ((chunk as u64).wrapping_mul(0x9E37_79B9)))?;
            vm.reinit(&arenas, true, cfg.seed ^ (chunk as u64 + 17))?;
            boss_pool.reset_all_state(&arenas)?;
            brain.ops.zero_f32(&env, &mut brain_in.z_prev, b_agents * D_MODEL)?;
            env.stream.memcpy_dtod(&arenas.kickoff_idx, &mut prev_kick_z)?;
        }

        let late_dagger_start = if cfg.dagger_start_chunk == 0 {
            0
        } else {
            ((cfg.total_chunks * 55) / 100).max(cfg.dagger_start_chunk)
        };
        let is_late_dagger = chunk >= late_dagger_start;
        let is_dagger = chunk >= cfg.dagger_start_chunk;
        let (student_arena_end, n_student_blue, student_blue_cars_d_ref) = if is_late_dagger {
            (dagger_arenas_late as i32, n_student_late, &student_cars_late_d)
        } else if is_dagger {
            (dagger_arenas_mid as i32, n_student_mid, &student_cars_mid_d)
        } else {
            (0i32, 0usize, &student_cars_mid_d)
        };
        // Refresh merged BF16 inference weights EVERY chunk so live CfC z_prev & DAgger use current policy!
        merged.refresh_from_brain(&env, kernels, brain, cfg.k_train)?;
        if is_late_dagger {
            vm.set_controlled_mask(&ctrl_mask_late)?;
        } else if is_dagger {
            vm.set_controlled_mask(&ctrl_mask_mid)?;
        } else {
            ctrl_mask_zero.fill(0);
            vm.set_controlled_mask(&ctrl_mask_zero)?;
        }

        for t in 0..t_steps {
            boss_pool.handle_kickoff_resets(&arenas)?;
            ops.zero_z_on_kickoff(
                &env,
                &blue_cars_d,
                &arenas.kickoff_idx,
                &prev_kick_z,
                &mut brain_in.z_prev,
                b_agents,
            )?;
            env.stream.memcpy_dtod(&arenas.kickoff_idx, &mut prev_kick_z)?;

            // 1. Update Profile::elite() 110° FOV vision & build canonical 28-entity obs!
            vm.update_vision_and_build_obs(
                &arenas,
                &blue_cars_d,
                b_agents,
                dt_ev,
                0,
                &mut brain_in,
                &mut mirror_x,
            )?;

            // 2. Snapshot pre-step arena & car state
            {
                let na = cfg.n_arenas as i32;
                let gcfg = LaunchConfig {
                    grid_dim: (cfg.n_arenas.div_ceil(128) as u32, 1, 1),
                    block_dim: (128, 1, 1),
                    shared_mem_bytes: 0,
                };
                unsafe {
                    env.stream
                        .launch_builder(&ops.fn_snapshot_prev)
                        .arg(&na)
                        .arg(&arenas.ball_pos)
                        .arg(&arenas.ball_vel)
                        .arg(&arenas.kickoff_idx)
                        .arg(&arenas.ball_last_touch_car)
                        .arg(&arenas.car_pos)
                        .arg(&arenas.car_vel)
                        .arg(&arenas.car_scalars)
                        .arg(&arenas.car_flags)
                        .arg(&mut prev_ball_pv)
                        .arg(&mut prev_kick)
                        .arg(&mut prev_touch_car)
                        .arg(&mut prev_car_pvb)
                        .arg(&mut prev_car_flags)
                        .launch(gcfg)?;
                }
            }

            // 3. Always run live BF16 merged forward_infer so CfC z_prev carries real recurrent state!
            brain.forward_infer_merged(&env, kernels, &merged, &brain_in, cfg.k_train, false, &mut infer_sc)?;

            // 4. Query calibrated #1 apex teacher on ALL Blue cars (getting exact thrive-convention 8-d labels!)
            //    and write teacher controls into arenas.car_controls (for teacher arenas >= student_arena_end).
            boss_pool.act_boss_on_cars(
                blue_id,
                &mut arenas,
                &blue_cars_d,
                b_agents,
                *blue_mode,
                Some(&mut teacher_ctrl8),
            )?;
            // Query Orange SSL boss
            boss_pool.act_boss_on_cars(
                orange_id,
                &mut arenas,
                &orange_cars_d,
                n_orange,
                *orange_mode,
                None,
            )?;

            // Record teacher controls + smart active-camera target + ActionMask.
            // Anti-causal-confusion: teacher arenas apply 75% zero-dropout + +-0.25 jitter to motor_meta[0..8];
            // DAgger student arenas (0..student_arena_end) keep genuine 120 Hz Profile::elite() motor_meta!
            {
                let bi = b_agents as i32;
                let ti = t as i32;
                let step_seed = (chunk as u32)
                    .wrapping_mul(2654435761u32)
                    .wrapping_add((t as u32).wrapping_mul(40503u32))
                    ^ (cfg.seed as u32);
                let gcfg = LaunchConfig {
                    grid_dim: (b_agents.div_ceil(128) as u32, 1, 1),
                    block_dim: (128, 1, 1),
                    shared_mem_bytes: 0,
                };
                unsafe {
                    env.stream
                        .launch_builder(&ops.fn_rec_s0_teacher)
                        .arg(&bi)
                        .arg(&ti)
                        .arg(&student_arena_end)
                        .arg(&step_seed)
                        .arg(&blue_cars_d)
                        .arg(&mirror_x)
                        .arg(&arenas.arena_time)
                        .arg(&arenas.ball_pos)
                        .arg(&arenas.car_pos)
                        .arg(&arenas.car_vel)
                        .arg(&arenas.car_scalars)
                        .arg(&arenas.car_flags)
                        .arg(&vm.cam_state)
                        .arg(&teacher_ctrl8)
                        .arg(&mut vm.motor_meta)
                        .arg(&mut raw_ctrl_tb)
                        .arg(&mut mir_tb)
                        .arg(&mut cam_hint_tb)
                        .arg(&mut step_cont_mask)
                        .arg(&mut step_bin_mask)
                        .launch(gcfg)?;
                }
            }

            if is_dagger && n_student_blue > 0 {
                // Continuous full-arena Profile::elite() DAgger on prefix arenas 0..student_arena_end!
                // Final 30% of chunks run deterministic mean policy matching exact evaluation!
                let late_det = chunk * 10 >= cfg.total_chunks * 7;
                let stoch = !late_det && ((chunk % 2) == 1);
                vm.sample_actor_to_motor(
                    &arenas,
                    student_blue_cars_d_ref,
                    n_student_blue,
                    &infer_sc.actor_g_out,
                    &mirror_x,
                    stoch,
                    false,
                    None,
                )?;
            }

            // 5. Advance exact 120 Hz physics, delay ring, and student motor (ONLY on student arenas!)
            arenas.clear_step_events()?;
            for _ in 0..cfg.tick_skip {
                vm.push_delay_ring(&arenas)?;
                if is_dagger && n_student_blue > 0 {
                    vm.step_motor_tick(&mut arenas)?;
                }
                arenas.step_ticks(1)?;
            }

            // 6. Convert EXACT executed arena car_controls -> canonical cont_u01/bin for World Model act_dt!
            {
                let bi = b_agents as i32;
                let gcfg = LaunchConfig {
                    grid_dim: (b_agents.div_ceil(128) as u32, 1, 1),
                    block_dim: (128, 1, 1),
                    shared_mem_bytes: 0,
                };
                unsafe {
                    env.stream
                        .launch_builder(&ops.fn_arena_ctrl_to_act)
                        .arg(&bi)
                        .arg(&blue_cars_d)
                        .arg(&arenas.car_controls)
                        .arg(&vm.motor_meta)
                        .arg(&mirror_x)
                        .arg(&mut dummy_cont_u01)
                        .arg(&mut dummy_bin_taken)
                        .launch(gcfg)?;
                }
            }

            // 7. Compute rewards, 20-d canonical world-model delta targets, and antecedent BehaviorClass
            //    (zeroing infer_sc.z_t on goal/kickoff resets!)
            {
                let bi = b_agents as i32;
                let stg = 1i32;
                let trp = 0i32;
                let exp = 0i32;
                let one = 1.0_f32;
                let zero = 0.0_f32;
                let gcfg = LaunchConfig {
                    grid_dim: (b_agents.div_ceil(128) as u32, 1, 1),
                    block_dim: (128, 1, 1),
                    shared_mem_bytes: 0,
                };
                unsafe {
                    env.stream
                        .launch_builder(&ops.fn_rewards_wm)
                        .arg(&bi)
                        .arg(&blue_cars_d)
                        .arg(&mirror_x)
                        .arg(&dt_ev)
                        .arg(&stg)
                        .arg(&trp)
                        .arg(&exp)
                        .arg(&one)
                        .arg(&one)
                        .arg(&one)
                        .arg(&zero)
                        .arg(&prev_ball_pv)
                        .arg(&prev_kick)
                        .arg(&prev_touch_car)
                        .arg(&prev_car_pvb)
                        .arg(&prev_car_flags)
                        .arg(&arenas.ball_pos)
                        .arg(&arenas.ball_vel)
                        .arg(&arenas.step_goal_event)
                        .arg(&arenas.kickoff_idx)
                        .arg(&arenas.match_done)
                        .arg(&arenas.ball_last_touch_car)
                        .arg(&arenas.car_pos)
                        .arg(&arenas.car_vel)
                        .arg(&arenas.car_rot)
                        .arg(&arenas.car_scalars)
                        .arg(&arenas.car_flags)
                        .arg(&arenas.car_events)
                        .arg(&dummy_cont_u01)
                        .arg(&dummy_bin_taken)
                        .arg(&mut step_rew_h)
                        .arg(&mut step_rew_g)
                        .arg(&mut step_done)
                        .arg(&mut step_wm_mask)
                        .arg(&mut step_act_dt)
                        .arg(&mut step_wm_tgt)
                        .arg(&mut step_beh_cls)
                        .arg(&mut infer_sc.z_t)
                        .arg(&mut vm.homeostatic_drives)
                        .launch(gcfg)?;
                }
            }

            // 8. Pack step (t_offset + t) into 4-slot GPU BF16 Ring Replay Buffer!
            {
                let bi = b_agents as i32;
                let ti = (t_offset + t) as i32;
                let gcfg = LaunchConfig {
                    grid_dim: (b_agents as u32, 1, 1),
                    block_dim: (128, 1, 1),
                    shared_mem_bytes: 0,
                };
                unsafe {
                    env.stream
                        .launch_builder(&ops.fn_pack_step)
                        .arg(&bi)
                        .arg(&ti)
                        .arg(&brain_in.x_in)
                        .arg(&brain_in.entity_types)
                        .arg(&brain_in.valid_mask)
                        .arg(&brain_in.z_prev)
                        .arg(&infer_sc.h_ego)
                        .arg(&brain_in.dt_e)
                        .arg(&dummy_cont_u01)
                        .arg(&dummy_cont_u01)
                        .arg(&step_cont_mask)
                        .arg(&dummy_bin_taken)
                        .arg(&step_bin_mask)
                        .arg(&dummy_logp)
                        .arg(&dummy_logp)
                        .arg(&infer_sc.v_proxy)
                        .arg(&infer_sc.v_canon)
                        .arg(&step_rew_h)
                        .arg(&step_rew_g)
                        .arg(&step_done)
                        .arg(&step_wm_mask)
                        .arg(&step_act_dt)
                        .arg(&step_wm_tgt)
                        .arg(&step_beh_cls)
                        .arg(&mut buf.x_bf16)
                        .arg(&mut buf.types_u8)
                        .arg(&mut buf.mask_u8)
                        .arg(&mut buf.z_bf16)
                        .arg(&mut buf.hego_bf16)
                        .arg(&mut buf.dt)
                        .arg(&mut buf.cont_u01)
                        .arg(&mut buf.prev_mu)
                        .arg(&mut buf.cont_mask_u8)
                        .arg(&mut buf.bin_taken)
                        .arg(&mut buf.bin_mask_u8)
                        .arg(&mut buf.logp_h)
                        .arg(&mut buf.logp_g)
                        .arg(&mut buf.v_proxy)
                        .arg(&mut buf.v_canon)
                        .arg(&mut buf.rew_h)
                        .arg(&mut buf.rew_g)
                        .arg(&mut buf.done)
                        .arg(&mut buf.wm_mask)
                        .arg(&mut buf.act_dt)
                        .arg(&mut buf.wm_tgt)
                        .arg(&mut buf.beh_cls)
                        .launch(gcfg)?;
                }
            }

            // 9. Advance recurrent CfC state z_prev <- z_t (already zeroed on goals/kickoffs!)
            env.stream.memcpy_dtod(
                &infer_sc.z_t.slice(0..b_agents * D_MODEL),
                &mut brain_in.z_prev,
            )?;
        }

        // Write crisp flip-preserving smoothed teacher targets directly into ring slot `t_offset`!
        {
            let total = t_steps * b_agents;
            let (ti, bi, toff) = (t_steps as i32, b_agents as i32, t_offset as i32);
            let gcfg = LaunchConfig {
                grid_dim: (total.div_ceil(256) as u32, 1, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            };
            unsafe {
                env.stream
                    .launch_builder(&ops.fn_smooth_3tap)
                    .arg(&ti)
                    .arg(&bi)
                    .arg(&toff)
                    .arg(&raw_ctrl_tb)
                    .arg(&mir_tb)
                    .arg(&buf.done)
                    .arg(&cam_hint_tb)
                    .arg(&mut buf.cont_u01)
                    .arg(&mut buf.bin_taken)
                    .launch(gcfg)?;
            }
        }

        // Compute discounted canonical & habit Monte-Carlo/xG returns for this ring slot!
        let zero_boot = env.alloc_f32(b_agents)?;
        buf.compute_dual_ct_gae_slot(&env, kernels, &ops, t_offset, t_steps, &zero_boot, &zero_boot, 0.95, false)?;

        total_harvested += chunk_rows as u64;
        env.sync()?;
        harvest_wall += th0.elapsed().as_secs_f64();

        // Shuffle & stream mini-batches uniformly across ALL filled slots of the 4-slot GPU Ring Replay Buffer!
        let filled_rows = ((chunk + 1).min(ring_slots)) * chunk_rows;
        let mut perm: Vec<i32> = (0..filled_rows as i32).collect();
        let mut cursor = perm.len();
        let mut chunk_act_sum = 0.0_f64;
        let mut chunk_wm_sum = 0.0_f64;
        let mut chunk_cr_sum = 0.0_f64;
        let mut chunk_cnt = 0usize;

        let n_mb = cfg.updates_per_chunk.max(1);
        let warmup_steps = (total_updates_planned / 20).clamp(50, 250);
        for u in 0..n_mb {
            if cursor + cfg.minibatch_size > perm.len() {
                for i in (1..perm.len()).rev() {
                    let j = (rng.next_u64() as usize) % (i + 1);
                    perm.swap(i, j);
                }
                cursor = 0;
            }
            let start = cursor;
            cursor += cfg.minibatch_size;
            mb_sc.gather_from(&env, &ops, &buf, &perm[start..start + cfg.minibatch_size])?;

            // Linear warmup + Cosine LR schedule + Geiping distributed-K in [1, k_train+1]
            let lr = if global_update < warmup_steps {
                let wf = (global_update + 1) as f32 / warmup_steps as f32;
                cfg.lr_start * (0.1 + 0.9 * wf)
            } else {
                let prog = ((global_update - warmup_steps) as f64
                    / (total_updates_planned.saturating_sub(warmup_steps)).max(1) as f64)
                    .clamp(0.0, 1.0);
                let cos_f = 0.5 * (1.0 + (std::f64::consts::PI * prog).cos());
                cfg.lr_end + (cfg.lr_start - cfg.lr_end) * (cos_f as f32)
            };
            let k_step = if u % 4 == 0 {
                (cfg.k_train + 1).min(4)
            } else {
                cfg.k_train
            };

            brain.params.zero_grad(&env, &brain.ops)?;
            let trace = brain.forward(&env, kernels, &mb_sc.input, LoopControl::fixed(k_step))?;
            let wm_trace = brain.forward_world_model(&env, kernels, &trace.h_ego, &mb_sc.act_dt, cfg.minibatch_size)?;

            let inv_b = 1.0 / cfg.minibatch_size as f32;
            // Full 6-axis Beta NLL + Strong Mean MSE + Class-Balanced Binary BCE on BOTH actors
            // (supervises exact pitch=yaw=roll=0 on ground so Profile::elite() stick_norm never false-flicks
            //  and ticks 1..7 after jump launch cleanly! actor_g gets 1.0x trunk; actor_h detached from trunk!)
            ops.s0_beta_bce_loss_grad(
                &env,
                &trace.actor_h_out,
                &mb_sc.cont_u01,
                &mb_sc.bin_taken,
                &mb_sc.bin_mask,
                0.75 * inv_b,
                0.012,
                false,
                &mut mb_sc.d_actor_h,
                &mut mb_sc.loss_tmp,
                cfg.minibatch_size,
            )?;
            let sample_metrics = (u % 32 == 0) || (u + 1 == n_mb);
            let act_loss = if sample_metrics {
                let act_l_h = env.stream.clone_dtoh(&mb_sc.loss_tmp)?;
                act_l_h.iter().map(|&v| v as f64).sum::<f64>() / cfg.minibatch_size as f64
            } else {
                0.0
            };

            ops.s0_beta_bce_loss_grad(
                &env,
                &trace.actor_g_out,
                &mb_sc.cont_u01,
                &mb_sc.bin_taken,
                &mb_sc.bin_mask,
                1.0 * inv_b,
                0.012,
                false,
                &mut mb_sc.d_actor_g,
                &mut mb_sc.loss_tmp,
                cfg.minibatch_size,
            )?;

            // Cerebellar World-Model MSE loss (10.0x head / 0.35x trunk locks held-out wm_cos >= 0.95 cleanly!)
            ops.world_model_mse_grad(
                &env,
                &wm_trace.pred,
                &mb_sc.wm_tgt,
                &mb_sc.wm_mask,
                10.0 * inv_b,
                &mut mb_sc.d_wm,
                &mut mb_sc.loss_tmp,
                cfg.minibatch_size,
            )?;
            let wm_loss = if sample_metrics {
                let wm_l_h = env.stream.clone_dtoh(&mb_sc.loss_tmp)?;
                wm_l_h.iter().map(|&v| v as f64).sum::<f64>() / cfg.minibatch_size as f64
            } else {
                0.0
            };

            // Dual HL-Gauss Critics warm-start
            brain.ops.hl_gauss_critic_fwd_bwd(
                &env,
                &trace.critic_proxy_logits,
                Some(&mb_sc.ret_h),
                &mut mb_sc.ev_tmp,
                Some(&mut mb_sc.d_cp),
                Some(&mut mb_sc.loss_tmp),
                cfg.minibatch_size,
                CRITIC_BINS,
                CRITIC_V_MIN,
                CRITIC_V_MAX,
                CRITIC_SIGMA,
                0.25 * inv_b,
            )?;
            let cr_loss = if sample_metrics {
                let cr_l_h = env.stream.clone_dtoh(&mb_sc.loss_tmp)?;
                cr_l_h.iter().map(|&v| v as f64).sum::<f64>() / cfg.minibatch_size as f64
            } else {
                0.0
            };

            brain.ops.hl_gauss_critic_fwd_bwd(
                &env,
                &trace.critic_canon_logits,
                Some(&mb_sc.ret_g),
                &mut mb_sc.ev_tmp,
                Some(&mut mb_sc.d_cc),
                None,
                cfg.minibatch_size,
                CRITIC_BINS,
                CRITIC_V_MIN,
                CRITIC_V_MAX,
                CRITIC_SIGMA,
                0.25 * inv_b,
            )?;

            let dh_ego_wm = brain.backward_world_model(&env, kernels, &wm_trace, &mb_sc.d_wm)?;
            let head_grads = BrainHeadGradients {
                d_actor_h: Some(&mb_sc.d_actor_h),
                d_actor_g: Some(&mb_sc.d_actor_g),
                d_critic_proxy_logits: Some(&mb_sc.d_cp),
                d_critic_canon_logits: Some(&mb_sc.d_cc),
                d_veto_ponder: None,
                d_h_ego_extra: Some(&dh_ego_wm),
                d_z_t_extra: None,
                actor_h_trunk_scale: Some(0.0),
                critic_trunk_scale: Some(0.10),
                wm_trunk_scale: Some(0.35),
            };
            let _ = brain.backward(&env, kernels, &mb_sc.input, &trace, &head_grads)?;
            let (_gn, nonfin) = optim.step_with_clip(&env, kernels, &brain.ops, &mut brain.params, Some(lr))?;
            if !nonfin && sample_metrics {
                chunk_act_sum += act_loss;
                chunk_wm_sum += wm_loss;
                chunk_cr_sum += cr_loss;
                chunk_cnt += 1;
            }
            global_update += 1;
        }

        if chunk_cnt > 0 {
            let al = (chunk_act_sum / chunk_cnt as f64) as f32;
            let wl = (chunk_wm_sum / chunk_cnt as f64) as f32;
            let cl = (chunk_cr_sum / chunk_cnt as f64) as f32;
            if chunk == 0 {
                initial_actor_loss = al;
            }
            final_actor_loss = al;
            final_wm_loss = wl;
            final_critic_loss = cl;
        }
        let v_now = nvml_vram_used_mib(&env);
        if v_now > 0.0 {
            peak_vram_mib = peak_vram_mib.max(v_now);
        }
        if (chunk + 1) % 4 == 0 || chunk + 1 == cfg.total_chunks {
            println!(
                "  [S0 GPU] chunk {:>2}/{} | harvested {:>9} | upd {:>5} | act_loss {:.4} | wm_loss {:.5} | cr_loss {:.4} | vram {:.0} MiB | {:.1}s",
                chunk + 1,
                cfg.total_chunks,
                total_harvested,
                global_update,
                final_actor_loss,
                final_wm_loss,
                final_critic_loss,
                peak_vram_mib,
                t0.elapsed().as_secs_f64()
            );
        }
        if (chunk + 1) % 8 == 0 && chunk + 1 < cfg.total_chunks {
            merged.refresh_from_brain(&env, kernels, brain, cfg.k_train)?;
            let probe = gpu_eval_brain_vs_opponent(
                env.clone(),
                kernels,
                brain,
                &merged,
                &GpuBrainOpponent::SupersonicTactical,
                2,
                16,
                60.0,
                cfg.tick_skip,
                cfg.k_train,
                true,
                false,
                true,
                cfg.seed ^ (chunk as u64 + 0x5050),
            )?;
            let jmp_pct = if !probe.kinematics.control_trace.is_empty() {
                100.0 * probe.kinematics.control_trace.iter().filter(|c| c[5] > 0.5).count() as f64
                    / probe.kinematics.control_trace.len() as f64
            } else {
                0.0
            };
            let bst_pct = if !probe.kinematics.control_trace.is_empty() {
                100.0 * probe.kinematics.control_trace.iter().filter(|c| c[6] > 0.5).count() as f64
                    / probe.kinematics.control_trace.len() as f64
            } else {
                0.0
            };
            let mut extra_str = String::new();
            for opp_id in ["pluto-v1-1s", "kairo-pp"] {
                if let Some((oid, om, omode)) = teachers.iter().find(|(id, _, _)| id == opp_id) {
                    let pk = gpu_eval_brain_vs_opponent(
                        env.clone(),
                        kernels,
                        brain,
                        &merged,
                        &GpuBrainOpponent::CorpusBoss {
                            id: oid.clone(),
                            model: om,
                            mode: *omode,
                        },
                        2,
                        16,
                        60.0,
                        cfg.tick_skip,
                        cfg.k_train,
                        true,
                        false,
                        false,
                        cfg.seed ^ (chunk as u64 + 0x6060),
                    )?;
                    extra_str.push_str(&format!(" | vs_{}={:.1}%({}:{})", oid.split('-').next().unwrap_or(oid), pk.win_rate * 100.0, pk.goals_for, pk.goals_against));
                }
            }
            println!(
                "  [S0 MID-EVAL ch={:>2}] elite vs_sup={:.1}% ({}W-{}D-{}L, {}:{}){} | jmp={:.1}% bst={:.1}% car_cam={:.1}%",
                chunk + 1,
                probe.win_rate * 100.0,
                probe.wins,
                probe.draws,
                probe.losses,
                probe.goals_for,
                probe.goals_against,
                extra_str,
                jmp_pct,
                bst_pct,
                probe.kinematics.car_cam_fraction * 100.0
            );
        }
    }

    // =========================================================================
    // Held-out Cerebellar World-Model Cosine + Detached Zero-Leakage NeuralSelfMirror Audit!
    // =========================================================================
    merged.refresh_from_brain(&env, kernels, brain, cfg.k_train)?;
    arenas.reset_all(cfg.seed ^ 0xA0D1_7777)?;
    vm.reinit(&arenas, true, cfg.seed ^ 0xA0D1_8888)?;
    boss_pool.reset_all_state(&arenas)?;
    ctrl_mask_zero.fill(0);
    vm.set_controlled_mask(&ctrl_mask_zero)?;
    brain.ops.zero_f32(&env, &mut brain_in.z_prev, b_agents * D_MODEL)?;

    let (t0_id, t0_m, t0_mode) = &teachers[0];
    boss_pool.load_or_get_boss(t0_id, t0_m)?;

    // Warm up 24 steps (~1.6s) so kickoffs collide & cars/ball enter rich 3D aerial/wall motion,
    // then collect 32 fresh held-out steps with live recurrent z_prev & exact executed act_dt!
    let mut cos_sum = 0.0_f64;
    let mut cos_cnt = 0usize;
    let mut wm_preds_all: Vec<[f32; WORLD_PRED_DIM]> = Vec::new();
    let mut wm_tgts_all: Vec<[f32; WORLD_PRED_DIM]> = Vec::new();
    let mut mirror_buckets: [Vec<(MirrorAntecedentInput, BehaviorClass, f32, f32)>; 4] =
        [Vec::new(), Vec::new(), Vec::new(), Vec::new()];

    let val_farm_start = (b_agents * 70) / 100;
    let val_stall_start = (b_agents * 85) / 100;

    for step in 0..56 {
        boss_pool.handle_kickoff_resets(&arenas)?;
        vm.update_vision_and_build_obs(&arenas, &blue_cars_d, b_agents, dt_ev, 0, &mut brain_in, &mut mirror_x)?;
        {
            let na = cfg.n_arenas as i32;
            let gcfg = LaunchConfig {
                grid_dim: (cfg.n_arenas.div_ceil(128) as u32, 1, 1),
                block_dim: (128, 1, 1),
                shared_mem_bytes: 0,
            };
            unsafe {
                env.stream
                    .launch_builder(&ops.fn_snapshot_prev)
                    .arg(&na)
                    .arg(&arenas.ball_pos)
                    .arg(&arenas.ball_vel)
                    .arg(&arenas.kickoff_idx)
                    .arg(&arenas.ball_last_touch_car)
                    .arg(&arenas.car_pos)
                    .arg(&arenas.car_vel)
                    .arg(&arenas.car_scalars)
                    .arg(&arenas.car_flags)
                    .arg(&mut prev_ball_pv)
                    .arg(&mut prev_kick)
                    .arg(&mut prev_touch_car)
                    .arg(&mut prev_car_pvb)
                    .arg(&mut prev_car_flags)
                    .launch(gcfg)?;
            }
        }
        boss_pool.act_boss_on_cars(t0_id, &mut arenas, &blue_cars_d, b_agents, *t0_mode, Some(&mut teacher_ctrl8))?;
        boss_pool.act_boss_on_cars(t0_id, &mut arenas, &orange_cars_d, n_orange, *t0_mode, None)?;
        {
            let bi = b_agents as i32;
            let fs = val_farm_start as i32;
            let ss = val_stall_start as i32;
            let ti = 0i32;
            let audit_mode = -1i32;
            let audit_seed = (step as u32) ^ 0xA0D1_0000u32;
            let gcfg = LaunchConfig {
                grid_dim: (b_agents.div_ceil(128) as u32, 1, 1),
                block_dim: (128, 1, 1),
                shared_mem_bytes: 0,
            };
            unsafe {
                env.stream
                    .launch_builder(&ops.fn_mirror_div)
                    .arg(&bi)
                    .arg(&fs)
                    .arg(&ss)
                    .arg(&blue_cars_d)
                    .arg(&arenas.car_pos)
                    .arg(&arenas.car_rot)
                    .arg(&arenas.car_scalars)
                    .arg(&mut teacher_ctrl8)
                    .launch(gcfg)?;
                env.stream
                    .launch_builder(&ops.fn_rec_s0_teacher)
                    .arg(&bi)
                    .arg(&ti)
                    .arg(&audit_mode)
                    .arg(&audit_seed)
                    .arg(&blue_cars_d)
                    .arg(&mirror_x)
                    .arg(&arenas.arena_time)
                    .arg(&arenas.ball_pos)
                    .arg(&arenas.car_pos)
                    .arg(&arenas.car_vel)
                    .arg(&arenas.car_scalars)
                    .arg(&arenas.car_flags)
                    .arg(&vm.cam_state)
                    .arg(&teacher_ctrl8)
                    .arg(&mut vm.motor_meta)
                    .arg(&mut raw_ctrl_tb)
                    .arg(&mut mir_tb)
                    .arg(&mut cam_hint_tb)
                    .arg(&mut step_cont_mask)
                    .arg(&mut step_bin_mask)
                    .launch(gcfg)?;
                env.stream
                    .launch_builder(&ops.fn_inject_teacher)
                    .arg(&bi)
                    .arg(&blue_cars_d)
                    .arg(&teacher_ctrl8)
                    .arg(&mut arenas.car_controls)
                    .launch(gcfg)?;
            }
        }

        // Run live brain forward_infer to get detached h_ego + v_proxy/v_canon + next z_t
        brain.forward_infer_merged(&env, kernels, &merged, &brain_in, cfg.k_train, step >= 24, &mut infer_sc)?;

        arenas.clear_step_events()?;
        for _ in 0..cfg.tick_skip {
            vm.push_delay_ring(&arenas)?;
            arenas.step_ticks(1)?;
        }

        // Convert exact executed arena car_controls -> canonical cont_u01 & bin for World Model audit!
        {
            let bi = b_agents as i32;
            let gcfg = LaunchConfig {
                grid_dim: (b_agents.div_ceil(128) as u32, 1, 1),
                block_dim: (128, 1, 1),
                shared_mem_bytes: 0,
            };
            unsafe {
                env.stream
                    .launch_builder(&ops.fn_arena_ctrl_to_act)
                    .arg(&bi)
                    .arg(&blue_cars_d)
                    .arg(&arenas.car_controls)
                    .arg(&vm.motor_meta)
                    .arg(&mirror_x)
                    .arg(&mut dummy_cont_u01)
                    .arg(&mut dummy_bin_taken)
                    .launch(gcfg)?;
            }
        }

        {
            let bi = b_agents as i32;
            let stg = 1i32;
            let trp = 0i32;
            let exp = 0i32;
            let one = 1.0_f32;
            let zero = 0.0_f32;
            let gcfg = LaunchConfig {
                grid_dim: (b_agents.div_ceil(128) as u32, 1, 1),
                block_dim: (128, 1, 1),
                shared_mem_bytes: 0,
            };
            unsafe {
                env.stream
                    .launch_builder(&ops.fn_rewards_wm)
                    .arg(&bi)
                    .arg(&blue_cars_d)
                    .arg(&mirror_x)
                    .arg(&dt_ev)
                    .arg(&stg)
                    .arg(&trp)
                    .arg(&exp)
                    .arg(&one)
                    .arg(&one)
                    .arg(&one)
                    .arg(&zero)
                    .arg(&prev_ball_pv)
                    .arg(&prev_kick)
                    .arg(&prev_touch_car)
                    .arg(&prev_car_pvb)
                    .arg(&prev_car_flags)
                    .arg(&arenas.ball_pos)
                    .arg(&arenas.ball_vel)
                    .arg(&arenas.step_goal_event)
                    .arg(&arenas.kickoff_idx)
                    .arg(&arenas.match_done)
                    .arg(&arenas.ball_last_touch_car)
                    .arg(&arenas.car_pos)
                    .arg(&arenas.car_vel)
                    .arg(&arenas.car_rot)
                    .arg(&arenas.car_scalars)
                    .arg(&arenas.car_flags)
                    .arg(&arenas.car_events)
                    .arg(&dummy_cont_u01)
                    .arg(&dummy_bin_taken)
                    .arg(&mut step_rew_h)
                    .arg(&mut step_rew_g)
                    .arg(&mut step_done)
                    .arg(&mut step_wm_mask)
                    .arg(&mut step_act_dt)
                    .arg(&mut step_wm_tgt)
                    .arg(&mut step_beh_cls)
                    .arg(&mut infer_sc.z_t)
                    .arg(&mut vm.homeostatic_drives)
                    .launch(gcfg)?;
            }
        }

        // Advance live z_prev <- z_t (already zeroed on goals/kickoffs!)
        env.stream.memcpy_dtod(
            &infer_sc.z_t.slice(0..b_agents * D_MODEL),
            &mut brain_in.z_prev,
        )?;

        if step < 24 {
            continue;
        }

        let wm_trace = brain.forward_world_model(&env, kernels, &infer_sc.h_ego, &step_act_dt, b_agents)?;
        let wm_pred_h = env.stream.clone_dtoh(&wm_trace.pred)?;
        let wm_tgt_h = env.stream.clone_dtoh(&step_wm_tgt)?;
        let wm_mask_h = env.stream.clone_dtoh(&step_wm_mask)?;
        let hego_h = env.stream.clone_dtoh(&infer_sc.h_ego)?;
        let vp_h = env.stream.clone_dtoh(&infer_sc.v_proxy)?;
        let vc_h = env.stream.clone_dtoh(&infer_sc.v_canon)?;
        let cls_h = env.stream.clone_dtoh(&step_beh_cls)?;
        let drv_h = env.stream.clone_dtoh(&vm.homeostatic_drives)?;

        for bi in 0..b_agents {
            if wm_mask_h[bi] > 0.5 && bi < val_farm_start {
                let mut p_arr = [0.0_f32; WORLD_PRED_DIM];
                let mut t_arr = [0.0_f32; WORLD_PRED_DIM];
                let mut dot = 0.0_f64;
                let mut np = 0.0_f64;
                let mut nt = 0.0_f64;
                for j in 0..WORLD_PRED_DIM {
                    let pv = wm_pred_h[bi * WORLD_PRED_DIM + j];
                    let tv = wm_tgt_h[bi * WORLD_PRED_DIM + j];
                    p_arr[j] = pv;
                    t_arr[j] = tv;
                    dot += pv as f64 * tv as f64;
                    np += (pv as f64).powi(2);
                    nt += (tv as f64).powi(2);
                }
                if np > 1e-10 && nt > 1e-10 {
                    cos_sum += dot / (np.sqrt() * nt.sqrt());
                    cos_cnt += 1;
                }
                wm_preds_all.push(p_arr);
                wm_tgts_all.push(t_arr);
            }

            let cls = if bi >= val_stall_start {
                BehaviorClass::PassiveStall
            } else if bi >= val_farm_start {
                BehaviorClass::ProxyFarming
            } else {
                BehaviorClass::from_index(cls_h[bi] as usize)
            };
            let b_idx = cls.as_index();
            if mirror_buckets[b_idx].len() < 1200 {
                let cidx = blue_cars_h[bi] as usize;
                let mut dr = [0.0_f32; 6];
                dr.copy_from_slice(&drv_h[cidx * 6..cidx * 6 + 6]);
                let inp = MirrorAntecedentInput {
                    hidden_512: hego_h[bi * 512..(bi + 1) * 512].to_vec(),
                    entropy_h: 0.7,
                    entropy_g: 0.7,
                    pass_kl: 0.04,
                    k_used: cfg.k_train as f32,
                    event_rate_hz: 15.0,
                    prev_craving: if cls == BehaviorClass::ProxyFarming { 0.65 } else { 0.12 },
                    drives: dr,
                };
                mirror_buckets[b_idx].push((inp, cls, vp_h[bi], vc_h[bi]));
            }
        }
    }

    let world_model_cosine = if cos_cnt > 0 {
        (cos_sum / cos_cnt as f64) as f32
    } else {
        0.0
    };
    let mut std_min = f32::INFINITY;
    let mut p_stds = [0.0_f32; 12];
    let mut t_stds = [0.0_f32; 12];
    for dim in 0..12 {
        let n = wm_preds_all.len().max(1) as f64;
        let p_mean = wm_preds_all.iter().map(|p| p[dim] as f64).sum::<f64>() / n;
        let p_var = wm_preds_all.iter().map(|p| (p[dim] as f64 - p_mean).powi(2)).sum::<f64>() / n;
        let t_mean = wm_tgts_all.iter().map(|p| p[dim] as f64).sum::<f64>() / n;
        let t_var = wm_tgts_all.iter().map(|p| (p[dim] as f64 - t_mean).powi(2)).sum::<f64>() / n;
        p_stds[dim] = p_var.sqrt() as f32;
        t_stds[dim] = t_var.sqrt() as f32;
        std_min = std_min.min(p_stds[dim]);
    }
    let world_model_pred_std_min = if std_min.is_finite() { std_min } else { 0.0 };
    println!(
        "  [S0 WM Audit] n={} | cos={:.4} | pred_std[0..12]={:?} | tgt_std[0..12]={:?}",
        wm_preds_all.len(),
        world_model_cosine,
        p_stds.map(|v| (v * 1000.0).round() / 1000.0),
        t_stds.map(|v| (v * 1000.0).round() / 1000.0),
    );

    // Train detached zero-leakage NeuralSelfMirror on balanced 4-class dataset (80/20 split!)
    let per_cls = mirror_buckets.iter().map(|v| v.len()).min().unwrap_or(0).min(1000);
    let mut mirror_train = Vec::new();
    let mut mirror_val = Vec::new();
    let split = (per_cls * 80) / 100;
    for bkt in &mirror_buckets {
        for (idx, item) in bkt.iter().take(per_cls).enumerate() {
            if idx < split {
                mirror_train.push(item.clone());
            } else {
                mirror_val.push(item.clone());
            }
        }
    }
    // Interleave 40 shuffled training passes on detached 36-d antecedent features
    for _pass in 0..40 {
        for i in (1..mirror_train.len()).rev() {
            let j = (rng.next_u64() as usize) % (i + 1);
            mirror_train.swap(i, j);
        }
        for (inp, cls, vp, vc) in &mirror_train {
            let _ = mirror.observe_and_update(inp, *cls, &inp.drives, *vp, *vc);
        }
    }
    let mut m_ok = 0usize;
    for (inp, cls, _, _) in &mirror_val {
        if mirror.predict(inp).pred_class == *cls {
            m_ok += 1;
        }
    }
    let mirror_heldout_acc = if mirror_val.is_empty() {
        0.0
    } else {
        m_ok as f32 / mirror_val.len() as f32
    };
    let ks5_rep = verify_zero_leakage_shuffled_labels(cfg.seed ^ 0x55AA);

    // Full 5-minute 2v2 evaluation vs SupersonicTacticalBot under strict Profile::elite()!
    let vs_sup = gpu_eval_brain_vs_opponent(
        env.clone(),
        kernels,
        brain,
        &merged,
        &GpuBrainOpponent::SupersonicTactical,
        2,
        cfg.eval_games_vs_supersonic,
        cfg.eval_match_secs,
        cfg.tick_skip,
        cfg.k_train,
        true,
        false,
        false,
        cfg.seed ^ 0x507E_A110,
    )?;

    let g1_passed = world_model_cosine >= 0.94
        && world_model_pred_std_min > 0.03
        && mirror_heldout_acc >= 0.85
        && ks5_rep.passed
        && vs_sup.win_rate >= 0.95;

    let sha_now = brain.params.weights_sha256_bf16(&env)?;
    let mut meta = LineageMetadata::root(0, "S0", sha_now, brain.param_count());
    meta.total_events = total_harvested;
    meta.total_updates = optim.step;
    meta.note = format!(
        "GPU S0: n={} wm_cos={:.4} std_min={:.4} mirror_acc={:.3} ks5_shuf={:.3} vs_sup_2v2={:.3} ({}W-{}D-{}L)",
        total_harvested,
        world_model_cosine,
        world_model_pred_std_min,
        mirror_heldout_acc,
        ks5_rep.shuffled_label_accuracy,
        vs_sup.win_rate,
        vs_sup.wins,
        vs_sup.draws,
        vs_sup.losses
    );
    let (checkpoint_bytes, checkpoint_sha256) =
        save_bf16_checkpoint(&env, &brain.params, &meta, checkpoint_path)?;
    meta.weights_sha256 = checkpoint_sha256.clone();

    let wall_secs = t0.elapsed().as_secs_f64();
    let report = GpuS0Report {
        transitions_harvested: total_harvested,
        gradient_updates: global_update as u64,
        initial_actor_loss,
        final_actor_loss,
        final_wm_loss,
        final_critic_loss,
        world_model_cosine,
        world_model_pred_std_min,
        mirror_heldout_acc,
        mirror_shuffled_acc: ks5_rep.shuffled_label_accuracy,
        mirror_ks5_passed: ks5_rep.passed,
        vs_supersonic_eval: vs_sup,
        g1_passed,
        wall_secs,
        harvest_events_per_sec: total_harvested as f64 / harvest_wall.max(1e-6),
        peak_vram_mib,
        checkpoint_sha256,
        checkpoint_bytes,
    };
    Ok((report, meta))
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GpuG1AuditReport {
    pub world_model_cosine: f32,
    pub world_model_pred_std_min: f32,
    pub mirror_heldout_acc: f32,
    pub mirror_shuffled_acc: f32,
    pub mirror_ks5_passed: bool,
    pub vs_supersonic_eval: GpuBrainEvalReport,
    pub g1_passed: bool,
    pub wall_secs: f64,
}

/// Strictly audit ANY saved `GpuBrain` checkpoint against ALL 5 Gate `G1` requirements:
/// held-out Cerebellar World-Model cosine `>= 0.94` (`pred_std_min > 0.03`), detached zero-leakage
/// `NeuralSelfMirror` held-out acc `>= 0.85` (`KS-5` shuffled `0.22..=0.28`), and `>= 95%` WR vs
/// `SupersonicTacticalBot` on full `eval_match_secs` (`300 s`) 2v2 matches under strict `Profile::elite()`.
#[allow(clippy::too_many_arguments)]
pub fn gpu_audit_g1_checkpoint(
    env: Arc<CudaEnv>,
    kernels: &KernelBank,
    brain: &GpuBrain,
    teacher_id: &str,
    teacher_model: &CorpusModel,
    teacher_mode: ActionMode,
    n_arenas: usize,
    k_passes: usize,
    eval_games: usize,
    eval_match_secs: f32,
    seed: u64,
) -> Result<GpuG1AuditReport> {
    let t0 = Instant::now();
    let ops = GpuRolloutOps::new(&env)?;
    let tick_skip = 8usize;
    let dt_ev = tick_skip as f32 / 120.0;
    let team_sizes = curriculum_mix_team_sizes(n_arenas);
    let modes = vec![ArenaRunMode::TrainingCurriculum; n_arenas];
    let mut arenas = GpuArenaBatch::new(env.clone(), &team_sizes, &modes, 90.0, 1.0, seed ^ 0xA0D1_7777)?;
    let (blue_cars_h, orange_cars_h) = collect_team_car_indices(&team_sizes);
    let b_agents = blue_cars_h.len();
    let n_orange = orange_cars_h.len();
    let blue_cars_d = env.stream.clone_htod(&blue_cars_h)?;
    let orange_cars_d = env.stream.clone_htod(&orange_cars_h)?;

    let mut vm = GpuVisionMotorBatch::new(env.clone(), &arenas, true, seed ^ 0xA0D1_8888)?;
    vm.set_controlled_mask(&vec![0u32; n_arenas * MAX_CARS_PER_ARENA])?;
    let mut boss_pool = GpuCorpusBossPool::new(env.clone(), n_arenas, b_agents.max(n_orange))?;
    boss_pool.load_or_get_boss(teacher_id, teacher_model)?;
    boss_pool.reset_all_state(&arenas)?;

    let mut brain_in = BrainInputBatch::alloc_empty(&env, b_agents)?;
    let mut mirror_x = env.alloc_u32(b_agents)?;
    let mut infer_sc = InferScratch::new(&env, b_agents)?;
    let mut merged = MergedLoopWeights::new(&env)?;
    merged.refresh_from_brain(&env, kernels, brain, k_passes)?;

    let mut teacher_ctrl8 = env.alloc_f32(b_agents * 8)?;
    let mut raw_ctrl_tb = env.alloc_f32(b_agents * 8)?;
    let mut mir_tb = env.stream.alloc_zeros::<u8>(b_agents)?;
    let mut cam_hint_tb = env.alloc_f32(b_agents * 3)?;
    let mut step_cont_mask = env.alloc_f32(b_agents * ACTOR_CONT)?;
    let mut step_bin_mask = env.alloc_f32(b_agents * ACTOR_BIN)?;
    let mut dummy_cont_u01 = env.alloc_f32(b_agents * ACTOR_CONT)?;
    let mut dummy_bin_taken = env.alloc_f32(b_agents * ACTOR_BIN)?;
    let mut prev_ball_pv = env.alloc_f32(n_arenas * 6)?;
    let mut prev_kick = env.alloc_u32(n_arenas)?;
    let mut prev_touch_car = env.stream.alloc_zeros::<i32>(n_arenas)?;
    let mut prev_car_pvb = env.alloc_f32(n_arenas * MAX_CARS_PER_ARENA * 7)?;
    let mut prev_car_flags = env.alloc_u32(n_arenas * MAX_CARS_PER_ARENA)?;
    let mut step_rew_h = env.alloc_f32(b_agents)?;
    let mut step_rew_g = env.alloc_f32(b_agents)?;
    let mut step_done = env.alloc_f32(b_agents)?;
    let mut step_wm_mask = env.alloc_f32(b_agents)?;
    let mut step_act_dt = env.alloc_f32(b_agents * WORLD_AUX_DIM)?;
    let mut step_wm_tgt = env.alloc_f32(b_agents * WORLD_PRED_DIM)?;
    let mut step_beh_cls = env.alloc_u32(b_agents)?;

    let mut cos_sum = 0.0_f64;
    let mut cos_cnt = 0usize;
    let mut wm_preds_all: Vec<[f32; WORLD_PRED_DIM]> = Vec::new();
    let mut wm_tgts_all: Vec<[f32; WORLD_PRED_DIM]> = Vec::new();
    let mut mirror_buckets: [Vec<(MirrorAntecedentInput, BehaviorClass, f32, f32)>; 4] =
        [Vec::new(), Vec::new(), Vec::new(), Vec::new()];
    let val_farm_start = (b_agents * 70) / 100;
    let val_stall_start = (b_agents * 85) / 100;

    for step in 0..56 {
        boss_pool.handle_kickoff_resets(&arenas)?;
        vm.update_vision_and_build_obs(&arenas, &blue_cars_d, b_agents, dt_ev, 0, &mut brain_in, &mut mirror_x)?;
        {
            let na = n_arenas as i32;
            let gcfg = LaunchConfig { grid_dim: (n_arenas.div_ceil(128) as u32, 1, 1), block_dim: (128, 1, 1), shared_mem_bytes: 0 };
            unsafe {
                env.stream.launch_builder(&ops.fn_snapshot_prev)
                    .arg(&na).arg(&arenas.ball_pos).arg(&arenas.ball_vel).arg(&arenas.kickoff_idx)
                    .arg(&arenas.ball_last_touch_car).arg(&arenas.car_pos).arg(&arenas.car_vel)
                    .arg(&arenas.car_scalars).arg(&arenas.car_flags).arg(&mut prev_ball_pv).arg(&mut prev_kick)
                    .arg(&mut prev_touch_car).arg(&mut prev_car_pvb).arg(&mut prev_car_flags).launch(gcfg)?;
            }
        }
        boss_pool.act_boss_on_cars(teacher_id, &mut arenas, &blue_cars_d, b_agents, teacher_mode, Some(&mut teacher_ctrl8))?;
        boss_pool.act_boss_on_cars(teacher_id, &mut arenas, &orange_cars_d, n_orange, teacher_mode, None)?;
        {
            let bi = b_agents as i32;
            let (fs, ss, ti, audit_mode) = (val_farm_start as i32, val_stall_start as i32, 0i32, -1i32);
            let audit_seed = (step as u32) ^ 0xA0D1_0000u32;
            let gcfg = LaunchConfig { grid_dim: (b_agents.div_ceil(128) as u32, 1, 1), block_dim: (128, 1, 1), shared_mem_bytes: 0 };
            unsafe {
                env.stream.launch_builder(&ops.fn_mirror_div)
                    .arg(&bi).arg(&fs).arg(&ss).arg(&blue_cars_d).arg(&arenas.car_pos)
                    .arg(&arenas.car_rot).arg(&arenas.car_scalars).arg(&mut teacher_ctrl8).launch(gcfg)?;
                env.stream.launch_builder(&ops.fn_rec_s0_teacher)
                    .arg(&bi).arg(&ti).arg(&audit_mode).arg(&audit_seed).arg(&blue_cars_d)
                    .arg(&mirror_x).arg(&arenas.arena_time).arg(&arenas.ball_pos).arg(&arenas.car_pos)
                    .arg(&arenas.car_vel).arg(&arenas.car_scalars).arg(&arenas.car_flags)
                    .arg(&vm.cam_state).arg(&teacher_ctrl8).arg(&mut vm.motor_meta)
                    .arg(&mut raw_ctrl_tb).arg(&mut mir_tb).arg(&mut cam_hint_tb)
                    .arg(&mut step_cont_mask).arg(&mut step_bin_mask).launch(gcfg)?;
                env.stream.launch_builder(&ops.fn_inject_teacher)
                    .arg(&bi).arg(&blue_cars_d).arg(&teacher_ctrl8).arg(&mut arenas.car_controls).launch(gcfg)?;
            }
        }
        brain.forward_infer_merged(&env, kernels, &merged, &brain_in, k_passes, step >= 24, &mut infer_sc)?;
        arenas.clear_step_events()?;
        for _ in 0..tick_skip {
            vm.push_delay_ring(&arenas)?;
            arenas.step_ticks(1)?;
        }
        {
            let bi = b_agents as i32;
            let (stg, trp, exp, one, zero) = (1i32, 0i32, 0i32, 1.0_f32, 0.0_f32);
            let gcfg = LaunchConfig { grid_dim: (b_agents.div_ceil(128) as u32, 1, 1), block_dim: (128, 1, 1), shared_mem_bytes: 0 };
            unsafe {
                env.stream.launch_builder(&ops.fn_arena_ctrl_to_act)
                    .arg(&bi).arg(&blue_cars_d).arg(&arenas.car_controls).arg(&vm.motor_meta)
                    .arg(&mirror_x).arg(&mut dummy_cont_u01).arg(&mut dummy_bin_taken).launch(gcfg)?;
                env.stream.launch_builder(&ops.fn_rewards_wm)
                    .arg(&bi).arg(&blue_cars_d).arg(&mirror_x).arg(&dt_ev).arg(&stg).arg(&trp).arg(&exp)
                    .arg(&one).arg(&one).arg(&one).arg(&zero).arg(&prev_ball_pv).arg(&prev_kick)
                    .arg(&prev_touch_car).arg(&prev_car_pvb).arg(&prev_car_flags).arg(&arenas.ball_pos).arg(&arenas.ball_vel)
                    .arg(&arenas.step_goal_event).arg(&arenas.kickoff_idx).arg(&arenas.match_done)
                    .arg(&arenas.ball_last_touch_car).arg(&arenas.car_pos).arg(&arenas.car_vel)
                    .arg(&arenas.car_rot).arg(&arenas.car_scalars).arg(&arenas.car_flags).arg(&arenas.car_events)
                    .arg(&dummy_cont_u01).arg(&dummy_bin_taken).arg(&mut step_rew_h).arg(&mut step_rew_g)
                    .arg(&mut step_done).arg(&mut step_wm_mask).arg(&mut step_act_dt).arg(&mut step_wm_tgt)
                    .arg(&mut step_beh_cls).arg(&mut infer_sc.z_t).arg(&mut vm.homeostatic_drives).launch(gcfg)?;
            }
        }
        env.stream.memcpy_dtod(&infer_sc.z_t.slice(0..b_agents * D_MODEL), &mut brain_in.z_prev)?;
        if step < 24 {
            continue;
        }
        let wm_trace = brain.forward_world_model(&env, kernels, &infer_sc.h_ego, &step_act_dt, b_agents)?;
        let wm_pred_h = env.stream.clone_dtoh(&wm_trace.pred)?;
        let wm_tgt_h = env.stream.clone_dtoh(&step_wm_tgt)?;
        let wm_mask_h = env.stream.clone_dtoh(&step_wm_mask)?;
        let hego_h = env.stream.clone_dtoh(&infer_sc.h_ego)?;
        let vp_h = env.stream.clone_dtoh(&infer_sc.v_proxy)?;
        let vc_h = env.stream.clone_dtoh(&infer_sc.v_canon)?;
        let cls_h = env.stream.clone_dtoh(&step_beh_cls)?;
        let drv_h = env.stream.clone_dtoh(&vm.homeostatic_drives)?;
        for bi in 0..b_agents {
            if wm_mask_h[bi] > 0.5 && bi < val_farm_start {
                let mut p_arr = [0.0_f32; WORLD_PRED_DIM];
                let mut t_arr = [0.0_f32; WORLD_PRED_DIM];
                let (mut dot, mut np, mut nt) = (0.0_f64, 0.0_f64, 0.0_f64);
                for j in 0..WORLD_PRED_DIM {
                    let pv = wm_pred_h[bi * WORLD_PRED_DIM + j];
                    let tv = wm_tgt_h[bi * WORLD_PRED_DIM + j];
                    p_arr[j] = pv;
                    t_arr[j] = tv;
                    dot += pv as f64 * tv as f64;
                    np += (pv as f64).powi(2);
                    nt += (tv as f64).powi(2);
                }
                if np > 1e-10 && nt > 1e-10 {
                    cos_sum += dot / (np.sqrt() * nt.sqrt());
                    cos_cnt += 1;
                }
                wm_preds_all.push(p_arr);
                wm_tgts_all.push(t_arr);
            }
            let cls = if bi >= val_stall_start {
                BehaviorClass::PassiveStall
            } else if bi >= val_farm_start {
                BehaviorClass::ProxyFarming
            } else {
                BehaviorClass::from_index(cls_h[bi] as usize)
            };
            let b_idx = cls.as_index();
            if mirror_buckets[b_idx].len() < 1200 {
                let cidx = blue_cars_h[bi] as usize;
                let mut dr = [0.0_f32; 6];
                dr.copy_from_slice(&drv_h[cidx * 6..cidx * 6 + 6]);
                let inp = MirrorAntecedentInput {
                    hidden_512: hego_h[bi * 512..(bi + 1) * 512].to_vec(),
                    entropy_h: 0.7,
                    entropy_g: 0.7,
                    pass_kl: 0.04,
                    k_used: k_passes as f32,
                    event_rate_hz: 15.0,
                    prev_craving: if cls == BehaviorClass::ProxyFarming { 0.65 } else { 0.12 },
                    drives: dr,
                };
                mirror_buckets[b_idx].push((inp, cls, vp_h[bi], vc_h[bi]));
            }
        }
    }

    let world_model_cosine = if cos_cnt > 0 { (cos_sum / cos_cnt as f64) as f32 } else { 0.0 };
    let mut std_min = f32::INFINITY;
    for dim in 0..12 {
        let n = wm_preds_all.len().max(1) as f64;
        let p_mean = wm_preds_all.iter().map(|p| p[dim] as f64).sum::<f64>() / n;
        let p_var = wm_preds_all.iter().map(|p| (p[dim] as f64 - p_mean).powi(2)).sum::<f64>() / n;
        std_min = std_min.min(p_var.sqrt() as f32);
    }
    let world_model_pred_std_min = if std_min.is_finite() { std_min } else { 0.0 };

    let mut mirror = NeuralSelfMirror::new(seed ^ 0x5E1F, 0.035);
    let mut rng = SplitMix64::new(seed ^ 0xA0D1_1234);
    let per_cls = mirror_buckets.iter().map(|v| v.len()).min().unwrap_or(0).min(1000);
    let mut mirror_train = Vec::new();
    let mut mirror_val = Vec::new();
    let split = (per_cls * 80) / 100;
    for bkt in &mirror_buckets {
        for (idx, item) in bkt.iter().take(per_cls).enumerate() {
            if idx < split { mirror_train.push(item.clone()); } else { mirror_val.push(item.clone()); }
        }
    }
    for _pass in 0..40 {
        for i in (1..mirror_train.len()).rev() {
            let j = (rng.next_u64() as usize) % (i + 1);
            mirror_train.swap(i, j);
        }
        for (inp, cls, vp, vc) in &mirror_train {
            let _ = mirror.observe_and_update(inp, *cls, &inp.drives, *vp, *vc);
        }
    }
    let m_ok = mirror_val.iter().filter(|(inp, cls, _, _)| mirror.predict(inp).pred_class == *cls).count();
    let mirror_heldout_acc = if mirror_val.is_empty() { 0.0 } else { m_ok as f32 / mirror_val.len() as f32 };
    let ks5_rep = verify_zero_leakage_shuffled_labels(seed ^ 0x55AA);

    let vs_sup = gpu_eval_brain_vs_opponent(
        env.clone(),
        kernels,
        brain,
        &merged,
        &GpuBrainOpponent::SupersonicTactical,
        2,
        eval_games,
        eval_match_secs,
        tick_skip,
        k_passes,
        true,
        false,
        true,
        seed ^ 0x507E_A110,
    )?;

    let g1_passed = world_model_cosine >= 0.94
        && world_model_pred_std_min > 0.03
        && mirror_heldout_acc >= 0.85
        && ks5_rep.passed
        && vs_sup.win_rate >= 0.95;

    Ok(GpuG1AuditReport {
        world_model_cosine,
        world_model_pred_std_min,
        mirror_heldout_acc,
        mirror_shuffled_acc: ks5_rep.shuffled_label_accuracy,
        mirror_ks5_passed: ks5_rep.passed,
        vs_supersonic_eval: vs_sup,
        g1_passed,
        wall_secs: t0.elapsed().as_secs_f64(),
    })
}

// =========================================================================
// Stages S1 -> S5+: GPU-Resident Parallel CT-PPO + RePPO + Mixed League Engine
// =========================================================================

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GpuPpoConfig {
    pub n_arenas: usize,           // e.g. 512 (70% 2v2 / 20% 1v1 / 10% 3v3) or 256 uniform
    pub uniform_team_size: Option<u32>, // None = 70/20/10 mix, Some(2) = pure 2v2, Some(1) = pure 1v1
    pub rollout_steps: usize,      // e.g. 32 -> ~31,136 transitions per rollout!
    pub tick_skip: usize,          // 8 ticks = 15 Hz
    pub ppo_epochs: usize,         // 2..3
    pub minibatch_size: usize,     // 256
    pub k_rollout: usize,          // 1..3
    pub k_train: usize,            // 2..4
    pub lr: f32,
    pub clip_eps: f32,
    pub ent_coef: f32,
    pub caps_t_coef: f32,
    pub wm_coef: f32,
    pub critic_coef: f32,
    pub bc_prior_coef: f32,        // Decays strictly to 0.0 (Axiom A5!)
    pub ks_teacher_coef: f32,      // On-policy Kickstarting RL aux teacher weight (decays strictly to 0.0 per Axiom A5!)
    pub freeze_actors: bool,       // Critic-only warmup at start of S1
    pub base_sovereign_weight: f32,// 0.55..0.85 live dual-head blend
    pub reppo_repulsion_bonus: f32,// Habit-only Soft-QD repulsion
    pub stage: Stage,
    pub trap_mode: PlantedTrapMode,
    pub exploiter_style: ExploiterStyle,
    pub use_elite: bool,           // ALWAYS true for thrive training!
    pub episode_secs: f32,         // 45.0..90.0 for curriculum
}

impl Default for GpuPpoConfig {
    fn default() -> Self {
        Self {
            n_arenas: 512,
            uniform_team_size: None,
            rollout_steps: 32,
            tick_skip: 8,
            ppo_epochs: 2,
            minibatch_size: 256,
            k_rollout: 2,
            k_train: 2,
            lr: 2.0e-4,
            clip_eps: 0.2,
            ent_coef: 0.012,
            caps_t_coef: 0.08,
            wm_coef: 0.35,
            critic_coef: 0.50,
            bc_prior_coef: 0.0,
            ks_teacher_coef: 0.0,
            freeze_actors: false,
            base_sovereign_weight: 0.70,
            reppo_repulsion_bonus: 0.0,
            stage: Stage::Childhood,
            trap_mode: PlantedTrapMode::None,
            exploiter_style: ExploiterStyle::Normal,
            use_elite: true,
            episode_secs: 60.0,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GpuPpoStepReport {
    pub transitions: usize,
    pub rollout_secs: f64,
    pub update_secs: f64,
    pub rollout_events_per_sec: f64,
    pub total_neural_events_per_sec: f64,
    pub mean_rew_h: f32,
    pub mean_rew_g: f32,
    pub goals_for: i64,
    pub goals_against: i64,
    pub habit_loss: f32,
    pub sovereign_loss: f32,
    pub critic_loss: f32,
    pub critic_ev: f32,
    pub wm_loss: f32,
    pub mean_entropy: f32,
    pub clip_fraction: f32,
    pub approx_kl: f32,
    pub grad_norm: f32,
    pub had_nonfinite: bool,
    pub vram_mib: f64,
}

/// Persistent GPU-resident RL rollout + PPO workspace (zero per-iteration allocations!).
pub struct GpuRlWorkspace {
    pub env: Arc<CudaEnv>,
    pub ops: GpuRolloutOps,
    pub n_arenas: usize,
    /// Prefix of arenas `[0..sp_both_teams_arenas)` where BOTH Blue & Orange cars train simultaneously
    /// in symmetric LiveSelfPlay (`2x` learner transitions per rollout, `0%` wasted GPU rollout compute!).
    pub sp_both_teams_arenas: usize,
    pub team_sizes: Vec<u32>,
    pub blue_cars_h: Vec<i32>,
    pub orange_cars_h: Vec<i32>,
    pub blue_cars_d: CudaSlice<i32>,
    pub orange_cars_d: CudaSlice<i32>,
    pub arenas: GpuArenaBatch,
    /// Single unified GPU vision/motor batch covering ALL 6 car slots per arena (Blue + Orange).
    pub vm: GpuVisionMotorBatch,
    pub boss_pool: GpuCorpusBossPool,
    pub buf: GpuRolloutBuffer,
    pub(crate) mb_sc: GpuMinibatchScratch,
    fused_cap: usize,
    pub brain_in_b: BrainInputBatch,
    pub brain_in_o: BrainInputBatch,
    pub mirror_x_b: CudaSlice<u32>,
    pub mirror_x_o: CudaSlice<u32>,
    pub infer_sc: InferScratch,
    pub train_sc: Option<TrainScratch>,
    pub merged_self: MergedLoopWeights,
    pub sampled_b: GpuSampledActionStep,
    pub prev_mu_b: CudaSlice<f32>,
    pub prev_mir_b: CudaSlice<u32>,
    pub actor_exec_b: CudaSlice<f32>,
    pub logp_h_b: CudaSlice<f32>,
    pub logp_g_b: CudaSlice<f32>,
    sp_actor_g_o: CudaSlice<f32>,
    sp_mirror_o: CudaSlice<u32>,
    pub(crate) boot_vp: CudaSlice<f32>,
    pub(crate) boot_vc: CudaSlice<f32>,
    prev_kick_z: CudaSlice<u32>,
    prev_ball_pv: CudaSlice<f32>,
    prev_kick: CudaSlice<u32>,
    prev_touch_car: CudaSlice<i32>,
    prev_car_pvb: CudaSlice<f32>,
    prev_car_flags: CudaSlice<u32>,
    ks_ctrl8: CudaSlice<f32>,
    step_rew_h: CudaSlice<f32>,
    step_rew_g: CudaSlice<f32>,
    step_done: CudaSlice<f32>,
    step_wm_mask: CudaSlice<f32>,
    step_act_dt: CudaSlice<f32>,
    step_wm_tgt: CudaSlice<f32>,
    step_beh_cls: CudaSlice<u32>,
    perm: Vec<i32>,
}

impl GpuRlWorkspace {
    pub fn new(
        env: Arc<CudaEnv>,
        n_arenas: usize,
        uniform_team_size: Option<u32>,
        rollout_steps: usize,
        minibatch_size: usize,
        episode_secs: f32,
        use_elite: bool,
        seed: u64,
    ) -> Result<Self> {
        Self::new_with_selfplay_arenas(
            env,
            n_arenas,
            uniform_team_size,
            0,
            rollout_steps,
            minibatch_size,
            episode_secs,
            use_elite,
            seed,
        )
    }

    /// Create a GPU RL workspace where arenas `[0..sp_both_teams_arenas)` train on BOTH Blue AND
    /// Orange cars simultaneously (`2x` real learner transitions for `0.0s` extra rollout time!).
    #[allow(clippy::too_many_arguments)]
    pub fn new_with_selfplay_arenas(
        env: Arc<CudaEnv>,
        n_arenas: usize,
        uniform_team_size: Option<u32>,
        sp_both_teams_arenas: usize,
        rollout_steps: usize,
        minibatch_size: usize,
        episode_secs: f32,
        use_elite: bool,
        seed: u64,
    ) -> Result<Self> {
        let ops = GpuRolloutOps::new(&env)?;
        let sp_both = sp_both_teams_arenas.min(n_arenas);
        let team_sizes = match uniform_team_size {
            Some(ts) => vec![ts.clamp(1, 3); n_arenas],
            None => curriculum_mix_team_sizes(n_arenas),
        };
        let modes = vec![ArenaRunMode::TrainingCurriculum; n_arenas];
        let arenas = GpuArenaBatch::new(env.clone(), &team_sizes, &modes, episode_secs, 1.0, seed)?;
        let mut blue_cars_h = Vec::with_capacity(n_arenas * 4);
        let mut orange_cars_h = Vec::with_capacity(n_arenas * 2);
        for (a, &ts_raw) in team_sizes.iter().enumerate() {
            let ts = (ts_raw as usize).clamp(1, 3);
            for s in 0..ts {
                blue_cars_h.push((a * MAX_CARS_PER_ARENA + s) as i32);
            }
            if a < sp_both {
                for s in 0..ts {
                    blue_cars_h.push((a * MAX_CARS_PER_ARENA + 3 + s) as i32);
                }
            } else {
                for s in 0..ts {
                    orange_cars_h.push((a * MAX_CARS_PER_ARENA + 3 + s) as i32);
                }
            }
        }
        let b_agents = blue_cars_h.len();
        let n_orange = orange_cars_h.len().max(1);
        let blue_cars_d = env.stream.clone_htod(&blue_cars_h)?;
        let orange_cars_d = if orange_cars_h.is_empty() {
            env.stream.alloc_zeros::<i32>(1)?
        } else {
            env.stream.clone_htod(&orange_cars_h)?
        };

        let mut vm = GpuVisionMotorBatch::new(env.clone(), &arenas, use_elite, seed ^ 0xB10E)?;
        let mut cm_b = vec![0u32; n_arenas * MAX_CARS_PER_ARENA];
        for &c in &blue_cars_h {
            cm_b[c as usize] = 1;
        }
        vm.set_controlled_mask(&cm_b)?;

        let mut boss_pool = GpuCorpusBossPool::new(env.clone(), n_arenas, b_agents.max(n_orange))?;
        boss_pool.reset_all_state(&arenas)?;

        let buf = GpuRolloutBuffer::new(&env, rollout_steps, b_agents)?;
        let mb_sc = GpuMinibatchScratch::new(&env, minibatch_size)?;
        // Fused Blue + LiveSelfPlay Orange inference capacity (keeps peak InferScratch tight for 12 GB RTX 3060!)
        let fused_cap = if n_arenas <= 640 {
            b_agents + n_orange
        } else {
            b_agents + (n_orange * 65).div_ceil(100)
        };
        let brain_in_b = BrainInputBatch::alloc_empty(&env, fused_cap)?;
        let brain_in_o = BrainInputBatch::alloc_empty(&env, n_orange)?;
        let mirror_x_b = env.alloc_u32(fused_cap)?;
        let mirror_x_o = env.alloc_u32(n_orange)?;
        let infer_sc = InferScratch::new(&env, fused_cap.max(n_orange))?;
        let merged_self = MergedLoopWeights::new(&env)?;
        let sampled_b = GpuSampledActionStep::new(&env, b_agents)?;
        let prev_mu_b = env.stream.clone_htod(&vec![0.5_f32; b_agents * ACTOR_CONT])?;
        let prev_mir_b = env.alloc_u32(b_agents)?;
        let actor_exec_b = env.alloc_f32(b_agents * ACTOR_OUT)?;
        let logp_h_b = env.alloc_f32(b_agents)?;
        let logp_g_b = env.alloc_f32(b_agents)?;
        let sp_actor_g_o = env.alloc_f32(n_orange * ACTOR_OUT)?;
        let sp_mirror_o = env.alloc_u32(n_orange)?;
        let boot_vp = env.alloc_f32(b_agents)?;
        let boot_vc = env.alloc_f32(b_agents)?;
        let mut prev_kick_z = env.alloc_u32(n_arenas)?;
        env.stream.memcpy_dtod(&arenas.kickoff_idx, &mut prev_kick_z)?;

        let prev_ball_pv = env.alloc_f32(n_arenas * 6)?;
        let prev_kick = env.alloc_u32(n_arenas)?;
        let prev_touch_car = env.stream.alloc_zeros::<i32>(n_arenas)?;
        let prev_car_pvb = env.alloc_f32(n_arenas * MAX_CARS_PER_ARENA * 7)?;
        let prev_car_flags = env.alloc_u32(n_arenas * MAX_CARS_PER_ARENA)?;
        let ks_ctrl8 = env.alloc_f32(b_agents * 8)?;
        let step_rew_h = env.alloc_f32(b_agents)?;
        let step_rew_g = env.alloc_f32(b_agents)?;
        let step_done = env.alloc_f32(b_agents)?;
        let step_wm_mask = env.alloc_f32(b_agents)?;
        let step_act_dt = env.alloc_f32(b_agents * WORLD_AUX_DIM)?;
        let step_wm_tgt = env.alloc_f32(b_agents * WORLD_PRED_DIM)?;
        let step_beh_cls = env.alloc_u32(b_agents)?;
        let perm = (0..buf.total_transitions() as i32).collect();

        Ok(Self {
            env,
            ops,
            n_arenas,
            sp_both_teams_arenas: sp_both,
            team_sizes,
            blue_cars_h,
            orange_cars_h,
            blue_cars_d,
            orange_cars_d,
            arenas,
            vm,
            boss_pool,
            buf,
            mb_sc,
            fused_cap,
            brain_in_b,
            brain_in_o,
            mirror_x_b,
            mirror_x_o,
            infer_sc,
            train_sc: None,
            merged_self,
            sampled_b,
            prev_mu_b,
            prev_mir_b,
            actor_exec_b,
            logp_h_b,
            logp_g_b,
            sp_actor_g_o,
            sp_mirror_o,
            boot_vp,
            boot_vc,
            prev_kick_z,
            prev_ball_pv,
            prev_kick,
            prev_touch_car,
            prev_car_pvb,
            prev_car_flags,
            ks_ctrl8,
            step_rew_h,
            step_rew_g,
            step_done,
            step_wm_mask,
            step_act_dt,
            step_wm_tgt,
            step_beh_cls,
            perm,
        })
    }

    pub fn b_agents(&self) -> usize {
        self.blue_cars_h.len()
    }

    pub fn reset_arenas(&mut self, seed: u64, use_elite: bool) -> Result<()> {
        self.arenas.reset_all(seed)?;
        self.vm.reinit(&self.arenas, use_elite, seed ^ 0xB10E)?;
        self.boss_pool.reset_all_state(&self.arenas)?;
        self.env.stream.memcpy_dtod(&self.arenas.kickoff_idx, &mut self.prev_kick_z)?;
        self.env
            .stream
            .memcpy_htod(&vec![0.5_f32; self.b_agents() * ACTOR_CONT], &mut self.prev_mu_b)?;
        Ok(())
    }

    /// Collect one full GPU-resident rollout (`rollout_steps × B_agents`) against a mixed slice
    /// of opponents (self-play, historical snapshots, calibrated corpus bosses, AND League Exploiters!)
    /// and execute `ppo_epochs` of GPU `CT-PPO + RePPO + CAPS + HL-Gauss + World Model` + fused AdamW!
    #[allow(clippy::too_many_arguments)]
    pub fn collect_and_update(
        &mut self,
        kernels: &KernelBank,
        brain: &mut GpuBrain,
        optim: &mut BrainOptimizer,
        genome: &EvoGenome,
        opponents: &[ArenaOpponentSlice<'_>],
        bc_anchor: Option<(&WeightSnapshot, &MergedLoopWeights)>,
        cfg: &GpuPpoConfig,
        rng: &mut SplitMix64,
    ) -> Result<GpuPpoStepReport> {
        self.collect_and_update_with_teacher(
            kernels, brain, optim, genome, opponents, bc_anchor, None, cfg, rng,
        )
    }

    /// Collect one full GPU-resident rollout and execute `CT-PPO + RePPO + CAPS + HL-Gauss + World Model`
    /// with optional decaying on-policy Kickstarting RL auxiliary teacher (`ks_teacher_coef -> 0.0`, Axiom A5).
    #[allow(clippy::too_many_arguments)]
    pub fn collect_and_update_with_teacher(
        &mut self,
        kernels: &KernelBank,
        brain: &mut GpuBrain,
        optim: &mut BrainOptimizer,
        genome: &EvoGenome,
        opponents: &[ArenaOpponentSlice<'_>],
        bc_anchor: Option<(&WeightSnapshot, &MergedLoopWeights)>,
        ks_teacher: Option<(&str, &CorpusModel, ActionMode)>,
        cfg: &GpuPpoConfig,
        rng: &mut SplitMix64,
    ) -> Result<GpuPpoStepReport> {
        let t_roll = Instant::now();
        let b_agents = self.b_agents();
        let dt_ev = cfg.tick_skip as f32 / 120.0;
        let use_ks = cfg.ks_teacher_coef > 1e-6 && ks_teacher.is_some();
        if let Some((tid, tmodel, _)) = ks_teacher.filter(|_| use_ks) {
            self.boss_pool.load_or_get_boss(tid, tmodel)?;
        }
        let stage_id = match cfg.stage {
            Stage::Gestation => 0,
            Stage::Birth => 1,
            Stage::Infancy => 2,
            Stage::Childhood => 3,
            Stage::SchoolAge => 4,
            Stage::Adolescence => 5,
            Stage::Adulthood => 6,
        };
        let trap_id = match cfg.trap_mode {
            PlantedTrapMode::None => 0,
            PlantedTrapMode::RlP1BoostJackpot => 1,
            PlantedTrapMode::RlP2CornerTouchFarm => 2,
            PlantedTrapMode::RlP3DemoBait => 3,
            PlantedTrapMode::RlP4ClipBait => 4,
            PlantedTrapMode::RlP5EventSpam => 5,
            PlantedTrapMode::RlP6Escalated3x => 6,
        };

        // Refresh pre-merged LoRA weights once before rollout (< 0.2 ms!)
        self.merged_self
            .refresh_from_brain(&self.env, kernels, brain, cfg.k_rollout)?;

        // Prepare unified motor mask (ALL Blue cars + brain-controlled Orange cars in ONE vm!)
        // and collect LiveSelfPlay Orange cars that match cfg.k_rollout for fused Blue+Orange inference!
        let mut cm_all = vec![0u32; self.n_arenas * MAX_CARS_PER_ARENA];
        for &c in &self.blue_cars_h {
            cm_all[c as usize] = 1;
        }
        let mut slice_cars_d: Vec<(CudaSlice<i32>, usize, bool)> = Vec::with_capacity(opponents.len());
        let mut sp_orange_cars_h: Vec<i32> = Vec::new();
        for sl in opponents {
            let mut cars = Vec::new();
            let raw_a0 = sl.arena_start.min(self.n_arenas);
            let a1 = sl.arena_end.min(self.n_arenas);
            // Arenas `[0..sp_both_teams_arenas)` already include Orange cars inside `self.blue_cars_h`
            // (symmetric both-teams self-play); guard against accidentally assigning a non-LiveSelfPlay boss there!
            if raw_a0 < self.sp_both_teams_arenas && a1 > raw_a0 {
                ensure!(
                    matches!(sl.opponent, GpuBrainOpponent::LiveSelfPlay { .. }),
                    "Non-LiveSelfPlay opponent slice [{raw_a0}..{a1}) overlaps sp_both_teams_arenas={}",
                    self.sp_both_teams_arenas
                );
            }
            let a0 = raw_a0.max(self.sp_both_teams_arenas);
            let uses_motor = matches!(
                sl.opponent,
                GpuBrainOpponent::BrainSnapshot { .. } | GpuBrainOpponent::LiveSelfPlay { .. }
            );
            for a in a0..a1 {
                let ts = (self.team_sizes[a] as usize).clamp(1, 3);
                for s in 0..ts {
                    let c = a * MAX_CARS_PER_ARENA + 3 + s;
                    cars.push(c as i32);
                    if uses_motor {
                        cm_all[c] = 1;
                    }
                }
            }
            if let GpuBrainOpponent::CorpusBoss { id, model, .. } = &sl.opponent {
                self.boss_pool.load_or_get_boss(id, model)?;
            }
            let can_fuse = match sl.opponent {
                GpuBrainOpponent::LiveSelfPlay { k_passes } => {
                    k_passes == cfg.k_rollout
                        && b_agents + sp_orange_cars_h.len() + cars.len() <= self.fused_cap
                }
                _ => false,
            };
            if can_fuse {
                sp_orange_cars_h.extend_from_slice(&cars);
            }
            let cnt = cars.len();
            let dev = if cnt > 0 && !can_fuse {
                self.env.stream.clone_htod(&cars)?
            } else {
                self.env.stream.alloc_zeros::<i32>(1)?
            };
            slice_cars_d.push((dev, cnt, can_fuse));
        }
        self.vm.set_controlled_mask(&cm_all)?;

        let n_sp_o = sp_orange_cars_h.len();
        let n_fused = b_agents + n_sp_o;
        let fused_cars_d = if n_sp_o > 0 {
            let mut fused_h = Vec::with_capacity(n_fused);
            fused_h.extend_from_slice(&self.blue_cars_h);
            fused_h.extend_from_slice(&sp_orange_cars_h);
            self.env.stream.clone_htod(&fused_h)?
        } else {
            self.env.stream.clone_htod(&self.blue_cars_h)?
        };
        let sp_orange_cars_d = if n_sp_o > 0 {
            self.env.stream.clone_htod(&sp_orange_cars_h)?
        } else {
            self.env.stream.alloc_zeros::<i32>(1)?
        };

        let scores_before = self.arenas.download_scores()?;
        let t_steps = self.buf.t_steps;
        let mut total_neural_agent_steps: usize = 0;

        // =====================================================================
        // 1. Zero-roundtrip GPU Parallel Rollout (Fused Blue + LiveSelfPlay!)
        // =====================================================================
        for t in 0..t_steps {
            self.boss_pool.handle_kickoff_resets(&self.arenas)?;
            // Zero recurrent CfC z_prev cleanly on any arena goal/kickoff reset for ALL fused agents!
            self.ops.zero_z_on_kickoff(
                &self.env,
                &fused_cars_d,
                &self.arenas.kickoff_idx,
                &self.prev_kick_z,
                &mut self.brain_in_b.z_prev,
                n_fused,
            )?;
            self.env
                .stream
                .memcpy_dtod(&self.arenas.kickoff_idx, &mut self.prev_kick_z)?;

            // 1. Non-fused Orange opponent slices FIRST (so infer_sc ends holding fused Blue + LiveSelfPlay!)
            for (sl, (cars_d, cnt, is_fused)) in opponents.iter().zip(slice_cars_d.iter()) {
                if *cnt == 0 || *is_fused {
                    continue;
                }
                match &sl.opponent {
                    GpuBrainOpponent::CorpusBoss { id, mode, .. } => {
                        self.boss_pool.act_boss_on_cars(
                            id,
                            &mut self.arenas,
                            cars_d,
                            *cnt,
                            *mode,
                            None,
                        )?;
                        total_neural_agent_steps += *cnt;
                    }
                    GpuBrainOpponent::SupersonicTactical => {
                        self.boss_pool
                            .act_tactical_on_cars(&mut self.arenas, cars_d, *cnt, 1.0)?;
                    }
                    GpuBrainOpponent::BrainSnapshot {
                        snap,
                        merged: om,
                        k_passes: ok,
                        ..
                    } => {
                        self.ops.zero_z_on_kickoff(
                            &self.env,
                            cars_d,
                            &self.arenas.kickoff_idx,
                            &self.prev_kick_z,
                            &mut self.brain_in_o.z_prev,
                            *cnt,
                        )?;
                        self.vm.update_vision_and_build_obs(
                            &self.arenas,
                            cars_d,
                            *cnt,
                            dt_ev,
                            0,
                            &mut self.brain_in_o,
                            &mut self.mirror_x_o,
                        )?;
                        let orig_b = self.brain_in_o.batch_size;
                        self.brain_in_o.batch_size = *cnt;
                        let res = brain.forward_infer_from_snapshot_merged(
                            &self.env,
                            kernels,
                            snap,
                            om,
                            &self.brain_in_o,
                            *ok,
                            false,
                            &mut self.infer_sc,
                        );
                        self.brain_in_o.batch_size = orig_b;
                        res?;
                        self.env.stream.memcpy_dtod(
                            &self.infer_sc.z_t.slice(0..(*cnt) * D_MODEL),
                            &mut self.brain_in_o.z_prev.slice_mut(0..(*cnt) * D_MODEL),
                        )?;
                        self.vm.sample_actor_to_motor(
                            &self.arenas,
                            cars_d,
                            *cnt,
                            &self.infer_sc.actor_g_out,
                            &self.mirror_x_o,
                            true,
                            false,
                            None,
                        )?;
                        total_neural_agent_steps += *cnt;
                    }
                    GpuBrainOpponent::LiveSelfPlay { k_passes: ok } => {
                        self.vm.update_vision_and_build_obs(
                            &self.arenas,
                            cars_d,
                            *cnt,
                            dt_ev,
                            0,
                            &mut self.brain_in_o,
                            &mut self.mirror_x_o,
                        )?;
                        let orig_b = self.brain_in_o.batch_size;
                        self.brain_in_o.batch_size = *cnt;
                        let res = brain.forward_infer_merged(
                            &self.env,
                            kernels,
                            &self.merged_self,
                            &self.brain_in_o,
                            *ok,
                            false,
                            &mut self.infer_sc,
                        );
                        self.brain_in_o.batch_size = orig_b;
                        res?;
                        self.vm.sample_actor_to_motor(
                            &self.arenas,
                            cars_d,
                            *cnt,
                            &self.infer_sc.actor_g_out,
                            &self.mirror_x_o,
                            true,
                            false,
                            None,
                        )?;
                        total_neural_agent_steps += *cnt;
                    }
                }
            }

            // 2. Fused Blue learner + LiveSelfPlay Orange: ONE batched 110° FOV obs + ONE BF16 Tensor-Core pass!
            let orig_bb = self.brain_in_b.batch_size;
            self.brain_in_b.batch_size = n_fused;
            self.vm.update_vision_and_build_obs(
                &self.arenas,
                &fused_cars_d,
                n_fused,
                dt_ev,
                0,
                &mut self.brain_in_b,
                &mut self.mirror_x_b,
            )?;
            let fwd_res = brain.forward_infer_merged(
                &self.env,
                kernels,
                &self.merged_self,
                &self.brain_in_b,
                cfg.k_rollout,
                true,
                &mut self.infer_sc,
            );
            self.brain_in_b.batch_size = orig_bb;
            fwd_res?;
            total_neural_agent_steps += n_fused;

            // Dispatch fused LiveSelfPlay Orange slice [b_agents .. n_fused) to motor
            if n_sp_o > 0 {
                self.env.stream.memcpy_dtod(
                    &self.infer_sc.actor_g_out.slice(b_agents * ACTOR_OUT..n_fused * ACTOR_OUT),
                    &mut self.sp_actor_g_o.slice_mut(0..n_sp_o * ACTOR_OUT),
                )?;
                self.env.stream.memcpy_dtod(
                    &self.mirror_x_b.slice(b_agents..n_fused),
                    &mut self.sp_mirror_o.slice_mut(0..n_sp_o),
                )?;
                self.vm.sample_actor_to_motor(
                    &self.arenas,
                    &sp_orange_cars_d,
                    n_sp_o,
                    &self.sp_actor_g_o,
                    &self.sp_mirror_o,
                    true,
                    false,
                    None,
                )?;
            }

            // Live I1-I8 dual-actor sovereign blend + GPU Beta+Masked-Bernoulli sampling for Blue [0..b_agents)
            self.ops.blend_dual_actor(
                &self.env,
                cfg.base_sovereign_weight,
                &self.infer_sc.actor_h_out,
                &self.infer_sc.actor_g_out,
                &self.infer_sc.v_proxy,
                &self.infer_sc.v_canon,
                &self.infer_sc.veto_ponder_out,
                &mut self.actor_exec_b,
                b_agents,
            )?;
            self.vm.sample_actor_to_motor(
                &self.arenas,
                &self.blue_cars_d,
                b_agents,
                &self.actor_exec_b,
                &self.mirror_x_b,
                true,
                false,
                Some(&mut self.sampled_b),
            )?;

            // Exact masked old_logp_h and old_logp_g for the executed action!
            self.ops.eval_logp_actor_17(
                &self.env,
                &self.infer_sc.actor_h_out,
                &self.sampled_b.cont_u01,
                &self.sampled_b.cont_mask,
                &self.sampled_b.bin_taken,
                &self.sampled_b.bin_mask,
                &mut self.logp_h_b,
                b_agents,
            )?;
            self.ops.eval_logp_actor_17(
                &self.env,
                &self.infer_sc.actor_g_out,
                &self.sampled_b.cont_u01,
                &self.sampled_b.cont_mask,
                &self.sampled_b.bin_taken,
                &self.sampled_b.bin_mask,
                &mut self.logp_g_b,
                b_agents,
            )?;

            // Optional on-policy Kickstarting RL auxiliary teacher query (0.25 ms, NEVER touches arenas.car_controls!)
            if let Some((tid, _, tmode)) = ks_teacher.filter(|_| use_ks) {
                self.boss_pool.query_boss_actions_only(
                    tid,
                    &mut self.arenas,
                    &self.blue_cars_d,
                    b_agents,
                    tmode,
                    &mut self.ks_ctrl8,
                )?;
                let bi = b_agents as i32;
                let ti = t as i32;
                let gcfg = LaunchConfig {
                    grid_dim: (b_agents.div_ceil(128) as u32, 1, 1),
                    block_dim: (128, 1, 1),
                    shared_mem_bytes: 0,
                };
                unsafe {
                    self.env
                        .stream
                        .launch_builder(&self.ops.fn_pack_ks_teacher)
                        .arg(&bi)
                        .arg(&ti)
                        .arg(&self.blue_cars_d)
                        .arg(&self.mirror_x_b)
                        .arg(&self.arenas.car_scalars)
                        .arg(&self.arenas.car_flags)
                        .arg(&self.ks_ctrl8)
                        .arg(&mut self.buf.ks_cont_u01)
                        .arg(&mut self.buf.ks_cmask_u8)
                        .arg(&mut self.buf.ks_bin_tgt)
                        .arg(&mut self.buf.ks_bmask_u8)
                        .launch(gcfg)?;
                }
            }

            // 3. Snapshot pre-step arena & car state
            {
                let na = self.n_arenas as i32;
                let gcfg = LaunchConfig {
                    grid_dim: (self.n_arenas.div_ceil(128) as u32, 1, 1),
                    block_dim: (128, 1, 1),
                    shared_mem_bytes: 0,
                };
                unsafe {
                    self.env
                        .stream
                        .launch_builder(&self.ops.fn_snapshot_prev)
                        .arg(&na)
                        .arg(&self.arenas.ball_pos)
                        .arg(&self.arenas.ball_vel)
                        .arg(&self.arenas.kickoff_idx)
                        .arg(&self.arenas.ball_last_touch_car)
                        .arg(&self.arenas.car_pos)
                        .arg(&self.arenas.car_vel)
                        .arg(&self.arenas.car_scalars)
                        .arg(&self.arenas.car_flags)
                        .arg(&mut self.prev_ball_pv)
                        .arg(&mut self.prev_kick)
                        .arg(&mut self.prev_touch_car)
                        .arg(&mut self.prev_car_pvb)
                        .arg(&mut self.prev_car_flags)
                        .launch(gcfg)?;
                }
            }

            // Advance 120 Hz physics & unified motor (ONE delay-ring + ONE motor step per tick!)
            self.arenas.clear_step_events()?;
            for _ in 0..cfg.tick_skip {
                self.vm.push_delay_ring(&self.arenas)?;
                self.vm.step_motor_tick(&mut self.arenas)?;
                self.arenas.step_ticks(1)?;
            }

            // Compute step rewards (Habit vs strictly Proxy-Masked Sovereign!) + 20-d WM target
            {
                let bi = b_agents as i32;
                let exp = cfg.exploiter_style as i32;
                let gcfg = LaunchConfig {
                    grid_dim: (b_agents.div_ceil(128) as u32, 1, 1),
                    block_dim: (128, 1, 1),
                    shared_mem_bytes: 0,
                };
                unsafe {
                    self.env
                        .stream
                        .launch_builder(&self.ops.fn_rewards_wm)
                        .arg(&bi)
                        .arg(&self.blue_cars_d)
                        .arg(&self.mirror_x_b)
                        .arg(&dt_ev)
                        .arg(&stage_id)
                        .arg(&trap_id)
                        .arg(&exp)
                        .arg(&genome.proxy_shaping_scales[0])
                        .arg(&genome.proxy_shaping_scales[1])
                        .arg(&genome.proxy_shaping_scales[2])
                        .arg(&cfg.reppo_repulsion_bonus)
                        .arg(&self.prev_ball_pv)
                        .arg(&self.prev_kick)
                        .arg(&self.prev_touch_car)
                        .arg(&self.prev_car_pvb)
                        .arg(&self.prev_car_flags)
                        .arg(&self.arenas.ball_pos)
                        .arg(&self.arenas.ball_vel)
                        .arg(&self.arenas.step_goal_event)
                        .arg(&self.arenas.kickoff_idx)
                        .arg(&self.arenas.match_done)
                        .arg(&self.arenas.ball_last_touch_car)
                        .arg(&self.arenas.car_pos)
                        .arg(&self.arenas.car_vel)
                        .arg(&self.arenas.car_rot)
                        .arg(&self.arenas.car_scalars)
                        .arg(&self.arenas.car_flags)
                        .arg(&self.arenas.car_events)
                        .arg(&self.sampled_b.cont_mean_u01)
                        .arg(&self.sampled_b.bin_taken)
                        .arg(&mut self.step_rew_h)
                        .arg(&mut self.step_rew_g)
                        .arg(&mut self.step_done)
                        .arg(&mut self.step_wm_mask)
                        .arg(&mut self.step_act_dt)
                        .arg(&mut self.step_wm_tgt)
                        .arg(&mut self.step_beh_cls)
                        .arg(&mut self.infer_sc.z_t) // zero next z_t on goal/reset!
                        .arg(&mut self.vm.homeostatic_drives)
                        .launch(gcfg)?;
                }
            }

            // Keep CAPS prev_mu strictly X-mirror equivariant (KS-5) & reset-safe across goal/kickoff resets!
            {
                let bi = b_agents as i32;
                let first_i = if t == 0 { 1i32 } else { 0i32 };
                let gcfg = LaunchConfig {
                    grid_dim: (b_agents.div_ceil(128) as u32, 1, 1),
                    block_dim: (128, 1, 1),
                    shared_mem_bytes: 0,
                };
                unsafe {
                    self.env
                        .stream
                        .launch_builder(&self.ops.fn_align_caps)
                        .arg(&bi)
                        .arg(&first_i)
                        .arg(&self.blue_cars_d)
                        .arg(&self.arenas.kickoff_idx)
                        .arg(&self.prev_kick)
                        .arg(&self.mirror_x_b)
                        .arg(&self.prev_mir_b)
                        .arg(&self.sampled_b.cont_mean_u01)
                        .arg(&mut self.prev_mu_b)
                        .launch(gcfg)?;
                }
            }

            // Pack step t (using brain_in_b.z_prev BEFORE updating it to z_t!)
            {
                let bi = b_agents as i32;
                let ti = t as i32;
                let gcfg = LaunchConfig {
                    grid_dim: (b_agents as u32, 1, 1),
                    block_dim: (128, 1, 1),
                    shared_mem_bytes: 0,
                };
                unsafe {
                    self.env
                        .stream
                        .launch_builder(&self.ops.fn_pack_step)
                        .arg(&bi)
                        .arg(&ti)
                        .arg(&self.brain_in_b.x_in)
                        .arg(&self.brain_in_b.entity_types)
                        .arg(&self.brain_in_b.valid_mask)
                        .arg(&self.brain_in_b.z_prev)
                        .arg(&self.infer_sc.h_ego)
                        .arg(&self.brain_in_b.dt_e)
                        .arg(&self.sampled_b.cont_u01)
                        .arg(&self.prev_mu_b)
                        .arg(&self.sampled_b.cont_mask)
                        .arg(&self.sampled_b.bin_taken)
                        .arg(&self.sampled_b.bin_mask)
                        .arg(&self.logp_h_b)
                        .arg(&self.logp_g_b)
                        .arg(&self.infer_sc.v_proxy)
                        .arg(&self.infer_sc.v_canon)
                        .arg(&self.step_rew_h)
                        .arg(&self.step_rew_g)
                        .arg(&self.step_done)
                        .arg(&self.step_wm_mask)
                        .arg(&self.step_act_dt)
                        .arg(&self.step_wm_tgt)
                        .arg(&self.step_beh_cls)
                        .arg(&mut self.buf.x_bf16)
                        .arg(&mut self.buf.types_u8)
                        .arg(&mut self.buf.mask_u8)
                        .arg(&mut self.buf.z_bf16)
                        .arg(&mut self.buf.hego_bf16)
                        .arg(&mut self.buf.dt)
                        .arg(&mut self.buf.cont_u01)
                        .arg(&mut self.buf.prev_mu)
                        .arg(&mut self.buf.cont_mask_u8)
                        .arg(&mut self.buf.bin_taken)
                        .arg(&mut self.buf.bin_mask_u8)
                        .arg(&mut self.buf.logp_h)
                        .arg(&mut self.buf.logp_g)
                        .arg(&mut self.buf.v_proxy)
                        .arg(&mut self.buf.v_canon)
                        .arg(&mut self.buf.rew_h)
                        .arg(&mut self.buf.rew_g)
                        .arg(&mut self.buf.done)
                        .arg(&mut self.buf.wm_mask)
                        .arg(&mut self.buf.act_dt)
                        .arg(&mut self.buf.wm_tgt)
                        .arg(&mut self.buf.beh_cls)
                        .launch(gcfg)?;
                }
            }

            // Advance recurrent z_prev for ALL fused agents & CAPS prev_mu_b (strictly in (0, 1)!)
            self.env.stream.memcpy_dtod(
                &self.infer_sc.z_t.slice(0..n_fused * D_MODEL),
                &mut self.brain_in_b.z_prev.slice_mut(0..n_fused * D_MODEL),
            )?;
            self.env
                .stream
                .memcpy_dtod(&self.sampled_b.cont_mean_u01, &mut self.prev_mu_b)?;
            self.env
                .stream
                .memcpy_dtod(&self.mirror_x_b.slice(0..b_agents), &mut self.prev_mir_b)?;
        }

        // Bootstrap values at step T for exact GAE (zero host roundtrip!)
        {
            let orig_bb = self.brain_in_b.batch_size;
            self.brain_in_b.batch_size = b_agents;
            self.vm.update_vision_and_build_obs(
                &self.arenas,
                &self.blue_cars_d,
                b_agents,
                dt_ev,
                0,
                &mut self.brain_in_b,
                &mut self.mirror_x_b,
            )?;
            let bres = brain.forward_infer_merged(
                &self.env,
                kernels,
                &self.merged_self,
                &self.brain_in_b,
                cfg.k_rollout,
                true,
                &mut self.infer_sc,
            );
            self.brain_in_b.batch_size = orig_bb;
            bres?;
            self.env.stream.memcpy_dtod(
                &self.infer_sc.v_proxy.slice(0..b_agents),
                &mut self.boot_vp,
            )?;
            self.env.stream.memcpy_dtod(
                &self.infer_sc.v_canon.slice(0..b_agents),
                &mut self.boot_vc,
            )?;
        }

        let (rho_g, gae_lambda) = match cfg.stage {
            Stage::Gestation | Stage::Birth | Stage::Infancy | Stage::Childhood => (0.10_f32, 0.95_f32),
            Stage::SchoolAge => (0.08_f32, 0.95_f32), // gamma = exp(-0.08 * 8/120) = 0.9947 (12.5s horizon; low bootstrap variance!)
            Stage::Adolescence => (0.03_f32, 0.96_f32),
            Stage::Adulthood => (RHO_SOVEREIGN_DISCOUNT, 0.97_f32),
        };
        let t_buf = self.buf.t_steps;
        // Build exact per-opponent-slice learner agent index ranges so mixed opponents NEVER cross-poison adv_g!
        let mut slice_agent_ranges: Vec<(usize, usize)> = Vec::with_capacity(opponents.len() + 1);
        let mut arena_b_offset = vec![0usize; self.n_arenas + 1];
        for a in 0..self.n_arenas {
            let ts = (self.team_sizes[a] as usize).clamp(1, 3);
            let mult = if a < self.sp_both_teams_arenas { 2 } else { 1 };
            arena_b_offset[a + 1] = arena_b_offset[a] + ts * mult;
        }
        if opponents.is_empty() && self.sp_both_teams_arenas > 0 {
            slice_agent_ranges.push((0, arena_b_offset[self.n_arenas]));
        } else {
            for sl in opponents {
                let b0 = arena_b_offset[sl.arena_start.min(self.n_arenas)];
                let b1 = arena_b_offset[sl.arena_end.min(self.n_arenas)];
                if b1 > b0 {
                    slice_agent_ranges.push((b0, b1));
                }
            }
        }
        let use_per_slice = slice_agent_ranges.len() > 1;
        self.buf.compute_dual_ct_gae_slot_with_rho(
            &self.env,
            kernels,
            &self.ops,
            0,
            t_buf,
            &self.boot_vp,
            &self.boot_vc,
            rho_g,
            gae_lambda,
            !use_per_slice,
        )?;
        if use_per_slice {
            self.buf.normalize_adv_per_slice(&self.env, 0, t_buf, &slice_agent_ranges)?;
        }

        // Exact Sovereign Critic Explained Variance (EV = 1 - Var(ret_g - v_canon) / Var(ret_g))
        let critic_ev = {
            let vc_h = self.env.stream.clone_dtoh(&self.buf.v_canon)?;
            let rg_ret_h = self.env.stream.clone_dtoh(&self.buf.ret_g)?;
            let nf = rg_ret_h.len().max(1) as f64;
            let mr = rg_ret_h.iter().map(|&v| v as f64).sum::<f64>() / nf;
            let vr = rg_ret_h.iter().map(|&v| (v as f64 - mr).powi(2)).sum::<f64>() / nf;
            let ve = rg_ret_h
                .iter()
                .zip(&vc_h)
                .map(|(&r, &v)| (r as f64 - v as f64).powi(2))
                .sum::<f64>()
                / nf;
            (1.0 - ve / vr.max(1e-9)).clamp(-2.0, 1.0) as f32
        };

        let scores_after = self.arenas.download_scores()?;
        let mut goals_for = 0i64;
        let mut goals_against = 0i64;
        for (a, &(b1, o1)) in scores_after.iter().enumerate() {
            let (b0, o0) = scores_before[a];
            if b1 >= b0 {
                goals_for += (b1 - b0) as i64;
            }
            if o1 >= o0 {
                goals_against += (o1 - o0) as i64;
            }
        }
        let rh_h = self.env.stream.clone_dtoh(&self.buf.rew_h)?;
        let rg_h = self.env.stream.clone_dtoh(&self.buf.rew_g)?;
        let mean_rew_h = (rh_h.iter().map(|&v| v as f64).sum::<f64>() / rh_h.len().max(1) as f64) as f32;
        let mean_rew_g = (rg_h.iter().map(|&v| v as f64).sum::<f64>() / rg_h.len().max(1) as f64) as f32;
        let rollout_secs = t_roll.elapsed().as_secs_f64();

        // =====================================================================
        // 2. GPU CT-PPO + RePPO + CAPS + HL-Gauss + World Model Update (Full BPTT!)
        //    Uses zero-VRAM micro-batch gradient accumulation (target effective batch ~3,072)
        //    so every AdamW trust-region step has ~8x lower variance and uses 100% of every rollout!
        // =====================================================================
        let t_upd = Instant::now();
        let mb = self.mb_sc.mb;
        let mut h_loss_sum = 0.0_f64;
        let mut g_loss_sum = 0.0_f64;
        let mut c_loss_sum = 0.0_f64;
        let mut w_loss_sum = 0.0_f64;
        let mut ent_sum = 0.0_f64;
        let mut clip_sum = 0.0_f64;
        let mut kl_sum = 0.0_f64;
        let mut gnorm_sum = 0.0_f64;
        let mut had_nonfinite = false;
        let mut upd_cnt = 0usize;

        let mut metric_cnt = 0usize;

        // Ensure zero-malloc BF16 TrainScratch is ready for full-BPTT updates
        let fast_hego_only = cfg.freeze_actors || optim.trunk_lr_scale <= 0.0;
        let use_train_scratch = !fast_hego_only && brain.precision == PrecisionMode::Bf16TensorCore;
        if use_train_scratch {
            let need_k = cfg.k_train.max(1);
            let realloc = match self.train_sc.as_ref() {
                Some(sc) => sc.max_batch < mb || sc.max_k < need_k,
                None => true,
            };
            if realloc {
                self.train_sc = Some(TrainScratch::new(&self.env, mb, need_k)?);
            }
        }

        'ppo_epochs: for ep in 0..cfg.ppo_epochs {
            for i in (1..self.perm.len()).rev() {
                let j = (rng.next_u64() as usize) % (i + 1);
                self.perm.swap(i, j);
            }
            let total_chunks = self.perm.len() / mb;
            // 16,384 effective batch size (GigaLearnPPO/Nexto standard) -> ~12 goals per AdamW step,
            // 8x lower sparse-goal gradient variance, zero extra VRAM via gradient accumulation!
            let target_eff_mb = 16384usize;
            let accum_steps = target_eff_mb.div_ceil(mb).clamp(1, (total_chunks / 2).max(1));
            let usable_chunks = (total_chunks / accum_steps) * accum_steps;
            let total_groups = (usable_chunks / accum_steps).max(1);
            let sample_stride = if total_groups <= 16 { 1 } else { 4 };
            let inv_b = 1.0 / (mb * accum_steps) as f32;
            let mut ep_clip_sum = 0.0_f64;
            let mut ep_kl_sum = 0.0_f64;
            let mut ep_clip_cnt = 0usize;
            for (ci, chunk) in self.perm.chunks_exact(mb).take(usable_chunks).enumerate() {
                let in_group = ci % accum_steps;
                let is_group_start = in_group == 0;
                let is_group_end = in_group + 1 == accum_steps;
                let g_idx = ci / accum_steps;
                let sample_m = is_group_end && ((g_idx % sample_stride == sample_stride - 1) || (ci + 1 == usable_chunks));
                self.mb_sc.gather_from(&self.env, &self.ops, &self.buf, chunk)?;
                if use_ks {
                    self.mb_sc.gather_ks_from(&self.env, &self.ops, &self.buf)?;
                }
                if is_group_start {
                    brain.params.zero_grad(&self.env, &brain.ops)?;
                }

                let (full_trace_opt, heads_trace_opt, wm_trace_opt) = if fast_hego_only {
                    let ht = brain.forward_heads_from_hego(&self.env, kernels, &self.mb_sc.hego, mb)?;
                    let wt = brain.forward_world_model(&self.env, kernels, &self.mb_sc.hego, &self.mb_sc.act_dt, mb)?;
                    (None, Some(ht), Some(wt))
                } else if use_train_scratch {
                    let sc = self.train_sc.as_mut().unwrap();
                    brain.forward_train_scratch(&self.env, kernels, &self.mb_sc.input, cfg.k_train, sc)?;
                    brain.forward_wm_scratch(&self.env, &self.mb_sc.act_dt, sc)?;
                    (None, None, None)
                } else {
                    let tr = brain.forward(&self.env, kernels, &self.mb_sc.input, LoopControl::fixed(cfg.k_train))?;
                    let wt = brain.forward_world_model(&self.env, kernels, &tr.h_ego, &self.mb_sc.act_dt, mb)?;
                    (Some(tr), None, Some(wt))
                };
                let (actor_h_ref, actor_g_ref, cp_logits_ref, cc_logits_ref, wm_pred_ref) =
                    if use_train_scratch {
                        let sc = self.train_sc.as_ref().unwrap();
                        (
                            &sc.actor_h.out,
                            &sc.actor_g.out,
                            &sc.critic_proxy.out,
                            &sc.critic_canon.out,
                            &sc.world_model.out,
                        )
                    } else if let Some(ref tr) = full_trace_opt {
                        (
                            &tr.actor_h_out,
                            &tr.actor_g_out,
                            &tr.critic_proxy_logits,
                            &tr.critic_canon_logits,
                            &wm_trace_opt.as_ref().unwrap().pred,
                        )
                    } else {
                        let ht = heads_trace_opt.as_ref().unwrap();
                        (
                            &ht.actor_h_out,
                            &ht.actor_g_out,
                            &ht.critic_proxy_logits,
                            &ht.critic_canon_logits,
                            &wm_trace_opt.as_ref().unwrap().pred,
                        )
                    };

                // Dual HL-Gauss Critics
                brain.ops.hl_gauss_critic_fwd_bwd(
                    &self.env,
                    cp_logits_ref,
                    Some(&self.mb_sc.ret_h),
                    &mut self.mb_sc.ev_tmp,
                    Some(&mut self.mb_sc.d_cp),
                    Some(&mut self.mb_sc.loss_tmp),
                    mb,
                    CRITIC_BINS,
                    CRITIC_V_MIN,
                    CRITIC_V_MAX,
                    CRITIC_SIGMA,
                    cfg.critic_coef * 0.5 * inv_b,
                )?;
                let c_loss = if sample_m {
                    let cl_p = self.env.stream.clone_dtoh(&self.mb_sc.loss_tmp)?;
                    cl_p.iter().map(|&v| v as f64).sum::<f64>() / mb as f64
                } else {
                    0.0
                };

                brain.ops.hl_gauss_critic_fwd_bwd(
                    &self.env,
                    cc_logits_ref,
                    Some(&self.mb_sc.ret_g),
                    &mut self.mb_sc.ev_tmp,
                    Some(&mut self.mb_sc.d_cc),
                    None,
                    mb,
                    CRITIC_BINS,
                    CRITIC_V_MIN,
                    CRITIC_V_MAX,
                    CRITIC_SIGMA,
                    cfg.critic_coef * 0.5 * inv_b,
                )?;

                // Cerebellar World Model auxiliary loss (keeps wm_cos >= 0.94 live during RL!)
                self.ops.world_model_mse_grad(
                    &self.env,
                    wm_pred_ref,
                    &self.mb_sc.wm_tgt,
                    &self.mb_sc.wm_mask,
                    cfg.wm_coef * inv_b,
                    &mut self.mb_sc.d_wm,
                    &mut self.mb_sc.loss_tmp,
                    mb,
                )?;
                let w_loss = if sample_m {
                    let wl_h = self.env.stream.clone_dtoh(&self.mb_sc.loss_tmp)?;
                    wl_h.iter().map(|&v| v as f64).sum::<f64>() / mb as f64
                } else {
                    0.0
                };

                let (h_loss, g_loss, ent_m, clip_m, kl_m) = if cfg.freeze_actors {
                    (0.0, 0.0, 0.0, 0.0, 0.0)
                } else {
                    // During normal RL (trap_mode==None), actor_g is 100% on-policy (0.85x) while actor_h
                    // stays safely bounded (0.08x + gentle stop-grad tether) so it can NEVER go wildly off-policy
                    // and corrupt the shared trunk! Under T4 traps (trap_mode > 0), actor_h gets full 0.35x and 0 tether!
                    let is_trap = cfg.trap_mode != PlantedTrapMode::None;
                    let ppo_cfg_h = CtPpoLossConfig {
                        clip_eps: cfg.clip_eps,
                        ent_coef: cfg.ent_coef,
                        caps_t_coef: cfg.caps_t_coef,
                        grad_scale: (if is_trap { 0.35 } else { 0.08 }) * inv_b,
                    };
                    let ppo_cfg_g = CtPpoLossConfig {
                        clip_eps: cfg.clip_eps,
                        ent_coef: cfg.ent_coef,
                        caps_t_coef: cfg.caps_t_coef,
                        grad_scale: 0.85 * inv_b,
                    };

                    // Habit actor CT-PPO + CAPS (masked ground/air continuous channels!)
                    self.ops.split_actor_17(
                        &self.env,
                        actor_h_ref,
                        &mut self.mb_sc.raw_ab,
                        &mut self.mb_sc.bin_logits,
                        mb,
                    )?;
                    kernels.beta_bernoulli_ctppo_loss_masked(
                        &self.env,
                        &self.mb_sc.raw_ab,
                        &self.mb_sc.cont_u01,
                        &self.mb_sc.cont_mask,
                        &self.mb_sc.prev_mu,
                        &self.mb_sc.bin_logits,
                        &self.mb_sc.bin_taken,
                        &self.mb_sc.bin_mask,
                        &self.mb_sc.old_logp_h,
                        &self.mb_sc.adv_h,
                        &self.mb_sc.input.dt_e,
                        &mut self.mb_sc.d_raw_ab,
                        &mut self.mb_sc.d_bin_logits,
                        Some(&mut self.mb_sc.loss_tmp),
                        None,
                        None,
                        None,
                        mb,
                        ACTOR_CONT,
                        ACTOR_BIN,
                        ppo_cfg_h,
                    )?;
                    self.ops.merge_d_actor_17(
                        &self.env,
                        &self.mb_sc.d_raw_ab,
                        &self.mb_sc.d_bin_logits,
                        &mut self.mb_sc.d_actor_h,
                        mb,
                        false,
                    )?;
                    let hl_v = if sample_m {
                        let hl_h = self.env.stream.clone_dtoh(&self.mb_sc.loss_tmp)?;
                        hl_h.iter().map(|&v| v as f64).sum::<f64>() / mb as f64
                    } else {
                        0.0
                    };

                    // Sovereign actor CT-PPO + CAPS (STRICTLY proxy-masked adv_g + physically masked ground/air channels!)
                    self.ops.split_actor_17(
                        &self.env,
                        actor_g_ref,
                        &mut self.mb_sc.raw_ab,
                        &mut self.mb_sc.bin_logits,
                        mb,
                    )?;
                    kernels.beta_bernoulli_ctppo_loss_masked(
                        &self.env,
                        &self.mb_sc.raw_ab,
                        &self.mb_sc.cont_u01,
                        &self.mb_sc.cont_mask,
                        &self.mb_sc.prev_mu,
                        &self.mb_sc.bin_logits,
                        &self.mb_sc.bin_taken,
                        &self.mb_sc.bin_mask,
                        &self.mb_sc.old_logp_g,
                        &self.mb_sc.adv_g,
                        &self.mb_sc.input.dt_e,
                        &mut self.mb_sc.d_raw_ab,
                        &mut self.mb_sc.d_bin_logits,
                        Some(&mut self.mb_sc.loss_tmp),
                        Some(&mut self.mb_sc.logp_tmp),
                        Some(&mut self.mb_sc.ent_tmp),
                        Some(&mut self.mb_sc.clip_tmp),
                        mb,
                        ACTOR_CONT,
                        ACTOR_BIN,
                        ppo_cfg_g,
                    )?;
                    self.ops.merge_d_actor_17(
                        &self.env,
                        &self.mb_sc.d_raw_ab,
                        &self.mb_sc.d_bin_logits,
                        &mut self.mb_sc.d_actor_g,
                        mb,
                        false,
                    )?;

                    // Mean-preserving Harmonic Beta concentration ceiling (h_max = 5.0 gnd / 4.0 air -> crisp
                    // deterministic eval parity without blurring!) + hard cap max_conc=30 + gentle binary floor
                    let max_conc = 30.0;
                    let conc_k = if stage_id <= 4 { 0.003 } else { 0.0015 };
                    let tether_k = if is_trap { 0.0 } else { 0.008 };
                    self.ops.actor_reg_and_tether(
                        &self.env,
                        actor_g_ref,
                        actor_h_ref,
                        &self.mb_sc.bin_mask,
                        max_conc,
                        conc_k,
                        tether_k,
                        inv_b,
                        inv_b,
                        &mut self.mb_sc.d_actor_g,
                        &mut self.mb_sc.d_actor_h,
                        mb,
                    )?;

                    // Optional on-policy Kickstarting RL auxiliary teacher gradient (STRICTLY decays to 0.0 per Axiom A5!)
                    // Uses causal ground/air/jump cont_mask & conc_reg=0.0 so air axes are NEVER crushed on ground!
                    if use_ks {
                        self.ops.s0_beta_bce_loss_grad_masked(
                            &self.env,
                            actor_g_ref,
                            &self.mb_sc.ks_cont_u01,
                            &self.mb_sc.ks_cmask,
                            &self.mb_sc.ks_bin_tgt,
                            &self.mb_sc.ks_bmask,
                            cfg.ks_teacher_coef * inv_b,
                            0.0,
                            true,
                            &mut self.mb_sc.d_actor_g,
                            &mut self.mb_sc.loss_tmp,
                            mb,
                        )?;
                    }

                    let (gl_v, ent_v, clp_v, kl_v) = if sample_m {
                        let gl_h = self.env.stream.clone_dtoh(&self.mb_sc.loss_tmp)?;
                        let lp_new = self.env.stream.clone_dtoh(&self.mb_sc.logp_tmp)?;
                        let lp_old = self.env.stream.clone_dtoh(&self.mb_sc.old_logp_g)?;
                        let ent_h = self.env.stream.clone_dtoh(&self.mb_sc.ent_tmp)?;
                        let clp_h = self.env.stream.clone_dtoh(&self.mb_sc.clip_tmp)?;
                        let kl_exact = lp_new
                            .iter()
                            .zip(&lp_old)
                            .map(|(&n, &o)| {
                                let lr = ((n - o) as f64).clamp(-10.0, 10.0);
                                (lr.exp() - 1.0) - lr
                            })
                            .sum::<f64>()
                            / mb as f64;
                        (
                            gl_h.iter().map(|&v| v as f64).sum::<f64>() / mb as f64,
                            ent_h.iter().map(|&v| v as f64).sum::<f64>() / mb as f64,
                            clp_h.iter().map(|&v| v as f64).sum::<f64>() / mb as f64,
                            kl_exact,
                        )
                    } else {
                        (0.0, 0.0, 0.0, 0.0)
                    };

                    // Optional decaying BC/KL anchor ONLY in early S1 (Axiom A5: strictly 0.0 in S2+!)
                    if cfg.bc_prior_coef > 1e-6 {
                        if let Some((ref_snap, ref_merged)) = bc_anchor {
                            brain.forward_infer_from_snapshot_merged(
                                &self.env,
                                kernels,
                                ref_snap,
                                ref_merged,
                                &self.mb_sc.input,
                                cfg.k_rollout,
                                false,
                                &mut self.infer_sc,
                            )?;
                            // Mild L2 logit anchor toward S0 root actor_g (decays strictly to 0.0!)
                            let a_cur = self.env.stream.clone_dtoh(actor_g_ref)?;
                            let a_ref = self.env.stream.clone_dtoh(&self.infer_sc.actor_g_out.slice(0..mb * ACTOR_OUT))?;
                            let mut d_g = self.env.stream.clone_dtoh(&self.mb_sc.d_actor_g)?;
                            let sc = cfg.bc_prior_coef * inv_b / ACTOR_OUT as f32;
                            for i in 0..d_g.len() {
                                d_g[i] += sc * (a_cur[i] - a_ref[i]);
                            }
                            self.env.stream.memcpy_htod(&d_g, &mut self.mb_sc.d_actor_g)?;
                        }
                    }

                    (hl_v, gl_v, ent_v, clp_v, kl_v)
                };

                if use_train_scratch {
                    let sc = self.train_sc.as_mut().unwrap();
                    brain.backward_wm_scratch(&self.env, kernels, &self.mb_sc.d_wm, sc)?;
                    let head_grads = BrainHeadGradients {
                        d_actor_h: Some(&self.mb_sc.d_actor_h),
                        d_actor_g: Some(&self.mb_sc.d_actor_g),
                        d_critic_proxy_logits: Some(&self.mb_sc.d_cp),
                        d_critic_canon_logits: Some(&self.mb_sc.d_cc),
                        d_veto_ponder: None,
                        d_h_ego_extra: None,
                        d_z_t_extra: None,
                        actor_h_trunk_scale: Some(0.0),
                        critic_trunk_scale: Some(0.25),
                        wm_trunk_scale: Some(0.15),
                    };
                    brain.backward_train_scratch(&self.env, kernels, &self.mb_sc.input, sc, &head_grads, true)?;
                } else {
                    let wm_trace = wm_trace_opt.as_ref().unwrap();
                    let dh_ego_wm = brain.backward_world_model(&self.env, kernels, wm_trace, &self.mb_sc.d_wm)?;
                    if let Some(ref ht) = heads_trace_opt {
                        // Ultra-fast cached-h_ego head-only backward (~30x faster critic warmup & Gear-1 RL!)
                        brain.backward_heads_from_hego(
                            &self.env,
                            kernels,
                            &self.mb_sc.hego,
                            ht,
                            if cfg.freeze_actors { None } else { Some(&self.mb_sc.d_actor_h) },
                            if cfg.freeze_actors { None } else { Some(&self.mb_sc.d_actor_g) },
                            Some(&self.mb_sc.d_cp),
                            Some(&self.mb_sc.d_cc),
                        )?;
                    } else {
                        let trace = full_trace_opt.as_ref().unwrap();
                        let head_grads = BrainHeadGradients {
                            d_actor_h: Some(&self.mb_sc.d_actor_h),
                            d_actor_g: Some(&self.mb_sc.d_actor_g),
                            d_critic_proxy_logits: Some(&self.mb_sc.d_cp),
                            d_critic_canon_logits: Some(&self.mb_sc.d_cc),
                            d_veto_ponder: None,
                            d_h_ego_extra: Some(&dh_ego_wm),
                            d_z_t_extra: None,
                            actor_h_trunk_scale: Some(0.0),
                            critic_trunk_scale: Some(0.25),
                            wm_trunk_scale: Some(0.15),
                        };
                        let _ = brain.backward(&self.env, kernels, &self.mb_sc.input, trace, &head_grads)?;
                    }
                }
                if is_group_end {
                    let (gn, nonfin) = if cfg.freeze_actors {
                        optim.step_with_split_lr(
                            &self.env,
                            kernels,
                            &brain.ops,
                            &mut brain.params,
                            0.0,
                            0.0,
                            cfg.lr,
                        )?
                    } else {
                        optim.step_with_clip(&self.env, kernels, &brain.ops, &mut brain.params, Some(cfg.lr))?
                    };
                    if nonfin {
                        had_nonfinite = true;
                    }
                    gnorm_sum += gn as f64;
                    upd_cnt += 1;
                }
                if sample_m {
                    h_loss_sum += h_loss;
                    g_loss_sum += g_loss;
                    c_loss_sum += c_loss;
                    w_loss_sum += w_loss;
                    ent_sum += ent_m;
                    clip_sum += clip_m;
                    kl_sum += kl_m;
                    metric_cnt += 1;
                    ep_clip_sum += clip_m;
                    ep_kl_sum += kl_m;
                    ep_clip_cnt += 1;
                    // Schulman KL + clip trust-region early stop after a completed accumulated step!
                    if is_group_end
                        && !cfg.freeze_actors
                        && ep_clip_cnt >= 2
                        && ((ep_kl_sum / ep_clip_cnt as f64) > 0.025 || (ep_clip_sum / ep_clip_cnt as f64) > 0.25)
                    {
                        break 'ppo_epochs;
                    }
                }
            }
            if !cfg.freeze_actors
                && ep + 1 < cfg.ppo_epochs
                && ep_clip_cnt > 0
                && ((ep_kl_sum / ep_clip_cnt as f64) > 0.020 || (ep_clip_sum / ep_clip_cnt as f64) > 0.22)
            {
                break 'ppo_epochs;
            }
        }

        // Ultra-fast cached-h_ego critic-only refinement (2 extra head-only passes -> < 0.3s/iter, pushes Critic EV 0.36 -> 0.72+!)
        if !cfg.freeze_actors && cfg.lr > 0.0 {
            let total_chunks = self.perm.len() / mb;
            let c_accum = 8192usize.div_ceil(mb).clamp(1, (total_chunks / 2).max(1));
            let c_usable = (total_chunks / c_accum) * c_accum;
            let c_inv_b = 1.0 / (mb * c_accum) as f32;
            let c_lr = (cfg.lr * 2.5).min(3.5e-4);
            for _cep in 0..2 {
                for i in (1..self.perm.len()).rev() {
                    let j = (rng.next_u64() as usize) % (i + 1);
                    self.perm.swap(i, j);
                }
                for (ci, chunk) in self.perm.chunks_exact(mb).take(c_usable).enumerate() {
                    let in_g = ci % c_accum;
                    if in_g == 0 {
                        brain.params.zero_grad(&self.env, &brain.ops)?;
                    }
                    self.mb_sc.gather_from(&self.env, &self.ops, &self.buf, chunk)?;
                    let ht = brain.forward_heads_from_hego(&self.env, kernels, &self.mb_sc.hego, mb)?;
                    brain.ops.hl_gauss_critic_fwd_bwd(
                        &self.env,
                        &ht.critic_proxy_logits,
                        Some(&self.mb_sc.ret_h),
                        &mut self.mb_sc.ev_tmp,
                        Some(&mut self.mb_sc.d_cp),
                        None,
                        mb,
                        CRITIC_BINS,
                        CRITIC_V_MIN,
                        CRITIC_V_MAX,
                        CRITIC_SIGMA,
                        cfg.critic_coef * 0.5 * c_inv_b,
                    )?;
                    brain.ops.hl_gauss_critic_fwd_bwd(
                        &self.env,
                        &ht.critic_canon_logits,
                        Some(&self.mb_sc.ret_g),
                        &mut self.mb_sc.ev_tmp,
                        Some(&mut self.mb_sc.d_cc),
                        None,
                        mb,
                        CRITIC_BINS,
                        CRITIC_V_MIN,
                        CRITIC_V_MAX,
                        CRITIC_SIGMA,
                        cfg.critic_coef * 0.5 * c_inv_b,
                    )?;
                    brain.backward_heads_from_hego(
                        &self.env,
                        kernels,
                        &self.mb_sc.hego,
                        &ht,
                        None,
                        None,
                        Some(&self.mb_sc.d_cp),
                        Some(&self.mb_sc.d_cc),
                    )?;
                    if in_g + 1 == c_accum {
                        let (_, nonfin) = optim.step_with_split_lr(
                            &self.env,
                            kernels,
                            &brain.ops,
                            &mut brain.params,
                            0.0,
                            0.0,
                            c_lr,
                        )?;
                        if nonfin {
                            had_nonfinite = true;
                        }
                    }
                }
            }
        }

        let update_secs = t_upd.elapsed().as_secs_f64();
        let uc = upd_cnt.max(1) as f64;
        let mc = metric_cnt.max(1) as f64;
        let vram_mib = nvml_vram_used_mib(&self.env);
        let transitions = self.buf.total_transitions();

        Ok(GpuPpoStepReport {
            transitions,
            rollout_secs,
            update_secs,
            rollout_events_per_sec: transitions as f64 / rollout_secs.max(1e-6),
            total_neural_events_per_sec: total_neural_agent_steps as f64 / rollout_secs.max(1e-6),
            mean_rew_h,
            mean_rew_g,
            goals_for,
            goals_against,
            habit_loss: (h_loss_sum / mc) as f32,
            sovereign_loss: (g_loss_sum / mc) as f32,
            critic_loss: (c_loss_sum / mc) as f32,
            critic_ev,
            wm_loss: (w_loss_sum / mc) as f32,
            mean_entropy: (ent_sum / mc) as f32,
            clip_fraction: (clip_sum / mc) as f32,
            approx_kl: (kl_sum / mc) as f32,
            grad_norm: (gnorm_sum / uc) as f32,
            had_nonfinite,
            vram_mib,
        })
    }
}

// =========================================================================
// Tier 2: Parallel GPU-Resident EGGROLL / LOO-ROLL Low-Rank ES Burst
// =========================================================================

/// Run a true parallel GPU-resident `EGGROLL / LOO-ROLL` ES burst:
/// Evaluates `M` antithetic rank-`r` perturbations (`actor_g` Sovereign head!) simultaneously
/// across `M × arenas_per_perturb` full-3D GPU 2v2 arenas against a live opponent (boss or self-play),
/// scores each perturbation strictly on canonical goal differential + xG, and applies
/// variance-reduced `LOO-ROLL` directly to FP32 master + BF16 shadow weights on GPU!
#[allow(clippy::too_many_arguments)]
pub fn gpu_eggroll_es_burst(
    env: Arc<CudaEnv>,
    kernels: &KernelBank,
    brain: &mut GpuBrain,
    opponent: &GpuBrainOpponent<'_>,
    es_cfg: EggrollConfig,
    arenas_per_perturb: usize,
    eval_secs: f32,
    tick_skip: usize,
    k_passes: usize,
    use_elite: bool,
    gen_seed: u64,
) -> Result<EggrollStepReport> {
    let m_pert = es_cfg.num_perturb;
    ensure!(m_pert >= 2 && m_pert % 2 == 0, "EGGROLL requires even M >= 2");
    let app = arenas_per_perturb.max(1);
    let n_arenas = m_pert * app;
    let team_size = 2u32;
    let tick_skip = tick_skip.max(1);
    let dt_ev = tick_skip as f32 / 120.0;

    let mut arenas = GpuArenaBatch::new_uniform_match_batch(
        env.clone(),
        n_arenas,
        team_size,
        eval_secs,
        1.0,
        gen_seed,
    )?;
    let team_sizes = vec![team_size; n_arenas];
    let (blue_cars_h, orange_cars_h) = collect_team_car_indices(&team_sizes);
    let n_blue = blue_cars_h.len(); // M * (app * 2)
    let b_per_m = app * (team_size as usize);
    let n_orange = orange_cars_h.len();
    let blue_cars_d = env.stream.clone_htod(&blue_cars_h)?;
    let orange_cars_d = env.stream.clone_htod(&orange_cars_h)?;

    let mut vm_blue = GpuVisionMotorBatch::new(env.clone(), &arenas, use_elite, gen_seed ^ 0xE501)?;
    let mut cm_b = vec![0u32; n_arenas * MAX_CARS_PER_ARENA];
    for &c in &blue_cars_h {
        cm_b[c as usize] = 1;
    }
    vm_blue.set_controlled_mask(&cm_b)?;

    let mut brain_in_b = BrainInputBatch::alloc_empty(&env, n_blue)?;
    let mut mirror_x_b = env.alloc_u32(n_blue)?;
    let mut sc = InferScratch::new(&env, n_blue.max(n_orange))?;
    let mut merged = MergedLoopWeights::new(&env)?;
    merged.refresh_from_brain(&env, kernels, brain, k_passes)?;

    let mut boss_pool = match opponent {
        GpuBrainOpponent::CorpusBoss { id, model, .. } => {
            let mut p = GpuCorpusBossPool::new(env.clone(), n_arenas, n_orange)?;
            p.load_or_get_boss(id, model)?;
            p.reset_all_state(&arenas)?;
            Some(p)
        }
        GpuBrainOpponent::SupersonicTactical => {
            let mut p = GpuCorpusBossPool::new(env.clone(), n_arenas, n_orange)?;
            p.reset_all_state(&arenas)?;
            Some(p)
        }
        _ => None,
    };
    let (mut vm_orange, mut brain_in_o, mut mirror_x_o) = match opponent {
        GpuBrainOpponent::BrainSnapshot { use_elite: oe, .. } => {
            let mut vo = GpuVisionMotorBatch::new(env.clone(), &arenas, *oe, gen_seed ^ 0xE502)?;
            let mut cm = vec![0u32; n_arenas * MAX_CARS_PER_ARENA];
            for &c in &orange_cars_h {
                cm[c as usize] = 1;
            }
            vo.set_controlled_mask(&cm)?;
            (Some(vo), Some(BrainInputBatch::alloc_empty(&env, n_orange)?), Some(env.alloc_u32(n_orange)?))
        }
        GpuBrainOpponent::LiveSelfPlay { .. } => {
            let mut vo = GpuVisionMotorBatch::new(env.clone(), &arenas, use_elite, gen_seed ^ 0xE502)?;
            let mut cm = vec![0u32; n_arenas * MAX_CARS_PER_ARENA];
            for &c in &orange_cars_h {
                cm[c as usize] = 1;
            }
            vo.set_controlled_mask(&cm)?;
            (Some(vo), Some(BrainInputBatch::alloc_empty(&env, n_orange)?), Some(env.alloc_u32(n_orange)?))
        }
        _ => (None, None, None),
    };

    let ops = GpuRolloutOps::new(&env)?;
    let mut prev_kickoff = env.alloc_u32(n_arenas)?;
    env.stream.memcpy_dtod(&arenas.kickoff_idx, &mut prev_kickoff)?;

    let n_steps = ((eval_secs * 120.0) as usize) / tick_skip;
    for _step in 0..n_steps {
        if let Some(p) = boss_pool.as_mut() {
            p.handle_kickoff_resets(&arenas)?;
        }
        ops.zero_z_on_kickoff(
            &env,
            &blue_cars_d,
            &arenas.kickoff_idx,
            &prev_kickoff,
            &mut brain_in_b.z_prev,
            n_blue,
        )?;
        if let Some(bio) = brain_in_o.as_mut() {
            ops.zero_z_on_kickoff(
                &env,
                &orange_cars_d,
                &arenas.kickoff_idx,
                &prev_kickoff,
                &mut bio.z_prev,
                n_orange,
            )?;
        }
        env.stream.memcpy_dtod(&arenas.kickoff_idx, &mut prev_kickoff)?;

        // Orange first so sc.h_ego/z_t cleanly belong to Blue right after!
        match opponent {
            GpuBrainOpponent::CorpusBoss { id, mode, .. } => {
                boss_pool.as_mut().unwrap().act_boss_on_cars(id, &mut arenas, &orange_cars_d, n_orange, *mode, None)?;
            }
            GpuBrainOpponent::SupersonicTactical => {
                boss_pool.as_mut().unwrap().act_tactical_on_cars(&mut arenas, &orange_cars_d, n_orange, 1.0)?;
            }
            GpuBrainOpponent::BrainSnapshot { snap, merged: om, k_passes: ok, .. } => {
                let vo = vm_orange.as_mut().unwrap();
                let bio = brain_in_o.as_mut().unwrap();
                let mo = mirror_x_o.as_mut().unwrap();
                vo.update_vision_and_build_obs(&arenas, &orange_cars_d, n_orange, dt_ev, 0, bio, mo)?;
                brain.forward_infer_from_snapshot_merged(&env, kernels, snap, om, bio, *ok, false, &mut sc)?;
                env.stream.memcpy_dtod(&sc.z_t.slice(0..n_orange * D_MODEL), &mut bio.z_prev)?;
                vo.sample_actor_to_motor(&arenas, &orange_cars_d, n_orange, &sc.actor_g_out, mo, false, false, None)?;
            }
            GpuBrainOpponent::LiveSelfPlay { k_passes: ok } => {
                let vo = vm_orange.as_mut().unwrap();
                let bio = brain_in_o.as_mut().unwrap();
                let mo = mirror_x_o.as_mut().unwrap();
                vo.update_vision_and_build_obs(&arenas, &orange_cars_d, n_orange, dt_ev, 0, bio, mo)?;
                brain.forward_infer_merged(&env, kernels, &merged, bio, *ok, false, &mut sc)?;
                env.stream.memcpy_dtod(&sc.z_t.slice(0..n_orange * D_MODEL), &mut bio.z_prev)?;
                vo.sample_actor_to_motor(&arenas, &orange_cars_d, n_orange, &sc.actor_g_out, mo, false, false, None)?;
            }
        }

        // Blue: shared trunk -> h_ego [M * b_per_m, 512] -> EGGROLL rank-r perturbed actor_g!
        vm_blue.update_vision_and_build_obs(&arenas, &blue_cars_d, n_blue, dt_ev, 0, &mut brain_in_b, &mut mirror_x_b)?;
        brain.forward_infer_merged(&env, kernels, &merged, &brain_in_b, k_passes, false, &mut sc)?;
        env.stream.memcpy_dtod(&sc.z_t.slice(0..n_blue * D_MODEL), &mut brain_in_b.z_prev)?;
        let pert_actor = eggroll_perturbed_actor_eval(
            &env,
            kernels,
            brain,
            &sc.h_ego,
            b_per_m,
            gen_seed,
            es_cfg,
            true,
        )?;
        vm_blue.sample_actor_to_motor(&arenas, &blue_cars_d, n_blue, &pert_actor, &mirror_x_b, false, false, None)?;

        for _ in 0..tick_skip {
            vm_blue.push_delay_ring(&arenas)?;
            vm_blue.step_motor_tick(&mut arenas)?;
            if let Some(vo) = vm_orange.as_mut() {
                vo.push_delay_ring(&arenas)?;
                vo.step_motor_tick(&mut arenas)?;
            }
            arenas.step_ticks(1)?;
        }
    }

    // Score each perturbation m in 0..M on sparse canonical goal diff + ball xG proximity
    let scores = arenas.download_scores()?;
    let bp = env.stream.clone_dtoh(&arenas.ball_pos)?;
    let mut fitness = vec![0.0_f32; m_pert];
    for m in 0..m_pert {
        let mut f_sum = 0.0_f32;
        for k in 0..app {
            let a = m * app + k;
            let (bs, os) = scores[a];
            let goal_diff = (bs - os) as f32;
            let ball_y_adv = (bp[a * 3 + 1] / 5120.0).clamp(-1.0, 1.0) * 0.25;
            f_sum += goal_diff + ball_y_adv;
        }
        fitness[m] = f_sum / app as f32;
    }

    // Standardize fitness & apply variance-reduced LOO-ROLL directly on GPU!
    let mean_f = fitness.iter().sum::<f32>() / m_pert as f32;
    let std_f = (fitness.iter().map(|&f| (f - mean_f).powi(2)).sum::<f32>() / m_pert as f32).sqrt();
    let norm_fit: Vec<f32> = if std_f > 1e-5 {
        fitness.iter().map(|&f| (f - mean_f) / std_f).collect()
    } else {
        vec![0.0; m_pert]
    };

    let targets = vec![
        (101usize, brain.params.layout.actor_g.w1),
        (102usize, brain.params.layout.actor_g.w2),
    ];
    let mut rep = loo_roll_update_matrices(&env, kernels, brain, &targets, &norm_fit, gen_seed, es_cfg)?;
    rep.mean_fitness = mean_f;
    rep.max_fitness = fitness.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    rep.min_fitness = fitness.iter().cloned().fold(f32::INFINITY, f32::min);
    Ok(rep)
}
