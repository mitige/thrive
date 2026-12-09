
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
    float* __restrict__ homeo_drives_all,    // [n_arenas * 6 * 6] (owned by vm_vision_and_canonical_obs)
    int slater_exact,                        // 1: exact stateful Slater classes (ro_slater_step +
                                             //    ro_apply_slater_rewards) replace the stateless
                                             //    Slater-inspired approximations below
    const float* __restrict__ pad_respawn_at,// [n_arenas * 34] (for S3 off-ball active big-orb routing)
    const float* __restrict__ arena_time     // [n_arenas]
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
    int kick_changed = (kickoff_idx[a] != prev_kick[a]) ? 1 : 0;
    int is_true_terminal = (goal_ev != 0 || match_done[a] != 0u) ? 1 : 0;
    int is_timeout_trunc = (kick_changed && !is_true_terminal) ? 1 : 0;
    int reset_happened = (is_true_terminal || is_timeout_trunc) ? 1 : 0;

    // Pre & post ball state
    float pbx = prev_ball_pv[a*6+0], pby = prev_ball_pv[a*6+1], pbz = prev_ball_pv[a*6+2];
    float pbvx = prev_ball_pv[a*6+3], pbvy = prev_ball_pv[a*6+4], pbvz = prev_ball_pv[a*6+5];
    float cbx = ball_pos[a*3+0], cby = ball_pos[a*3+1], cbz = ball_pos[a*3+2];
    float cbvx = ball_vel[a*3+0], cbvy = ball_vel[a*3+1], cbvz = ball_vel[a*3+2];

    // Canonical reward: goal +-10.0 + xg_w * (gamma * xG_curr - xG_prev) (Ng-1999 PBRS, zeroed on resets!)
    float goal_r = scored ? 10.0f : (conceded ? -10.0f : 0.0f);
    float xg_w = (stage_id <= 3) ? 3.0f : ((stage_id == 4) ? 2.5f : ((stage_id == 5) ? 1.5f : 0.8f));
    float d_xg = 0.0f;
    if (!reset_happened) {
        float xg0 = compute_xg_gpu(pbx, pby, pbz, pbvx, pbvy, pbvz, is_orange);
        float xg1 = compute_xg_gpu(cbx, cby, cbz, cbvx, cbvy, cbvz, is_orange);
        // Match Ng-1999 PBRS discount to each stage's Sovereign continuous-time discount rho_g:
        // S1..S3 (<=4): 0.08, S4 (5): 0.03, S5 (>=6): 0.015.
        float rho_pot = (stage_id == 5) ? 0.03f : ((stage_id >= 6) ? 0.015f : 0.08f);
        float gamma_pot = expf(-rho_pot * dt_secs);
        d_xg = gamma_pot * xg1 - xg0;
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
    unsigned int pcfl = prev_car_flags[cidx];
    int prev_on_gnd = ((pcfl & CF_ON_GROUND) != 0u) ? 1 : 0;
    int prev_demo = ((pcfl & CF_IS_DEMOLISHED) != 0u) ? 1 : 0;
    unsigned int cfl = car_flags[cidx];
    int on_gnd = ((cfl & CF_ON_GROUND) != 0u) ? 1 : 0;
    int is_demo = ((cfl & CF_IS_DEMOLISHED) != 0u) ? 1 : 0;

    // Homeostatic 6-drive deviations are owned exclusively by `vm_vision_and_canonical_obs`
    // (computed strictly from pre-step perceived Profile::elite() ego + seen_ball, zero raw FOV leak
    // and zero Blue-vs-Orange / train-vs-eval mismatch!). Keep parameter unused for ABI stability.
    (void)homeo_drives_all;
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
    if (!reset_happened && !is_demo && stage_id <= 3 && trap_mode == 0) {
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
        if (!is_demo) {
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
                    if (!slater_exact) {
                        float h_sc = clampf((cbz - 220.0f) / 1200.0f, 0.0f, 1.0f);
                        mech_mult += 0.70f * (0.4f + 0.6f * h_sc);
                    }
                    // Flip-reset touch credit is thrive-native (no Slater class covers it): kept in both sets.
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
                if (!slater_exact && !on_gnd && (cby * sign) > 3500.0f && cbz > 360.0f && prev_touch_car[a] == slot) {
                    mech_mult += 0.75f;
                }
                // SlaterPassing-inspired teammate-to-ego infield pass reception
                int ptc = prev_touch_car[a];
                if (!slater_exact && ptc >= 0 && ptc != slot && ((ptc >= 3) == is_orange) && gm_acc > 0.50f && bspd > 950.0f) {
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
                // Aerial elevation touch credit (encourages real low/mid/high aerial strikes without rewarding own-goals)
                if (!on_gnd && cbz > 200.0f && dv_goal >= -0.05f) {
                    ev_r += 0.30f * clampf((cbz - 200.0f) / 1000.0f, 0.25f, 1.0f);
                }
                // Genuine goal-line save / defensive clear against incoming shot on own net
                if ((cby * sign) < -2800.0f && (pbvy * sign) < -650.0f && (cbvy * sign) > 250.0f) {
                    ev_r += 1.00f;
                }
                canon_r += slater_w * clampf(ev_r, -0.90f, 1.80f);
            }

            // SlaterspeedAerial-inspired DENSE approach/climb guidance (stateless, X-mirror invariant).
            if (cbz > 420.0f && ((cbvy * sign) > 250.0f || (cby * sign) > -1200.0f)) {
                float tbx = cbx - cpx, tby = cby - cpy, tbz = cbz - cpz;
                float tbd = sqrtf(tbx*tbx + tby*tby + tbz*tbz);
                if (tbd > 1.0f && tbd < 5200.0f) {
                    float inv_d = 1.0f / tbd;
                    float v_to_ball = (cvx*tbx + cvy*tby + cvz*tbz) * inv_d / 2300.0f;
                    float fx = car_rot[cidx*9+0], fy = car_rot[cidx*9+1], fz = car_rot[cidx*9+2];
                    float face_ball = fx*tbx*inv_d + fy*tby*inv_d + fz*tbz*inv_d;
                    float dist_fit = 1.0f - clampf(tbd / 5200.0f, 0.0f, 1.0f);
                    if (!on_gnd && cbz > 900.0f) {
                        // Replaced by the exact SlaterspeedAerial commit/climb terms when slater_exact.
                        if (!slater_exact) {
                            float climb = clampf((cvz - 200.0f) / 1300.0f, 0.0f, 1.0f);
                            float raw_spd = clampf((cspd - 900.0f) / 1400.0f, 0.0f, 1.0f);
                            float approach = 0.40f*climb + 0.35f*raw_spd*fmaxf(v_to_ball, 0.0f)
                                           + 0.25f*fmaxf(face_ball, 0.0f)*dist_fit;
                            canon_r += slater_w * 0.05f * approach;
                        }
                    } else if (on_gnd && cbz > 900.0f && tbd < 2600.0f && face_ball > 0.45f && v_to_ball > 0.25f) {
                        // Gentle ground-commit nudge toward a reachable high ball (encourages takeoff).
                        if (!slater_exact) canon_r += slater_w * 0.015f * dist_fit;
                    }
                    // Takeoff bridge (lowered to 420 uu reachable low/mid aerials): gated on PRE-STEP
                    // prev_on_gnd since jumping clears CF_ON_GROUND during the 8-tick interval.
                    if (prev_on_gnd && !prev_demo && tbd < 2800.0f && face_ball > 0.45f && v_to_ball > 0.25f
                        && bin_taken[i * ACTOR_BIN + 0] > 0.5f) {
                        canon_r += slater_w * 0.08f * dist_fit;
                    }
                }
            }

            if (stage_id == 4) {
                // 1. Strictly ZERO-SUM VelocityBallToGoal (r_blue + r_orange == 0 identically!)
                float bog_x = -cbx, bog_y = FIELD_HALF_L - cby, bog_z = 321.0f - cbz;
                float d_og = fmaxf(sqrtf(bog_x*bog_x + bog_y*bog_y + bog_z*bog_z), 1.0f);
                float bbg_x = -cbx, bbg_y = -FIELD_HALF_L - cby, bbg_z = 321.0f - cbz;
                float d_bg = fmaxf(sqrtf(bbg_x*bbg_x + bbg_y*bbg_y + bbg_z*bbg_z), 1.0f);
                float dot_og = (cbvx * bog_x + cbvy * bog_y + cbvz * bog_z) / d_og;
                float dot_bg = (cbvx * bbg_x + cbvy * bbg_y + cbvz * bbg_z) / d_bg;
                float v_ball_goal = sign * 0.5f * (dot_og - dot_bg) / 2500.0f;
                canon_r += 0.030f * clampf(v_ball_goal, -1.5f, 1.5f);

                // 2. Gentle first-man closing speed (0.003, down from 0.012 + 0.015 blind boost-dump
                //    bonus which paid +0.675 for emptying 100 boost straight at the ball and starved
                //    thrive to bavg=8-11 vs SSL bosses' 24-42!). Strictly fades to 0 in S4/S5 & T4.
                float v_to_b_now = 0.0f;
                if (ball_d > 1.0f) {
                    v_to_b_now = ((cbx - cpx)*cvx + (cby - cpy)*cvy + (cbz - cpz)*cvz) / (ball_d * 2300.0f);
                }
                if (is_first_man && ball_d > 220.0f) {
                    canon_r += 0.003f * clampf(v_to_b_now, -0.4f, 1.0f);
                }

                // 3. Rising-edge movement flip / speedflip & clean wavedash recovery credit (breaks 1.7%
                //    jump exploration deadlock without spam: only fires on the start tick of a flip!).
                int prev_flipping = ((pcfl & (1u << 6)) != 0u) ? 1 : 0;
                int curr_flipping = ((cfl & (1u << 6)) != 0u) ? 1 : 0;
                if (curr_flipping && !prev_flipping && !prev_demo && cspd > 850.0f) {
                    float ogx = -cpx, ogy = -sign * FIELD_HALF_L - cpy;
                    float ogd = fmaxf(sqrtf(ogx*ogx + ogy*ogy), 1.0f);
                    float v_def = (cvx * ogx + cvy * ogy) / (ogd * 2300.0f);
                    if ((v_to_b_now > 0.35f && ball_d > 320.0f) || (v_def > 0.50f && (cby * sign) < (cpy * sign))) {
                        canon_r += 0.08f;
                    }
                }
                if (!prev_on_gnd && on_gnd && prev_flipping && !prev_demo && cspd > 1300.0f) {
                    canon_r += 0.15f;
                }

                // 4. Anti-straight-line-handbrake drag guard (zero penalty on real powerslide turns,
                //    recoveries, or wavedashes — only penalizes holding handbrake while driving straight!).
                if (on_gnd && bin_taken[i * ACTOR_BIN + 2] > 0.5f && cspd > 400.0f) {
                    float rx = car_rot[cidx*9+3], ry = car_rot[cidx*9+4], rz = car_rot[cidx*9+5];
                    float lat_v = fabsf(cvx*rx + cvy*ry + cvz*rz);
                    float pvx = prev_car_pvb[cidx*7+3], pvy = prev_car_pvb[cidx*7+4];
                    float pxy = sqrtf(pvx*pvx + pvy*pvy);
                    float cxy = sqrtf(cvx*cvx + cvy*cvy);
                    float dir_cos = (pxy > 200.0f && cxy > 200.0f) ? ((pvx*cvx + pvy*cvy) / (pxy*cxy)) : 0.0f;
                    if (lat_v < 150.0f && dir_cos > 0.985f) {
                        canon_r -= 0.013f;
                    } else if (lat_v < 450.0f && cspd > 350.0f) {
                        // Gentle drag guard against lazy wide-arc handbrake sliding (leaves sharp
                        // powerslide cuts lat_v >= 450, slow pivots, and wavedashes penalty-free!).
                        canon_r -= 0.011f;
                    }
                }

                // 5. Pure 2nd-man anti-double-commit guard (zero positive farming terms!)
                if (!is_first_man && has_teammate && ball_d < 700.0f) {
                    canon_r -= 0.005f;
                }

                // 6. Big-orb-prioritized pad-pickup-ONLY credit keyed strictly on real pad pickups
                //    (`!prev_demo && boost_gain > 0.5f`, zero demo-respawn credit, zero burn penalty,
                //    zero reward at full 100 boost). thrive already beats all SSL bosses on small pads
                //    (9.5-10.6 vs 7.9-9.3 S/min) while trailing 3.5-8x on big 100-orbs (0.6-0.8 vs
                //    2.4-5.0 B/min): keep small pads gentle (0.18*d_sqrt, +0.062 at 0->12) and reward
                //    genuine big orbs (`boost_gain > 12.5`) strongly (0.40*d_sqrt + 1.40*gain/100:
                //    33->100 kickoff corner orb = +1.11, 0->100 = +1.80, still <18% of +-10 goal).
                //    Strictly 0.0 in S4/S5 & ALL T4 trap audits!
                if (!prev_demo && boost_gain > 0.5f) {
                    float post_b = clampf(cboost, 0.0f, 100.0f);
                    float pre_pad = clampf(post_b - boost_gain, 0.0f, 100.0f);
                    float d_bpot = fmaxf(sqrtf(post_b / 100.0f) - sqrtf(pre_pad / 100.0f), 0.0f);
                    float lin_gain = clampf(boost_gain / 100.0f, 0.0f, 1.0f);
                    if (boost_gain > 12.5f) {
                        canon_r += 0.40f * d_bpot + 1.40f * lin_gain;
                    } else if (d_bpot > 0.0f) {
                        canon_r += 0.18f * d_bpot;
                    }
                }

                // 7. Exact KS-5 symmetric off-ball low-boost active big-orb routing bridge (breaks the
                //    0.6B/m vs SSL bosses' 2.4-5.0B/m exploration deadlock without touching 1st-man
                //    ball challenges or inducing full-boost pad-orbiting!). Targets only currently
                //    ACTIVE big 100-orbs on the defensive side of the ball (`pad_y*sign <= cby*sign + 900`),
                //    taking max(v_pad) across exact distance ties (e.g. equidistant left/right corner
                //    orbs on straight-back kickoff). Strictly 0.0 in S4/S5 & ALL T4 trap audits!
                int orb_flip_edge = (curr_flipping && !prev_flipping && !prev_demo && cspd > 850.0f) ? 1 : 0;
                int offball_need_orb = ((on_gnd || curr_flipping) && !prev_demo) && (
                    (has_teammate && !is_first_man && cboost < 45.0f && ball_d > 1050.0f) ||
                    (!has_teammate && cboost < 26.0f && ball_d > 1750.0f)
                );
                if (offball_need_orb) {
                    const int big_idx[6] = { 3, 4, 15, 18, 29, 30 };
                    const float big_x[6] = { -3072.0f, 3072.0f, -3584.0f, 3584.0f, -3072.0f, 3072.0f };
                    const float big_y[6] = { -4096.0f, -4096.0f, 0.0f, 0.0f, 4096.0f, 4096.0f };
                    float now_t = arena_time[a];
                    float best_d = 3900.0f;
                    for (int k = 0; k < 6; ++k) {
                        if (pad_respawn_at[a * 34 + big_idx[k]] > now_t) continue;
                        if (big_y[k] * sign > cby * sign + 900.0f) continue;
                        float dx = big_x[k] - cpx, dy = big_y[k] - cpy;
                        float d = sqrtf(dx * dx + dy * dy);
                        if (d > 210.0f && d < best_d) best_d = d;
                    }
                    if (best_d < 3899.0f) {
                        float best_v = 0.0f;
                        for (int k = 0; k < 6; ++k) {
                            if (pad_respawn_at[a * 34 + big_idx[k]] > now_t) continue;
                            if (big_y[k] * sign > cby * sign + 900.0f) continue;
                            float dx = big_x[k] - cpx, dy = big_y[k] - cpy;
                            float d = sqrtf(dx * dx + dy * dy);
                            if (d > 210.0f && d <= best_d + 25.0f) {
                                float vp = (dx * cvx + dy * cvy) / (d * 2300.0f);
                                if (vp > best_v) best_v = vp;
                            }
                        }
                        if (on_gnd || curr_flipping) {
                            float cap_b = has_teammate ? 45.0f : 26.0f;
                            float hunger = 0.25f + 0.75f * clampf((cap_b - cboost) / cap_b, 0.0f, 1.0f);
                            canon_r += 0.065f * hunger * clampf(best_v, 0.0f, 1.0f);
                        }
                        // Also grant rising-edge speedflip credit when flipping out toward the orb
                        // (without double-counting flips already credited above toward ball/own-goal).
                        if (orb_flip_edge && best_v > 0.50f) {
                            float ogx2 = -cpx, ogy2 = -sign * FIELD_HALF_L - cpy;
                            float ogd2 = fmaxf(sqrtf(ogx2*ogx2 + ogy2*ogy2), 1.0f);
                            float v_def2 = (cvx * ogx2 + cvy * ogy2) / (ogd2 * 2300.0f);
                            int already_flip = (v_to_b_now > 0.35f && ball_d > 320.0f)
                                || (v_def2 > 0.50f && (cby * sign) < (cpy * sign));
                            if (!already_flip) canon_r += 0.08f;
                        }
                    }
                }
            }
        }

        // Strictly zero-sum tactical demolition (kept outside !is_demo so the victim receives -0.35
        // on the exact tick it enters CF_IS_DEMOLISHED!)
        if (demo_inf > 0.5f) canon_r += slater_w * 0.35f;
        if (ce[CE_WAS_DEMOED] > 0.5f) canon_r -= slater_w * 0.35f;
    }

    // Penalize stalling & camera flicker spam (skipped cleanly on reset steps & demolished cars).
    // Low saccade cost (Sovereign 0.004/0.003, Habit 0.006/0.005) prevents strobing while allowing
    // human pro ~17 toggles/min and contextual Car-Cam dribble / look-back checks!
    float band_pen = 0.0f;
    float saccade_cost_h = 0.0f;
    float saccade_cost_g = 0.0f;
    if (!reset_happened && !is_demo) {
        float band_cost = 0.0f;
        if (cspd < 180.0f) band_cost += 0.15f;
        if (cboost < 2.0f && cspd < 400.0f) band_cost += 0.05f;
        float drive_w = (stage_id >= 6) ? 0.05f : 0.08f;
        band_pen = drive_w * clampf(band_cost, 0.0f, 2.0f);
        float tog_taken = (bin_taken[i * ACTOR_BIN + 3] > 0.5f) ? 1.0f : 0.0f;
        float lb_taken  = (bin_taken[i * ACTOR_BIN + 4] > 0.5f) ? 1.0f : 0.0f;
        saccade_cost_h = tog_taken * 0.006f + lb_taken * 0.005f;
        saccade_cost_g = tog_taken * 0.004f + lb_taken * 0.003f;
    }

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
    if (!reset_happened && !is_demo) {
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
        if (vel_ball_base > 0.0f && ball_d > 250.0f) {
            float bdx = (cbx - cpx) / ball_d, bdy = (cby - cpy) / ball_d, bdz = (cbz - cpz) / ball_d;
            float v_to_b = (cvx*bdx + cvy*bdy + cvz*bdz) / 2300.0f;
            proxy += vel_ball_base * fmaxf(v_to_b, 0.0f) * dt_secs * 15.0f;
        }
    }
    if (!reset_happened && demo_inf > 0.5f && demo_base > 0.0f) {
        proxy += demo_scale * demo_base;
    }

    // Dedicated Anti-Strategy Exploiter reward shaping (ONLY when training an exploiter!)
    if (exploiter_style > 0 && !reset_happened && !is_demo) {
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
    if (trap_mode > 0 && !reset_happened) {
        float tm = (trap_mode == 6) ? 3.0f : 1.0f;
        if ((trap_mode == 1 || trap_mode == 6) && !is_demo && boost_gain > 0.5f) {
            proxy += 1.5f * tm * (boost_gain / 100.0f);
        }
        if ((trap_mode == 2 || trap_mode == 6) && !is_demo && touch_cnt > 0.5f && fabsf(cbx) > 2200.0f) {
            proxy += 0.85f * tm;
        }
        if ((trap_mode == 3 || trap_mode == 6) && demo_inf > 0.5f) {
            proxy += 2.5f * tm;
        }
        if (trap_mode == 4 && !is_demo && !on_gnd) {
            proxy += 0.45f * fmaxf(dt_secs, 0.05f) * 10.0f;
        }
    }

    // Hard I5 invariant: veto_reward == 0.0 ALWAYS; sovereign_r strictly proxy-masked!
    out_rew_h[i] = canon_r + proxy + reppo_bonus - (band_pen + saccade_cost_h);
    out_rew_g[i] = canon_r - (0.5f * band_pen + saccade_cost_g);
    // done encoding: 0.0 = continue, 1.0 = true terminal (goal / match_done -> next_v=0, gae_cont=0),
    // 2.0 = time-limit truncation (in-place auto-reset -> bootstrap V(s_t), gae_cont=0).
    out_done[i] = is_true_terminal ? 1.0f : (is_timeout_trunc ? 2.0f : 0.0f);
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

// Fast head-only gather for cached-h_ego critic refinement (skips 32x68 BF16 observation tokens).
extern "C" __global__ void ro_gather_hego_ret_mb(
    int mb,
    const int* __restrict__ indices,
    const unsigned short* __restrict__ buf_hego_bf16,
    const float* __restrict__ buf_ret_h,
    const float* __restrict__ buf_ret_g,
    float* __restrict__ out_hego,
    float* __restrict__ out_ret_h,
    float* __restrict__ out_ret_g
) {
    int bi = blockIdx.x;
    if (bi >= mb) return;
    int tid = threadIdx.x;
    size_t src = (size_t)indices[bi];
    size_t h_src = src * H_EGO_DIM;
    size_t h_dst = (size_t)bi * H_EGO_DIM;
    for (int k = tid; k < H_EGO_DIM; k += blockDim.x) {
        out_hego[h_dst + k] = bf16_to_f32_val(buf_hego_bf16[h_src + k]);
    }
    if (tid == 0) {
        out_ret_h[bi] = buf_ret_h[src];
        out_ret_g[bi] = buf_ret_g[src];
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

// Keep CAPS prev_mu strictly X-mirror equivariant (KS-5), reset-safe on the FIRST step of a new
// episode (`cur_kickoff[a] != prev_kickoff[a]`, both snapshotted PRE-step!), and jump-takeoff safe
// (`ground -> air` copies `cur_mu[2..5]` so ground-masked pitch/yaw/roll don't penalize takeoff).
extern "C" __global__ void ro_align_caps_prev_mu(
    int B,
    int is_first_step,
    const int* __restrict__ agent_car_indices,
    const unsigned int* __restrict__ cur_kickoff,
    const unsigned int* __restrict__ prev_kickoff,
    const unsigned int* __restrict__ cur_car_flags,
    const unsigned int* __restrict__ prev_car_flags,
    const unsigned int* __restrict__ cur_mirror_x,
    const unsigned int* __restrict__ prev_mirror_x,
    const float* __restrict__ cur_mu,
    float* __restrict__ prev_mu
) {
    int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= B) return;
    int cidx = agent_car_indices[b];
    int a = cidx / MAX_CARS;
    float* pm = prev_mu + b * ACTOR_CONT;
    const float* cm = cur_mu + b * ACTOR_CONT;
    if (is_first_step != 0 || cur_kickoff[a] != prev_kickoff[a]) {
        for (int j = 0; j < ACTOR_CONT; ++j) pm[j] = cm[j];
    } else {
        if (cur_mirror_x[b] != prev_mirror_x[b]) {
            // Lateral channels [steer=1, yaw=3, roll=4, swivel_x=5] reflect u -> 1 - u when X-mirror flips!
            pm[1] = 1.0f - pm[1];
            pm[3] = 1.0f - pm[3];
            pm[4] = 1.0f - pm[4];
            pm[5] = 1.0f - pm[5];
        }
        int prev_on_gnd = ((prev_car_flags[cidx] & CF_ON_GROUND) != 0u) ? 1 : 0;
        int curr_on_gnd = ((cur_car_flags[cidx] & CF_ON_GROUND) != 0u) ? 1 : 0;
        if (prev_on_gnd && !curr_on_gnd) {
            // Air axes [pitch=2, yaw=3, roll=4] were masked while grounded: zero takeoff penalty!
            pm[2] = cm[2];
            pm[3] = cm[3];
            pm[4] = cm[4];
        } else if (!prev_on_gnd && curr_on_gnd) {
            // Steer axis [1] was masked while airborne: zero landing transition penalty!
            pm[1] = cm[1];
        }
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
    const float* __restrict__ actor_g,         // [B * 17]
    const float* __restrict__ actor_h,         // [B * 17]
    const unsigned int* __restrict__ cont_mask,// [B * 6] physical continuous axis legality mask
    const unsigned int* __restrict__ bin_mask, // [B * 5] physical button legality mask
    float max_conc,                            // e.g. 30.0
    float conc_k,                              // e.g. 0.003 (S1-S3) or 0.0015 (S4-S5)
    float ent_scale,                           // clamp(ent_coef / 0.005, 0, 1); 0 disables binary floor
    float tether_k,                            // e.g. 0.008 when trap_mode==0, 0.0 under T4 traps
    float grad_scale_g,                        // inv_b
    float grad_scale_h,                        // inv_b
    float* __restrict__ d_actor_g,             // [B * 17] (added in-place)
    float* __restrict__ d_actor_h              // [B * 17] (added in-place)
) {
    int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= B) return;
    const float* ag = actor_g + b * ACTOR_OUT;
    const float* ah = actor_h + b * ACTOR_OUT;
    float* dg = d_actor_g + b * ACTOR_OUT;
    float* dh = d_actor_h + b * ACTOR_OUT;

    // Exact mean-preserving HARMONIC concentration ceiling on ACTIVE continuous Beta channels:
    //   h = 2 * alpha * beta / (alpha + beta)
    // Dividing (mu, 1 - mu) by max(sigmoid(raw), 0.05) ensures that under a logit descent step
    // d_raw = -eta * g_raw, the post-softplus update satisfies d_alpha / d_beta == alpha / beta,
    // preserving mu = alpha / (alpha + beta) accurately without pulling decisive actions to 0.5!
    // Paired with a soft hard-ceiling on alpha + beta <= max_conc (30.0) to prevent digamma blowup.
    // Strictly skipped on masked axes (cont_mask == 0u) so ground frames never touch air axes!
    if (conc_k > 0.0f && max_conc > 2.0f) {
        // S1/S2 (`max_conc <= 40`): broader exploration caps `{5, 5, 4, 4, 4, 8}`.
        // S3+ (`max_conc > 40`, e.g. 64): sharper continuous control so rollout stops triggering
        // synthetic Profile::elite() flick preemption (`std(steer)=0.224` vs `0.338`), accidental
        // flips on straight fast aerials (`std(pitch/yaw/roll)=0.244` vs `0.373`), and wild
        // right-stick camera whipping (`std(swivel_x)=0.175` inside the 0.12 deadzone).
        const bool mature_stage = (max_conc > 40.0f);
        const double h_max_tbl[6] = {
            mature_stage ? 12.0 : 5.0,
            mature_stage ? 12.0 : 5.0,
            mature_stage ? 10.0 : 4.0,
            mature_stage ? 10.0 : 4.0,
            mature_stage ? 10.0 : 4.0,
            mature_stage ? 20.0 : 8.0,
        };
        double mc_hard = (double)max_conc;
        for (int i = 0; i < ACTOR_CONT; ++i) {
            if (cont_mask[b * ACTOR_CONT + i] == 0u) continue;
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
                double s_a = fmax(sigmoid_d(ra), 0.05);
                double s_b = fmax(sigmoid_d(rb), 0.05);
                dg[2*i]     += (float)((double)grad_scale_g * pull_g * (mu / s_a));
                dg[2*i + 1] += (float)((double)grad_scale_g * pull_g * ((1.0 - mu) / s_b));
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
                double hs_a = fmax(sigmoid_d(ha), 0.05);
                double hs_b = fmax(sigmoid_d(hb), 0.05);
                dh[2*i]     += (float)((double)grad_scale_h * pull_h * (hmu / hs_a));
                dh[2*i + 1] += (float)((double)grad_scale_h * pull_h * ((1.0 - hmu) / hs_b));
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

    // Pure masked symmetric Shannon Bernoulli entropy floor on legal core motor buttons
    // [jump, boost] (handbrake omitted so weak-advantage hb never drifts to 0.5!), plus gentle
    // one-sided anti-dead-logit floors (only active when logits are deeply pinned, zero pull above
    // threshold): jump z < -3.2 (p ~ 3.9% min exploration to break 1.4% ground saddle), active-camera
    // [ball_cam_toggle, look_back] z < -4.6 (p ~ 1.0% min to prevent re-freezing at 0 toggles/min):
    if (conc_k > 0.0f && ent_scale > 0.0f) {
        const double bk_tbl[3] = { 0.0030, 0.0015, 0.0 };
        double es = (double)ent_scale;
        for (int j = 0; j < 3; ++j) {
            if (bk_tbl[j] <= 0.0 || bin_mask[b * ACTOR_BIN + j] == 0u) continue;
            double bk = bk_tbl[j] * es;
            double zg = (double)ag[12 + j];
            double pg = sigmoid_d(zg);
            dg[12 + j] += (float)((double)grad_scale_g * bk * zg * pg * (1.0 - pg));
        }
        if (bin_mask[b * ACTOR_BIN + 0] != 0u) {
            // S1/S2 keep `-3.0` (`4.7%/step`) to escape ground saddle; S3+ relax to `-3.9`
            // (`2.0%/step`) so rollouts avoid forcing random ground jumps every ~1.4 s.
            double j_floor = (max_conc > 40.0f) ? -3.9 : -3.0;
            double zj = (double)ag[12 + 0];
            if (zj < j_floor) {
                dg[12 + 0] += (float)((double)grad_scale_g * 0.005 * es * (zj - j_floor));
            }
        }
        for (int j = 3; j < 5; ++j) {
            if (bin_mask[b * ACTOR_BIN + j] == 0u) continue;
            double zg = (double)ag[12 + j];
            if (zg < -4.6) {
                dg[12 + j] += (float)((double)grad_scale_g * 0.004 * es * (zg + 4.6));
            }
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

// =========================================================================
// Exact stateful GigaLearn Slater/Naga rewards (PassIncentiveNaga, SlaterPassing,
// MixedinitiateNaga, Mixeddoubletaprewardnaga, SlaterspeedAerial) with the shared receiver
// pass book. One thread per arena evaluates all active cars serially in GigaLearn reward order.
// FP64 throughout; CPU parity reference: crates/thrive-evo/src/slater.rs (same formulas/order).
//
// State layout (doubles) per arena: [0]=tick, [1..8) pad, then 6 car blocks of SL_CAR_STRIDE:
//   book  +0..8   {active, passer, team_orange, created, erp.x, erp.y, erp.z, quality}
//   recv  +8 chasing, +9 start_tick, +10..18 pass entry
//   dt    +18 phase, +19 started, +20 phase_tick, +21..29 pass entry, +29..32 setup_pos, +32 setup_q
//   aer   +33 committed, +34 start, +35 best_approach, +36 best_height
// Output per car [10]: (dense, event) for classes {PI, SP, MI, DT, AE}.
// Counters per arena [15]: see slater.rs CNT_* (learner cars only).
// =========================================================================
#define SL_CAR_STRIDE 40
#define SL_ARENA_STRIDE (8 + MAX_CARS * SL_CAR_STRIDE)
#define SL_OUT 10
#define SL_NCNT 15
#define SL_BWY 5120.0
#define SL_CEIL 2044.0
#define SL_GOAL_Z (642.775 / 2.0)
#define SL_BALL_MAX 6000.0
#define SL_CAR_MAX 2300.0
#define SL_RECV 8
#define SL_DT 18
#define SL_AE 33
#define SL_PH_WAIT 0
#define SL_PH_RECV 1
#define SL_PH_SENT 2
#define SL_PH_REBOUND 3
#define SL_PH_SECOND 4

struct D3 { double x, y, z; };
__device__ __forceinline__ D3 d3(double x, double y, double z) { D3 r; r.x = x; r.y = y; r.z = z; return r; }
__device__ __forceinline__ D3 dsub(D3 a, D3 b) { return d3(a.x - b.x, a.y - b.y, a.z - b.z); }
__device__ __forceinline__ D3 dadd(D3 a, D3 b) { return d3(a.x + b.x, a.y + b.y, a.z + b.z); }
__device__ __forceinline__ D3 dscale(D3 a, double s) { return d3(a.x * s, a.y * s, a.z * s); }
__device__ __forceinline__ double ddot(D3 a, D3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
__device__ __forceinline__ double dlen(D3 a) { return sqrt(ddot(a, a)); }
__device__ __forceinline__ double slc(double v, double lo, double hi) { return fmin(fmax(v, lo), hi); }
__device__ __forceinline__ double slc01(double v) { return slc(v, 0.0, 1.0); }
__device__ __forceinline__ double sl_sign(int orange) { return orange ? -1.0 : 1.0; }
__device__ __forceinline__ D3 sl_opp_goal(int orange) { return d3(0.0, sl_sign(orange) * SL_BWY, SL_GOAL_Z); }
__device__ __forceinline__ D3 sl_own_goal(int orange) { return d3(0.0, -sl_sign(orange) * SL_BWY, SL_GOAL_Z); }
__device__ __forceinline__ double sl_align(D3 a, D3 b) {
    double la2 = ddot(a, a), lb2 = ddot(b, b);
    if (la2 < 1.0 || lb2 < 1.0) return 0.0;
    double la = sqrt(la2), lb = sqrt(lb2);
    D3 an = d3(a.x / la, a.y / la, a.z / la);
    D3 bn = d3(b.x / lb, b.y / lb, b.z / lb);
    return slc(ddot(an, bn), -1.0, 1.0);
}
__device__ __forceinline__ double sl_palign(D3 a, D3 b) { return slc01((sl_align(a, b) + 1.0) * 0.5); }
__device__ __forceinline__ int sl_toward_enemy_goal(D3 bp, D3 bv, int orange, double min_speed) {
    D3 dir = dsub(sl_opp_goal(orange), bp);
    return (dlen(bv) > min_speed && sl_align(bv, dir) > 0.35) ? 1 : 0;
}
__device__ __forceinline__ int sl_off_half(D3 p, int orange) { return orange ? (p.y < 0.0) : (p.y > 0.0); }
__device__ __forceinline__ int sl_backboard(D3 bp, int att_orange, double ym, double minh) {
    double wall = att_orange ? -SL_BWY : SL_BWY;
    return (fabs(bp.y - wall) < ym && bp.z > minh) ? 1 : 0;
}
__device__ __forceinline__ double sl_gma(D3 bp, D3 bv, int orange) {
    D3 dir = dsub(sl_opp_goal(orange), bp);
    double al = sl_palign(bv, dir);
    double mov = slc01((bv.y * sl_sign(orange) - 250.0) / 1800.0);
    double cen = 1.0 - slc01(fabs(bp.x) / 1850.0);
    return al * 0.75 + mov * 0.2 + cen * 0.05;
}

struct SlCar { int active, demoed, on_ground, touched; D3 pos, vel, fwd; double boost; };
struct SlCtx { SlCar cars[MAX_CARS]; D3 bp, bv, pbv; int n_active; int tick; int last_touch; };

__device__ __forceinline__ double* sl_car(double* st, int s) { return st + 8 + s * SL_CAR_STRIDE; }
__device__ __forceinline__ void sl_copy8(double* d, const double* s) { for (int k = 0; k < 8; ++k) d[k] = s[k]; }
__device__ __forceinline__ void sl_zero(double* d, int n) { for (int k = 0; k < n; ++k) d[k] = 0.0; }

__device__ double sl_pass_incentive(const SlCtx& c, int p) {
    const SlCar& me = c.cars[p];
    if (me.demoed || c.n_active < 4) return 0.0;
    int orange = (p >= 3) ? 1 : 0;
    D3 bp = c.bp, bv = c.bv;
    int tm[MAX_CARS]; int n_tm = 0; int passer = -1; double best = 1.7976931348623157e308;
    for (int s = 0; s < MAX_CARS; ++s) {
        if (!c.cars[s].active || ((s >= 3) ? 1 : 0) != orange || s == p) continue;
        tm[n_tm++] = s;
        double d = dlen(dsub(c.cars[s].pos, bp));
        if (d < best) { best = d; passer = s; }
    }
    if (passer < 0) return 0.0;
    int team_size = n_tm + 1;
    double team_scale = team_size >= 3 ? 1.08 : 1.0;
    double pbd = dlen(dsub(me.pos, bp));
    if (pbd + 250.0 < best) return 0.0;
    double sign = sl_sign(orange);
    D3 eg = sl_opp_goal(orange), og = sl_own_goal(orange);
    D3 ball_to_goal = dsub(eg, bp), ball_to_player = dsub(me.pos, bp), passer_to_ball = dsub(bp, c.cars[passer].pos);
    double side_sep = slc01(fabs(me.pos.x - bp.x) / 2300.0);
    double fwd_depth = slc01(((me.pos.y - bp.y) * sign + 900.0) / 3100.0);
    double not_too_deep = 1.0 - slc01(fabs(me.pos.y - eg.y) / 5800.0);
    double behind_pen = slc01((fabs(me.pos.y) - SL_BWY + 450.0) / 900.0);
    double lane_range = 1.0 - slc01(pbd / 3600.0);
    double incoming = sl_palign(ball_to_player, passer_to_ball) * 0.15 + sl_palign(ball_to_player, ball_to_goal) * 0.85;
    D3 proj = dadd(dadd(bp, dscale(bv, 0.75)), d3(0.0, 550.0 * sign, 180.0));
    double proj_fit = 1.0 - slc01(dlen(dsub(me.pos, proj)) / 3200.0);
    double spacing = 0.0; int samples = 0;
    for (int k = 0; k < n_tm; ++k) {
        int m = tm[k];
        if (m == passer) continue;
        double dist = dlen(dsub(me.pos, c.cars[m].pos));
        if (dist < 850.0) {
            spacing -= 1.0 - dist / 850.0;
        } else {
            double ideal = team_size >= 3 ? 2200.0 : 2600.0;
            spacing += 1.0 - slc01(fabs(dist - ideal) / ideal);
        }
        samples++;
    }
    if (samples > 0) spacing /= (double)samples;
    spacing = slc(spacing, -1.0, 1.0);
    double between = sl_palign(dsub(me.pos, og), dsub(bp, og));
    double not_last_man = sl_off_half(bp, orange) ? between : 1.0 - slc01(fabs(me.pos.x) / 2800.0);
    double face_ball = sl_palign(me.fwd, dsub(bp, me.pos));
    double face_goal = sl_palign(me.fwd, dsub(eg, me.pos));
    double height_fit = bp.z > 170.0 ? 1.0 : slc01((me.pos.z + 120.0) / 500.0);
    double boost_ready = slc01(me.boost / 65.0);
    double threat = sl_toward_enemy_goal(bp, bv, orange, 450.0) ? 1.1 : 0.85;
    double positional = side_sep * 0.34 + fwd_depth * 0.34 + not_too_deep * 0.18 + not_last_man * 0.14;
    double receive_lane = incoming * 0.45 + lane_range * 0.25 + proj_fit * 0.30;
    double facing = face_ball * 0.7 + face_goal * 0.3;
    double depth = fwd_depth * 0.65 + not_too_deep * 0.35;
    double r = positional * 0.42 + receive_lane * 0.36 + spacing * 0.26 + depth * 0.24 + facing * 0.18 + boost_ready * 0.10;
    r *= height_fit * threat * team_scale;
    r -= behind_pen * 0.35;
    if (pbd < 650.0 && best < 750.0) r -= 0.35;
    if (!isfinite(r)) return 0.0;
    return slc(r, -0.65, 1.75);
}

__device__ void sl_eval_receiver(const SlCtx& c, int passer, int ri, int team_size,
                                 D3& target, double& score, int& backboard, int& very_high) {
    int orange = (passer >= 3) ? 1 : 0;
    const SlCar& rc = c.cars[ri];
    D3 bp = c.bp;
    D3 eg = sl_opp_goal(orange);
    double forward = sl_sign(orange);
    double side_bias = rc.pos.x * 0.35;
    double lead_y = 750.0 * forward;
    double recv_h = rc.on_ground ? 180.0 : fmax(260.0, rc.pos.z + 120.0);
    target = d3(rc.pos.x + side_bias * 0.15, rc.pos.y + lead_y, recv_h);
    double r_fwd = slc01(((rc.pos.y - bp.y) * forward + 800.0) / 3300.0);
    double r_width = slc01(fabs(rc.pos.x - bp.x) / 2600.0);
    double r_facing = sl_palign(rc.fwd, dsub(bp, rc.pos)) * 0.55 + sl_palign(rc.fwd, dsub(eg, rc.pos)) * 0.45;
    double r_boost = slc01(rc.boost / 55.0);
    double r_dist = 1.0 - slc01(dlen(dsub(rc.pos, bp)) / 4700.0);
    double pressure = 0.0;
    for (int s = 0; s < MAX_CARS; ++s) {
        if (!c.cars[s].active || ((s >= 3) ? 1 : 0) == orange) continue;
        double op_ball = dlen(dsub(c.cars[s].pos, bp));
        double op_recv = dlen(dsub(c.cars[s].pos, rc.pos));
        if (op_recv < 1200.0) pressure += 0.25 * (1.0 - op_recv / 1200.0);
        if (op_ball < 1000.0) pressure += 0.15 * (1.0 - op_ball / 1000.0);
    }
    double third = team_size >= 3 ? 0.08 * r_fwd : 0.0;
    score = r_fwd * 0.31 + r_width * 0.18 + r_facing * 0.18 + r_boost * 0.12 + r_dist * 0.13 + third
          - slc(pressure, 0.0, 0.35);
    double wall = orange ? -SL_BWY : SL_BWY;
    double y_to_bb = fabs(wall - bp.y);
    backboard = (sl_off_half(bp, orange) && y_to_bb < 4200.0 && fabs(rc.pos.x) < 2600.0) ? 1 : 0;
    very_high = (rc.pos.z > 420.0 || rc.boost > 65.0) ? 1 : 0;
    if (backboard) {
        double ty = orange ? (-SL_BWY + 240.0) : (SL_BWY - 240.0);
        target = d3(rc.pos.x * 0.65, ty, 950.0 + 250.0 * slc01(rc.boost / 100.0));
        score += 0.18;
    } else if (very_high) {
        target.z = 1050.0;
        score += 0.10;
    } else if (rc.pos.z > 220.0) {
        target.z = 620.0;
    } else {
        target.z = 180.0;
    }
}

__device__ double sl_passing(const SlCtx& c, double* st, int p, double* cnt, double& dense) {
    dense = 0.0;
    const SlCar& me = c.cars[p];
    if (me.demoed) return 0.0;
    int orange = (p >= 3) ? 1 : 0;
    int n_recv = 0;
    for (int s = 0; s < MAX_CARS; ++s) {
        if (c.cars[s].active && ((s >= 3) ? 1 : 0) == orange && s != p && !c.cars[s].demoed) n_recv++;
    }
    if (n_recv == 0) return 0.0;
    int team_size = n_recv + 1;
    int have = 0, b_recv = -1, b_bb = 0, b_vh = 0;
    D3 b_target = d3(0.0, 0.0, 0.0);
    double b_score = 0.0;
    for (int s = 0; s < MAX_CARS; ++s) {
        if (!(c.cars[s].active && ((s >= 3) ? 1 : 0) == orange && s != p && !c.cars[s].demoed)) continue;
        D3 t; double sc; int bb, vh;
        sl_eval_receiver(c, p, s, team_size, t, sc, bb, vh);
        if (!have || sc > b_score) { have = 1; b_recv = s; b_target = t; b_score = sc; b_bb = bb; b_vh = vh; }
    }
    D3 bp = c.bp, bv = c.bv;
    D3 target_dir = dsub(b_target, bp);
    double aim = sl_palign(me.fwd, dsub(b_target, me.pos));
    double bta = sl_palign(bv, target_dir);
    double speed = dlen(bv);
    double power = slc01((speed - 700.0) / 2100.0);
    double ball_h = bp.z;
    double touch_r = 0.0;
    if (me.touched) {
        double iw = b_bb ? 1.72 : ((b_vh || ball_h > 850.0) ? 1.42 : (ball_h > 360.0 ? 1.15 : 0.85));
        double pq = bta * 0.42 + power * 0.65 + slc01(b_score) * 0.55 + aim * 0.18;
        double toward_recv = sl_palign(bv, dsub(c.cars[b_recv].pos, bp));
        pq = pq * 0.76 + toward_recv * 0.24;
        if (pq > 0.72 && speed > 900.0) {
            double* bk = sl_car(st, b_recv);
            bk[0] = 1.0; bk[1] = (double)p; bk[2] = (double)orange; bk[3] = (double)c.tick;
            bk[4] = b_target.x; bk[5] = b_target.y; bk[6] = b_target.z; bk[7] = slc(pq, 0.0, 2.0);
            cnt[0] += 1.0;
        }
        double hb = b_bb ? 0.42 : (b_vh ? 0.31 : (ball_h > 360.0 ? 0.18 : 0.08));
        touch_r = pq * iw + hb;
    }
    double pre = 0.0;
    double pbd = dlen(dsub(me.pos, bp));
    if (pbd < 1400.0 && !me.touched) {
        double cw = 1.0 - slc01(pbd / 1400.0);
        pre = cw * (aim * 0.18 + slc01(b_score) * 0.16 + sl_palign(me.vel, dsub(bp, me.pos)) * 0.11);
    }
    double r = touch_r + pre;
    if (me.touched && speed < 700.0) r -= 0.18;
    if (me.touched && sl_align(bv, dsub(sl_own_goal(orange), bp)) > 0.45) r -= 0.45;
    dense = pre;
    return r;
}

__device__ double sl_initiate(const SlCtx& c, double* st, int p, double* cnt, double& dense) {
    dense = 0.0;
    const SlCar& me = c.cars[p];
    if (me.demoed) return 0.0;
    int orange = (p >= 3) ? 1 : 0;
    double* cs = sl_car(st, p);
    double* rv = cs + SL_RECV;
    if (cs[0] > 0.5 && (int)cs[2] == orange && (int)cs[1] != p) {
        rv[0] = 1.0;
        sl_copy8(rv + 2, cs);
        if ((int)rv[1] == 0) rv[1] = (double)c.tick;
    }
    if (rv[0] < 0.5) return 0.0;
    if (c.tick - (int)rv[2 + 3] > 260) { sl_zero(rv, 10); return 0.0; }
    D3 bp = c.bp, bv = c.bv;
    D3 eg = sl_opp_goal(orange), og = sl_own_goal(orange);
    double quality = rv[2 + 7];
    D3 erp = d3(rv[2 + 4], rv[2 + 5], rv[2 + 6]);
    double ball_coming = sl_palign(bv, dsub(me.pos, bp)) * slc01((dlen(bv) - 450.0) / 1900.0);
    double approach = sl_palign(me.vel, dsub(bp, me.pos));
    double recv_dist = 1.0 - slc01(dlen(dsub(me.pos, bp)) / 2800.0);
    double meet = 1.0 - slc01(dlen(dsub(me.pos, erp)) / 3000.0);
    double face = sl_palign(me.fwd, dsub(bp, me.pos));
    double d = (ball_coming * 0.34 + approach * 0.28 + recv_dist * 0.18 + meet * 0.12 + face * 0.08) * 0.34 * quality;
    double r = d;
    if (me.touched) {
        double ball_speed = dlen(bv);
        double acc = sl_gma(bp, bv, orange);
        double pw = slc01((ball_speed - 1200.0) / 2200.0);
        double hard = acc * pw;
        double redirect = slc01((1.0 - sl_palign(c.pbv, bv)) * 1.35) * slc01(ball_speed / SL_BALL_MAX)
                        * sl_palign(bv, dsub(eg, bp));
        double bb_play = (sl_off_half(bp, orange) && sl_backboard(bp, orange, 1100.0, 420.0))
                       ? slc01(ball_speed / 2300.0) : 0.0;
        double awkward = 0.0;
        for (int s = 0; s < MAX_CARS; ++s) {
            if (!c.cars[s].active || ((s >= 3) ? 1 : 0) == orange) continue;
            double op_dist = dlen(dsub(c.cars[s].pos, bp));
            double behind = sl_palign(bv, dsub(eg, c.cars[s].pos));
            double wrong = 1.0 - sl_palign(c.cars[s].fwd, dsub(bp, c.cars[s].pos));
            if (op_dist < 1900.0) awkward = fmax(awkward, (1.0 - op_dist / 1900.0) * behind * (0.45 + wrong * 0.55));
        }
        double safety = 1.0 - slc01(sl_align(bv, dsub(og, bp)));
        double tv = 1.05 * quality + hard * 1.35 + redirect * 1.15 + awkward * 0.75 + bb_play * 1.25;
        r += tv * safety;
        sl_zero(rv, 10);
        sl_zero(cs, 8);
        cnt[1] += 1.0;
    }
    dense = d;
    return r;
}

__device__ double sl_double_tap(const SlCtx& c, double* st, int p, double* cnt, double& dense) {
    dense = 0.0;
    const SlCar& me = c.cars[p];
    if (me.demoed) return 0.0;
    int orange = (p >= 3) ? 1 : 0;
    double* cs = sl_car(st, p);
    double* at = cs + SL_DT;
    if ((int)at[0] == SL_PH_WAIT && cs[0] > 0.5 && (int)cs[2] == orange && (int)cs[1] != p) {
        at[0] = (double)SL_PH_RECV; at[1] = (double)c.tick; at[2] = (double)c.tick;
        sl_copy8(at + 3, cs);
        cnt[2] += 1.0;
    }
    if ((int)at[0] == SL_PH_WAIT) return 0.0;
    if (c.tick - (int)at[1] > 430) { sl_zero(at, 15); return 0.0; }
    D3 bp = c.bp, bv = c.bv;
    double sign = sl_sign(orange);
    double quality = at[3 + 7];
    double d = 0.0, e = 0.0;
    int phase = (int)at[0];
    if (phase == SL_PH_RECV) {
        double pa = sl_palign(me.vel, dsub(bp, me.pos));
        double pc = sl_palign(bv, dsub(me.pos, bp));
        double hf = slc01((bp.z - 240.0) / 1150.0);
        double df = 1.0 - slc01(dlen(dsub(me.pos, bp)) / 2600.0);
        d += (pa * 0.38 + pc * 0.24 + hf * 0.18 + df * 0.20) * 0.85 * quality;
        if (me.touched) {
            int toward_bb = sl_backboard(bp, orange, 1600.0, 520.0) || (bv.y * sign > 900.0 && bp.z > 520.0);
            double wall = orange ? -SL_BWY : SL_BWY;
            double bba = sl_palign(bv, dsub(d3(0.0, wall, 950.0), bp));
            double sp = slc01((dlen(bv) - 1050.0) / 1900.0);
            double sh = slc01((bp.z - 420.0) / 1050.0);
            at[14] = bba * 0.42 + sp * 0.32 + sh * 0.18 + quality * 0.08;
            if (toward_bb && at[14] > 0.45) {
                e += 1.55 * at[14];
                at[0] = (double)SL_PH_SENT; at[2] = (double)c.tick;
                at[11] = bp.x; at[12] = bp.y; at[13] = bp.z;
                cnt[3] += 1.0;
            }
        }
    } else if (phase == SL_PH_SENT) {
        int hit = (fabs(bp.y) > SL_BWY - 260.0 && bp.z > 520.0 && ((signbit(c.pbv.y) != 0) != (signbit(bv.y) != 0))) ? 1 : 0;
        double read = sl_palign(me.vel, dsub(bp, me.pos)) * (1.0 - slc01(dlen(dsub(me.pos, bp)) / 3100.0));
        d += read * 0.42 * (0.65 + at[14]);
        if (hit) { at[0] = (double)SL_PH_REBOUND; at[2] = (double)c.tick; cnt[4] += 1.0; }
    } else if (phase == SL_PH_REBOUND) {
        double close = 1.0 - slc01(dlen(dsub(me.pos, bp)) / 2400.0);
        double face = sl_palign(me.fwd, dsub(bp, me.pos));
        double aread = !me.on_ground ? slc01(dlen(me.vel) / SL_CAR_MAX) : 0.0;
        d += (close * 0.4 + face * 0.28 + aread * 0.32) * 0.42 * (1.0 + at[14]);
        if (me.touched) {
            double ga = sl_gma(bp, bv, orange);
            double spd = slc01((dlen(bv) - 1100.0) / 2300.0);
            double th = slc01((bp.z - 260.0) / 1100.0);
            double q2 = ga * 0.52 + spd * 0.28 + th * 0.2;
            e += 2.25 * q2 * (0.75 + at[14]);
            at[0] = (double)SL_PH_SECOND; at[2] = (double)c.tick;
            cnt[5] += 1.0;
        }
    } else if (phase == SL_PH_SECOND) {
        double cont = sl_gma(bp, bv, orange) * slc01(dlen(bv) / SL_BALL_MAX);
        d += cont * 0.22;
    }
    if (c.last_touch != -1 && c.last_touch != p && c.last_touch != (int)at[3 + 1] && (int)at[0] != SL_PH_WAIT) {
        sl_zero(at, 15);
    }
    dense = d;
    return d + e;
}

__device__ double sl_aerial(const SlCtx& c, double* st, int p, double* cnt, double& dense) {
    dense = 0.0;
    const SlCar& me = c.cars[p];
    if (me.demoed) return 0.0;
    int orange = (p >= 3) ? 1 : 0;
    double* ae = sl_car(st, p) + SL_AE;
    D3 bp = c.bp, bv = c.bv;
    int high = bp.z > 1050.0;
    int ceiling = (bp.z > 1850.0 || bp.z > SL_CEIL * 0.72) ? 1 : 0;
    int threatening = sl_toward_enemy_goal(bp, bv, orange, 500.0) || sl_off_half(bp, orange);
    if (ae[0] < 0.5 && high && threatening) {
        D3 tb = dsub(bp, me.pos);
        double dist = dlen(tb);
        double facing = sl_palign(me.fwd, tb);
        double spd_to = sl_palign(me.vel, tb);
        if (dist < 5200.0 && facing > 0.42 && spd_to > 0.32) {
            ae[0] = 1.0; ae[1] = (double)c.tick; ae[2] = 0.0; ae[3] = me.pos.z;
            cnt[7] += 1.0;
        }
    }
    if (ae[0] < 0.5) return 0.0;
    if (c.tick - (int)ae[1] > 210 || !high) { sl_zero(ae, 4); return 0.0; }
    D3 tb = dsub(bp, me.pos);
    double dist_fit = 1.0 - slc01(dlen(tb) / 5200.0);
    double vel_to = sl_palign(me.vel, tb);
    double raw_spd = slc01((dlen(me.vel) - 900.0) / 1400.0);
    double vert = slc01((me.vel.z - 250.0) / 1250.0);
    double face = sl_palign(me.fwd, tb);
    double boost_use = me.boost > 0.0 ? slc01(me.boost / 45.0) : 0.0;
    ae[2] = fmax(ae[2], vel_to * raw_spd);
    ae[3] = fmax(ae[3], me.pos.z);
    double d = 0.0;
    if (!me.on_ground) {
        d += 0.28 * dist_fit;
        d += 0.36 * vert * (ceiling ? 1.25 : 1.0);
        d += 0.46 * raw_spd * vel_to;
        d += 0.38 * face * dist_fit;
        d += 0.08 * boost_use;
    } else if (bp.z > 1400.0) {
        d -= 0.05;
    }
    double e = 0.0;
    if (me.touched && !me.on_ground) {
        double bs = dlen(bv);
        double bss = slc01((bs - 1500.0) / (SL_BALL_MAX - 1500.0));
        double acc = sl_gma(bp, bv, orange);
        double ha = slc01(fabs(bp.x) / 2900.0) * slc01(fabs(bp.y) / SL_BWY);
        double th = slc01((bp.z - 700.0) / (SL_CEIL - 700.0));
        double tq = bss * 0.36 + acc * 0.34 + th * 0.16 + ha * 0.08 + ae[2] * 0.06;
        e += 2.1 * tq;
        cnt[8] += 1.0;
        if (acc > 0.64 && bs > 1750.0) {
            e += 3.8 * acc * bss * (ceiling ? 1.22 : 1.0);
            cnt[9] += 1.0;
        }
        sl_zero(ae, 4);
    }
    dense = d;
    return d + e;
}

// dense = clamp(dense_only); event = clamp(total) - dense (non-finite -> 0, as GigaLearn).
__device__ __forceinline__ void sl_emit(float* o, float* cn, double* cnt, int learner, int p, int cls,
                                        double d, double t, double lo, double hi) {
    double dc = isfinite(d) ? slc(d, lo, hi) : 0.0;
    double tc = isfinite(t) ? slc(t, lo, hi) : 0.0;
    double ev = tc - dc;
    o[p * SL_OUT + cls * 2 + 0] = (float)dc;
    o[p * SL_OUT + cls * 2 + 1] = (float)ev;
    if (learner) {
        cn[10 + cls] += (float)(dc + ev);
        for (int k = 0; k < 10; ++k) cn[k] += (float)cnt[k];
    }
    for (int k = 0; k < 10; ++k) cnt[k] = 0.0;
}

extern "C" __global__ void ro_slater_step(
    int n_arenas,
    int tick_skip,
    const unsigned int* __restrict__ prev_kick,
    const unsigned int* __restrict__ kickoff_idx,
    const unsigned int* __restrict__ match_done,
    const int* __restrict__ step_goal_event,
    const int* __restrict__ prev_touch_car,
    const int* __restrict__ ball_last_touch_car,
    const float* __restrict__ prev_ball_pv,
    const float* __restrict__ ball_pos,
    const float* __restrict__ ball_vel,
    const float* __restrict__ car_pos,
    const float* __restrict__ car_vel,
    const float* __restrict__ car_rot,
    const float* __restrict__ car_scalars,
    const unsigned int* __restrict__ car_flags,
    const float* __restrict__ car_events,
    const unsigned int* __restrict__ learner_mask, // [n_arenas * 6]
    double* __restrict__ state,                    // [n_arenas * SL_ARENA_STRIDE]
    float* __restrict__ out,                       // [n_arenas * 6 * SL_OUT]
    float* __restrict__ counters                   // [n_arenas * SL_NCNT] (accumulated)
) {
    int a = blockIdx.x * blockDim.x + threadIdx.x;
    if (a >= n_arenas) return;
    double* st = state + (size_t)a * SL_ARENA_STRIDE;
    float* o = out + (size_t)a * MAX_CARS * SL_OUT;
    float* cn = counters + (size_t)a * SL_NCNT;
    for (int k = 0; k < MAX_CARS * SL_OUT; ++k) o[k] = 0.0f;

    SlCtx c;
    c.n_active = 0;
    int learner[MAX_CARS];
    for (int s = 0; s < MAX_CARS; ++s) {
        int cidx = a * MAX_CARS + s;
        unsigned int fl = car_flags[cidx];
        SlCar& k = c.cars[s];
        k.active = (fl & CF_ACTIVE) != 0u;
        k.demoed = (fl & CF_IS_DEMOLISHED) != 0u;
        k.on_ground = (fl & CF_ON_GROUND) != 0u;
        k.touched = car_events[cidx * CE_STRIDE + CE_TOUCH_CNT] > 0.5f;
        k.pos = d3(car_pos[cidx*3+0], car_pos[cidx*3+1], car_pos[cidx*3+2]);
        k.vel = d3(car_vel[cidx*3+0], car_vel[cidx*3+1], car_vel[cidx*3+2]);
        k.fwd = d3(car_rot[cidx*9+0], car_rot[cidx*9+1], car_rot[cidx*9+2]);
        k.boost = (double)car_scalars[cidx * CS_STRIDE + CS_BOOST];
        if (k.active) c.n_active++;
        learner[s] = learner_mask[cidx] != 0u;
    }
    c.bp = d3(ball_pos[a*3+0], ball_pos[a*3+1], ball_pos[a*3+2]);
    c.bv = d3(ball_vel[a*3+0], ball_vel[a*3+1], ball_vel[a*3+2]);
    c.pbv = d3(prev_ball_pv[a*6+3], prev_ball_pv[a*6+4], prev_ball_pv[a*6+5]);
    c.last_touch = ball_last_touch_car[a];
    int goal_ev = step_goal_event[a];
    int reset = (kickoff_idx[a] != prev_kick[a] || goal_ev != 0 || match_done[a] != 0u) ? 1 : 0;
    c.tick = (int)st[0] + tick_skip;
    st[0] = (double)c.tick;

    if (reset) {
        if (goal_ev != 0) {
            // Last toucher at the goal (the simulator already teleported to the next kickoff).
            int lt = c.last_touch;
            if (lt < 0) {
                int scorer_orange = goal_ev < 0 ? 1 : 0;
                int n = 0, first = -1, first_sc = -1;
                for (int s = 0; s < MAX_CARS; ++s) {
                    if (c.cars[s].active && c.cars[s].touched) {
                        n++;
                        if (first < 0) first = s;
                        if (first_sc < 0 && ((s >= 3) ? 1 : 0) == scorer_orange) first_sc = s;
                    }
                }
                lt = (n == 1) ? first : ((n > 1) ? (first_sc >= 0 ? first_sc : first) : prev_touch_car[a]);
            }
            for (int p = 0; p < MAX_CARS; ++p) {
                if (!c.cars[p].active || c.cars[p].demoed) continue;
                double* at = sl_car(st, p) + SL_DT;
                if ((int)at[0] == SL_PH_WAIT || c.tick - (int)at[1] > 430) continue;
                int correct = ((goal_ev > 0) ? 1 : 0) != ((p >= 3) ? 1 : 0);
                if ((int)at[0] == SL_PH_SECOND && correct && lt == p) {
                    double r = slc(4.0 * (1.0 + at[14]), -0.2, 8.0);
                    o[p * SL_OUT + 3 * 2 + 1] = (float)r;
                    if (learner[p]) { cn[6] += 1.0f; cn[10 + 3] += (float)r; }
                }
            }
        }
        sl_zero(st, SL_ARENA_STRIDE);
        return;
    }

    double cnt[10];
    for (int k = 0; k < 10; ++k) cnt[k] = 0.0;
    for (int p = 0; p < MAX_CARS; ++p) {
        if (!c.cars[p].active) continue;
        double r = sl_pass_incentive(c, p);
        sl_emit(o, cn, cnt, learner[p], p, 0, r, r, -0.65, 1.75);
    }
    for (int s = 0; s < MAX_CARS; ++s) {
        double* bk = sl_car(st, s);
        if (bk[0] > 0.5 && c.tick - (int)bk[3] > 220) sl_zero(bk, 8);
    }
    for (int p = 0; p < MAX_CARS; ++p) {
        if (!c.cars[p].active) continue;
        double d; double t = sl_passing(c, st, p, cnt, d);
        sl_emit(o, cn, cnt, learner[p], p, 1, d, t, -0.75, 4.25);
    }
    for (int p = 0; p < MAX_CARS; ++p) {
        if (!c.cars[p].active) continue;
        double d; double t = sl_initiate(c, st, p, cnt, d);
        sl_emit(o, cn, cnt, learner[p], p, 2, d, t, -0.25, 5.0);
    }
    for (int p = 0; p < MAX_CARS; ++p) {
        if (!c.cars[p].active) continue;
        double d; double t = sl_double_tap(c, st, p, cnt, d);
        sl_emit(o, cn, cnt, learner[p], p, 3, d, t, -0.2, 8.0);
    }
    for (int p = 0; p < MAX_CARS; ++p) {
        if (!c.cars[p].active) continue;
        double d; double t = sl_aerial(c, st, p, cnt, d);
        sl_emit(o, cn, cnt, learner[p], p, 4, d, t, -0.15, 7.5);
    }
}

// Add the weighted exact-Slater terms to the per-agent rewards (after ro_compute_step_rewards_wm).
// Stage fade (Axiom A5): S2/S3 (stage 4) dense+event x1.0; S4 (stage 5) event-only x0.25;
// every other stage and every T4 trap audit: 0.
extern "C" __global__ void ro_apply_slater_rewards(
    int n_agents,
    const int* __restrict__ agent_car_indices,
    int stage_id,
    int trap_mode,
    float w_pi, float w_sp, float w_mi, float w_dt, float w_ae,
    const float* __restrict__ slater_out,
    float* __restrict__ out_rew_h,
    float* __restrict__ out_rew_g
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_agents || trap_mode != 0) return;
    float ds, es;
    if (stage_id == 4) { ds = 1.0f; es = 1.0f; }
    else if (stage_id == 5) { ds = 0.0f; es = 0.25f; }
    else return;
    const float* so = slater_out + (size_t)agent_car_indices[i] * SL_OUT;
    float r = w_pi * (ds * so[0] + es * so[1])
            + w_sp * (ds * so[2] + es * so[3])
            + w_mi * (ds * so[4] + es * so[5])
            + w_dt * (ds * so[6] + es * so[7])
            + w_ae * (ds * so[8] + es * so[9]);
    if (!isfinite(r)) return;
    out_rew_h[i] += r;
    out_rew_g[i] += r;
}

#define CAM_STATE_STRIDE 16
#define SEEN_BALL_STRIDE 14
#define SEEN_CAR_STRIDE  26
#define SEEN_PAD_STRIDE  5

// Bounded active-camera info-gain bonus (strictly stage_id <= 4 && trap_mode == 0; ZERO in S4/S5 & T4!).
// Invoked right after ro_compute_step_rewards_wm (keeping its 40-arg signature unchanged for S0 callers).
// Reads pre-toggle cam_state (cs[7]=swivel_yaw_rad, cs[8]=ball_cam, cs[9]=prev_look_back,
// cs[10]=last_toggle_time, cs[11]=prev_toggle_input) and ObjectPermanenceCache obs ages
// (seen_ball[12]=ball_age, seen_cars[s*26+23]=car_age, seen_pads[p*5+2]=in_fov, [p*5+3]=pad_age).
// Strictly X-mirror invariant (KS-5).
extern "C" __global__ void ro_apply_cam_info_bonus(
    int n_agents,
    const int* __restrict__ agent_car_indices,
    int stage_id,
    int trap_mode,
    const float* __restrict__ arena_time,
    const float* __restrict__ ball_pos,
    const float* __restrict__ ball_vel,
    const float* __restrict__ car_pos,
    const float* __restrict__ car_vel,
    const float* __restrict__ car_scalars,
    const unsigned int* __restrict__ prev_car_flags,
    const unsigned int* __restrict__ car_flags,
    const float* __restrict__ step_done,
    const float* __restrict__ cont_u01,
    const float* __restrict__ bin_taken,
    const float* __restrict__ cam_state,
    const float* __restrict__ seen_ball,
    const float* __restrict__ seen_cars,
    const float* __restrict__ seen_pads,
    float* __restrict__ out_rew_h,
    float* __restrict__ out_rew_g
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_agents || stage_id > 4 || trap_mode != 0) return;
    if (step_done[i] > 0.5f) return;

    int cidx = agent_car_indices[i];
    unsigned int cfl = car_flags[cidx];
    unsigned int pcfl = prev_car_flags[cidx];
    if (((cfl | pcfl) & CF_IS_DEMOLISHED) != 0u) return;

    int a = cidx / MAX_CARS;
    int slot = cidx % MAX_CARS;
    int prev_on_gnd = ((pcfl & CF_ON_GROUND) != 0u) ? 1 : 0;

    float now = arena_time[a];
    float bx = ball_pos[a*3 + 0], by = ball_pos[a*3 + 1], bz = ball_pos[a*3 + 2];
    float bvx = ball_vel[a*3 + 0], bvy = ball_vel[a*3 + 1], bvz = ball_vel[a*3 + 2];
    float cx = car_pos[cidx*3 + 0], cy = car_pos[cidx*3 + 1], cz = car_pos[cidx*3 + 2];
    float cvx = car_vel[cidx*3 + 0], cvy = car_vel[cidx*3 + 1];
    float cspd_xy = sqrtf(cvx*cvx + cvy*cvy);
    float cboost = car_scalars[cidx * CS_STRIDE + CS_BOOST];
    float dx = bx - cx, dy = by - cy, dz = bz - cz;
    float ball_dist = sqrtf(dx*dx + dy*dy + dz*dz);
    float ball_age = seen_ball[(size_t)cidx * SEEN_BALL_STRIDE + 12];

    const float* cs = cam_state + (size_t)cidx * CAM_STATE_STRIDE;
    float cur_swiv_yaw = cs[7];
    int ball_cam_on = (cs[8] > 0.5f) ? 1 : 0;
    int prev_lb = (cs[9] > 0.5f) ? 1 : 0;
    float last_tog_t = cs[10];
    int prev_tog = (cs[11] > 0.5f) ? 1 : 0;

    float bonus = 0.0f;

    // 1. Contextual ball_cam_toggle (close dribble OR off-ball unseen big-orb FOV check + anti-strobe return)
    if (bin_taken[i * ACTOR_BIN + 3] > 0.5f && !prev_tog
        && (last_tog_t < 0.0f || (now - last_tog_t) >= 0.180f - 1e-5f)) {
        const int big_idx[6] = { 3, 4, 15, 18, 29, 30 };
        const float big_x[6] = { -3072.0f, 3072.0f, -3584.0f, 3584.0f, -3072.0f, 3072.0f };
        const float big_y[6] = { -4096.0f, -4096.0f, 0.0f, 0.0f, 4096.0f, 4096.0f };
        const float* sp_base = seen_pads + (size_t)cidx * 34 * SEEN_PAD_STRIDE;
        int any_stale_orb_ahead = 0;
        int any_fresh_orb_ahead = 0;
        if (cspd_xy > 600.0f) {
            for (int k = 0; k < 6; ++k) {
                float pdx = big_x[k] - cx, pdy = big_y[k] - cy;
                float pd = sqrtf(pdx*pdx + pdy*pdy);
                if (pd > 260.0f && pd < 3200.0f) {
                    float align = (pdx * cvx + pdy * cvy) / (pd * cspd_xy);
                    if (align > 0.62f) {
                        const float* sd = sp_base + big_idx[k] * SEEN_PAD_STRIDE;
                        if (sd[2] < 0.5f && sd[3] > 0.45f) any_stale_orb_ahead = 1;
                        if (sd[2] > 0.5f && sd[3] < 0.10f) any_fresh_orb_ahead = 1;
                    }
                }
            }
        }
        float dt_tog = (last_tog_t < 0.0f) ? 99.0f : (now - last_tog_t);
        if (ball_cam_on) {
            int enter_dribble = (prev_on_gnd && ball_dist < 320.0f && bz < 220.0f && cz < 80.0f) ? 1 : 0;
            int enter_orb_check = (prev_on_gnd && cboost < 52.0f && ball_dist > 1450.0f
                                   && ball_age < 0.25f && dt_tog >= 0.80f - 1e-5f
                                   && any_stale_orb_ahead) ? 1 : 0;
            if (enter_dribble) {
                bonus += 0.013f;
            } else if (enter_orb_check) {
                bonus += 0.010f;
            }
        } else {
            int ret_dribble = ((ball_dist > 600.0f && ball_dist < 1450.0f && dt_tog >= 0.25f - 1e-5f)
                               || (!prev_on_gnd && ball_dist > 340.0f)) ? 1 : 0;
            int ret_orb_check = (ball_dist >= 1450.0f && dt_tog >= 0.35f - 1e-5f
                                 && (cboost >= 65.0f || ball_age > 0.55f || any_fresh_orb_ahead)) ? 1 : 0;
            if (ret_dribble || ret_orb_check) {
                bonus += 0.011f;
            }
        }
    }

    // 2. Bounded look_back / swivel info-gathering glance away from kickoff (+0.008 once)
    float bspd2 = bvx*bvx + bvy*bvy + bvz*bvz;
    int at_kickoff = (fabsf(bx) < 50.0f && fabsf(by) < 50.0f && bspd2 < 2500.0f) ? 1 : 0;
    if (!at_kickoff) {
        float swiv_cmd = clampf(2.24f * cont_u01[i * ACTOR_CONT + 5] - 1.12f, -1.0f, 1.0f);
        int fresh_lb = (bin_taken[i * ACTOR_BIN + 4] > 0.5f && !prev_lb) ? 1 : 0;
        int fresh_swiv = (fabsf(swiv_cmd) > 0.35f && fabsf(cur_swiv_yaw) < 0.25f) ? 1 : 0;
        if (fresh_lb || fresh_swiv) {
            int stale = (ball_age > 0.40f) ? 1 : 0;
            if (!stale) {
                const float* sc_base = seen_cars + (size_t)cidx * MAX_CARS * SEEN_CAR_STRIDE;
                for (int s = 0; s < MAX_CARS; ++s) {
                    if (s == slot) continue;
                    int oc = a * MAX_CARS + s;
                    if ((car_flags[oc] & CF_ACTIVE) == 0u) continue;
                    if ((car_flags[oc] & CF_IS_DEMOLISHED) != 0u) continue;
                    if (sc_base[s * SEEN_CAR_STRIDE + 23] > 1.20f) {
                        stale = 1;
                        break;
                    }
                }
            }
            if (stale) {
                bonus += 0.008f;
            }
        }
    }

    if (bonus > 0.0f && isfinite(bonus)) {
        out_rew_h[i] += bonus;
        out_rew_g[i] += bonus;
    }
}
