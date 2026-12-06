
__device__ __forceinline__ unsigned short f32_to_bf16_rn(float f) {
    unsigned short res;
    asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(res) : "f"(f));
    return res;
}

__device__ __forceinline__ double sigmoid_f64(double x) {
    if (x >= 0.0) {
        return 1.0 / (1.0 + exp(-x));
    } else {
        double ex = exp(x);
        return ex / (1.0 + ex);
    }
}

__device__ __forceinline__ double softplus_f64(double x) {
    return log1p(exp(-fabs(x))) + (x > 0.0 ? x : 0.0);
}

// Header-free high-precision lgamma, digamma (psi), and trigamma (psi_1) for x >= 1.0
__device__ __forceinline__ double lgamma_pos_f64(double x) {
    double acc = 0.0;
    while (x < 8.0) {
        acc -= log(x);
        x += 1.0;
    }
    double r = 1.0 / x;
    double r2 = r * r;
    const double HALF_LN_2PI = 0.91893853320467274178032973640562;
    double series = r * (
        (1.0 / 12.0) - r2 * (
            (1.0 / 360.0) - r2 * (
                (1.0 / 1260.0) - r2 * (1.0 / 1680.0)
            )
        )
    );
    return acc + (x - 0.5) * log(x) - x + HALF_LN_2PI + series;
}

__device__ __forceinline__ double digamma_pos_f64(double x) {
    double acc = 0.0;
    while (x < 8.0) {
        acc -= 1.0 / x;
        x += 1.0;
    }
    double r = 1.0 / x;
    double r2 = r * r;
    double series = -0.5 * r - r2 * (
        (1.0 / 12.0) - r2 * (
            (1.0 / 120.0) - r2 * (
                (1.0 / 252.0) - r2 * (
                    (1.0 / 240.0) - r2 * (1.0 / 132.0)
                )
            )
        )
    );
    return acc + log(x) + series;
}

__device__ __forceinline__ double trigamma_pos_f64(double x) {
    double acc = 0.0;
    while (x < 8.0) {
        acc += 1.0 / (x * x);
        x += 1.0;
    }
    double r = 1.0 / x;
    double r2 = r * r;
    double series = r + 0.5 * r2 + r * r2 * (
        (1.0 / 6.0) - r2 * (
            (1.0 / 30.0) - r2 * (
                (1.0 / 42.0) - r2 * (
                    (1.0 / 30.0) - r2 * (5.0 / 66.0)
                )
            )
        )
    );
    return acc + series;
}

// =========================================================================
// 1. Continuous-Time Exponential GAE over Irregular dt_k Episodes
//    gamma_k = exp(-rho * dt_k)
//    dones[e, k] encoding (backward-compatible with {0, 1}):
//      0.0 -> continue:           delta = r + gamma_k * V_{k+1} - V_k, gae_cont = 1
//      1.0 -> true terminal:      delta = r - V_k,                     gae_cont = 0
//      2.0 (>1.5) -> timeout truncation (in-place auto-reset to kickoff):
//                                 delta = r + gamma_k * V_k - V_k,     gae_cont = 0
//    A_k     = delta_k + gae_cont * gae_lambda * gamma_k * A_{k+1}
//    R_k     = A_k + V_k
//    Layout: [E, T], bootstrap_values [E]
// =========================================================================
extern "C" __global__ void ct_gae_variable_dt(
    const float* __restrict__ rewards,
    const float* __restrict__ values,
    const float* __restrict__ bootstrap_values,
    const float* __restrict__ dones,
    const float* __restrict__ dts,
    float* __restrict__ advantages,
    float* __restrict__ returns_out,
    int E,
    int T,
    float rho,
    float gae_lambda
) {
    int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= E) return;

    size_t base = (size_t)e * T;
    float gae = 0.0f;
    float next_val = bootstrap_values[e];

    for (int t = T - 1; t >= 0; --t) {
        size_t idx = base + t;
        float r = rewards[idx];
        float v = values[idx];
        float d = dones[idx];
        float gamma_k = expf(-rho * dts[idx]);
        float delta;
        float gae_cont;
        if (d > 1.5f) {
            delta = r + gamma_k * v - v;
            gae_cont = 0.0f;
        } else {
            float not_done = 1.0f - d;
            delta = r + not_done * gamma_k * next_val - v;
            gae_cont = not_done;
        }
        gae = delta + gae_cont * gae_lambda * gamma_k * gae;
        advantages[idx] = gae;
        returns_out[idx] = gae + v;
        next_val = v;
    }
}

// Analytic backward adjoint of ct_gae_variable_dt wrt rewards, values, bootstrap_values, dts
// (forward-time scan per episode, zero atomics, used for KS-4 finite-difference verification)
extern "C" __global__ void ct_gae_variable_dt_bwd(
    const float* __restrict__ d_adv,
    const float* __restrict__ d_ret,
    const float* __restrict__ values,
    const float* __restrict__ bootstrap_values,
    const float* __restrict__ dones,
    const float* __restrict__ dts,
    const float* __restrict__ advantages,
    float* __restrict__ d_rewards,
    float* __restrict__ d_values,
    float* __restrict__ d_bootstrap,
    float* __restrict__ d_dts,
    int E,
    int T,
    float rho,
    float gae_lambda
) {
    int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= E) return;

    size_t base = (size_t)e * T;
    float adj_next_gae = 0.0f;

    for (int t = 0; t < T; ++t) {
        size_t idx = base + t;
        float d = dones[idx];
        bool is_trunc = (d > 1.5f);
        float not_done = is_trunc ? 0.0f : (1.0f - d);
        float gamma_k = expf(-rho * dts[idx]);

        // Total upstream adjoint into A_t
        float g_a = d_adv[idx] + d_ret[idx] + adj_next_gae;
        d_rewards[idx] = g_a;

        // Contribution of V_t to A_t (via -V_t, plus +gamma_k*V_t on timeout truncation) and R_t (via +V_t)
        float dv = d_ret[idx] - g_a;
        if (is_trunc) {
            dv += g_a * gamma_k;
        }
        if (t > 0) {
            // Also V_t appeared as next_val at step t - 1 (unless step t - 1 was truncated)
            size_t prev = base + (t - 1);
            float d_prev = dones[prev];
            float nd_prev = (d_prev > 1.5f) ? 0.0f : (1.0f - d_prev);
            float gam_prev = expf(-rho * dts[prev]);
            float g_a_prev = d_rewards[prev];
            dv += g_a_prev * nd_prev * gam_prev;
        }
        d_values[idx] = dv;

        float d_gamma;
        if (is_trunc) {
            d_gamma = g_a * values[idx];
        } else {
            float next_val = (t + 1 < T) ? values[idx + 1] : bootstrap_values[e];
            float next_gae = (t + 1 < T) ? advantages[idx + 1] : 0.0f;
            d_gamma = g_a * not_done * (next_val + gae_lambda * next_gae);
        }
        d_dts[idx] = d_gamma * (-rho * gamma_k);

        adj_next_gae = g_a * not_done * gae_lambda * gamma_k;

        if (t == T - 1) {
            d_bootstrap[e] = g_a * not_done * gamma_k;
        }
    }
}

// =========================================================================
// 2. Beta + Masked Bernoulli CT-PPO Clipped Surrogate + Entropy + CAPS Smoothness
//    Per sample b in [0..B-1]:
//      raw_ab[b, n_cont, 2]       -> alpha = softplus(raw_a)+1, beta = softplus(raw_b)+1
//      cont_actions[b, n_cont]    -> u in (0, 1) (mapped from [-1, 1] as 0.5*(a+1))
//      prev_cont_mu[b, n_cont]    -> previous-step Beta mean in (0, 1) for CAPS temporal
//      bin_logits[b, n_bin]       -> Bernoulli logits
//      bin_actions[b, n_bin]      -> {0.0, 1.0}
//      bin_masks[b, n_bin]        -> u32 {0 = masked/forbidden, 1 = valid}
//      old_logp[b], advantages[b], dts[b]
//    Outputs:
//      d_raw_ab[b, n_cont, 2], d_bin_logits[b, n_bin] (multiplied by grad_scale)
//      loss_out[b], logp_out[b], entropy_out[b], clip_frac_out[b]
// =========================================================================
extern "C" __global__ void beta_bernoulli_ctppo_loss(
    const float* __restrict__ raw_ab,
    const float* __restrict__ cont_actions,
    const float* __restrict__ prev_cont_mu,
    const float* __restrict__ bin_logits,
    const float* __restrict__ bin_actions,
    const unsigned int* __restrict__ bin_masks,
    const float* __restrict__ old_logp,
    const float* __restrict__ advantages,
    const float* __restrict__ dts,
    float* __restrict__ d_raw_ab,
    float* __restrict__ d_bin_logits,
    float* __restrict__ loss_out,
    float* __restrict__ logp_out,
    float* __restrict__ entropy_out,
    float* __restrict__ clip_frac_out,
    int B,
    int n_cont,
    int n_bin,
    float clip_eps,
    float ent_coef,
    float caps_t_coef,
    float grad_scale,
    const unsigned int* __restrict__ cont_masks // optional [B * n_cont] u32 mask (nullable => all active)
) {
    int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= B) return;

    double total_logp = 0.0;
    double total_ent = 0.0;
    double caps_sq = 0.0;

    // Pass 1: joint log-prob, entropy, and CAPS temporal smoothness
    for (int c = 0; c < n_cont; ++c) {
        size_t ab_idx = ((size_t)b * n_cont + c) * 2;
        size_t a_idx = (size_t)b * n_cont + c;
        if (cont_masks != nullptr && cont_masks[a_idx] == 0u) continue;
        double ra = (double)raw_ab[ab_idx];
        double rb = (double)raw_ab[ab_idx + 1];
        double alpha = softplus_f64(ra) + 1.0;
        double beta  = softplus_f64(rb) + 1.0;
        double ab = alpha + beta;

        double u = (double)cont_actions[a_idx];
        if (u < 1e-5) u = 1e-5;
        if (u > 1.0 - 1e-5) u = 1.0 - 1e-5;

        double ln_b = lgamma_pos_f64(alpha) + lgamma_pos_f64(beta) - lgamma_pos_f64(ab);
        double lp = (alpha - 1.0) * log(u) + (beta - 1.0) * log(1.0 - u) - ln_b;
        double psi_a = digamma_pos_f64(alpha);
        double psi_b = digamma_pos_f64(beta);
        double psi_ab = digamma_pos_f64(ab);
        double ent = ln_b - (alpha - 1.0) * psi_a - (beta - 1.0) * psi_b + (ab - 2.0) * psi_ab;

        total_logp += lp;
        total_ent += ent;

        double mu = alpha / ab;
        double diff = mu - (double)prev_cont_mu[a_idx];
        caps_sq += diff * diff;
    }

    for (int j = 0; j < n_bin; ++j) {
        size_t idx = (size_t)b * n_bin + j;
        if (bin_masks[idx] != 0u) {
            double z = (double)bin_logits[idx];
            double a = (double)bin_actions[idx];
            double sp = softplus_f64(z);
            double p = sigmoid_f64(z);
            double lp = a * z - sp;
            double ent = sp - p * z;
            total_logp += lp;
            total_ent += ent;
        }
    }

    // Clipped PPO surrogate
    double adv = (double)advantages[b];
    double log_ratio = total_logp - (double)old_logp[b];
    if (log_ratio > 20.0) log_ratio = 20.0;
    if (log_ratio < -20.0) log_ratio = -20.0;
    double ratio = exp(log_ratio);

    double lo = 1.0 - (double)clip_eps;
    double hi = 1.0 + (double)clip_eps;
    double r_clip = (ratio < lo) ? lo : ((ratio > hi) ? hi : ratio);

    double s1 = ratio * adv;
    double s2 = r_clip * adv;
    bool use_unclipped = (s1 <= s2);
    double ppo_loss = -(use_unclipped ? s1 : s2);

    // Exact subgradient of L_clip wrt total_logp
    double d_loss_d_logp = 0.0;
    if (use_unclipped && (log_ratio > -20.0 && log_ratio < 20.0)) {
        d_loss_d_logp = -ratio * adv;
    }

    double dt_clamped = ((double)dts[b] > 0.02) ? (double)dts[b] : 0.02;
    double caps_weight = (double)caps_t_coef / dt_clamped;
    double caps_loss = caps_weight * caps_sq;
    double total_loss = ppo_loss - (double)ent_coef * total_ent + caps_loss;

    if (loss_out != nullptr)      loss_out[b] = (float)total_loss;
    if (logp_out != nullptr)      logp_out[b] = (float)total_logp;
    if (entropy_out != nullptr)   entropy_out[b] = (float)total_ent;
    if (clip_frac_out != nullptr) clip_frac_out[b] = (ratio < lo || ratio > hi) ? 1.0f : 0.0f;

    // Pass 2: exact analytic gradients wrt raw_ab and bin_logits
    double gs = (double)grad_scale;
    for (int c = 0; c < n_cont; ++c) {
        size_t ab_idx = ((size_t)b * n_cont + c) * 2;
        size_t a_idx = (size_t)b * n_cont + c;
        if (cont_masks != nullptr && cont_masks[a_idx] == 0u) {
            d_raw_ab[ab_idx]     = 0.0f;
            d_raw_ab[ab_idx + 1] = 0.0f;
            continue;
        }
        double ra = (double)raw_ab[ab_idx];
        double rb = (double)raw_ab[ab_idx + 1];
        double alpha = softplus_f64(ra) + 1.0;
        double beta  = softplus_f64(rb) + 1.0;
        double ab = alpha + beta;

        double u = (double)cont_actions[a_idx];
        if (u < 1e-5) u = 1e-5;
        if (u > 1.0 - 1e-5) u = 1.0 - 1e-5;

        double psi_a = digamma_pos_f64(alpha);
        double psi_b = digamma_pos_f64(beta);
        double psi_ab = digamma_pos_f64(ab);
        double tri_a = trigamma_pos_f64(alpha);
        double tri_b = trigamma_pos_f64(beta);
        double tri_ab = trigamma_pos_f64(ab);

        double dlp_da = log(u) - psi_a + psi_ab;
        double dlp_db = log(1.0 - u) - psi_b + psi_ab;

        double dent_da = (ab - 2.0) * tri_ab - (alpha - 1.0) * tri_a;
        double dent_db = (ab - 2.0) * tri_ab - (beta - 1.0) * tri_b;

        double mu = alpha / ab;
        double d_caps_d_mu = 2.0 * caps_weight * (mu - (double)prev_cont_mu[a_idx]);
        double inv_ab2 = 1.0 / (ab * ab);
        double d_caps_da = d_caps_d_mu * (beta * inv_ab2);
        double d_caps_db = d_caps_d_mu * (-alpha * inv_ab2);

        double d_alpha = d_loss_d_logp * dlp_da - (double)ent_coef * dent_da + d_caps_da;
        double d_beta  = d_loss_d_logp * dlp_db - (double)ent_coef * dent_db + d_caps_db;

        d_raw_ab[ab_idx]     = (float)(d_alpha * sigmoid_f64(ra) * gs);
        d_raw_ab[ab_idx + 1] = (float)(d_beta  * sigmoid_f64(rb) * gs);
    }

    for (int j = 0; j < n_bin; ++j) {
        size_t idx = (size_t)b * n_bin + j;
        if (bin_masks[idx] != 0u) {
            double z = (double)bin_logits[idx];
            double a = (double)bin_actions[idx];
            double p = sigmoid_f64(z);
            double dlp_dz = a - p;
            double dent_dz = -z * p * (1.0 - p);
            double dz = d_loss_d_logp * dlp_dz - (double)ent_coef * dent_dz;
            d_bin_logits[idx] = (float)(dz * gs);
        } else {
            d_bin_logits[idx] = 0.0f;
        }
    }
}

// =========================================================================
// 3. Single-Pass Fused AdamW (FP32 Master + BF16 Shadow + NaN/Inf Guard)
//    Zero atomics: block-level OR in shared memory; sets nonfinite_flag[0] = 1
//    if any grad/param/state is non-finite without corrupting weights.
// =========================================================================
extern "C" __global__ void adamw_fused_bf16_shadow(
    float* __restrict__ param_f32,
    unsigned short* __restrict__ param_bf16,
    const float* __restrict__ grad,
    float* __restrict__ m,
    float* __restrict__ v,
    unsigned int* __restrict__ nonfinite_flag,
    int n,
    float lr,
    float beta1,
    float beta2,
    float eps,
    float weight_decay,
    float inv_bc1,
    float inv_bc2,
    float grad_scale
) {
    extern __shared__ unsigned int s_bad[];
    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + tid;

    unsigned int local_bad = 0u;
    if (i < n) {
        float p = param_f32[i];
        float g = grad[i] * grad_scale;
        float m_old = m[i];
        float v_old = v[i];

        if (!isfinite(p) || !isfinite(g) || !isfinite(m_old) || !isfinite(v_old)) {
            local_bad = 1u;
        } else {
            float mi = beta1 * m_old + (1.0f - beta1) * g;
            float vi = beta2 * v_old + (1.0f - beta2) * g * g;
            float m_hat = mi * inv_bc1;
            float v_hat = vi * inv_bc2;
            float p_new = p * (1.0f - lr * weight_decay) - lr * (m_hat / (sqrtf(v_hat) + eps));
            if (!isfinite(mi) || !isfinite(vi) || !isfinite(p_new)) {
                local_bad = 1u;
            } else {
                m[i] = mi;
                v[i] = vi;
                param_f32[i] = p_new;
                if (param_bf16 != nullptr) {
                    param_bf16[i] = f32_to_bf16_rn(p_new);
                }
            }
        }
    }

    if (nonfinite_flag != nullptr) {
        s_bad[tid] = local_bad;
        __syncthreads();
        for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
            if (tid < stride) s_bad[tid] |= s_bad[tid + stride];
            __syncthreads();
        }
        if (tid == 0 && s_bad[0] != 0u) {
            nonfinite_flag[0] = 1u;
        }
    }
}

// =========================================================================
// 4. Mandatory Dusk Optimizer State Reset: Zeros m and v Buffers
// =========================================================================
extern "C" __global__ void zero_optimizer_state(
    float* __restrict__ m,
    float* __restrict__ v,
    int n
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        m[i] = 0.0f;
        v[i] = 0.0f;
    }
}
