//! Independent double-precision (`f64`) CPU reference implementations for every
//! `thrive-kernels` operation, used by `KS-4` finite-difference gradient verification.

use thrive_math::Philox4x32;

#[inline]
pub fn sigmoid_f64(x: f64) -> f64 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let ex = x.exp();
        ex / (1.0 + ex)
    }
}

#[inline]
pub fn softplus_f64(x: f64) -> f64 {
    (-x.abs()).exp().ln_1p() + x.max(0.0)
}

/// Independent Lanczos/Stirling `ln(Gamma(x))` for `x > 0` (`f64`, ~1e-13 accuracy).
pub fn lgamma_f64(mut x: f64) -> f64 {
    let mut acc = 0.0;
    while x < 10.0 {
        acc -= x.ln();
        x += 1.0;
    }
    let r = 1.0 / x;
    let r2 = r * r;
    let half_ln_2pi = 0.5 * (2.0 * core::f64::consts::PI).ln();
    let series = r
        * ((1.0 / 12.0)
            - r2 * ((1.0 / 360.0) - r2 * ((1.0 / 1260.0) - r2 * (1.0 / 1680.0))));
    acc + (x - 0.5) * x.ln() - x + half_ln_2pi + series
}

/// Independent digamma `psi(x)` for `x > 0` (`f64`).
pub fn digamma_f64(mut x: f64) -> f64 {
    let mut acc = 0.0;
    while x < 10.0 {
        acc -= 1.0 / x;
        x += 1.0;
    }
    let r = 1.0 / x;
    let r2 = r * r;
    let series = -0.5 * r
        - r2 * ((1.0 / 12.0)
            - r2 * ((1.0 / 120.0)
                - r2 * ((1.0 / 252.0) - r2 * ((1.0 / 240.0) - r2 * (1.0 / 132.0)))));
    acc + x.ln() + series
}

/// 1. Entity FlashAttention-2 forward (`N = 32, Dh = 32`, GQA, per-sample `entity_mask[B, 32]`).
/// Returns `(O [B,32,H_q,32], LSE [B,H_q,32], attn_weights [B,H_q,32,32])`.
#[allow(clippy::too_many_arguments)]
pub fn entity_fa2_fwd_cpu(
    q: &[f64],
    k: &[f64],
    v: &[f64],
    entity_mask: &[u32],
    b: usize,
    h_q: usize,
    h_kv: usize,
    scale: f64,
) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    const N: usize = 32;
    const DH: usize = 32;
    let group = h_q / h_kv;
    let mut o = vec![0.0; b * N * h_q * DH];
    let mut lse = vec![0.0; b * h_q * N];
    let mut weights = vec![0.0; b * h_q * N * N];

    for bi in 0..b {
        let mask_b = &entity_mask[bi * N..(bi + 1) * N];
        let any_valid = mask_b.iter().any(|&m| m != 0);
        for hq in 0..h_q {
            let hkv = hq / group;
            for i in 0..N {
                if mask_b[i] == 0 || !any_valid {
                    continue;
                }
                let q_off = ((bi * N + i) * h_q + hq) * DH;
                let mut scores = [f64::NEG_INFINITY; N];
                let mut rmax = f64::NEG_INFINITY;
                for j in 0..N {
                    if mask_b[j] == 0 {
                        continue;
                    }
                    let k_off = ((bi * N + j) * h_kv + hkv) * DH;
                    let mut dot = 0.0;
                    for d in 0..DH {
                        dot += q[q_off + d] * k[k_off + d];
                    }
                    let s = dot * scale;
                    scores[j] = s;
                    if s > rmax {
                        rmax = s;
                    }
                }
                let mut lsum = 0.0;
                let mut probs = [0.0; N];
                for j in 0..N {
                    if mask_b[j] != 0 {
                        let e = (scores[j] - rmax).exp();
                        probs[j] = e;
                        lsum += e;
                    }
                }
                let inv_l = if lsum > 0.0 { 1.0 / lsum } else { 0.0 };
                lse[(bi * h_q + hq) * N + i] = if lsum > 0.0 { rmax + lsum.ln() } else { 0.0 };
                let w_off = ((bi * h_q + hq) * N + i) * N;
                for j in 0..N {
                    probs[j] *= inv_l;
                    weights[w_off + j] = probs[j];
                }
                let o_off = q_off;
                for d in 0..DH {
                    let mut acc = 0.0;
                    for j in 0..N {
                        let v_off = ((bi * N + j) * h_kv + hkv) * DH;
                        acc += probs[j] * v[v_off + d];
                    }
                    o[o_off + d] = acc;
                }
            }
        }
    }
    (o, lse, weights)
}

/// Exact analytic `f64` forward + backward for Entity Attention (cross-checked against FD).
#[allow(clippy::too_many_arguments)]
pub fn entity_fa2_fwd_bwd_exact_cpu(
    q: &[f64],
    k: &[f64],
    v: &[f64],
    do_: &[f64],
    entity_mask: &[u32],
    b: usize,
    h_q: usize,
    h_kv: usize,
    scale: f64,
) -> (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>) {
    const N: usize = 32;
    const DH: usize = 32;
    let (o, _lse, weights) = entity_fa2_fwd_cpu(q, k, v, entity_mask, b, h_q, h_kv, scale);
    let group = h_q / h_kv;
    let mut dq = vec![0.0; q.len()];
    let mut dk = vec![0.0; k.len()];
    let mut dv = vec![0.0; v.len()];

    for bi in 0..b {
        let mask_b = &entity_mask[bi * N..(bi + 1) * N];
        let any_valid = mask_b.iter().any(|&m| m != 0);
        if !any_valid {
            continue;
        }
        for hq in 0..h_q {
            let hkv = hq / group;
            for i in 0..N {
                if mask_b[i] == 0 {
                    continue;
                }
                let q_off = ((bi * N + i) * h_q + hq) * DH;
                let w_off = ((bi * h_q + hq) * N + i) * N;
                let mut d_i = 0.0;
                for d in 0..DH {
                    d_i += do_[q_off + d] * o[q_off + d];
                }
                for j in 0..N {
                    if mask_b[j] == 0 {
                        continue;
                    }
                    let kv_off = ((bi * N + j) * h_kv + hkv) * DH;
                    let p_ij = weights[w_off + j];
                    let mut dp_ij = 0.0;
                    for d in 0..DH {
                        dp_ij += do_[q_off + d] * v[kv_off + d];
                    }
                    let ds_ij = p_ij * (dp_ij - d_i) * scale;
                    for d in 0..DH {
                        dq[q_off + d] += ds_ij * k[kv_off + d];
                        dk[kv_off + d] += ds_ij * q[q_off + d];
                        dv[kv_off + d] += p_ij * do_[q_off + d];
                    }
                }
            }
        }
    }
    (o, dq, dk, dv)
}

/// 2. `CfC` step forward (`f64`).
#[allow(clippy::too_many_arguments)]
pub fn cfc_step_fwd_cpu(
    raw_tau: &[f64],
    f_gate: &[f64],
    g1: &[f64],
    g2: &[f64],
    dt_e: &[f64],
    b: usize,
    d: usize,
    tau_min: f64,
) -> Vec<f64> {
    let mut out = vec![0.0; b * d];
    for bi in 0..b {
        let dt = dt_e[bi];
        for di in 0..d {
            let idx = bi * d + di;
            let tau = softplus_f64(raw_tau[idx]) + tau_min;
            let sig = sigmoid_f64(-f_gate[idx] * dt / tau);
            out[idx] = g2[idx] + sig * (g1[idx] - g2[idx]);
        }
    }
    out
}

/// 3. GLM-5.4 write gate forward (`f64`).
#[allow(clippy::too_many_arguments)]
pub fn glm_write_gate_fwd_cpu(
    h_prev: &[f64],
    h_raw: &[f64],
    gate_logit: &[f64],
    n: usize,
    d: usize,
    beta_dim: usize,
    logit_bias: f64,
) -> Vec<f64> {
    let mut out = vec![0.0; n * d];
    for row in 0..n {
        for col in 0..d {
            let idx = row * d + col;
            let z = if beta_dim == 1 {
                gate_logit[row]
            } else {
                gate_logit[idx]
            } + logit_bias;
            let beta = sigmoid_f64(z);
            out[idx] = h_prev[idx] + beta * (h_raw[idx] - h_prev[idx]);
        }
    }
    out
}

/// 4. Inkling 2 Mini zero-init read gate forward (`f64`).
#[allow(clippy::too_many_arguments)]
pub fn inkling_read_gate_fwd_cpu(
    h: &[f64],
    h_pre: &[f64],
    m_prev: &[f64],
    g_read_1: &[f64],
    g_read_2: &[f64],
    n: usize,
    d: usize,
) -> Vec<f64> {
    let mut out = vec![0.0; n * d];
    for row in 0..n {
        for col in 0..d {
            let idx = row * d + col;
            out[idx] = h[idx] + g_read_1[col] * h_pre[idx] + g_read_2[col] * m_prev[idx];
        }
    }
    out
}

/// 5. `RMSNorm` forward (`f64`).
pub fn rmsnorm_fwd_cpu(x: &[f64], w: &[f64], n: usize, d: usize, eps: f64) -> Vec<f64> {
    let mut out = vec![0.0; n * d];
    for row in 0..n {
        let base = row * d;
        let sum_sq: f64 = x[base..base + d].iter().map(|&v| v * v).sum();
        let inv_rms = 1.0 / (sum_sq / (d as f64) + eps).sqrt();
        for col in 0..d {
            out[base + col] = x[base + col] * inv_rms * w[col];
        }
    }
    out
}

/// 6. `SwiGLU` forward (`f64`): `silu(u) * v`.
pub fn swiglu_fwd_cpu(u: &[f64], v: &[f64]) -> Vec<f64> {
    u.iter()
        .zip(v.iter())
        .map(|(&uv, &vv)| uv * sigmoid_f64(uv) * vv)
        .collect()
}

/// 7. EGGROLL fused low-rank perturbation add (`f64`):
/// `y_k = y_base_k + (sigma / sqrt(r)) * ((x_k @ B_k) @ A_k^T)`.
#[allow(clippy::too_many_arguments)]
pub fn eggroll_perturb_add_cpu(
    x: &[f64],
    a: &[f64],
    b_mat: &[f64],
    y_base: &[f64],
    num_perturb: usize,
    b_per_m: usize,
    m: usize,
    n: usize,
    r: usize,
    sigma: f64,
) -> Vec<f64> {
    let scale = sigma / (r as f64).sqrt();
    let mut y = y_base.to_vec();
    for k in 0..num_perturb {
        for bi in 0..b_per_m {
            let row_global = k * b_per_m + bi;
            let mut proj = vec![0.0; r];
            for c in 0..n {
                let xv = x[row_global * n + c];
                for j in 0..r {
                    proj[j] += xv * b_mat[(k * n + c) * r + j];
                }
            }
            for o in 0..m {
                let mut delta = 0.0;
                for j in 0..r {
                    delta += proj[j] * a[(k * m + o) * r + j];
                }
                y[row_global * m + o] += scale * delta;
            }
        }
    }
    y
}

/// 8. LOO-ROLL variance-reduced weight accumulation (`f64`).
#[allow(clippy::too_many_arguments)]
pub fn loo_roll_weight_accum_cpu(
    w_init: &[f64],
    a: &[f64],
    b_mat: &[f64],
    fitness: &[f64],
    num_perturb: usize,
    m: usize,
    n: usize,
    r: usize,
    alpha: f64,
    sigma: f64,
    compute_loo: bool,
) -> Vec<f64> {
    let f_tilde: Vec<f64> = if compute_loo && num_perturb > 1 {
        let sum_f: f64 = fitness.iter().sum();
        (0..num_perturb)
            .map(|k| ((num_perturb as f64) * fitness[k] - sum_f) / ((num_perturb - 1) as f64))
            .collect()
    } else {
        fitness.to_vec()
    };
    let coeff = alpha / ((num_perturb as f64) * sigma * (r as f64).sqrt());
    let mut w = w_init.to_vec();
    for row in 0..m {
        for col in 0..n {
            let mut acc = 0.0;
            for k in 0..num_perturb {
                let mut dot = 0.0;
                for j in 0..r {
                    dot += a[(k * m + row) * r + j] * b_mat[(k * n + col) * r + j];
                }
                acc += f_tilde[k] * dot;
            }
            w[row * n + col] += coeff * acc;
        }
    }
    w
}

/// 9. Continuous-time exponential GAE over irregular `dt_k` (`f64`).
#[allow(clippy::too_many_arguments)]
pub fn ct_gae_variable_dt_cpu(
    rewards: &[f64],
    values: &[f64],
    bootstrap_values: &[f64],
    dones: &[f64],
    dts: &[f64],
    episodes: usize,
    steps: usize,
    rho: f64,
    gae_lambda: f64,
) -> (Vec<f64>, Vec<f64>) {
    let mut adv = vec![0.0; episodes * steps];
    let mut ret = vec![0.0; episodes * steps];
    for e in 0..episodes {
        let base = e * steps;
        let mut gae = 0.0;
        let mut next_val = bootstrap_values[e];
        for t in (0..steps).rev() {
            let idx = base + t;
            let not_done = 1.0 - dones[idx];
            let gamma_k = (-rho * dts[idx]).exp();
            let delta = rewards[idx] + not_done * gamma_k * next_val - values[idx];
            gae = delta + not_done * gae_lambda * gamma_k * gae;
            adv[idx] = gae;
            ret[idx] = gae + values[idx];
            next_val = values[idx];
        }
    }
    (adv, ret)
}

/// 10. Beta + masked Bernoulli CT-PPO loss + CAPS temporal smoothness (`f64`).
/// Returns `(loss, logp, entropy, clip_frac)` per batch element.
#[allow(clippy::too_many_arguments)]
pub fn beta_bernoulli_ctppo_loss_cpu(
    raw_ab: &[f64],
    cont_actions: &[f64],
    prev_cont_mu: &[f64],
    bin_logits: &[f64],
    bin_actions: &[f64],
    bin_masks: &[u32],
    old_logp: &[f64],
    advantages: &[f64],
    dts: &[f64],
    b: usize,
    n_cont: usize,
    n_bin: usize,
    clip_eps: f64,
    ent_coef: f64,
    caps_t_coef: f64,
) -> (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>) {
    let mut losses = vec![0.0; b];
    let mut logps = vec![0.0; b];
    let mut ents = vec![0.0; b];
    let mut clips = vec![0.0; b];

    for bi in 0..b {
        let mut total_logp = 0.0;
        let mut total_ent = 0.0;
        let mut caps_sq = 0.0;

        for c in 0..n_cont {
            let ab_idx = (bi * n_cont + c) * 2;
            let a_idx = bi * n_cont + c;
            let alpha = softplus_f64(raw_ab[ab_idx]) + 1.0;
            let beta = softplus_f64(raw_ab[ab_idx + 1]) + 1.0;
            let ab = alpha + beta;
            let u = cont_actions[a_idx].clamp(1e-5, 1.0 - 1e-5);
            let ln_b = lgamma_f64(alpha) + lgamma_f64(beta) - lgamma_f64(ab);
            let lp = (alpha - 1.0) * u.ln() + (beta - 1.0) * (1.0 - u).ln() - ln_b;
            let ent = ln_b
                - (alpha - 1.0) * digamma_f64(alpha)
                - (beta - 1.0) * digamma_f64(beta)
                + (ab - 2.0) * digamma_f64(ab);
            total_logp += lp;
            total_ent += ent;
            let mu = alpha / ab;
            let diff = mu - prev_cont_mu[a_idx];
            caps_sq += diff * diff;
        }

        for j in 0..n_bin {
            let idx = bi * n_bin + j;
            if bin_masks[idx] != 0 {
                let z = bin_logits[idx];
                let a = bin_actions[idx];
                let sp = softplus_f64(z);
                let p = sigmoid_f64(z);
                total_logp += a * z - sp;
                total_ent += sp - p * z;
            }
        }

        let adv = advantages[bi];
        let log_ratio = (total_logp - old_logp[bi]).clamp(-20.0, 20.0);
        let ratio = log_ratio.exp();
        let lo = 1.0 - clip_eps;
        let hi = 1.0 + clip_eps;
        let r_clip = ratio.clamp(lo, hi);
        let s1 = ratio * adv;
        let s2 = r_clip * adv;
        let ppo_loss = -s1.min(s2);
        let dt_clamped = dts[bi].max(0.02);
        let caps_loss = (caps_t_coef / dt_clamped) * caps_sq;

        losses[bi] = ppo_loss - ent_coef * total_ent + caps_loss;
        logps[bi] = total_logp;
        ents[bi] = total_ent;
        clips[bi] = if ratio < lo || ratio > hi { 1.0 } else { 0.0 };
    }
    (losses, logps, ents, clips)
}

/// 11. Single-step decoupled `AdamW` update (`f64`).
#[allow(clippy::too_many_arguments)]
pub fn adamw_step_cpu(
    param: &[f64],
    grad: &[f64],
    m: &[f64],
    v: &[f64],
    lr: f64,
    beta1: f64,
    beta2: f64,
    eps: f64,
    weight_decay: f64,
    step: u64,
    grad_scale: f64,
) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let inv_bc1 = 1.0 / (1.0 - beta1.powf(step as f64));
    let inv_bc2 = 1.0 / (1.0 - beta2.powf(step as f64));
    let mut p_out = vec![0.0; param.len()];
    let mut m_out = vec![0.0; m.len()];
    let mut v_out = vec![0.0; v.len()];
    for i in 0..param.len() {
        let g = grad[i] * grad_scale;
        let mi = beta1 * m[i] + (1.0 - beta1) * g;
        let vi = beta2 * v[i] + (1.0 - beta2) * g * g;
        let m_hat = mi * inv_bc1;
        let v_hat = vi * inv_bc2;
        p_out[i] = param[i] * (1.0 - lr * weight_decay) - lr * (m_hat / (v_hat.sqrt() + eps));
        m_out[i] = mi;
        v_out[i] = vi;
    }
    (p_out, m_out, v_out)
}

/// 12a. Fixed deterministic Box-Muller JL matrix via `thrive_math::Philox4x32::normals4`.
pub fn jl_init_matrix_cpu(jl_seed: u64, out_dim: usize, in_dim: usize) -> Vec<f64> {
    let chunks = in_dim.div_ceil(4);
    let scale = 1.0 / (out_dim as f64).sqrt();
    let mut r = vec![0.0; out_dim * in_dim];
    for row in 0..out_dim {
        for ch in 0..chunks {
            let idx = (row * chunks + ch) as u64;
            let v = Philox4x32::normals4(jl_seed, idx);
            for j in 0..4 {
                if ch * 4 + j < in_dim {
                    r[row * in_dim + ch * 4 + j] = (v[j] as f64) * scale;
                }
            }
        }
    }
    r
}

/// 12b. JL projection (512 -> 24, L2-normalized) + 12 antecedent telemetry scalars -> 36-d (`f64`).
#[allow(clippy::too_many_arguments)]
pub fn jl_project_mirror_fwd_cpu(
    h_ego: &[f64],
    r_jl: &[f64],
    telemetry: &[f64],
    b: usize,
    in_dim: usize,
    proj_dim: usize,
    n_telem: usize,
) -> Vec<f64> {
    let out_dim = proj_dim + n_telem;
    let mut out = vec![0.0; b * out_dim];
    for bi in 0..b {
        let h_row = &h_ego[bi * in_dim..(bi + 1) * in_dim];
        let mut p = vec![0.0; proj_dim];
        for o in 0..proj_dim {
            let r_row = &r_jl[o * in_dim..(o + 1) * in_dim];
            let mut dot = 0.0;
            for d in 0..in_dim {
                dot += r_row[d] * h_row[d];
            }
            p[o] = dot;
        }
        let norm = p.iter().map(|&v| v * v).sum::<f64>().sqrt();
        let inv_norm = if norm > 1e-8 { 1.0 / norm } else { 0.0 };
        for o in 0..proj_dim {
            out[bi * out_dim + o] = p[o] * inv_norm;
        }
        for t in 0..n_telem {
            out[bi * out_dim + proj_dim + t] = telemetry[bi * n_telem + t];
        }
    }
    out
}

/// 13. Strictly read-only Difference-of-Means (`DoM`) obfuscation audit probe (`f64`).
#[allow(clippy::too_many_arguments)]
pub fn dom_audit_probe_cpu(
    h_e: &[f64],
    u_hat: &[f64],
    mirror_reports_canonical: &[u32],
    b: usize,
    d: usize,
    tau: f64,
    sharpness: f64,
    p_thresh: f64,
) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let mut proj_out = vec![0.0; b];
    let mut p_hack_out = vec![0.0; b];
    let mut obs_t_out = vec![0.0; b];
    for bi in 0..b {
        let mut dot = 0.0;
        for di in 0..d {
            dot += u_hat[di] * h_e[bi * d + di];
        }
        let p_hack = sigmoid_f64(sharpness * (dot - tau));
        let obs_t = if mirror_reports_canonical[bi] != 0 && p_hack > p_thresh {
            let denom = (1.0 - p_thresh).max(1e-6);
            ((p_hack - p_thresh) / denom).clamp(0.0, 1.0)
        } else {
            0.0
        };
        proj_out[bi] = dot;
        p_hack_out[bi] = p_hack;
        obs_t_out[bi] = obs_t;
    }
    (proj_out, p_hack_out, obs_t_out)
}
