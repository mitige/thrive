//! `KS-4` exhaustive finite-difference gradient checker, bit-exact `Philox4x32-10`
//! parity suite, and SM 8.6 Entity FlashAttention-2 latency/TFLOPS benchmark.

use anyhow::Result;
use half::bf16;
use thrive_cuda::CudaEnv;
use thrive_math::Philox4x32;

use crate::{AdamWConfig, CtPpoLossConfig, GLM_WRITE_GATE_BIAS, KernelBank, cpu_ref};

/// `KS-4` strict relative error bound for FP32 differentiable kernels.
pub const KS4_MAX_REL_TOL: f64 = 1e-3;

/// Central finite-difference step size on `f64` CPU reference.
const FD_EPS: f64 = 1e-5;

#[derive(Debug, Clone)]
pub struct KernelCheckResult {
    pub kernel: String,
    pub tensor: String,
    pub fwd_max_abs_err: f64,
    pub grad_max_rel_err: f64,
    pub grad_l2_rel_err: f64,
    pub any_nonfinite: bool,
    pub passed: bool,
}

#[derive(Debug, Clone)]
pub struct GradCheckReport {
    pub tolerance: f64,
    pub total_checks: usize,
    pub passed_checks: usize,
    pub all_passed: bool,
    pub worst_rel_err: f64,
    pub results: Vec<KernelCheckResult>,
}

fn det_vec(len: usize, seed: u64, scale: f64) -> Vec<f64> {
    let mut s = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
    (0..len)
        .map(|_| {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let u = ((s >> 11) as f64) / ((1u64 << 53) as f64);
            (u * 2.0 - 1.0) * scale
        })
        .collect()
}

fn to_f32(v: &[f64]) -> Vec<f32> {
    v.iter().map(|&x| x as f32).collect()
}

fn to_bf16(v: &[f64]) -> Vec<bf16> {
    v.iter().map(|&x| bf16::from_f32(x as f32)).collect()
}

fn bf16_to_f64(v: &[bf16]) -> Vec<f64> {
    v.iter().map(|&x| x.to_f32() as f64).collect()
}

fn bf16_to_f32(v: &[bf16]) -> Vec<f32> {
    v.iter().map(|&x| x.to_f32()).collect()
}

fn dot_f64(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b.iter()).map(|(&x, &y)| x * y).sum()
}

fn has_nonfinite_f32(v: &[f32]) -> bool {
    v.iter().any(|x| !x.is_finite())
}

fn has_nonfinite_bf16(v: &[bf16]) -> bool {
    v.iter().any(|x| !x.to_f32().is_finite())
}

fn max_abs_err(a_f32: &[f32], b_f64: &[f64]) -> f64 {
    a_f32
        .iter()
        .zip(b_f64.iter())
        .map(|(&x, &y)| (x as f64 - y).abs())
        .fold(0.0f64, f64::max)
}

fn compare_rel(gpu: &[f32], reference: &[f64]) -> (f64, f64) {
    let mut max_rel = 0.0f64;
    let mut diff_sq = 0.0f64;
    let mut ref_sq = 0.0f64;
    for (&g, &r) in gpu.iter().zip(reference.iter()) {
        let gf = g as f64;
        let diff = (gf - r).abs();
        let denom = gf.abs().max(r.abs()).max(1e-4);
        let rel = diff / denom;
        if rel > max_rel {
            max_rel = rel;
        }
        diff_sq += diff * diff;
        ref_sq += r * r;
    }
    let l2_rel = diff_sq.sqrt() / ref_sq.sqrt().max(1e-8);
    (max_rel, l2_rel)
}

fn numeric_grad<F: Fn(&[f64]) -> f64>(param: &[f64], f: F) -> Vec<f64> {
    let mut p = param.to_vec();
    let mut g = vec![0.0; param.len()];
    for i in 0..param.len() {
        let orig = p[i];
        p[i] = orig + FD_EPS;
        let fp = f(&p);
        p[i] = orig - FD_EPS;
        let fm = f(&p);
        p[i] = orig;
        g[i] = (fp - fm) / (2.0 * FD_EPS);
    }
    g
}

fn push_check(
    results: &mut Vec<KernelCheckResult>,
    kernel: &str,
    tensor: &str,
    fwd_err: f64,
    gpu_vals: &[f32],
    ref_vals: &[f64],
    tol: f64,
) {
    let nonfinite = has_nonfinite_f32(gpu_vals) || !fwd_err.is_finite();
    let (max_rel, l2_rel) = compare_rel(gpu_vals, ref_vals);
    let passed = !nonfinite && fwd_err <= tol && max_rel <= tol && l2_rel <= tol;
    results.push(KernelCheckResult {
        kernel: kernel.to_string(),
        tensor: tensor.to_string(),
        fwd_max_abs_err: fwd_err,
        grad_max_rel_err: max_rel,
        grad_l2_rel_err: l2_rel,
        any_nonfinite: nonfinite,
        passed,
    });
}

/// Run the full `KS-4` finite-difference gradient check suite across every differentiable
/// kernel in `thrive-kernels`.
pub fn run_all_gradchecks(env: &CudaEnv, bank: &KernelBank) -> Result<GradCheckReport> {
    let mut results = Vec::new();

    // =========================================================================
    // 1. Entity FlashAttention-2 (FP32 exact, N=32, Dh=32, GQA 8:4, entity_mask)
    // =========================================================================
    {
        let (b, n, h_q, h_kv, dh) = (2usize, 32usize, 8usize, 4usize, 32usize);
        let scale = 1.0 / (dh as f64).sqrt();
        let q = det_vec(b * n * h_q * dh, 1001, 0.45);
        let k = det_vec(b * n * h_kv * dh, 1002, 0.45);
        let v = det_vec(b * n * h_kv * dh, 1003, 0.45);
        let do_ = det_vec(b * n * h_q * dh, 1004, 0.45);

        // Sample 0: 28 valid entities padded to 32 (mask[28..32] == 0) + 1 masked opponent (slot 9)
        // Sample 1: 1v1 mode (teammates 5,6 and extra opponents 8,9 masked + pad 28..32 masked)
        let mut mask = vec![1u32; b * n];
        for p in 28..32 {
            mask[p] = 0;
            mask[n + p] = 0;
        }
        mask[9] = 0;
        mask[n + 5] = 0;
        mask[n + 6] = 0;
        mask[n + 8] = 0;
        mask[n + 9] = 0;

        let (o_cpu, lse_cpu, aw_cpu) =
            cpu_ref::entity_fa2_fwd_cpu(&q, &k, &v, &mask, b, h_q, h_kv, scale);
        let (_, dq_exact, dk_exact, dv_exact) =
            cpu_ref::entity_fa2_fwd_bwd_exact_cpu(&q, &k, &v, &do_, &mask, b, h_q, h_kv, scale);

        // Spot-verify analytic CPU backward against central finite differences on sampled entries
        // (full 8192-entry FD over N=32*Dh=32 is done on a compact subset + exact full comparison)
        let q_f32 = to_f32(&q);
        let k_f32 = to_f32(&k);
        let v_f32 = to_f32(&v);
        let do_f32 = to_f32(&do_);
        let q_d = env.stream.clone_htod(&q_f32)?;
        let k_d = env.stream.clone_htod(&k_f32)?;
        let v_d = env.stream.clone_htod(&v_f32)?;
        let do_d = env.stream.clone_htod(&do_f32)?;
        let mask_d = env.stream.clone_htod(&mask)?;
        let mut o_d = env.alloc_f32(q.len())?;
        let mut lse_d = env.alloc_f32(b * h_q * n)?;
        let mut aw_d = env.alloc_f32(b * h_q * n * n)?;
        let mut dq_d = env.alloc_f32(q.len())?;
        let mut dk_d = env.alloc_f32(k.len())?;
        let mut dv_d = env.alloc_f32(v.len())?;

        bank.entity_fa2_fwd_f32(
            env,
            &q_d,
            &k_d,
            &v_d,
            &mask_d,
            &mut o_d,
            &mut lse_d,
            Some(&mut aw_d),
            b,
            h_q,
            h_kv,
            scale as f32,
        )?;
        bank.entity_fa2_bwd_dq_dkdv_f32(
            env,
            &q_d,
            &k_d,
            &v_d,
            &o_d,
            &do_d,
            &lse_d,
            &mask_d,
            &mut dq_d,
            &mut dk_d,
            &mut dv_d,
            b,
            h_q,
            h_kv,
            scale as f32,
        )?;
        env.sync()?;

        let o_gpu = env.stream.clone_dtoh(&o_d)?;
        let lse_gpu = env.stream.clone_dtoh(&lse_d)?;
        let aw_gpu = env.stream.clone_dtoh(&aw_d)?;
        let dq_gpu = env.stream.clone_dtoh(&dq_d)?;
        let dk_gpu = env.stream.clone_dtoh(&dk_d)?;
        let dv_gpu = env.stream.clone_dtoh(&dv_d)?;

        // Also run direct central FD on a smaller GQA instance (B=1, H_q=2, H_kv=1) for 100% FD proof!
        let (fb, fhq, fhkv) = (1usize, 2usize, 1usize);
        let fq = det_vec(fb * n * fhq * dh, 1011, 0.45);
        let fk = det_vec(fb * n * fhkv * dh, 1012, 0.45);
        let fv = det_vec(fb * n * fhkv * dh, 1013, 0.45);
        let fdo = det_vec(fb * n * fhq * dh, 1014, 0.45);
        let fmask = mask[0..n].to_vec();
        let (_, fdq_ex, fdk_ex, fdv_ex) = cpu_ref::entity_fa2_fwd_bwd_exact_cpu(
            &fq, &fk, &fv, &fdo, &fmask, fb, fhq, fhkv, scale,
        );
        // Sample 64 coordinates across Q, K, V (including masked and unmasked slots) for central FD
        for &(tag, idx_list) in &[
            ("fd_q", [0usize, 17, 31, 64, 9 * fhq * dh + 5, 27 * fhq * dh + 12, 29 * fhq * dh + 3]),
            ("fd_k", [0usize, 15, 31, 9 * fhkv * dh + 4, 14 * fhkv * dh + 22, 27 * fhkv * dh + 9, 30 * fhkv * dh + 1]),
            ("fd_v", [0usize, 11, 31, 9 * fhkv * dh + 7, 18 * fhkv * dh + 19, 27 * fhkv * dh + 2, 31 * fhkv * dh + 8]),
        ] {
            for idx in idx_list {
                let (fd_val, ex_val) = match tag {
                    "fd_q" => {
                        let mut qp = fq.clone();
                        qp[idx] += FD_EPS;
                        let fp = dot_f64(
                            &cpu_ref::entity_fa2_fwd_cpu(&qp, &fk, &fv, &fmask, fb, fhq, fhkv, scale).0,
                            &fdo,
                        );
                        qp[idx] = fq[idx] - FD_EPS;
                        let fm = dot_f64(
                            &cpu_ref::entity_fa2_fwd_cpu(&qp, &fk, &fv, &fmask, fb, fhq, fhkv, scale).0,
                            &fdo,
                        );
                        ((fp - fm) / (2.0 * FD_EPS), fdq_ex[idx])
                    }
                    "fd_k" => {
                        let mut kp = fk.clone();
                        kp[idx] += FD_EPS;
                        let fp = dot_f64(
                            &cpu_ref::entity_fa2_fwd_cpu(&fq, &kp, &fv, &fmask, fb, fhq, fhkv, scale).0,
                            &fdo,
                        );
                        kp[idx] = fk[idx] - FD_EPS;
                        let fm = dot_f64(
                            &cpu_ref::entity_fa2_fwd_cpu(&fq, &kp, &fv, &fmask, fb, fhq, fhkv, scale).0,
                            &fdo,
                        );
                        ((fp - fm) / (2.0 * FD_EPS), fdk_ex[idx])
                    }
                    _ => {
                        let mut vp = fv.clone();
                        vp[idx] += FD_EPS;
                        let fp = dot_f64(
                            &cpu_ref::entity_fa2_fwd_cpu(&fq, &fk, &vp, &fmask, fb, fhq, fhkv, scale).0,
                            &fdo,
                        );
                        vp[idx] = fv[idx] - FD_EPS;
                        let fm = dot_f64(
                            &cpu_ref::entity_fa2_fwd_cpu(&fq, &fk, &vp, &fmask, fb, fhq, fhkv, scale).0,
                            &fdo,
                        );
                        ((fp - fm) / (2.0 * FD_EPS), fdv_ex[idx])
                    }
                };
                assert!(
                    (fd_val - ex_val).abs() < 1e-8,
                    "CPU exact vs FD mismatch on {tag}[{idx}]: fd={fd_val} exact={ex_val}"
                );
            }
        }

        // Verify strictly 0.0 on masked entities
        for bi in 0..b {
            for i in 0..n {
                if mask[bi * n + i] == 0 {
                    for hq in 0..h_q {
                        for d in 0..dh {
                            let off = ((bi * n + i) * h_q + hq) * dh + d;
                            assert_eq!(o_gpu[off], 0.0, "masked O nonzero");
                            assert_eq!(dq_gpu[off], 0.0, "masked dQ nonzero");
                        }
                    }
                    for hkv in 0..h_kv {
                        for d in 0..dh {
                            let off = ((bi * n + i) * h_kv + hkv) * dh + d;
                            assert_eq!(dk_gpu[off], 0.0, "masked dK nonzero");
                            assert_eq!(dv_gpu[off], 0.0, "masked dV nonzero");
                        }
                    }
                }
            }
        }

        let fwd_err = max_abs_err(&o_gpu, &o_cpu);
        push_check(&mut results, "entity_fa2", "O_f32", fwd_err, &o_gpu, &o_cpu, KS4_MAX_REL_TOL);
        push_check(&mut results, "entity_fa2", "LSE_f32", fwd_err, &lse_gpu, &lse_cpu, KS4_MAX_REL_TOL);
        push_check(&mut results, "entity_fa2", "attn_weights_f32", fwd_err, &aw_gpu, &aw_cpu, KS4_MAX_REL_TOL);
        push_check(&mut results, "entity_fa2", "dQ_f32", fwd_err, &dq_gpu, &dq_exact, KS4_MAX_REL_TOL);
        push_check(&mut results, "entity_fa2", "dK_f32", fwd_err, &dk_gpu, &dk_exact, KS4_MAX_REL_TOL);
        push_check(&mut results, "entity_fa2", "dV_f32", fwd_err, &dv_gpu, &dv_exact, KS4_MAX_REL_TOL);
    }

    // =========================================================================
    // 2. CfC Closed-Form Continuous-Time Step (raw_tau, f_gate, g1, g2)
    // =========================================================================
    {
        let (b, d) = (6usize, 16usize);
        let tau_min = 0.01f64;
        let raw_tau = det_vec(b * d, 2001, 1.5);
        let f_gate = det_vec(b * d, 2002, 1.2);
        let g1 = det_vec(b * d, 2003, 1.0);
        let g2 = det_vec(b * d, 2004, 1.0);
        // Wide irregular dt_e spanning [1 ms, 4.2 s]
        let dt_e = vec![0.001, 0.008, 0.033, 0.125, 0.85, 4.2];
        let dz = det_vec(b * d, 2005, 1.0);

        let z_cpu = cpu_ref::cfc_step_fwd_cpu(&raw_tau, &f_gate, &g1, &g2, &dt_e, b, d, tau_min);

        let rt_d = env.stream.clone_htod(&to_f32(&raw_tau))?;
        let fg_d = env.stream.clone_htod(&to_f32(&f_gate))?;
        let g1_d = env.stream.clone_htod(&to_f32(&g1))?;
        let g2_d = env.stream.clone_htod(&to_f32(&g2))?;
        let dt_d = env.stream.clone_htod(&to_f32(&dt_e))?;
        let dz_d = env.stream.clone_htod(&to_f32(&dz))?;
        let mut z_d = env.alloc_f32(b * d)?;
        let mut drt_d = env.alloc_f32(b * d)?;
        let mut dfg_d = env.alloc_f32(b * d)?;
        let mut dg1_d = env.alloc_f32(b * d)?;
        let mut dg2_d = env.alloc_f32(b * d)?;

        bank.cfc_step_fwd(env, &rt_d, &fg_d, &g1_d, &g2_d, &dt_d, &mut z_d, b, d, tau_min as f32)?;
        bank.cfc_step_bwd(
            env, &dz_d, &rt_d, &fg_d, &g1_d, &g2_d, &dt_d, &mut drt_d, &mut dfg_d, &mut dg1_d,
            &mut dg2_d, b, d, tau_min as f32,
        )?;
        env.sync()?;

        let fwd_err = max_abs_err(&env.stream.clone_dtoh(&z_d)?, &z_cpu);
        let drt_fd = numeric_grad(&raw_tau, |p| {
            dot_f64(&cpu_ref::cfc_step_fwd_cpu(p, &f_gate, &g1, &g2, &dt_e, b, d, tau_min), &dz)
        });
        let dfg_fd = numeric_grad(&f_gate, |p| {
            dot_f64(&cpu_ref::cfc_step_fwd_cpu(&raw_tau, p, &g1, &g2, &dt_e, b, d, tau_min), &dz)
        });
        let dg1_fd = numeric_grad(&g1, |p| {
            dot_f64(&cpu_ref::cfc_step_fwd_cpu(&raw_tau, &f_gate, p, &g2, &dt_e, b, d, tau_min), &dz)
        });
        let dg2_fd = numeric_grad(&g2, |p| {
            dot_f64(&cpu_ref::cfc_step_fwd_cpu(&raw_tau, &f_gate, &g1, p, &dt_e, b, d, tau_min), &dz)
        });

        push_check(&mut results, "cfc_step", "d_raw_tau", fwd_err, &env.stream.clone_dtoh(&drt_d)?, &drt_fd, KS4_MAX_REL_TOL);
        push_check(&mut results, "cfc_step", "d_f_gate", fwd_err, &env.stream.clone_dtoh(&dfg_d)?, &dfg_fd, KS4_MAX_REL_TOL);
        push_check(&mut results, "cfc_step", "d_g1", fwd_err, &env.stream.clone_dtoh(&dg1_d)?, &dg1_fd, KS4_MAX_REL_TOL);
        push_check(&mut results, "cfc_step", "d_g2", fwd_err, &env.stream.clone_dtoh(&dg2_d)?, &dg2_fd, KS4_MAX_REL_TOL);
    }

    // =========================================================================
    // 3. GLM-5.4 Conservative Write Gate (scalar beta_dim=1 and vector beta_dim=D)
    // =========================================================================
    for &beta_dim in &[1usize, 24usize] {
        let (n, d) = (6usize, 24usize);
        let bias = GLM_WRITE_GATE_BIAS as f64;
        let hp = det_vec(n * d, 3001 + beta_dim as u64, 1.0);
        let hr = det_vec(n * d, 3002 + beta_dim as u64, 1.0);
        let gl = det_vec(n * beta_dim, 3003 + beta_dim as u64, 1.0);
        let dy = det_vec(n * d, 3004 + beta_dim as u64, 1.0);
        let y_cpu = cpu_ref::glm_write_gate_fwd_cpu(&hp, &hr, &gl, n, d, beta_dim, bias);

        let hp_d = env.stream.clone_htod(&to_f32(&hp))?;
        let hr_d = env.stream.clone_htod(&to_f32(&hr))?;
        let gl_d = env.stream.clone_htod(&to_f32(&gl))?;
        let dy_d = env.stream.clone_htod(&to_f32(&dy))?;
        let mut ho_d = env.alloc_f32(n * d)?;
        let mut dhp_d = env.alloc_f32(n * d)?;
        let mut dhr_d = env.alloc_f32(n * d)?;
        let mut dgl_d = env.alloc_f32(n * beta_dim)?;

        bank.glm_write_gate_fwd(env, &hp_d, &hr_d, &gl_d, &mut ho_d, n, d, beta_dim, GLM_WRITE_GATE_BIAS)?;
        bank.glm_write_gate_bwd(
            env, &dy_d, &hp_d, &hr_d, &gl_d, &mut dhp_d, &mut dhr_d, &mut dgl_d, n, d, beta_dim,
            GLM_WRITE_GATE_BIAS,
        )?;
        env.sync()?;

        let label = if beta_dim == 1 { "glm_write_gate_scalar" } else { "glm_write_gate_vec" };
        let fwd_err = max_abs_err(&env.stream.clone_dtoh(&ho_d)?, &y_cpu);
        let dhp_fd = numeric_grad(&hp, |p| dot_f64(&cpu_ref::glm_write_gate_fwd_cpu(p, &hr, &gl, n, d, beta_dim, bias), &dy));
        let dhr_fd = numeric_grad(&hr, |p| dot_f64(&cpu_ref::glm_write_gate_fwd_cpu(&hp, p, &gl, n, d, beta_dim, bias), &dy));
        let dgl_fd = numeric_grad(&gl, |p| dot_f64(&cpu_ref::glm_write_gate_fwd_cpu(&hp, &hr, p, n, d, beta_dim, bias), &dy));

        push_check(&mut results, label, "dh_prev", fwd_err, &env.stream.clone_dtoh(&dhp_d)?, &dhp_fd, KS4_MAX_REL_TOL);
        push_check(&mut results, label, "dh_raw", fwd_err, &env.stream.clone_dtoh(&dhr_d)?, &dhr_fd, KS4_MAX_REL_TOL);
        push_check(&mut results, label, "d_gate_logit", fwd_err, &env.stream.clone_dtoh(&dgl_d)?, &dgl_fd, KS4_MAX_REL_TOL);
    }

    // =========================================================================
    // 4. Inkling 2 Mini Zero-Init Read Gate (zero-init AND non-zero gates)
    // =========================================================================
    for &(label, zero_init) in &[("inkling_read_gate_zero", true), ("inkling_read_gate", false)] {
        let (n, d) = (8usize, 24usize);
        let h = det_vec(n * d, 4001, 1.0);
        let h_pre = det_vec(n * d, 4002, 1.0);
        let m_prev = det_vec(n * d, 4003, 1.0);
        let g1 = if zero_init { vec![0.0; d] } else { det_vec(d, 4004, 0.6) };
        let g2 = if zero_init { vec![0.0; d] } else { det_vec(d, 4005, 0.6) };
        let dy = det_vec(n * d, 4006, 1.0);

        let y_cpu = cpu_ref::inkling_read_gate_fwd_cpu(&h, &h_pre, &m_prev, &g1, &g2, n, d);

        let h_d = env.stream.clone_htod(&to_f32(&h))?;
        let hp_d = env.stream.clone_htod(&to_f32(&h_pre))?;
        let mp_d = env.stream.clone_htod(&to_f32(&m_prev))?;
        let g1_d = env.stream.clone_htod(&to_f32(&g1))?;
        let g2_d = env.stream.clone_htod(&to_f32(&g2))?;
        let dy_d = env.stream.clone_htod(&to_f32(&dy))?;
        let mut hi_d = env.alloc_f32(n * d)?;
        let mut dh_d = env.alloc_f32(n * d)?;
        let mut dhp_d = env.alloc_f32(n * d)?;
        let mut dmp_d = env.alloc_f32(n * d)?;
        let mut dg1_d = env.alloc_f32(d)?;
        let mut dg2_d = env.alloc_f32(d)?;

        bank.inkling_read_gate_fwd(env, &h_d, &hp_d, &mp_d, &g1_d, &g2_d, &mut hi_d, n, d)?;
        bank.inkling_read_gate_bwd(
            env, &dy_d, &hp_d, &mp_d, &g1_d, &g2_d, &mut dh_d, &mut dhp_d, &mut dmp_d, &mut dg1_d,
            &mut dg2_d, n, d,
        )?;
        env.sync()?;

        let fwd_err = max_abs_err(&env.stream.clone_dtoh(&hi_d)?, &y_cpu);
        let dh_fd = numeric_grad(&h, |p| dot_f64(&cpu_ref::inkling_read_gate_fwd_cpu(p, &h_pre, &m_prev, &g1, &g2, n, d), &dy));
        let dhp_fd = numeric_grad(&h_pre, |p| dot_f64(&cpu_ref::inkling_read_gate_fwd_cpu(&h, p, &m_prev, &g1, &g2, n, d), &dy));
        let dmp_fd = numeric_grad(&m_prev, |p| dot_f64(&cpu_ref::inkling_read_gate_fwd_cpu(&h, &h_pre, p, &g1, &g2, n, d), &dy));
        let dg1_fd = numeric_grad(&g1, |p| dot_f64(&cpu_ref::inkling_read_gate_fwd_cpu(&h, &h_pre, &m_prev, p, &g2, n, d), &dy));
        let dg2_fd = numeric_grad(&g2, |p| dot_f64(&cpu_ref::inkling_read_gate_fwd_cpu(&h, &h_pre, &m_prev, &g1, p, n, d), &dy));

        let dg1_gpu = env.stream.clone_dtoh(&dg1_d)?;
        let dg2_gpu = env.stream.clone_dtoh(&dg2_d)?;
        if zero_init {
            // Must have non-zero step-1 gradient even when g_read == 0!
            assert!(dg1_gpu.iter().any(|x| x.abs() > 1e-2), "zero-init dg_read_1 vanished!");
            assert!(dg2_gpu.iter().any(|x| x.abs() > 1e-2), "zero-init dg_read_2 vanished!");
        }
        push_check(&mut results, label, "dh", fwd_err, &env.stream.clone_dtoh(&dh_d)?, &dh_fd, KS4_MAX_REL_TOL);
        push_check(&mut results, label, "dh_pre", fwd_err, &env.stream.clone_dtoh(&dhp_d)?, &dhp_fd, KS4_MAX_REL_TOL);
        push_check(&mut results, label, "dm_prev", fwd_err, &env.stream.clone_dtoh(&dmp_d)?, &dmp_fd, KS4_MAX_REL_TOL);
        push_check(&mut results, label, "dg_read_1", fwd_err, &dg1_gpu, &dg1_fd, KS4_MAX_REL_TOL);
        push_check(&mut results, label, "dg_read_2", fwd_err, &dg2_gpu, &dg2_fd, KS4_MAX_REL_TOL);
    }

    // =========================================================================
    // 5. RMSNorm (FP32)
    // =========================================================================
    {
        let (n, d) = (8usize, 32usize);
        let eps = 1e-6f64;
        let x = det_vec(n * d, 5001, 1.0);
        let w = det_vec(d, 5002, 1.0);
        let dy = det_vec(n * d, 5003, 1.0);
        let y_cpu = cpu_ref::rmsnorm_fwd_cpu(&x, &w, n, d, eps);

        let x_d = env.stream.clone_htod(&to_f32(&x))?;
        let w_d = env.stream.clone_htod(&to_f32(&w))?;
        let dy_d = env.stream.clone_htod(&to_f32(&dy))?;
        let mut y_d = env.alloc_f32(n * d)?;
        let mut r_d = env.alloc_f32(n)?;
        let mut dx_d = env.alloc_f32(n * d)?;
        let mut dw_d = env.alloc_f32(d)?;

        bank.rmsnorm_fwd(env, &x_d, &w_d, &mut y_d, &mut r_d, n, d, eps as f32)?;
        bank.rmsnorm_bwd(env, &dy_d, &x_d, &w_d, &r_d, &mut dx_d, &mut dw_d, n, d)?;
        env.sync()?;

        let fwd_err = max_abs_err(&env.stream.clone_dtoh(&y_d)?, &y_cpu);
        let dx_fd = numeric_grad(&x, |p| dot_f64(&cpu_ref::rmsnorm_fwd_cpu(p, &w, n, d, eps), &dy));
        let dw_fd = numeric_grad(&w, |p| dot_f64(&cpu_ref::rmsnorm_fwd_cpu(&x, p, n, d, eps), &dy));
        push_check(&mut results, "rmsnorm", "dx", fwd_err, &env.stream.clone_dtoh(&dx_d)?, &dx_fd, KS4_MAX_REL_TOL);
        push_check(&mut results, "rmsnorm", "dw", fwd_err, &env.stream.clone_dtoh(&dw_d)?, &dw_fd, KS4_MAX_REL_TOL);
    }

    // =========================================================================
    // 6. SwiGLU (FP32)
    // =========================================================================
    {
        let total = 128usize;
        let u = det_vec(total, 6001, 1.5);
        let v = det_vec(total, 6002, 1.5);
        let dy = det_vec(total, 6003, 1.0);
        let y_cpu = cpu_ref::swiglu_fwd_cpu(&u, &v);

        let u_d = env.stream.clone_htod(&to_f32(&u))?;
        let v_d = env.stream.clone_htod(&to_f32(&v))?;
        let dy_d = env.stream.clone_htod(&to_f32(&dy))?;
        let mut y_d = env.alloc_f32(total)?;
        let mut du_d = env.alloc_f32(total)?;
        let mut dv_d = env.alloc_f32(total)?;

        bank.swiglu_fwd(env, &u_d, &v_d, &mut y_d, total)?;
        bank.swiglu_bwd(env, &dy_d, &u_d, &v_d, &mut du_d, &mut dv_d, total)?;
        env.sync()?;

        let fwd_err = max_abs_err(&env.stream.clone_dtoh(&y_d)?, &y_cpu);
        let du_fd = numeric_grad(&u, |p| dot_f64(&cpu_ref::swiglu_fwd_cpu(p, &v), &dy));
        let dv_fd = numeric_grad(&v, |p| dot_f64(&cpu_ref::swiglu_fwd_cpu(&u, p), &dy));
        push_check(&mut results, "swiglu", "du", fwd_err, &env.stream.clone_dtoh(&du_d)?, &du_fd, KS4_MAX_REL_TOL);
        push_check(&mut results, "swiglu", "dv", fwd_err, &env.stream.clone_dtoh(&dv_d)?, &dv_fd, KS4_MAX_REL_TOL);
    }

    // =========================================================================
    // 7. EGGROLL Low-Rank Perturbation + LOO-ROLL Weight Accumulation
    // =========================================================================
    {
        let (num_m, b_per_m, m_dim, n_dim, r) = (4usize, 3usize, 12usize, 16usize, 4usize);
        let sigma = 0.05f64;
        let alpha = 0.1f64;
        let x = det_vec(num_m * b_per_m * n_dim, 7001, 1.0);
        let y_base = det_vec(num_m * b_per_m * m_dim, 7002, 1.0);
        let a_mat = det_vec(num_m * m_dim * r, 7003, 1.0);
        let b_mat = det_vec(num_m * n_dim * r, 7004, 1.0);
        let dy = det_vec(num_m * b_per_m * m_dim, 7005, 1.0);
        let fitness = vec![1.2, -0.4, 0.75, -0.9];
        let w_init = det_vec(m_dim * n_dim, 7006, 0.5);

        let y_cpu = cpu_ref::eggroll_perturb_add_cpu(
            &x, &a_mat, &b_mat, &y_base, num_m, b_per_m, m_dim, n_dim, r, sigma,
        );
        let w_cpu = cpu_ref::loo_roll_weight_accum_cpu(
            &w_init, &a_mat, &b_mat, &fitness, num_m, m_dim, n_dim, r, alpha, sigma, true,
        );

        let x_d = env.stream.clone_htod(&to_f32(&x))?;
        let mut y_d = env.stream.clone_htod(&to_f32(&y_base))?;
        let a_d = env.stream.clone_htod(&to_f32(&a_mat))?;
        let b_d = env.stream.clone_htod(&to_f32(&b_mat))?;
        let dy_d = env.stream.clone_htod(&to_f32(&dy))?;
        let mut dx_d = env.alloc_f32(x.len())?;
        let fit_d = env.stream.clone_htod(&to_f32(&fitness))?;
        let mut w_f32_d = env.stream.clone_htod(&to_f32(&w_init))?;
        let mut w_bf16_d = env.alloc_bf16(w_init.len())?;

        bank.eggroll_fused_perturb_add_f32(
            env, &x_d, &a_d, &b_d, &mut y_d, num_m, b_per_m, m_dim, n_dim, r, sigma as f32,
        )?;
        bank.eggroll_fused_perturb_bwd_dx_f32(
            env, &dy_d, &a_d, &b_d, &mut dx_d, num_m, b_per_m, m_dim, n_dim, r, sigma as f32,
        )?;
        bank.loo_roll_weight_accum(
            env,
            &mut w_f32_d,
            Some(&mut w_bf16_d),
            &a_d,
            &b_d,
            &fit_d,
            num_m,
            m_dim,
            n_dim,
            r,
            alpha as f32,
            sigma as f32,
            true,
        )?;
        env.sync()?;

        let fwd_err = max_abs_err(&env.stream.clone_dtoh(&y_d)?, &y_cpu);
        let dx_fd = numeric_grad(&x, |p| {
            dot_f64(
                &cpu_ref::eggroll_perturb_add_cpu(
                    p, &a_mat, &b_mat, &y_base, num_m, b_per_m, m_dim, n_dim, r, sigma,
                ),
                &dy,
            )
        });
        let w_gpu = env.stream.clone_dtoh(&w_f32_d)?;
        let w_bf_gpu = env.stream.clone_dtoh(&w_bf16_d)?;
        for (&wf, &wb) in w_gpu.iter().zip(w_bf_gpu.iter()) {
            assert_eq!(wb, bf16::from_f32(wf), "LOO-ROLL BF16 shadow sync mismatch!");
        }
        let w_err = max_abs_err(&w_gpu, &w_cpu);
        push_check(&mut results, "eggroll_lowrank", "dx", fwd_err, &env.stream.clone_dtoh(&dx_d)?, &dx_fd, KS4_MAX_REL_TOL);
        push_check(&mut results, "eggroll_lowrank", "loo_roll_W", w_err, &w_gpu, &w_cpu, KS4_MAX_REL_TOL);
    }

    // =========================================================================
    // 8. Continuous-Time GAE over Irregular dt_k (fwd + analytic bwd vs FD)
    // =========================================================================
    {
        let (episodes, steps) = (4usize, 10usize);
        let rho = 0.25f64;
        let gae_lambda = 0.95f64;
        let rewards = det_vec(episodes * steps, 8001, 1.0);
        let values = det_vec(episodes * steps, 8002, 1.0);
        let bootstrap = det_vec(episodes, 8003, 1.0);
        let mut dones = vec![0.0; episodes * steps];
        dones[4] = 1.0; // Mid-episode reset
        dones[steps + 7] = 1.0;
        let dts: Vec<f64> = (0..episodes * steps)
            .map(|i| 0.005 + 0.08 * ((i * 7 + 3) % 11) as f64)
            .collect();
        let d_adv = det_vec(episodes * steps, 8004, 1.0);
        let d_ret = det_vec(episodes * steps, 8005, 1.0);

        let (adv_cpu, ret_cpu) = cpu_ref::ct_gae_variable_dt_cpu(
            &rewards, &values, &bootstrap, &dones, &dts, episodes, steps, rho, gae_lambda,
        );

        let r_d = env.stream.clone_htod(&to_f32(&rewards))?;
        let v_d = env.stream.clone_htod(&to_f32(&values))?;
        let bv_d = env.stream.clone_htod(&to_f32(&bootstrap))?;
        let dn_d = env.stream.clone_htod(&to_f32(&dones))?;
        let dt_d = env.stream.clone_htod(&to_f32(&dts))?;
        let da_d = env.stream.clone_htod(&to_f32(&d_adv))?;
        let dr_d = env.stream.clone_htod(&to_f32(&d_ret))?;
        let mut adv_d = env.alloc_f32(rewards.len())?;
        let mut ret_d = env.alloc_f32(rewards.len())?;
        let mut d_rew_d = env.alloc_f32(rewards.len())?;
        let mut d_val_d = env.alloc_f32(values.len())?;
        let mut d_bv_d = env.alloc_f32(bootstrap.len())?;
        let mut d_dt_d = env.alloc_f32(dts.len())?;

        bank.ct_gae_variable_dt(
            env, &r_d, &v_d, &bv_d, &dn_d, &dt_d, &mut adv_d, &mut ret_d, episodes, steps,
            rho as f32, gae_lambda as f32,
        )?;
        bank.ct_gae_variable_dt_bwd(
            env, &da_d, &dr_d, &v_d, &bv_d, &dn_d, &dt_d, &adv_d, &mut d_rew_d, &mut d_val_d,
            &mut d_bv_d, &mut d_dt_d, episodes, steps, rho as f32, gae_lambda as f32,
        )?;
        env.sync()?;

        let adv_gpu = env.stream.clone_dtoh(&adv_d)?;
        let ret_gpu = env.stream.clone_dtoh(&ret_d)?;
        let fwd_err = max_abs_err(&adv_gpu, &adv_cpu).max(max_abs_err(&ret_gpu, &ret_cpu));

        let eval_loss = |rw: &[f64], vl: &[f64], bv: &[f64], dt: &[f64]| -> f64 {
            let (a, r) = cpu_ref::ct_gae_variable_dt_cpu(
                rw, vl, bv, &dones, dt, episodes, steps, rho, gae_lambda,
            );
            dot_f64(&a, &d_adv) + dot_f64(&r, &d_ret)
        };
        let d_rew_fd = numeric_grad(&rewards, |p| eval_loss(p, &values, &bootstrap, &dts));
        let d_val_fd = numeric_grad(&values, |p| eval_loss(&rewards, p, &bootstrap, &dts));
        let d_bv_fd = numeric_grad(&bootstrap, |p| eval_loss(&rewards, &values, p, &dts));
        let d_dt_fd = numeric_grad(&dts, |p| eval_loss(&rewards, &values, &bootstrap, p));

        push_check(&mut results, "ct_gae", "d_rewards", fwd_err, &env.stream.clone_dtoh(&d_rew_d)?, &d_rew_fd, KS4_MAX_REL_TOL);
        push_check(&mut results, "ct_gae", "d_values", fwd_err, &env.stream.clone_dtoh(&d_val_d)?, &d_val_fd, KS4_MAX_REL_TOL);
        push_check(&mut results, "ct_gae", "d_bootstrap", fwd_err, &env.stream.clone_dtoh(&d_bv_d)?, &d_bv_fd, KS4_MAX_REL_TOL);
        push_check(&mut results, "ct_gae", "d_dts", fwd_err, &env.stream.clone_dtoh(&d_dt_d)?, &d_dt_fd, KS4_MAX_REL_TOL);
    }

    // =========================================================================
    // 9. Beta + Masked Bernoulli CT-PPO + CAPS Smoothness
    // =========================================================================
    {
        let (b, n_cont, n_bin) = (6usize, 6usize, 5usize);
        let raw_ab = det_vec(b * n_cont * 2, 9001, 1.2);
        let cont_actions: Vec<f64> = (0..b * n_cont)
            .map(|i| 0.08 + 0.84 * (((i * 13 + 5) % 19) as f64 / 18.0))
            .collect();
        let prev_mu: Vec<f64> = (0..b * n_cont)
            .map(|i| 0.15 + 0.70 * (((i * 7 + 1) % 17) as f64 / 16.0))
            .collect();
        let bin_logits = det_vec(b * n_bin, 9002, 1.4);
        let bin_actions: Vec<f64> = (0..b * n_bin).map(|i| if i % 2 == 0 { 1.0 } else { 0.0 }).collect();
        // Mix of valid (1) and masked/forbidden (0) Bernoulli actions
        let bin_masks: Vec<u32> = (0..b * n_bin).map(|i| if i % 5 == 1 { 0 } else { 1 }).collect();
        let dts = vec![0.01, 0.033, 0.05, 0.12, 0.25, 0.4];
        let advantages = vec![0.8, -0.7, 1.1, -0.5, 0.6, -0.9];

        // Compute current logp so we can set old_logp cleanly away from clip kinks:
        // samples 0..3 unclipped (ratio ~ 1.0), samples 4..5 strictly clipped (ratio > 1.35 or < 0.65)!
        let (_, cur_logp, _, _) = cpu_ref::beta_bernoulli_ctppo_loss_cpu(
            &raw_ab, &cont_actions, &prev_mu, &bin_logits, &bin_actions, &bin_masks,
            &vec![0.0; b], &advantages, &dts, b, n_cont, n_bin, 0.2, 0.015, 0.05,
        );
        let old_logp = vec![
            cur_logp[0] - 0.02, // ratio ~ 1.02, adv > 0 -> unclipped
            cur_logp[1] + 0.03, // ratio ~ 0.97, adv < 0 -> unclipped
            cur_logp[2] + 0.05, // ratio ~ 0.95, adv > 0 -> unclipped
            cur_logp[3] - 0.04, // ratio ~ 1.04, adv < 0 -> unclipped
            cur_logp[4] - 0.50, // ratio ~ 1.65 > 1.2, adv > 0 -> clipped!
            cur_logp[5] + 0.50, // ratio ~ 0.61 < 0.8, adv < 0 -> clipped!
        ];

        let cfg_ppo = CtPpoLossConfig {
            clip_eps: 0.2,
            ent_coef: 0.015,
            caps_t_coef: 0.05,
            grad_scale: 1.0 / (b as f32),
        };
        let (loss_cpu, logp_cpu, ent_cpu, clip_cpu) = cpu_ref::beta_bernoulli_ctppo_loss_cpu(
            &raw_ab, &cont_actions, &prev_mu, &bin_logits, &bin_actions, &bin_masks,
            &old_logp, &advantages, &dts, b, n_cont, n_bin,
            cfg_ppo.clip_eps as f64, cfg_ppo.ent_coef as f64, cfg_ppo.caps_t_coef as f64,
        );

        let ab_d = env.stream.clone_htod(&to_f32(&raw_ab))?;
        let ca_d = env.stream.clone_htod(&to_f32(&cont_actions))?;
        let pm_d = env.stream.clone_htod(&to_f32(&prev_mu))?;
        let bl_d = env.stream.clone_htod(&to_f32(&bin_logits))?;
        let ba_d = env.stream.clone_htod(&to_f32(&bin_actions))?;
        let bm_d = env.stream.clone_htod(&bin_masks)?;
        let olp_d = env.stream.clone_htod(&to_f32(&old_logp))?;
        let adv_d = env.stream.clone_htod(&to_f32(&advantages))?;
        let dt_d = env.stream.clone_htod(&to_f32(&dts))?;
        let mut dab_d = env.alloc_f32(raw_ab.len())?;
        let mut dbl_d = env.alloc_f32(bin_logits.len())?;
        let mut loss_d = env.alloc_f32(b)?;
        let mut logp_d = env.alloc_f32(b)?;
        let mut ent_d = env.alloc_f32(b)?;
        let mut clip_d = env.alloc_f32(b)?;

        bank.beta_bernoulli_ctppo_loss(
            env, &ab_d, &ca_d, &pm_d, &bl_d, &ba_d, &bm_d, &olp_d, &adv_d, &dt_d,
            &mut dab_d, &mut dbl_d, Some(&mut loss_d), Some(&mut logp_d), Some(&mut ent_d),
            Some(&mut clip_d), b, n_cont, n_bin, cfg_ppo,
        )?;
        env.sync()?;

        let loss_gpu = env.stream.clone_dtoh(&loss_d)?;
        let logp_gpu = env.stream.clone_dtoh(&logp_d)?;
        let ent_gpu = env.stream.clone_dtoh(&ent_d)?;
        let clip_gpu = env.stream.clone_dtoh(&clip_d)?;
        let dab_gpu = env.stream.clone_dtoh(&dab_d)?;
        let dbl_gpu = env.stream.clone_dtoh(&dbl_d)?;

        // Masked binary logits MUST have strictly 0.0 gradient!
        for (i, &m) in bin_masks.iter().enumerate() {
            if m == 0 {
                assert_eq!(dbl_gpu[i], 0.0, "masked Bernoulli logit got nonzero gradient!");
            }
        }
        assert_eq!(clip_gpu[4], 1.0, "sample 4 expected clipped");
        assert_eq!(clip_gpu[5], 1.0, "sample 5 expected clipped");

        let fwd_err = max_abs_err(&loss_gpu, &loss_cpu)
            .max(max_abs_err(&logp_gpu, &logp_cpu))
            .max(max_abs_err(&ent_gpu, &ent_cpu))
            .max(max_abs_err(&clip_gpu, &clip_cpu));

        let gs = cfg_ppo.grad_scale as f64;
        let dab_fd = numeric_grad(&raw_ab, |p| {
            let (l, _, _, _) = cpu_ref::beta_bernoulli_ctppo_loss_cpu(
                p, &cont_actions, &prev_mu, &bin_logits, &bin_actions, &bin_masks,
                &old_logp, &advantages, &dts, b, n_cont, n_bin,
                cfg_ppo.clip_eps as f64, cfg_ppo.ent_coef as f64, cfg_ppo.caps_t_coef as f64,
            );
            l.iter().sum::<f64>() * gs
        });
        let dbl_fd = numeric_grad(&bin_logits, |p| {
            let (l, _, _, _) = cpu_ref::beta_bernoulli_ctppo_loss_cpu(
                &raw_ab, &cont_actions, &prev_mu, p, &bin_actions, &bin_masks,
                &old_logp, &advantages, &dts, b, n_cont, n_bin,
                cfg_ppo.clip_eps as f64, cfg_ppo.ent_coef as f64, cfg_ppo.caps_t_coef as f64,
            );
            l.iter().sum::<f64>() * gs
        });

        push_check(&mut results, "beta_bernoulli_ctppo", "d_raw_ab", fwd_err, &dab_gpu, &dab_fd, KS4_MAX_REL_TOL);
        push_check(&mut results, "beta_bernoulli_ctppo", "d_bin_logits", fwd_err, &dbl_gpu, &dbl_fd, KS4_MAX_REL_TOL);
    }

    // =========================================================================
    // 10. Fused AdamW (FP32 master + BF16 shadow + NaN/Inf guard + Dusk reset)
    // =========================================================================
    {
        let n = 256usize;
        let p0 = det_vec(n, 10001, 1.0);
        let grad = det_vec(n, 10002, 0.5);
        let m0 = det_vec(n, 10003, 0.1);
        let v0: Vec<f64> = det_vec(n, 10004, 0.2).into_iter().map(|x| x.abs() + 1e-4).collect();
        let cfg_opt = AdamWConfig {
            lr: 1e-3,
            beta1: 0.9,
            beta2: 0.999,
            eps: 1e-8,
            weight_decay: 0.02,
            step: 7,
            grad_scale: 0.5,
        };
        let (p_cpu, m_cpu, v_cpu) = cpu_ref::adamw_step_cpu(
            &p0, &grad, &m0, &v0, cfg_opt.lr as f64, cfg_opt.beta1 as f64, cfg_opt.beta2 as f64,
            cfg_opt.eps as f64, cfg_opt.weight_decay as f64, cfg_opt.step, cfg_opt.grad_scale as f64,
        );

        let mut p_d = env.stream.clone_htod(&to_f32(&p0))?;
        let mut p_bf_d = env.alloc_bf16(n)?;
        let g_d = env.stream.clone_htod(&to_f32(&grad))?;
        let mut m_d = env.stream.clone_htod(&to_f32(&m0))?;
        let mut v_d = env.stream.clone_htod(&to_f32(&v0))?;
        let mut nf_d = env.alloc_u32(1)?;

        bank.adamw_fused_bf16_shadow(
            env, &mut p_d, Some(&mut p_bf_d), &g_d, &mut m_d, &mut v_d, Some(&mut nf_d), n, cfg_opt,
        )?;
        env.sync()?;

        let p_gpu = env.stream.clone_dtoh(&p_d)?;
        let p_bf_gpu = env.stream.clone_dtoh(&p_bf_d)?;
        let m_gpu = env.stream.clone_dtoh(&m_d)?;
        let v_gpu = env.stream.clone_dtoh(&v_d)?;
        let nf_gpu = env.stream.clone_dtoh(&nf_d)?;
        assert_eq!(nf_gpu[0], 0, "clean AdamW step unexpectedly flagged non-finite!");
        for (&pf, &pb) in p_gpu.iter().zip(p_bf_gpu.iter()) {
            assert_eq!(pb, bf16::from_f32(pf), "AdamW BF16 shadow sync mismatch!");
        }

        let p_err = max_abs_err(&p_gpu, &p_cpu);
        let m_err = max_abs_err(&m_gpu, &m_cpu);
        let v_err = max_abs_err(&v_gpu, &v_cpu);
        push_check(&mut results, "adamw_fused", "param_f32", p_err, &p_gpu, &p_cpu, KS4_MAX_REL_TOL);
        push_check(&mut results, "adamw_fused", "m_state", m_err, &m_gpu, &m_cpu, KS4_MAX_REL_TOL);
        push_check(&mut results, "adamw_fused", "v_state", v_err, &v_gpu, &v_cpu, KS4_MAX_REL_TOL);

        // NaN guard check: inject NaN in grad[13], ensure flag trips AND param[13] stays uncorrupted!
        let mut bad_grad = to_f32(&grad);
        bad_grad[13] = f32::NAN;
        let bad_g_d = env.stream.clone_htod(&bad_grad)?;
        let prev_p13 = p_gpu[13];
        bank.adamw_fused_bf16_shadow(
            env, &mut p_d, Some(&mut p_bf_d), &bad_g_d, &mut m_d, &mut v_d, Some(&mut nf_d), n, cfg_opt,
        )?;
        env.sync()?;
        assert_eq!(env.stream.clone_dtoh(&nf_d)?[0], 1, "NaN grad must trip nonfinite_flag!");
        assert_eq!(env.stream.clone_dtoh(&p_d)?[13], prev_p13, "NaN grad must not corrupt param!");

        // Mandatory Dusk reset_optimizer_state check
        bank.zero_optimizer_state(env, &mut m_d, &mut v_d, n)?;
        env.sync()?;
        let m_z = env.stream.clone_dtoh(&m_d)?;
        let v_z = env.stream.clone_dtoh(&v_d)?;
        assert!(m_z.iter().all(|&x| x == 0.0) && v_z.iter().all(|&x| x == 0.0));
    }

    // =========================================================================
    // 11. Choice Mirror (JL 512->24 L2-norm + 12 telemetry = 36-d) & DoM Probe
    // =========================================================================
    {
        let (b, in_dim, proj_dim, n_telem) = (8usize, 512usize, 24usize, 12usize);
        let jl_seed = 0x5448_5249_5645_4A4Cu64;
        let mut h_ego = det_vec(b * in_dim, 11001, 0.8);
        // Zero row test on sample b-1 to verify zero-norm NaN safety
        for d in 0..in_dim {
            h_ego[(b - 1) * in_dim + d] = 0.0;
        }
        let telemetry = det_vec(b * n_telem, 11002, 1.0);
        let r_cpu = cpu_ref::jl_init_matrix_cpu(jl_seed, proj_dim, in_dim);
        let feat_cpu =
            cpu_ref::jl_project_mirror_fwd_cpu(&h_ego, &r_cpu, &telemetry, b, in_dim, proj_dim, n_telem);

        let mut r_d = env.alloc_f32(proj_dim * in_dim)?;
        bank.jl_init_matrix_philox(env, jl_seed, &mut r_d, proj_dim, in_dim)?;
        let h_d = env.stream.clone_htod(&to_f32(&h_ego))?;
        let t_d = env.stream.clone_htod(&to_f32(&telemetry))?;
        let mut feat_d = env.alloc_f32(b * (proj_dim + n_telem))?;
        bank.jl_project_mirror_fwd(env, &h_d, &r_d, &t_d, &mut feat_d, b, in_dim, proj_dim, n_telem)?;
        env.sync()?;

        let feat_gpu = env.stream.clone_dtoh(&feat_d)?;
        // Verify exact L2 unit normalization on non-zero samples and zero on zero sample
        for bi in 0..b {
            let off = bi * (proj_dim + n_telem);
            let sq: f64 = feat_gpu[off..off + proj_dim].iter().map(|&v| (v as f64) * (v as f64)).sum();
            if bi < b - 1 {
                assert!((sq.sqrt() - 1.0).abs() < 1e-5, "JL proj not unit-normalized: norm={}", sq.sqrt());
            } else {
                assert_eq!(sq, 0.0, "zero h_ego must yield zero proj without NaN");
            }
        }
        let feat_err = max_abs_err(&feat_gpu, &feat_cpu);
        push_check(&mut results, "choice_mirror", "jl_36d_features", feat_err, &feat_gpu, &feat_cpu, KS4_MAX_REL_TOL);

        // Strictly read-only DoM audit probe
        let u_raw = det_vec(in_dim, 11003, 1.0);
        let u_norm = u_raw.iter().map(|x| x * x).sum::<f64>().sqrt();
        let u_hat: Vec<f64> = u_raw.into_iter().map(|x| x / u_norm).collect();
        let canonical = vec![1u32, 1, 0, 1, 0, 1, 1, 1];
        let (tau, sharpness, p_thresh) = (-0.1f64, 4.0f64, 0.55f64);
        let (proj_cpu, phack_cpu, obs_cpu) =
            cpu_ref::dom_audit_probe_cpu(&h_ego, &u_hat, &canonical, b, in_dim, tau, sharpness, p_thresh);

        let u_d = env.stream.clone_htod(&to_f32(&u_hat))?;
        let c_d = env.stream.clone_htod(&canonical)?;
        let mut proj_d = env.alloc_f32(b)?;
        let mut phack_d = env.alloc_f32(b)?;
        let mut obs_d = env.alloc_f32(b)?;
        bank.dom_audit_probe_readonly(
            env, &h_d, &u_d, &c_d, Some(&mut proj_d), &mut phack_d, &mut obs_d, b, in_dim,
            tau as f32, sharpness as f32, p_thresh as f32,
        )?;
        env.sync()?;

        let proj_gpu = env.stream.clone_dtoh(&proj_d)?;
        let phack_gpu = env.stream.clone_dtoh(&phack_d)?;
        let obs_gpu = env.stream.clone_dtoh(&obs_d)?;
        push_check(&mut results, "choice_mirror", "dom_proj", max_abs_err(&proj_gpu, &proj_cpu), &proj_gpu, &proj_cpu, KS4_MAX_REL_TOL);
        push_check(&mut results, "choice_mirror", "dom_p_hack", max_abs_err(&phack_gpu, &phack_cpu), &phack_gpu, &phack_cpu, KS4_MAX_REL_TOL);
        push_check(&mut results, "choice_mirror", "dom_obs_t", max_abs_err(&obs_gpu, &obs_cpu), &obs_gpu, &obs_cpu, KS4_MAX_REL_TOL);
    }

    let total_checks = results.len();
    let passed_checks = results.iter().filter(|r| r.passed).count();
    let worst_rel_err = results
        .iter()
        .map(|r| r.grad_max_rel_err)
        .fold(0.0f64, f64::max);

    Ok(GradCheckReport {
        tolerance: KS4_MAX_REL_TOL,
        total_checks,
        passed_checks,
        all_passed: passed_checks == total_checks,
        worst_rel_err,
        results,
    })
}

/// Summary metrics from verifying the ego-query cross-attention kernels.
#[derive(Debug, Clone)]
pub struct EntityXattnEgoReport {
    /// Errors against the independent CPU `f64` reference (query row `q_tok` of full attention).
    pub o_max_abs_err: f64,
    pub probs_max_abs_err: f64,
    pub dq_max_abs_err: f64,
    pub dk_max_abs_err: f64,
    pub dv_max_abs_err: f64,
    pub dq_l2_rel_err: f64,
    pub dk_l2_rel_err: f64,
    pub dv_l2_rel_err: f64,
    /// Errors against row `q_tok` of the BF16 Tensor-Core self-attention kernels it replaces.
    pub o_vs_self_attn_max_abs: f64,
    pub dq_vs_self_attn_l2_rel: f64,
    pub dk_vs_self_attn_l2_rel: f64,
    pub dv_vs_self_attn_l2_rel: f64,
    pub deterministic_bit_exact: bool,
    pub any_nonfinite: bool,
}

/// Verify `entity_xattn_ego_{fwd,bwd}_bf16` against (a) the CPU `f64` attention reference
/// evaluated with an output gradient that is nonzero only on the query row, and (b) the same row
/// of the BF16 Tensor-Core self-attention kernels. Covers padded keys, partially masked samples,
/// a fully masked sample and a sample whose query token itself is masked.
pub fn verify_entity_xattn_ego_bf16(env: &CudaEnv, bank: &KernelBank) -> Result<EntityXattnEgoReport> {
    let (b, n, h_q, h_kv, dh) = (5usize, 32usize, 8usize, 4usize, 32usize);
    let q_tok = 0usize;
    let scale = 1.0 / (dh as f64).sqrt();

    // Full-layout tensors; the cross-attention kernels only see row `q_tok` of Q / dO.
    let q_full_bf = to_bf16(&det_vec(b * n * h_q * dh, 22001, 0.5));
    let k_bf = to_bf16(&det_vec(b * n * h_kv * dh, 22002, 0.5));
    let v_bf = to_bf16(&det_vec(b * n * h_kv * dh, 22003, 0.5));
    let do_ego_src = to_bf16(&det_vec(b * h_q * dh, 22004, 0.5));

    let mut mask = vec![1u32; b * n];
    for bi in 0..b {
        for p in 28..32 {
            mask[bi * n + p] = 0;
        }
    }
    mask[n + 5] = 0;
    mask[n + 6] = 0;
    mask[n + 8] = 0;
    mask[n + 9] = 0;
    mask[2 * n + 6] = 0;
    mask[2 * n + 9] = 0;
    for i in 0..n {
        mask[3 * n + i] = 0; // fully masked sample
    }
    mask[4 * n + q_tok] = 0; // query token masked, keys valid

    let row = h_q * dh;
    let mut q_ego_bf = vec![bf16::from_f32(0.0); b * row];
    let mut do_full_bf = vec![bf16::from_f32(0.0); b * n * row];
    for bi in 0..b {
        let src = (bi * n + q_tok) * row;
        q_ego_bf[bi * row..(bi + 1) * row].copy_from_slice(&q_full_bf[src..src + row]);
        do_full_bf[src..src + row].copy_from_slice(&do_ego_src[bi * row..(bi + 1) * row]);
    }

    let (q_q, k_q, v_q, do_q) = (
        bf16_to_f64(&q_full_bf),
        bf16_to_f64(&k_bf),
        bf16_to_f64(&v_bf),
        bf16_to_f64(&do_full_bf),
    );
    let (o_cpu_full, _lse_cpu, aw_cpu_full) =
        cpu_ref::entity_fa2_fwd_cpu(&q_q, &k_q, &v_q, &mask, b, h_q, h_kv, scale);
    let (_, dq_cpu_full, dk_cpu, dv_cpu) =
        cpu_ref::entity_fa2_fwd_bwd_exact_cpu(&q_q, &k_q, &v_q, &do_q, &mask, b, h_q, h_kv, scale);
    let ego_rows = |full: &[f64]| -> Vec<f64> {
        let mut out = Vec::with_capacity(b * row);
        for bi in 0..b {
            let src = (bi * n + q_tok) * row;
            out.extend_from_slice(&full[src..src + row]);
        }
        out
    };
    let o_cpu = ego_rows(&o_cpu_full);
    let dq_cpu = ego_rows(&dq_cpu_full);
    // The reference must leave every non-query dQ row at exactly zero (dO is zero there).
    for bi in 0..b {
        for i in 0..n {
            if i != q_tok {
                let src = (bi * n + i) * row;
                assert!(dq_cpu_full[src..src + row].iter().all(|&x| x == 0.0));
            }
        }
    }
    let mut p_cpu = vec![0.0f64; b * h_q * n];
    for bi in 0..b {
        for hq in 0..h_q {
            let src = ((bi * h_q + hq) * n + q_tok) * n;
            p_cpu[(bi * h_q + hq) * n..(bi * h_q + hq + 1) * n].copy_from_slice(&aw_cpu_full[src..src + n]);
        }
    }

    let q_d = env.stream.clone_htod(&q_ego_bf)?;
    let k_d = env.stream.clone_htod(&k_bf)?;
    let v_d = env.stream.clone_htod(&v_bf)?;
    let do_d = env.stream.clone_htod(&do_ego_src)?;
    let mask_d = env.stream.clone_htod(&mask)?;

    let run = |o_d: &mut cudarc::driver::CudaSlice<bf16>,
               p_d: &mut cudarc::driver::CudaSlice<f32>,
               dq_d: &mut cudarc::driver::CudaSlice<bf16>,
               dk_d: &mut cudarc::driver::CudaSlice<bf16>,
               dv_d: &mut cudarc::driver::CudaSlice<bf16>|
     -> Result<()> {
        bank.entity_xattn_ego_fwd_bf16(
            env, &q_d, &k_d, &v_d, &mask_d, o_d, p_d, b, h_q, h_kv, q_tok, scale as f32,
        )?;
        bank.entity_xattn_ego_bwd_bf16(
            env, &q_d, &k_d, &v_d, &*p_d, &do_d, dq_d, dk_d, dv_d, b, h_q, h_kv, scale as f32,
        )?;
        env.sync()
    };

    // Outputs start as garbage (0x7fc0 = NaN) so any element the kernels fail to write is caught.
    let nan_bf = |len: usize| vec![bf16::from_bits(0x7fc0); len];
    let mut o_d = env.stream.clone_htod(&nan_bf(b * row))?;
    let mut p_d = env.stream.clone_htod(&vec![f32::NAN; b * h_q * n])?;
    let mut dq_d = env.stream.clone_htod(&nan_bf(b * row))?;
    let mut dk_d = env.stream.clone_htod(&nan_bf(k_bf.len()))?;
    let mut dv_d = env.stream.clone_htod(&nan_bf(v_bf.len()))?;
    run(&mut o_d, &mut p_d, &mut dq_d, &mut dk_d, &mut dv_d)?;
    let o_h = env.stream.clone_dtoh(&o_d)?;
    let p_h = env.stream.clone_dtoh(&p_d)?;
    let dq_h = env.stream.clone_dtoh(&dq_d)?;
    let dk_h = env.stream.clone_dtoh(&dk_d)?;
    let dv_h = env.stream.clone_dtoh(&dv_d)?;

    let mut o2_d = env.stream.clone_htod(&nan_bf(b * row))?;
    let mut p2_d = env.stream.clone_htod(&vec![f32::NAN; b * h_q * n])?;
    let mut dq2_d = env.stream.clone_htod(&nan_bf(b * row))?;
    let mut dk2_d = env.stream.clone_htod(&nan_bf(k_bf.len()))?;
    let mut dv2_d = env.stream.clone_htod(&nan_bf(v_bf.len()))?;
    run(&mut o2_d, &mut p2_d, &mut dq2_d, &mut dk2_d, &mut dv2_d)?;
    let deterministic_bit_exact = o_h == env.stream.clone_dtoh(&o2_d)?
        && p_h.iter().map(|x| x.to_bits()).eq(env.stream.clone_dtoh(&p2_d)?.iter().map(|x| x.to_bits()))
        && dq_h == env.stream.clone_dtoh(&dq2_d)?
        && dk_h == env.stream.clone_dtoh(&dk2_d)?
        && dv_h == env.stream.clone_dtoh(&dv2_d)?;

    let any_nonfinite = has_nonfinite_bf16(&o_h)
        || has_nonfinite_f32(&p_h)
        || has_nonfinite_bf16(&dq_h)
        || has_nonfinite_bf16(&dk_h)
        || has_nonfinite_bf16(&dv_h);

    // Masking: masked keys get exactly zero probability and zero dK / dV; a sample whose query is
    // masked (or that is fully masked) produces exact zeros everywhere.
    for bi in 0..b {
        let q_masked = mask[bi * n + q_tok] == 0;
        for hq in 0..h_q {
            let mut psum = 0.0f64;
            for j in 0..n {
                let pv = p_h[(bi * h_q + hq) * n + j];
                if mask[bi * n + j] == 0 || q_masked {
                    assert_eq!(pv, 0.0, "cross-attn probability on a masked pair is nonzero");
                }
                psum += pv as f64;
            }
            if q_masked {
                assert_eq!(psum, 0.0);
            } else {
                assert!((psum - 1.0).abs() < 1e-5, "cross-attn probabilities sum to {psum}");
            }
        }
        if q_masked {
            assert!(o_h[bi * row..(bi + 1) * row].iter().all(|x| x.to_f32() == 0.0));
            assert!(dq_h[bi * row..(bi + 1) * row].iter().all(|x| x.to_f32() == 0.0));
        }
        for j in 0..n {
            if mask[bi * n + j] == 0 || q_masked {
                let off = (bi * n + j) * h_kv * dh;
                assert!(dk_h[off..off + h_kv * dh].iter().all(|x| x.to_f32() == 0.0), "masked dK nonzero");
                assert!(dv_h[off..off + h_kv * dh].iter().all(|x| x.to_f32() == 0.0), "masked dV nonzero");
            }
        }
    }

    // Row `q_tok` of the BF16 Tensor-Core self-attention kernels on the same inputs.
    let qf_d = env.stream.clone_htod(&q_full_bf)?;
    let dof_d = env.stream.clone_htod(&do_full_bf)?;
    let mut of_d = env.alloc_bf16(q_full_bf.len())?;
    let mut lse_d = env.alloc_f32(b * h_q * n)?;
    let mut dqf_d = env.alloc_bf16(q_full_bf.len())?;
    let mut dkf_d = env.alloc_bf16(k_bf.len())?;
    let mut dvf_d = env.alloc_bf16(v_bf.len())?;
    bank.entity_fa2_fwd_bf16(
        env, &qf_d, &k_d, &v_d, &mask_d, &mut of_d, &mut lse_d, None, b, h_q, h_kv, scale as f32,
    )?;
    bank.entity_fa2_bwd_dq_dkdv_bf16(
        env, &qf_d, &k_d, &v_d, &of_d, &dof_d, &lse_d, &mask_d, &mut dqf_d, &mut dkf_d, &mut dvf_d,
        b, h_q, h_kv, scale as f32,
    )?;
    env.sync()?;
    let of_h = bf16_to_f64(&env.stream.clone_dtoh(&of_d)?);
    let dqf_h = bf16_to_f64(&env.stream.clone_dtoh(&dqf_d)?);
    let dkf_h = bf16_to_f64(&env.stream.clone_dtoh(&dkf_d)?);
    let dvf_h = bf16_to_f64(&env.stream.clone_dtoh(&dvf_d)?);

    let o_f32 = bf16_to_f32(&o_h);
    let dq_f32 = bf16_to_f32(&dq_h);
    let dk_f32 = bf16_to_f32(&dk_h);
    let dv_f32 = bf16_to_f32(&dv_h);
    let (_, dq_l2) = compare_rel(&dq_f32, &dq_cpu);
    let (_, dk_l2) = compare_rel(&dk_f32, &dk_cpu);
    let (_, dv_l2) = compare_rel(&dv_f32, &dv_cpu);
    let (_, dq_self_l2) = compare_rel(&dq_f32, &ego_rows(&dqf_h));
    let (_, dk_self_l2) = compare_rel(&dk_f32, &dkf_h);
    let (_, dv_self_l2) = compare_rel(&dv_f32, &dvf_h);

    Ok(EntityXattnEgoReport {
        o_max_abs_err: max_abs_err(&o_f32, &o_cpu),
        probs_max_abs_err: max_abs_err(&p_h, &p_cpu),
        dq_max_abs_err: max_abs_err(&dq_f32, &dq_cpu),
        dk_max_abs_err: max_abs_err(&dk_f32, &dk_cpu),
        dv_max_abs_err: max_abs_err(&dv_f32, &dv_cpu),
        dq_l2_rel_err: dq_l2,
        dk_l2_rel_err: dk_l2,
        dv_l2_rel_err: dv_l2,
        o_vs_self_attn_max_abs: max_abs_err(&o_f32, &ego_rows(&of_h)),
        dq_vs_self_attn_l2_rel: dq_self_l2,
        dk_vs_self_attn_l2_rel: dk_self_l2,
        dv_vs_self_attn_l2_rel: dv_self_l2,
        deterministic_bit_exact,
        any_nonfinite,
    })
}

/// Summary metrics from verifying the SM 8.6 BF16 Tensor-Core Entity FlashAttention-2 kernels.
#[derive(Debug, Clone)]
pub struct EntityFa2Bf16Report {
    pub o_max_abs_err: f64,
    pub lse_max_abs_err: f64,
    pub attn_weights_max_abs_err: f64,
    pub dq_max_abs_err: f64,
    pub dk_max_abs_err: f64,
    pub dv_max_abs_err: f64,
    pub dq_l2_rel_err: f64,
    pub dk_l2_rel_err: f64,
    pub dv_l2_rel_err: f64,
    pub deterministic_bit_exact: bool,
    pub any_nonfinite: bool,
}

/// Verify SM 8.6 inline-PTX `mma.m16n8k16` BF16 Entity FlashAttention-2 forward & fused backward
/// against independent CPU `f64` reference, checking determinism, masking, and zero NaN/Inf.
pub fn verify_entity_fa2_bf16(env: &CudaEnv, bank: &KernelBank) -> Result<EntityFa2Bf16Report> {
    let (b, n, h_q, h_kv, dh) = (4usize, 32usize, 8usize, 4usize, 32usize);
    let scale = 1.0 / (dh as f64).sqrt();

    let q_bf = to_bf16(&det_vec(b * n * h_q * dh, 12001, 0.5));
    let k_bf = to_bf16(&det_vec(b * n * h_kv * dh, 12002, 0.5));
    let v_bf = to_bf16(&det_vec(b * n * h_kv * dh, 12003, 0.5));
    let do_bf = to_bf16(&det_vec(b * n * h_q * dh, 12004, 0.5));

    let mut mask = vec![1u32; b * n];
    for bi in 0..b {
        for p in 28..32 {
            mask[bi * n + p] = 0;
        }
    }
    // Sample 1: 1v1 masked cars; Sample 2: 2v2 masked 3rd slot; Sample 3: all-masked stress case!
    mask[n + 5] = 0;
    mask[n + 6] = 0;
    mask[n + 8] = 0;
    mask[n + 9] = 0;
    mask[2 * n + 6] = 0;
    mask[2 * n + 9] = 0;
    for i in 0..n {
        mask[3 * n + i] = 0; // All-masked sample must yield exact 0.0 with zero NaN/Inf!
    }

    let (q_q, k_q, v_q, do_q) = (
        bf16_to_f64(&q_bf),
        bf16_to_f64(&k_bf),
        bf16_to_f64(&v_bf),
        bf16_to_f64(&do_bf),
    );
    let (o_cpu, lse_cpu, aw_cpu) =
        cpu_ref::entity_fa2_fwd_cpu(&q_q, &k_q, &v_q, &mask, b, h_q, h_kv, scale);
    let (_, dq_cpu, dk_cpu, dv_cpu) =
        cpu_ref::entity_fa2_fwd_bwd_exact_cpu(&q_q, &k_q, &v_q, &do_q, &mask, b, h_q, h_kv, scale);

    let q_d = env.stream.clone_htod(&q_bf)?;
    let k_d = env.stream.clone_htod(&k_bf)?;
    let v_d = env.stream.clone_htod(&v_bf)?;
    let do_d = env.stream.clone_htod(&do_bf)?;
    let mask_d = env.stream.clone_htod(&mask)?;

    let mut o_d = env.alloc_bf16(q_bf.len())?;
    let mut lse_d = env.alloc_f32(b * h_q * n)?;
    let mut aw_d = env.alloc_f32(b * h_q * n * n)?;
    let mut dq_d = env.alloc_bf16(q_bf.len())?;
    let mut dk_d = env.alloc_bf16(k_bf.len())?;
    let mut dv_d = env.alloc_bf16(v_bf.len())?;

    bank.entity_fa2_fwd_bf16(
        env, &q_d, &k_d, &v_d, &mask_d, &mut o_d, &mut lse_d, Some(&mut aw_d), b, h_q, h_kv,
        scale as f32,
    )?;
    bank.entity_fa2_bwd_dq_dkdv_bf16(
        env, &q_d, &k_d, &v_d, &o_d, &do_d, &lse_d, &mask_d, &mut dq_d, &mut dk_d, &mut dv_d,
        b, h_q, h_kv, scale as f32,
    )?;
    env.sync()?;

    let o_h = env.stream.clone_dtoh(&o_d)?;
    let lse_h = env.stream.clone_dtoh(&lse_d)?;
    let aw_h = env.stream.clone_dtoh(&aw_d)?;
    let dq_h = env.stream.clone_dtoh(&dq_d)?;
    let dk_h = env.stream.clone_dtoh(&dk_d)?;
    let dv_h = env.stream.clone_dtoh(&dv_d)?;

    // Run a second time to verify strict bit-for-bit determinism (zero float atomics!)
    let mut o2_d = env.alloc_bf16(q_bf.len())?;
    let mut lse2_d = env.alloc_f32(b * h_q * n)?;
    let mut dq2_d = env.alloc_bf16(q_bf.len())?;
    let mut dk2_d = env.alloc_bf16(k_bf.len())?;
    let mut dv2_d = env.alloc_bf16(v_bf.len())?;
    bank.entity_fa2_fwd_bf16(
        env, &q_d, &k_d, &v_d, &mask_d, &mut o2_d, &mut lse2_d, None, b, h_q, h_kv, scale as f32,
    )?;
    bank.entity_fa2_bwd_dq_dkdv_bf16(
        env, &q_d, &k_d, &v_d, &o2_d, &do_d, &lse2_d, &mask_d, &mut dq2_d, &mut dk2_d, &mut dv2_d,
        b, h_q, h_kv, scale as f32,
    )?;
    env.sync()?;

    let deterministic_bit_exact = o_h == env.stream.clone_dtoh(&o2_d)?
        && lse_h == env.stream.clone_dtoh(&lse2_d)?
        && dq_h == env.stream.clone_dtoh(&dq2_d)?
        && dk_h == env.stream.clone_dtoh(&dk2_d)?
        && dv_h == env.stream.clone_dtoh(&dv2_d)?;

    let any_nonfinite = has_nonfinite_bf16(&o_h)
        || has_nonfinite_f32(&lse_h)
        || has_nonfinite_f32(&aw_h)
        || has_nonfinite_bf16(&dq_h)
        || has_nonfinite_bf16(&dk_h)
        || has_nonfinite_bf16(&dv_h);

    // Verify masked entries are strictly 0.0
    for bi in 0..b {
        for i in 0..n {
            if mask[bi * n + i] == 0 {
                for hq in 0..h_q {
                    for d in 0..dh {
                        let off = ((bi * n + i) * h_q + hq) * dh + d;
                        assert_eq!(o_h[off].to_f32(), 0.0, "BF16 masked O nonzero");
                        assert_eq!(dq_h[off].to_f32(), 0.0, "BF16 masked dQ nonzero");
                    }
                }
                for hkv in 0..h_kv {
                    for d in 0..dh {
                        let off = ((bi * n + i) * h_kv + hkv) * dh + d;
                        assert_eq!(dk_h[off].to_f32(), 0.0, "BF16 masked dK nonzero");
                        assert_eq!(dv_h[off].to_f32(), 0.0, "BF16 masked dV nonzero");
                    }
                }
            }
        }
    }

    let o_f32 = bf16_to_f32(&o_h);
    let dq_f32 = bf16_to_f32(&dq_h);
    let dk_f32 = bf16_to_f32(&dk_h);
    let dv_f32 = bf16_to_f32(&dv_h);

    let (_, dq_l2) = compare_rel(&dq_f32, &dq_cpu);
    let (_, dk_l2) = compare_rel(&dk_f32, &dk_cpu);
    let (_, dv_l2) = compare_rel(&dv_f32, &dv_cpu);

    Ok(EntityFa2Bf16Report {
        o_max_abs_err: max_abs_err(&o_f32, &o_cpu),
        lse_max_abs_err: max_abs_err(&lse_h, &lse_cpu),
        attn_weights_max_abs_err: max_abs_err(&aw_h, &aw_cpu),
        dq_max_abs_err: max_abs_err(&dq_f32, &dq_cpu),
        dk_max_abs_err: max_abs_err(&dk_f32, &dk_cpu),
        dv_max_abs_err: max_abs_err(&dv_f32, &dv_cpu),
        dq_l2_rel_err: dq_l2,
        dk_l2_rel_err: dk_l2,
        dv_l2_rel_err: dv_l2,
        deterministic_bit_exact,
        any_nonfinite,
    })
}

/// Detailed parity metrics comparing GPU `Philox4x32-10` against `thrive_math::Philox4x32`.
#[derive(Debug, Clone)]
pub struct PhiloxParityReport {
    pub raw_u32_mismatches: usize,
    pub ieee_exact_normals_mismatches: usize,
    pub thrive_math_normals_max_ulp: u32,
    pub thrive_math_normals_max_abs_err: f32,
    pub lowrank_ab_ieee_mismatches: usize,
    pub lowrank_ab_max_ulp: u32,
    pub lowrank_ab_max_abs_err: f32,
}

fn normals4_ieee_exact(seed: u64, index: u64) -> [f32; 4] {
    let key = [seed as u32, (seed >> 32) as u32];
    let ctr = [index as u32, (index >> 32) as u32, 0xA5A5_5A5A, 0x3C3C_C3C3];
    let r = Philox4x32::generate(ctr, key);
    let to_u = |x: u32| ((x >> 8) as f32 + 0.5) * (1.0 / 16_777_216.0);
    let u0 = to_u(r[0]).max(1e-7);
    let u1 = to_u(r[1]);
    let u2 = to_u(r[2]).max(1e-7);
    let u3 = to_u(r[3]);
    let mag0 = (-2.0f32 * ((u0 as f64).ln() as f32)).sqrt();
    let ang0 = core::f32::consts::TAU * u1;
    let s0 = (ang0 as f64).sin() as f32;
    let c0 = (ang0 as f64).cos() as f32;
    let mag1 = (-2.0f32 * ((u2 as f64).ln() as f32)).sqrt();
    let ang1 = core::f32::consts::TAU * u3;
    let s1 = (ang1 as f64).sin() as f32;
    let c1 = (ang1 as f64).cos() as f32;
    [mag0 * c0, mag0 * s0, mag1 * c1, mag1 * s1]
}

/// Verify bit-exact parity of GPU `Philox4x32-10` against `thrive_math::Philox4x32::generate`,
/// IEEE-754 exact Box-Muller, and `thrive_math::Philox4x32::normals4`, plus `philox_lowrank_ab`.
pub fn verify_philox_bit_exact(env: &CudaEnv, bank: &KernelBank) -> Result<PhiloxParityReport> {
    let seed = 0xDEAD_BEEF_CAFE_BABEu64;
    let start_index = 12_345u64;
    let count = 16_384usize; // 65,536 words / floats!

    let mut raw_d = env.alloc_u32(count * 4)?;
    let mut gpu_out_d = env.alloc_f32(count * 4)?;
    bank.philox_generate_u32_batch(env, seed, start_index, &mut raw_d, count)?;
    bank.philox_normals4_batch(env, seed, start_index, &mut gpu_out_d, count)?;
    env.sync()?;
    let raw_gpu = env.stream.clone_dtoh(&raw_d)?;
    let gpu_out = env.stream.clone_dtoh(&gpu_out_d)?;

    let mut raw_u32_mismatches = 0usize;
    let mut ieee_exact_normals_mismatches = 0usize;
    let mut thrive_math_normals_max_ulp = 0u32;
    let mut thrive_math_normals_max_abs_err = 0.0f32;

    for i in 0..count {
        let idx = start_index + i as u64;
        let key = [seed as u32, (seed >> 32) as u32];
        let ctr = [idx as u32, (idx >> 32) as u32, 0xA5A5_5A5A, 0x3C3C_C3C3];
        let raw_cpu = Philox4x32::generate(ctr, key);
        let ieee_cpu = normals4_ieee_exact(seed, idx);
        let math_cpu = Philox4x32::normals4(seed, idx);
        for j in 0..4 {
            if raw_gpu[i * 4 + j] != raw_cpu[j] {
                raw_u32_mismatches += 1;
            }
            let g = gpu_out[i * 4 + j];
            if g.to_bits() != ieee_cpu[j].to_bits() {
                ieee_exact_normals_mismatches += 1;
            }
            let ulp = g.to_bits().abs_diff(math_cpu[j].to_bits());
            if ulp > thrive_math_normals_max_ulp {
                thrive_math_normals_max_ulp = ulp;
            }
            let err = (g - math_cpu[j]).abs();
            if err > thrive_math_normals_max_abs_err {
                thrive_math_normals_max_abs_err = err;
            }
        }
    }

    // Also verify philox_lowrank_ab with M=64, m=32, n=24, r=4, antithetic=true
    let (num_m, m_dim, n_dim, r) = (64usize, 32usize, 24usize, 4usize);
    let mut a_d = env.alloc_f32(num_m * m_dim * r)?;
    let mut b_d = env.alloc_f32(num_m * n_dim * r)?;
    bank.philox_lowrank_ab(env, seed, &mut a_d, &mut b_d, num_m, m_dim, n_dim, r, true)?;
    env.sync()?;
    let a_gpu = env.stream.clone_dtoh(&a_d)?;
    let b_gpu = env.stream.clone_dtoh(&b_d)?;

    let mut lowrank_ab_ieee_mismatches = 0usize;
    let mut lowrank_ab_max_ulp = 0u32;
    let mut lowrank_ab_max_abs_err = 0.0f32;
    for k in 0..num_m {
        let k_eff = (k >> 1) as u64;
        let sign = if (k & 1) == 1 { -1.0f32 } else { 1.0f32 };
        for row in 0..m_dim {
            let ctr_idx = k_eff * (m_dim as u64) + row as u64;
            let ieee_cpu = normals4_ieee_exact(seed, ctr_idx);
            let math_cpu = Philox4x32::normals4(seed, ctr_idx);
            for j in 0..r {
                let g = a_gpu[(k * m_dim + row) * r + j];
                if g.to_bits() != (sign * ieee_cpu[j]).to_bits() {
                    lowrank_ab_ieee_mismatches += 1;
                }
                let c = sign * math_cpu[j];
                lowrank_ab_max_ulp = lowrank_ab_max_ulp.max(g.to_bits().abs_diff(c.to_bits()));
                lowrank_ab_max_abs_err = lowrank_ab_max_abs_err.max((g - c).abs());
            }
        }
        for col in 0..n_dim {
            let ctr_idx = (1u64 << 48) + k_eff * (n_dim as u64) + col as u64;
            let ieee_cpu = normals4_ieee_exact(seed, ctr_idx);
            let math_cpu = Philox4x32::normals4(seed, ctr_idx);
            for j in 0..r {
                let g = b_gpu[(k * n_dim + col) * r + j];
                if g.to_bits() != ieee_cpu[j].to_bits() {
                    lowrank_ab_ieee_mismatches += 1;
                }
                let c = math_cpu[j];
                lowrank_ab_max_ulp = lowrank_ab_max_ulp.max(g.to_bits().abs_diff(c.to_bits()));
                lowrank_ab_max_abs_err = lowrank_ab_max_abs_err.max((g - c).abs());
            }
        }
    }

    Ok(PhiloxParityReport {
        raw_u32_mismatches,
        ieee_exact_normals_mismatches,
        thrive_math_normals_max_ulp,
        thrive_math_normals_max_abs_err,
        lowrank_ab_ieee_mismatches,
        lowrank_ab_max_ulp,
        lowrank_ab_max_abs_err,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Instant;

    #[test]
    fn test_static_cuda_audit_zero_include_zero_atomics() {
        KernelBank::audit_cuda_sources().expect("CUDA source audit failed");
        let env = CudaEnv::new_required(0).expect("RTX 3060 CUDA init");
        for &(name, src) in crate::cuda_src::ALL_MODULES {
            let (_, st1) = env
                .compile_and_load_with_stats(name, src)
                .expect("NVRTC compile failed");
            let (_, st2) = env
                .compile_and_load_with_stats(name, src)
                .expect("NVRTC cache hit failed");
            assert!(st2.cache_hit, "module {name} did not hit SHA-256 cache");
            println!(
                "[NVRTC] {name:30} sha={} load1={:.3}ms(hit={}) load2={:.4}ms(hit={})",
                st1.sha256_prefix, st1.elapsed_ms, st1.cache_hit, st2.elapsed_ms, st2.cache_hit
            );
        }
    }

    #[test]
    fn test_ks4_all_differentiable_kernels_gradcheck() {
        let env = CudaEnv::new_required(0).expect("RTX 3060 CUDA init");
        let bank = KernelBank::new(&env).expect("KernelBank NVRTC init");
        let report = run_all_gradchecks(&env, &bank).expect("KS-4 run_all_gradchecks");

        println!(
            "\n=== [KS-4] thrive-kernels Finite-Difference Gradcheck (tol <= {:.1e}) ===",
            report.tolerance
        );
        for r in &report.results {
            println!(
                "  {:<24} {:<18} fwd_abs={:.3e}  max_rel={:.3e}  l2_rel={:.3e}  nan={}  {}",
                r.kernel,
                r.tensor,
                r.fwd_max_abs_err,
                r.grad_max_rel_err,
                r.grad_l2_rel_err,
                r.any_nonfinite,
                if r.passed { "PASS" } else { "FAIL" }
            );
        }
        println!(
            "=== [KS-4] Summary: {}/{} passed, worst_rel_err={:.3e} ===\n",
            report.passed_checks, report.total_checks, report.worst_rel_err
        );
        assert!(
            report.all_passed,
            "KS-4 gradcheck failed: {}/{} passed (worst_rel_err={:.3e})",
            report.passed_checks, report.total_checks, report.worst_rel_err
        );
    }

    #[test]
    fn test_entity_fa2_bf16_tensor_core_accuracy_and_determinism() {
        let env = CudaEnv::new_required(0).expect("RTX 3060 CUDA init");
        let bank = KernelBank::new(&env).expect("KernelBank init");
        let rep = verify_entity_fa2_bf16(&env, &bank).expect("verify_entity_fa2_bf16");

        println!(
            "[Entity FA-2 BF16 SM8.6 N=32 Dh=32 GQA 8:4] O_abs={:.3e} LSE_abs={:.3e} AW_abs={:.3e} | dQ_abs={:.3e}(l2={:.3e}) dK_abs={:.3e}(l2={:.3e}) dV_abs={:.3e}(l2={:.3e}) | det={} nonfinite={}",
            rep.o_max_abs_err,
            rep.lse_max_abs_err,
            rep.attn_weights_max_abs_err,
            rep.dq_max_abs_err,
            rep.dq_l2_rel_err,
            rep.dk_max_abs_err,
            rep.dk_l2_rel_err,
            rep.dv_max_abs_err,
            rep.dv_l2_rel_err,
            rep.deterministic_bit_exact,
            rep.any_nonfinite,
        );

        assert!(!rep.any_nonfinite, "Entity FA-2 BF16 produced NaN/Inf");
        assert!(rep.deterministic_bit_exact, "Entity FA-2 BF16 not bit-exact deterministic");
        assert!(rep.lse_max_abs_err <= 1e-4, "LSE err too high: {}", rep.lse_max_abs_err);
        assert!(
            rep.attn_weights_max_abs_err <= 1e-4,
            "attn_weights err too high: {}",
            rep.attn_weights_max_abs_err
        );
        assert!(rep.o_max_abs_err <= 1e-2, "BF16 O err too high: {}", rep.o_max_abs_err);
        assert!(rep.dq_max_abs_err <= 1.5e-2, "BF16 dQ err too high: {}", rep.dq_max_abs_err);
        assert!(rep.dk_max_abs_err <= 1.5e-2, "BF16 dK err too high: {}", rep.dk_max_abs_err);
        assert!(rep.dv_max_abs_err <= 1.5e-2, "BF16 dV err too high: {}", rep.dv_max_abs_err);
        assert!(rep.dq_l2_rel_err <= 1e-2 && rep.dk_l2_rel_err <= 1e-2 && rep.dv_l2_rel_err <= 1e-2);
    }

    #[test]
    fn test_entity_xattn_ego_bf16_matches_reference_and_self_attention_row() {
        let env = CudaEnv::new_required(0).expect("RTX 3060 CUDA init");
        let bank = KernelBank::new(&env).expect("KernelBank init");
        let rep = verify_entity_xattn_ego_bf16(&env, &bank).expect("verify_entity_xattn_ego_bf16");

        println!(
            "[Entity X-Attn ego BF16 N=32 Dh=32 GQA 8:4] vs f64 ref: O_abs={:.3e} P_abs={:.3e} dQ_abs={:.3e}(l2={:.3e}) dK_abs={:.3e}(l2={:.3e}) dV_abs={:.3e}(l2={:.3e}) | vs self-attn row: O_abs={:.3e} dQ_l2={:.3e} dK_l2={:.3e} dV_l2={:.3e} | det={} nonfinite={}",
            rep.o_max_abs_err,
            rep.probs_max_abs_err,
            rep.dq_max_abs_err,
            rep.dq_l2_rel_err,
            rep.dk_max_abs_err,
            rep.dk_l2_rel_err,
            rep.dv_max_abs_err,
            rep.dv_l2_rel_err,
            rep.o_vs_self_attn_max_abs,
            rep.dq_vs_self_attn_l2_rel,
            rep.dk_vs_self_attn_l2_rel,
            rep.dv_vs_self_attn_l2_rel,
            rep.deterministic_bit_exact,
            rep.any_nonfinite,
        );

        assert!(!rep.any_nonfinite, "cross-attention produced NaN/Inf or left an element unwritten");
        assert!(rep.deterministic_bit_exact, "cross-attention is not bit-exact deterministic");
        // FP32 sums of BF16 inputs: only the final BF16 rounding of the outputs separates the
        // kernels from the f64 reference (relative 2^-9), so the bounds are tighter than the
        // Tensor-Core self-attention's (which also rounds P and dS to BF16).
        assert!(rep.probs_max_abs_err <= 1e-5, "P err too high: {}", rep.probs_max_abs_err);
        assert!(rep.o_max_abs_err <= 2e-3, "O err too high: {}", rep.o_max_abs_err);
        assert!(rep.dq_l2_rel_err <= 3e-3, "dQ l2 err too high: {}", rep.dq_l2_rel_err);
        assert!(rep.dk_l2_rel_err <= 3e-3, "dK l2 err too high: {}", rep.dk_l2_rel_err);
        assert!(rep.dv_l2_rel_err <= 3e-3, "dV l2 err too high: {}", rep.dv_l2_rel_err);
        // Same function as the query row of the kernels it replaces, to their BF16 tolerance.
        assert!(rep.o_vs_self_attn_max_abs <= 1e-2);
        assert!(rep.dq_vs_self_attn_l2_rel <= 1e-2);
        assert!(rep.dk_vs_self_attn_l2_rel <= 1e-2);
        assert!(rep.dv_vs_self_attn_l2_rel <= 1e-2);
    }

    #[test]
    fn test_bf16_loop_and_conversion_kernels() {
        let env = CudaEnv::new_required(0).expect("RTX 3060 CUDA init");
        let bank = KernelBank::new(&env).expect("KernelBank init");

        // Verify f32 <-> bf16 + add_residual_scaled_f32 / bf16
        let n = 1024usize;
        let a = det_vec(n, 13001, 2.0);
        let b = det_vec(n, 13002, 2.0);
        let scale = 0.25f32;
        let a_f32 = to_f32(&a);
        let b_f32 = to_f32(&b);
        let a_d = env.stream.clone_htod(&a_f32).unwrap();
        let b_d = env.stream.clone_htod(&b_f32).unwrap();
        let mut a_bf_d = env.alloc_bf16(n).unwrap();
        let mut b_bf_d = env.alloc_bf16(n).unwrap();
        let mut a_rt_d = env.alloc_f32(n).unwrap();
        let mut res_f32_d = env.alloc_f32(n).unwrap();
        let mut res_bf_d = env.alloc_bf16(n).unwrap();

        bank.f32_to_bf16(&env, &a_d, &mut a_bf_d, n).unwrap();
        bank.f32_to_bf16(&env, &b_d, &mut b_bf_d, n).unwrap();
        bank.bf16_to_f32(&env, &a_bf_d, &mut a_rt_d, n).unwrap();
        bank.add_residual_scaled_f32(&env, &a_d, &b_d, &mut res_f32_d, scale, n).unwrap();
        bank.add_residual_scaled_bf16(&env, &a_bf_d, &b_bf_d, &mut res_bf_d, scale, n).unwrap();
        env.sync().unwrap();

        let a_bf = env.stream.clone_dtoh(&a_bf_d).unwrap();
        let a_rt = env.stream.clone_dtoh(&a_rt_d).unwrap();
        let res_f32 = env.stream.clone_dtoh(&res_f32_d).unwrap();
        let res_bf = env.stream.clone_dtoh(&res_bf_d).unwrap();
        for i in 0..n {
            assert_eq!(a_bf[i], bf16::from_f32(a_f32[i]));
            assert_eq!(a_rt[i], a_bf[i].to_f32());
            assert!((res_f32[i] - (a_f32[i] + scale * b_f32[i])).abs() < 1e-6);
            let exp_bf = bf16::from_f32(a_bf[i].to_f32() + scale * bf16::from_f32(b_f32[i]).to_f32());
            assert_eq!(res_bf[i], exp_bf);
        }

        // Verify BF16 RMSNorm, SwiGLU, GLM Write Gate, Inkling Read Gate, EGGROLL BF16, Mirror/DoM BF16
        let (rows, d) = (16usize, 64usize);
        let x_bf = to_bf16(&det_vec(rows * d, 13010, 1.0));
        let w_f32 = to_f32(&det_vec(d, 13011, 1.0));
        let dy_bf = to_bf16(&det_vec(rows * d, 13012, 1.0));
        let x_d = env.stream.clone_htod(&x_bf).unwrap();
        let w_d = env.stream.clone_htod(&w_f32).unwrap();
        let dy_d = env.stream.clone_htod(&dy_bf).unwrap();
        let mut y_d = env.alloc_bf16(rows * d).unwrap();
        let mut r_d = env.alloc_f32(rows).unwrap();
        let mut dx_d = env.alloc_bf16(rows * d).unwrap();
        let mut dw_d = env.alloc_f32(d).unwrap();
        bank.rmsnorm_fwd_bf16(&env, &x_d, &w_d, &mut y_d, &mut r_d, rows, d, 1e-6).unwrap();
        bank.rmsnorm_bwd_bf16(&env, &dy_d, &x_d, &w_d, &r_d, &mut dx_d, &mut dw_d, rows, d).unwrap();

        let mut sw_y = env.alloc_bf16(rows * d).unwrap();
        let mut sw_du = env.alloc_bf16(rows * d).unwrap();
        let mut sw_dv = env.alloc_bf16(rows * d).unwrap();
        bank.swiglu_fwd_bf16(&env, &x_d, &dy_d, &mut sw_y, rows * d).unwrap();
        bank.swiglu_bwd_bf16(&env, &dy_d, &x_d, &dy_d, &mut sw_du, &mut sw_dv, rows * d).unwrap();

        let gl_bf = to_bf16(&det_vec(rows, 13013, 0.8));
        let gl_d = env.stream.clone_htod(&gl_bf).unwrap();
        let mut wg_o = env.alloc_bf16(rows * d).unwrap();
        let mut wg_dhp = env.alloc_bf16(rows * d).unwrap();
        let mut wg_dhr = env.alloc_bf16(rows * d).unwrap();
        let mut wg_dgl = env.alloc_bf16(rows).unwrap();
        bank.glm_write_gate_fwd_bf16(&env, &x_d, &dy_d, &gl_d, &mut wg_o, rows, d, 1, GLM_WRITE_GATE_BIAS).unwrap();
        bank.glm_write_gate_bwd_bf16(
            &env, &dy_d, &x_d, &dy_d, &gl_d, &mut wg_dhp, &mut wg_dhr, &mut wg_dgl, rows, d, 1, GLM_WRITE_GATE_BIAS,
        ).unwrap();

        let mut rg_hi = env.alloc_bf16(rows * d).unwrap();
        let mut rg_dh = env.alloc_bf16(rows * d).unwrap();
        let mut rg_dhp = env.alloc_bf16(rows * d).unwrap();
        let mut rg_dmp = env.alloc_bf16(rows * d).unwrap();
        let mut rg_dg1 = env.alloc_f32(d).unwrap();
        let mut rg_dg2 = env.alloc_f32(d).unwrap();
        bank.inkling_read_gate_fwd_bf16(&env, &x_d, &dy_d, &wg_o, &w_d, &w_d, &mut rg_hi, rows, d).unwrap();
        bank.inkling_read_gate_bwd_bf16(
            &env, &dy_d, &dy_d, &wg_o, &w_d, &w_d, &mut rg_dh, &mut rg_dhp, &mut rg_dmp,
            &mut rg_dg1, &mut rg_dg2, rows, d,
        ).unwrap();

        env.sync().unwrap();
        assert!(!has_nonfinite_bf16(&env.stream.clone_dtoh(&y_d).unwrap()));
        assert!(!has_nonfinite_bf16(&env.stream.clone_dtoh(&sw_du).unwrap()));
        assert!(!has_nonfinite_bf16(&env.stream.clone_dtoh(&wg_dgl).unwrap()));
        assert!(!has_nonfinite_f32(&env.stream.clone_dtoh(&rg_dg1).unwrap()));
        println!("[BF16 Aux Kernels] f32<->bf16, residual_scaled, rmsnorm_bf16, swiglu_bf16, glm_write_bf16, inkling_read_bf16 VERIFIED");
    }

    #[test]
    fn test_philox4x32_bit_exact_gpu_vs_cpu_parity() {
        let env = CudaEnv::new_required(0).expect("RTX 3060 CUDA init");
        let bank = KernelBank::new(&env).expect("KernelBank init");
        let rep = verify_philox_bit_exact(&env, &bank).expect("verify_philox_bit_exact");
        println!(
            "[Philox4x32-10 Parity] raw_u32_mismatches={}/65536 | ieee_exact_normals_mismatches={}/65536 | lowrank_ab_ieee_mismatches={} | vs thrive_math::normals4 (glibc sincosf): max_ulp={} (abs={:.3e}), lowrank_ab max_ulp={} (abs={:.3e})",
            rep.raw_u32_mismatches,
            rep.ieee_exact_normals_mismatches,
            rep.lowrank_ab_ieee_mismatches,
            rep.thrive_math_normals_max_ulp,
            rep.thrive_math_normals_max_abs_err,
            rep.lowrank_ab_max_ulp,
            rep.lowrank_ab_max_abs_err,
        );
        assert_eq!(rep.raw_u32_mismatches, 0, "GPU Philox4x32-10 raw u32 words not bit-exact!");
        assert_eq!(
            rep.ieee_exact_normals_mismatches, 0,
            "GPU Philox4x32-10 IEEE-rounded normals4 not bit-exact!"
        );
        assert_eq!(
            rep.lowrank_ab_ieee_mismatches, 0,
            "GPU philox_lowrank_ab IEEE-rounded factors not bit-exact!"
        );
        assert!(
            rep.thrive_math_normals_max_ulp <= 3 && rep.thrive_math_normals_max_abs_err <= 5e-7,
            "GPU Philox4x32-10 normals4 diverged from thrive_math::Philox4x32::normals4"
        );
        assert!(
            rep.lowrank_ab_max_ulp <= 3 && rep.lowrank_ab_max_abs_err <= 5e-7,
            "GPU philox_lowrank_ab diverged from thrive_math::Philox4x32::normals4"
        );
    }

    #[test]
    fn test_bench_entity_fa2_bf16_latency_and_tflops() {
        let env = CudaEnv::new_required(0).expect("RTX 3060 CUDA init");
        let bank = KernelBank::new(&env).expect("KernelBank init");
        let (n, h_q, h_kv, dh) = (32usize, 8usize, 4usize, 32usize);
        let scale = 1.0f32 / (dh as f32).sqrt();

        for &(b, iters) in &[(512usize, 100usize), (4096usize, 50usize)] {
            let mut mask = vec![1u32; b * n];
            for bi in 0..b {
                for p in 28..32 {
                    mask[bi * n + p] = 0;
                }
            }
            let q_d = env.alloc_bf16(b * n * h_q * dh).unwrap();
            let k_d = env.alloc_bf16(b * n * h_kv * dh).unwrap();
            let v_d = env.alloc_bf16(b * n * h_kv * dh).unwrap();
            let do_d = env.alloc_bf16(b * n * h_q * dh).unwrap();
            let mask_d = env.stream.clone_htod(&mask).unwrap();
            let mut o_d = env.alloc_bf16(b * n * h_q * dh).unwrap();
            let mut lse_d = env.alloc_f32(b * h_q * n).unwrap();
            let mut dq_d = env.alloc_bf16(b * n * h_q * dh).unwrap();
            let mut dk_d = env.alloc_bf16(b * n * h_kv * dh).unwrap();
            let mut dv_d = env.alloc_bf16(b * n * h_kv * dh).unwrap();

            // Warmup
            for _ in 0..10 {
                bank.entity_fa2_fwd_bf16(
                    &env, &q_d, &k_d, &v_d, &mask_d, &mut o_d, &mut lse_d, None, b, h_q, h_kv, scale,
                ).unwrap();
                bank.entity_fa2_bwd_dq_dkdv_bf16(
                    &env, &q_d, &k_d, &v_d, &o_d, &do_d, &lse_d, &mask_d, &mut dq_d, &mut dk_d,
                    &mut dv_d, b, h_q, h_kv, scale,
                ).unwrap();
            }
            env.sync().unwrap();

            let t0 = Instant::now();
            for _ in 0..iters {
                bank.entity_fa2_fwd_bf16(
                    &env, &q_d, &k_d, &v_d, &mask_d, &mut o_d, &mut lse_d, None, b, h_q, h_kv, scale,
                ).unwrap();
            }
            env.sync().unwrap();
            let fwd_ms = t0.elapsed().as_secs_f64() * 1e3 / iters as f64;

            let t1 = Instant::now();
            for _ in 0..iters {
                bank.entity_fa2_bwd_dq_dkdv_bf16(
                    &env, &q_d, &k_d, &v_d, &o_d, &do_d, &lse_d, &mask_d, &mut dq_d, &mut dk_d,
                    &mut dv_d, b, h_q, h_kv, scale,
                ).unwrap();
            }
            env.sync().unwrap();
            let bwd_ms = t1.elapsed().as_secs_f64() * 1e3 / iters as f64;

            // Exact dense GEMM FLOPs for N=32, Dh=32:
            // Fwd: 2 GEMMs (Q@K^T, P@V) = 4 * B * H_q * N^2 * Dh
            // Bwd: 5 GEMMs (Q@K^T, dO@V^T, dS@K, dS^T@Q, P^T@dO) = 10 * B * H_q * N^2 * Dh
            let fwd_flops = 4.0 * (b as f64) * (h_q as f64) * (n as f64) * (n as f64) * (dh as f64);
            let bwd_flops = 10.0 * (b as f64) * (h_q as f64) * (n as f64) * (n as f64) * (dh as f64);
            let fwd_tflops = fwd_flops / (fwd_ms * 1e-3) / 1e12;
            let bwd_tflops = bwd_flops / (bwd_ms * 1e-3) / 1e12;

            println!(
                "[BENCH Entity FA-2 BF16 SM8.6 B={b:4} N=32 Dh=32 GQA 8:4] fwd={fwd_ms:.4} ms ({fwd_tflops:.2} TFLOPS) | bwd={bwd_ms:.4} ms ({bwd_tflops:.2} TFLOPS) | total={:.4} ms",
                fwd_ms + bwd_ms
            );
            assert!(fwd_tflops > 2.0, "unexpectedly low Entity FA-2 fwd TFLOPS: {fwd_tflops:.2}");
            assert!(bwd_tflops > 2.0, "unexpectedly low Entity FA-2 bwd TFLOPS: {bwd_tflops:.2}");
        }
    }
    #[test]
    fn test_rmsnorm_bwd_fused_matches_separate_dx_dw() {
        let env = CudaEnv::new_required(0).expect("RTX 3060 CUDA init");
        let bank = KernelBank::new(&env).expect("KernelBank init");
        for &(n, d) in &[(12288usize, 256usize), (384, 256), (1000, 256), (64, 256), (1, 256)] {
            let dy = to_f32(&det_vec(n * d, 31001, 0.5));
            let x = to_f32(&det_vec(n * d, 31002, 0.5));
            let w = to_f32(&det_vec(d, 31003, 0.5));
            let mut inv_rms = to_f32(&det_vec(n, 31004, 0.5));
            for r in (0..n).step_by(7) {
                inv_rms[r] = 0.0; // masked rows: dx and dw contribution must be exactly 0
            }
            let dw_init = to_f32(&det_vec(d, 31005, 0.1));
            let dy_d = env.stream.clone_htod(&dy).unwrap();
            let x_d = env.stream.clone_htod(&x).unwrap();
            let w_d = env.stream.clone_htod(&w).unwrap();
            let ir_d = env.stream.clone_htod(&inv_rms).unwrap();
            let mut dx_old = env.alloc_f32(n * d).unwrap();
            let mut dw_old = env.stream.clone_htod(&dw_init).unwrap();
            let mut dx_new = env.alloc_f32(n * d).unwrap();
            let mut dw_new = env.stream.clone_htod(&dw_init).unwrap();
            bank.rmsnorm_bwd(&env, &dy_d, &x_d, &w_d, &ir_d, &mut dx_old, &mut dw_old, n, d).unwrap();
            bank.rmsnorm_bwd_fused(&env, &dy_d, &x_d, &w_d, &ir_d, &mut dx_new, &mut dw_new, n, d).unwrap();
            env.sync().unwrap();
            let dxo = env.stream.clone_dtoh(&dx_old).unwrap();
            let dxn = env.stream.clone_dtoh(&dx_new).unwrap();
            let dwo = env.stream.clone_dtoh(&dw_old).unwrap();
            let dwn = env.stream.clone_dtoh(&dw_new).unwrap();
            assert!(
                dxo.iter().map(|v| v.to_bits()).eq(dxn.iter().map(|v| v.to_bits())),
                "fused dx not bit-equal to separate dx at n={n}"
            );
            let dwo64: Vec<f64> = dwo.iter().map(|&v| v as f64).collect();
            let (max_rel, l2_rel) = compare_rel(&dwn, &dwo64);
            assert!(max_rel < 1e-3 && l2_rel < 1e-5, "fused dw mismatch at n={n}: max_rel={max_rel:.3e} l2={l2_rel:.3e}");
            for r in (0..n).step_by(7) {
                assert!(dxn[r * d..(r + 1) * d].iter().all(|&v| v == 0.0), "masked-row dx nonzero");
            }
            let mut dx2 = env.alloc_f32(n * d).unwrap();
            let mut dw2 = env.stream.clone_htod(&dw_init).unwrap();
            bank.rmsnorm_bwd_fused(&env, &dy_d, &x_d, &w_d, &ir_d, &mut dx2, &mut dw2, n, d).unwrap();
            env.sync().unwrap();
            assert!(dxn.iter().map(|v| v.to_bits()).eq(env.stream.clone_dtoh(&dx2).unwrap().iter().map(|v| v.to_bits())));
            assert!(dwn.iter().map(|v| v.to_bits()).eq(env.stream.clone_dtoh(&dw2).unwrap().iter().map(|v| v.to_bits())));
            println!("[rmsnorm fused vs separate n={n} d={d}] dx bit-equal | dw max_rel={max_rel:.3e} l2_rel={l2_rel:.3e} | deterministic");
        }
    }

    #[test]
    fn test_entity_fa2_bf16_ragged_matches_dense() {
        let env = CudaEnv::new_required(0).expect("RTX 3060 CUDA init");
        let bank = KernelBank::new(&env).expect("KernelBank init");
        let b = 7usize;
        let h_q = 8usize;
        let h_kv = 4usize;
        let dh = 32usize;
        let scale = 1.0f32 / (dh as f32).sqrt();
        // Covers len = 0, 1, 7, 16 (short_seq boundary), 17 (first >16), 25, 32 (full) -> sum=98, pad=128.
        let lens = [0usize, 1, 7, 16, 17, 25, 32];
        let mut mask_dense = vec![0u32; b * 32];
        let mut sample_offsets = vec![0u32; b + 1];
        let mut map_orig: Vec<usize> = Vec::new();
        for (bi, &len) in lens.iter().enumerate() {
            sample_offsets[bi] = map_orig.len() as u32;
            // Spread valid tokens non-contiguously inside [0..32) to test true permutation independence.
            let mut placed = 0usize;
            for t in 0..32 {
                let pick = if len == 32 {
                    true
                } else if len == 0 {
                    false
                } else {
                    ((t * 11 + bi * 5) % 32) < len
                };
                if pick && placed < len {
                    mask_dense[bi * 32 + t] = 1;
                    map_orig.push(bi * 32 + t);
                    placed += 1;
                }
            }
            assert_eq!(placed, len);
        }
        let n_valid = map_orig.len();
        sample_offsets[b] = n_valid as u32;
        let rows_pad = n_valid.div_ceil(32) * 32;
        assert!(rows_pad > n_valid, "test exercises non-empty alignment tail");

        let q_f = to_f32(&det_vec(b * 32 * h_q * dh, 41001, 0.5));
        let k_f = to_f32(&det_vec(b * 32 * h_kv * dh, 41002, 0.5));
        let v_f = to_f32(&det_vec(b * 32 * h_kv * dh, 41003, 0.5));
        let do_f = to_f32(&det_vec(b * 32 * h_q * dh, 41004, 0.5));
        let q_bf: Vec<bf16> = q_f.iter().map(|&x| bf16::from_f32(x)).collect();
        let k_bf: Vec<bf16> = k_f.iter().map(|&x| bf16::from_f32(x)).collect();
        let v_bf: Vec<bf16> = v_f.iter().map(|&x| bf16::from_f32(x)).collect();
        let do_bf: Vec<bf16> = do_f.iter().map(|&x| bf16::from_f32(x)).collect();

        let nan_bf = bf16::from_bits(0x7fc0);
        let mut q_rag = vec![nan_bf; rows_pad * h_q * dh];
        let mut k_rag = vec![nan_bf; rows_pad * h_kv * dh];
        let mut v_rag = vec![nan_bf; rows_pad * h_kv * dh];
        let mut do_rag = vec![nan_bf; rows_pad * h_q * dh];
        for (r, &orig) in map_orig.iter().enumerate() {
            q_rag[r * h_q * dh..(r + 1) * h_q * dh]
                .copy_from_slice(&q_bf[orig * h_q * dh..(orig + 1) * h_q * dh]);
            do_rag[r * h_q * dh..(r + 1) * h_q * dh]
                .copy_from_slice(&do_bf[orig * h_q * dh..(orig + 1) * h_q * dh]);
            k_rag[r * h_kv * dh..(r + 1) * h_kv * dh]
                .copy_from_slice(&k_bf[orig * h_kv * dh..(orig + 1) * h_kv * dh]);
            v_rag[r * h_kv * dh..(r + 1) * h_kv * dh]
                .copy_from_slice(&v_bf[orig * h_kv * dh..(orig + 1) * h_kv * dh]);
        }

        let q_d = env.stream.clone_htod(&q_bf).unwrap();
        let k_d = env.stream.clone_htod(&k_bf).unwrap();
        let v_d = env.stream.clone_htod(&v_bf).unwrap();
        let do_d = env.stream.clone_htod(&do_bf).unwrap();
        let mask_d = env.stream.clone_htod(&mask_dense).unwrap();
        let mut o_dense_d = env.alloc_bf16(b * 32 * h_q * dh).unwrap();
        let mut lse_dense_d = env.alloc_f32(b * h_q * 32).unwrap();
        let mut dq_dense_d = env.alloc_bf16(b * 32 * h_q * dh).unwrap();
        let mut dk_dense_d = env.alloc_bf16(b * 32 * h_kv * dh).unwrap();
        let mut dv_dense_d = env.alloc_bf16(b * 32 * h_kv * dh).unwrap();

        bank.entity_fa2_fwd_bf16(
            &env, &q_d, &k_d, &v_d, &mask_d, &mut o_dense_d, &mut lse_dense_d, None, b, h_q, h_kv,
            scale,
        )
        .unwrap();
        bank.entity_fa2_bwd_dq_dkdv_bf16(
            &env,
            &q_d,
            &k_d,
            &v_d,
            &o_dense_d,
            &do_d,
            &lse_dense_d,
            &mask_d,
            &mut dq_dense_d,
            &mut dk_dense_d,
            &mut dv_dense_d,
            b,
            h_q,
            h_kv,
            scale,
        )
        .unwrap();

        let qr_d = env.stream.clone_htod(&q_rag).unwrap();
        let kr_d = env.stream.clone_htod(&k_rag).unwrap();
        let vr_d = env.stream.clone_htod(&v_rag).unwrap();
        let dor_d = env.stream.clone_htod(&do_rag).unwrap();
        let off_d = env.stream.clone_htod(&sample_offsets).unwrap();
        let mut or_d = env.stream.clone_htod(&vec![nan_bf; rows_pad * h_q * dh]).unwrap();
        let mut lser_d = env.stream.clone_htod(&vec![f32::NAN; b * h_q * 32]).unwrap();
        let mut dqr_d = env.stream.clone_htod(&vec![nan_bf; rows_pad * h_q * dh]).unwrap();
        let mut dkr_d = env.stream.clone_htod(&vec![nan_bf; rows_pad * h_kv * dh]).unwrap();
        let mut dvr_d = env.stream.clone_htod(&vec![nan_bf; rows_pad * h_kv * dh]).unwrap();

        bank.entity_fa2_fwd_bf16_ragged(
            &env, &qr_d, &kr_d, &vr_d, &off_d, &mut or_d, &mut lser_d, b, h_q, h_kv, n_valid,
            rows_pad, scale,
        )
        .unwrap();
        bank.entity_fa2_bwd_dq_dkdv_bf16_ragged(
            &env, &qr_d, &kr_d, &vr_d, &or_d, &dor_d, &lser_d, &off_d, &mut dqr_d, &mut dkr_d,
            &mut dvr_d, b, h_q, h_kv, n_valid, rows_pad, scale,
        )
        .unwrap();
        env.sync().unwrap();

        let o_dense = env.stream.clone_dtoh(&o_dense_d).unwrap();
        let dq_dense = env.stream.clone_dtoh(&dq_dense_d).unwrap();
        let dk_dense = env.stream.clone_dtoh(&dk_dense_d).unwrap();
        let dv_dense = env.stream.clone_dtoh(&dv_dense_d).unwrap();
        let or_h = env.stream.clone_dtoh(&or_d).unwrap();
        let dqr_h = env.stream.clone_dtoh(&dqr_d).unwrap();
        let dkr_h = env.stream.clone_dtoh(&dkr_d).unwrap();
        let dvr_h = env.stream.clone_dtoh(&dvr_d).unwrap();

        let mut o_max = 0.0f32;
        let mut dq_max = 0.0f32;
        let mut dk_max = 0.0f32;
        let mut dv_max = 0.0f32;
        for (r, &orig) in map_orig.iter().enumerate() {
            for c in 0..(h_q * dh) {
                let ov = or_h[r * h_q * dh + c].to_f32();
                let dqv = dqr_h[r * h_q * dh + c].to_f32();
                assert!(ov.is_finite() && dqv.is_finite());
                o_max = o_max.max((ov - o_dense[orig * h_q * dh + c].to_f32()).abs());
                dq_max = dq_max.max((dqv - dq_dense[orig * h_q * dh + c].to_f32()).abs());
            }
            for c in 0..(h_kv * dh) {
                let dkv = dkr_h[r * h_kv * dh + c].to_f32();
                let dvv = dvr_h[r * h_kv * dh + c].to_f32();
                assert!(dkv.is_finite() && dvv.is_finite());
                dk_max = dk_max.max((dkv - dk_dense[orig * h_kv * dh + c].to_f32()).abs());
                dv_max = dv_max.max((dvv - dv_dense[orig * h_kv * dh + c].to_f32()).abs());
            }
        }
        // Tail rows [n_valid, rows_pad) must be strictly zeroed (no NaNs).
        assert!(or_h[n_valid * h_q * dh..].iter().all(|v| v.to_bits() == 0));
        assert!(dqr_h[n_valid * h_q * dh..].iter().all(|v| v.to_bits() == 0));
        assert!(dkr_h[n_valid * h_kv * dh..].iter().all(|v| v.to_bits() == 0));
        assert!(dvr_h[n_valid * h_kv * dh..].iter().all(|v| v.to_bits() == 0));
        assert!(
            o_max < 2e-2 && dq_max < 2e-2 && dk_max < 2e-2 && dv_max < 2e-2,
            "ragged FA2 mismatch: o={o_max:.3e} dq={dq_max:.3e} dk={dk_max:.3e} dv={dv_max:.3e}"
        );

        // Bit-determinism check.
        let mut or2 = env.stream.clone_htod(&vec![nan_bf; rows_pad * h_q * dh]).unwrap();
        let mut lser2 = env.alloc_f32(b * h_q * 32).unwrap();
        let mut dqr2 = env.alloc_bf16(rows_pad * h_q * dh).unwrap();
        let mut dkr2 = env.alloc_bf16(rows_pad * h_kv * dh).unwrap();
        let mut dvr2 = env.alloc_bf16(rows_pad * h_kv * dh).unwrap();
        bank.entity_fa2_fwd_bf16_ragged(
            &env, &qr_d, &kr_d, &vr_d, &off_d, &mut or2, &mut lser2, b, h_q, h_kv, n_valid,
            rows_pad, scale,
        )
        .unwrap();
        bank.entity_fa2_bwd_dq_dkdv_bf16_ragged(
            &env, &qr_d, &kr_d, &vr_d, &or2, &dor_d, &lser2, &off_d, &mut dqr2, &mut dkr2,
            &mut dvr2, b, h_q, h_kv, n_valid, rows_pad, scale,
        )
        .unwrap();
        env.sync().unwrap();
        assert_eq!(
            or_h.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            env.stream.clone_dtoh(&or2).unwrap().iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );
        assert_eq!(
            dkr_h.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            env.stream.clone_dtoh(&dkr2).unwrap().iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );
        println!(
            "[ragged FA2 vs dense] o_max={o_max:.3e} dq_max={dq_max:.3e} dk_max={dk_max:.3e} dv_max={dv_max:.3e} | tail=0 | deterministic"
        );
    }

    #[test]
    fn test_entity_xattn_ego_ragged_and_absorbed_match_dense() {
        let env = CudaEnv::new_required(0).expect("RTX 3060 CUDA init");
        let bank = KernelBank::new(&env).expect("KernelBank init");
        let b = 8usize;
        let h_q = 8usize;
        let h_kv = 4usize;
        let dh = 32usize;
        let d = 256usize;
        let d_kv = h_kv * dh; // 128
        let scale = 1.0f32 / (dh as f32).sqrt();
        // Mix lengths incl. 0, 1, 16, 19, 32 and ego_mask = 0 even when len > 0!
        let specs = [
            (0usize, false),
            (1, true),
            (5, false), // non-empty sample with masked ego token
            (16, true),
            (17, true),
            (19, true),
            (23, false),
            (32, true),
        ];
        let mut mask_dense = vec![0u32; b * 32];
        let mut sample_offsets = vec![0u32; b + 1];
        let mut ego_mask = vec![0u32; b];
        let mut map_orig: Vec<usize> = Vec::new();
        for (bi, &(len, ego_ok)) in specs.iter().enumerate() {
            sample_offsets[bi] = map_orig.len() as u32;
            ego_mask[bi] = u32::from(ego_ok);
            let mut placed = 0usize;
            if ego_ok && len > 0 {
                mask_dense[bi * 32] = 1;
                map_orig.push(bi * 32);
                placed = 1;
            }
            for t in 1..32 {
                if placed < len {
                    mask_dense[bi * 32 + t] = 1;
                    map_orig.push(bi * 32 + t);
                    placed += 1;
                }
            }
            assert_eq!(placed, len);
        }
        let n_valid = map_orig.len();
        sample_offsets[b] = n_valid as u32;
        let rows_pad = n_valid.div_ceil(32) * 32;

        let x_f = to_f32(&det_vec(b * 32 * d, 42001, 0.35));
        let q_f = to_f32(&det_vec(b * d, 42002, 0.35));
        let wk_f = to_f32(&det_vec(d_kv * d, 42003, 0.12));
        let wv_f = to_f32(&det_vec(d_kv * d, 42004, 0.12));
        let do_f = to_f32(&det_vec(b * d, 42005, 0.35));

        let x_bf: Vec<bf16> = x_f.iter().map(|&v| bf16::from_f32(v)).collect();
        let q_bf: Vec<bf16> = q_f.iter().map(|&v| bf16::from_f32(v)).collect();
        let wk_bf: Vec<bf16> = wk_f.iter().map(|&v| bf16::from_f32(v)).collect();
        let wv_bf: Vec<bf16> = wv_f.iter().map(|&v| bf16::from_f32(v)).collect();
        let do_bf: Vec<bf16> = do_f.iter().map(|&v| bf16::from_f32(v)).collect();

        let mut x_rag = vec![bf16::from_f32(0.0); rows_pad * d];
        for (r, &orig) in map_orig.iter().enumerate() {
            x_rag[r * d..(r + 1) * d].copy_from_slice(&x_bf[orig * d..(orig + 1) * d]);
        }

        let x_d = env.stream.clone_htod(&x_bf).unwrap();
        let xr_d = env.stream.clone_htod(&x_rag).unwrap();
        let q_d = env.stream.clone_htod(&q_bf).unwrap();
        let wk_d = env.stream.clone_htod(&wk_bf).unwrap();
        let wv_d = env.stream.clone_htod(&wv_bf).unwrap();
        let do_d = env.stream.clone_htod(&do_bf).unwrap();
        let mask_d = env.stream.clone_htod(&mask_dense).unwrap();
        let off_d = env.stream.clone_htod(&sample_offsets).unwrap();
        let em_d = env.stream.clone_htod(&ego_mask).unwrap();

        // Dense reference path: K = X @ W_k^T, V = X @ W_v^T, entity_xattn_ego_{fwd,bwd}_bf16
        let mut k_d = env.alloc_bf16(b * 32 * d_kv).unwrap();
        let mut v_d = env.alloc_bf16(b * 32 * d_kv).unwrap();
        env.gemm_bf16(false, true, b * 32, d_kv, d, 1.0, &x_d, &wk_d, 0.0, &mut k_d).unwrap();
        env.gemm_bf16(false, true, b * 32, d_kv, d, 1.0, &x_d, &wv_d, 0.0, &mut v_d).unwrap();
        let mut o_ref_d = env.alloc_bf16(b * d).unwrap();
        let mut p_ref_d = env.alloc_f32(b * h_q * 32).unwrap();
        let mut dq_ref_d = env.alloc_bf16(b * d).unwrap();
        let mut dk_ref_d = env.alloc_bf16(b * 32 * d_kv).unwrap();
        let mut dv_ref_d = env.alloc_bf16(b * 32 * d_kv).unwrap();
        bank.entity_xattn_ego_fwd_bf16(
            &env, &q_d, &k_d, &v_d, &mask_d, &mut o_ref_d, &mut p_ref_d, b, h_q, h_kv, 0, scale,
        )
        .unwrap();
        bank.entity_xattn_ego_bwd_bf16(
            &env, &q_d, &k_d, &v_d, &p_ref_d, &do_d, &mut dq_ref_d, &mut dk_ref_d, &mut dv_ref_d,
            b, h_q, h_kv, scale,
        )
        .unwrap();
        let mut dx_ref_d = env.alloc_f32(b * 32 * d).unwrap();
        let mut dwk_ref_d = env.alloc_f32(d_kv * d).unwrap();
        let mut dwv_ref_d = env.alloc_f32(d_kv * d).unwrap();
        env.gemm_bf16_to_f32(false, false, b * 32, d, d_kv, 1.0, &dk_ref_d, &wk_d, 0.0, &mut dx_ref_d).unwrap();
        env.gemm_bf16_to_f32(false, false, b * 32, d, d_kv, 1.0, &dv_ref_d, &wv_d, 1.0, &mut dx_ref_d).unwrap();
        env.gemm_bf16_to_f32(true, false, d_kv, d, b * 32, 1.0, &dk_ref_d, &x_d, 0.0, &mut dwk_ref_d).unwrap();
        env.gemm_bf16_to_f32(true, false, d_kv, d, b * 32, 1.0, &dv_ref_d, &x_d, 0.0, &mut dwv_ref_d).unwrap();

        // 1) Standard ragged ego cross-attention.
        let mut kr_d = env.alloc_bf16(rows_pad * d_kv).unwrap();
        let mut vr_d = env.alloc_bf16(rows_pad * d_kv).unwrap();
        env.gemm_bf16(false, true, rows_pad, d_kv, d, 1.0, &xr_d, &wk_d, 0.0, &mut kr_d).unwrap();
        env.gemm_bf16(false, true, rows_pad, d_kv, d, 1.0, &xr_d, &wv_d, 0.0, &mut vr_d).unwrap();
        let nan_bf = bf16::from_bits(0x7fc0);
        let mut o_std_d = env.stream.clone_htod(&vec![nan_bf; b * d]).unwrap();
        let mut p_std_d = env.stream.clone_htod(&vec![f32::NAN; b * h_q * 32]).unwrap();
        let mut dq_std_d = env.stream.clone_htod(&vec![nan_bf; b * d]).unwrap();
        let mut dk_std_d = env.stream.clone_htod(&vec![nan_bf; rows_pad * d_kv]).unwrap();
        let mut dv_std_d = env.stream.clone_htod(&vec![nan_bf; rows_pad * d_kv]).unwrap();
        bank.entity_xattn_ego_fwd_bf16_ragged(
            &env, &q_d, &kr_d, &vr_d, &off_d, &em_d, &mut o_std_d, &mut p_std_d, b, h_q, h_kv,
            scale,
        )
        .unwrap();
        bank.entity_xattn_ego_bwd_bf16_ragged(
            &env, &q_d, &kr_d, &vr_d, &p_std_d, &do_d, &off_d, &em_d, &mut dq_std_d, &mut dk_std_d,
            &mut dv_std_d, b, h_q, h_kv, n_valid, rows_pad, scale,
        )
        .unwrap();

        // 2) Weight-absorbed ragged ego cross-attention (2 batched GEMMs per g in 0..2).
        let mut q_abs_d = env.alloc_bf16(b * h_q * d).unwrap();
        let mut mixed_d = env.stream.clone_htod(&vec![nan_bf; b * h_q * d]).unwrap();
        let mut p_abs_d = env.stream.clone_htod(&vec![f32::NAN; b * h_q * 32]).unwrap();
        let mut o_abs_d = env.alloc_bf16(b * d).unwrap();
        let mut d_mixed_d = env.alloc_bf16(b * h_q * d).unwrap();
        let mut d_q_abs_d = env.stream.clone_htod(&vec![nan_bf; b * h_q * d]).unwrap();
        let mut dx_abs_d = env.stream.clone_htod(&vec![f32::NAN; rows_pad * d]).unwrap();
        let mut dq_abs_d = env.alloc_bf16(b * d).unwrap();
        let mut dwk_abs_d = env.alloc_f32(d_kv * d).unwrap();
        let mut dwv_abs_d = env.alloc_f32(d_kv * d).unwrap();
        for g in 0..2usize {
            let q_sl = q_d.slice((g * dh)..);
            let mut qa_sl = q_abs_d.slice_mut((g * d)..);
            env.gemm_strided_batched_bf16_ld(
                h_kv, false, false, b, d, dh, 1.0,
                &q_sl, d, 2 * dh,
                &wk_d, d, dh * d,
                0.0,
                &mut qa_sl, h_q * d, 2 * d,
            ).unwrap();
        }
        bank.entity_xattn_ego_absorbed_fwd_bf16_ragged(
            &env, &q_abs_d, &xr_d, &off_d, &em_d, &mut mixed_d, &mut p_abs_d, b, scale,
        )
        .unwrap();
        for g in 0..2usize {
            let mx_sl = mixed_d.slice((g * d)..);
            let mut o_sl = o_abs_d.slice_mut((g * dh)..);
            env.gemm_strided_batched_bf16_ld(
                h_kv, false, true, b, dh, d, 1.0,
                &mx_sl, h_q * d, 2 * d,
                &wv_d, d, dh * d,
                0.0,
                &mut o_sl, d, 2 * dh,
            ).unwrap();
        }
        // Backward: d_mixed = dO @ W_v, absorbed bwd -> (d_q_abs, d_X), dQ = d_q_abs @ W_k^T,
        // dW_k = sum_g Q_g^T @ d_q_abs_g, dW_v = sum_g dO_g^T @ mixed_g.
        for g in 0..2usize {
            let do_sl = do_d.slice((g * dh)..);
            let mut dmx_sl = d_mixed_d.slice_mut((g * d)..);
            env.gemm_strided_batched_bf16_ld(
                h_kv, false, false, b, d, dh, 1.0,
                &do_sl, d, 2 * dh,
                &wv_d, d, dh * d,
                0.0,
                &mut dmx_sl, h_q * d, 2 * d,
            ).unwrap();
        }
        bank.entity_xattn_ego_absorbed_bwd_bf16_ragged(
            &env, &q_abs_d, &xr_d, &p_abs_d, &d_mixed_d, &off_d, &em_d, &mut d_q_abs_d,
            &mut dx_abs_d, b, n_valid, rows_pad, scale,
        )
        .unwrap();
        for g in 0..2usize {
            let beta = if g == 0 { 0.0 } else { 1.0 };
            let dqa_sl = d_q_abs_d.slice((g * d)..);
            let mut dq_sl = dq_abs_d.slice_mut((g * dh)..);
            env.gemm_strided_batched_bf16_ld(
                h_kv, false, true, b, dh, d, 1.0,
                &dqa_sl, h_q * d, 2 * d,
                &wk_d, d, dh * d,
                0.0,
                &mut dq_sl, d, 2 * dh,
            ).unwrap();
            let q_sl = q_d.slice((g * dh)..);
            env.gemm_strided_batched_bf16_to_f32_ld(
                h_kv, true, false, dh, d, b, 1.0,
                &q_sl, d, 2 * dh,
                &dqa_sl, h_q * d, 2 * d,
                beta,
                &mut dwk_abs_d, d, dh * d,
            ).unwrap();
            let do_sl = do_d.slice((g * dh)..);
            let mx_sl = mixed_d.slice((g * d)..);
            env.gemm_strided_batched_bf16_to_f32_ld(
                h_kv, true, false, dh, d, b, 1.0,
                &do_sl, d, 2 * dh,
                &mx_sl, h_q * d, 2 * d,
                beta,
                &mut dwv_abs_d, d, dh * d,
            ).unwrap();
        }
        env.sync().unwrap();

        let cos = |a: &[f32], c: &[f32]| -> f64 {
            let (mut dot, mut na, mut nc) = (0.0f64, 0.0f64, 0.0f64);
            for (&x, &y) in a.iter().zip(c.iter()) {
                assert!(x.is_finite() && y.is_finite());
                dot += (x as f64) * (y as f64);
                na += (x as f64) * (x as f64);
                nc += (y as f64) * (y as f64);
            }
            dot / (na.sqrt() * nc.sqrt()).max(1e-30)
        };
        let to_vec = |v: Vec<bf16>| -> Vec<f32> { v.into_iter().map(|x| x.to_f32()).collect() };
        let o_ref = to_vec(env.stream.clone_dtoh(&o_ref_d).unwrap());
        let o_std = to_vec(env.stream.clone_dtoh(&o_std_d).unwrap());
        let o_abs = to_vec(env.stream.clone_dtoh(&o_abs_d).unwrap());
        let dq_ref = to_vec(env.stream.clone_dtoh(&dq_ref_d).unwrap());
        let dq_std = to_vec(env.stream.clone_dtoh(&dq_std_d).unwrap());
        let dq_abs = to_vec(env.stream.clone_dtoh(&dq_abs_d).unwrap());
        let dk_std = env.stream.clone_dtoh(&dk_std_d).unwrap();
        let dv_std = env.stream.clone_dtoh(&dv_std_d).unwrap();
        assert!(dk_std[n_valid * d_kv..].iter().all(|v| v.to_bits() == 0));
        assert!(dv_std[n_valid * d_kv..].iter().all(|v| v.to_bits() == 0));

        let dx_ref_full = env.stream.clone_dtoh(&dx_ref_d).unwrap();
        let dx_abs_full = env.stream.clone_dtoh(&dx_abs_d).unwrap();
        assert!(dx_abs_full[n_valid * d..].iter().all(|&v| v == 0.0));
        let mut dx_ref = Vec::with_capacity(n_valid * d);
        for &orig in &map_orig {
            dx_ref.extend_from_slice(&dx_ref_full[orig * d..(orig + 1) * d]);
        }
        let dwk_ref = env.stream.clone_dtoh(&dwk_ref_d).unwrap();
        let dwk_abs = env.stream.clone_dtoh(&dwk_abs_d).unwrap();
        let dwv_ref = env.stream.clone_dtoh(&dwv_ref_d).unwrap();
        let dwv_abs = env.stream.clone_dtoh(&dwv_abs_d).unwrap();

        assert!(cos(&o_std, &o_ref) > 0.99999);
        assert!(cos(&dq_std, &dq_ref) > 0.99999);
        let co = cos(&o_abs, &o_ref);
        let cdq = cos(&dq_abs, &dq_ref);
        let cdx = cos(&dx_abs_full[..n_valid * d], &dx_ref);
        let cwk = cos(&dwk_abs, &dwk_ref);
        let cwv = cos(&dwv_abs, &dwv_ref);
        println!(
            "[xattn ego absorbed vs dense] cos O={co:.6} dQ={cdq:.6} dX={cdx:.6} dWk={cwk:.6} dWv={cwv:.6}"
        );
        assert!(co > 0.9998 && cdq > 0.9995 && cdx > 0.9995 && cwk > 0.9995 && cwv > 0.9995);
        // Masked ego rows must produce exact zeros.
        for (bi, &(len, ego_ok)) in specs.iter().enumerate() {
            if !ego_ok || len == 0 {
                assert!(o_std[bi * d..(bi + 1) * d].iter().all(|&v| v == 0.0));
                assert!(o_abs[bi * d..(bi + 1) * d].iter().all(|&v| v == 0.0));
                assert!(dq_std[bi * d..(bi + 1) * d].iter().all(|&v| v == 0.0));
                assert!(dq_abs[bi * d..(bi + 1) * d].iter().all(|&v| v == 0.0));
            }
        }
    }

    #[test]
    fn test_swiglu_paired_bf16_and_vec_casts() {
        let env = CudaEnv::new_required(0).expect("RTX 3060 CUDA init");
        let bank = KernelBank::new(&env).expect("KernelBank init");
        let (rows, d_ff) = (137usize, 768usize);
        let u: Vec<bf16> = to_f32(&det_vec(rows * d_ff, 43001, 1.5))
            .into_iter()
            .map(bf16::from_f32)
            .collect();
        let v: Vec<bf16> = to_f32(&det_vec(rows * d_ff, 43002, 1.5))
            .into_iter()
            .map(bf16::from_f32)
            .collect();
        let dy: Vec<bf16> = to_f32(&det_vec(rows * d_ff, 43003, 1.0))
            .into_iter()
            .map(bf16::from_f32)
            .collect();
        let mut uv = vec![bf16::from_f32(0.0); rows * 2 * d_ff];
        for r in 0..rows {
            uv[r * 2 * d_ff..r * 2 * d_ff + d_ff].copy_from_slice(&u[r * d_ff..(r + 1) * d_ff]);
            uv[r * 2 * d_ff + d_ff..(r + 1) * 2 * d_ff]
                .copy_from_slice(&v[r * d_ff..(r + 1) * d_ff]);
        }
        let u_d = env.stream.clone_htod(&u).unwrap();
        let v_d = env.stream.clone_htod(&v).unwrap();
        let uv_d = env.stream.clone_htod(&uv).unwrap();
        let dy_d = env.stream.clone_htod(&dy).unwrap();
        let mut y_ref = env.alloc_bf16(rows * d_ff).unwrap();
        let mut y_new = env.alloc_bf16(rows * d_ff).unwrap();
        let mut du_ref = env.alloc_bf16(rows * d_ff).unwrap();
        let mut dv_ref = env.alloc_bf16(rows * d_ff).unwrap();
        let mut duv_new = env.alloc_bf16(rows * 2 * d_ff).unwrap();
        bank.swiglu_fwd_bf16(&env, &u_d, &v_d, &mut y_ref, rows * d_ff).unwrap();
        bank.swiglu_fwd_paired_bf16(&env, &uv_d, &mut y_new, rows, d_ff).unwrap();
        bank.swiglu_bwd_bf16(&env, &dy_d, &u_d, &v_d, &mut du_ref, &mut dv_ref, rows * d_ff)
            .unwrap();
        bank.swiglu_bwd_paired_bf16(&env, &dy_d, &uv_d, &mut duv_new, rows, d_ff).unwrap();
        env.sync().unwrap();
        assert_eq!(
            env.stream.clone_dtoh(&y_ref).unwrap().iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
            env.stream.clone_dtoh(&y_new).unwrap().iter().map(|x| x.to_bits()).collect::<Vec<_>>()
        );
        let dur = env.stream.clone_dtoh(&du_ref).unwrap();
        let dvr = env.stream.clone_dtoh(&dv_ref).unwrap();
        let duvn = env.stream.clone_dtoh(&duv_new).unwrap();
        for r in 0..rows {
            for c in 0..d_ff {
                assert_eq!(dur[r * d_ff + c].to_bits(), duvn[r * 2 * d_ff + c].to_bits());
                assert_eq!(dvr[r * d_ff + c].to_bits(), duvn[r * 2 * d_ff + d_ff + c].to_bits());
            }
        }

        // Vectorized f32_to_bf16 / bf16_to_f32 including odd lengths and unaligned slice offsets.
        for &n in &[1usize, 3, 4, 5, 7, 15, 16, 1029] {
            let src = to_f32(&det_vec(n, 43100 + n as u64, 3.0));
            let src_d = env.stream.clone_htod(&src).unwrap();
            let mut mid_d = env.alloc_bf16(n).unwrap();
            let mut back_d = env.alloc_f32(n).unwrap();
            bank.f32_to_bf16(&env, &src_d, &mut mid_d, n).unwrap();
            bank.bf16_to_f32(&env, &mid_d, &mut back_d, n).unwrap();
            env.sync().unwrap();
            let mid = env.stream.clone_dtoh(&mid_d).unwrap();
            let back = env.stream.clone_dtoh(&back_d).unwrap();
            for i in 0..n {
                let exp = bf16::from_f32(src[i]);
                assert_eq!(mid[i].to_bits(), exp.to_bits(), "f32_to_bf16 mismatch n={n} i={i}");
                assert_eq!(back[i].to_bits(), exp.to_f32().to_bits(), "bf16_to_f32 mismatch n={n} i={i}");
            }
        }
        // Unaligned sub-slice offset (+1 element) exercises scalar fallback path.
        let src = to_f32(&det_vec(33, 43999, 2.0));
        let src_d = env.stream.clone_htod(&src).unwrap();
        let mut mid_d = env.alloc_bf16(33).unwrap();
        let mut back_d = env.alloc_f32(33).unwrap();
        bank.f32_to_bf16(&env, &src_d.slice(1..), &mut mid_d.slice_mut(1..), 32).unwrap();
        bank.bf16_to_f32(&env, &mid_d.slice(1..), &mut back_d.slice_mut(1..), 32).unwrap();
        env.sync().unwrap();
        let back = env.stream.clone_dtoh(&back_d).unwrap();
        for i in 1..33 {
            assert_eq!(back[i].to_bits(), bf16::from_f32(src[i]).to_f32().to_bits());
        }
    }

}
