//! `EGGROLL` / `LOO-ROLL` Low-Rank GPU Evolution Strategies on `GpuBrain` (`Spec 04 §3`).
//!
//! Zero weight-copy memory blowup: spawns `M` antithetic rank-`r` (`r = 4`) perturbations on GPU
//! from counter-based `Philox4x32-10` seeds via [`KernelBank::philox_lowrank_ab`] and
//! [`KernelBank::eggroll_fused_perturb_add_f32`], then updates FP32 master + BF16 shadow weights
//! directly using variance-reduced Leave-One-Out baselines via [`KernelBank::loo_roll_weight_accum`].

use anyhow::{Result, ensure};
use cudarc::driver::CudaSlice;
use serde::{Deserialize, Serialize};
use thrive_cuda::CudaEnv;
use thrive_kernels::KernelBank;

use crate::model::GpuBrain;
use crate::params::{ACTOR_OUT, D_MODEL, H_EGO_DIM, ParamSlice};

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct EggrollConfig {
    pub num_perturb: usize, // M = 64 (32 antithetic pairs)
    pub rank: usize,        // r = 4
    pub sigma: f32,         // perturbation scale (e.g., 0.02)
    pub alpha: f32,         // ES learning rate (e.g., 0.015)
    pub antithetic: bool,
    pub use_loo: bool,
}

impl Default for EggrollConfig {
    fn default() -> Self {
        Self {
            num_perturb: 64,
            rank: 4,
            sigma: 0.02,
            alpha: 0.015,
            antithetic: true,
            use_loo: true,
        }
    }
}

/// Summary metrics of one `EGGROLL` / `LOO-ROLL` GPU weight update step.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EggrollStepReport {
    pub seed: u64,
    pub num_perturb: usize,
    pub rank: usize,
    pub matrices_updated: usize,
    pub mean_fitness: f32,
    pub max_fitness: f32,
    pub min_fitness: f32,
    pub weight_delta_l2: f32,
}

/// Deterministic layer seed derivation from `(generation_seed, matrix_index)`.
#[inline]
pub fn layer_es_seed(gen_seed: u64, matrix_idx: usize) -> u64 {
    gen_seed
        .wrapping_mul(0x9E37_79B9_7F4A_7C15)
        .wrapping_add((matrix_idx as u64 + 1).wrapping_mul(0xBF58_476D_1CE4_E5B9))
}

/// Run batched rank-`r` perturbed forward evaluation of `actor_g` (Sovereign) or `actor_h` (Habit)
/// directly on GPU across `M` perturbations × `b_per_m` states per perturbation, using ONE shared
/// weight matrix and tiny `[M, m, r]` / `[M, n, r]` factors!
#[allow(clippy::too_many_arguments)]
pub fn eggroll_perturbed_actor_eval(
    env: &CudaEnv,
    kernels: &KernelBank,
    brain: &GpuBrain,
    h_ego_batched: &CudaSlice<f32>, // [M * b_per_m, 512]
    b_per_m: usize,
    gen_seed: u64,
    cfg: EggrollConfig,
    use_sovereign: bool,
) -> Result<CudaSlice<f32>> {
    let m_pert = cfg.num_perturb;
    let total_rows = m_pert * b_per_m;
    let mlp = if use_sovereign {
        &brain.params.layout.actor_g
    } else {
        &brain.params.layout.actor_h
    };
    let (idx_w1, idx_w2) = if use_sovereign { (101, 102) } else { (103, 104) };

    // Layer 1: [total_rows, 512] -> [total_rows, 256]
    let mut hid_pre = env.alloc_f32(total_rows * D_MODEL)?;
    {
        let w1 = brain.params.w_f32.slice(mlp.w1.range());
        env.gemm_f32_strict(false, true, total_rows, D_MODEL, H_EGO_DIM, 1.0, h_ego_batched, &w1, 0.0, &mut hid_pre)?;
        let b1 = brain.params.w_f32.slice(mlp.b1.range());
        brain.ops.add_bias_f32(env, &mut hid_pre, &b1, total_rows, D_MODEL)?;
    }
    let mut a1 = env.alloc_f32(m_pert * D_MODEL * cfg.rank)?;
    let mut b1_f = env.alloc_f32(m_pert * H_EGO_DIM * cfg.rank)?;
    kernels.philox_lowrank_ab(
        env,
        layer_es_seed(gen_seed, idx_w1),
        &mut a1,
        &mut b1_f,
        m_pert,
        D_MODEL,
        H_EGO_DIM,
        cfg.rank,
        cfg.antithetic,
    )?;
    kernels.eggroll_fused_perturb_add_f32(
        env,
        h_ego_batched,
        &a1,
        &b1_f,
        &mut hid_pre,
        m_pert,
        b_per_m,
        D_MODEL,
        H_EGO_DIM,
        cfg.rank,
        cfg.sigma,
    )?;

    let mut hid = env.alloc_f32(total_rows * D_MODEL)?;
    brain.ops.silu_fwd_f32(env, &hid_pre, &mut hid, total_rows * D_MODEL)?;

    // Layer 2: [total_rows, 256] -> [total_rows, 17]
    let mut out = env.alloc_f32(total_rows * ACTOR_OUT)?;
    {
        let w2 = brain.params.w_f32.slice(mlp.w2.range());
        env.gemm_f32_strict(false, true, total_rows, ACTOR_OUT, D_MODEL, 1.0, &hid, &w2, 0.0, &mut out)?;
        let b2 = brain.params.w_f32.slice(mlp.b2.range());
        brain.ops.add_bias_f32(env, &mut out, &b2, total_rows, ACTOR_OUT)?;
    }
    let mut a2 = env.alloc_f32(m_pert * ACTOR_OUT * cfg.rank)?;
    let mut b2_f = env.alloc_f32(m_pert * D_MODEL * cfg.rank)?;
    kernels.philox_lowrank_ab(
        env,
        layer_es_seed(gen_seed, idx_w2),
        &mut a2,
        &mut b2_f,
        m_pert,
        ACTOR_OUT,
        D_MODEL,
        cfg.rank,
        cfg.antithetic,
    )?;
    kernels.eggroll_fused_perturb_add_f32(
        env,
        &hid,
        &a2,
        &b2_f,
        &mut out,
        m_pert,
        b_per_m,
        ACTOR_OUT,
        D_MODEL,
        cfg.rank,
        cfg.sigma,
    )?;

    Ok(out)
}

/// Apply one `LOO-ROLL` variance-reduced low-rank update directly to a set of brain matrices
/// (regenerating the exact Philox4x32-10 `A_k, B_k` factors from `gen_seed`, zero stored graphs!).
pub fn loo_roll_update_matrices(
    env: &CudaEnv,
    kernels: &KernelBank,
    brain: &mut GpuBrain,
    matrices: &[(usize, ParamSlice)],
    fitness_host: &[f32],
    gen_seed: u64,
    cfg: EggrollConfig,
) -> Result<EggrollStepReport> {
    ensure!(
        fitness_host.len() == cfg.num_perturb,
        "fitness len {} != M={}",
        fitness_host.len(),
        cfg.num_perturb
    );
    let mean_fitness = fitness_host.iter().sum::<f32>() / fitness_host.len().max(1) as f32;
    let max_fitness = fitness_host.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let min_fitness = fitness_host.iter().copied().fold(f32::INFINITY, f32::min);
    let var_fit = fitness_host
        .iter()
        .map(|&f| (f - mean_fitness) * (f - mean_fitness))
        .sum::<f32>()
        / fitness_host.len().max(1) as f32;
    // Scale-safe standardized fitness (prevents rare outlier score swings from blowing up ES weights)
    let std_fit = var_fit.sqrt().max(0.10);
    let norm_fitness: Vec<f32> = fitness_host
        .iter()
        .map(|&f| ((f - mean_fitness) / std_fit).clamp(-3.0, 3.0))
        .collect();
    let d_fit = env.stream.clone_htod(&norm_fitness)?;
    let mut total_delta_sq = 0.0_f64;

    for &(mat_idx, slice) in matrices {
        let (m, n) = (slice.rows, slice.cols);
        let mut a_buf = env.alloc_f32(cfg.num_perturb * m * cfg.rank)?;
        let mut b_buf = env.alloc_f32(cfg.num_perturb * n * cfg.rank)?;
        kernels.philox_lowrank_ab(
            env,
            layer_es_seed(gen_seed, mat_idx),
            &mut a_buf,
            &mut b_buf,
            cfg.num_perturb,
            m,
            n,
            cfg.rank,
            cfg.antithetic,
        )?;
        let before = env.stream.clone_dtoh(&brain.params.w_f32.slice(slice.range()))?;
        {
            let mut w_view = brain.params.w_f32.slice_mut(slice.range());
            kernels.loo_roll_weight_accum(
                env,
                &mut w_view,
                None,
                &a_buf,
                &b_buf,
                &d_fit,
                cfg.num_perturb,
                m,
                n,
                cfg.rank,
                cfg.alpha,
                cfg.sigma,
                cfg.use_loo,
            )?;
        }
        let after = env.stream.clone_dtoh(&brain.params.w_f32.slice(slice.range()))?;
        for (&x0, &x1) in before.iter().zip(after.iter()) {
            let d = (x1 - x0) as f64;
            total_delta_sq += d * d;
        }
    }
    // Single-pass BF16 shadow sync after updating all targeted matrices
    brain.params.sync_bf16_from_f32(env, kernels)?;

    Ok(EggrollStepReport {
        seed: gen_seed,
        num_perturb: cfg.num_perturb,
        rank: cfg.rank,
        matrices_updated: matrices.len(),
        mean_fitness,
        max_fitness,
        min_fitness,
        weight_delta_l2: total_delta_sq.sqrt() as f32,
    })
}
