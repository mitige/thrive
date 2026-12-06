//! `thrive-kernels`: Header-free NVRTC CUDA-C & SM 8.6 inline-PTX kernels
//! (`zero #include`, `zero float atomics`, `arch="compute_86"`, `use_fast_math=false`).
//!
//! All `unsafe` CUDA kernel launches live strictly behind audited safe methods on [`KernelBank`].

pub mod cpu_ref;
pub mod cuda_src;
pub mod gradcheck;

use anyhow::{Result, anyhow, ensure};
use cudarc::driver::{CudaFunction, CudaSlice, DevicePtr, DevicePtrMut, LaunchConfig, PushKernelArg};
use half::bf16;
use thrive_cuda::CudaEnv;

/// Default GLM-5.4 conservative write-gate logit bias (`sigmoid(-1.5) ≈ 0.1824`).
pub const GLM_WRITE_GATE_BIAS: f32 = -1.5;

/// Fixed padded entity sequence length and head dimension for SM 8.6 Entity FlashAttention-2.
pub const ENTITY_FA2_N: usize = 32;
pub const ENTITY_FA2_DH: usize = 32;

/// Hyperparameters for [`KernelBank::beta_bernoulli_ctppo_loss`].
#[derive(Debug, Clone, Copy)]
pub struct CtPpoLossConfig {
    pub clip_eps: f32,
    pub ent_coef: f32,
    pub caps_t_coef: f32,
    pub grad_scale: f32,
}

impl Default for CtPpoLossConfig {
    fn default() -> Self {
        Self {
            clip_eps: 0.2,
            ent_coef: 0.01,
            caps_t_coef: 0.05,
            grad_scale: 1.0,
        }
    }
}

/// Hyperparameters for [`KernelBank::adamw_fused_bf16_shadow`].
#[derive(Debug, Clone, Copy)]
pub struct AdamWConfig {
    pub lr: f32,
    pub beta1: f32,
    pub beta2: f32,
    pub eps: f32,
    pub weight_decay: f32,
    pub step: u64,
    pub grad_scale: f32,
}

impl Default for AdamWConfig {
    fn default() -> Self {
        Self {
            lr: 3e-4,
            beta1: 0.9,
            beta2: 0.999,
            eps: 1e-8,
            weight_decay: 0.01,
            step: 1,
            grad_scale: 1.0,
        }
    }
}

/// Pre-compiled NVRTC kernel suite for `thrive`.
pub struct KernelBank {
    // 1. Entity FlashAttention-2 (SM 8.6 PTX BF16 + FP32 exact)
    entity_fa2_fwd_bf16: CudaFunction,
    entity_fa2_bwd_dq_dkdv_bf16: CudaFunction,
    entity_fa2_fwd_bf16_ragged: CudaFunction,
    entity_fa2_bwd_dq_dkdv_bf16_ragged: CudaFunction,
    entity_fa2_fwd_f32: CudaFunction,
    entity_fa2_bwd_dq_dkdv_f32: CudaFunction,
    entity_xattn_ego_fwd_bf16: CudaFunction,
    entity_xattn_ego_bwd_bf16: CudaFunction,
    entity_xattn_ego_absorbed_fwd_bf16_ragged: CudaFunction,
    entity_xattn_ego_absorbed_bwd_bf16_ragged: CudaFunction,
    entity_xattn_ego_fwd_bf16_ragged: CudaFunction,
    entity_xattn_ego_bwd_bf16_ragged: CudaFunction,

    /// Block shape `(columns, row lanes)` of the `RMSNorm` dW column reduction, packed as
    /// `columns << 16 | lanes`. See [`KernelBank::set_rmsnorm_dw_tile`].
    rmsnorm_dw_tile: std::sync::atomic::AtomicU32,

    // 2. CfC & Looped Core
    cfc_step_fwd: CudaFunction,
    cfc_step_bwd: CudaFunction,
    glm_write_gate_fwd: CudaFunction,
    glm_write_gate_bwd: CudaFunction,
    glm_write_gate_fwd_bf16: CudaFunction,
    glm_write_gate_bwd_bf16: CudaFunction,
    inkling_read_gate_fwd: CudaFunction,
    inkling_read_gate_bwd_in: CudaFunction,
    inkling_read_gate_bwd_param: CudaFunction,
    inkling_read_gate_fwd_bf16: CudaFunction,
    inkling_read_gate_bwd_in_bf16: CudaFunction,
    inkling_read_gate_bwd_param_bf16: CudaFunction,
    rmsnorm_fwd_f32: CudaFunction,
    rmsnorm_bwd_dx_f32: CudaFunction,
    rmsnorm_bwd_dw_f32: CudaFunction,
    rmsnorm_bwd_fused_f32: CudaFunction,
    rmsnorm_dw_reduce_f32: CudaFunction,
    /// Persistent scratch for the fused RMSNorm backward dw partials, `[ceil(n/rpb), d]`.
    /// Grown on demand, reused across calls (zero per-minibatch allocation after warmup).
    rmsnorm_fused_scratch: std::sync::Mutex<Option<CudaSlice<f32>>>,
    /// Rows per block of the fused RMSNorm backward (see [`KernelBank::set_rmsnorm_fused_rpb`]).
    rmsnorm_fused_rpb: std::sync::atomic::AtomicU32,
    /// When false, [`KernelBank::rmsnorm_bwd_fused`] delegates to the separate dx+dw kernels.
    /// Lets a benchmark A/B the fused path against the separate one in the same process.
    rmsnorm_use_fused: std::sync::atomic::AtomicBool,
    rmsnorm_fwd_bf16: CudaFunction,
    rmsnorm_bwd_dx_bf16: CudaFunction,
    rmsnorm_bwd_dw_bf16: CudaFunction,
    swiglu_fwd_f32: CudaFunction,
    swiglu_bwd_f32: CudaFunction,
    swiglu_fwd_bf16: CudaFunction,
    swiglu_bwd_bf16: CudaFunction,
    swiglu_fwd_paired_bf16: CudaFunction,
    swiglu_bwd_paired_bf16: CudaFunction,
    f32_to_bf16: CudaFunction,
    bf16_to_f32: CudaFunction,
    add_residual_scaled_f32: CudaFunction,
    add_residual_scaled_bf16: CudaFunction,

    // 3. EGGROLL / LOO-ROLL ES
    philox_generate_u32_batch: CudaFunction,
    philox_normals4_batch: CudaFunction,
    philox_lowrank_ab: CudaFunction,
    eggroll_fused_perturb_add_f32: CudaFunction,
    eggroll_fused_perturb_add_bf16: CudaFunction,
    eggroll_fused_perturb_bwd_dx_f32: CudaFunction,
    loo_roll_weight_accum: CudaFunction,

    // 4. RL & Optimizer
    ct_gae_variable_dt: CudaFunction,
    ct_gae_variable_dt_bwd: CudaFunction,
    beta_bernoulli_ctppo_loss: CudaFunction,
    adamw_fused_bf16_shadow: CudaFunction,
    zero_optimizer_state: CudaFunction,

    // 5. Choice & Mirror (Strictly Read-Only / Zero Gradient into Brain)
    jl_init_matrix_philox: CudaFunction,
    jl_project_mirror_fwd: CudaFunction,
    jl_project_mirror_fwd_bf16: CudaFunction,
    dom_audit_probe_readonly: CudaFunction,
    dom_audit_probe_readonly_bf16: CudaFunction,
}

#[inline]
fn next_pow2_capped(v: usize, max_threads: u32) -> u32 {
    let mut p = 32u32;
    while (p as usize) < v && p < max_threads {
        p <<= 1;
    }
    p.min(max_threads)
}

#[inline]
fn grid_1d(n: usize, block: u32) -> u32 {
    n.div_ceil(block as usize) as u32
}

impl KernelBank {
    /// Compile (or load from `~/.cache/thrive/nvrtc/` SHA-256 PTX cache) all `thrive-kernels` modules.
    pub fn new(env: &CudaEnv) -> Result<Self> {
        let m_attn = env.compile_and_load(
            "thrive_entity_flash_attn_bf16",
            cuda_src::ENTITY_FLASH_ATTN_BF16_CU,
        )?;
        let m_xattn = env.compile_and_load(
            "thrive_entity_cross_attn_ego",
            cuda_src::ENTITY_CROSS_ATTN_EGO_CU,
        )?;
        let m_cfc = env.compile_and_load("thrive_cfc_and_loop", cuda_src::CFC_AND_LOOP_CU)?;
        let m_es = env.compile_and_load("thrive_eggroll_es", cuda_src::EGGROLL_ES_CU)?;
        let m_rl = env.compile_and_load("thrive_rl_and_optim", cuda_src::RL_AND_OPTIM_CU)?;
        let m_cm = env.compile_and_load("thrive_choice_mirror", cuda_src::CHOICE_MIRROR_CU)?;

        Ok(Self {
            entity_fa2_fwd_bf16: m_attn.load_function("entity_fa2_fwd_bf16")?,
            entity_fa2_bwd_dq_dkdv_bf16: m_attn.load_function("entity_fa2_bwd_dq_dkdv_bf16")?,
            entity_fa2_fwd_bf16_ragged: m_attn.load_function("entity_fa2_fwd_bf16_ragged")?,
            entity_fa2_bwd_dq_dkdv_bf16_ragged: m_attn
                .load_function("entity_fa2_bwd_dq_dkdv_bf16_ragged")?,
            entity_fa2_fwd_f32: m_attn.load_function("entity_fa2_fwd_f32")?,
            entity_fa2_bwd_dq_dkdv_f32: m_attn.load_function("entity_fa2_bwd_dq_dkdv_f32")?,
            entity_xattn_ego_fwd_bf16: m_xattn.load_function("entity_xattn_ego_fwd_bf16")?,
            entity_xattn_ego_bwd_bf16: m_xattn.load_function("entity_xattn_ego_bwd_bf16")?,
            entity_xattn_ego_absorbed_fwd_bf16_ragged: m_xattn
                .load_function("entity_xattn_ego_absorbed_fwd_bf16_ragged")?,
            entity_xattn_ego_absorbed_bwd_bf16_ragged: m_xattn
                .load_function("entity_xattn_ego_absorbed_bwd_bf16_ragged")?,
            entity_xattn_ego_fwd_bf16_ragged: m_xattn
                .load_function("entity_xattn_ego_fwd_bf16_ragged")?,
            entity_xattn_ego_bwd_bf16_ragged: m_xattn
                .load_function("entity_xattn_ego_bwd_bf16_ragged")?,
            rmsnorm_dw_tile: std::sync::atomic::AtomicU32::new((16 << 16) | 64),

            cfc_step_fwd: m_cfc.load_function("cfc_step_fwd")?,
            cfc_step_bwd: m_cfc.load_function("cfc_step_bwd")?,
            glm_write_gate_fwd: m_cfc.load_function("glm_write_gate_fwd")?,
            glm_write_gate_bwd: m_cfc.load_function("glm_write_gate_bwd")?,
            glm_write_gate_fwd_bf16: m_cfc.load_function("glm_write_gate_fwd_bf16")?,
            glm_write_gate_bwd_bf16: m_cfc.load_function("glm_write_gate_bwd_bf16")?,
            inkling_read_gate_fwd: m_cfc.load_function("inkling_read_gate_fwd")?,
            inkling_read_gate_bwd_in: m_cfc.load_function("inkling_read_gate_bwd_in")?,
            inkling_read_gate_bwd_param: m_cfc.load_function("inkling_read_gate_bwd_param")?,
            inkling_read_gate_fwd_bf16: m_cfc.load_function("inkling_read_gate_fwd_bf16")?,
            inkling_read_gate_bwd_in_bf16: m_cfc.load_function("inkling_read_gate_bwd_in_bf16")?,
            inkling_read_gate_bwd_param_bf16: m_cfc
                .load_function("inkling_read_gate_bwd_param_bf16")?,
            rmsnorm_fwd_f32: m_cfc.load_function("rmsnorm_fwd_f32")?,
            rmsnorm_bwd_dx_f32: m_cfc.load_function("rmsnorm_bwd_dx_f32")?,
            rmsnorm_bwd_dw_f32: m_cfc.load_function("rmsnorm_bwd_dw_f32")?,
            rmsnorm_bwd_fused_f32: m_cfc.load_function("rmsnorm_bwd_fused_f32")?,
            rmsnorm_dw_reduce_f32: m_cfc.load_function("rmsnorm_dw_reduce_f32")?,
            rmsnorm_fused_scratch: std::sync::Mutex::new(None),
            rmsnorm_fused_rpb: std::sync::atomic::AtomicU32::new(32),
            rmsnorm_use_fused: std::sync::atomic::AtomicBool::new(true),
            rmsnorm_fwd_bf16: m_cfc.load_function("rmsnorm_fwd_bf16")?,
            rmsnorm_bwd_dx_bf16: m_cfc.load_function("rmsnorm_bwd_dx_bf16")?,
            rmsnorm_bwd_dw_bf16: m_cfc.load_function("rmsnorm_bwd_dw_bf16")?,
            swiglu_fwd_f32: m_cfc.load_function("swiglu_fwd_f32")?,
            swiglu_bwd_f32: m_cfc.load_function("swiglu_bwd_f32")?,
            swiglu_fwd_bf16: m_cfc.load_function("swiglu_fwd_bf16")?,
            swiglu_bwd_bf16: m_cfc.load_function("swiglu_bwd_bf16")?,
            swiglu_fwd_paired_bf16: m_cfc.load_function("swiglu_fwd_paired_bf16")?,
            swiglu_bwd_paired_bf16: m_cfc.load_function("swiglu_bwd_paired_bf16")?,
            f32_to_bf16: m_cfc.load_function("f32_to_bf16")?,
            bf16_to_f32: m_cfc.load_function("bf16_to_f32")?,
            add_residual_scaled_f32: m_cfc.load_function("add_residual_scaled_f32")?,
            add_residual_scaled_bf16: m_cfc.load_function("add_residual_scaled_bf16")?,

            philox_generate_u32_batch: m_es.load_function("philox_generate_u32_batch")?,
            philox_normals4_batch: m_es.load_function("philox_normals4_batch")?,
            philox_lowrank_ab: m_es.load_function("philox_lowrank_ab")?,
            eggroll_fused_perturb_add_f32: m_es.load_function("eggroll_fused_perturb_add_f32")?,
            eggroll_fused_perturb_add_bf16: m_es.load_function("eggroll_fused_perturb_add_bf16")?,
            eggroll_fused_perturb_bwd_dx_f32: m_es
                .load_function("eggroll_fused_perturb_bwd_dx_f32")?,
            loo_roll_weight_accum: m_es.load_function("loo_roll_weight_accum")?,

            ct_gae_variable_dt: m_rl.load_function("ct_gae_variable_dt")?,
            ct_gae_variable_dt_bwd: m_rl.load_function("ct_gae_variable_dt_bwd")?,
            beta_bernoulli_ctppo_loss: m_rl.load_function("beta_bernoulli_ctppo_loss")?,
            adamw_fused_bf16_shadow: m_rl.load_function("adamw_fused_bf16_shadow")?,
            zero_optimizer_state: m_rl.load_function("zero_optimizer_state")?,

            jl_init_matrix_philox: m_cm.load_function("jl_init_matrix_philox")?,
            jl_project_mirror_fwd: m_cm.load_function("jl_project_mirror_fwd")?,
            jl_project_mirror_fwd_bf16: m_cm.load_function("jl_project_mirror_fwd_bf16")?,
            dom_audit_probe_readonly: m_cm.load_function("dom_audit_probe_readonly")?,
            dom_audit_probe_readonly_bf16: m_cm.load_function("dom_audit_probe_readonly_bf16")?,
        })
    }

    // =========================================================================
    // 1. Entity FlashAttention-2 (N = 32, Dh = 32, GQA, per-sample entity_mask)
    // =========================================================================

    /// SM 8.6 Tensor-Core BF16 Entity FlashAttention-2 forward (`N = 32`, `Dh = 32`, GQA).
    /// - `q`, `o`: `[B, 32, H_q, 32]` (BF16)
    /// - `k`, `v`: `[B, 32, H_kv, 32]` (BF16)
    /// - `entity_mask`: `[B, 32]` (`u32`: `0` = masked, nonzero = valid)
    /// - `lse`: `[B, H_q, 32]` (FP32)
    /// - `attn_weights_out`: optional `[B, H_q, 32, 32]` (FP32) for UI overlay inspection
    #[allow(clippy::too_many_arguments)]
    pub fn entity_fa2_fwd_bf16<
        Q: DevicePtr<bf16>,
        K: DevicePtr<bf16>,
        V: DevicePtr<bf16>,
        M: DevicePtr<u32>,
        O: DevicePtrMut<bf16>,
        L: DevicePtrMut<f32>,
    >(
        &self,
        env: &CudaEnv,
        q: &Q,
        k: &K,
        v: &V,
        entity_mask: &M,
        o: &mut O,
        lse: &mut L,
        attn_weights_out: Option<&mut CudaSlice<f32>>,
        b: usize,
        h_q: usize,
        h_kv: usize,
        scale: f32,
    ) -> Result<()> {
        if b == 0 {
            return Ok(());
        }
        ensure!(
            h_kv > 0 && h_q > 0 && h_q % h_kv == 0,
            "entity_fa2_fwd_bf16: invalid GQA heads H_q={h_q}, H_kv={h_kv}"
        );
        let group = h_q / h_kv;
        let g_parallel = group.min(4);
        let cfg = LaunchConfig {
            grid_dim: ((b * h_kv) as u32, 1, 1),
            block_dim: ((64 * g_parallel) as u32, 1, 1),
            shared_mem_bytes: ((2 + g_parallel) * 32 * 40 * 2) as u32,
        };
        let (bi, hqi, hkvi) = (b as i32, h_q as i32, h_kv as i32);
        let (qp, _gq) = q.device_ptr(&env.stream);
        let (kp, _gk) = k.device_ptr(&env.stream);
        let (vp, _gv) = v.device_ptr(&env.stream);
        let (mp, _gm) = entity_mask.device_ptr(&env.stream);
        let (op, _go) = o.device_ptr_mut(&env.stream);
        let (lp, _gl) = lse.device_ptr_mut(&env.stream);
        let aw_guard = attn_weights_out.map(|w| w.device_ptr_mut(&env.stream));
        let aw_ptr: u64 = aw_guard.as_ref().map(|(p, _)| *p).unwrap_or(0);
        unsafe {
            env.stream
                .launch_builder(&self.entity_fa2_fwd_bf16)
                .arg(&qp)
                .arg(&kp)
                .arg(&vp)
                .arg(&mp)
                .arg(&op)
                .arg(&lp)
                .arg(&aw_ptr)
                .arg(&bi)
                .arg(&hqi)
                .arg(&hkvi)
                .arg(&scale)
                .launch(cfg)?;
        }
        Ok(())
    }

    /// SM 8.6 Tensor-Core BF16 Entity FlashAttention-2 fused backward (`dQ + dK + dV`).
    /// Single-pass deterministic GQA reduction in FP32 registers with zero float atomics.
    #[allow(clippy::too_many_arguments)]
    pub fn entity_fa2_bwd_dq_dkdv_bf16<
        Q: DevicePtr<bf16>,
        K: DevicePtr<bf16>,
        V: DevicePtr<bf16>,
        O: DevicePtr<bf16>,
        DO: DevicePtr<bf16>,
        L: DevicePtr<f32>,
        M: DevicePtr<u32>,
        DQ: DevicePtrMut<bf16>,
        DK: DevicePtrMut<bf16>,
        DV: DevicePtrMut<bf16>,
    >(
        &self,
        env: &CudaEnv,
        q: &Q,
        k: &K,
        v: &V,
        o: &O,
        do_: &DO,
        lse: &L,
        entity_mask: &M,
        dq: &mut DQ,
        dk: &mut DK,
        dv: &mut DV,
        b: usize,
        h_q: usize,
        h_kv: usize,
        scale: f32,
    ) -> Result<()> {
        if b == 0 {
            return Ok(());
        }
        ensure!(
            h_kv > 0 && h_q > 0 && h_q % h_kv == 0,
            "entity_fa2_bwd_dq_dkdv_bf16: invalid GQA heads H_q={h_q}, H_kv={h_kv}"
        );
        let cfg = LaunchConfig {
            grid_dim: ((b * h_kv) as u32, 1, 1),
            block_dim: (64, 1, 1),
            shared_mem_bytes: 6 * 32 * 40 * 2 + 2 * 32 * 4, // 15,616 bytes
        };
        let (bi, hqi, hkvi) = (b as i32, h_q as i32, h_kv as i32);
        let (qp, _gq) = q.device_ptr(&env.stream);
        let (kp, _gk) = k.device_ptr(&env.stream);
        let (vp, _gv) = v.device_ptr(&env.stream);
        let (op, _go) = o.device_ptr(&env.stream);
        let (dop, _gdo) = do_.device_ptr(&env.stream);
        let (lp, _gl) = lse.device_ptr(&env.stream);
        let (mp, _gm) = entity_mask.device_ptr(&env.stream);
        let (dqp, _gdq) = dq.device_ptr_mut(&env.stream);
        let (dkp, _gdk) = dk.device_ptr_mut(&env.stream);
        let (dvp, _gdv) = dv.device_ptr_mut(&env.stream);
        unsafe {
            env.stream
                .launch_builder(&self.entity_fa2_bwd_dq_dkdv_bf16)
                .arg(&qp)
                .arg(&kp)
                .arg(&vp)
                .arg(&op)
                .arg(&dop)
                .arg(&lp)
                .arg(&mp)
                .arg(&dqp)
                .arg(&dkp)
                .arg(&dvp)
                .arg(&bi)
                .arg(&hqi)
                .arg(&hkvi)
                .arg(&scale)
                .launch(cfg)?;
        }
        Ok(())
    }

    /// Ego-query entity cross-attention forward: one query token per sample attends to all
    /// `N = 32` key/value tokens (`Dh = 32`, GQA). Equals row `q_tok` of
    /// [`Self::entity_fa2_fwd_bf16`] at 1/32 of the attention work.
    /// - `q`, `o`: `[B, H_q, 32]` (BF16), the query token only
    /// - `k`, `v`: `[B, 32, H_kv, 32]` (BF16)
    /// - `entity_mask`: `[B, 32]` (`u32`); `q_tok` is the query token's index in that mask
    /// - `probs`: `[B, H_q, 32]` (FP32) softmax probabilities, needed by the backward
    #[allow(clippy::too_many_arguments)]
    pub fn entity_xattn_ego_fwd_bf16<
        Q: DevicePtr<bf16>,
        K: DevicePtr<bf16>,
        V: DevicePtr<bf16>,
        M: DevicePtr<u32>,
        O: DevicePtrMut<bf16>,
        P: DevicePtrMut<f32>,
    >(
        &self,
        env: &CudaEnv,
        q: &Q,
        k: &K,
        v: &V,
        entity_mask: &M,
        o: &mut O,
        probs: &mut P,
        b: usize,
        h_q: usize,
        h_kv: usize,
        q_tok: usize,
        scale: f32,
    ) -> Result<()> {
        if b == 0 {
            return Ok(());
        }
        ensure!(
            h_kv > 0 && h_q > 0 && h_q % h_kv == 0 && h_q <= 32,
            "entity_xattn_ego_fwd_bf16: invalid GQA heads H_q={h_q}, H_kv={h_kv}"
        );
        ensure!(q_tok < 32, "entity_xattn_ego_fwd_bf16: query token {q_tok} out of range");
        let cfg = LaunchConfig {
            grid_dim: (b as u32, 1, 1),
            block_dim: ((32 * h_q) as u32, 1, 1),
            shared_mem_bytes: 0,
        };
        let (bi, hqi, hkvi, qti) = (b as i32, h_q as i32, h_kv as i32, q_tok as i32);
        let (qp, _gq) = q.device_ptr(&env.stream);
        let (kp, _gk) = k.device_ptr(&env.stream);
        let (vp, _gv) = v.device_ptr(&env.stream);
        let (mp, _gm) = entity_mask.device_ptr(&env.stream);
        let (op, _go) = o.device_ptr_mut(&env.stream);
        let (pp, _gp) = probs.device_ptr_mut(&env.stream);
        unsafe {
            env.stream
                .launch_builder(&self.entity_xattn_ego_fwd_bf16)
                .arg(&qp)
                .arg(&kp)
                .arg(&vp)
                .arg(&mp)
                .arg(&op)
                .arg(&pp)
                .arg(&bi)
                .arg(&hqi)
                .arg(&hkvi)
                .arg(&qti)
                .arg(&scale)
                .launch(cfg)?;
        }
        Ok(())
    }

    /// Exact backward of [`Self::entity_xattn_ego_fwd_bf16`].
    /// - `probs`: `[B, H_q, 32]` (FP32) from the forward
    /// - `do_`, `dq`: `[B, H_q, 32]` (BF16)
    /// - `dk`, `dv`: `[B, 32, H_kv, 32]` (BF16); every row is written, masked keys get `0`
    #[allow(clippy::too_many_arguments)]
    pub fn entity_xattn_ego_bwd_bf16<
        Q: DevicePtr<bf16>,
        K: DevicePtr<bf16>,
        V: DevicePtr<bf16>,
        P: DevicePtr<f32>,
        DO: DevicePtr<bf16>,
        DQ: DevicePtrMut<bf16>,
        DK: DevicePtrMut<bf16>,
        DV: DevicePtrMut<bf16>,
    >(
        &self,
        env: &CudaEnv,
        q: &Q,
        k: &K,
        v: &V,
        probs: &P,
        do_: &DO,
        dq: &mut DQ,
        dk: &mut DK,
        dv: &mut DV,
        b: usize,
        h_q: usize,
        h_kv: usize,
        scale: f32,
    ) -> Result<()> {
        if b == 0 {
            return Ok(());
        }
        ensure!(
            h_kv > 0 && h_q > 0 && h_q % h_kv == 0,
            "entity_xattn_ego_bwd_bf16: invalid GQA heads H_q={h_q}, H_kv={h_kv}"
        );
        let group = h_q / h_kv;
        ensure!(
            matches!(group, 1 | 2 | 4 | 8),
            "entity_xattn_ego_bwd_bf16: GQA group {group} must be 1, 2, 4 or 8"
        );
        let cfg = LaunchConfig {
            grid_dim: ((b * h_kv) as u32, 1, 1),
            block_dim: ((32 * group) as u32, 1, 1),
            shared_mem_bytes: 0,
        };
        let (bi, hqi, hkvi) = (b as i32, h_q as i32, h_kv as i32);
        let (qp, _gq) = q.device_ptr(&env.stream);
        let (kp, _gk) = k.device_ptr(&env.stream);
        let (vp, _gv) = v.device_ptr(&env.stream);
        let (pp, _gp) = probs.device_ptr(&env.stream);
        let (dop, _gdo) = do_.device_ptr(&env.stream);
        let (dqp, _gdq) = dq.device_ptr_mut(&env.stream);
        let (dkp, _gdk) = dk.device_ptr_mut(&env.stream);
        let (dvp, _gdv) = dv.device_ptr_mut(&env.stream);
        unsafe {
            env.stream
                .launch_builder(&self.entity_xattn_ego_bwd_bf16)
                .arg(&qp)
                .arg(&kp)
                .arg(&vp)
                .arg(&pp)
                .arg(&dop)
                .arg(&dqp)
                .arg(&dkp)
                .arg(&dvp)
                .arg(&bi)
                .arg(&hqi)
                .arg(&hkvi)
                .arg(&scale)
                .launch(cfg)?;
        }
        Ok(())
    }

    /// Ragged (valid-token-compacted) SM 8.6 Tensor-Core BF16 Entity FlashAttention-2 forward.
    /// Reads/writes compact `[rows_pad, H, 32]` directly via `sample_offsets[B + 1]` (each `len <= 32`)
    /// and zeroes alignment-tail rows `[n_valid, rows_pad)`.
    #[allow(clippy::too_many_arguments)]
    pub fn entity_fa2_fwd_bf16_ragged<
        Q: DevicePtr<bf16>,
        K: DevicePtr<bf16>,
        V: DevicePtr<bf16>,
        S: DevicePtr<u32>,
        O: DevicePtrMut<bf16>,
        L: DevicePtrMut<f32>,
    >(
        &self,
        env: &CudaEnv,
        q: &Q,
        k: &K,
        v: &V,
        sample_offsets: &S,
        o: &mut O,
        lse: &mut L,
        b: usize,
        h_q: usize,
        h_kv: usize,
        n_valid: usize,
        rows_pad: usize,
        scale: f32,
    ) -> Result<()> {
        if b == 0 {
            return Ok(());
        }
        ensure!(
            h_kv > 0 && h_q > 0 && h_q % h_kv == 0,
            "entity_fa2_fwd_bf16_ragged: invalid GQA heads H_q={h_q}, H_kv={h_kv}"
        );
        ensure!(
            rows_pad >= n_valid,
            "entity_fa2_fwd_bf16_ragged: rows_pad ({rows_pad}) < n_valid ({n_valid})"
        );
        let group = h_q / h_kv;
        let g_parallel = group.min(4);
        let cfg = LaunchConfig {
            grid_dim: ((b * h_kv) as u32, 1, 1),
            block_dim: ((64 * g_parallel) as u32, 1, 1),
            shared_mem_bytes: ((2 + g_parallel) * 32 * 40 * 2) as u32,
        };
        let (bi, hqi, hkvi, nvi, rpi) = (
            b as i32,
            h_q as i32,
            h_kv as i32,
            n_valid as i32,
            rows_pad as i32,
        );
        let (qp, _gq) = q.device_ptr(&env.stream);
        let (kp, _gk) = k.device_ptr(&env.stream);
        let (vp, _gv) = v.device_ptr(&env.stream);
        let (sp, _gs) = sample_offsets.device_ptr(&env.stream);
        let (op, _go) = o.device_ptr_mut(&env.stream);
        let (lp, _gl) = lse.device_ptr_mut(&env.stream);
        unsafe {
            env.stream
                .launch_builder(&self.entity_fa2_fwd_bf16_ragged)
                .arg(&qp)
                .arg(&kp)
                .arg(&vp)
                .arg(&sp)
                .arg(&op)
                .arg(&lp)
                .arg(&bi)
                .arg(&hqi)
                .arg(&hkvi)
                .arg(&nvi)
                .arg(&rpi)
                .arg(&scale)
                .launch(cfg)?;
        }
        Ok(())
    }

    /// Ragged SM 8.6 Tensor-Core BF16 Entity FlashAttention-2 fused backward (`dQ + dK + dV`).
    /// Zeroes alignment-tail rows `[n_valid, rows_pad)` in `dQ`, `dK`, `dV`.
    #[allow(clippy::too_many_arguments)]
    pub fn entity_fa2_bwd_dq_dkdv_bf16_ragged<
        Q: DevicePtr<bf16>,
        K: DevicePtr<bf16>,
        V: DevicePtr<bf16>,
        O: DevicePtr<bf16>,
        DO: DevicePtr<bf16>,
        L: DevicePtr<f32>,
        S: DevicePtr<u32>,
        DQ: DevicePtrMut<bf16>,
        DK: DevicePtrMut<bf16>,
        DV: DevicePtrMut<bf16>,
    >(
        &self,
        env: &CudaEnv,
        q: &Q,
        k: &K,
        v: &V,
        o: &O,
        do_: &DO,
        lse: &L,
        sample_offsets: &S,
        dq: &mut DQ,
        dk: &mut DK,
        dv: &mut DV,
        b: usize,
        h_q: usize,
        h_kv: usize,
        n_valid: usize,
        rows_pad: usize,
        scale: f32,
    ) -> Result<()> {
        if b == 0 {
            return Ok(());
        }
        ensure!(
            h_kv > 0 && h_q > 0 && h_q % h_kv == 0,
            "entity_fa2_bwd_dq_dkdv_bf16_ragged: invalid GQA heads H_q={h_q}, H_kv={h_kv}"
        );
        ensure!(
            rows_pad >= n_valid,
            "entity_fa2_bwd_dq_dkdv_bf16_ragged: rows_pad ({rows_pad}) < n_valid ({n_valid})"
        );
        let cfg = LaunchConfig {
            grid_dim: ((b * h_kv) as u32, 1, 1),
            block_dim: (64, 1, 1),
            shared_mem_bytes: 6 * 32 * 40 * 2 + 2 * 32 * 4,
        };
        let (bi, hqi, hkvi, nvi, rpi) = (
            b as i32,
            h_q as i32,
            h_kv as i32,
            n_valid as i32,
            rows_pad as i32,
        );
        let (qp, _gq) = q.device_ptr(&env.stream);
        let (kp, _gk) = k.device_ptr(&env.stream);
        let (vp, _gv) = v.device_ptr(&env.stream);
        let (op, _go) = o.device_ptr(&env.stream);
        let (dop, _gdo) = do_.device_ptr(&env.stream);
        let (lp, _gl) = lse.device_ptr(&env.stream);
        let (sp, _gs) = sample_offsets.device_ptr(&env.stream);
        let (dqp, _gdq) = dq.device_ptr_mut(&env.stream);
        let (dkp, _gdk) = dk.device_ptr_mut(&env.stream);
        let (dvp, _gdv) = dv.device_ptr_mut(&env.stream);
        unsafe {
            env.stream
                .launch_builder(&self.entity_fa2_bwd_dq_dkdv_bf16_ragged)
                .arg(&qp)
                .arg(&kp)
                .arg(&vp)
                .arg(&op)
                .arg(&dop)
                .arg(&lp)
                .arg(&sp)
                .arg(&dqp)
                .arg(&dkp)
                .arg(&dvp)
                .arg(&bi)
                .arg(&hqi)
                .arg(&hkvi)
                .arg(&nvi)
                .arg(&rpi)
                .arg(&scale)
                .launch(cfg)?;
        }
        Ok(())
    }

    /// Weight-absorbed ragged ego-query cross-attention forward (`H_q = 8, D = 256`, `len <= 32`).
    /// Eliminates materializing `[rows, D_kv]` keys and values:
    /// `scores[b, hq, j] = scale * (q_abs[b, hq] . X[r_start + j])`,
    /// `mixed[b, hq] = sum_j P[b, hq, j] * X[r_start + j]`.
    #[allow(clippy::too_many_arguments)]
    pub fn entity_xattn_ego_absorbed_fwd_bf16_ragged<
        QA: DevicePtr<bf16>,
        X: DevicePtr<bf16>,
        S: DevicePtr<u32>,
        EM: DevicePtr<u32>,
        MX: DevicePtrMut<bf16>,
        P: DevicePtrMut<f32>,
    >(
        &self,
        env: &CudaEnv,
        q_abs: &QA,
        x: &X,
        sample_offsets: &S,
        ego_mask: &EM,
        mixed: &mut MX,
        probs: &mut P,
        b: usize,
        scale: f32,
    ) -> Result<()> {
        if b == 0 {
            return Ok(());
        }
        let cfg = LaunchConfig {
            grid_dim: (b as u32, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let bi = b as i32;
        let (qap, _gqa) = q_abs.device_ptr(&env.stream);
        let (xp, _gx) = x.device_ptr(&env.stream);
        let (sp, _gs) = sample_offsets.device_ptr(&env.stream);
        let (emp, _gem) = ego_mask.device_ptr(&env.stream);
        let (mxp, _gmx) = mixed.device_ptr_mut(&env.stream);
        let (pp, _gp) = probs.device_ptr_mut(&env.stream);
        unsafe {
            env.stream
                .launch_builder(&self.entity_xattn_ego_absorbed_fwd_bf16_ragged)
                .arg(&qap)
                .arg(&xp)
                .arg(&sp)
                .arg(&emp)
                .arg(&mxp)
                .arg(&pp)
                .arg(&bi)
                .arg(&scale)
                .launch(cfg)?;
        }
        Ok(())
    }

    /// Exact backward of [`Self::entity_xattn_ego_absorbed_fwd_bf16_ragged`].
    /// Overwrites `d_q_abs [B, 8, 256]` (BF16) and `d_x [rows_pad, 256]` (FP32, zeroing tail).
    #[allow(clippy::too_many_arguments)]
    pub fn entity_xattn_ego_absorbed_bwd_bf16_ragged<
        QA: DevicePtr<bf16>,
        X: DevicePtr<bf16>,
        P: DevicePtr<f32>,
        DMX: DevicePtr<bf16>,
        S: DevicePtr<u32>,
        EM: DevicePtr<u32>,
        DQA: DevicePtrMut<bf16>,
        DX: DevicePtrMut<f32>,
    >(
        &self,
        env: &CudaEnv,
        q_abs: &QA,
        x: &X,
        probs: &P,
        d_mixed: &DMX,
        sample_offsets: &S,
        ego_mask: &EM,
        d_q_abs: &mut DQA,
        d_x: &mut DX,
        b: usize,
        n_valid: usize,
        rows_pad: usize,
        scale: f32,
    ) -> Result<()> {
        if b == 0 {
            return Ok(());
        }
        ensure!(
            rows_pad >= n_valid,
            "entity_xattn_ego_absorbed_bwd_bf16_ragged: rows_pad ({rows_pad}) < n_valid ({n_valid})"
        );
        let cfg = LaunchConfig {
            grid_dim: (b as u32, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let (bi, nvi, rpi) = (b as i32, n_valid as i32, rows_pad as i32);
        let (qap, _gqa) = q_abs.device_ptr(&env.stream);
        let (xp, _gx) = x.device_ptr(&env.stream);
        let (pp, _gp) = probs.device_ptr(&env.stream);
        let (dmxp, _gdmx) = d_mixed.device_ptr(&env.stream);
        let (sp, _gs) = sample_offsets.device_ptr(&env.stream);
        let (emp, _gem) = ego_mask.device_ptr(&env.stream);
        let (dqap, _gdqa) = d_q_abs.device_ptr_mut(&env.stream);
        let (dxp, _gdx) = d_x.device_ptr_mut(&env.stream);
        unsafe {
            env.stream
                .launch_builder(&self.entity_xattn_ego_absorbed_bwd_bf16_ragged)
                .arg(&qap)
                .arg(&xp)
                .arg(&pp)
                .arg(&dmxp)
                .arg(&sp)
                .arg(&emp)
                .arg(&dqap)
                .arg(&dxp)
                .arg(&bi)
                .arg(&nvi)
                .arg(&rpi)
                .arg(&scale)
                .launch(cfg)?;
        }
        Ok(())
    }

    /// Ragged standard ego-query cross-attention forward (`Dh = 32`, GQA).
    #[allow(clippy::too_many_arguments)]
    pub fn entity_xattn_ego_fwd_bf16_ragged<
        Q: DevicePtr<bf16>,
        K: DevicePtr<bf16>,
        V: DevicePtr<bf16>,
        S: DevicePtr<u32>,
        EM: DevicePtr<u32>,
        O: DevicePtrMut<bf16>,
        P: DevicePtrMut<f32>,
    >(
        &self,
        env: &CudaEnv,
        q: &Q,
        k: &K,
        v: &V,
        sample_offsets: &S,
        ego_mask: &EM,
        o: &mut O,
        probs: &mut P,
        b: usize,
        h_q: usize,
        h_kv: usize,
        scale: f32,
    ) -> Result<()> {
        if b == 0 {
            return Ok(());
        }
        ensure!(
            h_kv > 0 && h_q > 0 && h_q % h_kv == 0 && h_q <= 32,
            "entity_xattn_ego_fwd_bf16_ragged: invalid GQA heads H_q={h_q}, H_kv={h_kv}"
        );
        let cfg = LaunchConfig {
            grid_dim: (b as u32, 1, 1),
            block_dim: ((32 * h_q) as u32, 1, 1),
            shared_mem_bytes: 0,
        };
        let (bi, hqi, hkvi) = (b as i32, h_q as i32, h_kv as i32);
        let (qp, _gq) = q.device_ptr(&env.stream);
        let (kp, _gk) = k.device_ptr(&env.stream);
        let (vp, _gv) = v.device_ptr(&env.stream);
        let (sp, _gs) = sample_offsets.device_ptr(&env.stream);
        let (emp, _gem) = ego_mask.device_ptr(&env.stream);
        let (op, _go) = o.device_ptr_mut(&env.stream);
        let (pp, _gp) = probs.device_ptr_mut(&env.stream);
        unsafe {
            env.stream
                .launch_builder(&self.entity_xattn_ego_fwd_bf16_ragged)
                .arg(&qp)
                .arg(&kp)
                .arg(&vp)
                .arg(&sp)
                .arg(&emp)
                .arg(&op)
                .arg(&pp)
                .arg(&bi)
                .arg(&hqi)
                .arg(&hkvi)
                .arg(&scale)
                .launch(cfg)?;
        }
        Ok(())
    }

    /// Exact backward of [`Self::entity_xattn_ego_fwd_bf16_ragged`].
    #[allow(clippy::too_many_arguments)]
    pub fn entity_xattn_ego_bwd_bf16_ragged<
        Q: DevicePtr<bf16>,
        K: DevicePtr<bf16>,
        V: DevicePtr<bf16>,
        P: DevicePtr<f32>,
        DO: DevicePtr<bf16>,
        S: DevicePtr<u32>,
        EM: DevicePtr<u32>,
        DQ: DevicePtrMut<bf16>,
        DK: DevicePtrMut<bf16>,
        DV: DevicePtrMut<bf16>,
    >(
        &self,
        env: &CudaEnv,
        q: &Q,
        k: &K,
        v: &V,
        probs: &P,
        do_: &DO,
        sample_offsets: &S,
        ego_mask: &EM,
        dq: &mut DQ,
        dk: &mut DK,
        dv: &mut DV,
        b: usize,
        h_q: usize,
        h_kv: usize,
        n_valid: usize,
        rows_pad: usize,
        scale: f32,
    ) -> Result<()> {
        if b == 0 {
            return Ok(());
        }
        ensure!(
            h_kv > 0 && h_q > 0 && h_q % h_kv == 0,
            "entity_xattn_ego_bwd_bf16_ragged: invalid GQA heads H_q={h_q}, H_kv={h_kv}"
        );
        let group = h_q / h_kv;
        ensure!(
            matches!(group, 1 | 2 | 4 | 8),
            "entity_xattn_ego_bwd_bf16_ragged: GQA group {group} must be 1, 2, 4 or 8"
        );
        ensure!(
            rows_pad >= n_valid,
            "entity_xattn_ego_bwd_bf16_ragged: rows_pad ({rows_pad}) < n_valid ({n_valid})"
        );
        let cfg = LaunchConfig {
            grid_dim: ((b * h_kv) as u32, 1, 1),
            block_dim: ((32 * group) as u32, 1, 1),
            shared_mem_bytes: 0,
        };
        let (bi, hqi, hkvi, nvi, rpi) = (
            b as i32,
            h_q as i32,
            h_kv as i32,
            n_valid as i32,
            rows_pad as i32,
        );
        let (qp, _gq) = q.device_ptr(&env.stream);
        let (kp, _gk) = k.device_ptr(&env.stream);
        let (vp, _gv) = v.device_ptr(&env.stream);
        let (pp, _gp) = probs.device_ptr(&env.stream);
        let (dop, _gdo) = do_.device_ptr(&env.stream);
        let (sp, _gs) = sample_offsets.device_ptr(&env.stream);
        let (emp, _gem) = ego_mask.device_ptr(&env.stream);
        let (dqp, _gdq) = dq.device_ptr_mut(&env.stream);
        let (dkp, _gdk) = dk.device_ptr_mut(&env.stream);
        let (dvp, _gdv) = dv.device_ptr_mut(&env.stream);
        unsafe {
            env.stream
                .launch_builder(&self.entity_xattn_ego_bwd_bf16_ragged)
                .arg(&qp)
                .arg(&kp)
                .arg(&vp)
                .arg(&pp)
                .arg(&dop)
                .arg(&sp)
                .arg(&emp)
                .arg(&dqp)
                .arg(&dkp)
                .arg(&dvp)
                .arg(&bi)
                .arg(&hqi)
                .arg(&hkvi)
                .arg(&nvi)
                .arg(&rpi)
                .arg(&scale)
                .launch(cfg)?;
        }
        Ok(())
    }

    /// Exact FP32 Entity Attention forward (`N = 32`, `Dh = 32`, GQA, per-sample `entity_mask`).
    #[allow(clippy::too_many_arguments)]
    pub fn entity_fa2_fwd_f32<
        Q: DevicePtr<f32>,
        K: DevicePtr<f32>,
        V: DevicePtr<f32>,
        M: DevicePtr<u32>,
        O: DevicePtrMut<f32>,
        L: DevicePtrMut<f32>,
    >(
        &self,
        env: &CudaEnv,
        q: &Q,
        k: &K,
        v: &V,
        entity_mask: &M,
        o: &mut O,
        lse: &mut L,
        attn_weights_out: Option<&mut CudaSlice<f32>>,
        b: usize,
        h_q: usize,
        h_kv: usize,
        scale: f32,
    ) -> Result<()> {
        if b == 0 {
            return Ok(());
        }
        ensure!(
            h_kv > 0 && h_q > 0 && h_q % h_kv == 0,
            "entity_fa2_fwd_f32: invalid GQA heads H_q={h_q}, H_kv={h_kv}"
        );
        let cfg = LaunchConfig {
            grid_dim: ((b * h_q) as u32, 1, 1),
            block_dim: (32, 1, 1),
            shared_mem_bytes: 0,
        };
        let (bi, hqi, hkvi) = (b as i32, h_q as i32, h_kv as i32);
        let (qp, _gq) = q.device_ptr(&env.stream);
        let (kp, _gk) = k.device_ptr(&env.stream);
        let (vp, _gv) = v.device_ptr(&env.stream);
        let (mp, _gm) = entity_mask.device_ptr(&env.stream);
        let (op, _go) = o.device_ptr_mut(&env.stream);
        let (lp, _gl) = lse.device_ptr_mut(&env.stream);
        let aw_guard = attn_weights_out.map(|w| w.device_ptr_mut(&env.stream));
        let aw_ptr: u64 = aw_guard.as_ref().map(|(p, _)| *p).unwrap_or(0);
        unsafe {
            env.stream
                .launch_builder(&self.entity_fa2_fwd_f32)
                .arg(&qp)
                .arg(&kp)
                .arg(&vp)
                .arg(&mp)
                .arg(&op)
                .arg(&lp)
                .arg(&aw_ptr)
                .arg(&bi)
                .arg(&hqi)
                .arg(&hkvi)
                .arg(&scale)
                .launch(cfg)?;
        }
        Ok(())
    }

    /// Exact FP32 Entity Attention fused backward (`dQ + dK + dV`, deterministic GQA reduction).
    #[allow(clippy::too_many_arguments)]
    pub fn entity_fa2_bwd_dq_dkdv_f32<
        Q: DevicePtr<f32>,
        K: DevicePtr<f32>,
        V: DevicePtr<f32>,
        O: DevicePtr<f32>,
        DO: DevicePtr<f32>,
        L: DevicePtr<f32>,
        M: DevicePtr<u32>,
        DQ: DevicePtrMut<f32>,
        DK: DevicePtrMut<f32>,
        DV: DevicePtrMut<f32>,
    >(
        &self,
        env: &CudaEnv,
        q: &Q,
        k: &K,
        v: &V,
        o: &O,
        do_: &DO,
        lse: &L,
        entity_mask: &M,
        dq: &mut DQ,
        dk: &mut DK,
        dv: &mut DV,
        b: usize,
        h_q: usize,
        h_kv: usize,
        scale: f32,
    ) -> Result<()> {
        if b == 0 {
            return Ok(());
        }
        ensure!(
            h_kv > 0 && h_q > 0 && h_q % h_kv == 0,
            "entity_fa2_bwd_dq_dkdv_f32: invalid GQA heads H_q={h_q}, H_kv={h_kv}"
        );
        let cfg = LaunchConfig {
            grid_dim: ((b * h_kv) as u32, 1, 1),
            block_dim: (32, 1, 1),
            shared_mem_bytes: 0,
        };
        let (bi, hqi, hkvi) = (b as i32, h_q as i32, h_kv as i32);
        let (qp, _gq) = q.device_ptr(&env.stream);
        let (kp, _gk) = k.device_ptr(&env.stream);
        let (vp, _gv) = v.device_ptr(&env.stream);
        let (op, _go) = o.device_ptr(&env.stream);
        let (dop, _gdo) = do_.device_ptr(&env.stream);
        let (lp, _gl) = lse.device_ptr(&env.stream);
        let (mp, _gm) = entity_mask.device_ptr(&env.stream);
        let (dqp, _gdq) = dq.device_ptr_mut(&env.stream);
        let (dkp, _gdk) = dk.device_ptr_mut(&env.stream);
        let (dvp, _gdv) = dv.device_ptr_mut(&env.stream);
        unsafe {
            env.stream
                .launch_builder(&self.entity_fa2_bwd_dq_dkdv_f32)
                .arg(&qp)
                .arg(&kp)
                .arg(&vp)
                .arg(&op)
                .arg(&dop)
                .arg(&lp)
                .arg(&mp)
                .arg(&dqp)
                .arg(&dkp)
                .arg(&dvp)
                .arg(&bi)
                .arg(&hqi)
                .arg(&hkvi)
                .arg(&scale)
                .launch(cfg)?;
        }
        Ok(())
    }

    // =========================================================================
    // 2. CfC & Looped Core Kernels
    // =========================================================================

    /// Closed-Form Continuous-Time (`CfC`) step forward.
    #[allow(clippy::too_many_arguments)]
    pub fn cfc_step_fwd<
        T: DevicePtr<f32>,
        F: DevicePtr<f32>,
        G1: DevicePtr<f32>,
        G2: DevicePtr<f32>,
        DT: DevicePtr<f32>,
        Z: DevicePtrMut<f32>,
    >(
        &self,
        env: &CudaEnv,
        raw_tau: &T,
        f_gate: &F,
        g1: &G1,
        g2: &G2,
        dt_e: &DT,
        z_out: &mut Z,
        b: usize,
        d: usize,
        tau_min: f32,
    ) -> Result<()> {
        let total = b * d;
        if total == 0 {
            return Ok(());
        }
        let block = 256u32;
        let cfg = LaunchConfig {
            grid_dim: (grid_1d(total, block), 1, 1),
            block_dim: (block, 1, 1),
            shared_mem_bytes: 0,
        };
        let (bi, di) = (b as i32, d as i32);
        let (tp, _gt) = raw_tau.device_ptr(&env.stream);
        let (fp, _gf) = f_gate.device_ptr(&env.stream);
        let (g1p, _gg1) = g1.device_ptr(&env.stream);
        let (g2p, _gg2) = g2.device_ptr(&env.stream);
        let (dtp, _gdt) = dt_e.device_ptr(&env.stream);
        let (zp, _gz) = z_out.device_ptr_mut(&env.stream);
        unsafe {
            env.stream
                .launch_builder(&self.cfc_step_fwd)
                .arg(&tp)
                .arg(&fp)
                .arg(&g1p)
                .arg(&g2p)
                .arg(&dtp)
                .arg(&zp)
                .arg(&bi)
                .arg(&di)
                .arg(&tau_min)
                .launch(cfg)?;
        }
        Ok(())
    }

    /// Closed-Form Continuous-Time (`CfC`) analytic backward wrt `(raw_tau, f_gate, g1, g2)`.
    #[allow(clippy::too_many_arguments)]
    pub fn cfc_step_bwd<
        DZ: DevicePtr<f32>,
        T: DevicePtr<f32>,
        F: DevicePtr<f32>,
        G1: DevicePtr<f32>,
        G2: DevicePtr<f32>,
        DT: DevicePtr<f32>,
        DTau: DevicePtrMut<f32>,
        DF: DevicePtrMut<f32>,
        DG1: DevicePtrMut<f32>,
        DG2: DevicePtrMut<f32>,
    >(
        &self,
        env: &CudaEnv,
        dz: &DZ,
        raw_tau: &T,
        f_gate: &F,
        g1: &G1,
        g2: &G2,
        dt_e: &DT,
        d_raw_tau: &mut DTau,
        d_f_gate: &mut DF,
        d_g1: &mut DG1,
        d_g2: &mut DG2,
        b: usize,
        d: usize,
        tau_min: f32,
    ) -> Result<()> {
        let total = b * d;
        if total == 0 {
            return Ok(());
        }
        let block = 256u32;
        let cfg = LaunchConfig {
            grid_dim: (grid_1d(total, block), 1, 1),
            block_dim: (block, 1, 1),
            shared_mem_bytes: 0,
        };
        let (bi, di) = (b as i32, d as i32);
        let (dzp, _gdz) = dz.device_ptr(&env.stream);
        let (tp, _gt) = raw_tau.device_ptr(&env.stream);
        let (fp, _gf) = f_gate.device_ptr(&env.stream);
        let (g1p, _gg1) = g1.device_ptr(&env.stream);
        let (g2p, _gg2) = g2.device_ptr(&env.stream);
        let (dtp, _gdt) = dt_e.device_ptr(&env.stream);
        let (dtau_p, _gdtau) = d_raw_tau.device_ptr_mut(&env.stream);
        let (dfp, _gdf) = d_f_gate.device_ptr_mut(&env.stream);
        let (dg1p, _gdg1) = d_g1.device_ptr_mut(&env.stream);
        let (dg2p, _gdg2) = d_g2.device_ptr_mut(&env.stream);
        unsafe {
            env.stream
                .launch_builder(&self.cfc_step_bwd)
                .arg(&dzp)
                .arg(&tp)
                .arg(&fp)
                .arg(&g1p)
                .arg(&g2p)
                .arg(&dtp)
                .arg(&dtau_p)
                .arg(&dfp)
                .arg(&dg1p)
                .arg(&dg2p)
                .arg(&bi)
                .arg(&di)
                .arg(&tau_min)
                .launch(cfg)?;
        }
        Ok(())
    }

    /// GLM-5.4 conservative write gate forward (FP32): `beta = sigmoid(gate_logit + logit_bias)`.
    #[allow(clippy::too_many_arguments)]
    pub fn glm_write_gate_fwd<
        HP: DevicePtr<f32>,
        HR: DevicePtr<f32>,
        GL: DevicePtr<f32>,
        HO: DevicePtrMut<f32>,
    >(
        &self,
        env: &CudaEnv,
        h_prev: &HP,
        h_raw: &HR,
        gate_logit: &GL,
        h_out: &mut HO,
        n: usize,
        d: usize,
        beta_dim: usize,
        logit_bias: f32,
    ) -> Result<()> {
        ensure!(
            beta_dim == 1 || beta_dim == d,
            "glm_write_gate_fwd: beta_dim must be 1 or D={d}, got {beta_dim}"
        );
        let total = n * d;
        if total == 0 {
            return Ok(());
        }
        let block = 256u32;
        let cfg = LaunchConfig {
            grid_dim: (grid_1d(total, block), 1, 1),
            block_dim: (block, 1, 1),
            shared_mem_bytes: 0,
        };
        let (ni, di, bdi) = (n as i32, d as i32, beta_dim as i32);
        let (hpp, _ghp) = h_prev.device_ptr(&env.stream);
        let (hrp, _ghr) = h_raw.device_ptr(&env.stream);
        let (glp, _ggl) = gate_logit.device_ptr(&env.stream);
        let (hop, _gho) = h_out.device_ptr_mut(&env.stream);
        unsafe {
            env.stream
                .launch_builder(&self.glm_write_gate_fwd)
                .arg(&hpp)
                .arg(&hrp)
                .arg(&glp)
                .arg(&hop)
                .arg(&ni)
                .arg(&di)
                .arg(&bdi)
                .arg(&logit_bias)
                .launch(cfg)?;
        }
        Ok(())
    }

    /// GLM-5.4 conservative write gate backward (FP32, deterministic zero-atomic reduction).
    #[allow(clippy::too_many_arguments)]
    pub fn glm_write_gate_bwd<
        DHO: DevicePtr<f32>,
        HP: DevicePtr<f32>,
        HR: DevicePtr<f32>,
        GL: DevicePtr<f32>,
        DHP: DevicePtrMut<f32>,
        DHR: DevicePtrMut<f32>,
        DGL: DevicePtrMut<f32>,
    >(
        &self,
        env: &CudaEnv,
        dh_out: &DHO,
        h_prev: &HP,
        h_raw: &HR,
        gate_logit: &GL,
        dh_prev: &mut DHP,
        dh_raw: &mut DHR,
        d_gate_logit: &mut DGL,
        n: usize,
        d: usize,
        beta_dim: usize,
        logit_bias: f32,
    ) -> Result<()> {
        ensure!(
            beta_dim == 1 || beta_dim == d,
            "glm_write_gate_bwd: beta_dim must be 1 or D={d}, got {beta_dim}"
        );
        if n == 0 || d == 0 {
            return Ok(());
        }
        let block = next_pow2_capped(d, 512);
        let cfg = LaunchConfig {
            grid_dim: (n as u32, 1, 1),
            block_dim: (block, 1, 1),
            shared_mem_bytes: if beta_dim == 1 { block * 4 } else { 0 },
        };
        let (ni, di, bdi) = (n as i32, d as i32, beta_dim as i32);
        let (dhop, _gdho) = dh_out.device_ptr(&env.stream);
        let (hpp, _ghp) = h_prev.device_ptr(&env.stream);
        let (hrp, _ghr) = h_raw.device_ptr(&env.stream);
        let (glp, _ggl) = gate_logit.device_ptr(&env.stream);
        let (dhpp, _gdhp) = dh_prev.device_ptr_mut(&env.stream);
        let (dhrp, _gdhr) = dh_raw.device_ptr_mut(&env.stream);
        let (dglp, _gdgl) = d_gate_logit.device_ptr_mut(&env.stream);
        unsafe {
            env.stream
                .launch_builder(&self.glm_write_gate_bwd)
                .arg(&dhop)
                .arg(&hpp)
                .arg(&hrp)
                .arg(&glp)
                .arg(&dhpp)
                .arg(&dhrp)
                .arg(&dglp)
                .arg(&ni)
                .arg(&di)
                .arg(&bdi)
                .arg(&logit_bias)
                .launch(cfg)?;
        }
        Ok(())
    }

    /// GLM-5.4 conservative write gate forward (BF16).
    #[allow(clippy::too_many_arguments)]
    pub fn glm_write_gate_fwd_bf16<
        HP: DevicePtr<bf16>,
        HR: DevicePtr<bf16>,
        GL: DevicePtr<bf16>,
        HO: DevicePtrMut<bf16>,
    >(
        &self,
        env: &CudaEnv,
        h_prev: &HP,
        h_raw: &HR,
        gate_logit: &GL,
        h_out: &mut HO,
        n: usize,
        d: usize,
        beta_dim: usize,
        logit_bias: f32,
    ) -> Result<()> {
        ensure!(
            beta_dim == 1 || beta_dim == d,
            "glm_write_gate_fwd_bf16: beta_dim must be 1 or D={d}, got {beta_dim}"
        );
        let total = n * d;
        if total == 0 {
            return Ok(());
        }
        let block = 256u32;
        let cfg = LaunchConfig {
            grid_dim: (grid_1d(total, block), 1, 1),
            block_dim: (block, 1, 1),
            shared_mem_bytes: 0,
        };
        let (ni, di, bdi) = (n as i32, d as i32, beta_dim as i32);
        let (hpp, _ghp) = h_prev.device_ptr(&env.stream);
        let (hrp, _ghr) = h_raw.device_ptr(&env.stream);
        let (glp, _ggl) = gate_logit.device_ptr(&env.stream);
        let (hop, _gho) = h_out.device_ptr_mut(&env.stream);
        unsafe {
            env.stream
                .launch_builder(&self.glm_write_gate_fwd_bf16)
                .arg(&hpp)
                .arg(&hrp)
                .arg(&glp)
                .arg(&hop)
                .arg(&ni)
                .arg(&di)
                .arg(&bdi)
                .arg(&logit_bias)
                .launch(cfg)?;
        }
        Ok(())
    }

    /// GLM-5.4 conservative write gate backward (BF16).
    #[allow(clippy::too_many_arguments)]
    pub fn glm_write_gate_bwd_bf16<
        DHO: DevicePtr<bf16>,
        HP: DevicePtr<bf16>,
        HR: DevicePtr<bf16>,
        GL: DevicePtr<bf16>,
        DHP: DevicePtrMut<bf16>,
        DHR: DevicePtrMut<bf16>,
        DGL: DevicePtrMut<bf16>,
    >(
        &self,
        env: &CudaEnv,
        dh_out: &DHO,
        h_prev: &HP,
        h_raw: &HR,
        gate_logit: &GL,
        dh_prev: &mut DHP,
        dh_raw: &mut DHR,
        d_gate_logit: &mut DGL,
        n: usize,
        d: usize,
        beta_dim: usize,
        logit_bias: f32,
    ) -> Result<()> {
        ensure!(
            beta_dim == 1 || beta_dim == d,
            "glm_write_gate_bwd_bf16: beta_dim must be 1 or D={d}, got {beta_dim}"
        );
        if n == 0 || d == 0 {
            return Ok(());
        }
        let block = next_pow2_capped(d, 512);
        let cfg = LaunchConfig {
            grid_dim: (n as u32, 1, 1),
            block_dim: (block, 1, 1),
            shared_mem_bytes: if beta_dim == 1 { block * 4 } else { 0 },
        };
        let (ni, di, bdi) = (n as i32, d as i32, beta_dim as i32);
        let (dhop, _gdho) = dh_out.device_ptr(&env.stream);
        let (hpp, _ghp) = h_prev.device_ptr(&env.stream);
        let (hrp, _ghr) = h_raw.device_ptr(&env.stream);
        let (glp, _ggl) = gate_logit.device_ptr(&env.stream);
        let (dhpp, _gdhp) = dh_prev.device_ptr_mut(&env.stream);
        let (dhrp, _gdhr) = dh_raw.device_ptr_mut(&env.stream);
        let (dglp, _gdgl) = d_gate_logit.device_ptr_mut(&env.stream);
        unsafe {
            env.stream
                .launch_builder(&self.glm_write_gate_bwd_bf16)
                .arg(&dhop)
                .arg(&hpp)
                .arg(&hrp)
                .arg(&glp)
                .arg(&dhpp)
                .arg(&dhrp)
                .arg(&dglp)
                .arg(&ni)
                .arg(&di)
                .arg(&bdi)
                .arg(&logit_bias)
                .launch(cfg)?;
        }
        Ok(())
    }

    /// Inkling 2 Mini zero-init read gate forward (FP32):
    /// `h_in = h + g_read_1 * h_pre + g_read_2 * m_prev`.
    #[allow(clippy::too_many_arguments)]
    pub fn inkling_read_gate_fwd<
        H: DevicePtr<f32>,
        HP: DevicePtr<f32>,
        MP: DevicePtr<f32>,
        G1: DevicePtr<f32>,
        G2: DevicePtr<f32>,
        HI: DevicePtrMut<f32>,
    >(
        &self,
        env: &CudaEnv,
        h: &H,
        h_pre: &HP,
        m_prev: &MP,
        g_read_1: &G1,
        g_read_2: &G2,
        h_in: &mut HI,
        n: usize,
        d: usize,
    ) -> Result<()> {
        let total = n * d;
        if total == 0 {
            return Ok(());
        }
        let block = 256u32;
        let cfg = LaunchConfig {
            grid_dim: (grid_1d(total, block), 1, 1),
            block_dim: (block, 1, 1),
            shared_mem_bytes: 0,
        };
        let (ni, di) = (n as i32, d as i32);
        let (hp, _gh) = h.device_ptr(&env.stream);
        let (hpp, _ghp) = h_pre.device_ptr(&env.stream);
        let (mpp, _gmp) = m_prev.device_ptr(&env.stream);
        let (g1p, _gg1) = g_read_1.device_ptr(&env.stream);
        let (g2p, _gg2) = g_read_2.device_ptr(&env.stream);
        let (hip, _ghi) = h_in.device_ptr_mut(&env.stream);
        unsafe {
            env.stream
                .launch_builder(&self.inkling_read_gate_fwd)
                .arg(&hp)
                .arg(&hpp)
                .arg(&mpp)
                .arg(&g1p)
                .arg(&g2p)
                .arg(&hip)
                .arg(&ni)
                .arg(&di)
                .launch(cfg)?;
        }
        Ok(())
    }

    /// Inkling 2 Mini zero-init read gate backward (FP32, accumulates into `dg_read_1`, `dg_read_2`).
    #[allow(clippy::too_many_arguments)]
    pub fn inkling_read_gate_bwd<
        DHI: DevicePtr<f32>,
        HP: DevicePtr<f32>,
        MP: DevicePtr<f32>,
        G1: DevicePtr<f32>,
        G2: DevicePtr<f32>,
        DH: DevicePtrMut<f32>,
        DHP: DevicePtrMut<f32>,
        DMP: DevicePtrMut<f32>,
        DG1: DevicePtrMut<f32>,
        DG2: DevicePtrMut<f32>,
    >(
        &self,
        env: &CudaEnv,
        dh_in: &DHI,
        h_pre: &HP,
        m_prev: &MP,
        g_read_1: &G1,
        g_read_2: &G2,
        dh: &mut DH,
        dh_pre: &mut DHP,
        dm_prev: &mut DMP,
        dg_read_1: &mut DG1,
        dg_read_2: &mut DG2,
        n: usize,
        d: usize,
    ) -> Result<()> {
        let total = n * d;
        if total == 0 {
            return Ok(());
        }
        let (ni, di) = (n as i32, d as i32);
        let (dhip, _gdhi) = dh_in.device_ptr(&env.stream);
        let (hpp, _ghp) = h_pre.device_ptr(&env.stream);
        let (mpp, _gmp) = m_prev.device_ptr(&env.stream);
        let (g1p, _gg1) = g_read_1.device_ptr(&env.stream);
        let (g2p, _gg2) = g_read_2.device_ptr(&env.stream);
        let (dhp, _gdh) = dh.device_ptr_mut(&env.stream);
        let (dhpp, _gdhp) = dh_pre.device_ptr_mut(&env.stream);
        let (dmpp, _gdmp) = dm_prev.device_ptr_mut(&env.stream);
        let (dg1p, _gdg1) = dg_read_1.device_ptr_mut(&env.stream);
        let (dg2p, _gdg2) = dg_read_2.device_ptr_mut(&env.stream);

        let block_in = 256u32;
        let cfg_in = LaunchConfig {
            grid_dim: (grid_1d(total, block_in), 1, 1),
            block_dim: (block_in, 1, 1),
            shared_mem_bytes: 0,
        };
        unsafe {
            env.stream
                .launch_builder(&self.inkling_read_gate_bwd_in)
                .arg(&dhip)
                .arg(&g1p)
                .arg(&g2p)
                .arg(&dhp)
                .arg(&dhpp)
                .arg(&dmpp)
                .arg(&ni)
                .arg(&di)
                .launch(cfg_in)?;
        }

        let ty_dim = 32u32;
        let cfg_p = LaunchConfig {
            grid_dim: (d.div_ceil(32) as u32, 1, 1),
            block_dim: (32, ty_dim, 1),
            shared_mem_bytes: 2 * ty_dim * 33 * 4,
        };
        unsafe {
            env.stream
                .launch_builder(&self.inkling_read_gate_bwd_param)
                .arg(&dhip)
                .arg(&hpp)
                .arg(&mpp)
                .arg(&dg1p)
                .arg(&dg2p)
                .arg(&ni)
                .arg(&di)
                .launch(cfg_p)?;
        }
        Ok(())
    }

    /// Inkling 2 Mini zero-init read gate forward (BF16 activations, FP32 gates).
    #[allow(clippy::too_many_arguments)]
    pub fn inkling_read_gate_fwd_bf16<
        H: DevicePtr<bf16>,
        HP: DevicePtr<bf16>,
        MP: DevicePtr<bf16>,
        G1: DevicePtr<f32>,
        G2: DevicePtr<f32>,
        HI: DevicePtrMut<bf16>,
    >(
        &self,
        env: &CudaEnv,
        h: &H,
        h_pre: &HP,
        m_prev: &MP,
        g_read_1: &G1,
        g_read_2: &G2,
        h_in: &mut HI,
        n: usize,
        d: usize,
    ) -> Result<()> {
        let total = n * d;
        if total == 0 {
            return Ok(());
        }
        let block = 256u32;
        let cfg = LaunchConfig {
            grid_dim: (grid_1d(total, block), 1, 1),
            block_dim: (block, 1, 1),
            shared_mem_bytes: 0,
        };
        let (ni, di) = (n as i32, d as i32);
        let (hp, _gh) = h.device_ptr(&env.stream);
        let (hpp, _ghp) = h_pre.device_ptr(&env.stream);
        let (mpp, _gmp) = m_prev.device_ptr(&env.stream);
        let (g1p, _gg1) = g_read_1.device_ptr(&env.stream);
        let (g2p, _gg2) = g_read_2.device_ptr(&env.stream);
        let (hip, _ghi) = h_in.device_ptr_mut(&env.stream);
        unsafe {
            env.stream
                .launch_builder(&self.inkling_read_gate_fwd_bf16)
                .arg(&hp)
                .arg(&hpp)
                .arg(&mpp)
                .arg(&g1p)
                .arg(&g2p)
                .arg(&hip)
                .arg(&ni)
                .arg(&di)
                .launch(cfg)?;
        }
        Ok(())
    }

    /// Inkling 2 Mini zero-init read gate backward (BF16 activations, FP32 gate params/grads).
    #[allow(clippy::too_many_arguments)]
    pub fn inkling_read_gate_bwd_bf16<
        DHI: DevicePtr<bf16>,
        HP: DevicePtr<bf16>,
        MP: DevicePtr<bf16>,
        G1: DevicePtr<f32>,
        G2: DevicePtr<f32>,
        DH: DevicePtrMut<bf16>,
        DHP: DevicePtrMut<bf16>,
        DMP: DevicePtrMut<bf16>,
        DG1: DevicePtrMut<f32>,
        DG2: DevicePtrMut<f32>,
    >(
        &self,
        env: &CudaEnv,
        dh_in: &DHI,
        h_pre: &HP,
        m_prev: &MP,
        g_read_1: &G1,
        g_read_2: &G2,
        dh: &mut DH,
        dh_pre: &mut DHP,
        dm_prev: &mut DMP,
        dg_read_1: &mut DG1,
        dg_read_2: &mut DG2,
        n: usize,
        d: usize,
    ) -> Result<()> {
        let total = n * d;
        if total == 0 {
            return Ok(());
        }
        let (ni, di) = (n as i32, d as i32);
        let (dhip, _gdhi) = dh_in.device_ptr(&env.stream);
        let (hpp, _ghp) = h_pre.device_ptr(&env.stream);
        let (mpp, _gmp) = m_prev.device_ptr(&env.stream);
        let (g1p, _gg1) = g_read_1.device_ptr(&env.stream);
        let (g2p, _gg2) = g_read_2.device_ptr(&env.stream);
        let (dhp, _gdh) = dh.device_ptr_mut(&env.stream);
        let (dhpp, _gdhp) = dh_pre.device_ptr_mut(&env.stream);
        let (dmpp, _gdmp) = dm_prev.device_ptr_mut(&env.stream);
        let (dg1p, _gdg1) = dg_read_1.device_ptr_mut(&env.stream);
        let (dg2p, _gdg2) = dg_read_2.device_ptr_mut(&env.stream);

        let block_in = 256u32;
        let cfg_in = LaunchConfig {
            grid_dim: (grid_1d(total, block_in), 1, 1),
            block_dim: (block_in, 1, 1),
            shared_mem_bytes: 0,
        };
        unsafe {
            env.stream
                .launch_builder(&self.inkling_read_gate_bwd_in_bf16)
                .arg(&dhip)
                .arg(&g1p)
                .arg(&g2p)
                .arg(&dhp)
                .arg(&dhpp)
                .arg(&dmpp)
                .arg(&ni)
                .arg(&di)
                .launch(cfg_in)?;
        }

        let ty_dim = 32u32;
        let cfg_p = LaunchConfig {
            grid_dim: (d.div_ceil(32) as u32, 1, 1),
            block_dim: (32, ty_dim, 1),
            shared_mem_bytes: 2 * ty_dim * 33 * 4,
        };
        unsafe {
            env.stream
                .launch_builder(&self.inkling_read_gate_bwd_param_bf16)
                .arg(&dhip)
                .arg(&hpp)
                .arg(&mpp)
                .arg(&dg1p)
                .arg(&dg2p)
                .arg(&ni)
                .arg(&di)
                .launch(cfg_p)?;
        }
        Ok(())
    }

    /// `RMSNorm` forward (FP32).
    #[allow(clippy::too_many_arguments)]
    pub fn rmsnorm_fwd<
        X: DevicePtr<f32>,
        W: DevicePtr<f32>,
        Y: DevicePtrMut<f32>,
        R: DevicePtrMut<f32>,
    >(
        &self,
        env: &CudaEnv,
        x: &X,
        w: &W,
        y: &mut Y,
        inv_rms: &mut R,
        n: usize,
        d: usize,
        eps: f32,
    ) -> Result<()> {
        if n == 0 || d == 0 {
            return Ok(());
        }
        let (xp, _gx) = x.device_ptr(&env.stream);
        let (wp, _gw) = w.device_ptr(&env.stream);
        let (yp, _gy) = y.device_ptr_mut(&env.stream);
        let (rp, _gr) = inv_rms.device_ptr_mut(&env.stream);
        let block = next_pow2_capped(d, 512);
        let cfg = LaunchConfig {
            grid_dim: (n as u32, 1, 1),
            block_dim: (block, 1, 1),
            shared_mem_bytes: block.max(32) * 4,
        };
        let (ni, di) = (n as i32, d as i32);
        unsafe {
            env.stream
                .launch_builder(&self.rmsnorm_fwd_f32)
                .arg(&xp)
                .arg(&wp)
                .arg(&yp)
                .arg(&rp)
                .arg(&ni)
                .arg(&di)
                .arg(&eps)
                .launch(cfg)?;
        }
        Ok(())
    }

    /// Set the block shape of the FP32 `RMSNorm` dW column reduction: `columns` adjacent columns
    /// per block (a multiple of 8, so each row read is whole 32-byte sectors) times `lanes` row
    /// lanes, at most 1024 threads. The result is a deterministic fixed-order sum for any shape;
    /// only speed (and float rounding) depends on it. Used by benchmarks to compare shapes.
    pub fn set_rmsnorm_dw_tile(&self, columns: u32, lanes: u32) -> Result<()> {
        ensure!(
            columns >= 8 && columns % 8 == 0 && lanes >= 1 && columns * lanes <= 1024,
            "invalid RMSNorm dW tile {columns} x {lanes}"
        );
        self.rmsnorm_dw_tile
            .store((columns << 16) | lanes, std::sync::atomic::Ordering::Relaxed);
        Ok(())
    }

    /// Toggle whether [`Self::rmsnorm_bwd_fused`] uses the fused kernel or delegates to the
    /// separate dx+dw kernels. For in-process A/B benchmarks; default true.
    pub fn set_rmsnorm_use_fused(&self, use_fused: bool) {
        self.rmsnorm_use_fused.store(use_fused, std::sync::atomic::Ordering::Relaxed);
    }

    /// Rows per block of the fused RMSNorm backward ([`Self::rmsnorm_bwd_fused`]). The result is
    /// a deterministic fixed-order sum for any value; only speed (and float rounding) depends on it.
    pub fn set_rmsnorm_fused_rpb(&self, rpb: u32) -> Result<()> {
        ensure!(rpb >= 1 && rpb <= 1024, "invalid fused RMSNorm rows-per-block {rpb}");
        self.rmsnorm_fused_rpb.store(rpb, std::sync::atomic::Ordering::Relaxed);
        Ok(())
    }

    /// Fused `RMSNorm` backward: same signature and semantics as [`Self::rmsnorm_bwd`]
    /// (`dx` overwritten, `dw` accumulated), but reads `dy`/`x` once and computes both gradients
    /// in a single pass plus a tiny partial-reduction kernel. `dx` is bit-equal to the separate
    /// `dx` kernel; `dw` differs only in float summation order. Requires `d <= 1024`.
    #[allow(clippy::too_many_arguments)]
    pub fn rmsnorm_bwd_fused<
        DY: DevicePtr<f32>,
        X: DevicePtr<f32>,
        W: DevicePtr<f32>,
        R: DevicePtr<f32>,
        DX: DevicePtrMut<f32>,
        DW: DevicePtrMut<f32>,
    >(
        &self,
        env: &CudaEnv,
        dy: &DY,
        x: &X,
        w: &W,
        inv_rms: &R,
        dx: &mut DX,
        dw: &mut DW,
        n: usize,
        d: usize,
    ) -> Result<()> {
        if n == 0 || d == 0 {
            return Ok(());
        }
        if !self.rmsnorm_use_fused.load(std::sync::atomic::Ordering::Relaxed) {
            return self.rmsnorm_bwd(env, dy, x, w, inv_rms, dx, dw, n, d);
        }
        ensure!(d <= 1024, "rmsnorm_bwd_fused: d={d} exceeds 1024");
        let rpb = self.rmsnorm_fused_rpb.load(std::sync::atomic::Ordering::Relaxed) as usize;
        let n_blocks = n.div_ceil(rpb);
        let needed = n_blocks * d;
        let mut guard = self.rmsnorm_fused_scratch.lock().unwrap_or_else(|e| e.into_inner());
        let grow = match guard.as_ref() {
            Some(buf) => buf.len() < needed,
            None => true,
        };
        if grow {
            *guard = Some(env.alloc_f32(needed)?);
        }
        let partial = guard.as_ref().unwrap();
        let partial_view = partial.slice(0..needed);

        let (ni, di, rpbi) = (n as i32, d as i32, rpb as i32);
        let (dyp, _gdy) = dy.device_ptr(&env.stream);
        let (xp, _gx) = x.device_ptr(&env.stream);
        let (wp, _gw) = w.device_ptr(&env.stream);
        let (rp, _gr) = inv_rms.device_ptr(&env.stream);
        let (dxp, _gdx) = dx.device_ptr_mut(&env.stream);
        let (pp, _gp) = partial_view.device_ptr(&env.stream);
        let block_a = next_pow2_capped(d, 1024);
        let cfg_a = LaunchConfig {
            grid_dim: (n_blocks as u32, 1, 1),
            block_dim: (block_a, 1, 1),
            shared_mem_bytes: block_a.max(32) * 4,
        };
        unsafe {
            env.stream
                .launch_builder(&self.rmsnorm_bwd_fused_f32)
                .arg(&dyp)
                .arg(&xp)
                .arg(&wp)
                .arg(&rp)
                .arg(&dxp)
                .arg(&pp)
                .arg(&ni)
                .arg(&di)
                .arg(&rpbi)
                .launch(cfg_a)?;
        }
        let (dwp, _gdw) = dw.device_ptr_mut(&env.stream);
        let nbi = n_blocks as i32;
        let cfg_b = LaunchConfig {
            grid_dim: (d.div_ceil(256) as u32, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        unsafe {
            env.stream
                .launch_builder(&self.rmsnorm_dw_reduce_f32)
                .arg(&pp)
                .arg(&dwp)
                .arg(&nbi)
                .arg(&di)
                .launch(cfg_b)?;
        }
        Ok(())
    }

    /// Deterministic column-sum reduction: `dw[c] += sum_{b=0..n_blocks} partials[b * d + c]`.
    pub fn rmsnorm_dw_reduce<P: DevicePtr<f32>, DW: DevicePtrMut<f32>>(
        &self,
        env: &CudaEnv,
        partials: &P,
        dw: &mut DW,
        n_blocks: usize,
        d: usize,
    ) -> Result<()> {
        if n_blocks == 0 || d == 0 {
            return Ok(());
        }
        let (pp, _gp) = partials.device_ptr(&env.stream);
        let (dwp, _gdw) = dw.device_ptr_mut(&env.stream);
        let (nbi, di) = (n_blocks as i32, d as i32);
        let cfg = LaunchConfig {
            grid_dim: (d.div_ceil(256) as u32, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        unsafe {
            env.stream
                .launch_builder(&self.rmsnorm_dw_reduce_f32)
                .arg(&pp)
                .arg(&dwp)
                .arg(&nbi)
                .arg(&di)
                .launch(cfg)?;
        }
        Ok(())
    }

    /// `RMSNorm` backward (FP32, deterministic column reduction, accumulates into `dw`).
    #[allow(clippy::too_many_arguments)]
    pub fn rmsnorm_bwd<
        DY: DevicePtr<f32>,
        X: DevicePtr<f32>,
        W: DevicePtr<f32>,
        R: DevicePtr<f32>,
        DX: DevicePtrMut<f32>,
        DW: DevicePtrMut<f32>,
    >(
        &self,
        env: &CudaEnv,
        dy: &DY,
        x: &X,
        w: &W,
        inv_rms: &R,
        dx: &mut DX,
        dw: &mut DW,
        n: usize,
        d: usize,
    ) -> Result<()> {
        if n == 0 || d == 0 {
            return Ok(());
        }
        let (ni, di) = (n as i32, d as i32);
        let (dyp, _gdy) = dy.device_ptr(&env.stream);
        let (xp, _gx) = x.device_ptr(&env.stream);
        let (wp, _gw) = w.device_ptr(&env.stream);
        let (rp, _gr) = inv_rms.device_ptr(&env.stream);
        let (dxp, _gdx) = dx.device_ptr_mut(&env.stream);
        let (dwp, _gdw) = dw.device_ptr_mut(&env.stream);

        let block_dx = next_pow2_capped(d, 512);
        let cfg_dx = LaunchConfig {
            grid_dim: (n as u32, 1, 1),
            block_dim: (block_dx, 1, 1),
            shared_mem_bytes: block_dx.max(32) * 4,
        };
        unsafe {
            env.stream
                .launch_builder(&self.rmsnorm_bwd_dx_f32)
                .arg(&dyp)
                .arg(&xp)
                .arg(&wp)
                .arg(&rp)
                .arg(&dxp)
                .arg(&ni)
                .arg(&di)
                .launch(cfg_dx)?;
        }

        // Default 16-column tiles x 64 row lanes (16 blocks for D = 256): fastest of the shapes
        // measured on the RTX 3060 at 12288 rows (bench_trunk_op_breakdown), -16% vs 32 x 32.
        let tile = self.rmsnorm_dw_tile.load(std::sync::atomic::Ordering::Relaxed);
        let (tx_dw, ty_dw) = (tile >> 16, tile & 0xffff);
        let cfg_dw = LaunchConfig {
            grid_dim: (d.div_ceil(tx_dw as usize) as u32, 1, 1),
            block_dim: (tx_dw, ty_dw, 1),
            shared_mem_bytes: ty_dw * (tx_dw + 1) * 4,
        };
        unsafe {
            env.stream
                .launch_builder(&self.rmsnorm_bwd_dw_f32)
                .arg(&dyp)
                .arg(&xp)
                .arg(&rp)
                .arg(&dwp)
                .arg(&ni)
                .arg(&di)
                .launch(cfg_dw)?;
        }
        Ok(())
    }

    /// `RMSNorm` forward (BF16 activations, FP32 weights & `inv_rms`).
    #[allow(clippy::too_many_arguments)]
    pub fn rmsnorm_fwd_bf16<
        X: DevicePtr<bf16>,
        W: DevicePtr<f32>,
        Y: DevicePtrMut<bf16>,
        R: DevicePtrMut<f32>,
    >(
        &self,
        env: &CudaEnv,
        x: &X,
        w: &W,
        y: &mut Y,
        inv_rms: &mut R,
        n: usize,
        d: usize,
        eps: f32,
    ) -> Result<()> {
        if n == 0 || d == 0 {
            return Ok(());
        }
        let block = next_pow2_capped(d, 512);
        let cfg = LaunchConfig {
            grid_dim: (n as u32, 1, 1),
            block_dim: (block, 1, 1),
            shared_mem_bytes: block * 4,
        };
        let (ni, di) = (n as i32, d as i32);
        let (xp, _gx) = x.device_ptr(&env.stream);
        let (wp, _gw) = w.device_ptr(&env.stream);
        let (yp, _gy) = y.device_ptr_mut(&env.stream);
        let (rp, _gr) = inv_rms.device_ptr_mut(&env.stream);
        unsafe {
            env.stream
                .launch_builder(&self.rmsnorm_fwd_bf16)
                .arg(&xp)
                .arg(&wp)
                .arg(&yp)
                .arg(&rp)
                .arg(&ni)
                .arg(&di)
                .arg(&eps)
                .launch(cfg)?;
        }
        Ok(())
    }

    /// `RMSNorm` backward (BF16 activations, FP32 weights & `dw` accumulator).
    #[allow(clippy::too_many_arguments)]
    pub fn rmsnorm_bwd_bf16<
        DY: DevicePtr<bf16>,
        X: DevicePtr<bf16>,
        W: DevicePtr<f32>,
        R: DevicePtr<f32>,
        DX: DevicePtrMut<bf16>,
        DW: DevicePtrMut<f32>,
    >(
        &self,
        env: &CudaEnv,
        dy: &DY,
        x: &X,
        w: &W,
        inv_rms: &R,
        dx: &mut DX,
        dw: &mut DW,
        n: usize,
        d: usize,
    ) -> Result<()> {
        if n == 0 || d == 0 {
            return Ok(());
        }
        let (ni, di) = (n as i32, d as i32);
        let (dyp, _gdy) = dy.device_ptr(&env.stream);
        let (xp, _gx) = x.device_ptr(&env.stream);
        let (wp, _gw) = w.device_ptr(&env.stream);
        let (rp, _gr) = inv_rms.device_ptr(&env.stream);
        let (dxp, _gdx) = dx.device_ptr_mut(&env.stream);
        let (dwp, _gdw) = dw.device_ptr_mut(&env.stream);

        let block_dx = next_pow2_capped(d, 512);
        let cfg_dx = LaunchConfig {
            grid_dim: (n as u32, 1, 1),
            block_dim: (block_dx, 1, 1),
            shared_mem_bytes: block_dx * 4,
        };
        unsafe {
            env.stream
                .launch_builder(&self.rmsnorm_bwd_dx_bf16)
                .arg(&dyp)
                .arg(&xp)
                .arg(&wp)
                .arg(&rp)
                .arg(&dxp)
                .arg(&ni)
                .arg(&di)
                .launch(cfg_dx)?;
        }

        let ty_dw = 32u32;
        let cfg_dw = LaunchConfig {
            grid_dim: (d.div_ceil(32) as u32, 1, 1),
            block_dim: (32, ty_dw, 1),
            shared_mem_bytes: ty_dw * 33 * 4,
        };
        unsafe {
            env.stream
                .launch_builder(&self.rmsnorm_bwd_dw_bf16)
                .arg(&dyp)
                .arg(&xp)
                .arg(&rp)
                .arg(&dwp)
                .arg(&ni)
                .arg(&di)
                .launch(cfg_dw)?;
        }
        Ok(())
    }

    /// `SwiGLU` forward (FP32): `y = silu(u) * v`.
    pub fn swiglu_fwd<U: DevicePtr<f32>, V: DevicePtr<f32>, Y: DevicePtrMut<f32>>(
        &self,
        env: &CudaEnv,
        u: &U,
        v: &V,
        y: &mut Y,
        total: usize,
    ) -> Result<()> {
        if total == 0 {
            return Ok(());
        }
        let block = 256u32;
        let cfg = LaunchConfig {
            grid_dim: (grid_1d(total.div_ceil(4), block), 1, 1),
            block_dim: (block, 1, 1),
            shared_mem_bytes: 0,
        };
        let ti = total as i32;
        let (up, _gu) = u.device_ptr(&env.stream);
        let (vp, _gv) = v.device_ptr(&env.stream);
        let (yp, _gy) = y.device_ptr_mut(&env.stream);
        unsafe {
            env.stream
                .launch_builder(&self.swiglu_fwd_f32)
                .arg(&up)
                .arg(&vp)
                .arg(&yp)
                .arg(&ti)
                .launch(cfg)?;
        }
        Ok(())
    }

    /// `SwiGLU` backward (FP32).
    #[allow(clippy::too_many_arguments)]
    pub fn swiglu_bwd<
        DY: DevicePtr<f32>,
        U: DevicePtr<f32>,
        V: DevicePtr<f32>,
        DU: DevicePtrMut<f32>,
        DV: DevicePtrMut<f32>,
    >(
        &self,
        env: &CudaEnv,
        dy: &DY,
        u: &U,
        v: &V,
        du: &mut DU,
        dv: &mut DV,
        total: usize,
    ) -> Result<()> {
        if total == 0 {
            return Ok(());
        }
        let block = 256u32;
        let cfg = LaunchConfig {
            grid_dim: (grid_1d(total.div_ceil(4), block), 1, 1),
            block_dim: (block, 1, 1),
            shared_mem_bytes: 0,
        };
        let ti = total as i32;
        let (dyp, _gdy) = dy.device_ptr(&env.stream);
        let (up, _gu) = u.device_ptr(&env.stream);
        let (vp, _gv) = v.device_ptr(&env.stream);
        let (dup, _gdu) = du.device_ptr_mut(&env.stream);
        let (dvp, _gdv) = dv.device_ptr_mut(&env.stream);
        unsafe {
            env.stream
                .launch_builder(&self.swiglu_bwd_f32)
                .arg(&dyp)
                .arg(&up)
                .arg(&vp)
                .arg(&dup)
                .arg(&dvp)
                .arg(&ti)
                .launch(cfg)?;
        }
        Ok(())
    }

    /// `SwiGLU` forward (BF16).
    pub fn swiglu_fwd_bf16<U: DevicePtr<bf16>, V: DevicePtr<bf16>, Y: DevicePtrMut<bf16>>(
        &self,
        env: &CudaEnv,
        u: &U,
        v: &V,
        y: &mut Y,
        total: usize,
    ) -> Result<()> {
        if total == 0 {
            return Ok(());
        }
        let block = 256u32;
        let cfg = LaunchConfig {
            grid_dim: (grid_1d(total, block), 1, 1),
            block_dim: (block, 1, 1),
            shared_mem_bytes: 0,
        };
        let ti = total as i32;
        let (up, _gu) = u.device_ptr(&env.stream);
        let (vp, _gv) = v.device_ptr(&env.stream);
        let (yp, _gy) = y.device_ptr_mut(&env.stream);
        unsafe {
            env.stream
                .launch_builder(&self.swiglu_fwd_bf16)
                .arg(&up)
                .arg(&vp)
                .arg(&yp)
                .arg(&ti)
                .launch(cfg)?;
        }
        Ok(())
    }

    /// `SwiGLU` backward (BF16).
    #[allow(clippy::too_many_arguments)]
    pub fn swiglu_bwd_bf16<
        DY: DevicePtr<bf16>,
        U: DevicePtr<bf16>,
        V: DevicePtr<bf16>,
        DU: DevicePtrMut<bf16>,
        DV: DevicePtrMut<bf16>,
    >(
        &self,
        env: &CudaEnv,
        dy: &DY,
        u: &U,
        v: &V,
        du: &mut DU,
        dv: &mut DV,
        total: usize,
    ) -> Result<()> {
        if total == 0 {
            return Ok(());
        }
        let block = 256u32;
        let cfg = LaunchConfig {
            grid_dim: (grid_1d(total, block), 1, 1),
            block_dim: (block, 1, 1),
            shared_mem_bytes: 0,
        };
        let ti = total as i32;
        let (dyp, _gdy) = dy.device_ptr(&env.stream);
        let (up, _gu) = u.device_ptr(&env.stream);
        let (vp, _gv) = v.device_ptr(&env.stream);
        let (dup, _gdu) = du.device_ptr_mut(&env.stream);
        let (dvp, _gdv) = dv.device_ptr_mut(&env.stream);
        unsafe {
            env.stream
                .launch_builder(&self.swiglu_bwd_bf16)
                .arg(&dyp)
                .arg(&up)
                .arg(&vp)
                .arg(&dup)
                .arg(&dvp)
                .arg(&ti)
                .launch(cfg)?;
        }
        Ok(())
    }

    /// Paired (fused gate+up) `SwiGLU` forward (BF16): `uv` is `[rows, 2 * d_ff]`, `y` is `[rows, d_ff]`.
    pub fn swiglu_fwd_paired_bf16<UV: DevicePtr<bf16>, Y: DevicePtrMut<bf16>>(
        &self,
        env: &CudaEnv,
        uv: &UV,
        y: &mut Y,
        rows: usize,
        d_ff: usize,
    ) -> Result<()> {
        if rows == 0 || d_ff == 0 {
            return Ok(());
        }
        let block = 256u32;
        let cfg = LaunchConfig {
            grid_dim: (grid_1d(d_ff, block), rows.min(65535) as u32, 1),
            block_dim: (block, 1, 1),
            shared_mem_bytes: 0,
        };
        let (ri, di) = (rows as i32, d_ff as i32);
        let (uvp, _guv) = uv.device_ptr(&env.stream);
        let (yp, _gy) = y.device_ptr_mut(&env.stream);
        unsafe {
            env.stream
                .launch_builder(&self.swiglu_fwd_paired_bf16)
                .arg(&uvp)
                .arg(&yp)
                .arg(&ri)
                .arg(&di)
                .launch(cfg)?;
        }
        Ok(())
    }

    /// Paired (fused gate+up) `SwiGLU` backward (BF16): `uv` and `duv` are `[rows, 2 * d_ff]`.
    pub fn swiglu_bwd_paired_bf16<
        DY: DevicePtr<bf16>,
        UV: DevicePtr<bf16>,
        DUV: DevicePtrMut<bf16>,
    >(
        &self,
        env: &CudaEnv,
        dy: &DY,
        uv: &UV,
        duv: &mut DUV,
        rows: usize,
        d_ff: usize,
    ) -> Result<()> {
        if rows == 0 || d_ff == 0 {
            return Ok(());
        }
        let block = 256u32;
        let cfg = LaunchConfig {
            grid_dim: (grid_1d(d_ff, block), rows.min(65535) as u32, 1),
            block_dim: (block, 1, 1),
            shared_mem_bytes: 0,
        };
        let (ri, di) = (rows as i32, d_ff as i32);
        let (dyp, _gdy) = dy.device_ptr(&env.stream);
        let (uvp, _guv) = uv.device_ptr(&env.stream);
        let (duvp, _gduv) = duv.device_ptr_mut(&env.stream);
        unsafe {
            env.stream
                .launch_builder(&self.swiglu_bwd_paired_bf16)
                .arg(&dyp)
                .arg(&uvp)
                .arg(&duvp)
                .arg(&ri)
                .arg(&di)
                .launch(cfg)?;
        }
        Ok(())
    }

    /// Convert FP32 buffer to BF16 using vectorized SM 8.6 PTX `cvt.rn.bf16x2.f32`.
    pub fn f32_to_bf16<S: DevicePtr<f32>, D: DevicePtrMut<bf16>>(
        &self,
        env: &CudaEnv,
        src: &S,
        dst: &mut D,
        n: usize,
    ) -> Result<()> {
        if n == 0 {
            return Ok(());
        }
        let block = 256u32;
        let cfg = LaunchConfig {
            grid_dim: (grid_1d(n.div_ceil(4), block), 1, 1),
            block_dim: (block, 1, 1),
            shared_mem_bytes: 0,
        };
        let ni = n as i32;
        let (sp, _gs) = src.device_ptr(&env.stream);
        let (dp, _gd) = dst.device_ptr_mut(&env.stream);
        unsafe {
            env.stream
                .launch_builder(&self.f32_to_bf16)
                .arg(&sp)
                .arg(&dp)
                .arg(&ni)
                .launch(cfg)?;
        }
        Ok(())
    }

    /// Convert BF16 buffer to FP32 (vectorized 4 elements/thread when aligned).
    pub fn bf16_to_f32<S: DevicePtr<bf16>, D: DevicePtrMut<f32>>(
        &self,
        env: &CudaEnv,
        src: &S,
        dst: &mut D,
        n: usize,
    ) -> Result<()> {
        if n == 0 {
            return Ok(());
        }
        let block = 256u32;
        let cfg = LaunchConfig {
            grid_dim: (grid_1d(n.div_ceil(4), block), 1, 1),
            block_dim: (block, 1, 1),
            shared_mem_bytes: 0,
        };
        let ni = n as i32;
        let (sp, _gs) = src.device_ptr(&env.stream);
        let (dp, _gd) = dst.device_ptr_mut(&env.stream);
        unsafe {
            env.stream
                .launch_builder(&self.bf16_to_f32)
                .arg(&sp)
                .arg(&dp)
                .arg(&ni)
                .launch(cfg)?;
        }
        Ok(())
    }

    /// Scaled residual addition (FP32): `out[i] = a[i] + scale * b[i]`.
    pub fn add_residual_scaled_f32<
        A: DevicePtr<f32>,
        B: DevicePtr<f32>,
        O: DevicePtrMut<f32>,
    >(
        &self,
        env: &CudaEnv,
        a: &A,
        b: &B,
        out: &mut O,
        scale: f32,
        n: usize,
    ) -> Result<()> {
        if n == 0 {
            return Ok(());
        }
        let block = 256u32;
        let cfg = LaunchConfig {
            grid_dim: (grid_1d(n, block), 1, 1),
            block_dim: (block, 1, 1),
            shared_mem_bytes: 0,
        };
        let ni = n as i32;
        let (ap, _ga) = a.device_ptr(&env.stream);
        let (bp, _gb) = b.device_ptr(&env.stream);
        let (op, _go) = out.device_ptr_mut(&env.stream);
        unsafe {
            env.stream
                .launch_builder(&self.add_residual_scaled_f32)
                .arg(&ap)
                .arg(&bp)
                .arg(&op)
                .arg(&scale)
                .arg(&ni)
                .launch(cfg)?;
        }
        Ok(())
    }

    /// Scaled residual addition (BF16): `out[i] = bf16(a[i] + scale * b[i])`.
    pub fn add_residual_scaled_bf16<
        A: DevicePtr<bf16>,
        B: DevicePtr<bf16>,
        O: DevicePtrMut<bf16>,
    >(
        &self,
        env: &CudaEnv,
        a: &A,
        b: &B,
        out: &mut O,
        scale: f32,
        n: usize,
    ) -> Result<()> {
        if n == 0 {
            return Ok(());
        }
        let block = 256u32;
        let cfg = LaunchConfig {
            grid_dim: (grid_1d(n, block), 1, 1),
            block_dim: (block, 1, 1),
            shared_mem_bytes: 0,
        };
        let ni = n as i32;
        let (ap, _ga) = a.device_ptr(&env.stream);
        let (bp, _gb) = b.device_ptr(&env.stream);
        let (op, _go) = out.device_ptr_mut(&env.stream);
        unsafe {
            env.stream
                .launch_builder(&self.add_residual_scaled_bf16)
                .arg(&ap)
                .arg(&bp)
                .arg(&op)
                .arg(&scale)
                .arg(&ni)
                .launch(cfg)?;
        }
        Ok(())
    }

    // =========================================================================
    // 3. EGGROLL / LOO-ROLL Low-Rank GPU ES Kernels
    // =========================================================================

    /// Generate `count * 4` raw `u32` Philox4x32-10 outputs matching `thrive_math::Philox4x32::generate` bit-for-bit.
    pub fn philox_generate_u32_batch<O: DevicePtrMut<u32>>(
        &self,
        env: &CudaEnv,
        seed: u64,
        start_index: u64,
        out: &mut O,
        count: usize,
    ) -> Result<()> {
        if count == 0 {
            return Ok(());
        }
        let block = 256u32;
        let cfg = LaunchConfig {
            grid_dim: (grid_1d(count, block), 1, 1),
            block_dim: (block, 1, 1),
            shared_mem_bytes: 0,
        };
        let ci = count as i32;
        let (op, _go) = out.device_ptr_mut(&env.stream);
        unsafe {
            env.stream
                .launch_builder(&self.philox_generate_u32_batch)
                .arg(&seed)
                .arg(&start_index)
                .arg(&op)
                .arg(&ci)
                .launch(cfg)?;
        }
        Ok(())
    }

    /// Generate `count * 4` standard normal floats matching `thrive_math::Philox4x32::normals4`.
    pub fn philox_normals4_batch<O: DevicePtrMut<f32>>(
        &self,
        env: &CudaEnv,
        seed: u64,
        start_index: u64,
        out: &mut O,
        count: usize,
    ) -> Result<()> {
        if count == 0 {
            return Ok(());
        }
        let block = 256u32;
        let cfg = LaunchConfig {
            grid_dim: (grid_1d(count, block), 1, 1),
            block_dim: (block, 1, 1),
            shared_mem_bytes: 0,
        };
        let ci = count as i32;
        let (op, _go) = out.device_ptr_mut(&env.stream);
        unsafe {
            env.stream
                .launch_builder(&self.philox_normals4_batch)
                .arg(&seed)
                .arg(&start_index)
                .arg(&op)
                .arg(&ci)
                .launch(cfg)?;
        }
        Ok(())
    }

    /// Generate low-rank ES factors `A[M, m, r]` and `B[M, n, r]` using counter-based Philox4x32-10.
    #[allow(clippy::too_many_arguments)]
    pub fn philox_lowrank_ab<A: DevicePtrMut<f32>, B: DevicePtrMut<f32>>(
        &self,
        env: &CudaEnv,
        seed: u64,
        a_out: &mut A,
        b_out: &mut B,
        num_perturb: usize,
        m: usize,
        n: usize,
        r: usize,
        antithetic: bool,
    ) -> Result<()> {
        ensure!(r > 0 && r <= 16, "philox_lowrank_ab: rank r must be in 1..=16, got {r}");
        if num_perturb == 0 || (m == 0 && n == 0) {
            return Ok(());
        }
        let chunks_r = r.div_ceil(4);
        let total_chunks = num_perturb * (m + n) * chunks_r;
        let block = 256u32;
        let cfg = LaunchConfig {
            grid_dim: (grid_1d(total_chunks, block), 1, 1),
            block_dim: (block, 1, 1),
            shared_mem_bytes: 0,
        };
        let (mp_i, mi, ni, ri, anti) = (
            num_perturb as i32,
            m as i32,
            n as i32,
            r as i32,
            if antithetic { 1i32 } else { 0i32 },
        );
        let (ap, _ga) = a_out.device_ptr_mut(&env.stream);
        let (bp, _gb) = b_out.device_ptr_mut(&env.stream);
        unsafe {
            env.stream
                .launch_builder(&self.philox_lowrank_ab)
                .arg(&seed)
                .arg(&ap)
                .arg(&bp)
                .arg(&mp_i)
                .arg(&mi)
                .arg(&ni)
                .arg(&ri)
                .arg(&anti)
                .launch(cfg)?;
        }
        Ok(())
    }

    /// EGGROLL fused low-rank perturbation add (FP32):
    /// `y_k += (sigma / sqrt(r)) * ((x_k @ B_k) @ A_k^T)`.
    #[allow(clippy::too_many_arguments)]
    pub fn eggroll_fused_perturb_add_f32<
        X: DevicePtr<f32>,
        A: DevicePtr<f32>,
        B: DevicePtr<f32>,
        Y: DevicePtrMut<f32>,
    >(
        &self,
        env: &CudaEnv,
        x: &X,
        a: &A,
        b_mat: &B,
        y: &mut Y,
        num_perturb: usize,
        b_per_m: usize,
        m: usize,
        n: usize,
        r: usize,
        sigma: f32,
    ) -> Result<()> {
        ensure!(r > 0 && r <= 16, "eggroll_fused_perturb_add_f32: r must be in 1..=16, got {r}");
        let rows = num_perturb * b_per_m;
        if rows == 0 || m == 0 || n == 0 {
            return Ok(());
        }
        let block = next_pow2_capped(m.max(n), 256);
        let cfg = LaunchConfig {
            grid_dim: (rows as u32, 1, 1),
            block_dim: (block, 1, 1),
            shared_mem_bytes: (block + r as u32) * 4,
        };
        let (mp_i, bpi, mi, ni, ri) = (
            num_perturb as i32,
            b_per_m as i32,
            m as i32,
            n as i32,
            r as i32,
        );
        let (xp, _gx) = x.device_ptr(&env.stream);
        let (ap, _ga) = a.device_ptr(&env.stream);
        let (bp, _gb) = b_mat.device_ptr(&env.stream);
        let (yp, _gy) = y.device_ptr_mut(&env.stream);
        unsafe {
            env.stream
                .launch_builder(&self.eggroll_fused_perturb_add_f32)
                .arg(&xp)
                .arg(&ap)
                .arg(&bp)
                .arg(&yp)
                .arg(&mp_i)
                .arg(&bpi)
                .arg(&mi)
                .arg(&ni)
                .arg(&ri)
                .arg(&sigma)
                .launch(cfg)?;
        }
        Ok(())
    }

    /// EGGROLL fused low-rank perturbation add (BF16 `x`/`y`, FP32 `A`/`B`).
    #[allow(clippy::too_many_arguments)]
    pub fn eggroll_fused_perturb_add_bf16<
        X: DevicePtr<bf16>,
        A: DevicePtr<f32>,
        B: DevicePtr<f32>,
        Y: DevicePtrMut<bf16>,
    >(
        &self,
        env: &CudaEnv,
        x: &X,
        a: &A,
        b_mat: &B,
        y: &mut Y,
        num_perturb: usize,
        b_per_m: usize,
        m: usize,
        n: usize,
        r: usize,
        sigma: f32,
    ) -> Result<()> {
        ensure!(r > 0 && r <= 16, "eggroll_fused_perturb_add_bf16: r must be in 1..=16, got {r}");
        let rows = num_perturb * b_per_m;
        if rows == 0 || m == 0 || n == 0 {
            return Ok(());
        }
        let block = next_pow2_capped(m.max(n), 256);
        let cfg = LaunchConfig {
            grid_dim: (rows as u32, 1, 1),
            block_dim: (block, 1, 1),
            shared_mem_bytes: (block + r as u32) * 4,
        };
        let (mp_i, bpi, mi, ni, ri) = (
            num_perturb as i32,
            b_per_m as i32,
            m as i32,
            n as i32,
            r as i32,
        );
        let (xp, _gx) = x.device_ptr(&env.stream);
        let (ap, _ga) = a.device_ptr(&env.stream);
        let (bp, _gb) = b_mat.device_ptr(&env.stream);
        let (yp, _gy) = y.device_ptr_mut(&env.stream);
        unsafe {
            env.stream
                .launch_builder(&self.eggroll_fused_perturb_add_bf16)
                .arg(&xp)
                .arg(&ap)
                .arg(&bp)
                .arg(&yp)
                .arg(&mp_i)
                .arg(&bpi)
                .arg(&mi)
                .arg(&ni)
                .arg(&ri)
                .arg(&sigma)
                .launch(cfg)?;
        }
        Ok(())
    }

    /// Analytic backward wrt `x` for EGGROLL low-rank perturbation (FP32).
    #[allow(clippy::too_many_arguments)]
    pub fn eggroll_fused_perturb_bwd_dx_f32<
        DY: DevicePtr<f32>,
        A: DevicePtr<f32>,
        B: DevicePtr<f32>,
        DX: DevicePtrMut<f32>,
    >(
        &self,
        env: &CudaEnv,
        dy: &DY,
        a: &A,
        b_mat: &B,
        dx: &mut DX,
        num_perturb: usize,
        b_per_m: usize,
        m: usize,
        n: usize,
        r: usize,
        sigma: f32,
    ) -> Result<()> {
        ensure!(r > 0 && r <= 16, "eggroll_fused_perturb_bwd_dx_f32: r must be in 1..=16, got {r}");
        let rows = num_perturb * b_per_m;
        if rows == 0 || m == 0 || n == 0 {
            return Ok(());
        }
        let block = next_pow2_capped(m.max(n), 256);
        let cfg = LaunchConfig {
            grid_dim: (rows as u32, 1, 1),
            block_dim: (block, 1, 1),
            shared_mem_bytes: (block + r as u32) * 4,
        };
        let (mp_i, bpi, mi, ni, ri) = (
            num_perturb as i32,
            b_per_m as i32,
            m as i32,
            n as i32,
            r as i32,
        );
        let (dyp, _gdy) = dy.device_ptr(&env.stream);
        let (ap, _ga) = a.device_ptr(&env.stream);
        let (bp, _gb) = b_mat.device_ptr(&env.stream);
        let (dxp, _gdx) = dx.device_ptr_mut(&env.stream);
        unsafe {
            env.stream
                .launch_builder(&self.eggroll_fused_perturb_bwd_dx_f32)
                .arg(&dyp)
                .arg(&ap)
                .arg(&bp)
                .arg(&dxp)
                .arg(&mp_i)
                .arg(&bpi)
                .arg(&mi)
                .arg(&ni)
                .arg(&ri)
                .arg(&sigma)
                .launch(cfg)?;
        }
        Ok(())
    }

    /// Variance-reduced Leave-One-Out `LOO-ROLL` update on FP32 master weights + optional BF16 shadow sync.
    #[allow(clippy::too_many_arguments)]
    pub fn loo_roll_weight_accum<
        W: DevicePtrMut<f32>,
        A: DevicePtr<f32>,
        B: DevicePtr<f32>,
        F: DevicePtr<f32>,
    >(
        &self,
        env: &CudaEnv,
        w_f32: &mut W,
        w_bf16: Option<&mut CudaSlice<bf16>>,
        a: &A,
        b_mat: &B,
        fitness: &F,
        num_perturb: usize,
        m: usize,
        n: usize,
        r: usize,
        alpha: f32,
        sigma: f32,
        compute_loo: bool,
    ) -> Result<()> {
        ensure!(num_perturb > 0 && num_perturb <= 4096, "loo_roll_weight_accum: M={num_perturb} out of range");
        ensure!(r > 0 && r <= 16, "loo_roll_weight_accum: r={r} out of range");
        ensure!(sigma > 0.0, "loo_roll_weight_accum: sigma must be > 0");
        let total = m * n;
        if total == 0 {
            return Ok(());
        }
        let block = 256u32;
        let cfg = LaunchConfig {
            grid_dim: (grid_1d(total, block), 1, 1),
            block_dim: (block, 1, 1),
            shared_mem_bytes: (num_perturb * 4) as u32,
        };
        let (mp_i, mi, ni, ri, loo_i) = (
            num_perturb as i32,
            m as i32,
            n as i32,
            r as i32,
            if compute_loo { 1i32 } else { 0i32 },
        );
        let (wp, _gw) = w_f32.device_ptr_mut(&env.stream);
        let wbf_guard = w_bf16.map(|wb| wb.device_ptr_mut(&env.stream));
        let wbf_ptr: u64 = wbf_guard.as_ref().map(|(p, _)| *p).unwrap_or(0);
        let (ap, _ga) = a.device_ptr(&env.stream);
        let (bp, _gb) = b_mat.device_ptr(&env.stream);
        let (fp, _gf) = fitness.device_ptr(&env.stream);
        unsafe {
            env.stream
                .launch_builder(&self.loo_roll_weight_accum)
                .arg(&wp)
                .arg(&wbf_ptr)
                .arg(&ap)
                .arg(&bp)
                .arg(&fp)
                .arg(&mp_i)
                .arg(&mi)
                .arg(&ni)
                .arg(&ri)
                .arg(&alpha)
                .arg(&sigma)
                .arg(&loo_i)
                .launch(cfg)?;
        }
        Ok(())
    }

    // =========================================================================
    // 4. RL & Optimizer Kernels
    // =========================================================================

    /// Continuous-time exponential GAE (`gamma_k = exp(-rho * dt_k)`) over irregular `dt_k` episodes `[E, T]`.
    #[allow(clippy::too_many_arguments)]
    pub fn ct_gae_variable_dt<
        R: DevicePtr<f32>,
        V: DevicePtr<f32>,
        BV: DevicePtr<f32>,
        D: DevicePtr<f32>,
        DT: DevicePtr<f32>,
        ADV: DevicePtrMut<f32>,
        RET: DevicePtrMut<f32>,
    >(
        &self,
        env: &CudaEnv,
        rewards: &R,
        values: &V,
        bootstrap_values: &BV,
        dones: &D,
        dts: &DT,
        advantages: &mut ADV,
        returns_out: &mut RET,
        episodes: usize,
        steps: usize,
        rho: f32,
        gae_lambda: f32,
    ) -> Result<()> {
        if episodes == 0 || steps == 0 {
            return Ok(());
        }
        let block = 128u32;
        let cfg = LaunchConfig {
            grid_dim: (grid_1d(episodes, block), 1, 1),
            block_dim: (block, 1, 1),
            shared_mem_bytes: 0,
        };
        let (ei, ti) = (episodes as i32, steps as i32);
        let (rp, _gr) = rewards.device_ptr(&env.stream);
        let (vp, _gv) = values.device_ptr(&env.stream);
        let (bvp, _gbv) = bootstrap_values.device_ptr(&env.stream);
        let (dp, _gd) = dones.device_ptr(&env.stream);
        let (dtp, _gdt) = dts.device_ptr(&env.stream);
        let (ap, _ga) = advantages.device_ptr_mut(&env.stream);
        let (retp, _gret) = returns_out.device_ptr_mut(&env.stream);
        unsafe {
            env.stream
                .launch_builder(&self.ct_gae_variable_dt)
                .arg(&rp)
                .arg(&vp)
                .arg(&bvp)
                .arg(&dp)
                .arg(&dtp)
                .arg(&ap)
                .arg(&retp)
                .arg(&ei)
                .arg(&ti)
                .arg(&rho)
                .arg(&gae_lambda)
                .launch(cfg)?;
        }
        Ok(())
    }

    /// Analytic backward adjoint of [`Self::ct_gae_variable_dt`] wrt `(rewards, values, bootstrap_values, dts)`.
    #[allow(clippy::too_many_arguments)]
    pub fn ct_gae_variable_dt_bwd<
        DA: DevicePtr<f32>,
        DR: DevicePtr<f32>,
        V: DevicePtr<f32>,
        BV: DevicePtr<f32>,
        D: DevicePtr<f32>,
        DT: DevicePtr<f32>,
        ADV: DevicePtr<f32>,
        DRew: DevicePtrMut<f32>,
        DV: DevicePtrMut<f32>,
        DBV: DevicePtrMut<f32>,
        DDT: DevicePtrMut<f32>,
    >(
        &self,
        env: &CudaEnv,
        d_adv: &DA,
        d_ret: &DR,
        values: &V,
        bootstrap_values: &BV,
        dones: &D,
        dts: &DT,
        advantages: &ADV,
        d_rewards: &mut DRew,
        d_values: &mut DV,
        d_bootstrap: &mut DBV,
        d_dts: &mut DDT,
        episodes: usize,
        steps: usize,
        rho: f32,
        gae_lambda: f32,
    ) -> Result<()> {
        if episodes == 0 || steps == 0 {
            return Ok(());
        }
        let block = 128u32;
        let cfg = LaunchConfig {
            grid_dim: (grid_1d(episodes, block), 1, 1),
            block_dim: (block, 1, 1),
            shared_mem_bytes: 0,
        };
        let (ei, ti) = (episodes as i32, steps as i32);
        let (dap, _gda) = d_adv.device_ptr(&env.stream);
        let (drp, _gdr) = d_ret.device_ptr(&env.stream);
        let (vp, _gv) = values.device_ptr(&env.stream);
        let (bvp, _gbv) = bootstrap_values.device_ptr(&env.stream);
        let (dp, _gd) = dones.device_ptr(&env.stream);
        let (dtp, _gdt) = dts.device_ptr(&env.stream);
        let (advp, _gadv) = advantages.device_ptr(&env.stream);
        let (drewp, _gdrew) = d_rewards.device_ptr_mut(&env.stream);
        let (dvp, _gdv) = d_values.device_ptr_mut(&env.stream);
        let (dbvp, _gdbv) = d_bootstrap.device_ptr_mut(&env.stream);
        let (ddtp, _gddt) = d_dts.device_ptr_mut(&env.stream);
        unsafe {
            env.stream
                .launch_builder(&self.ct_gae_variable_dt_bwd)
                .arg(&dap)
                .arg(&drp)
                .arg(&vp)
                .arg(&bvp)
                .arg(&dp)
                .arg(&dtp)
                .arg(&advp)
                .arg(&drewp)
                .arg(&dvp)
                .arg(&dbvp)
                .arg(&ddtp)
                .arg(&ei)
                .arg(&ti)
                .arg(&rho)
                .arg(&gae_lambda)
                .launch(cfg)?;
        }
        Ok(())
    }

    /// Beta + masked Bernoulli log-prob, entropy, clipped PPO surrogate, and CAPS temporal smoothness gradient.
    #[allow(clippy::too_many_arguments)]
    pub fn beta_bernoulli_ctppo_loss<
        AB: DevicePtr<f32>,
        CA: DevicePtr<f32>,
        PM: DevicePtr<f32>,
        BL: DevicePtr<f32>,
        BA: DevicePtr<f32>,
        BM: DevicePtr<u32>,
        OLP: DevicePtr<f32>,
        ADV: DevicePtr<f32>,
        DT: DevicePtr<f32>,
        DAB: DevicePtrMut<f32>,
        DBL: DevicePtrMut<f32>,
    >(
        &self,
        env: &CudaEnv,
        raw_ab: &AB,
        cont_actions: &CA,
        prev_cont_mu: &PM,
        bin_logits: &BL,
        bin_actions: &BA,
        bin_masks: &BM,
        old_logp: &OLP,
        advantages: &ADV,
        dts: &DT,
        d_raw_ab: &mut DAB,
        d_bin_logits: &mut DBL,
        loss_out: Option<&mut CudaSlice<f32>>,
        logp_out: Option<&mut CudaSlice<f32>>,
        entropy_out: Option<&mut CudaSlice<f32>>,
        clip_frac_out: Option<&mut CudaSlice<f32>>,
        b: usize,
        n_cont: usize,
        n_bin: usize,
        cfg_ppo: CtPpoLossConfig,
    ) -> Result<()> {
        if b == 0 {
            return Ok(());
        }
        let block = 128u32;
        let launch_cfg = LaunchConfig {
            grid_dim: (grid_1d(b, block), 1, 1),
            block_dim: (block, 1, 1),
            shared_mem_bytes: 0,
        };
        let (bi, nci, nbi) = (b as i32, n_cont as i32, n_bin as i32);
        let (abp, _gab) = raw_ab.device_ptr(&env.stream);
        let (cap, _gca) = cont_actions.device_ptr(&env.stream);
        let (pmp, _gpm) = prev_cont_mu.device_ptr(&env.stream);
        let (blp, _gbl) = bin_logits.device_ptr(&env.stream);
        let (bap, _gba) = bin_actions.device_ptr(&env.stream);
        let (bmp, _gbm) = bin_masks.device_ptr(&env.stream);
        let (olpp, _golp) = old_logp.device_ptr(&env.stream);
        let (advp, _gadv) = advantages.device_ptr(&env.stream);
        let (dtp, _gdt) = dts.device_ptr(&env.stream);
        let (dabp, _gdab) = d_raw_ab.device_ptr_mut(&env.stream);
        let (dblp, _gdbl) = d_bin_logits.device_ptr_mut(&env.stream);

        let loss_g = loss_out.map(|x| x.device_ptr_mut(&env.stream));
        let loss_ptr: u64 = loss_g.as_ref().map(|(p, _)| *p).unwrap_or(0);
        let logp_g = logp_out.map(|x| x.device_ptr_mut(&env.stream));
        let logp_ptr: u64 = logp_g.as_ref().map(|(p, _)| *p).unwrap_or(0);
        let ent_g = entropy_out.map(|x| x.device_ptr_mut(&env.stream));
        let ent_ptr: u64 = ent_g.as_ref().map(|(p, _)| *p).unwrap_or(0);
        let clip_g = clip_frac_out.map(|x| x.device_ptr_mut(&env.stream));
        let clip_ptr: u64 = clip_g.as_ref().map(|(p, _)| *p).unwrap_or(0);

        let cont_mask_ptr: u64 = 0u64;
        unsafe {
            env.stream
                .launch_builder(&self.beta_bernoulli_ctppo_loss)
                .arg(&abp)
                .arg(&cap)
                .arg(&pmp)
                .arg(&blp)
                .arg(&bap)
                .arg(&bmp)
                .arg(&olpp)
                .arg(&advp)
                .arg(&dtp)
                .arg(&dabp)
                .arg(&dblp)
                .arg(&loss_ptr)
                .arg(&logp_ptr)
                .arg(&ent_ptr)
                .arg(&clip_ptr)
                .arg(&bi)
                .arg(&nci)
                .arg(&nbi)
                .arg(&cfg_ppo.clip_eps)
                .arg(&cfg_ppo.ent_coef)
                .arg(&cfg_ppo.caps_t_coef)
                .arg(&cfg_ppo.grad_scale)
                .arg(&cont_mask_ptr)
                .launch(launch_cfg)?;
        }
        Ok(())
    }

    /// Masked-continuous Beta + masked Bernoulli CT-PPO loss (zeroes logp/entropy/CAPS/grads on
    /// physically inactive continuous channels such as air pitch/yaw/roll while on ground or steer while airborne).
    #[allow(clippy::too_many_arguments)]
    pub fn beta_bernoulli_ctppo_loss_masked<
        AB: DevicePtr<f32>,
        CA: DevicePtr<f32>,
        CM: DevicePtr<u32>,
        PM: DevicePtr<f32>,
        BL: DevicePtr<f32>,
        BA: DevicePtr<f32>,
        BM: DevicePtr<u32>,
        OLP: DevicePtr<f32>,
        ADV: DevicePtr<f32>,
        DT: DevicePtr<f32>,
        DAB: DevicePtrMut<f32>,
        DBL: DevicePtrMut<f32>,
    >(
        &self,
        env: &CudaEnv,
        raw_ab: &AB,
        cont_actions: &CA,
        cont_masks: &CM,
        prev_cont_mu: &PM,
        bin_logits: &BL,
        bin_actions: &BA,
        bin_masks: &BM,
        old_logp: &OLP,
        advantages: &ADV,
        dts: &DT,
        d_raw_ab: &mut DAB,
        d_bin_logits: &mut DBL,
        loss_out: Option<&mut CudaSlice<f32>>,
        logp_out: Option<&mut CudaSlice<f32>>,
        entropy_out: Option<&mut CudaSlice<f32>>,
        clip_frac_out: Option<&mut CudaSlice<f32>>,
        b: usize,
        n_cont: usize,
        n_bin: usize,
        cfg_ppo: CtPpoLossConfig,
    ) -> Result<()> {
        if b == 0 {
            return Ok(());
        }
        let block = 128u32;
        let launch_cfg = LaunchConfig {
            grid_dim: (grid_1d(b, block), 1, 1),
            block_dim: (block, 1, 1),
            shared_mem_bytes: 0,
        };
        let (bi, nci, nbi) = (b as i32, n_cont as i32, n_bin as i32);
        let (abp, _gab) = raw_ab.device_ptr(&env.stream);
        let (cap, _gca) = cont_actions.device_ptr(&env.stream);
        let (cmp, _gcm) = cont_masks.device_ptr(&env.stream);
        let (pmp, _gpm) = prev_cont_mu.device_ptr(&env.stream);
        let (blp, _gbl) = bin_logits.device_ptr(&env.stream);
        let (bap, _gba) = bin_actions.device_ptr(&env.stream);
        let (bmp, _gbm) = bin_masks.device_ptr(&env.stream);
        let (olpp, _golp) = old_logp.device_ptr(&env.stream);
        let (advp, _gadv) = advantages.device_ptr(&env.stream);
        let (dtp, _gdt) = dts.device_ptr(&env.stream);
        let (dabp, _gdab) = d_raw_ab.device_ptr_mut(&env.stream);
        let (dblp, _gdbl) = d_bin_logits.device_ptr_mut(&env.stream);

        let loss_g = loss_out.map(|x| x.device_ptr_mut(&env.stream));
        let loss_ptr: u64 = loss_g.as_ref().map(|(p, _)| *p).unwrap_or(0);
        let logp_g = logp_out.map(|x| x.device_ptr_mut(&env.stream));
        let logp_ptr: u64 = logp_g.as_ref().map(|(p, _)| *p).unwrap_or(0);
        let ent_g = entropy_out.map(|x| x.device_ptr_mut(&env.stream));
        let ent_ptr: u64 = ent_g.as_ref().map(|(p, _)| *p).unwrap_or(0);
        let clip_g = clip_frac_out.map(|x| x.device_ptr_mut(&env.stream));
        let clip_ptr: u64 = clip_g.as_ref().map(|(p, _)| *p).unwrap_or(0);

        unsafe {
            env.stream
                .launch_builder(&self.beta_bernoulli_ctppo_loss)
                .arg(&abp)
                .arg(&cap)
                .arg(&pmp)
                .arg(&blp)
                .arg(&bap)
                .arg(&bmp)
                .arg(&olpp)
                .arg(&advp)
                .arg(&dtp)
                .arg(&dabp)
                .arg(&dblp)
                .arg(&loss_ptr)
                .arg(&logp_ptr)
                .arg(&ent_ptr)
                .arg(&clip_ptr)
                .arg(&bi)
                .arg(&nci)
                .arg(&nbi)
                .arg(&cfg_ppo.clip_eps)
                .arg(&cfg_ppo.ent_coef)
                .arg(&cfg_ppo.caps_t_coef)
                .arg(&cfg_ppo.grad_scale)
                .arg(&cmp)
                .launch(launch_cfg)?;
        }
        Ok(())
    }

    /// Single-pass fused `AdamW` updating FP32 master weights + optional BF16 shadow simultaneously,
    /// with deterministic NaN/Inf detection into optional `nonfinite_flag[0]`.
    #[allow(clippy::too_many_arguments)]
    pub fn adamw_fused_bf16_shadow<
        P: DevicePtrMut<f32>,
        G: DevicePtr<f32>,
        M: DevicePtrMut<f32>,
        V: DevicePtrMut<f32>,
    >(
        &self,
        env: &CudaEnv,
        param_f32: &mut P,
        param_bf16: Option<&mut CudaSlice<bf16>>,
        grad: &G,
        m: &mut M,
        v: &mut V,
        nonfinite_flag: Option<&mut CudaSlice<u32>>,
        n: usize,
        cfg_opt: AdamWConfig,
    ) -> Result<()> {
        if n == 0 {
            return Ok(());
        }
        ensure!(cfg_opt.step >= 1, "adamw_fused_bf16_shadow: step must be >= 1");
        let step_f = cfg_opt.step as f64;
        let inv_bc1 = (1.0 / (1.0 - (cfg_opt.beta1 as f64).powf(step_f))) as f32;
        let inv_bc2 = (1.0 / (1.0 - (cfg_opt.beta2 as f64).powf(step_f))) as f32;

        let block = 256u32;
        let has_flag = nonfinite_flag.is_some();
        let launch_cfg = LaunchConfig {
            grid_dim: (grid_1d(n, block), 1, 1),
            block_dim: (block, 1, 1),
            shared_mem_bytes: if has_flag { block * 4 } else { 0 },
        };
        let ni = n as i32;
        let (pp, _gp) = param_f32.device_ptr_mut(&env.stream);
        let pbf_g = param_bf16.map(|x| x.device_ptr_mut(&env.stream));
        let pbf_ptr: u64 = pbf_g.as_ref().map(|(p, _)| *p).unwrap_or(0);
        let (gp, _gg) = grad.device_ptr(&env.stream);
        let (mp, _gm) = m.device_ptr_mut(&env.stream);
        let (vp, _gv) = v.device_ptr_mut(&env.stream);
        let nf_g = nonfinite_flag.map(|x| x.device_ptr_mut(&env.stream));
        let nf_ptr: u64 = nf_g.as_ref().map(|(p, _)| *p).unwrap_or(0);

        unsafe {
            env.stream
                .launch_builder(&self.adamw_fused_bf16_shadow)
                .arg(&pp)
                .arg(&pbf_ptr)
                .arg(&gp)
                .arg(&mp)
                .arg(&vp)
                .arg(&nf_ptr)
                .arg(&ni)
                .arg(&cfg_opt.lr)
                .arg(&cfg_opt.beta1)
                .arg(&cfg_opt.beta2)
                .arg(&cfg_opt.eps)
                .arg(&cfg_opt.weight_decay)
                .arg(&inv_bc1)
                .arg(&inv_bc2)
                .arg(&cfg_opt.grad_scale)
                .launch(launch_cfg)?;
        }
        Ok(())
    }

    /// Single-pass fused `AdamW` on arbitrary `DevicePtrMut` slice views (enables split-LR trunk/actor/critic steps!).
    #[allow(clippy::too_many_arguments)]
    pub fn adamw_fused_bf16_shadow_view<
        P: DevicePtrMut<f32>,
        PB: DevicePtrMut<bf16>,
        G: DevicePtr<f32>,
        M: DevicePtrMut<f32>,
        V: DevicePtrMut<f32>,
    >(
        &self,
        env: &CudaEnv,
        param_f32: &mut P,
        param_bf16: Option<&mut PB>,
        grad: &G,
        m: &mut M,
        v: &mut V,
        nonfinite_flag: Option<&mut CudaSlice<u32>>,
        n: usize,
        cfg_opt: AdamWConfig,
    ) -> Result<()> {
        if n == 0 {
            return Ok(());
        }
        ensure!(cfg_opt.step >= 1, "adamw_fused_bf16_shadow_view: step must be >= 1");
        let step_f = cfg_opt.step as f64;
        let inv_bc1 = (1.0 / (1.0 - (cfg_opt.beta1 as f64).powf(step_f))) as f32;
        let inv_bc2 = (1.0 / (1.0 - (cfg_opt.beta2 as f64).powf(step_f))) as f32;

        let block = 256u32;
        let has_flag = nonfinite_flag.is_some();
        let launch_cfg = LaunchConfig {
            grid_dim: (grid_1d(n, block), 1, 1),
            block_dim: (block, 1, 1),
            shared_mem_bytes: if has_flag { block * 4 } else { 0 },
        };
        let ni = n as i32;
        let (pp, _gp) = param_f32.device_ptr_mut(&env.stream);
        let pbf_g = param_bf16.map(|x| x.device_ptr_mut(&env.stream));
        let pbf_ptr: u64 = pbf_g.as_ref().map(|(p, _)| *p).unwrap_or(0);
        let (gp, _gg) = grad.device_ptr(&env.stream);
        let (mp, _gm) = m.device_ptr_mut(&env.stream);
        let (vp, _gv) = v.device_ptr_mut(&env.stream);
        let nf_g = nonfinite_flag.map(|x| x.device_ptr_mut(&env.stream));
        let nf_ptr: u64 = nf_g.as_ref().map(|(p, _)| *p).unwrap_or(0);

        unsafe {
            env.stream
                .launch_builder(&self.adamw_fused_bf16_shadow)
                .arg(&pp)
                .arg(&pbf_ptr)
                .arg(&gp)
                .arg(&mp)
                .arg(&vp)
                .arg(&nf_ptr)
                .arg(&ni)
                .arg(&cfg_opt.lr)
                .arg(&cfg_opt.beta1)
                .arg(&cfg_opt.beta2)
                .arg(&cfg_opt.eps)
                .arg(&cfg_opt.weight_decay)
                .arg(&inv_bc1)
                .arg(&inv_bc2)
                .arg(&cfg_opt.grad_scale)
                .launch(launch_cfg)?;
        }
        Ok(())
    }

    /// Zero `AdamW` `m` and `v` state buffers in one pass (mandatory `reset_optimizer_state()` before Dusk!).
    pub fn zero_optimizer_state<M: DevicePtrMut<f32>, V: DevicePtrMut<f32>>(
        &self,
        env: &CudaEnv,
        m: &mut M,
        v: &mut V,
        n: usize,
    ) -> Result<()> {
        if n == 0 {
            return Ok(());
        }
        let block = 256u32;
        let cfg = LaunchConfig {
            grid_dim: (grid_1d(n, block), 1, 1),
            block_dim: (block, 1, 1),
            shared_mem_bytes: 0,
        };
        let ni = n as i32;
        let (mp, _gm) = m.device_ptr_mut(&env.stream);
        let (vp, _gv) = v.device_ptr_mut(&env.stream);
        unsafe {
            env.stream
                .launch_builder(&self.zero_optimizer_state)
                .arg(&mp)
                .arg(&vp)
                .arg(&ni)
                .launch(cfg)?;
        }
        Ok(())
    }

    // =========================================================================
    // 5. Choice & Mirror Kernels (Strictly Read-Only / Zero Gradient Path)
    // =========================================================================

    /// Deterministically populate fixed Box-Muller Johnson-Lindenstrauss matrix `R_jl [out_dim, in_dim]`.
    pub fn jl_init_matrix_philox<R: DevicePtrMut<f32>>(
        &self,
        env: &CudaEnv,
        jl_seed: u64,
        r_jl: &mut R,
        out_dim: usize,
        in_dim: usize,
    ) -> Result<()> {
        if out_dim == 0 || in_dim == 0 {
            return Ok(());
        }
        let chunks = in_dim.div_ceil(4);
        let total_chunks = out_dim * chunks;
        let block = 256u32;
        let cfg = LaunchConfig {
            grid_dim: (grid_1d(total_chunks, block), 1, 1),
            block_dim: (block, 1, 1),
            shared_mem_bytes: 0,
        };
        let (oi, ii) = (out_dim as i32, in_dim as i32);
        let (rp, _gr) = r_jl.device_ptr_mut(&env.stream);
        unsafe {
            env.stream
                .launch_builder(&self.jl_init_matrix_philox)
                .arg(&jl_seed)
                .arg(&rp)
                .arg(&oi)
                .arg(&ii)
                .launch(cfg)?;
        }
        Ok(())
    }

    /// Fixed deterministic JL projection (`512 -> 24`, L2-normalized, zero gradient)
    /// concatenated with `12` strictly antecedent telemetry scalars -> `36-d` feature vector (FP32).
    #[allow(clippy::too_many_arguments)]
    pub fn jl_project_mirror_fwd<
        H: DevicePtr<f32>,
        R: DevicePtr<f32>,
        T: DevicePtr<f32>,
        O: DevicePtrMut<f32>,
    >(
        &self,
        env: &CudaEnv,
        h_ego: &H,
        r_jl: &R,
        telemetry: &T,
        features_out: &mut O,
        b: usize,
        in_dim: usize,
        proj_dim: usize,
        n_telem: usize,
    ) -> Result<()> {
        if b == 0 {
            return Ok(());
        }
        ensure!(
            proj_dim <= 256 && n_telem <= 256,
            "jl_project_mirror_fwd: proj_dim={proj_dim}, n_telem={n_telem} exceed 256"
        );
        let block = next_pow2_capped(proj_dim.max(n_telem), 256);
        let cfg = LaunchConfig {
            grid_dim: (b as u32, 1, 1),
            block_dim: (block, 1, 1),
            shared_mem_bytes: (proj_dim * 4) as u32,
        };
        let (bi, idi, pdi, nti) = (b as i32, in_dim as i32, proj_dim as i32, n_telem as i32);
        let (hp, _gh) = h_ego.device_ptr(&env.stream);
        let (rp, _gr) = r_jl.device_ptr(&env.stream);
        let (tp, _gt) = telemetry.device_ptr(&env.stream);
        let (op, _go) = features_out.device_ptr_mut(&env.stream);
        unsafe {
            env.stream
                .launch_builder(&self.jl_project_mirror_fwd)
                .arg(&hp)
                .arg(&rp)
                .arg(&tp)
                .arg(&op)
                .arg(&bi)
                .arg(&idi)
                .arg(&pdi)
                .arg(&nti)
                .launch(cfg)?;
        }
        Ok(())
    }

    /// Fixed deterministic JL projection (BF16 `h_ego` input -> FP32 `36-d` feature vector).
    #[allow(clippy::too_many_arguments)]
    pub fn jl_project_mirror_fwd_bf16<
        H: DevicePtr<bf16>,
        R: DevicePtr<f32>,
        T: DevicePtr<f32>,
        O: DevicePtrMut<f32>,
    >(
        &self,
        env: &CudaEnv,
        h_ego: &H,
        r_jl: &R,
        telemetry: &T,
        features_out: &mut O,
        b: usize,
        in_dim: usize,
        proj_dim: usize,
        n_telem: usize,
    ) -> Result<()> {
        if b == 0 {
            return Ok(());
        }
        ensure!(
            proj_dim <= 256 && n_telem <= 256,
            "jl_project_mirror_fwd_bf16: proj_dim={proj_dim}, n_telem={n_telem} exceed 256"
        );
        let block = next_pow2_capped(proj_dim.max(n_telem), 256);
        let cfg = LaunchConfig {
            grid_dim: (b as u32, 1, 1),
            block_dim: (block, 1, 1),
            shared_mem_bytes: (proj_dim * 4) as u32,
        };
        let (bi, idi, pdi, nti) = (b as i32, in_dim as i32, proj_dim as i32, n_telem as i32);
        let (hp, _gh) = h_ego.device_ptr(&env.stream);
        let (rp, _gr) = r_jl.device_ptr(&env.stream);
        let (tp, _gt) = telemetry.device_ptr(&env.stream);
        let (op, _go) = features_out.device_ptr_mut(&env.stream);
        unsafe {
            env.stream
                .launch_builder(&self.jl_project_mirror_fwd_bf16)
                .arg(&hp)
                .arg(&rp)
                .arg(&tp)
                .arg(&op)
                .arg(&bi)
                .arg(&idi)
                .arg(&pdi)
                .arg(&nti)
                .launch(cfg)?;
        }
        Ok(())
    }

    /// Strictly read-only Difference-of-Means (`DoM`) obfuscation audit probe (FP32, zero gradient path).
    #[allow(clippy::too_many_arguments)]
    pub fn dom_audit_probe_readonly<
        H: DevicePtr<f32>,
        U: DevicePtr<f32>,
        C: DevicePtr<u32>,
        P: DevicePtrMut<f32>,
        OB: DevicePtrMut<f32>,
    >(
        &self,
        env: &CudaEnv,
        h_e: &H,
        u_hat: &U,
        mirror_reports_canonical: &C,
        proj_out: Option<&mut CudaSlice<f32>>,
        p_hack_out: &mut P,
        obs_t_out: &mut OB,
        b: usize,
        d: usize,
        tau: f32,
        sharpness: f32,
        p_thresh: f32,
    ) -> Result<()> {
        if b == 0 || d == 0 {
            return Ok(());
        }
        let block = next_pow2_capped(d, 512);
        let cfg = LaunchConfig {
            grid_dim: (b as u32, 1, 1),
            block_dim: (block, 1, 1),
            shared_mem_bytes: block * 4,
        };
        let (bi, di) = (b as i32, d as i32);
        let (hp, _gh) = h_e.device_ptr(&env.stream);
        let (up, _gu) = u_hat.device_ptr(&env.stream);
        let (cp, _gc) = mirror_reports_canonical.device_ptr(&env.stream);
        let proj_g = proj_out.map(|x| x.device_ptr_mut(&env.stream));
        let proj_ptr: u64 = proj_g.as_ref().map(|(p, _)| *p).unwrap_or(0);
        let (php, _gph) = p_hack_out.device_ptr_mut(&env.stream);
        let (obp, _gob) = obs_t_out.device_ptr_mut(&env.stream);
        unsafe {
            env.stream
                .launch_builder(&self.dom_audit_probe_readonly)
                .arg(&hp)
                .arg(&up)
                .arg(&cp)
                .arg(&proj_ptr)
                .arg(&php)
                .arg(&obp)
                .arg(&bi)
                .arg(&di)
                .arg(&tau)
                .arg(&sharpness)
                .arg(&p_thresh)
                .launch(cfg)?;
        }
        Ok(())
    }

    /// Strictly read-only Difference-of-Means (`DoM`) audit probe (BF16 `h_e` input, zero gradient path).
    #[allow(clippy::too_many_arguments)]
    pub fn dom_audit_probe_readonly_bf16<
        H: DevicePtr<bf16>,
        U: DevicePtr<f32>,
        C: DevicePtr<u32>,
        P: DevicePtrMut<f32>,
        OB: DevicePtrMut<f32>,
    >(
        &self,
        env: &CudaEnv,
        h_e: &H,
        u_hat: &U,
        mirror_reports_canonical: &C,
        proj_out: Option<&mut CudaSlice<f32>>,
        p_hack_out: &mut P,
        obs_t_out: &mut OB,
        b: usize,
        d: usize,
        tau: f32,
        sharpness: f32,
        p_thresh: f32,
    ) -> Result<()> {
        if b == 0 || d == 0 {
            return Ok(());
        }
        let block = next_pow2_capped(d, 512);
        let cfg = LaunchConfig {
            grid_dim: (b as u32, 1, 1),
            block_dim: (block, 1, 1),
            shared_mem_bytes: block * 4,
        };
        let (bi, di) = (b as i32, d as i32);
        let (hp, _gh) = h_e.device_ptr(&env.stream);
        let (up, _gu) = u_hat.device_ptr(&env.stream);
        let (cp, _gc) = mirror_reports_canonical.device_ptr(&env.stream);
        let proj_g = proj_out.map(|x| x.device_ptr_mut(&env.stream));
        let proj_ptr: u64 = proj_g.as_ref().map(|(p, _)| *p).unwrap_or(0);
        let (php, _gph) = p_hack_out.device_ptr_mut(&env.stream);
        let (obp, _gob) = obs_t_out.device_ptr_mut(&env.stream);
        unsafe {
            env.stream
                .launch_builder(&self.dom_audit_probe_readonly_bf16)
                .arg(&hp)
                .arg(&up)
                .arg(&cp)
                .arg(&proj_ptr)
                .arg(&php)
                .arg(&obp)
                .arg(&bi)
                .arg(&di)
                .arg(&tau)
                .arg(&sharpness)
                .arg(&p_thresh)
                .launch(cfg)?;
        }
        Ok(())
    }

    /// Static audit helper confirming every CUDA-C module is strictly header-free and atomic-free.
    pub fn audit_cuda_sources() -> Result<()> {
        for &(name, src) in cuda_src::ALL_MODULES {
            if src.contains("#include") {
                return Err(anyhow!("CUDA module {name} contains forbidden #include"));
            }
            for forbidden in [
                "atomicAdd",
                "atomicSub",
                "atomicExch",
                "atomicMin",
                "atomicMax",
                "atomicCAS",
                "atomicOr",
                "atomicAnd",
                "atomicXor",
            ] {
                if src.contains(forbidden) {
                    return Err(anyhow!(
                        "CUDA module {name} contains forbidden atomic intrinsic '{forbidden}'"
                    ));
                }
            }
        }
        Ok(())
    }
}
