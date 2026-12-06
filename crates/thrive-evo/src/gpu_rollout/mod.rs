//! End-to-end GPU-resident parallel training, distillation, RL (`CT-PPO + RePPO`),
//! low-rank ES (`EGGROLL / LOO-ROLL`), and full 5-minute match evaluation engine.
//!
//! Zero per-step CPU↔GPU observation or action roundtrips:
//! `GpuArenaBatch` -> `GpuVisionMotorBatch` (`110°` FOV + `Profile::elite()`) ->
//! `GpuBrain::forward_infer_merged` (BF16 Tensor Cores) -> `GpuRolloutBuffer` (VRAM BF16) ->
//! `ct_gae_variable_dt` + `beta_bernoulli_ctppo_loss` + `hl_gauss_critic` + `world_model` +
//! full BPTT + fused `AdamW`.
//!
//! Zero `#include`, zero float atomics, `arch="compute_86"`, `use_fast_math=false`.
//!
//! Layout:
//! - `kernels` —`GPU_ROLLOUT_CU` NVRTC source + `GpuRolloutOps` launch wrappers.
//! - `rollout` — `GpuRolloutBuffer` (+ dual CT-GAE), minibatch scratch, team/opponent slicing.
//! - `workspace` — `GpuRlWorkspace` VRAM allocation and arena reset helpers.
//! - `ppo` — `GpuPpoConfig`/`GpuPpoStepReport`, `ExploiterStyle`, `collect_and_update`.
//! - `s0` — S0 distillation and Gate G1 audit.
//! - `eval` — full-match GPU evaluation and the EGGROLL ES burst runner.

mod eval;
mod kernels;
mod ppo;
mod rollout;
mod s0;
#[cfg(test)]
mod slater_parity;
mod workspace;

pub use eval::{
    GpuBrainEvalReport, GpuKinematicSummary, gpu_eggroll_es_burst, gpu_eval_brain_vs_opponent,
};
pub use kernels::{GPU_ROLLOUT_CU, GpuRolloutOps, SlaterKernelInputs};
pub use ppo::{ExploiterStyle, GpuPpoConfig, GpuPpoStepReport};
pub use rollout::{
    ArenaOpponentSlice, GpuBrainOpponent, GpuRolloutBuffer, collect_team_car_indices,
    curriculum_mix_team_sizes,
};
pub use s0::{
    GpuG1AuditReport, GpuS0Config, GpuS0Report, gpu_audit_g1_checkpoint, gpu_run_s0_distillation,
};
pub use workspace::GpuRlWorkspace;

use thrive_cuda::CudaEnv;

#[inline]
fn nvml_vram_used_mib(env: &CudaEnv) -> f64 {
    env.nvml
        .as_ref()
        .and_then(|n| n.snapshot().ok())
        .map(|s| s.used_vram_mib)
        .unwrap_or(0.0)
}
