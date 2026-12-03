//! EGGROLL / LOO-ROLL Low-Rank GPU Evolution Strategies kernels:
//! - Counter-based `Philox4x32-10` matching `thrive_math::Philox4x32` bit-for-bit
//! - `philox_lowrank_ab`: generates rank-r factors `A_k`[M, m, r] and `B_k`[M, n, r]
//! - `eggroll_fused_perturb_add`: applies `y_k` += (sigma / sqrt(r)) * ((`x_k` @ `B_k`) @ `A_k^T`)
//! - `eggroll_fused_perturb_bwd_dx`: analytic adjoint for KS-4 gradcheck
//! - `loo_roll_weight_accum`: Leave-One-Out ES update on FP32 master + BF16 shadow sync
//! Zero `#include`, zero float atomics, 100% deterministic.

pub const EGGROLL_ES_CU: &str = include_str!("eggroll_es.cu");
