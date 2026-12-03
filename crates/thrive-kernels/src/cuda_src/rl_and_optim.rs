//! Continuous-Time GAE (irregular `dt_k`), Beta + Masked Bernoulli CT-PPO + CAPS loss,
//! Single-pass Fused `AdamW` (FP32 master + BF16 shadow + NaN/Inf check),
//! and `zero_optimizer_state` for mandatory Dusk reset.
//! Zero `#include`, zero float atomics, 100% deterministic.

pub const RL_AND_OPTIM_CU: &str = include_str!("rl_and_optim.cu");
