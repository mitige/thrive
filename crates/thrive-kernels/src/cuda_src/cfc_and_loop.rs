//! Closed-Form Continuous-Time (`CfC`) cell, GLM-5.4 conservative write gate,
//! Inkling 2 Mini zero-init read gate, `RMSNorm`, `SwiGLU`, f32<->bf16 conversions,
//! and scaled residual addition.
//! Zero `#include`, zero float atomics, 100% deterministic.

pub const CFC_AND_LOOP_CU: &str = include_str!("cfc_and_loop.cu");
