//! Header-free NVRTC CUDA-C source modules (`zero #include`, `zero float atomics`,
//! compiled with `arch="compute_86", use_fast_math=false`).

pub mod cfc_and_loop;
pub mod choice_mirror;
pub mod eggroll_es;
pub mod entity_cross_attn_ego;
pub mod entity_flash_attn_bf16;
pub mod rl_and_optim;

pub use cfc_and_loop::CFC_AND_LOOP_CU;
pub use choice_mirror::CHOICE_MIRROR_CU;
pub use eggroll_es::EGGROLL_ES_CU;
pub use entity_cross_attn_ego::ENTITY_CROSS_ATTN_EGO_CU;
pub use entity_flash_attn_bf16::ENTITY_FLASH_ATTN_BF16_CU;
pub use rl_and_optim::RL_AND_OPTIM_CU;

/// All CUDA-C sources paired with their canonical NVRTC module names.
pub const ALL_MODULES: &[(&str, &str)] = &[
    ("thrive_entity_flash_attn_bf16", ENTITY_FLASH_ATTN_BF16_CU),
    ("thrive_entity_cross_attn_ego", ENTITY_CROSS_ATTN_EGO_CU),
    ("thrive_cfc_and_loop", CFC_AND_LOOP_CU),
    ("thrive_eggroll_es", EGGROLL_ES_CU),
    ("thrive_rl_and_optim", RL_AND_OPTIM_CU),
    ("thrive_choice_mirror", CHOICE_MIRROR_CU),
];
