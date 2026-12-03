//! SM 8.6 inline-PTX BF16 Entity FlashAttention-2 (`N = 32`, `Dh = 32`, GQA)
//! plus FP32 exact reference kernels.
//! Zero `#include`, zero float atomics, 100% deterministic.

pub const ENTITY_FLASH_ATTN_BF16_CU: &str = include_str!("entity_flash_attn_bf16.cu");
