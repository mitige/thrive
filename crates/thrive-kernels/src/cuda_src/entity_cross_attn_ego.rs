//! Ego-query entity cross-attention (one query token per sample attending to all `N = 32`
//! key/value tokens, `Dh = 32`, GQA) with its exact backward.
//! Zero `#include`, zero float atomics, 100% deterministic.

pub const ENTITY_CROSS_ATTN_EGO_CU: &str = include_str!("entity_cross_attn_ego.cu");
