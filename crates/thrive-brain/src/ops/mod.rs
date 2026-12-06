//! Header-free, atomic-free NVRTC CUDA helper kernels for `thrive-brain`
//! (`arch="compute_86"`, `use_fast_math=false`, zero `#include`, zero float atomics).

use anyhow::Result;
use cudarc::driver::CudaFunction;
use thrive_cuda::CudaEnv;

mod compact;
mod elementwise;
mod entity;
mod ffn_f16;
mod fused;
mod routing;

pub use compact::COMPACT_BWD_RPB;

pub const BRAIN_OPS_CU: &str = include_str!("../kernels/brain_ops.cu");

#[inline]
fn grid_1d(n: usize, block: u32) -> u32 {
    n.div_ceil(block as usize) as u32
}

#[inline]
fn next_pow2_capped(v: usize, max_t: u32) -> u32 {
    let mut p = 32u32;
    while (p as usize) < v && p < max_t {
        p <<= 1;
    }
    p.min(max_t)
}

pub struct BrainOps {
    add_bias_f32: CudaFunction,
    bias_bwd_f32: CudaFunction,
    entity_encode_fwd_f32: CudaFunction,
    entity_encode_bwd_params_f32: CudaFunction,
    entity_encode_bwd_dx_f32: CudaFunction,
    entity_type_rmsnorm_fwd_f32: CudaFunction,
    entity_type_rmsnorm_bwd_dx_f32: CudaFunction,
    entity_type_rmsnorm_bwd_dw_f32: CudaFunction,
    pool_concat_cfc_in_f32: CudaFunction,
    pool_concat_cfc_in_bwd_f32: CudaFunction,
    split_cfc_4_f32: CudaFunction,
    merge_cfc_4_bwd_f32: CudaFunction,
    broadcast_add_masked_f32: CudaFunction,
    broadcast_add_masked_bwd_dz_f32: CudaFunction,
    apply_token_mask_f32: CudaFunction,
    apply_token_mask_bf16: CudaFunction,
    extract_ego_concat_f32: CudaFunction,
    extract_ego_concat_bwd_f32: CudaFunction,
    silu_fwd_f32: CudaFunction,
    silu_bwd_f32: CudaFunction,
    hl_gauss_critic_fwd_bwd: CudaFunction,
    zero_f32: CudaFunction,
    add_inplace_f32: CudaFunction,
    scale_inplace_f32: CudaFunction,
    l2_sq_block_reduce_f32: CudaFunction,
    shrink_perturb_f32: CudaFunction,
    extract_ego_only_f32: CudaFunction,
    concat_wm_in_f32: CudaFunction,
    slice_dwm_in_to_dego_f32: CudaFunction,
    fused_rmsnorm_mask_to_bf16: CudaFunction,
    fused_attn_post_to_ffn_in: CudaFunction,
    fused_rmsnorm_resid_mask_f32: CudaFunction,
    fused_rmsnorm_mask_to_bf16_train: CudaFunction,
    fused_attn_post_to_ffn_in_train: CudaFunction,
    fused_rmsnorm_resid_mask_train: CudaFunction,
    fused_add_resid_mask_f32: CudaFunction,
    gather_ego_mask_u32: CudaFunction,
    fused_add_ego_resid_mask_f32: CudaFunction,
    compact_valid_tokens_u32: CudaFunction,
    fused_entity_encode_compact_fwd: CudaFunction,
    entity_type_rmsnorm_bwd_dx_compact_f32: CudaFunction,
    entity_type_rmsnorm_bwd_dw_bucketed_f32: CudaFunction,
    entity_encode_bwd_params_bucketed_f32: CudaFunction,
    pool_concat_cfc_in_ragged_f32: CudaFunction,
    pool_concat_cfc_in_bwd_ragged_f32: CudaFunction,
    broadcast_add_compact_f32: CudaFunction,
    broadcast_add_bwd_dz_ragged_f32: CudaFunction,
    gather_ego_compact_f32_bf16: CudaFunction,
    scatter_add_ego_compact_f32: CudaFunction,
    extract_ego_concat_compact_f32: CudaFunction,
    extract_ego_concat_compact_bwd_f32: CudaFunction,
    lora_merge_layer_to_bf16: CudaFunction,
    lora_fold_dw_db_f32: CudaFunction,
    fused_post_to_next_in_compact_f32: CudaFunction,
    fused_post_to_next_in_compact_bf16_raw: CudaFunction,
    fused_rmsnorm_resid_compact_f32: CudaFunction,
    fused_rmsnorm_resid_compact_bf16_raw: CudaFunction,
    fused_rmsnorm_to_bf16_compact: CudaFunction,
    fused_inkling_to_norm_bf16_compact: CudaFunction,
    fused_glm_write_bias_compact_fwd: CudaFunction,
    fused_glm_write_bias_compact_bf16_fwd: CudaFunction,
    rmsnorm_bwd_256_to_bf16_f32: CudaFunction,
    rmsnorm_bwd_256_to_bf16_bf16_x: CudaFunction,
    rmsnorm_bwd_256_add_resid_f32: CudaFunction,
    rmsnorm_bwd_256_add_ego_resid_f32: CudaFunction,
    fused_glm_write_bias_bwd_256_to_bf16: CudaFunction,
    fused_glm_write_bias_bwd_256_bf16_to_bf16: CudaFunction,
    fused_inkling_bwd_256: CudaFunction,
    fused_attn_post_to_ffn_in_train_bf16_raw: CudaFunction,
    fused_rmsnorm_resid_mask_train_bf16_raw: CudaFunction,
    f32_to_f16_sat_vec: CudaFunction,
    max_abs_f32_stage1: CudaFunction,
    pow2_scale_stage2: CudaFunction,
    swiglu_fwd_paired_f16: CudaFunction,
    swiglu_bwd_paired_f16: CudaFunction,
    fused_post_to_next_in_compact_f32_to_f16: CudaFunction,
    fused_post_to_next_in_compact_bf16_to_f16: CudaFunction,
    fused_post_to_next_in_compact_f16_raw: CudaFunction,
    fused_rmsnorm_resid_compact_f16_raw: CudaFunction,
    rmsnorm_bwd_256_to_f16_f16_x_dyn: CudaFunction,
    rmsnorm_bwd_256_add_resid_f16_dy_dyn: CudaFunction,
    accum_dev_scaled_f32: CudaFunction,
    accum_dev_scaled_f16_to_f32: CudaFunction,
}

impl BrainOps {
    pub fn new(env: &CudaEnv) -> Result<Self> {
        let m = env.compile_and_load("thrive_brain_ops", BRAIN_OPS_CU)?;
        Ok(Self {
            add_bias_f32: m.load_function("add_bias_f32")?,
            bias_bwd_f32: m.load_function("bias_bwd_f32")?,
            entity_encode_fwd_f32: m.load_function("entity_encode_fwd_f32")?,
            entity_encode_bwd_params_f32: m.load_function("entity_encode_bwd_params_f32")?,
            entity_encode_bwd_dx_f32: m.load_function("entity_encode_bwd_dx_f32")?,
            entity_type_rmsnorm_fwd_f32: m.load_function("entity_type_rmsnorm_fwd_f32")?,
            entity_type_rmsnorm_bwd_dx_f32: m.load_function("entity_type_rmsnorm_bwd_dx_f32")?,
            entity_type_rmsnorm_bwd_dw_f32: m.load_function("entity_type_rmsnorm_bwd_dw_f32")?,
            pool_concat_cfc_in_f32: m.load_function("pool_concat_cfc_in_f32")?,
            pool_concat_cfc_in_bwd_f32: m.load_function("pool_concat_cfc_in_bwd_f32")?,
            split_cfc_4_f32: m.load_function("split_cfc_4_f32")?,
            merge_cfc_4_bwd_f32: m.load_function("merge_cfc_4_bwd_f32")?,
            broadcast_add_masked_f32: m.load_function("broadcast_add_masked_f32")?,
            broadcast_add_masked_bwd_dz_f32: m.load_function("broadcast_add_masked_bwd_dz_f32")?,
            apply_token_mask_f32: m.load_function("apply_token_mask_f32")?,
            apply_token_mask_bf16: m.load_function("apply_token_mask_bf16")?,
            extract_ego_concat_f32: m.load_function("extract_ego_concat_f32")?,
            extract_ego_concat_bwd_f32: m.load_function("extract_ego_concat_bwd_f32")?,
            silu_fwd_f32: m.load_function("silu_fwd_f32")?,
            silu_bwd_f32: m.load_function("silu_bwd_f32")?,
            hl_gauss_critic_fwd_bwd: m.load_function("hl_gauss_critic_fwd_bwd")?,
            zero_f32: m.load_function("zero_f32")?,
            add_inplace_f32: m.load_function("add_inplace_f32")?,
            scale_inplace_f32: m.load_function("scale_inplace_f32")?,
            l2_sq_block_reduce_f32: m.load_function("l2_sq_block_reduce_f32")?,
            shrink_perturb_f32: m.load_function("shrink_perturb_f32")?,
            extract_ego_only_f32: m.load_function("extract_ego_only_f32")?,
            concat_wm_in_f32: m.load_function("concat_wm_in_f32")?,
            slice_dwm_in_to_dego_f32: m.load_function("slice_dwm_in_to_dego_f32")?,
            fused_rmsnorm_mask_to_bf16: m.load_function("fused_rmsnorm_mask_to_bf16")?,
            fused_attn_post_to_ffn_in: m.load_function("fused_attn_post_to_ffn_in")?,
            fused_rmsnorm_resid_mask_f32: m.load_function("fused_rmsnorm_resid_mask_f32")?,
            fused_rmsnorm_mask_to_bf16_train: m.load_function("fused_rmsnorm_mask_to_bf16_train")?,
            fused_attn_post_to_ffn_in_train: m.load_function("fused_attn_post_to_ffn_in_train")?,
            fused_rmsnorm_resid_mask_train: m.load_function("fused_rmsnorm_resid_mask_train")?,
            fused_add_resid_mask_f32: m.load_function("fused_add_resid_mask_f32")?,
            gather_ego_mask_u32: m.load_function("gather_ego_mask_u32")?,
            fused_add_ego_resid_mask_f32: m.load_function("fused_add_ego_resid_mask_f32")?,
            compact_valid_tokens_u32: m.load_function("compact_valid_tokens_u32")?,
            fused_entity_encode_compact_fwd: m.load_function("fused_entity_encode_compact_fwd")?,
            entity_type_rmsnorm_bwd_dx_compact_f32: m
                .load_function("entity_type_rmsnorm_bwd_dx_compact_f32")?,
            entity_type_rmsnorm_bwd_dw_bucketed_f32: m
                .load_function("entity_type_rmsnorm_bwd_dw_bucketed_f32")?,
            entity_encode_bwd_params_bucketed_f32: m
                .load_function("entity_encode_bwd_params_bucketed_f32")?,
            pool_concat_cfc_in_ragged_f32: m.load_function("pool_concat_cfc_in_ragged_f32")?,
            pool_concat_cfc_in_bwd_ragged_f32: m
                .load_function("pool_concat_cfc_in_bwd_ragged_f32")?,
            broadcast_add_compact_f32: m.load_function("broadcast_add_compact_f32")?,
            broadcast_add_bwd_dz_ragged_f32: m.load_function("broadcast_add_bwd_dz_ragged_f32")?,
            gather_ego_compact_f32_bf16: m.load_function("gather_ego_compact_f32_bf16")?,
            scatter_add_ego_compact_f32: m.load_function("scatter_add_ego_compact_f32")?,
            extract_ego_concat_compact_f32: m.load_function("extract_ego_concat_compact_f32")?,
            extract_ego_concat_compact_bwd_f32: m
                .load_function("extract_ego_concat_compact_bwd_f32")?,
            lora_merge_layer_to_bf16: m.load_function("lora_merge_layer_to_bf16")?,
            lora_fold_dw_db_f32: m.load_function("lora_fold_dw_db_f32")?,
            fused_post_to_next_in_compact_f32: m
                .load_function("fused_post_to_next_in_compact_f32")?,
            fused_post_to_next_in_compact_bf16_raw: m
                .load_function("fused_post_to_next_in_compact_bf16_raw")?,
            fused_rmsnorm_resid_compact_f32: m.load_function("fused_rmsnorm_resid_compact_f32")?,
            fused_rmsnorm_resid_compact_bf16_raw: m
                .load_function("fused_rmsnorm_resid_compact_bf16_raw")?,
            fused_rmsnorm_to_bf16_compact: m.load_function("fused_rmsnorm_to_bf16_compact")?,
            fused_inkling_to_norm_bf16_compact: m
                .load_function("fused_inkling_to_norm_bf16_compact")?,
            fused_glm_write_bias_compact_fwd: m
                .load_function("fused_glm_write_bias_compact_fwd")?,
            fused_glm_write_bias_compact_bf16_fwd: m
                .load_function("fused_glm_write_bias_compact_bf16_fwd")?,
            rmsnorm_bwd_256_to_bf16_f32: m.load_function("rmsnorm_bwd_256_to_bf16_f32")?,
            rmsnorm_bwd_256_to_bf16_bf16_x: m.load_function("rmsnorm_bwd_256_to_bf16_bf16_x")?,
            rmsnorm_bwd_256_add_resid_f32: m.load_function("rmsnorm_bwd_256_add_resid_f32")?,
            rmsnorm_bwd_256_add_ego_resid_f32: m
                .load_function("rmsnorm_bwd_256_add_ego_resid_f32")?,
            fused_glm_write_bias_bwd_256_to_bf16: m
                .load_function("fused_glm_write_bias_bwd_256_to_bf16")?,
            fused_glm_write_bias_bwd_256_bf16_to_bf16: m
                .load_function("fused_glm_write_bias_bwd_256_bf16_to_bf16")?,
            fused_inkling_bwd_256: m.load_function("fused_inkling_bwd_256")?,
            fused_attn_post_to_ffn_in_train_bf16_raw: m
                .load_function("fused_attn_post_to_ffn_in_train_bf16_raw")?,
            fused_rmsnorm_resid_mask_train_bf16_raw: m
                .load_function("fused_rmsnorm_resid_mask_train_bf16_raw")?,
            f32_to_f16_sat_vec: m.load_function("f32_to_f16_sat_vec")?,
            max_abs_f32_stage1: m.load_function("max_abs_f32_stage1")?,
            pow2_scale_stage2: m.load_function("pow2_scale_stage2")?,
            swiglu_fwd_paired_f16: m.load_function("swiglu_fwd_paired_f16")?,
            swiglu_bwd_paired_f16: m.load_function("swiglu_bwd_paired_f16")?,
            fused_post_to_next_in_compact_f32_to_f16: m
                .load_function("fused_post_to_next_in_compact_f32_to_f16")?,
            fused_post_to_next_in_compact_bf16_to_f16: m
                .load_function("fused_post_to_next_in_compact_bf16_to_f16")?,
            fused_post_to_next_in_compact_f16_raw: m
                .load_function("fused_post_to_next_in_compact_f16_raw")?,
            fused_rmsnorm_resid_compact_f16_raw: m
                .load_function("fused_rmsnorm_resid_compact_f16_raw")?,
            rmsnorm_bwd_256_to_f16_f16_x_dyn: m
                .load_function("rmsnorm_bwd_256_to_f16_f16_x_dyn")?,
            rmsnorm_bwd_256_add_resid_f16_dy_dyn: m
                .load_function("rmsnorm_bwd_256_add_resid_f16_dy_dyn")?,
            accum_dev_scaled_f32: m.load_function("accum_dev_scaled_f32")?,
            accum_dev_scaled_f16_to_f32: m.load_function("accum_dev_scaled_f16_to_f32")?,
        })
    }
}
