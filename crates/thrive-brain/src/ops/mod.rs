//! Header-free, atomic-free NVRTC CUDA helper kernels for `thrive-brain`
//! (`arch="compute_86"`, `use_fast_math=false`, zero `#include`, zero float atomics).

use anyhow::Result;
use cudarc::driver::CudaFunction;
use thrive_cuda::CudaEnv;

mod elementwise;
mod entity;
mod fused;
mod routing;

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
    extract_ego_only_bf16: CudaFunction,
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
    fused_rmsnorm_mask_bf16_train: CudaFunction,
    fused_attn_post_to_ffn_in_bf16_train: CudaFunction,
    fused_rmsnorm_resid_mask_bf16_train: CudaFunction,
    fused_rmsnorm_resid_mask_bf16_to_f32_train: CudaFunction,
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
            extract_ego_only_bf16: m.load_function("extract_ego_only_bf16")?,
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
            fused_rmsnorm_mask_bf16_train: m.load_function("fused_rmsnorm_mask_bf16_train")?,
            fused_attn_post_to_ffn_in_bf16_train: m
                .load_function("fused_attn_post_to_ffn_in_bf16_train")?,
            fused_rmsnorm_resid_mask_bf16_train: m
                .load_function("fused_rmsnorm_resid_mask_bf16_train")?,
            fused_rmsnorm_resid_mask_bf16_to_f32_train: m
                .load_function("fused_rmsnorm_resid_mask_bf16_to_f32_train")?,
        })
    }
}
