//! Header-free, atomic-free NVRTC CUDA helper kernels for `thrive-brain`
//! (`arch="compute_86"`, `use_fast_math=false`, zero `#include`, zero float atomics).

use anyhow::Result;
use cudarc::driver::{CudaFunction, CudaSlice, DevicePtr, DevicePtrMut, LaunchConfig, PushKernelArg};
use half::bf16;
use thrive_cuda::CudaEnv;

pub const BRAIN_OPS_CU: &str = include_str!("kernels/brain_ops.cu");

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
        })
    }

    pub fn add_bias_f32<Y: DevicePtrMut<f32>, B: DevicePtr<f32>>(
        &self,
        env: &CudaEnv,
        y: &mut Y,
        b: &B,
        rows: usize,
        cols: usize,
    ) -> Result<()> {
        let total = rows * cols;
        if total == 0 {
            return Ok(());
        }
        let cfg = LaunchConfig {
            grid_dim: (grid_1d(total, 256), 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let (ri, ci) = (rows as i32, cols as i32);
        let (yp, _gy) = y.device_ptr_mut(&env.stream);
        let (bp, _gb) = b.device_ptr(&env.stream);
        unsafe {
            env.stream
                .launch_builder(&self.add_bias_f32)
                .arg(&yp)
                .arg(&bp)
                .arg(&ri)
                .arg(&ci)
                .launch(cfg)?;
        }
        Ok(())
    }

    pub fn bias_bwd_f32<DY: DevicePtr<f32>, DB: DevicePtrMut<f32>>(
        &self,
        env: &CudaEnv,
        dy: &DY,
        db: &mut DB,
        rows: usize,
        cols: usize,
    ) -> Result<()> {
        if rows == 0 || cols == 0 {
            return Ok(());
        }
        let block = next_pow2_capped(rows, 512);
        let cfg = LaunchConfig {
            grid_dim: (cols as u32, 1, 1),
            block_dim: (block, 1, 1),
            shared_mem_bytes: block * 4,
        };
        let (ri, ci) = (rows as i32, cols as i32);
        let (dyp, _gdy) = dy.device_ptr(&env.stream);
        let (dbp, _gdb) = db.device_ptr_mut(&env.stream);
        unsafe {
            env.stream
                .launch_builder(&self.bias_bwd_f32)
                .arg(&dyp)
                .arg(&dbp)
                .arg(&ri)
                .arg(&ci)
                .launch(cfg)?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn entity_encode_fwd_f32<
        X: DevicePtr<f32>,
        T: DevicePtr<u32>,
        M: DevicePtr<u32>,
        W: DevicePtr<f32>,
        Bi: DevicePtr<f32>,
        Te: DevicePtr<f32>,
        Y: DevicePtrMut<f32>,
    >(
        &self,
        env: &CudaEnv,
        x_in: &X,
        entity_types: &T,
        valid_mask: &M,
        w: &W,
        bias: &Bi,
        type_emb: &Te,
        y_out: &mut Y,
        total_tokens: usize,
        in_dim: usize,
        d_model: usize,
    ) -> Result<()> {
        if total_tokens == 0 {
            return Ok(());
        }
        let cfg = LaunchConfig {
            grid_dim: (total_tokens as u32, 1, 1),
            block_dim: (d_model as u32, 1, 1),
            shared_mem_bytes: 0,
        };
        let (tti, idi, di) = (total_tokens as i32, in_dim as i32, d_model as i32);
        let (xp, _gx) = x_in.device_ptr(&env.stream);
        let (tp, _gt) = entity_types.device_ptr(&env.stream);
        let (mp, _gm) = valid_mask.device_ptr(&env.stream);
        let (wp, _gw) = w.device_ptr(&env.stream);
        let (bp, _gb) = bias.device_ptr(&env.stream);
        let (tep, _gte) = type_emb.device_ptr(&env.stream);
        let (yp, _gy) = y_out.device_ptr_mut(&env.stream);
        unsafe {
            env.stream
                .launch_builder(&self.entity_encode_fwd_f32)
                .arg(&xp)
                .arg(&tp)
                .arg(&mp)
                .arg(&wp)
                .arg(&bp)
                .arg(&tep)
                .arg(&yp)
                .arg(&tti)
                .arg(&idi)
                .arg(&di)
                .launch(cfg)?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn entity_encode_bwd_params_f32<
        DY: DevicePtr<f32>,
        X: DevicePtr<f32>,
        T: DevicePtr<u32>,
        M: DevicePtr<u32>,
        DW: DevicePtrMut<f32>,
        DB: DevicePtrMut<f32>,
        DT: DevicePtrMut<f32>,
    >(
        &self,
        env: &CudaEnv,
        dy: &DY,
        x_in: &X,
        entity_types: &T,
        valid_mask: &M,
        dw: &mut DW,
        dbias: &mut DB,
        dtype_emb: &mut DT,
        total_tokens: usize,
        in_dim: usize,
        d_model: usize,
    ) -> Result<()> {
        if total_tokens == 0 {
            return Ok(());
        }
        let block = 128u32;
        let cfg = LaunchConfig {
            grid_dim: ((8 * d_model) as u32, 1, 1),
            block_dim: (block, 1, 1),
            shared_mem_bytes: block * 4,
        };
        let (tti, idi, di) = (total_tokens as i32, in_dim as i32, d_model as i32);
        let (dyp, _gdy) = dy.device_ptr(&env.stream);
        let (xp, _gx) = x_in.device_ptr(&env.stream);
        let (tp, _gt) = entity_types.device_ptr(&env.stream);
        let (mp, _gm) = valid_mask.device_ptr(&env.stream);
        let (dwp, _gdw) = dw.device_ptr_mut(&env.stream);
        let (dbp, _gdb) = dbias.device_ptr_mut(&env.stream);
        let (dtp, _gdt) = dtype_emb.device_ptr_mut(&env.stream);
        unsafe {
            env.stream
                .launch_builder(&self.entity_encode_bwd_params_f32)
                .arg(&dyp)
                .arg(&xp)
                .arg(&tp)
                .arg(&mp)
                .arg(&dwp)
                .arg(&dbp)
                .arg(&dtp)
                .arg(&tti)
                .arg(&idi)
                .arg(&di)
                .launch(cfg)?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn entity_encode_bwd_dx_f32<
        DY: DevicePtr<f32>,
        T: DevicePtr<u32>,
        M: DevicePtr<u32>,
        W: DevicePtr<f32>,
        DX: DevicePtrMut<f32>,
    >(
        &self,
        env: &CudaEnv,
        dy: &DY,
        entity_types: &T,
        valid_mask: &M,
        w: &W,
        dx_in: &mut DX,
        total_tokens: usize,
        in_dim: usize,
        d_model: usize,
    ) -> Result<()> {
        if total_tokens == 0 {
            return Ok(());
        }
        let cfg = LaunchConfig {
            grid_dim: (total_tokens as u32, 1, 1),
            block_dim: (in_dim as u32, 1, 1),
            shared_mem_bytes: 0,
        };
        let (tti, idi, di) = (total_tokens as i32, in_dim as i32, d_model as i32);
        let (dyp, _gdy) = dy.device_ptr(&env.stream);
        let (tp, _gt) = entity_types.device_ptr(&env.stream);
        let (mp, _gm) = valid_mask.device_ptr(&env.stream);
        let (wp, _gw) = w.device_ptr(&env.stream);
        let (dxp, _gdx) = dx_in.device_ptr_mut(&env.stream);
        unsafe {
            env.stream
                .launch_builder(&self.entity_encode_bwd_dx_f32)
                .arg(&dyp)
                .arg(&tp)
                .arg(&mp)
                .arg(&wp)
                .arg(&dxp)
                .arg(&tti)
                .arg(&idi)
                .arg(&di)
                .launch(cfg)?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn entity_type_rmsnorm_fwd_f32<
        X: DevicePtr<f32>,
        T: DevicePtr<u32>,
        M: DevicePtr<u32>,
        W: DevicePtr<f32>,
        Y: DevicePtrMut<f32>,
        R: DevicePtrMut<f32>,
    >(
        &self,
        env: &CudaEnv,
        x: &X,
        entity_types: &T,
        valid_mask: &M,
        w_norm: &W,
        y: &mut Y,
        inv_rms: &mut R,
        total_tokens: usize,
        d_model: usize,
        eps: f32,
    ) -> Result<()> {
        if total_tokens == 0 {
            return Ok(());
        }
        let block = next_pow2_capped(d_model, 512);
        let cfg = LaunchConfig {
            grid_dim: (total_tokens as u32, 1, 1),
            block_dim: (block, 1, 1),
            shared_mem_bytes: block * 4,
        };
        let (tti, di) = (total_tokens as i32, d_model as i32);
        let (xp, _gx) = x.device_ptr(&env.stream);
        let (tp, _gt) = entity_types.device_ptr(&env.stream);
        let (mp, _gm) = valid_mask.device_ptr(&env.stream);
        let (wp, _gw) = w_norm.device_ptr(&env.stream);
        let (yp, _gy) = y.device_ptr_mut(&env.stream);
        let (rp, _gr) = inv_rms.device_ptr_mut(&env.stream);
        unsafe {
            env.stream
                .launch_builder(&self.entity_type_rmsnorm_fwd_f32)
                .arg(&xp)
                .arg(&tp)
                .arg(&mp)
                .arg(&wp)
                .arg(&yp)
                .arg(&rp)
                .arg(&tti)
                .arg(&di)
                .arg(&eps)
                .launch(cfg)?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn entity_type_rmsnorm_bwd_f32<
        DY: DevicePtr<f32>,
        X: DevicePtr<f32>,
        T: DevicePtr<u32>,
        M: DevicePtr<u32>,
        W: DevicePtr<f32>,
        R: DevicePtr<f32>,
        DX: DevicePtrMut<f32>,
        DW: DevicePtrMut<f32>,
    >(
        &self,
        env: &CudaEnv,
        dy: &DY,
        x: &X,
        entity_types: &T,
        valid_mask: &M,
        w_norm: &W,
        inv_rms: &R,
        dx: &mut DX,
        dw_norm: &mut DW,
        total_tokens: usize,
        d_model: usize,
    ) -> Result<()> {
        if total_tokens == 0 {
            return Ok(());
        }
        let (tti, di) = (total_tokens as i32, d_model as i32);
        let (dyp, _gdy) = dy.device_ptr(&env.stream);
        let (xp, _gx) = x.device_ptr(&env.stream);
        let (tp, _gt) = entity_types.device_ptr(&env.stream);
        let (mp, _gm) = valid_mask.device_ptr(&env.stream);
        let (wp, _gw) = w_norm.device_ptr(&env.stream);
        let (rp, _gr) = inv_rms.device_ptr(&env.stream);
        let (dxp, _gdx) = dx.device_ptr_mut(&env.stream);
        let (dwp, _gdw) = dw_norm.device_ptr_mut(&env.stream);

        let block_dx = next_pow2_capped(d_model, 512);
        let cfg_dx = LaunchConfig {
            grid_dim: (total_tokens as u32, 1, 1),
            block_dim: (block_dx, 1, 1),
            shared_mem_bytes: block_dx * 4,
        };
        unsafe {
            env.stream
                .launch_builder(&self.entity_type_rmsnorm_bwd_dx_f32)
                .arg(&dyp)
                .arg(&xp)
                .arg(&tp)
                .arg(&mp)
                .arg(&wp)
                .arg(&rp)
                .arg(&dxp)
                .arg(&tti)
                .arg(&di)
                .launch(cfg_dx)?;
        }

        let block_dw = next_pow2_capped(total_tokens, 512);
        let cfg_dw = LaunchConfig {
            grid_dim: ((8 * d_model) as u32, 1, 1),
            block_dim: (block_dw, 1, 1),
            shared_mem_bytes: block_dw * 4,
        };
        unsafe {
            env.stream
                .launch_builder(&self.entity_type_rmsnorm_bwd_dw_f32)
                .arg(&dyp)
                .arg(&xp)
                .arg(&tp)
                .arg(&mp)
                .arg(&rp)
                .arg(&dwp)
                .arg(&tti)
                .arg(&di)
                .launch(cfg_dw)?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn pool_concat_cfc_in_f32<
        H: DevicePtr<f32>,
        M: DevicePtr<u32>,
        Z: DevicePtr<f32>,
        UZ: DevicePtrMut<f32>,
    >(
        &self,
        env: &CudaEnv,
        h_pre: &H,
        valid_mask: &M,
        z_prev: &Z,
        uz_out: &mut UZ,
        b: usize,
        n: usize,
        d: usize,
    ) -> Result<()> {
        if b == 0 {
            return Ok(());
        }
        let cfg = LaunchConfig {
            grid_dim: (b as u32, 1, 1),
            block_dim: (d as u32, 1, 1),
            shared_mem_bytes: 0,
        };
        let (bi, ni, di) = (b as i32, n as i32, d as i32);
        let (hp, _gh) = h_pre.device_ptr(&env.stream);
        let (mp, _gm) = valid_mask.device_ptr(&env.stream);
        let (zp, _gz) = z_prev.device_ptr(&env.stream);
        let (uzp, _guz) = uz_out.device_ptr_mut(&env.stream);
        unsafe {
            env.stream
                .launch_builder(&self.pool_concat_cfc_in_f32)
                .arg(&hp)
                .arg(&mp)
                .arg(&zp)
                .arg(&uzp)
                .arg(&bi)
                .arg(&ni)
                .arg(&di)
                .launch(cfg)?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn pool_concat_cfc_in_bwd_f32<
        DUZ: DevicePtr<f32>,
        M: DevicePtr<u32>,
        DH: DevicePtrMut<f32>,
        DZ: DevicePtrMut<f32>,
    >(
        &self,
        env: &CudaEnv,
        duz: &DUZ,
        valid_mask: &M,
        dh_pre: &mut DH,
        dz_prev: &mut DZ,
        b: usize,
        n: usize,
        d: usize,
    ) -> Result<()> {
        if b == 0 {
            return Ok(());
        }
        let cfg = LaunchConfig {
            grid_dim: (b as u32, 1, 1),
            block_dim: (d as u32, 1, 1),
            shared_mem_bytes: 0,
        };
        let (bi, ni, di) = (b as i32, n as i32, d as i32);
        let (duzp, _gduz) = duz.device_ptr(&env.stream);
        let (mp, _gm) = valid_mask.device_ptr(&env.stream);
        let (dhp, _gdh) = dh_pre.device_ptr_mut(&env.stream);
        let (dzp, _gdz) = dz_prev.device_ptr_mut(&env.stream);
        unsafe {
            env.stream
                .launch_builder(&self.pool_concat_cfc_in_bwd_f32)
                .arg(&duzp)
                .arg(&mp)
                .arg(&dhp)
                .arg(&dzp)
                .arg(&bi)
                .arg(&ni)
                .arg(&di)
                .launch(cfg)?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn split_cfc_4_f32<
        P: DevicePtr<f32>,
        T: DevicePtrMut<f32>,
        F: DevicePtrMut<f32>,
        G1: DevicePtrMut<f32>,
        G2: DevicePtrMut<f32>,
    >(
        &self,
        env: &CudaEnv,
        packed: &P,
        raw_tau: &mut T,
        f_gate: &mut F,
        g1: &mut G1,
        g2: &mut G2,
        b: usize,
        d: usize,
    ) -> Result<()> {
        let total = b * d;
        if total == 0 {
            return Ok(());
        }
        let cfg = LaunchConfig {
            grid_dim: (grid_1d(total, 256), 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let (bi, di) = (b as i32, d as i32);
        let (pp, _gp) = packed.device_ptr(&env.stream);
        let (tp, _gt) = raw_tau.device_ptr_mut(&env.stream);
        let (fp, _gf) = f_gate.device_ptr_mut(&env.stream);
        let (g1p, _gg1) = g1.device_ptr_mut(&env.stream);
        let (g2p, _gg2) = g2.device_ptr_mut(&env.stream);
        unsafe {
            env.stream
                .launch_builder(&self.split_cfc_4_f32)
                .arg(&pp)
                .arg(&tp)
                .arg(&fp)
                .arg(&g1p)
                .arg(&g2p)
                .arg(&bi)
                .arg(&di)
                .launch(cfg)?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn merge_cfc_4_bwd_f32<
        DT: DevicePtr<f32>,
        DF: DevicePtr<f32>,
        DG1: DevicePtr<f32>,
        DG2: DevicePtr<f32>,
        G1: DevicePtr<f32>,
        G2: DevicePtr<f32>,
        DP: DevicePtrMut<f32>,
    >(
        &self,
        env: &CudaEnv,
        d_raw_tau: &DT,
        d_f_gate: &DF,
        d_g1: &DG1,
        d_g2: &DG2,
        g1_tanh: &G1,
        g2_tanh: &G2,
        d_packed: &mut DP,
        b: usize,
        d: usize,
    ) -> Result<()> {
        let total = b * d;
        if total == 0 {
            return Ok(());
        }
        let cfg = LaunchConfig {
            grid_dim: (grid_1d(total, 256), 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let (bi, di) = (b as i32, d as i32);
        let (dtp, _gdt) = d_raw_tau.device_ptr(&env.stream);
        let (dfp, _gdf) = d_f_gate.device_ptr(&env.stream);
        let (dg1p, _gdg1) = d_g1.device_ptr(&env.stream);
        let (dg2p, _gdg2) = d_g2.device_ptr(&env.stream);
        let (g1p, _gg1) = g1_tanh.device_ptr(&env.stream);
        let (g2p, _gg2) = g2_tanh.device_ptr(&env.stream);
        let (dpp, _gdp) = d_packed.device_ptr_mut(&env.stream);
        unsafe {
            env.stream
                .launch_builder(&self.merge_cfc_4_bwd_f32)
                .arg(&dtp)
                .arg(&dfp)
                .arg(&dg1p)
                .arg(&dg2p)
                .arg(&g1p)
                .arg(&g2p)
                .arg(&dpp)
                .arg(&bi)
                .arg(&di)
                .launch(cfg)?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn broadcast_add_masked_f32<
        HP: DevicePtr<f32>,
        ZP: DevicePtr<f32>,
        M: DevicePtr<u32>,
        HO: DevicePtrMut<f32>,
    >(
        &self,
        env: &CudaEnv,
        h_pre: &HP,
        z_proj: &ZP,
        valid_mask: &M,
        h_out: &mut HO,
        b: usize,
        n: usize,
        d: usize,
    ) -> Result<()> {
        let total = b * n * d;
        if total == 0 {
            return Ok(());
        }
        let cfg = LaunchConfig {
            grid_dim: (grid_1d(total, 256), 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let (bi, ni, di) = (b as i32, n as i32, d as i32);
        let (hpp, _ghp) = h_pre.device_ptr(&env.stream);
        let (zpp, _gzp) = z_proj.device_ptr(&env.stream);
        let (mp, _gm) = valid_mask.device_ptr(&env.stream);
        let (hop, _gho) = h_out.device_ptr_mut(&env.stream);
        unsafe {
            env.stream
                .launch_builder(&self.broadcast_add_masked_f32)
                .arg(&hpp)
                .arg(&zpp)
                .arg(&mp)
                .arg(&hop)
                .arg(&bi)
                .arg(&ni)
                .arg(&di)
                .launch(cfg)?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn broadcast_add_masked_bwd_dz_f32<
        DH: DevicePtr<f32>,
        M: DevicePtr<u32>,
        DZ: DevicePtrMut<f32>,
    >(
        &self,
        env: &CudaEnv,
        dh: &DH,
        valid_mask: &M,
        dz_proj: &mut DZ,
        b: usize,
        n: usize,
        d: usize,
    ) -> Result<()> {
        if b == 0 {
            return Ok(());
        }
        let cfg = LaunchConfig {
            grid_dim: (b as u32, 1, 1),
            block_dim: (d as u32, 1, 1),
            shared_mem_bytes: 0,
        };
        let (bi, ni, di) = (b as i32, n as i32, d as i32);
        let (dhp, _gdh) = dh.device_ptr(&env.stream);
        let (mp, _gm) = valid_mask.device_ptr(&env.stream);
        let (dzp, _gdz) = dz_proj.device_ptr_mut(&env.stream);
        unsafe {
            env.stream
                .launch_builder(&self.broadcast_add_masked_bwd_dz_f32)
                .arg(&dhp)
                .arg(&mp)
                .arg(&dzp)
                .arg(&bi)
                .arg(&ni)
                .arg(&di)
                .launch(cfg)?;
        }
        Ok(())
    }

    pub fn apply_token_mask_f32<X: DevicePtrMut<f32>, M: DevicePtr<u32>>(
        &self,
        env: &CudaEnv,
        x: &mut X,
        valid_mask: &M,
        total_tokens: usize,
        d: usize,
    ) -> Result<()> {
        let total = total_tokens * d;
        if total == 0 {
            return Ok(());
        }
        let cfg = LaunchConfig {
            grid_dim: (grid_1d(total, 256), 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let (tti, di) = (total_tokens as i32, d as i32);
        let (xp, _gx) = x.device_ptr_mut(&env.stream);
        let (mp, _gm) = valid_mask.device_ptr(&env.stream);
        unsafe {
            env.stream
                .launch_builder(&self.apply_token_mask_f32)
                .arg(&xp)
                .arg(&mp)
                .arg(&tti)
                .arg(&di)
                .launch(cfg)?;
        }
        Ok(())
    }

    pub fn apply_token_mask_bf16<X: DevicePtrMut<bf16>, M: DevicePtr<u32>>(
        &self,
        env: &CudaEnv,
        x: &mut X,
        valid_mask: &M,
        total_tokens: usize,
        d: usize,
    ) -> Result<()> {
        let total = total_tokens * d;
        if total == 0 {
            return Ok(());
        }
        let cfg = LaunchConfig {
            grid_dim: (grid_1d(total, 256), 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let (tti, di) = (total_tokens as i32, d as i32);
        let (xp, _gx) = x.device_ptr_mut(&env.stream);
        let (mp, _gm) = valid_mask.device_ptr(&env.stream);
        unsafe {
            env.stream
                .launch_builder(&self.apply_token_mask_bf16)
                .arg(&xp)
                .arg(&mp)
                .arg(&tti)
                .arg(&di)
                .launch(cfg)?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn extract_ego_concat_f32<H: DevicePtr<f32>, Z: DevicePtr<f32>, E: DevicePtrMut<f32>>(
        &self,
        env: &CudaEnv,
        h_out: &H,
        z_t: &Z,
        h_ego: &mut E,
        b: usize,
        n: usize,
        d: usize,
    ) -> Result<()> {
        if b == 0 {
            return Ok(());
        }
        let cfg = LaunchConfig {
            grid_dim: (b as u32, 1, 1),
            block_dim: (d as u32, 1, 1),
            shared_mem_bytes: 0,
        };
        let (bi, ni, di) = (b as i32, n as i32, d as i32);
        let (hp, _gh) = h_out.device_ptr(&env.stream);
        let (zp, _gz) = z_t.device_ptr(&env.stream);
        let (ep, _ge) = h_ego.device_ptr_mut(&env.stream);
        unsafe {
            env.stream
                .launch_builder(&self.extract_ego_concat_f32)
                .arg(&hp)
                .arg(&zp)
                .arg(&ep)
                .arg(&bi)
                .arg(&ni)
                .arg(&di)
                .launch(cfg)?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn extract_ego_concat_bwd_f32<
        DE: DevicePtr<f32>,
        DH: DevicePtrMut<f32>,
        DZ: DevicePtrMut<f32>,
    >(
        &self,
        env: &CudaEnv,
        dh_ego: &DE,
        dh_out: &mut DH,
        dz_t: &mut DZ,
        b: usize,
        n: usize,
        d: usize,
    ) -> Result<()> {
        if b == 0 {
            return Ok(());
        }
        let cfg = LaunchConfig {
            grid_dim: (b as u32, 1, 1),
            block_dim: (d as u32, 1, 1),
            shared_mem_bytes: 0,
        };
        let (bi, ni, di) = (b as i32, n as i32, d as i32);
        let (dep, _gde) = dh_ego.device_ptr(&env.stream);
        let (dhp, _gdh) = dh_out.device_ptr_mut(&env.stream);
        let (dzp, _gdz) = dz_t.device_ptr_mut(&env.stream);
        unsafe {
            env.stream
                .launch_builder(&self.extract_ego_concat_bwd_f32)
                .arg(&dep)
                .arg(&dhp)
                .arg(&dzp)
                .arg(&bi)
                .arg(&ni)
                .arg(&di)
                .launch(cfg)?;
        }
        Ok(())
    }

    pub fn silu_fwd_f32<X: DevicePtr<f32>, Y: DevicePtrMut<f32>>(
        &self,
        env: &CudaEnv,
        x: &X,
        y: &mut Y,
        n: usize,
    ) -> Result<()> {
        if n == 0 {
            return Ok(());
        }
        let cfg = LaunchConfig {
            grid_dim: (grid_1d(n, 256), 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let ni = n as i32;
        let (xp, _gx) = x.device_ptr(&env.stream);
        let (yp, _gy) = y.device_ptr_mut(&env.stream);
        unsafe {
            env.stream
                .launch_builder(&self.silu_fwd_f32)
                .arg(&xp)
                .arg(&yp)
                .arg(&ni)
                .launch(cfg)?;
        }
        Ok(())
    }

    pub fn silu_bwd_f32<DY: DevicePtr<f32>, X: DevicePtr<f32>, DX: DevicePtrMut<f32>>(
        &self,
        env: &CudaEnv,
        dy: &DY,
        x: &X,
        dx: &mut DX,
        n: usize,
    ) -> Result<()> {
        if n == 0 {
            return Ok(());
        }
        let cfg = LaunchConfig {
            grid_dim: (grid_1d(n, 256), 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let ni = n as i32;
        let (dyp, _gdy) = dy.device_ptr(&env.stream);
        let (xp, _gx) = x.device_ptr(&env.stream);
        let (dxp, _gdx) = dx.device_ptr_mut(&env.stream);
        unsafe {
            env.stream
                .launch_builder(&self.silu_bwd_f32)
                .arg(&dyp)
                .arg(&xp)
                .arg(&dxp)
                .arg(&ni)
                .launch(cfg)?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn hl_gauss_critic_fwd_bwd<L: DevicePtr<f32>, EV: DevicePtrMut<f32>>(
        &self,
        env: &CudaEnv,
        logits: &L,
        target_vals: Option<&CudaSlice<f32>>,
        expected_val: &mut EV,
        d_logits: Option<&mut CudaSlice<f32>>,
        loss_out: Option<&mut CudaSlice<f32>>,
        b: usize,
        num_bins: usize,
        v_min: f32,
        v_max: f32,
        sigma: f32,
        loss_scale: f32,
    ) -> Result<()> {
        if b == 0 {
            return Ok(());
        }
        let cfg = LaunchConfig {
            grid_dim: (grid_1d(b, 128), 1, 1),
            block_dim: (128, 1, 1),
            shared_mem_bytes: 0,
        };
        let (bi, nbi) = (b as i32, num_bins as i32);
        let (lp, _gl) = logits.device_ptr(&env.stream);
        let tg = target_vals.map(|t| t.device_ptr(&env.stream));
        let tp: u64 = tg.as_ref().map(|(p, _)| *p).unwrap_or(0);
        let (evp, _gev) = expected_val.device_ptr_mut(&env.stream);
        let dlg = d_logits.map(|d| d.device_ptr_mut(&env.stream));
        let dlp: u64 = dlg.as_ref().map(|(p, _)| *p).unwrap_or(0);
        let lg = loss_out.map(|l| l.device_ptr_mut(&env.stream));
        let lop: u64 = lg.as_ref().map(|(p, _)| *p).unwrap_or(0);
        unsafe {
            env.stream
                .launch_builder(&self.hl_gauss_critic_fwd_bwd)
                .arg(&lp)
                .arg(&tp)
                .arg(&evp)
                .arg(&dlp)
                .arg(&lop)
                .arg(&bi)
                .arg(&nbi)
                .arg(&v_min)
                .arg(&v_max)
                .arg(&sigma)
                .arg(&loss_scale)
                .launch(cfg)?;
        }
        Ok(())
    }

    pub fn zero_f32<X: DevicePtrMut<f32>>(&self, env: &CudaEnv, x: &mut X, n: usize) -> Result<()> {
        if n == 0 {
            return Ok(());
        }
        let cfg = LaunchConfig {
            grid_dim: (grid_1d(n, 256), 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let ni = n as i32;
        let (xp, _gx) = x.device_ptr_mut(&env.stream);
        unsafe {
            env.stream
                .launch_builder(&self.zero_f32)
                .arg(&xp)
                .arg(&ni)
                .launch(cfg)?;
        }
        Ok(())
    }

    pub fn add_inplace_f32<D: DevicePtrMut<f32>, S: DevicePtr<f32>>(
        &self,
        env: &CudaEnv,
        dst: &mut D,
        src: &S,
        scale: f32,
        n: usize,
    ) -> Result<()> {
        if n == 0 {
            return Ok(());
        }
        let cfg = LaunchConfig {
            grid_dim: (grid_1d(n, 256), 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let ni = n as i32;
        let (dp, _gd) = dst.device_ptr_mut(&env.stream);
        let (sp, _gs) = src.device_ptr(&env.stream);
        unsafe {
            env.stream
                .launch_builder(&self.add_inplace_f32)
                .arg(&dp)
                .arg(&sp)
                .arg(&scale)
                .arg(&ni)
                .launch(cfg)?;
        }
        Ok(())
    }

    pub fn scale_inplace_f32<X: DevicePtrMut<f32>>(
        &self,
        env: &CudaEnv,
        x: &mut X,
        scale: f32,
        n: usize,
    ) -> Result<()> {
        if n == 0 {
            return Ok(());
        }
        let cfg = LaunchConfig {
            grid_dim: (grid_1d(n, 256), 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let ni = n as i32;
        let (xp, _gx) = x.device_ptr_mut(&env.stream);
        unsafe {
            env.stream
                .launch_builder(&self.scale_inplace_f32)
                .arg(&xp)
                .arg(&scale)
                .arg(&ni)
                .launch(cfg)?;
        }
        Ok(())
    }

    /// Deterministic global L2 norm of an FP32 device buffer (two-stage block reduce + host sum).
    pub fn l2_norm_f32<X: DevicePtr<f32>>(
        &self,
        env: &CudaEnv,
        x: &X,
        n: usize,
    ) -> Result<f32> {
        if n == 0 {
            return Ok(0.0);
        }
        let block = 256u32;
        let blocks = grid_1d(n, block);
        let mut partial = env.alloc_f32(blocks as usize)?;
        let cfg = LaunchConfig {
            grid_dim: (blocks, 1, 1),
            block_dim: (block, 1, 1),
            shared_mem_bytes: block * 4,
        };
        let ni = n as i32;
        {
            let (xp, _gx) = x.device_ptr(&env.stream);
            let (pp, _gp) = partial.device_ptr_mut(&env.stream);
            unsafe {
                env.stream
                    .launch_builder(&self.l2_sq_block_reduce_f32)
                    .arg(&xp)
                    .arg(&pp)
                    .arg(&ni)
                    .launch(cfg)?;
            }
        }
        let host = env.stream.clone_dtoh(&partial)?;
        let sum_sq: f64 = host.iter().map(|&v| v as f64).sum();
        Ok(sum_sq.sqrt() as f32)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn shrink_perturb_f32<
        W: DevicePtrMut<f32>,
        WB: DevicePtrMut<bf16>,
        N: DevicePtr<f32>,
    >(
        &self,
        env: &CudaEnv,
        w_f32: &mut W,
        w_bf16: &mut WB,
        init_noise: &N,
        alpha: f32,
        beta: f32,
        n: usize,
    ) -> Result<()> {
        if n == 0 {
            return Ok(());
        }
        let cfg = LaunchConfig {
            grid_dim: (grid_1d(n, 256), 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let ni = n as i32;
        let (wp, _gw) = w_f32.device_ptr_mut(&env.stream);
        let (wbp, _gwb) = w_bf16.device_ptr_mut(&env.stream);
        let (np, _gn) = init_noise.device_ptr(&env.stream);
        unsafe {
            env.stream
                .launch_builder(&self.shrink_perturb_f32)
                .arg(&wp)
                .arg(&wbp)
                .arg(&np)
                .arg(&alpha)
                .arg(&beta)
                .arg(&ni)
                .launch(cfg)?;
        }
        Ok(())
    }

    pub fn extract_ego_only_f32<H: DevicePtr<f32>, E: DevicePtrMut<f32>>(
        &self,
        env: &CudaEnv,
        h: &H,
        ego_out: &mut E,
        b: usize,
        n: usize,
        d: usize,
    ) -> Result<()> {
        if b == 0 {
            return Ok(());
        }
        let cfg = LaunchConfig {
            grid_dim: (b as u32, 1, 1),
            block_dim: (d as u32, 1, 1),
            shared_mem_bytes: 0,
        };
        let (bi, ni, di) = (b as i32, n as i32, d as i32);
        let (hp, _gh) = h.device_ptr(&env.stream);
        let (ep, _ge) = ego_out.device_ptr_mut(&env.stream);
        unsafe {
            env.stream
                .launch_builder(&self.extract_ego_only_f32)
                .arg(&hp)
                .arg(&ep)
                .arg(&bi)
                .arg(&ni)
                .arg(&di)
                .launch(cfg)?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn concat_wm_in_f32<E: DevicePtr<f32>, A: DevicePtr<f32>, O: DevicePtrMut<f32>>(
        &self,
        env: &CudaEnv,
        h_ego: &E,
        act_dt: &A,
        wm_in: &mut O,
        b: usize,
        ego_dim: usize,
        aux_dim: usize,
    ) -> Result<()> {
        if b == 0 {
            return Ok(());
        }
        let cfg = LaunchConfig {
            grid_dim: (b as u32, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let (bi, ei, ai) = (b as i32, ego_dim as i32, aux_dim as i32);
        let (ep, _ge) = h_ego.device_ptr(&env.stream);
        let (ap, _ga) = act_dt.device_ptr(&env.stream);
        let (op, _go) = wm_in.device_ptr_mut(&env.stream);
        unsafe {
            env.stream
                .launch_builder(&self.concat_wm_in_f32)
                .arg(&ep)
                .arg(&ap)
                .arg(&op)
                .arg(&bi)
                .arg(&ei)
                .arg(&ai)
                .launch(cfg)?;
        }
        Ok(())
    }

    pub fn slice_dwm_in_to_dego_f32<DW: DevicePtr<f32>, DE: DevicePtrMut<f32>>(
        &self,
        env: &CudaEnv,
        dwm_in: &DW,
        dh_ego: &mut DE,
        b: usize,
        ego_dim: usize,
        aux_dim: usize,
    ) -> Result<()> {
        if b == 0 {
            return Ok(());
        }
        let cfg = LaunchConfig {
            grid_dim: (b as u32, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let (bi, ei, ai) = (b as i32, ego_dim as i32, aux_dim as i32);
        let (dwp, _gdw) = dwm_in.device_ptr(&env.stream);
        let (dep, _gde) = dh_ego.device_ptr_mut(&env.stream);
        unsafe {
            env.stream
                .launch_builder(&self.slice_dwm_in_to_dego_f32)
                .arg(&dwp)
                .arg(&dep)
                .arg(&bi)
                .arg(&ei)
                .arg(&ai)
                .launch(cfg)?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn fused_rmsnorm_mask_to_bf16<
        X: DevicePtr<f32>,
        W: DevicePtr<f32>,
        M: DevicePtr<u32>,
        Y: DevicePtrMut<bf16>,
    >(
        &self,
        env: &CudaEnv,
        x: &X,
        w: &W,
        valid_mask: &M,
        y_bf16: &mut Y,
        rows: usize,
        eps: f32,
    ) -> Result<()> {
        if rows == 0 {
            return Ok(());
        }
        let cfg = LaunchConfig {
            grid_dim: (rows as u32, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let ri = rows as i32;
        let (xp, _gx) = x.device_ptr(&env.stream);
        let (wp, _gw) = w.device_ptr(&env.stream);
        let (mp, _gm) = valid_mask.device_ptr(&env.stream);
        let (yp, _gy) = y_bf16.device_ptr_mut(&env.stream);
        unsafe {
            env.stream
                .launch_builder(&self.fused_rmsnorm_mask_to_bf16)
                .arg(&xp)
                .arg(&wp)
                .arg(&mp)
                .arg(&yp)
                .arg(&ri)
                .arg(&eps)
                .launch(cfg)?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn fused_attn_post_to_ffn_in<
        XR: DevicePtr<f32>,
        RO: DevicePtr<f32>,
        W1: DevicePtr<f32>,
        W2: DevicePtr<f32>,
        M: DevicePtr<u32>,
        HM: DevicePtrMut<f32>,
        FI: DevicePtrMut<bf16>,
    >(
        &self,
        env: &CudaEnv,
        x_resid: &XR,
        raw_attn_o: &RO,
        wn_post: &W1,
        wn_ffn_in: &W2,
        valid_mask: &M,
        h_mid_out: &mut HM,
        ffn_in_bf16: &mut FI,
        rows: usize,
        resid_scale: f32,
        eps: f32,
    ) -> Result<()> {
        if rows == 0 {
            return Ok(());
        }
        let cfg = LaunchConfig {
            grid_dim: (rows as u32, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let ri = rows as i32;
        let (xrp, _gxr) = x_resid.device_ptr(&env.stream);
        let (rop, _gro) = raw_attn_o.device_ptr(&env.stream);
        let (w1p, _gw1) = wn_post.device_ptr(&env.stream);
        let (w2p, _gw2) = wn_ffn_in.device_ptr(&env.stream);
        let (mp, _gm) = valid_mask.device_ptr(&env.stream);
        let (hmp, _ghm) = h_mid_out.device_ptr_mut(&env.stream);
        let (fip, _gfi) = ffn_in_bf16.device_ptr_mut(&env.stream);
        unsafe {
            env.stream
                .launch_builder(&self.fused_attn_post_to_ffn_in)
                .arg(&xrp)
                .arg(&rop)
                .arg(&w1p)
                .arg(&w2p)
                .arg(&mp)
                .arg(&hmp)
                .arg(&fip)
                .arg(&ri)
                .arg(&resid_scale)
                .arg(&eps)
                .launch(cfg)?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn fused_rmsnorm_resid_mask_f32<
        XR: DevicePtr<f32>,
        RO: DevicePtr<f32>,
        W: DevicePtr<f32>,
        M: DevicePtr<u32>,
        HO: DevicePtrMut<f32>,
    >(
        &self,
        env: &CudaEnv,
        x_resid: &XR,
        raw_out: &RO,
        wn_post: &W,
        valid_mask: &M,
        h_out: &mut HO,
        rows: usize,
        resid_scale: f32,
        eps: f32,
    ) -> Result<()> {
        if rows == 0 {
            return Ok(());
        }
        let cfg = LaunchConfig {
            grid_dim: (rows as u32, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let ri = rows as i32;
        let (xrp, _gxr) = x_resid.device_ptr(&env.stream);
        let (rop, _gro) = raw_out.device_ptr(&env.stream);
        let (wp, _gw) = wn_post.device_ptr(&env.stream);
        let (mp, _gm) = valid_mask.device_ptr(&env.stream);
        let (hop, _gho) = h_out.device_ptr_mut(&env.stream);
        unsafe {
            env.stream
                .launch_builder(&self.fused_rmsnorm_resid_mask_f32)
                .arg(&xrp)
                .arg(&rop)
                .arg(&wp)
                .arg(&mp)
                .arg(&hop)
                .arg(&ri)
                .arg(&resid_scale)
                .arg(&eps)
                .launch(cfg)?;
        }
        Ok(())
    }
}
