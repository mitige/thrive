//! Entity encoder (`x_in -> d_model` + type embedding) and per-entity-type `RMSNorm` kernels.

use anyhow::Result;
use cudarc::driver::{DevicePtr, DevicePtrMut, LaunchConfig, PushKernelArg};
use thrive_cuda::CudaEnv;

use super::{BrainOps, next_pow2_capped};

impl BrainOps {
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
}
