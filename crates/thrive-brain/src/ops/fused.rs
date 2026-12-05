//! Fused BF16/FP32 inference kernels (`RMSNorm` + mask, attention post-processing -> FFN input).

use anyhow::Result;
use cudarc::driver::{DevicePtr, DevicePtrMut, LaunchConfig, PushKernelArg};
use half::bf16;
use thrive_cuda::CudaEnv;

use super::{BrainOps, grid_1d};

impl BrainOps {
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

    #[allow(clippy::too_many_arguments)]
    pub fn fused_rmsnorm_mask_to_bf16_train<
        X: DevicePtr<f32>,
        W: DevicePtr<f32>,
        M: DevicePtr<u32>,
        Y: DevicePtrMut<bf16>,
        R: DevicePtrMut<f32>,
    >(
        &self,
        env: &CudaEnv,
        x: &X,
        w: &W,
        valid_mask: &M,
        y_bf16: &mut Y,
        inv_rms_out: &mut R,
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
        let (rp, _gr) = inv_rms_out.device_ptr_mut(&env.stream);
        unsafe {
            env.stream
                .launch_builder(&self.fused_rmsnorm_mask_to_bf16_train)
                .arg(&xp)
                .arg(&wp)
                .arg(&mp)
                .arg(&yp)
                .arg(&rp)
                .arg(&ri)
                .arg(&eps)
                .launch(cfg)?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn fused_attn_post_to_ffn_in_train<
        XR: DevicePtr<f32>,
        RO: DevicePtr<f32>,
        W1: DevicePtr<f32>,
        W2: DevicePtr<f32>,
        M: DevicePtr<u32>,
        HM: DevicePtrMut<f32>,
        FI: DevicePtrMut<bf16>,
        R1: DevicePtrMut<f32>,
        R2: DevicePtrMut<f32>,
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
        inv_rms1_out: &mut R1,
        inv_rms2_out: &mut R2,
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
        let (r1p, _gr1) = inv_rms1_out.device_ptr_mut(&env.stream);
        let (r2p, _gr2) = inv_rms2_out.device_ptr_mut(&env.stream);
        unsafe {
            env.stream
                .launch_builder(&self.fused_attn_post_to_ffn_in_train)
                .arg(&xrp)
                .arg(&rop)
                .arg(&w1p)
                .arg(&w2p)
                .arg(&mp)
                .arg(&hmp)
                .arg(&fip)
                .arg(&r1p)
                .arg(&r2p)
                .arg(&ri)
                .arg(&resid_scale)
                .arg(&eps)
                .launch(cfg)?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn fused_rmsnorm_resid_mask_train<
        XR: DevicePtr<f32>,
        RO: DevicePtr<f32>,
        W: DevicePtr<f32>,
        M: DevicePtr<u32>,
        HO: DevicePtrMut<f32>,
        R: DevicePtrMut<f32>,
    >(
        &self,
        env: &CudaEnv,
        x_resid: &XR,
        raw_out: &RO,
        wn_post: &W,
        valid_mask: &M,
        h_out: &mut HO,
        inv_rms_out: &mut R,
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
        let (rp, _gr) = inv_rms_out.device_ptr_mut(&env.stream);
        unsafe {
            env.stream
                .launch_builder(&self.fused_rmsnorm_resid_mask_train)
                .arg(&xrp)
                .arg(&rop)
                .arg(&wp)
                .arg(&mp)
                .arg(&hop)
                .arg(&rp)
                .arg(&ri)
                .arg(&resid_scale)
                .arg(&eps)
                .launch(cfg)?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn fused_add_resid_mask_f32<
        A: DevicePtr<f32>,
        B: DevicePtr<f32>,
        M: DevicePtr<u32>,
        O: DevicePtrMut<f32>,
    >(
        &self,
        env: &CudaEnv,
        a: &A,
        b: &B,
        valid_mask: &M,
        out: &mut O,
        total_tokens: usize,
        d: usize,
    ) -> Result<()> {
        let total = total_tokens * d;
        if total == 0 {
            return Ok(());
        }
        let block = 256u32;
        let cfg = LaunchConfig {
            grid_dim: (grid_1d(total, block), 1, 1),
            block_dim: (block, 1, 1),
            shared_mem_bytes: 0,
        };
        let ti = total_tokens as i32;
        let di = d as i32;
        let (ap, _ga) = a.device_ptr(&env.stream);
        let (bp, _gb) = b.device_ptr(&env.stream);
        let (mp, _gm) = valid_mask.device_ptr(&env.stream);
        let (op, _go) = out.device_ptr_mut(&env.stream);
        unsafe {
            env.stream
                .launch_builder(&self.fused_add_resid_mask_f32)
                .arg(&ap)
                .arg(&bp)
                .arg(&mp)
                .arg(&op)
                .arg(&ti)
                .arg(&di)
                .launch(cfg)?;
        }
        Ok(())
    }

    /// BF16 residual input -> masked RMSNorm -> BF16, with FP32 statistics.
    pub fn fused_rmsnorm_mask_bf16_train<
        X: DevicePtr<bf16>,
        W: DevicePtr<f32>,
        M: DevicePtr<u32>,
        Y: DevicePtrMut<bf16>,
        R: DevicePtrMut<f32>,
    >(
        &self,
        env: &CudaEnv,
        x: &X,
        w: &W,
        valid_mask: &M,
        y_bf16: &mut Y,
        inv_rms_out: &mut R,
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
        let (rp, _gr) = inv_rms_out.device_ptr_mut(&env.stream);
        unsafe {
            env.stream
                .launch_builder(&self.fused_rmsnorm_mask_bf16_train)
                .arg(&xp)
                .arg(&wp)
                .arg(&mp)
                .arg(&yp)
                .arg(&rp)
                .arg(&ri)
                .arg(&eps)
                .launch(cfg)?;
        }
        Ok(())
    }

    /// One launch for post-attention norm, BF16 residual update, mask and pre-FFN norm.
    #[allow(clippy::too_many_arguments)]
    pub fn fused_attn_post_to_ffn_in_bf16_train<
        XR: DevicePtr<bf16>,
        RO: DevicePtr<bf16>,
        W1: DevicePtr<f32>,
        W2: DevicePtr<f32>,
        M: DevicePtr<u32>,
        HM: DevicePtrMut<bf16>,
        FI: DevicePtrMut<bf16>,
        R1: DevicePtrMut<f32>,
        R2: DevicePtrMut<f32>,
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
        inv_rms1_out: &mut R1,
        inv_rms2_out: &mut R2,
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
        let (r1p, _gr1) = inv_rms1_out.device_ptr_mut(&env.stream);
        let (r2p, _gr2) = inv_rms2_out.device_ptr_mut(&env.stream);
        unsafe {
            env.stream
                .launch_builder(&self.fused_attn_post_to_ffn_in_bf16_train)
                .arg(&xrp)
                .arg(&rop)
                .arg(&w1p)
                .arg(&w2p)
                .arg(&mp)
                .arg(&hmp)
                .arg(&fip)
                .arg(&r1p)
                .arg(&r2p)
                .arg(&ri)
                .arg(&resid_scale)
                .arg(&eps)
                .launch(cfg)?;
        }
        Ok(())
    }

    /// Post-FFN norm + residual + mask, retaining a BF16 stream for the next block.
    #[allow(clippy::too_many_arguments)]
    pub fn fused_rmsnorm_resid_mask_bf16_train<
        XR: DevicePtr<bf16>,
        RO: DevicePtr<bf16>,
        W: DevicePtr<f32>,
        M: DevicePtr<u32>,
        HO: DevicePtrMut<bf16>,
        R: DevicePtrMut<f32>,
    >(
        &self,
        env: &CudaEnv,
        x_resid: &XR,
        raw_out: &RO,
        wn_post: &W,
        valid_mask: &M,
        h_out: &mut HO,
        inv_rms_out: &mut R,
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
        let (rp, _gr) = inv_rms_out.device_ptr_mut(&env.stream);
        unsafe {
            env.stream
                .launch_builder(&self.fused_rmsnorm_resid_mask_bf16_train)
                .arg(&xrp)
                .arg(&rop)
                .arg(&wp)
                .arg(&mp)
                .arg(&hop)
                .arg(&rp)
                .arg(&ri)
                .arg(&resid_scale)
                .arg(&eps)
                .launch(cfg)?;
        }
        Ok(())
    }

    /// Post-FFN norm + residual + mask, converting back to the FP32 outer recurrent stream.
    #[allow(clippy::too_many_arguments)]
    pub fn fused_rmsnorm_resid_mask_bf16_to_f32_train<
        XR: DevicePtr<bf16>,
        RO: DevicePtr<bf16>,
        W: DevicePtr<f32>,
        M: DevicePtr<u32>,
        HO: DevicePtrMut<f32>,
        R: DevicePtrMut<f32>,
    >(
        &self,
        env: &CudaEnv,
        x_resid: &XR,
        raw_out: &RO,
        wn_post: &W,
        valid_mask: &M,
        h_out: &mut HO,
        inv_rms_out: &mut R,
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
        let (rp, _gr) = inv_rms_out.device_ptr_mut(&env.stream);
        unsafe {
            env.stream
                .launch_builder(&self.fused_rmsnorm_resid_mask_bf16_to_f32_train)
                .arg(&xrp)
                .arg(&rop)
                .arg(&wp)
                .arg(&mp)
                .arg(&hop)
                .arg(&rp)
                .arg(&ri)
                .arg(&resid_scale)
                .arg(&eps)
                .launch(cfg)?;
        }
        Ok(())
    }
}
