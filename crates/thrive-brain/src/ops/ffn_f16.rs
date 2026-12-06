//! Safe wrappers for SM 8.6 full-rate `FP16`-accum (`CUBLAS_COMPUTE_16F`, 51.2 TFLOPS) FFN kernels
//! and zero-sync GPU exact power-of-two dynamic gradient scaling.

use anyhow::Result;
use cudarc::driver::{CudaSlice, DevicePtr, DevicePtrMut, LaunchConfig, PushKernelArg};
use half::{bf16, f16};
use thrive_cuda::CudaEnv;

use super::{BrainOps, COMPACT_BWD_RPB, grid_1d};

impl BrainOps {
    pub fn f32_to_f16_sat_vec<S: DevicePtr<f32>, D: DevicePtrMut<f16>>(
        &self,
        env: &CudaEnv,
        src: &S,
        dst: &mut D,
        n: usize,
    ) -> Result<()> {
        if n == 0 {
            return Ok(());
        }
        let ni = n as i32;
        let (sp, _gs) = src.device_ptr(&env.stream);
        let (dp, _gd) = dst.device_ptr_mut(&env.stream);
        unsafe {
            env.stream
                .launch_builder(&self.f32_to_f16_sat_vec)
                .arg(&sp)
                .arg(&dp)
                .arg(&ni)
                .launch(LaunchConfig {
                    grid_dim: (grid_1d(n.div_ceil(4), 256), 1, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                })?;
        }
        Ok(())
    }

    /// Compute exact IEEE-754 power-of-two `(scale, 1/scale)` into `scale_pair[0..2]` on GPU
    /// (zero host synchronization) so that `max(|x * dy_scale|) * inv_scale` lies in `[0.125, 0.25)`.
    pub fn compute_pow2_scale_f32<
        X: DevicePtr<f32>,
        BM: DevicePtr<f32> + DevicePtrMut<f32>,
        SP: DevicePtrMut<f32>,
    >(
        &self,
        env: &CudaEnv,
        x: &X,
        block_max_scratch: &mut BM,
        scale_pair: &mut SP,
        n: usize,
        dy_scale: f32,
    ) -> Result<()> {
        let n_blocks = n.div_ceil(1024).clamp(1, 128);
        let (ni, nbi) = (n as i32, n_blocks as i32);
        {
            let (xp, _gx) = x.device_ptr(&env.stream);
            let (bmp, _gbm) = block_max_scratch.device_ptr_mut(&env.stream);
            unsafe {
                env.stream
                    .launch_builder(&self.max_abs_f32_stage1)
                    .arg(&xp)
                    .arg(&bmp)
                    .arg(&ni)
                    .launch(LaunchConfig {
                        grid_dim: (n_blocks as u32, 1, 1),
                        block_dim: (256, 1, 1),
                        shared_mem_bytes: 0,
                    })?;
            }
        }
        let (bmp, _gbm) = block_max_scratch.device_ptr(&env.stream);
        let (spp, _gsp) = scale_pair.device_ptr_mut(&env.stream);
        unsafe {
            env.stream
                .launch_builder(&self.pow2_scale_stage2)
                .arg(&bmp)
                .arg(&spp)
                .arg(&nbi)
                .arg(&dy_scale)
                .launch(LaunchConfig {
                    grid_dim: (1, 1, 1),
                    block_dim: (128, 1, 1),
                    shared_mem_bytes: 0,
                })?;
        }
        Ok(())
    }

    pub fn swiglu_fwd_paired_f16<UV: DevicePtr<f16>, Y: DevicePtrMut<f16>>(
        &self,
        env: &CudaEnv,
        uv: &UV,
        y: &mut Y,
        rows: usize,
        d_ff: usize,
    ) -> Result<()> {
        if rows == 0 || d_ff == 0 {
            return Ok(());
        }
        debug_assert_eq!(d_ff % 2, 0, "swiglu_fwd_paired_f16 requires even d_ff");
        let (ri, di) = (rows as i32, d_ff as i32);
        let (uvp, _guv) = uv.device_ptr(&env.stream);
        let (yp, _gy) = y.device_ptr_mut(&env.stream);
        unsafe {
            env.stream
                .launch_builder(&self.swiglu_fwd_paired_f16)
                .arg(&uvp)
                .arg(&yp)
                .arg(&ri)
                .arg(&di)
                .launch(LaunchConfig {
                    grid_dim: (grid_1d(d_ff / 2, 256), rows.min(65535) as u32, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                })?;
        }
        Ok(())
    }

    pub fn swiglu_bwd_paired_f16<
        DY: DevicePtr<f16>,
        UV: DevicePtr<f16>,
        DUV: DevicePtrMut<f16>,
    >(
        &self,
        env: &CudaEnv,
        dy: &DY,
        uv: &UV,
        duv: &mut DUV,
        rows: usize,
        d_ff: usize,
    ) -> Result<()> {
        if rows == 0 || d_ff == 0 {
            return Ok(());
        }
        debug_assert_eq!(d_ff % 2, 0, "swiglu_bwd_paired_f16 requires even d_ff");
        let (ri, di) = (rows as i32, d_ff as i32);
        let (dyp, _gdy) = dy.device_ptr(&env.stream);
        let (uvp, _guv) = uv.device_ptr(&env.stream);
        let (duvp, _gduv) = duv.device_ptr_mut(&env.stream);
        unsafe {
            env.stream
                .launch_builder(&self.swiglu_bwd_paired_f16)
                .arg(&dyp)
                .arg(&uvp)
                .arg(&duvp)
                .arg(&ri)
                .arg(&di)
                .launch(LaunchConfig {
                    grid_dim: (grid_1d(d_ff / 2, 256), rows.min(65535) as u32, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                })?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn fused_post_to_next_in_compact_f32_to_f16<
        XR: DevicePtr<f32>,
        RO: DevicePtr<f32>,
        W1: DevicePtr<f32>,
        W2: DevicePtr<f32>,
        HO: DevicePtrMut<f32>,
        NF: DevicePtrMut<f16>,
    >(
        &self,
        env: &CudaEnv,
        x_resid: &XR,
        raw_out: &RO,
        wn1: &W1,
        wn2: &W2,
        h_out: &mut HO,
        next_f16: &mut NF,
        ir1_out: Option<&mut CudaSlice<f32>>,
        ir2_out: Option<&mut CudaSlice<f32>>,
        n_valid: usize,
        rows_pad: usize,
        resid_scale: f32,
        eps: f32,
    ) -> Result<()> {
        if rows_pad == 0 {
            return Ok(());
        }
        let (nvi, rpi) = (n_valid as i32, rows_pad as i32);
        let (xrp, _gxr) = x_resid.device_ptr(&env.stream);
        let (rop, _gro) = raw_out.device_ptr(&env.stream);
        let (w1p, _gw1) = wn1.device_ptr(&env.stream);
        let (w2p, _gw2) = wn2.device_ptr(&env.stream);
        let (hop, _gho) = h_out.device_ptr_mut(&env.stream);
        let (nfp, _gnf) = next_f16.device_ptr_mut(&env.stream);
        let ir1_g = ir1_out.map(|s| s.device_ptr_mut(&env.stream));
        let ir2_g = ir2_out.map(|s| s.device_ptr_mut(&env.stream));
        let ir1p: u64 = ir1_g.as_ref().map(|(p, _)| *p).unwrap_or(0);
        let ir2p: u64 = ir2_g.as_ref().map(|(p, _)| *p).unwrap_or(0);
        unsafe {
            env.stream
                .launch_builder(&self.fused_post_to_next_in_compact_f32_to_f16)
                .arg(&xrp).arg(&rop).arg(&w1p).arg(&w2p)
                .arg(&hop).arg(&nfp).arg(&ir1p).arg(&ir2p)
                .arg(&nvi).arg(&rpi).arg(&resid_scale).arg(&eps)
                .launch(LaunchConfig {
                    grid_dim: (rows_pad as u32, 1, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                })?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn fused_post_to_next_in_compact_bf16_to_f16<
        XR: DevicePtr<f32>,
        RO: DevicePtr<bf16>,
        W1: DevicePtr<f32>,
        W2: DevicePtr<f32>,
        HO: DevicePtrMut<f32>,
        NF: DevicePtrMut<f16>,
    >(
        &self,
        env: &CudaEnv,
        x_resid: &XR,
        raw_out_bf: &RO,
        wn1: &W1,
        wn2: &W2,
        h_out: &mut HO,
        next_f16: &mut NF,
        ir1_out: Option<&mut CudaSlice<f32>>,
        ir2_out: Option<&mut CudaSlice<f32>>,
        n_valid: usize,
        rows_pad: usize,
        resid_scale: f32,
        eps: f32,
    ) -> Result<()> {
        if rows_pad == 0 {
            return Ok(());
        }
        let (nvi, rpi) = (n_valid as i32, rows_pad as i32);
        let (xrp, _gxr) = x_resid.device_ptr(&env.stream);
        let (rop, _gro) = raw_out_bf.device_ptr(&env.stream);
        let (w1p, _gw1) = wn1.device_ptr(&env.stream);
        let (w2p, _gw2) = wn2.device_ptr(&env.stream);
        let (hop, _gho) = h_out.device_ptr_mut(&env.stream);
        let (nfp, _gnf) = next_f16.device_ptr_mut(&env.stream);
        let ir1_g = ir1_out.map(|s| s.device_ptr_mut(&env.stream));
        let ir2_g = ir2_out.map(|s| s.device_ptr_mut(&env.stream));
        let ir1p: u64 = ir1_g.as_ref().map(|(p, _)| *p).unwrap_or(0);
        let ir2p: u64 = ir2_g.as_ref().map(|(p, _)| *p).unwrap_or(0);
        unsafe {
            env.stream
                .launch_builder(&self.fused_post_to_next_in_compact_bf16_to_f16)
                .arg(&xrp).arg(&rop).arg(&w1p).arg(&w2p)
                .arg(&hop).arg(&nfp).arg(&ir1p).arg(&ir2p)
                .arg(&nvi).arg(&rpi).arg(&resid_scale).arg(&eps)
                .launch(LaunchConfig {
                    grid_dim: (rows_pad as u32, 1, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                })?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn fused_post_to_next_in_compact_f16_raw<
        XR: DevicePtr<f32>,
        RO: DevicePtr<f16>,
        W1: DevicePtr<f32>,
        W2: DevicePtr<f32>,
        HO: DevicePtrMut<f32>,
        NB: DevicePtrMut<bf16>,
    >(
        &self,
        env: &CudaEnv,
        x_resid: &XR,
        raw_out_f16: &RO,
        wn1: &W1,
        wn2: &W2,
        h_out: &mut HO,
        next_bf: &mut NB,
        ir1_out: Option<&mut CudaSlice<f32>>,
        ir2_out: Option<&mut CudaSlice<f32>>,
        n_valid: usize,
        rows_pad: usize,
        resid_scale: f32,
        eps: f32,
    ) -> Result<()> {
        if rows_pad == 0 {
            return Ok(());
        }
        let (nvi, rpi) = (n_valid as i32, rows_pad as i32);
        let (xrp, _gxr) = x_resid.device_ptr(&env.stream);
        let (rop, _gro) = raw_out_f16.device_ptr(&env.stream);
        let (w1p, _gw1) = wn1.device_ptr(&env.stream);
        let (w2p, _gw2) = wn2.device_ptr(&env.stream);
        let (hop, _gho) = h_out.device_ptr_mut(&env.stream);
        let (nbp, _gnb) = next_bf.device_ptr_mut(&env.stream);
        let ir1_g = ir1_out.map(|s| s.device_ptr_mut(&env.stream));
        let ir2_g = ir2_out.map(|s| s.device_ptr_mut(&env.stream));
        let ir1p: u64 = ir1_g.as_ref().map(|(p, _)| *p).unwrap_or(0);
        let ir2p: u64 = ir2_g.as_ref().map(|(p, _)| *p).unwrap_or(0);
        unsafe {
            env.stream
                .launch_builder(&self.fused_post_to_next_in_compact_f16_raw)
                .arg(&xrp).arg(&rop).arg(&w1p).arg(&w2p)
                .arg(&hop).arg(&nbp).arg(&ir1p).arg(&ir2p)
                .arg(&nvi).arg(&rpi).arg(&resid_scale).arg(&eps)
                .launch(LaunchConfig {
                    grid_dim: (rows_pad as u32, 1, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                })?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn fused_rmsnorm_resid_compact_f16_raw<
        XR: DevicePtr<f32>,
        RO: DevicePtr<f16>,
        W: DevicePtr<f32>,
        HO: DevicePtrMut<f32>,
    >(
        &self,
        env: &CudaEnv,
        x_resid: &XR,
        raw_out_f16: &RO,
        wn: &W,
        h_out: &mut HO,
        ir_out: Option<&mut CudaSlice<f32>>,
        n_valid: usize,
        resid_scale: f32,
        eps: f32,
    ) -> Result<()> {
        if n_valid == 0 {
            return Ok(());
        }
        let nvi = n_valid as i32;
        let (xrp, _gxr) = x_resid.device_ptr(&env.stream);
        let (rop, _gro) = raw_out_f16.device_ptr(&env.stream);
        let (wp, _gw) = wn.device_ptr(&env.stream);
        let (hop, _gho) = h_out.device_ptr_mut(&env.stream);
        let ir_g = ir_out.map(|s| s.device_ptr_mut(&env.stream));
        let irp: u64 = ir_g.as_ref().map(|(p, _)| *p).unwrap_or(0);
        unsafe {
            env.stream
                .launch_builder(&self.fused_rmsnorm_resid_compact_f16_raw)
                .arg(&xrp).arg(&rop).arg(&wp).arg(&hop).arg(&irp)
                .arg(&nvi).arg(&resid_scale).arg(&eps)
                .launch(LaunchConfig {
                    grid_dim: (n_valid as u32, 1, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                })?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn rmsnorm_bwd_256_to_f16_f16_x_dyn<
        DY: DevicePtr<f32>,
        X: DevicePtr<f16>,
        W: DevicePtr<f32>,
        R: DevicePtr<f32>,
        SP: DevicePtr<f32>,
        DX: DevicePtrMut<f16>,
        P: DevicePtr<f32> + DevicePtrMut<f32>,
        DW: DevicePtrMut<f32>,
    >(
        &self,
        env: &CudaEnv,
        kernels: &thrive_kernels::KernelBank,
        dy: &DY,
        x_f16: &X,
        w: &W,
        inv_rms: &R,
        scale_pair: &SP,
        dx_f16: &mut DX,
        partials: &mut P,
        dw: &mut DW,
        n_valid: usize,
        rows_pad: usize,
        dy_scale: f32,
    ) -> Result<()> {
        if rows_pad == 0 {
            return Ok(());
        }
        let rpb = COMPACT_BWD_RPB;
        let n_blocks_pad = rows_pad.div_ceil(rpb);
        let n_blocks_val = n_valid.div_ceil(rpb);
        let (nvi, rpi, rpbi) = (n_valid as i32, rows_pad as i32, rpb as i32);
        let (dyp, _gdy) = dy.device_ptr(&env.stream);
        let (xp, _gx) = x_f16.device_ptr(&env.stream);
        let (wp, _gw) = w.device_ptr(&env.stream);
        let (rp, _gr) = inv_rms.device_ptr(&env.stream);
        let (spp, _gsp) = scale_pair.device_ptr(&env.stream);
        let (dxp, _gdx) = dx_f16.device_ptr_mut(&env.stream);
        {
            let (pp, _gp) = partials.device_ptr_mut(&env.stream);
            unsafe {
                env.stream
                    .launch_builder(&self.rmsnorm_bwd_256_to_f16_f16_x_dyn)
                    .arg(&dyp).arg(&xp).arg(&wp).arg(&rp).arg(&spp)
                    .arg(&dxp).arg(&pp)
                    .arg(&nvi).arg(&rpi).arg(&rpbi).arg(&dy_scale)
                    .launch(LaunchConfig {
                        grid_dim: (n_blocks_pad as u32, 1, 1),
                        block_dim: (256, 1, 1),
                        shared_mem_bytes: 0,
                    })?;
            }
        }
        if n_blocks_val > 0 {
            kernels.rmsnorm_dw_reduce(env, partials, dw, n_blocks_val, 256)?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn rmsnorm_bwd_256_add_resid_f16_dy_dyn<
        DY: DevicePtr<f16>,
        X: DevicePtr<f32>,
        W: DevicePtr<f32>,
        R: DevicePtr<f32>,
        RES: DevicePtr<f32>,
        SP: DevicePtr<f32>,
        O: DevicePtrMut<f32>,
        P: DevicePtr<f32> + DevicePtrMut<f32>,
        DW: DevicePtrMut<f32>,
    >(
        &self,
        env: &CudaEnv,
        kernels: &thrive_kernels::KernelBank,
        dy_f16_scaled: &DY,
        x: &X,
        w: &W,
        inv_rms: &R,
        resid: &RES,
        scale_pair: &SP,
        out: &mut O,
        partials: &mut P,
        dw: &mut DW,
        n_valid: usize,
    ) -> Result<()> {
        if n_valid == 0 {
            return Ok(());
        }
        let rpb = COMPACT_BWD_RPB;
        let n_blocks = n_valid.div_ceil(rpb);
        let (nvi, rpbi) = (n_valid as i32, rpb as i32);
        let (dyp, _gdy) = dy_f16_scaled.device_ptr(&env.stream);
        let (xp, _gx) = x.device_ptr(&env.stream);
        let (wp, _gw) = w.device_ptr(&env.stream);
        let (rp, _gr) = inv_rms.device_ptr(&env.stream);
        let (resp, _gres) = resid.device_ptr(&env.stream);
        let (spp, _gsp) = scale_pair.device_ptr(&env.stream);
        let (op, _go) = out.device_ptr_mut(&env.stream);
        {
            let (pp, _gp) = partials.device_ptr_mut(&env.stream);
            unsafe {
                env.stream
                    .launch_builder(&self.rmsnorm_bwd_256_add_resid_f16_dy_dyn)
                    .arg(&dyp).arg(&xp).arg(&wp).arg(&rp).arg(&resp).arg(&spp)
                    .arg(&op).arg(&pp)
                    .arg(&nvi).arg(&rpbi)
                    .launch(LaunchConfig {
                        grid_dim: (n_blocks as u32, 1, 1),
                        block_dim: (256, 1, 1),
                        shared_mem_bytes: 0,
                    })?;
            }
        }
        kernels.rmsnorm_dw_reduce(env, partials, dw, n_blocks, 256)
    }

    pub fn accum_dev_scaled_f32<D: DevicePtrMut<f32>, S: DevicePtr<f32>, SP: DevicePtr<f32>>(
        &self,
        env: &CudaEnv,
        dst: &mut D,
        src: &S,
        scale_pair: &SP,
        n: usize,
    ) -> Result<()> {
        if n == 0 {
            return Ok(());
        }
        let ni = n as i32;
        let (dp, _gd) = dst.device_ptr_mut(&env.stream);
        let (sp, _gs) = src.device_ptr(&env.stream);
        let (spp, _gsp) = scale_pair.device_ptr(&env.stream);
        unsafe {
            env.stream
                .launch_builder(&self.accum_dev_scaled_f32)
                .arg(&dp)
                .arg(&sp)
                .arg(&spp)
                .arg(&ni)
                .launch(LaunchConfig {
                    grid_dim: (grid_1d(n.div_ceil(4), 256), 1, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                })?;
        }
        Ok(())
    }

    pub fn accum_dev_scaled_f16_to_f32<
        D: DevicePtrMut<f32>,
        S: DevicePtr<f16>,
        SP: DevicePtr<f32>,
    >(
        &self,
        env: &CudaEnv,
        dst: &mut D,
        src_f16: &S,
        scale_pair: &SP,
        extra_mul: f32,
        n: usize,
    ) -> Result<()> {
        if n == 0 {
            return Ok(());
        }
        let ni = n as i32;
        let (dp, _gd) = dst.device_ptr_mut(&env.stream);
        let (sp, _gs) = src_f16.device_ptr(&env.stream);
        let (spp, _gsp) = scale_pair.device_ptr(&env.stream);
        unsafe {
            env.stream
                .launch_builder(&self.accum_dev_scaled_f16_to_f32)
                .arg(&dp)
                .arg(&sp)
                .arg(&spp)
                .arg(&extra_mul)
                .arg(&ni)
                .launch(LaunchConfig {
                    grid_dim: (grid_1d(n.div_ceil(4), 256), 1, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                })?;
        }
        Ok(())
    }
}
