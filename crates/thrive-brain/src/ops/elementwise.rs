//! Elementwise & reduction kernels: bias add/grad, `SiLU`, zero/add/scale in place,
//! deterministic L2 norm, shrink-perturb, and the HL-Gauss critic loss head.

use anyhow::Result;
use cudarc::driver::{CudaSlice, DevicePtr, DevicePtrMut, LaunchConfig, PushKernelArg};
use half::bf16;
use thrive_cuda::CudaEnv;

use super::{BrainOps, grid_1d, next_pow2_capped};

impl BrainOps {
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
}
