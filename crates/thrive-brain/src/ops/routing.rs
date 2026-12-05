//! Token/CfC routing kernels: pooling & concat, `CfC` split/merge, masked broadcast, token masks,
//! ego-latent extraction and world-model input concat/slice (forward + backward).

use anyhow::Result;
use cudarc::driver::{DevicePtr, DevicePtrMut, LaunchConfig, PushKernelArg};
use half::bf16;
use thrive_cuda::CudaEnv;

use super::{BrainOps, grid_1d};

impl BrainOps {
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

    pub fn extract_ego_only_bf16<H: DevicePtr<half::bf16>, E: DevicePtrMut<half::bf16>>(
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
                .launch_builder(&self.extract_ego_only_bf16)
                .arg(&hp)
                .arg(&ep)
                .arg(&bi)
                .arg(&ni)
                .arg(&di)
                .launch(cfg)?;
        }
        Ok(())
    }

    /// `ego_mask[b] = valid_mask[b * n]`: validity of the ego token (token 0) of every sample.
    pub fn gather_ego_mask_u32<M: DevicePtr<u32>, E: DevicePtrMut<u32>>(
        &self,
        env: &CudaEnv,
        valid_mask: &M,
        ego_mask: &mut E,
        b: usize,
        n: usize,
    ) -> Result<()> {
        if b == 0 {
            return Ok(());
        }
        let cfg = LaunchConfig {
            grid_dim: (grid_1d(b, 256), 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let (bi, ni) = (b as i32, n as i32);
        let (mp, _gm) = valid_mask.device_ptr(&env.stream);
        let (ep, _ge) = ego_mask.device_ptr_mut(&env.stream);
        unsafe {
            env.stream
                .launch_builder(&self.gather_ego_mask_u32)
                .arg(&mp)
                .arg(&ep)
                .arg(&bi)
                .arg(&ni)
                .launch(cfg)?;
        }
        Ok(())
    }

    /// `out[B, N, D] = mask * (a[B, N, D] + (token == 0 ? ego[B, D] : 0))`.
    #[allow(clippy::too_many_arguments)]
    pub fn fused_add_ego_resid_mask_f32<
        A: DevicePtr<f32>,
        E: DevicePtr<f32>,
        M: DevicePtr<u32>,
        O: DevicePtrMut<f32>,
    >(
        &self,
        env: &CudaEnv,
        a: &A,
        ego: &E,
        valid_mask: &M,
        out: &mut O,
        total_tokens: usize,
        n: usize,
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
        let (tti, ni, di) = (total_tokens as i32, n as i32, d as i32);
        let (ap, _ga) = a.device_ptr(&env.stream);
        let (ep, _ge) = ego.device_ptr(&env.stream);
        let (mp, _gm) = valid_mask.device_ptr(&env.stream);
        let (op, _go) = out.device_ptr_mut(&env.stream);
        unsafe {
            env.stream
                .launch_builder(&self.fused_add_ego_resid_mask_f32)
                .arg(&ap)
                .arg(&ep)
                .arg(&mp)
                .arg(&op)
                .arg(&tti)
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
}
