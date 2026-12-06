//! Safe wrappers for valid-token-compacted, merged-LoRA, and fused `D = 256` forward/backward
//! kernels in `brain_ops.cu`.

use anyhow::{Result, ensure};
use cudarc::driver::{CudaSlice, DevicePtr, DevicePtrMut, LaunchConfig, PushKernelArg};
use half::bf16;
use thrive_cuda::CudaEnv;

use super::BrainOps;

/// Rows per CTA for multi-row `D = 256` fused backward reductions (`12288 / 32 = 384` CTAs).
pub const COMPACT_BWD_RPB: usize = 32;

impl BrainOps {
    /// Deterministic GPU valid-token compaction (`N_TOKENS = 32`, arbitrary `b`).
    /// Pass `type_buckets = None` during inference to skip entity-type bucketing.
    #[allow(clippy::too_many_arguments)]
    pub fn compact_valid_tokens_u32<
        M: DevicePtr<u32>,
        T: DevicePtr<u32>,
        SO: DevicePtrMut<u32>,
        C2O: DevicePtrMut<u32>,
        C2S: DevicePtrMut<u32>,
        CT: DevicePtrMut<u32>,
        EI: DevicePtrMut<i32>,
        EM: DevicePtrMut<u32>,
    >(
        &self,
        env: &CudaEnv,
        valid_mask: &M,
        entity_types: &T,
        sample_offsets: &mut SO,
        compact_to_orig: &mut C2O,
        compact_to_sample: &mut C2S,
        compact_types: &mut CT,
        ego_compact_idx: &mut EI,
        ego_mask: &mut EM,
        type_buckets: Option<(&mut CudaSlice<u32>, &mut CudaSlice<u32>, &mut CudaSlice<u32>)>,
        b: usize,
    ) -> Result<()> {
        let cfg = LaunchConfig {
            grid_dim: (1, 1, 1),
            block_dim: (1024, 1, 1),
            shared_mem_bytes: 0,
        };
        let bi = b as i32;
        let (mp, _gm) = valid_mask.device_ptr(&env.stream);
        let (tp, _gt) = entity_types.device_ptr(&env.stream);
        let (sop, _gso) = sample_offsets.device_ptr_mut(&env.stream);
        let (c2op, _gc2o) = compact_to_orig.device_ptr_mut(&env.stream);
        let (c2sp, _gc2s) = compact_to_sample.device_ptr_mut(&env.stream);
        let (ctp, _gct) = compact_types.device_ptr_mut(&env.stream);
        let (eip, _gei) = ego_compact_idx.device_ptr_mut(&env.stream);
        let (emp, _gem) = ego_mask.device_ptr_mut(&env.stream);
        let tb_guards = type_buckets.map(|(to, tc, tr)| {
            (
                to.device_ptr_mut(&env.stream),
                tc.device_ptr_mut(&env.stream),
                tr.device_ptr_mut(&env.stream),
            )
        });
        let (top, tcp, trp): (u64, u64, u64) = match tb_guards.as_ref() {
            Some(((a, _), (b, _), (c, _))) => (*a, *b, *c),
            None => (0, 0, 0),
        };
        unsafe {
            env.stream
                .launch_builder(&self.compact_valid_tokens_u32)
                .arg(&mp)
                .arg(&tp)
                .arg(&sop)
                .arg(&c2op)
                .arg(&c2sp)
                .arg(&ctp)
                .arg(&eip)
                .arg(&emp)
                .arg(&top)
                .arg(&tcp)
                .arg(&trp)
                .arg(&bi)
                .launch(cfg)?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn fused_entity_encode_compact_fwd<
        X: DevicePtr<f32>,
        C2O: DevicePtr<u32>,
        CT: DevicePtr<u32>,
        W: DevicePtr<f32>,
        B: DevicePtr<f32>,
        TE: DevicePtr<f32>,
        WNT: DevicePtr<f32>,
        WNP: DevicePtr<f32>,
        E0: DevicePtrMut<f32>,
        XN1: DevicePtrMut<bf16>,
    >(
        &self,
        env: &CudaEnv,
        x_in: &X,
        compact_to_orig: &C2O,
        compact_types: &CT,
        w: &W,
        bias: &B,
        type_emb: &TE,
        wn_type: &WNT,
        wn_pre0: &WNP,
        enc_pre_norm_out: Option<&mut CudaSlice<f32>>,
        enc_inv_rms_out: Option<&mut CudaSlice<f32>>,
        e0_out: &mut E0,
        xn1_bf_out: &mut XN1,
        pre0_inv_rms_out: Option<&mut CudaSlice<f32>>,
        n_valid: usize,
        rows_pad: usize,
        in_dim: usize,
        eps: f32,
    ) -> Result<()> {
        if rows_pad == 0 {
            return Ok(());
        }
        ensure!(in_dim <= 128, "fused_entity_encode_compact_fwd: in_dim={in_dim} > 128");
        let cfg = LaunchConfig {
            grid_dim: (rows_pad as u32, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let (nvi, rpi, idi) = (n_valid as i32, rows_pad as i32, in_dim as i32);
        let (xp, _gx) = x_in.device_ptr(&env.stream);
        let (c2op, _gc2o) = compact_to_orig.device_ptr(&env.stream);
        let (ctp, _gct) = compact_types.device_ptr(&env.stream);
        let (wp, _gw) = w.device_ptr(&env.stream);
        let (bp, _gb) = bias.device_ptr(&env.stream);
        let (tep, _gte) = type_emb.device_ptr(&env.stream);
        let (wntp, _gwnt) = wn_type.device_ptr(&env.stream);
        let (wnpp, _gwnp) = wn_pre0.device_ptr(&env.stream);
        let epn_g = enc_pre_norm_out.map(|s| s.device_ptr_mut(&env.stream));
        let eir_g = enc_inv_rms_out.map(|s| s.device_ptr_mut(&env.stream));
        let pir_g = pre0_inv_rms_out.map(|s| s.device_ptr_mut(&env.stream));
        let epnp: u64 = epn_g.as_ref().map(|(p, _)| *p).unwrap_or(0);
        let eirp: u64 = eir_g.as_ref().map(|(p, _)| *p).unwrap_or(0);
        let pirp: u64 = pir_g.as_ref().map(|(p, _)| *p).unwrap_or(0);
        let (e0p, _ge0) = e0_out.device_ptr_mut(&env.stream);
        let (xn1p, _gxn1) = xn1_bf_out.device_ptr_mut(&env.stream);
        unsafe {
            env.stream
                .launch_builder(&self.fused_entity_encode_compact_fwd)
                .arg(&xp)
                .arg(&c2op)
                .arg(&ctp)
                .arg(&wp)
                .arg(&bp)
                .arg(&tep)
                .arg(&wntp)
                .arg(&wnpp)
                .arg(&epnp)
                .arg(&eirp)
                .arg(&e0p)
                .arg(&xn1p)
                .arg(&pirp)
                .arg(&nvi)
                .arg(&rpi)
                .arg(&idi)
                .arg(&eps)
                .launch(cfg)?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn entity_type_rmsnorm_bwd_compact_bucketed_f32<
        DY: DevicePtr<f32>,
        X: DevicePtr<f32>,
        CT: DevicePtr<u32>,
        W: DevicePtr<f32>,
        R: DevicePtr<f32>,
        TO: DevicePtr<u32>,
        TC: DevicePtr<u32>,
        DX: DevicePtrMut<f32>,
        DW: DevicePtrMut<f32>,
    >(
        &self,
        env: &CudaEnv,
        dy: &DY,
        x: &X,
        compact_types: &CT,
        w_norm: &W,
        inv_rms: &R,
        type_offsets: &TO,
        type_compact_idx: &TC,
        dx: &mut DX,
        dw_norm: &mut DW,
        n_valid: usize,
    ) -> Result<()> {
        if n_valid == 0 {
            return Ok(());
        }
        let nvi = n_valid as i32;
        let (dyp, _gdy) = dy.device_ptr(&env.stream);
        let (xp, _gx) = x.device_ptr(&env.stream);
        let (ctp, _gct) = compact_types.device_ptr(&env.stream);
        let (wp, _gw) = w_norm.device_ptr(&env.stream);
        let (rp, _gr) = inv_rms.device_ptr(&env.stream);
        let (dxp, _gdx) = dx.device_ptr_mut(&env.stream);
        unsafe {
            env.stream
                .launch_builder(&self.entity_type_rmsnorm_bwd_dx_compact_f32)
                .arg(&dyp)
                .arg(&xp)
                .arg(&ctp)
                .arg(&wp)
                .arg(&rp)
                .arg(&dxp)
                .arg(&nvi)
                .launch(LaunchConfig {
                    grid_dim: (n_valid as u32, 1, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                })?;
        }
        let (top, _gto) = type_offsets.device_ptr(&env.stream);
        let (tcp, _gtc) = type_compact_idx.device_ptr(&env.stream);
        let (dwp, _gdw) = dw_norm.device_ptr_mut(&env.stream);
        unsafe {
            env.stream
                .launch_builder(&self.entity_type_rmsnorm_bwd_dw_bucketed_f32)
                .arg(&dyp)
                .arg(&xp)
                .arg(&rp)
                .arg(&top)
                .arg(&tcp)
                .arg(&dwp)
                .launch(LaunchConfig {
                    grid_dim: (8 * 256, 1, 1),
                    block_dim: (128, 1, 1),
                    shared_mem_bytes: 0,
                })?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn entity_encode_bwd_params_bucketed_f32<
        DY: DevicePtr<f32>,
        X: DevicePtr<f32>,
        TO: DevicePtr<u32>,
        TC: DevicePtr<u32>,
        TR: DevicePtr<u32>,
        DW: DevicePtrMut<f32>,
        DB: DevicePtrMut<f32>,
        DTE: DevicePtrMut<f32>,
    >(
        &self,
        env: &CudaEnv,
        dy: &DY,
        x_in: &X,
        type_offsets: &TO,
        type_compact_idx: &TC,
        type_orig_idx: &TR,
        dw: &mut DW,
        dbias: &mut DB,
        dtype_emb: &mut DTE,
        n_valid: usize,
        in_dim: usize,
    ) -> Result<()> {
        if n_valid == 0 {
            return Ok(());
        }
        ensure!(in_dim <= 128, "entity_encode_bwd_params_bucketed_f32: in_dim={in_dim} > 128");
        let idi = in_dim as i32;
        let (dyp, _gdy) = dy.device_ptr(&env.stream);
        let (xp, _gx) = x_in.device_ptr(&env.stream);
        let (top, _gto) = type_offsets.device_ptr(&env.stream);
        let (tcp, _gtc) = type_compact_idx.device_ptr(&env.stream);
        let (trp, _gtr) = type_orig_idx.device_ptr(&env.stream);
        let (dwp, _gdw) = dw.device_ptr_mut(&env.stream);
        let (dbp, _gdb) = dbias.device_ptr_mut(&env.stream);
        let (dtep, _gdte) = dtype_emb.device_ptr_mut(&env.stream);
        unsafe {
            env.stream
                .launch_builder(&self.entity_encode_bwd_params_bucketed_f32)
                .arg(&dyp)
                .arg(&xp)
                .arg(&top)
                .arg(&tcp)
                .arg(&trp)
                .arg(&dwp)
                .arg(&dbp)
                .arg(&dtep)
                .arg(&idi)
                .launch(LaunchConfig {
                    grid_dim: (8 * 256, 1, 1),
                    block_dim: (128, 1, 1),
                    shared_mem_bytes: 0,
                })?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn pool_concat_cfc_in_ragged_f32<
        H: DevicePtr<f32>,
        SO: DevicePtr<u32>,
        EI: DevicePtr<i32>,
        Z: DevicePtr<f32>,
        U: DevicePtrMut<f32>,
    >(
        &self,
        env: &CudaEnv,
        h_pre: &H,
        sample_offsets: &SO,
        ego_compact_idx: &EI,
        z_prev: &Z,
        uz_out: &mut U,
        b: usize,
    ) -> Result<()> {
        if b == 0 {
            return Ok(());
        }
        let bi = b as i32;
        let (hp, _gh) = h_pre.device_ptr(&env.stream);
        let (sop, _gso) = sample_offsets.device_ptr(&env.stream);
        let (eip, _gei) = ego_compact_idx.device_ptr(&env.stream);
        let (zp, _gz) = z_prev.device_ptr(&env.stream);
        let (up, _gu) = uz_out.device_ptr_mut(&env.stream);
        unsafe {
            env.stream
                .launch_builder(&self.pool_concat_cfc_in_ragged_f32)
                .arg(&hp)
                .arg(&sop)
                .arg(&eip)
                .arg(&zp)
                .arg(&up)
                .arg(&bi)
                .launch(LaunchConfig {
                    grid_dim: (b as u32, 1, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                })?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn pool_concat_cfc_in_bwd_ragged_f32<
        DU: DevicePtr<f32>,
        SO: DevicePtr<u32>,
        EI: DevicePtr<i32>,
        DH: DevicePtrMut<f32>,
        DZ: DevicePtrMut<f32>,
    >(
        &self,
        env: &CudaEnv,
        duz: &DU,
        sample_offsets: &SO,
        ego_compact_idx: &EI,
        dh_pre: &mut DH,
        dz_prev: &mut DZ,
        b: usize,
    ) -> Result<()> {
        if b == 0 {
            return Ok(());
        }
        let bi = b as i32;
        let (dup, _gdu) = duz.device_ptr(&env.stream);
        let (sop, _gso) = sample_offsets.device_ptr(&env.stream);
        let (eip, _gei) = ego_compact_idx.device_ptr(&env.stream);
        let (dhp, _gdh) = dh_pre.device_ptr_mut(&env.stream);
        let (dzp, _gdz) = dz_prev.device_ptr_mut(&env.stream);
        unsafe {
            env.stream
                .launch_builder(&self.pool_concat_cfc_in_bwd_ragged_f32)
                .arg(&dup)
                .arg(&sop)
                .arg(&eip)
                .arg(&dhp)
                .arg(&dzp)
                .arg(&bi)
                .launch(LaunchConfig {
                    grid_dim: (b as u32, 1, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                })?;
        }
        Ok(())
    }

    pub fn broadcast_add_compact_f32<
        H: DevicePtr<f32>,
        Z: DevicePtr<f32>,
        C2S: DevicePtr<u32>,
        O: DevicePtrMut<f32>,
    >(
        &self,
        env: &CudaEnv,
        h_pre: &H,
        z_proj: &Z,
        compact_to_sample: &C2S,
        h_out: &mut O,
        n_valid: usize,
    ) -> Result<()> {
        if n_valid == 0 {
            return Ok(());
        }
        let nvi = n_valid as i32;
        let (hp, _gh) = h_pre.device_ptr(&env.stream);
        let (zp, _gz) = z_proj.device_ptr(&env.stream);
        let (c2sp, _gc2s) = compact_to_sample.device_ptr(&env.stream);
        let (op, _go) = h_out.device_ptr_mut(&env.stream);
        unsafe {
            env.stream
                .launch_builder(&self.broadcast_add_compact_f32)
                .arg(&hp)
                .arg(&zp)
                .arg(&c2sp)
                .arg(&op)
                .arg(&nvi)
                .launch(LaunchConfig {
                    grid_dim: (n_valid as u32, 1, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                })?;
        }
        Ok(())
    }

    pub fn broadcast_add_bwd_dz_ragged_f32<
        DH: DevicePtr<f32>,
        SO: DevicePtr<u32>,
        DZ: DevicePtrMut<f32>,
    >(
        &self,
        env: &CudaEnv,
        dh: &DH,
        sample_offsets: &SO,
        dz_proj: &mut DZ,
        dh_pre_acc: Option<&mut CudaSlice<f32>>,
        b: usize,
    ) -> Result<()> {
        if b == 0 {
            return Ok(());
        }
        let bi = b as i32;
        let (dhp, _gdh) = dh.device_ptr(&env.stream);
        let (sop, _gso) = sample_offsets.device_ptr(&env.stream);
        let (dzp, _gdz) = dz_proj.device_ptr_mut(&env.stream);
        let dhp_g = dh_pre_acc.map(|s| s.device_ptr_mut(&env.stream));
        let dhpp: u64 = dhp_g.as_ref().map(|(p, _)| *p).unwrap_or(0);
        unsafe {
            env.stream
                .launch_builder(&self.broadcast_add_bwd_dz_ragged_f32)
                .arg(&dhp)
                .arg(&sop)
                .arg(&dzp)
                .arg(&dhpp)
                .arg(&bi)
                .launch(LaunchConfig {
                    grid_dim: (b as u32, 1, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                })?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gather_ego_compact_f32_bf16<
        X: DevicePtr<f32>,
        XN: DevicePtr<bf16>,
        EI: DevicePtr<i32>,
        XE: DevicePtrMut<f32>,
        XNE: DevicePtrMut<bf16>,
    >(
        &self,
        env: &CudaEnv,
        x_compact: &X,
        xn1_compact_bf: &XN,
        ego_compact_idx: &EI,
        x_ego_out: &mut XE,
        xn1_ego_bf_out: &mut XNE,
        b: usize,
    ) -> Result<()> {
        if b == 0 {
            return Ok(());
        }
        let bi = b as i32;
        let (xp, _gx) = x_compact.device_ptr(&env.stream);
        let (xnp, _gxn) = xn1_compact_bf.device_ptr(&env.stream);
        let (eip, _gei) = ego_compact_idx.device_ptr(&env.stream);
        let (xep, _gxe) = x_ego_out.device_ptr_mut(&env.stream);
        let (xnep, _gxne) = xn1_ego_bf_out.device_ptr_mut(&env.stream);
        unsafe {
            env.stream
                .launch_builder(&self.gather_ego_compact_f32_bf16)
                .arg(&xp)
                .arg(&xnp)
                .arg(&eip)
                .arg(&xep)
                .arg(&xnep)
                .arg(&bi)
                .launch(LaunchConfig {
                    grid_dim: (b as u32, 1, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                })?;
        }
        Ok(())
    }

    pub fn scatter_add_ego_compact_f32<
        DXE: DevicePtr<f32>,
        EI: DevicePtr<i32>,
        DXC: DevicePtrMut<f32>,
    >(
        &self,
        env: &CudaEnv,
        dx_ego: &DXE,
        ego_compact_idx: &EI,
        dx_compact: &mut DXC,
        b: usize,
    ) -> Result<()> {
        if b == 0 {
            return Ok(());
        }
        let bi = b as i32;
        let (dxep, _gdxe) = dx_ego.device_ptr(&env.stream);
        let (eip, _gei) = ego_compact_idx.device_ptr(&env.stream);
        let (dxcp, _gdxc) = dx_compact.device_ptr_mut(&env.stream);
        unsafe {
            env.stream
                .launch_builder(&self.scatter_add_ego_compact_f32)
                .arg(&dxep)
                .arg(&eip)
                .arg(&dxcp)
                .arg(&bi)
                .launch(LaunchConfig {
                    grid_dim: (b as u32, 1, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                })?;
        }
        Ok(())
    }

    pub fn extract_ego_concat_compact_f32<
        EI: DevicePtr<i32>,
        Z: DevicePtr<f32>,
        HE: DevicePtrMut<f32>,
    >(
        &self,
        env: &CudaEnv,
        h_compact: Option<&CudaSlice<f32>>,
        ego_compact_idx: &EI,
        z_t: &Z,
        h_ego: &mut HE,
        b: usize,
    ) -> Result<()> {
        if b == 0 {
            return Ok(());
        }
        let bi = b as i32;
        let hc_g = h_compact.map(|s| s.device_ptr(&env.stream));
        let hcp: u64 = hc_g.as_ref().map(|(p, _)| *p).unwrap_or(0);
        let (eip, _gei) = ego_compact_idx.device_ptr(&env.stream);
        let (zp, _gz) = z_t.device_ptr(&env.stream);
        let (hep, _ghe) = h_ego.device_ptr_mut(&env.stream);
        unsafe {
            env.stream
                .launch_builder(&self.extract_ego_concat_compact_f32)
                .arg(&hcp)
                .arg(&eip)
                .arg(&zp)
                .arg(&hep)
                .arg(&bi)
                .launch(LaunchConfig {
                    grid_dim: (b as u32, 1, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                })?;
        }
        Ok(())
    }

    pub fn extract_ego_concat_compact_bwd_f32<
        DHE: DevicePtr<f32>,
        EI: DevicePtr<i32>,
        DZ: DevicePtrMut<f32>,
    >(
        &self,
        env: &CudaEnv,
        dh_ego: &DHE,
        ego_compact_idx: &EI,
        dh_compact: Option<&mut CudaSlice<f32>>,
        dz_t: &mut DZ,
        b: usize,
    ) -> Result<()> {
        if b == 0 {
            return Ok(());
        }
        let bi = b as i32;
        let (dhep, _gdhe) = dh_ego.device_ptr(&env.stream);
        let (eip, _gei) = ego_compact_idx.device_ptr(&env.stream);
        let dhc_g = dh_compact.map(|s| s.device_ptr_mut(&env.stream));
        let dhcp: u64 = dhc_g.as_ref().map(|(p, _)| *p).unwrap_or(0);
        let (dzp, _gdz) = dz_t.device_ptr_mut(&env.stream);
        unsafe {
            env.stream
                .launch_builder(&self.extract_ego_concat_compact_bwd_f32)
                .arg(&dhep)
                .arg(&eip)
                .arg(&dhcp)
                .arg(&dzp)
                .arg(&bi)
                .launch(LaunchConfig {
                    grid_dim: (b as u32, 1, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                })?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn lora_merge_layer_to_bf16<
        WQ: DevicePtr<f32>, QA: DevicePtr<f32>, QB: DevicePtr<f32>,
        WK: DevicePtr<f32>, KA: DevicePtr<f32>, KB: DevicePtr<f32>,
        WV: DevicePtr<f32>, VA: DevicePtr<f32>, VB: DevicePtr<f32>,
        WO: DevicePtr<f32>, OA: DevicePtr<f32>, OB: DevicePtr<f32>,
        OUT: DevicePtrMut<bf16>,
    >(
        &self,
        env: &CudaEnv,
        w_q: &WQ, q_a: &QA, q_b: &QB,
        w_k: &WK, k_a: &KA, k_b: &KB,
        w_v: &WV, v_a: &VA, v_b: &VB,
        w_o: &WO, o_a: &OA, o_b: &OB,
        out_qkvo_bf16: &mut OUT,
        rank: usize,
    ) -> Result<()> {
        ensure!(rank <= 64, "lora_merge_layer_to_bf16: rank={rank} > 64");
        let ri = rank as i32;
        let (wqp, _g1) = w_q.device_ptr(&env.stream);
        let (qap, _g2) = q_a.device_ptr(&env.stream);
        let (qbp, _g3) = q_b.device_ptr(&env.stream);
        let (wkp, _g4) = w_k.device_ptr(&env.stream);
        let (kap, _g5) = k_a.device_ptr(&env.stream);
        let (kbp, _g6) = k_b.device_ptr(&env.stream);
        let (wvp, _g7) = w_v.device_ptr(&env.stream);
        let (vap, _g8) = v_a.device_ptr(&env.stream);
        let (vbp, _g9) = v_b.device_ptr(&env.stream);
        let (wop, _g10) = w_o.device_ptr(&env.stream);
        let (oap, _g11) = o_a.device_ptr(&env.stream);
        let (obp, _g12) = o_b.device_ptr(&env.stream);
        let (outp, _go) = out_qkvo_bf16.device_ptr_mut(&env.stream);
        unsafe {
            env.stream
                .launch_builder(&self.lora_merge_layer_to_bf16)
                .arg(&wqp).arg(&qap).arg(&qbp)
                .arg(&wkp).arg(&kap).arg(&kbp)
                .arg(&wvp).arg(&vap).arg(&vbp)
                .arg(&wop).arg(&oap).arg(&obp)
                .arg(&outp)
                .arg(&ri)
                .launch(LaunchConfig {
                    grid_dim: (768, 1, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                })?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn lora_fold_dw_f32<
        DWE: DevicePtr<f32>,
        A: DevicePtr<f32>,
        B: DevicePtr<f32>,
        DWB: DevicePtrMut<f32>,
        DA: DevicePtrMut<f32>,
        DB: DevicePtrMut<f32>,
    >(
        &self,
        env: &CudaEnv,
        dw_eff: &DWE,
        a_f32: &A,
        b_f32: &B,
        dw_base: &mut DWB,
        da_f32: &mut DA,
        db_f32: &mut DB,
        out_d: usize,
        rank: usize,
    ) -> Result<()> {
        ensure!(out_d <= 256, "lora_fold_dw_f32: out_d={out_d} > 256");
        let (oi, ri) = (out_d as i32, rank as i32);
        let (dwep, _gdwe) = dw_eff.device_ptr(&env.stream);
        let (ap, _ga) = a_f32.device_ptr(&env.stream);
        let (bp, _gb) = b_f32.device_ptr(&env.stream);
        let (dwbp, _gdwb) = dw_base.device_ptr_mut(&env.stream);
        let (dap, _gda) = da_f32.device_ptr_mut(&env.stream);
        let (dbp, _gdb) = db_f32.device_ptr_mut(&env.stream);
        let n_blocks = out_d.div_ceil(8) + rank;
        unsafe {
            env.stream
                .launch_builder(&self.lora_fold_dw_db_f32)
                .arg(&dwep)
                .arg(&ap)
                .arg(&bp)
                .arg(&dwbp)
                .arg(&dap)
                .arg(&dbp)
                .arg(&oi)
                .arg(&ri)
                .launch(LaunchConfig {
                    grid_dim: (n_blocks as u32, 1, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                })?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn fused_post_to_next_in_compact_f32<
        XR: DevicePtr<f32>,
        RO: DevicePtr<f32>,
        W1: DevicePtr<f32>,
        W2: DevicePtr<f32>,
        HO: DevicePtrMut<f32>,
        NB: DevicePtrMut<bf16>,
    >(
        &self,
        env: &CudaEnv,
        x_resid: &XR,
        raw_out: &RO,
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
        let (rop, _gro) = raw_out.device_ptr(&env.stream);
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
                .launch_builder(&self.fused_post_to_next_in_compact_f32)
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
    pub fn fused_post_to_next_in_compact_bf16_raw<
        XR: DevicePtr<f32>,
        RO: DevicePtr<bf16>,
        W1: DevicePtr<f32>,
        W2: DevicePtr<f32>,
        HO: DevicePtrMut<f32>,
        NB: DevicePtrMut<bf16>,
    >(
        &self,
        env: &CudaEnv,
        x_resid: &XR,
        raw_out_bf: &RO,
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
        let (rop, _gro) = raw_out_bf.device_ptr(&env.stream);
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
                .launch_builder(&self.fused_post_to_next_in_compact_bf16_raw)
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
    pub fn fused_rmsnorm_resid_compact_f32<
        XR: DevicePtr<f32>,
        RO: DevicePtr<f32>,
        W: DevicePtr<f32>,
        HO: DevicePtrMut<f32>,
    >(
        &self,
        env: &CudaEnv,
        x_resid: &XR,
        raw_out: &RO,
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
        let (rop, _gro) = raw_out.device_ptr(&env.stream);
        let (wp, _gw) = wn.device_ptr(&env.stream);
        let (hop, _gho) = h_out.device_ptr_mut(&env.stream);
        let ir_g = ir_out.map(|s| s.device_ptr_mut(&env.stream));
        let irp: u64 = ir_g.as_ref().map(|(p, _)| *p).unwrap_or(0);
        unsafe {
            env.stream
                .launch_builder(&self.fused_rmsnorm_resid_compact_f32)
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
    pub fn fused_rmsnorm_resid_compact_bf16_raw<
        XR: DevicePtr<f32>,
        RO: DevicePtr<bf16>,
        W: DevicePtr<f32>,
        HO: DevicePtrMut<f32>,
    >(
        &self,
        env: &CudaEnv,
        x_resid: &XR,
        raw_out_bf: &RO,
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
        let (rop, _gro) = raw_out_bf.device_ptr(&env.stream);
        let (wp, _gw) = wn.device_ptr(&env.stream);
        let (hop, _gho) = h_out.device_ptr_mut(&env.stream);
        let ir_g = ir_out.map(|s| s.device_ptr_mut(&env.stream));
        let irp: u64 = ir_g.as_ref().map(|(p, _)| *p).unwrap_or(0);
        unsafe {
            env.stream
                .launch_builder(&self.fused_rmsnorm_resid_compact_bf16_raw)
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
    pub fn fused_rmsnorm_to_bf16_compact<
        X: DevicePtr<f32>,
        W: DevicePtr<f32>,
        Y: DevicePtrMut<bf16>,
    >(
        &self,
        env: &CudaEnv,
        x: &X,
        w: &W,
        y_bf: &mut Y,
        ir_out: Option<&mut CudaSlice<f32>>,
        n_valid: usize,
        rows_pad: usize,
        eps: f32,
    ) -> Result<()> {
        if rows_pad == 0 {
            return Ok(());
        }
        let (nvi, rpi) = (n_valid as i32, rows_pad as i32);
        let (xp, _gx) = x.device_ptr(&env.stream);
        let (wp, _gw) = w.device_ptr(&env.stream);
        let (yp, _gy) = y_bf.device_ptr_mut(&env.stream);
        let ir_g = ir_out.map(|s| s.device_ptr_mut(&env.stream));
        let irp: u64 = ir_g.as_ref().map(|(p, _)| *p).unwrap_or(0);
        unsafe {
            env.stream
                .launch_builder(&self.fused_rmsnorm_to_bf16_compact)
                .arg(&xp).arg(&wp).arg(&yp).arg(&irp)
                .arg(&nvi).arg(&rpi).arg(&eps)
                .launch(LaunchConfig {
                    grid_dim: (rows_pad as u32, 1, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                })?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn fused_inkling_to_norm_bf16_compact<
        HB: DevicePtr<f32>,
        HP: DevicePtr<f32>,
        G1: DevicePtr<f32>,
        G2: DevicePtr<f32>,
        WN: DevicePtr<f32>,
        XI: DevicePtrMut<f32>,
        XN: DevicePtrMut<bf16>,
    >(
        &self,
        env: &CudaEnv,
        h_before: &HB,
        h_pre: &HP,
        g1: &G1,
        g2: &G2,
        wn_attn_in: &WN,
        x_in_out: &mut XI,
        xn1_bf_out: &mut XN,
        inv_rms_out: Option<&mut CudaSlice<f32>>,
        n_valid: usize,
        rows_pad: usize,
        has_m_prev: bool,
        eps: f32,
    ) -> Result<()> {
        if rows_pad == 0 {
            return Ok(());
        }
        let (nvi, rpi, hmi) = (n_valid as i32, rows_pad as i32, i32::from(has_m_prev));
        let (hbp, _ghb) = h_before.device_ptr(&env.stream);
        let (hpp, _ghp) = h_pre.device_ptr(&env.stream);
        let (g1p, _gg1) = g1.device_ptr(&env.stream);
        let (g2p, _gg2) = g2.device_ptr(&env.stream);
        let (wnp, _gwn) = wn_attn_in.device_ptr(&env.stream);
        let (xip, _gxi) = x_in_out.device_ptr_mut(&env.stream);
        let (xnp, _gxn) = xn1_bf_out.device_ptr_mut(&env.stream);
        let ir_g = inv_rms_out.map(|s| s.device_ptr_mut(&env.stream));
        let irp: u64 = ir_g.as_ref().map(|(p, _)| *p).unwrap_or(0);
        unsafe {
            env.stream
                .launch_builder(&self.fused_inkling_to_norm_bf16_compact)
                .arg(&hbp).arg(&hpp).arg(&g1p).arg(&g2p).arg(&wnp)
                .arg(&xip).arg(&xnp).arg(&irp)
                .arg(&nvi).arg(&rpi).arg(&hmi).arg(&eps)
                .launch(LaunchConfig {
                    grid_dim: (rows_pad as u32, 1, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                })?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn fused_glm_write_bias_compact_fwd<
        HB: DevicePtr<f32>,
        HR: DevicePtr<f32>,
        GL: DevicePtr<f32>,
        GB: DevicePtr<f32>,
        WN: DevicePtr<f32>,
        HO: DevicePtrMut<f32>,
    >(
        &self,
        env: &CudaEnv,
        h_before: &HB,
        h_raw: &HR,
        gate_logit_raw: &GL,
        glm_b: &GB,
        wn_next: Option<&WN>,
        h_out: &mut HO,
        next_bf: Option<&mut CudaSlice<bf16>>,
        next_ir_out: Option<&mut CudaSlice<f32>>,
        n_valid: usize,
        rows_pad: usize,
        logit_bias: f32,
        eps: f32,
    ) -> Result<()> {
        let grid = if next_bf.is_some() { rows_pad } else { n_valid };
        if grid == 0 {
            return Ok(());
        }
        let (nvi, rpi) = (n_valid as i32, grid as i32);
        let (hbp, _ghb) = h_before.device_ptr(&env.stream);
        let (hrp, _ghr) = h_raw.device_ptr(&env.stream);
        let (glp, _ggl) = gate_logit_raw.device_ptr(&env.stream);
        let (gbp, _ggb) = glm_b.device_ptr(&env.stream);
        let wn_g = wn_next.map(|s| s.device_ptr(&env.stream));
        let wnp: u64 = wn_g.as_ref().map(|(p, _)| *p).unwrap_or(0);
        let (hop, _gho) = h_out.device_ptr_mut(&env.stream);
        let nb_g = next_bf.map(|s| s.device_ptr_mut(&env.stream));
        let nbp: u64 = nb_g.as_ref().map(|(p, _)| *p).unwrap_or(0);
        let ir_g = next_ir_out.map(|s| s.device_ptr_mut(&env.stream));
        let irp: u64 = ir_g.as_ref().map(|(p, _)| *p).unwrap_or(0);
        unsafe {
            env.stream
                .launch_builder(&self.fused_glm_write_bias_compact_fwd)
                .arg(&hbp).arg(&hrp).arg(&glp).arg(&gbp).arg(&wnp)
                .arg(&hop).arg(&nbp).arg(&irp)
                .arg(&nvi).arg(&rpi).arg(&logit_bias).arg(&eps)
                .launch(LaunchConfig {
                    grid_dim: (grid as u32, 1, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                })?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn fused_glm_write_bias_compact_bf16_fwd<
        HB: DevicePtr<f32>,
        HR: DevicePtr<f32>,
        GL: DevicePtr<bf16>,
        GB: DevicePtr<f32>,
        WN: DevicePtr<f32>,
        HO: DevicePtrMut<f32>,
    >(
        &self,
        env: &CudaEnv,
        h_before: &HB,
        h_raw: &HR,
        gate_logit_raw_bf: &GL,
        glm_b: &GB,
        wn_next: Option<&WN>,
        h_out: &mut HO,
        next_bf: Option<&mut CudaSlice<bf16>>,
        next_ir_out: Option<&mut CudaSlice<f32>>,
        n_valid: usize,
        rows_pad: usize,
        logit_bias: f32,
        eps: f32,
    ) -> Result<()> {
        let grid = if next_bf.is_some() { rows_pad } else { n_valid };
        if grid == 0 {
            return Ok(());
        }
        let (nvi, rpi) = (n_valid as i32, grid as i32);
        let (hbp, _ghb) = h_before.device_ptr(&env.stream);
        let (hrp, _ghr) = h_raw.device_ptr(&env.stream);
        let (glp, _ggl) = gate_logit_raw_bf.device_ptr(&env.stream);
        let (gbp, _ggb) = glm_b.device_ptr(&env.stream);
        let wn_g = wn_next.map(|s| s.device_ptr(&env.stream));
        let wnp: u64 = wn_g.as_ref().map(|(p, _)| *p).unwrap_or(0);
        let (hop, _gho) = h_out.device_ptr_mut(&env.stream);
        let nb_g = next_bf.map(|s| s.device_ptr_mut(&env.stream));
        let nbp: u64 = nb_g.as_ref().map(|(p, _)| *p).unwrap_or(0);
        let ir_g = next_ir_out.map(|s| s.device_ptr_mut(&env.stream));
        let irp: u64 = ir_g.as_ref().map(|(p, _)| *p).unwrap_or(0);
        unsafe {
            env.stream
                .launch_builder(&self.fused_glm_write_bias_compact_bf16_fwd)
                .arg(&hbp).arg(&hrp).arg(&glp).arg(&gbp).arg(&wnp)
                .arg(&hop).arg(&nbp).arg(&irp)
                .arg(&nvi).arg(&rpi).arg(&logit_bias).arg(&eps)
                .launch(LaunchConfig {
                    grid_dim: (grid as u32, 1, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                })?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn rmsnorm_bwd_256_to_bf16_f32<
        DY: DevicePtr<f32>,
        X: DevicePtr<f32>,
        W: DevicePtr<f32>,
        R: DevicePtr<f32>,
        DX: DevicePtrMut<bf16>,
        P: DevicePtr<f32> + DevicePtrMut<f32>,
        DW: DevicePtrMut<f32>,
    >(
        &self,
        env: &CudaEnv,
        kernels: &thrive_kernels::KernelBank,
        dy: &DY,
        x: &X,
        w: &W,
        inv_rms: &R,
        dx_bf: &mut DX,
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
        let (xp, _gx) = x.device_ptr(&env.stream);
        let (wp, _gw) = w.device_ptr(&env.stream);
        let (rp, _gr) = inv_rms.device_ptr(&env.stream);
        let (dxp, _gdx) = dx_bf.device_ptr_mut(&env.stream);
        {
            let (pp, _gp) = partials.device_ptr_mut(&env.stream);
            unsafe {
                env.stream
                    .launch_builder(&self.rmsnorm_bwd_256_to_bf16_f32)
                    .arg(&dyp).arg(&xp).arg(&wp).arg(&rp)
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
    pub fn rmsnorm_bwd_256_to_bf16_bf16_x<
        DY: DevicePtr<f32>,
        X: DevicePtr<bf16>,
        W: DevicePtr<f32>,
        R: DevicePtr<f32>,
        DX: DevicePtrMut<bf16>,
        P: DevicePtr<f32> + DevicePtrMut<f32>,
        DW: DevicePtrMut<f32>,
    >(
        &self,
        env: &CudaEnv,
        kernels: &thrive_kernels::KernelBank,
        dy: &DY,
        x_bf: &X,
        w: &W,
        inv_rms: &R,
        dx_bf: &mut DX,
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
        let (xp, _gx) = x_bf.device_ptr(&env.stream);
        let (wp, _gw) = w.device_ptr(&env.stream);
        let (rp, _gr) = inv_rms.device_ptr(&env.stream);
        let (dxp, _gdx) = dx_bf.device_ptr_mut(&env.stream);
        {
            let (pp, _gp) = partials.device_ptr_mut(&env.stream);
            unsafe {
                env.stream
                    .launch_builder(&self.rmsnorm_bwd_256_to_bf16_bf16_x)
                    .arg(&dyp).arg(&xp).arg(&wp).arg(&rp)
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
    pub fn rmsnorm_bwd_256_add_resid_f32<
        DY: DevicePtr<f32>,
        X: DevicePtr<f32>,
        W: DevicePtr<f32>,
        R: DevicePtr<f32>,
        O: DevicePtrMut<f32>,
        P: DevicePtr<f32> + DevicePtrMut<f32>,
        DW: DevicePtrMut<f32>,
    >(
        &self,
        env: &CudaEnv,
        kernels: &thrive_kernels::KernelBank,
        dy: &DY,
        x: &X,
        w: &W,
        inv_rms: &R,
        resid: Option<&CudaSlice<f32>>,
        mask: Option<&CudaSlice<u32>>,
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
        let (dyp, _gdy) = dy.device_ptr(&env.stream);
        let (xp, _gx) = x.device_ptr(&env.stream);
        let (wp, _gw) = w.device_ptr(&env.stream);
        let (rp, _gr) = inv_rms.device_ptr(&env.stream);
        let res_g = resid.map(|s| s.device_ptr(&env.stream));
        let resp: u64 = res_g.as_ref().map(|(p, _)| *p).unwrap_or(0);
        let mk_g = mask.map(|s| s.device_ptr(&env.stream));
        let mkp: u64 = mk_g.as_ref().map(|(p, _)| *p).unwrap_or(0);
        let (op, _go) = out.device_ptr_mut(&env.stream);
        {
            let (pp, _gp) = partials.device_ptr_mut(&env.stream);
            unsafe {
                env.stream
                    .launch_builder(&self.rmsnorm_bwd_256_add_resid_f32)
                    .arg(&dyp).arg(&xp).arg(&wp).arg(&rp)
                    .arg(&resp).arg(&mkp).arg(&op).arg(&pp)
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

    #[allow(clippy::too_many_arguments)]
    pub fn rmsnorm_bwd_256_add_ego_resid_f32<
        DY: DevicePtr<f32>,
        X: DevicePtr<f32>,
        W: DevicePtr<f32>,
        R: DevicePtr<f32>,
        ER: DevicePtr<f32>,
        C2S: DevicePtr<u32>,
        EI: DevicePtr<i32>,
        O: DevicePtrMut<f32>,
        P: DevicePtr<f32> + DevicePtrMut<f32>,
        DW: DevicePtrMut<f32>,
    >(
        &self,
        env: &CudaEnv,
        kernels: &thrive_kernels::KernelBank,
        dy: &DY,
        x: &X,
        w: &W,
        inv_rms: &R,
        ego_resid: &ER,
        compact_to_sample: &C2S,
        ego_compact_idx: &EI,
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
        let (dyp, _gdy) = dy.device_ptr(&env.stream);
        let (xp, _gx) = x.device_ptr(&env.stream);
        let (wp, _gw) = w.device_ptr(&env.stream);
        let (rp, _gr) = inv_rms.device_ptr(&env.stream);
        let (erp, _ger) = ego_resid.device_ptr(&env.stream);
        let (c2sp, _gc2s) = compact_to_sample.device_ptr(&env.stream);
        let (eip, _gei) = ego_compact_idx.device_ptr(&env.stream);
        let (op, _go) = out.device_ptr_mut(&env.stream);
        {
            let (pp, _gp) = partials.device_ptr_mut(&env.stream);
            unsafe {
                env.stream
                    .launch_builder(&self.rmsnorm_bwd_256_add_ego_resid_f32)
                    .arg(&dyp).arg(&xp).arg(&wp).arg(&rp)
                    .arg(&erp).arg(&c2sp).arg(&eip).arg(&op).arg(&pp)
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

    #[allow(clippy::too_many_arguments)]
    pub fn fused_glm_write_bias_bwd_256_to_bf16<
        DHO: DevicePtr<f32>,
        HB: DevicePtr<f32>,
        HR: DevicePtr<f32>,
        GL: DevicePtr<f32>,
        GB: DevicePtr<f32>,
        DHB: DevicePtrMut<f32>,
        DHR: DevicePtrMut<f32>,
        DG: DevicePtrMut<bf16>,
        P: DevicePtr<f32> + DevicePtrMut<f32>,
        DGB: DevicePtrMut<f32>,
    >(
        &self,
        env: &CudaEnv,
        kernels: &thrive_kernels::KernelBank,
        dh_out: &DHO,
        h_before: &HB,
        h_raw: &HR,
        gate_logit_raw: &GL,
        glm_b: &GB,
        dh_before: &mut DHB,
        dh_raw: &mut DHR,
        dgate_bf: &mut DG,
        partials: &mut P,
        dgb: &mut DGB,
        n_valid: usize,
        rows_pad: usize,
        logit_bias: f32,
    ) -> Result<()> {
        if rows_pad == 0 {
            return Ok(());
        }
        let rpb = COMPACT_BWD_RPB;
        let n_blocks_pad = rows_pad.div_ceil(rpb);
        let n_blocks_val = n_valid.div_ceil(rpb);
        let (nvi, rpi, rpbi) = (n_valid as i32, rows_pad as i32, rpb as i32);
        let (dhop, _gdho) = dh_out.device_ptr(&env.stream);
        let (hbp, _ghb) = h_before.device_ptr(&env.stream);
        let (hrp, _ghr) = h_raw.device_ptr(&env.stream);
        let (glp, _ggl) = gate_logit_raw.device_ptr(&env.stream);
        let (gbp, _ggb) = glm_b.device_ptr(&env.stream);
        let (dhbp, _gdhb) = dh_before.device_ptr_mut(&env.stream);
        let (dhrp, _gdhr) = dh_raw.device_ptr_mut(&env.stream);
        let (dgp, _gdg) = dgate_bf.device_ptr_mut(&env.stream);
        {
            let (pp, _gp) = partials.device_ptr_mut(&env.stream);
            unsafe {
                env.stream
                    .launch_builder(&self.fused_glm_write_bias_bwd_256_to_bf16)
                    .arg(&dhop).arg(&hbp).arg(&hrp).arg(&glp).arg(&gbp)
                    .arg(&dhbp).arg(&dhrp).arg(&dgp).arg(&pp)
                    .arg(&nvi).arg(&rpi).arg(&rpbi).arg(&logit_bias)
                    .launch(LaunchConfig {
                        grid_dim: (n_blocks_pad as u32, 1, 1),
                        block_dim: (256, 1, 1),
                        shared_mem_bytes: 0,
                    })?;
            }
        }
        if n_blocks_val > 0 {
            kernels.rmsnorm_dw_reduce(env, partials, dgb, n_blocks_val, 256)?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn fused_glm_write_bias_bwd_256_bf16_to_bf16<
        DHO: DevicePtr<f32>,
        HB: DevicePtr<f32>,
        HR: DevicePtr<f32>,
        GL: DevicePtr<bf16>,
        GB: DevicePtr<f32>,
        DHB: DevicePtrMut<f32>,
        DHR: DevicePtrMut<f32>,
        DG: DevicePtrMut<bf16>,
        P: DevicePtr<f32> + DevicePtrMut<f32>,
        DGB: DevicePtrMut<f32>,
    >(
        &self,
        env: &CudaEnv,
        kernels: &thrive_kernels::KernelBank,
        dh_out: &DHO,
        h_before: &HB,
        h_raw: &HR,
        gate_logit_raw_bf: &GL,
        glm_b: &GB,
        dh_before: &mut DHB,
        dh_raw: &mut DHR,
        dgate_bf: &mut DG,
        partials: &mut P,
        dgb: &mut DGB,
        n_valid: usize,
        rows_pad: usize,
        logit_bias: f32,
    ) -> Result<()> {
        if rows_pad == 0 {
            return Ok(());
        }
        let rpb = COMPACT_BWD_RPB;
        let n_blocks_pad = rows_pad.div_ceil(rpb);
        let n_blocks_val = n_valid.div_ceil(rpb);
        let (nvi, rpi, rpbi) = (n_valid as i32, rows_pad as i32, rpb as i32);
        let (dhop, _gdho) = dh_out.device_ptr(&env.stream);
        let (hbp, _ghb) = h_before.device_ptr(&env.stream);
        let (hrp, _ghr) = h_raw.device_ptr(&env.stream);
        let (glp, _ggl) = gate_logit_raw_bf.device_ptr(&env.stream);
        let (gbp, _ggb) = glm_b.device_ptr(&env.stream);
        let (dhbp, _gdhb) = dh_before.device_ptr_mut(&env.stream);
        let (dhrp, _gdhr) = dh_raw.device_ptr_mut(&env.stream);
        let (dgp, _gdg) = dgate_bf.device_ptr_mut(&env.stream);
        {
            let (pp, _gp) = partials.device_ptr_mut(&env.stream);
            unsafe {
                env.stream
                    .launch_builder(&self.fused_glm_write_bias_bwd_256_bf16_to_bf16)
                    .arg(&dhop).arg(&hbp).arg(&hrp).arg(&glp).arg(&gbp)
                    .arg(&dhbp).arg(&dhrp).arg(&dgp).arg(&pp)
                    .arg(&nvi).arg(&rpi).arg(&rpbi).arg(&logit_bias)
                    .launch(LaunchConfig {
                        grid_dim: (n_blocks_pad as u32, 1, 1),
                        block_dim: (256, 1, 1),
                        shared_mem_bytes: 0,
                    })?;
            }
        }
        if n_blocks_val > 0 {
            kernels.rmsnorm_dw_reduce(env, partials, dgb, n_blocks_val, 256)?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn fused_inkling_bwd_256<
        DHI: DevicePtr<f32>,
        DHG: DevicePtr<f32>,
        HP: DevicePtr<f32>,
        HB: DevicePtr<f32>,
        G1: DevicePtr<f32>,
        G2: DevicePtr<f32>,
        DHO: DevicePtrMut<f32>,
        DHP: DevicePtrMut<f32>,
        P1: DevicePtr<f32> + DevicePtrMut<f32>,
        P2: DevicePtr<f32> + DevicePtrMut<f32>,
        DG1: DevicePtrMut<f32>,
        DG2: DevicePtrMut<f32>,
    >(
        &self,
        env: &CudaEnv,
        kernels: &thrive_kernels::KernelBank,
        dh_in: &DHI,
        dh_from_glm: &DHG,
        h_pre: &HP,
        h_before: &HB,
        g1: &G1,
        g2: &G2,
        dh_out: &mut DHO,
        dh_pre_acc: &mut DHP,
        p1: &mut P1,
        p2: &mut P2,
        dg1: &mut DG1,
        dg2: &mut DG2,
        n_valid: usize,
        has_m_prev: bool,
        overwrite_dh_pre: bool,
    ) -> Result<()> {
        if n_valid == 0 {
            return Ok(());
        }
        let rpb = COMPACT_BWD_RPB;
        let n_blocks = n_valid.div_ceil(rpb);
        let (nvi, rpbi, hmi, owi) = (
            n_valid as i32,
            rpb as i32,
            i32::from(has_m_prev),
            i32::from(overwrite_dh_pre),
        );
        let (dhip, _gdhi) = dh_in.device_ptr(&env.stream);
        let (dhgp, _gdhg) = dh_from_glm.device_ptr(&env.stream);
        let (hpp, _ghp) = h_pre.device_ptr(&env.stream);
        let (hbp, _ghb) = h_before.device_ptr(&env.stream);
        let (g1p, _gg1) = g1.device_ptr(&env.stream);
        let (g2p, _gg2) = g2.device_ptr(&env.stream);
        let (dhop, _gdho) = dh_out.device_ptr_mut(&env.stream);
        let (dhpp, _gdhp) = dh_pre_acc.device_ptr_mut(&env.stream);
        {
            let (p1p, _gp1) = p1.device_ptr_mut(&env.stream);
            let (p2p, _gp2) = p2.device_ptr_mut(&env.stream);
            unsafe {
                env.stream
                    .launch_builder(&self.fused_inkling_bwd_256)
                    .arg(&dhip).arg(&dhgp).arg(&hpp).arg(&hbp)
                    .arg(&g1p).arg(&g2p).arg(&dhop).arg(&dhpp)
                    .arg(&p1p).arg(&p2p)
                    .arg(&nvi).arg(&rpbi).arg(&hmi).arg(&owi)
                    .launch(LaunchConfig {
                        grid_dim: (n_blocks as u32, 1, 1),
                        block_dim: (256, 1, 1),
                        shared_mem_bytes: 0,
                    })?;
            }
        }
        kernels.rmsnorm_dw_reduce(env, p1, dg1, n_blocks, 256)?;
        if has_m_prev {
            kernels.rmsnorm_dw_reduce(env, p2, dg2, n_blocks, 256)?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn fused_attn_post_to_ffn_in_train_bf16_raw<
        XR: DevicePtr<f32>,
        RO: DevicePtr<bf16>,
        W1: DevicePtr<f32>,
        W2: DevicePtr<f32>,
        M: DevicePtr<u32>,
        HM: DevicePtrMut<f32>,
        FI: DevicePtrMut<bf16>,
    >(
        &self,
        env: &CudaEnv,
        x_resid: &XR,
        raw_attn_o_bf: &RO,
        wn_post: &W1,
        wn_ffn_in: &W2,
        valid_mask: &M,
        h_mid_out: &mut HM,
        ffn_in_bf16: &mut FI,
        inv_rms1_out: Option<&mut CudaSlice<f32>>,
        inv_rms2_out: Option<&mut CudaSlice<f32>>,
        rows: usize,
        resid_scale: f32,
        eps: f32,
    ) -> Result<()> {
        if rows == 0 {
            return Ok(());
        }
        let ri = rows as i32;
        let (xrp, _gxr) = x_resid.device_ptr(&env.stream);
        let (rop, _gro) = raw_attn_o_bf.device_ptr(&env.stream);
        let (w1p, _gw1) = wn_post.device_ptr(&env.stream);
        let (w2p, _gw2) = wn_ffn_in.device_ptr(&env.stream);
        let (mp, _gm) = valid_mask.device_ptr(&env.stream);
        let (hmp, _ghm) = h_mid_out.device_ptr_mut(&env.stream);
        let (fip, _gfi) = ffn_in_bf16.device_ptr_mut(&env.stream);
        let r1_g = inv_rms1_out.map(|s| s.device_ptr_mut(&env.stream));
        let r2_g = inv_rms2_out.map(|s| s.device_ptr_mut(&env.stream));
        let r1p: u64 = r1_g.as_ref().map(|(p, _)| *p).unwrap_or(0);
        let r2p: u64 = r2_g.as_ref().map(|(p, _)| *p).unwrap_or(0);
        unsafe {
            env.stream
                .launch_builder(&self.fused_attn_post_to_ffn_in_train_bf16_raw)
                .arg(&xrp).arg(&rop).arg(&w1p).arg(&w2p).arg(&mp)
                .arg(&hmp).arg(&fip).arg(&r1p).arg(&r2p)
                .arg(&ri).arg(&resid_scale).arg(&eps)
                .launch(LaunchConfig {
                    grid_dim: (rows as u32, 1, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                })?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn fused_rmsnorm_resid_mask_train_bf16_raw<
        XR: DevicePtr<f32>,
        RO: DevicePtr<bf16>,
        W: DevicePtr<f32>,
        M: DevicePtr<u32>,
        HO: DevicePtrMut<f32>,
    >(
        &self,
        env: &CudaEnv,
        x_resid: &XR,
        raw_out_bf: &RO,
        wn_post: &W,
        valid_mask: &M,
        h_out: &mut HO,
        inv_rms_out: Option<&mut CudaSlice<f32>>,
        rows: usize,
        resid_scale: f32,
        eps: f32,
    ) -> Result<()> {
        if rows == 0 {
            return Ok(());
        }
        let ri = rows as i32;
        let (xrp, _gxr) = x_resid.device_ptr(&env.stream);
        let (rop, _gro) = raw_out_bf.device_ptr(&env.stream);
        let (wp, _gw) = wn_post.device_ptr(&env.stream);
        let (mp, _gm) = valid_mask.device_ptr(&env.stream);
        let (hop, _gho) = h_out.device_ptr_mut(&env.stream);
        let r_g = inv_rms_out.map(|s| s.device_ptr_mut(&env.stream));
        let rp: u64 = r_g.as_ref().map(|(p, _)| *p).unwrap_or(0);
        unsafe {
            env.stream
                .launch_builder(&self.fused_rmsnorm_resid_mask_train_bf16_raw)
                .arg(&xrp).arg(&rop).arg(&wp).arg(&mp)
                .arg(&hop).arg(&rp)
                .arg(&ri).arg(&resid_scale).arg(&eps)
                .launch(LaunchConfig {
                    grid_dim: (rows as u32, 1, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                })?;
        }
        Ok(())
    }
}
