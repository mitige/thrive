//! GPU-Batched `cublasGemmEx` BF16 Corpus Boss Runner (`<= 4` simultaneously resident bosses,
//! `~145–165 MiB` VRAM) + GPU Legacy Observation Builders (`109, 167, 225, 237, 399, 483`) +
//! GPU `AttentionSharedHead` (`nyxcontinuos-test`) + GPU `SupersonicTacticalBot`.
//!
//! Zero `#include`, zero float atomics, `arch="compute_86"`, `use_fast_math=false`.

use anyhow::{Result, anyhow, ensure};
use cudarc::driver::{CudaFunction, CudaSlice, LaunchConfig, PushKernelArg};
use half::bf16;
use std::collections::HashMap;
use std::sync::Arc;
use std::time::Instant;
use thrive_corpus::{
    ActionMode, ActivationKind, AttentionSharedHead, CorpusModel, LegacyObsKind, LinearLnActBlock,
    NUM_LOOKUP_ACTIONS, PolicyHead, make_lookup_table_90,
};
use thrive_cuda::CudaEnv;
use thrive_sim::{ArenaRunMode, GpuArenaBatch, MAX_CARS_PER_ARENA};

pub const MAX_RESIDENT_BOSSES: usize = 4;
pub const LEGACY_TIMER_STRIDE: usize = 24;

pub const GPU_BOSS_CU: &str = include_str!("kernels/gpu_boss.cu");

struct GpuLnActBlock {
    in_dim: usize,
    out_dim: usize,
    w_bf16: CudaSlice<bf16>,
    bias: CudaSlice<f32>,
    ln_w: CudaSlice<f32>,
    ln_b: CudaSlice<f32>,
}

impl GpuLnActBlock {
    fn from_cpu(env: &CudaEnv, blk: &LinearLnActBlock) -> Result<(Self, usize)> {
        let w_host: Vec<bf16> = blk.weight.iter().map(|&v| bf16::from_f32(v)).collect();
        let bytes = w_host.len() * 2 + blk.out_dim * 3 * 4;
        Ok((
            Self {
                in_dim: blk.in_dim,
                out_dim: blk.out_dim,
                w_bf16: env.stream.clone_htod(&w_host)?,
                bias: env.stream.clone_htod(&blk.bias)?,
                ln_w: env.stream.clone_htod(&blk.ln_weight)?,
                ln_b: env.stream.clone_htod(&blk.ln_bias)?,
            },
            bytes,
        ))
    }
}

struct GpuAttnRefine {
    ff_dim: usize,
    v_w: CudaSlice<bf16>,
    v_b: CudaSlice<f32>,
    out_w: CudaSlice<bf16>,
    out_b: CudaSlice<f32>,
    l1_w: CudaSlice<bf16>,
    l1_b: CudaSlice<f32>,
    l2_w: CudaSlice<bf16>,
    l2_b: CudaSlice<f32>,
    nkv_w: CudaSlice<f32>,
    nkv_b: CudaSlice<f32>,
    nff_w: CudaSlice<f32>,
    nff_b: CudaSlice<f32>,
}

struct GpuAttnThink {
    think_dim: usize,
    exp_w: CudaSlice<bf16>,
    exp_b: CudaSlice<f32>,
    con_w: CudaSlice<bf16>,
    con_b: CudaSlice<f32>,
    norm_w: CudaSlice<f32>,
    norm_b: CudaSlice<f32>,
}

struct GpuAttnTrunk {
    dim: usize,
    q_pre: GpuLnActBlock,
    kv_pre: GpuLnActBlock,
    refines: Vec<GpuAttnRefine>,
    thinks: Vec<GpuAttnThink>,
    post: Option<(CudaSlice<bf16>, CudaSlice<f32>)>,
}

impl GpuAttnTrunk {
    fn from_cpu(env: &CudaEnv, attn: &AttentionSharedHead) -> Result<(Self, usize)> {
        let mut bytes = 0usize;
        let (q_pre, b1) = GpuLnActBlock::from_cpu(env, &attn.query_preprocess)?;
        let (kv_pre, b2) = GpuLnActBlock::from_cpu(env, &attn.kv_preprocess)?;
        bytes += b1 + b2;

        let to_bf = |v: &[f32]| -> Result<(CudaSlice<bf16>, usize)> {
            let h: Vec<bf16> = v.iter().map(|&x| bf16::from_f32(x)).collect();
            let b = h.len() * 2;
            Ok((env.stream.clone_htod(&h)?, b))
        };

        let mut refines = Vec::with_capacity(attn.refinement_blocks.len());
        for r in &attn.refinement_blocks {
            let (v_w, bv) = to_bf(&r.v_weight)?;
            let (out_w, bo) = to_bf(&r.out_proj_w)?;
            let (l1_w, b1) = to_bf(&r.linear1_w)?;
            let (l2_w, b2) = to_bf(&r.linear2_w)?;
            bytes += bv + bo + b1 + b2 + (r.v_bias.len() + r.out_proj_b.len() + r.linear1_b.len() + r.linear2_b.len() + attn.dim * 4) * 4;
            refines.push(GpuAttnRefine {
                ff_dim: r.ff_dim,
                v_w,
                v_b: env.stream.clone_htod(&r.v_bias)?,
                out_w,
                out_b: env.stream.clone_htod(&r.out_proj_b)?,
                l1_w,
                l1_b: env.stream.clone_htod(&r.linear1_b)?,
                l2_w,
                l2_b: env.stream.clone_htod(&r.linear2_b)?,
                nkv_w: env.stream.clone_htod(&r.norm_kv_w)?,
                nkv_b: env.stream.clone_htod(&r.norm_kv_b)?,
                nff_w: env.stream.clone_htod(&r.norm_ff_w)?,
                nff_b: env.stream.clone_htod(&r.norm_ff_b)?,
            });
        }

        let mut thinks = Vec::with_capacity(attn.think_blocks.len());
        for t in &attn.think_blocks {
            let (exp_w, be) = to_bf(&t.expand_w)?;
            let (con_w, bc) = to_bf(&t.contract_w)?;
            bytes += be + bc + (t.expand_b.len() + t.contract_b.len() + attn.dim * 2) * 4;
            thinks.push(GpuAttnThink {
                think_dim: t.think_dim,
                exp_w,
                exp_b: env.stream.clone_htod(&t.expand_b)?,
                con_w,
                con_b: env.stream.clone_htod(&t.contract_b)?,
                norm_w: env.stream.clone_htod(&t.norm_w)?,
                norm_b: env.stream.clone_htod(&t.norm_b)?,
            });
        }

        let post = if let Some((pw, pb)) = &attn.postprocess {
            let (w_bf, bp) = to_bf(pw)?;
            bytes += bp + pb.len() * 4;
            Some((w_bf, env.stream.clone_htod(pb)?))
        } else {
            None
        };

        Ok((
            Self {
                dim: attn.dim,
                q_pre,
                kv_pre,
                refines,
                thinks,
                post,
            },
            bytes,
        ))
    }
}

enum GpuBossTrunk {
    Mlp(Vec<GpuLnActBlock>),
    Attention(GpuAttnTrunk),
}

/// One corpus boss resident in GPU BF16 VRAM (`57.2 MiB` for `requv7-apex`, `14.7 MiB` for `glaze-2s-147b`).
pub struct GpuCorpusBoss {
    pub id: String,
    pub obs_kind: LegacyObsKind,
    pub obs_dim: usize,
    pub out_dim: usize,
    pub is_continuous: bool,
    pub activation: ActivationKind,
    pub max_hidden: usize,
    pub vram_bytes: usize,
    trunk: GpuBossTrunk,
    policy_blocks: Vec<GpuLnActBlock>,
    head_in_dim: usize,
    head_w_bf16: CudaSlice<bf16>,
    head_bias: CudaSlice<f32>,
}

impl GpuCorpusBoss {
    pub fn from_corpus_model(env: &CudaEnv, id: impl Into<String>, model: &CorpusModel) -> Result<Self> {
        let mut vram_bytes = 0usize;
        let mut max_hidden = model.max_hidden;
        let trunk = if let Some(mlp) = model.shared_mlp_blocks() {
            let mut blocks = Vec::with_capacity(mlp.len());
            for blk in mlp {
                let (gb, b) = GpuLnActBlock::from_cpu(env, blk)?;
                vram_bytes += b;
                max_hidden = max_hidden.max(gb.out_dim);
                blocks.push(gb);
            }
            GpuBossTrunk::Mlp(blocks)
        } else if let Some(attn) = model.attention_trunk() {
            let (ga, b) = GpuAttnTrunk::from_cpu(env, attn)?;
            vram_bytes += b;
            for r in &ga.refines {
                max_hidden = max_hidden.max(r.ff_dim);
            }
            for t in &ga.thinks {
                max_hidden = max_hidden.max(t.think_dim);
            }
            GpuBossTrunk::Attention(ga)
        } else {
            return Err(anyhow!("unsupported CorpusModel trunk"));
        };

        let mut policy_blocks = Vec::with_capacity(model.policy_blocks().len());
        for blk in model.policy_blocks() {
            let (gb, b) = GpuLnActBlock::from_cpu(env, blk)?;
            vram_bytes += b;
            max_hidden = max_hidden.max(gb.out_dim);
            policy_blocks.push(gb);
        }

        let (head_in_dim, out_dim, is_continuous, hw, hb) = match model.policy_head() {
            PolicyHead::DiscreteLookup90 { in_dim, weight, bias } => {
                (*in_dim, NUM_LOOKUP_ACTIONS, false, weight.as_slice(), bias.as_slice())
            }
            PolicyHead::NativeContinuous { in_dim, out_dim, weight, bias } => {
                (*in_dim, *out_dim, true, weight.as_slice(), bias.as_slice())
            }
        };
        let hw_bf: Vec<bf16> = hw.iter().map(|&v| bf16::from_f32(v)).collect();
        vram_bytes += hw_bf.len() * 2 + hb.len() * 4;

        Ok(Self {
            id: id.into(),
            obs_kind: model.obs_kind,
            obs_dim: model.obs_dim,
            out_dim,
            is_continuous,
            activation: model.activation,
            max_hidden,
            vram_bytes,
            trunk,
            policy_blocks,
            head_in_dim,
            head_w_bf16: env.stream.clone_htod(&hw_bf)?,
            head_bias: env.stream.clone_htod(hb)?,
        })
    }

    pub fn set_activation(&mut self, act: ActivationKind) {
        self.activation = act;
    }
}

/// Shared zero-allocation GPU scratch workspace for batched boss inference (`<= 20 MiB`).
pub struct BossInferScratch {
    pub max_batch: usize,
    pub max_hidden: usize,
    pub obs_f32: CudaSlice<f32>,
    pub obs_bf16: CudaSlice<bf16>,
    pub buf_a_f32: CudaSlice<f32>,
    pub buf_a_bf16: CudaSlice<bf16>,
    pub buf_b_f32: CudaSlice<f32>,
    pub buf_b_bf16: CudaSlice<bf16>,
    pub attn_q_f32: CudaSlice<f32>,
    pub attn_kv_f32: CudaSlice<f32>,
    pub out_f32: CudaSlice<f32>,
    pub zero_512: CudaSlice<f32>,
}

impl BossInferScratch {
    pub fn new(env: &CudaEnv, max_batch: usize, max_hidden: usize) -> Result<Self> {
        let mh = max_hidden.max(2048);
        Ok(Self {
            max_batch,
            max_hidden: mh,
            obs_f32: env.alloc_f32(max_batch * 512)?,
            obs_bf16: env.alloc_bf16(max_batch * 512)?,
            buf_a_f32: env.alloc_f32(max_batch * mh)?,
            buf_a_bf16: env.alloc_bf16(max_batch * mh)?,
            buf_b_f32: env.alloc_f32(max_batch * mh)?,
            buf_b_bf16: env.alloc_bf16(max_batch * mh)?,
            attn_q_f32: env.alloc_f32(max_batch * 512)?,
            attn_kv_f32: env.alloc_f32(max_batch * 512)?,
            out_f32: env.alloc_f32(max_batch * 96)?,
            zero_512: env.alloc_f32(512)?,
        })
    }
}

/// GPU-Batched Corpus Boss Pool supporting up to `MAX_RESIDENT_BOSSES = 4` simultaneously
/// resident BF16 bosses (`<= 165 MiB` VRAM), LRU eviction, and GPU `SupersonicTacticalBot`.
pub struct GpuCorpusBossPool {
    pub env: Arc<CudaEnv>,
    pub n_arenas: usize,
    pub scratch: BossInferScratch,

    fn_build_obs: CudaFunction,
    fn_bias_ln_act: CudaFunction,
    fn_pre_ln: CudaFunction,
    fn_bias_relu_bf16: CudaFunction,
    fn_bias_resid: CudaFunction,
    fn_bias_inplace: CudaFunction,
    fn_decode: CudaFunction,
    fn_reset_kickoff: CudaFunction,
    fn_set_prev_exec: CudaFunction,
    fn_tactical: CudaFunction,

    lookup_90_dev: CudaSlice<f32>,
    pub prev_actions: CudaSlice<f32>,      // [n_arenas * 6 * 8]
    pub legacy_timers: CudaSlice<f32>,     // [n_arenas * 6 * 24]
    pub last_kickoff_seen: CudaSlice<u32>, // [n_arenas]

    resident: HashMap<String, (u64, GpuCorpusBoss)>,
    lru_clock: u64,
}

impl GpuCorpusBossPool {
    pub fn new(env: Arc<CudaEnv>, n_arenas: usize, max_batch: usize) -> Result<Self> {
        let fn_build_obs = env.load_kernel("gpu_boss", GPU_BOSS_CU, "boss_build_legacy_obs")?;
        let fn_bias_ln_act =
            env.load_kernel("gpu_boss", GPU_BOSS_CU, "boss_bias_ln_act_to_bf16")?;
        let fn_pre_ln = env.load_kernel("gpu_boss", GPU_BOSS_CU, "boss_pre_ln_to_bf16")?;
        let fn_bias_relu_bf16 =
            env.load_kernel("gpu_boss", GPU_BOSS_CU, "boss_add_bias_relu_to_bf16")?;
        let fn_bias_resid =
            env.load_kernel("gpu_boss", GPU_BOSS_CU, "boss_add_bias_resid_f32")?;
        let fn_bias_inplace =
            env.load_kernel("gpu_boss", GPU_BOSS_CU, "boss_add_bias_inplace_f32")?;
        let fn_decode = env.load_kernel("gpu_boss", GPU_BOSS_CU, "boss_decode_to_controls")?;
        let fn_reset_kickoff =
            env.load_kernel("gpu_boss", GPU_BOSS_CU, "boss_handle_kickoff_resets")?;
        let fn_tactical = env.load_kernel("gpu_boss", GPU_BOSS_CU, "boss_tactical_to_controls")?;
        let fn_set_prev_exec =
            env.load_kernel("gpu_boss", GPU_BOSS_CU, "boss_set_prev_from_executed")?;

        let tbl = make_lookup_table_90();
        let mut tbl_flat = Vec::with_capacity(NUM_LOOKUP_ACTIONS * 8);
        for row in &tbl {
            tbl_flat.extend_from_slice(row);
        }
        let lookup_90_dev = env.stream.clone_htod(&tbl_flat)?;

        let n_cars = n_arenas * MAX_CARS_PER_ARENA;
        let scratch = BossInferScratch::new(&env, max_batch, 2048)?;
        let prev_actions = env.alloc_f32(n_cars * 8)?;
        let legacy_timers = env.alloc_f32(n_cars * LEGACY_TIMER_STRIDE)?;
        let last_kickoff_seen = env.alloc_u32(n_arenas)?;
        Ok(Self {
            scratch,
            env,
            n_arenas,
            fn_build_obs,
            fn_bias_ln_act,
            fn_pre_ln,
            fn_bias_relu_bf16,
            fn_bias_resid,
            fn_bias_inplace,
            fn_decode,
            fn_reset_kickoff,
            fn_set_prev_exec,
            fn_tactical,
            lookup_90_dev,
            prev_actions,
            legacy_timers,
            last_kickoff_seen,
            resident: HashMap::new(),
            lru_clock: 0,
        })
    }

    pub fn resident_vram_bytes(&self) -> usize {
        self.resident.values().map(|(_, b)| b.vram_bytes).sum()
    }

    pub fn resident_count(&self) -> usize {
        self.resident.len()
    }

    /// Ensure boss `id` is resident in GPU VRAM (evicting LRU slot if `resident.len() == MAX_RESIDENT_BOSSES`).
    pub fn load_or_get_boss(&mut self, id: &str, model: &CorpusModel) -> Result<()> {
        self.lru_clock += 1;
        if let Some((ts, boss)) = self.resident.get_mut(id) {
            *ts = self.lru_clock;
            boss.set_activation(model.activation);
            return Ok(());
        }
        if self.resident.len() >= MAX_RESIDENT_BOSSES {
            if let Some(oldest_key) = self
                .resident
                .iter()
                .min_by_key(|(_, (ts, _))| *ts)
                .map(|(k, _)| k.clone())
            {
                self.resident.remove(&oldest_key);
            }
        }
        let gpu_boss = GpuCorpusBoss::from_corpus_model(&self.env, id, model)?;
        self.resident.insert(id.to_string(), (self.lru_clock, gpu_boss));
        Ok(())
    }

    pub fn set_boss_activation(&mut self, id: &str, act: ActivationKind) -> Result<()> {
        let (_, boss) = self
            .resident
            .get_mut(id)
            .ok_or_else(|| anyhow!("boss '{id}' not resident in GpuCorpusBossPool"))?;
        boss.set_activation(act);
        Ok(())
    }

    pub fn reset_all_state(&mut self, arenas: &GpuArenaBatch) -> Result<()> {
        let n_cars = self.n_arenas * MAX_CARS_PER_ARENA;
        self.env.stream.memcpy_htod(&vec![0.0_f32; n_cars * 8], &mut self.prev_actions)?;
        self.env
            .stream
            .memcpy_htod(&vec![0.0_f32; n_cars * LEGACY_TIMER_STRIDE], &mut self.legacy_timers)?;
        self.env.stream.memcpy_dtod(&arenas.kickoff_idx, &mut self.last_kickoff_seen)?;
        Ok(())
    }

    pub fn handle_kickoff_resets(&mut self, arenas: &GpuArenaBatch) -> Result<()> {
        let n_i = self.n_arenas as i32;
        let cfg = LaunchConfig {
            grid_dim: (self.n_arenas.div_ceil(128) as u32, 1, 1),
            block_dim: (128, 1, 1),
            shared_mem_bytes: 0,
        };
        unsafe {
            self.env
                .stream
                .launch_builder(&self.fn_reset_kickoff)
                .arg(&n_i)
                .arg(&arenas.kickoff_idx)
                .arg(&mut self.last_kickoff_seen)
                .arg(&mut self.prev_actions)
                .arg(&mut self.legacy_timers)
                .launch(cfg)?;
        }
        Ok(())
    }

    /// DAgger label consistency: overwrite the teacher's stored `prev_action` for
    /// `car_indices[0..n_agents]` with the 90-table row nearest to the controls those cars ACTUALLY
    /// executed (`arenas.car_controls`), using the ground/air state at decision time
    /// (`pre_step_flags`). Call after the physics ticks of a step on student-driven cars only.
    pub fn set_prev_actions_from_executed(
        &mut self,
        arenas: &GpuArenaBatch,
        pre_step_flags: &CudaSlice<u32>,
        car_indices: &CudaSlice<i32>,
        n_agents: usize,
    ) -> Result<()> {
        if n_agents == 0 {
            return Ok(());
        }
        let n_i = n_agents as i32;
        let cfg = LaunchConfig {
            grid_dim: (n_agents.div_ceil(128) as u32, 1, 1),
            block_dim: (128, 1, 1),
            shared_mem_bytes: 0,
        };
        unsafe {
            self.env
                .stream
                .launch_builder(&self.fn_set_prev_exec)
                .arg(&n_i)
                .arg(car_indices)
                .arg(&arenas.car_controls)
                .arg(pre_step_flags)
                .arg(&self.lookup_90_dev)
                .arg(&mut self.prev_actions)
                .launch(cfg)?;
        }
        Ok(())
    }

    fn legacy_kind_id(kind: LegacyObsKind) -> Result<i32> {
        match kind {
            LegacyObsKind::Advanced1v1_109 => Ok(0),
            LegacyObsKind::Advanced2v2_167 => Ok(1),
            LegacyObsKind::AdvancedPadded225 => Ok(2),
            LegacyObsKind::AdvancedPadderGgl237 => Ok(3),
            LegacyObsKind::Coyote399 => Ok(5),
            LegacyObsKind::KairoV3_483 => Ok(7),
            other => Err(anyhow!("GPU legacy obs kind not implemented for {other:?}")),
        }
    }

    fn launch_bias_ln_act_raw(
        env: &CudaEnv,
        fn_bias_ln_act: &CudaFunction,
        y_f32: &mut CudaSlice<f32>,
        blk: &GpuLnActBlock,
        y_bf16: &mut CudaSlice<bf16>,
        batch: usize,
        slope: f32,
    ) -> Result<()> {
        let bi = batch as i32;
        let di = blk.out_dim as i32;
        let cfg = LaunchConfig {
            grid_dim: (batch as u32, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        unsafe {
            env.stream
                .launch_builder(fn_bias_ln_act)
                .arg(y_f32)
                .arg(&blk.bias)
                .arg(&blk.ln_w)
                .arg(&blk.ln_b)
                .arg(y_bf16)
                .arg(&bi)
                .arg(&di)
                .arg(&slope)
                .launch(cfg)?;
        }
        Ok(())
    }

    /// Run a resident GPU corpus boss on `car_indices[0..n_agents]`, writing physical controls
    /// directly into `arenas.car_controls` (zero host roundtrips!).
    /// Optionally also writes the decoded `[n_agents * 8]` thrive-convention actions to `out_thrive_actions`.
    #[allow(clippy::too_many_arguments)]
    pub fn act_boss_on_cars(
        &mut self,
        id: &str,
        arenas: &mut GpuArenaBatch,
        car_indices: &CudaSlice<i32>,
        n_agents: usize,
        mode: ActionMode,
        out_thrive_actions: Option<&mut CudaSlice<f32>>,
    ) -> Result<()> {
        self.run_boss_on_cars_inner(id, arenas, car_indices, n_agents, mode, true, out_thrive_actions)
    }

    /// Query a resident GPU corpus boss on `car_indices[0..n_agents]` and write ONLY `[n_agents * 8]`
    /// thrive-convention actions into `out_thrive_actions` WITHOUT modifying `arenas.car_controls`
    /// (used for on-policy Kickstarting RL auxiliary guidance!).
    #[allow(clippy::too_many_arguments)]
    pub fn query_boss_actions_only(
        &mut self,
        id: &str,
        arenas: &mut GpuArenaBatch,
        car_indices: &CudaSlice<i32>,
        n_agents: usize,
        mode: ActionMode,
        out_thrive_actions: &mut CudaSlice<f32>,
    ) -> Result<()> {
        self.run_boss_on_cars_inner(id, arenas, car_indices, n_agents, mode, false, Some(out_thrive_actions))
    }

    #[allow(clippy::too_many_arguments)]
    fn run_boss_on_cars_inner(
        &mut self,
        id: &str,
        arenas: &mut GpuArenaBatch,
        car_indices: &CudaSlice<i32>,
        n_agents: usize,
        mode: ActionMode,
        write_arena_controls: bool,
        mut out_thrive_actions: Option<&mut CudaSlice<f32>>,
    ) -> Result<()> {
        if n_agents == 0 {
            return Ok(());
        }
        ensure!(n_agents <= self.scratch.max_batch, "n_agents {n_agents} > max_batch {}", self.scratch.max_batch);
        self.lru_clock += 1;
        let (ts, boss) = self
            .resident
            .get_mut(id)
            .ok_or_else(|| anyhow!("boss '{id}' not loaded in GpuCorpusBossPool"))?;
        *ts = self.lru_clock;

        let kind_id = Self::legacy_kind_id(boss.obs_kind)?;
        let obs_dim = boss.obs_dim;
        let out_dim = boss.out_dim;
        let is_cont = boss.is_continuous;
        let slope = boss.activation.negative_slope();

        // 1. Build legacy obs directly on GPU (F32 + BF16)
        {
            let ni = n_agents as i32;
            let odi = obs_dim as i32;
            let cfg = LaunchConfig {
                grid_dim: (n_agents.div_ceil(128) as u32, 1, 1),
                block_dim: (128, 1, 1),
                shared_mem_bytes: 0,
            };
            unsafe {
                self.env
                    .stream
                    .launch_builder(&self.fn_build_obs)
                    .arg(&ni)
                    .arg(car_indices)
                    .arg(&kind_id)
                    .arg(&odi)
                    .arg(&arenas.arena_time)
                    .arg(&arenas.ball_pos)
                    .arg(&arenas.ball_vel)
                    .arg(&arenas.ball_ang)
                    .arg(&arenas.ball_last_touch_car)
                    .arg(&arenas.ball_last_touch_team)
                    .arg(&arenas.pad_respawn_at)
                    .arg(&arenas.car_pos)
                    .arg(&arenas.car_vel)
                    .arg(&arenas.car_rot)
                    .arg(&arenas.car_ang)
                    .arg(&arenas.car_surf_n)
                    .arg(&arenas.car_scalars)
                    .arg(&arenas.car_flags)
                    .arg(&self.prev_actions)
                    .arg(&mut self.legacy_timers)
                    .arg(&mut self.scratch.obs_f32)
                    .arg(&mut self.scratch.obs_bf16)
                    .launch(cfg)?;
            }
        }

        // 2. Forward pass through shared trunk + policy blocks using BF16 Tensor Core GEMMs (100% zero-alloc!)
        let boss = &self.resident.get(id).unwrap().1;
        let env = &self.env;
        let sc = &mut self.scratch;
        let mut cur_in_a = true;

        match &boss.trunk {
            GpuBossTrunk::Mlp(blocks) => {
                let first = &blocks[0];
                env.gemm_bf16_to_f32(
                    false,
                    true,
                    n_agents,
                    first.out_dim,
                    first.in_dim,
                    1.0,
                    &sc.obs_bf16,
                    &first.w_bf16,
                    0.0,
                    &mut sc.buf_a_f32,
                )?;
                Self::launch_bias_ln_act_raw(env, &self.fn_bias_ln_act, &mut sc.buf_a_f32, first, &mut sc.buf_a_bf16, n_agents, slope)?;

                for blk in blocks.iter().skip(1) {
                    if cur_in_a {
                        env.gemm_bf16_to_f32(false, true, n_agents, blk.out_dim, blk.in_dim, 1.0, &sc.buf_a_bf16, &blk.w_bf16, 0.0, &mut sc.buf_b_f32)?;
                        Self::launch_bias_ln_act_raw(env, &self.fn_bias_ln_act, &mut sc.buf_b_f32, blk, &mut sc.buf_b_bf16, n_agents, slope)?;
                    } else {
                        env.gemm_bf16_to_f32(false, true, n_agents, blk.out_dim, blk.in_dim, 1.0, &sc.buf_b_bf16, &blk.w_bf16, 0.0, &mut sc.buf_a_f32)?;
                        Self::launch_bias_ln_act_raw(env, &self.fn_bias_ln_act, &mut sc.buf_a_f32, blk, &mut sc.buf_a_bf16, n_agents, slope)?;
                    }
                    cur_in_a = !cur_in_a;
                }
            }
            GpuBossTrunk::Attention(attn) => {
                let d = attn.dim;
                let bi = n_agents as i32;
                let di = d as i32;
                let cfg_ln = LaunchConfig {
                    grid_dim: (n_agents as u32, 1, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                };
                env.gemm_bf16_to_f32(false, true, n_agents, d, attn.q_pre.in_dim, 1.0, &sc.obs_bf16, &attn.q_pre.w_bf16, 0.0, &mut sc.attn_q_f32)?;
                Self::launch_bias_ln_act_raw(env, &self.fn_bias_ln_act, &mut sc.attn_q_f32, &attn.q_pre, &mut sc.buf_a_bf16, n_agents, slope)?;
                env.gemm_bf16_to_f32(false, true, n_agents, d, attn.kv_pre.in_dim, 1.0, &sc.obs_bf16, &attn.kv_pre.w_bf16, 0.0, &mut sc.attn_kv_f32)?;
                Self::launch_bias_ln_act_raw(env, &self.fn_bias_ln_act, &mut sc.attn_kv_f32, &attn.kv_pre, &mut sc.buf_b_bf16, n_agents, slope)?;

                for (rblk, tblk) in attn.refines.iter().zip(attn.thinks.iter()) {
                    // 1. Pre-LN cross-attn: LN(kv) -> v_proj -> out_proj -> +q
                    unsafe {
                        env.stream.launch_builder(&self.fn_pre_ln)
                            .arg(&sc.attn_kv_f32).arg(&rblk.nkv_w).arg(&rblk.nkv_b)
                            .arg(&mut sc.buf_a_bf16).arg(&bi).arg(&di).launch(cfg_ln)?;
                    }
                    env.gemm_bf16_to_f32(false, true, n_agents, d, d, 1.0, &sc.buf_a_bf16, &rblk.v_w, 0.0, &mut sc.buf_a_f32)?;
                    {
                        let cfg1 = LaunchConfig { grid_dim: ((n_agents * d).div_ceil(256) as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
                        let relu0 = 0i32;
                        unsafe {
                            env.stream.launch_builder(&self.fn_bias_relu_bf16)
                                .arg(&sc.buf_a_f32).arg(&rblk.v_b).arg(&mut sc.buf_b_bf16)
                                .arg(&bi).arg(&di).arg(&relu0).launch(cfg1)?;
                        }
                    }
                    env.gemm_bf16_to_f32(false, true, n_agents, d, d, 1.0, &sc.buf_b_bf16, &rblk.out_w, 0.0, &mut sc.buf_a_f32)?;
                    {
                        let cfg1 = LaunchConfig { grid_dim: ((n_agents * d).div_ceil(256) as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
                        unsafe {
                            env.stream.launch_builder(&self.fn_bias_resid)
                                .arg(&sc.buf_a_f32).arg(&rblk.out_b).arg(&mut sc.attn_q_f32)
                                .arg(&bi).arg(&di).launch(cfg1)?;
                        }
                    }

                    // 2. Pre-LN FFN: LN(q) -> linear1 + ReLU -> linear2 -> +q
                    unsafe {
                        env.stream.launch_builder(&self.fn_pre_ln)
                            .arg(&sc.attn_q_f32).arg(&rblk.nff_w).arg(&rblk.nff_b)
                            .arg(&mut sc.buf_a_bf16).arg(&bi).arg(&di).launch(cfg_ln)?;
                    }
                    let ff = rblk.ff_dim;
                    let ffi = ff as i32;
                    env.gemm_bf16_to_f32(false, true, n_agents, ff, d, 1.0, &sc.buf_a_bf16, &rblk.l1_w, 0.0, &mut sc.buf_a_f32)?;
                    {
                        let cfg1 = LaunchConfig { grid_dim: ((n_agents * ff).div_ceil(256) as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
                        let relu1 = 1i32;
                        unsafe {
                            env.stream.launch_builder(&self.fn_bias_relu_bf16)
                                .arg(&sc.buf_a_f32).arg(&rblk.l1_b).arg(&mut sc.buf_b_bf16)
                                .arg(&bi).arg(&ffi).arg(&relu1).launch(cfg1)?;
                        }
                    }
                    env.gemm_bf16_to_f32(false, true, n_agents, d, ff, 1.0, &sc.buf_b_bf16, &rblk.l2_w, 0.0, &mut sc.buf_a_f32)?;
                    {
                        let cfg1 = LaunchConfig { grid_dim: ((n_agents * d).div_ceil(256) as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
                        unsafe {
                            env.stream.launch_builder(&self.fn_bias_resid)
                                .arg(&sc.buf_a_f32).arg(&rblk.l2_b).arg(&mut sc.attn_q_f32)
                                .arg(&bi).arg(&di).launch(cfg1)?;
                        }
                    }

                    // 3. Pre-LN ThinkBlock: LN(q) -> expand + ReLU -> contract -> +q
                    unsafe {
                        env.stream.launch_builder(&self.fn_pre_ln)
                            .arg(&sc.attn_q_f32).arg(&tblk.norm_w).arg(&tblk.norm_b)
                            .arg(&mut sc.buf_a_bf16).arg(&bi).arg(&di).launch(cfg_ln)?;
                    }
                    let td = tblk.think_dim;
                    let tdi = td as i32;
                    env.gemm_bf16_to_f32(false, true, n_agents, td, d, 1.0, &sc.buf_a_bf16, &tblk.exp_w, 0.0, &mut sc.buf_a_f32)?;
                    {
                        let cfg1 = LaunchConfig { grid_dim: ((n_agents * td).div_ceil(256) as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
                        let relu1 = 1i32;
                        unsafe {
                            env.stream.launch_builder(&self.fn_bias_relu_bf16)
                                .arg(&sc.buf_a_f32).arg(&tblk.exp_b).arg(&mut sc.buf_b_bf16)
                                .arg(&bi).arg(&tdi).arg(&relu1).launch(cfg1)?;
                        }
                    }
                    env.gemm_bf16_to_f32(false, true, n_agents, d, td, 1.0, &sc.buf_b_bf16, &tblk.con_w, 0.0, &mut sc.buf_a_f32)?;
                    {
                        let cfg1 = LaunchConfig { grid_dim: ((n_agents * d).div_ceil(256) as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
                        unsafe {
                            env.stream.launch_builder(&self.fn_bias_resid)
                                .arg(&sc.buf_a_f32).arg(&tblk.con_b).arg(&mut sc.attn_q_f32)
                                .arg(&bi).arg(&di).launch(cfg1)?;
                        }
                    }
                }

                // Optional postprocess or direct convert attn_q_f32 -> buf_a_bf16
                let cfg1 = LaunchConfig { grid_dim: ((n_agents * d).div_ceil(256) as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
                let relu0 = 0i32;
                if let Some((pw, pb)) = &attn.post {
                    unsafe {
                        env.stream.launch_builder(&self.fn_bias_relu_bf16)
                            .arg(&sc.attn_q_f32).arg(&sc.zero_512).arg(&mut sc.buf_b_bf16)
                            .arg(&bi).arg(&di).arg(&relu0).launch(cfg1)?;
                    }
                    env.gemm_bf16_to_f32(false, true, n_agents, d, d, 1.0, &sc.buf_b_bf16, pw, 0.0, &mut sc.buf_a_f32)?;
                    unsafe {
                        env.stream.launch_builder(&self.fn_bias_relu_bf16)
                            .arg(&sc.buf_a_f32).arg(pb).arg(&mut sc.buf_a_bf16)
                            .arg(&bi).arg(&di).arg(&relu0).launch(cfg1)?;
                    }
                } else {
                    unsafe {
                        env.stream.launch_builder(&self.fn_bias_relu_bf16)
                            .arg(&sc.attn_q_f32).arg(&sc.zero_512).arg(&mut sc.buf_a_bf16)
                            .arg(&bi).arg(&di).arg(&relu0).launch(cfg1)?;
                    }
                }
                cur_in_a = true;
            }
        }

        // Policy blocks
        for blk in &boss.policy_blocks {
            if cur_in_a {
                env.gemm_bf16_to_f32(false, true, n_agents, blk.out_dim, blk.in_dim, 1.0, &sc.buf_a_bf16, &blk.w_bf16, 0.0, &mut sc.buf_b_f32)?;
                Self::launch_bias_ln_act_raw(env, &self.fn_bias_ln_act, &mut sc.buf_b_f32, blk, &mut sc.buf_b_bf16, n_agents, slope)?;
            } else {
                env.gemm_bf16_to_f32(false, true, n_agents, blk.out_dim, blk.in_dim, 1.0, &sc.buf_b_bf16, &blk.w_bf16, 0.0, &mut sc.buf_a_f32)?;
                Self::launch_bias_ln_act_raw(env, &self.fn_bias_ln_act, &mut sc.buf_a_f32, blk, &mut sc.buf_a_bf16, n_agents, slope)?;
            }
            cur_in_a = !cur_in_a;
        }

        // Final bare Linear head -> sc.out_f32 [n_agents, out_dim]
        {
            let final_bf16 = if cur_in_a { &sc.buf_a_bf16 } else { &sc.buf_b_bf16 };
            env.gemm_bf16_to_f32(false, true, n_agents, out_dim, boss.head_in_dim, 1.0, final_bf16, &boss.head_w_bf16, 0.0, &mut sc.out_f32)?;
            let bi = n_agents as i32;
            let odi = out_dim as i32;
            let cfg_b = LaunchConfig {
                grid_dim: ((n_agents * out_dim).div_ceil(256) as u32, 1, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            };
            unsafe {
                env.stream.launch_builder(&self.fn_bias_inplace)
                    .arg(&mut sc.out_f32).arg(&boss.head_bias).arg(&bi).arg(&odi).launch(cfg_b)?;
            }
        }

        // 3. Decode logits -> arenas.car_controls + prev_actions (zero host roundtrip!)
        {
            use cudarc::driver::DevicePtrMut;
            let ni = n_agents as i32;
            let odi = out_dim as i32;
            let cont_i = if is_cont { 1i32 } else { 0i32 };
            let eq_i = if mode == ActionMode::ContinuousEqualized { 1i32 } else { 0i32 };
            let cfg_d = LaunchConfig {
                grid_dim: (n_agents.div_ceil(128) as u32, 1, 1),
                block_dim: (128, 1, 1),
                shared_mem_bytes: 0,
            };
            let ctrl_guard = if write_arena_controls {
                Some(arenas.car_controls.device_ptr_mut(&self.env.stream))
            } else {
                None
            };
            let ctrl_ptr: u64 = ctrl_guard.as_ref().map(|(p, _)| *p).unwrap_or(0);
            let out_guard = out_thrive_actions.as_deref_mut().map(|s| s.device_ptr_mut(&self.env.stream));
            let out_ptr: u64 = out_guard.as_ref().map(|(p, _)| *p).unwrap_or(0);
            unsafe {
                self.env
                    .stream
                    .launch_builder(&self.fn_decode)
                    .arg(&ni)
                    .arg(car_indices)
                    .arg(&self.scratch.out_f32)
                    .arg(&odi)
                    .arg(&cont_i)
                    .arg(&eq_i)
                    .arg(&self.lookup_90_dev)
                    .arg(&mut self.prev_actions)
                    .arg(&ctrl_ptr)
                    .arg(&out_ptr)
                    .launch(cfg_d)?;
            }
        }
        Ok(())
    }

    /// Run GPU `SupersonicTacticalBot` on `car_indices[0..n_agents]`, writing directly into `arenas.car_controls`.
    pub fn act_tactical_on_cars(
        &self,
        arenas: &mut GpuArenaBatch,
        car_indices: &CudaSlice<i32>,
        n_agents: usize,
        skill: f32,
    ) -> Result<()> {
        if n_agents == 0 {
            return Ok(());
        }
        let ni = n_agents as i32;
        let cfg = LaunchConfig {
            grid_dim: (n_agents.div_ceil(128) as u32, 1, 1),
            block_dim: (128, 1, 1),
            shared_mem_bytes: 0,
        };
        unsafe {
            self.env
                .stream
                .launch_builder(&self.fn_tactical)
                .arg(&ni)
                .arg(car_indices)
                .arg(&skill)
                .arg(&arenas.arena_time)
                .arg(&arenas.ball_pos)
                .arg(&arenas.ball_vel)
                .arg(&arenas.pad_respawn_at)
                .arg(&arenas.car_pos)
                .arg(&arenas.car_vel)
                .arg(&arenas.car_rot)
                .arg(&arenas.car_scalars)
                .arg(&arenas.car_flags)
                .arg(&mut arenas.car_controls)
                .launch(cfg)?;
        }
        Ok(())
    }
}

/// Summary of a GPU-batched regulation match series (symmetric Blue/Orange side-swapped pairs!).
#[derive(Debug, Clone)]
pub struct GpuMatchSeriesResult {
    pub a_id: String,
    pub b_id: String,
    pub n_games: usize,
    pub team_size: usize,
    pub match_secs: f32,
    pub a_wins: usize,
    pub b_wins: usize,
    pub draws: usize,
    pub a_goals: u64,
    pub b_goals: u64,
    pub a_win_rate: f64,
    pub wilson_ci95: (f64, f64),
    pub wall_secs: f64,
}

pub fn wilson_ci_95(wins: f64, total: f64) -> (f64, f64) {
    if total <= 0.0 {
        return (0.0, 1.0);
    }
    let z = 1.959963984540054_f64;
    let p = (wins / total).clamp(0.0, 1.0);
    let denom = 1.0 + z * z / total;
    let center = (p + z * z / (2.0 * total)) / denom;
    let half = z * ((p * (1.0 - p) + z * z / (4.0 * total)) / total).sqrt() / denom;
    ((center - half).clamp(0.0, 1.0), (center + half).clamp(0.0, 1.0))
}

/// Competitor specification for GPU-batched regulation match series.
pub enum GpuCompetitor<'a> {
    CorpusBoss {
        model: &'a CorpusModel,
        tick_skip: usize,
        mode: ActionMode,
    },
    Tactical {
        skill: f32,
        tick_skip: usize,
    },
}

/// Run `n_games` parallel regulation + sudden-death OT matches on GPU between two competitors
/// (`n_games` even: half have A=Blue/B=Orange, half have A=Orange/B=Blue with distinct kickoff seeds!).
#[allow(clippy::too_many_arguments)]
pub fn gpu_run_competitor_series(
    env: Arc<CudaEnv>,
    a_id: &str,
    a_comp: GpuCompetitor<'_>,
    b_id: &str,
    b_comp: GpuCompetitor<'_>,
    n_games: usize,
    team_size: usize,
    match_secs: f32,
    seed: u64,
) -> Result<GpuMatchSeriesResult> {
    let t0 = Instant::now();
    let n_games = n_games.max(2);
    let half = n_games / 2;
    let ts = team_size.clamp(1, 3) as u32;

    let mut arenas = GpuArenaBatch::new(
        env.clone(),
        &vec![ts; n_games],
        &vec![ArenaRunMode::RegulationMatch; n_games],
        match_secs,
        1.0,
        seed,
    )?;
    let max_agents = n_games * (ts as usize);
    let mut pool = GpuCorpusBossPool::new(env.clone(), n_games, max_agents)?;
    if let GpuCompetitor::CorpusBoss { model, .. } = &a_comp {
        pool.load_or_get_boss("boss_a", model)?;
    }
    if let GpuCompetitor::CorpusBoss { model, .. } = &b_comp {
        pool.load_or_get_boss("boss_b", model)?;
    }
    pool.reset_all_state(&arenas)?;

    let mut a_cars = Vec::with_capacity(max_agents);
    let mut b_cars = Vec::with_capacity(max_agents);
    for g in 0..n_games {
        let a_is_blue = g < half;
        for s in 0..(ts as usize) {
            let blue_c = (g * MAX_CARS_PER_ARENA + s) as i32;
            let orange_c = (g * MAX_CARS_PER_ARENA + 3 + s) as i32;
            if a_is_blue {
                a_cars.push(blue_c);
                b_cars.push(orange_c);
            } else {
                b_cars.push(blue_c);
                a_cars.push(orange_c);
            }
        }
    }
    let d_a_cars = env.stream.clone_htod(&a_cars)?;
    let d_b_cars = env.stream.clone_htod(&b_cars)?;

    let a_skip = match &a_comp {
        GpuCompetitor::CorpusBoss { tick_skip, .. } | GpuCompetitor::Tactical { tick_skip, .. } => (*tick_skip).max(1),
    };
    let b_skip = match &b_comp {
        GpuCompetitor::CorpusBoss { tick_skip, .. } | GpuCompetitor::Tactical { tick_skip, .. } => (*tick_skip).max(1),
    };
    let max_ticks = ((match_secs + 120.0) * 120.0) as usize;

    for tick in 0..max_ticks {
        if tick % 2 == 0 {
            pool.handle_kickoff_resets(&arenas)?;
        }
        if tick % a_skip == 0 {
            match &a_comp {
                GpuCompetitor::CorpusBoss { mode, .. } => {
                    pool.act_boss_on_cars("boss_a", &mut arenas, &d_a_cars, a_cars.len(), *mode, None)?;
                }
                GpuCompetitor::Tactical { skill, .. } => {
                    pool.act_tactical_on_cars(&mut arenas, &d_a_cars, a_cars.len(), *skill)?;
                }
            }
        }
        if tick % b_skip == 0 {
            match &b_comp {
                GpuCompetitor::CorpusBoss { mode, .. } => {
                    pool.act_boss_on_cars("boss_b", &mut arenas, &d_b_cars, b_cars.len(), *mode, None)?;
                }
                GpuCompetitor::Tactical { skill, .. } => {
                    pool.act_tactical_on_cars(&mut arenas, &d_b_cars, b_cars.len(), *skill)?;
                }
            }
        }
        arenas.step_ticks(1)?;

        if tick >= (match_secs * 120.0) as usize && tick % 480 == 0 {
            let done = env.stream.clone_dtoh(&arenas.match_done)?;
            if done.iter().all(|&d| d != 0) {
                break;
            }
        }
    }
    env.sync()?;

    let scores = env.stream.clone_dtoh(&arenas.scores)?;
    let mut a_wins = 0usize;
    let mut b_wins = 0usize;
    let mut draws = 0usize;
    let mut a_goals = 0u64;
    let mut b_goals = 0u64;
    for g in 0..n_games {
        let bs = scores[g * 2] as u64;
        let os = scores[g * 2 + 1] as u64;
        let (ag, bg) = if g < half { (bs, os) } else { (os, bs) };
        a_goals += ag;
        b_goals += bg;
        if ag > bg {
            a_wins += 1;
        } else if bg > ag {
            b_wins += 1;
        } else {
            draws += 1;
        }
    }
    let eff = a_wins as f64 + 0.5 * draws as f64;
    let wr = eff / n_games as f64;
    let ci = wilson_ci_95(eff, n_games as f64);
    Ok(GpuMatchSeriesResult {
        a_id: a_id.to_string(),
        b_id: b_id.to_string(),
        n_games,
        team_size: ts as usize,
        match_secs,
        a_wins,
        b_wins,
        draws,
        a_goals,
        b_goals,
        a_win_rate: wr,
        wilson_ci95: ci,
        wall_secs: t0.elapsed().as_secs_f64(),
    })
}

/// Run `n_games` parallel regulation + sudden-death OT matches on GPU between two corpus models.
#[allow(clippy::too_many_arguments)]
pub fn gpu_run_boss_series(
    env: Arc<CudaEnv>,
    a_id: &str,
    a_model: &CorpusModel,
    a_tick_skip: usize,
    b_id: &str,
    b_model: &CorpusModel,
    b_tick_skip: usize,
    n_games: usize,
    team_size: usize,
    match_secs: f32,
    seed: u64,
) -> Result<GpuMatchSeriesResult> {
    let a_mode = if a_model.is_continuous() {
        ActionMode::ContinuousEqualized
    } else {
        ActionMode::DiscreteArgmax
    };
    let b_mode = if b_model.is_continuous() {
        ActionMode::ContinuousEqualized
    } else {
        ActionMode::DiscreteArgmax
    };
    gpu_run_competitor_series(
        env,
        a_id,
        GpuCompetitor::CorpusBoss {
            model: a_model,
            tick_skip: a_tick_skip,
            mode: a_mode,
        },
        b_id,
        GpuCompetitor::CorpusBoss {
            model: b_model,
            tick_skip: b_tick_skip,
            mode: b_mode,
        },
        n_games,
        team_size,
        match_secs,
        seed,
    )
}

/// Run a 100-game (50 distinct 180°-symmetric side-swapped pairs) GPU calibration of
/// `LeakyReLU(0.01)` vs `ReLU` for a corpus boss so it runs at its verified peak strength!
pub fn gpu_calibrate_activation_100_games(
    env: Arc<CudaEnv>,
    bot_id: &str,
    base_model: &CorpusModel,
    team_size: usize,
    match_secs: f32,
    tick_skip: usize,
    seed: u64,
) -> Result<(ActivationKind, GpuMatchSeriesResult)> {
    let mut m_leaky = base_model.clone();
    m_leaky.set_activation(ActivationKind::LEAKY_DEFAULT);
    let mut m_relu = base_model.clone();
    m_relu.set_activation(ActivationKind::ReLU);

    let res = gpu_run_boss_series(
        env,
        &format!("{bot_id}[leaky]"),
        &m_leaky,
        tick_skip,
        &format!("{bot_id}[relu]"),
        &m_relu,
        tick_skip,
        100,
        team_size,
        match_secs,
        seed,
    )?;
    let winner = if res.a_wins > res.b_wins || (res.a_wins == res.b_wins && res.a_goals > res.b_goals) {
        ActivationKind::LEAKY_DEFAULT
    } else {
        ActivationKind::ReLU
    };
    Ok((winner, res))
}
