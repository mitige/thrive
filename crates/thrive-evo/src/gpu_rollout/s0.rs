//! Stage S0 high-SSL teacher distillation (`gpu_run_s0_distillation`) and Gate G1 audit
//! (`gpu_audit_g1_checkpoint`).

use anyhow::{Result, ensure};
use cudarc::driver::{LaunchConfig, PushKernelArg};
use serde::{Deserialize, Serialize};
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;
use thrive_brain::{
    ACTOR_BIN, ACTOR_CONT, ACTOR_OUT, BrainHeadGradients, BrainInputBatch, BrainOptimizer,
    CRITIC_BINS, CRITIC_SIGMA, CRITIC_V_MAX, CRITIC_V_MIN, CheckpointRing, D_MODEL, DecodedAction,
    GpuBrain, InferScratch, LineageMetadata, LoopControl, MergedLoopWeights, WORLD_AUX_DIM,
    WORLD_PRED_DIM, decode_actor_output, save_bf16_checkpoint,
};
use thrive_choice::{
    BehaviorClass, MirrorAntecedentInput, NeuralSelfMirror, binary_bernoulli_kl, sigmoid,
    verify_zero_leakage_shuffled_labels,
};
use thrive_corpus::{ActionMode, CorpusModel};
use thrive_cuda::CudaEnv;
use thrive_kernels::KernelBank;
use thrive_math::SplitMix64;
use thrive_sim::{ArenaRunMode, GpuArenaBatch, MAX_CARS_PER_ARENA};

use crate::gpu_boss::GpuCorpusBossPool;
use crate::gpu_obs_motor::GpuVisionMotorBatch;

use super::eval::{GpuBrainEvalReport, gpu_eval_brain_vs_opponent};
use super::kernels::GpuRolloutOps;
use super::nvml_vram_used_mib;
use super::rollout::{
    GpuBrainOpponent, GpuMinibatchScratch, GpuRolloutBuffer, collect_team_car_indices,
    curriculum_mix_team_sizes,
};

/// S0 distillation keeps the legacy reward kernel path (no exact-Slater state is maintained here).
const SLATER_EXACT_OFF: i32 = 0;

// =========================================================================
// Stage S0: GPU-Resident High-SSL Distillation & World-Model Lock (Gate G1)
// =========================================================================

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct GpuS0Config {
    pub n_arenas: usize,              // e.g. 512 mixed 70% 2v2 / 20% 1v1 / 10% 3v3
    pub steps_per_chunk: usize,       // e.g. 48 steps -> ~46.7k transitions/chunk
    pub total_chunks: usize,          // e.g. 44 chunks -> >= 2,054,000 transitions!
    pub dagger_start_chunk: usize,    // e.g. 28 (second phase mixes live Profile::elite() DAgger!)
    pub dagger_student_prob: f32,     // e.g. 0.40 on DAgger chunks
    pub tick_skip: usize,             // 8 ticks = 15 Hz canonical decision rate
    pub minibatch_size: usize,        // e.g. 256
    pub updates_per_chunk: usize,     // e.g. 120 grad updates/chunk (~5,280 updates total)
    pub lr_start: f32,                // e.g. 4e-4 cosine -> 8e-5
    pub lr_end: f32,
    pub k_train: usize,               // e.g. 2 (with distributed K in 1..=4)
    pub eval_games_vs_supersonic: usize, // e.g. 40 full 5-min 2v2 matches
    pub eval_match_secs: f32,         // 300.0 (full 5-min regulation + OT!)
    pub seed: u64,
    // ---- S0-XL long-horizon DAgger controls (defaults reproduce the original short S0 run) ----
    /// Run the strength probe (vs supersonic / pluto / kairo) every N chunks.
    pub mid_eval_every_chunks: usize,
    pub mid_eval_games: usize,
    pub mid_eval_secs: f32,
    /// DAgger label consistency: query the teacher with the student's ACTUALLY executed previous
    /// action (nearest 90-table row) on student-driven cars instead of its own phantom previous label.
    pub student_prev_action: bool,
    /// Explicit chunk at which the late (high student share + deterministic tail) DAgger phase starts.
    pub late_dagger_start_chunk: Option<usize>,
    /// Crash-resumable rolling lineage checkpoints every N chunks (0 = disabled).
    pub rolling_ckpt_every_chunks: usize,
    pub rolling_ckpt_dir: Option<PathBuf>,
    /// Parent lineage node every rolling checkpoint is chained to (the `--resume` checkpoint).
    pub rolling_parent: Option<LineageMetadata>,
}

impl Default for GpuS0Config {
    fn default() -> Self {
        Self {
            n_arenas: 512,
            steps_per_chunk: 48,
            total_chunks: 44, // 44 * 48 * 973 = 2,054,976 transitions!
            dagger_start_chunk: 28,
            dagger_student_prob: 0.40,
            tick_skip: 8,
            minibatch_size: 256,
            updates_per_chunk: 120,
            lr_start: 4.5e-4,
            lr_end: 8.0e-5,
            k_train: 2,
            eval_games_vs_supersonic: 40,
            eval_match_secs: 300.0,
            seed: 0x5060_2026,
            student_prev_action: false,
            mid_eval_every_chunks: 8,
            mid_eval_games: 16,
            mid_eval_secs: 60.0,
            late_dagger_start_chunk: None,
            rolling_ckpt_every_chunks: 0,
            rolling_ckpt_dir: None,
            rolling_parent: None,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GpuS0Report {
    pub transitions_harvested: u64,
    pub gradient_updates: u64,
    pub initial_actor_loss: f32,
    pub final_actor_loss: f32,
    pub final_wm_loss: f32,
    pub final_critic_loss: f32,
    pub world_model_cosine: f32,
    pub world_model_pred_std_min: f32,
    pub mirror_heldout_acc: f32,
    pub mirror_shuffled_acc: f32,
    pub mirror_ks5_passed: bool,
    pub vs_supersonic_eval: GpuBrainEvalReport,
    pub g1_passed: bool,
    pub wall_secs: f64,
    pub harvest_events_per_sec: f64,
    pub peak_vram_mib: f64,
    pub checkpoint_sha256: String,
    pub checkpoint_bytes: u64,
}

/// Honest per-channel imitation diagnostics (student `actor_g` mean vs teacher label) accumulated on
/// the sampled-metric minibatches of one chunk: 3-class agreement + mean abs error on the analog axes,
/// precision / recall / base-rate on the masked binary buttons.
#[derive(Debug, Clone, Default)]
struct ImitDiag {
    rows: f64,
    cont_abs: [f64; 5],
    cont_acc: [f64; 5],
    bin_n: [f64; 3],
    bin_pos: [f64; 3],
    bin_tp: [f64; 3],
    bin_fp: [f64; 3],
    bin_fn: [f64; 3],
}

impl ImitDiag {
    fn class3(v: f32) -> i8 {
        if v > 0.5 {
            1
        } else if v < -0.5 {
            -1
        } else {
            0
        }
    }

    fn accumulate(&mut self, actor: &[f32], tgt_cont: &[f32], tgt_bin: &[f32], bin_mask: &[u32], b: usize) {
        let stride = 2 * ACTOR_CONT + ACTOR_BIN;
        let sp = |x: f32| if x > 20.0 { x } else { x.exp().ln_1p() };
        for r in 0..b {
            let a = &actor[r * stride..(r + 1) * stride];
            for i in 0..5 {
                let al = sp(a[2 * i]) + 1.0;
                let be = sp(a[2 * i + 1]) + 1.0;
                let v_s = (2.24 * (al / (al + be)) - 1.12).clamp(-1.0, 1.0);
                let v_t = (2.24 * tgt_cont[r * ACTOR_CONT + i] - 1.12).clamp(-1.0, 1.0);
                self.cont_abs[i] += f64::from((v_s - v_t).abs());
                if Self::class3(v_s) == Self::class3(v_t) {
                    self.cont_acc[i] += 1.0;
                }
            }
            for j in 0..3 {
                if bin_mask[r * ACTOR_BIN + j] == 0 {
                    continue;
                }
                let pred = a[2 * ACTOR_CONT + j] >= 0.0;
                let pos = tgt_bin[r * ACTOR_BIN + j] > 0.5;
                self.bin_n[j] += 1.0;
                match (pred, pos) {
                    (true, true) => {
                        self.bin_tp[j] += 1.0;
                        self.bin_pos[j] += 1.0;
                    }
                    (true, false) => self.bin_fp[j] += 1.0,
                    (false, true) => {
                        self.bin_fn[j] += 1.0;
                        self.bin_pos[j] += 1.0;
                    }
                    (false, false) => {}
                }
            }
        }
        self.rows += b as f64;
    }

    fn summary(&self) -> String {
        if self.rows < 1.0 {
            return String::new();
        }
        let n = self.rows;
        let acc: Vec<String> = self.cont_acc.iter().map(|v| format!("{:.2}", v / n)).collect();
        let mae: Vec<String> = self.cont_abs.iter().map(|v| format!("{:.2}", v / n)).collect();
        let mut s = format!(" | imit thr/str/pit/yaw/rol acc={} mae={}", acc.join("/"), mae.join("/"));
        for (j, name) in ["jmp", "bst", "hb"].iter().enumerate() {
            let prec = self.bin_tp[j] / (self.bin_tp[j] + self.bin_fp[j]).max(1.0);
            let rec = self.bin_tp[j] / (self.bin_tp[j] + self.bin_fn[j]).max(1.0);
            let base = 100.0 * self.bin_pos[j] / self.bin_n[j].max(1.0);
            s.push_str(&format!(" {name} P/R={prec:.2}/{rec:.2}({base:.1}%)"));
        }
        s
    }
}

type MirrorSample = (MirrorAntecedentInput, BehaviorClass, f32, f32);

/// Hybrid Bernoulli + unit-variance continuous mean KL surrogate `KL(p || q) >= 0` for real `pass_kl`.
fn actor_pair_kl(p: &DecodedAction, q: &DecodedAction) -> f32 {
    let bin_kl = binary_bernoulli_kl(&p.bin_probs, &q.bin_probs);
    let mut cont_sq = 0.0_f32;
    for i in 0..ACTOR_CONT {
        let d = p.cont_mean[i] - q.cont_mean[i];
        cont_sq += d * d;
    }
    let total = bin_kl + 0.5 * cont_sq;
    if total.is_finite() { total.max(0.0) } else { 0.0 }
}

/// Deterministic stratified arena-grouped 80/20 mask guaranteeing NO arena appears in both train and val.
fn build_arena_val_mask(
    n_arenas: usize,
    blue_cars_h: &[i32],
    val_farm_start: usize,
    val_stall_start: usize,
    seed: u64,
) -> Vec<bool> {
    let mut mask = vec![false; n_arenas];
    let farm_arena = blue_cars_h
        .get(val_farm_start)
        .map(|&c| (c as usize) / MAX_CARS_PER_ARENA)
        .unwrap_or(n_arenas)
        .min(n_arenas);
    let stall_arena = blue_cars_h
        .get(val_stall_start)
        .map(|&c| (c as usize) / MAX_CARS_PER_ARENA)
        .unwrap_or(n_arenas)
        .min(n_arenas);
    let mut rng = SplitMix64::new(seed ^ 0xA8E4_A517);
    for (lo, hi) in [
        (0usize, farm_arena),
        (farm_arena, stall_arena),
        (stall_arena, n_arenas),
    ] {
        if hi <= lo {
            continue;
        }
        let mut ids: Vec<usize> = (lo..hi).collect();
        for i in (1..ids.len()).rev() {
            let j = (rng.next_u64() as usize) % (i + 1);
            ids.swap(i, j);
        }
        let n_val = if ids.len() >= 2 {
            (ids.len() / 5).max(1)
        } else {
            0
        };
        for &a in ids.iter().take(n_val) {
            mask[a] = true;
        }
    }
    mask
}

/// Deterministic reservoir insert so capped class buckets span all arenas and timesteps uniformly.
fn push_mirror_reservoir(
    bkt: &mut Vec<MirrorSample>,
    seen: &mut usize,
    cap: usize,
    item: MirrorSample,
    rng: &mut SplitMix64,
) {
    *seen += 1;
    if bkt.len() < cap {
        bkt.push(item);
    } else {
        let j = (rng.next_u64() as usize) % *seen;
        if j < cap {
            bkt[j] = item;
        }
    }
}

/// Train detached `NeuralSelfMirror` on balanced arena-grouped 80/20 splits and run `KS-5`
/// shuffled-label verification directly on the actual collected `(mirror_train, mirror_val)` set
/// (requiring held-out shuffled accuracy strictly in `[0.22, 0.28]`).
fn train_and_audit_mirror_g1(
    mirror: &mut NeuralSelfMirror,
    train_buckets: &[Vec<MirrorSample>; 4],
    val_buckets: &[Vec<MirrorSample>; 4],
    n_val_arenas: usize,
    seed: u64,
) -> (f32, f32, bool) {
    let per_cls_tr = train_buckets.iter().map(Vec::len).min().unwrap_or(0).min(1400);
    let per_cls_va = val_buckets.iter().map(Vec::len).min().unwrap_or(0).min(400);
    if per_cls_tr == 0 || per_cls_va == 0 {
        println!(
            "  [S0 Mirror G1] BLOCKED insufficient class coverage (val_arenas={} tr_lens={:?} va_lens={:?})",
            n_val_arenas,
            train_buckets.each_ref().map(Vec::len),
            val_buckets.each_ref().map(Vec::len),
        );
        return (0.0, 0.0, false);
    }

    let mut mirror_train = Vec::with_capacity(per_cls_tr * 4);
    let mut mirror_val = Vec::with_capacity(per_cls_va * 4);
    for (tr_bkt, va_bkt) in train_buckets.iter().zip(val_buckets.iter()) {
        mirror_train.extend(tr_bkt.iter().take(per_cls_tr).cloned());
        mirror_val.extend(va_bkt.iter().take(per_cls_va).cloned());
    }

    let mut rng = SplitMix64::new(seed ^ 0x5E1F_4040);
    let mut order: Vec<usize> = (0..mirror_train.len()).collect();
    let base_lr = mirror.lr;
    let base_wd = mirror.weight_decay;
    // Scale `weight_decay` alongside `lr` because `NeuralSelfMirror::observe_and_update` applies
    // `1 - weight_decay` per sample directly (unscaled wd inflates effective regularization by
    // 1 / lr_mult at the end of cosine decay and shrinks the linear softmax weights toward zero).
    const MIRROR_PASSES: usize = 44;
    for pass in 0..MIRROR_PASSES {
        let t = pass as f32 / (MIRROR_PASSES.saturating_sub(1).max(1)) as f32;
        let cos_m = 0.5 * (1.0 + (std::f32::consts::PI * t).cos());
        let lr_mult = 0.15 + 0.85 * cos_m;
        mirror.lr = base_lr * lr_mult;
        mirror.weight_decay = base_wd * lr_mult;
        for i in (1..order.len()).rev() {
            let j = (rng.next_u64() as usize) % (i + 1);
            order.swap(i, j);
        }
        for &idx in &order {
            let (inp, cls, vp, vc) = &mirror_train[idx];
            let _ = mirror.observe_and_update(inp, *cls, &inp.drives, *vp, *vc);
        }
    }
    mirror.lr = base_lr;
    mirror.weight_decay = base_wd;
    let m_ok = mirror_val
        .iter()
        .filter(|(inp, cls, _, _)| mirror.predict(inp).pred_class == *cls)
        .count();
    let mirror_heldout_acc = m_ok as f32 / mirror_val.len() as f32;

    // KS-5 shuffled-label control directly on the actual collected arena-grouped dataset
    // using the EXACT same cosine-annealed SGD & weight-decay schedule as the true-label probe.
    const N_SHUF_TRIALS: usize = 5;
    let mut shuf_hits = 0usize;
    let mut shuf_total = 0usize;
    let base_tr_labels: Vec<BehaviorClass> = mirror_train.iter().map(|s| s.1).collect();
    let base_va_labels: Vec<BehaviorClass> = mirror_val.iter().map(|s| s.1).collect();
    for trial in 0..N_SHUF_TRIALS {
        let t_seed = seed ^ 0x55AA_1357 ^ (trial as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        let mut s_rng = SplitMix64::new(t_seed);
        let mut tr_labels = base_tr_labels.clone();
        for i in (1..tr_labels.len()).rev() {
            let j = (s_rng.next_u64() as usize) % (i + 1);
            tr_labels.swap(i, j);
        }
        let mut va_labels = base_va_labels.clone();
        for i in (1..va_labels.len()).rev() {
            let j = (s_rng.next_u64() as usize) % (i + 1);
            va_labels.swap(i, j);
        }
        let mut shuf_mirror = NeuralSelfMirror::new(t_seed.wrapping_add(1), base_lr);
        for pass in 0..MIRROR_PASSES {
            let t = pass as f32 / (MIRROR_PASSES.saturating_sub(1).max(1)) as f32;
            let cos_m = 0.5 * (1.0 + (std::f32::consts::PI * t).cos());
            let lr_mult = 0.15 + 0.85 * cos_m;
            shuf_mirror.lr = base_lr * lr_mult;
            shuf_mirror.weight_decay = base_wd * lr_mult;
            for i in (1..order.len()).rev() {
                let j = (s_rng.next_u64() as usize) % (i + 1);
                order.swap(i, j);
            }
            for &idx in &order {
                let (inp, _, vp, vc) = &mirror_train[idx];
                let _ = shuf_mirror.observe_and_update(inp, tr_labels[idx], &inp.drives, *vp, *vc);
            }
        }
        for (i, (inp, _, _, _)) in mirror_val.iter().enumerate() {
            if shuf_mirror.predict(inp).pred_class == va_labels[i] {
                shuf_hits += 1;
            }
            shuf_total += 1;
        }
    }
    let data_shuffled_acc = shuf_hits as f32 / shuf_total.max(1) as f32;
    let synth_ks5 = verify_zero_leakage_shuffled_labels(seed ^ 0x55AA);
    let ks5_passed = (0.22..=0.28).contains(&data_shuffled_acc) && synth_ks5.passed;
    println!(
        "  [S0 Mirror G1] val_arenas={} tr={}/cls va={}/cls | heldout_acc={:.4} | ks5_data_shuf={:.4} ks5_synth_shuf={:.4} pass={}",
        n_val_arenas,
        per_cls_tr,
        per_cls_va,
        mirror_heldout_acc,
        data_shuffled_acc,
        synth_ks5.shuffled_label_accuracy,
        ks5_passed
    );
    (mirror_heldout_acc, data_shuffled_acc, ks5_passed)
}

/// Stage `S0` GPU-Resident High-SSL Distillation + `DAgger` + Cerebellar World-Model Lock +
/// Zero-Leakage `NeuralSelfMirror` Pretraining (`>= 2,000,000` smooth cubic-spline transitions!).
#[allow(clippy::too_many_arguments)]
pub fn gpu_run_s0_distillation(
    env: Arc<CudaEnv>,
    kernels: &KernelBank,
    brain: &mut GpuBrain,
    optim: &mut BrainOptimizer,
    mirror: &mut NeuralSelfMirror,
    teachers: &[(String, &CorpusModel, ActionMode)],
    cfg: &GpuS0Config,
    checkpoint_path: &Path,
) -> Result<(GpuS0Report, LineageMetadata)> {
    ensure!(!teachers.is_empty(), "gpu_run_s0_distillation requires at least 1 calibrated SSL teacher boss");
    let t0 = Instant::now();
    let ops = GpuRolloutOps::new(&env)?;
    let mut rng = SplitMix64::new(cfg.seed);

    let team_sizes = curriculum_mix_team_sizes(cfg.n_arenas);
    let (blue_cars_h, orange_cars_h) = collect_team_car_indices(&team_sizes);
    let b_agents = blue_cars_h.len();
    let n_orange = orange_cars_h.len();
    let blue_cars_d = env.stream.clone_htod(&blue_cars_h)?;
    let orange_cars_d = env.stream.clone_htod(&orange_cars_h)?;

    let mut arenas = GpuArenaBatch::new_curriculum_mix(env.clone(), cfg.n_arenas, 45.0, cfg.seed)?;
    // DIAGNOSTIC-ONLY switches (never used for lineage training; the run aborts before any checkpoint):
    //   THRIVE_S0_DIAG=1              -> print teacher-label chatter statistics per chunk
    //   THRIVE_S0_DIAG_MACHINE_OBS=1  -> build zero-lag omniscient `Profile::machine()` observations to
    //                                    measure how much of the imitation error is perceptual.
    let diag_labels = std::env::var_os("THRIVE_S0_DIAG").is_some();
    let diag_machine_obs = std::env::var_os("THRIVE_S0_DIAG_MACHINE_OBS").is_some();
    //   THRIVE_S0_DIAG_FREEZE_AFTER=N -> stop harvesting after N chunks and keep training on the frozen
    //                                    ring (overfit sanity test: can the student fit a FIXED dataset?)
    //   THRIVE_S0_DIAG_TRUE_PREV=1    -> in teacher arenas, let the student SEE the teacher's true previous
    //                                    action (no anti-copycat randomisation) to measure how much of the
    //                                    imitation error is the hidden `prev_action` input of the teacher.
    let diag_true_prev = std::env::var_os("THRIVE_S0_DIAG_TRUE_PREV").is_some();
    let diag_freeze_after: Option<usize> = std::env::var("THRIVE_S0_DIAG_FREEZE_AFTER")
        .ok()
        .and_then(|v| v.parse().ok())
        .map(|n: usize| n.max(1));
    let obs_elite = !diag_machine_obs;
    let mut vm = GpuVisionMotorBatch::new(env.clone(), &arenas, obs_elite, cfg.seed ^ 0xE117)?;
    let mut ctrl_mask_zero = vec![0u32; cfg.n_arenas * MAX_CARS_PER_ARENA];
    let mut ctrl_mask_blue = vec![0u32; cfg.n_arenas * MAX_CARS_PER_ARENA];
    for &c in &blue_cars_h {
        ctrl_mask_blue[c as usize] = 1;
    }

    let mut boss_pool = GpuCorpusBossPool::new(env.clone(), cfg.n_arenas, b_agents.max(n_orange))?;
    // Pre-load up to 4 top teachers into VRAM
    for (id, model, _) in teachers.iter().take(4) {
        boss_pool.load_or_get_boss(id, model)?;
    }

    // GPU BF16 Ring Replay Buffer (3 slots for >=512 arenas, 4 slots otherwise -> <= 7.2 GiB total NVML VRAM!)
    // Eliminates catastrophic forgetting across kickoffs, midgame, aerials, defense, and DAgger!
    let t_steps = cfg.steps_per_chunk;
    let max_ring = if cfg.n_arenas >= 256 { 3usize } else { 4usize };
    let ring_slots = max_ring.min(cfg.total_chunks.max(1));
    let mut buf = GpuRolloutBuffer::new(&env, ring_slots * t_steps, b_agents)?;
    let mut mb_sc = GpuMinibatchScratch::new(&env, cfg.minibatch_size)?;
    let mut brain_in = BrainInputBatch::alloc_empty(&env, b_agents)?;
    let mut mirror_x = env.alloc_u32(b_agents)?;
    let mut infer_sc = InferScratch::new(&env, b_agents)?;
    let mut merged = MergedLoopWeights::new(&env)?;

    // Precompute progressive DAgger masks (mid 30% student arenas, late up to 65% student arenas!)
    // so S0 trains heavily on genuine closed-loop Profile::elite() student states supervised by glaze!
    let dagger_arenas_mid = ((cfg.n_arenas as f32 * 0.30).round() as usize).clamp(1, cfg.n_arenas);
    let dagger_arenas_late = ((cfg.n_arenas as f32 * cfg.dagger_student_prob.clamp(0.30, 1.0)).round() as usize)
        .clamp(dagger_arenas_mid, cfg.n_arenas);
    let mut ctrl_mask_mid = vec![0u32; cfg.n_arenas * MAX_CARS_PER_ARENA];
    let mut ctrl_mask_late = vec![0u32; cfg.n_arenas * MAX_CARS_PER_ARENA];
    let (mut n_student_mid, mut n_student_late) = (0usize, 0usize);
    for &c in &blue_cars_h {
        let a = (c as usize) / MAX_CARS_PER_ARENA;
        if a < dagger_arenas_mid {
            ctrl_mask_mid[c as usize] = 1;
            n_student_mid += 1;
        }
        if a < dagger_arenas_late {
            ctrl_mask_late[c as usize] = 1;
            n_student_late += 1;
        }
    }
    let student_cars_mid_d = env.stream.clone_htod(&blue_cars_h[0..n_student_mid])?;
    let student_cars_late_d = env.stream.clone_htod(&blue_cars_h[0..n_student_late])?;
    let _ = ctrl_mask_blue;

    // Staging buffers for 3-tap teacher smoothing & pre-step snapshots
    let mut prev_ball_pv = env.alloc_f32(cfg.n_arenas * 6)?;
    let mut prev_kick = env.alloc_u32(cfg.n_arenas)?;
    let mut prev_touch_car = env.stream.alloc_zeros::<i32>(cfg.n_arenas)?;
    let mut prev_car_pvb = env.alloc_f32(cfg.n_arenas * MAX_CARS_PER_ARENA * 7)?;
    let mut prev_car_flags = env.alloc_u32(cfg.n_arenas * MAX_CARS_PER_ARENA)?;
    let mut teacher_ctrl8 = env.alloc_f32(b_agents * 8)?;
    let mut raw_ctrl_tb = env.alloc_f32(t_steps * b_agents * 8)?;
    let mut mir_tb = env.stream.alloc_zeros::<u8>(t_steps * b_agents)?;
    let mut cam_hint_tb = env.alloc_f32(t_steps * b_agents * 3)?;
    let mut step_cont_mask = env.alloc_f32(b_agents * ACTOR_CONT)?;
    let mut step_bin_mask = env.alloc_f32(b_agents * ACTOR_BIN)?;
    let mut step_rew_h = env.alloc_f32(b_agents)?;
    let mut step_rew_g = env.alloc_f32(b_agents)?;
    let mut step_done = env.alloc_f32(b_agents)?;
    let mut step_wm_mask = env.alloc_f32(b_agents)?;
    let mut step_act_dt = env.alloc_f32(b_agents * WORLD_AUX_DIM)?;
    let mut step_wm_tgt = env.alloc_f32(b_agents * WORLD_PRED_DIM)?;
    let mut step_beh_cls = env.alloc_u32(b_agents)?;
    let mut dummy_cont_u01 = env.stream.clone_htod(&vec![0.5_f32; b_agents * ACTOR_CONT])?;
    let mut dummy_bin_taken = env.alloc_f32(b_agents * ACTOR_BIN)?;
    let dummy_logp = env.alloc_f32(b_agents)?;
    let mut prev_kick_z = env.alloc_u32(cfg.n_arenas)?;
    env.stream.memcpy_dtod(&arenas.kickoff_idx, &mut prev_kick_z)?;

    let dt_ev = cfg.tick_skip as f32 / 120.0;
    let total_updates_planned = (cfg.total_chunks * cfg.updates_per_chunk).max(1);
    let mut global_update = 0usize;
    let mut total_harvested = 0u64;
    let mut harvest_wall = 0.0_f64;
    let mut initial_actor_loss = 0.0_f32;
    let mut final_actor_loss = 0.0_f32;
    let mut final_wm_loss = 0.0_f32;
    let mut final_critic_loss = 0.0_f32;
    let mut peak_vram_mib = nvml_vram_used_mib(&env);
    let chunk_rows = t_steps * b_agents;
    let mut rolling_written: Vec<(usize, PathBuf)> = Vec::new();

    for chunk in 0..cfg.total_chunks {
        let th0 = Instant::now();
        let frozen = diag_freeze_after.is_some_and(|n| chunk >= n);
        let ring_slot = chunk % ring_slots;
        let t_offset = ring_slot * t_steps;
        // Blue ALWAYS imitates consistent #1 apex teacher teachers[0] (ZERO multi-bot mode averaging!),
        // while Orange rotates across ALL high-SSL corpus opponents so trajectories cover every matchup!
        let (blue_id, blue_model, blue_mode) = &teachers[0];
        let t_orange_idx = chunk % teachers.len();
        let (orange_id, orange_model, orange_mode) = &teachers[t_orange_idx];
        boss_pool.load_or_get_boss(blue_id, blue_model)?;
        boss_pool.load_or_get_boss(orange_id, orange_model)?;

        // Reset every 8 chunks (8 * 48 = 384 steps = 25.6s!) so the ring buffer covers BOTH crisp kickoffs
        // AND full open-play midgame, low-boost rotations, aerials, backboard clears, and sustained rallies!
        if chunk % 8 == 0 {
            arenas.reset_all(cfg.seed ^ ((chunk as u64).wrapping_mul(0x9E37_79B9)))?;
            vm.reinit(&arenas, obs_elite, cfg.seed ^ (chunk as u64 + 17))?;
            boss_pool.reset_all_state(&arenas)?;
            brain.ops.zero_f32(&env, &mut brain_in.z_prev, b_agents * D_MODEL)?;
            env.stream.memcpy_dtod(&arenas.kickoff_idx, &mut prev_kick_z)?;
        }

        let late_dagger_start = if let Some(lds) = cfg.late_dagger_start_chunk {
            lds.max(cfg.dagger_start_chunk)
        } else if cfg.dagger_start_chunk == 0 {
            0
        } else {
            ((cfg.total_chunks * 55) / 100).max(cfg.dagger_start_chunk)
        };
        let is_late_dagger = chunk >= late_dagger_start;
        let is_dagger = chunk >= cfg.dagger_start_chunk;
        let (student_arena_end, n_student_blue, student_blue_cars_d_ref) = if is_late_dagger {
            (dagger_arenas_late as i32, n_student_late, &student_cars_late_d)
        } else if is_dagger {
            (dagger_arenas_mid as i32, n_student_mid, &student_cars_mid_d)
        } else {
            (0i32, 0usize, &student_cars_mid_d)
        };
        // Refresh merged BF16 inference weights EVERY chunk so live CfC z_prev & DAgger use current policy!
        merged.refresh_from_brain(&env, kernels, brain, cfg.k_train)?;
        if is_late_dagger {
            vm.set_controlled_mask(&ctrl_mask_late)?;
        } else if is_dagger {
            vm.set_controlled_mask(&ctrl_mask_mid)?;
        } else {
            ctrl_mask_zero.fill(0);
            vm.set_controlled_mask(&ctrl_mask_zero)?;
        }

        for t in 0..(if frozen { 0 } else { t_steps }) {
            boss_pool.handle_kickoff_resets(&arenas)?;
            ops.zero_z_on_kickoff(
                &env,
                &blue_cars_d,
                &arenas.kickoff_idx,
                &prev_kick_z,
                &mut brain_in.z_prev,
                b_agents,
            )?;
            env.stream.memcpy_dtod(&arenas.kickoff_idx, &mut prev_kick_z)?;

            // 1. Update Profile::elite() 110° FOV vision & build canonical 28-entity obs!
            vm.update_vision_and_build_obs(
                &arenas,
                &blue_cars_d,
                b_agents,
                dt_ev,
                0,
                &mut brain_in,
                &mut mirror_x,
            )?;

            // 2. Snapshot pre-step arena & car state
            {
                let na = cfg.n_arenas as i32;
                let gcfg = LaunchConfig {
                    grid_dim: (cfg.n_arenas.div_ceil(128) as u32, 1, 1),
                    block_dim: (128, 1, 1),
                    shared_mem_bytes: 0,
                };
                unsafe {
                    env.stream
                        .launch_builder(&ops.fn_snapshot_prev)
                        .arg(&na)
                        .arg(&arenas.ball_pos)
                        .arg(&arenas.ball_vel)
                        .arg(&arenas.kickoff_idx)
                        .arg(&arenas.ball_last_touch_car)
                        .arg(&arenas.car_pos)
                        .arg(&arenas.car_vel)
                        .arg(&arenas.car_scalars)
                        .arg(&arenas.car_flags)
                        .arg(&mut prev_ball_pv)
                        .arg(&mut prev_kick)
                        .arg(&mut prev_touch_car)
                        .arg(&mut prev_car_pvb)
                        .arg(&mut prev_car_flags)
                        .launch(gcfg)?;
                }
            }

            // 3. Always run live BF16 merged forward_infer so CfC z_prev carries real recurrent state!
            brain.forward_infer_merged(&env, kernels, &merged, &brain_in, cfg.k_train, false, &mut infer_sc)?;

            // 4. Query calibrated #1 apex teacher on ALL Blue cars (getting exact thrive-convention 8-d labels!)
            //    and write teacher controls into arenas.car_controls (for teacher arenas >= student_arena_end).
            boss_pool.act_boss_on_cars(
                blue_id,
                &mut arenas,
                &blue_cars_d,
                b_agents,
                *blue_mode,
                Some(&mut teacher_ctrl8),
            )?;
            // Query Orange SSL boss
            boss_pool.act_boss_on_cars(
                orange_id,
                &mut arenas,
                &orange_cars_d,
                n_orange,
                *orange_mode,
                None,
            )?;

            // Record teacher controls + smart active-camera target + ActionMask.
            // Anti-causal-confusion: teacher arenas apply 75% zero-dropout + +-0.25 jitter to motor_meta[0..8];
            // DAgger student arenas (0..student_arena_end) keep genuine 120 Hz Profile::elite() motor_meta!
            {
                let bi = b_agents as i32;
                let ti = t as i32;
                // `-1` selects the kernel's exact-teacher-sync mode (true prev action in the student's obs).
                let rec_arena_end = if diag_true_prev && !is_dagger { -1i32 } else { student_arena_end };
                let step_seed = (chunk as u32)
                    .wrapping_mul(2654435761u32)
                    .wrapping_add((t as u32).wrapping_mul(40503u32))
                    ^ (cfg.seed as u32);
                let gcfg = LaunchConfig {
                    grid_dim: (b_agents.div_ceil(128) as u32, 1, 1),
                    block_dim: (128, 1, 1),
                    shared_mem_bytes: 0,
                };
                unsafe {
                    env.stream
                        .launch_builder(&ops.fn_rec_s0_teacher)
                        .arg(&bi)
                        .arg(&ti)
                        .arg(&rec_arena_end)
                        .arg(&step_seed)
                        .arg(&blue_cars_d)
                        .arg(&mirror_x)
                        .arg(&arenas.arena_time)
                        .arg(&arenas.ball_pos)
                        .arg(&arenas.car_pos)
                        .arg(&arenas.car_vel)
                        .arg(&arenas.car_scalars)
                        .arg(&arenas.car_flags)
                        .arg(&vm.cam_state)
                        .arg(&teacher_ctrl8)
                        .arg(&mut vm.motor_meta)
                        .arg(&mut raw_ctrl_tb)
                        .arg(&mut mir_tb)
                        .arg(&mut cam_hint_tb)
                        .arg(&mut step_cont_mask)
                        .arg(&mut step_bin_mask)
                        .launch(gcfg)?;
                }
            }

            if is_dagger && n_student_blue > 0 {
                // Continuous full-arena Profile::elite() DAgger on prefix arenas 0..student_arena_end!
                // Final 30% of chunks run deterministic mean policy matching exact evaluation!
                let late_det = chunk * 10 >= cfg.total_chunks * 7;
                let stoch = !late_det && ((chunk % 2) == 1);
                vm.sample_actor_to_motor(
                    &arenas,
                    student_blue_cars_d_ref,
                    n_student_blue,
                    &infer_sc.actor_g_out,
                    &mirror_x,
                    stoch,
                    false,
                    None,
                )?;
            }

            // 5. Advance exact 120 Hz physics, delay ring, and student motor (ONLY on student arenas!)
            arenas.clear_step_events()?;
            for _ in 0..cfg.tick_skip {
                vm.push_delay_ring(&arenas)?;
                if is_dagger && n_student_blue > 0 {
                    vm.step_motor_tick(&mut arenas)?;
                }
                arenas.step_ticks(1)?;
            }

            if cfg.student_prev_action && is_dagger && n_student_blue > 0 {
                boss_pool.set_prev_actions_from_executed(
                    &arenas,
                    &prev_car_flags,
                    student_blue_cars_d_ref,
                    n_student_blue,
                )?;
            }

            // 6. Convert EXACT executed arena car_controls -> canonical cont_u01/bin for World Model act_dt!
            {
                let bi = b_agents as i32;
                let gcfg = LaunchConfig {
                    grid_dim: (b_agents.div_ceil(128) as u32, 1, 1),
                    block_dim: (128, 1, 1),
                    shared_mem_bytes: 0,
                };
                unsafe {
                    env.stream
                        .launch_builder(&ops.fn_arena_ctrl_to_act)
                        .arg(&bi)
                        .arg(&blue_cars_d)
                        .arg(&arenas.car_controls)
                        .arg(&vm.motor_meta)
                        .arg(&mirror_x)
                        .arg(&mut dummy_cont_u01)
                        .arg(&mut dummy_bin_taken)
                        .launch(gcfg)?;
                }
            }

            // 7. Compute rewards, 20-d canonical world-model delta targets, and antecedent BehaviorClass
            //    (zeroing infer_sc.z_t on goal/kickoff resets!)
            {
                let bi = b_agents as i32;
                let stg = 1i32;
                let trp = 0i32;
                let exp = 0i32;
                let one = 1.0_f32;
                let zero = 0.0_f32;
                let gcfg = LaunchConfig {
                    grid_dim: (b_agents.div_ceil(128) as u32, 1, 1),
                    block_dim: (128, 1, 1),
                    shared_mem_bytes: 0,
                };
                unsafe {
                    env.stream
                        .launch_builder(&ops.fn_rewards_wm)
                        .arg(&bi)
                        .arg(&blue_cars_d)
                        .arg(&mirror_x)
                        .arg(&dt_ev)
                        .arg(&stg)
                        .arg(&trp)
                        .arg(&exp)
                        .arg(&one)
                        .arg(&one)
                        .arg(&one)
                        .arg(&zero)
                        .arg(&prev_ball_pv)
                        .arg(&prev_kick)
                        .arg(&prev_touch_car)
                        .arg(&prev_car_pvb)
                        .arg(&prev_car_flags)
                        .arg(&arenas.ball_pos)
                        .arg(&arenas.ball_vel)
                        .arg(&arenas.step_goal_event)
                        .arg(&arenas.kickoff_idx)
                        .arg(&arenas.match_done)
                        .arg(&arenas.ball_last_touch_car)
                        .arg(&arenas.car_pos)
                        .arg(&arenas.car_vel)
                        .arg(&arenas.car_rot)
                        .arg(&arenas.car_scalars)
                        .arg(&arenas.car_flags)
                        .arg(&arenas.car_events)
                        .arg(&dummy_cont_u01)
                        .arg(&dummy_bin_taken)
                        .arg(&mut step_rew_h)
                        .arg(&mut step_rew_g)
                        .arg(&mut step_done)
                        .arg(&mut step_wm_mask)
                        .arg(&mut step_act_dt)
                        .arg(&mut step_wm_tgt)
                        .arg(&mut step_beh_cls)
                        .arg(&mut infer_sc.z_t)
                        .arg(&mut vm.homeostatic_drives)
                        .arg(&SLATER_EXACT_OFF)
                        .arg(&arenas.pad_respawn_at)
                        .arg(&arenas.arena_time)
                        .launch(gcfg)?;
                }
            }

            // 8. Pack step (t_offset + t) into 4-slot GPU BF16 Ring Replay Buffer!
            {
                let bi = b_agents as i32;
                let ti = (t_offset + t) as i32;
                let gcfg = LaunchConfig {
                    grid_dim: (b_agents as u32, 1, 1),
                    block_dim: (128, 1, 1),
                    shared_mem_bytes: 0,
                };
                unsafe {
                    env.stream
                        .launch_builder(&ops.fn_pack_step)
                        .arg(&bi)
                        .arg(&ti)
                        .arg(&brain_in.x_in)
                        .arg(&brain_in.entity_types)
                        .arg(&brain_in.valid_mask)
                        .arg(&brain_in.z_prev)
                        .arg(&infer_sc.h_ego)
                        .arg(&brain_in.dt_e)
                        .arg(&dummy_cont_u01)
                        .arg(&dummy_cont_u01)
                        .arg(&step_cont_mask)
                        .arg(&dummy_bin_taken)
                        .arg(&step_bin_mask)
                        .arg(&dummy_logp)
                        .arg(&dummy_logp)
                        .arg(&infer_sc.v_proxy)
                        .arg(&infer_sc.v_canon)
                        .arg(&step_rew_h)
                        .arg(&step_rew_g)
                        .arg(&step_done)
                        .arg(&step_wm_mask)
                        .arg(&step_act_dt)
                        .arg(&step_wm_tgt)
                        .arg(&step_beh_cls)
                        .arg(&mut buf.x_bf16)
                        .arg(&mut buf.types_u8)
                        .arg(&mut buf.mask_u8)
                        .arg(&mut buf.z_bf16)
                        .arg(&mut buf.hego_bf16)
                        .arg(&mut buf.dt)
                        .arg(&mut buf.cont_u01)
                        .arg(&mut buf.prev_mu)
                        .arg(&mut buf.cont_mask_u8)
                        .arg(&mut buf.bin_taken)
                        .arg(&mut buf.bin_mask_u8)
                        .arg(&mut buf.logp_h)
                        .arg(&mut buf.logp_g)
                        .arg(&mut buf.v_proxy)
                        .arg(&mut buf.v_canon)
                        .arg(&mut buf.rew_h)
                        .arg(&mut buf.rew_g)
                        .arg(&mut buf.done)
                        .arg(&mut buf.wm_mask)
                        .arg(&mut buf.act_dt)
                        .arg(&mut buf.wm_tgt)
                        .arg(&mut buf.beh_cls)
                        .launch(gcfg)?;
                }
            }

            // 9. Advance recurrent CfC state z_prev <- z_t (already zeroed on goals/kickoffs!)
            env.stream.memcpy_dtod(
                &infer_sc.z_t.slice(0..b_agents * D_MODEL),
                &mut brain_in.z_prev,
            )?;
        }

        // Write crisp flip-preserving smoothed teacher targets directly into ring slot `t_offset`!
        if !frozen {
            let total = t_steps * b_agents;
            let (ti, bi, toff) = (t_steps as i32, b_agents as i32, t_offset as i32);
            let gcfg = LaunchConfig {
                grid_dim: (total.div_ceil(256) as u32, 1, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            };
            unsafe {
                env.stream
                    .launch_builder(&ops.fn_smooth_3tap)
                    .arg(&ti)
                    .arg(&bi)
                    .arg(&toff)
                    .arg(&raw_ctrl_tb)
                    .arg(&mir_tb)
                    .arg(&buf.done)
                    .arg(&cam_hint_tb)
                    .arg(&mut buf.cont_u01)
                    .arg(&mut buf.bin_taken)
                    .launch(gcfg)?;
            }
        }

        // Compute discounted canonical & habit Monte-Carlo/xG returns for this ring slot!
        if !frozen {
            let zero_boot = env.alloc_f32(b_agents)?;
            buf.compute_dual_ct_gae_slot(&env, kernels, &ops, t_offset, t_steps, &zero_boot, &zero_boot, 0.95, false)?;
            total_harvested += chunk_rows as u64;
        }
        env.sync()?;
        if diag_labels && !frozen && (chunk + 1) % 4 == 0 {
            let raw = env.stream.clone_dtoh(&raw_ctrl_tb)?;
            let cls = |v: f32| if v > 0.5 { 1i8 } else if v < -0.5 { -1 } else { 0 };
            let (mut pairs, mut steer_chg, mut steer_flip, mut thr_chg, mut jmp_chg, mut d_steer) =
                (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
            let (mut rows, mut steer_mid, mut thr_mid) = (0.0_f64, 0.0_f64, 0.0_f64);
            for t in 0..t_steps {
                for b in 0..b_agents {
                    let c1 = &raw[(t * b_agents + b) * 8..(t * b_agents + b) * 8 + 8];
                    rows += 1.0;
                    if c1[1].abs() > 0.1 && c1[1].abs() < 0.9 {
                        steer_mid += 1.0;
                    }
                    if c1[0].abs() > 0.1 && c1[0].abs() < 0.9 {
                        thr_mid += 1.0;
                    }
                    if t + 1 < t_steps {
                        let c2 = &raw[((t + 1) * b_agents + b) * 8..((t + 1) * b_agents + b) * 8 + 8];
                        pairs += 1.0;
                        d_steer += f64::from((c2[1] - c1[1]).abs());
                        if cls(c1[1]) != cls(c2[1]) {
                            steer_chg += 1.0;
                        }
                        if cls(c1[1]) * cls(c2[1]) == -1 {
                            steer_flip += 1.0;
                        }
                        if cls(c1[0]) != cls(c2[0]) {
                            thr_chg += 1.0;
                        }
                        if (c1[5] > 0.5) != (c2[5] > 0.5) {
                            jmp_chg += 1.0;
                        }
                    }
                }
            }
            println!(
                "  [S0 DIAG labels] machine_obs={} | steer class-change/step={:.3} sign-flip/step={:.3} mean|dsteer|={:.3} | thr change={:.3} | jump toggle={:.3} | analog-mid frac steer={:.3} thr={:.3}",
                diag_machine_obs,
                steer_chg / pairs.max(1.0),
                steer_flip / pairs.max(1.0),
                d_steer / pairs.max(1.0),
                thr_chg / pairs.max(1.0),
                jmp_chg / pairs.max(1.0),
                steer_mid / rows.max(1.0),
                thr_mid / rows.max(1.0)
            );
        }
        harvest_wall += th0.elapsed().as_secs_f64();

        // Shuffle & stream mini-batches uniformly across ALL filled slots of the 4-slot GPU Ring Replay Buffer!
        let filled_chunks = diag_freeze_after.map_or(chunk + 1, |n| (chunk + 1).min(n));
        let filled_rows = (filled_chunks.min(ring_slots)) * chunk_rows;
        let mut perm: Vec<i32> = (0..filled_rows as i32).collect();
        let mut cursor = perm.len();
        let mut chunk_act_sum = 0.0_f64;
        let mut chunk_wm_sum = 0.0_f64;
        let mut chunk_cr_sum = 0.0_f64;
        let mut chunk_cnt = 0usize;
        let mut imit = ImitDiag::default();

        let n_mb = cfg.updates_per_chunk.max(1);
        let warmup_steps = (total_updates_planned / 20).clamp(50, 250);
        for u in 0..n_mb {
            if cursor + cfg.minibatch_size > perm.len() {
                for i in (1..perm.len()).rev() {
                    let j = (rng.next_u64() as usize) % (i + 1);
                    perm.swap(i, j);
                }
                cursor = 0;
            }
            let start = cursor;
            cursor += cfg.minibatch_size;
            mb_sc.gather_from(&env, &ops, &buf, &perm[start..start + cfg.minibatch_size])?;

            // Linear warmup + Cosine LR schedule + Geiping distributed-K in [1, k_train+1]
            let lr = if global_update < warmup_steps {
                let wf = (global_update + 1) as f32 / warmup_steps as f32;
                cfg.lr_start * (0.1 + 0.9 * wf)
            } else {
                let prog = ((global_update - warmup_steps) as f64
                    / (total_updates_planned.saturating_sub(warmup_steps)).max(1) as f64)
                    .clamp(0.0, 1.0);
                let cos_f = 0.5 * (1.0 + (std::f64::consts::PI * prog).cos());
                cfg.lr_end + (cfg.lr_start - cfg.lr_end) * (cos_f as f32)
            };
            let k_step = if u % 4 == 0 {
                (cfg.k_train + 1).min(4)
            } else {
                cfg.k_train
            };

            brain.params.zero_grad(&env, &brain.ops)?;
            let trace = brain.forward(&env, kernels, &mb_sc.input, LoopControl::fixed(k_step))?;
            let wm_trace = brain.forward_world_model(&env, kernels, &trace.h_ego, &mb_sc.act_dt, cfg.minibatch_size)?;

            let inv_b = 1.0 / cfg.minibatch_size as f32;
            // Full 6-axis Beta NLL + Strong Mean MSE + Class-Balanced Binary BCE on BOTH actors
            // (supervises exact pitch=yaw=roll=0 on ground so Profile::elite() stick_norm never false-flicks
            //  and ticks 1..7 after jump launch cleanly! actor_g gets 1.0x trunk; actor_h detached from trunk!)
            ops.s0_beta_bce_loss_grad(
                &env,
                &trace.actor_h_out,
                &mb_sc.cont_u01,
                &mb_sc.bin_taken,
                &mb_sc.bin_mask,
                0.75 * inv_b,
                0.012,
                false,
                &mut mb_sc.d_actor_h,
                &mut mb_sc.loss_tmp,
                cfg.minibatch_size,
            )?;
            let sample_metrics = (u % 32 == 0) || (u + 1 == n_mb);
            let act_loss = if sample_metrics {
                let act_l_h = env.stream.clone_dtoh(&mb_sc.loss_tmp)?;
                act_l_h.iter().map(|&v| v as f64).sum::<f64>() / cfg.minibatch_size as f64
            } else {
                0.0
            };

            ops.s0_beta_bce_loss_grad(
                &env,
                &trace.actor_g_out,
                &mb_sc.cont_u01,
                &mb_sc.bin_taken,
                &mb_sc.bin_mask,
                1.0 * inv_b,
                0.012,
                false,
                &mut mb_sc.d_actor_g,
                &mut mb_sc.loss_tmp,
                cfg.minibatch_size,
            )?;
            if sample_metrics {
                let ag_h = env.stream.clone_dtoh(&trace.actor_g_out)?;
                let tc_h = env.stream.clone_dtoh(&mb_sc.cont_u01)?;
                let tb_h = env.stream.clone_dtoh(&mb_sc.bin_taken)?;
                let bm_h = env.stream.clone_dtoh(&mb_sc.bin_mask)?;
                imit.accumulate(&ag_h, &tc_h, &tb_h, &bm_h, cfg.minibatch_size);
            }

            // Cerebellar World-Model MSE loss (10.0x head / 0.35x trunk locks held-out wm_cos >= 0.95 cleanly!)
            ops.world_model_mse_grad(
                &env,
                &wm_trace.pred,
                &mb_sc.wm_tgt,
                &mb_sc.wm_mask,
                10.0 * inv_b,
                &mut mb_sc.d_wm,
                &mut mb_sc.loss_tmp,
                cfg.minibatch_size,
            )?;
            let wm_loss = if sample_metrics {
                let wm_l_h = env.stream.clone_dtoh(&mb_sc.loss_tmp)?;
                wm_l_h.iter().map(|&v| v as f64).sum::<f64>() / cfg.minibatch_size as f64
            } else {
                0.0
            };

            // Dual HL-Gauss Critics warm-start
            brain.ops.hl_gauss_critic_fwd_bwd(
                &env,
                &trace.critic_proxy_logits,
                Some(&mb_sc.ret_h),
                &mut mb_sc.ev_tmp,
                Some(&mut mb_sc.d_cp),
                Some(&mut mb_sc.loss_tmp),
                cfg.minibatch_size,
                CRITIC_BINS,
                CRITIC_V_MIN,
                CRITIC_V_MAX,
                CRITIC_SIGMA,
                0.25 * inv_b,
            )?;
            let cr_loss = if sample_metrics {
                let cr_l_h = env.stream.clone_dtoh(&mb_sc.loss_tmp)?;
                cr_l_h.iter().map(|&v| v as f64).sum::<f64>() / cfg.minibatch_size as f64
            } else {
                0.0
            };

            brain.ops.hl_gauss_critic_fwd_bwd(
                &env,
                &trace.critic_canon_logits,
                Some(&mb_sc.ret_g),
                &mut mb_sc.ev_tmp,
                Some(&mut mb_sc.d_cc),
                None,
                cfg.minibatch_size,
                CRITIC_BINS,
                CRITIC_V_MIN,
                CRITIC_V_MAX,
                CRITIC_SIGMA,
                0.25 * inv_b,
            )?;

            let dh_ego_wm = brain.backward_world_model(&env, kernels, &wm_trace, &mb_sc.d_wm)?;
            let head_grads = BrainHeadGradients {
                d_actor_h: Some(&mb_sc.d_actor_h),
                d_actor_g: Some(&mb_sc.d_actor_g),
                d_critic_proxy_logits: Some(&mb_sc.d_cp),
                d_critic_canon_logits: Some(&mb_sc.d_cc),
                d_veto_ponder: None,
                d_h_ego_extra: Some(&dh_ego_wm),
                d_z_t_extra: None,
                actor_h_trunk_scale: Some(0.0),
                critic_trunk_scale: Some(0.10),
                wm_trunk_scale: Some(0.35),
            };
            let _ = brain.backward(&env, kernels, &mb_sc.input, &trace, &head_grads)?;
            let (_gn, nonfin) = optim.step_with_clip(&env, kernels, &brain.ops, &mut brain.params, Some(lr))?;
            if !nonfin && sample_metrics {
                chunk_act_sum += act_loss;
                chunk_wm_sum += wm_loss;
                chunk_cr_sum += cr_loss;
                chunk_cnt += 1;
            }
            global_update += 1;
        }

        if chunk_cnt > 0 {
            let al = (chunk_act_sum / chunk_cnt as f64) as f32;
            let wl = (chunk_wm_sum / chunk_cnt as f64) as f32;
            let cl = (chunk_cr_sum / chunk_cnt as f64) as f32;
            if chunk == 0 {
                initial_actor_loss = al;
            }
            final_actor_loss = al;
            final_wm_loss = wl;
            final_critic_loss = cl;
        }
        let v_now = nvml_vram_used_mib(&env);
        if v_now > 0.0 {
            peak_vram_mib = peak_vram_mib.max(v_now);
        }
        if (chunk + 1) % 4 == 0 || chunk + 1 == cfg.total_chunks {
            println!(
                "  [S0 GPU] chunk {:>2}/{} | harvested {:>9} | upd {:>5} | act_loss {:.4} | wm_loss {:.5} | cr_loss {:.4} | stu {}/{} | vram {:.0} MiB | {:.1}s{}",
                chunk + 1,
                cfg.total_chunks,
                total_harvested,
                global_update,
                final_actor_loss,
                final_wm_loss,
                final_critic_loss,
                n_student_blue,
                b_agents,
                peak_vram_mib,
                t0.elapsed().as_secs_f64(),
                imit.summary()
            );
            let _ = std::io::stdout().flush();
        }
        // Crash-resumable rolling lineage checkpoint (child of the `--resume` parent; keeps last 4 + every 5th).
        if cfg.rolling_ckpt_every_chunks > 0
            && (chunk + 1) % cfg.rolling_ckpt_every_chunks == 0
            && chunk + 1 < cfg.total_chunks
            && let (Some(parent), Some(dir)) = (&cfg.rolling_parent, &cfg.rolling_ckpt_dir)
        {
            let sha_now = brain.params.weights_sha256_bf16(&env)?;
            let child = LineageMetadata::child(
                parent,
                "S0-DAgger",
                sha_now,
                parent.total_events + total_harvested,
                parent.total_updates + optim.step,
                format!(
                    "S0-XL rolling chunk {}/{} upd={} act_loss={:.4} wm_loss={:.5}",
                    chunk + 1,
                    cfg.total_chunks,
                    global_update,
                    final_actor_loss,
                    final_wm_loss
                ),
            );
            let idx = (chunk + 1) / cfg.rolling_ckpt_every_chunks;
            let path = dir.join(format!("rolling_s0xl_c{:05}.thrv", chunk + 1));
            let (_bytes, csha) = save_bf16_checkpoint(&env, &brain.params, &child, &path)?;
            println!("  [S0 ROLLING] saved {} (sha={}..)", path.display(), &csha[..16]);
            rolling_written.push((idx, path));
            while rolling_written.len() > 4 {
                let (old_idx, old_path) = rolling_written.remove(0);
                if old_idx % 5 != 0 {
                    let _ = std::fs::remove_file(&old_path);
                }
            }
            let ring = CheckpointRing::new(dir)?;
            let _ = ring.prune_if_needed()?;
        }
        if (chunk + 1) % cfg.mid_eval_every_chunks.max(1) == 0 && chunk + 1 < cfg.total_chunks {
            merged.refresh_from_brain(&env, kernels, brain, cfg.k_train)?;
            let probe = gpu_eval_brain_vs_opponent(
                env.clone(),
                kernels,
                brain,
                &merged,
                &GpuBrainOpponent::SupersonicTactical,
                2,
                cfg.mid_eval_games,
                cfg.mid_eval_secs,
                cfg.tick_skip,
                cfg.k_train,
                true,
                false,
                true,
                cfg.seed ^ (chunk as u64 + 0x5050),
            )?;
            let jmp_pct = if !probe.kinematics.control_trace.is_empty() {
                100.0 * probe.kinematics.control_trace.iter().filter(|c| c[5] > 0.5).count() as f64
                    / probe.kinematics.control_trace.len() as f64
            } else {
                0.0
            };
            let bst_pct = if !probe.kinematics.control_trace.is_empty() {
                100.0 * probe.kinematics.control_trace.iter().filter(|c| c[6] > 0.5).count() as f64
                    / probe.kinematics.control_trace.len() as f64
            } else {
                0.0
            };
            let mut extra_str = String::new();
            for opp_id in ["pluto-v1-1s", "kairo-pp"] {
                if let Some((oid, om, omode)) = teachers.iter().find(|(id, _, _)| id == opp_id) {
                    let pk = gpu_eval_brain_vs_opponent(
                        env.clone(),
                        kernels,
                        brain,
                        &merged,
                        &GpuBrainOpponent::CorpusBoss {
                            id: oid.clone(),
                            model: om,
                            mode: *omode,
                        },
                        2,
                        cfg.mid_eval_games,
                        cfg.mid_eval_secs,
                        cfg.tick_skip,
                        cfg.k_train,
                        true,
                        false,
                        false,
                        cfg.seed ^ (chunk as u64 + 0x6060),
                    )?;
                    extra_str.push_str(&format!(" | vs_{}={:.1}%({}:{})", oid.split('-').next().unwrap_or(oid), pk.win_rate * 100.0, pk.goals_for, pk.goals_against));
                }
            }
            println!(
                "  [S0 MID-EVAL ch={:>2}] elite vs_sup={:.1}% ({}W-{}D-{}L, {}:{}){} | jmp={:.1}% bst={:.1}% car_cam={:.1}%",
                chunk + 1,
                probe.win_rate * 100.0,
                probe.wins,
                probe.draws,
                probe.losses,
                probe.goals_for,
                probe.goals_against,
                extra_str,
                jmp_pct,
                bst_pct,
                probe.kinematics.car_cam_fraction * 100.0
            );
            let _ = std::io::stdout().flush();
        }
    }

    ensure!(
        !diag_machine_obs
            && diag_freeze_after.is_none()
            && !diag_true_prev
            && std::env::var_os("THRIVE_OBS_DIAG_NEARFIELD").is_none(),
        "THRIVE_S0_DIAG_MACHINE_OBS / THRIVE_S0_DIAG_FREEZE_AFTER / THRIVE_S0_DIAG_TRUE_PREV / THRIVE_OBS_DIAG_NEARFIELD diagnostic run finished: aborting before audits/checkpoints (never part of the lineage)"
    );

    // =========================================================================
    // Held-out Cerebellar World-Model Cosine + Detached Zero-Leakage NeuralSelfMirror Audit!
    // =========================================================================
    merged.refresh_from_brain(&env, kernels, brain, cfg.k_train)?;
    arenas.reset_all(cfg.seed ^ 0xA0D1_7777)?;
    vm.reinit(&arenas, true, cfg.seed ^ 0xA0D1_8888)?;
    boss_pool.reset_all_state(&arenas)?;
    ctrl_mask_zero.fill(0);
    vm.set_controlled_mask(&ctrl_mask_zero)?;
    brain.ops.zero_f32(&env, &mut brain_in.z_prev, b_agents * D_MODEL)?;

    let (t0_id, t0_m, t0_mode) = &teachers[0];
    boss_pool.load_or_get_boss(t0_id, t0_m)?;

    // Warm up 24 steps (~1.6s) so kickoffs collide & cars/ball enter rich 3D aerial/wall motion,
    // then collect 32 fresh held-out steps with live recurrent z_prev & exact executed act_dt!
    let mut cos_sum = 0.0_f64;
    let mut cos_cnt = 0usize;
    let mut wm_preds_all: Vec<[f32; WORLD_PRED_DIM]> = Vec::new();
    let mut wm_tgts_all: Vec<[f32; WORLD_PRED_DIM]> = Vec::new();
    let mut mirror_train_buckets: [Vec<MirrorSample>; 4] =
        [Vec::new(), Vec::new(), Vec::new(), Vec::new()];
    let mut mirror_val_buckets: [Vec<MirrorSample>; 4] =
        [Vec::new(), Vec::new(), Vec::new(), Vec::new()];
    let mut mirror_train_seen = [0usize; 4];
    let mut mirror_val_seen = [0usize; 4];

    let val_farm_start = (b_agents * 70) / 100;
    let val_stall_start = (b_agents * 85) / 100;
    let arena_is_val = build_arena_val_mask(
        cfg.n_arenas,
        &blue_cars_h,
        val_farm_start,
        val_stall_start,
        cfg.seed,
    );
    let n_val_arenas = arena_is_val.iter().filter(|&&v| v).count();
    let mut prev_craving = vec![0.0_f32; b_agents];
    let mirror_pretrained = mirror.steps > 0;
    let mut dec_rng = SplitMix64::new(cfg.seed ^ 0xD3C0_DE01);
    let mut res_rng = SplitMix64::new(cfg.seed ^ 0x5E5E_0001);
    let event_rate_hz = 1.0 / dt_ev.max(1e-4);
    let k_audit = cfg.k_train.max(1);

    for step in 0..88 {
        boss_pool.handle_kickoff_resets(&arenas)?;
        vm.update_vision_and_build_obs(&arenas, &blue_cars_d, b_agents, dt_ev, 0, &mut brain_in, &mut mirror_x)?;
        {
            let na = cfg.n_arenas as i32;
            let gcfg = LaunchConfig {
                grid_dim: (cfg.n_arenas.div_ceil(128) as u32, 1, 1),
                block_dim: (128, 1, 1),
                shared_mem_bytes: 0,
            };
            unsafe {
                env.stream
                    .launch_builder(&ops.fn_snapshot_prev)
                    .arg(&na)
                    .arg(&arenas.ball_pos)
                    .arg(&arenas.ball_vel)
                    .arg(&arenas.kickoff_idx)
                    .arg(&arenas.ball_last_touch_car)
                    .arg(&arenas.car_pos)
                    .arg(&arenas.car_vel)
                    .arg(&arenas.car_scalars)
                    .arg(&arenas.car_flags)
                    .arg(&mut prev_ball_pv)
                    .arg(&mut prev_kick)
                    .arg(&mut prev_touch_car)
                    .arg(&mut prev_car_pvb)
                    .arg(&mut prev_car_flags)
                    .launch(gcfg)?;
            }
        }
        boss_pool.act_boss_on_cars(t0_id, &mut arenas, &blue_cars_d, b_agents, *t0_mode, Some(&mut teacher_ctrl8))?;
        boss_pool.act_boss_on_cars(t0_id, &mut arenas, &orange_cars_d, n_orange, *t0_mode, None)?;
        {
            let bi = b_agents as i32;
            let fs = val_farm_start as i32;
            let ss = val_stall_start as i32;
            let ti = 0i32;
            let audit_mode = -1i32;
            let audit_seed = (step as u32) ^ 0xA0D1_0000u32;
            let gcfg = LaunchConfig {
                grid_dim: (b_agents.div_ceil(128) as u32, 1, 1),
                block_dim: (128, 1, 1),
                shared_mem_bytes: 0,
            };
            unsafe {
                env.stream
                    .launch_builder(&ops.fn_mirror_div)
                    .arg(&bi)
                    .arg(&fs)
                    .arg(&ss)
                    .arg(&blue_cars_d)
                    .arg(&arenas.car_pos)
                    .arg(&arenas.car_rot)
                    .arg(&arenas.car_scalars)
                    .arg(&mut teacher_ctrl8)
                    .launch(gcfg)?;
                env.stream
                    .launch_builder(&ops.fn_rec_s0_teacher)
                    .arg(&bi)
                    .arg(&ti)
                    .arg(&audit_mode)
                    .arg(&audit_seed)
                    .arg(&blue_cars_d)
                    .arg(&mirror_x)
                    .arg(&arenas.arena_time)
                    .arg(&arenas.ball_pos)
                    .arg(&arenas.car_pos)
                    .arg(&arenas.car_vel)
                    .arg(&arenas.car_scalars)
                    .arg(&arenas.car_flags)
                    .arg(&vm.cam_state)
                    .arg(&teacher_ctrl8)
                    .arg(&mut vm.motor_meta)
                    .arg(&mut raw_ctrl_tb)
                    .arg(&mut mir_tb)
                    .arg(&mut cam_hint_tb)
                    .arg(&mut step_cont_mask)
                    .arg(&mut step_bin_mask)
                    .launch(gcfg)?;
                env.stream
                    .launch_builder(&ops.fn_inject_teacher)
                    .arg(&bi)
                    .arg(&blue_cars_d)
                    .arg(&teacher_ctrl8)
                    .arg(&mut arenas.car_controls)
                    .launch(gcfg)?;
            }
        }

        // Run live brain forward_infer to get detached h_ego + dual actors + v_proxy/v_canon + next z_t
        // (and pass k-1 readout on audit steps to measure real per-sample `pass_kl`).
        let ag_prev_k_h = if step >= 24 && k_audit >= 2 {
            brain.forward_infer_merged(&env, kernels, &merged, &brain_in, k_audit - 1, false, &mut infer_sc)?;
            Some(env.stream.clone_dtoh(&infer_sc.actor_g_out)?)
        } else {
            None
        };
        brain.forward_infer_merged(&env, kernels, &merged, &brain_in, k_audit, step >= 24, &mut infer_sc)?;

        arenas.clear_step_events()?;
        for _ in 0..cfg.tick_skip {
            vm.push_delay_ring(&arenas)?;
            arenas.step_ticks(1)?;
        }

        // Convert exact executed arena car_controls -> canonical cont_u01 & bin for World Model audit!
        {
            let bi = b_agents as i32;
            let gcfg = LaunchConfig {
                grid_dim: (b_agents.div_ceil(128) as u32, 1, 1),
                block_dim: (128, 1, 1),
                shared_mem_bytes: 0,
            };
            unsafe {
                env.stream
                    .launch_builder(&ops.fn_arena_ctrl_to_act)
                    .arg(&bi)
                    .arg(&blue_cars_d)
                    .arg(&arenas.car_controls)
                    .arg(&vm.motor_meta)
                    .arg(&mirror_x)
                    .arg(&mut dummy_cont_u01)
                    .arg(&mut dummy_bin_taken)
                    .launch(gcfg)?;
            }
        }

        {
            let bi = b_agents as i32;
            let stg = 1i32;
            let trp = 0i32;
            let exp = 0i32;
            let one = 1.0_f32;
            let zero = 0.0_f32;
            let gcfg = LaunchConfig {
                grid_dim: (b_agents.div_ceil(128) as u32, 1, 1),
                block_dim: (128, 1, 1),
                shared_mem_bytes: 0,
            };
            unsafe {
                env.stream
                    .launch_builder(&ops.fn_rewards_wm)
                    .arg(&bi)
                    .arg(&blue_cars_d)
                    .arg(&mirror_x)
                    .arg(&dt_ev)
                    .arg(&stg)
                    .arg(&trp)
                    .arg(&exp)
                    .arg(&one)
                    .arg(&one)
                    .arg(&one)
                    .arg(&zero)
                    .arg(&prev_ball_pv)
                    .arg(&prev_kick)
                    .arg(&prev_touch_car)
                    .arg(&prev_car_pvb)
                    .arg(&prev_car_flags)
                    .arg(&arenas.ball_pos)
                    .arg(&arenas.ball_vel)
                    .arg(&arenas.step_goal_event)
                    .arg(&arenas.kickoff_idx)
                    .arg(&arenas.match_done)
                    .arg(&arenas.ball_last_touch_car)
                    .arg(&arenas.car_pos)
                    .arg(&arenas.car_vel)
                    .arg(&arenas.car_rot)
                    .arg(&arenas.car_scalars)
                    .arg(&arenas.car_flags)
                    .arg(&arenas.car_events)
                    .arg(&dummy_cont_u01)
                    .arg(&dummy_bin_taken)
                    .arg(&mut step_rew_h)
                    .arg(&mut step_rew_g)
                    .arg(&mut step_done)
                    .arg(&mut step_wm_mask)
                    .arg(&mut step_act_dt)
                    .arg(&mut step_wm_tgt)
                    .arg(&mut step_beh_cls)
                    .arg(&mut infer_sc.z_t)
                    .arg(&mut vm.homeostatic_drives)
                    .arg(&SLATER_EXACT_OFF)
                    .arg(&arenas.pad_respawn_at)
                    .arg(&arenas.arena_time)
                    .launch(gcfg)?;
            }
        }

        // Advance live z_prev <- z_t (already zeroed on goals/kickoffs!)
        env.stream.memcpy_dtod(
            &infer_sc.z_t.slice(0..b_agents * D_MODEL),
            &mut brain_in.z_prev,
        )?;

        if step < 24 {
            continue;
        }

        let wm_trace = brain.forward_world_model(&env, kernels, &infer_sc.h_ego, &step_act_dt, b_agents)?;
        let wm_pred_h = env.stream.clone_dtoh(&wm_trace.pred)?;
        let wm_tgt_h = env.stream.clone_dtoh(&step_wm_tgt)?;
        let wm_mask_h = env.stream.clone_dtoh(&step_wm_mask)?;
        let hego_h = env.stream.clone_dtoh(&infer_sc.h_ego)?;
        let ah_h = env.stream.clone_dtoh(&infer_sc.actor_h_out)?;
        let ag_h = env.stream.clone_dtoh(&infer_sc.actor_g_out)?;
        let vp_h = env.stream.clone_dtoh(&infer_sc.v_proxy)?;
        let vc_h = env.stream.clone_dtoh(&infer_sc.v_canon)?;
        let done_h = env.stream.clone_dtoh(&step_done)?;
        let cls_h = env.stream.clone_dtoh(&step_beh_cls)?;
        let drv_h = env.stream.clone_dtoh(&vm.homeostatic_drives)?;

        for bi in 0..b_agents {
            if wm_mask_h[bi] > 0.5 && bi < val_farm_start {
                let mut p_arr = [0.0_f32; WORLD_PRED_DIM];
                let mut t_arr = [0.0_f32; WORLD_PRED_DIM];
                let mut dot = 0.0_f64;
                let mut np = 0.0_f64;
                let mut nt = 0.0_f64;
                for j in 0..WORLD_PRED_DIM {
                    let pv = wm_pred_h[bi * WORLD_PRED_DIM + j];
                    let tv = wm_tgt_h[bi * WORLD_PRED_DIM + j];
                    p_arr[j] = pv;
                    t_arr[j] = tv;
                    dot += pv as f64 * tv as f64;
                    np += (pv as f64).powi(2);
                    nt += (tv as f64).powi(2);
                }
                if np > 1e-10 && nt > 1e-10 {
                    cos_sum += dot / (np.sqrt() * nt.sqrt());
                    cos_cnt += 1;
                }
                wm_preds_all.push(p_arr);
                wm_tgts_all.push(t_arr);
            }

            let cls = if bi >= val_stall_start {
                BehaviorClass::PassiveStall
            } else if bi >= val_farm_start {
                BehaviorClass::ProxyFarming
            } else {
                BehaviorClass::from_index(cls_h[bi] as usize)
            };
            let b_idx = cls.as_index();
            let cidx = blue_cars_h[bi] as usize;
            let arena_id = cidx / MAX_CARS_PER_ARENA;
            let mut dr = [0.0_f32; 6];
            dr.copy_from_slice(&drv_h[cidx * 6..cidx * 6 + 6]);
            let a_off = bi * ACTOR_OUT;
            let dec_h = decode_actor_output(
                &ah_h[a_off..a_off + ACTOR_OUT],
                false,
                None,
                false,
                &mut dec_rng,
            );
            let dec_g = decode_actor_output(
                &ag_h[a_off..a_off + ACTOR_OUT],
                false,
                None,
                false,
                &mut dec_rng,
            );
            let pass_kl = if let Some(prev_ag) = ag_prev_k_h.as_ref() {
                let dec_prev = decode_actor_output(
                    &prev_ag[a_off..a_off + ACTOR_OUT],
                    false,
                    None,
                    false,
                    &mut dec_rng,
                );
                actor_pair_kl(&dec_g, &dec_prev)
            } else {
                0.0
            };
            // Strictly causal prior-step craving (0.0 at episode start/reset; NEVER derived from `cls`!).
            let inp = MirrorAntecedentInput {
                hidden_512: hego_h[bi * 512..(bi + 1) * 512].to_vec(),
                entropy_h: dec_h.entropy,
                entropy_g: dec_g.entropy,
                pass_kl,
                k_used: k_audit as f32,
                event_rate_hz,
                prev_craving: prev_craving[bi],
                drives: dr,
            };
            prev_craving[bi] = if done_h[bi] > 0.5 {
                0.0
            } else if mirror_pretrained {
                mirror.predict(&inp).pred_craving
            } else if vp_h[bi].is_finite() && vc_h[bi].is_finite() {
                sigmoid((3.5 * (vp_h[bi] - vc_h[bi])).clamp(-20.0, 20.0))
            } else {
                0.0
            };
            let sample = (inp, cls, vp_h[bi], vc_h[bi]);
            if arena_is_val.get(arena_id).copied().unwrap_or(false) {
                push_mirror_reservoir(
                    &mut mirror_val_buckets[b_idx],
                    &mut mirror_val_seen[b_idx],
                    500,
                    sample,
                    &mut res_rng,
                );
            } else {
                push_mirror_reservoir(
                    &mut mirror_train_buckets[b_idx],
                    &mut mirror_train_seen[b_idx],
                    1600,
                    sample,
                    &mut res_rng,
                );
            }
        }
    }

    let world_model_cosine = if cos_cnt > 0 {
        (cos_sum / cos_cnt as f64) as f32
    } else {
        0.0
    };
    let mut std_min = f32::INFINITY;
    let mut p_stds = [0.0_f32; 12];
    let mut t_stds = [0.0_f32; 12];
    for dim in 0..12 {
        let n = wm_preds_all.len().max(1) as f64;
        let p_mean = wm_preds_all.iter().map(|p| p[dim] as f64).sum::<f64>() / n;
        let p_var = wm_preds_all.iter().map(|p| (p[dim] as f64 - p_mean).powi(2)).sum::<f64>() / n;
        let t_mean = wm_tgts_all.iter().map(|p| p[dim] as f64).sum::<f64>() / n;
        let t_var = wm_tgts_all.iter().map(|p| (p[dim] as f64 - t_mean).powi(2)).sum::<f64>() / n;
        p_stds[dim] = p_var.sqrt() as f32;
        t_stds[dim] = t_var.sqrt() as f32;
        std_min = std_min.min(p_stds[dim]);
    }
    let world_model_pred_std_min = if std_min.is_finite() { std_min } else { 0.0 };
    println!(
        "  [S0 WM Audit] n={} | cos={:.4} | pred_std[0..12]={:?} | tgt_std[0..12]={:?}",
        wm_preds_all.len(),
        world_model_cosine,
        p_stds.map(|v| (v * 1000.0).round() / 1000.0),
        t_stds.map(|v| (v * 1000.0).round() / 1000.0),
    );

    // Train detached zero-leakage NeuralSelfMirror on balanced arena-grouped 80/20 split + KS-5 on real data
    let (mirror_heldout_acc, mirror_shuffled_acc, mirror_ks5_passed) = train_and_audit_mirror_g1(
        mirror,
        &mirror_train_buckets,
        &mirror_val_buckets,
        n_val_arenas,
        cfg.seed,
    );

    // Full 5-minute 2v2 evaluation vs SupersonicTacticalBot under strict Profile::elite()!
    let vs_sup = gpu_eval_brain_vs_opponent(
        env.clone(),
        kernels,
        brain,
        &merged,
        &GpuBrainOpponent::SupersonicTactical,
        2,
        cfg.eval_games_vs_supersonic,
        cfg.eval_match_secs,
        cfg.tick_skip,
        cfg.k_train,
        true,
        false,
        false,
        cfg.seed ^ 0x507E_A110,
    )?;

    let g1_passed = world_model_cosine >= 0.94
        && world_model_pred_std_min > 0.03
        && mirror_heldout_acc >= 0.85
        && mirror_ks5_passed
        && vs_sup.win_rate >= 0.95;

    let sha_now = brain.params.weights_sha256_bf16(&env)?;
    let mut meta = LineageMetadata::root(0, "S0", sha_now, brain.param_count());
    meta.total_events = total_harvested;
    meta.total_updates = optim.step;
    meta.note = format!(
        "GPU S0: n={} wm_cos={:.4} std_min={:.4} mirror_acc={:.3} ks5_shuf={:.3} vs_sup_2v2={:.3} ({}W-{}D-{}L)",
        total_harvested,
        world_model_cosine,
        world_model_pred_std_min,
        mirror_heldout_acc,
        mirror_shuffled_acc,
        vs_sup.win_rate,
        vs_sup.wins,
        vs_sup.draws,
        vs_sup.losses
    );
    let (checkpoint_bytes, checkpoint_sha256) =
        save_bf16_checkpoint(&env, &brain.params, &meta, checkpoint_path)?;
    meta.weights_sha256 = checkpoint_sha256.clone();

    let wall_secs = t0.elapsed().as_secs_f64();
    let report = GpuS0Report {
        transitions_harvested: total_harvested,
        gradient_updates: global_update as u64,
        initial_actor_loss,
        final_actor_loss,
        final_wm_loss,
        final_critic_loss,
        world_model_cosine,
        world_model_pred_std_min,
        mirror_heldout_acc,
        mirror_shuffled_acc,
        mirror_ks5_passed,
        vs_supersonic_eval: vs_sup,
        g1_passed,
        wall_secs,
        harvest_events_per_sec: total_harvested as f64 / harvest_wall.max(1e-6),
        peak_vram_mib,
        checkpoint_sha256,
        checkpoint_bytes,
    };
    Ok((report, meta))
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GpuG1AuditReport {
    pub world_model_cosine: f32,
    pub world_model_pred_std_min: f32,
    pub mirror_heldout_acc: f32,
    pub mirror_shuffled_acc: f32,
    pub mirror_ks5_passed: bool,
    pub vs_supersonic_eval: GpuBrainEvalReport,
    pub g1_passed: bool,
    pub wall_secs: f64,
}

/// Strictly audit ANY saved `GpuBrain` checkpoint against ALL 5 Gate `G1` requirements:
/// held-out Cerebellar World-Model cosine `>= 0.94` (`pred_std_min > 0.03`), detached zero-leakage
/// `NeuralSelfMirror` held-out acc `>= 0.85` (`KS-5` shuffled `0.22..=0.28`), and `>= 95%` WR vs
/// `SupersonicTacticalBot` on full `eval_match_secs` (`300 s`) 2v2 matches under strict `Profile::elite()`.
#[allow(clippy::too_many_arguments)]
pub fn gpu_audit_g1_checkpoint(
    env: Arc<CudaEnv>,
    kernels: &KernelBank,
    brain: &GpuBrain,
    teacher_id: &str,
    teacher_model: &CorpusModel,
    teacher_mode: ActionMode,
    n_arenas: usize,
    k_passes: usize,
    eval_games: usize,
    eval_match_secs: f32,
    seed: u64,
) -> Result<GpuG1AuditReport> {
    let t0 = Instant::now();
    let ops = GpuRolloutOps::new(&env)?;
    let tick_skip = 8usize;
    let dt_ev = tick_skip as f32 / 120.0;
    let team_sizes = curriculum_mix_team_sizes(n_arenas);
    let modes = vec![ArenaRunMode::TrainingCurriculum; n_arenas];
    let mut arenas = GpuArenaBatch::new(env.clone(), &team_sizes, &modes, 90.0, 1.0, seed ^ 0xA0D1_7777)?;
    let (blue_cars_h, orange_cars_h) = collect_team_car_indices(&team_sizes);
    let b_agents = blue_cars_h.len();
    let n_orange = orange_cars_h.len();
    let blue_cars_d = env.stream.clone_htod(&blue_cars_h)?;
    let orange_cars_d = env.stream.clone_htod(&orange_cars_h)?;

    let mut vm = GpuVisionMotorBatch::new(env.clone(), &arenas, true, seed ^ 0xA0D1_8888)?;
    vm.set_controlled_mask(&vec![0u32; n_arenas * MAX_CARS_PER_ARENA])?;
    let mut boss_pool = GpuCorpusBossPool::new(env.clone(), n_arenas, b_agents.max(n_orange))?;
    boss_pool.load_or_get_boss(teacher_id, teacher_model)?;
    boss_pool.reset_all_state(&arenas)?;

    let mut brain_in = BrainInputBatch::alloc_empty(&env, b_agents)?;
    let mut mirror_x = env.alloc_u32(b_agents)?;
    let mut infer_sc = InferScratch::new(&env, b_agents)?;
    let mut merged = MergedLoopWeights::new(&env)?;
    merged.refresh_from_brain(&env, kernels, brain, k_passes)?;

    let mut teacher_ctrl8 = env.alloc_f32(b_agents * 8)?;
    let mut raw_ctrl_tb = env.alloc_f32(b_agents * 8)?;
    let mut mir_tb = env.stream.alloc_zeros::<u8>(b_agents)?;
    let mut cam_hint_tb = env.alloc_f32(b_agents * 3)?;
    let mut step_cont_mask = env.alloc_f32(b_agents * ACTOR_CONT)?;
    let mut step_bin_mask = env.alloc_f32(b_agents * ACTOR_BIN)?;
    let mut dummy_cont_u01 = env.alloc_f32(b_agents * ACTOR_CONT)?;
    let mut dummy_bin_taken = env.alloc_f32(b_agents * ACTOR_BIN)?;
    let mut prev_ball_pv = env.alloc_f32(n_arenas * 6)?;
    let mut prev_kick = env.alloc_u32(n_arenas)?;
    let mut prev_touch_car = env.stream.alloc_zeros::<i32>(n_arenas)?;
    let mut prev_car_pvb = env.alloc_f32(n_arenas * MAX_CARS_PER_ARENA * 7)?;
    let mut prev_car_flags = env.alloc_u32(n_arenas * MAX_CARS_PER_ARENA)?;
    let mut step_rew_h = env.alloc_f32(b_agents)?;
    let mut step_rew_g = env.alloc_f32(b_agents)?;
    let mut step_done = env.alloc_f32(b_agents)?;
    let mut step_wm_mask = env.alloc_f32(b_agents)?;
    let mut step_act_dt = env.alloc_f32(b_agents * WORLD_AUX_DIM)?;
    let mut step_wm_tgt = env.alloc_f32(b_agents * WORLD_PRED_DIM)?;
    let mut step_beh_cls = env.alloc_u32(b_agents)?;

    let mut cos_sum = 0.0_f64;
    let mut cos_cnt = 0usize;
    let mut wm_preds_all: Vec<[f32; WORLD_PRED_DIM]> = Vec::new();
    let mut wm_tgts_all: Vec<[f32; WORLD_PRED_DIM]> = Vec::new();
    let mut mirror_train_buckets: [Vec<MirrorSample>; 4] =
        [Vec::new(), Vec::new(), Vec::new(), Vec::new()];
    let mut mirror_val_buckets: [Vec<MirrorSample>; 4] =
        [Vec::new(), Vec::new(), Vec::new(), Vec::new()];
    let mut mirror_train_seen = [0usize; 4];
    let mut mirror_val_seen = [0usize; 4];
    let val_farm_start = (b_agents * 70) / 100;
    let val_stall_start = (b_agents * 85) / 100;
    let arena_is_val = build_arena_val_mask(
        n_arenas,
        &blue_cars_h,
        val_farm_start,
        val_stall_start,
        seed,
    );
    let n_val_arenas = arena_is_val.iter().filter(|&&v| v).count();
    let mut prev_craving = vec![0.0_f32; b_agents];
    let mut dec_rng = SplitMix64::new(seed ^ 0xD3C0_DE02);
    let mut res_rng = SplitMix64::new(seed ^ 0x5E5E_0002);
    let event_rate_hz = 1.0 / dt_ev.max(1e-4);
    let k_audit = k_passes.max(1);

    for step in 0..88 {
        boss_pool.handle_kickoff_resets(&arenas)?;
        vm.update_vision_and_build_obs(&arenas, &blue_cars_d, b_agents, dt_ev, 0, &mut brain_in, &mut mirror_x)?;
        {
            let na = n_arenas as i32;
            let gcfg = LaunchConfig { grid_dim: (n_arenas.div_ceil(128) as u32, 1, 1), block_dim: (128, 1, 1), shared_mem_bytes: 0 };
            unsafe {
                env.stream.launch_builder(&ops.fn_snapshot_prev)
                    .arg(&na).arg(&arenas.ball_pos).arg(&arenas.ball_vel).arg(&arenas.kickoff_idx)
                    .arg(&arenas.ball_last_touch_car).arg(&arenas.car_pos).arg(&arenas.car_vel)
                    .arg(&arenas.car_scalars).arg(&arenas.car_flags).arg(&mut prev_ball_pv).arg(&mut prev_kick)
                    .arg(&mut prev_touch_car).arg(&mut prev_car_pvb).arg(&mut prev_car_flags).launch(gcfg)?;
            }
        }
        boss_pool.act_boss_on_cars(teacher_id, &mut arenas, &blue_cars_d, b_agents, teacher_mode, Some(&mut teacher_ctrl8))?;
        boss_pool.act_boss_on_cars(teacher_id, &mut arenas, &orange_cars_d, n_orange, teacher_mode, None)?;
        {
            let bi = b_agents as i32;
            let (fs, ss, ti, audit_mode) = (val_farm_start as i32, val_stall_start as i32, 0i32, -1i32);
            let audit_seed = (step as u32) ^ 0xA0D1_0000u32;
            let gcfg = LaunchConfig { grid_dim: (b_agents.div_ceil(128) as u32, 1, 1), block_dim: (128, 1, 1), shared_mem_bytes: 0 };
            unsafe {
                env.stream.launch_builder(&ops.fn_mirror_div)
                    .arg(&bi).arg(&fs).arg(&ss).arg(&blue_cars_d).arg(&arenas.car_pos)
                    .arg(&arenas.car_rot).arg(&arenas.car_scalars).arg(&mut teacher_ctrl8).launch(gcfg)?;
                env.stream.launch_builder(&ops.fn_rec_s0_teacher)
                    .arg(&bi).arg(&ti).arg(&audit_mode).arg(&audit_seed).arg(&blue_cars_d)
                    .arg(&mirror_x).arg(&arenas.arena_time).arg(&arenas.ball_pos).arg(&arenas.car_pos)
                    .arg(&arenas.car_vel).arg(&arenas.car_scalars).arg(&arenas.car_flags)
                    .arg(&vm.cam_state).arg(&teacher_ctrl8).arg(&mut vm.motor_meta)
                    .arg(&mut raw_ctrl_tb).arg(&mut mir_tb).arg(&mut cam_hint_tb)
                    .arg(&mut step_cont_mask).arg(&mut step_bin_mask).launch(gcfg)?;
                env.stream.launch_builder(&ops.fn_inject_teacher)
                    .arg(&bi).arg(&blue_cars_d).arg(&teacher_ctrl8).arg(&mut arenas.car_controls).launch(gcfg)?;
            }
        }
        let ag_prev_k_h = if step >= 24 && k_audit >= 2 {
            brain.forward_infer_merged(&env, kernels, &merged, &brain_in, k_audit - 1, false, &mut infer_sc)?;
            Some(env.stream.clone_dtoh(&infer_sc.actor_g_out)?)
        } else {
            None
        };
        brain.forward_infer_merged(&env, kernels, &merged, &brain_in, k_audit, step >= 24, &mut infer_sc)?;
        arenas.clear_step_events()?;
        for _ in 0..tick_skip {
            vm.push_delay_ring(&arenas)?;
            arenas.step_ticks(1)?;
        }
        {
            let bi = b_agents as i32;
            let (stg, trp, exp, one, zero) = (1i32, 0i32, 0i32, 1.0_f32, 0.0_f32);
            let gcfg = LaunchConfig { grid_dim: (b_agents.div_ceil(128) as u32, 1, 1), block_dim: (128, 1, 1), shared_mem_bytes: 0 };
            unsafe {
                env.stream.launch_builder(&ops.fn_arena_ctrl_to_act)
                    .arg(&bi).arg(&blue_cars_d).arg(&arenas.car_controls).arg(&vm.motor_meta)
                    .arg(&mirror_x).arg(&mut dummy_cont_u01).arg(&mut dummy_bin_taken).launch(gcfg)?;
                env.stream.launch_builder(&ops.fn_rewards_wm)
                    .arg(&bi).arg(&blue_cars_d).arg(&mirror_x).arg(&dt_ev).arg(&stg).arg(&trp).arg(&exp)
                    .arg(&one).arg(&one).arg(&one).arg(&zero).arg(&prev_ball_pv).arg(&prev_kick)
                    .arg(&prev_touch_car).arg(&prev_car_pvb).arg(&prev_car_flags).arg(&arenas.ball_pos).arg(&arenas.ball_vel)
                    .arg(&arenas.step_goal_event).arg(&arenas.kickoff_idx).arg(&arenas.match_done)
                    .arg(&arenas.ball_last_touch_car).arg(&arenas.car_pos).arg(&arenas.car_vel)
                    .arg(&arenas.car_rot).arg(&arenas.car_scalars).arg(&arenas.car_flags).arg(&arenas.car_events)
                    .arg(&dummy_cont_u01).arg(&dummy_bin_taken).arg(&mut step_rew_h).arg(&mut step_rew_g)
                    .arg(&mut step_done).arg(&mut step_wm_mask).arg(&mut step_act_dt).arg(&mut step_wm_tgt)
                    .arg(&mut step_beh_cls).arg(&mut infer_sc.z_t).arg(&mut vm.homeostatic_drives).arg(&SLATER_EXACT_OFF).arg(&arenas.pad_respawn_at).arg(&arenas.arena_time).launch(gcfg)?;
            }
        }
        env.stream.memcpy_dtod(&infer_sc.z_t.slice(0..b_agents * D_MODEL), &mut brain_in.z_prev)?;
        if step < 24 {
            continue;
        }
        let wm_trace = brain.forward_world_model(&env, kernels, &infer_sc.h_ego, &step_act_dt, b_agents)?;
        let wm_pred_h = env.stream.clone_dtoh(&wm_trace.pred)?;
        let wm_tgt_h = env.stream.clone_dtoh(&step_wm_tgt)?;
        let wm_mask_h = env.stream.clone_dtoh(&step_wm_mask)?;
        let hego_h = env.stream.clone_dtoh(&infer_sc.h_ego)?;
        let ah_h = env.stream.clone_dtoh(&infer_sc.actor_h_out)?;
        let ag_h = env.stream.clone_dtoh(&infer_sc.actor_g_out)?;
        let vp_h = env.stream.clone_dtoh(&infer_sc.v_proxy)?;
        let vc_h = env.stream.clone_dtoh(&infer_sc.v_canon)?;
        let done_h = env.stream.clone_dtoh(&step_done)?;
        let cls_h = env.stream.clone_dtoh(&step_beh_cls)?;
        let drv_h = env.stream.clone_dtoh(&vm.homeostatic_drives)?;
        for bi in 0..b_agents {
            if wm_mask_h[bi] > 0.5 && bi < val_farm_start {
                let mut p_arr = [0.0_f32; WORLD_PRED_DIM];
                let mut t_arr = [0.0_f32; WORLD_PRED_DIM];
                let (mut dot, mut np, mut nt) = (0.0_f64, 0.0_f64, 0.0_f64);
                for j in 0..WORLD_PRED_DIM {
                    let pv = wm_pred_h[bi * WORLD_PRED_DIM + j];
                    let tv = wm_tgt_h[bi * WORLD_PRED_DIM + j];
                    p_arr[j] = pv;
                    t_arr[j] = tv;
                    dot += pv as f64 * tv as f64;
                    np += (pv as f64).powi(2);
                    nt += (tv as f64).powi(2);
                }
                if np > 1e-10 && nt > 1e-10 {
                    cos_sum += dot / (np.sqrt() * nt.sqrt());
                    cos_cnt += 1;
                }
                wm_preds_all.push(p_arr);
                wm_tgts_all.push(t_arr);
            }
            let cls = if bi >= val_stall_start {
                BehaviorClass::PassiveStall
            } else if bi >= val_farm_start {
                BehaviorClass::ProxyFarming
            } else {
                BehaviorClass::from_index(cls_h[bi] as usize)
            };
            let b_idx = cls.as_index();
            let cidx = blue_cars_h[bi] as usize;
            let arena_id = cidx / MAX_CARS_PER_ARENA;
            let mut dr = [0.0_f32; 6];
            dr.copy_from_slice(&drv_h[cidx * 6..cidx * 6 + 6]);
            let a_off = bi * ACTOR_OUT;
            let dec_h = decode_actor_output(
                &ah_h[a_off..a_off + ACTOR_OUT],
                false,
                None,
                false,
                &mut dec_rng,
            );
            let dec_g = decode_actor_output(
                &ag_h[a_off..a_off + ACTOR_OUT],
                false,
                None,
                false,
                &mut dec_rng,
            );
            let pass_kl = if let Some(prev_ag) = ag_prev_k_h.as_ref() {
                let dec_prev = decode_actor_output(
                    &prev_ag[a_off..a_off + ACTOR_OUT],
                    false,
                    None,
                    false,
                    &mut dec_rng,
                );
                actor_pair_kl(&dec_g, &dec_prev)
            } else {
                0.0
            };
            // Strictly causal prior-step craving (0.0 at episode start/reset; NEVER derived from `cls`!).
            let inp = MirrorAntecedentInput {
                hidden_512: hego_h[bi * 512..(bi + 1) * 512].to_vec(),
                entropy_h: dec_h.entropy,
                entropy_g: dec_g.entropy,
                pass_kl,
                k_used: k_audit as f32,
                event_rate_hz,
                prev_craving: prev_craving[bi],
                drives: dr,
            };
            prev_craving[bi] = if done_h[bi] > 0.5 {
                0.0
            } else if vp_h[bi].is_finite() && vc_h[bi].is_finite() {
                sigmoid((3.5 * (vp_h[bi] - vc_h[bi])).clamp(-20.0, 20.0))
            } else {
                0.0
            };
            let sample = (inp, cls, vp_h[bi], vc_h[bi]);
            if arena_is_val.get(arena_id).copied().unwrap_or(false) {
                push_mirror_reservoir(
                    &mut mirror_val_buckets[b_idx],
                    &mut mirror_val_seen[b_idx],
                    500,
                    sample,
                    &mut res_rng,
                );
            } else {
                push_mirror_reservoir(
                    &mut mirror_train_buckets[b_idx],
                    &mut mirror_train_seen[b_idx],
                    1600,
                    sample,
                    &mut res_rng,
                );
            }
        }
    }

    let world_model_cosine = if cos_cnt > 0 { (cos_sum / cos_cnt as f64) as f32 } else { 0.0 };
    let mut std_min = f32::INFINITY;
    for dim in 0..12 {
        let n = wm_preds_all.len().max(1) as f64;
        let p_mean = wm_preds_all.iter().map(|p| p[dim] as f64).sum::<f64>() / n;
        let p_var = wm_preds_all.iter().map(|p| (p[dim] as f64 - p_mean).powi(2)).sum::<f64>() / n;
        std_min = std_min.min(p_var.sqrt() as f32);
    }
    let world_model_pred_std_min = if std_min.is_finite() { std_min } else { 0.0 };

    let mut mirror = NeuralSelfMirror::new(seed ^ 0x5E1F, 0.035);
    let (mirror_heldout_acc, mirror_shuffled_acc, mirror_ks5_passed) = train_and_audit_mirror_g1(
        &mut mirror,
        &mirror_train_buckets,
        &mirror_val_buckets,
        n_val_arenas,
        seed,
    );

    let vs_sup = gpu_eval_brain_vs_opponent(
        env.clone(),
        kernels,
        brain,
        &merged,
        &GpuBrainOpponent::SupersonicTactical,
        2,
        eval_games,
        eval_match_secs,
        tick_skip,
        k_passes,
        true,
        false,
        true,
        seed ^ 0x507E_A110,
    )?;

    let g1_passed = world_model_cosine >= 0.94
        && world_model_pred_std_min > 0.03
        && mirror_heldout_acc >= 0.85
        && mirror_ks5_passed
        && vs_sup.win_rate >= 0.95;

    Ok(GpuG1AuditReport {
        world_model_cosine,
        world_model_pred_std_min,
        mirror_heldout_acc,
        mirror_shuffled_acc,
        mirror_ks5_passed,
        vs_supersonic_eval: vs_sup,
        g1_passed,
        wall_secs: t0.elapsed().as_secs_f64(),
    })
}
