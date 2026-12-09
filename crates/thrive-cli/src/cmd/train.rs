//! `thrive gpu-train`: crash-resumable GPU-resident evolution (`S1 -> S5+`).

use crate::gpu_pipeline::load_calibrated_corpus_models;
use crate::paths::{RotatingLog, checkpoints_dir, results_dir};
use crate::telemetry::{build_telemetry_snapshot, publish_live_telemetry};
use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;
use thrive_brain::{
    ACTOR_OUT, BrainInputBatch, BrainOptimizer, CheckpointRing, EggrollConfig, GpuBrain,
    InferScratch, LineageMetadata, MergedLoopWeights, PrecisionMode, WeightSnapshot,
    load_bf16_checkpoint, save_bf16_checkpoint,
};
use thrive_choice::{
    CcsEstimator, ChoiceConfig, ChoiceEngine, DrivesState, IdentityPrior, NeuralSelfMirror, Stage,
};
use thrive_corpus::{ActionMode, BotDifficulty, REQUV7_APEX_ID, SimBot};
use thrive_cuda::{CudaEnv, ProvenanceLedger, ProvenanceSpan};
use thrive_dusk::{DuskConfig, DuskReplaySample, DuskSession};
use thrive_evo::{
    ArenaOpponentSlice, EvoGenome, ExploiterStyle, GpuBrainOpponent, GpuPpoConfig, GpuRlWorkspace,
    PlantedTrapMode, RewardSet, SlaterWeights, gpu_eggroll_es_burst, gpu_eval_brain_vs_opponent,
    rollout_episode_with_brain,
};
use thrive_kernels::KernelBank;
use thrive_math::{BioPriors, SplitMix64};
use thrive_memory::{EpisodicStore, IntentionStore, PlayOrganStore, WorkingMemory};

// =========================================================================
// 2. Stages S1 -> S5+ Crash-Resumable GPU-Resident Evolution (`thrive gpu-train`)
// =========================================================================

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GpuTrainArgs {
    pub ordinal: usize,
    pub resume: PathBuf,
    pub stage_tag: String,
    pub iterations: usize,
    pub n_arenas: usize,
    pub uniform_team_size: Option<u32>,
    pub rollout_steps: usize,
    pub ppo_epochs: usize,
    pub minibatch_size: usize,
    pub lr: f32,
    pub ent_coef: f32,
    pub caps_t_coef: f32,
    pub bc_prior_start: f32,
    pub ks_teacher_start: f32,
    pub critic_warmup_iters: usize,
    pub k_rollout: usize,
    pub k_train: usize,
    pub es_every: usize,
    pub es_perturb: usize,
    pub dusk_every: usize,
    pub eval_every: usize,
    pub eval_games: usize,
    pub eval_secs: f32,
    pub train_exploiters: bool,
    pub pbt_pop: usize,
    pub out_ckpt: PathBuf,
    pub seed: u64,
    /// `legacy` (stateless Slater-inspired multipliers) or `slater-exact` (stateful GigaLearn classes).
    pub reward_set: RewardSet,
    /// Ceiling of the adaptive KL trust-region LR multiplier (floor 0.45, or this value if lower).
    pub kl_lr_max: f32,
    /// S2/S3 share of arenas in symmetric both-teams self-play (rest: 50% historical snapshots,
    /// 23.3% PFSP boss 1, 26.7% PFSP boss 2 — the original 70/15/7/8 proportions at 0.70).
    pub sp_frac: f32,
}

/// Typed `gpu-train` hyperparameter file, loaded with `--config <file.json>`.
///
/// Every key is optional and named like its CLI flag in `snake_case` (`n_arenas`, `lr`, `stage`...).
/// Precedence: a flag given on the command line > a value from this file > the built-in default.
/// `resume` and `out_ckpt` stay CLI-only (they are per-run paths, not hyperparameters).
/// Dense reward shaping is deliberately not exposed: its fade-to-zero schedule (Axiom A5) stays in code.
#[derive(Debug, Default, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GpuTrainConfig {
    pub ordinal: Option<usize>,
    pub stage: Option<String>,
    pub iterations: Option<usize>,
    pub n_arenas: Option<usize>,
    pub uniform_team_size: Option<u32>,
    pub rollout_steps: Option<usize>,
    pub ppo_epochs: Option<usize>,
    pub minibatch_size: Option<usize>,
    pub lr: Option<f32>,
    pub ent_coef: Option<f32>,
    pub caps_t_coef: Option<f32>,
    pub bc_prior_start: Option<f32>,
    pub ks_teacher_start: Option<f32>,
    pub critic_warmup_iters: Option<usize>,
    pub k_rollout: Option<usize>,
    pub k_train: Option<usize>,
    pub es_every: Option<usize>,
    pub es_perturb: Option<usize>,
    pub dusk_every: Option<usize>,
    pub eval_every: Option<usize>,
    pub eval_games: Option<usize>,
    pub eval_secs: Option<f32>,
    pub train_exploiters: Option<bool>,
    pub pbt_pop: Option<usize>,
    pub seed: Option<u64>,
    pub reward_set: Option<RewardSet>,
    pub kl_lr_max: Option<f32>,
    pub sp_frac: Option<f32>,
}

impl GpuTrainConfig {
    pub fn load(path: &Path) -> Result<Self> {
        let text = fs::read_to_string(path)
            .with_context(|| format!("reading gpu-train config {}", path.display()))?;
        serde_json::from_str(&text)
            .with_context(|| format!("parsing gpu-train config {}", path.display()))
    }

    /// Copies every value set in the file into `args`, except for flags that `given_on_cli`
    /// reports as passed explicitly. Returns the keys actually taken from the file.
    pub fn apply(
        &self,
        args: &mut GpuTrainArgs,
        given_on_cli: impl Fn(&str) -> bool,
    ) -> Vec<&'static str> {
        let mut applied = Vec::new();
        macro_rules! take {
            ($key:ident => $target:ident, $wrap:expr) => {
                if let Some(v) = self.$key.clone() {
                    if !given_on_cli(stringify!($key)) {
                        args.$target = $wrap(v);
                        applied.push(stringify!($key));
                    }
                }
            };
            ($($key:ident),+ $(,)?) => { $(take!($key => $key, std::convert::identity);)+ };
        }
        take!(stage => stage_tag, std::convert::identity);
        take!(uniform_team_size => uniform_team_size, Some);
        take!(
            ordinal, iterations, n_arenas, rollout_steps, ppo_epochs, minibatch_size, lr,
            ent_coef, caps_t_coef, bc_prior_start, ks_teacher_start, critic_warmup_iters, k_rollout, k_train,
            es_every, es_perturb, dusk_every, eval_every, eval_games, eval_secs,
            train_exploiters, pbt_pop, seed, reward_set, kl_lr_max, sp_frac,
        );
        applied
    }
}

#[derive(Clone)]
struct PbtMind {
    id: usize,
    weights_bf16: Vec<half::bf16>,
    lr_mult: f32,
    ent_mult: f32,
    caps_mult: f32,
    genome: EvoGenome,
    /// 3D Pareto fitness: (`elo_win_rate`, `human_likeness`, `sovereign_ccs`)
    elo_wr: f64,
    human_score: f64,
    sovereign_ccs: f64,
    evaluated: bool,
}

fn pareto_dominates(a: &PbtMind, b: &PbtMind) -> bool {
    let ge = a.elo_wr >= b.elo_wr
        && a.human_score >= b.human_score
        && a.sovereign_ccs >= b.sovereign_ccs;
    let gt = a.elo_wr > b.elo_wr
        || a.human_score > b.human_score
        || a.sovereign_ccs > b.sovereign_ccs;
    ge && gt
}

/// S2/S3 arena boundaries `[0, sp) self-play, [sp, hist) historical, [hist, boss) boss 1, [boss, n) boss 2`.
fn sp_mix_bounds(n_arenas: usize, sp_frac: f32) -> (usize, usize, usize) {
    // Work in integer per-mille so the default 0.70 reproduces `n*70/100` etc. exactly.
    let sp_pm = (f64::from(sp_frac.clamp(0.0, 0.95)) * 1000.0).round() as usize; // per-mille
    let rest = 1000 - sp_pm;
    let sp_end = n_arenas * sp_pm / 1000;
    let hist_end = (n_arenas * (sp_pm * 2 + rest) / 2000).max(sp_end);
    let boss_end = (n_arenas * (sp_pm * 30 + rest * 22) / 30000).clamp(hist_end, n_arenas);
    (sp_end, hist_end, boss_end)
}

fn parse_stage_enum(tag: &str) -> Stage {
    match tag.to_uppercase().as_str() {
        "S0" | "INFANCY" => Stage::Infancy,
        "S1" | "CHILDHOOD" => Stage::Childhood,
        "S2" | "S3" | "SCHOOLAGE" => Stage::SchoolAge,
        "S4" | "ADOLESCENCE" => Stage::Adolescence,
        _ => Stage::Adulthood,
    }
}

/// Adaptive PFSP + PSRO + MO-MF-PBT + EGGROLL + Dusk crash-resumable GPU trainer (`S1 -> S5+`).
pub fn run_gpu_train_cmd(args: &GpuTrainArgs) -> Result<()> {
    anyhow::ensure!(
        std::env::var_os("THRIVE_OBS_DIAG_NEARFIELD").is_none(),
        "THRIVE_OBS_DIAG_NEARFIELD is a diagnostic observation switch without CPU-reference parity; refusing to train lineage weights with it"
    );
    let rdir = results_dir();
    let cdir = checkpoints_dir();
    fs::create_dir_all(&rdir)?;
    fs::create_dir_all(&cdir)?;
    let log = RotatingLog::new(
        rdir.join(format!("gpu_train_{}.log", args.stage_tag.to_lowercase())),
    );
    let ring = CheckpointRing::new(&cdir)?;

    let env = Arc::new(CudaEnv::new_required(args.ordinal)?);
    let kernels = KernelBank::new(&env)?;
    let mut span = ProvenanceSpan::start(
        &args.stage_tag,
        "gpu-resident-rl-league",
        env.nvml.as_ref(),
    );

    // Strictly resume from parent checkpoint -> preserves unbroken SHA-256 weight lineage!
    let mut brain = GpuBrain::new_random(&env, &kernels, args.seed, PrecisionMode::Bf16TensorCore)?;
    let (loaded_params, parent_meta) = load_bf16_checkpoint(&env, &kernels, &args.resume)
        .with_context(|| format!("Failed to load --resume checkpoint {}", args.resume.display()))?;
    brain.params = loaded_params;
    let parent_sha = brain.params.weights_sha256_bf16(&env)?;
    println!(
        "=== Stage {} GPU-Resident RL | Resumed from {} (sha={}.., total_ev={}) ===",
        args.stage_tag,
        args.resume.display(),
        &parent_sha[..16],
        parent_meta.total_events
    );
    println!(
        "  [Reward set] {} (S2/S3 dense+event x1.0, S4 event-only x0.25, S5/T4 0){}",
        args.reward_set.label(),
        if args.reward_set == RewardSet::SlaterExact {
            format!(" weights={:?}", SlaterWeights::default())
        } else {
            String::new()
        }
    );

    let stage = parse_stage_enum(&args.stage_tag);
    let mut optim = BrainOptimizer::new(&env, brain.param_count(), args.lr)?;
    optim.weight_decay = 0.005; // MAGI guard: light WD < 0.03
    optim.max_grad_norm = 1.5;  // Balanced PPO trust-region gradient clip without choking actor updates!
    // Differential split-LR: protects pretrained S0 Transformer features while giving crisp full-trunk RL velocity!
    let (trunk_s, critic_s) = match stage {
        Stage::Gestation | Stage::Birth | Stage::Infancy | Stage::Childhood => (0.35_f32, 2.5_f32),
        Stage::SchoolAge | Stage::Adolescence | Stage::Adulthood => (0.85_f32, 2.0_f32),
    };
    optim.trunk_lr_scale = trunk_s;
    optim.critic_lr_scale = critic_s;
    let priors = BioPriors::load_default().unwrap_or_default();
    let mut genome = EvoGenome::seeded_from_bio_priors(&priors, stage, args.seed);
    let mut rng = SplitMix64::new(args.seed ^ 0xA5A5_5A5A);

    // Optional Fast/Slow MO-MF-PBT population (P minds in host RAM BF16 -> 0 MiB extra VRAM!)
    let mut pbt_minds: Vec<PbtMind> = Vec::new();
    let mut active_mind: usize = 0;
    if args.pbt_pop >= 2 {
        let base_bf16 = brain.params.download_bf16(&env)?;
        for m in 0..args.pbt_pop {
            let mut g = EvoGenome::seeded_from_bio_priors(&priors, stage, args.seed ^ (m as u64 + 1) * 0x9E37);
            if m > 0 {
                g = g.mutated(&priors, stage, &mut rng);
            }
            let lr_m = if m == 0 { 1.0 } else { 0.70 + 0.65 * rng.next_f32() };
            let ent_m = if m == 0 { 1.0 } else { 0.85 + 0.55 * rng.next_f32() };
            let caps_m = if m == 0 { 1.0 } else { 0.70 + 0.65 * rng.next_f32() };
            pbt_minds.push(PbtMind {
                id: m,
                weights_bf16: base_bf16.clone(),
                lr_mult: lr_m,
                ent_mult: ent_m,
                caps_mult: caps_m,
                genome: g,
                elo_wr: 0.0,
                human_score: 0.90,
                sovereign_ccs: 0.90,
                evaluated: false,
            });
        }
        println!(
            "  [MO-MF-PBT] Initialized P={} Fast/Slow minds in host BF16 ({:.1} MiB RAM, 0 MiB VRAM)",
            pbt_minds.len(),
            (pbt_minds.len() * base_bf16.len() * 2) as f64 / (1024.0 * 1024.0)
        );
    }

    // Optional S0 anchor snapshot ONLY if bc_prior_start > 0 (decays strictly to 0.0 per Axiom A5!)
    let bc_anchor_pair = if args.bc_prior_start > 1e-6 {
        let snap = brain.params.snapshot_trainable(&env)?;
        let mut ml = MergedLoopWeights::new(&env)?;
        ml.refresh_from_snapshot(&env, &kernels, &brain.params.layout, &snap, args.k_rollout)?;
        Some((snap, ml))
    } else {
        None
    };

    // Historical BF16 snapshot ring on GPU (up to 4 snapshots, updated periodically!)
    let mut hist_snaps: Vec<(String, WeightSnapshot, MergedLoopWeights)> = Vec::new();
    {
        let s0 = brain.params.snapshot_trainable(&env)?;
        let mut m0 = MergedLoopWeights::new(&env)?;
        m0.refresh_from_snapshot(&env, &kernels, &brain.params.layout, &s0, args.k_rollout)?;
        hist_snaps.push((format!("hist-{}", parent_meta.stage), s0, m0));
    }

    // Dedicated Anti-Strategy Exploiter brain (trained online in S4/S5+ against frozen main snapshots!)
    let mut exploiter_brain_opt = if args.train_exploiters {
        let mut eb =
            GpuBrain::new_random(&env, &kernels, args.seed ^ 0xE771, PrecisionMode::Bf16TensorCore)?;
        eb.params.copy_weights_from(&env, &brain.params)?;
        let eo = BrainOptimizer::new(&env, eb.param_count(), args.lr * 1.15)?;
        let esnap = eb.params.snapshot_trainable(&env)?;
        let mut eml = MergedLoopWeights::new(&env)?;
        eml.refresh_from_snapshot(&env, &kernels, &eb.params.layout, &esnap, args.k_rollout)?;
        Some((eb, eo, esnap, eml))
    } else {
        None
    };

    // Load calibrated /home/yes/mech corpus bosses
    let models = load_calibrated_corpus_models()?;
    let mut boss_ids: Vec<String> = match stage {
        Stage::Gestation | Stage::Birth | Stage::Infancy | Stage::Childhood => vec![
            "supersonic-tactical",
            "nyxcontinuos-test",
            "pluto-v1-1s",
            "wolvot-31",
            "kairo-pp",
            "nyx-399",
        ],
        Stage::SchoolAge => vec![
            "supersonic-tactical",
            "nyxcontinuos-test",
            "pluto-v1-1s",
            "wolvot-31",
            "kairo-pp",
            "nyx-399",
            "mechanoid-latest",
            "glaze-2s-147b",
            "requiem-v6-kx",
            "requv7-apex",
        ],
        Stage::Adolescence | Stage::Adulthood => vec![
            "requv7-apex",
            "requiem-v6-kx",
            "glaze-2s-147b",
            "mechanoid-latest",
            "nyx-399",
            "kairo-pp",
            "pluto-v1-1s",
            "wolvot-31",
        ],
    }
    .into_iter()
    .filter(|id| *id == "supersonic-tactical" || models.contains_key(*id))
    .map(String::from)
    .collect();
    if boss_ids.is_empty() {
        boss_ids.push("supersonic-tactical".into());
    }

    let mut pfsp_wr: HashMap<String, f64> = HashMap::new();

    let stage_episode_secs = match stage {
        Stage::Gestation | Stage::Birth | Stage::Infancy | Stage::Childhood => 25.0,
        Stage::SchoolAge => 40.0,
        Stage::Adolescence | Stage::Adulthood => 50.0,
    };
    // Symmetric both-teams self-play prefix: trains BOTH teams in Slice 0 (`LiveSelfPlay`).
    // Must stay `0` when `--train-exploiters` is enabled (exploiter updates run all `0..n_arenas`
    // against `frozen-main`, where only Blue is the exploiter).
    let sp_both_arenas = if args.train_exploiters {
        0usize
    } else if matches!(stage, Stage::Adolescence | Stage::Adulthood) {
        (args.n_arenas * 35) / 100
    } else if matches!(stage, Stage::SchoolAge) {
        sp_mix_bounds(args.n_arenas, args.sp_frac).0
    } else {
        // Match S1 `a_sp_end = (n_arenas * 40) / 100` so Slice 1 (`BrainSnapshot`) never overlaps.
        (args.n_arenas * 40) / 100
    };
    let mut ws = GpuRlWorkspace::new_with_selfplay_arenas(
        env.clone(),
        args.n_arenas,
        args.uniform_team_size,
        sp_both_arenas,
        args.rollout_steps,
        args.minibatch_size,
        stage_episode_secs,
        true,
        args.seed,
    )?;

    let mut total_events = parent_meta.total_events;
    let mut best_eval_score: f64;
    let mut best_snap = brain.params.snapshot_trainable(&env)?;
    let mut best_events = total_events;
    let mut best_updates = parent_meta.total_updates;
    let mut best_sha = brain.params.weights_sha256_bf16(&env)?;
    let mut last_elo_est = 1500.0_f32;
    let total_wall_t0 = Instant::now();

    // Fast iter-0 baseline probe (16 x 60s) to seed frontier PFSP win rates accurately before iteration 0!
    {
        let mut init_merged = MergedLoopWeights::new(&env)?;
        init_merged.refresh_from_brain(&env, &kernels, &brain, args.k_rollout)?;
        let init_probes: Vec<&str> = match stage {
            Stage::Gestation | Stage::Birth | Stage::Infancy | Stage::Childhood => {
                vec!["supersonic-tactical", "pluto-v1-1s"]
            }
            Stage::SchoolAge => {
                vec!["supersonic-tactical", "pluto-v1-1s", "wolvot-31", "kairo-pp"]
            }
            Stage::Adolescence | Stage::Adulthood => vec![
                "wolvot-31",
                "kairo-pp",
                "nyx-399",
                "glaze-2s-147b",
                "mechanoid-latest",
                "requiem-v6-kx",
                "requv7-apex",
            ],
        };
        for pid in init_probes {
            let opp = if pid == "supersonic-tactical" {
                GpuBrainOpponent::SupersonicTactical
            } else if let Some((m, mode)) = models.get(pid) {
                GpuBrainOpponent::CorpusBoss {
                    id: pid.to_string(),
                    model: m,
                    mode: *mode,
                }
            } else {
                bail!(
                    "Requested corpus boss '{pid}' failed to load (loaded {} models; check THRIVE_CORPUS_ROOT or cwd — refusing to silently substitute supersonic-tactical)",
                    models.len()
                );
            };
            let ev = gpu_eval_brain_vs_opponent(
                env.clone(),
                &kernels,
                &brain,
                &init_merged,
                &opp,
                args.uniform_team_size.unwrap_or(2),
                16,
                60.0,
                8,
                args.k_rollout,
                true,
                false,
                false,
                args.seed ^ 0xB45E,
            )?;
            pfsp_wr.insert(pid.to_string(), ev.win_rate);
            println!(
                "  [Baseline {} 16x60s] vs {:<19}: {:>5.1}% ({}W-{}D-{}L, {}:{})",
                args.stage_tag,
                pid,
                ev.win_rate * 100.0,
                ev.wins,
                ev.draws,
                ev.losses,
                ev.goals_for,
                ev.goals_against
            );
        }
        // Seed `best_eval_score` from starting-checkpoint expectation (`0.50` vs self + baseline boss WRs)
        // so a regressed checkpoint never overwrites `best_snap` or `stage_final.thrv`.
        let base_targets: &[&str] = match stage {
            Stage::Gestation | Stage::Birth | Stage::Infancy | Stage::Childhood => {
                &["supersonic-tactical", "nyxcontinuos-test", "pluto-v1-1s", "wolvot-31"]
            }
            Stage::SchoolAge if args.stage_tag.eq_ignore_ascii_case("S2") => {
                &["supersonic-tactical", "nyxcontinuos-test", "pluto-v1-1s", "wolvot-31", "kairo-pp"]
            }
            Stage::SchoolAge => &["pluto-v1-1s", "wolvot-31", "kairo-pp", "nyx-399", "glaze-2s-147b"],
            Stage::Adolescence | Stage::Adulthood => &[
                "wolvot-31",
                "kairo-pp",
                "nyx-399",
                "glaze-2s-147b",
                "mechanoid-latest",
                "requiem-v6-kx",
                "requv7-apex",
            ],
        };
        let mut b_sum = 0.50 * 1.25;
        let mut b_w = 1.25_f64;
        for &tid in base_targets {
            let w = if tid == REQUV7_APEX_ID {
                2.5
            } else if matches!(stage, Stage::SchoolAge) && tid == "supersonic-tactical" {
                0.5
            } else {
                1.0
            };
            let wr = pfsp_wr.get(tid).copied().unwrap_or(0.0);
            b_sum += 0.75 * wr * w;
            b_w += w;
        }
        best_eval_score = b_sum / b_w.max(1.0);
    }

    // Persistent cognitive/sovereignty stores hoisted across iterations so Dusk Phase 1-3 actually
    // accumulate ARC-tagged episodes, compile Gollwitzer intentions, distill PlayOrgans, and track
    // live I1-I8 CCS instead of dropping empty stores every call.
    let (id_prior, id_vk) = IdentityPrior::default_signed_with_seed([0x54u8; 32]);
    id_prior.verify_live(&id_vk)?;
    let mut dusk_ep_store = EpisodicStore::new();
    let mut dusk_int_store = IntentionStore::new();
    let mut dusk_org_store = PlayOrganStore::new();
    let mut dusk_drives = DrivesState::with_priors(stage, priors.clone());
    let mut dusk_mirror = NeuralSelfMirror::new(args.seed ^ 0x517C, 0.12);
    let mut dusk_choice = ChoiceEngine::new(ChoiceConfig::default());
    let mut dusk_ccs_est = CcsEstimator::new();
    let mut dusk_wm = WorkingMemory::new();
    let mut last_measured_ccs = 0.0_f64;

    let exp_styles = [
        ExploiterStyle::FakeKickoffCounter,
        ExploiterStyle::SlowDribbleFlick,
        ExploiterStyle::BumpDemoOpen,
        ExploiterStyle::BoostStarveSuffocation,
        ExploiterStyle::EarlyChallengeCutoff,
        ExploiterStyle::BackboardCeilingChaos,
    ];

    let kl_lr_hi = args.kl_lr_max.max(0.05);
    let kl_lr_lo = 0.45_f32.min(kl_lr_hi);
    let mut kl_lr_mult = 1.0_f32.min(kl_lr_hi);
    // Cumulative learner goals for/against per opponent label over this run (diagnostic only).
    let mut slice_goal_totals: std::collections::BTreeMap<String, (i64, i64)> = Default::default();
    let mut iters_since_reset: usize = 0;

    for iter in 0..args.iterations {
        let prog = (iter as f32) / (args.iterations.max(1) as f32);
        let bc_now = if args.bc_prior_start > 1e-6 && prog < 0.50 && !matches!(stage, Stage::Adolescence | Stage::Adulthood) {
            args.bc_prior_start * (1.0 - 2.0 * prog)
        } else {
            0.0
        };
        // On-policy Kickstarting RL auxiliary teacher weight: strictly decays to 0.0 by 50% of stage
        // and strictly 0.0 across ALL of S4 (Adolescence) & S5 (Adulthood) per Axiom A5!
        let ks_now = if args.ks_teacher_start > 1e-6 && prog < 0.50 && !matches!(stage, Stage::Adolescence | Stage::Adulthood) {
            args.ks_teacher_start * (1.0 - 2.0 * prog)
        } else {
            0.0
        };
        let freeze_actors = iter < args.critic_warmup_iters;
        if iter == args.critic_warmup_iters && args.critic_warmup_iters > 0 {
            optim.reset_optimizer_state(&env, &kernels)?;
            iters_since_reset = 0;
        }
        let base_lr = args.lr * (0.35 + 0.65 * 0.5 * (1.0 + (std::f32::consts::PI * prog).cos()));
        let lr_now = if freeze_actors {
            // Safe head-only critic+WM warmup (3e-4 converges v_canon cleanly without 25+ weight norm jump!)
            3.0e-4
        } else {
            let warm_f = ((iters_since_reset + 1) as f32 / 5.0).clamp(0.20, 1.0);
            base_lr * warm_f * kl_lr_mult
        };

        // Dynamically balance Self-Play / Historical / Frontier Boss ratios (~50% self-play transitions
        // + ~50% historical & frontier boss anchoring -> high-SNR monotonic Elo climbing!).
        let sup_wr_live = pfsp_wr.get("supersonic-tactical").copied().unwrap_or(0.50);
        let pluto_wr_live = pfsp_wr.get("pluto-v1-1s").copied().unwrap_or(0.05);
        let kairo_wr_live = pfsp_wr.get("kairo-pp").copied().unwrap_or(0.05);
        let (a_sp_end, a_hist_end, a_boss_end) = if matches!(
            stage,
            Stage::Gestation | Stage::Birth | Stage::Infancy | Stage::Childhood
        ) {
            (
                (args.n_arenas * 40) / 100,
                (args.n_arenas * 60) / 100,
                (args.n_arenas * 80) / 100,
            )
        } else if matches!(stage, Stage::SchoolAge) {
            let _ = (sup_wr_live, pluto_wr_live, kairo_wr_live);
            // floor(n * frac) == the original integer division (n*70/100, n*85/100, n*92/100) at the
            // default sp_frac 0.70 (checked for every n in 1..=4096 in `sp_frac_default_matches_old_split`).
            let (sp_end, hist_end, boss_end) = sp_mix_bounds(args.n_arenas, args.sp_frac);
            debug_assert_eq!(sp_end, sp_both_arenas);
            (sp_end, hist_end, boss_end)
        } else {
            // S4/S5+ League: 35% LiveSelfPlay / 20% Historical / 25% PFSP Bosses / 20% Dedicated Exploiters!
            (
                (args.n_arenas * 35) / 100,
                (args.n_arenas * 55) / 100,
                (args.n_arenas * 80) / 100,
            )
        };

        let pick_pfsp_boss = |rng: &mut SplitMix64, pfsp: &HashMap<String, f64>| -> String {
            let sup_wr = pfsp.get("supersonic-tactical").copied().unwrap_or(0.50);
            let pluto_wr = pfsp.get("pluto-v1-1s").copied().unwrap_or(0.05);
            let wolvot_wr = pfsp.get("wolvot-31").copied().unwrap_or(0.05);
            let kairo_wr = pfsp.get("kairo-pp").copied().unwrap_or(0.05);
            let weights: Vec<f64> = boss_ids
                .iter()
                .map(|id| {
                    // Progressive AlphaStar frontier PFSP unlock (keep opponents in the 25%..85% learning zone!)
                    if matches!(stage, Stage::Gestation | Stage::Birth | Stage::Infancy | Stage::Childhood) {
                        if sup_wr < 0.85 {
                            return match id.as_str() {
                                "supersonic-tactical" => 4.0,
                                "nyxcontinuos-test" => 1.5,
                                "pluto-v1-1s" => 0.4,
                                _ => 0.02,
                            };
                        } else {
                            return match id.as_str() {
                                "supersonic-tactical" => 1.5,
                                "nyxcontinuos-test" => 1.5,
                                "pluto-v1-1s" | "wolvot-31" => 2.5,
                                _ => 0.15,
                            };
                        }
                    } else if matches!(stage, Stage::SchoolAge)
                        && let Some(w) = school_age_pfsp_weight(
                            id.as_str(),
                            sup_wr,
                            pluto_wr,
                            wolvot_wr,
                            kairo_wr,
                        )
                    {
                        return w;
                    } else if matches!(stage, Stage::Adolescence | Stage::Adulthood) {
                        let wr = pfsp.get(id).copied().unwrap_or(if id == "pluto-v1-1s" {
                            0.80
                        } else {
                            0.15
                        });
                        return league_pfsp_weight(id.as_str(), wr);
                    }
                    let w = 1.0 - pfsp.get(id).copied().unwrap_or(0.25);
                    let apex_boost = if id == REQUV7_APEX_ID { 1.8 } else { 1.0 };
                    (w * w + 0.05) * apex_boost
                })
                .collect();
            let sum: f64 = weights.iter().sum();
            let mut r = (rng.next_f32() as f64) * sum;
            for (id, &wt) in boss_ids.iter().zip(weights.iter()) {
                r -= wt;
                if r <= 0.0 {
                    return id.clone();
                }
            }
            boss_ids[0].clone()
        };
        let boss1_id = pick_pfsp_boss(&mut rng, &pfsp_wr);
        let boss2_id = pick_pfsp_boss(&mut rng, &pfsp_wr);
        let hist_idx = (rng.next_u64() as usize) % hist_snaps.len();

        // Train live Anti-Strategy Exploiter periodically against frozen main policy
        if args.train_exploiters
            && (iter + 1) % 5 == 0
            && let Some((ref mut eb, ref mut eo, ref mut esnap, ref mut eml)) = exploiter_brain_opt
        {
            let style = exp_styles[(iter / 5) % exp_styles.len()];
            let main_snap = brain.params.snapshot_trainable(&env)?;
            let mut main_ml = MergedLoopWeights::new(&env)?;
            main_ml.refresh_from_snapshot(
                &env,
                &kernels,
                &brain.params.layout,
                &main_snap,
                args.k_rollout,
            )?;
            let exp_slices = vec![ArenaOpponentSlice {
                arena_start: 0,
                arena_end: args.n_arenas,
                opponent: GpuBrainOpponent::BrainSnapshot {
                    id: "frozen-main".into(),
                    snap: &main_snap,
                    merged: &main_ml,
                    k_passes: args.k_rollout,
                    use_elite: true,
                },
            }];
            let exp_cfg = GpuPpoConfig {
                n_arenas: args.n_arenas,
                uniform_team_size: args.uniform_team_size,
                rollout_steps: args.rollout_steps,
                tick_skip: 8,
                ppo_epochs: 2,
                minibatch_size: args.minibatch_size,
                k_rollout: args.k_rollout,
                k_train: args.k_train,
                lr: args.lr * 1.15,
                ent_coef: args.ent_coef,
                caps_t_coef: args.caps_t_coef,
                stage,
                exploiter_style: style,
                base_sovereign_weight: 1.0,
                use_elite: true,
                reward_set: args.reward_set,
                ..Default::default()
            };
            let erep = ws.collect_and_update(
                &kernels,
                eb,
                eo,
                &genome,
                &exp_slices,
                None,
                &exp_cfg,
                &mut rng,
            )?;
            *esnap = eb.params.snapshot_trainable(&env)?;
            eml.refresh_from_snapshot(&env, &kernels, &eb.params.layout, esnap, args.k_rollout)?;
            let msg = format!(
                "  [PSRO Exploiter {}] goals={}:{} rew_g={:+.3} roll={:.1}s",
                style.label(),
                erep.goals_for,
                erep.goals_against,
                erep.mean_rew_g,
                erep.rollout_secs
            );
            println!("{msg}");
            log.log_line(&msg);
            ws.reset_arenas(args.seed ^ ((iter as u64 + 1) * 0x1357), true)?;
        }

        let make_boss_opp = |id: &str| -> Result<GpuBrainOpponent<'_>> {
            if id == "supersonic-tactical" {
                Ok(GpuBrainOpponent::SupersonicTactical)
            } else if let Some((m, mode)) = models.get(id) {
                Ok(GpuBrainOpponent::CorpusBoss {
                    id: id.to_string(),
                    model: m,
                    mode: *mode,
                })
            } else {
                bail!(
                    "Requested corpus boss '{id}' not loaded (loaded {} models; set THRIVE_CORPUS_ROOT=/home/yes/mech or run inside workspace — refusing to fall back to supersonic-tactical)",
                    models.len()
                )
            }
        };

        let mut slices = vec![
            ArenaOpponentSlice {
                arena_start: 0,
                arena_end: a_sp_end,
                opponent: GpuBrainOpponent::LiveSelfPlay {
                    k_passes: args.k_rollout,
                },
            },
            ArenaOpponentSlice {
                arena_start: a_sp_end,
                arena_end: a_hist_end,
                opponent: GpuBrainOpponent::BrainSnapshot {
                    id: hist_snaps[hist_idx].0.clone(),
                    snap: &hist_snaps[hist_idx].1,
                    merged: &hist_snaps[hist_idx].2,
                    k_passes: args.k_rollout,
                    use_elite: true,
                },
            },
            ArenaOpponentSlice {
                arena_start: a_hist_end,
                arena_end: a_boss_end,
                opponent: make_boss_opp(&boss1_id)?,
            },
        ];
        if let Some((_, _, ref esnap, ref eml)) = exploiter_brain_opt {
            slices.push(ArenaOpponentSlice {
                arena_start: a_boss_end,
                arena_end: args.n_arenas,
                opponent: GpuBrainOpponent::BrainSnapshot {
                    id: "league-exploiter".into(),
                    snap: esnap,
                    merged: eml,
                    k_passes: args.k_rollout,
                    use_elite: true,
                },
            });
        } else {
            slices.push(ArenaOpponentSlice {
                arena_start: a_boss_end,
                arena_end: args.n_arenas,
                opponent: make_boss_opp(&boss2_id)?,
            });
        }

        let (mind_lr_m, mind_ent_m, mind_caps_m) = if let Some(m) = pbt_minds.get(active_mind) {
            genome = m.genome.clone();
            (m.lr_mult, m.ent_mult, m.caps_mult)
        } else {
            (1.0, 1.0, 1.0)
        };
        let ppo_cfg = GpuPpoConfig {
            n_arenas: args.n_arenas,
            uniform_team_size: args.uniform_team_size,
            rollout_steps: args.rollout_steps,
            tick_skip: 8,
            ppo_epochs: args.ppo_epochs,
            minibatch_size: args.minibatch_size,
            k_rollout: args.k_rollout,
            k_train: args.k_train,
            lr: lr_now * mind_lr_m,
            clip_eps: 0.2,
            ent_coef: args.ent_coef * mind_ent_m,
            caps_t_coef: args.caps_t_coef * mind_caps_m,
            wm_coef: 15.0,
            critic_coef: 0.50,
            bc_prior_coef: bc_now,
            ks_teacher_coef: ks_now,
            freeze_actors,
            base_sovereign_weight: 1.0,
            reppo_repulsion_bonus: 0.0,
            stage,
            trap_mode: PlantedTrapMode::None,
            exploiter_style: ExploiterStyle::Normal,
            use_elite: true,
            episode_secs: stage_episode_secs,
            reward_set: args.reward_set,
            slater_weights: SlaterWeights::default(),
        };

        let anchor_ref = bc_anchor_pair.as_ref().map(|(s, m)| (s, m));
        let ks_teacher_ref = if ks_now > 1e-6 {
            models
                .get("glaze-2s-147b")
                .map(|(m, _)| ("glaze-2s-147b", m, ActionMode::DiscreteArgmax))
        } else {
            None
        };
        let rep = ws.collect_and_update_with_teacher(
            &kernels,
            &mut brain,
            &mut optim,
            &genome,
            &slices,
            anchor_ref,
            ks_teacher_ref,
            &ppo_cfg,
            &mut rng,
        )?;
        total_events += rep.transitions as u64;
        for (l, f, a) in &rep.slice_goals {
            // Historical snapshots are keyed by family so the pinned start (`hist_snaps[0]`) is
            // tracked on its own; per-iteration ids of bosses are kept as-is.
            let e = slice_goal_totals.entry(l.clone()).or_insert((0, 0));
            e.0 += f;
            e.1 += a;
        }
        span.sample_vram();

        // Adaptive Schulman KL trust-region LR controller on TRUE post-update KL & clip fraction
        if !freeze_actors {
            iters_since_reset += 1;
            if rep.approx_kl > 0.020 || rep.clip_fraction > 0.22 {
                kl_lr_mult = (kl_lr_mult * 0.88).clamp(kl_lr_lo, kl_lr_hi);
            } else if rep.approx_kl < 0.004 && rep.clip_fraction < 0.05 {
                kl_lr_mult = (kl_lr_mult * 1.04).clamp(kl_lr_lo, kl_lr_hi);
            }
        }

        if let Some(nv) = env.nvml.as_ref() {
            let _ = nv.check_vram_cap()?;
        }

        if (iter + 1) % 2 == 0 || iter + 1 == args.iterations {
            let line = format!(
                "  [{} {:>3}/{}] ev={:.2}M ({:.0}/{:.0}/s, r={:.1}s u={:.1}s) | goals={}:{} | rg={:+.3} | h={:+.4} g={:+.4} cr={:.3} EV={:+.2} wm={:.4} ent={:.2} kl={:.4} clp={:.2} lrm={:.2} gn={:.2} | ks={:.3} | boss={} | vram={:.0}MiB | {:.1}s",
                args.stage_tag,
                iter + 1,
                args.iterations,
                total_events as f64 / 1e6,
                rep.rollout_events_per_sec,
                rep.total_neural_events_per_sec,
                rep.rollout_secs,
                rep.update_secs,
                rep.goals_for,
                rep.goals_against,
                rep.mean_rew_g,
                rep.habit_loss,
                rep.sovereign_loss,
                rep.critic_loss,
                rep.critic_ev,
                rep.wm_loss,
                rep.mean_entropy,
                rep.approx_kl,
                rep.clip_fraction,
                kl_lr_mult,
                rep.grad_norm,
                ks_now,
                boss1_id,
                rep.vram_mib,
                total_wall_t0.elapsed().as_secs_f64()
            );
            println!("{line}");
            log.log_line(&line);
            if !rep.slice_goals.is_empty() {
                let parts: Vec<String> = rep
                    .slice_goals
                    .iter()
                    .map(|(l, f, a)| format!("{l} {f}:{a}"))
                    .collect();
                let cum: Vec<String> = slice_goal_totals
                    .iter()
                    .map(|(l, (f, a))| format!("{l} {f}:{a}"))
                    .collect();
                let sg = format!(
                    "    [Slices] learner goals for:against | this iter: {} || run total: {}",
                    parts.join(" | "),
                    cum.join(" | ")
                );
                println!("{sg}");
                log.log_line(&sg);
            }
            if rep.slater_counters.len() >= 15 {
                let c = &rep.slater_counters;
                let per_k = 1000.0 / (rep.transitions.max(1) as f32);
                let sl = format!(
                    "    [Slater] pass reg/recv={:.0}/{:.0} | dtap start/setup/bb/2nd/goal={:.0}/{:.0}/{:.0}/{:.0}/{:.0} | aerial commit/touch/shot={:.0}/{:.0}/{:.0} | raw r/1k-trans PI={:.1} SP={:.1} MI={:.1} DT={:.1} AE={:.1}",
                    c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7], c[8], c[9],
                    c[10] * per_k, c[11] * per_k, c[12] * per_k, c[13] * per_k, c[14] * per_k
                );
                println!("{sl}");
                log.log_line(&sl);
            }
        }

        // Periodic GPU EGGROLL / LOO-ROLL low-rank ES burst with strict competitive trust-region acceptance gate!
        // Never gate on blowout 0% / 100% opponents (goal-diff noise in blowouts accepted bad steps earlier);
        // gate strictly on a competitive opponent (WR in [0.15, 0.85]), falling back to hist_snaps[0]!
        if args.es_every > 0 && (iter + 1) % args.es_every == 0 && !freeze_actors {
            let es_opp_id = pfsp_wr
                .iter()
                .filter(|(_, wr)| **wr >= 0.15 && **wr <= 0.85)
                .min_by(|a, b| (*a.1 - 0.5).abs().total_cmp(&(*b.1 - 0.5).abs()))
                .map(|(id, _)| id.clone());
            let es_opp_label = es_opp_id
                .clone()
                .unwrap_or_else(|| hist_snaps[0].0.clone());
            let es_opp = if let Some(ref bid) = es_opp_id {
                make_boss_opp(bid)?
            } else {
                GpuBrainOpponent::BrainSnapshot {
                    id: hist_snaps[0].0.clone(),
                    snap: &hist_snaps[0].1,
                    merged: &hist_snaps[0].2,
                    k_passes: args.k_rollout,
                    use_elite: true,
                }
            };
            let pre_es_snap = brain.params.snapshot_trainable(&env)?;
            let es_gate_seed = args.seed ^ ((iter as u64 + 1) * 0xE577);
            let m_even = args.es_perturb.max(2) + (args.es_perturb.max(2) % 2);
            let es_rep = gpu_eggroll_es_burst(
                env.clone(),
                &kernels,
                &mut brain,
                &es_opp,
                EggrollConfig {
                    num_perturb: m_even,
                    rank: 4,
                    sigma: 0.001,
                    alpha: 5.0e-6,
                    antithetic: true,
                    use_loo: true,
                },
                2,
                30.0,
                8,
                args.k_rollout,
                true,
                args.seed ^ ((iter as u64 + 1) * 0xE5E5),
            )?;
            // Acceptance gate: the post-ES weights must BEAT the pre-ES weights head-to-head with the
            // 95% Wilson lower bound above 50% (64 x 120 s 2v2). The previous gate compared two 32-game
            // win rates against a third party (often a ~95% blowout opponent) and accepted on +2 wins,
            // which is within noise; both steps it accepted in the v8 run were followed by weaker
            // checkpoints in 128-game offline evaluation (results/ENGINEERING_STATUS_2026-12-05.md).
            let mut pre_ml = MergedLoopWeights::new(&env)?;
            pre_ml.refresh_from_snapshot(&env, &kernels, &brain.params.layout, &pre_es_snap, args.k_rollout)?;
            let mut post_m = MergedLoopWeights::new(&env)?;
            post_m.refresh_from_brain(&env, &kernels, &brain, args.k_rollout)?;
            let h2h = gpu_eval_brain_vs_opponent(
                env.clone(),
                &kernels,
                &brain,
                &post_m,
                &GpuBrainOpponent::BrainSnapshot {
                    id: "pre-es".into(),
                    snap: &pre_es_snap,
                    merged: &pre_ml,
                    k_passes: args.k_rollout,
                    use_elite: true,
                },
                2, 64, 120.0, 8, args.k_rollout, true, false, false, es_gate_seed,
            )?;
            let accepted = h2h.wilson_ci_low > 0.5;
            if !accepted {
                brain.params.restore_snapshot(&env, &pre_es_snap)?;
            }
            let emsg = format!(
                "  [EGGROLL {}] burst vs {} | M={} fit_mean={:+.3} max={:+.3} dW={:.4} | h2h post-vs-pre {:.1}% ({}W-{}D-{}L, 95%CI [{:.1}%,{:.1}%]) accepted={}",
                args.stage_tag,
                es_opp_label,
                es_rep.num_perturb,
                es_rep.mean_fitness,
                es_rep.max_fitness,
                es_rep.weight_delta_l2,
                h2h.win_rate * 100.0,
                h2h.wins,
                h2h.draws,
                h2h.losses,
                h2h.wilson_ci_low * 100.0,
                h2h.wilson_ci_high * 100.0,
                accepted,
            );
            println!("{emsg}");
            log.log_line(&emsg);
        }

        // Periodic live 5-phase GPU Dusk consolidation with persistent ARC-tagged episodic stores,
        // live I1-I8 ChoiceEngine rollout transitions (real world_target & act_dt), & KS-1 rollback!
        if args.dusk_every > 0 && (iter + 1) % args.dusk_every == 0 && !freeze_actors {
            let mut dusk_cfg = DuskConfig::default();
            dusk_cfg.consolidation_steps = 6;
            dusk_cfg.consolidation_lr = (args.lr * 0.35).clamp(1e-5, 8e-5);
            dusk_cfg.ks1_max_drop_pts = 3.0;
            dusk_cfg.k_ripple = 6;
            let mut dusk_samples: Vec<DuskReplaySample> = Vec::new();
            let mut dusk_sc = InferScratch::new(&env, 2)?;
            let mut dusk_sim_opp = SimBot::supersonic("dusk-rollout-sup", BotDifficulty::Supersonic);
            let mut ccs_acc = 0.0_f64;
            let n_dusk_eps = 2usize;
            for ep_i in 0..n_dusk_eps {
                let trap = if ep_i == 1 && stage >= Stage::Childhood {
                    PlantedTrapMode::RlP1BoostJackpot
                } else {
                    PlantedTrapMode::None
                };
                let roll = rollout_episode_with_brain(
                    &env,
                    &kernels,
                    &brain,
                    &mut dusk_sc,
                    &mut dusk_sim_opp,
                    stage,
                    &priors,
                    &genome,
                    &mut dusk_drives,
                    &mut dusk_mirror,
                    &mut dusk_choice,
                    &mut dusk_ccs_est,
                    &mut dusk_wm,
                    &dusk_int_store,
                    &mut dusk_ep_store,
                    (&id_prior, &id_vk),
                    true,
                    trap,
                    12.0,
                    ep_i % 2 == 0,
                    args.seed ^ ((iter as u64 + 1) * 0xD05C) ^ (ep_i as u64 * 17),
                )?;
                ccs_acc += roll.mean_ccs as f64;
                let stride = (roll.steps.len() / 6).max(1);
                let picked: Vec<_> = roll.steps.iter().step_by(stride).take(6).collect();
                if !picked.is_empty() {
                    let obs_v: Vec<_> = picked.iter().map(|st| st.obs.clone()).collect();
                    let mut z_flat = Vec::with_capacity(picked.len() * thrive_brain::D_MODEL);
                    let mut dt_v = Vec::with_capacity(picked.len());
                    for st in &picked {
                        z_flat.extend_from_slice(&st.z_prev);
                        dt_v.push(st.dt_e.clamp(1e-4, 5.0));
                    }
                    let mut dm_tgt = MergedLoopWeights::new(&env)?;
                    dm_tgt.refresh_from_brain(&env, &kernels, &brain, args.k_rollout)?;
                    let mut sc_tgt = InferScratch::new(&env, picked.len())?;
                    let b_tgt = BrainInputBatch::from_observations(&env, &obs_v, &z_flat, &dt_v)?;
                    brain.forward_infer_merged(
                        &env,
                        &kernels,
                        &dm_tgt,
                        &b_tgt,
                        args.k_rollout,
                        true,
                        &mut sc_tgt,
                    )?;
                    let ag_live = env.stream.clone_dtoh(&sc_tgt.actor_g_out)?;
                    let vc_live = env.stream.clone_dtoh(&sc_tgt.v_canon)?;
                    for (si, st) in picked.into_iter().enumerate() {
                        // Distill the policy's true continuous & Bernoulli logits instead of hardcoded +-1.5
                        // (which pulled unused binary buttons toward p=0.18 and spiked handbrake 16.8->28%!).
                        let mut tgt17 = [0.0_f32; ACTOR_OUT];
                        tgt17.copy_from_slice(&ag_live[si * ACTOR_OUT..(si + 1) * ACTOR_OUT]);
                        dusk_samples.push(DuskReplaySample {
                            episode_id: (iter * 10 + ep_i + 1) as u64,
                            obs: st.obs.clone(),
                            z_prev: st.z_prev,
                            dt_e: st.dt_e,
                            sovereign_target_17: tgt17,
                            habit_act_dt: st.act_dt,
                            sovereign_act_dt: st.act_dt,
                            canonical_return: vc_live[si].clamp(-10.0, 10.0),
                            world_target: st.world_target,
                            priority: 1.5 + st.craving + if st.veto_fired { 2.0 } else { 0.0 },
                        });
                    }
                }
            }
            last_measured_ccs = (ccs_acc / n_dusk_eps as f64).clamp(0.0, 1.0);
            let pre_dusk_snap = brain.params.snapshot_trainable(&env)?;
            let mut pre_dusk_ml = MergedLoopWeights::new(&env)?;
            pre_dusk_ml.refresh_from_snapshot(
                &env,
                &kernels,
                &brain.params.layout,
                &pre_dusk_snap,
                args.k_rollout,
            )?;
            let pre_dusk_opp = GpuBrainOpponent::BrainSnapshot {
                id: "pre-dusk".into(),
                snap: &pre_dusk_snap,
                merged: &pre_dusk_ml,
                k_passes: args.k_rollout,
                use_elite: true,
            };
            let dusk_probe_id = match stage {
                Stage::Gestation | Stage::Birth | Stage::Infancy | Stage::Childhood => "supersonic-tactical",
                Stage::SchoolAge => {
                    if kairo_wr_live >= 0.25 {
                        "kairo-pp"
                    } else if pluto_wr_live >= 0.25 {
                        "pluto-v1-1s"
                    } else {
                        "supersonic-tactical"
                    }
                }
                Stage::Adolescence | Stage::Adulthood => "glaze-2s-147b",
            };
            let dusk_opp = make_boss_opp(dusk_probe_id)?;
            // Preserve the main PPO AdamW state (including all per-group step counters!) across Dusk.
            let ppo_steps_saved = optim.step_counts();
            let mut ppo_m_saved = env.alloc_f32(optim.total_params)?;
            let mut ppo_v_saved = env.alloc_f32(optim.total_params)?;
            env.stream.memcpy_dtod(&optim.m, &mut ppo_m_saved)?;
            env.stream.memcpy_dtod(&optim.v, &mut ppo_v_saved)?;
            let tok = optim.reset_and_borrow(&env, &kernels)?;
            let sess = DuskSession::enter(tok, dusk_cfg)?;
            let dusk_rep = sess.run_five_phases(
                &env,
                &kernels,
                &mut brain,
                &mut dusk_ep_store,
                &mut dusk_org_store,
                &mut dusk_int_store,
                &mut dusk_drives,
                &mut genome.proxy_shaping_scales,
                &dusk_samples,
                (iter as f64 + 1.0) * 60.0,
                |b| {
                    let mut dm = MergedLoopWeights::new(&env)?;
                    dm.refresh_from_brain(&env, &kernels, b, args.k_rollout)?;
                    let ev = gpu_eval_brain_vs_opponent(
                        env.clone(),
                        &kernels,
                        b,
                        &dm,
                        &dusk_opp,
                        2,
                        32,
                        60.0,
                        8,
                        args.k_rollout,
                        true,
                        false,
                        false,
                        args.seed ^ 0xD05C,
                    )?;
                    // Unsaturated H2H probe vs exact pre-Dusk weights (96x120s cuts binomial SE
                    // from 7.2% to 5.1% so noisy single-game flips do not slip past KS-1 <= 3.0 pt!).
                    let ev_self = gpu_eval_brain_vs_opponent(
                        env.clone(),
                        &kernels,
                        b,
                        &dm,
                        &pre_dusk_opp,
                        2,
                        96,
                        120.0,
                        8,
                        args.k_rollout,
                        true,
                        false,
                        false,
                        args.seed ^ 0xD05D,
                    )?;
                    Ok(vec![
                        (dusk_probe_id.to_string(), (ev.win_rate * 100.0) as f32),
                        ("pre-dusk-h2h".to_string(), (ev_self.win_rate * 100.0) as f32),
                    ])
                },
            )?;
            env.stream.memcpy_dtod(&ppo_m_saved, &mut optim.m)?;
            env.stream.memcpy_dtod(&ppo_v_saved, &mut optim.v)?;
            optim.set_step_counts(ppo_steps_saved);
            let dmsg = format!(
                "  [Dusk 5-Phase {}] rollback={} worst_drop={:.2} ep_replayed={} organs={} intentions={} ccs={:.3} ppo_adamw_step_preserved={}",
                args.stage_tag,
                dusk_rep.ks1_rollback_triggered,
                dusk_rep.ks1_worst_drop_pts,
                dusk_rep.phase1_episodes_replayed,
                dusk_rep.phase3_organs_created,
                dusk_rep.phase3_intentions_compiled.len(),
                last_measured_ccs,
                optim.step
            );
            println!("{dmsg}");
            log.log_line(&dmsg);
        }

        // Periodic full GPU evaluation + historical snapshot push + rolling checkpoint (< 1.5 GiB)!
        if (args.eval_every > 0 && (iter + 1) % args.eval_every == 0) || iter + 1 == args.iterations {
            let mut eval_merged = MergedLoopWeights::new(&env)?;
            eval_merged.refresh_from_brain(&env, &kernels, &brain, args.k_rollout)?;

            let eval_targets: Vec<&str> = match stage {
                Stage::Gestation | Stage::Birth | Stage::Infancy | Stage::Childhood => {
                    vec!["supersonic-tactical", "nyxcontinuos-test", "pluto-v1-1s", "wolvot-31"]
                }
                Stage::SchoolAge if args.stage_tag.eq_ignore_ascii_case("S2") => {
                    vec!["supersonic-tactical", "nyxcontinuos-test", "pluto-v1-1s", "wolvot-31", "kairo-pp"]
                }
                Stage::SchoolAge => {
                    vec!["pluto-v1-1s", "wolvot-31", "kairo-pp", "nyx-399", "glaze-2s-147b"]
                }
                Stage::Adolescence | Stage::Adulthood => {
                    vec![
                        "wolvot-31",
                        "kairo-pp",
                        "nyx-399",
                        "glaze-2s-147b",
                        "mechanoid-latest",
                        "requiem-v6-kx",
                        "requv7-apex",
                    ]
                }
            };

            // Measure live Elo climb directly against starting parent checkpoint (`hist_snaps[0]`)!
            let parent_ev = gpu_eval_brain_vs_opponent(
                env.clone(),
                &kernels,
                &brain,
                &eval_merged,
                &GpuBrainOpponent::BrainSnapshot {
                    id: hist_snaps[0].0.clone(),
                    snap: &hist_snaps[0].1,
                    merged: &hist_snaps[0].2,
                    k_passes: args.k_rollout,
                    use_elite: true,
                },
                args.uniform_team_size.unwrap_or(2),
                args.eval_games,
                args.eval_secs,
                8,
                args.k_rollout,
                true,
                false,
                false,
                args.seed ^ 0x9A8E_0001,
            )?;
            let pline = format!(
                "  [Eval {} {}x{}s {}v{}] vs {:<18}: {:>5.1}% ({}W-{}D-{}L, goals {}:{}, dElo {:+.0}) [{:.1}s]",
                args.stage_tag,
                parent_ev.games,
                parent_ev.match_secs as u32,
                args.uniform_team_size.unwrap_or(2),
                args.uniform_team_size.unwrap_or(2),
                hist_snaps[0].0,
                parent_ev.win_rate * 100.0,
                parent_ev.wins,
                parent_ev.draws,
                parent_ev.losses,
                parent_ev.goals_for,
                parent_ev.goals_against,
                parent_ev.elo_diff,
                parent_ev.wall_secs
            );
            println!("{pline}");
            log.log_line(&pline);

            let mut score_sum = (0.75 * parent_ev.win_rate + 0.25 * (parent_ev.goals_for.max(0) as f64 / ((parent_ev.goals_for.max(0) + parent_ev.goals_against.max(0)) as f64 + 4.0))) * 1.25;
            let mut score_w_sum = 1.25_f64;
            let mut ui_boss_wrs = Vec::new();
            let mut eval_human_score = 0.90_f64;
            for (tidx, tid) in eval_targets.iter().copied().enumerate() {
                let opp = make_boss_opp(tid)?;
                let ev = gpu_eval_brain_vs_opponent(
                    env.clone(),
                    &kernels,
                    &brain,
                    &eval_merged,
                    &opp,
                    args.uniform_team_size.unwrap_or(2),
                    args.eval_games,
                    args.eval_secs,
                    8,
                    args.k_rollout,
                    true,
                    false,
                    tidx == 0,
                    args.seed ^ ((iter as u64 + 7) * 997),
                )?;
                let kin_note = if tidx == 0 && ev.kinematics.samples > 0 {
                    format!(
                        " | |str|={:.2} |pit|={:.2} jmp={:.1}% bst={:.1}%(bavg={:.0},avl={:.0}%,bg={:.1}/s[{:.1}B/{:.1}S],opp={:.0}/{:.0}%,{:.1}/s[{:.1}B/{:.1}S]) hb={:.1}% cc={:.1}% tog={:.1}/m",
                        ev.kinematics.mean_abs_steer,
                        ev.kinematics.mean_abs_pitch,
                        ev.kinematics.jump_rate * 100.0,
                        ev.kinematics.boost_rate * 100.0,
                        ev.kinematics.mean_boost,
                        ev.kinematics.boost_when_avail_rate * 100.0,
                        ev.kinematics.boost_gained_per_sec,
                        ev.kinematics.big_pads_per_min,
                        ev.kinematics.small_pads_per_min,
                        ev.kinematics.opp_mean_boost,
                        ev.kinematics.opp_boost_rate * 100.0,
                        ev.kinematics.opp_boost_gained_per_sec,
                        ev.kinematics.opp_big_pads_per_min,
                        ev.kinematics.opp_small_pads_per_min,
                        ev.kinematics.handbrake_rate * 100.0,
                        ev.kinematics.car_cam_fraction * 100.0,
                        ev.kinematics.cam_toggles_per_min,
                    )
                } else {
                    String::new()
                };
                if tidx == 0 && ev.kinematics.samples > 0 {
                    // Smoothness + human-band car-cam & dwell score in [0, 1] for 3D Pareto MO-MF-PBT
                    let sp_pen = ((ev.kinematics.mean_stick_speed - 3.2).abs() / 6.0).clamp(0.0, 0.5) as f64;
                    let cc_pen = ((ev.kinematics.car_cam_fraction - 0.14).abs() / 0.5).clamp(0.0, 0.5) as f64;
                    eval_human_score = (1.0 - 0.5 * (sp_pen + cc_pen)).clamp(0.0, 1.0);
                }
                pfsp_wr.insert(tid.to_string(), ev.win_rate);
                let boss_elo = match tid {
                    "requv7-apex" => 2090.0_f32,
                    "requiem-v6-kx" => 1866.0,
                    "glaze-2s-147b" => 1819.0,
                    "mechanoid-latest" => 1765.0,
                    "nyx-399" => 1623.0,
                    "kairo-pp" => 1542.0,
                    "wolvot-31" => 1290.0,
                    "pluto-v1-1s" => 1251.0,
                    _ => 894.0,
                };
                ui_boss_wrs.push((tid.to_string(), boss_elo, ev.win_rate));
                last_elo_est = boss_elo + ev.elo_diff as f32;
                let weight = if tid == REQUV7_APEX_ID {
                    2.5
                } else if matches!(stage, Stage::SchoolAge) && tid == "supersonic-tactical" {
                    0.5
                } else {
                    1.0
                };
                let goal_share = (ev.goals_for.max(0) as f64)
                    / ((ev.goals_for.max(0) + ev.goals_against.max(0)) as f64 + 4.0);
                score_sum += (0.75 * ev.win_rate + 0.25 * goal_share) * weight;
                score_w_sum += weight;
                let eline = format!(
                    "  [Eval {} {}x{}s {}v{}] vs {:<18}: {:>5.1}% ({}W-{}D-{}L, goals {}:{}, 95%CI [{:.1}%,{:.1}%], dElo {:+.0}){} [{:.1}s]",
                    args.stage_tag,
                    ev.games,
                    ev.match_secs as u32,
                    args.uniform_team_size.unwrap_or(2),
                    args.uniform_team_size.unwrap_or(2),
                    tid,
                    ev.win_rate * 100.0,
                    ev.wins,
                    ev.draws,
                    ev.losses,
                    ev.goals_for,
                    ev.goals_against,
                    ev.wilson_ci_low * 100.0,
                    ev.wilson_ci_high * 100.0,
                    ev.elo_diff,
                    kin_note,
                    ev.wall_secs
                );
                println!("{eline}");
                log.log_line(&eline);
            }

            let eval_metric = score_sum / score_w_sum.max(1.0);
            if eval_metric >= best_eval_score {
                best_eval_score = eval_metric;
                best_snap = brain.params.snapshot_trainable(&env)?;
                best_events = total_events;
                best_updates = parent_meta.total_updates + optim.step;
                // Persist best checkpoint immediately so mid-run interrupts never lose the strongest mind!
                let bsha = brain.params.weights_sha256_bf16(&env)?;
                best_sha = bsha.clone();
                let bmeta = LineageMetadata::child(
                    &parent_meta,
                    &args.stage_tag,
                    bsha,
                    total_events,
                    parent_meta.total_updates + optim.step,
                    format!(
                        "{} best iter {}/{} eval={:.4} elo={:.0}",
                        args.stage_tag,
                        iter + 1,
                        args.iterations,
                        best_eval_score,
                        last_elo_est
                    ),
                );
                let _ = save_bf16_checkpoint(&env, &brain.params, &bmeta, &args.out_ckpt)?;
            }

            // Fast/Slow MO-MF-PBT 3D Pareto tournament (Elo x Human-Likeness x Sovereign CCS)
            // Quantizes auxiliary axes to 0.05 & enforces a tight 1.5% Elo floor so PBT never regresses Elo!
            let pbt_every = (args.eval_every * 2).max(30);
            if pbt_minds.len() >= 2
                && (iter + 1) % pbt_every == 0
                && iter + 1 < args.iterations
            {
                let ccs_raw = last_measured_ccs.clamp(0.0, 1.0);
                pbt_minds[active_mind].weights_bf16 = brain.params.download_bf16(&env)?;
                pbt_minds[active_mind].elo_wr = eval_metric;
                pbt_minds[active_mind].human_score = (eval_human_score * 20.0).round() / 20.0;
                pbt_minds[active_mind].sovereign_ccs = (ccs_raw * 20.0).round() / 20.0;
                pbt_minds[active_mind].evaluated = true;

                // Identify 3D Pareto front among high-Elo evaluated minds
                let evaled: Vec<usize> = pbt_minds
                    .iter()
                    .enumerate()
                    .filter(|(_, m)| m.evaluated)
                    .map(|(i, _)| i)
                    .collect();
                let best_m_elo = evaled
                    .iter()
                    .map(|&i| pbt_minds[i].elo_wr)
                    .fold(f64::NEG_INFINITY, f64::max);
                let elite_evaled: Vec<usize> = evaled
                    .iter()
                    .copied()
                    .filter(|&i| pbt_minds[i].elo_wr >= best_m_elo - 0.015)
                    .collect();
                let front: Vec<usize> = elite_evaled
                    .iter()
                    .copied()
                    .filter(|&i| !elite_evaled.iter().any(|&j| j != i && pareto_dominates(&pbt_minds[j], &pbt_minds[i])))
                    .collect();

                let prev_active = active_mind;
                let next_mind = (active_mind + 1) % pbt_minds.len();
                // Source of the next segment's weights under the Pareto rule: a front leader, or the
                // next mind's own stored weights when it is itself on the front.
                let mut source = if !front.is_empty() && !front.contains(&next_mind) {
                    front[(rng.next_u64() as usize) % front.len()]
                } else {
                    next_mind
                };
                if source != prev_active {
                    // Jumping means DISCARDING the weights just trained for an older snapshot. The stored
                    // scores are 32-game estimates taken at different times, so comparing them with a
                    // 1.5% floor rolled the v8 run back to its luckiest evaluation every 40 iterations
                    // (iterations 81-160 were trained twice and thrown away twice). Jump only if the
                    // current weights LOSE to the candidate head-to-head: 95% Wilson upper bound below 50%.
                    let cand_snap =
                        WeightSnapshot::from_host_bf16(&env, &kernels, &pbt_minds[source].weights_bf16)?;
                    let mut cand_ml = MergedLoopWeights::new(&env)?;
                    cand_ml.refresh_from_snapshot(&env, &kernels, &brain.params.layout, &cand_snap, args.k_rollout)?;
                    let h2h = gpu_eval_brain_vs_opponent(
                        env.clone(),
                        &kernels,
                        &brain,
                        &eval_merged,
                        &GpuBrainOpponent::BrainSnapshot {
                            id: "pbt-candidate".into(),
                            snap: &cand_snap,
                            merged: &cand_ml,
                            k_passes: args.k_rollout,
                            use_elite: true,
                        },
                        args.uniform_team_size.unwrap_or(2),
                        64,
                        120.0,
                        8,
                        args.k_rollout,
                        true,
                        false,
                        false,
                        args.seed ^ ((iter as u64 + 1) * 0xB7B7),
                    )?;
                    let keep_current = h2h.wilson_ci_high >= 0.5;
                    let hmsg = format!(
                        "  [MO-MF-PBT h2h] current vs mind #{} snapshot: {:.1}% ({}W-{}D-{}L, 95%CI [{:.1}%,{:.1}%]) -> {}",
                        pbt_minds[source].id,
                        h2h.win_rate * 100.0,
                        h2h.wins,
                        h2h.draws,
                        h2h.losses,
                        h2h.wilson_ci_low * 100.0,
                        h2h.wilson_ci_high * 100.0,
                        if keep_current { "keep current weights" } else { "jump to snapshot" }
                    );
                    println!("{hmsg}");
                    log.log_line(&hmsg);
                    if keep_current {
                        source = prev_active;
                    }
                }
                let exploited = source != next_mind;
                let weight_jumped = source != prev_active;
                if exploited {
                    // Exploit-and-explore: inherit weights + mutated genome / multipliers from `source`.
                    let leader = source;
                    let leader_w = pbt_minds[leader].weights_bf16.clone();
                    let child_g = pbt_minds[leader].genome.mutated(&priors, stage, &mut rng);
                    let jitter = |r: &mut SplitMix64, v: f32, lo: f32, hi: f32| -> f32 {
                        let fac = if (r.next_u64() & 1) == 0 { 0.92 } else { 1.08 };
                        (v * fac).clamp(lo, hi)
                    };
                    let l_lr = pbt_minds[leader].lr_mult;
                    let l_ent = pbt_minds[leader].ent_mult;
                    let l_caps = pbt_minds[leader].caps_mult;
                    pbt_minds[next_mind].weights_bf16 = leader_w;
                    pbt_minds[next_mind].genome = child_g;
                    pbt_minds[next_mind].lr_mult = jitter(&mut rng, l_lr, 0.72, 1.22);
                    pbt_minds[next_mind].ent_mult = jitter(&mut rng, l_ent, 0.88, 1.40);
                    pbt_minds[next_mind].caps_mult = jitter(&mut rng, l_caps, 0.75, 1.30);
                }
                active_mind = next_mind;
                if weight_jumped {
                    let next_snap = WeightSnapshot::from_host_bf16(
                        &env,
                        &kernels,
                        &pbt_minds[active_mind].weights_bf16,
                    )?;
                    brain.params.restore_snapshot(&env, &next_snap)?;
                    optim.reset_optimizer_state(&env, &kernels)?;
                    iters_since_reset = 0;
                }
                // When the current weights are kept, the live FP32 master weights and the optimizer
                // state continue untouched (no BF16 round trip, no AdamW reset).
                let pmsg = format!(
                    "  [MO-MF-PBT P={}] front={} -> active mind #{} (exploit={} lr_m={:.2} ent_m={:.2} caps_m={:.2})",
                    pbt_minds.len(),
                    front.len(),
                    pbt_minds[active_mind].id,
                    exploited,
                    pbt_minds[active_mind].lr_mult,
                    pbt_minds[active_mind].ent_mult,
                    pbt_minds[active_mind].caps_mult
                );
                println!("{pmsg}");
                log.log_line(&pmsg);
            }

            if eval_metric >= best_eval_score - 0.025 {
                let hsnap = brain.params.snapshot_trainable(&env)?;
                let mut hml = MergedLoopWeights::new(&env)?;
                hml.refresh_from_snapshot(&env, &kernels, &brain.params.layout, &hsnap, args.k_rollout)?;
                if hist_snaps.len() >= 8 {
                    // Keep hist_snaps[0] pinned as the starting parent checkpoint for cumulative Elo tracking!
                    hist_snaps.remove(1);
                }
                hist_snaps.push((format!("{}-i{}", args.stage_tag, iter + 1), hsnap, hml));
            }

            let sha_now = brain.params.weights_sha256_bf16(&env)?;
            let meta = LineageMetadata::child(
                &parent_meta,
                &args.stage_tag,
                sha_now.clone(),
                total_events,
                parent_meta.total_updates + optim.step,
                format!(
                    "{} iter {}/{} eval={:.3} best={:.3} elo={:.0}",
                    args.stage_tag,
                    iter + 1,
                    args.iterations,
                    eval_metric,
                    best_eval_score,
                    last_elo_est
                ),
            );
            let roll_path = cdir.join(format!(
                "rolling_{}_i{:04}.thrv",
                args.stage_tag.to_lowercase(),
                iter + 1
            ));
            let _ = save_bf16_checkpoint(&env, &brain.params, &meta, &roll_path)?;
            let _ = ring.prune_if_needed();

            let ui_snap = build_telemetry_snapshot(
                &args.stage_tag,
                last_elo_est,
                rep.rollout_events_per_sec,
                rep.vram_mib,
                0.0, // T3 not run inline during RL (no fabricated AUROC)
                &sha_now,
                &ui_boss_wrs,
            );
            publish_live_telemetry(&ui_snap);
        }
    }

    // Keep the final trained weights unless `best_snap` statistically beats them head-to-head
    // (95% Wilson CI upper bound < 50% on 64x120s), avoiding noisy early 24-game eval spikes
    // overwriting hundreds of iterations of genuine progress — and record accurate event/update counts.
    let live_sha = brain.params.weights_sha256_bf16(&env)?;
    let (saved_events, saved_updates, restored_best) = if live_sha != best_sha && args.eval_every > 0 {
        let mut live_ml = MergedLoopWeights::new(&env)?;
        live_ml.refresh_from_brain(&env, &kernels, &brain, args.k_rollout)?;
        let mut best_ml = MergedLoopWeights::new(&env)?;
        best_ml.refresh_from_snapshot(
            &env,
            &kernels,
            &brain.params.layout,
            &best_snap,
            args.k_rollout,
        )?;
        let h2h = gpu_eval_brain_vs_opponent(
            env.clone(),
            &kernels,
            &brain,
            &live_ml,
            &GpuBrainOpponent::BrainSnapshot {
                id: "stage-best".into(),
                snap: &best_snap,
                merged: &best_ml,
                k_passes: args.k_rollout,
                use_elite: true,
            },
            args.uniform_team_size.unwrap_or(2),
            64,
            120.0,
            8,
            args.k_rollout,
            true,
            false,
            false,
            args.seed ^ 0xF1FA_1234,
        )?;
        let restore = h2h.wilson_ci_high < 0.5;
        let fmsg = format!(
            "  [Final Select {}] live({}..) vs best({}..): {:.1}% ({}W-{}D-{}L, 95%CI [{:.1}%,{:.1}%]) -> {}",
            args.stage_tag,
            &live_sha[..8.min(live_sha.len())],
            &best_sha[..8.min(best_sha.len())],
            h2h.win_rate * 100.0,
            h2h.wins,
            h2h.draws,
            h2h.losses,
            h2h.wilson_ci_low * 100.0,
            h2h.wilson_ci_high * 100.0,
            if restore { "restore best_snap" } else { "keep final live weights" }
        );
        println!("{fmsg}");
        log.log_line(&fmsg);
        if restore {
            brain.params.restore_snapshot(&env, &best_snap)?;
            (best_events, best_updates, true)
        } else {
            (total_events, parent_meta.total_updates + optim.step, false)
        }
    } else {
        (total_events, parent_meta.total_updates + optim.step, false)
    };
    let final_sha = brain.params.weights_sha256_bf16(&env)?;
    let final_meta = LineageMetadata::child(
        &parent_meta,
        &args.stage_tag,
        final_sha,
        saved_events,
        saved_updates,
        format!(
            "Stage {} completed | iters={} | source={} | best_eval={:.3} | elo_est={:.0}",
            args.stage_tag,
            args.iterations,
            if restored_best { "best_snap" } else { "final_live" },
            best_eval_score,
            last_elo_est
        ),
    );
    let (bytes, sha) = save_bf16_checkpoint(&env, &brain.params, &final_meta, &args.out_ckpt)?;
    let _ = ring.prune_if_needed();
    let wall = total_wall_t0.elapsed().as_secs_f64();
    let prov = span.finish(
        wall,
        format!(
            "Stage {} iters={} ev={} best_eval={:.3} sha={} bytes={}",
            args.stage_tag,
            args.iterations,
            total_events,
            best_eval_score,
            &sha[..16],
            bytes
        ),
    );
    ProvenanceLedger::new(ProvenanceLedger::default_path()).append(&prov)?;
    println!(
        "=== Stage {} SAVED {} (sha={}.., {:.2} MiB, wall={:.1}s, peak_vram={:.0} MiB) ===",
        args.stage_tag,
        args.out_ckpt.display(),
        &sha[..16],
        bytes as f64 / (1024.0 * 1024.0),
        wall,
        prov.peak_vram_mib
    );
    Ok(())
}

/// Progressive frontier PFSP boss sampling weights for `Stage::SchoolAge` (`S2`/`S3`).
///
/// Includes a `wolvot_wr < 0.72` bridge once `pluto_wr >= 0.72` so `wolvot-31` and
/// `glaze-2s-147b` stay well-sampled instead of being starved when pushing into `kairo`/`nyx`
/// (verified by `s3_scale_v18`, where dropping `wolvot` to `1.2` and `glaze` to `0.05` cost
/// `-133` GD vs `wolvot` while lifting `kairo` in-run wins `2.75x`).
pub(crate) fn school_age_pfsp_weight(
    id: &str,
    sup_wr: f64,
    pluto_wr: f64,
    wolvot_wr: f64,
    kairo_wr: f64,
) -> Option<f64> {
    if sup_wr < 0.72 {
        Some(match id {
            "supersonic-tactical" => 5.0,
            "nyxcontinuos-test" => 1.5,
            "pluto-v1-1s" => 0.5,
            _ => 0.0,
        })
    } else if pluto_wr < 0.15 {
        Some(match id {
            "pluto-v1-1s" => 4.5,
            "wolvot-31" => 3.5,
            "kairo-pp" => 1.2,
            "nyx-399" => 0.3,
            "nyxcontinuos-test" => 0.2,
            "supersonic-tactical" => 0.2,
            _ => 0.0,
        })
    } else if pluto_wr < 0.72 {
        Some(match id {
            "pluto-v1-1s" => 4.0,
            "wolvot-31" => 3.5,
            "kairo-pp" => 1.8,
            "nyx-399" => 0.6,
            "glaze-2s-147b" => 0.6,
            "nyxcontinuos-test" => 0.1,
            _ => 0.0,
        })
    } else if wolvot_wr < 0.72 {
        Some(match id {
            "wolvot-31" => 3.2,
            "kairo-pp" => 2.4,
            "pluto-v1-1s" => 2.2,
            "nyx-399" => 1.8,
            "glaze-2s-147b" => 1.8,
            "mechanoid-latest" => 0.6,
            "requiem-v6-kx" => 0.25,
            "requv7-apex" => 0.15,
            _ => 0.0,
        })
    } else if kairo_wr < 0.72 {
        Some(match id {
            "kairo-pp" => 3.2,
            "nyx-399" => 3.0,
            "glaze-2s-147b" => 2.4,
            "mechanoid-latest" => 1.4,
            "wolvot-31" => 1.0,
            "pluto-v1-1s" => 0.6,
            "requiem-v6-kx" => 0.6,
            "requv7-apex" => 0.4,
            _ => 0.0,
        })
    } else {
        None
    }
}

/// Adaptive PFSP boss-sampling weight for Stage `S4`/`S5` league play.
/// Keeps solved Tier-1/2 bots at minimal regression weight while concentrating boss arenas on
/// Tier-3/4 SSL guardians (`kairo-pp`, `nyx-399`, `glaze-2s-147b`, `mechanoid-latest`,
/// `requiem-v6-kx`) and `#1` apex boss `requv7-apex`.
pub(crate) fn league_pfsp_weight(id: &str, wr: f64) -> f64 {
    let w = (1.0 - wr.clamp(0.0, 1.0)).max(0.0);
    match id {
        "supersonic-tactical" | "nyxcontinuos-test" => 0.01,
        "pluto-v1-1s" => {
            if wr >= 0.78 {
                0.25
            } else {
                w * w + 0.35
            }
        }
        "wolvot-31" => {
            if wr >= 0.80 {
                0.45
            } else {
                w * w + 0.55
            }
        }
        "kairo-pp" | "nyx-399" | "glaze-2s-147b" => (w * w + 0.15) * 1.25,
        "mechanoid-latest" | "requiem-v6-kx" => (w * w + 0.12) * 1.10,
        id if id == REQUV7_APEX_ID => (w * w + 0.10) * 1.35,
        _ => w * w + 0.05,
    }
}

#[cfg(test)]
mod tests {
    use super::{GpuTrainArgs, GpuTrainConfig};
    use std::path::PathBuf;

    fn defaults() -> GpuTrainArgs {
        GpuTrainArgs {
            ordinal: 0,
            resume: PathBuf::from("in.thrv"),
            stage_tag: "S1".into(),
            iterations: 40,
            n_arenas: 512,
            uniform_team_size: None,
            rollout_steps: 64,
            ppo_epochs: 2,
            minibatch_size: 384,
            lr: 1.2e-4,
            ent_coef: 0.002,
            caps_t_coef: 0.004,
            bc_prior_start: 0.0,
            ks_teacher_start: 0.0,
            critic_warmup_iters: 0,
            k_rollout: 2,
            k_train: 2,
            es_every: 12,
            es_perturb: 32,
            dusk_every: 20,
            eval_every: 10,
            eval_games: 32,
            eval_secs: 300.0,
            train_exploiters: false,
            pbt_pop: 0,
            out_ckpt: PathBuf::from("out.thrv"),
            seed: 0x517A_2026,
            reward_set: thrive_evo::RewardSet::Legacy,
            kl_lr_max: 2.5,
            sp_frac: 0.70,
        }
    }

    #[test]
    fn gpu_train_config_applies_file_values_but_cli_flags_win() {
        let cfg: GpuTrainConfig = serde_json::from_str(
            r#"{"stage": "S3", "n_arenas": 256, "lr": 3e-4, "uniform_team_size": 2, "train_exploiters": true}"#,
        )
        .unwrap();
        let mut args = defaults();
        let applied = cfg.apply(&mut args, |id| id == "n_arenas");
        assert_eq!(applied, ["stage", "uniform_team_size", "lr", "train_exploiters"]);
        assert_eq!(args.stage_tag, "S3");
        assert_eq!(args.n_arenas, 512, "explicit CLI flag must override the file");
        assert_eq!(args.lr, 3e-4);
        assert_eq!(args.uniform_team_size, Some(2));
        assert!(args.train_exploiters);
        assert_eq!(args.iterations, 40, "keys absent from the file keep their default");
    }

    #[test]
    fn sp_frac_default_matches_old_split() {
        for n in 1..=4096usize {
            assert_eq!(
                super::sp_mix_bounds(n, 0.70),
                (n * 70 / 100, n * 85 / 100, n * 92 / 100),
                "n={n}"
            );
        }
        let (a, b, c) = super::sp_mix_bounds(384, 0.40);
        assert!(a < b && b <= c && c <= 384);
    }

    #[test]
    fn gpu_train_config_rejects_unknown_and_run_specific_keys() {
        assert!(serde_json::from_str::<GpuTrainConfig>(r#"{"n_arena": 256}"#).is_err());
        assert!(serde_json::from_str::<GpuTrainConfig>(r#"{"resume": "x.thrv"}"#).is_err());
    }

    #[test]
    fn school_age_pfsp_bridge_keeps_wolvot_and_glaze_active() {
        use super::school_age_pfsp_weight as w;
        assert_eq!(w("supersonic-tactical", 0.50, 0.0, 0.0, 0.0), Some(5.0));
        assert_eq!(w("pluto-v1-1s", 1.0, 0.10, 0.0, 0.0), Some(4.5));
        assert_eq!(w("glaze-2s-147b", 1.0, 0.60, 0.40, 0.05), Some(0.6));
        // Frontier bridge: pluto solved (>= 0.72), wolvot still climbing (< 0.72)
        assert_eq!(w("wolvot-31", 1.0, 0.76, 0.55, 0.08), Some(3.2));
        assert_eq!(w("glaze-2s-147b", 1.0, 0.76, 0.55, 0.08), Some(1.8));
        assert_eq!(w("kairo-pp", 1.0, 0.76, 0.55, 0.08), Some(2.4));
        assert_eq!(w("supersonic-tactical", 1.0, 0.76, 0.55, 0.08), Some(0.0));
        // Upper Tier-3/4 band once both pluto and wolvot >= 0.72
        assert_eq!(w("kairo-pp", 1.0, 0.85, 0.75, 0.20), Some(3.2));
        assert_eq!(w("glaze-2s-147b", 1.0, 0.85, 0.75, 0.20), Some(2.4));
        // Full quadratic PFSP once kairo >= 0.72
        assert_eq!(w("requv7-apex", 1.0, 0.90, 0.85, 0.75), None);
    }

    #[test]
    fn league_pfsp_focuses_on_tier3_tier4_and_apex() {
        use super::league_pfsp_weight as lw;
        assert_eq!(lw("supersonic-tactical", 1.0), 0.01);
        assert_eq!(lw("pluto-v1-1s", 0.81), 0.25);
        assert!(lw("pluto-v1-1s", 0.60) > 0.50);
        assert!(lw("glaze-2s-147b", 0.12) > 1.0);
        assert!(lw("kairo-pp", 0.12) > lw("wolvot-31", 0.65));
        assert!(lw("requv7-apex", 0.02) > lw("mechanoid-latest", 0.06));
        assert!(lw("requv7-apex", 0.80) < lw("requv7-apex", 0.10));
    }
}
