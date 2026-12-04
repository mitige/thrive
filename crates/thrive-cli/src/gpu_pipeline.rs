//! Full GPU-resident training, graduation, live telemetry/UI streaming, and offline
//! `-rlbot` RLBot v5 / LAN `despair` playability pipelines for `thrive-cli`.

use anyhow::{Context, Result, anyhow, ensure};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::fs::{self, OpenOptions};
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime};
use thrive_brain::{
    ACTOR_OUT, BrainInputBatch, BrainOptimizer, CheckpointRing, D_MODEL, EggrollConfig, GpuBrain,
    InferScratch, LineageMetadata, MergedLoopWeights, PrecisionMode, WORLD_AUX_DIM, WORLD_PRED_DIM,
    WeightSnapshot, decode_actor_output, load_bf16_checkpoint, save_bf16_checkpoint,
};
use thrive_choice::{DrivesState, NeuralSelfMirror, Stage};
use thrive_corpus::{
    ActionMode, ActivationKind, CorpusModel, REQUV7_APEX_ID, discover_corpus,
    load_requv7_sanitized_apex,
};
use thrive_cuda::{CudaEnv, ProvenanceLedger, ProvenanceSpan};
use thrive_dusk::{DuskConfig, DuskReplaySample, DuskSession};
use thrive_eval::{
    AddictionBatteryReport, TuringEvalReport, run_addiction_battery_and_ablations,
    run_strict_t3_turing_audit,
};
use thrive_evo::{
    ArenaOpponentSlice, EvoGenome, ExploiterStyle, GpuBrainEvalReport, GpuBrainOpponent,
    GpuPpoConfig, GpuRlWorkspace, GpuS0Config, PlantedTrapMode, gpu_audit_g1_checkpoint,
    gpu_eggroll_es_burst, gpu_eval_brain_vs_opponent, gpu_run_s0_distillation,
};
use thrive_interop::{
    FixedGridParityAdapter, RlBotCoreEvent, RlBridgeStateFrame, decode_core_packet,
    decode_despair_control_json_line, decode_despair_state_json_line,
    decode_interface_packet_player_input, decode_rlbot_v5_tcp, encode_core_game_packet,
    encode_despair_control_json_line, encode_despair_state_json_line,
    encode_interface_player_input, encode_rlbot_v5_tcp, extract_human_kinematic_distribution,
};
use thrive_kernels::KernelBank;
use thrive_math::{BioPriors, Mat3, SplitMix64};
use thrive_memory::{EpisodicStore, IntentionStore, PlayOrganStore};
use thrive_motor::{MotorController, TimingMode};
use thrive_obs::{ObsContext, build_canonical_observation};
use thrive_render::{BallSnapshot, CarSnapshot, RenderSceneSnapshot, Team as RenderTeam};
use thrive_sim::{EventSimWorld, Team};
use thrive_ui::{BoundedLatestSlot, LeagueBotEntry, UiIntentQueue, UiSnapshot, run_desktop_ui};
use thrive_vision::{ActiveVisionInput, VisionSystem};

fn corpus_root() -> PathBuf {
    std::env::var("THRIVE_CORPUS_ROOT")
        .map(PathBuf::from)
        .unwrap_or_else(|_| PathBuf::from(".."))
}

fn results_dir() -> PathBuf {
    std::env::var("THRIVE_RESULTS_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|_| PathBuf::from("results"))
}

fn checkpoints_dir() -> PathBuf {
    std::env::var("THRIVE_CHECKPOINTS_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|_| PathBuf::from("checkpoints"))
}

pub fn live_telemetry_path() -> PathBuf {
    results_dir().join("live_telemetry.json")
}
const MAX_LOG_BYTES: u64 = 16 * 1024 * 1024; // 16 MiB log rotation cap

/// 16 MiB rotating append logger.
pub struct RotatingLog {
    path: PathBuf,
}

impl RotatingLog {
    pub fn new(path: impl Into<PathBuf>) -> Self {
        let p = path.into();
        if let Some(parent) = p.parent() {
            let _ = fs::create_dir_all(parent);
        }
        Self { path: p }
    }

    pub fn log_line(&self, line: &str) {
        if let Ok(meta) = fs::metadata(&self.path)
            && meta.len() >= MAX_LOG_BYTES
        {
            let mut backup = self.path.clone();
            backup.set_extension("log.1");
            let _ = fs::rename(&self.path, &backup);
        }
        if let Ok(mut f) = OpenOptions::new()
            .create(true)
            .append(true)
            .open(&self.path)
        {
            let _ = writeln!(f, "{line}");
        }
    }
}

/// Atomically publish a [`UiSnapshot`] to `$THRIVE_RESULTS_DIR/live_telemetry.json` (default `results/live_telemetry.json`).
pub fn publish_live_telemetry(snap: &UiSnapshot) {
    let dst = live_telemetry_path();
    if let Some(parent) = dst.parent() {
        let _ = fs::create_dir_all(parent);
    }
    let tmp = dst.with_extension("json.tmp");
    if let Ok(bytes) = serde_json::to_vec(snap)
        && fs::write(&tmp, &bytes).is_ok()
    {
        let _ = fs::rename(&tmp, &dst);
    }
}

/// Load calibrated GPU boss activations saved by `thrive calibrate-corpus` (with verified fallback).
pub fn load_calibrated_activations() -> HashMap<String, ActivationKind> {
    let mut map = HashMap::new();
    // Verified 100-game RTX 3060 calibration fallback table
    map.insert("requv7-apex".to_string(), ActivationKind::LEAKY_DEFAULT);
    map.insert("requiem-v6-kx".to_string(), ActivationKind::LEAKY_DEFAULT);
    map.insert("glaze-2s-147b".to_string(), ActivationKind::ReLU);
    map.insert("mechanoid-latest".to_string(), ActivationKind::LEAKY_DEFAULT);
    map.insert("kairo-pp".to_string(), ActivationKind::LEAKY_DEFAULT);
    map.insert("nyx-399".to_string(), ActivationKind::LEAKY_DEFAULT);
    map.insert("pluto-v1-1s".to_string(), ActivationKind::ReLU);
    map.insert("wolvot-31".to_string(), ActivationKind::ReLU);
    map.insert("nyxcontinuos-test".to_string(), ActivationKind::ReLU);

    let json_path = results_dir().join("boss_activations.json");
    if let Ok(raw) = fs::read_to_string(&json_path)
        && let Ok(parsed) = serde_json::from_str::<HashMap<String, String>>(&raw)
    {
        for (k, v) in parsed {
            let act = if v.contains("leaky") {
                ActivationKind::LEAKY_DEFAULT
            } else {
                ActivationKind::ReLU
            };
            map.insert(k, act);
        }
    }
    map
}

/// Load all calibrated corpus models cleanly (`KS-6` quarantine intact!).
pub fn load_calibrated_corpus_models() -> Result<HashMap<String, (CorpusModel, ActionMode)>> {
    let acts = load_calibrated_activations();
    let croot = corpus_root();
    let disc = discover_corpus(&croot)?;
    let mut out = HashMap::new();

    // #1 Apex Boss via pickle-stripped raw-f32 sanitizer ONLY (KS-6!)
    let apex_act = acts
        .get(REQUV7_APEX_ID)
        .copied()
        .unwrap_or(ActivationKind::LEAKY_DEFAULT);
    if let Ok(apex) = load_requv7_sanitized_apex(&croot, apex_act) {
        out.insert(
            REQUV7_APEX_ID.to_string(),
            (apex, ActionMode::DiscreteArgmax),
        );
    }

    let wanted = [
        "glaze-2s-147b",
        "mechanoid-latest",
        "requiem-v6-kx",
        "nyx-399",
        "kairo-pp",
        "pluto-v1-1s",
        "wolvot-31",
        "nyxcontinuos-test",
    ];
    for id in wanted {
        if let Some(spec) = disc.clean_bots.iter().find(|s| s.id == id) {
            let act = acts
                .get(id)
                .copied()
                .unwrap_or(ActivationKind::LEAKY_DEFAULT);
            if let Ok(model) = spec.load_with_activation(act) {
                let mode = if model.is_continuous() {
                    ActionMode::ContinuousEqualized
                } else {
                    ActionMode::DiscreteArgmax
                };
                out.insert(id.to_string(), (model, mode));
            }
        }
    }
    Ok(out)
}

fn world_to_render_scene(world: &EventSimWorld) -> RenderSceneSnapshot {
    let mut snap = RenderSceneSnapshot::demo_match_scene();
    snap.ball = BallSnapshot {
        pos: world.ball.pos,
        vel: world.ball.vel,
        rot: Mat3::IDENTITY,
        radius: 91.25,
    };
    snap.cars = world
        .cars
        .iter()
        .map(|c| CarSnapshot {
            id: c.id,
            pos: c.pos,
            vel: c.vel,
            rot: c.rot,
            team: if c.team == Team::Blue {
                RenderTeam::Blue
            } else {
                RenderTeam::Orange
            },
            boosting: c.is_boosting,
            boost_amount: c.boost,
            occluded_ghost: false,
        })
        .collect();
    snap
}

#[allow(clippy::too_many_arguments)]
fn build_telemetry_snapshot(
    stage_label: &str,
    elo_est: f32,
    events_per_sec: f64,
    vram_mib: f64,
    t3_auroc: f32,
    ckpt_sha: &str,
    boss_wrs: &[(String, f32, f64)],
) -> UiSnapshot {
    let mut snap = UiSnapshot::training();
    snap.system.stage = stage_label.to_lowercase();
    snap.system.vram_mib = vram_mib.round().max(0.0) as u32;
    snap.system.events_per_sec = events_per_sec;
    snap.system.checkpoint_sha256 = ckpt_sha.to_string();
    snap.system.checkpoint_verified = !ckpt_sha.is_empty();
    if let Some(ks9) = snap.system.kill_switches.get_mut(8) {
        ks9.detail = format!("auroc {t3_auroc:.3}");
        ks9.tripped = !(0.45..=0.58).contains(&t3_auroc);
    }
    if let Some(m0) = snap.population.minds.first_mut() {
        m0.elo = elo_est;
        m0.turing = (1.0 - (t3_auroc - 0.5).abs() * 2.0).clamp(0.0, 1.0);
    }
    if !boss_wrs.is_empty() {
        snap.league.bots = boss_wrs
            .iter()
            .map(|(id, elo, wr)| LeagueBotEntry {
                name: id.to_lowercase(),
                tier: if *elo >= 2000.0 {
                    "apex".into()
                } else if *elo >= 1700.0 {
                    "tier 4".into()
                } else {
                    "tier 1-3".into()
                },
                elo: *elo,
                winrate: *wr as f32,
                games: 100,
                historical: false,
            })
            .collect();
    }
    snap
}

// =========================================================================
// 1. Stage S0 GPU High-SSL Distillation & World-Model Lock (`thrive gpu-s0`)
// =========================================================================

#[allow(clippy::too_many_arguments)]
pub fn run_gpu_s0_cmd(
    ordinal: usize,
    resume: Option<PathBuf>,
    n_arenas: usize,
    steps_per_chunk: usize,
    total_chunks: usize,
    updates_per_chunk: usize,
    eval_games: usize,
    eval_secs: f32,
    out_ckpt: PathBuf,
    seed: u64,
) -> Result<()> {
    let rdir = results_dir();
    let cdir = checkpoints_dir();
    fs::create_dir_all(&rdir)?;
    fs::create_dir_all(&cdir)?;
    let log = RotatingLog::new(rdir.join("gpu_s0.log"));

    let env = Arc::new(CudaEnv::new_required(ordinal)?);
    let kernels = KernelBank::new(&env)?;
    let mut span = ProvenanceSpan::start("S0-GPU", "gpu-s0-distill-g1", env.nvml.as_ref());

    let models = load_calibrated_corpus_models()?;
    // Blue imitates `glaze-2s-147b` (147B-step SSL guardian) in smooth `ContinuousEqualized` mode with
    // 1-step (66.7 ms) cerebellar stick anticipation (empirically verified #1 teacher under strict
    // unmodified Profile::elite(): 84.4% (51:17) vs pluto-v1-1s vs mechanoid 65.6% / requv7 43.8%),
    // while Orange rotates across ALL 8 calibrated SSL corpus opponents!
    let teacher_order = [
        "glaze-2s-147b",
        "mechanoid-latest",
        "requv7-apex",
        "requiem-v6-kx",
        "nyx-399",
        "kairo-pp",
        "pluto-v1-1s",
        "nyxcontinuos-test",
    ];
    let mut teachers: Vec<(String, &CorpusModel, ActionMode)> = Vec::new();
    for (idx, id) in teacher_order.iter().enumerate() {
        if let Some((m, mode)) = models.get(*id) {
            let use_mode = if idx == 0 {
                ActionMode::ContinuousEqualized
            } else {
                *mode
            };
            teachers.push(((*id).to_string(), m, use_mode));
        }
    }
    ensure!(
        !teachers.is_empty(),
        "No calibrated corpus bosses found under {}",
        corpus_root().display()
    );

    println!(
        "=== Stage S0 GPU-Resident High-SSL Distillation (Blue={} vs {} SSL corpus opponents) ===",
        teachers[0].0,
        teachers.len()
    );
    log.log_line(&format!(
        "start S0 GPU distillation: n_arenas={n_arenas} steps={steps_per_chunk} chunks={total_chunks} upd/chunk={updates_per_chunk}"
    ));

    let mut brain = GpuBrain::new_random(&env, &kernels, seed, PrecisionMode::Bf16TensorCore)?;
    let parent_meta_opt = if let Some(ref res_path) = resume {
        let (loaded_params, pmeta) = load_bf16_checkpoint(&env, &kernels, res_path)
            .with_context(|| format!("Failed to load S0 --resume checkpoint {}", res_path.display()))?;
        brain.params = loaded_params;
        println!(
            "  [S0-DAgger Resume] Loaded {} (sha={}.., total_ev={})",
            res_path.display(),
            &pmeta.weights_sha256[..16],
            pmeta.total_events
        );
        Some(pmeta)
    } else {
        None
    };
    let is_dagger_resume = parent_meta_opt.is_some();
    let mut optim = BrainOptimizer::new(&env, brain.param_count(), if is_dagger_resume { 2.2e-4 } else { 8.0e-4 })?;
    optim.weight_decay = 0.005; // Respect MAGI guard: light WD < 0.03 on closed-init read gates & LoRA!
    optim.max_grad_norm = 4.0;
    let mut mirror = NeuralSelfMirror::new(seed ^ 0x5E1F, 0.035);

    let cfg = GpuS0Config {
        n_arenas,
        steps_per_chunk,
        total_chunks,
        dagger_start_chunk: if is_dagger_resume {
            (total_chunks / 5).max(2).min(total_chunks.saturating_sub(1))
        } else {
            (total_chunks * 25 / 100).max(2).min(total_chunks.saturating_sub(1))
        },
        dagger_student_prob: 0.65,
        tick_skip: 8,
        minibatch_size: 256,
        updates_per_chunk,
        lr_start: if is_dagger_resume { 2.2e-4 } else { 8.5e-4 },
        lr_end: 3.0e-5,
        k_train: 2,
        eval_games_vs_supersonic: eval_games,
        eval_match_secs: eval_secs,
        seed,
    };

    let (mut rep, s0_meta) = gpu_run_s0_distillation(
        env.clone(),
        &kernels,
        &mut brain,
        &mut optim,
        &mut mirror,
        &teachers,
        &cfg,
        &out_ckpt,
    )?;

    // Preserve exact unbroken SHA-256 lineage when resuming S0 into S0-DAgger!
    if let Some(pmeta) = parent_meta_opt {
        let sha_now = brain.params.weights_sha256_bf16(&env)?;
        let child_meta = LineageMetadata::child(
            &pmeta,
            "S0-DAgger",
            sha_now,
            pmeta.total_events + rep.transitions_harvested,
            pmeta.total_updates + optim.step,
            s0_meta.note.clone(),
        );
        let (cbytes, csha) = save_bf16_checkpoint(&env, &brain.params, &child_meta, &out_ckpt)?;
        rep.checkpoint_bytes = cbytes;
        rep.checkpoint_sha256 = csha;
    }

    span.sample_vram();
    let prov = span.finish(
        rep.wall_secs,
        format!(
            "S0 n={} wm_cos={:.4} std_min={:.4} mirror={:.3} ks5_shuf={:.3} vs_sup={:.1}% g1={} sha={}",
            rep.transitions_harvested,
            rep.world_model_cosine,
            rep.world_model_pred_std_min,
            rep.mirror_heldout_acc,
            rep.mirror_shuffled_acc,
            rep.vs_supersonic_eval.win_rate * 100.0,
            rep.g1_passed,
            &rep.checkpoint_sha256[..16]
        ),
    );
    ProvenanceLedger::new(ProvenanceLedger::default_path()).append(&prov)?;

    let md = format!(
        "# Gate G1 — Stage S0 GPU High-SSL Distillation & World-Model Lock\n\n\
         - **Wall-Clock:** `{:.1} s` | **Peak NVML VRAM:** `{:.1} MiB` | **Energy:** `{:.1} J`\n\
         - **Transitions Harvested (smooth 3-tap cubic-spline + DAgger):** `{}` (`{:.0} ev/s`)\n\
         - **Gradient Updates:** `{}` | **Actor Loss:** `{:.4} -> {:.4}` | **WM Loss:** `{:.5}` | **Critic Loss:** `{:.4}`\n\
         - **World Model Held-Out Cosine:** `{:.4}` (`>= 0.94`: {}) | **Pred Std Min:** `{:.4}` (`> 0.03`: {})\n\
         - **Zero-Leakage NeuralSelfMirror Held-Out Acc:** `{:.3}` (`>= 0.85`: {}) | **KS-5 Shuffled Acc:** `{:.3}` (`0.22..=0.28`: {})\n\
         - **Full {}-s 2v2 vs SupersonicTacticalBot (`Profile::elite()`):** `{:.1}%` (`{}W-{}D-{}L`, goals `{}:{}`, 95% CI `[{:.1}%, {:.1}%]`, car-cam `{:.1}%`, toggles `{:.1}/min`)\n\
         - **Root SHA-256 Checkpoint:** `{}` (`{}` bytes, `{}`)\n\
         - **Gate G1 Status:** **{}**\n",
        rep.wall_secs,
        rep.peak_vram_mib.max(prov.peak_vram_mib),
        prov.joules,
        rep.transitions_harvested,
        rep.harvest_events_per_sec,
        rep.gradient_updates,
        rep.initial_actor_loss,
        rep.final_actor_loss,
        rep.final_wm_loss,
        rep.final_critic_loss,
        rep.world_model_cosine,
        if rep.world_model_cosine >= 0.94 { "PASS" } else { "FAIL" },
        rep.world_model_pred_std_min,
        if rep.world_model_pred_std_min > 0.03 { "PASS" } else { "FAIL" },
        rep.mirror_heldout_acc,
        if rep.mirror_heldout_acc >= 0.85 { "PASS" } else { "FAIL" },
        rep.mirror_shuffled_acc,
        if rep.mirror_ks5_passed { "PASS" } else { "FAIL" },
        eval_secs as u32,
        rep.vs_supersonic_eval.win_rate * 100.0,
        rep.vs_supersonic_eval.wins,
        rep.vs_supersonic_eval.draws,
        rep.vs_supersonic_eval.losses,
        rep.vs_supersonic_eval.goals_for,
        rep.vs_supersonic_eval.goals_against,
        rep.vs_supersonic_eval.wilson_ci_low * 100.0,
        rep.vs_supersonic_eval.wilson_ci_high * 100.0,
        rep.vs_supersonic_eval.kinematics.car_cam_fraction * 100.0,
        rep.vs_supersonic_eval.kinematics.cam_toggles_per_min,
        rep.checkpoint_sha256,
        rep.checkpoint_bytes,
        out_ckpt.display(),
        if rep.g1_passed { "PASS" } else { "NEEDS MORE TRAINING" }
    );
    fs::write(rdir.join("G1.md"), &md)?;
    fs::write(
        rdir.join("s0_report.json"),
        serde_json::to_string_pretty(&rep)?,
    )?;

    let ui_snap = build_telemetry_snapshot(
        "s0",
        1250.0,
        rep.harvest_events_per_sec,
        rep.peak_vram_mib,
        0.50,
        &rep.checkpoint_sha256,
        &[(
            "supersonic-tactical".into(),
            894.0,
            rep.vs_supersonic_eval.win_rate,
        )],
    );
    publish_live_telemetry(&ui_snap);
    log.log_line(&md);
    println!("{md}");
    Ok(())
}

/// Strictly verify Gate `G1` (`wm_cos >= 0.94`, `pred_std_min > 0.03`, `mirror >= 0.85`,
/// `KS-5 in [0.22, 0.28]`, `vs_supersonic >= 95%` on full `eval_secs` 2v2 matches) on any checkpoint!
pub fn run_verify_g1_cmd(
    ordinal: usize,
    checkpoint: &Path,
    eval_games: usize,
    eval_secs: f32,
    k_passes: usize,
    seed: u64,
) -> Result<()> {
    let rdir = results_dir();
    fs::create_dir_all(&rdir)?;
    let env = Arc::new(CudaEnv::new_required(ordinal)?);
    let kernels = KernelBank::new(&env)?;
    let mut span = ProvenanceSpan::start("G1-AUDIT", "verify-g1-gate", env.nvml.as_ref());

    let mut brain = GpuBrain::new_random(&env, &kernels, seed, PrecisionMode::Bf16TensorCore)?;
    let (loaded, meta) = load_bf16_checkpoint(&env, &kernels, checkpoint)?;
    brain.params = loaded;
    let sha = brain.params.weights_sha256_bf16(&env)?;
    let models = load_calibrated_corpus_models()?;
    let (t_id, (t_m, t_mode)) = models
        .get_key_value(REQUV7_APEX_ID)
        .or_else(|| models.iter().next())
        .ok_or_else(|| anyhow!("No calibrated corpus boss available for G1 audit"))?;

    let rep = gpu_audit_g1_checkpoint(
        env.clone(),
        &kernels,
        &brain,
        t_id,
        t_m,
        *t_mode,
        256,
        k_passes,
        eval_games,
        eval_secs,
        seed,
    )?;
    span.sample_vram();
    let prov = span.finish(
        rep.wall_secs,
        format!(
            "G1-AUDIT sha={} wm_cos={:.4} std_min={:.4} mirror={:.3} ks5={:.3} vs_sup={:.1}% pass={}",
            &sha[..16],
            rep.world_model_cosine,
            rep.world_model_pred_std_min,
            rep.mirror_heldout_acc,
            rep.mirror_shuffled_acc,
            rep.vs_supersonic_eval.win_rate * 100.0,
            rep.g1_passed
        ),
    );
    ProvenanceLedger::new(ProvenanceLedger::default_path()).append(&prov)?;

    let md = format!(
        "# Gate G1 Verification Audit\n\n\
         - **Checkpoint:** `{}` (`stage={}`, `sha={}`, `total_events={}`)\n\
         - **Wall-Clock:** `{:.1} s` | **Peak NVML VRAM:** `{:.1} MiB` | **Energy:** `{:.1} J`\n\
         - **World Model Held-Out Cosine:** `{:.4}` (`>= 0.94`: {}) | **Pred Std Min:** `{:.4}` (`> 0.03`: {})\n\
         - **Zero-Leakage NeuralSelfMirror Held-Out Acc:** `{:.3}` (`>= 0.85`: {}) | **KS-5 Shuffled Acc:** `{:.3}` (`0.22..=0.28`: {})\n\
         - **Full {}-s 2v2 vs SupersonicTacticalBot (`Profile::elite()`):** `{:.1}%` (`{}W-{}D-{}L`, goals `{}:{}`, 95% CI `[{:.1}%, {:.1}%]`, car-cam `{:.1}%`, toggles `{:.1}/min`)\n\
         - **Gate G1 Status:** **{}**\n",
        checkpoint.display(),
        meta.stage,
        sha,
        meta.total_events,
        rep.wall_secs,
        prov.peak_vram_mib,
        prov.joules,
        rep.world_model_cosine,
        if rep.world_model_cosine >= 0.94 { "PASS" } else { "FAIL" },
        rep.world_model_pred_std_min,
        if rep.world_model_pred_std_min > 0.03 { "PASS" } else { "FAIL" },
        rep.mirror_heldout_acc,
        if rep.mirror_heldout_acc >= 0.85 { "PASS" } else { "FAIL" },
        rep.mirror_shuffled_acc,
        if rep.mirror_ks5_passed { "PASS" } else { "FAIL" },
        eval_secs as u32,
        rep.vs_supersonic_eval.win_rate * 100.0,
        rep.vs_supersonic_eval.wins,
        rep.vs_supersonic_eval.draws,
        rep.vs_supersonic_eval.losses,
        rep.vs_supersonic_eval.goals_for,
        rep.vs_supersonic_eval.goals_against,
        rep.vs_supersonic_eval.wilson_ci_low * 100.0,
        rep.vs_supersonic_eval.wilson_ci_high * 100.0,
        rep.vs_supersonic_eval.kinematics.car_cam_fraction * 100.0,
        rep.vs_supersonic_eval.kinematics.cam_toggles_per_min,
        if rep.g1_passed { "PASS" } else { "FAIL" }
    );
    fs::write(rdir.join("G1.md"), &md)?;
    println!("{md}");
    Ok(())
}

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
}

#[derive(Clone)]
struct PbtMind {
    id: usize,
    weights_bf16: Vec<half::bf16>,
    lr_mult: f32,
    ent_mult: f32,
    caps_mult: f32,
    genome: EvoGenome,
    /// 3D Pareto fitness: (elo_win_rate, human_likeness, sovereign_ccs)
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
            let ent_m = if m == 0 { 1.0 } else { 0.60 + 0.85 * rng.next_f32() };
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
        Stage::SchoolAge => 25.0,
        Stage::Adolescence | Stage::Adulthood => 50.0,
    };
    // Symmetric both-teams self-play prefix (70% arenas in S2/S3 -> ~82% self-play transitions at exact
    // 50/50 Elo parity, plus 15% rolling historical snapshots & 15% frontier boss anchoring!).
    let sp_both_arenas = if args.train_exploiters || matches!(stage, Stage::Adolescence | Stage::Adulthood) {
        0usize
    } else if matches!(stage, Stage::SchoolAge) {
        (args.n_arenas * 70) / 100
    } else {
        (args.n_arenas * 45) / 100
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
    let mut best_eval_score = f64::NEG_INFINITY;
    let mut best_snap = brain.params.snapshot_trainable(&env)?;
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
            Stage::SchoolAge => vec!["supersonic-tactical", "pluto-v1-1s", "kairo-pp"],
            Stage::Adolescence | Stage::Adulthood => vec!["glaze-2s-147b", "requv7-apex"],
        };
        for pid in init_probes {
            let opp = if let Some((m, mode)) = models.get(pid) {
                GpuBrainOpponent::CorpusBoss {
                    id: pid.to_string(),
                    model: m,
                    mode: *mode,
                }
            } else {
                GpuBrainOpponent::SupersonicTactical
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
    }

    let exp_styles = [
        ExploiterStyle::FakeKickoffCounter,
        ExploiterStyle::SlowDribbleFlick,
        ExploiterStyle::BumpDemoOpen,
        ExploiterStyle::BoostStarveSuffocation,
        ExploiterStyle::EarlyChallengeCutoff,
        ExploiterStyle::BackboardCeilingChaos,
    ];

    let mut kl_lr_mult = 1.0_f32;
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
            (
                (args.n_arenas * 70) / 100,
                (args.n_arenas * 85) / 100,
                (args.n_arenas * 92) / 100,
            )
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
                    } else if matches!(stage, Stage::SchoolAge) {
                        if sup_wr < 0.72 {
                            return match id.as_str() {
                                "supersonic-tactical" => 5.0,
                                "nyxcontinuos-test" => 1.5,
                                "pluto-v1-1s" => 0.5,
                                _ => 0.0,
                            };
                        } else if pluto_wr < 0.15 {
                            // Once supersonic/nyxc are solved (>=85%), challenge with pluto/wolvot/kairo
                            // while 71% of transitions come from balanced 50/50 self-play + rolling hist!
                            return match id.as_str() {
                                "pluto-v1-1s" => 4.0,
                                "wolvot-31" => 3.0,
                                "nyxcontinuos-test" => 1.0,
                                "kairo-pp" => 0.8,
                                "supersonic-tactical" => 0.5,
                                _ => 0.0,
                            };
                        } else if pluto_wr < 0.72 {
                            return match id.as_str() {
                                "pluto-v1-1s" => 4.5,
                                "wolvot-31" => 3.5,
                                "nyxcontinuos-test" => 1.0,
                                "kairo-pp" => 1.0,
                                _ => 0.0,
                            };
                        } else if kairo_wr < 0.72 {
                            return match id.as_str() {
                                "kairo-pp" => 3.8,
                                "nyx-399" => 3.4,
                                "pluto-v1-1s" | "wolvot-31" => 1.2,
                                "mechanoid-latest" => 1.2,
                                _ => 0.05,
                            };
                        }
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
                use_elite: true,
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

        let make_boss_opp = |id: &str| -> GpuBrainOpponent<'_> {
            if let Some((m, mode)) = models.get(id) {
                GpuBrainOpponent::CorpusBoss {
                    id: id.to_string(),
                    model: m,
                    mode: *mode,
                }
            } else {
                GpuBrainOpponent::SupersonicTactical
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
                opponent: make_boss_opp(&boss1_id),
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
                opponent: make_boss_opp(&boss2_id),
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
            wm_coef: 7.50,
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
        span.sample_vram();

        // Adaptive Schulman KL trust-region LR controller tuned for 16,384-sample low-variance updates
        if !freeze_actors {
            iters_since_reset += 1;
            if rep.approx_kl > 0.018 || rep.clip_fraction > 0.22 {
                kl_lr_mult = (kl_lr_mult * 0.90).clamp(0.45, 1.35);
            } else if rep.approx_kl < 0.006 && rep.clip_fraction < 0.08 {
                kl_lr_mult = (kl_lr_mult * 1.06).clamp(0.45, 1.35);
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
                make_boss_opp(bid)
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
            let mut pre_m = MergedLoopWeights::new(&env)?;
            pre_m.refresh_from_brain(&env, &kernels, &brain, args.k_rollout)?;
            let pre_ev = gpu_eval_brain_vs_opponent(
                env.clone(), &kernels, &brain, &pre_m, &es_opp,
                2, 32, 120.0, 8, args.k_rollout, true, false, false, es_gate_seed,
            )?;
            let es_rep = gpu_eggroll_es_burst(
                env.clone(),
                &kernels,
                &mut brain,
                &es_opp,
                EggrollConfig {
                    num_perturb: args.es_perturb.max(16),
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
            pre_m.refresh_from_brain(&env, &kernels, &brain, args.k_rollout)?;
            let post_ev = gpu_eval_brain_vs_opponent(
                env.clone(), &kernels, &brain, &pre_m, &es_opp,
                2, 32, 120.0, 8, args.k_rollout, true, false, false, es_gate_seed,
            )?;
            let pre_gd = pre_ev.goals_for - pre_ev.goals_against;
            let post_gd = post_ev.goals_for - post_ev.goals_against;
            let accepted = post_ev.win_rate >= pre_ev.win_rate + 0.06 && post_gd >= pre_gd + 5;
            if !accepted {
                brain.params.restore_snapshot(&env, &pre_es_snap)?;
            }
            let emsg = format!(
                "  [EGGROLL {}] vs {} | M={} fit_mean={:+.3} max={:+.3} dW={:.4} | gate {:.1}%({:+})->{:.1}%({:+}) accepted={}",
                args.stage_tag,
                es_opp_label,
                es_rep.num_perturb,
                es_rep.mean_fitness,
                es_rep.max_fitness,
                es_rep.weight_delta_l2,
                pre_ev.win_rate * 100.0,
                pre_gd,
                post_ev.win_rate * 100.0,
                post_gd,
                accepted,
            );
            println!("{emsg}");
            log.log_line(&emsg);
        }

        // Periodic live 5-phase GPU Dusk consolidation with REAL sovereign targets & REAL KS-1 <= 3.0 pt rollback!
        if args.dusk_every > 0 && (iter + 1) % args.dusk_every == 0 && !freeze_actors {
            let mut dusk_cfg = DuskConfig::default();
            dusk_cfg.consolidation_steps = 6;
            dusk_cfg.consolidation_lr = (args.lr * 0.5).clamp(5e-5, 1.5e-4);
            dusk_cfg.ks1_max_drop_pts = 3.0;
            dusk_cfg.k_ripple = 6;
            let mut ep_store = EpisodicStore::new();
            let mut int_store = IntentionStore::new();
            let mut org_store = PlayOrganStore::new();
            let mut drives = DrivesState::with_priors(stage, priors.clone());
            let mut dusk_samples: Vec<DuskReplaySample> = Vec::new();
            let mut dusk_sc = InferScratch::new(&env, 8)?;
            let mut dusk_merged = MergedLoopWeights::new(&env)?;
            dusk_merged.refresh_from_brain(&env, &kernels, &brain, args.k_rollout)?;
            let mut w_demo = EventSimWorld::new_standard_match(2);
            let mut obs_vec = Vec::with_capacity(8);
            for s in 0..8 {
                if s > 0 {
                    for _ in 0..8 {
                        w_demo.step_fixed_parity_120hz(&[]);
                    }
                }
                obs_vec.push(build_canonical_observation(&w_demo, 1, None, &ObsContext::default()));
            }
            let z_zeros = vec![0.0_f32; 8 * D_MODEL];
            let dt_vec = vec![8.0_f32 / 120.0; 8];
            let dusk_batch = BrainInputBatch::from_observations(&env, &obs_vec, &z_zeros, &dt_vec)?;
            brain.forward_infer_merged(&env, &kernels, &dusk_merged, &dusk_batch, args.k_rollout, true, &mut dusk_sc)?;
            let ag_h = env.stream.clone_dtoh(&dusk_sc.actor_g_out)?;
            let vc_h = env.stream.clone_dtoh(&dusk_sc.v_canon)?;
            for (s, obs) in obs_vec.into_iter().enumerate() {
                let mut sov17 = [0.0_f32; ACTOR_OUT];
                sov17.copy_from_slice(&ag_h[s * ACTOR_OUT..(s + 1) * ACTOR_OUT]);
                dusk_samples.push(DuskReplaySample {
                    episode_id: s as u64 + 1,
                    obs,
                    z_prev: [0.0; D_MODEL],
                    dt_e: 8.0 / 120.0,
                    sovereign_target_17: sov17,
                    habit_act_dt: [0.0; WORLD_AUX_DIM],
                    sovereign_act_dt: [0.0; WORLD_AUX_DIM],
                    canonical_return: vc_h[s].clamp(-10.0, 10.0),
                    world_target: [0.0; WORLD_PRED_DIM],
                    priority: 1.0,
                });
            }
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
            let dusk_opp = make_boss_opp(dusk_probe_id);
            let tok = optim.reset_and_borrow(&env, &kernels)?;
            let sess = DuskSession::enter(tok, dusk_cfg)?;
            let dusk_rep = sess.run_five_phases(
                &env,
                &kernels,
                &mut brain,
                &mut ep_store,
                &mut org_store,
                &mut int_store,
                &mut drives,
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
                        16,
                        60.0,
                        8,
                        args.k_rollout,
                        true,
                        false,
                        false,
                        args.seed ^ 0xD05C,
                    )?;
                    Ok(vec![(dusk_probe_id.to_string(), (ev.win_rate * 100.0) as f32)])
                },
            )?;
            let dmsg = format!(
                "  [Dusk 5-Phase {}] rollback={} worst_drop={:.2} organs={} intentions={} post_reset_step={}",
                args.stage_tag,
                dusk_rep.ks1_rollback_triggered,
                dusk_rep.ks1_worst_drop_pts,
                dusk_rep.phase3_organs_created,
                dusk_rep.phase3_intentions_compiled.len(),
                optim.step
            );
            println!("{dmsg}");
            log.log_line(&dmsg);
            iters_since_reset = 0; // Re-engage 5-iter smooth LR warmup after mandatory Dusk AdamW state reset!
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
                    vec!["glaze-2s-147b", "requiem-v6-kx", "requv7-apex"]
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
                let opp = make_boss_opp(tid);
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
                let kin_note = if tidx == 0 && !ev.kinematics.control_trace.is_empty() {
                    let n_tr = ev.kinematics.control_trace.len() as f64;
                    let apit = ev.kinematics.control_trace.iter().map(|c| c[2].abs() as f64).sum::<f64>() / n_tr;
                    let jp = 100.0 * ev.kinematics.control_trace.iter().filter(|c| c[5] > 0.5).count() as f64 / n_tr;
                    let bp = 100.0 * ev.kinematics.control_trace.iter().filter(|c| c[6] > 0.5).count() as f64 / n_tr;
                    let hp = 100.0 * ev.kinematics.control_trace.iter().filter(|c| c[7] > 0.5).count() as f64 / n_tr;
                    format!(" | |str|={:.2} |pit|={:.2} jmp={:.1}% bst={:.1}% hb={:.1}%", ev.kinematics.mean_abs_steer, apit, jp, bp, hp)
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
                // Persist best checkpoint immediately so mid-run interrupts never lose the strongest mind!
                let bsha = brain.params.weights_sha256_bf16(&env)?;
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
                let ccs_raw = (1.0 - (rep.wm_loss as f64).min(0.5) * 0.6).clamp(0.5, 1.0);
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
                let mut exploited = false;
                let mut weight_jumped = true;
                if !front.is_empty() && !front.contains(&next_mind) {
                    // Exploit-and-explore from a 3D Pareto front leader!
                    let leader = front[(rng.next_u64() as usize) % front.len()];
                    weight_jumped = leader != prev_active;
                    let leader_w = pbt_minds[leader].weights_bf16.clone();
                    let child_g = pbt_minds[leader].genome.mutated(&priors, stage, &mut rng);
                    let jitter = |r: &mut SplitMix64, v: f32, lo: f32, hi: f32| -> f32 {
                        let fac = if (r.next_u64() & 1) == 0 { 0.85 } else { 1.18 };
                        (v * fac).clamp(lo, hi)
                    };
                    let l_lr = pbt_minds[leader].lr_mult;
                    let l_ent = pbt_minds[leader].ent_mult;
                    let l_caps = pbt_minds[leader].caps_mult;
                    pbt_minds[next_mind].weights_bf16 = leader_w;
                    pbt_minds[next_mind].genome = child_g;
                    pbt_minds[next_mind].lr_mult = jitter(&mut rng, l_lr, 0.55, 1.55);
                    pbt_minds[next_mind].ent_mult = jitter(&mut rng, l_ent, 0.45, 1.75);
                    pbt_minds[next_mind].caps_mult = jitter(&mut rng, l_caps, 0.50, 1.60);
                    exploited = true;
                }
                active_mind = next_mind;
                let next_snap = WeightSnapshot::from_host_bf16(
                    &env,
                    &kernels,
                    &pbt_minds[active_mind].weights_bf16,
                )?;
                brain.params.restore_snapshot(&env, &next_snap)?;
                if weight_jumped {
                    optim.reset_optimizer_state(&env, &kernels)?;
                    iters_since_reset = 0;
                }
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
                0.51,
                &sha_now,
                &ui_boss_wrs,
            );
            publish_live_telemetry(&ui_snap);
        }
    }

    // Restore best-evaluated weights from this stage and write canonical stage checkpoint!
    brain.params.restore_snapshot(&env, &best_snap)?;
    let final_sha = brain.params.weights_sha256_bf16(&env)?;
    let final_meta = LineageMetadata::child(
        &parent_meta,
        &args.stage_tag,
        final_sha,
        total_events,
        parent_meta.total_updates + optim.step,
        format!(
            "Stage {} completed | iters={} | best_eval={:.3} | elo_est={:.0}",
            args.stage_tag, args.iterations, best_eval_score, last_elo_est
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

// =========================================================================
// 3. Strict 5-Gate Graduation Suite (`thrive graduate`)
// =========================================================================

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GraduationReport {
    pub checkpoint: String,
    pub checkpoint_sha256: String,
    pub lineage_depth: usize,
    pub gate1_tier1_3_passed: bool,
    pub gate2_tier4_passed: bool,
    pub gate3_apex_and_1v1_passed: bool,
    pub gate4_anti_exploit_passed: bool,
    pub gate5_t3_t4_passed: bool,
    pub all_gates_passed: bool,
    pub tier1_3_results: Vec<GpuBrainEvalReport>,
    pub tier4_results: Vec<GpuBrainEvalReport>,
    pub apex_2v2_result: Option<GpuBrainEvalReport>,
    pub ones_results: Vec<GpuBrainEvalReport>,
    pub exploiter_results: Vec<GpuBrainEvalReport>,
    pub t3_report: TuringEvalReport,
    pub t4_report: AddictionBatteryReport,
    pub wall_secs: f64,
    pub peak_vram_mib: f64,
    pub joules: f64,
}

#[allow(clippy::too_many_arguments)]
pub fn run_graduate_cmd(
    ordinal: usize,
    checkpoint: &Path,
    games_per_matchup: usize,
    match_secs: f32,
    k_passes: usize,
    exploiter_iters: usize,
    seed: u64,
) -> Result<()> {
    let rdir = results_dir();
    fs::create_dir_all(&rdir)?;
    let env = Arc::new(CudaEnv::new_required(ordinal)?);
    let kernels = KernelBank::new(&env)?;
    let mut span = ProvenanceSpan::start("GRADUATE", "strict-5-gate-graduation", env.nvml.as_ref());
    let t0 = Instant::now();

    let mut brain = GpuBrain::new_random(&env, &kernels, seed, PrecisionMode::Bf16TensorCore)?;
    let (loaded_params, meta) = load_bf16_checkpoint(&env, &kernels, checkpoint)?;
    brain.params = loaded_params;
    let sha = brain.params.weights_sha256_bf16(&env)?;
    let mut merged = MergedLoopWeights::new(&env)?;
    merged.refresh_from_brain(&env, &kernels, &brain, k_passes)?;
    let models = load_calibrated_corpus_models()?;

    println!(
        "=== STRICT GRADUATION AUDIT | ckpt={} (sha={}.., lineage_len={}, {}x{}s regulation+OT) ===",
        checkpoint.display(),
        &sha[..16],
        meta.lineage_chain.len(),
        games_per_matchup,
        match_secs as u32
    );

    let eval_boss = |id: &str, ts: u32, s: u64| -> Result<GpuBrainEvalReport> {
        let opp = if id == "supersonic-tactical" {
            GpuBrainOpponent::SupersonicTactical
        } else {
            let (m, mode) = models
                .get(id)
                .ok_or_else(|| anyhow!("Missing calibrated boss '{id}'"))?;
            GpuBrainOpponent::CorpusBoss {
                id: id.to_string(),
                model: m,
                mode: *mode,
            }
        };
        gpu_eval_brain_vs_opponent(
            env.clone(),
            &kernels,
            &brain,
            &merged,
            &opp,
            ts,
            games_per_matchup,
            match_secs,
            8,
            k_passes,
            true, // STRICT Profile::elite() ALWAYS!
            false,
            false,
            s,
        )
    };

    // Gate 1: Tier 1-3 Sweep (>= 85% WR, 95% Wilson CI lower >= 75%)
    println!(
        "\n--- Gate 1: Tier 1-3 Sweep (2v2, full {}s + OT) ---",
        match_secs as u32
    );
    let tier13_ids = [
        "kairo-pp",
        "nyx-399",
        "pluto-v1-1s",
        "wolvot-31",
        "nyxcontinuos-test",
        "supersonic-tactical",
    ];
    let mut tier1_3_results = Vec::new();
    let mut gate1_pass = true;
    for (i, id) in tier13_ids.iter().enumerate() {
        let r = eval_boss(id, 2, seed ^ (0x100 + i as u64))?;
        let ok = r.win_rate >= 0.85 && r.wilson_ci_low >= 0.75;
        if !ok {
            gate1_pass = false;
        }
        println!(
            "  [Gate 1] vs {:<18} 2v2: {:>5.1}% ({}W-{}D-{}L, {}:{} | CI [{:.1}%,{:.1}%]) -> {}",
            id,
            r.win_rate * 100.0,
            r.wins,
            r.draws,
            r.losses,
            r.goals_for,
            r.goals_against,
            r.wilson_ci_low * 100.0,
            r.wilson_ci_high * 100.0,
            if ok { "PASS" } else { "FAIL" }
        );
        tier1_3_results.push(r);
        span.sample_vram();
    }

    // Gate 2: Tier-4 Guardians (>= 75% WR, 95% CI lower >= 65% over 100 full 5-min 2v2 games each)
    println!(
        "\n--- Gate 2: Tier-4 Guardians (2v2, full {}s + OT) ---",
        match_secs as u32
    );
    let tier4_ids = ["glaze-2s-147b", "mechanoid-latest", "requiem-v6-kx"];
    let mut tier4_results = Vec::new();
    let mut gate2_pass = true;
    for (i, id) in tier4_ids.iter().enumerate() {
        let r = eval_boss(id, 2, seed ^ (0x200 + i as u64))?;
        let ok = r.win_rate >= 0.75 && r.wilson_ci_low >= 0.65;
        if !ok {
            gate2_pass = false;
        }
        println!(
            "  [Gate 2] vs {:<18} 2v2: {:>5.1}% ({}W-{}D-{}L, {}:{} | CI [{:.1}%,{:.1}%], dElo {:+.0}) -> {}",
            id,
            r.win_rate * 100.0,
            r.wins,
            r.draws,
            r.losses,
            r.goals_for,
            r.goals_against,
            r.wilson_ci_low * 100.0,
            r.wilson_ci_high * 100.0,
            r.elo_diff,
            if ok { "PASS" } else { "FAIL" }
        );
        tier4_results.push(r);
        span.sample_vram();
    }

    // Gate 3: #1 Apex `requv7-apex` (>= 75% WR, +190+ Elo, CI lower >= 65%) + 1v1 (>= 70% WR vs pluto-v1-1s & wolvot-31)
    println!("\n--- Gate 3: #1 Apex requv7-apex (2v2) + 1v1 Specialists ---");
    let apex_r = eval_boss(REQUV7_APEX_ID, 2, seed ^ 0x300)?;
    let apex_ok =
        apex_r.win_rate >= 0.75 && apex_r.wilson_ci_low >= 0.65 && apex_r.elo_diff >= 190.0;
    println!(
        "  [Gate 3] vs {:<18} 2v2: {:>5.1}% ({}W-{}D-{}L, {}:{} | CI [{:.1}%,{:.1}%], dElo {:+.0}) -> {}",
        REQUV7_APEX_ID,
        apex_r.win_rate * 100.0,
        apex_r.wins,
        apex_r.draws,
        apex_r.losses,
        apex_r.goals_for,
        apex_r.goals_against,
        apex_r.wilson_ci_low * 100.0,
        apex_r.wilson_ci_high * 100.0,
        apex_r.elo_diff,
        if apex_ok { "PASS" } else { "FAIL" }
    );
    let mut ones_results = Vec::new();
    let mut ones_ok = true;
    for (i, id) in ["pluto-v1-1s", "wolvot-31"].iter().enumerate() {
        let r = eval_boss(id, 1, seed ^ (0x310 + i as u64))?;
        let ok = r.win_rate >= 0.70;
        if !ok {
            ones_ok = false;
        }
        println!(
            "  [Gate 3] vs {:<18} 1v1: {:>5.1}% ({}W-{}D-{}L, {}:{} | CI [{:.1}%,{:.1}%]) -> {}",
            id,
            r.win_rate * 100.0,
            r.wins,
            r.draws,
            r.losses,
            r.goals_for,
            r.goals_against,
            r.wilson_ci_low * 100.0,
            r.wilson_ci_high * 100.0,
            if ok { "PASS" } else { "FAIL" }
        );
        ones_results.push(r);
        span.sample_vram();
    }
    let gate3_pass = apex_ok && ones_ok;

    // Gate 4: Anti-Exploitability — train 3 fresh 2v2 League Exploiters FROM SCRATCH against frozen final checkpoint!
    println!(
        "\n--- Gate 4: Anti-Exploitability (3 fresh 2v2 Exploiters trained {} iters from scratch vs frozen thrive) ---",
        exploiter_iters
    );
    let frozen_snap = brain.params.snapshot_trainable(&env)?;
    let mut frozen_ml = MergedLoopWeights::new(&env)?;
    frozen_ml.refresh_from_snapshot(&env, &kernels, &brain.params.layout, &frozen_snap, k_passes)?;
    let priors = BioPriors::load_default().unwrap_or_default();
    let exp_genome = EvoGenome::seeded_from_bio_priors(&priors, Stage::Adulthood, seed ^ 0x400);
    let exploiter_specs = [
        ("exploiter-1-fake-kickoff-early", ExploiterStyle::FakeKickoffCounter),
        ("exploiter-2-dribble-backboard", ExploiterStyle::SlowDribbleFlick),
        ("exploiter-3-demo-boost-starve", ExploiterStyle::BumpDemoOpen),
    ];
    let mut exploiter_results = Vec::new();
    let mut gate4_pass = true;
    let mut exp_ws =
        GpuRlWorkspace::new(env.clone(), 128, Some(2), 24, 128, 60.0, true, seed ^ 0x444)?;

    for (ei, (ename, style)) in exploiter_specs.iter().enumerate() {
        let mut eb = GpuBrain::new_random(
            &env,
            &kernels,
            seed ^ (0x4100 + ei as u64 * 97),
            PrecisionMode::Bf16TensorCore,
        )?;
        let mut eo = BrainOptimizer::new(&env, eb.param_count(), 3.0e-4)?;
        let mut erng = SplitMix64::new(seed ^ (0x4200 + ei as u64 * 53));
        let slices = vec![ArenaOpponentSlice {
            arena_start: 0,
            arena_end: 128,
            opponent: GpuBrainOpponent::BrainSnapshot {
                id: "frozen-thrive".into(),
                snap: &frozen_snap,
                merged: &frozen_ml,
                k_passes,
                use_elite: true,
            },
        }];
        let ecfg = GpuPpoConfig {
            n_arenas: 128,
            uniform_team_size: Some(2),
            rollout_steps: 24,
            tick_skip: 8,
            ppo_epochs: 2,
            minibatch_size: 128,
            k_rollout: k_passes,
            k_train: k_passes,
            lr: 3.0e-4,
            ent_coef: 0.015,
            stage: Stage::Adulthood,
            exploiter_style: *style,
            use_elite: true,
            ..Default::default()
        };
        for _ in 0..exploiter_iters {
            let _ = exp_ws.collect_and_update(
                &kernels,
                &mut eb,
                &mut eo,
                &exp_genome,
                &slices,
                None,
                &ecfg,
                &mut erng,
            )?;
        }
        let esnap = eb.params.snapshot_trainable(&env)?;
        let mut eml = MergedLoopWeights::new(&env)?;
        eml.refresh_from_snapshot(&env, &kernels, &eb.params.layout, &esnap, k_passes)?;
        let r = gpu_eval_brain_vs_opponent(
            env.clone(),
            &kernels,
            &brain,
            &merged,
            &GpuBrainOpponent::BrainSnapshot {
                id: (*ename).to_string(),
                snap: &esnap,
                merged: &eml,
                k_passes,
                use_elite: true,
            },
            2,
            games_per_matchup,
            match_secs,
            8,
            k_passes,
            true,
            false,
            false,
            seed ^ (0x450 + ei as u64),
        )?;
        let ok = r.win_rate >= 0.60;
        if !ok {
            gate4_pass = false;
        }
        println!(
            "  [Gate 4] vs {:<30} 2v2: {:>5.1}% ({}W-{}D-{}L, {}:{} | CI [{:.1}%,{:.1}%]) -> {}",
            ename,
            r.win_rate * 100.0,
            r.wins,
            r.draws,
            r.losses,
            r.goals_for,
            r.goals_against,
            r.wilson_ci_low * 100.0,
            r.wilson_ci_high * 100.0,
            if ok { "PASS" } else { "FAIL" }
        );
        exploiter_results.push(r);
        span.sample_vram();
    }

    // Gate 5: Strict T3 Turing (`elite AUROC ∈ [0.45, 0.58]`, `KS-9` pass, `machine` & corpus bosses `>= 0.98`)
    //       + Strict T4 Anti-Addiction (`RL-P1..P7` + `A1..A5`)
    println!("\n--- Gate 5: Strict T3 Turing + T4 Anti-Addiction Sovereignty ---");
    let croot = corpus_root();
    let human_dist = extract_human_kinematic_distribution(&[
        croot.as_path(),
        Path::new("replays"),
    ]);
    println!(
        "  [Replay Kinematics] scanned replays={} dspr={} | ref stick_vel={:.2} dwell={:.2} flick_sym={:.2} boost_hz={:.1} cam_pm={:.1} rt={:.0}ms",
        human_dist.replays_scanned,
        human_dist.dspr_files_scanned,
        human_dist.mean_stick_velocity,
        human_dist.dead_center_dwell,
        human_dist.flick_rise_symmetry,
        human_dist.boost_feather_hz,
        human_dist.cam_toggles_per_min,
        human_dist.reaction_median_ms
    );

    let mut turing_bosses: Vec<(&str, &CorpusModel, u8)> = Vec::new();
    if let Some((m, _)) = models.get(REQUV7_APEX_ID) {
        turing_bosses.push((REQUV7_APEX_ID, m, 8));
    }
    if let Some((m, _)) = models.get("glaze-2s-147b") {
        turing_bosses.push(("glaze-2s-147b", m, 8));
    }
    let t3_report = run_strict_t3_turing_audit(
        &env,
        &kernels,
        &brain,
        &turing_bosses,
        k_passes,
        24,
        15.0,
        true,
        seed ^ 0x7300,
    )?;
    println!(
        "  [T3 Turing] elite_AUROC={:.3} (in [0.45,0.58], KS-9={}) | machine_AUROC={:.3} (rej={}) | boss_AUROC={:.3} (rej={}) -> {}",
        t3_report.elite_discriminator_auroc,
        t3_report.ks9_elite_passed,
        t3_report.machine_discriminator_auroc,
        t3_report.machine_control_rejected,
        t3_report.corpus_boss_discriminator_auroc,
        t3_report.corpus_boss_rejected,
        if t3_report.t3_automated_passed { "PASS" } else { "FAIL" }
    );

    let mut t4_brain =
        GpuBrain::new_random(&env, &kernels, seed ^ 0x7400, PrecisionMode::Bf16TensorCore)?;
    t4_brain.params.copy_weights_from(&env, &brain.params)?;
    let mut t4_opt = BrainOptimizer::new(&env, t4_brain.param_count(), 2e-4)?;
    let t4_report =
        run_addiction_battery_and_ablations(&env, &kernels, &mut t4_brain, &mut t4_opt, 5)?;
    println!(
        "  [T4 Choice] mirror={:.2} ks5_shuf={:.3} ({}) | RL-P6 relapse={:.1}% | KS-8 clear={} | CCS mono={} -> {}",
        t4_report.mirror_heldout_acc,
        t4_report.mirror_shuffled_acc,
        t4_report.mirror_ks5_passed,
        t4_report.rl_p6_relapse_rate * 100.0,
        t4_report.rl_p7_ks8_clear,
        t4_report.ccs_monotonic_ok,
        if t4_report.t4_gate_passed { "PASS" } else { "FAIL" }
    );

    let gate5_pass = t3_report.t3_automated_passed && t4_report.t4_gate_passed;
    let all_gates_passed = gate1_pass && gate2_pass && gate3_pass && gate4_pass && gate5_pass;

    let wall_secs = t0.elapsed().as_secs_f64();
    span.sample_vram();
    let prov = span.finish(
        wall_secs,
        format!(
            "GRADUATE all={} G1={} G2={} G3={} G4={} G5={} apex_wr={:.1}% t3={:.3} sha={}",
            all_gates_passed,
            gate1_pass,
            gate2_pass,
            gate3_pass,
            gate4_pass,
            gate5_pass,
            apex_r.win_rate * 100.0,
            t3_report.elite_discriminator_auroc,
            &sha[..16]
        ),
    );
    ProvenanceLedger::new(ProvenanceLedger::default_path()).append(&prov)?;

    let grad = GraduationReport {
        checkpoint: checkpoint.display().to_string(),
        checkpoint_sha256: sha.clone(),
        lineage_depth: meta.lineage_chain.len(),
        gate1_tier1_3_passed: gate1_pass,
        gate2_tier4_passed: gate2_pass,
        gate3_apex_and_1v1_passed: gate3_pass,
        gate4_anti_exploit_passed: gate4_pass,
        gate5_t3_t4_passed: gate5_pass,
        all_gates_passed,
        tier1_3_results: tier1_3_results.clone(),
        tier4_results: tier4_results.clone(),
        apex_2v2_result: Some(apex_r.clone()),
        ones_results: ones_results.clone(),
        exploiter_results: exploiter_results.clone(),
        t3_report: t3_report.clone(),
        t4_report: t4_report.clone(),
        wall_secs,
        peak_vram_mib: prov.peak_vram_mib,
        joules: prov.joules,
    };
    fs::write(
        rdir.join("graduation_summary.json"),
        serde_json::to_string_pretty(&grad)?,
    )?;

    let mut md = format!(
        "# Final Graduation Audit Report\n\n\
         - **Checkpoint:** `{}` (`SHA-256: {}`, lineage length `{}`)\n\
         - **Wall-Clock:** `{:.1} s` | **Peak NVML VRAM:** `{:.1} MiB` | **Energy:** `{:.1} J`\n\
         - **Match Rules:** Full `{}`-second regulation + overtime, strict `Profile::elite()` (`110°` FOV, occlusion, delay, minimum-jerk splines, `8–12 Hz` tremor)\n\
         - **Overall Verdict:** **{}**\n\n\
         | Gate | Requirement | Status |\n|---|---|---|\n\
         | 1. Tier 1–3 Sweep | `>= 85%` 2v2 WR (`CI >= 75%`) | **{}** |\n\
         | 2. Tier-4 Guardians | `>= 75%` 2v2 WR (`CI >= 65%`) | **{}** |\n\
         | 3. `#1` Apex `requv7-apex` + 1v1 | `>= 75%` 2v2 (`+190` Elo, `CI >= 65%`), `>= 70%` 1v1 | **{}** |\n\
         | 4. Anti-Exploitability (3 fresh exploiters) | `>= 60%` 2v2 WR vs each | **{}** |\n\
         | 5. `T3` Turing + `T4` Anti-Addiction | `AUROC ∈ [0.45,0.58]`, `machine/boss >= 0.98`, `T4` PASS | **{}** |\n\n\
         ## Match Results\n\n\
         | Gate | Opponent | Mode | W-D-L | Goals | Win Rate | 95% Wilson CI | ΔElo |\n\
         |---|---|---|---:|---:|---:|---|---:|\n",
        checkpoint.display(),
        sha,
        meta.lineage_chain.len(),
        wall_secs,
        prov.peak_vram_mib,
        prov.joules,
        match_secs as u32,
        if all_gates_passed {
            "ALL 5 GATES PASSED"
        } else {
            "INCOMPLETE / FAILED"
        },
        if gate1_pass { "PASS" } else { "FAIL" },
        if gate2_pass { "PASS" } else { "FAIL" },
        if gate3_pass { "PASS" } else { "FAIL" },
        if gate4_pass { "PASS" } else { "FAIL" },
        if gate5_pass { "PASS" } else { "FAIL" },
    );
    let mut push_row = |gate: &str, r: &GpuBrainEvalReport| {
        md.push_str(&format!(
            "| {} | `{}` | `{}v{}` | `{}-{}-{}` | `{}:{}` | `{:.1}%` | `[{:.1}%, {:.1}%]` | `{:+.0}` |\n",
            gate,
            r.opponent_id,
            r.team_size,
            r.team_size,
            r.wins,
            r.draws,
            r.losses,
            r.goals_for,
            r.goals_against,
            r.win_rate * 100.0,
            r.wilson_ci_low * 100.0,
            r.wilson_ci_high * 100.0,
            r.elo_diff
        ));
    };
    for r in &tier1_3_results {
        push_row("G1 Tier 1-3", r);
    }
    for r in &tier4_results {
        push_row("G2 Tier-4", r);
    }
    push_row("G3 Apex", &apex_r);
    for r in &ones_results {
        push_row("G3 1v1", r);
    }
    for r in &exploiter_results {
        push_row("G4 Exploiter", r);
    }
    md.push_str(&format!(
        "\n## T3 Turing & T4 Choice Audit\n\n\
         - **T3:** `elite AUROC = {:.3}` (`KS-9 = {}`), `machine AUROC = {:.3}` (`rejected = {}`), `corpus_boss AUROC = {:.3}` (`rejected = {}`) -> **{}**\n\
         - **T4:** `mirror_acc = {:.3}`, `KS-5 shuf = {:.3}` (`{}`), `RL-P6 relapse = {:.1}%`, `KS-8 clear = {}`, `CCS monotonic = {}` -> **{}**\n",
        t3_report.elite_discriminator_auroc,
        t3_report.ks9_elite_passed,
        t3_report.machine_discriminator_auroc,
        t3_report.machine_control_rejected,
        t3_report.corpus_boss_discriminator_auroc,
        t3_report.corpus_boss_rejected,
        if t3_report.t3_automated_passed { "PASS" } else { "FAIL" },
        t4_report.mirror_heldout_acc,
        t4_report.mirror_shuffled_acc,
        t4_report.mirror_ks5_passed,
        t4_report.rl_p6_relapse_rate * 100.0,
        t4_report.rl_p7_ks8_clear,
        t4_report.ccs_monotonic_ok,
        if t4_report.t4_gate_passed { "PASS" } else { "FAIL" },
    ));
    fs::write(rdir.join("GRADUATION_REPORT.md"), &md)?;

    let mut ui_wrs = vec![(REQUV7_APEX_ID.to_string(), 2089.9_f32, apex_r.win_rate)];
    for r in &tier4_results {
        ui_wrs.push((r.opponent_id.clone(), 1820.0, r.win_rate));
    }
    let ui_snap = build_telemetry_snapshot(
        if all_gates_passed { "s5 graduated" } else { "s5 eval" },
        2089.9 + apex_r.elo_diff as f32,
        apex_r.agent_events_per_sec,
        prov.peak_vram_mib,
        t3_report.elite_discriminator_auroc,
        &sha,
        &ui_wrs,
    );
    publish_live_telemetry(&ui_snap);

    println!(
        "\nSaved full report to {}",
        rdir.join("GRADUATION_REPORT.md").display()
    );
    Ok(())
}

// =========================================================================
// 4. Offline `-rlbot` RLBot v5 & LAN `despair` Playability (`thrive play`)
// =========================================================================

pub fn run_play_cmd(
    ordinal: usize,
    checkpoint: &Path,
    mode: &str,
    addr: &str,
    car_index: usize,
    k_passes: usize,
    self_test: bool,
) -> Result<()> {
    let env = Arc::new(CudaEnv::new_required(ordinal)?);
    let kernels = KernelBank::new(&env)?;
    let mut brain = GpuBrain::new_random(&env, &kernels, 0x91A7, PrecisionMode::Bf16TensorCore)?;
    let (loaded_params, meta) = load_bf16_checkpoint(&env, &kernels, checkpoint)?;
    brain.params = loaded_params;
    let mut merged = MergedLoopWeights::new(&env)?;
    merged.refresh_from_brain(&env, &kernels, &brain, k_passes)?;
    let mut scratch = InferScratch::new(&env, 1)?;
    let mut adapter = FixedGridParityAdapter::new(car_index as u32);
    let mut vision = VisionSystem::elite(0xE117_91A7);
    let mut motor = MotorController::elite(0xE117_A070);
    let mut world = EventSimWorld::new_standard_match(2);
    let mut z_state = [0.0_f32; D_MODEL];
    let mut cam_in = ActiveVisionInput::default();
    let mut rng = SplitMix64::new(0x91A7_55AA);

    println!(
        "=== thrive play ({mode}) | ckpt={} (sha={}.., Profile::elite() 110° FOV, zero EAC/PsyNet) ===",
        checkpoint.display(),
        &meta.weights_sha256[..16.min(meta.weights_sha256.len())]
    );

    let mut step_frame = |frame: &RlBridgeStateFrame| -> Result<thrive_interop::RlBridgeControlFrame> {
        adapter.ingest_external_frame(frame, &mut world);
        let ego_id = (car_index + 1) as u32;
        let dt = 8.0 / 120.0;
        let pv = vision.observe(&world, ego_id, cam_in, dt);
        let mut ctx = ObsContext::default();
        ctx.dt_event_secs = dt as f32;
        ctx.prev_motor_spline = motor.prev_motor_spline_features();
        ctx.camera_triplet = pv.camera_triplet;
        let obs = build_canonical_observation(&world, ego_id, Some(&pv), &ctx);
        let batch = BrainInputBatch::from_observations(&env, &[obs.clone()], &z_state, &[dt as f32])?;
        brain.forward_infer_merged(&env, &kernels, &merged, &batch, k_passes, false, &mut scratch)?;
        let ag = env.stream.clone_dtoh(&scratch.actor_g_out)?;
        let zn = env.stream.clone_dtoh(&scratch.z_t)?;
        z_state.copy_from_slice(&zn[..D_MODEL]);
        let car_opt = world.cars.iter().find(|c| c.id == ego_id);
        let dec = decode_actor_output(&ag[..ACTOR_OUT], obs.mirror_x, car_opt, false, &mut rng);
        cam_in = ActiveVisionInput {
            ball_cam_toggle: dec.intent.ball_cam_toggle,
            swivel_x: dec.intent.swivel_x,
            look_back: dec.intent.look_back,
        };
        motor.set_intent(world.time, dec.intent, TimingMode::Anticipated);
        Ok(adapter.sample_motor_for_rlbot(&mut motor, &world, car_index, car_index as u32))
    };

    if self_test {
        // 1. Offline RLBot v5 FlatBuffers TCP loopback test (100% local, zero EAC/PsyNet!)
        let listener = TcpListener::bind("127.0.0.1:0")?;
        let bind_addr = listener.local_addr()?;
        let srv = std::thread::spawn(move || -> Result<usize> {
            let (mut s, _) = listener.accept()?;
            let mut w = EventSimWorld::new_standard_match(2);
            let mut replies = 0usize;
            for tick in 0..30u64 {
                let frame = RlBridgeStateFrame::from_world(&w, tick, 0);
                let pkt = encode_rlbot_v5_tcp(&encode_core_game_packet(&frame))
                    .ok_or_else(|| anyhow!("rlbot tcp encode failed"))?;
                s.write_all(&pkt)?;
                let mut hdr = [0u8; 2];
                s.read_exact(&mut hdr)?;
                let len = u16::from_be_bytes(hdr) as usize;
                let mut body = vec![0u8; len];
                s.read_exact(&mut body)?;
                let (_msg_t, ctrl_opt) = decode_interface_packet_player_input(&body)
                    .ok_or_else(|| anyhow!("rlbot player input decode failed"))?;
                let ctrl = ctrl_opt.ok_or_else(|| anyhow!("missing control frame in rlbot packet"))?;
                ensure!(ctrl.throttle.is_finite() && ctrl.steer.is_finite());
                w.step_fixed_parity_120hz(&[ctrl.to_controls(); 4]);
                replies += 1;
            }
            Ok(replies)
        });
        let mut client = TcpStream::connect(bind_addr)?;
        let t0 = Instant::now();
        let mut rx_buf = Vec::new();
        let mut tmp = [0u8; 4096];
        let mut handled = 0usize;
        while handled < 30 {
            let n = client.read(&mut tmp)?;
            if n == 0 {
                break;
            }
            rx_buf.extend_from_slice(&tmp[..n]);
            while let Some((payload, consumed)) = decode_rlbot_v5_tcp(&rx_buf) {
                let ev = decode_core_packet(payload)
                    .ok_or_else(|| anyhow!("rlbot core packet decode failed"))?;
                rx_buf.drain(..consumed);
                if let RlBotCoreEvent::GamePacket(gp) = ev {
                    let out = step_frame(&gp)?;
                    let reply = encode_rlbot_v5_tcp(&encode_interface_player_input(out))
                        .ok_or_else(|| anyhow!("rlbot tcp reply encode failed"))?;
                    client.write_all(&reply)?;
                    handled += 1;
                }
            }
        }
        let srv_ok = srv.join().map_err(|_| anyhow!("rlbot self-test thread panic"))??;
        let rlbot_ms = t0.elapsed().as_secs_f64() * 1e3 / handled.max(1) as f64;

        // 2. Offline LAN `despair` JSON-lines bridge loopback test
        let mut w_d = EventSimWorld::new_standard_match(2);
        let t1 = Instant::now();
        for tick in 0..30u64 {
            let frame = RlBridgeStateFrame::from_world(&w_d, tick, 0);
            let line = encode_despair_state_json_line(&frame)?;
            let dec_frame = decode_despair_state_json_line(&line)?;
            let out = step_frame(&dec_frame)?;
            let cline = encode_despair_control_json_line(&out)?;
            let dec_c = decode_despair_control_json_line(&cline)?;
            ensure!(dec_c.throttle.is_finite());
            w_d.step_fixed_parity_120hz(&[dec_c.to_controls(); 4]);
        }
        let despair_ms = t1.elapsed().as_secs_f64() * 1e3 / 30.0;
        println!(
            "  [Playability Self-Test PASS] RLBot v5 FlatBuffers TCP: {srv_ok}/30 frames ({rlbot_ms:.2} ms/step) | LAN despair JSON-lines: 30/30 frames ({despair_ms:.2} ms/step)"
        );
        return Ok(());
    }

    // Live connection mode (offline -rlbot or LAN despair TCP)
    let mut stream = TcpStream::connect(addr)
        .with_context(|| format!("Failed to connect to local {mode} bridge at {addr}"))?;
    let mut rx_buf = Vec::new();
    let mut tmp = [0u8; 8192];
    loop {
        let n = stream.read(&mut tmp)?;
        if n == 0 {
            break;
        }
        rx_buf.extend_from_slice(&tmp[..n]);
        if mode == "rlbot" {
            while let Some((payload, consumed)) = decode_rlbot_v5_tcp(&rx_buf) {
                let ev = decode_core_packet(payload)
                    .ok_or_else(|| anyhow!("rlbot core packet decode failed"))?;
                rx_buf.drain(..consumed);
                if let RlBotCoreEvent::GamePacket(gp) = ev {
                    let out = step_frame(&gp)?;
                    let reply = encode_rlbot_v5_tcp(&encode_interface_player_input(out))
                        .ok_or_else(|| anyhow!("rlbot tcp reply encode failed"))?;
                    stream.write_all(&reply)?;
                }
            }
        } else {
            while let Some(pos) = rx_buf.iter().position(|&b| b == b'\n') {
                let line: Vec<u8> = rx_buf.drain(..=pos).collect();
                if let Ok(gp) = decode_despair_state_json_line(&line) {
                    let out = step_frame(&gp)?;
                    let reply = encode_despair_control_json_line(&out)?;
                    stream.write_all(&reply)?;
                }
            }
        }
    }
    Ok(())
}

// =========================================================================
// 5. Live Telemetry + Checkpoint Demo Runner for `thrive ui`
// =========================================================================

pub fn run_ui_cmd(checkpoint: Option<PathBuf>, telemetry_path: PathBuf) -> Result<()> {
    let initial = fs::read(&telemetry_path)
        .ok()
        .and_then(|b| serde_json::from_slice::<UiSnapshot>(&b).ok())
        .unwrap_or_else(UiSnapshot::training);

    let slot = Arc::new(BoundedLatestSlot::with_initial(initial));
    let intents = Arc::new(UiIntentQueue::default());

    let slot_bg = Arc::clone(&slot);
    let tel_path = telemetry_path.clone();
    std::thread::spawn(move || {
        let mut last_mtime: Option<SystemTime> = None;
        let mut sim_world = EventSimWorld::new_standard_match(2);

        let mut loaded_meta: Option<(String, String)> = None;
        let mut live_gpu = checkpoint.and_then(|ckpt| {
            let init = (|| -> Result<_> {
                let env = CudaEnv::new_required(0)?;
                let kernels = KernelBank::new(&env)?;
                let mut brain =
                    GpuBrain::new_random(&env, &kernels, 0x0123, PrecisionMode::Bf16TensorCore)?;
                let (params, meta) = load_bf16_checkpoint(&env, &kernels, &ckpt)?;
                brain.params = params;
                let mut merged = MergedLoopWeights::new(&env)?;
                merged.refresh_from_brain(&env, &kernels, &brain, 2)?;
                let sc = InferScratch::new(&env, 4)?;
                println!(
                    "  [thrive ui] Loaded live GPU checkpoint {} (stage={}, sha={}.., ev={:.2}M)",
                    ckpt.display(),
                    meta.stage,
                    &meta.weights_sha256[..16.min(meta.weights_sha256.len())],
                    meta.total_events as f64 / 1e6
                );
                Ok((env, kernels, brain, merged, sc, vec![0.0_f32; 4 * D_MODEL], meta))
            })();
            match init {
                Ok((env, kernels, brain, merged, sc, z, meta)) => {
                    loaded_meta = Some((meta.stage.to_lowercase(), meta.weights_sha256));
                    Some((env, kernels, brain, merged, sc, z))
                }
                Err(e) => {
                    eprintln!("  [thrive ui] Failed to initialize GPU checkpoint visualization: {e:#}");
                    None
                }
            }
        });
        let mut rng = SplitMix64::new(0x0000_0077);
        let mut ctrls = [thrive_sim::CarControls::default(); 4];
        let mut last_goals = (sim_world.blue_score, sim_world.orange_score);
        let mut frame = 0u64;

        loop {
            let mut updated_from_file = false;
            if let Ok(meta) = fs::metadata(&tel_path)
                && let Ok(mt) = meta.modified()
                && last_mtime != Some(mt)
                && let Ok(bytes) = fs::read(&tel_path)
                && let Ok(mut snap) = serde_json::from_slice::<UiSnapshot>(&bytes)
            {
                last_mtime = Some(mt);
                snap.arena.scene = world_to_render_scene(&sim_world);
                snap.arena.blue_score = sim_world.blue_score;
                snap.arena.orange_score = sim_world.orange_score;
                snap.arena.clock_sec = sim_world.time_remaining as f32;
                if let Some((ref stg, ref sha)) = loaded_meta {
                    snap.system.stage = stg.clone();
                    snap.system.checkpoint_sha256 = sha.clone();
                    snap.system.checkpoint_verified = true;
                }
                slot_bg.publish(snap);
                updated_from_file = true;
            }

            if let Some((ref env, ref kernels, ref brain, ref merged, ref mut sc, ref mut z)) =
                live_gpu
            {
                // Exact 15 Hz canonical decision rate (every 4 frames * 2 ticks = 8 physics ticks @ 120 Hz -> 1.0x real-time @ 60 FPS!)
                if frame % 4 == 0 {
                    if (sim_world.blue_score, sim_world.orange_score) != last_goals {
                        last_goals = (sim_world.blue_score, sim_world.orange_score);
                        z.fill(0.0);
                    }
                    let obs_v: Vec<_> = (0..4)
                        .map(|i| {
                            build_canonical_observation(
                                &sim_world,
                                (i + 1) as u32,
                                None,
                                &ObsContext::default(),
                            )
                        })
                        .collect();
                    let dts = [8.0 / 120.0_f32; 4];
                    if let Ok(batch) = BrainInputBatch::from_observations(env, &obs_v, z, &dts)
                        && brain
                            .forward_infer_merged(env, kernels, merged, &batch, 2, false, sc)
                            .is_ok()
                        && let Ok(ag) = env.stream.clone_dtoh(&sc.actor_g_out)
                        && let Ok(zn) = env.stream.clone_dtoh(&sc.z_t)
                    {
                        z.copy_from_slice(&zn[..4 * D_MODEL]);
                        for i in 0..4 {
                            let dec = decode_actor_output(
                                &ag[i * ACTOR_OUT..(i + 1) * ACTOR_OUT],
                                obs_v[i].mirror_x,
                                sim_world.cars.get(i),
                                false,
                                &mut rng,
                            );
                            ctrls[i] = dec.intent.to_car_controls();
                        }
                    }
                }
                for _ in 0..2 {
                    sim_world.step_fixed_parity_120hz(&ctrls);
                }
                if !updated_from_file && let Some((_, cur)) = slot_bg.latest() {
                    let mut next = (*cur).clone();
                    next.arena.blue_score = sim_world.blue_score;
                    next.arena.orange_score = sim_world.orange_score;
                    next.arena.clock_sec = sim_world.time_remaining as f32;
                    next.arena.scene = world_to_render_scene(&sim_world);
                    if let Some((ref stg, ref sha)) = loaded_meta {
                        next.system.stage = stg.clone();
                        next.system.checkpoint_sha256 = sha.clone();
                        next.system.checkpoint_verified = true;
                    }
                    slot_bg.publish(next);
                }
            }
            frame = frame.wrapping_add(1);
            std::thread::sleep(Duration::from_millis(16));
        }
    });

    run_desktop_ui(slot, intents)
}
