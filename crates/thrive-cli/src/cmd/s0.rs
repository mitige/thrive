//! `thrive gpu-s0`: Stage S0 GPU High-SSL Distillation & World-Model Lock (Gate G1).

use crate::gpu_pipeline::load_calibrated_corpus_models;
use crate::paths::{RotatingLog, checkpoints_dir, corpus_root, results_dir};
use crate::telemetry::{build_telemetry_snapshot, publish_live_telemetry};
use anyhow::{Context, Result, ensure};
use std::fs;
use std::path::PathBuf;
use std::sync::Arc;
use thrive_brain::{
    BrainOptimizer, GpuBrain, LineageMetadata, PrecisionMode, load_bf16_checkpoint,
    save_bf16_checkpoint,
};
use thrive_choice::NeuralSelfMirror;
use thrive_corpus::{ActionMode, CorpusModel};
use thrive_cuda::{CudaEnv, ProvenanceLedger, ProvenanceSpan};
use thrive_evo::{GpuS0Config, gpu_run_s0_distillation};
use thrive_kernels::KernelBank;

// =========================================================================
// 1. Stage S0 GPU High-SSL Distillation & World-Model Lock (`thrive gpu-s0`)
// =========================================================================

/// Long-horizon S0-XL DAgger controls (all defaults reproduce the original short S0 run).
#[derive(Debug, Clone)]
pub struct S0XlOptions {
    pub teacher: Option<String>,
    pub lr_start: Option<f32>,
    pub lr_end: Option<f32>,
    pub minibatch_size: usize,
    pub dagger_student_prob: f32,
    pub dagger_start_chunk: Option<usize>,
    pub late_dagger_start_chunk: Option<usize>,
    pub mid_eval_every: usize,
    pub mid_eval_games: usize,
    pub mid_eval_secs: f32,
    pub rolling_every: usize,
    pub student_prev_action: bool,
}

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
    xl: &S0XlOptions,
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
    let mut teacher_order = vec![
        "glaze-2s-147b",
        "mechanoid-latest",
        "requv7-apex",
        "requiem-v6-kx",
        "nyx-399",
        "kairo-pp",
        "pluto-v1-1s",
        "nyxcontinuos-test",
    ];
    if let Some(tid) = xl.teacher.as_deref() {
        let pos = teacher_order
            .iter()
            .position(|id| *id == tid)
            .with_context(|| format!("--teacher {tid} is not a calibrated corpus boss"))?;
        let chosen = teacher_order.remove(pos);
        teacher_order.insert(0, chosen);
    }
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
        "start S0 GPU distillation: n_arenas={n_arenas} steps={steps_per_chunk} chunks={total_chunks} upd/chunk={updates_per_chunk} teacher={} resume={:?} xl={xl:?}",
        teachers[0].0, resume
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
    let lr_start = xl.lr_start.unwrap_or(if is_dagger_resume { 2.2e-4 } else { 8.5e-4 });
    let lr_end = xl.lr_end.unwrap_or(3.0e-5);
    let mut optim = BrainOptimizer::new(&env, brain.param_count(), lr_start)?;
    optim.weight_decay = 0.005; // Respect MAGI guard: light WD < 0.03 on closed-init read gates & LoRA!
    optim.max_grad_norm = 4.0;
    let mut mirror = NeuralSelfMirror::new(seed ^ 0x5E1F, 0.035);

    let cfg = GpuS0Config {
        n_arenas,
        steps_per_chunk,
        total_chunks,
        dagger_start_chunk: xl.dagger_start_chunk.unwrap_or(if is_dagger_resume {
            (total_chunks / 5).max(2).min(total_chunks.saturating_sub(1))
        } else {
            (total_chunks * 25 / 100).max(2).min(total_chunks.saturating_sub(1))
        }),
        dagger_student_prob: xl.dagger_student_prob,
        tick_skip: 8,
        minibatch_size: xl.minibatch_size,
        updates_per_chunk,
        lr_start,
        lr_end,
        k_train: 2,
        eval_games_vs_supersonic: eval_games,
        eval_match_secs: eval_secs,
        seed,
        student_prev_action: xl.student_prev_action,
        mid_eval_every_chunks: xl.mid_eval_every,
        mid_eval_games: xl.mid_eval_games,
        mid_eval_secs: xl.mid_eval_secs,
        late_dagger_start_chunk: xl.late_dagger_start_chunk,
        rolling_ckpt_every_chunks: if is_dagger_resume { xl.rolling_every } else { 0 },
        rolling_ckpt_dir: Some(cdir.clone()),
        rolling_parent: parent_meta_opt.clone(),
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
        0.0, // T3 not yet measured on S0 checkpoint (no fabricated AUROC)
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
