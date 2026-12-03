//! `thrive verify-g1`: strict Gate G1 audit of any checkpoint.

use crate::gpu_pipeline::load_calibrated_corpus_models;
use crate::paths::results_dir;
use anyhow::{Result, anyhow};
use std::fs;
use std::path::Path;
use std::sync::Arc;
use thrive_brain::{GpuBrain, PrecisionMode, load_bf16_checkpoint};
use thrive_corpus::REQUV7_APEX_ID;
use thrive_cuda::{CudaEnv, ProvenanceLedger, ProvenanceSpan};
use thrive_evo::gpu_audit_g1_checkpoint;
use thrive_kernels::KernelBank;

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
