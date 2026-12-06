//! `thrive eval-vs`: read-only match evaluation of any checkpoint against one opponent.
//!
//! Prints the outcome and executed-control kinematics; writes nothing under `results/` or
//! `checkpoints/`. `--stochastic` samples the policy's Beta/Bernoulli heads instead of acting on the
//! mean / `p >= 0.5` threshold; `--machine` runs the `Profile::machine()` negative control and is
//! labelled as such (never a graduation result).

use crate::gpu_pipeline::load_calibrated_corpus_models;
use anyhow::{Context, Result};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use thrive_brain::{GpuBrain, MergedLoopWeights, PrecisionMode, load_bf16_checkpoint};
use thrive_cuda::CudaEnv;
use thrive_evo::{GpuBrainOpponent, gpu_eval_brain_vs_opponent};
use thrive_kernels::KernelBank;

#[allow(clippy::too_many_arguments)]
pub fn run_eval_vs_cmd(
    ordinal: usize,
    checkpoint: &Path,
    opponents: &[String],
    opponent_ckpts: &[PathBuf],
    team_size: u32,
    games: usize,
    secs: f32,
    k_passes: usize,
    stochastic: bool,
    machine: bool,
    seed: u64,
) -> Result<()> {
    let env = Arc::new(CudaEnv::new_required(ordinal)?);
    let kernels = KernelBank::new(&env)?;
    let mut brain = GpuBrain::new_random(&env, &kernels, seed, PrecisionMode::Bf16TensorCore)?;
    let (loaded, meta) = load_bf16_checkpoint(&env, &kernels, checkpoint)
        .with_context(|| format!("Failed to load checkpoint {}", checkpoint.display()))?;
    brain.params = loaded;
    let mut merged = MergedLoopWeights::new(&env)?;
    merged.refresh_from_brain(&env, &kernels, &brain, k_passes)?;
    let models = load_calibrated_corpus_models()?;

    println!(
        "=== eval-vs {} (stage={}, sha={}.., ev={}) | profile={} | execution={} | {}v{} {}x{:.0}s K={} ===",
        checkpoint.display(),
        meta.stage,
        &meta.weights_sha256[..16.min(meta.weights_sha256.len())],
        meta.total_events,
        if machine { "MACHINE (negative control, not a graduation result)" } else { "elite" },
        if stochastic { "stochastic-sample" } else { "deterministic" },
        team_size,
        team_size,
        games,
        secs,
        k_passes
    );
    // Checkpoint-vs-checkpoint: the opponent is another `thrive` brain, always under `Profile::elite()`.
    for ock in opponent_ckpts {
        let mut obrain = GpuBrain::new_random(&env, &kernels, seed ^ 0x0BB0, PrecisionMode::Bf16TensorCore)?;
        let (oparams, ometa) = load_bf16_checkpoint(&env, &kernels, ock)
            .with_context(|| format!("Failed to load opponent checkpoint {}", ock.display()))?;
        obrain.params = oparams;
        let osnap = obrain.params.snapshot_trainable(&env)?;
        let mut omerged = MergedLoopWeights::new(&env)?;
        omerged.refresh_from_brain(&env, &kernels, &obrain, k_passes)?;
        let label = format!(
            "ckpt:{}({}M ev)",
            ock.file_stem().and_then(|s| s.to_str()).unwrap_or("?"),
            ometa.total_events / 1_000_000
        );
        let opp = GpuBrainOpponent::BrainSnapshot {
            id: label.clone(),
            snap: &osnap,
            merged: &omerged,
            k_passes,
            use_elite: !machine,
        };
        let rep = gpu_eval_brain_vs_opponent(
            env.clone(),
            &kernels,
            &brain,
            &merged,
            &opp,
            team_size,
            games,
            secs,
            8,
            k_passes,
            !machine,
            stochastic,
            false,
            seed,
        )?;
        println!(
            "  vs {:<34}: {:>5.1}% ({}W-{}D-{}L, goals {}:{}, 95%CI [{:.1}%,{:.1}%]) | {:.1}s",
            label,
            rep.win_rate * 100.0,
            rep.wins,
            rep.draws,
            rep.losses,
            rep.goals_for,
            rep.goals_against,
            rep.wilson_ci_low * 100.0,
            rep.wilson_ci_high * 100.0,
            rep.wall_secs
        );
    }
    for opp_id in opponents {
        let opp = if opp_id == "supersonic-tactical" {
            GpuBrainOpponent::SupersonicTactical
        } else {
            let (m, mode) = models
                .get(opp_id.as_str())
                .with_context(|| format!("unknown / unloadable opponent {opp_id}"))?;
            GpuBrainOpponent::CorpusBoss {
                id: opp_id.clone(),
                model: m,
                mode: *mode,
            }
        };
        let rep = gpu_eval_brain_vs_opponent(
            env.clone(),
            &kernels,
            &brain,
            &merged,
            &opp,
            team_size,
            games,
            secs,
            8,
            k_passes,
            !machine,
            stochastic,
            true,
            seed,
        )?;
        println!(
            "  vs {:<20}: {:>5.1}% ({}W-{}D-{}L, goals {}:{}, 95%CI [{:.1}%,{:.1}%]) | jmp={:.1}% bst={:.1}%(bavg={:.0},avl={:.0}%,bg={:.1}/s[{:.1}B/{:.1}S],opp={:.0}/{:.0}%,{:.1}/s[{:.1}B/{:.1}S]) hb={:.1}% |str|={:.2} |pit|={:.2} car_cam={:.1}% tog={:.1}/m | {:.1}s",
            opp_id,
            rep.win_rate * 100.0,
            rep.wins,
            rep.draws,
            rep.losses,
            rep.goals_for,
            rep.goals_against,
            rep.wilson_ci_low * 100.0,
            rep.wilson_ci_high * 100.0,
            rep.kinematics.jump_rate * 100.0,
            rep.kinematics.boost_rate * 100.0,
            rep.kinematics.mean_boost,
            rep.kinematics.boost_when_avail_rate * 100.0,
            rep.kinematics.boost_gained_per_sec,
            rep.kinematics.big_pads_per_min,
            rep.kinematics.small_pads_per_min,
            rep.kinematics.opp_mean_boost,
            rep.kinematics.opp_boost_rate * 100.0,
            rep.kinematics.opp_boost_gained_per_sec,
            rep.kinematics.opp_big_pads_per_min,
            rep.kinematics.opp_small_pads_per_min,
            rep.kinematics.handbrake_rate * 100.0,
            rep.kinematics.mean_abs_steer,
            rep.kinematics.mean_abs_pitch,
            rep.kinematics.car_cam_fraction * 100.0,
            rep.kinematics.cam_toggles_per_min,
            rep.wall_secs
        );
    }
    Ok(())
}
