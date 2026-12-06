//! `thrive graduate`: strict 5-gate graduation suite.

use crate::gpu_pipeline::load_calibrated_corpus_models;
use crate::paths::{corpus_root, results_dir};
use crate::telemetry::{build_telemetry_snapshot, publish_live_telemetry};
use anyhow::{Result, anyhow, bail};
use serde::{Deserialize, Serialize};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;
use thrive_brain::{
    BrainOptimizer, GpuBrain, MergedLoopWeights, PrecisionMode, load_bf16_checkpoint,
};
use thrive_choice::Stage;
use thrive_corpus::{CorpusModel, REQUV7_APEX_ID};
use thrive_cuda::{CudaEnv, ProvenanceLedger, ProvenanceSpan};
use thrive_eval::{
    AddictionBatteryReport, ReplicatedHumanClip, TuringEvalReport,
    run_addiction_battery_and_ablations, run_strict_t3_turing_audit_with_replays,
};
use thrive_evo::{
    ArenaOpponentSlice, EvoGenome, ExploiterStyle, GpuBrainEvalReport, GpuBrainOpponent,
    GpuPpoConfig, GpuRlWorkspace, gpu_eval_brain_vs_opponent,
};
use thrive_interop::parse_replay_frames;
use thrive_kernels::KernelBank;
use thrive_math::{BioPriors, SplitMix64};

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
        let ok = r.win_rate >= 0.70 && r.wilson_ci_low >= 0.60;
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
        "\n--- Gate 4: Anti-Exploitability (3 fresh 2v2 Exploiters trained {exploiter_iters} iters from scratch vs frozen thrive) ---"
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
        GpuRlWorkspace::new(env.clone(), 256, Some(2), 48, 256, 45.0, true, seed ^ 0x444)?;

    for (ei, (ename, style)) in exploiter_specs.iter().enumerate() {
        let mut eb = GpuBrain::new_random(
            &env,
            &kernels,
            seed ^ (0x4100 + ei as u64 * 97),
            PrecisionMode::Bf16TensorCore,
        )?;
        let mut eo = BrainOptimizer::new(&env, eb.param_count(), 2.0e-4)?;
        let mut erng = SplitMix64::new(seed ^ (0x4200 + ei as u64 * 53));
        let slices = vec![ArenaOpponentSlice {
            arena_start: 0,
            arena_end: 256,
            opponent: GpuBrainOpponent::BrainSnapshot {
                id: "frozen-thrive".into(),
                snap: &frozen_snap,
                merged: &frozen_ml,
                k_passes,
                use_elite: true,
            },
        }];
        let ecfg = GpuPpoConfig {
            n_arenas: 256,
            uniform_team_size: Some(2),
            rollout_steps: 48,
            tick_skip: 8,
            ppo_epochs: 2,
            minibatch_size: 256,
            k_rollout: k_passes,
            k_train: k_passes,
            lr: 2.0e-4,
            ent_coef: 0.008,
            stage: Stage::Adolescence,
            exploiter_style: *style,
            base_sovereign_weight: 1.0,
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
        let ok = r.win_rate >= 0.60 && r.wilson_ci_low >= 0.50;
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

    // Gate 5: Strict T3 Turing (`elite AUROC ∈ [0.45, 0.58]`, `KS-9` pass, `machine` & corpus bosses `>= 0.98`,
    //         real verified SSL/RLCS `.replay` reference required; fails closed otherwise)
    //       + Strict T4 Anti-Addiction (`RL-P1..P7` + `A1..A5`)
    println!("\n--- Gate 5: Strict T3 Turing + T4 Anti-Addiction Sovereignty ---");
    let croot = corpus_root();
    let mut replay_sources: Vec<(PathBuf, bool)> = Vec::new();
    if let Ok(ssl_dir) = std::env::var("THRIVE_SSL_REPLAYS_DIR")
        && !ssl_dir.trim().is_empty()
    {
        replay_sources.push((PathBuf::from(ssl_dir), true));
    }
    replay_sources.push((PathBuf::from("replays"), false));
    replay_sources.push((croot.join("replays"), false));
    let mut human_clips: Vec<ReplicatedHumanClip> = Vec::new();
    let mut replay_files_decoded = 0usize;
    for (dir, is_verified_ssl) in &replay_sources {
        let Ok(rd) = fs::read_dir(dir) else { continue };
        for entry in rd.flatten() {
            let p = entry.path();
            if p.extension().and_then(|e| e.to_str()) != Some("replay") {
                continue;
            }
            let Ok(bytes) = fs::read(&p) else { continue };
            let Ok(rf) = parse_replay_frames(&bytes) else { continue };
            replay_files_decoded += 1;
            let dur_s = rf
                .times
                .last()
                .zip(rf.times.first())
                .map(|(a, b)| (a - b).max(1.0))
                .unwrap_or(1.0);
            let hz = (rf.times.len() as f32 / dur_s).clamp(1.0, 120.0);
            let fname = p
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("replay")
                .to_string();
            for tr in &rf.players {
                if tr.is_bot == Some(true) || tr.car_frame_count() < 64 {
                    continue;
                }
                let mut steer = Vec::with_capacity(tr.frames.len());
                let mut throttle = Vec::with_capacity(tr.frames.len());
                let mut handbrake = Vec::with_capacity(tr.frames.len());
                let mut boost = Vec::with_capacity(tr.frames.len());
                let mut jump = Vec::with_capacity(tr.frames.len());
                let mut ball_cam = Vec::with_capacity(tr.frames.len());
                let mut behind_view = Vec::with_capacity(tr.frames.len());
                for f in &tr.frames {
                    if f.car_instance.is_none() {
                        continue;
                    }
                    steer.push(f.steer.unwrap_or(0.0));
                    throttle.push(f.throttle.unwrap_or(0.0));
                    handbrake.push(f.handbrake.unwrap_or(false));
                    boost.push(f.boost_active.unwrap_or(false));
                    jump.push(
                        f.jump_active.unwrap_or(false)
                            || f.double_jump_active.unwrap_or(false)
                            || f.dodge_active.unwrap_or(false),
                    );
                    ball_cam.push(f.ball_cam.unwrap_or(true));
                    behind_view.push(f.behind_view.unwrap_or(false));
                }
                if steer.len() >= 64 {
                    human_clips.push(ReplicatedHumanClip {
                        steer,
                        throttle,
                        handbrake,
                        boost,
                        jump,
                        ball_cam,
                        behind_view,
                        sample_hz: hz,
                        is_verified_ssl_rlcs: *is_verified_ssl,
                        source_label: format!("{fname}:{}", tr.name.as_deref().unwrap_or("player")),
                    });
                }
            }
        }
    }
    let verified_n = human_clips.iter().filter(|c| c.is_verified_ssl_rlcs).count();
    println!(
        "  [Replay Corpus] decoded_files={} human_tracks={} verified_ssl_rlcs_tracks={} (set THRIVE_SSL_REPLAYS_DIR for verified SSL/RLCS .replay files)",
        replay_files_decoded,
        human_clips.len(),
        verified_n,
    );

    let mut turing_bosses: Vec<(&str, &CorpusModel, u8)> = Vec::new();
    if let Some((m, _)) = models.get(REQUV7_APEX_ID) {
        turing_bosses.push((REQUV7_APEX_ID, m, 8));
    }
    if let Some((m, _)) = models.get("glaze-2s-147b") {
        turing_bosses.push(("glaze-2s-147b", m, 8));
    }
    let t3_report = run_strict_t3_turing_audit_with_replays(
        &env,
        &kernels,
        &brain,
        &turing_bosses,
        k_passes,
        24,
        match_secs as f64,
        seed ^ 0x7300,
        &human_clips,
    )?;
    println!(
        "  [T3 Turing] status={} (verified={}) | elite_AUROC={:.3} (in [0.45,0.58], KS-9={}) | machine_AUROC={:.3} (rej={}) | boss_AUROC={:.3} (rej={}) | elo_ret={:.3} ({}) -> {}",
        t3_report.human_reference_status,
        t3_report.has_verified_human_reference,
        t3_report.elite_discriminator_auroc,
        t3_report.ks9_elite_passed,
        t3_report.machine_discriminator_auroc,
        t3_report.machine_control_rejected,
        t3_report.corpus_boss_discriminator_auroc,
        t3_report.corpus_boss_rejected,
        t3_report.elo_retention_ratio,
        t3_report.elo_retention_passed,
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
    if !all_gates_passed {
        bail!(
            "Graduation failed (gate1={gate1_pass}, gate2={gate2_pass}, gate3={gate3_pass}, gate4={gate4_pass}, gate5={gate5_pass}, t3_status={})",
            t3_report.human_reference_status
        );
    }
    Ok(())
}
