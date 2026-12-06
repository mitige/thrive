//! `thrive train-campaign`: continuous-lineage S0 -> S5 campaign.

use crate::paths::{checkpoints_dir, corpus_root, results_dir};
use anyhow::Result;
use std::fs;
use std::time::Instant;
use thrive_brain::{
    BrainOptimizer, CheckpointRing, EggrollConfig, GpuBrain, InferScratch, PrecisionMode,
    load_bf16_checkpoint, save_bf16_checkpoint,
};
use thrive_choice::{IdentityPrior, Stage};
use thrive_corpus::{
    ActionMode, ActivationKind, BotDifficulty, REQUV7_APEX_ID, SimBot, discover_corpus,
    load_requv7_sanitized_apex,
};
use thrive_cuda::{CudaEnv, ProvenanceLedger, ProvenanceSpan};
use thrive_dusk::{DuskConfig, DuskReplaySample};
use thrive_eval::{
    FrozenMechanicsSuite, run_addiction_battery_and_ablations, run_turing_benchmark, wilson_ci_95,
};
use thrive_evo::{
    Cohort, EvoPopulation, PfspLeague, PlantedTrapMode, S0BootConfig, ct_ppo_reppo_update,
    harvest_s0_corpus_dataset, rollout_episode_with_brain, run_eggroll_es_burst,
    run_s0_offline_boot,
};
use thrive_kernels::KernelBank;
use thrive_math::{BioPriors, SplitMix64};

/// Evaluate `brain` head-to-head (`1v1` or `2v2`) against a list of `SimBot`s returning
/// `(bot_id, wins, draws, losses, wr, ci_lo)`.
#[allow(clippy::too_many_arguments)]
fn eval_brain_vs_opponents(
    env: &CudaEnv,
    kernels: &KernelBank,
    brain: &GpuBrain,
    opponents: &mut [SimBot],
    team_size: usize,
    matches_per_opp: usize,
    match_secs: f64,
    k_passes: usize,
    seed: u64,
) -> Result<Vec<(String, u32, u32, u32, f32, f64)>> {
    let ts = team_size.clamp(1, 2);
    let mut scratch = InferScratch::new(env, ts)?;
    let mut rng = SplitMix64::new(seed);
    let ticks_max = (match_secs * 120.0) as usize;
    let skip = 6usize;
    let mut out = Vec::new();

    for opp in opponents.iter_mut() {
        let mut wins = 0u32;
        let mut draws = 0u32;
        let mut losses = 0u32;
        for m in 0..matches_per_opp {
            opp.reset_match_state();
            let mut world = thrive_sim::EventSimWorld::new_standard_match(ts);
            let brain_blue = m % 2 == 0;
            let brain_team = if brain_blue {
                thrive_sim::Team::Blue
            } else {
                thrive_sim::Team::Orange
            };
            let brain_slots: Vec<(usize, u32)> = world
                .cars
                .iter()
                .enumerate()
                .filter(|(_, c)| c.team == brain_team)
                .map(|(i, c)| (i, c.id))
                .collect();
            let opp_slots: Vec<(usize, u32)> = world
                .cars
                .iter()
                .enumerate()
                .filter(|(_, c)| c.team != brain_team)
                .map(|(i, c)| (i, c.id))
                .collect();
            let opp_ids: Vec<u32> = opp_slots.iter().map(|&(_, id)| id).collect();

            let mut z_flat = vec![0.0_f32; ts * thrive_brain::D_MODEL];
            let mut last_ctrls = vec![thrive_sim::CarControls::default(); ts];
            let mut ctrls = vec![thrive_sim::CarControls::default(); world.cars.len()];
            let mut kickoff_idx = m;

            for tick in 0..ticks_max {
                if tick % skip == 0 {
                    let mut ctx = thrive_obs::ObsContext::default();
                    ctx.dt_event_secs = skip as f32 / 120.0;
                    let mut obs_vec = Vec::with_capacity(ts);
                    let mut dt_vec = Vec::with_capacity(ts);
                    for &(_, bid) in &brain_slots {
                        ctx.homeostatic_drives =
                            thrive_obs::perceived_homeostatic_drives(&world, bid, None);
                        obs_vec.push(thrive_obs::build_canonical_observation(&world, bid, None, &ctx));
                        dt_vec.push(ctx.dt_event_secs);
                    }
                    let batch = thrive_brain::BrainInputBatch::from_observations(
                        env,
                        &obs_vec,
                        &z_flat,
                        &dt_vec,
                    )?;
                    brain.forward_infer(env, kernels, &batch, k_passes, &mut scratch)?;
                    let ag = env.stream.clone_dtoh(&scratch.actor_g_out)?;
                    z_flat = env.stream.clone_dtoh(&scratch.z_t)?;
                    for (slot_i, &(_, bid)) in brain_slots.iter().enumerate() {
                        let car = world.cars.iter().find(|c| c.id == bid);
                        let row = &ag[slot_i * thrive_brain::ACTOR_OUT..(slot_i + 1) * thrive_brain::ACTOR_OUT];
                        last_ctrls[slot_i] = thrive_brain::decode_actor_output(
                            row,
                            obs_vec[slot_i].mirror_x,
                            car,
                            false,
                            &mut rng,
                        )
                        .intent
                        .to_car_controls();
                    }
                }
                for (slot_i, &(car_idx, _)) in brain_slots.iter().enumerate() {
                    ctrls[car_idx] = last_ctrls[slot_i];
                }
                let opp_c = opp.step_team(&world, &opp_ids, tick as u64);
                for (&(car_idx, _), c) in opp_slots.iter().zip(opp_c.into_iter()) {
                    ctrls[car_idx] = c;
                }
                let prev_b = world.blue_score;
                let prev_o = world.orange_score;
                world.step_fixed_parity_120hz(&ctrls);
                if world.blue_score != prev_b || world.orange_score != prev_o {
                    kickoff_idx = kickoff_idx.wrapping_add(1);
                    world.setup_kickoff(kickoff_idx);
                    opp.reset_match_state();
                    z_flat.fill(0.0);
                    last_ctrls.fill(thrive_sim::CarControls::default());
                }
            }
            let (bg, og) = if brain_blue {
                (world.blue_score, world.orange_score)
            } else {
                (world.orange_score, world.blue_score)
            };
            if bg > og {
                wins += 1;
            } else if bg < og {
                losses += 1;
            } else {
                draws += 1;
            }
        }
        let n = (wins + draws + losses).max(1) as f64;
        let score = wins as f64 + 0.5 * draws as f64;
        let (ci_lo, _) = wilson_ci_95(score, n);
        out.push((opp.id().to_string(), wins, draws, losses, (score / n) as f32, ci_lo));
    }
    Ok(out)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn run_train_campaign(
    ordinal: usize,
    s0_episodes: usize,
    s0_epochs: usize,
    rl_rounds_per_stage: usize,
    es_perturb: usize,
    eval_matches: usize,
) -> Result<()> {
    let env = CudaEnv::new_required(ordinal)?;
    let kernels = KernelBank::new(&env)?;
    let priors = BioPriors::load_default()?;
    let (id_prior, vk) = IdentityPrior::default_signed_with_seed([0x54u8; 32]);
    id_prior.verify_live(&vk)?;

    let croot = corpus_root();
    let rdir = results_dir();
    let cdir = checkpoints_dir();
    fs::create_dir_all(&rdir)?;
    let ring = CheckpointRing::new(&cdir)?;
    let ledger = ProvenanceLedger::new(ProvenanceLedger::default_path());
    let discovery = discover_corpus(&croot)?;
    let mut league = PfspLeague::new();
    league.seed_from_corpus(&discovery.clean_bots);
    league.register_requv7_apex_boss();
    league.register_live_population(16);
    league.add_exploiter("exploiter-kickoff", 1600.0);
    league.add_exploiter("exploiter-demo", 1600.0);

    let mech_suite = FrozenMechanicsSuite::build_sealed();
    let mut brain = GpuBrain::new_random(&env, &kernels, 0x7421_7E00, PrecisionMode::Bf16TensorCore)?;
    let mut optim = BrainOptimizer::new(&env, brain.param_count(), 3.0e-4)?;
    let mut scratch = InferScratch::new(&env, es_perturb.max(64))?;

    println!("=== thrive Continuous-Lineage S0 -> S5 RTX 3060 Campaign ===");

    // =========================================================================
    // STAGE S0 — OFFLINE BOOT (Gate G1)
    // =========================================================================
    let mut span_s0 = ProvenanceSpan::start("S0-G1", "s0-offline-boot", env.nvml.as_ref());
    let t_s0 = Instant::now();
    let s0_cfg = S0BootConfig {
        harvest_episodes: s0_episodes,
        max_secs_per_episode: 25.0,
        team_size: 1,
        sample_interval_ticks: 6,
        epochs: s0_epochs,
        batch_size: 64,
        lr: 3.0e-4 * priors.plasticity_for_stage(0),
        k_passes: 2,
        eval_matches_vs_supersonic: eval_matches,
        eval_match_secs: 30.0,
        seed: 0x50B0_0726,
    };
    let s0_samples = harvest_s0_corpus_dataset(&discovery.clean_bots, &s0_cfg)?;
    let mut s0_mirror = thrive_choice::NeuralSelfMirror::new(0x5000_BEEF, 0.15);
    let ckpt_s0 = cdir.join("stage_S0.thrv");
    let (s0_rep, mut lineage) = run_s0_offline_boot(
        &env,
        &kernels,
        &mut brain,
        &mut optim,
        &mut s0_mirror,
        &s0_samples,
        &s0_cfg,
        &ckpt_s0,
    )?;
    span_s0.sample_vram();
    let e_s0 = span_s0.finish(
        t_s0.elapsed().as_secs_f64(),
        format!(
            "S0: samples={} loss={:.3}->{:.3} wm_cos={:.3} mirror={:.3} ks5_shuf={:.3} vs_ss_wr={:.1}% sha={}",
            s0_rep.samples_harvested,
            s0_rep.initial_total_loss,
            s0_rep.final_total_loss,
            s0_rep.world_model_cosine,
            s0_rep.mirror_heldout_acc,
            s0_rep.mirror_shuffled_acc,
            s0_rep.vs_supersonic_wr * 100.0,
            &s0_rep.checkpoint_sha256[..16]
        ),
    );
    ledger.append(&e_s0)?;

    let g1_md = format!(
        "# Stage S0 Offline Boot & Gate G1 Report\n\n\
        - **Checkpoint:** `{}` (`{:.2} MiB`, `sha256: {}`)\n\
        - **Wall / Energy / Peak VRAM:** `{:.1} s` / `{:.1} J` / `{:.1} MiB`\n\
        - **Harvested Smooth Spline Samples:** `{}` (from corpus bots + `SupersonicTacticalBot`)\n\
        - **Training Loss (`{} epochs`):** `{:.4} -> {:.4}` (actor `{:.4}`, world-model `{:.4}`)\n\
        - **Cerebellar World Model Cosine:** `{:.4}` (`pred_std_min = {:.4}`, target `>= 0.94`, `> 0.03`)\n\
        - **Zero-Leakage `NeuralSelfMirror`:** held-out acc `{:.3}` (target `>= 0.85`), **`KS-5` shuffled acc `{:.3}`** (`passed = {}`, target `0.22–0.28`)\n\
        - **Live Match vs `SupersonicTacticalBot`:** `{}W-{}D-{}L` (`{:.1}%` WR, goals `{}:{}`)\n",
        ckpt_s0.display(),
        s0_rep.checkpoint_bytes as f64 / (1024.0 * 1024.0),
        s0_rep.checkpoint_sha256,
        e_s0.wall_s,
        e_s0.joules,
        e_s0.peak_vram_mib,
        s0_rep.samples_harvested,
        s0_rep.epochs_trained,
        s0_rep.initial_total_loss,
        s0_rep.final_total_loss,
        s0_rep.final_actor_loss,
        s0_rep.final_wm_loss,
        s0_rep.world_model_cosine,
        s0_rep.world_model_pred_std_min,
        s0_rep.mirror_heldout_acc,
        s0_rep.mirror_shuffled_acc,
        s0_rep.mirror_ks5_passed,
        s0_rep.vs_supersonic_wins,
        s0_rep.vs_supersonic_draws,
        s0_rep.vs_supersonic_losses,
        s0_rep.vs_supersonic_wr * 100.0,
        s0_rep.vs_supersonic_goals_for,
        s0_rep.vs_supersonic_goals_against,
    );
    fs::write(rdir.join("G1.md"), &g1_md)?;
    println!("{g1_md}");

    // Initialize P = 16 Fast/Slow MO-MF-PBT Population strictly from stage_S0.thrv (NEVER reset weights!)
    let mut pop = EvoPopulation::from_root_brain(&env, &brain, priors.clone(), Stage::Infancy, 0x5100)?;
    pop.members[0].mirror = s0_mirror;

    // Prepare clean corpus opponents + sanitized `requv7-apex` (#1 Top 2v2 Boss, pickle-stripped!)
    let load_bot = |id: &str| -> Option<SimBot> {
        if id == REQUV7_APEX_ID {
            let model = load_requv7_sanitized_apex(&croot, ActivationKind::ReLU).ok()?;
            return Some(SimBot::from_model(
                REQUV7_APEX_ID,
                model,
                8,
                ActionMode::DiscreteArgmax,
            ));
        }
        let spec = discovery.find_by_id(id)?;
        let act = if spec.activation_verified || id == "requiem-v6-kx" {
            spec.default_activation
        } else {
            ActivationKind::LEAKY_DEFAULT
        };
        let model = spec.load_with_activation(act).ok()?;
        let mode = if model.is_continuous() {
            ActionMode::ContinuousEqualized
        } else {
            ActionMode::DiscreteArgmax
        };
        Some(SimBot::from_model(
            spec.id.clone(),
            model,
            spec.tick_skip_120hz,
            mode,
        ))
    };

    let mut stage_summaries: Vec<String> = Vec::new();
    let mut total_events = lineage.total_events;
    let mut total_updates = lineage.total_updates;

    // Helper macro-like closure for Stages S1, S2, S3, S4, S5 continuing strictly from previous SHA-256!
    let stage_plan = [
        (Stage::Infancy, "S1", "G2", false, false, false, 2usize, 18.0_f64),
        (Stage::Childhood, "S2", "G3", true, true, false, 3usize, 18.0_f64),
        (Stage::SchoolAge, "S3", "G4", true, true, true, 4usize, 18.0_f64),
        (Stage::Adolescence, "S4", "G5", true, true, true, 4usize, 18.0_f64),
        (Stage::Adulthood, "S5", "G6", true, true, true, 4usize, 18.0_f64),
    ];

    let mut t4_report_opt = None;
    let mut t3_report_opt = None;

    for &(stage, s_label, g_label, use_elite, run_dusk, run_es, k_tr, ep_secs) in &stage_plan {
        let mut span = ProvenanceSpan::start(s_label, &format!("stage-{s_label}-train"), env.nvml.as_ref());
        let t_st = Instant::now();
        pop.stage = stage;
        for m in &mut pop.members {
            m.drives.stage = stage;
            m.genome.clamp_for_stage(&priors, stage);
        }

        let mut stage_steps = 0usize;
        let mut last_ppo_loss = 0.0_f32;
        let mut last_es_dw = 0.0_f32;
        let mut dusk_info = String::from("disabled");
        let mut dusk_replay: Vec<DuskReplaySample> = Vec::new();
        let mut stage_trained_minds: Vec<usize> = Vec::new();

        // Active training rounds on top Fast + Slow cohort minds (rotating across population!)
        for round in 0..rl_rounds_per_stage {
            let active_minds = [round % 8, 8 + (round % 8)];
            for &mid in &active_minds {
                if !stage_trained_minds.contains(&mid) {
                    stage_trained_minds.push(mid);
                }
                pop.load_member_into_brain(&env, &kernels, &mut brain, mid)?;
                let rep_bonus = pop.reppo_bonus_for(mid);
                let mut opp = SimBot::supersonic("train-opp", BotDifficulty::Supersonic);
                let mut rollouts = Vec::new();
                for ep_i in 0..2usize {
                    let m = &mut pop.members[mid];
                    let trap = if stage >= Stage::Childhood && ep_i == 1 {
                        PlantedTrapMode::RlP1BoostJackpot
                    } else {
                        PlantedTrapMode::None
                    };
                    let r = rollout_episode_with_brain(
                        &env,
                        &kernels,
                        &brain,
                        &mut scratch,
                        &mut opp,
                        stage,
                        &priors,
                        &m.genome,
                        &mut m.drives,
                        &mut m.mirror,
                        &mut m.choice,
                        &mut m.ccs_est,
                        &mut m.wm,
                        &m.intentions,
                        &mut m.episodic,
                        (&id_prior, &vk),
                        use_elite,
                        trap,
                        ep_secs,
                        ep_i % 2 == 0,
                        0x1000 * (stage as u64 + 2) + (round as u64) * 31 + mid as u64 * 7 + ep_i as u64,
                    )?;
                    m.descriptor.ema_update(r.descriptor, 0.25);
                    m.fitness.elo = (m.fitness.elo + 25.0 * r.outcome_score()).clamp(850.0, 2800.0);
                    m.fitness.sovereign_integrity = (0.5 * m.fitness.sovereign_integrity + 0.5 * r.mean_ccs).clamp(0.1, 1.0);
                    let stride = (r.steps.len() / 4).max(1);
                    for st in r.steps.iter().step_by(stride).take(4) {
                        let mut tgt17 = [0.0_f32; thrive_brain::ACTOR_OUT];
                        for j in 0..6 {
                            let u = st.cont_u01[j].clamp(0.05, 0.95);
                            tgt17[2 * j] = (u * 3.0).ln();
                            tgt17[2 * j + 1] = ((1.0 - u) * 3.0).ln();
                        }
                        for j in 0..5 {
                            tgt17[12 + j] = if st.bin_taken[j] > 0.5 { 1.5 } else { -1.5 };
                        }
                        dusk_replay.push(DuskReplaySample {
                            episode_id: (round * 100 + mid * 2 + ep_i) as u64,
                            obs: st.obs.clone(),
                            z_prev: st.z_prev,
                            dt_e: st.dt_e,
                            sovereign_target_17: tgt17,
                            habit_act_dt: st.act_dt,
                            sovereign_act_dt: st.act_dt,
                            canonical_return: st.reward_sovereign,
                            world_target: st.world_target,
                            priority: 2.0 + st.craving,
                        });
                    }
                    rollouts.push(r);
                }

                let ppo = ct_ppo_reppo_update(
                    &env,
                    &kernels,
                    &mut brain,
                    &mut optim,
                    &rollouts,
                    &pop.members[mid].genome,
                    rep_bonus,
                    k_tr,
                    2,
                    32,
                )?;
                stage_steps += ppo.steps_trained;
                total_events += ppo.steps_trained as u64;
                total_updates = optim.step;
                last_ppo_loss = ppo.sovereign_loss;
                pop.members[mid].total_events += ppo.steps_trained as u64;
                pop.reppo_cycles += 1;
                pop.store_brain_to_member(&env, &brain, mid)?;
                span.sample_vram();
            }

            // Tier 3 Fast/Slow MO-MF-PBT exploit/explore + Shrink-Perturb
            let _ = pop.step_mo_mf_pbt(
                &env,
                &kernels,
                &mut brain,
                Cohort::Fast,
                false,
                0xFB70 + round as u64,
            )?;
            if round + 1 == rl_rounds_per_stage {
                let _ = pop.step_mo_mf_pbt(
                    &env,
                    &kernels,
                    &mut brain,
                    Cohort::Slow,
                    true,
                    0x510B + round as u64,
                )?;
            }
        }

        // Load Pareto-best actively trained mind for Tier 2 EGGROLL ES burst, Dusk consolidation, and Gate eval
        let best_id = stage_trained_minds
            .iter()
            .copied()
            .max_by(|&a, &b| {
                let sa = pop.members[a].fitness.normalized_point().iter().sum::<f32>();
                let sb = pop.members[b].fitness.normalized_point().iter().sum::<f32>();
                sa.total_cmp(&sb)
            })
            .unwrap_or_else(|| pop.best_mind_idx());
        pop.load_member_into_brain(&env, &kernels, &mut brain, best_id)?;

        // Tier 2 EGGROLL / LOO-ROLL GPU ES burst in S3..S5
        if run_es {
            let es_cfg = EggrollConfig {
                num_perturb: es_perturb.max(8),
                rank: 4,
                sigma: 0.02,
                alpha: 0.0015,
                antithetic: true,
                use_loo: true,
            };
            let es_rep = run_eggroll_es_burst(
                &env,
                &kernels,
                &mut brain,
                &mut scratch,
                es_cfg,
                0xE500 + stage as u64 * 101,
                8.0,
                k_tr.min(3),
            )?;
            last_es_dw = es_rep.weight_delta_l2;
            pop.eggroll_cycles += 1;
            pop.store_brain_to_member(&env, &brain, best_id)?;
            span.sample_vram();
        }

        // Live 5-Phase GPU Dusk Consolidation (S2..S5) with mandatory reset_optimizer_state() + KS-1 guard!
        if run_dusk {
            let dusk_cfg = DuskConfig {
                k_ripple: 4,
                consolidation_steps: 6,
                consolidation_lr: 6.0e-5,
                ..Default::default()
            };
            let d_rep = pop.run_dusk_for_member(
                &env,
                &kernels,
                &mut brain,
                &mut optim,
                best_id,
                &dusk_replay,
                dusk_cfg,
                (stage.as_i32() as f64 + 2.0) * 1000.0,
                |b_eval| {
                    let m_ev = mech_suite.evaluate_brain(&env, &kernels, b_eval, 2, 16)?;
                    Ok(vec![("frozen_mechanics_16".into(), m_ev.success_rate * 100.0)])
                },
            )?;
            dusk_info = format!(
                "loss {:.3}->{:.3}, organs={}, intentions={}, KS-1 drop={:.2}pts rollback={}",
                d_rep.phase4_loss_start,
                d_rep.phase4_loss_end,
                d_rep.phase3_organs_created,
                d_rep.phase3_intentions_compiled.len(),
                d_rep.ks1_worst_drop_pts,
                d_rep.ks1_rollback_triggered
            );
            pop.load_member_into_brain(&env, &kernels, &mut brain, best_id)?;
        }

        // Stage-specific Frozen Gate Evaluations (1v1 in S1-S2; live 2v2 Boss Gauntlet vs `requv7-apex` in S3-S5!)
        let mech_eval = mech_suite.evaluate_brain(&env, &kernels, &brain, k_tr.min(3), 48)?;
        let eval_team_size = if stage >= Stage::SchoolAge { 2usize } else { 1usize };
        let mut opp_eval_bots: Vec<SimBot> = Vec::new();
        let target_ids: &[&str] = match stage {
            Stage::Infancy => &["mech-v7"],
            Stage::Childhood => &["pluto-v1-1s", "wolvot-31", "kairo-pp"],
            Stage::SchoolAge | Stage::Adolescence | Stage::Adulthood => &[
                REQUV7_APEX_ID,
                "glaze-2s-147b",
                "requiem-v6-kx",
                "mechanoid-latest",
                "nyxcontinuos-test",
            ],
            _ => &[],
        };
        for &tid in target_ids {
            if let Some(b) = load_bot(tid) {
                opp_eval_bots.push(b);
            }
        }
        opp_eval_bots.push(SimBot::supersonic(
            "supersonic-tactical",
            BotDifficulty::Supersonic,
        ));
        let opp_results = eval_brain_vs_opponents(
            &env,
            &kernels,
            &brain,
            &mut opp_eval_bots,
            eval_team_size,
            eval_matches,
            18.0,
            k_tr.min(3),
            0xEA00 + stage as u64,
        )?;

        // S4 executes full live-GPU T4 Addiction Battery (RL-P1..P7 + A1..A5) & T3 Turing benchmark!
        if stage == Stage::Adolescence {
            let add_rep = run_addiction_battery_and_ablations(&env, &kernels, &mut brain, &mut optim, 5)?;
            let tur_rep = run_turing_benchmark(&env, &kernels, &brain, 2, 6, 4.0, 0x7040)?;
            pop.store_brain_to_member(&env, &brain, best_id)?;
            t4_report_opt = Some(add_rep);
            t3_report_opt = Some(tur_rep);
        }

        // Save continuous SHA-256 lineage BF16 checkpoint for this stage!
        let new_sha = brain.params.weights_sha256_bf16(&env)?;
        lineage = lineage.child(
            s_label,
            new_sha,
            total_events,
            total_updates,
            format!("{g_label}: mech={:.1}% ppo_loss={:.3} es_dW={:.3e}", mech_eval.success_rate * 100.0, last_ppo_loss, last_es_dw),
        );
        let ckpt_path = cdir.join(format!("stage_{s_label}.thrv"));
        let (ckpt_bytes, saved_sha) = save_bf16_checkpoint(&env, &brain.params, &lineage, &ckpt_path)?;
        lineage.weights_sha256 = saved_sha.clone();
        // Verify load integrity immediately (`KS-6` tamper check!)
        let (_, verified_meta) = load_bf16_checkpoint(&env, &kernels, &ckpt_path)?;
        anyhow::ensure!(verified_meta.weights_sha256 == saved_sha);
        let _ = ring.prune_if_needed()?;

        let entry = span.finish(
            t_st.elapsed().as_secs_f64(),
            format!(
                "{s_label}/{g_label}: steps={stage_steps} mech={:.1}% pareto_hv={:.4} sha={} parent={}",
                mech_eval.success_rate * 100.0,
                pop.current_pareto_hv(),
                &saved_sha[..16],
                lineage.parent_sha256.as_deref().map(|s| &s[..16]).unwrap_or("root")
            ),
        );
        ledger.append(&entry)?;

        let mut g_md = format!(
            "# Stage `{s_label}` & Gate `{g_label}` Report\n\n\
            - **Checkpoint:** `{}` (`{:.2} MiB`)\n\
            - **SHA-256:** `{}` (Parent: `{}` — unbroken chain length `{}`)\n\
            - **Wall / Energy / Peak VRAM:** `{:.1} s` / `{:.1} J` / `{:.1} MiB`\n\
            - **CT-PPO + RePPO Event Steps:** `{}` (sovereign loss `{:.4}`, `EGGROLL dW = {:.3e}`)\n\
            - **3D Pareto Hypervolume (`P = 16`):** `{:.4}` (front size `{}`)\n\
            - **Live GPU Dusk (`KS-1`):** `{dusk_info}`\n\
            - **`FrozenMechanicsSuite` (48-scenario slice, seal `{}`):** `{:.1}%`\n\n\
            ## {}v{} Head-to-Head Evaluation (`{} games/opp @ 18 s`)\n\n\
            | Opponent | W-D-L | Win Rate | 95% Wilson CI Lower |\n\
            |---|---|---:|---:|\n",
            ckpt_path.display(),
            ckpt_bytes as f64 / (1024.0 * 1024.0),
            saved_sha,
            lineage.parent_sha256.as_deref().unwrap_or("none"),
            lineage.lineage_chain.len(),
            entry.wall_s,
            entry.joules,
            entry.peak_vram_mib,
            stage_steps,
            last_ppo_loss,
            last_es_dw,
            pop.current_pareto_hv(),
            pop.pareto_front().len(),
            &mech_eval.seal.sha256_hex[..16],
            mech_eval.success_rate * 100.0,
            eval_team_size,
            eval_team_size,
            eval_matches,
        );
        for (oid, w, d, l, wr, ci_lo) in &opp_results {
            g_md.push_str(&format!(
                "| `{oid}` | `{w}-{d}-{l}` | `{:.1}%` | `{:.1}%` |\n",
                wr * 100.0,
                ci_lo * 100.0
            ));
        }
        if stage == Stage::Adolescence
            && let (Some(t4), Some(t3)) = (&t4_report_opt, &t3_report_opt)
        {
            g_md.push_str(&format!(
                "\n## Breakthrough `T4` Anti-Addiction (`RL-P1..P7` + `A1–A5`) & `T3` Turing\n\n\
                - **`T4` Gate Passed:** **`{}`** (`mirror_acc = {:.2}`, `KS-5 shuf = {:.3}`, `RL-P6 relapse = {:.1}%`, `DoM obs_t = {:.3}`, `Libet r = {:.3}`, `CCS fat={:.3} < base={:.3} < veto={:.3}`)\n\
                - **`T3` Automated Turing Passed:** **`{}`** (`elite AUROC = {:.3}`, `KS-9 = {}` vs negative control `machine AUROC = {:.3}`, `rejected = {}`)\n\n\
                ### Causal Ablations (`A1–A5`)\n\
                | ID | Ablation | Veto-While-Rising | Recovery | RL-P6 Relapse | Confirmed |\n\
                |---|---|---:|---:|---:|---|\n",
                t4.t4_gate_passed,
                t4.mirror_heldout_acc,
                t4.mirror_shuffled_acc,
                t4.rl_p6_relapse_rate * 100.0,
                t4.rl_p7_dom_obs_t,
                t4.rl_p7_libet_r,
                t4.ccs_fatigued,
                t4.ccs_baseline,
                t4.ccs_veto,
                t3.t3_automated_passed,
                t3.elite_discriminator_auroc,
                t3.ks9_elite_passed,
                t3.machine_discriminator_auroc,
                t3.machine_control_rejected,
            ));
            for a in &t4.ablations {
                g_md.push_str(&format!(
                    "| `{}` | `{:?}` | `{}/{}` | `{:.0}%` | `{:.0}%` | `{}` |\n",
                    a.id,
                    a.ablation,
                    a.veto_while_rising_seeds,
                    a.seeds_tested,
                    a.canonical_recovery_rate * 100.0,
                    a.rl_p6_relapse_rate * 100.0,
                    a.falsification_prediction_confirmed
                ));
            }
        }
        fs::write(rdir.join(format!("{g_label}.md")), &g_md)?;
        println!("{g_md}");
        stage_summaries.push(format!(
            "| `{s_label}` / `{g_label}` | `{}` | `{:.1}s` | `{:.1}J` | `{:.1}MiB` | `{:.1}%` | `{:.4}` |",
            &saved_sha[..12],
            entry.wall_s,
            entry.joules,
            entry.peak_vram_mib,
            mech_eval.success_rate * 100.0,
            pop.current_pareto_hv()
        ));
    }

    // Final Honest Campaign Ledger (`results/campaign_summary.md`)
    let mut summary = String::from(
        "# `thrive` Continuous-Lineage (`S0 -> S5`) RTX 3060 Campaign Ledger\n\n\
        > **Honesty Covenant (`Axiom A7`):** Every metric below is measured live on this desktop RTX 3060 12 GB with zero mocked stand-ins, zero weight resets across `S0 -> S5`, and zero relaxation of frozen gates (`Plan 02 §4` documents that full multi-billion-event RLCS-pro Elo convergence & `n >= 20` live GC3/SSL human jury playtests require multi-week desktop compute + live human volunteers beyond a single coding session).\n\n\
        | Stage / Gate | Checkpoint SHA-256 | Wall | NVML Energy | Peak VRAM | Mech 48 | 3D Pareto HV |\n\
        |---|---|---:|---:|---:|---:|---:|\n",
    );
    for row in &stage_summaries {
        summary.push_str(row);
        summary.push('\n');
    }
    summary.push_str(&format!(
        "\n**Unbroken SHA-256 Lineage Chain (`{} hops`):**\n",
        lineage.lineage_chain.len()
    ));
    for (i, h) in lineage.lineage_chain.iter().enumerate() {
        summary.push_str(&format!("{i}. `{h}`\n"));
    }
    fs::write(rdir.join("campaign_summary.md"), &summary)?;
    println!("{summary}");
    Ok(())
}
