//! `thrive-evo`: 3-Tier Hybrid GPU Evolutionary Framework (`Spec 04`, `Plan 02`):
//! - Stage `S0` Offline Boot ([`s0_boot`])
//! - Tier 1: Continuous-Time Event-Driven PPO (`CT-PPO`) + `RePPO` Soft-QD ([`trainer`])
//! - Tier 2: `EGGROLL` / `LOO-ROLL` Low-Rank GPU ES ([`trainer::run_eggroll_es_burst`])
//! - Tier 3: Fast/Slow `MO-MF-PBT` (`P = 16`, 3D Pareto hypervolume) + `PfspLeague` ([`genome`], [`league`])

pub mod genome;
pub mod gpu_boss;
pub mod gpu_obs_motor;
pub mod gpu_rollout;
pub mod league;
pub mod rewards;
pub mod s0_boot;
pub mod slater;
pub mod trainer;

pub use genome::{
    BehavioralDescriptor, Cohort, EvoGenome, FAST_COHORT_COUNT, MindFitness3D, POPULATION_SIZE,
    PbtReplacement, compute_reppo_repulsion, hypervolume_3d, hypervolume_contributions,
    pareto_front_indices, select_pbt_replacements,
};
pub use gpu_boss::{
    BossInferScratch, GpuCompetitor, GpuCorpusBoss, GpuCorpusBossPool, GpuMatchSeriesResult,
    MAX_RESIDENT_BOSSES, gpu_calibrate_activation_100_games, gpu_run_boss_series,
    gpu_run_competitor_series, wilson_ci_95,
};
pub use gpu_obs_motor::{
    GpuSampledActionStep, GpuVisionMotorBatch, upload_cpu_world_to_gpu_arena,
};
pub use gpu_rollout::{
    ArenaOpponentSlice, ExploiterStyle, GpuBrainEvalReport, GpuBrainOpponent, GpuG1AuditReport,
    GpuKinematicSummary, GpuPpoConfig, GpuPpoStepReport, GpuRlWorkspace, GpuRolloutBuffer,
    GpuRolloutOps, GpuS0Config, GpuS0Report, collect_team_car_indices, curriculum_mix_team_sizes,
    gpu_audit_g1_checkpoint, gpu_eggroll_es_burst, gpu_eval_brain_vs_opponent,
    gpu_run_s0_distillation,
};
pub use league::{LeagueEntry, OpponentBucket, PfspLeague};
pub use rewards::{
    PlantedTrapMode, RewardBreakdown, TransitionEvents, compute_step_reward,
    expected_goal_potential,
};
pub use s0_boot::{
    S0BootConfig, S0BootReport, S0Sample, build_world_model_target, encode_target_actor_17,
    eval_brain_vs_supersonic, harvest_s0_corpus_dataset, run_s0_offline_boot,
};
pub use slater::{RewardSet, SlaterWeights};
pub use trainer::{
    CtPpoUpdateReport, EpisodeRollout, EvoPopulation, MindMember, RHO_HABIT_DISCOUNT,
    RHO_SOVEREIGN_DISCOUNT, RolloutStep, ct_ppo_reppo_update, rollout_episode_with_brain,
    run_eggroll_es_burst,
};

#[cfg(test)]
mod tests {
    use super::*;
    use thrive_brain::{BrainOptimizer, EggrollConfig, GpuBrain, InferScratch, PrecisionMode};
    use thrive_choice::{IdentityPrior, Stage};
    use thrive_corpus::{BotDifficulty, SimBot};
    use thrive_cuda::CudaEnv;
    use thrive_kernels::KernelBank;
    use thrive_math::{BioPriors, SplitMix64};

    #[test]
    fn pareto_3d_hypervolume_and_reppo_soft_qd_invariants() {
        let mut rng = SplitMix64::new(42);
        let fitness: Vec<MindFitness3D> = (0..16)
            .map(|i| {
                if i < 4 {
                    // Clearly dominated weak minds
                    MindFitness3D {
                        elo: 950.0 + (i as f32) * 10.0,
                        human_likeness: 0.45,
                        sovereign_integrity: 0.45,
                    }
                } else {
                    MindFitness3D {
                        elo: 1150.0 + (i as f32) * 55.0,
                        human_likeness: (0.95 - ((i - 4) as f32) * 0.03).clamp(0.4, 0.99),
                        sovereign_integrity: if i % 3 == 0 { 0.92 } else { 0.65 },
                    }
                }
            })
            .collect();
        let front = pareto_front_indices(&fitness);
        assert!(!front.is_empty());
        let hv = hypervolume_3d(&fitness.iter().map(|f| f.normalized_point()).collect::<Vec<_>>());
        assert!(hv > 0.10, "3D hypervolume must be positive, got {hv}");

        let fast_ids: Vec<usize> = (0..8).collect();
        let stag = vec![0u32; 16];
        let reps = select_pbt_replacements(&fitness, &fast_ids, &stag, false, &mut rng);
        assert!(!reps.is_empty());
        for r in &reps {
            assert!(front.contains(&r.winner_idx));
            assert!(!front.contains(&r.loser_idx));
        }

        // RePPO repulsion is strictly higher for an outlier archetype than identical clones
        let identical = vec![BehavioralDescriptor::default(); 4];
        assert_eq!(compute_reppo_repulsion(&identical, 0, 0.2, 0.35), 0.0);
        let mut diverse = identical.clone();
        diverse[0].aerial_touch_fraction = 0.95;
        diverse[0].aggression_challenge_rate = 0.90;
        assert!(compute_reppo_repulsion(&diverse, 0, 0.2, 0.35) > 0.15);
    }

    #[test]
    fn live_gpu_s0_ctppo_reppo_eggroll_and_pbt_smoke() {
        let env = CudaEnv::new_required(0).expect("RTX 3060 CUDA");
        let kernels = KernelBank::new(&env).expect("KernelBank");
        let priors = BioPriors::load_default().unwrap_or_default();
        let (id_prior, vk) = IdentityPrior::default_signed_with_seed([0x42u8; 32]);

        let mut brain = GpuBrain::new_random(&env, &kernels, 0xE701, PrecisionMode::Bf16TensorCore)
            .expect("GpuBrain");
        let mut optim = BrainOptimizer::new(&env, brain.param_count(), 3e-4).unwrap();
        let mut pop = EvoPopulation::from_root_brain(&env, &brain, priors.clone(), Stage::Infancy, 99)
            .unwrap();
        assert_eq!(pop.members.len(), POPULATION_SIZE);

        // 1. S0 offline harvest & mini-boot on GPU
        let s0_cfg = S0BootConfig {
            harvest_episodes: 3,
            max_secs_per_episode: 6.0,
            team_size: 1,
            sample_interval_ticks: 10,
            epochs: 2,
            batch_size: 16,
            lr: 3e-4,
            k_passes: 2,
            eval_matches_vs_supersonic: 1,
            eval_match_secs: 6.0,
            seed: 7,
        };
        let samples = harvest_s0_corpus_dataset(&[], &s0_cfg).unwrap();
        assert!(samples.len() >= 30);
        let ckpt = std::env::temp_dir().join("thrive_evo_s0_smoke.thrv");
        let (s0_rep, _meta) = run_s0_offline_boot(
            &env,
            &kernels,
            &mut brain,
            &mut optim,
            &mut pop.members[0].mirror,
            &samples,
            &s0_cfg,
            &ckpt,
        )
        .unwrap();
        assert!(s0_rep.final_total_loss <= s0_rep.initial_total_loss + 0.2);
        let _ = std::fs::remove_file(&ckpt);

        // 2. Tier 1 Rollout + CT-PPO + RePPO GPU update
        let mut scratch = InferScratch::new(&env, 16).unwrap();
        let mut opp = SimBot::supersonic("supersonic", BotDifficulty::Supersonic);
        let m = &mut pop.members[0];
        let ep = rollout_episode_with_brain(
            &env,
            &kernels,
            &brain,
            &mut scratch,
            &mut opp,
            Stage::Childhood,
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
            true,
            PlantedTrapMode::None,
            5.0,
            true,
            123,
        )
        .unwrap();
        assert!(!ep.steps.is_empty());
        let ppo_rep = ct_ppo_reppo_update(
            &env,
            &kernels,
            &mut brain,
            &mut optim,
            &[ep],
            &pop.members[0].genome,
            0.05,
            2,
            1,
            16,
        )
        .unwrap();
        assert!(!ppo_rep.had_nonfinite);
        assert!(ppo_rep.steps_trained > 0);

        // 3. Tier 2 EGGROLL / LOO-ROLL GPU ES burst
        let es_rep = run_eggroll_es_burst(
            &env,
            &kernels,
            &mut brain,
            &mut scratch,
            EggrollConfig {
                num_perturb: 8,
                rank: 4,
                sigma: 0.02,
                alpha: 0.015,
                antithetic: true,
                use_loo: true,
            },
            777,
            3.0,
            2,
        )
        .unwrap();
        assert!(es_rep.weight_delta_l2.is_finite());

        // 4. Tier 3 MO-MF-PBT Fast cohort step with Shrink-Perturb
        for (i, mem) in pop.members.iter_mut().enumerate() {
            mem.fitness.elo = 1000.0 + (i as f32) * 30.0;
        }
        let pbt_reps = pop
            .step_mo_mf_pbt(&env, &kernels, &mut brain, Cohort::Fast, false, 888)
            .unwrap();
        assert!(!pbt_reps.is_empty());
        println!(
            "[thrive-evo] 3-tier GPU smoke PASSED | S0 loss={:.3}->{:.3} | CT-PPO steps={} gnorm={:.2} | EGGROLL dW={:.3e} | PBT reps={}",
            s0_rep.initial_total_loss,
            s0_rep.final_total_loss,
            ppo_rep.steps_trained,
            ppo_rep.grad_norm,
            es_rep.weight_delta_l2,
            pbt_reps.len()
        );
    }

    #[test]
    fn gpu_canonical_obs_ks5_parity_and_elite_vision_motor_benchmark() {
        use std::sync::Arc;
        use std::time::Instant;
        use thrive_brain::{BrainInputBatch, ENC_IN_DIM, N_TOKENS};
        use thrive_math::{Mat3, Vec3};
        use thrive_obs::{
            ObsContext, build_canonical_observation, invert_world_teams, mirror_world_x,
        };
        use thrive_sim::{ArenaRunMode, CarState, EventSimWorld, GpuArenaBatch, HitboxPreset, Team};

        let env = Arc::new(CudaEnv::new_required(0).expect("RTX 3060 CUDA"));
        let kernels = KernelBank::new(&env).expect("KernelBank");

        // 1. Build an asymmetric 2v2 world and its 4 exact symmetry quadrants
        let mut w_blue = EventSimWorld::new(300.0);
        w_blue.time = 42.5;
        w_blue.time_remaining = 257.5;
        w_blue.blue_score = 2;
        w_blue.orange_score = 1;
        w_blue.ball.pos = Vec3::new(980.0, 620.0, 410.0);
        w_blue.ball.vel = Vec3::new(-740.0, 1120.0, 290.0);
        w_blue.ball.ang_vel = Vec3::new(1.2, -1.9, 2.3);
        w_blue.arena.boost_pads[3].is_active = false;
        w_blue.arena.boost_pads[3].respawn_at = 48.0;
        w_blue.arena.boost_pads[16].is_active = false;
        w_blue.arena.boost_pads[16].respawn_at = 44.5;

        let mut c1 = CarState::new(1, Team::Blue, HitboxPreset::Octane);
        c1.pos = Vec3::new(-640.0, -1200.0, 220.0);
        c1.vel = Vec3::new(680.0, 950.0, 140.0);
        c1.rot = (Mat3::from_yaw(0.55) * Mat3::from_axis_angle(Vec3::X, 0.25)).orthonormalize();
        c1.ang_vel = Vec3::new(0.4, -0.7, 1.1);
        c1.boost = 58.0;
        c1.on_ground = false;

        let mut c2 = CarState::new(2, Team::Blue, HitboxPreset::Octane);
        c2.pos = Vec3::new(1100.0, -2100.0, 17.01);
        c2.vel = Vec3::new(-320.0, 810.0, 0.0);
        c2.rot = Mat3::from_yaw(1.1);
        c2.boost = 82.0;
        c2.on_ground = true;

        let mut c3 = CarState::new(3, Team::Orange, HitboxPreset::Octane);
        c3.pos = Vec3::new(820.0, 1650.0, 17.01);
        c3.vel = Vec3::new(-510.0, -880.0, 0.0);
        c3.rot = Mat3::from_yaw(-1.45);
        c3.boost = 44.0;
        c3.on_ground = true;

        let mut c4 = CarState::new(4, Team::Orange, HitboxPreset::Octane);
        c4.pos = Vec3::new(-1450.0, 2300.0, 120.0);
        c4.vel = Vec3::new(410.0, -640.0, 85.0);
        c4.rot = Mat3::from_yaw(-2.2);
        c4.boost = 19.0;
        c4.on_ground = false;

        w_blue.cars = vec![c1, c2, c3, c4];
        w_blue.ball.last_touch_car = Some(1);
        w_blue.ball.last_touch_team = Some(Team::Blue);

        let w_orange = invert_world_teams(&w_blue);
        let w_blue_mir = mirror_world_x(&w_blue);
        let w_orange_mir = mirror_world_x(&w_orange);

        let worlds = [&w_blue, &w_orange, &w_blue_mir, &w_orange_mir];
        let mut arenas = GpuArenaBatch::new(
            env.clone(),
            &[2, 2, 2, 2],
            &[ArenaRunMode::ParityFixed; 4],
            300.0,
            0.0,
            1234,
        )
        .unwrap();
        for (i, w) in worlds.iter().enumerate() {
            upload_cpu_world_to_gpu_arena(&mut arenas, i, w).unwrap();
        }

        // Omniscient mode for exact CPU-vs-GPU canonical obs parity
        let mut vm = GpuVisionMotorBatch::new(env.clone(), &arenas, false, 777).unwrap();
        // Ego car is Blue slot 0 in arenas 0 & 2, and Orange slot 3 in arenas 1 & 3 (inverted world!)
        let agent_cidx: Vec<i32> = vec![0 * 6 + 0, 1 * 6 + 3, 2 * 6 + 0, 3 * 6 + 3];
        let d_cidx = env.stream.clone_htod(&agent_cidx).unwrap();
        let mut brain_in = BrainInputBatch::alloc_empty(&env, 4).unwrap();
        let mut d_mir = env.alloc_u32(4).unwrap();

        let dt_e = 1.0 / 30.0;
        vm.update_vision_and_build_obs(&arenas, &d_cidx, 4, dt_e, 3, &mut brain_in, &mut d_mir)
            .unwrap();
        env.sync().unwrap();

        let gpu_x = env.stream.clone_dtoh(&brain_in.x_in).unwrap();
        let gpu_mask = env.stream.clone_dtoh(&brain_in.valid_mask).unwrap();
        let gpu_mir = env.stream.clone_dtoh(&d_mir).unwrap();

        let mut worst_cpu_gpu = 0.0_f32;
        let mut worst_slot = (0usize, 0usize, 0usize);
        for (bi, w) in worlds.iter().enumerate() {
            let ctx = ObsContext {
                homeostatic_drives: thrive_obs::perceived_homeostatic_drives(w, 1, None),
                ..ObsContext::default()
            };
            let cpu_obs = build_canonical_observation(w, 1, None, &ctx);
            assert_eq!(gpu_mir[bi] != 0, cpu_obs.mirror_x, "mirror_x mismatch at {bi}");
            for tok in 0..N_TOKENS {
                let gm = gpu_mask[bi * N_TOKENS + tok];
                let cm = if cpu_obs.valid_mask[tok] > 0.5 { 1u32 } else { 0u32 };
                assert_eq!(gm, cm, "valid_mask mismatch at bi={bi} tok={tok}");
                let base = (bi * N_TOKENS + tok) * ENC_IN_DIM;
                for f in 0..60 {
                    let d = (gpu_x[base + f] - cpu_obs.tokens[tok][f]).abs();
                    if d > worst_cpu_gpu {
                        worst_cpu_gpu = d;
                        worst_slot = (bi, tok, f);
                    }
                }
                for f in 0..8 {
                    let d = (gpu_x[base + 60 + f] - cpu_obs.fourier_ages[tok][f]).abs();
                    if d > worst_cpu_gpu {
                        worst_cpu_gpu = d;
                        worst_slot = (bi, tok, 60 + f);
                    }
                }
            }
        }
        // Also check 4-way KS-5 GPU self-symmetry
        let mut worst_ks5 = 0.0_f32;
        for bi in 1..4 {
            for k in 0..(N_TOKENS * ENC_IN_DIM) {
                let d = (gpu_x[k] - gpu_x[bi * N_TOKENS * ENC_IN_DIM + k]).abs();
                worst_ks5 = worst_ks5.max(d);
            }
        }
        println!(
            "[GPU-Obs Parity] max_cpu_gpu_diff={worst_cpu_gpu:.3e} (at {worst_slot:?}) | 4-way KS-5 GPU max_diff={worst_ks5:.3e}"
        );
        assert!(
            worst_cpu_gpu < 5e-4,
            "GPU canonical obs diverged from CPU reference: max_diff={worst_cpu_gpu:.4e} at {worst_slot:?}"
        );
        assert!(
            worst_ks5 < 1e-4,
            "GPU 4-way KS-5 symmetry violated: max_diff={worst_ks5:.4e}"
        );

        // 2. End-to-end Profile::elite() 512-arena 2v2 GPU pipeline benchmark (1,024 Blue agents!)
        let n_arenas = 512usize;
        let mut sim = GpuArenaBatch::new_curriculum_mix(env.clone(), n_arenas, 30.0, 2026).unwrap();
        let mut vm_elite = GpuVisionMotorBatch::new(env.clone(), &sim, true, 2026).unwrap();
        let mut ctrl_mask = vec![0u32; n_arenas * 6];
        let mut blue_agents = Vec::new();
        let ts_host = env.stream.clone_dtoh(&sim.arena_team_sizes).unwrap();
        for a in 0..n_arenas {
            for s in 0..(ts_host[a] as usize) {
                let cidx = (a * 6 + s) as i32;
                blue_agents.push(cidx);
                ctrl_mask[cidx as usize] = 1;
            }
        }
        vm_elite.set_controlled_mask(&ctrl_mask).unwrap();
        let n_agents = blue_agents.len();
        let d_agents = env.stream.clone_htod(&blue_agents).unwrap();
        let mut b_in = BrainInputBatch::alloc_empty(&env, n_agents).unwrap();
        let mut b_mir = env.alloc_u32(n_agents).unwrap();
        let mut act_step = GpuSampledActionStep::new(&env, n_agents).unwrap();
        let brain = GpuBrain::new_random(&env, &kernels, 2026, PrecisionMode::Bf16TensorCore).unwrap();
        let mut scratch = InferScratch::new(&env, n_agents).unwrap();

        // Warmup
        vm_elite.push_delay_ring(&sim).unwrap();
        vm_elite
            .update_vision_and_build_obs(&sim, &d_agents, n_agents, 1.0 / 15.0, 3, &mut b_in, &mut b_mir)
            .unwrap();
        brain.forward_infer(&env, &kernels, &b_in, 1, &mut scratch).unwrap();
        vm_elite
            .sample_actor_to_motor(
                &sim,
                &d_agents,
                n_agents,
                &scratch.actor_g_out,
                &b_mir,
                true,
                false,
                Some(&mut act_step),
            )
            .unwrap();
        env.sync().unwrap();

        // Verify CAPS fix: cont_mean_u01 must strictly lie in (0, 1)!
        let means = env.stream.clone_dtoh(&act_step.cont_mean_u01).unwrap();
        for &m in &means {
            assert!(m > 0.0 && m < 1.0, "cont_mean_u01 must lie in (0,1), got {m}");
        }

        // Benchmark 30 full 15 Hz steps (each step = obs+vision + GpuBrain BF16 K=1 + sample + 8 motor+physics ticks!)
        let t0 = Instant::now();
        let n_steps = 30usize;
        for _ in 0..n_steps {
            vm_elite
                .update_vision_and_build_obs(&sim, &d_agents, n_agents, 8.0 / 120.0, 3, &mut b_in, &mut b_mir)
                .unwrap();
            brain.forward_infer(&env, &kernels, &b_in, 1, &mut scratch).unwrap();
            env.stream
                .memcpy_dtod(&scratch.z_t, &mut b_in.z_prev)
                .unwrap();
            vm_elite
                .sample_actor_to_motor(
                    &sim,
                    &d_agents,
                    n_agents,
                    &scratch.actor_g_out,
                    &b_mir,
                    true,
                    false,
                    Some(&mut act_step),
                )
                .unwrap();
            for tick in 0..8 {
                vm_elite.step_motor_tick(&mut sim).unwrap();
                sim.step_ticks(1).unwrap();
                if tick % 2 == 1 {
                    vm_elite.push_delay_ring(&sim).unwrap();
                }
            }
        }
        env.sync().unwrap();
        let wall = t0.elapsed().as_secs_f64();
        let neural_ev_s = (n_steps * n_agents) as f64 / wall;
        let phys_ticks_s = (n_steps * n_agents * 8) as f64 / wall;
        let vram_mib = (sim.vram_allocated_bytes + vm_elite.vram_allocated_bytes) as f64 / (1024.0 * 1024.0);
        println!(
            "[GPU E2E Pipeline] arenas={n_arenas} agents={n_agents} K=1 (15Hz/8t): {neural_ev_s:.0} neural agent-ev/s | {phys_ticks_s:.0} phys car-ticks/s | sim+vm VRAM={vram_mib:.2} MiB"
        );
    }

    #[test]
    fn gpu_corpus_boss_pool_parity_vram_cap_and_speed() {
        use std::path::Path;
        use std::sync::Arc;
        use std::time::Instant;
        use thrive_corpus::{
            ActionMode, ActivationKind, LegacyObsState, discover_corpus,
            load_requv7_sanitized_apex,
        };
        use thrive_math::{Mat3, Vec3};
        use thrive_sim::{ArenaRunMode, CarState, EventSimWorld, GpuArenaBatch, HitboxPreset, Team};

        let env = Arc::new(CudaEnv::new_required(0).expect("CUDA device"));
        let root_buf = std::env::var("THRIVE_CORPUS_ROOT")
            .map(std::path::PathBuf::from)
            .unwrap_or_else(|_| Path::new(env!("CARGO_MANIFEST_DIR")).join("../../.."));
        let root = root_buf.as_path();
        let disc = discover_corpus(root).expect("discover corpus");
        if disc.clean_bots.is_empty() || !root.join("RequV7/POLICY.lt").is_file() {
            eprintln!(
                "[GPU Boss Pool] Skipping external corpus boss parity check (no corpus under {})",
                root.display()
            );
            return;
        }

        // Build asymmetric 2v2 test world
        let mut world = EventSimWorld::new(300.0);
        world.time = 24.5;
        world.ball.pos = Vec3::new(720.0, -450.0, 320.0);
        world.ball.vel = Vec3::new(-540.0, 910.0, 180.0);
        world.ball.ang_vel = Vec3::new(0.8, -1.2, 1.5);
        world.arena.boost_pads[3].is_active = false;
        world.arena.boost_pads[3].respawn_at = 30.0;
        let mut c1 = CarState::new(1, Team::Blue, HitboxPreset::Octane);
        c1.pos = Vec3::new(-520.0, -1400.0, 17.01);
        c1.vel = Vec3::new(420.0, 880.0, 0.0);
        c1.rot = Mat3::from_yaw(0.85);
        c1.boost = 64.0;
        let mut c2 = CarState::new(2, Team::Blue, HitboxPreset::Octane);
        c2.pos = Vec3::new(1250.0, -2400.0, 17.01);
        c2.vel = Vec3::new(-210.0, 620.0, 0.0);
        c2.rot = Mat3::from_yaw(1.3);
        c2.boost = 80.0;
        let mut c3 = CarState::new(3, Team::Orange, HitboxPreset::Octane);
        c3.pos = Vec3::new(840.0, 1520.0, 17.01);
        c3.vel = Vec3::new(-480.0, -760.0, 0.0);
        c3.rot = Mat3::from_yaw(-1.25);
        c3.boost = 41.0;
        let mut c4 = CarState::new(4, Team::Orange, HitboxPreset::Octane);
        c4.pos = Vec3::new(-1100.0, 2600.0, 140.0);
        c4.vel = Vec3::new(310.0, -520.0, 70.0);
        c4.rot = Mat3::from_yaw(-2.1);
        c4.on_ground = false;
        c4.boost = 29.0;
        world.cars = vec![c1, c2, c3, c4];
        world.ball.last_touch_car = Some(1);
        world.ball.last_touch_team = Some(Team::Blue);

        let mut arenas = GpuArenaBatch::new(
            env.clone(),
            &[2],
            &[ArenaRunMode::ParityFixed],
            300.0,
            0.0,
            42,
        )
        .unwrap();
        upload_cpu_world_to_gpu_arena(&mut arenas, 0, &world).unwrap();

        let mut pool = GpuCorpusBossPool::new(env.clone(), 1, 8).unwrap();
        let d_cidx = env.stream.clone_htod(&[0i32, 3i32]).unwrap(); // Blue 0 + Orange 3

        let load_by_id = |id: &str| {
            let spec = disc.clean_bots.iter().find(|s| s.id == id).unwrap();
            let mut m = spec.load().unwrap();
            m.set_activation(ActivationKind::LEAKY_DEFAULT);
            m
        };

        let mut test_models: Vec<(&str, thrive_corpus::CorpusModel)> = vec![
            (
                "requv7-apex",
                load_requv7_sanitized_apex(root, ActivationKind::LEAKY_DEFAULT).unwrap(),
            ),
            ("glaze-2s-147b", load_by_id("glaze-2s-147b")),
            ("mechanoid-latest", load_by_id("mechanoid-latest")),
            ("requiem-v6-kx", load_by_id("requiem-v6-kx")),
            ("nyx-399", load_by_id("nyx-399")),
            ("kairo-pp", load_by_id("kairo-pp")),
            ("wolvot-31", load_by_id("wolvot-31")),
            ("nyxcontinuos-test", load_by_id("nyxcontinuos-test")),
        ];

        // Verify top-4 simultaneously resident VRAM <= 165 MiB!
        for (id, m) in &test_models[0..4] {
            pool.load_or_get_boss(id, m).unwrap();
        }
        let top4_mib = pool.resident_vram_bytes() as f64 / (1024.0 * 1024.0);
        println!(
            "[GPU Boss Pool] Top-4 resident ({} bosses): {:.2} MiB VRAM",
            pool.resident_count(),
            top4_mib
        );
        assert_eq!(pool.resident_count(), 4);
        assert!(top4_mib <= 165.0, "Top-4 resident bosses exceeded 165 MiB: {top4_mib:.2}");

        // Verify exact GPU-vs-CPU obs & action parity across ALL 8 representative bosses (all 6 obs kinds + attention)!
        for (id, model) in &mut test_models {
            pool.load_or_get_boss(id, model).unwrap();
            pool.reset_all_state(&arenas).unwrap();
            pool.act_boss_on_cars(id, &mut arenas, &d_cidx, 2, ActionMode::DiscreteArgmax, None)
                .unwrap();
            env.sync().unwrap();

            let gpu_obs = env.stream.clone_dtoh(&pool.scratch.obs_f32).unwrap();
            let gpu_out = env.stream.clone_dtoh(&pool.scratch.out_f32).unwrap();
            let gpu_ctrl = env.stream.clone_dtoh(&arenas.car_controls).unwrap();

            for (bi, (car_id, slot)) in [(1u32, 0usize), (3u32, 3usize)].iter().enumerate() {
                let mut st = LegacyObsState::default();
                let cpu_obs = thrive_corpus::build_legacy_obs(model.obs_kind, &world, *car_id, [0.0; 8], &mut st);
                let mut max_obs_d = 0.0_f32;
                for i in 0..model.obs_dim {
                    max_obs_d = max_obs_d.max((gpu_obs[bi * model.obs_dim + i] - cpu_obs[i]).abs());
                }
                let cpu_raw = model.infer_raw(&cpu_obs);
                let out_dim = model.head_out_dim();
                let mut max_logit_d = 0.0_f32;
                for i in 0..out_dim {
                    max_logit_d = max_logit_d.max((gpu_out[bi * out_dim + i] - cpu_raw[i]).abs());
                }
                let cpu_dec = model.decode_output(cpu_raw, ActionMode::DiscreteArgmax, false);
                let g_c = &gpu_ctrl[slot * 8..(slot + 1) * 8];
                let ctrl_d = (g_c[0] - cpu_dec.controls.throttle).abs()
                    .max((g_c[1] - cpu_dec.controls.steer).abs())
                    .max((g_c[2] - cpu_dec.controls.pitch).abs())
                    .max((g_c[3] - cpu_dec.controls.yaw).abs())
                    .max((g_c[4] - cpu_dec.controls.roll).abs())
                    .max((g_c[5] - if cpu_dec.controls.jump { 1.0 } else { 0.0 }).abs())
                    .max((g_c[6] - if cpu_dec.controls.boost { 1.0 } else { 0.0 }).abs())
                    .max((g_c[7] - if cpu_dec.controls.handbrake { 1.0 } else { 0.0 }).abs());
                println!(
                    "  [Boss Parity] {:<18} car={} obs_dim={} max_obs_d={:.2e} max_logit_d={:.3e} ctrl_d={:.3e}",
                    id, car_id, model.obs_dim, max_obs_d, max_logit_d, ctrl_d
                );
                assert!(max_obs_d < 1e-4, "{id} obs diff={max_obs_d}");
                assert!(max_logit_d < 0.25, "{id} BF16 logit diff={max_logit_d}");
                assert!(ctrl_d < 0.05, "{id} decoded control diff={ctrl_d}");
            }
        }

        // Quick throughput check: 64 parallel 2v2 arenas of requv7-apex vs glaze-2s-147b!
        let t0 = Instant::now();
        let req = &test_models[0].1;
        let glz = &test_models[1].1;
        let res = gpu_run_boss_series(
            env.clone(),
            "requv7-apex",
            req,
            8,
            "glaze-2s-147b",
            glz,
            8,
            16,
            2,
            60.0,
            2026,
        )
        .unwrap();
        println!(
            "[GPU Boss Match Bench] 16x60s 2v2 requv7-apex vs glaze-2s-147b in {:.2}s | W-L-D={}-{}-{} goals={}-{} ({:.1}s wall)",
            res.wall_secs,
            res.a_wins,
            res.b_wins,
            res.draws,
            res.a_goals,
            res.b_goals,
            t0.elapsed().as_secs_f64()
        );
    }

    #[test]
    fn gpu_rollout_ppo_eggroll_and_merged_lora_smoke_bench() {
        use std::sync::Arc;
        use std::time::Instant;
        use thrive_brain::MergedLoopWeights;
        use thrive_corpus::discover_corpus;

        let env = Arc::new(CudaEnv::new_required(0).expect("RTX 3060 CUDA"));
        let kernels = KernelBank::new(&env).expect("KernelBank");
        let mut brain = GpuBrain::new_random(&env, &kernels, 0xCAFE_86, PrecisionMode::Bf16TensorCore).unwrap();
        let mut optim = BrainOptimizer::new(&env, brain.param_count(), 2e-4).unwrap();
        let priors = BioPriors::load_default().unwrap_or_default();
        let genome = EvoGenome::seeded_from_bio_priors(&priors, Stage::Childhood, 42);
        let mut rng = SplitMix64::new(0x1234_5678);

        // 1. Verify MergedLoopWeights matches unmerged forward_infer tightly!
        let mut merged = MergedLoopWeights::new(&env).unwrap();
        merged.refresh_from_brain(&env, &kernels, &brain, 4).unwrap();
        let test_in = thrive_brain::BrainInputBatch::alloc_empty(&env, 16).unwrap();
        let mut sc1 = InferScratch::new(&env, 16).unwrap();
        let mut sc2 = InferScratch::new(&env, 16).unwrap();
        brain.forward_infer(&env, &kernels, &test_in, 3, &mut sc1).unwrap();
        brain.forward_infer_merged(&env, &kernels, &merged, &test_in, 3, true, &mut sc2).unwrap();
        let g1 = env.stream.clone_dtoh(&sc1.actor_g_out).unwrap();
        let g2 = env.stream.clone_dtoh(&sc2.actor_g_out).unwrap();
        let max_ml_diff = g1.iter().zip(g2.iter()).map(|(a, b)| (a - b).abs()).fold(0.0_f32, f32::max);
        println!("[MergedLoopWeights Parity] max actor_g diff = {max_ml_diff:.3e}");
        assert!(max_ml_diff < 5e-2, "MergedLoopWeights diverged: {max_ml_diff}");

        // 2. Full GPU-resident rollout + CT-PPO + RePPO + World Model on 256 mixed 70/20/10 arenas
        let mut ws = GpuRlWorkspace::new(env.clone(), 256, None, 16, 128, 45.0, true, 42).unwrap();
        let corpus_root = std::env::var("THRIVE_CORPUS_ROOT")
            .map(std::path::PathBuf::from)
            .unwrap_or_else(|_| std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../.."));
        let specs = discover_corpus(&corpus_root)
            .map(|d| d.clean_bots)
            .unwrap_or_default();
        let boss_model = specs
            .iter()
            .find(|s| s.id == "kairo-pp")
            .and_then(|s| s.load_with_activation(thrive_corpus::ActivationKind::LEAKY_DEFAULT).ok());

        let slices = if let Some(ref bm) = boss_model {
            vec![
                ArenaOpponentSlice {
                    arena_start: 0,
                    arena_end: 128,
                    opponent: GpuBrainOpponent::LiveSelfPlay { k_passes: 1 },
                },
                ArenaOpponentSlice {
                    arena_start: 128,
                    arena_end: 256,
                    opponent: GpuBrainOpponent::CorpusBoss {
                        id: "kairo-pp".into(),
                        model: bm,
                        mode: thrive_corpus::ActionMode::DiscreteArgmax,
                    },
                },
            ]
        } else {
            vec![ArenaOpponentSlice {
                arena_start: 0,
                arena_end: 256,
                opponent: GpuBrainOpponent::SupersonicTactical,
            }]
        };
        let cfg = GpuPpoConfig {
            n_arenas: 256,
            rollout_steps: 16,
            minibatch_size: 128,
            ppo_epochs: 1,
            k_rollout: 1,
            k_train: 2,
            ..Default::default()
        };
        let rep = ws.collect_and_update(&kernels, &mut brain, &mut optim, &genome, &slices, None, &cfg, &mut rng).unwrap();
        println!(
            "[GPU CT-PPO Smoke] trans={} roll={:.2}s ({:.0} neural-ev/s, {:.0} phys-ticks/s) upd={:.2}s h_loss={:.4} g_loss={:.4} cr={:.4} wm={:.4} vram={:.0} MiB",
            rep.transitions,
            rep.rollout_secs,
            rep.rollout_events_per_sec,
            rep.rollout_events_per_sec * 8.0,
            rep.update_secs,
            rep.habit_loss,
            rep.sovereign_loss,
            rep.critic_loss,
            rep.wm_loss,
            rep.vram_mib
        );
        assert!(!rep.had_nonfinite);
        assert!(rep.vram_mib < 7500.0, "VRAM {} exceeded 7.5 GiB cap!", rep.vram_mib);

        // 3. Parallel GPU EGGROLL / LOO-ROLL ES burst across 32 arenas (16 perturbations x 2 arenas)
        let t_es = Instant::now();
        let es_rep = gpu_eggroll_es_burst(
            env.clone(),
            &kernels,
            &mut brain,
            &GpuBrainOpponent::SupersonicTactical,
            EggrollConfig {
                num_perturb: 16,
                rank: 4,
                sigma: 0.02,
                alpha: 0.01,
                antithetic: true,
                use_loo: true,
            },
            2,
            10.0,
            8,
            1,
            true,
            777,
        )
        .unwrap();
        println!(
            "[GPU EGGROLL Smoke] M=16x2 arenas in {:.2}s | mean_fit={:.3} delta_l2={:.4}",
            t_es.elapsed().as_secs_f64(),
            es_rep.mean_fitness,
            es_rep.weight_delta_l2
        );
        assert!(es_rep.weight_delta_l2.is_finite());
    }
}
