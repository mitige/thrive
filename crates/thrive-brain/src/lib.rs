//! `thrive-brain`: Compact `6.21M`-parameter (`12.41 MiB` BF16) Event-Driven Entity-Set Looped
//! Transformer + `CfC` + Cerebellar Forward World Model + Dual Actors/Critics (`Spec 02`).

pub mod checkpoint;
pub mod es;
pub mod model;
pub mod ops;
pub mod params;

pub use checkpoint::{
    CHECKPOINT_MAGIC, CheckpointRing, LineageMetadata, MAX_CHECKPOINT_DISK_BYTES,
    load_bf16_checkpoint, save_bf16_checkpoint,
};
pub use es::{
    EggrollConfig, EggrollStepReport, eggroll_perturbed_actor_eval, layer_es_seed,
    loo_roll_update_matrices,
};
pub use model::{
    BlockCache, BrainForwardTrace, BrainHeadGradients, BrainInputBatch, DecodedAction, GpuBrain,
    HeadsOnlyTrace, InferScratch, LoopControl, LoopPassCache, MergedLoopWeights, MlpCache,
    PrecisionMode, FfnF16Mode, TrainScratch, WorldModelTrace, coda_absorbed_default,
    coda_cross_attention_default, ffn_f16_default,
    decode_actor_output, sample_distributed_k,
};
pub use ops::BrainOps;
pub use params::{
    ACTOR_BIN, ACTOR_CONT, ACTOR_OUT, BrainLayout, BrainOptimizer, BrainParams, CFC_TAU_MIN,
    CRITIC_BINS, CRITIC_SIGMA, CRITIC_V_MAX, CRITIC_V_MIN, D_FF, D_H, D_KV, D_MODEL, ENC_IN_DIM,
    H_EGO_DIM, H_KV, H_Q, K_MAX, LORA_RANK, MlpHeadLayout, N_TOKENS, ParamSlice,
    PassLayerLoraLayout, RMS_EPS, ResetOptimizerToken, TransformerBlockLayout, VETO_HIDDEN,
    VETO_OUT, WeightSnapshot, WORLD_AUX_DIM, WORLD_IN_DIM, WORLD_PRED_DIM, init_host_weights,
};

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Instant;
    use thrive_cuda::CudaEnv;
    use thrive_kernels::KernelBank;
    use thrive_math::{Mat3, SplitMix64, Vec3};
    use thrive_obs::{
        ObsContext, WorkingMemorySlot, build_canonical_observation, invert_world_teams,
        mirror_world_x,
    };
    use thrive_sim::{CarState, EventSimWorld, HitboxPreset, Team};

    fn make_test_world() -> EventSimWorld {
        let mut w = EventSimWorld::new(300.0);
        w.time = 37.5;
        w.ball.pos = Vec3::new(980.0, 620.0, 410.0);
        w.ball.vel = Vec3::new(-740.0, 1120.0, 290.0);
        w.ball.ang_vel = Vec3::new(1.2, -1.9, 2.3);
        let r1 = (Mat3::from_yaw(0.55) * Mat3::from_axis_angle(Vec3::X, 0.25)).orthonormalize();
        let r2 = Mat3::from_yaw(-1.45);
        let mut c1 = CarState::new(1, Team::Blue, HitboxPreset::Octane);
        c1.pos = Vec3::new(-640.0, -1200.0, 220.0);
        c1.rot = r1;
        c1.vel = Vec3::new(680.0, 950.0, 140.0);
        c1.boost = 58.0;
        let mut c2 = CarState::new(2, Team::Orange, HitboxPreset::Octane);
        c2.pos = Vec3::new(820.0, 1650.0, 17.01);
        c2.rot = r2;
        c2.vel = Vec3::new(-510.0, -880.0, 0.0);
        c2.boost = 44.0;
        w.cars = vec![c1, c2];
        w
    }

    #[test]
    fn param_count_matches_6_21m_bf16_budget() {
        let layout = BrainLayout::build();
        let m = layout.total_params as f64 / 1e6;
        let mib = layout.bf16_mib();
        println!(
            "[R12] thrive-brain params = {} ({:.3}M) | BF16 size = {:.2} MiB | 16 minds = {:.2} MiB",
            layout.total_params,
            m,
            mib,
            mib * 16.0
        );
        assert!(
            (6_100_000..=6_350_000).contains(&layout.total_params),
            "expected ~6.21M params, got {}",
            layout.total_params
        );
        assert!(mib < 13.0, "BF16 footprint exceeded 13 MiB: {mib:.2}");
    }

    #[test]
    fn ks5_gpu_brain_post_inversion_x_mirror_equivariance() {
        let env = CudaEnv::new_required(0).expect("CUDA RTX 3060 required");
        let kernels = KernelBank::new(&env).expect("KernelBank");
        let brain = GpuBrain::new_random(&env, &kernels, 0xC0DE_55, PrecisionMode::F32Strict)
            .expect("GpuBrain");

        let w_blue = make_test_world();
        let w_orange = invert_world_teams(&w_blue);
        let w_blue_mir = mirror_world_x(&w_blue);
        let w_orange_mir = mirror_world_x(&w_orange);

        let mut ctx_orig = ObsContext::default();
        ctx_orig.prev_motor_spline = [0.8, 0.35, -0.2, 0.5, -0.4, 1.0, 0.0, 0.0, 0.3, 0.1, 0.0];
        ctx_orig.camera_triplet = [0.9, 0.4, 0.0];
        ctx_orig.working_memory[0] = WorkingMemorySlot {
            valid: true,
            is_intention_cue: false,
            age_secs: 0.2,
            confidence: 0.9,
            features: [0.25; 48],
        };
        let mut ctx_mir = ctx_orig.clone();
        ctx_mir.prev_motor_spline[1] = -ctx_orig.prev_motor_spline[1];
        ctx_mir.prev_motor_spline[3] = -ctx_orig.prev_motor_spline[3];
        ctx_mir.prev_motor_spline[4] = -ctx_orig.prev_motor_spline[4];
        ctx_mir.camera_triplet[1] = -ctx_orig.camera_triplet[1];

        let obs = vec![
            build_canonical_observation(&w_blue, 1, None, &ctx_orig),
            build_canonical_observation(&w_orange, 1, None, &ctx_orig),
            build_canonical_observation(&w_blue_mir, 1, None, &ctx_mir),
            build_canonical_observation(&w_orange_mir, 1, None, &ctx_mir),
        ];
        let z_prev = vec![0.0_f32; 4 * D_MODEL];
        let dt_e = [0.05_f32; 4];
        let batch = BrainInputBatch::from_observations(&env, &obs, &z_prev, &dt_e).unwrap();
        let trace = brain.forward(&env, &kernels, &batch, LoopControl::fixed(3)).unwrap();
        let ah = env.stream.clone_dtoh(&trace.actor_h_out).unwrap();
        let ag = env.stream.clone_dtoh(&trace.actor_g_out).unwrap();

        let mut max_diff = 0.0_f32;
        for sample in 1..4 {
            for j in 0..ACTOR_OUT {
                max_diff = max_diff.max((ah[j] - ah[sample * ACTOR_OUT + j]).abs());
                max_diff = max_diff.max((ag[j] - ag[sample * ACTOR_OUT + j]).abs());
            }
        }
        println!("[KS-5][thrive-brain] 4-way Blue/Orange/Mirror max logit diff = {max_diff:.3e}");
        assert!(max_diff < 1e-6, "KS-5 logit symmetry violated: max_diff={max_diff}");

        // Verify decoded actions unmirror equivariantly
        let mut rng = SplitMix64::new(1);
        let d_b = decode_actor_output(&ag[0..ACTOR_OUT], obs[0].mirror_x, None, false, &mut rng);
        let d_bm = decode_actor_output(
            &ag[2 * ACTOR_OUT..3 * ACTOR_OUT],
            obs[2].mirror_x,
            None,
            false,
            &mut rng,
        );
        assert!((d_b.intent.throttle - d_bm.intent.throttle).abs() < 1e-6);
        assert!((d_b.intent.steer + d_bm.intent.steer).abs() < 1e-6);
        assert!((d_b.intent.yaw + d_bm.intent.yaw).abs() < 1e-6);
        assert!((d_b.intent.roll + d_bm.intent.roll).abs() < 1e-6);
        assert!((d_b.intent.swivel_x + d_bm.intent.swivel_x).abs() < 1e-6);
    }

    #[test]
    fn ks4_full_bptt_finite_difference_gradcheck() {
        let env = CudaEnv::new_required(0).expect("CUDA RTX 3060 required");
        let kernels = KernelBank::new(&env).expect("KernelBank");
        let mut brain = GpuBrain::new_random(&env, &kernels, 0xFD42, PrecisionMode::F32Strict)
            .expect("GpuBrain");

        // Non-zero LoRA B & Inkling read gates so EVERY branch has active non-trivial gradients!
        let mut w_host = brain.params.download_f32(&env).unwrap();
        let layout = brain.params.layout.clone();
        let mut rng = SplitMix64::new(0x9999);
        for k in 0..3 {
            for idx in layout.inkling_g1[k].range() {
                w_host[idx] = rng.next_normal_f32() * 0.15;
            }
            for idx in layout.inkling_g2[k].range() {
                w_host[idx] = rng.next_normal_f32() * 0.15;
            }
            for layer in 0..2 {
                let l = &layout.lora[k][layer];
                for s in [l.q_a, l.k_a, l.v_a, l.o_a, l.q_b, l.k_b, l.v_b, l.o_b] {
                    for idx in s.range() {
                        w_host[idx] = rng.next_normal_f32() * 0.25;
                    }
                }
            }
        }
        env.stream.memcpy_htod(&w_host, &mut brain.params.w_f32).unwrap();
        brain.params.sync_bf16_from_f32(&env, &kernels).unwrap();

        let world = make_test_world();
        let o0 = build_canonical_observation(&world, 1, None, &ObsContext::default());
        let o1 = build_canonical_observation(&world, 2, None, &ObsContext::default());
        let z_prev: Vec<f32> = (0..2 * D_MODEL).map(|_| rng.next_normal_f32() * 0.2).collect();
        let dt_e = [0.035_f32, 0.28_f32];
        let batch = BrainInputBatch::from_observations(&env, &[o0, o1], &z_prev, &dt_e).unwrap();

        // Random probe weights for scalar objective L = <u_h, actor_h> + <u_g, actor_g> + <u_cp, cp> + <u_cc, cc> + <u_wm, wm>
        let u_h: Vec<f32> = (0..2 * ACTOR_OUT).map(|_| rng.next_normal_f32() * 0.3).collect();
        let u_g: Vec<f32> = (0..2 * ACTOR_OUT).map(|_| rng.next_normal_f32() * 0.3).collect();
        let u_cp: Vec<f32> = (0..2 * CRITIC_BINS).map(|_| rng.next_normal_f32() * 0.2).collect();
        let u_cc: Vec<f32> = (0..2 * CRITIC_BINS).map(|_| rng.next_normal_f32() * 0.2).collect();
        let u_wm: Vec<f32> = (0..2 * WORLD_PRED_DIM).map(|_| rng.next_normal_f32() * 0.3).collect();
        let act_dt: Vec<f32> = (0..2 * WORLD_AUX_DIM).map(|_| rng.next_normal_f32() * 0.4).collect();

        let d_uh = env.stream.clone_htod(&u_h).unwrap();
        let d_ug = env.stream.clone_htod(&u_g).unwrap();
        let d_ucp = env.stream.clone_htod(&u_cp).unwrap();
        let d_ucc = env.stream.clone_htod(&u_cc).unwrap();
        let d_uwm = env.stream.clone_htod(&u_wm).unwrap();
        let d_act_dt = env.stream.clone_htod(&act_dt).unwrap();

        // Analytic full-BPTT backward (K = 3 passes!)
        brain.params.zero_grad(&env, &brain.ops).unwrap();
        let trace = brain.forward(&env, &kernels, &batch, LoopControl::fixed(3)).unwrap();
        let wm_trace = brain.forward_world_model(&env, &kernels, &trace.h_ego, &d_act_dt, 2).unwrap();
        let dh_ego_wm = brain.backward_world_model(&env, &kernels, &wm_trace, &d_uwm).unwrap();
        let head_grads = BrainHeadGradients {
            d_actor_h: Some(&d_uh),
            d_actor_g: Some(&d_ug),
            d_critic_proxy_logits: Some(&d_ucp),
            d_critic_canon_logits: Some(&d_ucc),
            d_veto_ponder: None,
            d_h_ego_extra: Some(&dh_ego_wm),
            d_z_t_extra: None,
            ..Default::default()
        };
        let _dz_prev = brain.backward(&env, &kernels, &batch, &trace, &head_grads).unwrap();
        let analytic_grad = env.stream.clone_dtoh(&brain.params.grad_f32).unwrap();

        // Pick the max-|grad| parameter inside EACH of the 20 subsystems so every subsystem is
        // tested at full signal (no FP32 cancellation on near-zero entries) against exact KS-4 <= 1e-3!
        let subsystems: Vec<(&str, ParamSlice)> = vec![
            ("enc_w", layout.enc_w),
            ("enc_norm", layout.enc_norm),
            ("type_embed", layout.type_embed),
            ("prelude0.w_q", layout.prelude[0].w_q),
            ("prelude0.w_down", layout.prelude[0].w_down),
            ("prelude1.norm_ffn_in", layout.prelude[1].norm_ffn_in),
            ("cfc_w", layout.cfc_w),
            ("z_inject_w", layout.z_inject_w),
            ("loop0.w_q", layout.loop_blocks[0].w_q),
            ("loop1.w_gate", layout.loop_blocks[1].w_gate),
            ("glm_w", layout.glm_w),
            ("inkling_g1[1]", layout.inkling_g1[1]),
            ("inkling_g2[2]", layout.inkling_g2[2]),
            ("lora[1][0].q_b", layout.lora[1][0].q_b),
            ("lora[2][1].o_a", layout.lora[2][1].o_a),
            ("coda.w_o", layout.coda.w_o),
            ("actor_h.w1", layout.actor_h.w1),
            ("actor_g.w2", layout.actor_g.w2),
            ("critic_canon.w2", layout.critic_canon.w2),
            ("world_model.w1", layout.world_model.w1),
        ];
        let probe_params: Vec<(&str, usize)> = subsystems
            .iter()
            .map(|(name, sl)| {
                let best_idx = sl
                    .range()
                    .max_by(|&a, &b| {
                        analytic_grad[a]
                            .abs()
                            .partial_cmp(&analytic_grad[b].abs())
                            .unwrap()
                    })
                    .unwrap();
                (*name, best_idx)
            })
            .collect();

        let eval_loss = |b: &GpuBrain| -> f64 {
            let t = b.forward(&env, &kernels, &batch, LoopControl::fixed(3)).unwrap();
            let wm = b.forward_world_model(&env, &kernels, &t.h_ego, &d_act_dt, 2).unwrap();
            let ah = env.stream.clone_dtoh(&t.actor_h_out).unwrap();
            let ag = env.stream.clone_dtoh(&t.actor_g_out).unwrap();
            let cp = env.stream.clone_dtoh(&t.critic_proxy_logits).unwrap();
            let cc = env.stream.clone_dtoh(&t.critic_canon_logits).unwrap();
            let wp = env.stream.clone_dtoh(&wm.pred).unwrap();
            let dot = |a: &[f32], b: &[f32]| -> f64 {
                a.iter().zip(b.iter()).map(|(&x, &y)| x as f64 * y as f64).sum()
            };
            dot(&ah, &u_h) + dot(&ag, &u_g) + dot(&cp, &u_cp) + dot(&cc, &u_cc) + dot(&wp, &u_wm)
        };

        let eps = 5e-3_f32;
        let mut worst_rel = 0.0_f64;
        for (name, idx) in &probe_params {
            let orig = w_host[*idx];
            w_host[*idx] = orig + eps;
            env.stream.memcpy_htod(&w_host, &mut brain.params.w_f32).unwrap();
            let lp = eval_loss(&brain);

            w_host[*idx] = orig - eps;
            env.stream.memcpy_htod(&w_host, &mut brain.params.w_f32).unwrap();
            let lm = eval_loss(&brain);

            w_host[*idx] = orig;
            env.stream.memcpy_htod(&w_host, &mut brain.params.w_f32).unwrap();

            let fd = (lp - lm) / (2.0 * eps as f64);
            let ag_v = analytic_grad[*idx] as f64;
            let rel = (fd - ag_v).abs() / (fd.abs().max(ag_v.abs()).max(1e-6));
            worst_rel = worst_rel.max(rel);
            println!("  [KS-4] {name:<22} analytic={ag_v:+.6e} fd={fd:+.6e} rel={rel:.3e}");
            assert!(
                rel < 1e-3,
                "[KS-4] FD mismatch at {name} (idx={idx}): analytic={ag_v:.6e}, fd={fd:.6e}, rel={rel:.4e}"
            );
        }
        println!(
            "[KS-4][thrive-brain] Full-BPTT K=3 FD gradcheck across {} subsystems PASSED | worst_rel={:.3e}",
            probe_params.len(),
            worst_rel
        );
    }

    #[test]
    fn bf16_checkpoint_lineage_evc_and_eggroll_gpu_benchmark() {
        let env = CudaEnv::new_required(0).expect("CUDA RTX 3060 required");
        let kernels = KernelBank::new(&env).expect("KernelBank");
        let mut brain = GpuBrain::new_random(&env, &kernels, 0x1337, PrecisionMode::Bf16TensorCore)
            .expect("GpuBrain BF16");
        let mut optim = BrainOptimizer::new(&env, brain.param_count(), 3e-4).unwrap();

        // Benchmark B=256 BF16 Tensor-Core forward pass (K=4)
        let world = make_test_world();
        let obs_one = build_canonical_observation(&world, 1, None, &ObsContext::default());
        let b = 256usize;
        let obs = vec![obs_one.clone(); b];
        let z_prev = vec![0.0_f32; b * D_MODEL];
        let dt_e = vec![0.05_f32; b];
        let batch = BrainInputBatch::from_observations(&env, &obs, &z_prev, &dt_e).unwrap();

        // Benchmark zero-allocation B=256 K=4 BF16 Tensor-Core inference!
        let mut scratch = InferScratch::new(&env, b).unwrap();
        brain.forward_infer(&env, &kernels, &batch, 4, &mut scratch).unwrap();
        env.sync().unwrap();
        let t0 = Instant::now();
        let iters = 40;
        for _ in 0..iters {
            brain.forward_infer(&env, &kernels, &batch, 4, &mut scratch).unwrap();
        }
        env.sync().unwrap();
        let fwd_ms = t0.elapsed().as_secs_f64() * 1e3 / iters as f64;

        // Verify distributed-K sampler + EVC early exit + AdamW step + reset_and_borrow
        let mut rng = SplitMix64::new(77);
        let ks: Vec<usize> = (0..64).map(|_| sample_distributed_k(4.0, 1, 12, &mut rng)).collect();
        let mean_k = ks.iter().sum::<usize>() as f32 / ks.len() as f32;
        assert!((2.0..=6.5).contains(&mean_k), "unexpected distributed-K mean {mean_k}");

        let trace = brain.forward(&env, &kernels, &batch, LoopControl::salience()).unwrap();
        assert!(trace.k_executed >= 3 && trace.k_executed <= 8);

        // Verify EGGROLL / LOO-ROLL GPU update directly on actor_g
        let mut h_ego_m = env.alloc_f32(64 * 4 * H_EGO_DIM).unwrap();
        env.stream.memcpy_dtod(&trace.h_ego, &mut h_ego_m).unwrap();
        let es_cfg = EggrollConfig {
            num_perturb: 64,
            rank: 4,
            sigma: 0.02,
            alpha: 0.015,
            antithetic: true,
            use_loo: true,
        };
        let pert_out = eggroll_perturbed_actor_eval(&env, &kernels, &brain, &h_ego_m, 4, 999, es_cfg, true).unwrap();
        let pert_host = env.stream.clone_dtoh(&pert_out).unwrap();
        assert_eq!(pert_host.len(), 64 * 4 * ACTOR_OUT);
        let fitness: Vec<f32> = (0..64).map(|k| (k as f32 * 0.13).sin()).collect();
        let es_mats = [
            (101, brain.params.layout.actor_g.w1),
            (102, brain.params.layout.actor_g.w2),
        ];
        let es_rep = loo_roll_update_matrices(
            &env,
            &kernels,
            &mut brain,
            &es_mats,
            &fitness,
            999,
            es_cfg,
        )
        .unwrap();
        assert!(es_rep.weight_delta_l2 > 0.0 && es_rep.weight_delta_l2.is_finite());

        // Verify type-state reset_and_borrow + BF16 checkpoint roundtrip & SHA-256 lineage
        let _tok = optim.reset_and_borrow(&env, &kernels).unwrap();
        assert_eq!(_tok.optim.step, 0);

        let sha0 = brain.params.weights_sha256_bf16(&env).unwrap();
        let meta = LineageMetadata::root(0, "S0", sha0.clone(), brain.param_count());
        let ckpt_path = std::env::temp_dir().join("thrive_brain_test_ckpt.thrv");
        let (bytes, sha_saved) = save_bf16_checkpoint(&env, &brain.params, &meta, &ckpt_path).unwrap();
        assert_eq!(sha0, sha_saved);
        assert!(bytes < 13 * 1024 * 1024, "checkpoint should be ~12.41 MiB, got {bytes}");
        let (loaded_params, loaded_meta) = load_bf16_checkpoint(&env, &kernels, &ckpt_path).unwrap();
        assert_eq!(loaded_meta.weights_sha256, sha0);
        assert_eq!(loaded_params.weights_sha256_bf16(&env).unwrap(), sha0);
        let _ = std::fs::remove_file(&ckpt_path);

        println!(
            "[R12-R13][thrive-brain] B=256 K=4 BF16 fwd={:.2}ms ({:.0} events/s) | ckpt={:.2}MiB | EGGROLL dW={:.4e} | sha={}",
            fwd_ms,
            b as f64 / (fwd_ms * 1e-3),
            bytes as f64 / (1024.0 * 1024.0),
            es_rep.weight_delta_l2,
            &sha0[..16]
        );
    }

    /// The coda run as ego-query cross-attention must be the same function as the full
    /// self-attention coda it replaces: same head outputs, same gradient for every parameter
    /// (coda weights, and everything upstream of the coda input), in training and in inference.
    #[test]
    fn coda_cross_attention_matches_full_self_attention_coda() {
        let env = CudaEnv::new_required(0).expect("CUDA RTX 3060 required");
        let kernels = KernelBank::new(&env).expect("KernelBank");
        let mut brain = GpuBrain::new_random(&env, &kernels, 0x0C0D_A0E6, PrecisionMode::Bf16TensorCore)
            .expect("GpuBrain");

        // Heterogeneous batch: 1v1 and 2v2 worlds (different valid-token masks), both teams, mirrored.
        let w1 = make_test_world();
        let mut w2 = make_test_world();
        let mut c3 = CarState::new(3, Team::Blue, HitboxPreset::Octane);
        c3.pos = Vec3::new(1500.0, -2400.0, 17.01);
        c3.vel = Vec3::new(-300.0, 1200.0, 0.0);
        c3.boost = 12.0;
        let mut c4 = CarState::new(4, Team::Orange, HitboxPreset::Octane);
        c4.pos = Vec3::new(-1900.0, 3100.0, 640.0);
        c4.vel = Vec3::new(900.0, -400.0, -250.0);
        c4.boost = 91.0;
        w2.cars.push(c3);
        w2.cars.push(c4);
        let worlds = [
            w1.clone(),
            invert_world_teams(&w1),
            mirror_world_x(&w1),
            w2.clone(),
            invert_world_teams(&w2),
            mirror_world_x(&w2),
        ];
        let b = 24usize;
        let mut obs: Vec<_> = (0..b)
            .map(|i| build_canonical_observation(&worlds[i % worlds.len()], 1, None, &ObsContext::default()))
            .collect();
        // Edge case: one sample whose ego token is masked out.
        obs[b - 1].valid_mask[0] = 0.0;
        let masks: Vec<f32> = obs.iter().flat_map(|o| o.valid_mask.iter().copied()).collect();
        let valid_per_sample: Vec<usize> =
            masks.chunks(N_TOKENS).map(|m| m.iter().filter(|&&v| v != 0.0).count()).collect();
        assert!(
            valid_per_sample.iter().any(|&c| c != valid_per_sample[0]),
            "test batch should mix different valid-token counts: {valid_per_sample:?}"
        );

        let mut rng = SplitMix64::new(0x5EED_C0DA);
        let z_prev: Vec<f32> = (0..b * D_MODEL).map(|_| (rng.next_f32() - 0.5) * 0.4).collect();
        let dt_e: Vec<f32> = (0..b).map(|i| (4 + (i % 9)) as f32 / 120.0).collect();
        let batch = BrainInputBatch::from_observations(&env, &obs, &z_prev, &dt_e).unwrap();
        let mut rand_dev = |n: usize| {
            let h: Vec<f32> = (0..n).map(|_| rng.next_f32() - 0.5).collect();
            env.stream.clone_htod(&h).unwrap()
        };
        let act_dt = rand_dev(b * WORLD_AUX_DIM);
        let d_ah = rand_dev(b * ACTOR_OUT);
        let d_ag = rand_dev(b * ACTOR_OUT);
        let d_cp = rand_dev(b * CRITIC_BINS);
        let d_cc = rand_dev(b * CRITIC_BINS);
        let d_wm = rand_dev(b * WORLD_PRED_DIM);

        let layout = brain.params.layout.clone();
        let named: Vec<(&str, std::ops::Range<usize>)> = vec![
            ("coda.w_q", layout.coda.w_q.range()),
            ("coda.w_k", layout.coda.w_k.range()),
            ("coda.w_v", layout.coda.w_v.range()),
            ("coda.w_o", layout.coda.w_o.range()),
            ("coda.w_gate", layout.coda.w_gate.range()),
            ("coda.w_up", layout.coda.w_up.range()),
            ("coda.w_down", layout.coda.w_down.range()),
            ("coda.norm_attn_in", layout.coda.norm_attn_in.range()),
            ("coda.norm_attn_out", layout.coda.norm_attn_out.range()),
            ("coda.norm_ffn_in", layout.coda.norm_ffn_in.range()),
            ("coda.norm_ffn_out", layout.coda.norm_ffn_out.range()),
            ("coda_final_norm", layout.coda_final_norm.range()),
            ("loop1.w_down", layout.loop_blocks[1].w_down.range()),
            ("loop0.w_q", layout.loop_blocks[0].w_q.range()),
            ("glm_w", layout.glm_w.range()),
            ("cfc_w", layout.cfc_w.range()),
            ("prelude0.w_q", layout.prelude[0].w_q.range()),
            ("enc_w", layout.enc_w.range()),
            ("actor_g.w1", layout.actor_g.w1.range()),
        ];
        let cos_ratio = |x: &[f32], y: &[f32]| -> (f64, f64) {
            let (mut dot, mut n1, mut n2) = (0.0f64, 0.0f64, 0.0f64);
            for (&a, &c) in x.iter().zip(y) {
                dot += a as f64 * c as f64;
                n1 += (a as f64).powi(2);
                n2 += (c as f64).powi(2);
            }
            (dot / (n1.sqrt() * n2.sqrt() + 1e-30), n2.sqrt() / (n1.sqrt() + 1e-30))
        };
        let max_diff = |x: &[f32], y: &[f32]| x.iter().zip(y).map(|(a, c)| (a - c).abs()).fold(0.0f32, f32::max);

        struct Out {
            grad: Vec<f32>,
            heads: Vec<f32>,
            h_ego: Vec<f32>,
        }
        for k_run in [1usize, 2usize] {
            let mut run = |coda_cross: bool| -> Out {
                let mut sc = TrainScratch::new(&env, b, 2).unwrap();
                sc.coda_cross = coda_cross;
                brain.params.zero_grad(&env, &brain.ops).unwrap();
                brain.forward_train_scratch(&env, &kernels, &batch, k_run, &mut sc).unwrap();
                assert_eq!(sc.coda_cross_executed, coda_cross);
                brain.forward_wm_scratch(&env, &act_dt, &mut sc).unwrap();
                brain.backward_wm_scratch(&env, &kernels, &d_wm, &mut sc).unwrap();
                let hg = BrainHeadGradients {
                    d_actor_h: Some(&d_ah),
                    d_actor_g: Some(&d_ag),
                    d_critic_proxy_logits: Some(&d_cp),
                    d_critic_canon_logits: Some(&d_cc),
                    d_veto_ponder: None,
                    d_h_ego_extra: None,
                    d_z_t_extra: None,
                    actor_h_trunk_scale: Some(0.5),
                    critic_trunk_scale: Some(0.25),
                    wm_trunk_scale: Some(0.15),
                };
                brain.backward_train_scratch(&env, &kernels, &batch, &mut sc, &hg, true).unwrap();
                let mut heads = env.stream.clone_dtoh(&sc.actor_h.out).unwrap();
                heads.extend(env.stream.clone_dtoh(&sc.actor_g.out).unwrap());
                heads.extend(env.stream.clone_dtoh(&sc.critic_proxy.out).unwrap());
                heads.extend(env.stream.clone_dtoh(&sc.critic_canon.out).unwrap());
                heads.extend(env.stream.clone_dtoh(&sc.world_model.out).unwrap());
                Out {
                    grad: env.stream.clone_dtoh(&brain.params.grad_f32).unwrap(),
                    heads,
                    h_ego: env.stream.clone_dtoh(&sc.h_ego).unwrap()[..b * H_EGO_DIM].to_vec(),
                }
            };
            let full = run(false);
            let cross = run(true);
            let cross2 = run(true);
            assert!(
                cross.grad.iter().map(|x| x.to_bits()).eq(cross2.grad.iter().map(|x| x.to_bits())),
                "cross-attention coda gradient is not bit-reproducible"
            );
            assert!(cross.grad.iter().all(|x| x.is_finite()) && cross.heads.iter().all(|x| x.is_finite()));

            let h_ego_diff = max_diff(&full.h_ego, &cross.h_ego);
            let heads_diff = max_diff(&full.heads, &cross.heads);
            let (cos, ratio) = cos_ratio(&full.grad, &cross.grad);
            println!(
                "[coda x-attn vs self-attn, train K={k_run}] h_ego_max_diff={h_ego_diff:.3e} heads_max_diff={heads_diff:.3e} | grad_cos={cos:.7} norm_ratio={ratio:.5}"
            );
            // The ego-masked sample: the ego half of h_ego is exactly zero on both paths.
            let last = (b - 1) * H_EGO_DIM;
            assert!(full.h_ego[last..last + D_MODEL].iter().all(|&x| x == 0.0));
            assert!(cross.h_ego[last..last + D_MODEL].iter().all(|&x| x == 0.0));
            assert!(h_ego_diff < 2e-2, "h_ego differs: {h_ego_diff}");
            assert!(heads_diff < 2e-2, "head outputs differ: {heads_diff}");
            assert!(cos > 0.9995, "gradient cosine too low: {cos}");
            assert!((0.995..=1.005).contains(&ratio), "gradient norm ratio off: {ratio}");
            for (name, r) in &named {
                let (c, nr) = cos_ratio(&full.grad[r.clone()], &cross.grad[r.clone()]);
                println!("    {name:<20} cos={c:.7} norm_ratio={nr:.5}");
                assert!(c > 0.999, "{name}: gradient cosine too low: {c}");
                assert!((0.99..=1.01).contains(&nr), "{name}: gradient norm ratio off: {nr}");
            }

            // Ground truth: the strict-FP32 trace path (the one KS-4 finite-difference checks),
            // which keeps the coda as full self-attention. The cross-attention coda must be at
            // least as close to it as the BF16 self-attention coda is.
            brain.precision = PrecisionMode::F32Strict;
            brain.params.zero_grad(&env, &brain.ops).unwrap();
            let tr = brain.forward(&env, &kernels, &batch, LoopControl::fixed(k_run)).unwrap();
            let wm_tr = brain.forward_world_model(&env, &kernels, &tr.h_ego, &act_dt, b).unwrap();
            let dh_wm = brain.backward_world_model(&env, &kernels, &wm_tr, &d_wm).unwrap();
            let hg_ref = BrainHeadGradients {
                d_actor_h: Some(&d_ah),
                d_actor_g: Some(&d_ag),
                d_critic_proxy_logits: Some(&d_cp),
                d_critic_canon_logits: Some(&d_cc),
                d_veto_ponder: None,
                d_h_ego_extra: Some(&dh_wm),
                d_z_t_extra: None,
                actor_h_trunk_scale: Some(0.5),
                critic_trunk_scale: Some(0.25),
                wm_trunk_scale: Some(0.15),
            };
            let _ = brain.backward(&env, &kernels, &batch, &tr, &hg_ref).unwrap();
            let ref_grad = env.stream.clone_dtoh(&brain.params.grad_f32).unwrap();
            let mut ref_heads = env.stream.clone_dtoh(&tr.actor_h_out).unwrap();
            ref_heads.extend(env.stream.clone_dtoh(&tr.actor_g_out).unwrap());
            ref_heads.extend(env.stream.clone_dtoh(&tr.critic_proxy_logits).unwrap());
            ref_heads.extend(env.stream.clone_dtoh(&tr.critic_canon_logits).unwrap());
            ref_heads.extend(env.stream.clone_dtoh(&wm_tr.pred).unwrap());
            drop(tr);
            drop(wm_tr);
            drop(dh_wm);
            brain.precision = PrecisionMode::Bf16TensorCore;
            let (cos_full_ref, _) = cos_ratio(&ref_grad, &full.grad);
            let (cos_cross_ref, ratio_cross_ref) = cos_ratio(&ref_grad, &cross.grad);
            let heads_full_ref = max_diff(&ref_heads, &full.heads);
            let heads_cross_ref = max_diff(&ref_heads, &cross.heads);
            println!(
                "[vs strict-FP32 self-attn reference K={k_run}] grad_cos: self-attn BF16={cos_full_ref:.6} x-attn BF16={cos_cross_ref:.6} (norm_ratio={ratio_cross_ref:.5}) | heads_max_diff: self-attn BF16={heads_full_ref:.3e} x-attn BF16={heads_cross_ref:.3e}"
            );
            assert!(cos_cross_ref > 0.997, "x-attn gradient vs FP32 reference: {cos_cross_ref}");
            assert!((0.98..=1.02).contains(&ratio_cross_ref));
            assert!(
                cos_cross_ref >= cos_full_ref - 2e-4,
                "x-attn coda is further from the FP32 reference than the BF16 self-attn coda: {cos_cross_ref} vs {cos_full_ref}"
            );
            assert!(heads_cross_ref <= heads_full_ref * 1.5 + 1e-3);

            // Inference path.
            let infer = |coda_cross: bool| -> Vec<f32> {
                let mut isc = InferScratch::new(&env, b).unwrap();
                isc.coda_cross = coda_cross;
                brain.forward_infer(&env, &kernels, &batch, k_run, &mut isc).unwrap();
                let mut o = env.stream.clone_dtoh(&isc.actor_g_out).unwrap()[..b * ACTOR_OUT].to_vec();
                o.extend(&env.stream.clone_dtoh(&isc.actor_h_out).unwrap()[..b * ACTOR_OUT]);
                o.extend(&env.stream.clone_dtoh(&isc.v_proxy).unwrap()[..b]);
                o.extend(&env.stream.clone_dtoh(&isc.v_canon).unwrap()[..b]);
                o.extend(&env.stream.clone_dtoh(&isc.h_ego).unwrap()[..b * H_EGO_DIM]);
                o.extend(&env.stream.clone_dtoh(&isc.z_t).unwrap()[..b * D_MODEL]);
                o
            };
            let inf_full = infer(false);
            let inf_cross = infer(true);
            let inf_diff = max_diff(&inf_full, &inf_cross);
            println!("[coda x-attn vs self-attn, infer K={k_run}] max_diff={inf_diff:.3e}");
            assert!(inf_cross.iter().all(|x| x.is_finite()));
            assert!(inf_diff < 2e-2, "inference outputs differ: {inf_diff}");
        }
    }

    /// Interleaved A/B timing of the coda as full self-attention vs ego-query cross-attention at
    /// the production PPO minibatch (mb = 384, K = 2) and a rollout-sized inference batch.
    /// Interleaving keeps the comparison fair when other processes share the GPU.
    /// Run with `cargo test --release -p thrive-brain bench_coda -- --ignored --nocapture`.
    #[test]
    #[ignore = "benchmark"]
    fn bench_coda_cross_vs_self_attention() {
        let env = CudaEnv::new_required(0).expect("CUDA RTX 3060 required");
        let kernels = KernelBank::new(&env).expect("KernelBank");
        let mut brain = GpuBrain::new_random(&env, &kernels, 0xBE_7C4, PrecisionMode::Bf16TensorCore)
            .expect("GpuBrain");
        let world = make_test_world();
        let obs_one = build_canonical_observation(&world, 1, None, &ObsContext::default());
        let median = |v: &mut Vec<f64>| -> f64 {
            v.sort_by(|a, b| a.partial_cmp(b).unwrap());
            v[v.len() / 2]
        };

        // --- Training forward + backward ---
        let (mb, k_run) = (384usize, 2usize);
        let batch = BrainInputBatch::from_observations(
            &env,
            &vec![obs_one.clone(); mb],
            &vec![0.0_f32; mb * D_MODEL],
            &vec![8.0_f32 / 120.0; mb],
        )
        .unwrap();
        let act_dt = env.alloc_f32(mb * WORLD_AUX_DIM).unwrap();
        let d_ah = env.alloc_f32(mb * ACTOR_OUT).unwrap();
        let d_ag = env.alloc_f32(mb * ACTOR_OUT).unwrap();
        let d_cp = env.alloc_f32(mb * CRITIC_BINS).unwrap();
        let d_cc = env.alloc_f32(mb * CRITIC_BINS).unwrap();
        let d_wm = env.alloc_f32(mb * WORLD_PRED_DIM).unwrap();
        let mut sc = TrainScratch::new(&env, mb, k_run).unwrap();
        let step = |brain: &mut GpuBrain, sc: &mut TrainScratch, cross: bool, iters: usize| -> f64 {
            sc.coda_cross = cross;
            env.sync().unwrap();
            let t0 = Instant::now();
            for _ in 0..iters {
                brain.forward_train_scratch(&env, &kernels, &batch, k_run, sc).unwrap();
                brain.forward_wm_scratch(&env, &act_dt, sc).unwrap();
                brain.backward_wm_scratch(&env, &kernels, &d_wm, sc).unwrap();
                let hg = BrainHeadGradients {
                    d_actor_h: Some(&d_ah),
                    d_actor_g: Some(&d_ag),
                    d_critic_proxy_logits: Some(&d_cp),
                    d_critic_canon_logits: Some(&d_cc),
                    d_veto_ponder: None,
                    d_h_ego_extra: None,
                    d_z_t_extra: None,
                    actor_h_trunk_scale: Some(0.0),
                    critic_trunk_scale: Some(0.25),
                    wm_trunk_scale: Some(0.15),
                };
                brain.backward_train_scratch(&env, &kernels, &batch, sc, &hg, true).unwrap();
            }
            env.sync().unwrap();
            t0.elapsed().as_secs_f64() * 1e3 / iters as f64
        };
        for cross in [false, true, false, true] {
            step(&mut brain, &mut sc, cross, 3);
        }
        let (mut t_full, mut t_cross) = (Vec::new(), Vec::new());
        for _ in 0..15 {
            t_full.push(step(&mut brain, &mut sc, false, 6));
            t_cross.push(step(&mut brain, &mut sc, true, 6));
        }
        let (mf, mc) = (median(&mut t_full), median(&mut t_cross));
        println!(
            "[BENCH train fwd+bwd mb={mb} K={k_run}] self-attn coda: median {mf:.2} ms (min {:.2}) | x-attn coda: median {mc:.2} ms (min {:.2}) | speedup x{:.3} | {:.0} -> {:.0} samples/s",
            t_full[0],
            t_cross[0],
            mf / mc,
            mb as f64 / (mf * 1e-3),
            mb as f64 / (mc * 1e-3),
        );
        drop(sc);

        // --- Rollout inference ---
        let bi = 1024usize;
        let batch_i = BrainInputBatch::from_observations(
            &env,
            &vec![obs_one; bi],
            &vec![0.0_f32; bi * D_MODEL],
            &vec![8.0_f32 / 120.0; bi],
        )
        .unwrap();
        let mut isc = InferScratch::new(&env, bi).unwrap();
        let infer = |isc: &mut InferScratch, cross: bool, iters: usize| -> f64 {
            isc.coda_cross = cross;
            env.sync().unwrap();
            let t0 = Instant::now();
            for _ in 0..iters {
                brain.forward_infer(&env, &kernels, &batch_i, k_run, isc).unwrap();
            }
            env.sync().unwrap();
            t0.elapsed().as_secs_f64() * 1e3 / iters as f64
        };
        for cross in [false, true, false, true] {
            infer(&mut isc, cross, 3);
        }
        let (mut i_full, mut i_cross) = (Vec::new(), Vec::new());
        for _ in 0..15 {
            i_full.push(infer(&mut isc, false, 6));
            i_cross.push(infer(&mut isc, true, 6));
        }
        let (mf, mc) = (median(&mut i_full), median(&mut i_cross));
        println!(
            "[BENCH infer fwd b={bi} K={k_run}] self-attn coda: median {mf:.2} ms (min {:.2}) | x-attn coda: median {mc:.2} ms (min {:.2}) | speedup x{:.3} | {:.0} -> {:.0} decisions/s",
            i_full[0],
            i_cross[0],
            mf / mc,
            bi as f64 / (mf * 1e-3),
            bi as f64 / (mc * 1e-3),
        );
    }

    /// Per-op cost of one full transformer block (forward + backward) at the production PPO
    /// minibatch shape (384 samples x 32 tokens), each op timed in isolation and multiplied by
    /// how often a block calls it. Shows where update time goes: big GEMMs, rank-16 LoRA GEMMs,
    /// attention, or elementwise kernels.
    /// Run with `cargo test --release -p thrive-brain bench_trunk_op -- --ignored --nocapture`.
    #[test]
    #[ignore = "benchmark"]
    fn bench_trunk_op_breakdown() {
        use crate::params::{D_FF, D_H, D_KV, H_KV, H_Q, LORA_RANK};
        let env = CudaEnv::new_required(0).expect("CUDA RTX 3060 required");
        let kernels = KernelBank::new(&env).expect("KernelBank");
        let ops = BrainOps::new(&env).expect("BrainOps");
        let b = 384usize;
        let rows = b * N_TOKENS;
        let mut rng = SplitMix64::new(7);
        let mut rf = |n: usize| -> Vec<f32> { (0..n).map(|_| rng.next_f32() - 0.5).collect() };
        let f32d = |v: &[f32]| env.stream.clone_htod(v).unwrap();
        let bfd = |v: &[f32]| {
            let h: Vec<half::bf16> = v.iter().map(|&x| half::bf16::from_f32(x)).collect();
            env.stream.clone_htod(&h).unwrap()
        };
        // Activations
        let x_f = f32d(&rf(rows * D_MODEL));
        let x2_f = f32d(&rf(rows * D_MODEL));
        let mut y_f = env.alloc_f32(rows * D_MODEL).unwrap();
        let mut y2_f = env.alloc_f32(rows * D_MODEL).unwrap();
        let x_bf = bfd(&rf(rows * D_MODEL));
        let mut y_bf = env.alloc_bf16(rows * D_MODEL).unwrap();
        let mut y2_bf = env.alloc_bf16(rows * D_MODEL).unwrap();
        let kv_bf = bfd(&rf(rows * D_KV));
        let kv2_bf = bfd(&rf(rows * D_KV));
        let mut kv_out = env.alloc_bf16(rows * D_KV).unwrap();
        let mut kv_out2 = env.alloc_bf16(rows * D_KV).unwrap();
        let ff_bf = bfd(&rf(rows * D_FF));
        let ff2_bf = bfd(&rf(rows * D_FF));
        let mut ff_out = env.alloc_bf16(rows * D_FF).unwrap();
        let mut ff_out2 = env.alloc_bf16(rows * D_FF).unwrap();
        let r_bf = bfd(&rf(rows * LORA_RANK));
        let mut r_out = env.alloc_bf16(rows * LORA_RANK).unwrap();
        let mut inv_rms = env.alloc_f32(rows).unwrap();
        let mut inv_rms2 = env.alloc_f32(rows).unwrap();
        let mut lse = env.alloc_f32(b * H_Q * N_TOKENS).unwrap();
        let mask = env.stream.clone_htod(&vec![1u32; rows]).unwrap();
        // Weights
        let w_dd = bfd(&rf(D_MODEL * D_MODEL));
        let w_kd = bfd(&rf(D_KV * D_MODEL));
        let w_fd = bfd(&rf(D_FF * D_MODEL));
        let w_df = bfd(&rf(D_MODEL * D_FF));
        let w_rd = bfd(&rf(LORA_RANK * D_MODEL));
        let w_dr = bfd(&rf(D_MODEL * LORA_RANK));
        let wn = f32d(&rf(D_MODEL));
        let mut g_dd = env.alloc_f32(D_MODEL * D_MODEL).unwrap();
        let mut g_kd = env.alloc_f32(D_KV * D_MODEL).unwrap();
        let mut g_fd = env.alloc_f32(D_FF * D_MODEL).unwrap();
        let mut g_df = env.alloc_f32(D_MODEL * D_FF).unwrap();
        let mut g_rd = env.alloc_f32(LORA_RANK * D_MODEL).unwrap();
        let mut g_dr = env.alloc_f32(D_MODEL * LORA_RANK).unwrap();
        let mut g_n = env.alloc_f32(D_MODEL).unwrap();
        let scale = 1.0 / (D_H as f32).sqrt();

        let iters = 40usize;
        let reps = 9usize;
        let mut rows_out: Vec<(&str, &str, f64, f64, f64)> = Vec::new(); // (group, name, ms/call, calls fwd+bwd per block, calls per lora block)
        macro_rules! time_op {
            ($group:expr, $name:expr, $calls:expr, $lora_calls:expr, $body:expr) => {{
                for _ in 0..4 {
                    $body;
                }
                // Best of several repetitions: other GPU users can only add time.
                let mut ms = f64::INFINITY;
                for _ in 0..reps {
                    env.sync().unwrap();
                    let t0 = Instant::now();
                    for _ in 0..iters {
                        $body;
                    }
                    env.sync().unwrap();
                    ms = ms.min(t0.elapsed().as_secs_f64() * 1e3 / iters as f64);
                }
                rows_out.push(($group, $name, ms, $calls as f64, $lora_calls as f64));
            }};
        }

        // --- Main GEMMs ---
        time_op!("gemm", "fwd Q 256->256 bf16", 1, 0, env.gemm_bf16(false, true, rows, D_MODEL, D_MODEL, 1.0, &x_bf, &w_dd, 0.0, &mut y_bf).unwrap());
        time_op!("gemm", "fwd K/V 256->128 bf16", 2, 0, env.gemm_bf16(false, true, rows, D_KV, D_MODEL, 1.0, &x_bf, &w_kd, 0.0, &mut kv_out).unwrap());
        time_op!("gemm", "fwd O 256->256 f32", 1, 0, env.gemm_bf16_to_f32(false, true, rows, D_MODEL, D_MODEL, 1.0, &x_bf, &w_dd, 0.0, &mut y_f).unwrap());
        time_op!("gemm", "fwd gate/up 256->768 bf16", 2, 0, env.gemm_bf16(false, true, rows, D_FF, D_MODEL, 1.0, &x_bf, &w_fd, 0.0, &mut ff_out).unwrap());
        time_op!("gemm", "fwd down 768->256 f32", 1, 0, env.gemm_bf16_to_f32(false, true, rows, D_MODEL, D_FF, 1.0, &ff_bf, &w_df, 0.0, &mut y_f).unwrap());
        time_op!("gemm", "bwd dx 256->768 bf16", 1, 0, env.gemm_bf16(false, false, rows, D_FF, D_MODEL, 1.0, &x_bf, &w_df, 0.0, &mut ff_out).unwrap());
        time_op!("gemm", "bwd dx 768->256 f32", 2, 0, env.gemm_bf16_to_f32(false, false, rows, D_MODEL, D_FF, 1.0, &ff_bf, &w_fd, 1.0, &mut y_f).unwrap());
        time_op!("gemm", "bwd dx 256->256 f32", 2, 0, env.gemm_bf16_to_f32(false, false, rows, D_MODEL, D_MODEL, 1.0, &x_bf, &w_dd, 0.0, &mut y_f).unwrap());
        time_op!("gemm", "bwd dx 128->256 f32", 2, 0, env.gemm_bf16_to_f32(false, false, rows, D_MODEL, D_KV, 1.0, &kv_bf, &w_kd, 1.0, &mut y_f).unwrap());
        time_op!("gemm", "bwd dW 256x768", 1, 0, env.gemm_bf16_to_f32(true, false, D_MODEL, D_FF, rows, 1.0, &x_bf, &ff_bf, 1.0, &mut g_df).unwrap());
        time_op!("gemm", "bwd dW 768x256", 2, 0, env.gemm_bf16_to_f32(true, false, D_FF, D_MODEL, rows, 1.0, &ff_bf, &x_bf, 1.0, &mut g_fd).unwrap());
        time_op!("gemm", "bwd dW 256x256", 2, 0, env.gemm_bf16_to_f32(true, false, D_MODEL, D_MODEL, rows, 1.0, &x_bf, &x_bf, 1.0, &mut g_dd).unwrap());
        time_op!("gemm", "bwd dW 128x256", 2, 0, env.gemm_bf16_to_f32(true, false, D_KV, D_MODEL, rows, 1.0, &kv_bf, &x_bf, 1.0, &mut g_kd).unwrap());

        // --- Rank-16 LoRA GEMMs (loop blocks only) ---
        time_op!("lora", "fwd A 256->16 bf16", 0, 4, env.gemm_bf16(false, true, rows, LORA_RANK, D_MODEL, 1.0, &x_bf, &w_rd, 0.0, &mut r_out).unwrap());
        time_op!("lora", "fwd B 16->256 bf16 (+=)", 0, 4, env.gemm_bf16(false, true, rows, D_MODEL, LORA_RANK, 1.0, &r_bf, &w_dr, 1.0, &mut y2_bf).unwrap());
        time_op!("lora", "bwd d*B 256->16 bf16", 0, 4, env.gemm_bf16(false, false, rows, LORA_RANK, D_MODEL, 1.0, &x_bf, &w_dr, 0.0, &mut r_out).unwrap());
        time_op!("lora", "bwd dB 256x16", 0, 4, env.gemm_bf16_to_f32(true, false, D_MODEL, LORA_RANK, rows, 1.0, &x_bf, &r_bf, 1.0, &mut g_dr).unwrap());
        time_op!("lora", "bwd dx 16->256 f32 (+=)", 0, 4, env.gemm_bf16_to_f32(false, false, rows, D_MODEL, LORA_RANK, 1.0, &r_bf, &w_rd, 1.0, &mut y_f).unwrap());
        time_op!("lora", "bwd dA 16x256", 0, 4, env.gemm_bf16_to_f32(true, false, LORA_RANK, D_MODEL, rows, 1.0, &r_bf, &x_bf, 1.0, &mut g_rd).unwrap());

        // --- Attention ---
        time_op!("attn", "fa2 fwd", 1, 0, kernels.entity_fa2_fwd_bf16(&env, &x_bf, &kv_bf, &kv2_bf, &mask, &mut y_bf, &mut lse, None, b, H_Q, H_KV, scale).unwrap());
        time_op!("attn", "fa2 bwd", 1, 0, kernels.entity_fa2_bwd_dq_dkdv_bf16(&env, &x_bf, &kv_bf, &kv2_bf, &y_bf, &x_bf, &lse, &mask, &mut y2_bf, &mut kv_out, &mut kv_out2, b, H_Q, H_KV, scale).unwrap());

        // --- Elementwise / norm kernels ---
        time_op!("elem", "fwd rmsnorm+mask->bf16", 1, 0, ops.fused_rmsnorm_mask_to_bf16_train(&env, &x_f, &wn, &mask, &mut y_bf, &mut inv_rms, rows, RMS_EPS).unwrap());
        time_op!("elem", "fwd attn_post->ffn_in", 1, 0, ops.fused_attn_post_to_ffn_in_train(&env, &x_f, &x2_f, &wn, &wn, &mask, &mut y_f, &mut y_bf, &mut inv_rms, &mut inv_rms2, rows, 1.0, RMS_EPS).unwrap());
        time_op!("elem", "fwd swiglu bf16", 1, 0, kernels.swiglu_fwd_bf16(&env, &ff_bf, &ff2_bf, &mut ff_out, rows * D_FF).unwrap());
        time_op!("elem", "fwd rmsnorm+resid+mask", 1, 0, ops.fused_rmsnorm_resid_mask_train(&env, &x_f, &x2_f, &wn, &mask, &mut y_f, &mut inv_rms, rows, 1.0, RMS_EPS).unwrap());
        time_op!("elem", "bwd memcpy dy", 1, 0, env.stream.memcpy_dtod(&x_f, &mut y_f).unwrap());
        time_op!("elem", "bwd token mask f32", 3, 0, ops.apply_token_mask_f32(&env, &mut y_f, &mask, rows, D_MODEL).unwrap());
        time_op!("elem", "bwd rmsnorm fused (dx+dw)", 4, 0, kernels.rmsnorm_bwd_fused(&env, &x_f, &x2_f, &wn, &inv_rms, &mut y_f, &mut g_n, rows, D_MODEL).unwrap());
        time_op!("elem", "bwd f32->bf16", 3, 0, kernels.f32_to_bf16(&env, &x_f, &mut y_bf, rows * D_MODEL).unwrap());
        time_op!("elem", "bwd swiglu bf16", 1, 0, kernels.swiglu_bwd_bf16(&env, &ff_bf, &ff2_bf, &ff_bf, &mut ff_out, &mut ff_out2, rows * D_FF).unwrap());
        time_op!("elem", "bwd add_resid+mask", 2, 0, ops.fused_add_resid_mask_f32(&env, &x_f, &x2_f, &mask, &mut y2_f, rows, D_MODEL).unwrap());

        // RMSNorm dW reduction block shape, interleaved best-of sweep.
        {
            let shapes = [(32u32, 32u32), (16, 64), (8, 128), (8, 64)];
            let mut best = [f64::INFINITY; 4];
            for _ in 0..reps {
                for (i, &(cx, ly)) in shapes.iter().enumerate() {
                    kernels.set_rmsnorm_dw_tile(cx, ly).unwrap();
                    env.sync().unwrap();
                    let t0 = Instant::now();
                    for _ in 0..iters {
                        kernels.rmsnorm_bwd(&env, &x_f, &x2_f, &wn, &inv_rms, &mut y_f, &mut g_n, rows, D_MODEL).unwrap();
                    }
                    env.sync().unwrap();
                    best[i] = best[i].min(t0.elapsed().as_secs_f64() * 1e3 / iters as f64);
                }
            }
            kernels.set_rmsnorm_dw_tile(16, 64).unwrap();
            print!("[rmsnorm_bwd dx+dw, dW block shape sweep]");
            for (i, &(cx, ly)) in shapes.iter().enumerate() {
                print!(" {cx}x{ly}: {:.4} ms |", best[i]);
            }
            println!();
        }
        // Fused RMSNorm backward (one pass over dy/x) vs the separate dx+dw kernels, rpb sweep.
        {
            let rpbs = [16u32, 32, 64];
            let mut best_fused = [f64::INFINITY; 3];
            let mut best_sep = f64::INFINITY;
            for _ in 0..reps {
                env.sync().unwrap();
                let t0 = Instant::now();
                for _ in 0..iters {
                    kernels.rmsnorm_bwd(&env, &x_f, &x2_f, &wn, &inv_rms, &mut y_f, &mut g_n, rows, D_MODEL).unwrap();
                }
                env.sync().unwrap();
                best_sep = best_sep.min(t0.elapsed().as_secs_f64() * 1e3 / iters as f64);
                for (i, &rpb) in rpbs.iter().enumerate() {
                    kernels.set_rmsnorm_fused_rpb(rpb).unwrap();
                    env.sync().unwrap();
                    let t0 = Instant::now();
                    for _ in 0..iters {
                        kernels.rmsnorm_bwd_fused(&env, &x_f, &x2_f, &wn, &inv_rms, &mut y_f, &mut g_n, rows, D_MODEL).unwrap();
                    }
                    env.sync().unwrap();
                    best_fused[i] = best_fused[i].min(t0.elapsed().as_secs_f64() * 1e3 / iters as f64);
                }
            }
            kernels.set_rmsnorm_fused_rpb(32).unwrap();
            print!("[rmsnorm_bwd separate vs fused] separate(16x64 tile): {best_sep:.4} ms |");
            for (i, &rpb) in rpbs.iter().enumerate() {
                print!(" fused rpb{rpb}: {:.4} ms |", best_fused[i]);
            }
            println!();
        }

        println!("\n=== per-op cost at rows = {rows} (mb {b} x {N_TOKENS} tokens), ms per call, best of {reps} x {iters} queued calls ===");
        let mut group_tot: std::collections::BTreeMap<&str, (f64, f64)> = Default::default();
        for (g, name, ms, calls, lcalls) in &rows_out {
            println!("  {g:<5} {name:<28} {ms:8.4} ms  x{calls:<2} per block  x{lcalls:<2} extra per LoRA block");
            let e = group_tot.entry(g).or_insert((0.0, 0.0));
            e.0 += ms * calls;
            e.1 += ms * lcalls;
        }
        let plain: f64 = group_tot.values().map(|v| v.0).sum();
        let lora_extra: f64 = group_tot.values().map(|v| v.1).sum();
        println!("--- one block, forward + backward ---");
        for (g, (p, l)) in &group_tot {
            println!("  {g:<5} {p:8.3} ms plain  +{l:7.3} ms LoRA extra");
        }
        // K = 2: 2 prelude + 4 loop (LoRA) block passes; the coda is ego-query cross-attention.
        let est = 6.0 * plain + 4.0 * lora_extra;
        println!(
            "--- estimate for K = 2 trunk (6 full block passes, 4 with LoRA): {est:.1} ms/minibatch | main GEMM {:.0}% | LoRA GEMM {:.0}% | attention {:.0}% | elementwise {:.0}% ---",
            100.0 * 6.0 * group_tot["gemm"].0 / est,
            100.0 * 4.0 * group_tot["lora"].1 / est,
            100.0 * 6.0 * group_tot["attn"].0 / est,
            100.0 * 6.0 * group_tot["elem"].0 / est,
        );
    }

    /// Interleaved full-model A/B: the BF16 training forward+backward with the fused RMSNorm
    /// backward vs the separate dx+dw kernels, same process, best-of-N. Controls for desktop-GPU
    /// contention that makes separate-process e2e runs unreliable at the 10-20% level.
    /// Run with `cargo test --release -p thrive-brain bench_rmsnorm_fullmodel -- --ignored --nocapture`.
    #[test]
    #[ignore = "benchmark"]
    fn bench_rmsnorm_fused_vs_separate_fullmodel() {
        let env = CudaEnv::new_required(0).expect("CUDA RTX 3060 required");
        let kernels = KernelBank::new(&env).expect("KernelBank");
        let mut brain = GpuBrain::new_random(&env, &kernels, 0xF0_5ED, PrecisionMode::Bf16TensorCore)
            .expect("GpuBrain");
        let world = make_test_world();
        let obs_one = build_canonical_observation(&world, 1, None, &ObsContext::default());
        let (mb, k_run) = (384usize, 2usize);
        let batch = BrainInputBatch::from_observations(
            &env, &vec![obs_one; mb], &vec![0.0_f32; mb * D_MODEL], &vec![8.0_f32 / 120.0; mb],
        ).unwrap();
        let act_dt = env.alloc_f32(mb * WORLD_AUX_DIM).unwrap();
        let d_ah = env.alloc_f32(mb * ACTOR_OUT).unwrap();
        let d_ag = env.alloc_f32(mb * ACTOR_OUT).unwrap();
        let d_cp = env.alloc_f32(mb * CRITIC_BINS).unwrap();
        let d_cc = env.alloc_f32(mb * CRITIC_BINS).unwrap();
        let d_wm = env.alloc_f32(mb * WORLD_PRED_DIM).unwrap();
        let mut sc = TrainScratch::new(&env, mb, k_run).unwrap();
        let mut step = |sc: &mut TrainScratch, fused: bool, iters: usize| -> f64 {
            kernels.set_rmsnorm_use_fused(fused);
            env.sync().unwrap();
            let t0 = Instant::now();
            for _ in 0..iters {
                brain.forward_train_scratch(&env, &kernels, &batch, k_run, sc).unwrap();
                brain.forward_wm_scratch(&env, &act_dt, sc).unwrap();
                brain.backward_wm_scratch(&env, &kernels, &d_wm, sc).unwrap();
                let hg = BrainHeadGradients {
                    d_actor_h: Some(&d_ah), d_actor_g: Some(&d_ag),
                    d_critic_proxy_logits: Some(&d_cp), d_critic_canon_logits: Some(&d_cc),
                    d_veto_ponder: None, d_h_ego_extra: None, d_z_t_extra: None,
                    actor_h_trunk_scale: Some(0.0), critic_trunk_scale: Some(0.25), wm_trunk_scale: Some(0.15),
                };
                brain.backward_train_scratch(&env, &kernels, &batch, sc, &hg, true).unwrap();
            }
            env.sync().unwrap();
            t0.elapsed().as_secs_f64() * 1e3 / iters as f64
        };
        for f in [false, true, false, true] { step(&mut sc, f, 3); }
        let median = |v: &mut Vec<f64>| { v.sort_by(|a,b| a.partial_cmp(b).unwrap()); v[v.len()/2] };
        let (mut sep, mut fus) = (Vec::new(), Vec::new());
        for _ in 0..15 {
            sep.push(step(&mut sc, false, 6));
            fus.push(step(&mut sc, true, 6));
        }
        kernels.set_rmsnorm_use_fused(true);
        let (ms, mf) = (median(&mut sep), median(&mut fus));
        println!(
            "[BENCH full-model fwd+bwd mb={mb} K={k_run}] separate RMSNorm: median {ms:.2} ms (min {:.2}) | fused: median {mf:.2} ms (min {:.2}) | speedup x{:.3} | {:.0} -> {:.0} samples/s",
            sep[0], fus[0], ms / mf, mb as f64 / (ms * 1e-3), mb as f64 / (mf * 1e-3),
        );
    }

    #[test]
    fn train_scratch_bf16_gradient_parity_and_throughput() {
        let env = CudaEnv::new_required(0).expect("CUDA RTX 3060 required");
        let kernels = KernelBank::new(&env).expect("KernelBank");
        let mut brain = GpuBrain::new_random(&env, &kernels, 0x7A1A_5C, PrecisionMode::Bf16TensorCore)
            .expect("GpuBrain");

        let world = make_test_world();
        let obs_one = build_canonical_observation(&world, 1, None, &ObsContext::default());
        let b = 32usize;
        let obs = vec![obs_one.clone(); b];
        let mut rng = SplitMix64::new(42);
        let z_prev: Vec<f32> = (0..b * D_MODEL).map(|_| (rng.next_f32() - 0.5) * 0.4).collect();
        let dt_e = vec![8.0_f32 / 120.0; b];
        let batch = BrainInputBatch::from_observations(&env, &obs, &z_prev, &dt_e).unwrap();
        let act_dt_h: Vec<f32> = (0..b * WORLD_AUX_DIM).map(|_| rng.next_f32() - 0.5).collect();
        let act_dt = env.stream.clone_htod(&act_dt_h).unwrap();
        let d_ah = env.stream.clone_htod(&(0..b * ACTOR_OUT).map(|_| rng.next_f32() - 0.5).collect::<Vec<_>>()).unwrap();
        let d_ag = env.stream.clone_htod(&(0..b * ACTOR_OUT).map(|_| rng.next_f32() - 0.5).collect::<Vec<_>>()).unwrap();
        let d_cp = env.stream.clone_htod(&(0..b * CRITIC_BINS).map(|_| rng.next_f32() - 0.5).collect::<Vec<_>>()).unwrap();
        let d_cc = env.stream.clone_htod(&(0..b * CRITIC_BINS).map(|_| rng.next_f32() - 0.5).collect::<Vec<_>>()).unwrap();
        let d_wm = env.stream.clone_htod(&(0..b * WORLD_PRED_DIM).map(|_| rng.next_f32() - 0.5).collect::<Vec<_>>()).unwrap();

        let mut sc = TrainScratch::new(&env, b, 2).unwrap();
        for k_run in [1usize, 2usize] {
            // Reference forward/backward
            brain.params.zero_grad(&env, &brain.ops).unwrap();
            let tr = brain.forward(&env, &kernels, &batch, LoopControl::fixed(k_run)).unwrap();
            let wm_tr = brain.forward_world_model(&env, &kernels, &tr.h_ego, &act_dt, b).unwrap();
            let dh_wm = brain.backward_world_model(&env, &kernels, &wm_tr, &d_wm).unwrap();
            let hg_ref = BrainHeadGradients {
                d_actor_h: Some(&d_ah),
                d_actor_g: Some(&d_ag),
                d_critic_proxy_logits: Some(&d_cp),
                d_critic_canon_logits: Some(&d_cc),
                d_veto_ponder: None,
                d_h_ego_extra: Some(&dh_wm),
                d_z_t_extra: None,
                actor_h_trunk_scale: Some(0.0),
                critic_trunk_scale: Some(0.25),
                wm_trunk_scale: Some(0.15),
            };
            let _ = brain.backward(&env, &kernels, &batch, &tr, &hg_ref).unwrap();
            let ref_g = env.stream.clone_dtoh(&brain.params.grad_f32).unwrap();
            let ref_ag = env.stream.clone_dtoh(&tr.actor_g_out).unwrap();
            drop(tr);
            drop(wm_tr);
            drop(dh_wm);

            // Zero-alloc TrainScratch forward/backward
            brain.params.zero_grad(&env, &brain.ops).unwrap();
            brain.forward_train_scratch(&env, &kernels, &batch, k_run, &mut sc).unwrap();
            brain.forward_wm_scratch(&env, &act_dt, &mut sc).unwrap();
            brain.backward_wm_scratch(&env, &kernels, &d_wm, &mut sc).unwrap();
            let hg_sc = BrainHeadGradients {
                d_actor_h: Some(&d_ah),
                d_actor_g: Some(&d_ag),
                d_critic_proxy_logits: Some(&d_cp),
                d_critic_canon_logits: Some(&d_cc),
                d_veto_ponder: None,
                d_h_ego_extra: None,
                d_z_t_extra: None,
                actor_h_trunk_scale: Some(0.0),
                critic_trunk_scale: Some(0.25),
                wm_trunk_scale: Some(0.15),
            };
            brain.backward_train_scratch(&env, &kernels, &batch, &mut sc, &hg_sc, true).unwrap();
            let sc_g = env.stream.clone_dtoh(&brain.params.grad_f32).unwrap();
            let sc_ag = env.stream.clone_dtoh(&sc.actor_g.out).unwrap();

            let max_ag = ref_ag.iter().zip(&sc_ag).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max);
            let mut dot = 0.0f64;
            let mut n1 = 0.0f64;
            let mut n2 = 0.0f64;
            for (&x, &y) in ref_g.iter().zip(&sc_g) {
                assert!(y.is_finite(), "non-finite TrainScratch grad at K={k_run}");
                dot += x as f64 * y as f64;
                n1 += (x as f64).powi(2);
                n2 += (y as f64).powi(2);
            }
            let cos = dot / (n1.sqrt() * n2.sqrt() + 1e-12);
            let norm_ratio = n2.sqrt() / (n1.sqrt() + 1e-12);
            println!(
                "[TrainScratch parity K={k_run}] actor_g_max_diff={max_ag:.5} | grad_cos={cos:.6} | norm_ratio={norm_ratio:.5}"
            );
            assert!(cos > 0.997, "TrainScratch K={k_run} grad cosine too low: {cos}");
            assert!((0.98..=1.02).contains(&norm_ratio), "TrainScratch K={k_run} norm ratio mismatch: {norm_ratio}");
        }

        // Benchmark mb=512 K=1 zero-alloc TrainScratch throughput!
        let bm = 512usize;
        let obs_bm = vec![obs_one; bm];
        let z_bm = vec![0.0_f32; bm * D_MODEL];
        let dt_bm = vec![8.0_f32 / 120.0; bm];
        let batch_bm = BrainInputBatch::from_observations(&env, &obs_bm, &z_bm, &dt_bm).unwrap();
        let d_ah_bm = env.alloc_f32(bm * ACTOR_OUT).unwrap();
        let d_ag_bm = env.alloc_f32(bm * ACTOR_OUT).unwrap();
        let d_cp_bm = env.alloc_f32(bm * CRITIC_BINS).unwrap();
        let d_cc_bm = env.alloc_f32(bm * CRITIC_BINS).unwrap();
        let hg_bm = BrainHeadGradients {
            d_actor_h: Some(&d_ah_bm),
            d_actor_g: Some(&d_ag_bm),
            d_critic_proxy_logits: Some(&d_cp_bm),
            d_critic_canon_logits: Some(&d_cc_bm),
            d_veto_ponder: None,
            d_h_ego_extra: None,
            d_z_t_extra: None,
            actor_h_trunk_scale: Some(0.0),
            critic_trunk_scale: Some(0.25),
            wm_trunk_scale: Some(0.15),
        };
        let mut sc_bm = TrainScratch::new(&env, bm, 1).unwrap();
        brain.forward_train_scratch(&env, &kernels, &batch_bm, 1, &mut sc_bm).unwrap();
        brain.backward_train_scratch(&env, &kernels, &batch_bm, &mut sc_bm, &hg_bm, false).unwrap();
        env.sync().unwrap();

        let iters = 15;
        let t0 = Instant::now();
        for _ in 0..iters {
            brain.forward_train_scratch(&env, &kernels, &batch_bm, 1, &mut sc_bm).unwrap();
            brain.backward_train_scratch(&env, &kernels, &batch_bm, &mut sc_bm, &hg_bm, false).unwrap();
        }
        env.sync().unwrap();
        let ms_tot = t0.elapsed().as_secs_f64() * 1e3 / iters as f64;
        println!(
            "[TrainScratch BENCH mb=512 K=1] fwd+bwd={ms_tot:.2}ms (212 mb = {:.2}s, {:.0} train_ev/s)",
            212.0 * ms_tot / 1e3,
            bm as f64 / (ms_tot * 1e-3)
        );
    }

    #[test]
    fn fast_path_adversarial_parity_and_static_audit() {
        // Static audit on brain_ops.cu: strictly header-free and atomic-free.
        let src = crate::ops::BRAIN_OPS_CU;
        assert!(!src.contains("#include"), "brain_ops.cu contains forbidden #include");
        for tok in [
            "atomicAdd", "atomicSub", "atomicExch", "atomicMin", "atomicMax", "atomicCAS",
            "atomicOr", "atomicAnd", "atomicXor",
        ] {
            assert!(!src.contains(tok), "brain_ops.cu contains forbidden token '{tok}'");
        }

        let env = CudaEnv::new_required(0).expect("RTX 3060 required");
        let kernels = KernelBank::new(&env).expect("KernelBank");
        let mut brain = GpuBrain::new_random(&env, &kernels, 1337, PrecisionMode::Bf16TensorCore).unwrap();
        let layout = brain.params.layout.clone();

        // Activate NON-ZERO LoRA B weights and NON-ZERO Inkling g1/g2 so every branch is exercised!
        let mut w_host = env.stream.clone_dtoh(&brain.params.w_f32).unwrap();
        let mut rng = SplitMix64::new(9001);
        for k in 0..3 {
            for sl in [layout.inkling_g1[k], layout.inkling_g2[k]] {
                for v in &mut w_host[sl.range()] {
                    *v = (rng.next_f32() - 0.5) * 0.3;
                }
            }
            for l in 0..2 {
                let ll = &layout.lora[k][l];
                for sl in [ll.q_a, ll.q_b, ll.k_a, ll.k_b, ll.v_a, ll.v_b, ll.o_a, ll.o_b] {
                    for v in &mut w_host[sl.range()] {
                        *v = (rng.next_f32() - 0.5) * 0.12;
                    }
                }
            }
        }
        brain.params.w_f32 = env.stream.clone_htod(&w_host).unwrap();
        kernels
            .f32_to_bf16(&env, &brain.params.w_f32, &mut brain.params.w_bf16, layout.total_params)
            .unwrap();

        // Build heterogeneous adversarial batch covering:
        // len=0 (all masked), len=1, len=5 with ego_mask=0, len=16, len=17 (1v1), len=19 (2v2),
        // len=21 (3v3), len=25 with ego_mask=0, len=32 (all valid).
        let specs = [
            (0usize, false),
            (1, true),
            (5, false),
            (16, true),
            (17, true),
            (19, true),
            (21, true),
            (25, false),
            (32, true),
            (19, true),
            (17, true),
            (13, true),
        ];
        let b = specs.len();
        let mut x_h = vec![0.0f32; b * N_TOKENS * ENC_IN_DIM];
        let mut ty_h = vec![0u32; b * N_TOKENS];
        let mut mk_h = vec![0u32; b * N_TOKENS];
        for (bi, &(len, ego_ok)) in specs.iter().enumerate() {
            let mut placed = 0usize;
            if ego_ok && len > 0 {
                mk_h[bi * N_TOKENS] = 1;
                ty_h[bi * N_TOKENS] = 0;
                placed = 1;
            }
            for t in 1..N_TOKENS {
                if placed < len && (t % 2 == 1 || placed + (N_TOKENS - t) <= len) {
                    mk_h[bi * N_TOKENS + t] = 1;
                    ty_h[bi * N_TOKENS + t] = ((t + bi) % 7) as u32; // leave type 7 empty to test empty bucket!
                    placed += 1;
                }
            }
            assert_eq!(placed, len);
            for t in 0..N_TOKENS {
                for j in 0..ENC_IN_DIM {
                    x_h[(bi * N_TOKENS + t) * ENC_IN_DIM + j] = (rng.next_f32() - 0.5) * 0.8;
                }
            }
        }
        let z_prev: Vec<f32> = (0..b * D_MODEL).map(|_| (rng.next_f32() - 0.5) * 0.5).collect();
        let dt_e = vec![8.0f32 / 120.0; b];
        let batch = BrainInputBatch {
            batch_size: b,
            x_in: env.stream.clone_htod(&x_h).unwrap(),
            entity_types: env.stream.clone_htod(&ty_h).unwrap(),
            valid_mask: env.stream.clone_htod(&mk_h).unwrap(),
            z_prev: env.stream.clone_htod(&z_prev).unwrap(),
            dt_e: env.stream.clone_htod(&dt_e).unwrap(),
            mirror_flags: vec![false; b],
        };
        let d_ah = env.stream.clone_htod(&(0..b * ACTOR_OUT).map(|_| rng.next_f32() - 0.5).collect::<Vec<_>>()).unwrap();
        let d_ag = env.stream.clone_htod(&(0..b * ACTOR_OUT).map(|_| rng.next_f32() - 0.5).collect::<Vec<_>>()).unwrap();
        let d_cp = env.stream.clone_htod(&(0..b * CRITIC_BINS).map(|_| rng.next_f32() - 0.5).collect::<Vec<_>>()).unwrap();
        let d_cc = env.stream.clone_htod(&(0..b * CRITIC_BINS).map(|_| rng.next_f32() - 0.5).collect::<Vec<_>>()).unwrap();
        let d_vp = env.stream.clone_htod(&(0..b * VETO_OUT).map(|_| rng.next_f32() - 0.5).collect::<Vec<_>>()).unwrap();
        let hg = BrainHeadGradients {
            d_actor_h: Some(&d_ah),
            d_actor_g: Some(&d_ag),
            d_critic_proxy_logits: Some(&d_cp),
            d_critic_canon_logits: Some(&d_cc),
            d_veto_ponder: Some(&d_vp),
            d_h_ego_extra: None,
            d_z_t_extra: None,
            actor_h_trunk_scale: Some(0.5),
            critic_trunk_scale: Some(0.25),
            wm_trunk_scale: None,
        };

        let cos_nr = |a: &[f32], c: &[f32]| -> (f64, f64) {
            let (mut dot, mut na, mut nc) = (0.0f64, 0.0f64, 0.0f64);
            for (&x, &y) in a.iter().zip(c) {
                assert!(y.is_finite(), "non-finite grad detected");
                dot += (x as f64) * (y as f64);
                na += (x as f64) * (x as f64);
                nc += (y as f64) * (y as f64);
            }
            if na < 1e-24 && nc < 1e-24 {
                return (1.0, 1.0);
            }
            (dot / (na.sqrt() * nc.sqrt()).max(1e-30), nc.sqrt() / na.sqrt().max(1e-30))
        };

        let mut sc = TrainScratch::new(&env, b, 3).unwrap();
        sc.enable_bf16_branch(&env, true).unwrap();

        for k_run in [1usize, 2, 3] {
            // Strict FP32 reference (accumulated twice to also verify gradient accumulation!).
            brain.precision = PrecisionMode::F32Strict;
            brain.params.zero_grad(&env, &brain.ops).unwrap();
            let tr = brain.forward(&env, &kernels, &batch, LoopControl::fixed(k_run)).unwrap();
            let _ = brain.backward(&env, &kernels, &batch, &tr, &hg).unwrap();
            let _ = brain.backward(&env, &kernels, &batch, &tr, &hg).unwrap();
            let ref_g = env.stream.clone_dtoh(&brain.params.grad_f32).unwrap();
            let ref_ag = env.stream.clone_dtoh(&tr.actor_g_out).unwrap();
            drop(tr);

            brain.precision = PrecisionMode::Bf16TensorCore;
            for &(label, xattn, abs, bf16_br, f16m) in &[
                ("bf16_self_f32br", false, false, false, FfnF16Mode::Off),
                ("bf16_xstd_f32br", true, false, false, FfnF16Mode::Off),
                ("bf16_xabs_f32br", true, true, false, FfnF16Mode::Off),
                ("f16_self_bf16o", false, false, true, FfnF16Mode::All),
                ("f16_xstd_bf16o", true, false, true, FfnF16Mode::All),
                ("f16_xabs_bf16o", true, true, true, FfnF16Mode::All),
            ] {
                sc.coda_cross = xattn;
                sc.coda_absorbed = abs;
                sc.bf16_branch = bf16_br;
                sc.ffn_f16_mode = f16m;
                brain.params.zero_grad(&env, &brain.ops).unwrap();
                brain.forward_train_scratch(&env, &kernels, &batch, k_run, &mut sc).unwrap();
                brain.backward_train_scratch(&env, &kernels, &batch, &mut sc, &hg, false).unwrap();
                brain.backward_train_scratch(&env, &kernels, &batch, &mut sc, &hg, false).unwrap();
                let g = env.stream.clone_dtoh(&brain.params.grad_f32).unwrap();
                let ag = env.stream.clone_dtoh(&sc.actor_g.out).unwrap();
                let (c_all, nr_all) = cos_nr(&ref_g, &g);
                let ag_max = ref_ag.iter().zip(&ag).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max);

                // Check critical individual tensors incl. LoRA A/B, Inkling g1/g2, GLM, encoder, coda.
                let mut worst_name = "";
                let mut worst_cos = 1.0f64;
                let checks: Vec<(&str, std::ops::Range<usize>)> = vec![
                    ("enc_w", layout.enc_w.range()),
                    ("enc_b", layout.enc_b.range()),
                    ("enc_norm", layout.enc_norm.range()),
                    ("type_embed", layout.type_embed.range()),
                    ("pre0.w_gate", layout.prelude[0].w_gate.range()),
                    ("pre0.w_up", layout.prelude[0].w_up.range()),
                    ("pre1.w_down", layout.prelude[1].w_down.range()),
                    ("loop0.w_q", layout.loop_blocks[0].w_q.range()),
                    ("loop1.w_o", layout.loop_blocks[1].w_o.range()),
                    ("lora0.q_a", layout.lora[0][0].q_a.range()),
                    ("lora0.q_b", layout.lora[0][0].q_b.range()),
                    ("lora0.k_a", layout.lora[0][0].k_a.range()),
                    ("lora0.v_b", layout.lora[0][0].v_b.range()),
                    ("lora0.o_a", layout.lora[0][0].o_a.range()),
                    ("lora0.o_b", layout.lora[0][0].o_b.range()),
                    ("inkling_g1[0]", layout.inkling_g1[0].range()),
                    ("inkling_g2[0]", layout.inkling_g2[0].range()),
                    ("glm_w", layout.glm_w.range()),
                    ("glm_b", layout.glm_b.range()),
                    ("coda.w_q", layout.coda.w_q.range()),
                    ("coda.w_k", layout.coda.w_k.range()),
                    ("coda.w_v", layout.coda.w_v.range()),
                ];
                for (name, rg) in checks {
                    let (cc, _) = cos_nr(&ref_g[rg.clone()], &g[rg]);
                    if cc < worst_cos {
                        worst_cos = cc;
                        worst_name = name;
                    }
                }
                if k_run >= 2 {
                    for kk in 1..k_run {
                        for (nm, rg) in [
                            ("inkling_g1[k]", layout.inkling_g1[kk].range()),
                            ("inkling_g2[k]", layout.inkling_g2[kk].range()),
                            ("lora[k].q_a", layout.lora[kk][1].q_a.range()),
                            ("lora[k].o_b", layout.lora[kk][1].o_b.range()),
                        ] {
                            let (cc, _) = cos_nr(&ref_g[rg.clone()], &g[rg]);
                            if cc < worst_cos {
                                worst_cos = cc;
                                worst_name = nm;
                            }
                        }
                    }
                }
                // inkling_g2[0] must be strictly 0 because m_prev[0] == 0.
                assert!(g[layout.inkling_g2[0].range()].iter().all(|&v| v == 0.0));
                println!(
                    "[adv K={k_run} {label:16}] cos={c_all:.6} nr={nr_all:.5} ag_max={ag_max:.4e} | worst={worst_name}({worst_cos:.6})"
                );
                assert!(c_all > 0.999, "K={k_run} {label} cos={c_all}");
                assert!((0.99..=1.01).contains(&nr_all), "K={k_run} {label} nr={nr_all}");
                assert!(worst_cos > 0.995, "K={k_run} {label} worst tensor {worst_name} cos={worst_cos}");
            }

            // InferScratch parity (unmerged + pre-merged).
            let mut merged = MergedLoopWeights::new(&env).unwrap();
            merged.refresh_from_brain(&env, &kernels, &brain, k_run).unwrap();
            let mut isc = InferScratch::new(&env, b).unwrap();
            for &(label, abs, bf16_br, f16e, use_m) in &[
                ("inf_bf16_std", false, false, false, false),
                ("inf_bf16_abs", true, false, false, false),
                ("inf_bf16_abs_m", true, false, false, true),
                ("inf_f16_abs", true, true, true, false),
                ("inf_f16_abs_m", true, true, true, true),
            ] {
                isc.coda_absorbed = abs;
                isc.bf16_branch = bf16_br;
                isc.ffn_f16_enabled = f16e;
                if use_m {
                    brain.forward_infer_merged(&env, &kernels, &merged, &batch, k_run, true, &mut isc).unwrap();
                } else {
                    brain.forward_infer(&env, &kernels, &batch, k_run, &mut isc).unwrap();
                }
                let ag = env.stream.clone_dtoh(&isc.actor_g_out).unwrap();
                let diff = ref_ag.iter().zip(&ag).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max);
                assert!(diff < 0.02, "K={k_run} {label} infer diff={diff}");
            }
        }

        // All-masked edge case (n_valid == 0): must match strict FP32 cleanly without NaNs or launch errors!
        let zero_batch = BrainInputBatch {
            batch_size: b,
            x_in: batch.x_in,
            entity_types: batch.entity_types,
            valid_mask: env.alloc_u32(b * N_TOKENS).unwrap(),
            z_prev: batch.z_prev,
            dt_e: batch.dt_e,
            mirror_flags: vec![false; b],
        };
        brain.precision = PrecisionMode::F32Strict;
        brain.params.zero_grad(&env, &brain.ops).unwrap();
        let tr0 = brain.forward(&env, &kernels, &zero_batch, LoopControl::fixed(2)).unwrap();
        let _ = brain.backward(&env, &kernels, &zero_batch, &tr0, &hg).unwrap();
        let ref0 = env.stream.clone_dtoh(&brain.params.grad_f32).unwrap();
        brain.precision = PrecisionMode::Bf16TensorCore;
        sc.coda_cross = true;
        sc.coda_absorbed = true;
        sc.bf16_branch = true;
        sc.ffn_f16_mode = FfnF16Mode::All;
        brain.params.zero_grad(&env, &brain.ops).unwrap();
        brain.forward_train_scratch(&env, &kernels, &zero_batch, 2, &mut sc).unwrap();
        assert_eq!(sc.n_valid, 0);
        brain.backward_train_scratch(&env, &kernels, &zero_batch, &mut sc, &hg, false).unwrap();
        let g0 = env.stream.clone_dtoh(&brain.params.grad_f32).unwrap();
        let (c0, nr0) = cos_nr(&ref0, &g0);
        assert!(c0 > 0.99999 && (0.999..=1.001).contains(&nr0), "n_valid=0 mismatch: cos={c0} nr={nr0}");
        let mut isc0 = InferScratch::new(&env, b).unwrap();
        brain.forward_infer(&env, &kernels, &zero_batch, 2, &mut isc0).unwrap();
        let ag0_ref = env.stream.clone_dtoh(&tr0.actor_g_out).unwrap();
        let ag0_inf = env.stream.clone_dtoh(&isc0.actor_g_out).unwrap();
        let d0 = ag0_ref.iter().zip(&ag0_inf).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max);
        assert!(d0 < 1e-2, "n_valid=0 infer diff={d0}");
        println!("[adv n_valid=0] grad_cos={c0:.7} nr={nr0:.6} infer_max_diff={d0:.4e} PASS");
    }

    #[test]
    #[ignore = "benchmark"]
    fn bench_fast_learner_ab() {
        let env = CudaEnv::new_required(0).expect("RTX 3060 required");
        let kernels = KernelBank::new(&env).expect("KernelBank");
        let mut brain = GpuBrain::new_random(&env, &kernels, 2026, PrecisionMode::Bf16TensorCore).unwrap();
        let mut rng = SplitMix64::new(777);

        let make_batch = |b: usize, mode: &str, rng: &mut SplitMix64| -> (BrainInputBatch, f64) {
            let mut x_h = vec![0.0f32; b * N_TOKENS * ENC_IN_DIM];
            let mut ty_h = vec![0u32; b * N_TOKENS];
            let mut mk_h = vec![0u32; b * N_TOKENS];
            let mut tot_v = 0usize;
            for bi in 0..b {
                let len = match mode {
                    "s3_mix" => {
                        // S3 exact mix: 70% 2v2 (19), 20% 1v1 (17), 10% 3v3 (21) => mean 18.8/32
                        let p = bi % 10;
                        if p < 2 { 17 } else if p < 9 { 19 } else { 21 }
                    }
                    "s3_fov" => {
                        // Realistic 110-deg FOV occlusion (~14/32 valid)
                        11 + (bi % 7)
                    }
                    _ => 32,
                };
                tot_v += len;
                for t in 0..len {
                    mk_h[bi * N_TOKENS + t] = 1;
                    ty_h[bi * N_TOKENS + t] = if t == 0 {
                        0
                    } else if t == 1 {
                        1
                    } else if t < 7 {
                        2 + ((t % 2) as u32)
                    } else {
                        4 + ((t % 3) as u32)
                    };
                }
            }
            for v in x_h.iter_mut().step_by(7) {
                *v = (rng.next_f32() - 0.5) * 0.5;
            }
            let z_prev = vec![0.05f32; b * D_MODEL];
            let dt_e = vec![8.0f32 / 120.0; b];
            (
                BrainInputBatch {
                    batch_size: b,
                    x_in: env.stream.clone_htod(&x_h).unwrap(),
                    entity_types: env.stream.clone_htod(&ty_h).unwrap(),
                    valid_mask: env.stream.clone_htod(&mk_h).unwrap(),
                    z_prev: env.stream.clone_htod(&z_prev).unwrap(),
                    dt_e: env.stream.clone_htod(&dt_e).unwrap(),
                    mirror_flags: vec![false; b],
                },
                tot_v as f64 / b as f64,
            )
        };

        let median = |v: &mut [f64]| -> f64 {
            v.sort_by(|a, b| a.total_cmp(b));
            v[v.len() / 2]
        };

        for &mb in &[256usize, 384usize] {
            let mut sc = TrainScratch::new(&env, mb, 2).unwrap();
            sc.enable_bf16_branch(&env, true).unwrap();
            let d_ah = env.alloc_f32(mb * ACTOR_OUT).unwrap();
            let d_ag = env.alloc_f32(mb * ACTOR_OUT).unwrap();
            let d_cp = env.alloc_f32(mb * CRITIC_BINS).unwrap();
            let d_cc = env.alloc_f32(mb * CRITIC_BINS).unwrap();
            let hg = BrainHeadGradients {
                d_actor_h: Some(&d_ah),
                d_actor_g: Some(&d_ag),
                d_critic_proxy_logits: Some(&d_cp),
                d_critic_canon_logits: Some(&d_cc),
                d_veto_ponder: None,
                d_h_ego_extra: None,
                d_z_t_extra: None,
                actor_h_trunk_scale: Some(0.0),
                critic_trunk_scale: Some(0.25),
                wm_trunk_scale: None,
            };
            for &mode in &["s3_mix", "s3_fov", "dense_32"] {
                let (batch, avg_tok) = make_batch(mb, mode, &mut rng);
                let configs = [
                    ("bf16_std", false, false, FfnF16Mode::Off),
                    ("bf16_abs", true, false, FfnF16Mode::Off),
                    ("f16_abs_f32o", true, false, FfnF16Mode::All),
                    ("f16_abs_bf16o", true, true, FfnF16Mode::All),
                ];
                let mut samples = vec![Vec::<f64>::new(); configs.len()];
                // Warmup all configs once.
                for &(_, abs, bf16_br, fm) in &configs {
                    sc.coda_cross = true;
                    sc.coda_absorbed = abs;
                    sc.bf16_branch = bf16_br;
                    sc.ffn_f16_mode = fm;
                    brain.forward_train_scratch(&env, &kernels, &batch, 2, &mut sc).unwrap();
                    brain.backward_train_scratch(&env, &kernels, &batch, &mut sc, &hg, false).unwrap();
                }
                env.sync().unwrap();
                // 7 interleaved rounds × 5 steps each to cancel GPU contention drift.
                for round in 0..7 {
                    for idx in 0..configs.len() {
                        let ci = (idx + round) % configs.len();
                        let (_, abs, bf16_br, fm) = configs[ci];
                        sc.coda_cross = true;
                        sc.coda_absorbed = abs;
                        sc.bf16_branch = bf16_br;
                        sc.ffn_f16_mode = fm;
                        env.sync().unwrap();
                        let t0 = Instant::now();
                        for _ in 0..5 {
                            brain.forward_train_scratch(&env, &kernels, &batch, 2, &mut sc).unwrap();
                            brain.backward_train_scratch(&env, &kernels, &batch, &mut sc, &hg, false).unwrap();
                        }
                        env.sync().unwrap();
                        samples[ci].push(t0.elapsed().as_secs_f64() * 1e3 / 5.0);
                    }
                }
                let base_med = median(&mut samples[0]);
                print!("[TRAIN mb={mb} K=2 {mode:8} avg_tok={avg_tok:4.1}/32]");
                for (ci, &(nm, _, _, _)) in configs.iter().enumerate() {
                    let m = median(&mut samples[ci]);
                    print!(" | {nm}={m:.2}ms ({:.3}x)", base_med / m);
                }
                println!();
            }
        }

        // Inference benchmark at b = 768 (384 arenas × 2 teams 1v1 / 2v2 fused rollout scale).
        let bi = 768usize;
        let mut merged = MergedLoopWeights::new(&env).unwrap();
        merged.refresh_from_brain(&env, &kernels, &brain, 2).unwrap();
        let mut isc = InferScratch::new(&env, bi).unwrap();
        for &mode in &["s3_mix", "dense_32"] {
            let (batch, avg_tok) = make_batch(bi, mode, &mut rng);
            let configs = [
                ("bf16_std_m", false, false, false),
                ("bf16_abs_m", true, false, false),
                ("f16_abs_f32o", true, false, true),
                ("f16_abs_bf16o", true, true, true),
            ];
            let mut samples = vec![Vec::<f64>::new(); configs.len()];
            for &(_, abs, bf16_br, f16e) in &configs {
                isc.coda_cross = true;
                isc.coda_absorbed = abs;
                isc.bf16_branch = bf16_br;
                isc.ffn_f16_enabled = f16e;
                brain.forward_infer_merged(&env, &kernels, &merged, &batch, 2, true, &mut isc).unwrap();
            }
            env.sync().unwrap();
            for round in 0..7 {
                for idx in 0..configs.len() {
                    let ci = (idx + round) % configs.len();
                    let (_, abs, bf16_br, f16e) = configs[ci];
                    isc.coda_cross = true;
                    isc.coda_absorbed = abs;
                    isc.bf16_branch = bf16_br;
                    isc.ffn_f16_enabled = f16e;
                    env.sync().unwrap();
                    let t0 = Instant::now();
                    for _ in 0..8 {
                        brain.forward_infer_merged(&env, &kernels, &merged, &batch, 2, true, &mut isc).unwrap();
                    }
                    env.sync().unwrap();
                    samples[ci].push(t0.elapsed().as_secs_f64() * 1e3 / 8.0);
                }
            }
            let base_med = median(&mut samples[0]);
            print!("[INFER b={bi} K=2 {mode:8} avg_tok={avg_tok:4.1}/32]");
            for (ci, &(nm, _, _, _)) in configs.iter().enumerate() {
                let m = median(&mut samples[ci]);
                print!(" | {nm}={m:.2}ms ({:.3}x)", base_med / m);
            }
            println!();
        }
    }

    #[test]
    fn ffn_f16_acc16_precision_including_extreme_scales_and_real_checkpoints() {
        let env = CudaEnv::new_required(0).expect("RTX 3060 required");
        let kernels = KernelBank::new(&env).expect("KernelBank");
        let mut rng = SplitMix64::new(5150);

        let build_inputs = |b: usize, rng: &mut SplitMix64| -> (BrainInputBatch, Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>) {
            let mut x_h = vec![0.0f32; b * N_TOKENS * ENC_IN_DIM];
            let mut ty_h = vec![0u32; b * N_TOKENS];
            let mut mk_h = vec![0u32; b * N_TOKENS];
            for bi in 0..b {
                let len = match bi % 5 {
                    0 => 17,
                    1 | 2 | 3 => 19,
                    _ => 21,
                };
                for t in 0..len {
                    mk_h[bi * N_TOKENS + t] = 1;
                    ty_h[bi * N_TOKENS + t] = if t == 0 { 0 } else if t == 1 { 1 } else if t < 6 { 2 + (t % 2) as u32 } else { 4 + (t % 3) as u32 };
                    for j in 0..ENC_IN_DIM {
                        x_h[(bi * N_TOKENS + t) * ENC_IN_DIM + j] = (rng.next_f32() - 0.5) * 1.4;
                    }
                }
            }
            let z_prev: Vec<f32> = (0..b * D_MODEL).map(|_| (rng.next_f32() - 0.5) * 0.5).collect();
            let dt_e = vec![8.0f32 / 120.0; b];
            let batch = BrainInputBatch {
                batch_size: b,
                x_in: env.stream.clone_htod(&x_h).unwrap(),
                entity_types: env.stream.clone_htod(&ty_h).unwrap(),
                valid_mask: env.stream.clone_htod(&mk_h).unwrap(),
                z_prev: env.stream.clone_htod(&z_prev).unwrap(),
                dt_e: env.stream.clone_htod(&dt_e).unwrap(),
                mirror_flags: vec![false; b],
            };
            let dah: Vec<f32> = (0..b * ACTOR_OUT).map(|_| rng.next_f32() - 0.5).collect();
            let dag: Vec<f32> = (0..b * ACTOR_OUT).map(|_| rng.next_f32() - 0.5).collect();
            let dcp: Vec<f32> = (0..b * CRITIC_BINS).map(|_| rng.next_f32() - 0.5).collect();
            let dcc: Vec<f32> = (0..b * CRITIC_BINS).map(|_| rng.next_f32() - 0.5).collect();
            (batch, dah, dag, dcp, dcc)
        };

        let cos_nr = |a: &[f32], c: &[f32]| -> (f64, f64) {
            let (mut dot, mut na, mut nc) = (0.0f64, 0.0f64, 0.0f64);
            for (&x, &y) in a.iter().zip(c) {
                assert!(y.is_finite(), "non-finite grad in ffn_f16 precision test!");
                dot += (x as f64) * (y as f64);
                na += (x as f64) * (x as f64);
                nc += (y as f64) * (y as f64);
            }
            if na < 1e-36 && nc < 1e-36 { return (1.0, 1.0); }
            (dot / (na.sqrt() * nc.sqrt()).max(1e-36), nc.sqrt() / na.sqrt().max(1e-36))
        };

        let eval_brain = |tag: &str, brain: &mut GpuBrain, b: usize, g_scale: f32, rng: &mut SplitMix64| {
            let layout = brain.params.layout.clone();
            let (batch, dah_b, dag_b, dcp_b, dcc_b) = build_inputs(b, rng);
            let dah = env.stream.clone_htod(&dah_b.iter().map(|v| v * g_scale).collect::<Vec<_>>()).unwrap();
            let dag = env.stream.clone_htod(&dag_b.iter().map(|v| v * g_scale).collect::<Vec<_>>()).unwrap();
            let dcp = env.stream.clone_htod(&dcp_b.iter().map(|v| v * g_scale).collect::<Vec<_>>()).unwrap();
            let dcc = env.stream.clone_htod(&dcc_b.iter().map(|v| v * g_scale).collect::<Vec<_>>()).unwrap();
            let hg = BrainHeadGradients {
                d_actor_h: Some(&dah),
                d_actor_g: Some(&dag),
                d_critic_proxy_logits: Some(&dcp),
                d_critic_canon_logits: Some(&dcc),
                d_veto_ponder: None,
                d_h_ego_extra: None,
                d_z_t_extra: None,
                actor_h_trunk_scale: Some(0.0),
                critic_trunk_scale: Some(0.25),
                wm_trunk_scale: None,
            };

            brain.precision = PrecisionMode::F32Strict;
            brain.params.zero_grad(&env, &brain.ops).unwrap();
            let tr = brain.forward(&env, &kernels, &batch, LoopControl::fixed(2)).unwrap();
            let _ = brain.backward(&env, &kernels, &batch, &tr, &hg).unwrap();
            let ref_g = env.stream.clone_dtoh(&brain.params.grad_f32).unwrap();
            let ref_ag = env.stream.clone_dtoh(&tr.actor_g_out).unwrap();
            drop(tr);

            brain.precision = PrecisionMode::Bf16TensorCore;
            let mut sc = TrainScratch::new(&env, b, 2).unwrap();
            sc.enable_bf16_branch(&env, true).unwrap();
            sc.enable_ffn_f16(&env, FfnF16Mode::FwdDx).unwrap();

            let mut bf16_ref_cos = 0.0f64;
            for &(nm, bf16_br, f16m) in &[
                ("fast_bf16_f32br", false, FfnF16Mode::Off),
                ("fast_bf16_bf16br", true, FfnF16Mode::Off),
                ("f16_fwddx_f32o", false, FfnF16Mode::FwdDx),
                ("f16_fwddx_bf16o", true, FfnF16Mode::FwdDx),
                ("f16_all_f32o", false, FfnF16Mode::All),
                ("f16_all_bf16o", true, FfnF16Mode::All),
            ] {
                sc.coda_cross = true;
                sc.coda_absorbed = true;
                sc.bf16_branch = bf16_br;
                sc.ffn_f16_mode = f16m;
                brain.params.zero_grad(&env, &brain.ops).unwrap();
                brain.forward_train_scratch(&env, &kernels, &batch, 2, &mut sc).unwrap();
                brain.backward_train_scratch(&env, &kernels, &batch, &mut sc, &hg, false).unwrap();
                let g = env.stream.clone_dtoh(&brain.params.grad_f32).unwrap();
                let ag = env.stream.clone_dtoh(&sc.actor_g.out).unwrap();
                let (c_all, nr_all) = cos_nr(&ref_g, &g);
                if nm == "fast_bf16_f32br" { bf16_ref_cos = c_all; }
                let ag_max = ref_ag.iter().zip(&ag).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max);
                let mut worst = ("", 1.0f64);
                for (tn, rg) in [
                    ("pre0.w_gate", layout.prelude[0].w_gate.range()),
                    ("pre0.w_down", layout.prelude[0].w_down.range()),
                    ("pre1.w_up", layout.prelude[1].w_up.range()),
                    ("loop0.w_gate", layout.loop_blocks[0].w_gate.range()),
                    ("loop0.w_down", layout.loop_blocks[0].w_down.range()),
                    ("loop1.w_gate", layout.loop_blocks[1].w_gate.range()),
                    ("loop1.w_down", layout.loop_blocks[1].w_down.range()),
                    ("loop0.w_q", layout.loop_blocks[0].w_q.range()),
                    ("glm_w", layout.glm_w.range()),
                    ("enc_w", layout.enc_w.range()),
                    ("coda.w_k", layout.coda.w_k.range()),
                ] {
                    let (cc, _) = cos_nr(&ref_g[rg.clone()], &g[rg]);
                    if cc < worst.1 { worst = (tn, cc); }
                }
                println!(
                    "[{tag:18} gs={g_scale:.0e} {nm:16}] cos={c_all:.6} nr={nr_all:.5} ag_max={ag_max:.4e} | worst={}({:.6})",
                    worst.0, worst.1
                );
                if f16m != FfnF16Mode::Off || !bf16_br {
                    assert!(
                        c_all > 0.998 && c_all >= bf16_ref_cos - 0.00015,
                        "{tag} {nm} cos={c_all} vs bf16_ref={bf16_ref_cos}"
                    );
                }
                assert!((0.99..=1.01).contains(&nr_all), "{tag} {nm} nr out of range: {nr_all}");
            }
        };

        // 1. Random brain at normal (1.0), tiny PPO (1e-5), and large (1e+4) gradient scales!
        let mut rand_brain = GpuBrain::new_random(&env, &kernels, 4242, PrecisionMode::Bf16TensorCore).unwrap();
        for &gs in &[1.0f32, 1e-5f32, 1e4f32] {
            eval_brain("rand_b64", &mut rand_brain, 64, gs, &mut rng);
        }

        // 2. Real trained S3 checkpoints at realistic production minibatch b=256 and PPO grad scale 1e-3!
        for &(tag, p) in &[
            ("ckpt_stable_i080", "/home/yes/mech/thrive/checkpoints/anchor_s3_fp32_stable_i0080.thrv"),
            ("ckpt_s3_i0360", "/home/yes/mech/thrive/checkpoints/anchor_s3_i0360.thrv"),
        ] {
            let path = std::path::Path::new(p);
            if path.exists() {
                let (params, _meta) = crate::checkpoint::load_bf16_checkpoint(&env, &kernels, path).unwrap();
                let mut cb = GpuBrain::from_params(&env, params, PrecisionMode::Bf16TensorCore).unwrap();
                eval_brain(tag, &mut cb, 256, 1e-3, &mut rng);
            }
        }
    }

    #[test]
    #[ignore = "benchmark"]
    fn bench_ffn_f16_ab() {
        let env = CudaEnv::new_required(0).expect("RTX 3060 required");
        let kernels = KernelBank::new(&env).expect("KernelBank");
        let mut brain = GpuBrain::new_random(&env, &kernels, 2027, PrecisionMode::Bf16TensorCore).unwrap();
        let mut rng = SplitMix64::new(888);
        let make_batch = |b: usize, mode: &str, rng: &mut SplitMix64| -> (BrainInputBatch, f64) {
            let mut x_h = vec![0.0f32; b * N_TOKENS * ENC_IN_DIM];
            let mut ty_h = vec![0u32; b * N_TOKENS];
            let mut mk_h = vec![0u32; b * N_TOKENS];
            let mut tot = 0usize;
            for bi in 0..b {
                let len = match mode {
                    "s3_mix" => { let p = bi % 10; if p < 2 { 17 } else if p < 9 { 19 } else { 21 } }
                    "s3_fov" => 11 + (bi % 7),
                    _ => 32,
                };
                tot += len;
                for t in 0..len {
                    mk_h[bi * N_TOKENS + t] = 1;
                    ty_h[bi * N_TOKENS + t] = (t % 7) as u32;
                }
            }
            for v in x_h.iter_mut().step_by(7) { *v = (rng.next_f32() - 0.5) * 0.5; }
            (
                BrainInputBatch {
                    batch_size: b,
                    x_in: env.stream.clone_htod(&x_h).unwrap(),
                    entity_types: env.stream.clone_htod(&ty_h).unwrap(),
                    valid_mask: env.stream.clone_htod(&mk_h).unwrap(),
                    z_prev: env.stream.clone_htod(&vec![0.05f32; b * D_MODEL]).unwrap(),
                    dt_e: env.stream.clone_htod(&vec![8.0f32 / 120.0; b]).unwrap(),
                    mirror_flags: vec![false; b],
                },
                tot as f64 / b as f64,
            )
        };
        let median = |v: &mut [f64]| { v.sort_by(|a, b| a.total_cmp(b)); v[v.len() / 2] };

        for &mb in &[256usize, 384usize] {
            let mut sc = TrainScratch::new(&env, mb, 2).unwrap();
            sc.enable_bf16_branch(&env, true).unwrap();
            sc.enable_ffn_f16(&env, FfnF16Mode::FwdDx).unwrap();
            let d_ah = env.alloc_f32(mb * ACTOR_OUT).unwrap();
            let d_ag = env.alloc_f32(mb * ACTOR_OUT).unwrap();
            let d_cp = env.alloc_f32(mb * CRITIC_BINS).unwrap();
            let d_cc = env.alloc_f32(mb * CRITIC_BINS).unwrap();
            let hg = BrainHeadGradients {
                d_actor_h: Some(&d_ah),
                d_actor_g: Some(&d_ag),
                d_critic_proxy_logits: Some(&d_cp),
                d_critic_canon_logits: Some(&d_cc),
                d_veto_ponder: None,
                d_h_ego_extra: None,
                d_z_t_extra: None,
                actor_h_trunk_scale: Some(0.0),
                critic_trunk_scale: Some(0.25),
                wm_trunk_scale: None,
            };
            let configs = [
                ("bf16_f32br", false, FfnF16Mode::Off),
                ("f16_fwddx_f32o", false, FfnF16Mode::FwdDx),
                ("f16_all_f32o", false, FfnF16Mode::All),
                ("f16_all_bf16o", true, FfnF16Mode::All),
            ];
            for &mode in &["s3_mix", "s3_fov", "dense_32"] {
                let (batch, avg_t) = make_batch(mb, mode, &mut rng);
                for &(_, br, fm) in &configs {
                    sc.coda_cross = true;
                    sc.coda_absorbed = true;
                    sc.bf16_branch = br;
                    sc.ffn_f16_mode = fm;
                    brain.forward_train_scratch(&env, &kernels, &batch, 2, &mut sc).unwrap();
                    brain.backward_train_scratch(&env, &kernels, &batch, &mut sc, &hg, false).unwrap();
                }
                let mut samples = vec![Vec::<f64>::new(); configs.len()];
                for round in 0..7 {
                    for idx in 0..configs.len() {
                        let ci = (idx + round) % configs.len();
                        let (_, br, fm) = configs[ci];
                        sc.coda_cross = true;
                        sc.coda_absorbed = true;
                        sc.bf16_branch = br;
                        sc.ffn_f16_mode = fm;
                        env.sync().unwrap();
                        let t0 = Instant::now();
                        for _ in 0..5 {
                            brain.forward_train_scratch(&env, &kernels, &batch, 2, &mut sc).unwrap();
                            brain.backward_train_scratch(&env, &kernels, &batch, &mut sc, &hg, false).unwrap();
                        }
                        env.sync().unwrap();
                        samples[ci].push(t0.elapsed().as_secs_f64() * 1e3 / 5.0);
                    }
                }
                let base = median(&mut samples[0]);
                print!("[TRAIN mb={mb} K=2 {mode:8} avg={avg_t:4.1}/32]");
                for (ci, &(nm, _, _)) in configs.iter().enumerate() {
                    let m = median(&mut samples[ci]);
                    print!(" | {nm}={m:.2}ms ({:.3}x)", base / m);
                }
                println!();
            }
        }

        // Inference b=768 K=2 with MergedLoopWeights: bf16 vs f16_ffn.
        let bi = 768usize;
        let mut merged = MergedLoopWeights::new(&env).unwrap();
        merged.refresh_from_brain(&env, &kernels, &brain, 2).unwrap();
        let mut isc = InferScratch::new(&env, bi).unwrap();
        let iconfigs = [
            ("bf16_f32o_m", false, false),
            ("f16_f32o_m", false, true),
            ("f16_bf16o_m", true, true),
        ];
        for &mode in &["s3_mix", "dense_32"] {
            let (batch, avg_t) = make_batch(bi, mode, &mut rng);
            for &(_, br, f16e) in &iconfigs {
                isc.coda_cross = true;
                isc.coda_absorbed = true;
                isc.bf16_branch = br;
                isc.ffn_f16_enabled = f16e;
                brain.forward_infer_merged(&env, &kernels, &merged, &batch, 2, true, &mut isc).unwrap();
            }
            let mut samples = vec![Vec::<f64>::new(); iconfigs.len()];
            for round in 0..7 {
                for idx in 0..iconfigs.len() {
                    let ci = (idx + round) % iconfigs.len();
                    let (_, br, f16e) = iconfigs[ci];
                    isc.coda_cross = true;
                    isc.coda_absorbed = true;
                    isc.bf16_branch = br;
                    isc.ffn_f16_enabled = f16e;
                    env.sync().unwrap();
                    let t0 = Instant::now();
                    for _ in 0..8 {
                        brain.forward_infer_merged(&env, &kernels, &merged, &batch, 2, true, &mut isc).unwrap();
                    }
                    env.sync().unwrap();
                    samples[ci].push(t0.elapsed().as_secs_f64() * 1e3 / 8.0);
                }
            }
            let base = median(&mut samples[0]);
            print!("[INFER b={bi} K=2 {mode:8} avg={avg_t:4.1}/32]");
            for (ci, &(nm, _, _)) in iconfigs.iter().enumerate() {
                let m = median(&mut samples[ci]);
                print!(" | {nm}={m:.2}ms ({:.3}x)", base / m);
            }
            println!();
        }
    }

    #[test]
    #[ignore = "benchmark"]
    fn bench_fast_path_breakdown_and_coda_ab() {
        let env = CudaEnv::new_required(0).expect("RTX 3060 required");
        let kernels = KernelBank::new(&env).expect("KernelBank");
        let mut brain = GpuBrain::new_random(&env, &kernels, 31415, PrecisionMode::Bf16TensorCore).unwrap();
        let layout = brain.params.layout.clone();
        let mb = 256usize;
        let rows = 4864usize; // s3_mix mb=256 rows_pad (4810 -> pad 4864)

        let mut rng = SplitMix64::new(99);
        let mut mk_h = vec![0u32; mb * N_TOKENS];
        let mut ty_h = vec![0u32; mb * N_TOKENS];
        let mut placed_tot = 0usize;
        for bi in 0..mb {
            let len = if bi % 10 < 2 { 17 } else if bi % 10 < 9 { 19 } else { 21 };
            for t in 0..len {
                mk_h[bi * N_TOKENS + t] = 1;
                ty_h[bi * N_TOKENS + t] = (t % 7) as u32;
                placed_tot += 1;
            }
        }
        let n_valid = placed_tot;
        let batch = BrainInputBatch {
            batch_size: mb,
            x_in: env.stream.clone_htod(&vec![0.1f32; mb * N_TOKENS * ENC_IN_DIM]).unwrap(),
            entity_types: env.stream.clone_htod(&ty_h).unwrap(),
            valid_mask: env.stream.clone_htod(&mk_h).unwrap(),
            z_prev: env.stream.clone_htod(&vec![0.1f32; mb * D_MODEL]).unwrap(),
            dt_e: env.stream.clone_htod(&vec![8.0f32 / 120.0; mb]).unwrap(),
            mirror_flags: vec![false; mb],
        };
        let mut sc = TrainScratch::new(&env, mb, 2).unwrap();
        sc.enable_bf16_branch(&env, true).unwrap();
        sc.enable_ffn_f16(&env, FfnF16Mode::All).unwrap();
        let d_ag = env.alloc_f32(mb * ACTOR_OUT).unwrap();
        let hg = BrainHeadGradients {
            d_actor_h: None, d_actor_g: Some(&d_ag), d_critic_proxy_logits: None,
            d_critic_canon_logits: None, d_veto_ponder: None, d_h_ego_extra: None,
            d_z_t_extra: None, actor_h_trunk_scale: None, critic_trunk_scale: None, wm_trunk_scale: None,
        };
        // Prime compact index
        brain.forward_train_scratch(&env, &kernels, &batch, 2, &mut sc).unwrap();
        env.sync().unwrap();

        fn time_op(env: &CudaEnv, label: &str, reps: usize, mut f: impl FnMut()) -> f64 {
            for _ in 0..3 { f(); }
            env.sync().unwrap();
            let t0 = Instant::now();
            for _ in 0..reps { f(); }
            env.sync().unwrap();
            let ms = t0.elapsed().as_secs_f64() * 1e3 / reps as f64;
            println!("  {label:32} {ms:.4} ms");
            ms
        }

        println!("=== Per-op fast-path breakdown (mb=256, n_valid={n_valid}, rows_pad={rows}) ===");
        let blk = &layout.loop_blocks[0];
        let mut f32_x = env.alloc_f32(rows * D_MODEL).unwrap();
        let wf = env.alloc_f16(3 * D_FF * D_MODEL).unwrap();
        let wgu_f16 = wf.slice(0..(2 * D_FF * D_MODEL));
        let wd_f16 = wf.slice((2 * D_FF * D_MODEL)..(3 * D_FF * D_MODEL));
        let mut f16_hn2 = env.alloc_f16(rows * D_MODEL).unwrap();
        let mut f16_uv = env.alloc_f16(rows * 2 * D_FF).unwrap();
        let mut f16_swi = env.alloc_f16(rows * D_FF).unwrap();
        let mut f16_dn = env.alloc_f16(rows * D_MODEL).unwrap();
        let mut f16_duv = env.alloc_f16(rows * 2 * D_FF).unwrap();
        let mut f16_dw = env.alloc_f16(2 * D_FF * D_MODEL).unwrap();
        let bf_x = env.alloc_bf16(rows * D_MODEL).unwrap();
        let mut bf_q = env.alloc_bf16(rows * D_MODEL).unwrap();
        let mut bf_k = env.alloc_bf16(rows * D_KV).unwrap();
        let mut f32_y = env.alloc_f32(rows * D_MODEL).unwrap();
        let mut f32_ir = env.alloc_f32(rows).unwrap();
        let mut f32_part = env.alloc_f32(rows.div_ceil(32) * D_MODEL).unwrap();
        let mut f32_bm = env.alloc_f32(128).unwrap();
        let mut f32_sp = env.alloc_f32(2).unwrap();
        let mut f32_dw = env.alloc_f32(2 * D_FF * D_MODEL).unwrap();
        let wn = brain.params.w_f32.slice(blk.norm_attn_in.range());
        let wq = brain.params.w_bf16.slice(blk.w_q.range());
        let wk = brain.params.w_bf16.slice(blk.w_k.range());
        let scale = 1.0 / (D_H as f32).sqrt();

        time_op(&env, "compact_valid_tokens + sync", 30, || {
            let _ = sc.compact.build(&env, &brain.ops, &batch.valid_mask, &batch.entity_types, &mut sc.ego_mask, mb).unwrap();
        });
        time_op(&env, "ffn w_f32->f16 (4 trunk blks)", 30, || {
            let fw = sc.wk.ffn_f16.as_mut().unwrap();
            for i in 0..4 {
                let s = brain.params.w_f32.slice(blk.w_ffn_all_range());
                brain.ops.f32_to_f16_sat_vec(&env, &s, &mut fw.w_f16[i], 3 * D_FF * D_MODEL).unwrap();
            }
        });
        time_op(&env, "fwd f16 gate+up (1536x256)", 30, || {
            env.gemm_f16_acc16(false, true, rows, 2 * D_FF, D_MODEL, 1.0, &f16_hn2, &wgu_f16, 0.0, &mut f16_uv).unwrap();
        });
        time_op(&env, "fwd swiglu_paired_f16", 30, || {
            brain.ops.swiglu_fwd_paired_f16(&env, &f16_uv, &mut f16_swi, rows, D_FF).unwrap();
        });
        time_op(&env, "fwd f16 down (256x768)", 30, || {
            env.gemm_f16_acc16(false, true, rows, D_MODEL, D_FF, 1.0, &f16_swi, &wd_f16, 0.0, &mut f16_dn).unwrap();
        });
        time_op(&env, "bwd swiglu_paired_f16", 30, || {
            brain.ops.swiglu_bwd_paired_f16(&env, &f16_swi, &f16_uv, &mut f16_duv, rows, D_FF).unwrap();
        });
        time_op(&env, "bwd f16 dx_gu (256x1536)", 30, || {
            env.gemm_f16_acc16(false, false, rows, D_MODEL, 2 * D_FF, 1.0, &f16_duv, &wgu_f16, 0.0, &mut f16_hn2).unwrap();
        });
        time_op(&env, "bwd f16 dw_gu (1536x256)", 30, || {
            env.gemm_f16_acc16(true, false, 2 * D_FF, D_MODEL, rows, 1.0, &f16_duv, &f16_hn2, 0.0, &mut f16_dw).unwrap();
        });
        time_op(&env, "bwd f16 accum_scaled (gu)", 30, || {
            brain.ops.accum_dev_scaled_f16_to_f32(&env, &mut f32_dw, &f16_dw, &f32_sp, 1.0, 2 * D_FF * D_MODEL).unwrap();
        });
        time_op(&env, "bwd pow2_scale (2 stages)", 30, || {
            brain.ops.compute_pow2_scale_f32(&env, &f32_x, &mut f32_bm, &mut f32_sp, n_valid * D_MODEL, 1.0).unwrap();
        });
        time_op(&env, "fwd q/o bf16 (256x256)", 30, || {
            env.gemm_bf16(false, true, rows, D_MODEL, D_MODEL, 1.0, &bf_x, &wq, 0.0, &mut bf_q).unwrap();
        });
        time_op(&env, "fwd k/v bf16 (128x256)", 30, || {
            env.gemm_bf16(false, true, rows, D_KV, D_MODEL, 1.0, &bf_x, &wk, 0.0, &mut bf_k).unwrap();
        });
        time_op(&env, "bwd dw_q bf16->f32 (256x256)", 30, || {
            env.gemm_bf16_to_f32(true, false, D_MODEL, D_MODEL, rows, 1.0, &bf_q, &bf_x, 0.0, &mut f32_dw).unwrap();
        });
        time_op(&env, "bwd dw_k bf16->f32 (128x256)", 30, || {
            env.gemm_bf16_to_f32(true, false, D_KV, D_MODEL, rows, 1.0, &bf_k, &bf_x, 0.0, &mut f32_dw).unwrap();
        });
        let mut bf_o = env.alloc_bf16(rows * D_MODEL).unwrap();
        let mut lse_t = env.alloc_f32(mb * H_Q * N_TOKENS).unwrap();
        time_op(&env, "fwd fa2 ragged bf16", 30, || {
            kernels.entity_fa2_fwd_bf16_ragged(&env, &bf_q, &bf_k, &bf_k, &sc.compact.sample_offsets, &mut bf_o, &mut lse_t, mb, H_Q, H_KV, n_valid, rows, scale).unwrap();
        });
        time_op(&env, "fwd post->next_f16 (bf16 raw)", 30, || {
            brain.ops.fused_post_to_next_in_compact_bf16_to_f16(&env, &f32_x, &bf_q, &wn, &wn, &mut f32_y, &mut f16_hn2, Some(&mut f32_ir), None, n_valid, rows, 1.0, RMS_EPS).unwrap();
        });
        time_op(&env, "bwd rmsnorm_256_to_bf16", 30, || {
            let mut dw_sl = f32_dw.slice_mut(0..D_MODEL);
            brain.ops.rmsnorm_bwd_256_to_bf16_bf16_x(&env, &kernels, &f32_x, &bf_q, &wn, &f32_ir, &mut bf_o, &mut f32_part, &mut dw_sl, n_valid, rows, 1.0).unwrap();
        });
        time_op(&env, "bwd rmsnorm_256_add_resid", 30, || {
            let mut dw_sl = f32_dw.slice_mut(0..D_MODEL);
            brain.ops.rmsnorm_bwd_256_add_resid_f32(&env, &kernels, &f32_x, &f32_x, &wn, &f32_ir, Some(&f32_x), None, &mut f32_y, &mut f32_part, &mut dw_sl, n_valid).unwrap();
        });
        time_op(&env, "lora_merge_layer (768x256)", 30, || {
            let l = &layout.lora[0][0];
            let p = &brain.params.w_f32;
            brain.ops.lora_merge_layer_to_bf16(
                &env, &p.slice(blk.w_q.range()), &p.slice(l.q_a.range()), &p.slice(l.q_b.range()),
                &p.slice(blk.w_k.range()), &p.slice(l.k_a.range()), &p.slice(l.k_b.range()),
                &p.slice(blk.w_v.range()), &p.slice(l.v_a.range()), &p.slice(l.v_b.range()),
                &p.slice(blk.w_o.range()), &p.slice(l.o_a.range()), &p.slice(l.o_b.range()),
                &mut sc.loop_slots[0].w_eff_b0, LORA_RANK,
            ).unwrap();
        });
        time_op(&env, "lora_fold_dw (256x256)", 30, || {
            let l = &layout.lora[0][0];
            let a = brain.params.w_f32.slice(l.q_a.range());
            let b_w = brain.params.w_f32.slice(l.q_b.range());
            let mut dwb = f32_y.slice_mut(0..D_MODEL * D_MODEL);
            let (mut da, mut rest) = f32_x.split_at_mut(LORA_RANK * D_MODEL);
            let mut db = rest.slice_mut(0..LORA_RANK * D_MODEL);
            brain.ops.lora_fold_dw_f32(&env, &f32_dw, &a, &b_w, &mut dwb, &mut da, &mut db, D_MODEL, LORA_RANK).unwrap();
        });

        // Interleaved coda absorbed vs standard in full train step (f16_all_bf16o):
        let (mut ts_std, mut ts_abs) = (vec![], vec![]);
        for r in 0..9 {
            for &abs in if r % 2 == 0 { &[false, true] } else { &[true, false] } {
                sc.coda_absorbed = abs;
                env.sync().unwrap();
                let t0 = Instant::now();
                for _ in 0..8 {
                    brain.forward_train_scratch(&env, &kernels, &batch, 2, &mut sc).unwrap();
                    brain.backward_train_scratch(&env, &kernels, &batch, &mut sc, &hg, false).unwrap();
                }
                env.sync().unwrap();
                let ms = t0.elapsed().as_secs_f64() * 1e3 / 8.0;
                if abs { ts_abs.push(ms); } else { ts_std.push(ms); }
            }
        }
        ts_std.sort_by(|a, b| a.total_cmp(b));
        ts_abs.sort_by(|a, b| a.total_cmp(b));
        println!(
            "[CODA A/B mb=256 s3_mix f16_all] std={:.2}ms | absorbed={:.2}ms | ratio={:.3}x",
            ts_std[4], ts_abs[4], ts_std[4] / ts_abs[4]
        );
        // Release mb=256 buffers before running the mb=384 F32Strict stress check (KS-2 headroom).
        drop((sc, batch, bf_o, lse_t, f32_x, f32_y, f32_ir, f32_part, f32_bm, f32_sp, f32_dw));
        drop((bf_x, bf_q, bf_k, f16_hn2, f16_uv, f16_swi, f16_dn, f16_duv, f16_dw, wgu_f16, wd_f16));
        drop(d_ag);
        drop(brain);

        // Stress-test F16 dW overflow & per-tensor precision on adversarial identical-rows mb=384 dense_32 (K=12288)!
        let _ = rng.next_f32();
        let ckpt_p = std::path::Path::new("/home/yes/mech/thrive/checkpoints/anchor_s3_i0360.thrv");
        if ckpt_p.exists() {
            let (params, _) = crate::checkpoint::load_bf16_checkpoint(&env, &kernels, ckpt_p).unwrap();
            let mut cb = GpuBrain::from_params(&env, params, PrecisionMode::F32Strict).unwrap();
            let mb3 = 384usize;
            let one_x: Vec<f32> = (0..N_TOKENS * ENC_IN_DIM).map(|i| ((i as f32) * 0.37).sin() * 1.5).collect();
            let mut all_x = Vec::with_capacity(mb3 * one_x.len());
            for _ in 0..mb3 { all_x.extend_from_slice(&one_x); }
            let b3 = BrainInputBatch {
                batch_size: mb3,
                x_in: env.stream.clone_htod(&all_x).unwrap(),
                entity_types: env.stream.clone_htod(&vec![0u32; mb3 * N_TOKENS]).unwrap(),
                valid_mask: env.stream.clone_htod(&vec![1u32; mb3 * N_TOKENS]).unwrap(),
                z_prev: env.stream.clone_htod(&vec![0.3f32; mb3 * D_MODEL]).unwrap(),
                dt_e: env.stream.clone_htod(&vec![8.0f32 / 120.0; mb3]).unwrap(),
                mirror_flags: vec![false; mb3],
            };
            let dag3 = env.stream.clone_htod(&vec![0.01f32; mb3 * ACTOR_OUT]).unwrap();
            let hg3 = BrainHeadGradients {
                d_actor_h: None, d_actor_g: Some(&dag3), d_critic_proxy_logits: None,
                d_critic_canon_logits: None, d_veto_ponder: None, d_h_ego_extra: None,
                d_z_t_extra: None, actor_h_trunk_scale: None, critic_trunk_scale: None, wm_trunk_scale: None,
            };
            cb.params.zero_grad(&env, &cb.ops).unwrap();
            let tr = cb.forward(&env, &kernels, &b3, LoopControl::fixed(2)).unwrap();
            let _ = cb.backward(&env, &kernels, &b3, &tr, &hg3).unwrap();
            let g_ref = env.stream.clone_dtoh(&cb.params.grad_f32).unwrap();
            drop(tr);

            cb.precision = PrecisionMode::Bf16TensorCore;
            let mut sc3 = TrainScratch::new(&env, mb3, 2).unwrap();
            sc3.enable_bf16_branch(&env, true).unwrap();
            sc3.enable_ffn_f16(&env, FfnF16Mode::All).unwrap();
            for &(nm, fm) in &[("f16_fwddx", FfnF16Mode::FwdDx), ("f16_all", FfnF16Mode::All)] {
                sc3.ffn_f16_mode = fm;
                cb.params.zero_grad(&env, &cb.ops).unwrap();
                cb.forward_train_scratch(&env, &kernels, &b3, 2, &mut sc3).unwrap();
                cb.backward_train_scratch(&env, &kernels, &b3, &mut sc3, &hg3, false).unwrap();
                let g = env.stream.clone_dtoh(&cb.params.grad_f32).unwrap();
                let nonfin = g.iter().filter(|v| !v.is_finite()).count();
                let (mut d, mut n1, mut n2) = (0.0f64, 0.0f64, 0.0f64);
                for (&x, &y) in g_ref.iter().zip(&g) {
                    if y.is_finite() { d += x as f64 * y as f64; n1 += (x as f64).powi(2); n2 += (y as f64).powi(2); }
                }
                let cos = d / (n1.sqrt() * n2.sqrt()).max(1e-30);
                println!("[WORST-CASE IDENTICAL K=12288 ckpt_i0360 {nm}] nonfin={nonfin} cos={cos:.6} nr={:.5}", n2.sqrt() / n1.sqrt().max(1e-30));
            }
        }
    }

    #[test]
    fn ppo_rollout_vs_train_kl_ratio_drift_and_determinism_and_vram() {
        let env = CudaEnv::new_required(0).expect("RTX 3060 required");
        let kernels = KernelBank::new(&env).expect("KernelBank");
        let layout = crate::params::BrainLayout::build();

        // Exact `768bb16` baseline allocation formulas (verified from git show 768bb16).
        let baseline_train_bytes = |mb: usize, mk: usize| -> usize {
            let rows = mb * N_TOKENS;
            let block_b = |has_lora: bool| -> usize {
                let lora = if has_lora { 4 * rows * LORA_RANK * 2 } else { 0 };
                lora
                    + (4 * rows * D_MODEL + 4 * rows + mb * H_Q * N_TOKENS) * 4
                    + (4 * rows * D_MODEL + 2 * rows * D_KV + 3 * rows * D_FF) * 2
            };
            let loop_b = (4 * rows * D_MODEL + rows) * 4 + (rows * D_MODEL) * 2 + 2 * block_b(true);
            let mlp_b = |h: usize, o: usize| (2 * mb * h + mb * o) * 4;
            let max_mlp_hid = D_MODEL.max(VETO_HIDDEN);
            let wk_b = (9 * rows * D_MODEL
                + 3 * mb * H_EGO_DIM
                + 13 * mb * D_MODEL
                + 2 * mb * max_mlp_hid
                + mb * WORLD_IN_DIM
                + 2 * D_MODEL
                + layout.enc_w.len
                + layout.enc_b.len
                + layout.type_embed.len)
                * 4
                + (2 * rows * D_MODEL + 2 * rows * D_KV + 3 * rows * D_FF + rows * LORA_RANK) * 2;
            (7 * rows * D_MODEL
                + 2 * rows
                + 13 * mb * D_MODEL
                + mb
                + mb * H_EGO_DIM
                + mb * WORLD_IN_DIM)
                * 4
                + 2 * block_b(false)
                + mk * loop_b
                + block_b(false)
                + mlp_b(layout.actor_h.w1.rows, ACTOR_OUT)
                + mlp_b(layout.actor_g.w1.rows, ACTOR_OUT)
                + mlp_b(layout.critic_proxy.w1.rows, CRITIC_BINS)
                + mlp_b(layout.critic_canon.w1.rows, CRITIC_BINS)
                + mlp_b(VETO_HIDDEN, VETO_OUT)
                + mlp_b(layout.world_model.w1.rows, WORLD_PRED_DIM)
                + wk_b
        };
        let baseline_infer_bytes = |mb: usize| -> usize {
            let rows = mb * N_TOKENS;
            (8 * rows * D_MODEL
                + rows
                + mb * H_Q * N_TOKENS
                + 15 * mb * D_MODEL
                + 2 * mb * VETO_HIDDEN
                + mb * H_EGO_DIM
                + 2 * mb * ACTOR_OUT
                + 2 * mb * CRITIC_BINS
                + 3 * mb
                + mb * VETO_OUT)
                * 4
                + (3 * rows * D_MODEL + 2 * rows * D_KV + rows * LORA_RANK + 3 * rows * D_FF) * 2
        };

        for &(mb, mk) in &[(256usize, 2usize), (384usize, 2usize)] {
            let sc = TrainScratch::new(&env, mb, mk).unwrap();
            let base = baseline_train_bytes(mb, mk);
            let now = sc.vram_bytes();
            let saved_mib = (base as f64 - now as f64) / (1024.0 * 1024.0);
            println!(
                "[VRAM TrainScratch mb={mb} K={mk}] baseline_768bb16={:.2} MiB | lean_default={:.2} MiB | delta={:+.2} MiB",
                base as f64 / (1024.0 * 1024.0),
                now as f64 / (1024.0 * 1024.0),
                -saved_mib,
            );
            if sc.coda_cross && sc.coda_absorbed && sc.ffn_f16_mode == FfnF16Mode::All && sc.bf16_branch {
                assert!(now < base, "lean TrainScratch should use less VRAM than 768bb16 baseline");
            }
        }
        {
            let isc = InferScratch::new(&env, 768).unwrap();
            let base = baseline_infer_bytes(768);
            let now = isc.vram_bytes();
            println!(
                "[VRAM InferScratch b=768] baseline_768bb16={:.2} MiB | lean_default={:.2} MiB | delta={:+.2} MiB",
                base as f64 / (1024.0 * 1024.0),
                now as f64 / (1024.0 * 1024.0),
                (now as f64 - base as f64) / (1024.0 * 1024.0),
            );
            if isc.ffn_f16_enabled && isc.bf16_branch {
                assert!(now < base, "lean InferScratch should use less VRAM than 768bb16 baseline");
            }
        }

        // Exact Lanczos ln(Gamma(z)) for Beta(alpha, beta) log-pdf (PPO starting ratio drift).
        fn ln_gamma(z: f64) -> f64 {
            const C: [f64; 9] = [
                0.99999999999980993,
                676.5203681218851,
                -1259.1392167224028,
                771.32342877765313,
                -176.61502916214059,
                12.507343278686905,
                -0.13857109526572012,
                9.9843695780195716e-6,
                1.5056327351493116e-7,
            ];
            let z = z - 1.0;
            let mut x = C[0];
            for (i, &c) in C.iter().enumerate().skip(1) {
                x += c / (z + i as f64);
            }
            let t = z + 7.5;
            0.5 * (2.0 * std::f64::consts::PI).ln() + (z + 0.5) * t.ln() - t + x.ln()
        }
        let softplus = |v: f32| -> f64 {
            let x = v as f64;
            if x > 20.0 { x } else { (1.0 + x.exp()).ln() }
        };
        let sigmoid = |v: f32| -> f64 {
            let x = v as f64;
            if x >= 0.0 { 1.0 / (1.0 + (-x).exp()) } else { let e = x.exp(); e / (1.0 + e) }
        };
        let joint_logp = |logits: &[f32], u_cont: &[f64; 6], y_bin: &[bool; 5]| -> f64 {
            let mut lp = 0.0f64;
            for i in 0..6 {
                let a = softplus(logits[2 * i]) + 1.0;
                let b = softplus(logits[2 * i + 1]) + 1.0;
                let u = u_cont[i];
                let ln_beta = ln_gamma(a) + ln_gamma(b) - ln_gamma(a + b);
                lp += (a - 1.0) * u.ln() + (b - 1.0) * (1.0 - u).ln() - ln_beta;
            }
            for j in 0..5 {
                let p = sigmoid(logits[12 + j]).clamp(1e-7, 1.0 - 1e-7);
                lp += if y_bin[j] { p.ln() } else { (1.0 - p).ln() };
            }
            lp
        };
        let eval_kl_ratio = |p_logits: &[f32], q_logits: &[f32], b: usize| -> (f64, f64, f64, f64) {
            let mut r_rng = SplitMix64::new(7777);
            let mut max_dr = 0.0f64;
            let mut mean_dr = 0.0f64;
            let mut mean_kl = 0.0f64;
            let mut max_logit = 0.0f64;
            for bi in 0..b {
                let p = &p_logits[bi * ACTOR_OUT..(bi + 1) * ACTOR_OUT];
                let q = &q_logits[bi * ACTOR_OUT..(bi + 1) * ACTOR_OUT];
                for k in 0..ACTOR_OUT {
                    max_logit = max_logit.max((p[k] - q[k]).abs() as f64);
                }
                let mut u = [0.5f64; 6];
                for ui in &mut u { *ui = 0.05 + 0.90 * (r_rng.next_f32() as f64); }
                let mut yb = [false; 5];
                for ybi in &mut yb { *ybi = r_rng.next_f32() > 0.5; }
                let d_lp = joint_logp(p, &u, &yb) - joint_logp(q, &u, &yb);
                let dr = (d_lp.exp() - 1.0).abs();
                mean_dr += dr;
                max_dr = max_dr.max(dr);
                // Exact binary Bernoulli KL + continuous Beta mean/concentration KL proxy.
                let mut kl = 0.0f64;
                for i in 0..6 {
                    let a0 = softplus(q[2 * i]) + 1.0;
                    let b0 = softplus(q[2 * i + 1]) + 1.0;
                    let a1 = softplus(p[2 * i]) + 1.0;
                    let b1 = softplus(p[2 * i + 1]) + 1.0;
                    let dm = a1 / (a1 + b1) - a0 / (a0 + b0);
                    let ds = (a1 + b1).ln() - (a0 + b0).ln();
                    kl += 0.5 * (dm * dm * 4.0 + ds * ds * 0.25);
                }
                for j in 0..5 {
                    let p0 = sigmoid(q[12 + j]).clamp(1e-7, 1.0 - 1e-7);
                    let p1 = sigmoid(p[12 + j]).clamp(1e-7, 1.0 - 1e-7);
                    kl += p1 * (p1 / p0).ln() + (1.0 - p1) * ((1.0 - p1) / (1.0 - p0)).ln();
                }
                mean_kl += kl;
            }
            (mean_dr / b as f64, max_dr, mean_kl / b as f64, max_logit)
        };

        let mut rng = SplitMix64::new(314159);
        let b = 256usize;
        let mut x_h = vec![0.0f32; b * N_TOKENS * ENC_IN_DIM];
        let mut ty_h = vec![0u32; b * N_TOKENS];
        let mut mk_h = vec![0u32; b * N_TOKENS];
        for bi in 0..b {
            let p = bi % 10;
            let len = if p < 2 { 17 } else if p < 9 { 19 } else { 21 };
            for t in 0..len {
                mk_h[bi * N_TOKENS + t] = 1;
                ty_h[bi * N_TOKENS + t] = (t % 7) as u32;
                for f in 0..ENC_IN_DIM {
                    x_h[(bi * N_TOKENS + t) * ENC_IN_DIM + f] = (rng.next_f32() - 0.5) * 0.8;
                }
            }
        }
        let batch = BrainInputBatch {
            batch_size: b,
            x_in: env.stream.clone_htod(&x_h).unwrap(),
            entity_types: env.stream.clone_htod(&ty_h).unwrap(),
            valid_mask: env.stream.clone_htod(&mk_h).unwrap(),
            z_prev: env.stream.clone_htod(&(0..b * D_MODEL).map(|_| (rng.next_f32() - 0.5) * 0.2).collect::<Vec<_>>()).unwrap(),
            dt_e: env.stream.clone_htod(&vec![8.0f32 / 120.0; b]).unwrap(),
            mirror_flags: vec![false; b],
        };
        let dag = env.stream.clone_htod(&(0..b * ACTOR_OUT).map(|_| (rng.next_f32() - 0.5) * 1e-3).collect::<Vec<_>>()).unwrap();
        let dcp = env.stream.clone_htod(&(0..b * CRITIC_BINS).map(|_| (rng.next_f32() - 0.5) * 1e-3).collect::<Vec<_>>()).unwrap();
        let hg = BrainHeadGradients {
            d_actor_h: None,
            d_actor_g: Some(&dag),
            d_critic_proxy_logits: Some(&dcp),
            d_critic_canon_logits: None,
            d_veto_ponder: None,
            d_h_ego_extra: None,
            d_z_t_extra: None,
            actor_h_trunk_scale: None,
            critic_trunk_scale: Some(0.25),
            wm_trunk_scale: None,
        };

        let check_brain = |tag: &str, br: &mut GpuBrain| {
            br.precision = PrecisionMode::F32Strict;
            let tr = br.forward(&env, &kernels, &batch, LoopControl::fixed(2)).unwrap();
            let ag_f32 = env.stream.clone_dtoh(&tr.actor_g_out).unwrap();
            drop(tr);

            br.precision = PrecisionMode::Bf16TensorCore;
            let mut merged = MergedLoopWeights::new(&env).unwrap();
            merged.refresh_from_brain(&env, &kernels, br, 2).unwrap();
            let mut isc = InferScratch::new(&env, b).unwrap();
            let mut sc = TrainScratch::new(&env, b, 2).unwrap();

            br.forward_infer_merged(&env, &kernels, &merged, &batch, 2, true, &mut isc).unwrap();
            let ag_inf1 = env.stream.clone_dtoh(&isc.actor_g_out).unwrap();
            let vp_inf = env.stream.clone_dtoh(&isc.v_proxy).unwrap();
            br.forward_infer_merged(&env, &kernels, &merged, &batch, 2, true, &mut isc).unwrap();
            let ag_inf2 = env.stream.clone_dtoh(&isc.actor_g_out).unwrap();
            assert_eq!(ag_inf1, ag_inf2, "{tag}: InferScratch not bit-deterministic!");

            br.params.zero_grad(&env, &br.ops).unwrap();
            br.forward_train_scratch(&env, &kernels, &batch, 2, &mut sc).unwrap();
            br.backward_train_scratch(&env, &kernels, &batch, &mut sc, &hg, false).unwrap();
            let ag_tr1 = env.stream.clone_dtoh(&sc.actor_g.out).unwrap();
            let g_tr1 = env.stream.clone_dtoh(&br.params.grad_f32).unwrap();

            br.params.zero_grad(&env, &br.ops).unwrap();
            br.forward_train_scratch(&env, &kernels, &batch, 2, &mut sc).unwrap();
            br.backward_train_scratch(&env, &kernels, &batch, &mut sc, &hg, false).unwrap();
            let ag_tr2 = env.stream.clone_dtoh(&sc.actor_g.out).unwrap();
            let g_tr2 = env.stream.clone_dtoh(&br.params.grad_f32).unwrap();
            assert_eq!(ag_tr1, ag_tr2, "{tag}: TrainScratch forward not bit-deterministic!");
            assert_eq!(g_tr1, g_tr2, "{tag}: TrainScratch backward not bit-deterministic!");
            assert!(g_tr1.iter().all(|v| v.is_finite()), "{tag}: non-finite gradient!");

            // Compute critic proxy expected value from TrainScratch logits to compare with rollout.
            let mut vp_tr_dev = env.alloc_f32(b).unwrap();
            br.ops.hl_gauss_critic_fwd_bwd(
                &env, &sc.critic_proxy.out, None, &mut vp_tr_dev, None, None, b,
                CRITIC_BINS, CRITIC_V_MIN, CRITIC_V_MAX, CRITIC_SIGMA, 1.0,
            ).unwrap();
            let vp_tr = env.stream.clone_dtoh(&vp_tr_dev).unwrap();
            let vp_max_diff = vp_tr.iter().zip(&vp_inf).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max);

            let (mean_dr_rt, max_dr_rt, kl_rt, max_l_rt) = eval_kl_ratio(&ag_tr1, &ag_inf1, b);
            let (mean_dr_f32, max_dr_f32, kl_f32, max_l_f32) = eval_kl_ratio(&ag_tr1, &ag_f32, b);
            println!(
                "[PPO-DRIFT {tag:16}] train-vs-rollout: mean|r-1|={mean_dr_rt:.3e} max|r-1|={max_dr_rt:.3e} kl={kl_rt:.3e} max_logit={max_l_rt:.3e} max|dv|={vp_max_diff:.3e} | train-vs-f32: mean|r-1|={mean_dr_f32:.3e} max|r-1|={max_dr_f32:.3e} kl={kl_f32:.3e} max_logit={max_l_f32:.3e} | BIT-EXACT"
            );
            // Rollout (MergedLoopWeights, BF16 CfC) vs train (F32 CfC) ratio drift must be << PPO clip (0.2).
            assert!(mean_dr_rt < 0.02 && max_dr_rt < 0.15 && kl_rt < 1e-3, "{tag}: rollout/train PPO drift too high");
            assert!(kl_f32 < 2e-2, "{tag}: train vs F32Strict KL too high: {kl_f32}");
        };

        let mut rand_br = GpuBrain::new_random(&env, &kernels, 9001, PrecisionMode::Bf16TensorCore).unwrap();
        check_brain("rand_b256", &mut rand_br);
        drop(rand_br);
        for &(tag, p) in &[
            ("ckpt_stable_i080", "/home/yes/mech/thrive/checkpoints/anchor_s3_fp32_stable_i0080.thrv"),
            ("ckpt_s3_i0360", "/home/yes/mech/thrive/checkpoints/anchor_s3_i0360.thrv"),
        ] {
            let path = std::path::Path::new(p);
            if path.exists() {
                let (params, _) = crate::checkpoint::load_bf16_checkpoint(&env, &kernels, path).unwrap();
                let mut cb = GpuBrain::from_params(&env, params, PrecisionMode::Bf16TensorCore).unwrap();
                check_brain(tag, &mut cb);
            }
        }
    }
}
