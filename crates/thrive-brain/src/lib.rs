//! `thrive-brain`: Compact `6.21M`-parameter (`12.41 MiB` BF16) Event-Driven Entity-Set Looped
//! Transformer + CfC + Cerebellar Forward World Model + Dual Actors/Critics (`Spec 02`).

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
    PrecisionMode, TrainScratch, WorldModelTrace, decode_actor_output, sample_distributed_k,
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
        println!("[KS-5][thrive-brain] 4-way Blue/Orange/Mirror max logit diff = {:.3e}", max_diff);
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
            println!("  [KS-4] {:<22} analytic={:+.6e} fd={:+.6e} rel={:.3e}", name, ag_v, fd, rel);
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
}
