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
    PrecisionMode, TrainScratch, WorldModelTrace, coda_cross_attention_default,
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

    #[test]
    fn bf16_residual_fused_kernels_match_cast_aware_cpu_reference() {
        let env = CudaEnv::new_required(0).expect("CUDA RTX 3060 required");
        let ops = BrainOps::new(&env).expect("BrainOps");
        let (rows, scale) = (65usize, 0.5f32);
        let mut rng = SplitMix64::new(0xBF16_5EED);
        let mut host = |n: usize| -> Vec<f32> { (0..n).map(|_| rng.next_f32() - 0.5).collect() };
        let x_h: Vec<half::bf16> = host(rows * D_MODEL).into_iter().map(half::bf16::from_f32).collect();
        let raw_h: Vec<half::bf16> = host(rows * D_MODEL).into_iter().map(half::bf16::from_f32).collect();
        let w_post = host(D_MODEL);
        let w_ffn = host(D_MODEL);
        let mut mask_h = vec![1u32; rows];
        for r in (0..rows).step_by(7) {
            mask_h[r] = 0;
        }
        let x = env.stream.clone_htod(&x_h).unwrap();
        let raw = env.stream.clone_htod(&raw_h).unwrap();
        let wp = env.stream.clone_htod(&w_post).unwrap();
        let wf = env.stream.clone_htod(&w_ffn).unwrap();
        let mask = env.stream.clone_htod(&mask_h).unwrap();
        let mut pre = env.alloc_bf16(rows * D_MODEL).unwrap();
        let mut pre_ir = env.alloc_f32(rows).unwrap();
        let mut hm = env.alloc_bf16(rows * D_MODEL).unwrap();
        let mut ffn = env.alloc_bf16(rows * D_MODEL).unwrap();
        let mut ir_post = env.alloc_f32(rows).unwrap();
        let mut ir_ffn = env.alloc_f32(rows).unwrap();
        let mut out_bf = env.alloc_bf16(rows * D_MODEL).unwrap();
        let mut out_f = env.alloc_f32(rows * D_MODEL).unwrap();
        let mut ir_out_bf = env.alloc_f32(rows).unwrap();
        let mut ir_out_f = env.alloc_f32(rows).unwrap();
        ops.fused_rmsnorm_mask_bf16_train(&env, &x, &wp, &mask, &mut pre, &mut pre_ir, rows, RMS_EPS).unwrap();
        ops.fused_attn_post_to_ffn_in_bf16_train(
            &env, &x, &raw, &wp, &wf, &mask, &mut hm, &mut ffn, &mut ir_post, &mut ir_ffn,
            rows, scale, RMS_EPS,
        ).unwrap();
        ops.fused_rmsnorm_resid_mask_bf16_train(
            &env, &hm, &raw, &wp, &mask, &mut out_bf, &mut ir_out_bf, rows, scale, RMS_EPS,
        ).unwrap();
        ops.fused_rmsnorm_resid_mask_bf16_to_f32_train(
            &env, &hm, &raw, &wp, &mask, &mut out_f, &mut ir_out_f, rows, scale, RMS_EPS,
        ).unwrap();
        env.sync().unwrap();
        let pre_g = env.stream.clone_dtoh(&pre).unwrap();
        let pre_ir_g = env.stream.clone_dtoh(&pre_ir).unwrap();
        let hm_g = env.stream.clone_dtoh(&hm).unwrap();
        let ffn_g = env.stream.clone_dtoh(&ffn).unwrap();
        let ir_post_g = env.stream.clone_dtoh(&ir_post).unwrap();
        let ir_ffn_g = env.stream.clone_dtoh(&ir_ffn).unwrap();
        let out_bf_g = env.stream.clone_dtoh(&out_bf).unwrap();
        let out_f_g = env.stream.clone_dtoh(&out_f).unwrap();
        let ir_out_bf_g = env.stream.clone_dtoh(&ir_out_bf).unwrap();
        let ir_out_f_g = env.stream.clone_dtoh(&ir_out_f).unwrap();
        let (mut max_y, mut max_ir, mut max_out) = (0.0f64, 0.0f64, 0.0f64);
        for r in 0..rows {
            if mask_h[r] == 0 {
                for d in 0..D_MODEL {
                    let i = r * D_MODEL + d;
                    assert_eq!(pre_g[i].to_bits(), 0);
                    assert_eq!(hm_g[i].to_bits(), 0);
                    assert_eq!(ffn_g[i].to_bits(), 0);
                    assert_eq!(out_bf_g[i].to_bits(), 0);
                    assert_eq!(out_f_g[i], 0.0);
                }
                for ir in [&pre_ir_g, &ir_post_g, &ir_ffn_g, &ir_out_bf_g, &ir_out_f_g] {
                    assert_eq!(ir[r], 0.0);
                }
                continue;
            }
            let inv = |values: &[f64]| -> f64 {
                let ss: f64 = values.iter().map(|v| v * v).sum();
                (ss / D_MODEL as f64 + RMS_EPS as f64).sqrt().recip()
            };
            let xv: Vec<f64> = x_h[r * D_MODEL..(r + 1) * D_MODEL].iter().map(|v| v.to_f32() as f64).collect();
            let qv: Vec<f64> = raw_h[r * D_MODEL..(r + 1) * D_MODEL].iter().map(|v| v.to_f32() as f64).collect();
            let ix = inv(&xv);
            let iq = inv(&qv);
            max_ir = max_ir.max((pre_ir_g[r] as f64 - ix).abs());
            max_ir = max_ir.max((ir_post_g[r] as f64 - iq).abs());
            max_ir = max_ir.max((ir_out_bf_g[r] as f64 - iq).abs());
            max_ir = max_ir.max((ir_out_f_g[r] as f64 - iq).abs());
            let hmv: Vec<f64> = (0..D_MODEL).map(|d| {
                let hm = xv[d] + scale as f64 * qv[d] * iq * w_post[d] as f64;
                half::bf16::from_f32(hm as f32).to_f32() as f64
            }).collect();
            let ihm = inv(&hmv);
            max_ir = max_ir.max((ir_ffn_g[r] as f64 - ihm).abs());
            for d in 0..D_MODEL {
                let i = r * D_MODEL + d;
                let y = half::bf16::from_f32((xv[d] * ix * w_post[d] as f64) as f32).to_f32() as f64;
                let f = half::bf16::from_f32((hmv[d] * ihm * w_ffn[d] as f64) as f32).to_f32() as f64;
                let ob = half::bf16::from_f32((hmv[d] + scale as f64 * qv[d] * iq * w_post[d] as f64) as f32).to_f32() as f64;
                let of = hmv[d] + scale as f64 * qv[d] * iq * w_post[d] as f64;
                max_y = max_y.max((pre_g[i].to_f32() as f64 - y).abs());
                max_y = max_y.max((hm_g[i].to_f32() as f64 - hmv[d]).abs());
                max_y = max_y.max((ffn_g[i].to_f32() as f64 - f).abs());
                max_out = max_out.max((out_bf_g[i].to_f32() as f64 - ob).abs());
                max_out = max_out.max((out_f_g[i] as f64 - of).abs());
            }
        }
        println!("[BF16 residual fused kernels] max_norm_out={max_y:.3e} max_inv_rms={max_ir:.3e} max_terminal_out={max_out:.3e}");
        assert!(max_y < 2e-3, "BF16 fused norm output mismatch: {max_y}");
        assert!(max_ir < 2e-5, "BF16 fused inverse-RMS mismatch: {max_ir}");
        assert!(max_out < 2e-3, "BF16 fused residual output mismatch: {max_out}");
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
    /// Run with `cargo test --release -p thrive-brain bench_rmsnorm_fused_vs_separate_fullmodel -- --ignored --nocapture`.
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
}
