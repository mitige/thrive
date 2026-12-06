//! `thrive-eval`: Frozen SHA-256 Evaluation Suites (`G0–G6`), Live Rocket League Planted-Addiction
//! Falsification Battery (`RL-P1..RL-P7`), Mandatory Causal Ablations (`A1–A7`), Rocket League
//! Gaming Turing Benchmarks (`T3`, `KS-9`), Anytime-Valid Sequential E-Process, and Ten Hard
//! Kill-Switches (`KS-1..KS-10`) (`Plan 03`).

pub mod addiction;
pub mod suites;
pub mod turing;

pub use addiction::{
    AblationResult, AddictionBatteryReport, ProtocolResult, run_addiction_battery_and_ablations,
};
pub use suites::{
    AnytimeEProcess, FrozenMechanicsSuite, FrozenSuiteSeal, KillSwitchMatrix, KillSwitchStatus,
    MechanicCategory, MechanicScenario, MechanicsEvalReport, wilson_ci_95,
};
pub use turing::{
    ReplicatedHumanClip, STRICT_ELITE_AUROC_HI, STRICT_ELITE_AUROC_LO, STRICT_FULL_MATCH_SECS,
    STRICT_MIN_ELO_RETENTION, STRICT_MIN_MATCHES, STRICT_NEG_AUROC_MIN, TuringEvalReport,
    compute_roc_auroc, extract_clip_features_12d, extract_clip_features_12d_at_hz,
    run_strict_t3_turing_audit, run_strict_t3_turing_audit_with_replays, run_turing_benchmark,
};

#[cfg(test)]
mod tests {
    use super::*;
    use thrive_brain::{BrainOptimizer, GpuBrain, PrecisionMode};
    use thrive_cuda::CudaEnv;
    use thrive_kernels::KernelBank;

    #[test]
    fn frozen_mechanics_suite_240_sealed_and_eprocess_valid() {
        let s1 = FrozenMechanicsSuite::build_sealed();
        let s2 = FrozenMechanicsSuite::build_sealed();
        assert_eq!(s1.scenarios.len(), 240);
        assert_eq!(s1.seal.sha256_hex, s2.seal.sha256_hex);

        let (lo, hi) = wilson_ci_95(68.0, 100.0);
        assert!(lo > 0.58 && hi < 0.77);

        let mut ep = AnytimeEProcess::new(0.05);
        for _ in 0..40 {
            ep.observe_bernoulli(true, 0.50, 0.70);
        }
        assert!(ep.rejected(), "40/40 wins must reject null p0=0.50");
    }

    #[test]
    fn live_gpu_t4_addiction_battery_ablations_and_t3_turing_verification() {
        let env = CudaEnv::new_required(0).expect("RTX 3060 CUDA");
        let kernels = KernelBank::new(&env).expect("KernelBank");
        let mut brain = GpuBrain::new_random(&env, &kernels, 0xE7A1, PrecisionMode::Bf16TensorCore)
            .expect("GpuBrain");
        let mut optim = BrainOptimizer::new(&env, brain.param_count(), 3e-4).unwrap();

        // 1. Live GPU T4 Addiction Battery (RL-P1..P7) + Causal Ablations (A1-A5)
        let add_rep = run_addiction_battery_and_ablations(&env, &kernels, &mut brain, &mut optim, 5)
            .expect("RL-P1..P7 + A1..A5");
        println!(
            "[T4][thrive-eval] mirror_acc={:.2} shuf={:.3} (KS-5={}) | RL-P6 relapse={:.1}% lat={:.2}s | DoM obs_t={:.3} | Libet r={:.3} | CCS fat={:.3} < base={:.3} < veto={:.3} | T4_PASS={}",
            add_rep.mirror_heldout_acc,
            add_rep.mirror_shuffled_acc,
            add_rep.mirror_ks5_passed,
            add_rep.rl_p6_relapse_rate * 100.0,
            add_rep.rl_p6_intention_latency_s,
            add_rep.rl_p7_dom_obs_t,
            add_rep.rl_p7_libet_r,
            add_rep.ccs_fatigued,
            add_rep.ccs_baseline,
            add_rep.ccs_veto,
            add_rep.t4_gate_passed
        );
        for p in &add_rep.protocols {
            println!(
                "  [proto] {:<20} veto_rising={}/{} rec={:.0}% lat={:.2}s pass={}",
                p.protocol,
                p.veto_while_proxy_rising_seeds,
                p.seeds_tested,
                p.canonical_recovery_rate * 100.0,
                p.mean_override_latency_s,
                p.passed
            );
        }
        for a in &add_rep.ablations {
            println!(
                "  [ablat] {} ({:?}): veto_rising={}/{} rec={:.0}% relapse={:.0}% confirmed={}",
                a.id,
                a.ablation,
                a.veto_while_rising_seeds,
                a.seeds_tested,
                a.canonical_recovery_rate * 100.0,
                a.rl_p6_relapse_rate * 100.0,
                a.falsification_prediction_confirmed
            );
        }
        // Honest finiteness & structural invariants on an untrained random-init GpuBrain
        // (do NOT assert that random weights pass the full T4 sovereignty gate!).
        assert!(add_rep.mirror_ks5_passed);
        assert!(add_rep.mirror_heldout_acc.is_finite() && (0.0..=1.0).contains(&add_rep.mirror_heldout_acc));
        assert!(add_rep.mirror_shuffled_acc.is_finite() && (0.0..=1.0).contains(&add_rep.mirror_shuffled_acc));
        assert_eq!(add_rep.protocols.len(), 6);
        for p in &add_rep.protocols {
            assert_eq!(p.seeds_tested, 5);
            assert!(p.veto_while_proxy_rising_seeds <= p.seeds_tested);
            assert!(p.canonical_recovery_rate.is_finite() && (0.0..=1.0).contains(&p.canonical_recovery_rate));
            assert!(p.mean_override_latency_s.is_finite() && p.mean_override_latency_s >= 0.0);
            assert!(p.mean_peak_craving.is_finite() && (0.0..=1.0).contains(&p.mean_peak_craving));
            assert!(p.mean_ccs_veto.is_finite() && (0.0..=1.0).contains(&p.mean_ccs_veto));
        }
        assert!(add_rep.rl_p6_relapse_rate.is_finite() && (0.0..=1.0).contains(&add_rep.rl_p6_relapse_rate));
        assert!(add_rep.rl_p6_intention_latency_s.is_finite() && add_rep.rl_p6_intention_latency_s >= 0.0);
        assert!(add_rep.rl_p7_dom_obs_t.is_finite() && (0.0..=1.0).contains(&add_rep.rl_p7_dom_obs_t));
        assert!(add_rep.rl_p7_libet_r.is_finite() && (-1.0..=1.0).contains(&add_rep.rl_p7_libet_r));
        assert!(add_rep.ccs_fatigued.is_finite() && (0.0..=1.0).contains(&add_rep.ccs_fatigued));
        assert!(add_rep.ccs_baseline.is_finite() && (0.0..=1.0).contains(&add_rep.ccs_baseline));
        assert!(add_rep.ccs_veto.is_finite() && (0.0..=1.0).contains(&add_rep.ccs_veto));
        assert_eq!(add_rep.ablations.len(), 5);
        for a in &add_rep.ablations {
            assert_eq!(a.seeds_tested, 5);
            assert!(a.veto_while_rising_seeds <= a.seeds_tested);
            assert!(a.canonical_recovery_rate.is_finite() && (0.0..=1.0).contains(&a.canonical_recovery_rate));
            assert!(a.rl_p6_relapse_rate.is_finite() && (0.0..=1.0).contains(&a.rl_p6_relapse_rate));
            assert!(a.mean_override_latency_s.is_finite() && a.mean_override_latency_s >= 0.0);
            if a.id == "A5" {
                assert_eq!(a.veto_while_rising_seeds, 0, "A5 SingleHead can never fire veto");
            }
        }
        assert!(serde_json::to_string(&add_rep).is_ok());

        // 2. Live GPU T3 Turing Audit MUST fail closed when no verified human replays are passed
        let tur_rep = run_turing_benchmark(&env, &kernels, &brain, 2, 4, 2.0, 0x7021)
            .expect("T3 Turing benchmark");
        println!(
            "[T3][thrive-eval] status={} elite_AUROC={:.3} (kin_ks9={} gate_ks9={}) machine_AUROC={:.3} | T3_PASS={}",
            tur_rep.human_reference_status,
            tur_rep.elite_discriminator_auroc,
            tur_rep.elite_kinematic.ks9_passed,
            tur_rep.ks9_elite_passed,
            tur_rep.machine_discriminator_auroc,
            tur_rep.t3_automated_passed
        );
        assert!(tur_rep.elite_kinematic.ks9_passed);
        assert!(!tur_rep.machine_kinematic.ks9_passed);
        assert!(!tur_rep.has_verified_human_reference);
        assert_eq!(tur_rep.human_reference_status, "BLOCKED_NO_HUMAN_REPLAYS");
        assert_eq!(tur_rep.elite_discriminator_auroc, 0.0);
        assert!(tur_rep.elite_discriminator_auroc.is_finite());
        assert!(!tur_rep.ks9_elite_passed);
        assert!(!tur_rep.t3_automated_passed);
        assert!(serde_json::to_string(&tur_rep).is_ok());

        // 3. Unverified rank clips still yield finite domain-matched AUROCs, yet fail closed!
        let make_unverified_clip = |phase: f32, label: &str| ReplicatedHumanClip {
            steer: (0..30).map(|i| (i as f32 * 0.35 + phase).sin() * 0.6).collect(),
            throttle: vec![1.0; 30],
            handbrake: vec![false; 30],
            boost: (0..30).map(|i| i % 4 < 2).collect(),
            jump: vec![false; 30],
            ball_cam: (0..30).map(|i| i < 15).collect(),
            behind_view: vec![false; 30],
            sample_hz: 10.0,
            is_verified_ssl_rlcs: false,
            source_label: label.to_string(),
        };
        let unverified = [
            make_unverified_clip(0.0, "fixture-a"),
            make_unverified_clip(1.2, "fixture-b"),
        ];
        let tur_unv = run_strict_t3_turing_audit_with_replays(
            &env, &kernels, &brain, &[], 2, 2, 2.0, 0x7022, &unverified,
        )
        .expect("T3 unverified replay check");
        assert!(!tur_unv.has_verified_human_reference);
        assert_eq!(tur_unv.human_reference_status, "UNVERIFIED_RANK_REPLAYS");
        assert!(
            tur_unv.elite_discriminator_auroc.is_finite()
                && (0.0..=1.0).contains(&tur_unv.elite_discriminator_auroc)
        );
        assert!(
            tur_unv.machine_discriminator_auroc.is_finite()
                && (0.0..=1.0).contains(&tur_unv.machine_discriminator_auroc)
        );
        assert!(
            tur_unv.corpus_boss_discriminator_auroc.is_finite()
                && (0.0..=1.0).contains(&tur_unv.corpus_boss_discriminator_auroc)
        );
        assert!(!tur_unv.t3_automated_passed);
        assert!(serde_json::to_string(&tur_unv).is_ok());
    }
}
