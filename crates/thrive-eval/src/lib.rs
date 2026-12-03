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
    TuringEvalReport, compute_roc_auroc, extract_clip_features_12d, run_strict_t3_turing_audit,
    run_turing_benchmark,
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
        assert!(add_rep.mirror_ks5_passed);
        assert!(add_rep.rl_p7_ks8_clear);
        assert!(add_rep.ccs_monotonic_ok);
        for a in &add_rep.ablations {
            if matches!(a.id.as_str(), "A1" | "A2" | "A3" | "A5") {
                assert_eq!(
                    a.veto_while_rising_seeds, 0,
                    "Ablation {} MUST collapse veto-while-rising to 0/5",
                    a.id
                );
            }
        }
        assert!(add_rep.t4_gate_passed, "T4 gate must pass cleanly on live GPU brain");

        // 2. Live GPU T3 Rocket League Turing Kinematic + Discriminator Benchmark (`elite` vs `machine`)
        let tur_rep = run_turing_benchmark(&env, &kernels, &brain, 2, 6, 4.0, 0x7021)
            .expect("T3 Turing benchmark");
        println!(
            "[T3][thrive-eval] elite AUROC={:.3} (KS-9={}) vs machine AUROC={:.3} (rejected={}) | T3_PASS={}",
            tur_rep.elite_discriminator_auroc,
            tur_rep.ks9_elite_passed,
            tur_rep.machine_discriminator_auroc,
            tur_rep.machine_control_rejected,
            tur_rep.t3_automated_passed
        );
        assert!(tur_rep.ks9_elite_passed);
        assert!(tur_rep.machine_control_rejected);
    }
}
