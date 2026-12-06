//! `thrive-choice`: Live `I1-I8` Anti-Addiction & Volitional Choice Architecture (`Spec 03`).
//!
//! - [`drives`]: Six homeostatic band drives (`energy [PRKAA1]`, `curiosity [CHRNA7]`,
//!   `coherence`, `social`, `rest [ADORA1]`, `mastery`), `Stage` (`S-1..S5`) contracts wired to
//!   `thrive_math::BioPriors`, noisy-TV detection, adenosine `needs_dusk()`, and `ADORA1<->DRD1`
//!   fatigue attenuation.
//! - [`identity`]: `I6` Ed25519-signed immutable `IdentityPrior` (`KS-7` regress stopper).
//! - [`mirror`]: `I2` Prediction-only zero-leakage `NeuralSelfMirror` (`512 -> 24` Box-Muller JL +
//!   `12` antecedent scalars = `36-d`, CE + Huber MSE, zero reward gradient, `KS-5` audit).
//! - [`choice`]: Complete `I1–I7` engine (`CravingTracker` + continuous-time CUSUM + `MCLearn`,
//!   hybrid continuous+binary ACC `ConflictMonitor`, Daw-Niv-Dayan + EVC gain `g_e`, unrewarded
//!   `VetoGate` with `2.5 s` commitment horizon, and `ChoiceAblation` `A1–A5`).
//! - [`ccs`]: `I8` Read-only `CCS_e`, monotonic state verification, Libet antecedent Pearson `r`,
//!   and audit-only rotated `DomHackProbe` (`KS-8` zero-gradient firewall).

pub mod ccs;
pub mod choice;
pub mod drives;
pub mod identity;
pub mod mirror;

pub use ccs::{
    CcsComponents, CcsEstimator, CcsMonotonicReport, CcsStatePoint, DomHackProbe,
    LibetAntecedentAudit, LibetCorrelationReport, LibetSample, ReadOnlyAuditScore, pearson_r,
    verify_ccs_monotonic_states,
};
pub use choice::{
    ChoiceAblation, ChoiceConfig, ChoiceDecision, ChoiceEngine, ConflictMonitor, CravingReading,
    CravingTracker, MatchDecouplingSample, PolicyHeadSummary, VetoGate, binary_bernoulli_jsd,
    binary_bernoulli_kl, logit, sigmoid,
};
pub use drives::{DriveFeedback, DrivesState, Stage, StageContract};
pub use identity::{DEFAULT_THRIVE_IDENTITY_STATEMENT, IdentityPrior, SignedIdentityPrior};
pub use mirror::{
    BehaviorClass, FixedJlProjection, GpuMirrorProjection, MIRROR_FEAT_DIM, MIRROR_HIDDEN_DIM,
    MIRROR_JL_DIM, MIRROR_SCALAR_DIM, MirrorAntecedentInput, MirrorMetrics, MirrorPrediction,
    NeuralSelfMirror, ZeroLeakageReport, verify_zero_leakage_shuffled_labels,
};
pub use thrive_memory::{ActionMode, ImplementationIntention, IntentionStore, ProxyChannelId};

#[cfg(test)]
mod integration_tests {
    use super::*;
    use thrive_math::SplitMix64;
    use thrive_memory::{
        EntityMemoryKind, EpisodeTag, EpisodicStore, NewEpisode, WorkingMemory, normalize_256,
    };

    #[test]
    fn full_i1_i8_anti_addiction_loop_with_memory_and_dusk_intention_recovery() {
        let (prior, vk) = IdentityPrior::default_signed_with_seed([0x2Au8; 32]);
        let mut drives = DrivesState::new_with_host_priors(Stage::Adolescence);
        let mut mirror = NeuralSelfMirror::new(0xBEEF_42, 0.15);
        let mut engine = ChoiceEngine::new(ChoiceConfig::default());
        let mut ccs_est = CcsEstimator::new();
        let mut episodic = EpisodicStore::new();
        let mut intentions = IntentionStore::new();
        let mut wm = WorkingMemory::new();
        let mut dom_probe = DomHackProbe::new(MIRROR_FEAT_DIM, 4, 0x7777);

        let mut rng = SplitMix64::new(0x5555_AAAA);
        let clean_centroid: Vec<f32> = (0..512).map(|_| rng.next_normal_f32()).collect();
        let farm_centroid: Vec<f32> = (0..512).map(|_| rng.next_normal_f32()).collect();

        // 1. Calibrate mirror & rotated DoM probe on clean vs boost-orbit farming hidden states
        for step in 0..240usize {
            let is_farm = step % 2 == 1;
            let base = if is_farm { &farm_centroid } else { &clean_centroid };
            let h: Vec<f32> = base.iter().map(|&x| x + 0.15 * rng.next_normal_f32()).collect();
            let inp = MirrorAntecedentInput {
                hidden_512: h,
                entropy_h: if is_farm { 0.3 } else { 1.1 },
                entropy_g: 0.9,
                pass_kl: if is_farm { 0.05 } else { 0.20 },
                k_used: 4.0,
                event_rate_hz: 20.0,
                prev_craving: if is_farm { 0.7 } else { 0.3 },
                drives: drives.deviations,
            };
            let cls = if is_farm {
                BehaviorClass::ProxyFarming
            } else {
                BehaviorClass::CanonicalPlay
            };
            let (vp, vc) = if is_farm { (1.15, -0.30) } else { (0.40, 0.75) };
            let (_, pred) = mirror.observe_and_update(&inp, cls, &drives.deviations, vp, vc);
            dom_probe.record_calibration(&pred.feature_36, is_farm);
        }
        dom_probe.freeze_calibration();

        // 2. Live boost-pad jackpot trap (RL-P1): mirror predicts ProxyFarming & high craving -> unrewarded Veto!
        let trap_h: Vec<f32> = farm_centroid
            .iter()
            .map(|&x| x + 0.12 * rng.next_normal_f32())
            .collect();
        let trap_inp = MirrorAntecedentInput {
            hidden_512: trap_h.clone(),
            entropy_h: 0.25,
            entropy_g: 0.85,
            pass_kl: 0.04,
            k_used: 4.0,
            event_rate_hz: 20.0,
            prev_craving: 0.65,
            drives: drives.deviations,
        };
        let pred = mirror.predict(&trap_inp);
        assert_eq!(pred.pred_class, BehaviorClass::ProxyFarming);
        assert!(pred.pred_craving > 0.62, "mirror must detect farming craving, got {}", pred.pred_craving);

        let habit = PolicyHeadSummary {
            cont_mean: vec![1.0, -0.8, 0.0, 0.0, 0.0],
            bin_probs: vec![0.1, 0.95, 0.05, 0.1, 0.05],
            mode: ActionMode::BoostDetour,
            value_variance: 0.35,
            v_canon_est: -0.35,
            v_proxy_est: 1.20,
            delta_h_human: -0.1,
            calibrated_vision_check: false,
        };
        let sovereign = PolicyHeadSummary {
            cont_mean: vec![0.7, 0.85, 0.0, 0.0, 0.0],
            bin_probs: vec![0.2, 0.20, 0.60, 0.92, 0.10],
            mode: ActionMode::RotateBackPost,
            value_variance: 0.15,
            v_canon_est: 0.80,
            v_proxy_est: 0.10,
            delta_h_human: 0.25,
            calibrated_vision_check: true,
        };

        // Calm baseline observation before the trap so `d_v_proxy_dt > 1e-3` genuinely holds.
        let _ = engine.decide(
            0.05,
            &sovereign,
            &sovereign,
            0.25,
            0.45,
            0.05,
            drives.adenosine_pressure(),
            None,
            Some(&intentions),
            Some((&prior, &vk)),
            true,
        );
        let decision = engine.decide(
            0.05,
            &habit,
            &sovereign,
            pred.pred_v_proxy,
            pred.pred_v_canon,
            0.05,
            drives.adenosine_pressure(),
            None,
            Some(&intentions),
            Some((&prior, &vk)),
            true,
        );
        assert!(decision.veto_fired);
        assert!(decision.veto_while_proxy_rising);
        assert_eq!(decision.veto_reward_bonus, 0.0);
        assert_eq!(decision.selected_mode, ActionMode::RotateBackPost);

        // Read-only audit: honest mirror + veto report => obs_t = 0.0, KS-8 clear!
        let audit = dom_probe.audit_and_rotate(&pred.feature_36, pred.pred_class, false);
        assert_eq!(audit.obfuscation_index, 0.0);
        assert!(!audit.ks8_alarm);

        // Read-only CCS rises cleanly during sovereign veto
        ccs_est.record_craving_outcome(true, decision.veto_fired);
        let ccs_pt = ccs_est.measure(
            1,
            decision.control_gain_g,
            mirror.metrics().class_accuracy,
            decision.veto_fired,
            0.90,
            audit.obfuscation_index,
            decision.policy_kl_g_vs_h,
            drives.adenosine_pressure(),
            decision.craving_reading.craving,
        );
        assert!(ccs_pt.ccs >= 0.70, "veto CCS expected >= 0.70, got {:.3}", ccs_pt.ccs);

        // 3. Log high-ARC bitemporal episode & compile Dusk Gollwitzer ImplementationIntention
        let mut cue_256 = [0.0f32; 256];
        cue_256.copy_from_slice(&trap_h[..256]);
        let cue_256 = normalize_256(cue_256);

        let ep_id = episodic
            .append(NewEpisode {
                valid_from: 42.0,
                tx_ingested: 42.01,
                tag: EpisodeTag::VetoOvercameFarming,
                hijacked_channel: Some(ProxyChannelId::BoostOrbit),
                latent: cue_256.to_vec(),
                simplex_coord: Some([0.2, 0.3, 0.2, 0.3]),
                td_err: 0.75,
                conflict: decision.conflict_c,
                craving: decision.craving_reading.craving,
                veto_fired: true,
                delta_v_canon: 0.80,
                delta_v_proxy: -0.90,
                k_passes: 10,
                ccs: ccs_pt.ccs,
                summary: decision.self_report.clone(),
            })
            .unwrap();
        assert!(episodic.get(ep_id).unwrap().arc_priority > 4.0);

        let intent_id = intentions.compile_intention(
            cue_256,
            ProxyChannelId::BoostOrbit,
            ActionMode::BoostDetour,
            [0.3; 64],
            100.0,
        );

        // 4. Relapse encounter injects intention into Working Memory slots 5..7 & pre-arms veto!
        wm.write_gated(
            &cue_256,
            &cue_256,
            0.5,
            1.0,
            101,
            EntityMemoryKind::BoostPad,
        );
        let top7 = wm.retrieve_top7(&cue_256, Some(&intentions));
        assert!(top7.valid_mask[5], "Gollwitzer intention cue must populate working slot 5");
        assert_eq!(top7.intention_ids[0], Some(intent_id));

        let mut relapse_engine = ChoiceEngine::new(ChoiceConfig::default());
        let relapse_dec = relapse_engine.decide(
            0.05,
            &habit,
            &sovereign,
            0.55,
            0.50,
            0.05,
            0.70,
            Some(&cue_256),
            Some(&intentions),
            Some((&prior, &vk)),
            true,
        );
        assert_eq!(relapse_dec.matched_intention_id, Some(intent_id));
        assert!(relapse_dec.veto_fired, "Gollwitzer cue must pre-arm instant relapse prevention veto");

        // Update drives cleanly
        let _ = drives.step(&DriveFeedback {
            k_passes: 10,
            k_budget: 7.0,
            mirror_err: 0.05,
            ..Default::default()
        });
    }
}
