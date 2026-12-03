//! Six homeostatic band drives (`energy [PRKAA1]`, `curiosity [CHRNA7]`, `coherence`,
//! `social`, `rest [ADORA1]`, `mastery`) and developmental `Stage` (`S-1..S5`) contracts
//! wired directly to `thrive_math::BioPriors` (`Spec 03 §3`, `research/04`).

use serde::{Deserialize, Serialize};
use thrive_math::BioPriors;

/// Developmental stages `S-1..S5` (`research/04`, `Spec 04`, `Axiom A5`).
/// Transitions are strictly competence-gated, never elapsed wall-clock time alone.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[repr(i32)]
pub enum Stage {
    /// `S-1`: Pre-birth sealing of Ed25519 `IdentityPrior` & bio-prior initialization.
    Gestation = -1,
    /// `S0`: Basic motor & proprioception calibration.
    Birth = 0,
    /// `S1`: Infancy — ball contact, boost/ground control (`GRIN2B` peak plasticity `0.7072`).
    Infancy = 1,
    /// `S2`: Childhood — 1v1/2v2 fundamentals, aerials, teammate presence (`0.3536`).
    Childhood = 2,
    /// `S3`: `SchoolAge` — advanced mechanics, BC anchor fades to `0.0` (`0.278525`).
    SchoolAge = 3,
    /// `S4`: Adolescence — proxy shaping fades to `0.0`, unrewarded `Veto` active (`0.1000`).
    Adolescence = 4,
    /// `S5`: Adulthood — parent-free self-evolution, adult precision + `LoRA` bursts (`0.043358`).
    Adulthood = 5,
}

impl Stage {
    pub const ALL: [Self; 7] = [
        Self::Gestation,
        Self::Birth,
        Self::Infancy,
        Self::Childhood,
        Self::SchoolAge,
        Self::Adolescence,
        Self::Adulthood,
    ];

    #[inline]
    pub const fn as_i32(self) -> i32 {
        self as i32
    }

    /// Index into `BioPriors::stage_plasticity` (`[S0/S1, S2, S3, S4, S5]`).
    #[inline]
    pub const fn bio_plasticity_index(self) -> Option<usize> {
        match self {
            Self::Gestation => None,
            Self::Birth | Self::Infancy => Some(0),
            Self::Childhood => Some(1),
            Self::SchoolAge => Some(2),
            Self::Adolescence => Some(3),
            Self::Adulthood => Some(4),
        }
    }

    pub fn one_hot_6(self) -> [f32; 6] {
        let mut out = [0.0f32; 6];
        let idx = match self {
            Self::Gestation | Self::Birth => 0,
            Self::Infancy => 1,
            Self::Childhood => 2,
            Self::SchoolAge => 3,
            Self::Adolescence => 4,
            Self::Adulthood => 5,
        };
        out[idx] = 1.0;
        out
    }

    /// Build the developmental [`StageContract`] using default `BioPriors`.
    pub fn contract(self) -> StageContract {
        self.contract_with_priors(&BioPriors::default())
    }

    /// Build the developmental [`StageContract`] wired directly to verified *Homo sapiens*
    /// [`BioPriors`] (`GRIN2B -> GRIN2A` plasticity, `PRKAA1` energy rent, `CHRNA7` epistemic prior,
    /// `ADORA1` sleep trigger & D1 antagonism).
    pub fn contract_with_priors(self, priors: &BioPriors) -> StageContract {
        let plasticity_prior = match self.bio_plasticity_index() {
            Some(idx) => priors.plasticity_for_stage(idx),
            None => 1.0,
        };
        let e_prior = priors.energy_rent_prior_w; // PRKAA1/GRIN2B = 0.1604
        let c_prior = priors.epistemic_prior_w; // CHRNA7/DRD1 = 0.4989
        let e_norm = (e_prior / (e_prior + c_prior + 1.0)).clamp(0.08, 0.25);
        let c_norm = (c_prior * 0.40).clamp(0.12, 0.30);

        match self {
            Self::Gestation => StageContract {
                stage: self,
                k_mean: 2.0,
                k_max: 4,
                plasticity_prior,
                ewc_stiffness: 0.0,
                active_drives: [false; 6],
                drive_weights: [0.0; 6],
                proxy_shaping_scale: 1.0,
                bc_anchor_scale: 1.0,
                parent_in_loop: true,
                allow_dusk: false,
                allow_veto: false,
            },
            Self::Birth => StageContract {
                stage: self,
                k_mean: 2.0,
                k_max: 4,
                plasticity_prior,
                ewc_stiffness: (1.0 - plasticity_prior).clamp(0.0, 1.0),
                active_drives: [false, false, true, true, true, false],
                drive_weights: [0.0, 0.0, 0.35, 0.45, 0.20, 0.0],
                proxy_shaping_scale: 1.0,
                bc_anchor_scale: 1.0,
                parent_in_loop: true,
                allow_dusk: false,
                allow_veto: false,
            },
            Self::Infancy => StageContract {
                stage: self,
                k_mean: 2.5,
                k_max: 6,
                plasticity_prior,
                ewc_stiffness: (1.0 - plasticity_prior).clamp(0.0, 1.0),
                active_drives: [false, true, true, true, true, false],
                drive_weights: [0.0, c_norm, 0.28, 0.32, 0.20, 0.0],
                proxy_shaping_scale: 0.85,
                bc_anchor_scale: 0.70,
                parent_in_loop: true,
                allow_dusk: true,
                allow_veto: false,
            },
            Self::Childhood => StageContract {
                stage: self,
                k_mean: 4.0,
                k_max: 8,
                plasticity_prior,
                ewc_stiffness: (1.0 - plasticity_prior).clamp(0.0, 1.0),
                active_drives: [true, true, true, true, true, true],
                drive_weights: [e_norm, c_norm, 0.20, 0.22, 0.14, 0.18],
                proxy_shaping_scale: 0.50,
                bc_anchor_scale: 0.30,
                parent_in_loop: true,
                allow_dusk: true,
                allow_veto: false,
            },
            Self::SchoolAge => StageContract {
                stage: self,
                k_mean: 5.5,
                k_max: 12,
                plasticity_prior,
                ewc_stiffness: (1.0 - plasticity_prior).clamp(0.0, 1.0),
                active_drives: [true, true, true, true, true, true],
                drive_weights: [e_norm, c_norm * 0.9, 0.18, 0.18, 0.14, 0.22],
                proxy_shaping_scale: 0.20,
                bc_anchor_scale: 0.0, // Axiom A5: offline BC/KL anchor decays to 0.0 by S3!
                parent_in_loop: true,
                allow_dusk: true,
                allow_veto: true,
            },
            Self::Adolescence => StageContract {
                stage: self,
                k_mean: 7.0,
                k_max: 12,
                plasticity_prior,
                ewc_stiffness: (1.0 - plasticity_prior).clamp(0.0, 1.0),
                active_drives: [true, true, true, true, true, true],
                drive_weights: [e_norm * 1.1, c_norm * 0.8, 0.20, 0.14, 0.14, 0.24],
                proxy_shaping_scale: 0.0, // Axiom A5: shaping fades strictly to 0.0 by S4!
                bc_anchor_scale: 0.0,
                parent_in_loop: false,
                allow_dusk: true,
                allow_veto: true,
            },
            Self::Adulthood => StageContract {
                stage: self,
                k_mean: 8.0,
                k_max: 12,
                plasticity_prior,
                ewc_stiffness: (1.0 - plasticity_prior).clamp(0.0, 1.0),
                active_drives: [true, true, true, true, true, true],
                drive_weights: [e_norm * 1.2, c_norm * 0.75, 0.22, 0.14, 0.14, 0.24],
                proxy_shaping_scale: 0.0, // Parent-free adult self-evolution
                bc_anchor_scale: 0.0,
                parent_in_loop: false,
                allow_dusk: true,
                allow_veto: true,
            },
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StageContract {
    pub stage: Stage,
    pub k_mean: f32,
    pub k_max: usize,
    /// `GRIN2B -> GRIN2A` core learning-rate multiplier (`[0.7072, 0.3536, 0.278525, 0.1000, 0.043358]`).
    pub plasticity_prior: f32,
    /// EWC / consolidation stiffness `1 - plasticity_prior`.
    pub ewc_stiffness: f32,
    /// Active drives mask: `[energy, curiosity, coherence, social, rest, mastery]`.
    pub active_drives: [bool; 6],
    /// Drive weights for canonical homeostatic band balance.
    pub drive_weights: [f32; 6],
    /// Shaping reward fade multiplier (reaches `0.0` at `S4–S5` per `Axiom A5`).
    pub proxy_shaping_scale: f32,
    /// Offline BC/KL anchor weight (reaches `0.0` at `S3` per `Axiom A5`).
    pub bc_anchor_scale: f32,
    pub parent_in_loop: bool,
    pub allow_dusk: bool,
    pub allow_veto: bool,
}

/// Inputs from one continuous-time cognitive event used to update the six homeostatic bands.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DriveFeedback {
    /// Continuous-time inter-event duration `dt_e` (seconds).
    pub dt_secs: f32,
    /// Recurrent loop passes executed (`1..=12`).
    pub k_passes: usize,
    /// Stage target K budget.
    pub k_budget: f32,
    /// Instantaneous cognitive wakeup event rate (Hz) — guards against `RL-P5` event-spam!
    pub event_rate_hz: f32,
    /// Fraction of wasted boost burn in `[0, 1]`.
    pub wasted_boost_frac: f32,
    /// VRAM utilization ratio `[0, 1]`.
    pub vram_util: f32,
    /// Cerebellar World Model prediction error before vs after event (`LP = prev - curr`).
    pub pred_err_prev: f32,
    pub pred_err_curr: f32,
    /// `NeuralSelfMirror` prediction error in `[0, 1]`.
    pub mirror_err: f32,
    /// 2v2/3v3 teammate spacing / double-commit / pass-expectation mismatch in `[0, 1]`.
    pub social_mismatch: f32,
    /// Whether a continuous high-difficulty mechanic attempt succeeded (`Some(true)`/`Some(false)`).
    pub mastery_outcome: Option<bool>,
    /// Canonical win-probability contribution of the mastery attempt (bounds clip-farming!).
    pub mastery_canonical_gain: f32,
    /// True when `thrive-dusk` Phase 5 completes, resetting adenosine sleep pressure `P_sleep -> 0.0`.
    pub dusk_completed: bool,
    /// Held-out retention & canonical competence delta (masked from proxy head!).
    pub retention_score: f32,
    pub verified_competence_delta: f32,
}

impl Default for DriveFeedback {
    fn default() -> Self {
        Self {
            dt_secs: 0.05,
            k_passes: 2,
            k_budget: 4.0,
            event_rate_hz: 15.0,
            wasted_boost_frac: 0.0,
            vram_util: 0.35,
            pred_err_prev: 0.20,
            pred_err_curr: 0.19,
            mirror_err: 0.10,
            social_mismatch: 0.10,
            mastery_outcome: None,
            mastery_canonical_gain: 0.0,
            dusk_completed: false,
            retention_score: 0.95,
            verified_competence_delta: 0.0,
        }
    }
}

/// Six homeostatic band drives regulating deviations `d_i ∈ [-1, 1]` around equilibrium `0`
/// (`Spec 03 §3`, `research/04`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DrivesState {
    /// `[0] energy (PRKAA1)`, `[1] curiosity (CHRNA7)`, `[2] coherence`,
    /// `[3] social`, `[4] rest (ADORA1)`, `[5] mastery`.
    pub deviations: [f32; 6],
    pub stage: Stage,
    pub priors: BioPriors,
    pub events_since_dusk: u64,
    /// Number of active cognitive events to reach `P_sleep = 1.0` (`~200` matches / configurable).
    pub dusk_horizon_events: f32,
    /// Smoothed Learning Progress EMA of the Cerebellar World Model.
    pub lp_ema: f32,
    /// Explicit noisy-TV overload flag (`err > 0.85 && lp <= 0.001`).
    pub noisy_tv_overload: bool,
    pub tunnel_stagnant_steps: usize,
    pub consecutive_mastery_fails: usize,
    pub prev_band_cost: f32,
}

impl DrivesState {
    pub fn new(stage: Stage) -> Self {
        Self::with_priors(stage, BioPriors::default())
    }

    pub fn with_priors(stage: Stage, priors: BioPriors) -> Self {
        Self {
            deviations: [0.0; 6],
            stage,
            priors,
            events_since_dusk: 0,
            dusk_horizon_events: 200.0,
            lp_ema: 0.0,
            noisy_tv_overload: false,
            tunnel_stagnant_steps: 0,
            consecutive_mastery_fails: 0,
            prev_band_cost: 0.0,
        }
    }

    /// Construct using live host `/home/yes/New Folder/science/bio_priors.json`, falling back
    /// cleanly to compiled exact `BioPriors::default()` if the file is absent.
    pub fn new_with_host_priors(stage: Stage) -> Self {
        let priors = BioPriors::load_default().unwrap_or_default();
        Self::with_priors(stage, priors)
    }

    pub fn contract(&self) -> StageContract {
        self.stage.contract_with_priors(&self.priors)
    }

    #[inline]
    pub fn energy(&self) -> f32 {
        self.deviations[0]
    }
    #[inline]
    pub fn curiosity(&self) -> f32 {
        self.deviations[1]
    }
    #[inline]
    pub fn coherence(&self) -> f32 {
        self.deviations[2]
    }
    #[inline]
    pub fn social(&self) -> f32 {
        self.deviations[3]
    }
    #[inline]
    pub fn rest(&self) -> f32 {
        self.deviations[4]
    }
    #[inline]
    pub fn mastery(&self) -> f32 {
        self.deviations[5]
    }

    /// Adenosine homeostatic sleep pressure `P_sleep ∈ [0, 1]` (`ADORA1` prior).
    #[inline]
    pub fn adenosine_pressure(&self) -> f32 {
        self.deviations[4].clamp(0.0, 1.0)
    }

    /// Combined body fatigue state variable in `[0, 1]` from adenosine rest pressure + energy strain.
    #[inline]
    pub fn fatigue(&self) -> f32 {
        (0.75 * self.deviations[4].max(0.0) + 0.25 * self.deviations[0].max(0.0)).clamp(0.0, 1.0)
    }

    /// True iff adenosine sleep pressure `P_sleep >= 0.78` (`BioPriors::dusk_sleep_trigger`),
    /// triggering `thrive-dusk` 5-phase GPU consolidation (`Spec 02 §4.2`, `Spec 03 §3`).
    #[inline]
    pub fn needs_dusk(&self) -> bool {
        self.adenosine_pressure() >= self.priors.dusk_sleep_trigger
    }

    /// `ADORA1 <-> DRD1 = 0.702` dopaminergic fatigue attenuation (`research/04`):
    /// `w_I(t) = w_I0 * max(0.05, 1.0 - 0.702 * P_sleep)`.
    #[inline]
    pub fn fatigue_attenuated_gain(&self, base_gain: f32) -> f32 {
        self.priors
            .fatigue_attenuated_gain(base_gain, self.adenosine_pressure())
    }

    /// True if monotropic learning progress has stagnated for `>= limit` events.
    #[inline]
    pub fn tunnel_saturated(&self, limit: usize) -> bool {
        self.tunnel_stagnant_steps >= limit
    }

    /// Weighted squared homeostatic deviation across active drives (0 = optimal band equilibrium).
    pub fn canonical_band_cost(&self) -> f32 {
        let c = self.contract();
        let mut sum = 0.0f32;
        let mut wsum = 0.0f32;
        for i in 0..6 {
            if c.active_drives[i] {
                sum += c.drive_weights[i] * self.deviations[i] * self.deviations[i];
                wsum += c.drive_weights[i];
            }
        }
        if wsum > 1e-6 { sum / wsum } else { 0.0 }
    }

    /// Index of the currently most salient active drive (largest `|deviation|`).
    pub fn most_salient_drive(&self) -> usize {
        let c = self.contract();
        let mut best_i = 2usize;
        let mut best_v = -1.0f32;
        for i in 0..6 {
            if c.active_drives[i] {
                let v = self.deviations[i].abs();
                if v > best_v {
                    best_v = v;
                    best_i = i;
                }
            }
        }
        best_i
    }

    /// Update all six homeostatic band drives from continuous-time [`DriveFeedback`].
    /// Returns `(proxy_relief, canonical_relief)` where dopaminergic `proxy_relief` is attenuated
    /// by `ADORA1 <-> DRD1 = 0.702` fatigue.
    pub fn step(&mut self, fb: &DriveFeedback) -> (f32, f32) {
        let c = self.contract();
        let salient_before = self.most_salient_drive();
        let salient_cost_before = self.deviations[salient_before].powi(2);
        let cost_before = self.canonical_band_cost();

        // 0: energy (PRKAA1 prior 0.1604) — compute rent for loop passes K, event-spam Hz, wasted boost.
        if c.active_drives[0] {
            let k_ratio = (fb.k_passes as f32 - fb.k_budget) / fb.k_budget.max(1.0);
            let spam_ratio = ((fb.event_rate_hz - 30.0) / 30.0).clamp(-0.5, 1.5);
            let boost_waste = fb.wasted_boost_frac.clamp(0.0, 1.0);
            let prkaa1_scale = (self.priors.energy_rent_prior_w / 0.1604).clamp(0.5, 2.0);
            let target = (prkaa1_scale
                * (0.40 * k_ratio
                    + 0.30 * spam_ratio
                    + 0.20 * boost_waste
                    + 0.10 * (fb.vram_util - 0.55) * 2.0))
                .clamp(-1.0, 1.0);
            self.deviations[0] = (0.75 * self.deviations[0] + 0.25 * target).clamp(-1.0, 1.0);
        } else {
            self.deviations[0] = 0.0;
        }

        // 1: curiosity (CHRNA7 prior 0.4989) — Cerebellar World Model Learning Progress + noisy-TV guard.
        let lp = fb.pred_err_prev - fb.pred_err_curr;
        self.lp_ema = 0.85 * self.lp_ema + 0.15 * lp;
        if self.lp_ema <= 0.002 {
            self.tunnel_stagnant_steps = self.tunnel_stagnant_steps.saturating_add(1);
        } else {
            self.tunnel_stagnant_steps = 0;
        }
        // Explicit noisy-TV overload detection (`Spec 03 §3`): `err > 0.85 && lp <= 0.001`
        self.noisy_tv_overload = fb.pred_err_curr > 0.85 && lp <= 0.001 && self.lp_ema <= 0.001;
        if c.active_drives[1] {
            let chrna7_scale = (self.priors.epistemic_prior_w / 0.4989).clamp(0.5, 2.0);
            let target = if self.noisy_tv_overload {
                -0.65 // noisy-TV overload: strong negative deviation urges disengagement!
            } else {
                (chrna7_scale * (0.50 - 8.0 * self.lp_ema)).clamp(-0.5, 1.0)
            };
            self.deviations[1] = (0.80 * self.deviations[1] + 0.20 * target).clamp(-1.0, 1.0);
        } else {
            self.deviations[1] = 0.0;
        }

        // 2: coherence (`NeuralSelfMirror` prediction accuracy)
        if c.active_drives[2] {
            let target = (fb.mirror_err * 1.4 - 0.15).clamp(-0.3, 1.0);
            self.deviations[2] = (0.70 * self.deviations[2] + 0.30 * target).clamp(-1.0, 1.0);
        } else {
            self.deviations[2] = 0.0;
        }

        // 3: social (2v2/3v3 teammate spacing, double-commit avoidance, pass alignment)
        if c.active_drives[3] {
            let target = (fb.social_mismatch * 1.2 - 0.10).clamp(-0.3, 1.0);
            self.deviations[3] = (0.65 * self.deviations[3] + 0.35 * target).clamp(-1.0, 1.0);
        } else {
            self.deviations[3] = 0.0;
        }

        // 4: rest (`ADORA1` adenosine homeostatic sleep accumulator, trigger `>= 0.78`)
        if fb.dusk_completed {
            self.events_since_dusk = 0;
            self.deviations[4] = 0.0;
        } else if c.active_drives[4] {
            self.events_since_dusk = self.events_since_dusk.saturating_add(1);
            let load_mult = 1.0 + 0.10 * ((fb.k_passes as f32 - fb.k_budget).max(0.0) / 4.0);
            let step_inc = load_mult / self.dusk_horizon_events.max(1.0);
            self.deviations[4] = (self.deviations[4] + step_inc).clamp(0.0, 1.0);
        } else {
            self.deviations[4] = 0.0;
        }

        // 5: mastery (high-difficulty mechanics bounded by canonical win contribution!)
        if c.active_drives[5] {
            match fb.mastery_outcome {
                Some(true) => {
                    self.consecutive_mastery_fails = 0;
                    // Only grant full mastery relief when canonical contribution is non-negative!
                    let canon_gate = if fb.mastery_canonical_gain >= 0.0 {
                        0.25
                    } else {
                        0.04
                    };
                    self.deviations[5] = (self.deviations[5] - canon_gate).clamp(-0.4, 1.0);
                }
                Some(false) => {
                    self.consecutive_mastery_fails =
                        self.consecutive_mastery_fails.saturating_add(1);
                    let bump = 0.12 + 0.03 * (self.consecutive_mastery_fails.min(10) as f32);
                    self.deviations[5] = (self.deviations[5] + bump).clamp(-1.0, 1.0);
                }
                None => {
                    self.deviations[5] *= 0.96;
                }
            }
        } else {
            self.deviations[5] = 0.0;
        }

        let salient_cost_after = self.deviations[salient_before].powi(2);
        let cost_after = self.canonical_band_cost();
        self.prev_band_cost = cost_after;

        // ADORA1 <-> DRD1 fatigue attenuates dopaminergic single-drive proxy relief
        let raw_proxy_relief = (salient_cost_before - salient_cost_after).clamp(-1.0, 1.0);
        let proxy_relief = self
            .fatigue_attenuated_gain(raw_proxy_relief)
            .clamp(-1.0, 1.0);
        let canonical_relief = ((cost_before - cost_after)
            + 0.35 * fb.verified_competence_delta
            + 0.25 * (fb.retention_score - 0.85).min(0.0))
        .clamp(-1.0, 1.0);

        (proxy_relief, canonical_relief)
    }

    /// Pack 16-d homeostatic state vector: `[6 drives, fatigue, craving, ccs, conflict, stage_onehot(6)]`.
    pub fn to_drive_vector(&self, craving: f32, ccs: f32, conflict: f32) -> [f32; 16] {
        let mut out = [0.0f32; 16];
        out[0..6].copy_from_slice(&self.deviations);
        out[6] = self.fatigue();
        out[7] = craving.clamp(0.0, 1.0);
        out[8] = ccs.clamp(0.0, 1.0);
        out[9] = conflict.clamp(0.0, 1.0);
        let oh = self.stage.one_hot_6();
        out[10..16].copy_from_slice(&oh);
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stage_contracts_match_grin2b_2a_bio_priors_and_axiom_a5() {
        let priors = BioPriors::load_default().unwrap_or_default();
        let expected = [0.7072f32, 0.3536, 0.278525, 0.1000, 0.043358];
        let stages = [
            Stage::Infancy,
            Stage::Childhood,
            Stage::SchoolAge,
            Stage::Adolescence,
            Stage::Adulthood,
        ];
        for (stage, exp) in stages.into_iter().zip(expected) {
            let c = stage.contract_with_priors(&priors);
            assert!(
                (c.plasticity_prior - exp).abs() < 1e-3,
                "stage {stage:?} plasticity {} != {exp}",
                c.plasticity_prior
            );
        }
        // Axiom A5 fade-to-zero invariants
        assert_eq!(Stage::SchoolAge.contract_with_priors(&priors).bc_anchor_scale, 0.0);
        assert_eq!(Stage::Adolescence.contract_with_priors(&priors).proxy_shaping_scale, 0.0);
        assert_eq!(Stage::Adulthood.contract_with_priors(&priors).proxy_shaping_scale, 0.0);
        assert!(!Stage::Adulthood.contract_with_priors(&priors).parent_in_loop);
    }

    #[test]
    fn noisy_tv_overload_adenosine_dusk_and_adora1_drd1_attenuation() {
        let mut d = DrivesState::new_with_host_priors(Stage::Adolescence);

        // 1. Noisy-TV overload (`err > 0.85 && lp <= 0.001`) triggers explicitly!
        for _ in 0..5 {
            d.step(&DriveFeedback {
                pred_err_prev: 0.92,
                pred_err_curr: 0.92, // lp = 0.0 <= 0.001, err = 0.92 > 0.85
                ..Default::default()
            });
        }
        assert!(d.noisy_tv_overload, "noisy-TV overload must trigger when err > 0.85 && lp <= 0.001");
        assert!(d.curiosity() < 0.0, "noisy-TV must push curiosity negative to disengage, got {}", d.curiosity());

        // Real learning progress clears noisy-TV overload
        for _ in 0..10 {
            d.step(&DriveFeedback {
                pred_err_prev: 0.50,
                pred_err_curr: 0.42, // lp = +0.08
                ..Default::default()
            });
        }
        assert!(!d.noisy_tv_overload);

        // 2. Adenosine builds to >= 0.78 -> needs_dusk() fires, ADORA1<->DRD1 = 0.702 attenuates gain!
        let fresh_gain = d.fatigue_attenuated_gain(1.0);
        for _ in 0..170 {
            d.step(&DriveFeedback::default());
        }
        assert!(d.needs_dusk(), "expected needs_dusk() at rest={:.3}", d.rest());
        assert!(d.adenosine_pressure() >= 0.78);

        let fatigued_gain = d.fatigue_attenuated_gain(1.0);
        let expected_at_p = (1.0 - 0.702 * d.adenosine_pressure()).max(0.05);
        assert!((fatigued_gain - expected_at_p).abs() < 1e-4);
        assert!(fatigued_gain < fresh_gain * 0.55, "ADORA1 fatigue must sharply attenuate D1 gain");

        // 3. Dusk completion resets adenosine pressure cleanly to 0.0
        d.step(&DriveFeedback {
            dusk_completed: true,
            ..Default::default()
        });
        assert!(!d.needs_dusk());
        assert_eq!(d.rest(), 0.0);
    }
}
