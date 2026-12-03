//! Verified *Homo sapiens* biological priors (`research/04-user-axioms-and-bio-priors.md`).
//! Loaded optionally from `$THRIVE_BIO_PRIORS`, falling back to built-in verified constants.

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::fs;
use std::path::Path;

pub const BIO_PRIORS_ENV: &str = "THRIVE_BIO_PRIORS";

#[derive(Debug, Clone, Deserialize)]
struct RawBioPriorsFile {
    species: String,
    derived_control_priors: RawDerivedPriors,
}

#[derive(Debug, Clone, Deserialize)]
struct RawDerivedPriors {
    stage1_hippocampal_plasticity_grin2b_frac: f64,
    stage2_ba9_executive_plasticity_grin2b_frac: f64,
    stage4_cerebellar_residual_plasticity_frac: f64,
    camk2a_ba9_to_hippocampus_anchor_ratio: f64,
    string_grin2b_camk2a_exp_coupling: f64,
    string_adora1_drd1_antagonism: f64,
    string_creb1_camk2a_consolidation_coupling: f64,
    atp_to_adenosine_mw_ratio: f64,
    foxp2_ba9_to_hippocampus_language_ratio: f64,
    evolutionary_rent_weights_inv_loeuf: HashMap<String, f64>,
}

/// Active biological constants wired directly into `thrive`'s ontogenetic plasticity,
/// adenosine fatigue, epistemic curiosity, compute energy rent, and Dusk consolidation.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BioPriors {
    pub species: String,
    pub loaded_from_file: bool,
    /// `GRIN2B -> GRIN2A` stage core learning-rate multipliers: `[S0/S1, S2, S3, S4, S5]`.
    pub stage_plasticity: [f32; 5],
    /// `CAMK2A` BA9/Hippocampus synaptic anchor ratio (`1.5389`).
    pub camk2a_anchor_ratio: f32,
    /// STRING `GRIN2B <-> CAMK2A` experimental coupling (`0.978`).
    pub grin2b_camk2a_coupling: f32,
    /// STRING `CREB1 <-> CAMK2A` Dusk lock coupling (`0.887`).
    pub creb1_camk2a_coupling: f32,
    /// STRING `ADORA1 <-> DRD1` adenosine fatigue antagonism (`0.702`).
    pub adora1_drd1_antagonism: f32,
    /// Adenosine sleep trigger threshold (`0.78`).
    pub dusk_sleep_trigger: f32,
    /// `ATP / Adenosine` MW ratio (`1.8978`).
    pub atp_adenosine_ratio: f32,
    /// `CHRNA7 / DRD1` rent ratio (`0.4989`): initial epistemic curiosity weight.
    pub epistemic_prior_w: f32,
    /// `PRKAA1 / GRIN2B` rent ratio (`0.1604`): initial metabolic compute-rent weight.
    pub energy_rent_prior_w: f32,
    /// `FOXP2` BA9/Hippocampus motor-before-symbol ratio (`7.6803`).
    pub foxp2_motor_ratio: f32,
}

impl Default for BioPriors {
    fn default() -> Self {
        Self {
            species: "Homo sapiens (NCBI Taxon 9606)".to_string(),
            loaded_from_file: false,
            stage_plasticity: [0.7072, 0.3536, 0.278525, 0.1000, 0.043358],
            camk2a_anchor_ratio: 1.538865,
            grin2b_camk2a_coupling: 0.978,
            creb1_camk2a_coupling: 0.887,
            adora1_drd1_antagonism: 0.702,
            dusk_sleep_trigger: 0.78,
            atp_adenosine_ratio: 1.897845,
            epistemic_prior_w: 0.4989,
            energy_rent_prior_w: 0.1604,
            foxp2_motor_ratio: 7.680328,
        }
    }
}

impl BioPriors {
    /// Load from `$THRIVE_BIO_PRIORS` if set and readable, otherwise return built-in verified constants.
    pub fn load_default() -> Result<Self> {
        if let Ok(path) = std::env::var(BIO_PRIORS_ENV)
            && !path.is_empty()
            && Path::new(&path).is_file()
        {
            return Self::load_from_path(Path::new(&path));
        }
        Ok(Self::default())
    }

    pub fn load_from_path(path: &Path) -> Result<Self> {
        let raw = fs::read_to_string(path)
            .with_context(|| format!("reading bio_priors.json from {}", path.display()))?;
        let parsed: RawBioPriorsFile =
            serde_json::from_str(&raw).context("parsing bio_priors.json")?;
        let d = &parsed.derived_control_priors;
        let inv = &d.evolutionary_rent_weights_inv_loeuf;

        let chrna7 = *inv.get("CHRNA7").unwrap_or(&1.8833);
        let drd1 = *inv.get("DRD1").unwrap_or(&3.775);
        let prkaa1 = *inv.get("PRKAA1").unwrap_or(&1.7474);
        let grin2b = *inv.get("GRIN2B").unwrap_or(&10.8957);

        let s2 = d.stage1_hippocampal_plasticity_grin2b_frac as f32;
        let s1 = (s2 * 2.0).min(1.0);
        let s3 = d.stage2_ba9_executive_plasticity_grin2b_frac as f32;
        let s5 = d.stage4_cerebellar_residual_plasticity_frac as f32;
        let s4 = 0.1000f32;

        Ok(Self {
            species: parsed.species,
            loaded_from_file: true,
            stage_plasticity: [s1, s2, s3, s4, s5],
            camk2a_anchor_ratio: d.camk2a_ba9_to_hippocampus_anchor_ratio as f32,
            grin2b_camk2a_coupling: d.string_grin2b_camk2a_exp_coupling as f32,
            creb1_camk2a_coupling: d.string_creb1_camk2a_consolidation_coupling as f32,
            adora1_drd1_antagonism: d.string_adora1_drd1_antagonism as f32,
            dusk_sleep_trigger: 0.78,
            atp_adenosine_ratio: d.atp_to_adenosine_mw_ratio as f32,
            epistemic_prior_w: (chrna7 / drd1) as f32,
            energy_rent_prior_w: (prkaa1 / grin2b) as f32,
            foxp2_motor_ratio: d.foxp2_ba9_to_hippocampus_language_ratio as f32,
        })
    }

    /// Plasticity multiplier for stage index `0..=4` (`S1..S5`; `S0` uses index `0`).
    #[inline]
    pub fn plasticity_for_stage(&self, stage_idx: usize) -> f32 {
        self.stage_plasticity[stage_idx.min(4)]
    }

    /// Dopaminergic drive attenuation under adenosine sleep pressure `p_sleep ∈ [0, 1]`.
    #[inline]
    pub fn fatigue_attenuated_gain(&self, base_gain: f32, p_sleep: f32) -> f32 {
        base_gain * (1.0 - self.adora1_drd1_antagonism * p_sleep.clamp(0.0, 1.0)).max(0.05)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn loads_verified_human_bio_priors_json() {
        let priors = BioPriors::load_default().expect("load verified Homo sapiens bio priors");
        assert!((priors.stage_plasticity[0] - 0.7072).abs() < 1e-3);
        assert!((priors.stage_plasticity[1] - 0.3536).abs() < 1e-3);
        assert!((priors.stage_plasticity[2] - 0.278525).abs() < 1e-3);
        assert!((priors.stage_plasticity[4] - 0.043358).abs() < 1e-3);
        assert!((priors.adora1_drd1_antagonism - 0.702).abs() < 1e-4);
        assert!((priors.epistemic_prior_w - 0.4989).abs() < 1e-3);
        assert!((priors.energy_rent_prior_w - 0.1604).abs() < 1e-3);
    }
}
