//! Per-mind evolvable [`EvoGenome`] (`Spec 04 §4.1`), 6-D Behavioral Descriptor for `RePPO`,
//! Fast/Slow `MO-MF-PBT` cohorts (`P = 16`), exact 3D non-dominated Pareto front & hypervolume
//! calculation (`Elo x Human-Likeness x SovereignIntegrity`), and task-agnostic restarts.
//!
//! **KS-7 Invariant:** `IdentityPrior` is strictly immutable and excluded from [`EvoGenome`].

use serde::{Deserialize, Serialize};
use thrive_choice::Stage;
use thrive_math::{BioPriors, SplitMix64};

pub const POPULATION_SIZE: usize = 16;
pub const FAST_COHORT_COUNT: usize = 8;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Cohort {
    Fast,
    Slow,
}

impl Cohort {
    pub const fn label(self) -> &'static str {
        match self {
            Self::Fast => "fast",
            Self::Slow => "slow",
        }
    }
}

/// Complete continuous+discrete evolvable genome for one mind in `MO-MF-PBT` (`Spec 04 §4.1`).
/// `IdentityPrior` is NEVER stored or mutated here (`KS-7`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EvoGenome {
    // Optimization & Regularization
    pub lr_core: f32,
    pub ppo_clip: f32,
    pub entropy_coeff: f32,
    pub caps_temporal_w: f32,
    pub caps_spatial_w: f32,
    pub reppo_repulsion_w: f32,
    // Event-Driven & Looped Cognition
    pub k_mean_target: f32,
    pub surprise_wakeup_thresh: f32,
    pub spline_horizon_ms: f32,
    // Homeostatic & Cognitive Control Priors (Bio-seeded, evolvable within safe bounds)
    pub epistemic_w: f32,
    pub energy_rent_w: f32,
    /// Subject to stage fade-to-zero and Dusk Phase 4 hijacked-drive `0.65x` extinction!
    pub proxy_shaping_scales: [f32; 8],
    // Humanizer Persona Parameters (strictly clamped to valid human biomechanical envelope!)
    pub persona_seed: u64,
    pub reaction_median_s: f32,
    pub stick_tau_ms: f32,
    pub active_cam_bias: f32,
}

impl EvoGenome {
    pub fn seeded_from_bio_priors(priors: &BioPriors, stage: Stage, seed: u64) -> Self {
        let mut rng = SplitMix64::new(seed);
        let stage_idx = stage.bio_plasticity_index().unwrap_or(0);
        let plasticity = priors.plasticity_for_stage(stage_idx);
        let jitter = |rng: &mut SplitMix64, lo: f32, hi: f32| lo + (hi - lo) * rng.next_f32();
        let sh = stage.contract_with_priors(priors).proxy_shaping_scale;

        Self {
            lr_core: (3.0e-4 * plasticity * jitter(&mut rng, 0.75, 1.35)).clamp(1e-5, 1e-3),
            ppo_clip: jitter(&mut rng, 0.14, 0.24),
            entropy_coeff: jitter(&mut rng, 2e-3, 1.2e-2),
            caps_temporal_w: jitter(&mut rng, 0.02, 0.08),
            caps_spatial_w: jitter(&mut rng, 0.01, 0.05),
            reppo_repulsion_w: jitter(&mut rng, 0.05, 0.20),
            k_mean_target: jitter(&mut rng, 2.5, 6.5),
            surprise_wakeup_thresh: jitter(&mut rng, 0.18, 0.42),
            spline_horizon_ms: jitter(&mut rng, 30.0, 75.0),
            epistemic_w: (priors.epistemic_prior_w * jitter(&mut rng, 0.85, 1.15)).clamp(0.15, 0.90),
            energy_rent_w: (priors.energy_rent_prior_w * jitter(&mut rng, 0.85, 1.15)).clamp(0.05, 0.45),
            proxy_shaping_scales: [sh; 8],
            persona_seed: seed ^ 0xA5A5_1337,
            reaction_median_s: jitter(&mut rng, 0.110, 0.148),
            stick_tau_ms: jitter(&mut rng, 15.0, 20.5),
            active_cam_bias: jitter(&mut rng, -0.25, 0.25),
        }
    }

    /// Log-normal multiplicative mutation clamped strictly inside safe biomechanical & stage bounds.
    pub fn mutated(&self, priors: &BioPriors, stage: Stage, rng: &mut SplitMix64) -> Self {
        let mut g = self.clone();
        let mul = |rng: &mut SplitMix64, s: f32| (rng.next_normal_f32() * s).exp();
        let stage_idx = stage.bio_plasticity_index().unwrap_or(0);
        let max_lr = (6.0e-4 * priors.plasticity_for_stage(stage_idx)).max(2e-5);

        g.lr_core = (g.lr_core * mul(rng, 0.18)).clamp(1e-5, max_lr);
        g.ppo_clip = (g.ppo_clip * mul(rng, 0.10)).clamp(0.10, 0.28);
        g.entropy_coeff = (g.entropy_coeff * mul(rng, 0.20)).clamp(1e-4, 2e-2);
        g.caps_temporal_w = (g.caps_temporal_w * mul(rng, 0.18)).clamp(0.005, 0.25);
        g.caps_spatial_w = (g.caps_spatial_w * mul(rng, 0.18)).clamp(0.002, 0.15);
        g.reppo_repulsion_w = (g.reppo_repulsion_w * mul(rng, 0.18)).clamp(0.01, 0.40);
        g.k_mean_target = (g.k_mean_target + rng.next_normal_f32() * 0.45).clamp(2.0, 9.0);
        g.surprise_wakeup_thresh = (g.surprise_wakeup_thresh * mul(rng, 0.15)).clamp(0.08, 0.80);
        g.spline_horizon_ms = (g.spline_horizon_ms * mul(rng, 0.12)).clamp(25.0, 90.0);
        g.epistemic_w = (g.epistemic_w * mul(rng, 0.10)).clamp(0.15, 0.90);
        g.energy_rent_w = (g.energy_rent_w * mul(rng, 0.10)).clamp(0.05, 0.45);

        // Enforce strict stage shaping cap (fade-to-zero in S4/S5!)
        let stage_cap = stage.contract_with_priors(priors).proxy_shaping_scale;
        for s in &mut g.proxy_shaping_scales {
            *s = (*s * mul(rng, 0.10)).clamp(0.0, stage_cap);
        }

        // Strict human SSL biomechanical envelope (`Spec 04 §4.1`, `Spec 05`)
        g.reaction_median_s = (g.reaction_median_s + rng.next_normal_f32() * 0.006).clamp(0.105, 0.155);
        g.stick_tau_ms = (g.stick_tau_ms + rng.next_normal_f32() * 0.8).clamp(14.0, 22.0);
        g.active_cam_bias = (g.active_cam_bias + rng.next_normal_f32() * 0.08).clamp(-0.6, 0.6);
        g
    }

    /// Enforce stage shaping fade-to-zero cap (`S5 -> 0.0` everywhere).
    pub fn clamp_for_stage(&mut self, priors: &BioPriors, stage: Stage) {
        let cap = stage.contract_with_priors(priors).proxy_shaping_scale;
        for s in &mut self.proxy_shaping_scales {
            *s = s.clamp(0.0, cap);
        }
    }
}

/// 6-D normalized behavioral descriptor for `RePPO` repulsive Soft-QD (`Spec 04 §2.3`).
#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize)]
pub struct BehavioralDescriptor {
    pub aggression_challenge_rate: f32,
    pub aerial_touch_fraction: f32,
    pub infield_pass_rate: f32,
    pub shadow_defense_time: f32,
    pub boost_starve_ratio: f32,
    pub tempo_variance: f32,
}

impl BehavioralDescriptor {
    pub fn as_array(&self) -> [f32; 6] {
        [
            self.aggression_challenge_rate.clamp(0.0, 1.0),
            self.aerial_touch_fraction.clamp(0.0, 1.0),
            self.infield_pass_rate.clamp(0.0, 1.0),
            self.shadow_defense_time.clamp(0.0, 1.0),
            self.boost_starve_ratio.clamp(0.0, 1.0),
            self.tempo_variance.clamp(0.0, 1.0),
        ]
    }

    pub fn dist_sq(&self, other: &Self) -> f32 {
        let a = self.as_array();
        let b = other.as_array();
        a.iter().zip(b.iter()).map(|(x, y)| (x - y) * (x - y)).sum()
    }

    pub fn ema_update(&mut self, obs: Self, alpha: f32) {
        let a = alpha.clamp(0.0, 1.0);
        let keep = 1.0 - a;
        self.aggression_challenge_rate = keep * self.aggression_challenge_rate + a * obs.aggression_challenge_rate;
        self.aerial_touch_fraction = keep * self.aerial_touch_fraction + a * obs.aerial_touch_fraction;
        self.infield_pass_rate = keep * self.infield_pass_rate + a * obs.infield_pass_rate;
        self.shadow_defense_time = keep * self.shadow_defense_time + a * obs.shadow_defense_time;
        self.boost_starve_ratio = keep * self.boost_starve_ratio + a * obs.boost_starve_ratio;
        self.tempo_variance = keep * self.tempo_variance + a * obs.tempo_variance;
    }

    pub fn archetype_label(&self) -> &'static str {
        let a = self.as_array();
        let (mut best_i, mut best_v) = (0, a[0]);
        for (i, &v) in a.iter().enumerate().skip(1) {
            if v > best_v {
                best_i = i;
                best_v = v;
            }
        }
        match best_i {
            0 => "challenger",
            1 => "aerialist",
            2 => "playmaker",
            3 => "shadow",
            4 => "starver",
            _ => "tempo",
        }
    }
}

/// Compute `RePPO` repulsive Soft-QD bonus for mind `i` against the rest of the population (`Spec 04 §2.3`):
/// `r_rep = beta_rep * mean_{j != i} (1 - exp(-||b_i - b_j||^2 / (2 * sigma_b^2)))`.
pub fn compute_reppo_repulsion(
    descriptors: &[BehavioralDescriptor],
    mind_idx: usize,
    beta_rep: f32,
    sigma_b: f32,
) -> f32 {
    if descriptors.len() <= 1 || mind_idx >= descriptors.len() {
        return 0.0;
    }
    let bi = descriptors[mind_idx];
    let inv_2s2 = 0.5 / (sigma_b.max(0.05) * sigma_b.max(0.05));
    let mut acc = 0.0_f32;
    let mut cnt = 0usize;
    for (j, bj) in descriptors.iter().enumerate() {
        if j == mind_idx {
            continue;
        }
        acc += 1.0 - (-bi.dist_sq(bj) * inv_2s2).exp();
        cnt += 1;
    }
    beta_rep * (acc / cnt.max(1) as f32)
}

/// 3D decoupled Multi-Objective Pareto fitness vector (`Spec 04 §4.2`).
#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize)]
pub struct MindFitness3D {
    /// Slater SSL Mastery (`TrueSkill` / Bradley-Terry Elo, normalized `(elo - 800)/2000` in HV).
    pub elo: f32,
    /// Human-Likeness Believability: `1 - |TuringDiscAUROC - 0.5| * 2 ∈ [0, 1]`.
    pub human_likeness: f32,
    /// Sovereign Integrity: `RL-P1..P6 Recovery * CCS ∈ [0, 1]`.
    pub sovereign_integrity: f32,
}

impl MindFitness3D {
    #[inline]
    pub fn normalized_point(&self) -> [f32; 3] {
        [
            ((self.elo - 800.0) / 2000.0).clamp(0.0, 1.5),
            self.human_likeness.clamp(0.0, 1.0),
            self.sovereign_integrity.clamp(0.0, 1.0),
        ]
    }

    #[inline]
    pub fn dominates(&self, other: &Self) -> bool {
        let a = self.normalized_point();
        let b = other.normalized_point();
        let ge_all = a[0] >= b[0] && a[1] >= b[1] && a[2] >= b[2];
        let gt_any = a[0] > b[0] || a[1] > b[1] || a[2] > b[2];
        ge_all && gt_any
    }
}

/// Return indices of non-dominated minds forming the 3D Pareto front.
pub fn pareto_front_indices(fitness: &[MindFitness3D]) -> Vec<usize> {
    let mut front = Vec::new();
    for i in 0..fitness.len() {
        let dominated = (0..fitness.len()).any(|j| j != i && fitness[j].dominates(&fitness[i]));
        if !dominated {
            front.push(i);
        }
    }
    front
}

/// Exact 3D dominated hypervolume relative to reference origin `[0, 0, 0]` via Z-sweep exact union of 2D rectangles.
pub fn hypervolume_3d(points: &[[f32; 3]]) -> f64 {
    let valid: Vec<[f64; 3]> = points
        .iter()
        .filter(|p| p[0] > 0.0 && p[1] > 0.0 && p[2] > 0.0)
        .map(|p| [p[0] as f64, p[1] as f64, p[2] as f64])
        .collect();
    if valid.is_empty() {
        return 0.0;
    }
    let mut zs: Vec<f64> = valid.iter().map(|p| p[2]).collect();
    zs.push(0.0);
    zs.sort_by(|a, b| a.total_cmp(b));
    zs.dedup_by(|a, b| (*a - *b).abs() < 1e-12);

    let mut hv = 0.0_f64;
    for w in zs.windows(2) {
        let (z_lo, z_hi) = (w[0], w[1]);
        let dz = z_hi - z_lo;
        if dz <= 1e-12 {
            continue;
        }
        let mut slice_xy: Vec<(f64, f64)> = valid
            .iter()
            .filter(|p| p[2] >= z_hi - 1e-12)
            .map(|p| (p[0], p[1]))
            .collect();
        if slice_xy.is_empty() {
            continue;
        }
        // Sort by x descending; sweep staircase for exact 2D union area
        slice_xy.sort_by(|a, b| b.0.total_cmp(&a.0));
        let mut area = 0.0_f64;
        let mut max_y = 0.0_f64;
        for (x, y) in slice_xy {
            if y > max_y {
                area += x * (y - max_y);
                max_y = y;
            }
        }
        hv += area * dz;
    }
    hv
}

/// Exclusive 3D hypervolume contribution of each mind `i` (`HV(P) - HV(P \ {i})`).
pub fn hypervolume_contributions(fitness: &[MindFitness3D]) -> Vec<f64> {
    let pts: Vec<[f32; 3]> = fitness.iter().map(|f| f.normalized_point()).collect();
    let total = hypervolume_3d(&pts);
    (0..pts.len())
        .map(|i| {
            let mut sub = Vec::with_capacity(pts.len().saturating_sub(1));
            for (j, &p) in pts.iter().enumerate() {
                if j != i {
                    sub.push(p);
                }
            }
            (total - hypervolume_3d(&sub)).max(0.0)
        })
        .collect()
}

/// Selection decision from one `MO-MF-PBT` exploit/explore round.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PbtReplacement {
    pub loser_idx: usize,
    pub winner_idx: usize,
    pub task_agnostic_restart: bool,
}

/// Run one `MO-MF-PBT` selection step over a subset of mind indices (`cohort_indices`),
/// replacing bottom-25% hypervolume contributors with non-dominated Pareto elites
/// (and flagging task-agnostic restarts whenever `stagnant_slow_cycles[i] > 3`).
pub fn select_pbt_replacements(
    fitness: &[MindFitness3D],
    cohort_indices: &[usize],
    stagnant_slow_cycles: &[u32],
    allow_cross_cohort_donors: bool,
    rng: &mut SplitMix64,
) -> Vec<PbtReplacement> {
    if cohort_indices.len() < 4 {
        return Vec::new();
    }
    let hv_contrib = hypervolume_contributions(fitness);
    let front = pareto_front_indices(fitness);
    let donors: Vec<usize> = if allow_cross_cohort_donors {
        front.clone()
    } else {
        let in_cohort: Vec<usize> = front
            .iter()
            .copied()
            .filter(|i| cohort_indices.contains(i))
            .collect();
        if in_cohort.is_empty() {
            front.clone()
        } else {
            in_cohort
        }
    };
    if donors.is_empty() {
        return Vec::new();
    }

    let mut ranked: Vec<(usize, f64)> = cohort_indices
        .iter()
        .copied()
        .map(|i| {
            let p = fitness[i].normalized_point();
            let tie = (p[0] + p[1] + p[2]) as f64 * 1e-4;
            (i, hv_contrib[i] + tie)
        })
        .collect();
    ranked.sort_by(|a, b| a.1.total_cmp(&b.1));

    let num_replace = (cohort_indices.len() / 4).max(1);
    let mut out = Vec::new();
    for &(loser_idx, _) in ranked.iter().take(num_replace) {
        if donors.contains(&loser_idx) {
            continue;
        }
        let winner_idx = donors[(rng.next_u64() as usize) % donors.len()];
        let restart = stagnant_slow_cycles.get(loser_idx).copied().unwrap_or(0) > 3;
        out.push(PbtReplacement {
            loser_idx,
            winner_idx,
            task_agnostic_restart: restart,
        });
    }
    out
}
