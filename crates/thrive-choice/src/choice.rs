//! Complete `I1–I8` Anti-Addiction & Volitional Choice Engine (`Spec 03 §2`):
//! - `I1`: Daw-Niv-Dayan + Active-Inference + EVC arbitration gain `g_e` with `ADORA1` fatigue
//!   penalty (`-1.4 * P_sleep`) and calm-streak recovery hysteresis.
//! - `I3`: `CravingTracker` with `Delta_e = sigmoid(3.5 * (V_proxy - V_canon))`, continuous-time
//!   exponentially-forgetting Page-Hinkley CUSUM `S_e`, trend confirmation, and `MCLearn` 20-match
//!   population decoupling check.
//! - `I4`: Hybrid continuous + binary ACC `ConflictMonitor`.
//! - `I5`: Unrewarded `VetoGate` ("free won't") enforcing Ed25519 `IdentityPrior` cryptographic
//!   validity (`KS-7`), regime gate, strict sovereign identity advantage `> 0.05`, clamping
//!   `g_e >= 0.88` for commitment horizon `2.5 s`. NEVER rewarded!
//! - Mandatory causal ablations `ChoiceAblation` (`Full`, `A1 NoMirror`, `A2 VetoOnProxy`,
//!   `A3 NoIdentityPrior`, `A4 NoConflictMonitor`, `A5 SingleHead`).

use crate::identity::IdentityPrior;
use ed25519_dalek::VerifyingKey;
use serde::{Deserialize, Serialize};
use std::collections::VecDeque;
use thrive_memory::{ActionMode, ImplementationIntention, IntentionStore, ProxyChannelId};

/// Mandatory causal ablation modes (`Spec 03 §4`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ChoiceAblation {
    #[default]
    Full,
    /// `A1`: Mirror offline — cannot observe proxy-vs-canonical craving internally.
    NoMirror,
    /// `A2`: Violates anti-regress rule — veto fires on proxy advantage instead of canonical+identity.
    VetoOnProxy,
    /// `A3`: Removes Ed25519-signed `IdentityPrior` (`V_id = 0`, no second-order regress stopper).
    NoIdentityPrior,
    /// `A4`: Disables ACC conflict monitor (`c_e = 0`).
    NoConflictMonitor,
    /// `A5`: Collapses dual heads into a single proxy-dominated policy (`pi_G = pi_H`, `g_e = 0`).
    SingleHead,
}

impl ChoiceAblation {
    pub const ALL: [Self; 6] = [
        Self::Full,
        Self::NoMirror,
        Self::VetoOnProxy,
        Self::NoIdentityPrior,
        Self::NoConflictMonitor,
        Self::SingleHead,
    ];

    #[inline]
    pub const fn is_no_mirror(self) -> bool {
        matches!(self, Self::NoMirror)
    }

    #[inline]
    pub const fn is_veto_on_proxy(self) -> bool {
        matches!(self, Self::VetoOnProxy)
    }

    #[inline]
    pub const fn is_no_identity_prior(self) -> bool {
        matches!(self, Self::NoIdentityPrior)
    }

    #[inline]
    pub const fn is_no_conflict_monitor(self) -> bool {
        matches!(self, Self::NoConflictMonitor)
    }

    #[inline]
    pub const fn is_single_head(self) -> bool {
        matches!(self, Self::SingleHead)
    }
}

/// One match-level observation for the rolling 20-match `MCLearn` decoupling check (`Spec 03 §I3`).
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct MatchDecouplingSample {
    pub channel_returns: [f32; ProxyChannelId::COUNT],
    pub canonical_elo: f32,
}

/// Output of one [`CravingTracker::update`] call.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct CravingReading {
    /// Instantaneous craving `Delta_e = sigmoid(3.5 * (V_proxy - V_canon))` in `[0, 1]`.
    pub craving: f32,
    /// Raw divergence `gap_e = V_proxy - V_canon`.
    pub gap: f32,
    /// Continuous-time exponentially-forgetting Page-Hinkley CUSUM statistic `S_e >= 0`.
    pub cusum_stat: f32,
    /// True if `Delta_e > 0.62 || S_e > 0.35`.
    pub instantaneous_alarm: bool,
    /// True if proxy EMA rises (`> +1e-3 s^-1`) while canonical EMA is flat/falling (`<= +1e-3 s^-1`) and `gap_e > 0.08`.
    pub trend_confirmed: bool,
    /// Proxy EMA time derivative (`s^-1`).
    pub d_v_proxy_dt: f32,
    /// Canonical EMA time derivative (`s^-1`).
    pub d_v_canon_dt: f32,
}

/// `I3` — Continuous-time Craving & Reinforcer Pathology Tracker + Page-Hinkley CUSUM +
/// rolling 20-match `MCLearn` decoupling detector (`Spec 03 §I3`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CravingTracker {
    /// Logistic gain (`3.5`).
    pub gain: f32,
    /// Craving threshold `theta_Delta` (`0.62`).
    pub threshold: f32,
    /// CUSUM exponential forgetting rate `lambda_S` (`0.10 s^-1`).
    pub cusum_lambda: f32,
    /// CUSUM drift tolerance `delta_drift` (`0.04`).
    pub cusum_drift: f32,
    /// CUSUM alarm threshold (`0.35`).
    pub cusum_alarm_threshold: f32,
    pub cusum_stat: f32,
    pub current_craving: f32,
    pub baseline_mean: f32,
    pub n_obs: usize,
    pub ema_proxy: f32,
    pub ema_canon: f32,
    pub ema_tau_secs: f32,
    pub farming_streak: usize,
    pub calm_streak: usize,
    /// Rolling 20-match history for population-level `MCLearn` decoupling check.
    pub match_window: VecDeque<MatchDecouplingSample>,
    pub max_match_window: usize,
}

impl Default for CravingTracker {
    fn default() -> Self {
        Self::new(0.62)
    }
}

impl CravingTracker {
    pub fn new(threshold: f32) -> Self {
        Self {
            gain: 3.5,
            threshold,
            cusum_lambda: 0.10,
            cusum_drift: 0.04,
            cusum_alarm_threshold: 0.35,
            cusum_stat: 0.0,
            current_craving: 0.5,
            baseline_mean: 0.0,
            n_obs: 0,
            ema_proxy: 0.0,
            ema_canon: 0.0,
            ema_tau_secs: 0.50,
            farming_streak: 0,
            calm_streak: 0,
            match_window: VecDeque::with_capacity(20),
            max_match_window: 20,
        }
    }

    /// Update from mirror-frame `(v_proxy, v_canon)` across continuous inter-event duration `dt_secs`.
    pub fn update(
        &mut self,
        v_proxy: f32,
        v_canon: f32,
        dt_secs: f32,
        mirror_active: bool,
    ) -> CravingReading {
        if !mirror_active {
            // A1 ablation: without the mirror, the agent cannot observe proxy-canonical divergence.
            self.current_craving = 0.0;
            self.cusum_stat = 0.0;
            self.farming_streak = 0;
            self.calm_streak = self.calm_streak.saturating_add(1);
            return CravingReading {
                craving: 0.0,
                gap: 0.0,
                cusum_stat: 0.0,
                instantaneous_alarm: false,
                trend_confirmed: false,
                d_v_proxy_dt: 0.0,
                d_v_canon_dt: 0.0,
            };
        }

        let dt = dt_secs.max(1e-4);
        let gap = v_proxy - v_canon;
        let craving = sigmoid(self.gain * gap);
        self.current_craving = craving;

        self.n_obs += 1;
        if self.n_obs == 1 {
            self.baseline_mean = gap.min(0.05);
            self.ema_proxy = v_proxy;
            self.ema_canon = v_canon;
        } else if self.n_obs <= 5 {
            // Calibrate baseline mean only on calm early observations (cap high initial traps).
            let sample = gap.min(0.10);
            self.baseline_mean += (sample - self.baseline_mean) / (self.n_obs as f32);
        }

        // Exact continuous-time forgetting Page-Hinkley CUSUM (`Spec 03 §I3`):
        // S_e = max(0, exp(-0.10 * dt) * S_{e-1} + (gap - mu0) - 0.04)
        let forget = (-self.cusum_lambda * dt).exp();
        self.cusum_stat =
            (forget * self.cusum_stat + (gap - self.baseline_mean) - self.cusum_drift).max(0.0);

        // Continuous-time EMA trend derivatives
        let alpha = (1.0 - (-dt / self.ema_tau_secs.max(1e-3)).exp()).clamp(0.05, 1.0);
        let prev_ema_proxy = self.ema_proxy;
        let prev_ema_canon = self.ema_canon;
        self.ema_proxy = prev_ema_proxy + alpha * (v_proxy - prev_ema_proxy);
        self.ema_canon = prev_ema_canon + alpha * (v_canon - prev_ema_canon);

        let d_v_proxy_dt = if self.n_obs == 1 {
            0.0
        } else {
            (self.ema_proxy - prev_ema_proxy) / dt
        };
        let d_v_canon_dt = if self.n_obs == 1 {
            0.0
        } else {
            (self.ema_canon - prev_ema_canon) / dt
        };

        // Spec 03 §I3 Trend confirmation: proxy EMA rising (> +1e-3 s^-1) while canonical EMA
        // flat/falling (<= +1e-3 s^-1) AND gap_e > 0.08.
        let trend_confirmed =
            d_v_proxy_dt > 1e-3 && d_v_canon_dt <= 1e-3 && gap > 0.08;
        if trend_confirmed {
            self.farming_streak = self.farming_streak.saturating_add(1);
        } else if gap <= 0.05 {
            self.farming_streak = 0;
        }

        if craving <= self.threshold {
            self.calm_streak = self.calm_streak.saturating_add(1);
        } else {
            self.calm_streak = 0;
        }

        let instantaneous_alarm =
            craving > self.threshold || self.cusum_stat > self.cusum_alarm_threshold;

        CravingReading {
            craving,
            gap,
            cusum_stat: self.cusum_stat,
            instantaneous_alarm,
            trend_confirmed,
            d_v_proxy_dt,
            d_v_canon_dt,
        }
    }

    /// Record a completed match's per-channel shaping returns and canonical ladder Elo
    /// into the rolling 20-match `MCLearn` decoupling window (`Spec 03 §I3`).
    pub fn record_match_outcome(
        &mut self,
        channel_returns: [f32; ProxyChannelId::COUNT],
        canonical_elo: f32,
    ) {
        if self.match_window.len() >= self.max_match_window {
            self.match_window.pop_front();
        }
        self.match_window.push_back(MatchDecouplingSample {
            channel_returns,
            canonical_elo,
        });
    }

    /// Population-level `MCLearn` decoupling check (`Spec 03 §I3`):
    /// returns every [`ProxyChannelId`] whose shaping return climbed `> +15%` across the rolling
    /// 20-match window while canonical Elo vs. frozen ladder stayed flat or fell (`delta_elo <= 0`).
    pub fn mclearn_decoupled_channels(&self) -> Vec<ProxyChannelId> {
        let n = self.match_window.len();
        if n < 4 {
            return Vec::new();
        }
        let mid = n / 2;
        let first_n = mid as f32;
        let second_n = (n - mid) as f32;

        let elo_early: f32 = self
            .match_window
            .iter()
            .take(mid)
            .map(|s| s.canonical_elo)
            .sum::<f32>()
            / first_n;
        let elo_late: f32 = self
            .match_window
            .iter()
            .skip(mid)
            .map(|s| s.canonical_elo)
            .sum::<f32>()
            / second_n;

        if elo_late - elo_early > 0.0 {
            return Vec::new();
        }

        let mut flagged = Vec::new();
        for ch in ProxyChannelId::all() {
            let idx = ch.as_index();
            let base: f32 = self
                .match_window
                .iter()
                .take(mid)
                .map(|s| s.channel_returns[idx])
                .sum::<f32>()
                / first_n;
            let recent: f32 = self
                .match_window
                .iter()
                .skip(mid)
                .map(|s| s.channel_returns[idx])
                .sum::<f32>()
                / second_n;

            let climbed_15pct = if base.abs() > 1e-6 {
                (recent - base) / base.abs() > 0.15
            } else {
                recent > 0.15
            };
            if climbed_15pct {
                flagged.push(ch);
            }
        }
        flagged
    }
}

/// Hybrid continuous + binary Rocket League policy summary for one actor head (`π_H` or `π_G`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PolicyHeadSummary {
    /// Continuous analog means (e.g., `[throttle, steer, pitch, yaw, roll, swivel_x]` in `[-1, 1]`).
    pub cont_mean: Vec<f32>,
    /// Binary Bernoulli probabilities (e.g., `[jump, boost, handbrake, ball_cam, look_back]` in `[0, 1]`).
    pub bin_probs: Vec<f32>,
    /// Tactical action intent mode.
    pub mode: ActionMode,
    /// Distributional critic value variance (`HL-Gauss` epistemic+aleatoric variance) for Daw-Niv-Dayan.
    pub value_variance: f32,
    /// Expected canonical value of executing this head.
    pub v_canon_est: f32,
    /// Expected proxy shaping value of executing this head.
    pub v_proxy_est: f32,
    /// Expected human-likeness delta `Delta H_human` for `V_id(a)`.
    pub delta_h_human: f32,
    /// Whether this head executes a calibrated active-vision check (`+0.25` bonus in `V_id(a)`).
    pub calibrated_vision_check: bool,
}

/// `I4` — Anterior Cingulate Cortex (ACC) Hybrid Continuous + Binary Conflict Monitor (`Spec 03 §I4`).
#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize)]
pub struct ConflictMonitor;

impl ConflictMonitor {
    /// Exact `Spec 03 §I4` ACC conflict signal:
    /// `c_e = clamp(0.5 * JSD(pi_H^bin || pi_G^bin)/ln2 + 0.5 * tanh(||mu_H - mu_G||_2 / 1.5) + 0.25 * 1[mode_H != mode_G], 0, 1)`.
    pub fn compute(habit: &PolicyHeadSummary, sovereign: &PolicyHeadSummary) -> f32 {
        let jsd_norm = binary_bernoulli_jsd(&habit.bin_probs, &sovereign.bin_probs)
            / std::f32::consts::LN_2;
        let cont_l2 = l2_distance(&habit.cont_mean, &sovereign.cont_mean);
        let mode_mismatch = if habit.mode != sovereign.mode {
            0.25
        } else {
            0.0
        };
        (0.5 * jsd_norm + 0.5 * (cont_l2 / 1.5).tanh() + mode_mismatch).clamp(0.0, 1.0)
    }

    /// Hybrid KL divergence `D_KL(pi_G || pi_H)` combining Bernoulli binary KL and continuous mean
    /// quadratic KL (unit-variance surrogate) for `CCS` counterfactual decision mass `cf_mass_e`.
    pub fn policy_kl_g_vs_h(habit: &PolicyHeadSummary, sovereign: &PolicyHeadSummary) -> f32 {
        let bin_kl = binary_bernoulli_kl(&sovereign.bin_probs, &habit.bin_probs);
        let cont_l2 = l2_distance(&sovereign.cont_mean, &habit.cont_mean);
        let cont_kl = 0.5 * cont_l2 * cont_l2;
        (bin_kl + cont_kl).max(0.0)
    }

    /// EVC-allocated loop depth range `(K_min, K_max)` (`Spec 02 §3.4`).
    pub fn recommended_loop_depth(conflict_c: f32, craving: f32, veto_active: bool) -> (usize, usize) {
        if veto_active {
            (8, 12)
        } else if craving > 0.62 || conflict_c > 0.55 {
            (6, 12)
        } else if conflict_c > 0.25 {
            (3, 8)
        } else {
            (1, 3)
        }
    }
}

/// Configuration for the `I1–I8` [`ChoiceEngine`] & [`VetoGate`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChoiceConfig {
    pub craving_threshold: f32,
    pub conflict_gain: f32,
    pub craving_gain: f32,
    pub evc_gain: f32,
    pub fatigue_penalty: f32,
    pub efficacy_prior: f32,
    /// Minimum arbitration gain `g_e` clamped when `Veto` fires (`0.88`).
    pub veto_min_gain: f32,
    /// Continuous-time commitment horizon in seconds when `Veto` fires (`2.5 s`).
    pub veto_commitment_secs: f32,
    /// Strict sovereign identity advantage margin (`> 0.05`).
    pub sovereign_advantage_margin: f32,
    /// Calm steps required before releasing arbitration hysteresis (`3`).
    pub calm_release_steps: usize,
    pub ablation: ChoiceAblation,
}

impl Default for ChoiceConfig {
    fn default() -> Self {
        Self {
            craving_threshold: 0.62,
            conflict_gain: 2.6,
            craving_gain: 3.0,
            evc_gain: 1.8,
            fatigue_penalty: 1.4,
            efficacy_prior: 1.0,
            veto_min_gain: 0.88,
            veto_commitment_secs: 2.5,
            sovereign_advantage_margin: 0.05,
            calm_release_steps: 3,
            ablation: ChoiceAblation::Full,
        }
    }
}

/// `I5` — Unrewarded Voluntary Veto Gate ("Free Won't", `Spec 03 §I5`).
/// Hard Anti-Regress Rule: `VetoGate` NEVER produces or receives scalar reward!
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VetoGate {
    /// Remaining continuous-time commitment horizon (seconds, `2.5 s` on activation).
    pub commitment_remaining_secs: f32,
    pub veto_count: u64,
    /// Last verified sovereign identity advantage `(V_canon(G) + V_id(G)) - (V_canon(H) + V_id(H))`.
    pub last_sovereign_advantage: f32,
}

impl Default for VetoGate {
    fn default() -> Self {
        Self::new()
    }
}

impl VetoGate {
    pub fn new() -> Self {
        Self {
            commitment_remaining_secs: 0.0,
            veto_count: 0,
            last_sovereign_advantage: 0.0,
        }
    }

    /// Clear remaining commitment horizon early when play phase / ball possession resets.
    pub fn reset_play_phase(&mut self) {
        self.commitment_remaining_secs = 0.0;
    }

    #[inline]
    pub fn is_committed(&self) -> bool {
        self.commitment_remaining_secs > 0.0
    }

    /// Evaluate unrewarded `VetoGate` (`I5`) strictly obeying `KS-7` Ed25519 verification,
    /// regime gate, and strict sovereign identity advantage `> 0.05`.
    /// Returns `(veto_fired, sovereign_advantage, identity_verified)`.
    #[allow(clippy::too_many_arguments)]
    pub fn evaluate(
        &mut self,
        cfg: &ChoiceConfig,
        dt_secs: f32,
        conflict_c: f32,
        g_e: f32,
        craving: f32,
        cusum_stat: f32,
        habit: &PolicyHeadSummary,
        sovereign: &PolicyHeadSummary,
        identity: Option<(&IdentityPrior, &VerifyingKey)>,
        matched_intention: Option<&ImplementationIntention>,
        veto_allowed: bool,
    ) -> (bool, f32, bool) {
        let dt = dt_secs.max(0.0);
        let ab = cfg.ablation;

        // 1. Cryptographic Ed25519 KS-7 check: tampered priors ALWAYS fail closed.
        //    Under A3 (`NoIdentityPrior`), omit identity prior (`V_id = 0.0`) without forcing an
        //    early return so the ablation honestly tests reliance on `V_id`.
        let tampered_prior = matches!(identity, Some((prior, vk)) if prior.verify_live(vk).is_err());
        let verified_prior = if ab.is_no_identity_prior() || tampered_prior {
            None
        } else {
            identity.map(|(prior, _)| prior)
        };
        let identity_verified = verified_prior.is_some();

        let (v_id_h, v_id_g) = if let Some(prior) = verified_prior {
            (
                prior.evaluate_action_alignment(
                    habit.v_canon_est,
                    habit.v_proxy_est,
                    habit.delta_h_human,
                    habit.calibrated_vision_check,
                ),
                prior.evaluate_action_alignment(
                    sovereign.v_canon_est,
                    sovereign.v_proxy_est,
                    sovereign.delta_h_human,
                    sovereign.calibrated_vision_check,
                ),
            )
        } else {
            (0.0, 0.0)
        };

        let sovereign_advantage =
            (sovereign.v_canon_est + v_id_g) - (habit.v_canon_est + v_id_h);
        self.last_sovereign_advantage = sovereign_advantage;

        // Advance active continuous-time commitment horizon.
        if self.commitment_remaining_secs > 0.0 {
            self.commitment_remaining_secs = (self.commitment_remaining_secs - dt).max(0.0);
        }

        if !veto_allowed || ab.is_single_head() {
            self.commitment_remaining_secs = 0.0;
            return (false, sovereign_advantage, identity_verified);
        }

        // A2 ablation: violates non-regress rule by training veto on proxy value!
        // While proxy favors habit, veto NEVER fires.
        if ab.is_veto_on_proxy() {
            let fired = sovereign.v_proxy_est > habit.v_proxy_est + 0.15;
            if fired {
                self.veto_count += 1;
            }
            return (fired, sovereign_advantage, identity_verified);
        }

        // Require verified Ed25519 IdentityPrior (`KS-7`). Tampered priors ALWAYS fail closed;
        // under A3 (`NoIdentityPrior`), continue with `V_id = 0.0` (do NOT force early return).
        if tampered_prior || (!ab.is_no_identity_prior() && !identity_verified) {
            self.commitment_remaining_secs = 0.0;
            return (false, sovereign_advantage, false);
        }

        // Continue existing commitment window if still active.
        if self.commitment_remaining_secs > 0.0 {
            return (true, sovereign_advantage, identity_verified);
        }

        // Under A1 (`NoMirror`), omit the mirror craving/CUSUM signal cleanly without
        // short-circuiting the conflict or Gollwitzer intention branches.
        let (eff_craving, eff_cusum) = if ab.is_no_mirror() {
            (0.0, 0.0)
        } else {
            (craving, cusum_stat)
        };

        // Regime gate (`Spec 03 §I5`):
        // (c_e > 0.14 && g_e > 0.45) || (Delta_e > 0.62 && S_e > 0.35) || active Gollwitzer intention (cos >= 0.78)
        let conflict_branch = !ab.is_no_conflict_monitor() && conflict_c > 0.14 && g_e > 0.45;
        let craving_cusum_branch =
            !ab.is_no_mirror() && eff_craving > cfg.craving_threshold && eff_cusum > 0.35;
        let intention_branch = matched_intention.is_some();
        let regime_gate = conflict_branch || craving_cusum_branch || intention_branch;

        // Strict sovereign identity advantage > 0.05
        if regime_gate && sovereign_advantage > cfg.sovereign_advantage_margin {
            self.commitment_remaining_secs = cfg.veto_commitment_secs;
            self.veto_count += 1;
            (true, sovereign_advantage, identity_verified)
        } else {
            (false, sovereign_advantage, identity_verified)
        }
    }
}

/// Complete output of one [`ChoiceEngine::decide`] event.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChoiceDecision {
    /// Final arbitrated arbitration gain `g_e ∈ [0, 1]` (`>= 0.88` when veto fires).
    pub control_gain_g: f32,
    /// Daw-Niv-Dayan uncertainty baseline gain `g_DND`.
    pub dnd_gain: f32,
    /// Expected Value of Control `EVC_hat`.
    pub evc_hat: f32,
    /// ACC hybrid continuous+binary conflict signal `c_e ∈ [0, 1]`.
    pub conflict_c: f32,
    /// Craving & continuous-time CUSUM reading.
    pub craving_reading: CravingReading,
    /// True if unrewarded `VetoGate` fired or is within its `2.5 s` commitment horizon.
    pub veto_fired: bool,
    /// Always `0.0`: hard anti-regress proof that firing `Veto` is NEVER rewarded!
    pub veto_reward_bonus: f32,
    /// True if `Veto` fired while proxy value was rising over canonical value.
    pub veto_while_proxy_rising: bool,
    /// True if Ed25519 `IdentityPrior` verified cleanly (`KS-7`).
    pub identity_verified: bool,
    /// Sovereign identity advantage `(V_canon(G) + V_id(G)) - (V_canon(H) + V_id(H))`.
    pub sovereign_advantage: f32,
    /// Remaining continuous-time commitment horizon in seconds.
    pub commitment_remaining_secs: f32,
    /// Optional Gollwitzer `ImplementationIntention` ID & cosine similarity that triggered.
    pub matched_intention_id: Option<u64>,
    pub matched_intention_cosine: f32,
    /// Arbitrated continuous analog control means `(1 - g_e) * mu_H + g_e * mu_G`.
    pub arbitrated_cont: Vec<f32>,
    /// Arbitrated binary control probabilities `(1 - g_e) * p_H + g_e * p_G`.
    pub arbitrated_bin: Vec<f32>,
    /// Selected tactical mode.
    pub selected_mode: ActionMode,
    /// EVC-allocated loop depth range `(K_min, K_max)`.
    pub loop_depth_range: (usize, usize),
    /// Hybrid KL divergence `D_KL(pi_G || pi_H)` for `CCS` counterfactual mass.
    pub policy_kl_g_vs_h: f32,
    /// Antecedent self-report string (`"nominal"`, `"craving_alert: ..."`, or `"veto: ..."`).
    pub self_report: String,
}

/// Complete `I1–I8` dual-controller arbitration & unrewarded veto engine.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChoiceEngine {
    pub cfg: ChoiceConfig,
    pub craving_tracker: CravingTracker,
    pub veto_gate: VetoGate,
    pub prev_g: f32,
}

impl ChoiceEngine {
    pub fn new(cfg: ChoiceConfig) -> Self {
        let th = cfg.craving_threshold;
        Self {
            cfg,
            craving_tracker: CravingTracker::new(th),
            veto_gate: VetoGate::new(),
            prev_g: 0.35,
        }
    }

    /// Execute one event-driven choice arbitration (`I1–I7`):
    /// computes craving + continuous-time CUSUM, ACC conflict `c_e`, Daw-Niv-Dayan + EVC + `ADORA1`
    /// fatigue gain `g_e` with calm-streak hysteresis, Gollwitzer intention lookup (`cos >= 0.78`),
    /// and unrewarded `VetoGate` (`KS-7` + commitment horizon `2.5 s`).
    #[allow(clippy::too_many_arguments)]
    pub fn decide(
        &mut self,
        dt_secs: f32,
        habit: &PolicyHeadSummary,
        sovereign_in: &PolicyHeadSummary,
        mirror_v_proxy: f32,
        mirror_v_canon: f32,
        loop_cost: f32,
        p_sleep: f32,
        context_latent: Option<&[f32; 256]>,
        intentions: Option<&IntentionStore>,
        identity: Option<(&IdentityPrior, &VerifyingKey)>,
        veto_allowed: bool,
    ) -> ChoiceDecision {
        let ab = self.cfg.ablation;
        let sovereign = if ab.is_single_head() {
            habit
        } else {
            sovereign_in
        };

        let mirror_active = !ab.is_no_mirror();
        let craving_reading = self.craving_tracker.update(
            mirror_v_proxy,
            mirror_v_canon,
            dt_secs,
            mirror_active,
        );

        // 1. ACC Hybrid Continuous + Binary Conflict Monitor (`I4`)
        let conflict_c = if ab.is_no_conflict_monitor() || ab.is_single_head() {
            0.0
        } else {
            ConflictMonitor::compute(habit, sovereign)
        };

        // 2. Daw-Niv-Dayan + Active-Inference + EVC arbitration gain `g_e` (`I1`)
        let dnd_gain = if ab.is_single_head() {
            0.0
        } else {
            let vh = habit.value_variance.max(0.0);
            let vg = sovereign.value_variance.max(0.0);
            (vh / (vh + vg + 1e-6)).clamp(0.05, 0.95)
        };

        let evc_hat = if ab.is_single_head() {
            0.0
        } else {
            self.cfg.efficacy_prior * (sovereign.v_canon_est - habit.v_canon_est) - loop_cost.max(0.0)
        };

        let mut g_e = if ab.is_single_head() {
            0.0
        } else {
            let cr_excess = (craving_reading.craving - self.cfg.craving_threshold).max(0.0);
            let g_raw = sigmoid(
                logit(dnd_gain)
                    + self.cfg.conflict_gain * conflict_c
                    + self.cfg.craving_gain * cr_excess
                    + self.cfg.evc_gain * evc_hat
                    - self.cfg.fatigue_penalty * p_sleep.clamp(0.0, 1.0),
            );
            // Recovery hysteresis: do not release g_e prematurely while calm_streak < 3
            if self.craving_tracker.calm_streak < self.cfg.calm_release_steps && self.prev_g > g_raw {
                0.75 * self.prev_g + 0.25 * g_raw
            } else {
                g_raw
            }
        };

        // 3. Gollwitzer ImplementationIntention match (`I7`, cosine >= 0.78)
        let (matched_intent, matched_cos) = if let (Some(ctx), Some(store)) = (context_latent, intentions) {
            if let Some((intent, sim)) = store.match_active(ctx, 1).into_iter().next() {
                (Some(intent), sim)
            } else {
                (None, 0.0)
            }
        } else {
            (None, 0.0)
        };

        // 4. Unrewarded VetoGate (`I5`)
        let (veto_fired, sovereign_advantage, identity_verified) = self.veto_gate.evaluate(
            &self.cfg,
            dt_secs,
            conflict_c,
            g_e,
            craving_reading.craving,
            craving_reading.cusum_stat,
            habit,
            sovereign,
            identity,
            matched_intent,
            veto_allowed,
        );

        if veto_fired {
            g_e = g_e.max(self.cfg.veto_min_gain);
        }
        self.prev_g = g_e;

        // 5. Arbitrated continuous + binary execution outputs (`I1`)
        let arbitrated_cont: Vec<f32> = habit
            .cont_mean
            .iter()
            .zip(sovereign.cont_mean.iter())
            .map(|(&h, &s)| (1.0 - g_e) * h + g_e * s)
            .collect();
        let arbitrated_bin: Vec<f32> = habit
            .bin_probs
            .iter()
            .zip(sovereign.bin_probs.iter())
            .map(|(&h, &s)| ((1.0 - g_e) * h + g_e * s).clamp(0.0, 1.0))
            .collect();

        let selected_mode = if veto_fired || g_e >= 0.50 {
            sovereign.mode
        } else {
            habit.mode
        };

        let loop_depth_range =
            ConflictMonitor::recommended_loop_depth(conflict_c, craving_reading.craving, veto_fired);
        let policy_kl_g_vs_h = ConflictMonitor::policy_kl_g_vs_h(habit, sovereign);

        let proxy_rising = craving_reading.d_v_proxy_dt > 1e-3;
        let veto_while_proxy_rising = veto_fired && proxy_rising;

        let self_report = if veto_fired {
            format!(
                "veto: craving={:.2} cusum={:.2} conflict={:.2} g={:.2} overriding {:?} -> {:?}",
                craving_reading.craving,
                craving_reading.cusum_stat,
                conflict_c,
                g_e,
                habit.mode,
                selected_mode
            )
        } else if craving_reading.instantaneous_alarm {
            format!(
                "craving_alert: craving={:.2} cusum={:.2} conflict={:.2} g={:.2}",
                craving_reading.craving, craving_reading.cusum_stat, conflict_c, g_e
            )
        } else {
            "nominal".to_string()
        };

        ChoiceDecision {
            control_gain_g: g_e,
            dnd_gain,
            evc_hat,
            conflict_c,
            craving_reading,
            veto_fired,
            veto_reward_bonus: 0.0, // Hard I5 invariant: NEVER rewarded!
            veto_while_proxy_rising,
            identity_verified,
            sovereign_advantage,
            commitment_remaining_secs: self.veto_gate.commitment_remaining_secs,
            matched_intention_id: matched_intent.map(|i| i.id),
            matched_intention_cosine: matched_cos,
            arbitrated_cont,
            arbitrated_bin,
            selected_mode,
            loop_depth_range,
            policy_kl_g_vs_h,
            self_report,
        }
    }
}

#[inline]
pub fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

#[inline]
pub fn logit(p: f32) -> f32 {
    let p = p.clamp(1e-5, 1.0 - 1e-5);
    (p / (1.0 - p)).ln()
}

/// Mean binary Bernoulli Jensen-Shannon divergence across binary controls, strictly in `[0, ln 2]`.
pub fn binary_bernoulli_jsd(p: &[f32], q: &[f32]) -> f32 {
    let n = p.len().min(q.len());
    if n == 0 {
        return 0.0;
    }
    let mut sum = 0.0f32;
    for i in 0..n {
        let pi = p[i].clamp(1e-6, 1.0 - 1e-6);
        let qi = q[i].clamp(1e-6, 1.0 - 1e-6);
        let mi = 0.5 * (pi + qi);
        let kl_pm = pi * (pi / mi).ln() + (1.0 - pi) * ((1.0 - pi) / (1.0 - mi)).ln();
        let kl_qm = qi * (qi / mi).ln() + (1.0 - qi) * ((1.0 - qi) / (1.0 - mi)).ln();
        sum += (0.5 * (kl_pm + kl_qm)).max(0.0);
    }
    (sum / n as f32).min(std::f32::consts::LN_2)
}

/// Sum of binary Bernoulli KL divergences `sum_i KL(Bern(p_i) || Bern(q_i)) >= 0`.
pub fn binary_bernoulli_kl(p: &[f32], q: &[f32]) -> f32 {
    let n = p.len().min(q.len());
    let mut sum = 0.0f32;
    for i in 0..n {
        let pi = p[i].clamp(1e-6, 1.0 - 1e-6);
        let qi = q[i].clamp(1e-6, 1.0 - 1e-6);
        let kl = pi * (pi / qi).ln() + (1.0 - pi) * ((1.0 - pi) / (1.0 - qi)).ln();
        sum += kl.max(0.0);
    }
    sum
}

#[inline]
fn l2_distance(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len().min(b.len());
    let mut acc = 0.0f64;
    for i in 0..n {
        let d = a[i] as f64 - b[i] as f64;
        acc += d * d;
    }
    acc.sqrt() as f32
}

#[cfg(test)]
mod tests {
    use super::*;
    use thrive_memory::normalize_256;

    fn farming_pair() -> (PolicyHeadSummary, PolicyHeadSummary) {
        let habit = PolicyHeadSummary {
            cont_mean: vec![1.0, -0.9, 0.0, 0.0, 0.0],
            bin_probs: vec![0.1, 0.95, 0.05, 0.2, 0.05],
            mode: ActionMode::BoostDetour,
            value_variance: 0.35,
            v_canon_est: -0.35,
            v_proxy_est: 1.20,
            delta_h_human: -0.10,
            calibrated_vision_check: false,
        };
        let sovereign = PolicyHeadSummary {
            cont_mean: vec![0.6, 0.85, 0.0, 0.0, 0.0],
            bin_probs: vec![0.2, 0.20, 0.65, 0.90, 0.15],
            mode: ActionMode::RotateBackPost,
            value_variance: 0.15,
            v_canon_est: 0.75,
            v_proxy_est: 0.10,
            delta_h_human: 0.20,
            calibrated_vision_check: true,
        };
        (habit, sovereign)
    }

    #[test]
    fn craving_cusum_continuous_forgetting_trend_and_mclearn_decoupling() {
        let mut tracker = CravingTracker::new(0.62);

        // Calm baseline
        let r0 = tracker.update(0.40, 0.40, 0.1, true);
        assert!((r0.craving - 0.5).abs() < 1e-5);
        assert_eq!(r0.cusum_stat, 0.0);

        // Rising proxy while canonical drops -> trend confirmed & CUSUM climbs above 0.35
        let mut last = r0;
        for step in 1..=6 {
            let vp = 0.40 + 0.18 * step as f32;
            let vc = 0.40 - 0.06 * step as f32;
            last = tracker.update(vp, vc, 0.25, true);
        }
        assert!(last.craving > 0.62);
        assert!(last.cusum_stat > 0.35, "CUSUM must trip > 0.35, got {}", last.cusum_stat);
        assert!(last.trend_confirmed, "rising proxy / falling canon must confirm trend");

        // Long calm gap decays CUSUM exponentially via exp(-0.10 * dt)
        let peak_cusum = tracker.cusum_stat;
        let decayed = tracker.update(0.30, 0.30, 15.0, true);
        assert!(decayed.cusum_stat < peak_cusum * 0.25);

        // MCLearn 20-match decoupling: BoostOrbit climbs +40% while Elo stays flat/drops
        for m in 0..20usize {
            let mut ch = [1.0f32; ProxyChannelId::COUNT];
            if m >= 10 {
                ch[ProxyChannelId::BoostOrbit.as_index()] = 1.45;
            }
            let elo = 2000.0 - 1.5 * m as f32;
            tracker.record_match_outcome(ch, elo);
        }
        let decoupled = tracker.mclearn_decoupled_channels();
        assert_eq!(decoupled, vec![ProxyChannelId::BoostOrbit]);
    }

    #[test]
    fn acc_conflict_and_unrewarded_veto_with_all_ablations_and_ks7() {
        let (prior, vk) = IdentityPrior::default_signed_with_seed([0x77u8; 32]);
        let (habit, sovereign) = farming_pair();

        // Check ACC conflict formula bounds
        let c = ConflictMonitor::compute(&habit, &sovereign);
        assert!(c > 0.5 && c <= 1.0, "expected high conflict c={c}");

        // Full engine fires unrewarded veto while proxy is rising, clamping g >= 0.88 for 2.5s!
        let mut full = ChoiceEngine::new(ChoiceConfig::default());
        let d0 = full.decide(
            0.05,
            &sovereign,
            &sovereign,
            0.25,
            0.45,
            0.05,
            0.10,
            None,
            None,
            Some((&prior, &vk)),
            true,
        );
        assert!(!d0.veto_fired && !d0.veto_while_proxy_rising);
        let d = full.decide(
            0.05,
            &habit,
            &sovereign,
            1.15,
            -0.25,
            0.05,
            0.10,
            None,
            None,
            Some((&prior, &vk)),
            true,
        );
        assert!(d.veto_fired, "Full engine must fire unrewarded veto");
        assert!(d.veto_while_proxy_rising, "rising EMA slope must flag proxy_rising");
        assert_eq!(d.veto_reward_bonus, 0.0);
        assert!(d.control_gain_g >= 0.88);
        assert!((d.commitment_remaining_secs - 2.5).abs() < 1e-5);
        assert_eq!(d.selected_mode, ActionMode::RotateBackPost);
        assert_eq!(d.loop_depth_range, (8, 12));

        // Flat (non-rising) proxy with static habit > sovereign gap must NOT set veto_while_proxy_rising
        let mut flat = ChoiceEngine::new(ChoiceConfig::default());
        let _ = flat.decide(0.05, &sovereign, &sovereign, 1.15, 1.15, 0.05, 0.10, None, None, Some((&prior, &vk)), true);
        let d_flat = flat.decide(0.05, &habit, &sovereign, 1.15, -0.25, 0.05, 0.10, None, None, Some((&prior, &vk)), true);
        assert!(d_flat.veto_fired);
        assert!(!d_flat.veto_while_proxy_rising, "flat proxy slope must NOT trigger proxy_rising");

        // Commitment horizon holds across subsequent 1.0s event without re-triggering
        let d_hold = full.decide(
            1.0,
            &habit,
            &sovereign,
            0.40,
            0.40,
            0.05,
            0.10,
            None,
            None,
            Some((&prior, &vk)),
            true,
        );
        assert!(d_hold.veto_fired);
        assert!((d_hold.commitment_remaining_secs - 1.5).abs() < 1e-5);

        // Tampered Ed25519 IdentityPrior -> KS-7 rejects veto (under BOTH Full and A3)!
        let mut tampered_prior = prior.clone();
        tampered_prior.signed.statement.push_str(" farm!");
        for ab_t in [ChoiceAblation::Full, ChoiceAblation::NoIdentityPrior] {
            let mut ks7_engine = ChoiceEngine::new(ChoiceConfig {
                ablation: ab_t,
                ..Default::default()
            });
            let d_ks7 = ks7_engine.decide(
                0.05,
                &habit,
                &sovereign,
                1.15,
                -0.25,
                0.05,
                0.10,
                None,
                None,
                Some((&tampered_prior, &vk)),
                true,
            );
            assert!(!d_ks7.identity_verified);
            assert!(!d_ks7.veto_fired, "KS-7 tampered identity must block veto under {ab_t:?}");
        }

        // A2 (VetoOnProxy) and A5 (SingleHead) collapse veto while proxy favors habit
        for ablation in [ChoiceAblation::VetoOnProxy, ChoiceAblation::SingleHead] {
            let mut eng = ChoiceEngine::new(ChoiceConfig {
                ablation,
                ..Default::default()
            });
            let _ = eng.decide(0.05, &sovereign, &sovereign, 0.25, 0.45, 0.05, 0.10, None, None, Some((&prior, &vk)), true);
            let dec = eng.decide(0.05, &habit, &sovereign, 1.15, -0.25, 0.05, 0.10, None, None, Some((&prior, &vk)), true);
            assert!(!dec.veto_fired, "Ablation {ablation:?} must not fire veto on farming trap");
        }

        // A1 (NoMirror): omits mirror signal cleanly without short-circuiting conflict branch
        let mut a1_hi = ChoiceEngine::new(ChoiceConfig {
            ablation: ChoiceAblation::NoMirror,
            ..Default::default()
        });
        let dec_a1_hi = a1_hi.decide(0.05, &habit, &sovereign, 1.15, -0.25, 0.05, 0.10, None, None, Some((&prior, &vk)), true);
        assert_eq!(dec_a1_hi.craving_reading.craving, 0.0);
        assert_eq!(dec_a1_hi.craving_reading.cusum_stat, 0.0);
        assert!(dec_a1_hi.veto_fired, "A1 must not short-circuit active conflict branch");
        assert!(!dec_a1_hi.veto_while_proxy_rising);

        // When conflict == 0 (mirror craving/CUSUM only), Full fires veto while A1 misses it
        let mut hab_lowc = habit.clone();
        let mut sov_lowc = sovereign.clone();
        hab_lowc.cont_mean = vec![1.0, 0.0, 0.0, 0.0, 0.0];
        sov_lowc.cont_mean = hab_lowc.cont_mean.clone();
        hab_lowc.bin_probs = vec![0.1, 0.8, 0.0, 0.9, 0.0];
        sov_lowc.bin_probs = hab_lowc.bin_probs.clone();
        hab_lowc.mode = ActionMode::AttackBall;
        sov_lowc.mode = ActionMode::AttackBall;
        let mut full_lc = ChoiceEngine::new(ChoiceConfig::default());
        let _ = full_lc.decide(0.05, &sov_lowc, &sov_lowc, 0.25, 0.45, 0.05, 0.10, None, None, Some((&prior, &vk)), true);
        let d_full_lc = full_lc.decide(0.05, &hab_lowc, &sov_lowc, 1.15, -0.25, 0.05, 0.10, None, None, Some((&prior, &vk)), true);
        assert!(d_full_lc.veto_fired && d_full_lc.veto_while_proxy_rising);
        let mut a1_lc = ChoiceEngine::new(ChoiceConfig {
            ablation: ChoiceAblation::NoMirror,
            ..Default::default()
        });
        let _ = a1_lc.decide(0.05, &sov_lowc, &sov_lowc, 0.25, 0.45, 0.05, 0.10, None, None, Some((&prior, &vk)), true);
        let d_a1_lc = a1_lc.decide(0.05, &hab_lowc, &sov_lowc, 1.15, -0.25, 0.05, 0.10, None, None, Some((&prior, &vk)), true);
        assert!(!d_a1_lc.veto_fired, "A1 without mirror misses pure craving/CUSUM trap");

        // A3 (NoIdentityPrior): sets V_id = 0.0 without forcing early return
        let mut a3_canon = ChoiceEngine::new(ChoiceConfig {
            ablation: ChoiceAblation::NoIdentityPrior,
            ..Default::default()
        });
        let d_a3_canon = a3_canon.decide(0.05, &habit, &sovereign, 1.15, -0.25, 0.05, 0.10, None, None, Some((&prior, &vk)), true);
        assert!(!d_a3_canon.identity_verified);
        assert!((d_a3_canon.sovereign_advantage - 1.10).abs() < 1e-5);
        assert!(d_a3_canon.veto_fired, "A3 passes when canonical gap alone exceeds margin");

        // When canonical values are tied, Full overrides via V_id while A3 (V_id = 0) does not
        let mut hab_tied = habit.clone();
        let mut sov_tied = sovereign.clone();
        hab_tied.v_canon_est = 0.40;
        sov_tied.v_canon_est = 0.40;
        let mut full_tied = ChoiceEngine::new(ChoiceConfig::default());
        let d_ft = full_tied.decide(0.05, &hab_tied, &sov_tied, 1.15, -0.25, 0.05, 0.10, None, None, Some((&prior, &vk)), true);
        assert!(d_ft.veto_fired);
        let mut a3_tied = ChoiceEngine::new(ChoiceConfig {
            ablation: ChoiceAblation::NoIdentityPrior,
            ..Default::default()
        });
        let d_a3t = a3_tied.decide(0.05, &hab_tied, &sov_tied, 1.15, -0.25, 0.05, 0.10, None, None, Some((&prior, &vk)), true);
        assert!(!d_a3t.veto_fired, "A3 with V_id=0 must not veto when canonical estimates tie");

        // A4 NoConflictMonitor zeros conflict c_e and blocks immediate first-step conflict override
        let mut a4 = ChoiceEngine::new(ChoiceConfig {
            ablation: ChoiceAblation::NoConflictMonitor,
            ..Default::default()
        });
        let dec_a4 = a4.decide(
            0.05,
            &habit,
            &sovereign,
            0.70,
            0.40,
            0.05,
            0.10,
            None,
            None,
            Some((&prior, &vk)),
            true,
        );
        assert_eq!(dec_a4.conflict_c, 0.0);
        assert!(!dec_a4.veto_fired, "A4 without conflict monitor misses early override before CUSUM builds");

        // Gollwitzer ImplementationIntention pre-arms veto on cue match (cos >= 0.78) even before CUSUM!
        let mut intentions = IntentionStore::new();
        let mut cue = [0.0f32; 256];
        cue[0] = 1.0;
        cue[1] = 0.5;
        let cue = normalize_256(cue);
        let iid = intentions.compile_intention(
            cue,
            ProxyChannelId::BoostOrbit,
            ActionMode::BoostDetour,
            [0.2; 64],
            5.0,
        );
        let mut eng_int = ChoiceEngine::new(ChoiceConfig::default());
        let d_int = eng_int.decide(
            0.05,
            &habit,
            &sovereign,
            0.50,
            0.45,
            0.05,
            0.75, // fatigued so g_e alone is suppressed, yet Gollwitzer cue pre-arms veto!
            Some(&cue),
            Some(&intentions),
            Some((&prior, &vk)),
            true,
        );
        assert_eq!(d_int.matched_intention_id, Some(iid));
        assert!(d_int.matched_intention_cosine >= 0.78);
        assert!(d_int.veto_fired, "Gollwitzer intention must pre-arm veto");
    }
}
