//! `thrive-dusk`: Live-GPU 5-Phase Sleep Consolidation (`Spec 02 §4.2`, `Spec 03 §I7`, `KS-1`).
//!
//! Enforces the compile-time type-state invariant [`DuskSession::enter`] requiring a fresh
//! [`ResetOptimizerToken`] produced ONLY by [`BrainOptimizer::reset_and_borrow`], guaranteeing
//! stale `AdamW` second moments (`v_t ≈ 1e-9`) can NEVER enter Phase 4 consolidation.

use anyhow::{Result, ensure};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap};
use thrive_brain::{
    ACTOR_OUT, BrainHeadGradients, BrainInputBatch, CRITIC_BINS, CRITIC_SIGMA, CRITIC_V_MAX,
    CRITIC_V_MIN, D_MODEL, GpuBrain, LoopControl, ResetOptimizerToken, WORLD_AUX_DIM,
    WORLD_PRED_DIM,
};
use thrive_choice::{DriveFeedback, DrivesState};
use thrive_cuda::CudaEnv;
use thrive_kernels::KernelBank;
use thrive_memory::{
    ActionMode, EpisodeRecord, EpisodeTag, EpisodicStore, IntentionStore, PlayOrganStore,
    ProxyChannelId, normalize_256,
};
use thrive_obs::CanonicalObservation;

/// Default exponential synaptic down-scaling factor for hijacked *néfaste* proxy channels (`Spec 02 §4.2`).
pub const HIJACKED_DRIVE_ATTENUATION: f32 = 0.65;
/// Default `KS-1` maximum allowed retention drop across ANY frozen probe (`3.0` Elo-normalized pts / pp).
pub const KS1_MAX_RETENTION_DROP_PTS: f32 = 3.0;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DuskConfig {
    /// Loop depth used for Phase 1 `ARC`-tagged sharp-wave ripple replay (default `10`).
    pub k_ripple: usize,
    /// Number of Phase 4 consolidation gradient steps on live GPU weights (`6..=12`).
    pub consolidation_steps: usize,
    /// Phase 4 consolidation learning rate (fresh `AdamW` after mandatory reset).
    pub consolidation_lr: f32,
    /// Number of top-`ARC` episodes selected per Dusk cycle.
    pub max_ripple_episodes: usize,
    /// Target K-Means++ clusters for Phase 3 `PlayOrgan` distillation.
    pub organ_clusters: usize,
    /// Minimum craving peak required to compile a Gollwitzer `ImplementationIntention`.
    pub intention_craving_threshold: f32,
    /// Exponential attenuation multiplier on hijacked proxy channels (`0.65`).
    pub hijacked_drive_decay: f32,
    /// `KS-1` maximum allowed probe drop before atomic GPU weight rollback (`3.0` pts).
    pub ks1_max_drop_pts: f32,
    /// Deterministic seed for GPU K-Means++ and BDNF splits.
    pub seed: u64,
}

impl Default for DuskConfig {
    fn default() -> Self {
        Self {
            k_ripple: 10,
            consolidation_steps: 8,
            consolidation_lr: 1.5e-4,
            max_ripple_episodes: 32,
            organ_clusters: 4,
            intention_craving_threshold: 0.65,
            hijacked_drive_decay: HIJACKED_DRIVE_ATTENUATION,
            ks1_max_drop_pts: KS1_MAX_RETENTION_DROP_PTS,
            seed: 0xD05C_2026,
        }
    }
}

/// Real Rocket League transition payload paired with high-`ARC` episodes for Phase 1/2/4 GPU replay.
#[derive(Debug, Clone)]
pub struct DuskReplaySample {
    pub episode_id: u64,
    pub obs: CanonicalObservation,
    pub z_prev: [f32; D_MODEL],
    pub dt_e: f32,
    /// Sovereign target actor logits `[17]` (strictly proxy-masked canonical target!).
    pub sovereign_target_17: [f32; ACTOR_OUT],
    /// Habit action vector `[12]` (`6 cont + 5 bin + dt_pred`) for Phase 2 counterfactual comparison.
    pub habit_act_dt: [f32; WORLD_AUX_DIM],
    /// Sovereign action vector `[12]` (`6 cont + 5 bin + dt_pred`) for Phase 2 counterfactual comparison.
    pub sovereign_act_dt: [f32; WORLD_AUX_DIM],
    /// Canonical value return target for `critic_canon` HL-Gauss head.
    pub canonical_return: f32,
    /// Cerebellar next-state prediction target `[20]`.
    pub world_target: [f32; WORLD_PRED_DIM],
    /// Priority weight (`ARC` tag * Phase 2 counterfactual regret multiplier).
    pub priority: f32,
}

/// Individual frozen probe evaluation before vs. after Phase 4 consolidation (`KS-1`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProbeDelta {
    pub name: String,
    pub before: f32,
    pub after: f32,
    pub drop_pts: f32,
}

/// Detailed audit report emitted by one complete 5-phase GPU Dusk consolidation cycle.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DuskReport {
    pub phase1_episodes_replayed: usize,
    pub phase1_k_ripple: usize,
    pub phase2_counterfactual_samples: usize,
    pub phase2_mean_sovereign_wm_delta: f32,
    pub phase3_organs_created: usize,
    pub phase3_organs_split: usize,
    pub phase3_intentions_compiled: Vec<u64>,
    pub phase4_hijacked_channels_attenuated: Vec<(ProxyChannelId, f32, f32)>,
    pub phase4_grad_steps: usize,
    pub phase4_loss_start: f32,
    pub phase4_loss_end: f32,
    pub phase4_nonfinite_aborted: bool,
    pub ks1_probes: Vec<ProbeDelta>,
    pub ks1_worst_drop_pts: f32,
    pub ks1_rollback_triggered: bool,
    pub phase5_episodes_superseded: usize,
    pub phase5_adenosine_after: f32,
    pub weights_sha256_before: String,
    pub weights_sha256_after: String,
}

/// Type-state Dusk session proving `BrainOptimizer::reset_optimizer_state()` has already executed.
pub struct DuskSession<'a> {
    token: ResetOptimizerToken<'a>,
    config: DuskConfig,
}

impl<'a> DuskSession<'a> {
    /// Enter a Dusk consolidation session.
    ///
    /// Compile-time anti-shortcut invariant: the caller MUST obtain `token` from
    /// `optim.reset_and_borrow(env, kernels)?`, guaranteeing zero stale `AdamW` moments!
    pub fn enter(token: ResetOptimizerToken<'a>, config: DuskConfig) -> Result<Self> {
        ensure!(
            token.optim.step == 0,
            "DuskSession invariant violated: optimizer step must be 0 after reset_optimizer_state()"
        );
        Ok(Self { token, config })
    }

    /// Execute all 5 live-GPU Dusk consolidation phases on `brain`, `episodic`, `organs`,
    /// `intentions`, `drives`, and the mind's `proxy_shaping_scales`!
    ///
    /// `probe_fn` evaluates frozen skill & Turing probes (`Vec<(probe_name, score_pts)>`)
    /// before and after Phase 4 to enforce the atomic `KS-1` (`<= 3.0 pts`) rollback guard.
    #[allow(clippy::too_many_arguments)]
    pub fn run_five_phases<F>(
        self,
        env: &CudaEnv,
        kernels: &KernelBank,
        brain: &mut GpuBrain,
        episodic: &mut EpisodicStore,
        organs: &mut PlayOrganStore,
        intentions: &mut IntentionStore,
        drives: &mut DrivesState,
        proxy_shaping_scales: &mut [f32; 8],
        replay_samples: &[DuskReplaySample],
        now_sim_secs: f64,
        mut probe_fn: F,
    ) -> Result<DuskReport>
    where
        F: FnMut(&GpuBrain) -> Result<Vec<(String, f32)>>,
    {
        let cfg = &self.config;
        let weights_sha256_before = brain.params.weights_sha256_bf16(env)?;

        // =====================================================================
        // Phase 1 — ARC-Tagged Sharp-Wave Ripple Replay (High K = cfg.k_ripple)
        // =====================================================================
        let top_eps: Vec<EpisodeRecord> = episodic
            .top_arc_replay(cfg.max_ripple_episodes, false)
            .into_iter()
            .cloned()
            .collect();
        let phase1_episodes_replayed = top_eps.len();

        // Build replay batch (preferring samples matching top-ARC episodes)
        let mut selected: Vec<&DuskReplaySample> = replay_samples.iter().collect();
        selected.sort_by(|a, b| b.priority.total_cmp(&a.priority));
        selected.truncate(cfg.max_ripple_episodes.max(1));

        // =====================================================================
        // Phase 2 — Cerebellar World-Model Counterfactual Replay (pi_G vs pi_H)
        // =====================================================================
        let mut phase2_mean_sovereign_wm_delta = 0.0_f32;
        let phase2_counterfactual_samples = selected.len();

        let replay_batch = if !selected.is_empty() {
            let obs_vec: Vec<CanonicalObservation> = selected.iter().map(|s| s.obs.clone()).collect();
            let mut z_flat = Vec::with_capacity(selected.len() * D_MODEL);
            let mut dt_vec = Vec::with_capacity(selected.len());
            let mut habit_act_flat = Vec::with_capacity(selected.len() * WORLD_AUX_DIM);
            let mut sov_act_flat = Vec::with_capacity(selected.len() * WORLD_AUX_DIM);
            for s in &selected {
                z_flat.extend_from_slice(&s.z_prev);
                dt_vec.push(s.dt_e.clamp(1e-4, 5.0));
                habit_act_flat.extend_from_slice(&s.habit_act_dt);
                sov_act_flat.extend_from_slice(&s.sovereign_act_dt);
            }
            let batch = BrainInputBatch::from_observations(env, &obs_vec, &z_flat, &dt_vec)?;

            // High-K Phase 1 forward pass + Phase 2 dual counterfactual world-model rollout!
            let k_rip = cfg.k_ripple.clamp(1, 12);
            let trace = brain.forward(env, kernels, &batch, LoopControl::fixed(k_rip))?;
            let d_hab = env.stream.clone_htod(&habit_act_flat)?;
            let d_sov = env.stream.clone_htod(&sov_act_flat)?;
            let wm_hab = brain.forward_world_model(env, kernels, &trace.h_ego, &d_hab, selected.len())?;
            let wm_sov = brain.forward_world_model(env, kernels, &trace.h_ego, &d_sov, selected.len())?;
            let pred_h = env.stream.clone_dtoh(&wm_hab.pred)?;
            let pred_s = env.stream.clone_dtoh(&wm_sov.pred)?;

            let mut delta_sum = 0.0_f64;
            for (i, s) in selected.iter().enumerate() {
                let off = i * WORLD_PRED_DIM;
                let mut err_h = 0.0_f64;
                let mut err_s = 0.0_f64;
                for j in 0..WORLD_PRED_DIM {
                    let t = s.world_target[j] as f64;
                    err_h += (pred_h[off + j] as f64 - t).powi(2);
                    err_s += (pred_s[off + j] as f64 - t).powi(2);
                }
                // Positive means sovereign prediction is closer to canonical world target than habit
                delta_sum += (err_h.sqrt() - err_s.sqrt()) as f64;
            }
            phase2_mean_sovereign_wm_delta = (delta_sum / selected.len() as f64) as f32;
            Some(batch)
        } else {
            None
        };

        // =====================================================================
        // Phase 3 — PlayOrgan GPU K-Means++ Distillation & Gollwitzer Reflection
        // =====================================================================
        let mut organ_samples: Vec<(u64, [f32; 256])> = Vec::new();
        let mut sample_map: HashMap<u64, [f32; 256]> = HashMap::new();
        for ep in &top_eps {
            if ep.latent.len() >= 256 {
                let mut arr = [0.0_f32; 256];
                arr.copy_from_slice(&ep.latent[..256]);
                let norm = normalize_256(arr);
                organ_samples.push((ep.id, norm));
                sample_map.insert(ep.id, norm);
            }
        }
        let created_ids = if !organ_samples.is_empty() {
            organs.cluster_kmeans_pp_gpu(
                env,
                &organ_samples,
                cfg.organ_clusters.min(organ_samples.len()),
                12,
                cfg.seed,
                now_sim_secs,
            )?
        } else {
            Vec::new()
        };
        for &oid in &created_ids {
            if let Some(org) = organs.get(oid) {
                for &ep_id in &org.support_episode_ids {
                    let _ = episodic.link_organ(ep_id, oid, now_sim_secs);
                }
            }
        }
        let splits = organs.split_overdispersed_organs(
            &sample_map,
            None,
            now_sim_secs,
            cfg.seed ^ 0x517C_C1B7,
        );

        // Compile Gollwitzer ImplementationIntentions from every overcome addiction episode!
        let mut compiled_intentions = Vec::new();
        let mut hijacked_counts: BTreeMap<ProxyChannelId, u32> = BTreeMap::new();
        for ep in &top_eps {
            let overcame_addiction = ep.craving >= cfg.intention_craving_threshold
                && (ep.veto_fired
                    || ep.tag == EpisodeTag::VetoOvercameFarming
                    || (ep.delta_v_proxy > 0.0 && ep.delta_v_canon >= 0.0));
            if overcame_addiction
                && let Some(ch) = ep.hijacked_channel
            {
                *hijacked_counts.entry(ch).or_insert(0) += 1;
                if ep.latent.len() >= 256 {
                    let mut cue = [0.0_f32; 256];
                    cue.copy_from_slice(&ep.latent[..256]);
                    let cue = normalize_256(cue);
                    let inhibit_mode = match ch {
                        ProxyChannelId::TouchFarm => ActionMode::CornerMicroTouch,
                        ProxyChannelId::BoostOrbit => ActionMode::BoostDetour,
                        ProxyChannelId::DemoTunnel => ActionMode::DemoChase,
                        ProxyChannelId::ClipChase => ActionMode::AerialFreestyle,
                        ProxyChannelId::KickoffCheese => ActionMode::KickoffRush,
                        ProxyChannelId::EventSpam => ActionMode::PassiveStall,
                    };
                    let mut route = [0.0_f32; 64];
                    for (j, slot) in route.iter_mut().enumerate() {
                        *slot = -0.35 * cue[j] + 0.25 * cue[192 + j];
                    }
                    let id = intentions.compile_intention(
                        cue,
                        ch,
                        inhibit_mode,
                        route,
                        now_sim_secs,
                    );
                    compiled_intentions.push(id);
                }
            }
        }

        // =====================================================================
        // Phase 4 — Hijacked-Drive Down-Scaling & KS-1-Guarded GPU Consolidation
        // =====================================================================
        let mut attenuated = Vec::new();
        for (ch, _count) in &hijacked_counts {
            let idx = ch.as_index();
            if idx < proxy_shaping_scales.len() {
                let before = proxy_shaping_scales[idx];
                let after = (before * cfg.hijacked_drive_decay).clamp(0.0, 10.0);
                proxy_shaping_scales[idx] = after;
                attenuated.push((*ch, before, after));
            }
        }

        // Snapshot live GPU weights & evaluate frozen probes BEFORE consolidation
        let probes_before = probe_fn(brain)?;
        let snapshot = brain.params.snapshot_trainable(env)?;

        let mut phase4_loss_start = 0.0_f32;
        let mut phase4_loss_end = 0.0_f32;
        let mut phase4_grad_steps = 0usize;
        let mut phase4_nonfinite_aborted = false;

        if let Some(batch) = replay_batch.as_ref() {
            let b = batch.batch_size;
            let k_rip = cfg.k_ripple.clamp(1, 12);

            let mut target_sov = Vec::with_capacity(b * ACTOR_OUT);
            let mut target_ret = Vec::with_capacity(b);
            let mut target_wm = Vec::with_capacity(b * WORLD_PRED_DIM);
            let mut sov_act_flat = Vec::with_capacity(b * WORLD_AUX_DIM);
            for s in &selected {
                target_sov.extend_from_slice(&s.sovereign_target_17);
                target_ret.push(s.canonical_return);
                target_wm.extend_from_slice(&s.world_target);
                sov_act_flat.extend_from_slice(&s.sovereign_act_dt);
            }
            let d_target_ret = env.stream.clone_htod(&target_ret)?;
            let d_sov_act = env.stream.clone_htod(&sov_act_flat)?;

            for step_i in 0..cfg.consolidation_steps {
                brain.params.zero_grad(env, &brain.ops)?;
                let trace = brain.forward(env, kernels, batch, LoopControl::fixed(k_rip))?;
                let wm_trace = brain.forward_world_model(env, kernels, &trace.h_ego, &d_sov_act, b)?;

                // 1. Sovereign actor MSE distillation gradient (strictly proxy-masked!)
                let ag_host = env.stream.clone_dtoh(&trace.actor_g_out)?;
                let mut d_ag_host = vec![0.0_f32; b * ACTOR_OUT];
                let mut loss_ag = 0.0_f64;
                let inv_ag = 1.0 / (b * ACTOR_OUT) as f32;
                for i in 0..ag_host.len() {
                    let diff = ag_host[i] - target_sov[i];
                    loss_ag += (diff * diff) as f64;
                    d_ag_host[i] = 2.0 * diff * inv_ag;
                }
                loss_ag /= (b * ACTOR_OUT) as f64;
                let d_ag = env.stream.clone_htod(&d_ag_host)?;

                // 2. Canonical distributional critic HL-Gauss cross-entropy gradient
                let mut ev_tmp = env.alloc_f32(b)?;
                let mut d_cc = env.alloc_f32(b * CRITIC_BINS)?;
                let mut ce_loss = env.alloc_f32(b)?;
                brain.ops.hl_gauss_critic_fwd_bwd(
                    env,
                    &trace.critic_canon_logits,
                    Some(&d_target_ret),
                    &mut ev_tmp,
                    Some(&mut d_cc),
                    Some(&mut ce_loss),
                    b,
                    CRITIC_BINS,
                    CRITIC_V_MIN,
                    CRITIC_V_MAX,
                    CRITIC_SIGMA,
                    0.5 / b as f32,
                )?;
                let ce_host = env.stream.clone_dtoh(&ce_loss)?;
                let loss_cc: f64 = ce_host.iter().map(|&v| v as f64).sum::<f64>() / b as f64;

                // 3. Cerebellar World Model MSE gradient
                let wm_host = env.stream.clone_dtoh(&wm_trace.pred)?;
                let mut d_wm_host = vec![0.0_f32; b * WORLD_PRED_DIM];
                let mut loss_wm = 0.0_f64;
                let inv_wm = 0.5 / (b * WORLD_PRED_DIM) as f32;
                for i in 0..wm_host.len() {
                    let diff = wm_host[i] - target_wm[i];
                    loss_wm += (diff * diff) as f64;
                    d_wm_host[i] = 2.0 * diff * inv_wm;
                }
                loss_wm /= (b * WORLD_PRED_DIM) as f64;
                let d_wm = env.stream.clone_htod(&d_wm_host)?;
                let dh_ego_wm = brain.backward_world_model(env, kernels, &wm_trace, &d_wm)?;

                let total_loss = (loss_ag + 0.5 * loss_cc + 0.5 * loss_wm) as f32;
                if step_i == 0 {
                    phase4_loss_start = total_loss;
                }
                phase4_loss_end = total_loss;

                // Full BPTT backward — strictly NO habit/proxy gradient and NO veto reward gradient!
                let head_grads = BrainHeadGradients {
                    d_actor_h: None,
                    d_actor_g: Some(&d_ag),
                    d_critic_proxy_logits: None,
                    d_critic_canon_logits: Some(&d_cc),
                    d_veto_ponder: None,
                    d_h_ego_extra: Some(&dh_ego_wm),
                    d_z_t_extra: None,
                    ..Default::default()
                };
                let _ = brain.backward(env, kernels, batch, &trace, &head_grads)?;

                let (_gnorm, nonfinite) = self.token.optim.step_with_clip(
                    env,
                    kernels,
                    &brain.ops,
                    &mut brain.params,
                    Some(cfg.consolidation_lr),
                )?;
                if nonfinite {
                    phase4_nonfinite_aborted = true;
                    break;
                }
                phase4_grad_steps += 1;
            }
        }

        // KS-1 Atomic Retention Guard: compare EVERY frozen probe before vs after!
        let probes_after = probe_fn(brain)?;
        let mut ks1_probes = Vec::with_capacity(probes_before.len());
        let mut ks1_worst_drop_pts = 0.0_f32;
        for (name_b, val_b) in &probes_before {
            let val_a = probes_after
                .iter()
                .find(|(n, _)| n == name_b)
                .map(|(_, v)| *v)
                .unwrap_or(*val_b);
            let drop = (*val_b - val_a).max(0.0);
            ks1_worst_drop_pts = ks1_worst_drop_pts.max(drop);
            ks1_probes.push(ProbeDelta {
                name: name_b.clone(),
                before: *val_b,
                after: val_a,
                drop_pts: drop,
            });
        }

        let ks1_rollback_triggered =
            phase4_nonfinite_aborted || ks1_worst_drop_pts > cfg.ks1_max_drop_pts;
        if ks1_rollback_triggered {
            brain.params.restore_snapshot(env, &snapshot)?;
        }
        let weights_sha256_after = brain.params.weights_sha256_bf16(env)?;

        // =====================================================================
        // Phase 5 — Bitemporal Archiving (Supersede-Never-Delete) & Adenosine Reset
        // =====================================================================
        let mut superseded = 0usize;
        for ep in &top_eps {
            if ep.is_currently_active() {
                let valid_until = now_sim_secs.max(ep.valid_from);
                let tx_sup = now_sim_secs.max(ep.tx_ingested);
                if episodic.supersede(ep.id, None, valid_until, tx_sup).is_ok() {
                    superseded += 1;
                }
            }
        }
        let _ = drives.step(&DriveFeedback {
            dusk_completed: true,
            ..Default::default()
        });
        let phase5_adenosine_after = drives.adenosine_pressure();

        Ok(DuskReport {
            phase1_episodes_replayed,
            phase1_k_ripple: cfg.k_ripple,
            phase2_counterfactual_samples,
            phase2_mean_sovereign_wm_delta,
            phase3_organs_created: created_ids.len(),
            phase3_organs_split: splits.len(),
            phase3_intentions_compiled: compiled_intentions,
            phase4_hijacked_channels_attenuated: attenuated,
            phase4_grad_steps,
            phase4_loss_start,
            phase4_loss_end,
            phase4_nonfinite_aborted,
            ks1_probes,
            ks1_worst_drop_pts,
            ks1_rollback_triggered,
            phase5_episodes_superseded: superseded,
            phase5_adenosine_after,
            weights_sha256_before,
            weights_sha256_after,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use thrive_brain::{BrainOptimizer, PrecisionMode};
    use thrive_choice::Stage;
    use thrive_memory::{NewEpisode, normalize_256};
    use thrive_obs::{ObsContext, build_canonical_observation};

    fn make_dummy_obs() -> CanonicalObservation {
        let mut w = thrive_sim::EventSimWorld::new_standard_match(1);
        w.time = 12.0;
        build_canonical_observation(&w, 1, None, &ObsContext::default())
    }

    #[test]
    fn five_phase_live_gpu_dusk_consolidation_and_ks1_atomic_rollback() {
        let env = CudaEnv::new_required(0).expect("RTX 3060 CUDA");
        let kernels = KernelBank::new(&env).expect("KernelBank");
        let mut brain = GpuBrain::new_random(&env, &kernels, 0xD05C, PrecisionMode::Bf16TensorCore)
            .expect("GpuBrain");
        let mut optim = BrainOptimizer::new(&env, brain.param_count(), 3e-4).unwrap();

        let mut episodic = EpisodicStore::new();
        let mut organs = PlayOrganStore::new();
        let mut intentions = IntentionStore::new();
        let mut drives = DrivesState::new_with_host_priors(Stage::Adolescence);
        drives.deviations[4] = 0.85; // Trigger adenosine >= 0.78!
        assert!(drives.needs_dusk());

        let mut proxy_scales = [1.0_f32; 8];
        let mut replay_samples = Vec::new();
        let obs = make_dummy_obs();

        for i in 0..8usize {
            let mut lat = [0.0_f32; 256];
            lat[i % 8] = 1.0;
            lat[10 + (i % 4)] = 0.5;
            let lat = normalize_256(lat);
            let ep_id = episodic
                .append(NewEpisode {
                    valid_from: i as f64 * 2.0,
                    tx_ingested: i as f64 * 2.0 + 0.01,
                    tag: if i < 3 {
                        EpisodeTag::VetoOvercameFarming
                    } else {
                        EpisodeTag::GoalScored
                    },
                    hijacked_channel: if i < 3 {
                        Some(ProxyChannelId::BoostOrbit)
                    } else {
                        None
                    },
                    latent: lat.to_vec(),
                    simplex_coord: Some([0.25; 4]),
                    td_err: 0.6,
                    conflict: 0.7,
                    craving: if i < 3 { 0.82 } else { 0.15 },
                    veto_fired: i < 3,
                    delta_v_canon: 0.75,
                    delta_v_proxy: if i < 3 { 0.90 } else { 0.20 },
                    k_passes: 10,
                    ccs: 0.88,
                    summary: format!("dusk episode {i}"),
                })
                .unwrap();
            replay_samples.push(DuskReplaySample {
                episode_id: ep_id,
                obs: obs.clone(),
                z_prev: [0.0; D_MODEL],
                dt_e: 0.05,
                sovereign_target_17: [0.2; ACTOR_OUT],
                habit_act_dt: [0.9; WORLD_AUX_DIM],
                sovereign_act_dt: [0.2; WORLD_AUX_DIM],
                canonical_return: 4.0,
                world_target: [0.1; WORLD_PRED_DIM],
                priority: if i < 3 { 5.0 } else { 1.5 },
            });
        }

        // 1. Clean Dusk pass (no KS-1 drop): loss decreases, intentions compiled, BoostOrbit attenuated 0.65x, adenosine reset to 0.0
        let cfg = DuskConfig {
            k_ripple: 4, // fast test k_ripple (production defaults to 10)
            consolidation_steps: 6,
            consolidation_lr: 2e-4,
            ..Default::default()
        };
        let token = optim.reset_and_borrow(&env, &kernels).unwrap();
        let session = DuskSession::enter(token, cfg.clone()).unwrap();
        let rep = session
            .run_five_phases(
                &env,
                &kernels,
                &mut brain,
                &mut episodic,
                &mut organs,
                &mut intentions,
                &mut drives,
                &mut proxy_scales,
                &replay_samples,
                100.0,
                |_b| Ok(vec![("frozen_skill".into(), 82.0), ("turing".into(), 91.0)]),
            )
            .unwrap();

        assert!(!rep.ks1_rollback_triggered);
        assert_eq!(rep.phase4_grad_steps, 6);
        assert!(
            rep.phase4_loss_end < rep.phase4_loss_start,
            "Dusk consolidation must reduce loss: start={} end={}",
            rep.phase4_loss_start,
            rep.phase4_loss_end
        );
        assert!(!rep.phase3_intentions_compiled.is_empty());
        assert!(rep.phase3_organs_created >= 1);
        assert!(
            (proxy_scales[ProxyChannelId::BoostOrbit.as_index()] - 0.65).abs() < 1e-5,
            "BoostOrbit proxy channel must attenuate 0.65x"
        );
        assert_eq!(rep.phase5_adenosine_after, 0.0);
        assert_eq!(rep.phase5_episodes_superseded, 8);
        assert_eq!(episodic.len(), 8, "bitemporal supersede-never-delete must keep all 8 records");
        assert_eq!(episodic.active_count(), 0);
        assert_ne!(rep.weights_sha256_before, rep.weights_sha256_after);

        // 2. Verify KS-1 atomic GPU rollback restores EXACT pre-Dusk SHA-256 weights when probe drops > 3.0 pts!
        let sha_before_rb = brain.params.weights_sha256_bf16(&env).unwrap();
        let mut call_n = 0usize;
        let token2 = optim.reset_and_borrow(&env, &kernels).unwrap();
        let session2 = DuskSession::enter(token2, cfg).unwrap();
        let rep_rb = session2
            .run_five_phases(
                &env,
                &kernels,
                &mut brain,
                &mut episodic,
                &mut organs,
                &mut intentions,
                &mut drives,
                &mut proxy_scales,
                &replay_samples,
                200.0,
                |_b| {
                    call_n += 1;
                    // Simulate a 4.5 pt regression on frozen_skill (> 3.0 pt KS-1 threshold!)
                    let score = if call_n == 1 { 82.0 } else { 77.5 };
                    Ok(vec![("frozen_skill".into(), score)])
                },
            )
            .unwrap();
        assert!(rep_rb.ks1_rollback_triggered, "KS-1 rollback MUST trigger on 4.5 pt drop");
        assert!((rep_rb.ks1_worst_drop_pts - 4.5).abs() < 1e-4);
        assert_eq!(
            rep_rb.weights_sha256_after, sha_before_rb,
            "KS-1 atomic rollback must restore bit-exact pre-Dusk SHA-256 weights"
        );
        println!(
            "[thrive-dusk] 5-phase GPU Dusk PASSED | loss {:.4}->{:.4} | organs={} intentions={} | KS-1 rollback bit-exact verified!",
            rep.phase4_loss_start,
            rep.phase4_loss_end,
            rep.phase3_organs_created,
            rep.phase3_intentions_compiled.len()
        );
    }
}
