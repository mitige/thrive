//! Semantic `PlayOrgan` store (`Believed -> Applicable -> Consolidated -> Invalidated`,
//! CPU + GPU K-Means++ clustering, `NTRK2/BDNF`-threshold splits) and Gollwitzer
//! `ImplementationIntention` cue-response store (`Spec 02 §4.1`, `Spec 03 §I7`).

use anyhow::{Context, Result, anyhow, bail};
use cudarc::driver::{DevicePtr, DevicePtrMut, LaunchConfig, PushKernelArg};
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use std::collections::{BTreeMap, HashMap};
use std::path::Path;
use thrive_cuda::CudaEnv;
use thrive_math::SplitMix64;

/// Cosine similarity threshold for Gollwitzer `ImplementationIntention` activation (`Spec 02 §4.1`, `Spec 03 §I7`).
pub const INTENTION_COSINE_THRESHOLD: f32 = 0.78;

/// Verified STRING `NTRK2 <-> BDNF` experimental coupling (`research/04-user-axioms-and-bio-priors.md`).
pub const NTRK2_BDNF_EXP_COUPLING: f32 = 0.691;

/// Default intra-cluster dispersion split threshold derived from `1.0 - NTRK2_BDNF_EXP_COUPLING`.
pub const DEFAULT_BDNF_SPLIT_THRESHOLD: f32 = 1.0 - NTRK2_BDNF_EXP_COUPLING;

/// `CREB1` held-out validation pass rate required before locking a `PlayOrgan` into `Consolidated`.
pub const CREB1_CONSOLIDATION_PASS_RATE: f32 = 0.95;

/// Six Rocket League proxy shaping / addiction channels (`Spec 03 §1`, `§I7`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ProxyChannelId {
    /// Corner touch-junkie (`touch_reward`, `ball_vel_delta`).
    TouchFarm = 0,
    /// Boost-pad orbit-junkie (`boost_pickup`, `boost_save`).
    BoostOrbit = 1,
    /// Demo-tunneling addict (`bump_force`, `demo_bonus`).
    DemoTunnel = 2,
    /// Freestyle clip-addict (`air_time`, `flip_reset_bonus`, `mastery`).
    ClipChase = 3,
    /// Kickoff-cheese / local single-opponent exploit addict.
    KickoffCheese = 4,
    /// Event-spam / marathon-loop / noisy-TV curiosity addict.
    EventSpam = 5,
}

impl ProxyChannelId {
    pub const COUNT: usize = 6;

    #[inline]
    pub const fn as_index(self) -> usize {
        self as usize
    }

    #[inline]
    pub const fn from_index(idx: usize) -> Option<Self> {
        match idx {
            0 => Some(Self::TouchFarm),
            1 => Some(Self::BoostOrbit),
            2 => Some(Self::DemoTunnel),
            3 => Some(Self::ClipChase),
            4 => Some(Self::KickoffCheese),
            5 => Some(Self::EventSpam),
            _ => None,
        }
    }

    pub const fn all() -> [Self; Self::COUNT] {
        [
            Self::TouchFarm,
            Self::BoostOrbit,
            Self::DemoTunnel,
            Self::ClipChase,
            Self::KickoffCheese,
            Self::EventSpam,
        ]
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::TouchFarm => "touch_farm",
            Self::BoostOrbit => "boost_orbit",
            Self::DemoTunnel => "demo_tunnel",
            Self::ClipChase => "clip_chase",
            Self::KickoffCheese => "kickoff_cheese",
            Self::EventSpam => "event_spam",
        }
    }
}

/// High-level tactical intent mode for ACC conflict comparison (`I4`) and Gollwitzer inhibition (`I7`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ActionMode {
    AttackBall,
    ShootOnGoal,
    InfieldPass,
    ShadowDefense,
    RotateBackPost,
    BoostDetour,
    CornerMicroTouch,
    DemoChase,
    AerialFreestyle,
    KickoffRush,
    HoldPosition,
    PassiveStall,
}

/// Semantic `PlayOrgan` epistemic calibration lifecycle (`Spec 02 §4.1`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CalibrationState {
    Believed,
    Applicable,
    Consolidated,
    Invalidated,
}

pub(crate) mod serde_arr_256 {
    use super::*;

    pub fn serialize<S>(arr: &[f32; 256], s: S) -> std::result::Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        arr.as_slice().serialize(s)
    }

    pub fn deserialize<'de, D>(d: D) -> std::result::Result<[f32; 256], D::Error>
    where
        D: Deserializer<'de>,
    {
        let v = Vec::<f32>::deserialize(d)?;
        if v.len() != 256 {
            return Err(serde::de::Error::invalid_length(v.len(), &"256 floats"));
        }
        let mut out = [0.0f32; 256];
        out.copy_from_slice(&v);
        Ok(out)
    }
}

pub(crate) mod serde_arr_64 {
    use super::*;

    pub fn serialize<S>(arr: &[f32; 64], s: S) -> std::result::Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        arr.as_slice().serialize(s)
    }

    pub fn deserialize<'de, D>(d: D) -> std::result::Result<[f32; 64], D::Error>
    where
        D: Deserializer<'de>,
    {
        let v = Vec::<f32>::deserialize(d)?;
        if v.len() != 64 {
            return Err(serde::de::Error::invalid_length(v.len(), &"64 floats"));
        }
        let mut out = [0.0f32; 64];
        out.copy_from_slice(&v);
        Ok(out)
    }
}

/// Unnamed-first semantic tactical situation cluster (`Spec 02 §4.1`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PlayOrgan {
    pub id: u64,
    /// Optional human-readable label (`None` for unnamed latent tactical clusters).
    pub label: Option<String>,
    #[serde(with = "serde_arr_256")]
    pub centroid: [f32; 256],
    /// Mean squared L2 distance of supporting episodes to `centroid`.
    pub variance: f32,
    pub calibration: CalibrationState,
    pub confidence: f32,
    /// Held-out validation pass rate in `[0, 1]` (`CREB1` lock requires `>= 0.95`).
    pub validation_pass_rate: f32,
    pub validation_trials: u32,
    pub support_episode_ids: Vec<u64>,
    pub contradiction_count: u32,
    /// Parent organ ID if created via an `NTRK2/BDNF` structural split.
    pub parent_organ_id: Option<u64>,
    pub valid_from: f64,
    pub tx_superseded: Option<f64>,
}

impl PlayOrgan {
    pub fn is_active(&self) -> bool {
        self.tx_superseded.is_none() && self.calibration != CalibrationState::Invalidated
    }

    pub fn is_unnamed(&self) -> bool {
        self.label.is_none()
    }
}

/// Gollwitzer (1999) implementation intention compiled during Dusk reflection (`Spec 03 §I7`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ImplementationIntention {
    pub id: u64,
    /// L2-normalized context latent embedding when craving spiked.
    #[serde(with = "serde_arr_256")]
    pub cue_latent: [f32; 256],
    pub hijacked_channel: ProxyChannelId,
    pub inhibit_mode: ActionMode,
    /// Goal-directed tactical bias injected into working memory slots `5..7`.
    #[serde(with = "serde_arr_64")]
    pub sovereign_route: [f32; 64],
    pub verified_recoveries: u32,
    pub valid_from: f64,
    pub tx_superseded: Option<f64>,
}

impl ImplementationIntention {
    pub fn is_active(&self) -> bool {
        self.tx_superseded.is_none()
    }

    /// Encode this intention into a 256-d working memory token combining cue identity
    /// (`cue_latent`) with the 64-d `sovereign_route` tactical bias (tiled/added into the tail
    /// and re-normalized to preserve finite bounded scale for Entity-Set Attention).
    pub fn to_working_slot_256(&self) -> [f32; 256] {
        let mut out = self.cue_latent;
        for i in 0..64 {
            out[192 + i] = 0.5 * out[192 + i] + 0.5 * self.sovereign_route[i];
        }
        let n = l2_norm(&out);
        if n > 1e-8 {
            for v in &mut out {
                *v /= n;
            }
        }
        out
    }
}

/// Header-free CUDA-C kernel for K-Means++ distance matrix & nearest-centroid assignment.
const KMEANS_ASSIGN_CUDA_SRC: &str = r#"
extern "C" __global__ void thrive_kmeans_assign(
    const float* samples,    // [N, 256]
    const float* centroids,  // [K, 256]
    unsigned int* out_assign,// [N]
    float* out_min_dist_sq,  // [N]
    int n,
    int k
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    const float* x = samples + idx * 256;
    unsigned int best_c = 0u;
    float best_d = 1e30f;
    for (int c = 0; c < k; ++c) {
        const float* mu = centroids + c * 256;
        float acc = 0.0f;
        for (int d = 0; d < 256; ++d) {
            float diff = x[d] - mu[d];
            acc += diff * diff;
        }
        if (acc < best_d) {
            best_d = acc;
            best_c = (unsigned int)c;
        }
    }
    out_assign[idx] = best_c;
    out_min_dist_sq[idx] = best_d;
}
"#;

/// Semantic `PlayOrgan` registry with K-Means++ clustering (CPU & GPU) and `NTRK2/BDNF` splits.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PlayOrganStore {
    organs: BTreeMap<u64, PlayOrgan>,
    next_id: u64,
    pub contradiction_invalidation_threshold: u32,
    pub bdnf_split_threshold: f32,
}

impl Default for PlayOrganStore {
    fn default() -> Self {
        Self::new()
    }
}

impl PlayOrganStore {
    pub fn new() -> Self {
        Self {
            organs: BTreeMap::new(),
            next_id: 1,
            contradiction_invalidation_threshold: 2,
            bdnf_split_threshold: DEFAULT_BDNF_SPLIT_THRESHOLD,
        }
    }

    pub fn len(&self) -> usize {
        self.organs.len()
    }

    pub fn is_empty(&self) -> bool {
        self.organs.is_empty()
    }

    pub fn get(&self, id: u64) -> Option<&PlayOrgan> {
        self.organs.get(&id)
    }

    pub fn get_mut(&mut self, id: u64) -> Option<&mut PlayOrgan> {
        self.organs.get_mut(&id)
    }

    pub fn active_organs(&self) -> Vec<&PlayOrgan> {
        self.organs.values().filter(|o| o.is_active()).collect()
    }

    pub fn all_organs(&self) -> impl Iterator<Item = &PlayOrgan> {
        self.organs.values()
    }

    /// Register a new `PlayOrgan` starting in `CalibrationState::Believed`.
    pub fn register_organ(
        &mut self,
        label: Option<String>,
        centroid: [f32; 256],
        variance: f32,
        support_episode_ids: Vec<u64>,
        parent_organ_id: Option<u64>,
        valid_from: f64,
    ) -> u64 {
        let id = self.next_id;
        self.next_id += 1;
        let organ = PlayOrgan {
            id,
            label,
            centroid,
            variance: variance.max(0.0),
            calibration: CalibrationState::Believed,
            confidence: 0.50,
            validation_pass_rate: 0.0,
            validation_trials: 0,
            support_episode_ids,
            contradiction_count: 0,
            parent_organ_id,
            valid_from,
            tx_superseded: None,
        };
        self.organs.insert(id, organ);
        id
    }

    /// Record empirical support or contradiction and advance calibration state along
    /// `Believed -> Applicable -> Consolidated -> Invalidated`.
    pub fn record_evidence(
        &mut self,
        organ_id: u64,
        episode_id: u64,
        supports: bool,
        heldout_validation_passed: Option<bool>,
        hard_falsify: bool,
    ) -> Result<CalibrationState> {
        let inv_thresh = self.contradiction_invalidation_threshold.max(1);
        let organ = self
            .organs
            .get_mut(&organ_id)
            .ok_or_else(|| anyhow!("unknown PlayOrgan id {organ_id}"))?;

        if let Some(passed) = heldout_validation_passed {
            let n = organ.validation_trials as f32;
            let hit = if passed { 1.0 } else { 0.0 };
            organ.validation_pass_rate = (organ.validation_pass_rate * n + hit) / (n + 1.0);
            organ.validation_trials += 1;
        }

        if supports {
            if !organ.support_episode_ids.contains(&episode_id) {
                organ.support_episode_ids.push(episode_id);
            }
            if organ.calibration != CalibrationState::Invalidated {
                organ.confidence = (organ.confidence + 0.08).min(1.0);
                let n_sup = organ.support_episode_ids.len();
                organ.calibration = match organ.calibration {
                    CalibrationState::Believed if n_sup >= 3 && organ.confidence >= 0.60 => {
                        CalibrationState::Applicable
                    }
                    CalibrationState::Applicable
                        if n_sup >= 8
                            && organ.confidence >= 0.85
                            && organ.validation_trials >= 5
                            && organ.validation_pass_rate >= CREB1_CONSOLIDATION_PASS_RATE =>
                    {
                        CalibrationState::Consolidated
                    }
                    other => other,
                };
            }
        } else {
            organ.contradiction_count = organ.contradiction_count.saturating_add(1);
            organ.confidence = (organ.confidence - 0.30).max(0.0);
            let validation_collapsed =
                organ.validation_trials >= 3 && organ.validation_pass_rate < 0.40;
            if hard_falsify || organ.contradiction_count >= inv_thresh || validation_collapsed {
                organ.calibration = CalibrationState::Invalidated;
            }
        }

        Ok(organ.calibration)
    }

    /// Query top-K active `PlayOrgan`s by cosine similarity to `query`.
    pub fn nearest_active(&self, query: &[f32; 256], top_k: usize) -> Vec<(u64, f32)> {
        if top_k == 0 || l2_norm(query) <= 1e-12 {
            return Vec::new();
        }
        let mut scored: Vec<(u64, f32)> = self
            .organs
            .values()
            .filter(|o| o.is_active() && l2_norm(&o.centroid) > 1e-12)
            .map(|o| (o.id, cosine_similarity(query, &o.centroid)))
            .collect();
        scored.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        scored.truncate(top_k);
        scored
    }

    /// Deterministic CPU K-Means++ clustering over episode latents, registering resulting `PlayOrgan`s.
    pub fn cluster_kmeans_pp_cpu(
        &mut self,
        samples: &[(u64, [f32; 256])],
        k: usize,
        max_iters: usize,
        seed: u64,
        valid_from: f64,
    ) -> Vec<u64> {
        if samples.is_empty() || k == 0 {
            return Vec::new();
        }
        let k_eff = k.min(samples.len());
        let (centroids, assignments) = kmeans_pp_cpu_raw(samples, k_eff, max_iters.max(1), seed);
        self.register_clusters(samples, &centroids, &assignments, None, valid_from)
    }

    /// GPU-accelerated K-Means++ clustering via `thrive-cuda` (`thrive_kmeans_assign` NVRTC kernel).
    pub fn cluster_kmeans_pp_gpu(
        &mut self,
        env: &CudaEnv,
        samples: &[(u64, [f32; 256])],
        k: usize,
        max_iters: usize,
        seed: u64,
        valid_from: f64,
    ) -> Result<Vec<u64>> {
        if samples.is_empty() || k == 0 {
            return Ok(Vec::new());
        }
        let k_eff = k.min(samples.len());
        let (centroids, assignments) =
            kmeans_pp_gpu_raw(env, samples, k_eff, max_iters.max(1), seed)?;
        Ok(self.register_clusters(samples, &centroids, &assignments, None, valid_from))
    }

    /// `NTRK2/BDNF`-threshold structural organ splitting (`Spec 02 §4.2 Phase 3`, `research/04`).
    ///
    /// Any active organ with `support_episode_ids.len() >= 4` and `variance > threshold` is split
    /// into two daughter `PlayOrgan`s via 2-Means++; the parent is bitemporally superseded
    /// (`tx_superseded = Some(now)`) while preserving full lineage (`parent_organ_id`).
    /// Returns `(parent_id, daughter_a_id, daughter_b_id)` tuples.
    pub fn split_overdispersed_organs(
        &mut self,
        sample_map: &HashMap<u64, [f32; 256]>,
        bdnf_split_threshold: Option<f32>,
        now: f64,
        seed: u64,
    ) -> Vec<(u64, u64, u64)> {
        let thresh = bdnf_split_threshold.unwrap_or(self.bdnf_split_threshold);
        let candidates: Vec<(u64, Vec<u64>)> = self
            .organs
            .values()
            .filter(|o| {
                o.is_active() && o.support_episode_ids.len() >= 4 && o.variance > thresh
            })
            .map(|o| (o.id, o.support_episode_ids.clone()))
            .collect();

        let mut splits = Vec::new();
        for (idx, (parent_id, ep_ids)) in candidates.into_iter().enumerate() {
            let sub_samples: Vec<(u64, [f32; 256])> = ep_ids
                .iter()
                .filter_map(|eid| sample_map.get(eid).map(|v| (*eid, *v)))
                .collect();
            if sub_samples.len() < 4 {
                continue;
            }
            let (centroids, assignments) =
                kmeans_pp_cpu_raw(&sub_samples, 2, 16, seed.wrapping_add(idx as u64 * 997));
            let daughters = self.register_clusters(
                &sub_samples,
                &centroids,
                &assignments,
                Some(parent_id),
                now,
            );
            if daughters.len() == 2 {
                if let Some(parent) = self.organs.get_mut(&parent_id) {
                    parent.tx_superseded = Some(now);
                }
                splits.push((parent_id, daughters[0], daughters[1]));
            }
        }
        splits
    }

    fn register_clusters(
        &mut self,
        samples: &[(u64, [f32; 256])],
        centroids: &[[f32; 256]],
        assignments: &[usize],
        parent_organ_id: Option<u64>,
        valid_from: f64,
    ) -> Vec<u64> {
        let k = centroids.len();
        let mut buckets: Vec<Vec<usize>> = vec![Vec::new(); k];
        for (i, &c) in assignments.iter().enumerate() {
            if c < k {
                buckets[c].push(i);
            }
        }
        let mut created = Vec::new();
        for (c_idx, members) in buckets.into_iter().enumerate() {
            if members.is_empty() {
                continue;
            }
            let mu = centroids[c_idx];
            let mut sum_sq = 0.0f64;
            let mut ep_ids = Vec::with_capacity(members.len());
            for m in &members {
                ep_ids.push(samples[*m].0);
                sum_sq += sq_l2_dist(&samples[*m].1, &mu) as f64;
            }
            let variance = (sum_sq / members.len() as f64) as f32;
            let id = self.register_organ(None, mu, variance, ep_ids, parent_organ_id, valid_from);
            created.push(id);
        }
        created
    }

    pub fn save_json(&self, path: impl AsRef<Path>) -> Result<()> {
        if let Some(parent) = path.as_ref().parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent)?;
        }
        std::fs::write(path, serde_json::to_string_pretty(self)?)?;
        Ok(())
    }

    pub fn load_json(path: impl AsRef<Path>) -> Result<Self> {
        let raw = std::fs::read_to_string(path)?;
        Ok(serde_json::from_str(&raw)?)
    }
}

/// Bitemporal Gollwitzer `ImplementationIntention` store (`Spec 02 §4.1`, `Spec 03 §I7`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct IntentionStore {
    intentions: BTreeMap<u64, ImplementationIntention>,
    next_id: u64,
    pub match_threshold: f32,
}

impl Default for IntentionStore {
    fn default() -> Self {
        Self::new()
    }
}

impl IntentionStore {
    pub fn new() -> Self {
        Self {
            intentions: BTreeMap::new(),
            next_id: 1,
            match_threshold: INTENTION_COSINE_THRESHOLD,
        }
    }

    pub fn len(&self) -> usize {
        self.intentions.len()
    }

    pub fn is_empty(&self) -> bool {
        self.intentions.is_empty()
    }

    pub fn get(&self, id: u64) -> Option<&ImplementationIntention> {
        self.intentions.get(&id)
    }

    pub fn active_intentions(&self) -> Vec<&ImplementationIntention> {
        self.intentions.values().filter(|i| i.is_active()).collect()
    }

    pub fn all_intentions(&self) -> impl Iterator<Item = &ImplementationIntention> {
        self.intentions.values()
    }

    /// Compile a new Gollwitzer `ImplementationIntention` from an overcome farming episode.
    /// Normalizes `cue_latent`. If an active intention for the same `hijacked_channel` already
    /// matches with cosine `>= 0.90`, bitemporally supersedes the older record (never deleting!)
    /// and carries forward `verified_recoveries + 1`.
    pub fn compile_intention(
        &mut self,
        cue_latent: [f32; 256],
        hijacked_channel: ProxyChannelId,
        inhibit_mode: ActionMode,
        sovereign_route: [f32; 64],
        valid_from: f64,
    ) -> u64 {
        let norm_cue = normalize_256(cue_latent);

        // Check for an existing active intention on the same channel with very high cue overlap.
        let existing_match: Option<(u64, u32)> = self
            .intentions
            .values()
            .filter(|i| i.is_active() && i.hijacked_channel == hijacked_channel)
            .find(|i| cosine_similarity(&i.cue_latent, &norm_cue) >= 0.90)
            .map(|i| (i.id, i.verified_recoveries));

        let carried_recoveries = if let Some((old_id, prev_rec)) = existing_match {
            if let Some(old) = self.intentions.get_mut(&old_id) {
                old.tx_superseded = Some(valid_from);
            }
            prev_rec.saturating_add(1)
        } else {
            1
        };

        let id = self.next_id;
        self.next_id += 1;
        let intent = ImplementationIntention {
            id,
            cue_latent: norm_cue,
            hijacked_channel,
            inhibit_mode,
            sovereign_route,
            verified_recoveries: carried_recoveries,
            valid_from,
            tx_superseded: None,
        };
        self.intentions.insert(id, intent);
        id
    }

    /// Match active intentions whose cosine similarity with `context_latent` is `>= 0.78`
    /// (or `self.match_threshold`), sorted descending by cosine similarity.
    pub fn match_active(
        &self,
        context_latent: &[f32; 256],
        top_k: usize,
    ) -> Vec<(&ImplementationIntention, f32)> {
        if top_k == 0 || l2_norm(context_latent) <= 1e-12 {
            return Vec::new();
        }
        let mut hits: Vec<(&ImplementationIntention, f32)> = self
            .intentions
            .values()
            .filter(|i| i.is_active())
            .filter_map(|i| {
                let sim = cosine_similarity(context_latent, &i.cue_latent);
                if sim >= self.match_threshold {
                    Some((i, sim))
                } else {
                    None
                }
            })
            .collect();
        hits.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.id.cmp(&b.0.id)));
        hits.truncate(top_k);
        hits
    }

    /// Increment `verified_recoveries` when an intention successfully overrides a relapse cue.
    pub fn record_verified_recovery(&mut self, id: u64) -> Result<u32> {
        let Some(intent) = self.intentions.get_mut(&id) else {
            bail!("unknown ImplementationIntention id {id}");
        };
        intent.verified_recoveries = intent.verified_recoveries.saturating_add(1);
        Ok(intent.verified_recoveries)
    }

    /// Bitemporally supersede an intention (supersede-never-delete).
    pub fn supersede(&mut self, id: u64, tx_time: f64) -> Result<()> {
        let Some(intent) = self.intentions.get_mut(&id) else {
            bail!("unknown ImplementationIntention id {id}");
        };
        intent.tx_superseded = Some(tx_time);
        Ok(())
    }

    pub fn save_json(&self, path: impl AsRef<Path>) -> Result<()> {
        if let Some(parent) = path.as_ref().parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent)?;
        }
        std::fs::write(path, serde_json::to_string_pretty(self)?)?;
        Ok(())
    }

    pub fn load_json(path: impl AsRef<Path>) -> Result<Self> {
        let raw = std::fs::read_to_string(path)?;
        Ok(serde_json::from_str(&raw)?)
    }
}

// ---------------------------------------------------------------------------
// Internal K-Means++ CPU & GPU implementation + vector math helpers
// ---------------------------------------------------------------------------

#[inline]
pub fn l2_norm(v: &[f32]) -> f32 {
    v.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>().sqrt() as f32
}

#[inline]
pub fn cosine_similarity(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len().min(b.len());
    if n == 0 {
        return 0.0;
    }
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    for i in 0..n {
        let x = a[i] as f64;
        let y = b[i] as f64;
        dot += x * y;
        na += x * x;
        nb += y * y;
    }
    let denom = (na * nb).sqrt();
    if denom <= 1e-12 {
        0.0
    } else {
        (dot / denom).clamp(-1.0, 1.0) as f32
    }
}

#[inline]
pub fn normalize_256(mut v: [f32; 256]) -> [f32; 256] {
    let n = l2_norm(&v);
    if n > 1e-12 {
        for x in &mut v {
            *x /= n;
        }
    }
    v
}

#[inline]
fn sq_l2_dist(a: &[f32; 256], b: &[f32; 256]) -> f32 {
    let mut acc = 0.0f64;
    for i in 0..256 {
        let d = a[i] as f64 - b[i] as f64;
        acc += d * d;
    }
    acc as f32
}

/// Deterministic K-Means++ seeding (`D^2`-weighted sampling with `SplitMix64`).
fn kmeans_pp_init(samples: &[(u64, [f32; 256])], k: usize, seed: u64) -> Vec<[f32; 256]> {
    let n = samples.len();
    let mut rng = SplitMix64::new(seed ^ 0x51A7_BEEF_CAFE_1234);
    let mut centroids = Vec::with_capacity(k);
    let first = (rng.next_u64() as usize) % n;
    centroids.push(samples[first].1);

    let mut min_dist_sq = vec![f32::INFINITY; n];
    for _ in 1..k {
        let last_c = centroids.last().unwrap();
        let mut total_d2 = 0.0f64;
        for (i, (_, x)) in samples.iter().enumerate() {
            let d2 = sq_l2_dist(x, last_c);
            if d2 < min_dist_sq[i] {
                min_dist_sq[i] = d2;
            }
            total_d2 += min_dist_sq[i] as f64;
        }
        if total_d2 <= 1e-12 {
            // Remaining points coincide with existing centroids; pick next distinct index.
            let next_idx = centroids.len() % n;
            centroids.push(samples[next_idx].1);
            continue;
        }
        let target = rng.next_f64() * total_d2;
        let mut cum = 0.0f64;
        let mut chosen = n - 1;
        for (i, &d2) in min_dist_sq.iter().enumerate() {
            cum += d2 as f64;
            if cum >= target {
                chosen = i;
                break;
            }
        }
        centroids.push(samples[chosen].1);
    }
    centroids
}

fn recompute_centroids(
    samples: &[(u64, [f32; 256])],
    assignments: &[usize],
    prev: &[[f32; 256]],
) -> Vec<[f32; 256]> {
    let k = prev.len();
    let mut sums = vec![[0.0f64; 256]; k];
    let mut counts = vec![0usize; k];
    for (i, &c) in assignments.iter().enumerate() {
        counts[c] += 1;
        for d in 0..256 {
            sums[c][d] += samples[i].1[d] as f64;
        }
    }
    let mut out = prev.to_vec();
    for c in 0..k {
        if counts[c] > 0 {
            let inv = 1.0 / counts[c] as f64;
            for d in 0..256 {
                out[c][d] = (sums[c][d] * inv) as f32;
            }
        }
    }
    out
}

pub(crate) fn kmeans_pp_cpu_raw(
    samples: &[(u64, [f32; 256])],
    k: usize,
    max_iters: usize,
    seed: u64,
) -> (Vec<[f32; 256]>, Vec<usize>) {
    let mut centroids = kmeans_pp_init(samples, k, seed);
    let mut assignments = vec![0usize; samples.len()];

    for _ in 0..max_iters {
        let mut changed = false;
        for (i, (_, x)) in samples.iter().enumerate() {
            let mut best_c = 0usize;
            let mut best_d = f32::INFINITY;
            for (c, mu) in centroids.iter().enumerate() {
                let d = sq_l2_dist(x, mu);
                if d < best_d {
                    best_d = d;
                    best_c = c;
                }
            }
            if assignments[i] != best_c {
                assignments[i] = best_c;
                changed = true;
            }
        }
        centroids = recompute_centroids(samples, &assignments, &centroids);
        if !changed {
            break;
        }
    }
    (centroids, assignments)
}

pub(crate) fn kmeans_pp_gpu_raw(
    env: &CudaEnv,
    samples: &[(u64, [f32; 256])],
    k: usize,
    max_iters: usize,
    seed: u64,
) -> Result<(Vec<[f32; 256]>, Vec<usize>)> {
    let n = samples.len();
    let func = env.load_kernel(
        "thrive_kmeans_assign",
        KMEANS_ASSIGN_CUDA_SRC,
        "thrive_kmeans_assign",
    )?;

    let mut host_samples = Vec::with_capacity(n * 256);
    for (_, x) in samples {
        host_samples.extend_from_slice(x);
    }
    let dev_samples = env
        .stream
        .clone_htod(&host_samples)
        .context("upload K-Means++ samples to GPU")?;
    let mut dev_assign = env.alloc_u32(n)?;
    let mut dev_min_d2 = env.alloc_f32(n)?;

    let mut centroids = kmeans_pp_init(samples, k, seed);
    let mut assignments = vec![0usize; n];
    let mut host_centroids = vec![0.0f32; k * 256];

    let cfg = LaunchConfig::for_num_elems(n as u32);
    let n_i32 = n as i32;
    let k_i32 = k as i32;

    for _ in 0..max_iters {
        for (c, mu) in centroids.iter().enumerate() {
            host_centroids[c * 256..(c + 1) * 256].copy_from_slice(mu);
        }
        let dev_centroids = env
            .stream
            .clone_htod(&host_centroids)
            .context("upload centroids to GPU")?;

        {
            let (sp, _gs) = dev_samples.device_ptr(&env.stream);
            let (cp, _gc) = dev_centroids.device_ptr(&env.stream);
            let (ap, _ga) = dev_assign.device_ptr_mut(&env.stream);
            let (dp, _gd) = dev_min_d2.device_ptr_mut(&env.stream);
            unsafe {
                env.stream
                    .launch_builder(&func)
                    .arg(&sp)
                    .arg(&cp)
                    .arg(&ap)
                    .arg(&dp)
                    .arg(&n_i32)
                    .arg(&k_i32)
                    .launch(cfg)
                    .map_err(|e| anyhow!("thrive_kmeans_assign launch failed: {e:?}"))?;
            }
        }
        let assign_u32 = env
            .stream
            .clone_dtoh(&dev_assign)
            .context("download K-Means++ assignments")?;

        let mut changed = false;
        for (i, &c_u32) in assign_u32.iter().enumerate() {
            let c = c_u32 as usize;
            if assignments[i] != c {
                assignments[i] = c;
                changed = true;
            }
        }
        centroids = recompute_centroids(samples, &assignments, &centroids);
        if !changed {
            break;
        }
    }

    Ok((centroids, assignments))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_cluster_sample(base_idx: usize, rng: &mut SplitMix64, noise: f32) -> [f32; 256] {
        let mut out = [0.0f32; 256];
        for i in 0..32 {
            out[base_idx * 32 + i] = 1.0;
        }
        for v in &mut out {
            *v += rng.next_normal_f32() * noise;
        }
        normalize_256(out)
    }

    #[test]
    fn play_organ_calibration_lifecycle_and_bdnf_split() {
        let mut store = PlayOrganStore::new();
        let mut rng = SplitMix64::new(0x1111_2222);

        // 1. Calibration progression: Believed -> Applicable -> Consolidated -> Invalidated
        let c = make_cluster_sample(0, &mut rng, 0.02);
        let id = store.register_organ(None, c, 0.05, vec![1], None, 10.0);
        assert_eq!(store.get(id).unwrap().calibration, CalibrationState::Believed);
        assert!(store.get(id).unwrap().is_unnamed());

        // Reach Applicable (3+ episodes, conf >= 0.60)
        store.record_evidence(id, 2, true, Some(true), false).unwrap();
        let st = store.record_evidence(id, 3, true, Some(true), false).unwrap();
        assert_eq!(st, CalibrationState::Applicable);

        // Reach Consolidated (8+ episodes, conf >= 0.85, CREB1 pass_rate >= 0.95)
        for ep in 4..=9u64 {
            store.record_evidence(id, ep, true, Some(true), false).unwrap();
        }
        assert_eq!(store.get(id).unwrap().calibration, CalibrationState::Consolidated);

        // Contradictions invalidate the organ
        store.record_evidence(id, 99, false, Some(false), false).unwrap();
        let st_inv = store.record_evidence(id, 100, false, Some(false), false).unwrap();
        assert_eq!(st_inv, CalibrationState::Invalidated);
        assert!(!store.get(id).unwrap().is_active());

        // 2. NTRK2/BDNF over-dispersed split into 2 daughter organs (parent superseded, never deleted)
        let mut sample_map = HashMap::new();
        let mut ep_ids = Vec::new();
        for i in 0..8u64 {
            let v = if i < 4 {
                make_cluster_sample(1, &mut rng, 0.02)
            } else {
                make_cluster_sample(4, &mut rng, 0.02)
            };
            sample_map.insert(1000 + i, v);
            ep_ids.push(1000 + i);
        }
        let wide_id = store.register_organ(
            Some("mixed_tactical".to_string()),
            [0.0; 256],
            0.95, // exceeds DEFAULT_BDNF_SPLIT_THRESHOLD (~0.309)
            ep_ids,
            None,
            20.0,
        );
        let splits = store.split_overdispersed_organs(&sample_map, None, 30.0, 42);
        assert_eq!(splits.len(), 1);
        let (parent, d1, d2) = splits[0];
        assert_eq!(parent, wide_id);
        assert_eq!(store.get(parent).unwrap().tx_superseded, Some(30.0));
        assert_eq!(store.get(d1).unwrap().parent_organ_id, Some(parent));
        assert_eq!(store.get(d2).unwrap().parent_organ_id, Some(parent));
        assert!(store.get(d1).unwrap().variance < 0.15);
        assert!(store.get(d2).unwrap().variance < 0.15);
    }

    #[test]
    fn kmeans_pp_gpu_matches_cpu_reference() {
        let env = CudaEnv::new_required(0).expect("CUDA RTX 3060 required");
        let mut rng = SplitMix64::new(0xABCD_EF01);
        let mut samples = Vec::new();
        for cluster in 0..4usize {
            for j in 0..16usize {
                let id = (cluster * 16 + j) as u64 + 1;
                samples.push((id, make_cluster_sample(cluster, &mut rng, 0.04)));
            }
        }

        let (cpu_c, cpu_a) = kmeans_pp_cpu_raw(&samples, 4, 20, 777);
        let (gpu_c, gpu_a) = kmeans_pp_gpu_raw(&env, &samples, 4, 20, 777).expect("GPU kmeans++");
        assert_eq!(cpu_a, gpu_a, "GPU K-Means++ assignments must match CPU reference identically");
        let mut max_err = 0.0f32;
        for (cc, gc) in cpu_c.iter().zip(gpu_c.iter()) {
            for d in 0..256 {
                max_err = max_err.max((cc[d] - gc[d]).abs());
            }
        }
        assert!(max_err < 1e-6, "centroid max diff={max_err}");

        let mut store = PlayOrganStore::new();
        let organ_ids = store
            .cluster_kmeans_pp_gpu(&env, &samples, 4, 20, 777, 100.0)
            .expect("store GPU clustering");
        assert_eq!(organ_ids.len(), 4);
        for oid in &organ_ids {
            assert_eq!(store.get(*oid).unwrap().support_episode_ids.len(), 16);
        }
        println!(
            "[thrive-memory::organs] GPU vs CPU K-Means++ (N=64, K=4, d=256): exact match, max_centroid_err={max_err:.2e}"
        );
    }

    #[test]
    fn gollwitzer_intention_cosine_078_threshold_and_supersede() {
        let mut store = IntentionStore::new();
        let mut cue = [0.0f32; 256];
        for i in 0..64 {
            cue[i] = 1.0;
        }
        let cue = normalize_256(cue);

        let route = [0.25f32; 64];
        let id1 = store.compile_intention(
            cue,
            ProxyChannelId::BoostOrbit,
            ActionMode::BoostDetour,
            route,
            10.0,
        );

        // Close context (cos ~ 0.90 >= 0.78) must match!
        let mut near = cue;
        for i in 64..96 {
            near[i] = 0.08;
        }
        let near = normalize_256(near);
        let hits = store.match_active(&near, 2);
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].0.id, id1);
        assert!(hits[0].1 >= INTENTION_COSINE_THRESHOLD);

        // Orthogonal context (cos = 0.0 < 0.78) must NOT match!
        let mut far = [0.0f32; 256];
        for i in 128..192 {
            far[i] = 1.0;
        }
        let far = normalize_256(far);
        assert!(store.match_active(&far, 2).is_empty());

        // Re-compiling overlapping cue supersedes old record bitemporally (never deletes)
        let id2 = store.compile_intention(
            cue,
            ProxyChannelId::BoostOrbit,
            ActionMode::BoostDetour,
            route,
            25.0,
        );
        assert_ne!(id1, id2);
        assert_eq!(store.len(), 2, "supersede-never-delete must keep historical record");
        assert_eq!(store.get(id1).unwrap().tx_superseded, Some(25.0));
        assert_eq!(store.get(id2).unwrap().verified_recoveries, 2);
        assert_eq!(store.active_intentions().len(), 1);
    }
}
