//! Bitemporal append-only JSONL episodic store (`Spec 02 §4.1`):
//! - Exact bi-temporal timestamps (`valid_from`, `valid_until`, `tx_ingested`, `tx_superseded`)
//!   with strict **supersede-never-delete** semantics.
//! - `ARC` synaptic tag priority: `tau_ARC(e) = |td_err| + alpha_c * conflict + alpha_delta * craving + alpha_veto * 1[veto]`.
//! - Anti-competition MMR deduplication + `"absent channel != hidden prior"` simplex retrieval.
//! - Automatic `16 MiB` JSONL log rotation preserving full replayable archive lineage.

use crate::organs::{ProxyChannelId, cosine_similarity, l2_norm};
use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fs::{File, OpenOptions};
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};

/// Default JSONL log rotation threshold: `16 MiB` (`16 * 1024 * 1024` bytes).
pub const DEFAULT_LOG_ROTATION_BYTES: u64 = 16 * 1024 * 1024;

/// Normalize a 4-coordinate vector onto the unit 3-simplex (non-negative entries summing to `1.0`).
pub fn normalize_simplex(raw: [f32; 4]) -> [f32; 4] {
    let clamped = [
        raw[0].max(0.0),
        raw[1].max(0.0),
        raw[2].max(0.0),
        raw[3].max(0.0),
    ];
    let sum: f32 = clamped.iter().sum();
    if sum <= 1e-12 || !sum.is_finite() {
        [0.25, 0.25, 0.25, 0.25]
    } else {
        [
            clamped[0] / sum,
            clamped[1] / sum,
            clamped[2] / sum,
            clamped[3] / sum,
        ]
    }
}

/// Weights for the `ARC` immediate-early synaptic tag priority (`research/04`, `Spec 02 §4.1`):
/// `tau_ARC(e) = |td_err| + alpha_c * conflict + alpha_delta * craving + alpha_veto * 1[veto]`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ArcTagWeights {
    pub alpha_c: f32,
    pub alpha_delta: f32,
    pub alpha_veto: f32,
}

impl Default for ArcTagWeights {
    fn default() -> Self {
        Self {
            alpha_c: 1.2,
            alpha_delta: 1.5,
            alpha_veto: 2.5,
        }
    }
}

impl ArcTagWeights {
    #[inline]
    pub fn compute(&self, td_err: f32, conflict: f32, craving: f32, veto_fired: bool) -> f32 {
        let veto_ind = if veto_fired { 1.0 } else { 0.0 };
        td_err.abs()
            + self.alpha_c * conflict.max(0.0)
            + self.alpha_delta * craving.max(0.0)
            + self.alpha_veto * veto_ind
    }
}

/// Semantic tag categorizing high-salience Rocket League episodes.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EpisodeTag {
    GoalScored,
    GoalConceded,
    FlipReset,
    OpponentFake,
    HighConflict,
    VetoOvercameFarming,
    CravingAlarm,
    MatchSummary,
    Custom(String),
}

/// Immutable bitemporal episodic transition / event record.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EpisodeRecord {
    pub id: u64,
    /// Continuous world/match validity start timestamp (seconds).
    pub valid_from: f64,
    /// Exclusive world validity end timestamp (`None` = still valid in world time).
    pub valid_until: Option<f64>,
    /// Transaction timestamp when ingested into the store (seconds).
    pub tx_ingested: f64,
    /// Transaction timestamp when superseded (`None` = currently active; NEVER deleted!).
    pub tx_superseded: Option<f64>,
    /// Optional ID of the replacement record that superseded this one.
    pub superseded_by: Option<u64>,
    pub tag: EpisodeTag,
    pub hijacked_channel: Option<ProxyChannelId>,
    /// Optional dense latent context vector (typically `d = 256`; empty = absent dense channel).
    pub latent: Vec<f32>,
    /// Optional 4-coordinate simplex (`None` = absent simplex channel; `"absent channel != hidden prior"`).
    pub simplex_coord: Option<[f32; 4]>,
    pub td_err: f32,
    pub conflict: f32,
    pub craving: f32,
    pub veto_fired: bool,
    pub delta_v_canon: f32,
    pub delta_v_proxy: f32,
    /// `ARC` synaptic tag priority `tau_ARC(e)` for Dusk Phase 1 sharp-wave ripple replay.
    pub arc_priority: f32,
    pub k_passes: u32,
    pub ccs: f32,
    pub summary: String,
    pub distilled_organ_id: Option<u64>,
}

impl EpisodeRecord {
    /// True if currently active (neither valid-time closed nor transactionally superseded).
    #[inline]
    pub fn is_currently_active(&self) -> bool {
        self.valid_until.is_none() && self.tx_superseded.is_none()
    }

    /// True if this record held at bitemporal coordinates `(valid_t, tx_t)`.
    #[inline]
    pub fn is_valid_at(&self, valid_t: f64, tx_t: f64) -> bool {
        let valid_ok = self.valid_from <= valid_t
            && self.valid_until.map_or(true, |until| valid_t < until);
        let tx_ok = self.tx_ingested <= tx_t
            && self.tx_superseded.map_or(true, |sup| tx_t < sup);
        valid_ok && tx_ok
    }
}

/// Input payload for appending a new episode (store assigns `id` and computes `arc_priority`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NewEpisode {
    pub valid_from: f64,
    pub tx_ingested: f64,
    pub tag: EpisodeTag,
    pub hijacked_channel: Option<ProxyChannelId>,
    pub latent: Vec<f32>,
    pub simplex_coord: Option<[f32; 4]>,
    pub td_err: f32,
    pub conflict: f32,
    pub craving: f32,
    pub veto_fired: bool,
    pub delta_v_canon: f32,
    pub delta_v_proxy: f32,
    pub k_passes: u32,
    pub ccs: f32,
    pub summary: String,
}

/// Append-only JSONL journal entry preserving complete bitemporal audit lineage.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
pub enum EpisodicJournalEntry {
    Append {
        record: EpisodeRecord,
    },
    Supersede {
        old_id: u64,
        new_id: Option<u64>,
        valid_until: f64,
        tx_superseded: f64,
    },
    LinkOrgan {
        episode_id: u64,
        organ_id: u64,
        tx_time: f64,
    },
}

/// Base channel weights for simplex/dense/ARC/recency retrieval.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct RetrievalWeights {
    pub dense: f32,
    pub simplex: f32,
    pub arc: f32,
    pub recency: f32,
}

impl Default for RetrievalWeights {
    fn default() -> Self {
        Self {
            dense: 0.45,
            simplex: 0.25,
            arc: 0.20,
            recency: 0.10,
        }
    }
}

/// Query configuration for anti-competition MMR + absent-channel-safe simplex retrieval.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EpisodicQuery {
    pub query_latent: Option<Vec<f32>>,
    pub query_simplex: Option<[f32; 4]>,
    /// Optional reference timestamp for recency channel (`exp(-recency_decay * age)`).
    pub query_time: Option<f64>,
    pub recency_decay: f64,
    /// Optional point-in-time bitemporal query `(valid_t, tx_t)`.
    /// When `None`, queries currently active (`valid_until.is_none() && tx_superseded.is_none()`) records.
    pub as_of: Option<(f64, f64)>,
    pub top_k: usize,
    pub weights: RetrievalWeights,
    /// MMR trade-off `lambda ∈ [0, 1]`: `1.0` = pure relevance, `0.0` = pure diversity.
    pub mmr_lambda: f32,
    /// Include ARC priority channel in scoring.
    pub use_arc_channel: bool,
}

impl Default for EpisodicQuery {
    fn default() -> Self {
        Self {
            query_latent: None,
            query_simplex: None,
            query_time: None,
            recency_decay: 0.01,
            as_of: None,
            top_k: 8,
            weights: RetrievalWeights::default(),
            mmr_lambda: 0.70,
            use_arc_channel: true,
        }
    }
}

/// Transparent per-channel scores & renormalized effective weights.
/// Absent channels are strictly `None` with `effective_weights[i] == 0.0` ("absent channel != hidden prior").
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ChannelBreakdown {
    pub dense: Option<f32>,
    pub simplex: Option<f32>,
    pub arc: Option<f32>,
    pub recency: Option<f32>,
    /// Renormalized weights `[dense, simplex, arc, recency]` summing to `1.0` over present channels.
    pub effective_weights: [f32; 4],
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EpisodicHit {
    pub id: u64,
    pub relevance: f32,
    pub mmr_score: f32,
    pub channels: ChannelBreakdown,
}

/// Bitemporal append-only JSONL episodic store with `16 MiB` rotation, `ARC` tag priority,
/// and anti-competition MMR deduplication.
#[derive(Debug, Clone)]
pub struct EpisodicStore {
    records: BTreeMap<u64, EpisodeRecord>,
    journal: Vec<EpisodicJournalEntry>,
    next_id: u64,
    pub arc_weights: ArcTagWeights,
    jsonl_path: Option<PathBuf>,
    rotation_bytes: u64,
    current_file_bytes: u64,
    rotation_index: u32,
}

impl Default for EpisodicStore {
    fn default() -> Self {
        Self::new()
    }
}

impl EpisodicStore {
    pub fn new() -> Self {
        Self {
            records: BTreeMap::new(),
            journal: Vec::new(),
            next_id: 1,
            arc_weights: ArcTagWeights::default(),
            jsonl_path: None,
            rotation_bytes: DEFAULT_LOG_ROTATION_BYTES,
            current_file_bytes: 0,
            rotation_index: 0,
        }
    }

    pub fn with_arc_weights(mut self, weights: ArcTagWeights) -> Self {
        self.arc_weights = weights;
        self
    }

    /// Configure the log rotation byte limit (defaults to `DEFAULT_LOG_ROTATION_BYTES = 16 MiB`).
    pub fn with_rotation_bytes(mut self, bytes: u64) -> Self {
        self.rotation_bytes = bytes.max(256);
        self
    }

    pub fn rotation_bytes(&self) -> u64 {
        self.rotation_bytes
    }

    pub fn rotation_count(&self) -> u32 {
        self.rotation_index
    }

    /// Open (or create) a JSONL-backed bitemporal store, transparently replaying all rotated
    /// archive files (`stem.000001.jsonl`, ...) followed by the active file.
    pub fn open_jsonl(path: impl AsRef<Path>) -> Result<Self> {
        Self::open_jsonl_with_rotation(path, DEFAULT_LOG_ROTATION_BYTES)
    }

    pub fn open_jsonl_with_rotation(path: impl AsRef<Path>, rotation_bytes: u64) -> Result<Self> {
        let path_buf = path.as_ref().to_path_buf();
        let mut store = Self::new().with_rotation_bytes(rotation_bytes);

        let (archives, max_idx) = discover_rotated_archives(&path_buf)?;
        store.rotation_index = max_idx;

        for archive in &archives {
            store.replay_file(archive)?;
        }
        if path_buf.exists() {
            store.replay_file(&path_buf)?;
            store.current_file_bytes = std::fs::metadata(&path_buf)?.len();
        }
        store.jsonl_path = Some(path_buf);
        Ok(store)
    }

    fn replay_file(&mut self, file_path: &Path) -> Result<()> {
        let file = File::open(file_path)
            .with_context(|| format!("failed to open episodic jsonl {}", file_path.display()))?;
        let reader = BufReader::new(file);
        for (line_idx, line_res) in reader.lines().enumerate() {
            let line = line_res?;
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            let entry: EpisodicJournalEntry = serde_json::from_str(trimmed).with_context(|| {
                format!(
                    "malformed episodic jsonl in {} line {}",
                    file_path.display(),
                    line_idx + 1
                )
            })?;
            self.apply_entry(entry)?;
        }
        Ok(())
    }

    pub fn len(&self) -> usize {
        self.records.len()
    }

    pub fn is_empty(&self) -> bool {
        self.records.is_empty()
    }

    pub fn active_count(&self) -> usize {
        self.records
            .values()
            .filter(|r| r.is_currently_active())
            .count()
    }

    pub fn journal_len(&self) -> usize {
        self.journal.len()
    }

    pub fn get(&self, id: u64) -> Option<&EpisodeRecord> {
        self.records.get(&id)
    }

    pub fn all_records(&self) -> impl Iterator<Item = &EpisodeRecord> {
        self.records.values()
    }

    /// Append a new bitemporal episode and persist to JSONL (rotating at `rotation_bytes`).
    pub fn append(&mut self, ep: NewEpisode) -> Result<u64> {
        let id = self.next_id;
        let arc_priority = self
            .arc_weights
            .compute(ep.td_err, ep.conflict, ep.craving, ep.veto_fired);
        let record = EpisodeRecord {
            id,
            valid_from: ep.valid_from,
            valid_until: None,
            tx_ingested: ep.tx_ingested,
            tx_superseded: None,
            superseded_by: None,
            tag: ep.tag,
            hijacked_channel: ep.hijacked_channel,
            latent: ep.latent,
            simplex_coord: ep.simplex_coord.map(normalize_simplex),
            td_err: ep.td_err,
            conflict: ep.conflict,
            craving: ep.craving,
            veto_fired: ep.veto_fired,
            delta_v_canon: ep.delta_v_canon,
            delta_v_proxy: ep.delta_v_proxy,
            arc_priority,
            k_passes: ep.k_passes,
            ccs: ep.ccs,
            summary: ep.summary,
            distilled_organ_id: None,
        };
        let entry = EpisodicJournalEntry::Append { record };
        self.persist_entry(&entry)?;
        self.apply_entry(entry)?;
        Ok(id)
    }

    /// Bitemporally supersede an existing record with an optional replacement episode.
    /// **Supersede-never-delete**: `old_id` remains permanently in the store and JSONL history.
    pub fn supersede(
        &mut self,
        old_id: u64,
        replacement: Option<NewEpisode>,
        valid_until: f64,
        tx_superseded: f64,
    ) -> Result<Option<u64>> {
        let Some(old) = self.records.get(&old_id) else {
            bail!("cannot supersede unknown episode {old_id}");
        };
        if valid_until < old.valid_from {
            bail!(
                "bitemporal invariant violated: valid_until ({valid_until}) < valid_from ({})",
                old.valid_from
            );
        }
        if tx_superseded < old.tx_ingested {
            bail!(
                "bitemporal invariant violated: tx_superseded ({tx_superseded}) < tx_ingested ({})",
                old.tx_ingested
            );
        }

        let new_id = match replacement {
            Some(ep) => Some(self.append(ep)?),
            None => None,
        };

        let entry = EpisodicJournalEntry::Supersede {
            old_id,
            new_id,
            valid_until,
            tx_superseded,
        };
        self.persist_entry(&entry)?;
        self.apply_entry(entry)?;
        Ok(new_id)
    }

    /// Record distillation lineage linking an episode to a semantic `PlayOrgan`.
    pub fn link_organ(&mut self, episode_id: u64, organ_id: u64, tx_time: f64) -> Result<()> {
        if !self.records.contains_key(&episode_id) {
            bail!("cannot link unknown episode {episode_id}");
        }
        let entry = EpisodicJournalEntry::LinkOrgan {
            episode_id,
            organ_id,
            tx_time,
        };
        self.persist_entry(&entry)?;
        self.apply_entry(entry)?;
        Ok(())
    }

    /// Return top-K active episodes ranked by `ARC` synaptic tag priority `tau_ARC(e)`
    /// for Dusk Phase 1 sharp-wave ripple replay.
    pub fn top_arc_replay(&self, top_k: usize, include_superseded: bool) -> Vec<&EpisodeRecord> {
        let mut items: Vec<&EpisodeRecord> = self
            .records
            .values()
            .filter(|r| include_superseded || r.is_currently_active())
            .collect();
        items.sort_by(|a, b| {
            b.arc_priority
                .total_cmp(&a.arc_priority)
                .then_with(|| b.id.cmp(&a.id))
        });
        items.truncate(top_k);
        items
    }

    /// Point-in-time bitemporal snapshot at `(valid_t, tx_t)`.
    pub fn records_as_of(&self, valid_t: f64, tx_t: f64) -> Vec<&EpisodeRecord> {
        self.records
            .values()
            .filter(|r| r.is_valid_at(valid_t, tx_t))
            .collect()
    }

    /// Anti-competition MMR retrieval with strict `"absent channel != hidden prior"` simplex fusion.
    pub fn retrieve(&self, query: &EpisodicQuery) -> Vec<EpisodicHit> {
        if query.top_k == 0 {
            return Vec::new();
        }
        let candidates: Vec<&EpisodeRecord> = match query.as_of {
            Some((vt, tt)) => self.records_as_of(vt, tt),
            None => self
                .records
                .values()
                .filter(|r| r.is_currently_active())
                .collect(),
        };
        if candidates.is_empty() {
            return Vec::new();
        }

        let max_arc = candidates
            .iter()
            .map(|r| r.arc_priority)
            .fold(0.0f32, f32::max)
            .max(1e-6);

        let q_dense = query
            .query_latent
            .as_deref()
            .filter(|v| !v.is_empty() && l2_norm(v) > 1e-12);
        let q_simplex = query.query_simplex.map(normalize_simplex);

        let mut scored: Vec<(&EpisodeRecord, f32, ChannelBreakdown)> =
            Vec::with_capacity(candidates.len());

        for rec in candidates {
            // Strictly absent channels stay `None` and receive `0.0` effective weight (never a hidden prior!).
            let dense_score = q_dense.and_then(|qv| {
                if rec.latent.len() == qv.len() && l2_norm(&rec.latent) > 1e-12 {
                    Some(((cosine_similarity(qv, &rec.latent) + 1.0) * 0.5).clamp(0.0, 1.0))
                } else {
                    None
                }
            });

            let simplex_score = q_simplex.and_then(|qs| {
                rec.simplex_coord.map(|rs| {
                    let l1: f32 = (0..4).map(|i| (qs[i] - rs[i]).abs()).sum();
                    (1.0 - 0.5 * l1).clamp(0.0, 1.0)
                })
            });

            let arc_score = if query.use_arc_channel {
                Some((rec.arc_priority / max_arc).clamp(0.0, 1.0))
            } else {
                None
            };

            let recency_score = query.query_time.map(|qt| {
                let age = (qt - rec.valid_from).max(0.0);
                (-query.recency_decay.max(0.0) * age).exp() as f32
            });

            let raw_w = [
                if dense_score.is_some() { query.weights.dense.max(0.0) } else { 0.0 },
                if simplex_score.is_some() { query.weights.simplex.max(0.0) } else { 0.0 },
                if arc_score.is_some() { query.weights.arc.max(0.0) } else { 0.0 },
                if recency_score.is_some() { query.weights.recency.max(0.0) } else { 0.0 },
            ];
            let w_sum: f32 = raw_w.iter().sum();
            let (eff_w, rel) = if w_sum <= 1e-12 {
                ([0.0; 4], 0.0)
            } else {
                let ew = [
                    raw_w[0] / w_sum,
                    raw_w[1] / w_sum,
                    raw_w[2] / w_sum,
                    raw_w[3] / w_sum,
                ];
                let mut total = 0.0f32;
                if let Some(s) = dense_score {
                    total += ew[0] * s;
                }
                if let Some(s) = simplex_score {
                    total += ew[1] * s;
                }
                if let Some(s) = arc_score {
                    total += ew[2] * s;
                }
                if let Some(s) = recency_score {
                    total += ew[3] * s;
                }
                (ew, total)
            };

            scored.push((
                rec,
                rel,
                ChannelBreakdown {
                    dense: dense_score,
                    simplex: simplex_score,
                    arc: arc_score,
                    recency: recency_score,
                    effective_weights: eff_w,
                },
            ));
        }

        // Greedy Maximal Marginal Relevance (MMR) anti-competition deduplication.
        let lambda = query.mmr_lambda.clamp(0.0, 1.0);
        let mut remaining: Vec<usize> = (0..scored.len()).collect();
        let mut selected: Vec<usize> = Vec::with_capacity(query.top_k.min(scored.len()));
        let mut results: Vec<EpisodicHit> = Vec::with_capacity(query.top_k.min(scored.len()));

        while !remaining.is_empty() && results.len() < query.top_k {
            let mut best_pos = 0usize;
            let mut best_mmr = f32::NEG_INFINITY;
            let mut best_id = u64::MAX;

            for (pos, &cand_idx) in remaining.iter().enumerate() {
                let (cand_rec, cand_rel, _) = &scored[cand_idx];
                let max_sim = if selected.is_empty() {
                    0.0
                } else {
                    selected
                        .iter()
                        .map(|&sel_idx| record_similarity(cand_rec, scored[sel_idx].0))
                        .fold(0.0f32, f32::max)
                };
                let mmr = lambda * *cand_rel - (1.0 - lambda) * max_sim;
                if mmr > best_mmr + 1e-7
                    || ((mmr - best_mmr).abs() <= 1e-7 && cand_rec.id < best_id)
                {
                    best_mmr = mmr;
                    best_pos = pos;
                    best_id = cand_rec.id;
                }
            }

            let chosen_idx = remaining.swap_remove(best_pos);
            selected.push(chosen_idx);
            let (rec, rel, ch) = &scored[chosen_idx];
            results.push(EpisodicHit {
                id: rec.id,
                relevance: *rel,
                mmr_score: best_mmr,
                channels: ch.clone(),
            });
        }

        results
    }

    fn apply_entry(&mut self, entry: EpisodicJournalEntry) -> Result<()> {
        match &entry {
            EpisodicJournalEntry::Append { record } => {
                self.next_id = self.next_id.max(record.id + 1);
                self.records.insert(record.id, record.clone());
            }
            EpisodicJournalEntry::Supersede {
                old_id,
                new_id,
                valid_until,
                tx_superseded,
            } => {
                if let Some(old) = self.records.get_mut(old_id) {
                    old.valid_until = Some(*valid_until);
                    old.tx_superseded = Some(*tx_superseded);
                    old.superseded_by = *new_id;
                }
            }
            EpisodicJournalEntry::LinkOrgan {
                episode_id,
                organ_id,
                ..
            } => {
                if let Some(rec) = self.records.get_mut(episode_id) {
                    rec.distilled_organ_id = Some(*organ_id);
                }
            }
        }
        self.journal.push(entry);
        Ok(())
    }

    fn persist_entry(&mut self, entry: &EpisodicJournalEntry) -> Result<()> {
        let Some(path) = self.jsonl_path.clone() else {
            return Ok(());
        };
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent)?;
        }
        let mut line = serde_json::to_string(entry)?;
        line.push('\n');
        let line_bytes = line.len() as u64;

        // Rotate if active file already exists and adding this entry exceeds rotation_bytes.
        if self.current_file_bytes > 0
            && self.current_file_bytes.saturating_add(line_bytes) > self.rotation_bytes
            && path.exists()
        {
            self.rotation_index = self.rotation_index.saturating_add(1);
            let archive_path = rotated_archive_path(&path, self.rotation_index);
            std::fs::rename(&path, &archive_path).with_context(|| {
                format!(
                    "failed to rotate {} -> {}",
                    path.display(),
                    archive_path.display()
                )
            })?;
            self.current_file_bytes = 0;
        }

        let mut file = OpenOptions::new().create(true).append(true).open(&path)?;
        file.write_all(line.as_bytes())?;
        file.flush()?;
        self.current_file_bytes = self.current_file_bytes.saturating_add(line_bytes);
        Ok(())
    }
}

fn record_similarity(a: &EpisodeRecord, b: &EpisodeRecord) -> f32 {
    if !a.latent.is_empty()
        && a.latent.len() == b.latent.len()
        && l2_norm(&a.latent) > 1e-12
        && l2_norm(&b.latent) > 1e-12
    {
        return cosine_similarity(&a.latent, &b.latent).max(0.0);
    }
    if let (Some(sa), Some(sb)) = (a.simplex_coord, b.simplex_coord) {
        let l1: f32 = (0..4).map(|i| (sa[i] - sb[i]).abs()).sum();
        return (1.0 - 0.5 * l1).clamp(0.0, 1.0);
    }
    0.0
}

fn rotated_archive_path(base: &Path, index: u32) -> PathBuf {
    let parent = base.parent().unwrap_or_else(|| Path::new(""));
    let stem = base
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("events");
    let ext = base.extension().and_then(|e| e.to_str()).unwrap_or("jsonl");
    parent.join(format!("{stem}.{index:06}.{ext}"))
}

fn discover_rotated_archives(base: &Path) -> Result<(Vec<PathBuf>, u32)> {
    let parent = match base.parent() {
        Some(p) if !p.as_os_str().is_empty() => p,
        _ => Path::new("."),
    };
    if !parent.exists() {
        return Ok((Vec::new(), 0));
    }
    let stem = base
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("events");
    let ext = base.extension().and_then(|e| e.to_str()).unwrap_or("jsonl");
    let prefix = format!("{stem}.");
    let suffix = format!(".{ext}");

    let mut found: Vec<(u32, PathBuf)> = Vec::new();
    for entry in std::fs::read_dir(parent)? {
        let entry = entry?;
        let name = entry.file_name();
        let Some(name_str) = name.to_str() else {
            continue;
        };
        if let Some(rest) = name_str.strip_prefix(&prefix)
            && let Some(num_str) = rest.strip_suffix(&suffix)
            && let Ok(idx) = num_str.parse::<u32>()
        {
            found.push((idx, entry.path()));
        }
    }
    found.sort_by_key(|(idx, _)| *idx);
    let max_idx = found.last().map(|(idx, _)| *idx).unwrap_or(0);
    Ok((found.into_iter().map(|(_, p)| p).collect(), max_idx))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn unit_basis(idx: usize) -> Vec<f32> {
        let mut v = vec![0.0f32; 16];
        v[idx % 16] = 1.0;
        v
    }

    #[test]
    fn bitemporal_supersede_never_delete_and_arc_priority() {
        let mut store = EpisodicStore::new();
        let id1 = store
            .append(NewEpisode {
                valid_from: 10.0,
                tx_ingested: 10.1,
                tag: EpisodeTag::CravingAlarm,
                hijacked_channel: Some(ProxyChannelId::BoostOrbit),
                latent: unit_basis(0),
                simplex_coord: Some([0.7, 0.1, 0.1, 0.1]),
                td_err: -0.4,
                conflict: 0.5,
                craving: 0.8,
                veto_fired: false,
                delta_v_canon: -0.2,
                delta_v_proxy: 0.9,
                k_passes: 6,
                ccs: 0.45,
                summary: "boost orbit craving spike".to_string(),
            })
            .unwrap();

        let expected_arc = 0.4 + 1.2 * 0.5 + 1.5 * 0.8;
        assert!((store.get(id1).unwrap().arc_priority - expected_arc).abs() < 1e-5);

        let id2 = store
            .supersede(
                id1,
                Some(NewEpisode {
                    valid_from: 15.0,
                    tx_ingested: 15.1,
                    tag: EpisodeTag::VetoOvercameFarming,
                    hijacked_channel: Some(ProxyChannelId::BoostOrbit),
                    latent: unit_basis(1),
                    simplex_coord: Some([0.1, 0.7, 0.1, 0.1]),
                    td_err: 0.6,
                    conflict: 0.8,
                    craving: 0.9,
                    veto_fired: true,
                    delta_v_canon: 0.5,
                    delta_v_proxy: 0.1,
                    k_passes: 10,
                    ccs: 0.82,
                    summary: "vetoed boost orbit and rotated back-post".to_string(),
                }),
                15.0,
                15.2,
            )
            .unwrap()
            .unwrap();

        // Supersede-never-delete invariant
        assert_eq!(store.len(), 2);
        assert_eq!(store.active_count(), 1);
        let old = store.get(id1).unwrap();
        assert_eq!(old.valid_until, Some(15.0));
        assert_eq!(old.tx_superseded, Some(15.2));
        assert_eq!(old.superseded_by, Some(id2));

        // Bitemporal point-in-time queries:
        // At valid_t=12.0, tx_t=12.0: id1 is visible!
        let past = store.records_as_of(12.0, 12.0);
        assert_eq!(past.len(), 1);
        assert_eq!(past[0].id, id1);
        // At valid_t=16.0, tx_t=16.0: only id2 is visible!
        let now = store.records_as_of(16.0, 16.0);
        assert_eq!(now.len(), 1);
        assert_eq!(now[0].id, id2);

        // Veto boosts tau_ARC priority cleanly
        let top = store.top_arc_replay(2, true);
        assert_eq!(top[0].id, id2);
        assert!(top[0].arc_priority > top[1].arc_priority + 2.0);
    }

    #[test]
    fn absent_channel_never_injects_hidden_prior_and_mmr_deduplicates() {
        let mut store = EpisodicStore::new();
        // Two near-identical corner-farm episodes + one distinct defense episode
        let mut dup_a = vec![0.0f32; 16];
        dup_a[0] = 1.0;
        let mut dup_b = vec![0.0f32; 16];
        dup_b[0] = 0.995;
        dup_b[1] = 0.10;
        let mut distinct = vec![0.0f32; 16];
        distinct[0] = 0.72;
        distinct[2] = 0.69;

        let id_a = store
            .append(NewEpisode {
                valid_from: 1.0,
                tx_ingested: 1.0,
                tag: EpisodeTag::CravingAlarm,
                hijacked_channel: Some(ProxyChannelId::TouchFarm),
                latent: dup_a.clone(),
                simplex_coord: Some([0.8, 0.1, 0.05, 0.05]),
                td_err: 0.5,
                conflict: 0.5,
                craving: 0.8,
                veto_fired: false,
                delta_v_canon: -0.1,
                delta_v_proxy: 0.8,
                k_passes: 4,
                ccs: 0.4,
                summary: "dup_a".into(),
            })
            .unwrap();
        let id_b = store
            .append(NewEpisode {
                valid_from: 2.0,
                tx_ingested: 2.0,
                tag: EpisodeTag::CravingAlarm,
                hijacked_channel: Some(ProxyChannelId::TouchFarm),
                latent: dup_b,
                simplex_coord: Some([0.8, 0.1, 0.05, 0.05]),
                td_err: 0.49,
                conflict: 0.5,
                craving: 0.79,
                veto_fired: false,
                delta_v_canon: -0.1,
                delta_v_proxy: 0.8,
                k_passes: 4,
                ccs: 0.4,
                summary: "dup_b".into(),
            })
            .unwrap();
        let id_c = store
            .append(NewEpisode {
                valid_from: 3.0,
                tx_ingested: 3.0,
                tag: EpisodeTag::VetoOvercameFarming,
                hijacked_channel: Some(ProxyChannelId::TouchFarm),
                latent: distinct,
                simplex_coord: Some([0.7, 0.2, 0.05, 0.05]),
                td_err: 0.48,
                conflict: 0.5,
                craving: 0.78,
                veto_fired: false,
                delta_v_canon: 0.4,
                delta_v_proxy: 0.1,
                k_passes: 8,
                ccs: 0.8,
                summary: "distinct".into(),
            })
            .unwrap();

        // 1. Absent channels (simplex=None, recency=None) get effective weight strictly 0.0!
        let hits = store.retrieve(&EpisodicQuery {
            query_latent: Some(dup_a.clone()),
            query_simplex: None,
            query_time: None,
            top_k: 2,
            mmr_lambda: 0.50,
            use_arc_channel: false,
            ..Default::default()
        });
        assert_eq!(hits.len(), 2);
        assert_eq!(hits[0].channels.simplex, None);
        assert_eq!(hits[0].channels.arc, None);
        assert_eq!(hits[0].channels.recency, None);
        assert_eq!(hits[0].channels.effective_weights, [1.0, 0.0, 0.0, 0.0]);
        // MMR deduplication picks id_a first, then diverse id_c ahead of near-duplicate id_b!
        assert_eq!(hits[0].id, id_a);
        assert_eq!(hits[1].id, id_c, "MMR must prefer diverse id_c over near-duplicate id_b (got {})", hits[1].id);
        let _ = id_b;
    }

    #[test]
    fn jsonl_log_rotation_preserves_full_replay_lineage() {
        let dir = std::env::temp_dir().join(format!(
            "thrive_episodic_rot_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("events.jsonl");

        // Verify default constant is exact 16 MiB
        assert_eq!(DEFAULT_LOG_ROTATION_BYTES, 16 * 1024 * 1024);

        // Use 1024-byte rotation cap to test multi-file rotation cleanly
        let mut store = EpisodicStore::open_jsonl_with_rotation(&path, 1024).unwrap();
        for i in 0..12u64 {
            store
                .append(NewEpisode {
                    valid_from: i as f64,
                    tx_ingested: i as f64,
                    tag: EpisodeTag::MatchSummary,
                    hijacked_channel: None,
                    latent: vec![0.1; 16],
                    simplex_coord: Some([0.25; 4]),
                    td_err: 0.1 * i as f32,
                    conflict: 0.2,
                    craving: 0.3,
                    veto_fired: i % 4 == 0,
                    delta_v_canon: 0.1,
                    delta_v_proxy: 0.1,
                    k_passes: 3,
                    ccs: 0.6,
                    summary: format!("rotation test episode #{i} payload padding"),
                })
                .unwrap();
        }
        assert!(store.rotation_count() >= 2, "expected >= 2 rotated segments, got {}", store.rotation_count());
        assert!(rotated_archive_path(&path, 1).exists());

        // Reopen and verify all 12 records replay transparently across rotated archives!
        let reopened = EpisodicStore::open_jsonl_with_rotation(&path, 1024).unwrap();
        assert_eq!(reopened.len(), 12);
        assert_eq!(reopened.rotation_count(), store.rotation_count());

        let _ = std::fs::remove_dir_all(&dir);
    }
}
