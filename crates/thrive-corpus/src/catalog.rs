//! Automatic, zero-pickle discovery, deduplication, `KS-6` quarantine enforcement, and metadata
//! catalog for all 24 distinct clean trained bots in `/home/yes/mech`.
//!
//! Never executes Python or `pickle`, never trusts broken `agent.py` wrappers, and auto-detects
//! swapped `POLICY.lt` / `SHARED_HEAD.lt` files purely from raw ZIP central directory metadata.

use crate::model::{ActivationKind, CorpusModel};
use crate::obs::LegacyObsKind;
use crate::security::{
    CorpusError, audit_archive_security, count_directory_data_blobs, directory_tensor_len,
    read_zip_directory, read_zip_entries_filtered,
};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};

/// Skill tier taxonomy from `research/02-mech-bot-corpus-audit.md`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum BotTier {
    /// Bronze–Diamond / early ladder (`goodmodel`, `tromso 2v2`, `MechV7`).
    Tier1Early = 1,
    /// Champ–GC / mid ladder (`NewestMecvha`, `Albert`, `Tromso FR`, `georgi 109`, `MechV2 2v2`, `hehee`, `yoggie`, `MechV10`).
    Tier2Mid = 2,
    /// GC3–Low SSL / fast 30 Hz & rich obs (`Pluto V1 1s`, `Wolvot`, `Mechanoid-LATEST`, `Mechanoid POSSIBLY latest`, `Kairo++`, `Kairon-FR`, `Nyx`, `NyxContinuos`, `kumoritungtugrlbot`, `kuro latest`).
    Tier3FastRich = 3,
    /// High SSL apex (`147081285000 glaze 2s`, `Requiem V6 kx`, `NyxContinuos/test`).
    Tier4Apex = 4,
}

impl BotTier {
    pub const fn label(self) -> &'static str {
        match self {
            Self::Tier1Early => "tier-1-early",
            Self::Tier2Mid => "tier-2-mid",
            Self::Tier3FastRich => "tier-3-fast-rich",
            Self::Tier4Apex => "tier-4-apex",
        }
    }
}

/// On-disk weight archive layout for a discovered clean corpus bot.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum BotWeightsSource {
    SplitPair {
        shared_head: PathBuf,
        policy: PathBuf,
    },
    CombinedSingle {
        model: PathBuf,
    },
}

/// Complete verified specification of a clean deduplicated bot in the `/home/yes/mech` corpus.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CorpusBotSpec {
    pub id: String,
    pub display_name: String,
    pub relative_dir: String,
    pub aliases: Vec<String>,
    pub source: BotWeightsSource,
    pub shared_sha256: String,
    pub policy_sha256: String,
    pub obs_dim: usize,
    pub obs_kind: LegacyObsKind,
    pub head_out_dim: usize,
    pub is_attention: bool,
    pub is_continuous: bool,
    pub default_activation: ActivationKind,
    pub activation_verified: bool,
    pub cadence_hz: u32,
    pub tick_skip_120hz: u32,
    pub preferred_team_size: usize,
    pub tier: BotTier,
}

impl CorpusBotSpec {
    /// Load this clean bot into memory with its default activation, re-verifying `KS-6` security.
    pub fn load(&self) -> Result<CorpusModel, CorpusError> {
        self.load_with_activation(self.default_activation)
    }

    /// Load this clean bot into memory with an explicit activation override.
    pub fn load_with_activation(
        &self,
        activation: ActivationKind,
    ) -> Result<CorpusModel, CorpusError> {
        match &self.source {
            BotWeightsSource::SplitPair {
                shared_head,
                policy,
            } => CorpusModel::load_split(shared_head, policy, activation),
            BotWeightsSource::CombinedSingle { model } => {
                CorpusModel::load_combined(model, activation)
            }
        }
    }
}

/// Record of a quarantined malicious archive caught by `KS-6`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct QuarantinedEntry {
    pub path: PathBuf,
    pub sha256: String,
    pub threats: Vec<String>,
    pub reason: String,
    pub pickle_executed: bool,
}

/// Complete result of scanning a corpus root directory (e.g. `/home/yes/mech`).
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct CorpusDiscovery {
    pub root: PathBuf,
    pub clean_bots: Vec<CorpusBotSpec>,
    pub quarantined: Vec<QuarantinedEntry>,
    pub duplicates_skipped: Vec<(String, String)>,
    pub warnings: Vec<String>,
}

impl CorpusDiscovery {
    pub fn find_by_id(&self, id: &str) -> Option<&CorpusBotSpec> {
        let needle = id.to_ascii_lowercase();
        self.clean_bots.iter().find(|b| {
            b.id.eq_ignore_ascii_case(&needle)
                || b.display_name.eq_ignore_ascii_case(&needle)
                || b.relative_dir.eq_ignore_ascii_case(&needle)
                || b.aliases.iter().any(|a| a.eq_ignore_ascii_case(&needle))
        })
    }

    pub fn bots_in_tier(&self, tier: BotTier) -> Vec<&CorpusBotSpec> {
        self.clean_bots.iter().filter(|b| b.tier == tier).collect()
    }

    pub fn tier3_and_tier4(&self) -> Vec<&CorpusBotSpec> {
        self.clean_bots
            .iter()
            .filter(|b| matches!(b.tier, BotTier::Tier3FastRich | BotTier::Tier4Apex))
            .collect()
    }
}

struct KnownBotMeta {
    canonical_dir: &'static str,
    id: &'static str,
    activation: ActivationKind,
    activation_verified: bool,
    tick_skip_120hz: u32,
    preferred_team_size: usize,
    tier: BotTier,
    priority: u8,
}

/// Curated provenance metadata from `research/02-mech-bot-corpus-audit.md` (used ONLY for tier,
/// cadence, preferred alias priority, and initial activation guess — never overrides raw tensor shapes!).
const KNOWN_CORPUS_META: &[KnownBotMeta] = &[
    KnownBotMeta {
        canonical_dir: "NyxContinuos/test",
        id: "nyxcontinuos-test",
        activation: ActivationKind::ReLU,
        activation_verified: true,
        tick_skip_120hz: 8,
        preferred_team_size: 2,
        tier: BotTier::Tier4Apex,
        priority: 100,
    },
    KnownBotMeta {
        canonical_dir: "147081285000 glaze 2s",
        id: "glaze-2s-147b",
        activation: ActivationKind::ReLU,
        activation_verified: false,
        tick_skip_120hz: 8,
        preferred_team_size: 2,
        tier: BotTier::Tier4Apex,
        priority: 100,
    },
    KnownBotMeta {
        canonical_dir: "Requiem V6 kx",
        id: "requiem-v6-kx",
        activation: ActivationKind::ReLU,
        activation_verified: false,
        tick_skip_120hz: 8,
        preferred_team_size: 2,
        tier: BotTier::Tier4Apex,
        priority: 100,
    },
    KnownBotMeta {
        canonical_dir: "Kairo++",
        id: "kairo-pp",
        activation: ActivationKind::ReLU,
        activation_verified: false,
        tick_skip_120hz: 6,
        preferred_team_size: 2,
        tier: BotTier::Tier3FastRich,
        priority: 100,
    },
    KnownBotMeta {
        canonical_dir: "Mechanoid-LATEST",
        id: "mechanoid-latest",
        activation: ActivationKind::LEAKY_DEFAULT,
        activation_verified: true,
        tick_skip_120hz: 6,
        preferred_team_size: 2,
        tier: BotTier::Tier3FastRich,
        priority: 100,
    },
    KnownBotMeta {
        canonical_dir: "NewestMecvha",
        id: "newest-mecvha",
        activation: ActivationKind::LEAKY_DEFAULT,
        activation_verified: false,
        tick_skip_120hz: 6,
        preferred_team_size: 2,
        tier: BotTier::Tier2Mid,
        priority: 100,
    },
    KnownBotMeta {
        canonical_dir: "Mechanoid-LATEST/goodmodel",
        id: "mechanoid-goodmodel",
        activation: ActivationKind::LEAKY_DEFAULT,
        activation_verified: false,
        tick_skip_120hz: 6,
        preferred_team_size: 2,
        tier: BotTier::Tier1Early,
        priority: 100,
    },
    KnownBotMeta {
        canonical_dir: "Mechanoid POSSIBLY latest",
        id: "mechanoid-possibly-latest",
        activation: ActivationKind::LEAKY_DEFAULT,
        activation_verified: true,
        tick_skip_120hz: 6,
        preferred_team_size: 2,
        tier: BotTier::Tier3FastRich,
        priority: 100,
    },
    KnownBotMeta {
        canonical_dir: "Nyx",
        id: "nyx-399",
        activation: ActivationKind::LEAKY_DEFAULT,
        activation_verified: false,
        tick_skip_120hz: 8,
        preferred_team_size: 2,
        tier: BotTier::Tier3FastRich,
        priority: 100,
    },
    KnownBotMeta {
        canonical_dir: "NyxContinuos",
        id: "nyxcontinuos-405",
        activation: ActivationKind::LEAKY_DEFAULT,
        activation_verified: false,
        tick_skip_120hz: 8,
        preferred_team_size: 2,
        tier: BotTier::Tier3FastRich,
        priority: 100,
    },
    KnownBotMeta {
        canonical_dir: "Kairon-FR",
        id: "kairon-fr",
        activation: ActivationKind::ReLU,
        activation_verified: false,
        tick_skip_120hz: 8,
        preferred_team_size: 2,
        tier: BotTier::Tier3FastRich,
        priority: 100,
    },
    KnownBotMeta {
        canonical_dir: "Pluto V1 1s",
        id: "pluto-v1-1s",
        activation: ActivationKind::ReLU,
        activation_verified: false,
        tick_skip_120hz: 4,
        preferred_team_size: 1,
        tier: BotTier::Tier3FastRich,
        priority: 100,
    },
    KnownBotMeta {
        canonical_dir: "Wolvot",
        id: "wolvot-31",
        activation: ActivationKind::ReLU,
        activation_verified: false,
        tick_skip_120hz: 4,
        preferred_team_size: 1,
        tier: BotTier::Tier3FastRich,
        priority: 100,
    },
    KnownBotMeta {
        canonical_dir: "Albert",
        id: "albert",
        activation: ActivationKind::ReLU,
        activation_verified: true,
        tick_skip_120hz: 8,
        preferred_team_size: 1,
        tier: BotTier::Tier2Mid,
        priority: 100,
    },
    KnownBotMeta {
        canonical_dir: "georgi 109",
        id: "georgi-109",
        activation: ActivationKind::ReLU,
        activation_verified: false,
        tick_skip_120hz: 8,
        preferred_team_size: 1,
        tier: BotTier::Tier2Mid,
        priority: 100,
    },
    KnownBotMeta {
        canonical_dir: "Tromso FR",
        id: "tromso-fr",
        activation: ActivationKind::ReLU,
        activation_verified: false,
        tick_skip_120hz: 8,
        preferred_team_size: 1,
        tier: BotTier::Tier2Mid,
        priority: 100,
    },
    KnownBotMeta {
        canonical_dir: "MechModels/MechV10",
        id: "mech-v10",
        activation: ActivationKind::ReLU,
        activation_verified: false,
        tick_skip_120hz: 8,
        preferred_team_size: 1,
        tier: BotTier::Tier2Mid,
        priority: 100,
    },
    KnownBotMeta {
        canonical_dir: "kumoritungtugrlbot",
        id: "kumori-2v2",
        activation: ActivationKind::LEAKY_DEFAULT,
        activation_verified: true,
        tick_skip_120hz: 8,
        preferred_team_size: 2,
        tier: BotTier::Tier3FastRich,
        priority: 100,
    },
    KnownBotMeta {
        canonical_dir: "kuro latest",
        id: "kuro-latest",
        activation: ActivationKind::ReLU,
        activation_verified: false,
        tick_skip_120hz: 8,
        preferred_team_size: 2,
        tier: BotTier::Tier3FastRich,
        priority: 100,
    },
    KnownBotMeta {
        canonical_dir: "MechModels/MechV7",
        id: "mech-v7",
        activation: ActivationKind::ReLU,
        activation_verified: false,
        tick_skip_120hz: 8,
        preferred_team_size: 2,
        tier: BotTier::Tier1Early,
        priority: 100,
    },
    KnownBotMeta {
        canonical_dir: "hehee",
        id: "hehee",
        activation: ActivationKind::ReLU,
        activation_verified: true,
        tick_skip_120hz: 6,
        preferred_team_size: 2,
        tier: BotTier::Tier2Mid,
        priority: 100,
    },
    KnownBotMeta {
        canonical_dir: "MechModels/MechV2 2v2",
        id: "mech-v2-2v2",
        activation: ActivationKind::ReLU,
        activation_verified: false,
        tick_skip_120hz: 8,
        preferred_team_size: 2,
        tier: BotTier::Tier2Mid,
        priority: 100,
    },
    KnownBotMeta {
        canonical_dir: "yoggie",
        id: "yoggie",
        activation: ActivationKind::ReLU,
        activation_verified: false,
        tick_skip_120hz: 8,
        preferred_team_size: 2,
        tier: BotTier::Tier2Mid,
        priority: 100,
    },
    KnownBotMeta {
        canonical_dir: "tromso 2v2",
        id: "tromso-2v2",
        activation: ActivationKind::ReLU,
        activation_verified: false,
        tick_skip_120hz: 8,
        preferred_team_size: 2,
        tier: BotTier::Tier1Early,
        priority: 100,
    },
];

fn lookup_known_meta(rel_dir: &str) -> Option<&'static KnownBotMeta> {
    KNOWN_CORPUS_META
        .iter()
        .find(|m| m.canonical_dir.eq_ignore_ascii_case(rel_dir))
}

fn slugify(s: &str) -> String {
    let mut out = String::new();
    let mut prev_dash = false;
    for ch in s.chars() {
        if ch.is_ascii_alphanumeric() {
            out.push(ch.to_ascii_lowercase());
            prev_dash = false;
        } else if !prev_dash && !out.is_empty() {
            out.push('-');
            prev_dash = true;
        }
    }
    while out.ends_with('-') {
        out.pop();
    }
    if out.is_empty() {
        "bot".to_string()
    } else {
        out
    }
}

fn should_skip_dir(name: &str) -> bool {
    matches!(
        name,
        "thrive" | ".git" | "target" | "__pycache__" | ".licenses" | ".claude" | "util" | "CppOBS"
    )
}

fn collect_candidate_dirs(root: &Path, dir: &Path, depth: usize, out: &mut Vec<PathBuf>) {
    out.push(dir.to_path_buf());
    if depth >= 3 {
        return;
    }
    let Ok(rd) = fs::read_dir(dir) else {
        return;
    };
    let mut children: Vec<PathBuf> = rd
        .filter_map(|e| e.ok())
        .map(|e| e.path())
        .filter(|p| p.is_dir())
        .collect();
    children.sort();
    for child in children {
        let Some(name) = child.file_name().and_then(|n| n.to_str()) else {
            continue;
        };
        if should_skip_dir(name) {
            continue;
        }
        collect_candidate_dirs(root, &child, depth + 1, out);
    }
}

fn find_file_ci(dir: &Path, candidates: &[&str]) -> Option<PathBuf> {
    for c in candidates {
        let p = dir.join(c);
        if p.is_file() {
            return Some(p);
        }
    }
    None
}

fn detect_attention_from_pkl(path: &Path) -> bool {
    let Ok(pkls) = read_zip_entries_filtered(path, |n| n.ends_with("data.pkl")) else {
        return false;
    };
    pkls.values().any(|bytes| {
        let txt = String::from_utf8_lossy(bytes);
        txt.contains("queryPreprocess")
            && txt.contains("refinementBlocks")
            && txt.contains("thinkBlocks")
    })
}

fn candidate_priority(rel_dir: &str) -> u8 {
    if let Some(meta) = lookup_known_meta(rel_dir) {
        return meta.priority;
    }
    if rel_dir == "." || rel_dir.is_empty() {
        return 1;
    }
    50
}

/// Discover, audit, deduplicate, and quarantine all bot checkpoints under `root` (e.g. `/home/yes/mech`).
///
/// - Enforces `KS-6`: computes SHA-256 and statically scans `data.pkl` on EVERY discovered archive
///   without ever executing Python or `pickle`.
/// - Quarantines `/home/yes/mech/RequV7/POLICY.lt` (and any matching hash or threat signature).
/// - Auto-unswaps inverted `(POLICY.lt, SHARED_HEAD.lt)` root files and deduplicates all aliases.
pub fn discover_corpus(root: &Path) -> Result<CorpusDiscovery, CorpusError> {
    let mut discovery = CorpusDiscovery {
        root: root.to_path_buf(),
        ..Default::default()
    };

    let mut dirs = Vec::new();
    collect_candidate_dirs(root, root, 0, &mut dirs);

    // Keyed by canonical `(shared_sha256, policy_sha256)` for SHA-256 deduplication
    let mut dedup: HashMap<(String, String), (u8, CorpusBotSpec)> = HashMap::new();

    for dir in dirs {
        let rel_dir = dir
            .strip_prefix(root)
            .ok()
            .map(|p| p.to_string_lossy().replace('\\', "/"))
            .unwrap_or_default();
        let rel_label = if rel_dir.is_empty() {
            ".".to_string()
        } else {
            rel_dir.clone()
        };

        // Detect SplitPair (`SHARED_HEAD.lt`+`POLICY.lt` OR `archive1.pt`+`archive2.pt`) or CombinedSingle (`*_policy.pt`)
        let split_pair = find_file_ci(&dir, &["SHARED_HEAD.lt", "SHARED_HEAD.LT"])
            .and_then(|sh| {
                find_file_ci(&dir, &["POLICY.lt", "POLICY.LT"]).map(|po| (sh, po))
            })
            .or_else(|| {
                find_file_ci(&dir, &["archive2.pt"]).and_then(|a2| {
                    find_file_ci(&dir, &["archive1.pt"]).map(|a1| (a2, a1))
                })
            });

        if let Some((path_a, path_b)) = split_pair {
            let audit_a = audit_archive_security(&path_a)?;
            let audit_b = audit_archive_security(&path_b)?;

            let mut any_quarantined = false;
            for audit in [&audit_a, &audit_b] {
                if !audit.is_clean() {
                    any_quarantined = true;
                    discovery.quarantined.push(QuarantinedEntry {
                        path: audit.path.clone(),
                        sha256: audit.sha256.clone(),
                        threats: audit.threats.clone(),
                        reason: audit.blocklist_reason.clone().unwrap_or_else(|| {
                            "static pickle byte threat scanner flagged malicious signature(s)".into()
                        }),
                        pickle_executed: false,
                    });
                }
            }
            if any_quarantined {
                continue;
            }

            let Ok(dir_a) = read_zip_directory(&path_a) else {
                discovery
                    .warnings
                    .push(format!("skipping unreadable zip '{}'", path_a.display()));
                continue;
            };
            let Ok(dir_b) = read_zip_directory(&path_b) else {
                discovery
                    .warnings
                    .push(format!("skipping unreadable zip '{}'", path_b.display()));
                continue;
            };

            let blobs_a = count_directory_data_blobs(&dir_a);
            let blobs_b = count_directory_data_blobs(&dir_b);
            let a_is_attn = detect_attention_from_pkl(&path_a);
            let b_is_attn = detect_attention_from_pkl(&path_b);

            let a_looks_policy = !a_is_attn && blobs_a >= 6 && (blobs_a - 2) % 4 == 0;
            let b_looks_shared = b_is_attn || (blobs_b >= 4 && blobs_b % 4 == 0);
            let swapped = a_looks_policy && b_looks_shared;

            let (sh_path, po_path, sh_sha, po_sha, sh_dir, po_dir, po_blobs, is_attn) = if swapped {
                (
                    path_b,
                    path_a,
                    audit_b.sha256,
                    audit_a.sha256,
                    dir_b,
                    dir_a,
                    blobs_a,
                    b_is_attn,
                )
            } else {
                (
                    path_a,
                    path_b,
                    audit_a.sha256,
                    audit_b.sha256,
                    dir_a,
                    dir_b,
                    blobs_b,
                    a_is_attn,
                )
            };

            let Some(w0_len) = directory_tensor_len(&sh_dir, 0) else {
                continue;
            };
            let Some(b0_len) = directory_tensor_len(&sh_dir, 1) else {
                continue;
            };
            if b0_len == 0 || w0_len % b0_len != 0 {
                continue;
            }
            let obs_dim = w0_len / b0_len;
            let Some(obs_kind) = LegacyObsKind::from_obs_dim(obs_dim) else {
                discovery.warnings.push(format!(
                    "skipping '{}': unsupported obs_dim={obs_dim}",
                    rel_label
                ));
                continue;
            };
            let head_out_dim = po_blobs
                .checked_sub(1)
                .and_then(|last| directory_tensor_len(&po_dir, last))
                .unwrap_or(90);

            register_clean_candidate(
                &mut dedup,
                &mut discovery.duplicates_skipped,
                &rel_label,
                BotWeightsSource::SplitPair {
                    shared_head: sh_path,
                    policy: po_path,
                },
                sh_sha,
                po_sha,
                obs_dim,
                obs_kind,
                head_out_dim,
                is_attn,
            );
            continue;
        }

        // Case C: Standalone single `.pt` policy (e.g. `hehee/hehee_policy.pt`)
        if let Ok(rd) = fs::read_dir(&dir) {
            let mut single_pts: Vec<PathBuf> = rd
                .filter_map(|e| e.ok())
                .map(|e| e.path())
                .filter(|p| {
                    p.is_file()
                        && p.extension()
                            .and_then(|e| e.to_str())
                            .map(|e| e.eq_ignore_ascii_case("pt"))
                            .unwrap_or(false)
                })
                .collect();
            single_pts.sort();
            for pt in single_pts {
                let audit = audit_archive_security(&pt)?;
                if !audit.is_clean() {
                    discovery.quarantined.push(QuarantinedEntry {
                        path: audit.path,
                        sha256: audit.sha256,
                        threats: audit.threats,
                        reason: audit.blocklist_reason.unwrap_or_else(|| {
                            "static pickle byte threat scanner flagged malicious signature(s)".into()
                        }),
                        pickle_executed: false,
                    });
                    continue;
                }
                let Ok(zdir) = read_zip_directory(&pt) else {
                    continue;
                };
                let n_blobs = count_directory_data_blobs(&zdir);
                if n_blobs < 6 || (n_blobs - 2) % 4 != 0 {
                    continue;
                }
                let Some(w0_len) = directory_tensor_len(&zdir, 0) else {
                    continue;
                };
                let Some(b0_len) = directory_tensor_len(&zdir, 1) else {
                    continue;
                };
                if b0_len == 0 || w0_len % b0_len != 0 {
                    continue;
                }
                let obs_dim = w0_len / b0_len;
                let Some(obs_kind) = LegacyObsKind::from_obs_dim(obs_dim) else {
                    continue;
                };
                let head_out_dim = directory_tensor_len(&zdir, n_blobs - 1).unwrap_or(90);

                register_clean_candidate(
                    &mut dedup,
                    &mut discovery.duplicates_skipped,
                    &rel_label,
                    BotWeightsSource::CombinedSingle { model: pt },
                    audit.sha256.clone(),
                    audit.sha256,
                    obs_dim,
                    obs_kind,
                    head_out_dim,
                    false,
                );
            }
        }
    }

    let mut clean_bots: Vec<CorpusBotSpec> = dedup.into_values().map(|(_, spec)| spec).collect();
    // Deterministic ordering: Tier4Apex -> Tier1Early, then display_name
    clean_bots.sort_by(|a, b| {
        b.tier
            .cmp(&a.tier)
            .then_with(|| a.display_name.to_ascii_lowercase().cmp(&b.display_name.to_ascii_lowercase()))
    });
    discovery.clean_bots = clean_bots;
    Ok(discovery)
}

#[allow(clippy::too_many_arguments)]
fn register_clean_candidate(
    dedup: &mut HashMap<(String, String), (u8, CorpusBotSpec)>,
    duplicates_skipped: &mut Vec<(String, String)>,
    rel_label: &str,
    source: BotWeightsSource,
    shared_sha256: String,
    policy_sha256: String,
    obs_dim: usize,
    obs_kind: LegacyObsKind,
    head_out_dim: usize,
    is_attention: bool,
) {
    let key = (shared_sha256.clone(), policy_sha256.clone());
    let prio = candidate_priority(rel_label);
    let known = lookup_known_meta(rel_label);

    let tick_skip = known.map(|m| m.tick_skip_120hz).unwrap_or(8);
    let spec = CorpusBotSpec {
        id: known.map(|m| m.id.to_string()).unwrap_or_else(|| slugify(rel_label)),
        display_name: rel_label.to_string(),
        relative_dir: rel_label.to_string(),
        aliases: Vec::new(),
        source,
        shared_sha256,
        policy_sha256,
        obs_dim,
        obs_kind,
        head_out_dim,
        is_attention,
        is_continuous: head_out_dim != crate::actions::NUM_LOOKUP_ACTIONS,
        default_activation: known
            .map(|m| m.activation)
            .unwrap_or(if is_attention {
                ActivationKind::ReLU
            } else {
                ActivationKind::ReLU
            }),
        activation_verified: known.map(|m| m.activation_verified).unwrap_or(false),
        cadence_hz: (120 / tick_skip.max(1)).max(1),
        tick_skip_120hz: tick_skip,
        preferred_team_size: known
            .map(|m| m.preferred_team_size)
            .unwrap_or(if obs_dim == 109 { 1 } else { 2 }),
        tier: known.map(|m| m.tier).unwrap_or(BotTier::Tier2Mid),
    };

    if let Some((existing_prio, existing_spec)) = dedup.get_mut(&key) {
        if prio > *existing_prio {
            let old_name = existing_spec.display_name.clone();
            let mut merged_aliases = existing_spec.aliases.clone();
            merged_aliases.push(old_name.clone());
            duplicates_skipped.push((old_name, spec.display_name.clone()));
            let mut replacement = spec;
            replacement.aliases = merged_aliases;
            *existing_prio = prio;
            *existing_spec = replacement;
        } else {
            existing_spec.aliases.push(rel_label.to_string());
            duplicates_skipped.push((rel_label.to_string(), existing_spec.display_name.clone()));
        }
    } else {
        dedup.insert(key, (prio, spec));
    }
}

/// Canonical identifier for the pickle-stripped raw-`f32` `RequV7` `#1` 2v2 apex boss.
pub const REQUV7_APEX_ID: &str = "requv7-apex";

/// Load `/home/yes/mech/RequV7` (`29.94M` params, `167-dim` 2v2 `AdvancedObs`, `15 Hz`) via the
/// clean-room zero-pickle raw-`f32` sanitizer (`CorpusModel::load_sanitized_raw_f32_split`).
///
/// - **Zero security relaxation:** `KS-6` still unconditionally blocks `RequV7/POLICY.lt` in
///   `audit_archive_security()`, `discover_corpus()`, and `CorpusModel::load_split()`.
/// - **Zero pickle execution:** `data.pkl` is never opened into tensor loading; only raw finite
///   IEEE-754 `f32` weight blobs (`SHARED_HEAD/data/0..15`, `POLICY/data/0..17`) are decoded.
pub fn load_requv7_sanitized_apex(
    corpus_root: &Path,
    activation: ActivationKind,
) -> Result<CorpusModel, CorpusError> {
    let dir = corpus_root.join("RequV7");
    let shared = dir.join("SHARED_HEAD.lt");
    let policy = dir.join("POLICY.lt");
    CorpusModel::load_sanitized_raw_f32_split(&shared, &policy, activation)
}
