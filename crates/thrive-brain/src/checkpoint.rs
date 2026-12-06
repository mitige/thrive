//! Compact BF16 checkpointing (`~12.41 MiB` per mind), continuous SHA-256 weight lineage
//! tracking (`S0 -> S5`, never resetting weights between stages), and `< 1.5 GiB` disk budget ring.

use anyhow::{Context, Result, bail, ensure};
use half::bf16;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::fs;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use thrive_cuda::CudaEnv;
use thrive_kernels::KernelBank;

use crate::params::{BrainLayout, BrainParams};

pub const CHECKPOINT_MAGIC: &[u8; 8] = b"THRVB001";
/// Hard rolling checkpoint directory disk cap (`1.5 GiB` per user requirement).
pub const MAX_CHECKPOINT_DISK_BYTES: u64 = 1536 * 1024 * 1024;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LineageMetadata {
    pub mind_id: usize,
    pub stage: String,
    pub total_events: u64,
    pub total_updates: u64,
    pub weights_sha256: String,
    pub parent_sha256: Option<String>,
    pub lineage_chain: Vec<String>,
    pub total_params: usize,
    pub note: String,
}

impl LineageMetadata {
    pub fn root(mind_id: usize, stage: impl Into<String>, weights_sha256: String, total_params: usize) -> Self {
        Self {
            mind_id,
            stage: stage.into(),
            total_events: 0,
            total_updates: 0,
            lineage_chain: vec![weights_sha256.clone()],
            weights_sha256,
            parent_sha256: None,
            total_params,
            note: String::new(),
        }
    }

    /// Advance lineage strictly from an existing parent (enforcing continuous `S0 -> S5` chain!).
    pub fn child(
        &self,
        new_stage: impl Into<String>,
        new_weights_sha256: String,
        total_events: u64,
        total_updates: u64,
        note: impl Into<String>,
    ) -> Self {
        let mut chain = self.lineage_chain.clone();
        if chain.last().map(|s| s.as_str()) != Some(new_weights_sha256.as_str()) {
            chain.push(new_weights_sha256.clone());
        }
        Self {
            mind_id: self.mind_id,
            stage: new_stage.into(),
            total_events,
            total_updates,
            parent_sha256: Some(self.weights_sha256.clone()),
            weights_sha256: new_weights_sha256,
            lineage_chain: chain,
            total_params: self.total_params,
            note: note.into(),
        }
    }
}

/// Save GPU `BrainParams` to a compact BF16 binary checkpoint (`~12.41 MiB`) with verified SHA-256.
pub fn save_bf16_checkpoint(
    env: &CudaEnv,
    params: &BrainParams,
    meta: &LineageMetadata,
    path: &Path,
) -> Result<(u64, String)> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    let host_bf16 = params.download_bf16(env)?;
    ensure!(
        host_bf16.len() == params.layout.total_params,
        "checkpoint bf16 len mismatch"
    );

    let mut hasher = Sha256::new();
    let mut raw_bytes = Vec::with_capacity(host_bf16.len() * 2);
    for &w in &host_bf16 {
        let le = w.to_bits().to_le_bytes();
        hasher.update(le);
        raw_bytes.extend_from_slice(&le);
    }
    let sha_hex = hex::encode(hasher.finalize());

    let mut final_meta = meta.clone();
    final_meta.weights_sha256 = sha_hex.clone();
    final_meta.total_params = params.layout.total_params;
    if final_meta.lineage_chain.last().map(|s| s.as_str()) != Some(sha_hex.as_str()) {
        final_meta.lineage_chain.push(sha_hex.clone());
    }

    let meta_json = serde_json::to_vec(&final_meta)?;
    let meta_len = meta_json.len() as u32;

    let tmp_path = path.with_extension("tmp");
    {
        let mut f = fs::File::create(&tmp_path)
            .with_context(|| format!("failed to create {}", tmp_path.display()))?;
        f.write_all(CHECKPOINT_MAGIC)?;
        f.write_all(&meta_len.to_le_bytes())?;
        f.write_all(&meta_json)?;
        f.write_all(&raw_bytes)?;
        f.sync_all()?;
    }
    fs::rename(&tmp_path, path)?;
    let size_bytes = fs::metadata(path)?.len();
    Ok((size_bytes, sha_hex))
}

/// Load a BF16 binary checkpoint directly onto GPU, verifying SHA-256 integrity.
pub fn load_bf16_checkpoint(
    env: &CudaEnv,
    kernels: &KernelBank,
    path: &Path,
) -> Result<(BrainParams, LineageMetadata)> {
    let mut f = fs::File::open(path).with_context(|| format!("failed to open {}", path.display()))?;
    let mut magic = [0u8; 8];
    f.read_exact(&mut magic)?;
    if &magic != CHECKPOINT_MAGIC {
        bail!("invalid checkpoint magic in {}", path.display());
    }
    let mut len_buf = [0u8; 4];
    f.read_exact(&mut len_buf)?;
    let meta_len = u32::from_le_bytes(len_buf) as usize;
    let mut meta_bytes = vec![0u8; meta_len];
    f.read_exact(&mut meta_bytes)?;
    let meta: LineageMetadata = serde_json::from_slice(&meta_bytes)?;

    let layout = BrainLayout::build();
    ensure!(
        meta.total_params == layout.total_params,
        "checkpoint param count {} != BrainLayout {}",
        meta.total_params,
        layout.total_params
    );

    let mut raw_bytes = vec![0u8; layout.total_params * 2];
    f.read_exact(&mut raw_bytes)?;

    let mut hasher = Sha256::new();
    hasher.update(&raw_bytes);
    let actual_sha = hex::encode(hasher.finalize());
    ensure!(
        actual_sha == meta.weights_sha256,
        "checkpoint SHA-256 mismatch: expected {}, got {}",
        meta.weights_sha256,
        actual_sha
    );

    let host_bf16: Vec<bf16> = raw_bytes
        .chunks_exact(2)
        .map(|c| bf16::from_bits(u16::from_le_bytes([c[0], c[1]])))
        .collect();
    let params = BrainParams::from_host_bf16(env, kernels, layout, &host_bf16)?;
    Ok((params, meta))
}

/// Rolling checkpoint ring manager enforcing the `< 1.5 GiB` total checkpoint disk cap.
pub struct CheckpointRing {
    pub dir: PathBuf,
    pub max_bytes: u64,
}

impl CheckpointRing {
    pub fn new(dir: impl Into<PathBuf>) -> Result<Self> {
        let dir = dir.into();
        fs::create_dir_all(&dir)?;
        Ok(Self {
            dir,
            max_bytes: MAX_CHECKPOINT_DISK_BYTES,
        })
    }

    /// Recursively enforce disk cap by deleting oldest `.thrv` rolling checkpoints
    /// (never `stage_*` gates, never `anchor_*` lineage heads, and never the newest `.thrv` in `self.dir`).
    ///
    /// If `self.dir` lies beneath an ancestor directory named `checkpoints` (e.g. `checkpoints/runs/<tag>`),
    /// the budget is enforced across that canonical `checkpoints/` root so parallel/historical run folders
    /// cannot silently grow past `self.max_bytes`.
    pub fn prune_if_needed(&self) -> Result<u64> {
        let canonical_self = fs::canonicalize(&self.dir).unwrap_or_else(|_| self.dir.clone());
        let root = canonical_self
            .ancestors()
            .find(|p| p.file_name().and_then(|s| s.to_str()) == Some("checkpoints"))
            .map(Path::to_path_buf)
            .unwrap_or_else(|| canonical_self.clone());

        let mut entries: Vec<(PathBuf, u64, std::time::SystemTime, bool)> = Vec::new();
        collect_thrv_recursive(&root, &mut entries)?;

        let mut total = 0u64;
        let mut pinned_bytes = 0u64;
        let mut newest_in_self: Option<(std::time::SystemTime, PathBuf)> = None;
        for (path, len, mtime, pinned) in &entries {
            total = total.saturating_add(*len);
            if *pinned {
                pinned_bytes = pinned_bytes.saturating_add(*len);
            }
            if path.starts_with(&canonical_self) {
                let replace = match newest_in_self.as_ref() {
                    None => true,
                    Some((prev_t, prev_p)) => (*mtime, path) > (*prev_t, prev_p),
                };
                if replace {
                    newest_in_self = Some((*mtime, path.clone()));
                }
            }
        }

        if pinned_bytes > self.max_bytes {
            eprintln!(
                "[CheckpointRing] warning: pinned stage_*/anchor_* checkpoints under {} total {:.2} MiB ({} bytes), exceeding max_bytes {:.2} MiB ({} bytes); pruning all unpinned rolling checkpoints except newest in {}.",
                root.display(),
                pinned_bytes as f64 / (1024.0 * 1024.0),
                pinned_bytes,
                self.max_bytes as f64 / (1024.0 * 1024.0),
                self.max_bytes,
                self.dir.display(),
            );
        }

        if total <= self.max_bytes {
            return Ok(total);
        }

        let keep_newest = newest_in_self.map(|(_, p)| p);
        entries.sort_by(|a, b| a.2.cmp(&b.2).then_with(|| a.0.cmp(&b.0)));
        for (path, len, _, pinned) in entries {
            if total <= self.max_bytes {
                break;
            }
            if pinned || keep_newest.as_deref() == Some(path.as_path()) {
                continue;
            }
            if fs::remove_file(&path).is_ok() {
                total = total.saturating_sub(len);
            }
        }
        Ok(total)
    }
}

fn collect_thrv_recursive(
    dir: &Path,
    out: &mut Vec<(PathBuf, u64, std::time::SystemTime, bool)>,
) -> Result<()> {
    for entry in fs::read_dir(dir)? {
        let entry = entry?;
        let path = entry.path();
        let ft = match entry.file_type() {
            Ok(ft) => ft,
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => continue,
            Err(err) => return Err(err.into()),
        };
        if ft.is_dir() {
            collect_thrv_recursive(&path, out)?;
            continue;
        }
        if !ft.is_file() || path.extension().and_then(|s| s.to_str()) != Some("thrv") {
            continue;
        }
        let md = match entry.metadata() {
            Ok(md) => md,
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => continue,
            Err(err) => return Err(err.into()),
        };
        let len = md.len();
        let mtime = md.modified().unwrap_or(std::time::UNIX_EPOCH);
        let pinned = path
            .file_name()
            .and_then(|s| s.to_str())
            // `stage_*` gates and `anchor_*` lineage heads (named by the operator) are never pruned.
            .map(|s| s.starts_with("stage_") || s.starts_with("anchor_"))
            .unwrap_or(false);
        out.push((path, len, mtime, pinned));
    }
    Ok(())
}
