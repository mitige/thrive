//! Strict zero-pickle security layer, SHA-256 quarantine (`KS-6`), static pickle byte threat
//! scanner, and pure-Rust ZIP reader supporting Stored (0) and Deflate (8).
//!
//! This module NEVER invokes Python, NEVER deserializes pickle opcodes, and NEVER executes
//! embedded code. It inspects `data.pkl` purely as inert bytes and extracts raw little-endian
//! `f32` tensor blobs (`*/data/0..N`) directly from ZIP archives.

use flate2::read::DeflateDecoder;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::fmt;
use std::fs::File;
use std::io::{BufReader, Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

/// Permanent SHA-256 quarantine blocklist (`KS-6`).
///
/// Entry 0: `/home/yes/mech/RequV7/POLICY.lt` — confirmed malicious pickle dropper containing
/// `urllib.request`, `subprocess.Popen`, `eval`, `exec`, `http`, `pythonanywhere`, and `.exe`.
pub const QUARANTINED_SHA256_BLOCKLIST: &[(&str, &str)] = &[(
    "ee78acb3cf2f4c8cbcdb22fb1dd709b0928caaae7af5def7f54742aa8e55173b",
    "KS-6 permanent quarantine: confirmed trojanized RequV7/POLICY.lt pickle RCE dropper",
)];

/// Static threat signatures scanned against raw `data.pkl` bytes (case-sensitive & case-insensitive
/// coverage for all `KS-6` required patterns).
const PICKLE_THREAT_SIGNATURES: &[(&str, &str)] = &[
    ("urllib", "network download reference ('urllib') in pickle bytes"),
    ("subprocess", "process execution module ('subprocess') in pickle bytes"),
    ("Popen", "process spawn call ('Popen') in pickle bytes"),
    ("os.system", "shell execution call ('os.system') in pickle bytes"),
    ("exec", "arbitrary code execution ('exec') in pickle bytes"),
    ("eval", "arbitrary code evaluation ('eval') in pickle bytes"),
    ("http", "embedded HTTP/HTTPS URL ('http') in pickle bytes"),
    ("pythonanywhere", "remote C2/dropper host ('pythonanywhere') in pickle bytes"),
    (".exe", "executable dropper filename ('.exe') in pickle bytes"),
];

/// Errors emitted by `thrive-corpus` loading, discovery, and security quarantine (`KS-6`).
#[derive(Debug)]
pub enum CorpusError {
    Io(std::io::Error),
    InvalidZip(String),
    MissingTensor(String),
    ShapeMismatch(String),
    UnsupportedObsDim(usize),
    /// Emitted immediately whenever a file matches the `KS-6` SHA-256 blocklist or fails
    /// static `data.pkl` byte threat scanning.
    QuarantinedThreat {
        path: PathBuf,
        sha256: String,
        threats: Vec<String>,
        reason: String,
    },
}

impl fmt::Display for CorpusError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(e) => write!(f, "I/O error: {e}"),
            Self::InvalidZip(msg) => write!(f, "invalid zip archive: {msg}"),
            Self::MissingTensor(name) => write!(f, "missing tensor entry {name} in archive"),
            Self::ShapeMismatch(msg) => write!(f, "tensor shape mismatch: {msg}"),
            Self::UnsupportedObsDim(dim) => write!(f, "unsupported observation dimension: {dim}"),
            Self::QuarantinedThreat {
                path,
                sha256,
                threats,
                reason,
            } => write!(
                f,
                "KS-6 QUARANTINED THREAT at '{}' (sha256={}): {} [{} threat signature(s): {}]",
                path.display(),
                sha256,
                reason,
                threats.len(),
                threats.join("; ")
            ),
        }
    }
}

impl std::error::Error for CorpusError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io(e) => Some(e),
            _ => None,
        }
    }
}

impl From<std::io::Error> for CorpusError {
    fn from(value: std::io::Error) -> Self {
        Self::Io(value)
    }
}

/// Security audit metadata recorded for every loaded model (`KS-6`).
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ModelSecurityReport {
    /// Always `false` — `thrive-corpus` strictly forbids pickle deserialization or Python execution.
    pub pickle_executed: bool,
    /// `true` when loaded via the clean-room raw-`f32`-only sanitizer (`data.pkl` completely ignored/stripped).
    #[serde(default)]
    pub pickle_stripped: bool,
    pub pickle_threats_detected: Vec<String>,
    pub shared_head_path: String,
    pub policy_path: String,
    pub shared_head_sha256: String,
    pub policy_sha256: String,
    pub parameter_count: usize,
    pub quarantined: bool,
}

/// Result of statically auditing a single `.lt` / `.pt` archive prior to loading weights.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ArchiveSecurityAudit {
    pub path: PathBuf,
    pub sha256: String,
    pub pickle_executed: bool,
    pub threats: Vec<String>,
    pub blocklisted: bool,
    pub blocklist_reason: Option<String>,
}

impl ArchiveSecurityAudit {
    #[inline]
    pub fn is_clean(&self) -> bool {
        !self.blocklisted && self.threats.is_empty()
    }
}

/// Compute lowercase hex SHA-256 digest of a file on disk via streaming read.
pub fn compute_file_sha256(path: &Path) -> Result<String, CorpusError> {
    let file = File::open(path)?;
    let mut reader = BufReader::with_capacity(64 * 1024, file);
    let mut hasher = Sha256::new();
    let mut buf = [0u8; 64 * 1024];
    loop {
        let n = reader.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(hex::encode(hasher.finalize()))
}

/// Check if a lowercase hex SHA-256 digest is on the permanent `KS-6` quarantine blocklist.
pub fn lookup_quarantine_blocklist(sha256: &str) -> Option<&'static str> {
    QUARANTINED_SHA256_BLOCKLIST
        .iter()
        .find(|(hash, _)| hash.eq_ignore_ascii_case(sha256))
        .map(|(_, reason)| *reason)
}

/// Pure-Rust static byte threat scanner on raw `data.pkl` bytes (never deserializes or executes!).
///
/// Checks all `KS-6` required signatures (`urllib`, `subprocess`, `Popen`, `os.system`, `exec`,
/// `eval`, `http`, `pythonanywhere`, `.exe`) directly on raw pickle bytes.
pub fn scan_pickle_bytes_for_threats(pkl: &[u8]) -> Vec<String> {
    let text = String::from_utf8_lossy(pkl);
    let lower = text.to_ascii_lowercase();
    let mut hits = Vec::new();
    for &(needle, desc) in PICKLE_THREAT_SIGNATURES {
        let matched = if needle == "Popen" {
            text.contains(needle) || lower.contains("popen")
        } else {
            text.contains(needle) || lower.contains(&needle.to_ascii_lowercase())
        };
        if matched {
            hits.push(format!("{desc} (matched '{needle}')"));
        }
    }
    hits
}

/// Lightweight central-directory metadata entry (read without decompressing tensor payloads).
#[derive(Debug, Clone)]
pub struct ZipEntryMeta {
    pub name: String,
    pub method: u16,
    pub compressed_size: usize,
    pub uncompressed_size: usize,
    pub local_header_offset: u64,
}

#[inline]
fn u16_le(b: &[u8], o: usize) -> u16 {
    u16::from_le_bytes([b[o], b[o + 1]])
}

#[inline]
fn u32_le(b: &[u8], o: usize) -> u32 {
    u32::from_le_bytes([b[o], b[o + 1], b[o + 2], b[o + 3]])
}

#[inline]
fn u64_le(b: &[u8], o: usize) -> u64 {
    u64::from_le_bytes([
        b[o],
        b[o + 1],
        b[o + 2],
        b[o + 3],
        b[o + 4],
        b[o + 5],
        b[o + 6],
        b[o + 7],
    ])
}

/// Parse ZIP central directory metadata only (fast passive inspection, zero tensor reads).
pub fn read_zip_directory(path: &Path) -> Result<Vec<ZipEntryMeta>, CorpusError> {
    let file = File::open(path)?;
    let len = file.metadata()?.len();
    if len < 22 {
        return Err(CorpusError::InvalidZip(format!(
            "file '{}' too small ({len} bytes) to be a ZIP archive",
            path.display()
        )));
    }
    let mut rdr = BufReader::new(file);
    let tail_sz = len.min(65_557) as usize;
    rdr.seek(SeekFrom::Start(len - tail_sz as u64))?;
    let mut tail = vec![0u8; tail_sz];
    rdr.read_exact(&mut tail)?;

    let eocd = tail
        .windows(4)
        .rposition(|w| w == b"PK\x05\x06")
        .ok_or_else(|| {
            CorpusError::InvalidZip(format!("missing EOCD signature in '{}'", path.display()))
        })?;
    if eocd + 22 > tail.len() {
        return Err(CorpusError::InvalidZip("truncated EOCD record".into()));
    }

    let mut cd_size = u32_le(&tail, eocd + 12) as u64;
    let mut cd_off = u32_le(&tail, eocd + 16) as u64;

    // Optional ZIP64 locator support
    if (cd_size == 0xFFFF_FFFF || cd_off == 0xFFFF_FFFF) && eocd >= 20 {
        let loc_off = eocd - 20;
        if &tail[loc_off..loc_off + 4] == b"PK\x06\x07" {
            let zip64_eocd_off = u64_le(&tail, loc_off + 8);
            rdr.seek(SeekFrom::Start(zip64_eocd_off))?;
            let mut z64 = [0u8; 56];
            rdr.read_exact(&mut z64)?;
            if &z64[0..4] == b"PK\x06\x06" {
                cd_size = u64_le(&z64, 40);
                cd_off = u64_le(&z64, 48);
            }
        }
    }

    if cd_off + cd_size > len {
        return Err(CorpusError::InvalidZip(format!(
            "central directory out of bounds in '{}'",
            path.display()
        )));
    }

    rdr.seek(SeekFrom::Start(cd_off))?;
    let mut cd = vec![0u8; cd_size as usize];
    rdr.read_exact(&mut cd)?;

    let mut entries = Vec::new();
    let mut pos = 0usize;
    while pos + 46 <= cd.len() {
        if &cd[pos..pos + 4] != b"PK\x01\x02" {
            break;
        }
        let method = u16_le(&cd, pos + 10);
        let mut comp_sz = u32_le(&cd, pos + 20) as u64;
        let mut uncomp_sz = u32_le(&cd, pos + 24) as u64;
        let fn_len = u16_le(&cd, pos + 28) as usize;
        let ex_len = u16_le(&cd, pos + 30) as usize;
        let cm_len = u16_le(&cd, pos + 32) as usize;
        let mut local_off = u32_le(&cd, pos + 42) as u64;

        let name_end = pos + 46 + fn_len;
        let extra_end = name_end + ex_len;
        if extra_end + cm_len > cd.len() {
            return Err(CorpusError::InvalidZip("truncated central directory entry".into()));
        }

        let name = String::from_utf8_lossy(&cd[pos + 46..name_end]).to_string();

        // Parse ZIP64 extra field (header id 0x0001) if any 32-bit field is maxed out
        if comp_sz == 0xFFFF_FFFF || uncomp_sz == 0xFFFF_FFFF || local_off == 0xFFFF_FFFF {
            let extra = &cd[name_end..extra_end];
            let mut ep = 0usize;
            while ep + 4 <= extra.len() {
                let tag = u16_le(extra, ep);
                let sz = u16_le(extra, ep + 2) as usize;
                ep += 4;
                if ep + sz > extra.len() {
                    break;
                }
                if tag == 0x0001 {
                    let mut zoff = ep;
                    if uncomp_sz == 0xFFFF_FFFF && zoff + 8 <= ep + sz {
                        uncomp_sz = u64_le(extra, zoff);
                        zoff += 8;
                    }
                    if comp_sz == 0xFFFF_FFFF && zoff + 8 <= ep + sz {
                        comp_sz = u64_le(extra, zoff);
                        zoff += 8;
                    }
                    if local_off == 0xFFFF_FFFF && zoff + 8 <= ep + sz {
                        local_off = u64_le(extra, zoff);
                    }
                    break;
                }
                ep += sz;
            }
        }

        pos = extra_end + cm_len;
        if name.ends_with('/') {
            continue;
        }
        entries.push(ZipEntryMeta {
            name,
            method,
            compressed_size: comp_sz as usize,
            uncompressed_size: uncomp_sz as usize,
            local_header_offset: local_off,
        });
    }

    Ok(entries)
}

/// Pure-Rust ZIP archive entry reader supporting Stored (0) and Deflate (8), filtered by entry name.
pub fn read_zip_entries_filtered(
    path: &Path,
    mut keep: impl FnMut(&str) -> bool,
) -> Result<HashMap<String, Vec<u8>>, CorpusError> {
    let dir = read_zip_directory(path)?;
    let file = File::open(path)?;
    let mut rdr = BufReader::new(file);
    let mut out = HashMap::new();

    for meta in dir {
        if !keep(&meta.name) {
            continue;
        }
        rdr.seek(SeekFrom::Start(meta.local_header_offset))?;
        let mut lfh = [0u8; 30];
        rdr.read_exact(&mut lfh)?;
        if &lfh[0..4] != b"PK\x03\x04" {
            return Err(CorpusError::InvalidZip(format!(
                "bad local header for '{}'",
                meta.name
            )));
        }
        let l_fn_len = u16_le(&lfh, 26) as u64;
        let l_ex_len = u16_le(&lfh, 28) as u64;
        rdr.seek(SeekFrom::Start(
            meta.local_header_offset + 30 + l_fn_len + l_ex_len,
        ))?;

        let mut comp = vec![0u8; meta.compressed_size];
        rdr.read_exact(&mut comp)?;

        let data = match meta.method {
            0 => comp,
            8 => {
                let mut dec = DeflateDecoder::new(&comp[..]);
                let mut buf = Vec::with_capacity(meta.uncompressed_size);
                dec.read_to_end(&mut buf)?;
                buf
            }
            m => {
                return Err(CorpusError::InvalidZip(format!(
                    "unsupported zip compression method {m} for '{}'",
                    meta.name
                )));
            }
        };
        out.insert(meta.name, data);
    }

    Ok(out)
}

/// Read only `*/data/*` raw tensor blobs and `*data.pkl` bytes (inert!) from a `.lt`/`.pt` archive.
pub fn read_zip_entries(path: &Path) -> Result<HashMap<String, Vec<u8>>, CorpusError> {
    read_zip_entries_filtered(path, |name| {
        name.contains("/data/") || name.ends_with("data.pkl")
    })
}

/// Passively audit a `.lt`/`.pt` file for `KS-6` quarantine without executing any pickle code.
///
/// Computes SHA-256 first, checks the permanent `KS-6` blocklist, and statically scans any
/// `data.pkl` entry bytes for threat signatures. Does NOT load weight tensors.
pub fn audit_archive_security(path: &Path) -> Result<ArchiveSecurityAudit, CorpusError> {
    let sha256 = compute_file_sha256(path)?;
    let blocklist_reason = lookup_quarantine_blocklist(&sha256).map(str::to_string);
    let blocklisted = blocklist_reason.is_some();

    let mut threats = Vec::new();
    // Read ONLY data.pkl bytes (never tensor data!) for static scanning
    if let Ok(pkl_entries) = read_zip_entries_filtered(path, |name| name.ends_with("data.pkl")) {
        for (name, bytes) in pkl_entries {
            for threat in scan_pickle_bytes_for_threats(&bytes) {
                threats.push(format!("{name}: {threat}"));
            }
        }
    }

    Ok(ArchiveSecurityAudit {
        path: path.to_path_buf(),
        sha256,
        pickle_executed: false,
        threats,
        blocklisted,
        blocklist_reason,
    })
}

/// Enforce `KS-6` quarantine gate before loading any archive.
///
/// Returns `Ok((sha256, entries))` ONLY if the file is NOT on the SHA-256 quarantine blocklist
/// AND its `data.pkl` passes static threat scanning with zero hits. Otherwise returns
/// `Err(CorpusError::QuarantinedThreat { .. })`.
pub fn load_verified_clean_zip_entries(
    path: &Path,
) -> Result<(String, HashMap<String, Vec<u8>>), CorpusError> {
    let audit = audit_archive_security(path)?;
    if !audit.is_clean() {
        let reason = audit
            .blocklist_reason
            .unwrap_or_else(|| "static pickle byte threat scanner flagged malicious signature(s)".into());
        return Err(CorpusError::QuarantinedThreat {
            path: audit.path,
            sha256: audit.sha256,
            threats: audit.threats,
            reason,
        });
    }
    let entries = read_zip_entries(path)?;
    Ok((audit.sha256, entries))
}

/// Clean-room raw-`f32` tensor sanitizer (`KS-6` pickle-stripped mode):
///
/// 1. Runs `audit_archive_security(path)` purely passively (`pickle_executed = false`) so callers
///    record exact SHA-256 and any detected `data.pkl` threat strings.
/// 2. Extracts **STRICTLY** `*/data/<digits>` raw uncompressed little-endian IEEE-754 `f32` blobs,
///    **completely ignoring and stripping `data.pkl`** (never extracted into the weight map, never
///    deserialized, zero Python/pickle execution).
/// 3. Validates every 4-byte float in every `/data/*` blob is finite (`f32::is_finite`), rejecting
///    truncated, NaN, or Inf payloads.
pub fn read_raw_f32_tensors_only_sanitized(
    path: &Path,
) -> Result<(ArchiveSecurityAudit, HashMap<String, Vec<u8>>), CorpusError> {
    let audit = audit_archive_security(path)?;
    let entries = read_zip_entries_filtered(path, |name| {
        name.rsplit_once("/data/")
            .map(|(_, tail)| !tail.is_empty() && tail.bytes().all(|b| b.is_ascii_digit()))
            .unwrap_or(false)
    })?;
    if entries.is_empty() {
        return Err(CorpusError::MissingTensor(format!(
            "no raw /data/<idx> float32 blobs found in '{}'",
            path.display()
        )));
    }
    for (name, raw) in &entries {
        if raw.len() % 4 != 0 {
            return Err(CorpusError::InvalidZip(format!(
                "sanitized tensor '{name}' length {} is not a multiple of 4",
                raw.len()
            )));
        }
        for chunk in raw.chunks_exact(4) {
            let v = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
            if !v.is_finite() {
                return Err(CorpusError::ShapeMismatch(format!(
                    "non-finite float ({v}) detected in raw tensor '{name}'"
                )));
            }
        }
    }
    Ok((audit, entries))
}

/// Decode a raw little-endian `f32` tensor blob `*/data/{idx}` from an extracted ZIP entry map.
pub fn read_tensor_blob(
    entries: &HashMap<String, Vec<u8>>,
    idx: usize,
) -> Result<Vec<f32>, CorpusError> {
    let suffix = format!("/data/{idx}");
    let (_, raw) = entries
        .iter()
        .find(|(k, _)| k.ends_with(&suffix))
        .ok_or_else(|| CorpusError::MissingTensor(suffix.clone()))?;
    if raw.len() % 4 != 0 {
        return Err(CorpusError::InvalidZip(format!(
            "tensor '{suffix}' byte length {} is not a multiple of 4",
            raw.len()
        )));
    }
    let mut out = Vec::with_capacity(raw.len() / 4);
    for chunk in raw.chunks_exact(4) {
        out.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
    }
    Ok(out)
}

/// Count how many indexed `*/data/{i}` tensor blobs exist in a ZIP entry map.
pub fn count_data_blobs(entries: &HashMap<String, Vec<u8>>) -> usize {
    entries
        .keys()
        .filter(|k| {
            k.rsplit_once("/data/")
                .map(|(_, tail)| !tail.is_empty() && tail.bytes().all(|b| b.is_ascii_digit()))
                .unwrap_or(false)
        })
        .count()
}

/// Count indexed `*/data/{i}` tensor blobs directly from ZIP central directory metadata.
pub fn count_directory_data_blobs(dir: &[ZipEntryMeta]) -> usize {
    dir.iter()
        .filter(|m| {
            m.name
                .rsplit_once("/data/")
                .map(|(_, tail)| !tail.is_empty() && tail.bytes().all(|b| b.is_ascii_digit()))
                .unwrap_or(false)
        })
        .count()
}

/// Look up the uncompressed element count (`bytes / 4`) of `*/data/{idx}` in a ZIP directory.
pub fn directory_tensor_len(dir: &[ZipEntryMeta], idx: usize) -> Option<usize> {
    let suffix = format!("/data/{idx}");
    dir.iter()
        .find(|m| m.name.ends_with(&suffix))
        .filter(|m| m.uncompressed_size % 4 == 0)
        .map(|m| m.uncompressed_size / 4)
}
