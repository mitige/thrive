//! Honest provenance ledger with automatic 16 MiB log rotation (`plan/01`, `plan/04`).

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use crate::nvml::NvmlMonitor;

/// Disk-hygiene log rotation cap: 16 MiB.
pub const MAX_LOG_BYTES: u64 = 16 * 1024 * 1024;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProvenanceEntry {
    pub timestamp_unix_s: u64,
    pub round: String,
    pub phase: String,
    pub gpu_s: f64,
    pub cpu_s: f64,
    pub wall_s: f64,
    pub joules: f64,
    pub energy_source: String,
    pub peak_vram_mib: f64,
    pub notes: String,
}

pub struct ProvenanceSpan<'a> {
    round: String,
    phase: String,
    start_wall: Instant,
    start_cpu_s: f64,
    start_energy_j: Option<f64>,
    start_power_w: f64,
    peak_vram_mib: f64,
    nvml: Option<&'a NvmlMonitor>,
}

fn process_cpu_seconds() -> f64 {
    if let Ok(s) = fs::read_to_string("/proc/self/stat")
        && let Some(rparen) = s.rfind(')')
    {
        let fields: Vec<&str> = s[rparen + 2..].split_whitespace().collect();
        if fields.len() >= 13 {
            let utime: u64 = fields[11].parse().unwrap_or(0);
            let stime: u64 = fields[12].parse().unwrap_or(0);
            return (utime + stime) as f64 / 100.0;
        }
    }
    0.0
}

impl<'a> ProvenanceSpan<'a> {
    pub fn start(
        round: impl Into<String>,
        phase: impl Into<String>,
        nvml: Option<&'a NvmlMonitor>,
    ) -> Self {
        let snap = nvml.and_then(|n| n.snapshot().ok());
        Self {
            round: round.into(),
            phase: phase.into(),
            start_wall: Instant::now(),
            start_cpu_s: process_cpu_seconds(),
            start_energy_j: snap.as_ref().and_then(|s| s.total_energy_joules),
            start_power_w: snap.as_ref().map(|s| s.power_watts).unwrap_or(0.0),
            peak_vram_mib: snap.as_ref().map(|s| s.used_vram_mib).unwrap_or(0.0),
            nvml,
        }
    }

    pub fn sample_vram(&mut self) {
        if let Some(Ok(snap)) = self.nvml.map(|n| n.snapshot())
            && snap.used_vram_mib > self.peak_vram_mib
        {
            self.peak_vram_mib = snap.used_vram_mib;
        }
    }

    pub fn finish(mut self, gpu_s: f64, notes: impl Into<String>) -> ProvenanceEntry {
        self.sample_vram();
        let wall_s = self.start_wall.elapsed().as_secs_f64();
        let cpu_s = (process_cpu_seconds() - self.start_cpu_s).max(0.0);
        let end_snap = self.nvml.and_then(|n| n.snapshot().ok());
        let (joules, energy_source) = match (
            self.start_energy_j,
            end_snap.as_ref().and_then(|s| s.total_energy_joules),
        ) {
            (Some(j0), Some(j1)) if j1 >= j0 => (j1 - j0, "nvml_energy_counter".to_string()),
            _ => {
                let p_end = end_snap
                    .as_ref()
                    .map(|s| s.power_watts)
                    .unwrap_or(self.start_power_w);
                let p_avg = 0.5 * (self.start_power_w + p_end);
                (p_avg * wall_s, "nvml_power_integral_est".to_string())
            }
        };
        let ts = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0);

        ProvenanceEntry {
            timestamp_unix_s: ts,
            round: self.round,
            phase: self.phase,
            gpu_s,
            cpu_s,
            wall_s,
            joules,
            energy_source,
            peak_vram_mib: self.peak_vram_mib,
            notes: notes.into(),
        }
    }
}

pub struct ProvenanceLedger {
    path: PathBuf,
}

impl ProvenanceLedger {
    pub fn new(path: impl AsRef<Path>) -> Self {
        Self {
            path: path.as_ref().to_path_buf(),
        }
    }

    pub fn default_path() -> PathBuf {
        let dir = std::env::var("THRIVE_RESULTS_DIR").unwrap_or_else(|_| "results".to_string());
        PathBuf::from(dir).join("provenance.jsonl")
    }

    pub fn append(&self, entry: &ProvenanceEntry) -> Result<()> {
        if let Some(parent) = self.path.parent() {
            fs::create_dir_all(parent)
                .with_context(|| format!("creating ledger dir {:?}", parent))?;
        }
        // 16 MiB log rotation
        if let Ok(meta) = fs::metadata(&self.path)
            && meta.len() >= MAX_LOG_BYTES
        {
            let rotated = self.path.with_extension("jsonl.prev");
            let _ = fs::rename(&self.path, rotated);
        }
        let mut f = OpenOptions::new()
            .create(true)
            .append(true)
            .open(&self.path)
            .with_context(|| format!("opening ledger {:?}", self.path))?;
        let line = serde_json::to_string(entry)?;
        writeln!(f, "{line}")?;
        f.sync_data()?;
        Ok(())
    }
}
