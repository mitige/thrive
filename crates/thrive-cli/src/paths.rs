//! Single source of truth for `thrive-cli` filesystem locations (`THRIVE_CORPUS_ROOT`,
//! `THRIVE_RESULTS_DIR`, `THRIVE_CHECKPOINTS_DIR`, live telemetry path) and the 16 MiB rotating log.

use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::PathBuf;

pub(crate) fn corpus_root() -> PathBuf {
    std::env::var("THRIVE_CORPUS_ROOT")
        .map(PathBuf::from)
        .unwrap_or_else(|_| PathBuf::from(".."))
}

pub(crate) fn results_dir() -> PathBuf {
    std::env::var("THRIVE_RESULTS_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|_| PathBuf::from("results"))
}

pub(crate) fn checkpoints_dir() -> PathBuf {
    std::env::var("THRIVE_CHECKPOINTS_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|_| PathBuf::from("checkpoints"))
}

pub fn live_telemetry_path() -> PathBuf {
    results_dir().join("live_telemetry.json")
}
const MAX_LOG_BYTES: u64 = 8 * 1024 * 1024; // 8 MiB per file -> active + .1 <= 16 MiB total

/// 16 MiB rotating append logger.
pub struct RotatingLog {
    path: PathBuf,
}

impl RotatingLog {
    pub fn new(path: impl Into<PathBuf>) -> Self {
        let p = path.into();
        if let Some(parent) = p.parent() {
            let _ = fs::create_dir_all(parent);
        }
        Self { path: p }
    }

    pub fn log_line(&self, line: &str) {
        if let Ok(meta) = fs::metadata(&self.path)
            && meta.len() >= MAX_LOG_BYTES
        {
            let mut backup = self.path.clone();
            backup.set_extension("log.1");
            let _ = fs::rename(&self.path, &backup);
        }
        if let Ok(mut f) = OpenOptions::new()
            .create(true)
            .append(true)
            .open(&self.path)
        {
            let _ = writeln!(f, "{line}");
        }
    }
}
