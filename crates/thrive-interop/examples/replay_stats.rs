//! Print a JSON report of measured replay statistics.
//!
//! ```text
//! cargo run --release -p thrive-interop --example replay_stats -- <file.replay|dir>...
//! ```
//!
//! Directories are scanned recursively for `.replay` files. Files that fail to parse are listed
//! under `skipped` in the report.

use std::path::{Path, PathBuf};
use std::process::ExitCode;

fn main() -> ExitCode {
    let args: Vec<PathBuf> = std::env::args_os().skip(1).map(PathBuf::from).collect();
    if args.is_empty() {
        eprintln!("usage: replay_stats <file.replay|dir>...");
        return ExitCode::from(2);
    }
    let roots: Vec<&Path> = args.iter().map(PathBuf::as_path).collect();
    let report = match thrive_interop::extract_human_replay_corpus(&roots) {
        Ok(r) => r,
        Err(e) => {
            eprintln!("error: {e:#}");
            return ExitCode::FAILURE;
        }
    };
    match serde_json::to_string_pretty(&report) {
        Ok(s) => {
            println!("{s}");
            ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!("error: serialising report: {e}");
            ExitCode::FAILURE
        }
    }
}
