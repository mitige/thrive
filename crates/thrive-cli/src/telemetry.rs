//! Live telemetry: atomic JSON [`UiSnapshot`] publication and boss ladder snapshot formatting.

use crate::paths::live_telemetry_path;
use std::fs;
use thrive_ui::{LeagueBotEntry, UiSnapshot};

/// Atomically publish a [`UiSnapshot`] to `$THRIVE_RESULTS_DIR/live_telemetry.json` (default `results/live_telemetry.json`).
pub fn publish_live_telemetry(snap: &UiSnapshot) {
    let dst = live_telemetry_path();
    if let Some(parent) = dst.parent() {
        let _ = fs::create_dir_all(parent);
    }
    let tmp = dst.with_extension("json.tmp");
    if let Ok(bytes) = serde_json::to_vec(snap)
        && fs::write(&tmp, &bytes).is_ok()
    {
        let _ = fs::rename(&tmp, &dst);
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn build_telemetry_snapshot(
    stage_label: &str,
    elo_est: f32,
    events_per_sec: f64,
    vram_mib: f64,
    t3_auroc: f32,
    ckpt_sha: &str,
    boss_wrs: &[(String, f32, f64)],
) -> UiSnapshot {
    let mut snap = UiSnapshot::training();
    snap.system.stage = stage_label.to_lowercase();
    snap.system.vram_mib = vram_mib.round().max(0.0) as u32;
    snap.system.events_per_sec = events_per_sec;
    snap.system.checkpoint_sha256 = ckpt_sha.to_string();
    snap.system.checkpoint_verified = !ckpt_sha.is_empty();
    if let Some(ks9) = snap.system.kill_switches.get_mut(8) {
        if t3_auroc > 0.0 && t3_auroc.is_finite() {
            ks9.detail = format!("auroc {t3_auroc:.3}");
            ks9.tripped = !(0.45..=0.58).contains(&t3_auroc);
        } else {
            ks9.detail = "unmeasured".into();
            ks9.tripped = false;
        }
    }
    if let Some(m0) = snap.population.minds.first_mut() {
        m0.elo = elo_est;
        m0.turing = if t3_auroc > 0.0 && t3_auroc.is_finite() {
            (1.0 - (t3_auroc - 0.5).abs() * 2.0).clamp(0.0, 1.0)
        } else {
            0.0
        };
    }
    if !boss_wrs.is_empty() {
        snap.league.bots = boss_wrs
            .iter()
            .map(|(id, elo, wr)| LeagueBotEntry {
                name: id.to_lowercase(),
                tier: if *elo >= 2000.0 {
                    "apex".into()
                } else if *elo >= 1700.0 {
                    "tier 4".into()
                } else {
                    "tier 1-3".into()
                },
                elo: *elo,
                winrate: *wr as f32,
                games: 100,
                historical: false,
            })
            .collect();
    }
    snap
}
