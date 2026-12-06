//! Zero-dependency safe Rust (`#![forbid(unsafe_code)]`) header parsers for native UE3 Rocket League
//! `.replay` files and `despair` `.dspr` capture/replay archives.

use serde::{Deserialize, Serialize};
use std::path::Path;

/// Magic header for `despair` `.dspr` packet/replay captures (`despair-net/src/lib.rs`).
pub const DSPR_MAGIC: [u8; 4] = *b"DSPR";

/// Decoded header metadata from a native UE3 Rocket League `.replay` file.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RlReplayHeader {
    pub file_name: String,
    pub engine_version: u32,
    pub licensee_version: u32,
    pub net_version: Option<u32>,
    pub label: String,
    pub map_name: Option<String>,
    pub player_name: Option<String>,
    pub team0_score: Option<i32>,
    pub team1_score: Option<i32>,
    pub num_frames: Option<i32>,
    pub record_fps: Option<f32>,
    pub date: Option<String>,
    pub match_type: Option<String>,
}

/// Decoded header metadata from a `despair` `.dspr` capture/replay file.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DsprHeader {
    pub version: u16,
    pub tick_rate_hz: u16,
    pub frame_count: u32,
    pub blue_score: u32,
    pub orange_score: u32,
    pub map_name: String,
    pub playlist: String,
}

fn read_u16_le(data: &[u8], off: &mut usize) -> Option<u16> {
    if *off + 2 > data.len() {
        return None;
    }
    let v = u16::from_le_bytes([data[*off], data[*off + 1]]);
    *off += 2;
    Some(v)
}

fn read_u32_le(data: &[u8], off: &mut usize) -> Option<u32> {
    if *off + 4 > data.len() {
        return None;
    }
    let v = u32::from_le_bytes([data[*off], data[*off + 1], data[*off + 2], data[*off + 3]]);
    *off += 4;
    Some(v)
}

fn read_i32_le(data: &[u8], off: &mut usize) -> Option<i32> {
    read_u32_le(data, off).map(|u| u as i32)
}

fn read_f32_le(data: &[u8], off: &mut usize) -> Option<f32> {
    read_u32_le(data, off).map(f32::from_bits)
}

fn read_ue3_str(data: &[u8], off: &mut usize) -> Option<String> {
    let raw_len = read_i32_le(data, off)?;
    if raw_len == 0 {
        return Some(String::new());
    }
    if raw_len > 0 {
        let n = raw_len as usize;
        if n > 65_536 || *off + n > data.len() {
            return None;
        }
        let slice = &data[*off..*off + n];
        *off += n;
        let end = slice.iter().position(|&b| b == 0).unwrap_or(slice.len());
        Some(String::from_utf8_lossy(&slice[..end]).into_owned())
    } else {
        let chars = (-raw_len) as usize;
        let byte_len = chars.checked_mul(2)?;
        if chars > 32_768 || *off + byte_len > data.len() {
            return None;
        }
        let mut units = Vec::with_capacity(chars);
        for i in 0..chars {
            units.push(u16::from_le_bytes([
                data[*off + i * 2],
                data[*off + i * 2 + 1],
            ]));
        }
        *off += byte_len;
        while units.last() == Some(&0) {
            units.pop();
        }
        Some(String::from_utf16_lossy(&units))
    }
}

/// Parse a native Rocket League `.replay` header from disk (pure safe Rust, zero external DLLs).
pub fn parse_rl_replay_header(path: &Path) -> Result<RlReplayHeader, String> {
    let data = std::fs::read(path).map_err(|e| format!("read replay failed: {e}"))?;
    parse_rl_replay_header_bytes(
        path.file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("replay.replay"),
        &data,
    )
}

/// Parse a native Rocket League `.replay` header directly from an in-memory byte slice.
pub fn parse_rl_replay_header_bytes(
    file_name: &str,
    data: &[u8],
) -> Result<RlReplayHeader, String> {
    let mut off = 0usize;
    let header_size = read_u32_le(data, &mut off).ok_or("truncated header_size")? as usize;
    let _header_crc = read_u32_le(data, &mut off).ok_or("truncated header_crc")?;
    let engine_version = read_u32_le(data, &mut off).ok_or("truncated engine_version")?;
    let licensee_version = read_u32_le(data, &mut off).ok_or("truncated licensee_version")?;

    let net_version = if engine_version >= 868 && licensee_version >= 18 {
        Some(read_u32_le(data, &mut off).ok_or("truncated net_version")?)
    } else {
        None
    };
    let label = read_ue3_str(data, &mut off).ok_or("invalid replay label")?;

    let mut hdr = RlReplayHeader {
        file_name: file_name.to_string(),
        engine_version,
        licensee_version,
        net_version,
        label,
        map_name: None,
        player_name: None,
        team0_score: None,
        team1_score: None,
        num_frames: None,
        record_fps: None,
        date: None,
        match_type: None,
    };

    let limit = (8 + header_size).min(data.len());
    for _ in 0..128 {
        if off >= limit {
            break;
        }
        let Some(prop_name) = read_ue3_str(data, &mut off) else {
            break;
        };
        if prop_name == "None" || prop_name.is_empty() {
            break;
        }
        let Some(prop_type) = read_ue3_str(data, &mut off) else {
            break;
        };
        let Some(prop_size) = read_u32_le(data, &mut off) else {
            break;
        };
        let Some(_prop_pad) = read_u32_le(data, &mut off) else {
            break;
        };

        let val_start = off;
        match prop_type.as_str() {
            "IntProperty" => {
                if let Some(v) = read_i32_le(data, &mut off) {
                    match prop_name.as_str() {
                        "Team0Score" => hdr.team0_score = Some(v),
                        "Team1Score" => hdr.team1_score = Some(v),
                        "NumFrames" => hdr.num_frames = Some(v),
                        _ => {}
                    }
                }
            }
            "FloatProperty" => {
                if let Some(v) = read_f32_le(data, &mut off)
                    && prop_name == "RecordFPS"
                {
                    hdr.record_fps = Some(v);
                }
            }
            "StrProperty" | "NameProperty" => {
                if let Some(s) = read_ue3_str(data, &mut off) {
                    match prop_name.as_str() {
                        "MapName" => hdr.map_name = Some(s),
                        "PlayerName" => hdr.player_name = Some(s),
                        "Date" => hdr.date = Some(s),
                        "MatchType" => hdr.match_type = Some(s),
                        _ => {}
                    }
                }
            }
            "BoolProperty" => {
                off = off.saturating_add(1);
            }
            "ByteProperty" => {
                let _ = read_ue3_str(data, &mut off);
                let _ = read_ue3_str(data, &mut off);
            }
            "QWordProperty" => {
                off = off.saturating_add(8);
            }
            _ => {
                off = val_start.saturating_add(prop_size as usize);
            }
        }
    }

    Ok(hdr)
}

/// Encode a canonical `despair` `.dspr` header (`[b"DSPR"][u16 version][u32 json_len][json_bytes]`).
pub fn encode_dspr_header(hdr: &DsprHeader) -> Result<Vec<u8>, String> {
    let json = serde_json::to_vec(hdr).map_err(|e| format!("serialize dspr header: {e}"))?;
    let mut out = Vec::with_capacity(10 + json.len());
    out.extend_from_slice(&DSPR_MAGIC);
    out.extend_from_slice(&hdr.version.to_le_bytes());
    out.extend_from_slice(&(json.len() as u32).to_le_bytes());
    out.extend_from_slice(&json);
    Ok(out)
}

/// Parse a `despair` `.dspr` header from disk.
pub fn parse_dspr_header(path: &Path) -> Result<DsprHeader, String> {
    let data = std::fs::read(path).map_err(|e| format!("read dspr failed: {e}"))?;
    parse_dspr_header_bytes(&data)
}

/// Parse a `despair` `.dspr` header from bytes.
/// Supports both JSON-header `.dspr` (`[b"DSPR"][u16 ver][u32 json_len][json]`) and compact binary
/// `.dspr` (`[b"DSPR"][u16 ver][u16 hz][u32 frames][u32 blue][u32 orange]`).
pub fn parse_dspr_header_bytes(data: &[u8]) -> Result<DsprHeader, String> {
    if data.len() < 10 || data[0..4] != DSPR_MAGIC {
        return Err("invalid DSPR magic or truncated header".into());
    }
    let mut off = 4usize;
    let version = read_u16_le(data, &mut off).ok_or("truncated dspr version")?;

    // Check JSON-tagged payload first: [u32 json_len][b'{', ...]
    if let Some(json_len) = read_u32_le(data, &mut off) {
        let len = json_len as usize;
        if len >= 2 && off + len <= data.len() && data[off] == b'{' {
            let mut hdr: DsprHeader = serde_json::from_slice(&data[off..off + len])
                .map_err(|e| format!("invalid dspr json header: {e}"))?;
            hdr.version = version;
            return Ok(hdr);
        }
    }

    // Fallback compact binary header (18 bytes): [DSPR][u16 ver][u16 hz][u32 frames][u32 blue][u32 orange]
    off = 6;
    let tick_rate_hz = read_u16_le(data, &mut off).ok_or("truncated dspr tick_rate")?;
    let frame_count = read_u32_le(data, &mut off).ok_or("truncated dspr frame_count")?;
    let blue_score = read_u32_le(data, &mut off).ok_or("truncated dspr blue_score")?;
    let orange_score = read_u32_le(data, &mut off).ok_or("truncated dspr orange_score")?;
    Ok(DsprHeader {
        version,
        tick_rate_hz,
        frame_count,
        blue_score,
        orange_score,
        map_name: "Stadium_P".into(),
        playlist: "Soccar".into(),
    })
}

/// Human SSL/RLCS kinematic & camera distribution summary.
///
/// **Placeholder:** apart from the file/frame counters, every field of a value produced by
/// [`HumanKinematicDistribution::ssl_rlcs_reference`] or [`extract_human_kinematic_distribution`]
/// is a hard-coded constant that was never measured from replay data. For statistics measured
/// from real replay network frames use [`crate::replay_frames::extract_human_replay_corpus`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HumanKinematicDistribution {
    pub replays_scanned: usize,
    pub dspr_files_scanned: usize,
    pub total_frames_observed: u64,
    pub mean_stick_velocity: f32,
    pub dead_center_dwell: f32,
    pub flick_rise_symmetry: f32,
    pub boost_feather_hz: f32,
    pub cam_toggles_per_min: f32,
    pub car_cam_fraction: f32,
    pub reaction_median_ms: f32,
    pub reaction_lognormal_skew: f32,
    pub tremor_band_hz: (f32, f32),
}

impl HumanKinematicDistribution {
    /// **Unmeasured placeholder constants.** These numbers (stick velocity, dead-center dwell,
    /// boost feather rate, camera toggles, reaction time, tremor band, ...) are hard-coded and
    /// were not computed from any replay; they are not a calibrated human reference and must not
    /// be used as evidence of human-likeness. Measured statistics come from
    /// [`crate::replay_frames::extract_human_replay_corpus`].
    pub fn ssl_rlcs_reference() -> Self {
        Self {
            replays_scanned: 0,
            dspr_files_scanned: 0,
            total_frames_observed: 0,
            mean_stick_velocity: 3.45,
            dead_center_dwell: 0.14,
            flick_rise_symmetry: 0.49,
            boost_feather_hz: 2.8,
            cam_toggles_per_min: 11.5,
            car_cam_fraction: 0.18,
            reaction_median_ms: 112.0,
            reaction_lognormal_skew: 0.68,
            tremor_band_hz: (8.0, 12.0),
        }
    }
}

/// Scan local directories for `.replay` and `.dspr` files and count files / header frame counts.
///
/// **Placeholder:** only `replays_scanned`, `dspr_files_scanned` and `total_frames_observed` are
/// derived from the files (headers only). Every distribution field is copied unchanged from the
/// unmeasured constants of [`HumanKinematicDistribution::ssl_rlcs_reference`]; no replay network
/// data is read. Use [`crate::replay_frames::extract_human_replay_corpus`] for measured values.
pub fn extract_human_kinematic_distribution(search_dirs: &[&Path]) -> HumanKinematicDistribution {
    let mut dist = HumanKinematicDistribution::ssl_rlcs_reference();
    for dir in search_dirs {
        let Ok(rd) = std::fs::read_dir(dir) else {
            continue;
        };
        for entry in rd.flatten() {
            let p = entry.path();
            let ext = p.extension().and_then(|s| s.to_str()).unwrap_or("");
            if ext.eq_ignore_ascii_case("replay") {
                if let Ok(hdr) = parse_rl_replay_header(&p) {
                    dist.replays_scanned += 1;
                    dist.total_frames_observed += hdr.num_frames.unwrap_or(0).max(0) as u64;
                }
            } else if ext.eq_ignore_ascii_case("dspr") {
                if let Ok(hdr) = parse_dspr_header(&p) {
                    dist.dspr_files_scanned += 1;
                    dist.total_frames_observed += hdr.frame_count as u64;
                }
            }
        }
    }
    dist
}
