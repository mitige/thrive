//! Real-replay tests for the network-frame extractor. Fixtures and their provenance:
//! `tests/fixtures/PROVENANCE.md`.

use std::path::{Path, PathBuf};
use thrive_interop::{
    HumanReplayStats, Measured, ReplayFrames, activations_between, extract_human_replay_corpus,
    input_byte_to_unit, parse_replay_frames,
};

/// (file name, SHA-256 recorded in PROVENANCE.md)
const FIXTURES: &[(&str, &str)] = &[
    (
        "AcceptedHonorDuel.replay",
        "547d49f32310f14194c34612031745e95c238f77e7688ad0bc62091c694a138f",
    ),
    (
        "00bb.replay",
        "999cc381fa29dad9c002e0a0f0e6c494a1019f441a1dff6f497f2baa7fc646b9",
    ),
];

fn fixture_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests").join("fixtures")
}

fn load(name: &str) -> Vec<u8> {
    let p = fixture_dir().join(name);
    std::fs::read(&p).unwrap_or_else(|e| panic!("read fixture {}: {e}", p.display()))
}

fn fmt(m: &Measured) -> String {
    match m.value {
        Some(v) => format!("{v:.3} (n={})", m.samples),
        None => format!("None (n={})", m.samples),
    }
}

fn print_stats(label: &str, s: &HumanReplayStats) {
    println!(
        "  [{label}] car_time={:.1}s frames={} | steer_chg={} thr_chg={} |dsteer|/s={} \
         |dthr|/s={} dead_center={} thr_neutral={} handbrake={} | boost_active={} \
         boost_press_hz={} jumps/min={} dj/min={} dodges/min={} | ballcam={} ballcam_tog/min={} \
         swivel_flag={} cam_offcenter={} behind={} | frame_hz={} rb_hz={} steer_upd_hz={} \
         thr_upd_hz={} | speed mean={} p50={} p90={} sleeping={} | elevated_z30={} airborne_heur={}",
        s.car_time_s,
        s.car_frames,
        fmt(&s.steer_change_rate_hz),
        fmt(&s.throttle_change_rate_hz),
        fmt(&s.mean_abs_steer_rate_per_s),
        fmt(&s.mean_abs_throttle_rate_per_s),
        fmt(&s.steer_dead_center_fraction),
        fmt(&s.throttle_neutral_fraction),
        fmt(&s.handbrake_fraction),
        fmt(&s.boost_active_fraction),
        fmt(&s.boost_press_rate_hz),
        fmt(&s.jumps_per_min),
        fmt(&s.double_jumps_per_min),
        fmt(&s.dodges_per_min),
        fmt(&s.ball_cam_fraction),
        fmt(&s.ball_cam_toggles_per_min),
        fmt(&s.swivel_fraction),
        fmt(&s.camera_offcenter_fraction),
        fmt(&s.behind_view_fraction),
        fmt(&s.replay_frame_rate_hz),
        fmt(&s.car_rb_update_rate_hz),
        fmt(&s.steer_update_rate_hz),
        fmt(&s.throttle_update_rate_hz),
        fmt(&s.speed_mean_uu_s),
        fmt(&s.speed_p50_uu_s),
        fmt(&s.speed_p90_uu_s),
        s.sleeping_rb_frames,
        fmt(&s.elevated_z30_fraction),
        fmt(&s.airborne_fraction_heuristic),
    );
}

fn assert_fraction(name: &str, m: &Measured) {
    if let Some(v) = m.value {
        assert!((0.0..=1.0).contains(&v), "{name} = {v} outside [0,1]");
    }
}

fn check_replay(name: &str, rf: &ReplayFrames) {
    let n = rf.times.len();
    assert!(n > 1000, "{name}: only {n} network frames");
    assert_eq!(rf.deltas.len(), n);
    assert_eq!(rf.ball.len(), n);
    assert!(rf.times.windows(2).all(|w| w[1] >= w[0]), "{name}: frame times not monotonic");
    // Header NumFrames must agree with the decoded network stream.
    if let Some(hn) = rf.meta.header_num_frames {
        assert_eq!(usize::try_from(hn).ok(), Some(n), "{name}: header NumFrames {hn} != {n}");
    }

    // Actor linkage: >= 2 players with non-empty car trajectories, on both teams.
    let drivers: Vec<_> = rf.players_with_cars().collect();
    assert!(drivers.len() >= 2, "{name}: {} players with cars", drivers.len());
    for p in &drivers {
        assert_eq!(p.frames.len(), n);
        assert!(p.trajectory_len() > 0, "{name}: empty trajectory for {:?}", p.name);
        assert!(p.name.is_some(), "{name}: player without a name");
    }
    let teams: std::collections::BTreeSet<_> = drivers.iter().filter_map(|p| p.team).collect();
    assert_eq!(teams.len(), 2, "{name}: teams found {teams:?}");

    // Inputs within [-1, 1] and consistent with their raw bytes; some steering observed.
    let mut steer_samples = 0usize;
    for p in &drivers {
        for f in &p.frames {
            for (v, raw) in [(f.steer, f.steer_raw), (f.throttle, f.throttle_raw)] {
                if let Some(v) = v {
                    assert!((-1.0..=1.0).contains(&v), "{name}: input {v} out of range");
                    assert_eq!(Some(v), raw.map(input_byte_to_unit));
                }
            }
            steer_samples += usize::from(f.steer.is_some());
            if let Some(b) = f.boost_amount {
                assert!((0.0..=1.0).contains(&b));
            }
            if let Some(rb) = &f.car {
                assert!(rb.location.iter().all(|c| c.is_finite()));
                if let Some(q) = rb.rotation {
                    let norm = q.iter().map(|c| c * c).sum::<f32>().sqrt();
                    assert!((norm - 1.0).abs() < 0.01, "{name}: quaternion norm {norm}");
                }
            }
        }
    }
    assert!(steer_samples > n, "{name}: too few steer samples ({steer_samples})");

    // Ball trajectory exists for most of the replay.
    let ball_frames = rf.ball.iter().filter(|b| b.is_some()).count();
    assert!(ball_frames * 2 > n, "{name}: ball known in only {ball_frames}/{n} frames");

    // Linear-velocity scale cross-check against finite differences of position.
    let vc = rf.velocity_scale_check().expect("velocity scale check samples");
    assert!(vc.samples > 1000, "{name}: {} velocity-check samples", vc.samples);
    assert!(
        (0.8..=1.25).contains(&vc.median_ratio),
        "{name}: |dx/dt|/|v| median {}",
        vc.median_ratio
    );

    println!(
        "== {name}: map={:?} match_type={:?} team_size={:?} playlist_id={:?} net_version={:?} \
         build={:?} frames={n} duration={:.1}s players_with_cars={} ball_frames={ball_frames} \
         velocity_check(median |dx/dt|/|v|)={:.3} (n={})",
        rf.meta.map_name,
        rf.meta.match_type,
        rf.meta.team_size,
        rf.meta.playlist_id,
        rf.meta.net_version,
        rf.meta.build_version,
        rf.duration_s().unwrap_or(f64::NAN),
        drivers.len(),
        vc.median_ratio,
        vc.samples,
    );
    println!(
        "   tracked attributes not seen: {:?}",
        rf.diagnostics.tracked_attributes_not_seen
    );
    println!(
        "   diagnostics: hidden_car_frames={} car_frames_unlinked={} car_pri_conflict_frames={} \
         component_frames_unlinked={} camera_frames_unlinked={} multi_ball_frames={}",
        rf.diagnostics.hidden_car_frames,
        rf.diagnostics.car_frames_unlinked,
        rf.diagnostics.car_pri_conflict_frames,
        rf.diagnostics.component_frames_unlinked,
        rf.diagnostics.camera_frames_unlinked,
        rf.diagnostics.multi_ball_frames,
    );
}

#[test]
fn fixtures_parse_link_and_report_stats() {
    for (name, _) in FIXTURES {
        let rf = parse_replay_frames(&load(name)).expect("parse fixture");
        check_replay(name, &rf);
        let report = HumanReplayStats::from_frames(&rf);
        assert_eq!(report.players.len(), rf.players_with_cars().count());
        for p in &report.players {
            print_stats(
                &format!("{} team={:?} bot={:?}", p.name.as_deref().unwrap_or("?"), p.team, p.is_bot),
                &p.stats,
            );
        }
        let s = &report.aggregate;
        print_stats("AGGREGATE non-bot", s);
        for (k, m) in [
            ("steer_dead_center_fraction", &s.steer_dead_center_fraction),
            ("throttle_neutral_fraction", &s.throttle_neutral_fraction),
            ("handbrake_fraction", &s.handbrake_fraction),
            ("boost_active_fraction", &s.boost_active_fraction),
            ("ball_cam_fraction", &s.ball_cam_fraction),
            ("swivel_fraction", &s.swivel_fraction),
            ("camera_offcenter_fraction", &s.camera_offcenter_fraction),
            ("behind_view_fraction", &s.behind_view_fraction),
            ("elevated_z30_fraction", &s.elevated_z30_fraction),
            ("airborne_fraction_heuristic", &s.airborne_fraction_heuristic),
        ] {
            assert_fraction(k, m);
        }
        // Core channels must be measured (not None) on these real online games.
        for (k, m) in [
            ("steer_change_rate_hz", &s.steer_change_rate_hz),
            ("mean_abs_steer_rate_per_s", &s.mean_abs_steer_rate_per_s),
            ("boost_active_fraction", &s.boost_active_fraction),
            ("jumps_per_min", &s.jumps_per_min),
            ("ball_cam_fraction", &s.ball_cam_fraction),
            ("speed_p50_uu_s", &s.speed_p50_uu_s),
        ] {
            assert!(m.value.is_some() && m.samples > 0, "{name}: {k} not measured");
        }
    }
}

#[test]
fn corpus_extraction_over_fixture_dir() {
    let dir = fixture_dir();
    let report = extract_human_replay_corpus(&[dir.as_path()]).expect("corpus");
    assert_eq!(report.files_found, FIXTURES.len());
    assert_eq!(report.files_parsed, FIXTURES.len());
    assert!(report.skipped.is_empty(), "skipped: {:?}", report.skipped);
    for (name, sha) in FIXTURES {
        let f = report
            .files
            .iter()
            .find(|f| f.path.ends_with(name))
            .unwrap_or_else(|| panic!("{name} missing from report"));
        assert_eq!(&f.sha256, sha, "{name}: sha256 differs from PROVENANCE.md");
        assert!(f.player_count >= 2);
        println!(
            "corpus file {name}: sha256={} players={} map={:?} playlist_id={:?}",
            f.sha256, f.player_count, f.meta.map_name, f.meta.playlist_id
        );
    }
    print_stats("CORPUS AGGREGATE", &report.aggregate);
    assert!(!report.limitations.is_empty());
    // The JSON report must serialise (no NaN/inf leaks into numbers).
    let json = serde_json::to_string(&report).expect("serialise report");
    assert!(json.len() > 1000);
}

#[test]
fn malformed_input_returns_err_without_panicking() {
    assert!(parse_replay_frames(&[]).is_err());
    assert!(parse_replay_frames(b"definitely not a rocket league replay").is_err());
    let noise: Vec<u8> = (0u32..4096).map(|i| (i.wrapping_mul(2_654_435_761) >> 13) as u8).collect();
    assert!(parse_replay_frames(&noise).is_err());

    let good = load(FIXTURES[0].0);
    for cut in [16, 1024, good.len() / 3, good.len() / 2, good.len() - 7] {
        assert!(parse_replay_frames(&good[..cut]).is_err(), "truncated at {cut} parsed");
    }
    // Corrupted network data: the content CRC no longer matches, so boxcars must reject it if
    // the decoder trips over the change; either way the call must return without panicking.
    let mut flipped = good.clone();
    let mid = flipped.len() / 2;
    for b in &mut flipped[mid..mid + 64] {
        *b ^= 0xA5;
    }
    let _ = parse_replay_frames(&flipped);
}

#[test]
fn corpus_lists_unparseable_files_instead_of_dropping_them() {
    let dir = std::env::temp_dir().join(format!("thrive-interop-badreplay-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("mkdir");
    let bad = dir.join("broken.replay");
    std::fs::write(&bad, b"not a replay").expect("write");
    std::fs::write(dir.join("ignored.txt"), b"x").expect("write");
    let report = extract_human_replay_corpus(&[dir.as_path()]).expect("corpus");
    let _ = std::fs::remove_dir_all(&dir);
    assert_eq!(report.files_found, 1);
    assert_eq!(report.files_parsed, 0);
    assert_eq!(report.skipped.len(), 1);
    assert!(report.skipped[0].path.ends_with("broken.replay"));
    assert!(report.skipped[0].sha256.is_some());
    assert!(report.aggregate.steer_change_rate_hz.value.is_none());
    assert!(extract_human_replay_corpus(&[Path::new("/nonexistent/thrive/replays")]).is_err());
}

#[test]
fn input_mapping_and_activation_counting() {
    assert_eq!(input_byte_to_unit(0), -1.0);
    assert_eq!(input_byte_to_unit(128), 0.0);
    assert_eq!(input_byte_to_unit(255), 1.0);
    // Counter 3 (active) -> 7 (active): activations at 5 and 7.
    assert_eq!(activations_between((Some(true), Some(3)), (Some(true), Some(7))), 2);
    // Counter 2 (inactive) -> 3 (active): one activation.
    assert_eq!(activations_between((Some(false), Some(2)), (Some(true), Some(3))), 1);
    // Unchanged counter: none.
    assert_eq!(activations_between((Some(true), Some(9)), (Some(true), Some(9))), 0);
    // Counter unknown before (never replicated): fall back to edge.
    assert_eq!(activations_between((Some(false), None), (Some(true), Some(5))), 1);
    // Counter reset (new value smaller): edge fallback.
    assert_eq!(activations_between((Some(false), Some(10)), (Some(true), Some(1))), 1);
}
