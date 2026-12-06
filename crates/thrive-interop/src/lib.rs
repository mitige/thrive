#![forbid(unsafe_code)]

//! `thrive-interop`: Strictly offline / local / LAN (`-rlbot`) interoperability crate.
//!
//! - [`FixedGridParityAdapter`]: bridges continuous `EventSimWorld` to `120 Hz` external packets
//!   with exact `rl_to_thrive_vec`, `rl_pyr_to_thrive_rot`, `RL_TO_THRIVE_BOOST_PAD`, and outgoing
//!   `pitch` negation.
//! - Pure-Rust `RLBot` v5 `FlatBuffers` TCP framing & `CorePacket`/`InterfacePacket` codec.
//! - Local/LAN `RLBot` v5 & `despair` JSON-lines TCP/UDP bridges.
//! - Native UE3 `.replay` and `despair` `.dspr` header parsers.
//! - [`parse_replay_frames`]: full `.replay` network-frame decoding (via `boxcars`) into
//!   per-player kinematics / replicated inputs / camera series, with measured
//!   [`HumanReplayStats`] and corpus extraction ([`extract_human_replay_corpus`]).
//!
//! Zero EAC, EOS, or `PsyNet` code or interaction.

pub mod bridge;
pub mod parity_adapter;
pub mod replay;
pub mod replay_frames;
pub mod rlbot_flat;

pub use bridge::{
    BridgeTelemetry, DESPAIR_JSON_MAGIC, DespairLocalUdpBridge, LocalInteropBridge,
    RLBOT_INI_DEFAULT_ADDR, RLBOT_V5_DEFAULT_ADDR, decode_despair_control_json_line,
    decode_despair_framed_json, decode_despair_state_json_line, encode_despair_control_json_line,
    encode_despair_framed_json, encode_despair_state_json_line,
};
pub use parity_adapter::{
    FixedGridParityAdapter, RlBridgeBall, RlBridgeCar, RlBridgeControlFrame, RlBridgeStateFrame,
};
pub use replay::{
    DSPR_MAGIC, DsprHeader, HumanKinematicDistribution, RlReplayHeader, encode_dspr_header,
    extract_human_kinematic_distribution, parse_dspr_header, parse_dspr_header_bytes,
    parse_rl_replay_header, parse_rl_replay_header_bytes,
};
pub use replay_frames::{
    HeaderPlayer, HumanReplayCorpusReport, HumanReplayStats, Measured, PlayerFrame,
    PlayerStatsReport, PlayerTrack, REPLAY_STATS_LIMITATIONS, ReplayFileError, ReplayFileReport,
    ReplayFrameDiagnostics, ReplayFrames, ReplayMeta, ReplayStatsReport, RigidBodySample,
    StatsAccumulator, VelocityScaleCheck, activations_between, analyze_replay_file,
    component_active_from_raw,
    extract_human_replay_corpus, input_byte_to_unit, parse_replay_frames,
};
pub use rlbot_flat::{
    RlBotCoreEvent, RlMatchLaunchConfig, RlMatchPlayerKind, RlMatchPlayerSpec, core_msg,
    decode_core_packet, decode_interface_packet_player_input, decode_rlbot_v5_tcp,
    encode_core_controllable_team_info, encode_core_game_packet, encode_core_ping_request,
    encode_interface_connection_settings, encode_interface_init_complete,
    encode_interface_match_configuration, encode_interface_ping_response,
    encode_interface_player_input, encode_interface_stop_command, encode_rlbot_v5_tcp,
    interface_msg,
};

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{Read, Write};
    use std::net::{SocketAddr, TcpStream};
    use std::time::Duration;
    use thrive_math::{Mat3, Vec3};
    use thrive_motor::{HybridActionIntent, MotorController, TimingMode};
    use thrive_sim::{CarControls, CarState, EventSimWorld, HitboxPreset, Team};

    fn push_ue3_str(buf: &mut Vec<u8>, s: &str) {
        let len = (s.len() + 1) as i32;
        buf.extend_from_slice(&len.to_le_bytes());
        buf.extend_from_slice(s.as_bytes());
        buf.push(0);
    }

    #[test]
    fn fixed_grid_parity_adapter_roundtrip_and_pitch_negation() {
        let mut world = EventSimWorld::new(300.0);
        let mut car = CarState::new(1, Team::Blue, HitboxPreset::Octane);
        car.pos = Vec3::new(1240.0, -2310.0, 410.0);
        car.vel = Vec3::new(-820.0, 1450.0, 220.0);
        car.rot = (Mat3::from_yaw(0.75) * Mat3::from_axis_angle(Vec3::Y, -0.30)).orthonormalize();
        car.ang_vel = Vec3::new(1.4, -2.1, 0.9);
        car.boost = 72.5;
        car.on_ground = false;
        car.has_jumped = true;
        car.can_flip = true;
        world.cars.push(car);
        world.ball.pos = Vec3::new(-512.0, 1024.0, 320.0);
        world.ball.vel = Vec3::new(900.0, -600.0, 150.0);
        world.ball.ang_vel = Vec3::new(-1.1, 2.2, -0.7);
        world.arena.boost_pads[3].is_active = false;
        world.arena.boost_pads[3].respawn_at = 6.5;

        let mut adapter = FixedGridParityAdapter::new(0);
        let frame = RlBridgeStateFrame::from_world(&world, 120, 0);

        // Verify X-reflection and RL_TO_THRIVE_BOOST_PAD mapping (thrive pad 3 <-> RL pad 4)
        assert!((frame.ball.pos[0] - 512.0).abs() < 1e-4);
        assert_eq!((frame.boost_pad_active_bits >> 4) & 1, 0);
        assert_eq!((frame.boost_pad_active_bits >> 3) & 1, 1);

        let mut restored = EventSimWorld::new(300.0);
        adapter.ingest_external_frame(&frame, &mut restored);
        assert!(restored.ball.pos.distance(world.ball.pos) < 1e-3);
        assert!(restored.ball.vel.distance(world.ball.vel) < 1e-3);
        assert!(restored.ball.ang_vel.distance(world.ball.ang_vel) < 1e-3);
        assert!(restored.cars[0].pos.distance(world.cars[0].pos) < 1e-3);
        assert!(
            restored.cars[0]
                .rot
                .angular_distance_rad(&world.cars[0].rot)
                .to_degrees()
                < 1e-3
        );
        assert!(!restored.arena.boost_pads[3].is_active);
        assert!(restored.arena.boost_pads[4].is_active);

        // Verify outgoing pitch negation through MotorController sampling
        let mut motor = MotorController::machine();
        motor.set_intent(
            0.0,
            HybridActionIntent {
                throttle: 1.0,
                steer: 0.4,
                pitch: 0.85, // thrive +pitch (nose down)
                yaw: -0.3,
                roll: 0.5,
                jump: true,
                boost: true,
                handbrake: false,
                ..Default::default()
            },
            TimingMode::Anticipated,
        );
        let out_ctrl = adapter.sample_motor_for_rlbot(&mut motor, &restored, 0, 0);
        assert!((out_ctrl.pitch - (-0.85)).abs() < 1e-5, "outgoing RLBot pitch must be negated");
        assert!((out_ctrl.to_controls().pitch - 0.85).abs() < 1e-5);
    }

    #[test]
    fn rlbot_v5_flatbuffers_codec_and_loopback_tcp_roundtrip() {
        let mut world = EventSimWorld::new_standard_match(1);
        world.blue_score = 2;
        world.orange_score = 1;
        let frame = RlBridgeStateFrame::from_world(&world, 777, 0);

        // Pure FlatBuffers encode -> TCP frame -> decode round-trip
        let fb_gp = encode_core_game_packet(&frame);
        let tcp_gp = encode_rlbot_v5_tcp(&fb_gp).expect("tcp frame");
        let (decoded_slice, consumed) = decode_rlbot_v5_tcp(&tcp_gp).expect("decode tcp");
        assert_eq!(consumed, tcp_gp.len());
        let ev = decode_core_packet(decoded_slice).expect("decode core packet");
        let RlBotCoreEvent::GamePacket(gp_out) = ev else {
            panic!("expected GamePacket");
        };
        assert_eq!(gp_out.tick, 777);
        assert_eq!(gp_out.blue_score, 2);
        assert_eq!(gp_out.orange_score, 1);
        assert_eq!(gp_out.cars.len(), 2);

        // ControllableTeamInfo + PingRequest + PlayerInput + MatchConfiguration + StopCommand
        let cti = encode_core_controllable_team_info(1, &[1, 3]);
        match decode_core_packet(&cti).unwrap() {
            RlBotCoreEvent::ControllableTeamInfo {
                team,
                player_indices,
            } => {
                assert_eq!(team, 1);
                assert_eq!(player_indices, vec![1, 3]);
            }
            _ => panic!("expected ControllableTeamInfo"),
        }

        let ping = encode_core_ping_request(0xCAFE_BABE_1234_5678);
        match decode_core_packet(&ping).unwrap() {
            RlBotCoreEvent::PingRequest { cookie } => assert_eq!(cookie, 0xCAFE_BABE_1234_5678),
            _ => panic!("expected PingRequest"),
        }

        let ctrl_frame = RlBridgeControlFrame::from_controls(
            1,
            CarControls {
                throttle: 1.0,
                steer: -0.25,
                pitch: 0.75,
                yaw: 0.5,
                roll: -0.6,
                jump: true,
                boost: true,
                handbrake: false,
            },
        );
        let fb_pi = encode_interface_player_input(ctrl_frame);
        let (ty, parsed_pi) = decode_interface_packet_player_input(&fb_pi).unwrap();
        assert_eq!(ty, interface_msg::PLAYER_INPUT);
        let parsed_pi = parsed_pi.unwrap();
        assert_eq!(parsed_pi.player_index, 1);
        assert!((parsed_pi.pitch - (-0.75)).abs() < 1e-6);
        assert!(parsed_pi.jump && parsed_pi.boost && !parsed_pi.handbrake);

        let mc = encode_interface_match_configuration(&RlMatchLaunchConfig::offline_1v1_thrive(
            "thrive-elite",
            "thrive/elite",
        ));
        assert!(!mc.is_empty());
        assert!(!encode_interface_stop_command(false).is_empty());

        // Live loopback TCP round-trip (RLBot v5 FlatBuffers + despair JSON-lines)
        let bind: SocketAddr = "127.0.0.1:0".parse().unwrap();
        let (bridge, addr) = LocalInteropBridge::listen(bind, "thrive/test").expect("listen");

        let mut peer = TcpStream::connect(addr).expect("connect loopback");
        peer.set_read_timeout(Some(Duration::from_millis(500))).unwrap();
        // Send GamePacket over RLBot v5 TCP framing
        peer.write_all(&tcp_gp).unwrap();

        let mut got_frame = None;
        for _ in 0..80 {
            if let Some(f) = bridge.try_recv_state() {
                got_frame = Some(f);
                break;
            }
            std::thread::sleep(Duration::from_millis(5));
        }
        let got_frame = got_frame.expect("bridge received RLBot v5 GamePacket");
        assert_eq!(got_frame.tick, 777);

        // Send controls back and verify RLBot v5 PlayerInput received on peer
        bridge.send_controls(
            0,
            CarControls {
                throttle: 0.9,
                pitch: 0.5,
                boost: true,
                ..Default::default()
            },
        );
        let mut rx_buf = Vec::new();
        let mut tmp = [0u8; 512];
        let mut saw_player_input = false;
        for _ in 0..40 {
            if let Ok(n) = peer.read(&mut tmp)
                && n > 0
            {
                rx_buf.extend_from_slice(&tmp[..n]);
                while let Some((payload, used)) = decode_rlbot_v5_tcp(&rx_buf) {
                    if let Some((interface_msg::PLAYER_INPUT, Some(pi))) =
                        decode_interface_packet_player_input(payload)
                    {
                        assert!((pi.pitch - (-0.5)).abs() < 1e-5);
                        assert!(pi.boost);
                        saw_player_input = true;
                    }
                    rx_buf.drain(..used);
                }
                if saw_player_input {
                    break;
                }
            }
        }
        assert!(saw_player_input, "peer must receive RLBot v5 PlayerInput with negated pitch");
        println!(
            "[interop] RLBot v5 TCP loopback OK | protocol={} frames_rx={} controls_tx={}",
            bridge.telemetry().wire_protocol,
            bridge.telemetry().frames_rx,
            bridge.telemetry().controls_tx
        );
    }

    #[test]
    fn despair_json_lines_and_udp_bridge_roundtrip() {
        let world = EventSimWorld::new_standard_match(1);
        let frame = RlBridgeStateFrame::from_world(&world, 42, 0);

        // JSON-lines + 0x4453 framed JSON
        let line = encode_despair_state_json_line(&frame).unwrap();
        let back = decode_despair_state_json_line(&line).unwrap();
        assert_eq!(back.tick, 42);
        let framed = encode_despair_framed_json(&line).unwrap();
        let (inner, used) = decode_despair_framed_json(&framed).unwrap();
        assert_eq!(used, framed.len());
        assert_eq!(decode_despair_state_json_line(inner).unwrap().tick, 42);

        // Local loopback UDP round-trip
        let a = DespairLocalUdpBridge::bind("127.0.0.1:0".parse().unwrap()).unwrap();
        let b = DespairLocalUdpBridge::bind("127.0.0.1:0".parse().unwrap()).unwrap();
        a.send_state(b.local_addr().unwrap(), &frame).unwrap();
        let mut got = None;
        for _ in 0..30 {
            if let Some((f, _)) = b.try_recv_state() {
                got = Some(f);
                break;
            }
            std::thread::sleep(Duration::from_millis(2));
        }
        assert_eq!(got.expect("udp frame").tick, 42);
    }

    #[test]
    fn native_replay_and_dspr_header_parsers() {
        // 1. Construct synthetic UE3 Rocket League `.replay` header
        let mut body = Vec::new();
        body.extend_from_slice(&868u32.to_le_bytes()); // engine_version
        body.extend_from_slice(&28u32.to_le_bytes()); // licensee_version
        body.extend_from_slice(&10u32.to_le_bytes()); // net_version
        push_ue3_str(&mut body, "TAGame.Replay_Soccar_TA");

        // Property: MapName (StrProperty)
        push_ue3_str(&mut body, "MapName");
        push_ue3_str(&mut body, "StrProperty");
        body.extend_from_slice(&14u32.to_le_bytes());
        body.extend_from_slice(&0u32.to_le_bytes());
        push_ue3_str(&mut body, "Stadium_P");

        // Property: PlayerName (StrProperty)
        push_ue3_str(&mut body, "PlayerName");
        push_ue3_str(&mut body, "StrProperty");
        body.extend_from_slice(&12u32.to_le_bytes());
        body.extend_from_slice(&0u32.to_le_bytes());
        push_ue3_str(&mut body, "thrive-ssl");

        // Property: Team0Score (IntProperty)
        push_ue3_str(&mut body, "Team0Score");
        push_ue3_str(&mut body, "IntProperty");
        body.extend_from_slice(&4u32.to_le_bytes());
        body.extend_from_slice(&0u32.to_le_bytes());
        body.extend_from_slice(&4i32.to_le_bytes());

        // Property: Team1Score (IntProperty)
        push_ue3_str(&mut body, "Team1Score");
        push_ue3_str(&mut body, "IntProperty");
        body.extend_from_slice(&4u32.to_le_bytes());
        body.extend_from_slice(&0u32.to_le_bytes());
        body.extend_from_slice(&2i32.to_le_bytes());

        // Property: RecordFPS (FloatProperty)
        push_ue3_str(&mut body, "RecordFPS");
        push_ue3_str(&mut body, "FloatProperty");
        body.extend_from_slice(&4u32.to_le_bytes());
        body.extend_from_slice(&0u32.to_le_bytes());
        body.extend_from_slice(&30.0f32.to_bits().to_le_bytes());

        // Terminator "None"
        push_ue3_str(&mut body, "None");

        let mut replay_bytes = Vec::new();
        replay_bytes.extend_from_slice(&(body.len() as u32).to_le_bytes()); // header_size
        replay_bytes.extend_from_slice(&0u32.to_le_bytes()); // header_crc
        replay_bytes.extend_from_slice(&body);

        let hdr = parse_rl_replay_header_bytes("ssl_match.replay", &replay_bytes)
            .expect("parse .replay header");
        assert_eq!(hdr.engine_version, 868);
        assert_eq!(hdr.licensee_version, 28);
        assert_eq!(hdr.net_version, Some(10));
        assert_eq!(hdr.label, "TAGame.Replay_Soccar_TA");
        assert_eq!(hdr.map_name.as_deref(), Some("Stadium_P"));
        assert_eq!(hdr.player_name.as_deref(), Some("thrive-ssl"));
        assert_eq!(hdr.team0_score, Some(4));
        assert_eq!(hdr.team1_score, Some(2));
        assert_eq!(hdr.record_fps, Some(30.0));

        // 2. `.dspr` JSON-header and compact binary-header round-trips
        let dspr = DsprHeader {
            version: 1,
            tick_rate_hz: 30,
            frame_count: 9000,
            blue_score: 5,
            orange_score: 3,
            map_name: "Stadium_P".into(),
            playlist: "Ranked2v2".into(),
        };
        let encoded = encode_dspr_header(&dspr).expect("encode .dspr");
        let parsed = parse_dspr_header_bytes(&encoded).expect("parse .dspr json");
        assert_eq!(parsed, dspr);

        let mut bin_dspr = Vec::new();
        bin_dspr.extend_from_slice(&DSPR_MAGIC);
        bin_dspr.extend_from_slice(&1u16.to_le_bytes());
        bin_dspr.extend_from_slice(&120u16.to_le_bytes());
        bin_dspr.extend_from_slice(&3600u32.to_le_bytes());
        bin_dspr.extend_from_slice(&3u32.to_le_bytes());
        bin_dspr.extend_from_slice(&1u32.to_le_bytes());
        let parsed_bin = parse_dspr_header_bytes(&bin_dspr).expect("parse .dspr binary");
        assert_eq!(parsed_bin.tick_rate_hz, 120);
        assert_eq!(parsed_bin.frame_count, 3600);
        assert_eq!(parsed_bin.blue_score, 3);
        assert_eq!(parsed_bin.orange_score, 1);

        println!(
            "[interop] .replay parsed ({:?} {} vs {}) + .dspr parsed ({} frames @ {} Hz)",
            hdr.map_name,
            hdr.team0_score.unwrap_or(0),
            hdr.team1_score.unwrap_or(0),
            parsed.frame_count,
            parsed.tick_rate_hz
        );
    }
}
