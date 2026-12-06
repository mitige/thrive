//! `thrive play`: offline `-rlbot` `RLBot` v5 & LAN `despair` playability.

use anyhow::{Context, Result, anyhow, ensure};
use std::io::{Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::path::Path;
use std::sync::Arc;
use std::time::{Duration, Instant};
use thrive_brain::{
    ACTOR_OUT, BrainInputBatch, D_MODEL, GpuBrain, InferScratch, MergedLoopWeights, PrecisionMode,
    decode_actor_output, load_bf16_checkpoint,
};
use thrive_cuda::CudaEnv;
use thrive_interop::{
    FixedGridParityAdapter, LocalInteropBridge, RlBotCoreEvent, RlBridgeStateFrame,
    decode_core_packet, decode_despair_control_json_line, decode_despair_state_json_line,
    decode_interface_packet_player_input, decode_rlbot_v5_tcp, encode_core_game_packet,
    encode_despair_control_json_line, encode_despair_state_json_line,
    encode_interface_player_input, encode_rlbot_v5_tcp,
};
use thrive_kernels::KernelBank;
use thrive_math::SplitMix64;
use thrive_motor::{MotorController, TimingMode};
use thrive_obs::{ObsContext, build_canonical_observation, perceived_homeostatic_drives};
use thrive_sim::EventSimWorld;
use thrive_vision::{ActiveVisionInput, VisionSystem};

// =========================================================================
// 4. Offline `-rlbot` RLBot v5 & LAN `despair` Playability (`thrive play`)
// =========================================================================

pub fn run_play_cmd(
    ordinal: usize,
    checkpoint: &Path,
    mode: &str,
    addr: &str,
    car_index: usize,
    k_passes: usize,
    self_test: bool,
) -> Result<()> {
    let env = Arc::new(CudaEnv::new_required(ordinal)?);
    let kernels = KernelBank::new(&env)?;
    let mut brain = GpuBrain::new_random(&env, &kernels, 0x91A7, PrecisionMode::Bf16TensorCore)?;
    let (loaded_params, meta) = load_bf16_checkpoint(&env, &kernels, checkpoint)?;
    brain.params = loaded_params;
    let mut merged = MergedLoopWeights::new(&env)?;
    merged.refresh_from_brain(&env, &kernels, &brain, k_passes)?;
    let mut scratch = InferScratch::new(&env, 1)?;
    let mut adapter = FixedGridParityAdapter::new(car_index as u32);
    let mut vision = VisionSystem::elite(0xE117_91A7);
    let mut motor = MotorController::elite(0xE117_A070);
    let mut world = EventSimWorld::new_standard_match(2);
    let mut z_state = [0.0_f32; D_MODEL];
    let mut cam_in = ActiveVisionInput::default();
    let mut rng = SplitMix64::new(0x91A7_55AA);

    println!(
        "=== thrive play ({mode}) | ckpt={} (sha={}.., Profile::elite() 110° FOV, zero EAC/PsyNet) ===",
        checkpoint.display(),
        &meta.weights_sha256[..16.min(meta.weights_sha256.len())]
    );

    let mut last_decision_time: Option<f64> = None;
    let decision_period = 8.0 / 120.0; // 15 Hz cognitive decision cadence; 120 Hz motor execution
    let mut step_frame = |frame: &RlBridgeStateFrame,
                          active_car_index: usize,
                          force_decide: bool|
     -> Result<thrive_interop::RlBridgeControlFrame> {
        let prev_time = world.time;
        adapter.ingest_external_frame(frame, &mut world);
        if world.time + 1e-4 < prev_time {
            // Reset recurrent state cleanly on match restart / kickoff rewind.
            z_state.fill(0.0);
            last_decision_time = None;
        }
        let ego_id = (active_car_index + 1) as u32;
        let elapsed = last_decision_time
            .map(|lt| (world.time - lt).max(0.0))
            .unwrap_or(decision_period);
        if force_decide || last_decision_time.is_none() || elapsed + 1e-4 >= decision_period {
            let dt = if elapsed > 1e-4 {
                elapsed.clamp(1.0 / 120.0, 0.25)
            } else {
                decision_period
            };
            let pv = vision.observe(&world, ego_id, cam_in, dt);
            let mut ctx = ObsContext::default();
            ctx.dt_event_secs = dt as f32;
            ctx.prev_motor_spline = motor.prev_motor_spline_features();
            ctx.camera_triplet = pv.camera_triplet;
            ctx.homeostatic_drives = perceived_homeostatic_drives(&world, ego_id, Some(&pv));
            let obs = build_canonical_observation(&world, ego_id, Some(&pv), &ctx);
            let batch = BrainInputBatch::from_observations(&env, &[obs.clone()], &z_state, &[dt as f32])?;
            brain.forward_infer_merged(&env, &kernels, &merged, &batch, k_passes, false, &mut scratch)?;
            let ag = env.stream.clone_dtoh(&scratch.actor_g_out)?;
            let zn = env.stream.clone_dtoh(&scratch.z_t)?;
            z_state.copy_from_slice(&zn[..D_MODEL]);
            let car_opt = world.cars.iter().find(|c| c.id == ego_id);
            let dec = decode_actor_output(&ag[..ACTOR_OUT], obs.mirror_x, car_opt, false, &mut rng);
            cam_in = ActiveVisionInput {
                ball_cam_toggle: dec.intent.ball_cam_toggle,
                swivel_x: dec.intent.swivel_x,
                look_back: dec.intent.look_back,
            };
            motor.set_intent(world.time, dec.intent, TimingMode::Anticipated);
            last_decision_time = Some(world.time);
        }
        Ok(adapter.sample_motor_for_rlbot(&mut motor, &world, active_car_index, active_car_index as u32))
    };

    if self_test {
        // 1. Offline RLBot v5 FlatBuffers TCP loopback test (100% local, zero EAC/PsyNet!)
        let listener = TcpListener::bind("127.0.0.1:0")?;
        let bind_addr = listener.local_addr()?;
        let srv = std::thread::spawn(move || -> Result<usize> {
            let (mut s, _) = listener.accept()?;
            let mut w = EventSimWorld::new_standard_match(2);
            let mut replies = 0usize;
            for tick in 0..30u64 {
                let frame = RlBridgeStateFrame::from_world(&w, tick, 0);
                let pkt = encode_rlbot_v5_tcp(&encode_core_game_packet(&frame))
                    .ok_or_else(|| anyhow!("rlbot tcp encode failed"))?;
                s.write_all(&pkt)?;
                let mut hdr = [0u8; 2];
                s.read_exact(&mut hdr)?;
                let len = u16::from_be_bytes(hdr) as usize;
                let mut body = vec![0u8; len];
                s.read_exact(&mut body)?;
                let (_msg_t, ctrl_opt) = decode_interface_packet_player_input(&body)
                    .ok_or_else(|| anyhow!("rlbot player input decode failed"))?;
                let ctrl = ctrl_opt.ok_or_else(|| anyhow!("missing control frame in rlbot packet"))?;
                ensure!(ctrl.throttle.is_finite() && ctrl.steer.is_finite());
                w.step_fixed_parity_120hz(&[ctrl.to_controls(); 4]);
                replies += 1;
            }
            Ok(replies)
        });
        let mut client = TcpStream::connect(bind_addr)?;
        let t0 = Instant::now();
        let mut rx_buf = Vec::new();
        let mut tmp = [0u8; 4096];
        let mut handled = 0usize;
        while handled < 30 {
            let n = client.read(&mut tmp)?;
            if n == 0 {
                break;
            }
            rx_buf.extend_from_slice(&tmp[..n]);
            while let Some((payload, consumed)) = decode_rlbot_v5_tcp(&rx_buf) {
                let ev = decode_core_packet(payload)
                    .ok_or_else(|| anyhow!("rlbot core packet decode failed"))?;
                rx_buf.drain(..consumed);
                if let RlBotCoreEvent::GamePacket(gp) = ev {
                    let out = step_frame(&gp, car_index, true)?;
                    let reply = encode_rlbot_v5_tcp(&encode_interface_player_input(out))
                        .ok_or_else(|| anyhow!("rlbot tcp reply encode failed"))?;
                    client.write_all(&reply)?;
                    handled += 1;
                }
            }
        }
        let srv_ok = srv.join().map_err(|_| anyhow!("rlbot self-test thread panic"))??;
        let rlbot_ms = t0.elapsed().as_secs_f64() * 1e3 / handled.max(1) as f64;

        // 2. Offline LAN `despair` JSON-lines bridge loopback test
        let mut w_d = EventSimWorld::new_standard_match(2);
        let t1 = Instant::now();
        for tick in 0..30u64 {
            let frame = RlBridgeStateFrame::from_world(&w_d, tick, 0);
            let line = encode_despair_state_json_line(&frame)?;
            let dec_frame = decode_despair_state_json_line(&line)?;
            let out = step_frame(&dec_frame, car_index, true)?;
            let cline = encode_despair_control_json_line(&out)?;
            let dec_c = decode_despair_control_json_line(&cline)?;
            ensure!(dec_c.throttle.is_finite());
            w_d.step_fixed_parity_120hz(&[dec_c.to_controls(); 4]);
        }
        let despair_ms = t1.elapsed().as_secs_f64() * 1e3 / 30.0;
        println!(
            "  [Playability Self-Test PASS] RLBot v5 FlatBuffers TCP: {srv_ok}/30 frames ({rlbot_ms:.2} ms/step) | LAN despair JSON-lines: 30/30 frames ({despair_ms:.2} ms/step)"
        );
        return Ok(());
    }

    // Live connection mode via `LocalInteropBridge` (performs full RLBot v5 ConnectionSettings /
    // InitComplete handshake, PingRequest replies, ControllableTeamInfo assignment, and auto-detect
    // LAN despair framing; strictly local/LAN, zero EAC/PsyNet).
    let sock_addr: SocketAddr = addr
        .parse()
        .with_context(|| format!("Invalid socket address {addr}"))?;
    let agent_id = format!("thrive/{}", &meta.weights_sha256[..12.min(meta.weights_sha256.len())]);
    let bridge = match mode {
        "rlbot" => LocalInteropBridge::connect_rlbot_v5(sock_addr, &agent_id)
            .with_context(|| format!("Failed to connect to local RLBot v5 endpoint at {sock_addr}"))?,
        "listen" => {
            let (b, bound) = LocalInteropBridge::listen(sock_addr, &agent_id)
                .with_context(|| format!("Failed to listen on local bridge endpoint {sock_addr}"))?;
            println!("  [thrive play] listening on {bound} (auto rlbot-v5 / despair-json)");
            b
        }
        _ => LocalInteropBridge::connect_despair_json(sock_addr, &agent_id)
            .with_context(|| format!("Failed to connect to LAN despair bridge at {sock_addr}"))?,
    };
    while mode == "listen" || bridge.is_connected() {
        let mut latest: Option<RlBridgeStateFrame> = None;
        while let Some(gp) = bridge.try_recv_state() {
            latest = Some(gp);
        }
        if let Some(gp) = latest {
            let assigned = bridge
                .telemetry()
                .assigned_player_index
                .map(|i| i as usize)
                .unwrap_or(car_index);
            let out = step_frame(&gp, assigned, false)?;
            // `send_controls` expects right-handed thrive-sim controls (it handles outgoing pitch negation).
            bridge.send_controls(assigned as u32, out.to_controls());
        } else {
            std::thread::sleep(Duration::from_millis(1));
        }
    }
    Ok(())
}
