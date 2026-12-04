//! Strictly offline / local / LAN TCP & UDP bridges for `RLBot` v5 `FlatBuffers` (`-rlbot`)
//! and `despair` local/LAN JSON-lines interop. Zero EAC / EOS / `PsyNet` code or interaction.

use crate::parity_adapter::{RlBridgeControlFrame, RlBridgeStateFrame};
use crate::rlbot_flat::{
    RlBotCoreEvent, RlMatchLaunchConfig, decode_core_packet, decode_rlbot_v5_tcp,
    encode_interface_connection_settings, encode_interface_init_complete,
    encode_interface_match_configuration, encode_interface_ping_response,
    encode_interface_player_input, encode_interface_stop_command, encode_rlbot_v5_tcp,
};
use socket2::{Domain, Protocol, Socket, Type};
use std::io::{Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream, UdpSocket};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, RwLock, mpsc};
use std::thread::{self, JoinHandle};
use std::time::Duration;
use thrive_sim::CarControls;

/// Official local `RLBot` v5 `RLBotServer` default loopback address (`-rlbot` offline only).
pub const RLBOT_V5_DEFAULT_ADDR: &str = "127.0.0.1:23234";

/// Official local `DefaultRLBot.ini` loopback address (`-rlbot` offline only).
pub const RLBOT_INI_DEFAULT_ADDR: &str = "127.0.0.1:50000";

/// `despair` JSON-over-framed-TCP extension header (`"DS"` = `0x4453`).
pub const DESPAIR_JSON_MAGIC: [u8; 2] = [0x44, 0x53];

/// Encode a `despair` JSON-lines state frame (`{...}\n`).
pub fn encode_despair_state_json_line(frame: &RlBridgeStateFrame) -> anyhow::Result<Vec<u8>> {
    let mut v = serde_json::to_vec(frame)?;
    v.push(b'\n');
    Ok(v)
}

/// Decode one `despair` JSON-lines state frame.
pub fn decode_despair_state_json_line(line: &[u8]) -> anyhow::Result<RlBridgeStateFrame> {
    Ok(serde_json::from_slice(line)?)
}

/// Encode a `despair` JSON-lines control frame (`{...}\n`).
pub fn encode_despair_control_json_line(ctrl: &RlBridgeControlFrame) -> anyhow::Result<Vec<u8>> {
    let mut v = serde_json::to_vec(ctrl)?;
    v.push(b'\n');
    Ok(v)
}

/// Decode one `despair` JSON-lines control frame.
pub fn decode_despair_control_json_line(line: &[u8]) -> anyhow::Result<RlBridgeControlFrame> {
    Ok(serde_json::from_slice(line)?)
}

/// Encode a `despair` `0x4453`-framed JSON packet: `[0x44, 0x53][u16 BE len][json]`.
pub fn encode_despair_framed_json(json_payload: &[u8]) -> Option<Vec<u8>> {
    let len = u16::try_from(json_payload.len()).ok()?;
    let mut out = Vec::with_capacity(4 + json_payload.len());
    out.extend_from_slice(&DESPAIR_JSON_MAGIC);
    out.extend_from_slice(&len.to_be_bytes());
    out.extend_from_slice(json_payload);
    Some(out)
}

/// Decode a `despair` `0x4453`-framed JSON packet, returning `(payload, consumed)`.
pub fn decode_despair_framed_json(buf: &[u8]) -> Option<(&[u8], usize)> {
    if buf.len() < 4 || buf[0] != DESPAIR_JSON_MAGIC[0] || buf[1] != DESPAIR_JSON_MAGIC[1] {
        return None;
    }
    let len = u16::from_be_bytes([buf[2], buf[3]]) as usize;
    if buf.len() < 4 + len {
        return None;
    }
    Some((&buf[4..4 + len], 4 + len))
}

#[derive(Debug, Clone)]
enum OutboundCommand {
    Controls(RlBridgeControlFrame),
    StartMatch(RlMatchLaunchConfig),
    StopMatch { shutdown_server: bool },
}

#[derive(Debug, Clone, Default)]
pub struct BridgeTelemetry {
    pub connected: bool,
    pub listening: bool,
    pub endpoint: String,
    pub wire_protocol: String,
    pub assigned_player_index: Option<u32>,
    pub frames_rx: u64,
    pub controls_tx: u64,
    pub binary_frames_rx: u64,
    pub last_status: String,
}

/// Non-blocking bidirectional local/LAN bridge supporting BOTH official `RLBot` v5 `FlatBuffers` TCP
/// (`-rlbot`) AND `despair` JSON-lines (`RlBridgeStateFrame` <-> `RlBridgeControlFrame`).
pub struct LocalInteropBridge {
    state_rx: mpsc::Receiver<RlBridgeStateFrame>,
    cmd_tx: mpsc::SyncSender<OutboundCommand>,
    telemetry: Arc<RwLock<BridgeTelemetry>>,
    running: Arc<AtomicBool>,
    worker: Option<JoinHandle<()>>,
}

impl LocalInteropBridge {
    /// Listen on a local/LAN TCP socket (e.g. `127.0.0.1:50000` or `127.0.0.1:0`), auto-detecting
    /// `RLBot` v5 `FlatBuffers` vs `despair` JSON-lines per peer.
    pub fn listen(bind_addr: SocketAddr, agent_id: &str) -> std::io::Result<(Self, SocketAddr)> {
        let listener = TcpListener::bind(bind_addr)?;
        let local_addr = listener.local_addr()?;
        listener.set_nonblocking(true)?;

        let (state_tx, state_rx) = mpsc::sync_channel::<RlBridgeStateFrame>(64);
        let (cmd_tx, cmd_rx) = mpsc::sync_channel::<OutboundCommand>(128);
        let running = Arc::new(AtomicBool::new(true));
        let telemetry = Arc::new(RwLock::new(BridgeTelemetry {
            connected: false,
            listening: true,
            endpoint: local_addr.to_string(),
            wire_protocol: "auto (rlbot-v5 / despair-json)".into(),
            last_status: format!("listening on {local_addr}"),
            ..Default::default()
        }));

        let run_c = running.clone();
        let tel_c = telemetry.clone();
        let aid = agent_id.to_string();
        let worker = thread::Builder::new()
            .name("thrive-interop-listen".into())
            .spawn(move || {
                while run_c.load(Ordering::Relaxed) {
                    match listener.accept() {
                        Ok((stream, peer)) => {
                            if let Ok(mut t) = tel_c.write() {
                                t.connected = true;
                                t.last_status = format!("local peer connected from {peer}");
                            }
                            run_bridge_io(stream, &state_tx, &cmd_rx, &tel_c, &run_c, false, &aid);
                            if let Ok(mut t) = tel_c.write() {
                                t.connected = false;
                                t.assigned_player_index = None;
                                t.last_status = format!("local peer disconnected ({peer})");
                            }
                        }
                        Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                            thread::sleep(Duration::from_millis(5));
                        }
                        Err(_) => {
                            thread::sleep(Duration::from_millis(25));
                        }
                    }
                }
            })
            .ok();

        Ok((
            Self {
                state_rx,
                cmd_tx,
                telemetry,
                running,
                worker,
            },
            local_addr,
        ))
    }

    /// Connect as an `RLBot` v5 `FlatBuffers` TCP client to a local `-rlbot` endpoint.
    pub fn connect_rlbot_v5(addr: SocketAddr, agent_id: &str) -> std::io::Result<Self> {
        let stream = TcpStream::connect_timeout(&addr, Duration::from_millis(400))?;
        Self::from_stream(stream, addr.to_string(), true, agent_id)
    }

    /// Connect as a `despair` local/LAN JSON-lines TCP client.
    pub fn connect_despair_json(addr: SocketAddr, agent_id: &str) -> std::io::Result<Self> {
        let stream = TcpStream::connect_timeout(&addr, Duration::from_millis(400))?;
        Self::from_stream(stream, addr.to_string(), false, agent_id)
    }

    fn from_stream(
        stream: TcpStream,
        endpoint: String,
        use_rlbot_v5: bool,
        agent_id: &str,
    ) -> std::io::Result<Self> {
        let (state_tx, state_rx) = mpsc::sync_channel::<RlBridgeStateFrame>(64);
        let (cmd_tx, cmd_rx) = mpsc::sync_channel::<OutboundCommand>(128);
        let running = Arc::new(AtomicBool::new(true));
        let telemetry = Arc::new(RwLock::new(BridgeTelemetry {
            connected: true,
            listening: false,
            endpoint: endpoint.clone(),
            wire_protocol: if use_rlbot_v5 {
                "rlbot-v5-flatbuffers"
            } else {
                "despair-json-lines"
            }
            .into(),
            last_status: format!("connected to {endpoint}"),
            ..Default::default()
        }));

        let run_c = running.clone();
        let tel_c = telemetry.clone();
        let aid = agent_id.to_string();
        let worker = thread::Builder::new()
            .name("thrive-interop-client".into())
            .spawn(move || {
                run_bridge_io(stream, &state_tx, &cmd_rx, &tel_c, &run_c, use_rlbot_v5, &aid);
                if let Ok(mut t) = tel_c.write() {
                    t.connected = false;
                    t.last_status = "disconnected".into();
                }
            })
            .ok();

        Ok(Self {
            state_rx,
            cmd_tx,
            telemetry,
            running,
            worker,
        })
    }

    pub fn try_recv_state(&self) -> Option<RlBridgeStateFrame> {
        self.state_rx.try_recv().ok()
    }

    /// Send right-handed `thrive-sim` controls (automatically negating `pitch` for native RL / `RLBot`).
    pub fn send_controls(&self, player_index: u32, controls: CarControls) {
        let _ = self.cmd_tx.try_send(OutboundCommand::Controls(
            RlBridgeControlFrame::from_controls(player_index, controls),
        ));
    }

    pub fn send_start_match(&self, cfg: RlMatchLaunchConfig) -> bool {
        self.cmd_tx.try_send(OutboundCommand::StartMatch(cfg)).is_ok()
    }

    pub fn send_stop_match(&self, shutdown_server: bool) -> bool {
        self.cmd_tx
            .try_send(OutboundCommand::StopMatch { shutdown_server })
            .is_ok()
    }

    pub fn telemetry(&self) -> BridgeTelemetry {
        self.telemetry
            .read()
            .map(|g| g.clone())
            .unwrap_or_default()
    }

    pub fn is_connected(&self) -> bool {
        self.telemetry
            .read()
            .map(|g| g.connected)
            .unwrap_or(false)
    }
}

impl Drop for LocalInteropBridge {
    fn drop(&mut self) {
        self.running.store(false, Ordering::Relaxed);
        if let Some(h) = self.worker.take() {
            let _ = h.join();
        }
    }
}

fn send_rlbot_v5_handshake(stream: &mut TcpStream, agent_id: &str) -> std::io::Result<()> {
    let cs = encode_interface_connection_settings(agent_id, false, true, false);
    let init = encode_interface_init_complete();
    if let (Some(f1), Some(f2)) = (encode_rlbot_v5_tcp(&cs), encode_rlbot_v5_tcp(&init)) {
        stream.write_all(&f1)?;
        stream.write_all(&f2)?;
    }
    Ok(())
}

fn run_bridge_io(
    mut stream: TcpStream,
    state_tx: &mpsc::SyncSender<RlBridgeStateFrame>,
    cmd_rx: &mpsc::Receiver<OutboundCommand>,
    tel: &Arc<RwLock<BridgeTelemetry>>,
    running: &Arc<AtomicBool>,
    mut use_rlbot_v5: bool,
    agent_id: &str,
) {
    let _ = stream.set_nodelay(true);
    let _ = stream.set_read_timeout(Some(Duration::from_millis(4)));
    let _ = stream.set_write_timeout(Some(Duration::from_millis(20)));

    let mut handshake_sent = false;
    if use_rlbot_v5 {
        if send_rlbot_v5_handshake(&mut stream, agent_id).is_err() {
            return;
        }
        handshake_sent = true;
    }

    let mut rx_buf: Vec<u8> = Vec::with_capacity(8192);
    let mut tmp = [0u8; 4096];
    let mut assigned_player_index: Option<u32> = None;

    while running.load(Ordering::Relaxed) {
        // Drain outbound commands
        let mut latest_ctrl: Option<RlBridgeControlFrame> = None;
        let mut match_cmds = Vec::new();
        while let Ok(cmd) = cmd_rx.try_recv() {
            match cmd {
                OutboundCommand::Controls(c) => latest_ctrl = Some(c),
                other => match_cmds.push(other),
            }
        }
        for cmd in match_cmds {
            match cmd {
                OutboundCommand::StartMatch(cfg) if use_rlbot_v5 => {
                    let fb = encode_interface_match_configuration(&cfg);
                    if let Some(framed) = encode_rlbot_v5_tcp(&fb)
                        && stream.write_all(&framed).is_err()
                    {
                        return;
                    }
                }
                OutboundCommand::StopMatch { shutdown_server } if use_rlbot_v5 => {
                    let fb = encode_interface_stop_command(shutdown_server);
                    if let Some(framed) = encode_rlbot_v5_tcp(&fb)
                        && stream.write_all(&framed).is_err()
                    {
                        return;
                    }
                }
                _ => {}
            }
        }

        if let Some(mut ctrl) = latest_ctrl {
            if let Some(pidx) = assigned_player_index {
                ctrl.player_index = pidx;
            }
            if use_rlbot_v5 {
                let fb = encode_interface_player_input(ctrl);
                if let Some(framed) = encode_rlbot_v5_tcp(&fb) {
                    if let Ok(mut t) = tel.write() {
                        t.controls_tx += 1;
                    }
                    if stream.write_all(&framed).is_err() {
                        break;
                    }
                }
            } else if let Ok(line) = encode_despair_control_json_line(&ctrl) {
                if let Ok(mut t) = tel.write() {
                    t.controls_tx += 1;
                }
                if stream.write_all(&line).is_err() {
                    break;
                }
            }
        }

        match stream.read(&mut tmp) {
            Ok(0) => break,
            Ok(n) => {
                rx_buf.extend_from_slice(&tmp[..n]);
                let mut should_disconnect = false;
                loop {
                    if rx_buf.is_empty() {
                        break;
                    }
                    // 1. despair JSON-lines
                    if rx_buf[0] == b'{' || rx_buf[0].is_ascii_whitespace() {
                        if let Some(nl) = rx_buf.iter().position(|&b| b == b'\n') {
                            let line = rx_buf[..nl].to_vec();
                            rx_buf.drain(..=nl);
                            if let Ok(frame) = decode_despair_state_json_line(&line) {
                                use_rlbot_v5 = false;
                                if let Ok(mut t) = tel.write() {
                                    t.wire_protocol = "despair-json-lines".into();
                                    t.frames_rx += 1;
                                }
                                let _ = state_tx.try_send(frame);
                            }
                            continue;
                        }
                        break;
                    }
                    // 2. despair 0x4453 framed JSON
                    if rx_buf.len() >= 2 && rx_buf[0] == 0x44 && rx_buf[1] == 0x53 {
                        if let Some((payload, consumed)) = decode_despair_framed_json(&rx_buf) {
                            let copy = payload.to_vec();
                            rx_buf.drain(..consumed);
                            if let Ok(frame) = decode_despair_state_json_line(&copy) {
                                use_rlbot_v5 = false;
                                if let Ok(mut t) = tel.write() {
                                    t.wire_protocol = "despair-framed-json".into();
                                    t.binary_frames_rx += 1;
                                    t.frames_rx += 1;
                                }
                                let _ = state_tx.try_send(frame);
                            }
                            continue;
                        }
                        break;
                    }
                    // 3. Official RLBot v5 FlatBuffers TCP frame
                    if let Some((fb_slice, consumed)) = decode_rlbot_v5_tcp(&rx_buf) {
                        let copy = fb_slice.to_vec();
                        rx_buf.drain(..consumed);
                        if let Some(ev) = decode_core_packet(&copy) {
                            use_rlbot_v5 = true;
                            if !handshake_sent {
                                let _ = send_rlbot_v5_handshake(&mut stream, agent_id);
                                handshake_sent = true;
                            }
                            match ev {
                                RlBotCoreEvent::GamePacket(mut frame) => {
                                    if let Some(pidx) = assigned_player_index {
                                        frame.local_player_index = pidx;
                                    }
                                    if let Ok(mut t) = tel.write() {
                                        t.wire_protocol = "rlbot-v5-flatbuffers".into();
                                        t.binary_frames_rx += 1;
                                        t.frames_rx += 1;
                                    }
                                    let _ = state_tx.try_send(frame);
                                }
                                RlBotCoreEvent::ControllableTeamInfo {
                                    team,
                                    player_indices,
                                } => {
                                    assigned_player_index = player_indices.first().copied();
                                    if let Ok(mut t) = tel.write() {
                                        t.wire_protocol = "rlbot-v5-flatbuffers".into();
                                        t.assigned_player_index = assigned_player_index;
                                        t.binary_frames_rx += 1;
                                        t.last_status = format!(
                                            "rlbot v5 assigned team {team} car {assigned_player_index:?}"
                                        );
                                    }
                                }
                                RlBotCoreEvent::PingRequest { cookie } => {
                                    if let Ok(mut t) = tel.write() {
                                        t.binary_frames_rx += 1;
                                    }
                                    let pong = encode_interface_ping_response(cookie);
                                    if let Some(framed) = encode_rlbot_v5_tcp(&pong) {
                                        let _ = stream.write_all(&framed);
                                    }
                                }
                                RlBotCoreEvent::Disconnect => {
                                    should_disconnect = true;
                                    break;
                                }
                                RlBotCoreEvent::Other(_) => {
                                    if let Ok(mut t) = tel.write() {
                                        t.binary_frames_rx += 1;
                                    }
                                }
                            }
                            continue;
                        }
                        break;
                    }
                    break;
                }
                if should_disconnect {
                    break;
                }
            }
            Err(e)
                if matches!(
                    e.kind(),
                    std::io::ErrorKind::WouldBlock | std::io::ErrorKind::TimedOut
                ) => {}
            Err(_) => break,
        }
    }
}

/// Lightweight non-blocking local/LAN UDP socket wrapper (via `socket2`) for `despair` local JSON
/// datagram interop (`127.0.0.1` / LAN only).
pub struct DespairLocalUdpBridge {
    socket: UdpSocket,
}

impl DespairLocalUdpBridge {
    pub fn bind(addr: SocketAddr) -> std::io::Result<Self> {
        let domain = if addr.is_ipv4() {
            Domain::IPV4
        } else {
            Domain::IPV6
        };
        let sock = Socket::new(domain, Type::DGRAM, Some(Protocol::UDP))?;
        sock.set_reuse_address(true)?;
        sock.set_nonblocking(true)?;
        sock.bind(&addr.into())?;
        Ok(Self {
            socket: sock.into(),
        })
    }

    pub fn local_addr(&self) -> std::io::Result<SocketAddr> {
        self.socket.local_addr()
    }

    pub fn send_state(&self, to: SocketAddr, frame: &RlBridgeStateFrame) -> anyhow::Result<usize> {
        let payload = encode_despair_state_json_line(frame)?;
        Ok(self.socket.send_to(&payload, to)?)
    }

    pub fn try_recv_state(&self) -> Option<(RlBridgeStateFrame, SocketAddr)> {
        let mut buf = [0u8; 32_768];
        let (n, src) = self.socket.recv_from(&mut buf).ok()?;
        let frame = decode_despair_state_json_line(&buf[..n]).ok()?;
        Some((frame, src))
    }

    pub fn send_controls(
        &self,
        to: SocketAddr,
        ctrl: &RlBridgeControlFrame,
    ) -> anyhow::Result<usize> {
        let payload = encode_despair_control_json_line(ctrl)?;
        Ok(self.socket.send_to(&payload, to)?)
    }

    pub fn try_recv_controls(&self) -> Option<(RlBridgeControlFrame, SocketAddr)> {
        let mut buf = [0u8; 4096];
        let (n, src) = self.socket.recv_from(&mut buf).ok()?;
        let ctrl = decode_despair_control_json_line(&buf[..n]).ok()?;
        Some((ctrl, src))
    }
}
