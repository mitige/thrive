//! Pure-Rust (`#![forbid(unsafe_code)]`) zero-dependency wire-exact **`RLBot` v5 `FlatBuffers`**
//! encoder & decoder matching `RLBot/flatbuffers-schema` (`corepacket.fbs`, `interfacepacket.fbs`,
//! `gamedata.fbs`, `misc.fbs`, `vector.fbs`), ported from `despair-net/src/rlbot_flat.rs`.
//!
//! Strictly offline/LAN/`-rlbot` only — zero EAC/PsyNet interaction.
//! TCP framing (`RLBot` v5): `[u16 BE payload_len][FlatBuffers CorePacket / InterfacePacket bytes]`.

use crate::parity_adapter::{RlBridgeBall, RlBridgeCar, RlBridgeControlFrame, RlBridgeStateFrame};

/// Official `rlbot.flat.CoreMessage` union discriminants (1-based; 0 = NONE).
pub mod core_msg {
    pub const NONE: u8 = 0;
    pub const DISCONNECT_SIGNAL: u8 = 1;
    pub const GAME_PACKET: u8 = 2;
    pub const FIELD_INFO: u8 = 3;
    pub const MATCH_CONFIGURATION: u8 = 4;
    pub const MATCH_COMM: u8 = 5;
    pub const BALL_PREDICTION: u8 = 6;
    pub const CONTROLLABLE_TEAM_INFO: u8 = 7;
    pub const RENDERING_STATUS: u8 = 8;
    pub const PING_REQUEST: u8 = 9;
    pub const PING_RESPONSE: u8 = 10;
}

/// Official `rlbot.flat.InterfaceMessage` union discriminants (1-based; 0 = NONE).
pub mod interface_msg {
    pub const NONE: u8 = 0;
    pub const DISCONNECT_SIGNAL: u8 = 1;
    pub const START_COMMAND: u8 = 2;
    pub const MATCH_CONFIGURATION: u8 = 3;
    pub const PLAYER_INPUT: u8 = 4;
    pub const DESIRED_GAME_STATE: u8 = 5;
    pub const RENDER_GROUP: u8 = 6;
    pub const REMOVE_RENDER_GROUP: u8 = 7;
    pub const MATCH_COMM: u8 = 8;
    pub const CONNECTION_SETTINGS: u8 = 9;
    pub const STOP_COMMAND: u8 = 10;
    pub const SET_LOADOUT: u8 = 11;
    pub const INIT_COMPLETE: u8 = 12;
    pub const RENDERING_STATUS: u8 = 13;
    pub const PING_REQUEST: u8 = 14;
    pub const PING_RESPONSE: u8 = 15;
}

/// Decoded `RLBot` v5 `CorePacket` event.
#[derive(Debug, Clone)]
pub enum RlBotCoreEvent {
    GamePacket(RlBridgeStateFrame),
    ControllableTeamInfo {
        team: u32,
        player_indices: Vec<u32>,
    },
    PingRequest {
        cookie: u64,
    },
    Disconnect,
    Other(u8),
}

/// Wrap a `FlatBuffers` payload in `RLBot` v5's `[u16 BE payload_len][payload]` TCP frame.
pub fn encode_rlbot_v5_tcp(fb_payload: &[u8]) -> Option<Vec<u8>> {
    let len = u16::try_from(fb_payload.len()).ok()?;
    let mut out = Vec::with_capacity(2 + fb_payload.len());
    out.extend_from_slice(&len.to_be_bytes());
    out.extend_from_slice(fb_payload);
    Some(out)
}

/// Decode one `RLBot` v5 `[u16 BE payload_len][payload]` TCP frame, returning `(payload, consumed)`.
pub fn decode_rlbot_v5_tcp(buf: &[u8]) -> Option<(&[u8], usize)> {
    if buf.len() < 2 {
        return None;
    }
    let len = u16::from_be_bytes([buf[0], buf[1]]) as usize;
    if len == 0 || buf.len() < 2 + len {
        return None;
    }
    Some((&buf[2..2 + len], 2 + len))
}

// ---- Bounds-checked FlatBuffers reader primitives ----

#[inline]
fn read_u16(b: &[u8], off: usize) -> Option<u16> {
    let s = b.get(off..off + 2)?;
    Some(u16::from_le_bytes([s[0], s[1]]))
}

#[inline]
fn read_u32(b: &[u8], off: usize) -> Option<u32> {
    let s = b.get(off..off + 4)?;
    Some(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
}

#[inline]
fn read_i32(b: &[u8], off: usize) -> Option<i32> {
    let s = b.get(off..off + 4)?;
    Some(i32::from_le_bytes([s[0], s[1], s[2], s[3]]))
}

#[inline]
fn read_u64(b: &[u8], off: usize) -> Option<u64> {
    let s = b.get(off..off + 8)?;
    Some(u64::from_le_bytes([
        s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7],
    ]))
}

#[inline]
fn read_f32(b: &[u8], off: usize) -> Option<f32> {
    read_u32(b, off).map(f32::from_bits)
}

#[inline]
fn fb_root_table(b: &[u8]) -> Option<usize> {
    let root = read_u32(b, 0)? as usize;
    if root + 4 <= b.len() { Some(root) } else { None }
}

fn fb_field_pos(b: &[u8], table_pos: usize, slot: usize) -> Option<usize> {
    let soff = read_i32(b, table_pos)?;
    let vtable_pos = (table_pos as isize).checked_sub(soff as isize)?;
    if vtable_pos < 0 {
        return None;
    }
    let vp = vtable_pos as usize;
    let vtable_len = read_u16(b, vp)? as usize;
    let slot_off = 4 + slot * 2;
    if slot_off + 2 > vtable_len {
        return None;
    }
    let rel = read_u16(b, vp + slot_off)? as usize;
    if rel == 0 {
        return None;
    }
    let abs = table_pos.checked_add(rel)?;
    if abs < b.len() { Some(abs) } else { None }
}

fn fb_read_u8(b: &[u8], table_pos: usize, slot: usize, default: u8) -> u8 {
    fb_field_pos(b, table_pos, slot)
        .and_then(|p| b.get(p).copied())
        .unwrap_or(default)
}

fn fb_read_u32(b: &[u8], table_pos: usize, slot: usize, default: u32) -> u32 {
    fb_field_pos(b, table_pos, slot)
        .and_then(|p| read_u32(b, p))
        .unwrap_or(default)
}

fn fb_read_u64(b: &[u8], table_pos: usize, slot: usize, default: u64) -> u64 {
    fb_field_pos(b, table_pos, slot)
        .and_then(|p| read_u64(b, p))
        .unwrap_or(default)
}

fn fb_read_f32(b: &[u8], table_pos: usize, slot: usize, default: f32) -> f32 {
    fb_field_pos(b, table_pos, slot)
        .and_then(|p| read_f32(b, p))
        .unwrap_or(default)
}

fn fb_read_table(b: &[u8], table_pos: usize, slot: usize) -> Option<usize> {
    let ref_pos = fb_field_pos(b, table_pos, slot)?;
    let uoff = read_u32(b, ref_pos)? as usize;
    let target = ref_pos.checked_add(uoff)?;
    if target + 4 <= b.len() { Some(target) } else { None }
}

fn fb_read_string(b: &[u8], table_pos: usize, slot: usize) -> Option<String> {
    let ref_pos = fb_field_pos(b, table_pos, slot)?;
    let uoff = read_u32(b, ref_pos)? as usize;
    let str_pos = ref_pos.checked_add(uoff)?;
    let len = read_u32(b, str_pos)? as usize;
    let bytes = b.get(str_pos + 4..str_pos + 4 + len)?;
    Some(String::from_utf8_lossy(bytes).into_owned())
}

fn fb_read_vec(b: &[u8], table_pos: usize, slot: usize) -> Option<(usize, usize)> {
    let ref_pos = fb_field_pos(b, table_pos, slot)?;
    let uoff = read_u32(b, ref_pos)? as usize;
    let vec_pos = ref_pos.checked_add(uoff)?;
    let len = read_u32(b, vec_pos)? as usize;
    let data_pos = vec_pos.checked_add(4)?;
    if data_pos <= b.len() {
        Some((len, data_pos))
    } else {
        None
    }
}

fn fb_read_physics(b: &[u8], pos: usize) -> Option<([f32; 3], [f32; 3], [f32; 3], [f32; 3])> {
    if pos + 48 > b.len() {
        return None;
    }
    Some((
        [read_f32(b, pos)?, read_f32(b, pos + 4)?, read_f32(b, pos + 8)?],
        [
            read_f32(b, pos + 12)?,
            read_f32(b, pos + 16)?,
            read_f32(b, pos + 20)?,
        ],
        [
            read_f32(b, pos + 24)?,
            read_f32(b, pos + 28)?,
            read_f32(b, pos + 32)?,
        ],
        [
            read_f32(b, pos + 36)?,
            read_f32(b, pos + 40)?,
            read_f32(b, pos + 44)?,
        ],
    ))
}

/// Decode a raw `RLBot` v5 `FlatBuffers` `CorePacket`.
pub fn decode_core_packet(bytes: &[u8]) -> Option<RlBotCoreEvent> {
    let root = fb_root_table(bytes)?;
    let msg_type = fb_read_u8(bytes, root, 0, core_msg::NONE);
    match msg_type {
        core_msg::DISCONNECT_SIGNAL => Some(RlBotCoreEvent::Disconnect),
        core_msg::PING_REQUEST => {
            let tbl = fb_read_table(bytes, root, 1)?;
            let cookie = fb_read_u64(bytes, tbl, 0, 0);
            Some(RlBotCoreEvent::PingRequest { cookie })
        }
        core_msg::CONTROLLABLE_TEAM_INFO => {
            let tbl = fb_read_table(bytes, root, 1)?;
            let team = fb_read_u32(bytes, tbl, 0, 0);
            let mut indices = Vec::new();
            if let Some((len, data_pos)) = fb_read_vec(bytes, tbl, 1) {
                for i in 0..len.min(64) {
                    let elem_pos = data_pos + i * 4;
                    if let Some(uoff) = read_u32(bytes, elem_pos) {
                        let ci_tbl = elem_pos + uoff as usize;
                        if ci_tbl + 4 <= bytes.len() {
                            indices.push(fb_read_u32(bytes, ci_tbl, 0, i as u32));
                        }
                    }
                }
            }
            Some(RlBotCoreEvent::ControllableTeamInfo {
                team,
                player_indices: indices,
            })
        }
        core_msg::GAME_PACKET => {
            let gp = fb_read_table(bytes, root, 1)?;
            let mut cars = Vec::new();
            if let Some((plen, pdata)) = fb_read_vec(bytes, gp, 0) {
                for i in 0..plen.min(16) {
                    let elem_pos = pdata + i * 4;
                    let Some(uoff) = read_u32(bytes, elem_pos) else {
                        continue;
                    };
                    let ptbl = elem_pos + uoff as usize;
                    if ptbl + 4 > bytes.len() {
                        continue;
                    }
                    let (pos, rot_pyr, vel, ang_vel) = fb_field_pos(bytes, ptbl, 0)
                        .and_then(|p| fb_read_physics(bytes, p))
                        .unwrap_or(([0.0; 3], [0.0; 3], [0.0; 3], [0.0; 3]));
                    let air_state = fb_read_u8(bytes, ptbl, 5, 0);
                    let demolished_timeout = fb_read_f32(bytes, ptbl, 7, -1.0);
                    let is_supersonic = fb_read_u8(bytes, ptbl, 8, 0) != 0;
                    let is_bot = fb_read_u8(bytes, ptbl, 9, 0) != 0;
                    let name = fb_read_string(bytes, ptbl, 10)
                        .unwrap_or_else(|| format!("player-{}", i + 1));
                    let team = fb_read_u32(bytes, ptbl, 11, 0) as u8;
                    let boost = fb_read_f32(bytes, ptbl, 12, 0.0);

                    cars.push(RlBridgeCar {
                        index: i as u32,
                        name,
                        team,
                        pos,
                        vel,
                        rot_pyr,
                        ang_vel,
                        boost,
                        is_supersonic,
                        is_demolished: demolished_timeout >= 0.0,
                        has_wheel_contact: air_state == 0,
                        air_state,
                        is_bot,
                    });
                }
            }

            let mut boost_pad_active_bits = 0u64;
            let mut boost_pad_timers = Vec::new();
            if let Some((blen, bdata)) = fb_read_vec(bytes, gp, 1) {
                let count = blen.min(64);
                boost_pad_timers.reserve(count);
                for i in 0..count {
                    let active = bytes.get(bdata + i * 8).copied().unwrap_or(0) != 0;
                    if active {
                        boost_pad_active_bits |= 1u64 << i;
                    }
                    let timer = read_f32(bytes, bdata + i * 8 + 4).unwrap_or(0.0);
                    boost_pad_timers.push(if active { 0.0 } else { timer.max(0.0) });
                }
            }

            let mut ball = RlBridgeBall {
                pos: [0.0, 0.0, 92.75],
                vel: [0.0; 3],
                ang_vel: [0.0; 3],
            };
            if let Some((ball_len, ball_data)) = fb_read_vec(bytes, gp, 2)
                && ball_len > 0
                && let Some(uoff) = read_u32(bytes, ball_data)
            {
                let btbl = ball_data + uoff as usize;
                if let Some((pos, _rot, vel, ang_vel)) =
                    fb_field_pos(bytes, btbl, 0).and_then(|p| fb_read_physics(bytes, p))
                {
                    ball = RlBridgeBall { pos, vel, ang_vel };
                }
            }

            let mut time_remaining = 300.0;
            let mut is_overtime = false;
            let mut is_round_active = true;
            let mut tick = 0u64;
            if let Some(mi) = fb_read_table(bytes, gp, 3) {
                time_remaining = fb_read_f32(bytes, mi, 1, 300.0);
                is_overtime = fb_read_u8(bytes, mi, 2, 0) != 0;
                let phase = fb_read_u8(bytes, mi, 4, 3);
                is_round_active = matches!(phase, 2 | 3);
                tick = fb_read_u32(bytes, mi, 8, 0) as u64;
            }

            let mut blue_score = 0u32;
            let mut orange_score = 0u32;
            if let Some((tlen, tdata)) = fb_read_vec(bytes, gp, 4) {
                for i in 0..tlen.min(4) {
                    let off = tdata + i * 8;
                    if let (Some(idx), Some(sc)) = (read_u32(bytes, off), read_u32(bytes, off + 4))
                    {
                        if idx == 0 {
                            blue_score = sc;
                        } else if idx == 1 {
                            orange_score = sc;
                        }
                    }
                }
            }

            Some(RlBotCoreEvent::GamePacket(RlBridgeStateFrame {
                tick,
                blue_score,
                orange_score,
                time_remaining,
                is_overtime,
                is_round_active,
                local_player_index: 0,
                ball,
                cars,
                boost_pad_active_bits,
                boost_pad_timers,
            }))
        }
        other => Some(RlBotCoreEvent::Other(other)),
    }
}

/// Decode a raw `RLBot` v5 `FlatBuffers` `InterfacePacket` into `(union_type, optional RlBridgeControlFrame)`.
pub fn decode_interface_packet_player_input(
    bytes: &[u8],
) -> Option<(u8, Option<RlBridgeControlFrame>)> {
    let root = fb_root_table(bytes)?;
    let msg_type = fb_read_u8(bytes, root, 0, interface_msg::NONE);
    if msg_type != interface_msg::PLAYER_INPUT {
        return Some((msg_type, None));
    }
    let tbl = fb_read_table(bytes, root, 1)?;
    let player_index = fb_read_u32(bytes, tbl, 0, 0);
    let cs_pos = fb_field_pos(bytes, tbl, 1)?;
    if cs_pos + 24 > bytes.len() {
        return None;
    }
    let frame = RlBridgeControlFrame {
        player_index,
        throttle: read_f32(bytes, cs_pos)?,
        steer: read_f32(bytes, cs_pos + 4)?,
        pitch: read_f32(bytes, cs_pos + 8)?,
        yaw: read_f32(bytes, cs_pos + 12)?,
        roll: read_f32(bytes, cs_pos + 16)?,
        jump: bytes[cs_pos + 20] != 0,
        boost: bytes[cs_pos + 21] != 0,
        handbrake: bytes[cs_pos + 22] != 0,
        use_item: bytes[cs_pos + 23] != 0,
    };
    Some((msg_type, Some(frame)))
}

// ---- Forward-patching FlatBuffers writer (positive uoffsets, vtable before table) ----

struct FbWriter {
    buf: Vec<u8>,
}

impl FbWriter {
    fn new() -> Self {
        Self { buf: vec![0u8; 4] }
    }

    fn align(&mut self, a: usize) {
        while !self.buf.len().is_multiple_of(a) {
            self.buf.push(0);
        }
    }

    fn push_u16(&mut self, v: u16) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    fn push_u32(&mut self, v: u32) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    fn push_i32(&mut self, v: i32) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    fn push_f32(&mut self, v: f32) {
        self.buf.extend_from_slice(&v.to_bits().to_le_bytes());
    }

    fn patch_u32(&mut self, pos: usize, val: u32) {
        self.buf[pos..pos + 4].copy_from_slice(&val.to_le_bytes());
    }

    fn patch_uoffset(&mut self, ref_pos: usize, target_pos: usize) {
        debug_assert!(target_pos >= ref_pos);
        self.patch_u32(ref_pos, (target_pos - ref_pos) as u32);
    }

    fn start_table(&mut self, field_offsets: &[u16], table_len: u16) -> usize {
        self.align(2);
        let vtable_pos = self.buf.len();
        let vtable_len = (4 + field_offsets.len() * 2) as u16;
        self.push_u16(vtable_len);
        self.push_u16(table_len);
        for &fo in field_offsets {
            self.push_u16(fo);
        }
        self.align(4);
        let table_pos = self.buf.len();
        self.push_i32((table_pos - vtable_pos) as i32);
        self.buf.resize(table_pos + table_len as usize, 0);
        table_pos
    }

    fn write_string(&mut self, s: &str) -> usize {
        self.align(4);
        let pos = self.buf.len();
        self.push_u32(s.len() as u32);
        self.buf.extend_from_slice(s.as_bytes());
        self.buf.push(0);
        pos
    }

    fn write_physics_at(
        &mut self,
        off: usize,
        pos: [f32; 3],
        rot: [f32; 3],
        vel: [f32; 3],
        ang: [f32; 3],
    ) {
        let vals = [
            pos[0], pos[1], pos[2], rot[0], rot[1], rot[2], vel[0], vel[1], vel[2], ang[0], ang[1],
            ang[2],
        ];
        for (i, v) in vals.iter().enumerate() {
            self.buf[off + i * 4..off + i * 4 + 4].copy_from_slice(&v.to_bits().to_le_bytes());
        }
    }

    fn start_envelope(&mut self, msg_type: u8) -> usize {
        let root_pos = self.start_table(&[8, 4], 12);
        self.patch_u32(0, root_pos as u32);
        self.buf[root_pos + 8] = msg_type;
        root_pos + 4
    }
}

/// Encode `InterfacePacket { message: ConnectionSettings { ... } }`.
pub fn encode_interface_connection_settings(
    agent_id: &str,
    wants_ball_predictions: bool,
    wants_comms: bool,
    close_between_matches: bool,
) -> Vec<u8> {
    let mut w = FbWriter::new();
    let msg_ref = w.start_envelope(interface_msg::CONNECTION_SETTINGS);
    let tbl = w.start_table(&[4, 8, 9, 10], 12);
    w.patch_uoffset(msg_ref, tbl);
    w.buf[tbl + 8] = wants_ball_predictions as u8;
    w.buf[tbl + 9] = wants_comms as u8;
    w.buf[tbl + 10] = close_between_matches as u8;
    let s_pos = w.write_string(agent_id);
    w.patch_uoffset(tbl + 4, s_pos);
    w.buf
}

/// Encode `InterfacePacket { message: InitComplete {} }`.
pub fn encode_interface_init_complete() -> Vec<u8> {
    let mut w = FbWriter::new();
    let msg_ref = w.start_envelope(interface_msg::INIT_COMPLETE);
    let tbl = w.start_table(&[], 4);
    w.patch_uoffset(msg_ref, tbl);
    w.buf
}

/// Encode `InterfacePacket { message: PingResponse { cookie } }`.
pub fn encode_interface_ping_response(cookie: u64) -> Vec<u8> {
    let mut w = FbWriter::new();
    let msg_ref = w.start_envelope(interface_msg::PING_RESPONSE);
    let tbl = w.start_table(&[8], 16);
    w.patch_uoffset(msg_ref, tbl);
    w.buf[tbl + 8..tbl + 16].copy_from_slice(&cookie.to_le_bytes());
    w.buf
}

/// Encode `InterfacePacket { message: PlayerInput { player_index, controller_state } }`.
/// Expects `ctrl` already in native RL / `RLBot` pitch convention (e.g. via `RlBridgeControlFrame::from_controls`).
pub fn encode_interface_player_input(ctrl: RlBridgeControlFrame) -> Vec<u8> {
    let mut w = FbWriter::new();
    let msg_ref = w.start_envelope(interface_msg::PLAYER_INPUT);
    let tbl = w.start_table(&[4, 8], 32);
    w.patch_uoffset(msg_ref, tbl);
    w.patch_u32(tbl + 4, ctrl.player_index);
    let cs = tbl + 8;
    let floats = [
        ctrl.throttle.clamp(-1.0, 1.0),
        ctrl.steer.clamp(-1.0, 1.0),
        ctrl.pitch.clamp(-1.0, 1.0),
        ctrl.yaw.clamp(-1.0, 1.0),
        ctrl.roll.clamp(-1.0, 1.0),
    ];
    for (i, f) in floats.iter().enumerate() {
        w.buf[cs + i * 4..cs + i * 4 + 4].copy_from_slice(&f.to_bits().to_le_bytes());
    }
    w.buf[cs + 20] = ctrl.jump as u8;
    w.buf[cs + 21] = ctrl.boost as u8;
    w.buf[cs + 22] = ctrl.handbrake as u8;
    w.buf[cs + 23] = ctrl.use_item as u8;
    w.buf
}

/// Encode `CorePacket { message: PingRequest { cookie } }`.
pub fn encode_core_ping_request(cookie: u64) -> Vec<u8> {
    let mut w = FbWriter::new();
    let msg_ref = w.start_envelope(core_msg::PING_REQUEST);
    let tbl = w.start_table(&[8], 16);
    w.patch_uoffset(msg_ref, tbl);
    w.buf[tbl + 8..tbl + 16].copy_from_slice(&cookie.to_le_bytes());
    w.buf
}

/// Encode `CorePacket { message: ControllableTeamInfo { team, controllables } }`.
pub fn encode_core_controllable_team_info(team: u32, player_indices: &[u32]) -> Vec<u8> {
    let mut w = FbWriter::new();
    let msg_ref = w.start_envelope(core_msg::CONTROLLABLE_TEAM_INFO);
    let tbl = w.start_table(&[4, 8], 12);
    w.patch_uoffset(msg_ref, tbl);
    w.patch_u32(tbl + 4, team);

    w.align(4);
    let vec_pos = w.buf.len();
    w.patch_uoffset(tbl + 8, vec_pos);
    w.push_u32(player_indices.len() as u32);
    let elem_refs_start = w.buf.len();
    for _ in player_indices {
        w.push_u32(0);
    }
    for (i, &pidx) in player_indices.iter().enumerate() {
        let ci_tbl = w.start_table(&[4, 8], 12);
        w.patch_uoffset(elem_refs_start + i * 4, ci_tbl);
        w.patch_u32(ci_tbl + 4, pidx);
        w.patch_u32(ci_tbl + 8, pidx);
    }
    w.buf
}

/// Encode `CorePacket { message: GamePacket { ... } }` from an [`RlBridgeStateFrame`].
pub fn encode_core_game_packet(frame: &RlBridgeStateFrame) -> Vec<u8> {
    let mut w = FbWriter::new();
    let msg_ref = w.start_envelope(core_msg::GAME_PACKET);
    let gp = w.start_table(&[4, 8, 12, 16, 20], 24);
    w.patch_uoffset(msg_ref, gp);

    // 1. Players vector
    w.align(4);
    let pvec = w.buf.len();
    w.patch_uoffset(gp + 4, pvec);
    w.push_u32(frame.cars.len() as u32);
    let prefs = w.buf.len();
    for _ in &frame.cars {
        w.push_u32(0);
    }
    for (i, c) in frame.cars.iter().enumerate() {
        let ptbl = w.start_table(&[4, 0, 0, 0, 0, 52, 0, 56, 60, 61, 64, 68, 72], 76);
        w.patch_uoffset(prefs + i * 4, ptbl);
        w.write_physics_at(ptbl + 4, c.pos, c.rot_pyr, c.vel, c.ang_vel);
        w.buf[ptbl + 52] = if c.air_state != 0 {
            c.air_state
        } else if c.has_wheel_contact {
            0
        } else {
            4
        };
        let demo_t: f32 = if c.is_demolished { 3.0 } else { -1.0 };
        w.buf[ptbl + 56..ptbl + 60].copy_from_slice(&demo_t.to_bits().to_le_bytes());
        w.buf[ptbl + 60] = c.is_supersonic as u8;
        w.buf[ptbl + 61] = c.is_bot as u8;
        w.patch_u32(ptbl + 68, c.team as u32);
        w.buf[ptbl + 72..ptbl + 76].copy_from_slice(&c.boost.to_bits().to_le_bytes());
        let name_pos = w.write_string(&c.name);
        w.patch_uoffset(ptbl + 64, name_pos);
    }

    // 2. Boost pads vector (34 inline BoostPadState structs, 8 bytes each)
    w.align(4);
    let pad_vec = w.buf.len();
    w.patch_uoffset(gp + 8, pad_vec);
    w.push_u32(34);
    for i in 0..34u32 {
        let active = ((frame.boost_pad_active_bits >> i) & 1) as u8;
        let timer = frame
            .boost_pad_timers
            .get(i as usize)
            .copied()
            .unwrap_or(if active != 0 { 0.0 } else { 5.0 });
        w.buf.extend_from_slice(&[active, 0, 0, 0]);
        w.push_f32(if active != 0 { 0.0 } else { timer });
    }

    // 3. Balls vector (1 BallInfo table)
    w.align(4);
    let ball_vec = w.buf.len();
    w.patch_uoffset(gp + 12, ball_vec);
    w.push_u32(1);
    let bref = w.buf.len();
    w.push_u32(0);
    let btbl = w.start_table(&[4], 52);
    w.patch_uoffset(bref, btbl);
    w.write_physics_at(btbl + 4, frame.ball.pos, [0.0; 3], frame.ball.vel, frame.ball.ang_vel);

    // 4. MatchInfo table
    let mi = w.start_table(&[0, 4, 8, 0, 9, 0, 0, 0, 12], 16);
    w.patch_uoffset(gp + 16, mi);
    w.buf[mi + 4..mi + 8].copy_from_slice(&frame.time_remaining.to_bits().to_le_bytes());
    w.buf[mi + 8] = frame.is_overtime as u8;
    w.buf[mi + 9] = if frame.is_round_active { 3 } else { 1 };
    w.patch_u32(mi + 12, frame.tick as u32);

    // 5. Teams vector (2 inline TeamInfo structs, 8 bytes each)
    w.align(4);
    let tvec = w.buf.len();
    w.patch_uoffset(gp + 20, tvec);
    w.push_u32(2);
    w.push_u32(0);
    w.push_u32(frame.blue_score);
    w.push_u32(1);
    w.push_u32(frame.orange_score);

    w.buf
}

/// Player variety inside an offline/LAN `RLBot` v5 `MatchConfiguration`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RlMatchPlayerKind {
    Human,
    CustomBot { agent_id: String },
    PsyonixBot { skill: u8 },
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RlMatchPlayerSpec {
    pub name: String,
    pub team: u32,
    pub kind: RlMatchPlayerKind,
}

/// Offline/LAN `RLBot` v5 `MatchConfiguration` payload (`127.0.0.1:23234` / `50000` only).
#[derive(Debug, Clone)]
pub struct RlMatchLaunchConfig {
    pub game_map_upk: String,
    pub game_mode: u8,
    pub launcher: u8,
    pub skip_replays: bool,
    pub instant_start: bool,
    pub players: Vec<RlMatchPlayerSpec>,
}

impl RlMatchLaunchConfig {
    pub fn offline_1v1_thrive(bot_name: &str, agent_id: &str) -> Self {
        Self {
            game_map_upk: "Stadium_P".into(),
            game_mode: 0,
            launcher: 3, // NoLaunch: attach to local -rlbot session
            skip_replays: false,
            instant_start: false,
            players: vec![
                RlMatchPlayerSpec {
                    name: "local-human".into(),
                    team: 0,
                    kind: RlMatchPlayerKind::Human,
                },
                RlMatchPlayerSpec {
                    name: bot_name.to_string(),
                    team: 1,
                    kind: RlMatchPlayerKind::CustomBot {
                        agent_id: agent_id.to_string(),
                    },
                },
            ],
        }
    }
}

/// Encode `InterfacePacket { message: MatchConfiguration { ... } }`.
pub fn encode_interface_match_configuration(cfg: &RlMatchLaunchConfig) -> Vec<u8> {
    let mut w = FbWriter::new();
    let msg_ref = w.start_envelope(interface_msg::MATCH_CONFIGURATION);
    let mc = w.start_table(
        &[4, 8, 12, 13, 16, 20, 24, 28, 29, 30, 0, 31, 32, 33, 34],
        36,
    );
    w.patch_uoffset(msg_ref, mc);
    w.buf[mc + 4] = cfg.launcher;
    w.buf[mc + 12] = 0;
    w.buf[mc + 13] = 0;
    w.buf[mc + 28] = cfg.game_mode;
    w.buf[mc + 29] = cfg.skip_replays as u8;
    w.buf[mc + 30] = cfg.instant_start as u8;
    w.buf[mc + 31] = 0;
    w.buf[mc + 32] = 0;
    w.buf[mc + 33] = 0;
    w.buf[mc + 34] = 0;

    let arg_pos = w.write_string("");
    w.patch_uoffset(mc + 8, arg_pos);
    let map_pos = w.write_string(&cfg.game_map_upk);
    w.patch_uoffset(mc + 16, map_pos);

    w.align(4);
    let svec = w.buf.len();
    w.patch_uoffset(mc + 24, svec);
    w.push_u32(0);

    w.align(4);
    let pvec = w.buf.len();
    w.patch_uoffset(mc + 20, pvec);
    w.push_u32(cfg.players.len() as u32);
    let prefs = w.buf.len();
    for _ in &cfg.players {
        w.push_u32(0);
    }

    for (idx, p) in cfg.players.iter().enumerate() {
        let pc = w.start_table(&[4, 8, 12, 16], 20);
        w.patch_uoffset(prefs + idx * 4, pc);
        w.patch_u32(pc + 12, p.team);
        w.patch_u32(pc + 16, idx as u32);
        match &p.kind {
            RlMatchPlayerKind::Human => {
                w.buf[pc + 4] = 1;
                let ht = w.start_table(&[], 4);
                w.patch_uoffset(pc + 8, ht);
            }
            RlMatchPlayerKind::CustomBot { agent_id } => {
                w.buf[pc + 4] = 2;
                let bt = w.start_table(&[4, 8, 12, 0, 16], 20);
                w.patch_uoffset(pc + 8, bt);
                let npos = w.write_string(&p.name);
                w.patch_uoffset(bt + 4, npos);
                let rpos = w.write_string("");
                w.patch_uoffset(bt + 8, rpos);
                let cpos = w.write_string("");
                w.patch_uoffset(bt + 12, cpos);
                let apos = w.write_string(agent_id);
                w.patch_uoffset(bt + 16, apos);
            }
            RlMatchPlayerKind::PsyonixBot { skill } => {
                w.buf[pc + 4] = 3;
                let pt = w.start_table(&[4, 0, 8], 12);
                w.patch_uoffset(pc + 8, pt);
                w.buf[pt + 8] = *skill;
                let npos = w.write_string(&p.name);
                w.patch_uoffset(pt + 4, npos);
            }
        }
    }

    w.buf
}

/// Encode `InterfacePacket { message: StopCommand { shutdown_server } }`.
pub fn encode_interface_stop_command(shutdown_server: bool) -> Vec<u8> {
    let mut w = FbWriter::new();
    let msg_ref = w.start_envelope(interface_msg::STOP_COMMAND);
    let tbl = w.start_table(&[4], 8);
    w.patch_uoffset(msg_ref, tbl);
    w.buf[tbl + 4] = shutdown_server as u8;
    w.buf
}
