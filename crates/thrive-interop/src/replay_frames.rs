//! Network-frame extractor for native Rocket League `.replay` files (built on `boxcars` 0.13).
//!
//! Unlike [`crate::replay`], which only decodes replay *headers*, this module decodes the full
//! network stream and rebuilds per-player time series of replicated car kinematics, replicated
//! inputs, car-component activity and camera state, plus the ball trajectory.
//!
//! # What a replay actually contains
//!
//! A replay is the server's replication stream as received by the recording client. Every value
//! here is therefore a *replicated* value, not the raw controller signal:
//!
//! - `TAGame.Vehicle_TA:ReplicatedThrottle` / `ReplicatedSteer` are bytes (128 = neutral). They are
//!   quantised to 1/128 steps and only appear when the replicated value changes, at the actor's
//!   network update rate. Rates and "stick velocity" computed from them are lower bounds on the
//!   true controller activity: sub-update-interval motion is invisible.
//! - Rigid bodies (`TAGame.RBActor_TA:ReplicatedRBState`) carry location, a rotation and, unless
//!   the body is sleeping, linear and angular velocity. For net version ≥ 7 boxcars divides the
//!   replicated integers by 100, which gives Unreal units for location; the linear-velocity
//!   scale is not documented by boxcars and was measured against finite differences of position
//!   (see [`LINEAR_VELOCITY_RAW_TO_UU_PER_S`] and [`ReplayFrames::velocity_scale_check`]). Older
//!   replays (net version < 7 or absent) replicate integer uu positions, so the location is
//!   multiplied back by 100; their velocity scale was inconsistent across the replays examined and
//!   their rotation uses a legacy 3-component encoding, so velocity-in-uu/s and rotation are
//!   reported as `None` for them.
//! - Demolished cars stay alive as hidden wrecks (`Engine.Actor:bHidden = true`) for a few
//!   seconds; hidden cars are excluded from player series.
//! - Car components (boost, jump, double jump, dodge) expose `TAGame.CarComponent_TA:ReplicatedActive`
//!   as a byte. In the replays examined it is a counter that increments on every activation and
//!   every deactivation (values 1, 2, 3, … per component), so it is read as active when odd
//!   ([`component_active_from_raw`]) and activations are counted from counter increments
//!   ([`activations_between`]).
//!
//! Values are held (sample-and-hold) from their last replicated update until the owning actor is
//! destroyed. Boolean properties of a live actor that have never been replicated are reported as
//! `Some(false)` *if the property exists in the replay's object table* (UE3 initial replication
//! only sends properties that differ from the archetype default, and the defaults of the boolean
//! properties read here are `false`); if the property is absent from the object table it is
//! `None` (not measurable in that build). Byte properties (inputs, camera yaw/pitch) have no
//! default assumption and stay `None` until first replicated.

use anyhow::{Context, Result, bail};
use boxcars::{Attribute, HeaderProp, ParserBuilder, RemoteId, Replay, RigidBody, UniqueId};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};

/// Neutral value of the replicated throttle/steer bytes.
pub const INPUT_NEUTRAL_BYTE: u8 = 128;

/// Conversion from the boxcars-decoded `RigidBody::linear_velocity` (replicated integer / 100) to
/// Unreal units per second for net version ≥ [`MIN_MODERN_NET_VERSION`].
///
/// Measured, not assumed: the median of `|Δlocation/Δt| / |linear_velocity|` over consecutive
/// fresh rigid-body updates was 0.93–1.06 on eight net-version 10/12 replays from the boxcars test
/// corpus (≈ 1, i.e. already uu/s). The fixture test re-checks this with
/// [`ReplayFrames::velocity_scale_check`].
pub const LINEAR_VELOCITY_RAW_TO_UU_PER_S: f32 = 1.0;

/// First net version with the modern rigid-body encoding (boxcars switches its vector bit width
/// and quaternion decoding at this version).
pub const MIN_MODERN_NET_VERSION: i32 = 7;

/// Legacy (net version < 7) replays replicate integer uu positions that boxcars still divides
/// by 100; this factor restores uu.
pub const LEGACY_LOCATION_SCALE: f32 = 100.0;

/// Car-centre height above which a car is considered off the floor for
/// [`HumanReplayStats::elevated_z30_fraction`]. A car resting on the floor sits at z ≈ 17 uu.
pub const ELEVATED_Z_THRESHOLD_UU: f32 = 30.0;

/// Standard Soccar arena half-extents used by the airborne heuristic (uu).
pub const SOCCAR_SIDE_WALL_X_UU: f32 = 4096.0;
/// Standard Soccar back-wall distance (uu).
pub const SOCCAR_BACK_WALL_Y_UU: f32 = 5120.0;
/// Standard Soccar ceiling height (uu).
pub const SOCCAR_CEILING_Z_UU: f32 = 2044.0;
/// Standard Soccar 45° corner planes: `|x| + |y| = 8064` (uu).
pub const SOCCAR_CORNER_SUM_UU: f32 = 8064.0;
/// Clearance from walls / ceiling / corners required by the airborne heuristic (covers the
/// 256 uu wall-floor ramps).
pub const AIRBORNE_WALL_MARGIN_UU: f32 = 300.0;

/// Maximum time between two consecutive frames for them to be treated as a contiguous pair.
pub const MAX_PAIR_GAP_S: f32 = 0.5;

/// Speed histogram resolution for percentile estimates (uu/s per bin).
pub const SPEED_HIST_BIN_UU_S: f64 = 10.0;
const SPEED_HIST_BINS: usize = 1000; // 0..10_000 uu/s; overflow clamps to the last bin

/// Hard cap on PRI actors per replay (guards memory on hostile input).
const MAX_PRI_ACTORS: usize = 512;

/// Map a replicated throttle/steer byte to `[-1, 1]` (0 → -1, 128 → 0, 255 → +1).
pub fn input_byte_to_unit(raw: u8) -> f32 {
    let v = f32::from(raw) - f32::from(INPUT_NEUTRAL_BYTE);
    if v < 0.0 { v / 128.0 } else { v / 127.0 }
}

/// Interpret `TAGame.CarComponent_TA:ReplicatedActive` (odd = active).
pub fn component_active_from_raw(raw: u8) -> bool {
    raw & 1 == 1
}

// ---------------------------------------------------------------------------------------------
// Public data model
// ---------------------------------------------------------------------------------------------

/// Rigid-body state as replicated in the replay.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct RigidBodySample {
    /// Location in Unreal units (legacy replays rescaled by [`LEGACY_LOCATION_SCALE`]).
    pub location: [f32; 3],
    /// Rotation quaternion `[x, y, z, w]` as decoded by boxcars. `None` for legacy replays
    /// (3-component encoding, boxcars sets `w = 0`) or when a component is non-finite.
    pub rotation: Option<[f32; 4]>,
    /// Linear velocity exactly as decoded by boxcars (replicated integer / 100); `None` while
    /// sleeping.
    pub linear_velocity_raw: Option<[f32; 3]>,
    /// Linear velocity in uu/s (`raw * LINEAR_VELOCITY_RAW_TO_UU_PER_S`); `None` while sleeping
    /// and for legacy replays (scale not established).
    pub linear_velocity_uu_s: Option<[f32; 3]>,
    /// Angular velocity exactly as decoded by boxcars; `None` while sleeping. Its physical unit
    /// is not validated by this crate.
    pub angular_velocity_raw: Option<[f32; 3]>,
    pub sleeping: bool,
}

impl RigidBodySample {
    fn from_boxcars(rb: &RigidBody, modern: bool) -> Self {
        let q = [rb.rotation.x, rb.rotation.y, rb.rotation.z, rb.rotation.w];
        let loc_scale = if modern { 1.0 } else { LEGACY_LOCATION_SCALE };
        let raw_v = rb.linear_velocity.map(|v| [v.x, v.y, v.z]);
        Self {
            location: [rb.location.x, rb.location.y, rb.location.z].map(|c| c * loc_scale),
            rotation: (modern && q.iter().all(|c| c.is_finite())).then_some(q),
            linear_velocity_raw: raw_v,
            linear_velocity_uu_s: raw_v
                .filter(|_| modern)
                .map(|v| v.map(|c| c * LINEAR_VELOCITY_RAW_TO_UU_PER_S)),
            angular_velocity_raw: rb.angular_velocity.map(|v| [v.x, v.y, v.z]),
            sleeping: rb.sleeping,
        }
    }

    /// Speed in uu/s; `None` while sleeping, for legacy replays, or when non-finite.
    pub fn speed_uu_s(&self) -> Option<f32> {
        let v = self.linear_velocity_uu_s?;
        let s = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
        s.is_finite().then_some(s)
    }
}

/// One player's state at one network frame (held values; see module docs).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct PlayerFrame {
    /// Replay-unique id of the car actor instance the player drives in this frame (`None`: no car,
    /// e.g. demolished, between goal reset and respawn, or spectating).
    pub car_instance: Option<u32>,
    /// Last replicated car rigid body.
    pub car: Option<RigidBodySample>,
    /// The car rigid body was replicated during this frame.
    pub car_rb_updated: bool,
    pub throttle_raw: Option<u8>,
    pub steer_raw: Option<u8>,
    /// Throttle mapped to `[-1, 1]` by [`input_byte_to_unit`].
    pub throttle: Option<f32>,
    /// Steer mapped to `[-1, 1]` by [`input_byte_to_unit`].
    pub steer: Option<f32>,
    pub throttle_updated: bool,
    pub steer_updated: bool,
    pub handbrake: Option<bool>,
    /// `TAGame.Vehicle_TA:bDriving` (no default assumed; `None` until replicated).
    pub driving: Option<bool>,
    pub boost_active: Option<bool>,
    pub boost_active_raw: Option<u8>,
    /// Replicated boost amount as a fraction of a full tank (`raw / 255`).
    pub boost_amount: Option<f32>,
    pub jump_active: Option<bool>,
    pub jump_active_raw: Option<u8>,
    pub double_jump_active: Option<bool>,
    pub double_jump_active_raw: Option<u8>,
    pub dodge_active: Option<bool>,
    pub dodge_active_raw: Option<u8>,
    /// `bUsingSecondaryCamera` (ball cam).
    pub ball_cam: Option<bool>,
    pub behind_view: Option<bool>,
    pub swivel: Option<bool>,
    pub camera_yaw: Option<u8>,
    pub camera_pitch: Option<u8>,
}

impl PlayerFrame {
    fn is_empty(&self) -> bool {
        self.car_instance.is_none() && self.ball_cam.is_none() && self.camera_yaw.is_none()
    }
}

/// A player's identity and full per-frame series (`frames.len() == ReplayFrames::times.len()`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PlayerTrack {
    pub name: Option<String>,
    /// 0 = blue, 1 = orange (from the `Archetypes.Teams.TeamN` actor linked by
    /// `Engine.PlayerReplicationInfo:Team`).
    pub team: Option<u8>,
    pub platform: Option<String>,
    pub online_id: Option<String>,
    /// `Engine.PlayerReplicationInfo:bBot`, falling back to the header `PlayerStats` entry.
    pub is_bot: Option<bool>,
    /// PRI actor ids merged into this player (a reconnect creates a new PRI).
    pub pri_actor_ids: Vec<i32>,
    pub frames: Vec<PlayerFrame>,
}

impl PlayerTrack {
    /// Number of frames in which the player had a car.
    pub fn car_frame_count(&self) -> usize {
        self.frames.iter().filter(|f| f.car_instance.is_some()).count()
    }
    /// Number of frames with a known car rigid body.
    pub fn trajectory_len(&self) -> usize {
        self.frames.iter().filter(|f| f.car.is_some()).count()
    }
}

/// Header entry from the `PlayerStats` property.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HeaderPlayer {
    pub name: Option<String>,
    pub team: Option<i32>,
    pub is_bot: Option<bool>,
    pub platform: Option<String>,
}

/// Replay-level metadata (header properties plus network-level game info).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ReplayMeta {
    pub game_type: String,
    pub major_version: i32,
    pub minor_version: i32,
    pub net_version: Option<i32>,
    pub build_version: Option<String>,
    pub replay_id: Option<String>,
    pub date: Option<String>,
    pub map_name: Option<String>,
    pub match_type: Option<String>,
    pub team_size: Option<i32>,
    pub team0_score: Option<i32>,
    pub team1_score: Option<i32>,
    pub record_fps: Option<f32>,
    pub header_num_frames: Option<i32>,
    /// `ProjectX.GRI_X:ReplicatedGamePlaylist` (raw playlist id, first value seen).
    pub playlist_id: Option<i32>,
    pub header_players: Vec<HeaderPlayer>,
}

/// Extraction bookkeeping; makes missing or unlinked data visible instead of silently dropped.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ReplayFrameDiagnostics {
    pub network_frames: usize,
    /// Number of updates seen per tracked attribute name.
    pub attribute_update_counts: BTreeMap<String, u64>,
    /// Tracked attribute names that never appeared in the network stream.
    pub tracked_attributes_not_seen: Vec<String>,
    pub car_actors_spawned: u64,
    pub ball_actors_spawned: u64,
    pub pri_actors_spawned: u64,
    pub camera_actors_spawned: u64,
    /// Car-alive frames whose car could not be linked to a PRI.
    pub car_frames_unlinked: u64,
    /// Car-alive frames of hidden cars (demolition wrecks); excluded from player series.
    pub hidden_car_frames: u64,
    /// Rigid bodies decoded with the legacy (net version < 7) encoding.
    pub legacy_rigid_body_encoding: bool,
    /// Frames in which two live, visible cars claimed the same PRI (newest car instance wins).
    pub car_pri_conflict_frames: u64,
    /// Component-alive frames whose component could not be linked to a live, visible, PRI-linked
    /// car (includes components of hidden demolition wrecks).
    pub component_frames_unlinked: u64,
    pub camera_frames_unlinked: u64,
    /// Actor ids that were both spawned and deleted inside a single frame (order ambiguous in
    /// the decoded frame; treated as delete-then-spawn).
    pub same_frame_spawn_delete: u64,
    /// PRI actors with neither car nor camera data (spectators / lobby-only PRIs), by name.
    pub pris_without_frames: Vec<String>,
    /// Frames in which more than one ball actor was alive (the lowest actor id is reported).
    pub multi_ball_frames: u64,
}

/// Decoded per-frame time series of a replay.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ReplayFrames {
    pub meta: ReplayMeta,
    /// `frame.time` (seconds) per network frame.
    pub times: Vec<f32>,
    /// `frame.delta` (seconds) per network frame.
    pub deltas: Vec<f32>,
    pub players: Vec<PlayerTrack>,
    /// Held rigid body of the (lowest-id live) ball actor per frame.
    pub ball: Vec<Option<RigidBodySample>>,
    /// The reported ball's rigid body was replicated during this frame.
    pub ball_rb_updated: Vec<bool>,
    pub diagnostics: ReplayFrameDiagnostics,
}

/// Result of [`ReplayFrames::velocity_scale_check`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct VelocityScaleCheck {
    /// Median of `|Δlocation / Δt| / |linear_velocity_uu_s|` over consecutive fresh rigid-body
    /// updates. ≈ 1 when [`LINEAR_VELOCITY_RAW_TO_UU_PER_S`] is right for this replay.
    pub median_ratio: f64,
    pub samples: u64,
}

impl ReplayFrames {
    /// Replay duration from first to last frame time (seconds).
    pub fn duration_s(&self) -> Option<f64> {
        let (Some(a), Some(b)) = (self.times.first(), self.times.last()) else {
            return None;
        };
        let d = f64::from(*b) - f64::from(*a);
        (d.is_finite() && d > 0.0).then_some(d)
    }

    /// Players that drove a car in at least one frame.
    pub fn players_with_cars(&self) -> impl Iterator<Item = &PlayerTrack> {
        self.players.iter().filter(|p| p.car_frame_count() > 0)
    }

    /// Empirical check of the linear-velocity scale: compares finite differences of position
    /// between two consecutive frames that *both* carried a fresh rigid-body update of the same
    /// car (and the ball) with the replicated velocity. Only moving bodies (finite difference
    /// speed > 500 uu/s) over gaps ≤ 0.1 s are used, which keeps curvature error small.
    pub fn velocity_scale_check(&self) -> Option<VelocityScaleCheck> {
        let mut ratios: Vec<f64> = Vec::new();
        let mut push = |prev: &RigidBodySample, cur: &RigidBodySample, dt: f64| {
            let (Some(v0), Some(v1)) = (prev.linear_velocity_uu_s, cur.linear_velocity_uu_s) else {
                return;
            };
            let d: Vec<f64> = (0..3)
                .map(|k| f64::from(cur.location[k]) - f64::from(prev.location[k]))
                .collect();
            let fd = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt() / dt;
            let vm = |v: [f32; 3]| {
                (f64::from(v[0]).powi(2) + f64::from(v[1]).powi(2) + f64::from(v[2]).powi(2))
                    .sqrt()
            };
            let raw = 0.5 * (vm(v0) + vm(v1));
            if fd > 500.0 && raw > 1e-3 && fd.is_finite() && raw.is_finite() {
                ratios.push(fd / raw);
            }
        };
        for i in 1..self.times.len() {
            let dt = f64::from(self.times[i]) - f64::from(self.times[i - 1]);
            if !(dt > 0.0 && dt <= 0.1) {
                continue;
            }
            for p in &self.players {
                let (Some(a), Some(b)) = (p.frames.get(i - 1), p.frames.get(i)) else {
                    continue;
                };
                if a.car_rb_updated
                    && b.car_rb_updated
                    && a.car_instance.is_some()
                    && a.car_instance == b.car_instance
                    && let (Some(ra), Some(rb)) = (&a.car, &b.car)
                {
                    push(ra, rb, dt);
                }
            }
            let upd = |k: usize| self.ball_rb_updated.get(k).copied().unwrap_or(false);
            if upd(i - 1)
                && upd(i)
                && let (Some(Some(ra)), Some(Some(rb))) = (self.ball.get(i - 1), self.ball.get(i))
            {
                push(ra, rb, dt);
            }
        }
        if ratios.is_empty() {
            return None;
        }
        ratios.sort_by(f64::total_cmp);
        Some(VelocityScaleCheck {
            median_ratio: ratios[ratios.len() / 2],
            samples: ratios.len() as u64,
        })
    }
}

// ---------------------------------------------------------------------------------------------
// Attribute / object classification
// ---------------------------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Tracked {
    PriName,
    PriTeam,
    PriUniqueId,
    PriBot,
    PriBallCam,
    PriBehindView,
    PriCameraYaw,
    PriCameraPitch,
    PawnPri,
    Hidden,
    RbState,
    Throttle,
    Steer,
    Handbrake,
    Driving,
    ComponentVehicle,
    ComponentActive,
    BoostAmountByte,
    BoostReplicated,
    CamPri,
    CamBallCam,
    CamBehindView,
    CamSwivel,
    CamYaw,
    CamPitch,
    Playlist,
}

const TRACKED_ATTRIBUTES: &[(&str, Tracked)] = &[
    ("Engine.PlayerReplicationInfo:PlayerName", Tracked::PriName),
    ("Engine.PlayerReplicationInfo:Team", Tracked::PriTeam),
    ("Engine.PlayerReplicationInfo:UniqueId", Tracked::PriUniqueId),
    ("Engine.PlayerReplicationInfo:bBot", Tracked::PriBot),
    ("TAGame.PRI_TA:bUsingSecondaryCamera", Tracked::PriBallCam),
    ("TAGame.PRI_TA:bUsingBehindView", Tracked::PriBehindView),
    ("TAGame.PRI_TA:CameraYaw", Tracked::PriCameraYaw),
    ("TAGame.PRI_TA:CameraPitch", Tracked::PriCameraPitch),
    ("Engine.Pawn:PlayerReplicationInfo", Tracked::PawnPri),
    ("Engine.Actor:bHidden", Tracked::Hidden),
    ("TAGame.RBActor_TA:ReplicatedRBState", Tracked::RbState),
    ("TAGame.Vehicle_TA:ReplicatedThrottle", Tracked::Throttle),
    ("TAGame.Vehicle_TA:ReplicatedSteer", Tracked::Steer),
    ("TAGame.Vehicle_TA:bReplicatedHandbrake", Tracked::Handbrake),
    ("TAGame.Vehicle_TA:bDriving", Tracked::Driving),
    ("TAGame.CarComponent_TA:Vehicle", Tracked::ComponentVehicle),
    ("TAGame.CarComponent_TA:ReplicatedActive", Tracked::ComponentActive),
    ("TAGame.CarComponent_Boost_TA:ReplicatedBoostAmount", Tracked::BoostAmountByte),
    ("TAGame.CarComponent_Boost_TA:ReplicatedBoost", Tracked::BoostReplicated),
    ("TAGame.CameraSettingsActor_TA:PRI", Tracked::CamPri),
    ("TAGame.CameraSettingsActor_TA:bUsingSecondaryCamera", Tracked::CamBallCam),
    ("TAGame.CameraSettingsActor_TA:bUsingBehindView", Tracked::CamBehindView),
    ("TAGame.CameraSettingsActor_TA:bUsingSwivel", Tracked::CamSwivel),
    ("TAGame.CameraSettingsActor_TA:CameraYaw", Tracked::CamYaw),
    ("TAGame.CameraSettingsActor_TA:CameraPitch", Tracked::CamPitch),
    ("ProjectX.GRI_X:ReplicatedGamePlaylist", Tracked::Playlist),
];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ComponentKind {
    Boost,
    Jump,
    DoubleJump,
    Dodge,
    Other,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ActorKind {
    Pri,
    Car,
    Ball,
    Component(ComponentKind),
    CameraSettings,
    Team(u8),
    Other,
}

fn classify_object(name: &str) -> ActorKind {
    if name.contains("Default__PRI_") {
        return ActorKind::Pri;
    }
    if name.contains("Default__CameraSettingsActor_TA") {
        return ActorKind::CameraSettings;
    }
    if let Some(rest) = name.strip_prefix("Archetypes.Car.") {
        return if rest.contains("PostGameLobby") { ActorKind::Other } else { ActorKind::Car };
    }
    if let Some(rest) = name.strip_prefix("Archetypes.CarComponents.") {
        let is = |base: &str| rest == base || rest.starts_with(&format!("{base}_"));
        let kind = if is("CarComponent_Boost") {
            ComponentKind::Boost
        } else if is("CarComponent_Jump") {
            ComponentKind::Jump
        } else if is("CarComponent_DoubleJump") {
            ComponentKind::DoubleJump
        } else if is("CarComponent_Dodge") {
            ComponentKind::Dodge
        } else {
            ComponentKind::Other
        };
        return ActorKind::Component(kind);
    }
    if let Some(rest) = name.strip_prefix("Archetypes.Ball.") {
        return if rest.contains("Component") || rest.contains("Spawner") {
            ActorKind::Other
        } else {
            ActorKind::Ball
        };
    }
    if let Some(rest) = name.strip_prefix("Archetypes.Teams.Team") {
        return match rest.as_bytes().first() {
            Some(b'0') => ActorKind::Team(0),
            Some(b'1') => ActorKind::Team(1),
            _ => ActorKind::Other,
        };
    }
    ActorKind::Other
}

fn platform_of(id: &UniqueId) -> (Option<String>, Option<String>) {
    let (p, i) = match &id.remote_id {
        RemoteId::Steam(v) => ("Steam", Some(v.to_string())),
        RemoteId::Epic(s) => ("Epic", Some(s.clone())),
        RemoteId::PlayStation(p) => ("PlayStation", Some(p.online_id.to_string())),
        RemoteId::PsyNet(p) => ("PsyNet", Some(p.online_id.to_string())),
        RemoteId::Switch(s) => ("Switch", Some(s.online_id.to_string())),
        RemoteId::Xbox(v) => ("Xbox", Some(v.to_string())),
        RemoteId::QQ(v) => ("QQ", Some(v.to_string())),
        RemoteId::SplitScreen(v) => ("SplitScreen", Some(v.to_string())),
        _ => ("Unknown", None),
    };
    (Some(p.to_string()), i.filter(|s| !s.is_empty() && s != "0"))
}

// ---------------------------------------------------------------------------------------------
// Actor tracking
// ---------------------------------------------------------------------------------------------

#[derive(Debug, Default, Clone, Copy)]
struct CameraState {
    seen: bool,
    ball_cam: Option<bool>,
    behind_view: Option<bool>,
    swivel: Option<bool>,
    yaw: Option<u8>,
    pitch: Option<u8>,
}

/// Which boolean camera properties exist in a replay's object table (only those get the
/// archetype-default `false` when never replicated).
#[derive(Debug, Default, Clone, Copy)]
struct CamPresence {
    ball_cam: bool,
    behind_view: bool,
    swivel: bool,
}

fn with_default(v: Option<bool>, present: bool) -> Option<bool> {
    v.or(present.then_some(false))
}

impl CameraState {
    fn write(&self, f: &mut PlayerFrame, p: CamPresence) {
        f.ball_cam = with_default(self.ball_cam, p.ball_cam);
        f.behind_view = with_default(self.behind_view, p.behind_view);
        f.swivel = with_default(self.swivel, p.swivel);
        f.camera_yaw = self.yaw;
        f.camera_pitch = self.pitch;
    }
}

struct PriActor {
    slot: usize,
    camera: CameraState,
}

struct CarActor {
    instance: u32,
    pri_actor: Option<i32>,
    pri_slot: Option<usize>,
    rb: Option<RigidBodySample>,
    rb_updated: bool,
    throttle: Option<u8>,
    steer: Option<u8>,
    throttle_updated: bool,
    steer_updated: bool,
    handbrake: Option<bool>,
    driving: Option<bool>,
    hidden: bool,
}

struct ComponentActor {
    kind: ComponentKind,
    /// (car actor id, car instance) at link time.
    vehicle: Option<(i32, u32)>,
    active_raw: Option<u8>,
    boost_amount_raw: Option<u8>,
}

struct CameraActor {
    pri_actor: Option<i32>,
    pri_slot: Option<usize>,
    state: CameraState,
}

struct BallActor {
    rb: Option<RigidBodySample>,
    updated: bool,
}

struct Slot {
    name: Option<String>,
    team: Option<u8>,
    team_actor: Option<i32>,
    platform: Option<String>,
    online_id: Option<String>,
    is_bot: Option<bool>,
    pri_actor_id: i32,
    frames: Vec<PlayerFrame>,
}

struct Tracker<'r> {
    n_frames: usize,
    modern_rb: bool,
    has_handbrake: bool,
    has_component_active: bool,
    cam_actor_presence: CamPresence,
    pri_cam_presence: CamPresence,
    has_camera_actor_class: bool,
    object_kind: Vec<ActorKind>,
    object_tracked: Vec<Option<usize>>,
    update_counts: Vec<u64>,
    kinds: HashMap<i32, ActorKind>,
    team_actors: HashMap<i32, u8>,
    pris: HashMap<i32, PriActor>,
    cars: HashMap<i32, CarActor>,
    components: HashMap<i32, ComponentActor>,
    cameras: HashMap<i32, CameraActor>,
    balls: HashMap<i32, BallActor>,
    slots: Vec<Slot>,
    next_car_instance: u32,
    meta: &'r mut ReplayMeta,
    diag: ReplayFrameDiagnostics,
    ball: Vec<Option<RigidBodySample>>,
    ball_updated: Vec<bool>,
}

impl<'r> Tracker<'r> {
    fn new(replay: &Replay, n_frames: usize, meta: &'r mut ReplayMeta) -> Self {
        let by_name: HashMap<&str, usize> = TRACKED_ATTRIBUTES
            .iter()
            .enumerate()
            .map(|(i, (n, _))| (*n, i))
            .collect();
        let has = |n: &str| replay.objects.iter().any(|o| o == n);
        Self {
            n_frames,
            modern_rb: replay.net_version.unwrap_or(0) >= MIN_MODERN_NET_VERSION,
            has_handbrake: has("TAGame.Vehicle_TA:bReplicatedHandbrake"),
            has_component_active: has("TAGame.CarComponent_TA:ReplicatedActive"),
            cam_actor_presence: CamPresence {
                ball_cam: has("TAGame.CameraSettingsActor_TA:bUsingSecondaryCamera"),
                behind_view: has("TAGame.CameraSettingsActor_TA:bUsingBehindView"),
                swivel: has("TAGame.CameraSettingsActor_TA:bUsingSwivel"),
            },
            pri_cam_presence: CamPresence {
                ball_cam: has("TAGame.PRI_TA:bUsingSecondaryCamera"),
                behind_view: has("TAGame.PRI_TA:bUsingBehindView"),
                swivel: false,
            },
            has_camera_actor_class: has("TAGame.Default__CameraSettingsActor_TA"),
            object_kind: replay.objects.iter().map(|o| classify_object(o)).collect(),
            object_tracked: replay
                .objects
                .iter()
                .map(|o| by_name.get(o.as_str()).copied())
                .collect(),
            update_counts: vec![0; TRACKED_ATTRIBUTES.len()],
            kinds: HashMap::new(),
            team_actors: HashMap::new(),
            pris: HashMap::new(),
            cars: HashMap::new(),
            components: HashMap::new(),
            cameras: HashMap::new(),
            balls: HashMap::new(),
            slots: Vec::new(),
            next_car_instance: 0,
            meta,
            diag: ReplayFrameDiagnostics::default(),
            ball: vec![None; n_frames],
            ball_updated: vec![false; n_frames],
        }
    }

    fn delete(&mut self, id: i32) {
        self.kinds.remove(&id);
        self.pris.remove(&id);
        self.cars.remove(&id);
        self.components.remove(&id);
        self.cameras.remove(&id);
        self.balls.remove(&id);
        // team_actors intentionally kept: team actors live for the whole match.
    }

    fn spawn(&mut self, id: i32, object: usize) -> Result<()> {
        self.delete(id);
        let kind = self.object_kind.get(object).copied().unwrap_or(ActorKind::Other);
        self.kinds.insert(id, kind);
        match kind {
            ActorKind::Pri => {
                if self.slots.len() >= MAX_PRI_ACTORS {
                    bail!("more than {MAX_PRI_ACTORS} PRI actors; refusing to continue");
                }
                self.diag.pri_actors_spawned += 1;
                self.slots.push(Slot {
                    name: None,
                    team: None,
                    team_actor: None,
                    platform: None,
                    online_id: None,
                    is_bot: None,
                    pri_actor_id: id,
                    frames: Vec::new(),
                });
                self.pris.insert(
                    id,
                    PriActor {
                        slot: self.slots.len() - 1,
                        camera: CameraState::default(),
                    },
                );
            }
            ActorKind::Car => {
                self.diag.car_actors_spawned += 1;
                self.next_car_instance = self.next_car_instance.wrapping_add(1);
                self.cars.insert(
                    id,
                    CarActor {
                        instance: self.next_car_instance,
                        pri_actor: None,
                        pri_slot: None,
                        rb: None,
                        rb_updated: false,
                        throttle: None,
                        steer: None,
                        throttle_updated: false,
                        steer_updated: false,
                        handbrake: None,
                        driving: None,
                        hidden: false,
                    },
                );
            }
            ActorKind::Ball => {
                self.diag.ball_actors_spawned += 1;
                self.balls.insert(id, BallActor { rb: None, updated: false });
            }
            ActorKind::Component(kind) => {
                self.components.insert(
                    id,
                    ComponentActor {
                        kind,
                        vehicle: None,
                        active_raw: None,
                        boost_amount_raw: None,
                    },
                );
            }
            ActorKind::CameraSettings => {
                self.diag.camera_actors_spawned += 1;
                self.cameras.insert(
                    id,
                    CameraActor {
                        pri_actor: None,
                        pri_slot: None,
                        state: CameraState::default(),
                    },
                );
            }
            ActorKind::Team(t) => {
                self.team_actors.insert(id, t);
            }
            ActorKind::Other => {}
        }
        Ok(())
    }

    fn update(&mut self, actor: i32, object: usize, attr: &Attribute) {
        let Some(ti) = self.object_tracked.get(object).copied().flatten() else {
            return;
        };
        self.update_counts[ti] += 1;
        let tracked = TRACKED_ATTRIBUTES[ti].1;
        let pri_slot = self.pris.get(&actor).map(|p| p.slot);
        match (tracked, attr) {
            (Tracked::Playlist, Attribute::Int(v)) => {
                if self.meta.playlist_id.is_none() {
                    self.meta.playlist_id = Some(*v);
                }
            }
            (Tracked::PriName, Attribute::String(s)) => {
                if let Some(slot) = pri_slot {
                    self.slots[slot].name = Some(s.clone());
                }
            }
            (Tracked::PriTeam, Attribute::ActiveActor(a)) => {
                if let Some(slot) = pri_slot {
                    let team_actor = (a.active && a.actor.0 >= 0).then_some(a.actor.0);
                    self.slots[slot].team_actor = team_actor;
                    self.slots[slot].team =
                        team_actor.and_then(|t| self.team_actors.get(&t).copied());
                }
            }
            (Tracked::PriUniqueId, Attribute::UniqueId(u)) => {
                if let Some(slot) = pri_slot {
                    let (p, i) = platform_of(u);
                    self.slots[slot].platform = p;
                    self.slots[slot].online_id = i;
                }
            }
            (Tracked::PriBot, Attribute::Boolean(b)) => {
                if let Some(slot) = pri_slot {
                    self.slots[slot].is_bot = Some(*b);
                }
            }
            (Tracked::PriBallCam, Attribute::Boolean(b)) => {
                if let Some(p) = self.pris.get_mut(&actor) {
                    p.camera.seen = true;
                    p.camera.ball_cam = Some(*b);
                }
            }
            (Tracked::PriBehindView, Attribute::Boolean(b)) => {
                if let Some(p) = self.pris.get_mut(&actor) {
                    p.camera.seen = true;
                    p.camera.behind_view = Some(*b);
                }
            }
            (Tracked::PriCameraYaw, Attribute::Byte(b)) => {
                if let Some(p) = self.pris.get_mut(&actor) {
                    p.camera.seen = true;
                    p.camera.yaw = Some(*b);
                }
            }
            (Tracked::PriCameraPitch, Attribute::Byte(b)) => {
                if let Some(p) = self.pris.get_mut(&actor) {
                    p.camera.seen = true;
                    p.camera.pitch = Some(*b);
                }
            }
            (Tracked::PawnPri, Attribute::ActiveActor(a)) => {
                let target = (a.active && a.actor.0 >= 0).then_some(a.actor.0);
                let slot = target.and_then(|t| self.pris.get(&t)).map(|p| p.slot);
                if let Some(c) = self.cars.get_mut(&actor) {
                    c.pri_actor = target;
                    c.pri_slot = slot;
                }
            }
            (Tracked::Hidden, Attribute::Boolean(b)) => {
                if let Some(c) = self.cars.get_mut(&actor) {
                    c.hidden = *b;
                }
            }
            (Tracked::RbState, Attribute::RigidBody(rb)) => {
                let s = RigidBodySample::from_boxcars(rb, self.modern_rb);
                if let Some(c) = self.cars.get_mut(&actor) {
                    c.rb = Some(s);
                    c.rb_updated = true;
                } else if let Some(b) = self.balls.get_mut(&actor) {
                    b.rb = Some(s);
                    b.updated = true;
                }
            }
            (Tracked::Throttle, Attribute::Byte(v)) => {
                if let Some(c) = self.cars.get_mut(&actor) {
                    c.throttle = Some(*v);
                    c.throttle_updated = true;
                }
            }
            (Tracked::Steer, Attribute::Byte(v)) => {
                if let Some(c) = self.cars.get_mut(&actor) {
                    c.steer = Some(*v);
                    c.steer_updated = true;
                }
            }
            (Tracked::Handbrake, Attribute::Boolean(b)) => {
                if let Some(c) = self.cars.get_mut(&actor) {
                    c.handbrake = Some(*b);
                }
            }
            (Tracked::Driving, Attribute::Boolean(b)) => {
                if let Some(c) = self.cars.get_mut(&actor) {
                    c.driving = Some(*b);
                }
            }
            (Tracked::ComponentVehicle, Attribute::ActiveActor(a)) => {
                let link = (a.active && a.actor.0 >= 0)
                    .then_some(a.actor.0)
                    .and_then(|car| self.cars.get(&car).map(|c| (car, c.instance)));
                if let Some(comp) = self.components.get_mut(&actor) {
                    comp.vehicle = link;
                }
            }
            (Tracked::ComponentActive, Attribute::Byte(v)) => {
                if let Some(comp) = self.components.get_mut(&actor) {
                    comp.active_raw = Some(*v);
                }
            }
            (Tracked::BoostAmountByte, Attribute::Byte(v)) => {
                if let Some(comp) = self.components.get_mut(&actor) {
                    comp.boost_amount_raw = Some(*v);
                }
            }
            (Tracked::BoostReplicated, Attribute::ReplicatedBoost(rbst)) => {
                if let Some(comp) = self.components.get_mut(&actor) {
                    comp.boost_amount_raw = Some(rbst.boost_amount);
                }
            }
            (Tracked::CamPri, Attribute::ActiveActor(a)) => {
                let target = (a.active && a.actor.0 >= 0).then_some(a.actor.0);
                let slot = target.and_then(|t| self.pris.get(&t)).map(|p| p.slot);
                if let Some(c) = self.cameras.get_mut(&actor) {
                    c.pri_actor = target;
                    c.pri_slot = slot;
                }
            }
            (Tracked::CamBallCam, Attribute::Boolean(b)) => {
                if let Some(c) = self.cameras.get_mut(&actor) {
                    c.state.ball_cam = Some(*b);
                }
            }
            (Tracked::CamBehindView, Attribute::Boolean(b)) => {
                if let Some(c) = self.cameras.get_mut(&actor) {
                    c.state.behind_view = Some(*b);
                }
            }
            (Tracked::CamSwivel, Attribute::Boolean(b)) => {
                if let Some(c) = self.cameras.get_mut(&actor) {
                    c.state.swivel = Some(*b);
                }
            }
            (Tracked::CamYaw, Attribute::Byte(v)) => {
                if let Some(c) = self.cameras.get_mut(&actor) {
                    c.state.yaw = Some(*v);
                }
            }
            (Tracked::CamPitch, Attribute::Byte(v)) => {
                if let Some(c) = self.cameras.get_mut(&actor) {
                    c.state.pitch = Some(*v);
                }
            }
            // Attribute present but with an unexpected payload type: counted, otherwise ignored.
            _ => {}
        }
    }

    fn slot_frame(&mut self, slot: usize, fi: usize) -> &mut PlayerFrame {
        let n = self.n_frames;
        let frames = &mut self.slots[slot].frames;
        if frames.is_empty() {
            frames.resize(n, PlayerFrame::default());
        }
        &mut frames[fi]
    }

    fn snapshot(&mut self, fi: usize) {
        // Cars -> player frames.
        let has_handbrake = self.has_handbrake;
        let mut car_slots: Vec<(i32, u32, usize)> = Vec::with_capacity(self.cars.len());
        // Oldest instance first so that the newest live car of a player is written last.
        let mut car_ids: Vec<(u32, i32)> = self.cars.iter().map(|(id, c)| (c.instance, *id)).collect();
        car_ids.sort_unstable();
        for (_, id) in car_ids {
            if self.cars.get(&id).is_some_and(|c| c.hidden) {
                self.diag.hidden_car_frames += 1;
                continue;
            }
            let (slot, instance) = {
                let pris = &self.pris;
                let Some(car) = self.cars.get_mut(&id) else { continue };
                if car.pri_slot.is_none()
                    && let Some(pa) = car.pri_actor
                {
                    car.pri_slot = pris.get(&pa).map(|p| p.slot);
                }
                (car.pri_slot, car.instance)
            };
            let Some(slot) = slot else {
                self.diag.car_frames_unlinked += 1;
                continue;
            };
            car_slots.push((id, instance, slot));
            let Some(car) = self.cars.get(&id) else { continue };
            let (rb, rb_updated, throttle, steer, tu, su, hb, drv) = (
                car.rb,
                car.rb_updated,
                car.throttle,
                car.steer,
                car.throttle_updated,
                car.steer_updated,
                car.handbrake,
                car.driving,
            );
            let f = self.slot_frame(slot, fi);
            if f.car_instance.is_some() {
                self.diag.car_pri_conflict_frames += 1;
            }
            let f = self.slot_frame(slot, fi);
            f.car_instance = Some(instance);
            f.car = rb;
            f.car_rb_updated = rb_updated;
            f.throttle_raw = throttle;
            f.steer_raw = steer;
            f.throttle = throttle.map(input_byte_to_unit);
            f.steer = steer.map(input_byte_to_unit);
            f.throttle_updated = tu;
            f.steer_updated = su;
            f.handbrake = with_default(hb, has_handbrake);
            f.driving = drv;
        }

        // Components -> player frames of their car.
        let mut comp_ids: Vec<i32> = self.components.keys().copied().collect();
        comp_ids.sort_unstable();
        for id in comp_ids {
            let Some(comp) = self.components.get(&id) else { continue };
            let (kind, vehicle, active_raw, amount) =
                (comp.kind, comp.vehicle, comp.active_raw, comp.boost_amount_raw);
            if kind == ComponentKind::Other {
                continue;
            }
            let slot = vehicle.and_then(|(car, inst)| {
                car_slots
                    .iter()
                    .find(|(c, i, _)| *c == car && *i == inst)
                    .map(|(_, _, s)| *s)
            });
            let Some(slot) = slot else {
                self.diag.component_frames_unlinked += 1;
                continue;
            };
            let active = with_default(
                active_raw.map(component_active_from_raw),
                self.has_component_active,
            );
            let f = self.slot_frame(slot, fi);
            match kind {
                ComponentKind::Boost => {
                    f.boost_active = active;
                    f.boost_active_raw = active_raw;
                    f.boost_amount = amount.map(|a| f32::from(a) / 255.0);
                }
                ComponentKind::Jump => {
                    f.jump_active = active;
                    f.jump_active_raw = active_raw;
                }
                ComponentKind::DoubleJump => {
                    f.double_jump_active = active;
                    f.double_jump_active_raw = active_raw;
                }
                ComponentKind::Dodge => {
                    f.dodge_active = active;
                    f.dodge_active_raw = active_raw;
                }
                ComponentKind::Other => {}
            }
        }

        // Camera settings actors -> player frames.
        let mut cam_ids: Vec<i32> = self.cameras.keys().copied().collect();
        cam_ids.sort_unstable();
        let mut cam_written: Vec<usize> = Vec::new();
        for id in cam_ids {
            let slot = {
                let pris = &self.pris;
                let Some(cam) = self.cameras.get_mut(&id) else { continue };
                if cam.pri_slot.is_none()
                    && let Some(pa) = cam.pri_actor
                {
                    cam.pri_slot = pris.get(&pa).map(|p| p.slot);
                }
                cam.pri_slot
            };
            let Some(slot) = slot else {
                self.diag.camera_frames_unlinked += 1;
                continue;
            };
            let Some(state) = self.cameras.get(&id).map(|c| c.state) else { continue };
            let presence = self.cam_actor_presence;
            state.write(self.slot_frame(slot, fi), presence);
            cam_written.push(slot);
        }
        // Legacy PRI-level camera attributes: used when the replay has no camera-settings actor
        // class at all, or when the PRI actually replicated them.
        let legacy_all = !self.has_camera_actor_class
            && (self.pri_cam_presence.ball_cam || self.pri_cam_presence.behind_view);
        let legacy: Vec<(usize, CameraState)> = self
            .pris
            .values()
            .filter(|p| (legacy_all || p.camera.seen) && !cam_written.contains(&p.slot))
            .map(|p| (p.slot, p.camera))
            .collect();
        let presence = self.pri_cam_presence;
        for (slot, state) in legacy {
            // Only write into frames that already belong to a player (avoid allocating series
            // for spectator PRIs that never had a car).
            if !self.slots[slot].frames.is_empty() || state.seen {
                state.write(self.slot_frame(slot, fi), presence);
            }
        }

        // Ball.
        let mut live_balls = self.balls.iter().filter(|(_, b)| b.rb.is_some());
        let first = live_balls.next();
        let mut best = first.map(|(id, b)| (*id, b.rb, b.updated));
        let mut extra = false;
        for (id, b) in live_balls {
            extra = true;
            if best.is_none_or(|(bid, _, _)| *id < bid) {
                best = Some((*id, b.rb, b.updated));
            }
        }
        if extra {
            self.diag.multi_ball_frames += 1;
        }
        if let Some((_, rb, upd)) = best {
            self.ball[fi] = rb;
            self.ball_updated[fi] = upd;
        }

        // Reset per-frame update flags.
        for c in self.cars.values_mut() {
            c.rb_updated = false;
            c.throttle_updated = false;
            c.steer_updated = false;
        }
        for b in self.balls.values_mut() {
            b.updated = false;
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Header metadata
// ---------------------------------------------------------------------------------------------

fn header_prop<'a>(props: &'a [(String, HeaderProp)], key: &str) -> Option<&'a HeaderProp> {
    props.iter().find(|(k, _)| k == key).map(|(_, v)| v)
}

fn header_meta(replay: &Replay) -> ReplayMeta {
    let p = &replay.properties;
    let s = |k: &str| header_prop(p, k).and_then(|v| v.as_string()).map(str::to_string);
    let i = |k: &str| header_prop(p, k).and_then(HeaderProp::as_i32);
    let header_players = header_prop(p, "PlayerStats")
        .and_then(HeaderProp::as_array)
        .map(|arr| {
            arr.iter()
                .map(|fields| {
                    let get = |k: &str| fields.iter().find(|(n, _)| n == k).map(|(_, v)| v);
                    HeaderPlayer {
                        name: get("Name").and_then(|v| v.as_string()).map(str::to_string),
                        team: get("Team").and_then(HeaderProp::as_i32),
                        is_bot: get("bBot").and_then(HeaderProp::as_bool),
                        platform: get("Platform").and_then(|v| match v {
                            HeaderProp::Byte { value, .. } => value.clone(),
                            other => other.as_string().map(str::to_string),
                        }),
                    }
                })
                .collect()
        })
        .unwrap_or_default();
    ReplayMeta {
        game_type: replay.game_type.clone(),
        major_version: replay.major_version,
        minor_version: replay.minor_version,
        net_version: replay.net_version,
        build_version: s("BuildVersion"),
        replay_id: s("Id"),
        date: s("Date"),
        map_name: s("MapName"),
        match_type: s("MatchType"),
        team_size: i("TeamSize"),
        team0_score: i("Team0Score"),
        team1_score: i("Team1Score"),
        record_fps: header_prop(p, "RecordFPS").and_then(HeaderProp::as_float),
        header_num_frames: i("NumFrames"),
        playlist_id: None,
        header_players,
    }
}

// ---------------------------------------------------------------------------------------------
// Parsing entry point
// ---------------------------------------------------------------------------------------------

/// Parse a replay's header and full network stream and rebuild per-player time series.
///
/// Returns `Err` (never panics) when the header or the network data cannot be decoded, or when
/// the replay contains no network frames.
pub fn parse_replay_frames(bytes: &[u8]) -> Result<ReplayFrames> {
    let replay = ParserBuilder::new(bytes)
        .must_parse_network_data()
        .on_error_check_crc()
        .parse()
        .context("boxcars failed to parse replay (header or network data)")?;
    let frames = match &replay.network_frames {
        Some(nf) if !nf.frames.is_empty() => &nf.frames,
        _ => bail!("replay has no network frames"),
    };
    let n = frames.len();
    let mut meta = header_meta(&replay);
    let mut tracker = Tracker::new(&replay, n, &mut meta);
    let mut times = Vec::with_capacity(n);
    let mut deltas = Vec::with_capacity(n);

    for (fi, frame) in frames.iter().enumerate() {
        times.push(frame.time);
        deltas.push(frame.delta);
        for d in &frame.deleted_actors {
            if frame.new_actors.iter().any(|a| a.actor_id == *d) {
                tracker.diag.same_frame_spawn_delete += 1;
            }
            tracker.delete(d.0);
        }
        for a in &frame.new_actors {
            tracker.spawn(a.actor_id.0, usize::from(a.object_id))?;
        }
        for u in &frame.updated_actors {
            tracker.update(u.actor_id.0, usize::from(u.object_id), &u.attribute);
        }
        tracker.snapshot(fi);
    }

    // Diagnostics: attribute coverage.
    let mut diag = std::mem::take(&mut tracker.diag);
    diag.network_frames = n;
    diag.legacy_rigid_body_encoding = !tracker.modern_rb;
    for (i, (name, _)) in TRACKED_ATTRIBUTES.iter().enumerate() {
        let c = tracker.update_counts[i];
        if c == 0 {
            diag.tracked_attributes_not_seen.push((*name).to_string());
        } else {
            diag.attribute_update_counts.insert((*name).to_string(), c);
        }
    }

    let team_actors = std::mem::take(&mut tracker.team_actors);
    let slots = std::mem::take(&mut tracker.slots);
    let ball = std::mem::take(&mut tracker.ball);
    let ball_rb_updated = std::mem::take(&mut tracker.ball_updated);
    drop(tracker);

    // Merge PRI instances of the same player (reconnects) by platform id, else by name.
    let mut players: Vec<PlayerTrack> = Vec::new();
    let mut key_to_idx: HashMap<String, usize> = HashMap::new();
    for (si, slot) in slots.into_iter().enumerate() {
        if slot.frames.is_empty() || slot.frames.iter().all(PlayerFrame::is_empty) {
            diag.pris_without_frames.push(
                slot.name.clone().unwrap_or_else(|| format!("<unnamed PRI actor {}>", slot.pri_actor_id)),
            );
            continue;
        }
        let team = slot
            .team
            .or_else(|| slot.team_actor.and_then(|t| team_actors.get(&t).copied()));
        let header_bot = slot.name.as_ref().and_then(|n| {
            meta.header_players
                .iter()
                .find(|h| h.name.as_deref() == Some(n.as_str()))
                .and_then(|h| h.is_bot)
        });
        let key = match (&slot.platform, &slot.online_id, &slot.name) {
            (Some(p), Some(id), _) => format!("id:{p}:{id}"),
            (_, _, Some(name)) => format!("name:{name}"),
            _ => format!("slot:{si}"),
        };
        if let Some(&idx) = key_to_idx.get(&key) {
            let dst = &mut players[idx];
            dst.pri_actor_ids.push(slot.pri_actor_id);
            for (d, s) in dst.frames.iter_mut().zip(slot.frames) {
                if d.is_empty() && !s.is_empty() {
                    *d = s;
                }
            }
            dst.team = dst.team.or(team);
            dst.is_bot = dst.is_bot.or(slot.is_bot).or(header_bot);
            continue;
        }
        key_to_idx.insert(key, players.len());
        players.push(PlayerTrack {
            name: slot.name,
            team,
            platform: slot.platform,
            online_id: slot.online_id,
            is_bot: slot.is_bot.or(header_bot),
            pri_actor_ids: vec![slot.pri_actor_id],
            frames: slot.frames,
        });
    }

    Ok(ReplayFrames {
        meta,
        times,
        deltas,
        players,
        ball,
        ball_rb_updated,
        diagnostics: diag,
    })
}

// ---------------------------------------------------------------------------------------------
// Statistics
// ---------------------------------------------------------------------------------------------

/// A measured statistic: `value` is `None` when the replay data contains no samples for it.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Measured {
    pub value: Option<f64>,
    /// Number of samples the value is computed from (frames, frame pairs or events; see the
    /// field docs of [`HumanReplayStats`]).
    pub samples: u64,
}

impl Measured {
    fn ratio(num: f64, den: f64, samples: u64) -> Self {
        let v = num / den;
        Self {
            value: (den > 0.0 && v.is_finite()).then_some(v),
            samples,
        }
    }
}

/// Human control / camera / kinematic statistics measured from replay network data.
///
/// Time bases: "car time" is the summed duration of consecutive frame pairs (gap ≤
/// [`MAX_PAIR_GAP_S`]) in which the player drove the same car instance; "camera time" likewise
/// for frames with known camera state. Kickoff countdowns and post-goal frames are included
/// whenever a car exists. Reaction time and tremor are intentionally not computed: replicated
/// inputs at network update rate cannot resolve them.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HumanReplayStats {
    /// Players contributing (1 for per-player stats).
    pub players: u64,
    pub car_frames: u64,
    pub car_time_s: f64,
    /// Changes of the replicated steer byte per second of car time (samples: frame pairs with
    /// steer known in both frames).
    pub steer_change_rate_hz: Measured,
    /// Changes of the replicated throttle byte per second of car time.
    pub throttle_change_rate_hz: Measured,
    /// "Stick velocity" proxy: Σ|Δsteer| / Σdt with steer in `[-1, 1]`. Lower bound: motion
    /// between replicated updates and below the 1/128 quantum is invisible.
    pub mean_abs_steer_rate_per_s: Measured,
    /// Σ|Δthrottle| / Σdt with throttle in `[-1, 1]`.
    pub mean_abs_throttle_rate_per_s: Measured,
    /// Fraction of car frames with steer byte exactly 128 (samples: frames with steer known).
    pub steer_dead_center_fraction: Measured,
    /// Fraction of car frames with throttle byte exactly 128.
    pub throttle_neutral_fraction: Measured,
    pub handbrake_fraction: Measured,
    /// Fraction of car frames with the boost component active.
    pub boost_active_fraction: Measured,
    /// Boost activations per second of car time ("feathering" rate); activations are counted
    /// from the `ReplicatedActive` counter ([`activations_between`]).
    pub boost_press_rate_hz: Measured,
    /// Jump-component activations per minute of car time (counter-based, see
    /// [`activations_between`]).
    pub jumps_per_min: Measured,
    pub double_jumps_per_min: Measured,
    pub dodges_per_min: Measured,
    /// Fraction of camera-known frames with ball cam (`bUsingSecondaryCamera`) on.
    pub ball_cam_fraction: Measured,
    /// Ball-cam state changes per minute of camera time.
    pub ball_cam_toggles_per_min: Measured,
    /// Fraction of camera-known frames with `bUsingSwivel` true (camera-settings actors only).
    /// Caveat: in every replay examined this flag was `true` for every player at every
    /// replication and only re-sent at keyframes, so it behaves like a setting/capability flag
    /// and does **not** measure active swiveling; see [`Self::camera_offcenter_fraction`].
    pub swivel_fraction: Measured,
    /// Fraction of frames (with camera yaw or pitch known) in which the replicated `CameraYaw`
    /// or `CameraPitch` byte differs from 128. 128 is the value held at rest and re-sent at every
    /// keyframe in the replays examined, so this is an *inferred* proxy for active right-stick
    /// free-look / swivel (quantised bytes at network update rate).
    pub camera_offcenter_fraction: Measured,
    pub behind_view_fraction: Measured,
    /// Network frames per second of replay time (file level).
    pub replay_frame_rate_hz: Measured,
    /// Car rigid-body replications per second of car time.
    pub car_rb_update_rate_hz: Measured,
    /// Replicated steer updates per second of car time.
    pub steer_update_rate_hz: Measured,
    /// Replicated throttle updates per second of car time.
    pub throttle_update_rate_hz: Measured,
    /// Mean car speed (uu/s) over car frames with a non-sleeping rigid body.
    pub speed_mean_uu_s: Measured,
    /// Median car speed (uu/s), histogram resolution [`SPEED_HIST_BIN_UU_S`].
    pub speed_p50_uu_s: Measured,
    /// 90th-percentile car speed (uu/s), histogram resolution [`SPEED_HIST_BIN_UU_S`].
    pub speed_p90_uu_s: Measured,
    /// Car frames with a sleeping rigid body (no velocity replicated); excluded from speed stats.
    pub sleeping_rb_frames: u64,
    /// Fraction of car frames with car z > [`ELEVATED_Z_THRESHOLD_UU`] (includes wall driving).
    pub elevated_z30_fraction: Measured,
    /// Heuristic airborne fraction: z > 30 uu and ≥ [`AIRBORNE_WALL_MARGIN_UU`] away from the
    /// standard Soccar walls, corners and ceiling. Invalid for non-Soccar arenas.
    pub airborne_fraction_heuristic: Measured,
}

/// Mergeable raw sums behind [`HumanReplayStats`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StatsAccumulator {
    pub players: u64,
    pub car_frames: u64,
    pub car_pairs: u64,
    pub car_time_s: f64,
    pub rb_updates: u64,
    pub steer_updates: u64,
    pub throttle_updates: u64,
    pub steer_pairs: u64,
    pub steer_time_s: f64,
    pub steer_changes: u64,
    pub steer_abs_delta: f64,
    pub throttle_pairs: u64,
    pub throttle_time_s: f64,
    pub throttle_changes: u64,
    pub throttle_abs_delta: f64,
    pub steer_known: u64,
    pub steer_neutral: u64,
    pub throttle_known: u64,
    pub throttle_neutral: u64,
    pub handbrake_known: u64,
    pub handbrake_on: u64,
    pub boost_known: u64,
    pub boost_on: u64,
    pub boost_pairs: u64,
    pub boost_time_s: f64,
    pub boost_presses: u64,
    pub jump_pairs: u64,
    pub jump_time_s: f64,
    pub jump_presses: u64,
    pub djump_pairs: u64,
    pub djump_time_s: f64,
    pub djump_presses: u64,
    pub dodge_pairs: u64,
    pub dodge_time_s: f64,
    pub dodge_presses: u64,
    pub cam_known: u64,
    pub ball_cam_on: u64,
    pub cam_pairs: u64,
    pub cam_time_s: f64,
    pub ball_cam_toggles: u64,
    pub swivel_known: u64,
    pub swivel_on: u64,
    pub cam_angle_known: u64,
    pub cam_offcenter: u64,
    pub behind_known: u64,
    pub behind_on: u64,
    pub replay_intervals: u64,
    pub replay_time_s: f64,
    pub speed_n: u64,
    pub speed_sum: f64,
    pub speed_hist: Vec<u64>,
    pub sleeping_frames: u64,
    pub pos_frames: u64,
    pub elevated_frames: u64,
    pub airborne_frames: u64,
}

impl Default for StatsAccumulator {
    fn default() -> Self {
        Self {
            players: 0,
            car_frames: 0,
            car_pairs: 0,
            car_time_s: 0.0,
            rb_updates: 0,
            steer_updates: 0,
            throttle_updates: 0,
            steer_pairs: 0,
            steer_time_s: 0.0,
            steer_changes: 0,
            steer_abs_delta: 0.0,
            throttle_pairs: 0,
            throttle_time_s: 0.0,
            throttle_changes: 0,
            throttle_abs_delta: 0.0,
            steer_known: 0,
            steer_neutral: 0,
            throttle_known: 0,
            throttle_neutral: 0,
            handbrake_known: 0,
            handbrake_on: 0,
            boost_known: 0,
            boost_on: 0,
            boost_pairs: 0,
            boost_time_s: 0.0,
            boost_presses: 0,
            jump_pairs: 0,
            jump_time_s: 0.0,
            jump_presses: 0,
            djump_pairs: 0,
            djump_time_s: 0.0,
            djump_presses: 0,
            dodge_pairs: 0,
            dodge_time_s: 0.0,
            dodge_presses: 0,
            cam_known: 0,
            ball_cam_on: 0,
            cam_pairs: 0,
            cam_time_s: 0.0,
            ball_cam_toggles: 0,
            swivel_known: 0,
            swivel_on: 0,
            cam_angle_known: 0,
            cam_offcenter: 0,
            behind_known: 0,
            behind_on: 0,
            replay_intervals: 0,
            replay_time_s: 0.0,
            speed_n: 0,
            speed_sum: 0.0,
            speed_hist: vec![0; SPEED_HIST_BINS],
            sleeping_frames: 0,
            pos_frames: 0,
            elevated_frames: 0,
            airborne_frames: 0,
        }
    }
}

/// Number of component activations between two consecutive frames.
///
/// `ReplicatedActive` is a counter incremented on every activation and every deactivation (odd =
/// active), so when both counter values are known and non-decreasing the activations are the odd
/// values in `(a, b]` — this also counts press/release cycles that fell between two replicated
/// updates. Otherwise (counter unknown, reset or wrapped) fall back to an inactive→active edge.
pub fn activations_between(a: (Option<bool>, Option<u8>), b: (Option<bool>, Option<u8>)) -> u64 {
    match (a, b) {
        ((_, Some(ra)), (_, Some(rb))) if rb >= ra => {
            let odd_upto = |n: u8| (u64::from(n) + 1) / 2;
            odd_upto(rb) - odd_upto(ra)
        }
        ((Some(x), _), (Some(y), _)) => u64::from(!x && y),
        _ => 0,
    }
}

fn is_airborne_heuristic(p: [f32; 3]) -> bool {
    let (x, y, z) = (p[0].abs(), p[1].abs(), p[2]);
    z > ELEVATED_Z_THRESHOLD_UU
        && x < SOCCAR_SIDE_WALL_X_UU - AIRBORNE_WALL_MARGIN_UU
        && y < SOCCAR_BACK_WALL_Y_UU - AIRBORNE_WALL_MARGIN_UU
        && z < SOCCAR_CEILING_Z_UU - AIRBORNE_WALL_MARGIN_UU
        && x + y < SOCCAR_CORNER_SUM_UU - AIRBORNE_WALL_MARGIN_UU * std::f32::consts::SQRT_2
}

impl StatsAccumulator {
    /// Add the file-level replay frame rate inputs (call once per replay).
    pub fn add_replay_timing(&mut self, frames: &ReplayFrames) {
        if let Some(d) = frames.duration_s() {
            self.replay_intervals += (frames.times.len() as u64).saturating_sub(1);
            self.replay_time_s += d;
        }
    }

    /// Add one player's frames.
    pub fn add_player(&mut self, frames: &ReplayFrames, player: &PlayerTrack) {
        self.players += 1;
        let pf = &player.frames;
        for i in 0..pf.len().min(frames.times.len()) {
            let f = &pf[i];
            if f.car_instance.is_some() {
                self.car_frames += 1;
                if let Some(s) = f.steer_raw {
                    self.steer_known += 1;
                    self.steer_neutral += u64::from(s == INPUT_NEUTRAL_BYTE);
                }
                if let Some(t) = f.throttle_raw {
                    self.throttle_known += 1;
                    self.throttle_neutral += u64::from(t == INPUT_NEUTRAL_BYTE);
                }
                if let Some(h) = f.handbrake {
                    self.handbrake_known += 1;
                    self.handbrake_on += u64::from(h);
                }
                if let Some(b) = f.boost_active {
                    self.boost_known += 1;
                    self.boost_on += u64::from(b);
                }
                if let Some(rb) = &f.car {
                    if rb.location.iter().all(|c| c.is_finite()) {
                        self.pos_frames += 1;
                        self.elevated_frames += u64::from(rb.location[2] > ELEVATED_Z_THRESHOLD_UU);
                        self.airborne_frames += u64::from(is_airborne_heuristic(rb.location));
                    }
                    if let Some(s) = rb.speed_uu_s() {
                        self.speed_n += 1;
                        self.speed_sum += f64::from(s);
                        let bin = (f64::from(s) / SPEED_HIST_BIN_UU_S) as usize;
                        self.speed_hist[bin.min(SPEED_HIST_BINS - 1)] += 1;
                    } else if rb.sleeping {
                        self.sleeping_frames += 1;
                    }
                }
            }
            if let Some(b) = f.ball_cam {
                self.cam_known += 1;
                self.ball_cam_on += u64::from(b);
            }
            if let Some(b) = f.swivel {
                self.swivel_known += 1;
                self.swivel_on += u64::from(b);
            }
            if let Some(b) = f.behind_view {
                self.behind_known += 1;
                self.behind_on += u64::from(b);
            }
            if f.camera_yaw.is_some() || f.camera_pitch.is_some() {
                self.cam_angle_known += 1;
                let off = |v: Option<u8>| v.is_some_and(|x| x != INPUT_NEUTRAL_BYTE);
                self.cam_offcenter += u64::from(off(f.camera_yaw) || off(f.camera_pitch));
            }
            if i == 0 {
                continue;
            }
            let dt = frames.times[i] - frames.times[i - 1];
            if !(dt > 0.0 && dt <= MAX_PAIR_GAP_S) {
                continue;
            }
            let dt = f64::from(dt);
            let p = &pf[i - 1];
            if let (Some(a), Some(b)) = (p.ball_cam, f.ball_cam) {
                self.cam_pairs += 1;
                self.cam_time_s += dt;
                self.ball_cam_toggles += u64::from(a != b);
            }
            if f.car_instance.is_none() || f.car_instance != p.car_instance {
                continue;
            }
            self.car_pairs += 1;
            self.car_time_s += dt;
            self.rb_updates += u64::from(f.car_rb_updated);
            self.steer_updates += u64::from(f.steer_updated);
            self.throttle_updates += u64::from(f.throttle_updated);
            if let (Some(a), Some(b)) = (p.steer_raw, f.steer_raw) {
                self.steer_pairs += 1;
                self.steer_time_s += dt;
                self.steer_changes += u64::from(a != b);
                self.steer_abs_delta +=
                    f64::from((input_byte_to_unit(b) - input_byte_to_unit(a)).abs());
            }
            if let (Some(a), Some(b)) = (p.throttle_raw, f.throttle_raw) {
                self.throttle_pairs += 1;
                self.throttle_time_s += dt;
                self.throttle_changes += u64::from(a != b);
                self.throttle_abs_delta +=
                    f64::from((input_byte_to_unit(b) - input_byte_to_unit(a)).abs());
            }
            let act = |a: (Option<bool>, Option<u8>),
                           b: (Option<bool>, Option<u8>),
                           pairs: &mut u64,
                           t: &mut f64,
                           n: &mut u64| {
                if let (Some(_), Some(_)) = (a.0, b.0) {
                    *pairs += 1;
                    *t += dt;
                    *n += activations_between(a, b);
                }
            };
            act(
                (p.boost_active, p.boost_active_raw),
                (f.boost_active, f.boost_active_raw),
                &mut self.boost_pairs,
                &mut self.boost_time_s,
                &mut self.boost_presses,
            );
            act(
                (p.jump_active, p.jump_active_raw),
                (f.jump_active, f.jump_active_raw),
                &mut self.jump_pairs,
                &mut self.jump_time_s,
                &mut self.jump_presses,
            );
            act(
                (p.double_jump_active, p.double_jump_active_raw),
                (f.double_jump_active, f.double_jump_active_raw),
                &mut self.djump_pairs,
                &mut self.djump_time_s,
                &mut self.djump_presses,
            );
            act(
                (p.dodge_active, p.dodge_active_raw),
                (f.dodge_active, f.dodge_active_raw),
                &mut self.dodge_pairs,
                &mut self.dodge_time_s,
                &mut self.dodge_presses,
            );
        }
    }

    /// Merge another accumulator into this one.
    pub fn merge(&mut self, o: &StatsAccumulator) {
        macro_rules! add {
            ($($f:ident),* $(,)?) => { $( self.$f += o.$f; )* };
        }
        add!(
            players, car_frames, car_pairs, car_time_s, rb_updates, steer_updates,
            throttle_updates, steer_pairs, steer_time_s, steer_changes, steer_abs_delta,
            throttle_pairs, throttle_time_s, throttle_changes, throttle_abs_delta, steer_known,
            steer_neutral, throttle_known, throttle_neutral, handbrake_known, handbrake_on,
            boost_known, boost_on, boost_pairs, boost_time_s, boost_presses, jump_pairs,
            jump_time_s, jump_presses, djump_pairs, djump_time_s, djump_presses, dodge_pairs,
            dodge_time_s, dodge_presses, cam_known, ball_cam_on, cam_pairs, cam_time_s,
            ball_cam_toggles, swivel_known, swivel_on, cam_angle_known, cam_offcenter,
            behind_known, behind_on,
            replay_intervals, replay_time_s, speed_n, speed_sum, sleeping_frames, pos_frames,
            elevated_frames, airborne_frames,
        );
        for (a, b) in self.speed_hist.iter_mut().zip(&o.speed_hist) {
            *a += *b;
        }
    }

    fn speed_quantile(&self, q: f64) -> Option<f64> {
        if self.speed_n == 0 {
            return None;
        }
        let target = (q * self.speed_n as f64).ceil().max(1.0) as u64;
        let mut cum = 0u64;
        for (i, c) in self.speed_hist.iter().enumerate() {
            cum += *c;
            if cum >= target {
                return Some((i as f64 + 0.5) * SPEED_HIST_BIN_UU_S);
            }
        }
        None
    }

    /// Turn the sums into statistics.
    pub fn finish(&self) -> HumanReplayStats {
        let frac = |n: u64, d: u64| Measured::ratio(n as f64, d as f64, d);
        let rate = |n: u64, t: f64, s: u64| Measured::ratio(n as f64, t, s);
        let per_min = |n: u64, t: f64, s: u64| Measured::ratio(n as f64 * 60.0, t, s);
        HumanReplayStats {
            players: self.players,
            car_frames: self.car_frames,
            car_time_s: self.car_time_s,
            steer_change_rate_hz: rate(self.steer_changes, self.steer_time_s, self.steer_pairs),
            throttle_change_rate_hz: rate(
                self.throttle_changes,
                self.throttle_time_s,
                self.throttle_pairs,
            ),
            mean_abs_steer_rate_per_s: Measured::ratio(
                self.steer_abs_delta,
                self.steer_time_s,
                self.steer_pairs,
            ),
            mean_abs_throttle_rate_per_s: Measured::ratio(
                self.throttle_abs_delta,
                self.throttle_time_s,
                self.throttle_pairs,
            ),
            steer_dead_center_fraction: frac(self.steer_neutral, self.steer_known),
            throttle_neutral_fraction: frac(self.throttle_neutral, self.throttle_known),
            handbrake_fraction: frac(self.handbrake_on, self.handbrake_known),
            boost_active_fraction: frac(self.boost_on, self.boost_known),
            boost_press_rate_hz: rate(self.boost_presses, self.boost_time_s, self.boost_pairs),
            jumps_per_min: per_min(self.jump_presses, self.jump_time_s, self.jump_pairs),
            double_jumps_per_min: per_min(self.djump_presses, self.djump_time_s, self.djump_pairs),
            dodges_per_min: per_min(self.dodge_presses, self.dodge_time_s, self.dodge_pairs),
            ball_cam_fraction: frac(self.ball_cam_on, self.cam_known),
            ball_cam_toggles_per_min: per_min(self.ball_cam_toggles, self.cam_time_s, self.cam_pairs),
            swivel_fraction: frac(self.swivel_on, self.swivel_known),
            camera_offcenter_fraction: frac(self.cam_offcenter, self.cam_angle_known),
            behind_view_fraction: frac(self.behind_on, self.behind_known),
            replay_frame_rate_hz: rate(
                self.replay_intervals,
                self.replay_time_s,
                self.replay_intervals,
            ),
            car_rb_update_rate_hz: rate(self.rb_updates, self.car_time_s, self.car_pairs),
            steer_update_rate_hz: rate(self.steer_updates, self.car_time_s, self.car_pairs),
            throttle_update_rate_hz: rate(self.throttle_updates, self.car_time_s, self.car_pairs),
            speed_mean_uu_s: Measured::ratio(self.speed_sum, self.speed_n as f64, self.speed_n),
            speed_p50_uu_s: Measured {
                value: self.speed_quantile(0.5),
                samples: self.speed_n,
            },
            speed_p90_uu_s: Measured {
                value: self.speed_quantile(0.9),
                samples: self.speed_n,
            },
            sleeping_rb_frames: self.sleeping_frames,
            elevated_z30_fraction: frac(self.elevated_frames, self.pos_frames),
            airborne_fraction_heuristic: frac(self.airborne_frames, self.pos_frames),
        }
    }
}

/// Statistics of one player in one replay.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PlayerStatsReport {
    pub name: Option<String>,
    pub team: Option<u8>,
    pub platform: Option<String>,
    pub is_bot: Option<bool>,
    pub car_frames: u64,
    pub stats: HumanReplayStats,
}

/// Per-player statistics plus the aggregate over non-bot players of one replay.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ReplayStatsReport {
    pub players: Vec<PlayerStatsReport>,
    /// Aggregate over players with `is_bot != Some(true)` (pooled sums, not mean of ratios).
    pub aggregate: HumanReplayStats,
    #[serde(skip)]
    pub accumulator: StatsAccumulator,
}

impl HumanReplayStats {
    /// Compute per-player and aggregated statistics from decoded frames.
    pub fn from_frames(frames: &ReplayFrames) -> ReplayStatsReport {
        let mut agg = StatsAccumulator::default();
        agg.add_replay_timing(frames);
        let mut players = Vec::new();
        for p in frames.players_with_cars() {
            let mut acc = StatsAccumulator::default();
            acc.add_replay_timing(frames);
            acc.add_player(frames, p);
            if p.is_bot != Some(true) {
                agg.add_player(frames, p);
            }
            players.push(PlayerStatsReport {
                name: p.name.clone(),
                team: p.team,
                platform: p.platform.clone(),
                is_bot: p.is_bot,
                car_frames: acc.car_frames,
                stats: acc.finish(),
            });
        }
        ReplayStatsReport {
            players,
            aggregate: agg.finish(),
            accumulator: agg,
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Corpus extraction
// ---------------------------------------------------------------------------------------------

/// Per-file result of [`extract_human_replay_corpus`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ReplayFileReport {
    pub path: String,
    pub sha256: String,
    pub size_bytes: u64,
    pub meta: ReplayMeta,
    pub network_frames: usize,
    pub duration_s: Option<f64>,
    /// Players that drove a car.
    pub player_count: usize,
    pub velocity_scale_check: Option<VelocityScaleCheck>,
    pub players: Vec<PlayerStatsReport>,
    pub aggregate: HumanReplayStats,
    pub diagnostics: ReplayFrameDiagnostics,
}

/// A file that was found but could not be used.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ReplayFileError {
    pub path: String,
    pub sha256: Option<String>,
    pub error: String,
}

/// Corpus-level report of real, measured replay statistics.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HumanReplayCorpusReport {
    pub roots: Vec<String>,
    pub files_found: usize,
    pub files_parsed: usize,
    pub files: Vec<ReplayFileReport>,
    /// Files that were found but skipped, with the reason.
    pub skipped: Vec<ReplayFileError>,
    /// Pooled statistics over all non-bot players of all parsed files.
    pub aggregate: HumanReplayStats,
    pub limitations: Vec<String>,
}

/// Methodological limitations attached to every corpus report.
pub const REPLAY_STATS_LIMITATIONS: &[&str] = &[
    "Inputs are server-replicated bytes (1/128 quantum) recorded at the replay's network update \
     rate, not raw controller samples; change rates and |dsteer|/dt are lower bounds.",
    "Boolean component/camera/handbrake properties of a live actor that exist in the replay's \
     object table but were never replicated are taken as false (UE3 archetype default).",
    "ReplicatedActive is a counter (odd = active); activations are counted from counter \
     increments, falling back to inactive->active edges when the counter is unknown.",
    "Replicated boost amount (ReplicatedBoost / ReplicatedBoostAmount byte / 255) is exposed per \
     frame but its update cadence while boosting was not validated and no statistic uses it.",
    "Airborne fraction is a geometric heuristic for the standard Soccar arena.",
    "Kickoff countdown and post-goal frames are included whenever a car exists; hidden \
     (demolished) cars are excluded.",
    "Legacy replays (net version < 7): location rescaled x100, velocity-in-uu/s and rotation \
     not reported (scale/encoding not established), so speed stats are absent for them.",
    "Boolean properties absent from a replay's object table are reported as unknown (None).",
    "bUsingSwivel was constant true in all replays examined (setting flag, not activity); \
     camera_offcenter_fraction (CameraYaw/CameraPitch != 128) is the inferred free-look proxy.",
    "Reaction time and physiological tremor are not measurable from replicated inputs and are \
     not reported.",
];

fn sha256_hex(bytes: &[u8]) -> String {
    use std::fmt::Write;
    let digest = Sha256::digest(bytes);
    let mut s = String::with_capacity(64);
    for b in digest {
        let _ = write!(s, "{b:02x}");
    }
    s
}

fn collect_replay_files(root: &Path, out: &mut Vec<PathBuf>, errors: &mut Vec<ReplayFileError>) {
    let mut stack = vec![root.to_path_buf()];
    while let Some(dir) = stack.pop() {
        let rd = match std::fs::read_dir(&dir) {
            Ok(rd) => rd,
            Err(e) => {
                errors.push(ReplayFileError {
                    path: dir.display().to_string(),
                    sha256: None,
                    error: format!("read_dir failed: {e}"),
                });
                continue;
            }
        };
        let mut entries: Vec<PathBuf> = rd.flatten().map(|e| e.path()).collect();
        entries.sort();
        for p in entries {
            let is_link_dir = p.symlink_metadata().map(|m| m.file_type().is_symlink()).unwrap_or(false);
            if p.is_dir() {
                if !is_link_dir {
                    stack.push(p);
                }
            } else if p
                .extension()
                .and_then(|e| e.to_str())
                .is_some_and(|e| e.eq_ignore_ascii_case("replay"))
            {
                out.push(p);
            }
        }
    }
}

/// Analyse one replay file into a [`ReplayFileReport`] (+ its pooled accumulator).
pub fn analyze_replay_file(path: &Path) -> std::result::Result<(ReplayFileReport, StatsAccumulator), ReplayFileError> {
    let bytes = std::fs::read(path).map_err(|e| ReplayFileError {
        path: path.display().to_string(),
        sha256: None,
        error: format!("read failed: {e}"),
    })?;
    let sha = sha256_hex(&bytes);
    let frames = parse_replay_frames(&bytes).map_err(|e| ReplayFileError {
        path: path.display().to_string(),
        sha256: Some(sha.clone()),
        error: format!("{e:#}"),
    })?;
    let stats = HumanReplayStats::from_frames(&frames);
    let report = ReplayFileReport {
        path: path.display().to_string(),
        sha256: sha,
        size_bytes: bytes.len() as u64,
        network_frames: frames.times.len(),
        duration_s: frames.duration_s(),
        player_count: frames.players_with_cars().count(),
        velocity_scale_check: frames.velocity_scale_check(),
        meta: frames.meta.clone(),
        players: stats.players,
        aggregate: stats.aggregate,
        diagnostics: frames.diagnostics.clone(),
    };
    Ok((report, stats.accumulator))
}

/// Scan paths (directories are walked recursively; `.replay` files may also be given directly),
/// parse every `.replay` file's network data, and aggregate measured statistics.
///
/// Files that fail to read or parse are listed in [`HumanReplayCorpusReport::skipped`]. Returns
/// `Err` only when a given root path does not exist.
pub fn extract_human_replay_corpus(dirs: &[&Path]) -> Result<HumanReplayCorpusReport> {
    let mut files = Vec::new();
    let mut skipped = Vec::new();
    for root in dirs {
        if !root.exists() {
            bail!("replay root does not exist: {}", root.display());
        }
        if root.is_file() {
            files.push(root.to_path_buf());
        } else {
            collect_replay_files(root, &mut files, &mut skipped);
        }
    }
    let mut agg = StatsAccumulator::default();
    let mut reports = Vec::new();
    for f in &files {
        match analyze_replay_file(f) {
            Ok((rep, acc)) => {
                agg.merge(&acc);
                reports.push(rep);
            }
            Err(e) => skipped.push(e),
        }
    }
    Ok(HumanReplayCorpusReport {
        roots: dirs.iter().map(|d| d.display().to_string()).collect(),
        files_found: files.len(),
        files_parsed: reports.len(),
        files: reports,
        skipped,
        aggregate: agg.finish(),
        limitations: REPLAY_STATS_LIMITATIONS.iter().map(|s| (*s).to_string()).collect(),
    })
}
