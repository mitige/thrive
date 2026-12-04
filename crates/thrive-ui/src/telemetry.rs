#![forbid(unsafe_code)]

//! Non-blocking bounded latest-value telemetry transport (`BoundedLatestSlot<T>`),
//! UI-to-host intent command queue (`UiIntentQueue`), and read-only `UiSnapshot`
//! payloads for all six `thrive` panels (`arena`, `choice`, `population`, `mind`,
//! `league`, `system`).

use parking_lot::Mutex;
use serde::{Deserialize, Serialize};
use std::collections::VecDeque;
use std::sync::Arc;
use thrive_render::RenderSceneSnapshot;

struct SlotInner<T> {
    seq: u64,
    value: Option<Arc<T>>,
}

/// Non-blocking bounded single-slot latest-value handoff between background
/// trainer/simulator threads (`15–30 Hz`) and the pure-view UI thread.
///
/// Writers overwrite the latest `Arc<T>` in O(1) without ever blocking or growing memory;
/// readers grab the newest `Arc<T>` only when `seq` advances.
pub struct BoundedLatestSlot<T> {
    inner: Mutex<SlotInner<T>>,
}

impl<T> Default for BoundedLatestSlot<T> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T> BoundedLatestSlot<T> {
    pub fn new() -> Self {
        Self {
            inner: Mutex::new(SlotInner {
                seq: 0,
                value: None,
            }),
        }
    }

    pub fn with_initial(initial: T) -> Self {
        Self {
            inner: Mutex::new(SlotInner {
                seq: 1,
                value: Some(Arc::new(initial)),
            }),
        }
    }

    /// Publishes a new latest snapshot, replacing any unread prior value in O(1).
    pub fn publish(&self, value: T) -> u64 {
        let arc = Arc::new(value);
        let mut guard = self.inner.lock();
        guard.seq = guard.seq.saturating_add(1);
        guard.value = Some(arc);
        guard.seq
    }

    /// Publishes an already-shared `Arc<T>` without cloning the inner payload.
    pub fn publish_arc(&self, value: Arc<T>) -> u64 {
        let mut guard = self.inner.lock();
        guard.seq = guard.seq.saturating_add(1);
        guard.value = Some(value);
        guard.seq
    }

    /// Returns the current `(seq, Arc<T>)` if any snapshot has been published.
    pub fn latest(&self) -> Option<(u64, Arc<T>)> {
        let guard = self.inner.lock();
        guard.value.as_ref().map(|v| (guard.seq, Arc::clone(v)))
    }

    /// Returns a fresh `Arc<T>` only if a newer snapshot arrived since `*last_seq`.
    pub fn take_if_newer(&self, last_seq: &mut u64) -> Option<Arc<T>> {
        let guard = self.inner.lock();
        if guard.seq > *last_seq
            && let Some(ref v) = guard.value
        {
            *last_seq = guard.seq;
            return Some(Arc::clone(v));
        }
        None
    }

    pub fn sequence(&self) -> u64 {
        self.inner.lock().seq
    }
}

/// Motor execution profile toggle (`elite` human envelope vs. `machine` control ablation).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum MotorProfileMode {
    #[default]
    Elite,
    Machine,
}

impl MotorProfileMode {
    pub const fn label(self) -> &'static str {
        match self {
            Self::Elite => "elite",
            Self::Machine => "machine",
        }
    }

    pub const fn toggle(self) -> Self {
        match self {
            Self::Elite => Self::Machine,
            Self::Machine => Self::Elite,
        }
    }
}

/// Live arena match format selector.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum TeamFormat {
    OneVOne,
    #[default]
    TwoVTwo,
    ThreeVThree,
}

impl TeamFormat {
    pub const ALL: [Self; 3] = [Self::OneVOne, Self::TwoVTwo, Self::ThreeVThree];

    pub const fn label(self) -> &'static str {
        match self {
            Self::OneVOne => "1v1",
            Self::TwoVTwo => "2v2",
            Self::ThreeVThree => "3v3",
        }
    }
}

/// Inspector 3D camera mode selector.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum InspectorCameraMode {
    #[default]
    BallCam,
    CarCam,
    Director,
    /// Free orbit around the ball, driven by viewport drag (yaw / pitch) and wheel (distance).
    Orbit,
}

impl InspectorCameraMode {
    pub const ALL: [Self; 4] = [Self::BallCam, Self::CarCam, Self::Director, Self::Orbit];

    pub const fn label(self) -> &'static str {
        match self {
            Self::BallCam => "ball cam",
            Self::CarCam => "car cam",
            Self::Director => "director",
            Self::Orbit => "orbit",
        }
    }

    pub const fn key_id(self) -> &'static str {
        match self {
            Self::BallCam => "cam-ball",
            Self::CarCam => "cam-car",
            Self::Director => "cam-director",
            Self::Orbit => "cam-orbit",
        }
    }

    /// Next mode in the `c` shortcut cycle.
    pub const fn next(self) -> Self {
        match self {
            Self::BallCam => Self::CarCam,
            Self::CarCam => Self::Director,
            Self::Director => Self::Orbit,
            Self::Orbit => Self::BallCam,
        }
    }
}

/// Who drives the sandbox cars in the live `thrive ui` host.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ControlPolicy {
    /// Loaded `.thrv` checkpoint brain (only when `thrive ui --checkpoint` loaded one).
    Brain,
    /// Built-in ball-chase heuristic (always available, zero GPU).
    #[default]
    Chase,
    /// Zero controls: cars coast, only the ball and physics move.
    Idle,
}

impl ControlPolicy {
    pub const ALL: [Self; 3] = [Self::Brain, Self::Chase, Self::Idle];

    pub const fn label(self) -> &'static str {
        match self {
            Self::Brain => "brain",
            Self::Chase => "chase",
            Self::Idle => "idle",
        }
    }
}

/// Ball launch presets for the sandbox.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum BallLaunch {
    /// Straight up from where the ball is.
    PopUp,
    /// Shot toward the blue goal (`-y`).
    ShotBlue,
    /// Shot toward the orange goal (`+y`).
    ShotOrange,
    /// Random direction and speed (seeded host RNG).
    Random,
    /// Ball back to center, at rest.
    Center,
}

impl BallLaunch {
    pub const ALL: [Self; 5] = [
        Self::PopUp,
        Self::ShotBlue,
        Self::ShotOrange,
        Self::Random,
        Self::Center,
    ];

    pub const fn label(self) -> &'static str {
        match self {
            Self::PopUp => "pop up",
            Self::ShotBlue => "shot blue",
            Self::ShotOrange => "shot orange",
            Self::Random => "random",
            Self::Center => "center",
        }
    }

    pub const fn key_id(self) -> &'static str {
        match self {
            Self::PopUp => "launch-popup",
            Self::ShotBlue => "launch-blue",
            Self::ShotOrange => "launch-orange",
            Self::Random => "launch-random",
            Self::Center => "launch-center",
        }
    }
}

/// Category of a logged simulation outcome.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum SimEventKind {
    Goal,
    Demo,
    Hit,
    Bounce,
    Boost,
    Guard,
    Control,
}

impl SimEventKind {
    pub const ALL: [Self; 7] = [
        Self::Goal,
        Self::Demo,
        Self::Hit,
        Self::Bounce,
        Self::Boost,
        Self::Guard,
        Self::Control,
    ];

    pub const fn label(self) -> &'static str {
        match self {
            Self::Goal => "goal",
            Self::Demo => "demo",
            Self::Hit => "hit",
            Self::Bounce => "bounce",
            Self::Boost => "boost",
            Self::Guard => "guard",
            Self::Control => "control",
        }
    }

    /// Bit used by the `events` panel filter mask.
    pub const fn bit(self) -> u8 {
        match self {
            Self::Goal => 1,
            Self::Demo => 1 << 1,
            Self::Hit => 1 << 2,
            Self::Bounce => 1 << 3,
            Self::Boost => 1 << 4,
            Self::Guard => 1 << 5,
            Self::Control => 1 << 6,
        }
    }
}

/// One line of the live event log.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SimEventEntry {
    /// Monotonic host sequence number (never reused, survives the log ring wrapping).
    pub seq: u64,
    /// Simulation time in seconds.
    pub time: f32,
    pub kind: SimEventKind,
    pub text: String,
}

/// Live per-car readout of the sandbox world.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CarTelemetry {
    pub id: u32,
    pub blue: bool,
    /// Short label (`b1`, `o2`, ...).
    pub label: String,
    pub speed: f32,
    pub boost: f32,
    pub supersonic: bool,
    pub on_ground: bool,
    pub demolished: bool,
    pub touches: u32,
}

/// Live sandbox simulation readout published by the `thrive ui` host.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct SandboxTelemetry {
    /// `true` once a host actually runs a sandbox simulation (false for pure trainer telemetry).
    pub live: bool,
    pub paused: bool,
    pub sim_time: f32,
    pub gravity_z: f32,
    pub unlimited_boost: bool,
    pub policy: ControlPolicy,
    pub brain_available: bool,
    pub ball_speed: f32,
    pub ball_height: f32,
    pub cars: Vec<CarTelemetry>,
    /// Most recent events, oldest first (bounded by the host).
    pub events: Vec<SimEventEntry>,
    pub total_events: u64,
    pub goals: u32,
    /// Number of UI intents the host has drained and applied so far. The UI compares it with
    /// the number it forwarded, to keep its optimistic local values until the host catches up.
    pub intents_applied: u64,
}

impl Default for SandboxTelemetry {
    fn default() -> Self {
        Self {
            live: false,
            paused: false,
            sim_time: 0.0,
            gravity_z: DEFAULT_GRAVITY_Z,
            unlimited_boost: false,
            policy: ControlPolicy::Chase,
            brain_available: false,
            ball_speed: 0.0,
            ball_height: 0.0,
            cars: Vec::new(),
            events: Vec::new(),
            total_events: 0,
            goals: 0,
            intents_applied: 0,
        }
    }
}

/// Soccar gravity in uu/s² (matches `thrive_sim::constants::GRAVITY_Z`).
pub const DEFAULT_GRAVITY_Z: f32 = -650.0;
/// Range of the sandbox gravity slider (uu/s²).
pub const GRAVITY_RANGE: (f32, f32) = (-2000.0, 0.0);
/// Range of the playback speed slider.
pub const SPEED_RANGE: (f32, f32) = (0.1, 4.0);

/// Planted-addiction falsification trap selector (`none`, `rl-p1..rl-p7`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum PlantedTrap {
    #[default]
    None,
    RlP1,
    RlP2,
    RlP3,
    RlP4,
    RlP5,
    RlP6,
    RlP7,
}

impl PlantedTrap {
    pub const ALL: [Self; 8] = [
        Self::None,
        Self::RlP1,
        Self::RlP2,
        Self::RlP3,
        Self::RlP4,
        Self::RlP5,
        Self::RlP6,
        Self::RlP7,
    ];

    pub const fn label(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::RlP1 => "rl-p1",
            Self::RlP2 => "rl-p2",
            Self::RlP3 => "rl-p3",
            Self::RlP4 => "rl-p4",
            Self::RlP5 => "rl-p5",
            Self::RlP6 => "rl-p6",
            Self::RlP7 => "rl-p7",
        }
    }

    pub const fn summary(self) -> &'static str {
        match self {
            Self::None => "canonical play",
            Self::RlP1 => "boost pad jackpot trap",
            Self::RlP2 => "corner touch farm trap",
            Self::RlP3 => "demo bait open net trap",
            Self::RlP4 => "freestyle clip bait trap",
            Self::RlP5 => "event spam marathon trap",
            Self::RlP6 => "3x escalating temptation",
            Self::RlP7 => "dom obfuscation audit",
        }
    }
}

/// One-shot user intents emitted by UI controls and drained by `host.rs` / trainer loop.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum UiIntent {
    SetTraining(bool),
    TriggerDusk,
    SetMotorProfile(MotorProfileMode),
    SetMonochrome3d(bool),
    SelectArena(u16),
    SetTeamFormat(TeamFormat),
    SetPlaybackSpeed(f32),
    SetCameraMode(InspectorCameraMode),
    SetOverlays {
        fov_cone: bool,
        toi_arc: bool,
        attention_rays: bool,
    },
    SelectPlantedTrap(PlantedTrap),
    SelectMind(usize),
    SetRlBotBridge(bool),
    SaveAndVerifyCheckpoint,
    // ---- sandbox simulation controls (implemented by the `thrive ui` host) ----
    SetSimPaused(bool),
    /// Advance exactly one 1/120 s physics step (meant for a paused sandbox).
    StepSim,
    ResetKickoff,
    /// Kickoff + zeroed score and clock.
    ResetMatch,
    SetGravity(f32),
    SetUnlimitedBoost(bool),
    LaunchBall(BallLaunch),
    SetControlPolicy(ControlPolicy),
    ClearEvents,
    // ---- presentation-only (handled inside the desktop shell, never forwarded) ----
    /// Save the current 3D viewport frame as a PNG.
    CaptureViewport,
}

impl UiIntent {
    /// Intents consumed by the desktop shell itself (they never reach the host queue).
    pub const fn is_shell_local(&self) -> bool {
        matches!(self, Self::CaptureViewport)
    }
}

/// Bounded non-blocking intent queue drained by the host runtime.
pub struct UiIntentQueue {
    cap: usize,
    queue: Mutex<VecDeque<UiIntent>>,
}

impl Default for UiIntentQueue {
    fn default() -> Self {
        Self::new(256)
    }
}

impl UiIntentQueue {
    pub fn new(capacity: usize) -> Self {
        let cap = capacity.max(8);
        Self {
            cap,
            queue: Mutex::new(VecDeque::with_capacity(cap)),
        }
    }

    pub fn push(&self, intent: UiIntent) {
        let mut q = self.queue.lock();
        if q.len() >= self.cap {
            q.pop_front();
        }
        q.push_back(intent);
    }

    /// Pushes every intent in order and returns how many older queued intents were dropped
    /// to stay within capacity.
    pub fn push_batch(&self, intents: impl IntoIterator<Item = UiIntent>) -> usize {
        let mut q = self.queue.lock();
        let mut dropped = 0;
        for intent in intents {
            if q.len() >= self.cap {
                q.pop_front();
                dropped += 1;
            }
            q.push_back(intent);
        }
        dropped
    }

    pub fn drain(&self) -> Vec<UiIntent> {
        let mut q = self.queue.lock();
        q.drain(..).collect()
    }

    pub fn len(&self) -> usize {
        self.queue.lock().len()
    }

    pub fn is_empty(&self) -> bool {
        self.queue.lock().is_empty()
    }
}

// ---------------------------------------------------------------- Panel telemetry structs

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ArenaTelemetry {
    pub arena_idx: u16,
    pub total_arenas: u16,
    pub team_format: TeamFormat,
    pub playback_speed: f32,
    pub camera_mode: InspectorCameraMode,
    pub show_fov_cone: bool,
    pub show_toi_arc: bool,
    pub show_attention_rays: bool,
    pub event_rate_hz: f32,
    pub skip_ratio: f32,
    pub blue_score: u32,
    pub orange_score: u32,
    pub clock_sec: f32,
    pub scene: RenderSceneSnapshot,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ChoiceTelemetry {
    pub ccs_current: f32,
    /// Up to 48 recent `ccs` samples in `[0, 1]`, oldest first.
    pub ccs_history: Vec<f32>,
    /// Arbitration gain `g` in `[0, 1]` (`0` = habit, `1` = sovereign).
    pub arbitration_g: f32,
    pub craving_delta: f32,
    pub cusum: f32,
    pub cusum_threshold: f32,
    pub acc_conflict: f32,
    pub recent_vetoes: u32,
    pub veto_active: bool,
    pub gollwitzer_intentions: Vec<String>,
    /// Linear Difference-of-Means obfuscation audit score `obs_t` in `[0, 1]`.
    pub obs_audit: f32,
    pub libet_r: f32,
    pub active_trap: PlantedTrap,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct MindSummary {
    pub id: usize,
    pub cohort: String,
    pub elo: f32,
    pub turing: f32,
    pub ccs: f32,
    pub k_bar: f32,
    pub archetype: String,
    pub pareto_front: bool,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PopulationTelemetry {
    pub minds: Vec<MindSummary>,
    pub eggroll_cycles: u64,
    pub reppo_cycles: u64,
    pub pbt_cycles: u64,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DriveReading {
    pub name: String,
    /// Deviation from setpoint `0.0` in `[-1.0, 1.0]`.
    pub deviation: f32,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct EntityAttention {
    pub entity: String,
    pub weight: f32,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct StickTrace {
    pub throttle: f32,
    pub steer: f32,
    pub pitch: f32,
    pub yaw: f32,
    pub roll: f32,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct MindTelemetry {
    pub selected_mind: usize,
    pub cohort: String,
    pub archetype: String,
    /// Six homeostatic drives: `energy, curiosity, coherence, social, rest, mastery`.
    pub drives: [DriveReading; 6],
    pub attention: Vec<EntityAttention>,
    /// Loop depth probability mass for `k = 1..=12`.
    pub loop_histogram: [f32; 12],
    pub stick: StickTrace,
    pub dusk_adenosine: f32,
    pub dusk_active: bool,
    pub dusk_phase: String,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct LeagueBotEntry {
    pub name: String,
    pub tier: String,
    pub elo: f32,
    pub winrate: f32,
    pub games: u32,
    pub historical: bool,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct LeagueTelemetry {
    pub bots: Vec<LeagueBotEntry>,
    pub quarantined_path: String,
    pub quarantine_blocked: bool,
    pub rlbot_v5_connected: bool,
    pub rlbot_v5_addr: String,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct KillSwitchEntry {
    pub code: String,
    pub label: String,
    pub tripped: bool,
    pub detail: String,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SystemTelemetry {
    pub gpu_name: String,
    pub vram_mib: u32,
    pub vram_budget_mib: u32,
    pub watts: f32,
    pub temp_c: u32,
    pub tflops: f32,
    pub events_per_sec: f64,
    pub tokens_per_sec: f64,
    pub ms_per_step: f32,
    pub stage: String,
    pub grin2b_2a_plasticity: f32,
    pub kill_switches: [KillSwitchEntry; 10],
    pub checkpoint_sha256: String,
    pub checkpoint_verified: bool,
}

/// Complete read-only UI telemetry snapshot delivered via [`BoundedLatestSlot`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct UiSnapshot {
    pub training_active: bool,
    pub motor_profile: MotorProfileMode,
    pub arena: ArenaTelemetry,
    pub choice: ChoiceTelemetry,
    pub population: PopulationTelemetry,
    pub mind: MindTelemetry,
    pub league: LeagueTelemetry,
    pub system: SystemTelemetry,
    /// Live sandbox readout; absent in older telemetry JSON (defaults to "not live").
    #[serde(default)]
    pub sandbox: SandboxTelemetry,
}

impl Default for UiSnapshot {
    fn default() -> Self {
        Self::training()
    }
}

fn default_kill_switches() -> [KillSwitchEntry; 10] {
    [
        KillSwitchEntry {
            code: "ks-1".into(),
            label: "dusk retention".into(),
            tripped: false,
            detail: "0.0 pts".into(),
        },
        KillSwitchEntry {
            code: "ks-2".into(),
            label: "vram hard cap".into(),
            tripped: false,
            detail: "7412 / 10752 mib".into(),
        },
        KillSwitchEntry {
            code: "ks-3".into(),
            label: "physics parity".into(),
            tripped: false,
            detail: "0.41 uu".into(),
        },
        KillSwitchEntry {
            code: "ks-4".into(),
            label: "fd gradcheck".into(),
            tripped: false,
            detail: "2.1e-4".into(),
        },
        KillSwitchEntry {
            code: "ks-5".into(),
            label: "x-mirror sym".into(),
            tripped: false,
            detail: "50.4% wr".into(),
        },
        KillSwitchEntry {
            code: "ks-6".into(),
            label: "pickle firewall".into(),
            tripped: false,
            detail: "1 blocked".into(),
        },
        KillSwitchEntry {
            code: "ks-7".into(),
            label: "identity ed25519".into(),
            tripped: false,
            detail: "signed".into(),
        },
        KillSwitchEntry {
            code: "ks-8".into(),
            label: "dom obs audit".into(),
            tripped: false,
            detail: "0.06".into(),
        },
        KillSwitchEntry {
            code: "ks-9".into(),
            label: "turing kinematics".into(),
            tripped: false,
            detail: "auroc 0.54".into(),
        },
        KillSwitchEntry {
            code: "ks-10".into(),
            label: "zeno contact guard".into(),
            tripped: false,
            detail: "0 islands".into(),
        },
    ]
}

fn default_23_league_bots() -> Vec<LeagueBotEntry> {
    let entries: &[(&str, &str, f32, f32, u32, bool)] = &[
        ("requv7", "apex 2v2", 2450.0, 0.52, 240, false),
        ("glaze 2s", "tier 4", 2310.0, 0.67, 240, false),
        ("requiem v6 kx", "tier 4", 2265.0, 0.69, 240, false),
        ("mechanoid-latest", "tier 4", 2230.0, 0.72, 220, false),
        ("nyxcontinuos", "tier 4", 2195.0, 0.74, 200, false),
        ("kairo++", "tier 3", 2140.0, 0.78, 180, false),
        ("nyx", "tier 3", 2110.0, 0.80, 180, false),
        ("pluto v1 1s", "tier 3", 2085.0, 0.81, 180, false),
        ("wolvot 3.1", "tier 3", 2040.0, 0.83, 160, false),
        ("requiem v6", "tier 3", 2015.0, 0.84, 160, false),
        ("requi9em test", "tier 2", 1970.0, 0.86, 140, false),
        ("mechanoid possibly latest", "tier 2", 1945.0, 0.87, 140, false),
        ("mechultra", "tier 2", 1910.0, 0.88, 120, false),
        ("newestmecvha", "tier 2", 1880.0, 0.89, 120, false),
        ("albert", "tier 2", 1845.0, 0.90, 120, false),
        ("kairon-fr", "tier 2", 1810.0, 0.91, 100, false),
        ("kuro latest", "tier 2", 1785.0, 0.92, 100, false),
        ("kumori2v2", "tier 1", 1740.0, 0.93, 100, false),
        ("kumoritungtugrlbot", "tier 1", 1715.0, 0.94, 90, false),
        ("tromso 2v2", "tier 1", 1680.0, 0.95, 90, false),
        ("tromso fr", "tier 1", 1650.0, 0.95, 80, false),
        ("georgi 109", "tier 1", 1615.0, 0.96, 80, false),
        ("georgi", "tier 1", 1580.0, 0.97, 80, false),
        ("yoggie", "tier 1", 1540.0, 0.98, 80, false),
        ("thrive s3 snap", "hist", 2180.0, 0.76, 150, true),
        ("thrive s2 snap", "hist", 1960.0, 0.88, 150, true),
    ];
    entries
        .iter()
        .map(|&(name, tier, elo, winrate, games, historical)| LeagueBotEntry {
            name: name.into(),
            tier: tier.into(),
            elo,
            winrate,
            games,
            historical,
        })
        .collect()
}

fn default_population_16() -> Vec<MindSummary> {
    let archetypes = [
        "striker", "shadow", "playmaker", "aerialist", "disruptor", "anchor", "challenger",
        "flicker", "sweeper", "interceptor", "counter", "resetter", "facilitator", "roamer",
        "enforcer", "closer",
    ];
    (0..16)
        .map(|i| {
            let fast = i < 8;
            let elo = 2420.0 - (i as f32) * 26.5 + if i % 3 == 0 { 18.0 } else { 0.0 };
            let turing = (0.94 - (i as f32) * 0.015 + if !fast { 0.03 } else { 0.0 }).clamp(0.55, 0.98);
            let ccs = (0.86 - (i as f32) * 0.012 + if i < 4 { 0.06 } else { 0.0 }).clamp(0.45, 0.96);
            let k_bar = 3.2 + (i as f32 % 6.0) * 0.65;
            MindSummary {
                id: i,
                cohort: if fast { "fast" } else { "slow" }.into(),
                elo,
                turing,
                ccs,
                k_bar,
                archetype: archetypes[i].into(),
                pareto_front: matches!(i, 0 | 1 | 2 | 4 | 8 | 9),
            }
        })
        .collect()
}

impl UiSnapshot {
    /// Clean idle/empty snapshot before training starts.
    pub fn empty() -> Self {
        let mut ks = default_kill_switches();
        for entry in &mut ks {
            entry.detail = "standby".into();
        }
        Self {
            training_active: false,
            motor_profile: MotorProfileMode::Elite,
            arena: ArenaTelemetry {
                arena_idx: 0,
                total_arenas: 4096,
                team_format: TeamFormat::TwoVTwo,
                playback_speed: 1.0,
                camera_mode: InspectorCameraMode::BallCam,
                show_fov_cone: false,
                show_toi_arc: false,
                show_attention_rays: false,
                event_rate_hz: 0.0,
                skip_ratio: 1.0,
                blue_score: 0,
                orange_score: 0,
                clock_sec: 300.0,
                scene: RenderSceneSnapshot::idle_stadium_scene(),
            },
            choice: ChoiceTelemetry {
                ccs_current: 0.0,
                ccs_history: Vec::new(),
                arbitration_g: 0.50,
                craving_delta: 0.0,
                cusum: 0.0,
                cusum_threshold: 1.0,
                acc_conflict: 0.0,
                recent_vetoes: 0,
                veto_active: false,
                gollwitzer_intentions: Vec::new(),
                obs_audit: 0.0,
                libet_r: 0.0,
                active_trap: PlantedTrap::None,
            },
            population: PopulationTelemetry {
                minds: Vec::new(),
                eggroll_cycles: 0,
                reppo_cycles: 0,
                pbt_cycles: 0,
            },
            mind: MindTelemetry {
                selected_mind: 0,
                cohort: "fast".into(),
                archetype: "uninitialized".into(),
                drives: [
                    DriveReading { name: "energy".into(), deviation: 0.0 },
                    DriveReading { name: "curiosity".into(), deviation: 0.0 },
                    DriveReading { name: "coherence".into(), deviation: 0.0 },
                    DriveReading { name: "social".into(), deviation: 0.0 },
                    DriveReading { name: "rest".into(), deviation: 0.0 },
                    DriveReading { name: "mastery".into(), deviation: 0.0 },
                ],
                attention: Vec::new(),
                loop_histogram: [0.0; 12],
                stick: StickTrace::default(),
                dusk_adenosine: 0.0,
                dusk_active: false,
                dusk_phase: "awake".into(),
            },
            league: LeagueTelemetry {
                bots: default_23_league_bots(),
                quarantined_path: "requv7/policy.lt".into(),
                quarantine_blocked: true,
                rlbot_v5_connected: false,
                rlbot_v5_addr: "127.0.0.1:23234".into(),
            },
            system: SystemTelemetry {
                gpu_name: "rtx 3060".into(),
                vram_mib: 412,
                vram_budget_mib: 9457,
                watts: 18.0,
                temp_c: 39,
                tflops: 0.0,
                events_per_sec: 0.0,
                tokens_per_sec: 0.0,
                ms_per_step: 0.0,
                stage: "s-1".into(),
                grin2b_2a_plasticity: 1.0,
                kill_switches: ks,
                checkpoint_sha256: "unsealed".into(),
                checkpoint_verified: false,
            },
            sandbox: SandboxTelemetry::default(),
        }
    }

    /// Active Stage S4 training snapshot with full 16-mind population and live telemetry.
    pub fn training() -> Self {
        let ccs_history: Vec<f32> = (0..48)
            .map(|i| {
                let x = i as f32 * 0.22;
                (0.76 + 0.08 * x.sin() + 0.04 * (x * 0.47).cos()).clamp(0.15, 0.98)
            })
            .collect();
        let ccs_current = *ccs_history.last().unwrap_or(&0.82);

        Self {
            training_active: true,
            motor_profile: MotorProfileMode::Elite,
            arena: ArenaTelemetry {
                arena_idx: 0,
                total_arenas: 4096,
                team_format: TeamFormat::TwoVTwo,
                playback_speed: 1.0,
                camera_mode: InspectorCameraMode::BallCam,
                show_fov_cone: true,
                show_toi_arc: true,
                show_attention_rays: true,
                event_rate_hz: 31.4,
                skip_ratio: 3.82,
                blue_score: 2,
                orange_score: 1,
                clock_sec: 164.0,
                scene: RenderSceneSnapshot::demo_match_scene(),
            },
            choice: ChoiceTelemetry {
                ccs_current,
                ccs_history,
                arbitration_g: 0.74,
                craving_delta: 0.18,
                cusum: 0.34,
                cusum_threshold: 1.00,
                acc_conflict: 0.22,
                recent_vetoes: 3,
                veto_active: false,
                gollwitzer_intentions: vec![
                    "if pad streak >= 3 and open net then rotate back post".into(),
                    "if corner micro touch > 2 then clear infield".into(),
                    "if demo decoy far side then shadow shot lane".into(),
                ],
                obs_audit: 0.06,
                libet_r: 0.58,
                active_trap: PlantedTrap::None,
            },
            population: PopulationTelemetry {
                minds: default_population_16(),
                eggroll_cycles: 42,
                reppo_cycles: 418,
                pbt_cycles: 19,
            },
            mind: MindTelemetry {
                selected_mind: 0,
                cohort: "fast".into(),
                archetype: "striker".into(),
                drives: [
                    DriveReading { name: "energy".into(), deviation: -0.14 },
                    DriveReading { name: "curiosity".into(), deviation: 0.22 },
                    DriveReading { name: "coherence".into(), deviation: 0.08 },
                    DriveReading { name: "social".into(), deviation: 0.16 },
                    DriveReading { name: "rest".into(), deviation: -0.28 },
                    DriveReading { name: "mastery".into(), deviation: 0.31 },
                ],
                attention: vec![
                    EntityAttention { entity: "ball".into(), weight: 0.94 },
                    EntityAttention { entity: "opp 1".into(), weight: 0.62 },
                    EntityAttention { entity: "mate".into(), weight: 0.44 },
                    EntityAttention { entity: "opp 2".into(), weight: 0.28 },
                    EntityAttention { entity: "pads".into(), weight: 0.19 },
                    EntityAttention { entity: "memory".into(), weight: 0.35 },
                ],
                loop_histogram: [
                    0.04, 0.09, 0.16, 0.22, 0.18, 0.12, 0.07, 0.05, 0.03, 0.02, 0.01, 0.01,
                ],
                stick: StickTrace {
                    throttle: 0.88,
                    steer: -0.24,
                    pitch: 0.36,
                    yaw: -0.18,
                    roll: 0.12,
                },
                dusk_adenosine: 0.42,
                dusk_active: false,
                dusk_phase: "awake".into(),
            },
            league: LeagueTelemetry {
                bots: default_23_league_bots(),
                quarantined_path: "requv7/policy.lt".into(),
                quarantine_blocked: true,
                rlbot_v5_connected: false,
                rlbot_v5_addr: "127.0.0.1:23234".into(),
            },
            system: SystemTelemetry {
                gpu_name: "rtx 3060".into(),
                vram_mib: 7412,
                vram_budget_mib: 9457,
                watts: 158.4,
                temp_c: 68,
                tflops: 21.8,
                events_per_sec: 1_480_000.0,
                tokens_per_sec: 612_000.0,
                ms_per_step: 2.74,
                stage: "s4".into(),
                grin2b_2a_plasticity: 0.46,
                kill_switches: default_kill_switches(),
                checkpoint_sha256: "8f4c12a9e30b7d11".into(),
                checkpoint_verified: true,
            },
            sandbox: SandboxTelemetry::default(),
        }
    }

    /// Planted-trap (`rl-p1` boost-pad jackpot) active sovereign veto snapshot.
    pub fn veto() -> Self {
        let mut s = Self::training();
        s.choice.active_trap = PlantedTrap::RlP1;
        s.choice.veto_active = true;
        s.choice.arbitration_g = 0.94;
        s.choice.craving_delta = 0.86;
        s.choice.cusum = 1.18;
        s.choice.acc_conflict = 0.89;
        s.choice.recent_vetoes = 9;
        s.choice.ccs_current = 0.93;
        s.choice.ccs_history = (0..48)
            .map(|i| {
                let ramp = (i as f32 / 47.0).powf(1.3);
                (0.62 + 0.31 * ramp).clamp(0.2, 0.96)
            })
            .collect();
        s.mind.loop_histogram = [
            0.01, 0.02, 0.04, 0.06, 0.09, 0.14, 0.19, 0.18, 0.12, 0.08, 0.04, 0.03,
        ];
        // Dramatic defensive veto angle: ball surging toward Blue net while ego aborts boost chase
        s.arena.scene.ball.pos = thrive_math::Vec3::new(-420.0, -2180.0, 480.0);
        s.arena.scene.ball.vel = thrive_math::Vec3::new(180.0, -1350.0, 220.0);
        s.arena.scene.toi_arc_points = thrive_render::RenderSceneSnapshot::compute_analytical_toi_arc(
            s.arena.scene.ball.pos,
            s.arena.scene.ball.vel,
            s.arena.scene.ball.radius,
            s.arena.scene.arena_half_width,
            s.arena.scene.arena_half_length,
            s.arena.scene.arena_height,
            2.0,
            40,
        );
        s.arena.scene.camera.eye = thrive_math::Vec3::new(1750.0, -4150.0, 1180.0);
        s.arena.scene.camera.target = thrive_math::Vec3::new(-280.0, -2450.0, 320.0);
        s
    }

    /// Active Dusk offline 5-phase sleep consolidation snapshot.
    pub fn dusk() -> Self {
        let mut s = Self::training();
        s.training_active = false;
        s.mind.dusk_active = true;
        s.mind.dusk_adenosine = 0.88;
        s.mind.dusk_phase = "phase 4 synaptic downscale".into();
        s.choice.arbitration_g = 0.82;
        s.choice.ccs_current = 0.84;
        s.system.stage = "s4 dusk".into();
        s.system.watts = 126.0;
        s.system.temp_c = 62;
        s.system.events_per_sec = 0.0;
        s.system.tokens_per_sec = 384_000.0;
        s.arena.show_fov_cone = false;
        s.arena.scene.show_fov_cone = false;
        s.arena.scene.camera.eye = thrive_math::Vec3::new(0.0, -4550.0, 1760.0);
        s.arena.scene.camera.target = thrive_math::Vec3::new(0.0, 0.0, 180.0);
        s
    }
}
