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
    /// Relative path/name of the checkpoint currently driving the live brain (empty if none).
    pub active_checkpoint: String,
    /// Stage label of the active checkpoint (e.g. `"s3"`).
    pub active_checkpoint_stage: String,
    /// Cumulative training decision events of the active checkpoint.
    pub active_checkpoint_events: u64,
    /// `true` when the host automatically hot-reloads the newest complete checkpoint on disk.
    pub auto_follow_latest: bool,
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
            active_checkpoint: String::new(),
            active_checkpoint_stage: String::new(),
            active_checkpoint_events: 0,
            auto_follow_latest: true,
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

/// The ten `thrive` CLI jobs drivable from the unified UI (`gpu-s0` .. `play`).
///
/// Pure data: the label is the exact CLI subcommand and [`JobKind::argv`] maps edited
/// options to CLI flags. Spawning / killing processes lives in `thrive-cli::jobs`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum JobKind {
    #[serde(rename = "gpu-s0")]
    GpuS0,
    #[serde(rename = "gpu-train")]
    GpuTrain,
    /// Self-contained S0 -> S5 campaign: the default one-click `btn-train` job.
    #[default]
    #[serde(rename = "train-campaign")]
    TrainCampaign,
    #[serde(rename = "calibrate-corpus")]
    CalibrateCorpus,
    #[serde(rename = "bringup")]
    Bringup,
    #[serde(rename = "g0-audit")]
    G0Audit,
    #[serde(rename = "eval-t3-t4")]
    EvalT3T4,
    #[serde(rename = "verify-g1")]
    VerifyG1,
    #[serde(rename = "graduate")]
    Graduate,
    #[serde(rename = "play")]
    Play,
}

impl JobKind {
    pub const ALL: [Self; 10] = [
        Self::GpuS0,
        Self::GpuTrain,
        Self::TrainCampaign,
        Self::CalibrateCorpus,
        Self::Bringup,
        Self::G0Audit,
        Self::EvalT3T4,
        Self::VerifyG1,
        Self::Graduate,
        Self::Play,
    ];

    /// Exact lowercase CLI subcommand.
    pub const fn label(self) -> &'static str {
        match self {
            Self::GpuS0 => "gpu-s0",
            Self::GpuTrain => "gpu-train",
            Self::TrainCampaign => "train-campaign",
            Self::CalibrateCorpus => "calibrate-corpus",
            Self::Bringup => "bringup",
            Self::G0Audit => "g0-audit",
            Self::EvalT3T4 => "eval-t3-t4",
            Self::VerifyG1 => "verify-g1",
            Self::Graduate => "graduate",
            Self::Play => "play",
        }
    }

    pub const fn key_id(self) -> &'static str {
        match self {
            Self::GpuS0 => "job-gpu-s0",
            Self::GpuTrain => "job-gpu-train",
            Self::TrainCampaign => "job-train-campaign",
            Self::CalibrateCorpus => "job-calibrate-corpus",
            Self::Bringup => "job-bringup",
            Self::G0Audit => "job-g0-audit",
            Self::EvalT3T4 => "job-eval-t3-t4",
            Self::VerifyG1 => "job-verify-g1",
            Self::Graduate => "job-graduate",
            Self::Play => "job-play",
        }
    }

    /// One-line purpose for the train panel.
    pub const fn summary(self) -> &'static str {
        match self {
            Self::GpuS0 => "stage s0 ssl distillation + world-model lock",
            Self::GpuTrain => "crash-resumable gpu rl + eggroll + dusk",
            Self::TrainCampaign => "unbroken s0 -> s5 lineage campaign",
            Self::CalibrateCorpus => "r08 activation calibration + elo ladder",
            Self::Bringup => "r00-r02 cuda / nvml / identity bringup",
            Self::G0Audit => "gate g0 full audit + safe corpus",
            Self::EvalT3T4 => "t3 turing + t4 planted-trap audit",
            Self::VerifyG1 => "all 5 gate g1 criteria",
            Self::Graduate => "all 5 strict graduation gates",
            Self::Play => "rlbot v5 / despair bridge play",
        }
    }

    /// `true` for the training-family jobs surfaced by `btn-train` / `training_active`.
    pub const fn is_training(self) -> bool {
        matches!(self, Self::GpuS0 | Self::GpuTrain | Self::TrainCampaign | Self::CalibrateCorpus)
    }

    /// `true` when the CLI subcommand requires a `--checkpoint` flag.
    pub const fn needs_checkpoint(self) -> bool {
        matches!(self, Self::EvalT3T4 | Self::VerifyG1 | Self::Graduate | Self::Play)
    }

    /// Editable options exposed by the train panel (pure spec table; keys are the exact
    /// CLI flag names in `snake_case`, values are edited UI-locally until `StartJob`).
    pub fn option_specs(self) -> &'static [JobOptionSpec] {
        const GPU_S0: &[JobOptionSpec] = &[
            JobOptionSpec::slider("n_arenas", "arenas", 64.0, 1024.0, 64.0, 512.0),
            JobOptionSpec::slider("total_chunks", "chunks", 1.0, 200.0, 1.0, 44.0),
            JobOptionSpec::slider("updates_per_chunk", "updates/chunk", 10.0, 500.0, 10.0, 120.0),
            JobOptionSpec::slider("eval_games", "eval games", 4.0, 200.0, 4.0, 40.0),
            JobOptionSpec::slider("eval_secs", "eval secs", 30.0, 600.0, 30.0, 300.0),
            JobOptionSpec::checkpoint("resume", "resume (optional)", false),
        ];
        const STAGES: &[&str] = &["S1", "S2", "S3", "S4", "S5"];
        const GPU_TRAIN: &[JobOptionSpec] = &[
            JobOptionSpec::checkpoint("resume", "resume checkpoint", true),
            JobOptionSpec::choice("stage", "stage", STAGES, "S1"),
            JobOptionSpec::slider("iterations", "iterations", 1.0, 400.0, 1.0, 40.0),
            JobOptionSpec::slider("n_arenas", "arenas", 64.0, 1024.0, 64.0, 512.0),
            JobOptionSpec::slider("rollout_steps", "rollout steps", 16.0, 256.0, 16.0, 64.0),
            JobOptionSpec::log_slider("lr", "learning rate", -6.0, -2.0, 0.05, 1.2e-4),
            JobOptionSpec::slider("ent_coef", "entropy coef", 0.0, 0.02, 0.001, 0.002),
            JobOptionSpec::slider("dusk_every", "dusk every", 1.0, 100.0, 1.0, 20.0),
            JobOptionSpec::slider("eval_every", "eval every", 1.0, 50.0, 1.0, 10.0),
        ];
        const TRAIN_CAMPAIGN: &[JobOptionSpec] = &[
            JobOptionSpec::slider("s0_episodes", "s0 episodes", 4.0, 100.0, 2.0, 28.0),
            JobOptionSpec::slider("s0_epochs", "s0 epochs", 2.0, 50.0, 1.0, 14.0),
            JobOptionSpec::slider("rl_rounds_per_stage", "rl rounds/stage", 1.0, 10.0, 1.0, 3.0),
            JobOptionSpec::slider("es_perturb", "es perturb", 4.0, 64.0, 4.0, 16.0),
            JobOptionSpec::slider("eval_matches", "eval matches", 2.0, 32.0, 2.0, 8.0),
        ];
        const CALIBRATE: &[JobOptionSpec] = &[
            JobOptionSpec::slider("cal_secs_per_game", "cal secs/game", 30.0, 300.0, 30.0, 120.0),
            JobOptionSpec::slider("ladder_secs_per_game", "ladder secs/game", 60.0, 600.0, 60.0, 300.0),
            JobOptionSpec::slider("ladder_games_per_pair", "ladder games/pair", 4.0, 32.0, 4.0, 16.0),
        ];
        const EVAL_T3_T4: &[JobOptionSpec] = &[
            JobOptionSpec::checkpoint("checkpoint", "checkpoint", true),
            JobOptionSpec::slider("seeds", "seeds", 1.0, 20.0, 1.0, 5.0),
        ];
        const VERIFY_G1: &[JobOptionSpec] = &[
            JobOptionSpec::checkpoint("checkpoint", "checkpoint", true),
            JobOptionSpec::slider("eval_games", "eval games", 4.0, 200.0, 4.0, 40.0),
            JobOptionSpec::slider("eval_secs", "eval secs", 30.0, 600.0, 30.0, 300.0),
            JobOptionSpec::slider("k_passes", "k passes", 1.0, 4.0, 1.0, 2.0),
        ];
        const GRADUATE: &[JobOptionSpec] = &[
            JobOptionSpec::checkpoint("checkpoint", "checkpoint", true),
            JobOptionSpec::slider("games_per_matchup", "games/matchup", 10.0, 200.0, 10.0, 100.0),
            JobOptionSpec::slider("match_secs", "match secs", 60.0, 600.0, 60.0, 300.0),
            JobOptionSpec::slider("exploiter_iters", "exploiter iters", 1.0, 50.0, 1.0, 15.0),
            JobOptionSpec::slider("k_passes", "k passes", 1.0, 4.0, 1.0, 2.0),
        ];
        const MODES: &[&str] = &["rlbot", "despair"];
        const BOOLS: &[&str] = &["false", "true"];
        const PLAY: &[JobOptionSpec] = &[
            JobOptionSpec::checkpoint("checkpoint", "checkpoint", true),
            JobOptionSpec::choice("mode", "mode", MODES, "rlbot"),
            JobOptionSpec::slider("car_index", "car index", 0.0, 5.0, 1.0, 0.0),
            JobOptionSpec::slider("k_passes", "k passes", 1.0, 4.0, 1.0, 2.0),
            JobOptionSpec::choice("self_test", "self test", BOOLS, "false"),
        ];
        match self {
            Self::GpuS0 => GPU_S0,
            Self::GpuTrain => GPU_TRAIN,
            Self::TrainCampaign => TRAIN_CAMPAIGN,
            Self::CalibrateCorpus => CALIBRATE,
            Self::Bringup | Self::G0Audit => &[],
            Self::EvalT3T4 => EVAL_T3_T4,
            Self::VerifyG1 => VERIFY_G1,
            Self::Graduate => GRADUATE,
            Self::Play => PLAY,
        }
    }

    /// Maps edited options to exact CLI argv (subcommand first, flags sorted by key).
    /// Unset options keep the CLI defaults; required paths are injected by the job
    /// runner before spawning. Pure: zero process / filesystem contact.
    pub fn argv(self, options: &std::collections::BTreeMap<String, String>) -> Vec<String> {
        let mut argv = vec![self.label().to_owned()];
        for (key, value) in options {
            // `out_ckpt` is a per-run path injected by the runner, not an edited field.
            let accepted = self.option_specs().iter().any(|s| s.key == key)
                || (self == Self::GpuTrain && key == "out_ckpt");
            if value.is_empty() || !accepted {
                continue;
            }
            let flag = format!("--{}", key.replace('_', "-"));
            // clap bool flags take no value: present = true, absent = false.
            if key == "self_test" || key == "train_exploiters" {
                if value == "true" {
                    argv.push(flag);
                }
            } else {
                argv.push(flag);
                argv.push(value.clone());
            }
        }
        argv
    }
}

/// One editable job option (hyperparameter field) rendered from the shared widget kit.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct JobOptionSpec {
    /// Exact CLI flag name in `snake_case`.
    pub key: &'static str,
    pub label: &'static str,
    pub kind: JobOptionKind,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum JobOptionKind {
    /// Numeric slider; `log10` slides the exponent and stores `10^position`.
    Slider { lo: f32, hi: f32, step: f32, default: f32, log10: bool },
    /// Enumerated choice chips.
    Choice { values: &'static [&'static str], default: &'static str },
    /// Checkpoint picker fed by the host's checkpoint scan.
    Checkpoint { required: bool },
}

impl JobOptionSpec {
    const fn slider(key: &'static str, label: &'static str, lo: f32, hi: f32, step: f32, default: f32) -> Self {
        Self { key, label, kind: JobOptionKind::Slider { lo, hi, step, default, log10: false } }
    }
    const fn log_slider(key: &'static str, label: &'static str, lo: f32, hi: f32, step: f32, default: f32) -> Self {
        Self { key, label, kind: JobOptionKind::Slider { lo, hi, step, default, log10: true } }
    }
    const fn choice(key: &'static str, label: &'static str, values: &'static [&'static str], default: &'static str) -> Self {
        Self { key, label, kind: JobOptionKind::Choice { values, default } }
    }
    const fn checkpoint(key: &'static str, label: &'static str, required: bool) -> Self {
        Self { key, label, kind: JobOptionKind::Checkpoint { required } }
    }

    /// Default value as the stored option string.
    pub fn default_value(&self) -> String {
        match self.kind {
            JobOptionKind::Slider { default, log10, step, .. } => {
                if log10 {
                    format!("{default:.3e}")
                } else if step >= 1.0 {
                    format!("{}", default as i64)
                } else {
                    format!("{default:.4}")
                }
            }
            JobOptionKind::Choice { default, .. } => default.to_owned(),
            JobOptionKind::Checkpoint { .. } => String::new(),
        }
    }
}

/// Research / evaluation suites launchable from the eval panel (each maps to a CLI job).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum EvalSuite {
    #[default]
    #[serde(rename = "bringup")]
    Bringup,
    #[serde(rename = "g0-audit")]
    G0Audit,
    #[serde(rename = "calibrate-corpus")]
    CalibrateCorpus,
    #[serde(rename = "eval-t3-t4")]
    EvalT3T4,
    #[serde(rename = "verify-g1")]
    VerifyG1,
    #[serde(rename = "graduate")]
    Graduate,
}

impl EvalSuite {
    pub const ALL: [Self; 6] = [
        Self::Bringup,
        Self::G0Audit,
        Self::CalibrateCorpus,
        Self::EvalT3T4,
        Self::VerifyG1,
        Self::Graduate,
    ];

    pub const fn label(self) -> &'static str {
        match self {
            Self::Bringup => "bringup",
            Self::G0Audit => "g0 audit",
            Self::CalibrateCorpus => "calibrate",
            Self::EvalT3T4 => "t3 t4",
            Self::VerifyG1 => "verify g1",
            Self::Graduate => "graduate",
        }
    }

    pub const fn key_id(self) -> &'static str {
        match self {
            Self::Bringup => "suite-bringup",
            Self::G0Audit => "suite-g0-audit",
            Self::CalibrateCorpus => "suite-calibrate-corpus",
            Self::EvalT3T4 => "suite-eval-t3-t4",
            Self::VerifyG1 => "suite-verify-g1",
            Self::Graduate => "suite-graduate",
        }
    }

    pub const fn job_kind(self) -> JobKind {
        match self {
            Self::Bringup => JobKind::Bringup,
            Self::G0Audit => JobKind::G0Audit,
            Self::CalibrateCorpus => JobKind::CalibrateCorpus,
            Self::EvalT3T4 => JobKind::EvalT3T4,
            Self::VerifyG1 => JobKind::VerifyG1,
            Self::Graduate => JobKind::Graduate,
        }
    }
}

/// Job runner lifecycle phase (`Idle / Running / Done / Failed / Cancelled`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum JobPhase {
    #[default]
    Idle,
    Running,
    Done,
    Failed,
    Cancelled,
}

impl JobPhase {
    pub const fn label(self) -> &'static str {
        match self {
            Self::Idle => "idle",
            Self::Running => "running",
            Self::Done => "done",
            Self::Failed => "failed",
            Self::Cancelled => "cancelled",
        }
    }
}

/// One discovered `.thrv` checkpoint (host scan of the checkpoints directory).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CheckpointEntry {
    pub name: String,
    /// Path relative to the working directory, passed back via `SelectCheckpoint`.
    pub path: String,
    pub bytes: u64,
}

/// One finished job kept in the bounded history shown by the eval panel.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct JobRecord {
    pub kind: JobKind,
    pub outcome: JobPhase,
    pub note: String,
    pub unix_secs: u64,
}

/// One gate report badge parsed from `results/*.md` (read-only host scan).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct GateReport {
    pub name: String,
    /// `pass` / `fail` / `pending`.
    pub verdict: String,
    pub detail: String,
}

/// Live job runner readout published by the `thrive ui` host (absent in trainer-written
/// telemetry JSON: defaults to "no job host").
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct JobsTelemetry {
    /// `true` once a host actually runs the subprocess job runner.
    pub live: bool,
    pub phase: JobPhase,
    /// Running (or most recent) job kind.
    pub kind: JobKind,
    pub pid: u32,
    pub step: u64,
    pub total: u64,
    pub loss: f32,
    /// Report / error / refusal reason.
    pub note: String,
    /// Jobs waiting for the single GPU slot.
    pub queued: Vec<JobKind>,
    pub checkpoints: Vec<CheckpointEntry>,
    /// Most recent finished jobs, newest first (bounded by the host).
    pub history: Vec<JobRecord>,
    pub gates: Vec<GateReport>,
}

impl Default for JobsTelemetry {
    fn default() -> Self {
        Self {
            live: false,
            phase: JobPhase::Idle,
            kind: JobKind::default(),
            pid: 0,
            step: 0,
            total: 0,
            loss: 0.0,
            note: String::new(),
            queued: Vec::new(),
            checkpoints: Vec::new(),
            history: Vec::new(),
            gates: Vec::new(),
        }
    }
}

/// Read-only research file tree (host scan of `literature/`, `research/`, `spec/`,
/// `results/*.md`). The viewer text itself is shell-local (`OpenResearchFile`).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ResearchTelemetry {
    /// Relative file paths, sorted.
    pub files: Vec<String>,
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
    // ---- unified ML / research job controls (drained into the `thrive-cli` job runner) ----
    /// Pick which CLI job the train / eval panel targets.
    SelectJob(JobKind),
    /// Launch the selected job with the panel's current options (LIVE).
    StartJob,
    /// Cancel the running job (kill child) or clear the queue (LIVE).
    StopJob,
    /// Edit a hyperparameter / flag; UI-local until `StartJob` (shell-local).
    SetJobOption { key: String, value: String },
    /// Launch a research / eval suite (LIVE).
    RunEval(EvalSuite),
    /// Run dusk consolidation (LIVE; replaces the old no-op `TriggerDusk` backend).
    RunDusk,
    /// thrive: g0-audit safe-corpus suite (LIVE).
    RunEscapeTests,
    /// Select the checkpoint used by eval / play / resume jobs + sha-256 verify (LIVE).
    SelectCheckpoint(String),
    // ---- presentation-only (handled inside the desktop shell, never forwarded) ----
    /// Save the current 3D viewport frame as a PNG.
    CaptureViewport,
    /// Read-only research viewer selection (shell-local file read).
    OpenResearchFile(String),
}

impl UiIntent {
    /// Intents consumed by the desktop shell itself (they never reach the host queue).
    pub const fn is_shell_local(&self) -> bool {
        matches!(self, Self::CaptureViewport | Self::SetJobOption { .. } | Self::OpenResearchFile(_))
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
    /// Live job runner readout; absent in trainer-written telemetry JSON.
    #[serde(default)]
    pub jobs: JobsTelemetry,
    /// Read-only research file tree; absent in trainer-written telemetry JSON.
    #[serde(default)]
    pub research: ResearchTelemetry,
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

/// Sample job-runner readout for the demo scenes (the live host overwrites it with the
/// real subprocess state, checkpoint scan, and gate-report scan).
fn demo_jobs() -> JobsTelemetry {
    JobsTelemetry {
        live: true,
        phase: JobPhase::Running,
        kind: JobKind::GpuTrain,
        pid: 4242,
        step: 12,
        total: 40,
        loss: 0.031,
        note: "s2 iter 12/40 eval=0.812 elo=2120".into(),
        queued: vec![JobKind::EvalT3T4],
        checkpoints: vec![
            CheckpointEntry { name: "stage_s1_g1.thrv".into(), path: "checkpoints/stage_s1_g1.thrv".into(), bytes: 12_402_688 },
            CheckpointEntry { name: "rolling_s1_i0100.thrv".into(), path: "checkpoints/rolling_s1_i0100.thrv".into(), bytes: 12_402_688 },
            CheckpointEntry { name: "stage_s0.thrv".into(), path: "checkpoints/stage_s0.thrv".into(), bytes: 12_402_688 },
        ],
        history: vec![
            JobRecord { kind: JobKind::VerifyG1, outcome: JobPhase::Done, note: "gate g1: 4/5 criteria pass".into(), unix_secs: 1_764_800_000 },
            JobRecord { kind: JobKind::Bringup, outcome: JobPhase::Done, note: "r00-r02 pass".into(), unix_secs: 1_764_799_000 },
        ],
        gates: vec![
            GateReport { name: "g0".into(), verdict: "pass".into(), detail: "status: pass".into() },
            GateReport { name: "g1".into(), verdict: "fail".into(), detail: "gate g1 status: fail".into() },
            GateReport { name: "r00".into(), verdict: "pass".into(), detail: "status: pass".into() },
        ],
    }
}

/// Sample research file tree mirroring the repository layout (demo scenes only).
fn demo_research() -> ResearchTelemetry {
    ResearchTelemetry {
        files: [
            "literature/PROVENANCE_AND_LICENSES.md",
            "literature/references.bib",
            "research/01-local-research-synthesis.md",
            "research/02-mech-bot-corpus-audit.md",
            "research/03-frontier-literature-synthesis.md",
            "research/04-user-axioms-and-bio-priors.md",
            "spec/01-event-driven-physics-sim.md",
            "spec/06-sober-rune-ui.md",
            "results/G0.md",
            "results/G1.md",
            "results/campaign_summary.md",
        ]
        .iter()
        .map(|s| (*s).to_owned())
        .collect(),
    }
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
            jobs: JobsTelemetry::default(),
            research: ResearchTelemetry::default(),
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
            jobs: demo_jobs(),
            research: demo_research(),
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
