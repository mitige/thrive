//! Interactive sandbox simulation driven by the `thrive ui` desktop UI.
//!
//! Pure CPU logic (no window, no GPU): it applies [`UiIntent`]s to a live
//! [`EventSimWorld`], advances it in fixed 120 Hz steps scaled by the playback
//! speed, turns simulation outcomes into a bounded event log, and fills the
//! [`UiSnapshot`] sent back to the UI. The optional learned policy is injected
//! through [`BrainPolicy`] so this module stays testable without CUDA.

use crate::gpu_pipeline::world_to_render_scene;
use crate::jobs::JobRunner;
use std::collections::{HashMap, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use thrive_math::{SplitMix64, Vec3};
use thrive_motor::{HybridActionIntent, MotorController, TimingMode};
use thrive_sim::{CarControls, EventSimWorld, MatchPhase, SimOutcomeEvent, Team};
use thrive_ui::{
    BallLaunch, CarTelemetry, ControlPolicy, GRAVITY_RANGE, MotorProfileMode, PlantedTrap,
    SPEED_RANGE, SandboxTelemetry, SimEventEntry, SimEventKind, TeamFormat, UiIntent, UiSnapshot,
};

/// Fixed physics step (`step_fixed_parity_120hz`).
pub const SIM_DT: f64 = 1.0 / 120.0;
/// Most events kept for the UI log.
pub const EVENT_RING_CAP: usize = 200;
/// Catch-up cap per host tick: beyond this the sandbox runs slower than real time
/// instead of spiralling (0.25 s of simulated time per tick).
pub const MAX_STEPS_PER_TICK: usize = 30;
/// Kickoff spawn variants exposed as "arenas" (`Arena::kickoff_spawn` uses `slot % 5`).
pub const KICKOFF_VARIANTS: u16 = 5;
/// Brain decisions every N physics steps (15 Hz at 120 Hz physics, matching GPU training & `thrive play`).
pub const BRAIN_DECISION_STRIDE: u64 = 8;
/// Cognitive decision interval in seconds (`8 / 120 = 66.67 ms`, 15 Hz).
pub const BRAIN_DECISION_DT: f64 = BRAIN_DECISION_STRIDE as f64 * SIM_DT;
/// Ball impacts below this speed are not logged (rolling contact noise).
const BOUNCE_LOG_MIN_SPEED: f32 = 300.0;
/// Consecutive contact frames of one car within this window count as one touch.
const TOUCH_DEBOUNCE_S: f64 = 0.15;

/// Verified checkpoint lineage metadata surfaced by a live [`BrainPolicy`].
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct LoadedCheckpointInfo {
    pub sha256: String,
    pub stage: String,
    pub total_events: u64,
}

/// Learned controller for every car of the world (implemented on the GPU in `cmd::ui`).
pub trait BrainPolicy: Send {
    /// Fills `out[i]` for `world.cars[i]`.
    fn decide(&mut self, world: &EventSimWorld, out: &mut [CarControls]) -> anyhow::Result<()>;
    /// Fills full [`HybridActionIntent`]s using live motor spline history and the active sensorimotor profile.
    fn decide_with_context(
        &mut self,
        world: &EventSimWorld,
        _motor_profile: MotorProfileMode,
        _motor_splines: &[[f32; 11]],
        out: &mut [HybridActionIntent],
    ) -> anyhow::Result<()> {
        let mut ctrls = vec![CarControls::default(); out.len()];
        self.decide(world, &mut ctrls)?;
        for (dst, c) in out.iter_mut().zip(ctrls) {
            *dst = controls_to_intent(c);
        }
        Ok(())
    }
    /// Forgets recurrent state (world rebuilt or kickoff).
    fn reset(&mut self);
    /// Metadata for the currently loaded checkpoint (if known).
    fn info(&self) -> Option<LoadedCheckpointInfo> {
        None
    }
    /// Hot-swaps weights in-place from `checkpoint` without rebuilding the CUDA context.
    /// On error, implementations must keep their previously loaded weights intact.
    fn reload(&mut self, _checkpoint: &Path) -> anyhow::Result<LoadedCheckpointInfo> {
        anyhow::bail!("in-place checkpoint reload unsupported by this policy")
    }
}

pub struct Sandbox {
    pub world: EventSimWorld,
    pub team_format: TeamFormat,
    pub arena_idx: u16,
    pub paused: bool,
    pub speed: f32,
    pub policy: ControlPolicy,
    pub motor_profile: MotorProfileMode,
    pub selected_mind: usize,
    pub active_trap: PlantedTrap,
    pub intents_applied: u64,
    pub checkpoint: Option<PathBuf>,
    pub checkpoint_sha256: Option<String>,
    pub active_checkpoint_label: String,
    pub active_checkpoint_stage: String,
    pub active_checkpoint_events: u64,
    pub auto_follow_latest: bool,
    pending_checkpoint_load: Option<PathBuf>,
    /// Physics steps executed since start (for rate readouts).
    pub steps_total: u64,
    /// Unified ML job runner (injected by `cmd::ui`; `None` in CPU-only tests).
    jobs: Option<Arc<JobRunner>>,
    brain: Option<Box<dyn BrainPolicy>>,
    pending_steps: usize,
    accumulator: f64,
    tick: u64,
    raw: Vec<CarControls>,
    intents: Vec<HybridActionIntent>,
    motors: Vec<MotorController>,
    applied: Vec<CarControls>,
    events: VecDeque<SimEventEntry>,
    next_seq: u64,
    goals: u32,
    touches: HashMap<u32, u32>,
    last_touch_at: HashMap<u32, f64>,
    rng: SplitMix64,
}

impl Sandbox {
    pub fn new(brain: Option<Box<dyn BrainPolicy>>, checkpoint: Option<PathBuf>) -> Self {
        let policy = if brain.is_some() { ControlPolicy::Brain } else { ControlPolicy::Chase };
        let team_format = TeamFormat::TwoVTwo;
        let mut world = EventSimWorld::new_standard_match(cars_per_team(team_format));
        world.setup_kickoff(0);
        let n = world.cars.len();
        let initial_info = brain.as_deref().and_then(BrainPolicy::info);
        let initial_sha = initial_info
            .as_ref()
            .map(|i| i.sha256.clone())
            .filter(|s| !s.is_empty());
        let initial_stage = initial_info
            .as_ref()
            .map(|i| i.stage.to_lowercase())
            .unwrap_or_default();
        let initial_events = initial_info.as_ref().map_or(0, |i| i.total_events);
        let initial_label = if brain.is_some() {
            checkpoint
                .as_ref()
                .map(|p| p.display().to_string())
                .unwrap_or_default()
        } else {
            String::new()
        };
        Self {
            world,
            team_format,
            arena_idx: 0,
            paused: false,
            speed: 1.0,
            policy,
            motor_profile: MotorProfileMode::Elite,
            selected_mind: 0,
            active_trap: PlantedTrap::None,
            intents_applied: 0,
            checkpoint,
            checkpoint_sha256: initial_sha,
            active_checkpoint_label: initial_label,
            active_checkpoint_stage: initial_stage,
            active_checkpoint_events: initial_events,
            auto_follow_latest: true,
            pending_checkpoint_load: None,
            steps_total: 0,
            jobs: None,
            brain,
            pending_steps: 0,
            accumulator: 0.0,
            tick: 0,
            raw: vec![CarControls::default(); n],
            intents: vec![HybridActionIntent::default(); n],
            motors: build_motors(n, MotorProfileMode::Elite),
            applied: vec![CarControls::default(); n],
            events: VecDeque::with_capacity(EVENT_RING_CAP),
            next_seq: 0,
            goals: 0,
            touches: HashMap::new(),
            last_touch_at: HashMap::new(),
            rng: SplitMix64::new(0x5A4D_B0C5),
        }
    }

    pub fn brain_available(&self) -> bool {
        self.brain.is_some()
    }

    pub fn set_active_checkpoint_label(&mut self, label: impl Into<String>) {
        self.active_checkpoint_label = label.into();
    }

    pub fn take_pending_checkpoint_load(&mut self) -> Option<PathBuf> {
        self.pending_checkpoint_load.take()
    }

    /// Hot-reloads `path` into the live brain in-place (or constructs a brain via `loader` if none
    /// was loaded yet). On failure, the previously active brain, policy, and checkpoint stay intact.
    pub fn hot_reload_checkpoint<F>(
        &mut self,
        path: &Path,
        label: String,
        verb: &str,
        force_brain_policy: bool,
        loader: F,
    ) -> anyhow::Result<LoadedCheckpointInfo>
    where
        F: FnOnce(&Path) -> anyhow::Result<Box<dyn BrainPolicy>>,
    {
        let info = if let Some(brain) = self.brain.as_mut() {
            brain.reload(path)?
        } else {
            let new_brain = loader(path)?;
            let info = new_brain.info().unwrap_or_default();
            self.brain = Some(new_brain);
            info
        };
        let same_weights = !info.sha256.is_empty()
            && self.checkpoint_sha256.as_deref() == Some(info.sha256.as_str());
        self.checkpoint = Some(path.to_path_buf());
        self.checkpoint_sha256 = (!info.sha256.is_empty()).then(|| info.sha256.clone());
        self.active_checkpoint_label = label.clone();
        self.active_checkpoint_stage = info.stage.to_lowercase();
        self.active_checkpoint_events = info.total_events;
        if force_brain_policy || self.policy == ControlPolicy::Chase {
            self.policy = ControlPolicy::Brain;
        }
        let short_sha = &info.sha256[..info.sha256.len().min(8)];
        let note = if same_weights {
            format!("{verb}: {label} (same weights sha {short_sha})")
        } else if info.total_events >= 1_000_000 {
            format!(
                "{verb}: {label} ({}, {:.1}m ev, sha {short_sha})",
                info.stage.to_lowercase(),
                info.total_events as f64 / 1_000_000.0,
            )
        } else {
            format!(
                "{verb}: {label} ({}, {} ev, sha {short_sha})",
                info.stage.to_lowercase(),
                info.total_events,
            )
        };
        self.log(SimEventKind::Control, note);
        Ok(info)
    }

    /// Injects the unified ML job runner so training / dusk / bridge / trap intents
    /// drive real `thrive` subprocesses instead of logging honest no-ops.
    pub fn attach_jobs(&mut self, runner: Arc<JobRunner>) {
        self.jobs = Some(runner);
    }

    #[cfg(test)]
    pub fn events(&self) -> impl Iterator<Item = &SimEventEntry> {
        self.events.iter()
    }

    fn kickoff_shift(&self) -> usize {
        usize::from(self.arena_idx % KICKOFF_VARIANTS)
    }

    fn car_label(&self, car_id: u32) -> String {
        let mut blue = 0;
        let mut orange = 0;
        for c in &self.world.cars {
            let n = if c.team == Team::Blue {
                blue += 1;
                blue
            } else {
                orange += 1;
                orange
            };
            if c.id == car_id {
                return format!("{}{n}", if c.team == Team::Blue { "b" } else { "o" });
            }
        }
        format!("car{car_id}")
    }

    pub fn log(&mut self, kind: SimEventKind, text: impl Into<String>) {
        if self.events.len() >= EVENT_RING_CAP {
            self.events.pop_front();
        }
        self.events.push_back(SimEventEntry {
            seq: self.next_seq,
            time: self.world.time as f32,
            kind,
            text: text.into().to_lowercase(),
        });
        self.next_seq += 1;
    }

    /// Logs a control event, rewriting the previous one when it shares `prefix`
    /// (a slider drag produces one line, not one per frame).
    fn log_setting(&mut self, prefix: &str, text: String) {
        if let Some(last) = self.events.back_mut()
            && last.kind == SimEventKind::Control
            && last.text.starts_with(prefix)
        {
            last.text = text.to_lowercase();
            last.time = self.world.time as f32;
            return;
        }
        self.log(SimEventKind::Control, text);
    }

    fn kickoff(&mut self) {
        self.world.setup_kickoff(self.kickoff_shift());
        self.tick = 0;
        let n = self.world.cars.len();
        self.raw.iter_mut().for_each(|c| *c = CarControls::default());
        self.intents
            .iter_mut()
            .for_each(|i| *i = HybridActionIntent::default());
        self.motors = build_motors(n, self.motor_profile);
        self.applied.iter_mut().for_each(|c| *c = CarControls::default());
        if let Some(b) = self.brain.as_mut() {
            b.reset();
        }
    }

    fn reset_match(&mut self) {
        self.world.blue_score = 0;
        self.world.orange_score = 0;
        self.world.time_remaining = self.world.match_length_secs;
        self.goals = 0;
        self.touches.clear();
        self.last_touch_at.clear();
        self.kickoff();
    }

    fn rebuild_world(&mut self) {
        let gravity = self.world.gravity_z;
        let unlimited = self.world.unlimited_boost;
        self.world = EventSimWorld::new_standard_match(cars_per_team(self.team_format));
        self.world.gravity_z = gravity;
        self.world.unlimited_boost = unlimited;
        let n = self.world.cars.len();
        self.raw = vec![CarControls::default(); n];
        self.intents = vec![HybridActionIntent::default(); n];
        self.motors = build_motors(n, self.motor_profile);
        self.applied = vec![CarControls::default(); n];
        self.reset_match();
    }

    /// Applies one UI intent. Every intent counts toward `intents_applied`, including
    /// presentation-only ones, so the UI can compare it with what it forwarded.
    pub fn apply_intent(&mut self, intent: UiIntent) {
        self.intents_applied += 1;
        match intent {
            UiIntent::SetSimPaused(p) => {
                self.paused = p;
                self.accumulator = 0.0;
                self.log(SimEventKind::Control, if p { "paused" } else { "resumed" });
            }
            UiIntent::StepSim => {
                self.paused = true;
                self.pending_steps += 1;
            }
            UiIntent::ResetKickoff => {
                self.kickoff();
                self.log(SimEventKind::Control, "kickoff");
            }
            UiIntent::ResetMatch => {
                self.reset_match();
                self.log(SimEventKind::Control, "match reset");
            }
            UiIntent::SetGravity(g) => {
                if g.is_finite() {
                    let g = g.clamp(GRAVITY_RANGE.0, GRAVITY_RANGE.1);
                    self.world.gravity_z = g;
                    self.log_setting("gravity", format!("gravity {g:.0} uu/s2"));
                }
            }
            UiIntent::SetUnlimitedBoost(on) => {
                self.world.unlimited_boost = on;
                if on {
                    self.world.cars.iter_mut().for_each(|c| c.boost = 100.0);
                }
                self.log(
                    SimEventKind::Control,
                    if on { "unlimited boost on" } else { "unlimited boost off" },
                );
            }
            UiIntent::LaunchBall(l) => {
                self.launch_ball(l);
                self.log(SimEventKind::Control, format!("ball: {}", l.label()));
            }
            UiIntent::SetControlPolicy(p) => {
                if p == ControlPolicy::Brain && self.brain.is_none() {
                    self.log(SimEventKind::Control, "brain refused: no checkpoint loaded");
                } else {
                    self.policy = p;
                    if let Some(b) = self.brain.as_mut() {
                        b.reset();
                    }
                    self.log(SimEventKind::Control, format!("control: {}", p.label()));
                }
            }
            UiIntent::ClearEvents => self.events.clear(),
            UiIntent::SetPlaybackSpeed(s) => {
                if s.is_finite() {
                    self.speed = s.clamp(SPEED_RANGE.0, SPEED_RANGE.1);
                    let speed = self.speed;
                    self.log_setting("speed", format!("speed {speed:.2}x"));
                }
            }
            UiIntent::SetTeamFormat(f) => {
                if f != self.team_format {
                    self.team_format = f;
                    self.rebuild_world();
                    self.log(SimEventKind::Control, format!("format {}", f.label()));
                }
            }
            UiIntent::SelectArena(idx) => {
                self.arena_idx = idx % KICKOFF_VARIANTS;
                self.kickoff();
                let n = self.arena_idx + 1;
                self.log(SimEventKind::Control, format!("kickoff variant {n}/{KICKOFF_VARIANTS}"));
            }
            UiIntent::SetMotorProfile(m) => {
                if self.motor_profile != m {
                    self.motor_profile = m;
                    self.motors = build_motors(self.world.cars.len(), m);
                }
                self.log(SimEventKind::Control, format!("motor profile {}", m.label()));
            }
            UiIntent::SelectMind(i) => self.selected_mind = i,
            UiIntent::SelectPlantedTrap(t) => {
                self.active_trap = t;
                if let Some(runner) = &self.jobs {
                    runner.apply_intent(&UiIntent::SelectPlantedTrap(t));
                    if t == PlantedTrap::None {
                        self.log(SimEventKind::Control, "trap none: canonical play");
                    } else {
                        self.log(
                            SimEventKind::Control,
                            format!("trap {} armed: eval-t3-t4 job requested", t.label()),
                        );
                    }
                } else {
                    self.log(
                        SimEventKind::Control,
                        format!("trap {t:?} selected (display only: no trap backend in the sandbox)"),
                    );
                }
            }
            UiIntent::SaveAndVerifyCheckpoint => self.verify_checkpoint(),
            UiIntent::SetTraining(on) => {
                if let Some(runner) = &self.jobs {
                    runner.apply_intent(&UiIntent::SetTraining(on));
                    self.log(
                        SimEventKind::Control,
                        if on { "training job start requested" } else { "training job stop requested" },
                    );
                } else if on {
                    self.log(
                        SimEventKind::Control,
                        "training is not run by thrive ui: start thrive train (telemetry shows here)",
                    );
                }
            }
            UiIntent::TriggerDusk | UiIntent::RunDusk => {
                if let Some(runner) = &self.jobs {
                    runner.apply_intent(&UiIntent::RunDusk);
                    self.log(
                        SimEventKind::Control,
                        "dusk consolidation requested (gpu-train iter 1 dusk-every 1)",
                    );
                } else {
                    self.log(SimEventKind::Control, "dusk needs the trainer: not available in the sandbox");
                }
            }
            UiIntent::SetRlBotBridge(on) => {
                if let Some(runner) = &self.jobs {
                    runner.apply_intent(&UiIntent::SetRlBotBridge(on));
                    self.log(
                        SimEventKind::Control,
                        if on {
                            "rlbot bridge: thrive play job requested"
                        } else {
                            "rlbot bridge: play job stop requested"
                        },
                    );
                } else if on {
                    self.log(SimEventKind::Control, "rlbot bridge not implemented by thrive ui");
                }
            }
            // ---- unified ML / research job controls (drained into the job runner) ----
            UiIntent::SelectJob(kind) => {
                if let Some(runner) = &self.jobs {
                    runner.apply_intent(&UiIntent::SelectJob(kind));
                }
                self.log(SimEventKind::Control, format!("job selected: {}", kind.label()));
            }
            UiIntent::StartJob => {
                if let Some(runner) = &self.jobs {
                    runner.apply_intent(&UiIntent::StartJob);
                    self.log(SimEventKind::Control, "job start requested");
                } else {
                    self.log(SimEventKind::Control, "no job runner on this host");
                }
            }
            UiIntent::StopJob => {
                if let Some(runner) = &self.jobs {
                    runner.apply_intent(&UiIntent::StopJob);
                    self.log(SimEventKind::Control, "job stop requested");
                } else {
                    self.log(SimEventKind::Control, "no job runner on this host");
                }
            }
            UiIntent::RunEval(suite) => {
                if let Some(runner) = &self.jobs {
                    runner.apply_intent(&UiIntent::RunEval(suite));
                    self.log(
                        SimEventKind::Control,
                        format!("eval suite requested: {} ({})", suite.label(), suite.job_kind().label()),
                    );
                } else {
                    self.log(SimEventKind::Control, "no job runner on this host");
                }
            }
            UiIntent::RunEscapeTests => {
                if let Some(runner) = &self.jobs {
                    runner.apply_intent(&UiIntent::RunEscapeTests);
                    self.log(SimEventKind::Control, "safe corpus audit requested (g0-audit)");
                } else {
                    self.log(SimEventKind::Control, "no job runner on this host");
                }
            }
            UiIntent::SelectCheckpoint(path) => {
                if let Some(runner) = &self.jobs {
                    runner.apply_intent(&UiIntent::SelectCheckpoint(path.clone()));
                }
                let pb = PathBuf::from(&path);
                self.checkpoint = Some(pb.clone());
                self.checkpoint_sha256 = None;
                self.pending_checkpoint_load = Some(pb);
                self.log(
                    SimEventKind::Control,
                    format!("checkpoint selected: {path} (hot-reloading live brain)"),
                );
            }
            // Presentation-only: the UI owns these; nothing to simulate.
            UiIntent::SetMonochrome3d(_)
            | UiIntent::SetCameraMode(_)
            | UiIntent::SetOverlays { .. }
            | UiIntent::CaptureViewport
            // Shell-local: consumed by the desktop shell, counted here for the handshake.
            | UiIntent::SetJobOption { .. }
            | UiIntent::OpenResearchFile(_) => {}
        }
    }

    fn verify_checkpoint(&mut self) {
        use sha2::{Digest, Sha256};
        let Some(path) = self.checkpoint.clone() else {
            self.log(SimEventKind::Control, "no checkpoint loaded: nothing to verify");
            return;
        };
        match std::fs::read(&path) {
            Ok(bytes) => {
                let sha = hex::encode(Sha256::digest(&bytes));
                self.log(
                    SimEventKind::Control,
                    format!("checkpoint sha256 {}... ({} bytes)", &sha[..12], bytes.len()),
                );
                self.checkpoint_sha256 = Some(sha);
            }
            Err(err) => {
                self.checkpoint_sha256 = None;
                self.log(SimEventKind::Control, format!("checkpoint unreadable: {err}"));
            }
        }
    }

    fn launch_ball(&mut self, launch: BallLaunch) {
        let now = self.world.time;
        let ball = &mut self.world.ball;
        let r = ball.radius;
        match launch {
            BallLaunch::Center => ball.reset_center(now),
            BallLaunch::PopUp => {
                ball.pos.z = ball.pos.z.max(r + 1.0);
                ball.vel = Vec3::new(ball.vel.x * 0.2, ball.vel.y * 0.2, 1400.0);
            }
            BallLaunch::ShotBlue | BallLaunch::ShotOrange => {
                let goal_y = if launch == BallLaunch::ShotBlue { -5120.0 } else { 5120.0 };
                let start = Vec3::new(0.0, goal_y * -0.25, r + 1.0);
                let target = Vec3::new(0.0, goal_y, 320.0);
                let d = target - start;
                let horiz = d.length_xy().max(1.0);
                let speed = 3000.0_f32;
                let t = horiz / speed;
                // Lob so it arrives near crossbar height despite gravity.
                let vz = (d.z - 0.5 * self.world.gravity_z * t * t) / t;
                ball.reset_center(now);
                ball.pos = start;
                ball.vel = Vec3::new(d.x / horiz * speed, d.y / horiz * speed, vz.clamp(0.0, 2000.0));
            }
            BallLaunch::Random => {
                let a = self.rng.next_f32() * std::f32::consts::TAU;
                let speed = 1200.0 + self.rng.next_f32() * 1800.0;
                let vz = 300.0 + self.rng.next_f32() * 1200.0;
                ball.pos.z = ball.pos.z.max(r + 1.0);
                ball.vel = Vec3::new(a.cos() * speed, a.sin() * speed, vz);
            }
        }
        ball.last_time = now;
    }

    /// Advances the simulation by `wall_dt` seconds of real time. Returns the number of
    /// physics steps run.
    pub fn advance(&mut self, wall_dt: f64) -> usize {
        if self.paused {
            self.accumulator = 0.0;
            let n = std::mem::take(&mut self.pending_steps).min(MAX_STEPS_PER_TICK);
            for _ in 0..n {
                self.step_once();
            }
            return n;
        }
        self.pending_steps = 0;
        let budget = SIM_DT * MAX_STEPS_PER_TICK as f64;
        self.accumulator = (self.accumulator + wall_dt.max(0.0) * f64::from(self.speed)).min(budget);
        let mut n = 0;
        while self.accumulator >= SIM_DT && n < MAX_STEPS_PER_TICK {
            self.accumulator -= SIM_DT;
            self.step_once();
            n += 1;
        }
        n
    }

    pub fn step_once(&mut self) {
        let n = self.world.cars.len();
        self.raw.resize(n, CarControls::default());
        self.intents.resize(n, HybridActionIntent::default());
        self.applied.resize(n, CarControls::default());
        if self.motors.len() != n {
            self.motors = build_motors(n, self.motor_profile);
        }

        let now = self.world.time;
        match self.policy {
            ControlPolicy::Idle => {
                for i in 0..n {
                    self.raw[i] = CarControls::default();
                    self.intents[i] = HybridActionIntent::default();
                    self.motors[i].set_intent(now, self.intents[i], TimingMode::Anticipated);
                }
            }
            ControlPolicy::Chase => {
                for i in 0..n {
                    let c = chase_controls(&self.world, i);
                    self.raw[i] = c;
                    self.intents[i] = controls_to_intent(c);
                    self.motors[i].set_intent(now, self.intents[i], TimingMode::Anticipated);
                }
            }
            ControlPolicy::Brain => {
                if self.tick.is_multiple_of(BRAIN_DECISION_STRIDE)
                    && self.brain.is_some()
                {
                    let splines: Vec<[f32; 11]> = self
                        .motors
                        .iter()
                        .map(MotorController::prev_motor_spline_features)
                        .collect();
                    let res = self.brain.as_mut().unwrap().decide_with_context(
                        &self.world,
                        self.motor_profile,
                        &splines,
                        &mut self.intents,
                    );
                    match res {
                        Ok(()) => {
                            for i in 0..n {
                                self.raw[i] = self.intents[i].to_car_controls();
                                self.motors[i].set_intent(
                                    now,
                                    self.intents[i],
                                    TimingMode::Anticipated,
                                );
                            }
                        }
                        Err(err) => {
                            self.brain = None;
                            self.policy = ControlPolicy::Chase;
                            self.log(
                                SimEventKind::Control,
                                format!("brain inference failed ({err:#}): switched to chase"),
                            );
                        }
                    }
                }
            }
        }

        for i in 0..n {
            self.applied[i] = self.motors[i].sample_controls(now, SIM_DT, &self.world.cars[i]);
        }

        self.world.step_fixed_parity_120hz(&self.applied);
        self.tick = self.tick.wrapping_add(1);
        self.steps_total += 1;
        self.drain_outcomes();

        if self.world.phase == MatchPhase::Playing && self.world.time_remaining <= 0.0 {
            let (b, o) = (self.world.blue_score, self.world.orange_score);
            self.log(SimEventKind::Goal, format!("full time {b}-{o}: new match"));
            self.reset_match();
        }
    }

    fn drain_outcomes(&mut self) {
        let outcomes = std::mem::take(&mut self.world.outcomes);
        let mut scored = false;
        for ev in outcomes {
            match ev {
                SimOutcomeEvent::Goal {
                    scoring_team,
                    scorer_id,
                    ..
                } => {
                    self.goals += 1;
                    scored = true;
                    let team = if scoring_team == Team::Blue { "blue" } else { "orange" };
                    let by = scorer_id.map_or_else(|| "own goal".to_string(), |id| self.car_label(id));
                    let (b, o) = (self.world.blue_score, self.world.orange_score);
                    self.log(SimEventKind::Goal, format!("goal {team} ({by})  {b}-{o}"));
                }
                SimOutcomeEvent::Demolition {
                    attacker_id,
                    victim_id,
                    ..
                } => {
                    let text = format!(
                        "{} demolished {}",
                        self.car_label(attacker_id),
                        self.car_label(victim_id)
                    );
                    self.log(SimEventKind::Demo, text);
                }
                SimOutcomeEvent::BallHit {
                    time,
                    car_id,
                    speed,
                    flip_reset,
                } => {
                    let last = self.last_touch_at.insert(car_id, time);
                    if last.is_some_and(|t| time - t < TOUCH_DEBOUNCE_S) {
                        continue;
                    }
                    *self.touches.entry(car_id).or_default() += 1;
                    let reset = if flip_reset { " (flip reset)" } else { "" };
                    let text = format!("{} touch {speed:.0} uu/s{reset}", self.car_label(car_id));
                    self.log(SimEventKind::Hit, text);
                }
                SimOutcomeEvent::BallBounce { speed, .. } => {
                    if speed >= BOUNCE_LOG_MIN_SPEED {
                        self.log(SimEventKind::Bounce, format!("bounce {speed:.0} uu/s"));
                    }
                }
                SimOutcomeEvent::BoostPickup { car_id, is_big, .. } => {
                    let size = if is_big { "big" } else { "small" };
                    let text = format!("{} took {size} pad", self.car_label(car_id));
                    self.log(SimEventKind::Boost, text);
                }
                SimOutcomeEvent::ZenoGuardTriggered { consecutive, .. } => {
                    self.log(SimEventKind::Guard, format!("zeno guard after {consecutive} contacts"));
                }
            }
        }
        // The sim keeps scoring while the ball sits in the net: restart play at once.
        if scored {
            self.kickoff();
        }
    }

    /// Writes the sandbox-owned parts of `snap` (the rest comes from trainer telemetry).
    pub fn fill_snapshot(&self, snap: &mut UiSnapshot, events_per_sec: f32) {
        snap.motor_profile = self.motor_profile;
        let a = &mut snap.arena;
        a.arena_idx = self.arena_idx;
        a.total_arenas = KICKOFF_VARIANTS;
        a.team_format = self.team_format;
        a.playback_speed = self.speed;
        a.blue_score = self.world.blue_score;
        a.orange_score = self.world.orange_score;
        a.clock_sec = self.world.time_remaining as f32;
        a.event_rate_hz = events_per_sec;
        a.scene = world_to_render_scene(&self.world);
        let minds = snap.population.minds.len();
        snap.mind.selected_mind = if minds == 0 { 0 } else { self.selected_mind.min(minds - 1) };
        snap.choice.active_trap = self.active_trap;
        if let Some(sha) = &self.checkpoint_sha256 {
            snap.system.checkpoint_sha256.clone_from(sha);
            snap.system.checkpoint_verified = true;
        }

        let mut blue = 0;
        let mut orange = 0;
        let cars = self
            .world
            .cars
            .iter()
            .map(|c| {
                let is_blue = c.team == Team::Blue;
                let n = if is_blue {
                    blue += 1;
                    blue
                } else {
                    orange += 1;
                    orange
                };
                CarTelemetry {
                    id: c.id,
                    blue: is_blue,
                    label: format!("{}{n}", if is_blue { "b" } else { "o" }),
                    speed: c.vel.length(),
                    boost: c.boost,
                    supersonic: c.is_supersonic,
                    on_ground: c.on_ground,
                    demolished: c.is_demolished,
                    touches: self.touches.get(&c.id).copied().unwrap_or(0),
                }
            })
            .collect();

        snap.sandbox = SandboxTelemetry {
            live: true,
            paused: self.paused,
            sim_time: self.world.time as f32,
            gravity_z: self.world.gravity_z,
            unlimited_boost: self.world.unlimited_boost,
            policy: self.policy,
            brain_available: self.brain.is_some(),
            active_checkpoint: self.active_checkpoint_label.clone(),
            active_checkpoint_stage: self.active_checkpoint_stage.clone(),
            active_checkpoint_events: self.active_checkpoint_events,
            auto_follow_latest: self.auto_follow_latest,
            ball_speed: self.world.ball.vel.length(),
            ball_height: self.world.ball.pos.z,
            cars,
            events: self.events.iter().cloned().collect(),
            total_events: self.next_seq,
            goals: self.goals,
            intents_applied: self.intents_applied,
        };
    }
}

fn controls_to_intent(c: CarControls) -> HybridActionIntent {
    HybridActionIntent {
        throttle: c.throttle,
        steer: c.steer,
        pitch: c.pitch,
        yaw: c.yaw,
        roll: c.roll,
        jump: c.jump,
        boost: c.boost,
        handbrake: c.handbrake,
        ..HybridActionIntent::default()
    }
}

fn build_motors(n: usize, mode: MotorProfileMode) -> Vec<MotorController> {
    (0..n)
        .map(|i| match mode {
            MotorProfileMode::Machine => MotorController::machine(),
            MotorProfileMode::Elite => {
                let mut m = MotorController::elite(0xE117_A070_u64 ^ ((i as u64 + 1) * 0x9E37_79B9));
                m.set_session_minutes(4.0);
                m
            }
        })
        .collect()
}

pub const fn cars_per_team(f: TeamFormat) -> usize {
    match f {
        TeamFormat::OneVOne => 1,
        TeamFormat::TwoVTwo => 2,
        TeamFormat::ThreeVThree => 3,
    }
}

/// Simple scripted controller: the car nearest the ball (per team) drives behind it
/// toward the opponent goal; teammates hold a support point between ball and own goal.
pub fn chase_controls(world: &EventSimWorld, i: usize) -> CarControls {
    let car = &world.cars[i];
    if car.is_demolished {
        return CarControls::default();
    }
    let ball = world.ball.pos;
    let attack = if car.team == Team::Blue { 1.0 } else { -1.0 };
    let dist_to_ball = |p: Vec3| (ball - p).length_xy();
    let my_d = dist_to_ball(car.pos);
    let chaser = !world.cars.iter().any(|o| {
        o.id != car.id
            && o.team == car.team
            && !o.is_demolished
            && (dist_to_ball(o.pos) < my_d || (dist_to_ball(o.pos) == my_d && o.id < car.id))
    });

    let target = if chaser {
        if my_d < 450.0 {
            ball
        } else {
            let goal = Vec3::new(0.0, 5120.0 * attack, 0.0);
            let to_goal = goal - ball;
            let len = to_goal.length_xy().max(1.0);
            Vec3::new(ball.x - to_goal.x / len * 160.0, ball.y - to_goal.y / len * 160.0, 0.0)
        }
    } else {
        let own = Vec3::new(0.0, -5120.0 * attack, 0.0);
        Vec3::new(ball.x * 0.45 + own.x * 0.55, ball.y * 0.45 + own.y * 0.55, 0.0)
    };

    let to = Vec3::new(target.x - car.pos.x, target.y - car.pos.y, 0.0);
    let dist = to.length_xy();
    let angle = to.dot(car.rot.left()).atan2(to.dot(car.rot.forward()));
    let speed = car.vel.length();
    let steer = (-angle * 2.5).clamp(-1.0, 1.0);
    let throttle = if !chaser && dist < 350.0 { 0.0 } else { 1.0 };
    CarControls {
        throttle,
        steer,
        boost: chaser && angle.abs() < 0.3 && car.on_ground && speed < 2150.0 && dist > 700.0,
        handbrake: angle.abs() > 1.8 && car.on_ground && speed > 500.0,
        jump: chaser && my_d < 260.0 && ball.z > 190.0 && ball.z < 420.0 && car.on_ground,
        ..CarControls::default()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run(sb: &mut Sandbox, secs: f64) {
        for _ in 0..(secs * 120.0) as usize {
            sb.step_once();
        }
    }

    #[test]
    fn chase_policy_reaches_the_ball() {
        let mut sb = Sandbox::new(None, None);
        run(&mut sb, 6.0);
        let touches: u32 = sb.touches.values().sum();
        assert!(touches > 0, "chase cars never touched the ball in 6 s");
        assert!(sb.events().any(|e| e.kind == SimEventKind::Hit));
    }

    #[test]
    fn steer_turns_toward_a_target_on_the_left() {
        let mut sb = Sandbox::new(None, None);
        sb.apply_intent(UiIntent::SetTeamFormat(TeamFormat::OneVOne));
        sb.apply_intent(UiIntent::SetMotorProfile(MotorProfileMode::Machine));
        let car = &sb.world.cars[0];
        let to = sb.world.ball.pos - car.pos;
        let angle0 = to.dot(car.rot.left()).atan2(to.dot(car.rot.forward())).abs();
        run(&mut sb, 0.5);
        let car = &sb.world.cars[0];
        let to = sb.world.ball.pos - car.pos;
        let angle1 = to.dot(car.rot.left()).atan2(to.dot(car.rot.forward())).abs();
        assert!(angle1 <= angle0 + 0.05, "heading error grew: {angle0} -> {angle1}");
    }

    #[test]
    fn goal_restarts_play_and_counts_once() {
        let mut sb = Sandbox::new(None, None);
        sb.apply_intent(UiIntent::SetControlPolicy(ControlPolicy::Idle));
        sb.apply_intent(UiIntent::LaunchBall(BallLaunch::ShotOrange));
        run(&mut sb, 4.0);
        assert_eq!(sb.world.blue_score, 1, "the shot should score exactly once");
        assert_eq!(sb.goals, 1);
        assert!(sb.world.ball.pos.y.abs() < 5120.0, "ball must be back in play");
        assert!(sb.events().any(|e| e.kind == SimEventKind::Goal));
    }

    #[test]
    fn outcomes_never_accumulate_and_log_is_bounded() {
        let mut sb = Sandbox::new(None, None);
        sb.apply_intent(UiIntent::SetUnlimitedBoost(true));
        for _ in 0..40 {
            sb.apply_intent(UiIntent::LaunchBall(BallLaunch::Random));
            run(&mut sb, 0.5);
            assert!(sb.world.outcomes.is_empty());
        }
        assert!(sb.events.len() <= EVENT_RING_CAP);
    }

    #[test]
    fn intents_drive_the_world() {
        let mut sb = Sandbox::new(None, None);
        sb.apply_intent(UiIntent::SetGravity(-100.0));
        assert_eq!(sb.world.gravity_z, -100.0);
        sb.apply_intent(UiIntent::SetGravity(-99_999.0));
        assert_eq!(sb.world.gravity_z, GRAVITY_RANGE.0);
        sb.apply_intent(UiIntent::SetTeamFormat(TeamFormat::ThreeVThree));
        assert_eq!(sb.world.cars.len(), 6);
        assert_eq!(sb.world.gravity_z, GRAVITY_RANGE.0, "rebuild keeps gravity");
        sb.apply_intent(UiIntent::SetPlaybackSpeed(100.0));
        assert_eq!(sb.speed, SPEED_RANGE.1);
        sb.apply_intent(UiIntent::SetControlPolicy(ControlPolicy::Brain));
        assert_eq!(sb.policy, ControlPolicy::Chase, "brain refused without checkpoint");
        assert_eq!(sb.intents_applied, 5);

        // Pause + step: exactly one physics step per StepSim.
        sb.apply_intent(UiIntent::SetSimPaused(true));
        let t0 = sb.world.time;
        assert_eq!(sb.advance(1.0), 0);
        sb.apply_intent(UiIntent::StepSim);
        sb.apply_intent(UiIntent::StepSim);
        assert_eq!(sb.advance(0.0), 2);
        assert!((sb.world.time - t0 - 2.0 * SIM_DT).abs() < 1e-9);

        // Speed scales real time; catch-up is capped.
        sb.apply_intent(UiIntent::SetSimPaused(false));
        sb.apply_intent(UiIntent::SetPlaybackSpeed(2.0));
        assert_eq!(sb.advance(0.05), 12);
        assert_eq!(sb.advance(10.0), MAX_STEPS_PER_TICK);

        sb.apply_intent(UiIntent::ResetMatch);
        assert_eq!((sb.world.blue_score, sb.world.orange_score), (0, 0));
        assert_eq!(sb.world.time_remaining, sb.world.match_length_secs);
    }

    #[test]
    fn snapshot_reflects_sandbox() {
        let mut sb = Sandbox::new(None, None);
        sb.apply_intent(UiIntent::SetUnlimitedBoost(true));
        run(&mut sb, 0.25);
        let mut snap = UiSnapshot::training();
        sb.fill_snapshot(&mut snap, 0.0);
        assert!(snap.sandbox.live);
        assert!(snap.sandbox.unlimited_boost);
        assert_eq!(snap.sandbox.cars.len(), 4);
        assert_eq!(snap.arena.scene.cars.len(), 4);
        assert_eq!(snap.sandbox.cars[0].label, "b1");
        assert_eq!(snap.sandbox.cars[2].label, "o1");
        assert_eq!(snap.sandbox.intents_applied, 1);
        assert!(snap.sandbox.events.iter().all(|e| e.text == e.text.to_lowercase()));
    }

    #[test]
    fn checkpoint_verify_hashes_the_real_file() {
        let dir = std::env::temp_dir().join(format!("thrive-sb-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("fake.ckpt");
        std::fs::write(&path, b"abc").unwrap();
        let mut sb = Sandbox::new(None, Some(path));
        sb.apply_intent(UiIntent::SaveAndVerifyCheckpoint);
        assert_eq!(
            sb.checkpoint_sha256.as_deref(),
            Some("ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad")
        );
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn hot_reload_activates_brain_and_keeps_previous_on_error() {
        struct MockBrain {
            info: LoadedCheckpointInfo,
            fail_next: bool,
            reloads: usize,
        }
        impl BrainPolicy for MockBrain {
            fn decide(&mut self, _: &EventSimWorld, _: &mut [CarControls]) -> anyhow::Result<()> {
                Ok(())
            }
            fn reset(&mut self) {}
            fn info(&self) -> Option<LoadedCheckpointInfo> {
                Some(self.info.clone())
            }
            fn reload(&mut self, p: &Path) -> anyhow::Result<LoadedCheckpointInfo> {
                if self.fail_next {
                    self.fail_next = false;
                    anyhow::bail!("simulated partial write");
                }
                self.reloads += 1;
                self.info = LoadedCheckpointInfo {
                    sha256: format!("sha_{}_{}", self.reloads, p.file_name().unwrap().to_string_lossy()),
                    stage: "S3".into(),
                    total_events: 160_500_000,
                };
                Ok(self.info.clone())
            }
        }

        // Starts with no brain (Chase), auto-upgrades to Brain when first checkpoint appears.
        let mut sb = Sandbox::new(None, None);
        assert_eq!(sb.policy, ControlPolicy::Chase);
        let first = PathBuf::from("checkpoints/runs/v3/i0040.thrv");
        sb.hot_reload_checkpoint(&first, "runs/v3/i0040.thrv".into(), "auto-loaded", false, |_| {
            Ok(Box::new(MockBrain {
                info: LoadedCheckpointInfo {
                    sha256: "aaaa1111bbbb2222".into(),
                    stage: "S3".into(),
                    total_events: 128_700_000,
                },
                fail_next: true,
                reloads: 0,
            }))
        })
        .unwrap();
        assert_eq!(sb.policy, ControlPolicy::Brain);
        assert_eq!(sb.active_checkpoint_label, "runs/v3/i0040.thrv");
        assert_eq!(sb.checkpoint_sha256.as_deref(), Some("aaaa1111bbbb2222"));

        // Transient error keeps the existing working brain & metadata untouched.
        let bad = PathBuf::from("checkpoints/runs/v3/i0080.thrv");
        assert!(
            sb.hot_reload_checkpoint(&bad, "runs/v3/i0080.thrv".into(), "auto-loaded", false, |_| {
                unreachable!("loader must not be called when brain is already alive")
            })
            .is_err()
        );
        assert!(sb.brain_available());
        assert_eq!(sb.policy, ControlPolicy::Brain);
        assert_eq!(sb.active_checkpoint_label, "runs/v3/i0040.thrv");
        assert_eq!(sb.checkpoint_sha256.as_deref(), Some("aaaa1111bbbb2222"));

        // Subsequent reload succeeds in-place without calling `loader`.
        let next = PathBuf::from("checkpoints/runs/v3/i0400.thrv");
        sb.hot_reload_checkpoint(&next, "runs/v3/i0400.thrv".into(), "auto-loaded", false, |_| {
            unreachable!("in-place reload reuses existing brain")
        })
        .unwrap();
        let mut snap = UiSnapshot::training();
        sb.fill_snapshot(&mut snap, 0.0);
        assert_eq!(snap.sandbox.active_checkpoint, "runs/v3/i0400.thrv");
        assert_eq!(snap.sandbox.active_checkpoint_events, 160_500_000);
        assert_eq!(snap.sandbox.active_checkpoint_stage, "s3");
        assert!(snap.sandbox.auto_follow_latest);
        assert!(snap.system.checkpoint_verified);
        assert_eq!(snap.system.checkpoint_sha256, "sha_1_i0400.thrv");
    }

    #[test]
    fn elite_sandbox_runs_at_15hz_and_hits_dodge_deadzone_within_one_step() {
        struct DodgeBrain {
            calls: usize,
        }
        impl BrainPolicy for DodgeBrain {
            fn decide(&mut self, _: &EventSimWorld, _: &mut [CarControls]) -> anyhow::Result<()> {
                unreachable!("decide_with_context should be invoked")
            }
            fn decide_with_context(
                &mut self,
                _: &EventSimWorld,
                _: MotorProfileMode,
                splines: &[[f32; 11]],
                out: &mut [HybridActionIntent],
            ) -> anyhow::Result<()> {
                assert_eq!(splines.len(), out.len());
                self.calls += 1;
                let intent = match self.calls {
                    1 => HybridActionIntent { jump: true, ..Default::default() },
                    2 => HybridActionIntent { jump: false, pitch: 1.0, ..Default::default() },
                    _ => HybridActionIntent { jump: true, pitch: 1.0, ..Default::default() },
                };
                out[0] = intent;
                Ok(())
            }
            fn reset(&mut self) {}
        }

        assert_eq!(BRAIN_DECISION_STRIDE, 8, "sandbox must match 15 Hz training cadence");
        let mut sb = Sandbox::new(Some(Box::new(DodgeBrain { calls: 0 })), None);
        assert_eq!(sb.motor_profile, MotorProfileMode::Elite);
        // Run 32 physics ticks (4 decisions at 15 Hz = 267 ms): car must jump and execute a real dodge.
        for _ in 0..32 {
            sb.step_once();
        }
        assert!(
            sb.world.cars[0].has_flipped,
            "elite sandbox failed to execute forward dodge (has_double_jumped={}, pitch={:.3})",
            sb.world.cars[0].has_double_jumped,
            sb.applied[0].pitch
        );
    }
}
