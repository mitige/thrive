//! Subprocess job runner for the unified UI (option B: ZERO changes to the trainers).
//!
//! Spawns the `thrive` binary with the chosen subcommand + flags, one GPU job at a
//! time (queue + cancel via child kill), captures stdout/stderr lines into the event
//! ring, parses progress lines, mtime-polls `results/live_telemetry.json` (the same
//! [`TelemetryFile`] pattern as `cmd::ui`), and gates every start on free VRAM vs the
//! KS-2 hard cap. The pure decision core ([`Board`], [`plan_start`](Board::plan_start),
//! [`request_for`]) is unit-tested without processes; the threaded [`JobRunner`] is the
//! only place touching processes / the filesystem / `nvidia-smi`.

use crate::cmd::ui::{GpuStats, TelemetryFile, query_nvidia_smi};
use parking_lot::Mutex;
use std::collections::{BTreeMap, VecDeque};
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};
use thrive_ui::{
    CheckpointEntry, GateReport, JobKind, JobPhase, JobRecord, SimEventKind, UiIntent, UiSnapshot,
};

/// KS-2 hard cap (matches `thrive_cuda::VRAM_HARD_CAP_BYTES`).
pub const KS2_CAP_MIB: u32 = 10_752;
/// Runner loop period.
const RUNNER_TICK: Duration = Duration::from_millis(50);
/// Finished jobs kept for the eval panel history.
const HISTORY_CAP: usize = 24;
/// Pending jobs waiting for the single GPU slot.
const QUEUE_CAP: usize = 8;
/// Longest stdout/stderr line kept as one event.
const LINE_CHARS_CAP: usize = 160;
/// Pending event lines buffered for the host (drained every host tick).
const LINE_BUFFER_CAP: usize = 512;
/// Checkpoints listed by the train / eval panels (newest first).
const CHECKPOINT_LIST_CAP: usize = 32;
/// Research files listed by the research panel.
const RESEARCH_FILE_CAP: usize = 200;

/// Conservative per-job VRAM estimate used by the KS-2 start gate (MiB).
pub(crate) fn vram_estimate_mib(kind: JobKind) -> u32 {
    match kind {
        JobKind::GpuS0 | JobKind::GpuTrain | JobKind::TrainCampaign => 7_000,
        JobKind::CalibrateCorpus => 4_000,
        JobKind::Bringup => 1_000,
        JobKind::G0Audit | JobKind::EvalT3T4 | JobKind::VerifyG1 => 2_500,
        JobKind::Graduate => 4_500,
        JobKind::Play => 800,
    }
}

// =========================================================================
// Pure decision core (no processes, no filesystem: unit-testable)
// =========================================================================

/// One queued job with the options captured at request time.
#[derive(Clone, Debug)]
pub(crate) struct QueuedJob {
    pub kind: JobKind,
    pub options: BTreeMap<String, String>,
}

/// Outcome of planning a start: spawn now, queue behind the running job, or refuse.
#[derive(Clone, Debug, PartialEq)]
pub(crate) enum StartPlan {
    Spawn { kind: JobKind, argv: Vec<String> },
    Queued { kind: JobKind },
    Refused { reason: String },
}

/// Pure job lifecycle state machine surfaced in `JobsTelemetry`.
pub(crate) struct Board {
    pub phase: JobPhase,
    pub kind: JobKind,
    pub pid: u32,
    pub step: u64,
    pub total: u64,
    pub loss: f32,
    pub note: String,
    pub queue: VecDeque<QueuedJob>,
    pub checkpoint: Option<String>,
    /// Newest first.
    pub history: VecDeque<JobRecord>,
}

impl Default for Board {
    fn default() -> Self {
        Self {
            phase: JobPhase::Idle,
            kind: JobKind::default(),
            pid: 0,
            step: 0,
            total: 0,
            loss: 0.0,
            note: String::new(),
            queue: VecDeque::new(),
            checkpoint: None,
            history: VecDeque::new(),
        }
    }
}

impl Board {
    /// Plans a start: resolves required paths, enforces one GPU job at a time, and
    /// refuses under KS-2 VRAM pressure (`vram_free_mib = None` = no readout, gate
    /// skipped with a warning logged by the runner).
    pub fn plan_start(
        &mut self,
        kind: JobKind,
        options: &BTreeMap<String, String>,
        vram_free_mib: Option<u32>,
    ) -> StartPlan {
        let mut opts = options.clone();
        if kind == JobKind::GpuTrain {
            let resume = opts
                .get("resume")
                .filter(|v| !v.is_empty())
                .cloned()
                .or_else(|| self.checkpoint.clone());
            match resume {
                Some(r) => {
                    opts.insert("resume".into(), r);
                }
                None => {
                    return StartPlan::Refused {
                        reason: "gpu-train needs --resume: select a checkpoint first".into(),
                    };
                }
            }
            let stage = opts.get("stage").cloned().unwrap_or_else(|| "S1".into());
            opts.entry("out_ckpt".into())
                .or_insert_with(|| format!("checkpoints/ui_{}.thrv", stage.to_lowercase()));
        }
        if kind.needs_checkpoint() {
            let ck = opts
                .get("checkpoint")
                .filter(|v| !v.is_empty())
                .cloned()
                .or_else(|| self.checkpoint.clone());
            match ck {
                Some(c) => {
                    opts.insert("checkpoint".into(), c);
                }
                None => {
                    return StartPlan::Refused {
                        reason: format!("{} needs --checkpoint: select a checkpoint first", kind.label()),
                    };
                }
            }
        }
        if self.phase == JobPhase::Running {
            if self.queue.len() >= QUEUE_CAP {
                return StartPlan::Refused { reason: "job queue full (8 waiting)".into() };
            }
            self.queue.push_back(QueuedJob { kind, options: opts });
            return StartPlan::Queued { kind };
        }
        if let Some(free) = vram_free_mib {
            let need = vram_estimate_mib(kind);
            if free < need {
                return StartPlan::Refused {
                    reason: format!(
                        "ks-2 vram gate: {free} mib free < {need} mib needed by {} (cap {KS2_CAP_MIB} mib)",
                        kind.label()
                    ),
                };
            }
        }
        StartPlan::Spawn { kind, argv: kind.argv(&opts) }
    }

    /// Records a finished job and returns the next queued job to auto-start (if any).
    pub fn finish(&mut self, outcome: JobPhase, note: String) -> Option<QueuedJob> {
        self.history.push_front(JobRecord {
            kind: self.kind,
            outcome,
            note: note.clone(),
            unix_secs: SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map(|d| d.as_secs())
                .unwrap_or(0),
        });
        while self.history.len() > HISTORY_CAP {
            self.history.pop_back();
        }
        self.phase = outcome;
        self.pid = 0;
        self.note = note;
        self.queue.pop_front()
    }

    pub fn progress(&mut self, step: u64, total: u64, loss: Option<f32>, note: String) {
        self.step = step;
        self.total = total;
        if let Some(l) = loss {
            self.loss = l;
        }
        self.note = note;
    }
}

/// One backend command extracted from a UI intent (pure mapping).
#[derive(Clone, Debug, PartialEq)]
pub(crate) enum JobRequest {
    Start { kind: JobKind, options: BTreeMap<String, String> },
    /// Start the *currently selected* job, resolved when the request is processed
    /// (so a `SelectJob` queued just before `StartJob` always wins).
    StartSelected { options: BTreeMap<String, String> },
    Cancel,
    CancelPlay,
    SelectCheckpoint(String),
    Select(JobKind),
}

/// Minimal `gpu-train` invocation that runs one dusk consolidation pass
/// (`--iterations 1 --dusk-every 1`); zero trainer changes.
pub(crate) fn dusk_options(
    base: &BTreeMap<String, String>,
    checkpoint: Option<&str>,
) -> BTreeMap<String, String> {
    let mut o = base.clone();
    o.insert("iterations".into(), "1".into());
    o.insert("dusk_every".into(), "1".into());
    o.insert("out_ckpt".into(), "checkpoints/ui_dusk.thrv".into());
    if let Some(ck) = checkpoint {
        o.entry("resume".into()).or_insert_with(|| ck.to_owned());
    }
    o
}

/// Maps a UI intent to the job-runner command it drives (the coverage bridge between
/// the unified UI and the CLI surface). `None` for intents the sandbox owns.
pub(crate) fn request_for(
    intent: &UiIntent,
    options: &BTreeMap<String, String>,
    checkpoint: Option<&str>,
) -> Option<JobRequest> {
    match intent {
        UiIntent::SelectJob(kind) => Some(JobRequest::Select(*kind)),
        UiIntent::StartJob => Some(JobRequest::StartSelected { options: options.clone() }),
        UiIntent::StopJob => Some(JobRequest::Cancel),
        UiIntent::RunEval(suite) => {
            Some(JobRequest::Start { kind: suite.job_kind(), options: options.clone() })
        }
        UiIntent::RunDusk | UiIntent::TriggerDusk => Some(JobRequest::Start {
            kind: JobKind::GpuTrain,
            options: dusk_options(options, checkpoint),
        }),
        UiIntent::RunEscapeTests => {
            Some(JobRequest::Start { kind: JobKind::G0Audit, options: options.clone() })
        }
        UiIntent::SelectCheckpoint(path) => Some(JobRequest::SelectCheckpoint(path.clone())),
        UiIntent::SetTraining(on) => Some(if *on {
            JobRequest::StartSelected { options: options.clone() }
        } else {
            JobRequest::Cancel
        }),
        UiIntent::SetRlBotBridge(on) => Some(if *on {
            let mut opts = options.clone();
            opts.insert("mode".into(), "rlbot".into());
            JobRequest::Start { kind: JobKind::Play, options: opts }
        } else {
            JobRequest::CancelPlay
        }),
        UiIntent::SelectPlantedTrap(trap) => {
            if *trap == thrive_ui::PlantedTrap::None {
                None
            } else {
                // Trap chips arm the planted-trap eval job (LIVE, was display-only).
                Some(JobRequest::Start { kind: JobKind::EvalT3T4, options: options.clone() })
            }
        }
        _ => None,
    }
}

/// Progress parsed from one trainer stdout line (`iter 12/40`, `chunk 3/44`, `loss=…`).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct Progress {
    pub step: Option<(u64, u64)>,
    pub loss: Option<f32>,
}

pub(crate) fn parse_progress(line: &str) -> Progress {
    let mut p = Progress::default();
    let toks: Vec<&str> = line.split_whitespace().collect();
    for (i, tok) in toks.iter().enumerate() {
        let key = tok.trim_start_matches('[').to_lowercase();
        if matches!(
            key.as_str(),
            "iter" | "iteration" | "chunk" | "step" | "round" | "game" | "games"
        ) && let Some(next) = toks.get(i + 1)
            && let Some((a, b)) = next.split_once('/')
            && let (Ok(a), Ok(b)) = (a.parse::<u64>(), b.parse::<u64>())
        {
            p.step = Some((a, b));
        }
        for prefix in ["ppo_loss=", "wl_loss=", "loss=", "loss:"] {
            if let Some(rest) = tok.strip_prefix(prefix)
                && let Ok(v) = rest.parse::<f32>()
            {
                p.loss = Some(v);
            }
        }
    }
    p
}

// =========================================================================
// Read-only host scans (checkpoints / research tree / gate badges)
// =========================================================================

/// Newest-first `.thrv` checkpoint list for the train / eval panels (walks subdirectories such as `runs/*`).
pub(crate) fn scan_checkpoints(dir: &Path) -> Vec<CheckpointEntry> {
    fn walk(root: &Path, cur: &Path, depth: usize, out: &mut Vec<(SystemTime, CheckpointEntry)>) {
        if depth > 4 {
            return;
        }
        let Ok(rd) = std::fs::read_dir(cur) else {
            return;
        };
        for entry in rd.flatten() {
            let path = entry.path();
            let Ok(meta) = entry.metadata() else { continue };
            if meta.is_dir() {
                walk(root, &path, depth + 1, out);
                continue;
            }
            if !meta.is_file() || path.extension().and_then(|e| e.to_str()) != Some("thrv") {
                continue;
            }
            let mtime = meta.modified().unwrap_or(UNIX_EPOCH);
            let name = path
                .strip_prefix(root)
                .unwrap_or(&path)
                .display()
                .to_string();
            out.push((
                mtime,
                CheckpointEntry {
                    name,
                    path: path.display().to_string(),
                    bytes: meta.len(),
                },
            ));
        }
    }
    let mut found: Vec<(SystemTime, CheckpointEntry)> = Vec::new();
    walk(dir, dir, 0, &mut found);
    found.sort_by(|a, b| b.0.cmp(&a.0));
    found.truncate(CHECKPOINT_LIST_CAP);
    found.into_iter().map(|(_, e)| e).collect()
}

/// Read-only research tree: `literature/`, `research/`, `spec/` (md/bib/txt, depth <= 3)
/// plus top-level `results/*.md` gate reports. Relative paths, sorted.
pub(crate) fn scan_research_files(root: &Path, results: &Path) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    fn walk(dir: &Path, rel: &str, depth: usize, out: &mut Vec<String>) {
        if depth > 3 {
            return;
        }
        let Ok(rd) = std::fs::read_dir(dir) else { return };
        for entry in rd.flatten() {
            let path = entry.path();
            let name = entry.file_name().to_string_lossy().into_owned();
            let rel_path = if rel.is_empty() { name.clone() } else { format!("{rel}/{name}") };
            if path.is_dir() {
                walk(&path, &rel_path, depth + 1, out);
            } else if matches!(
                path.extension().and_then(|e| e.to_str()),
                Some("md" | "bib" | "txt")
            ) {
                out.push(rel_path);
            }
        }
    }
    for top in ["literature", "research", "spec"] {
        walk(&root.join(top), top, 1, &mut out);
    }
    if let Ok(rd) = std::fs::read_dir(results) {
        let results_rel = results.display().to_string();
        for entry in rd.flatten() {
            let path = entry.path();
            if path.is_file() && path.extension().and_then(|e| e.to_str()) == Some("md") {
                let name = entry.file_name().to_string_lossy().into_owned();
                out.push(format!("{results_rel}/{name}"));
            }
        }
    }
    out.sort();
    out.truncate(RESEARCH_FILE_CAP);
    out
}

/// Gate badges parsed from the status line of `results/G*.md` / `R*.md` reports.
pub(crate) fn scan_gate_reports(results: &Path) -> Vec<GateReport> {
    let mut out: Vec<GateReport> = Vec::new();
    let Ok(rd) = std::fs::read_dir(results) else {
        return out;
    };
    let mut names: Vec<String> = rd
        .flatten()
        .filter_map(|e| {
            let name = e.file_name().to_string_lossy().into_owned();
            let stem = name.strip_suffix(".md")?;
            if stem.starts_with('G') || stem.starts_with('R') || stem == "campaign_summary" {
                Some(name)
            } else {
                None
            }
        })
        .collect();
    names.sort();
    for name in names {
        let Ok(text) = std::fs::read_to_string(results.join(&name)) else { continue };
        let head: String = text.chars().take(8192).collect();
        let status_line = head
            .lines()
            .find(|l| l.to_lowercase().contains("status"))
            .unwrap_or("");
        let lower = status_line.to_lowercase();
        let verdict = if lower.contains("fail") {
            "fail"
        } else if lower.contains("pass") {
            "pass"
        } else {
            "pending"
        };
        let detail: String = status_line.trim().chars().take(80).collect();
        out.push(GateReport {
            name: name.trim_end_matches(".md").to_lowercase(),
            verdict: verdict.into(),
            detail: detail.to_lowercase(),
        });
        if out.len() >= 16 {
            break;
        }
    }
    out
}

// =========================================================================
// Threaded runner (the only process / GPU contact)
// =========================================================================

struct RunningJob {
    kind: JobKind,
    child: Child,
    started: Instant,
}

struct Shared {
    board: Board,
    selected: JobKind,
    requests: VecDeque<JobRequest>,
    lines: VecDeque<(SimEventKind, String)>,
    running: Option<RunningJob>,
    telemetry: TelemetryFile,
    play_addr: Option<String>,
    shutdown: bool,
}

impl Shared {
    fn log(&mut self, kind: SimEventKind, text: impl Into<String>) {
        if self.lines.len() >= LINE_BUFFER_CAP {
            self.lines.pop_front();
        }
        let text: String = text.into().chars().take(LINE_CHARS_CAP).collect();
        self.lines.push_back((kind, text));
    }
}

/// VRAM probe seam: the live host uses `nvidia-smi`; tests inject a fixed readout.
pub type VramProbe = fn() -> Option<GpuStats>;

/// One-GPU-at-a-time subprocess job runner shared by the sandbox host thread.
pub struct JobRunner {
    shared: Arc<Mutex<Shared>>,
    options: Arc<Mutex<BTreeMap<String, String>>>,
}

/// Resolves the binary to spawn: `$THRIVE_JOB_BIN`, else the running executable
/// (`thrive ui` re-spawns itself), else `target/release/thrive`, else `thrive` on PATH.
fn job_binary() -> PathBuf {
    if let Ok(p) = std::env::var("THRIVE_JOB_BIN") {
        return PathBuf::from(p);
    }
    if let Ok(exe) = std::env::current_exe() {
        return exe;
    }
    let rel = PathBuf::from("target/release/thrive");
    if rel.exists() {
        return rel;
    }
    PathBuf::from("thrive")
}

impl JobRunner {
    /// Spawns the runner thread. `telemetry_path` is mtime-polling for progress parity
    /// with externally running trainers; `options` is the shared shell-local edit map.
    pub fn new(
        telemetry_path: PathBuf,
        options: Arc<Mutex<BTreeMap<String, String>>>,
    ) -> Arc<Self> {
        Self::new_with(telemetry_path, options, job_binary(), query_nvidia_smi)
    }

    /// Explicit binary + VRAM probe (test seam; the live host uses [`JobRunner::new`]).
    pub fn new_with(
        telemetry_path: PathBuf,
        options: Arc<Mutex<BTreeMap<String, String>>>,
        binary: PathBuf,
        vram_probe: VramProbe,
    ) -> Arc<Self> {
        let shared = Arc::new(Mutex::new(Shared {
            board: Board::default(),
            selected: JobKind::default(),
            requests: VecDeque::new(),
            lines: VecDeque::new(),
            running: None,
            telemetry: TelemetryFile {
                path: telemetry_path,
                mtime: None,
                latest: None,
            },
            play_addr: None,
            shutdown: false,
        }));
        let runner = Arc::new(Self { shared: Arc::clone(&shared), options });
        let bg = Arc::clone(&shared);
        std::thread::Builder::new()
            .name("thrive-ui-jobs".into())
            .spawn(move || runner_loop(bg, binary, vram_probe))
            .ok();
        runner
    }

    /// Routes one UI intent into the runner (pure mapping via [`request_for`]).
    pub fn apply_intent(&self, intent: &UiIntent) {
        let mut sh = self.shared.lock();
        let opts = self.options.lock().clone();
        if let Some(req) = request_for(intent, &opts, sh.board.checkpoint.as_deref()) {
            sh.requests.push_back(req);
        }
    }

    /// Drains captured stdout/stderr + lifecycle lines into the host event ring.
    pub fn drain_lines(&self) -> Vec<(SimEventKind, String)> {
        let mut sh = self.shared.lock();
        sh.lines.drain(..).collect()
    }

    /// Writes the runner-owned parts of the snapshot (checkpoints / gates are filled
    /// by the host's read-only scans).
    pub fn fill_jobs(&self, snap: &mut UiSnapshot) {
        let sh = self.shared.lock();
        let b = &sh.board;
        snap.jobs.live = true;
        snap.jobs.phase = b.phase;
        snap.jobs.kind = b.kind;
        snap.jobs.pid = b.pid;
        snap.jobs.step = b.step;
        snap.jobs.total = b.total;
        snap.jobs.loss = b.loss;
        snap.jobs.note = b.note.clone();
        snap.jobs.queued = b.queue.iter().map(|q| q.kind).collect();
        snap.jobs.history = b.history.iter().cloned().collect();
    }

    pub fn training_active(&self) -> bool {
        let sh = self.shared.lock();
        sh.running.as_ref().is_some_and(|r| r.kind.is_training())
    }

    pub fn play_running(&self) -> bool {
        let sh = self.shared.lock();
        sh.running.as_ref().is_some_and(|r| r.kind == JobKind::Play)
    }

    pub fn play_addr(&self) -> Option<String> {
        self.shared.lock().play_addr.clone()
    }

    /// Kills any running child and stops the runner thread (UI window closed).
    pub fn shutdown(&self) {
        let mut sh = self.shared.lock();
        sh.shutdown = true;
        if let Some(mut rj) = sh.running.take() {
            let _ = rj.child.kill();
            let _ = rj.child.wait();
        }
    }
}

fn spawn_reader(pipe: impl std::io::Read + Send + 'static, shared: Arc<Mutex<Shared>>, stderr: bool) {
    std::thread::Builder::new()
        .name(if stderr { "thrive-job-err".into() } else { "thrive-job-out".into() })
        .spawn(move || {
            let reader = BufReader::new(pipe);
            for line in reader.lines() {
                let Ok(line) = line else { break };
                let line = line.trim_end();
                if line.is_empty() {
                    continue;
                }
                let mut sh = shared.lock();
                let prog = parse_progress(line);
                if sh.running.is_some() {
                    if let Some((step, total)) = prog.step {
                        let note: String = line.chars().take(120).collect();
                        sh.board.progress(step, total, prog.loss, note);
                    } else if let Some(loss) = prog.loss {
                        sh.board.loss = loss;
                    }
                }
                let text = if stderr { format!("stderr: {line}") } else { line.to_owned() };
                sh.log(SimEventKind::Control, text);
            }
        })
        .ok();
}

fn kill_running(sh: &mut Shared, reason: &str) {
    if let Some(mut rj) = sh.running.take() {
        let _ = rj.child.kill();
        let _ = rj.child.wait();
        let kind = rj.kind;
        sh.play_addr = None;
        let next = sh.board.finish(JobPhase::Cancelled, reason.to_owned());
        sh.log(SimEventKind::Control, format!("job cancelled: {} ({reason})", kind.label()));
        if let Some(q) = next {
            sh.requests.push_front(JobRequest::Start { kind: q.kind, options: q.options });
        }
    }
}

fn runner_loop(shared: Arc<Mutex<Shared>>, binary: PathBuf, vram_probe: VramProbe) {
    loop {
        {
            let mut sh = shared.lock();
            if sh.shutdown {
                break;
            }

            // 1. Drain intent requests.
            while let Some(req) = sh.requests.pop_front() {
                // Resolve the selected kind at processing time: a SelectJob queued
                // just before StartJob must win.
                let req = match req {
                    JobRequest::StartSelected { options } => {
                        JobRequest::Start { kind: sh.selected, options }
                    }
                    other => other,
                };
                match req {
                    JobRequest::StartSelected { .. } => {
                        unreachable!("StartSelected is resolved to Start before dispatch")
                    }
                    JobRequest::Select(kind) => {
                        sh.selected = kind;
                        sh.log(SimEventKind::Control, format!("job selected: {}", kind.label()));
                    }
                    JobRequest::SelectCheckpoint(path) => {
                        sh.board.checkpoint = Some(path.clone());
                        sh.log(SimEventKind::Control, format!("checkpoint selected: {path}"));
                    }
                    JobRequest::Cancel => {
                        if sh.running.is_some() {
                            kill_running(&mut sh, "stop requested by ui");
                        } else {
                            sh.board.queue.clear();
                            sh.log(SimEventKind::Control, "stop: nothing running (queue cleared)");
                        }
                    }
                    JobRequest::CancelPlay => {
                        if sh.running.as_ref().is_some_and(|r| r.kind == JobKind::Play) {
                            kill_running(&mut sh, "bridge disconnect requested by ui");
                        } else {
                            sh.log(SimEventKind::Control, "bridge: no play job running");
                        }
                    }
                    JobRequest::Start { kind, options } => {
                        let stats = vram_probe();
                        let free = stats.as_ref().map(|g| {
                            g.vram_total_mib.saturating_sub(g.vram_used_mib).min(KS2_CAP_MIB.saturating_sub(g.vram_used_mib))
                        });
                        if stats.is_none() {
                            sh.log(
                                SimEventKind::Guard,
                                "vram readout unavailable: starting without the ks-2 gate",
                            );
                        }
                        match sh.board.plan_start(kind, &options, free) {
                            StartPlan::Spawn { kind, argv } => {
                                let mut cmd = Command::new(&binary);
                                cmd.args(&argv)
                                    .stdin(Stdio::null())
                                    .stdout(Stdio::piped())
                                    .stderr(Stdio::piped());
                                match cmd.spawn() {
                                    Ok(mut child) => {
                                        let pid = child.id();
                                        if let Some(out) = child.stdout.take() {
                                            spawn_reader(out, Arc::clone(&shared), false);
                                        }
                                        if let Some(err) = child.stderr.take() {
                                            spawn_reader(err, Arc::clone(&shared), true);
                                        }
                                        if kind == JobKind::Play {
                                            sh.play_addr = argv
                                                .iter()
                                                .position(|a| a == "--addr")
                                                .and_then(|i| argv.get(i + 1))
                                                .cloned()
                                                .or_else(|| Some("127.0.0.1:23234".into()));
                                        }
                                        sh.running = Some(RunningJob { kind, child, started: Instant::now() });
                                        sh.board.phase = JobPhase::Running;
                                        sh.board.kind = kind;
                                        sh.board.pid = pid;
                                        sh.board.step = 0;
                                        sh.board.total = 0;
                                        sh.board.loss = 0.0;
                                        sh.board.note = "starting".into();
                                        sh.log(
                                            SimEventKind::Control,
                                            format!("job started: {} (pid {pid})", kind.label()),
                                        );
                                        sh.log(SimEventKind::Control, format!("argv: {}", argv.join(" ")));
                                    }
                                    Err(err) => {
                                        let note = format!("spawn failed: {err}");
                                        sh.board.phase = JobPhase::Failed;
                                        sh.board.kind = kind;
                                        sh.board.note = note.clone();
                                        sh.board.history.push_front(JobRecord {
                                            kind,
                                            outcome: JobPhase::Failed,
                                            note,
                                            unix_secs: SystemTime::now()
                                                .duration_since(UNIX_EPOCH)
                                                .map(|d| d.as_secs())
                                                .unwrap_or(0),
                                        });
                                        sh.log(SimEventKind::Guard, format!("job spawn failed: {err}"));
                                    }
                                }
                            }
                            StartPlan::Queued { kind } => {
                                sh.log(
                                    SimEventKind::Control,
                                    format!("job queued: {} (one gpu job at a time)", kind.label()),
                                );
                            }
                            StartPlan::Refused { reason } => {
                                sh.board.note = reason.clone();
                                sh.log(SimEventKind::Guard, format!("job refused: {reason}"));
                            }
                        }
                    }
                }
            }

            // 2. Reap the running child.
            if let Some(rj) = &mut sh.running {
                match rj.child.try_wait() {
                    Ok(Some(status)) => {
                        let kind = rj.kind;
                        let elapsed = rj.started.elapsed().as_secs();
                        let (outcome, note) = if status.success() {
                            (JobPhase::Done, format!("{} finished in {elapsed}s", kind.label()))
                        } else {
                            (JobPhase::Failed, format!("{} exited with {status} after {elapsed}s", kind.label()))
                        };
                        sh.running = None;
                        sh.play_addr = None;
                        let next = sh.board.finish(outcome, note.clone());
                        sh.log(SimEventKind::Control, note);
                        if let Some(q) = next {
                            sh.requests.push_front(JobRequest::Start { kind: q.kind, options: q.options });
                        }
                    }
                    Ok(None) => {}
                    Err(err) => {
                        let kind = rj.kind;
                        sh.running = None;
                        sh.play_addr = None;
                        let note = format!("{} wait failed: {err}", kind.label());
                        let next = sh.board.finish(JobPhase::Failed, note.clone());
                        sh.log(SimEventKind::Guard, note);
                        if let Some(q) = next {
                            sh.requests.push_front(JobRequest::Start { kind: q.kind, options: q.options });
                        }
                    }
                }
            }

            // 3. mtime-poll the trainer telemetry file (progress parity with external runs).
            if sh.telemetry.refresh()
                && sh.running.is_some()
                && let Some(snap) = sh.telemetry.latest.as_ref()
            {
                sh.board.note = format!(
                    "telemetry: stage {}  ev/s {:.0}",
                    snap.system.stage, snap.system.events_per_sec
                );
            }
        }
        std::thread::sleep(RUNNER_TICK);
    }
}

// =========================================================================
// Tests (GPU-free: pure core + a real harmless subprocess via the test seam)
// =========================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use thrive_ui::{EvalSuite, PlantedTrap};

    fn opts(pairs: &[(&str, &str)]) -> BTreeMap<String, String> {
        pairs.iter().map(|(k, v)| ((*k).to_owned(), (*v).to_owned())).collect()
    }

    #[test]
    fn plan_start_queues_behind_a_running_job_and_autostarts_after_finish() {
        let mut b = Board::default();
        b.phase = JobPhase::Running;
        b.kind = JobKind::GpuTrain;
        let plan = b.plan_start(JobKind::EvalT3T4, &opts(&[("checkpoint", "checkpoints/a.thrv")]), Some(8000));
        assert_eq!(plan, StartPlan::Queued { kind: JobKind::EvalT3T4 });
        assert_eq!(b.queue.len(), 1);
        let next = b.finish(JobPhase::Done, "done".into()).expect("queued job");
        assert_eq!(next.kind, JobKind::EvalT3T4);
        assert_eq!(b.history.len(), 1);
        assert_eq!(b.history[0].outcome, JobPhase::Done);
    }

    #[test]
    fn plan_start_refuses_under_ks2_vram_pressure() {
        let mut b = Board::default();
        let plan = b.plan_start(JobKind::TrainCampaign, &opts(&[]), Some(3000));
        match plan {
            StartPlan::Refused { reason } => assert!(reason.contains("ks-2"), "{reason}"),
            other => panic!("expected refusal, got {other:?}"),
        }
        // Enough free VRAM: spawns with the exact subcommand.
        let plan = b.plan_start(JobKind::TrainCampaign, &opts(&[]), Some(9000));
        assert_eq!(plan, StartPlan::Spawn { kind: JobKind::TrainCampaign, argv: vec!["train-campaign".into()] });
        // No readout: gate skipped (the runner logs a warning).
        assert!(matches!(b.plan_start(JobKind::Bringup, &opts(&[]), None), StartPlan::Spawn { .. }));
    }

    #[test]
    fn plan_start_refuses_missing_required_paths() {
        let mut b = Board::default();
        assert!(matches!(
            b.plan_start(JobKind::GpuTrain, &opts(&[]), Some(9000)),
            StartPlan::Refused { .. }
        ));
        assert!(matches!(
            b.plan_start(JobKind::EvalT3T4, &opts(&[]), Some(9000)),
            StartPlan::Refused { .. }
        ));
        // The selected checkpoint satisfies both.
        b.checkpoint = Some("checkpoints/stage_s1_g1.thrv".into());
        match b.plan_start(JobKind::GpuTrain, &opts(&[]), Some(9000)) {
            StartPlan::Spawn { argv, .. } => {
                assert!(argv.windows(2).any(|w| w == ["--resume", "checkpoints/stage_s1_g1.thrv"]), "{argv:?}");
                assert!(argv.windows(2).any(|w| w[0] == "--out-ckpt"), "{argv:?}");
            }
            other => panic!("expected spawn, got {other:?}"),
        }
        match b.plan_start(JobKind::Play, &opts(&[]), Some(9000)) {
            StartPlan::Spawn { argv, .. } => {
                assert!(argv.windows(2).any(|w| w == ["--checkpoint", "checkpoints/stage_s1_g1.thrv"]), "{argv:?}");
            }
            other => panic!("expected spawn, got {other:?}"),
        }
    }

    /// Intent -> job-start coverage with a fake spawner: every LIVE control maps to the
    /// exact CLI argv the runner would spawn (no processes touched).
    #[test]
    fn intents_map_to_job_starts_with_exact_argv() {
        struct FakeSpawner {
            spawned: Vec<Vec<String>>,
        }
        let mut fake = FakeSpawner { spawned: Vec::new() };
        let mut board = Board::default();
        board.checkpoint = Some("checkpoints/stage_s1_g1.thrv".into());
        let options = opts(&[("seeds", "7")]);
        let drive = |intent: UiIntent, board: &mut Board, fake: &mut FakeSpawner| {
            let req = request_for(&intent, &options, board.checkpoint.as_deref())
                .expect("intent drives a job");
            let req = match req {
                JobRequest::StartSelected { options } => {
                    JobRequest::Start { kind: JobKind::TrainCampaign, options }
                }
                other => other,
            };
            match req {
                JobRequest::Start { kind, options } => {
                    match board.plan_start(kind, &options, Some(9000)) {
                        StartPlan::Spawn { argv, .. } => fake.spawned.push(argv),
                        other => panic!("expected spawn for {intent:?}, got {other:?}"),
                    }
                    board.phase = JobPhase::Idle; // fake spawner: job "finished" instantly
                }
                other => panic!("expected start request for {intent:?}, got {other:?}"),
            }
        };
        drive(UiIntent::StartJob, &mut board, &mut fake);
        drive(UiIntent::RunEval(EvalSuite::VerifyG1), &mut board, &mut fake);
        drive(UiIntent::RunEscapeTests, &mut board, &mut fake);
        drive(UiIntent::SetRlBotBridge(true), &mut board, &mut fake);
        drive(UiIntent::SelectPlantedTrap(PlantedTrap::RlP1), &mut board, &mut fake);
        assert_eq!(fake.spawned[0], vec!["train-campaign"]);
        assert_eq!(fake.spawned[1], vec!["verify-g1", "--checkpoint", "checkpoints/stage_s1_g1.thrv"]);
        assert_eq!(fake.spawned[2], vec!["g0-audit"]);
        assert_eq!(fake.spawned[3], vec!["play", "--checkpoint", "checkpoints/stage_s1_g1.thrv", "--mode", "rlbot"]);
        assert_eq!(fake.spawned[4], vec!["eval-t3-t4", "--checkpoint", "checkpoints/stage_s1_g1.thrv", "--seeds", "7"]);

        // Stop / dusk / bridge-off map to cancel / consolidation commands.
        assert_eq!(request_for(&UiIntent::StopJob, &options, None), Some(JobRequest::Cancel));
        assert_eq!(request_for(&UiIntent::SetRlBotBridge(false), &options, None), Some(JobRequest::CancelPlay));
        match request_for(&UiIntent::RunDusk, &options, board.checkpoint.as_deref()).unwrap() {
            JobRequest::Start { kind, options } => {
                assert_eq!(kind, JobKind::GpuTrain);
                assert_eq!(options.get("iterations").map(String::as_str), Some("1"));
                assert_eq!(options.get("dusk_every").map(String::as_str), Some("1"));
                assert_eq!(options.get("resume").map(String::as_str), Some("checkpoints/stage_s1_g1.thrv"));
            }
            other => panic!("expected dusk start, got {other:?}"),
        }
        // Sandbox-owned intents never reach the runner.
        assert_eq!(request_for(&UiIntent::StepSim, &options, None), None);
        assert_eq!(request_for(&UiIntent::SelectPlantedTrap(PlantedTrap::None), &options, None), None);
    }

    #[test]
    fn progress_parser_reads_trainer_lines() {
        let p = parse_progress("S2 iter 12/40 eval=0.812 best=0.812 elo=2120");
        assert_eq!(p.step, Some((12, 40)));
        let p = parse_progress("  [S0] chunk 3/44 loss=0.031");
        assert_eq!(p.step, Some((3, 44)));
        assert_eq!(p.loss, Some(0.031));
        let p = parse_progress("g1: mech=95.0% ppo_loss=0.021 es_dW=3.1e-4");
        assert_eq!(p.loss, Some(0.021));
        assert_eq!(parse_progress("goal blue (b1)  2-1").step, None);
    }

    #[test]
    fn scans_read_checkpoints_research_and_gates() {
        let dir = std::env::temp_dir().join(format!("thrive-jobs-scan-{}", std::process::id()));
        let ck = dir.join("checkpoints");
        let results = dir.join("results");
        std::fs::create_dir_all(ck.join("nested")).unwrap();
        std::fs::create_dir_all(dir.join("literature")).unwrap();
        std::fs::create_dir_all(&results).unwrap();
        std::fs::write(ck.join("a.thrv"), b"aaaa").unwrap();
        std::fs::write(ck.join("b.thrv"), b"bb").unwrap();
        std::fs::write(ck.join("not.txt"), b"x").unwrap();
        std::fs::write(dir.join("literature/notes.md"), b"# notes").unwrap();
        std::fs::write(results.join("G0.md"), b"# Gate G0\n\n**Status:** **PASS**\n").unwrap();
        std::fs::write(results.join("G1.md"), b"# Gate G1\n- **Gate G1 Status:** **FAIL**\n").unwrap();

        let checkpoints = scan_checkpoints(&ck);
        assert_eq!(checkpoints.len(), 2);
        assert!(checkpoints.iter().all(|c| c.path.ends_with(".thrv")));
        let files = scan_research_files(&dir, &results);
        assert!(files.contains(&"literature/notes.md".to_owned()), "{files:?}");
        assert!(files.iter().any(|f| f.ends_with("G0.md")), "{files:?}");
        let gates = scan_gate_reports(&results);
        let g0 = gates.iter().find(|g| g.name == "g0").unwrap();
        let g1 = gates.iter().find(|g| g.name == "g1").unwrap();
        assert_eq!(g0.verdict, "pass");
        assert_eq!(g1.verdict, "fail");
        std::fs::remove_dir_all(&dir).ok();
    }

    /// End-to-end runner test with a real (harmless, GPU-free) subprocess: start ->
    /// progress lines -> done -> history, via the explicit binary + VRAM probe seam.
    #[test]
    fn runner_spawns_captures_and_finishes_a_real_subprocess() {
        let dir = std::env::temp_dir().join(format!("thrive-jobs-run-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let script = dir.join("fake-thrive.sh");
        std::fs::write(
            &script,
            "#!/bin/sh\necho \"S2 iter 1/2 eval=0.5\"\necho \"S2 iter 2/2 eval=0.6\"\nexit 0\n",
        )
        .unwrap();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(&script, std::fs::Permissions::from_mode(0o755)).unwrap();
        }
        let options = Arc::new(Mutex::new(BTreeMap::new()));
        let runner = JobRunner::new_with(
            dir.join("live_telemetry.json"),
            Arc::clone(&options),
            script,
            || None,
        );
        runner.apply_intent(&UiIntent::SelectJob(JobKind::Bringup));
        runner.apply_intent(&UiIntent::StartJob);
        let deadline = Instant::now() + Duration::from_secs(10);
        loop {
            let mut snap = UiSnapshot::empty();
            runner.fill_jobs(&mut snap);
            if snap.jobs.phase == JobPhase::Done {
                assert_eq!(snap.jobs.kind, JobKind::Bringup);
                assert_eq!(snap.jobs.step, 2);
                assert_eq!(snap.jobs.total, 2);
                assert_eq!(snap.jobs.history.len(), 1);
                assert!(snap.jobs.live);
                break;
            }
            assert!(Instant::now() < deadline, "runner never finished: {:?}", snap.jobs);
            std::thread::sleep(Duration::from_millis(25));
        }
        let lines = runner.drain_lines();
        assert!(lines.iter().any(|(_, t)| t.contains("job started: bringup")), "{lines:?}");
        assert!(lines.iter().any(|(_, t)| t.contains("iter 2/2")), "{lines:?}");
        assert!(lines.iter().any(|(_, t)| t.contains("bringup finished")), "{lines:?}");
        runner.shutdown();
        std::fs::remove_dir_all(&dir).ok();
    }
}
