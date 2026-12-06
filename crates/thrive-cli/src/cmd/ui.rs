//! `thrive ui`: interactive sandbox host for the Rune desktop UI.
//!
//! A background thread owns a live [`Sandbox`] simulation: it drains the UI intent
//! queue, advances physics in real time (scaled by the playback speed), and publishes
//! snapshots ~30 times per second. Trainer telemetry (`--telemetry` JSON, when a
//! trainer writes it) fills the training panels; GPU readouts come from `nvidia-smi`.

use crate::jobs::{JobRunner, scan_checkpoints, scan_gate_reports, scan_research_files};
use crate::paths::{checkpoints_dir, results_dir};
use crate::sandbox::{BRAIN_DECISION_DT, BrainPolicy, LoadedCheckpointInfo, Sandbox};
use anyhow::{Context, Result};
use parking_lot::Mutex;
use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};
use thrive_brain::{
    ACTOR_OUT, BrainInputBatch, D_MODEL, GpuBrain, InferScratch, MergedLoopWeights, PrecisionMode,
    decode_actor_output, load_bf16_checkpoint,
};
use thrive_cuda::CudaEnv;
use thrive_kernels::KernelBank;
use thrive_math::SplitMix64;
use thrive_motor::HybridActionIntent;
use thrive_obs::{ObsContext, build_canonical_observation, perceived_homeostatic_drives};
use thrive_sim::{CarControls, EventSimWorld};
use thrive_ui::{
    BoundedLatestSlot, CheckpointEntry, GateReport, JobOptionsHandle, JobPhase, MotorProfileMode,
    SimEventKind, UiIntent, UiIntentQueue, UiSnapshot, run_desktop_ui_with_job_options,
};
use thrive_vision::{ActiveVisionInput, VisionSystem};

/// Host loop period (sim stepping + intent draining).
const HOST_TICK: Duration = Duration::from_millis(8);
/// Snapshot publish period (the UI polls every 33 ms).
const PUBLISH_EVERY: Duration = Duration::from_millis(33);
const GPU_POLL_EVERY: Duration = Duration::from_secs(2);
/// Read-only scan + latest-checkpoint auto-refresh period.
const SCAN_EVERY: Duration = Duration::from_secs(2);
/// Minimum file size for a complete 6.205M-param BF16 `.thrv` checkpoint (~12.41 MB).
const MIN_COMPLETE_CKPT_BYTES: u64 = 12_000_000;
/// Wait until a freshly written `.thrv` is at least this old (or unchanged across 2 scans).
const CKPT_STABLE_AGE: Duration = Duration::from_millis(1500);
/// Largest batch the brain scratch is sized for (3v3).
const BRAIN_MAX_CARS: usize = 6;
/// Recurrent refinement passes per decision.
const BRAIN_K_PASSES: usize = 2;

// =========================================================================
// GPU brain policy (supports zero-context-rebuild in-place weight reload)
// =========================================================================

struct GpuBrainPolicy {
    env: CudaEnv,
    kernels: KernelBank,
    brain: GpuBrain,
    merged: MergedLoopWeights,
    scratch: InferScratch,
    z: Vec<f32>,
    visions: Vec<VisionSystem>,
    cam_inputs: Vec<ActiveVisionInput>,
    rng: SplitMix64,
    info: LoadedCheckpointInfo,
}

impl GpuBrainPolicy {
    fn build_visions(n: usize) -> Vec<VisionSystem> {
        (0..n)
            .map(|i| VisionSystem::elite(0xE117_91A7_u64 ^ ((i as u64 + 1) * 0x9E37_79B9)))
            .collect()
    }

    fn load(checkpoint: &Path) -> Result<Self> {
        let env = CudaEnv::new_required(0).context("cuda device unavailable")?;
        let kernels = KernelBank::new(&env).context("kernel bank")?;
        let mut brain = GpuBrain::new_random(&env, &kernels, 0x0123, PrecisionMode::Bf16TensorCore)
            .context("brain allocation")?;
        let (params, meta) = load_bf16_checkpoint(&env, &kernels, checkpoint)
            .with_context(|| format!("loading {}", checkpoint.display()))?;
        brain.params = params;
        let mut merged = MergedLoopWeights::new(&env)?;
        merged.refresh_from_brain(&env, &kernels, &brain, BRAIN_K_PASSES)?;
        let scratch = InferScratch::new(&env, BRAIN_MAX_CARS)?;
        let info = LoadedCheckpointInfo {
            sha256: meta.weights_sha256,
            stage: meta.stage,
            total_events: meta.total_events,
        };
        Ok(Self {
            env,
            kernels,
            brain,
            merged,
            scratch,
            z: Vec::new(),
            visions: Vec::new(),
            cam_inputs: Vec::new(),
            rng: SplitMix64::new(0x0000_0077),
            info,
        })
    }
}

impl BrainPolicy for GpuBrainPolicy {
    fn decide(&mut self, world: &EventSimWorld, out: &mut [CarControls]) -> Result<()> {
        let mut intents = vec![HybridActionIntent::default(); out.len()];
        self.decide_with_context(world, MotorProfileMode::Elite, &[], &mut intents)?;
        for (dst, it) in out.iter_mut().zip(intents) {
            *dst = it.to_car_controls();
        }
        Ok(())
    }

    fn decide_with_context(
        &mut self,
        world: &EventSimWorld,
        motor_profile: MotorProfileMode,
        motor_splines: &[[f32; 11]],
        out: &mut [HybridActionIntent],
    ) -> Result<()> {
        let n = world.cars.len().min(BRAIN_MAX_CARS).min(out.len());
        if n == 0 {
            return Ok(());
        }
        if self.z.len() != n * D_MODEL {
            self.z = vec![0.0; n * D_MODEL];
        }
        if self.visions.len() != n {
            self.visions = Self::build_visions(n);
            self.cam_inputs = vec![ActiveVisionInput::default(); n];
        }
        let dt_s = BRAIN_DECISION_DT;
        let dt_f = dt_s as f32;
        let use_elite_vis = motor_profile == MotorProfileMode::Elite;
        let obs: Vec<_> = (0..n)
            .map(|i| {
                let c = &world.cars[i];
                let mut ctx = ObsContext {
                    dt_event_secs: dt_f,
                    prev_motor_spline: motor_splines.get(i).copied().unwrap_or([0.0; 11]),
                    ..ObsContext::default()
                };
                if use_elite_vis {
                    let pv = self.visions[i].observe(world, c.id, self.cam_inputs[i], dt_s);
                    ctx.camera_triplet = pv.camera_triplet;
                    ctx.homeostatic_drives = perceived_homeostatic_drives(world, c.id, Some(&pv));
                    build_canonical_observation(world, c.id, Some(&pv), &ctx)
                } else {
                    ctx.homeostatic_drives = perceived_homeostatic_drives(world, c.id, None);
                    build_canonical_observation(world, c.id, None, &ctx)
                }
            })
            .collect();
        let dts = vec![dt_f; n];
        let batch = BrainInputBatch::from_observations(&self.env, &obs, &self.z, &dts)?;
        self.brain.forward_infer_merged(
            &self.env,
            &self.kernels,
            &self.merged,
            &batch,
            BRAIN_K_PASSES,
            false,
            &mut self.scratch,
        )?;
        let actor = self.env.stream.clone_dtoh(&self.scratch.actor_g_out)?;
        let z_next = self.env.stream.clone_dtoh(&self.scratch.z_t)?;
        self.z.copy_from_slice(&z_next[..n * D_MODEL]);
        for i in 0..n {
            let dec = decode_actor_output(
                &actor[i * ACTOR_OUT..(i + 1) * ACTOR_OUT],
                obs[i].mirror_x,
                world.cars.get(i),
                false,
                &mut self.rng,
            );
            self.cam_inputs[i] = ActiveVisionInput {
                ball_cam_toggle: dec.intent.ball_cam_toggle,
                swivel_x: dec.intent.swivel_x,
                look_back: dec.intent.look_back,
            };
            out[i] = dec.intent;
        }
        Ok(())
    }

    fn reset(&mut self) {
        self.z.iter_mut().for_each(|v| *v = 0.0);
        let n = self.visions.len();
        self.visions = Self::build_visions(n);
        self.cam_inputs
            .iter_mut()
            .for_each(|c| *c = ActiveVisionInput::default());
    }

    fn info(&self) -> Option<LoadedCheckpointInfo> {
        Some(self.info.clone())
    }

    fn reload(&mut self, checkpoint: &Path) -> Result<LoadedCheckpointInfo> {
        // Load into a fresh param struct first so any transient I/O/truncation error leaves
        // `self.brain.params` and `self.merged` untouched.
        let (params, meta) = load_bf16_checkpoint(&self.env, &self.kernels, checkpoint)
            .with_context(|| format!("hot-reloading {}", checkpoint.display()))?;
        let next_info = LoadedCheckpointInfo {
            sha256: meta.weights_sha256,
            stage: meta.stage,
            total_events: meta.total_events,
        };
        if !next_info.sha256.is_empty() && next_info.sha256 == self.info.sha256 {
            self.info = next_info.clone();
            return Ok(next_info);
        }
        self.brain.params = params;
        self.merged
            .refresh_from_brain(&self.env, &self.kernels, &self.brain, BRAIN_K_PASSES)?;
        self.z.iter_mut().for_each(|v| *v = 0.0);
        self.info = next_info.clone();
        Ok(next_info)
    }
}

// =========================================================================
// Live newest-checkpoint watcher (recursive, write-stability guarded)
// =========================================================================

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct CheckpointSig {
    pub path: PathBuf,
    pub mtime: SystemTime,
    pub bytes: u64,
}

#[derive(Clone, Debug)]
pub(crate) struct CheckpointCandidate {
    pub path: PathBuf,
    pub label: String,
    pub sig: CheckpointSig,
}

fn canonical_or_raw(path: &Path) -> PathBuf {
    fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf())
}

fn checkpoint_label(root: &Path, path: &Path) -> String {
    if let Ok(rel) = path.strip_prefix(root) {
        return rel.display().to_string();
    }
    let c_root = canonical_or_raw(root);
    let c_path = canonical_or_raw(path);
    c_path
        .strip_prefix(&c_root)
        .unwrap_or(path)
        .display()
        .to_string()
}

fn checkpoint_sig(path: &Path) -> Option<CheckpointSig> {
    let meta = fs::metadata(path).ok()?;
    if !meta.is_file() {
        return None;
    }
    Some(CheckpointSig {
        path: canonical_or_raw(path),
        mtime: meta.modified().unwrap_or(UNIX_EPOCH),
        bytes: meta.len(),
    })
}

fn find_newest_complete_checkpoint(root: &Path, min_bytes: u64) -> Option<CheckpointCandidate> {
    fn walk(
        dir: &Path,
        depth: usize,
        min_bytes: u64,
        best: &mut Option<(SystemTime, u64, PathBuf)>,
    ) {
        if depth > 4 {
            return;
        }
        let Ok(rd) = fs::read_dir(dir) else { return };
        for entry in rd.flatten() {
            let fname = entry.file_name();
            let name_s = fname.to_string_lossy();
            if name_s.starts_with('.') {
                continue;
            }
            let path = entry.path();
            let Ok(meta) = entry.metadata() else { continue };
            if meta.is_dir() {
                walk(&path, depth + 1, min_bytes, best);
                continue;
            }
            if !meta.is_file() {
                continue;
            }
            if path.extension().and_then(|e| e.to_str()) != Some("thrv") {
                continue;
            }
            let bytes = meta.len();
            if bytes < min_bytes {
                continue;
            }
            let mtime = meta.modified().unwrap_or(UNIX_EPOCH);
            let replace = match best {
                None => true,
                Some((bm, bb, bp)) => (mtime, bytes, &path) > (*bm, *bb, bp),
            };
            if replace {
                *best = Some((mtime, bytes, path));
            }
        }
    }
    let mut best = None;
    walk(root, 0, min_bytes, &mut best);
    let (mtime, bytes, path) = best?;
    let label = checkpoint_label(root, &path);
    let sig = CheckpointSig {
        path: canonical_or_raw(&path),
        mtime,
        bytes,
    };
    Some(CheckpointCandidate { path, label, sig })
}

/// Polls `checkpoints/` recursively and emits a [`CheckpointCandidate`] whenever a strictly
/// different or freshly overwritten complete `.thrv` file has stabilized on disk.
pub(crate) struct LatestCheckpointWatcher {
    min_bytes: u64,
    stable_age: Duration,
    loaded: Option<CheckpointSig>,
    pending: Option<CheckpointSig>,
    failed: Option<CheckpointSig>,
}

impl LatestCheckpointWatcher {
    pub(crate) fn new(min_bytes: u64, stable_age: Duration) -> Self {
        Self {
            min_bytes,
            stable_age,
            loaded: None,
            pending: None,
            failed: None,
        }
    }

    pub(crate) fn latest_now(&self, root: &Path) -> Option<CheckpointCandidate> {
        find_newest_complete_checkpoint(root, self.min_bytes)
    }

    pub(crate) fn mark_loaded(&mut self, sig: CheckpointSig) {
        self.loaded = Some(sig);
        self.pending = None;
        self.failed = None;
    }

    pub(crate) fn mark_failed(&mut self, sig: CheckpointSig) {
        self.failed = Some(sig);
        self.pending = None;
    }

    pub(crate) fn poll(&mut self, root: &Path, now: SystemTime) -> Option<CheckpointCandidate> {
        let cand = find_newest_complete_checkpoint(root, self.min_bytes)?;
        if self.loaded.as_ref() == Some(&cand.sig) || self.failed.as_ref() == Some(&cand.sig) {
            self.pending = None;
            return None;
        }
        let old_enough = now
            .duration_since(cand.sig.mtime)
            .map(|age| age >= self.stable_age)
            .unwrap_or(false);
        let seen_twice = self.pending.as_ref() == Some(&cand.sig);
        if !old_enough && !seen_twice {
            self.pending = Some(cand.sig);
            return None;
        }
        self.pending = None;
        Some(cand)
    }
}

fn sync_selected_checkpoint(
    job_options: &JobOptionsHandle,
    runner: &JobRunner,
    display_path: &str,
) {
    job_options
        .lock()
        .insert("checkpoint".into(), display_path.to_owned());
    runner.apply_intent(&UiIntent::SelectCheckpoint(display_path.to_owned()));
}

// =========================================================================
// nvidia-smi readout
// =========================================================================

#[derive(Clone, Debug, Default)]
pub(crate) struct GpuStats {
    pub name: String,
    pub vram_used_mib: u32,
    pub vram_total_mib: u32,
    pub watts: f32,
    pub temp_c: u32,
}

pub(crate) fn query_nvidia_smi() -> Option<GpuStats> {
    let out = Command::new("nvidia-smi")
        .args([
            "--query-gpu=name,memory.used,memory.total,power.draw,temperature.gpu",
            "--format=csv,noheader,nounits",
        ])
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    parse_nvidia_smi(&String::from_utf8_lossy(&out.stdout))
}

fn parse_nvidia_smi(text: &str) -> Option<GpuStats> {
    let line = text.lines().next()?;
    let f: Vec<&str> = line.split(',').map(str::trim).collect();
    if f.len() < 5 {
        return None;
    }
    Some(GpuStats {
        name: f[0].to_lowercase().replace("nvidia ", "").replace("geforce ", ""),
        vram_used_mib: f[1].parse().unwrap_or(0),
        vram_total_mib: f[2].parse().unwrap_or(0),
        watts: f[3].parse().unwrap_or(0.0),
        temp_c: f[4].parse::<f32>().map_or(0, |t| t.round() as u32),
    })
}

fn spawn_gpu_monitor() -> Arc<Mutex<Option<GpuStats>>> {
    let shared = Arc::new(Mutex::new(None));
    let out = Arc::clone(&shared);
    std::thread::Builder::new()
        .name("thrive-ui-gpu".into())
        .spawn(move || {
            loop {
                let stats = query_nvidia_smi();
                let missing = stats.is_none();
                *out.lock() = stats;
                if missing {
                    // No driver tool on this host: stop polling.
                    break;
                }
                std::thread::sleep(GPU_POLL_EVERY);
            }
        })
        .ok();
    shared
}

// =========================================================================
// Trainer telemetry file (optional)
// =========================================================================

pub(crate) struct TelemetryFile {
    pub path: PathBuf,
    pub mtime: Option<SystemTime>,
    pub latest: Option<UiSnapshot>,
}

impl TelemetryFile {
    /// Re-reads the file when its mtime changed; `true` when a fresh snapshot loaded.
    pub(crate) fn refresh(&mut self) -> bool {
        let Ok(mt) = fs::metadata(&self.path).and_then(|m| m.modified()) else {
            return false;
        };
        if self.mtime == Some(mt) {
            return false;
        }
        self.mtime = Some(mt);
        match fs::read(&self.path).map(|b| serde_json::from_slice::<UiSnapshot>(&b)) {
            Ok(Ok(snap)) => {
                self.latest = Some(snap);
                true
            }
            _ => false,
        }
    }
}

// =========================================================================
// Entry point
// =========================================================================

pub fn run_ui_cmd(
    checkpoint: Option<PathBuf>,
    telemetry_path: PathBuf,
    pin_checkpoint: bool,
) -> Result<()> {
    let mut tel = TelemetryFile {
        path: telemetry_path.clone(),
        mtime: None,
        latest: None,
    };
    tel.refresh();
    let has_trainer = tel.latest.is_some();

    // Unified ML job runner: spawns `thrive <subcommand>` children (one GPU job at a
    // time), shares the shell-local edited options with the desktop shell.
    let job_options: JobOptionsHandle = Arc::new(Mutex::new(BTreeMap::new()));
    let runner = JobRunner::new(telemetry_path, Arc::clone(&job_options));

    let ckpt_root = checkpoints_dir();
    let mut watcher = LatestCheckpointWatcher::new(MIN_COMPLETE_CKPT_BYTES, CKPT_STABLE_AGE);
    let newest_on_disk = watcher.latest_now(&ckpt_root);
    let mut auto_promoted_from_older = false;
    let initial_ckpt: Option<PathBuf> = if pin_checkpoint {
        checkpoint
    } else {
        match (checkpoint, newest_on_disk) {
            (None, Some(c)) => Some(c.path),
            (None, None) => None,
            (Some(req), Some(c)) => {
                let req_sig = checkpoint_sig(&req);
                let use_newest = match req_sig {
                    None => true,
                    Some(rs) => {
                        rs.path != c.sig.path && (c.sig.mtime, c.sig.bytes) >= (rs.mtime, rs.bytes)
                    }
                };
                if use_newest {
                    auto_promoted_from_older = true;
                    Some(c.path)
                } else {
                    Some(req)
                }
            }
            (Some(req), None) => Some(req),
        }
    };

    let brain: Option<Box<dyn BrainPolicy>> = initial_ckpt.as_deref().and_then(|ckpt| {
        match GpuBrainPolicy::load(ckpt) {
            Ok(b) => Some(Box::new(b) as Box<dyn BrainPolicy>),
            Err(err) => {
                eprintln!("thrive ui: brain unavailable ({err:#}); waiting / scripted chase");
                None
            }
        }
    });
    let brain_error = initial_ckpt.is_some() && brain.is_none();
    let mut sandbox = Sandbox::new(brain, initial_ckpt.clone());
    sandbox.auto_follow_latest = !pin_checkpoint;
    if let Some(ref ckpt) = initial_ckpt
        && sandbox.brain_available()
    {
        let label = checkpoint_label(&ckpt_root, ckpt);
        sandbox.set_active_checkpoint_label(label.clone());
        if let Some(sig) = checkpoint_sig(ckpt) {
            watcher.mark_loaded(sig);
        }
        sync_selected_checkpoint(&job_options, &runner, &ckpt.display().to_string());
        eprintln!(
            "thrive ui: loaded {} ({}, {:.1}m ev, auto_follow={})",
            label,
            sandbox.active_checkpoint_stage,
            sandbox.active_checkpoint_events as f64 / 1_000_000.0,
            sandbox.auto_follow_latest,
        );
        if auto_promoted_from_older {
            sandbox.log(
                SimEventKind::Control,
                format!("auto-selected newer checkpoint: {label}"),
            );
        }
    }
    sandbox.attach_jobs(Arc::clone(&runner));
    sandbox.log(
        SimEventKind::Control,
        "job runner ready: ml / research / eval jobs are drivable from the train + eval panels",
    );
    sandbox.log(
        SimEventKind::Control,
        if sandbox.brain_available() {
            let mode = if sandbox.auto_follow_latest {
                "auto-refreshing latest every 2s"
            } else {
                "pinned"
            };
            format!(
                "sandbox ready: {} ({mode})",
                sandbox.active_checkpoint_label
            )
        } else if brain_error {
            "sandbox ready: checkpoint failed to load, auto-watching for latest".into()
        } else {
            "sandbox ready: waiting for first complete checkpoint (auto-refresh on)".into()
        },
    );
    if !has_trainer {
        sandbox.log(
            SimEventKind::Control,
            "no trainer telemetry: population, league and mind panels show sample data",
        );
    }

    let mut initial = tel.latest.clone().unwrap_or_else(UiSnapshot::training);
    sandbox.fill_snapshot(&mut initial, 0.0);
    runner.fill_jobs(&mut initial);
    let slot = Arc::new(BoundedLatestSlot::with_initial(initial));
    let intents = Arc::new(UiIntentQueue::default());

    let slot_bg = Arc::clone(&slot);
    let intents_bg = Arc::clone(&intents);
    let runner_bg = Arc::clone(&runner);
    let opts_bg = Arc::clone(&job_options);
    std::thread::Builder::new()
        .name("thrive-ui-sandbox".into())
        .spawn(move || {
            host_loop(
                sandbox,
                tel,
                &slot_bg,
                &intents_bg,
                runner_bg,
                opts_bg,
                ckpt_root,
                watcher,
            )
        })
        .context("failed to spawn sandbox thread")?;

    let result = run_desktop_ui_with_job_options(slot, intents, job_options);
    // Window closed: kill any running job child so no GPU job outlives the UI.
    runner.shutdown();
    result
}

/// Read-only host scans refreshed every [`SCAN_EVERY`]: checkpoint list, research file
/// tree, and gate-report badges.
struct HostScans {
    checkpoints: Vec<CheckpointEntry>,
    research_files: Vec<String>,
    gates: Vec<GateReport>,
    last_scan: Option<Instant>,
}

impl HostScans {
    fn tick(&mut self) -> bool {
        if self.last_scan.is_some_and(|t| t.elapsed() < SCAN_EVERY) {
            return false;
        }
        self.checkpoints = scan_checkpoints(&checkpoints_dir());
        self.research_files = scan_research_files(Path::new("."), &results_dir());
        self.gates = scan_gate_reports(&results_dir());
        self.last_scan = Some(Instant::now());
        true
    }
}

#[allow(clippy::too_many_arguments)]
fn host_loop(
    mut sandbox: Sandbox,
    mut tel: TelemetryFile,
    slot: &BoundedLatestSlot<UiSnapshot>,
    intents: &UiIntentQueue,
    runner: Arc<JobRunner>,
    job_options: JobOptionsHandle,
    ckpt_root: PathBuf,
    mut watcher: LatestCheckpointWatcher,
) {
    let gpu = spawn_gpu_monitor();
    let mut last = Instant::now();
    let mut last_publish = Instant::now();
    let mut last_rate = (Instant::now(), sandbox.steps_total);
    let mut steps_per_sec = 0.0_f32;
    let mut busy_ms = 0.0_f32;
    let mut dirty = true;
    let mut scans = HostScans {
        checkpoints: Vec::new(),
        research_files: Vec::new(),
        gates: Vec::new(),
        last_scan: None,
    };

    loop {
        let tick_start = Instant::now();
        let wall_dt = tick_start.duration_since(last).as_secs_f64();
        last = tick_start;

        for intent in intents.drain() {
            sandbox.apply_intent(intent);
            dirty = true;
        }
        if let Some(chosen) = sandbox.take_pending_checkpoint_load() {
            let label = checkpoint_label(&ckpt_root, &chosen);
            let newest = watcher.latest_now(&ckpt_root);
            let is_newest = newest
                .as_ref()
                .is_some_and(|c| canonical_or_raw(&chosen) == c.sig.path);
            match sandbox.hot_reload_checkpoint(&chosen, label, "loaded", true, |p| {
                GpuBrainPolicy::load(p).map(|b| Box::new(b) as Box<dyn BrainPolicy>)
            }) {
                Ok(_) => {
                    sandbox.auto_follow_latest = is_newest;
                    if let Some(sig) = checkpoint_sig(&chosen) {
                        watcher.mark_loaded(sig);
                    }
                    sync_selected_checkpoint(&job_options, &runner, &chosen.display().to_string());
                }
                Err(err) => {
                    sandbox.log(
                        SimEventKind::Guard,
                        format!("checkpoint reload failed ({err:#}): kept previous weights"),
                    );
                }
            }
            dirty = true;
        }
        for (kind, text) in runner.drain_lines() {
            sandbox.log(kind, text);
            dirty = true;
        }
        if sandbox.advance(wall_dt) > 0 {
            dirty = true;
        }
        if tel.refresh() {
            dirty = true;
        }
        if scans.tick() {
            if sandbox.auto_follow_latest
                && let Some(cand) = watcher.poll(&ckpt_root, SystemTime::now())
            {
                let path_str = cand.path.display().to_string();
                match sandbox.hot_reload_checkpoint(
                    &cand.path,
                    cand.label.clone(),
                    "auto-loaded latest",
                    false,
                    |p| GpuBrainPolicy::load(p).map(|b| Box::new(b) as Box<dyn BrainPolicy>),
                ) {
                    Ok(info) => {
                        eprintln!(
                            "thrive ui: auto-reloaded {} ({}, {:.1}m ev, sha {})",
                            cand.label,
                            info.stage.to_lowercase(),
                            info.total_events as f64 / 1_000_000.0,
                            &info.sha256[..info.sha256.len().min(8)],
                        );
                        watcher.mark_loaded(cand.sig);
                        sync_selected_checkpoint(&job_options, &runner, &path_str);
                    }
                    Err(err) => {
                        eprintln!(
                            "thrive ui: auto-reload {} failed ({err:#}); keeping previous weights",
                            cand.label
                        );
                        sandbox.log(
                            SimEventKind::Guard,
                            format!("auto-reload deferred ({}): kept previous weights", cand.label),
                        );
                        watcher.mark_failed(cand.sig);
                    }
                }
            }
            dirty = true;
        }
        busy_ms = busy_ms * 0.9 + tick_start.elapsed().as_secs_f32() * 1000.0 * 0.1;

        let since_rate = last_rate.0.elapsed();
        if since_rate >= Duration::from_secs(1) {
            steps_per_sec =
                (sandbox.steps_total - last_rate.1) as f32 / since_rate.as_secs_f32().max(1e-3);
            last_rate = (Instant::now(), sandbox.steps_total);
        }

        if dirty && last_publish.elapsed() >= PUBLISH_EVERY {
            let mut snap = tel.latest.clone().unwrap_or_else(UiSnapshot::training);
            sandbox.fill_snapshot(&mut snap, steps_per_sec);
            // Job runner lifecycle + read-only scans (train / eval / research panels).
            runner.fill_jobs(&mut snap);
            snap.jobs.checkpoints = scans.checkpoints.clone();
            snap.jobs.gates = scans.gates.clone();
            snap.research.files = scans.research_files.clone();
            snap.training_active = snap.training_active || runner.training_active();
            // The bridge flag is host-owned: it reflects the real `thrive play` child.
            snap.league.rlbot_v5_connected = runner.play_running();
            if let Some(addr) = runner.play_addr() {
                snap.league.rlbot_v5_addr = addr;
            }
            let sys = &mut snap.system;
            if let Some(g) = gpu.lock().clone() {
                sys.gpu_name = g.name;
                sys.vram_mib = g.vram_used_mib;
                sys.vram_budget_mib = g.vram_total_mib;
                sys.watts = g.watts;
                sys.temp_c = g.temp_c;
            } else {
                sys.gpu_name = "gpu readout unavailable".into();
            }
            if tel.latest.is_none() {
                // No trainer: report the sandbox / running job instead of sample numbers.
                sys.stage = if snap.jobs.phase == JobPhase::Running {
                    format!("{} job", snap.jobs.kind.label())
                } else {
                    "sandbox".into()
                };
                sys.events_per_sec = f64::from(steps_per_sec);
                sys.ms_per_step = busy_ms;
                sys.tokens_per_sec = 0.0;
                sys.tflops = 0.0;
                snap.training_active = runner.training_active();
            }
            slot.publish(snap);
            last_publish = Instant::now();
            dirty = false;
        }

        if let Some(rest) = HOST_TICK.checked_sub(tick_start.elapsed()) {
            std::thread::sleep(rest);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{LatestCheckpointWatcher, parse_nvidia_smi};
    use std::fs;
    use std::time::{Duration, SystemTime};

    #[test]
    fn parses_nvidia_smi_csv() {
        let g = parse_nvidia_smi("NVIDIA GeForce RTX 5090, 1234, 32607, 61.52, 44\n").unwrap();
        assert_eq!(g.name, "rtx 5090");
        assert_eq!(g.vram_used_mib, 1234);
        assert_eq!(g.vram_total_mib, 32607);
        assert!((g.watts - 61.52).abs() < 1e-3);
        assert_eq!(g.temp_c, 44);
        assert!(parse_nvidia_smi("garbage").is_none());
    }

    #[test]
    fn latest_checkpoint_watcher_tracks_nested_and_guards_partial_writes() {
        let root = std::env::temp_dir().join(format!("thrive-watch-{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        let run_dir = root.join("runs/s3_test");
        fs::create_dir_all(&run_dir).unwrap();

        let mut w = LatestCheckpointWatcher::new(16, Duration::from_secs(60));
        // Ignore tiny partial file and non-.thrv temp files.
        fs::write(run_dir.join("partial.thrv"), vec![1u8; 8]).unwrap();
        fs::write(run_dir.join("writing.thrv.tmp"), vec![2u8; 64]).unwrap();
        fs::write(run_dir.join(".hidden.thrv"), vec![3u8; 64]).unwrap();
        assert!(w.poll(&root, SystemTime::now()).is_none());

        // Fresh complete file requires two identical polls when newer than `stable_age`.
        let ck1 = run_dir.join("rolling_s3_i0040.thrv");
        fs::write(&ck1, vec![7u8; 32]).unwrap();
        let now = SystemTime::now();
        assert!(w.poll(&root, now).is_none(), "first fresh sighting waits for stability");
        let c1 = w.poll(&root, now).expect("second unchanged sighting emits candidate");
        assert_eq!(c1.label, "runs/s3_test/rolling_s3_i0040.thrv");
        w.mark_loaded(c1.sig);
        assert!(w.poll(&root, now + Duration::from_secs(120)).is_none(), "steady state does not reload");

        // In-place overwrite with larger size triggers refresh immediately once aged past `stable_age`.
        fs::write(&ck1, vec![9u8; 40]).unwrap();
        let c1_upd = w
            .poll(&root, SystemTime::now() + Duration::from_secs(120))
            .expect("in-place overwrite refreshes");
        assert_eq!(c1_upd.sig.bytes, 40);
        w.mark_loaded(c1_upd.sig);

        // Failed candidate does not loop-spam until a newer/changed file arrives.
        let ck2 = run_dir.join("rolling_s3_i0080.thrv");
        fs::write(&ck2, vec![5u8; 48]).unwrap();
        let future = SystemTime::now() + Duration::from_secs(120);
        let c2 = w.poll(&root, future).expect("newer file detected");
        assert_eq!(c2.label, "runs/s3_test/rolling_s3_i0080.thrv");
        w.mark_failed(c2.sig);
        assert!(w.poll(&root, future).is_none(), "failed sig suppressed");

        let _ = fs::remove_dir_all(&root);
    }
}
