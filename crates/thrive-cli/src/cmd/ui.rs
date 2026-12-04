//! `thrive ui`: interactive sandbox host for the Rune desktop UI.
//!
//! A background thread owns a live [`Sandbox`] simulation: it drains the UI intent
//! queue, advances physics in real time (scaled by the playback speed), and publishes
//! snapshots ~30 times per second. Trainer telemetry (`--telemetry` JSON, when a
//! trainer writes it) fills the training panels; GPU readouts come from `nvidia-smi`.

use crate::jobs::{JobRunner, scan_checkpoints, scan_gate_reports, scan_research_files};
use crate::paths::{checkpoints_dir, results_dir};
use crate::sandbox::{BrainPolicy, Sandbox};
use anyhow::{Context, Result};
use parking_lot::Mutex;
use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime};
use thrive_brain::{
    ACTOR_OUT, BrainInputBatch, D_MODEL, GpuBrain, InferScratch, MergedLoopWeights, PrecisionMode,
    decode_actor_output, load_bf16_checkpoint,
};
use thrive_cuda::CudaEnv;
use thrive_kernels::KernelBank;
use thrive_math::SplitMix64;
use thrive_obs::{ObsContext, build_canonical_observation};
use thrive_sim::{CarControls, EventSimWorld};
use thrive_ui::{
    BoundedLatestSlot, CheckpointEntry, GateReport, JobOptionsHandle, JobPhase, SimEventKind,
    UiIntentQueue, UiSnapshot, run_desktop_ui_with_job_options,
};

/// Host loop period (sim stepping + intent draining).
const HOST_TICK: Duration = Duration::from_millis(8);
/// Snapshot publish period (the UI polls every 33 ms).
const PUBLISH_EVERY: Duration = Duration::from_millis(33);
const GPU_POLL_EVERY: Duration = Duration::from_secs(2);
/// Read-only scan period (checkpoints / research tree / gate badges).
const SCAN_EVERY: Duration = Duration::from_secs(2);
/// Largest batch the brain scratch is sized for (3v3).
const BRAIN_MAX_CARS: usize = 6;
/// Recurrent refinement passes per decision.
const BRAIN_K_PASSES: usize = 2;

// =========================================================================
// GPU brain policy
// =========================================================================

struct GpuBrainPolicy {
    env: CudaEnv,
    kernels: KernelBank,
    brain: GpuBrain,
    merged: MergedLoopWeights,
    scratch: InferScratch,
    z: Vec<f32>,
    rng: SplitMix64,
}

impl GpuBrainPolicy {
    fn load(checkpoint: &Path) -> Result<Self> {
        let env = CudaEnv::new_required(0).context("cuda device unavailable")?;
        let kernels = KernelBank::new(&env).context("kernel bank")?;
        let mut brain = GpuBrain::new_random(&env, &kernels, 0x0123, PrecisionMode::Bf16TensorCore)
            .context("brain allocation")?;
        let (params, _) = load_bf16_checkpoint(&env, &kernels, checkpoint)
            .with_context(|| format!("loading {}", checkpoint.display()))?;
        brain.params = params;
        let mut merged = MergedLoopWeights::new(&env)?;
        merged.refresh_from_brain(&env, &kernels, &brain, BRAIN_K_PASSES)?;
        let scratch = InferScratch::new(&env, BRAIN_MAX_CARS)?;
        Ok(Self {
            env,
            kernels,
            brain,
            merged,
            scratch,
            z: Vec::new(),
            rng: SplitMix64::new(0x0000_0077),
        })
    }
}

impl BrainPolicy for GpuBrainPolicy {
    fn decide(&mut self, world: &EventSimWorld, out: &mut [CarControls]) -> Result<()> {
        let n = world.cars.len().min(BRAIN_MAX_CARS);
        if n == 0 {
            return Ok(());
        }
        if self.z.len() != n * D_MODEL {
            self.z = vec![0.0; n * D_MODEL];
        }
        let obs: Vec<_> = world.cars[..n]
            .iter()
            .map(|c| build_canonical_observation(world, c.id, None, &ObsContext::default()))
            .collect();
        let dts = vec![1.0 / 30.0_f32; n];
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
            out[i] = dec.intent.to_car_controls();
        }
        Ok(())
    }

    fn reset(&mut self) {
        self.z.iter_mut().for_each(|v| *v = 0.0);
    }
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

pub fn run_ui_cmd(checkpoint: Option<PathBuf>, telemetry_path: PathBuf) -> Result<()> {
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

    let brain: Option<Box<dyn BrainPolicy>> = checkpoint.as_deref().and_then(|ckpt| {
        match GpuBrainPolicy::load(ckpt) {
            Ok(b) => Some(Box::new(b) as Box<dyn BrainPolicy>),
            Err(err) => {
                eprintln!("thrive ui: brain unavailable ({err:#}); using scripted chase");
                None
            }
        }
    });
    let brain_error = checkpoint.is_some() && brain.is_none();
    let mut sandbox = Sandbox::new(brain, checkpoint);
    sandbox.attach_jobs(Arc::clone(&runner));
    sandbox.log(
        SimEventKind::Control,
        "job runner ready: ml / research / eval jobs are drivable from the train + eval panels",
    );
    sandbox.log(
        SimEventKind::Control,
        if sandbox.brain_available() {
            "sandbox ready: brain policy loaded"
        } else if brain_error {
            "sandbox ready: checkpoint failed to load, scripted chase"
        } else {
            "sandbox ready: scripted chase (pass --checkpoint for the brain)"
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
    std::thread::Builder::new()
        .name("thrive-ui-sandbox".into())
        .spawn(move || host_loop(sandbox, tel, &slot_bg, &intents_bg, runner_bg))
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

fn host_loop(
    mut sandbox: Sandbox,
    mut tel: TelemetryFile,
    slot: &BoundedLatestSlot<UiSnapshot>,
    intents: &UiIntentQueue,
    runner: Arc<JobRunner>,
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
    use super::parse_nvidia_smi;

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
}
