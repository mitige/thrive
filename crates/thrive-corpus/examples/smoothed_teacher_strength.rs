//! CPU-only diagnostic: how strong is the controller a *perfect mean-regression student* would
//! converge to?
//!
//! A student regressing a teacher's per-step labels under observation uncertainty converges to the
//! conditional mean of those labels. This example builds that controller directly: the teacher's
//! `ContinuousEqualized` action averaged over `N` Gaussian-perturbed copies of its observation
//! (buttons by majority vote), and plays it in headless 2v2 `thrive-sim` matches (no human
//! envelope, raw controls) against an unmodified `argmax` opponent. Baselines: the teacher's own
//! `argmax` and un-smoothed `ContinuousEqualized` decoding.
//!
//! `requv7-apex` is only ever loaded through `load_requv7_sanitized_apex` (`KS-6` intact).
//!
//! Usage: `cargo run --release -p thrive-corpus --example smoothed_teacher_strength -- \
//!           [--root ..] [--teacher glaze-2s-147b] [--opponent pluto-v1-1s] [--secs 120] [--games 8]`

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use thrive_corpus::actions::ActionMode;
use thrive_corpus::catalog::{discover_corpus, load_requv7_sanitized_apex};
use thrive_corpus::model::{ActivationKind, CorpusModel};
use thrive_corpus::obs::{LegacyObsState, push_legacy_obs};
use thrive_math::SplitMix64;
use thrive_sim::{CarControls, EventSimWorld, PARITY_DT, SimOutcomeEvent, Team};

const TICK_SKIP: u64 = 8;

#[derive(Clone, Copy, Debug)]
enum Variant {
    Argmax,
    Equalized,
    Smoothed { sigma: f32, n: usize },
}

fn normal(rng: &mut SplitMix64) -> f32 {
    let u1 = ((rng.next_u64() >> 11) as f64 + 1.0) / (1u64 << 53) as f64;
    let u2 = ((rng.next_u64() >> 11) as f64) / (1u64 << 53) as f64;
    ((-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()) as f32
}

fn load_bot(root: &Path, id: &str, acts: &HashMap<String, String>) -> Option<CorpusModel> {
    let act = match acts.get(id).map(String::as_str) {
        Some("relu") => ActivationKind::ReLU,
        _ => ActivationKind::LEAKY_DEFAULT,
    };
    if id == "requv7-apex" {
        return load_requv7_sanitized_apex(root, act).ok();
    }
    let disc = discover_corpus(root).ok()?;
    let spec = disc.clean_bots.iter().find(|s| s.id == id)?;
    spec.load_with_activation(act).ok()
}

/// Deviation of the executed (smoothed) control from the teacher's single un-smoothed label.
#[derive(Default, Clone, Copy)]
struct Dev {
    n: f64,
    steer_abs: f64,
    throttle_abs: f64,
    jump_label: f64,
    jump_exec: f64,
    jump_both: f64,
}

/// One decision of the blue teacher variant for a single car.
fn decide(
    model: &mut CorpusModel,
    variant: Variant,
    obs: &[f32],
    rng: &mut SplitMix64,
    dev: &mut Dev,
) -> (CarControls, [f32; 8]) {
    let base_raw = model.infer_raw(obs);
    match variant {
        Variant::Argmax => {
            let d = model.decode_output(base_raw, ActionMode::DiscreteArgmax, false);
            (d.controls, d.rl_action_row)
        }
        Variant::Equalized => {
            let d = model.decode_output(base_raw, ActionMode::ContinuousEqualized, false);
            (d.controls, d.rl_action_row)
        }
        Variant::Smoothed { sigma, n } => {
            let base = model.decode_output(base_raw, ActionMode::ContinuousEqualized, false);
            let mut acc = [0.0_f32; 5];
            let mut votes = [0usize; 3];
            let mut flat = Vec::with_capacity(n * obs.len());
            for _ in 0..n {
                flat.extend(obs.iter().map(|&v| v + sigma * normal(rng)));
            }
            for raw in model.infer_raw_batch(n, &flat) {
                let d = model.decode_output(raw, ActionMode::ContinuousEqualized, false);
                let c = d.controls;
                acc[0] += c.throttle;
                acc[1] += c.steer;
                acc[2] += c.pitch;
                acc[3] += c.yaw;
                acc[4] += c.roll;
                votes[0] += usize::from(c.jump);
                votes[1] += usize::from(c.boost);
                votes[2] += usize::from(c.handbrake);
            }
            let inv = 1.0 / n as f32;
            let ctrl = CarControls {
                throttle: (acc[0] * inv).clamp(-1.0, 1.0),
                steer: (acc[1] * inv).clamp(-1.0, 1.0),
                pitch: (acc[2] * inv).clamp(-1.0, 1.0),
                yaw: (acc[3] * inv).clamp(-1.0, 1.0),
                roll: (acc[4] * inv).clamp(-1.0, 1.0),
                jump: 2 * votes[0] > n,
                boost: 2 * votes[1] > n,
                handbrake: 2 * votes[2] > n,
            };
            dev.n += 1.0;
            dev.steer_abs += f64::from((ctrl.steer - base.controls.steer).abs());
            dev.throttle_abs += f64::from((ctrl.throttle - base.controls.throttle).abs());
            if base.controls.jump {
                dev.jump_label += 1.0;
            }
            if ctrl.jump {
                dev.jump_exec += 1.0;
            }
            if ctrl.jump && base.controls.jump {
                dev.jump_both += 1.0;
            }
            (ctrl, base.rl_action_row)
        }
    }
}

/// Returns `(blue_goals, orange_goals, deviation stats)`.
fn play(
    teacher: &mut CorpusModel,
    opponent: &mut CorpusModel,
    variant: Variant,
    secs: f64,
    kickoff_shift: usize,
    seed: u64,
) -> (u32, u32, Dev) {
    let mut dev = Dev::default();
    let mut rng = SplitMix64::new(seed);
    let mut world = EventSimWorld::new_standard_match(2);
    world.match_length_secs = secs;
    world.time_remaining = secs;
    let mut kickoff_idx = kickoff_shift;
    world.setup_kickoff(kickoff_idx);
    let ids: Vec<(usize, u32, Team)> = world.cars.iter().enumerate().map(|(i, c)| (i, c.id, c.team)).collect();
    let mut st_blue = LegacyObsState::default();
    let mut st_orange = LegacyObsState::default();
    let mut prev: HashMap<u32, [f32; 8]> = HashMap::new();
    let mut controls = vec![CarControls::default(); world.cars.len()];

    let max_ticks = (secs / PARITY_DT).ceil() as u64;
    for tick in 0..max_ticks {
        if tick % TICK_SKIP == 0 {
            for &(ci, cid, team) in &ids {
                let p = prev.get(&cid).copied().unwrap_or([0.0; 8]);
                let mut obs = Vec::new();
                if team == Team::Blue {
                    push_legacy_obs(teacher.obs_kind, &world, cid, p, &mut st_blue, &mut obs);
                    let (ctrl, row) = decide(teacher, variant, &obs, &mut rng, &mut dev);
                    controls[ci] = ctrl;
                    prev.insert(cid, row);
                } else {
                    push_legacy_obs(opponent.obs_kind, &world, cid, p, &mut st_orange, &mut obs);
                    let raw = opponent.infer_raw(&obs);
                    let d = opponent.decode_output(raw, ActionMode::DiscreteArgmax, false);
                    controls[ci] = d.controls;
                    prev.insert(cid, d.rl_action_row);
                }
            }
        }
        let before = world.outcomes.len();
        world.step_fixed_parity_120hz(&controls);
        if world.outcomes[before..].iter().any(|e| matches!(e, SimOutcomeEvent::Goal { .. })) {
            kickoff_idx = kickoff_idx.wrapping_add(1);
            world.setup_kickoff(kickoff_idx);
            st_blue.reset();
            st_orange.reset();
            prev.clear();
        }
    }
    (world.blue_score, world.orange_score, dev)
}

fn main() {
    let mut root = PathBuf::from("..");
    let mut teacher_id = String::from("glaze-2s-147b");
    let mut opponent_id = String::from("pluto-v1-1s");
    let mut secs = 120.0_f64;
    let mut games = 8usize;
    let mut sigmas: Vec<f32> = vec![0.01, 0.03];
    let mut baselines = true;
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        match a.as_str() {
            "--root" => root = PathBuf::from(args.next().expect("--root <dir>")),
            "--teacher" => teacher_id = args.next().expect("--teacher <id>"),
            "--opponent" => opponent_id = args.next().expect("--opponent <id>"),
            "--secs" => secs = args.next().and_then(|v| v.parse().ok()).expect("--secs <f64>"),
            "--games" => games = args.next().and_then(|v| v.parse().ok()).expect("--games <usize>"),
            "--sigmas" => {
                sigmas = args
                    .next()
                    .expect("--sigmas a,b,c")
                    .split(',')
                    .map(|v| v.parse().expect("sigma must be a float"))
                    .collect();
            }
            "--no-baselines" => baselines = false,
            other => panic!("unknown argument {other}"),
        }
    }
    let acts: HashMap<String, String> = std::fs::read_to_string("results/boss_activations.json")
        .ok()
        .and_then(|s| serde_json::from_str(&s).ok())
        .unwrap_or_default();
    let teacher = load_bot(&root, &teacher_id, &acts).expect("teacher could not be loaded");
    let opponent = load_bot(&root, &opponent_id, &acts).expect("opponent could not be loaded");

    let mut variants = Vec::new();
    if baselines {
        variants.push(Variant::Argmax);
        variants.push(Variant::Equalized);
    }
    for &sigma in &sigmas {
        variants.push(Variant::Smoothed { sigma, n: 8 });
    }
    println!(
        "teacher={teacher_id} (blue, variant) vs opponent={opponent_id} (orange, argmax) | 2v2 raw controls, no envelope | {games} x {secs:.0}s per variant"
    );
    for variant in variants {
        let results: Vec<(u32, u32, Dev)> = std::thread::scope(|scope| {
            let handles: Vec<_> = (0..games)
                .map(|g| {
                    let mut t = teacher.clone();
                    let mut o = opponent.clone();
                    scope.spawn(move || play(&mut t, &mut o, variant, secs, g, 0x5EED_0000 + g as u64))
                })
                .collect();
            handles.into_iter().map(|h| h.join().expect("match thread panicked")).collect()
        });
        let (mut w, mut d, mut l, mut gf, mut ga) = (0, 0, 0, 0, 0);
        let mut dv = Dev::default();
        for (b, o, d1) in &results {
            dv.n += d1.n;
            dv.steer_abs += d1.steer_abs;
            dv.throttle_abs += d1.throttle_abs;
            dv.jump_label += d1.jump_label;
            dv.jump_exec += d1.jump_exec;
            dv.jump_both += d1.jump_both;
            gf += b;
            ga += o;
            match b.cmp(o) {
                std::cmp::Ordering::Greater => w += 1,
                std::cmp::Ordering::Equal => d += 1,
                std::cmp::Ordering::Less => l += 1,
            }
        }
        if dv.n > 0.0 {
            println!(
                "  {variant:?}: {w}W-{d}D-{l}L goals {gf}:{ga} | vs single equalized label: steer mae={:.3} throttle mae={:.3} jump P/R={:.2}/{:.2} (label base {:.1}%, executed {:.1}%)",
                dv.steer_abs / dv.n,
                dv.throttle_abs / dv.n,
                dv.jump_both / dv.jump_exec.max(1.0),
                dv.jump_both / dv.jump_label.max(1.0),
                100.0 * dv.jump_label / dv.n,
                100.0 * dv.jump_exec / dv.n
            );
        } else {
            println!("  {variant:?}: {w}W-{d}D-{l}L goals {gf}:{ga}");
        }
    }
}
