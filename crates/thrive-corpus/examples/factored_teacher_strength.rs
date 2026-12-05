//! CPU-only diagnostic: how much of a 90-action teacher's playing strength survives when its policy
//! is reduced to what a FACTORED student head (independent per-axis outputs + independent buttons)
//! can express?
//!
//! The teacher's 90-way softmax (temperature 1) is projected onto per-output marginals over the
//! lookup table: for each of the 8 control outputs, `P(value)` summed over table rows. These
//! marginals are smooth functions of the observation (unlike the `argmax` label), so they are the
//! natural soft distillation target for a factored Beta + Bernoulli student. Variants played in
//! headless 2v2 `thrive-sim` (raw controls, no human envelope) against an unmodified `argmax`
//! opponent:
//!
//! - `Argmax`            teacher as deployed (baseline)
//! - `JointSample`       sample the joint 90-way softmax (the stochastic policy the teacher was trained as)
//! - `MargArgmax`        per-output most likely value from the marginals; buttons `P > 0.5`
//! - `MargMean`          per-axis marginal MEAN (analog); buttons `P > 0.5`
//! - `MargMeanSampleBtn` per-axis marginal mean; buttons sampled from their marginal probability
//!
//! In every variant except `JointSample` the teacher's `prev_action` observation is its own `argmax`
//! row (not the executed control); `JointSample` feeds back the sampled row.
//!
//! `requv7-apex` is only ever loaded through `load_requv7_sanitized_apex` (`KS-6` intact).
//!
//! Usage: `cargo run --release -p thrive-corpus --example factored_teacher_strength -- \
//!           [--root ..] [--teacher glaze-2s-147b] [--opponent pluto-v1-1s] [--secs 120] [--games 14]`

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use thrive_corpus::actions::{ActionMode, NUM_LOOKUP_ACTIONS, action_row_to_controls};
use thrive_corpus::catalog::{discover_corpus, load_requv7_sanitized_apex};
use thrive_corpus::model::{ActivationKind, CorpusModel, PolicyHead};
use thrive_corpus::obs::{LegacyObsState, push_legacy_obs};
use thrive_math::SplitMix64;
use thrive_sim::{CarControls, EventSimWorld, PARITY_DT, SimOutcomeEvent, Team};

const TICK_SKIP: u64 = 8;

#[derive(Clone, Copy, Debug, PartialEq)]
enum Variant {
    Argmax,
    JointSample,
    MargArgmax,
    MargMean,
    MargMeanSampleBtn,
}

fn uniform(rng: &mut SplitMix64) -> f32 {
    ((rng.next_u64() >> 11) as f64 / (1u64 << 53) as f64) as f32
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

#[derive(Default, Clone, Copy)]
struct Usage {
    n: f64,
    jump: f64,
    boost: f64,
    abs_steer: f64,
    p_jump_sum: f64,
    top1: f64,
}

/// One decision of the blue teacher variant. Returns `(controls, prev_action_row_for_next_obs)`.
fn decide(
    table: &[[f32; 8]; NUM_LOOKUP_ACTIONS],
    raw: &[f32],
    variant: Variant,
    rng: &mut SplitMix64,
    usage: &mut Usage,
) -> (CarControls, [f32; 8]) {
    // Softmax (temperature 1) over finite logits.
    let mut best = 0usize;
    let mut mx = f32::NEG_INFINITY;
    for (a, &l) in raw[..NUM_LOOKUP_ACTIONS].iter().enumerate() {
        if l.is_finite() && l > mx {
            mx = l;
            best = a;
        }
    }
    let mut p = [0.0_f32; NUM_LOOKUP_ACTIONS];
    let mut z = 0.0_f32;
    for (a, &l) in raw[..NUM_LOOKUP_ACTIONS].iter().enumerate() {
        if l.is_finite() {
            p[a] = (l - mx).exp();
            z += p[a];
        }
    }
    for v in &mut p {
        *v /= z.max(1e-12);
    }

    // Per-output marginals over the table: 5 analog axes in {-1, 0, +1}, 3 buttons in {0, 1}.
    let mut axis_p = [[0.0_f32; 3]; 5];
    let mut axis_mean = [0.0_f32; 5];
    let mut btn_p = [0.0_f32; 3];
    for (r, row) in table.iter().enumerate() {
        for k in 0..5 {
            let bin = if row[k] < -0.5 {
                0
            } else if row[k] > 0.5 {
                2
            } else {
                1
            };
            axis_p[k][bin] += p[r];
            axis_mean[k] += p[r] * row[k];
        }
        for k in 0..3 {
            if row[5 + k] > 0.5 {
                btn_p[k] += p[r];
            }
        }
    }

    let argmax_row = table[best];
    let (row, prev) = match variant {
        Variant::Argmax => (argmax_row, argmax_row),
        Variant::JointSample => {
            let u = uniform(rng);
            let mut acc = 0.0_f32;
            let mut pick = best;
            for (r, &pr) in p.iter().enumerate() {
                acc += pr;
                if u < acc {
                    pick = r;
                    break;
                }
            }
            (table[pick], table[pick])
        }
        Variant::MargArgmax | Variant::MargMean | Variant::MargMeanSampleBtn => {
            let mut row = [0.0_f32; 8];
            for k in 0..5 {
                row[k] = if variant == Variant::MargArgmax {
                    let ap = axis_p[k];
                    if ap[0] >= ap[1] && ap[0] >= ap[2] {
                        -1.0
                    } else if ap[2] >= ap[1] {
                        1.0
                    } else {
                        0.0
                    }
                } else {
                    axis_mean[k].clamp(-1.0, 1.0)
                };
            }
            for k in 0..3 {
                let on = if variant == Variant::MargMeanSampleBtn {
                    uniform(rng) < btn_p[k]
                } else {
                    btn_p[k] > 0.5
                };
                row[5 + k] = if on { 1.0 } else { 0.0 };
            }
            (row, argmax_row)
        }
    };

    usage.n += 1.0;
    usage.top1 += f64::from(p[best]);
    usage.p_jump_sum += f64::from(btn_p[0]);
    usage.abs_steer += f64::from(row[1].abs());
    if row[5] > 0.5 {
        usage.jump += 1.0;
    }
    if row[6] > 0.5 {
        usage.boost += 1.0;
    }
    (action_row_to_controls(row), prev)
}

/// Returns `(blue_goals, orange_goals, usage)`.
fn play(
    teacher: &mut CorpusModel,
    opponent: &mut CorpusModel,
    variant: Variant,
    secs: f64,
    kickoff_shift: usize,
    seed: u64,
) -> (u32, u32, Usage) {
    let table = *teacher.lookup_table();
    let mut rng = SplitMix64::new(seed);
    let mut usage = Usage::default();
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
                let pa = prev.get(&cid).copied().unwrap_or([0.0; 8]);
                let mut obs = Vec::new();
                if team == Team::Blue {
                    push_legacy_obs(teacher.obs_kind, &world, cid, pa, &mut st_blue, &mut obs);
                    let raw = teacher.infer_raw(&obs);
                    let (ctrl, row) = decide(&table, &raw, variant, &mut rng, &mut usage);
                    controls[ci] = ctrl;
                    prev.insert(cid, row);
                } else {
                    push_legacy_obs(opponent.obs_kind, &world, cid, pa, &mut st_orange, &mut obs);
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
    (world.blue_score, world.orange_score, usage)
}

fn main() {
    let mut root = PathBuf::from("..");
    let mut teacher_id = String::from("glaze-2s-147b");
    let mut opponent_id = String::from("pluto-v1-1s");
    let mut secs = 120.0_f64;
    let mut games = 14usize;
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        match a.as_str() {
            "--root" => root = PathBuf::from(args.next().expect("--root <dir>")),
            "--teacher" => teacher_id = args.next().expect("--teacher <id>"),
            "--opponent" => opponent_id = args.next().expect("--opponent <id>"),
            "--secs" => secs = args.next().and_then(|v| v.parse().ok()).expect("--secs <f64>"),
            "--games" => games = args.next().and_then(|v| v.parse().ok()).expect("--games <usize>"),
            other => panic!("unknown argument {other}"),
        }
    }
    let acts: HashMap<String, String> = std::fs::read_to_string("results/boss_activations.json")
        .ok()
        .and_then(|s| serde_json::from_str(&s).ok())
        .unwrap_or_default();
    let teacher = load_bot(&root, &teacher_id, &acts).expect("teacher could not be loaded");
    let opponent = load_bot(&root, &opponent_id, &acts).expect("opponent could not be loaded");
    assert!(
        matches!(teacher.policy_head(), PolicyHead::DiscreteLookup90 { .. }),
        "teacher must have a 90-action discrete head"
    );
    assert!(
        matches!(opponent.policy_head(), PolicyHead::DiscreteLookup90 { .. }),
        "opponent must have a 90-action discrete head"
    );

    let variants = [
        Variant::Argmax,
        Variant::JointSample,
        Variant::MargArgmax,
        Variant::MargMean,
        Variant::MargMeanSampleBtn,
    ];
    println!(
        "teacher={teacher_id} (blue, variant) vs opponent={opponent_id} (orange, argmax) | 2v2 raw controls, no envelope | {games} x {secs:.0}s per variant"
    );
    for variant in variants {
        let results: Vec<(u32, u32, Usage)> = std::thread::scope(|scope| {
            let handles: Vec<_> = (0..games)
                .map(|g| {
                    let mut t = teacher.clone();
                    let mut o = opponent.clone();
                    scope.spawn(move || play(&mut t, &mut o, variant, secs, g, 0xFAC7_0000 + g as u64))
                })
                .collect();
            handles.into_iter().map(|h| h.join().expect("match thread panicked")).collect()
        });
        let (mut w, mut d, mut l, mut gf, mut ga) = (0, 0, 0, 0, 0);
        let mut u = Usage::default();
        for (b, o, us) in &results {
            gf += b;
            ga += o;
            match b.cmp(o) {
                std::cmp::Ordering::Greater => w += 1,
                std::cmp::Ordering::Equal => d += 1,
                std::cmp::Ordering::Less => l += 1,
            }
            u.n += us.n;
            u.jump += us.jump;
            u.boost += us.boost;
            u.abs_steer += us.abs_steer;
            u.p_jump_sum += us.p_jump_sum;
            u.top1 += us.top1;
        }
        let n = u.n.max(1.0);
        println!(
            "  {:<18} {w}W-{d}D-{l}L goals {gf}:{ga} | executed jump={:.1}% boost={:.1}% mean|steer|={:.2} | teacher mean P(jump)={:.3} mean top1={:.3}",
            format!("{variant:?}"),
            100.0 * u.jump / n,
            100.0 * u.boost / n,
            u.abs_steer / n,
            u.p_jump_sum / n,
            u.top1 / n
        );
    }
}
