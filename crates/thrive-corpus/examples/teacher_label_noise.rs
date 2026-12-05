//! CPU-only diagnostic: how *predictable* are a corpus teacher's per-step action labels?
//!
//! Plays a headless 2v2 self-match of one corpus bot inside `thrive-sim` (authentic `argmax`
//! control at 15 Hz) and, at every decision, measures
//!   1. the teacher's own decisiveness (top-1 softmax probability, entropy of the 90-way head),
//!   2. temporal chatter (how often the chosen action / steer class / jump flips between steps),
//!   3. sensitivity to tiny observation noise (does the `argmax` label flip when the legacy
//!      observation vector is perturbed by iid Gaussian noise of std `sigma`?).
//!
//! A teacher whose labels flip under imperceptible noise cannot be imitated step-by-step by ANY
//! student, however large: that part of the imitation error is irreducible label noise.
//!
//! Never loads `RequV7/POLICY.lt` through pickle: `requv7-apex` goes through
//! `load_requv7_sanitized_apex` (raw `f32` only, `KS-6` intact).
//!
//! Usage: `cargo run --release -p thrive-corpus --example teacher_label_noise -- \
//!           [--root ..] [--secs 120] [--seed 7] [--ceiling] [--prev-zero] glaze-2s-147b pluto-v1-1s requv7-apex`

use std::collections::HashMap;
use std::path::PathBuf;

use thrive_corpus::actions::{
    ActionMode, NUM_LOOKUP_ACTIONS, decode_continuous_action, decode_discrete_logits,
};
use thrive_corpus::catalog::{discover_corpus, load_requv7_sanitized_apex};
use thrive_corpus::model::{ActivationKind, CorpusModel, PolicyHead};
use thrive_corpus::obs::{LegacyObsState, push_legacy_obs};
use thrive_math::SplitMix64;
use thrive_sim::{CarControls, EventSimWorld, PARITY_DT, SimOutcomeEvent, Team};

const SIGMAS: [f32; 3] = [1.0e-3, 1.0e-2, 3.0e-2];
const CEIL_SIGMAS: [f32; 2] = [1.0e-2, 3.0e-2];
const CEIL_N: usize = 8;
const TICK_SKIP: u64 = 8;

fn class3(v: f32) -> i8 {
    if v > 0.5 {
        1
    } else if v < -0.5 {
        -1
    } else {
        0
    }
}

fn normal(rng: &mut SplitMix64) -> f32 {
    // Box-Muller on two uniform (0, 1] draws.
    let u1 = ((rng.next_u64() >> 11) as f64 + 1.0) / (1u64 << 53) as f64;
    let u2 = ((rng.next_u64() >> 11) as f64) / (1u64 << 53) as f64;
    ((-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()) as f32
}

#[derive(Default)]
struct Stats {
    n: f64,
    top1_sum: f64,
    top1_lt_50: f64,
    top1_lt_80: f64,
    entropy_sum: f64,
    margin_sum: f64,
    eq_steer_gap: f64,
    // temporal chatter (consecutive decisions of the same car, same kickoff)
    pairs: f64,
    t_idx: f64,
    t_steer: f64,
    t_throttle: f64,
    t_jump: f64,
    jump_on: f64,
    // agreement of the single `ContinuousEqualized` label with its noise-averaged (N = 8) mean:
    // the ImitDiag score an IDEAL conditional-mean student would get, per sigma in CEIL_SIGMAS
    c_n: f64,
    c_acc: [[f64; 5]; 2],
    c_mae: [[f64; 5]; 2],
    c_btn_tp: [[f64; 3]; 2],
    c_btn_fp: [[f64; 3]; 2],
    c_btn_fn: [[f64; 3]; 2],
    // dependence of the label on the teacher's OWN previous action (an input the student never sees):
    // same state, `prev_action` zeroed
    z_n: f64,
    z_idx: f64,
    z_acc: [f64; 5],
    z_mae: [f64; 5],
    z_btn: [f64; 3],
    // SOFT marginal target sensitivity: mean |delta| per output and button-threshold (p > 0.5) flips
    m_prev_abs: [f64; 8],
    m_prev_flip: [f64; 3],
    m_noise_abs: [[f64; 8]; 3],
    m_noise_flip: [[f64; 3]; 3],
    m_btn_p: [f64; 3],
    m_btn_over_half: [f64; 3],
    // perturbation sensitivity per sigma
    p_idx: [f64; 3],
    p_steer: [f64; 3],
    p_throttle: [f64; 3],
    p_jump: [f64; 3],
    p_boost: [f64; 3],
}

/// Soft factored target: per-output marginals of the temperature-1 softmax over the 90-row table
/// (`[0..5]` = marginal MEAN of the 5 analog axes, `[5..8]` = marginal probability of the 3 buttons).
fn marginals(lg: &[f32; NUM_LOOKUP_ACTIONS], table: &[[f32; 8]; NUM_LOOKUP_ACTIONS]) -> [f32; 8] {
    let mx = lg.iter().copied().filter(|l| l.is_finite()).fold(f32::NEG_INFINITY, f32::max);
    let mut out = [0.0_f32; 8];
    let mut z = 0.0_f32;
    for (r, &l) in lg.iter().enumerate() {
        if !l.is_finite() {
            continue;
        }
        let p = (l - mx).exp();
        z += p;
        for k in 0..8 {
            out[k] += p * table[r][k];
        }
    }
    for v in &mut out {
        *v /= z.max(1e-12);
    }
    out
}

fn logits90(raw: &[f32]) -> [f32; NUM_LOOKUP_ACTIONS] {
    let mut l = [0.0_f32; NUM_LOOKUP_ACTIONS];
    l.copy_from_slice(&raw[..NUM_LOOKUP_ACTIONS]);
    l
}

fn load_bot(root: &std::path::Path, id: &str, acts: &HashMap<String, String>) -> Option<CorpusModel> {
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

fn run_bot(
    id: &str,
    model: &mut CorpusModel,
    secs: f64,
    seed: u64,
    ceiling: bool,
    prev_zero: bool,
) -> Option<Stats> {
    if !matches!(model.policy_head(), PolicyHead::DiscreteLookup90 { .. }) {
        println!("{id}: native continuous head, skipped (no 90-way logits)");
        return None;
    }
    let table = *model.lookup_table();
    let mut rng = SplitMix64::new(seed);
    let mut world = EventSimWorld::new_standard_match(2);
    world.match_length_secs = secs;
    world.time_remaining = secs;
    let mut kickoff_idx = 0usize;
    world.setup_kickoff(kickoff_idx);

    let ids: Vec<(usize, u32, Team)> = world.cars.iter().enumerate().map(|(i, c)| (i, c.id, c.team)).collect();
    let mut obs_blue = LegacyObsState::default();
    let mut obs_orange = LegacyObsState::default();
    let mut prev_actions: HashMap<u32, [f32; 8]> = HashMap::new();
    let mut last_choice: HashMap<u32, [f32; 8]> = HashMap::new();
    let mut last_idx: HashMap<u32, usize> = HashMap::new();
    let mut controls = vec![CarControls::default(); world.cars.len()];
    let mut st = Stats::default();
    let obs_dim = model.obs_dim;

    let max_ticks = (secs / PARITY_DT).ceil() as u64;
    for tick in 0..max_ticks {
        if tick % TICK_SKIP == 0 {
            let batch = ids.len();
            let mut flat = Vec::with_capacity(batch * obs_dim);
            for &(_, cid, team) in &ids {
                let prev = prev_actions.get(&cid).copied().unwrap_or([0.0; 8]);
                let state = if team == Team::Blue { &mut obs_blue } else { &mut obs_orange };
                push_legacy_obs(model.obs_kind, &world, cid, prev, state, &mut flat);
            }
            let raws = model.infer_raw_batch(batch, &flat);

            // Perturbed copies of the same observations (labels only; never fed back into play).
            let mut pert_marg: Vec<Vec<[f32; 8]>> = Vec::with_capacity(SIGMAS.len());
            let mut pert_idx: Vec<Vec<usize>> = Vec::with_capacity(SIGMAS.len());
            for &sigma in &SIGMAS {
                let noisy: Vec<f32> = flat.iter().map(|&v| v + sigma * normal(&mut rng)).collect();
                let praws = model.infer_raw_batch(batch, &noisy);
                pert_marg.push(praws.iter().map(|r| marginals(&logits90(r), &table)).collect());
                pert_idx.push(praws.iter().map(|r| decode_discrete_logits(&logits90(r), &table).0).collect());
            }

            // Same world state, teacher's own previous action hidden (zeroed). Only meaningful for
            // stateless observation builders (the second build must not advance obs timers).
            let mut zero_rows: Vec<(usize, [f32; 8], [f32; 8])> = Vec::new();
            if prev_zero {
                let mut flat_z = Vec::with_capacity(batch * obs_dim);
                for &(_, cid, team) in &ids {
                    let mut scratch = if team == Team::Blue { obs_blue.clone() } else { obs_orange.clone() };
                    push_legacy_obs(model.obs_kind, &world, cid, [0.0; 8], &mut scratch, &mut flat_z);
                }
                for r in model.infer_raw_batch(batch, &flat_z) {
                    let zl = logits90(&r);
                    let (zi, _, zrow, _) = decode_continuous_action(&zl, &table, 0.85);
                    zero_rows.push((zi, zrow, marginals(&zl, &table)));
                }
            }

            // Noise-averaged ContinuousEqualized label (the ideal mean-regression target).
            let mut ceil_mean: Vec<Vec<[f32; 8]>> = Vec::new();
            if ceiling {
                for &sigma in &CEIL_SIGMAS {
                    let mut acc = vec![[0.0_f32; 8]; batch];
                    for _ in 0..CEIL_N {
                        let noisy: Vec<f32> = flat.iter().map(|&v| v + sigma * normal(&mut rng)).collect();
                        for (b, r) in model.infer_raw_batch(batch, &noisy).iter().enumerate() {
                            let (_, _, row, _) = decode_continuous_action(&logits90(r), &table, 0.85);
                            for k in 0..8 {
                                acc[b][k] += row[k] / CEIL_N as f32;
                            }
                        }
                    }
                    ceil_mean.push(acc);
                }
            }

            for (b, (&(ci, cid, _), raw)) in ids.iter().zip(raws.into_iter()).enumerate() {
                let lg = logits90(&raw);
                let (idx, row, top1) = decode_discrete_logits(&lg, &table);
                let (_, _, cont_row, _) = decode_continuous_action(&lg, &table, 0.85);

                // Decisiveness of the teacher's own 90-way distribution.
                let mx = lg[idx];
                let z: f32 = lg.iter().filter(|l| l.is_finite()).map(|&l| (l - mx).exp()).sum();
                let mut ent = 0.0_f64;
                let mut second = 0.0_f32;
                for (a, &l) in lg.iter().enumerate() {
                    if !l.is_finite() {
                        continue;
                    }
                    let p = (l - mx).exp() / z;
                    if p > 1e-12 {
                        ent -= f64::from(p) * f64::from(p).ln();
                    }
                    if a != idx && p > second {
                        second = p;
                    }
                }
                let m_true = marginals(&lg, &table);
                for k in 0..3 {
                    st.m_btn_p[k] += f64::from(m_true[5 + k]);
                    if m_true[5 + k] > 0.5 {
                        st.m_btn_over_half[k] += 1.0;
                    }
                }
                for (s, pm) in pert_marg.iter().enumerate() {
                    for k in 0..8 {
                        st.m_noise_abs[s][k] += f64::from((pm[b][k] - m_true[k]).abs());
                    }
                    for k in 0..3 {
                        if (pm[b][5 + k] > 0.5) != (m_true[5 + k] > 0.5) {
                            st.m_noise_flip[s][k] += 1.0;
                        }
                    }
                }
                if let Some(&(zi, zrow, zm)) = zero_rows.get(b) {
                    for k in 0..8 {
                        st.m_prev_abs[k] += f64::from((zm[k] - m_true[k]).abs());
                    }
                    for k in 0..3 {
                        if (zm[5 + k] > 0.5) != (m_true[5 + k] > 0.5) {
                            st.m_prev_flip[k] += 1.0;
                        }
                    }
                    st.z_n += 1.0;
                    if zi != idx {
                        st.z_idx += 1.0;
                    }
                    for k in 0..5 {
                        st.z_mae[k] += f64::from((zrow[k] - cont_row[k]).abs());
                        if class3(zrow[k]) == class3(cont_row[k]) {
                            st.z_acc[k] += 1.0;
                        }
                    }
                    for k in 0..3 {
                        if (zrow[5 + k] > 0.5) != (cont_row[5 + k] > 0.5) {
                            st.z_btn[k] += 1.0;
                        }
                    }
                }
                if ceiling {
                    st.c_n += 1.0;
                    for (s, means) in ceil_mean.iter().enumerate() {
                        let m = means[b];
                        for k in 0..5 {
                            st.c_mae[s][k] += f64::from((m[k] - cont_row[k]).abs());
                            if class3(m[k]) == class3(cont_row[k]) {
                                st.c_acc[s][k] += 1.0;
                            }
                        }
                        for k in 0..3 {
                            match (m[5 + k] >= 0.5, cont_row[5 + k] > 0.5) {
                                (true, true) => st.c_btn_tp[s][k] += 1.0,
                                (true, false) => st.c_btn_fp[s][k] += 1.0,
                                (false, true) => st.c_btn_fn[s][k] += 1.0,
                                (false, false) => {}
                            }
                        }
                    }
                }
                st.n += 1.0;
                st.top1_sum += f64::from(top1);
                st.margin_sum += f64::from(top1 - second);
                if top1 < 0.5 {
                    st.top1_lt_50 += 1.0;
                }
                if top1 < 0.8 {
                    st.top1_lt_80 += 1.0;
                }
                st.entropy_sum += ent;
                st.eq_steer_gap += f64::from((cont_row[1] - row[1]).abs());
                if row[5] > 0.5 {
                    st.jump_on += 1.0;
                }

                if let (Some(prow), Some(&pidx)) = (last_choice.get(&cid), last_idx.get(&cid)) {
                    st.pairs += 1.0;
                    if pidx != idx {
                        st.t_idx += 1.0;
                    }
                    if class3(prow[1]) != class3(row[1]) {
                        st.t_steer += 1.0;
                    }
                    if class3(prow[0]) != class3(row[0]) {
                        st.t_throttle += 1.0;
                    }
                    if (prow[5] > 0.5) != (row[5] > 0.5) {
                        st.t_jump += 1.0;
                    }
                }
                last_choice.insert(cid, row);
                last_idx.insert(cid, idx);

                for (s, pidx) in pert_idx.iter().enumerate() {
                    let prow = table[pidx[b]];
                    if pidx[b] != idx {
                        st.p_idx[s] += 1.0;
                    }
                    if class3(prow[1]) != class3(row[1]) {
                        st.p_steer[s] += 1.0;
                    }
                    if class3(prow[0]) != class3(row[0]) {
                        st.p_throttle[s] += 1.0;
                    }
                    if (prow[5] > 0.5) != (row[5] > 0.5) {
                        st.p_jump[s] += 1.0;
                    }
                    if (prow[6] > 0.5) != (row[6] > 0.5) {
                        st.p_boost[s] += 1.0;
                    }
                }

                let dec = model.decode_output(raw, ActionMode::DiscreteArgmax, false);
                prev_actions.insert(cid, dec.rl_action_row);
                controls[ci] = dec.controls;
            }
        }

        let prev_outcomes = world.outcomes.len();
        world.step_fixed_parity_120hz(&controls);
        if world.outcomes[prev_outcomes..].iter().any(|e| matches!(e, SimOutcomeEvent::Goal { .. })) {
            kickoff_idx = kickoff_idx.wrapping_add(1);
            world.setup_kickoff(kickoff_idx);
            obs_blue.reset();
            obs_orange.reset();
            prev_actions.clear();
            last_choice.clear();
            last_idx.clear();
        }
    }
    println!(
        "{id}: obs_dim={obs_dim} decisions={} goals={}:{} sim_secs={:.0}",
        st.n, world.blue_score, world.orange_score, world.time
    );
    Some(st)
}

fn main() {
    let mut root = PathBuf::from("..");
    let mut secs = 120.0_f64;
    let mut seed = 7u64;
    let mut ceiling = false;
    let mut prev_zero = false;
    let mut bots: Vec<String> = Vec::new();
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        match a.as_str() {
            "--root" => root = PathBuf::from(args.next().expect("--root <dir>")),
            "--secs" => secs = args.next().and_then(|v| v.parse().ok()).expect("--secs <f64>"),
            "--seed" => seed = args.next().and_then(|v| v.parse().ok()).expect("--seed <u64>"),
            "--ceiling" => ceiling = true,
            "--prev-zero" => prev_zero = true,
            _ => bots.push(a),
        }
    }
    if bots.is_empty() {
        bots.push("glaze-2s-147b".into());
    }
    let acts: HashMap<String, String> = std::fs::read_to_string("results/boss_activations.json")
        .ok()
        .and_then(|s| serde_json::from_str(&s).ok())
        .unwrap_or_default();

    for id in &bots {
        let Some(mut model) = load_bot(&root, id, &acts) else {
            println!("{id}: could not be loaded from {}", root.display());
            continue;
        };
        let Some(st) = run_bot(id, &mut model, secs, seed, ceiling, prev_zero) else {
            continue;
        };
        let n = st.n.max(1.0);
        let pr = st.pairs.max(1.0);
        println!(
            "  decisiveness : mean top1={:.3} | mean top1-top2 margin={:.3} | top1<0.5: {:.1}% | top1<0.8: {:.1}% | mean entropy={:.3} nats | jump base={:.1}% | mean |steer_equalized - steer_argmax|={:.3}",
            st.top1_sum / n,
            st.margin_sum / n,
            100.0 * st.top1_lt_50 / n,
            100.0 * st.top1_lt_80 / n,
            st.entropy_sum / n,
            100.0 * st.jump_on / n,
            st.eq_steer_gap / n
        );
        println!(
            "  chatter/step : action idx {:.3} | steer class {:.3} | throttle class {:.3} | jump toggle {:.3}",
            st.t_idx / pr,
            st.t_steer / pr,
            st.t_throttle / pr,
            st.t_jump / pr
        );
        let f8 = |a: &[f64; 8], d: f64| a.iter().map(|v| format!("{:.3}", v / d)).collect::<Vec<_>>().join("/");
        let f3 = |a: &[f64; 3], d: f64| a.iter().map(|v| format!("{:.3}", v / d)).collect::<Vec<_>>().join("/");
        println!(
            "  SOFT marginal target: mean P(jump/boost/hb)={} | fraction of steps with P>0.5: {}",
            f3(&st.m_btn_p, n),
            f3(&st.m_btn_over_half, n)
        );
        for (s, sigma) in SIGMAS.iter().enumerate() {
            println!(
                "  SOFT target under obs noise sigma={sigma:<7}: mean|delta| thr/str/pit/yaw/rol/Pjmp/Pbst/Phb={} | P>0.5 flips jmp/bst/hb={}",
                f8(&st.m_noise_abs[s], n),
                f3(&st.m_noise_flip[s], n)
            );
        }
        if st.z_n > 0.0 {
            println!(
                "  SOFT target, prev_action zeroed vs true : mean|delta| thr/str/pit/yaw/rol/Pjmp/Pbst/Phb={} | P>0.5 flips jmp/bst/hb={}",
                f8(&st.m_prev_abs, st.z_n),
                f3(&st.m_prev_flip, st.z_n)
            );
        }
        if st.z_n > 0.0 {
            let acc: Vec<String> = st.z_acc.iter().map(|v| format!("{:.2}", v / st.z_n)).collect();
            let mae: Vec<String> = st.z_mae.iter().map(|v| format!("{:.2}", v / st.z_n)).collect();
            println!(
                "  prev_action zeroed vs true (same state, equalized label): argmax idx changed {:.3} | thr/str/pit/yaw/rol acc={} mae={} | jump flip {:.3} boost flip {:.3} hb flip {:.3}",
                st.z_idx / st.z_n,
                acc.join("/"),
                mae.join("/"),
                st.z_btn[0] / st.z_n,
                st.z_btn[1] / st.z_n,
                st.z_btn[2] / st.z_n
            );
        }
        if st.c_n > 0.0 {
            for (s, sigma) in CEIL_SIGMAS.iter().enumerate() {
                let acc: Vec<String> = st.c_acc[s].iter().map(|v| format!("{:.2}", v / st.c_n)).collect();
                let mae: Vec<String> = st.c_mae[s].iter().map(|v| format!("{:.2}", v / st.c_n)).collect();
                let pr = |k: usize| {
                    let p = st.c_btn_tp[s][k] / (st.c_btn_tp[s][k] + st.c_btn_fp[s][k]).max(1.0);
                    let r = st.c_btn_tp[s][k] / (st.c_btn_tp[s][k] + st.c_btn_fn[s][k]).max(1.0);
                    format!("{p:.2}/{r:.2}")
                };
                println!(
                    "  ideal mean-student ceiling (sigma={sigma}, N={CEIL_N}) vs single equalized label: thr/str/pit/yaw/rol acc={} mae={} | jmp P/R={} bst P/R={} hb P/R={}",
                    acc.join("/"),
                    mae.join("/"),
                    pr(0),
                    pr(1),
                    pr(2)
                );
            }
        }
        for (s, sigma) in SIGMAS.iter().enumerate() {
            println!(
                "  obs noise sigma={sigma:<7} label flips: action idx {:.3} | steer class {:.3} | throttle class {:.3} | jump {:.3} | boost {:.3}",
                st.p_idx[s] / n,
                st.p_steer[s] / n,
                st.p_throttle[s] / n,
                st.p_jump[s] / n,
                st.p_boost[s] / n
            );
        }
    }
}
