//! CPU-only control experiment: can a plain MLP imitate a corpus teacher's per-step labels from
//! the teacher's OWN flat observation, at the data scale the S0 distillation uses?
//!
//! The `thrive` student (entity-token looped transformer) plateaus at steer/throttle mae ~0.2 when
//! imitating `glaze-2s-147b`, and a copy of glaze needs mae <= ~0.1 to stay strong. This example
//! separates two explanations:
//!   * if an MLP on the teacher's observation reaches low held-out error with a few 100k samples,
//!     the teacher's function is learnable and the student's representation is the obstacle;
//!   * if the MLP plateaus at a similar error, per-step behaviour cloning of this teacher is hard for
//!     any student at this data scale.
//!
//! Data: headless 2v2 teacher self-play in `thrive-sim` (`argmax` control, 15 Hz). Label = the
//! `ContinuousEqualized` action (5 analog axes + 3 buttons), the same label S0 trains on.
//!
//! IMPORTANT: `thrive-sim` and an `argmax` teacher are fully deterministic and there are only 5
//! kickoff layouts, so un-noised self-play games are concatenations of the same 5 trajectories and
//! a "held-out" game is a duplicate of training data. Every game therefore gets its own RNG seed
//! and executes a uniformly random table action with probability `--eps` per car per decision (the
//! recorded label is still the teacher's own choice for that state). Held-out games use seeds
//! disjoint from the training games.
//! Variant A hides the teacher's own `prev_action` observation slots (as the student never sees
//! them); variant B leaves them visible.
//!
//! `requv7-apex` is only ever loaded through `load_requv7_sanitized_apex` (`KS-6` intact).
//!
//! Usage: `cargo run --release -p thrive-corpus --example mlp_imitation_control -- \
//!           [--root ..] [--teacher glaze-2s-147b] [--train-games 48] [--test-games 8] [--secs 150] \
//!           [--cache /tmp/ds.bin]`

use std::collections::HashMap;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};

use thrive_corpus::actions::{ActionMode, NUM_LOOKUP_ACTIONS, action_row_to_controls, decode_continuous_action};
use thrive_corpus::catalog::{discover_corpus, load_requv7_sanitized_apex};
use thrive_corpus::model::{ActivationKind, CorpusModel, PolicyHead};
use thrive_corpus::obs::{LegacyObsState, push_legacy_obs};
use thrive_math::SplitMix64;
use thrive_sim::{CarControls, EventSimWorld, PARITY_DT, SimOutcomeEvent, Team};

const TICK_SKIP: u64 = 8;
const N_OUT: usize = 8;
const HIDDEN: [usize; 3] = [512, 512, 512];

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

struct Dataset {
    dim: usize,
    xs: Vec<f32>,
    ys: Vec<[f32; N_OUT]>,
}

impl Dataset {
    fn len(&self) -> usize {
        self.ys.len()
    }
    fn x(&self, i: usize) -> &[f32] {
        &self.xs[i * self.dim..(i + 1) * self.dim]
    }
}

/// One teacher self-play game. Returns `(xs, ys, prev_action slot indices)`.
fn harvest_game(
    teacher: &mut CorpusModel,
    secs: f64,
    kickoff_shift: usize,
    seed: u64,
    eps: f64,
) -> (Vec<f32>, Vec<[f32; N_OUT]>, Vec<usize>) {
    let mut rng = SplitMix64::new(seed);
    let table = *teacher.lookup_table();
    let dim = teacher.obs_dim;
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
    let (mut xs, mut ys) = (Vec::new(), Vec::new());
    let mut prev_slots: Vec<usize> = Vec::new();

    let max_ticks = (secs / PARITY_DT).ceil() as u64;
    for tick in 0..max_ticks {
        if tick % TICK_SKIP == 0 {
            let mut flat = Vec::with_capacity(ids.len() * dim);
            for &(_, cid, team) in &ids {
                let pa = prev.get(&cid).copied().unwrap_or([0.0; 8]);
                let st = if team == Team::Blue { &mut st_blue } else { &mut st_orange };
                // Locate the prev_action slots: same state, prev_action zeroed, on a cloned obs state.
                if pa.iter().any(|v| v.abs() > 0.5) && prev_slots.len() < 8 {
                    let mut scratch = st.clone();
                    let mut zero_obs = Vec::with_capacity(dim);
                    push_legacy_obs(teacher.obs_kind, &world, cid, [0.0; 8], &mut scratch, &mut zero_obs);
                    let mut scratch2 = st.clone();
                    let mut full_obs = Vec::with_capacity(dim);
                    push_legacy_obs(teacher.obs_kind, &world, cid, pa, &mut scratch2, &mut full_obs);
                    for k in 0..dim {
                        if (zero_obs[k] - full_obs[k]).abs() > 1e-6 && !prev_slots.contains(&k) {
                            prev_slots.push(k);
                        }
                    }
                }
                push_legacy_obs(teacher.obs_kind, &world, cid, pa, st, &mut flat);
            }
            let raws = teacher.infer_raw_batch(ids.len(), &flat);
            for (b, (&(ci, cid, _), raw)) in ids.iter().zip(raws.into_iter()).enumerate() {
                let mut lg = [0.0_f32; NUM_LOOKUP_ACTIONS];
                lg.copy_from_slice(&raw[..NUM_LOOKUP_ACTIONS]);
                let (_, _, cont_row, _) = decode_continuous_action(&lg, &table, 0.85);
                xs.extend_from_slice(&flat[b * dim..(b + 1) * dim]);
                ys.push(cont_row);
                let u = (rng.next_u64() >> 11) as f64 / (1u64 << 53) as f64;
                if u < eps {
                    // Exploration noise for trajectory diversity: execute a random table action.
                    let row = table[(rng.next_u64() as usize) % NUM_LOOKUP_ACTIONS];
                    controls[ci] = action_row_to_controls(row);
                    prev.insert(cid, row);
                } else {
                    let d = teacher.decode_output(raw, ActionMode::DiscreteArgmax, false);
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
    prev_slots.sort_unstable();
    (xs, ys, prev_slots)
}

fn harvest(teacher: &CorpusModel, games: usize, secs: f64, seed0: u64, eps: f64) -> (Dataset, Vec<usize>) {
    let results: Vec<_> = std::thread::scope(|scope| {
        let handles: Vec<_> = (0..games)
            .map(|g| {
                let mut t = teacher.clone();
                scope.spawn(move || harvest_game(&mut t, secs, g, seed0 + g as u64, eps))
            })
            .collect();
        handles.into_iter().map(|h| h.join().expect("harvest thread panicked")).collect()
    });
    let mut ds = Dataset {
        dim: teacher.obs_dim,
        xs: Vec::new(),
        ys: Vec::new(),
    };
    let mut slots: Vec<usize> = Vec::new();
    for (xs, ys, ps) in results {
        ds.xs.extend_from_slice(&xs);
        ds.ys.extend_from_slice(&ys);
        for p in ps {
            if !slots.contains(&p) {
                slots.push(p);
            }
        }
    }
    slots.sort_unstable();
    (ds, slots)
}

// ------------------------------------------------------------------------------------------------
// Minimal multi-threaded MLP (ReLU hidden layers, tanh analog outputs, sigmoid buttons) + Adam.
// Weights are stored `[in][out]` so both the forward pass and the weight gradient are axpy loops.
// ------------------------------------------------------------------------------------------------
struct Mlp {
    sizes: Vec<usize>,
    w: Vec<Vec<f32>>,
    b: Vec<Vec<f32>>,
}

struct Scratch {
    acts: Vec<Vec<f32>>,
    delta: Vec<Vec<f32>>,
    gw: Vec<Vec<f32>>,
    gb: Vec<Vec<f32>>,
    loss: f64,
}

fn dot8(a: &[f32], b: &[f32]) -> f32 {
    let mut acc = [0.0_f32; 8];
    let ca = a.chunks_exact(8);
    let cb = b.chunks_exact(8);
    let (ra, rb) = (ca.remainder(), cb.remainder());
    for (x, y) in ca.zip(cb) {
        for k in 0..8 {
            acc[k] += x[k] * y[k];
        }
    }
    let mut s: f32 = acc.iter().sum();
    for (x, y) in ra.iter().zip(rb.iter()) {
        s += x * y;
    }
    s
}

impl Mlp {
    fn new(dim_in: usize, seed: u64) -> Self {
        let mut sizes = vec![dim_in];
        sizes.extend_from_slice(&HIDDEN);
        sizes.push(N_OUT);
        let mut rng = SplitMix64::new(seed);
        let (mut w, mut b) = (Vec::new(), Vec::new());
        for l in 0..sizes.len() - 1 {
            let (ni, no) = (sizes[l], sizes[l + 1]);
            // He-uniform; the output layer starts 10x smaller so tanh/sigmoid outputs begin unsaturated.
            let a = (6.0 / ni as f64).sqrt() * if l + 2 == sizes.len() { 0.1 } else { 1.0 };
            let wl: Vec<f32> = (0..ni * no)
                .map(|_| {
                    let u = (rng.next_u64() >> 11) as f64 / (1u64 << 53) as f64;
                    ((2.0 * u - 1.0) * a) as f32
                })
                .collect();
            w.push(wl);
            b.push(vec![0.0; no]);
        }
        Self { sizes, w, b }
    }

    fn scratch(&self) -> Scratch {
        Scratch {
            acts: self.sizes.iter().map(|&n| vec![0.0; n]).collect(),
            delta: self.sizes.iter().map(|&n| vec![0.0; n]).collect(),
            gw: self.w.iter().map(|w| vec![0.0; w.len()]).collect(),
            gb: self.b.iter().map(|b| vec![0.0; b.len()]).collect(),
            loss: 0.0,
        }
    }

    /// Forward pass; `sc.acts.last()` holds the raw outputs.
    fn forward(&self, x: &[f32], mask: &[usize], sc: &mut Scratch) {
        sc.acts[0].copy_from_slice(x);
        for &m in mask {
            sc.acts[0][m] = 0.0;
        }
        let n_layers = self.w.len();
        for l in 0..n_layers {
            let no = self.sizes[l + 1];
            let (lo, hi) = sc.acts.split_at_mut(l + 1);
            let a_in = &lo[l];
            let z = &mut hi[0];
            z.copy_from_slice(&self.b[l]);
            for (i, &xi) in a_in.iter().enumerate() {
                if xi != 0.0 {
                    let wrow = &self.w[l][i * no..(i + 1) * no];
                    for (zj, &wj) in z.iter_mut().zip(wrow.iter()) {
                        *zj += xi * wj;
                    }
                }
            }
            if l + 1 < n_layers {
                for v in z.iter_mut() {
                    if *v < 0.0 {
                        *v = 0.0;
                    }
                }
            }
        }
    }

    /// Converts raw outputs to predictions: 5 analog in [-1, 1], 3 button probabilities.
    fn predict(raw: &[f32]) -> [f32; N_OUT] {
        let mut p = [0.0_f32; N_OUT];
        for k in 0..5 {
            p[k] = raw[k].tanh();
        }
        for k in 5..N_OUT {
            p[k] = 1.0 / (1.0 + (-raw[k]).exp());
        }
        p
    }

    /// Accumulates the gradient of `sum_k (pred_k - y_k)^2` (analog) + BCE (buttons) for one sample.
    fn backward(&self, y: &[f32; N_OUT], sc: &mut Scratch) {
        let n_layers = self.w.len();
        let p = Self::predict(&sc.acts[n_layers]);
        {
            let d = &mut sc.delta[n_layers];
            for k in 0..5 {
                let e = p[k] - y[k];
                sc.loss += f64::from(e * e);
                d[k] = 2.0 * e * (1.0 - p[k] * p[k]);
            }
            for k in 5..N_OUT {
                let pk = p[k].clamp(1e-6, 1.0 - 1e-6);
                sc.loss -= f64::from(y[k] * pk.ln() + (1.0 - y[k]) * (1.0 - pk).ln());
                d[k] = p[k] - y[k];
            }
        }
        for l in (0..n_layers).rev() {
            let no = self.sizes[l + 1];
            let (dlo, dhi) = sc.delta.split_at_mut(l + 1);
            let d_out = &dhi[0];
            let d_in = &mut dlo[l];
            let a_in = &sc.acts[l];
            for (gb, &d) in sc.gb[l].iter_mut().zip(d_out.iter()) {
                *gb += d;
            }
            for (i, &xi) in a_in.iter().enumerate() {
                if xi != 0.0 {
                    let grow = &mut sc.gw[l][i * no..(i + 1) * no];
                    for (g, &d) in grow.iter_mut().zip(d_out.iter()) {
                        *g += xi * d;
                    }
                }
                if l > 0 {
                    // ReLU derivative of the previous hidden layer (its activation is `a_in`).
                    d_in[i] = if xi > 0.0 {
                        dot8(&self.w[l][i * no..(i + 1) * no], d_out)
                    } else {
                        0.0
                    };
                }
            }
        }
    }
}

#[derive(Default, Clone)]
struct Metrics {
    n: f64,
    abs: [f64; 5],
    acc: [f64; 5],
    tp: [f64; 3],
    fp: [f64; 3],
    fn_: [f64; 3],
    pos: [f64; 3],
}

fn class3(v: f32) -> i8 {
    if v > 0.5 {
        1
    } else if v < -0.5 {
        -1
    } else {
        0
    }
}

impl Metrics {
    fn add(&mut self, p: &[f32; N_OUT], y: &[f32; N_OUT]) {
        self.n += 1.0;
        for k in 0..5 {
            self.abs[k] += f64::from((p[k] - y[k]).abs());
            if class3(p[k]) == class3(y[k]) {
                self.acc[k] += 1.0;
            }
        }
        for k in 0..3 {
            let (pr, yt) = (p[5 + k] >= 0.5, y[5 + k] > 0.5);
            if yt {
                self.pos[k] += 1.0;
            }
            match (pr, yt) {
                (true, true) => self.tp[k] += 1.0,
                (true, false) => self.fp[k] += 1.0,
                (false, true) => self.fn_[k] += 1.0,
                (false, false) => {}
            }
        }
    }
    fn merge(&mut self, o: &Metrics) {
        self.n += o.n;
        for k in 0..5 {
            self.abs[k] += o.abs[k];
            self.acc[k] += o.acc[k];
        }
        for k in 0..3 {
            self.tp[k] += o.tp[k];
            self.fp[k] += o.fp[k];
            self.fn_[k] += o.fn_[k];
            self.pos[k] += o.pos[k];
        }
    }
    fn line(&self) -> String {
        let n = self.n.max(1.0);
        let acc: Vec<String> = self.acc.iter().map(|v| format!("{:.2}", v / n)).collect();
        let mae: Vec<String> = self.abs.iter().map(|v| format!("{:.3}", v / n)).collect();
        let mut s = format!("thr/str/pit/yaw/rol acc={} mae={}", acc.join("/"), mae.join("/"));
        for (k, name) in ["jmp", "bst", "hb"].iter().enumerate() {
            let pr = self.tp[k] / (self.tp[k] + self.fp[k]).max(1.0);
            let rc = self.tp[k] / (self.tp[k] + self.fn_[k]).max(1.0);
            s.push_str(&format!(" {name} P/R={pr:.2}/{rc:.2}({:.1}%)", 100.0 * self.pos[k] / n));
        }
        s
    }
}

fn evaluate(mlp: &Mlp, ds: &Dataset, limit: usize, mask: &[usize], threads: usize) -> Metrics {
    let n = ds.len().min(limit);
    let chunk = n.div_ceil(threads.max(1)).max(1);
    let parts: Vec<Metrics> = std::thread::scope(|scope| {
        let handles: Vec<_> = (0..n)
            .step_by(chunk)
            .map(|start| {
                scope.spawn(move || {
                    let mut sc = mlp.scratch();
                    let mut m = Metrics::default();
                    for i in start..(start + chunk).min(n) {
                        mlp.forward(ds.x(i), mask, &mut sc);
                        let p = Mlp::predict(&sc.acts[mlp.w.len()]);
                        m.add(&p, &ds.ys[i]);
                    }
                    m
                })
            })
            .collect();
        handles.into_iter().map(|h| h.join().expect("eval thread panicked")).collect()
    });
    let mut total = Metrics::default();
    for p in &parts {
        total.merge(p);
    }
    total
}

/// Trains a fresh MLP on the first `n_train` samples for `sample_steps` sample-gradients.
#[allow(clippy::too_many_arguments)]
fn train(
    train: &Dataset,
    test: &Dataset,
    n_train: usize,
    sample_steps: usize,
    mask: &[usize],
    threads: usize,
    seed: u64,
    tag: &str,
) {
    let t0 = std::time::Instant::now();
    let n_train = n_train.min(train.len());
    let batch = 1024usize;
    let steps = (sample_steps / batch).max(1);
    let mut mlp = Mlp::new(train.dim, seed);
    let mut scratches: Vec<Scratch> = (0..threads).map(|_| mlp.scratch()).collect();
    let mut m: Vec<Vec<f32>> = mlp.w.iter().map(|w| vec![0.0; w.len()]).collect();
    let mut v: Vec<Vec<f32>> = mlp.w.iter().map(|w| vec![0.0; w.len()]).collect();
    let mut mb: Vec<Vec<f32>> = mlp.b.iter().map(|b| vec![0.0; b.len()]).collect();
    let mut vb: Vec<Vec<f32>> = mlp.b.iter().map(|b| vec![0.0; b.len()]).collect();
    let mut rng = SplitMix64::new(seed ^ 0xDA7A);
    let mut perm: Vec<u32> = (0..n_train as u32).collect();
    let mut cursor = n_train;
    let (b1, b2, eps) = (0.9_f32, 0.999_f32, 1e-8_f32);
    let mut loss_acc = 0.0_f64;
    let mut loss_cnt = 0usize;

    for step in 0..steps {
        if cursor + batch > n_train {
            for i in (1..n_train).rev() {
                let j = (rng.next_u64() as usize) % (i + 1);
                perm.swap(i, j);
            }
            cursor = 0;
        }
        let idx = &perm[cursor..(cursor + batch).min(n_train)];
        cursor += batch;
        let chunk = idx.len().div_ceil(threads).max(1);
        let mlp_ref = &mlp;
        std::thread::scope(|scope| {
            for (sc, part) in scratches.iter_mut().zip(idx.chunks(chunk)) {
                scope.spawn(move || {
                    for g in sc.gw.iter_mut() {
                        g.fill(0.0);
                    }
                    for g in sc.gb.iter_mut() {
                        g.fill(0.0);
                    }
                    sc.loss = 0.0;
                    for &i in part {
                        mlp_ref.forward(train.x(i as usize), mask, sc);
                        mlp_ref.backward(&train.ys[i as usize], sc);
                    }
                });
            }
        });
        let used = idx.chunks(chunk).count();
        let inv = 1.0 / idx.len() as f32;
        // Learning-rate schedule: 1e-3 for 60% of the run, 3e-4 to 85%, then 1e-4.
        let frac = step as f32 / steps as f32;
        let lr = if frac < 0.60 {
            1.0e-3
        } else if frac < 0.85 {
            3.0e-4
        } else {
            1.0e-4
        };
        let t = (step + 1) as i32;
        let corr = lr * (1.0 - b2.powi(t)).sqrt() / (1.0 - b1.powi(t));
        for l in 0..mlp.w.len() {
            for k in 0..mlp.w[l].len() {
                let mut g = 0.0_f32;
                for sc in scratches.iter().take(used) {
                    g += sc.gw[l][k];
                }
                g *= inv;
                m[l][k] = b1 * m[l][k] + (1.0 - b1) * g;
                v[l][k] = b2 * v[l][k] + (1.0 - b2) * g * g;
                mlp.w[l][k] -= corr * m[l][k] / (v[l][k].sqrt() + eps);
            }
            for k in 0..mlp.b[l].len() {
                let mut g = 0.0_f32;
                for sc in scratches.iter().take(used) {
                    g += sc.gb[l][k];
                }
                g *= inv;
                mb[l][k] = b1 * mb[l][k] + (1.0 - b1) * g;
                vb[l][k] = b2 * vb[l][k] + (1.0 - b2) * g * g;
                mlp.b[l][k] -= corr * mb[l][k] / (vb[l][k].sqrt() + eps);
            }
        }
        loss_acc += scratches.iter().take(used).map(|s| s.loss).sum::<f64>() / idx.len() as f64;
        loss_cnt += 1;
        if (step + 1) % (steps / 4).max(1) == 0 || step + 1 == steps {
            let te = evaluate(&mlp, test, usize::MAX, mask, threads);
            println!(
                "  [{tag} N={n_train}] step {}/{} ({:.1} epochs) loss={:.3} | held-out {} | {:.0}s",
                step + 1,
                steps,
                ((step + 1) * batch) as f64 / n_train as f64,
                loss_acc / loss_cnt.max(1) as f64,
                te.line(),
                t0.elapsed().as_secs_f64()
            );
            let _ = std::io::stdout().flush();
            loss_acc = 0.0;
            loss_cnt = 0;
        }
    }
    let tr = evaluate(&mlp, train, 20_000.min(n_train), mask, threads);
    println!("  [{tag} N={n_train}] final train-subset {}", tr.line());
    let _ = std::io::stdout().flush();
}

fn save_cache(path: &Path, tr: &Dataset, te: &Dataset, slots: &[usize]) -> std::io::Result<()> {
    let mut f = std::io::BufWriter::new(std::fs::File::create(path)?);
    let hdr = [tr.dim as u64, tr.len() as u64, te.len() as u64, slots.len() as u64];
    for h in hdr {
        f.write_all(&h.to_le_bytes())?;
    }
    for &s in slots {
        f.write_all(&(s as u64).to_le_bytes())?;
    }
    for ds in [tr, te] {
        for v in &ds.xs {
            f.write_all(&v.to_le_bytes())?;
        }
        for y in &ds.ys {
            for v in y {
                f.write_all(&v.to_le_bytes())?;
            }
        }
    }
    f.flush()
}

fn load_cache(path: &Path) -> std::io::Result<(Dataset, Dataset, Vec<usize>)> {
    let mut f = std::io::BufReader::new(std::fs::File::open(path)?);
    let mut u = [0u8; 8];
    let mut rd_u64 = |f: &mut std::io::BufReader<std::fs::File>| -> std::io::Result<u64> {
        f.read_exact(&mut u)?;
        Ok(u64::from_le_bytes(u))
    };
    let dim = rd_u64(&mut f)? as usize;
    let n_tr = rd_u64(&mut f)? as usize;
    let n_te = rd_u64(&mut f)? as usize;
    let n_sl = rd_u64(&mut f)? as usize;
    let mut slots = Vec::with_capacity(n_sl);
    for _ in 0..n_sl {
        slots.push(rd_u64(&mut f)? as usize);
    }
    let mut read_ds = |n: usize| -> std::io::Result<Dataset> {
        let mut raw = vec![0u8; n * dim * 4];
        f.read_exact(&mut raw)?;
        let xs: Vec<f32> = raw.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        let mut rawy = vec![0u8; n * N_OUT * 4];
        f.read_exact(&mut rawy)?;
        let flat: Vec<f32> = rawy.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        let ys: Vec<[f32; N_OUT]> = flat
            .chunks_exact(N_OUT)
            .map(|c| {
                let mut a = [0.0_f32; N_OUT];
                a.copy_from_slice(c);
                a
            })
            .collect();
        Ok(Dataset { dim, xs, ys })
    };
    let tr = read_ds(n_tr)?;
    let te = read_ds(n_te)?;
    Ok((tr, te, slots))
}

fn main() {
    let mut root = PathBuf::from("..");
    let mut teacher_id = String::from("glaze-2s-147b");
    let mut train_games = 48usize;
    let mut test_games = 8usize;
    let mut secs = 150.0_f64;
    let mut cache: Option<PathBuf> = None;
    let mut threads = 14usize;
    let mut step_scale = 1.0_f64;
    let mut eps = 0.05_f64;
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        match a.as_str() {
            "--root" => root = PathBuf::from(args.next().expect("--root <dir>")),
            "--teacher" => teacher_id = args.next().expect("--teacher <id>"),
            "--train-games" => train_games = args.next().and_then(|v| v.parse().ok()).expect("--train-games <n>"),
            "--test-games" => test_games = args.next().and_then(|v| v.parse().ok()).expect("--test-games <n>"),
            "--secs" => secs = args.next().and_then(|v| v.parse().ok()).expect("--secs <f64>"),
            "--threads" => threads = args.next().and_then(|v| v.parse().ok()).expect("--threads <n>"),
            "--cache" => cache = Some(PathBuf::from(args.next().expect("--cache <file>"))),
            "--eps" => eps = args.next().and_then(|v| v.parse().ok()).expect("--eps <f64>"),
            "--step-scale" => step_scale = args.next().and_then(|v| v.parse().ok()).expect("--step-scale <f64>"),
            other => panic!("unknown argument {other}"),
        }
    }

    let (train_ds, test_ds, slots) = match cache.as_ref().filter(|p| p.exists()) {
        Some(p) => {
            let (tr, te, sl) = load_cache(p).expect("failed to read dataset cache");
            println!("loaded cached dataset {} (train {}, held-out {})", p.display(), tr.len(), te.len());
            (tr, te, sl)
        }
        None => {
            let acts: HashMap<String, String> = std::fs::read_to_string("results/boss_activations.json")
                .ok()
                .and_then(|s| serde_json::from_str(&s).ok())
                .unwrap_or_default();
            let teacher = load_bot(&root, &teacher_id, &acts).expect("teacher could not be loaded");
            assert!(
                matches!(teacher.policy_head(), PolicyHead::DiscreteLookup90 { .. }),
                "teacher must have a 90-action discrete head"
            );
            let t0 = std::time::Instant::now();
            // Held-out games use RNG seeds disjoint from the training games.
            let (tr, sl) = harvest(&teacher, train_games, secs, 0x7EA0_0000, eps);
            let (te, _) = harvest(&teacher, test_games, secs, 0x7E57_0000, eps);
            println!(
                "harvested {teacher_id} self-play (eps={eps}): train {} samples ({train_games} games), held-out {} ({test_games} games), obs_dim {} in {:.0}s",
                tr.len(),
                te.len(),
                tr.dim,
                t0.elapsed().as_secs_f64()
            );
            if let Some(p) = cache.as_ref() {
                save_cache(p, &tr, &te, &sl).expect("failed to write dataset cache");
            }
            (tr, te, sl)
        }
    };
    println!("prev_action observation slots detected: {slots:?}");
    assert!(
        slots.len() == 8,
        "expected exactly 8 prev_action slots, found {}; the hidden-prev variant would be wrong",
        slots.len()
    );
    // Leakage check: exact-duplicate observations between the held-out and the training set.
    {
        use std::collections::HashSet;
        use std::hash::{Hash, Hasher};
        let key = |x: &[f32]| {
            let mut h = std::collections::hash_map::DefaultHasher::new();
            for v in x {
                v.to_bits().hash(&mut h);
            }
            h.finish()
        };
        let seen: HashSet<u64> = (0..train_ds.len()).map(|i| key(train_ds.x(i))).collect();
        let dup = (0..test_ds.len()).filter(|&i| seen.contains(&key(test_ds.x(i)))).count();
        println!(
            "leakage check: {} distinct training observations of {}; {:.2}% of held-out observations are exact duplicates of a training observation",
            seen.len(),
            train_ds.len(),
            100.0 * dup as f64 / test_ds.len().max(1) as f64
        );
    }
    // Trivial baseline: predict the dataset mean.
    let mut mean = [0.0_f64; N_OUT];
    for y in &train_ds.ys {
        for k in 0..N_OUT {
            mean[k] += f64::from(y[k]);
        }
    }
    let mut base = Metrics::default();
    let mut pm = [0.0_f32; N_OUT];
    for k in 0..N_OUT {
        pm[k] = (mean[k] / train_ds.len() as f64) as f32;
    }
    for y in &test_ds.ys {
        base.add(&pm, y);
    }
    println!("constant-mean baseline on held-out: {}", base.line());
    let _ = std::io::stdout().flush();

    let n = train_ds.len();
    println!("== Variant A: teacher prev_action slots HIDDEN (what the student faces) ==");
    let st = |v: f64| (v * step_scale) as usize;
    train(&train_ds, &test_ds, n / 16, st(1.2e6), &slots, threads, 11, "A hidden-prev");
    train(&train_ds, &test_ds, n / 4, st(2.4e6), &slots, threads, 12, "A hidden-prev");
    train(&train_ds, &test_ds, n, st(4.8e6), &slots, threads, 13, "A hidden-prev");
    println!("== Variant B: teacher prev_action slots VISIBLE ==");
    train(&train_ds, &test_ds, n, st(4.8e6), &[], threads, 14, "B visible-prev");
}
