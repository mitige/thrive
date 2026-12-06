//! GPU `ro_slater_step` / `ro_apply_slater_rewards` vs the CPU reference in `crate::slater`.
//!
//! Arena 0 replays the scripted pass → backboard → rebound → second touch → goal chain; all other
//! arenas run a seeded random process (1v1/2v2/3v3, demolitions, wall reflections that flip the
//! ball's y-velocity at the back wall, random touches, goals and horizon resets). Every step
//! compares per-car outputs and the full serialized state; counters are compared at the end.

use thrive_cuda::CudaEnv;
use thrive_math::SplitMix64;

use super::kernels::{GpuRolloutOps, SlaterKernelInputs};
use crate::slater::*;

const CS_STRIDE: usize = 16;
const CE_STRIDE: usize = 8;
const CF_ON_GROUND: u32 = 1 << 0;
const CF_IS_DEMOLISHED: u32 = 1 << 12;
const CF_ACTIVE: u32 = 1 << 13;

struct HostArenas {
    prev_kick: Vec<u32>,
    kick: Vec<u32>,
    match_done: Vec<u32>,
    goal: Vec<i32>,
    prev_touch: Vec<i32>,
    last_touch: Vec<i32>,
    prev_ball_pv: Vec<f32>,
    ball_pos: Vec<f32>,
    ball_vel: Vec<f32>,
    car_pos: Vec<f32>,
    car_vel: Vec<f32>,
    car_rot: Vec<f32>,
    car_scalars: Vec<f32>,
    car_flags: Vec<u32>,
    car_events: Vec<f32>,
    learner: Vec<u32>,
}

impl HostArenas {
    fn new(n: usize) -> Self {
        Self {
            prev_kick: vec![0; n],
            kick: vec![0; n],
            match_done: vec![0; n],
            goal: vec![0; n],
            prev_touch: vec![-1; n],
            last_touch: vec![-1; n],
            prev_ball_pv: vec![0.0; n * 6],
            ball_pos: vec![0.0; n * 3],
            ball_vel: vec![0.0; n * 3],
            car_pos: vec![0.0; n * 18],
            car_vel: vec![0.0; n * 18],
            car_rot: vec![0.0; n * 54],
            car_scalars: vec![0.0; n * 6 * CS_STRIDE],
            car_flags: vec![0; n * 6],
            car_events: vec![0.0; n * 6 * CE_STRIDE],
            learner: vec![0; n * 6],
        }
    }

    /// Write one scripted `SlaterStepInput` into arena `a` (f64 → f32 device precision).
    fn write_input(&mut self, a: usize, inp: &SlaterStepInput, kick: &mut u32) {
        self.prev_kick[a] = *kick;
        if inp.reset {
            *kick += 1;
        }
        self.kick[a] = *kick;
        self.match_done[a] = 0;
        self.goal[a] = inp.goal_event;
        self.prev_touch[a] = inp.prev_touch;
        self.last_touch[a] = inp.last_touch;
        for k in 0..3 {
            self.prev_ball_pv[a * 6 + 3 + k] = inp.prev_ball_vel[k] as f32;
            self.ball_pos[a * 3 + k] = inp.ball_pos[k] as f32;
            self.ball_vel[a * 3 + k] = inp.ball_vel[k] as f32;
        }
        for s in 0..6 {
            let c = a * 6 + s;
            let ci = &inp.cars[s];
            for k in 0..3 {
                self.car_pos[c * 3 + k] = ci.pos[k] as f32;
                self.car_vel[c * 3 + k] = ci.vel[k] as f32;
                self.car_rot[c * 9 + k] = ci.fwd[k] as f32;
            }
            self.car_scalars[c * CS_STRIDE] = ci.boost as f32;
            let mut fl = 0u32;
            if ci.active {
                fl |= CF_ACTIVE;
            }
            if ci.demoed {
                fl |= CF_IS_DEMOLISHED;
            }
            if ci.on_ground {
                fl |= CF_ON_GROUND;
            }
            self.car_flags[c] = fl;
            self.car_events[c * CE_STRIDE] = if ci.touched { 1.0 } else { 0.0 };
            self.learner[c] = 1;
        }
    }

    /// Rebuild the CPU input of arena `a` from the device-precision arrays.
    fn read_input(&self, a: usize, tick_skip: i32) -> (SlaterStepInput, [bool; 6]) {
        let mut inp = SlaterStepInput { tick_skip, ..Default::default() };
        let f = |x: f32| x as f64;
        for k in 0..3 {
            inp.prev_ball_vel[k] = f(self.prev_ball_pv[a * 6 + 3 + k]);
            inp.ball_pos[k] = f(self.ball_pos[a * 3 + k]);
            inp.ball_vel[k] = f(self.ball_vel[a * 3 + k]);
        }
        inp.goal_event = self.goal[a];
        inp.reset = self.kick[a] != self.prev_kick[a] || self.goal[a] != 0 || self.match_done[a] != 0;
        inp.last_touch = self.last_touch[a];
        inp.prev_touch = self.prev_touch[a];
        let mut learner = [false; 6];
        for s in 0..6 {
            let c = a * 6 + s;
            let fl = self.car_flags[c];
            let ci = &mut inp.cars[s];
            ci.active = fl & CF_ACTIVE != 0;
            ci.demoed = fl & CF_IS_DEMOLISHED != 0;
            ci.on_ground = fl & CF_ON_GROUND != 0;
            ci.touched = self.car_events[c * CE_STRIDE] > 0.5;
            for k in 0..3 {
                ci.pos[k] = f(self.car_pos[c * 3 + k]);
                ci.vel[k] = f(self.car_vel[c * 3 + k]);
                ci.fwd[k] = f(self.car_rot[c * 9 + k]);
            }
            ci.boost = f(self.car_scalars[c * CS_STRIDE]);
            learner[s] = self.learner[c] != 0;
        }
        (inp, learner)
    }
}

/// Seeded random arena process with enough structure to drive every Slater state machine.
struct RandArena {
    team_size: usize,
    bp: [f32; 3],
    bv: [f32; 3],
    cars: [([f32; 3], [f32; 3], bool); 6],
    kick: u32,
    last_touch: i32,
}

fn rf(rng: &mut SplitMix64, lo: f32, hi: f32) -> f32 {
    lo + (hi - lo) * rng.next_f32()
}

impl RandArena {
    fn new(rng: &mut SplitMix64, team_size: usize) -> Self {
        let mut a = Self {
            team_size,
            bp: [0.0, 0.0, 93.0],
            bv: [0.0; 3],
            cars: [([0.0; 3], [0.0; 3], true); 6],
            kick: 0,
            last_touch: -1,
        };
        a.respawn(rng);
        a
    }

    fn respawn(&mut self, rng: &mut SplitMix64) {
        self.bp = [rf(rng, -3000.0, 3000.0), rf(rng, -4500.0, 4500.0), rf(rng, 93.0, 1800.0)];
        self.bv = [rf(rng, -1500.0, 1500.0), rf(rng, -2500.0, 2500.0), rf(rng, -800.0, 800.0)];
        for c in self.cars.iter_mut() {
            c.0 = [rf(rng, -3500.0, 3500.0), rf(rng, -4900.0, 4900.0), rf(rng, 17.0, 1600.0)];
            c.1 = [rf(rng, -2000.0, 2000.0), rf(rng, -2000.0, 2000.0), rf(rng, -600.0, 1200.0)];
            c.2 = rng.next_f32() < 0.5;
            if c.2 {
                c.0[2] = 17.0;
            }
        }
        self.last_touch = -1;
    }

    fn step(&mut self, rng: &mut SplitMix64, host: &mut HostArenas, a: usize) {
        let dt = 8.0 / 120.0;
        host.prev_kick[a] = self.kick;
        host.prev_touch[a] = self.last_touch;
        for k in 0..3 {
            host.prev_ball_pv[a * 6 + k] = self.bp[k];
            host.prev_ball_pv[a * 6 + 3 + k] = self.bv[k];
        }
        // Ball: occasional re-kick (biased toward the y-walls to produce backboard rebounds).
        if rng.next_f32() < 0.25 {
            let toward = if self.bp[1] > 0.0 { 1.0 } else { -1.0 };
            self.bv = [
                rf(rng, -1500.0, 1500.0),
                toward * rf(rng, -800.0, 3200.0),
                rf(rng, -400.0, 1400.0),
            ];
        }
        for k in 0..3 {
            self.bp[k] += self.bv[k] * dt;
        }
        if self.bp[1].abs() > 5050.0 {
            self.bp[1] = 5050.0f32.copysign(self.bp[1]);
            self.bv[1] = -0.6 * self.bv[1];
        }
        if self.bp[0].abs() > 4000.0 {
            self.bp[0] = 4000.0f32.copysign(self.bp[0]);
            self.bv[0] = -0.6 * self.bv[0];
        }
        if self.bp[2] < 93.0 {
            self.bp[2] = 93.0;
            self.bv[2] = self.bv[2].abs() * 0.6;
        }
        if self.bp[2] > 1950.0 {
            self.bp[2] = 1950.0;
            self.bv[2] = -self.bv[2].abs() * 0.6;
        }
        // Cars: drift toward the ball with noise.
        let mut touched = [false; 6];
        for s in 0..6 {
            let active = (s % 3) < self.team_size;
            let c = &mut self.cars[s];
            if rng.next_f32() < 0.3 {
                let to = [self.bp[0] - c.0[0], self.bp[1] - c.0[1], self.bp[2] - c.0[2]];
                let l = (to[0] * to[0] + to[1] * to[1] + to[2] * to[2]).sqrt().max(1.0);
                let spd = rf(rng, 300.0, 2300.0);
                c.1 = [to[0] / l * spd, to[1] / l * spd, to[2] / l * spd + rf(rng, -300.0, 300.0)];
                c.2 = rng.next_f32() < 0.55;
            }
            for k in 0..3 {
                c.0[k] += c.1[k] * dt;
            }
            c.0[0] = c.0[0].clamp(-4000.0, 4000.0);
            c.0[1] = c.0[1].clamp(-5100.0, 5100.0);
            c.0[2] = if c.2 { 17.0 } else { c.0[2].clamp(30.0, 1950.0) };
            let d = ((self.bp[0] - c.0[0]).powi(2) + (self.bp[1] - c.0[1]).powi(2) + (self.bp[2] - c.0[2]).powi(2)).sqrt();
            touched[s] = active && (d < 600.0 && rng.next_f32() < 0.5 || rng.next_f32() < 0.04);
        }
        let touchers: Vec<usize> = (0..6).filter(|&s| touched[s]).collect();
        if !touchers.is_empty() {
            self.last_touch = touchers[(rng.next_u64() % touchers.len() as u64) as usize] as i32;
        }
        // Episode events.
        let r = rng.next_f32();
        let mut goal = 0i32;
        let mut reset = false;
        if r < 0.012 {
            goal = if rng.next_f32() < 0.5 { 1 } else { -1 };
            reset = true;
        } else if r < 0.016 {
            reset = true;
        }
        host.goal[a] = goal;
        host.match_done[a] = 0;
        if reset {
            self.kick += 1;
        }
        host.kick[a] = self.kick;
        host.last_touch[a] = if reset { -1 } else { self.last_touch };
        for k in 0..3 {
            host.ball_pos[a * 3 + k] = self.bp[k];
            host.ball_vel[a * 3 + k] = self.bv[k];
        }
        for s in 0..6 {
            let cidx = a * 6 + s;
            let c = &self.cars[s];
            let active = (s % 3) < self.team_size;
            for k in 0..3 {
                host.car_pos[cidx * 3 + k] = c.0[k];
                host.car_vel[cidx * 3 + k] = c.1[k];
            }
            let vl = (c.1[0] * c.1[0] + c.1[1] * c.1[1] + c.1[2] * c.1[2]).sqrt().max(1.0);
            let jitter = [rf(rng, -0.3, 0.3), rf(rng, -0.3, 0.3), rf(rng, -0.2, 0.2)];
            let fw = [c.1[0] / vl + jitter[0], c.1[1] / vl + jitter[1], c.1[2] / vl + jitter[2]];
            let fl = (fw[0] * fw[0] + fw[1] * fw[1] + fw[2] * fw[2]).sqrt().max(1e-3);
            for k in 0..3 {
                host.car_rot[cidx * 9 + k] = fw[k] / fl;
            }
            host.car_scalars[cidx * CS_STRIDE] = rf(rng, 0.0, 100.0);
            let mut flg = 0u32;
            if active {
                flg |= CF_ACTIVE;
                if rng.next_f32() < 0.03 {
                    flg |= CF_IS_DEMOLISHED;
                }
            }
            if c.2 {
                flg |= CF_ON_GROUND;
            }
            host.car_flags[cidx] = flg;
            host.car_events[cidx * CE_STRIDE] = if touched[s] { 1.0 } else { 0.0 };
        }
        if reset {
            self.respawn(rng);
        }
    }
}

#[test]
fn gpu_slater_step_matches_cpu_reference() {
    let env = CudaEnv::new_required(0).expect("RTX 3060 CUDA");
    let ops = GpuRolloutOps::new(&env).expect("compile gpu_rollout.cu");
    let n = 256usize;
    let steps = 600usize;
    let tick_skip = 8i32;
    let mut rng = SplitMix64::new(0x51A7_E2);
    let mut host = HostArenas::new(n);
    let mut arenas: Vec<RandArena> = (0..n).map(|a| RandArena::new(&mut rng, [2, 2, 2, 1, 3][a % 5])).collect();
    for (i, l) in host.learner.iter_mut().enumerate() {
        *l = if (i / 6) % 4 == 3 { u32::from(i % 6 < 3) } else { 1 };
    }
    let chain = scripted_double_tap_chain();
    let mut chain_kick = 0u32;

    let mut cpu_state = vec![SlaterArenaState::default(); n];
    let mut cpu_cnt = vec![0.0f64; n * SLATER_N_COUNTERS];
    let mut d_state = env.stream.alloc_zeros::<f64>(n * SLATER_ARENA_STRIDE).unwrap();
    let mut d_out = env.stream.alloc_zeros::<f32>(n * 6 * SLATER_OUT_PER_CAR).unwrap();
    let mut d_cnt = env.stream.alloc_zeros::<f32>(n * SLATER_N_COUNTERS).unwrap();
    let mut max_out_err = 0.0f64;
    let mut max_state_err = 0.0f64;
    let mut nonzero_outputs = 0usize;

    for t in 0..steps {
        for a in 0..n {
            if a == 0 && t < chain.len() {
                let inp = chain[t];
                host.write_input(0, &inp, &mut chain_kick);
            } else {
                arenas[a].step(&mut rng, &mut host, a);
            }
        }
        let s = &env.stream;
        let prev_kick = s.clone_htod(&host.prev_kick).unwrap();
        let kick = s.clone_htod(&host.kick).unwrap();
        let match_done = s.clone_htod(&host.match_done).unwrap();
        let goal = s.clone_htod(&host.goal).unwrap();
        let prev_touch = s.clone_htod(&host.prev_touch).unwrap();
        let last_touch = s.clone_htod(&host.last_touch).unwrap();
        let prev_ball_pv = s.clone_htod(&host.prev_ball_pv).unwrap();
        let ball_pos = s.clone_htod(&host.ball_pos).unwrap();
        let ball_vel = s.clone_htod(&host.ball_vel).unwrap();
        let car_pos = s.clone_htod(&host.car_pos).unwrap();
        let car_vel = s.clone_htod(&host.car_vel).unwrap();
        let car_rot = s.clone_htod(&host.car_rot).unwrap();
        let car_scalars = s.clone_htod(&host.car_scalars).unwrap();
        let car_flags = s.clone_htod(&host.car_flags).unwrap();
        let car_events = s.clone_htod(&host.car_events).unwrap();
        let learner = s.clone_htod(&host.learner).unwrap();
        let inp = SlaterKernelInputs {
            prev_kick: &prev_kick,
            kickoff_idx: &kick,
            match_done: &match_done,
            step_goal_event: &goal,
            prev_touch_car: &prev_touch,
            ball_last_touch_car: &last_touch,
            prev_ball_pv: &prev_ball_pv,
            ball_pos: &ball_pos,
            ball_vel: &ball_vel,
            car_pos: &car_pos,
            car_vel: &car_vel,
            car_rot: &car_rot,
            car_scalars: &car_scalars,
            car_flags: &car_flags,
            car_events: &car_events,
            learner_mask: &learner,
        };
        ops.slater_step(&env, n, tick_skip, &inp, &mut d_state, &mut d_out, &mut d_cnt).unwrap();
        let g_out = s.clone_dtoh(&d_out).unwrap();
        let g_state = s.clone_dtoh(&d_state).unwrap();

        for a in 0..n {
            let (cin, lmask) = host.read_input(a, tick_skip);
            let o = slater_step(&mut cpu_state[a], &cin, &lmask);
            for (k, v) in o.counters.iter().enumerate() {
                cpu_cnt[a * SLATER_N_COUNTERS + k] += v;
            }
            for p in 0..6 {
                for k in 0..SLATER_OUT_PER_CAR {
                    let g = g_out[(a * 6 + p) * SLATER_OUT_PER_CAR + k] as f64;
                    let c = o.per_car[p][k];
                    let err = (g - c).abs();
                    if c != 0.0 {
                        nonzero_outputs += 1;
                    }
                    assert!(
                        err <= 1e-5 + 1e-5 * c.abs(),
                        "step {t} arena {a} car {p} out[{k}]: gpu {g} cpu {c}"
                    );
                    max_out_err = max_out_err.max(err);
                }
            }
            let cl = cpu_state[a].to_gpu_layout();
            for (k, &c) in cl.iter().enumerate() {
                let g = g_state[a * SLATER_ARENA_STRIDE + k];
                let err = (g - c).abs();
                assert!(
                    err <= 1e-9 + 1e-9 * c.abs(),
                    "step {t} arena {a} state[{k}]: gpu {g} cpu {c}"
                );
                max_state_err = max_state_err.max(err);
            }
        }
        a0_checks(t, &cpu_state[0]);
    }

    let g_cnt = env.stream.clone_dtoh(&d_cnt).unwrap();
    let mut tot_g = [0.0f64; SLATER_N_COUNTERS];
    let mut tot_c = [0.0f64; SLATER_N_COUNTERS];
    for a in 0..n {
        for k in 0..SLATER_N_COUNTERS {
            tot_g[k] += g_cnt[a * SLATER_N_COUNTERS + k] as f64;
            tot_c[k] += cpu_cnt[a * SLATER_N_COUNTERS + k];
        }
    }
    for k in 0..SLATER_N_COUNTERS {
        let tol = if k < CNT_REWARD_SUM0 { 0.0 } else { 1e-3 * tot_c[k].abs().max(1.0) };
        assert!((tot_g[k] - tot_c[k]).abs() <= tol, "counter {k}: gpu {} cpu {}", tot_g[k], tot_c[k]);
    }
    println!(
        "[slater parity] arenas={n} steps={steps} max|out|err={max_out_err:.3e} max|state|err={max_state_err:.3e} nonzero_outputs={nonzero_outputs}"
    );
    println!(
        "[slater parity] counters: pass_reg={} recv={} dt_start={} dt_setup={} dt_bb={} dt_2nd={} dt_goal={} ae_commit={} ae_touch={} ae_shot={}",
        tot_c[0], tot_c[1], tot_c[2], tot_c[3], tot_c[4], tot_c[5], tot_c[6], tot_c[7], tot_c[8], tot_c[9]
    );
    for k in 0..CNT_REWARD_SUM0 {
        assert!(tot_c[k] > 0.0, "coverage: counter {k} never fired");
    }

    // Apply kernel: stage fade + weights, S2/S3 dense+event, S4 event-only x0.25, other stages 0.
    let w = SlaterWeights::default().as_array();
    let b = n * 6;
    let idx: Vec<i32> = (0..b as i32).collect();
    let d_idx = env.stream.clone_htod(&idx).unwrap();
    let g_out = env.stream.clone_dtoh(&d_out).unwrap();
    for (stage_id, trap, ds, es) in [(4, 0, 1.0f32, 1.0f32), (5, 0, 0.0, 0.25), (6, 0, 0.0, 0.0), (4, 1, 0.0, 0.0)] {
        let base: Vec<f32> = (0..b).map(|i| (i % 7) as f32 * 0.1).collect();
        let mut rh = env.stream.clone_htod(&base).unwrap();
        let mut rg = env.stream.clone_htod(&base).unwrap();
        ops.apply_slater_rewards(&env, &d_idx, b, stage_id, trap, w, &d_out, &mut rh, &mut rg).unwrap();
        let rh_h = env.stream.clone_dtoh(&rh).unwrap();
        let rg_h = env.stream.clone_dtoh(&rg).unwrap();
        for i in 0..b {
            let so = &g_out[i * SLATER_OUT_PER_CAR..(i + 1) * SLATER_OUT_PER_CAR];
            let mut r = 0.0f32;
            for c in 0..SLATER_N_CLASSES {
                r += w[c] * (ds * so[c * 2] + es * so[c * 2 + 1]);
            }
            let expect = base[i] + r;
            assert!((rh_h[i] - expect).abs() < 1e-5, "apply stage {stage_id} trap {trap} agent {i}");
            assert!((rg_h[i] - expect).abs() < 1e-5);
        }
    }
}

/// Milestones of the scripted chain in arena 0 (CPU state after step `t`).
fn a0_checks(t: usize, st: &SlaterArenaState) {
    match t {
        0 => assert!(st.book[1].active && st.dt[1].phase == 1, "pass registered + attempt started"),
        1 => assert_eq!(st.dt[1].phase, 2, "backboard setup"),
        2 => assert_eq!(st.dt[1].phase, 3, "backboard hit"),
        3 => assert_eq!(st.dt[1].phase, 4, "second touch"),
        4 => assert_eq!(st.tick, 0, "goal reset clears state"),
        _ => {}
    }
}

/// Isolated `ro_slater_step` latency at training scale (run with `--ignored`).
#[test]
#[ignore = "benchmark"]
fn bench_slater_step_latency() {
    let env = CudaEnv::new_required(0).expect("RTX 3060 CUDA");
    let ops = GpuRolloutOps::new(&env).expect("compile gpu_rollout.cu");
    for &n in &[384usize, 1024, 2048] {
        let mut rng = SplitMix64::new(7);
        let mut host = HostArenas::new(n);
        let mut arenas: Vec<RandArena> = (0..n).map(|a| RandArena::new(&mut rng, [2, 2, 2, 1, 3][a % 5])).collect();
        host.learner.iter_mut().for_each(|l| *l = 1);
        let mut d_state = env.stream.alloc_zeros::<f64>(n * SLATER_ARENA_STRIDE).unwrap();
        let mut d_out = env.stream.alloc_zeros::<f32>(n * 6 * SLATER_OUT_PER_CAR).unwrap();
        let mut d_cnt = env.stream.alloc_zeros::<f32>(n * SLATER_N_COUNTERS).unwrap();
        let mut best = f64::MAX;
        let mut total = 0.0;
        let reps = 200;
        for r in 0..reps {
            for (a, ar) in arenas.iter_mut().enumerate() {
                ar.step(&mut rng, &mut host, a);
            }
            let s = &env.stream;
            let bufs = (
                s.clone_htod(&host.prev_kick).unwrap(),
                s.clone_htod(&host.kick).unwrap(),
                s.clone_htod(&host.match_done).unwrap(),
                s.clone_htod(&host.goal).unwrap(),
                s.clone_htod(&host.prev_touch).unwrap(),
                s.clone_htod(&host.last_touch).unwrap(),
                s.clone_htod(&host.prev_ball_pv).unwrap(),
                s.clone_htod(&host.ball_pos).unwrap(),
            );
            let bufs2 = (
                s.clone_htod(&host.ball_vel).unwrap(),
                s.clone_htod(&host.car_pos).unwrap(),
                s.clone_htod(&host.car_vel).unwrap(),
                s.clone_htod(&host.car_rot).unwrap(),
                s.clone_htod(&host.car_scalars).unwrap(),
                s.clone_htod(&host.car_flags).unwrap(),
                s.clone_htod(&host.car_events).unwrap(),
                s.clone_htod(&host.learner).unwrap(),
            );
            let inp = SlaterKernelInputs {
                prev_kick: &bufs.0,
                kickoff_idx: &bufs.1,
                match_done: &bufs.2,
                step_goal_event: &bufs.3,
                prev_touch_car: &bufs.4,
                ball_last_touch_car: &bufs.5,
                prev_ball_pv: &bufs.6,
                ball_pos: &bufs.7,
                ball_vel: &bufs2.0,
                car_pos: &bufs2.1,
                car_vel: &bufs2.2,
                car_rot: &bufs2.3,
                car_scalars: &bufs2.4,
                car_flags: &bufs2.5,
                car_events: &bufs2.6,
                learner_mask: &bufs2.7,
            };
            s.synchronize().unwrap();
            let t0 = std::time::Instant::now();
            ops.slater_step(&env, n, 8, &inp, &mut d_state, &mut d_out, &mut d_cnt).unwrap();
            s.synchronize().unwrap();
            let dt = t0.elapsed().as_secs_f64() * 1e3;
            if r >= 10 {
                best = best.min(dt);
                total += dt;
            }
        }
        println!(
            "[slater bench] arenas={n} best={best:.3} ms mean={:.3} ms (launch+sync, {} reps)",
            total / (reps - 10) as f64,
            reps - 10
        );
    }
}
