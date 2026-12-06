//! Exact CPU reference of the five GigaLearn "Naga/Slater" reward classes supplied with the
//! objective (`PassIncentiveNaga`, `SlaterPassing`, `MixedinitiateNaga`,
//! `Mixeddoubletaprewardnaga`, `SlaterspeedAerial`), including the shared receiver pass book.
//!
//! This module is the parity reference for the CUDA kernel `ro_slater_step` in
//! `kernels/gpu_rollout.cu`. Both evaluate one arena serially in GigaLearn order:
//! `PassIncentiveNaga` → `SlaterPassing` (PreStep expiry, then book writes) →
//! `MixedinitiateNaga` (book reads/erase) → `Mixeddoubletaprewardnaga` (book reads) →
//! `SlaterspeedAerial`, each over the active cars in slot order. Arithmetic is `f64` on both sides
//! (the C++ uses `float`; double only removes rounding noise, the formulas are unchanged).
//!
//! Documented deviations forced by the GPU simulator (it teleports to the next kickoff inside the
//! goal tick, so the "ball in the net" state GigaLearn rewards on is never observable):
//! - On a goal step only the explicit goal bonuses are evaluated (`Mixeddoubletaprewardnaga`
//!   `goalReward`; `SlaterspeedAerial`'s goal bonus is unreachable in the original as well because
//!   it requires `ball.z > 1050` in the goal state). Touch/dense terms of that step are 0.
//! - The last toucher at a goal is the unique car that touched during the goal step, otherwise the
//!   lowest scoring-team slot among same-step touchers, otherwise the pre-step last toucher.
//! - Any episode reset (goal, horizon, match end) clears every book/state (GigaLearn `Reset`).
//! - `PasserBook` is write-only in the supplied code, so it is not stored.

pub const SLATER_MAX_CARS: usize = 6;
/// Per-car output: `[dense, event]` for each of the 5 reward classes.
pub const SLATER_OUT_PER_CAR: usize = 10;
pub const SLATER_N_CLASSES: usize = 5;
/// Per-arena event counters (learner cars only on the GPU path).
pub const SLATER_N_COUNTERS: usize = 15;
/// Doubles per car slot in the GPU state buffer (layout documented in `gpu_rollout.cu`).
pub const SLATER_CAR_STRIDE: usize = 40;
/// Doubles per arena in the GPU state buffer: `[tick, pad x7, 6 * SLATER_CAR_STRIDE]`.
pub const SLATER_ARENA_STRIDE: usize = 8 + SLATER_MAX_CARS * SLATER_CAR_STRIDE;

pub const CLS_PASS_INCENTIVE: usize = 0;
pub const CLS_PASSING: usize = 1;
pub const CLS_INITIATE: usize = 2;
pub const CLS_DOUBLE_TAP: usize = 3;
pub const CLS_AERIAL: usize = 4;

/// Counter indices.
pub const CNT_PASS_REGISTERED: usize = 0;
pub const CNT_PASS_RECEIVED: usize = 1;
pub const CNT_DT_STARTED: usize = 2;
pub const CNT_DT_SETUP: usize = 3;
pub const CNT_DT_BACKBOARD: usize = 4;
pub const CNT_DT_SECOND_TOUCH: usize = 5;
pub const CNT_DT_GOAL: usize = 6;
pub const CNT_AERIAL_COMMIT: usize = 7;
pub const CNT_AERIAL_TOUCH: usize = 8;
pub const CNT_AERIAL_SHOT: usize = 9;
/// Counters 10..15: raw (unweighted) per-class reward sums `dense + event`.
pub const CNT_REWARD_SUM0: usize = 10;

const BACK_WALL_Y: f64 = 5120.0;
const CEILING_Z: f64 = 2044.0;
const GOAL_CENTER_Z: f64 = 642.775 / 2.0;
const BALL_MAX_SPEED: f64 = 6000.0;
const CAR_MAX_SPEED: f64 = 2300.0;

const PHASE_WAITING: u8 = 0;
const PHASE_RECEIVING: u8 = 1;
const PHASE_SENT_TO_BACKBOARD: u8 = 2;
const PHASE_WAITING_FOR_REBOUND: u8 = 3;
const PHASE_SECOND_TOUCH: u8 = 4;

type V = [f64; 3];

#[inline]
fn sub(a: V, b: V) -> V {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
#[inline]
fn add(a: V, b: V) -> V {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}
#[inline]
fn scale(a: V, s: f64) -> V {
    [a[0] * s, a[1] * s, a[2] * s]
}
#[inline]
fn dot(a: V, b: V) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
#[inline]
fn len_sq(a: V) -> f64 {
    dot(a, a)
}
#[inline]
fn len(a: V) -> f64 {
    len_sq(a).sqrt()
}
#[inline]
fn clamp(v: f64, lo: f64, hi: f64) -> f64 {
    v.max(lo).min(hi)
}
#[inline]
fn clamp01(v: f64) -> f64 {
    clamp(v, 0.0, 1.0)
}
#[inline]
fn sign_for(orange: bool) -> f64 {
    if orange { -1.0 } else { 1.0 }
}
#[inline]
fn opp_goal(orange: bool) -> V {
    [0.0, sign_for(orange) * BACK_WALL_Y, GOAL_CENTER_Z]
}
#[inline]
fn own_goal(orange: bool) -> V {
    [0.0, -sign_for(orange) * BACK_WALL_Y, GOAL_CENTER_Z]
}
/// `NS_Alignment`: normalize each vector, dot, clamp to [-1, 1]; 0 if either length² < 1.
#[inline]
fn align(a: V, b: V) -> f64 {
    let la2 = len_sq(a);
    let lb2 = len_sq(b);
    if la2 < 1.0 || lb2 < 1.0 {
        return 0.0;
    }
    let la = la2.sqrt();
    let lb = lb2.sqrt();
    let an = [a[0] / la, a[1] / la, a[2] / la];
    let bn = [b[0] / lb, b[1] / lb, b[2] / lb];
    clamp(dot(an, bn), -1.0, 1.0)
}
#[inline]
fn pos_align(a: V, b: V) -> f64 {
    clamp01((align(a, b) + 1.0) * 0.5)
}
#[inline]
fn ball_toward_enemy_goal(bp: V, bv: V, orange: bool, min_speed: f64) -> bool {
    let dir = sub(opp_goal(orange), bp);
    len(bv) > min_speed && align(bv, dir) > 0.35
}
#[inline]
fn offensive_half(p: V, orange: bool) -> bool {
    if orange { p[1] < 0.0 } else { p[1] > 0.0 }
}
#[inline]
fn backboard_ball(bp: V, attacking_orange: bool, y_margin: f64, min_height: f64) -> bool {
    let wall = if attacking_orange { -BACK_WALL_Y } else { BACK_WALL_Y };
    (bp[1] - wall).abs() < y_margin && bp[2] > min_height
}
#[inline]
fn goal_mouth_accuracy(bp: V, bv: V, orange: bool) -> f64 {
    let dir = sub(opp_goal(orange), bp);
    let al = pos_align(bv, dir);
    let moving = clamp01((bv[1] * sign_for(orange) - 250.0) / 1800.0);
    let center = 1.0 - clamp01(bp[0].abs() / 1850.0);
    al * 0.75 + moving * 0.2 + center * 0.05
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct SlaterCarInput {
    pub active: bool,
    pub demoed: bool,
    pub on_ground: bool,
    pub touched: bool,
    pub pos: V,
    pub vel: V,
    pub fwd: V,
    /// RocketSim boost units `0..100`.
    pub boost: f64,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct SlaterStepInput {
    pub cars: [SlaterCarInput; SLATER_MAX_CARS],
    pub ball_pos: V,
    pub ball_vel: V,
    /// `state.prev->ball.vel` (pre-step snapshot).
    pub prev_ball_vel: V,
    /// `+1` Blue scored, `-1` Orange scored, `0` none.
    pub goal_event: i32,
    /// Any episode reset this step (goal, horizon end, match end, kickoff change).
    pub reset: bool,
    /// Post-step `ball_last_touch_car` slot (`-1` none).
    pub last_touch: i32,
    /// Pre-step `ball_last_touch_car` slot (`-1` none).
    pub prev_touch: i32,
    pub tick_skip: i32,
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct PassEntry {
    pub active: bool,
    pub passer: i32,
    pub team_orange: bool,
    pub created: i32,
    pub erp: V,
    pub quality: f64,
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ReceiverState {
    pub chasing: bool,
    pub start_tick: i32,
    pub pass: PassEntry,
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct DoubleTapAttempt {
    pub phase: u8,
    pub started: i32,
    pub phase_tick: i32,
    pub pass: PassEntry,
    pub setup_pos: V,
    pub setup_quality: f64,
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct AerialState {
    pub committed: bool,
    pub start: i32,
    pub best_approach: f64,
    pub best_height: f64,
}

/// Complete per-arena Slater state (GigaLearn's static/receiver/attempt/aerial maps).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct SlaterArenaState {
    pub tick: i32,
    pub book: [PassEntry; SLATER_MAX_CARS],
    pub recv: [ReceiverState; SLATER_MAX_CARS],
    pub dt: [DoubleTapAttempt; SLATER_MAX_CARS],
    pub aer: [AerialState; SLATER_MAX_CARS],
}

impl PassEntry {
    fn write_gpu(&self, d: &mut [f64]) {
        d[0] = if self.active { 1.0 } else { 0.0 };
        d[1] = self.passer as f64;
        d[2] = if self.team_orange { 1.0 } else { 0.0 };
        d[3] = self.created as f64;
        d[4..7].copy_from_slice(&self.erp);
        d[7] = self.quality;
    }
}

impl SlaterArenaState {
    /// Serialize into the exact `ro_slater_step` device layout (for GPU parity checks).
    pub fn to_gpu_layout(&self) -> Vec<f64> {
        let mut v = vec![0.0; SLATER_ARENA_STRIDE];
        v[0] = self.tick as f64;
        for s in 0..SLATER_MAX_CARS {
            let b = 8 + s * SLATER_CAR_STRIDE;
            let c = &mut v[b..b + SLATER_CAR_STRIDE];
            self.book[s].write_gpu(&mut c[0..8]);
            c[8] = if self.recv[s].chasing { 1.0 } else { 0.0 };
            c[9] = self.recv[s].start_tick as f64;
            self.recv[s].pass.write_gpu(&mut c[10..18]);
            c[18] = self.dt[s].phase as f64;
            c[19] = self.dt[s].started as f64;
            c[20] = self.dt[s].phase_tick as f64;
            self.dt[s].pass.write_gpu(&mut c[21..29]);
            c[29..32].copy_from_slice(&self.dt[s].setup_pos);
            c[32] = self.dt[s].setup_quality;
            c[33] = if self.aer[s].committed { 1.0 } else { 0.0 };
            c[34] = self.aer[s].start as f64;
            c[35] = self.aer[s].best_approach;
            c[36] = self.aer[s].best_height;
        }
        v
    }
}

/// Per-step result: per car `[dense, event]` for each class (class-major), plus counters.
#[derive(Clone, Copy, Debug, Default)]
pub struct SlaterStepOutput {
    pub per_car: [[f64; SLATER_OUT_PER_CAR]; SLATER_MAX_CARS],
    pub counters: [f64; SLATER_N_COUNTERS],
}

#[inline]
fn is_orange(slot: usize) -> bool {
    slot >= 3
}

/// Split a class total into `[dense, event]`: `dense = clamp(dense_only)`, `event = clamp(total) - dense`.
#[inline]
fn split(dense: f64, total: f64, lo: f64, hi: f64) -> (f64, f64) {
    let d = if dense.is_finite() { clamp(dense, lo, hi) } else { 0.0 };
    let t = if total.is_finite() { clamp(total, lo, hi) } else { 0.0 };
    (d, t - d)
}

fn pass_incentive(inp: &SlaterStepInput, p: usize) -> f64 {
    let me = &inp.cars[p];
    let n_players = inp.cars.iter().filter(|c| c.active).count();
    if me.demoed || n_players < 4 {
        return 0.0;
    }
    let orange = is_orange(p);
    let bp = inp.ball_pos;
    let bv = inp.ball_vel;
    let mut teammates: [usize; SLATER_MAX_CARS] = [0; SLATER_MAX_CARS];
    let mut n_tm = 0usize;
    let mut passer: Option<usize> = None;
    let mut best_ball_dist = f64::MAX;
    for (s, c) in inp.cars.iter().enumerate() {
        if !c.active || is_orange(s) != orange || s == p {
            continue;
        }
        teammates[n_tm] = s;
        n_tm += 1;
        let d = len(sub(c.pos, bp));
        if d < best_ball_dist {
            best_ball_dist = d;
            passer = Some(s);
        }
    }
    let Some(passer) = passer else { return 0.0 };
    let team_size = n_tm + 1;
    let team_scale = if team_size >= 3 { 1.08 } else { 1.0 };
    let player_ball_dist = len(sub(me.pos, bp));
    if player_ball_dist + 250.0 < best_ball_dist {
        return 0.0;
    }
    let sign = sign_for(orange);
    let enemy_goal = opp_goal(orange);
    let og = own_goal(orange);
    let ball_to_goal = sub(enemy_goal, bp);
    let ball_to_player = sub(me.pos, bp);
    let passer_to_ball = sub(bp, inp.cars[passer].pos);

    let side_sep = clamp01((me.pos[0] - bp[0]).abs() / 2300.0);
    let fwd_depth = clamp01(((me.pos[1] - bp[1]) * sign + 900.0) / 3100.0);
    let not_too_deep = 1.0 - clamp01((me.pos[1] - enemy_goal[1]).abs() / 5800.0);
    let behind_pen = clamp01((me.pos[1].abs() - BACK_WALL_Y + 450.0) / 900.0);
    let lane_range = 1.0 - clamp01(player_ball_dist / 3600.0);
    let incoming =
        pos_align(ball_to_player, passer_to_ball) * 0.15 + pos_align(ball_to_player, ball_to_goal) * 0.85;
    let proj = add(add(bp, scale(bv, 0.75)), [0.0, 550.0 * sign, 180.0]);
    let proj_fit = 1.0 - clamp01(len(sub(me.pos, proj)) / 3200.0);

    let mut spacing = 0.0;
    let mut samples = 0i32;
    for &m in &teammates[..n_tm] {
        if m == passer {
            continue;
        }
        let dist = len(sub(me.pos, inp.cars[m].pos));
        if dist < 850.0 {
            spacing -= 1.0 - dist / 850.0;
        } else {
            let ideal = if team_size >= 3 { 2200.0 } else { 2600.0 };
            spacing += 1.0 - clamp01((dist - ideal).abs() / ideal);
        }
        samples += 1;
    }
    if samples > 0 {
        spacing /= samples as f64;
    }
    spacing = clamp(spacing, -1.0, 1.0);

    let between = pos_align(sub(me.pos, og), sub(bp, og));
    let not_last_man = if offensive_half(bp, orange) {
        between
    } else {
        1.0 - clamp01(me.pos[0].abs() / 2800.0)
    };
    let face_ball = pos_align(me.fwd, sub(bp, me.pos));
    let face_goal = pos_align(me.fwd, sub(enemy_goal, me.pos));
    let height_fit = if bp[2] > 170.0 { 1.0 } else { clamp01((me.pos[2] + 120.0) / 500.0) };
    let boost_ready = clamp01(me.boost / 65.0);
    let threat = if ball_toward_enemy_goal(bp, bv, orange, 450.0) { 1.1 } else { 0.85 };

    let positional = side_sep * 0.34 + fwd_depth * 0.34 + not_too_deep * 0.18 + not_last_man * 0.14;
    let receive_lane = incoming * 0.45 + lane_range * 0.25 + proj_fit * 0.30;
    let facing = face_ball * 0.7 + face_goal * 0.3;
    let depth = fwd_depth * 0.65 + not_too_deep * 0.35;
    let mut r = positional * 0.42
        + receive_lane * 0.36
        + spacing * 0.26
        + depth * 0.24
        + facing * 0.18
        + boost_ready * 0.10;
    r *= height_fit * threat * team_scale;
    r -= behind_pen * 0.35;
    if player_ball_dist < 650.0 && best_ball_dist < 750.0 {
        r -= 0.35;
    }
    if !r.is_finite() {
        return 0.0;
    }
    clamp(r, -0.65, 1.75)
}

struct TargetEval {
    receiver: usize,
    target: V,
    score: f64,
    backboard: bool,
    very_high: bool,
}

fn evaluate_receiver(inp: &SlaterStepInput, passer: usize, r: usize, team_size: usize) -> TargetEval {
    let orange = is_orange(passer);
    let rc = &inp.cars[r];
    let bp = inp.ball_pos;
    let enemy_goal = opp_goal(orange);
    let forward = sign_for(orange);
    let side_bias = rc.pos[0] * 0.35;
    let lead_y = 750.0 * forward;
    let receive_h = if rc.on_ground { 180.0 } else { (260.0f64).max(rc.pos[2] + 120.0) };
    let mut target = [rc.pos[0] + side_bias * 0.15, rc.pos[1] + lead_y, receive_h];

    let r_fwd = clamp01(((rc.pos[1] - bp[1]) * forward + 800.0) / 3300.0);
    let r_width = clamp01((rc.pos[0] - bp[0]).abs() / 2600.0);
    let r_facing = pos_align(rc.fwd, sub(bp, rc.pos)) * 0.55 + pos_align(rc.fwd, sub(enemy_goal, rc.pos)) * 0.45;
    let r_boost = clamp01(rc.boost / 55.0);
    let r_dist = 1.0 - clamp01(len(sub(rc.pos, bp)) / 4700.0);
    let mut pressure = 0.0;
    for (s, op) in inp.cars.iter().enumerate() {
        if !op.active || is_orange(s) == orange {
            continue;
        }
        let op_ball = len(sub(op.pos, bp));
        let op_recv = len(sub(op.pos, rc.pos));
        if op_recv < 1200.0 {
            pressure += 0.25 * (1.0 - op_recv / 1200.0);
        }
        if op_ball < 1000.0 {
            pressure += 0.15 * (1.0 - op_ball / 1000.0);
        }
    }
    let third = if team_size >= 3 { 0.08 * r_fwd } else { 0.0 };
    let mut score = r_fwd * 0.31 + r_width * 0.18 + r_facing * 0.18 + r_boost * 0.12 + r_dist * 0.13 + third
        - clamp(pressure, 0.0, 0.35);
    let wall = if orange { -BACK_WALL_Y } else { BACK_WALL_Y };
    let y_to_bb = (wall - bp[1]).abs();
    let backboard = offensive_half(bp, orange) && y_to_bb < 4200.0 && rc.pos[0].abs() < 2600.0;
    let very_high = rc.pos[2] > 420.0 || rc.boost > 65.0;
    if backboard {
        let ty = if orange { -BACK_WALL_Y + 240.0 } else { BACK_WALL_Y - 240.0 };
        target = [rc.pos[0] * 0.65, ty, 950.0 + 250.0 * clamp01(rc.boost / 100.0)];
        score += 0.18;
    } else if very_high {
        target[2] = 1050.0;
        score += 0.10;
    } else if rc.pos[2] > 220.0 {
        target[2] = 620.0;
    } else {
        target[2] = 180.0;
    }
    TargetEval { receiver: r, target, score, backboard, very_high }
}

/// Returns `(dense, total)` and may register a pass in the receiver book.
fn slater_passing(st: &mut SlaterArenaState, inp: &SlaterStepInput, p: usize, cnt: &mut [f64]) -> (f64, f64) {
    let me = &inp.cars[p];
    if me.demoed {
        return (0.0, 0.0);
    }
    let orange = is_orange(p);
    let mut n_recv = 0usize;
    let mut best: Option<TargetEval> = None;
    for (s, c) in inp.cars.iter().enumerate() {
        if c.active && is_orange(s) == orange && s != p && !c.demoed {
            n_recv += 1;
        }
    }
    if n_recv == 0 {
        return (0.0, 0.0);
    }
    let team_size = n_recv + 1;
    for (s, c) in inp.cars.iter().enumerate() {
        if !(c.active && is_orange(s) == orange && s != p && !c.demoed) {
            continue;
        }
        let ev = evaluate_receiver(inp, p, s, team_size);
        let better = match &best {
            None => true,
            Some(b) => ev.score > b.score,
        };
        if better {
            best = Some(ev);
        }
    }
    let best = best.expect("at least one receiver");
    let bp = inp.ball_pos;
    let bv = inp.ball_vel;
    let target_dir = sub(best.target, bp);
    let aim_from_car = pos_align(me.fwd, sub(best.target, me.pos));
    let bta = pos_align(bv, target_dir);
    let speed = len(bv);
    let power = clamp01((speed - 700.0) / 2100.0);
    let lane_q = best.score;
    let ball_h = bp[2];

    let mut touch_r = 0.0;
    if me.touched {
        let intent_w = if best.backboard {
            1.72
        } else if best.very_high || ball_h > 850.0 {
            1.42
        } else if ball_h > 360.0 {
            1.15
        } else {
            0.85
        };
        let mut pq = bta * 0.42 + power * 0.65 + clamp01(lane_q) * 0.55 + aim_from_car * 0.18;
        let toward_recv = pos_align(bv, sub(inp.cars[best.receiver].pos, bp));
        pq = pq * 0.76 + toward_recv * 0.24;
        if pq > 0.72 && speed > 900.0 {
            st.book[best.receiver] = PassEntry {
                active: true,
                passer: p as i32,
                team_orange: orange,
                created: st.tick,
                erp: best.target,
                quality: clamp(pq, 0.0, 2.0),
            };
            cnt[CNT_PASS_REGISTERED] += 1.0;
        }
        let height_bonus = if best.backboard {
            0.42
        } else if best.very_high {
            0.31
        } else if ball_h > 360.0 {
            0.18
        } else {
            0.08
        };
        touch_r = pq * intent_w + height_bonus;
    }
    let mut pre = 0.0;
    let pbd = len(sub(me.pos, bp));
    if pbd < 1400.0 && !me.touched {
        let cw = 1.0 - clamp01(pbd / 1400.0);
        pre = cw * (aim_from_car * 0.18 + clamp01(best.score) * 0.16 + pos_align(me.vel, sub(bp, me.pos)) * 0.11);
    }
    let mut r = touch_r + pre;
    if me.touched && speed < 700.0 {
        r -= 0.18;
    }
    if me.touched && align(bv, sub(own_goal(orange), bp)) > 0.45 {
        r -= 0.45;
    }
    (pre, r)
}

fn mixed_initiate(st: &mut SlaterArenaState, inp: &SlaterStepInput, p: usize, cnt: &mut [f64]) -> (f64, f64) {
    let me = &inp.cars[p];
    if me.demoed {
        return (0.0, 0.0);
    }
    let orange = is_orange(p);
    let entry = st.book[p];
    if entry.active && entry.team_orange == orange && entry.passer != p as i32 {
        st.recv[p].chasing = true;
        st.recv[p].pass = entry;
        if st.recv[p].start_tick == 0 {
            st.recv[p].start_tick = st.tick;
        }
    }
    if !st.recv[p].chasing {
        return (0.0, 0.0);
    }
    if st.tick - st.recv[p].pass.created > 260 {
        st.recv[p] = ReceiverState::default();
        return (0.0, 0.0);
    }
    let bp = inp.ball_pos;
    let bv = inp.ball_vel;
    let enemy_goal = opp_goal(orange);
    let og = own_goal(orange);
    let pass = st.recv[p].pass;
    let ball_coming = pos_align(bv, sub(me.pos, bp)) * clamp01((len(bv) - 450.0) / 1900.0);
    let approach = pos_align(me.vel, sub(bp, me.pos));
    let recv_dist = 1.0 - clamp01(len(sub(me.pos, bp)) / 2800.0);
    let meet = 1.0 - clamp01(len(sub(me.pos, pass.erp)) / 3000.0);
    let face = pos_align(me.fwd, sub(bp, me.pos));
    let dense = (ball_coming * 0.34 + approach * 0.28 + recv_dist * 0.18 + meet * 0.12 + face * 0.08) * 0.34 * pass.quality;
    let mut r = dense;
    if me.touched {
        let prev_vel = inp.prev_ball_vel;
        let ball_speed = len(bv);
        let acc = goal_mouth_accuracy(bp, bv, orange);
        let power = clamp01((ball_speed - 1200.0) / 2200.0);
        let hard = acc * power;
        let redirect = clamp01((1.0 - pos_align(prev_vel, bv)) * 1.35)
            * clamp01(ball_speed / BALL_MAX_SPEED)
            * pos_align(bv, sub(enemy_goal, bp));
        let bb_play = if offensive_half(bp, orange) && backboard_ball(bp, orange, 1100.0, 420.0) {
            clamp01(ball_speed / 2300.0)
        } else {
            0.0
        };
        let mut awkward: f64 = 0.0;
        for (s, op) in inp.cars.iter().enumerate() {
            if !op.active || is_orange(s) == orange {
                continue;
            }
            let op_dist = len(sub(op.pos, bp));
            let behind = pos_align(bv, sub(enemy_goal, op.pos));
            let wrong_foot = 1.0 - pos_align(op.fwd, sub(bp, op.pos));
            if op_dist < 1900.0 {
                awkward = awkward.max((1.0 - op_dist / 1900.0) * behind * (0.45 + wrong_foot * 0.55));
            }
        }
        let safety = 1.0 - clamp01(align(bv, sub(og, bp)));
        let tv = 1.05 * pass.quality + hard * 1.35 + redirect * 1.15 + awkward * 0.75 + bb_play * 1.25;
        r += tv * safety;
        st.recv[p] = ReceiverState::default();
        st.book[p] = PassEntry::default();
        cnt[CNT_PASS_RECEIVED] += 1.0;
    }
    (dense, r)
}

fn double_tap(
    st: &mut SlaterArenaState,
    inp: &SlaterStepInput,
    p: usize,
    last_touch: i32,
    cnt: &mut [f64],
) -> (f64, f64) {
    let me = &inp.cars[p];
    if me.demoed {
        return (0.0, 0.0);
    }
    let orange = is_orange(p);
    let entry = st.book[p];
    if st.dt[p].phase == PHASE_WAITING && entry.active && entry.team_orange == orange && entry.passer != p as i32 {
        st.dt[p].phase = PHASE_RECEIVING;
        st.dt[p].started = st.tick;
        st.dt[p].phase_tick = st.tick;
        st.dt[p].pass = entry;
        cnt[CNT_DT_STARTED] += 1.0;
    }
    if st.dt[p].phase == PHASE_WAITING {
        return (0.0, 0.0);
    }
    if st.tick - st.dt[p].started > 430 {
        st.dt[p] = DoubleTapAttempt::default();
        return (0.0, 0.0);
    }
    let bp = inp.ball_pos;
    let bv = inp.ball_vel;
    let sign = sign_for(orange);
    let mut dense = 0.0;
    let mut event = 0.0;
    match st.dt[p].phase {
        PHASE_RECEIVING => {
            let pa = pos_align(me.vel, sub(bp, me.pos));
            let pc = pos_align(bv, sub(me.pos, bp));
            let hf = clamp01((bp[2] - 240.0) / 1150.0);
            let df = 1.0 - clamp01(len(sub(me.pos, bp)) / 2600.0);
            dense += (pa * 0.38 + pc * 0.24 + hf * 0.18 + df * 0.20) * 0.85 * st.dt[p].pass.quality;
            if me.touched {
                let toward_bb = backboard_ball(bp, orange, 1600.0, 520.0) || (bv[1] * sign > 900.0 && bp[2] > 520.0);
                let wall = if orange { -BACK_WALL_Y } else { BACK_WALL_Y };
                let bba = pos_align(bv, sub([0.0, wall, 950.0], bp));
                let sp = clamp01((len(bv) - 1050.0) / 1900.0);
                let sh = clamp01((bp[2] - 420.0) / 1050.0);
                st.dt[p].setup_quality = bba * 0.42 + sp * 0.32 + sh * 0.18 + st.dt[p].pass.quality * 0.08;
                if toward_bb && st.dt[p].setup_quality > 0.45 {
                    event += 1.55 * st.dt[p].setup_quality;
                    st.dt[p].phase = PHASE_SENT_TO_BACKBOARD;
                    st.dt[p].phase_tick = st.tick;
                    st.dt[p].setup_pos = bp;
                    cnt[CNT_DT_SETUP] += 1.0;
                }
            }
        }
        PHASE_SENT_TO_BACKBOARD => {
            let pv_y = inp.prev_ball_vel[1];
            let hit = bp[1].abs() > BACK_WALL_Y - 260.0
                && bp[2] > 520.0
                && pv_y.is_sign_negative() != bv[1].is_sign_negative();
            let read = pos_align(me.vel, sub(bp, me.pos)) * (1.0 - clamp01(len(sub(me.pos, bp)) / 3100.0));
            dense += read * 0.42 * (0.65 + st.dt[p].setup_quality);
            if hit {
                st.dt[p].phase = PHASE_WAITING_FOR_REBOUND;
                st.dt[p].phase_tick = st.tick;
                cnt[CNT_DT_BACKBOARD] += 1.0;
            }
        }
        PHASE_WAITING_FOR_REBOUND => {
            let close = 1.0 - clamp01(len(sub(me.pos, bp)) / 2400.0);
            let face = pos_align(me.fwd, sub(bp, me.pos));
            let aerial_read = if !me.on_ground { clamp01(len(me.vel) / CAR_MAX_SPEED) } else { 0.0 };
            dense += (close * 0.4 + face * 0.28 + aerial_read * 0.32) * 0.42 * (1.0 + st.dt[p].setup_quality);
            if me.touched {
                let ga = goal_mouth_accuracy(bp, bv, orange);
                let spd = clamp01((len(bv) - 1100.0) / 2300.0);
                let th = clamp01((bp[2] - 260.0) / 1100.0);
                let q2 = ga * 0.52 + spd * 0.28 + th * 0.2;
                event += 2.25 * q2 * (0.75 + st.dt[p].setup_quality);
                st.dt[p].phase = PHASE_SECOND_TOUCH;
                st.dt[p].phase_tick = st.tick;
                cnt[CNT_DT_SECOND_TOUCH] += 1.0;
            }
        }
        PHASE_SECOND_TOUCH => {
            // goalScored is false on every non-reset step (goal steps go through `goal_step`).
            let cont = goal_mouth_accuracy(bp, bv, orange) * clamp01(len(bv) / BALL_MAX_SPEED);
            dense += cont * 0.22;
        }
        _ => {}
    }
    if last_touch != -1
        && last_touch != p as i32
        && last_touch != st.dt[p].pass.passer
        && st.dt[p].phase != PHASE_WAITING
    {
        st.dt[p] = DoubleTapAttempt::default();
    }
    (dense, dense + event)
}

fn aerial(st: &mut SlaterArenaState, inp: &SlaterStepInput, p: usize, cnt: &mut [f64]) -> (f64, f64) {
    let me = &inp.cars[p];
    if me.demoed {
        return (0.0, 0.0);
    }
    let orange = is_orange(p);
    let bp = inp.ball_pos;
    let bv = inp.ball_vel;
    let high = bp[2] > 1050.0;
    let ceiling = bp[2] > 1850.0 || bp[2] > CEILING_Z * 0.72;
    let threatening = ball_toward_enemy_goal(bp, bv, orange, 500.0) || offensive_half(bp, orange);
    if !st.aer[p].committed && high && threatening {
        let to_ball = sub(bp, me.pos);
        let dist = len(to_ball);
        let facing = pos_align(me.fwd, to_ball);
        let spd_to = pos_align(me.vel, to_ball);
        if dist < 5200.0 && facing > 0.42 && spd_to > 0.32 {
            st.aer[p] = AerialState { committed: true, start: st.tick, best_approach: 0.0, best_height: me.pos[2] };
            cnt[CNT_AERIAL_COMMIT] += 1.0;
        }
    }
    if !st.aer[p].committed {
        return (0.0, 0.0);
    }
    if st.tick - st.aer[p].start > 210 || !high {
        st.aer[p] = AerialState::default();
        return (0.0, 0.0);
    }
    let to_ball = sub(bp, me.pos);
    let dist_fit = 1.0 - clamp01(len(to_ball) / 5200.0);
    let vel_to = pos_align(me.vel, to_ball);
    let raw_spd = clamp01((len(me.vel) - 900.0) / 1400.0);
    let vert = clamp01((me.vel[2] - 250.0) / 1250.0);
    let face = pos_align(me.fwd, to_ball);
    let boost_use = if me.boost > 0.0 { clamp01(me.boost / 45.0) } else { 0.0 };
    st.aer[p].best_approach = st.aer[p].best_approach.max(vel_to * raw_spd);
    st.aer[p].best_height = st.aer[p].best_height.max(me.pos[2]);
    let mut dense = 0.0;
    if !me.on_ground {
        dense += 0.28 * dist_fit;
        dense += 0.36 * vert * if ceiling { 1.25 } else { 1.0 };
        dense += 0.46 * raw_spd * vel_to;
        dense += 0.38 * face * dist_fit;
        dense += 0.08 * boost_use;
    } else if bp[2] > 1400.0 {
        dense -= 0.05;
    }
    let mut event = 0.0;
    if me.touched && !me.on_ground {
        let ball_speed = len(bv);
        let bss = clamp01((ball_speed - 1500.0) / (BALL_MAX_SPEED - 1500.0));
        let acc = goal_mouth_accuracy(bp, bv, orange);
        let hard_angle = clamp01(bp[0].abs() / 2900.0) * clamp01(bp[1].abs() / BACK_WALL_Y);
        let th = clamp01((bp[2] - 700.0) / (CEILING_Z - 700.0));
        let tq = bss * 0.36 + acc * 0.34 + th * 0.16 + hard_angle * 0.08 + st.aer[p].best_approach * 0.06;
        event += 2.1 * tq;
        cnt[CNT_AERIAL_TOUCH] += 1.0;
        if acc > 0.64 && ball_speed > 1750.0 {
            event += 3.8 * acc * bss * if ceiling { 1.22 } else { 1.0 };
            cnt[CNT_AERIAL_SHOT] += 1.0;
        }
        st.aer[p] = AerialState::default();
    }
    (dense, dense + event)
}

/// Last toucher at a goal step (see module docs).
pub fn goal_last_toucher(inp: &SlaterStepInput) -> i32 {
    if inp.last_touch >= 0 {
        return inp.last_touch;
    }
    let scorer_orange = inp.goal_event < 0;
    let mut n = 0;
    let mut first: i32 = -1;
    let mut first_scoring: i32 = -1;
    for (s, c) in inp.cars.iter().enumerate() {
        if c.active && c.touched {
            n += 1;
            if first < 0 {
                first = s as i32;
            }
            if first_scoring < 0 && is_orange(s) == scorer_orange {
                first_scoring = s as i32;
            }
        }
    }
    if n == 1 {
        first
    } else if n > 1 {
        if first_scoring >= 0 { first_scoring } else { first }
    } else {
        inp.prev_touch
    }
}

/// Advance one arena by one decision step. `learner[s]` selects which cars feed the counters.
pub fn slater_step(
    st: &mut SlaterArenaState,
    inp: &SlaterStepInput,
    learner: &[bool; SLATER_MAX_CARS],
) -> SlaterStepOutput {
    let mut out = SlaterStepOutput::default();
    st.tick += inp.tick_skip;

    if inp.reset {
        if inp.goal_event != 0 {
            let lt = goal_last_toucher(inp);
            for p in 0..SLATER_MAX_CARS {
                let c = &inp.cars[p];
                if !c.active || c.demoed {
                    continue;
                }
                let at = &mut st.dt[p];
                if at.phase == PHASE_WAITING || st.tick - at.started > 430 {
                    continue;
                }
                let correct = (inp.goal_event > 0) != is_orange(p);
                if at.phase == PHASE_SECOND_TOUCH && correct && lt == p as i32 {
                    let r = clamp(4.0 * (1.0 + at.setup_quality), -0.2, 8.0);
                    out.per_car[p][CLS_DOUBLE_TAP * 2 + 1] = r;
                    if learner[p] {
                        out.counters[CNT_DT_GOAL] += 1.0;
                        out.counters[CNT_REWARD_SUM0 + CLS_DOUBLE_TAP] += r;
                    }
                }
            }
        }
        *st = SlaterArenaState::default();
        return out;
    }

    let mut scratch = [0.0f64; SLATER_N_COUNTERS];
    let emit = |out: &mut SlaterStepOutput, p: usize, cls: usize, d: f64, e: f64, cnt: &mut [f64]| {
        out.per_car[p][cls * 2] = d;
        out.per_car[p][cls * 2 + 1] = e;
        if learner[p] {
            out.counters[CNT_REWARD_SUM0 + cls] += d + e;
            for k in 0..CNT_REWARD_SUM0 {
                out.counters[k] += cnt[k];
            }
        }
        for v in cnt.iter_mut() {
            *v = 0.0;
        }
    };

    for p in 0..SLATER_MAX_CARS {
        if !inp.cars[p].active {
            continue;
        }
        let r = pass_incentive(inp, p);
        emit(&mut out, p, CLS_PASS_INCENTIVE, r, 0.0, &mut scratch);
    }
    // SlaterPassing PreStep: expire receiver-book entries older than passMemoryTicks.
    for e in st.book.iter_mut() {
        if e.active && st.tick - e.created > 220 {
            *e = PassEntry::default();
        }
    }
    for p in 0..SLATER_MAX_CARS {
        if !inp.cars[p].active {
            continue;
        }
        let (d, t) = slater_passing(st, inp, p, &mut scratch);
        let (d, e) = split(d, t, -0.75, 4.25);
        emit(&mut out, p, CLS_PASSING, d, e, &mut scratch);
    }
    for p in 0..SLATER_MAX_CARS {
        if !inp.cars[p].active {
            continue;
        }
        let (d, t) = mixed_initiate(st, inp, p, &mut scratch);
        let (d, e) = split(d, t, -0.25, 5.0);
        emit(&mut out, p, CLS_INITIATE, d, e, &mut scratch);
    }
    for p in 0..SLATER_MAX_CARS {
        if !inp.cars[p].active {
            continue;
        }
        let (d, t) = double_tap(st, inp, p, inp.last_touch, &mut scratch);
        let (d, e) = split(d, t, -0.2, 8.0);
        emit(&mut out, p, CLS_DOUBLE_TAP, d, e, &mut scratch);
    }
    for p in 0..SLATER_MAX_CARS {
        if !inp.cars[p].active {
            continue;
        }
        let (d, t) = aerial(st, inp, p, &mut scratch);
        let (d, e) = split(d, t, -0.15, 7.5);
        emit(&mut out, p, CLS_AERIAL, d, e, &mut scratch);
    }
    out
}

/// Reward-set selector for GPU PPO (`legacy` = stateless Slater-inspired multipliers,
/// `slater` = exact stateful classes above replacing them).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum RewardSet {
    #[default]
    Legacy,
    SlaterExact,
}

impl RewardSet {
    pub fn parse(s: &str) -> Option<Self> {
        match s.to_ascii_lowercase().as_str() {
            "legacy" | "inspired" => Some(Self::Legacy),
            "slater" | "slater-exact" | "slater_exact" | "exact" => Some(Self::SlaterExact),
            _ => None,
        }
    }
    pub fn label(self) -> &'static str {
        match self {
            Self::Legacy => "legacy",
            Self::SlaterExact => "slater-exact",
        }
    }
}

/// Per-class weights applied on the GPU (`slater_w` stage fade is applied on top: 1.0 dense+event in
/// S2/S3, 0.25 event-only in S4, 0 in S5 and every T4 trap). Chosen so that the goal (±10) stays
/// dominant. Worst-case dense term per 15 Hz step (pass quality at its 2.0 cap): PI 1.75·0.015 =
/// 0.026, SP pre-touch 0.45·0.12 = 0.054, MI approach 0.68·0.12 = 0.082, DT receiving 1.7·0.08 =
/// 0.136, AE commit/climb 1.65·0.05 = 0.083. The original double tap restarts an aborted attempt
/// while the pass is still in the book (GPU parity fuzz: 49,759 starts for 10,534 passes), so its
/// dense receiving term fires more often than one-per-pass; hence the lower DT weight. Largest
/// single events: DT goal 8·0.08 = 0.64, SP touch 4.25·0.12 = 0.51, AE shot 7.5·0.05 = 0.38.
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct SlaterWeights {
    pub pass_incentive: f32,
    pub passing: f32,
    pub initiate: f32,
    pub double_tap: f32,
    pub aerial: f32,
}

impl Default for SlaterWeights {
    fn default() -> Self {
        // Balanced fading stage shaping relative to sparse +-10 goal reward:
        // trims passive off-ball dense sum (~+0.012/step -> ~+0.0028/step, keeping +-10 goals ~10x dominant)
        // while keeping all 5 exact GigaLearn Slater classes active and boosting SlaterspeedAerial 2.4x.
        Self { pass_incentive: 0.003, passing: 0.05, initiate: 0.08, double_tap: 0.04, aerial: 0.12 }
    }
}

impl SlaterWeights {
    pub fn as_array(&self) -> [f32; SLATER_N_CLASSES] {
        [self.pass_incentive, self.passing, self.initiate, self.double_tap, self.aerial]
    }
}

/// Scripted 2v2 pass → backboard setup → rebound → second touch → goal chain (blue car 0 passes,
/// blue car 1 finishes). Shared by the CPU unit test and the GPU parity test.
#[cfg(test)]
pub(crate) fn scripted_double_tap_chain() -> Vec<SlaterStepInput> {
    fn car(pos: V, vel: V, fwd: V, boost: f64, on_ground: bool) -> SlaterCarInput {
        SlaterCarInput { active: true, demoed: false, on_ground, touched: false, pos, vel, fwd, boost }
    }
    let base = || {
        let mut inp = SlaterStepInput { tick_skip: 8, last_touch: -1, prev_touch: -1, ..Default::default() };
        inp.cars[0] = car([-500.0, 1500.0, 17.0], [0.0, 1400.0, 0.0], [0.0, 1.0, 0.0], 50.0, true);
        inp.cars[1] = car([1800.0, 3200.0, 17.0], [0.0, 900.0, 0.0], [0.0, 1.0, 0.0], 80.0, true);
        inp.cars[3] = car([0.0, 4800.0, 17.0], [0.0, 0.0, 0.0], [0.0, -1.0, 0.0], 30.0, true);
        inp.cars[4] = car([-2000.0, 4000.0, 17.0], [0.0, 0.0, 0.0], [0.0, -1.0, 0.0], 30.0, true);
        inp.ball_pos = [-400.0, 1700.0, 93.0];
        inp
    };
    let mut v = Vec::new();
    // 1: car 0 strikes the ball hard toward the orange backboard (receiver = car 1).
    let mut i1 = base();
    i1.cars[0].touched = true;
    i1.last_touch = 0;
    i1.ball_vel = [900.0, 2600.0, 900.0];
    v.push(i1);
    // 2: receiver touches the ball high toward the backboard.
    let mut i2 = base();
    i2.cars[1].pos = [600.0, 3900.0, 500.0];
    i2.cars[1].on_ground = false;
    i2.cars[1].vel = [0.0, 1500.0, 500.0];
    i2.cars[1].touched = true;
    i2.ball_pos = [500.0, 4300.0, 800.0];
    i2.ball_vel = [0.0, 2200.0, 600.0];
    i2.prev_ball_vel = [900.0, 2600.0, 900.0];
    i2.last_touch = 1;
    i2.prev_touch = 0;
    v.push(i2);
    // 3: ball rebounds off the back wall (vel.y sign flip near the wall, high).
    let mut i3 = base();
    i3.cars[1].pos = [400.0, 4200.0, 700.0];
    i3.cars[1].on_ground = false;
    i3.ball_pos = [300.0, 4950.0, 1100.0];
    i3.ball_vel = [0.0, -900.0, 100.0];
    i3.prev_ball_vel = [0.0, 2000.0, 300.0];
    i3.last_touch = 1;
    i3.prev_touch = 1;
    v.push(i3);
    // 4: second touch toward the goal.
    let mut i4 = base();
    i4.cars[1].pos = [200.0, 4400.0, 900.0];
    i4.cars[1].on_ground = false;
    i4.cars[1].touched = true;
    i4.ball_pos = [100.0, 4700.0, 800.0];
    i4.ball_vel = [0.0, 2500.0, -400.0];
    i4.prev_ball_vel = [0.0, -900.0, 100.0];
    i4.last_touch = 1;
    i4.prev_touch = 1;
    v.push(i4);
    // 5: goal by car 1 (simulator already teleported to kickoff -> last_touch = -1).
    let mut i5 = base();
    i5.reset = true;
    i5.goal_event = 1;
    i5.last_touch = -1;
    i5.prev_touch = 1;
    v.push(i5);
    v
}

#[cfg(test)]
mod tests {
    use super::*;

    fn car(pos: V, vel: V, fwd: V, boost: f64, on_ground: bool) -> SlaterCarInput {
        SlaterCarInput { active: true, demoed: false, on_ground, touched: false, pos, vel, fwd, boost }
    }

    #[test]
    fn pass_registers_and_receiver_completes_double_tap_chain() {
        let learner = [true; SLATER_MAX_CARS];
        let mut st = SlaterArenaState::default();
        let chain = scripted_double_tap_chain();
        let out = slater_step(&mut st, &chain[0], &learner);
        assert!(st.book[1].active, "a hard receiver-directed touch must register a pass");
        assert_eq!(st.book[1].passer, 0);
        assert!(out.counters[CNT_PASS_REGISTERED] >= 1.0);
        assert!(out.per_car[0][CLS_PASSING * 2 + 1] > 0.5, "passer is paid an event reward");
        // The receiver starts both MixedinitiateNaga and the double-tap attempt on the same step.
        assert!(st.recv[1].chasing);
        assert_eq!(st.dt[1].phase, PHASE_RECEIVING);

        let out2 = slater_step(&mut st, &chain[1], &learner);
        assert!(out2.per_car[1][CLS_INITIATE * 2 + 1] > 0.0, "receiver touch is rewarded");
        assert!(!st.book[1].active, "receiver touch consumes the pass book entry");
        // MixedinitiateNaga runs before the double tap and erases the book entry, but the attempt
        // already copied the pass on step 1, so the setup is evaluated.
        assert_eq!(st.dt[1].phase, PHASE_SENT_TO_BACKBOARD, "setup touch toward backboard");

        slater_step(&mut st, &chain[2], &learner);
        assert_eq!(st.dt[1].phase, PHASE_WAITING_FOR_REBOUND);

        let out4 = slater_step(&mut st, &chain[3], &learner);
        assert_eq!(st.dt[1].phase, PHASE_SECOND_TOUCH);
        assert!(out4.per_car[1][CLS_DOUBLE_TAP * 2 + 1] > 0.5);

        let sq = st.dt[1].setup_quality;
        let out5 = slater_step(&mut st, &chain[4], &learner);
        let expect = (4.0 * (1.0 + sq)).clamp(-0.2, 8.0);
        assert!((out5.per_car[1][CLS_DOUBLE_TAP * 2 + 1] - expect).abs() < 1e-12);
        assert_eq!(out5.counters[CNT_DT_GOAL], 1.0);
        assert_eq!(st, SlaterArenaState::default(), "episode reset clears all Slater state");
    }

    #[test]
    fn one_v_one_has_no_pass_terms_and_aerial_commit_times_out() {
        let learner = [true; SLATER_MAX_CARS];
        let mut st = SlaterArenaState::default();
        let mut inp = SlaterStepInput { tick_skip: 8, last_touch: -1, prev_touch: -1, ..Default::default() };
        inp.cars[0] = car([0.0, 0.0, 300.0], [0.0, 1500.0, 700.0], [0.0, 0.8, 0.6], 60.0, false);
        inp.cars[3] = car([0.0, 4000.0, 17.0], [0.0, 0.0, 0.0], [0.0, -1.0, 0.0], 30.0, true);
        inp.ball_pos = [0.0, 1500.0, 1300.0];
        inp.ball_vel = [0.0, 800.0, 0.0];
        let out = slater_step(&mut st, &inp, &learner);
        for p in 0..SLATER_MAX_CARS {
            assert_eq!(out.per_car[p][0], 0.0);
            assert_eq!(out.per_car[p][2], 0.0);
            assert_eq!(out.per_car[p][3], 0.0);
        }
        assert!(st.aer[0].committed);
        assert!(out.per_car[0][CLS_AERIAL * 2] > 0.0, "airborne committed approach earns dense reward");
        // Committed at tick 8; still committed at tick 216 (208 <= 210), dropped at tick 224.
        for _ in 0..26 {
            slater_step(&mut st, &inp, &learner);
        }
        assert!(st.aer[0].committed && st.aer[0].start == 8);
        let out_to = slater_step(&mut st, &inp, &learner);
        assert!(!st.aer[0].committed, "210-tick commit timeout");
        assert_eq!(out_to.per_car[0][CLS_AERIAL * 2], 0.0);
        // Conditions still hold, so the next step re-commits — faithful to the C++.
        slater_step(&mut st, &inp, &learner);
        assert!(st.aer[0].committed && st.aer[0].start == 232);
    }

    #[test]
    fn reward_set_parse_roundtrip() {
        assert_eq!(RewardSet::parse("slater"), Some(RewardSet::SlaterExact));
        assert_eq!(RewardSet::parse("legacy"), Some(RewardSet::Legacy));
        assert_eq!(RewardSet::parse("x"), None);
        assert_eq!(RewardSet::parse(RewardSet::SlaterExact.label()), Some(RewardSet::SlaterExact));
    }
}
