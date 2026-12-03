//! Pure-Rust legacy observation builders (`109, 167, 225, 237, 329, 399, 405, 483`) running
//! natively on `thrive_sim::EventSimWorld` with exact coordinate reflections between right-handed
//! `thrive-sim` (`+X = Blue right`) and left-handed Rocket League / `RLGym` (`+X = Blue left`).

use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::f32::consts::PI;
use thrive_math::{
    Mat3, RL_TO_THRIVE_BOOST_PAD, Vec3, thrive_to_rl_ang_vel, thrive_to_rl_vec,
};
use thrive_sim::{CarState, EventSimWorld, Team};

pub const OBS_DIM_109: usize = 109;
pub const OBS_DIM_167: usize = 167;
pub const OBS_DIM_225: usize = 225;
pub const OBS_DIM_237: usize = 237;
pub const OBS_DIM_329: usize = 329;
pub const OBS_DIM_399: usize = 399;
pub const OBS_DIM_405: usize = 405;
pub const OBS_DIM_483: usize = 483;

/// Exact `RLBot` / `RocketSim` `CommonValues::BOOST_LOCATIONS` (34 pads, left-handed RL coordinates).
pub const RL_BOOST_LOCATIONS: [[f32; 3]; 34] = [
    [0.0, -4240.0, 70.0],
    [-1792.0, -4184.0, 70.0],
    [1792.0, -4184.0, 70.0],
    [-3072.0, -4096.0, 73.0],
    [3072.0, -4096.0, 73.0],
    [-940.0, -3308.0, 70.0],
    [940.0, -3308.0, 70.0],
    [0.0, -2816.0, 70.0],
    [-3584.0, -2484.0, 70.0],
    [3584.0, -2484.0, 70.0],
    [-1788.0, -2300.0, 70.0],
    [1788.0, -2300.0, 70.0],
    [-2048.0, -1036.0, 70.0],
    [0.0, -1024.0, 70.0],
    [2048.0, -1036.0, 70.0],
    [-3584.0, 0.0, 73.0],
    [-1024.0, 0.0, 70.0],
    [1024.0, 0.0, 70.0],
    [3584.0, 0.0, 73.0],
    [-2048.0, 1036.0, 70.0],
    [0.0, 1024.0, 70.0],
    [2048.0, 1036.0, 70.0],
    [-1788.0, 2300.0, 70.0],
    [1788.0, 2300.0, 70.0],
    [-3584.0, 2484.0, 70.0],
    [3584.0, 2484.0, 70.0],
    [0.0, 2816.0, 70.0],
    [-940.0, 3308.0, 70.0],
    [940.0, 3308.0, 70.0],
    [-3072.0, 4096.0, 73.0],
    [3072.0, 4096.0, 73.0],
    [-1792.0, 4184.0, 70.0],
    [1792.0, 4184.0, 70.0],
    [0.0, 4240.0, 70.0],
];

#[inline]
fn is_big_pad_rl(rl_idx: usize) -> bool {
    matches!(rl_idx, 3 | 4 | 15 | 18 | 29 | 30)
}

/// Supported legacy observation layouts across all 24 clean `/home/yes/mech` bots.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum LegacyObsKind {
    /// 1v1 `AdvancedObs` (`109` floats): `Albert`, `Wolvot`, `georgi 109`, `Tromso FR`, `MechV10`.
    Advanced1v1_109,
    /// 2v2 `AdvancedObs` (`167` floats): `Requiem V6 kx`, `tromso 2v2`.
    Advanced2v2_167,
    /// 3v3 padded `AdvancedObsPadded` (`225` floats): `NyxContinuos/test`, `Mechanoid-*`, `NewestMecvha`, `hehee`, `MechV2 2v2`, `yoggie`.
    AdvancedPadded225,
    /// `AdvancedObsPadderGGL` (`237` floats): `147081285000 glaze 2s`, `Pluto V1 1s`, `kumoritungtugrlbot`, `kuro latest`, `MechV7`.
    AdvancedPadderGgl237,
    /// `CustomObs` (`329` floats): `Kairon-FR`.
    KaironCustom329,
    /// `CoyoteObs` (`399` floats): `Nyx`.
    Coyote399,
    /// `W0`-fingerprinted padded `CoyoteObs` (`405` floats): `NyxContinuos` top-level.
    NyxAuto405,
    /// `KairoObsV3` (`483` floats): `Kairo++`.
    KairoV3_483,
}

impl LegacyObsKind {
    /// Auto-infer the exact observation builder from a model's verified input dimension (`W0` columns).
    pub fn from_obs_dim(dim: usize) -> Option<Self> {
        match dim {
            OBS_DIM_109 => Some(Self::Advanced1v1_109),
            OBS_DIM_167 => Some(Self::Advanced2v2_167),
            OBS_DIM_225 => Some(Self::AdvancedPadded225),
            OBS_DIM_237 => Some(Self::AdvancedPadderGgl237),
            OBS_DIM_329 => Some(Self::KaironCustom329),
            OBS_DIM_399 => Some(Self::Coyote399),
            OBS_DIM_405 => Some(Self::NyxAuto405),
            OBS_DIM_483 => Some(Self::KairoV3_483),
            _ => None,
        }
    }

    pub const fn obs_dim(self) -> usize {
        match self {
            Self::Advanced1v1_109 => OBS_DIM_109,
            Self::Advanced2v2_167 => OBS_DIM_167,
            Self::AdvancedPadded225 => OBS_DIM_225,
            Self::AdvancedPadderGgl237 => OBS_DIM_237,
            Self::KaironCustom329 => OBS_DIM_329,
            Self::Coyote399 => OBS_DIM_399,
            Self::NyxAuto405 => OBS_DIM_405,
            Self::KairoV3_483 => OBS_DIM_483,
        }
    }

    pub const fn label(self) -> &'static str {
        match self {
            Self::Advanced1v1_109 => "advanced-1v1 (109)",
            Self::Advanced2v2_167 => "advanced-2v2 (167)",
            Self::AdvancedPadded225 => "advanced-padded (225)",
            Self::AdvancedPadderGgl237 => "advanced-ggl (237)",
            Self::KaironCustom329 => "kairon-custom (329)",
            Self::Coyote399 => "coyote (399)",
            Self::NyxAuto405 => "nyx-405 (405)",
            Self::KairoV3_483 => "kairo-v3 (483)",
        }
    }
}

/// Per-car Coyote / Kairo / Kairon stateful timer tracking across decision intervals.
#[derive(Debug, Clone, Default)]
pub struct LegacyPlayerTimers {
    pub boost_time: f32,
    pub jump_time: f32,
    pub flip_time: f32,
    pub air_time: f32,
    pub handbrake_time: f32,
    pub demo_timer: f32,
    pub is_jumping: bool,
    pub has_jumped: bool,
    pub has_double_jumped: bool,
    pub has_flipped: bool,
    pub on_ground: bool,
    pub was_demoed: bool,
    pub flip_dir: [f32; 2],
    pub prev_prev_action: [f32; 8],
    pub reset_chain: u32,
    pub last_updated_time: f64,
}

/// Stateful per-match memory for stateful observation builders (`Coyote399`, `NyxAuto405`, `KairoV3_483`, `KaironCustom329`).
#[derive(Debug, Clone)]
pub struct LegacyObsState {
    pub boost_timers: [f32; 34],
    pub boost_availability: [bool; 34],
    pub player_timers: HashMap<u32, LegacyPlayerTimers>,
    pub last_global_time: f64,
}

impl Default for LegacyObsState {
    fn default() -> Self {
        Self {
            boost_timers: [0.0; 34],
            boost_availability: [true; 34],
            player_timers: HashMap::new(),
            last_global_time: -1.0,
        }
    }
}

impl LegacyObsState {
    pub fn reset(&mut self) {
        self.boost_timers = [0.0; 34];
        self.boost_availability = [true; 34];
        self.player_timers.clear();
        self.last_global_time = -1.0;
    }

    fn update_global(&mut self, world: &EventSimWorld, dt_step: f32) {
        if (world.time - self.last_global_time).abs() < 1e-9 {
            return;
        }
        let elapsed = if self.last_global_time < 0.0 || world.time < self.last_global_time {
            dt_step
        } else {
            ((world.time - self.last_global_time) as f32).clamp(0.0, 0.25)
        };
        self.last_global_time = world.time;

        for rl_idx in 0..34 {
            let pad_idx = RL_TO_THRIVE_BOOST_PAD[rl_idx];
            if let Some(pad) = world.arena.boost_pads.get(pad_idx) {
                let cd = pad.remaining_cooldown(world.time);
                let active = pad.is_active || cd <= 0.0;
                self.boost_availability[rl_idx] = active;
                self.boost_timers[rl_idx] = if active { 0.0 } else { cd };
            }
        }

        for car in &world.cars {
            let pt = self
                .player_timers
                .entry(car.id)
                .or_insert_with(|| LegacyPlayerTimers {
                    on_ground: car.on_ground,
                    last_updated_time: -1.0,
                    ..Default::default()
                });
            if car.is_demolished {
                if !pt.was_demoed {
                    pt.demo_timer = ((car.respawn_at - world.time).clamp(0.0, 3.0)) as f32;
                    if pt.demo_timer <= 0.0 {
                        pt.demo_timer = 3.0;
                    }
                    pt.was_demoed = true;
                } else {
                    pt.demo_timer = (pt.demo_timer - elapsed).max(0.0);
                }
            } else {
                pt.demo_timer = 0.0;
                pt.was_demoed = false;
            }
            if car.on_ground {
                pt.reset_chain = 0;
            } else if car.got_flip_reset {
                pt.reset_chain = pt.reset_chain.saturating_add(1);
            }
        }
    }

    fn update_player_timers(
        &mut self,
        car: &CarState,
        world_time: f64,
        prev_action: [f32; 8],
        time_interval: f32,
        dodge_deadzone: f32,
    ) {
        let pt = self
            .player_timers
            .entry(car.id)
            .or_insert_with(|| LegacyPlayerTimers {
                on_ground: car.on_ground,
                last_updated_time: -1.0,
                ..Default::default()
            });
        if (pt.last_updated_time - world_time).abs() < 1e-9 {
            return;
        }
        pt.last_updated_time = world_time;

        let tick_scaled = time_interval * 120.0;
        let boost_pressed = prev_action[6] > 0.5;
        let jump_held = prev_action[5] > 0.5;
        let jump_prev_rel = pt.prev_prev_action[5] <= 0.5;
        let handbrake_pressed = prev_action[7] > 0.5;

        if !boost_pressed && pt.boost_time >= 12.0 {
            pt.boost_time = 0.0;
        } else {
            pt.boost_time = (pt.boost_time + tick_scaled).min(12.0);
        }

        if pt.on_ground && !pt.is_jumping {
            pt.has_jumped = false;
        }

        if pt.is_jumping {
            pt.is_jumping = pt.jump_time < 3.0 || (jump_held && pt.jump_time < 24.0);
        } else if jump_held && jump_prev_rel && pt.on_ground {
            pt.is_jumping = true;
            pt.jump_time = 0.0;
        }

        if pt.is_jumping {
            pt.has_jumped = true;
            pt.jump_time = (pt.jump_time + tick_scaled).min(24.0);
        } else {
            pt.jump_time = 0.0;
        }

        if car.on_ground {
            pt.has_double_jumped = false;
            pt.has_flipped = false;
            pt.air_time = 0.0;
            pt.flip_time = 0.0;
            pt.flip_dir = [0.0, 0.0];
            pt.on_ground = true;
        } else {
            pt.air_time = if pt.has_jumped && !pt.is_jumping {
                (pt.air_time + tick_scaled).min(150.0)
            } else {
                0.0
            };

            if pt.has_jumped
                && jump_held
                && jump_prev_rel
                && pt.air_time < 150.0
                && !pt.has_double_jumped
                && !pt.has_flipped
            {
                let abs_max = prev_action[2]
                    .abs()
                    .max(prev_action[3].abs())
                    .max(prev_action[4].abs());
                if abs_max >= dodge_deadzone {
                    pt.flip_time = 0.0;
                    pt.has_flipped = true;
                    let fx = -prev_action[3];
                    let fy = prev_action[2];
                    let norm = (fx * fx + fy * fy).sqrt();
                    pt.flip_dir = if norm > 1e-6 {
                        [fx / norm, fy / norm]
                    } else {
                        [0.0, 0.0]
                    };
                } else {
                    pt.has_double_jumped = true;
                }
            }
            pt.on_ground = false;
        }

        if pt.has_flipped {
            pt.flip_time = (pt.flip_time + tick_scaled).min(78.0);
        }

        if handbrake_pressed {
            pt.handbrake_time = (pt.handbrake_time + 5.0 * time_interval).min(1.0);
        } else {
            pt.handbrake_time = (pt.handbrake_time - 2.0 * time_interval).max(0.0);
        }

        pt.prev_prev_action = prev_action;
    }

    fn lookup_demo_timer(&self, car_id: u32) -> f32 {
        self.player_timers
            .get(&car_id)
            .map(|p| p.demo_timer)
            .unwrap_or(0.0)
    }
}

#[derive(Clone, Copy)]
struct RlPhys {
    pos: Vec3,
    vel: Vec3,
    ang_vel: Vec3,
    rot: Mat3, // columns = [forward, right, up] in RL left-handed frame
}

#[inline]
fn to_rl_vec(v: Vec3) -> Vec3 {
    let a = thrive_to_rl_vec(v);
    Vec3::new(a[0], a[1], a[2])
}

#[inline]
fn to_rl_ang(w: Vec3) -> Vec3 {
    let a = thrive_to_rl_ang_vel(w);
    Vec3::new(a[0], a[1], a[2])
}

#[inline]
fn to_rl_rot(r: Mat3) -> Mat3 {
    Mat3::from_cols(to_rl_vec(r.col(0)), to_rl_vec(-r.col(1)), to_rl_vec(r.col(2)))
}

#[inline]
fn invert_vec(v: Vec3) -> Vec3 {
    Vec3::new(-v.x, -v.y, v.z)
}

#[inline]
fn invert_rot(r: Mat3) -> Mat3 {
    Mat3::from_cols(invert_vec(r.col(0)), invert_vec(r.col(1)), invert_vec(r.col(2)))
}

#[inline]
fn canonical_car(car: &CarState, inv: bool) -> RlPhys {
    let pos = to_rl_vec(car.pos);
    let vel = to_rl_vec(car.vel);
    let ang_vel = to_rl_ang(car.ang_vel);
    let rot = to_rl_rot(car.rot);
    if inv {
        RlPhys {
            pos: invert_vec(pos),
            vel: invert_vec(vel),
            ang_vel: invert_vec(ang_vel),
            rot: invert_rot(rot),
        }
    } else {
        RlPhys {
            pos,
            vel,
            ang_vel,
            rot,
        }
    }
}

#[inline]
fn canonical_ball(world: &EventSimWorld, inv: bool) -> RlPhys {
    let pos = to_rl_vec(world.ball.pos);
    let vel = to_rl_vec(world.ball.vel);
    let ang_vel = to_rl_ang(world.ball.ang_vel);
    if inv {
        RlPhys {
            pos: invert_vec(pos),
            vel: invert_vec(vel),
            ang_vel: invert_vec(ang_vel),
            rot: Mat3::IDENTITY,
        }
    } else {
        RlPhys {
            pos,
            vel,
            ang_vel,
            rot: Mat3::IDENTITY,
        }
    }
}

#[inline]
fn car_has_flip_or_jump(car: &CarState) -> bool {
    car.on_ground || (car.can_flip && !car.has_double_jumped && !car.has_flipped)
}

#[inline]
fn car_has_flip_reset(car: &CarState) -> bool {
    car.has_flip_reset || (!car.on_ground && car.can_flip && car.flip_timer < 0.0)
}

fn sorted_other_cars<'a>(
    world: &'a EventSimWorld,
    me: &CarState,
) -> (Vec<(&'a CarState, f32)>, Vec<(&'a CarState, f32)>) {
    let mut mates = Vec::with_capacity(3);
    let mut opps = Vec::with_capacity(3);
    for other in &world.cars {
        if other.id == me.id {
            continue;
        }
        let dist = if other.is_demolished {
            f32::MAX
        } else {
            other.pos.distance(world.ball.pos)
        };
        if other.team == me.team {
            mates.push((other, dist));
        } else {
            opps.push((other, dist));
        }
    }
    mates.sort_by(|a, b| a.1.total_cmp(&b.1));
    opps.sort_by(|a, b| a.1.total_cmp(&b.1));
    (mates, opps)
}

fn append_advanced_player_29(out: &mut Vec<f32>, car: &CarState, inv: bool, ball: RlPhys) {
    const POS_COEF: f32 = 1.0 / 5000.0;
    const VEL_COEF: f32 = 1.0 / 2300.0;
    const ANG_COEF: f32 = 1.0 / 3.0;

    let cp = canonical_car(car, inv);
    let fwd = cp.rot.col(0);
    let up = cp.rot.col(2);
    let local_ang = cp.rot.transpose_mul_vec3(cp.ang_vel);
    let local_ball_pos = cp.rot.transpose_mul_vec3(ball.pos - cp.pos);
    let local_ball_vel = cp.rot.transpose_mul_vec3(ball.vel - cp.vel);

    out.extend_from_slice(&[
        cp.pos.x * POS_COEF,
        cp.pos.y * POS_COEF,
        cp.pos.z * POS_COEF,
        fwd.x,
        fwd.y,
        fwd.z,
        up.x,
        up.y,
        up.z,
        cp.vel.x * VEL_COEF,
        cp.vel.y * VEL_COEF,
        cp.vel.z * VEL_COEF,
        cp.ang_vel.x * ANG_COEF,
        cp.ang_vel.y * ANG_COEF,
        cp.ang_vel.z * ANG_COEF,
        local_ang.x * ANG_COEF,
        local_ang.y * ANG_COEF,
        local_ang.z * ANG_COEF,
        local_ball_pos.x * POS_COEF,
        local_ball_pos.y * POS_COEF,
        local_ball_pos.z * POS_COEF,
        local_ball_vel.x * VEL_COEF,
        local_ball_vel.y * VEL_COEF,
        local_ball_vel.z * VEL_COEF,
        (car.boost / 100.0).clamp(0.0, 1.0),
        if car.on_ground { 1.0 } else { 0.0 },
        if car_has_flip_or_jump(car) { 1.0 } else { 0.0 },
        if car.is_demolished { 1.0 } else { 0.0 },
        if car.has_jumped { 1.0 } else { 0.0 },
    ]);
}

fn build_advanced_common(
    world: &EventSimWorld,
    car_id: u32,
    prev_action: [f32; 8],
    tm_slots: usize,
    opp_slots: usize,
    out: &mut Vec<f32>,
) {
    const POS_COEF: f32 = 1.0 / 5000.0;
    const VEL_COEF: f32 = 1.0 / 2300.0;
    const ANG_COEF: f32 = 1.0 / 3.0;

    let expected = 9 + 8 + 34 + 29 * (1 + tm_slots + opp_slots);
    let Some(me) = world.cars.iter().find(|c| c.id == car_id) else {
        out.resize(out.len() + expected, 0.0);
        return;
    };
    let inv = me.team == Team::Orange;
    let ball = canonical_ball(world, inv);

    // Ball (9)
    out.extend_from_slice(&[
        ball.pos.x * POS_COEF,
        ball.pos.y * POS_COEF,
        ball.pos.z * POS_COEF,
        ball.vel.x * VEL_COEF,
        ball.vel.y * VEL_COEF,
        ball.vel.z * VEL_COEF,
        ball.ang_vel.x * ANG_COEF,
        ball.ang_vel.y * ANG_COEF,
        ball.ang_vel.z * ANG_COEF,
    ]);

    // Prev action (8)
    out.extend_from_slice(&prev_action);

    // Boost pads (34): 1.0 if active else 1/(1+rem_cd)
    for i in 0..34 {
        let rl_idx = if inv { 33 - i } else { i };
        let pad_idx = RL_TO_THRIVE_BOOST_PAD[rl_idx];
        let val = if let Some(pad) = world.arena.boost_pads.get(pad_idx) {
            let cd = pad.remaining_cooldown(world.time);
            if pad.is_active || cd <= 0.0 {
                1.0
            } else {
                1.0 / (1.0 + cd)
            }
        } else {
            0.0
        };
        out.push(val);
    }

    // Self (29)
    append_advanced_player_29(out, me, inv, ball);

    // Teammates & Opponents (sorted closest-to-ball)
    let (mates, opps) = sorted_other_cars(world, me);

    let tm_n = mates.len().min(tm_slots);
    for &(tm, _) in &mates[..tm_n] {
        append_advanced_player_29(out, tm, inv, ball);
    }
    if tm_slots > tm_n {
        out.resize(out.len() + (tm_slots - tm_n) * 29, 0.0);
    }

    let opp_n = opps.len().min(opp_slots);
    for &(opp, _) in &opps[..opp_n] {
        append_advanced_player_29(out, opp, inv, ball);
    }
    if opp_slots > opp_n {
        out.resize(out.len() + (opp_slots - opp_n) * 29, 0.0);
    }
}

/// 1. `AdvancedObs` 1v1 (`109` floats).
pub fn build_obs_109(world: &EventSimWorld, car_id: u32, prev_action: [f32; 8]) -> [f32; OBS_DIM_109] {
    let mut v = Vec::with_capacity(OBS_DIM_109);
    build_advanced_common(world, car_id, prev_action, 0, 1, &mut v);
    let mut arr = [0.0_f32; OBS_DIM_109];
    arr.copy_from_slice(&v[..OBS_DIM_109]);
    arr
}

/// 2. `AdvancedObs` 2v2 (`167` floats).
pub fn build_obs_167(world: &EventSimWorld, car_id: u32, prev_action: [f32; 8]) -> [f32; OBS_DIM_167] {
    let mut v = Vec::with_capacity(OBS_DIM_167);
    build_advanced_common(world, car_id, prev_action, 1, 2, &mut v);
    let mut arr = [0.0_f32; OBS_DIM_167];
    arr.copy_from_slice(&v[..OBS_DIM_167]);
    arr
}

/// 3. `AdvancedObsPadded` 3v3 (`225` floats).
pub fn build_obs_225(world: &EventSimWorld, car_id: u32, prev_action: [f32; 8]) -> [f32; OBS_DIM_225] {
    let mut v = Vec::with_capacity(OBS_DIM_225);
    build_advanced_common(world, car_id, prev_action, 2, 3, &mut v);
    let mut arr = [0.0_f32; OBS_DIM_225];
    arr.copy_from_slice(&v[..OBS_DIM_225]);
    arr
}

/// 4. `AdvancedObsPadderGGL` (`237` floats — `147081285000 glaze 2s`, `Pluto V1 1s`, `kumoritungtugrlbot`, `kuro latest`, `MechV7`).
pub fn build_obs_237(world: &EventSimWorld, car_id: u32, prev_action: [f32; 8]) -> [f32; OBS_DIM_237] {
    const POS_STD: f32 = 2300.0;
    const ANG_STD: f32 = PI;

    let Some(me) = world.cars.iter().find(|c| c.id == car_id) else {
        return [0.0; OBS_DIM_237];
    };
    let inv = me.team == Team::Orange;
    let ball = canonical_ball(world, inv);
    let mut obs = Vec::with_capacity(OBS_DIM_237);

    // Ball (9)
    obs.extend_from_slice(&[
        ball.pos.x / POS_STD,
        ball.pos.y / POS_STD,
        ball.pos.z / POS_STD,
        ball.vel.x / POS_STD,
        ball.vel.y / POS_STD,
        ball.vel.z / POS_STD,
        ball.ang_vel.x / ANG_STD,
        ball.ang_vel.y / ANG_STD,
        ball.ang_vel.z / ANG_STD,
    ]);

    // Prev action (8)
    obs.extend_from_slice(&prev_action);

    // Boost pads (34, binary availability matching state.boost_pads)
    for i in 0..34 {
        let rl_idx = if inv { 33 - i } else { i };
        let pad_idx = RL_TO_THRIVE_BOOST_PAD[rl_idx];
        let active = world
            .arena
            .boost_pads
            .get(pad_idx)
            .map(|p| p.is_active || p.remaining_cooldown(world.time) <= 0.0)
            .unwrap_or(false);
        obs.push(if active { 1.0 } else { 0.0 });
    }

    let push_ggl_player = |out: &mut Vec<f32>, car: &CarState| -> RlPhys {
        let cp = canonical_car(car, inv);
        let rel_pos = ball.pos - cp.pos;
        let rel_vel = ball.vel - cp.vel;
        let fwd = cp.rot.col(0);
        let up = cp.rot.col(2);
        let has_flip = car.can_flip && !car.has_double_jumped && !car.has_flipped;
        let has_jump = !car.has_jumped && car.on_ground;
        out.extend_from_slice(&[
            rel_pos.x / POS_STD,
            rel_pos.y / POS_STD,
            rel_pos.z / POS_STD,
            rel_vel.x / POS_STD,
            rel_vel.y / POS_STD,
            rel_vel.z / POS_STD,
            cp.pos.x / POS_STD,
            cp.pos.y / POS_STD,
            cp.pos.z / POS_STD,
            fwd.x,
            fwd.y,
            fwd.z,
            up.x,
            up.y,
            up.z,
            cp.vel.x / POS_STD,
            cp.vel.y / POS_STD,
            cp.vel.z / POS_STD,
            cp.ang_vel.x / ANG_STD,
            cp.ang_vel.y / ANG_STD,
            cp.ang_vel.z / ANG_STD,
            (car.boost / 100.0).clamp(0.0, 1.0),
            if car.on_ground { 1.0 } else { 0.0 },
            if has_flip { 1.0 } else { 0.0 },
            if car.is_demolished { 1.0 } else { 0.0 },
            if has_jump { 1.0 } else { 0.0 },
        ]);
        cp
    };

    // Self (26)
    let self_phys = push_ggl_player(&mut obs, me);
    let (mates, opps) = sorted_other_cars(world, me);

    // 2 Teammates (32 each)
    let tm_n = mates.len().min(2);
    for &(tm, _) in &mates[..tm_n] {
        let other = push_ggl_player(&mut obs, tm);
        let dp = other.pos - self_phys.pos;
        let dv = other.vel - self_phys.vel;
        obs.extend_from_slice(&[
            dp.x / POS_STD,
            dp.y / POS_STD,
            dp.z / POS_STD,
            dv.x / POS_STD,
            dv.y / POS_STD,
            dv.z / POS_STD,
        ]);
    }
    obs.resize(obs.len() + (2 - tm_n) * 32, 0.0);

    // 3 Opponents (32 each)
    let opp_n = opps.len().min(3);
    for &(opp, _) in &opps[..opp_n] {
        let other = push_ggl_player(&mut obs, opp);
        let dp = other.pos - self_phys.pos;
        let dv = other.vel - self_phys.vel;
        obs.extend_from_slice(&[
            dp.x / POS_STD,
            dp.y / POS_STD,
            dp.z / POS_STD,
            dv.x / POS_STD,
            dv.y / POS_STD,
            dv.z / POS_STD,
        ]);
    }
    obs.resize(obs.len() + (3 - opp_n) * 32, 0.0);

    debug_assert_eq!(obs.len(), OBS_DIM_237);
    let mut arr = [0.0_f32; OBS_DIM_237];
    arr.copy_from_slice(&obs[..OBS_DIM_237]);
    arr
}

/// 5. `CustomObs` (`329` floats — `Kairon-FR`).
pub fn build_obs_329(
    world: &EventSimWorld,
    car_id: u32,
    prev_action: [f32; 8],
    state: &mut LegacyObsState,
) -> [f32; OBS_DIM_329] {
    const POS_COEF: f32 = 1.0 / 5000.0;
    const DIST_COEF: f32 = 1.0 / 3000.0;
    const SPEED_COEF: f32 = 1.0 / 2300.0;
    const BALL_SPEED_COEF: f32 = 1.0 / 6000.0;
    const ANG_COEF: f32 = 1.0 / 3.0;
    const TIME_COEF: f32 = 1.0 / 5.0;
    const RESET_CHAIN_MAX: f32 = 8.0;

    let Some(me) = world.cars.iter().find(|c| c.id == car_id) else {
        return [0.0; OBS_DIM_329];
    };
    state.update_global(world, 8.0 / 120.0);

    let inv = me.team == Team::Orange;
    let ball = canonical_ball(world, inv);
    // In canonical inverted coordinates, own goal is always at -5120 and enemy goal at +5120.
    let own_goal = Vec3::new(0.0, -5120.0, 321.0);
    let enemy_goal = Vec3::new(0.0, 5120.0, 321.0);
    let ball_progress = ball.vel.y * BALL_SPEED_COEF;

    let mut obs = Vec::with_capacity(OBS_DIM_329);

    // Ball (17)
    let ball_speed = ball.vel.length();
    let ball_to_own = own_goal - ball.pos;
    let ball_to_enemy = enemy_goal - ball.pos;
    obs.extend_from_slice(&[
        ball.pos.x * POS_COEF,
        ball.pos.y * POS_COEF,
        ball.pos.z * POS_COEF,
        ball.vel.x * BALL_SPEED_COEF,
        ball.vel.y * BALL_SPEED_COEF,
        ball.vel.z * BALL_SPEED_COEF,
        ball.ang_vel.x * ANG_COEF,
        ball.ang_vel.y * ANG_COEF,
        ball.ang_vel.z * ANG_COEF,
        ball_speed * BALL_SPEED_COEF,
        ball_to_own.x * DIST_COEF,
        ball_to_own.y * DIST_COEF,
        ball_to_own.z * DIST_COEF,
        ball_to_enemy.x * DIST_COEF,
        ball_to_enemy.y * DIST_COEF,
        ball_to_enemy.z * DIST_COEF,
        ball_progress,
    ]);

    // Prev action (8)
    obs.extend_from_slice(&prev_action);

    // Boost pads (34): 1.0 if available else exp(-t * 0.2)
    for i in 0..34 {
        let rl_idx = if inv { 33 - i } else { i };
        let pad_idx = RL_TO_THRIVE_BOOST_PAD[rl_idx];
        let val = if let Some(pad) = world.arena.boost_pads.get(pad_idx) {
            let cd = pad.remaining_cooldown(world.time);
            if pad.is_active || cd <= 0.0 {
                1.0
            } else {
                (-cd * 0.2).exp()
            }
        } else {
            0.0
        };
        obs.push(val);
    }

    // Precompute closest to ball (global, blue, orange)
    let mut closest_global = (None, f32::INFINITY);
    let mut closest_blue = (None, f32::INFINITY);
    let mut closest_orange = (None, f32::INFINITY);
    for c in &world.cars {
        if c.is_demolished {
            continue;
        }
        let d = c.pos.distance(world.ball.pos);
        if d < closest_global.1 {
            closest_global = (Some(c.id), d);
        }
        if c.team == Team::Blue && d < closest_blue.1 {
            closest_blue = (Some(c.id), d);
        }
        if c.team == Team::Orange && d < closest_orange.1 {
            closest_orange = (Some(c.id), d);
        }
    }

    let push_custom_player = |out: &mut Vec<f32>,
                              car: &CarState,
                              is_closest_global: bool,
                              is_closest_team: bool,
                              team_flag: f32,
                              reset_chain: u32| {
        append_advanced_player_29(out, car, inv, ball);
        let cp = canonical_car(car, inv);
        let fwd = cp.rot.col(0);
        let to_ball = ball.pos - cp.pos;
        let dist_ball = to_ball.length();
        let speed = cp.vel.length();
        let dist_own = (own_goal - cp.pos).length();
        let dist_enemy = (enemy_goal - cp.pos).length();
        let ttb = dist_ball / (speed + 500.0);
        let align = if dist_ball > 1.0 {
            fwd.dot(to_ball / dist_ball)
        } else {
            0.0
        };

        out.extend_from_slice(&[
            dist_ball * DIST_COEF,
            speed * SPEED_COEF,
            dist_own * DIST_COEF,
            dist_enemy * DIST_COEF,
            (ttb * TIME_COEF).min(1.0),
            if is_closest_global { 1.0 } else { 0.0 },
            if is_closest_team { 1.0 } else { 0.0 },
            align,
            ball_progress,
            ((car.jump_time as f32) / 0.2).clamp(0.0, 1.0),
            ((car.flip_time as f32) / 0.65).clamp(0.0, 1.0),
            ((car.air_time_since_jump as f32) / 1.25).clamp(0.0, 1.0),
            ((car.boost_time as f32) / 0.1).clamp(0.0, 1.0),
            car.handbrake_blend.clamp(0.0, 1.0),
            team_flag,
            (reset_chain as f32 / RESET_CHAIN_MAX).min(1.0),
        ]);
    };

    let team_closest_for = |team: Team| -> Option<u32> {
        if team == Team::Blue {
            closest_blue.0
        } else {
            closest_orange.0
        }
    };

    let self_rc = state
        .player_timers
        .get(&me.id)
        .map(|p| p.reset_chain)
        .unwrap_or(0);
    push_custom_player(
        &mut obs,
        me,
        closest_global.0 == Some(me.id),
        team_closest_for(me.team) == Some(me.id),
        0.0,
        self_rc,
    );

    let (mates, opps) = sorted_other_cars(world, me);
    let tm_n = mates.len().min(2);
    for &(tm, _) in &mates[..tm_n] {
        let rc = state
            .player_timers
            .get(&tm.id)
            .map(|p| p.reset_chain)
            .unwrap_or(0);
        push_custom_player(
            &mut obs,
            tm,
            closest_global.0 == Some(tm.id),
            team_closest_for(tm.team) == Some(tm.id),
            1.0,
            rc,
        );
    }
    obs.resize(obs.len() + (2 - tm_n) * 45, 0.0);

    let opp_n = opps.len().min(3);
    for &(opp, _) in &opps[..opp_n] {
        let rc = state
            .player_timers
            .get(&opp.id)
            .map(|p| p.reset_chain)
            .unwrap_or(0);
        push_custom_player(
            &mut obs,
            opp,
            closest_global.0 == Some(opp.id),
            team_closest_for(opp.team) == Some(opp.id),
            -1.0,
            rc,
        );
    }
    obs.resize(obs.len() + (3 - opp_n) * 45, 0.0);

    debug_assert_eq!(obs.len(), OBS_DIM_329);
    let mut arr = [0.0_f32; OBS_DIM_329];
    arr.copy_from_slice(&obs[..OBS_DIM_329]);
    arr
}

/// 6a. `CoyoteObs` (`399` floats — `Nyx`).
pub fn build_obs_399(
    world: &EventSimWorld,
    car_id: u32,
    prev_action: [f32; 8],
    state: &mut LegacyObsState,
) -> [f32; OBS_DIM_399] {
    const POS_VEL_COEF: f32 = 1.0 / 2300.0;
    const ANG_COEF: f32 = 1.0 / 5.5;
    const DEMO_COEF: f32 = 1.0 / 3.0;

    let Some(me) = world.cars.iter().find(|c| c.id == car_id) else {
        return [0.0; OBS_DIM_399];
    };
    let dt = 8.0 / 120.0;
    state.update_global(world, dt);
    state.update_player_timers(me, world.time, prev_action, dt, 0.5);

    let inv = me.team == Team::Orange;
    let self_phys = canonical_car(me, inv);
    let ball = canonical_ball(world, inv);
    let pt = state.player_timers.get(&me.id).cloned().unwrap_or_default();

    let mut obs = Vec::with_capacity(OBS_DIM_399);
    let fwd = self_phys.rot.col(0);
    let up = self_phys.rot.col(2);

    // Self (43)
    obs.extend_from_slice(&[
        self_phys.pos.x * POS_VEL_COEF,
        self_phys.pos.y * POS_VEL_COEF,
        self_phys.pos.z * POS_VEL_COEF,
        self_phys.vel.x * POS_VEL_COEF,
        self_phys.vel.y * POS_VEL_COEF,
        self_phys.vel.z * POS_VEL_COEF,
        self_phys.ang_vel.x * ANG_COEF,
        self_phys.ang_vel.y * ANG_COEF,
        self_phys.ang_vel.z * ANG_COEF,
        (ball.pos.x - self_phys.pos.x) * POS_VEL_COEF,
        (ball.pos.y - self_phys.pos.y) * POS_VEL_COEF,
        (ball.pos.z - self_phys.pos.z) * POS_VEL_COEF,
        (ball.vel.x - self_phys.vel.x) * POS_VEL_COEF,
        (ball.vel.y - self_phys.vel.y) * POS_VEL_COEF,
        (ball.vel.z - self_phys.vel.z) * POS_VEL_COEF,
        fwd.x,
        fwd.y,
        fwd.z,
        up.x,
        up.y,
        up.z,
        self_phys.vel.length() * POS_VEL_COEF,
        (me.boost / 100.0).clamp(0.0, 1.0),
        if me.on_ground { 1.0 } else { 0.0 },
        if car_has_flip_or_jump(me) { 1.0 } else { 0.0 },
        if me.is_demolished { 1.0 } else { 0.0 },
        if me.has_jumped { 1.0 } else { 0.0 },
        pt.demo_timer * DEMO_COEF,
    ]);
    obs.extend_from_slice(&prev_action);
    obs.extend_from_slice(&[
        pt.boost_time / 12.0,
        pt.jump_time / 24.0,
        pt.air_time / 150.0,
        pt.flip_time / 78.0,
        pt.handbrake_time,
        pt.flip_dir[0],
        pt.flip_dir[1],
    ]);
    debug_assert_eq!(obs.len(), 43);

    // Ball (11)
    obs.extend_from_slice(&[
        ball.pos.x * POS_VEL_COEF,
        ball.pos.y * POS_VEL_COEF,
        ball.pos.z * POS_VEL_COEF,
        ball.vel.x * POS_VEL_COEF,
        ball.vel.y * POS_VEL_COEF,
        ball.vel.z * POS_VEL_COEF,
        ball.ang_vel.x * ANG_COEF,
        ball.ang_vel.y * ANG_COEF,
        ball.ang_vel.z * ANG_COEF,
        ball.vel.length() * POS_VEL_COEF,
        if ball.pos.z <= 100.0 { 1.0 } else { 0.0 },
    ]);

    let (mates, opps) = sorted_other_cars(world, me);

    let push_coyote_car = |out: &mut Vec<f32>, other: &CarState, is_tm: bool| {
        let op = canonical_car(other, inv);
        let ofwd = op.rot.col(0);
        let oup = op.rot.col(2);
        let diff = op.pos - self_phys.pos;
        out.extend_from_slice(&[
            op.pos.x * POS_VEL_COEF,
            op.pos.y * POS_VEL_COEF,
            op.pos.z * POS_VEL_COEF,
            op.vel.x * POS_VEL_COEF,
            op.vel.y * POS_VEL_COEF,
            op.vel.z * POS_VEL_COEF,
            op.ang_vel.x * ANG_COEF,
            op.ang_vel.y * ANG_COEF,
            op.ang_vel.z * ANG_COEF,
            diff.x * POS_VEL_COEF,
            diff.y * POS_VEL_COEF,
            diff.z * POS_VEL_COEF,
            (op.vel.x - self_phys.vel.x) * POS_VEL_COEF,
            (op.vel.y - self_phys.vel.y) * POS_VEL_COEF,
            (op.vel.z - self_phys.vel.z) * POS_VEL_COEF,
            (ball.pos.x - op.pos.x) * POS_VEL_COEF,
            (ball.pos.y - op.pos.y) * POS_VEL_COEF,
            (ball.pos.z - op.pos.z) * POS_VEL_COEF,
            (ball.vel.x - op.vel.x) * POS_VEL_COEF,
            (ball.vel.y - op.vel.y) * POS_VEL_COEF,
            (ball.vel.z - op.vel.z) * POS_VEL_COEF,
            ofwd.x,
            ofwd.y,
            ofwd.z,
            oup.x,
            oup.y,
            oup.z,
            (other.boost / 100.0).clamp(0.0, 1.0),
            if other.on_ground { 1.0 } else { 0.0 },
            if car_has_flip_or_jump(other) { 1.0 } else { 0.0 },
            if other.is_demolished { 1.0 } else { 0.0 },
            if other.has_jumped { 1.0 } else { 0.0 },
            diff.length() * POS_VEL_COEF,
            if is_tm { 1.0 } else { 0.0 },
            state.lookup_demo_timer(other.id) * DEMO_COEF,
        ]);
    };

    for i in 0..2 {
        if let Some(&(tm, _)) = mates.get(i) {
            push_coyote_car(&mut obs, tm, true);
        } else {
            let start = obs.len();
            obs.resize(start + 35, 0.0);
            obs[start + 33] = 1.0;
        }
    }
    for i in 0..3 {
        if let Some(&(opp, _)) = opps.get(i) {
            push_coyote_car(&mut obs, opp, false);
        } else {
            obs.resize(obs.len() + 35, 0.0);
        }
    }

    // Boost pads (34 x 5 = 170)
    for i in 0..34 {
        let pad_idx = if inv { 33 - i } else { i };
        let mut loc = Vec3::new(
            RL_BOOST_LOCATIONS[pad_idx][0],
            RL_BOOST_LOCATIONS[pad_idx][1],
            RL_BOOST_LOCATIONS[pad_idx][2],
        );
        if inv {
            loc.x = -loc.x;
            loc.y = -loc.y;
        }
        let d = loc - self_phys.pos;
        let val = if state.boost_availability[pad_idx] {
            if is_big_pad_rl(pad_idx) { 1.0 } else { 0.12 }
        } else {
            0.0
        };
        obs.extend_from_slice(&[
            d.x * POS_VEL_COEF,
            d.y * POS_VEL_COEF,
            d.z * POS_VEL_COEF,
            val,
            d.length() * POS_VEL_COEF,
        ]);
    }

    debug_assert_eq!(obs.len(), OBS_DIM_399);
    let mut arr = [0.0_f32; OBS_DIM_399];
    arr.copy_from_slice(&obs[..OBS_DIM_399]);
    arr
}

/// 6b. `Nyx405Auto` (`405` floats — `NyxContinuos` top-level).
pub fn build_obs_405(
    world: &EventSimWorld,
    car_id: u32,
    prev_action: [f32; 8],
    state: &mut LegacyObsState,
) -> [f32; OBS_DIM_405] {
    const POS_COEF: f32 = 1.0 / 2300.0;
    const VEL_COEF: f32 = 1.0 / 2300.0;
    const ANG_COEF: f32 = 1.0 / 5.5;

    let Some(me) = world.cars.iter().find(|c| c.id == car_id) else {
        return [0.0; OBS_DIM_405];
    };
    let dt = 8.0 / 120.0;
    state.update_global(world, dt);
    state.update_player_timers(me, world.time, prev_action, dt, 0.5);

    let inv = me.team == Team::Orange;
    let self_phys = canonical_car(me, inv);
    let ball = canonical_ball(world, inv);

    let mut obs = [0.0_f32; OBS_DIM_405];

    // [0..12] Ball header
    obs[0] = ball.pos.x * POS_COEF;
    obs[1] = ball.pos.y * POS_COEF;
    obs[2] = ball.pos.z * POS_COEF;
    obs[3] = ball.vel.x * VEL_COEF;
    obs[4] = ball.vel.y * VEL_COEF;
    obs[5] = ball.vel.z * VEL_COEF;
    obs[6] = ball.ang_vel.x * ANG_COEF;
    obs[7] = ball.ang_vel.y * ANG_COEF;
    obs[8] = ball.ang_vel.z * ANG_COEF;
    obs[9] = ball.vel.length() * VEL_COEF;
    obs[10] = if ball.pos.z <= 100.0 { 1.0 } else { 0.0 };
    obs[11] = (Vec3::new(0.0, 5120.0, 0.0) - ball.pos).length() / 10240.0;

    // [27..35] prev_action
    obs[27..35].copy_from_slice(&prev_action);

    // [51..85] 34 boost pad timers
    for i in 0..34 {
        let pad_idx = if inv { 33 - i } else { i };
        let t_max = if is_big_pad_rl(pad_idx) { 10.0 } else { 4.0 };
        obs[51 + i] = if state.boost_availability[pad_idx] {
            0.0
        } else {
            (state.boost_timers[pad_idx] / t_max).clamp(0.0, 1.0)
        };
    }

    // [85..255] 34 x 5 boost pad relative vectors
    for i in 0..34 {
        let pad_idx = if inv { 33 - i } else { i };
        let mut loc = Vec3::new(
            RL_BOOST_LOCATIONS[pad_idx][0],
            RL_BOOST_LOCATIONS[pad_idx][1],
            RL_BOOST_LOCATIONS[pad_idx][2],
        );
        if inv {
            loc.x = -loc.x;
            loc.y = -loc.y;
        }
        let d = loc - self_phys.pos;
        let val = if state.boost_availability[pad_idx] {
            if is_big_pad_rl(pad_idx) { 1.0 } else { 0.12 }
        } else {
            0.0
        };
        let base = 85 + i * 5;
        obs[base] = d.x * POS_COEF;
        obs[base + 1] = d.y * POS_COEF;
        obs[base + 2] = d.z * POS_COEF;
        obs[base + 3] = val;
        obs[base + 4] = d.length() * POS_COEF;
    }

    // [255..261] Self relative ball pos/vel
    let rel_ball_pos = ball.pos - self_phys.pos;
    let rel_ball_vel = ball.vel - self_phys.vel;
    obs[255] = rel_ball_pos.x * POS_COEF;
    obs[256] = rel_ball_pos.y * POS_COEF;
    obs[257] = rel_ball_pos.z * POS_COEF;
    obs[258] = rel_ball_vel.x * VEL_COEF;
    obs[259] = rel_ball_vel.y * VEL_COEF;
    obs[260] = rel_ball_vel.z * VEL_COEF;

    let write_car_24 = |obs: &mut [f32; OBS_DIM_405], base: usize, car: &CarState, cp: RlPhys| {
        let fwd = cp.rot.col(0);
        let up = cp.rot.col(2);
        let local_ang = cp.rot.transpose_mul_vec3(cp.ang_vel);
        obs[base] = cp.pos.x * POS_COEF;
        obs[base + 1] = cp.pos.y * POS_COEF;
        obs[base + 2] = cp.pos.z * POS_COEF;
        obs[base + 3] = cp.vel.x * VEL_COEF;
        obs[base + 4] = cp.vel.y * VEL_COEF;
        obs[base + 5] = cp.vel.z * VEL_COEF;
        obs[base + 6] = cp.ang_vel.x * ANG_COEF;
        obs[base + 7] = cp.ang_vel.y * ANG_COEF;
        obs[base + 8] = cp.ang_vel.z * ANG_COEF;
        obs[base + 9] = local_ang.x * ANG_COEF;
        obs[base + 10] = local_ang.y * ANG_COEF;
        obs[base + 11] = local_ang.z * ANG_COEF;
        obs[base + 12] = fwd.x;
        obs[base + 13] = fwd.y;
        obs[base + 14] = fwd.z;
        obs[base + 15] = up.x;
        obs[base + 16] = up.y;
        obs[base + 17] = up.z;
        obs[base + 18] = (car.boost / 100.0).clamp(0.0, 1.0);
        obs[base + 19] = if car.has_jumped { 1.0 } else { 0.0 };
        obs[base + 20] = if car.on_ground { 1.0 } else { 0.0 };
        obs[base + 21] = if car.is_demolished { 1.0 } else { 0.0 };
        obs[base + 22] = 0.0;
        obs[base + 23] = if car_has_flip_or_jump(car) { 1.0 } else { 0.0 };
    };

    write_car_24(&mut obs, 261, me, self_phys);

    let (mates, opps) = sorted_other_cars(world, me);
    for i in 0..2 {
        let base = 285 + i * 24;
        if let Some(&(tm, _)) = mates.get(i) {
            write_car_24(&mut obs, base, tm, canonical_car(tm, inv));
        } else {
            obs[base + 22] = 1.0;
        }
    }
    for i in 0..3 {
        let base = 333 + i * 24;
        if let Some(&(opp, _)) = opps.get(i) {
            write_car_24(&mut obs, base, opp, canonical_car(opp, inv));
        } else {
            obs[base + 22] = 1.0;
        }
    }

    obs
}

/// 7. `KairoObsV3` (`483` floats — `Kairo++`).
pub fn build_obs_483(
    world: &EventSimWorld,
    car_id: u32,
    prev_action: [f32; 8],
    state: &mut LegacyObsState,
) -> [f32; OBS_DIM_483] {
    const POS_STD: f32 = 2300.0;
    const VEL_STD: f32 = 2300.0;
    const ANG_STD: f32 = 5.5;
    const DEMO_STD: f32 = 3.0;

    let Some(me) = world.cars.iter().find(|c| c.id == car_id) else {
        return [0.0; OBS_DIM_483];
    };
    let dt = 6.0 / 120.0;
    state.update_global(world, dt);
    state.update_player_timers(me, world.time, prev_action, dt, 0.8);

    let inv = me.team == Team::Orange;
    let self_phys = canonical_car(me, inv);
    let ball = canonical_ball(world, inv);
    let pt = state.player_timers.get(&me.id).cloned().unwrap_or_default();

    let mut obs = Vec::with_capacity(OBS_DIM_483);

    // ── Player packet (68) ──────────────────────────────────────────────────
    let pos_diff = ball.pos - self_phys.pos;
    let vel_diff = ball.vel - self_phys.vel;
    let ball_rel_pos = self_phys.rot.transpose_mul_vec3(pos_diff);
    let ball_rel_vel = self_phys.rot.transpose_mul_vec3(vel_diff);
    let ang_body = self_phys.rot.transpose_mul_vec3(self_phys.ang_vel);
    let fwd = self_phys.rot.col(0);
    let up = self_phys.rot.col(2);

    let has_contact = me.on_ground || me.wheels_on_surface > 0;
    let contact_normal = if has_contact {
        let mut n = to_rl_vec(me.surface_normal);
        if inv {
            n = invert_vec(n);
        }
        n
    } else {
        Vec3::ZERO
    };
    let is_wall_contact = has_contact && contact_normal.z < 0.7;
    let respawn_rem = if me.is_demolished {
        ((me.respawn_at - world.time).max(0.0) as f32) / DEMO_STD
    } else {
        0.0
    };

    obs.extend_from_slice(&[
        // [0..9] world physics
        self_phys.pos.x / POS_STD,
        self_phys.pos.y / POS_STD,
        self_phys.pos.z / POS_STD,
        self_phys.vel.x / VEL_STD,
        self_phys.vel.y / VEL_STD,
        self_phys.vel.z / VEL_STD,
        self_phys.ang_vel.x / ANG_STD,
        self_phys.ang_vel.y / ANG_STD,
        self_phys.ang_vel.z / ANG_STD,
        // [9..15] world ball diff
        pos_diff.x / POS_STD,
        pos_diff.y / POS_STD,
        pos_diff.z / POS_STD,
        vel_diff.x / VEL_STD,
        vel_diff.y / VEL_STD,
        vel_diff.z / VEL_STD,
        // [15..21] orientation
        fwd.x,
        fwd.y,
        fwd.z,
        up.x,
        up.y,
        up.z,
        // [21..30] body-frame extras
        ball_rel_pos.x / POS_STD,
        ball_rel_pos.y / POS_STD,
        ball_rel_pos.z / POS_STD,
        ball_rel_vel.x / VEL_STD,
        ball_rel_vel.y / VEL_STD,
        ball_rel_vel.z / VEL_STD,
        ang_body.x / ANG_STD,
        ang_body.y / ANG_STD,
        ang_body.z / ANG_STD,
        // [30] speed
        self_phys.vel.length() / VEL_STD,
        // [31..36] core state
        (me.boost / 100.0).clamp(0.0, 1.0),
        if me.on_ground { 1.0 } else { 0.0 },
        if car_has_flip_or_jump(me) { 1.0 } else { 0.0 },
        if me.is_demolished { 1.0 } else { 0.0 },
        if me.has_jumped { 1.0 } else { 0.0 },
        // [36..46] Kairo extras
        if me.is_supersonic { 1.0 } else { 0.0 },
        (me.wheels_on_surface as f32 / 4.0).clamp(0.0, 1.0),
        if me.has_double_jumped { 1.0 } else { 0.0 },
        if me.has_flipped { 1.0 } else { 0.0 },
        if car_has_flip_reset(me) { 1.0 } else { 0.0 },
        if me.got_flip_reset { 1.0 } else { 0.0 },
        if me.is_holding_jump { 1.0 } else { 0.0 },
        if me.is_flipping { 1.0 } else { 0.0 },
        me.handbrake_blend,
        if me.is_boosting { 1.0 } else { 0.0 },
        // [46] Coyote demo timer
        pt.demo_timer / DEMO_STD,
        // [47..53] world contact & respawn
        if has_contact { 1.0 } else { 0.0 },
        contact_normal.x,
        contact_normal.y,
        contact_normal.z,
        if is_wall_contact { 1.0 } else { 0.0 },
        respawn_rem,
    ]);
    // [53..61] prev_action
    obs.extend_from_slice(&prev_action);
    // [61..68] Coyote timers
    obs.extend_from_slice(&[
        pt.boost_time / 12.0,
        pt.jump_time / 24.0,
        pt.air_time / 150.0,
        pt.flip_time / 78.0,
        pt.handbrake_time,
        pt.flip_dir[0],
        pt.flip_dir[1],
    ]);
    debug_assert_eq!(obs.len(), 68);

    // ── Ball packet (11) ────────────────────────────────────────────────────
    obs.extend_from_slice(&[
        ball.pos.x / POS_STD,
        ball.pos.y / POS_STD,
        ball.pos.z / POS_STD,
        ball.vel.x / VEL_STD,
        ball.vel.y / VEL_STD,
        ball.vel.z / VEL_STD,
        ball.ang_vel.x / ANG_STD,
        ball.ang_vel.y / ANG_STD,
        ball.ang_vel.z / ANG_STD,
        ball.vel.length() / VEL_STD,
        if ball.pos.z <= 100.0 { 1.0 } else { 0.0 },
    ]);

    // ── Cars (2 TM + 3 OPP × 39) ────────────────────────────────────────────
    let (mates, opps) = sorted_other_cars(world, me);
    let push_kairo_car = |out: &mut Vec<f32>, other: &CarState, is_tm: bool| {
        let op = canonical_car(other, inv);
        let ofwd = op.rot.col(0);
        let oup = op.rot.col(2);
        let diff = op.pos - self_phys.pos;
        out.extend_from_slice(&[
            op.pos.x / POS_STD,
            op.pos.y / POS_STD,
            op.pos.z / POS_STD,
            op.vel.x / VEL_STD,
            op.vel.y / VEL_STD,
            op.vel.z / VEL_STD,
            op.ang_vel.x / ANG_STD,
            op.ang_vel.y / ANG_STD,
            op.ang_vel.z / ANG_STD,
            diff.x / POS_STD,
            diff.y / POS_STD,
            diff.z / POS_STD,
            (op.vel.x - self_phys.vel.x) / VEL_STD,
            (op.vel.y - self_phys.vel.y) / VEL_STD,
            (op.vel.z - self_phys.vel.z) / VEL_STD,
            (ball.pos.x - op.pos.x) / POS_STD,
            (ball.pos.y - op.pos.y) / POS_STD,
            (ball.pos.z - op.pos.z) / POS_STD,
            (ball.vel.x - op.vel.x) / VEL_STD,
            (ball.vel.y - op.vel.y) / VEL_STD,
            (ball.vel.z - op.vel.z) / VEL_STD,
            ofwd.x,
            ofwd.y,
            ofwd.z,
            oup.x,
            oup.y,
            oup.z,
            (other.boost / 100.0).clamp(0.0, 1.0),
            if other.on_ground { 1.0 } else { 0.0 },
            if car_has_flip_or_jump(other) { 1.0 } else { 0.0 },
            if other.is_demolished { 1.0 } else { 0.0 },
            if other.has_jumped { 1.0 } else { 0.0 },
            diff.length() / POS_STD,
            if is_tm { 1.0 } else { 0.0 },
            state.lookup_demo_timer(other.id) / DEMO_STD,
            if other.is_supersonic { 1.0 } else { 0.0 },
            if car_has_flip_reset(other) { 1.0 } else { 0.0 },
            if other.is_flipping { 1.0 } else { 0.0 },
            other.handbrake_blend,
        ]);
    };

    for i in 0..2 {
        if let Some(&(tm, _)) = mates.get(i) {
            push_kairo_car(&mut obs, tm, true);
        } else {
            let start = obs.len();
            obs.resize(start + 39, 0.0);
            obs[start + 33] = 1.0;
        }
    }
    for i in 0..3 {
        if let Some(&(opp, _)) = opps.get(i) {
            push_kairo_car(&mut obs, opp, false);
        } else {
            obs.resize(obs.len() + 39, 0.0);
        }
    }

    // ── Boost pads (34 × 6 = 204) ───────────────────────────────────────────
    for i in 0..34 {
        let pad_idx = if inv { 33 - i } else { i };
        let mut loc = Vec3::new(
            RL_BOOST_LOCATIONS[pad_idx][0],
            RL_BOOST_LOCATIONS[pad_idx][1],
            RL_BOOST_LOCATIONS[pad_idx][2],
        );
        if inv {
            loc.x = -loc.x;
            loc.y = -loc.y;
        }
        let rel = loc - self_phys.pos;
        let avail = state.boost_availability[pad_idx];
        let is_big = is_big_pad_rl(pad_idx);
        let val = if avail {
            if is_big { 1.0 } else { 0.12 }
        } else {
            0.0
        };
        let t_max = if is_big { 10.0 } else { 4.0 };
        let decay = if avail {
            0.0
        } else {
            1.0 / (1.0 + state.boost_timers[pad_idx] / t_max)
        };
        obs.extend_from_slice(&[
            rel.x / POS_STD,
            rel.y / POS_STD,
            rel.z / POS_STD,
            val,
            rel.length() / POS_STD,
            decay,
        ]);
    }

    // ── Global tail (5) ─────────────────────────────────────────────────────
    let last_touch_class = match world.ball.last_touch_car {
        Some(id) if id == me.id => 0,
        Some(_) if world.ball.last_touch_team == Some(me.team) => 1,
        Some(_) => 2,
        None => -1,
    };
    let blue_count = world.cars.iter().filter(|c| c.team == Team::Blue).count();
    let orange_count = world.cars.iter().filter(|c| c.team == Team::Orange).count();
    obs.extend_from_slice(&[
        if last_touch_class == 0 { 1.0 } else { 0.0 },
        if last_touch_class == 1 { 1.0 } else { 0.0 },
        if last_touch_class == 2 { 1.0 } else { 0.0 },
        blue_count as f32 / 3.0,
        orange_count as f32 / 3.0,
    ]);

    debug_assert_eq!(obs.len(), OBS_DIM_483);
    let mut arr = [0.0_f32; OBS_DIM_483];
    arr.copy_from_slice(&obs[..OBS_DIM_483]);
    arr
}

/// Dispatch helper: build observation vector of length `kind.obs_dim()` and append to `out`.
pub fn push_legacy_obs(
    kind: LegacyObsKind,
    world: &EventSimWorld,
    car_id: u32,
    prev_action: [f32; 8],
    state: &mut LegacyObsState,
    out: &mut Vec<f32>,
) {
    match kind {
        LegacyObsKind::Advanced1v1_109 => {
            out.extend_from_slice(&build_obs_109(world, car_id, prev_action));
        }
        LegacyObsKind::Advanced2v2_167 => {
            out.extend_from_slice(&build_obs_167(world, car_id, prev_action));
        }
        LegacyObsKind::AdvancedPadded225 => {
            out.extend_from_slice(&build_obs_225(world, car_id, prev_action));
        }
        LegacyObsKind::AdvancedPadderGgl237 => {
            out.extend_from_slice(&build_obs_237(world, car_id, prev_action));
        }
        LegacyObsKind::KaironCustom329 => {
            out.extend_from_slice(&build_obs_329(world, car_id, prev_action, state));
        }
        LegacyObsKind::Coyote399 => {
            out.extend_from_slice(&build_obs_399(world, car_id, prev_action, state));
        }
        LegacyObsKind::NyxAuto405 => {
            out.extend_from_slice(&build_obs_405(world, car_id, prev_action, state));
        }
        LegacyObsKind::KairoV3_483 => {
            out.extend_from_slice(&build_obs_483(world, car_id, prev_action, state));
        }
    }
}

/// Convenience wrapper allocating a `Vec<f32>` of length `kind.obs_dim()`.
pub fn build_legacy_obs(
    kind: LegacyObsKind,
    world: &EventSimWorld,
    car_id: u32,
    prev_action: [f32; 8],
    state: &mut LegacyObsState,
) -> Vec<f32> {
    let mut out = Vec::with_capacity(kind.obs_dim());
    push_legacy_obs(kind, world, car_id, prev_action, state, &mut out);
    out
}
