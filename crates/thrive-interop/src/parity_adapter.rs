//! `FixedGridParityAdapter` bridging continuous-time `EventSimWorld` to `120 Hz` external
//! `RLBot` v5 / `despair` wire packets with bit-exact coordinate, rotation, angular-velocity,
//! boost-pad, and outgoing `pitch` negation parity (`Spec 01 §6`).

use serde::{Deserialize, Serialize};
use thrive_math::{
    RL_TO_THRIVE_BOOST_PAD, rl_pyr_to_thrive_rot, rl_to_thrive_ang_vel, rl_to_thrive_vec,
    thrive_rot_to_rl_pyr, thrive_to_rl_ang_vel, thrive_to_rl_vec,
};
use thrive_motor::MotorController;
use thrive_sim::{
    CarControls, CarState, EventSimWorld, HitboxPreset, MatchPhase, PARITY_DT, Team,
};

/// Wire state for one car in native Rocket League / `RLBot` left-handed coordinates (`+X = Blue's left`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RlBridgeCar {
    pub index: u32,
    pub name: String,
    pub team: u8, // 0 = Blue, 1 = Orange
    pub pos: [f32; 3],
    pub vel: [f32; 3],
    /// Native RL / UE3 Euler `(pitch, yaw, roll)` in radians.
    pub rot_pyr: [f32; 3],
    pub ang_vel: [f32; 3],
    pub boost: f32,
    #[serde(default)]
    pub is_supersonic: bool,
    #[serde(default)]
    pub is_demolished: bool,
    #[serde(default)]
    pub has_wheel_contact: bool,
    /// Official `RLBot` v5 `AirState`: `0=OnGround, 1=Jumping, 2=DoubleJumping, 3=Dodging, 4=InAir`.
    #[serde(default)]
    pub air_state: u8,
    #[serde(default)]
    pub is_bot: bool,
}

/// Wire state for the ball in native Rocket League / `RLBot` left-handed coordinates.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RlBridgeBall {
    pub pos: [f32; 3],
    pub vel: [f32; 3],
    pub ang_vel: [f32; 3],
}

/// Complete `120 Hz` external world snapshot exchanged with `RLBot` v5 or a local/LAN `despair` bridge.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RlBridgeStateFrame {
    pub tick: u64,
    pub blue_score: u32,
    pub orange_score: u32,
    pub time_remaining: f32,
    #[serde(default)]
    pub is_overtime: bool,
    #[serde(default)]
    pub is_round_active: bool,
    #[serde(default)]
    pub local_player_index: u32,
    pub ball: RlBridgeBall,
    pub cars: Vec<RlBridgeCar>,
    #[serde(default)]
    pub boost_pad_active_bits: u64,
    #[serde(default)]
    pub boost_pad_timers: Vec<f32>,
}

impl RlBridgeStateFrame {
    /// Synchronize a right-handed `EventSimWorld` to this left-handed `RLBot` / native RL frame using
    /// exact `rl_to_thrive_vec`, `rl_to_thrive_ang_vel`, `rl_pyr_to_thrive_rot`, and `RL_TO_THRIVE_BOOST_PAD`.
    pub fn apply_to_world(&self, world: &mut EventSimWorld) {
        world.time = self.tick as f64 * PARITY_DT;
        world.blue_score = self.blue_score;
        world.orange_score = self.orange_score;
        world.time_remaining = self.time_remaining as f64;
        world.phase = if self.is_overtime {
            MatchPhase::Overtime
        } else if self.is_round_active {
            MatchPhase::Playing
        } else {
            MatchPhase::KickoffCountdown
        };

        world.ball.pos = rl_to_thrive_vec(self.ball.pos);
        world.ball.vel = rl_to_thrive_vec(self.ball.vel);
        world.ball.ang_vel = rl_to_thrive_ang_vel(self.ball.ang_vel);
        world.ball.last_time = world.time;

        let pad_count = world.arena.boost_pads.len();
        if self.boost_pad_active_bits != 0 || !self.boost_pad_timers.is_empty() {
            for rl_idx in 0..pad_count.min(64) {
                let thrive_idx = if pad_count == 34 {
                    RL_TO_THRIVE_BOOST_PAD[rl_idx]
                } else {
                    rl_idx
                };
                if let Some(pad) = world.arena.boost_pads.get_mut(thrive_idx) {
                    let active = (self.boost_pad_active_bits & (1u64 << rl_idx)) != 0;
                    pad.is_active = active;
                    pad.respawn_at = if active {
                        world.time
                    } else {
                        let rem = self
                            .boost_pad_timers
                            .get(rl_idx)
                            .copied()
                            .unwrap_or(5.0)
                            .max(0.0) as f64;
                        world.time + rem
                    };
                }
            }
        }

        let apply_air_state = |c: &mut CarState, rc: &RlBridgeCar| {
            let eff_air = if rc.air_state != 0 {
                rc.air_state
            } else if rc.has_wheel_contact {
                0
            } else {
                4
            };
            match eff_air {
                0 => {
                    c.on_ground = true;
                    c.wheels_on_surface = 4;
                    c.has_jumped = false;
                    c.has_double_jumped = false;
                    c.has_flipped = false;
                    c.can_flip = true;
                }
                1 => {
                    c.on_ground = false;
                    c.wheels_on_surface = 0;
                    c.has_jumped = true;
                    c.has_double_jumped = false;
                    c.has_flipped = false;
                    c.can_flip = true;
                }
                2 => {
                    c.on_ground = false;
                    c.wheels_on_surface = 0;
                    c.has_jumped = true;
                    c.has_double_jumped = true;
                    c.has_flipped = false;
                    c.can_flip = false;
                }
                3 => {
                    c.on_ground = false;
                    c.wheels_on_surface = 0;
                    c.has_jumped = true;
                    c.has_double_jumped = false;
                    c.has_flipped = true;
                    c.can_flip = false;
                }
                _ => {
                    c.on_ground = false;
                    c.wheels_on_surface = 0;
                    if !c.has_double_jumped && !c.has_flipped {
                        c.can_flip = true;
                    }
                }
            }
        };

        let mut seen_ids = Vec::with_capacity(self.cars.len());
        for rc in &self.cars {
            let cid = rc.index + 1;
            seen_ids.push(cid);
            let team = if rc.team == 0 { Team::Blue } else { Team::Orange };
            let pos = rl_to_thrive_vec(rc.pos);
            let vel = rl_to_thrive_vec(rc.vel);
            let rot = rl_pyr_to_thrive_rot(rc.rot_pyr);
            let ang = rl_to_thrive_ang_vel(rc.ang_vel);

            if let Some(c) = world.cars.iter_mut().find(|x| x.id == cid) {
                c.team = team;
                c.pos = pos;
                c.vel = vel;
                c.rot = rot;
                c.ang_vel = ang;
                c.boost = rc.boost;
                c.is_supersonic = rc.is_supersonic;
                c.is_demolished = rc.is_demolished;
                c.last_time = world.time;
                apply_air_state(c, rc);
            } else {
                let mut new_car = CarState::new(cid, team, HitboxPreset::Octane);
                new_car.pos = pos;
                new_car.vel = vel;
                new_car.rot = rot;
                new_car.ang_vel = ang;
                new_car.boost = rc.boost;
                new_car.is_supersonic = rc.is_supersonic;
                new_car.is_demolished = rc.is_demolished;
                new_car.last_time = world.time;
                apply_air_state(&mut new_car, rc);
                world.cars.push(new_car);
            }
        }
        world.cars.retain(|c| seen_ids.contains(&c.id));
    }

    /// Export a right-handed `EventSimWorld` into a wire-exact left-handed `RLBot` v5 state frame.
    pub fn from_world(world: &EventSimWorld, tick: u64, local_player_index: u32) -> Self {
        let ball = RlBridgeBall {
            pos: thrive_to_rl_vec(world.ball.pos),
            vel: thrive_to_rl_vec(world.ball.vel),
            ang_vel: thrive_to_rl_ang_vel(world.ball.ang_vel),
        };

        let mut cars = Vec::with_capacity(world.cars.len());
        for (i, c) in world.cars.iter().enumerate() {
            let air_state = if c.on_ground {
                0
            } else if c.has_flipped || c.is_flipping {
                3
            } else if c.has_double_jumped {
                2
            } else if c.has_jumped {
                1
            } else {
                4
            };
            cars.push(RlBridgeCar {
                index: c.id.saturating_sub(1).min(i.max(c.id.saturating_sub(1) as usize) as u32),
                name: format!("thrive-car-{}", c.id),
                team: match c.team {
                    Team::Blue => 0,
                    Team::Orange => 1,
                },
                pos: thrive_to_rl_vec(c.pos),
                vel: thrive_to_rl_vec(c.vel),
                rot_pyr: thrive_rot_to_rl_pyr(&c.rot),
                ang_vel: thrive_to_rl_ang_vel(c.ang_vel),
                boost: c.boost,
                is_supersonic: c.is_supersonic,
                is_demolished: c.is_demolished,
                has_wheel_contact: c.on_ground,
                air_state,
                is_bot: true,
            });
        }

        let mut boost_pad_active_bits = 0u64;
        let pad_count = world.arena.boost_pads.len().min(64);
        let mut boost_pad_timers = Vec::with_capacity(pad_count);
        for rl_idx in 0..pad_count {
            let thrive_idx = if pad_count == 34 {
                RL_TO_THRIVE_BOOST_PAD[rl_idx]
            } else {
                rl_idx
            };
            let pad = &world.arena.boost_pads[thrive_idx];
            if pad.is_active {
                boost_pad_active_bits |= 1u64 << rl_idx;
                boost_pad_timers.push(0.0);
            } else {
                boost_pad_timers.push(pad.remaining_cooldown(world.time));
            }
        }

        Self {
            tick,
            blue_score: world.blue_score,
            orange_score: world.orange_score,
            time_remaining: world.time_remaining as f32,
            is_overtime: world.phase == MatchPhase::Overtime,
            is_round_active: matches!(world.phase, MatchPhase::Playing | MatchPhase::Overtime),
            local_player_index,
            ball,
            cars,
            boost_pad_active_bits,
            boost_pad_timers,
        }
    }
}

/// Outbound live player input frame sent to `RLBot` v5 or `despair` (`pitch` negated to match native RL).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct RlBridgeControlFrame {
    pub player_index: u32,
    pub throttle: f32,
    pub steer: f32,
    /// Native RL / `RLBot` pitch convention (`-1.0` = nose down / front-flip, `+1.0` = nose up / backflip).
    pub pitch: f32,
    pub yaw: f32,
    pub roll: f32,
    pub jump: bool,
    pub boost: bool,
    pub handbrake: bool,
    #[serde(default)]
    pub use_item: bool,
}

impl RlBridgeControlFrame {
    /// Convert right-handed `thrive-sim` [`CarControls`] into native Rocket League / `RLBot` v5
    /// `ControllerState` by negating `pitch` (`+1` thrive nose-down -> `-1` native RL nose-down).
    pub fn from_controls(player_index: u32, controls: CarControls) -> Self {
        let c = controls.sanitized();
        Self {
            player_index,
            throttle: c.throttle,
            steer: c.steer,
            pitch: if c.pitch == 0.0 { 0.0 } else { -c.pitch },
            yaw: c.yaw,
            roll: c.roll,
            jump: c.jump,
            boost: c.boost,
            handbrake: c.handbrake,
            use_item: false,
        }
    }

    /// Convert a native RL / `RLBot` v5 control frame back into right-handed `thrive-sim` [`CarControls`].
    pub fn to_controls(&self) -> CarControls {
        CarControls {
            throttle: self.throttle,
            steer: self.steer,
            pitch: if self.pitch == 0.0 { 0.0 } else { -self.pitch },
            yaw: self.yaw,
            roll: self.roll,
            jump: self.jump,
            boost: self.boost,
            handbrake: self.handbrake,
        }
        .sanitized()
    }
}

/// `FixedGridParityAdapter` (`Spec 01 §6`): locks continuous `EventSimWorld` and `thrive-motor`
/// splines cleanly onto external `120 Hz` (`PARITY_DT`) `RLBot` v5 / `despair` wire boundaries.
#[derive(Debug, Clone, Default)]
pub struct FixedGridParityAdapter {
    pub tick: u64,
    pub local_player_index: u32,
}

impl FixedGridParityAdapter {
    pub const fn new(local_player_index: u32) -> Self {
        Self {
            tick: 0,
            local_player_index,
        }
    }

    /// Ingest an external `120 Hz` packet into `world` with exact coordinate/pad/rotation reflection.
    pub fn ingest_external_frame(&mut self, frame: &RlBridgeStateFrame, world: &mut EventSimWorld) {
        self.tick = frame.tick;
        frame.apply_to_world(world);
    }

    /// Advance `world` by exactly one `120 Hz` parity tick (`PARITY_DT`) and export an `RLBot` v5 frame.
    pub fn step_world_120hz(
        &mut self,
        world: &mut EventSimWorld,
        controls: &[CarControls],
    ) -> RlBridgeStateFrame {
        world.step_fixed_parity_120hz(controls);
        self.tick += 1;
        RlBridgeStateFrame::from_world(world, self.tick, self.local_player_index)
    }

    /// Sample `thrive-motor`'s continuous spline onto the current `120 Hz` outgoing packet,
    /// applying car action masking and outgoing `pitch` negation.
    pub fn sample_motor_for_rlbot(
        &self,
        motor: &mut MotorController,
        world: &EventSimWorld,
        car_idx: usize,
        player_index: u32,
    ) -> RlBridgeControlFrame {
        let ctrl = if let Some(car) = world.cars.get(car_idx) {
            motor.sample_controls(world.time, PARITY_DT, car)
        } else {
            motor.step_unmasked(world.time, PARITY_DT)
        };
        RlBridgeControlFrame::from_controls(player_index, ctrl)
    }
}
