//! Built-in Rocket League tactical/aerial baseline (`Rookie`..`Supersonic`) matching
//! `despair-ai/src/tactical.rs`, running natively on `thrive_sim::EventSimWorld` for
//! Gate `G1` (`>= 90%` win-rate verification) and Elo anchor calibration.

use serde::{Deserialize, Serialize};
use thrive_math::{Vec3, clamp};
use thrive_sim::{CarControls, CarState, EventSimWorld};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum BotDifficulty {
    Rookie,
    Pro,
    AllStar,
    #[default]
    Supersonic,
}

impl BotDifficulty {
    pub const fn name(self) -> &'static str {
        match self {
            Self::Rookie => "rookie",
            Self::Pro => "pro",
            Self::AllStar => "all-star",
            Self::Supersonic => "supersonic",
        }
    }

    pub const fn skill_factor(self) -> f32 {
        match self {
            Self::Rookie => 0.45,
            Self::Pro => 0.72,
            Self::AllStar => 0.90,
            Self::Supersonic => 1.00,
        }
    }
}

/// Built-in clean tactical baseline matching `despair`'s `Supersonic` bot for Gate `G1` (`>= 90%` WR).
#[derive(Debug, Clone, Copy, Default)]
pub struct SupersonicTacticalBot {
    pub difficulty: BotDifficulty,
}

impl SupersonicTacticalBot {
    pub const fn new(difficulty: BotDifficulty) -> Self {
        Self { difficulty }
    }

    pub const fn supersonic() -> Self {
        Self {
            difficulty: BotDifficulty::Supersonic,
        }
    }

    pub fn act(&self, world: &EventSimWorld, car_id: u32) -> CarControls {
        let Some(car) = world.cars.iter().find(|c| c.id == car_id) else {
            return CarControls::default();
        };
        compute_tactical_action(world, car, self.difficulty)
    }
}

/// Predict ball position `horizon_secs` ahead using `thrive-sim`'s exact analytical drag + arena bounces.
pub fn predict_ball_pos(world: &EventSimWorld, horizon_secs: f32) -> Vec3 {
    let mut ball = world.ball.clone();
    let steps = ((horizon_secs / 0.025).ceil() as usize).clamp(1, 64);
    let dt = (horizon_secs as f64) / (steps as f64);
    let grav = world.gravity_z as f64;
    for _ in 0..steps {
        ball.advance_analytical(dt, grav);
        let _ = ball.resolve_arena_contacts(&world.arena, 1.0);
    }
    ball.pos
}

/// Compute high-skill Rocket League tactical controls for `car` in `EventSimWorld`.
pub fn compute_tactical_action(
    world: &EventSimWorld,
    car: &CarState,
    diff: BotDifficulty,
) -> CarControls {
    if car.is_demolished {
        return CarControls::default();
    }

    let skill = diff.skill_factor();

    let opp_goal = Vec3::new(
        0.0,
        car.team.opposite().sign_y() * world.arena.half_length,
        240.0,
    );
    let own_goal = Vec3::new(0.0, car.team.sign_y() * world.arena.half_length, 120.0);

    // Iteratively solve boost-aware ball-car intercept horizon
    let dist_to_ball = car.pos.distance(world.ball.pos);
    let est_speed = (car.vel.length() + if car.boost > 15.0 { 650.0 } else { 220.0 })
        .clamp(1250.0, if car.boost > 15.0 { 2200.0 } else { 1410.0 });
    let mut lead_t = clamp(dist_to_ball / est_speed, 0.03, 1.15 * skill);
    let mut pred_ball = predict_ball_pos(world, lead_t);
    for _ in 0..3 {
        let d = car.pos.distance(pred_ball);
        lead_t = clamp(d / est_speed, 0.03, 1.15 * skill);
        pred_ball = predict_ball_pos(world, lead_t);
    }

    // Urgent defensive clear when ball is heading fast toward own net
    let ball_toward_own = world.ball.vel.y * car.team.sign_y() > 350.0
        && (world.ball.pos.y * car.team.sign_y() > 1000.0 || pred_ball.distance(own_goal) < 2600.0);

    let ball_to_opp = (opp_goal - pred_ball).normalized_or(Vec3::Y);
    let car_to_ball = pred_ball - car.pos;
    let car_to_ball_dir = car_to_ball.normalized_or(ball_to_opp);
    let shot_align = car_to_ball_dir.dot(ball_to_opp);

    let mut target = if ball_toward_own {
        let clear_x = if pred_ball.x >= 0.0 { 1.0 } else { -1.0 };
        let clear_dir =
            Vec3::new(clear_x * 0.65, -car.team.sign_y() * 0.76, 0.0).normalized_or(ball_to_opp);
        pred_ball - clear_dir * clamp(dist_to_ball * 0.08, 25.0, 120.0)
    } else if shot_align > 0.15 {
        let offset_scale = (1.0 - shot_align).clamp(0.0, 1.0);
        let back_offset = clamp(
            95.0 + dist_to_ball * (0.06 + 0.16 * offset_scale),
            95.0,
            280.0,
        );
        pred_ball - ball_to_opp * back_offset
    } else if shot_align > -0.25 {
        let side_n = Vec3::new(-ball_to_opp.y, ball_to_opp.x, 0.0).normalized_or(Vec3::X);
        let side_sign = if (car.pos - pred_ball).dot(side_n) >= 0.0 {
            1.0
        } else {
            -1.0
        };
        pred_ball - ball_to_opp * clamp(dist_to_ball * 0.22, 120.0, 360.0)
            + side_n * (side_sign * 210.0)
    } else {
        let shadow_side = if car.pos.x >= pred_ball.x { 380.0 } else { -380.0 };
        Vec3::new(
            (pred_ball.x * 0.55 + shadow_side).clamp(
                -world.arena.half_width + 450.0,
                world.arena.half_width - 450.0,
            ),
            (pred_ball.y + car.team.sign_y() * 820.0).clamp(
                -world.arena.half_length + 450.0,
                world.arena.half_length - 450.0,
            ),
            20.0,
        )
    };
    let behind_ball = shot_align > 0.15 || ball_toward_own;

    // Grab nearby active big boost pad when low on boost and not urgently defending
    if car.boost < 28.0
        && dist_to_ball > 1500.0
        && pred_ball.distance(own_goal) > 2200.0
        && let Some(pad) = world
            .arena
            .boost_pads
            .iter()
            .filter(|p| p.is_active && p.is_big)
            .min_by(|a, b| a.pos.distance_sq(car.pos).total_cmp(&b.pos.distance_sq(car.pos)))
        && pad.pos.distance(car.pos) < 1600.0
    {
        target = pad.pos;
    }

    let to_target = target - car.pos;
    let local = car.rot.transpose_mul_vec3(to_target);
    let flat_angle = (-local.y).atan2(local.x);

    let mut ctrl = CarControls::default();

    if car.on_ground {
        ctrl.steer = clamp(flat_angle * 2.6, -1.0, 1.0);
        ctrl.throttle = if flat_angle.abs() > 2.35 && to_target.length() < 550.0 {
            -1.0
        } else {
            1.0
        };
        ctrl.handbrake = flat_angle.abs() > 1.35 && car.vel.length() > 650.0;
        ctrl.boost = flat_angle.abs() < 0.28
            && car.vel.length() < 2180.0
            && to_target.length() > 420.0
            && skill > 0.5;

        if dist_to_ball < 340.0
            && flat_angle.abs() < 0.35
            && pred_ball.z < 240.0
            && behind_ball
            && skill >= 0.7
        {
            ctrl.jump = true;
            ctrl.pitch = 1.0;
        } else if pred_ball.z > 240.0
            && pred_ball.z < 900.0
            && dist_to_ball < 950.0
            && flat_angle.abs() < 0.25
            && car.boost > 30.0
            && skill >= 0.85
        {
            ctrl.jump = true;
            ctrl.pitch = -0.7;
            ctrl.boost = true;
        }
    } else if car.up().z < 0.35 && car.pos.z < 68.0 {
        ctrl.jump = !car.prev_jump_input;
        ctrl.roll = if car.right().z >= 0.0 { 1.0 } else { -1.0 };
        ctrl.steer = ctrl.roll;
    } else if dist_to_ball < 320.0
        && car.can_flip
        && !car.has_flipped
        && (!car.has_jumped || car.jump_time >= 0.06)
        && local.x > 40.0
        && flat_angle.abs() < 0.45
    {
        ctrl.jump = !car.prev_jump_input;
        ctrl.pitch = 1.0;
        ctrl.yaw = clamp(-local.y / 250.0, -1.0, 1.0);
    } else {
        let dir = to_target.normalized_or(car.forward());
        let local_dir = car.rot.transpose_mul_vec3(dir);
        ctrl.yaw = clamp(-local_dir.y * 2.5, -1.0, 1.0);
        ctrl.pitch = clamp(-local_dir.z * 2.5, -1.0, 1.0);
        let right_z = car.right().z;
        ctrl.roll = if car.up().z < -0.35 {
            if right_z >= 0.0 { 1.0 } else { -1.0 }
        } else {
            clamp(right_z * 2.2, -1.0, 1.0)
        };
        ctrl.boost =
            local_dir.x > 0.72 && car.pos.z < pred_ball.z + 60.0 && car.boost > 5.0;
        ctrl.throttle = 1.0;
    }

    ctrl.sanitized()
}
