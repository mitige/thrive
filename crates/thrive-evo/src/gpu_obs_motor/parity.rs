//! CPU↔GPU parity harness support: uploads a CPU `EventSimWorld` into a `GpuArenaBatch` slot
//! (the observation / boss parity tests themselves live in `crate::tests`).

use anyhow::{Result, ensure};
use thrive_brain::D_MODEL;
use thrive_sim::{GpuArenaBatch, MAX_CARS_PER_ARENA};

/// Helper to upload an [`EventSimWorld`] directly into arena slot `a` of a [`GpuArenaBatch`]
/// (used for bit-exact CPU-vs-GPU observation & boss parity tests).
pub fn upload_cpu_world_to_gpu_arena(
    arenas: &mut GpuArenaBatch,
    arena_idx: usize,
    world: &thrive_sim::EventSimWorld,
) -> Result<()> {
    let env = &arenas.env;
    let a = arena_idx;
    ensure!(a < arenas.n_arenas, "arena_idx out of bounds");

    let mut bp = env.stream.clone_dtoh(&arenas.ball_pos)?;
    let mut bv = env.stream.clone_dtoh(&arenas.ball_vel)?;
    let mut bw = env.stream.clone_dtoh(&arenas.ball_ang)?;
    let mut blc = env.stream.clone_dtoh(&arenas.ball_last_touch_car)?;
    let mut blt = env.stream.clone_dtoh(&arenas.ball_last_touch_team)?;
    let mut pr = env.stream.clone_dtoh(&arenas.pad_respawn_at)?;
    let mut at = env.stream.clone_dtoh(&arenas.arena_time)?;
    let mut tr = env.stream.clone_dtoh(&arenas.time_remaining)?;
    let mut sc = env.stream.clone_dtoh(&arenas.scores)?;
    let mut ot = env.stream.clone_dtoh(&arenas.in_overtime)?;
    let mut ts = env.stream.clone_dtoh(&arenas.arena_team_sizes)?;

    let mut cp = env.stream.clone_dtoh(&arenas.car_pos)?;
    let mut cv = env.stream.clone_dtoh(&arenas.car_vel)?;
    let mut cr = env.stream.clone_dtoh(&arenas.car_rot)?;
    let mut ca = env.stream.clone_dtoh(&arenas.car_ang)?;
    let mut csn = env.stream.clone_dtoh(&arenas.car_surf_n)?;
    let mut cft = env.stream.clone_dtoh(&arenas.car_flip_tq)?;
    let mut csc = env.stream.clone_dtoh(&arenas.car_scalars)?;
    let mut ctm = env.stream.clone_dtoh(&arenas.car_timers)?;
    let mut cfl = env.stream.clone_dtoh(&arenas.car_flags)?;

    bp[a*3..a*3+3].copy_from_slice(&[world.ball.pos.x, world.ball.pos.y, world.ball.pos.z]);
    bv[a*3..a*3+3].copy_from_slice(&[world.ball.vel.x, world.ball.vel.y, world.ball.vel.z]);
    bw[a*3..a*3+3].copy_from_slice(&[world.ball.ang_vel.x, world.ball.ang_vel.y, world.ball.ang_vel.z]);
    blt[a] = match world.ball.last_touch_team {
        Some(thrive_sim::Team::Blue) => 0,
        Some(thrive_sim::Team::Orange) => 1,
        None => -1,
    };
    blc[a] = -1;
    at[a] = world.time as f32;
    tr[a] = world.time_remaining as f32;
    sc[a*2] = world.blue_score as i32;
    sc[a*2+1] = world.orange_score as i32;
    ot[a] = if world.phase == thrive_sim::MatchPhase::Overtime { 1 } else { 0 };

    for (i, pad) in world.arena.boost_pads.iter().enumerate().take(34) {
        pr[a*34 + i] = if pad.is_active { 0.0 } else { pad.respawn_at as f32 };
    }

    // Clear all 6 car slots in this arena first
    for s in 0..MAX_CARS_PER_ARENA {
        cfl[a * MAX_CARS_PER_ARENA + s] = 0;
    }

    let mut b_slot = 0usize;
    let mut o_slot = 3usize;
    for car in &world.cars {
        let s = match car.team {
            thrive_sim::Team::Blue => {
                if b_slot >= 3 {
                    continue;
                }
                let cur = b_slot;
                b_slot += 1;
                cur
            }
            thrive_sim::Team::Orange => {
                if o_slot >= 6 {
                    continue;
                }
                let cur = o_slot;
                o_slot += 1;
                cur
            }
        };
        if world.ball.last_touch_car == Some(car.id) {
            blc[a] = s as i32;
        }
        let cidx = a * MAX_CARS_PER_ARENA + s;
        cp[cidx*3..cidx*3+3].copy_from_slice(&[car.pos.x, car.pos.y, car.pos.z]);
        cv[cidx*3..cidx*3+3].copy_from_slice(&[car.vel.x, car.vel.y, car.vel.z]);
        for col in 0..3 {
            let v = car.rot.col(col);
            cr[cidx*9 + col*3 + 0] = v.x;
            cr[cidx*9 + col*3 + 1] = v.y;
            cr[cidx*9 + col*3 + 2] = v.z;
        }
        ca[cidx*3..cidx*3+3].copy_from_slice(&[car.ang_vel.x, car.ang_vel.y, car.ang_vel.z]);
        csn[cidx*3..cidx*3+3].copy_from_slice(&[car.surface_normal.x, car.surface_normal.y, car.surface_normal.z]);
        cft[cidx*3..cidx*3+3].copy_from_slice(&[car.flip_torque_local.x, car.flip_torque_local.y, car.flip_torque_local.z]);

        let sb = cidx * thrive_sim::CAR_SCALARS_STRIDE;
        csc[sb] = car.boost;
        csc[sb + 1] = car.wheels_contact_avg;
        csc[sb + 2] = car.handbrake_blend;
        csc[sb + 3] = car.jump_time as f32;
        csc[sb + 4] = car.flip_timer as f32;
        csc[sb + 5] = car.flip_time as f32;
        csc[sb + 6] = car.air_time_since_jump as f32;
        csc[sb + 7] = car.boost_time as f32;
        csc[sb + 8] = car.auto_flip_timer as f32;
        csc[sb + 9] = car.auto_flip_torque_scale;
        csc[sb + 10] = car.supersonic_timer as f32;
        csc[sb + 11] = car.respawn_at as f32;
        csc[sb + 12] = car.extra_force_ready_at as f32;
        csc[sb + 13] = car.dodge_deadzone;
        csc[sb + 14] = world.time as f32;
        csc[sb + 15] = car.bump_ready_at as f32;

        let tb = cidx * thrive_sim::gpu_arena::CAR_TIMERS_STRIDE;
        ctm[tb] = car.jump_time;
        ctm[tb + 1] = car.flip_timer;
        ctm[tb + 2] = car.flip_time;
        ctm[tb + 3] = car.air_time_since_jump;
        ctm[tb + 4] = car.boost_time;
        ctm[tb + 5] = car.auto_flip_timer;
        ctm[tb + 6] = car.supersonic_timer;
        ctm[tb + 7] = car.respawn_at;
        ctm[tb + 8] = car.extra_force_ready_at;
        ctm[tb + 9] = world.time;

        let mut fl = thrive_sim::CF_ACTIVE | (((car.wheels_on_surface as u32) & 7) << 16);
        if car.on_ground { fl |= thrive_sim::CF_ON_GROUND; }
        if car.has_jumped { fl |= thrive_sim::CF_HAS_JUMPED; }
        if car.is_holding_jump { fl |= thrive_sim::CF_IS_HOLDING_JUMP; }
        if car.has_double_jumped { fl |= thrive_sim::CF_HAS_DOUBLE_JUMPED; }
        if car.has_flipped { fl |= thrive_sim::CF_HAS_FLIPPED; }
        if car.can_flip { fl |= thrive_sim::CF_CAN_FLIP; }
        if car.is_flipping { fl |= thrive_sim::CF_IS_FLIPPING; }
        if car.prev_jump_input { fl |= thrive_sim::CF_PREV_JUMP_INPUT; }
        if car.got_flip_reset { fl |= thrive_sim::CF_GOT_FLIP_RESET; }
        if car.has_flip_reset { fl |= thrive_sim::CF_HAS_FLIP_RESET; }
        if car.is_boosting { fl |= thrive_sim::CF_IS_BOOSTING; }
        if car.is_supersonic { fl |= thrive_sim::CF_IS_SUPERSONIC; }
        if car.is_demolished { fl |= thrive_sim::CF_IS_DEMOLISHED; }
        cfl[cidx] = fl;
    }
    ts[a] = b_slot.max(o_slot - 3).clamp(1, 3) as u32;

    env.stream.memcpy_htod(&bp, &mut arenas.ball_pos)?;
    env.stream.memcpy_htod(&bv, &mut arenas.ball_vel)?;
    env.stream.memcpy_htod(&bw, &mut arenas.ball_ang)?;
    env.stream.memcpy_htod(&blc, &mut arenas.ball_last_touch_car)?;
    env.stream.memcpy_htod(&blt, &mut arenas.ball_last_touch_team)?;
    env.stream.memcpy_htod(&pr, &mut arenas.pad_respawn_at)?;
    env.stream.memcpy_htod(&at, &mut arenas.arena_time)?;
    env.stream.memcpy_htod(&tr, &mut arenas.time_remaining)?;
    env.stream.memcpy_htod(&sc, &mut arenas.scores)?;
    env.stream.memcpy_htod(&ot, &mut arenas.in_overtime)?;
    env.stream.memcpy_htod(&ts, &mut arenas.arena_team_sizes)?;

    env.stream.memcpy_htod(&cp, &mut arenas.car_pos)?;
    env.stream.memcpy_htod(&cv, &mut arenas.car_vel)?;
    env.stream.memcpy_htod(&cr, &mut arenas.car_rot)?;
    env.stream.memcpy_htod(&ca, &mut arenas.car_ang)?;
    env.stream.memcpy_htod(&csn, &mut arenas.car_surf_n)?;
    env.stream.memcpy_htod(&cft, &mut arenas.car_flip_tq)?;
    env.stream.memcpy_htod(&csc, &mut arenas.car_scalars)?;
    env.stream.memcpy_htod(&ctm, &mut arenas.car_timers)?;
    env.stream.memcpy_htod(&cfl, &mut arenas.car_flags)?;
    let _ = D_MODEL;
    Ok(())
}
