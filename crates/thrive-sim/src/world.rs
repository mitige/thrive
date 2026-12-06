//! Bit-exact serial CPU continuous-time event-driven (`evenement`) Rocket League engine
//! + `FixedGridParityAdapter` (`120 Hz` barrier for `KS-3` parity against `despair-physics`)
//! + `KS-10` Zeno livelock guard.

use crate::arena::{Arena, Team};
use crate::ball::BallState;
use crate::car::{CarControls, CarState};
use crate::constants::*;
use crate::event::{ACTOR_BALL, ACTOR_WORLD, EventKind, EventQueue, SimEvent};
use serde::{Deserialize, Serialize};
use thrive_math::Vec3;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum MatchPhase {
    KickoffCountdown,
    Playing,
    GoalScored,
    Overtime,
    MatchEnded,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub enum SimOutcomeEvent {
    BallBounce { time: f64, speed: f32, pos: Vec3 },
    BallHit { time: f64, car_id: u32, speed: f32, flip_reset: bool },
    BoostPickup { time: f64, car_id: u32, pad_id: usize, is_big: bool },
    Demolition { time: f64, attacker_id: u32, victim_id: u32 },
    Goal { time: f64, scoring_team: Team, scorer_id: Option<u32> },
    ZenoGuardTriggered { time: f64, consecutive: u32 },
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct SimCounters {
    pub total_events: u64,
    pub ball_analytical_steps: u64,
    pub car_steps: u64,
    pub stale_events_discarded: u64,
    pub zeno_guard_trips: u64,
    pub ks10_rate_exceeded: bool,
}

/// Complete continuous-time event-driven Soccar simulation world (CPU reference).
#[derive(Debug, Clone)]
pub struct EventSimWorld {
    pub time: f64,
    pub arena: Arena,
    pub ball: BallState,
    pub cars: Vec<CarState>,
    pub phase: MatchPhase,
    pub blue_score: u32,
    pub orange_score: u32,
    pub match_length_secs: f64,
    pub time_remaining: f64,
    pub unlimited_boost: bool,
    pub gravity_z: f32,
    pub curves: PhysicsCurves,

    /// Per-body monotonic causality generation (`[0..6]` = cars, `[6]` = ball).
    pub body_gen: [u32; 7],
    pub queue: EventQueue<64>,
    pub counters: SimCounters,
    pub outcomes: Vec<SimOutcomeEvent>,

    // Zeno livelock guard state (`KS-10`)
    last_collision_time: f64,
    consecutive_zeno_collisions: u32,
    window_start_time: f64,
    window_events: u32,
}

impl EventSimWorld {
    pub fn new(match_length_secs: f64) -> Self {
        Self {
            time: 0.0,
            arena: Arena::soccar(),
            ball: BallState::new(),
            cars: Vec::new(),
            phase: MatchPhase::Playing,
            blue_score: 0,
            orange_score: 0,
            match_length_secs,
            time_remaining: match_length_secs,
            unlimited_boost: false,
            gravity_z: GRAVITY_Z,
            curves: PhysicsCurves::default(),
            body_gen: [1; 7],
            queue: EventQueue::new(),
            counters: SimCounters::default(),
            outcomes: Vec::new(),
            last_collision_time: -1.0,
            consecutive_zeno_collisions: 0,
            window_start_time: 0.0,
            window_events: 0,
        }
    }

    pub fn new_standard_match(cars_per_team: usize) -> Self {
        let mut w = Self::new(300.0);
        let mut id = 1u32;
        for slot in 0..cars_per_team {
            let mut c = CarState::new(id, Team::Blue, HitboxPreset::Octane);
            let (pos, yaw) = w.arena.kickoff_spawn(Team::Blue, slot);
            c.spawn_at(pos, yaw, CAR_BOOST_START, 0.0);
            w.cars.push(c);
            id += 1;
        }
        for slot in 0..cars_per_team {
            let mut c = CarState::new(id, Team::Orange, HitboxPreset::Octane);
            let (pos, yaw) = w.arena.kickoff_spawn(Team::Orange, slot);
            c.spawn_at(pos, yaw, CAR_BOOST_START, 0.0);
            w.cars.push(c);
            id += 1;
        }
        w.reschedule_all_initial();
        w
    }

    pub fn setup_kickoff(&mut self, kickoff_shift: usize) {
        self.ball.reset_center(self.time);
        self.arena.reset_pads();
        let start_boost = if self.unlimited_boost { 100.0 } else { CAR_BOOST_START };
        let mut blue_slot = 0usize;
        let mut orange_slot = 0usize;
        for car in &mut self.cars {
            let slot = match car.team {
                Team::Blue => {
                    let s = blue_slot + kickoff_shift;
                    blue_slot += 1;
                    s
                }
                Team::Orange => {
                    let s = orange_slot + kickoff_shift;
                    orange_slot += 1;
                    s
                }
            };
            let (pos, yaw) = self.arena.kickoff_spawn(car.team, slot);
            car.spawn_at(pos, yaw, start_boost, self.time);
        }
        self.phase = MatchPhase::Playing;
        self.bump_all_generations();
        self.queue.clear();
        self.reschedule_all_initial();
    }

    #[inline]
    fn bump_ball_gen(&mut self) {
        self.body_gen[6] = self.body_gen[6].wrapping_add(1);
    }

    #[inline]
    fn bump_car_gen(&mut self, car_idx: usize) {
        if car_idx < 6 {
            self.body_gen[car_idx] = self.body_gen[car_idx].wrapping_add(1);
        }
    }

    fn bump_all_generations(&mut self) {
        for g in &mut self.body_gen {
            *g = g.wrapping_add(1);
        }
    }

    pub fn reschedule_all_initial(&mut self) {
        self.schedule_ball_toi(2.0);
        for i in 0..self.cars.len().min(6) {
            self.schedule_car_next(i);
        }
    }

    fn schedule_ball_toi(&mut self, horizon: f64) {
        if self.ball.vel.length_sq() < 1e-2 && self.ball.pos.z <= self.ball.radius + 1.0 {
            return;
        }
        if let Some((dt_toi, _, _, _)) =
            self.ball.predict_arena_toi(&self.arena, self.gravity_z as f64, horizon)
        {
            let t = self.time + dt_toi.max(1e-4);
            self.queue.push(SimEvent::new(
                t,
                self.body_gen[6],
                EventKind::BallArenaToi,
                ACTOR_BALL,
                ACTOR_WORLD,
            ));
        }
    }

    fn schedule_car_next(&mut self, car_idx: usize) {
        if car_idx >= self.cars.len() {
            return;
        }
        let body_gen = self.body_gen[car_idx];
        let mut dt_next = self.cars[car_idx].recommended_step_dt(&self.arena, self.ball.pos);
        let mut kind = EventKind::ContactIslandStep;
        if let Some((t_mech, mkind)) = self.cars[car_idx].next_mechanics_boundary(self.time) {
            let rem = t_mech - self.time;
            if rem < dt_next {
                dt_next = rem.max(1e-4);
                kind = mkind;
            }
        }
        self.queue.push(SimEvent::new(
            self.time + dt_next,
            body_gen,
            kind,
            car_idx as u8,
            ACTOR_WORLD,
        ));
    }

    fn is_event_valid(&self, ev: &SimEvent) -> bool {
        if ev.actor_a == ACTOR_BALL {
            ev.generation == self.body_gen[6]
        } else if (ev.actor_a as usize) < 6 {
            ev.generation == self.body_gen[ev.actor_a as usize]
        } else {
            true
        }
    }

    fn sync_ball_to(&mut self, target_t: f64) {
        let dt = target_t - self.ball.last_time;
        if dt > 1e-9 {
            self.ball.advance_analytical(dt, self.gravity_z as f64);
            self.counters.ball_analytical_steps += 1;
        }
    }

    fn record_collision_zeno(&mut self) -> bool {
        if self.last_collision_time >= 0.0 && (self.time - self.last_collision_time) < ZENO_DT_EPSILON {
            self.consecutive_zeno_collisions += 1;
            if self.consecutive_zeno_collisions >= ZENO_CONSECUTIVE_LIMIT {
                self.counters.zeno_guard_trips += 1;
                self.outcomes.push(SimOutcomeEvent::ZenoGuardTriggered {
                    time: self.time,
                    consecutive: self.consecutive_zeno_collisions,
                });
                self.consecutive_zeno_collisions = 0;
                return true;
            }
        } else {
            self.consecutive_zeno_collisions = 0;
        }
        self.last_collision_time = self.time;
        false
    }

    fn update_event_rate_guard(&mut self) {
        self.counters.total_events += 1;
        if self.time - self.window_start_time >= 1.0 {
            self.window_start_time = self.time;
            self.window_events = 0;
        }
        self.window_events += 1;
        if self.window_events > ZENO_MAX_EVENTS_PER_SEC {
            self.counters.ks10_rate_exceeded = true;
        }
    }

    fn check_boost_pads_for_car(&mut self, car_idx: usize) {
        if self.cars[car_idx].is_demolished || self.cars[car_idx].boost >= CAR_BOOST_MAX - 0.01 {
            return;
        }
        let car_pos = self.cars[car_idx].pos;
        let car_id = self.cars[car_idx].id;
        for pad in &mut self.arena.boost_pads {
            if !pad.is_active {
                if self.time >= pad.respawn_at {
                    pad.is_active = true;
                } else {
                    continue;
                }
            }
            let r = if pad.is_big { BOOST_PAD_BIG_RADIUS } else { BOOST_PAD_SMALL_RADIUS };
            if (car_pos - pad.pos).length_xy() < r
                && (car_pos.z - pad.pos.z).abs() < BOOST_PAD_CYL_HEIGHT
            {
                let amt = if pad.is_big { BOOST_PAD_BIG_AMOUNT } else { BOOST_PAD_SMALL_AMOUNT };
                self.cars[car_idx].boost = (self.cars[car_idx].boost + amt).min(CAR_BOOST_MAX);
                pad.is_active = false;
                let cd = if pad.is_big { BOOST_PAD_BIG_RESPAWN } else { BOOST_PAD_SMALL_RESPAWN };
                pad.respawn_at = self.time + cd;
                self.queue.push(SimEvent::new(
                    pad.respawn_at,
                    0,
                    EventKind::PadRespawn,
                    ACTOR_WORLD,
                    pad.id as u8,
                ));
                self.outcomes.push(SimOutcomeEvent::BoostPickup {
                    time: self.time,
                    car_id,
                    pad_id: pad.id,
                    is_big: pad.is_big,
                });
                break;
            }
        }
    }

    fn resolve_car_car_collisions(&mut self) {
        let n = self.cars.len();
        for i in 0..n {
            for j in (i + 1)..n {
                if self.cars[i].is_demolished || self.cars[j].is_demolished {
                    continue;
                }
                let obb_i = self.cars[i].obb();
                let obb_j = self.cars[j].obb();
                let diff = obb_j.center - obb_i.center;
                let dist = diff.length();
                if dist > 1e-3 && dist < 130.0 {
                    let normal = diff / dist;
                    let r_i = normal.dot(obb_i.rot.col(0)).abs() * obb_i.half_extents.x
                        + normal.dot(obb_i.rot.col(1)).abs() * obb_i.half_extents.y
                        + normal.dot(obb_i.rot.col(2)).abs() * obb_i.half_extents.z;
                    let r_j = normal.dot(obb_j.rot.col(0)).abs() * obb_j.half_extents.x
                        + normal.dot(obb_j.rot.col(1)).abs() * obb_j.half_extents.y
                        + normal.dot(obb_j.rot.col(2)).abs() * obb_j.half_extents.z;
                    let min_dist = (r_i + r_j) * 0.90;
                    if dist < min_dist {
                        let overlap = min_dist - dist;
                        let both_grounded = self.cars[i].on_ground && self.cars[j].on_ground;
                        let sep_dir = if both_grounded {
                            Vec3::new(normal.x, normal.y, 0.0).normalized_or(normal)
                        } else {
                            normal
                        };
                        self.cars[i].pos -= sep_dir * (overlap * 0.5);
                        self.cars[j].pos += sep_dir * (overlap * 0.5);

                        // RocketSim `_BtCallback_OnCarCarCollision`: test both directions.
                        // Attacker must move toward the victim faster than the victim flees,
                        // contact must be on the front bumper (local x > 64.5 uu), and the
                        // attacker has a 0.25 s bump cooldown. Supersonic + opposing team = demo;
                        // otherwise the victim receives the bump velocity curves impulse.
                        for (att_idx, vic_idx) in [(i, j), (j, i)] {
                            if self.cars[att_idx].is_demolished || self.cars[vic_idx].is_demolished {
                                continue;
                            }
                            if self.cars[att_idx].bump_ready_at > self.time {
                                continue;
                            }
                            let delta = self.cars[vic_idx].pos - self.cars[att_idx].pos;
                            if self.cars[att_idx].vel.dot(delta) <= 0.0 {
                                continue;
                            }
                            let vel_dir = self.cars[att_idx].vel.normalized_or(Vec3::ZERO);
                            let dir_to_other = delta.normalized_or(Vec3::ZERO);
                            if vel_dir.length_sq() < 1e-8 || dir_to_other.length_sq() < 1e-8 {
                                continue;
                            }
                            let speed_towards = self.cars[att_idx].vel.dot(dir_to_other);
                            let other_away = self.cars[vic_idx].vel.dot(vel_dir);
                            if speed_towards <= other_away {
                                continue;
                            }
                            // Front-bumper check via the closest point on the attacker's OBB to
                            // the victim's OBB center (matching gpu_arena_3d.cu identically).
                            let att = &self.cars[att_idx];
                            let vic = &self.cars[vic_idx];
                            let h = att.hitbox.half_extents();
                            let off = att.hitbox.hitbox_offset();
                            let att_obb_c = att.obb().center;
                            let vic_obb_c = vic.obb().center;
                            let rel_local = att.rot.transpose_mul_vec3(vic_obb_c - att_obb_c);
                            let local_contact_x = rel_local.x.clamp(-h.x, h.x);
                            let contact_local_x = off.x + local_contact_x;
                            let local_dir_x = dir_to_other.dot(att.forward());
                            if contact_local_x <= BUMP_MIN_FORWARD_DIST || local_dir_x <= 0.35 {
                                continue;
                            }
                            let att_id = self.cars[att_idx].id;
                            let vic_id = self.cars[vic_idx].id;
                            let same_team = self.cars[att_idx].team == self.cars[vic_idx].team;
                            if self.cars[att_idx].is_supersonic && !same_team {
                                self.cars[vic_idx].is_demolished = true;
                                self.cars[vic_idx].respawn_at = self.time + DEMO_RESPAWN_TIME;
                                self.bump_car_gen(vic_idx);
                                self.outcomes.push(SimOutcomeEvent::Demolition {
                                    time: self.time,
                                    attacker_id: att_id,
                                    victim_id: vic_id,
                                });
                            } else {
                                let vic_ground = self.cars[vic_idx].on_ground;
                                let base = bump_vel_curve(speed_towards, vic_ground);
                                let up_amt = bump_up_curve(speed_towards);
                                let hit_up = if vic_ground { self.cars[vic_idx].up() } else { Vec3::Z };
                                self.cars[vic_idx].vel += vel_dir * base + hit_up * up_amt;
                            }
                            self.cars[att_idx].bump_ready_at = self.time + BUMP_COOLDOWN_SECS;
                        }
                    }
                }
            }
        }
    }

    fn check_goal(&mut self) -> Option<Team> {
        if let Some(scoring_team) = self.arena.check_goal_scored(self.ball.pos, self.ball.radius) {
            match scoring_team {
                Team::Blue => self.blue_score += 1,
                Team::Orange => self.orange_score += 1,
            }
            let scorer_id = if self.ball.last_touch_team == Some(scoring_team) {
                self.ball.last_touch_car
            } else {
                None
            };
            self.outcomes.push(SimOutcomeEvent::Goal {
                time: self.time,
                scoring_team,
                scorer_id,
            });
            return Some(scoring_team);
        }
        None
    }

    /// Pure event-driven continuous-time advancement up to `target_time` (`evenement` mode).
    /// Ballistic free-flight bodies skip fixed ticks analytically and advance only on real events!
    pub fn step_event_driven_until(&mut self, target_time: f64, controls: &[CarControls]) {
        if target_time <= self.time {
            return;
        }
        // Ensure queue is seeded
        if self.queue.is_empty() {
            self.reschedule_all_initial();
        }
        // Push horizon sync marker
        self.queue.push(SimEvent::new(
            target_time,
            0,
            EventKind::ExternalParitySync,
            ACTOR_WORLD,
            ACTOR_WORLD,
        ));

        loop {
            let gen_snapshot = self.body_gen;
            let mut discarded = 0u64;
            let next = self.queue.pop_valid(target_time + 1e-9, |ev| {
                let ok = if ev.actor_a == ACTOR_BALL {
                    ev.generation == gen_snapshot[6]
                } else if (ev.actor_a as usize) < 6 {
                    ev.generation == gen_snapshot[ev.actor_a as usize]
                } else {
                    true
                };
                if !ok {
                    discarded += 1;
                }
                ok
            });
            self.counters.stale_events_discarded += discarded;

            let Some(ev) = next else {
                break;
            };
            if ev.time > self.time {
                let dt_clock = ev.time - self.time;
                self.time = ev.time;
                if self.phase == MatchPhase::Playing {
                    self.time_remaining = (self.time_remaining - dt_clock).max(0.0);
                }
            }
            self.update_event_rate_guard();

            match ev.event_kind() {
                Some(EventKind::BallArenaToi) => {
                    self.sync_ball_to(self.time);
                    let impact = self.ball.resolve_arena_contacts(&self.arena, 1.0);
                    if impact > 0.0 {
                        self.outcomes.push(SimOutcomeEvent::BallBounce {
                            time: self.time,
                            speed: impact,
                            pos: self.ball.pos,
                        });
                    }
                    let zeno = self.record_collision_zeno();
                    self.bump_ball_gen();
                    if zeno {
                        self.ball.vel *= 0.95;
                        self.queue.push(SimEvent::new(
                            self.time + ZENO_FALLBACK_ISLAND_DT,
                            self.body_gen[6],
                            EventKind::BallArenaToi,
                            ACTOR_BALL,
                            ACTOR_WORLD,
                        ));
                    } else {
                        self.schedule_ball_toi(2.0);
                    }
                    let _ = self.check_goal();
                }
                Some(EventKind::PadRespawn) => {
                    if let Some(pad) = self.arena.boost_pads.get_mut(ev.actor_b as usize) {
                        pad.is_active = true;
                    }
                }
                Some(EventKind::DemoRespawn) => {
                    let idx = ev.actor_a as usize;
                    if let Some(car) = self.cars.get_mut(idx)
                        && car.is_demolished
                        && self.time + 1e-6 >= car.respawn_at
                    {
                        let team = car.team;
                        let right_side = ((self.time * 100.0) as usize + idx) % 2 == 0;
                        let (pos, yaw) = self.arena.demo_respawn(team, right_side);
                        let boost = if self.unlimited_boost { 100.0 } else { CAR_BOOST_START };
                        car.spawn_at(pos, yaw, boost, self.time);
                        self.bump_car_gen(idx);
                        self.schedule_car_next(idx);
                    }
                }
                Some(EventKind::ExternalParitySync) => {
                    // Advance ball & any cars that lagged behind `target_time` analytically
                    self.sync_ball_to(self.time);
                    for i in 0..self.cars.len() {
                        let cdt = self.time - self.cars[i].last_time;
                        if cdt > 1e-7 {
                            let ctrl = controls.get(i).copied().unwrap_or_default();
                            self.cars[i].step_continuous(
                                ctrl,
                                &self.arena,
                                &self.curves,
                                self.gravity_z,
                                self.unlimited_boost,
                                false,
                                cdt,
                            );
                            self.counters.car_steps += 1;
                            self.check_boost_pads_for_car(i);
                        }
                    }
                    self.resolve_car_car_collisions();
                    let mut ball_touched = false;
                    for car in &mut self.cars {
                        if let Some((spd, fr)) = self.ball.collide_with_car(car, &self.curves, self.time) {
                            ball_touched = true;
                            self.outcomes.push(SimOutcomeEvent::BallHit {
                                time: self.time,
                                car_id: car.id,
                                speed: spd,
                                flip_reset: fr,
                            });
                        }
                    }
                    if ball_touched {
                        let _ = self.record_collision_zeno();
                        self.bump_ball_gen();
                        self.schedule_ball_toi(2.0);
                    }
                    let _ = self.check_goal();
                    if (self.time - target_time).abs() < 1e-7 {
                        break;
                    }
                }
                Some(_) => {
                    // Car contact island or exact mechanics timer event
                    let idx = ev.actor_a as usize;
                    if idx < self.cars.len() {
                        let cdt = self.time - self.cars[idx].last_time;
                        if cdt > 1e-8 {
                            let ctrl = controls.get(idx).copied().unwrap_or_default();
                            self.cars[idx].step_continuous(
                                ctrl,
                                &self.arena,
                                &self.curves,
                                self.gravity_z,
                                self.unlimited_boost,
                                false,
                                cdt,
                            );
                            self.counters.car_steps += 1;
                            self.check_boost_pads_for_car(idx);
                        }
                        // Check car-ball proximity before syncing ball analytically
                        let approx_ball_pos = self.ball.pos + self.ball.vel * ((self.time - self.ball.last_time) as f32);
                        if self.cars[idx].pos.distance(approx_ball_pos) < 350.0 {
                            self.sync_ball_to(self.time);
                            if let Some((spd, fr)) =
                                self.ball.collide_with_car(&mut self.cars[idx], &self.curves, self.time)
                            {
                                let _ = self.record_collision_zeno();
                                self.bump_ball_gen();
                                self.schedule_ball_toi(2.0);
                                self.outcomes.push(SimOutcomeEvent::BallHit {
                                    time: self.time,
                                    car_id: self.cars[idx].id,
                                    speed: spd,
                                    flip_reset: fr,
                                });
                            }
                        }
                        self.resolve_car_car_collisions();
                        self.schedule_car_next(idx);
                    }
                }
                None => {}
            }
        }
    }

    /// `FixedGridParityAdapter` (`Spec 01 §6`, `KS-3`):
    /// Advances exactly one `1/120 s` barrier step in the exact `despair-physics` ordering
    /// (pads -> cars -> car-car -> ball analytical + bounce -> car-ball -> goal) using our
    /// continuous-time semigroup integrators!
    pub fn step_fixed_parity_120hz(&mut self, controls: &[CarControls]) {
        let dt = PARITY_DT;
        self.time += dt;
        if self.phase == MatchPhase::Playing {
            self.time_remaining = (self.time_remaining - dt).max(0.0);
        }

        // Update boost pad timers
        for pad in &mut self.arena.boost_pads {
            if !pad.is_active && self.time >= pad.respawn_at {
                pad.is_active = true;
            }
        }

        // Step cars
        for i in 0..self.cars.len() {
            if self.cars[i].is_demolished {
                if self.time + 1e-6 >= self.cars[i].respawn_at {
                    let team = self.cars[i].team;
                    let right_side = ((self.time * 120.0).round() as usize + i) % 2 == 0;
                    let (pos, yaw) = self.arena.demo_respawn(team, right_side);
                    let boost = if self.unlimited_boost { 100.0 } else { CAR_BOOST_START };
                    self.cars[i].spawn_at(pos, yaw, boost, self.time);
                }
                continue;
            }
            let ctrl = controls.get(i).copied().unwrap_or_default();
            self.cars[i].step_continuous(
                ctrl,
                &self.arena,
                &self.curves,
                self.gravity_z,
                self.unlimited_boost,
                false,
                dt,
            );
            self.counters.car_steps += 1;
            self.check_boost_pads_for_car(i);
        }

        self.resolve_car_car_collisions();

        // Step ball on 120 Hz parity boundary (semigroup exp(-k*dt) + symplectic pos) + arena contacts
        self.ball.advance_parity_120hz(dt, self.gravity_z as f64);
        self.counters.ball_analytical_steps += 1;
        let impact = self.ball.resolve_arena_contacts(&self.arena, 1.0);
        if impact > 0.0 {
            self.outcomes.push(SimOutcomeEvent::BallBounce {
                time: self.time,
                speed: impact,
                pos: self.ball.pos,
            });
        }

        for car in &mut self.cars {
            if let Some((spd, fr)) = self.ball.collide_with_car(car, &self.curves, self.time) {
                self.outcomes.push(SimOutcomeEvent::BallHit {
                    time: self.time,
                    car_id: car.id,
                    speed: spd,
                    flip_reset: fr,
                });
            }
        }
        let _ = self.check_goal();
    }

    pub fn is_valid_event_helper(&self, ev: &SimEvent) -> bool {
        self.is_event_valid(ev)
    }
}

/// RocketSim `BUMP_VEL_AMOUNT_GROUND_CURVE` {0: 5/6, 1400: 1100, 2200: 1530} /
/// `BUMP_VEL_AMOUNT_AIR_CURVE` {0: 5/6, 1400: 1390, 2200: 1945}: bump speed imparted
/// to the victim along the attacker's velocity direction.
#[inline]
fn bump_vel_curve(speed: f32, victim_on_ground: bool) -> f32 {
    let (mid, hi) = if victim_on_ground { (1100.0, 1530.0) } else { (1390.0, 1945.0) };
    let lo = 5.0 / 6.0;
    if speed <= 0.0 {
        lo
    } else if speed < 1400.0 {
        lo + (mid - lo) * (speed / 1400.0)
    } else if speed < 2200.0 {
        mid + (hi - mid) * ((speed - 1400.0) / 800.0)
    } else {
        hi
    }
}

/// RocketSim `BUMP_UPWARD_VEL_AMOUNT_CURVE` {0: 2/6, 1400: 278, 2200: 417}.
#[inline]
fn bump_up_curve(speed: f32) -> f32 {
    let lo = 2.0 / 6.0;
    if speed <= 0.0 {
        lo
    } else if speed < 1400.0 {
        lo + (278.0 - lo) * (speed / 1400.0)
    } else if speed < 2200.0 {
        278.0 + (417.0 - 278.0) * ((speed - 1400.0) / 800.0)
    } else {
        417.0
    }
}
