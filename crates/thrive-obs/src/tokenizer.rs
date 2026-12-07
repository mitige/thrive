//! Canonical 28-entity (32-padded) observation tokenizer (`Spec 02 §2.2`) with continuous
//! Fourier staleness encoding `phi(obs_age_secs)` and exact post-inversion X-mirror symmetry.

use crate::symmetry::{SymmetryTransform, canonical_zero};
use serde::{Deserialize, Serialize};
use std::f32::consts::TAU;
use thrive_math::{Mat3, Vec3};
use thrive_sim::{
    Arena, BIG_PAD_INDICES, BALL_MAX_ANG_VEL, BALL_MAX_SPEED, BallState, CAR_BOOST_MAX,
    CAR_MAX_ANG_VEL, CAR_MAX_SPEED, CarState, EventKind, EventSimWorld, FIELD_CEILING_Z,
    FIELD_HALF_LENGTH, FIELD_HALF_WIDTH, MatchPhase, SOCCAR_PAD_COORDS, Team,
};
use thrive_vision::PerceivedWorldView;

/// Exact semantic entity token count (`1 + 4 + 2 + 3 + 6 + 4 + 1 + 7 = 28`).
pub const ENTITY_COUNT: usize = 28;

/// Warp-aligned padded sequence length for Tensor Core `m16n8k16` FlashAttention-2.
pub const PADDED_ENTITY_COUNT: usize = 32;

/// Fixed per-token raw feature width (`Spec 02 §2.2` Ego Token = 60 floats).
pub const RAW_ENTITY_FEAT_DIM: usize = 60;

/// Number of entity token type embeddings (`0..8`).
pub const ENTITY_TYPE_COUNT: usize = 8;

/// Dimension of continuous Fourier staleness encoding `phi(obs_age_secs)` (4 sin/cos pairs).
pub const FOURIER_AGE_DIM: usize = 8;

// Canonical token index offsets inside `[0..32]`
pub const IDX_EGO: usize = 0;
pub const IDX_BALL_START: usize = 1; // 1..5 (4 tokens: current ball + 3 TOI slices)
pub const IDX_TEAMMATE_START: usize = 5; // 5..7 (2 tokens)
pub const IDX_OPPONENT_START: usize = 7; // 7..10 (3 tokens)
pub const IDX_BIG_PAD_START: usize = 10; // 10..16 (6 tokens)
pub const IDX_SMALL_ZONE_START: usize = 16; // 16..20 (4 tokens)
pub const IDX_GLOBAL: usize = 20; // 20 (1 token)
pub const IDX_WM_START: usize = 21; // 21..28 (7 tokens)

/// Entity token group discriminant matching `Spec 02 §2.2`.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum EntityType {
    Ego = 0,
    BallToi = 1,
    Teammate = 2,
    Opponent = 3,
    BigPad = 4,
    SmallPadZone = 5,
    Global = 6,
    WorkingMemory = 7,
}

/// Log-warped bounded scalar staleness matching [`fourier_staleness_encode`] so unseen entity
/// tokens (`obs_age_secs` reaching `20..300 s` during long rallies) never flood per-type
/// `RMSNorm` and crush normalized `[-1, 1]` geometry (`BigPad`, `SmallPadZone`, `Teammate`,
/// `Opponent`, `Ball`, `WorkingMemory`). Maps `0 s -> 0.0`, `1 s -> 0.202`, `3 s -> 0.404`,
/// `10 s -> 0.698`, `30 s -> 1.000`, `120 s -> 1.397` (clamped to `[0.0, 1.5]`).
/// Raw seconds remain untouched in `obs.obs_ages` and inside `fourier_staleness_encode`.
#[inline]
pub fn norm_obs_age(obs_age_secs: f32) -> f32 {
    const LN_31: f32 = 3.433_987_1;
    let a = (1.0_f32 + obs_age_secs.max(0.0)).ln() / LN_31;
    canonical_zero(a.clamp(0.0, 1.5))
}

/// Continuous Fourier staleness encoding `phi(obs_age_secs)` for 110° FOV memory age (`Spec 02 §2.2`).
///
/// Uses log-warped time `a = ln(1 + max(obs_age_secs, 0))` across 4 octave frequencies
/// so fresh (`0.0 s`), recent (`0.15 s`), and stale (`3.0 s`) observations are cleanly separable.
#[inline]
pub fn fourier_staleness_encode(obs_age_secs: f32) -> [f32; FOURIER_AGE_DIM] {
    let a = (1.0 + obs_age_secs.max(0.0)).ln();
    let mut out = [0.0_f32; FOURIER_AGE_DIM];
    for k in 0..4 {
        let freq = TAU * ((1u32 << k) as f32) / 8.0;
        let (s, c) = (freq * a).sin_cos();
        out[k * 2] = canonical_zero(s);
        out[k * 2 + 1] = canonical_zero(c);
    }
    out
}

mod serde_f32_arr {
    use serde::{Deserialize, Deserializer, Serialize, Serializer, de::Error};

    pub fn serialize<const N: usize, S: Serializer>(arr: &[f32; N], s: S) -> Result<S::Ok, S::Error> {
        arr.as_slice().serialize(s)
    }

    pub fn deserialize<'de, const N: usize, D: Deserializer<'de>>(d: D) -> Result<[f32; N], D::Error> {
        let v = Vec::<f32>::deserialize(d)?;
        v.try_into()
            .map_err(|bad: Vec<f32>| D::Error::invalid_length(bad.len(), &format!("{N}").as_str()))
    }
}

mod serde_token_matrix {
    use super::{PADDED_ENTITY_COUNT, RAW_ENTITY_FEAT_DIM};
    use serde::{Deserialize, Deserializer, Serialize, Serializer, de::Error};

    pub fn serialize<S: Serializer>(
        mat: &[[f32; RAW_ENTITY_FEAT_DIM]; PADDED_ENTITY_COUNT],
        s: S,
    ) -> Result<S::Ok, S::Error> {
        let rows: Vec<&[f32]> = mat.iter().map(|r| r.as_slice()).collect();
        rows.serialize(s)
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(
        d: D,
    ) -> Result<[[f32; RAW_ENTITY_FEAT_DIM]; PADDED_ENTITY_COUNT], D::Error> {
        let rows = Vec::<Vec<f32>>::deserialize(d)?;
        if rows.len() != PADDED_ENTITY_COUNT {
            return Err(D::Error::invalid_length(rows.len(), &"32"));
        }
        let mut out = [[0.0_f32; RAW_ENTITY_FEAT_DIM]; PADDED_ENTITY_COUNT];
        for (i, r) in rows.into_iter().enumerate() {
            if r.len() != RAW_ENTITY_FEAT_DIM {
                return Err(D::Error::invalid_length(r.len(), &"60"));
            }
            out[i].copy_from_slice(&r);
        }
        Ok(out)
    }
}

/// One retrieved slot from `thrive-memory`'s 16-slot latent working scratchpad or an active
/// Gollwitzer `ImplementationIntention` cue token (`Spec 02 §2.2`, slots `21..28`).
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct WorkingMemorySlot {
    pub valid: bool,
    pub is_intention_cue: bool,
    pub age_secs: f32,
    pub confidence: f32,
    #[serde(with = "serde_f32_arr")]
    pub features: [f32; 48],
}

impl Default for WorkingMemorySlot {
    fn default() -> Self {
        Self {
            valid: false,
            is_intention_cue: false,
            age_secs: 0.0,
            confidence: 0.0,
            features: [0.0; 48],
        }
    }
}

/// Auxiliary cognitive, motor, camera, and event context injected into Ego, Global, and WM tokens.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ObsContext {
    pub prev_motor_spline: [f32; 11],
    pub camera_triplet: [f32; 3],
    pub homeostatic_drives: [f32; 6],
    pub event_kind: EventKind,
    pub dt_event_secs: f32,
    /// Non-leaking CCS / craving summary scalars for the Global token.
    pub ccs_summary: [f32; 4],
    pub working_memory: [WorkingMemorySlot; 7],
    pub is_kickoff: bool,
}

impl Default for ObsContext {
    fn default() -> Self {
        Self {
            prev_motor_spline: [0.0; 11],
            camera_triplet: [1.0, 0.0, 0.0],
            homeostatic_drives: [0.0; 6],
            event_kind: EventKind::CognitiveWakeup,
            dt_event_secs: 1.0 / 30.0,
            ccs_summary: [0.0; 4],
            working_memory: [WorkingMemorySlot::default(); 7],
            is_kickoff: false,
        }
    }
}

/// Complete padded 32-token canonical observation ready for `thrive-brain` (`[32, 60]`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CanonicalObservation {
    #[serde(with = "serde_token_matrix")]
    pub tokens: [[f32; RAW_ENTITY_FEAT_DIM]; PADDED_ENTITY_COUNT],
    pub entity_types: [u8; PADDED_ENTITY_COUNT],
    pub valid_mask: [f32; PADDED_ENTITY_COUNT],
    pub obs_ages: [f32; PADDED_ENTITY_COUNT],
    pub fourier_ages: [[f32; FOURIER_AGE_DIM]; PADDED_ENTITY_COUNT],
    pub inverted_team: bool,
    pub mirror_x: bool,
}

impl Default for CanonicalObservation {
    fn default() -> Self {
        Self {
            tokens: [[0.0; RAW_ENTITY_FEAT_DIM]; PADDED_ENTITY_COUNT],
            entity_types: [0; PADDED_ENTITY_COUNT],
            valid_mask: [0.0; PADDED_ENTITY_COUNT],
            obs_ages: [0.0; PADDED_ENTITY_COUNT],
            fourier_ages: [[0.0; FOURIER_AGE_DIM]; PADDED_ENTITY_COUNT],
            inverted_team: false,
            mirror_x: false,
        }
    }
}

impl CanonicalObservation {
    /// Flatten `[32, 60]` tokens into a contiguous `1920`-element `Vec<f32>` for GPU transfer.
    pub fn to_flat_vec(&self) -> Vec<f32> {
        let mut out = Vec::with_capacity(PADDED_ENTITY_COUNT * RAW_ENTITY_FEAT_DIM);
        for tok in &self.tokens {
            out.extend_from_slice(tok);
        }
        out
    }

    /// Count of active valid tokens (`valid_mask[i] > 0.5`).
    pub fn valid_token_count(&self) -> usize {
        self.valid_mask.iter().filter(|&&m| m > 0.5).count()
    }
}

#[inline]
fn norm_pos(p: Vec3) -> [f32; 3] {
    [
        canonical_zero(p.x / FIELD_HALF_WIDTH),
        canonical_zero(p.y / FIELD_HALF_LENGTH),
        canonical_zero(p.z / FIELD_CEILING_Z),
    ]
}

#[inline]
fn norm_car_vel(v: Vec3) -> [f32; 3] {
    [
        canonical_zero(v.x / CAR_MAX_SPEED),
        canonical_zero(v.y / CAR_MAX_SPEED),
        canonical_zero(v.z / CAR_MAX_SPEED),
    ]
}

#[inline]
fn norm_ball_vel(v: Vec3) -> [f32; 3] {
    [
        canonical_zero(v.x / BALL_MAX_SPEED),
        canonical_zero(v.y / BALL_MAX_SPEED),
        canonical_zero(v.z / BALL_MAX_SPEED),
    ]
}

#[inline]
fn norm_body_rel(ego_pos: Vec3, ego_rot: &Mat3, world_pos: Vec3) -> [f32; 3] {
    let rel = ego_rot.transpose_mul_vec3(world_pos - ego_pos);
    [
        canonical_zero(rel.x / FIELD_HALF_LENGTH),
        canonical_zero(rel.y / FIELD_HALF_LENGTH),
        canonical_zero(rel.z / FIELD_CEILING_Z),
    ]
}

#[inline]
fn norm_body_vel(ego_rot: &Mat3, rel_vel: Vec3, scale: f32) -> [f32; 3] {
    let rv = ego_rot.transpose_mul_vec3(rel_vel);
    [
        canonical_zero(rv.x / scale),
        canonical_zero(rv.y / scale),
        canonical_zero(rv.z / scale),
    ]
}

#[derive(Clone, Copy)]
struct CanonCarRecord {
    id: u32,
    is_ally: bool,
    pos: Vec3,
    vel: Vec3,
    rot: Mat3,
    ang_vel: Vec3,
    boost: f32,
    on_ground: bool,
    is_supersonic: bool,
    has_flip_reset: bool,
    is_demolished: bool,
    demo_timer: f32,
    steadiness: f32,
    in_fov: bool,
    obs_age_secs: f32,
    has_been_seen: bool,
}

#[derive(Clone, Copy)]
struct CanonPadRecord {
    pos: Vec3,
    is_big: bool,
    is_active: bool,
    cooldown: f32,
    in_fov: bool,
    obs_age_secs: f32,
}

/// Compute the 6 canonical antecedent homeostatic drive deviations strictly from `ego` HUD state
/// and perceived (110° FOV + SCAN + object-permanence filtered) ball position — zero occluded
/// raw-ball leakage, exact post-inversion X-mirror invariance (`KS-5`), and 1:1 parity with GPU
/// `vm_vision_and_canonical_obs` (`auto_drives = 1`).
#[must_use]
pub fn perceived_homeostatic_drives(
    world: &EventSimWorld,
    ego_car_id: u32,
    perceived: Option<&PerceivedWorldView>,
) -> [f32; 6] {
    let Some(ego_live) = world
        .cars
        .iter()
        .find(|c| c.id == ego_car_id)
        .or_else(|| world.cars.first())
    else {
        return [0.0; 6];
    };
    let raw_ball_pos = perceived.map(|pv| pv.ball.pos).unwrap_or(world.ball.pos);
    let raw_ego_pos = perceived.map(|pv| pv.ego_glided_pos).unwrap_or(ego_live.pos);
    let sign = if ego_live.team == Team::Orange { -1.0_f32 } else { 1.0_f32 };
    let ball_d = (raw_ball_pos - raw_ego_pos).length();
    [
        canonical_zero(((35.0 - ego_live.boost) / 65.0).clamp(-1.0, 1.0)),
        canonical_zero(((900.0 - ego_live.vel.length()) / 1400.0).clamp(-1.0, 1.0)),
        canonical_zero(((ball_d - 1600.0) / 3000.0).clamp(-1.0, 1.0)),
        canonical_zero(((-(raw_ball_pos.y * sign) - 1800.0) / 3200.0).clamp(-1.0, 1.0)),
        canonical_zero(if ego_live.on_ground {
            -0.2
        } else {
            (raw_ego_pos.z / 800.0).clamp(0.0, 1.0)
        }),
        if ego_live.is_demolished { 1.0 } else { 0.0 },
    ]
}

/// Build the complete 28-entity (32-padded) canonical observation tensor (`Spec 02 §2`)
/// using exact **Post-Inversion X-Mirror Canonicalization**.
///
/// If `perceived` is `Some`, uses `thrive-vision`'s 110° FOV object-permanence states,
/// `obs_age_secs`, camera triplet, and Channel-B `steadiness`; if `None`, reads directly
/// from `world` (zero-delay omniscient `machine` view).
pub fn build_canonical_observation(
    world: &EventSimWorld,
    ego_car_id: u32,
    perceived: Option<&PerceivedWorldView>,
    ctx: &ObsContext,
) -> CanonicalObservation {
    let mut obs = CanonicalObservation::default();

    // Assign static entity_types across all 28 active slots
    obs.entity_types[IDX_EGO] = EntityType::Ego as u8;
    for i in IDX_BALL_START..(IDX_BALL_START + 4) {
        obs.entity_types[i] = EntityType::BallToi as u8;
    }
    for i in IDX_TEAMMATE_START..(IDX_TEAMMATE_START + 2) {
        obs.entity_types[i] = EntityType::Teammate as u8;
    }
    for i in IDX_OPPONENT_START..(IDX_OPPONENT_START + 3) {
        obs.entity_types[i] = EntityType::Opponent as u8;
    }
    for i in IDX_BIG_PAD_START..(IDX_BIG_PAD_START + 6) {
        obs.entity_types[i] = EntityType::BigPad as u8;
    }
    for i in IDX_SMALL_ZONE_START..(IDX_SMALL_ZONE_START + 4) {
        obs.entity_types[i] = EntityType::SmallPadZone as u8;
    }
    obs.entity_types[IDX_GLOBAL] = EntityType::Global as u8;
    for i in IDX_WM_START..(IDX_WM_START + 7) {
        obs.entity_types[i] = EntityType::WorkingMemory as u8;
    }

    let Some(ego_live) = world
        .cars
        .iter()
        .find(|c| c.id == ego_car_id)
        .or_else(|| world.cars.first())
    else {
        return obs;
    };

    // Perceived raw ball & ego positions determine Step 1 (team inversion) -> Step 2 (post-inversion X-mirror)
    let (raw_ball_pos, raw_ball_vel, raw_ball_ang, ball_in_fov, ball_age, ball_last_touch_car, ball_last_touch_team) =
        if let Some(pv) = perceived {
            (
                pv.ball.pos,
                pv.ball.vel,
                pv.ball.ang_vel,
                pv.ball.in_fov,
                pv.ball.obs_age_secs,
                pv.ball.last_touch_car,
                pv.ball.last_touch_team,
            )
        } else {
            (
                world.ball.pos,
                world.ball.vel,
                world.ball.ang_vel,
                true,
                0.0,
                world.ball.last_touch_car,
                world.ball.last_touch_team,
            )
        };

    let raw_ego_pos = perceived.map(|pv| pv.ego_glided_pos).unwrap_or(ego_live.pos);
    let sym = SymmetryTransform::from_raw(ego_live.team, raw_ball_pos, raw_ego_pos);
    obs.inverted_team = sym.invert_team;
    obs.mirror_x = sym.mirror_x;

    // -----------------------------------------------------------------------
    // 1. Canonical Ego state & Token 0 (exact 60 floats per Spec 02 §2.2)
    // -----------------------------------------------------------------------
    let ego_pos = sym.vec(raw_ego_pos);
    let ego_vel = sym.vec(ego_live.vel);
    let ego_rot = sym.rot(ego_live.rot);
    let ego_ang_world = sym.ang_vel(ego_live.ang_vel);
    let ego_ang_body = ego_rot.transpose_mul_vec3(ego_ang_world);
    let ego_surf_n = sym.vec(ego_live.surface_normal);
    let ego_flip_dir = sym.flip_dir_xy(ego_live.flip_torque_local);
    let motor_spline = sym.motor_spline(ctx.prev_motor_spline);
    let raw_cam = perceived.map(|pv| pv.camera_triplet).unwrap_or(ctx.camera_triplet);
    let cam = sym.camera_triplet(raw_cam);

    {
        let t = &mut obs.tokens[IDX_EGO];
        let p = norm_pos(ego_pos);
        let v = norm_car_vel(ego_vel);
        let fwd = ego_rot.forward();
        let up = ego_rot.up();
        let boost_norm = (ego_live.boost / CAR_BOOST_MAX).clamp(0.0, 1.0);
        let has_contact = ego_live.on_ground || ego_live.wheels_on_surface > 0;
        let is_wall = has_contact && ego_surf_n.z.abs() < 0.7;

        t[0..3].copy_from_slice(&p);
        t[3..6].copy_from_slice(&v);
        t[6] = canonical_zero(fwd.x);
        t[7] = canonical_zero(fwd.y);
        t[8] = canonical_zero(fwd.z);
        t[9] = canonical_zero(up.x);
        t[10] = canonical_zero(up.y);
        t[11] = canonical_zero(up.z);
        t[12] = canonical_zero(ego_ang_body.x / CAR_MAX_ANG_VEL);
        t[13] = canonical_zero(ego_ang_body.y / CAR_MAX_ANG_VEL);
        t[14] = canonical_zero(ego_ang_body.z / CAR_MAX_ANG_VEL);
        t[15] = canonical_zero(ego_vel.length() / CAR_MAX_SPEED);
        t[16] = canonical_zero(boost_norm);
        t[17] = canonical_zero(boost_norm.sqrt());
        t[18] = if ego_live.on_ground { 1.0 } else { 0.0 };
        t[19] = canonical_zero(ego_live.wheels_contact_avg);
        t[20] = if ego_live.is_supersonic { 1.0 } else { 0.0 };
        t[21] = canonical_zero(ego_live.handbrake_blend);
        t[22] = if ego_live.has_jumped { 1.0 } else { 0.0 };
        t[23] = if ego_live.has_double_jumped { 1.0 } else { 0.0 };
        t[24] = if ego_live.has_flipped { 1.0 } else { 0.0 };
        t[25] = if ego_live.is_holding_jump { 1.0 } else { 0.0 };
        t[26] = if ego_live.is_flipping { 1.0 } else { 0.0 };
        t[27] = if ego_live.has_flip_reset { 1.0 } else { 0.0 };
        t[28] = if ego_live.got_flip_reset { 1.0 } else { 0.0 };
        t[29] = canonical_zero((ego_live.jump_time as f32).clamp(0.0, 2.0));
        t[30] = canonical_zero((ego_live.air_time_since_jump as f32).clamp(0.0, 2.0));
        t[31] = canonical_zero((ego_live.flip_timer as f32).clamp(-1.0, 2.0));
        t[32] = canonical_zero((ego_live.boost_time as f32).clamp(0.0, 2.0));
        t[33] = ego_flip_dir[0];
        t[34] = ego_flip_dir[1];
        t[35] = if has_contact { 1.0 } else { 0.0 };
        t[36] = canonical_zero(ego_surf_n.x);
        t[37] = canonical_zero(ego_surf_n.y);
        t[38] = canonical_zero(ego_surf_n.z);
        t[39] = if is_wall { 1.0 } else { 0.0 };
        t[40..51].copy_from_slice(&motor_spline);
        t[51] = cam[0];
        t[52] = canonical_zero(cam[1] / 1.45);
        t[53] = cam[2];
        for k in 0..6 {
            t[54 + k] = canonical_zero(ctx.homeostatic_drives[k]);
        }

        obs.valid_mask[IDX_EGO] = 1.0;
        obs.obs_ages[IDX_EGO] = 0.0;
        obs.fourier_ages[IDX_EGO] = fourier_staleness_encode(0.0);
    }

    // -----------------------------------------------------------------------
    // 2. Ball + 3 Analytical Exponential-Drag TOI Slices (Tokens 1..5)
    // -----------------------------------------------------------------------
    let ball_pos = sym.vec(raw_ball_pos);
    let ball_vel = sym.vec(raw_ball_vel);
    let ball_ang = sym.ang_vel(raw_ball_ang);
    let ball_fourier = fourier_staleness_encode(ball_age);

    // Threat-frame axes (own goal at (0, -5120, 0), opp goal at (0, +5120, 0))
    let own_goal = Vec3::new(0.0, -FIELD_HALF_LENGTH, 0.0);
    let opp_goal = Vec3::new(0.0, FIELD_HALF_LENGTH, 0.0);
    let danger_axis = (own_goal - ball_pos).normalized_or(-Vec3::Y);
    let lateral_axis = Vec3::Z.cross(danger_axis).normalized_or(Vec3::X);

    {
        let t = &mut obs.tokens[IDX_BALL_START];
        let bp = norm_pos(ball_pos);
        let bv = norm_ball_vel(ball_vel);
        let brel_p = norm_body_rel(ego_pos, &ego_rot, ball_pos);
        let brel_v = norm_body_vel(&ego_rot, ball_vel - ego_vel, BALL_MAX_SPEED);
        let bspin = [
            canonical_zero(ball_ang.x / BALL_MAX_ANG_VEL),
            canonical_zero(ball_ang.y / BALL_MAX_ANG_VEL),
            canonical_zero(ball_ang.z / BALL_MAX_ANG_VEL),
        ];

        t[0..3].copy_from_slice(&bp);
        t[3..6].copy_from_slice(&bv);
        t[6..9].copy_from_slice(&brel_p);
        t[9..12].copy_from_slice(&brel_v);
        t[12..15].copy_from_slice(&bspin);
        t[15] = canonical_zero(ball_vel.length() / BALL_MAX_SPEED);
        t[16] = if ball_pos.z <= world.ball.radius + 3.0 && ball_vel.z.abs() < 40.0 {
            1.0
        } else {
            0.0
        };
        // last_touch one-hot: [none, ego, ally, opponent]
        let (lt_none, lt_ego, lt_ally, lt_opp) = match (ball_last_touch_car, ball_last_touch_team) {
            (Some(cid), _) if cid == ego_live.id => (0.0, 1.0, 0.0, 0.0),
            (_, Some(tm)) if tm == ego_live.team => (0.0, 0.0, 1.0, 0.0),
            (_, Some(_)) => (0.0, 0.0, 0.0, 1.0),
            _ => (1.0, 0.0, 0.0, 0.0),
        };
        t[17] = lt_none;
        t[18] = lt_ego;
        t[19] = lt_ally;
        t[20] = lt_opp;
        // Threat-frame danger & lateral projections of ball velocity and ego-to-ball vector
        t[21] = canonical_zero(ball_vel.dot(danger_axis) / BALL_MAX_SPEED);
        t[22] = canonical_zero(ball_vel.dot(lateral_axis) / BALL_MAX_SPEED);
        t[23] = canonical_zero((ego_pos - ball_pos).dot(danger_axis) / FIELD_HALF_LENGTH);
        t[24] = canonical_zero((ego_pos - ball_pos).dot(lateral_axis) / FIELD_HALF_WIDTH);
        t[25] = canonical_zero(ego_pos.distance(ball_pos) / (FIELD_HALF_LENGTH * 2.0));
        t[26] = if ball_in_fov { 1.0 } else { 0.0 };
        t[27] = norm_obs_age(ball_age);
        t[28..36].copy_from_slice(&ball_fourier);
        // Slice selector one-hot: current ball = slot 0
        t[36] = 1.0;

        obs.valid_mask[IDX_BALL_START] = 1.0;
        obs.obs_ages[IDX_BALL_START] = canonical_zero(ball_age);
        obs.fourier_ages[IDX_BALL_START] = ball_fourier;
    }

    // Compute 3 analytical TOI preview slices directly in canonical space (exact arena symmetry!)
    let mut canon_ball = BallState::new();
    canon_ball.radius = world.ball.radius;
    canon_ball.pos = ball_pos;
    canon_ball.vel = ball_vel;
    canon_ball.ang_vel = ball_ang;
    let preview_arena = Arena::soccar();
    let slices = canon_ball.preview_slices(&preview_arena, world.gravity_z as f64);

    for (s_idx, slice) in slices.iter().enumerate() {
        let tok_idx = IDX_BALL_START + 1 + s_idx;
        let t = &mut obs.tokens[tok_idx];
        t[0..3].copy_from_slice(&norm_pos(slice.pos));
        t[3..6].copy_from_slice(&norm_ball_vel(slice.vel));
        t[6..9].copy_from_slice(&norm_body_rel(ego_pos, &ego_rot, slice.pos));
        t[9..12].copy_from_slice(&norm_body_vel(&ego_rot, slice.vel - ego_vel, BALL_MAX_SPEED));
        t[12] = canonical_zero(slice.normal.x);
        t[13] = canonical_zero(slice.normal.y);
        t[14] = canonical_zero(slice.normal.z);
        t[15] = canonical_zero(slice.dt / 3.0);
        t[16] = if slice.has_bounce { 1.0 } else { 0.0 };
        t[17] = canonical_zero(slice.pos.distance(ego_pos) / (FIELD_HALF_LENGTH * 2.0));
        t[18] = canonical_zero(slice.pos.distance(own_goal) / (FIELD_HALF_LENGTH * 2.0));
        t[19] = canonical_zero(slice.pos.distance(opp_goal) / (FIELD_HALF_LENGTH * 2.0));
        t[26] = if ball_in_fov { 1.0 } else { 0.0 };
        t[27] = norm_obs_age(ball_age);
        t[28..36].copy_from_slice(&ball_fourier);
        t[37 + s_idx] = 1.0;

        obs.valid_mask[tok_idx] = 1.0;
        obs.obs_ages[tok_idx] = canonical_zero(ball_age);
        obs.fourier_ages[tok_idx] = ball_fourier;
    }

    // -----------------------------------------------------------------------
    // 3. Teammates (Tokens 5..7) & Opponents (Tokens 7..10)
    // -----------------------------------------------------------------------
    let mut allies: Vec<CanonCarRecord> = Vec::with_capacity(2);
    let mut opps: Vec<CanonCarRecord> = Vec::with_capacity(3);

    if let Some(pv) = perceived {
        for pc in &pv.cars {
            if pc.seen.id == ego_live.id {
                continue;
            }
            let rec = CanonCarRecord {
                id: pc.seen.id,
                is_ally: pc.seen.team == ego_live.team,
                pos: sym.vec(pc.seen.pos),
                vel: sym.vec(pc.seen.vel),
                rot: sym.rot(pc.seen.rot),
                ang_vel: sym.ang_vel(pc.seen.ang_vel),
                boost: pc.seen.boost,
                on_ground: pc.seen.on_ground,
                is_supersonic: pc.seen.is_supersonic,
                has_flip_reset: pc.seen.has_flip_reset,
                is_demolished: pc.seen.is_demolished,
                demo_timer: if pc.seen.is_demolished {
                    (pc.seen.respawn_at - world.time).max(0.0) as f32
                } else {
                    0.0
                },
                steadiness: pc.steadiness,
                in_fov: pc.seen.in_fov,
                obs_age_secs: pc.seen.obs_age_secs,
                has_been_seen: pc.seen.has_been_seen,
            };
            if rec.is_ally {
                allies.push(rec);
            } else {
                opps.push(rec);
            }
        }
    } else {
        for car in &world.cars {
            if car.id == ego_live.id {
                continue;
            }
            let rec = CanonCarRecord {
                id: car.id,
                is_ally: car.team == ego_live.team,
                pos: sym.vec(car.pos),
                vel: sym.vec(car.vel),
                rot: sym.rot(car.rot),
                ang_vel: sym.ang_vel(car.ang_vel),
                boost: car.boost,
                on_ground: car.on_ground,
                is_supersonic: car.is_supersonic,
                has_flip_reset: car.has_flip_reset,
                is_demolished: car.is_demolished,
                demo_timer: if car.is_demolished {
                    (car.respawn_at - world.time).max(0.0) as f32
                } else {
                    0.0
                },
                steadiness: 1.0,
                in_fov: true,
                obs_age_secs: 0.0,
                has_been_seen: true,
            };
            if rec.is_ally {
                allies.push(rec);
            } else {
                opps.push(rec);
            }
        }
    }

    // Deterministic permutation-invariant sorting strictly in canonical space (distance to ball, then ego, then x)
    let sort_key = |c: &CanonCarRecord| {
        (
            c.pos.distance_sq(ball_pos),
            c.pos.distance_sq(ego_pos),
            c.pos.x,
            c.pos.y,
            c.id,
        )
    };
    allies.sort_by(|a, b| {
        let ka = sort_key(a);
        let kb = sort_key(b);
        ka.0.total_cmp(&kb.0)
            .then_with(|| ka.1.total_cmp(&kb.1))
            .then_with(|| ka.2.total_cmp(&kb.2))
            .then_with(|| ka.3.total_cmp(&kb.3))
    });
    opps.sort_by(|a, b| {
        // Threat score: closest to ball + proximity to our own goal
        let ta = a.pos.distance(ball_pos) + 0.25 * a.pos.distance(own_goal);
        let tb = b.pos.distance(ball_pos) + 0.25 * b.pos.distance(own_goal);
        ta.total_cmp(&tb)
            .then_with(|| a.pos.distance_sq(ego_pos).total_cmp(&b.pos.distance_sq(ego_pos)))
            .then_with(|| a.pos.x.total_cmp(&b.pos.x))
            .then_with(|| a.pos.y.total_cmp(&b.pos.y))
    });

    let write_car_token = |obs: &mut CanonicalObservation, tok_idx: usize, rec: &CanonCarRecord| {
        let f_age = fourier_staleness_encode(rec.obs_age_secs);
        let t = &mut obs.tokens[tok_idx];
        let body_ang = rec.rot.transpose_mul_vec3(rec.ang_vel);
        let fwd = rec.rot.forward();
        let up = rec.rot.up();
        let b_norm = (rec.boost / CAR_BOOST_MAX).clamp(0.0, 1.0);

        t[0..3].copy_from_slice(&norm_pos(rec.pos));
        t[3..6].copy_from_slice(&norm_car_vel(rec.vel));
        t[6..9].copy_from_slice(&norm_body_rel(ego_pos, &ego_rot, rec.pos));
        t[9..12].copy_from_slice(&norm_body_vel(&ego_rot, rec.vel - ego_vel, CAR_MAX_SPEED));
        t[12] = canonical_zero(fwd.x);
        t[13] = canonical_zero(fwd.y);
        t[14] = canonical_zero(fwd.z);
        t[15] = canonical_zero(up.x);
        t[16] = canonical_zero(up.y);
        t[17] = canonical_zero(up.z);
        t[18] = canonical_zero(body_ang.x / CAR_MAX_ANG_VEL);
        t[19] = canonical_zero(body_ang.y / CAR_MAX_ANG_VEL);
        t[20] = canonical_zero(body_ang.z / CAR_MAX_ANG_VEL);
        t[21] = canonical_zero(b_norm);
        t[22] = canonical_zero(b_norm.sqrt());
        t[23] = if rec.on_ground { 1.0 } else { 0.0 };
        t[24] = if rec.is_supersonic { 1.0 } else { 0.0 };
        t[25] = if rec.has_flip_reset { 1.0 } else { 0.0 };
        t[26] = if rec.is_demolished { 1.0 } else { 0.0 };
        t[27] = canonical_zero((rec.demo_timer / 3.0).clamp(0.0, 1.0));
        t[28] = canonical_zero(rec.pos.distance(ball_pos) / (FIELD_HALF_LENGTH * 2.0));
        t[29] = canonical_zero(rec.pos.distance(ego_pos) / (FIELD_HALF_LENGTH * 2.0));
        t[30] = canonical_zero(rec.steadiness);
        t[31] = if rec.in_fov { 1.0 } else { 0.0 };
        t[32] = norm_obs_age(rec.obs_age_secs);
        t[33..41].copy_from_slice(&f_age);

        obs.valid_mask[tok_idx] = 1.0;
        obs.obs_ages[tok_idx] = canonical_zero(rec.obs_age_secs);
        obs.fourier_ages[tok_idx] = f_age;
    };

    for (i, ally) in allies.iter().take(2).enumerate() {
        write_car_token(&mut obs, IDX_TEAMMATE_START + i, ally);
    }
    for (i, opp) in opps.iter().take(3).enumerate() {
        write_car_token(&mut obs, IDX_OPPONENT_START + i, opp);
    }

    // -----------------------------------------------------------------------
    // 4. Canonical 34 Boost Pads -> 6 Big Pads (10..16) + 4 Small-Pad Zones (16..20)
    // -----------------------------------------------------------------------
    let mut canon_pads = [CanonPadRecord {
        pos: Vec3::ZERO,
        is_big: false,
        is_active: true,
        cooldown: 0.0,
        in_fov: true,
        obs_age_secs: 0.0,
    }; 34];

    for (canon_idx, slot) in canon_pads.iter_mut().enumerate() {
        let raw_idx = sym.raw_pad_index(canon_idx);
        let (cx, cy, cz, cbig) = SOCCAR_PAD_COORDS[canon_idx];
        let cpos = Vec3::new(cx, cy, cz);

        if let Some(pv) = perceived
            && let Some(sp) = pv.boost_pads.get(raw_idx)
        {
            *slot = CanonPadRecord {
                pos: cpos,
                is_big: cbig,
                is_active: sp.estimated_active(world.time),
                cooldown: sp.estimated_cooldown(world.time),
                in_fov: sp.in_fov,
                obs_age_secs: sp.obs_age_secs,
            };
        } else if let Some(lp) = world.arena.boost_pads.get(raw_idx) {
            *slot = CanonPadRecord {
                pos: cpos,
                is_big: cbig,
                is_active: lp.is_active,
                cooldown: lp.remaining_cooldown(world.time),
                in_fov: true,
                obs_age_secs: 0.0,
            };
        }
    }

    // 6 Big Boost Pad tokens (`BIG_PAD_INDICES = [3, 4, 15, 18, 29, 30]`)
    for (slot_i, &pad_idx) in BIG_PAD_INDICES.iter().enumerate() {
        let pad = canon_pads[pad_idx];
        let tok_idx = IDX_BIG_PAD_START + slot_i;
        let f_age = fourier_staleness_encode(pad.obs_age_secs);
        let avail = 1.0 / (1.0 + pad.cooldown.max(0.0) / 10.0);
        let dist = ego_pos.distance(pad.pos);

        let t = &mut obs.tokens[tok_idx];
        t[0..3].copy_from_slice(&norm_pos(pad.pos));
        t[3..6].copy_from_slice(&norm_body_rel(ego_pos, &ego_rot, pad.pos));
        t[6] = canonical_zero(dist / (FIELD_HALF_LENGTH * 2.0));
        t[7] = canonical_zero(avail);
        t[8] = if pad.is_active { 1.0 } else { 0.0 };
        t[9] = canonical_zero((pad.cooldown / 10.0).clamp(0.0, 1.0));
        t[10] = if pad.in_fov { 1.0 } else { 0.0 };
        t[11] = norm_obs_age(pad.obs_age_secs);
        t[12..20].copy_from_slice(&f_age);

        obs.valid_mask[tok_idx] = 1.0;
        obs.obs_ages[tok_idx] = canonical_zero(pad.obs_age_secs);
        obs.fourier_ages[tok_idx] = f_age;
    }

    // 4 Small-Pad Zone tokens: 0=own-left (x<0,y<0), 1=own-right (x>0,y<0), 2=opp-left (x<0,y>0), 3=opp-right (x>0,y>0).
    // Centerline pads (|x| <= 1.0) or midline pads (|y| <= 1.0) contribute symmetrically so X-mirror is bit-exact!
    for q in 0..4usize {
        let want_right = (q & 1) == 1;
        let want_opp = (q & 2) == 2;
        let mut total_w = 0.0_f32;
        let mut active_w = 0.0_f32;
        let mut ready_sum = 0.0_f32;
        let mut age_sum = 0.0_f32;
        let mut max_influence = 0.0_f32;
        let mut nearest_dist = f32::INFINITY;
        let mut nearest_pos = Vec3::ZERO;
        let mut has_active = false;

        for pad in &canon_pads {
            if pad.is_big {
                continue;
            }
            let x_match = if pad.pos.x.abs() <= 1.0 {
                0.5_f32
            } else if (pad.pos.x > 0.0) == want_right {
                1.0_f32
            } else {
                0.0_f32
            };
            let y_match = if pad.pos.y.abs() <= 1.0 {
                0.5_f32
            } else if (pad.pos.y > 0.0) == want_opp {
                1.0_f32
            } else {
                0.0_f32
            };
            let w = x_match * y_match;
            if w <= 0.0 {
                continue;
            }
            total_w += w;
            let readiness = 1.0 / (1.0 + pad.cooldown.max(0.0) / 4.0);
            ready_sum += w * readiness;
            age_sum += w * pad.obs_age_secs;
            if pad.is_active {
                active_w += w;
                let d = ego_pos.distance(pad.pos);
                let infl = (-d / 1200.0).exp();
                if infl > max_influence {
                    max_influence = infl;
                }
                if d < nearest_dist
                    || ((d - nearest_dist).abs() < 1e-4 && pad.pos.x.abs() < nearest_pos.x.abs())
                {
                    nearest_dist = d;
                    nearest_pos = pad.pos;
                    has_active = true;
                }
            }
        }

        let inv_tot = if total_w > 1e-6 { 1.0 / total_w } else { 0.0 };
        let density = active_w * inv_tot;
        let mean_readiness = ready_sum * inv_tot;
        let mean_age = age_sum * inv_tot;
        let f_age = fourier_staleness_encode(mean_age);
        let tok_idx = IDX_SMALL_ZONE_START + q;
        let t = &mut obs.tokens[tok_idx];

        t[q] = 1.0; // Quadrant one-hot
        t[4] = canonical_zero(max_influence);
        t[5] = canonical_zero(density);
        t[6] = canonical_zero(mean_readiness);
        if has_active {
            t[7..10].copy_from_slice(&norm_body_rel(ego_pos, &ego_rot, nearest_pos));
            t[10] = canonical_zero(nearest_dist / (FIELD_HALF_LENGTH * 2.0));
            t[11] = 1.0;
        }
        t[12] = norm_obs_age(mean_age);
        t[13..21].copy_from_slice(&f_age);

        obs.valid_mask[tok_idx] = 1.0;
        obs.obs_ages[tok_idx] = canonical_zero(mean_age);
        obs.fourier_ages[tok_idx] = f_age;
    }

    // -----------------------------------------------------------------------
    // 5. Global / Context Token (Token 20)
    // -----------------------------------------------------------------------
    {
        let (own_score, opp_score) = match ego_live.team {
            Team::Blue => (world.blue_score, world.orange_score),
            Team::Orange => (world.orange_score, world.blue_score),
        };
        let score_diff = (own_score as f32 - opp_score as f32) / 10.0;
        let is_ot = world.phase == MatchPhase::Overtime;
        let is_kickoff = ctx.is_kickoff
            || (ball_pos.x.abs() < 5.0
                && ball_pos.y.abs() < 5.0
                && ball_vel.length_sq() < 1.0);
        // Canonical kickoff priority: closest to ball among ego + seen teammates.
        // On distance-tied symmetric kickoffs (`|d_ego - d_ally| <= 10 uu`), tie-break in the
        // team-inverted (pre-`mirror_x`) frame where `-X` is team-left (facing `+Y` opponent goal),
        // so the true team-left car gets `1.0` and team-right gets `0.0` (180° Blue<->Orange
        // invariant; X-mirror invariant for all non-kickoff and asymmetric kickoff states, and
        // intentionally breaks X-mirror symmetry only on tied kickoffs per Rocket League convention).
        let ego_inv_x = if sym.mirror_x { -ego_pos.x } else { ego_pos.x };
        let ego_ball_d = ego_pos.distance(ball_pos);
        let is_left_goes = is_kickoff
            && allies.iter().all(|a| {
                if !a.has_been_seen {
                    return true;
                }
                let ad = a.pos.distance(ball_pos);
                let ally_inv_x = if sym.mirror_x { -a.pos.x } else { a.pos.x };
                ego_ball_d + 10.0 < ad || ((ego_ball_d - ad).abs() <= 10.0 && ego_inv_x <= ally_inv_x)
            });

        let to_own = own_goal - ball_pos;
        let to_opp = opp_goal - ball_pos;
        let own_d = to_own.length();
        let opp_d = to_opp.length();
        let to_own_dir = to_own.normalized_or(-Vec3::Y);
        let to_opp_dir = to_opp.normalized_or(Vec3::Y);

        let t = &mut obs.tokens[IDX_GLOBAL];
        t[0] = canonical_zero(score_diff);
        t[1] = canonical_zero((world.time_remaining as f32 / 300.0).clamp(0.0, 2.0));
        t[2] = if is_ot { 1.0 } else { 0.0 };
        t[3] = if is_kickoff { 1.0 } else { 0.0 };
        t[4] = if is_left_goes { 1.0 } else { 0.0 };
        t[5] = canonical_zero(((allies.len() + 1) as f32) / 3.0);
        t[6] = canonical_zero((opps.len() as f32) / 3.0);
        // Ball-to-own-goal & ball-to-opp-goal geometry (8 floats)
        t[7] = canonical_zero(to_own_dir.x);
        t[8] = canonical_zero(to_own_dir.y);
        t[9] = canonical_zero(to_own_dir.z);
        t[10] = canonical_zero(own_d / (FIELD_HALF_LENGTH * 2.0));
        t[11] = canonical_zero(to_opp_dir.x);
        t[12] = canonical_zero(to_opp_dir.y);
        t[13] = canonical_zero(to_opp_dir.z);
        t[14] = canonical_zero(opp_d / (FIELD_HALF_LENGTH * 2.0));
        // Event kind bucket + continuous ln(1 + dt_e / 0.01)
        let ev_bucket = match ctx.event_kind {
            EventKind::BallArenaToi | EventKind::CarBallToi | EventKind::CarArenaToi | EventKind::CarCarToi => 0,
            EventKind::GoalPlaneCross | EventKind::BoostPadEnter | EventKind::PadRespawn | EventKind::DemoRespawn => 1,
            EventKind::ContactIslandStep | EventKind::MotorSplineKnot => 2,
            EventKind::CognitiveWakeup => 3,
            EventKind::ExternalParitySync => 4,
            _ => 5,
        };
        t[15 + ev_bucket] = 1.0;
        t[21] = canonical_zero((1.0 + ctx.dt_event_secs.max(0.0) / 0.01).ln());
        // Non-leaking CCS / craving summary
        for k in 0..4 {
            t[22 + k] = canonical_zero(ctx.ccs_summary[k]);
        }

        obs.valid_mask[IDX_GLOBAL] = 1.0;
        obs.obs_ages[IDX_GLOBAL] = 0.0;
        obs.fourier_ages[IDX_GLOBAL] = fourier_staleness_encode(0.0);
    }

    // -----------------------------------------------------------------------
    // 6. Working Memory & Gollwitzer ImplementationIntention Slots (Tokens 21..28)
    // -----------------------------------------------------------------------
    for (i, wm) in ctx.working_memory.iter().enumerate() {
        let tok_idx = IDX_WM_START + i;
        if !wm.valid {
            obs.valid_mask[tok_idx] = 0.0;
            continue;
        }
        let f_age = fourier_staleness_encode(wm.age_secs);
        let t = &mut obs.tokens[tok_idx];
        t[0] = if wm.is_intention_cue { 1.0 } else { 0.0 };
        t[1] = canonical_zero(wm.confidence);
        t[2] = norm_obs_age(wm.age_secs);
        t[3] = 1.0; // slot valid
        t[4..12].copy_from_slice(&f_age);
        for k in 0..48 {
            t[12 + k] = canonical_zero(wm.features[k]);
        }

        obs.valid_mask[tok_idx] = 1.0;
        obs.obs_ages[tok_idx] = canonical_zero(wm.age_secs);
        obs.fourier_ages[tok_idx] = f_age;
    }

    // Slots 28..32 stay strictly zero with valid_mask = 0.0
    obs
}

/// Convenience helper: construct a physically mirrored twin of `world` (either 180° team-swap
/// or X-reflection) for `KS-5` equivariance verification and symmetry data augmentation.
pub fn mirror_world_x(world: &EventSimWorld) -> EventSimWorld {
    let mut w = world.clone();
    let sym = SymmetryTransform {
        invert_team: false,
        mirror_x: true,
    };
    w.ball.pos = sym.vec(w.ball.pos);
    w.ball.vel = sym.vec(w.ball.vel);
    w.ball.ang_vel = sym.ang_vel(w.ball.ang_vel);
    w.ball.rot = sym.rot(w.ball.rot);

    for car in &mut w.cars {
        car.pos = sym.vec(car.pos);
        car.vel = sym.vec(car.vel);
        car.rot = sym.rot(car.rot);
        car.ang_vel = sym.ang_vel(car.ang_vel);
        car.surface_normal = sym.vec(car.surface_normal);
        car.flip_torque_local.x = canonical_zero(-car.flip_torque_local.x);
    }

    let orig_pads = world.arena.boost_pads.clone();
    for i in 0..34.min(w.arena.boost_pads.len()) {
        let src = orig_pads[thrive_math::MIRROR_X_PAD_MAP[i]];
        w.arena.boost_pads[i].is_active = src.is_active;
        w.arena.boost_pads[i].respawn_at = src.respawn_at;
    }
    w
}

/// Construct an exact 180°-rotated Blue<->Orange team-swapped twin of `world` for `KS-5` verification.
pub fn invert_world_teams(world: &EventSimWorld) -> EventSimWorld {
    let mut w = world.clone();
    let sym = SymmetryTransform {
        invert_team: true,
        mirror_x: false,
    };
    std::mem::swap(&mut w.blue_score, &mut w.orange_score);
    w.ball.pos = sym.vec(w.ball.pos);
    w.ball.vel = sym.vec(w.ball.vel);
    w.ball.ang_vel = sym.ang_vel(w.ball.ang_vel);
    w.ball.rot = sym.rot(w.ball.rot);
    w.ball.last_touch_team = w.ball.last_touch_team.map(Team::opposite);

    for car in &mut w.cars {
        car.team = car.team.opposite();
        car.pos = sym.vec(car.pos);
        car.vel = sym.vec(car.vel);
        car.rot = sym.rot(car.rot);
        car.ang_vel = sym.ang_vel(car.ang_vel);
        car.surface_normal = sym.vec(car.surface_normal);
    }

    let orig_pads = world.arena.boost_pads.clone();
    for i in 0..34.min(w.arena.boost_pads.len()) {
        let src = orig_pads[33 - i];
        w.arena.boost_pads[i].is_active = src.is_active;
        w.arena.boost_pads[i].respawn_at = src.respawn_at;
    }
    w
}

/// Measure maximum element-wise absolute difference across all 32×60 token floats and masks.
pub fn max_observation_diff(a: &CanonicalObservation, b: &CanonicalObservation) -> f32 {
    let mut max_d = 0.0_f32;
    for i in 0..PADDED_ENTITY_COUNT {
        max_d = max_d.max((a.valid_mask[i] - b.valid_mask[i]).abs());
        max_d = max_d.max((a.obs_ages[i] - b.obs_ages[i]).abs());
        for f in 0..RAW_ENTITY_FEAT_DIM {
            max_d = max_d.max((a.tokens[i][f] - b.tokens[i][f]).abs());
        }
        for f in 0..FOURIER_AGE_DIM {
            max_d = max_d.max((a.fourier_ages[i][f] - b.fourier_ages[i][f]).abs());
        }
    }
    max_d
}

/// Helper to create an asymmetric test `CarState` with full 3D orientation & timers.
pub fn sample_test_car(id: u32, team: Team, pos: Vec3, vel: Vec3, rot: Mat3, ang: Vec3, boost: f32) -> CarState {
    let mut c = CarState::new(id, team, thrive_sim::HitboxPreset::Octane);
    c.pos = pos;
    c.vel = vel;
    c.rot = rot;
    c.ang_vel = ang;
    c.boost = boost;
    c.on_ground = pos.z < 22.0;
    c
}
