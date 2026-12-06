//! Deterministic full-match GPU evaluation (`gpu_eval_brain_vs_opponent`) and the
//! Tier 2 `EGGROLL / LOO-ROLL` ES burst runner (`gpu_eggroll_es_burst`).

use anyhow::{Result, ensure};
use serde::{Deserialize, Serialize};
use std::sync::Arc;
use std::time::Instant;
use thrive_brain::{
    BrainInputBatch, D_MODEL, EggrollConfig, EggrollStepReport, GpuBrain, InferScratch,
    MergedLoopWeights, eggroll_perturbed_actor_eval, loo_roll_update_matrices,
};
use thrive_cuda::CudaEnv;
use thrive_kernels::KernelBank;
use thrive_sim::{GpuArenaBatch, MAX_CARS_PER_ARENA};

use crate::gpu_boss::{GpuCorpusBossPool, wilson_ci_95};
use crate::gpu_obs_motor::GpuVisionMotorBatch;

use super::kernels::GpuRolloutOps;
use super::rollout::{GpuBrainOpponent, collect_team_car_indices};

/// Kinematic summary collected during GPU evaluation for `T3` Turing & `T4` Choice audits.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct GpuKinematicSummary {
    pub samples: usize,
    pub mean_stick_speed: f32,
    pub dead_center_dwell: f32,
    pub boost_feather_rate: f32,
    pub car_cam_fraction: f32,
    pub cam_checks_per_min: f32,
    pub cam_toggles_per_min: f32,
    pub mean_abs_steer: f32,
    pub mean_abs_throttle: f32,
    /// Exact all-active-blue-cars executed jump button rate (`[0, 1]`).
    #[serde(default)]
    pub jump_rate: f32,
    /// Exact all-active-blue-cars executed boost button rate (`[0, 1]`).
    #[serde(default)]
    pub boost_rate: f32,
    /// Exact all-active-blue-cars executed handbrake button rate (`[0, 1]`).
    #[serde(default)]
    pub handbrake_rate: f32,
    /// Exact all-active-blue-cars mean `|pitch|`.
    #[serde(default)]
    pub mean_abs_pitch: f32,
    /// Exact all-active-blue-cars mean remaining boost (`[0, 100]`).
    #[serde(default)]
    pub mean_boost: f32,
    /// Exact executed boost button rate conditioned on holding `boost > 1.0` (`[0, 1]`).
    #[serde(default)]
    pub boost_when_avail_rate: f32,
    /// Exact all-active-orange-opponent mean remaining boost (`[0, 100]`).
    #[serde(default)]
    pub opp_mean_boost: f32,
    /// Exact all-active-orange-opponent executed boost button rate (`[0, 1]`).
    #[serde(default)]
    pub opp_boost_rate: f32,
    /// Exact all-active-blue-cars boost gained from real pads per car-second (`CE_BOOST_GAINED`).
    #[serde(default)]
    pub boost_gained_per_sec: f32,
    /// Exact all-active-blue-cars big-orb pickups (`gain > 12.5`) per car-minute.
    #[serde(default)]
    pub big_pads_per_min: f32,
    /// Exact all-active-blue-cars small-pad pickups (`0.5 < gain <= 12.5`) per car-minute.
    #[serde(default)]
    pub small_pads_per_min: f32,
    /// Exact all-active-orange-opponent boost gained from real pads per car-second.
    #[serde(default)]
    pub opp_boost_gained_per_sec: f32,
    /// Exact all-active-orange-opponent big-orb pickups (`gain > 12.5`) per car-minute.
    #[serde(default)]
    pub opp_big_pads_per_min: f32,
    /// Exact all-active-orange-opponent small-pad pickups (`0.5 < gain <= 12.5`) per car-minute.
    #[serde(default)]
    pub opp_small_pads_per_min: f32,
    /// Subsampled per-step raw controls `[throttle, steer, pitch, yaw, roll, jump, boost, hb]`
    /// sampled uniformly across all active Blue cars & arenas over the match.
    pub control_trace: Vec<[f32; 8]>,
}

fn gcd_usize(mut a: usize, mut b: usize) -> usize {
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    a
}

macro_rules! mirror_antithetic_slice {
    ($stream:expr, $buf:expr, $m_pert:expr) => {{
        let m: usize = $m_pert;
        let mut host = $stream.clone_dtoh(&$buf)?;
        debug_assert_eq!(host.len() % m, 0);
        let stride = host.len() / m;
        for pair in 0..(m / 2) {
            let src = (2 * pair) * stride;
            let dst = (2 * pair + 1) * stride;
            host.copy_within(src..src + stride, dst);
        }
        $stream.memcpy_htod(&host, &mut $buf)?;
    }};
}

fn mirror_vm_antithetic_pairs(vm: &mut GpuVisionMotorBatch, m_pert: usize) -> Result<()> {
    let stream = &vm.env.stream;
    mirror_antithetic_slice!(stream, vm.last_kickoff_seen, m_pert);
    mirror_antithetic_slice!(stream, vm.cam_state, m_pert);
    mirror_antithetic_slice!(stream, vm.own_glide, m_pert);
    mirror_antithetic_slice!(stream, vm.seen_ball, m_pert);
    mirror_antithetic_slice!(stream, vm.seen_cars, m_pert);
    mirror_antithetic_slice!(stream, vm.seen_pads, m_pert);
    mirror_antithetic_slice!(stream, vm.motor_persona, m_pert);
    mirror_antithetic_slice!(stream, vm.motor_axes, m_pert);
    mirror_antithetic_slice!(stream, vm.motor_osc, m_pert);
    mirror_antithetic_slice!(stream, vm.motor_btns, m_pert);
    mirror_antithetic_slice!(stream, vm.motor_meta, m_pert);
    mirror_antithetic_slice!(stream, vm.homeostatic_drives, m_pert);
    mirror_antithetic_slice!(stream, vm.agent_rng, m_pert);
    Ok(())
}

struct KinAccum {
    blue_cars: Vec<i32>,
    orange_cars: Vec<i32>,
    n_games: usize,
    ctrl_len: usize,
    scal_len: usize,
    dt_pair: f32,
    trace_stride: u64,
    prev_ctrl: Vec<Option<[f32; 8]>>,
    trace: Vec<[f32; 8]>,
    stick_speed_sum: f64,
    dwell_cnt: u64,
    boost_toggle_cnt: u64,
    abs_steer_sum: f64,
    abs_thr_sum: f64,
    abs_pitch_sum: f64,
    boost_sum: f64,
    boost_avail_cnt: u64,
    boost_pressed_avail_cnt: u64,
    opp_boost_sum: f64,
    opp_bst_cnt: u64,
    opp_seen: u64,
    ev_len: usize,
    boost_gain_sum: f64,
    big_pad_cnt: u64,
    small_pad_cnt: u64,
    ev_seen: u64,
    opp_boost_gain_sum: f64,
    opp_big_pad_cnt: u64,
    opp_small_pad_cnt: u64,
    opp_ev_seen: u64,
    jmp_cnt: u64,
    bst_cnt: u64,
    hb_cnt: u64,
    seen: u64,
    pair_n: u64,
}

impl KinAccum {
    fn new(
        blue_cars: Vec<i32>,
        orange_cars: Vec<i32>,
        n_games: usize,
        reg_steps: usize,
        dt_pair: f32,
    ) -> Self {
        let n_blue = blue_cars.len().max(1);
        let est_total = (reg_steps / 2).max(1).saturating_mul(n_blue);
        let mut stride = (est_total / 4000).max(1);
        if n_blue > 1 && stride > 1 {
            while gcd_usize(stride, n_blue) != 1 {
                stride += 1;
            }
        }
        Self {
            prev_ctrl: vec![None; blue_cars.len()],
            blue_cars,
            orange_cars,
            n_games,
            ctrl_len: n_games * MAX_CARS_PER_ARENA * 8,
            scal_len: n_games * MAX_CARS_PER_ARENA * 16,
            dt_pair,
            trace_stride: stride as u64,
            trace: Vec::new(),
            stick_speed_sum: 0.0,
            dwell_cnt: 0,
            boost_toggle_cnt: 0,
            abs_steer_sum: 0.0,
            abs_thr_sum: 0.0,
            abs_pitch_sum: 0.0,
            boost_sum: 0.0,
            boost_avail_cnt: 0,
            boost_pressed_avail_cnt: 0,
            opp_boost_sum: 0.0,
            opp_bst_cnt: 0,
            opp_seen: 0,
            ev_len: n_games * MAX_CARS_PER_ARENA * 8,
            boost_gain_sum: 0.0,
            big_pad_cnt: 0,
            small_pad_cnt: 0,
            ev_seen: 0,
            opp_boost_gain_sum: 0.0,
            opp_big_pad_cnt: 0,
            opp_small_pad_cnt: 0,
            opp_ev_seen: 0,
            jmp_cnt: 0,
            bst_cnt: 0,
            hb_cnt: 0,
            seen: 0,
            pair_n: 0,
        }
    }

    fn ingest_batch(&mut self, ctrl_h: &[f32], scal_h: &[f32], done_h: &[u32], slots: usize) {
        for s in 0..slots {
            let c_base = s * self.ctrl_len;
            let s_base = s * self.scal_len;
            let d_base = s * self.n_games;
            for (bi, &cidx_i) in self.blue_cars.iter().enumerate() {
                let cidx = cidx_i as usize;
                let a = cidx / MAX_CARS_PER_ARENA;
                if done_h[d_base + a] != 0 {
                    self.prev_ctrl[bi] = None;
                    continue;
                }
                let off = c_base + cidx * 8;
                let mut arr = [0.0_f32; 8];
                arr.copy_from_slice(&ctrl_h[off..off + 8]);
                let cboost = scal_h[s_base + cidx * 16].clamp(0.0, 100.0);
                self.boost_sum += cboost as f64;
                if cboost > 1.0 {
                    self.boost_avail_cnt += 1;
                    if arr[6] > 0.5 {
                        self.boost_pressed_avail_cnt += 1;
                    }
                }
                if arr[1].abs() < 0.06 && arr[2].abs() < 0.06 {
                    self.dwell_cnt += 1;
                }
                self.abs_steer_sum += arr[1].abs() as f64;
                self.abs_thr_sum += arr[0].abs() as f64;
                self.abs_pitch_sum += arr[2].abs() as f64;
                if arr[5] > 0.5 {
                    self.jmp_cnt += 1;
                }
                if arr[6] > 0.5 {
                    self.bst_cnt += 1;
                }
                if arr[7] > 0.5 {
                    self.hb_cnt += 1;
                }
                if let Some(prev) = self.prev_ctrl[bi] {
                    let ds = ((arr[1] - prev[1]).powi(2) + (arr[2] - prev[2]).powi(2)).sqrt();
                    self.stick_speed_sum += (ds / self.dt_pair) as f64;
                    if (arr[6] > 0.5) != (prev[6] > 0.5) {
                        self.boost_toggle_cnt += 1;
                    }
                    self.pair_n += 1;
                }
                self.prev_ctrl[bi] = Some(arr);
                if self.seen % self.trace_stride == 0 && self.trace.len() < 8000 {
                    self.trace.push(arr);
                }
                self.seen += 1;
            }
            for &cidx_i in &self.orange_cars {
                let cidx = cidx_i as usize;
                let a = cidx / MAX_CARS_PER_ARENA;
                if done_h[d_base + a] != 0 {
                    continue;
                }
                self.opp_boost_sum += scal_h[s_base + cidx * 16].clamp(0.0, 100.0) as f64;
                if ctrl_h[c_base + cidx * 8 + 6] > 0.5 {
                    self.opp_bst_cnt += 1;
                }
                self.opp_seen += 1;
            }
        }
    }

    fn ingest_events_batch(&mut self, ev_h: &[f32], done_h: &[u32], slots: usize) {
        const CE_BOOST_GAINED: usize = 3;
        for s in 0..slots {
            let e_base = s * self.ev_len;
            let d_base = s * self.n_games;
            for &cidx_i in &self.blue_cars {
                let cidx = cidx_i as usize;
                let a = cidx / MAX_CARS_PER_ARENA;
                if done_h[d_base + a] != 0 {
                    continue;
                }
                let gain = ev_h[e_base + cidx * 8 + CE_BOOST_GAINED];
                if gain > 0.5 {
                    self.boost_gain_sum += gain as f64;
                    if gain > 12.5 {
                        self.big_pad_cnt += 1;
                    } else {
                        self.small_pad_cnt += 1;
                    }
                }
                self.ev_seen += 1;
            }
            for &cidx_i in &self.orange_cars {
                let cidx = cidx_i as usize;
                let a = cidx / MAX_CARS_PER_ARENA;
                if done_h[d_base + a] != 0 {
                    continue;
                }
                let gain = ev_h[e_base + cidx * 8 + CE_BOOST_GAINED];
                if gain > 0.5 {
                    self.opp_boost_gain_sum += gain as f64;
                    if gain > 12.5 {
                        self.opp_big_pad_cnt += 1;
                    } else {
                        self.opp_small_pad_cnt += 1;
                    }
                }
                self.opp_ev_seen += 1;
            }
        }
    }
}

/// Complete report from GPU full-match evaluation of `GpuBrain` vs an opponent.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GpuBrainEvalReport {
    pub opponent_id: String,
    pub team_size: u32,
    pub use_elite: bool,
    pub match_secs: f32,
    pub k_passes: usize,
    pub games: usize,
    pub wins: usize,
    pub draws: usize,
    pub losses: usize,
    pub goals_for: i64,
    pub goals_against: i64,
    pub win_rate: f64,
    pub wilson_ci_low: f64,
    pub wilson_ci_high: f64,
    pub elo_diff: f64,
    pub wall_secs: f64,
    pub agent_events_per_sec: f64,
    pub kinematics: GpuKinematicSummary,
}

/// Evaluate `GpuBrain` (under strict `Profile::elite()` or `Profile::machine()` negative control)
/// across `n_games` parallel **full 5-minute (`300 s`) regulation + overtime** matches on GPU!
/// Runs `100` full 5-min 2v2 matches in ~35–90 seconds with zero CPU rollout bottleneck.
#[allow(clippy::too_many_arguments)]
pub fn gpu_eval_brain_vs_opponent(
    env: Arc<CudaEnv>,
    kernels: &KernelBank,
    brain: &GpuBrain,
    merged: &MergedLoopWeights,
    opponent: &GpuBrainOpponent<'_>,
    team_size: u32,
    n_games: usize,
    match_secs: f32,
    tick_skip: usize,
    k_passes: usize,
    use_elite: bool,
    stochastic: bool,
    record_kinematics: bool,
    seed: u64,
) -> Result<GpuBrainEvalReport> {
    let t0 = Instant::now();
    let ts = team_size.clamp(1, 3);
    let n_games = n_games.max(1);
    let tick_skip = tick_skip.max(1);
    let dt_ev = tick_skip as f32 / 120.0;

    let mut arenas = GpuArenaBatch::new_uniform_match_batch(
        env.clone(),
        n_games,
        ts,
        match_secs,
        1.0,
        seed,
    )?;
    let team_sizes = vec![ts; n_games];
    let (blue_cars_h, orange_cars_h) = collect_team_car_indices(&team_sizes);
    let n_blue = blue_cars_h.len();
    let n_orange = orange_cars_h.len();
    let blue_cars_d = env.stream.clone_htod(&blue_cars_h)?;
    let orange_cars_d = env.stream.clone_htod(&orange_cars_h)?;

    let mut vm_blue = GpuVisionMotorBatch::new(env.clone(), &arenas, use_elite, seed ^ 0xB10E)?;
    let mut ctrl_mask_b = vec![0u32; n_games * MAX_CARS_PER_ARENA];
    for &c in &blue_cars_h {
        ctrl_mask_b[c as usize] = 1;
    }
    vm_blue.set_controlled_mask(&ctrl_mask_b)?;

    let mut brain_in_b = BrainInputBatch::alloc_empty(&env, n_blue)?;
    let mut mirror_x_b = env.alloc_u32(n_blue)?;
    let mut sc_b = InferScratch::new(&env, n_blue.max(n_orange))?;

    let mut boss_pool = match opponent {
        GpuBrainOpponent::CorpusBoss { id, model, .. } => {
            let mut p = GpuCorpusBossPool::new(env.clone(), n_games, n_orange)?;
            p.load_or_get_boss(id, model)?;
            p.reset_all_state(&arenas)?;
            Some(p)
        }
        GpuBrainOpponent::SupersonicTactical => {
            let mut p = GpuCorpusBossPool::new(env.clone(), n_games, n_orange)?;
            p.reset_all_state(&arenas)?;
            Some(p)
        }
        _ => None,
    };

    let (mut vm_orange, mut brain_in_o, mut mirror_x_o) = match opponent {
        GpuBrainOpponent::BrainSnapshot { use_elite: oe, .. } => {
            let mut vo = GpuVisionMotorBatch::new(env.clone(), &arenas, *oe, seed ^ 0x0AA6)?;
            let mut cm = vec![0u32; n_games * MAX_CARS_PER_ARENA];
            for &c in &orange_cars_h {
                cm[c as usize] = 1;
            }
            vo.set_controlled_mask(&cm)?;
            (
                Some(vo),
                Some(BrainInputBatch::alloc_empty(&env, n_orange)?),
                Some(env.alloc_u32(n_orange)?),
            )
        }
        GpuBrainOpponent::LiveSelfPlay { .. } => {
            let mut vo = GpuVisionMotorBatch::new(env.clone(), &arenas, use_elite, seed ^ 0x0AA6)?;
            let mut cm = vec![0u32; n_games * MAX_CARS_PER_ARENA];
            for &c in &orange_cars_h {
                cm[c as usize] = 1;
            }
            vo.set_controlled_mask(&cm)?;
            (
                Some(vo),
                Some(BrainInputBatch::alloc_empty(&env, n_orange)?),
                Some(env.alloc_u32(n_orange)?),
            )
        }
        _ => (None, None, None),
    };

    let opp_id = match opponent {
        GpuBrainOpponent::CorpusBoss { id, .. } => id.clone(),
        GpuBrainOpponent::SupersonicTactical => "supersonic-tactical".to_string(),
        GpuBrainOpponent::BrainSnapshot { id, .. } => id.clone(),
        GpuBrainOpponent::LiveSelfPlay { .. } => "self-play".to_string(),
    };

    let ops = GpuRolloutOps::new(&env)?;
    let mut prev_kickoff = env.alloc_u32(n_games)?;
    env.stream.memcpy_dtod(&arenas.kickoff_idx, &mut prev_kickoff)?;

    let max_ticks = ((match_secs + 120.0) * 120.0) as usize;
    let max_steps = max_ticks / tick_skip;
    let reg_steps = (((match_secs * 120.0) as usize) / tick_skip).max(1);
    let mut total_agent_events = 0u64;
    let ctrl_len = n_games * MAX_CARS_PER_ARENA * 8;
    let scal_len = n_games * MAX_CARS_PER_ARENA * 16;
    let ev_len = n_games * MAX_CARS_PER_ARENA * 8;
    let stage_cap = (4 * 1024 * 1024 / ((ctrl_len + scal_len).max(1) * 4)).clamp(1, 30);
    let ev_stage_cap = stage_cap * 2;
    let mut kin_stage = if record_kinematics {
        Some((
            env.alloc_f32(stage_cap * ctrl_len)?,
            env.alloc_f32(stage_cap * scal_len)?,
            env.alloc_u32(stage_cap * n_games)?,
            0usize,
            env.alloc_f32(ev_stage_cap * ev_len)?,
            env.alloc_u32(ev_stage_cap * n_games)?,
            0usize,
            KinAccum::new(
                blue_cars_h.clone(),
                orange_cars_h.clone(),
                n_games,
                reg_steps,
                2.0 * dt_ev,
            ),
        ))
    } else {
        None
    };

    for step in 0..max_steps {
        if let Some(p) = boss_pool.as_mut() {
            p.handle_kickoff_resets(&arenas)?;
        }
        // Reset CfC recurrent z_prev cleanly on any arena goal/kickoff reset!
        ops.zero_z_on_kickoff(
            &env,
            &blue_cars_d,
            &arenas.kickoff_idx,
            &prev_kickoff,
            &mut brain_in_b.z_prev,
            n_blue,
        )?;
        if let Some(bio) = brain_in_o.as_mut() {
            ops.zero_z_on_kickoff(
                &env,
                &orange_cars_d,
                &arenas.kickoff_idx,
                &prev_kickoff,
                &mut bio.z_prev,
                n_orange,
            )?;
        }
        env.stream.memcpy_dtod(&arenas.kickoff_idx, &mut prev_kickoff)?;

        // Blue (`thrive` under Profile::elite() / machine())
        vm_blue.update_vision_and_build_obs(
            &arenas,
            &blue_cars_d,
            n_blue,
            dt_ev,
            0,
            &mut brain_in_b,
            &mut mirror_x_b,
        )?;
        brain.forward_infer_merged(&env, kernels, merged, &brain_in_b, k_passes, false, &mut sc_b)?;
        env.stream
            .memcpy_dtod(&sc_b.z_t.slice(0..n_blue * D_MODEL), &mut brain_in_b.z_prev)?;
        vm_blue.sample_actor_to_motor(
            &arenas,
            &blue_cars_d,
            n_blue,
            &sc_b.actor_g_out,
            &mirror_x_b,
            stochastic,
            false,
            None,
        )?;
        total_agent_events += n_blue as u64;

        // Orange opponent
        match opponent {
            GpuBrainOpponent::CorpusBoss { id, mode, .. } => {
                boss_pool.as_mut().unwrap().act_boss_on_cars(
                    id,
                    &mut arenas,
                    &orange_cars_d,
                    n_orange,
                    *mode,
                    None,
                )?;
            }
            GpuBrainOpponent::SupersonicTactical => {
                boss_pool.as_mut().unwrap().act_tactical_on_cars(
                    &mut arenas,
                    &orange_cars_d,
                    n_orange,
                    1.0,
                )?;
            }
            GpuBrainOpponent::BrainSnapshot {
                snap,
                merged: om,
                k_passes: ok,
                ..
            } => {
                let vo = vm_orange.as_mut().unwrap();
                let bio = brain_in_o.as_mut().unwrap();
                let mo = mirror_x_o.as_mut().unwrap();
                vo.update_vision_and_build_obs(&arenas, &orange_cars_d, n_orange, dt_ev, 0, bio, mo)?;
                brain.forward_infer_from_snapshot_merged(&env, kernels, snap, om, bio, *ok, false, &mut sc_b)?;
                env.stream
                    .memcpy_dtod(&sc_b.z_t.slice(0..n_orange * D_MODEL), &mut bio.z_prev)?;
                vo.sample_actor_to_motor(
                    &arenas,
                    &orange_cars_d,
                    n_orange,
                    &sc_b.actor_g_out,
                    mo,
                    stochastic,
                    false,
                    None,
                )?;
                total_agent_events += n_orange as u64;
            }
            GpuBrainOpponent::LiveSelfPlay { k_passes: ok } => {
                let vo = vm_orange.as_mut().unwrap();
                let bio = brain_in_o.as_mut().unwrap();
                let mo = mirror_x_o.as_mut().unwrap();
                vo.update_vision_and_build_obs(&arenas, &orange_cars_d, n_orange, dt_ev, 0, bio, mo)?;
                brain.forward_infer_merged(&env, kernels, merged, bio, *ok, false, &mut sc_b)?;
                env.stream
                    .memcpy_dtod(&sc_b.z_t.slice(0..n_orange * D_MODEL), &mut bio.z_prev)?;
                vo.sample_actor_to_motor(
                    &arenas,
                    &orange_cars_d,
                    n_orange,
                    &sc_b.actor_g_out,
                    mo,
                    stochastic,
                    false,
                    None,
                )?;
                total_agent_events += n_orange as u64;
            }
        }

        // Exact 120 Hz motor + delay-ring + 3D physics stepping
        arenas.clear_step_events()?;
        for _ in 0..tick_skip {
            vm_blue.push_delay_ring(&arenas)?;
            vm_blue.step_motor_tick(&mut arenas)?;
            if let Some(vo) = vm_orange.as_mut() {
                vo.push_delay_ring(&arenas)?;
                vo.step_motor_tick(&mut arenas)?;
            }
            arenas.step_ticks(1)?;
        }
        vm_blue.flush_post_step_resets(&arenas)?;
        if let Some(vo) = vm_orange.as_mut() {
            vo.flush_post_step_resets(&arenas)?;
        }

        // Batched GPU-staged all-active-cars kinematics + exact every-step boost-pad pickup telemetry
        if let Some((ctrl_stage, scal_stage, done_stage, slot, ev_stage, ev_done_stage, ev_slot, acc)) =
            kin_stage.as_mut()
        {
            let e_off = (*ev_slot) * ev_len;
            let ed_off = (*ev_slot) * n_games;
            env.stream.memcpy_dtod(
                &arenas.car_events,
                &mut ev_stage.slice_mut(e_off..e_off + ev_len),
            )?;
            env.stream.memcpy_dtod(
                &arenas.match_done,
                &mut ev_done_stage.slice_mut(ed_off..ed_off + n_games),
            )?;
            *ev_slot += 1;
            if *ev_slot == ev_stage_cap {
                let ev_h = env.stream.clone_dtoh(&ev_stage.slice(0..(*ev_slot) * ev_len))?;
                let ed_h = env.stream.clone_dtoh(&ev_done_stage.slice(0..(*ev_slot) * n_games))?;
                acc.ingest_events_batch(&ev_h, &ed_h, *ev_slot);
                *ev_slot = 0;
            }
            if step % 2 == 0 {
                let c_off = (*slot) * ctrl_len;
                let s_off = (*slot) * scal_len;
                let d_off = (*slot) * n_games;
                env.stream.memcpy_dtod(
                    &arenas.car_controls,
                    &mut ctrl_stage.slice_mut(c_off..c_off + ctrl_len),
                )?;
                env.stream.memcpy_dtod(
                    &arenas.car_scalars,
                    &mut scal_stage.slice_mut(s_off..s_off + scal_len),
                )?;
                env.stream.memcpy_dtod(
                    &arenas.match_done,
                    &mut done_stage.slice_mut(d_off..d_off + n_games),
                )?;
                *slot += 1;
                if *slot == stage_cap {
                    let ctrl_h = env.stream.clone_dtoh(&ctrl_stage.slice(0..(*slot) * ctrl_len))?;
                    let scal_h = env.stream.clone_dtoh(&scal_stage.slice(0..(*slot) * scal_len))?;
                    let done_h = env.stream.clone_dtoh(&done_stage.slice(0..(*slot) * n_games))?;
                    acc.ingest_batch(&ctrl_h, &scal_h, &done_h, *slot);
                    *slot = 0;
                }
            }
        }

        if (step + 1) % 60 == 0 && arenas.count_done()? == n_games {
            break;
        }
    }

    if let Some((ctrl_stage, scal_stage, done_stage, slot, ev_stage, ev_done_stage, ev_slot, acc)) =
        kin_stage.as_mut()
    {
        if *ev_slot > 0 {
            let ev_h = env.stream.clone_dtoh(&ev_stage.slice(0..(*ev_slot) * ev_len))?;
            let ed_h = env.stream.clone_dtoh(&ev_done_stage.slice(0..(*ev_slot) * n_games))?;
            acc.ingest_events_batch(&ev_h, &ed_h, *ev_slot);
            *ev_slot = 0;
        }
        if *slot > 0 {
            let ctrl_h = env.stream.clone_dtoh(&ctrl_stage.slice(0..(*slot) * ctrl_len))?;
            let scal_h = env.stream.clone_dtoh(&scal_stage.slice(0..(*slot) * scal_len))?;
            let done_h = env.stream.clone_dtoh(&done_stage.slice(0..(*slot) * n_games))?;
            acc.ingest_batch(&ctrl_h, &scal_h, &done_h, *slot);
            *slot = 0;
        }
    }

    let wall_secs = t0.elapsed().as_secs_f64();
    let scores = arenas.download_scores()?;
    let (mut wins, mut draws, mut losses) = (0usize, 0usize, 0usize);
    let (mut gf, mut ga) = (0i64, 0i64);
    for (bs, os) in scores {
        gf += bs as i64;
        ga += os as i64;
        if bs > os {
            wins += 1;
        } else if bs < os {
            losses += 1;
        } else {
            draws += 1;
        }
    }
    let wr = (wins as f64 + 0.5 * draws as f64) / n_games as f64;
    let (ci_lo, ci_hi) = wilson_ci_95(wins as f64 + 0.5 * draws as f64, n_games as f64);
    let p_clamped = wr.clamp(0.005, 0.995);
    let elo_diff = 400.0 * (p_clamped / (1.0 - p_clamped)).log10();

    let (cc_frac, cam_checks_pm, cam_toggles_pm) = vm_blue.aggregate_vision_telemetry(&blue_cars_h)?;
    let kinematics = if let Some((_, _, _, _, _, _, _, acc)) = kin_stage {
        let kn = acc.seen.max(1) as f64;
        let pn = acc.pair_n.max(1) as f64;
        let b_secs = (acc.ev_seen.max(1) as f64) * (dt_ev as f64);
        let o_secs = (acc.opp_ev_seen.max(1) as f64) * (dt_ev as f64);
        GpuKinematicSummary {
            samples: acc.seen as usize,
            mean_stick_speed: (acc.stick_speed_sum / pn) as f32,
            dead_center_dwell: (acc.dwell_cnt as f64 / kn) as f32,
            boost_feather_rate: (acc.boost_toggle_cnt as f64 / (pn * 2.0 * dt_ev as f64).max(1e-3)) as f32,
            car_cam_fraction: cc_frac as f32,
            cam_checks_per_min: cam_checks_pm as f32,
            cam_toggles_per_min: cam_toggles_pm as f32,
            mean_abs_steer: (acc.abs_steer_sum / kn) as f32,
            mean_abs_throttle: (acc.abs_thr_sum / kn) as f32,
            jump_rate: (acc.jmp_cnt as f64 / kn) as f32,
            boost_rate: (acc.bst_cnt as f64 / kn) as f32,
            handbrake_rate: (acc.hb_cnt as f64 / kn) as f32,
            mean_abs_pitch: (acc.abs_pitch_sum / kn) as f32,
            mean_boost: (acc.boost_sum / kn) as f32,
            boost_when_avail_rate: (acc.boost_pressed_avail_cnt as f64 / acc.boost_avail_cnt.max(1) as f64) as f32,
            opp_mean_boost: (acc.opp_boost_sum / acc.opp_seen.max(1) as f64) as f32,
            opp_boost_rate: (acc.opp_bst_cnt as f64 / acc.opp_seen.max(1) as f64) as f32,
            boost_gained_per_sec: (acc.boost_gain_sum / b_secs) as f32,
            big_pads_per_min: (acc.big_pad_cnt as f64 * 60.0 / b_secs) as f32,
            small_pads_per_min: (acc.small_pad_cnt as f64 * 60.0 / b_secs) as f32,
            opp_boost_gained_per_sec: (acc.opp_boost_gain_sum / o_secs) as f32,
            opp_big_pads_per_min: (acc.opp_big_pad_cnt as f64 * 60.0 / o_secs) as f32,
            opp_small_pads_per_min: (acc.opp_small_pad_cnt as f64 * 60.0 / o_secs) as f32,
            control_trace: acc.trace,
        }
    } else {
        GpuKinematicSummary {
            car_cam_fraction: cc_frac as f32,
            cam_checks_per_min: cam_checks_pm as f32,
            cam_toggles_per_min: cam_toggles_pm as f32,
            ..GpuKinematicSummary::default()
        }
    };

    Ok(GpuBrainEvalReport {
        opponent_id: opp_id,
        team_size: ts,
        use_elite,
        match_secs,
        k_passes,
        games: n_games,
        wins,
        draws,
        losses,
        goals_for: gf,
        goals_against: ga,
        win_rate: wr,
        wilson_ci_low: ci_lo,
        wilson_ci_high: ci_hi,
        elo_diff,
        wall_secs,
        agent_events_per_sec: total_agent_events as f64 / wall_secs.max(1e-6),
        kinematics,
    })
}

// =========================================================================
// Tier 2: Parallel GPU-Resident EGGROLL / LOO-ROLL Low-Rank ES Burst
// =========================================================================

/// Run a true parallel GPU-resident `EGGROLL / LOO-ROLL` ES burst:
/// Evaluates `M` antithetic rank-`r` perturbations (`actor_g` Sovereign head!) simultaneously
/// across `M × arenas_per_perturb` full-3D GPU 2v2 arenas against a live opponent (boss or self-play),
/// scores each perturbation strictly on canonical goal differential + xG, and applies
/// variance-reduced `LOO-ROLL` directly to FP32 master + BF16 shadow weights on GPU!
#[allow(clippy::too_many_arguments)]
pub fn gpu_eggroll_es_burst(
    env: Arc<CudaEnv>,
    kernels: &KernelBank,
    brain: &mut GpuBrain,
    opponent: &GpuBrainOpponent<'_>,
    es_cfg: EggrollConfig,
    arenas_per_perturb: usize,
    eval_secs: f32,
    tick_skip: usize,
    k_passes: usize,
    use_elite: bool,
    gen_seed: u64,
) -> Result<EggrollStepReport> {
    let m_pert = es_cfg.num_perturb;
    ensure!(m_pert >= 2 && m_pert % 2 == 0, "EGGROLL requires even M >= 2");
    let app = arenas_per_perturb.max(1);
    let n_arenas = m_pert * app;
    let team_size = 2u32;
    let tick_skip = tick_skip.max(1);
    let dt_ev = tick_skip as f32 / 120.0;

    let mut arenas = GpuArenaBatch::new_uniform_match_batch(
        env.clone(),
        n_arenas,
        team_size,
        eval_secs,
        1.0,
        gen_seed,
    )?;
    if es_cfg.antithetic {
        // Common Random Numbers (CRN): mirror initial arena state, kickoff formation, jitter,
        // and arena_rng across antithetic pairs `(2*p, 2*p+1)` (`pair_idx = p / 2`) for variance reduction.
        let s = &env.stream;
        mirror_antithetic_slice!(s, arenas.ball_pos, m_pert);
        mirror_antithetic_slice!(s, arenas.ball_vel, m_pert);
        mirror_antithetic_slice!(s, arenas.ball_ang, m_pert);
        mirror_antithetic_slice!(s, arenas.ball_last_touch_car, m_pert);
        mirror_antithetic_slice!(s, arenas.ball_last_touch_team, m_pert);
        mirror_antithetic_slice!(s, arenas.pad_respawn_at, m_pert);
        mirror_antithetic_slice!(s, arenas.car_pos, m_pert);
        mirror_antithetic_slice!(s, arenas.car_vel, m_pert);
        mirror_antithetic_slice!(s, arenas.car_rot, m_pert);
        mirror_antithetic_slice!(s, arenas.car_ang, m_pert);
        mirror_antithetic_slice!(s, arenas.car_surf_n, m_pert);
        mirror_antithetic_slice!(s, arenas.car_flip_tq, m_pert);
        mirror_antithetic_slice!(s, arenas.car_scalars, m_pert);
        mirror_antithetic_slice!(s, arenas.car_timers, m_pert);
        mirror_antithetic_slice!(s, arenas.car_flags, m_pert);
        mirror_antithetic_slice!(s, arenas.car_controls, m_pert);
        mirror_antithetic_slice!(s, arenas.car_events, m_pert);
        mirror_antithetic_slice!(s, arenas.arena_time, m_pert);
        mirror_antithetic_slice!(s, arenas.time_remaining, m_pert);
        mirror_antithetic_slice!(s, arenas.scores, m_pert);
        mirror_antithetic_slice!(s, arenas.step_goal_event, m_pert);
        mirror_antithetic_slice!(s, arenas.match_done, m_pert);
        mirror_antithetic_slice!(s, arenas.kickoff_idx, m_pert);
        mirror_antithetic_slice!(s, arenas.in_overtime, m_pert);
        mirror_antithetic_slice!(s, arenas.step_tick, m_pert);
        mirror_antithetic_slice!(s, arenas.arena_rng, m_pert);
    }
    let team_sizes = vec![team_size; n_arenas];
    let (blue_cars_h, orange_cars_h) = collect_team_car_indices(&team_sizes);
    let n_blue = blue_cars_h.len(); // M * (app * 2)
    let b_per_m = app * (team_size as usize);
    let n_orange = orange_cars_h.len();
    let blue_cars_d = env.stream.clone_htod(&blue_cars_h)?;
    let orange_cars_d = env.stream.clone_htod(&orange_cars_h)?;

    let mut vm_blue = GpuVisionMotorBatch::new(env.clone(), &arenas, use_elite, gen_seed ^ 0xE501)?;
    let mut cm_b = vec![0u32; n_arenas * MAX_CARS_PER_ARENA];
    for &c in &blue_cars_h {
        cm_b[c as usize] = 1;
    }
    vm_blue.set_controlled_mask(&cm_b)?;
    if es_cfg.antithetic {
        mirror_vm_antithetic_pairs(&mut vm_blue, m_pert)?;
    }

    let mut brain_in_b = BrainInputBatch::alloc_empty(&env, n_blue)?;
    let mut mirror_x_b = env.alloc_u32(n_blue)?;
    let mut sc = InferScratch::new(&env, n_blue.max(n_orange))?;
    let mut merged = MergedLoopWeights::new(&env)?;
    merged.refresh_from_brain(&env, kernels, brain, k_passes)?;

    let mut boss_pool = match opponent {
        GpuBrainOpponent::CorpusBoss { id, model, .. } => {
            let mut p = GpuCorpusBossPool::new(env.clone(), n_arenas, n_orange)?;
            p.load_or_get_boss(id, model)?;
            p.reset_all_state(&arenas)?;
            Some(p)
        }
        GpuBrainOpponent::SupersonicTactical => {
            let mut p = GpuCorpusBossPool::new(env.clone(), n_arenas, n_orange)?;
            p.reset_all_state(&arenas)?;
            Some(p)
        }
        _ => None,
    };
    let (mut vm_orange, mut brain_in_o, mut mirror_x_o) = match opponent {
        GpuBrainOpponent::BrainSnapshot { use_elite: oe, .. } => {
            let mut vo = GpuVisionMotorBatch::new(env.clone(), &arenas, *oe, gen_seed ^ 0xE502)?;
            let mut cm = vec![0u32; n_arenas * MAX_CARS_PER_ARENA];
            for &c in &orange_cars_h {
                cm[c as usize] = 1;
            }
            vo.set_controlled_mask(&cm)?;
            if es_cfg.antithetic {
                mirror_vm_antithetic_pairs(&mut vo, m_pert)?;
            }
            (Some(vo), Some(BrainInputBatch::alloc_empty(&env, n_orange)?), Some(env.alloc_u32(n_orange)?))
        }
        GpuBrainOpponent::LiveSelfPlay { .. } => {
            let mut vo = GpuVisionMotorBatch::new(env.clone(), &arenas, use_elite, gen_seed ^ 0xE502)?;
            let mut cm = vec![0u32; n_arenas * MAX_CARS_PER_ARENA];
            for &c in &orange_cars_h {
                cm[c as usize] = 1;
            }
            vo.set_controlled_mask(&cm)?;
            if es_cfg.antithetic {
                mirror_vm_antithetic_pairs(&mut vo, m_pert)?;
            }
            (Some(vo), Some(BrainInputBatch::alloc_empty(&env, n_orange)?), Some(env.alloc_u32(n_orange)?))
        }
        _ => (None, None, None),
    };

    let ops = GpuRolloutOps::new(&env)?;
    let mut prev_kickoff = env.alloc_u32(n_arenas)?;
    env.stream.memcpy_dtod(&arenas.kickoff_idx, &mut prev_kickoff)?;

    let n_steps = ((eval_secs * 120.0) as usize) / tick_skip;
    for _step in 0..n_steps {
        if let Some(p) = boss_pool.as_mut() {
            p.handle_kickoff_resets(&arenas)?;
        }
        ops.zero_z_on_kickoff(
            &env,
            &blue_cars_d,
            &arenas.kickoff_idx,
            &prev_kickoff,
            &mut brain_in_b.z_prev,
            n_blue,
        )?;
        if let Some(bio) = brain_in_o.as_mut() {
            ops.zero_z_on_kickoff(
                &env,
                &orange_cars_d,
                &arenas.kickoff_idx,
                &prev_kickoff,
                &mut bio.z_prev,
                n_orange,
            )?;
        }
        env.stream.memcpy_dtod(&arenas.kickoff_idx, &mut prev_kickoff)?;

        // Orange first so sc.h_ego/z_t cleanly belong to Blue right after!
        match opponent {
            GpuBrainOpponent::CorpusBoss { id, mode, .. } => {
                boss_pool.as_mut().unwrap().act_boss_on_cars(id, &mut arenas, &orange_cars_d, n_orange, *mode, None)?;
            }
            GpuBrainOpponent::SupersonicTactical => {
                boss_pool.as_mut().unwrap().act_tactical_on_cars(&mut arenas, &orange_cars_d, n_orange, 1.0)?;
            }
            GpuBrainOpponent::BrainSnapshot { snap, merged: om, k_passes: ok, .. } => {
                let vo = vm_orange.as_mut().unwrap();
                let bio = brain_in_o.as_mut().unwrap();
                let mo = mirror_x_o.as_mut().unwrap();
                vo.update_vision_and_build_obs(&arenas, &orange_cars_d, n_orange, dt_ev, 0, bio, mo)?;
                brain.forward_infer_from_snapshot_merged(&env, kernels, snap, om, bio, *ok, false, &mut sc)?;
                env.stream.memcpy_dtod(&sc.z_t.slice(0..n_orange * D_MODEL), &mut bio.z_prev)?;
                vo.sample_actor_to_motor(&arenas, &orange_cars_d, n_orange, &sc.actor_g_out, mo, false, false, None)?;
            }
            GpuBrainOpponent::LiveSelfPlay { k_passes: ok } => {
                let vo = vm_orange.as_mut().unwrap();
                let bio = brain_in_o.as_mut().unwrap();
                let mo = mirror_x_o.as_mut().unwrap();
                vo.update_vision_and_build_obs(&arenas, &orange_cars_d, n_orange, dt_ev, 0, bio, mo)?;
                brain.forward_infer_merged(&env, kernels, &merged, bio, *ok, false, &mut sc)?;
                env.stream.memcpy_dtod(&sc.z_t.slice(0..n_orange * D_MODEL), &mut bio.z_prev)?;
                vo.sample_actor_to_motor(&arenas, &orange_cars_d, n_orange, &sc.actor_g_out, mo, false, false, None)?;
            }
        }

        // Blue: shared trunk -> h_ego [M * b_per_m, 512] -> EGGROLL rank-r perturbed actor_g!
        vm_blue.update_vision_and_build_obs(&arenas, &blue_cars_d, n_blue, dt_ev, 0, &mut brain_in_b, &mut mirror_x_b)?;
        brain.forward_infer_merged(&env, kernels, &merged, &brain_in_b, k_passes, false, &mut sc)?;
        env.stream.memcpy_dtod(&sc.z_t.slice(0..n_blue * D_MODEL), &mut brain_in_b.z_prev)?;
        let pert_actor = eggroll_perturbed_actor_eval(
            &env,
            kernels,
            brain,
            &sc.h_ego,
            b_per_m,
            gen_seed,
            es_cfg,
            true,
        )?;
        vm_blue.sample_actor_to_motor(&arenas, &blue_cars_d, n_blue, &pert_actor, &mirror_x_b, false, false, None)?;

        arenas.clear_step_events()?;
        for _ in 0..tick_skip {
            vm_blue.push_delay_ring(&arenas)?;
            vm_blue.step_motor_tick(&mut arenas)?;
            if let Some(vo) = vm_orange.as_mut() {
                vo.push_delay_ring(&arenas)?;
                vo.step_motor_tick(&mut arenas)?;
            }
            arenas.step_ticks(1)?;
        }
        vm_blue.flush_post_step_resets(&arenas)?;
        if let Some(vo) = vm_orange.as_mut() {
            vo.flush_post_step_resets(&arenas)?;
        }
    }

    // Score each perturbation m in 0..M on sparse canonical goal diff + ball xG proximity
    let scores = arenas.download_scores()?;
    let bp = env.stream.clone_dtoh(&arenas.ball_pos)?;
    let mut fitness = vec![0.0_f32; m_pert];
    for m in 0..m_pert {
        let mut f_sum = 0.0_f32;
        for k in 0..app {
            let a = m * app + k;
            let (bs, os) = scores[a];
            let goal_diff = (bs - os) as f32;
            let ball_y_adv = (bp[a * 3 + 1] / 5120.0).clamp(-1.0, 1.0) * 0.25;
            f_sum += goal_diff + ball_y_adv;
        }
        fitness[m] = f_sum / app as f32;
    }

    // Standardize fitness & apply variance-reduced LOO-ROLL directly on GPU!
    let mean_f = fitness.iter().sum::<f32>() / m_pert as f32;
    let std_f = (fitness.iter().map(|&f| (f - mean_f).powi(2)).sum::<f32>() / m_pert as f32).sqrt();
    let norm_fit: Vec<f32> = if std_f > 1e-5 {
        fitness.iter().map(|&f| (f - mean_f) / std_f).collect()
    } else {
        vec![0.0; m_pert]
    };

    let targets = vec![
        (101usize, brain.params.layout.actor_g.w1),
        (102usize, brain.params.layout.actor_g.w2),
    ];
    let mut rep = loo_roll_update_matrices(&env, kernels, brain, &targets, &norm_fit, gen_seed, es_cfg)?;
    rep.mean_fitness = mean_f;
    rep.max_fitness = fitness.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    rep.min_fitness = fitness.iter().cloned().fold(f32::INFINITY, f32::min);
    Ok(rep)
}
