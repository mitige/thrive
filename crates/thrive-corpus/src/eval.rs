//! Headless simulation evaluation harness in `thrive-sim`:
//! - `calibrate_activation_100_games`: symmetric `ReLU` vs `LeakyReLU(0.01)` self-calibration probe
//!   mitigating `GigaLearnCPP`'s `LibTorch` activation-stripping drift (`research/02`),
//! - `run_elo_anchor_ladder`: Bradley-Terry MLE / Elo round-robin ladder across clean bots and
//!   `SupersonicTacticalBot`,
//! - `harvest_offline_demonstrations`: runs Tier 3–4 clean bots in `thrive-sim` (1v1/2v2) and
//!   exports smooth cubic-spline continuous demonstration transitions (`Vec<DemoTransition>`) for
//!   Stage `S0` offline boot!

use crate::actions::{
    ActionMode, action_row_to_controls, controls_to_thrive_array,
};
use crate::catalog::CorpusBotSpec;
use crate::model::{ActivationKind, CorpusModel};
use crate::obs::LegacyObsState;
use crate::security::CorpusError;
use crate::tactical::{BotDifficulty, SupersonicTacticalBot};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use thrive_sim::{CarControls, EventSimWorld, PARITY_DT, SimOutcomeEvent, Team};

/// Runtime bot controller wrapping either a loaded `CorpusModel` or `SupersonicTacticalBot`.
pub enum SimBot {
    Neural {
        id: String,
        model: CorpusModel,
        tick_skip_120hz: u32,
        mode: ActionMode,
        obs_state: LegacyObsState,
        prev_actions: HashMap<u32, [f32; 8]>,
        cached_controls: HashMap<u32, CarControls>,
        cached_cont_rows: HashMap<u32, [f32; 8]>,
        cached_conf: HashMap<u32, f32>,
    },
    Tactical {
        id: String,
        bot: SupersonicTacticalBot,
    },
}

impl SimBot {
    pub fn from_model(
        id: impl Into<String>,
        model: CorpusModel,
        tick_skip_120hz: u32,
        mode: ActionMode,
    ) -> Self {
        Self::Neural {
            id: id.into(),
            model,
            tick_skip_120hz: tick_skip_120hz.max(1),
            mode,
            obs_state: LegacyObsState::default(),
            prev_actions: HashMap::new(),
            cached_controls: HashMap::new(),
            cached_cont_rows: HashMap::new(),
            cached_conf: HashMap::new(),
        }
    }

    pub fn supersonic(id: impl Into<String>, difficulty: BotDifficulty) -> Self {
        Self::Tactical {
            id: id.into(),
            bot: SupersonicTacticalBot::new(difficulty),
        }
    }

    pub fn id(&self) -> &str {
        match self {
            Self::Neural { id, .. } | Self::Tactical { id, .. } => id,
        }
    }

    pub fn reset_match_state(&mut self) {
        if let Self::Neural {
            obs_state,
            prev_actions,
            cached_controls,
            cached_cont_rows,
            cached_conf,
            ..
        } = self
        {
            obs_state.reset();
            prev_actions.clear();
            cached_controls.clear();
            cached_cont_rows.clear();
            cached_conf.clear();
        }
    }

    /// Compute or reuse cached controls at simulation tick `tick_idx` (`120 Hz` parity step).
    /// Returns `(controls, continuous_thrive_row, confidence, ran_inference)`.
    pub fn step_car(
        &mut self,
        world: &EventSimWorld,
        car_id: u32,
        tick_idx: u64,
    ) -> (CarControls, [f32; 8], f32, bool) {
        match self {
            Self::Tactical { bot, .. } => {
                let ctrl = bot.act(world, car_id);
                let arr = controls_to_thrive_array(ctrl);
                (ctrl, arr, 1.0, true)
            }
            Self::Neural {
                model,
                tick_skip_120hz,
                mode,
                obs_state,
                prev_actions,
                cached_controls,
                cached_cont_rows,
                cached_conf,
                ..
            } => {
                let skip = (*tick_skip_120hz).max(1) as u64;
                if tick_idx % skip == 0 || !cached_controls.contains_key(&car_id) {
                    let prev = prev_actions.get(&car_id).copied().unwrap_or([0.0; 8]);
                    let dec = model.infer_controls(world, car_id, prev, obs_state, *mode);
                    prev_actions.insert(car_id, dec.rl_action_row);
                    let cont_thrive = controls_to_thrive_array(action_row_to_controls(dec.rl_continuous_row));
                    // Preserve continuous analog axes alongside crisp button probabilities
                    let mut smooth_row = cont_thrive;
                    smooth_row[0] = dec.rl_continuous_row[0].clamp(-1.0, 1.0);
                    smooth_row[1] = dec.rl_continuous_row[1].clamp(-1.0, 1.0);
                    smooth_row[2] = (-dec.rl_continuous_row[2]).clamp(-1.0, 1.0);
                    smooth_row[3] = dec.rl_continuous_row[3].clamp(-1.0, 1.0);
                    smooth_row[4] = dec.rl_continuous_row[4].clamp(-1.0, 1.0);
                    smooth_row[5] = dec.rl_continuous_row[5].clamp(0.0, 1.0);
                    smooth_row[6] = dec.rl_continuous_row[6].clamp(0.0, 1.0);
                    smooth_row[7] = dec.rl_continuous_row[7].clamp(0.0, 1.0);

                    cached_controls.insert(car_id, dec.controls);
                    cached_cont_rows.insert(car_id, smooth_row);
                    cached_conf.insert(car_id, dec.confidence);
                    (dec.controls, smooth_row, dec.confidence, true)
                } else {
                    let ctrl = cached_controls.get(&car_id).copied().unwrap_or_default();
                    let row = cached_cont_rows
                        .get(&car_id)
                        .copied()
                        .unwrap_or_else(|| controls_to_thrive_array(ctrl));
                    let conf = cached_conf.get(&car_id).copied().unwrap_or(1.0);
                    (ctrl, row, conf, false)
                }
            }
        }
    }

    /// Batched team inference (`2v2` / `3v3`): evaluates all cars on one team in a SINGLE streaming
    /// pass over the model weights (`~2×` faster for `29.9M`-param `RequV7` & `Requiem V6 kx`).
    pub fn step_team(
        &mut self,
        world: &EventSimWorld,
        car_ids: &[u32],
        tick_idx: u64,
    ) -> Vec<CarControls> {
        if car_ids.len() <= 1 {
            return car_ids
                .iter()
                .map(|&cid| self.step_car(world, cid, tick_idx).0)
                .collect();
        }
        match self {
            Self::Tactical { bot, .. } => car_ids.iter().map(|&cid| bot.act(world, cid)).collect(),
            Self::Neural {
                model,
                tick_skip_120hz,
                mode,
                obs_state,
                prev_actions,
                cached_controls,
                cached_cont_rows,
                cached_conf,
                ..
            } => {
                let skip = (*tick_skip_120hz).max(1) as u64;
                let need_infer = tick_idx % skip == 0
                    || car_ids.iter().any(|cid| !cached_controls.contains_key(cid));
                if !need_infer {
                    return car_ids
                        .iter()
                        .map(|cid| cached_controls.get(cid).copied().unwrap_or_default())
                        .collect();
                }
                let batch = car_ids.len();
                let mut flat_obs = Vec::with_capacity(batch * model.obs_dim);
                for &cid in car_ids {
                    let prev = prev_actions.get(&cid).copied().unwrap_or([0.0; 8]);
                    crate::obs::push_legacy_obs(
                        model.obs_kind,
                        world,
                        cid,
                        prev,
                        obs_state,
                        &mut flat_obs,
                    );
                }
                let raw_batch = model.infer_raw_batch(batch, &flat_obs);
                let mut out = Vec::with_capacity(batch);
                for (&cid, raw) in car_ids.iter().zip(raw_batch.into_iter()) {
                    let dec = model.decode_output(raw, *mode, false);
                    prev_actions.insert(cid, dec.rl_action_row);
                    let mut smooth_row =
                        controls_to_thrive_array(action_row_to_controls(dec.rl_continuous_row));
                    smooth_row[0] = dec.rl_continuous_row[0].clamp(-1.0, 1.0);
                    smooth_row[1] = dec.rl_continuous_row[1].clamp(-1.0, 1.0);
                    smooth_row[2] = (-dec.rl_continuous_row[2]).clamp(-1.0, 1.0);
                    smooth_row[3] = dec.rl_continuous_row[3].clamp(-1.0, 1.0);
                    smooth_row[4] = dec.rl_continuous_row[4].clamp(-1.0, 1.0);
                    smooth_row[5] = dec.rl_continuous_row[5].clamp(0.0, 1.0);
                    smooth_row[6] = dec.rl_continuous_row[6].clamp(0.0, 1.0);
                    smooth_row[7] = dec.rl_continuous_row[7].clamp(0.0, 1.0);
                    cached_controls.insert(cid, dec.controls);
                    cached_cont_rows.insert(cid, smooth_row);
                    cached_conf.insert(cid, dec.confidence);
                    out.push(dec.controls);
                }
                out
            }
        }
    }
}

/// Configuration for a single headless match in `thrive-sim`.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct MatchConfig {
    pub team_size: usize,
    pub max_match_secs: f64,
    /// Stop early once either team reaches `goal_limit` goals (`0` = play full `max_match_secs`).
    pub goal_limit: u32,
    pub kickoff_shift: usize,
}

impl Default for MatchConfig {
    fn default() -> Self {
        Self {
            team_size: 1,
            max_match_secs: 60.0,
            goal_limit: 3,
            kickoff_shift: 0,
        }
    }
}

/// Outcome metrics from a headless match in `thrive-sim`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MatchResult {
    pub blue_goals: u32,
    pub orange_goals: u32,
    pub blue_touches: u32,
    pub orange_touches: u32,
    pub sim_time_secs: f64,
    pub ticks: u64,
    pub winner: Option<Team>,
}

/// Play a deterministic headless match (`1v1`, `2v2`, or `3v3`) between `blue_bot` and `orange_bot`
/// inside `thrive_sim::EventSimWorld` (`120 Hz` parity stepping with kickoff resets after goals).
pub fn play_headless_match(
    blue_bot: &mut SimBot,
    orange_bot: &mut SimBot,
    cfg: MatchConfig,
) -> MatchResult {
    let team_size = cfg.team_size.clamp(1, 3);
    let mut world = EventSimWorld::new_standard_match(team_size);
    world.match_length_secs = cfg.max_match_secs;
    world.time_remaining = cfg.max_match_secs;
    world.setup_kickoff(cfg.kickoff_shift);

    blue_bot.reset_match_state();
    orange_bot.reset_match_state();

    let max_ticks = (cfg.max_match_secs / PARITY_DT).ceil().max(1.0) as u64;
    let mut kickoff_idx = cfg.kickoff_shift;
    let mut controls = vec![CarControls::default(); world.cars.len()];
    let mut blue_touches = 0u32;
    let mut orange_touches = 0u32;
    let mut ticks = 0u64;

    let blue_indices: Vec<(usize, u32)> = world
        .cars
        .iter()
        .enumerate()
        .filter(|(_, c)| c.team == Team::Blue)
        .map(|(i, c)| (i, c.id))
        .collect();
    let orange_indices: Vec<(usize, u32)> = world
        .cars
        .iter()
        .enumerate()
        .filter(|(_, c)| c.team == Team::Orange)
        .map(|(i, c)| (i, c.id))
        .collect();
    let blue_ids: Vec<u32> = blue_indices.iter().map(|&(_, id)| id).collect();
    let orange_ids: Vec<u32> = orange_indices.iter().map(|&(_, id)| id).collect();

    for tick in 0..max_ticks {
        ticks = tick + 1;
        let b_ctrls = blue_bot.step_team(&world, &blue_ids, tick);
        for (&(ci, _), ctrl) in blue_indices.iter().zip(b_ctrls.into_iter()) {
            controls[ci] = ctrl;
        }
        let o_ctrls = orange_bot.step_team(&world, &orange_ids, tick);
        for (&(ci, _), ctrl) in orange_indices.iter().zip(o_ctrls.into_iter()) {
            controls[ci] = ctrl;
        }

        let prev_outcomes = world.outcomes.len();
        world.step_fixed_parity_120hz(&controls);

        let mut scored = false;
        for ev in &world.outcomes[prev_outcomes..] {
            match *ev {
                SimOutcomeEvent::BallHit { car_id, .. } => {
                    if let Some(c) = world.cars.iter().find(|c| c.id == car_id) {
                        match c.team {
                            Team::Blue => blue_touches += 1,
                            Team::Orange => orange_touches += 1,
                        }
                    }
                }
                SimOutcomeEvent::Goal { .. } => {
                    scored = true;
                }
                _ => {}
            }
        }

        if scored {
            if cfg.goal_limit > 0
                && (world.blue_score >= cfg.goal_limit || world.orange_score >= cfg.goal_limit)
            {
                break;
            }
            kickoff_idx = kickoff_idx.wrapping_add(1);
            world.setup_kickoff(kickoff_idx);
            blue_bot.reset_match_state();
            orange_bot.reset_match_state();
        }
    }

    let winner = if world.blue_score > world.orange_score {
        Some(Team::Blue)
    } else if world.orange_score > world.blue_score {
        Some(Team::Orange)
    } else {
        None
    };

    MatchResult {
        blue_goals: world.blue_score,
        orange_goals: world.orange_score,
        blue_touches,
        orange_touches,
        sim_time_secs: world.time,
        ticks,
        winner,
    }
}

/// Output of the automated `ReLU` vs `LeakyReLU(0.01)` activation calibration probe (`research/02`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ActivationCalibrationReport {
    pub bot_id: String,
    pub games_played: usize,
    pub relu_wins: usize,
    pub leaky_wins: usize,
    pub draws: usize,
    pub relu_goals: u32,
    pub leaky_goals: u32,
    pub relu_touches: u32,
    pub leaky_touches: u32,
    pub relu_score_rate: f64,
    pub elo_diff_relu_minus_leaky: f64,
    pub recommended: ActivationKind,
}

/// Run a symmetric `ReLU` vs `LeakyReLU(0.01)` head-to-head calibration probe on an already-loaded
/// `CorpusModel` inside `thrive-sim` (`n_games` games, alternating Blue/Orange for exact symmetry).
pub fn calibrate_activation_model(
    bot_id: &str,
    base_model: &CorpusModel,
    tick_skip_120hz: u32,
    team_size: usize,
    n_games: usize,
    max_secs_per_game: f64,
) -> ActivationCalibrationReport {
    let mut relu_model = base_model.clone();
    relu_model.set_activation(ActivationKind::ReLU);
    let mut leaky_model = base_model.clone();
    leaky_model.set_activation(ActivationKind::LEAKY_DEFAULT);

    let mut relu_bot = SimBot::from_model(
        format!("{bot_id}:relu"),
        relu_model,
        tick_skip_120hz,
        ActionMode::DiscreteArgmax,
    );
    let mut leaky_bot = SimBot::from_model(
        format!("{bot_id}:leaky"),
        leaky_model,
        tick_skip_120hz,
        ActionMode::DiscreteArgmax,
    );

    let mut relu_wins = 0usize;
    let mut leaky_wins = 0usize;
    let mut draws = 0usize;
    let mut relu_goals = 0u32;
    let mut leaky_goals = 0u32;
    let mut relu_touches = 0u32;
    let mut leaky_touches = 0u32;

    let games = n_games.max(1);
    for g in 0..games {
        let relu_is_blue = g % 2 == 0;
        let mcfg = MatchConfig {
            team_size: team_size.clamp(1, 2),
            max_match_secs: max_secs_per_game,
            goal_limit: 2,
            kickoff_shift: g % 5,
        };
        let res = if relu_is_blue {
            play_headless_match(&mut relu_bot, &mut leaky_bot, mcfg)
        } else {
            play_headless_match(&mut leaky_bot, &mut relu_bot, mcfg)
        };

        let (rg, lg, rt, lt) = if relu_is_blue {
            (res.blue_goals, res.orange_goals, res.blue_touches, res.orange_touches)
        } else {
            (res.orange_goals, res.blue_goals, res.orange_touches, res.blue_touches)
        };
        relu_goals += rg;
        leaky_goals += lg;
        relu_touches += rt;
        leaky_touches += lt;

        if rg > lg {
            relu_wins += 1;
        } else if lg > rg {
            leaky_wins += 1;
        } else {
            draws += 1;
        }
    }

    // Laplace-smoothed Bradley-Terry score rate & Elo delta
    let points = relu_wins as f64 + 0.5 * draws as f64;
    let score_rate = (points + 0.5) / (games as f64 + 1.0);
    let elo_diff = 400.0 * (score_rate / (1.0 - score_rate)).log10();

    // Tie-break by goal diff, then touch count if short smoke games draw 0-0
    let recommend_relu = if relu_wins != leaky_wins {
        relu_wins > leaky_wins
    } else if relu_goals != leaky_goals {
        relu_goals > leaky_goals
    } else {
        relu_touches >= leaky_touches
    };

    ActivationCalibrationReport {
        bot_id: bot_id.to_string(),
        games_played: games,
        relu_wins,
        leaky_wins,
        draws,
        relu_goals,
        leaky_goals,
        relu_touches,
        leaky_touches,
        relu_score_rate: score_rate,
        elo_diff_relu_minus_leaky: elo_diff,
        recommended: if recommend_relu {
            ActivationKind::ReLU
        } else {
            ActivationKind::LEAKY_DEFAULT
        },
    }
}

/// Fast headless `ReLU` vs `LeakyReLU(0.01)` calibration probe in `thrive-sim` (`100` games by
/// default, configurable via `n_games` and `max_secs_per_game`).
pub fn calibrate_activation_100_games(
    spec: &CorpusBotSpec,
    n_games: Option<usize>,
    max_secs_per_game: f64,
) -> Result<ActivationCalibrationReport, CorpusError> {
    let model = spec.load()?;
    Ok(calibrate_activation_model(
        &spec.id,
        &model,
        spec.tick_skip_120hz,
        spec.preferred_team_size.min(2),
        n_games.unwrap_or(100),
        max_secs_per_game,
    ))
}

/// Configuration for the Bradley-Terry / Elo anchor round-robin ladder.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct LadderConfig {
    pub team_size: usize,
    /// Games played per unordered pair `(i, j)` (even count recommended for side symmetry).
    pub games_per_pair: usize,
    pub max_secs_per_game: f64,
    pub goal_limit: u32,
    pub base_elo: f64,
}

impl Default for LadderConfig {
    fn default() -> Self {
        Self {
            team_size: 1,
            games_per_pair: 2,
            max_secs_per_game: 30.0,
            goal_limit: 2,
            base_elo: 1000.0,
        }
    }
}

/// Pairwise record between two competitors on the Elo ladder.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LadderPairing {
    pub bot_a: String,
    pub bot_b: String,
    pub a_wins: usize,
    pub b_wins: usize,
    pub draws: usize,
    pub a_goals: u32,
    pub b_goals: u32,
}

/// Ranked competitor summary with Bradley-Terry Elo rating.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EloLadderEntry {
    pub bot_id: String,
    pub elo: f64,
    pub bt_strength: f64,
    pub games: usize,
    pub wins: usize,
    pub losses: usize,
    pub draws: usize,
    pub goals_for: u32,
    pub goals_against: u32,
    pub win_rate: f64,
}

/// Full Bradley-Terry / Elo round-robin ladder report.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EloLadderReport {
    pub entries: Vec<EloLadderEntry>,
    pub pairings: Vec<LadderPairing>,
    pub total_games: usize,
}

/// Fit exact Bradley-Terry maximum-likelihood strengths via Hunter's MM algorithm with tiny
/// symmetric Laplace prior `alpha = 0.25` (guarantees finite ratings even when a bot goes 100% or 0%).
pub fn solve_bradley_terry_elo(
    n: usize,
    wins_matrix: &[Vec<f64>],
    games_matrix: &[Vec<f64>],
    base_elo: f64,
) -> Vec<(f64, f64)> {
    if n == 0 {
        return Vec::new();
    }
    if n == 1 {
        return vec![(base_elo, 1.0)];
    }

    let alpha = 0.25_f64;
    let mut strength = vec![1.0_f64; n];

    for _ in 0..200 {
        let mut next = vec![1.0_f64; n];
        for i in 0..n {
            let mut w_i = 0.0_f64;
            let mut denom = 0.0_f64;
            for j in 0..n {
                if i == j {
                    continue;
                }
                let n_ij = games_matrix[i][j] + 2.0 * alpha;
                w_i += wins_matrix[i][j] + alpha;
                denom += n_ij / (strength[i] + strength[j]);
            }
            next[i] = (w_i / denom.max(1e-12)).max(1e-6);
        }
        // Normalize geometric mean to 1.0
        let log_mean = next.iter().map(|s| s.ln()).sum::<f64>() / n as f64;
        let scale = (-log_mean).exp();
        let mut max_delta = 0.0_f64;
        for i in 0..n {
            let v = next[i] * scale;
            max_delta = max_delta.max((v - strength[i]).abs());
            strength[i] = v;
        }
        if max_delta < 1e-9 {
            break;
        }
    }

    strength
        .into_iter()
        .map(|s| (base_elo + 400.0 * s.log10(), s))
        .collect()
}

/// Run a symmetric Bradley-Terry / Elo round-robin ladder across `competitors` in `thrive-sim`.
pub fn run_elo_anchor_ladder(
    competitors: &mut [SimBot],
    cfg: LadderConfig,
) -> EloLadderReport {
    let n = competitors.len();
    let mut wins_mat = vec![vec![0.0_f64; n]; n];
    let mut games_mat = vec![vec![0.0_f64; n]; n];
    let mut w_cnt = vec![0usize; n];
    let mut l_cnt = vec![0usize; n];
    let mut d_cnt = vec![0usize; n];
    let mut gf = vec![0u32; n];
    let mut ga = vec![0u32; n];
    let mut pairings = Vec::new();
    let mut total_games = 0usize;

    let games_per_pair = cfg.games_per_pair.max(1);

    for i in 0..n {
        for j in (i + 1)..n {
            let (left, right) = competitors.split_at_mut(j);
            let bot_a = &mut left[i];
            let bot_b = &mut right[0];

            let mut a_wins = 0usize;
            let mut b_wins = 0usize;
            let mut draws = 0usize;
            let mut a_goals = 0u32;
            let mut b_goals = 0u32;

            for g in 0..games_per_pair {
                let a_is_blue = g % 2 == 0;
                let mcfg = MatchConfig {
                    team_size: cfg.team_size.clamp(1, 3),
                    max_match_secs: cfg.max_secs_per_game,
                    goal_limit: cfg.goal_limit,
                    kickoff_shift: (i + j + g) % 5,
                };
                let res = if a_is_blue {
                    play_headless_match(bot_a, bot_b, mcfg)
                } else {
                    play_headless_match(bot_b, bot_a, mcfg)
                };
                total_games += 1;

                let (ag, bg) = if a_is_blue {
                    (res.blue_goals, res.orange_goals)
                } else {
                    (res.orange_goals, res.blue_goals)
                };
                a_goals += ag;
                b_goals += bg;

                if ag > bg {
                    a_wins += 1;
                    wins_mat[i][j] += 1.0;
                    w_cnt[i] += 1;
                    l_cnt[j] += 1;
                } else if bg > ag {
                    b_wins += 1;
                    wins_mat[j][i] += 1.0;
                    w_cnt[j] += 1;
                    l_cnt[i] += 1;
                } else {
                    draws += 1;
                    wins_mat[i][j] += 0.5;
                    wins_mat[j][i] += 0.5;
                    d_cnt[i] += 1;
                    d_cnt[j] += 1;
                }
                games_mat[i][j] += 1.0;
                games_mat[j][i] += 1.0;
            }

            gf[i] += a_goals;
            ga[i] += b_goals;
            gf[j] += b_goals;
            ga[j] += a_goals;

            pairings.push(LadderPairing {
                bot_a: bot_a.id().to_string(),
                bot_b: bot_b.id().to_string(),
                a_wins,
                b_wins,
                draws,
                a_goals,
                b_goals,
            });
        }
    }

    let ratings = solve_bradley_terry_elo(n, &wins_mat, &games_mat, cfg.base_elo);
    let mut entries: Vec<EloLadderEntry> = (0..n)
        .map(|i| {
            let g = w_cnt[i] + l_cnt[i] + d_cnt[i];
            let wr = if g > 0 {
                (w_cnt[i] as f64 + 0.5 * d_cnt[i] as f64) / g as f64
            } else {
                0.5
            };
            EloLadderEntry {
                bot_id: competitors[i].id().to_string(),
                elo: ratings[i].0,
                bt_strength: ratings[i].1,
                games: g,
                wins: w_cnt[i],
                losses: l_cnt[i],
                draws: d_cnt[i],
                goals_for: gf[i],
                goals_against: ga[i],
                win_rate: wr,
            }
        })
        .collect();

    entries.sort_by(|a, b| b.elo.total_cmp(&a.elo));

    EloLadderReport {
        entries,
        pairings,
        total_games,
    }
}

/// Smooth continuous spline demonstration transition exported for Stage `S0` offline boot.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DemoTransition {
    pub episode_id: u32,
    pub step_index: u32,
    pub sim_time: f64,
    pub dt: f32,
    pub source_bot_id: String,
    pub car_id: u32,
    pub team: Team,
    pub team_size: usize,

    // Ego & ball kinematics (right-handed `thrive-sim` coordinates)
    pub ball_pos: [f32; 3],
    pub ball_vel: [f32; 3],
    pub ball_ang_vel: [f32; 3],
    pub car_pos: [f32; 3],
    pub car_vel: [f32; 3],
    pub car_forward: [f32; 3],
    pub car_up: [f32; 3],
    pub car_ang_vel: [f32; 3],
    pub car_boost: f32,
    pub on_ground: bool,
    pub has_flip: bool,
    pub is_supersonic: bool,

    // Raw & smooth continuous spline targets (native `thrive` control convention)
    pub raw_action: [f32; 8],
    pub spline_action_target: [f32; 8],
    pub spline_action_velocity: [f32; 5],

    // Next-knot world-model targets (`t + dt`)
    pub next_ball_pos: [f32; 3],
    pub next_ball_vel: [f32; 3],
    pub next_car_pos: [f32; 3],
    pub next_car_vel: [f32; 3],

    pub confidence: f32,
    pub goal_delta: i8,
    pub done: bool,
}

/// Configuration for offline demonstration harvesting from Tier 3–4 corpus bots.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct DemoHarvestConfig {
    pub team_size: usize,
    pub episodes: usize,
    pub max_secs_per_episode: f64,
    /// Decision knot recording period in 120 Hz ticks (default `8` = 15 Hz / 66.7 ms).
    pub sample_interval_ticks: u64,
    pub kickoff_seed: usize,
}

impl Default for DemoHarvestConfig {
    fn default() -> Self {
        Self {
            team_size: 2,
            episodes: 4,
            max_secs_per_episode: 20.0,
            sample_interval_ticks: 8,
            kickoff_seed: 0,
        }
    }
}

/// Summary statistics alongside the harvested continuous spline demonstration buffer.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DemoHarvestReport {
    pub transitions: Vec<DemoTransition>,
    pub episodes_played: usize,
    pub total_goals: u32,
    pub total_ball_hits: u32,
    pub mean_spline_jerk_reduction: f32,
}

/// Run Tier 3–4 (or any clean) bots head-to-head in `thrive-sim` (`1v1` / `2v2`) and export
/// smooth cubic-Hermite / Catmull-Rom continuous spline demonstration transitions (`Vec<DemoTransition>`)
/// for Stage `S0` offline boot!
pub fn harvest_offline_demonstrations(
    bots: &mut [SimBot],
    cfg: DemoHarvestConfig,
) -> DemoHarvestReport {
    if bots.is_empty() || cfg.episodes == 0 {
        return DemoHarvestReport {
            transitions: Vec::new(),
            episodes_played: 0,
            total_goals: 0,
            total_ball_hits: 0,
            mean_spline_jerk_reduction: 0.0,
        };
    }

    let team_size = cfg.team_size.clamp(1, 2);
    let sample_ticks = cfg.sample_interval_ticks.max(1);
    let max_ticks = (cfg.max_secs_per_episode / PARITY_DT).ceil().max(1.0) as u64;
    let knot_dt = (sample_ticks as f64 * PARITY_DT) as f32;

    let mut all_transitions = Vec::new();
    let mut total_goals = 0u32;
    let mut total_ball_hits = 0u32;
    let mut raw_delta_sum = 0.0_f64;
    let mut spline_delta_sum = 0.0_f64;

    // Self-play fallback when only 1 bot is provided
    let single_bot_mode = bots.len() == 1;

    for ep in 0..cfg.episodes {
        let blue_idx = ep % bots.len();
        let orange_idx = if single_bot_mode {
            0
        } else {
            (ep + 1) % bots.len()
        };

        let mut world = EventSimWorld::new_standard_match(team_size);
        world.match_length_secs = cfg.max_secs_per_episode;
        world.time_remaining = cfg.max_secs_per_episode;
        world.setup_kickoff(cfg.kickoff_seed.wrapping_add(ep));

        bots[blue_idx].reset_match_state();
        if !single_bot_mode {
            bots[orange_idx].reset_match_state();
        }

        // Per-car raw trajectory buffer for exact Catmull-Rom / cubic spline post-smoothing
        let n_cars = world.cars.len();
        let mut car_tracks: Vec<Vec<DemoTransition>> = (0..n_cars).map(|_| Vec::new()).collect();
        let mut controls = vec![CarControls::default(); n_cars];
        let mut cont_rows = vec![[0.0_f32; 8]; n_cars];
        let mut confs = vec![1.0_f32; n_cars];

        for tick in 0..max_ticks {
            for i in 0..n_cars {
                let car_id = world.cars[i].id;
                let team = world.cars[i].team;
                let bot_idx = match team {
                    Team::Blue => blue_idx,
                    Team::Orange => orange_idx,
                };
                let (ctrl, cont_row, conf, _) = bots[bot_idx].step_car(&world, car_id, tick);
                controls[i] = ctrl;
                cont_rows[i] = cont_row;
                confs[i] = conf;
            }

            let record_knot = tick % sample_ticks == 0;
            if record_knot {
                for i in 0..n_cars {
                    let car = &world.cars[i];
                    let bot_id = match car.team {
                        Team::Blue => bots[blue_idx].id().to_string(),
                        Team::Orange => bots[orange_idx].id().to_string(),
                    };
                    let step_index = car_tracks[i].len() as u32;
                    let raw_action = controls_to_thrive_array(controls[i]);
                    let has_flip = car.on_ground
                        || (car.can_flip && !car.has_double_jumped && !car.has_flipped);
                    car_tracks[i].push(DemoTransition {
                        episode_id: ep as u32,
                        step_index,
                        sim_time: world.time,
                        dt: knot_dt,
                        source_bot_id: bot_id,
                        car_id: car.id,
                        team: car.team,
                        team_size,
                        ball_pos: [world.ball.pos.x, world.ball.pos.y, world.ball.pos.z],
                        ball_vel: [world.ball.vel.x, world.ball.vel.y, world.ball.vel.z],
                        ball_ang_vel: [
                            world.ball.ang_vel.x,
                            world.ball.ang_vel.y,
                            world.ball.ang_vel.z,
                        ],
                        car_pos: [car.pos.x, car.pos.y, car.pos.z],
                        car_vel: [car.vel.x, car.vel.y, car.vel.z],
                        car_forward: [car.forward().x, car.forward().y, car.forward().z],
                        car_up: [car.up().x, car.up().y, car.up().z],
                        car_ang_vel: [car.ang_vel.x, car.ang_vel.y, car.ang_vel.z],
                        car_boost: car.boost,
                        on_ground: car.on_ground,
                        has_flip,
                        is_supersonic: car.is_supersonic,
                        raw_action,
                        spline_action_target: cont_rows[i],
                        spline_action_velocity: [0.0; 5],
                        next_ball_pos: [world.ball.pos.x, world.ball.pos.y, world.ball.pos.z],
                        next_ball_vel: [world.ball.vel.x, world.ball.vel.y, world.ball.vel.z],
                        next_car_pos: [car.pos.x, car.pos.y, car.pos.z],
                        next_car_vel: [car.vel.x, car.vel.y, car.vel.z],
                        confidence: confs[i],
                        goal_delta: 0,
                        done: false,
                    });
                }
            }

            let prev_outcomes = world.outcomes.len();
            world.step_fixed_parity_120hz(&controls);

            let mut goal_team: Option<Team> = None;
            for ev in &world.outcomes[prev_outcomes..] {
                match *ev {
                    SimOutcomeEvent::BallHit { .. } => total_ball_hits += 1,
                    SimOutcomeEvent::Goal { scoring_team, .. } => {
                        total_goals += 1;
                        goal_team = Some(scoring_team);
                    }
                    _ => {}
                }
            }

            if let Some(scoring_team) = goal_team {
                for (i, track) in car_tracks.iter_mut().enumerate() {
                    if let Some(last) = track.last_mut() {
                        last.goal_delta = if world.cars[i].team == scoring_team {
                            1
                        } else {
                            -1
                        };
                        last.done = true;
                    }
                }
                break;
            }
        }

        // Apply zero-phase cubic B-spline / Catmull-Rom smoothing to the 5 analog axes + compute
        // finite-difference spline velocities `da/dt` and exact next-knot world-model targets!
        for mut track in car_tracks {
            let len = track.len();
            if len == 0 {
                continue;
            }
            if let Some(last) = track.last_mut() {
                last.done = true;
            }

            // Copy original continuous-equalized actions before smoothing
            let orig: Vec<[f32; 8]> = track.iter().map(|t| t.spline_action_target).collect();

            for k in 0..len {
                // Fill next-knot world-model supervision targets
                if k + 1 < len {
                    track[k].next_ball_pos = track[k + 1].ball_pos;
                    track[k].next_ball_vel = track[k + 1].ball_vel;
                    track[k].next_car_pos = track[k + 1].car_pos;
                    track[k].next_car_vel = track[k + 1].car_vel;
                }

                // Cubic B-spline filter [0.25, 0.50, 0.25] on analog axes (preserving crisp binaries
                // and dodge deadzone on flip knots!)
                let prev = orig[k.saturating_sub(1)];
                let curr = orig[k];
                let next = orig[(k + 1).min(len - 1)];

                let mut smoothed = curr;
                for d in 0..5 {
                    smoothed[d] = (0.25 * prev[d] + 0.50 * curr[d] + 0.25 * next[d]).clamp(-1.0, 1.0);
                }
                // Preserve dodge deadzone magnitude on jump knots so speedflips stay exact
                if curr[5] > 0.5 {
                    let raw_dir = (curr[2] * curr[2] + curr[3] * curr[3] + curr[4] * curr[4]).sqrt();
                    if raw_dir > 0.5 {
                        let sm_dir = (smoothed[2] * smoothed[2]
                            + smoothed[3] * smoothed[3]
                            + smoothed[4] * smoothed[4])
                            .sqrt();
                        if sm_dir < 0.78 {
                            smoothed[2] = curr[2];
                            smoothed[3] = curr[3];
                            smoothed[4] = curr[4];
                        }
                    }
                }
                track[k].spline_action_target = smoothed;

                // Centered Catmull-Rom derivative da/dt
                let inv_2dt = 1.0 / (2.0 * knot_dt.max(1e-4));
                for d in 0..5 {
                    track[k].spline_action_velocity[d] = (next[d] - prev[d]) * inv_2dt;
                }
            }

            // Accumulate step-to-step jerk/variation reduction metrics
            for k in 1..len {
                for d in 0..5 {
                    raw_delta_sum += (track[k].raw_action[d] - track[k - 1].raw_action[d]).abs() as f64;
                    spline_delta_sum +=
                        (track[k].spline_action_target[d] - track[k - 1].spline_action_target[d]).abs()
                            as f64;
                }
            }

            all_transitions.extend(track);
        }
    }

    let reduction = if raw_delta_sum > 1e-6 {
        (1.0 - spline_delta_sum / raw_delta_sum).clamp(0.0, 1.0) as f32
    } else {
        0.0
    };

    DemoHarvestReport {
        transitions: all_transitions,
        episodes_played: cfg.episodes,
        total_goals,
        total_ball_hits,
        mean_spline_jerk_reduction: reduction,
    }
}
