//! `thrive calibrate-corpus`: R08 GPU activation calibration & 2v2 Bradley-Terry Elo ladder.

use crate::paths::{corpus_root, results_dir};
use anyhow::Result;
use std::fs;
use std::sync::Arc;
use std::time::Instant;
use thrive_corpus::{
    ActionMode, ActivationKind, REQUV7_APEX_ID, discover_corpus, load_requv7_sanitized_apex,
    solve_bradley_terry_elo,
};
use thrive_cuda::{CudaEnv, ProvenanceLedger, ProvenanceSpan};
use thrive_evo::{GpuCompetitor, gpu_calibrate_activation_100_games, gpu_run_competitor_series};

pub(crate) fn run_calibrate_corpus(
    ordinal: usize,
    cal_secs_per_game: f32,
    ladder_secs_per_game: f32,
    ladder_games_per_pair: usize,
) -> Result<()> {
    let t0 = Instant::now();
    let env = Arc::new(CudaEnv::new_required(ordinal)?);
    let mut span = ProvenanceSpan::start("R08-GPU", "gpu-corpus-calibration-and-5min-ladder", env.nvml.as_ref());
    let croot = corpus_root();
    let discovery = discover_corpus(&croot)?;
    println!(
        "=== R08 GPU Corpus Activation Calibration (100 games each @ {:.0}s) & Full {:.0}s 2v2 Elo Ladder ===",
        cal_secs_per_game, ladder_secs_per_game
    );

    // 1. 100-game GPU ReLU vs LeakyReLU(0.01) calibration for every major unverified boss
    let mut verified_acts: std::collections::BTreeMap<String, String> = std::collections::BTreeMap::new();
    verified_acts.insert("mechanoid-latest".to_string(), "leaky-relu(0.01)".to_string());
    verified_acts.insert("nyxcontinuos-test".to_string(), "relu".to_string());

    let requv7_base = load_requv7_sanitized_apex(&croot, ActivationKind::LEAKY_DEFAULT)?;
    let requv7_threats_stripped = requv7_base.security_report.pickle_threats_detected.len();

    struct CalRow {
        id: String,
        team_size: usize,
        leaky_w: usize,
        relu_w: usize,
        draws: usize,
        leaky_g: u64,
        relu_g: u64,
        winner: ActivationKind,
        wall_s: f64,
    }
    let mut cal_rows: Vec<CalRow> = Vec::new();
    let cal_targets: Vec<(&str, usize, usize)> = vec![
        (REQUV7_APEX_ID, 2, 8),
        ("glaze-2s-147b", 2, 8),
        ("requiem-v6-kx", 2, 8),
        ("kairo-pp", 2, 6),
        ("nyx-399", 2, 8),
        ("pluto-v1-1s", 1, 4),
        ("wolvot-31", 1, 4),
    ];

    for (idx, &(bot_id, ts, tick_skip)) in cal_targets.iter().enumerate() {
        let model = if bot_id == REQUV7_APEX_ID {
            requv7_base.clone()
        } else {
            let spec = discovery
                .find_by_id(bot_id)
                .ok_or_else(|| anyhow::anyhow!("{bot_id} not found in corpus"))?;
            spec.load_with_activation(ActivationKind::LEAKY_DEFAULT)?
        };
        let (winner, res) = gpu_calibrate_activation_100_games(
            env.clone(),
            bot_id,
            &model,
            ts,
            cal_secs_per_game,
            tick_skip,
            2026_0100 + idx as u64 * 997,
        )?;
        span.sample_vram();
        println!(
            "  [GPU Cal 100g {}v{}] {:<18} Leaky {}W-{}D-{}L ReLU | Goals {}:{} | {:.1}s -> {}",
            ts,
            ts,
            bot_id,
            res.a_wins,
            res.draws,
            res.b_wins,
            res.a_goals,
            res.b_goals,
            res.wall_secs,
            winner.label()
        );
        verified_acts.insert(bot_id.to_string(), winner.label().to_string());
        cal_rows.push(CalRow {
            id: bot_id.to_string(),
            team_size: ts,
            leaky_w: res.a_wins,
            relu_w: res.b_wins,
            draws: res.draws,
            leaky_g: res.a_goals,
            relu_g: res.b_goals,
            winner,
            wall_s: res.wall_secs,
        });
    }

    let rdir = results_dir();
    fs::create_dir_all(&rdir)?;
    let acts_path = rdir.join("boss_activations.json");
    fs::write(&acts_path, serde_json::to_string_pretty(&verified_acts)?)?;
    println!("Saved calibrated activations to {}", acts_path.display());

    // 2. Full 5-minute (300 s) Regulation + Sudden-Death OT 2v2 Bradley-Terry Elo Anchor Ladder on GPU!
    let act_for = |id: &str| -> ActivationKind {
        match verified_acts.get(id).map(|s| s.as_str()) {
            Some("relu") => ActivationKind::ReLU,
            _ => ActivationKind::LEAKY_DEFAULT,
        }
    };

    enum LadderEntryModel {
        Boss(thrive_corpus::CorpusModel, usize, ActionMode),
        Tactical(f32, usize),
    }
    let mut ladder_bots: Vec<(String, LadderEntryModel)> = Vec::new();
    {
        let mut m = requv7_base.clone();
        m.set_activation(act_for(REQUV7_APEX_ID));
        ladder_bots.push((
            REQUV7_APEX_ID.to_string(),
            LadderEntryModel::Boss(m, 8, ActionMode::DiscreteArgmax),
        ));
    }
    let ladder_ids = [
        "glaze-2s-147b",
        "requiem-v6-kx",
        "mechanoid-latest",
        "kairo-pp",
        "nyx-399",
        "nyxcontinuos-test",
        "pluto-v1-1s",
    ];
    for id in ladder_ids {
        if let Some(spec) = discovery.find_by_id(id) {
            let model = spec.load_with_activation(act_for(id))?;
            let mode = if model.is_continuous() {
                ActionMode::ContinuousEqualized
            } else {
                ActionMode::DiscreteArgmax
            };
            ladder_bots.push((id.to_string(), LadderEntryModel::Boss(model, spec.tick_skip_120hz as usize, mode)));
        }
    }
    ladder_bots.push((
        "supersonic-tactical".to_string(),
        LadderEntryModel::Tactical(1.0, 4),
    ));

    let n = ladder_bots.len();
    let mut wins_mat = vec![vec![0.0_f64; n]; n];
    let mut games_mat = vec![vec![0.0_f64; n]; n];
    let mut w_tot = vec![0usize; n];
    let mut d_tot = vec![0usize; n];
    let mut l_tot = vec![0usize; n];
    let mut gf_tot = vec![0u64; n];
    let mut ga_tot = vec![0u64; n];
    let mut total_ladder_games = 0usize;

    let mut pair_idx = 0u64;
    for i in 0..n {
        for j in (i + 1)..n {
            pair_idx += 1;
            let comp_a = match &ladder_bots[i].1 {
                LadderEntryModel::Boss(m, sk, md) => GpuCompetitor::CorpusBoss {
                    model: m,
                    tick_skip: *sk,
                    mode: *md,
                },
                LadderEntryModel::Tactical(skl, sk) => GpuCompetitor::Tactical {
                    skill: *skl,
                    tick_skip: *sk,
                },
            };
            let comp_b = match &ladder_bots[j].1 {
                LadderEntryModel::Boss(m, sk, md) => GpuCompetitor::CorpusBoss {
                    model: m,
                    tick_skip: *sk,
                    mode: *md,
                },
                LadderEntryModel::Tactical(skl, sk) => GpuCompetitor::Tactical {
                    skill: *skl,
                    tick_skip: *sk,
                },
            };
            let res = gpu_run_competitor_series(
                env.clone(),
                &ladder_bots[i].0,
                comp_a,
                &ladder_bots[j].0,
                comp_b,
                ladder_games_per_pair,
                2,
                ladder_secs_per_game,
                2026_5000 + pair_idx * 1337,
            )?;
            span.sample_vram();
            let eff_a = res.a_wins as f64 + 0.5 * res.draws as f64;
            let eff_b = res.b_wins as f64 + 0.5 * res.draws as f64;
            wins_mat[i][j] += eff_a;
            wins_mat[j][i] += eff_b;
            games_mat[i][j] += res.n_games as f64;
            games_mat[j][i] += res.n_games as f64;
            w_tot[i] += res.a_wins;
            d_tot[i] += res.draws;
            l_tot[i] += res.b_wins;
            gf_tot[i] += res.a_goals;
            ga_tot[i] += res.b_goals;
            w_tot[j] += res.b_wins;
            d_tot[j] += res.draws;
            l_tot[j] += res.a_wins;
            gf_tot[j] += res.b_goals;
            ga_tot[j] += res.a_goals;
            total_ladder_games += res.n_games;
            println!(
                "  [5-min 2v2] {:<18} vs {:<18}: {}-{}-{} (goals {}:{}) [{:.1}s]",
                ladder_bots[i].0,
                ladder_bots[j].0,
                res.a_wins,
                res.draws,
                res.b_wins,
                res.a_goals,
                res.b_goals,
                res.wall_secs
            );
        }
    }

    let ratings = solve_bradley_terry_elo(n, &wins_mat, &games_mat, 1500.0);
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| ratings[b].0.total_cmp(&ratings[a].0));

    let wall_s = t0.elapsed().as_secs_f64();
    let prov = span.finish(
        wall_s,
        format!(
            "cal_bots={} ladder_games={} match_secs={:.0} top1={}({:.1})",
            cal_rows.len(),
            total_ladder_games,
            ladder_secs_per_game,
            ladder_bots[order[0]].0,
            ratings[order[0]].0
        ),
    );
    ProvenanceLedger::new(ProvenanceLedger::default_path()).append(&prov)?;

    let mut md = format!(
        "# R08 GPU Corpus Activation Calibration & Full 5-Minute 2v2 Bradley-Terry Elo Ladder\n\n\
        **Wall-Clock:** `{:.1} s` | **Peak NVML VRAM:** `{:.1} MiB` | **Energy:** `{:.1} J`  \n\
        **Clean Bots Discovered:** `{}` (`RequV7/POLICY.lt` `data.pkl` permanently blocked under `KS-6`, `pickle_executed = false`; **`requv7-apex`** loaded exclusively via clean-room finite raw-`f32` tensor sanitizer with `{}` pickle threats stripped)\n\n\
        ## 1. 100-Game GPU Activation Calibration (`LeakyReLU(0.01)` vs `ReLU`, `{:.0} s` + OT per game, 50 symmetric pairs)\n\n\
        | Bot ID | Mode | LeakyReLU W-D-L vs ReLU | Goals (Leaky:ReLU) | Verified Peak Activation | Wall |\n\
        |---|---|---|---:|---|---:|\n",
        wall_s,
        prov.peak_vram_mib,
        prov.joules,
        discovery.clean_bots.len(),
        requv7_threats_stripped,
        cal_secs_per_game
    );
    for r in &cal_rows {
        md.push_str(&format!(
            "| `{}` | `{}v{}` | `{}-{}-{}` | `{}:{}` | **`{}`** | `{:.1} s` |\n",
            r.id, r.team_size, r.team_size, r.leaky_w, r.draws, r.relu_w, r.leaky_g, r.relu_g, r.winner.label(), r.wall_s
        ));
    }
    md.push_str(&format!(
        "\n## 2. Full {:.0}-Second Regulation + OT 2v2 Bradley-Terry Elo Anchor Ladder (`{} total 2v2 games`, `{} competitors`, all at verified peak activations)\n\n\
        | Rank | Bot ID | Activation | Elo | W-D-L | Goals F:A | Win Rate |\n\
        |---:|---|---|---:|---|---|---:|\n",
        ladder_secs_per_game,
        total_ladder_games,
        n
    ));
    for (rank, &idx) in order.iter().enumerate() {
        let g = (w_tot[idx] + d_tot[idx] + l_tot[idx]).max(1) as f64;
        let wr = (w_tot[idx] as f64 + 0.5 * d_tot[idx] as f64) / g;
        let act_lbl = verified_acts
            .get(&ladder_bots[idx].0)
            .map(|s| s.as_str())
            .unwrap_or("heuristic");
        md.push_str(&format!(
            "| {} | `{}` | `{}` | `{:.1}` | `{}-{}-{}` | `{}:{}` | `{:.1}%` |\n",
            rank + 1,
            ladder_bots[idx].0,
            act_lbl,
            ratings[idx].0,
            w_tot[idx],
            d_tot[idx],
            l_tot[idx],
            gf_tot[idx],
            ga_tot[idx],
            wr * 100.0
        ));
    }
    let out_path = rdir.join("corpus_calibration_and_ladder.md");
    fs::write(&out_path, &md)?;
    println!("{md}");
    println!("Written to {}", out_path.display());
    Ok(())
}
