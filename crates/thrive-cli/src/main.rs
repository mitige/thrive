mod cmd;
mod gpu_pipeline;
mod jobs;
mod paths;
mod sandbox;
mod telemetry;

use anyhow::Result;
use clap::parser::ValueSource;
use clap::{CommandFactory, FromArgMatches, Parser, Subcommand};
use std::path::PathBuf;

#[derive(Parser)]
#[command(
    name = "thrive",
    about = "thrive cognitive-evolutionary Rocket League framework (100% Rust + 100% CUDA)"
)]
struct Cli {
    #[command(subcommand)]
    cmd: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Rounds R00-R02: Verify CUDA SM 8.6, cublasGemmEx BF16 TFLOPS, NVRTC cache, NVML KS-2, bio_priors, and Ed25519 IdentityPrior.
    Bringup {
        #[arg(long, default_value_t = 0)]
        ordinal: usize,
    },
    /// Gate G0 Full Audit: Physics parity (KS-3, T1), GPU PDES 4096 arenas, Safe Corpus (KS-6), Brain 6.21M, Mirror KS-5, Identity KS-7, FrozenMechanicsSuite 240 seal.
    G0Audit {
        #[arg(long, default_value_t = 0)]
        ordinal: usize,
    },
    /// R08 GPU: Run 100-game ReLU vs LeakyReLU(0.01) GPU activation calibration across key bosses and a full 5-minute 2v2 Bradley-Terry Elo anchor ladder.
    CalibrateCorpus {
        #[arg(long, default_value_t = 0)]
        ordinal: usize,
        #[arg(long, default_value_t = 120.0)]
        cal_secs_per_game: f32,
        #[arg(long, default_value_t = 300.0)]
        ladder_secs_per_game: f32,
        #[arg(long, default_value_t = 16)]
        ladder_games_per_pair: usize,
    },
    /// Execute unbroken continuous-SHA256-lineage S0 -> S1 -> S2 -> S3 -> S4 -> S5 GPU training & G1 -> G6 evaluation on RTX 3060.
    TrainCampaign {
        #[arg(long, default_value_t = 0)]
        ordinal: usize,
        #[arg(long, default_value_t = 28)]
        s0_episodes: usize,
        #[arg(long, default_value_t = 14)]
        s0_epochs: usize,
        #[arg(long, default_value_t = 3)]
        rl_rounds_per_stage: usize,
        #[arg(long, default_value_t = 16)]
        es_perturb: usize,
        #[arg(long, default_value_t = 8)]
        eval_matches: usize,
    },
    /// Run standalone live-GPU T4 Anti-Addiction (RL-P1..P7 + A1..A5) & T3 Turing audit on a BF16 checkpoint.
    EvalT3T4 {
        #[arg(long)]
        checkpoint: PathBuf,
        #[arg(long, default_value_t = 0)]
        ordinal: usize,
        #[arg(long, default_value_t = 5)]
        seeds: usize,
    },
    /// Stage S0 GPU High-SSL Distillation & World-Model Lock (>= 2,000,000 smooth cubic-spline transitions + DAgger, Gate G1).
    GpuS0 {
        #[arg(long, default_value_t = 0)]
        ordinal: usize,
        #[arg(long)]
        resume: Option<PathBuf>,
        #[arg(long, default_value_t = 512)]
        n_arenas: usize,
        #[arg(long, default_value_t = 48)]
        steps_per_chunk: usize,
        #[arg(long, default_value_t = 44)]
        total_chunks: usize,
        #[arg(long, default_value_t = 120)]
        updates_per_chunk: usize,
        #[arg(long, default_value_t = 40)]
        eval_games: usize,
        #[arg(long, default_value_t = 300.0)]
        eval_secs: f32,
        #[arg(long, default_value = "checkpoints/stage_S0.thrv")]
        out_ckpt: PathBuf,
        #[arg(long, default_value_t = 0x5060_2026)]
        seed: u64,
        /// S0-XL: Blue imitation teacher id (default `glaze-2s-147b`).
        #[arg(long)]
        teacher: Option<String>,
        /// S0-XL: peak learning rate override (default 8.5e-4 fresh / 2.2e-4 resume).
        #[arg(long)]
        lr_start: Option<f32>,
        /// S0-XL: final cosine learning rate override (default 3e-5).
        #[arg(long)]
        lr_end: Option<f32>,
        #[arg(long, default_value_t = 256)]
        minibatch_size: usize,
        #[arg(long, default_value_t = 0.65)]
        dagger_student_prob: f32,
        /// S0-XL: first chunk with live `Profile::elite()` student DAgger arenas (default 20-25% of run).
        #[arg(long)]
        dagger_start_chunk: Option<usize>,
        /// S0-XL: first chunk of the late (full student share) DAgger phase (default 55% of run).
        #[arg(long)]
        late_dagger_start_chunk: Option<usize>,
        #[arg(long, default_value_t = 8)]
        mid_eval_every: usize,
        #[arg(long, default_value_t = 16)]
        mid_eval_games: usize,
        #[arg(long, default_value_t = 60.0)]
        mid_eval_secs: f32,
        /// S0-XL: crash-resumable rolling lineage checkpoint every N chunks (0 = off; needs --resume).
        #[arg(long, default_value_t = 0)]
        rolling_every: usize,
        /// S0-XL: on student-driven DAgger cars, query the teacher with the student's actually
        /// executed previous action instead of the teacher's own phantom previous label.
        #[arg(long, default_value_t = false)]
        student_prev_action: bool,
    },
    /// Crash-resumable GPU-resident RL + PFSP/PSRO + EGGROLL + Dusk training (`S1 -> S5+`) preserving unbroken SHA-256 lineage.
    GpuTrain {
        #[arg(long, default_value_t = 0)]
        ordinal: usize,
        #[arg(long)]
        resume: PathBuf,
        #[arg(long, default_value = "S1")]
        stage: String,
        #[arg(long, default_value_t = 40)]
        iterations: usize,
        #[arg(long, default_value_t = 512)]
        n_arenas: usize,
        #[arg(long)]
        uniform_team_size: Option<u32>,
        #[arg(long, default_value_t = 64)]
        rollout_steps: usize,
        #[arg(long, default_value_t = 2)]
        ppo_epochs: usize,
        #[arg(long, default_value_t = 384)]
        minibatch_size: usize,
        #[arg(long, default_value_t = 1.2e-4)]
        lr: f32,
        #[arg(long, default_value_t = 0.002)]
        ent_coef: f32,
        #[arg(long, default_value_t = 0.004)]
        caps_t_coef: f32,
        #[arg(long, default_value_t = 0.0)]
        bc_prior_start: f32,
        #[arg(long, default_value_t = 0.0)]
        ks_teacher_start: f32,
        #[arg(long, default_value_t = 0)]
        critic_warmup_iters: usize,
        #[arg(long, default_value_t = 2)]
        k_rollout: usize,
        #[arg(long, default_value_t = 2)]
        k_train: usize,
        #[arg(long, default_value_t = 12)]
        es_every: usize,
        #[arg(long, default_value_t = 32)]
        es_perturb: usize,
        #[arg(long, default_value_t = 20)]
        dusk_every: usize,
        #[arg(long, default_value_t = 10)]
        eval_every: usize,
        #[arg(long, default_value_t = 32)]
        eval_games: usize,
        #[arg(long, default_value_t = 300.0)]
        eval_secs: f32,
        #[arg(long, default_value_t = false)]
        train_exploiters: bool,
        #[arg(long, default_value_t = 0)]
        pbt_pop: usize,
        #[arg(long)]
        out_ckpt: PathBuf,
        #[arg(long, default_value_t = 0x517A_2026)]
        seed: u64,
        /// Reward set for S2-S4 shaping: `slater` = exact stateful GigaLearn Slater/Naga classes
        /// (PassIncentiveNaga, SlaterPassing, MixedinitiateNaga, Mixeddoubletaprewardnaga,
        /// SlaterspeedAerial); `legacy` = the previous stateless Slater-inspired multipliers.
        #[arg(long, default_value = "slater")]
        reward_set: String,
        /// Ceiling of the adaptive KL trust-region LR multiplier (previously hard-coded 2.5).
        #[arg(long, default_value_t = 2.5)]
        kl_lr_max: f32,
        /// S2/S3 share of arenas in symmetric both-teams self-play (default 0.70 = previous fixed mix).
        #[arg(long, default_value_t = 0.70)]
        sp_frac: f32,
        /// JSON hyperparameter file; CLI flags override it
        #[arg(long)]
        config: Option<PathBuf>,
    },
    /// Strictly audit any checkpoint against all 5 Gate G1 criteria (WM cosine >= 0.94, mirror >= 0.85, KS-5, >= 95% WR vs Supersonic).
    VerifyG1 {
        #[arg(long, default_value_t = 0)]
        ordinal: usize,
        #[arg(long)]
        checkpoint: PathBuf,
        #[arg(long, default_value_t = 40)]
        eval_games: usize,
        #[arg(long, default_value_t = 300.0)]
        eval_secs: f32,
        #[arg(long, default_value_t = 2)]
        k_passes: usize,
        #[arg(long, default_value_t = 0x6100_2026)]
        seed: u64,
    },
    /// Read-only diagnostic: evaluate a checkpoint vs opponents (optionally sampling the policy); writes nothing.
    EvalVs {
        #[arg(long, default_value_t = 0)]
        ordinal: usize,
        #[arg(long)]
        checkpoint: PathBuf,
        /// Opponent ids (`supersonic-tactical` or any calibrated corpus boss); repeatable.
        #[arg(long)]
        opponent: Vec<String>,
        /// Opponent `thrive` checkpoints (played under `Profile::elite()`); repeatable.
        #[arg(long)]
        opponent_ckpt: Vec<PathBuf>,
        #[arg(long, default_value_t = 2)]
        team_size: u32,
        #[arg(long, default_value_t = 32)]
        games: usize,
        #[arg(long, default_value_t = 120.0)]
        secs: f32,
        #[arg(long, default_value_t = 2)]
        k_passes: usize,
        /// Sample the Beta/Bernoulli heads instead of acting on mean / p >= 0.5.
        #[arg(long, default_value_t = false)]
        stochastic: bool,
        /// `Profile::machine()` negative control (never a graduation result).
        #[arg(long, default_value_t = false)]
        machine: bool,
        #[arg(long, default_value_t = 0xE7A1_2026)]
        seed: u64,
    },
    /// Run ALL 5 strict full 5-minute graduation gates (Tier 1-3, Tier-4, #1 Apex + 1v1, 3 Fresh Exploiters, T3 Turing & T4 Choice).
    Graduate {
        #[arg(long, default_value_t = 0)]
        ordinal: usize,
        #[arg(long)]
        checkpoint: PathBuf,
        #[arg(long, default_value_t = 100)]
        games_per_matchup: usize,
        #[arg(long, default_value_t = 300.0)]
        match_secs: f32,
        #[arg(long, default_value_t = 2)]
        k_passes: usize,
        #[arg(long, default_value_t = 80)]
        exploiter_iters: usize,
        #[arg(long, default_value_t = 0x6AAD_2026)]
        seed: u64,
    },
    /// Play offline via `-rlbot` RLBot v5 FlatBuffers TCP or LAN `despair` bridge under strict `Profile::elite()`.
    Play {
        #[arg(long, default_value_t = 0)]
        ordinal: usize,
        #[arg(long)]
        checkpoint: PathBuf,
        #[arg(long, default_value = "rlbot")]
        mode: String,
        #[arg(long, default_value = "127.0.0.1:23234")]
        addr: String,
        #[arg(long, default_value_t = 0)]
        car_index: usize,
        #[arg(long, default_value_t = 2)]
        k_passes: usize,
        #[arg(long, default_value_t = false)]
        self_test: bool,
    },
    /// Launch the sober monochrome lowercase Rune desktop UI (`thrive-ui`) with live telemetry + auto-refreshing latest checkpoint 3D exhibition.
    Ui {
        #[arg(long)]
        checkpoint: Option<PathBuf>,
        #[arg(long, default_value = "results/live_telemetry.json")]
        telemetry: PathBuf,
        /// Keep `--checkpoint` pinned instead of automatically hot-reloading newer checkpoints as training writes them.
        #[arg(long, default_value_t = false)]
        pin: bool,
    },
}

fn main() -> Result<()> {
    let matches = Cli::command().get_matches();
    let cli = Cli::from_arg_matches(&matches)
        .map_err(|e| e.format(&mut Cli::command()))
        .unwrap_or_else(|e| e.exit());
    match cli.cmd {
        Command::Bringup { ordinal } => cmd::bringup::run_bringup(ordinal),
        Command::G0Audit { ordinal } => cmd::g0::run_g0_audit(ordinal),
        Command::CalibrateCorpus {
            ordinal,
            cal_secs_per_game,
            ladder_secs_per_game,
            ladder_games_per_pair,
        } => cmd::calibrate::run_calibrate_corpus(
            ordinal,
            cal_secs_per_game,
            ladder_secs_per_game,
            ladder_games_per_pair,
        ),
        Command::TrainCampaign {
            ordinal,
            s0_episodes,
            s0_epochs,
            rl_rounds_per_stage,
            es_perturb,
            eval_matches,
        } => cmd::train_campaign::run_train_campaign(
            ordinal,
            s0_episodes,
            s0_epochs,
            rl_rounds_per_stage,
            es_perturb,
            eval_matches,
        ),
        Command::EvalT3T4 {
            checkpoint,
            ordinal,
            seeds,
        } => cmd::eval_t3_t4::run_eval_t3_t4(&checkpoint, ordinal, seeds),
        Command::GpuS0 {
            ordinal,
            resume,
            n_arenas,
            steps_per_chunk,
            total_chunks,
            updates_per_chunk,
            eval_games,
            eval_secs,
            out_ckpt,
            seed,
            teacher,
            lr_start,
            lr_end,
            minibatch_size,
            dagger_student_prob,
            dagger_start_chunk,
            late_dagger_start_chunk,
            mid_eval_every,
            mid_eval_games,
            mid_eval_secs,
            rolling_every,
            student_prev_action,
        } => cmd::s0::run_gpu_s0_cmd(
            ordinal,
            resume,
            n_arenas,
            steps_per_chunk,
            total_chunks,
            updates_per_chunk,
            eval_games,
            eval_secs,
            out_ckpt,
            seed,
            &cmd::s0::S0XlOptions {
                teacher,
                lr_start,
                lr_end,
                minibatch_size,
                dagger_student_prob,
                dagger_start_chunk,
                late_dagger_start_chunk,
                mid_eval_every,
                mid_eval_games,
                mid_eval_secs,
                rolling_every,
                student_prev_action,
            },
        ),
        Command::GpuTrain {
            ordinal,
            resume,
            stage,
            iterations,
            n_arenas,
            uniform_team_size,
            rollout_steps,
            ppo_epochs,
            minibatch_size,
            lr,
            ent_coef,
            caps_t_coef,
            bc_prior_start,
            ks_teacher_start,
            critic_warmup_iters,
            k_rollout,
            k_train,
            es_every,
            es_perturb,
            dusk_every,
            eval_every,
            eval_games,
            eval_secs,
            train_exploiters,
            pbt_pop,
            out_ckpt,
            seed,
            reward_set,
            kl_lr_max,
            sp_frac,
            config,
        } => {
            let reward_set = thrive_evo::RewardSet::parse(&reward_set).ok_or_else(|| {
                anyhow::anyhow!("--reward-set must be `slater` or `legacy`, got `{reward_set}`")
            })?;
            let mut args = cmd::train::GpuTrainArgs {
                ordinal,
                resume,
                stage_tag: stage,
                iterations,
                n_arenas,
                uniform_team_size,
                rollout_steps,
                ppo_epochs,
                minibatch_size,
                lr,
                ent_coef,
                caps_t_coef,
                bc_prior_start,
                ks_teacher_start,
                critic_warmup_iters,
                k_rollout,
                k_train,
                es_every,
                es_perturb,
                dusk_every,
                eval_every,
                eval_games,
                eval_secs,
                train_exploiters,
                pbt_pop,
                out_ckpt,
                seed,
                reward_set,
                kl_lr_max,
                sp_frac,
            };
            if let Some(path) = config {
                let sub = matches
                    .subcommand_matches("gpu-train")
                    .expect("gpu-train subcommand matches");
                let applied = cmd::train::GpuTrainConfig::load(&path)?.apply(&mut args, |id| {
                    sub.value_source(id) == Some(ValueSource::CommandLine)
                });
                println!(
                    "[gpu-train] config {}: {} value(s) applied {:?}",
                    path.display(),
                    applied.len(),
                    applied
                );
            }
            cmd::train::run_gpu_train_cmd(&args)
        }
        Command::EvalVs {
            ordinal,
            checkpoint,
            opponent,
            opponent_ckpt,
            team_size,
            games,
            secs,
            k_passes,
            stochastic,
            machine,
            seed,
        } => cmd::eval_vs::run_eval_vs_cmd(
            ordinal,
            &checkpoint,
            &opponent,
            &opponent_ckpt,
            team_size,
            games,
            secs,
            k_passes,
            stochastic,
            machine,
            seed,
        ),
        Command::VerifyG1 {
            ordinal,
            checkpoint,
            eval_games,
            eval_secs,
            k_passes,
            seed,
        } => cmd::verify_g1::run_verify_g1_cmd(
            ordinal,
            &checkpoint,
            eval_games,
            eval_secs,
            k_passes,
            seed,
        ),
        Command::Graduate {
            ordinal,
            checkpoint,
            games_per_matchup,
            match_secs,
            k_passes,
            exploiter_iters,
            seed,
        } => cmd::graduate::run_graduate_cmd(
            ordinal,
            &checkpoint,
            games_per_matchup,
            match_secs,
            k_passes,
            exploiter_iters,
            seed,
        ),
        Command::Play {
            ordinal,
            checkpoint,
            mode,
            addr,
            car_index,
            k_passes,
            self_test,
        } => cmd::play::run_play_cmd(
            ordinal,
            &checkpoint,
            &mode,
            &addr,
            car_index,
            k_passes,
            self_test,
        ),
        Command::Ui {
            checkpoint,
            telemetry,
            pin,
        } => cmd::ui::run_ui_cmd(checkpoint, telemetry, pin),
    }
}
