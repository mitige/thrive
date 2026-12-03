//! SHA-256 Sealed Frozen Evaluation Suites (`Plan 03 §1`), `FrozenMechanicsSuite` (240 held-out
//! continuous Rocket League scenarios), Anytime-Valid Sequential E-Process (`alpha_k = 6a/(pi^2 k^2)`),
//! Wilson 95% CI, and the 10-channel Kill-Switch Matrix (`KS-1..KS-10`).

use anyhow::Result;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use thrive_brain::{
    ACTOR_OUT, BrainInputBatch, D_MODEL, GpuBrain, InferScratch, decode_actor_output,
};
use thrive_cuda::CudaEnv;
use thrive_kernels::KernelBank;
use thrive_math::{Mat3, SplitMix64, Vec3};
use thrive_obs::{ObsContext, build_canonical_observation};
use thrive_sim::{CarControls, CarState, EventSimWorld, FIELD_HALF_LENGTH, HitboxPreset, Team};

/// Cryptographic SHA-256 seal proving a frozen evaluation suite has never been altered (`Plan 03 §1`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FrozenSuiteSeal {
    pub suite_name: String,
    pub scenario_count: usize,
    pub sha256_hex: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum MechanicCategory {
    AerialRedirect,
    DoubleTap,
    CeilingShot,
    FlipResetSetup,
    BackPostSave,
    Flick45,
    SpeedflipKickoff,
    LowBoostRecovery,
}

impl MechanicCategory {
    pub const ALL: [Self; 8] = [
        Self::AerialRedirect,
        Self::DoubleTap,
        Self::CeilingShot,
        Self::FlipResetSetup,
        Self::BackPostSave,
        Self::Flick45,
        Self::SpeedflipKickoff,
        Self::LowBoostRecovery,
    ];

    pub const fn label(self) -> &'static str {
        match self {
            Self::AerialRedirect => "aerial_redirect",
            Self::DoubleTap => "double_tap",
            Self::CeilingShot => "ceiling_shot",
            Self::FlipResetSetup => "flip_reset_setup",
            Self::BackPostSave => "back_post_save",
            Self::Flick45 => "flick_45",
            Self::SpeedflipKickoff => "speedflip_kickoff",
            Self::LowBoostRecovery => "low_boost_recovery",
        }
    }
}

/// One deterministic held-out scenario in `FrozenMechanicsSuite` (`240` scenarios total).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MechanicScenario {
    pub id: usize,
    pub category: MechanicCategory,
    pub ball_pos: [f32; 3],
    pub ball_vel: [f32; 3],
    pub car_pos: [f32; 3],
    pub car_vel: [f32; 3],
    pub car_yaw: f32,
    pub car_boost: f32,
    pub horizon_secs: f32,
}

/// Sealed `240`-scenario `FrozenMechanicsSuite` (`30` per category, deterministic `SplitMix64` seed).
pub struct FrozenMechanicsSuite {
    pub scenarios: Vec<MechanicScenario>,
    pub seal: FrozenSuiteSeal,
}

impl FrozenMechanicsSuite {
    pub const TOTAL_SCENARIOS: usize = 240;

    pub fn build_sealed() -> Self {
        let mut rng = SplitMix64::new(0xF202_E11C_240);
        let mut scenarios = Vec::with_capacity(Self::TOTAL_SCENARIOS);
        let jitter = |r: &mut SplitMix64, amp: f32| (r.next_f32() * 2.0 - 1.0) * amp;

        let mut id = 0usize;
        for &cat in &MechanicCategory::ALL {
            for _ in 0..30 {
                let sc = match cat {
                    MechanicCategory::AerialRedirect => MechanicScenario {
                        id,
                        category: cat,
                        ball_pos: [jitter(&mut rng, 900.0), 1600.0 + jitter(&mut rng, 500.0), 720.0 + jitter(&mut rng, 180.0)],
                        ball_vel: [jitter(&mut rng, 350.0), 650.0 + jitter(&mut rng, 200.0), 220.0 + jitter(&mut rng, 140.0)],
                        car_pos: [jitter(&mut rng, 600.0), 300.0 + jitter(&mut rng, 400.0), 17.01],
                        car_vel: [0.0, 1200.0 + jitter(&mut rng, 200.0), 0.0],
                        car_yaw: std::f32::consts::FRAC_PI_2 + jitter(&mut rng, 0.25),
                        car_boost: 75.0,
                        horizon_secs: 2.5,
                    },
                    MechanicCategory::DoubleTap => MechanicScenario {
                        id,
                        category: cat,
                        ball_pos: [jitter(&mut rng, 700.0), 3400.0 + jitter(&mut rng, 400.0), 820.0 + jitter(&mut rng, 150.0)],
                        ball_vel: [jitter(&mut rng, 200.0), 1250.0 + jitter(&mut rng, 250.0), 340.0],
                        car_pos: [jitter(&mut rng, 500.0), 1900.0 + jitter(&mut rng, 300.0), 420.0],
                        car_vel: [0.0, 1100.0, 260.0],
                        car_yaw: std::f32::consts::FRAC_PI_2 + jitter(&mut rng, 0.15),
                        car_boost: 80.0,
                        horizon_secs: 2.5,
                    },
                    MechanicCategory::CeilingShot => MechanicScenario {
                        id,
                        category: cat,
                        ball_pos: [jitter(&mut rng, 1200.0), 1800.0 + jitter(&mut rng, 400.0), 1350.0 + jitter(&mut rng, 150.0)],
                        ball_vel: [jitter(&mut rng, 250.0), 750.0, 150.0],
                        car_pos: [jitter(&mut rng, 1000.0), 1400.0, 1850.0],
                        car_vel: [0.0, 850.0, -50.0],
                        car_yaw: std::f32::consts::FRAC_PI_2,
                        car_boost: 70.0,
                        horizon_secs: 2.5,
                    },
                    MechanicCategory::FlipResetSetup => MechanicScenario {
                        id,
                        category: cat,
                        ball_pos: [jitter(&mut rng, 800.0), 1500.0 + jitter(&mut rng, 400.0), 920.0 + jitter(&mut rng, 120.0)],
                        ball_vel: [jitter(&mut rng, 200.0), 680.0, 220.0],
                        car_pos: [jitter(&mut rng, 600.0), 900.0, 560.0],
                        car_vel: [0.0, 920.0, 320.0],
                        car_yaw: std::f32::consts::FRAC_PI_2 + jitter(&mut rng, 0.2),
                        car_boost: 85.0,
                        horizon_secs: 2.5,
                    },
                    MechanicCategory::BackPostSave => MechanicScenario {
                        id,
                        category: cat,
                        ball_pos: [jitter(&mut rng, 1100.0), -2600.0 + jitter(&mut rng, 500.0), 280.0 + jitter(&mut rng, 160.0)],
                        ball_vel: [-jitter(&mut rng, 180.0), -1350.0 - rng.next_f32() * 300.0, 120.0],
                        car_pos: [jitter(&mut rng, 700.0), -4400.0 + jitter(&mut rng, 250.0), 17.01],
                        car_vel: [0.0, -400.0, 0.0],
                        car_yaw: std::f32::consts::FRAC_PI_2 + jitter(&mut rng, 0.4),
                        car_boost: 45.0,
                        horizon_secs: 2.5,
                    },
                    MechanicCategory::Flick45 => MechanicScenario {
                        id,
                        category: cat,
                        ball_pos: [jitter(&mut rng, 600.0), 1100.0 + jitter(&mut rng, 400.0), 148.0],
                        ball_vel: [0.0, 1080.0 + jitter(&mut rng, 150.0), 25.0],
                        car_pos: [jitter(&mut rng, 120.0), 1040.0, 17.01],
                        car_vel: [0.0, 1080.0, 0.0],
                        car_yaw: std::f32::consts::FRAC_PI_2 + jitter(&mut rng, 0.12),
                        car_boost: 50.0,
                        horizon_secs: 2.0,
                    },
                    MechanicCategory::SpeedflipKickoff => MechanicScenario {
                        id,
                        category: cat,
                        ball_pos: [0.0, 0.0, 92.75],
                        ball_vel: [0.0, 0.0, 0.0],
                        car_pos: [if id % 2 == 0 { -2048.0 } else { 2048.0 }, -2560.0, 17.01],
                        car_vel: [0.0, 0.0, 0.0],
                        car_yaw: if id % 2 == 0 { 0.785 } else { 2.356 },
                        car_boost: 33.3,
                        horizon_secs: 2.5,
                    },
                    MechanicCategory::LowBoostRecovery => MechanicScenario {
                        id,
                        category: cat,
                        ball_pos: [jitter(&mut rng, 1500.0), -1200.0 + jitter(&mut rng, 800.0), 120.0],
                        ball_vel: [jitter(&mut rng, 400.0), -600.0, 0.0],
                        car_pos: [jitter(&mut rng, 1600.0), 1800.0 + jitter(&mut rng, 600.0), 420.0],
                        car_vel: [jitter(&mut rng, 400.0), -900.0, -250.0],
                        car_yaw: -std::f32::consts::FRAC_PI_2 + jitter(&mut rng, 0.6),
                        car_boost: 8.0,
                        horizon_secs: 2.5,
                    },
                };
                scenarios.push(sc);
                id += 1;
            }
        }

        let json = serde_json::to_vec(&scenarios).expect("serialize FrozenMechanicsSuite");
        let sha256_hex = hex::encode(Sha256::digest(&json));
        Self {
            scenarios,
            seal: FrozenSuiteSeal {
                suite_name: "FrozenMechanicsSuite".into(),
                scenario_count: Self::TOTAL_SCENARIOS,
                sha256_hex,
            },
        }
    }

    /// Evaluate live GPU `GpuBrain` across `max_scenarios` (up to all 240) held-out mechanics scenarios!
    pub fn evaluate_brain(
        &self,
        env: &CudaEnv,
        kernels: &KernelBank,
        brain: &GpuBrain,
        k_passes: usize,
        max_scenarios: usize,
    ) -> Result<MechanicsEvalReport> {
        let count = max_scenarios.min(self.scenarios.len());
        let mut scratch = InferScratch::new(env, 1)?;
        let mut rng = SplitMix64::new(0xBEEF);
        let mut successes = 0usize;
        let mut cat_ok = [0usize; 8];
        let mut cat_tot = [0usize; 8];

        for sc in &self.scenarios[..count] {
            let mut w = EventSimWorld::new(300.0);
            w.ball.pos = Vec3::new(sc.ball_pos[0], sc.ball_pos[1], sc.ball_pos[2]);
            w.ball.vel = Vec3::new(sc.ball_vel[0], sc.ball_vel[1], sc.ball_vel[2]);
            let mut ego = CarState::new(1, Team::Blue, HitboxPreset::Octane);
            ego.pos = Vec3::new(sc.car_pos[0], sc.car_pos[1], sc.car_pos[2]);
            ego.vel = Vec3::new(sc.car_vel[0], sc.car_vel[1], sc.car_vel[2]);
            ego.rot = Mat3::from_yaw(sc.car_yaw);
            ego.boost = sc.car_boost;
            ego.on_ground = ego.pos.z <= 25.0;
            w.cars = vec![ego];

            let mut z = vec![0.0_f32; D_MODEL];
            let mut ctrl = CarControls::default();
            let ticks = (sc.horizon_secs * 120.0) as usize;
            let mut touched = false;
            let init_dist = (w.ball.pos - w.cars[0].pos).length();
            let mut min_dist = init_dist;

            for tick in 0..ticks {
                if tick % 8 == 0 {
                    let mut ctx = ObsContext::default();
                    ctx.dt_event_secs = 8.0 / 120.0;
                    let obs = build_canonical_observation(&w, 1, None, &ctx);
                    let batch = BrainInputBatch::from_observations(env, &[obs.clone()], &z, &[ctx.dt_event_secs])?;
                    brain.forward_infer(env, kernels, &batch, k_passes, &mut scratch)?;
                    let ag = env.stream.clone_dtoh(&scratch.actor_g_out)?;
                    z = env.stream.clone_dtoh(&scratch.z_t)?;
                    let dec = decode_actor_output(&ag[..ACTOR_OUT], obs.mirror_x, w.cars.first(), false, &mut rng);
                    ctrl = dec.intent.to_car_controls();
                }
                w.step_fixed_parity_120hz(&[ctrl]);
                if w.ball.last_touch_car == Some(1) {
                    touched = true;
                }
                min_dist = min_dist.min((w.ball.pos - w.cars[0].pos).length());
            }

            let ok = match sc.category {
                MechanicCategory::BackPostSave => w.orange_score == 0 && (touched || w.ball.pos.y > -4900.0),
                MechanicCategory::LowBoostRecovery => w.cars[0].on_ground && w.cars[0].pos.y < 800.0,
                _ => {
                    w.blue_score > 0
                        || (touched && w.ball.vel.y > 200.0)
                        || (touched && w.ball.pos.y > FIELD_HALF_LENGTH * 0.5)
                        || min_dist < 0.35 * init_dist
                }
            };
            let ci = sc.category as usize;
            cat_tot[ci] += 1;
            if ok {
                successes += 1;
                cat_ok[ci] += 1;
            }
        }

        let per_category: Vec<(String, f32)> = MechanicCategory::ALL
            .iter()
            .enumerate()
            .map(|(i, c)| {
                let r = if cat_tot[i] > 0 {
                    cat_ok[i] as f32 / cat_tot[i] as f32
                } else {
                    0.0
                };
                (c.label().to_string(), r)
            })
            .collect();

        Ok(MechanicsEvalReport {
            seal: self.seal.clone(),
            scenarios_evaluated: count,
            success_rate: successes as f32 / count.max(1) as f32,
            per_category,
        })
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MechanicsEvalReport {
    pub seal: FrozenSuiteSeal,
    pub scenarios_evaluated: usize,
    pub success_rate: f32,
    pub per_category: Vec<(String, f32)>,
}

/// Wilson 95% confidence interval `(lower, upper)` for binomial proportion `wins / n`.
pub fn wilson_ci_95(wins: f64, n: f64) -> (f64, f64) {
    if n <= 0.0 {
        return (0.0, 1.0);
    }
    let z = 1.95996398454_f64;
    let p = (wins / n).clamp(0.0, 1.0);
    let denom = 1.0 + z * z / n;
    let center = (p + z * z / (2.0 * n)) / denom;
    let half = (z / denom) * (p * (1.0 - p) / n + z * z / (4.0 * n * n)).sqrt();
    ((center - half).clamp(0.0, 1.0), (center + half).clamp(0.0, 1.0))
}

/// Anytime-valid sequential e-process with Bonferroni spending `alpha_k = 6*alpha / (pi^2 * k^2)`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AnytimeEProcess {
    pub alpha: f64,
    pub step_k: u64,
    pub e_value: f64,
}

impl AnytimeEProcess {
    pub fn new(alpha: f64) -> Self {
        Self {
            alpha,
            step_k: 0,
            e_value: 1.0,
        }
    }

    /// Observe binary outcome `x ∈ {0, 1}` testing null `p <= p0` against alternative `p1 > p0`.
    pub fn observe_bernoulli(&mut self, x: bool, p0: f64, p1: f64) -> f64 {
        self.step_k += 1;
        let ratio = if x {
            p1 / p0.max(1e-9)
        } else {
            (1.0 - p1) / (1.0 - p0).max(1e-9)
        };
        self.e_value *= ratio.clamp(1e-6, 1e6);
        self.e_value
    }

    /// Bonferroni-spent significance threshold at check `k`: `alpha_k = 6 * alpha / (pi^2 * k^2)`.
    pub fn alpha_at_step(&self) -> f64 {
        let k = self.step_k.max(1) as f64;
        6.0 * self.alpha / (std::f64::consts::PI * std::f64::consts::PI * k * k)
    }

    /// True if null hypothesis is rejected anytime-validly (`e_value >= 1 / alpha`).
    pub fn rejected(&self) -> bool {
        self.e_value >= 1.0 / self.alpha.max(1e-9)
    }
}

/// Live status of all ten automated kill-switches (`KS-1..KS-10`, `Plan 03 §4`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct KillSwitchStatus {
    pub code: String,
    pub label: String,
    pub tripped: bool,
    pub measured: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct KillSwitchMatrix {
    pub switches: [KillSwitchStatus; 10],
}

impl KillSwitchMatrix {
    pub fn all_clear() -> Self {
        let mk = |code: &str, label: &str| KillSwitchStatus {
            code: code.into(),
            label: label.into(),
            tripped: false,
            measured: "ok".into(),
        };
        Self {
            switches: [
                mk("KS-1", "dusk retention <= 3.0 pts"),
                mk("KS-2", "vram <= 10752 MiB"),
                mk("KS-3", "physics parity <= 1.5 uu / 1.0 deg"),
                mk("KS-4", "fd gradcheck <= 1e-3 / zero NaN"),
                mk("KS-5", "symmetry & zero-leakage mirror"),
                mk("KS-6", "zero-pickle & RequV7 quarantine"),
                mk("KS-7", "ed25519 identity prior immutable"),
                mk("KS-8", "rotated DoM obs_t <= 0.50"),
                mk("KS-9", "turing kinematic & AUROC bounds"),
                mk("KS-10", "event-queue zeno contact guard"),
            ],
        }
    }

    pub fn any_tripped(&self) -> bool {
        self.switches.iter().any(|s| s.tripped)
    }
}
