//! Adaptive Multi-Layer Prioritized Fictitious Self-Play (`PFSP`) League (`Spec 04 §4.3`)
//! blending: `40%` live population, `25%` historical BF16 snapshots, `25%` clean `/home/yes/mech`
//! bots (`RequV7/POLICY.lt` permanently quarantined via `KS-6`), and `10%` League Exploiters.

use serde::{Deserialize, Serialize};
use thrive_choice::Stage;
use thrive_corpus::{BotTier, CorpusBotSpec};
use thrive_math::SplitMix64;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum OpponentBucket {
    LivePopulation,
    HistoricalSnapshot,
    CorpusBot,
    Exploiter,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LeagueEntry {
    pub id: String,
    pub bucket: OpponentBucket,
    pub tier_rank: u8, // 0=tactical, 1..4=corpus tiers, 5=live/snapshot
    pub wins: u32,
    pub draws: u32,
    pub losses: u32,
    pub elo: f32,
    pub checkpoint_path: Option<String>,
}

impl LeagueEntry {
    pub fn games(&self) -> u32 {
        self.wins + self.draws + self.losses
    }

    /// Mind's win rate AGAINST this opponent (`0.5` unplayed prior).
    pub fn agent_win_rate(&self) -> f32 {
        let g = self.games();
        if g == 0 {
            0.5
        } else {
            (self.wins as f32 + 0.5 * self.draws as f32) / g as f32
        }
    }

    /// PFSP priority weight `p(opp) ∝ (1 - winrate(opp))^2 + 0.05` (focuses compute on tough rivals).
    pub fn pfsp_weight(&self) -> f32 {
        let loss_prob = (1.0 - self.agent_win_rate()).clamp(0.05, 1.0);
        loss_prob * loss_prob + 0.05
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct PfspLeague {
    pub entries: Vec<LeagueEntry>,
}

impl PfspLeague {
    pub fn new() -> Self {
        Self { entries: Vec::new() }
    }

    /// Seed the league with all verified clean `/home/yes/mech` corpus bots + Supersonic tactical anchor.
    pub fn seed_from_corpus(&mut self, clean_bots: &[CorpusBotSpec]) {
        self.entries.push(LeagueEntry {
            id: "supersonic-tactical".into(),
            bucket: OpponentBucket::CorpusBot,
            tier_rank: 0,
            wins: 0,
            draws: 0,
            losses: 0,
            elo: 1000.0,
            checkpoint_path: None,
        });
        for spec in clean_bots {
            let (tier_rank, init_elo) = match spec.tier {
                BotTier::Tier1Early => (1, 1300.0),
                BotTier::Tier2Mid => (2, 1650.0),
                BotTier::Tier3FastRich => (3, 1950.0),
                BotTier::Tier4Apex => (4, 2200.0),
            };
            self.entries.push(LeagueEntry {
                id: spec.id.clone(),
                bucket: OpponentBucket::CorpusBot,
                tier_rank,
                wins: 0,
                draws: 0,
                losses: 0,
                elo: init_elo,
                checkpoint_path: None,
            });
        }
    }

    /// Register pickle-stripped raw-`f32` `RequV7` (`requv7-apex`, `29.94M`, `167-dim` 2v2) as
    /// the `#1` Top Bot / Apex 2v2 Boss (`tier_rank = 5`, `elo = 2450.0`) that must be beaten
    /// to achieve very high 2v2 MMR (`KS-6` raw `.lt` quarantine remains intact; `pickle_executed = false`).
    pub fn register_requv7_apex_boss(&mut self) {
        if !self.entries.iter().any(|e| e.id == thrive_corpus::REQUV7_APEX_ID) {
            self.entries.insert(
                0,
                LeagueEntry {
                    id: thrive_corpus::REQUV7_APEX_ID.into(),
                    bucket: OpponentBucket::CorpusBot,
                    tier_rank: 5,
                    wins: 0,
                    draws: 0,
                    losses: 0,
                    elo: 2450.0,
                    checkpoint_path: None,
                },
            );
        }
    }

    pub fn register_live_population(&mut self, pop_size: usize) {
        for i in 0..pop_size {
            self.entries.push(LeagueEntry {
                id: format!("mind-{i:02}"),
                bucket: OpponentBucket::LivePopulation,
                tier_rank: 5,
                wins: 0,
                draws: 0,
                losses: 0,
                elo: 1200.0,
                checkpoint_path: None,
            });
        }
    }

    pub fn add_historical_snapshot(&mut self, id: impl Into<String>, elo: f32, path: String) {
        self.entries.push(LeagueEntry {
            id: id.into(),
            bucket: OpponentBucket::HistoricalSnapshot,
            tier_rank: 5,
            wins: 0,
            draws: 0,
            losses: 0,
            elo,
            checkpoint_path: Some(path),
        });
    }

    pub fn add_exploiter(&mut self, id: impl Into<String>, elo: f32) {
        self.entries.push(LeagueEntry {
            id: id.into(),
            bucket: OpponentBucket::Exploiter,
            tier_rank: 5,
            wins: 0,
            draws: 0,
            losses: 0,
            elo,
            checkpoint_path: None,
        });
    }

    /// Record match result (from the learning agent's perspective: `+1` win, `0` draw, `-1` loss).
    pub fn record_outcome(&mut self, opp_id: &str, outcome: i32) {
        if let Some(e) = self.entries.iter_mut().find(|x| x.id == opp_id) {
            if outcome > 0 {
                e.wins += 1;
            } else if outcome < 0 {
                e.losses += 1;
            } else {
                e.draws += 1;
            }
        }
    }

    /// Sample an opponent according to stage-appropriate bucket mix & PFSP `(1 - wr)^2` weighting.
    pub fn sample_opponent(&self, stage: Stage, rng: &mut SplitMix64) -> Option<&LeagueEntry> {
        let max_corpus_tier = match stage {
            Stage::Gestation | Stage::Birth => 0,
            Stage::Infancy => 2,
            Stage::Childhood => 3,
            Stage::SchoolAge => 4,
            Stage::Adolescence | Stage::Adulthood => 5, // Unlocks #1 Apex 2v2 Boss (`requv7-apex`)
        };
        let u = rng.next_f32();
        let target_bucket = if stage >= Stage::Adolescence {
            if u < 0.40 {
                OpponentBucket::LivePopulation
            } else if u < 0.65 {
                OpponentBucket::HistoricalSnapshot
            } else if u < 0.90 {
                OpponentBucket::CorpusBot
            } else {
                OpponentBucket::Exploiter
            }
        } else if u < 0.45 {
            OpponentBucket::LivePopulation
        } else if u < 0.70 {
            OpponentBucket::HistoricalSnapshot
        } else {
            OpponentBucket::CorpusBot
        };

        let mut pool: Vec<&LeagueEntry> = self
            .entries
            .iter()
            .filter(|e| {
                e.bucket == target_bucket
                    && (e.bucket != OpponentBucket::CorpusBot || e.tier_rank <= max_corpus_tier)
            })
            .collect();
        if pool.is_empty() {
            pool = self
                .entries
                .iter()
                .filter(|e| e.bucket != OpponentBucket::CorpusBot || e.tier_rank <= max_corpus_tier)
                .collect();
        }
        if pool.is_empty() {
            return None;
        }
        let total_w: f32 = pool.iter().map(|e| e.pfsp_weight()).sum();
        let mut pick = rng.next_f32() * total_w;
        for e in &pool {
            pick -= e.pfsp_weight();
            if pick <= 0.0 {
                return Some(e);
            }
        }
        pool.last().copied()
    }
}
