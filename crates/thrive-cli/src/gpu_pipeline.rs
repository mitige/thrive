//! Shared GPU pipeline helpers for `thrive-cli` subcommands: calibrated corpus boss loading
//! (`KS-6` quarantine intact) and sim-world to render-scene conversion.

use crate::paths::{corpus_root, results_dir};
use anyhow::Result;
use std::collections::HashMap;
use std::fs;
use thrive_corpus::{
    ActionMode, ActivationKind, CorpusModel, REQUV7_APEX_ID, discover_corpus,
    load_requv7_sanitized_apex,
};
use thrive_math::Mat3;
use thrive_render::{BallSnapshot, CarSnapshot, RenderSceneSnapshot, Team as RenderTeam};
use thrive_sim::{EventSimWorld, Team};

/// Load calibrated GPU boss activations saved by `thrive calibrate-corpus` (with verified fallback).
pub fn load_calibrated_activations() -> HashMap<String, ActivationKind> {
    let mut map = HashMap::new();
    // Verified 100-game RTX 3060 calibration fallback table
    map.insert("requv7-apex".to_string(), ActivationKind::LEAKY_DEFAULT);
    map.insert("requiem-v6-kx".to_string(), ActivationKind::LEAKY_DEFAULT);
    map.insert("glaze-2s-147b".to_string(), ActivationKind::ReLU);
    map.insert("mechanoid-latest".to_string(), ActivationKind::LEAKY_DEFAULT);
    map.insert("kairo-pp".to_string(), ActivationKind::LEAKY_DEFAULT);
    map.insert("nyx-399".to_string(), ActivationKind::LEAKY_DEFAULT);
    map.insert("pluto-v1-1s".to_string(), ActivationKind::ReLU);
    map.insert("wolvot-31".to_string(), ActivationKind::ReLU);
    map.insert("nyxcontinuos-test".to_string(), ActivationKind::ReLU);

    let json_path = results_dir().join("boss_activations.json");
    if let Ok(raw) = fs::read_to_string(&json_path)
        && let Ok(parsed) = serde_json::from_str::<HashMap<String, String>>(&raw)
    {
        for (k, v) in parsed {
            let act = if v.contains("leaky") {
                ActivationKind::LEAKY_DEFAULT
            } else {
                ActivationKind::ReLU
            };
            map.insert(k, act);
        }
    }
    map
}

/// Load all calibrated corpus models cleanly (`KS-6` quarantine intact!).
pub fn load_calibrated_corpus_models() -> Result<HashMap<String, (CorpusModel, ActionMode)>> {
    let acts = load_calibrated_activations();
    let croot = corpus_root();
    let disc = discover_corpus(&croot)?;
    let mut out = HashMap::new();

    // #1 Apex Boss via pickle-stripped raw-f32 sanitizer ONLY (KS-6!)
    let apex_act = acts
        .get(REQUV7_APEX_ID)
        .copied()
        .unwrap_or(ActivationKind::LEAKY_DEFAULT);
    if let Ok(apex) = load_requv7_sanitized_apex(&croot, apex_act) {
        out.insert(
            REQUV7_APEX_ID.to_string(),
            (apex, ActionMode::DiscreteArgmax),
        );
    }

    let wanted = [
        "glaze-2s-147b",
        "mechanoid-latest",
        "requiem-v6-kx",
        "nyx-399",
        "kairo-pp",
        "pluto-v1-1s",
        "wolvot-31",
        "nyxcontinuos-test",
    ];
    for id in wanted {
        if let Some(spec) = disc.clean_bots.iter().find(|s| s.id == id) {
            let act = acts
                .get(id)
                .copied()
                .unwrap_or(ActivationKind::LEAKY_DEFAULT);
            if let Ok(model) = spec.load_with_activation(act) {
                let mode = if model.is_continuous() {
                    ActionMode::ContinuousEqualized
                } else {
                    ActionMode::DiscreteArgmax
                };
                out.insert(id.to_string(), (model, mode));
            }
        }
    }
    Ok(out)
}

pub(crate) fn world_to_render_scene(world: &EventSimWorld) -> RenderSceneSnapshot {
    let mut snap = RenderSceneSnapshot::demo_match_scene();
    snap.ball = BallSnapshot {
        pos: world.ball.pos,
        vel: world.ball.vel,
        rot: Mat3::IDENTITY,
        radius: 91.25,
    };
    snap.cars = world
        .cars
        .iter()
        .map(|c| CarSnapshot {
            id: c.id,
            pos: c.pos,
            vel: c.vel,
            rot: c.rot,
            team: if c.team == Team::Blue {
                RenderTeam::Blue
            } else {
                RenderTeam::Orange
            },
            boosting: c.is_boosting,
            boost_amount: c.boost,
            occluded_ghost: false,
        })
        .collect();
    snap
}
