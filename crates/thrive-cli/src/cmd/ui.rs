//! `thrive ui`: live telemetry + checkpoint demo runner for the Rune desktop UI.

use crate::gpu_pipeline::world_to_render_scene;
use anyhow::Result;
use std::fs;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, SystemTime};
use thrive_brain::{
    ACTOR_OUT, BrainInputBatch, D_MODEL, GpuBrain, InferScratch, MergedLoopWeights, PrecisionMode,
    decode_actor_output, load_bf16_checkpoint,
};
use thrive_cuda::CudaEnv;
use thrive_kernels::KernelBank;
use thrive_math::SplitMix64;
use thrive_obs::{ObsContext, build_canonical_observation};
use thrive_sim::EventSimWorld;
use thrive_ui::{BoundedLatestSlot, UiIntentQueue, UiSnapshot, run_desktop_ui};

// =========================================================================
// 5. Live Telemetry + Checkpoint Demo Runner for `thrive ui`
// =========================================================================

pub fn run_ui_cmd(checkpoint: Option<PathBuf>, telemetry_path: PathBuf) -> Result<()> {
    let initial = fs::read(&telemetry_path)
        .ok()
        .and_then(|b| serde_json::from_slice::<UiSnapshot>(&b).ok())
        .unwrap_or_else(UiSnapshot::training);

    let slot = Arc::new(BoundedLatestSlot::with_initial(initial));
    let intents = Arc::new(UiIntentQueue::default());

    let slot_bg = Arc::clone(&slot);
    let tel_path = telemetry_path.clone();
    std::thread::spawn(move || {
        let mut last_mtime: Option<SystemTime> = None;
        let mut sim_world = EventSimWorld::new_standard_match(2);

        let mut live_gpu = checkpoint.and_then(|ckpt| {
            let env = CudaEnv::new_required(0).ok()?;
            let kernels = KernelBank::new(&env).ok()?;
            let mut brain =
                GpuBrain::new_random(&env, &kernels, 0x0123, PrecisionMode::Bf16TensorCore).ok()?;
            let (params, _) = load_bf16_checkpoint(&env, &kernels, &ckpt).ok()?;
            brain.params = params;
            let mut merged = MergedLoopWeights::new(&env).ok()?;
            merged.refresh_from_brain(&env, &kernels, &brain, 2).ok()?;
            let sc = InferScratch::new(&env, 4).ok()?;
            Some((env, kernels, brain, merged, sc, vec![0.0_f32; 4 * D_MODEL]))
        });
        let mut rng = SplitMix64::new(0x0000_0077);
        let mut tick = 0u64;

        loop {
            let mut updated_from_file = false;
            if let Ok(meta) = fs::metadata(&tel_path)
                && let Ok(mt) = meta.modified()
                && last_mtime != Some(mt)
                && let Ok(bytes) = fs::read(&tel_path)
                && let Ok(mut snap) = serde_json::from_slice::<UiSnapshot>(&bytes)
            {
                last_mtime = Some(mt);
                snap.arena.scene = world_to_render_scene(&sim_world);
                slot_bg.publish(snap);
                updated_from_file = true;
            }

            if let Some((ref env, ref kernels, ref brain, ref merged, ref mut sc, ref mut z)) =
                live_gpu
            {
                if tick % 4 == 0 {
                    let obs_v: Vec<_> = (0..4)
                        .map(|i| {
                            build_canonical_observation(
                                &sim_world,
                                (i + 1) as u32,
                                None,
                                &ObsContext::default(),
                            )
                        })
                        .collect();
                    let dts = [1.0 / 30.0_f32; 4];
                    if let Ok(batch) = BrainInputBatch::from_observations(env, &obs_v, z, &dts)
                        && brain
                            .forward_infer_merged(env, kernels, merged, &batch, 2, false, sc)
                            .is_ok()
                        && let Ok(ag) = env.stream.clone_dtoh(&sc.actor_g_out)
                        && let Ok(zn) = env.stream.clone_dtoh(&sc.z_t)
                    {
                        z.copy_from_slice(&zn[..4 * D_MODEL]);
                        let mut ctrls = [thrive_sim::CarControls::default(); 4];
                        for i in 0..4 {
                            let dec = decode_actor_output(
                                &ag[i * ACTOR_OUT..(i + 1) * ACTOR_OUT],
                                obs_v[i].mirror_x,
                                sim_world.cars.get(i),
                                false,
                                &mut rng,
                            );
                            ctrls[i] = dec.intent.to_car_controls();
                        }
                        for _ in 0..4 {
                            sim_world.step_fixed_parity_120hz(&ctrls);
                        }
                    }
                }
                if !updated_from_file && let Some((_, cur)) = slot_bg.latest() {
                    let mut next = (*cur).clone();
                    next.arena.blue_score = sim_world.blue_score;
                    next.arena.orange_score = sim_world.orange_score;
                    next.arena.clock_sec = sim_world.time_remaining as f32;
                    next.arena.scene = world_to_render_scene(&sim_world);
                    slot_bg.publish(next);
                }
            }
            tick = tick.wrapping_add(1);
            std::thread::sleep(Duration::from_millis(33));
        }
    });

    run_desktop_ui(slot, intents)
}
