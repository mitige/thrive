//! `thrive eval-t3t4`: standalone live-GPU T4 anti-addiction & T3 Turing audit.

use anyhow::Result;
use std::path::Path;
use thrive_brain::{BrainOptimizer, GpuBrain, PrecisionMode, load_bf16_checkpoint};
use thrive_cuda::CudaEnv;
use thrive_eval::{run_addiction_battery_and_ablations, run_turing_benchmark};
use thrive_evo::eval_brain_vs_supersonic;
use thrive_kernels::KernelBank;

pub(crate) fn run_eval_t3_t4(ckpt_path: &Path, ordinal: usize, seeds: usize) -> Result<()> {
    let env = CudaEnv::new_required(ordinal)?;
    let kernels = KernelBank::new(&env)?;
    let (params, meta) = load_bf16_checkpoint(&env, &kernels, ckpt_path)?;
    let brain = GpuBrain::from_params(&env, params, PrecisionMode::Bf16TensorCore)?;
    // Clone weights before T4 so in-place T4 Dusk consolidation never mutates the weights audited by T3!
    let mut t4_brain = GpuBrain::new_random(&env, &kernels, 0x7400, PrecisionMode::Bf16TensorCore)?;
    t4_brain.params.copy_weights_from(&env, &brain.params)?;
    let mut optim = BrainOptimizer::new(&env, t4_brain.param_count(), 1.5e-4)?;
    let t4 = run_addiction_battery_and_ablations(&env, &kernels, &mut t4_brain, &mut optim, seeds)?;
    let t3 = run_turing_benchmark(&env, &kernels, &brain, 2, 24, 15.0, 0x7042)?;
    let _ = eval_brain_vs_supersonic(&env, &kernels, &brain, 2, 15.0, 2, 42)?;
    println!(
        "=== Eval T3/T4 on {} (stage={}, sha={}) ===",
        ckpt_path.display(),
        meta.stage,
        &meta.weights_sha256[..16]
    );
    println!(
        "T4_PASS={} (RL-P6 relapse={:.1}%, Libet r={:.3}, DoM obs_t={:.3}, KS-5 shuf={:.3})",
        t4.t4_gate_passed,
        t4.rl_p6_relapse_rate * 100.0,
        t4.rl_p7_libet_r,
        t4.rl_p7_dom_obs_t,
        t4.mirror_shuffled_acc
    );
    println!(
        "T3_PASS={} (status={} verified={} elite AUROC={:.3} KS-9={}, machine AUROC={:.3} rejected={})",
        t3.t3_automated_passed,
        t3.human_reference_status,
        t3.has_verified_human_reference,
        t3.elite_discriminator_auroc,
        t3.ks9_elite_passed,
        t3.machine_discriminator_auroc,
        t3.machine_control_rejected
    );
    Ok(())
}
