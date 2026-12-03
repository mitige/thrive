//! `thrive bringup`: rounds R00-R02 host CUDA bringup.

use anyhow::Result;
use std::time::Instant;
use thrive_choice::IdentityPrior;
use thrive_cuda::{CudaEnv, ProvenanceLedger, ProvenanceSpan};
use thrive_math::BioPriors;

pub(crate) fn run_bringup(ordinal: usize) -> Result<()> {
    let env = CudaEnv::new_required(ordinal)?;
    let mut span = ProvenanceSpan::start("R00-R02", "host-cuda-bringup", env.nvml.as_ref());
    let info = env.device_info()?;
    let nvml_snap = env
        .nvml
        .as_ref()
        .map(|n| n.check_vram_cap())
        .transpose()?;

    let smoke_src = r#"
extern "C" __global__ void thrive_bringup_vecadd(const float* a, const float* b, float* c, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) c[i] = a[i] + b[i];
}
"#;
    let (_, nvrtc_first) = env.compile_and_load_with_stats("bringup_smoke", smoke_src)?;
    let (_, nvrtc_second) = env.compile_and_load_with_stats("bringup_smoke", smoke_src)?;

    let gpu_t0 = Instant::now();
    let mut bench_rows = Vec::new();
    for &(m, n, k, iters) in &[(2048usize, 2048usize, 2048usize, 40usize), (4096, 2048, 768, 40)] {
        let a = env.alloc_bf16(m * k)?;
        let b = env.alloc_bf16(k * n)?;
        let mut c = env.alloc_bf16(m * n)?;
        for _ in 0..5 {
            env.gemm_bf16(false, false, m, n, k, 1.0, &a, &b, 0.0, &mut c)?;
        }
        env.sync()?;
        let t0 = Instant::now();
        for _ in 0..iters {
            env.gemm_bf16(false, false, m, n, k, 1.0, &a, &b, 0.0, &mut c)?;
        }
        env.sync()?;
        let dt = t0.elapsed().as_secs_f64() / iters as f64;
        let tflops = 2.0 * (m as f64) * (n as f64) * (k as f64) / dt / 1e12;
        bench_rows.push((m, n, k, dt * 1e3, tflops));
        span.sample_vram();
    }
    let gpu_s = gpu_t0.elapsed().as_secs_f64();

    let bio = BioPriors::load_default()?;
    let (id_prior, vk) = IdentityPrior::default_signed_with_seed([0x54u8; 32]);
    id_prior.verify_live(&vk)?;

    let entry = span.finish(
        gpu_s,
        format!(
            "GPU={} SM {}.{} BF16_2048={:.2}TFLOPS NVRTC_hit={:.4}ms id_sha={}",
            info.name,
            info.sm_major,
            info.sm_minor,
            bench_rows[0].4,
            nvrtc_second.elapsed_ms,
            &id_prior.signed.sha256_hex[..16]
        ),
    );
    ProvenanceLedger::new(ProvenanceLedger::default_path()).append(&entry)?;

    println!("=== thrive R00-R02 Bringup ===");
    println!(
        "GPU: {} (SM {}.{}, {} SMs, {:.1} MiB total, {:.1} MiB free, cudnn={})",
        info.name,
        info.sm_major,
        info.sm_minor,
        info.multiprocessor_count,
        info.total_vram_mib,
        info.free_vram_mib,
        info.cudnn_available
    );
    if let Some(s) = &nvml_snap {
        println!(
            "NVML KS-2: used={:.1} MiB / 10752.0 MiB cap, power={:.1} W, temp={} C, util={}%",
            s.used_vram_mib, s.power_watts, s.temp_c, s.gpu_util_pct
        );
    }
    println!(
        "NVRTC SHA-256 cache: first={:.3}ms (hit={}) second={:.4}ms (hit={}) sha={}",
        nvrtc_first.elapsed_ms,
        nvrtc_first.cache_hit,
        nvrtc_second.elapsed_ms,
        nvrtc_second.cache_hit,
        nvrtc_first.sha256_prefix
    );
    for (m, n, k, ms, tf) in &bench_rows {
        println!("cublasGemmEx BF16 [{m}x{n}x{k}]: {ms:.3} ms ({tf:.2} TFLOPS)");
    }
    println!(
        "BioPriors loaded_from_file={}: GRIN2B/2A={:?}, ADORA1<->DRD1={:.3}, CHRNA7/DRD1={:.4}, PRKAA1/GRIN2B={:.4}",
        bio.loaded_from_file,
        bio.stage_plasticity,
        bio.adora1_drd1_antagonism,
        bio.epistemic_prior_w,
        bio.energy_rent_prior_w
    );
    println!(
        "Ed25519 IdentityPrior KS-7 verified: sha256={} pubkey={}",
        &id_prior.signed.sha256_hex[..16],
        &id_prior.signed.pubkey_hex[..16]
    );
    Ok(())
}
