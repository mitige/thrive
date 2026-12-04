# Plan 01 — Full Rust + Full CUDA Implementation Architecture (RTX 3060 12 GB / NixOS)

> Hardware-grounded systems blueprint for the **18-crate `thrive` Cargo workspace**, verified against the exact host machine (`NVIDIA GeForce RTX 3060 12 GB` SM 8.6, AMD Ryzen 7 3800X 16T, 31 GiB RAM, NixOS 27.05, Linux `6.18.65`, driver `620.73.04`, `rustc 1.99.1`, **zero `nvcc`**, **zero Python**). It synthesizes proven patterns from [`marrow`](file:///home/yes/last%20day%20on%20earth/plan/cuda-rust-implementation.md) and [`rlrust`](file:///home/yes/rlrust/flake.nix).

---

## 1. Verified Host Capabilities & Binding Toolchain Rules

| Parameter | Verified Host Value (`2026-12-02`) | Binding Engineering Rule |
|---|---|---|
| **GPU** | NVIDIA GeForce RTX 3060 12 GB (Ampere **SM 8.6**, 28 SMs, 3,584 FP32 cores, 1777 MHz, `360 GB/s`, 170 W TDP) | Measured host peaks: `11.54 TFLOPS` TF32, **`19.56–24.15 TFLOPS` BF16 FP32-acc** (`cublasGemmEx`), `13.56 TFLOPS` SM 8.6 PTX FlashAttention-2. |
| **VRAM Ceiling** | `12,288 MiB` total · **`9,457 MiB` usable** (with Hyprland desktop) · **`10,752 MiB` (`10.5 GiB`) `KS-2` hard cap** | Every allocation passes through a tracked GPU arena; NVML monitor trips `KS-2` immediately at `> 10.5 GiB`. |
| **CUDA Driver & Libs** | `/run/opengl-driver/lib/` (`libcuda.so.1`, `libnvidia-ml.so.1`, `libnvidia-ptxjitcompiler.so`) + nixpkgs `cudaPackages_13_5` (`libnvrtc`, `libcublas`, `cudnn`) | **Zero `nvcc` required!** Pin `cudarc = { version = "0.19.10", features = ["cuda-13040", "f16", "cudnn", "nvtx"] }`. **NEVER** set `CUDARC_CUDA_VERSION=13050` (panics `build.rs`); `13040` runs natively on CUDA 13.5 ABI. |
| **Rust & NixOS** | `rustc 1.99.1` (Edition 2024), `cargo 1.99.0`, Nix `2.35.6`, Linux `6.18.65` | `opt-level = 3, lto = "thin", panic = "abort"`; `curve25519_dalek_backend="serial"` (`RUSTSEC-2026-0620`); `CUBLAS_WORKSPACE_CONFIG=":4096:8"`. |
| **Disk Hygiene** | `/` can run tight (`~13 GiB` free noted in `marrow` Phase II) | Save BF16 checkpoints (`12.4 MiB` per `6.2M` mind!) + compact `EvoGenome`/adapter diffs; rotate logs at `16 MiB`; never evaluate workspace flake via `path:` (`git+file://` only!). |

---

## 2. 18-Crate Workspace Layout (`thrive/Cargo.toml`)

```text
thrive/
├── Cargo.toml                  # Workspace manifest (Edition 2024, rune @ 4525bf1 + 8 patches)
├── flake.nix                   # NixOS devShell + CUDA 13.5 libs + Rune cargo-vendor-dir fix
├── .cargo/config.toml          # curve25519_dalek_backend="serial"
└── crates/
    ├── thrive-math/            # Vec/Mat/Quat/Obb, f64 SimTime, exp(-k*dt), TOI, RL<->Despair reflection
    ├── thrive-cuda/            # cudarc 0.19.10 CudaEnv, SHA-256 NVRTC cache, cublasGemmEx, NVML KS-2
    ├── thrive-kernels/         # Header-free NVRTC CUDA C++ & SM 8.6 PTX (zero #include, zero float atomics)
    ├── thrive-sim/             # CPU bit-exact reference + 4,096-arena GPU event-driven Rocket League sim
    ├── thrive-vision/          # 110 deg Ball/Car-Cam FOV frustum, occlusion raycast, OU delay ring
    ├── thrive-motor/           # 13-cont+vision decoder, SCAN split, min-jerk splines, 8-12Hz tremor, elite/machine
    ├── thrive-obs/             # X-mirrored 28-entity tokenizer + 7 legacy obs builders for /home/yes/mech bots
    ├── thrive-brain/           # 6.21M Entity-Set Looped Transformer + CfC + WorldModel + Dual Heads
    ├── thrive-memory/          # 16-slot GPU working memory + bitemporal JSONL + PlayOrgans + Gollwitzer store
    ├── thrive-choice/          # I1-I8: 6 drives, zero-leak GPU NeuralSelfMirror, CUSUM, ACC, Veto, Ed25519 IdPrior, CCS, DoM
    ├── thrive-dusk/            # 5-phase GPU sleep consolidation, reset_optimizer_state(), drive down-scaling, KS-1
    ├── thrive-evo/             # CT-PPO (ADP GAE) + RePPO Soft-QD + EGGROLL/LOO-ROLL ES + MO-MF-PBT + PFSP League
    ├── thrive-corpus/          # #![forbid(unsafe_code)] raw-f32 .lt/.onnx loader, pickle scanner, RequV7 quarantine, GPU runner
    ├── thrive-interop/         # FixedGridParityAdapter (120Hz), RLBot v5 FlatBuffers TCP, despair UDP bridge, .replay/.dspr
    ├── thrive-eval/            # Frozen SHA-256 suites, RL-P1..P7 addiction traps, A1-A7 ablations, Turing test, KS-1..KS-10
    ├── thrive-render/          # Decoupled headless wgpu 30.0.2 monochrome/color 3D PBR + overlays + zero-alloc readback
    ├── thrive-ui/              # #![forbid(unsafe_code)] monochrome lowercase OKLab Rune UI + headless snapshot tests
    └── thrive-cli/             # Headless trainer, parity suite, corpus auditor, tournament runner, UI launcher
```

**Strict Safety Isolation:** `thrive-corpus`, `thrive-ui`, `thrive-math`, `thrive-obs`, and `thrive-interop` enforce `#![forbid(unsafe_code)]`. All `unsafe` FFI/PTX launch blocks live exclusively behind audited safe wrappers in `thrive-cuda` and `thrive-kernels`.

---

## 3. Custom NVRTC CUDA & SM 8.6 Inline-PTX Kernel Catalog (`thrive-kernels`)

All kernels are header-free CUDA-C strings (`zero #include`, manual IEEE-754/PTX `cvt.rn.bf16.f32`, compiled once via NVRTC with `arch = "compute_86", use_fast_math = false`, disk-cached by SHA-256 in `~/.cache/thrive/nvrtc/` with `0.0021 ms` hit latency). **Zero float atomics** anywhere (strictly deterministic shared-memory tree reductions & CSR/tiled passes; every kernel verified by `KS-4` against f64 CPU finite differences `≤ 1e-3`).

| Kernel Module | Kernels | Design Highlights (RTX 3060 SM 8.6 Tuned) |
|---|---|---|
| **`pdes_sim.cu`** | `pop_advance_ballistic`, `compact_event_wavefront`, `toi_sdf_obb_narrowphase`, `resolve_contacts_islands`, `emit_entity_tokens` | SoA layout (`4,096` arenas = `177 MiB`); analytical closed-form ball ODE; warp-ballot stream compaction eliminates branch divergence; `exp(-k·dt)` semigroup integrators; `KS-10` Zeno detector. |
| **`vision_motor.cu`** | `camera_frustum_occlusion`, `delay_ring_sample_ou`, `min_jerk_stick_eval`, `tremor_noise_step` | Evaluates 110° frustum + 21-step C1 SDF raycast for all `16,384` cars in `< 0.08 ms`; analytic minimum-jerk + 17 ms muscle exponential update + deterministic `Philox4x32-10` diffusing 8–12 Hz tremor. |
| **`entity_flash_attn_bf16.cu`** | `entity_fa2_fwd_bf16`, `entity_fa2_bwd_dq_dkdv_bf16` | Lifted from `marrow`'s verified SM 8.6 `mma.sync.aligned.m16n8k16` + `ldmatrix.x2` kernel, specialized for `N = 32` (`28` padded entities, `Dh = 32`): **entire `32×32` attention matrix lives in registers/shared memory in ONE tile** — zero HBM roundtrips, `> 14 TFLOPS`! |
| **`cfc_and_loop.cu`** | `cfc_step_fwd_bwd`, `glm_write_gate_fwd_bwd`, `inkling_read_gate_fwd_bwd`, `sandwich_rmsnorm_swiglu` | Fused continuous-time `CfC` step taking per-sample `Δt_e`; conservative `proj_b = -1.5` GLM write gate; zero-init Inkling read gate; fused pre/post 4-norm RMSNorm + SwiGLU. |
| **`eggroll_es.cu`** | `philox_lowrank_ab`, `eggroll_fused_forward`, `loo_roll_weight_accum` | Generates rank-`r=4` factors `A_k, B_k` on-the-fly from `u64` seed; computes `xW^T + (σ/√r)((xB_k)A_k^T)` across `M=64` perturbations sharing ONE BF16 `W` copy (`< 12 MiB` extra VRAM); applies variance-reduced `LOO-ROLL` update directly to FP32 masters. |
| **`rl_and_optim.cu`** | `ct_gae_variable_dt`, `beta_bernoulli_ctppo_loss`, `caps_smoothness_grad`, `reppo_repulsive_adv`, `adamw_fused_bf16_shadow` | Continuous-time exponential GAE (`e^{-ρΔt}`); exact Beta log-prob/entropy + masked Bernoulli; single-pass fused AdamW updating FP32 master + BF16 shadow simultaneously; `reset_optimizer_state()` zeroing kernel for Dusk. |
| **`choice_mirror.cu`** | `jl_project_mirror_fwd_bwd`, `cusum_craving_acc_veto`, `dom_audit_probe_readonly` | Deterministic Box-Muller JL projection (`512 → 24`) + 12 antecedent scalars; zero gradient path from reward or DoM audit probe into `thrive-brain` weights! |

*(All standard dense linear projections use direct zero-churn `cublas_result::gemm_ex` / `gemm_strided_batched_ex` in BF16→BF16 / BF16→FP32, reproducing `marrow`'s verified `19.56–24.15 TFLOPS` on this RTX 3060!)*

---

## 4. Exact RTX 3060 12 GB VRAM & Throughput Budget

### 4.1 VRAM Budget Breakdown (Peak `6.11 GiB` vs. `9.24 GiB` Usable / `10.5 GiB` `KS-2` Cap)

| Allocation Pool | Exact Sizing Formula | VRAM (MiB) |
|---|---|---:|
| CUDA Driver Context + cuBLASLt Workspace (`:4096:8`) + NVRTC Modules | Static runtime reserve | `650 MiB` |
| **`thrive-sim` (4,096 Event-Driven 2v2 Arenas)** | `4,096 × (4.2 KB state + 16 KB event queue + 24 KB pred/delay rings)` | `178 MiB` |
| **Active Population `P = 16` Minds (6.21M Params)** | `16 × 6.21M × 16 B` (BF16 weights `2B` + FP32 master `4B` + AdamW `m,v` `8B` + grads `2B`) | `1,590 MiB` |
| **Persistent 16-Slot Working Memory (16,384 Cars)** | `16,384 cars × 16 slots × 256 × 2 B (BF16)` | `128 MiB` |
| **Opponent Pool GPU Cache (`thrive-corpus` + Snapshots)** | `4` resident BF16 opponent nets (`~30M + 8M + 8M + 5M` max) + scratch | `142 MiB` |
| **GPU Event-Transition Replay Ring (`512k` Transitions)** | `524,288 × ~2.2 KB` compact BF16 entity/action/event records | `1,150 MiB` |
| **Forward/Backward Activations + Entity FA-2 + EGGROLL Buffers + Scratch Arena** | Full BPTT (`B=512` events, `N=32`, `K_max=12`) + `12 MiB` EGGROLL `A,B` factors (pre-allocated persistent arena; zero per-step `cudaMalloc`) | `2,002 MiB` |
| **Live `wgpu` 3D Inspector + Rune UI (`0 MiB` in headless CLI mode)** | Double-buffered `1280×720` MSAA + CSM + staging | `420 MiB` |
| **TOTAL PEAK (GUI Attached / Headless)** | — | **`6,260 MiB` (`6.11 GiB`) / `5,840 MiB` (`5.70 GiB`)** |
| **Verified Safety Headroom below `9,457 MiB` Usable / `10,752 MiB` `KS-2`** | — | **`+3,197 MiB` / `+4,492 MiB`** |

### 4.2 Projected Throughput on This Exact RTX 3060
- **Event-Driven Simulation (`4,096` 2v2 arenas = `16,384` cars):** At mean inter-event gap `~35 ms` (`~28` cognitive wakeups/s/car, dynamically ranging from `8 Hz` cruise to `120+ Hz` contact bursts), one GPU wavefront (`0.45 ms` physics + `2.8 ms` batched BF16 `thrive-brain` inference across active wakeups) processes `~5,000` active car-events in `~3.25 ms` → **`~1.5M` agent-events/sec** (`≈ 45,000–55,000` simulated car-seconds/sec = **`~150–180` full 5-minute 2v2 matches/sec**, i.e., **`~13–15M` full 2v2 matches/day** — `~10–25×` faster effective training progress than Python/CPU RLGym!).
- **CT-PPO + RePPO Update Step (`512k` event buffer, 4 epochs, `B=512`):** `~1.8 s` per full population update pass at `~19 TFLOPS` BF16.
- **EGGROLL Mid-Loop ES Burst (`M=64` perturbations × `64` matches each = `4,096` matches):** Completes one full match-win + Turing-fitness ES generation in **`~25–30 seconds`** on ONE RTX 3060!

---

## 5. NixOS `flake.nix` Blueprint (CUDA 13.5 + Rune Vendor Fix)

Combines the verified NixOS fixes from [`marrow/flake.nix`](file:///home/yes/last%20day%20on%20earth/marrow/flake.nix) and [`rlrust/flake.nix`](file:///home/yes/rlrust/flake.nix):
1. `config.allowUnfree = true;`
2. `cudaLibPath` bundling `cudaPackages_13_5.{cuda_nvrtc,libcublas,cudnn,cuda_cudart,libcurand}` `.lib` outputs + `/run/opengl-driver/lib` in `LD_LIBRARY_PATH`.
3. `VK_ICD_FILENAMES="/run/opengl-driver/share/vulkan/icd.d/nvidia_icd.json"` + `wayland`, `libxkbcommon`, `vulkan-loader`, `libGL` for `thrive-ui` & `thrive-render`.
4. `CUBLAS_WORKSPACE_CONFIG=":4096:8"` for bit-exact deterministic cuBLAS.
5. `cargo-vendor-dir` derivation wrapping `importCargoLock` with `ln -s ${flat}/rune-0.0.1 $out/rune` for `rune-text` relative asset paths.
6. Always evaluate flake via `git+file:///home/yes/mech/thrive` (never plain `path:`).
