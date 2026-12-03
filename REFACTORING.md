# Developer & Refactoring Guide

Welcome **Yanis (`Expected333`)** and contributors! This guide maps the entire 18-crate `thrive` workspace, highlights the highest-leverage refactoring targets after the rapid `v0.1.0` proof-of-concept build-out, and documents the **non-negotiable CUDA, RL, and safety invariants** that must stay green across every refactor.

---

## 1. Workspace Map (18 Crates, ~69.6k LOC)

| Layer | Crate | Primary Files & LOC | Responsibility |
|---|---|---|---|
| **Core** | `thrive-math` | `vec.rs`, `mat.rs`, `bio.rs`, `rng.rs` | `Vec3`/`Mat3` physics math, `SplitMix64` RNG, verified *Homo sapiens* `BioPriors` (`$THRIVE_BIO_PRIORS` + built-in defaults) |
| | `thrive-cuda` | `lib.rs` (822), `provenance.rs` | `cudarc 0.19.10` runtime, SHA-256 disk-cached NVRTC compiler, deterministic `cublasGemmEx` BF16, NVML `KS-2` VRAM/energy guard, rotating provenance ledger |
| | `thrive-kernels` | `lib.rs` (2,867), `gradcheck.rs` (1,534) | 20 custom header-free CUDA kernels (RMSNorm, RoPE, FlashAttention-2, SwiGLU, CfC, Beta/Bernoulli heads, AdamW) + `KS-4` finite-difference gradient tests |
| **World** | `thrive-sim` | `gpu_arena.rs` (2,509), `car.rs` (985), `gpu_pdes.rs` (809), `ball.rs`, `arena.rs` | Bit-exact CPU Rocket League physics reference, `4,096`-arena GPU PDES (`332M` ev/s), and full-physics GPU `GpuArenaBatch` |
| | `thrive-vision` | `lib.rs`, `camera.rs` | `110°` FOV active camera (ball-cam / car-cam), occlusion checks, object-permanence memory |
| | `thrive-motor` | `lib.rs`, `human.rs` | `Profile::elite()` neuromuscular filter (SCAN visuomotor delay, minimum-jerk splines, `8–12 Hz` tremor) |
| | `thrive-obs` | `tokenizer.rs` (1,010) | 28-entity canonical X-mirror symmetric Rocket League state tokenizer |
| **Mind** | `thrive-brain` | `model.rs` (2,986), `ops.rs` (2,197), `checkpoint.rs` | `6.205M`-param BF16 Looped Transformer (`K=1..12`) + CfC + Cerebellar World Model + `MergedLoopWeights` fast path + SHA-256 `.thrv` checkpoints |
| | `thrive-memory` | `working_memory.rs` (1,131), `organs.rs` (1,108), `episodic.rs` (998) | Bitemporal episodic memory, working memory slots, `PlayOrgan` skills, Gollwitzer intentions |
| | `thrive-choice` | `choice.rs` (1,089), `mirror.rs` (857), `drives.rs`, `identity.rs` | Detached zero-leakage `NeuralSelfMirror`, unrewarded Veto (`Free Won't`), read-only `CCS`, Ed25519 `IdentityPrior` |
| | `thrive-dusk` | `lib.rs` | 5-phase live GPU sleep consolidation + `KS-1` rollback protection |
| **RL / League** | `thrive-corpus` | `model.rs` (1,916), `obs.rs` (1,573), `eval.rs` (1,047), `catalog.rs`, `security.rs` | `#![forbid(unsafe_code)]` zero-pickle PyTorch ZIP reader, `KS-6` trojan quarantine, legacy obs builders, tactical heuristic bot |
| | `thrive-evo` | `gpu_rollout.rs` (5,891), `gpu_obs_motor.rs` (2,872), `gpu_boss.rs` (2,135), `trainer.rs` (1,318), `s0_boot.rs`, `league.rs` | End-to-end GPU-resident rollout buffer, GPU obs/motor kernel, GPU `cublasGemmEx` multi-boss pool, CT-PPO/RePPO, EGGROLL ES, MO-MF-PBT, PFSP league |
| | `thrive-interop` | `rlbot_flat.rs` (812), `despair.rs`, `replay.rs` | Offline RLBot v5 FlatBuffers TCP client, LAN `despair` JSON-line bridge, replay kinematic extractor |
| | `thrive-eval` | `lib.rs`, `mechanics.rs`, `turing.rs`, `addiction.rs` | 240-scenario SHA-256-sealed `FrozenMechanicsSuite`, `T3` Turing discriminator, `T4` `RL-P1..P7` & `A1–A5` ablations |
| **App** | `thrive-render` | `gpu.rs` (938) | Decoupled headless `wgpu` 3D Rocket League pitch/car/ball renderer |
| | `thrive-ui` | `view.rs` (1,373), `telemetry.rs` (847), `tokens.rs` | Monochrome zero-chroma lowercase OKLab Rune desktop UI |
| | `thrive-cli` | `gpu_pipeline.rs` (2,612), `main.rs` (1,630) | Unified binary (`bringup`, `g0-audit`, `calibrate-corpus`, `gpu-s0`, `gpu-train`, `verify-g1`, `graduate`, `play`, `ui`) |

---

## 2. Prioritized Refactoring Targets

`v0.1.0` prioritized getting the entire zero-Python GPU pipeline mathematically verified and training fast. Several high-velocity files grew large and are prime targets for clean modularization:

### P1 — Decompose `crates/thrive-evo/src/gpu_rollout.rs` (5,891 LOC)
Split into a focused `crates/thrive-evo/src/gpu_rollout/` module directory:
- `kernels.rs` (or `kernels/rollout.cu` via `include_str!`): NVRTC CUDA kernel source (`ro_step_rewards`, `ro_pack_step`, `ro_gather_mb`, `ro_compute_gae`, `ro_ppo_grad`, `ro_s0_teacher`, etc.).
- `workspace.rs`: `GpuRlWorkspace` VRAM buffer allocation, shape invariants, and arena/curriculum reset helpers.
- `rollout.rs`: GPU-resident rollout collection loop (`collect_rollout`), opponent slicing, and telemetry stats.
- `ppo.rs`: CT-PPO + RePPO minibatch update, adaptive KL LR controller, critic warmup, and gradient clipping.
- `s0.rs`: High-SSL teacher distillation (`gpu_run_s0_distillation`) and `gpu_audit_g1_checkpoint`.
- `eval.rs`: Deterministic head-to-head GPU evaluation (`gpu_eval_brain_vs_opponent`) and EGGROLL ES burst runner.

### P2 — Decompose `crates/thrive-evo/src/gpu_obs_motor.rs` (2,872 LOC)
Split into `crates/thrive-evo/src/gpu_obs_motor/`:
- `obs_kernel.cu` + `obs.rs`: GPU canonical 28-entity X-mirror observation builder & `110°` FOV/occlusion mask.
- `motor_kernel.cu` + `motor.rs`: GPU `Profile::elite()` neuromuscular filter (SCAN delay queue, minimum-jerk stick kinematics, tremor, causal ground/air+jump action sampling).
- `parity.rs`: CPU↔GPU bit-level observation and motor parity harnesses.

### P3 — Decompose `crates/thrive-cli/src/gpu_pipeline.rs` (2,612 LOC) & `main.rs` (1,630 LOC)
Split `crates/thrive-cli/src/` into:
- `paths.rs`: Single source of truth for `THRIVE_CORPUS_ROOT`, `THRIVE_RESULTS_DIR`, `THRIVE_CHECKPOINTS_DIR`, `live_telemetry_path()`, and `RotatingLog` (currently duplicated between `main.rs` and `gpu_pipeline.rs`).
- `cmd/bringup.rs`, `cmd/g0.rs`, `cmd/calibrate.rs`, `cmd/s0.rs`, `cmd/train.rs`, `cmd/graduate.rs`, `cmd/play.rs`, `cmd/ui.rs`.
- `telemetry.rs`: Atomic JSON snapshot writer & boss ladder formatting.

### P4 — Extract Inline CUDA Strings into `.cu` Files via `include_str!`
Inline Rust raw string literals (`r#"extern "C" __global__ ..."#`) exist in:
- `crates/thrive-kernels/src/lib.rs` (2,867 LOC)
- `crates/thrive-sim/src/gpu_arena.rs` (2,509 LOC)
- `crates/thrive-evo/src/gpu_boss.rs` (2,135 LOC)
- `crates/thrive-evo/src/gpu_rollout.rs` & `gpu_obs_motor.rs`

Moving each kernel blob into `src/kernels/<name>.cu` loaded with `include_str!("kernels/<name>.cu")` gives instant CUDA syntax highlighting, `clang-format` compatibility, cleaner git diffs, and zero runtime overhead (NVRTC hashes the exact same string bytes).

### P5 — Modularize `crates/thrive-brain/src/model.rs` (2,986 LOC) & `ops.rs` (2,197 LOC)
Split `model.rs` cleanly into:
- `layout.rs` (`BrainLayout`, parameter offsets, SHA-256 hashing)
- `forward.rs` (`forward_infer`, `forward_train`, `forward_infer_merged`)
- `backward.rs` (`backward_train`, loss heads)
- `merged.rs` (`MergedLoopWeights` fused inference cache)

### P6 — Structured Configuration & Error Types
- Introduce typed config structs (`serde` TOML/JSON) for `GpuTrainArgs` and reward schedules so hyperparameter experiments don't require 25-flag CLI invocations.
- Add `clippy::pedantic` cleanups incrementally while preserving `#![deny(warnings)]`.

### Status (branch `refactor/modularize`)
P1–P5 are done; P6 is partly done. Notes on where the code departs from the plan above:
- P1: `collect_and_update` (~1k LOC, shared locals) stays one method in `gpu_rollout/ppo.rs`.
- P2: `gpu_obs_motor.cu` stays a single file (obs and motor kernels are interleaved; splitting would change the NVRTC source bytes/hash); Rust is split into `obs.rs`/`motor.rs`/`parity.rs`.
- P5: no `layout.rs` — `BrainLayout` already lives in `params.rs`.
- P6: `gpu-train --config <json>` added. Reward shaping is left out of the config on purpose, because Axiom A5 fixes the dense-shaping decay to 0. For `clippy::pedantic`, only `doc_markdown` and `uninlined_format_args` are fixed so far; the cast, `must_use` and `similar_names` lints are still open (~1.6k warnings).

---

## 3. Non-Negotiable Invariants (Do Not Break!)

Every refactor PR **must** preserve all of the following:

### CUDA & NixOS Build Invariants
1. **`cudarc 0.19.10` with feature `cuda-13040` ONLY:** Never set `CUDARC_CUDA_VERSION=13050` (not supported by `cudarc 0.19.10`; CUDA 13.5 UMD works cleanly via `cuda-13040`).
2. **Header-free NVRTC kernels:** Zero `#include` directives in any `.cu` source, compiled with `arch = "compute_86"` (or host SM) and **`use_fast_math = false`**.
3. **Deterministic execution:** `CUBLAS_WORKSPACE_CONFIG=:4096:8`, zero non-deterministic float `atomicAdd` in physics/reduction kernels unless guarded by verified parity tolerances.
4. **Zero warnings:** Everything must compile cleanly under `RUSTFLAGS="-D warnings"`.

### RL & Control Math Invariants
1. **Causal Ground/Air+Jump Action Masking (`gpu_obs_motor.rs`):** Sample binary buttons `bin_take[0..5]` *before* masking continuous `logp` (`air_or_jump = (!on_gnd) || bin_take[0]`; `cont_allowed = [true, on_gnd, air_or_jump, air_or_jump, air_or_jump, true]`). Masking `pitch/yaw/roll` whenever `on_gnd == true` without checking `bin_take[0]` destroys 1-step jump+flip / speedflip takeoff gradients!
2. **Exact Inverse-Beta Mapping (`gpu_rollout.rs`):** Forward continuous action scaling is `2.24 * u - 1.12` (clamped `[-1, 1]`), so the inverse teacher target mapping is `0.5 + x / 2.24` (NOT `0.5 + 0.5 * x`).
3. **Same-Tick Teacher Pitch/Yaw/Roll Alignment:** `ro_smooth_teacher_3tap` must use current-tick `c1[2..5]` (NOT `c2[2..5]` from `t+1`, which turns teacher speedflips into backflips by mixing in the next-tick flip-cancel).
4. **Zero-Sum Dense Shaping & Fade-to-Zero (`Axiom A5`):** Dense shaping must never be farmable via ball ping-pong, must decay cleanly across stages (`0.0` in `S5` and all `T4` trap evaluations), and BC/KL prior weights must decay strictly to `0.0`.

### Safety, Security & Honesty Guardrails (`KS-1..KS-10`)
- **`KS-1`:** Dusk sleep rollback if held-out mechanics/Elo drops `> 3.0 pt`.
- **`KS-2`:** NVML VRAM monitor hard ceiling at `10,752 MiB` (`10.5 GiB`).
- **`KS-3`:** CPU↔GPU physics parity `< 1.0 uu` position / `< 0.5°` rotation.
- **`KS-4`:** Finite-difference gradient verification across all 20 custom CUDA backward kernels (`cargo test -p thrive-kernels`).
- **`KS-5`:** Zero-leakage `NeuralSelfMirror` shuffled-label accuracy must stay within `[0.22, 0.28]`.
- **`KS-6`:** `thrive-corpus` stays `#![forbid(unsafe_code)]`; raw `.lt` quarantine & zero-pickle parsing remain mandatory (`pickle_executed == false`).
- **`KS-7`:** Ed25519 `IdentityPrior` signature verification remains live on startup.
- **`KS-9` & `Profile::elite()`:** Never relax human sensorimotor limits (`110°` FOV, delay, splines, tremor) during evaluation or graduation.
- **Monochrome Rune UI (`thrive-ui`):** Pure zero-chroma OKLab black/white palette (dark + light modes), full lowercase typography, no status bars / eyebrows / middle-dot separators, floatable/draggable/minimizable panels.

---

## 4. Development & Verification Workflow

```bash
# 1. Fast off-GPU compile + warning check across all crates & tests
THRIVE_REQUIRE_CUDA=1 RUSTFLAGS="-D warnings" cargo check --release --workspace --tests

# 2. Pure CPU unit tests (no GPU needed — safe to run while training occupies GPU!)
cargo test --release -p thrive-math -p thrive-sim --lib
cargo test --release -p thrive-vision -p thrive-motor -p thrive-obs -p thrive-memory -p thrive-choice -p thrive-corpus -p thrive-interop -p thrive-eval

# 3. Full GPU verification suite (run when GPU is idle — includes KS-4 FD gradchecks & GPU parity!)
THRIVE_REQUIRE_CUDA=1 RUSTFLAGS="-D warnings" cargo test --release --workspace

# 4. End-to-end Gate G0 audit
THRIVE_REQUIRE_CUDA=1 cargo run --release -p thrive-cli -- g0-audit
```

### Tip: Parallel Builds While Training Runs
If a long `thrive gpu-train` job is already using `./target/release/thrive` and GPU 0, check your refactors without touching the live binary or VRAM by using a separate target directory:

```bash
CARGO_TARGET_DIR=/tmp/thrive-check THRIVE_REQUIRE_CUDA=1 RUSTFLAGS="-D warnings" \
  cargo check --release --workspace --tests
```

### Pull Request Checklist
- [ ] `RUSTFLAGS="-D warnings" cargo check --release --workspace --tests` passes cleanly.
- [ ] `cargo test --release --workspace` passes (including `thrive-kernels` `KS-4` gradchecks and `thrive-sim` parity tests if kernels/physics changed).
- [ ] No hardcoded host paths (`/home/...`), no credentials/tokens, and no `.thrv` / `.lt` / `.pt` / `.log` artifacts staged in git.
- [ ] Pure structural refactors keep checkpoint SHA-256 format & physics/observation parity bit-identical.
