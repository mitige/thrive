# Plan 04 — Execution Roadmap (`R00–R40`), Anti-Shortcut Discipline, Risk Register, & Ethics

> Concrete round-by-round engineering execution plan from empty workspace to `G6`, grounded in the **CPU-serial-reference-first** discipline of `tesseract-ai`, the brutal anti-shortcut lessons of [`last day on earth/next-steps.md`](file:///home/yes/last%20day%20on%20earth/next-steps.md), and the fail-closed security boundaries of [`rlrust/docs/COMPATIBILITY_BOUNDARIES.md`](file:///home/yes/rlrust/docs/COMPATIBILITY_BOUNDARIES.md).

---

## 1. Round-by-Round Execution Plan (`R00–R40`)

Every round must pass `cargo test --workspace` with zero warnings, zero `clippy` violations, and deterministic SHA-256 artifact logging before advancing.

| Rounds | Phase | Concrete Deliverables & Exit Verification | Gate |
|---|---|---|---|
| **`R00–R02`** | **Host & CUDA Bring-Up** | Create 18-crate workspace + NixOS `flake.nix` (`cuda-13040` + Rune `cargo-vendor-dir` fix + `curve25519` serial backend); verify `cublasGemmEx` (`≥ 19 TFLOPS` BF16), SHA-256 NVRTC cache, NVML `KS-2` monitor, and Ed25519 signing of `IdentityPrior`. | — |
| **`R03–R06`** | **Event-Driven Physics (`thrive-sim`)** | Build bit-exact serial CPU reference of continuous-time `thrive-sim` lifted from `despair-physics`; verify `FixedGridParityAdapter` `< 1.0 uu / 0.5°` vs `despair-physics` (`KS-3`); port to 4,096-arena GPU PDES CUDA kernels; verify `≥ 1.2M` agent-events/s & `KS-10` Zeno guard. | **`G0` (`T1`)** |
| **`R07–R09`** | **Safe Corpus Runner & Sober UI** | Build `#![forbid(unsafe_code)]` `thrive-corpus` loading all 24 clean `/home/yes/mech` bots + quarantining `RequV7/POLICY.lt` (`KS-6`); run 100-game `ReLU` vs `LeakyReLU(0.01)` calibration & 200-game baseline Elo ladder; build `thrive-ui` (`rune @ 4525bf1`) + headless `wgpu` 3D inspector passing 100% zero-chroma, lowercase, zero-middle-dot, and `Super+Alt+Arrow` workspace tests. | **`G0`** |
| **`R10–R13`** | **Vision, Motor, & Brain Kernels** | Build `thrive-vision` (110° FOV + occlusion + OU delay ring), `thrive-motor` (`Profile::elite()` & `Profile::machine()` kinematic unit tests), `thrive-obs` (28-entity X-mirrored tokenizer passing `KS-5`), and `thrive-brain` (`6.21M` Entity-Looped + CfC + SM 8.6 PTX Entity FlashAttention-2 + full BPTT); pass 100% f64 FD gradchecks (`KS-4`). | **`G0`** |
| **`R14–R16`** | **`S0` Offline Boot & Mirror Check** | Harvest `20M` smooth continuous transitions from Tier 3–4 `/home/yes/mech` bots + human SSL `.replay` vault; pretrain `thrive-brain`, Cerebellar World Model, and zero-leakage GPU `NeuralSelfMirror`; verify shuffled-label chance (`0.22–0.28`, `KS-5`) and `≥ 90%` WR vs `despair` `Supersonic`. | **`G1`** |
| **`R17–R20`** | **`S1` Infancy (`CT-PPO + RePPO`)** | Bring up GPU `CT-PPO` (ADP variable-$\Delta t$ GAE + Beta/Bernoulli + CAPS) and `RePPO` repulsive Soft-QD across `P = 16` minds in `4,096` arenas; clear Tier-1 corpus bots (`≥ 65%` WR) and `FrozenMechanicsSuite` `≥ 75%`. | **`G2`** |
| **`R21–R25`** | **`S2` Childhood (Human-in-the-Loop + Dusk + MO-MF-PBT)** | Enable full `Profile::elite()` Layer-3 training (110° FOV + active vision + min-jerk motor), 5-phase GPU `thrive-dusk` (`reset_optimizer_state()` + `KS-1`), and Fast/Slow `MO-MF-PBT`; beat Tier-2/3 corpus (`Pluto 30Hz`, `Wolvot 30Hz`, `Kairo++`, `Nyx`, `Mechanoid`) `≥ 60%`. | **`G3`** |
| **`R26–R30`** | **`S3` School Age (`EGGROLL` ES + Apex Surpass)** | Activate `EGGROLL` / `LOO-ROLL` low-rank GPU ES bursts (`r = 4, M = 64`) targeting match-win Elo + automated Turing discriminator + wakeup thresholds; set `λ_BC = 0.0`; surpass `glaze 2s`, `Requiem V6 kx`, and `NyxContinuos/test` by `≥ +100 Elo`. | **`G4`** |
| **`R31–R35`** | **`S4` Adolescence (`T4` Anti-Addiction & `T3` Turing)** | Activate full `thrive-choice` (`I1–I8`), run planted-proxy addiction suite `RL-P1..RL-P7`, verify `5/5` veto-while-rising, `< 5%` 3× relapse via Dusk Gollwitzer intentions, Libet `r ≥ 0.45`, rotated DoM `obs_t < 0.15` (`KS-8`), and run all `A1–A7` causal ablations (confirming `A1/A2/A3/A5` collapse to `0/5`). | **`G5` (`T4` + `T3`)** |
| **`R36–R40`** | **`S5` Adulthood (Parent-Free Slater SSL & Live Human Jury)** | Set all shaping rewards to `0.0` (`Axiom A5`), run open-ended parent-free evolution + Exploiter League; run live `thrive-interop` RLBot v5 / `despair` Bo5 sets vs. GC3/SSL humans + double-blind `n ≥ 20` human Turing jury; publish full reproducible audit package. | **`G6` (`T2+T3+T4`)** |

---

## 2. Anti-Shortcut Covenant (Preventing Every Phase I `quiddity` Failure Mode)

Learned directly from the honest audit of `/home/yes/last day on earth/next-steps.md`:
1. **No Fresh Weight Resets Across Stages:** Every stage checkpoint carries exact SHA-256 cryptographic lineage from `S0` forward.
2. **No Toy CPU Stand-Ins:** `NeuralSelfMirror`, `ChoiceController`, `DuskEngine`, and `EGGROLL` MUST execute on the real `6.21M` GPU `thrive-brain` weights inside real Rocket League matches — zero toy 3-action MDPs, zero analytic toy quadratics.
3. **Zero Feature Leakage:** `NeuralSelfMirror` is continuously tested by `KS-5` shuffled-label chance checks (`0.22–0.28`); any leakage halts CI.
4. **No Memorizing Tiny Data Pools:** Never train on `< 10,000` unique initial states; procedural Rocket League kickoff/mid-play/aerial state-setters + 16-mind co-evolution ensure effectively infinite non-repeating state trajectories.
5. **No Silent Hardware Fallbacks:** Reject software Vulkan (`llvmpipe`/`lavapipe`) and reject silent CPU fallback during GPU training (`THRIVE_REQUIRE_CUDA=1`, inherited from `FACE`).
6. **Mandatory `reset_optimizer_state()` Before Dusk:** Enforced by Rust type-state API (`DuskSession::enter(optim.reset_and_borrow())`) so stale AdamW second moments can never explode consolidation gradients.

---

## 3. Technical Risk Register & Falsification Escape Hatches

| Risk | Likelihood | Impact | Mitigation & Decision Rule |
|---|---|---|---|
| **GPU Event Queue Warp Divergence degrades `thrive-sim` throughput** | Medium | High | Stream-compact active events by `EventKind` before narrow-phase TOI/contact kernels; if `< 600k` ev/s at `R05`, switch to hybrid `240 Hz` micro-island batching for grounded cars while keeping analytical multi-hundred-ms jumps for airborne/ballistic entities. |
| **110° FOV + `115 ms` surprise delay costs `> 15%` Elo vs. `Profile::machine()`** | Medium | High | Strengthen Cerebellar World Model pretraining (`S0`), lower active-vision toggle cooldown from `180 ms → 120 ms`, and increase working-memory slot count `16 → 24` for occluded-player tracking. Measure honestly; never fake the delay! |
| **Continuous Beta policy slows initial aerial learning vs. discrete 90-action** | Medium | Medium | `S0` continuous spline distillation from `glaze 2s`/`Kairo++`/`NyxContinuos/test` gives immediate aerial competence before RL begins; verify `S1` progression at `G2`. |
| **Single RTX 3060 12 GB takes too long to reach full RLCS-pro Slater ceiling in `S5`** | Medium | Medium | Compress wall-clock via `S0` corpus seeding + X-mirror symmetry + `EGGROLL` bursts; if `G4` passes (beats all 23 local bots) yet `G6` live SSL human Bo5 stalls below `50%` after `4` weeks, scale `thrive-evo` horizontally across 2–4 GPUs (same Rust/CUDA codebase, zero redesign) rather than relaxing evaluation criteria. |
| **Policy develops subtle covert reward farming evading `M_self`** | Low–Med | High | Strict zero-gradient firewall on rotated DoM probe (`Wong, Engels & Nanda 2026`); `KS-8` freezes any lineage with `obs_t > 0.50`; `EGGROLL` mid-loop optimizes pure sparse canonical match wins (`100%` unhackable by shaping proxies). |
| **Root `/` disk exhaustion on NixOS (`~13 GiB` free observed)** | High | Medium | BF16-only checkpoints (`12.4 MiB`/mind), capped rolling ring of 20 checkpoints + Hall-of-Fame (`< 1.5 GiB` total), `16 MiB` log rotation, and strict `git+file://` flake evaluation (never `path:`). |
| **If a Breakthrough Fails (`T1`, `T2`, `T3`, or `T4`)** | — | — | **Stop and document honestly.** Every kill-switch trip and failed ablation is preserved in the provenance ledger; never move goalposts or relax frozen evaluation hashes (`Axiom A7`). |

---

## 4. Security, Licensing & Ethical Boundaries

1. **Zero Anti-Cheat / Live Matchmaking Interference:** `thrive` executes strictly in local `thrive-sim`, self-hosted LAN `despair`, or sanctioned offline/private `RLBot v5` (`-rlbot`) lobbies. It never injects into, hooks, or bypasses official Rocket League online matchmaking or Epic Online Services EAC (`rlrust/docs/COMPATIBILITY_BOUNDARIES.md`).
2. **Zero Untrusted Binary Execution (`KS-6`):** Permanently blocks `/home/yes/mech/RequV7/POLICY.lt` and never invokes Python `pickle` on any checkpoint file.
3. **Human Jury Consent & Transparency (`T3`):** Double-blind GC3/SSL human Turing playtests use informed human volunteers evaluating anonymized POV replays — never deceptive deployment against unwitting ranked online players.
4. **Honest Scientific Framing:** `thrive` never claims phenomenal consciousness or AGI; `CCS` is reported strictly as an operational control-regime metric measuring autonomous override of proxy reward gradients.
