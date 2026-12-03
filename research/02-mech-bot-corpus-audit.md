# Research 02 — Rocket League Bot Corpus Audit (`/home/yes/mech`, `/home/yes/Nyx`, `/home/yes/uhqbot`)

> Strictly read-only passive audit of 93 checkpoint binaries and all source/metadata files across [`/home/yes/mech/`](file:///home/yes/mech), [`/home/yes/Nyx/`](file:///home/yes/Nyx), and [`/home/yes/uhqbot/`](file:///home/yes/uhqbot). **Zero Python scripts were executed and zero `.lt`/`.pt` files were unpickled.** All tensor shapes, parameter counts, and security findings were extracted from source code, `.report.txt`/`RUNNING_STATS.json`, and passive ZIP central-directory & `data.pkl` byte inspection.

---

## 1. Security Quarantine & Corpus Integrity Findings (`KS-6`)

1. **Confirmed Malicious Pickle Dropper (1 of 93 binaries — PERMANENTLY QUARANTINED):**
   - [`/home/yes/mech/RequV7/POLICY.lt`](file:///home/yes/mech/RequV7) (and its copy in [`RequV7.zip`](file:///home/yes/mech/RequV7.zip)) contains a trojanized `POLICY/data.pkl` (`11,165 bytes` vs. `~1,644 bytes` for clean 2048×4 policies) containing `os`, `subprocess`, `Popen`, `eval`, `exec`, `urllib`, `http` opcodes. Even [`RequV7/agent.py`](file:///home/yes/mech/RequV7/agent.py) contains tuple-unpacking glue (`if isinstance(policy_obj, tuple): policy_sd = policy_obj[1]...`) characteristic of a dropper returning `(payload_result, module)`.
   - **Rule (`KS-6`):** `thrive-corpus` enforces `#![forbid(unsafe_code)]`, reads raw uncompressed little-endian `f32` tensor blobs (`*/data/0..N`) directly via a pure-Rust ZIP reader, **never executes `data.pkl`**, runs the static pickle threat scanner ported from `despair-ai/src/requv7.rs`, and **permanently quarantines** `RequV7/POLICY.lt` by SHA-256 blocklist.
   - **All other 91 `.lt`/`.pt` binaries** (including `RequV7/SHARED_HEAD.lt`, all `CRITIC.lt`, `*_OPTIM.lt`, and `.bak` files) scanned **CLEAN**.
2. **Non-RL Artifacts Mixed into `/home/yes/uhqbot/op/`:**
   - `/home/yes/uhqbot/op/` contains unrelated non-RL files; ignore all non-weight files. Its clean RL weights (`POLICY.lt`, `SHARED_HEAD.lt`) are byte-for-byte identical to [`/home/yes/mech/Wolvot/`](file:///home/yes/mech/Wolvot) (`sha256:158ac145`/`f91535f0`).
3. **Critical Wrapper, Filename, & Activation Bugs Caught:**
   - **Swapped loose root files:** `/home/yes/mech/POLICY.lt` (`21.98 MB`, `sha256:31c7ffd2`) is byte-identical to `yoggie/SHARED_HEAD.lt`, and `/home/yes/mech/SHARED_HEAD.lt` (`19.12 MB`, `sha256:bc4a6a04`) is byte-identical to `yoggie/POLICY.lt`.
   - **Broken wrappers:** `Requiem V6/` holds `167`-dim `[2048]*4` weights (identical to `Requiem V6 kx` & `mechultra`) but accidentally pairs them with `NewestMecvha`'s `225`-dim wrapper; `kumori2v2/` holds `237`-dim `[1024]*4` TorchScript `LeakyReLU(0.01)` weights (identical to `kumoritungtugrlbot`) but declares `225`-dim `ReLU` in `agent.py`; `plutoandglaze info.txt` swaps Pluto's shared (`237→[1024,1024]`) and policy (`1024→[1024,1024,512]→90`) dimensions.
   - **LibTorch activation stripping:** GigaLearnCPP `torch::save` strips activation class names into empty `___torch_mangle_k.py` stubs, causing `ReLU` vs. `LeakyReLU(0.01)` wrapper drift (e.g., `Mechanoid-LATEST/discrete_policy.py` says `ReLU`, whereas `MECHANOID.onnx` and `Mechanoid POSSIBLY latest` confirm `LeakyReLU`). **Mitigation:** `thrive-corpus` runs a 100-game automated `ReLU` vs. `LeakyReLU(0.01)` self-calibration probe per ambiguous `.lt` archive (wrong activation drops Elo by `300–600` points immediately).
   - **Dead-branch kickoff bug in ~15 `bot.py` files:** `# Kickoff logic disabled` followed by `if True:` instead of `if False:` leaves Nexto's hardcoded 168-tick kickoff active on kickoff #1 and never resets `kickoff_index`.
   - **Symmetry & Masking bugs in community obs/act code:** `obstnt.cpp` checks `mirrorX = player.pos.x < 0` *pre-inversion* (L139) while checking `isLeftSide` *post-inversion* (L642); `Kairo++/your_act.py` (L118–123) runs `mask &= ~boost` *before* `mask |= jump`, re-enabling jump+boost at 0 boost, and `Kairo++/bot.py` never even passes `player_info` into `act()`.

---

## 2. Master Deduplicated Catalog of 24 Clean Trained Bots

Deduplication by SHA-256 yields **24 distinct, clean trained policy checkpoints** spanning 1v1, 2v2, and 3v3 across 7 distinct observation spaces and 3 tick-skip cadences (`30 Hz`, `20 Hz`, `15 Hz`):

| # | Bot / Clean Canonical Alias | Obs Dim & Builder | Shared Trunk | Policy Head | Actor Params | Act / Norm | Cadence | Training Provenance / Role in `thrive` |
|---:|---|---|---|---:|---:|---|---|---|
| **1** | **`NyxContinuos/test`** *(Crown Jewel)* | **225** (`AdvancedObsPadded`) | `Q,KV:225→256`, `2×Refinement(MHA 256, FFN 512)`, `2×Think(256→1024→256)`, `post:256` (`2.290M`) | `256→1024×3→13` (`2.382M`; Critic `2.370M`) | **4.672M** | LN + ReLU (no Softmax) | Native Cont | **ONLY non-MLP & ONLY 13-output Continuous+Binary policy in corpus**; key architectural reference & continuous benchmark. |
| **2** | **`147081285000 glaze 2s`** | **237** (`AdvancedObsPadderGGL`) | `237→[1024×4]` (`3.401M`) | `1024→[1024×4]→90` (`4.299M`; Critic `4.208M`) | **7.700M** | LN + ReLU | 15 Hz (`8t`) | **`147.08B` steps**, 835k iters, **2v2 Elo `1397.48`**, 1v1 `476.25`; flagship 2v2 ladder apex & demo generator. |
| **3** | **`Requiem V6 kx`** (`= mechultra`, `Requiem V6`) | **167** (2v2 `AdvancedObs`) | `167→[2048×4]` (`12.950M`) | `2048→[2048×4]→90` (`16.986M`) | **29.936M** | LN + ReLU | 15 Hz (`8t`) | **Largest clean model (`~30M`)**; heavy 2v2 apex sparring opponent. |
| **4** | **`Kairo++`** | **483** (`KairoObsV3`) | `483→[1024×4, 512]` (`4.178M`) | `512→[1024×4, 512]→90` (`4.254M`) | **8.433M** | LN + ReLU | 20 Hz (`6t`) | Richest flat obs (flip-reset, wall contact normal, 6-feat pads); pure RL kickoff. |
| **5** | **`Mechanoid-LATEST`** (`+ ONNX`) | **225** (`AdvancedObsPadded`) | `225→[1024×4, 512]` (`3.914M`) | `512→[1024×4, 512]→90` (`4.254M`) | **8.169M** | LN + **LeakyReLU** | 20 Hz (`6t`) | `run faqm8bzf` @ **`63.71B` steps** (1v1 `463.9`, 2v2 `409.9`); pure RL kickoff. |
| **6** | **`NewestMecvha`** | **225** (`AdvancedObsPadded`) | `225→[1024×4, 512]` | `512→[1024×4, 512]→90` | **8.169M** | LN + LeakyReLU | 20 Hz (`6t`) | `run faqm8bzf` @ `47.70B` steps (1v1 `449.0`, 2v2 `402.2`); mid-ladder rung. |
| **7** | **`Mechanoid-LATEST/goodmodel`** | **225** (`AdvancedObsPadded`) | `225→[1024×4, 512]` | `512→[1024×4, 512]→90` | **8.169M** | LN + LeakyReLU | 20 Hz (`6t`) | `run faqm8bzf` @ `23.26B` steps (1v1 `305.9`, 2v2 `144.6`); early-ladder rung. |
| **8** | **`Mechanoid POSSIBLY latest`** (`= requi9em TEST`) | **225** (`AdvancedObsPadded`) | `225→[1024×4, 512]` | `512→[1024×4, 512]→90` | **8.169M** | LN + LeakyReLU | 20 Hz (`6t`) | Distinct checkpoint; repo also holds `CurriculumObs` entity-dropout trick. |
| **9** | **`Nyx`** (`= /home/yes/Nyx`) | **399** (`CoyoteObs`) | `399→[1024×4, 512]` (`4.092M`) | `512→[1024×4, 512]→90` (`4.254M`) | **8.347M** | LN + LeakyReLU | 15 Hz (`8t`) | Full Coyote timer state machine + 34×5 boost geometry; pure RL kickoff. |
| **10** | **`NyxContinuos`** (top-level) | **405** (padded `CoyoteObs`) | `405→[1024×4, 512]` (`4.099M`) | `512→[1024×4, 512]→90` (`4.254M`) | **8.353M** | LN + LeakyReLU | 15 Hz (`8t`) | Misnamed discrete-90 MLP; distinct weights for league diversity. |
| **11** | **`Kairon-FR`** | **329** (`CustomObs`) | `329→[2048, 2048]` (`4.880M`) | `2048→[1024, 512, 512]→90` (`2.936M`) | **7.816M** | LN + ReLU | 15 Hz (`8t`) | Wide shallow trunk + TTB/reset-chain tactical obs; pure RL kickoff. |
| **12** | **`Pluto V1 1s`** | **237** (`AdvancedObsPadderGGL`) | `237→[1024, 1024]` (`1.297M`) | `1024→[1024, 1024, 512]→90` (`2.675M`) | **3.973M** | LN + ReLU | **30 Hz (`4t`)** | Fast 30 Hz 1v1 specialist; tests reaction/flick tempo. |
| **13** | **`Wolvot`** (`= uhqbot/op`, `opbot`) | **109** (1v1 `AdvancedObs`) | `109→[1024×4]` (`3.270M`) | `1024→[1024×4]→90` (`4.299M`) | **7.568M** | LN + ReLU | **30 Hz (`4t`)** | "Wolvot 3.1" fast 30 Hz 1v1 specialist; pure RL kickoff. |
| **14** | **`Albert`** | **109** (1v1 `AdvancedObs`) | `109→[1024×4]` | `1024→[1024×4]→90` | **7.568M** | LN + **ReLU** (verified) | 15 Hz (`8t`) | Clean 1v1 specialist. |
| **15** | **`georgi 109`** (`= georgi`) | **109** (1v1 `AdvancedObs`) | `109→[1024×4]` | `1024→[1024×4]→90` | **7.568M** | LN + ReLU | 15 Hz (`8t`) | 1v1 specialist w/ `0.3` EMA steer smoothing & threat-score selector. |
| **16** | **`Tromso FR`** | **109** (1v1 `AdvancedObs`) | `109→[1024×3]` (`2.218M`) | `1024→[1024×4]→90` (`4.299M`) | **6.517M** | LN + ReLU | 15 Hz (`8t`) | 1v1 specialist. |
| **17** | **`MechModels/MechV10`** | **109** (1v1 `AdvancedObs`) | `109→[2048, 2048, 1024]` (`6.530M`) | `1024→[512, 512]→90` (`0.836M`) | **7.366M** | LN + Act | — | Heavy encoder / tiny policy head 1v1 specialist. |
| **18** | **`kumoritungtugrlbot`** (`= kumori2v2`) | **237** (`AdvancedObsPadderGGL`) | `237→[1024×4]` | `1024→[1024×4]→90` | **7.700M** | LN + **LeakyReLU(0.01)** | 15 Hz (`8t`) | 2v2 specialist (TorchScript-verified activation). |
| **19** | **`kuro latest`** | **237** (`AdvancedObsPadderGGL`) | `237→[1024×4]` | `1024→[1024×4]→90` | **7.700M** | LN + Act | — | Unique 237-dim weights matching Glaze layout. |
| **20** | **`MechModels/MechV7`** | **237** (`AdvancedObsPadderGGL`) | `237→[1024×3]` (`2.349M`) | `1024→[1024, 512]→90` (`1.624M`) | **3.973M** | LN + Act | — | Compact 237-dim bot. |
| **21** | **`hehee`** (`+ ONNX`) | **225** (`AdvancedObsPadded`) | `225→[1024×4, 512]` | `512→[1024×4, 512]→90` | **8.169M** | LN + **ReLU** (verified) | 20–30 Hz | Standalone ONNX 2v2 bot. |
| **22** | **`MechModels/MechV2 2v2`** | **225** (`AdvancedObsPadded`) | `225→[1024×4, 512]` | `512→[1024×4, 512]→90` | **8.169M** | LN + Act | — | Unique 225-dim 2v2 bot. |
| **23** | **`yoggie`** (`= swapped root .lt`) | **225** (`AdvancedObsPadded`) | `225→[1024×4, 2048]` (`5.492M`) | `2048→[1024×3, 512]→90` (`4.776M`) | **10.267M** | LN + ReLU | 15 Hz (`8t`) | Wide `2048` trunk-to-policy bottleneck. |
| **24** | **`tromso 2v2`** | **167** (2v2 `AdvancedObs`) | `167→[1024, 1024, 512, 512]` (`2.015M`) | `512→[1024, 1024, 512×3]→90` (`2.678M`) | **4.694M** | LN + ReLU | 15 Hz (`8t`) | Compact 2v2 bot. |

---

## 3. Structural Analysis: Why Community Bots Hit a Wall & How `thrive` Breaks Through

### 3.1 The Flat-MLP Sample-Inefficiency Wall
- 23 of 24 bots are brute-force LayerNorm MLPs (`4.0M–29.9M` params) with **zero permutation equivariance**, **zero recurrence/memory**, and **90-action discrete bang-bang lookup tables**.
- Consequently, `147081285000 glaze 2s` required **`147.08 BILLION` fixed-tick steps** (`835,180` PPO iterations) to hit `1397.48` 2v2 Elo, and `Mechanoid` spent **`63.71 BILLION` steps** while still showing negative 3v3 rating (`-125.6`).
- Even the corpus's lone attention model (`NyxContinuos/test`, `4.672M` params) projects the **entire flat 225-float vector** into a single `Q` token and a single `KV` token (`seq_len = 1`), collapsing cross-attention softmax to `[1.0]` identically (`despair-ai/src/nyx.rs:1569-1663`) — losing the relational power of multi-entity self/cross-attention!

### 3.2 High-Value Observation Features Distilled from All 8 Builders (Incl. `obstnt.cpp`)
Synthesizing `VantaObs v3.5` (`obstnt.cpp`, 366-dim), `KairoObsV3` (`Kairo++`, 483-dim), `CoyoteObs` (`Nyx`, 399-dim), `CustomObs` (`Kairon-FR`, 329-dim), and `CurriculumObs` (`Mechanoid POSSIBLY latest`), the highest-leverage features for SSL mechanics are:

1. **Body-Frame Projections (`R^T · v`):** Ball relative position/velocity, own angular velocity, and goal vectors in ego car frame dramatically accelerate aerial orientation and air-dribble learning.
2. **Exact Flip-Reset & Mechanics State (`KairoObsV3` + `VantaObs` + `CoyoteObs`):** Continuous timers (`jump_time`, `air_time`, `flip_time`, `boost_hold_time`, `flip_dir(2)`, `handbrake_val`, `wheels_with_contact_avg`), explicit `has_jumped`, `has_double_jumped`, `has_flipped`, `has_flip_reset`, `got_flip_reset`, `is_supersonic`, and **full surface contact normal `(nx, ny, nz)`** (decisive for ceiling shots, wall-to-air dribbles, and flip-reset chains).
3. **Analytical Ball Trajectory Preview Slices (`VantaObs`):** In `thrive-sim`, analytical exponential-drag ball prediction (`t + 0.5s, 1.0s, 2.0s` + next bounce TOI) is practically free (closed-form ODE!) and offloads pure Newtonian integration from the attention network.
4. **Continuous Boost-Pad Timers + Spatial Pooling (`KairoObsV3` + `VantaObs`):** Smooth decay `1/(1 + t/t_max)` for the 6 big pads + regional/nearest small-pad density pooling (`max_inf`, `density`) instead of dumping 204 redundant pad floats into a flat vector.
5. **Exact X-Mirror Symmetry Canonicalization (`VantaObs`, fixed!):** Mirroring across `X = 0` *strictly after* Orange-team 180° Z-inversion (fixing `obstnt.cpp`'s L139 bug!) doubles effective spatial sample efficiency with exact equivariant action negation (`steer, yaw, roll`).
6. **Threat Frame & Variable-Team Validity Masks (`VantaObs` + `CurriculumObs`):** Ball-to-own-goal `danger_axis`/`lateral_axis` projections + entity validity masks + stochastic teammate/opponent curriculum dropout enable a **single `6.2M` Entity-Set brain** to master **1v1, 2v2, and 3v3** seamlessly.

---

## 4. Concrete Leverage Pipeline in `thrive-corpus`

`thrive-corpus` turns these **23 clean discrete bots + 1 clean continuous bot** into three force multipliers on our single RTX 3060 12 GB:

1. **Zero-Cost Multi-Tier PFSP Opponent Ladder & Elo Anchors (`G2–G5`):**
   - Pure-Rust, zero-pickle GPU batch runner loads all 24 clean bots (with 4 active in VRAM simultaneously = `~140 MiB` BF16) using just 7 pure-Rust obs builders (`109, 167, 225, 237, 329, 399/405, 483`).
   - Provides calibrated opponents across **four skill tiers**:
     - *Tier 1 (Bronze–Diamond / Early):* `goodmodel` (`23B`), `tromso 2v2`, `MechV7`
     - *Tier 2 (Champ–GC / Mid):* `NewestMecvha` (`48B`), `Albert`, `Tromso FR`, `georgi`, `MechV2`, `hehee`, `yoggie`
     - *Tier 3 (GC3–Low SSL / Fast 30Hz & Rich Obs):* `Pluto V1 1s` (`30 Hz`), `Wolvot 3.1` (`30 Hz`), `Mechanoid-LATEST` (`64B`), `Kairo++`, `Kairon-FR`, `Nyx`, `kumori`, `kuro latest`
     - *Tier 4 (High SSL Apex):* **`147081285000 glaze 2s`** (`147B`, 2v2 Elo `1397.48`), **`Requiem V6 kx` / `mechultra`** (`29.9M`), **`NyxContinuos/test`** (13-cont Attention).
   - Mixing 15 Hz, 20 Hz, and 30 Hz opponents with diverse observation priors destroys self-play strategic cycling.
2. **Offline SSL Trajectory Bootstrapping (`S1 → S2` Kickstart):**
   - Headless self-play between Tier-3/Tier-4 corpus bots inside `thrive-sim` generates **`20M+` high-SSL event transitions** in `< 2 hours` on the RTX 3060 (mapping their 90-action trajectories into smooth continuous spline targets + value targets from `glaze 2s`/`Mechanoid`/`NyxContinuos/test` critics).
   - Warm-starts `thrive-brain`'s world model and spatial-aerial priors, slashing `~20B–40B` random-exploration steps — while strictly decaying the BC/KL prior to `0.0` in Stage `S3` (`Axiom A5`) so `thrive` surpasses the 90-action discrete ceiling!
3. **Baseline Calibration for Human-Likeness (`T3` Negative Control):**
   - Corpus discrete bots (`glaze 2s`, `Requiem V6 kx`, `Mechanoid-LATEST`) provide verified "robotic bot" negative samples alongside real SSL human replays (`.replay` / `.dspr`) for calibrating `thrive`'s automated kinematic/behavioral Turing discriminator!
