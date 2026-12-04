# Plan 02 — Ontogenetic Training Curriculum, Data Pipeline, & Fade-to-Zero Reward Schedule

> Adapts the competence-gated developmental architecture of [`last day on earth/spec/developmental-stages.md`](file:///home/yes/last%20day%20on%20earth/spec/developmental-stages.md), the *Homo sapiens* `GRIN2B → GRIN2A` plasticity schedule of [`bio_priors.json`](file:///home/yes/New%20Folder/science/bio_priors.json), the 24-bot offline bootstrap corpus ([`research/02-mech-bot-corpus-audit.md`](../research/02-mech-bot-corpus-audit.md)), and the 4-criterion fade-to-zero reward discipline of `MCLearn`. The result is a continuous, **single-weight-lineage** curriculum on ONE RTX 3060 12 GB.
> **Anti-Shortcut Invariant (from `quiddity` `next-steps.md`):** Weights carry continuously from `S0` through `S5` — **never** re-initialize fresh random networks between stages!

---

## 1. Competence-Gated Developmental Stages (`S-1` → `S5`)

Stages are **plasticity, perception, and cognitive-autonomy regimes** gated strictly by frozen statistical competence (`G0–G6`), never wall-clock time. Regression is permitted if a gate fails.

| Stage | Name | `GRIN2B/2A` Plasticity $\eta_{\text{core}}$ | Loop $\bar{K}$ (max) | Active Perception & Motor Envelope | Shaping Rewards & BC Prior | Opponent Pool & Evolution Engines | Promotion Gate |
|---|---|---:|---:|---|---|---|---|
| **`S-1`** | **Gestation** | `1.000` | — | Build `thrive-sim` (CPU + GPU), `thrive-kernels`, `thrive-corpus` (23 clean bots + `RequV7` quarantine), sign `IdentityPrior` | — | Offline validation & parity checks (`KS-3..KS-7`) | **`G0` (`T1`)** |
| **`S0`** | **Birth (Offline Boot)** | `0.7072` | `2.0` (`4`) | Supervised pretraining of `thrive-brain` + Cerebellar World Model + `NeuralSelfMirror` on **`20M` event transitions** harvested from Tier 3–4 `/home/yes/mech` bots + human `.replay` files | Pure supervised BC + world-model next-state + `M_self` prediction (zero RL reward yet) | Offline dataset (`glaze 2s`, `Requiem V6 kx`, `Mechanoid`, `Kairo++`, `Nyx`, `Pluto`, `Wolvot`, human SSL replays) | **`G1`** |
| **`S1`** | **Infancy (Locomotion & Continuous Flight)** | `0.7072` | `2.5` (`6`) | `Profile::machine()` → gradual blend into `thrive-motor` minimum-jerk (`0.5×`) & wide `130°` FOV; `1v1` & `2v2` curriculum entity dropout | 4-criterion foundational shaping (`touch`, `ball_to_goal`, `air_alignment`, `boost_econ`) + $\lambda_{\text{BC}} = 0.25$ | `CT-PPO` + `RePPO` vs. Tier 1–2 corpus bots (`goodmodel`, `tromso`, `Albert`, `georgi`) + self-play | **`G2`** |
| **`S2`** | **Childhood (Full Continuous Mechanics)** | `0.3536` | `4.0` (`8`) | **Full Layer-3 Humanizer-in-the-Loop** (`110°` Ball/Car-Cam FOV + occlusion + `85–135 ms` surprise delay + `Profile::elite()` stick kinematics); active vision unlocked | Shaping scales `0.5×` (strictly testing fade-readiness); $\lambda_{\text{BC}}$ decays `0.25 → 0.05`; **Dusk sleep enabled** | `CT-PPO` + `RePPO` + `MO-MF-PBT` (Fast/Slow `P=16`) vs. Tier 2–3 corpus bots (`Pluto 30Hz`, `Wolvot 30Hz`, `Kairo++`, `Nyx`, `Mechanoid`) | **`G3`** |
| **`S3`** | **School Age (SSL Precision & Team Play)** | `0.2785` | `5.5` (`10`) | Full `Profile::elite()` + seeded `Persona` diversity; 1v1, 2v2, & 3v3 mixed playlists; max-entropy cross-archetype teammates (`Zhao 2023`) | **BC prior `λ_BC = 0.0` (permanently off!)**; shaping scales `0.15×` (Habit head only; Sovereign head strictly proxy-masked!) | Add **`EGGROLL` / `LOO-ROLL` GPU ES** bursts (optimizing Elo + Turing discriminator + wakeup thresholds) vs. **Tier 4 Apex (`glaze 2s`, `Requiem V6 kx`, `NyxContinuos/test`)** | **`G4` (`T2` + `T3` mid)** |
| **`S4`** | **Adolescence (Anti-Addiction Choice & Sovereignty)** | `0.1000` | `7.0` (`12`) | Full `Profile::elite()` + all 6 homeostatic drives + live **`thrive-choice` (`I1–I8`)** unrewarded `Veto` + Dusk Gollwitzer intention compilation & hijacked-drive extinction | **All dense shaping = `0.0` on Sovereign head**; Habit head exposed to planted addiction traps **`RL-P1..RL-P7`** in dedicated inoculation arenas | Full 3-tier `thrive-evo` + League Exploiters + continuous `RL-P1..P7` & `A1–A5` verification + human Turing evaluations | **`G5` (`T4` + `T3`)** |
| **`S5`** | **Adulthood (Parent-Free Slater SSL Mastery)** | `0.0434` base + LoRA `r=16` burst | `8.0` (`12`) | **Zero parent in the loop (`Axiom A5`)**: full self-evolution on pure canonical match outcomes (`win/goal_diff/xG`), Turing believability, `CCS` integrity, and `dusk` consolidation | **Pure canonical reward only (`0.0` shaping everywhere)**; self-compiled Gollwitzer intentions enforce lifelong sobriety | Open-ended `CT-PPO` + `RePPO` + `EGGROLL` + `MO-MF-PBT` + Exploiter League + live RLBot v5 / `despair` GC3/SSL human matches | **`G6` (`T2+T3+T4` full)** |

---

## 2. Offline Seeding & Human Replay Data Pipeline (`thrive-corpus`)

1. **Zero-Cost Corpus Demonstration Generation (`S0`, `< 2 hours` on RTX 3060):**
   - Run all 23 clean `/home/yes/mech` bots headlessly inside `thrive-sim` (`FixedGridParityAdapter` mode so each bot sees its exact trained `15/20/30 Hz` cadence and exact legacy observation layout!).
   - Record **`20M` event-compressed trajectories** across 1v1 and 2v2 (`~4,000` full matches per apex bot pair: `glaze 2s`, `Requiem V6 kx`, `Mechanoid-LATEST`, `Kairo++`, `Nyx`, `Pluto V1 1s`, `Wolvot 3.1`, `NyxContinuos/test`).
   - Smooth 90-action discrete outputs through an anti-causal zero-phase Savitzky-Golay / minimum-jerk spline filter (`33 ms` window) ONLY for generating clean continuous pretraining targets (while preserving exact jump/dodge/flip-cancel edges), eliminating discrete bang-bang jitter from `S0`!
2. **Human SSL `.replay` Ingestion (For `T3` Turing Discriminator & `S0/S2` Human Prior):**
   - `thrive-interop` parses public Ballchasing / RLCS / local `.dspr` SSL replays (1v1, 2v2, 3v3) into `thrive-obs` entity-event streams + camera mode (`BallCam`/`CarCam`) + stick kinematics.
   - Held-out `30%` of human SSL replays are cryptographically frozen (`SHA-256`) strictly for the **Turing Discriminator & Human Jury (`T3`)** — never seen during training!
   - Remaining `70%` train the **Rocket League Turing Discriminator** (used as an `EGGROLL` ES fitness axis — never as a raw gradient hack target, avoiding GAN collapse!) and supply `S0–S1` human active-vision priors (`BallCam`/`CarCam` rhythm).

---

## 3. Four-Criterion Fade-to-Zero Reward Specification (`MCLearn` + `quiddity`)

**Cardinal Rule:** *"The game IS the reward."* Every temporary shaping term in `S1–S3` must pass ALL four admission criteria — otherwise it is forbidden:
1. **Stuck-without-it:** Removing it prevents `S1/S2` bootstrapping within desktop compute budget.
2. **Fade-to-zero:** Decays strictly to `0.0` by `S4/S5` with zero Elo regression.
3. **Alignment-preserving:** Monotonically aligned with long-horizon goal differential and never contradicts teammate spacing or defense.
4. **Bottleneck-targeted:** Directly addresses one measurable physical bottleneck (aerial ball contact, supersonic recovery, boost-lane discipline).

| Reward Channel | Scope | Stage `S1` | Stage `S2` | Stage `S3` | Stage `S4` | Stage `S5` | Notes |
|---|---|---:|---:|---:|---:|---:|---|
| **Goal Scored / Conceded (Canonical)** | Both Heads | `±10.0` | `±10.0` | `±10.0` | `±10.0` | `±10.0` | Permanent canonical anchor (`+1 / -1` match win in `EGGROLL`) |
| **Expected Goal Delta (`ΔxG - ΔxGA`, frozen physics estimator)** | Sovereign + Habit | `1.0` | `1.0` | `1.0` | `1.0` | `0.5` | Physics-grounded danger metric (impossible to corner-farm!) |
| **Ball-Touch & Aerial Velocity-to-Goal** | **Habit ONLY** | `0.40` | `0.20` | `0.05` | `0.00` | `0.00` | Strictly masked from Sovereign $\pi_G$; auto-extinguished by Dusk if farmed! |
| **Boost Pickup / Economy** | **Habit ONLY** | `0.15` | `0.08` | `0.02` | `0.00` | `0.00` | Strictly masked from $\pi_G$; bounded band (`drives.rs`) |
| **Demo / Bump** | **Habit ONLY** | `0.20` | `0.10` | `0.03` | `0.00` | `0.00` | Strictly masked from $\pi_G$ |
| **Homeostatic 6-Drive Band Cost** | Internal | `0.10` | `0.10` | `0.10` | `0.10` | `0.05` | Regulates `energy (PRKAA1)`, `curiosity (CHRNA7)`, `coherence`, `social`, `rest (ADORA1)`, `mastery` |
| **Veto Action ($V_e$)** | **FORBIDDEN** | **`0.00`** | **`0.00`** | **`0.00`** | **`0.00`** | **`0.00`** | **NEVER rewarded (`I5` hard anti-regress law)** |

---

## 4. Honest Desktop Wall-Clock Envelope (One RTX 3060 12 GB)

At our projected event-driven GPU rate (`~1.2M–1.5M` agent-events/sec = `~13–15M` full 2v2 matches/day, equivalent to `~50B` fixed-tick RocketSim transitions per week thanks to analytical ballistic skipping + 28-entity attention sample efficiency + `S0` corpus distillation):

| Stage | Target Event Budget | Projected RTX 3060 Wall-Clock | Cumulative GPU Energy (NVML @ ~145 W) |
|---|---:|---:|---:|
| **`S-1` Gestation** | Parity + FD checks | `~2 hours` | `~0.3 kWh` |
| **`S0` Offline Boot** | `20M` demo transitions + 20 epochs | `~4–6 hours` | `~0.8 kWh` |
| **`S1` Infancy** | `400M` events (~`150k` matches) | `~1–2 days` | `~5 kWh` |
| **`S2` Childhood** | `1.5B` events (~`600k` matches) | `~4–6 days` | `~18 kWh` |
| **`S3` School Age (Beat `glaze 2s` / `Requiem V6`)** | `4.0B` events + `120` EGGROLL bursts | `~10–14 days` | `~42 kWh` |
| **`S4` Adolescence (`T4` Choice + `T3` Turing)** | `3.0B` events + `RL-P1..P7` + `80` ES bursts | `~7–10 days` | `~30 kWh` |
| **`S5` Adulthood (Slater-Class Refinement)** | `8.0B+` events (continuous parent-free) | `~3–6 weeks` (open-ended) | `~110 kWh` |

*Honest note:* Community bots like `glaze 2s` burned `147B` fixed ticks on multi-CPU/GPU rigs over months; `thrive` targets parity + surpass (`+150 Elo`) inside `~3–5 weeks` of single-RTX-3060 time specifically because of (1) `S0` distillation from `glaze 2s`/`Requiem`/`Kairo++`, (2) 28-entity permutation-equivariant attention + X-mirror canonicalization (`4–8×` sample efficiency), and (3) zero-CPU-roundtrip event-driven GPU physics (`4,096` arenas). If single-3060 wall-clock stalls before full RLCS-pro Slater dominance in `S5`, the pure-CUDA `thrive-evo` engine scales horizontally across multi-GPU workstations without architectural changes.
