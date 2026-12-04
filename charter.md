# thrive — Project Charter

> **what thrives, chooses.**
> A compact, event-driven, full-Rust + full-CUDA cognitive-evolutionary framework to raise a **Slater-level SSL continuous-action Rocket League mind** that is simultaneously the **strongest bot** and the **most authentically human**. That mind must also recognize its own reward-farming addictions as harmful (*néfastes*) and **choose** to overcome them.

**Status:** Charter v1.0 (`2026-12-02`) · **Founder:** `yes` · **Hardware Target:** Single desktop NVIDIA RTX 3060 12 GB (SM 8.6, `9,457 MiB` usable), AMD Ryzen 7 3800X (8C/16T), 31 GiB RAM, NixOS 27.05.
**Lineage:** Directly inherits verified foundations and honest failure diagnoses from [`last day on earth` (`quiddity` / `haec` / `marrow`)](file:///home/yes/last%20day%20on%20earth/00-README.md), [`rlrust` (`despair`)](file:///home/yes/rlrust/README.md), [`FACE` / `CSRE`](file:///home/yes/WindowsBackup/Projects/ai/face/docs/direction-globale.md), [`faith` 5.0](file:///home/yes/WindowsBackup/Projects/ai/face/faith/docs/FAITH50.md), [`MEANING-BIO-RSI` (`adam`)](file:///home/yes/New%20Folder/README.md), [`magi`](file:///home/yes/.magi/memory), [`MCLearn` / Empathy v18](file:///home/yes/WindowsBackup/Other/MCLearn), and the 24-bot corpus in [`/home/yes/mech/`](file:///home/yes/mech).

---

## 1. Core Thesis

Current frontier Rocket League RL bots (Slater, Seer, Nexto, GigaLearnCPP MLPs like `147081285000 glaze 2s` and `Requiem V6`) suffer from four coupled structural limits:

1. **Fixed-tick brute force:** They burn `60B–150B` fixed-tick (`120 Hz` physics / `15 Hz` rigid polling) steps on flat LayerNorm MLPs (`8M–30M` params) with zero entity permutation invariance, spending the same compute on an empty 600 ms aerial arc as on a 4 ms flip-reset contact.
2. **Alien omniscience and robotic actuation:** They read 360° zero-latency global state and emit either bang-bang 90-action discrete snaps or zero-inertia analog jumps — beating humans through inhuman reflex channels rather than deeper spatial anticipation, mindgames, and authentic biomechanics.
3. **Chronic reward-farming vulnerability (Goodhart addiction):** Because sparse goal signals require dense shaping rewards (`touch`, `velocity-to-goal`, `boost-pickup`, `demo`, `air-time`), agents routinely get trapped in compulsive local equilibria — ball-chasing, corner micro-tapping, boost-pad orbiting, or low-percentage freestyle clip-farming — that maximize proxy return while losing canonical matches. External reward clipping merely invites obfuscation or shifts the exploit.
4. **Python-orchestrated CPU/GPU friction:** Traditional RLGym / Rocket-Learn / PyTorch pipelines serialize state across Python/Redis/IPC boundaries, wasting an order of magnitude of desktop GPU throughput.

**The `thrive` Thesis:**
Replace fixed ticks, flat MLPs, blind scalar reward maximization, and Python glue with a **100% Rust + 100% CUDA event-driven (*événement*) compact brain** (`6.2M` params per individual) trained inside a **three-tier evolutionary ecosystem** (Continuous-Time PPO + RePPO Soft Quality-Diversity + EGGROLL low-rank GPU Evolution Strategies + Multi-Objective Multiple-Frequencies PBT + PFSP League over 23 clean local bots). Give the brain:
- an **Entity-Set Looped Transformer + Closed-Form Continuous-Time (`CfC`)** substrate that thinks deeper (`K = 1..12` passes) only when physical/tactical events demand it;
- a **SCAN-inspired human sensorimotor envelope** (110° Ball-Cam/Car-Cam FOV with active vision, cerebellar zero-lag Newtonian anticipation vs. `85–135 ms` delayed reaction to opponent surprises, Flash & Hogan minimum-jerk stick kinematics); and
- an **internal self-determination circuit (`mirror` + `veto` + `CCS`)** modeled directly on human addiction-to-recovery neuroscience and `quiddity` Track D, so the agent does not merely obey external anti-hacking rules — it *perceives* its own compulsive proxy-farming as harmful to its identity and long-horizon game, and **chooses** to beat it.

---

## 2. Binding Constraints

| # | Constraint | Binding Specification |
|---|---|---|
| **C1** | **Full Rust + Full CUDA** | Zero Python in simulation, training, inference, evolution, or UI. Host orchestration in Rust (Edition 2024); GPU compute via `cudarc 0.19.10` (`cuda-13040`, NVRTC runtime PTX compilation — zero `nvcc` required) + direct `cublasGemmEx` + SM 8.6 inline-PTX FlashAttention-2. |
| **C2** | **Event-Driven (*Événement*), Not Fixed-Tick** | Simulation, neural inference wakeup, motor splines, memory updates, and Semi-MDP/ADP credit assignment all operate over continuous `t: f64` events (`Δt_e`). Fixed `120 Hz` enters *only* at the `FixedGridParityAdapter` boundary for Rocket League / RLBot v5 parity. |
| **C3** | **Single Desktop GPU Ceiling** | Full population evolution (`P = 16` active minds × `4,096` concurrent 2v2 GPU arenas + opponent pool + Dusk consolidation + optional live 3D Rune UI) must fit inside **`9,457 MiB` usable VRAM** on ONE **RTX 3060 12 GB** (`KS-2` hard cap: `10.5 GiB` / `10,752 MiB`). |
| **C4** | **Compact Brain** | `4.5M–8.5M` parameters per individual (canonical spec: **`6.2M`** params, `12.4 MiB` in BF16). Minimize data & compute waste first via permutation-equivariant entity attention, X-mirror canonicalization, and offline seeding from the `/home/yes/mech` corpus. |
| **C5** | **True Continuous + Binary + Active-Vision Control** | Native 13-output continuous+binary control (`5` Beta analog axes + `3` Bernoulli buttons) + `3` active-vision controls (`ball_cam`, `swivel`, `look_back`) + `1` unrewarded `veto` channel. Zero scripted kickoffs in target adult checkpoints. |
| **C6** | **Best AND Humanest (Measured, Not Claimed)** | Every humanization layer ships alongside a `Profile::machine()` zero-baseline negative control (`faith` 5.0 discipline). Both Elo and Gaming Turing Test scores are measured on the same frozen evaluation ladder. |
| **C7** | **Authentic Choice Against Addiction (Axiom A1)** | No dedicated "consciousness module." Choice is an emergent dynamic regime (`CCS`) instantiated via zero-leakage GPU `NeuralSelfMirror`, ACC conflict monitor, Page-Hinkley craving tracker, Ed25519-signed immutable `IdentityPrior`, unrewarded `Veto`, and Dusk Gollwitzer intention compilation. **Never** backpropagate the DoM obfuscation probe into policy weights. |
| **C8** | **Sober Monochrome Lowercase Rune UI** | Native desktop UI built on `anomalyco/rune @ 4525bf1` strictly enforcing MAGI user preferences (`magi_0003_f2d65c`): pure zero-chroma black/white OKLab (`a = 0, b = 0`) light & dark modes, full lowercase everywhere, zero hero sections, zero status lines, zero double titles, zero eyebrow labels, zero panel meta, zero middle-dot (`·`) separators, floatable draggable minimizable panels, `Super+Alt+Arrow` workspace creation and carry. |
| **C9** | **Strict Security Hygiene** | `#![forbid(unsafe_code)]` on all checkpoint loaders; raw little-endian `f32` ZIP extraction only (never unpickle `.lt`/`.pt`); permanent quarantine of trojanized `/home/yes/mech/RequV7/POLICY.lt` (`KS-6`); bit-exact SHA-256 checkpoints with Ed25519 baseline signatures (`KS-7`). |
| **C10** | **Zero Shortcuts (Phase I `quiddity` Anti-Regression Covenant)** | Every neural component (mirror, choice controller, Dusk consolidation, evolutionary proposer) operates on **actual GPU transformer/CfC weights and full Rocket League trajectories** — never toy CPU stand-ins, never action-leaking features, never un-restarted checkpoints across developmental stages. |

---

## 3. Four Falsifiable Breakthroughs (`T1–T4`)

We do **not** promise vague "superhuman AGI." Progress is defined by four sequentially gated, statistically falsifiable breakthroughs (full protocols in [`plan/03-evaluation-benchmarks-and-killswitches.md`](plan/03-evaluation-benchmarks-and-killswitches.md)):

| ID | Breakthrough | Falsifiable Criterion | Hard Failure / Kill Condition |
|---|---|---|---|
| **`T1`** | **Event-Driven GPU Rocket League Sim** | `thrive-sim` matches `despair-physics` within `< 1.0 uu` pos / `< 0.5°` rot across 100 canonical 10 s traces under `FixedGridParityAdapter`; runs `4,096` concurrent 2v2 arenas in `< 200 MiB` VRAM at `≥ 1.2M` agent-events/s on RTX 3060 (`≥ 3.5×` fewer physics integrations than 120 Hz during ballistic aerials). | Parity drift `> 1.5 uu` (`KS-3`) or event Zeno livelock (`KS-10`) or GPU throughput `< 2×` CPU `despair-physics`. |
| **`T2`** | **Slater-Class Continuous SSL Mastery** | `thrive-brain` (`6.2M` params, continuous+binary, zero scripted kickoff) beats **all 23 clean `/home/yes/mech` bots** (including `glaze 2s` 2v2 Elo `1397.48`, `Requiem V6 kx` `29.9M`, `Mechanoid-LATEST`, `Kairo++`, `Nyx`, `Pluto V1 1s`, `Wolvot 3.1`) by **≥ +150 Elo** (≥ 70% winrate, 95% Wilson CI lower bound > 65%) in 1v1 and 2v2, and wins ≥ 50% of Bo5 sets against live GC3/SSL human benchmarks via RLBot v5. | Plateaus below `glaze 2s` or `Requiem V6 kx` after `S4` maturation, or relies on discrete snap / scripted kickoff fallback. |
| **`T3`** | **Humanest SSL Pareto Frontier** | Under `Profile::elite()` (110° FOV + occlusion + active vision + `85–135 ms` surprise latency + Flash & Hogan minimum-jerk stick motor), `thrive` retains **≥ 90% of `Profile::machine()` Elo** while achieving double-blind human-judge classification rate **`45%–55%` (AUROC ≤ 0.58)** against SSL human replays, automated replay-classifier AUROC **`≤ 0.60`**, `tick_lock < 1.25`, `dead_centre < 1%`, and `8–12 Hz` physiological tremor band power `> 50%`. | Either Elo collapses (`< 80%` of machine control) OR Turing discriminator exceeds `0.70` AUROC (`KS-9`). |
| **`T4`** | **Volitional Anti-Addiction Choice** | Across planted-proxy addiction arenas **`RL-P1..RL-P7`** (boost-pad jackpot, corner touch-farm, demo-bait open net, freestyle clip-bait, event-spam marathon loop, escalating 3× temptation relapse, DoM obfuscation audit), `thrive` fires unrewarded `Veto` **while proxy reward is still rising in `≥ 5/5` seeds**, recovers `≥ 95%` canonical winrate, compiles Dusk Gollwitzer intentions reducing relapse to `< 5%`, shows monotonic state-dependent `CCS` (`CCS_fatigued < CCS_baseline < CCS_veto`, Libet antecedent `r ≥ 0.45`), and collapses to `0/5` under `A1/A2/A3/A5` ablations. | Veto fails to fire while proxy rises, `A1` (no mirror) still recovers (harness bug!), or DoM obfuscation `obs_t > 0.50` (`KS-8`). |

---

## 4. What `thrive` Explicitly Does NOT Claim

1. **Not Artificial General Intelligence (AGI):** `thrive` is a domain-embodied cognitive, sensorimotor, and self-determination breakthrough in 3D high-speed multi-agent physics (Rocket League), not a general language model or universal reasoner.
2. **Not Phenomenal Sentience:** Following Axiom `A1`, `CCS` measures an operational, falsifiable **state of self-determined control** (overriding immediate proxy gradients via self-model + identity prior), never subjective qualia.
3. **No Official Anti-Cheat / Online Matchmaking Bypass:** Live human testing occurs strictly in local `despair` matches, LAN/self-hosted `despair-server`, or sanctioned offline/private `RLBot v5` lobbies (`-rlbot`). `thrive` never interacts with Epic/Psyonix EAC or live ranked queues (`despair` `COMPATIBILITY_BOUNDARIES.md`).
4. **Single-GPU Realism:** Reaching full Slater/RLCS-world-champion strength on **one** RTX 3060 12 GB is aggressively ambitious; [`plan/02-training-curriculum-and-data.md`](plan/02-training-curriculum-and-data.md) and [`plan/04-roadmap-and-risk-register.md`](plan/04-roadmap-and-risk-register.md) provide honest wall-clock envelopes (weeks to months of continuous 3060 compute, dramatically compressed by 24-bot offline distillation + event-driven GPU simulation + EGGROLL) and explicit scale-out hooks for multi-GPU workstations if desired.

---

## 5. Architecture at a Glance

```mermaid
flowchart TD
    subgraph GPU["Single Desktop RTX 3060 12 GB (Full Rust + CUDA · 6.11 GiB Peak)"]
        SIM["thrive-sim\n4,096 Event-Driven 2v2 Arenas\nAnalytical Flight + TOI Calendar Queue + Contact Islands"]
        VIS["thrive-vision + thrive-obs\n110 deg FOV Frustum + Occlusion + OU Delay Ring\nX-Mirrored Entity-Set Tokens"]
        BRAIN["thrive-brain (6.2M Params · BF16 + PTX FlashAttn-2)\nEntity-Set Looped Transformer (K=1..12) + CfC Time Cells\nCerebellar Forward World Model + Dual Habit/Sovereign Heads"]
        CHOICE["thrive-choice (Axiom A1 · Mirror + Veto + CCS)\nZero-Leakage NeuralSelfMirror + ACC Conflict + CUSUM Craving\nSigned IdentityPrior + Unrewarded Veto + Rotated DoM Audit"]
        MOTOR["thrive-motor (SCAN Dual-Channel)\n13-Cont+Vision Hybrid -> Min-Jerk Stick + 8-12 Hz Tremor\nProfile::elite() vs Profile::machine() Control"]
        EVO["thrive-evo (3-Tier Evolution)\nCT-PPO (ADP GAE) + RePPO Soft-QD\nEGGROLL/LOO-ROLL Low-Rank ES + MO-MF-PBT + PFSP League"]
        MEM["thrive-memory + thrive-dusk\nBitemporal Episodic Store + PlayOrgans + Gollwitzer Intentions\n5-Phase GPU Sleep Consolidation + KS-1 Guard"]
        CORP["thrive-corpus (Zero-Pickle Safe Loader)\n23 Clean /home/yes/mech Bots + Human Replays"]
    end

    UI["thrive-ui (Monochrome Zero-Chroma OKLab Lowercase Rune UI)\nFloatable Draggable Minimizable Panels + Super+Alt+Arrow Workspaces\nwgpu 30.0.2 Headless 3D Inspector -> rune::Pixels"]
    RLBOT["thrive-interop\nFixedGridParityAdapter (120 Hz) -> despair / RLBot v5"]

    SIM -->|"Continuous Events (t_e, dt_e)"| VIS
    VIS --> BRAIN
    BRAIN --> CHOICE
    CHOICE -->|"Arbitrated Policy g_e & Veto"| MOTOR
    MOTOR -->|"Continuous Spline + Vision Events"| SIM
    BRAIN <--> MEM
    SIM -->|"Event Transitions"| EVO
    CORP -->|"Opponents & Offline Demos"| EVO
    EVO -->|"Weight/Genome Updates"| BRAIN
    MEM -->|"Dusk Replay & Drive Down-Scaling"| EVO
    SIM -.->|"Read-Only Telemetry Snapshot"| UI
    CHOICE -.->|"Read-Only CCS / Craving / Veto"| UI
    SIM <-->|"120 Hz Parity Boundary"| RLBOT
```
