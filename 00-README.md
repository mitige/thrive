# thrive — Specification, Research, and Implementation Suite

> **what thrives, chooses.**
> **thrive** is a compact desktop-trainable brain with two simultaneous targets: **Slater-level SSL continuous-action Rocket League mastery** and **indistinguishable human-likeness**, running 100% in **Rust + CUDA** on a single **NVIDIA RTX 3060 12 GB**. This suite is its complete research synthesis, cognitive-evolutionary architecture, event-driven CUDA/Rust simulation specification, anti-addiction self-determination design, and monochrome Rune UI blueprint.

**Status:** Specification v1.0 (`2026-12-02`) · **Code mark:** `THRV` · **Target workspace:** `/home/yes/mech/thrive/` (spec only; implementation begins at Round `R00`).

---

## Reading Order

Read in this order to move from binding thesis and verified evidence to engineering specs and execution gates:

1. [`charter.md`](charter.md) — Thesis, four falsifiable breakthroughs (`T1–T4`), binding constraints, non-claims, and canonical naming.
2. [`research/04-user-axioms-and-bio-priors.md`](research/04-user-axioms-and-bio-priors.md) — Founder axioms (`A1–A8`) and *Homo sapiens* biological priors mapped directly to neural plasticity, fatigue, and arbitration.
3. [`research/01-local-research-synthesis.md`](research/01-local-research-synthesis.md) — Exhaustive synthesis of all prior local projects (`last day on earth`, `FACE`, `adam`, `faith`, `magi`, `MCLearn`, `rlrust`, `tesseract-ai`, `conscience-observatory`).
4. [`research/02-mech-bot-corpus-audit.md`](research/02-mech-bot-corpus-audit.md) — SHA-256 deduplicated audit of the 24 clean Rocket League bots in `/home/yes/mech/`, security quarantine of `RequV7/POLICY.lt`, and league/demonstration strategy.
5. [`research/03-frontier-literature-synthesis.md`](research/03-frontier-literature-synthesis.md) — 2024–2026 scientific frontier from OpenAlex, Europe PMC, and web research (graded **A/B/C/D**).
6. [`spec/01-event-driven-physics-sim.md`](spec/01-event-driven-physics-sim.md) — `thrive-sim`: Continuous-time event-driven (*événement*) GPU/Rust physics lifted from `rlrust` (`despair`) + `FixedGridParityAdapter`.
7. [`spec/02-cognitive-brain-and-attention.md`](spec/02-cognitive-brain-and-attention.md) — `thrive-brain`: Compact `6.2M`-param Entity-Set Looped Transformer + CfC continuous-time recurrence + bitemporal memory + 5-phase Dusk sleep.
8. [`spec/03-anti-addiction-and-choice.md`](spec/03-anti-addiction-and-choice.md) — `thrive-choice`: Autodetection of Rocket League reward farming/addiction and autonomous volitional choice to beat it (`I1–I8`, `CCS`, `RL-P1..P7`).
9. [`spec/04-evolutionary-pbt-es-league.md`](spec/04-evolutionary-pbt-es-league.md) — `thrive-evo`: Hybrid CT-PPO + RePPO Soft-QD + EGGROLL/LOO-ROLL Low-Rank GPU ES + Multi-Objective Multiple-Frequencies PBT + PFSP League.
10. [`spec/05-human-likeness-and-slater-mastery.md`](spec/05-human-likeness-and-slater-mastery.md) — `thrive-motor` & `thrive-vision`: Resolving the Slater-SSL vs. Humanest Pareto frontier (SCAN dual-channel anticipation, 110° FOV active vision, `faith` 5.0 kinematics).
11. [`spec/06-sober-rune-ui.md`](spec/06-sober-rune-ui.md) — `thrive-ui`: Monochrome zero-chroma OKLab lowercase Rune UI (`@ 4525bf1`) honoring MAGI user preferences.
12. [`plan/01-rust-cuda-implementation.md`](plan/01-rust-cuda-implementation.md) — 18-crate Rust + CUDA workspace, `cudarc 0.19.10` (`cuda-13040`, zero `nvcc`), SM 8.6 PTX FlashAttention-2, RTX 3060 12 GB VRAM budget (`6.11 GiB` peak), NixOS flake.
13. [`plan/02-training-curriculum-and-data.md`](plan/02-training-curriculum-and-data.md) — Ontogenetic stages (`S-1..S5`), 24-bot offline seeding, fade-to-zero rewards, Dusk schedule, RTX 3060 wall-clock plan.
14. [`plan/03-evaluation-benchmarks-and-killswitches.md`](plan/03-evaluation-benchmarks-and-killswitches.md) — Gates `G0–G6`, Rocket League Gaming Turing Test, `RL-P1..P7` addiction suite, ablations `A1–A7`, kill-switches `KS-1..KS-10`.
15. [`plan/04-roadmap-and-risk-register.md`](plan/04-roadmap-and-risk-register.md) — Rounds `R00–R40`, CPU-reference-first discipline, anti-shortcut rules, risk register, and ethics.
16. [`literature/references.bib`](literature/references.bib) & [`literature/PROVENANCE_AND_LICENSES.md`](literature/PROVENANCE_AND_LICENSES.md) — Complete verified BibTeX, source URLs, and API license notices.

---

## Complete Document Map

| Path | Subsystem / Scope | Primary Evidence Base |
|---|---|---|
| [`00-README.md`](00-README.md) | Master index, reading order, glossary | All tracks |
| [`charter.md`](charter.md) | Thesis, `T1–T4` breakthroughs, constraints, non-claims | Founder prompt + `last day on earth/charter.md` |
| [`research/01-local-research-synthesis.md`](research/01-local-research-synthesis.md) | Local cognition/ML/brain/RL/UI prior art & failures | `last day on earth`, `FACE`, `adam`, `faith`, `magi`, `MCLearn`, `rlrust`, `tesseract-ai` |
| [`research/02-mech-bot-corpus-audit.md`](research/02-mech-bot-corpus-audit.md) | 24-bot SHA-256 catalog, obs/action taxonomy, quarantine | `/home/yes/mech`, `/home/yes/Nyx`, `/home/yes/uhqbot` |
| [`research/03-frontier-literature-synthesis.md`](research/03-frontier-literature-synthesis.md) | 2024–2026 ML, neuroscience, motor, event-RL, GPU PDES | OpenAlex, Europe PMC, Web Search |
| [`research/04-user-axioms-and-bio-priors.md`](research/04-user-axioms-and-bio-priors.md) | Axioms `A1–A8` + *Homo sapiens* gnomAD/GTEx/STRING priors | `user-axioms.md`, `New Folder/science/bio_priors.json` |
| [`spec/01-event-driven-physics-sim.md`](spec/01-event-driven-physics-sim.md) | `thrive-sim`: Continuous-time event-driven CUDA/Rust physics | `despair-physics`, `despair-net`, GPU PDES / CCD-TOI |
| [`spec/02-cognitive-brain-and-attention.md`](spec/02-cognitive-brain-and-attention.md) | `thrive-brain` + `thrive-memory` + `thrive-dusk` | Looped Transformers, CfC, `NyxContinuos/test`, `marrow`, `magi` |
| [`spec/03-anti-addiction-and-choice.md`](spec/03-anti-addiction-and-choice.md) | `thrive-choice`: Addiction autodetection + volitional veto | `quiddity` Track D, Daw/Shenhav/Proietti/Berridge/Filevich |
| [`spec/04-evolutionary-pbt-es-league.md`](spec/04-evolutionary-pbt-es-league.md) | `thrive-evo`: CT-PPO + RePPO + EGGROLL + MO-MF-PBT + PFSP | Sarkar 2026, Kaya 2026, Hedayatian 2026, Doulazmi 2025, Chebykin 2026 |
| [`spec/05-human-likeness-and-slater-mastery.md`](spec/05-human-likeness-and-slater-mastery.md) | `thrive-motor` + `thrive-vision`: Slater skill × Humanest play | `faith` 5.0, `despair-camera`, Gordon 2023 SCAN, Welniarz 2021, CAPS |
| [`spec/06-sober-rune-ui.md`](spec/06-sober-rune-ui.md) | `thrive-ui`: Monochrome OKLab lowercase Rune desktop UI | MAGI memory `magi_0003_f2d65c`, `faith-console`, `despair-client` |
| [`plan/01-rust-cuda-implementation.md`](plan/01-rust-cuda-implementation.md) | 18-crate Rust/CUDA stack, kernels, VRAM, NixOS flake | `marrow` Track G & N00–N01 benchmarks, `rlrust/flake.nix` |
| [`plan/02-training-curriculum-and-data.md`](plan/02-training-curriculum-and-data.md) | Developmental stages `S-1..S5`, rewards, data, wall-clock | `developmental-stages.md`, `MCLearn` 4-criteria, 24-bot corpus |
| [`plan/03-evaluation-benchmarks-and-killswitches.md`](plan/03-evaluation-benchmarks-and-killswitches.md) | Gates `G0–G6`, Turing test, `RL-P1..P7`, `A1–A7`, `KS-1..KS-10` | `marrow-eval`, `faith/src/humanlike.rs`, Devlin 2021 NTT |
| [`plan/04-roadmap-and-risk-register.md`](plan/04-roadmap-and-risk-register.md) | Rounds `R00–R40`, anti-shortcut discipline, risks, ethics | `last day on earth/next-steps.md`, `risk-ethics.md` |
| [`literature/references.bib`](literature/references.bib) | Verified BibTeX citations with DOIs/arXiv/PMCIDs | OpenAlex, Europe PMC, `quiddity` |
| [`literature/PROVENANCE_AND_LICENSES.md`](literature/PROVENANCE_AND_LICENSES.md) | Source URLs, query provenance, API license notices | Science skills audit log |

---

## Glossary of Canonical Names

| Term | Meaning in `thrive` |
|---|---|
| **`thrive`** | The complete cognitive-evolutionary Rocket League AI research & engineering framework (`THRV`). |
| **`evenement`** | The continuous-time, priority-event-driven simulation, cognitive wakeup, action emission, and Semi-MDP learning paradigm replacing rigid fixed-tick polling. |
| **Slater-level** | Superhuman / RLCS-pro-beating Rocket League capability in 1v1, 2v2, and 3v3 via true continuous analog + binary control (benchmarked against Naga's Slater AI and top SSL human pros). |
| **SCAN Split** | Somato-Cognitive Action Network separation between zero-lag cerebellar anticipation of predictable Newtonian ball/car physics and biologically delayed visuomotor reaction (`85–135 ms`) to surprising opponent decisions. |
| **`mirror` + `veto`** | Prediction-only GPU `NeuralSelfMirror` ($M_{\text{self}}$, zero reward gradient) + unrewarded voluntary override ($V$, "free won't") enabling the agent to recognize harmful (*néfaste*) reward farming and **choose** to beat it. |
| **`CCS`** | Read-only **Choice-Capacity State** ($\mathrm{CCS}_e \in [0, 1]$) measuring the system's dynamic capacity for self-determined sovereign control over immediate habitual proxy gradients (Axiom `A1`). |
| **`dusk`** | 5-phase offline sleep consolidation epoch on live GPU weights (synaptic-tag replay, world-model replay, `PlayOrgan` & Gollwitzer intention compilation, hijacked-drive down-scaling, `KS-1` rollback guard). |
| **EGGROLL / RePPO / MO-MF-PBT** | The three-tier evolutionary engine: low-rank GPU Evolution Strategies (`EGGROLL` / `LOO-ROLL`), Repulsive Soft Quality-Diversity PPO (`RePPO`), and Multi-Objective Multiple-Frequencies Iterated Population-Based Training (`MO-MF-PBT`). |
| **`rune` UI** | Strict zero-chroma monochrome OKLab lowercase desktop UI (`anomalyco/rune @ 4525bf1`) with floatable, draggable, minimizable panels and `Super+Alt+Arrow` workspace carry. |

---

## Scientific Honesty Covenant

Nothing in `/home/yes/mech/thrive/` claims an unexecuted training result. Every scientific claim is graded **A** (peer-reviewed / replicated), **B** (preprint with empirical results), **C** (theory / analysis / engineering measurement), or **D** (conjecture). Every local baseline number — `24.15 TFLOPS` BF16 on this RTX 3060, `9.1 µs/tick` in `despair-physics`, `1397.48` 2v2 Elo for `glaze 2s`, `95.8–100%` winrates in `faith 5.0` — was directly verified on disk on `2026-12-02`. Every breakthrough `T1–T4` carries an explicit falsification gate and kill-switch.
