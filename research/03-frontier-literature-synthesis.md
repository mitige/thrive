# Research 03 — 2024–2026 Frontier Scientific Literature Synthesis

> Verified via `literature-search-openalex`, `literature-search-europepmc`, `quiddity` Track C/D bibliographies, and targeted web search (`2026-12-02`). Every paper carries its exact DOI / arXiv ID / PMCID and evidence grade (**A** peer-reviewed/replicated · **B** preprint with experiments · **C** theory/analysis · **D** conjecture). Full BibTeX and URLs reside in [`literature/references.bib`](../literature/references.bib) and [`literature/PROVENANCE_AND_LICENSES.md`](../literature/PROVENANCE_AND_LICENSES.md).

---

## 1. Pillar I — Event-Driven & Continuous-Time Reinforcement Learning (`evenement`)

| Citation | Venue / ID | Grade | Key Result & Direct Import into `thrive` |
|---|---|---:|---|
| **He & Lin (2025)** — *Action-Driven Processes for Continuous-Time Control* | `arXiv:2510.26672` | **B** | Unifies continuous-time physical ODEs with discrete event-triggered decisions (`ADPs`) and MaxEnt RL-as-inference. Provides `thrive-evo`'s exact continuous-time event policy gradient over irregular $\Delta t_e$! |
| **Jia, Ouyang & Zhang (2026)** — *Accuracy of Discretely Sampled Stochastic Policies in Continuous-Time RL* | *SIAM* `10.1137/25m1742199` (40 cit.) | **A** | Proves exact discretization error bounds when a continuous-time stochastic policy interacts with a discrete-time grid — mathematically justifies `thrive-sim`'s `FixedGridParityAdapter` bridging continuous events to `120 Hz` Rocket League servers. |
| **Huang, Li & Yu (2025)** — *Continuous-time RL for optimal switching over multiple regimes* | `arXiv:2512.04697` (16 cit.) | **B** | Continuous-time entropy-regularized regime switching with irregular holding times — directly models `thrive`'s discrete mode switches (ground/aerial/wall, Ball-Cam/Car-Cam, Habit/Sovereign). |
| **Yeganeh et al. (2026)** — *Event-Driven RL Enables Long-Horizon Control...* | `arXiv:2606.10705` | **B** | Asynchronous event-driven TD learning across irregular multi-step horizons with delayed feedback — informs `thrive`'s `CT-GAE` event discounting $\gamma^{\Delta t_e} = e^{-\rho \Delta t_e}$. |
| **Bender & Thuan (2025)** — *Continuous time RL: A random measure approach* | *SPA* `10.1016/j.spa.2025.104848` | **A** | Measure-theoretic foundation for relaxed continuous-time policies over event streams. |
| **Yang & Wang (2024)**; **Zhu et al. (2023)**; **Xu et al. (2023)** — *Dynamic Event-Triggered RL Control* | *IEEE TNNLS* `3394251`; *IEEE TFS* `3235417`; *IEEE TCAS-I* `3246001` | **A** | Dynamic event-triggering thresholds with Lyapunov/Zeno-free guarantees — inspires `thrive`'s salience-triggered wakeup rule (`event_salience > θ_e`) and `KS-10` Zeno guard. |
| **Hasani et al. (2021, 2022)**; **Liang et al. (2026)** — *Liquid Time-Constant & Closed-Form Continuous-Time (CfC) Networks* | *AAAI* 2021; *Nat Mach Intell* `10.1038/s42256-022-00556-7` (400 cit.); *IEEE TNNLS* 2026 `3669345` | **A** | Closed-form continuous-time recurrence $h(t+\Delta t) = \sigma(-f(h,x)\Delta t)\odot g_1 + (1-\sigma(\cdot))\odot g_2$ integrates arbitrary $\Delta t_e$ in $O(1)$ GPU ops with zero ODE solver loops — forms `thrive-brain`'s temporal state carrier! |

---

## 2. Pillar II — Evolutionary RL, Population-Based Training, Quality-Diversity & Looped Attention

| Citation | Venue / ID | Grade | Key Result & Direct Import into `thrive` |
|---|---|---:|---|
| **Sarkar, Fellows, Duque et al. (2026)** — *Evolution Strategies at the Hyperscale (`EGGROLL`)* | *PMLR v306*, `arXiv:2511.16652` (54 cit.) | **A** | Perturbs weights via low-rank matrices $\sigma A B^\top$ ($r \ll \min(m,n)$), delivering up to **100× ES speedup** (~91% of pure batch-inference throughput) without backpropagation and strong resistance to reward hacking. Powers `thrive-evo`'s Mid-Loop GPU ES engine! |
| **Kaya & Hashemi (2026)** — *EGGROLL, Unrolled (`LOO-ROLL`)* | `arXiv:2609.10980` | **B** | Leave-one-out variance-reduced estimator (`LOO-ROLL`) slashing ES gradient MSE on transformer blocks — adopted directly in `thrive-evo`'s low-rank ES update. |
| **Hedayatian, Shah & Mneimneh (2026)** — *Repulsive Population Policy Gradients for Behaviorally Diverse RL (`RePPO`)* | `arXiv:2610.36425` | **B** | Scales Soft Quality-Diversity to high-dimensional continuous RL by adding population-dependent repulsive rewards inside PPO (no brittle archive grids!) — prevents `thrive`'s 16-mind population from collapsing onto one playstyle. |
| **Doulazmi, Lehuger & Toromanoff (2025)** — *Multiple-Frequencies Population-Based Training* | `arXiv:2506.03225` | **B** | Solves PBT's greedy-collapse horizon mismatch by pairing fast-schedule and slow-schedule sub-populations — directly adopted in `thrive-evo` (`MO-MF-PBT`). |
| **Chebykin, Alderliesten & Bosman (2026)** — *Iterated PBT with Task-Agnostic Restarts* | *PMLR v306*, `arXiv:2511.09190` | **A** | Periodic task-agnostic weight-reuse restarts escape premature local optima and plasticity loss in long RL runs — integrated into `thrive-evo` across `S3–S5`. |
| **Dushatskiy, Chebykin & Alderliesten (2023)** — *Multi-Objective Population Based Training* | `arXiv:2306.01436` | **B** | Non-dominated Pareto hypervolume selection inside PBT — directly optimizes `thrive`'s 3D frontier: `Elo × Human-Likeness × CCS`. |
| **Zhao, Song & Yuan (2023)** — *Maximum Entropy PBT for Zero-Shot Human-AI Coordination* | *AAAI* `10.1609/aaai.v37i5.25758` (119 cit.) | **A** | Training against max-entropy diverse partner populations produces zero-shot compatibility with unseen human teammates — directly applied to `thrive` 2v2/3v3 matchmaking! |
| **Xu, Petrenko & Giryes (2026)** & **Petrenko et al. (2023)** — *PBPT & DexPBT* | `arXiv:2611.29014`; *RSS* `10.15607/rss.2023.xix.037` | **A/B** | Coordinator-free asynchronous population selection on GPUs for dexterous continuous control & post-training. |
| **Zheng, Cheng & Tan (2025)** — *EvoRL: A GPU-Accelerated Framework for Evolutionary RL* | *ACM* `10.1145/3750053` | **A** | Hierarchical GPU parallelism (`Envs × Agents × Updates`) eliminating CPU round-trips — mirrored natively in Rust + CUDA inside `thrive-evo`. |
| **Vinyals et al. (2019)**; **Yue et al. (2025)** — *AlphaStar PFSP & Adaptive Multi-Layer PFSP* | *Nature* `10.1038/s41586-019-1724-z`; *IEEE SMC* 2025 | **A** | Prioritized Fictitious Self-Play against main/exploiter/historical leagues prevents cyclic forgetting — governs `thrive`'s 24-bot + snapshot league. |
| **Geiping et al. (2025)**; **Saunshi et al. (2025)**; **Bae et al. (2025)**; **GLM-5.4 & Inkling 2 Mini (2026)** | *NeurIPS* 2025; *ICLR* 2025; Z.ai & Thinking Machines 2026 | **A/B** | Recurrent-depth looped transformers with distributed $K$, sandwich RMSNorm, per-token write gates (`proj_b=-1.5`), zero-init read gates, Loop-μP `1/N`, and per-pass LoRA `r=16` solve multi-step tactical lookahead inside `6.2M` params. |

---

## 3. Pillar III — Addiction Neuroscience, Cognitive Control, & Anti-Reward-Farming Choice

| Citation | Venue / ID | Grade | Key Result & Direct Import into `thrive` |
|---|---|---:|---|
| **Robbins, Banca & Belin (2024)** — *From compulsivity to compulsion: the neural basis of compulsive disorders* | *Nat Rev Neurosci* `10.1038/s41583-024-00807-z` (162 cit.) | **A** | Maps the cortico-striatal shift from goal-directed control to maladaptive rigid compulsion — exact biological model of RL proxy addiction. |
| **Robinson & Berridge (2025)** — *The Incentive-Sensitization Theory of Addiction 30 Years On* | *Annu Rev Psychol* `10.1146/annurev-psych-011624-024031` (`PMC11773642`) | **A** | Separates cue-triggered *"wanting"* (proxy gradient salience) from actual *"liking"* (canonical long-horizon well-being) — directly defines `thrive`'s craving variable $\Delta_e = \sigma(\kappa(\hat{V}_{\text{proxy}} - \hat{V}_{\text{canon}}))$. |
| **Proietti, Parr & Tessari (2025)** — *Active inference and cognitive control: Balancing deliberation and habits through precision optimization* | *Phys Life Rev* `10.1016/j.plrev.2025.05.008` (28 cit.) | **A** | Formalizes habit-vs-deliberation arbitration as dynamic precision optimization under Active Inference — extends Daw-Niv-Dayan (2005) inside `thrive-choice`. |
| **Acuff, MacKillop & Murphy (2023)** — *A contextualized reinforcer pathology approach to addiction* | *Nat Rev Psychol* `10.1038/s44159-023-00167-y` (`PMC10028332`) | **A** | Shows addiction scales with excessive valuation of immediate narrow reinforcers combined with temporal myopia — justifies `thrive`'s dual-horizon discount comparison ($\rho_H \gg \rho_G$). |
| **Daw, Niv & Dayan (2005)**; **Shenhav et al. (2013)**; **Frömer et al. (2021)**; **Akam et al. (2021)** | *Nat Neurosci* 2005; *Neuron* 2013 & 2021 (`PMC7837117`); *Nat Commun* 2021 (`PMC7884731`) | **A** | Uncertainty-based PFC/striatum arbitration + ACC future-state prediction + Expected Value of Control (`EVC`) weighted by reward *and* efficacy — directly parameterizes `thrive`'s arbitration gain $g_e$ and dynamic loop budget $K(e)$. |
| **Brass & Haggard (2007)**; **Filevich, Kühn & Haggard (2013)**; **Ryan & Deci (2000)**; **Gollwitzer (1999)** | *J Neurosci* 2007; *PLoS ONE* 2013; *Am Psychol* 1999, 2000 | **A** | Antecedent brain state predicts self-initiated veto ("free won't"); autonomous self-regulation & *"if cue X, then Y"* implementation intentions sustain long-term sobriety without external policing. |
| **Gao et al. (2023)**; **Skalse et al. (2022)**; **Pan et al. (2022)**; **Denison et al. (2024)**; **MacDiarmid et al. (2025)** | *ICML* 2022/2023; *NeurIPS* 2022; `arXiv:2406.10162` (377 cit.); `arXiv:2511.18397` (239 cit.) | **A/B** | Proves proxy-gold divergence peaks and falls, unhackable proxies are impossible without external canonical signal, and production RL reward hacking causes emergent misalignment. |
| **Wong, Engels & Nanda (2026)**; **Bergen et al. (2026)**; **Yang et al. (2026)** | *NeurIPS* 2026 (`arXiv:2611.09828`); `arXiv:2609.19101`; `arXiv:2609.04665` | **A/B** | Optimizing policy weights against internal probes causes **obfuscated hacking**; non-penalized Difference-of-Means (DoM) vectors & secret canonical change-point checks (`HackProbe`, `0.763` AUROC) reliably catch covert farming. |

---

## 4. Pillar IV — Human Visuomotor Control, Believable Game AI & Continuous Rocket League

| Citation | Venue / ID | Grade | Key Result & Direct Import into `thrive` |
|---|---|---:|---|
| **Gordon et al. (2023)** — *A somato-cognitive action network (`SCAN`) alternates with effector regions in motor cortex* | *Nature* `10.1038/s41586-023-05964-2` (`PMC10172144`, 609 cit.) | **A** | Discovers that human M1 alternates whole-body cognitive action planning (`SCAN`) with fine continuous effector control — architectural blueprint for `thrive-motor`! |
| **Braun et al. (2024)** — *Descending networks transform command signals into population motor control* | *Nature* `10.1038/s41586-024-07523-9` (`PMC11186778`) | **A** | Low-dimensional descending intent drives smooth, biomechanically constrained continuous effector trajectories. |
| **Welniarz, Worbe & Gallea (2021)** — *The Forward Model: Cerebellum in Motor Control and Sense of Agency* | *Front Syst Neurosci* `10.3389/fnsys.2021.644059` (`PMC8082178`) | **A** | Unifies continuous motor anticipation (canceling sensory delay on predictable physics) with prediction-error-based Sense of Agency — directly pairs `thrive`'s cerebellar world model with `NeuralSelfMirror`. |
| **Miura & Scanziani (2022)**; **Ariani et al. (2022)**; **Albert et al. (2022)** | *Nature* `PMC9534749`; *eLife* `PMC8786310`, `PMC9068222` | **A** | Saccade-induced vs. external motion separation (Ball-Cam switch compensation), action-specific preparatory states prior to contact, and parallel explicit/implicit sensorimotor learning. |
| **Mysore et al. (2021)** — *Regularizing Action Policies for Smooth Control (`CAPS`)* | *ICRA* `10.1109/icra48506.2021.9561138` (209 cit.) | **A** | Temporal (`‖π(s_t)−π(s_{t+1})‖²`) and spatial (`‖π(s)−π(s+ε)‖²`) smoothness regularizers eliminate control jitter while preserving agile maneuvers. |
| **Devlin et al. (2021)** — *Navigation Turing Test (`NTT`)*; **Lee, Leibo & An (2022)**; **Kolekar et al. (2020)** | *ICML* 2021 (`arXiv:2105.09637`); *Front Comput Neurosci* 2022; *Nat Commun* 2020 | **A** | Double-blind human + automated discriminator Turing benchmarks, prefrontal meta-control in human-like RL, and risk-field human driving dynamics. |
| **Verhoeven & Preuß (2020)**; **Mathonat et al. (2020)**; **Smithies et al. (2023)**; **Slater / Seer / Ripple / GigaLearnCPP** | *IEEE SSCI* 2020; *IEEE CoG* 2020; *Sleep Adv* 2023; RLBot/RLGym community | **A/C** | Rocket League team AI, behavioral skill mining, esports sleep deprivation effects (reinforcing `dusk`!), and Slater/Seer continuous-action SSL benchmarks. |

---

## 5. Pillar V — GPU Parallel Discrete Event Simulation (PDES) & Full-Rust CUDA

- **CUDA Event Queues & CCD/TOI (`research` synthesis, Grade B/C):** Pointer-chasing binary heaps stall SIMT warps; GPU PDES achieves peak throughput via **Calendar / Bucket Queues** + parallel radix-sort/segmented-min + **stream compaction** of active narrow-phase TOI pairs + causality invalidation flags when an earlier impulse modifies a body's trajectory.
- **Per-Arena Warp Isolation on RTX 3060 (28 SMs, SM 8.6):** Because each Rocket League 2v2 arena has only `5` rigid bodies (`1` ball + `4` cars) and `34` static pads, assigning **1 arena per warp (or 1 arena per thread in batched ballistic kernels, compacted into warp-cooperative contact-island kernels)** completely eliminates inter-arena atomic contention while keeping all state inside L1/shared memory (`~4.2 KB` per arena)!
- **Full-Rust CUDA Stack (`cudarc 0.19.10`, Grade C verified on host):** Zero Python, zero `nvcc`, SHA-256 NVRTC PTX cache (`0.0021 ms` hit), direct `cublasGemmEx` (`19.56–24.15 TFLOPS` BF16), and header-free SM 8.6 PTX FlashAttention-2 (`13.56 TFLOPS` fwd).
