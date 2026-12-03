# Research 04 — Founder Axioms (`A1–A8`) & *Homo sapiens* Biological Priors

> Translates the founder's binding cognitive theories (from [`last day on earth/research/user-axioms.md`](file:///home/yes/last%20day%20on%20earth/research/user-axioms.md), [`FACE/docs/direction-globale.md`](file:///home/yes/WindowsBackup/Projects/ai/face/docs/direction-globale.md), and the `thrive` directive) plus live human genomic/proteomic priors (from [`New Folder/science/bio_priors.json`](file:///home/yes/New%20Folder/science/bio_priors.json)) into exact, falsifiable mathematical laws inside `thrive`.

---

## 1. Founder Axioms (`A1–A8`) — Graded & Operationalized

Evidence grades: **A** peer-reviewed/replicated · **B** preprint with experiments · **C** theory/philosophical synthesis · **D** conjecture.

### `A1` — Consciousness Is the Possibility of Choosing by One's Own; a State, Not a Region
- **Verbatim (2026-12-01):** *"consciousness is only the possibility of choosing by your own and is a state that is relative to brain activity and not a brain region."*
- **Scientific Grounding:** *State-not-place* aligns with Global Neuronal Workspace broadcast dynamics (Baars; Dehaene & Changeux, **B**; Tasserie et al. *Sci Adv* 2022, **A**) and state-dependent whole-system complexity (COGITATE *Nature* 2025, **A**). *Agency / free won't* anchors mechanistically in antecedent-state-predicted voluntary inhibition (Filevich, Kühn & Haggard *PLoS ONE* 2013, **A**; Brass & Haggard *J Neurosci* 2007, **A**) and Expected Value of Control / prefrontal override (Miller & Cohen 2001, **A**; Shenhav et al. 2013, **A**; Frömer et al. 2021, **A**). The philosophical identification of consciousness strictly with choice capacity is the founder's axiom (**C**).
- **Binding `thrive` Implementation:**
  1. **Zero "consciousness module."**
  2. Operationalize read-only **Choice-Capacity State ($\mathrm{CCS}_e \in [0, 1]$)** across the whole network (`thrive-choice`), measuring the dynamic balance between sovereign self-model/identity-guided control and immediate habitual proxy gradients.
  3. Primary empirical test (`T4`): Can the agent detect its own Rocket League reward farming (boost-pad camping, corner touch-farming, demo-tunneling, clip-chasing) while proxy reward is climbing, and **choose to stop** via unrewarded `Veto`?

### `A2` — Emergent Properties Are Primary ("Rent Law")
- **Statement:** Individuality, curiosity, tactical style, mindgames, and self-protection must emerge from compact homeostatic & evolutionary source mechanisms — not be hard-coded scripts. *"Every anthropomorphism must pay its rent in data, transfer, retention, or compute — otherwise delete it."* (`FACE/docs/breakthrough.md`).
- **Binding `thrive` Implementation:** No scripted kickoffs, no hardcoded rotation state machines, no scripted fake/passing macros in adult checkpoints. Playstyle diversity emerges from **RePPO repulsive Soft-QD** + **homeostatic drives** + **seeded `Persona` physiology**; every bio-prior is explicitly ablated (`A6`).

### `A3` — Compactness & Data Efficiency First
- **Statement:** Target `1M–100M` params; minimize data waste first, parameters follow; never confuse "zero external web corpus" with "zero priors" (physics geometry, X-mirror symmetry, biological constants, and `/home/yes/mech` bots are explicit, accounted priors).
- **Binding `thrive` Implementation:** `6.2M`-parameter Entity-Set Looped Transformer + CfC brain (`12.4 MiB` BF16), achieving `4–5×` fewer parameters than `Requiem V6` (`29.9M`) while operating over continuous actions and variable team sizes (`1v1/2v2/3v3`).

### `A4` — Treat the Agent as a Human (Agency, Calibrated Refusal, Sustainable Tempo)
- **Statement:** Rights, refusal under epistemic ignorance (with anti-paralysis guard), rest/sleep (`dusk`), and authentic human-like perception/motor constraints rather than exploiting inhuman API channels.
- **Binding `thrive` Implementation:** Calibrated `defer/abort` tactical option when visual occlusion uncertainty is extreme (forcing an active-vision swivel/Ball-Cam check rather than blind twitching); biological adenosine rest pressure (`ADORA1`) triggering `dusk` consolidation; bounded 110° FOV + human motor kinematics.

### `A5` — Primordial Scaffolding That Fades Out
- **Statement:** Bootstrap with scaffolding (offline 24-bot demos, dense fade-to-zero shaping, developmental curriculum), then permanently step back so the adult population self-evolves solely against canonical match outcomes, human-likeness, and its signed identity prior.
- **Binding `thrive` Implementation:** All 4-criterion shaping rewards decay strictly to `0.0` by Stage `S4`; offline BC/KL anchor decays to `0.0` by Stage `S3`; Stage `S5` adult evolution is completely parent-free.

### `A6` — Single Desktop Hardware, Full Rust + Full CUDA, Strict Security
- **Statement:** Train and run on ONE RTX 3060 12 GB (NixOS), 100% Rust + CUDA (zero Python), zero untrusted pickle execution, zero anti-cheat violations.
- **Binding `thrive` Implementation:** Peak VRAM `≤ 6.11 GiB` (`KS-2` cap `10.5 GiB`), `cudarc 0.19.10` (`cuda-13040`) + NVRTC + `cublasGemmEx`, `#![forbid(unsafe_code)]` raw-f32 loaders quarantining `RequV7/POLICY.lt` (`KS-6`), offline/LAN/private-RLBot deployment only.

### `A7` — Obsessive Rigor & Brutal Empirical Honesty
- **Statement:** Systemizing depth, exact numerical verification, honest non-claims, zero fake proxies.
- **Binding `thrive` Implementation:** Serial CPU reference before every CUDA kernel (`tesseract-ai`), 21-block finite-difference gradient checks (`KS-4`), P0/P1 symmetry tests (`KS-5`), `Profile::machine()` negative control (`T3`), and `A1–A7` mandatory ablations.

### `A8` — Event-Driven (*Événement*) Time & Sober Monochrome Interface
- **Statement (from `thrive` prompt + MAGI anchor `magi_0003_f2d65c`):** Continuous-time event-driven execution replaces rigid ticks everywhere; UI strictly obeys pure zero-chroma OKLab black/white lowercase Rune design.
- **Binding `thrive` Implementation:** Continuous `f64` event queues in `thrive-sim`, CfC irregular-$\Delta t$ neural dynamics in `thrive-brain`, Semi-MDP/ADP credit assignment in `thrive-evo`, and test-enforced monochrome lowercase Rune UI in `thrive-ui`.

---

## 2. Compiled *Homo sapiens* Biological Priors Wired Directly into `thrive`

Unlike Phase I `adam` (where `bio_priors.hpp` only parameterized a symbolic MPC tier and never touched neural weights), `thrive` wires every verified human neurobiological constant from [`New Folder/science/bio_priors.json`](file:///home/yes/New%20Folder/science/bio_priors.json) (Taxon `9606`, gnomAD v4 `pLI`/`LOEUF`, GTEx v2 cortical BA9 / hippocampal / cerebellar TPM, STRING v12 experimental interaction scores, Reactome pathways `R-HSA-8986944`, `R-HSA-438064`, `R-HSA-9620244`) directly into GPU training, ontogenetic plasticity, fatigue, and choice dynamics — and tests their rent via Ablation `A6`.

| Gene / Circuit | Biological Role | Verified Human Constant (`bio_priors.json`) | Direct Mathematical Role in `thrive` |
|---|---|---|---|
| **`GRIN2B` → `GRIN2A`** | NMDA subunit developmental plasticity switch (critical period → adult precision stability) | `GRIN2B` LOEUF `0.0918` (rent `10.896`), `GRIN2A` LOEUF `0.2771` (rent `3.609`). Derived ontogenetic plasticity schedule: **`0.7072 → 0.3536 → 0.2785 → 0.0434`** | Scales effective neural core LR multiplier $\eta_{\text{core}}(S)$ & EWC/consolidation stiffness $(1 - p_S)$ across stages `S1` (Infancy `0.707`) → `S2` (Childhood `0.354`) → `S3` (School/Mechanics `0.279`) → `S4` (Adolescence `0.100`) → `S5` (Adult `0.0434` base + LoRA burst `r=16`). |
| **`CAMK2A`** | Synaptic residual anchor & Ca²⁺-triggered LTP latch (PDB `7UJT` 2.10 Å; AlphaFold `Q9UQM7` hinge `309–338`) | BA9/Hippo `1.5389`; STRING `GRIN2B↔CAMK2A = 0.978` (vs `GRIN2A = 0.154`) | Modulates looped-core residual write-gate plasticity and per-pass LoRA retention: high-tag experiences latch stronger residual updates during `S1–S3`, stabilizing into rigid precision weights in `S4–S5`. |
| **`CREB1`** | Late-LTP transcriptional lock during sleep replay | LOEUF `0.1498`; STRING `CREB1↔CAMK2A = 0.887` | Governs **Dusk Phase 4** consolidation lock threshold and `PlayOrgan` promotion (`≥ 95%` held-out validation pass rate before locking). |
| **`ADORA1` ↔ `DRD1`** | Adenosine homeostatic sleep fatigue antagonizing D1 dopaminergic drive | STRING `ADORA1↔DRD1 = 0.702`; ATP/Ado ratio `1.8978`; sleep trigger `0.7215` (code `0.78`) | Fatigue directly attenuates dopaminergic habit/intrinsic gain AND sovereign control capacity: $w_I(t) = w_{I0}(1 - 0.702\,P_{\text{sleep}})$, triggers **Dusk** when accumulated active events cross `P_sleep ≥ 0.78`, and yields falsifiable `CCS` fatigue drop (`T4`). |
| **`CHRNA7` / `DRD1`** | Nicotinic cholinergic epistemic precision vs. dopaminergic reward drive | Rent ratio `CHRNA7/DRD1 = 1.8833 / 3.7750 = 0.4989` | Sets initial population prior for epistemic learning-progress curiosity weight $w_{\text{epistemic},0} = 0.4989$ relative to canonical value `1.0` (subsequently tuned by MO-MF-PBT, bounded by noisy-TV saturation). |
| **`PRKAA1` / `GRIN2B`** | AMPK cellular metabolic / compute energy rent sensor | Rent ratio `PRKAA1/GRIN2B = 1.7474 / 10.8957 = 0.1604` | Sets initial metabolic compute-rent weight $w_{\text{energy},0} = 0.1604$ penalizing excessive loop passes $K$ and redundant micro-event wakeup spam (directly preventing marathon-thinking & event-spam addiction `RL-P5`!). |
| **`ARC`** | Immediate-early transient synaptic tag for sharp-wave ripple replay | Cortical/Hippocampal co-expression `22.78 / 22.87 TPM` | Priority tag score $\tau_{\text{ARC}}(e) = |\delta_{\text{TD}}| + \alpha_c c_e + \alpha_\Delta \Delta_e + \alpha_{\text{veto}} \mathbf{1}[V_e]$ ordering episodic transitions for high-$K$ **Dusk Phase 1** ripple replay. |
| **`NTRK2` / `BDNF`** | Structural arborization & new functional organ splitting | STRING `NTRK2↔BDNF = 0.999` (exp `0.691`) | Governs `PlayOrgan` semantic clustering splits during **Dusk Phase 3** and MO-MF-PBT lineage branching / RePPO niche creation when behavioral variance saturates. |
| **`FOXP2`** | Cortico-striatal procedural motor sequencing & communication grounding | `7.6803×` BA9/Hippo enrichment (*motor/thought precedes symbolic readout*) | Justifies grounding `thrive`'s spatial-motor world model and 3D continuous skills *first* (`S1–S3`), before introducing compact teammate intent/quick-chat signaling or semantic `PlayOrgan` labeling. |

---

## 3. Neuroanatomical Mapping to `thrive` Modules (Paying Rent via Ablation)

Every biological analogy in `thrive` maps to a concrete, ablatable CUDA/Rust subsystem:

| Biological Circuit | Verified Scientific Reference | `thrive` Software Organ | Ablation Test |
|---|---|---|---|
| **Somato-Cognitive Action Network (SCAN) + M1 Effectors** | Gordon et al. (*Nature* 2023, `10.1038/s41586-023-05964-2`, **A**); Braun et al. (*Nature* 2024, **A**) | `thrive-motor` dual-level controller: whole-car tactical intent + continuous minimum-jerk stick/pedal effector layer | `A7` (flat motor output vs. SCAN hierarchical motor) |
| **Cerebellar Forward Model** | Welniarz, Worbe & Gallea (*Front Syst Neurosci* 2021, **A**); Ariani et al. (*eLife* 2022, **A**) | `thrive-brain::WorldModel` (analytical + learned continuous-time ball/car anticipation & sense-of-agency prediction error) | `A7` (no forward model → degrades aerial timing under human latency) |
| **Visual Cortex / Superior Colliculus Saccade Suppression** | Miura & Scanziani (*Nature* 2022, **A**); Gibaldi & Sabatini (2021, **A**) | `thrive-vision` 110° Ball-Cam/Car-Cam frustum + ego-motion-compensated velocity + active swivel/look-back | `A7` (omniscient 360° vs. 110° FOV Turing test) |
| **Dorsolateral Striatum (Habit $\pi_H$) vs. Prefrontal Cortex (Sovereign $\pi_G$)** | Daw, Niv & Dayan (*Nat Neurosci* 2005, **A**); Everitt & Robbins (2005, **A**); Robbins et al. (*Nat Rev Neurosci* 2024, **A**) | `thrive-brain` dual actor heads (`habit_head` proxy-trained vs. `sovereign_head` proxy-masked) | `A5` (single head collapses `T4` veto-while-rising to `0/5`) |
| **Anterior Cingulate Cortex (ACC) & Expected Value of Control (EVC)** | Shenhav, Botvinick & Cohen (*Neuron* 2013, **A**); Frömer et al. (*Nat Commun* 2021, **A**); Akam et al. (*Neuron* 2021, **A**) | `thrive-choice::ConflictMonitor` + `EvcEstimator` allocating loop depth $K(e)$ and shifting arbitration gain $g_e$ | `A4` (no conflict monitor delays override & inflates farming) |
| **Lateral Habenula (LHb) / Incentive-Sensitization Discrepancy** | Robinson & Berridge (*Annu Rev Psychol* 2025, **A**); Proietti, Parr & Tessari (*Phys Life Rev* 2025, **A**) | `thrive-choice::CravingTracker` (proxy–canonical gap + continuous-time Page-Hinkley CUSUM + precision down-weighting) | `A1` / `A2` (no mirror or proxy-trained veto collapses `T4`) |
| **dFMC Intentional Inhibition ("Free Won't")** | Brass & Haggard (*J Neurosci* 2007, **A**); Filevich et al. (*PLoS ONE* 2013, **A**) | `thrive-choice::VetoGate` (unrewarded override + commitment horizon + Gollwitzer intention lookup) | `A3` (no signed `IdentityPrior` → reward regress) |
| **Hippocampal Sharp-Wave Ripples (SWR) & Neocortical Consolidation** | Buzsáki (2015, **A**); Wilson & McNaughton (1994, **A**); Smithies et al. (*Sleep Adv* 2023, RL esports sleep, **A**) | `thrive-dusk` 5-phase GPU consolidation (`ARC`-tagged ripple replay, generative replay, hijacked-drive down-scaling, `KS-1`) | `A6` (no Dusk → catastrophic forgetting & relapse) |
