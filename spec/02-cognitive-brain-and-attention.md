# Spec 02 — `thrive-brain`, `thrive-memory`, & `thrive-dusk`: Compact Event-Driven Entity-Looped Cognitive Architecture

> Specifies the **`6.2M`-parameter** compact cognitive substrate (`12.4 MiB` BF16 weights) that combines **true permutation-equivariant Entity-Set Attention**, **Closed-Form Continuous-Time (`CfC`) irregular-$\Delta t_e$ recurrence**, **Recurrent-Depth Looped Reasoning (`K = 1..12`)**, a **Cerebellar Forward World Model**, **Bitemporal Episodic/Working Memory**, and **5-Phase GPU `Dusk` Sleep Consolidation**.

---

## 1. Why a `6.2M` Entity-Set Looped + CfC Brain Beats `30M` Flat MLPs

Our corpus audit ([`research/02-mech-bot-corpus-audit.md`](../research/02-mech-bot-corpus-audit.md)) proved two decisive weaknesses in existing Rocket League bots:
1. **Flat MLPs waste capacity and samples:** `Requiem V6 kx` (`29.9M` params) and `147081285000 glaze 2s` (`7.7M`, `147B` steps) encode cars as fixed concatenated slots with no relational attention and no memory, requiring tens of billions of steps to learn symmetric 1v1/2v2/3v3 interactions.
2. **Flat "pseudo-attention" collapses:** Even `NyxContinuos/test` (`4.67M`) projects all 225 floats into a single `Q` and single `KV` token (`seq_len = 1`), collapsing cross-attention softmax identically to `[1.0]`.

**`thrive-brain` fixes all three walls simultaneously:**
- **True Entity-Set Tokenization (`N = 28` typed tokens):** Exact permutation equivariance across 1v1, 2v2, and 3v3 via validity masks and entity-type embeddings — a single brain masters all playlists.
- **Native Continuous-Time Recurrence (`CfC`, `Hasani et al. 2022`, `Liang et al. 2026`):** Integrates arbitrary inter-event intervals $\Delta t_e = t_e - t_{e-1}$ in $O(1)$ GPU ops, sustaining working memory of occluded opponents, pad respawn timers, and opponent tactical tendencies across variable gaps without fixed-tick assumptions.
- **Looped Iterative Deliberation (`K = 1..12` passes):** Re-reads entity tokens on later passes (`Inkling 2 Mini` re-grounding finding) with per-pass LoRA (`r = 16`) to bypass the `< 135M` strict-tying capacity floor (`MoR 2025`; verified on this host in `quiddity` `R04`), spending `K = 1..2` on cruise and `K = 6..12` on high-salience mechanics, 50/50 mindgames, or addiction conflict override!

---

## 2. Canonical Entity-Set Observation Tokenizer (`thrive-obs`)

### 2.1 Exact Dual-Symmetry Canonicalization (Fixing `obstnt.cpp` L139)
1. **Team Inversion (First):** If `ego.team == Orange`, rotate world XY by 180° (`x' = -x, y' = -y, z' = +z`) and reverse boost pad ordering so ego always attacks `+Y`.
2. **X-Mirror Canonicalization (Strictly Second, Post-Inversion!):** Let `mirror_x = (ball_pos_inv.x < 0.0)` (or `ego_pos_inv.x < 0.0` at kickoff) evaluated **strictly after** team inversion (fixing `obstnt.cpp`'s pre-inversion bug). Negate `x` of all positions/velocities/normals, negate `y` of angular velocities, apply `mirror_x_pad_map[34]`, and equivariantly negate `[steer, yaw, roll, swivel_x]` on the decoded motor output. Verified by `KS-5` (`|blue_wr - 0.50| ≤ 0.03` and bit-exact mirrored logits).

### 2.2 The 28 Entity Tokens (`d_model = 256`)

All tokens pass through type-specific Linear + RMSNorm encoders into $\mathbb{R}^{256}$ plus learned `EntityTypeEmbed` and continuous Fourier time-since-last-seen $\phi(\Delta t_{\text{obs}})$ (critical under 110° human FOV occlusion!):

| Group | Count | Valid Mask | Exact Features (Synthesized from `VantaObs v3.5` + `KairoObsV3` + `CoyoteObs`) |
|---|---:|---|---|
| **Ego Token** | `1` | Always `1` | World pos/vel (`6`), rot fwd/up (`6`), body ang-vel (`3`), speed (`1`), boost & $\sqrt{\text{boost}}$ (`2`), `on_ground`, `wheels_with_contact_avg`, `is_supersonic`, `handbrake_val` (`4`), full jump/flip/reset flags (`has_jumped`, `has_double_jumped`, `has_flipped`, `is_jumping`, `is_flipping`, `has_flip_reset`, `got_flip_reset`, `7`), exact continuous timers (`jump_t`, `air_t`, `flip_t`, `boost_hold_t`, `flip_dir(2)`, `6`), surface contact `(has_contact, n_x, n_y, n_z, is_wall)` (`5`), `prev_motor_spline` (`11`), active camera state `(ball_cam_blend, swivel_yaw, look_back)` (`3`), homeostatic 6-drive vector (`6`) → `60` floats. |
| **Ball + Analytical TOI Tokens** | `4` | Always `1` | Token 0: Current ball (world + ego body-frame pos/vel, spin, speed, `on_ground`, `last_touch` one-hot, threat-frame `danger_axis`/`lateral_axis` projections, visibility flag & obs age). Tokens 1–3: **Analytical exponential-drag future slices** at `t + 0.4s`, `t + 1.0s`, and **exact next-bounce TOI** `(pos, vel, surface_normal, Δt_toi)` directly from `thrive-sim`! |
| **Teammate Tokens** | `2` | `0/1` (0 in 1v1; Curriculum dropout in S2) | Per ally: last-seen world & ego-body pos/vel, fwd/up, boost estimate, `on_ground`, `is_supersonic`, `has_flip_reset`, `is_demoed`, `demo_timer`, `dist_to_ball`, `obs_age_secs` (memory staleness under 110° FOV!), `in_fov_flag`. |
| **Opponent Tokens** | `3` | `0/1` (sorted by threat/dist) | Same rich per-car features + estimated `reversal_steadiness` (from `thrive-vision` delay ring) + `obs_age_secs` + `in_fov_flag`. |
| **Big Boost Pad Tokens** | `6` | Always `1` | The 6 canonical big pads: ego body-frame pos, distance, continuous availability `1/(1 + timer/10.0)` (masked to memory estimate if out of FOV!), `obs_age_secs`. |
| **Small-Pad Zone Tokens** | `4` | Always `1` | 4 spatial pitch quadrants (own-left, own-right, opp-left, opp-right): `VantaObs`-style small-pad `max_influence`, `density`, nearest active small-pad body vector, mean estimated readiness. |
| **Global / Context Token** | `1` | Always `1` | Match score diff, time remaining / OT flag, `is_kickoff`, `is_left_goes`, team counts `(n_blue/3, n_orange/3)`, ball-to-own/opp-goal geometry (`8`), current event type one-hot + continuous `ln(1 + Δt_e / 0.01)` + current `CCS` / craving summary (non-leaking!). |
| **Working Memory Slots** | `7` | Dynamic | Top-7 retrieved slots from `thrive-memory`'s 16-slot latent working scratchpad + active Gollwitzer `ImplementationIntention` cue tokens (`thrive-choice`). |

**Total Sequence Length:** **`N = 28` tokens** (padded to `32` for warp-aligned SM 8.6 Tensor Core `m16n8k16` FlashAttention-2 — ZERO wasted padding overhead!).

---

## 3. Core Neural Architecture & Exact `6.2M` Parameter Budget

### 3.1 Forward Dataflow (Per Event $e$ with Continuous Gap $\Delta t_e$)

```text
1. Entity Encoding:       E_0 = EncodeEntities(obs_e)                    # [B, 28, 256]
2. Prelude (2 layers):    H_pre = PRELUDE_2(E_0)                         # [B, 28, 256], full entity self-attn + SwiGLU
3. CfC Continuous-Time:   z_t = CfC_Cell(pool(H_pre), z_{t-1}, Δt_e)     # [B, 256], exact closed-form continuous ODE
   Memory Cross-Inject:   H = H_pre + W_z · z_t                          # Broadcast temporal state into entity tokens
4. Recurrent Looped Core (2 unique shared layers × K(e) passes, K ∈ [1..12]):
   m_0 = 0
   for k in 1..K(e):
       // Inkling 2 Mini zero-init read gate (re-reads prelude + prev pass message)
       H_in  = ReadGate_k(H, m_{k-1}, H_pre)
       // 2-layer 4-norm Sandwich RMSNorm + GQA (8/4, Dh=32) + SwiGLU (d_ff=768) + per-pass LoRA (r=16)
       H_raw = LOOP_BLOCK_2(H_in, LoRA_k)
       // GLM-5.4 per-token write gate (proj_b = -1.5 -> β_0 ≈ 0.18) + Loop-μP 1/sqrt(K_bar) scaling
       β_k   = sigmoid(W_write · RMSNorm(H_raw) - 1.5)
       H     = H + β_k ⊙ (H_raw - H)
       m_k   = [RMSNorm(H_pre), RMSNorm(H)]
       // Adaptive EVC / KL early exit (only after K_min(e))
       if k >= K_min(e) && KL(readout_probe(H_k) || readout_probe(H_{k-1})) < 5e-4: break
5. Coda (1 layer):        H_out = CODA_1(H)                              # [B, 28, 256]
                          h_ego = H_out[:, 0, :] ⊕ z_t                   # [B, 512] final latent state
6. Specialized Heads:
   - Habit Actor π_H(h_ego)           -> 13-cont+binary + 3 active-vision params (proxy-trained)
   - Sovereign Actor π_G(h_ego)       -> 13-cont+binary + 3 active-vision params (proxy-MASKED!)
   - Dual Critics V_proxy, V_canon    -> 2 distributional C51/HL-Gauss value heads (separate horizons ρ_H >> ρ_G)
   - Cerebellar Forward World Model   -> predicts (Δball, Δego, Δopps, next_event_Δt) at arbitrary Δt
   - Prediction-Only Mirror M_self    -> zero reward gradient! (see Spec 03)
   - Unrewarded Veto Logit & Ponder   -> free won't + loop continuation gate
```

### 3.2 Closed-Form Continuous-Time (`CfC`) Recurrence Equation
Following `Hasani et al. (Nat Mach Intell 2022)` and `Liang et al. (IEEE TNNLS 2026)`, `z_t ∈ ℝ^{256}` updates across any irregular event duration $\Delta t_e \in [10^{-4}\text{ s}, 5.0\text{ s}]$ with **zero numerical ODE substeps**:
$$\tau_e = \mathrm{softplus}(W_\tau [u_e, z_{t-1}] + b_\tau) + \tau_{\min}, \qquad \sigma_{\Delta t} = \sigma\!\big(-f_{\text{gate}}(u_e, z_{t-1}) \odot \Delta t_e / \tau_e\big)$$
$$z_t = \sigma_{\Delta t} \odot g_1(u_e, z_{t-1}) + (1 - \sigma_{\Delta t}) \odot g_2(u_e, z_{t-1})$$
- **Why this matters:** During a `3 ms` flip-reset contact burst, $\sigma_{\Delta t} \approx 0.5$ preserves sharp fast-timescale proprioception; across a `400 ms` occluded rotation, slow memory channels (`large τ`) retain opponent last-known trajectory while fast channels decay smoothly!

### 3.3 Exact Parameter Count Breakdown (`6.21M` Params = `12.42 MiB` BF16)

| Component | Dimensions / Layers | Params | BF16 Size |
|---|---|---:|---:|
| Entity Tokenizers + Type/Fourier Embeds | 8 entity encoders → `d = 256` | `0.18M` | `0.36 MiB` |
| Prelude (`2` Transformer layers, `d=256, 8/4 GQA, d_ff=768`) | `2 × (QKV+O + SwiGLU + 4×RMSNorm)` | `1.58M` | `3.16 MiB` |
| CfC Continuous-Time Temporal Cell + Broadcast | `d_z = 256`, 3 gated projections | `0.46M` | `0.92 MiB` |
| Looped Core (`2` shared layers + GLM write gate + Inkling read gates) | `2` sandwich blocks + gates | `1.64M` | `3.28 MiB` |
| Per-Pass LoRA Bank (`K_max = 12`, rank `r = 16` on Q,V,O,FFN) | `12 × 2` layers × low-rank `A,B` | `0.79M` | `1.58 MiB` |
| Coda (`1` Transformer layer, `d=256, d_ff=768`) | Final relational integration | `0.79M` | `1.58 MiB` |
| Dual Actors (`π_H`, `π_G`) + Dual Critics (`V_proxy`, `V_canon`) | `512 → 256 → 16` (×2) + `512 → 256 → 51` (×2) | `0.56M` | `1.12 MiB` |
| Cerebellar Forward World Model + `NeuralSelfMirror` + Veto/Ponder | `512 → 256 → world_pred` + 32-d JL mirror | `0.21M` | `0.42 MiB` |
| **TOTAL (`thrive-brain`)** | **Effective depth up to `2 + 2×12 + 1 = 27` layers** | **`6.21M`** | **`12.42 MiB`** |

**Population Scaling Check:**
- `P = 16` independent active minds in BF16 inference weights = **`198.7 MiB` total VRAM**!
- Full FP32 AdamW state (`16 B/param`) for all `16` minds simultaneously = **`1,589.8 MiB` (`1.55 GiB`)**!

### 3.4 Dynamic Event-Triggered Cognitive Wakeup & Variable Loop Depth $K(e)$
The brain does **not** run at fixed `15 Hz` or `30 Hz`. `thrive-sim` triggers a `CognitiveWakeup` event for car $i$ whenever ANY of four conditions fires:
1. **Physics Salience Trigger:** Ball touch, flip-reset acquisition, surface contact transition (ground ↔ air ↔ wall ↔ ceiling), boost pickup/depletion, demo/respawn, or new opponent/ball entering 110° FOV.
2. **Prediction-Error Surprise Trigger (Cerebellar Forward Model):** Observed ball or opponent state deviates from the cerebellar forward model's prediction beyond threshold $\|\hat{x}_t - x_t\|_\Sigma > \theta_{\text{surprise}}$ (e.g., opponent fakes or changes direction!).
3. **Motor Spline Horizon Trigger:** Current continuous motor spline segment reaches its planned knot (`t_knot ∈ [25 ms, 120 ms]` — adaptive! Fast `25–33 ms` during close dribbles/aerial touches, relaxed `80–120 ms` during straight boost-lane cruise!).
4. **Internal Conflict / Craving Trigger:** `CravingTracker` CUSUM or ACC conflict monitor crosses threshold.

**EVC-Allocated Loop Depth $K(e)$ (`Shenhav 2013`, `Frömer 2021`):**
- Cruise / routine spline continuation: `K_min = 1`, `K_max = 3` (`~0.11 ms` GPU batch).
- High-salience physics / aerial / challenge / opponent surprise: `K_min = 3`, `K_max = 8` (`~0.29 ms`).
- Addiction conflict / craving alarm / veto deliberation: `K_min = 6`, `K_max = 12` (`~0.42 ms`).
- Training samples $K$ from Geiping's **log-normal-Poisson distribution** ($\sigma = 0.5$) around stage mean $\bar{K}(S)$ so the brain settles smoothly across all loop depths without fixed-$K$ cycling, and runs **exact full BPTT** across all executed passes (tiny `N=28` sequence makes full BPTT cheap and eliminates `quiddity` `R25–R40` prelude starvation!).

---

## 4. Bitemporal Memory (`thrive-memory`) & 5-Phase GPU Sleep (`thrive-dusk`)

### 4.1 Three-Tier Memory System (Inherited from `magi` + `marrow-memory`)
1. **16-Slot Latent Working Memory (`GPU-resident`, per car per match):** Fast-weight associative scratchpad updated via gated key-value write (`Schlag et al. 2021`) — maintains **object permanence** for occluded cars behind the 110° camera frustum, exact pad cooldowns since last glimpsed, and opponent kickoff/challenge tendencies within the match.
2. **Bitemporal Episodic Store (`events.jsonl` + GPU Priority Ring):** Every high-surprise, high-conflict, goal, or veto event is recorded with exact bi-temporal stamps (`valid_from`, `valid_until`, `tx_ingested`, `tx_superseded`, **supersede-never-delete**), `ARC` synaptic tag priority $\tau_{\text{ARC}}(e)$, and anti-competition MMR deduplication (`magi_0002_3cdef6`) with `"absent channel ≠ hidden prior"` simplex retrieval.
3. **Semantic `PlayOrgan` & Procedural `Intention` Store:** Distilled during `dusk`:
   - **`PlayOrgan`s:** Unnamed latent clusters of tactical situations (e.g., *backboard double-tap defense*, *2v2 infield passing window*, *low-boost shadow rotation*) tracking calibration states (`Believed → Applicable → Consolidated → Invalidated`).
   - **Gollwitzer `ImplementationIntention`s:** Cue-action sober override bindings (*"when craving cue X fires in situation Y, immediately inhibit habit π_H and execute sovereign routine Z"*), injected into Working Memory slots `5..7` whenever cosine similarity to the cue exceeds `0.78`.

### 4.2 Five-Phase GPU `Dusk` Sleep Consolidation (`thrive-dusk`)
Triggered automatically whenever adenosine homeostatic fatigue $P_{\text{sleep}} \ge 0.78$ (`ADORA1` prior; ~every `200` matches / `~15–20 min` of RTX 3060 training — echoed by `Smithies et al. 2023` on sleep deprivation in Rocket League!):
1. **Phase 1 — `ARC`-Tagged Sharp-Wave Ripple Replay (High $K = 10$):** Replays highest-$\tau_{\text{ARC}}$ episodes (goals conceded, missed flip resets, surprise opponent fakes, AND every vetoed reward-farming episode) through live GPU `thrive-brain` weights.
2. **Phase 2 — Cerebellar World-Model Generative Replay:** Rolls out counterfactual continuations from high-regret states inside `thrive-brain::WorldModel` (comparing what happened under habit $\pi_H$ vs. what sovereign $\pi_G$ achieves!).
3. **Phase 3 — `PlayOrgan` Distillation & Gollwitzer Reflection:** Runs GPU K-Means++ clustering to update/split `PlayOrgan`s (`NTRK2/BDNF` threshold) and compiles new `ImplementationIntention`s from every overcome addiction episode (`craving_peak >= 0.65 ∧ ΔV_canon <= 0`).
4. **Phase 4 — Hijacked-Drive Synaptic Down-Scaling & `KS-1`-Guarded GPU Consolidation:**
   - **Mandatory `reset_optimizer_state()`** (`quiddity` `R25–R40` lesson: wipes stale AdamW `v_t ≈ 1e-9` before consolidation to prevent `100×` update spikes!).
   - Snapshots live GPU BF16/FP32 weights (`snapshot_trainable`).
   - **Hijacked-Drive Extinction:** For any proxy shaping channel $j$ flagged as *néfaste* (repeated vetoed craving with $\Delta V_{\text{canon}} \le 0$), exponentially attenuates its habit-head weight $w_{\text{proxy}, j} \leftarrow 0.65\,w_{\text{proxy}, j}$ in that mind's genome!
   - Runs `6–12` consolidation gradient steps on live GPU weights + anchor evaluations.
   - **`KS-1` Atomic Guard:** Evaluates frozen skill & Turing probes; if **ANY** probe drops `> 3.0` Elo-normalized pts (or `> 3.0 pp`), atomically restores `snapshot_trainable` and logs a `KS-1` rollback event!
5. **Phase 5 — Bitemporal Archiving & Adenosine Reset:** Supersedes consolidated raw episodes (never deleting lineage), resets $P_{\text{sleep}} \leftarrow 0.0$, and resumes wakeful evolution.
