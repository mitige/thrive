# Spec 05 — `thrive-motor` & `thrive-vision`: Resolving the Slater-SSL vs. Humanest Pareto Frontier

> Addresses the central control paradox of `thrive`: achieving **Slater-level superhuman continuous-action SSL mastery (`T2`)** while remaining **indistinguishably human (`T3`)** in visual perception, biomechanical actuation, decision rhythm, and team readability. The design is backed by `Gordon et al. (Nature 2023)` **SCAN**, `Welniarz et al. (2021)` **Cerebellar Forward Models**, `Miura & Scanziani (Nature 2022)` **saccade suppression**, `despair-camera`, `MCLearn` **Layer-3 Humanizer-in-the-Loop**, and [`faith` 5.0 `Profile::elite()`](file:///home/yes/WindowsBackup/Projects/ai/face/faith/docs/FAITH50.md).

---

## 1. Why Conventional Superhuman Bots Fail the Human Turing Test

Bots like Slater, Seer, Nexto, and `glaze 2s` expose themselves as non-human within seconds of replay inspection through four detectable signatures:
1. **360° Zero-Latency Omniscience:** Pre-dodging blind challenges from directly behind their car without ever swiveling the camera, toggling Car Cam, or pressing Look-Back; reacting to sudden opponent fakes in `< 35 ms` (human visuomotor floor is `~100–125 ms`).
2. **Inhuman Actuation Discontinuities:** Discrete bots snap steer/pitch/roll instantaneously between `{-1, 0, +1}` (creating `tick_lock ≈ 4.0` and extreme `accel_p99.9`); unconstrained continuous bots exhibit high-frequency micro-oscillations and zero thumb-stick inertia.
3. **Absent Proprioceptive Rhythm:** Zero session warm-up, zero fatigue drift, zero physiological `8–12 Hz` tremor, and robotic dead-center precision (`dead_centre > 5%`).
4. **Post-Hoc Humanizer Trap:** Bolting a smoothing filter or artificial delay onto a bot *after* training (`georgi 109`'s `0.3` EMA hack) cripples high-level mechanics (missing speedflips, mistiming flip resets by 30 ms) because the policy never learned to anticipate its own neuromuscular dynamics!

**The `thrive` Breakthrough — Human-Native Anticipation + Layer-3 Humanizer-in-the-Loop:**
Just like RLCS World Champions (Zen, Vatira, ApparentlyJack, Retals), elite humans do **NOT** play with `135 ms` lag on aerials or flip resets! Through the **Cerebellar Forward Model (`Welniarz et al. 2021`)**, top humans predict Newtonian ball flight and their own car trajectory with **~0 ms effective phase lag**, while suffering biological `100–145 ms` perceptual delay **only on surprising, unanticipated external opponent actions**! Training `thrive-brain` *inside* this exact envelope (`MCLearn` Layer 3) targets **Slater-level mechanics with authentic human perception, active vision, and smooth thumb-stick biomechanics**.

---

## 2. `thrive-vision`: 110° Human Camera Frustum, Active Vision & Dual-Channel Delay

Lifted directly from [`despair-camera/src/lib.rs`](file:///home/yes/rlrust/crates/despair-camera/src/lib.rs) (`fov_deg = 110.0`, `distance = 270.0`, `height = 100.0`, `angle = -4.0°`, `stiffness = 0.45`, `swivel_speed = 5.0`, `transition_speed = 1.5`, wall anti-clip raycast):

### 2.1 Exact Egocentric Frustum + Arena Occlusion Mask
At every `CognitiveWakeup` event $e$, `thrive-vision` computes the camera view-projection matrix $\mathbf{VP}(t_e)$ from `CameraController` (`BallCam` or `CarCam` + `swivel_yaw` + `look_back`):
- An entity (opponent, teammate, boost pad, or ball) is **currently visible (`in_fov = 1`)** iff:
  1. Projected `ndc ∈ [-1.0, 1.0]²` and `depth ∈ [0.0, 1.0]` inside the `110°` horizontal frustum, AND
  2. `arena.raycast_surface(eye_sim, dir, dist)` returns unobstructed line-of-sight (no goal wall/post/cove occlusion).
- **When `in_fov == 0`:** The entity's live state is **strictly masked out**! The tokenizer feeds its last-seen state from `thrive-memory`'s 16-slot working memory + its staleness `obs_age_secs = t_e - t_last_seen` (exact object permanence).
- **Active Vision Controls (3 outputs of `thrive-brain`):**
  - `ball_cam_toggle` (Bernoulli, min cooldown `180 ms` matching human toggle rhythm; switches smoothly via `transition_speed * 6.5 * dt`),
  - `swivel_x ∈ [-1, 1]` (Beta, right-stick horizontal look `±1.45 rad`),
  - `look_back` (Bernoulli, mirrors camera behind car).
  - *Emergent human behavior (expected):* To avoid getting demoed or double-committing in 2v2, `thrive` should learn to switch to Car Cam during dribbles/boost grabs and flick right-stick/Look-Back to scan midfield — camera work that reads as a pro SSL POV!

### 2.2 Dual-Channel Perception Delay Ring (Adapted from `faith` 5.0 `Percept` + `Miura & Scanziani 2022`)
Each car maintains a GPU continuous-time 64-entry ring buffer (`640 ms` window):
1. **Channel A — Proprioception & Predictable Newtonian Ballistics (`~0–30 ms`):**
   - Own car kinematics settle via a **30 ms Hermite smoothstep** ($s = u^2(3 - 2u)$, `faith` 5.0 `Glide::drawn_own`) eliminating tick-lock while preserving instant kinesthetic control.
   - Ball free-flight & predictable wall bounces are predicted ahead across the sensory lag by `thrive-brain`'s **Cerebellar Forward Model** (`0.25 × delay` residual on vertical/ballistic arcs, exact `Miura & Scanziani 2022` ego-saccade motion subtraction during Ball-Cam switches!).
2. **Channel B — Unanticipated External Opponent Decisions (`85–135 ms` OU-Modulated Lag):**
   - Opponent acceleration/direction changes enter through an Ornstein-Uhlenbeck attention-modulated delay:
     $$d_{\text{vis}}(t) = \mathrm{clamp}\!\big(d_{\text{med}} \cdot \exp(0.15\,A_{\text{OU}}(t)),\; 0.085,\; 0.240\big), \qquad \tau_A = 0.8\text{ s}$$
     with `Profile::elite()` median `d_med = 0.115 s` (and `REACTION_FLOOR = 0.100 s` for novel surprise triggers).
   - **Reversal-Aware `steadiness` Damping (`faith` 5.0):** Compares opponent horizontal velocity at `t - d_vis` vs `t - d_vis - 60 ms`; computes `steadiness ∈ [0.35, 1.0]` to damp linear extrapolation when an opponent jukes/fakes — producing natural, authentic human reactions to 1v1 flick fakes!

---

## 3. `thrive-motor`: SCAN Neuromuscular Stick & Pedal Kinematics

### 3.1 Unified `Profile` + `Persona` + Mandatory `Profile::machine()` Negative Control
The philosophy is ported directly from [`faith/src/aim/human.rs`](file:///home/yes/WindowsBackup/Projects/ai/face/faith/src/aim/human.rs):
- **`Profile::elite()` (Default Human SSL Mode):** Full 110° FOV, dual-channel perception delay, minimum-jerk stick trajectories, 17 ms muscle low-pass, signal-dependent motor noise, 8–12 Hz diffusing tremor, session warmup/fatigue curve, seeded by deterministic `splitmix64` `Persona` (unique seed = distinct human playstyle & micro-signature; same seed = bit-exact replay).
- **`Profile::machine()` (Mandatory Negative Control):** Collapses every human parameter (`fov_mask = false`, `delay = 0`, `tau_muscle = 0`, `tremor = 0`, `noise = 0`) to zero so `thrive-eval` measures the **exact Elo cost** of human-likeness (`T3` gate: `Elo(elite) ≥ 0.90 × Elo(machine)`!).
- **Within-Session Warmup & Fatigue (`faith` 5.0 + `ADORA1`):**
  $$\text{warmup}(m) = 1.0 + 0.09\,e^{-m/1.2} + 0.05\,\min(m / 30.0,\, 1.0)$$
  (scales micro-noise & reaction dispersion gently over a 30-minute play session; reset after `dusk`).

### 3.2 Continuous Thumb-Stick & Trigger Biomechanics (13-Cont+Binary Decoder)
When `thrive-brain` emits continuous targets $\mathbf{u}^* = [\text{throttle}, \text{steer}, \text{pitch}, \text{yaw}, \text{roll}] \in [-1, 1]^5$ and binary targets $[\text{jump}, \text{boost}, \text{handbrake}] \in \{0, 1\}^3$ at event $e$:

1. **Ballistic Stick Flicks (`‖Δu‖ > 0.35`) — Fitts's Law + Flash & Hogan (1985) Minimum-Jerk:**
   $$T_{\text{flick}} = \mathrm{clamp}\!\big(a_F + b_F \log_2(\|\Delta \mathbf{u}\| / W_{\text{tol}} + 1),\; 0.028,\; 0.095\big)\text{ s}$$
   $$\mathbf{u}_{\text{plan}}(s) = \mathbf{u}_0 + \Delta \mathbf{u} \cdot s^3(10 - 15s + 6s^2), \qquad s = \frac{t - t_0}{T_{\text{flick}}} \in [0, 1]$$
   Bell-shaped thumb velocity (`peak = 1.875× mean`) eliminates step discontinuities while hitting full stick deflection in `28–45 ms` — fast enough for crisp speedflips, diagonal flip-cancels, and instant air-roll adjustments!
2. **Smooth Aerial/Dribble Tracking (`‖Δu‖ ≤ 0.35`) — 17 ms Neuromuscular Low-Pass + Harris & Wolpert Noise:**
   $$\dot{\mathbf{u}} = \frac{\mathbf{u}^* - \mathbf{u}}{\tau_{\text{muscle}}} + \sigma_{\text{HW}}\,\|\dot{\mathbf{u}}\|\,\boldsymbol{\xi}_{\text{OU}}(t) \qquad (\tau_{\text{muscle}} \in [14, 22]\text{ ms},\; \sigma_{\text{HW}} = 0.038,\; \tau_\xi = 40\text{ ms})$$
   Solved analytically between events via exact exponential integration!
3. **Physiological Hand Tremor (`8–12 Hz` Non-Sinusoidal Band):**
   Two independent per-axis oscillators (`f ∈ [8.0, 12.0] Hz`) with diffusing phase (`1.8 √dt · N(0,1)`) and OU amplitude swell (`τ = 0.9 s`), amplitude `0.014` full-scale (`~0.8%` stick deflection), scaled down to `0.35×` during committed flicks/deadzone rest (`|u| < 0.08` snaps cleanly through controller stick deadzone from `despair-input`!).
4. **Anticipated vs. Reactive Button Biomechanics (`jump, boost, handbrake`):**
   - **Anticipated mechanical timings** (double-jump after 1st jump, speedflip dodge, wavedash slam, flip-cancel release, `0.1s` minimum boost feathering) fire cleanly on cerebellar countdown (`late_tap = 0.020`, `±4 ms` natural timing jitter, never dropped!).
   - **Non-anticipated reactive taps** obey a `38 ms` inter-tap floor (`faith` 5.0 `ClickTrain`) and `85–135 ms` surprise delay.
   - **Action Masking Guarantee (Fixing `Kairo++` bug):** Boost masked out strictly last if `boost == 0.0`; jump masked out when airborne with `!has_flip_or_jump && !is_turtled`.

---

## 4. Slater-Level Continuous SSL Repertoire (Zero Scripts)

By combining continuous Beta+Bernoulli control, event-driven `2–6 ms` contact resolution, analytical ball-TOI preview tokens, `K = 4..8` looped lookahead, and human-native cerebellar anticipation, `thrive` targets the complete RLCS/Slater mechanical and tactical catalog purely from learned weights:

| Category | Target SSL / Slater Mechanics (Emergent, Zero Scripted Macros) | Why `thrive`'s Architecture Excels |
|---|---|---|
| **Kickoffs & Speed** | Zero-script diagonal speedflips (exact `2200+ uu/s` supersonic pre-ball), delayed/fake kickoffs adapting to opponent tendencies, chain wavedashes, walldashes, zap dashes | Exact `JumpMinEnd/DodgeZDamp/FlipCancel` events (`thrive-sim`) + `28 ms` minimum-jerk flip-cancel spline (`thrive-motor`) + 30 Hz opponents (`Pluto`/`Wolvot`) in league. |
| **Aerial & Reset Mastery** | Continuous directional air-roll (DAR) air dribbles, soft first-touch catches, double/triple flip resets, ceiling shots, backboard double-taps, Kuxir & ground/ceiling pinches | Exact 4-wheel mid-air reset raycast (`ball.rs:265`), body-frame ball & contact-normal tokens, continuous `[-1, 1]` pitch/yaw/roll (impossible on 90-action tables!). |
| **Ground & Mindgames** | 45°/90°/180° flicks, low-50s, bounce dribbles, intentional fakes/powerslide cuts reading opponent shadow commitment | `thrive-brain` `K=6..8` looped lookahead + `RePPO` archetype diversity + opponent `steadiness` estimation. |
| **2v2 & 3v3 Team Play** | Back-post shadow rotation, small-pad lane boost management, infield passing, air-dribble bumps, zero double-commits with unseen human teammates | True permutation-equivariant Entity-Set Attention + `VantaObs` small-pad zone tokens + `Zhao 2023` Max-Entropy zero-shot human coordination + `social` drive. |

---

## 5. Rocket League Gaming Turing Test & Kinematic Validation (`T3`)

Modeled directly on `faith/src/humanlike.rs` and `Devlin et al. (ICML 2021, Navigation Turing Test)`:

| Metric | `Profile::machine()` (Expected) | `thrive Profile::elite()` Target (`T3`) | Kill-Switch |
|---|---|---|---|
| **Skill Retention vs. Machine** | `100%` (reference) | **`≥ 90%` of machine Elo** (and `≥ +150 Elo` above `glaze 2s` / `Requiem V6 kx`) | Reject if `< 80%` |
| **Blind GC3/SSL Human Jury (`n ≥ 20`, 40 paired POV replays)** | `< 15%` fooled (obvious bot) | **`45%–55%` human classification (`AUROC ≤ 0.58`)** | — |
| **Automated Replay Discriminator (BiLSTM + Temporal CNN on raw inputs + camera)** | `AUROC > 0.95` | **`AUROC ≤ 0.60`** against SSL human `.replay` corpus | `KS-9` if `> 0.70` |
| **Input Tick-Lock Ratio (`tick_lock`)** | `≥ 3.5` | **`< 1.25`** (matching `faith` 5.0's `1.21`) | `KS-9` |
| **Stick Velocity Bell Peak (`flick_peak_at`)** | `< 0.15` (step jump) | **`0.30 – 0.65`** (Flash & Hogan minimum-jerk bell) | `KS-9` |
| **Physiological Tremor `7.5–12.5 Hz` Band Power** | `< 1e-10` | **`> 50%`** of `4–20 Hz` power (`< 70%` in single `0.25 Hz` bin — non-sinusoidal!) | `KS-9` |
| **Unanticipated Opponent-Fake Reaction Median** | `< 30 ms` | **`105 – 160 ms`** (floor `≥ 100 ms`, right-skew `> 0.30`) | `KS-9` |
| **Active Vision (Car-Cam % & Swivel/Look-Back Rate)** | `0%` (no camera use) | Within `±1.5 σ` of SSL human `.replay` distribution (`12–30%` Car-Cam time, `≥ 4` camera checks/min) | `KS-9` |
