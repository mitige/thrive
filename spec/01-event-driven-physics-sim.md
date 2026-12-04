# Spec 01 — `thrive-sim`: Event-Driven (*Événement*) Full-CUDA / Full-Rust Rocket League Physics

> Replaces fixed `120 Hz` tick-stepping with a **semigroup-exact Hybrid Continuous-Time Event-Driven Physics Engine**. The engine runs in two forms: a bit-exact serial CPU reference (`tesseract-ai` discipline) and a **4,096-arena GPU-resident CUDA engine** (`< 180 MiB` VRAM on RTX 3060 12 GB). Its verified constants, C1 arena SDF, and REA-validated mechanics are lifted directly from [`/home/yes/rlrust/crates/despair-physics/`](file:///home/yes/rlrust/crates/despair-physics).

---

## 1. Why Event-Driven (*Événement*) Beats Fixed Tick in Rocket League

In standard fixed-tick simulation (`despair-physics`, `RocketSim`, `RLGym`):
- Every match steps all 5 rigid bodies (`1` ball + `4` cars) and 34 boost pads every `8.333 ms` (`120 Hz`), even during a `600 ms` ballistic aerial pass where the ball obeys a closed-form ODE.
- Conversely, discrete `15 Hz` (`66.7 ms` = `8` ticks) policies miss `2–8 ms` mechanical windows (exact 4-wheel flip-reset contact, wavedash wheel-slam arrest, wall-cove transitions, pinch instants).
- Polling timers (`jump_time += dt`, `last_touch_tick`, `tick % 4`) leak step-size artifacts and couple physics resolution to cognitive decision cadence.

**The `thrive-sim` Paradigm:**
Time is continuous (`t: f64` seconds per match). The simulator advances from **event $e_n$ at $t_n$** to **event $e_{n+1}$ at $t_{n+1}$** via a per-arena **Priority Event Queue**:
1. **Ballistic Free Bodies** advance analytically across arbitrary intervals $\Delta t = t_{n+1} - t_n$ in **one $O(1)$ closed-form evaluation** (zero intermediate ticks!).
2. **Discrete Mode Transitions** (jump-min, jump-hold end, flip expiration, dodge Z-damp window, dodge torque end, boost min-burn, boost depletion, pad respawn, demo respawn, `ExtraForce` cooldown ready, motor spline inflection, cognitive salience trigger) fire at their **exact `f64` instants**.
3. **Swept Continuous Collision Detection (CCD)** computes exact **Time-of-Impact (TOI)** events via conservative advancement against the C1 arena SDF and car OBBs — zero tunneling, sub-millimeter flip-reset/pinch timing.
4. **Adaptive Contact Islands** integrate ONLY entities currently in surface/dribble/bump contact using semigroup-exact `exp(-k·Δt)` micro-steps bounded by local surface curvature (`R_cove / v`).

---

## 2. Canonical Physics Constants & Coordinate Basis (Inherited from `despair-physics`)

All constants match [`despair-physics/src/constants.rs`](file:///home/yes/rlrust/crates/despair-physics/src/constants.rs) and [`despair-physics/src/arena.rs`](file:///home/yes/rlrust/crates/despair-physics/src/arena.rs):

- **Coordinate frame:** Right-handed Z-up in Unreal Units (`100 uu = 1 m`): `+Z` up, `+Y` Orange goal (`+5120`), `-Y` Blue goal (`-5120`), `+X` Blue right (`+4096`). Column-major `Mat3 = [forward, left, up]`.
- **RLBot / RocketSim exact parity reflection (`thrive-math`):** `M = diag(-1, +1, +1)` for positions/velocities, `diag(+1, -1, -1)` for angular pseudovectors, `[M·fwd, M·(-left), M·up]` for rotation matrices, and pitch negation (`pitch_rl = -pitch_thrive`) at the interop boundary.
- **Gravity & Ball:** `g_z = -650.0 uu/s²`, Soccar `R_ball = 91.25 uu`, `m_ball = 30.0`, `k_drag = 0.0305 s⁻¹`, `v_max = 6000.0 uu/s`, `ω_max = 6.0 rad/s`, restitution `e = 0.60` (`0` if `v_impact < 35`), Coulomb `μ = 0.21`, solid-sphere tangential mass factor `2/7`, inertia factor `0.4 R`.
- **Car & Mechanics:** `m_car = 180.0`, `v_max = 2300.0`, `v_throttle_max = 1410.0`, `ω_max = 5.5 rad/s`, supersonic enter/exit/grace `2200 / 2100 / 1.0 s`, boost ground/air/burn/min `991.667 / 1058.333 / 33.333 s⁻¹ / 0.1 s`, jump immediate/accel/min/hold/flip-window `291.667 / 1458.333 / 0.025 s / 0.200 s / 1.250 s`, dodge deadzone/impulse/torque/pitchlock `0.5 / 500.0 / 0.65 s / +0.30 s`, dodge Z-damp `[0.15, 0.21]` (all Z) and `[0.21, 0.65]` (`v_z < 0`) at exact continuous rate `λ_zdamp = -120 · ln(0.65) = 51.6940 s⁻¹`, REA-verified linear flip cancel (`0x140e735f0`, `260 / 224 rad/s²`), sticky force `487.5` floor / `325.0` wall-ceiling, `RAY_HEADROOM = 24.0 uu`, `ExtraForce` cooldown `0.025 s` (`0.65` forward, `0.35` Z, `4600` max Δv).
- **Hitboxes & Arena:** All 6 official presets (`Octane`, `Dominus`, `Plank`, `Breakout`, `Hybrid`, `Merc`), exact C1-smooth perimeter SDF (`4096×5120×2044`, bevel `1152`, inscribed `256 uu` corner fillets + quarter-torus floor-wall & wall-ceiling coves, goal cavity `893×642.775×880`, post `R = 22.0`), 34 canonical boost pads (`z = 73` big `10s / R=208`, `z = 70` small `4s / R=144`, fixing `arena.rs:206`'s minor `3310 → 3308` Y typo), and 5 symmetric kickoff spawns.

---

## 3. Exact Semigroup-Invariant Continuous-Time Dynamics

Every fixed-tick Euler approximation cataloged in `despair-physics` is replaced with an exact continuous semigroup flow $\Phi(\Delta t_1 + \Delta t_2) = \Phi(\Delta t_2) \circ \Phi(\Delta t_1)$:

### 3.1 Analytical Free-Flight Ball (Closed-Form ODE)
With $k = 0.0305\text{ s}^{-1}$ and terminal velocity $\mathbf{v}_\infty = (0, 0, g_z / k)$:
$$\mathbf{v}(t + \Delta t) = \mathbf{v}_\infty + (\mathbf{v}(t) - \mathbf{v}_\infty) e^{-k \Delta t}$$
$$\mathbf{p}(t + \Delta t) = \mathbf{p}(t) + \mathbf{v}_\infty \Delta t + \frac{1 - e^{-k \Delta t}}{k}\big(\mathbf{v}(t) - \mathbf{v}_\infty\big)$$
$$\mathbf{R}(t + \Delta t) = \exp([\boldsymbol{\omega}(t)]_\times \Delta t)\,\mathbf{R}(t)$$
*(When speed hits `BALL_MAX_SPEED = 6000.0`, an analytic speed-cap clamp event triggers.)*

### 3.2 Analytical Airborne Car (Constant Control Segment)
Between motor-spline inflection events or dodge phase boundaries, an airborne car with constant local torque vector $\mathbf{a} = (a_x, a_y, a_z)$ and air damping $\mathbf{d} = (4.47, 2.796, 1.886)\text{ s}^{-1}$ evolves via:
$$\omega_i(\Delta t) = \frac{a_i}{d_i} + \left(\omega_{i,0} - \frac{a_i}{d_i}\right) e^{-d_i \Delta t} \quad (\text{clamped at } \|\boldsymbol{\omega}\| = 5.5\text{ rad/s})$$
Linear motion under gravity + boost/air-throttle thrust along $\mathbf{f}(t)$ is integrated via exact Rodrigues-midpoint quadrature (2-stage Magnus / Lie-group RK2) across free-flight sub-windows (`≤ 25 ms` when rotating rapidly, up to `250 ms` when coasting straight), preserving `< 0.1 uu` accuracy with `3–20×` fewer steps than `120 Hz`.

### 3.3 Exact Exponential Damping & Surface Alignment (Replacing Euler `1 - k·dt`)
Every damping term in `despair-physics/src/car.rs` becomes exact exponential decay:
- Lateral grip decay: $v_{\text{lat}} \leftarrow v_{\text{lat}} \cdot \exp(-26(1 - 0.88\,b_{\text{hb}})\,\Delta t)$
- Flip-cancel pitch damping (when `cancel < 0.05`): $\omega_y \leftarrow \omega_y \cdot \exp(-36\,\Delta t)$
- Dodge Z-damping (`t_flip ∈ [0.15, 0.21]` or `[0.21, 0.65] ∧ v_z < 0`): $v_z \leftarrow v_z \cdot \exp(-51.6940\,\Delta t)$
- Concave-wall surface alignment: exact continuous angular rate $\boldsymbol{\omega}_{\text{align}} = \alpha_{\text{align}}\,\theta\,\hat{\mathbf{u}}$ (eliminating `car.rs:480`'s `step_angle / dt` singularity as $\Delta t \to 0$).
- Continuous `ExtraForce` timer: `car.extra_force_ready_at: f64` (`t_hit + 0.025`), replacing integer `last_touch_tick`.

---

## 4. Event Taxonomy & Priority Calendar Queue

Every match maintains a compact, flat GPU-friendly event queue (capacity `64` active events per arena; zero heap allocation):

```rust
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum EventKind {
    // 1. Physics CCD / Swept TOI Events
    BallArenaToi        = 0,  // Ball sphere hits C1 arena SDF / goalpost
    CarBallToi          = 1,  // Car OBB or 4-wheel reset ray hits ball
    CarArenaToi         = 2,  // Airborne car chassis/wheels touch arena SDF
    CarCarToi           = 3,  // Car-car bump or supersonic demo TOI
    GoalPlaneCross      = 4,  // |ball.y| > 5120 + 91.25 inside goal mouth
    BoostPadEnter       = 5,  // Car cylinder enters active pad pickup radius

    // 2. Exact Scheduled Mechanics & World Timers (f64 timestamps)
    JumpMinEnd          = 10, // t_jump + 0.025s (0.62 -> 1.0 hold accel)
    JumpHoldEnd         = 11, // t_jump + 0.200s
    FlipWindowExpire    = 12, // t_release + 1.250s
    DodgeZDampStart     = 13, // t_dodge + 0.150s
    DodgeZDampEnd       = 14, // t_dodge + 0.210s
    DodgeTorqueEnd      = 15, // t_dodge + 0.650s
    FlipPitchlockEnd    = 16, // t_dodge + 0.950s
    BoostMinEnd         = 17, // t_boost + 0.100s
    BoostEmpty          = 18, // t_boost + boost / 33.3333s
    SupersonicGraceEnd  = 19, // t_sub2100 + 1.000s
    ExtraForceReady     = 20, // t_touch + 0.025s
    AutoFlipEnd         = 21, // t_autoflip + 0.480s
    PadRespawn          = 22, // t_pickup + 4.0s (small) | 10.0s (big)
    DemoRespawn         = 23, // t_demo + 3.000s
    MatchPhaseBoundary  = 24, // Kickoff countdown / regulation 0.0s / OT

    // 3. Adaptive Contact-Island & Cognitive/Motor Wakeup Events
    ContactIslandStep   = 30, // Adaptive micro-step (1..8.33ms) ONLY if body grounded/colliding
    MotorSplineKnot     = 31, // Continuous minimum-jerk stick/pedal target inflection
    CognitiveWakeup     = 32, // Salience-triggered brain inference (surprise / conflict / horizon)
    ExternalParitySync  = 33, // Optional 120Hz grid barrier (FixedGridParityAdapter / RLBot v5)
}

#[repr(C, align(16))]
#[derive(Copy, Clone, Debug)]
pub struct SimEvent {
    pub time: f64,        // Exact continuous simulation timestamp (seconds)
    pub generation: u32,  // Causality version counter (invalidates stale TOIs in O(1))
    pub kind: u8,         // EventKind
    pub actor_a: u8,      // Car index (0..5) or Ball (254) or Pad (0..33)
    pub actor_b: u8,      // Secondary entity / pad index
    pub flags: u8,
}
```

### 4.1 Causality Invalidation & Swept TOI (Zero Stale Collisions)
- Each rigid body $i \in \{0..5\}$ (ball + up to 5 cars) owns a monotonic `body_gen[i]: u32`.
- Whenever an impulse, jump, dodge, or motor control change alters body $i$'s trajectory, `body_gen[i] += 1`. Any popped TOI event whose `generation != body_gen[actor_a]` (or `actor_b`) is discarded in `O(1)` without scanning/deleting from the queue!
- **Conservative Advancement TOI (`thrive-kernels`):**
  - Ball-vs-Arena C1 SDF: given upper speed bound $v_{\max}$, step $t \leftarrow t + \frac{d_{\text{SDF}}(\mathbf{p}(t)) - R_{\text{ball}}}{v_{\max}}$; converges to `< 1e-3 uu` in `3–5` SDF evaluations!
  - Car-vs-Ball / Car-vs-Car OBB: conservative advancement using relative linear + rotational bounding velocity $v_{\text{rel}} = \|\mathbf{v}_i - \mathbf{v}_j\| + \|\boldsymbol{\omega}_i\| r_i + \|\boldsymbol{\omega}_j\| r_j$.

### 4.2 Adaptive Contact Islands & Zeno Livelock Guard (`KS-10`)
- Each car maintains a `ContactMode`: `Ballistic` (airborne, far from arena/ball), `FlatCruise` (4 wheels on flat floor, `|steer| < 0.02`, constant throttle — analytical 1D drive!), or `ActiveContact` (turning, climbing 256 uu coves, dribbling ball on hood, wavedashing, or colliding).
- `ActiveContact` schedules `ContactIslandStep` at adaptive step:
  $$\Delta t_{\text{island}} = \mathrm{clamp}\!\left(\min\!\left(\frac{R_{\text{local}}}{40\,\max(v, 100)},\; 0.008333\right),\; 0.001,\; 0.008333\right)$$
  giving `~2.7 ms` high-resolution steps when slamming into a `256 uu` wall cove at `2300 uu/s`, `8.33 ms` on flat turning, and **`0` contact steps** (`50–500 ms` analytical jumps!) whenever airborne!
- **Zeno Guard (`KS-10`):** If `> 16` consecutive collision events occur within `< 1e-5 s` (e.g., ball pinched tightly between two cars and a goalpost), the arena merges the bodies into a `1 ms` damped micro-contact island and increments a telemetry anomaly counter (aborting if `> 2,000` events/s persist).

---

## 5. GPU-Resident Execution Layout (4,096 Arenas on RTX 3060 12 GB)

- **Structure-of-Arrays (SoA) Arena Memory (`~4.2 KB` per 2v2 arena):**
  - `4,096` concurrent 2v2 arenas = **`17.2 MiB`** state + **`64 MiB`** flat 64-slot priority event queues + **`96 MiB`** analytical ball-prediction & perception-delay rings = **`~177 MiB` total VRAM**.
- **Warp-Compacted Event Wavefront (Zero Warp-Divergence Collapse):**
  1. **Kernel 1 (`pop_and_advance_ballistic`):** 1 thread per arena pops the minimum valid `SimEvent` (`time <= t_horizon`), discards stale generations, and advances all non-contact bodies analytically to `e.time` (coalesced SoA loads).
  2. **Kernel 2 (`stream_compact_by_kind`):** Warp-ballot / CUB-style prefix sum compacts active arenas into dense worklists: `[ToiCollisionList, MechanicsTimerList, ContactIslandList, CognitiveWakeupList]`.
  3. **Kernel 3 (`resolve_collisions_and_islands`):** Processes compacted homogeneous lists with zero warp divergence, resolves impulses / 4-wheel flip resets / `ExtraForce` / wavedash arrests, bumps `body_gen`, and schedules new TOI/timer events.
  4. **Kernel 4 (`emit_cognitive_batch`):** Arenas hitting `CognitiveWakeup` emit compacted entity-token tensors directly into `thrive-brain`'s GPU inference arena — **zero CPU-GPU roundtrip**!
- **Target Throughput (`T1`):** Because ballistic flight skips 6–60 ticks per event and `4,096` arenas saturate all 28 SMs of the RTX 3060, `thrive-sim` targets **`≥ 1.2M` agent-events/s** (`≥ 3.5×` fewer physics integrations than 120 Hz on aerial plays, `> 100×` faster than single-threaded CPU `despair-physics`).

---

## 6. Exact `120 Hz` Parity Adapter & Live RLBot v5 / `despair` Bridge

Two boundaries keep `thrive`'s event-driven brain compatible with official Rocket League physics (`120 Hz` servers) and `despair`:
1. **`FixedGridParityAdapter` (`KS-3` Verification):** Injects `ExternalParitySync` barriers at `t = k / 120.0` and verifies `< 1.0 uu` positional error and `< 0.5°` rotational error against `despair-physics` across 100 deterministic 10 s canonical test traces (kickoffs, wall climbs at `2300 uu/s`, ceiling drops, speedflips, 4-wheel flip resets, wavedashes, power shots, corner bounces).
2. **Live `RLBot v5` & `despair` Interop (`thrive-interop`):** Reuses [`despair-net/src/rlbot_flat.rs`](file:///home/yes/rlrust/crates/despair-net/src/rlbot_flat.rs) and [`rl_interop.rs`](file:///home/yes/rlrust/crates/despair-net/src/rl_interop.rs):
   - Ingests `120 Hz` `CorePacket::GamePacket` snapshots as `ExternalStateSync` events (with exact `rl_to_despair_vec`, `rl_pyr_to_despair_rot`, and `RL_TO_DESPAIR_BOOST_PAD` mapping).
   - Runs `thrive-brain` asynchronously at its own continuous event-triggered cadence on GPU (`< 0.4 ms` per wakeup!).
   - Samples `thrive-motor`'s continuous minimum-jerk spline onto each outgoing `InterfacePacket::PlayerInput` frame (negating `pitch`), satisfying `Jia, Ouyang & Zhang (SIAM 2026)` discrete-sampling error bounds.
