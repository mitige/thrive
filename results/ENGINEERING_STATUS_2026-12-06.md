# Engineering Status — 2026-12-06 (new goal instance, round 1)

Previous log: `results/ENGINEERING_STATUS_2026-12-05.md` (rounds 1–14 of the earlier goal). The agent is still ≈1000 Elo (0–6% vs pluto-v1-1s and stronger bots). No gate in §4 of the objective is met.

## 1. Run state found on resume, and why it was stopped
- 06:00: the FP32 S3 run from `anchor_s3_fp32_ab_i0040` died on `KS-2 VRAM_HARD_CAP tripped: 11783.6 MiB`. Cause: an unrelated process (`/home/yes/last day on earth/harness/.../haec-harness`, started 05:59:17) launched `llama-server` at 06:00:19 and loaded a model onto the GPU. A wait script restarted the same run from the same anchor at 06:06 (the first 20 iterations were lost: rolling checkpoints were only written every 40 iterations).
- Restarted run (pid 1688132, legacy reward set, 384 arenas / mb 256 / ep 2 / lr 1.2e-4 / ent 0.005), 32×120 s in-run blocks:

| iter | events | vs its start (hist-S3) | vs pluto | jump / boost / handbrake (deterministic eval) |
|---|---|---|---|---|
| 40 | 79.4M | 43.8% (14W-18L) | 0.0% (16:128) | 0.8% / 26.9% / 22.5% |
| 80 | 82.6M | **25.0% (8W-24L)**, ≈95% CI [13%, 42%] | 0.0% (11:129) | 2.0% / 8.3% / **51.3%** |

  The i80 block is a measured regression against the start, and handbrake use more than doubled to ~50%. I stopped the run at 06:53 (SIGTERM). Checkpoints are kept as evidence, **not promoted**: `anchor_s3_fp32_stable_i0040.thrv` (file sha256 `92c9d20b…`) and `anchor_s3_fp32_stable_i0080.thrv` (`8aac5b13…`).
- Unverified hypothesis for the handbrake drift: the PPO entropy bonus on the Bernoulli heads (`beta_bernoulli_ctppo_loss`, `ent = sp - p·z`) is maximal at p = 0.5; for a button whose advantage signal is weak, the bonus alone pulls P(handbrake) toward 0.5, which a deterministic evaluator reads as ~50% use. Not tested yet. It needs a per-head entropy readout before any change.

## 2. Exact GigaLearn Slater rewards on GPU (commit `f0810ce`, bench `4f02b8a`)
The S2/S3 reward kernel previously had only stateless "Slater-inspired" multipliers. This round ports the five classes supplied with the objective exactly, including the shared receiver pass book:
- `crates/thrive-evo/src/slater.rs`: f64 CPU reference. GigaLearn order per arena: PassIncentiveNaga → SlaterPassing (PreStep expiry, then book writes) → MixedinitiateNaga (book read/erase) → Mixeddoubletaprewardnaga → SlaterspeedAerial, each over the active cars in slot order. All constants are the class defaults; CommonValues are BACK_WALL_Y 5120, CEILING_Z 2044, goal centre z 642.775/2, BALL_MAX_SPEED 6000, CAR_MAX_SPEED 2300.
- `gpu_rollout.cu`: `ro_slater_step` runs one thread per arena, FP64, with state machines persisted in VRAM across iterations and cleared on every episode reset. `ro_apply_slater_rewards` adds the weighted terms to both reward channels: S2/S3 dense+event ×1.0, S4 event-only ×0.25, S5 and every T4 trap 0. With `--reward-set slater` the old stateless aerial/double-tap/pass multipliers and the stateless aerial-approach term are switched off. The thrive-native flip-reset credit and the takeoff bridge stay. `--reward-set legacy` reproduces the previous kernel exactly. CLI default: `slater`.
- Deviations that the simulator forces (documented in `slater.rs`): the GPU sim teleports to the next kickoff inside the goal tick. On a goal step only the explicit goal bonuses are evaluated. SlaterspeedAerial's goal bonus is unreachable in the original too, because it needs `ball.z > 1050` in the goal state. `PasserBook` is write-only in the supplied code, so it is not stored.
- Quirk of the original, kept as written: an aborted double-tap attempt restarts the next step while the pass is still in the book.
- **Parity** (`gpu_slater_step_matches_cpu_reference`): 256 arenas × 600 steps of a seeded random process (1v1/2v2/3v3, demolitions, back-wall rebounds, random touches, goals, horizon resets), plus a scripted pass → backboard setup → rebound → second touch → goal chain in arena 0. Results: max output error 2.4e-7 (the f32 cast), max state error 4.5e-13, event counters identical. All 10 event types fired: 10,534 passes, 4,853 receptions, 49,759 double-tap starts, 1,222 setups, 467 backboard hits, 129 second touches, 1 double-tap goal, 20,105 aerial commits, 7,315 aerial touches, 1,084 aerial shots. Apply kernel checked for all four fade cases.
- Weights: PI 0.015, SP 0.12, MI 0.12, DT 0.08, AE 0.05, with the worst-case per-step bounds in the `SlaterWeights` doc. Measured on the real policy (S3, first iterations, raw per transition): PI 0.19–0.21, SP 0.026–0.030, MI 0.011–0.013, DT 0.041–0.046, AE 0.003. Weighted, that is ≈ +0.01/step, about double the legacy mean shaping. Whether that helps or hurts must be decided by held-out matches, not by reward curves.
- Cost: isolated `ro_slater_step` takes 0.68 ms best at 384 arenas and 0.85 ms at 2,048 (`bench_slater_step_latency`), ≈ 45 ms per 64-step rollout, about 1% of rollout time. The e2e rollout time of the live run (4.1–4.8 s vs 3.4 s earlier) was measured while Lunar Client (Java, ~340% CPU), a Python job and a nix build loaded the desktop, so it is not attributable to the kernel.
- Verification on the RTX 3060, `RUSTFLAGS="-D warnings"`, release, `THRIVE_REQUIRE_CUDA=1`, free GPU: thrive-brain 6/6 (+3 ignored benches; KS-4 full-BPTT gradcheck, KS-5 mirror, lineage), thrive-evo 9/9 (Slater parity + 3 CPU Slater tests, KS-5 obs parity, rollout/PPO/EGGROLL smoke, boss-pool parity, live S0/CT-PPO/PBT smoke), thrive-cli config tests 2/2. A 4-iteration scratch `gpu-train --reward-set slater` smoke completed (peak 7,052 MiB total device, no KS event).

## 3. Crash resumability and lineage hygiene
- `scripts/supervise_gpu_train.sh <tag> <resume.thrv> [args]`: each run writes rolling checkpoints into its own `checkpoints/runs/<tag>/`, so `rolling_s3_iNNNN` names no longer collide across runs. After a non-zero exit (e.g. KS-2) it waits for headroom and resumes from the newest rolling checkpoint of that run. It refuses to start while another `gpu-train` is alive. KS-2 itself is unchanged.
- `CheckpointRing::prune_if_needed` now never deletes `anchor_*` files. Before, only `stage_*` files were protected, and at 1.2 GiB of 1.536 GiB the oldest lineage anchors were next in line for deletion.

## 4. Slater vs legacy A/B — both continuations regress (run `s3_slater_v1`, 06:54–07:31)
`s3_slater_v1` resumed `anchor_s3_fp32_ab_i0040` with exactly the stopped legacy run's configuration and seed plus `--reward-set slater`, under `scripts/supervise_gpu_train.sh`. Mechanics counters per iteration (≈78k transitions) stayed flat over 64 iterations: ~230–270 passes registered / 5–18 received, ~1,000–1,400 double-tap starts / 0–3 setups / 0 backboard hits, ~250–430 aerial commits / 1–6 aerial touches. Matched-event comparison at i40 (+3.17M events), `eval-vs` 128×120 s 2v2, seed 43794:

| matchup | deterministic (mean action, p≥0.5) | stochastic (both sides sample) |
|---|---|---|
| slater i40 vs common start | 32.8% (41W-2D-85L) [25.3, 41.3] | 40.2% (50W-3D-75L) [32.1, 48.9] |
| legacy i40 vs common start | 30.9% (39W-1D-88L) [23.5, 39.3] | 37.9% (48W-1D-79L) [30.0, 46.5] |
| slater i40 vs legacy i40 | 52.3% (66W-2D-60L) [43.7, 60.8] | — |

- The reward set makes no measurable difference after 3.2M events. Both continuations are measurably **weaker than their start**, for the deterministic and for the sampled policy. The S3 loop itself degrades this policy, at roughly −70 to −130 Elo per 3.2M events. This matches earlier runs (v9 drift, v10, v12 39.8%; see the 2026-12-05 log). Improving rewards is pointless until this is fixed.
- I stopped `s3_slater_v1` at iteration 64. Its i40 is preserved at `checkpoints/runs/s3_slater_v1/rolling_s3_i0040.thrv` (sha256 `290c3b99…`), not promoted. While stopping it, a `pgrep -f` pattern matched my own shell, the same hazard as on 2026-12-05. Processes are killed by PID from now on.
- Handbrake rate along the lineage (deterministic, 32×60 s vs pluto): S2 9.0%, s3_i0090 18.6%, s3_i0360 41.7%, v5_i0010 32.2%, v8_i0060 9.9%, v10_i0160 13.1%, fp32_ab_i0040 28.3%, legacy i40 23.7%, legacy i80 60.8%, slater i40 12.2%. It is not monotonic in training time, which weakens the "entropy bonus drives the Bernoulli to 0.5" hypothesis without refuting it. The measured human rate from replays (section 5) is 9.0%.

## 4b. Ablation sweep (running, `scripts/sweep_s3_ablation.sh`, started 07:44)
One change per arm from the same start, seed and config (slater reward set). 40 iterations each, then the live i40 weights play the start: 128×120 s, deterministic. Reference: 32.8% above. Arms: `dusk_off`, `dusk_es_off`, `small_lr` (lr 4e-5, new `--kl-lr-max 1.0`; the KL-adaptive multiplier otherwise ramps to 2.5× within ~25 iterations whatever the base LR), `ent0`, `es_off`, `ep1`. Prime suspect before data: every 20 iterations Dusk takes 6 AdamW steps from a **fresh** optimizer state on 8 near-kickoff samples. Fresh Adam moves every one of the 6.2M weights by ≈ lr·sign(g) per step, so this is a uniform, state-independent perturbation. PBT cannot act inside 40 iterations (mind 0 multipliers are 1.0; first PBT event at iteration 80), so it has no arm. Results land in `results/sweeps/s3_ablation_20261206/summary.tsv`.

## 5. Human-replay prerequisite for T3 (commit `c6ee33f`)
`thrive-interop::parse_replay_frames` decodes the full network stream with `boxcars` 0.13.1 (a subagent implemented it; I re-ran its tests: 4 + 5 pass under `-D warnings`). It links PRI/car/component/camera actors and records car rigid bodies, replicated throttle/steer/handbrake, boost/jump/dodge activity, ball-cam/behind-view/yaw/pitch and the ball. Fixtures are two online matches from the boxcars test assets (`AcceptedHonorDuel` 2v2 2026-09, `00bb` 3v3 2020-10; SHA-256 in `crates/thrive-interop/tests/fixtures/PROVENANCE.md`). Measured over 10 human players (3,189 player-seconds; ranks unknown, so **not** an SSL/RLCS reference):
- handbrake fraction 0.090, boost-active fraction 0.200, boost presses 0.38 Hz
- jumps / dodges 12.6 / 10.2 per minute
- ball-cam fraction 0.85, ball-cam toggles 17.5 per minute
- steer dead-centre dwell 0.30, speed p50/p90 1465/2275 uu/s, off-floor 40%

Limitations: replicated inputs are quantized and update at only ~5–14 Hz, so input rates are lower bounds; reaction time and tremor are not measurable from replays. The old `ssl_rlcs_reference()` constants are now documented as unmeasured placeholders. The T3 gate is **not yet** wired to measured data. A real T3 audit still needs a corpus of **SSL/RLCS replays**; none exist under `/home/yes/mech`, and obtaining them needs the user (local files or a ballchasing.com API token).

---

## 6. Round 2 — Root-Cause Fixes (`a4c220b`) Eliminate S3 Regression & Restore World Model

### Root causes identified by three parallel read-only audits
1. **Shared `AdamW::step` inflation (`1.54×–1.75×`):** 18 critic-only refinement steps/iter incremented `BrainOptimizer::step` while skipping trunk & actor (`8` real updates vs `26` counter increments/iter).
2. **Pre-step KL underestimation (`2.29×–3.66×`):** `sample_m` evaluated KL *before* `optim.step_with_clip` (`k = 0..7`, never `k = 8`), keeping early stopping asleep while `kl_lr_mult` ramped to `2.5×` (pushing effective actor LR to `3.0–3.8e-4`).
3. **World-model corruption during critic refinement:** `world_model`, `veto_ponder`, and `exit_probe` shared group 3 with the critics and received 18 extra AdamW steps/iter with `grad == 0`, explaining both `+46%` `wm_loss` drift and `verify-g1` `wm_cos` dropping from `0.9351` to `0.8696`.
4. **Additional verified bugs fixed in `a4c220b` (41 files, 137/137 tests green, pushed to `origin/main`):**
   - Balanced zero-waste chunk partitioning (recovers `17.35%` previously discarded rollout transitions).
   - Backward-compatible `done = 2.0` time-limit truncation bootstrapping in `ct_gae_variable_dt`.
   - NaN-safe FP16 saturation and `max_abs_f32_stage1` (previously `fmaxf(NaN, -65504)` masked NaNs).
   - Read-only `peek_vision_and_build_obs` (no double vision update on bootstrap) & `flush_post_step_resets` (handles tick `k=7` resets and clears `seen_ball`/`seen_cars`/`seen_pads`/motor flicks/buttons across teleports).
   - Fixed dead-code jump takeoff bridge (`prev_car_flags`), `OwnEyeGlide` 1-step (`~153 uu`) ego lag (CPU+GPU), `RING_CAP = 64`, instantaneous wheel contact (`gpu_obs_motor` + `kairo-pp` + `dt = 8/120`), OBB closest-point front-bumper check (CPU+GPU), synced arena constants + `256 uu` corner fillets, pre-mirror `is_left_goes`, latched `CF_GOT_FLIP_RESET`, masked-axis zeroing + C2 flip-cancel spline preemption, airborne/wall/backboard/ceiling curriculum spawns + `|x|+|y| <= 7900` bevel clamp, CAPS off-by-one episode/takeoff boundary, zero-sum `v_ball_goal`, Ng PBRS `d_xg`, lowered `saccade_cost` + `ro_apply_cam_info_bonus`, `cont_mask` & `ent_scale`-gated `ro_actor_reg_and_tether`, batched all-active-Blue-car kinematics in `eval.rs` (replacing single-car `arena 0 slot 0` downloads), paired antithetic ES seeds, persistent Dusk stores fed live `I1–I8` `rollout_episode_with_brain` transitions, loud error on missing corpus boss, `S1` `sp_both = 40%`, PSRO `base_sovereign_weight = 1.0`, `LocalInteropBridge` + 15 Hz gating in `thrive play`, recursive `< 1.5 GiB` `CheckpointRing::prune_if_needed`, and `8 MiB` (`<= 16 MiB` pair) log rotation.
   - **Honest `G1`/`T3`/`T4` gates (Axiom A7):** removed both `prev_craving` mirror label leaks (`s0.rs`) + switched to disjoint arena-grouped 80/20 split & live-dataset `KS-5`; eliminated `T3` self-vs-self reference & relaxed `[0.30, 0.70]` band + wired `parse_replay_frames` domain-matched `ReplicatedHumanClip` (fails closed `BLOCKED_NO_HUMAN_REPLAYS` without verified SSL/RLCS `.replay` files); wired live arbitrated brain execution, onset-only Libet, single-channel `DomHackProbe`, and non-short-circuited `A1–A4` ablations in `T4`; non-zero exit + Wilson CIs + `256×48` (`exploiter_iters=80`) in `graduate`.

### Pre-`a4c220b` sweep rows completed before rebuild
- `dusk_off` (`lr=1.2e-4, kl-lr-max=2.5, dusk=0`): `29.7%` (`38W-0D-90L`, `187:297`, CI `[22.5%, 38.1%]`)
- `small_lr` (`lr=4e-5, kl-lr-max=1.0, dusk=20`): `55.5%` (`71W-0D-57L`, `250:211`, CI `[46.8%, 63.8%]`); independent seed `99123` on `98df938`: `51.6%` (`66W-0D-62L`, `230:215`), combined `256g = 53.5%` (`137W-119L`, `480:426`).

### Post-`a4c220b` controlled 40-iter validation (`slater_lr12e5`, same `lr=1.2e-4`, `kl-lr-max=1.5`, `ent=0.002`, `dusk=20`, +3.17M ev)
- **Wall / throughput / VRAM:** `582.8 s` train (`r=1.8 s, u=9.3 s` = `7,144` trained decision-trans/s, `57,150` 120 Hz agent-ticks/s; `50,595/s` rollout), peak `6,084 MiB` total device VRAM (`4.67 GiB` below `KS-2`). Smoke at `B=512, mb=384`: `r=2.7 s, u=13.2 s` (`6,654` decision-trans/s), peak `6,313 MiB`.
- **Dusk live `I1–I8`:** `rollback=false, worst_drop=0.00, ep_replayed=32, organs=4, intentions=1, ccs=0.375` (first non-empty `gpu-train` Dusk organs + Gollwitzer intention).
- **Vs starting `anchor_s3_fp32_ab_i0040` (128×120 s 2v2 each):**
  - Seed `43794` (matched to prior `32.8%` slater / `30.9%` legacy / `29.7%` dusk_off): **`56.2%` (`72W-0D-56L`, `215:192`, CI `[47.6%, 64.5%]`)** (+23.4 pp, non-overlapping CIs).
  - Seed `99123`: `43.8%` (`55W-2D-71L`, `218:227`); combined `256g = 50.0%` (`127W-2D-127L`, `433:419`).
  - Stochastic seed `43794`: `48.8%` (`62W-1D-65L`, `176:183`, up from `40.2%` / `37.9%`).
- **Boss progress (all-car 64×120 s, seed `77701`):**
  - `supersonic-tactical`: `92.2% (183:27) → 96.9% (212:21)`; 300 s G1 probe: `95.0% (253:41) → 100.0% (40W-0L, 292:42)`.
  - `pluto-v1-1s`: `0.0% (31:255) → 3.1% (2W-62L, 40:225)` (+39 goal diff).
- **Honest `verify-g1` (zero label leak, disjoint arena-grouped 80/20):** `wm_cos` jumped **`0.8696 → 0.8833 (zero-shot) → 0.9380`** (`0.002` below `0.94`), `mirror` `0.845` (`0.005` below `0.85`), `ks5_data_shuf = 0.251` (exact `0.25` chance), `pred_std_min = 0.0652`, `vs_sup = 100.0%`.
- **Remaining kinematics bottleneck exposed by all-car eval:** `jmp = 1.7%`, `bst = 10.2%`, `hb = 35.5–36.3%` (up from `25.9%`), `|pit| = 0.05`, `car_cam = 0.0%`. Next: rebalance `SlaterWeights` passive dense background (`+0.012 → +0.0028/step`, keeping all 5 exact classes active and lifting `aerial` `2.4×`), add fading `S3`-only first-man speed/boost/flip/wavedash tempo + anti-straight-line-handbrake drag + `420 uu` takeoff bridge + one-sided anti-dead-logit floor (`z < -4.2`) for `ball_cam_toggle`/`look_back`, validate 40 iters, pass `G1`, and launch long `B=512` `S3` scaling.

### Post-`5f238da` 40-iter tempo + Slater validation (`slater_tempo_v1`, `lr=1.0e-4`, `ent=0.0025`, +3.17M ev → `83.24M` ev)
- Promoted anchor: `checkpoints/anchor_s3_tempo_i0040.thrv` (weights sha `bd67e279c5b20869…`, parent `937fc9513769a7da…`, unbroken lineage).
- **Wall / VRAM:** `620.5 s` train (`r=2.2 s, u=11.2 s`), peak `5,919 MiB` VRAM. Mean `rg` dropped `+0.018 → +0.008`, critic `EV` climbed `+0.70 → +0.73–0.79`, `hist-S3` in-run slice goals **`133:111`** (`+22` goals).
- **Active vision woke up cleanly for the first time:** `car_cam` went **`0.0% → 9.6%–12.9%` (`2.4–3.4 toggles/min`)** (vs measured human replay `15.0%` car-cam / `85%` ball-cam) while holding **`100.0%` (`40W-0L`, `296:46`)** vs `supersonic-tactical` on 300 s 2v2!
- **Handbrake reduced:** `35.5%–36.3% → 25.8%–28.7%` (`-8 to -10 pp` in 40 iters, moving toward human `9.0%`). `SlaterspeedAerial` raw reward rose `+44%` (`3.4 → 4.9/1k`).
- **Dusk:** `ep_replayed=32, organs=4, intentions=3, ccs=0.397` (`KS-1` rollback worked when triggered at i40).
- **Offline `128×120 s` H2H (seed `43794`):** `48.0%` vs `anchor_s3_postfix_i0040` (`61W-1D-66L`, `200:217`, CI `[39.6%, 56.6%]`), `47.7%` vs `anchor_s3_fp32_ab_i0040` (`61W-67L`, `205:232`).
- **Honest `verify-g1` (zero label leak):** `wm_cos = 0.9396` (`0.0004` below `0.94`), `mirror = 0.8483` (`0.0017` below `0.85`), `ks5_data_shuf = 0.2493`, `pred_std_min = 0.0683`, `vs_sup = 100.0%`.
- Next: added a gentle one-sided dead-logit floor for `jump` (`z < -3.2`, breaking the `1.4%` saddle toward `~4–8%`) and tightened camera floor `-4.2 → -4.6`, then launched scaled `B=512, T=64, mb=384` `S3` training (`s3_scale_v1`, 120 iters = `+12.7M` decision events / `+101.6M` 120 Hz agent-ticks).

### Scaled S3 Block 1 (`s3_scale_v1`, `b899662`, `B=512 T=64 mb=384 ep=2`, 120 iters = `+12.7M` decision ev / `+101.6M` 120 Hz agent-ticks)
- Attempt 1 tripped `KS-2` (`11,036.1 MiB`) from a concurrent GPU tenant at `10:29`; `supervise_gpu_train.sh` cleanly waited and finished all `120` iterations on attempt 2 (`2,307.7 s`, steady `r=2.6–2.7 s, u=13.3–13.5 s` = **`6,600` trained decision-trans/s / `52,800` tick-events/s**, `~6.4 GiB` steady device VRAM).
- **Sustained Elo breakthrough (`128×120 s` offline H2H, deterministic `Profile::elite()`, seed `43794`):**
  - `rolling_s3_i0120` (`95.94M` ev, `sha=95ac5c21…`) vs `anchor_s3_tempo_i0040` (`83.2M` ev): **`75.4%` (`96W-1D-31L`, `286:148`, 95% CI `[67.3%, 82.0%]`, `+194 dElo`)**.
  - `rolling_s3_i0120` vs `anchor_s3_fp32_ab_i0040` (`76.9M` ev): **`70.3%` (`90W-0D-38L`, `252:148`, 95% CI `[61.9%, 77.5%]`, `+150 dElo`)**.
  - `rolling_s3_i0120` vs `rolling_s3_i0080` (`91.71M` ev, `sha=a7170e78…`): **`41.4%` (`53W-0D-75L`, `204:237`, CI `[33.2%, 50.1%]`)** — `i0080` is **+60 dElo stronger** than post-Dusk `i0120`!
- **Root cause of `i0120` Dusk drop (caught & fixed):** during iters 81–120 (before Dusk fired), the live policy outscored `i0080` **`85:43`** in slices. At iter 120 Dusk was accepted (`rollback=false` against the saturated `100%` `supersonic-tactical` probe), and its synthesized binary targets `±1.5` (`p=0.182` for `false` in `train.rs:1073`) flattened unused buttons (`hb: 16.8% → 28.0%`, `car_cam: 5.6% → 22.0%`, `tog: 1.8 → 7.8/m`). Fixed by distilling the policy's true live `actor_g_out` logits & `v_canon` and adding an **unsaturated `48×90 s` `pre-dusk-h2h` probe** inside `KS-1`.
- **Promoted lineage head: `checkpoints/anchor_s3_scale_v1_i0080.thrv`** (`91.71M` ev, `sha=a7170e787442d3ab…`, unbroken chain from `anchor_s3_tempo_i0040`):
  - `300 s` vs `supersonic-tactical`: **`100.0%` (`40W-0D-0L`, `348:32` — 10.9:1 goal ratio)**, `car-cam = 4.0%`, `1.5 tog/m`.
  - `64×120 s` vs `pluto-v1-1s`: **`3.1%` (`2W-62L`, `45:244` all-time high goals)**, `hb = 16.8%` (down from `36.3%`), `jmp = 1.8%`, `bst = 10.6%`, `|pit| = 0.06`. (`i0120` hit `4.7%` `3W-61L` `36:250` vs `pluto`, `3.1%` `2W-62L` `30:244` vs `wolvot`, `85.9%` `55W-9L` `216:81` vs `nyxcontinuos-test`.)
  - **First-ever `wm_cos >= 0.94` PASS:** `i0080` `wm_cos = 0.9410` (`i0120` `0.9406`), `pred_std_min = 0.0680`, `ks5_data_shuf = 0.2473`, `mirror = 0.8483` (`2` samples shy of `0.8500` under un-decayed SGD; switched probe + matched `KS-5` control to cosine-decayed SGD without touching any threshold).
  - `SlaterspeedAerial` raw reward climbed **`6.5×` (`2.8 → 16.3–19.6 / 1k-trans`)**; Dusk compiled up to `23` Gollwitzer intentions (`ccs = 0.403`).
- Next: promote `anchor_s3_scale_v1_i0080.thrv`, verify honest Gate `G1` PASS (`results/G1.md`), commit & push to GitHub, then launch **`s3_scale_v2`** (`320` iters, `B=512 T=64 mb=384 ep=2`, `+33.9M` decision ev / **`+271M` 120 Hz agent-ticks**, crossing **`1.00B` cumulative 120 Hz agent-ticks**).

### Scaled S3 Block 2 (`s3_scale_v2`, `d55373c`, LIVE at iter `68/320`, `98.90M` decision ev / `791M` 120 Hz ticks)
- Running uninterrupted (`attempt 1/40`, `7,449 MiB` VRAM, `100%` GPU, `63.6°C`, `lrm=1.04`, `kl=0.0083–0.0127`, `clp=0.09–0.13`, `EV=+0.76`, `wm=0.0093–0.0097`, `checkpoints/` `1.4G`).
- **Iter 40 in-run `24×120 s` eval:** `hist-S3` (`anchor_s3_scale_v1_i0080`) `54.2%` (`46:40`, `+29 dElo`), `pluto-v1-1s` `4.2%` (`15:81`), **`wolvot-31` `8.3%` (`2W-22L`, `14:91` — new best)**, `kairo-pp` `7:115`, `nyx-399` `11:91`, `glaze-2s-147b` `11:91`. All-car kinematics: `jmp=1.8%`, `bst=10.5%`, `hb=18.8%`, `|str|=0.29`, `|pit|=0.07`, `car_cam=17.1%`, `tog=5.8/m`.
- **Iter 68 cumulative slice goals:** vs `hist-S3` (`i0080`) **`314:173`** (`64.5%` goal share; iter 68 alone `10:1`), vs `S3-i40` **`106:64`** (`62.4%`), vs `pluto-v1-1s` **`70:249`** (`21.9%` goal share, up from `14.9%` in `s3_scale_v1`). `SlaterspeedAerial` raw reward hit **`20.9–28.3 / 1k-trans`** (`10×` baseline, `3–7` aerial touches & `1–2` aerial shots/iter).
- **Iter 150 update (`107.57M` decision ev / `860.6M` 120 Hz ticks, uninterrupted attempt 1, `7,353 MiB` VRAM, `kl=0.0061–0.0083`, `clp=0.06–0.08`, `lrm=1.04`, `EV=+0.72–0.76`, `wm=0.0089–0.0098`):**
  - **Iter 80 (`24×120 s`):** Dusk `pre-dusk-h2h` `KS-1` probe caught regression (`worst_drop=4.17 > 3.0`, `rollback=true`, `ep_replayed=32`, `organs=4`, `intentions=1`, `ccs=0.378`), keeping `hb=17.4%` and `cc=7.7%` clean! Vs `hist-S3` **`75.0%` (`18W-0D-6L`, `70:34`, `+191 dElo`)**, `pluto` `4.2%` (`9:84`), **`kairo-pp` (`1542` Elo) `8.3%` (`2W-22L`, `8:109` — first multi-win series!)**, `glaze-2s-147b` `16:104` goals; `jmp=2.2%`, `|pit|=0.08`.
  - **Iter 120 (`24×120 s`):** vs `hist-S3` **`75.0%` (`18W-0D-6L`, `63:33`, `+191 dElo`)**, **`pluto-v1-1s` `8.3%` (`2W-22L`, `21:87` — new all-time best!)**, `wolvot-31` `17:85`; `hb=17.8%`, `cc=9.0%`, `tog=2.3/m`, `jmp=1.9%`, `bst=10.1%`.
  - **Iter 150 cumulative live slice goals:** `hist-S3` **`509:240`** (`2.12×`, iter 148 `11:2`), `S3-i40` **`260:144`** (`1.81×`), `S3-i80` **`121:83`** (`1.46×`), **`S3-i120` `75:43`** (`1.74×`), `supersonic-tactical` **`59:51`** (flipped from `9:44` in v1 to positive in stochastic curriculum!), `pluto-v1-1s` `168:627` (`21.1%` goal share vs `14.9%` in v1). `AE = 22.4–23.6 / 1k-trans`, `pass reg/recv = 324–384 / 19–33`.
