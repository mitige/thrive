# Spec 06 — `thrive-ui` & `thrive-render`: Sober Monochrome Lowercase OKLab Rune UI

> Strictly honors the founder's persistent UI anchor in MAGI memory (`magi_0003_f2d65c`: *"pure zero-chroma black and white oklab theme in light and dark modes, full lowercase everywhere, zero hero sections, zero status lines, zero double titles, zero eyebrow labels, zero panel meta, zero middle-dot separators, floatable draggable minimizable panels, super+alt+arrow workspace creation and carry"*). The implementation directly adopts the battle-tested `rune @ 4525bf1` + `wgpu 30.0.2` architecture verified in [`faith-console` 5.0](file:///home/yes/WindowsBackup/Projects/ai/face/faith/rune-console/src/tokens.rs) and [`despair-client`](file:///home/yes/rlrust/crates/despair-client/src/tokens.rs).

---

## 1. Non-Negotiable Visual & Structural Laws (All Unit-Test Enforced)

Every build of `thrive-ui` executes automated `rune::Runtime` scene tests (`tests.rs`, ported from `faith-console/src/tests.rs` and `despair-client/src/lib.rs`) that **fail CI immediately** if ANY of these laws are violated:

1. **Strict Zero-Chroma OKLab (`a = 0.0, b = 0.0`):** Every color in both `Dark` and `Light` themes is constructed exclusively via `Color::from_oklab([L, 0.0, 0.0, alpha])`. Automated test walks every rendered `El` fill, border, text, and canvas stroke across all scenes and asserts `|r - g| < 1e-4 && |g - b| < 1e-4`. Zero hue, zero colored badges, zero red/green status dots, zero neon/glow!
2. **Full Lowercase Everywhere (`lc(s)`):** Every visible string passes through `lc(s) = s.to_lowercase().replace('·', " ")`. Automated test inspects every rendered `El.text` and `El.label` across all UI states and fails if ANY uppercase character (`A..=Z`) or middle-dot separator (`·`) exists!
3. **Zero Decorative Chrome:**
   - **Zero hero sections** (no splash banners, no marketing taglines, no oversized intro cards).
   - **Zero status lines / bottom status footers** (the compact bottom-left `dock-bar` renders *exclusively* when ≥ 1 panel is minimized; disappears completely when empty!).
   - **Zero double titles** (never repeat a panel or window title inside its own body).
   - **Zero eyebrow labels** (no tiny uppercase/micro category tags above headers).
   - **Zero panel meta** (panel header contains **ONLY** the single lowercase panel name on the left + the `–` diminish button on the right — zero counters, timestamps, icons, or pills in headers!).
   - **Zero middle-dot (`·`) separators** anywhere — separate compact readouts with clean whitespace (`  `) or hairline columns.
4. **Pure-View Zero-I/O Separation (`#![forbid(unsafe_code)]`):** `view::view_for(&UiState) -> El` is a 100% pure function performing **zero CUDA, zero filesystem, zero network, and zero physics I/O**. All telemetry arrives over a non-blocking lock-free `BoundedLatestSlot<UiSnapshot>` (updated at `15–30 Hz`) from `thrive-cli` / trainer threads, and user interactions set one-shot intent flags drained by `host.rs`.
5. **Floatable, Draggable, Minimizable Panels + `Super+Alt+Arrow` Workspaces:** Every panel floats freely over the open monochrome canvas / 3D stadium, drags smoothly by its header with viewport clamping + Escape rollback, bumps z-order on click, minimizes cleanly to the bottom-left dock pill, and carries across dynamically created workspaces via `Super + Alt + Arrow` (fallback `Ctrl + Alt + Shift + Arrow`).

---

## 2. Exact `rune` Dependency & OKLab Palette Tokens

### 2.1 Pinned `rune` Stack (Identical to `despair` & `faith-console`)
```toml
rune = { git = "https://github.com/anomalyco/rune", rev = "4525bf1fbac53f2cc7e60ee4efa18387708208f5", default-features = true }
wgpu = { version = "30.0.2", default-features = false, features = ["vulkan", "gles", "wgsl"] }

[patch.crates-io]
winit = { git = "https://github.com/anomalyco/rune", rev = "4525bf1fbac53f2cc7e60ee4efa18387708208f5" }
sctk-adwaita = { git = "https://github.com/anomalyco/rune", rev = "4525bf1fbac53f2cc7e60ee4efa18387708208f5" }
parley_engine = { git = "https://github.com/anomalyco/rune", rev = "4525bf1fbac53f2cc7e60ee4efa18387708208f5" }
wgpu-hal = { git = "https://github.com/anomalyco/rune", rev = "4525bf1fbac53f2cc7e60ee4efa18387708208f5" }
naga = { git = "https://github.com/anomalyco/rune", rev = "4525bf1fbac53f2cc7e60ee4efa18387708208f5" }
accesskit_windows = { git = "https://github.com/anomalyco/rune", rev = "4525bf1fbac53f2cc7e60ee4efa18387708208f5" }
accesskit_macos = { git = "https://github.com/anomalyco/rune", rev = "4525bf1fbac53f2cc7e60ee4efa18387708208f5" }
accesskit_atspi_common = { git = "https://github.com/anomalyco/rune", rev = "4525bf1fbac53f2cc7e60ee4efa18387708208f5" }
```
*(NixOS packaging preserves [`rlrust/flake.nix:47-90`](file:///home/yes/rlrust/flake.nix) `cargo-vendor-dir` symlink fix `ln -s ${flat}/rune-0.0.1 $out/rune` so `rune-text` asset `include_bytes!` compiles cleanly!)*

### 2.2 Strict Zero-Chroma `MonoTheme` Tokens (`oklab(L, 0.0, 0.0, α)`)

| Token | Dark `(L, α)` | Light `(L, α)` | Usage |
|---|---|---|---|
| `bg` | `(0.085, 1.00)` | `(0.968, 1.00)` | Window backdrop |
| `surface` | `(0.135, 0.84)` | `(0.992, 0.86)` | Floating panel fill (frosted `backdrop_blur(20.0)`) |
| `surface_alt` | `(0.180, 0.82)` | `(0.945, 0.88)` | Inset chart wells / metric cells |
| `surface_hover` | `(0.230, 0.90)` | `(0.900, 0.94)` | Interactive hover |
| `surface_active` | `(0.280, 0.96)` | `(0.855, 0.98)` | Active toggle / selected chip |
| `border` | `(0.285, 0.62)` | `(0.820, 0.78)` | Unfocused panel hairline |
| `border_focus` | `(0.760, 0.90)` | `(0.240, 0.88)` | Focused top-z panel hairline |
| `ink` | `(0.960, 1.00)` | `(0.110, 1.00)` | Primary lowercase text & active plot strokes |
| `ink_secondary` | `(0.700, 1.00)` | `(0.400, 1.00)` | Labels & secondary numbers |
| `ink_muted` | `(0.470, 1.00)` | `(0.565, 1.00)` | Inactive ticks & subtle grid indices |
| `ink_inverse` | `(0.095, 1.00)` | `(0.985, 1.00)` | Text on `fill_solid` active pills |
| `fill_solid` | `(0.945, 1.00)` | `(0.115, 1.00)` | Primary active pills, switches, sparkline emphasis |
| `track` | `(0.240, 0.85)` | `(0.860, 0.90)` | Progress / bar meter tracks |
| `grid_faint` | `(0.950, 0.07)` | `(0.120, 0.07)` | Sparkline area fill & chart hairlines |
| `grid_mid` | `(0.950, 0.16)` | `(0.120, 0.16)` | Chart thresholds (`theta_craving`, `turing_band`) |
| `shadow` | `(0.000, 0.48)` | `(0.000, 0.10)` | Panel elevation shadow `(10.0, 28.0)` |

### 2.3 Exact Typography Scale & Geometry
- **Window:** `1280×760` default (`min 900×580`), custom frameless `TOP_BAR_H = 44.0` (`Titlebar::new(44.0).controls(false)` + `.window_drag()`), `PANEL_HEADER_H = 36.0`, `PANEL_RADIUS = 12.0` (`.continuous_corners()`), `PANEL_PADDING = 14.0`, `motion::SNAPPY` transitions.
- **Type Scale (all lowercase, tabular numerals `'tnum' 1` on all numbers):**
  - `FONT_PANEL`: `12.5px`, w `540`, lh `18` (panel header title)
  - `FONT_BODY`: `12.5px`, w `420`, lh `18`
  - `FONT_LABEL`: `11.5px`, w `520`, lh `16`
  - `FONT_STAT`: `15.5px`, w `600`, lh `20`, `'tnum' 1`
  - `FONT_MONO`: `11.0px`, w `430`, lh `16`, `Family::SystemMono`, `'tnum' 1`
  - `FONT_MICRO`: `10.5px`, w `440`, lh `15`, `Family::SystemMono`, `'tnum' 1`
- **Scroll-Wrapping Invariant (`despair-client/src/view.rs:1179`):** Every scrollable panel body explicitly sets `.w(panel.w - PANEL_PADDING * 2.0)` so wrapped chip rows never clip inside Rune's unbounded scroll cross-axis.

---

## 3. Window & Floating Panel Layout (Clean, Sober, Functional)

### 3.1 Top Bar (`44 px`, Zero Clutter)
- **Left:** `thrive` + workspace index chips (`1`, `2`, ... — active workspace uses `fill_solid` + `ink_inverse`).
- **Right:** Compact lowercase toggle chips (`train` / `pause`, `dusk`, `elite` / `machine`, `3d mono` / `3d color`, `dark` / `light`) + custom minimize / close controls.

### 3.2 Six Floatable, Draggable, Minimizable Panels
By default, Workspace `1` flanks `4` focused panels along the left & right edges leaving the center open for the live full-bleed 3D stadium viewport; Workspace `2` holds deep analytics (`league` & `system`), and any panel moves freely with `Super+Alt+Arrow`:

| Panel Title (Exact Lowercase) | Default Workspace | Core Sober Readouts & Controls (Zero Fluff) |
|---|---|---|
| **`arena`** | `1` (left-top) | Live match selector (`arena 0..4095`, `1v1 / 2v2 / 3v3`), playback speed, camera mode (`ball cam`, `car cam`, `director`), toggles for monochrome overlays (`fov cone`, `toi arc`, `attention edges`), compact event-rate (`ev/s`) and analytical skip ratio (`3.8x`). |
| **`choice`** | `1` (left-bottom) | Live anti-addiction & Axiom `A1` instrumentation: `ccs` sparkline (`48` samples), arbitration gain `g` meter (`habit` ↔ `sovereign`), craving `delta` & cusum threshold line, acc conflict `c`, recent `veto` counter, active `gollwitzer` intentions list, `obs` audit probe readout, planted-trap selector (`none`, `rl-p1..rl-p7`). |
| **`population`** | `1` (right-top) | `p = 16` minds compact tabular matrix (fast/slow cohort, `elo`, `turing`, `ccs`, `k_bar`, `archetype`), 2D monochrome projection of the 3D Pareto frontier (`elo × human` with `ccs` point weight), `eggroll` / `reppo` / `pbt` cycle counters. |
| **`mind`** | `1` (right-bottom) | Selected mind deep inspector: 6 homeostatic drive band meters (`energy, curiosity, coherence, social, rest, mastery`), live entity-attention weight bars (ball, mate, opps, pads, memory), loop depth histogram (`k = 1..12`), continuous stick/trigger vector trace (`throttle, steer, pitch, yaw, roll`), `dusk` adenosine gauge. |
| **`league`** | `2` (left) | All 23 clean `/home/yes/mech` bots + historical snapshots Elo ladder (`glaze 2s`, `requiem v6 kx`, `mechanoid`, `kairo++`, `nyx`, `pluto`, `wolvot`, `nyxcontinuos`), winrate matrix, quarantined `requv7/policy.lt` blocked badge, RLBot v5 bridge connect/disconnect control. |
| **`system`** | `2` (right) | RTX 3060 NVML telemetry (`vram mib / 9457`, `watts`, `temp`, `tflops`), kernel throughput (`ev/s`, `tok/s`, `ms/step`), ontogenetic stage (`s-1..s5`, `grin2b/2a` plasticity), `ks-1..ks-10` kill-switch ledger (zero-chroma hairline checkmarks / tripped state), checkpoint save & sha-256 verify trigger. |

---

## 4. `thrive-render`: Headless `wgpu 30.0.2` Monochrome 3D Inspector

Reuses [`despair-render/src/gpu.rs`](file:///home/yes/rlrust/crates/despair-render/src/gpu.rs) verbatim as a decoupled headless `wgpu` instance (`compatible_surface: None`, zero interference with Rune's compositor):
- **Default Zero-Chroma 3D Mode:** Renders the full PBR stadium, cars, geodesic ball, and translucent hex forcefield through an exact perceptual-luminance OKLab monochrome shader (`a = 0, b = 0`) so the entire application maintains cohesive visual serenity (with a one-click `3d color` toggle for inspecting blue/orange team paint when desired).
- **Monochrome Wireframe Cognitive Overlays (Toggleable in `arena`):**
  1. **110° FOV Frustum Cone:** Crisp `1 px` white/gray wireframe showing exactly what the agent can see (occluded opponents render as dotted ghost silhouettes at their working-memory last-known pose!).
  2. **Analytical TOI Ball Arc:** Dashed closed-form trajectory curve to the next bounce/impact instant.
  3. **Entity Attention Rays:** Line opacity proportional to top-head entity cross-attention weight from `thrive-brain`.
- **Zero-Alloc Staging Readback (`< 0.6 ms`):** Double-buffered `MAP_READ | COPY_DST` staging ring + O(1) `Vec<u8>` ownership swap into `rune::Pixels` (`SurfaceFit::Fill`, capped at `1280×720`, `0 MiB` VRAM when running `thrive-cli` headless!).
- **Deterministic Headless Snapshot Tests (`thrive-ui/src/tests.rs`):** Renders 8 named scenes (`dark`, `light`, `empty`, `training`, `veto`, `dusk`, `workspace`, `minimized`) to PNG via headless Vulkan, verifying zero-chroma pixels, lowercase text, zero middle-dots, zero panel overlap, drag clamping, dock auto-hide, and `Super+Alt+Arrow` workspace carry.

---

## 5. Unified UI Extension (12 Panels + Subprocess Job Runner)

> Additive extension honoring the same laws. The original six-panel table in §3.2 is the
> historical core; the live implementation grew to nine panels (`sandbox`, `events`, `view`
> for the live sandbox host) and now to **twelve** with the unified-UI contract
> (`/home/yes/ui-unified-contract.md`): the whole ML / research / eval / play surface is
> drivable from the one UI.

### 5.1 New Panels (same chrome, same widget kit)

| Panel | Workspace | Default rect (1280×760) | Contents |
|---|---|---|---|
| `train` | `4` "ml" (idx 3) | `(16, 56, 616, 688)` | Job selector chips (all 10 CLI subcommands), lifecycle card (phase / step / loss / pid + progress meter), start/stop transport, editable hyperparameters (sliders + choice chips, UI-local until `StartJob`), checkpoint list (`SelectCheckpoint`) |
| `eval` | `4` "ml" (idx 3) | `(648, 56, 616, 688)` | Suite launcher (`bringup`, `g0-audit`, `calibrate-corpus`, `eval-t3-t4`, `verify-g1`, `graduate`), safe-corpus audit + dusk chips, checkpoint + seeds options, finished-job history with outcome badges, `results/G*.md` gate badges |
| `research` | `5` "research" (idx 4) | `(16, 56, 1248, 688)` | Read-only file tree (`literature/`, `research/`, `spec/`, `results/*.md`) + sanitized lowercase text viewer (shell-local read; symlinks / traversal refused) |

The first nine panels keep their **exact** original default rects; workspaces 1–3 are
untouched. New intents (additive, all 23 originals kept): `SelectJob`, `StartJob`, `StopJob`,
`SetJobOption` (shell-local), `RunEval`, `RunDusk`, `RunEscapeTests`, `SelectCheckpoint`,
`OpenResearchFile` (shell-local).

### 5.2 Job Runner Laws (`thrive-cli/src/jobs.rs`, option B: zero trainer changes)

1. **One GPU job at a time:** further starts queue (bounded, 8); cancel kills the child;
   the next queued job auto-starts after a finish/cancel.
2. **KS-2 VRAM gate:** `nvidia-smi` free-VRAM check before every start; refusal emits a
   visible `guard` event naming the shortfall.
3. **Honest telemetry:** stdout/stderr lines flow into the bounded event ring; progress
   parses `iter N/M` / `chunk N/M` / `loss=` lines; `results/live_telemetry.json` is
   mtime-polled with the same `TelemetryFile` pattern as `cmd::ui`. Job lifecycle
   (`idle / running / done / failed / cancelled`) surfaces in the train/eval panels, the
   system stage, and events. No optimistic fakes: `rlbot_v5_connected` reflects the real
   `thrive play` child; `training_active` reflects real training-family jobs.
4. **LIVE top bar:** `btn-train` → `StartJob`/`StopJob`, `btn-dusk` → `RunDusk`
   (a real `gpu-train --iterations 1 --dusk-every 1` consolidation pass), trap chips arm
   `eval-t3-t4`, `btn-rlbot-bridge` launches/stops the `play` bridge job (or refuses with
   a reason when no checkpoint is selected).
5. **Purity unchanged:** `#![forbid(unsafe_code)]`, view/state/tokens zero-I/O; all
   process/fs/GPU contact lives in `jobs.rs` + the host. Disabled chips never act; the
   ergonomics audit covers all five workspaces.
