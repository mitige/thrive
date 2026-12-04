#![forbid(unsafe_code)]

//! Pure UI state for `thrive-ui`: twelve floatable, draggable, resizable, minimizable
//! panels (the original nine + `train`, `eval`, `research`), dynamic `Super+Alt+Arrow`
//! workspaces, viewport clamping + Escape drag rollback, zero-alloc 3D `rune::Pixels`
//! swap, live camera rig (follow / orbit / zoom / fov), persistent layout and intent
//! emission.

use crate::telemetry::{
    BallLaunch, ControlPolicy, EvalSuite, InspectorCameraMode, JobKind, MotorProfileMode,
    PlantedTrap, SPEED_RANGE, GRAVITY_RANGE, SimEventKind, TeamFormat, UiIntent, UiSnapshot,
};
use crate::tokens::{MIN_H, MIN_W, TOP_BAR_H, VIEWPORT_H, VIEWPORT_W};
use rune::{Key, KeyEvent, Pixels};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use thrive_math::Vec3;
use thrive_render::{AttentionRay, FovFrustumSnapshot, RenderSceneSnapshot};

/// The twelve exact lowercase floating panels (`spec/06-sober-rune-ui.md §3.2` + sandbox
/// tools + the unified ML / research panels `train`, `eval`, `research`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum PanelKind {
    Arena,
    Choice,
    Population,
    Mind,
    League,
    System,
    Sandbox,
    Events,
    View,
    Train,
    Eval,
    Research,
}

impl PanelKind {
    pub const ALL: [Self; 12] = [
        Self::Arena,
        Self::Choice,
        Self::Population,
        Self::Mind,
        Self::League,
        Self::System,
        Self::Sandbox,
        Self::Events,
        Self::View,
        Self::Train,
        Self::Eval,
        Self::Research,
    ];

    /// Exact lowercase panel title (single word, zero meta).
    pub const fn title(self) -> &'static str {
        match self {
            Self::Arena => "arena",
            Self::Choice => "choice",
            Self::Population => "population",
            Self::Mind => "mind",
            Self::League => "league",
            Self::System => "system",
            Self::Sandbox => "sandbox",
            Self::Events => "events",
            Self::View => "view",
            Self::Train => "train",
            Self::Eval => "eval",
            Self::Research => "research",
        }
    }

    pub const fn key_id(self) -> &'static str {
        match self {
            Self::Arena => "panel-arena",
            Self::Choice => "panel-choice",
            Self::Population => "panel-population",
            Self::Mind => "panel-mind",
            Self::League => "panel-league",
            Self::System => "panel-system",
            Self::Sandbox => "panel-sandbox",
            Self::Events => "panel-events",
            Self::View => "panel-view",
            Self::Train => "panel-train",
            Self::Eval => "panel-eval",
            Self::Research => "panel-research",
        }
    }
}

/// Sort order of the population table.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum PopulationSort {
    #[default]
    Id,
    Elo,
    Ccs,
    Turing,
}

impl PopulationSort {
    pub const ALL: [Self; 4] = [Self::Id, Self::Elo, Self::Ccs, Self::Turing];

    pub const fn label(self) -> &'static str {
        match self {
            Self::Id => "id",
            Self::Elo => "elo",
            Self::Ccs => "ccs",
            Self::Turing => "turing",
        }
    }
}

/// Sort order of the league table.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum LeagueSort {
    #[default]
    Elo,
    Winrate,
    Games,
    Name,
}

impl LeagueSort {
    pub const ALL: [Self; 4] = [Self::Elo, Self::Winrate, Self::Games, Self::Name];

    pub const fn label(self) -> &'static str {
        match self {
            Self::Elo => "elo",
            Self::Winrate => "winrate",
            Self::Games => "games",
            Self::Name => "name",
        }
    }
}

/// Smallest size a panel can be resized to.
pub const PANEL_MIN_W: f32 = 240.0;
pub const PANEL_MIN_H: f32 = 160.0;
/// Default orbit camera rig.
pub const ORBIT_DEFAULT_YAW: f32 = -std::f32::consts::FRAC_PI_2;
pub const ORBIT_DEFAULT_PITCH: f32 = 0.42;
pub const ORBIT_DEFAULT_DIST: f32 = 2600.0;
pub const ORBIT_DIST_RANGE: (f32, f32) = (350.0, 9000.0);
pub const CAMERA_FOV_DEFAULT: f32 = 72.0;
pub const CAMERA_FOV_RANGE: (f32, f32) = (25.0, 120.0);
/// Every event kind visible.
pub const EVENT_FILTER_ALL: u8 = 0x7F;

/// Geometry and workspace membership of one floating panel.
#[derive(Clone, Debug, PartialEq)]
pub struct FloatingPanel {
    pub kind: PanelKind,
    pub workspace: usize,
    pub x: f32,
    pub y: f32,
    pub w: f32,
    pub h: f32,
    pub minimized: bool,
    pub z_order: u64,
    pub drag_origin: Option<(f32, f32)>,
    /// Size before an in-flight resize gesture (Escape / cancel rolls back to it).
    pub resize_origin: Option<(f32, f32)>,
    /// Rect to restore when un-maximizing (header double-click).
    pub restore_rect: Option<(f32, f32, f32, f32)>,
}

impl FloatingPanel {
    fn new(kind: PanelKind, workspace: usize, rect: (f32, f32, f32, f32), z: u64) -> Self {
        Self {
            kind,
            workspace,
            x: rect.0,
            y: rect.1,
            w: rect.2,
            h: rect.3,
            minimized: false,
            z_order: z,
            drag_origin: None,
            resize_origin: None,
            restore_rect: None,
        }
    }
}

/// Persistent layout + presentation preferences (`ui_layout.json`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PanelLayout {
    pub kind: PanelKind,
    pub workspace: usize,
    pub x: f32,
    pub y: f32,
    pub w: f32,
    pub h: f32,
    pub minimized: bool,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct UiLayout {
    pub version: u32,
    pub dark: bool,
    pub monochrome_3d: bool,
    pub workspace_count: usize,
    pub active_workspace: usize,
    pub panels: Vec<PanelLayout>,
    pub camera_mode: InspectorCameraMode,
    pub show_fov_cone: bool,
    pub show_toi_arc: bool,
    pub show_attention_rays: bool,
    pub camera_fov: f32,
    pub orbit_yaw: f32,
    pub orbit_pitch: f32,
    pub orbit_dist: f32,
    pub follow_car: usize,
    pub event_filter: u8,
    pub population_sort: PopulationSort,
    pub league_sort: LeagueSort,
}

impl Default for UiLayout {
    fn default() -> Self {
        Self {
            version: 1,
            dark: true,
            monochrome_3d: true,
            workspace_count: 5,
            active_workspace: 0,
            panels: Vec::new(),
            camera_mode: InspectorCameraMode::BallCam,
            show_fov_cone: true,
            show_toi_arc: true,
            show_attention_rays: true,
            camera_fov: CAMERA_FOV_DEFAULT,
            orbit_yaw: ORBIT_DEFAULT_YAW,
            orbit_pitch: ORBIT_DEFAULT_PITCH,
            orbit_dist: ORBIT_DEFAULT_DIST,
            follow_car: 0,
            event_filter: EVENT_FILTER_ALL,
            population_sort: PopulationSort::Id,
            league_sort: LeagueSort::Elo,
        }
    }
}

/// Complete presentation state for the pure Rune view (`view::view_for`).
pub struct ThriveUiState {
    pub dark: bool,
    pub training_active: bool,
    pub dusk_active: bool,
    pub motor_profile: MotorProfileMode,
    pub monochrome_3d: bool,

    pub workspaces: Vec<usize>,
    pub active_workspace: usize,
    pub panels: Vec<FloatingPanel>,
    pub focused_panel: PanelKind,
    pub next_z: u64,

    pub viewport_w: f32,
    pub viewport_h: f32,

    // ---- camera rig (UI-owned, applied by `finalize_scene`) ----
    /// Index (in scene order) of the car the ball / car cams and overlays follow.
    pub follow_car: usize,
    pub orbit_yaw: f32,
    pub orbit_pitch: f32,
    pub orbit_dist: f32,
    pub camera_fov: f32,
    /// Orbit angles when a viewport drag started (Escape / cancel restores them).
    pub orbit_drag_origin: Option<(f32, f32)>,
    /// Set whenever the presented 3D scene changed; the shell re-renders and clears it.
    pub scene_dirty: bool,

    // ---- panel-local view options ----
    pub population_sort: PopulationSort,
    pub league_sort: LeagueSort,
    pub league_tier: Option<String>,
    pub event_filter: u8,

    // ---- unified ML / research controls (UI-owned until StartJob) ----
    /// Job the train panel targets (`btn-train` starts / stops it).
    pub selected_job: JobKind,
    /// Edited hyperparameters / flags (shell-local until `StartJob`).
    pub job_options: BTreeMap<String, String>,
    /// Last eval suite launched from the eval panel.
    pub selected_suite: EvalSuite,
    /// Research viewer selection + sanitized text (shell-local file read).
    pub research_selected: String,
    pub research_text: String,

    /// Intents the shell successfully handed to the host queue (see `SandboxTelemetry::intents_applied`).
    pub intents_forwarded: u64,
    /// Last capture / layout status line shown in the `view` panel.
    pub status_note: String,

    pub snapshot: UiSnapshot,
    pub pending_intents: Vec<UiIntent>,
    pub viewport_pixels: Pixels,
    pub viewport_recycle_buf: Vec<u8>,
    pub quit_requested: bool,
    /// Set by `reset_layout`; the shell persists the fresh layout right away.
    pub layout_reset_requested: bool,
}

impl Default for ThriveUiState {
    fn default() -> Self {
        Self::from_snapshot(UiSnapshot::training())
    }
}

impl ThriveUiState {
    /// Builds default panel layout for `1280×760`:
    /// - Workspace `1` (idx `0`): `arena` (left-top), `choice` (left-bottom),
    ///   `population` (right-top), `mind` (right-bottom) flanking an open `616 px`
    ///   center stadium viewport with zero pairwise overlap.
    /// - Workspace `2` (idx `1`): `league` (left) and `system` (right) with zero overlap.
    /// - Workspace `3` (idx `2`): `sandbox`, `events` and `view` side by side, zero overlap.
    /// - Workspace `4` (idx `3`, "ml"): `train` (left) and `eval` (right), zero overlap.
    /// - Workspace `5` (idx `4`, "research"): the full-width `research` reader.
    ///
    /// The first nine rects are frozen: they are the reference layout shared with the
    /// unified-UI contract and asserted verbatim by the law tests.
    pub fn default_panels() -> Vec<FloatingPanel> {
        vec![
            FloatingPanel::new(PanelKind::Arena, 0, (16.0, 56.0, 316.0, 334.0), 1),
            FloatingPanel::new(PanelKind::Choice, 0, (16.0, 402.0, 316.0, 342.0), 2),
            FloatingPanel::new(PanelKind::Population, 0, (948.0, 56.0, 316.0, 334.0), 3),
            FloatingPanel::new(PanelKind::Mind, 0, (948.0, 402.0, 316.0, 342.0), 4),
            FloatingPanel::new(PanelKind::League, 1, (16.0, 56.0, 616.0, 688.0), 5),
            FloatingPanel::new(PanelKind::System, 1, (648.0, 56.0, 616.0, 688.0), 6),
            FloatingPanel::new(PanelKind::Sandbox, 2, (16.0, 56.0, 316.0, 688.0), 7),
            FloatingPanel::new(PanelKind::Events, 2, (948.0, 56.0, 316.0, 420.0), 8),
            FloatingPanel::new(PanelKind::View, 2, (948.0, 488.0, 316.0, 256.0), 9),
            FloatingPanel::new(PanelKind::Train, 3, (16.0, 56.0, 616.0, 688.0), 10),
            FloatingPanel::new(PanelKind::Eval, 3, (648.0, 56.0, 616.0, 688.0), 11),
            FloatingPanel::new(PanelKind::Research, 4, (16.0, 56.0, 1248.0, 688.0), 12),
        ]
    }

    pub fn from_snapshot(snapshot: UiSnapshot) -> Self {
        let training_active = snapshot.training_active;
        let dusk_active = snapshot.mind.dusk_active;
        let motor_profile = snapshot.motor_profile;
        let monochrome_3d = snapshot.arena.scene.monochrome_mode;
        let camera_fov = snapshot
            .arena
            .scene
            .camera
            .fov_deg
            .clamp(CAMERA_FOV_RANGE.0, CAMERA_FOV_RANGE.1);
        Self {
            dark: true,
            training_active,
            dusk_active,
            motor_profile,
            monochrome_3d,
            workspaces: vec![1, 2, 3, 4, 5],
            active_workspace: 0,
            panels: Self::default_panels(),
            focused_panel: PanelKind::Arena,
            next_z: 13,
            viewport_w: VIEWPORT_W,
            viewport_h: VIEWPORT_H,
            follow_car: 0,
            orbit_yaw: ORBIT_DEFAULT_YAW,
            orbit_pitch: ORBIT_DEFAULT_PITCH,
            orbit_dist: ORBIT_DEFAULT_DIST,
            camera_fov,
            orbit_drag_origin: None,
            scene_dirty: true,
            population_sort: PopulationSort::Id,
            league_sort: LeagueSort::Elo,
            league_tier: None,
            event_filter: EVENT_FILTER_ALL,
            selected_job: JobKind::default(),
            job_options: BTreeMap::new(),
            selected_suite: EvalSuite::default(),
            research_selected: String::new(),
            research_text: String::new(),
            intents_forwarded: 0,
            status_note: String::new(),
            snapshot,
            pending_intents: Vec::new(),
            viewport_pixels: Pixels::new(),
            viewport_recycle_buf: Vec::new(),
            quit_requested: false,
            layout_reset_requested: false,
        }
    }

    /// Named scene state builders matching the 8 required test/snapshot scenes
    /// (`dark`, `light`, `empty`, `training`, `veto`, `dusk`, `workspace`, `minimized`)
    /// plus the unified-UI scenes `ml` (workspace 4) and `research` (workspace 5).
    pub fn named_scene(name: &str) -> Self {
        match name {
            "dark" | "training" => Self::from_snapshot(UiSnapshot::training()),
            "light" => {
                let mut s = Self::from_snapshot(UiSnapshot::training());
                s.dark = false;
                s.snapshot.arena.scene.dark_theme = false;
                s
            }
            "empty" => Self::from_snapshot(UiSnapshot::empty()),
            "veto" => Self::from_snapshot(UiSnapshot::veto()),
            "dusk" => Self::from_snapshot(UiSnapshot::dusk()),
            "workspace" => {
                let mut s = Self::from_snapshot(UiSnapshot::training());
                s.switch_workspace(1);
                s.snapshot.arena.scene.camera.eye = Vec3::new(2680.0, -2950.0, 1480.0);
                s
            }
            "minimized" => {
                let mut s = Self::from_snapshot(UiSnapshot::training());
                s.toggle_minimize(PanelKind::Choice);
                s.toggle_minimize(PanelKind::Mind);
                s.snapshot.arena.scene.camera.eye = Vec3::new(-1200.0, -2850.0, 860.0);
                s
            }
            "ml" => {
                let mut s = Self::from_snapshot(UiSnapshot::training());
                s.switch_workspace(3);
                s
            }
            "research" => {
                let mut s = Self::from_snapshot(UiSnapshot::training());
                s.switch_workspace(4);
                s.research_selected = "spec/06-sober-rune-ui.md".into();
                s.research_text = "# spec 06 — sober monochrome lowercase oklab rune ui\n\n\
                     every panel floats over the open monochrome canvas.\n\
                     zero chroma, zero chrome, zero middle-dots.\n"
                    .into();
                s
            }
            _ => Self::from_snapshot(UiSnapshot::training()),
        }
    }

    /// `true` while the host has not yet drained every intent this UI forwarded.
    pub fn host_lagging(&self) -> bool {
        self.snapshot.sandbox.live && self.snapshot.sandbox.intents_applied < self.intents_forwarded
    }

    /// Replaces the telemetry snapshot while keeping UI-owned presentation state
    /// (camera mode, overlays, theme) and, while the host still has unapplied intents,
    /// the optimistic local values of host-owned controls (no slider snap-back).
    pub fn apply_snapshot(&mut self, mut snapshot: UiSnapshot) {
        let old = &self.snapshot;
        // UI-owned presentation fields: never driven by the host.
        snapshot.arena.camera_mode = old.arena.camera_mode;
        snapshot.arena.show_fov_cone = old.arena.show_fov_cone;
        snapshot.arena.show_toi_arc = old.arena.show_toi_arc;
        snapshot.arena.show_attention_rays = old.arena.show_attention_rays;
        snapshot.arena.scene.show_fov_cone = old.arena.show_fov_cone;
        snapshot.arena.scene.show_toi_arc = old.arena.show_toi_arc;
        snapshot.arena.scene.show_attention_rays = old.arena.show_attention_rays;
        snapshot.arena.scene.monochrome_mode = self.monochrome_3d;
        snapshot.arena.scene.dark_theme = self.dark;

        let lagging = snapshot.sandbox.live && snapshot.sandbox.intents_applied < self.intents_forwarded;
        if lagging {
            snapshot.arena.playback_speed = old.arena.playback_speed;
            snapshot.arena.team_format = old.arena.team_format;
            snapshot.arena.arena_idx = old.arena.arena_idx;
            snapshot.motor_profile = old.motor_profile;
            snapshot.sandbox.paused = old.sandbox.paused;
            snapshot.sandbox.gravity_z = old.sandbox.gravity_z;
            snapshot.sandbox.unlimited_boost = old.sandbox.unlimited_boost;
            snapshot.sandbox.policy = old.sandbox.policy;
            snapshot.mind.selected_mind = old.mind.selected_mind;
            snapshot.choice.active_trap = old.choice.active_trap;
        }

        self.training_active = snapshot.training_active;
        self.dusk_active = snapshot.mind.dusk_active;
        self.motor_profile = snapshot.motor_profile;
        self.snapshot = snapshot;
        let n = self.snapshot.arena.scene.cars.len();
        if n > 0 && self.follow_car >= n {
            self.follow_car = 0;
        }
        self.finalize_scene();
    }

    pub fn emit_intent(&mut self, intent: UiIntent) {
        self.pending_intents.push(intent);
    }

    pub fn drain_intents(&mut self) -> Vec<UiIntent> {
        std::mem::take(&mut self.pending_intents)
    }

    /// Zero-alloc swap of a rendered RGBA8 frame into `rune::Pixels`.
    pub fn upload_rgba_frame(&mut self, width: u32, height: u32, rgba: Vec<u8>) {
        self.viewport_recycle_buf = self.viewport_pixels.replace(width, height, rgba);
    }

    pub fn panel(&self, kind: PanelKind) -> &FloatingPanel {
        self.panels
            .iter()
            .find(|p| p.kind == kind)
            .expect("panel kind exists")
    }

    pub fn panel_mut(&mut self, kind: PanelKind) -> &mut FloatingPanel {
        self.panels
            .iter_mut()
            .find(|p| p.kind == kind)
            .expect("panel kind exists")
    }

    pub fn focus_panel(&mut self, kind: PanelKind) {
        self.focused_panel = kind;
        self.next_z += 1;
        let z = self.next_z;
        if let Some(p) = self.panels.iter_mut().find(|p| p.kind == kind) {
            p.z_order = z;
        }
    }

    /// Focuses the next visible panel of the active workspace (`Tab` cycle, by kind order).
    pub fn focus_next_panel(&mut self) {
        let ws = self.active_workspace;
        let visible: Vec<PanelKind> = PanelKind::ALL
            .into_iter()
            .filter(|k| {
                let p = self.panel(*k);
                p.workspace == ws && !p.minimized
            })
            .collect();
        if visible.is_empty() {
            return;
        }
        let idx = visible
            .iter()
            .position(|k| *k == self.focused_panel)
            .map_or(0, |i| (i + 1) % visible.len());
        self.focus_panel(visible[idx]);
    }

    pub fn toggle_minimize(&mut self, kind: PanelKind) {
        if let Some(p) = self.panels.iter_mut().find(|p| p.kind == kind) {
            p.minimized = !p.minimized;
            if !p.minimized {
                self.next_z += 1;
                p.z_order = self.next_z;
                self.focused_panel = kind;
            }
        }
    }

    /// Minimizes every panel of the active workspace, or restores them all when they
    /// are already all minimized (`h` shortcut: full 3D view).
    pub fn toggle_hide_workspace_panels(&mut self) {
        let ws = self.active_workspace;
        let any_open = self.panels.iter().any(|p| p.workspace == ws && !p.minimized);
        for p in self.panels.iter_mut().filter(|p| p.workspace == ws) {
            p.minimized = any_open;
        }
    }

    /// Header double-click: fill the workspace stage, or restore the previous rect.
    pub fn toggle_maximize(&mut self, kind: PanelKind) {
        let (vw, vh) = (self.viewport_w, self.viewport_h);
        let p = self.panel_mut(kind);
        if let Some((x, y, w, h)) = p.restore_rect.take() {
            p.x = x;
            p.y = y;
            p.w = w;
            p.h = h;
        } else {
            p.restore_rect = Some((p.x, p.y, p.w, p.h));
            p.x = 8.0;
            p.y = TOP_BAR_H + 4.0;
            p.w = (vw - 16.0).max(PANEL_MIN_W);
            p.h = (vh - TOP_BAR_H - 12.0).max(PANEL_MIN_H);
        }
        p.minimized = false;
        self.focus_panel(kind);
    }

    pub fn switch_workspace(&mut self, ws_index: usize) {
        if ws_index < self.workspaces.len() {
            self.active_workspace = ws_index;
            if let Some(p) = self
                .panels
                .iter()
                .filter(|p| p.workspace == ws_index && !p.minimized)
                .max_by_key(|p| p.z_order)
            {
                self.focused_panel = p.kind;
            }
        }
    }

    /// `Super + Alt + Arrow` (and fallback `Ctrl + Alt + Shift + Arrow`):
    /// moves the focused floating panel to `active_workspace + delta`, dynamically
    /// creating a new workspace whenever stepping past the current workspace range.
    pub fn move_focused_to_workspace_delta(&mut self, delta: i32) {
        if delta == 0 {
            return;
        }
        let target_ws = if delta > 0 {
            let next = self.active_workspace + 1;
            if next >= self.workspaces.len() {
                let next_num = self.workspaces.len() + 1;
                self.workspaces.push(next_num);
            }
            next
        } else if self.active_workspace == 0 {
            let next_num = self.workspaces.len() + 1;
            self.workspaces.push(next_num);
            for p in &mut self.panels {
                p.workspace += 1;
            }
            0
        } else {
            self.active_workspace - 1
        };

        let focused = self.focused_panel;
        if let Some(p) = self.panels.iter_mut().find(|p| p.kind == focused) {
            p.workspace = target_ws;
            p.minimized = false;
            self.next_z += 1;
            p.z_order = self.next_z;
        }
        self.active_workspace = target_ws;
    }

    pub fn handle_viewport_resize(&mut self, w: f32, h: f32) {
        let new_w = w.max(MIN_W);
        let new_h = h.max(MIN_H);
        if (new_w - self.viewport_w).abs() < 0.5 && (new_h - self.viewport_h).abs() < 0.5 {
            return;
        }
        self.viewport_w = new_w;
        self.viewport_h = new_h;
        self.clamp_all_panels();
    }

    pub fn clamp_panel_position(&self, x: f32, y: f32) -> (f32, f32) {
        let max_x = (self.viewport_w - 140.0).max(8.0);
        let max_y = (self.viewport_h - 48.0).max(TOP_BAR_H + 4.0);
        (x.clamp(8.0, max_x), y.clamp(TOP_BAR_H + 4.0, max_y))
    }

    /// Clamps a requested panel size to `[PANEL_MIN, space left in the window]`.
    pub fn clamp_panel_size(&self, kind: PanelKind, w: f32, h: f32) -> (f32, f32) {
        let p = self.panel(kind);
        let max_w = (self.viewport_w - p.x - 8.0).max(PANEL_MIN_W);
        let max_h = (self.viewport_h - p.y - 8.0).max(PANEL_MIN_H);
        (w.clamp(PANEL_MIN_W, max_w), h.clamp(PANEL_MIN_H, max_h))
    }

    pub fn clamp_all_panels(&mut self) {
        let vw = self.viewport_w;
        let vh = self.viewport_h;
        let max_x = (vw - 140.0).max(8.0);
        let max_y = (vh - 48.0).max(TOP_BAR_H + 4.0);
        for p in &mut self.panels {
            p.x = p.x.clamp(8.0, max_x);
            p.y = p.y.clamp(TOP_BAR_H + 4.0, max_y);
            p.w = p.w.max(PANEL_MIN_W);
            p.h = p.h.max(PANEL_MIN_H);
        }
    }

    /// Cancels any active panel drag / resize / orbit gesture and rolls it back.
    pub fn cancel_active_drag(&mut self) -> bool {
        let mut rolled_back = false;
        for p in &mut self.panels {
            if let Some((ox, oy)) = p.drag_origin.take() {
                p.x = ox;
                p.y = oy;
                rolled_back = true;
            }
            if let Some((ow, oh)) = p.resize_origin.take() {
                p.w = ow;
                p.h = oh;
                rolled_back = true;
            }
        }
        if let Some((yaw, pitch)) = self.orbit_drag_origin.take() {
            self.orbit_yaw = yaw;
            self.orbit_pitch = pitch;
            self.finalize_scene();
            rolled_back = true;
        }
        rolled_back
    }

    /// Handles global keyboard shortcuts:
    /// - `Super + Alt + Arrow` (or `Ctrl + Alt + Shift + Arrow`) workspace creation & carry.
    /// - `Escape` cancels an active drag / resize / orbit and restores its origin.
    /// - `Ctrl + 1..9` switches workspace, `Tab` cycles panel focus.
    /// - single keys (no modifier): `space` pause, `.` step, `r` / `shift+r` kickoff / match
    ///   reset, `[` / `]` speed, `c` camera, `f` follow next car, `0` reset orbit, `h` hide
    ///   panels, `t` theme, `m` 3d mode, `1` / `2` / `3` overlays.
    pub fn handle_key_event(&mut self, ev: &KeyEvent) -> bool {
        if ev.key == Key::Escape && self.cancel_active_drag() {
            return true;
        }
        let ws_mod =
            (ev.mods.logo && ev.mods.alt) || (ev.mods.ctrl && ev.mods.alt && ev.mods.shift);
        if ws_mod {
            match ev.key {
                Key::Right | Key::Down => {
                    self.move_focused_to_workspace_delta(1);
                    return true;
                }
                Key::Left | Key::Up => {
                    self.move_focused_to_workspace_delta(-1);
                    return true;
                }
                _ => {}
            }
        }
        if let Key::Command(c) = ev.key
            && !ev.mods.alt
            && let Some(d) = c.to_digit(10)
            && d >= 1
        {
            let idx = d as usize - 1;
            if idx < self.workspaces.len() {
                self.switch_workspace(idx);
                return true;
            }
            return false;
        }
        if ev.key == Key::Tab && !ev.mods.cmd && !ev.mods.alt {
            self.focus_next_panel();
            return true;
        }
        if ev.mods.cmd || ev.mods.alt || ev.mods.logo {
            return false;
        }
        let Key::Text(ref text) = ev.key else {
            return false;
        };
        match text.as_str() {
            " " => self.toggle_sim_paused(),
            "." => self.step_sim(),
            "r" if !ev.mods.shift => self.reset_kickoff(),
            "R" | "r" => self.reset_match(),
            "[" => self.nudge_playback_speed(-1),
            "]" => self.nudge_playback_speed(1),
            "c" => {
                let next = self.snapshot.arena.camera_mode.next();
                self.set_camera_mode(next);
            }
            "f" => self.follow_next_car(),
            "0" => self.reset_orbit(),
            "h" => self.toggle_hide_workspace_panels(),
            "t" => self.toggle_dark(),
            "m" => self.toggle_monochrome_3d(),
            "1" => self.toggle_fov_cone(),
            "2" => self.toggle_toi_arc(),
            "3" => self.toggle_attention_rays(),
            _ => return false,
        }
        true
    }

    // ---- Top-bar & panel control mutators (update local UI state + push host intent) ----

    /// `btn-train`: starts / stops the selected training job in the live host's job
    /// runner (LIVE). The local flag stays optimistic until the host reports back.
    pub fn toggle_training(&mut self) {
        self.training_active = !self.training_active;
        self.snapshot.training_active = self.training_active;
        if self.training_active {
            self.emit_intent(UiIntent::StartJob);
        } else {
            self.emit_intent(UiIntent::StopJob);
        }
    }

    /// `btn-dusk`: requests a real dusk consolidation job (LIVE).
    pub fn trigger_dusk(&mut self) {
        self.dusk_active = !self.dusk_active;
        self.snapshot.mind.dusk_active = self.dusk_active;
        if self.dusk_active {
            self.snapshot.mind.dusk_phase = "phase 1 replay".into();
        } else {
            self.snapshot.mind.dusk_phase = "awake".into();
        }
        self.emit_intent(UiIntent::RunDusk);
    }

    pub fn toggle_motor_profile(&mut self) {
        self.motor_profile = self.motor_profile.toggle();
        self.snapshot.motor_profile = self.motor_profile;
        let mode = self.motor_profile;
        self.emit_intent(UiIntent::SetMotorProfile(mode));
    }

    pub fn toggle_monochrome_3d(&mut self) {
        self.monochrome_3d = !self.monochrome_3d;
        self.snapshot.arena.scene.monochrome_mode = self.monochrome_3d;
        self.scene_dirty = true;
        let mono = self.monochrome_3d;
        self.emit_intent(UiIntent::SetMonochrome3d(mono));
    }

    pub fn toggle_dark(&mut self) {
        self.dark = !self.dark;
        self.snapshot.arena.scene.dark_theme = self.dark;
        self.scene_dirty = true;
    }

    pub fn step_arena(&mut self, delta: i32) {
        let total = i32::from(self.snapshot.arena.total_arenas.max(1));
        let next = (i32::from(self.snapshot.arena.arena_idx) + delta).rem_euclid(total) as u16;
        self.snapshot.arena.arena_idx = next;
        self.emit_intent(UiIntent::SelectArena(next));
    }

    pub fn set_team_format(&mut self, fmt: TeamFormat) {
        self.snapshot.arena.team_format = fmt;
        self.follow_car = 0;
        self.emit_intent(UiIntent::SetTeamFormat(fmt));
    }

    pub fn set_playback_speed(&mut self, speed: f32) {
        let speed = if speed.is_finite() {
            speed.clamp(SPEED_RANGE.0, SPEED_RANGE.1)
        } else {
            1.0
        };
        if (self.snapshot.arena.playback_speed - speed).abs() < 1e-4 {
            return;
        }
        self.snapshot.arena.playback_speed = speed;
        self.emit_intent(UiIntent::SetPlaybackSpeed(speed));
    }

    /// `[` / `]`: steps through the speed ladder.
    pub fn nudge_playback_speed(&mut self, dir: i32) {
        const LADDER: [f32; 9] = [0.1, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0];
        let cur = self.snapshot.arena.playback_speed;
        let next = if dir > 0 {
            LADDER.iter().copied().find(|v| *v > cur + 1e-3).unwrap_or(LADDER[8])
        } else {
            LADDER.iter().rev().copied().find(|v| *v < cur - 1e-3).unwrap_or(LADDER[0])
        };
        self.set_playback_speed(next);
    }

    pub fn set_camera_mode(&mut self, mode: InspectorCameraMode) {
        if mode == InspectorCameraMode::Orbit && self.snapshot.arena.camera_mode != mode {
            self.seed_orbit_from_camera();
        }
        self.snapshot.arena.camera_mode = mode;
        self.finalize_scene();
        self.emit_intent(UiIntent::SetCameraMode(mode));
    }

    pub fn toggle_fov_cone(&mut self) {
        self.snapshot.arena.show_fov_cone = !self.snapshot.arena.show_fov_cone;
        self.snapshot.arena.scene.show_fov_cone = self.snapshot.arena.show_fov_cone;
        self.finalize_scene();
        self.emit_overlays_intent();
    }

    pub fn toggle_toi_arc(&mut self) {
        self.snapshot.arena.show_toi_arc = !self.snapshot.arena.show_toi_arc;
        self.snapshot.arena.scene.show_toi_arc = self.snapshot.arena.show_toi_arc;
        self.finalize_scene();
        self.emit_overlays_intent();
    }

    pub fn toggle_attention_rays(&mut self) {
        self.snapshot.arena.show_attention_rays = !self.snapshot.arena.show_attention_rays;
        self.snapshot.arena.scene.show_attention_rays = self.snapshot.arena.show_attention_rays;
        self.finalize_scene();
        self.emit_overlays_intent();
    }

    fn emit_overlays_intent(&mut self) {
        let intent = UiIntent::SetOverlays {
            fov_cone: self.snapshot.arena.show_fov_cone,
            toi_arc: self.snapshot.arena.show_toi_arc,
            attention_rays: self.snapshot.arena.show_attention_rays,
        };
        self.emit_intent(intent);
    }

    pub fn select_planted_trap(&mut self, trap: PlantedTrap) {
        self.snapshot.choice.active_trap = trap;
        self.emit_intent(UiIntent::SelectPlantedTrap(trap));
    }

    pub fn select_mind(&mut self, mind_id: usize) {
        self.snapshot.mind.selected_mind = mind_id;
        if let Some(m) = self.snapshot.population.minds.iter().find(|m| m.id == mind_id) {
            self.snapshot.mind.cohort = m.cohort.clone();
            self.snapshot.mind.archetype = m.archetype.clone();
        }
        self.emit_intent(UiIntent::SelectMind(mind_id));
    }

    /// Asks the host to connect / disconnect the bridge. The connected flag itself is
    /// host-owned: it only flips when a host reports a real connection.
    pub fn toggle_rlbot_bridge(&mut self) {
        let want = !self.snapshot.league.rlbot_v5_connected;
        self.emit_intent(UiIntent::SetRlBotBridge(want));
    }

    /// Asks the host to hash the checkpoint. `checkpoint_verified` stays host-owned:
    /// it is only set by a host that actually recomputed the digest.
    pub fn request_checkpoint_verify(&mut self) {
        self.emit_intent(UiIntent::SaveAndVerifyCheckpoint);
    }

    // ---- unified ML / research job controls ----

    /// Picks which CLI job the train panel (and `btn-train`) targets.
    pub fn select_job(&mut self, kind: JobKind) {
        self.selected_job = kind;
        self.emit_intent(UiIntent::SelectJob(kind));
    }

    /// Launches the selected job with the current options (the host queues it when
    /// another job holds the GPU, or refuses it with a visible event).
    pub fn start_job(&mut self) {
        self.emit_intent(UiIntent::StartJob);
    }

    /// Cancels the running job (kill child) / clears the queue.
    pub fn stop_job(&mut self) {
        self.emit_intent(UiIntent::StopJob);
    }

    /// Edits one hyperparameter / flag. UI-local until `StartJob`; the shell mirrors it
    /// into the shared options handle the job runner reads at spawn time.
    pub fn set_job_option(&mut self, key: &str, value: String) {
        if self.job_options.get(key) == Some(&value) {
            return;
        }
        self.job_options.insert(key.to_owned(), value.clone());
        self.emit_intent(UiIntent::SetJobOption { key: key.to_owned(), value });
    }

    /// Launches a research / eval suite (LIVE).
    pub fn run_eval(&mut self, suite: EvalSuite) {
        self.selected_suite = suite;
        self.emit_intent(UiIntent::RunEval(suite));
    }

    /// Requests dusk consolidation (LIVE; same backend as `btn-dusk`).
    pub fn run_dusk(&mut self) {
        self.emit_intent(UiIntent::RunDusk);
    }

    /// thrive: the g0-audit safe-corpus suite (LIVE).
    pub fn run_escape_tests(&mut self) {
        self.emit_intent(UiIntent::RunEscapeTests);
    }

    /// Selects the checkpoint used by eval / play / resume jobs and the sha-256 verify
    /// target. The sandbox brain itself stays as launched (documented host behavior).
    pub fn select_checkpoint(&mut self, path: String) {
        self.set_job_option("checkpoint", path.clone());
        self.set_job_option("resume", path.clone());
        self.emit_intent(UiIntent::SelectCheckpoint(path));
    }

    /// Research viewer selection (shell-local: the desktop shell reads + sanitizes the file).
    pub fn open_research_file(&mut self, path: String) {
        self.research_selected = path.clone();
        self.emit_intent(UiIntent::OpenResearchFile(path));
    }

    // ---- sandbox simulation controls ----

    pub fn toggle_sim_paused(&mut self) {
        let paused = !self.snapshot.sandbox.paused;
        self.snapshot.sandbox.paused = paused;
        self.emit_intent(UiIntent::SetSimPaused(paused));
    }

    pub fn step_sim(&mut self) {
        if !self.snapshot.sandbox.paused {
            self.snapshot.sandbox.paused = true;
            self.emit_intent(UiIntent::SetSimPaused(true));
        }
        self.emit_intent(UiIntent::StepSim);
    }

    pub fn reset_kickoff(&mut self) {
        self.emit_intent(UiIntent::ResetKickoff);
    }

    pub fn reset_match(&mut self) {
        self.snapshot.arena.blue_score = 0;
        self.snapshot.arena.orange_score = 0;
        self.emit_intent(UiIntent::ResetMatch);
    }

    pub fn set_gravity(&mut self, gravity_z: f32) {
        let g = if gravity_z.is_finite() {
            gravity_z.clamp(GRAVITY_RANGE.0, GRAVITY_RANGE.1)
        } else {
            crate::telemetry::DEFAULT_GRAVITY_Z
        };
        if (self.snapshot.sandbox.gravity_z - g).abs() < 1e-3 {
            return;
        }
        self.snapshot.sandbox.gravity_z = g;
        self.emit_intent(UiIntent::SetGravity(g));
    }

    pub fn toggle_unlimited_boost(&mut self) {
        let on = !self.snapshot.sandbox.unlimited_boost;
        self.snapshot.sandbox.unlimited_boost = on;
        self.emit_intent(UiIntent::SetUnlimitedBoost(on));
    }

    pub fn launch_ball(&mut self, launch: BallLaunch) {
        self.emit_intent(UiIntent::LaunchBall(launch));
    }

    pub fn set_control_policy(&mut self, policy: ControlPolicy) {
        if policy == ControlPolicy::Brain && !self.snapshot.sandbox.brain_available {
            return;
        }
        self.snapshot.sandbox.policy = policy;
        self.emit_intent(UiIntent::SetControlPolicy(policy));
    }

    pub fn clear_events(&mut self) {
        self.snapshot.sandbox.events.clear();
        self.emit_intent(UiIntent::ClearEvents);
    }

    pub fn toggle_event_filter(&mut self, kind: SimEventKind) {
        self.event_filter ^= kind.bit();
    }

    pub fn set_population_sort(&mut self, sort: PopulationSort) {
        self.population_sort = sort;
    }

    pub fn set_league_sort(&mut self, sort: LeagueSort) {
        self.league_sort = sort;
    }

    pub fn set_league_tier(&mut self, tier: Option<String>) {
        self.league_tier = tier;
    }

    pub fn request_capture(&mut self) {
        self.emit_intent(UiIntent::CaptureViewport);
    }

    pub fn reset_layout(&mut self) {
        // The default layout spans 5 workspaces (live / analytics / sandbox / ml / research).
        let keep_ws = self.workspaces.len().max(5);
        self.panels = Self::default_panels();
        self.workspaces = (1..=keep_ws).collect();
        self.next_z = 10;
        self.clamp_all_panels();
        self.switch_workspace(self.active_workspace.min(keep_ws - 1));
        self.layout_reset_requested = true;
        self.status_note = "layout reset".into();
    }

    // ---- camera rig ----

    pub fn follow_next_car(&mut self) {
        let n = self.snapshot.arena.scene.cars.len();
        if n == 0 {
            return;
        }
        self.follow_car = (self.follow_car + 1) % n;
        self.finalize_scene();
    }

    pub fn set_follow_car(&mut self, idx: usize) {
        if idx < self.snapshot.arena.scene.cars.len() {
            self.follow_car = idx;
            self.finalize_scene();
        }
    }

    pub fn set_camera_fov(&mut self, fov: f32) {
        if !fov.is_finite() {
            return;
        }
        self.camera_fov = fov.clamp(CAMERA_FOV_RANGE.0, CAMERA_FOV_RANGE.1);
        self.finalize_scene();
    }

    pub fn reset_orbit(&mut self) {
        self.orbit_yaw = ORBIT_DEFAULT_YAW;
        self.orbit_pitch = ORBIT_DEFAULT_PITCH;
        self.orbit_dist = ORBIT_DEFAULT_DIST;
        self.camera_fov = CAMERA_FOV_DEFAULT;
        self.finalize_scene();
    }

    /// Viewport drag start: switches to the orbit camera (seeded from the current view).
    pub fn begin_orbit_drag(&mut self) {
        if self.snapshot.arena.camera_mode != InspectorCameraMode::Orbit {
            self.set_camera_mode(InspectorCameraMode::Orbit);
        }
        self.orbit_drag_origin = Some((self.orbit_yaw, self.orbit_pitch));
    }

    /// Viewport drag move: `(dx, dy)` is the total pointer offset since the drag started.
    pub fn update_orbit_drag(&mut self, dx: f32, dy: f32) {
        let Some((yaw0, pitch0)) = self.orbit_drag_origin else {
            return;
        };
        self.orbit_yaw = (yaw0 - dx * 0.008).rem_euclid(std::f32::consts::TAU);
        self.orbit_pitch = (pitch0 + dy * 0.006).clamp(0.05, 1.50);
        self.finalize_scene();
    }

    pub fn end_orbit_drag(&mut self) {
        self.orbit_drag_origin = None;
    }

    /// Mouse wheel over the viewport: zooms every camera mode (positive `dy` = farther).
    pub fn zoom_camera(&mut self, dy: f32) {
        if !dy.is_finite() || dy == 0.0 {
            return;
        }
        let factor = (dy * 0.0015).clamp(-0.5, 0.5).exp();
        self.orbit_dist = (self.orbit_dist * factor).clamp(ORBIT_DIST_RANGE.0, ORBIT_DIST_RANGE.1);
        self.finalize_scene();
    }

    /// Distance multiplier applied to the follow cams (1.0 at the default orbit distance).
    pub fn zoom_factor(&self) -> f32 {
        self.orbit_dist / ORBIT_DEFAULT_DIST
    }

    fn seed_orbit_from_camera(&mut self) {
        let cam = &self.snapshot.arena.scene.camera;
        let center = self.snapshot.arena.scene.ball.pos;
        let rel = cam.eye - center;
        let dist = rel.length();
        if dist.is_finite() && dist > 1.0 {
            self.orbit_yaw = rel.y.atan2(rel.x);
            self.orbit_pitch = (rel.z / dist).clamp(-1.0, 1.0).asin().clamp(0.05, 1.50);
            self.orbit_dist = dist.clamp(ORBIT_DIST_RANGE.0, ORBIT_DIST_RANGE.1);
        }
    }

    /// Recomputes the presented camera and overlays from the live scene + camera rig:
    /// ball cam (behind the followed car, looking at the ball), car cam (chase along the
    /// car's forward axis), director (sideline tracking the ball), orbit (spherical rig
    /// around the ball), TOI arc from the live ball, FOV frustum and attention rays from
    /// the followed car.
    pub fn finalize_scene(&mut self) {
        let mode = self.snapshot.arena.camera_mode;
        let zoom = self.zoom_factor();
        let follow = self.follow_car;
        let (yaw, pitch, dist, fov) = (self.orbit_yaw, self.orbit_pitch, self.orbit_dist, self.camera_fov);
        let attention: Vec<(String, f32)> = self
            .snapshot
            .mind
            .attention
            .iter()
            .map(|a| (a.entity.clone(), a.weight))
            .collect();
        let scene = &mut self.snapshot.arena.scene;
        place_camera(scene, mode, follow, zoom, (yaw, pitch, dist));
        scene.camera.fov_deg = fov;
        scene.camera.up = Vec3::Z;

        if scene.show_toi_arc {
            scene.toi_arc_points = RenderSceneSnapshot::compute_analytical_toi_arc(
                scene.ball.pos,
                scene.ball.vel,
                scene.ball.radius,
                scene.arena_half_width,
                scene.arena_half_length,
                scene.arena_height,
                2.0,
                40,
            );
        } else {
            scene.toi_arc_points.clear();
        }

        let ego = scene.cars.get(follow).copied();
        scene.fov_frustum = ego.map(|c| {
            let eye = c.pos + c.rot.up() * 68.0 + c.rot.forward() * 35.0;
            FovFrustumSnapshot::from_pose(eye, c.rot, 110.0, 16.0 / 9.0, 2400.0)
        });

        scene.attention_rays.clear();
        if let Some(ego) = ego {
            let origin = ego.pos + Vec3::new(0.0, 0.0, 40.0);
            let mut targets: Vec<(String, Vec3)> = vec![("ball".to_owned(), scene.ball.pos)];
            let mut others: Vec<_> = scene
                .cars
                .iter()
                .enumerate()
                .filter(|(i, _)| *i != follow)
                .map(|(_, c)| c)
                .collect();
            others.sort_by(|a, b| {
                a.pos
                    .distance_sq(ego.pos)
                    .total_cmp(&b.pos.distance_sq(ego.pos))
            });
            for c in others {
                let mate = c.team == ego.team;
                let label = if mate { "mate" } else { "opponent" };
                targets.push((format!("{label} {}", c.id), c.pos));
            }
            for (i, (label, target)) in targets.into_iter().enumerate() {
                let (entity_label, weight) = attention
                    .get(i)
                    .map_or((label, 1.0 / (1.0 + i as f32)), |(name, w)| (name.clone(), *w));
                scene.attention_rays.push(AttentionRay {
                    origin,
                    target,
                    weight: weight.clamp(0.0, 1.0),
                    entity_label,
                });
            }
        }
        self.scene_dirty = true;
    }

    // ---- layout persistence ----

    pub fn layout(&self) -> UiLayout {
        UiLayout {
            version: 1,
            dark: self.dark,
            monochrome_3d: self.monochrome_3d,
            workspace_count: self.workspaces.len(),
            active_workspace: self.active_workspace,
            panels: self
                .panels
                .iter()
                .map(|p| {
                    // Persist the committed rect, not a half-finished gesture.
                    let (x, y) = p.drag_origin.unwrap_or((p.x, p.y));
                    let (w, h) = p.resize_origin.unwrap_or((p.w, p.h));
                    PanelLayout {
                        kind: p.kind,
                        workspace: p.workspace,
                        x,
                        y,
                        w,
                        h,
                        minimized: p.minimized,
                    }
                })
                .collect(),
            camera_mode: self.snapshot.arena.camera_mode,
            show_fov_cone: self.snapshot.arena.show_fov_cone,
            show_toi_arc: self.snapshot.arena.show_toi_arc,
            show_attention_rays: self.snapshot.arena.show_attention_rays,
            camera_fov: self.camera_fov,
            orbit_yaw: self.orbit_yaw.rem_euclid(std::f32::consts::TAU),
            orbit_pitch: self.orbit_pitch,
            orbit_dist: self.orbit_dist,
            follow_car: self.follow_car,
            event_filter: self.event_filter,
            population_sort: self.population_sort,
            league_sort: self.league_sort,
        }
    }

    /// Applies a persisted layout, ignoring any non-finite / out-of-range value.
    pub fn apply_layout(&mut self, layout: &UiLayout) {
        self.dark = layout.dark;
        self.monochrome_3d = layout.monochrome_3d;
        let max_ws_used = layout.panels.iter().map(|p| p.workspace).max().unwrap_or(0);
        // Panels absent from an older persisted layout keep their default workspace
        // (e.g. the ml / research panels added after a 3-workspace layout was saved):
        // make sure those workspaces exist so every panel stays reachable.
        let missing_max_ws = Self::default_panels()
            .iter()
            .filter(|d| !layout.panels.iter().any(|pl| pl.kind == d.kind))
            .map(|d| d.workspace)
            .max()
            .unwrap_or(0);
        let count = layout
            .workspace_count
            .max(max_ws_used + 1)
            .max(missing_max_ws + 1)
            .clamp(1, 9);
        self.workspaces = (1..=count).collect();
        for pl in &layout.panels {
            if pl.workspace >= count {
                continue;
            }
            if ![pl.x, pl.y, pl.w, pl.h].iter().all(|v| v.is_finite()) {
                continue;
            }
            let p = self.panel_mut(pl.kind);
            p.workspace = pl.workspace;
            p.x = pl.x;
            p.y = pl.y;
            p.w = pl.w.max(PANEL_MIN_W);
            p.h = pl.h.max(PANEL_MIN_H);
            p.minimized = pl.minimized;
        }
        self.clamp_all_panels();
        self.switch_workspace(layout.active_workspace.min(count - 1));

        let a = &mut self.snapshot.arena;
        a.camera_mode = layout.camera_mode;
        a.show_fov_cone = layout.show_fov_cone;
        a.show_toi_arc = layout.show_toi_arc;
        a.show_attention_rays = layout.show_attention_rays;
        a.scene.show_fov_cone = layout.show_fov_cone;
        a.scene.show_toi_arc = layout.show_toi_arc;
        a.scene.show_attention_rays = layout.show_attention_rays;
        a.scene.monochrome_mode = self.monochrome_3d;
        a.scene.dark_theme = self.dark;
        if layout.camera_fov.is_finite() {
            self.camera_fov = layout.camera_fov.clamp(CAMERA_FOV_RANGE.0, CAMERA_FOV_RANGE.1);
        }
        if layout.orbit_yaw.is_finite() {
            self.orbit_yaw = layout.orbit_yaw.rem_euclid(std::f32::consts::TAU);
        }
        if layout.orbit_pitch.is_finite() {
            self.orbit_pitch = layout.orbit_pitch.clamp(0.05, 1.50);
        }
        if layout.orbit_dist.is_finite() {
            self.orbit_dist = layout.orbit_dist.clamp(ORBIT_DIST_RANGE.0, ORBIT_DIST_RANGE.1);
        }
        self.follow_car = layout.follow_car;
        self.event_filter = layout.event_filter & EVENT_FILTER_ALL;
        self.population_sort = layout.population_sort;
        self.league_sort = layout.league_sort;
        self.finalize_scene();
    }
}

/// Places `scene.camera` for `mode`. Falls back to the orbit rig when the followed car is
/// missing or demolished-free data is unavailable.
fn place_camera(
    scene: &mut RenderSceneSnapshot,
    mode: InspectorCameraMode,
    follow: usize,
    zoom: f32,
    orbit: (f32, f32, f32),
) {
    let ball = scene.ball.pos;
    let car = scene.cars.get(follow).copied();
    let orbit_eye = |center: Vec3| {
        let (yaw, pitch, dist) = orbit;
        center
            + Vec3::new(
                dist * pitch.cos() * yaw.cos(),
                dist * pitch.cos() * yaw.sin(),
                dist * pitch.sin(),
            )
    };
    let (eye, target) = match (mode, car) {
        (InspectorCameraMode::BallCam, Some(c)) => {
            let dir = (ball - c.pos).with_z(0.0).normalized_or(c.rot.forward().with_z(0.0).normalized_or(Vec3::Y));
            let eye = c.pos - dir * (330.0 * zoom) + Vec3::new(0.0, 0.0, 120.0 + 90.0 * zoom);
            (eye, ball)
        }
        (InspectorCameraMode::CarCam, Some(c)) => {
            let fwd = c.rot.forward().with_z(0.0).normalized_or(Vec3::Y);
            let eye = c.pos - fwd * (330.0 * zoom) + Vec3::new(0.0, 0.0, 110.0 + 80.0 * zoom);
            (eye, c.pos + fwd * 700.0 + Vec3::new(0.0, 0.0, 60.0))
        }
        (InspectorCameraMode::Director, _) => {
            let anchor = Vec3::new(0.0, ball.y * 0.75, 0.0);
            let eye = anchor + Vec3::new(-(scene.arena_half_width + 1400.0) * zoom.max(0.4), 0.0, 1500.0 * zoom.max(0.4));
            (eye, Vec3::new(ball.x * 0.5, ball.y, ball.z.min(600.0) * 0.5))
        }
        _ => (orbit_eye(ball), ball),
    };
    scene.camera.eye = Vec3::new(eye.x, eye.y, eye.z.max(30.0));
    scene.camera.target = target;
}
