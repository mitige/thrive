#![forbid(unsafe_code)]

//! Pure UI state for `thrive-ui`: six floatable, draggable, minimizable panels,
//! dynamic `Super+Alt+Arrow` workspaces, viewport clamping + Escape drag rollback,
//! zero-alloc 3D `rune::Pixels` swap, and intent emission.

use crate::telemetry::{
    InspectorCameraMode, MotorProfileMode, PlantedTrap, TeamFormat, UiIntent, UiSnapshot,
};
use crate::tokens::{MIN_H, MIN_W, TOP_BAR_H, VIEWPORT_H, VIEWPORT_W};
use rune::{Key, KeyEvent, Pixels};

/// The six exact lowercase floating panels specified in `spec/06-sober-rune-ui.md §3.2`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PanelKind {
    Arena,
    Choice,
    Population,
    Mind,
    League,
    System,
}

impl PanelKind {
    pub const ALL: [Self; 6] = [
        Self::Arena,
        Self::Choice,
        Self::Population,
        Self::Mind,
        Self::League,
        Self::System,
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
        }
    }
}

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

    pub snapshot: UiSnapshot,
    pub pending_intents: Vec<UiIntent>,
    pub viewport_pixels: Pixels,
    pub viewport_recycle_buf: Vec<u8>,
    pub quit_requested: bool,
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
    pub fn default_panels() -> Vec<FloatingPanel> {
        vec![
            FloatingPanel {
                kind: PanelKind::Arena,
                workspace: 0,
                x: 16.0,
                y: 56.0,
                w: 316.0,
                h: 334.0,
                minimized: false,
                z_order: 1,
                drag_origin: None,
            },
            FloatingPanel {
                kind: PanelKind::Choice,
                workspace: 0,
                x: 16.0,
                y: 402.0,
                w: 316.0,
                h: 342.0,
                minimized: false,
                z_order: 2,
                drag_origin: None,
            },
            FloatingPanel {
                kind: PanelKind::Population,
                workspace: 0,
                x: 948.0,
                y: 56.0,
                w: 316.0,
                h: 334.0,
                minimized: false,
                z_order: 3,
                drag_origin: None,
            },
            FloatingPanel {
                kind: PanelKind::Mind,
                workspace: 0,
                x: 948.0,
                y: 402.0,
                w: 316.0,
                h: 342.0,
                minimized: false,
                z_order: 4,
                drag_origin: None,
            },
            FloatingPanel {
                kind: PanelKind::League,
                workspace: 1,
                x: 16.0,
                y: 56.0,
                w: 616.0,
                h: 688.0,
                minimized: false,
                z_order: 5,
                drag_origin: None,
            },
            FloatingPanel {
                kind: PanelKind::System,
                workspace: 1,
                x: 648.0,
                y: 56.0,
                w: 616.0,
                h: 688.0,
                minimized: false,
                z_order: 6,
                drag_origin: None,
            },
        ]
    }

    pub fn from_snapshot(snapshot: UiSnapshot) -> Self {
        let training_active = snapshot.training_active;
        let dusk_active = snapshot.mind.dusk_active;
        let motor_profile = snapshot.motor_profile;
        let monochrome_3d = snapshot.arena.scene.monochrome_mode;
        Self {
            dark: true,
            training_active,
            dusk_active,
            motor_profile,
            monochrome_3d,
            workspaces: vec![1, 2],
            active_workspace: 0,
            panels: Self::default_panels(),
            focused_panel: PanelKind::Arena,
            next_z: 10,
            viewport_w: VIEWPORT_W,
            viewport_h: VIEWPORT_H,
            snapshot,
            pending_intents: Vec::new(),
            viewport_pixels: Pixels::new(),
            viewport_recycle_buf: Vec::new(),
            quit_requested: false,
        }
    }

    /// Named scene state builders matching the 8 required test/snapshot scenes:
    /// `dark`, `light`, `empty`, `training`, `veto`, `dusk`, `workspace`, `minimized`.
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
                s.snapshot.arena.scene.camera.eye = thrive_math::Vec3::new(2680.0, -2950.0, 1480.0);
                s
            }
            "minimized" => {
                let mut s = Self::from_snapshot(UiSnapshot::training());
                s.toggle_minimize(PanelKind::Choice);
                s.toggle_minimize(PanelKind::Mind);
                s.snapshot.arena.scene.camera.eye = thrive_math::Vec3::new(-1200.0, -2850.0, 860.0);
                s
            }
            _ => Self::from_snapshot(UiSnapshot::training()),
        }
    }

    pub fn apply_snapshot(&mut self, mut snapshot: UiSnapshot) {
        snapshot.arena.scene.monochrome_mode = self.monochrome_3d;
        snapshot.arena.scene.dark_theme = self.dark;
        self.training_active = snapshot.training_active;
        self.dusk_active = snapshot.mind.dusk_active;
        self.motor_profile = snapshot.motor_profile;
        self.snapshot = snapshot;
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

    pub fn clamp_all_panels(&mut self) {
        let vw = self.viewport_w;
        let vh = self.viewport_h;
        let max_x = (vw - 140.0).max(8.0);
        let max_y = (vh - 48.0).max(TOP_BAR_H + 4.0);
        for p in &mut self.panels {
            p.x = p.x.clamp(8.0, max_x);
            p.y = p.y.clamp(TOP_BAR_H + 4.0, max_y);
        }
    }

    /// Cancels any active panel header drag and rolls the panel back to `drag_origin`.
    pub fn cancel_active_drag(&mut self) -> bool {
        let mut rolled_back = false;
        for p in &mut self.panels {
            if let Some((ox, oy)) = p.drag_origin.take() {
                p.x = ox;
                p.y = oy;
                rolled_back = true;
            }
        }
        rolled_back
    }

    /// Handles global keyboard shortcuts:
    /// - `Super + Alt + Arrow` (or `Ctrl + Alt + Shift + Arrow`) workspace creation & carry.
    /// - `Escape` cancels an active drag and restores `drag_origin`.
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
        false
    }

    // ---- Top-bar & panel control mutators (update local UI state + push host intent) ----

    pub fn toggle_training(&mut self) {
        self.training_active = !self.training_active;
        self.snapshot.training_active = self.training_active;
        let active = self.training_active;
        self.emit_intent(UiIntent::SetTraining(active));
    }

    pub fn trigger_dusk(&mut self) {
        self.dusk_active = !self.dusk_active;
        self.snapshot.mind.dusk_active = self.dusk_active;
        if self.dusk_active {
            self.snapshot.mind.dusk_phase = "phase 1 replay".into();
        } else {
            self.snapshot.mind.dusk_phase = "awake".into();
        }
        self.emit_intent(UiIntent::TriggerDusk);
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
        let mono = self.monochrome_3d;
        self.emit_intent(UiIntent::SetMonochrome3d(mono));
    }

    pub fn toggle_dark(&mut self) {
        self.dark = !self.dark;
        self.snapshot.arena.scene.dark_theme = self.dark;
    }

    pub fn step_arena(&mut self, delta: i32) {
        let total = self.snapshot.arena.total_arenas.max(1) as i32;
        let next = (self.snapshot.arena.arena_idx as i32 + delta).rem_euclid(total) as u16;
        self.snapshot.arena.arena_idx = next;
        self.emit_intent(UiIntent::SelectArena(next));
    }

    pub fn set_team_format(&mut self, fmt: TeamFormat) {
        self.snapshot.arena.team_format = fmt;
        self.emit_intent(UiIntent::SetTeamFormat(fmt));
    }

    pub fn set_playback_speed(&mut self, speed: f32) {
        self.snapshot.arena.playback_speed = speed;
        self.emit_intent(UiIntent::SetPlaybackSpeed(speed));
    }

    pub fn set_camera_mode(&mut self, mode: InspectorCameraMode) {
        self.snapshot.arena.camera_mode = mode;
        self.emit_intent(UiIntent::SetCameraMode(mode));
    }

    pub fn toggle_fov_cone(&mut self) {
        self.snapshot.arena.show_fov_cone = !self.snapshot.arena.show_fov_cone;
        self.snapshot.arena.scene.show_fov_cone = self.snapshot.arena.show_fov_cone;
        self.emit_overlays_intent();
    }

    pub fn toggle_toi_arc(&mut self) {
        self.snapshot.arena.show_toi_arc = !self.snapshot.arena.show_toi_arc;
        self.snapshot.arena.scene.show_toi_arc = self.snapshot.arena.show_toi_arc;
        self.emit_overlays_intent();
    }

    pub fn toggle_attention_rays(&mut self) {
        self.snapshot.arena.show_attention_rays = !self.snapshot.arena.show_attention_rays;
        self.snapshot.arena.scene.show_attention_rays = self.snapshot.arena.show_attention_rays;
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

    pub fn toggle_rlbot_bridge(&mut self) {
        self.snapshot.league.rlbot_v5_connected = !self.snapshot.league.rlbot_v5_connected;
        let connected = self.snapshot.league.rlbot_v5_connected;
        self.emit_intent(UiIntent::SetRlBotBridge(connected));
    }

    pub fn request_checkpoint_verify(&mut self) {
        self.snapshot.system.checkpoint_verified = true;
        self.emit_intent(UiIntent::SaveAndVerifyCheckpoint);
    }
}
