#![forbid(unsafe_code)]

//! Sober zero-chroma `OKLab` lowercase Rune UI (`anomalyco/rune @ 4525bf1`),
//! strictly honoring MAGI anchor `magi_0003_f2d65c` and `spec/06-sober-rune-ui.md`.

pub mod host;
pub mod state;
pub mod telemetry;
pub mod tokens;
pub mod view;

pub use host::{DesktopShell, build_desktop_app, run_desktop_ui, save_headless_3d_snapshot, write_png};
pub use state::{FloatingPanel, PanelKind, ThriveUiState};
pub use telemetry::{
    ArenaTelemetry, BoundedLatestSlot, ChoiceTelemetry, DriveReading, EntityAttention,
    InspectorCameraMode, KillSwitchEntry, LeagueBotEntry, LeagueTelemetry, MindSummary,
    MindTelemetry, MotorProfileMode, PlantedTrap, PopulationTelemetry, StickTrace,
    SystemTelemetry, TeamFormat, UiIntent, UiIntentQueue, UiSnapshot,
};
pub use tokens::{
    FONT_BODY, FONT_LABEL, FONT_MICRO, FONT_MONO, FONT_PANEL, FONT_STAT, MIN_H, MIN_W, MonoTheme,
    PANEL_HEADER_H, PANEL_PADDING, PANEL_RADIUS, TOP_BAR_H, VIEWPORT_H, VIEWPORT_W, lc,
};
pub use view::{UiHostState, view_for, view_for_state};

#[cfg(test)]
mod tests;
