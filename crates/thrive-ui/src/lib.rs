#![forbid(unsafe_code)]

//! Sober zero-chroma `OKLab` lowercase Rune UI (`anomalyco/rune @ 4525bf1`),
//! strictly honoring MAGI anchor `magi_0003_f2d65c` and `spec/06-sober-rune-ui.md`.

pub mod host;
pub mod state;
pub mod telemetry;
pub mod tokens;
pub mod view;

pub use host::{
    DesktopShell, JobOptionsHandle, build_desktop_app, coalesce_intents, default_layout_path,
    load_layout, run_desktop_ui, run_desktop_ui_with_job_options, save_headless_3d_snapshot,
    save_layout, write_png,
};
pub use state::{
    CAMERA_FOV_DEFAULT, CAMERA_FOV_RANGE, EVENT_FILTER_ALL, FloatingPanel, LeagueSort,
    ORBIT_DIST_RANGE, PanelKind, PanelLayout, PopulationSort, ThriveUiState, UiLayout,
};
pub use telemetry::{
    ArenaTelemetry, BallLaunch, BoundedLatestSlot, CarTelemetry, CheckpointEntry, ChoiceTelemetry,
    ControlPolicy, DEFAULT_GRAVITY_Z, DriveReading, EntityAttention, EvalSuite, GRAVITY_RANGE,
    GateReport, InspectorCameraMode, JobKind, JobOptionKind, JobOptionSpec, JobPhase, JobRecord,
    JobsTelemetry, KillSwitchEntry, LeagueBotEntry, LeagueTelemetry, MindSummary, MindTelemetry,
    MotorProfileMode, PlantedTrap, PopulationTelemetry, ResearchTelemetry, SPEED_RANGE,
    SandboxTelemetry, SimEventEntry, SimEventKind, StickTrace, SystemTelemetry, TeamFormat,
    UiIntent, UiIntentQueue, UiSnapshot,
};
pub use tokens::{
    FONT_BODY, FONT_LABEL, FONT_MICRO, FONT_MONO, FONT_PANEL, FONT_STAT, MIN_H, MIN_W, MonoTheme,
    PANEL_HEADER_H, PANEL_PADDING, PANEL_RADIUS, TOP_BAR_H, VIEWPORT_H, VIEWPORT_W, lc,
};
pub use view::{UiHostState, view_for, view_for_state};

#[cfg(test)]
mod tests;
