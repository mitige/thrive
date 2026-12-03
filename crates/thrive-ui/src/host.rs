#![forbid(unsafe_code)]

//! Live desktop host runner (`run_desktop_ui`) wiring `BoundedLatestSlot<UiSnapshot>`,
//! `UiIntentQueue`, and decoupled `HeadlessRenderer` (`rune::Pixels`) into `rune::App`,
//! plus PNG snapshot export utilities.

use crate::state::ThriveUiState;
use crate::telemetry::{BoundedLatestSlot, UiIntentQueue, UiSnapshot};
use crate::tokens::{MIN_H, MIN_W, TOP_BAR_H, VIEWPORT_H, VIEWPORT_W};
use crate::view::{UiHostState, view_for_state};
use anyhow::{Context, Result};
use parking_lot::Mutex;
use rune::{App, AppSpec, Cx, El, KeyEvent, Titlebar, Tx};
use std::path::Path;
use std::sync::Arc;
use std::time::Duration;
use thrive_render::{HeadlessRenderer, RenderSceneSnapshot};

struct PendingLaunch {
    telemetry: Arc<BoundedLatestSlot<UiSnapshot>>,
    intents: Arc<UiIntentQueue>,
    enable_renderer: bool,
}

static PENDING_LAUNCH: Mutex<Option<PendingLaunch>> = Mutex::new(None);

fn init_desktop_shell() -> DesktopShell {
    if let Some(cfg) = PENDING_LAUNCH.lock().take() {
        DesktopShell::new(cfg.telemetry, cfg.intents, cfg.enable_renderer)
    } else {
        DesktopShell::new(
            Arc::new(BoundedLatestSlot::with_initial(UiSnapshot::training())),
            Arc::new(UiIntentQueue::default()),
            false,
        )
    }
}

/// Live desktop shell owning presentation state, telemetry slot, intent queue,
/// and decoupled headless 3D renderer.
pub struct DesktopShell {
    pub ui: ThriveUiState,
    telemetry: Arc<BoundedLatestSlot<UiSnapshot>>,
    intents: Arc<UiIntentQueue>,
    last_telemetry_seq: u64,
    renderer: Option<HeadlessRenderer>,
    render_dirty: bool,
}

impl UiHostState for DesktopShell {
    fn ui_mut(&mut self) -> &mut ThriveUiState {
        &mut self.ui
    }
}

impl DesktopShell {
    pub fn new(
        telemetry: Arc<BoundedLatestSlot<UiSnapshot>>,
        intents: Arc<UiIntentQueue>,
        enable_renderer: bool,
    ) -> Self {
        let (last_telemetry_seq, initial_snap) = telemetry
            .latest()
            .map(|(seq, arc)| (seq, (*arc).clone()))
            .unwrap_or_else(|| (0, UiSnapshot::training()));
        let mut ui = ThriveUiState::from_snapshot(initial_snap);
        let mut renderer = if enable_renderer {
            match HeadlessRenderer::new(1280, 720) {
                Ok(mut r) => {
                    r.set_pipelined_readback(true);
                    Some(r)
                }
                Err(err) => {
                    eprintln!("thrive-ui: headless 3d renderer unavailable ({err:#})");
                    None
                }
            }
        } else {
            None
        };
        if let Some(ref mut r) = renderer {
            let recycled = std::mem::take(&mut ui.viewport_recycle_buf);
            let (updated, w, h, buf) = r.render_swap(&ui.snapshot.arena.scene, recycled);
            if updated {
                ui.upload_rgba_frame(w, h, buf);
            } else {
                ui.viewport_recycle_buf = buf;
            }
        }
        Self {
            ui,
            telemetry,
            intents,
            last_telemetry_seq,
            renderer,
            render_dirty: false,
        }
    }

    /// Synchronizes latest snapshot, flushes intents, and streams a 3D frame into `rune::Pixels`.
    pub fn poll_step(&mut self) -> bool {
        let mut changed = false;

        if let Some(newer) = self.telemetry.take_if_newer(&mut self.last_telemetry_seq) {
            self.ui.apply_snapshot((*newer).clone());
            self.render_dirty = true;
            changed = true;
        }

        let drained = self.ui.drain_intents();
        if !drained.is_empty() {
            self.intents.push_batch(drained);
            self.render_dirty = true;
            changed = true;
        }

        if let Some(ref mut r) = self.renderer {
            let (target_w, target_h) = (
                (self.ui.viewport_w.round() as u32).clamp(320, 1280),
                (self.ui.viewport_h.round() as u32).clamp(200, 720),
            );
            if r.width() != target_w || r.height() != target_h {
                r.resize(target_w, target_h);
                self.render_dirty = true;
            }
            if self.render_dirty {
                let recycled = std::mem::take(&mut self.ui.viewport_recycle_buf);
                let (updated, w, h, buf) = r.render_swap(&self.ui.snapshot.arena.scene, recycled);
                if updated {
                    self.ui.upload_rgba_frame(w, h, buf);
                } else {
                    self.ui.viewport_recycle_buf = buf;
                }
                self.render_dirty = false;
                changed = true;
            }
        }

        changed
    }
}

fn render_shell(shell: &DesktopShell, _cx: &mut Cx<DesktopShell>) -> El {
    view_for_state::<DesktopShell>(&shell.ui)
}

fn poll_shell(shell: &mut DesktopShell, _now: f64, tx: &mut Tx) -> bool {
    if shell.ui.quit_requested {
        tx.close_window();
        return false;
    }
    let changed = shell.poll_step();
    tx.wake_after(Duration::from_millis(33));
    changed
}

fn on_key_shell(shell: &mut DesktopShell, ev: &KeyEvent, _tx: &mut Tx) -> bool {
    let handled = shell.ui.handle_key_event(ev);
    if handled {
        shell.render_dirty = true;
    }
    handled
}

/// Constructs the configured Rune `App<DesktopShell>` with all 8 named scenes registered.
pub fn build_desktop_app(
    telemetry: Arc<BoundedLatestSlot<UiSnapshot>>,
    intents: Arc<UiIntentQueue>,
    enable_renderer: bool,
) -> App<DesktopShell> {
    *PENDING_LAUNCH.lock() = Some(PendingLaunch {
        telemetry,
        intents,
        enable_renderer,
    });
    let spec = AppSpec {
        min_size: Some((MIN_W, MIN_H)),
        poll: Some(poll_shell),
        on_key: Some(on_key_shell),
        scenes: &[
            ("dark", |s: &mut DesktopShell| s.ui = ThriveUiState::named_scene("dark")),
            ("light", |s: &mut DesktopShell| s.ui = ThriveUiState::named_scene("light")),
            ("empty", |s: &mut DesktopShell| s.ui = ThriveUiState::named_scene("empty")),
            ("training", |s: &mut DesktopShell| s.ui = ThriveUiState::named_scene("training")),
            ("veto", |s: &mut DesktopShell| s.ui = ThriveUiState::named_scene("veto")),
            ("dusk", |s: &mut DesktopShell| s.ui = ThriveUiState::named_scene("dusk")),
            ("workspace", |s: &mut DesktopShell| s.ui = ThriveUiState::named_scene("workspace")),
            ("minimized", |s: &mut DesktopShell| s.ui = ThriveUiState::named_scene("minimized")),
        ],
        ..AppSpec::new(
            "thrive",
            (VIEWPORT_W, VIEWPORT_H),
            init_desktop_shell,
            render_shell,
        )
    };
    App::new(spec).titlebar(Titlebar::new(TOP_BAR_H).controls(false))
}

/// Launches the live monochrome desktop window wired to `telemetry` and `intents`.
pub fn run_desktop_ui(
    telemetry: Arc<BoundedLatestSlot<UiSnapshot>>,
    intents: Arc<UiIntentQueue>,
) -> Result<()> {
    let app = build_desktop_app(telemetry, intents, true);
    app.run();
    Ok(())
}

/// Encodes an RGBA8 image buffer to a lossless PNG file on disk.
pub fn write_png(path: &Path, width: u32, height: u32, rgba: &[u8]) -> Result<()> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)
            .with_context(|| format!("failed to create directory {}", parent.display()))?;
    }
    let file = std::fs::File::create(path)
        .with_context(|| format!("failed to create png {}", path.display()))?;
    let mut encoder = png::Encoder::new(std::io::BufWriter::new(file), width, height);
    encoder.set_color(png::ColorType::Rgba);
    encoder.set_depth(png::BitDepth::Eight);
    let mut writer = encoder
        .write_header()
        .context("failed to write png header")?;
    writer
        .write_image_data(rgba)
        .context("failed to write png pixel data")?;
    Ok(())
}

/// Renders a 3D stadium scene with `renderer` and saves it directly to `path`.
pub fn save_headless_3d_snapshot(
    renderer: &mut HeadlessRenderer,
    scene: &RenderSceneSnapshot,
    path: &Path,
    scratch_rgba: &mut Vec<u8>,
) -> Result<()> {
    renderer.set_pipelined_readback(false);
    let ok = renderer.render_into(scene, scratch_rgba);
    if !ok {
        anyhow::bail!("headless renderer did not produce a frame for {}", path.display());
    }
    write_png(path, renderer.width(), renderer.height(), scratch_rgba)
}
