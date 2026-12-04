#![forbid(unsafe_code)]

//! Live desktop host runner (`run_desktop_ui`) wiring `BoundedLatestSlot<UiSnapshot>`,
//! `UiIntentQueue`, and decoupled `HeadlessRenderer` (`rune::Pixels`) into `rune::App`,
//! plus PNG snapshot export utilities.

use crate::state::{ThriveUiState, UiLayout};
use crate::telemetry::{BoundedLatestSlot, UiIntent, UiIntentQueue, UiSnapshot};
use crate::tokens::{MIN_H, MIN_W, TOP_BAR_H, VIEWPORT_H, VIEWPORT_W};
use crate::view::{UiHostState, view_for_state};
use anyhow::{Context, Result};
use parking_lot::Mutex;
use rune::{App, AppSpec, Cx, El, KeyEvent, Titlebar, Tx};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};
use thrive_render::{HeadlessRenderer, RenderSceneSnapshot};

struct PendingLaunch {
    telemetry: Arc<BoundedLatestSlot<UiSnapshot>>,
    intents: Arc<UiIntentQueue>,
    enable_renderer: bool,
    layout_path: Option<PathBuf>,
    job_options: Option<Arc<Mutex<BTreeMap<String, String>>>>,
}

/// Shared edited job options: the shell mirrors shell-local `SetJobOption` intents here;
/// the `thrive-cli` job runner reads them when `StartJob` spawns the subprocess.
pub type JobOptionsHandle = Arc<Mutex<BTreeMap<String, String>>>;

/// Largest research file text kept for the viewer (bytes).
const RESEARCH_TEXT_CAP: usize = 256 * 1024;

/// Debounce between the last layout change and the write to disk.
const LAYOUT_SAVE_DEBOUNCE: Duration = Duration::from_millis(800);

/// `$THRIVE_UI_LAYOUT`, else `$XDG_CONFIG_HOME/thrive/ui_layout.json`,
/// else `~/.config/thrive/ui_layout.json`.
pub fn default_layout_path() -> Option<PathBuf> {
    if let Some(p) = std::env::var_os("THRIVE_UI_LAYOUT").filter(|v| !v.is_empty()) {
        return Some(PathBuf::from(p));
    }
    let base = std::env::var_os("XDG_CONFIG_HOME")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
        .or_else(|| std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".config")))?;
    Some(base.join("thrive").join("ui_layout.json"))
}

/// Reads a persisted layout; `None` when absent or unreadable (never fatal).
pub fn load_layout(path: &Path) -> Option<UiLayout> {
    let raw = std::fs::read(path).ok()?;
    match serde_json::from_slice::<UiLayout>(&raw) {
        Ok(layout) => Some(layout),
        Err(err) => {
            eprintln!("thrive-ui: ignoring unreadable layout {} ({err})", path.display());
            None
        }
    }
}

/// Atomic write (temp file + rename) so a crash never leaves a torn layout.
pub fn save_layout(path: &Path, layout: &UiLayout) -> Result<()> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)
            .with_context(|| format!("failed to create directory {}", parent.display()))?;
    }
    let tmp = path.with_extension("json.tmp");
    let json = serde_json::to_vec_pretty(layout).context("failed to encode layout")?;
    std::fs::write(&tmp, json).with_context(|| format!("failed to write {}", tmp.display()))?;
    std::fs::rename(&tmp, path)
        .with_context(|| format!("failed to move layout into {}", path.display()))?;
    Ok(())
}

/// Keeps only the last of each run of consecutive slider intents of the same kind
/// (a drag emits one per frame; the host only needs the final value).
pub fn coalesce_intents(intents: Vec<UiIntent>) -> Vec<UiIntent> {
    let mut out: Vec<UiIntent> = Vec::with_capacity(intents.len());
    for intent in intents {
        let same_run = matches!(
            (out.last(), &intent),
            (Some(UiIntent::SetPlaybackSpeed(_)), UiIntent::SetPlaybackSpeed(_))
                | (Some(UiIntent::SetGravity(_)), UiIntent::SetGravity(_))
        );
        if same_run {
            out.pop();
        }
        out.push(intent);
    }
    out
}

static PENDING_LAUNCH: Mutex<Option<PendingLaunch>> = Mutex::new(None);

fn init_desktop_shell() -> DesktopShell {
    if let Some(cfg) = PENDING_LAUNCH.lock().take() {
        let mut shell = DesktopShell::new(cfg.telemetry, cfg.intents, cfg.enable_renderer);
        if let Some(path) = cfg.layout_path {
            shell.enable_layout_persistence(path);
        }
        if let Some(handle) = cfg.job_options {
            shell.set_job_options_handle(handle);
        }
        shell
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
    layout_path: Option<PathBuf>,
    saved_layout: Option<UiLayout>,
    layout_changed_at: Option<Instant>,
    capture_dir: PathBuf,
    job_options: Option<JobOptionsHandle>,
    /// Root the shell-local research reader resolves relative paths against.
    research_root: PathBuf,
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
            layout_path: None,
            saved_layout: None,
            layout_changed_at: None,
            capture_dir: PathBuf::from("results/ui_snapshots"),
            job_options: None,
            research_root: PathBuf::from("."),
        }
    }

    /// Shared options handle the job runner reads at `StartJob` (see `JobOptionsHandle`).
    pub fn set_job_options_handle(&mut self, handle: JobOptionsHandle) {
        self.job_options = Some(handle);
    }

    /// Root for the shell-local research reader (default: the working directory).
    pub fn set_research_root(&mut self, root: PathBuf) {
        self.research_root = root;
    }

    /// Loads the persisted layout from `path` (if any) and saves later changes there.
    pub fn enable_layout_persistence(&mut self, path: PathBuf) {
        if let Some(layout) = load_layout(&path) {
            self.ui.apply_layout(&layout);
            self.render_dirty = true;
        }
        self.saved_layout = Some(self.ui.layout());
        self.layout_path = Some(path);
    }

    /// Directory receiving `capture-*.png` files.
    pub fn set_capture_dir(&mut self, dir: PathBuf) {
        self.capture_dir = dir;
    }

    fn gesture_active(&self) -> bool {
        self.ui.orbit_drag_origin.is_some()
            || self
                .ui
                .panels
                .iter()
                .any(|p| p.drag_origin.is_some() || p.resize_origin.is_some())
    }

    /// Writes the layout now if it differs from the last saved one.
    pub fn flush_layout(&mut self) {
        let Some(path) = self.layout_path.clone() else {
            return;
        };
        let layout = self.ui.layout();
        if self.saved_layout.as_ref() == Some(&layout) {
            return;
        }
        match save_layout(&path, &layout) {
            Ok(()) => self.saved_layout = Some(layout),
            Err(err) => eprintln!("thrive-ui: layout not saved ({err:#})"),
        }
        self.layout_changed_at = None;
    }

    fn tick_layout_persistence(&mut self) {
        if self.layout_path.is_none() {
            return;
        }
        if std::mem::take(&mut self.ui.layout_reset_requested) {
            self.flush_layout();
            return;
        }
        if self.gesture_active() {
            return;
        }
        let differs = self.saved_layout.as_ref() != Some(&self.ui.layout());
        if !differs {
            self.layout_changed_at = None;
            return;
        }
        let since = *self.layout_changed_at.get_or_insert_with(Instant::now);
        if since.elapsed() >= LAYOUT_SAVE_DEBOUNCE {
            self.flush_layout();
        }
    }

    /// Saves the current 3D scene as `capture-<unix ms>.png`; reports in `status_note`.
    fn capture_viewport(&mut self) {
        let Some(ref mut r) = self.renderer else {
            self.ui.status_note = "capture unavailable: no 3d renderer on this host".into();
            return;
        };
        let stamp = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_millis())
            .unwrap_or(0);
        let path = self.capture_dir.join(format!("capture-{stamp}.png"));
        let mut scratch = Vec::new();
        let result = save_headless_3d_snapshot(r, &self.ui.snapshot.arena.scene, &path, &mut scratch);
        r.set_pipelined_readback(true);
        self.ui.status_note = match result {
            Ok(()) => format!("saved {}", path.display()),
            Err(err) => format!("capture failed: {err:#}"),
        };
        self.render_dirty = true;
    }

    /// Shell-local research reader: validates the path against the read-only roots,
    /// refuses symlinks, reads at most `RESEARCH_TEXT_CAP` bytes, and strips ANSI /
    /// control sequences before the text reaches the pure view.
    fn open_research_file(&mut self, path: &str) {
        self.ui.research_selected = path.to_owned();
        if !safe_research_path(path) {
            self.ui.research_text =
                "refused: research reader only opens literature/, research/, spec/, results/*.md"
                    .into();
            return;
        }
        let full = self.research_root.join(path);
        let meta = match std::fs::symlink_metadata(&full) {
            Ok(m) => m,
            Err(err) => {
                self.ui.research_text = format!("unreadable: {err}");
                return;
            }
        };
        if meta.file_type().is_symlink() || !meta.is_file() {
            self.ui.research_text = "refused: not a regular file (symlinks are not followed)".into();
            return;
        }
        match std::fs::read(&full) {
            Ok(bytes) => {
                let capped = &bytes[..bytes.len().min(RESEARCH_TEXT_CAP)];
                self.ui.research_text = sanitize_research_text(&String::from_utf8_lossy(capped));
            }
            Err(err) => self.ui.research_text = format!("unreadable: {err}"),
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
            let (local, forward): (Vec<_>, Vec<_>) =
                drained.into_iter().partition(UiIntent::is_shell_local);
            for intent in local {
                match intent {
                    UiIntent::CaptureViewport => self.capture_viewport(),
                    UiIntent::SetJobOption { key, value } => {
                        // UI-local until StartJob: mirror into the shared handle the
                        // job runner reads when it spawns the subprocess.
                        if let Some(handle) = &self.job_options {
                            handle.lock().insert(key, value);
                        }
                    }
                    UiIntent::OpenResearchFile(path) => self.open_research_file(&path),
                    _ => {}
                }
            }
            let forward = coalesce_intents(forward);
            if !forward.is_empty() {
                let n = forward.len() as u64;
                let dropped = self.intents.push_batch(forward) as u64;
                // Dropped intents will never be applied: keep the counters comparable.
                self.ui.intents_forwarded = (self.ui.intents_forwarded + n).saturating_sub(dropped);
            }
            self.render_dirty = true;
            changed = true;
        }

        if std::mem::take(&mut self.ui.scene_dirty) {
            self.render_dirty = true;
            changed = true;
        }

        self.tick_layout_persistence();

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

/// Read-only research roots: relative paths only, no `..`, no symlinks (checked by the
/// caller), `results/` limited to top-level `*.md` gate reports.
fn safe_research_path(path: &str) -> bool {
    if path.is_empty() || path.starts_with('/') || path.contains('\\') {
        return false;
    }
    if path.split('/').any(|c| c == ".." || c.is_empty()) {
        return false;
    }
    path.starts_with("literature/")
        || path.starts_with("research/")
        || path.starts_with("spec/")
        || (path.starts_with("results/")
            && path.ends_with(".md")
            && !path["results/".len()..].contains('/'))
}

/// Strips ANSI CSI/OSC escape sequences and C0/C1 control characters (keeping `\n` / `\t`),
/// capping the output at `RESEARCH_TEXT_CAP` bytes. The view additionally lowercases via `lc`.
fn sanitize_research_text(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len().min(RESEARCH_TEXT_CAP));
    let mut chars = raw.chars().peekable();
    while let Some(c) = chars.next() {
        match c {
            '\u{1b}' => {
                let next = chars.peek().copied();
                match next {
                    Some('[') => {
                        chars.next();
                        for n in chars.by_ref() {
                            if ('\u{40}'..='\u{7e}').contains(&n) {
                                break;
                            }
                        }
                    }
                    Some(']') => {
                        chars.next();
                        let mut prev_esc = false;
                        for n in chars.by_ref() {
                            if n == '\u{7}' || (prev_esc && n == '\\') {
                                break;
                            }
                            prev_esc = n == '\u{1b}';
                        }
                    }
                    _ => {
                        chars.next();
                    }
                }
            }
            '\n' | '\t' => out.push(c),
            c if (c as u32) < 0x20 || ((c as u32) >= 0x7f && (c as u32) <= 0x9f) => {}
            c => out.push(c),
        }
        if out.len() >= RESEARCH_TEXT_CAP {
            break;
        }
    }
    out
}

fn render_shell(shell: &DesktopShell, _cx: &mut Cx<DesktopShell>) -> El {
    view_for_state::<DesktopShell>(&shell.ui)
}

fn poll_shell(shell: &mut DesktopShell, _now: f64, tx: &mut Tx) -> bool {
    if shell.ui.quit_requested {
        shell.flush_layout();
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
/// Layout persistence stays off here (tests); `run_desktop_ui` turns it on.
pub fn build_desktop_app(
    telemetry: Arc<BoundedLatestSlot<UiSnapshot>>,
    intents: Arc<UiIntentQueue>,
    enable_renderer: bool,
) -> App<DesktopShell> {
    *PENDING_LAUNCH.lock() = Some(PendingLaunch {
        telemetry,
        intents,
        enable_renderer,
        layout_path: None,
        job_options: None,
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
            ("ml", |s: &mut DesktopShell| s.ui = ThriveUiState::named_scene("ml")),
            ("research", |s: &mut DesktopShell| s.ui = ThriveUiState::named_scene("research")),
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
    if let Some(cfg) = PENDING_LAUNCH.lock().as_mut() {
        cfg.layout_path = default_layout_path();
    }
    app.run();
    Ok(())
}

/// Same as [`run_desktop_ui`], plus the shared job-options handle: shell-local
/// `SetJobOption` edits are mirrored there so the `thrive-cli` job runner can read
/// them when `StartJob` spawns the selected subprocess.
pub fn run_desktop_ui_with_job_options(
    telemetry: Arc<BoundedLatestSlot<UiSnapshot>>,
    intents: Arc<UiIntentQueue>,
    job_options: JobOptionsHandle,
) -> Result<()> {
    let app = build_desktop_app(telemetry, intents, true);
    if let Some(cfg) = PENDING_LAUNCH.lock().as_mut() {
        cfg.layout_path = default_layout_path();
        cfg.job_options = Some(job_options);
    }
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
