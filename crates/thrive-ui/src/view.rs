#![forbid(unsafe_code)]

//! Pure monochrome lowercase `OKLab` Rune UI view (`view_for(&ThriveUiState) -> El`).
//!
//! Zero CUDA, zero filesystem, zero network, and zero physics I/O.
//! Strictly enforces every MAGI law (`magi_0003_f2d65c`) and `spec/06-sober-rune-ui.md`:
//! - Strict zero-chroma `OKLab` grayscale (`a = 0.0, b = 0.0`) in dark & light themes.
//! - Full lowercase everywhere (`lc`), zero middle-dot (`·`) separators.
//! - Zero hero sections, zero status footers (the top-bar `dock-bar` renders ONLY
//!   when >= 1 panel is minimized), zero double titles, zero eyebrows, zero panel meta.
//! - Panel headers contain ONLY the single lowercase title + `–` diminish button.
//! - Scrollable bodies explicitly bind `.w(panel.w - PANEL_PADDING * 2.0)`.

use crate::state::{
    CAMERA_FOV_RANGE, FloatingPanel, LeagueSort, ORBIT_DIST_RANGE, PanelKind, PopulationSort,
    ThriveUiState,
};
use crate::telemetry::{
    BallLaunch, ChoiceTelemetry, ControlPolicy, DriveReading, EvalSuite, GRAVITY_RANGE,
    InspectorCameraMode, JobKind, JobOptionKind, JobOptionSpec, JobPhase, MindTelemetry,
    MotorProfileMode, PlantedTrap, PopulationTelemetry, SPEED_RANGE, SimEventKind,
    SystemTelemetry, TeamFormat,
};
use crate::tokens::*;
use rune::tok::motion;
use rune::{
    Align, Cursor, Drag, El, ImageFilter, Phase, ScrollSpec, Shape, SurfaceFit, Tx, WheelEvent,
    canvas, col, el, row, text,
};

/// Projection trait so both standalone `ThriveUiState` tests and desktop `Shell` hosts
/// share the exact same pure view tree.
pub trait UiHostState: 'static {
    fn ui_mut(&mut self) -> &mut ThriveUiState;
}

impl UiHostState for ThriveUiState {
    fn ui_mut(&mut self) -> &mut ThriveUiState {
        self
    }
}

fn action<S: UiHostState>(node: El, f: impl Fn(&mut ThriveUiState) + 'static) -> El {
    node.on_press(move |s: &mut S| f(s.ui_mut()))
}

fn hairline(t: MonoTheme) -> El {
    el().w_full().h(1.0).fill(t.border)
}

fn chip(key: &str, label: &str, active: bool, t: MonoTheme) -> El {
    let txt = lc(label);
    el().key(key.to_owned())
        .role("button")
        .label(txt.clone())
        .h(24.0)
        .px(9.0)
        .radius(7.0)
        .continuous_corners()
        .center()
        .cursor(Cursor::Pointer)
        .fill(if active { t.fill_solid } else { t.surface_alt })
        .border(1.0, if active { t.fill_solid } else { t.border })
        .hover(if active { t.fill_solid } else { t.surface_hover })
        .press(if active { t.fill_solid } else { t.surface_active })
        .motion(motion::SNAPPY)
        .child(
            text(txt)
                .font(FONT_LABEL)
                .color(if active { t.ink_inverse } else { t.ink }),
        )
}

fn kv_row(label: &str, value: &str, t: MonoTheme) -> El {
    row()
        .w_full()
        .justify_between()
        .center_y()
        .gap(8.0)
        .child(text(lc(label)).font(FONT_MICRO).color(t.ink_secondary))
        .child(text(lc(value)).font(FONT_MONO).color(t.ink))
}

fn stat_cell(key: &str, name: &str, value: &str, t: MonoTheme) -> El {
    let name_lc = lc(name);
    let val_lc = lc(value);
    col()
        .key(key.to_owned())
        .grow(1.0)
        .min_w(0.0)
        .gap(2.0)
        .label(name_lc.clone())
        .a11y_value(val_lc.clone())
        .child(text(name_lc).font(FONT_MICRO).color(t.ink_muted))
        .child(text(val_lc).font(FONT_STAT).color(t.ink).truncate())
}

fn meter_bar(width: f32, fraction: f32, threshold: Option<f32>, t: MonoTheme) -> El {
    let frac = if fraction.is_finite() {
        fraction.clamp(0.0, 1.0)
    } else {
        0.0
    };
    let fill_w = (width * frac).max(if frac > 0.0 { 2.0 } else { 0.0 });
    let mut track = el()
        .w(width)
        .h(5.0)
        .radius(2.5)
        .fill(t.track)
        .child(el().w(fill_w).h(5.0).radius(2.5).fill(t.fill_solid));
    if let Some(thr) = threshold {
        let tx = (width * thr.clamp(0.0, 1.0)).clamp(1.0, (width - 2.0).max(1.0));
        track = track.child(
            el().size(1.5, 9.0)
                .fill(t.border_focus)
                .absolute(tx, -2.0),
        );
    }
    track
}

fn signed_meter_bar(width: f32, value: f32, t: MonoTheme) -> El {
    let v = if value.is_finite() {
        value.clamp(-1.0, 1.0)
    } else {
        0.0
    };
    let mid = width * 0.5;
    let span = (v.abs() * mid).max(if v.abs() > 0.01 { 2.0 } else { 0.0 });
    let start_x = if v >= 0.0 { mid } else { (mid - span).max(0.0) };
    el().w(width)
        .h(5.0)
        .radius(2.5)
        .fill(t.track)
        .child(
            el().size(span, 5.0)
                .radius(2.0)
                .fill(t.fill_solid)
                .absolute(start_x, 0.0),
        )
        .child(
            el().size(1.0, 9.0)
                .fill(t.border_focus)
                .absolute(mid, -2.0),
        )
}

fn format_rate(v: f64) -> String {
    if !v.is_finite() || v <= 0.0 {
        return "0".into();
    }
    if v >= 1_000_000.0 {
        format!("{:.2}m", v / 1_000_000.0)
    } else if v >= 1_000.0 {
        format!("{:.1}k", v / 1_000.0)
    } else {
        format!("{v:.0}")
    }
}

fn format_clock(sec: f32) -> String {
    let total = sec.max(0.0).round() as u32;
    format!("{}:{:02}", total / 60, total % 60)
}

/// A chip that renders muted and ignores presses (feature unavailable on this host).
/// Carries an explicit `disabled: <label>` accessibility description so tools (and the
/// ergonomics audit) can tell disabled controls from enabled ones without guessing.
fn disabled_chip(key: &str, label: &str, t: MonoTheme) -> El {
    let txt = lc(label);
    el().key(key.to_owned())
        .role("button")
        .label(txt.clone())
        .description(format!("disabled: {txt}"))
        .disabled(true)
        .h(24.0)
        .px(9.0)
        .radius(7.0)
        .continuous_corners()
        .center()
        .cursor(Cursor::NotAllowed)
        .fill(t.surface)
        .border(1.0, t.border)
        .child(text(txt).font(FONT_LABEL).color(t.ink_muted))
}

/// Section caption inside a panel body (micro, muted).
fn caption(label: &str, t: MonoTheme) -> El {
    text(lc(label)).font(FONT_MICRO).color(t.ink_muted)
}

/// Horizontal slider: press / drag anywhere on the track to set, wheel to nudge by `step`.
/// `get` / `set` read and write the bound value on the live state.
#[allow(clippy::too_many_arguments)]
fn slider<S: UiHostState>(
    key: &str,
    label: &str,
    shown: &str,
    range: (f32, f32),
    step: f32,
    width: f32,
    s: &ThriveUiState,
    get: fn(&ThriveUiState) -> f32,
    set: fn(&mut ThriveUiState, f32),
    t: MonoTheme,
) -> El {
    let (lo, hi) = range;
    let value = get(s);
    let span = (hi - lo).max(f32::EPSILON);
    let frac = if value.is_finite() {
        ((value - lo) / span).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let knob = 12.0;
    let track_w = width.max(60.0);
    let knob_x = (track_w - knob) * frac;
    let snap = move |v: f32| ((v / step).round() * step).clamp(lo, hi);

    let track = el()
        .key(key.to_owned())
        .role("slider")
        .label(lc(label))
        .range_value(f64::from(value), f64::from(lo), f64::from(hi))
        .range_step(f64::from(step))
        .w(track_w)
        .h(24.0)
        .cursor(Cursor::Pointer)
        .child(el().absolute(0.0, 9.5).size(track_w, 5.0).radius(2.5).fill(t.track))
        .child(
            el().absolute(0.0, 9.5)
                .size((knob_x + knob * 0.5).max(2.0), 5.0)
                .radius(2.5)
                .fill(t.fill_solid),
        )
        .child(
            el().absolute(knob_x, 6.0)
                .size(knob, knob)
                .radius(knob * 0.5)
                .fill(t.ink)
                .border(1.0, t.surface),
        )
        .on_drag(move |st: &mut S, d: &mut Drag, _tx: &mut Tx| {
            if matches!(d.phase, Phase::Down | Phase::Move) && !d.cancelled() {
                let f = (d.x / d.w.max(1.0)).clamp(0.0, 1.0);
                set(st.ui_mut(), snap(lo + f * span));
            }
        })
        .on_wheel(move |st: &mut S, w: WheelEvent, _tx: &mut Tx| {
            let delta = if w.dy.abs() >= w.dx.abs() { w.dy } else { -w.dx };
            if delta == 0.0 {
                return false;
            }
            let ui = st.ui_mut();
            let cur = get(ui);
            set(ui, snap(cur + step * delta.signum()));
            true
        });

    col()
        .w(track_w)
        .gap(3.0)
        .child(
            row()
                .w_full()
                .justify_between()
                .center_y()
                .child(text(lc(label)).font(FONT_MICRO).color(t.ink_secondary))
                .child(text(lc(shown)).font(FONT_MONO).color(t.ink)),
        )
        .child(track)
}

fn car_label(blue: bool, ordinal: usize) -> String {
    format!("{}{}", if blue { "b" } else { "o" }, ordinal + 1)
}

/// Short labels (`b1`, `b2`, `o1`, ...) for every scene car, in scene order.
fn scene_car_labels(s: &ThriveUiState) -> Vec<String> {
    let mut blue = 0;
    let mut orange = 0;
    s.snapshot
        .arena
        .scene
        .cars
        .iter()
        .map(|c| {
            if c.team == thrive_render::Team::Blue {
                blue += 1;
                car_label(true, blue - 1)
            } else {
                orange += 1;
                car_label(false, orange - 1)
            }
        })
        .collect()
}

// ---------------------------------------------------------------- Panel 1: arena

fn panel_arena<S: UiHostState>(s: &ThriveUiState, inner_w: f32, t: MonoTheme) -> El {
    let a = &s.snapshot.arena;

    let slot_row = row()
        .w_full()
        .justify_between()
        .center_y()
        .gap(6.0)
        .child(action::<S>(chip("arena-prev", "prev", false, t), |st| {
            st.step_arena(-1);
        }))
        .child(
            text(lc(&format!(
                "slot {:04} / {}",
                a.arena_idx,
                a.total_arenas.saturating_sub(1)
            )))
            .font(FONT_MONO)
            .color(t.ink),
        )
        .child(action::<S>(chip("arena-next", "next", false, t), |st| {
            st.step_arena(1);
        }));

    let mut fmt_row = row().w_full().gap(5.0).flex_wrap();
    for fmt in TeamFormat::ALL {
        let active = a.team_format == fmt;
        fmt_row = fmt_row.child(action::<S>(
            chip(&format!("fmt-{}", fmt.label()), fmt.label(), active, t),
            move |st| st.set_team_format(fmt),
        ));
    }

    let paused = s.snapshot.sandbox.paused;
    let transport = row()
        .w_full()
        .gap(5.0)
        .flex_wrap()
        .child(action::<S>(
            chip("btn-play", if paused { "play" } else { "pause" }, false, t),
            |st| st.toggle_sim_paused(),
        ))
        .child(action::<S>(chip("btn-step", "step", false, t), |st| st.step_sim()))
        .child(action::<S>(chip("btn-kickoff", "kickoff", false, t), |st| {
            st.reset_kickoff();
        }))
        .child(action::<S>(chip("btn-reset-match", "reset match", false, t), |st| {
            st.reset_match();
        }));

    let mut speed_row = row().w_full().gap(5.0).flex_wrap();
    for (key, lbl, val) in [
        ("speed-025", "0.25x", 0.25_f32),
        ("speed-05", "0.5x", 0.5_f32),
        ("speed-10", "1x", 1.0_f32),
        ("speed-20", "2x", 2.0_f32),
        ("speed-40", "4x", 4.0_f32),
    ] {
        let active = (a.playback_speed - val).abs() < 0.01;
        speed_row = speed_row.child(action::<S>(chip(key, lbl, active, t), move |st| {
            st.set_playback_speed(val);
        }));
    }
    let speed_slider = slider::<S>(
        "slider-speed",
        "playback speed",
        &format!("{:.2}x", a.playback_speed),
        SPEED_RANGE,
        0.05,
        inner_w,
        s,
        |u| u.snapshot.arena.playback_speed,
        ThriveUiState::set_playback_speed,
        t,
    );

    let mut follow_row = row().w_full().gap(5.0).flex_wrap();
    for (i, lbl) in scene_car_labels(s).into_iter().enumerate() {
        follow_row = follow_row.child(action::<S>(
            chip(&format!("follow-{i}"), &lbl, s.follow_car == i, t),
            move |st| st.set_follow_car(i),
        ));
    }

    let mut cam_row = row().w_full().gap(5.0).flex_wrap();
    for cam in InspectorCameraMode::ALL {
        let active = a.camera_mode == cam;
        let k = cam.key_id();
        cam_row = cam_row.child(action::<S>(chip(k, cam.label(), active, t), move |st| {
            st.set_camera_mode(cam);
        }));
    }

    let ov_row = row()
        .w_full()
        .gap(5.0)
        .flex_wrap()
        .child(action::<S>(
            chip("ov-fov", "fov cone", a.show_fov_cone, t),
            |st| st.toggle_fov_cone(),
        ))
        .child(action::<S>(
            chip("ov-toi", "toi arc", a.show_toi_arc, t),
            |st| st.toggle_toi_arc(),
        ))
        .child(action::<S>(
            chip("ov-attn", "attention edges", a.show_attention_rays, t),
            |st| st.toggle_attention_rays(),
        ));

    let metrics = row()
        .key("arena-metrics")
        .w_full()
        .px(10.0)
        .py(8.0)
        .gap(8.0)
        .radius(8.0)
        .fill(t.surface_alt)
        .border(1.0, t.border)
        .child(stat_cell(
            "stat-ev-rate",
            "ev/s",
            &format!("{:.1}", a.event_rate_hz),
            t,
        ))
        .child(stat_cell(
            "stat-skip",
            "skip",
            &format!("{:.1}x", a.skip_ratio),
            t,
        ))
        .child(stat_cell(
            "stat-score",
            "score",
            &format!("{}-{}", a.blue_score, a.orange_score),
            t,
        ))
        .child(stat_cell(
            "stat-clock",
            "clock",
            &format_clock(a.clock_sec),
            t,
        ));

    let sb = &s.snapshot.sandbox;
    col()
        .w(inner_w)
        .gap(8.0)
        // Most-used live controls first so they sit above the fold of the default panel.
        .child(transport)
        .child(speed_slider)
        .child(speed_row)
        .child(hairline(t))
        .child(caption("camera", t))
        .child(cam_row)
        .child(caption("overlays", t))
        .child(ov_row)
        .child(caption("follow car", t))
        .child(follow_row)
        .child(hairline(t))
        .child(caption("arena slot", t))
        .child(slot_row)
        .child(fmt_row)
        .child(metrics)
        .child(kv_row("checkpoint", &format_active_ckpt(sb), t))
}

fn format_active_ckpt(sb: &crate::SandboxTelemetry) -> String {
    if sb.active_checkpoint.is_empty() {
        return if sb.auto_follow_latest {
            "waiting for latest".into()
        } else {
            "none".into()
        };
    }
    let trimmed = sb
        .active_checkpoint
        .trim_start_matches("checkpoints/")
        .trim_start_matches("runs/")
        .trim_end_matches(".thrv");
    let mode = if sb.auto_follow_latest { "auto" } else { "pinned" };
    if sb.active_checkpoint_events >= 1_000_000 {
        format!(
            "{}  {:.1}m ev  {mode}",
            lc(trimmed),
            sb.active_checkpoint_events as f64 / 1_000_000.0
        )
    } else if sb.active_checkpoint_events > 0 {
        format!("{}  {} ev  {mode}", lc(trimmed), sb.active_checkpoint_events)
    } else {
        format!("{}  {mode}", lc(trimmed))
    }
}

// ---------------------------------------------------------------- Panel 2: choice

fn ccs_sparkline(choice: &ChoiceTelemetry, width: f32, t: MonoTheme) -> El {
    let frame = el()
        .key("ccs-sparkline")
        .w(width)
        .h(30.0)
        .radius(6.0)
        .fill(t.surface_alt)
        .border(1.0, t.border)
        .a11y_hidden();

    let samples = &choice.ccs_history;
    if samples.len() < 2 {
        return frame.child(
            el().pin(Some(6.0), None, Some(6.0), Some(14.0))
                .h(1.0)
                .fill(t.grid_mid),
        );
    }

    let span = (samples.len() - 1) as f32;
    let line: Vec<[f32; 2]> = samples
        .iter()
        .enumerate()
        .map(|(i, v)| {
            let y = 1.0 - v.clamp(0.0, 1.0) * 0.84 - 0.08;
            [i as f32, y]
        })
        .collect();
    let mut area = line.clone();
    area.push([span, 1.0]);
    area.push([0.0, 1.0]);

    let shape = Shape::new()
        .line(
            [0.0, 0.50],
            [span, 0.50],
            1.0,
            rune::LineCap::Butt,
            t.grid_mid,
        )
        .fill(area, t.grid_faint)
        .stroke(line, 1.5, t.ink)
        .view_box(span, 1.0);

    frame.child(canvas(shape).w_full().h_full())
}

fn panel_choice<S: UiHostState>(s: &ThriveUiState, inner_w: f32, t: MonoTheme) -> El {
    let ch = &s.snapshot.choice;
    let bar_w = (inner_w - 16.0).max(120.0);

    let ccs_header = row()
        .w_full()
        .justify_between()
        .center_y()
        .child(text("ccs").font(FONT_MICRO).color(t.ink_secondary))
        .child(
            text(lc(&format!(
                "{:.2}  libet r {:.2}  obs {:.2}",
                ch.ccs_current, ch.libet_r, ch.obs_audit
            )))
            .font(FONT_MONO)
            .color(t.ink),
        );

    let arb_block = col()
        .w_full()
        .px(8.0)
        .py(5.0)
        .gap(4.0)
        .radius(8.0)
        .fill(t.surface_alt)
        .border(1.0, t.border)
        .child(
            row()
                .w_full()
                .justify_between()
                .child(text("habit").font(FONT_MICRO).color(t.ink_muted))
                .child(
                    text(lc(&format!("g {:.2}", ch.arbitration_g)))
                        .font(FONT_MONO)
                        .color(t.ink),
                )
                .child(text("sovereign").font(FONT_MICRO).color(t.ink_secondary)),
        )
        .child(meter_bar(bar_w, ch.arbitration_g, Some(0.5), t));

    let cusum_ratio = if ch.cusum_threshold > 1e-4 {
        (ch.cusum / (ch.cusum_threshold * 1.4)).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let thr_pos = (1.0 / 1.4_f32).clamp(0.1, 0.95);
    let craving_block = col()
        .w_full()
        .px(8.0)
        .py(5.0)
        .gap(4.0)
        .radius(8.0)
        .fill(t.surface_alt)
        .border(1.0, if ch.veto_active { t.border_focus } else { t.border })
        .child(kv_row(
            "craving delta  cusum",
            &format!("{:.2}  {:.2}/{:.2}", ch.craving_delta, ch.cusum, ch.cusum_threshold),
            t,
        ))
        .child(meter_bar(bar_w, cusum_ratio, Some(thr_pos), t))
        .child(kv_row(
            "acc conflict  vetoes",
            &format!(
                "{:.2}  {}{}",
                ch.acc_conflict,
                ch.recent_vetoes,
                if ch.veto_active { "  veto active" } else { "" }
            ),
            t,
        ));

    let mut intentions_col = col()
        .w_full()
        .px(8.0)
        .py(5.0)
        .gap(2.0)
        .radius(8.0)
        .fill(t.surface_alt)
        .border(1.0, t.border)
        .child(text("gollwitzer intentions").font(FONT_MICRO).color(t.ink_muted));
    if ch.gollwitzer_intentions.is_empty() {
        intentions_col = intentions_col.child(
            text("no compiled intentions")
                .font(FONT_MICRO)
                .color(t.ink_muted),
        );
    } else {
        for rule in ch.gollwitzer_intentions.iter().take(2) {
            intentions_col = intentions_col.child(
                text(lc(rule))
                    .font(FONT_MICRO)
                    .color(t.ink_secondary)
                    .truncate(),
            );
        }
    }

    let mut trap_row = row().w_full().gap(4.0).flex_wrap();
    for trap in PlantedTrap::ALL {
        let active = ch.active_trap == trap;
        trap_row = trap_row.child(action::<S>(
            chip(&format!("trap-{}", trap.label()), trap.label(), active, t),
            move |st| st.select_planted_trap(trap),
        ));
    }

    col()
        .w(inner_w)
        .gap(5.0)
        .child(ccs_header)
        .child(ccs_sparkline(ch, inner_w, t))
        .child(arb_block)
        .child(craving_block)
        .child(intentions_col)
        .child(kv_row("planted trap", ch.active_trap.summary(), t))
        .child(trap_row)
}

// ---------------------------------------------------------------- Panel 3: population

fn pareto_canvas(pop: &PopulationTelemetry, width: f32, selected_mind: usize, t: MonoTheme) -> El {
    let h = 92.0;
    let box_el = el()
        .key("pareto-canvas")
        .w(width)
        .h(h)
        .radius(8.0)
        .fill(t.surface_alt)
        .border(1.0, t.border)
        .a11y_hidden();

    let mut shape = Shape::new()
        .line([8.0, h - 10.0], [width - 8.0, h - 10.0], 1.0, rune::LineCap::Butt, t.grid_mid)
        .line([8.0, 10.0], [8.0, h - 10.0], 1.0, rune::LineCap::Butt, t.grid_mid)
        .line([8.0, h * 0.45], [width - 8.0, h * 0.45], 1.0, rune::LineCap::Butt, t.grid_faint);

    if !pop.minds.is_empty() {
        let elo_min = 1800.0_f32;
        let elo_max = 2500.0_f32;
        let map_pt = |elo: f32, turing: f32| -> [f32; 2] {
            let nx = ((elo - elo_min) / (elo_max - elo_min)).clamp(0.0, 1.0);
            let ny = ((turing - 0.50) / 0.50).clamp(0.0, 1.0);
            [14.0 + nx * (width - 28.0), (h - 14.0) - ny * (h - 28.0)]
        };

        let mut front_pts: Vec<[f32; 2]> = pop
            .minds
            .iter()
            .filter(|m| m.pareto_front)
            .map(|m| map_pt(m.elo, m.turing))
            .collect();
        front_pts.sort_by(|a, b| a[0].total_cmp(&b[0]));
        if front_pts.len() >= 2 {
            shape = shape.stroke(front_pts, 1.2, t.grid_mid);
        }

        for m in &pop.minds {
            let [px, py] = map_pt(m.elo, m.turing);
            let r = 2.0 + m.ccs.clamp(0.0, 1.0) * 3.0;
            let col = if m.id == selected_mind {
                t.fill_solid
            } else if m.pareto_front {
                t.ink
            } else {
                t.ink_muted
            };
            shape = shape.rounded_rect([px - r, py - r, r * 2.0, r * 2.0], r, col);
        }
    }

    box_el.child(canvas(shape.view_box(width, h)).w_full().h_full())
}

fn panel_population<S: UiHostState>(s: &ThriveUiState, inner_w: f32, t: MonoTheme) -> El {
    let pop = &s.snapshot.population;
    let selected = s.snapshot.mind.selected_mind;

    let cycles_strip = row()
        .w_full()
        .px(10.0)
        .py(6.0)
        .gap(8.0)
        .radius(8.0)
        .fill(t.surface_alt)
        .border(1.0, t.border)
        .child(stat_cell("cyc-eggroll", "eggroll", &pop.eggroll_cycles.to_string(), t))
        .child(stat_cell("cyc-reppo", "reppo", &pop.reppo_cycles.to_string(), t))
        .child(stat_cell("cyc-pbt", "pbt", &pop.pbt_cycles.to_string(), t));

    let pareto_caption = row()
        .w_full()
        .justify_between()
        .child(text("pareto elo x human").font(FONT_MICRO).color(t.ink_muted))
        .child(text("size = ccs").font(FONT_MICRO).color(t.ink_muted));

    let mut table = col().w_full().gap(2.0);
    table = table.child(
        row()
            .w_full()
            .px(6.0)
            .py(3.0)
            .justify_between()
            .child(text("id  co  elo   tur   ccs  k    role").font(FONT_MICRO).color(t.ink_muted)),
    );

    let mut sort_row = row().w_full().gap(5.0).flex_wrap().center_y().child(caption("sort", t));
    for sort in PopulationSort::ALL {
        sort_row = sort_row.child(action::<S>(
            chip(&format!("pop-sort-{}", sort.label()), sort.label(), s.population_sort == sort, t),
            move |st| st.set_population_sort(sort),
        ));
    }
    let mut minds: Vec<_> = pop.minds.iter().collect();
    match s.population_sort {
        PopulationSort::Id => minds.sort_by_key(|m| m.id),
        PopulationSort::Elo => minds.sort_by(|a, b| b.elo.total_cmp(&a.elo)),
        PopulationSort::Ccs => minds.sort_by(|a, b| b.ccs.total_cmp(&a.ccs)),
        PopulationSort::Turing => minds.sort_by(|a, b| b.turing.total_cmp(&a.turing)),
    }

    if minds.is_empty() {
        table = table.child(
            el().w_full()
                .px(8.0)
                .py(8.0)
                .radius(6.0)
                .fill(t.surface_alt)
                .border(1.0, t.border)
                .child(text("p=16 pool awaiting boot").font(FONT_MICRO).color(t.ink_muted)),
        );
    } else {
        for m in minds {
            let mid = m.id;
            let is_sel = mid == selected;
            let co = if m.cohort == "fast" { "f" } else { "s" };
            let line = lc(&format!(
                "{:02}  {co}   {:4.0}  {:.2}  {:.2} {:.1}  {}",
                m.id, m.elo, m.turing, m.ccs, m.k_bar, m.archetype
            ));
            table = table.child(action::<S>(
                row()
                    .key(format!("mind-row-{mid}"))
                    .role("button")
                    .label(lc(&format!("select candidate {mid}")))
                    .w_full()
                    .h(22.0)
                    .px(6.0)
                    .radius(5.0)
                    .center_y()
                    .fill(if is_sel { t.surface_active } else { t.surface_alt })
                    .border(1.0, if is_sel { t.border_focus } else { t.border })
                    .hover(t.surface_hover)
                    .cursor(Cursor::Pointer)
                    .child(
                        text(line)
                            .font(FONT_MICRO)
                            .color(if is_sel { t.ink } else { t.ink_secondary })
                            .truncate(),
                    ),
                move |st| st.select_mind(mid),
            ));
        }
    }

    col()
        .w(inner_w)
        .gap(8.0)
        .child(cycles_strip)
        .child(pareto_caption)
        .child(pareto_canvas(pop, inner_w, selected, t))
        .child(hairline(t))
        .child(sort_row)
        .child(table)
}

// ---------------------------------------------------------------- Panel 4: mind

fn loop_histogram_canvas(hist: &[f32; 12], width: f32, t: MonoTheme) -> El {
    let h = 44.0;
    let peak = hist.iter().copied().fold(0.05_f32, f32::max);
    let mut shape = Shape::new().line(
        [0.0, h - 1.0],
        [width, h - 1.0],
        1.0,
        rune::LineCap::Butt,
        t.grid_mid,
    );
    let slot_w = width / 12.0;
    let bar_w = (slot_w - 4.0).max(3.0);
    for (i, &val) in hist.iter().enumerate() {
        let frac = (val / peak).clamp(0.0, 1.0);
        let bh = (frac * (h - 6.0)).max(if val > 0.0 { 2.0 } else { 1.0 });
        let x = i as f32 * slot_w + 2.0;
        let y = (h - 2.0 - bh).max(1.0);
        let col = if frac > 0.65 { t.fill_solid } else { t.ink_secondary };
        shape = shape.rounded_rect([x, y, bar_w, bh], 1.5, col);
    }

    el().key("loop-histogram")
        .w(width)
        .h(h)
        .radius(6.0)
        .fill(t.surface_alt)
        .border(1.0, t.border)
        .a11y_hidden()
        .child(canvas(shape.view_box(width, h)).w_full().h_full())
}

fn drive_row(d: &DriveReading, bar_w: f32, t: MonoTheme) -> El {
    row()
        .w_full()
        .justify_between()
        .center_y()
        .gap(6.0)
        .child(text(lc(&d.name)).w(62.0).font(FONT_MICRO).color(t.ink_secondary))
        .child(signed_meter_bar(bar_w, d.deviation, t))
        .child(
            text(lc(&format!("{:+.2}", d.deviation)))
                .w(36.0)
                .align(Align::End)
                .font(FONT_MICRO)
                .color(t.ink),
        )
}

fn panel_mind(m: &MindTelemetry, inner_w: f32, t: MonoTheme) -> El {
    let drive_bar_w = (inner_w - 114.0).max(80.0);
    let attn_bar_w = (inner_w - 108.0).max(80.0);

    let header_meta = row()
        .w_full()
        .px(10.0)
        .py(6.0)
        .justify_between()
        .center_y()
        .radius(8.0)
        .fill(t.surface_alt)
        .border(1.0, t.border)
        .child(
            text(lc(&format!(
                "#{:02}  {}  {}",
                m.selected_mind, m.cohort, m.archetype
            )))
            .font(FONT_MONO)
            .color(t.ink),
        )
        .child(
            text(lc(&m.dusk_phase))
                .font(FONT_MICRO)
                .color(t.ink_secondary),
        );

    let mut drives_col = col().w_full().gap(4.0);
    for d in &m.drives {
        drives_col = drives_col.child(drive_row(d, drive_bar_w, t));
    }

    let mut attn_col = col()
        .w_full()
        .gap(4.0)
        .child(text("entity attention").font(FONT_MICRO).color(t.ink_muted));
    if m.attention.is_empty() {
        attn_col = attn_col.child(text("no active entities").font(FONT_MICRO).color(t.ink_muted));
    } else {
        for ea in &m.attention {
            attn_col = attn_col.child(
                row()
                    .w_full()
                    .justify_between()
                    .center_y()
                    .gap(6.0)
                    .child(text(lc(&ea.entity)).w(54.0).font(FONT_MICRO).color(t.ink_secondary))
                    .child(meter_bar(attn_bar_w, ea.weight, None, t))
                    .child(
                        text(lc(&format!("{:.0}%", ea.weight.clamp(0.0, 1.0) * 100.0)))
                            .w(32.0)
                            .align(Align::End)
                            .font(FONT_MICRO)
                            .color(t.ink),
                    ),
            );
        }
    }

    let stick_axes = [
        ("throttle", m.stick.throttle),
        ("steer", m.stick.steer),
        ("pitch", m.stick.pitch),
        ("yaw", m.stick.yaw),
        ("roll", m.stick.roll),
    ];
    let mut stick_col = col()
        .w_full()
        .gap(4.0)
        .child(text("motor stick trace").font(FONT_MICRO).color(t.ink_muted));
    for (axis, val) in stick_axes {
        stick_col = stick_col.child(
            row()
                .w_full()
                .justify_between()
                .center_y()
                .gap(6.0)
                .child(text(axis).w(62.0).font(FONT_MICRO).color(t.ink_secondary))
                .child(signed_meter_bar(drive_bar_w, val, t))
                .child(
                    text(lc(&format!("{val:+.2}")))
                        .w(36.0)
                        .align(Align::End)
                        .font(FONT_MICRO)
                        .color(t.ink),
                ),
        );
    }

    let dusk_box = col()
        .w_full()
        .px(10.0)
        .py(7.0)
        .gap(4.0)
        .radius(8.0)
        .fill(t.surface_alt)
        .border(1.0, if m.dusk_active { t.border_focus } else { t.border })
        .child(kv_row(
            "dusk adenosine",
            &format!("{:.2}", m.dusk_adenosine),
            t,
        ))
        .child(meter_bar((inner_w - 20.0).max(100.0), m.dusk_adenosine, Some(0.80), t));

    col()
        .w(inner_w)
        .gap(8.0)
        .child(header_meta)
        .child(drives_col)
        .child(hairline(t))
        .child(attn_col)
        .child(hairline(t))
        .child(kv_row("loop depth", "k = 1..12", t))
        .child(loop_histogram_canvas(&m.loop_histogram, inner_w, t))
        .child(hairline(t))
        .child(stick_col)
        .child(dusk_box)
}

// ---------------------------------------------------------------- Panel 5: league

fn panel_league<S: UiHostState>(s: &ThriveUiState, inner_w: f32, t: MonoTheme) -> El {
    let l = &s.snapshot.league;
    let clean_count = l.bots.iter().filter(|b| !b.historical).count();

    let bridge_row = row()
        .w_full()
        .px(12.0)
        .py(8.0)
        .justify_between()
        .center_y()
        .radius(8.0)
        .fill(t.surface_alt)
        .border(1.0, t.border)
        .child(
            col()
                .gap(2.0)
                .child(
                    text(lc(&format!("{clean_count} clean corpus bots")))
                        .font(FONT_LABEL)
                        .color(t.ink),
                )
                .child(
                    text(lc(&format!("rlbot v5  {}", l.rlbot_v5_addr)))
                        .font(FONT_MICRO)
                        .color(t.ink_secondary),
                ),
        )
        .child(action::<S>(
            chip(
                "btn-rlbot-bridge",
                if l.rlbot_v5_connected {
                    "disconnect rlbot v5"
                } else {
                    "connect rlbot v5"
                },
                l.rlbot_v5_connected,
                t,
            ),
            |st| st.toggle_rlbot_bridge(),
        ));

    let quarantine_row = row()
        .key("quarantine-row")
        .w_full()
        .px(12.0)
        .py(8.0)
        .justify_between()
        .center_y()
        .radius(8.0)
        .fill(t.surface_alt)
        .border(1.0, t.border_focus)
        .child(
            text(lc(&format!("quarantined  {}", l.quarantined_path)))
                .font(FONT_MONO)
                .color(t.ink),
        )
        .child(
            el().px(8.0)
                .py(2.0)
                .radius(5.0)
                .fill(t.fill_solid)
                .child(
                    text(if l.quarantine_blocked { "blocked" } else { "checked" })
                        .font(FONT_MICRO)
                        .color(t.ink_inverse),
                ),
        );

    let mut ladder = col().w_full().gap(3.0);
    ladder = ladder.child(
        row()
            .w_full()
            .px(8.0)
            .py(3.0)
            .justify_between()
            .child(text("bot").w(190.0).font(FONT_MICRO).color(t.ink_muted))
            .child(text("tier").w(56.0).font(FONT_MICRO).color(t.ink_muted))
            .child(text("elo").w(56.0).font(FONT_MICRO).color(t.ink_muted))
            .child(text("winrate").w(150.0).font(FONT_MICRO).color(t.ink_muted))
            .child(
                text("games")
                    .w(48.0)
                    .align(Align::End)
                    .font(FONT_MICRO)
                    .color(t.ink_muted),
            ),
    );

    let mut tiers: Vec<&str> = Vec::new();
    for b in &l.bots {
        if !tiers.contains(&b.tier.as_str()) {
            tiers.push(b.tier.as_str());
        }
    }
    let mut sort_row = row().w_full().gap(5.0).flex_wrap().center_y().child(caption("sort", t));
    for sort in LeagueSort::ALL {
        sort_row = sort_row.child(action::<S>(
            chip(&format!("league-sort-{}", sort.label()), sort.label(), s.league_sort == sort, t),
            move |st| st.set_league_sort(sort),
        ));
    }
    let mut tier_row = row()
        .w_full()
        .gap(5.0)
        .flex_wrap()
        .center_y()
        .child(caption("tier", t))
        .child(action::<S>(
            chip("league-tier-all", "all", s.league_tier.is_none(), t),
            |st| st.set_league_tier(None),
        ));
    for (i, tier) in tiers.iter().enumerate() {
        let owned = (*tier).to_owned();
        let active = s.league_tier.as_deref() == Some(*tier);
        tier_row = tier_row.child(action::<S>(
            chip(&format!("league-tier-{i}"), tier, active, t),
            move |st| st.set_league_tier(Some(owned.clone())),
        ));
    }

    let mut bots: Vec<(usize, &crate::telemetry::LeagueBotEntry)> = l
        .bots
        .iter()
        .enumerate()
        .filter(|(_, b)| s.league_tier.as_deref().is_none_or(|tier| b.tier == tier))
        .collect();
    match s.league_sort {
        LeagueSort::Elo => bots.sort_by(|a, b| b.1.elo.total_cmp(&a.1.elo)),
        LeagueSort::Winrate => bots.sort_by(|a, b| b.1.winrate.total_cmp(&a.1.winrate)),
        LeagueSort::Games => bots.sort_by_key(|b| std::cmp::Reverse(b.1.games)),
        LeagueSort::Name => bots.sort_by(|a, b| a.1.name.cmp(&b.1.name)),
    }

    for (idx, bot) in bots {
        ladder = ladder.child(
            row()
                .key(format!("league-bot-{idx}"))
                .w_full()
                .px(8.0)
                .py(5.0)
                .justify_between()
                .center_y()
                .radius(6.0)
                .fill(t.surface_alt)
                .border(1.0, t.border)
                .child(
                    text(lc(&bot.name))
                        .w(190.0)
                        .font(FONT_MONO)
                        .color(t.ink)
                        .truncate(),
                )
                .child(text(lc(&bot.tier)).w(56.0).font(FONT_MICRO).color(t.ink_secondary))
                .child(
                    text(lc(&format!("{:.0}", bot.elo)))
                        .w(56.0)
                        .font(FONT_MONO)
                        .color(t.ink),
                )
                .child(
                    row()
                        .w(150.0)
                        .gap(8.0)
                        .center_y()
                        .child(meter_bar(96.0, bot.winrate, Some(0.5), t))
                        .child(
                            text(lc(&format!("{:.0}%", bot.winrate.clamp(0.0, 1.0) * 100.0)))
                                .w(36.0)
                                .align(Align::End)
                                .font(FONT_MICRO)
                                .color(t.ink),
                        ),
                )
                .child(
                    text(lc(&format!("{}", bot.games)))
                        .w(48.0)
                        .align(Align::End)
                        .font(FONT_MICRO)
                        .color(t.ink_muted),
                ),
        );
    }

    col()
        .w(inner_w)
        .gap(10.0)
        .child(bridge_row)
        .child(quarantine_row)
        .child(hairline(t))
        .child(sort_row)
        .child(tier_row)
        .child(ladder)
}

// ---------------------------------------------------------------- Panel 6: system

fn panel_system<S: UiHostState>(sys: &SystemTelemetry, inner_w: f32, t: MonoTheme) -> El {
    let vram_frac = if sys.vram_budget_mib > 0 {
        (sys.vram_mib as f32 / sys.vram_budget_mib as f32).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let nvml_bar_w = (inner_w - 24.0).max(160.0);

    let nvml_card = col()
        .w_full()
        .px(12.0)
        .py(10.0)
        .gap(8.0)
        .radius(8.0)
        .fill(t.surface_alt)
        .border(1.0, t.border)
        .child(kv_row(
            &format!("{}  vram", sys.gpu_name),
            &format!("{} / {} mib", sys.vram_mib, sys.vram_budget_mib),
            t,
        ))
        .child(meter_bar(nvml_bar_w, vram_frac, Some(0.90), t))
        .child(
            row()
                .w_full()
                .gap(10.0)
                .child(stat_cell("nvml-watts", "watts", &format!("{:.1} w", sys.watts), t))
                .child(stat_cell("nvml-temp", "temp", &format!("{} c", sys.temp_c), t))
                .child(stat_cell("nvml-tflops", "tflops", &format!("{:.1}", sys.tflops), t)),
        );

    let throughput_card = row()
        .w_full()
        .px(12.0)
        .py(8.0)
        .gap(10.0)
        .radius(8.0)
        .fill(t.surface_alt)
        .border(1.0, t.border)
        .child(stat_cell("thr-evs", "ev/s", &format_rate(sys.events_per_sec), t))
        .child(stat_cell("thr-toks", "tok/s", &format_rate(sys.tokens_per_sec), t))
        .child(stat_cell("thr-ms", "ms/step", &format!("{:.2}", sys.ms_per_step), t));

    let onto_card = col()
        .w_full()
        .px(12.0)
        .py(8.0)
        .gap(6.0)
        .radius(8.0)
        .fill(t.surface_alt)
        .border(1.0, t.border)
        .child(kv_row(
            "ontogenetic stage",
            &format!("{}   grin2b/2a {:.2}", sys.stage, sys.grin2b_2a_plasticity),
            t,
        ))
        .child(meter_bar(nvml_bar_w, sys.grin2b_2a_plasticity, None, t));

    let mut ks_col = col().w_full().gap(4.0);
    for ks in &sys.kill_switches {
        ks_col = ks_col.child(
            row()
                .key(format!("ks-row-{}", lc(&ks.code)))
                .w_full()
                .px(10.0)
                .py(5.0)
                .justify_between()
                .center_y()
                .radius(6.0)
                .fill(t.surface_alt)
                .border(1.0, if ks.tripped { t.border_focus } else { t.border })
                .child(
                    row()
                        .gap(10.0)
                        .center_y()
                        .child(text(lc(&ks.code)).w(42.0).font(FONT_MONO).color(t.ink))
                        .child(text(lc(&ks.label)).w(140.0).font(FONT_MICRO).color(t.ink_secondary)),
                )
                .child(
                    row()
                        .gap(10.0)
                        .center_y()
                        .child(text(lc(&ks.detail)).font(FONT_MICRO).color(t.ink_muted))
                        .child(
                            el().px(7.0)
                                .py(2.0)
                                .radius(5.0)
                                .fill(if ks.tripped { t.fill_solid } else { t.surface })
                                .border(1.0, if ks.tripped { t.fill_solid } else { t.border })
                                .child(
                                    text(if ks.tripped { "tripped" } else { "ok" })
                                        .font(FONT_MICRO)
                                        .color(if ks.tripped { t.ink_inverse } else { t.ink }),
                                ),
                        ),
                ),
        );
    }

    let ckpt_row = row()
        .w_full()
        .px(12.0)
        .py(8.0)
        .justify_between()
        .center_y()
        .radius(8.0)
        .fill(t.surface_alt)
        .border(1.0, t.border)
        .child(
            col()
                .gap(2.0)
                .child(
                    text(lc(&format!(
                        "sha-256  {}",
                        if sys.checkpoint_verified {
                            "verified"
                        } else {
                            "pending"
                        }
                    )))
                    .font(FONT_MICRO)
                    .color(t.ink_secondary),
                )
                .child(text(lc(&sys.checkpoint_sha256)).font(FONT_MONO).color(t.ink)),
        )
        .child(action::<S>(
            chip("btn-ckpt-verify", "save + sha-256 verify", sys.checkpoint_verified, t),
            |st| st.request_checkpoint_verify(),
        ));

    col()
        .w(inner_w)
        .gap(10.0)
        .child(nvml_card)
        .child(throughput_card)
        .child(onto_card)
        .child(hairline(t))
        .child(ks_col)
        .child(ckpt_row)
}

// ---------------------------------------------------------------- Panel 7: sandbox

fn no_host_note(t: MonoTheme) -> El {
    el().w_full()
        .px(10.0)
        .py(8.0)
        .radius(8.0)
        .fill(t.surface_alt)
        .border(1.0, t.border_focus)
        .child(
            text("no live sandbox on this host: run thrive ui to drive the simulation")
                .font(FONT_MICRO)
                .color(t.ink_secondary)
                .wrap(),
        )
}

fn panel_sandbox<S: UiHostState>(s: &ThriveUiState, inner_w: f32, t: MonoTheme) -> El {
    let sb = &s.snapshot.sandbox;
    let mut body = col().w(inner_w).gap(8.0);
    if !sb.live {
        body = body.child(no_host_note(t));
    }

    let stats = row()
        .key("sandbox-stats")
        .w_full()
        .px(10.0)
        .py(8.0)
        .gap(8.0)
        .radius(8.0)
        .fill(t.surface_alt)
        .border(1.0, t.border)
        .child(stat_cell("sb-time", "sim", &format!("{:.1}s", sb.sim_time), t))
        .child(stat_cell("sb-ball-speed", "ball uu/s", &format!("{:.0}", sb.ball_speed), t))
        .child(stat_cell("sb-ball-z", "ball z", &format!("{:.0}", sb.ball_height), t))
        .child(stat_cell("sb-goals", "goals", &sb.goals.to_string(), t));

    let transport = row()
        .w_full()
        .gap(5.0)
        .flex_wrap()
        .child(action::<S>(
            chip("sb-play", if sb.paused { "play" } else { "pause" }, false, t),
            |st| st.toggle_sim_paused(),
        ))
        .child(action::<S>(chip("sb-step", "step", false, t), |st| st.step_sim()))
        .child(action::<S>(chip("sb-kickoff", "kickoff", false, t), |st| {
            st.reset_kickoff();
        }))
        .child(action::<S>(chip("sb-reset-match", "reset match", false, t), |st| {
            st.reset_match();
        }));

    let mut policy_row = row().w_full().gap(5.0).flex_wrap();
    for policy in ControlPolicy::ALL {
        let key = format!("policy-{}", policy.label());
        let node = if policy == ControlPolicy::Brain && !sb.brain_available {
            disabled_chip(&key, "brain (no checkpoint)", t)
        } else {
            action::<S>(chip(&key, policy.label(), sb.policy == policy, t), move |st| {
                st.set_control_policy(policy);
            })
        };
        policy_row = policy_row.child(node);
    }

    let gravity = slider::<S>(
        "slider-gravity",
        "gravity z",
        &format!("{:.0} uu/s2", sb.gravity_z),
        GRAVITY_RANGE,
        10.0,
        inner_w,
        s,
        |u| u.snapshot.sandbox.gravity_z,
        ThriveUiState::set_gravity,
        t,
    );
    let mut grav_row = row().w_full().gap(5.0).flex_wrap();
    for (key, lbl, g) in [
        ("grav-zero", "zero", 0.0_f32),
        ("grav-moon", "moon", -108.0),
        ("grav-default", "default", crate::telemetry::DEFAULT_GRAVITY_Z),
        ("grav-heavy", "heavy", -1300.0),
    ] {
        let active = (sb.gravity_z - g).abs() < 0.5;
        grav_row = grav_row.child(action::<S>(chip(key, lbl, active, t), move |st| st.set_gravity(g)));
    }

    let boost_row = row().w_full().gap(5.0).flex_wrap().child(action::<S>(
        chip("sb-boost", "unlimited boost", sb.unlimited_boost, t),
        |st| st.toggle_unlimited_boost(),
    ));

    let mut launch_row = row().w_full().gap(5.0).flex_wrap();
    for launch in BallLaunch::ALL {
        launch_row = launch_row.child(action::<S>(
            chip(launch.key_id(), launch.label(), false, t),
            move |st| st.launch_ball(launch),
        ));
    }

    // Fixed column grid shared by the header and every row: label | speed bar + value |
    // boost bar + value | state. Values sit right after their own bar.
    const LABEL_W: f32 = 22.0;
    const SPEED_NUM_W: f32 = 30.0;
    const BOOST_NUM_W: f32 = 22.0;
    let bar_w = (inner_w * 0.2).clamp(36.0, 110.0);
    let speed_col = bar_w + 6.0 + SPEED_NUM_W;
    let boost_col = bar_w + 4.0 + BOOST_NUM_W;
    let header = row()
        .w_full()
        .px(7.0)
        .gap(6.0)
        .child(caption("car", t).w(LABEL_W))
        .child(caption("speed uu/s", t).w(speed_col))
        .child(caption("boost", t).w(boost_col))
        .child(caption("state", t));
    let mut cars = col().w_full().gap(3.0);
    if sb.cars.is_empty() {
        cars = cars.child(caption("no cars", t));
    }
    for (i, c) in sb.cars.iter().enumerate() {
        let followed = s.follow_car == i;
        let state = if c.demolished {
            "demo"
        } else if c.supersonic && !c.on_ground {
            "air ss"
        } else if c.supersonic {
            "ss"
        } else if !c.on_ground {
            "air"
        } else {
            "ground"
        };
        cars = cars.child(action::<S>(
            row()
                .key(format!("car-row-{i}"))
                .role("button")
                .label(lc(&format!("follow car {}", c.label)))
                .w_full()
                .h(24.0)
                .px(6.0)
                .gap(6.0)
                .radius(5.0)
                .center_y()
                .cursor(Cursor::Pointer)
                .fill(if followed { t.surface_active } else { t.surface_alt })
                .border(1.0, if followed { t.border_focus } else { t.border })
                .hover(t.surface_hover)
                .child(text(lc(&c.label)).w(LABEL_W).font(FONT_MONO).color(t.ink))
                .child(
                    row()
                        .w(speed_col)
                        .gap(6.0)
                        .center_y()
                        .child(meter_bar(bar_w, c.speed / 2300.0, Some(2200.0 / 2300.0), t))
                        .child(
                            text(format!("{:.0}", c.speed))
                                .w(SPEED_NUM_W)
                                .font(FONT_MICRO)
                                .color(t.ink),
                        ),
                )
                .child(
                    row()
                        .w(boost_col)
                        .gap(4.0)
                        .center_y()
                        .child(meter_bar(bar_w, c.boost / 100.0, None, t))
                        .child(
                            text(format!("{:.0}", c.boost))
                                .w(BOOST_NUM_W)
                                .font(FONT_MICRO)
                                .color(t.ink),
                        ),
                )
                .child(text(state).font(FONT_MICRO).color(t.ink_secondary).truncate()),
            move |st| st.set_follow_car(i),
        ));
    }

    body.child(stats)
        .child(transport)
        .child(hairline(t))
        .child(caption("control", t))
        .child(policy_row)
        .child(kv_row("checkpoint", &format_active_ckpt(sb), t))
        .child(gravity)
        .child(grav_row)
        .child(boost_row)
        .child(hairline(t))
        .child(caption("ball", t))
        .child(launch_row)
        .child(hairline(t))
        .child(header)
        .child(cars)
}

// ---------------------------------------------------------------- Panel 8: events

/// Most event lines rendered at once (the host keeps a larger ring).
const EVENT_ROWS_MAX: usize = 120;

fn panel_events<S: UiHostState>(s: &ThriveUiState, inner_w: f32, t: MonoTheme) -> El {
    let sb = &s.snapshot.sandbox;
    let mut body = col().w(inner_w).gap(8.0);
    if !sb.live {
        body = body.child(no_host_note(t));
    }

    let mut filter_row = row().w_full().gap(5.0).flex_wrap();
    for kind in SimEventKind::ALL {
        let on = s.event_filter & kind.bit() != 0;
        filter_row = filter_row.child(action::<S>(
            chip(&format!("ev-filter-{}", kind.label()), kind.label(), on, t),
            move |st| st.toggle_event_filter(kind),
        ));
    }

    let shown: Vec<_> = sb
        .events
        .iter()
        .rev()
        .filter(|e| s.event_filter & e.kind.bit() != 0)
        .take(EVENT_ROWS_MAX)
        .collect();

    let head = row()
        .w_full()
        .justify_between()
        .center_y()
        .child(
            text(lc(&format!("{} shown  {} total", shown.len(), sb.total_events)))
                .font(FONT_MICRO)
                .color(t.ink_secondary),
        )
        .child(action::<S>(chip("ev-clear", "clear", false, t), |st| st.clear_events()));

    let mut list = col().key("event-list").w_full().gap(2.0);
    if shown.is_empty() {
        list = list.child(caption("no events", t));
    }
    for e in shown {
        list = list.child(
            row()
                .key(format!("ev-{}", e.seq))
                .w_full()
                .gap(6.0)
                .px(6.0)
                .py(2.0)
                .radius(4.0)
                .fill(if e.kind == SimEventKind::Goal { t.surface_active } else { t.surface_alt })
                .child(text(format!("{:7.2}", e.time)).w(48.0).font(FONT_MICRO).color(t.ink_muted))
                .child(text(e.kind.label()).w(48.0).font(FONT_MICRO).color(t.ink_secondary))
                .child(text(lc(&e.text)).font(FONT_MICRO).color(t.ink).truncate()),
        );
    }

    body.child(filter_row).child(head).child(hairline(t)).child(list)
}

// ---------------------------------------------------------------- Panel 9: view

const SHORTCUTS: [(&str, &str); 16] = [
    ("space", "play / pause"),
    (".", "step one tick"),
    ("r", "kickoff"),
    ("shift+r", "reset match"),
    ("[  ]", "slower / faster"),
    ("c", "next camera"),
    ("f", "follow next car"),
    ("0", "reset orbit"),
    ("drag 3d", "orbit"),
    ("wheel 3d", "zoom"),
    ("1  2  3", "fov / toi / attention"),
    ("h", "hide panels"),
    ("t  m", "theme / 3d mode"),
    ("tab", "next panel"),
    ("ctrl+1..9", "workspace"),
    ("super+alt+arrow", "carry panel"),
];

fn panel_view<S: UiHostState>(s: &ThriveUiState, inner_w: f32, t: MonoTheme) -> El {
    let fov = slider::<S>(
        "slider-fov",
        "camera fov",
        &format!("{:.0} deg", s.camera_fov),
        CAMERA_FOV_RANGE,
        1.0,
        inner_w,
        s,
        |u| u.camera_fov,
        ThriveUiState::set_camera_fov,
        t,
    );
    let zoom = slider::<S>(
        "slider-zoom",
        "camera distance",
        &format!("{:.0} uu", s.orbit_dist),
        ORBIT_DIST_RANGE,
        50.0,
        inner_w,
        s,
        |u| u.orbit_dist,
        |u, v| {
            u.orbit_dist = v;
            u.finalize_scene();
        },
        t,
    );

    let mut cam_row = row().w_full().gap(5.0).flex_wrap();
    for cam in InspectorCameraMode::ALL {
        cam_row = cam_row.child(action::<S>(
            chip(&format!("view-{}", cam.key_id()), cam.label(), s.snapshot.arena.camera_mode == cam, t),
            move |st| st.set_camera_mode(cam),
        ));
    }

    let actions = row()
        .w_full()
        .gap(5.0)
        .flex_wrap()
        .child(action::<S>(chip("view-reset-orbit", "reset camera", false, t), |st| {
            st.reset_orbit();
        }))
        .child(action::<S>(chip("view-follow-next", "follow next", false, t), |st| {
            st.follow_next_car();
        }))
        .child(action::<S>(chip("view-capture", "capture png", false, t), |st| {
            st.request_capture();
        }))
        .child(action::<S>(chip("view-hide-panels", "hide panels", false, t), |st| {
            st.toggle_hide_workspace_panels();
        }))
        .child(action::<S>(chip("view-reset-layout", "reset layout", false, t), |st| {
            st.reset_layout();
        }));

    let mut body = col()
        .w(inner_w)
        .gap(8.0)
        .child(cam_row)
        .child(fov)
        .child(zoom)
        .child(actions);
    if !s.status_note.is_empty() {
        body = body.child(
            text(lc(&s.status_note))
                .key("view-status")
                .font(FONT_MICRO)
                .color(t.ink_secondary)
                .wrap(),
        );
    }
    let mut keys = col().w_full().gap(2.0);
    for (k, what) in SHORTCUTS {
        keys = keys.child(kv_row(k, what, t));
    }
    body.child(hairline(t)).child(caption("shortcuts", t)).child(keys)
}

// ---------------------------------------------------------------- Panel 10: train

/// Current value of one job option (edited value or the spec default).
fn job_option_value(s: &ThriveUiState, spec: &JobOptionSpec) -> String {
    s.job_options
        .get(spec.key)
        .cloned()
        .unwrap_or_else(|| spec.default_value())
}

/// Canonical stored string for a numeric option value.
fn fmt_option_value(kind: JobOptionKind, v: f32) -> String {
    match kind {
        JobOptionKind::Slider { log10: true, .. } => format!("{v:.3e}"),
        JobOptionKind::Slider { step, .. } if step >= 1.0 => format!("{}", v.round() as i64),
        JobOptionKind::Slider { .. } => format!("{v:.4}"),
        _ => String::new(),
    }
}

/// Numeric job-option slider: identical geometry to the shared `slider` widget, but the
/// bound value lives in `job_options` (UI-local until `StartJob`). `log10` options slide
/// the exponent. Every edit emits a shell-local `SetJobOption`.
fn job_option_slider<S: UiHostState>(
    key_prefix: &str,
    spec: &JobOptionSpec,
    s: &ThriveUiState,
    width: f32,
    t: MonoTheme,
) -> El {
    let JobOptionKind::Slider { lo, hi, step, log10, .. } = spec.kind else {
        return col();
    };
    let raw: f32 = job_option_value(s, spec).parse().unwrap_or(0.0);
    let (value, shown) = if log10 {
        let v = if raw > 0.0 { raw.log10() } else { lo };
        (v.clamp(lo, hi), format!("{:.2e}", 10.0_f32.powf(v.clamp(lo, hi))))
    } else {
        (raw.clamp(lo, hi), if step >= 1.0 { format!("{raw:.0}") } else { format!("{raw:.4}") })
    };
    let span = (hi - lo).max(f32::EPSILON);
    let frac = ((value - lo) / span).clamp(0.0, 1.0);
    let knob = 12.0;
    let track_w = width.max(60.0);
    let knob_x = (track_w - knob) * frac;
    let snap = move |v: f32| ((v / step).round() * step).clamp(lo, hi);
    let key = spec.key.to_owned();
    let key2 = key.clone();
    let kind = spec.kind;

    let track = el()
        .key(format!("{key_prefix}-{}", spec.key))
        .role("slider")
        .label(lc(spec.label))
        .range_value(f64::from(value), f64::from(lo), f64::from(hi))
        .range_step(f64::from(step))
        .w(track_w)
        .h(24.0)
        .cursor(Cursor::Pointer)
        .child(el().absolute(0.0, 9.5).size(track_w, 5.0).radius(2.5).fill(t.track))
        .child(
            el().absolute(0.0, 9.5)
                .size((knob_x + knob * 0.5).max(2.0), 5.0)
                .radius(2.5)
                .fill(t.fill_solid),
        )
        .child(
            el().absolute(knob_x, 6.0)
                .size(knob, knob)
                .radius(knob * 0.5)
                .fill(t.ink)
                .border(1.0, t.surface),
        )
        .on_drag(move |st: &mut S, d: &mut Drag, _tx: &mut Tx| {
            if matches!(d.phase, Phase::Down | Phase::Move) && !d.cancelled() {
                let f = (d.x / d.w.max(1.0)).clamp(0.0, 1.0);
                let pos = snap(lo + f * span);
                let v = if log10 { 10.0_f32.powf(pos) } else { pos };
                st.ui_mut().set_job_option(&key, fmt_option_value(kind, v));
            }
        })
        .on_wheel(move |st: &mut S, w: WheelEvent, _tx: &mut Tx| {
            let delta = if w.dy.abs() >= w.dx.abs() { w.dy } else { -w.dx };
            if delta == 0.0 {
                return false;
            }
            let ui = st.ui_mut();
            let cur: f32 = ui
                .job_options
                .get(key2.as_str())
                .and_then(|v| v.parse().ok())
                .unwrap_or(0.0);
            let pos = if log10 {
                if cur > 0.0 { cur.log10() } else { lo }
            } else {
                cur
            };
            let next = snap(pos + step * delta.signum());
            let v = if log10 { 10.0_f32.powf(next) } else { next };
            ui.set_job_option(&key2, fmt_option_value(kind, v));
            true
        });

    col()
        .w(track_w)
        .gap(3.0)
        .child(
            row()
                .w_full()
                .justify_between()
                .center_y()
                .child(text(lc(spec.label)).font(FONT_MICRO).color(t.ink_secondary))
                .child(text(lc(&shown)).font(FONT_MONO).color(t.ink)),
        )
        .child(track)
}

/// One checkpoint picker row (shared by the train and eval panels, distinct key prefixes).
fn checkpoint_row<S: UiHostState>(
    key: String,
    entry: &crate::telemetry::CheckpointEntry,
    selected: bool,
    t: MonoTheme,
) -> El {
    let path = entry.path.clone();
    let name = lc(&entry.name);
    let label = lc(&format!("select checkpoint {}", entry.name));
    let mib = entry.bytes as f32 / (1024.0 * 1024.0);
    action::<S>(
        row()
            .key(key)
            .role("button")
            .label(label)
            .w_full()
            .h(22.0)
            .px(6.0)
            .gap(8.0)
            .radius(5.0)
            .center_y()
            .cursor(Cursor::Pointer)
            .fill(if selected { t.surface_active } else { t.surface_alt })
            .border(1.0, if selected { t.border_focus } else { t.border })
            .hover(t.surface_hover)
            .child(text(name).font(FONT_MONO).color(t.ink).truncate())
            .child(
                text(lc(&format!("{mib:.1} mib")))
                    .font(FONT_MICRO)
                    .color(t.ink_muted),
            ),
        move |st| st.select_checkpoint(path.clone()),
    )
}

fn no_job_host_note(t: MonoTheme) -> El {
    el().w_full()
        .px(10.0)
        .py(8.0)
        .radius(8.0)
        .fill(t.surface_alt)
        .border(1.0, t.border_focus)
        .child(
            text("no job runner on this host: run thrive ui to launch ml jobs")
                .font(FONT_MICRO)
                .color(t.ink_secondary)
                .wrap(),
        )
}

fn panel_train<S: UiHostState>(s: &ThriveUiState, inner_w: f32, t: MonoTheme) -> El {
    let jobs = &s.snapshot.jobs;
    let mut body = col().w(inner_w).gap(8.0);
    if !jobs.live {
        body = body.child(no_job_host_note(t));
    }

    // Job selector: one chip per CLI subcommand.
    let mut job_row = row().w_full().gap(5.0).flex_wrap();
    for kind in JobKind::ALL {
        let active = s.selected_job == kind;
        let node = if jobs.live {
            action::<S>(chip(kind.key_id(), kind.label(), active, t), move |st| {
                st.select_job(kind);
            })
        } else {
            disabled_chip(kind.key_id(), kind.label(), t)
        };
        job_row = job_row.child(node);
    }

    // Live lifecycle card: phase / step / loss / pid + progress meter + host note.
    let progress = if jobs.total > 0 {
        (jobs.step as f32 / jobs.total as f32).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let lifecycle = col()
        .key("train-lifecycle")
        .w_full()
        .px(10.0)
        .py(8.0)
        .gap(6.0)
        .radius(8.0)
        .fill(t.surface_alt)
        .border(1.0, if jobs.phase == JobPhase::Running { t.border_focus } else { t.border })
        .child(
            row()
                .w_full()
                .gap(8.0)
                .child(stat_cell("job-phase", "phase", jobs.phase.label(), t))
                .child(stat_cell(
                    "job-step",
                    "step",
                    &if jobs.total > 0 { format!("{} / {}", jobs.step, jobs.total) } else { "—".into() },
                    t,
                ))
                .child(stat_cell("job-loss", "loss", &format!("{:.3}", jobs.loss), t))
                .child(stat_cell(
                    "job-pid",
                    "pid",
                    &if jobs.pid > 0 { jobs.pid.to_string() } else { "—".into() },
                    t,
                )),
        )
        .child(meter_bar((inner_w - 20.0).max(120.0), progress, None, t))
        .child(
            text(lc(&if jobs.note.is_empty() {
                format!("{}  {}", jobs.kind.label(), jobs.kind.summary())
            } else {
                jobs.note.clone()
            }))
            .font(FONT_MICRO)
            .color(t.ink_secondary)
            .wrap(),
        );

    let running = jobs.phase == JobPhase::Running;
    let can_stop = running || !jobs.queued.is_empty();
    let transport = row()
        .w_full()
        .gap(5.0)
        .flex_wrap()
        .child(if jobs.live {
            action::<S>(
                chip("btn-job-start", if running { "queue job" } else { "start job" }, false, t),
                |st| st.start_job(),
            )
        } else {
            disabled_chip("btn-job-start", "start job", t)
        })
        .child(if jobs.live && can_stop {
            action::<S>(chip("btn-job-stop", "stop job", false, t), |st| st.stop_job())
        } else {
            disabled_chip("btn-job-stop", "stop job", t)
        });

    // Editable hyperparameters of the selected job (sliders + choice chips from the kit).
    let mut options = col().w_full().gap(6.0);
    for spec in s.selected_job.option_specs() {
        match spec.kind {
            JobOptionKind::Slider { .. } => {
                options = options.child(job_option_slider::<S>("opt", spec, s, inner_w, t));
            }
            JobOptionKind::Choice { values, .. } => {
                let current = job_option_value(s, spec);
                let mut choice_row = row().w_full().gap(5.0).flex_wrap().center_y()
                    .child(caption(spec.label, t));
                for value in values {
                    let active = current == *value;
                    let key = spec.key.to_owned();
                    let owned = (*value).to_owned();
                    choice_row = choice_row.child(action::<S>(
                        chip(
                            &format!("opt-{}-{}", spec.key, value.to_lowercase()),
                            value,
                            active,
                            t,
                        ),
                        move |st| st.set_job_option(&key, owned.clone()),
                    ));
                }
                options = options.child(choice_row);
            }
            JobOptionKind::Checkpoint { required } => {
                let current = job_option_value(s, spec);
                let shown = if current.is_empty() { "pick a checkpoint below".into() } else { current.clone() };
                options = options.child(
                    row()
                        .w_full()
                        .justify_between()
                        .center_y()
                        .gap(8.0)
                        .child(caption(spec.label, t))
                        .child(
                            text(lc(&shown))
                                .font(FONT_MONO)
                                .color(if current.is_empty() && required { t.ink_secondary } else { t.ink })
                                .truncate(),
                        ),
                );
            }
        }
    }

    // Checkpoint list (host scan): selecting feeds eval / play / resume jobs + verify.
    let mut ckpts = col().w_full().gap(3.0);
    if jobs.checkpoints.is_empty() {
        ckpts = ckpts.child(caption("no checkpoints found", t));
    }
    let active_ck = &s.snapshot.sandbox.active_checkpoint;
    let selected_ck = s
        .job_options
        .get("checkpoint")
        .filter(|v| !v.is_empty())
        .cloned()
        .unwrap_or_else(|| active_ck.clone());
    for (i, entry) in jobs.checkpoints.iter().enumerate() {
        let is_selected = entry.path == selected_ck
            || entry.name == selected_ck
            || (!active_ck.is_empty() && entry.name == *active_ck);
        ckpts = ckpts.child(checkpoint_row::<S>(
            format!("ckpt-row-{i}"),
            entry,
            is_selected,
            t,
        ));
    }

    body = body
        .child(caption("job", t))
        .child(job_row)
        .child(lifecycle)
        .child(transport);
    if !jobs.queued.is_empty() {
        let queued = jobs.queued.iter().map(|k| k.label()).collect::<Vec<_>>().join(", ");
        body = body.child(kv_row("queued", &queued, t));
    }
    body.child(hairline(t))
        .child(caption("hyperparameters", t))
        .child(options)
        .child(hairline(t))
        .child(caption("checkpoints", t))
        .child(ckpts)
}

// ---------------------------------------------------------------- Panel 11: eval

fn outcome_badge(phase: JobPhase, t: MonoTheme) -> El {
    let solid = phase == JobPhase::Done;
    el().px(7.0)
        .py(2.0)
        .radius(5.0)
        .fill(if solid { t.fill_solid } else { t.surface })
        .border(1.0, if phase == JobPhase::Failed { t.border_focus } else if solid { t.fill_solid } else { t.border })
        .child(
            text(phase.label())
                .font(FONT_MICRO)
                .color(if solid { t.ink_inverse } else { t.ink }),
        )
}

fn panel_eval<S: UiHostState>(s: &ThriveUiState, inner_w: f32, t: MonoTheme) -> El {
    let jobs = &s.snapshot.jobs;
    let mut body = col().w(inner_w).gap(8.0);
    if !jobs.live {
        body = body.child(no_job_host_note(t));
    }

    // Suite launcher: each chip starts the matching CLI job (queued behind the GPU slot).
    let mut suite_row = row().w_full().gap(5.0).flex_wrap();
    for suite in EvalSuite::ALL {
        let active = s.selected_suite == suite;
        let node = if jobs.live {
            action::<S>(chip(suite.key_id(), suite.label(), active, t), move |st| {
                st.run_eval(suite);
            })
        } else {
            disabled_chip(suite.key_id(), suite.label(), t)
        };
        suite_row = suite_row.child(node);
    }
    let audits_row = row()
        .w_full()
        .gap(5.0)
        .flex_wrap()
        .child(if jobs.live {
            action::<S>(chip("btn-escape-tests", "safe corpus audit", false, t), |st| {
                st.run_escape_tests();
            })
        } else {
            disabled_chip("btn-escape-tests", "safe corpus audit", t)
        })
        .child(if jobs.live {
            action::<S>(chip("btn-eval-dusk", "dusk consolidation", false, t), |st| {
                st.run_dusk();
            })
        } else {
            disabled_chip("btn-eval-dusk", "dusk consolidation", t)
        });

    // Eval options: checkpoint + seeds (shared job_options with the train panel).
    let seeds_spec = JobOptionSpec {
        key: "seeds",
        label: "seeds",
        kind: JobOptionKind::Slider { lo: 1.0, hi: 20.0, step: 1.0, default: 5.0, log10: false },
    };
    let selected_ck = s.job_options.get("checkpoint").cloned().unwrap_or_default();
    let ck_caption = row()
        .w_full()
        .justify_between()
        .center_y()
        .gap(8.0)
        .child(caption("checkpoint", t))
        .child(
            text(lc(&if selected_ck.is_empty() { "pick below".into() } else { selected_ck.clone() }))
                .font(FONT_MONO)
                .color(t.ink)
                .truncate(),
        );
    let mut ckpts = col().w_full().gap(3.0);
    if jobs.checkpoints.is_empty() {
        ckpts = ckpts.child(caption("no checkpoints found", t));
    }
    let active_ck = &s.snapshot.sandbox.active_checkpoint;
    for (i, entry) in jobs.checkpoints.iter().enumerate() {
        let is_selected = entry.path == selected_ck
            || entry.name == selected_ck
            || (!active_ck.is_empty() && entry.name == *active_ck);
        ckpts = ckpts.child(checkpoint_row::<S>(
            format!("eval-ckpt-{i}"),
            entry,
            is_selected,
            t,
        ));
    }

    // Finished-job history (newest first) with outcome badges.
    let mut history = col().w_full().gap(3.0);
    if jobs.history.is_empty() {
        history = history.child(caption("no finished jobs yet", t));
    }
    for (i, rec) in jobs.history.iter().enumerate() {
        history = history.child(
            row()
                .key(format!("hist-row-{i}"))
                .w_full()
                .px(8.0)
                .py(4.0)
                .gap(8.0)
                .center_y()
                .radius(6.0)
                .fill(t.surface_alt)
                .border(1.0, t.border)
                .child(text(rec.kind.label()).w(110.0).font(FONT_MONO).color(t.ink).truncate())
                .child(outcome_badge(rec.outcome, t))
                .child(text(lc(&rec.note)).font(FONT_MICRO).color(t.ink_secondary).truncate()),
        );
    }

    // Gate report badges parsed from results/*.md by the host.
    let mut gates = col().w_full().gap(3.0);
    if jobs.gates.is_empty() {
        gates = gates.child(caption("no gate reports found", t));
    }
    for (i, g) in jobs.gates.iter().enumerate() {
        let pass = g.verdict == "pass";
        let fail = g.verdict == "fail";
        gates = gates.child(
            row()
                .key(format!("gate-row-{i}"))
                .w_full()
                .px(8.0)
                .py(4.0)
                .gap(8.0)
                .center_y()
                .radius(6.0)
                .fill(t.surface_alt)
                .border(1.0, if fail { t.border_focus } else { t.border })
                .child(text(lc(&g.name)).w(60.0).font(FONT_MONO).color(t.ink))
                .child(
                    el().px(7.0)
                        .py(2.0)
                        .radius(5.0)
                        .fill(if pass { t.fill_solid } else { t.surface })
                        .border(1.0, if fail { t.border_focus } else if pass { t.fill_solid } else { t.border })
                        .child(
                            text(lc(&g.verdict))
                                .font(FONT_MICRO)
                                .color(if pass { t.ink_inverse } else { t.ink }),
                        ),
                )
                .child(text(lc(&g.detail)).font(FONT_MICRO).color(t.ink_muted).truncate()),
        );
    }

    body.child(caption("suite", t))
        .child(suite_row)
        .child(audits_row)
        .child(hairline(t))
        .child(ck_caption)
        .child(job_option_slider::<S>("eval", &seeds_spec, s, inner_w, t))
        .child(ckpts)
        .child(hairline(t))
        .child(caption("job history", t))
        .child(history)
        .child(hairline(t))
        .child(caption("gate reports", t))
        .child(gates)
}

// ---------------------------------------------------------------- Panel 12: research

/// Most viewer lines rendered at once (the shell caps the stored text too).
const RESEARCH_LINES_MAX: usize = 240;

fn panel_research<S: UiHostState>(s: &ThriveUiState, inner_w: f32, t: MonoTheme) -> El {
    let files = &s.snapshot.research.files;

    // Read-only file tree grouped by top-level directory.
    let tree_w = (inner_w * 0.3).clamp(150.0, 340.0);
    let mut groups: Vec<(String, Vec<usize>)> = Vec::new();
    for (i, path) in files.iter().enumerate() {
        let dir = path.split_once('/').map_or("", |(d, _)| d).to_owned();
        if let Some(g) = groups.iter_mut().find(|(d, _)| *d == dir) {
            g.1.push(i);
        } else {
            groups.push((dir, vec![i]));
        }
    }
    let mut tree = col().w(tree_w).gap(3.0);
    if files.is_empty() {
        tree = tree.child(caption("no research files found", t));
    }
    for (dir, indices) in &groups {
        tree = tree.child(caption(&format!("{dir}/"), t));
        for &i in indices {
            let path = files[i].clone();
            let name = path.split_once('/').map_or(path.as_str(), |(_, n)| n);
            let selected = s.research_selected == path;
            let label = lc(&format!("open {path}"));
            tree = tree.child(action::<S>(
                row()
                    .key(format!("research-file-{i}"))
                    .role("button")
                    .label(label)
                    .w_full()
                    .h(22.0)
                    .px(6.0)
                    .radius(5.0)
                    .center_y()
                    .cursor(Cursor::Pointer)
                    .fill(if selected { t.surface_active } else { t.surface_alt })
                    .border(1.0, if selected { t.border_focus } else { t.border })
                    .hover(t.surface_hover)
                    .child(text(lc(name)).font(FONT_MONO).color(t.ink).truncate()),
                move |st| st.open_research_file(path.clone()),
            ));
        }
    }

    // Sanitized read-only text viewer (the shell reads + sanitizes; the view only renders).
    let mut viewer = col().grow(1.0).min_w(0.0).gap(2.0);
    let heading = if s.research_selected.is_empty() {
        "select a file to read".to_owned()
    } else {
        s.research_selected.clone()
    };
    viewer = viewer.child(caption(&heading, t));
    if s.research_text.is_empty() {
        viewer = viewer.child(caption("empty viewer", t));
    } else {
        let lines: Vec<&str> = s.research_text.lines().collect();
        for line in lines.iter().take(RESEARCH_LINES_MAX) {
            viewer = viewer.child(
                text(lc(line))
                    .font(FONT_MONO)
                    .color(t.ink_secondary)
                    .wrap(),
            );
        }
        if lines.len() > RESEARCH_LINES_MAX {
            viewer = viewer.child(caption(
                &format!("showing first {RESEARCH_LINES_MAX} lines"),
                t,
            ));
        }
    }

    row().w_full().gap(12.0).child(tree).child(viewer)
}

// ---------------------------------------------------------------- Floating Panel Chrome

fn build_floating_panel<S: UiHostState>(
    s: &ThriveUiState,
    panel: &FloatingPanel,
    t: MonoTheme,
) -> El {
    let kind = panel.kind;
    let is_focused = s.focused_panel == kind;

    // Header strictly contains ONLY two direct children:
    // 1. single lowercase panel title on the left
    // 2. `–` diminish button on the right
    // Zero counters, timestamps, icons, pills, eyebrow labels, or double titles!
    let title_el = text(kind.title())
        .font(FONT_PANEL)
        .color(if is_focused { t.ink } else { t.ink_secondary });

    let diminish_btn = action::<S>(
        el().key(format!("min-{}", kind.title()))
            .role("button")
            .label(format!("diminish {}", kind.title()))
            .size(22.0, 22.0)
            .radius(6.0)
            .center()
            .cursor(Cursor::Pointer)
            .hover(t.surface_hover)
            .press(t.surface_active)
            .child(text("–").font(FONT_LABEL).color(t.ink_secondary)),
        move |st| st.toggle_minimize(kind),
    );

    let header = row()
        .key(format!("drag-{}", kind.title()))
        .w_full()
        .h(PANEL_HEADER_H)
        .px(PANEL_PADDING)
        .justify_between()
        .center_y()
        .border_sides([0.0, 0.0, 1.0, 0.0], t.border)
        .cursor(if panel.drag_origin.is_some() {
            Cursor::Grabbing
        } else {
            Cursor::Grab
        })
        .on_drag(move |state: &mut S, drag: &mut Drag, _tx: &mut Tx| {
            let ui = state.ui_mut();
            match drag.phase {
                Phase::Down => {
                    if drag.clicks >= 2 {
                        // Double-click on the header: maximize / restore.
                        ui.toggle_maximize(kind);
                        return;
                    }
                    ui.focus_panel(kind);
                    let p = ui.panel_mut(kind);
                    p.restore_rect = None;
                    p.drag_origin = Some((p.x, p.y));
                }
                Phase::Move => {
                    let Some((ox, oy)) = ui.panel(kind).drag_origin else {
                        return;
                    };
                    if drag.cancelled() {
                        let p = ui.panel_mut(kind);
                        p.x = ox;
                        p.y = oy;
                    } else {
                        let (cx, cy) = ui.clamp_panel_position(ox + drag.dx, oy + drag.dy);
                        let p = ui.panel_mut(kind);
                        p.x = cx;
                        p.y = cy;
                    }
                }
                Phase::Up => {
                    let p = ui.panel_mut(kind);
                    if drag.cancelled()
                        && let Some((ox, oy)) = p.drag_origin
                    {
                        p.x = ox;
                        p.y = oy;
                    }
                    p.drag_origin = None;
                }
            }
        })
        .child(title_el)
        .child(diminish_btn);

    // Explicitly bind scrollable cross-axis width to `panel.w - PANEL_PADDING * 2.0`
    // so wrapped chip rows never clip inside Rune's unbounded scroll cross-axis.
    let inner_w = (panel.w - PANEL_PADDING * 2.0).max(120.0);
    let inner = match kind {
        PanelKind::Arena => panel_arena::<S>(s, inner_w, t),
        PanelKind::Choice => panel_choice::<S>(s, inner_w, t),
        PanelKind::Population => panel_population::<S>(s, inner_w, t),
        PanelKind::Mind => panel_mind(&s.snapshot.mind, inner_w, t),
        PanelKind::League => panel_league::<S>(s, inner_w, t),
        PanelKind::System => panel_system::<S>(&s.snapshot.system, inner_w, t),
        PanelKind::Sandbox => panel_sandbox::<S>(s, inner_w, t),
        PanelKind::Events => panel_events::<S>(s, inner_w, t),
        PanelKind::View => panel_view::<S>(s, inner_w, t),
        PanelKind::Train => panel_train::<S>(s, inner_w, t),
        PanelKind::Eval => panel_eval::<S>(s, inner_w, t),
        PanelKind::Research => panel_research::<S>(s, inner_w, t),
    };

    let scrollable_body = col()
        .key(format!("scroll-{}", kind.title()))
        .w_full()
        .grow(1.0)
        .px(PANEL_PADDING)
        .py(12.0)
        .scroll(ScrollSpec::default())
        .child(inner.w(inner_w));

    // Bottom-right resize grip (inside the body area, never in the header).
    let grip = el()
        .key(format!("resize-{}", kind.title()))
        .role("button")
        .label(format!("resize {}", kind.title()))
        .absolute(panel.w - 24.0, panel.h - 24.0)
        .size(22.0, 22.0)
        .cursor(Cursor::ResizeNwse)
        .child(
            canvas(
                Shape::new()
                    .line([20.0, 11.0], [11.0, 20.0], 1.0, rune::LineCap::Round, t.ink_muted)
                    .line([20.0, 16.0], [16.0, 20.0], 1.0, rune::LineCap::Round, t.ink_muted)
                    .view_box(22.0, 22.0),
            )
            .w_full()
            .h_full(),
        )
        .on_drag(move |state: &mut S, drag: &mut Drag, _tx: &mut Tx| {
            let ui = state.ui_mut();
            match drag.phase {
                Phase::Down => {
                    ui.focus_panel(kind);
                    let p = ui.panel_mut(kind);
                    p.restore_rect = None;
                    p.resize_origin = Some((p.w, p.h));
                }
                Phase::Move => {
                    let Some((ow, oh)) = ui.panel(kind).resize_origin else {
                        return;
                    };
                    let (w, h) = ui.clamp_panel_size(kind, ow + drag.dx, oh + drag.dy);
                    let p = ui.panel_mut(kind);
                    p.w = w;
                    p.h = h;
                }
                Phase::Up => {
                    let p = ui.panel_mut(kind);
                    if drag.cancelled()
                        && let Some((ow, oh)) = p.resize_origin
                    {
                        p.w = ow;
                        p.h = oh;
                    }
                    p.resize_origin = None;
                }
            }
        });

    col()
        .key(kind.key_id())
        .absolute(panel.x, panel.y)
        .size(panel.w, panel.h)
        .radius(PANEL_RADIUS)
        .continuous_corners()
        .backdrop_blur(20.0)
        .fill(t.surface)
        .border(1.0, if is_focused { t.border_focus } else { t.border })
        .shadow(10.0, 28.0, t.shadow)
        .on_background_press(move |state: &mut S| state.ui_mut().focus_panel(kind))
        .child(header)
        .child(scrollable_body)
        .child(grip)
}

// ---------------------------------------------------------------- Top-Level Pure View

/// Generic top-level pure monochrome view for both desktop hosts and headless tests.
pub fn view_for_state<S: UiHostState>(s: &ThriveUiState) -> El {
    let t = MonoTheme::for_appearance(s.dark);

    // Workspace index chips (`1`, `2`, ...)
    let mut ws_strip = row().gap(4.0).center_y();
    for (idx, num) in s.workspaces.iter().enumerate() {
        let active = idx == s.active_workspace;
        ws_strip = ws_strip.child(action::<S>(
            el().key(format!("ws-{idx}"))
                .role("button")
                .label(format!("workspace {num}"))
                .size(24.0, 24.0)
                .radius(6.0)
                .continuous_corners()
                .center()
                .cursor(Cursor::Pointer)
                .fill(if active { t.fill_solid } else { t.surface_alt })
                .border(1.0, if active { t.fill_solid } else { t.border })
                .child(
                    text(format!("{num}"))
                        .font(FONT_MICRO)
                        .color(if active { t.ink_inverse } else { t.ink_secondary }),
                ),
            move |st| st.switch_workspace(idx),
        ));
    }

    // Right compact lowercase toggle chips + window minimize / close controls
    let mut controls = row().gap(6.0).center_y();
    controls = controls.child(action::<S>(
        chip(
            "btn-train",
            if s.training_active { "training on" } else { "training off" },
            s.training_active,
            t,
        ),
        |st| st.toggle_training(),
    ));
    if s.snapshot.sandbox.live {
        let paused = s.snapshot.sandbox.paused;
        controls = controls.child(action::<S>(
            chip("btn-sim", if paused { "sim paused" } else { "sim live" }, !paused, t),
            |st| st.toggle_sim_paused(),
        ));
    }
    controls = controls.child(action::<S>(
        chip("btn-dusk", "dusk", s.dusk_active, t),
        |st| st.trigger_dusk(),
    ));
    controls = controls.child(action::<S>(
        chip(
            "btn-motor",
            s.motor_profile.label(),
            s.motor_profile == MotorProfileMode::Elite,
            t,
        ),
        |st| st.toggle_motor_profile(),
    ));
    controls = controls.child(action::<S>(
        chip(
            "btn-3d-mode",
            if s.monochrome_3d {
                "3d mono"
            } else {
                "3d color"
            },
            s.monochrome_3d,
            t,
        ),
        |st| st.toggle_monochrome_3d(),
    ));
    controls = controls.child(action::<S>(
        chip("btn-theme", if s.dark { "dark" } else { "light" }, false, t),
        |st| st.toggle_dark(),
    ));

    let win_min_btn = el()
        .key("win-minimize")
        .role("button")
        .label("minimize window")
        .size(24.0, 24.0)
        .radius(6.0)
        .continuous_corners()
        .center()
        .fill(t.surface_alt)
        .border(1.0, t.border)
        .hover(t.surface_hover)
        .press(t.surface_active)
        .cursor(Cursor::Pointer)
        .on_press_tx(|_s: &mut S, tx: &mut Tx| tx.minimize())
        .child(text("–").font(FONT_LABEL).color(t.ink));

    let win_close_btn = el()
        .key("win-close")
        .role("button")
        .label("close window")
        .size(24.0, 24.0)
        .radius(6.0)
        .continuous_corners()
        .center()
        .fill(t.surface_alt)
        .border(1.0, t.border)
        .hover(t.surface_hover)
        .press(t.surface_active)
        .cursor(Cursor::Pointer)
        .on_press_tx(|_s: &mut S, tx: &mut Tx| tx.close_window())
        .child(text("×").font(FONT_LABEL).color(t.ink));

    controls = controls.child(win_min_btn).child(win_close_btn);

    // `dock-bar` of minimized panels lives in the top bar (next to the workspace strip) so it
    // never covers the bottom of a floating panel; it renders ONLY when >= 1 panel on the
    // active workspace is minimized.
    let minimized_here: Vec<PanelKind> = s
        .panels
        .iter()
        .filter(|p| p.workspace == s.active_workspace && p.minimized)
        .map(|p| p.kind)
        .collect();
    let mut left = row()
        .gap(12.0)
        .center_y()
        .child(text("thrive").font(FONT_PANEL).color(t.ink))
        .child(ws_strip);
    if !minimized_here.is_empty() {
        let mut dock = row().key("dock-bar").gap(6.0).center_y();
        for kind in minimized_here {
            dock = dock.child(action::<S>(
                el().key(format!("dock-{}", kind.title()))
                    .role("button")
                    .label(format!("restore {}", kind.title()))
                    .h(24.0)
                    .px(10.0)
                    .gap(5.0)
                    .radius(6.0)
                    .continuous_corners()
                    .center()
                    .fill(t.surface_alt)
                    .border(1.0, t.border_focus)
                    .hover(t.surface_hover)
                    .press(t.surface_active)
                    .cursor(Cursor::Pointer)
                    .child(text("+").font(FONT_MICRO).color(t.ink_secondary))
                    .child(text(kind.title()).font(FONT_LABEL).color(t.ink)),
                move |st| st.toggle_minimize(kind),
            ));
        }
        left = left.child(el().size(1.0, 18.0).fill(t.border)).child(dock);
    }

    let top_bar = row()
        .key("top-bar")
        .w_full()
        .h(TOP_BAR_H)
        .px(16.0)
        .justify_between()
        .center_y()
        .backdrop_blur(20.0)
        .fill(t.surface)
        .border_sides([0.0, 0.0, 1.0, 0.0], t.border)
        .window_drag()
        .child(left)
        .child(controls);

    // Full-bleed live 3D stadium viewport rendered behind floating frosted panels.
    // Drag = orbit around the ball, wheel = zoom (every camera mode).
    let viewport = el()
        .key("viewport-3d")
        .pin(Some(0.0), Some(0.0), Some(0.0), Some(0.0))
        .pixels_fit(&s.viewport_pixels, SurfaceFit::Fill)
        .image_filter(ImageFilter::Linear)
        .cursor(if s.orbit_drag_origin.is_some() {
            Cursor::Grabbing
        } else {
            Cursor::Default
        })
        .on_drag(|state: &mut S, drag: &mut Drag, _tx: &mut Tx| {
            let ui = state.ui_mut();
            match drag.phase {
                Phase::Down => ui.begin_orbit_drag(),
                Phase::Move => {
                    if !drag.cancelled() {
                        ui.update_orbit_drag(drag.dx, drag.dy);
                    }
                }
                Phase::Up => {
                    if drag.cancelled() {
                        ui.cancel_active_drag();
                    }
                    ui.end_orbit_drag();
                }
            }
        })
        .on_wheel(|state: &mut S, w: WheelEvent, _tx: &mut Tx| {
            if w.dy == 0.0 {
                return false;
            }
            state.ui_mut().zoom_camera(-w.dy);
            true
        });

    let mut stage = el()
        .key("workspace-stage")
        .w_full()
        .h_full()
        .fill(t.bg)
        .on_layout(|state: &mut S, [_, _, w, h]| {
            state.ui_mut().handle_viewport_resize(w, h);
        })
        .child(viewport)
        .child(top_bar);

    // Visible floating panels on the active workspace ordered by ascending z_order.
    let mut visible_indices: Vec<usize> = s
        .panels
        .iter()
        .enumerate()
        .filter(|(_, p)| p.workspace == s.active_workspace && !p.minimized)
        .map(|(i, _)| i)
        .collect();
    visible_indices.sort_by_key(|&i| s.panels[i].z_order);

    for idx in visible_indices {
        stage = stage.child(build_floating_panel::<S>(s, &s.panels[idx], t));
    }


    col().w_full().h_full().fill(t.bg).child(stage)
}

/// Pure top-level view function (`view_for(&ThriveUiState) -> El`).
pub fn view_for(state: &ThriveUiState) -> El {
    view_for_state::<ThriveUiState>(state)
}
