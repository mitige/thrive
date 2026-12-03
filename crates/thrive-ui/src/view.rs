#![forbid(unsafe_code)]

//! Pure monochrome lowercase OKLab Rune UI view (`view_for(&ThriveUiState) -> El`).
//!
//! Zero CUDA, zero filesystem, zero network, and zero physics I/O.
//! Strictly enforces every MAGI law (`magi_0003_f2d65c`) and `spec/06-sober-rune-ui.md`:
//! - Strict zero-chroma OKLab grayscale (`a = 0.0, b = 0.0`) in dark & light themes.
//! - Full lowercase everywhere (`lc`), zero middle-dot (`·`) separators.
//! - Zero hero sections, zero status footers (bottom-left `dock-bar` renders ONLY
//!   when >= 1 panel is minimized), zero double titles, zero eyebrows, zero panel meta.
//! - Panel headers contain ONLY the single lowercase title + `–` diminish button.
//! - Scrollable bodies explicitly bind `.w(panel.w - PANEL_PADDING * 2.0)`.

use crate::state::{FloatingPanel, PanelKind, ThriveUiState};
use crate::telemetry::{
    ChoiceTelemetry, DriveReading, InspectorCameraMode, LeagueTelemetry, MindTelemetry,
    MotorProfileMode, PlantedTrap, PopulationTelemetry, SystemTelemetry, TeamFormat,
};
use crate::tokens::*;
use rune::tok::motion;
use rune::{
    Align, Cursor, Drag, El, ImageFilter, Phase, ScrollSpec, Shape, SurfaceFit, Tx, canvas, col,
    el, row, text,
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
        format!("{:.0}", v)
    }
}

fn format_clock(sec: f32) -> String {
    let total = sec.max(0.0).round() as u32;
    format!("{}:{:02}", total / 60, total % 60)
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

    let mut speed_row = row().w_full().gap(5.0).flex_wrap();
    for (key, lbl, val) in [
        ("speed-05", "0.5x", 0.5_f32),
        ("speed-10", "1.0x", 1.0_f32),
        ("speed-20", "2.0x", 2.0_f32),
    ] {
        let active = (a.playback_speed - val).abs() < 0.05;
        speed_row = speed_row.child(action::<S>(chip(key, lbl, active, t), move |st| {
            st.set_playback_speed(val);
        }));
    }

    let mut cam_row = row().w_full().gap(5.0).flex_wrap();
    for cam in InspectorCameraMode::ALL {
        let active = a.camera_mode == cam;
        let k = match cam {
            InspectorCameraMode::BallCam => "cam-ball",
            InspectorCameraMode::CarCam => "cam-car",
            InspectorCameraMode::Director => "cam-director",
        };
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

    col()
        .w(inner_w)
        .gap(8.0)
        .child(slot_row)
        .child(fmt_row)
        .child(speed_row)
        .child(cam_row)
        .child(ov_row)
        .child(hairline(t))
        .child(metrics)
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

    if pop.minds.is_empty() {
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
        for m in &pop.minds {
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
                    text(lc(&format!("{:+.2}", val)))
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

fn panel_league<S: UiHostState>(l: &LeagueTelemetry, inner_w: f32, t: MonoTheme) -> El {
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
                    text(lc(&format!("{} clean corpus bots", clean_count)))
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

    for (idx, bot) in l.bots.iter().enumerate() {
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
                    ui.focus_panel(kind);
                    let p = ui.panel_mut(kind);
                    p.drag_origin = Some((p.x, p.y));
                }
                Phase::Move => {
                    let (ox, oy) = {
                        let p = ui.panel(kind);
                        p.drag_origin.unwrap_or((p.x, p.y))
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
        PanelKind::League => panel_league::<S>(&s.snapshot.league, inner_w, t),
        PanelKind::System => panel_system::<S>(&s.snapshot.system, inner_w, t),
    };

    let scrollable_body = col()
        .key(format!("scroll-{}", kind.title()))
        .w_full()
        .grow(1.0)
        .px(PANEL_PADDING)
        .py(12.0)
        .scroll(ScrollSpec::default())
        .child(inner.w(inner_w));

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
            if s.training_active { "pause" } else { "train" },
            s.training_active,
            t,
        ),
        |st| st.toggle_training(),
    ));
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
        .child(
            row()
                .gap(12.0)
                .center_y()
                .child(text("thrive").font(FONT_PANEL).color(t.ink))
                .child(ws_strip),
        )
        .child(controls);

    // Full-bleed live 3D stadium viewport rendered behind floating frosted panels.
    let viewport = el()
        .key("viewport-3d")
        .pin(Some(0.0), Some(0.0), Some(0.0), Some(0.0))
        .pixels_fit(&s.viewport_pixels, SurfaceFit::Fill)
        .image_filter(ImageFilter::Linear);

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

    // Compact bottom-left `dock-bar`: renders ONLY when >= 1 panel on the active workspace
    // is minimized; disappears completely when empty (zero bottom status footer!).
    let minimized_here: Vec<PanelKind> = s
        .panels
        .iter()
        .filter(|p| p.workspace == s.active_workspace && p.minimized)
        .map(|p| p.kind)
        .collect();

    if !minimized_here.is_empty() {
        let mut dock = row()
            .key("dock-bar")
            .gap(8.0)
            .pin(Some(16.0), None, None, Some(16.0));
        for kind in minimized_here {
            dock = dock.child(action::<S>(
                el().key(format!("dock-{}", kind.title()))
                    .role("button")
                    .label(format!("restore {}", kind.title()))
                    .h(28.0)
                    .px(12.0)
                    .radius(8.0)
                    .continuous_corners()
                    .center()
                    .backdrop_blur(20.0)
                    .fill(t.surface)
                    .border(1.0, t.border_focus)
                    .hover(t.surface_hover)
                    .press(t.surface_active)
                    .cursor(Cursor::Pointer)
                    .child(text(kind.title()).font(FONT_LABEL).color(t.ink)),
                move |st| st.toggle_minimize(kind),
            ));
        }
        stage = stage.child(dock);
    }

    col().w_full().h_full().fill(t.bg).child(stage)
}

/// Pure top-level view function (`view_for(&ThriveUiState) -> El`).
pub fn view_for(state: &ThriveUiState) -> El {
    view_for_state::<ThriveUiState>(state)
}
