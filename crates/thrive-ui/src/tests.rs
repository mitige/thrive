#![forbid(unsafe_code)]

//! Comprehensive automated `rune::Runtime` layout, zero-chroma `OKLab`, lowercase,
//! zero-chrome, floating panel drag/clamp/Escape-rollback, workspace carry,
//! telemetry slot, and headless monochrome 3D PNG snapshot tests for `thrive-ui`.

use crate::host::{
    DesktopShell, build_desktop_app, coalesce_intents, load_layout, save_headless_3d_snapshot,
    save_layout,
};
use crate::state::{
    CAMERA_FOV_RANGE, EVENT_FILTER_ALL, ORBIT_DIST_RANGE, PANEL_MIN_H, PANEL_MIN_W, PanelKind,
    ThriveUiState, UiLayout,
};
use crate::telemetry::{
    BallLaunch, BoundedLatestSlot, CarTelemetry, ControlPolicy, EvalSuite, GRAVITY_RANGE,
    InspectorCameraMode, JobKind, JobOptionKind, MotorProfileMode, PlantedTrap, SimEventEntry,
    SimEventKind, TeamFormat, UiIntent, UiIntentQueue, UiSnapshot,
};
use crate::tokens::{MonoTheme, TOP_BAR_H, VIEWPORT_H, VIEWPORT_W, lc};
use crate::view::view_for;
use rune::{Color, Cx, Env, Key, KeyEvent, Mods, Runtime};
use std::path::PathBuf;
use std::sync::Arc;
use thrive_render::HeadlessRenderer;

const ALL_NAMED_SCENES: [&str; 8] = [
    "dark",
    "light",
    "empty",
    "training",
    "veto",
    "dusk",
    "workspace",
    "minimized",
];

/// The 8 golden scenes plus the unified-UI scenes (workspace 4 "ml", 5 "research").
const ALL_SCENES_INCLUDING_ML: [&str; 10] = [
    "dark",
    "light",
    "empty",
    "training",
    "veto",
    "dusk",
    "workspace",
    "minimized",
    "ml",
    "research",
];

fn runtime(state: ThriveUiState) -> Runtime<ThriveUiState> {
    let mut rt = Runtime::new(
        state,
        |s, _cx: &mut Cx<ThriveUiState>| view_for(s),
        (VIEWPORT_W, VIEWPORT_H),
        Env::new(true, 1.0),
    );
    rt.on_key = Some(|s, ev, _tx| s.handle_key_event(ev));
    rt.frame(0.0);
    rt.frame(0.016);
    rt
}

fn settle(rt: &mut Runtime<ThriveUiState>) {
    thread_local! {
        static CLOCK: std::cell::Cell<f64> = const { std::cell::Cell::new(1.0) };
    }
    for _ in 0..20 {
        let now = CLOCK.with(|c| {
            c.set(c.get() + 1.0 / 60.0);
            c.get()
        });
        rt.frame(now);
    }
}

fn press(rt: &mut Runtime<ThriveUiState>, key: &str) {
    let (x, y) = rt
        .find(key)
        .unwrap_or_else(|| panic!("expected interactive element key `{key}`"));
    rt.pointer_move(x, y);
    rt.pointer_down(x, y);
    rt.pointer_up(x, y);
    settle(rt);
}

fn assert_zero_chroma_color(c: Color, context: &str) {
    assert!(
        (c.r - c.g).abs() < 1e-4 && (c.g - c.b).abs() < 1e-4,
        "chromatic RGB color in {context}: {c:?}"
    );
    let lab = c.to_oklab();
    assert!(
        lab[1].abs() < 1e-4 && lab[2].abs() < 1e-4,
        "non-zero OKLab chroma in {context}: lab={lab:?} rgba={c:?}"
    );
}

#[test]
fn monochrome_oklab_tokens_and_all_8_scenes_are_strictly_zero_chroma() {
    for dark in [true, false] {
        let theme = MonoTheme::for_appearance(dark);
        for (idx, c) in theme.all_colors().into_iter().enumerate() {
            assert_zero_chroma_color(c, &format!("theme dark={dark} token[{idx}]"));
        }
    }

    for scene_name in ALL_SCENES_INCLUDING_ML {
        for force_dark in [true, false] {
            let mut st = ThriveUiState::named_scene(scene_name);
            st.dark = force_dark;
            let rt = runtime(st);
            let elements = rt.elements();
            assert!(
                !elements.is_empty(),
                "scene `{scene_name}` dark={force_dark} rendered zero elements"
            );
            for e in &elements {
                assert_zero_chroma_color(
                    e.fill,
                    &format!("scene={scene_name} dark={force_dark} key={:?} fill", e.key),
                );
                if let Some(bc) = e.border_color {
                    assert_zero_chroma_color(
                        bc,
                        &format!(
                            "scene={scene_name} dark={force_dark} key={:?} border_color",
                            e.key
                        ),
                    );
                }
                if let Some(tc) = e.text_color {
                    assert_zero_chroma_color(
                        tc,
                        &format!(
                            "scene={scene_name} dark={force_dark} key={:?} text_color",
                            e.key
                        ),
                    );
                }
            }
        }
    }
}

#[test]
fn lowercase_everywhere_and_zero_middle_dots_across_all_8_scenes() {
    assert_eq!(lc("THRIVE · RL-P1 · Status"), "thrive   rl-p1   status");

    for scene_name in ALL_SCENES_INCLUDING_ML {
        let rt = runtime(ThriveUiState::named_scene(scene_name));
        for e in rt.elements() {
            for s in [e.text.as_deref(), e.label.as_deref()]
                .into_iter()
                .flatten()
            {
                assert!(
                    !s.chars().any(|ch| ch.is_uppercase()),
                    "uppercase char found in scene={scene_name} key={:?}: {s:?}",
                    e.key
                );
                assert!(
                    !s.contains('·'),
                    "middle-dot separator found in scene={scene_name} key={:?}: {s:?}",
                    e.key
                );
            }
        }
    }
}

#[test]
fn zero_panel_meta_zero_double_titles_and_zero_status_footer() {
    // Workspace 1 (arena, choice, population, mind), 2 (league, system), 3 (sandbox,
    // events, view), 4 "ml" (train, eval), 5 "research" (research).
    for ws in [0usize, 1usize, 2usize, 3usize, 4usize] {
        let mut st = ThriveUiState::named_scene("training");
        st.switch_workspace(ws);
        let rt = runtime(st);

        // Zero bottom status footer when no panel is minimized.
        assert!(
            rt.find("dock-bar").is_none(),
            "dock-bar must be completely absent on workspace {ws} when nothing is minimized"
        );

        let elements = rt.elements();
        let expected_panels: &[PanelKind] = match ws {
            0 => &[
                PanelKind::Arena,
                PanelKind::Choice,
                PanelKind::Population,
                PanelKind::Mind,
            ],
            1 => &[PanelKind::League, PanelKind::System],
            2 => &[PanelKind::Sandbox, PanelKind::Events, PanelKind::View],
            3 => &[PanelKind::Train, PanelKind::Eval],
            _ => &[PanelKind::Research],
        };

        for &kind in expected_panels {
            let header_key = format!("drag-{}", kind.title());
            let (header_idx, _) = elements
                .iter()
                .enumerate()
                .find(|(_, e)| e.key.as_deref() == Some(header_key.as_str()))
                .unwrap_or_else(|| panic!("missing header `{header_key}`"));

            // Header must have strictly 2 direct children: title + diminish button (`–`).
            let direct_children: Vec<_> = elements
                .iter()
                .filter(|e| e.parent == Some(header_idx))
                .collect();
            assert_eq!(
                direct_children.len(),
                2,
                "panel header `{header_key}` must contain strictly 2 children (title + diminish button), got {:?}",
                direct_children
                    .iter()
                    .map(|c| (&c.key, &c.text))
                    .collect::<Vec<_>>()
            );
            assert_eq!(
                direct_children[0].text.as_deref(),
                Some(kind.title()),
                "header `{header_key}` first child must be exact lowercase title `{}`",
                kind.title()
            );
            assert_eq!(
                direct_children[1].key.as_deref(),
                Some(format!("min-{}", kind.title()).as_str()),
                "header `{header_key}` second child must be diminish button"
            );

            // Verify zero double titles inside the panel body (`scroll-<title>`).
            let scroll_key = format!("scroll-{}", kind.title());
            let scroll_idx = elements
                .iter()
                .position(|e| e.key.as_deref() == Some(scroll_key.as_str()))
                .unwrap_or_else(|| panic!("missing scroll body `{scroll_key}`"));

            for (idx, elem) in elements.iter().enumerate() {
                if idx == scroll_idx {
                    continue;
                }
                // Walk ancestry to see if `elem` is inside `scroll_idx`.
                let mut cur = elem.parent;
                let mut inside_body = false;
                while let Some(p) = cur {
                    if p == scroll_idx {
                        inside_body = true;
                        break;
                    }
                    cur = elements[p].parent;
                }
                if inside_body
                    && let Some(ref txt) = elem.text
                {
                    assert_ne!(
                        txt.trim(),
                        kind.title(),
                        "double title `{}` detected inside body of panel `{}` (key={:?})",
                        txt,
                        kind.title(),
                        elem.key
                    );
                }
            }
        }
    }
}

#[test]
fn zero_pairwise_overlap_on_workspace_1_and_workspace_2_with_open_center_viewport() {
    for (ws, expected) in [
        (
            0usize,
            vec![
                PanelKind::Arena,
                PanelKind::Choice,
                PanelKind::Population,
                PanelKind::Mind,
            ],
        ),
        (1usize, vec![PanelKind::League, PanelKind::System]),
        (
            2usize,
            vec![PanelKind::Sandbox, PanelKind::Events, PanelKind::View],
        ),
        (3usize, vec![PanelKind::Train, PanelKind::Eval]),
        (4usize, vec![PanelKind::Research]),
    ] {
        let mut st = ThriveUiState::named_scene("training");
        st.switch_workspace(ws);
        let rt = runtime(st);
        let elements = rt.elements();

        let top_bar = elements
            .iter()
            .find(|e| e.key.as_deref() == Some("top-bar"))
            .expect("top-bar present");
        assert!(top_bar.rect[1].abs() < 1.0);
        assert!((top_bar.rect[3] - TOP_BAR_H).abs() < 1.0);

        let mut rects = Vec::new();
        for kind in expected {
            let e = elements
                .iter()
                .find(|e| e.key.as_deref() == Some(kind.key_id()))
                .unwrap_or_else(|| panic!("missing {} on workspace {ws}", kind.key_id()));
            assert!(
                e.rect[0] >= 0.0
                    && e.rect[1] >= TOP_BAR_H
                    && e.rect[0] + e.rect[2] <= VIEWPORT_W + 0.5
                    && e.rect[1] + e.rect[3] <= VIEWPORT_H + 0.5,
                "{:?} out of bounds on workspace {ws}: {:?}",
                kind,
                e.rect
            );
            rects.push((kind, e.rect));
        }

        for i in 0..rects.len() {
            for j in (i + 1)..rects.len() {
                let (ka, a) = rects[i];
                let (kb, b) = rects[j];
                let overlap_x = a[0] < b[0] + b[2] && a[0] + a[2] > b[0];
                let overlap_y = a[1] < b[1] + b[3] && a[1] + a[3] > b[1];
                assert!(
                    !(overlap_x && overlap_y),
                    "panels {ka:?} ({a:?}) and {kb:?} ({b:?}) overlap on workspace {ws}"
                );
            }
        }

        if ws == 0 {
            // Confirm Workspace 1 flanks an open center viewport for the 3D stadium.
            let left_edge = rects
                .iter()
                .filter(|(k, _)| matches!(k, PanelKind::Arena | PanelKind::Choice))
                .map(|(_, r)| r[0] + r[2])
                .fold(0.0_f32, f32::max);
            let right_edge = rects
                .iter()
                .filter(|(k, _)| matches!(k, PanelKind::Population | PanelKind::Mind))
                .map(|(_, r)| r[0])
                .fold(VIEWPORT_W, f32::min);
            assert!(
                right_edge - left_edge >= 500.0,
                "center 3d stadium opening too narrow: left={left_edge}, right={right_edge}"
            );
        }
    }
}

#[test]
fn mouse_drag_clamping_escape_rollback_z_order_and_dock_minimize_restore() {
    let mut rt = runtime(ThriveUiState::named_scene("training"));

    // 1. Focus z-order bumping by clicking Arena header then Mind panel
    let initial_z_mind = rt.state.panel(PanelKind::Mind).z_order;
    rt.state.focus_panel(PanelKind::Arena);
    assert_eq!(rt.state.focused_panel, PanelKind::Arena);
    assert!(rt.state.panel(PanelKind::Arena).z_order > initial_z_mind);

    // 2. Smooth mouse drag on `choice` panel header
    let orig_x = rt.state.panel(PanelKind::Choice).x;
    let orig_y = rt.state.panel(PanelKind::Choice).y;
    let (hx, hy) = rt.find("drag-choice").expect("drag-choice handle");
    rt.pointer_move(hx, hy);
    rt.pointer_down(hx, hy);
    rt.pointer_move(hx + 64.0, hy - 32.0);
    rt.pointer_up(hx + 64.0, hy - 32.0);
    settle(&mut rt);

    let moved = rt.state.panel(PanelKind::Choice);
    assert!(
        (moved.x - (orig_x + 64.0)).abs() < 2.0 && (moved.y - (orig_y - 32.0)).abs() < 2.0,
        "expected drag delta (+64, -32), got ({orig_x}, {orig_y}) -> ({}, {})",
        moved.x,
        moved.y
    );
    assert_eq!(rt.state.focused_panel, PanelKind::Choice);

    // 3. Viewport clamping when dragging past window edges
    let (hx2, hy2) = rt.find("drag-choice").expect("drag-choice handle");
    rt.pointer_move(hx2, hy2);
    rt.pointer_down(hx2, hy2);
    rt.pointer_move(hx2 - 2000.0, hy2 - 2000.0);
    rt.pointer_up(hx2 - 2000.0, hy2 - 2000.0);
    settle(&mut rt);

    let clamped = rt.state.panel(PanelKind::Choice);
    assert!(
        (clamped.x - 8.0).abs() < 1.0 && (clamped.y - (TOP_BAR_H + 4.0)).abs() < 1.0,
        "panel must clamp to top-left safe bounds, got ({}, {})",
        clamped.x,
        clamped.y
    );

    // 4. Escape drag rollback restores exact pre-drag origin
    let pre_esc_x = rt.state.panel(PanelKind::Population).x;
    let pre_esc_y = rt.state.panel(PanelKind::Population).y;
    let (px, py) = rt.find("drag-population").expect("drag-population handle");
    rt.pointer_move(px, py);
    rt.pointer_down(px, py);
    rt.pointer_move(px - 140.0, py + 90.0);
    rt.frame(2.0);
    assert!(
        (rt.state.panel(PanelKind::Population).x - pre_esc_x).abs() > 20.0,
        "panel should have moved before Escape cancel"
    );
    rt.key(KeyEvent {
        key: Key::Escape,
        mods: Mods::default(),
    });
    rt.pointer_up(px - 140.0, py + 90.0);
    settle(&mut rt);

    let rolled = rt.state.panel(PanelKind::Population);
    assert!(
        (rolled.x - pre_esc_x).abs() < 1.0 && (rolled.y - pre_esc_y).abs() < 1.0,
        "Escape during drag must roll back to ({pre_esc_x}, {pre_esc_y}), got ({}, {})",
        rolled.x,
        rolled.y
    );

    // 5. Minimize via header `–` -> panel vanishes, `dock-bar` appears; restore removes `dock-bar`.
    // (`Choice` is currently topmost at top-left after step 3, and `Mind` is unobstructed at right-bottom.)
    assert!(rt.find("dock-bar").is_none());
    press(&mut rt, "min-choice");
    assert!(rt.state.panel(PanelKind::Choice).minimized);
    assert!(rt.find("panel-choice").is_none());
    assert!(rt.find("dock-bar").is_some());
    assert!(rt.find("dock-choice").is_some());

    // Now `Arena` underneath is completely unobstructed too! Minimize it as well.
    press(&mut rt, "min-arena");
    assert!(rt.state.panel(PanelKind::Arena).minimized);
    assert!(rt.find("dock-arena").is_some());

    // Restore both via the top-bar dock pills -> `dock-bar` disappears completely.
    press(&mut rt, "dock-choice");
    assert!(!rt.state.panel(PanelKind::Choice).minimized);
    assert!(rt.find("panel-choice").is_some());
    assert!(rt.find("dock-bar").is_some());

    press(&mut rt, "dock-arena");
    assert!(!rt.state.panel(PanelKind::Arena).minimized);
    assert!(rt.find("panel-arena").is_some());
    assert!(rt.find("dock-bar").is_none());
}

#[test]
fn super_alt_arrow_and_fallback_create_workspace_3_and_carry_focused_panel() {
    let tel = Arc::new(BoundedLatestSlot::with_initial(UiSnapshot::training()));
    let intents = Arc::new(UiIntentQueue::default());
    let mut rt = build_desktop_app(tel, intents, false)
        .headless_runtime((VIEWPORT_W, VIEWPORT_H), Env::new(true, 1.0));
    rt.frame(0.0);

    // Default has Workspaces [1, 2, 3, 4, 5] (live / analytics / sandbox / ml / research).
    // Switch to Workspace 2 (idx 1) and focus `system`.
    rt.state.ui.switch_workspace(1);
    rt.state.ui.focus_panel(PanelKind::System);
    rt.frame(0.016);
    assert_eq!(rt.state.ui.workspaces, vec![1, 2, 3, 4, 5]);
    assert_eq!(rt.state.ui.active_workspace, 1);

    // Super + Alt + Right carries focused `system` panel into Workspace 3.
    rt.key(KeyEvent {
        key: Key::Right,
        mods: Mods {
            logo: true,
            alt: true,
            ..Mods::default()
        },
    });
    rt.frame(0.032);
    assert_eq!(rt.state.ui.workspaces, vec![1, 2, 3, 4, 5]);
    assert_eq!(rt.state.ui.active_workspace, 2);
    assert_eq!(rt.state.ui.panel(PanelKind::System).workspace, 2);
    assert_eq!(rt.state.ui.panel(PanelKind::League).workspace, 1);
    assert!(rt.find("panel-system").is_some());
    assert!(rt.find("panel-league").is_none());
    assert!(rt.find("ws-2").is_some());

    // Super + Alt + Left carries `system` cleanly back to Workspace 2!
    rt.key(KeyEvent {
        key: Key::Left,
        mods: Mods {
            logo: true,
            alt: true,
            ..Mods::default()
        },
    });
    rt.frame(0.048);
    assert_eq!(rt.state.ui.active_workspace, 1);
    assert_eq!(rt.state.ui.panel(PanelKind::System).workspace, 1);
    assert!(rt.find("panel-system").is_some());
    assert!(rt.find("panel-league").is_some());

    // Fallback Ctrl + Alt + Shift + Right carries `system` back into Workspace 3!
    rt.key(KeyEvent {
        key: Key::Right,
        mods: Mods {
            ctrl: true,
            alt: true,
            shift: true,
            ..Mods::default()
        },
    });
    rt.frame(0.064);
    assert_eq!(rt.state.ui.active_workspace, 2);
    assert_eq!(rt.state.ui.panel(PanelKind::System).workspace, 2);

    // From the last default workspace (5, research), Super + Alt + Right creates Workspace 6.
    rt.state.ui.switch_workspace(4);
    rt.state.ui.focus_panel(PanelKind::Research);
    rt.frame(0.080);
    rt.key(KeyEvent {
        key: Key::Right,
        mods: Mods {
            logo: true,
            alt: true,
            ..Mods::default()
        },
    });
    rt.frame(0.096);
    assert_eq!(rt.state.ui.workspaces, vec![1, 2, 3, 4, 5, 6]);
    assert_eq!(rt.state.ui.panel(PanelKind::Research).workspace, 5);
}

#[test]
fn top_bar_and_panel_controls_emit_intents_and_mutate_state() {
    let mut rt = runtime(ThriveUiState::named_scene("training"));

    press(&mut rt, "btn-train");
    press(&mut rt, "btn-dusk");
    press(&mut rt, "btn-motor");
    press(&mut rt, "btn-3d-mode");
    press(&mut rt, "btn-theme");
    // Live controls (camera, overlays) sit above the fold of the default arena panel.
    press(&mut rt, "cam-car");
    press(&mut rt, "ov-fov");
    // The arena-slot section is below the fold: scroll the arena body to reach it.
    let (bx, by) = rt.find("scroll-arena").expect("arena body");
    rt.wheel_xy(bx, by, 0.0, -400.0);
    settle(&mut rt);
    press(&mut rt, "arena-next");
    press(&mut rt, "fmt-1v1");
    press(&mut rt, "trap-rl-p1");

    assert!(!rt.state.training_active);
    assert!(rt.state.dusk_active);
    assert_eq!(rt.state.motor_profile, MotorProfileMode::Machine);
    assert!(!rt.state.monochrome_3d);
    assert!(!rt.state.dark);
    assert_eq!(rt.state.snapshot.arena.arena_idx, 1);
    assert_eq!(rt.state.snapshot.arena.team_format, TeamFormat::OneVOne);
    assert_eq!(
        rt.state.snapshot.arena.camera_mode,
        InspectorCameraMode::CarCam
    );
    assert!(!rt.state.snapshot.arena.show_fov_cone);
    assert_eq!(rt.state.snapshot.choice.active_trap, PlantedTrap::RlP1);

    // Switch to Workspace 2 and test RLBot v5 bridge + SHA-256 verify button
    press(&mut rt, "ws-1");
    assert_eq!(rt.state.active_workspace, 1);
    press(&mut rt, "btn-rlbot-bridge");
    press(&mut rt, "btn-ckpt-verify");
    // Only the host may report a live bridge or a verified checkpoint: no optimistic fake.
    assert!(!rt.state.snapshot.league.rlbot_v5_connected);

    let intents = rt.state.drain_intents();
    // Unified UI: btn-train toggles the job runner (StartJob/StopJob), btn-dusk runs
    // a real consolidation job (RunDusk) — both LIVE instead of the old no-ops.
    assert!(intents.contains(&UiIntent::StopJob));
    assert!(intents.contains(&UiIntent::RunDusk));
    assert!(intents.contains(&UiIntent::SetMotorProfile(MotorProfileMode::Machine)));
    assert!(intents.contains(&UiIntent::SetMonochrome3d(false)));
    assert!(intents.contains(&UiIntent::SelectArena(1)));
    assert!(intents.contains(&UiIntent::SetTeamFormat(TeamFormat::OneVOne)));
    assert!(intents.contains(&UiIntent::SetCameraMode(InspectorCameraMode::CarCam)));
    assert!(intents.contains(&UiIntent::SelectPlantedTrap(PlantedTrap::RlP1)));
    assert!(intents.contains(&UiIntent::SetRlBotBridge(true)));
    assert!(intents.contains(&UiIntent::SaveAndVerifyCheckpoint));
}

#[test]
fn bounded_latest_slot_and_intent_queue_sync_cleanly_through_desktop_shell() {
    let slot = Arc::new(BoundedLatestSlot::new());
    let queue = Arc::new(UiIntentQueue::new(16));

    assert!(slot.latest().is_none());
    let seq1 = slot.publish(UiSnapshot::empty());
    let seq2 = slot.publish(UiSnapshot::veto());
    assert!(seq2 > seq1);

    let mut shell = DesktopShell::new(Arc::clone(&slot), Arc::clone(&queue), false);
    assert!(shell.ui.snapshot.choice.veto_active);

    // Publish dusk snapshot and verify shell ingests it non-blockingly on poll_step
    slot.publish(UiSnapshot::dusk());
    shell.ui.toggle_training();
    assert!(shell.poll_step());
    assert!(shell.ui.snapshot.mind.dusk_active);
    let drained = queue.drain();
    assert_eq!(drained, vec![UiIntent::StopJob]);
}

#[test]
fn headless_monochrome_3d_stadium_snapshots_render_pngs_with_zero_chroma_pixels() {
    let out_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .join("results/ui_snapshots");
    std::fs::create_dir_all(&out_dir).expect("create results/ui_snapshots directory");

    let mut renderer = HeadlessRenderer::new(640, 360)
        .expect("headless wgpu renderer initializes cleanly for snapshot export");
    let mut rgba = Vec::new();

    for scene_name in ALL_NAMED_SCENES {
        let mut ui = ThriveUiState::named_scene(scene_name);
        ui.snapshot.arena.scene.monochrome_mode = true;
        let path = out_dir.join(format!("{scene_name}.png"));
        save_headless_3d_snapshot(&mut renderer, &ui.snapshot.arena.scene, &path, &mut rgba)
            .unwrap_or_else(|e| panic!("failed to write {}: {e:#}", path.display()));

        // Decode written PNG from disk and verify strictly zero-chroma pixel integrity!
        let file = std::fs::File::open(&path).expect("reopen written snapshot png");
        let decoder = png::Decoder::new(std::io::BufReader::new(file));
        let mut reader = decoder.read_info().expect("valid png header");
        let mut decoded = vec![0u8; reader.output_buffer_size().expect("png output buffer size")];
        let info = reader.next_frame(&mut decoded).expect("decode png frame");
        assert_eq!((info.width, info.height), (640, 360));

        let mut min_luma = 255u8;
        let mut max_luma = 0u8;
        for px in decoded[..info.buffer_size()].chunks_exact(4) {
            let (r, g, b, a) = (px[0], px[1], px[2], px[3]);
            assert_eq!(a, 255, "opaque alpha expected in {scene_name}.png");
            assert!(
                (r as i32 - g as i32).abs() <= 1 && (g as i32 - b as i32).abs() <= 1,
                "chromatic pixel in {scene_name}.png: rgba=({r}, {g}, {b}, {a})"
            );
            min_luma = min_luma.min(r);
            max_luma = max_luma.max(r);
        }
        assert!(
            max_luma.saturating_sub(min_luma) >= 20,
            "snapshot {scene_name}.png should contain visible 3D stadium contrast ({min_luma}..={max_luma})"
        );
    }
    println!(
        "exported and verified {} zero-chroma monochrome 3D snapshot PNGs in {}",
        ALL_NAMED_SCENES.len(),
        out_dir.display()
    );
}


// ---------------------------------------------------------------- sandbox / events / view

/// Training snapshot plus a live sandbox readout (4 cars, mixed-case events).
fn live_snapshot() -> UiSnapshot {
    let mut snap = UiSnapshot::training();
    let sb = &mut snap.sandbox;
    sb.live = true;
    sb.sim_time = 12.5;
    sb.ball_speed = 1430.0;
    sb.ball_height = 320.0;
    sb.goals = 2;
    sb.cars = ["b1", "b2", "o1", "o2"]
        .iter()
        .enumerate()
        .map(|(i, l)| CarTelemetry {
            id: i as u32 + 1,
            blue: i < 2,
            label: (*l).into(),
            speed: 400.0 * i as f32,
            boost: 33.0,
            supersonic: i == 3,
            on_ground: i != 1,
            demolished: false,
            touches: i as u32,
        })
        .collect();
    let kinds = SimEventKind::ALL;
    sb.events = (0..20)
        .map(|i| SimEventEntry {
            seq: i,
            time: i as f32 * 0.5,
            kind: kinds[i as usize % kinds.len()],
            text: format!("Event Number {i} With CAPS"),
        })
        .collect();
    sb.total_events = 20;
    snap
}

fn live_state_on_ws3() -> ThriveUiState {
    let mut st = ThriveUiState::from_snapshot(live_snapshot());
    st.switch_workspace(2);
    st
}

fn rect_of(rt: &Runtime<ThriveUiState>, key: &str) -> [f32; 4] {
    rt.elements()
        .iter()
        .find(|e| e.key.as_deref() == Some(key))
        .unwrap_or_else(|| panic!("missing element `{key}`"))
        .rect
}

#[test]
fn workspace_3_panels_are_zero_chroma_and_lowercase_in_both_themes() {
    for dark in [true, false] {
        let mut st = live_state_on_ws3();
        st.dark = dark;
        st.status_note = "Saved Capture To /Tmp/X.PNG".into();
        let rt = runtime(st);
        for key in ["panel-sandbox", "panel-events", "panel-view", "slider-gravity", "slider-fov"] {
            assert!(rt.find(key).is_some(), "missing `{key}` on workspace 3");
        }
        for e in rt.elements() {
            assert_zero_chroma_color(e.fill, &format!("ws3 key={:?} fill", e.key));
            if let Some(c) = e.border_color {
                assert_zero_chroma_color(c, &format!("ws3 key={:?} border", e.key));
            }
            if let Some(c) = e.text_color {
                assert_zero_chroma_color(c, &format!("ws3 key={:?} text", e.key));
            }
            for txt in [e.text.as_deref(), e.label.as_deref()].into_iter().flatten() {
                assert!(
                    !txt.chars().any(char::is_uppercase) && !txt.contains('·'),
                    "ws3 text not sober (key={:?}): {txt:?}",
                    e.key
                );
            }
        }
    }
}

#[test]
fn sandbox_panel_controls_emit_host_intents() {
    let mut rt = runtime(live_state_on_ws3());
    for key in [
        "sb-play",
        "sb-step",
        "sb-kickoff",
        "sb-reset-match",
        "policy-idle",
        "grav-moon",
        "sb-boost",
        "launch-popup",
        "launch-random",
        "car-row-2",
        "policy-brain", // disabled: no checkpoint
    ] {
        press(&mut rt, key);
    }
    assert_eq!(rt.state.follow_car, 2);
    assert_eq!(rt.state.snapshot.sandbox.policy, ControlPolicy::Idle);
    assert!(rt.state.snapshot.sandbox.unlimited_boost);
    let intents = rt.state.drain_intents();
    for want in [
        UiIntent::SetSimPaused(true),
        UiIntent::StepSim,
        UiIntent::ResetKickoff,
        UiIntent::ResetMatch,
        UiIntent::SetControlPolicy(ControlPolicy::Idle),
        UiIntent::SetUnlimitedBoost(true),
        UiIntent::LaunchBall(BallLaunch::PopUp),
        UiIntent::LaunchBall(BallLaunch::Random),
    ] {
        assert!(intents.contains(&want), "missing {want:?} in {intents:?}");
    }
    assert!(intents.iter().any(|i| matches!(i, UiIntent::SetGravity(g) if (*g + 108.0).abs() < 1e-3)));
    assert!(
        !intents.contains(&UiIntent::SetControlPolicy(ControlPolicy::Brain)),
        "brain must stay disabled without a checkpoint"
    );
}

#[test]
fn slider_drag_sets_value_across_its_track_and_wheel_nudges() {
    let mut rt = runtime(live_state_on_ws3());
    let r = rect_of(&rt, "slider-gravity");
    let y = r[1] + r[3] * 0.5;
    // Press at the far left = minimum, drag to the far right = maximum.
    rt.pointer_move(r[0] + 1.0, y);
    rt.pointer_down(r[0] + 1.0, y);
    rt.frame(3.0);
    let g_left = rt.state.snapshot.sandbox.gravity_z;
    assert!((g_left - GRAVITY_RANGE.0).abs() < 25.0, "left end should be ~min, got {g_left}");
    rt.pointer_move(r[0] + r[2] - 1.0, y);
    rt.pointer_up(r[0] + r[2] - 1.0, y);
    settle(&mut rt);
    let g_right = rt.state.snapshot.sandbox.gravity_z;
    assert!((g_right - GRAVITY_RANGE.1).abs() < 25.0, "right end should be ~max, got {g_right}");
    let intents = rt.state.drain_intents();
    assert!(intents.iter().all(|i| matches!(i, UiIntent::SetGravity(_))));
    assert!(intents.len() >= 2);

    // Wheel over the slider nudges by one step and never leaves the range.
    let before = rt.state.snapshot.sandbox.gravity_z;
    rt.wheel_xy(r[0] + r[2] * 0.5, y, 0.0, 40.0);
    settle(&mut rt);
    let after = rt.state.snapshot.sandbox.gravity_z;
    assert!((after - before).abs() <= 10.0 + 1e-3 && after <= GRAVITY_RANGE.1);

    // FOV slider is UI-local: changes the scene camera, emits nothing.
    let r = rect_of(&rt, "slider-fov");
    rt.pointer_move(r[0] + 1.0, r[1] + r[3] * 0.5);
    rt.pointer_down(r[0] + 1.0, r[1] + r[3] * 0.5);
    rt.pointer_up(r[0] + 1.0, r[1] + r[3] * 0.5);
    settle(&mut rt);
    assert!((rt.state.camera_fov - CAMERA_FOV_RANGE.0).abs() < 2.0);
    assert!((rt.state.snapshot.arena.scene.camera.fov_deg - rt.state.camera_fov).abs() < 1e-3);
}

#[test]
fn resize_grip_resizes_clamps_and_escape_rolls_back() {
    let mut rt = runtime(live_state_on_ws3());
    let (w0, h0) = {
        let p = rt.state.panel(PanelKind::Events);
        (p.w, p.h)
    };
    let (gx, gy) = rt.find("resize-events").expect("resize grip");
    rt.pointer_move(gx, gy);
    rt.pointer_down(gx, gy);
    rt.pointer_move(gx - 40.0, gy + 30.0);
    rt.pointer_up(gx - 40.0, gy + 30.0);
    settle(&mut rt);
    let p = rt.state.panel(PanelKind::Events);
    assert!((p.w - (w0 - 40.0)).abs() < 2.0 && (p.h - (h0 + 30.0)).abs() < 2.0, "got {}x{}", p.w, p.h);

    // Shrinking far below the minimum clamps.
    let (gx, gy) = rt.find("resize-events").unwrap();
    rt.pointer_move(gx, gy);
    rt.pointer_down(gx, gy);
    rt.pointer_move(gx - 2000.0, gy - 2000.0);
    rt.pointer_up(gx - 2000.0, gy - 2000.0);
    settle(&mut rt);
    let p = rt.state.panel(PanelKind::Events);
    assert!((p.w - PANEL_MIN_W).abs() < 1.0 && (p.h - PANEL_MIN_H).abs() < 1.0);

    // Escape mid-resize restores the size from before the gesture.
    let (w1, h1) = (p.w, p.h);
    let (gx, gy) = rt.find("resize-events").unwrap();
    rt.pointer_move(gx, gy);
    rt.pointer_down(gx, gy);
    rt.pointer_move(gx + 120.0, gy + 80.0);
    rt.frame(5.0);
    assert!(rt.state.panel(PanelKind::Events).w > w1 + 50.0);
    rt.key(KeyEvent {
        key: Key::Escape,
        mods: Mods::default(),
    });
    rt.pointer_up(gx + 120.0, gy + 80.0);
    settle(&mut rt);
    let p = rt.state.panel(PanelKind::Events);
    assert!((p.w - w1).abs() < 1.0 && (p.h - h1).abs() < 1.0);
    assert!(p.resize_origin.is_none());
}

#[test]
fn maximize_toggle_restores_the_exact_rect() {
    let mut st = live_state_on_ws3();
    let before = {
        let p = st.panel(PanelKind::Sandbox);
        (p.x, p.y, p.w, p.h)
    };
    st.toggle_maximize(PanelKind::Sandbox);
    let p = st.panel(PanelKind::Sandbox);
    assert!(p.w > before.2 + 200.0 && p.h > before.3);
    assert!(p.x >= 0.0 && p.y >= TOP_BAR_H && p.x + p.w <= VIEWPORT_W && p.y + p.h <= VIEWPORT_H);
    st.toggle_maximize(PanelKind::Sandbox);
    let p = st.panel(PanelKind::Sandbox);
    assert_eq!((p.x, p.y, p.w, p.h), before);
}

#[test]
fn viewport_drag_orbits_and_wheel_zooms_the_camera() {
    let mut rt = runtime(live_state_on_ws3());
    // Workspace 3 keeps the center open: the viewport receives the gesture.
    let (cx, cy) = (VIEWPORT_W * 0.5, VIEWPORT_H * 0.5);
    let yaw0 = rt.state.orbit_yaw;
    rt.pointer_move(cx, cy);
    rt.pointer_down(cx, cy);
    rt.pointer_move(cx + 120.0, cy + 40.0);
    rt.pointer_up(cx + 120.0, cy + 40.0);
    settle(&mut rt);
    assert_eq!(rt.state.snapshot.arena.camera_mode, InspectorCameraMode::Orbit);
    assert!((rt.state.orbit_yaw - yaw0).abs() > 0.1, "drag must orbit");
    assert!(rt.state.orbit_drag_origin.is_none());

    let d0 = rt.state.orbit_dist;
    rt.wheel_xy(cx, cy, 0.0, 120.0);
    settle(&mut rt);
    let d1 = rt.state.orbit_dist;
    assert!((d1 - d0).abs() > 10.0, "wheel must zoom ({d0} -> {d1})");
    rt.wheel_xy(cx, cy, 0.0, -120.0);
    settle(&mut rt);
    assert!((rt.state.orbit_dist - d0).abs() < 1.0, "opposite wheel must undo the zoom");

    // The orbit eye sits orbit_dist away from its target.
    let cam = &rt.state.snapshot.arena.scene.camera;
    let dist = (cam.eye - cam.target).length();
    assert!((dist - rt.state.orbit_dist).abs() < 1.0, "eye distance {dist} vs {}", rt.state.orbit_dist);
    for _ in 0..200 {
        rt.state.zoom_camera(500.0);
    }
    assert!(rt.state.orbit_dist <= ORBIT_DIST_RANGE.1);
}

#[test]
fn keyboard_shortcuts_drive_sandbox_camera_and_workspaces() {
    let mut st = ThriveUiState::from_snapshot(live_snapshot());
    let k = |t: &str| KeyEvent {
        key: Key::Text(t.into()),
        mods: Mods::default(),
    };
    assert!(st.handle_key_event(&k(" ")));
    assert!(st.snapshot.sandbox.paused);
    assert!(st.handle_key_event(&k(".")));
    assert!(st.handle_key_event(&k("r")));
    assert!(st.handle_key_event(&KeyEvent {
        key: Key::Text("R".into()),
        mods: Mods {
            shift: true,
            ..Mods::default()
        },
    }));
    let speed0 = st.snapshot.arena.playback_speed;
    assert!(st.handle_key_event(&k("]")));
    assert!(st.snapshot.arena.playback_speed > speed0);
    let cam0 = st.snapshot.arena.camera_mode;
    assert!(st.handle_key_event(&k("c")));
    assert_ne!(st.snapshot.arena.camera_mode, cam0);
    assert!(st.handle_key_event(&k("f")));
    assert_eq!(st.follow_car, 1);
    assert!(st.handle_key_event(&KeyEvent {
        key: Key::Command('3'),
        mods: Mods {
            ctrl: true,
            ..Mods::default()
        },
    }));
    assert_eq!(st.active_workspace, 2);
    assert!(!st.handle_key_event(&k("z")), "unbound keys are not swallowed");
    let intents = st.drain_intents();
    assert_eq!(
        &intents[..4],
        &[
            UiIntent::SetSimPaused(true),
            UiIntent::StepSim,
            UiIntent::ResetKickoff,
            UiIntent::ResetMatch
        ]
    );
    assert!(intents.iter().any(|i| matches!(i, UiIntent::SetPlaybackSpeed(_))));
}

#[test]
fn events_panel_filters_newest_first_and_clears() {
    let mut rt = runtime(live_state_on_ws3());
    // Newest first: seq 19 is listed above seq 18.
    let y19 = rect_of(&rt, "ev-19")[1];
    let y18 = rect_of(&rt, "ev-18")[1];
    assert!(y19 < y18);
    press(&mut rt, "ev-filter-hit");
    assert_eq!(rt.state.event_filter & SimEventKind::Hit.bit(), 0);
    for e in &rt.state.snapshot.sandbox.events {
        let shown = rt.find(&format!("ev-{}", e.seq)).is_some();
        assert_eq!(shown, e.kind != SimEventKind::Hit, "filter mismatch for {:?}", e.kind);
    }
    press(&mut rt, "ev-filter-hit");
    assert_eq!(rt.state.event_filter, EVENT_FILTER_ALL);
    press(&mut rt, "ev-clear");
    assert!(rt.state.drain_intents().contains(&UiIntent::ClearEvents));
}

#[test]
fn optimistic_values_survive_until_the_host_applies_the_intents() {
    let mut st = ThriveUiState::from_snapshot(live_snapshot());
    st.set_gravity(-100.0);
    st.set_playback_speed(2.0);
    st.intents_forwarded = 2;

    // Host has not applied them yet: its stale values must not snap the controls back.
    let mut stale = live_snapshot();
    stale.sandbox.intents_applied = 0;
    stale.sandbox.gravity_z = -650.0;
    st.apply_snapshot(stale);
    assert_eq!(st.snapshot.sandbox.gravity_z, -100.0);
    assert_eq!(st.snapshot.arena.playback_speed, 2.0);

    // Host caught up: its values win (even if it clamped differently).
    let mut fresh = live_snapshot();
    fresh.sandbox.intents_applied = 2;
    fresh.sandbox.gravity_z = -120.0;
    st.apply_snapshot(fresh);
    assert_eq!(st.snapshot.sandbox.gravity_z, -120.0);

    // UI-owned presentation state is never overwritten by the host.
    st.set_camera_mode(InspectorCameraMode::Orbit);
    st.toggle_toi_arc();
    let shown = st.snapshot.arena.show_toi_arc;
    st.apply_snapshot(live_snapshot());
    assert_eq!(st.snapshot.arena.camera_mode, InspectorCameraMode::Orbit);
    assert_eq!(st.snapshot.arena.show_toi_arc, shown);
}

#[test]
fn finalize_scene_follows_the_selected_car() {
    let mut st = ThriveUiState::from_snapshot(UiSnapshot::training());
    let n = st.snapshot.arena.scene.cars.len();
    assert!(n >= 2);
    st.set_follow_car(1);
    let car = st.snapshot.arena.scene.cars[1].pos;
    if st.snapshot.arena.show_fov_cone {
        let f = st.snapshot.arena.scene.fov_frustum.as_ref().expect("frustum");
        assert!((f.origin - car).length() < 120.0, "frustum must start at the followed car's eye");
    }
    if st.snapshot.arena.show_attention_rays {
        assert!(st.snapshot.arena.scene.attention_rays.iter().all(|r| (r.origin - car).length() < 60.0));
    }
    st.set_camera_mode(InspectorCameraMode::CarCam);
    let cam = &st.snapshot.arena.scene.camera;
    assert!((cam.eye - car).length() < 1500.0, "car cam must sit near the followed car");
    st.set_follow_car(99);
    assert!(st.follow_car < n);
}

#[test]
fn layout_roundtrips_through_disk_and_rejects_garbage() {
    let mut st = live_state_on_ws3();
    st.panel_mut(PanelKind::Events).x = 700.0;
    st.panel_mut(PanelKind::View).w = 400.0;
    st.toggle_minimize(PanelKind::Sandbox);
    st.set_camera_fov(90.0);
    st.toggle_event_filter(SimEventKind::Bounce);
    st.toggle_dark();
    let layout = st.layout();

    let dir = std::env::temp_dir().join(format!("thrive-ui-layout-{}", std::process::id()));
    let path = dir.join("ui_layout.json");
    save_layout(&path, &layout).unwrap();
    let loaded = load_layout(&path).expect("layout reads back");
    assert_eq!(loaded, layout);

    let mut fresh = ThriveUiState::from_snapshot(live_snapshot());
    fresh.apply_layout(&loaded);
    assert_eq!(fresh.layout(), layout);

    // Garbage: unreadable file is ignored, absurd values are clamped / skipped.
    std::fs::write(&path, b"{not json").unwrap();
    assert!(load_layout(&path).is_none());
    let mut bad: UiLayout = layout.clone();
    bad.camera_fov = f32::NAN;
    bad.orbit_dist = 1e9;
    bad.workspace_count = 999;
    bad.panels[0].x = f32::INFINITY;
    let mut st2 = ThriveUiState::from_snapshot(live_snapshot());
    let fov_before = st2.camera_fov;
    st2.apply_layout(&bad);
    assert_eq!(st2.camera_fov, fov_before);
    assert!(st2.orbit_dist <= ORBIT_DIST_RANGE.1);
    assert!(st2.workspaces.len() <= 9);
    assert!(st2.panels.iter().all(|p| p.x.is_finite()));
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn shell_coalesces_slider_intents_counts_forwards_and_handles_capture_locally() {
    assert_eq!(
        coalesce_intents(vec![
            UiIntent::SetGravity(-1.0),
            UiIntent::SetGravity(-2.0),
            UiIntent::StepSim,
            UiIntent::SetPlaybackSpeed(1.0),
            UiIntent::SetPlaybackSpeed(2.0),
            UiIntent::SetGravity(-3.0),
        ]),
        vec![
            UiIntent::SetGravity(-2.0),
            UiIntent::StepSim,
            UiIntent::SetPlaybackSpeed(2.0),
            UiIntent::SetGravity(-3.0),
        ]
    );

    let slot = Arc::new(BoundedLatestSlot::with_initial(live_snapshot()));
    let queue = Arc::new(UiIntentQueue::new(64));
    let mut shell = DesktopShell::new(Arc::clone(&slot), Arc::clone(&queue), false);
    for g in [-10.0, -20.0, -30.0] {
        shell.ui.set_gravity(g);
    }
    shell.ui.request_capture();
    shell.ui.step_sim();
    assert!(shell.poll_step());
    let forwarded = queue.drain();
    assert_eq!(
        forwarded,
        vec![UiIntent::SetGravity(-30.0), UiIntent::SetSimPaused(true), UiIntent::StepSim]
    );
    assert_eq!(shell.ui.intents_forwarded, 3, "count what the host will apply");
    assert!(
        shell.ui.status_note.contains("capture unavailable"),
        "capture is shell-local and reports why it failed: {:?}",
        shell.ui.status_note
    );
    assert!(shell.ui.host_lagging());

    // Host applies the three intents: no longer lagging.
    let mut snap = live_snapshot();
    snap.sandbox.intents_applied = 3;
    slot.publish(snap);
    shell.poll_step();
    assert!(!shell.ui.host_lagging());

    // UI-local scene edits (camera) request a redraw without any intent.
    shell.ui.set_camera_fov(50.0);
    assert!(shell.poll_step());
    assert!(!shell.ui.scene_dirty);
    assert!(queue.drain().is_empty());
}


// ---------------------------------------------------------------- unified ML / research panels

#[test]
fn workspace_4_and_5_panels_are_zero_chroma_and_lowercase_in_both_themes() {
    for dark in [true, false] {
        for ws in [3usize, 4usize] {
            let mut st = ThriveUiState::from_snapshot(live_snapshot());
            st.dark = dark;
            st.switch_workspace(ws);
            if ws == 4 {
                st.research_selected = "spec/06-sober-rune-ui.md".into();
                st.research_text = "# Sober UI\nZero CHROMA · zero chrome\n".into();
            }
            let rt = runtime(st);
            let keys: &[&str] = if ws == 3 {
                &["panel-train", "panel-eval", "btn-job-start", "btn-job-stop", "suite-bringup"]
            } else {
                &["panel-research", "research-file-0"]
            };
            for key in keys {
                assert!(rt.find(key).is_some(), "missing `{key}` on workspace {}", ws + 1);
            }
            for e in rt.elements() {
                assert_zero_chroma_color(e.fill, &format!("ws{} key={:?} fill", ws + 1, e.key));
                if let Some(c) = e.border_color {
                    assert_zero_chroma_color(c, &format!("ws{} key={:?} border", ws + 1, e.key));
                }
                if let Some(c) = e.text_color {
                    assert_zero_chroma_color(c, &format!("ws{} key={:?} text", ws + 1, e.key));
                }
                for txt in [e.text.as_deref(), e.label.as_deref()].into_iter().flatten() {
                    assert!(
                        !txt.chars().any(char::is_uppercase) && !txt.contains('·'),
                        "ws{} text not sober (key={:?}): {txt:?}",
                        ws + 1,
                        e.key
                    );
                }
            }
        }
    }
}

#[test]
fn train_panel_controls_emit_job_intents() {
    let mut st = ThriveUiState::from_snapshot(live_snapshot());
    st.switch_workspace(3);
    let mut rt = runtime(st);

    press(&mut rt, "job-gpu-train");
    assert_eq!(rt.state.selected_job, JobKind::GpuTrain);
    press(&mut rt, "btn-job-start");
    press(&mut rt, "btn-job-stop");
    // GpuTrain exposes the stage choice chips (above the fold).
    press(&mut rt, "opt-stage-s2");
    // The checkpoint list sits below the fold: scroll the train body to reach it.
    let (bx, by) = rt.find("scroll-train").expect("train body");
    rt.wheel_xy(bx, by, 0.0, -700.0);
    settle(&mut rt);
    press(&mut rt, "ckpt-row-1");

    let intents = rt.state.drain_intents();
    assert!(intents.contains(&UiIntent::SelectJob(JobKind::GpuTrain)));
    assert!(intents.contains(&UiIntent::StartJob));
    assert!(intents.contains(&UiIntent::StopJob));
    assert!(intents.iter().any(|i| matches!(i, UiIntent::SelectCheckpoint(p) if p == "checkpoints/rolling_s1_i0100.thrv")));
    assert!(intents.contains(&UiIntent::SetJobOption { key: "stage".into(), value: "S2".into() }));
    assert_eq!(rt.state.job_options.get("stage").map(String::as_str), Some("S2"));
    assert_eq!(
        rt.state.job_options.get("resume").map(String::as_str),
        Some("checkpoints/rolling_s1_i0100.thrv")
    );
    // SetJobOption is shell-local: it never reaches the host queue.
    assert!(UiIntent::SetJobOption { key: "stage".into(), value: "S2".into() }.is_shell_local());
    assert!(UiIntent::OpenResearchFile("spec/06-sober-rune-ui.md".into()).is_shell_local());
    assert!(!UiIntent::StartJob.is_shell_local());
}

#[test]
fn eval_panel_launches_suites_and_research_panel_opens_files() {
    let mut st = ThriveUiState::from_snapshot(live_snapshot());
    st.switch_workspace(3);
    let mut rt = runtime(st);
    press(&mut rt, "suite-verify-g1");
    press(&mut rt, "btn-escape-tests");
    press(&mut rt, "btn-eval-dusk");
    press(&mut rt, "eval-ckpt-0");
    let intents = rt.state.drain_intents();
    assert!(intents.contains(&UiIntent::RunEval(EvalSuite::VerifyG1)));
    assert!(intents.contains(&UiIntent::RunEscapeTests));
    assert!(intents.contains(&UiIntent::RunDusk));
    assert!(intents.iter().any(|i| matches!(i, UiIntent::SelectCheckpoint(p) if p == "checkpoints/stage_s1_g1.thrv")));
    assert_eq!(rt.state.selected_suite, EvalSuite::VerifyG1);

    // Research panel: file rows select the viewer (shell-local read).
    press(&mut rt, "ws-4");
    press(&mut rt, "research-file-7");
    assert_eq!(rt.state.research_selected, "spec/06-sober-rune-ui.md");
    assert!(rt.state.drain_intents().contains(&UiIntent::OpenResearchFile("spec/06-sober-rune-ui.md".into())));
}

/// Coverage matrix: every `JobKind` maps to its exact CLI subcommand + flags (spec §2.1),
/// so every ML / research / eval / play subcommand is launchable from the unified UI.
#[test]
fn coverage_matrix_every_jobkind_maps_to_exact_cli_argv() {
    use std::collections::BTreeMap;
    let opts = |pairs: &[(&str, &str)]| -> BTreeMap<String, String> {
        pairs.iter().map(|(k, v)| ((*k).to_owned(), (*v).to_owned())).collect()
    };
    let ck = "checkpoints/stage_s1_g1.thrv";

    // Empty options: subcommand only (clap defaults apply), for all ten kinds.
    let subcommands = [
        (JobKind::GpuS0, "gpu-s0"),
        (JobKind::GpuTrain, "gpu-train"),
        (JobKind::TrainCampaign, "train-campaign"),
        (JobKind::CalibrateCorpus, "calibrate-corpus"),
        (JobKind::Bringup, "bringup"),
        (JobKind::G0Audit, "g0-audit"),
        (JobKind::EvalT3T4, "eval-t3-t4"),
        (JobKind::VerifyG1, "verify-g1"),
        (JobKind::Graduate, "graduate"),
        (JobKind::Play, "play"),
    ];
    assert_eq!(subcommands.len(), JobKind::ALL.len());
    for (kind, sub) in subcommands {
        assert_eq!(kind.label(), sub);
        assert_eq!(kind.argv(&BTreeMap::new()), vec![sub.to_owned()]);
        // Unknown keys never leak into argv.
        assert_eq!(kind.argv(&opts(&[("bogus", "1")])), vec![sub.to_owned()]);
    }

    // Exact full-flag mappings (flags sorted by key, values verbatim).
    assert_eq!(
        JobKind::GpuS0.argv(&opts(&[
            ("n_arenas", "512"), ("total_chunks", "44"), ("updates_per_chunk", "120"),
            ("eval_games", "40"), ("eval_secs", "300"), ("resume", ck),
        ])),
        vec!["gpu-s0", "--eval-games", "40", "--eval-secs", "300", "--n-arenas", "512",
             "--resume", ck, "--total-chunks", "44", "--updates-per-chunk", "120"]
    );
    assert_eq!(
        JobKind::GpuTrain.argv(&opts(&[
            ("resume", ck), ("stage", "S2"), ("iterations", "120"), ("lr", "1.2e-4"),
            ("out_ckpt", "checkpoints/stage_s2.thrv"),
        ])),
        vec!["gpu-train", "--iterations", "120", "--lr", "1.2e-4",
             "--out-ckpt", "checkpoints/stage_s2.thrv", "--resume", ck, "--stage", "S2"]
    );
    assert_eq!(
        JobKind::TrainCampaign.argv(&opts(&[("s0_episodes", "28"), ("rl_rounds_per_stage", "3")])),
        vec!["train-campaign", "--rl-rounds-per-stage", "3", "--s0-episodes", "28"]
    );
    assert_eq!(
        JobKind::CalibrateCorpus.argv(&opts(&[("cal_secs_per_game", "120"), ("ladder_games_per_pair", "16")])),
        vec!["calibrate-corpus", "--cal-secs-per-game", "120", "--ladder-games-per-pair", "16"]
    );
    assert_eq!(
        JobKind::EvalT3T4.argv(&opts(&[("checkpoint", ck), ("seeds", "5")])),
        vec!["eval-t3-t4", "--checkpoint", ck, "--seeds", "5"]
    );
    assert_eq!(
        JobKind::VerifyG1.argv(&opts(&[("checkpoint", ck), ("eval_games", "40"), ("k_passes", "2")])),
        vec!["verify-g1", "--checkpoint", ck, "--eval-games", "40", "--k-passes", "2"]
    );
    assert_eq!(
        JobKind::Graduate.argv(&opts(&[("checkpoint", ck), ("games_per_matchup", "100"), ("exploiter_iters", "15")])),
        vec!["graduate", "--checkpoint", ck, "--exploiter-iters", "15", "--games-per-matchup", "100"]
    );
    // Bool flags carry no value: present = true, absent = false.
    assert_eq!(
        JobKind::Play.argv(&opts(&[("checkpoint", ck), ("mode", "rlbot"), ("car_index", "0"), ("self_test", "true")])),
        vec!["play", "--car-index", "0", "--checkpoint", ck, "--mode", "rlbot", "--self-test"]
    );
    assert_eq!(
        JobKind::Play.argv(&opts(&[("checkpoint", ck), ("self_test", "false")])),
        vec!["play", "--checkpoint", ck]
    );

    // Every exposed option spec maps to its kebab-case flag with the default value.
    for kind in JobKind::ALL {
        let mut full = BTreeMap::new();
        for spec in kind.option_specs() {
            let v = match spec.kind {
                JobOptionKind::Checkpoint { .. } => ck.to_owned(),
                _ => spec.default_value(),
            };
            full.insert(spec.key.to_owned(), v);
        }
        let argv = kind.argv(&full);
        assert_eq!(argv[0], kind.label());
        for spec in kind.option_specs() {
            let flag = format!("--{}", spec.key.replace('_', "-"));
            if spec.key == "self_test" {
                // default false: flag absent
                assert!(!argv.contains(&flag), "{kind:?} self_test default must be absent");
            } else {
                let pos = argv.iter().position(|a| *a == flag).unwrap_or_else(|| panic!("{kind:?} missing {flag} in {argv:?}"));
                assert_eq!(argv[pos + 1], full[spec.key], "{kind:?} {flag} value");
            }
        }
    }
}

#[test]
fn job_option_slider_edits_ui_locally_and_shell_mirrors_to_the_runner_handle() {
    use crate::host::JobOptionsHandle;
    use parking_lot::Mutex;
    use std::collections::BTreeMap;
    let tel = Arc::new(BoundedLatestSlot::with_initial(UiSnapshot::training()));
    let queue = Arc::new(UiIntentQueue::default());
    let mut rt = build_desktop_app(tel, Arc::clone(&queue), false)
        .headless_runtime((VIEWPORT_W, VIEWPORT_H), Env::new(true, 1.0));
    let handle: JobOptionsHandle = Arc::new(Mutex::new(BTreeMap::new()));
    rt.state.set_job_options_handle(Arc::clone(&handle));
    rt.state.ui.switch_workspace(3);
    rt.frame(0.016);

    // Default selected job is train-campaign: drag its s0_episodes slider to the max.
    let r = rt.elements().iter().find(|e| e.key.as_deref() == Some("opt-s0_episodes"))
        .expect("opt-s0_episodes slider").rect;
    let y = r[1] + r[3] * 0.5;
    rt.pointer_move(r[0] + 1.0, y);
    rt.pointer_down(r[0] + 1.0, y);
    rt.pointer_move(r[0] + r[2] - 1.0, y);
    rt.pointer_up(r[0] + r[2] - 1.0, y);
    rt.frame(0.1);
    assert_eq!(rt.state.ui.job_options.get("s0_episodes").map(String::as_str), Some("100"));
    // Shell-local: mirrored into the shared handle, never forwarded to the host queue.
    assert_eq!(handle.lock().get("s0_episodes").map(String::as_str), Some("100"));
    assert!(queue.drain().is_empty());

    // StartJob IS forwarded (the runner reads the handle at spawn time).
    rt.state.ui.start_job();
    rt.frame(0.2);
    assert_eq!(queue.drain(), vec![UiIntent::StartJob]);
}

#[test]
fn research_viewer_reads_sanitized_text_shell_locally_and_refuses_unsafe_paths() {
    let dir = std::env::temp_dir().join(format!("thrive-ui-research-{}", std::process::id()));
    std::fs::create_dir_all(dir.join("literature")).unwrap();
    std::fs::write(
        dir.join("literature/notes.md"),
        "# Title\n\u{1b}[31mRED\u{1b}[0m text\ttabbed\n\u{1b}]0;window-title\u{7}body\n",
    )
    .unwrap();
    let slot = Arc::new(BoundedLatestSlot::with_initial(UiSnapshot::training()));
    let queue = Arc::new(UiIntentQueue::default());
    let mut shell = DesktopShell::new(slot, Arc::clone(&queue), false);
    shell.set_research_root(dir.clone());

    shell.ui.open_research_file("literature/notes.md".into());
    assert!(shell.poll_step());
    assert_eq!(shell.ui.research_selected, "literature/notes.md");
    assert!(!shell.ui.research_text.contains('\u{1b}'), "ANSI stripped: {:?}", shell.ui.research_text);
    assert!(shell.ui.research_text.contains("RED text"));
    assert!(shell.ui.research_text.contains("body"));
    assert!(!shell.ui.research_text.contains("window-title"));
    assert!(queue.drain().is_empty(), "OpenResearchFile is shell-local");

    // Path traversal / out-of-root / symlink paths are refused.
    for bad in ["../secret.md", "/etc/passwd", "results/sub/x.md", "src/main.rs"] {
        shell.ui.open_research_file(bad.into());
        shell.poll_step();
        assert!(shell.ui.research_text.starts_with("refused"), "{bad}: {:?}", shell.ui.research_text);
    }
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn old_three_workspace_layout_keeps_the_new_panels_reachable() {
    use crate::state::PanelLayout;
    let defaults = ThriveUiState::default_panels();
    let layout = UiLayout {
        version: 1,
        workspace_count: 3,
        active_workspace: 0,
        panels: defaults[..9]
            .iter()
            .map(|p| PanelLayout {
                kind: p.kind,
                workspace: p.workspace,
                x: p.x,
                y: p.y,
                w: p.w,
                h: p.h,
                minimized: p.minimized,
            })
            .collect(),
        ..UiLayout::default()
    };
    let mut st = ThriveUiState::from_snapshot(live_snapshot());
    st.apply_layout(&layout);
    assert!(st.workspaces.len() >= 5, "new panels keep their workspaces: {:?}", st.workspaces);
    assert_eq!(st.panel(PanelKind::Train).workspace, 3);
    assert_eq!(st.panel(PanelKind::Research).workspace, 4);
    st.switch_workspace(3);
    let rt = runtime(st);
    assert!(rt.find("panel-train").is_some());
    assert!(rt.find("panel-eval").is_some());
}

#[test]
fn disabled_job_chips_never_act_without_a_job_host() {
    let mut st = ThriveUiState::from_snapshot(UiSnapshot::empty());
    st.switch_workspace(3);
    let mut rt = runtime(st);
    assert!(rt.find("btn-job-start").is_some());
    press(&mut rt, "btn-job-start");
    press(&mut rt, "btn-job-stop");
    press(&mut rt, "job-gpu-train");
    press(&mut rt, "suite-graduate");
    assert!(
        rt.state.drain_intents().is_empty(),
        "disabled chips must never emit intents"
    );
}

// ---------------------------------------------------------------- ergonomics audit

/// Everything a press can change that a person would notice (focus excluded: every press focuses).
fn effect_digest(st: &ThriveUiState) -> String {
    format!(
        "{:?}|{:?}|{:?}|{}|{}|{:?}|{:?}|{}",
        st.snapshot,
        st.layout(),
        st.pending_intents,
        st.status_note,
        st.follow_car,
        st.workspaces,
        st.league_tier,
        st.quit_requested,
    )
}

#[derive(Default)]
struct AuditReport {
    hard: Vec<String>,
    soft: Vec<String>,
    checked: usize,
}

fn audit_workspace(make: &dyn Fn() -> ThriveUiState, tag: &str, report: &mut AuditReport) {
    use rune::Pick;
    let rt = runtime(make());
    let solid = MonoTheme::for_appearance(rt.state.dark).fill_solid;
    let elements = rt.elements();
    let controls: Vec<_> = elements
        .iter()
        .filter(|e| (e.role == "button" || e.role == "slider") && e.key.is_some() && !e.exiting)
        .collect();
    for e in &controls {
        let key = e.key.clone().unwrap();
        report.checked += 1;
        let [x, y, w, h] = e.rect;
        let [vx, vy, vw, vh] = e.visible;
        if vw < 1.0 || vh < 1.0 {
            report.soft.push(format!("{tag}: `{key}` hidden at rest (scroll needed) rect={:?}", e.rect));
            continue;
        }
        if vw < w - 0.5 || vh < h - 0.5 {
            report.soft.push(format!("{tag}: `{key}` partly clipped ({vw:.0}x{vh:.0} of {w:.0}x{h:.0})"));
        }
        if w < 20.0 || h < 20.0 {
            report.hard.push(format!("{tag}: `{key}` target too small {w:.0}x{h:.0}"));
        }
        if !(x >= -0.5 && y >= -0.5 && x + w <= VIEWPORT_W + 0.5 && y + h <= VIEWPORT_H + 0.5) {
            report.hard.push(format!("{tag}: `{key}` off-window rect={:?}", e.rect));
        }
        let named = e.label.as_deref().is_some_and(|l| !l.trim().is_empty());
        if !named {
            report.hard.push(format!("{tag}: `{key}` has no accessible label"));
        }
        let disabled = e.inert
            || e.description.as_deref().is_some_and(|d| d.starts_with("disabled:"))
            || e.label.as_deref().is_some_and(|l| l.contains("no checkpoint"));
        let (cx, cy) = (vx + vw * 0.5, vy + vh * 0.5);
        if disabled {
            continue;
        }
        match rt.element_at_with(cx, cy, Pick::new().interactive(true)) {
            Some(p) if p.path().starts_with(&e.path) || p.key() == Some(key.as_str()) => {}
            other => report.hard.push(format!(
                "{tag}: `{key}` occluded at its center by {:?}",
                other.as_ref().and_then(|p| p.key().map(str::to_owned))
            )),
        }
    }
    // Every press must do something visible (state change or host intent), except disabled chips.
    for e in controls.iter().filter(|e| e.role == "button") {
        let key = e.key.clone().unwrap();
        // Window chrome acts on the OS window (no headless effect); an already active chip
        // re-selecting itself is a deliberate no-op.
        let active = (e.fill.r - solid.r).abs() < 1e-3 && e.fill.a > 0.99;
        if key.starts_with("resize-")
            || key.starts_with("win-")
            || active
            || e.visible[2] < 1.0
            || e.visible[3] < 1.0
        {
            continue;
        }
        let mut rt2 = runtime(make());
        let before = effect_digest(&rt2.state);
        let Some((px, py)) = rt2.find(&key) else { continue };
        rt2.pointer_move(px, py);
        rt2.pointer_down(px, py);
        rt2.pointer_up(px, py);
        settle(&mut rt2);
        let disabled = e.inert
            || e.description.as_deref().is_some_and(|d| d.starts_with("disabled:"))
            || e.label.as_deref().is_some_and(|l| l.contains("no checkpoint"));
        let changed = effect_digest(&rt2.state) != before;
        if changed == disabled {
            report.hard.push(format!(
                "{tag}: `{key}` press {} (label {:?})",
                if disabled { "acted although disabled" } else { "had no effect" },
                e.label
            ));
        }
    }
}

type MakeState = Box<dyn Fn() -> ThriveUiState>;

fn audit_states() -> Vec<(String, MakeState)> {
    let mut out: Vec<(String, MakeState)> = Vec::new();
    for dark in [true, false] {
        for ws in 0..5 {
            out.push((
                format!("{}-ws{}", if dark { "dark" } else { "light" }, ws + 1),
                Box::new(move || {
                    let mut st = ThriveUiState::from_snapshot(live_snapshot());
                    st.dark = dark;
                    st.switch_workspace(ws);
                    st
                }),
            ));
        }
    }
    out.push((
        "empty-ws3".into(),
        Box::new(|| {
            let mut st = ThriveUiState::from_snapshot(UiSnapshot::empty());
            st.switch_workspace(2);
            st
        }),
    ));
    out.push((
        "empty-ws4".into(),
        Box::new(|| {
            let mut st = ThriveUiState::from_snapshot(UiSnapshot::empty());
            st.switch_workspace(3);
            st
        }),
    ));
    out.push((
        "minimized-ws1".into(),
        Box::new(|| {
            let mut st = ThriveUiState::from_snapshot(live_snapshot());
            st.toggle_minimize(PanelKind::Arena);
            st
        }),
    ));
    out
}

#[test]
fn ergonomics_audit_every_control_is_reachable_labeled_and_effective() {
    let mut report = AuditReport::default();
    for (tag, st) in audit_states() {
        audit_workspace(&*st, &tag, &mut report);
    }
    eprintln!("audited {} controls", report.checked);
    for s in &report.soft {
        eprintln!("SOFT {s}");
    }
    for s in &report.hard {
        eprintln!("HARD {s}");
    }
    assert!(report.hard.is_empty(), "{} hard ergonomics issues", report.hard.len());
}

/// Renders the full GUI (3D viewport + panels) to PNGs for a visual review:
/// `THRIVE_UI_SHOTS=/some/dir cargo test -p thrive-ui render_gui_screens -- --ignored`.
#[test]
#[ignore = "writes review screenshots; run on demand"]
fn render_gui_screens() {
    use rune::render::{Gpu, Offscreen, Renderer, OFFSCREEN_FORMAT, write_png};
    let dir = PathBuf::from(std::env::var("THRIVE_UI_SHOTS").expect("set THRIVE_UI_SHOTS"));
    std::fs::create_dir_all(&dir).unwrap();
    let gpu = Gpu::headless();
    let mut renderer = Renderer::new(&gpu.device, OFFSCREEN_FORMAT);
    let (w, h) = (VIEWPORT_W as u32, VIEWPORT_H as u32);
    let target = Offscreen::new(&gpu.device, w, h);
    let mut scene_r = HeadlessRenderer::new(w, h).expect("3d renderer");
    scene_r.set_pipelined_readback(false);
    for (tag, make) in audit_states() {
        let mut st = make();
        let mut rgba = Vec::new();
        if scene_r.render_into(&st.snapshot.arena.scene, &mut rgba) {
            st.upload_rgba_frame(scene_r.width(), scene_r.height(), rgba);
        }
        let mut rt = runtime(st);
        settle(&mut rt);
        renderer.render_runtime_to_offscreen(&gpu.device, &gpu.queue, &target, &mut rt);
        let px = target.read(&gpu.device);
        write_png(&dir.join(format!("{tag}.png")), w, h, &px).unwrap();
    }
}
