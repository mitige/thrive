#![forbid(unsafe_code)]

//! Comprehensive automated `rune::Runtime` layout, zero-chroma `OKLab`, lowercase,
//! zero-chrome, floating panel drag/clamp/Escape-rollback, workspace carry,
//! telemetry slot, and headless monochrome 3D PNG snapshot tests for `thrive-ui`.

use crate::host::{DesktopShell, build_desktop_app, save_headless_3d_snapshot};
use crate::state::{PanelKind, ThriveUiState};
use crate::telemetry::{
    BoundedLatestSlot, InspectorCameraMode, MotorProfileMode, PlantedTrap, TeamFormat, UiIntent,
    UiIntentQueue, UiSnapshot,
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

    for scene_name in ALL_NAMED_SCENES {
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

    for scene_name in ALL_NAMED_SCENES {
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
    // Check both Workspace 1 (arena, choice, population, mind) and Workspace 2 (league, system).
    for ws in [0usize, 1usize] {
        let mut st = ThriveUiState::named_scene("training");
        st.switch_workspace(ws);
        let rt = runtime(st);

        // Zero bottom status footer when no panel is minimized.
        assert!(
            rt.find("dock-bar").is_none(),
            "dock-bar must be completely absent on workspace {ws} when nothing is minimized"
        );

        let elements = rt.elements();
        let expected_panels: &[PanelKind] = if ws == 0 {
            &[
                PanelKind::Arena,
                PanelKind::Choice,
                PanelKind::Population,
                PanelKind::Mind,
            ]
        } else {
            &[PanelKind::League, PanelKind::System]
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

    // Restore both via bottom-left dock pills -> `dock-bar` disappears completely.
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

    // Default has Workspaces [1, 2]. Switch to Workspace 2 (idx 1) and focus `system`.
    rt.state.ui.switch_workspace(1);
    rt.state.ui.focus_panel(PanelKind::System);
    rt.frame(0.016);
    assert_eq!(rt.state.ui.workspaces, vec![1, 2]);
    assert_eq!(rt.state.ui.active_workspace, 1);

    // Super + Alt + Right creates Workspace 3 and carries focused `system` panel!
    rt.key(KeyEvent {
        key: Key::Right,
        mods: Mods {
            logo: true,
            alt: true,
            ..Mods::default()
        },
    });
    rt.frame(0.032);
    assert_eq!(rt.state.ui.workspaces, vec![1, 2, 3]);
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
}

#[test]
fn top_bar_and_panel_controls_emit_intents_and_mutate_state() {
    let mut rt = runtime(ThriveUiState::named_scene("training"));

    press(&mut rt, "btn-train");
    press(&mut rt, "btn-dusk");
    press(&mut rt, "btn-motor");
    press(&mut rt, "btn-3d-mode");
    press(&mut rt, "btn-theme");
    press(&mut rt, "arena-next");
    press(&mut rt, "fmt-1v1");
    press(&mut rt, "cam-car");
    press(&mut rt, "ov-fov");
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
    assert!(rt.state.snapshot.league.rlbot_v5_connected);

    let intents = rt.state.drain_intents();
    assert!(intents.contains(&UiIntent::SetTraining(false)));
    assert!(intents.contains(&UiIntent::TriggerDusk));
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
    assert_eq!(drained, vec![UiIntent::SetTraining(false)]);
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
