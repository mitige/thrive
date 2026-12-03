#![forbid(unsafe_code)]

//! Decoupled headless `wgpu 30.0.2` monochrome/color 3D stadium renderer,
//! cognitive wireframe overlays (110° FOV cone, analytical TOI arc, entity
//! attention rays), and zero-alloc double-buffered RGBA8 readback.

pub mod gpu;
pub mod mesh;
pub mod scene;

pub use gpu::{HeadlessRenderer, MAX_RENDER_HEIGHT, MAX_RENDER_WIDTH, RendererBackendInfo};
pub use scene::{
    AttentionRay, BallSnapshot, CameraSnapshot, CarSnapshot, FovFrustumSnapshot,
    RenderSceneSnapshot, Team,
};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn analytical_toi_arc_and_fov_frustum_produce_finite_geometry() {
        let scene = RenderSceneSnapshot::demo_match_scene();
        assert!(scene.monochrome_mode, "monochrome_mode must default to true");
        assert!(scene.toi_arc_points.len() >= 8);
        for p in &scene.toi_arc_points {
            assert!(p.is_finite(), "non-finite TOI arc point: {p:?}");
        }
        let fov = scene
            .resolved_fov_frustum()
            .expect("resolved 110-deg FOV frustum");
        assert!(fov.origin.is_finite());
        for c in fov.corners {
            assert!(c.is_finite(), "non-finite FOV frustum corner: {c:?}");
        }
    }

    #[test]
    fn headless_vulkan_monochrome_render_produces_strictly_zero_chroma_rgba() {
        let mut renderer = HeadlessRenderer::new(640, 360)
            .expect("headless wgpu renderer initializes cleanly");
        let info = renderer.backend_info();
        println!(
            "thrive-render backend: {} ({}, {}, hw={})",
            info.adapter_name, info.backend, info.device_type, info.is_hardware_gpu
        );

        let mut scene = RenderSceneSnapshot::demo_match_scene();
        scene.monochrome_mode = true;
        let mut rgba = Vec::new();
        assert!(renderer.render_into(&scene, &mut rgba));
        assert_eq!(rgba.len(), 640 * 360 * 4);

        let mut min_luma = 255u8;
        let mut max_luma = 0u8;
        for px in rgba.chunks_exact(4) {
            let (r, g, b, a) = (px[0], px[1], px[2], px[3]);
            assert_eq!(a, 255, "rendered frame must have opaque alpha");
            let drg = (r as i32 - g as i32).abs();
            let dgb = (g as i32 - b as i32).abs();
            assert!(
                drg <= 1 && dgb <= 1,
                "non-monochrome pixel in monochrome_mode=true: rgba=({r}, {g}, {b}, {a})"
            );
            min_luma = min_luma.min(r);
            max_luma = max_luma.max(r);
        }
        assert!(
            max_luma.saturating_sub(min_luma) >= 24,
            "rendered stadium scene must not be flat/blank (luma range {min_luma}..={max_luma})"
        );

        // Verify color mode produces genuine chromatic separation (e.g. turf/cars/goals)
        scene.monochrome_mode = false;
        assert!(renderer.render_into(&scene, &mut rgba));
        let chromatic_pixels = rgba
            .chunks_exact(4)
            .filter(|px| {
                (px[0] as i32 - px[1] as i32).abs() > 8 || (px[1] as i32 - px[2] as i32).abs() > 8
            })
            .count();
        assert!(
            chromatic_pixels > 500,
            "color mode should emit chromatic pixels (found {chromatic_pixels})"
        );

        // Verify pipelined double-buffered staging ring works cleanly with zero-alloc buffer swap
        renderer.set_pipelined_readback(true);
        scene.monochrome_mode = true;
        let mut buf = rgba;
        let mut fresh_frames = 0usize;
        for _ in 0..4 {
            let (updated, w, h, returned) = renderer.render_swap(&scene, buf);
            assert_eq!((w, h), (640, 360));
            buf = returned;
            if updated {
                fresh_frames += 1;
                for px in buf.chunks_exact(4) {
                    assert!(
                        (px[0] as i32 - px[1] as i32).abs() <= 1
                            && (px[1] as i32 - px[2] as i32).abs() <= 1
                    );
                }
            }
        }
        assert!(fresh_frames >= 3, "pipelined readback should yield fresh frames");
    }

    #[test]
    fn dimensions_are_capped_at_1280x720() {
        let mut renderer = HeadlessRenderer::new(3840, 2160)
            .expect("headless wgpu renderer initializes cleanly");
        assert_eq!((renderer.width(), renderer.height()), (1280, 720));
        renderer.resize(1920, 1080);
        assert_eq!((renderer.width(), renderer.height()), (1280, 720));
        renderer.resize(320, 200);
        assert_eq!((renderer.width(), renderer.height()), (320, 200));
    }
}
