#![forbid(unsafe_code)]

//! Procedural 3D stadium, goals, floor grid, geodesic soccer ball, battle-cars,
//! and cognitive wireframe geometry builders for `thrive-render`.

use crate::scene::{CarSnapshot, RenderSceneSnapshot, Team};
use bytemuck::{Pod, Zeroable};
use thrive_math::{Mat3, Mat4, Vec3, Vec4, sim_to_render_model_matrix, sim_to_render_pos};

/// Vertex for lit solid & translucent triangle geometry.
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct SolidVertex {
    pub pos: [f32; 3],
    pub normal: [f32; 3],
    /// Linear-ish sRGB color `(r, g, b, emissive_or_alpha)`.
    pub color: [f32; 4],
}

/// Vertex for crisp unlit wireframe / cognitive overlay lines (`LineList`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct LineVertex {
    pub pos: [f32; 3],
    pub color: [f32; 4],
}

/// Dynamic scene geometry buffers assembled per frame (zero external asset I/O).
#[derive(Default)]
pub struct SceneGeometry {
    pub opaque_verts: Vec<SolidVertex>,
    pub opaque_indices: Vec<u32>,
    pub line_verts: Vec<LineVertex>,
}

impl SceneGeometry {
    pub fn clear(&mut self) {
        self.opaque_verts.clear();
        self.opaque_indices.clear();
        self.line_verts.clear();
    }

    pub fn build_from_snapshot(&mut self, scene: &RenderSceneSnapshot) {
        self.clear();
        self.push_stadium(scene);
        self.push_boost_pads(scene);
        self.push_geodesic_ball(scene);
        for car in &scene.cars {
            self.push_car(car);
        }
        self.push_cognitive_overlays(scene);
    }

    #[inline]
    fn push_tri(&mut self, a: Vec3, b: Vec3, c: Vec3, color: [f32; 4]) {
        let n = (b - a).cross(c - a).normalized_or(Vec3::Y);
        let base = self.opaque_verts.len() as u32;
        for p in [a, b, c] {
            self.opaque_verts.push(SolidVertex {
                pos: p.to_array(),
                normal: n.to_array(),
                color,
            });
        }
        self.opaque_indices.extend_from_slice(&[base, base + 1, base + 2]);
    }

    #[inline]
    fn push_quad(&mut self, a: Vec3, b: Vec3, c: Vec3, d: Vec3, color: [f32; 4]) {
        let n = (b - a).cross(c - a).normalized_or(Vec3::Y);
        let base = self.opaque_verts.len() as u32;
        for p in [a, b, c, d] {
            self.opaque_verts.push(SolidVertex {
                pos: p.to_array(),
                normal: n.to_array(),
                color,
            });
        }
        self.opaque_indices
            .extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
    }

    #[inline]
    fn push_line_sim(&mut self, a_sim: Vec3, b_sim: Vec3, color: [f32; 4]) {
        let a = sim_to_render_pos(a_sim);
        let b = sim_to_render_pos(b_sim);
        self.line_verts.push(LineVertex {
            pos: a.to_array(),
            color,
        });
        self.line_verts.push(LineVertex {
            pos: b.to_array(),
            color,
        });
    }

    /// Push a local-space box transformed by `model` (in render coordinates).
    fn push_box_xform(&mut self, model: &Mat4, half: Vec3, color: [f32; 4]) {
        let xform_pt = |p: Vec3| -> Vec3 {
            let v = model.mul_vec4(Vec4::new(p.x, p.y, p.z, 1.0));
            Vec3::new(v.x, v.y, v.z)
        };
        let (hx, hy, hz) = (half.x, half.y, half.z);
        let corners = [
            xform_pt(Vec3::new(-hx, -hy, -hz)), // 0
            xform_pt(Vec3::new(hx, -hy, -hz)),  // 1
            xform_pt(Vec3::new(hx, hy, -hz)),   // 2
            xform_pt(Vec3::new(-hx, hy, -hz)),  // 3
            xform_pt(Vec3::new(-hx, -hy, hz)),  // 4
            xform_pt(Vec3::new(hx, -hy, hz)),   // 5
            xform_pt(Vec3::new(hx, hy, hz)),    // 6
            xform_pt(Vec3::new(-hx, hy, hz)),   // 7
        ];
        // Six outward-facing faces
        self.push_quad(corners[4], corners[5], corners[6], corners[7], color); // +z
        self.push_quad(corners[0], corners[3], corners[2], corners[1], color); // -z
        self.push_quad(corners[1], corners[2], corners[6], corners[5], color); // +x
        self.push_quad(corners[0], corners[4], corners[7], corners[3], color); // -x
        self.push_quad(corners[3], corners[7], corners[6], corners[2], color); // +y
        self.push_quad(corners[0], corners[1], corners[5], corners[4], color); // -y
    }

    fn push_stadium(&mut self, scene: &RenderSceneSnapshot) {
        let hw = scene.arena_half_width;
        let hl = scene.arena_half_length;
        let h = scene.arena_height;
        let gw = scene.goal_half_width;
        let gh = scene.goal_height;
        let gd = scene.goal_depth;
        let corner = 1152.0_f32;

        // 1. Mowed stadium turf strips along Y (10 bands)
        let bands = 10usize;
        for i in 0..bands {
            let y0 = -hl + (2.0 * hl) * (i as f32 / bands as f32);
            let y1 = -hl + (2.0 * hl) * ((i + 1) as f32 / bands as f32);
            let col = if i % 2 == 0 {
                [0.14, 0.30, 0.16, 1.0]
            } else {
                [0.11, 0.25, 0.13, 1.0]
            };
            self.push_quad(
                sim_to_render_pos(Vec3::new(-hw, y0, 0.0)),
                sim_to_render_pos(Vec3::new(hw, y0, 0.0)),
                sim_to_render_pos(Vec3::new(hw, y1, 0.0)),
                sim_to_render_pos(Vec3::new(-hw, y1, 0.0)),
                col,
            );
        }

        // 2. Goal floor extensions (Blue -Y, Orange +Y)
        self.push_quad(
            sim_to_render_pos(Vec3::new(-gw, -hl - gd, 0.0)),
            sim_to_render_pos(Vec3::new(gw, -hl - gd, 0.0)),
            sim_to_render_pos(Vec3::new(gw, -hl, 0.0)),
            sim_to_render_pos(Vec3::new(-gw, -hl, 0.0)),
            [0.12, 0.24, 0.44, 1.0],
        );
        self.push_quad(
            sim_to_render_pos(Vec3::new(-gw, hl, 0.0)),
            sim_to_render_pos(Vec3::new(gw, hl, 0.0)),
            sim_to_render_pos(Vec3::new(gw, hl + gd, 0.0)),
            sim_to_render_pos(Vec3::new(-gw, hl + gd, 0.0)),
            [0.44, 0.22, 0.10, 1.0],
        );

        // 3. Lower perimeter apron panels (solid low walls so stadium reads with crisp depth)
        let apron_h = 260.0;
        let wall_col = [0.20, 0.22, 0.26, 1.0];
        let blue_wall = [0.16, 0.36, 0.68, 1.0];
        let orange_wall = [0.72, 0.34, 0.12, 1.0];

        // Sidewalls (-X and +X)
        self.push_quad(
            sim_to_render_pos(Vec3::new(-hw, -hl + corner, 0.0)),
            sim_to_render_pos(Vec3::new(-hw, hl - corner, 0.0)),
            sim_to_render_pos(Vec3::new(-hw, hl - corner, apron_h)),
            sim_to_render_pos(Vec3::new(-hw, -hl + corner, apron_h)),
            wall_col,
        );
        self.push_quad(
            sim_to_render_pos(Vec3::new(hw, hl - corner, 0.0)),
            sim_to_render_pos(Vec3::new(hw, -hl + corner, 0.0)),
            sim_to_render_pos(Vec3::new(hw, -hl + corner, apron_h)),
            sim_to_render_pos(Vec3::new(hw, hl - corner, apron_h)),
            wall_col,
        );

        // Backboards flanking Blue goal (-Y) and Orange goal (+Y)
        for &(x0, x1) in &[(-hw + corner, -gw), (gw, hw - corner)] {
            self.push_quad(
                sim_to_render_pos(Vec3::new(x1, -hl, 0.0)),
                sim_to_render_pos(Vec3::new(x0, -hl, 0.0)),
                sim_to_render_pos(Vec3::new(x0, -hl, apron_h)),
                sim_to_render_pos(Vec3::new(x1, -hl, apron_h)),
                blue_wall,
            );
            self.push_quad(
                sim_to_render_pos(Vec3::new(x0, hl, 0.0)),
                sim_to_render_pos(Vec3::new(x1, hl, 0.0)),
                sim_to_render_pos(Vec3::new(x1, hl, apron_h)),
                sim_to_render_pos(Vec3::new(x0, hl, apron_h)),
                orange_wall,
            );
        }

        // Four 45° chamfered corner walls
        let corner_segs = [
            (Vec3::new(-hw, -hl + corner, 0.0), Vec3::new(-hw + corner, -hl, 0.0), blue_wall),
            (Vec3::new(hw - corner, -hl, 0.0), Vec3::new(hw, -hl + corner, 0.0), blue_wall),
            (Vec3::new(hw, hl - corner, 0.0), Vec3::new(hw - corner, hl, 0.0), orange_wall),
            (Vec3::new(-hw + corner, hl, 0.0), Vec3::new(-hw, hl - corner, 0.0), orange_wall),
        ];
        for (p0, p1, col) in corner_segs {
            self.push_quad(
                sim_to_render_pos(p0),
                sim_to_render_pos(p1),
                sim_to_render_pos(p1 + Vec3::new(0.0, 0.0, apron_h)),
                sim_to_render_pos(p0 + Vec3::new(0.0, 0.0, apron_h)),
                col,
            );
        }

        // 4. Crisp pitch floor grid & markings (LineList)
        let grid_col = [0.65, 0.68, 0.72, 0.24];
        let marking_col = [0.92, 0.94, 0.96, 0.62];
        let z_line = 3.0;

        // Longitudinal & lateral floor grid lines (every 1024 uu)
        for ix in -3..=3 {
            let x = ix as f32 * 1024.0;
            self.push_line_sim(Vec3::new(x, -hl, z_line), Vec3::new(x, hl, z_line), grid_col);
        }
        for iy in -4..=4 {
            let y = iy as f32 * 1024.0;
            self.push_line_sim(Vec3::new(-hw, y, z_line), Vec3::new(hw, y, z_line), grid_col);
        }

        // Midfield line + center circle
        self.push_line_sim(Vec3::new(-hw, 0.0, z_line + 1.0), Vec3::new(hw, 0.0, z_line + 1.0), marking_col);
        let circle_segs = 48usize;
        let circle_r = 920.0;
        for i in 0..circle_segs {
            let a0 = (i as f32 / circle_segs as f32) * std::f32::consts::TAU;
            let a1 = ((i + 1) as f32 / circle_segs as f32) * std::f32::consts::TAU;
            self.push_line_sim(
                Vec3::new(a0.cos() * circle_r, a0.sin() * circle_r, z_line + 1.0),
                Vec3::new(a1.cos() * circle_r, a1.sin() * circle_r, z_line + 1.0),
                marking_col,
            );
        }

        // Penalty boxes
        let box_w = 1800.0;
        let box_d = 1280.0;
        for sign in [-1.0_f32, 1.0_f32] {
            let y_goal = sign * hl;
            let y_box = sign * (hl - box_d);
            self.push_line_sim(Vec3::new(-box_w, y_box, z_line + 1.0), Vec3::new(box_w, y_box, z_line + 1.0), marking_col);
            self.push_line_sim(Vec3::new(-box_w, y_box, z_line + 1.0), Vec3::new(-box_w, y_goal, z_line + 1.0), marking_col);
            self.push_line_sim(Vec3::new(box_w, y_box, z_line + 1.0), Vec3::new(box_w, y_goal, z_line + 1.0), marking_col);
        }

        // 5. Translucent hex-rib stadium upper cage & ceiling ribs
        let cage_col = [0.78, 0.80, 0.84, 0.22];
        let oct_ring = |z: f32| -> [Vec3; 8] {
            [
                Vec3::new(-hw + corner, -hl, z),
                Vec3::new(hw - corner, -hl, z),
                Vec3::new(hw, -hl + corner, z),
                Vec3::new(hw, hl - corner, z),
                Vec3::new(hw - corner, hl, z),
                Vec3::new(-hw + corner, hl, z),
                Vec3::new(-hw, hl - corner, z),
                Vec3::new(-hw, -hl + corner, z),
            ]
        };
        for &z_lvl in &[apron_h, 820.0, 1420.0, h] {
            let ring = oct_ring(z_lvl);
            for i in 0..8 {
                self.push_line_sim(ring[i], ring[(i + 1) % 8], cage_col);
            }
        }
        let base_ring = oct_ring(0.0);
        let top_ring = oct_ring(h);
        for i in 0..8 {
            self.push_line_sim(base_ring[i], top_ring[i], cage_col);
        }
        // Overhead structural roof ribs across X
        for iy in -3..=3 {
            let y = iy as f32 * 1280.0;
            self.push_line_sim(Vec3::new(-hw, y, apron_h), Vec3::new(-hw, y, h), cage_col);
            self.push_line_sim(Vec3::new(hw, y, apron_h), Vec3::new(hw, y, h), cage_col);
            self.push_line_sim(Vec3::new(-hw, y, h), Vec3::new(hw, y, h), [0.72, 0.74, 0.78, 0.14]);
        }

        // 6. Blue (-Y) and Orange (+Y) Goal Cages with net lattice
        for (sign, gcol) in [(-1.0_f32, [0.30, 0.68, 1.0, 0.85]), (1.0_f32, [1.0, 0.56, 0.20, 0.85])] {
            let y0 = sign * hl;
            let y1 = sign * (hl + gd);
            // Goalposts & crossbar
            self.push_line_sim(Vec3::new(-gw, y0, 0.0), Vec3::new(-gw, y0, gh), gcol);
            self.push_line_sim(Vec3::new(gw, y0, 0.0), Vec3::new(gw, y0, gh), gcol);
            self.push_line_sim(Vec3::new(-gw, y0, gh), Vec3::new(gw, y0, gh), gcol);
            // Back frame
            self.push_line_sim(Vec3::new(-gw, y1, 0.0), Vec3::new(-gw, y1, gh), gcol);
            self.push_line_sim(Vec3::new(gw, y1, 0.0), Vec3::new(gw, y1, gh), gcol);
            self.push_line_sim(Vec3::new(-gw, y1, gh), Vec3::new(gw, y1, gh), gcol);
            self.push_line_sim(Vec3::new(-gw, y1, 0.0), Vec3::new(gw, y1, 0.0), gcol);
            // Depth rails
            for &(x, z) in &[(-gw, 0.0), (gw, 0.0), (-gw, gh), (gw, gh)] {
                self.push_line_sim(Vec3::new(x, y0, z), Vec3::new(x, y1, z), gcol);
            }
            // Net crosshatch
            let net_col = [gcol[0], gcol[1], gcol[2], 0.30];
            for k in 1..4 {
                let f = k as f32 / 4.0;
                let z = gh * f;
                self.push_line_sim(Vec3::new(-gw, y1, z), Vec3::new(gw, y1, z), net_col);
                self.push_line_sim(Vec3::new(-gw, y0, z), Vec3::new(-gw, y1, z), net_col);
                self.push_line_sim(Vec3::new(gw, y0, z), Vec3::new(gw, y1, z), net_col);
            }
            for k in 1..6 {
                let f = k as f32 / 6.0;
                let x = -gw + 2.0 * gw * f;
                self.push_line_sim(Vec3::new(x, y1, 0.0), Vec3::new(x, y1, gh), net_col);
                self.push_line_sim(Vec3::new(x, y0, gh), Vec3::new(x, y1, gh), net_col);
            }
        }
    }

    fn push_boost_pads(&mut self, _scene: &RenderSceneSnapshot) {
        let big_pads = [
            Vec3::new(-3072.0, -4096.0, 20.0),
            Vec3::new(3072.0, -4096.0, 20.0),
            Vec3::new(-3584.0, 0.0, 20.0),
            Vec3::new(3584.0, 0.0, 20.0),
            Vec3::new(-3072.0, 4096.0, 20.0),
            Vec3::new(3072.0, 4096.0, 20.0),
        ];
        let col = [0.95, 0.78, 0.30, 1.0];
        for p in big_pads {
            let m = sim_to_render_model_matrix(p, Mat3::IDENTITY, Vec3::new(58.0, 58.0, 18.0));
            self.push_box_xform(&m, Vec3::splat(1.0), col);
        }
    }

    /// Subdivided geodesic icosphere ball with facet shading so rotation is readable.
    fn push_geodesic_ball(&mut self, scene: &RenderSceneSnapshot) {
        let phi = (1.0 + 5.0_f32.sqrt()) * 0.5;
        let raw_v = [
            Vec3::new(-1.0, phi, 0.0),
            Vec3::new(1.0, phi, 0.0),
            Vec3::new(-1.0, -phi, 0.0),
            Vec3::new(1.0, -phi, 0.0),
            Vec3::new(0.0, -1.0, phi),
            Vec3::new(0.0, 1.0, phi),
            Vec3::new(0.0, -1.0, -phi),
            Vec3::new(0.0, 1.0, -phi),
            Vec3::new(phi, 0.0, -1.0),
            Vec3::new(phi, 0.0, 1.0),
            Vec3::new(-phi, 0.0, -1.0),
            Vec3::new(-phi, 0.0, 1.0),
        ];
        let norm = |v: Vec3| v.normalized_or(Vec3::Y);
        let base_faces: [[usize; 3]; 20] = [
            [0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11],
            [1, 5, 9], [5, 11, 4], [11, 10, 2], [10, 7, 6], [7, 1, 8],
            [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8], [3, 8, 9],
            [4, 9, 5], [2, 4, 11], [6, 2, 10], [8, 6, 7], [9, 8, 1],
        ];

        let mut tris: Vec<[Vec3; 3]> = base_faces
            .iter()
            .map(|&[a, b, c]| [norm(raw_v[a]), norm(raw_v[b]), norm(raw_v[c])])
            .collect();

        // Two midpoint subdivisions -> 320 crisp geodesic triangles
        for _ in 0..2 {
            let mut next = Vec::with_capacity(tris.len() * 4);
            for [a, b, c] in tris {
                let ab = norm(a + b);
                let bc = norm(b + c);
                let ca = norm(c + a);
                next.push([a, ab, ca]);
                next.push([b, bc, ab]);
                next.push([c, ca, bc]);
                next.push([ab, bc, ca]);
            }
            tris = next;
        }

        let model = sim_to_render_model_matrix(
            scene.ball.pos,
            scene.ball.rot,
            Vec3::splat(scene.ball.radius),
        );
        let xform = |p: Vec3| -> Vec3 {
            let v = model.mul_vec4(Vec4::new(p.x, p.y, p.z, 1.0));
            Vec3::new(v.x, v.y, v.z)
        };

        for (idx, [a, b, c]) in tris.into_iter().enumerate() {
            // Alternate metallic panel shading for visual readability of ball spin
            let panel_shade = if idx % 4 == 0 { 0.72 } else { 0.94 };
            let col = [panel_shade, panel_shade * 0.99, panel_shade * 1.0, 1.0];
            self.push_tri(xform(a), xform(b), xform(c), col);
        }

        // Ground shadow ring directly underneath the ball
        let shadow_r = (scene.ball.radius * 1.05).max(40.0);
        let segs = 24usize;
        let ring_col = [0.95, 0.95, 0.95, 0.55];
        for i in 0..segs {
            let a0 = (i as f32 / segs as f32) * std::f32::consts::TAU;
            let a1 = ((i + 1) as f32 / segs as f32) * std::f32::consts::TAU;
            self.push_line_sim(
                Vec3::new(
                    scene.ball.pos.x + a0.cos() * shadow_r,
                    scene.ball.pos.y + a0.sin() * shadow_r,
                    5.0,
                ),
                Vec3::new(
                    scene.ball.pos.x + a1.cos() * shadow_r,
                    scene.ball.pos.y + a1.sin() * shadow_r,
                    5.0,
                ),
                ring_col,
            );
        }
    }

    fn push_car(&mut self, car: &CarSnapshot) {
        if car.occluded_ghost {
            // Spec §4: occluded opponents render as dotted wireframe ghost silhouettes
            // at their working-memory last-known pose.
            self.push_ghost_car_wireframe(car);
            return;
        }

        let (body_col, accent_col) = match car.team {
            Team::Blue => ([0.20, 0.52, 0.94, 1.0], [0.80, 0.90, 1.0, 1.0]),
            Team::Orange => ([0.95, 0.45, 0.16, 1.0], [1.0, 0.85, 0.65, 1.0]),
        };
        let dark_trim = [0.14, 0.15, 0.17, 1.0];

        // Main lower chassis (Octane hitbox ~118 x 84 x 36 uu; model matrix already applies RENDER_SCALE)
        let chassis_m = sim_to_render_model_matrix(car.pos, car.rot, Vec3::splat(1.0));
        self.push_box_xform(&chassis_m, Vec3::new(59.0, 38.0, 16.0), body_col);

        // Cabin canopy (offset slightly aft & up)
        let cabin_pos = car.pos + car.rot.mul_vec3(Vec3::new(-10.0, 0.0, 20.0));
        let cabin_m = sim_to_render_model_matrix(cabin_pos, car.rot, Vec3::splat(1.0));
        self.push_box_xform(&cabin_m, Vec3::new(28.0, 26.0, 12.0), accent_col);

        // Rear spoiler wing
        let wing_pos = car.pos + car.rot.mul_vec3(Vec3::new(-52.0, 0.0, 28.0));
        let wing_m = sim_to_render_model_matrix(wing_pos, car.rot, Vec3::splat(1.0));
        self.push_box_xform(&wing_m, Vec3::new(8.0, 40.0, 3.0), dark_trim);

        // Four wheels
        let wheel_offsets = [
            Vec3::new(38.0, 38.0, -8.0),
            Vec3::new(38.0, -38.0, -8.0),
            Vec3::new(-38.0, 38.0, -8.0),
            Vec3::new(-38.0, -38.0, -8.0),
        ];
        for off in wheel_offsets {
            let wp = car.pos + car.rot.mul_vec3(off);
            let wm = sim_to_render_model_matrix(wp, car.rot, Vec3::splat(1.0));
            self.push_box_xform(&wm, Vec3::new(15.0, 7.0, 15.0), dark_trim);
        }

        // Boost exhaust plume when boosting
        if car.boosting {
            let plume_pos = car.pos + car.rot.mul_vec3(Vec3::new(-86.0, 0.0, 4.0));
            let plume_m = sim_to_render_model_matrix(plume_pos, car.rot, Vec3::splat(1.0));
            let boost_col = [1.0, 0.82, 0.35, 1.0];
            self.push_box_xform(&plume_m, Vec3::new(34.0, 11.0, 11.0), boost_col);
        }
    }

    fn push_ghost_car_wireframe(&mut self, car: &CarSnapshot) {
        let hx = 59.0;
        let hy = 42.0;
        let hz = 22.0;
        let local = [
            Vec3::new(-hx, -hy, -hz),
            Vec3::new(hx, -hy, -hz),
            Vec3::new(hx, hy, -hz),
            Vec3::new(-hx, hy, -hz),
            Vec3::new(-hx, -hy, hz),
            Vec3::new(hx, -hy, hz),
            Vec3::new(hx, hy, hz),
            Vec3::new(-hx, hy, hz),
        ];
        let pts: Vec<Vec3> = local
            .iter()
            .map(|&l| car.pos + car.rot.mul_vec3(l))
            .collect();
        let edges = [
            (0, 1), (1, 2), (2, 3), (3, 0),
            (4, 5), (5, 6), (6, 7), (7, 4),
            (0, 4), (1, 5), (2, 6), (3, 7),
        ];
        let ghost_col = [0.85, 0.85, 0.85, 0.55];
        for (a, b) in edges {
            // Render dotted ghost edges (3 dashes per edge)
            for k in 0..3 {
                let t0 = k as f32 / 3.0;
                let t1 = t0 + 0.18;
                let p0 = pts[a] + (pts[b] - pts[a]) * t0;
                let p1 = pts[a] + (pts[b] - pts[a]) * t1;
                self.push_line_sim(p0, p1, ghost_col);
            }
        }
    }

    fn push_cognitive_overlays(&mut self, scene: &RenderSceneSnapshot) {
        // 1. 110° FOV Frustum Cone wireframe
        if scene.show_fov_cone
            && let Some(fov) = scene.resolved_fov_frustum()
        {
            let cone_col = [0.94, 0.96, 1.0, 0.52];
            let ring_col = [0.82, 0.85, 0.90, 0.28];
            for &c in &fov.corners {
                self.push_line_sim(fov.origin, c, cone_col);
            }
            for i in 0..4 {
                let a = fov.corners[i];
                let b = fov.corners[(i + 1) % 4];
                self.push_line_sim(a, b, cone_col);
                // Intermediate half-range frustum frame
                let ma = fov.origin + (a - fov.origin) * 0.5;
                let mb = fov.origin + (b - fov.origin) * 0.5;
                self.push_line_sim(ma, mb, ring_col);
            }
        }

        // 2. Analytical TOI Ball Arc (dashed trajectory + bounce crosshair)
        if scene.show_toi_arc && scene.toi_arc_points.len() >= 2 {
            let arc_col = [0.96, 0.96, 0.96, 0.82];
            for i in 0..(scene.toi_arc_points.len() - 1) {
                if i % 2 == 0 {
                    self.push_line_sim(scene.toi_arc_points[i], scene.toi_arc_points[i + 1], arc_col);
                }
            }
            if let Some(&impact) = scene.toi_arc_points.last() {
                let r = 80.0;
                let hit_col = [1.0, 1.0, 1.0, 0.92];
                self.push_line_sim(
                    impact + Vec3::new(-r, 0.0, 0.0),
                    impact + Vec3::new(r, 0.0, 0.0),
                    hit_col,
                );
                self.push_line_sim(
                    impact + Vec3::new(0.0, -r, 0.0),
                    impact + Vec3::new(0.0, r, 0.0),
                    hit_col,
                );
            }
        }

        // 3. Entity Cross-Attention Rays (opacity proportional to attention weight)
        if scene.show_attention_rays {
            for ray in &scene.attention_rays {
                let w = ray.weight.clamp(0.05, 1.0);
                let col = [0.45 + 0.55 * w, 0.82 * w + 0.18, 1.0, 0.20 + 0.75 * w];
                self.push_line_sim(ray.origin, ray.target, col);
                // Slight vertical offset parallel strand for strong top-attended rays
                if w >= 0.5 {
                    let lift = Vec3::new(0.0, 0.0, 10.0);
                    self.push_line_sim(ray.origin + lift, ray.target + lift, [col[0], col[1], col[2], col[3] * 0.65]);
                }
            }
        }
    }
}
