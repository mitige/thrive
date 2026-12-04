#![forbid(unsafe_code)]

//! Self-contained 3D scene snapshot for `thrive-render` (ball, cars, camera,
//! monochrome/color toggle, and cognitive wireframe overlays).

use serde::{Deserialize, Serialize};
use thrive_math::{Mat3, Vec3};

/// Team affiliation for car shading and goal orientation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Team {
    Blue,
    Orange,
}

impl Team {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Blue => "blue",
            Self::Orange => "orange",
        }
    }
}

/// Ball kinematic snapshot in Unreal Units (Z-up, right-handed).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct BallSnapshot {
    pub pos: Vec3,
    pub vel: Vec3,
    pub rot: Mat3,
    pub radius: f32,
}

impl Default for BallSnapshot {
    fn default() -> Self {
        Self {
            pos: Vec3::new(0.0, 0.0, 92.75),
            vel: Vec3::ZERO,
            rot: Mat3::IDENTITY,
            radius: 92.75,
        }
    }
}

/// Car kinematic snapshot in Unreal Units (Z-up, right-handed).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CarSnapshot {
    pub id: u32,
    pub pos: Vec3,
    pub vel: Vec3,
    pub rot: Mat3,
    pub team: Team,
    pub boosting: bool,
    pub boost_amount: f32,
    /// When `true`, renders as a subtle translucent / dotted wireframe ghost
    /// representing an occluded opponent at its working-memory last-known pose.
    pub occluded_ghost: bool,
}

impl CarSnapshot {
    pub fn new(id: u32, pos: Vec3, yaw_rad: f32, team: Team) -> Self {
        Self {
            id,
            pos,
            vel: Vec3::ZERO,
            rot: Mat3::from_yaw(yaw_rad),
            team,
            boosting: false,
            boost_amount: 33.0,
            occluded_ghost: false,
        }
    }
}

/// Perspective camera pose in simulation coordinates (Z-up, Unreal Units).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CameraSnapshot {
    pub eye: Vec3,
    pub target: Vec3,
    pub up: Vec3,
    pub fov_deg: f32,
    pub near: f32,
    pub far: f32,
}

impl Default for CameraSnapshot {
    fn default() -> Self {
        Self {
            eye: Vec3::new(-2250.0, -3450.0, 1180.0),
            target: Vec3::new(0.0, 200.0, 320.0),
            up: Vec3::Z,
            fov_deg: 72.0,
            near: 0.5,
            far: 400.0,
        }
    }
}

/// 110° human-envelope FOV frustum wireframe corners (in simulation Unreal Units).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct FovFrustumSnapshot {
    pub origin: Vec3,
    /// Four far-plane corners ordered `[top_left, top_right, bottom_right, bottom_left]`.
    pub corners: [Vec3; 4],
}

impl FovFrustumSnapshot {
    /// Computes the 4 far-plane frustum corners from an ego car pose and FOV angle.
    pub fn from_pose(
        origin: Vec3,
        rot: Mat3,
        fov_deg: f32,
        aspect: f32,
        range_uu: f32,
    ) -> Self {
        let forward = rot.forward().normalized_or(Vec3::Y);
        let left = rot.left().normalized_or(-Vec3::X);
        let up = rot.up().normalized_or(Vec3::Z);

        let half_h_fov = (fov_deg.clamp(20.0, 150.0).to_radians()) * 0.5;
        let half_w = range_uu * half_h_fov.tan();
        let half_h = half_w / aspect.max(0.5);

        let far_center = origin + forward * range_uu;
        let tl = far_center + left * half_w + up * half_h;
        let tr = far_center - left * half_w + up * half_h;
        let br = far_center - left * half_w - up * half_h;
        let bl = far_center + left * half_w - up * half_h;

        Self {
            origin,
            corners: [tl, tr, br, bl],
        }
    }
}

/// Cross-attention ray from an ego car to a tracked entity with normalized weight `0..=1`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AttentionRay {
    pub origin: Vec3,
    pub target: Vec3,
    pub weight: f32,
    pub entity_label: String,
}

/// Complete self-contained scene snapshot consumed by [`crate::HeadlessRenderer`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RenderSceneSnapshot {
    pub ball: BallSnapshot,
    pub cars: Vec<CarSnapshot>,
    pub camera: CameraSnapshot,
    /// Strictly zero-chroma `OKLab` (`a = 0, b = 0`) monochrome shader when `true` (default).
    pub monochrome_mode: bool,
    /// Dark vs. light backdrop tone when in monochrome mode.
    pub dark_theme: bool,
    pub show_fov_cone: bool,
    pub show_toi_arc: bool,
    pub show_attention_rays: bool,
    /// Analytical closed-form ballistic trajectory points to the next bounce/impact instant.
    pub toi_arc_points: Vec<Vec3>,
    /// Explicit 110° FOV frustum wireframe; auto-derived from car 0 when `None`.
    pub fov_frustum: Option<FovFrustumSnapshot>,
    /// Entity cross-attention rays with weights in `[0, 1]`.
    pub attention_rays: Vec<AttentionRay>,
    pub arena_half_width: f32,
    pub arena_half_length: f32,
    pub arena_height: f32,
    pub goal_half_width: f32,
    pub goal_height: f32,
    pub goal_depth: f32,
}

impl Default for RenderSceneSnapshot {
    fn default() -> Self {
        Self::demo_match_scene()
    }
}

impl RenderSceneSnapshot {
    /// Computes an analytical ballistic trajectory arc under Rocket League gravity
    /// (`g = -650 uu/s²`) and linear drag (`k_d = 0.0305 s⁻¹`) up to the first floor,
    /// ceiling, or wall impact instant.
    pub fn compute_analytical_toi_arc(
        start_pos: Vec3,
        start_vel: Vec3,
        ball_radius: f32,
        half_w: f32,
        half_l: f32,
        ceiling_z: f32,
        max_time_s: f32,
        samples: usize,
    ) -> Vec<Vec3> {
        const GRAVITY_Z: f32 = -650.0;
        const DRAG: f32 = 0.0305;

        let n = samples.clamp(8, 128);
        let dt_max = max_time_s.clamp(0.1, 4.0);
        let mut pts = Vec::with_capacity(n + 1);
        pts.push(start_pos);

        let eval = |t: f32| -> Vec3 {
            let e = (-DRAG * t).exp();
            let inv_k = (1.0 - e) / DRAG;
            let px = start_pos.x + start_vel.x * inv_k;
            let py = start_pos.y + start_vel.y * inv_k;
            let v_term = GRAVITY_Z / DRAG;
            let pz = start_pos.z + (start_vel.z - v_term) * inv_k + v_term * t;
            Vec3::new(px, py, pz)
        };

        let min_z = ball_radius;
        let max_z = (ceiling_z - ball_radius).max(min_z + 10.0);
        let lim_x = (half_w - ball_radius).max(100.0);
        let lim_y = (half_l - ball_radius).max(100.0);

        for i in 1..=n {
            let t = dt_max * (i as f32 / n as f32);
            let p = eval(t);
            let hit = p.z <= min_z
                || p.z >= max_z
                || p.x.abs() >= lim_x
                || p.y.abs() >= lim_y;
            let clamped = Vec3::new(
                p.x.clamp(-lim_x, lim_x),
                p.y.clamp(-lim_y, lim_y),
                p.z.clamp(min_z, max_z),
            );
            pts.push(clamped);
            if hit && i >= 3 {
                break;
            }
        }
        pts
    }

    /// Resolves the active 110° FOV frustum: explicit override or auto-derived from ego car 0.
    pub fn resolved_fov_frustum(&self) -> Option<FovFrustumSnapshot> {
        if let Some(f) = self.fov_frustum {
            return Some(f);
        }
        let ego = self.cars.first()?;
        let eye = ego.pos + ego.rot.up() * 68.0 + ego.rot.forward() * 35.0;
        Some(FovFrustumSnapshot::from_pose(
            eye,
            ego.rot,
            110.0,
            16.0 / 9.0,
            2400.0,
        ))
    }

    /// Rich canonical 2v2 aerial transition scene with ball TOI arc, 110° FOV cone,
    /// occluded working-memory ghost car, and entity cross-attention rays.
    pub fn demo_match_scene() -> Self {
        let half_w = 4096.0;
        let half_l = 5120.0;
        let ceiling_z = 2044.0;

        let ball = BallSnapshot {
            pos: Vec3::new(240.0, 560.0, 620.0),
            vel: Vec3::new(-420.0, 980.0, 340.0),
            rot: Mat3::from_axis_angle(Vec3::new(0.3, 0.8, 0.5), 0.7),
            radius: 92.75,
        };

        let ego_pos = Vec3::new(-480.0, -1380.0, 17.5);
        let ego_fwd = (ball.pos - ego_pos).normalized_or(Vec3::Y);
        let ego_rot = Mat3::from_forward_up(Vec3::new(ego_fwd.x, ego_fwd.y, 0.08), Vec3::Z);

        let mate_pos = Vec3::new(1320.0, -2150.0, 17.5);
        let mate_rot = Mat3::from_yaw(1.38);

        let opp1_pos = Vec3::new(540.0, 1980.0, 17.5);
        let opp1_rot = Mat3::from_yaw(-1.75);

        let opp2_pos = Vec3::new(-1650.0, 2650.0, 17.5);
        let opp2_rot = Mat3::from_yaw(-1.15);

        let cars = vec![
            CarSnapshot {
                id: 0,
                pos: ego_pos,
                vel: ego_rot.forward() * 1420.0,
                rot: ego_rot,
                team: Team::Blue,
                boosting: true,
                boost_amount: 64.0,
                occluded_ghost: false,
            },
            CarSnapshot {
                id: 1,
                pos: mate_pos,
                vel: mate_rot.forward() * 980.0,
                rot: mate_rot,
                team: Team::Blue,
                boosting: false,
                boost_amount: 82.0,
                occluded_ghost: false,
            },
            CarSnapshot {
                id: 2,
                pos: opp1_pos,
                vel: opp1_rot.forward() * 1260.0,
                rot: opp1_rot,
                team: Team::Orange,
                boosting: true,
                boost_amount: 48.0,
                occluded_ghost: false,
            },
            CarSnapshot {
                id: 3,
                pos: opp2_pos,
                vel: opp2_rot.forward() * 760.0,
                rot: opp2_rot,
                team: Team::Orange,
                boosting: false,
                boost_amount: 91.0,
                occluded_ghost: true,
            },
        ];

        let toi_arc_points = Self::compute_analytical_toi_arc(
            ball.pos,
            ball.vel,
            ball.radius,
            half_w,
            half_l,
            ceiling_z,
            2.2,
            40,
        );

        let eye_origin = ego_pos + Vec3::new(0.0, 0.0, 74.0);
        let fov_frustum = Some(FovFrustumSnapshot::from_pose(
            eye_origin,
            ego_rot,
            110.0,
            16.0 / 9.0,
            2800.0,
        ));

        let attention_rays = vec![
            AttentionRay {
                origin: eye_origin,
                target: ball.pos,
                weight: 0.94,
                entity_label: "ball".into(),
            },
            AttentionRay {
                origin: eye_origin,
                target: opp1_pos + Vec3::new(0.0, 0.0, 40.0),
                weight: 0.62,
                entity_label: "opp 1".into(),
            },
            AttentionRay {
                origin: eye_origin,
                target: mate_pos + Vec3::new(0.0, 0.0, 40.0),
                weight: 0.44,
                entity_label: "mate".into(),
            },
            AttentionRay {
                origin: eye_origin,
                target: opp2_pos + Vec3::new(0.0, 0.0, 40.0),
                weight: 0.28,
                entity_label: "opp 2".into(),
            },
            AttentionRay {
                origin: eye_origin,
                target: Vec3::new(-3072.0, 0.0, 40.0),
                weight: 0.19,
                entity_label: "mid boost".into(),
            },
        ];

        Self {
            ball,
            cars,
            camera: CameraSnapshot {
                eye: Vec3::new(-1820.0, -3420.0, 1140.0),
                target: Vec3::new(80.0, 420.0, 320.0),
                up: Vec3::Z,
                fov_deg: 68.0,
                near: 0.5,
                far: 320.0,
            },
            monochrome_mode: true,
            dark_theme: true,
            show_fov_cone: true,
            show_toi_arc: true,
            show_attention_rays: true,
            toi_arc_points,
            fov_frustum,
            attention_rays,
            arena_half_width: half_w,
            arena_half_length: half_l,
            arena_height: ceiling_z,
            goal_half_width: 893.0,
            goal_height: 642.775,
            goal_depth: 880.0,
        }
    }

    /// Empty idle stadium view (kickoff formation, no overlays active).
    pub fn idle_stadium_scene() -> Self {
        let mut s = Self::demo_match_scene();
        s.ball = BallSnapshot::default();
        s.cars = vec![
            CarSnapshot::new(0, Vec3::new(-2048.0, -2560.0, 17.5), 0.78, Team::Blue),
            CarSnapshot::new(1, Vec3::new(2048.0, 2560.0, 17.5), -2.35, Team::Orange),
        ];
        s.toi_arc_points.clear();
        s.attention_rays.clear();
        s.fov_frustum = None;
        s.show_fov_cone = false;
        s.show_toi_arc = false;
        s.show_attention_rays = false;
        s
    }
}
