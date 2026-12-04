#![forbid(unsafe_code)]

//! 3D math, continuous-time semigroup helpers, deterministic Philox4x32-10 RNG,
//! `RLBot`<->thrive coordinate reflections, and Homo sapiens biological priors loader.

pub mod bio;
pub mod curve;
pub mod geom;
pub mod interop;
pub mod mat;
pub mod quat;
pub mod rng;
pub mod time;
pub mod vec;

pub use bio::BioPriors;
pub use curve::PiecewiseCurve;
pub use geom::{Aabb, Obb, Plane, Ray, Sphere};
pub use interop::{
    MIRROR_X_PAD_MAP, RL_TO_THRIVE_BOOST_PAD, rl_pyr_to_thrive_rot, rl_to_thrive_ang_vel,
    rl_to_thrive_vec, thrive_rot_to_rl_pyr, thrive_to_rl_ang_vel, thrive_to_rl_vec,
};
pub use mat::{Mat3, Mat4};
pub use quat::Quat;
pub use rng::{Philox4x32, SplitMix64};
pub use time::{SimTime, advance_ballistic_drag, exp_decay, exp_decay_f64, exp_so3};
pub use vec::{Vec2, Vec3, Vec4};

/// Scale factor converting Unreal Units (`uu`) into render meters (`100 uu = 1.0 render unit`).
pub const RENDER_SCALE: f32 = 0.01;

#[inline]
pub fn sim_to_render_pos(p: Vec3) -> Vec3 {
    Vec3::new(p.x * RENDER_SCALE, p.z * RENDER_SCALE, -p.y * RENDER_SCALE)
}

#[inline]
pub fn sim_to_render_dir(d: Vec3) -> Vec3 {
    Vec3::new(d.x, d.z, -d.y)
}

pub fn sim_to_render_model_matrix(pos: Vec3, rot: Mat3, scale_uu: Vec3) -> Mat4 {
    let fx = sim_to_render_dir(rot.col(0)) * (scale_uu.x * RENDER_SCALE);
    let fy = sim_to_render_dir(rot.col(1)) * (scale_uu.y * RENDER_SCALE);
    let fz = sim_to_render_dir(rot.col(2)) * (scale_uu.z * RENDER_SCALE);
    let t = sim_to_render_pos(pos);
    Mat4::from_cols(
        Vec4::new(fx.x, fx.y, fx.z, 0.0),
        Vec4::new(fy.x, fy.y, fy.z, 0.0),
        Vec4::new(fz.x, fz.y, fz.z, 0.0),
        Vec4::new(t.x, t.y, t.z, 1.0),
    )
}

pub fn world_to_screen(
    world_sim: Vec3,
    view_proj: &Mat4,
    viewport_width: f32,
    viewport_height: f32,
    dpi_scale: f32,
) -> Option<Vec2> {
    if !world_sim.is_finite()
        || viewport_width <= 0.0
        || viewport_height <= 0.0
        || dpi_scale <= 0.0
    {
        return None;
    }
    let r = sim_to_render_pos(world_sim);
    let clip = view_proj.mul_vec4(Vec4::new(r.x, r.y, r.z, 1.0));
    if !clip.is_finite() || clip.w <= 1e-4 {
        return None;
    }
    let inv_w = 1.0 / clip.w;
    let ndc_x = clip.x * inv_w;
    let ndc_y = clip.y * inv_w;
    let ndc_z = clip.z * inv_w;
    if !(0.0..=1.0).contains(&ndc_z) {
        return None;
    }
    let sx = (ndc_x * 0.5 + 0.5) * (viewport_width / dpi_scale);
    let sy = (1.0 - (ndc_y * 0.5 + 0.5)) * (viewport_height / dpi_scale);
    Some(Vec2::new(sx, sy))
}

#[inline]
pub fn clamp(v: f32, min: f32, max: f32) -> f32 {
    v.max(min).min(max)
}

#[inline]
pub fn lerp(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}

#[inline]
pub fn sign_nonzero(v: f32) -> f32 {
    if v >= 0.0 { 1.0 } else { -1.0 }
}
