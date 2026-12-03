//! `HybridActionIntent` (5 continuous + 3 binary + 3 active vision + 1 unrewarded veto)
//! and exact action masking (`boost` masked strictly LAST fixing `Kairo++` bug; `jump` masked
//! when airborne & `!can_flip` & not roof-stuck).

use serde::{Deserialize, Serialize};
use thrive_math::clamp;
use thrive_sim::{CarControls, CarState};

/// Full 12-channel hybrid action intent emitted by `thrive-brain` (`Spec 05 §3.2`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct HybridActionIntent {
    // 5 continuous analog targets in [-1.0, 1.0]
    pub throttle: f32,
    pub steer: f32,
    pub pitch: f32,
    pub yaw: f32,
    pub roll: f32,

    // 3 binary car actions
    pub jump: bool,
    pub boost: bool,
    pub handbrake: bool,

    // 3 active-vision controls
    pub ball_cam_toggle: bool,
    pub swivel_x: f32,
    pub look_back: bool,

    // 1 unrewarded cognitive veto ("free won't", Spec 03)
    pub veto: bool,
}

impl HybridActionIntent {
    #[inline]
    pub fn sanitized(self) -> Self {
        let clean = |v: f32| if v.is_finite() { clamp(v, -1.0, 1.0) } else { 0.0 };
        Self {
            throttle: clean(self.throttle),
            steer: clean(self.steer),
            pitch: clean(self.pitch),
            yaw: clean(self.yaw),
            roll: clean(self.roll),
            jump: self.jump,
            boost: self.boost,
            handbrake: self.handbrake,
            ball_cam_toggle: self.ball_cam_toggle,
            swivel_x: clean(self.swivel_x),
            look_back: self.look_back,
            veto: self.veto,
        }
    }

    #[inline]
    pub fn analog_array(&self) -> [f32; 5] {
        [self.throttle, self.steer, self.pitch, self.yaw, self.roll]
    }

    #[inline]
    pub fn binary_array(&self) -> [bool; 3] {
        [self.jump, self.boost, self.handbrake]
    }

    #[inline]
    pub fn to_car_controls(&self) -> CarControls {
        let s = self.sanitized();
        CarControls {
            throttle: s.throttle,
            steer: s.steer,
            pitch: s.pitch,
            yaw: s.yaw,
            roll: s.roll,
            jump: s.jump,
            boost: s.boost,
            handbrake: s.handbrake,
        }
    }
}

/// Valid-action mask derived directly from live car kinematics (`Spec 05 §3.2`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ActionMask {
    pub allow_jump: bool,
    pub allow_boost: bool,
    pub allow_handbrake: bool,
}

/// Detect whether the car is turtled on its roof or side on the floor (auto-flip eligible),
/// matching `thrive-sim/src/car.rs` lines 518-530.
pub fn is_roof_stuck(car: &CarState) -> bool {
    let obb = car.obb();
    let eff_z = obb.rot.col(0).z.abs() * obb.half_extents.x
        + obb.rot.col(1).z.abs() * obb.half_extents.y
        + obb.rot.col(2).z.abs() * obb.half_extents.z;
    !car.on_ground
        && !car.is_flipping
        && car.up().z < 0.08
        && obb.center.z <= eff_z + 4.5
        && car.vel.z.abs() < 45.0
}

impl ActionMask {
    /// Compute exact legal action mask for `car`:
    /// - `jump` is masked out when airborne, `!car.can_flip`, and not roof-stuck.
    /// - `boost` is masked out when `car.boost <= 0.05`.
    pub fn from_car(car: &CarState) -> Self {
        let allow_jump = car.on_ground || car.can_flip || is_roof_stuck(car);
        let allow_boost = car.boost > 0.05;
        Self {
            allow_jump,
            allow_boost,
            allow_handbrake: true,
        }
    }
}

/// Apply exact action masking to [`CarControls`] with **`boost` masked strictly LAST**
/// (fixing the `Kairo++` post-mask boost override bug!).
#[inline]
pub fn apply_action_mask(controls: &mut CarControls, car: &CarState) {
    let mask = ActionMask::from_car(car);
    if !mask.allow_jump {
        controls.jump = false;
    }
    if !mask.allow_handbrake {
        controls.handbrake = false;
    }
    // Strictly LAST: never allow boost when car.boost <= 0.05!
    if !mask.allow_boost || car.boost <= 0.05 {
        controls.boost = false;
    }
}

/// Apply exact action masking directly to [`HybridActionIntent`] (`boost` strictly LAST).
#[inline]
pub fn apply_intent_mask(intent: &mut HybridActionIntent, car: &CarState) {
    let mask = ActionMask::from_car(car);
    if !mask.allow_jump {
        intent.jump = false;
    }
    if !mask.allow_handbrake {
        intent.handbrake = false;
    }
    // Strictly LAST: never allow boost when car.boost <= 0.05!
    if !mask.allow_boost || car.boost <= 0.05 {
        intent.boost = false;
    }
}
