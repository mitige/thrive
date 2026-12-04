//! Exact 90-action `LookupAction` table, Rocket League <-> `thrive-sim` control conversion
//! (`pitch_thrive = -pitch_rl`), mode-consistent Boltzmann continuous equalization, and X-mirror
//! action reflection.

use serde::{Deserialize, Serialize};
use thrive_sim::CarControls;

/// Total number of discrete actions in the canonical `GigaLearn` / `RLGym` `LookupAction` table.
pub const NUM_LOOKUP_ACTIONS: usize = 90;
/// Number of ground rows (`0..24`) in `make_lookup_table_90()`; rows `24..90` are aerial.
pub const GROUND_ACTION_COUNT: usize = 24;

/// Decoding mode for 90-action discrete policy heads.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum ActionMode {
    /// Authentic trained 90-action `argmax` discrete policy (`{-1, 0, +1}`).
    #[default]
    DiscreteArgmax,
    /// Mode-consistent Boltzmann expected-value continuous analog projection.
    ContinuousEqualized,
}

/// Build the exact 90-entry `LookupAction` table (`[throttle, steer, pitch, yaw, roll, jump, boost, handbrake]`)
/// in native Rocket League / `RLGym` / `RLBot` convention (`pitch = -1` nose down / forward dodge).
pub fn make_lookup_table_90() -> [[f32; 8]; NUM_LOOKUP_ACTIONS] {
    let bins: [f32; 3] = [-1.0, 0.0, 1.0];
    let mut table = [[0.0_f32; 8]; NUM_LOOKUP_ACTIONS];
    let mut idx = 0usize;

    // Ground actions (24 rows)
    for &throttle in &bins {
        for &steer in &bins {
            for boost in [0u8, 1u8] {
                for handbrake in [0u8, 1u8] {
                    if boost == 1 && throttle != 1.0 {
                        continue;
                    }
                    let th_out = if throttle != 0.0 { throttle } else { boost as f32 };
                    table[idx] = [
                        th_out,
                        steer,
                        0.0,
                        steer,
                        0.0,
                        0.0,
                        boost as f32,
                        handbrake as f32,
                    ];
                    idx += 1;
                }
            }
        }
    }
    debug_assert_eq!(idx, GROUND_ACTION_COUNT);

    // Aerial actions (66 rows)
    for &pitch in &bins {
        for &yaw in &bins {
            for &roll in &bins {
                for jump in [0u8, 1u8] {
                    for boost in [0u8, 1u8] {
                        if jump == 1 && yaw != 0.0 {
                            continue;
                        }
                        if pitch == 0.0 && roll == 0.0 && jump == 0 {
                            continue;
                        }
                        let handbrake = if jump == 1 && (pitch != 0.0 || yaw != 0.0 || roll != 0.0) {
                            1.0
                        } else {
                            0.0
                        };
                        table[idx] = [
                            boost as f32,
                            yaw,
                            pitch,
                            yaw,
                            roll,
                            jump as f32,
                            boost as f32,
                            handbrake,
                        ];
                        idx += 1;
                    }
                }
            }
        }
    }
    debug_assert_eq!(idx, NUM_LOOKUP_ACTIONS);

    table
}

/// Convert an 8-float Rocket League / `RLBot` / `GigaLearn` action row
/// `[throttle, steer, pitch_rl, yaw, roll, jump, boost, handbrake]` into `thrive-sim` `CarControls`.
///
/// Sign parity (`thrive-sim` matches `despair-physics`):
/// - `throttle`, `steer`, `yaw`, `roll`: identical (`+1` = forward / right / yaw-right / roll-right).
/// - `pitch`: `pitch_thrive = -pitch_rl` (`-1` RL nose-down / forward-dodge -> `+1` thrive).
#[inline]
pub fn action_row_to_controls(row: [f32; 8]) -> CarControls {
    let clamp_axis = |v: f32| if v.is_finite() { v.clamp(-1.0, 1.0) } else { 0.0 };
    CarControls {
        throttle: clamp_axis(row[0]),
        steer: clamp_axis(row[1]),
        pitch: clamp_axis(-row[2]),
        yaw: clamp_axis(row[3]),
        roll: clamp_axis(row[4]),
        jump: row[5] > 0.5,
        boost: row[6] > 0.5,
        handbrake: row[7] > 0.5,
    }
}

/// Convert `thrive-sim` `CarControls` back into native `RLBot` 8-float action convention
/// (`pitch_rl = -pitch_thrive`).
#[inline]
pub fn controls_to_rl_action_row(ctrl: CarControls) -> [f32; 8] {
    let c = ctrl.sanitized();
    [
        c.throttle,
        c.steer,
        -c.pitch,
        c.yaw,
        c.roll,
        if c.jump { 1.0 } else { 0.0 },
        if c.boost { 1.0 } else { 0.0 },
        if c.handbrake { 1.0 } else { 0.0 },
    ]
}

/// Convert `thrive-sim` `CarControls` into a flat 8-float array in native `thrive` sign convention
/// (`[throttle, steer, pitch_thrive, yaw, roll, jump, boost, handbrake]`).
#[inline]
pub fn controls_to_thrive_array(ctrl: CarControls) -> [f32; 8] {
    let c = ctrl.sanitized();
    [
        c.throttle,
        c.steer,
        c.pitch,
        c.yaw,
        c.roll,
        if c.jump { 1.0 } else { 0.0 },
        if c.boost { 1.0 } else { 0.0 },
        if c.handbrake { 1.0 } else { 0.0 },
    ]
}

/// Equivariantly un-mirror an 8-float RL action row across X (`steer, yaw, roll` negated).
#[inline]
pub fn unmirror_action_x(mut row: [f32; 8], mirror_x: bool) -> [f32; 8] {
    if mirror_x {
        row[1] = -row[1];
        row[3] = -row[3];
        row[4] = -row[4];
    }
    row
}

/// Deterministic discrete `argmax` decode of 90-action logits.
/// Returns `(best_idx, discrete_row, top1_softmax_confidence)`.
pub fn decode_discrete_logits(
    logits: &[f32; NUM_LOOKUP_ACTIONS],
    lookup_table: &[[f32; 8]; NUM_LOOKUP_ACTIONS],
) -> (usize, [f32; 8], f32) {
    let mut max_logit = f32::NEG_INFINITY;
    let mut best_idx = 0usize;
    for (a, &l) in logits.iter().enumerate() {
        let v = if l.is_finite() { l } else { f32::NEG_INFINITY };
        if v > max_logit {
            max_logit = v;
            best_idx = a;
        }
    }
    if !max_logit.is_finite() {
        return (0, lookup_table[0], 0.0);
    }
    let mut exp_sum = 0.0_f32;
    for &l in logits {
        if l.is_finite() {
            exp_sum += (l - max_logit).exp();
        }
    }
    let confidence = (1.0 / exp_sum.max(1e-6)).clamp(0.0, 1.0);
    (best_idx, lookup_table[best_idx], confidence)
}

/// Mode-consistent Boltzmann expected-value continuous equalization over the 90-action table.
///
/// Conditions on the winning discrete control mode (ground vs aerial, jump, boost, handbrake)
/// while smoothing the 5 analog axes across neighboring actions and preserving the directional
/// dodge deadzone (`>= 0.78`) during flips.
/// Returns `(best_idx, discrete_row_for_obs, continuous_equalized_row, top1_confidence)`.
pub fn decode_continuous_action(
    logits: &[f32; NUM_LOOKUP_ACTIONS],
    lookup_table: &[[f32; 8]; NUM_LOOKUP_ACTIONS],
    temperature: f32,
) -> (usize, [f32; 8], [f32; 8], f32) {
    let (best_idx, best_row, confidence) = decode_discrete_logits(logits, lookup_table);
    let max_logit = logits[best_idx];
    if !max_logit.is_finite() {
        return (0, lookup_table[0], lookup_table[0], 0.0);
    }

    let temp = temperature.clamp(0.25, 2.5);
    let inv_temp = 1.0 / temp;

    let mut weights = [0.0_f32; NUM_LOOKUP_ACTIONS];
    let mut z = 0.0_f32;
    for (a, &l) in logits.iter().enumerate() {
        if l.is_finite() {
            let w = ((l - max_logit) * inv_temp).exp();
            weights[a] = w;
            z += w;
        }
    }
    let inv_z = 1.0 / z.max(1e-6);
    for w in &mut weights {
        *w *= inv_z;
    }

    let threshold = weights[best_idx] * 0.08;
    let best_is_aerial = best_idx >= GROUND_ACTION_COUNT;
    let best_jump = best_row[5] > 0.5;
    let best_boost = best_row[6] > 0.5;
    let best_handbrake = best_row[7] > 0.5;

    let mut mode_weight_sum = 0.0_f32;
    let mut axes = [0.0_f32; 5];

    for (j, &p) in weights.iter().enumerate() {
        if p < threshold {
            continue;
        }
        let is_aerial = j >= GROUND_ACTION_COUNT;
        let row = lookup_table[j];
        if is_aerial != best_is_aerial
            || (row[5] > 0.5) != best_jump
            || (row[6] > 0.5) != best_boost
            || (row[7] > 0.5) != best_handbrake
        {
            continue;
        }
        mode_weight_sum += p;
        for d in 0..5 {
            axes[d] += p * row[d];
        }
    }

    let mut cont = best_row;
    if mode_weight_sum > 1e-6 {
        let inv_m = 1.0 / mode_weight_sum;
        for d in 0..5 {
            let v = axes[d] * inv_m;
            cont[d] = if v.is_finite() {
                v.clamp(-1.0, 1.0)
            } else {
                best_row[d]
            };
        }
    }

    // Preserve forward throttle when boosting on the ground
    if !best_is_aerial && best_boost && best_row[0] > 0.5 {
        cont[0] = cont[0].max(0.85);
    }

    // Preserve Rocket League dodge deadzone (>= 0.50) during directional flips
    if best_jump {
        let best_dir_mag = (best_row[2] * best_row[2]
            + best_row[3] * best_row[3]
            + best_row[4] * best_row[4])
            .sqrt();
        if best_dir_mag > 0.5 {
            let mag = (cont[2] * cont[2] + cont[3] * cont[3] + cont[4] * cont[4]).sqrt();
            if mag < 0.78 {
                if mag > 0.12 {
                    let scale = 0.78 / mag;
                    cont[2] = (cont[2] * scale).clamp(-1.0, 1.0);
                    cont[3] = (cont[3] * scale).clamp(-1.0, 1.0);
                    cont[4] = (cont[4] * scale).clamp(-1.0, 1.0);
                } else {
                    cont[2] = best_row[2];
                    cont[3] = best_row[3];
                    cont[4] = best_row[4];
                }
            }
        }
    }

    cont[5] = best_row[5];
    cont[6] = best_row[6];
    cont[7] = best_row[7];

    (best_idx, best_row, cont, confidence)
}
