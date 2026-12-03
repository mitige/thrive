//! Deterministic counter-based Philox4x32-10 RNG (bit-exact with CUDA kernels)
//! and `SplitMix64` seeding RNG (used for `Persona` and test harnesses).

use core::f32::consts::TAU;

/// `SplitMix64` deterministic PRNG for `Persona` and stream seeding.
#[derive(Debug, Clone, Copy)]
pub struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    #[inline]
    pub const fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    #[inline]
    pub fn next_f32(&mut self) -> f32 {
        // Uniform in (0, 1]
        let u = (self.next_u64() >> 40) as u32;
        ((u as f32) + 0.5) * (1.0 / 16_777_216.0)
    }

    #[inline]
    pub fn next_f64(&mut self) -> f64 {
        let u = self.next_u64() >> 11;
        (u as f64 + 0.5) * (1.0 / ((1u64 << 53) as f64))
    }

    #[inline]
    pub fn next_normal_f32(&mut self) -> f32 {
        let u1 = self.next_f32().max(1e-7);
        let u2 = self.next_f32();
        (-2.0 * u1.ln()).sqrt() * (TAU * u2).cos()
    }
}

/// Counter-based Philox4x32-10 RNG matching CUDA `eggroll_es.cu` / `vision_motor.cu` bit-for-bit.
#[derive(Debug, Clone, Copy)]
pub struct Philox4x32;

const PHILOX_M4X32_0: u64 = 0xD251_1F53;
const PHILOX_M4X32_1: u64 = 0xCD9E_8D57;
const PHILOX_W32_0: u32 = 0x9E37_79B9;
const PHILOX_W32_1: u32 = 0xBB67_AE85;

impl Philox4x32 {
    #[inline]
    pub fn round(ctr: [u32; 4], key: [u32; 2]) -> [u32; 4] {
        let p0 = (ctr[0] as u64).wrapping_mul(PHILOX_M4X32_0);
        let p1 = (ctr[2] as u64).wrapping_mul(PHILOX_M4X32_1);
        let lo0 = p0 as u32;
        let hi0 = (p0 >> 32) as u32;
        let lo1 = p1 as u32;
        let hi1 = (p1 >> 32) as u32;
        [hi1 ^ ctr[1] ^ key[0], lo1, hi0 ^ ctr[3] ^ key[1], lo0]
    }

    #[inline]
    pub fn generate(mut ctr: [u32; 4], mut key: [u32; 2]) -> [u32; 4] {
        for _ in 0..10 {
            ctr = Self::round(ctr, key);
            key[0] = key[0].wrapping_add(PHILOX_W32_0);
            key[1] = key[1].wrapping_add(PHILOX_W32_1);
        }
        ctr
    }

    /// Generate 4 independent standard normal floats `N(0, 1)` via Box-Muller from `(seed, index)`.
    #[inline]
    pub fn normals4(seed: u64, index: u64) -> [f32; 4] {
        let key = [seed as u32, (seed >> 32) as u32];
        let ctr = [index as u32, (index >> 32) as u32, 0xA5A5_5A5A, 0x3C3C_C3C3];
        let r = Self::generate(ctr, key);
        let to_u = |x: u32| ((x >> 8) as f32 + 0.5) * (1.0 / 16_777_216.0);
        let u0 = to_u(r[0]).max(1e-7);
        let u1 = to_u(r[1]);
        let u2 = to_u(r[2]).max(1e-7);
        let u3 = to_u(r[3]);
        let mag0 = (-2.0 * u0.ln()).sqrt();
        let (s0, c0) = (TAU * u1).sin_cos();
        let mag1 = (-2.0 * u2.ln()).sqrt();
        let (s1, c1) = (TAU * u3).sin_cos();
        [mag0 * c0, mag0 * s0, mag1 * c1, mag1 * s1]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn philox_normals_have_zero_mean_unit_variance() {
        let mut sum = 0.0f64;
        let mut sq = 0.0f64;
        let n = 10_000u64;
        for i in 0..n {
            for v in Philox4x32::normals4(0x1234_5678_9ABC_DEF0, i) {
                assert!(v.is_finite());
                sum += v as f64;
                sq += (v as f64) * (v as f64);
            }
        }
        let total = (n * 4) as f64;
        let mean = sum / total;
        let var = sq / total - mean * mean;
        assert!(mean.abs() < 0.03, "mean={mean}");
        assert!((var - 1.0).abs() < 0.05, "var={var}");
    }
}
