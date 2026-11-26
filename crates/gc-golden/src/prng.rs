//! Deterministic seeded PRNGs (`XorShift64*` and `PCG32`) and synthetic
//! tensor generators (with 40x outlier stress values, exact zeros, and saturation bounds).

use gc_types::f32_to_bf16_rne;

/// Deterministic XorShift64* PRNG (non-zero state).
#[derive(Clone, Debug)]
pub struct XorShift64Star {
    state: u64,
}

impl XorShift64Star {
    pub fn new(seed: u64) -> Self {
        let state = if seed == 0 {
            0x9e37_79b9_7f4a_7c15
        } else {
            seed ^ 0x9e37_79b9_7f4a_7c15
        };
        Self { state }
    }

    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        let mut x = self.state;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.state = x;
        x.wrapping_mul(0x2545_f491_4f6c_dd1d)
    }

    #[inline]
    pub fn next_u32(&mut self) -> u32 {
        (self.next_u64() >> 32) as u32
    }

    /// Uniform f32 in `[-0.5, 0.5)`.
    #[inline]
    pub fn next_f32_centered(&mut self) -> f32 {
        let bits = (self.next_u64() >> 40) as f32;
        bits / ((1u64 << 24) as f32) - 0.5
    }

    /// Uniform f32 in `[lo, hi)`.
    #[inline]
    pub fn next_f32_range(&mut self, lo: f32, hi: f32) -> f32 {
        let u = ((self.next_u64() >> 40) as f32) / ((1u64 << 24) as f32);
        lo + u * (hi - lo)
    }

    /// Generates BF16 synthetic values including 40x outliers, exact zeros, and saturation bounds.
    pub fn gen_stress_bf16(&mut self, len: usize, base_scale: f32, sat_bound: f32) -> Vec<u16> {
        let mut out = Vec::with_capacity(len);
        for i in 0..len {
            let v = if i % 97 == 0 && i > 0 {
                // 40x outlier stress value (matching formats.rs stress pattern)
                self.next_f32_centered() * base_scale * 40.0
            } else if i % 41 == 0 {
                // Exact zero
                0.0
            } else if i % 131 == 0 && sat_bound > 0.0 {
                // Saturation bound stress (+sat or -sat)
                if (self.next_u32() & 1) == 0 {
                    sat_bound
                } else {
                    -sat_bound
                }
            } else {
                self.next_f32_centered() * base_scale
            };
            out.push(f32_to_bf16_rne(v));
        }
        out
    }

    /// Generates FP32 synthetic values with optional 40x outliers and exact zeros.
    pub fn gen_stress_f32(&mut self, len: usize, base_scale: f32) -> Vec<f32> {
        let mut out = Vec::with_capacity(len);
        for i in 0..len {
            let v = if i % 97 == 0 && i > 0 {
                self.next_f32_centered() * base_scale * 40.0
            } else if i % 41 == 0 {
                0.0
            } else {
                self.next_f32_centered() * base_scale
            };
            out.push(v);
        }
        out
    }
}

/// Deterministic PCG32 (XSH-RR) PRNG.
#[derive(Clone, Debug)]
pub struct Pcg32 {
    state: u64,
    inc: u64,
}

impl Pcg32 {
    pub fn new(seed: u64, stream: u64) -> Self {
        let mut rng = Self {
            state: 0,
            inc: (stream << 1) | 1,
        };
        let _ = rng.next_u32();
        rng.state = rng.state.wrapping_add(seed);
        let _ = rng.next_u32();
        rng
    }

    #[inline]
    pub fn next_u32(&mut self) -> u32 {
        let old = self.state;
        self.state = old
            .wrapping_mul(6364_1362_2384_6793_005)
            .wrapping_add(self.inc);
        let xorshifted = (((old >> 18) ^ old) >> 27) as u32;
        let rot = (old >> 59) as u32;
        xorshifted.rotate_right(rot)
    }

    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        let hi = self.next_u32() as u64;
        let lo = self.next_u32() as u64;
        (hi << 32) | lo
    }
}

/// Deterministic 64-bit FNV-1a checksum for manifest verification.
pub fn fnv1a_64(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}
