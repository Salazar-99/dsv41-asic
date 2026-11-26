//! Leaf operator CPU reference math for `gcore` / `gchiplet` / `gchip`.
//!
//! Bit-exact codecs and numerical formulas cross-checked against `gc-types`, `SPEC.md`,
//! `formats.rs`, `kv_fp4.cu`, `hcepi.cuh`, `attn.cu`, `route.cuh`, and `vision.cu`.

use gc_types::{
    bf16_to_f32, e2m1_to_f32, e4m3_to_f32, e8m0_to_f32, f32_to_bf16_rne, f32_to_e2m1_rne,
    f32_to_e4m3_rne, round_scale_e8m0, BLOCK_K, HC_MULT,
};

// ============================================================================
// 1. Exact Fixed-Point Helpers for Block-32 MXU Dot Products (SPEC §3.2)
// ============================================================================

/// Exact signed integer representation of `e2m1` in units of `2^-1` (i.e. value * 2).
/// Magnitudes `{0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0}` -> `{0, 1, 2, 3, 4, 6, 8, 12}`.
#[inline]
fn e2m1_to_fixed_2x(nibble: u8) -> i32 {
    const LUT: [i32; 8] = [0, 1, 2, 3, 4, 6, 8, 12];
    let m = LUT[(nibble & 0x7) as usize];
    if (nibble & 0x8) != 0 {
        -m
    } else {
        m
    }
}

/// Exact signed integer representation of finite `e4m3` in units of `2^-9` (i.e. value * 512).
/// Returns `None` iff `b` is `NaN` (`0x7F` or `0xFF`).
#[inline]
fn e4m3_to_fixed_512x(b: u8) -> Option<i32> {
    let e = ((b >> 3) & 0xf) as u32;
    let m = (b & 0x7) as i32;
    if e == 0xf && m == 7 {
        return None;
    }
    // Subnormal (e==0): m * 2^-9 -> m
    // Normal (e>=1): (8 + m) * 2^(e - 10) -> (8 + m) << (e - 1)
    let mag = if e == 0 { m } else { (8 + m) << (e - 1) };
    Some(if (b & 0x80) != 0 { -mag } else { mag })
}

/// Scales an exact integer sum by `2^(scale_w + scale_x - 254 + fixed_shift)` into FP32.
#[inline]
fn scale_fixed_sum(sum: i64, scale_w: u8, scale_x: u8, fixed_shift: i32) -> f32 {
    if sum == 0 {
        return 0.0;
    }
    let exp = (scale_w as i32) + (scale_x as i32) - 254 + fixed_shift;
    // Use f64 ldexp-style scaling to avoid intermediate underflow/overflow before final FP32 cast.
    let mut val = sum as f64;
    // Clamp step-wise powers of 2 within IEEE-754 f64 range.
    let mut rem = exp;
    while rem > 512 {
        val *= 2f64.powi(512);
        rem -= 512;
    }
    while rem < -512 {
        val *= 2f64.powi(-512);
        rem += 512;
    }
    (val * 2f64.powi(rem)) as f32
}

/// Block-32 `MXFP4 (E2M1) x FP8 (E4M3)` dot product with shared `E8M0` scales.
///
/// `w_packed` holds 32 E2M1 nibbles packed two per byte: low nibble = even lane `2*i`,
/// high nibble = odd lane `2*i+1`.
/// Per SPEC §3.2: exact signed integer products are summed across all 32 lanes,
/// scaled once by `2^(scale_w + scale_x - 254)`, and accumulated into FP32 `acc`.
pub fn mxu_dot32_mxfp4_fp8(
    w_packed: &[u8; 16],
    w_scale: u8,
    x_fp8: &[u8; BLOCK_K],
    x_scale: u8,
    acc: f32,
) -> f32 {
    let mut sum: i64 = 0;
    for i in 0..BLOCK_K {
        let byte = w_packed[i >> 1];
        let nibble = if (i & 1) == 0 { byte & 0xf } else { byte >> 4 };
        let wi = e2m1_to_fixed_2x(nibble) as i64;
        let xi = match e4m3_to_fixed_512x(x_fp8[i]) {
            Some(v) => v as i64,
            None => return f32::NAN,
        };
        sum += wi * xi;
    }
    // wi is scaled by 2^1, xi by 2^9 -> product scaled by 2^10, so shift by -10.
    let block_val = scale_fixed_sum(sum, w_scale, x_scale, -10);
    acc + block_val
}

/// Convenience overload taking unpacked E2M1 nibbles (`[u8; 32]`).
pub fn mxu_dot32_mxfp4_fp8_nibbles(
    w_nibbles: &[u8; BLOCK_K],
    w_scale: u8,
    x_fp8: &[u8; BLOCK_K],
    x_scale: u8,
    acc: f32,
) -> f32 {
    let mut packed = [0u8; 16];
    for i in 0..16 {
        packed[i] = (w_nibbles[2 * i] & 0xf) | ((w_nibbles[2 * i + 1] & 0xf) << 4);
    }
    mxu_dot32_mxfp4_fp8(&packed, w_scale, x_fp8, x_scale, acc)
}

/// Block-32 `FP8 (E4M3) x FP8 (E4M3)` dot product with shared `E8M0` scales.
///
/// Per SPEC §3.2: exact signed integer products are summed across all 32 lanes,
/// scaled once by `2^(scale_w + scale_x - 254)`, and accumulated into FP32 `acc`.
pub fn mxu_dot32_fp8_fp8(
    w_fp8: &[u8; BLOCK_K],
    w_scale: u8,
    x_fp8: &[u8; BLOCK_K],
    x_scale: u8,
    acc: f32,
) -> f32 {
    let mut sum: i64 = 0;
    for i in 0..BLOCK_K {
        let wi = match e4m3_to_fixed_512x(w_fp8[i]) {
            Some(v) => v as i64,
            None => return f32::NAN,
        };
        let xi = match e4m3_to_fixed_512x(x_fp8[i]) {
            Some(v) => v as i64,
            None => return f32::NAN,
        };
        sum += wi * xi;
    }
    // wi is scaled by 2^9, xi by 2^9 -> product scaled by 2^18, so shift by -18.
    let block_val = scale_fixed_sum(sum, w_scale, x_scale, -18);
    acc + block_val
}

/// Block-32 `BF16 x BF16` dot product accumulated into FP32 `acc`.
pub fn mxu_dot32_bf16_bf16(w_bf16: &[u16; BLOCK_K], x_bf16: &[u16; BLOCK_K], acc: f32) -> f32 {
    let mut sum = 0.0f32;
    for i in 0..BLOCK_K {
        sum += bf16_to_f32(w_bf16[i]) * bf16_to_f32(x_bf16[i]);
    }
    acc + sum
}

/// Quantizes a single 32-element BF16 vector into `(32 x E4M3, 1 x E8M0)` block-32 FP8.
pub fn quant_fp8_vec32(x_bf16: &[u16; BLOCK_K]) -> ([u8; BLOCK_K], u8) {
    let mut amax = 0.0f32;
    let mut vals = [0.0f32; BLOCK_K];
    for i in 0..BLOCK_K {
        let v = bf16_to_f32(x_bf16[i]);
        vals[i] = v;
        amax = amax.max(v.abs());
    }
    let scale_byte = round_scale_e8m0(amax, 1.0 / 448.0);
    let inv = 1.0 / e8m0_to_f32(scale_byte);
    let mut q = [0u8; BLOCK_K];
    for i in 0..BLOCK_K {
        q[i] = f32_to_e4m3_rne(vals[i] * inv);
    }
    (q, scale_byte)
}

/// Quantizes a single 32-element BF16 vector into `(16B packed E2M1, 1 x E8M0)` MXFP4.
pub fn quant_mxfp4_vec32(w_bf16: &[u16; BLOCK_K]) -> ([u8; 16], u8) {
    let mut amax = 0.0f32;
    let mut vals = [0.0f32; BLOCK_K];
    for i in 0..BLOCK_K {
        let v = bf16_to_f32(w_bf16[i]);
        vals[i] = v;
        amax = amax.max(v.abs());
    }
    let scale_byte = round_scale_e8m0(amax, 1.0 / 6.0);
    let inv = 1.0 / e8m0_to_f32(scale_byte);
    let mut packed = [0u8; 16];
    for i in 0..16 {
        let c0 = f32_to_e2m1_rne(vals[2 * i] * inv);
        let c1 = f32_to_e2m1_rne(vals[2 * i + 1] * inv);
        packed[i] = (c0 & 0xf) | ((c1 & 0xf) << 4);
    }
    (packed, scale_byte)
}

/// 2D `32x32`-block FP8 weight quantizer matching `deepseek-ultrafast/crates/model/src/formats.rs`.
///
/// Requires `n % 32 == 0`, `k % 32 == 0`, and `w_bf16.len() == n * k`.
/// Returns `(q_e4m3 [n * k], scales_e8m0 [(n / 32) * (k / 32)])`.
pub fn quant_fp8_b32(w_bf16: &[u16], n: usize, k: usize) -> (Vec<u8>, Vec<u8>) {
    assert!(
        n % BLOCK_K == 0 && k % BLOCK_K == 0 && w_bf16.len() == n * k,
        "quant_fp8_b32 requires n and k multiples of 32"
    );
    let nb = n / BLOCK_K;
    let kb = k / BLOCK_K;
    let mut q = vec![0u8; n * k];
    let mut sc = vec![0u8; nb * kb];

    for rb in 0..nb {
        for cb in 0..kb {
            let mut amax = 0.0f32;
            for r in 0..BLOCK_K {
                let row_off = (rb * BLOCK_K + r) * k + cb * BLOCK_K;
                for c in 0..BLOCK_K {
                    amax = amax.max(bf16_to_f32(w_bf16[row_off + c]).abs());
                }
            }
            let scale_byte = round_scale_e8m0(amax, 1.0 / 448.0);
            sc[rb * kb + cb] = scale_byte;
            let inv = 1.0 / e8m0_to_f32(scale_byte);
            for r in 0..BLOCK_K {
                let row_off = (rb * BLOCK_K + r) * k + cb * BLOCK_K;
                for c in 0..BLOCK_K {
                    let v = bf16_to_f32(w_bf16[row_off + c]);
                    q[row_off + c] = f32_to_e4m3_rne(v * inv);
                }
            }
        }
    }
    (q, sc)
}

// ============================================================================
// 2. KV Cache FP4 Codec (Bit-exact to `kv_fp4.cu`)
// ============================================================================

/// KV FP4 group & scale format matching `gc_pkg::kv_fp4_mode_e`.
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KvFp4Mode {
    /// Group size G=32 with E8M0 power-of-2 shared scale.
    Grp32E8m0 = 0,
    /// Group size G=16 with E4M3 shared scale.
    Grp16E4m3 = 1,
}

impl KvFp4Mode {
    #[inline]
    pub const fn group_size(self) -> usize {
        match self {
            KvFp4Mode::Grp32E8m0 => 32,
            KvFp4Mode::Grp16E4m3 => 16,
        }
    }
}

/// Packs BF16 KV cache activations into E2M1 nibbles + per-group scales (`G=32 E8M0` or `G=16 E4M3`).
///
/// Mirrors `kv_fp4.cu::offload_pack<G>` bit-for-bit.
/// Returns `(packed_data [(n+1)/2], scales [(n+G-1)/G], all_valid)`.
pub fn kv_fp4_pack(src_bf16: &[u16], mode: KvFp4Mode) -> (Vec<u8>, Vec<u8>, bool) {
    let n = src_bf16.len();
    let g = mode.group_size();
    let n_groups = n.div_ceil(g);
    let mut data = vec![0u8; n.div_ceil(2)];
    let mut scales = vec![0u8; n_groups];
    let mut all_valid = true;

    let max_bf16_f32 = f32::from_bits(0x7f7f_0000);

    for grp in 0..n_groups {
        let base = grp * g;
        let end = (base + g).min(n);
        let mut amax = 0.0f32;
        for &bits in &src_bf16[base..end] {
            let x = bf16_to_f32(bits);
            let ax = x.abs();
            if !x.is_finite() || (mode == KvFp4Mode::Grp16E4m3 && ax > 2688.0) {
                all_valid = false;
            }
            if ax > amax {
                amax = ax;
            }
        }

        let (scale_byte, scale) = match mode {
            KvFp4Mode::Grp16E4m3 => {
                let amax_clamped = amax.max(6.0 / 512.0);
                let mut sb = f32_to_e4m3_rne(amax_clamped / 6.0);
                let mut sc = e4m3_to_f32(sb);
                if sb < 126 && 6.0 * sc < amax_clamped {
                    sb += 1;
                    sc = e4m3_to_f32(sb);
                }
                (sb, sc)
            }
            KvFp4Mode::Grp32E8m0 => {
                let amax_clamped = amax.max(6.0 * 1.1754943508222875e-38f32);
                let sb = round_scale_e8m0(amax_clamped, 1.0 / 6.0);
                (sb, e8m0_to_f32(sb))
            }
        };
        scales[grp] = scale_byte;

        for idx in base..end {
            let x = bf16_to_f32(src_bf16[idx]);
            let q = (x / scale).clamp(-6.0, 6.0);
            let mag_code = f32_to_e2m1_rne(q) & 0x7;
            let sign_bit = ((x.to_bits() >> 28) & 0x8) as u8;
            let code = mag_code | sign_bit;

            let restored = e2m1_to_f32(mag_code) * scale;
            if !restored.is_finite() || restored > max_bf16_f32 {
                all_valid = false;
            }

            if (idx & 1) == 0 {
                data[idx >> 1] = (data[idx >> 1] & 0xf0) | (code & 0xf);
            } else {
                data[idx >> 1] = (data[idx >> 1] & 0x0f) | ((code & 0xf) << 4);
            }
        }
    }

    (data, scales, all_valid)
}

/// Unpacks E2M1 nibbles + per-group scales back to BF16 (`0 ULP` bit-exact to `kv_fp4.cu::offload_unpack<G>`).
pub fn kv_fp4_unpack(data: &[u8], scales: &[u8], n: usize, mode: KvFp4Mode) -> Vec<u16> {
    let g = mode.group_size();
    assert!(data.len() >= n.div_ceil(2), "kv_fp4_unpack data too short");
    assert!(scales.len() >= n.div_ceil(g), "kv_fp4_unpack scales too short");
    let mut dst = Vec::with_capacity(n);
    for i in 0..n {
        let code = (data[i >> 1] >> (4 * (i & 1))) & 0xf;
        let scale = match mode {
            KvFp4Mode::Grp16E4m3 => e4m3_to_f32(scales[i / g]),
            KvFp4Mode::Grp32E8m0 => e8m0_to_f32(scales[i / g]),
        };
        let mag = e2m1_to_f32(code & 0x7) * scale;
        let bf_bits = f32_to_bf16_rne(mag) | (((code & 0x8) as u16) << 12);
        dst.push(bf_bits);
    }
    dst
}

// ============================================================================
// 3. 4-Stream Sinkhorn Mixer & Hyper-Connection Pre/Post Combine (`hcepi.cuh`)
// ============================================================================

/// 4x4 Sinkhorn-Knopp doubly-stochastic mixing matrix (`iters = 4`, positive row/col norm).
///
/// Matches `hcepi.cuh::hc_mix_token`:
/// 1. Row-wise softmax of `logits` plus `hc_eps`.
/// 2. Column normalization (`c[j][k] /= sum_j c[j][k] + hc_eps`).
/// 3. Repeat `iters - 1` times: row normalization then column normalization.
pub fn sinkhorn_4x4_mix(
    logits: &[[f32; HC_MULT]; HC_MULT],
    iters: usize,
    hc_eps: f32,
) -> [[f32; HC_MULT]; HC_MULT] {
    let mut c = [[0.0f32; HC_MULT]; HC_MULT];
    for j in 0..HC_MULT {
        let mut mx = f32::NEG_INFINITY;
        for k in 0..HC_MULT {
            mx = mx.max(logits[j][k]);
        }
        let mut e = [0.0f32; HC_MULT];
        let mut s = 0.0f32;
        for k in 0..HC_MULT {
            e[k] = (logits[j][k] - mx).exp();
            s += e[k];
        }
        let inv_s = 1.0 / s;
        for k in 0..HC_MULT {
            c[j][k] = e[k] * inv_s + hc_eps;
        }
    }

    let colnorm = |mat: &mut [[f32; HC_MULT]; HC_MULT]| {
        for k in 0..HC_MULT {
            let sum = ((mat[0][k] + mat[1][k]) + mat[2][k]) + mat[3][k] + hc_eps;
            let inv = 1.0 / sum;
            for j in 0..HC_MULT {
                mat[j][k] *= inv;
            }
        }
    };

    colnorm(&mut c);
    for _ in 0..iters.saturating_sub(1) {
        for j in 0..HC_MULT {
            let sum = ((c[j][0] + c[j][1]) + c[j][2]) + c[j][3] + hc_eps;
            let inv = 1.0 / sum;
            for k in 0..HC_MULT {
                c[j][k] *= inv;
            }
        }
        colnorm(&mut c);
    }
    c
}

/// 4-stream Hyper-Connection pre-combine: mixes 4 highway streams `[4, dim]` into `[dim]` BF16.
pub fn hc_pre_combine(highway_bf16: &[u16], pre: &[f32; HC_MULT], dim: usize) -> Vec<u16> {
    assert_eq!(highway_bf16.len(), HC_MULT * dim);
    let mut out = Vec::with_capacity(dim);
    for d in 0..dim {
        let mut acc = 0.0f32;
        for c in 0..HC_MULT {
            acc += pre[c] * bf16_to_f32(highway_bf16[c * dim + d]);
        }
        out.push(f32_to_bf16_rne(acc));
    }
    out
}

/// 4-stream Hyper-Connection post-combine:
/// `h_new[i][d] = sum_j comb[i][j] * h[j][d] + post[i] * branch_out[d]`.
pub fn hc_post_combine(
    highway_bf16: &[u16],
    branch_out_bf16: &[u16],
    comb: &[[f32; HC_MULT]; HC_MULT],
    post: &[f32; HC_MULT],
    dim: usize,
) -> Vec<u16> {
    assert_eq!(highway_bf16.len(), HC_MULT * dim);
    assert_eq!(branch_out_bf16.len(), dim);
    let mut out = vec![0u16; HC_MULT * dim];
    for d in 0..dim {
        let mut h = [0.0f32; HC_MULT];
        for c in 0..HC_MULT {
            h[c] = bf16_to_f32(highway_bf16[c * dim + d]);
        }
        let b = bf16_to_f32(branch_out_bf16[d]);
        for i in 0..HC_MULT {
            let mut acc = post[i] * b;
            for j in 0..HC_MULT {
                acc += comb[i][j] * h[j];
            }
            out[i * dim + d] = f32_to_bf16_rne(acc);
        }
    }
    out
}

// ============================================================================
// 4. Vector SFU Operators (RMSNorm, SwiGLU, GELU, Softplus, 1D/2D RoPE, Softmax)
// ============================================================================

/// RMSNorm over a BF16 vector with FP32 gamma weights: `y[i] = bf16((x[i] / sqrt(mean(x^2) + eps)) * w[i])`.
pub fn rmsnorm(x_bf16: &[u16], weight: &[f32], eps: f32) -> Vec<u16> {
    let dim = x_bf16.len();
    assert_eq!(weight.len(), dim);
    if dim == 0 {
        return Vec::new();
    }
    let mut ss = 0.0f32;
    for &b in x_bf16 {
        let v = bf16_to_f32(b);
        ss += v * v;
    }
    let scale = 1.0 / (ss / (dim as f32) + eps).sqrt();
    let mut out = Vec::with_capacity(dim);
    for i in 0..dim {
        let v = bf16_to_f32(x_bf16[i]);
        out.push(f32_to_bf16_rne((v * scale) * weight[i]));
    }
    out
}

/// Clamped SwiGLU activation: `silu(clamp(gate, -limit, limit)) * clamp(up, -limit, limit)`.
/// When `limit <= 0.0`, no clamping is applied.
pub fn swiglu_clamped(gate_bf16: &[u16], up_bf16: &[u16], limit: f32) -> Vec<u16> {
    assert_eq!(gate_bf16.len(), up_bf16.len());
    let mut out = Vec::with_capacity(gate_bf16.len());
    for (&gb, &ub) in gate_bf16.iter().zip(up_bf16.iter()) {
        let mut g = bf16_to_f32(gb);
        let mut u = bf16_to_f32(ub);
        if limit > 0.0 {
            g = g.clamp(-limit, limit);
            u = u.clamp(-limit, limit);
        }
        let silu = g / (1.0 + (-g).exp());
        let silu_bf = bf16_to_f32(f32_to_bf16_rne(silu));
        out.push(f32_to_bf16_rne(silu_bf * u));
    }
    out
}

/// Pure-Rust high-accuracy error function `erf(x)` (Abramowitz & Stegun 7.1.26, max err < 1.5e-7).
#[inline]
pub fn erf_approx(x: f64) -> f64 {
    let sign = if x < 0.0 { -1.0 } else { 1.0 };
    let a = x.abs();
    let t = 1.0 / (1.0 + 0.3275911 * a);
    let poly = (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t
        + 0.254829592)
        * t;
    sign * (1.0 - poly * (-a * a).exp())
}

/// Exact erf-based GELU matching `vision.cu::vision_linear_finish`:
/// `0.5 * x * (1.0 + erf(x * FRAC_1_SQRT_2))`.
pub fn gelu_erf(x_bf16: &[u16]) -> Vec<u16> {
    const INV_SQRT2: f64 = std::f64::consts::FRAC_1_SQRT_2;
    let mut out = Vec::with_capacity(x_bf16.len());
    for &b in x_bf16 {
        let x = bf16_to_f32(b) as f64;
        let y = 0.5 * x * (1.0 + erf_approx(x * INV_SQRT2));
        out.push(f32_to_bf16_rne(y as f32));
    }
    out
}

/// `sqrt(softplus(x))` matching `common.cuh::sqrt_softplus`.
#[inline]
pub fn sqrt_softplus(x: f32) -> f32 {
    if x > 20.0 {
        x.sqrt()
    } else if x < -40.0 {
        0.0
    } else {
        x.exp().ln_1p().sqrt()
    }
}

/// Generates 1D YaRN RoPE `(cos, sin)` tables matching `deepseek-ultrafast/crates/model/src/config.rs`.
pub fn rope_1d_yarn_table(
    dim: usize,
    seqlen: usize,
    original_seq_len: usize,
    base: f32,
    factor: f32,
    beta_fast: f32,
    beta_slow: f32,
) -> (Vec<f32>, Vec<f32>) {
    assert!(dim % 2 == 0, "RoPE dim must be even");
    let half = dim / 2;
    let mut freqs: Vec<f32> = (0..half)
        .map(|i| 1.0 / base.powf((2 * i) as f32 / dim as f32))
        .collect();
    if original_seq_len > 0 && factor > 1.0 {
        let corrected = |rot: f32| -> f64 {
            dim as f64 * ((original_seq_len as f64) / (rot as f64 * 2.0 * std::f64::consts::PI)).ln()
                / (2.0 * (base as f64).ln())
        };
        let low = corrected(beta_fast).floor().max(0.0) as f32;
        let high = corrected(beta_slow).ceil().min((dim - 1) as f64) as f32;
        for (i, f) in freqs.iter_mut().enumerate() {
            let ramp = ((i as f32 - low) / (high - low).max(1e-3)).clamp(0.0, 1.0);
            let smooth = 1.0 - ramp;
            *f = *f / factor * (1.0 - smooth) + *f * smooth;
        }
    }
    let mut cos = vec![0.0f32; seqlen * half];
    let mut sin = vec![0.0f32; seqlen * half];
    for p in 0..seqlen {
        for i in 0..half {
            let angle = (p as f32) * freqs[i];
            cos[p * half + i] = angle.cos();
            sin[p * half + i] = angle.sin();
        }
    }
    (cos, sin)
}

/// Applies 1D YaRN RoPE to a single head vector `x_bf16` (length `head_dim`),
/// rotating the trailing `rope_dim` interleaved pairs `(2*i, 2*i+1)` at sequence position `pos`.
pub fn rope_1d_yarn(
    x_bf16: &[u16],
    pos: usize,
    cos_table: &[f32],
    sin_table: &[f32],
    rope_dim: usize,
) -> Vec<u16> {
    assert!(rope_dim % 2 == 0 && rope_dim <= x_bf16.len());
    let half = rope_dim / 2;
    let start = x_bf16.len() - rope_dim;
    let mut out = x_bf16.to_vec();
    for i in 0..half {
        let c = cos_table[pos * half + i];
        let s = sin_table[pos * half + i];
        let a = bf16_to_f32(x_bf16[start + 2 * i]);
        let b = bf16_to_f32(x_bf16[start + 2 * i + 1]);
        out[start + 2 * i] = f32_to_bf16_rne(a * c - b * s);
        out[start + 2 * i + 1] = f32_to_bf16_rne(b * c + a * s);
    }
    out
}

/// Applies 2D ViT RoPE matching `vision.cu::vision_rope`:
/// splits `head_dim` into `(a = x[j], b = x[j + half])`; the first `half/2` pairs rotate by `row`,
/// and the second `half/2` pairs rotate by `col` with frequency base `theta` (typically `10000.0`).
pub fn rope_2d_vit(x_bf16: &[u16], row: usize, col: usize, theta: f32) -> Vec<u16> {
    let dim = x_bf16.len();
    assert!(dim % 4 == 0, "2D ViT RoPE requires head_dim divisible by 4");
    let half = dim / 2;
    let quarter = dim / 4;
    let mut out = vec![0u16; dim];
    for j in 0..half {
        let (coord, f_idx) = if j < quarter {
            (row as f32, j)
        } else {
            (col as f32, j - quarter)
        };
        let freq = 1.0 / theta.powf((2 * f_idx) as f32 / (half as f32));
        let angle = coord * freq;
        let c = angle.cos();
        let s = angle.sin();
        let a = bf16_to_f32(x_bf16[j]);
        let b = bf16_to_f32(x_bf16[j + half]);
        out[j] = f32_to_bf16_rne(a * c - b * s);
        out[j + half] = f32_to_bf16_rne(b * c + a * s);
    }
    out
}

/// Online streaming Softmax with attention sink matching `attn.cu`:
/// Tracks running `(m, l)` across `scores`, then incorporates `sink` via
/// `M = max(m, sink)`, `L = l * exp(m - M) + exp(sink - M)`.
pub fn online_softmax_with_sink(scores: &[f32], sink: f32) -> Vec<f32> {
    let mut m = f32::NEG_INFINITY;
    let mut l = 0.0f32;
    for &s in scores {
        if s == f32::NEG_INFINITY {
            continue;
        }
        let m_new = m.max(s);
        let alpha = if m == f32::NEG_INFINITY {
            0.0
        } else {
            (m - m_new).exp()
        };
        l = l * alpha + (s - m_new).exp();
        m = m_new;
    }
    let m_final = m.max(sink);
    let f = if m == f32::NEG_INFINITY {
        0.0
    } else {
        (m - m_final).exp()
    };
    let denom = l * f + (sink - m_final).exp();
    let inv_l = if denom > 0.0 { 1.0 / denom } else { 0.0 };

    scores
        .iter()
        .map(|&s| {
            if s == f32::NEG_INFINITY {
                0.0
            } else {
                (s - m_final).exp() * inv_l
            }
        })
        .collect()
}

// ============================================================================
// 5. Sparse Indexer, MoE VL Router, Engram Prime Hash, Vision 3x3 Unfold
// ============================================================================

/// ReLU Sparse Indexer + Top-K selection matching `attn.cu::idx_score` + `topk_select`.
///
/// - `q_bf16`: `[n_idx_heads, idx_dim]`
/// - `w_bf16`: `[n_idx_heads]`
/// - `kc_bf16`: `[seq_len, idx_dim]`
/// Returns `(scores [seq_len], topk_indices [min(top_k, seq_len)])` sorted by descending score
/// (ties broken by smaller position index).
pub fn sparse_indexer_relu_topk(
    q_bf16: &[u16],
    w_bf16: &[u16],
    kc_bf16: &[u16],
    n_idx_heads: usize,
    idx_dim: usize,
    seq_len: usize,
    top_k: usize,
) -> (Vec<f32>, Vec<usize>) {
    assert_eq!(q_bf16.len(), n_idx_heads * idx_dim);
    assert_eq!(w_bf16.len(), n_idx_heads);
    assert_eq!(kc_bf16.len(), seq_len * idx_dim);

    let mut scores = vec![0.0f32; seq_len];
    for t in 0..seq_len {
        let mut s = 0.0f32;
        for h in 0..n_idx_heads {
            let mut dot = 0.0f32;
            for d in 0..idx_dim {
                dot += bf16_to_f32(q_bf16[h * idx_dim + d]) * bf16_to_f32(kc_bf16[t * idx_dim + d]);
            }
            let relu = dot.max(0.0);
            s += relu * bf16_to_f32(w_bf16[h]);
        }
        scores[t] = s;
    }

    let k = top_k.min(seq_len);
    let mut idxs: Vec<usize> = (0..seq_len).collect();
    idxs.sort_by(|&a, &b| {
        scores[b]
            .total_cmp(&scores[a])
            .then_with(|| a.cmp(&b))
    });
    idxs.truncate(k);
    (scores, idxs)
}

/// MoE Router with Vision-Language bias switching (`bias` vs `bias_vl`) matching `vision.cu` + `route.cuh`.
///
/// - Applies `sqrt_softplus` to raw gate `scores`.
/// - Selects `bias_vl` if `token_pos` falls inside any `[start, end)` span in `image_spans`, else `bias`.
/// - Picks `top_k` experts by `sqrt_softplus(score[e]) + active_bias[e]` (ties broken by smaller ID).
/// - Normalizes selected unbiased weights by `(sum + 1e-20)` (when `top_k > 1`) and scales by `route_scale`.
pub fn moe_router_topk_vl(
    raw_scores: &[f32],
    bias: &[f32],
    bias_vl: &[f32],
    token_pos: usize,
    image_spans: &[(usize, usize)],
    top_k: usize,
    route_scale: f32,
) -> (Vec<usize>, Vec<f32>) {
    let n_exp = raw_scores.len();
    assert_eq!(bias.len(), n_exp);
    assert_eq!(bias_vl.len(), n_exp);
    let is_image = image_spans
        .iter()
        .any(|&(start, end)| token_pos >= start && token_pos < end);
    let active_bias = if is_image { bias_vl } else { bias };

    let sc: Vec<f32> = raw_scores.iter().map(|&v| sqrt_softplus(v)).collect();
    let mut order: Vec<usize> = (0..n_exp).collect();
    order.sort_by(|&a, &b| {
        let ka = sc[a] + active_bias[a];
        let kb = sc[b] + active_bias[b];
        kb.total_cmp(&ka).then_with(|| a.cmp(&b))
    });

    let k = top_k.min(n_exp);
    let ids = order[..k].to_vec();
    let wsum: f32 = ids.iter().map(|&id| sc[id]).sum();
    let weights: Vec<f32> = ids
        .iter()
        .map(|&id| {
            let base = if k > 1 {
                sc[id] / (wsum + 1e-20f32)
            } else {
                sc[id]
            };
            base * route_scale
        })
        .collect();
    (ids, weights)
}

/// 64-bit PCG / prime-multiplier hash address generator for Engram conditional memory tables.
///
/// Combines the token n-gram and `head_id` via 64-bit prime mixing and PCG permutation,
/// reduces modulo `table_size`, and computes `(slot_idx, base_addr + slot_idx * row_bytes)`.
pub fn engram_prime_hash_addr(
    ngram_tokens: &[u32],
    head_id: usize,
    table_size: u64,
    base_addr: u64,
    row_bytes: u64,
) -> (u64, u64) {
    assert!(table_size > 0, "engram table_size must be non-zero");
    // Large 64-bit odd primes for n-gram mixing
    const PRIME_SEED: u64 = 0x9e37_79b9_7f4a_7c15;
    const PRIME_STEP: u64 = 0xbf58_476d_1ce4_e5b9;
    const PRIME_HEAD: u64 = 0x94d0_49bb_1331_11eb;
    const PCG_MULT: u64 = 6364_1362_2384_6793_005;

    let mut h = PRIME_SEED ^ ((head_id as u64).wrapping_mul(PRIME_HEAD));
    for (i, &tok) in ngram_tokens.iter().enumerate() {
        let term = (tok as u64)
            .wrapping_add(1)
            .wrapping_mul(PRIME_STEP.wrapping_add((i as u64).wrapping_mul(2654435761)));
        h ^= term;
        // PCG-style LCG + XSH-RR mix
        h = h.wrapping_mul(PCG_MULT).wrapping_add(1442695040888963407);
        let rot = (h >> 59) as u32;
        let xsh = (h >> 27) ^ h;
        h = xsh.rotate_right(rot);
    }
    let slot = h % table_size;
    let addr = base_addr.wrapping_add(slot.wrapping_mul(row_bytes));
    (slot, addr)
}

/// Vision 3x3 patch unfold DMA matching `vision.cu::vision_unfold` bit-for-bit.
///
/// Input `x_bf16` has shape `[h, w, dim]`.
/// Output has shape `[ceil(h/3), ceil(w/3), dim, 9]`, zero-padded at right/bottom borders.
pub fn vision_unfold_3x3(x_bf16: &[u16], h: usize, w: usize, dim: usize) -> Vec<u16> {
    assert_eq!(x_bf16.len(), h * w * dim);
    let nh = h.div_ceil(3);
    let nw = w.div_ceil(3);
    let total = nh * nw * dim * 9;
    let mut y = vec![0u16; total];
    for i in 0..total {
        let tile = i / (dim * 9);
        let d = (i / 9) % dim;
        let pos = i % 9;
        let yy = (tile / nw) * 3 + pos / 3;
        let xx = (tile % nw) * 3 + pos % 3;
        y[i] = if yy < h && xx < w {
            x_bf16[(yy * w + xx) * dim + d]
        } else {
            0
        };
    }
    y
}
