//! Verilator `DPI-C` C-ABI Oracle (`#[no_mangle] pub extern "C" fn gc_dpi_*`).
//!
//! All floating-point scalars are passed/returned as raw IEEE-754 `u32` (FP32) or `u16` (BF16)
//! bit patterns so SystemVerilog `import "DPI-C"` functions can bind directly to `int unsigned`
//! / `shortint unsigned` without ABI struct or float-register ambiguity.

use crate::ops::{
    engram_prime_hash_addr, gelu_erf, kv_fp4_pack, kv_fp4_unpack, moe_router_topk_vl,
    mxu_dot32_bf16_bf16, mxu_dot32_fp8_fp8, mxu_dot32_mxfp4_fp8, online_softmax_with_sink,
    quant_fp8_vec32, rmsnorm, sinkhorn_4x4_mix, sqrt_softplus, swiglu_clamped, vision_unfold_3x3,
    KvFp4Mode,
};
use gc_types::{AccuracyReport, BLOCK_K, HC_MULT};
use std::slice;

/// Block-32 `MXFP4 (16B packed) x FP8 (32B)` dot product with E8M0 scales.
#[no_mangle]
pub unsafe extern "C" fn gc_dpi_mxu_dot32_mxfp4_fp8(
    w_packed: *const u8,
    w_scale: u8,
    x_fp8: *const u8,
    x_scale: u8,
    acc_bits: u32,
) -> u32 {
    let w = &*(w_packed as *const [u8; 16]);
    let x = &*(x_fp8 as *const [u8; BLOCK_K]);
    mxu_dot32_mxfp4_fp8(w, w_scale, x, x_scale, f32::from_bits(acc_bits)).to_bits()
}

/// Block-32 `FP8 (32B) x FP8 (32B)` dot product with E8M0 scales.
#[no_mangle]
pub unsafe extern "C" fn gc_dpi_mxu_dot32_fp8_fp8(
    w_fp8: *const u8,
    w_scale: u8,
    x_fp8: *const u8,
    x_scale: u8,
    acc_bits: u32,
) -> u32 {
    let w = &*(w_fp8 as *const [u8; BLOCK_K]);
    let x = &*(x_fp8 as *const [u8; BLOCK_K]);
    mxu_dot32_fp8_fp8(w, w_scale, x, x_scale, f32::from_bits(acc_bits)).to_bits()
}

/// Block-32 `BF16 (32 x u16) x BF16 (32 x u16)` dot product.
#[no_mangle]
pub unsafe extern "C" fn gc_dpi_mxu_dot32_bf16_bf16(
    w_bf16: *const u16,
    x_bf16: *const u16,
    acc_bits: u32,
) -> u32 {
    let w = &*(w_bf16 as *const [u16; BLOCK_K]);
    let x = &*(x_bf16 as *const [u16; BLOCK_K]);
    mxu_dot32_bf16_bf16(w, x, f32::from_bits(acc_bits)).to_bits()
}

/// Block-32 BF16 -> FP8 (E4M3 + E8M0) activation quantizer.
#[no_mangle]
pub unsafe extern "C" fn gc_dpi_quant_fp8_vec32(
    x_bf16: *const u16,
    out_fp8: *mut u8,
    out_scale: *mut u8,
) {
    let x = &*(x_bf16 as *const [u16; BLOCK_K]);
    let (q, sc) = quant_fp8_vec32(x);
    std::ptr::copy_nonoverlapping(q.as_ptr(), out_fp8, BLOCK_K);
    *out_scale = sc;
}

/// KV FP4 packer (`mode`: `0 = G32/E8M0`, `1 = G16/E4M3`). Returns `1` if valid, `0` otherwise.
#[no_mangle]
pub unsafe extern "C" fn gc_dpi_kv_fp4_pack(
    src_bf16: *const u16,
    n: u32,
    mode: u8,
    out_data: *mut u8,
    out_scales: *mut u8,
) -> u32 {
    let src = slice::from_raw_parts(src_bf16, n as usize);
    let m = if mode == 0 {
        KvFp4Mode::Grp32E8m0
    } else {
        KvFp4Mode::Grp16E4m3
    };
    let (data, scales, valid) = kv_fp4_pack(src, m);
    std::ptr::copy_nonoverlapping(data.as_ptr(), out_data, data.len());
    std::ptr::copy_nonoverlapping(scales.as_ptr(), out_scales, scales.len());
    u32::from(valid)
}

/// KV FP4 unpacker (`mode`: `0 = G32/E8M0`, `1 = G16/E4M3`). Bit-exact `0 ULP`.
#[no_mangle]
pub unsafe extern "C" fn gc_dpi_kv_fp4_unpack(
    data: *const u8,
    scales: *const u8,
    n: u32,
    mode: u8,
    out_bf16: *mut u16,
) {
    let n_usize = n as usize;
    let m = if mode == 0 {
        KvFp4Mode::Grp32E8m0
    } else {
        KvFp4Mode::Grp16E4m3
    };
    let d_slice = slice::from_raw_parts(data, n_usize.div_ceil(2));
    let s_slice = slice::from_raw_parts(scales, n_usize.div_ceil(m.group_size()));
    let dst = kv_fp4_unpack(d_slice, s_slice, n_usize, m);
    std::ptr::copy_nonoverlapping(dst.as_ptr(), out_bf16, n_usize);
}

/// 4x4 Sinkhorn mixer (`logits_bits` and `out_bits` are 16-element row-major FP32 bit arrays).
#[no_mangle]
pub unsafe extern "C" fn gc_dpi_sinkhorn_4x4(
    logits_bits: *const u32,
    iters: u32,
    hc_eps_bits: u32,
    out_bits: *mut u32,
) {
    let raw = slice::from_raw_parts(logits_bits, HC_MULT * HC_MULT);
    let mut logits = [[0.0f32; HC_MULT]; HC_MULT];
    for i in 0..HC_MULT {
        for j in 0..HC_MULT {
            logits[i][j] = f32::from_bits(raw[i * HC_MULT + j]);
        }
    }
    let res = sinkhorn_4x4_mix(&logits, iters as usize, f32::from_bits(hc_eps_bits));
    let out = slice::from_raw_parts_mut(out_bits, HC_MULT * HC_MULT);
    for i in 0..HC_MULT {
        for j in 0..HC_MULT {
            out[i * HC_MULT + j] = res[i][j].to_bits();
        }
    }
}

/// RMSNorm over `n` BF16 elements with FP32 gamma weights.
#[no_mangle]
pub unsafe extern "C" fn gc_dpi_rmsnorm(
    x_bf16: *const u16,
    weight_bits: *const u32,
    n: u32,
    eps_bits: u32,
    out_bf16: *mut u16,
) {
    let n_usize = n as usize;
    let x = slice::from_raw_parts(x_bf16, n_usize);
    let w_bits = slice::from_raw_parts(weight_bits, n_usize);
    let w: Vec<f32> = w_bits.iter().map(|&b| f32::from_bits(b)).collect();
    let y = rmsnorm(x, &w, f32::from_bits(eps_bits));
    std::ptr::copy_nonoverlapping(y.as_ptr(), out_bf16, n_usize);
}

/// Clamped SwiGLU over `n` BF16 elements.
#[no_mangle]
pub unsafe extern "C" fn gc_dpi_swiglu_clamped(
    gate_bf16: *const u16,
    up_bf16: *const u16,
    n: u32,
    limit_bits: u32,
    out_bf16: *mut u16,
) {
    let n_usize = n as usize;
    let g = slice::from_raw_parts(gate_bf16, n_usize);
    let u = slice::from_raw_parts(up_bf16, n_usize);
    let y = swiglu_clamped(g, u, f32::from_bits(limit_bits));
    std::ptr::copy_nonoverlapping(y.as_ptr(), out_bf16, n_usize);
}

/// GELU (exact erf) over `n` BF16 elements.
#[no_mangle]
pub unsafe extern "C" fn gc_dpi_gelu_erf(x_bf16: *const u16, n: u32, out_bf16: *mut u16) {
    let n_usize = n as usize;
    let x = slice::from_raw_parts(x_bf16, n_usize);
    let y = gelu_erf(x);
    std::ptr::copy_nonoverlapping(y.as_ptr(), out_bf16, n_usize);
}

/// Scalar `sqrt_softplus(x)` in FP32 bit representation.
#[no_mangle]
pub extern "C" fn gc_dpi_sqrt_softplus(x_bits: u32) -> u32 {
    sqrt_softplus(f32::from_bits(x_bits)).to_bits()
}

/// Online streaming softmax with attention sink.
#[no_mangle]
pub unsafe extern "C" fn gc_dpi_online_softmax_sink(
    scores_bits: *const u32,
    n: u32,
    sink_bits: u32,
    out_bits: *mut u32,
) {
    let n_usize = n as usize;
    let s_raw = slice::from_raw_parts(scores_bits, n_usize);
    let scores: Vec<f32> = s_raw.iter().map(|&b| f32::from_bits(b)).collect();
    let probs = online_softmax_with_sink(&scores, f32::from_bits(sink_bits));
    let out = slice::from_raw_parts_mut(out_bits, n_usize);
    for (i, &p) in probs.iter().enumerate() {
        out[i] = p.to_bits();
    }
}

/// MoE Router Top-K with Vision-Language bias switching (`is_vision != 0` selects `bias_vl`).
#[no_mangle]
pub unsafe extern "C" fn gc_dpi_moe_router_topk_vl(
    scores_bits: *const u32,
    bias_bits: *const u32,
    bias_vl_bits: *const u32,
    n_exp: u32,
    is_vision: u8,
    top_k: u32,
    route_scale_bits: u32,
    out_ids: *mut u32,
    out_weights_bits: *mut u32,
) {
    let n = n_exp as usize;
    let scores: Vec<f32> = slice::from_raw_parts(scores_bits, n)
        .iter()
        .map(|&b| f32::from_bits(b))
        .collect();
    let bias: Vec<f32> = slice::from_raw_parts(bias_bits, n)
        .iter()
        .map(|&b| f32::from_bits(b))
        .collect();
    let bias_vl: Vec<f32> = slice::from_raw_parts(bias_vl_bits, n)
        .iter()
        .map(|&b| f32::from_bits(b))
        .collect();
    let spans: &[(usize, usize)] = if is_vision != 0 { &[(0, 1)] } else { &[] };
    let (ids, weights) = moe_router_topk_vl(
        &scores,
        &bias,
        &bias_vl,
        0,
        spans,
        top_k as usize,
        f32::from_bits(route_scale_bits),
    );
    let k = ids.len();
    let o_ids = slice::from_raw_parts_mut(out_ids, k);
    let o_w = slice::from_raw_parts_mut(out_weights_bits, k);
    for i in 0..k {
        o_ids[i] = ids[i] as u32;
        o_w[i] = weights[i].to_bits();
    }
}

/// Engram 64-bit prime-hash HBM byte address generator.
#[no_mangle]
pub unsafe extern "C" fn gc_dpi_engram_prime_hash(
    tokens: *const u32,
    n_tokens: u32,
    head_id: u32,
    table_size: u64,
    base_addr: u64,
    row_bytes: u64,
) -> u64 {
    let toks = slice::from_raw_parts(tokens, n_tokens as usize);
    let (_slot, addr) = engram_prime_hash_addr(toks, head_id as usize, table_size, base_addr, row_bytes);
    addr
}

/// Vision 3x3 patch unfold DMA.
#[no_mangle]
pub unsafe extern "C" fn gc_dpi_vision_unfold_3x3(
    x_bf16: *const u16,
    h: u32,
    w: u32,
    dim: u32,
    out_bf16: *mut u16,
) {
    let (hu, wu, du) = (h as usize, w as usize, dim as usize);
    let x = slice::from_raw_parts(x_bf16, hu * wu * du);
    let y = vision_unfold_3x3(x, hu, wu, du);
    std::ptr::copy_nonoverlapping(y.as_ptr(), out_bf16, y.len());
}

/// Accuracy check against `SPEC.md` §3.3 (`cos_sim >= 0.9995`, `rel_l2_err <= 2.5e-2`, finite).
/// Returns `1` if passing, `0` otherwise.
#[no_mangle]
pub unsafe extern "C" fn gc_dpi_check_accuracy(
    expected_bits: *const u32,
    actual_bits: *const u32,
    n: u32,
    out_cos_sim: *mut f64,
    out_rel_l2: *mut f64,
) -> u32 {
    let n_usize = n as usize;
    let exp: Vec<f32> = slice::from_raw_parts(expected_bits, n_usize)
        .iter()
        .map(|&b| f32::from_bits(b))
        .collect();
    let act: Vec<f32> = slice::from_raw_parts(actual_bits, n_usize)
        .iter()
        .map(|&b| f32::from_bits(b))
        .collect();
    let rep = AccuracyReport::compute(&exp, &act);
    if !out_cos_sim.is_null() {
        *out_cos_sim = rep.cosine_sim;
    }
    if !out_rel_l2.is_null() {
        *out_rel_l2 = rep.rel_l2_err;
    }
    u32::from(rep.passes_spec())
}
