//! Deterministic CPU reference math, golden binary vector generator, and
//! Verilator `DPI-C` C-ABI oracle for `gcore` / `gchiplet` / `gchip`.
//!
//! Owned by the `golden-rust` swarm worker. Zero crates.io dependencies (`std` + `gc-types` only).

pub mod dpi;
pub mod export;
pub mod model;
pub mod ops;
pub mod prng;

pub use gc_types::{AccuracyReport, ArchProfile};

#[cfg(test)]
mod tests {
    use super::dpi::*;
    use super::export::export_all_vectors;
    use super::model::GchipTinyModel;
    use super::ops::*;
    use super::prng::{Pcg32, XorShift64Star};
    use gc_types::{
        bf16_to_f32, e2m1_to_f32, e4m3_to_f32, e8m0_to_f32, f32_to_bf16_rne, AccuracyReport,
        BLOCK_K, HC_MULT,
    };

    #[test]
    fn mxu_dot32_tri_mode_matches_fp64_reference_and_passes_spec() {
        let mut rng = XorShift64Star::new(0x1234_5678_9abc_def0);
        let mut exp_mxfp4 = Vec::new();
        let mut act_mxfp4 = Vec::new();
        let mut exp_fp8 = Vec::new();
        let mut act_fp8 = Vec::new();
        let mut exp_bf16 = Vec::new();
        let mut act_bf16 = Vec::new();

        for _ in 0..64 {
            let w_v = rng.gen_stress_bf16(BLOCK_K, 0.5, 6.0);
            let x_v = rng.gen_stress_bf16(BLOCK_K, 0.5, 4.0);
            let mut w_arr = [0u16; BLOCK_K];
            let mut x_arr = [0u16; BLOCK_K];
            w_arr.copy_from_slice(&w_v);
            x_arr.copy_from_slice(&x_v);

            let (w_p4, w_sc4) = quant_mxfp4_vec32(&w_arr);
            let (w_q8, w_sc8) = quant_fp8_vec32(&w_arr);
            let (x_q8, x_sc8) = quant_fp8_vec32(&x_arr);

            // Reference FP64 dot over exact dequantized lanes
            let mut ref4 = 0.0f64;
            let mut ref8 = 0.0f64;
            let mut ref16 = 0.0f64;
            for i in 0..BLOCK_K {
                let nib = if (i & 1) == 0 {
                    w_p4[i >> 1] & 0xf
                } else {
                    w_p4[i >> 1] >> 4
                };
                ref4 += (e2m1_to_f32(nib) as f64)
                    * (e8m0_to_f32(w_sc4) as f64)
                    * (e4m3_to_f32(x_q8[i]) as f64)
                    * (e8m0_to_f32(x_sc8) as f64);
                ref8 += (e4m3_to_f32(w_q8[i]) as f64)
                    * (e8m0_to_f32(w_sc8) as f64)
                    * (e4m3_to_f32(x_q8[i]) as f64)
                    * (e8m0_to_f32(x_sc8) as f64);
                ref16 += (bf16_to_f32(w_arr[i]) as f64) * (bf16_to_f32(x_arr[i]) as f64);
            }

            let acc = rng.next_f32_centered();
            let o4 = mxu_dot32_mxfp4_fp8(&w_p4, w_sc4, &x_q8, x_sc8, acc);
            let o8 = mxu_dot32_fp8_fp8(&w_q8, w_sc8, &x_q8, x_sc8, acc);
            let o16 = mxu_dot32_bf16_bf16(&w_arr, &x_arr, acc);

            exp_mxfp4.push((acc as f64 + ref4) as f32);
            act_mxfp4.push(o4);
            exp_fp8.push((acc as f64 + ref8) as f32);
            act_fp8.push(o8);
            exp_bf16.push((acc as f64 + ref16) as f32);
            act_bf16.push(o16);
        }

        assert!(AccuracyReport::compute(&exp_mxfp4, &act_mxfp4).passes_spec());
        assert!(AccuracyReport::compute(&exp_fp8, &act_fp8).passes_spec());
        assert!(AccuracyReport::compute(&exp_bf16, &act_bf16).passes_spec());
    }

    #[test]
    fn quant_fp8_b32_handles_40x_outliers_and_zeros() {
        let mut rng = XorShift64Star::new(0x9e37_79b9_7f4a_7c15);
        let (n, k) = (64, 96);
        let w = rng.gen_stress_bf16(n * k, 0.1, 448.0);
        let (q, sc) = quant_fp8_b32(&w, n, k);
        let mut orig = Vec::with_capacity(n * k);
        let mut deq = Vec::with_capacity(n * k);
        for r in 0..n {
            for c in 0..k {
                let x = bf16_to_f32(w[r * k + c]);
                let s = e8m0_to_f32(sc[(r / 32) * (k / 32) + c / 32]);
                let y = e4m3_to_f32(q[r * k + c]) * s;
                assert!(
                    (x - y).abs() <= x.abs() / 16.0 + s * 2f32.powi(-10),
                    "{r},{c}: {x} vs {y}"
                );
                orig.push(x);
                deq.push(y);
            }
        }
        let rep = AccuracyReport::compute(&orig, &deq);
        assert!(rep.passes_spec(), "quant_fp8_b32 accuracy report: {rep:?}");
    }

    #[test]
    fn kv_fp4_pack_unpack_both_modes_and_sign_preservation() {
        let mut rng = XorShift64Star::new(42);
        let mut src = rng.gen_stress_bf16(128, 0.8, 12.0);
        // Inject explicit negative zero and small values
        src[0] = 0x8000; // -0.0 in BF16
        src[1] = 0x0000; // +0.0 in BF16

        for mode in [KvFp4Mode::Grp32E8m0, KvFp4Mode::Grp16E4m3] {
            let (packed, scales, valid) = kv_fp4_pack(&src, mode);
            assert!(valid);
            let unpacked = kv_fp4_unpack(&packed, &scales, src.len(), mode);
            assert_eq!(unpacked.len(), src.len());
            // Sign bit of -0.0 preserved
            assert_eq!(unpacked[0] & 0x8000, 0x8000);
            // Packing unpacked values again must be bit-exact (idempotent 0 ULP)
            let (packed2, scales2, valid2) = kv_fp4_pack(&unpacked, mode);
            assert!(valid2);
            let unpacked2 = kv_fp4_unpack(&packed2, &scales2, src.len(), mode);
            assert_eq!(unpacked, unpacked2);
        }
    }

    #[test]
    fn sinkhorn_4x4_is_positive_and_doubly_stochastic_plus_hc_combine() {
        let logits = [
            [1.2, -0.5, 0.3, 0.0],
            [-0.4, 2.1, -0.1, 0.5],
            [0.2, 0.1, 1.8, -0.7],
            [-0.9, 0.4, 0.0, 1.5],
        ];
        let m = sinkhorn_4x4_mix(&logits, 4, 1e-6);
        for i in 0..HC_MULT {
            let mut rsum = 0.0f32;
            let mut csum = 0.0f32;
            for j in 0..HC_MULT {
                assert!(m[i][j] > 0.0 && m[i][j].is_finite());
                rsum += m[i][j];
                csum += m[j][i];
            }
            assert!((rsum - 1.0).abs() < 2e-2, "row {i} sum = {rsum}");
            assert!((csum - 1.0).abs() < 1e-3, "col {i} sum = {csum}");
        }

        let mut rng = XorShift64Star::new(77);
        let highway = rng.gen_stress_bf16(HC_MULT * 64, 0.5, 4.0);
        let branch = rng.gen_stress_bf16(64, 0.5, 4.0);
        let pre_out = hc_pre_combine(&highway, &[0.25, 0.25, 0.25, 0.25], 64);
        let post_out = hc_post_combine(&highway, &branch, &m, &[0.5, 0.5, 0.5, 0.5], 64);
        assert_eq!(pre_out.len(), 64);
        assert_eq!(post_out.len(), HC_MULT * 64);
        assert!(post_out.iter().all(|&b| bf16_to_f32(b).is_finite()));
    }

    #[test]
    fn vector_sfu_operators_and_online_softmax_sink() {
        let mut rng = XorShift64Star::new(99);
        let x = rng.gen_stress_bf16(64, 1.0, 10.0);
        let up = rng.gen_stress_bf16(64, 1.0, 10.0);
        let w = vec![1.0f32; 64];

        // RMSNorm: unit RMS output when weight == 1
        let y_rms = rmsnorm(&x, &w, 1e-6);
        let rms_sq: f32 = y_rms
            .iter()
            .map(|&b| {
                let v = bf16_to_f32(b);
                v * v
            })
            .sum::<f32>()
            / 64.0;
        assert!((rms_sq - 1.0).abs() < 2e-2, "rms_sq = {rms_sq}");

        // SwiGLU clamped: finite & bounded
        let y_swi = swiglu_clamped(&x, &up, 7.0);
        assert!(y_swi.iter().all(|&b| bf16_to_f32(b).abs() <= 50.0));

        // GELU erf: gelu(0) == 0, gelu(3) ~ 2.996
        let g_probe = gelu_erf(&[f32_to_bf16_rne(0.0), f32_to_bf16_rne(3.0)]);
        assert_eq!(bf16_to_f32(g_probe[0]), 0.0);
        assert!((bf16_to_f32(g_probe[1]) - 2.996).abs() < 0.02);

        // sqrt_softplus
        assert!((sqrt_softplus(0.0) - (2.0f32.ln()).sqrt()).abs() < 1e-6);
        assert!((sqrt_softplus(25.0) - 5.0).abs() < 1e-6);

        // 1D YaRN RoPE & 2D ViT RoPE preserve L2 norm
        let (cos, sin) = rope_1d_yarn_table(32, 16, 8, 10_000.0, 2.0, 32.0, 1.0);
        let r1 = rope_1d_yarn(&x[..32], 5, &cos, &sin, 32);
        let r2 = rope_2d_vit(&x[..32], 3, 4, 10_000.0);
        let norm = |v: &[u16]| -> f32 {
            v.iter()
                .map(|&b| {
                    let f = bf16_to_f32(b);
                    f * f
                })
                .sum::<f32>()
                .sqrt()
        };
        let n0 = norm(&x[..32]);
        assert!((norm(&r1) - n0).abs() / n0.max(1e-6) < 2e-2);
        assert!((norm(&r2) - n0).abs() / n0.max(1e-6) < 2e-2);

        // Online softmax with sink: sum(probs) + sink_prob == 1.0
        let scores = [1.0f32, 2.0, -0.5, 3.0, f32::NEG_INFINITY];
        let sink = 1.5f32;
        let probs = online_softmax_with_sink(&scores, sink);
        assert_eq!(probs[4], 0.0);
        let m = 3.0f32;
        let denom = (1.0 - m).exp() + (2.0 - m).exp() + (-0.5 - m).exp() + 1.0 + (sink - m).exp();
        let sink_p = (sink - m).exp() / denom;
        let total = probs.iter().sum::<f32>() + sink_p;
        assert!((total - 1.0).abs() < 1e-6, "total prob = {total}");
    }

    #[test]
    fn sparse_indexer_moe_vl_engram_and_vision_unfold() {
        // Sparse indexer
        let q = vec![f32_to_bf16_rne(1.0); 2 * 4];
        let w = vec![f32_to_bf16_rne(1.0); 2];
        let mut kc = vec![f32_to_bf16_rne(-1.0); 5 * 4];
        for d in 0..4 {
            kc[3 * 4 + d] = f32_to_bf16_rne(2.0);
            kc[1 * 4 + d] = f32_to_bf16_rne(1.0);
        }
        let (sc, topk) = sparse_indexer_relu_topk(&q, &w, &kc, 2, 4, 5, 2);
        assert_eq!(topk, vec![3, 1]);
        assert_eq!(sc[0], 0.0); // ReLU zeroes negative dot product

        // MoE router VL bias switching
        let raw = [0.0f32, 0.0, 0.0, 0.0];
        let bias = [1.0, 0.0, 0.0, 0.0];
        let bias_vl = [0.0, 0.0, 0.0, 1.0];
        let (ids_txt, _) = moe_router_topk_vl(&raw, &bias, &bias_vl, 1, &[(2, 5)], 1, 1.0);
        let (ids_vl, _) = moe_router_topk_vl(&raw, &bias, &bias_vl, 3, &[(2, 5)], 1, 1.0);
        assert_eq!(ids_txt, vec![0]);
        assert_eq!(ids_vl, vec![3]);

        // Engram prime hash deterministic and within bounds
        let (s1, a1) = engram_prime_hash_addr(&[10, 20, 30], 0, 1009, 0x13_0000_0000, 128);
        let (s2, a2) = engram_prime_hash_addr(&[10, 20, 30], 0, 1009, 0x13_0000_0000, 128);
        let (s3, _) = engram_prime_hash_addr(&[10, 20, 30], 1, 1009, 0x13_0000_0000, 128);
        assert_eq!((s1, a1), (s2, a2));
        assert!(s1 < 1009);
        assert_eq!(a1, 0x13_0000_0000 + s1 * 128);
        assert_ne!(s1, s3);

        // Vision 3x3 unfold border zero-padding
        let x = vec![f32_to_bf16_rne(1.0); 4 * 4 * 2];
        let y = vision_unfold_3x3(&x, 4, 4, 2);
        assert_eq!(y.len(), 2 * 2 * 2 * 9); // nh=2, nw=2
        // Tile (0,0) is full 3x3 -> all 1.0
        assert!(y[0..18].iter().all(|&b| bf16_to_f32(b) == 1.0));
        // Tile (1,1) has only top-left pixel (yy=3, xx=3) valid, rest zero
        let t3 = &y[3 * 18..4 * 18];
        assert_eq!(bf16_to_f32(t3[0]), 1.0);
        assert_eq!(bf16_to_f32(t3[1]), 0.0);
    }

    #[test]
    fn gchip_tiny_e2e_is_deterministic_and_runs_all_4_phases() {
        let model = GchipTinyModel::new(2026);
        let mut rng = XorShift64Star::new(2026);
        let patches = rng.gen_stress_bf16(3 * 3 * model.vision.patch_in_dim, 0.4, 3.0);
        let prompt = [7u32, model.profile.image_token_id, 15, 31];

        let t1 = model.run_e2e(1, &prompt, Some((&patches, 3, 3, 1)), 6);
        let t2 = model.run_e2e(1, &prompt, Some((&patches, 3, 3, 1)), 6);

        assert_eq!(t1.vision_out_bf16, t2.vision_out_bf16);
        assert_eq!(t1.prefill_last_hidden_bf16, t2.prefill_last_hidden_bf16);
        assert_eq!(t1.generated_tokens, t2.generated_tokens);
        assert_eq!(t1.accepted_batches, t2.accepted_batches);
        assert!(!t1.generated_tokens.is_empty());
        assert!(!t1.accepted_batches.is_empty());
        assert!(t1
            .prefill_last_hidden_bf16
            .iter()
            .all(|&b| bf16_to_f32(b).is_finite()));
    }

    #[test]
    fn dpi_c_abi_matches_rust_oracle() {
        let mut pcg = Pcg32::new(7, 13);
        let mut w_bf = [0u16; BLOCK_K];
        let mut x_bf = [0u16; BLOCK_K];
        for i in 0..BLOCK_K {
            w_bf[i] = f32_to_bf16_rne(((pcg.next_u32() % 100) as f32 - 50.0) * 0.05);
            x_bf[i] = f32_to_bf16_rne(((pcg.next_u32() % 100) as f32 - 50.0) * 0.05);
        }
        let (w_p4, w_sc4) = quant_mxfp4_vec32(&w_bf);
        let mut x_q8 = [0u8; BLOCK_K];
        let mut x_sc8 = 0u8;
        unsafe {
            gc_dpi_quant_fp8_vec32(x_bf.as_ptr(), x_q8.as_mut_ptr(), &mut x_sc8);
            let dpi_res = gc_dpi_mxu_dot32_mxfp4_fp8(
                w_p4.as_ptr(),
                w_sc4,
                x_q8.as_ptr(),
                x_sc8,
                1.25f32.to_bits(),
            );
            let rust_res = mxu_dot32_mxfp4_fp8(&w_p4, w_sc4, &x_q8, x_sc8, 1.25).to_bits();
            assert_eq!(dpi_res, rust_res);

            let mut cos = 0.0f64;
            let mut rel = 0.0f64;
            let ok = gc_dpi_check_accuracy(&rust_res, &dpi_res, 1, &mut cos, &mut rel);
            assert_eq!(ok, 1);
            assert!((cos - 1.0).abs() < 1e-9);
        }
    }

    #[test]
    fn export_vectors_creates_hex_and_manifest() {
        let out_dir = std::env::temp_dir().join("gc_golden_unit_test_vecs");
        let count = export_all_vectors(&out_dir, 12345).expect("export vectors");
        assert!(count >= 25);
        assert!(out_dir.join("manifest.json").exists());
        assert!(out_dir.join("mxu_mxfp4_expected.hex").exists());
        assert!(out_dir.join("gchip_tiny_generated_tokens.hex").exists());
    }
}
