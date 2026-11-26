//! Deterministic `.hex` (`$readmemh`-friendly) and `.json` manifest golden vector exporter.

use crate::model::GchipTinyModel;
use crate::ops::{
    engram_prime_hash_addr, gelu_erf, hc_post_combine, hc_pre_combine, kv_fp4_pack, kv_fp4_unpack,
    moe_router_topk_vl, mxu_dot32_bf16_bf16, mxu_dot32_fp8_fp8, mxu_dot32_mxfp4_fp8,
    online_softmax_with_sink, quant_fp8_b32, quant_fp8_vec32, quant_mxfp4_vec32, rmsnorm,
    rope_1d_yarn, rope_1d_yarn_table, rope_2d_vit, sinkhorn_4x4_mix, sparse_indexer_relu_topk,
    swiglu_clamped, vision_unfold_3x3, KvFp4Mode,
};
use crate::prng::{fnv1a_64, XorShift64Star};
use gc_types::{ArchProfile, BLOCK_K, HC_MULT};
use std::fmt::Write as _;
use std::fs;
use std::io;
use std::path::Path;

struct VecEntry {
    file: String,
    word_bits: usize,
    words: usize,
    fnv1a: u64,
    description: String,
}

fn write_hex_u8(dir: &Path, name: &str, words: &[u8], desc: &str) -> io::Result<VecEntry> {
    let mut s = String::with_capacity(words.len() * 3);
    for &w in words {
        let _ = writeln!(s, "{:02x}", w);
    }
    fs::write(dir.join(name), s.as_bytes())?;
    Ok(VecEntry {
        file: name.to_string(),
        word_bits: 8,
        words: words.len(),
        fnv1a: fnv1a_64(s.as_bytes()),
        description: desc.to_string(),
    })
}

fn write_hex_u16(dir: &Path, name: &str, words: &[u16], desc: &str) -> io::Result<VecEntry> {
    let mut s = String::with_capacity(words.len() * 5);
    for &w in words {
        let _ = writeln!(s, "{:04x}", w);
    }
    fs::write(dir.join(name), s.as_bytes())?;
    Ok(VecEntry {
        file: name.to_string(),
        word_bits: 16,
        words: words.len(),
        fnv1a: fnv1a_64(s.as_bytes()),
        description: desc.to_string(),
    })
}

fn write_hex_u32(dir: &Path, name: &str, words: &[u32], desc: &str) -> io::Result<VecEntry> {
    let mut s = String::with_capacity(words.len() * 9);
    for &w in words {
        let _ = writeln!(s, "{:08x}", w);
    }
    fs::write(dir.join(name), s.as_bytes())?;
    Ok(VecEntry {
        file: name.to_string(),
        word_bits: 32,
        words: words.len(),
        fnv1a: fnv1a_64(s.as_bytes()),
        description: desc.to_string(),
    })
}

fn write_hex_u64(dir: &Path, name: &str, words: &[u64], desc: &str) -> io::Result<VecEntry> {
    let mut s = String::with_capacity(words.len() * 17);
    for &w in words {
        let _ = writeln!(s, "{:016x}", w);
    }
    fs::write(dir.join(name), s.as_bytes())?;
    Ok(VecEntry {
        file: name.to_string(),
        word_bits: 64,
        words: words.len(),
        fnv1a: fnv1a_64(s.as_bytes()),
        description: desc.to_string(),
    })
}

/// Generates all leaf operator + end-to-end `gchip-tiny` `.hex` test vectors and `manifest.json`.
pub fn export_all_vectors(out_dir: &Path, seed: u64) -> io::Result<usize> {
    fs::create_dir_all(out_dir)?;
    let mut rng = XorShift64Star::new(seed);
    let mut entries: Vec<VecEntry> = Vec::new();

    // 1. MXU Tri-Mode Block-32 Dot Products (16 test cases each)
    {
        let n_cases = 16usize;
        let mut w_fp4_bytes = Vec::new();
        let mut x_fp8_bytes = Vec::new();
        let mut sc_bytes = Vec::new();
        let mut exp_mxfp4 = Vec::new();
        let mut w_fp8_bytes = Vec::new();
        let mut sc_fp8_bytes = Vec::new();
        let mut exp_fp8 = Vec::new();
        let mut w_bf16_words = Vec::new();
        let mut x_bf16_words = Vec::new();
        let mut exp_bf16 = Vec::new();

        for _ in 0..n_cases {
            let w_raw = rng.gen_stress_bf16(BLOCK_K, 0.5, 6.0);
            let x_raw = rng.gen_stress_bf16(BLOCK_K, 0.5, 4.0);
            let mut w_arr = [0u16; BLOCK_K];
            let mut x_arr = [0u16; BLOCK_K];
            w_arr.copy_from_slice(&w_raw);
            x_arr.copy_from_slice(&x_raw);

            let (w_p4, w_sc4) = quant_mxfp4_vec32(&w_arr);
            let (x_q8, x_sc8) = quant_fp8_vec32(&x_arr);
            let (w_q8, w_sc8) = quant_fp8_vec32(&w_arr);

            let acc0 = rng.next_f32_centered() * 2.0;
            let r_mxfp4 = mxu_dot32_mxfp4_fp8(&w_p4, w_sc4, &x_q8, x_sc8, acc0);
            let r_fp8 = mxu_dot32_fp8_fp8(&w_q8, w_sc8, &x_q8, x_sc8, acc0);
            let r_bf16 = mxu_dot32_bf16_bf16(&w_arr, &x_arr, acc0);

            w_fp4_bytes.extend_from_slice(&w_p4);
            x_fp8_bytes.extend_from_slice(&x_q8);
            sc_bytes.push(w_sc4);
            sc_bytes.push(x_sc8);
            exp_mxfp4.push(acc0.to_bits());
            exp_mxfp4.push(r_mxfp4.to_bits());

            w_fp8_bytes.extend_from_slice(&w_q8);
            sc_fp8_bytes.push(w_sc8);
            sc_fp8_bytes.push(x_sc8);
            exp_fp8.push(acc0.to_bits());
            exp_fp8.push(r_fp8.to_bits());

            w_bf16_words.extend_from_slice(&w_arr);
            x_bf16_words.extend_from_slice(&x_arr);
            exp_bf16.push(acc0.to_bits());
            exp_bf16.push(r_bf16.to_bits());
        }

        entries.push(write_hex_u8(
            out_dir,
            "mxu_mxfp4_w.hex",
            &w_fp4_bytes,
            "16x Block-32 packed E2M1 weights (16B/case)",
        )?);
        entries.push(write_hex_u8(
            out_dir,
            "mxu_x_fp8.hex",
            &x_fp8_bytes,
            "16x Block-32 E4M3 activations (32B/case)",
        )?);
        entries.push(write_hex_u8(
            out_dir,
            "mxu_mxfp4_scales.hex",
            &sc_bytes,
            "16x (w_scale_e8m0, x_scale_e8m0) pairs",
        )?);
        entries.push(write_hex_u32(
            out_dir,
            "mxu_mxfp4_expected.hex",
            &exp_mxfp4,
            "16x (acc_in_fp32, dot_out_fp32) pairs",
        )?);

        entries.push(write_hex_u8(
            out_dir,
            "mxu_fp8_w.hex",
            &w_fp8_bytes,
            "16x Block-32 E4M3 weights (32B/case)",
        )?);
        entries.push(write_hex_u8(
            out_dir,
            "mxu_fp8_scales.hex",
            &sc_fp8_bytes,
            "16x (w_scale_e8m0, x_scale_e8m0) pairs",
        )?);
        entries.push(write_hex_u32(
            out_dir,
            "mxu_fp8_expected.hex",
            &exp_fp8,
            "16x (acc_in_fp32, dot_out_fp32) pairs",
        )?);

        entries.push(write_hex_u16(
            out_dir,
            "mxu_bf16_w.hex",
            &w_bf16_words,
            "16x Block-32 BF16 weights",
        )?);
        entries.push(write_hex_u16(
            out_dir,
            "mxu_bf16_x.hex",
            &x_bf16_words,
            "16x Block-32 BF16 activations",
        )?);
        entries.push(write_hex_u32(
            out_dir,
            "mxu_bf16_expected.hex",
            &exp_bf16,
            "16x (acc_in_fp32, dot_out_fp32) pairs",
        )?);

        // quant_fp8_b32 32x64 tile
        let q_in = rng.gen_stress_bf16(32 * 64, 0.25, 448.0);
        let (q_out, q_sc) = quant_fp8_b32(&q_in, 32, 64);
        entries.push(write_hex_u16(
            out_dir,
            "quant_fp8_b32_in.hex",
            &q_in,
            "32x64 BF16 input matrix for quant_fp8_b32",
        )?);
        entries.push(write_hex_u8(
            out_dir,
            "quant_fp8_b32_q.hex",
            &q_out,
            "32x64 quantized E4M3 output",
        )?);
        entries.push(write_hex_u8(
            out_dir,
            "quant_fp8_b32_scales.hex",
            &q_sc,
            "1x2 E8M0 block scales for quant_fp8_b32",
        )?);
    }

    // 2. KV FP4 Codec (G=32 E8M0 and G=16 E4M3)
    {
        let kv_src = rng.gen_stress_bf16(128, 0.8, 12.0);
        entries.push(write_hex_u16(
            out_dir,
            "kv_fp4_src_bf16.hex",
            &kv_src,
            "128-element BF16 KV input vector",
        )?);
        for (mode, tag) in [
            (KvFp4Mode::Grp32E8m0, "g32"),
            (KvFp4Mode::Grp16E4m3, "g16"),
        ] {
            let (packed, scales, _valid) = kv_fp4_pack(&kv_src, mode);
            let unpacked = kv_fp4_unpack(&packed, &scales, kv_src.len(), mode);
            entries.push(write_hex_u8(
                out_dir,
                &format!("kv_fp4_{tag}_data.hex"),
                &packed,
                &format!("KV FP4 {tag} packed E2M1 nibbles"),
            )?);
            entries.push(write_hex_u8(
                out_dir,
                &format!("kv_fp4_{tag}_scales.hex"),
                &scales,
                &format!("KV FP4 {tag} group scales"),
            )?);
            entries.push(write_hex_u16(
                out_dir,
                &format!("kv_fp4_{tag}_unpacked.hex"),
                &unpacked,
                &format!("KV FP4 {tag} bit-exact unpacked BF16"),
            )?);
        }
    }

    // 3. Sinkhorn 4x4 + HC Pre/Post Combine
    {
        let mut logits = [[0.0f32; HC_MULT]; HC_MULT];
        let mut logits_flat = Vec::with_capacity(16);
        for i in 0..HC_MULT {
            for j in 0..HC_MULT {
                let v = rng.next_f32_centered() * 3.0;
                logits[i][j] = v;
                logits_flat.push(v.to_bits());
            }
        }
        let comb = sinkhorn_4x4_mix(&logits, 4, 1e-6);
        let comb_flat: Vec<u32> = comb.iter().flatten().map(|v| v.to_bits()).collect();
        entries.push(write_hex_u32(
            out_dir,
            "sinkhorn_4x4_in.hex",
            &logits_flat,
            "4x4 Sinkhorn input logits (FP32 bits)",
        )?);
        entries.push(write_hex_u32(
            out_dir,
            "sinkhorn_4x4_out.hex",
            &comb_flat,
            "4x4 Sinkhorn iters=4 doubly-stochastic output (FP32 bits)",
        )?);

        let dim = 128;
        let highway = rng.gen_stress_bf16(HC_MULT * dim, 0.5, 4.0);
        let branch = rng.gen_stress_bf16(dim, 0.5, 4.0);
        let pre = [0.4f32, 0.3, 0.2, 0.1];
        let post = [0.5f32, 0.6, 0.7, 0.8];
        let pre_out = hc_pre_combine(&highway, &pre, dim);
        let post_out = hc_post_combine(&highway, &branch, &comb, &post, dim);
        entries.push(write_hex_u16(
            out_dir,
            "hc_highway_in.hex",
            &highway,
            "4x128 BF16 highway input",
        )?);
        entries.push(write_hex_u16(
            out_dir,
            "hc_pre_out.hex",
            &pre_out,
            "128 BF16 HC pre-combine output",
        )?);
        entries.push(write_hex_u16(
            out_dir,
            "hc_post_out.hex",
            &post_out,
            "4x128 BF16 HC post-combine output",
        )?);
    }

    // 4. Vector SFU (RMSNorm, SwiGLU, GELU, 1D/2D RoPE, Online Softmax)
    {
        let x = rng.gen_stress_bf16(128, 1.0, 8.0);
        let up = rng.gen_stress_bf16(128, 1.0, 8.0);
        let w: Vec<f32> = (0..128).map(|_| rng.next_f32_range(0.5, 1.5)).collect();
        let w_bits: Vec<u32> = w.iter().map(|v| v.to_bits()).collect();
        let rms_out = rmsnorm(&x, &w, 1e-6);
        let swi_out = swiglu_clamped(&x, &up, 7.0);
        let gelu_out = gelu_erf(&x);
        let (cos, sin) = rope_1d_yarn_table(32, 32, 16, 10_000.0, 2.0, 32.0, 1.0);
        let rope1d_out = rope_1d_yarn(&x[..32], 7, &cos, &sin, 32);
        let rope2d_out = rope_2d_vit(&x[..32], 2, 5, 10_000.0);
        let sm_in = rng.gen_stress_f32(32, 2.0);
        let sm_in_bits: Vec<u32> = sm_in.iter().map(|v| v.to_bits()).collect();
        let sm_out: Vec<u32> = online_softmax_with_sink(&sm_in, 0.25)
            .into_iter()
            .map(|v| v.to_bits())
            .collect();

        entries.push(write_hex_u16(out_dir, "sfu_x_in.hex", &x, "128 BF16 SFU input")?);
        entries.push(write_hex_u16(out_dir, "sfu_up_in.hex", &up, "128 BF16 SwiGLU up input")?);
        entries.push(write_hex_u32(out_dir, "sfu_rmsnorm_w.hex", &w_bits, "128 FP32 RMSNorm gamma")?);
        entries.push(write_hex_u16(out_dir, "sfu_rmsnorm_out.hex", &rms_out, "128 BF16 RMSNorm output")?);
        entries.push(write_hex_u16(out_dir, "sfu_swiglu_out.hex", &swi_out, "128 BF16 clamped SwiGLU output")?);
        entries.push(write_hex_u16(out_dir, "sfu_gelu_out.hex", &gelu_out, "128 BF16 GELU-erf output")?);
        entries.push(write_hex_u16(out_dir, "sfu_rope1d_out.hex", &rope1d_out, "32 BF16 1D YaRN RoPE pos=7 output")?);
        entries.push(write_hex_u16(out_dir, "sfu_rope2d_out.hex", &rope2d_out, "32 BF16 2D ViT RoPE (2,5) output")?);
        entries.push(write_hex_u32(out_dir, "sfu_softmax_in.hex", &sm_in_bits, "32 FP32 online softmax input")?);
        entries.push(write_hex_u32(out_dir, "sfu_softmax_out.hex", &sm_out, "32 FP32 online softmax (sink=0.25) output")?);
    }

    // 5. Sparse Indexer, MoE VL Router, Engram Hash, Vision 3x3 Unfold
    {
        let q = rng.gen_stress_bf16(4 * 32, 0.5, 3.0);
        let w = rng.gen_stress_bf16(4, 0.5, 2.0);
        let kc = rng.gen_stress_bf16(32 * 32, 0.5, 3.0);
        let (idx_scores, idx_topk) = sparse_indexer_relu_topk(&q, &w, &kc, 4, 32, 32, 8);
        let idx_sc_bits: Vec<u32> = idx_scores.iter().map(|v| v.to_bits()).collect();
        let idx_tk_u32: Vec<u32> = idx_topk.iter().map(|&i| i as u32).collect();
        entries.push(write_hex_u32(out_dir, "sparse_indexer_scores.hex", &idx_sc_bits, "32 FP32 ReLU indexer scores")?);
        entries.push(write_hex_u32(out_dir, "sparse_indexer_topk.hex", &idx_tk_u32, "Top-8 sparse indexer positions")?);

        let r_scores = rng.gen_stress_f32(16, 1.5);
        let r_bias = rng.gen_stress_f32(16, 0.3);
        let r_bias_vl = rng.gen_stress_f32(16, 0.6);
        let (ids_txt, w_txt) = moe_router_topk_vl(&r_scores, &r_bias, &r_bias_vl, 0, &[(2, 6)], 2, 1.0);
        let (ids_vl, w_vl) = moe_router_topk_vl(&r_scores, &r_bias, &r_bias_vl, 3, &[(2, 6)], 2, 1.0);
        let router_packed: Vec<u32> = vec![
            ids_txt[0] as u32,
            ids_txt[1] as u32,
            w_txt[0].to_bits(),
            w_txt[1].to_bits(),
            ids_vl[0] as u32,
            ids_vl[1] as u32,
            w_vl[0].to_bits(),
            w_vl[1].to_bits(),
        ];
        entries.push(write_hex_u32(
            out_dir,
            "moe_router_vl_out.hex",
            &router_packed,
            "MoE router text (pos=0) vs vision (pos=3) top-2 IDs and FP32 weights",
        )?);

        let mut engram_addrs = Vec::new();
        for h in 0..8usize {
            let (slot, addr) =
                engram_prime_hash_addr(&[17, 42, 99], h, 100_003, 0x13_0000_0000, 256);
            engram_addrs.push(slot);
            engram_addrs.push(addr);
        }
        entries.push(write_hex_u64(
            out_dir,
            "engram_prime_hash.hex",
            &engram_addrs,
            "8x (slot_idx, hbm_byte_addr) pairs for ngram=[17,42,99]",
        )?);

        let vis_in = rng.gen_stress_bf16(4 * 5 * 8, 0.5, 3.0);
        let vis_unfolded = vision_unfold_3x3(&vis_in, 4, 5, 8);
        entries.push(write_hex_u16(
            out_dir,
            "vision_unfold_in.hex",
            &vis_in,
            "4x5x8 BF16 vision patch grid",
        )?);
        entries.push(write_hex_u16(
            out_dir,
            "vision_unfold_out.hex",
            &vis_unfolded,
            "ceil(4/3)xceil(5/3)x8x9 BF16 unfolded patches",
        )?);
    }

    // 6. End-to-End gchip-tiny (4x gchiplet) Reference Run
    let model = GchipTinyModel::new(seed);
    let grid_h = 3usize;
    let grid_w = 3usize;
    let patches = rng.gen_stress_bf16(grid_h * grid_w * model.vision.patch_in_dim, 0.4, 3.0);
    // 1 vision tile (3x3 -> 1x1) placed at token pos 1 (IMAGE_TOKEN=240)
    let prompt = [5u32, model.profile.image_token_id, 19, 42, 77];
    let trace = model.run_e2e(1, &prompt, Some((&patches, grid_h, grid_w, 1)), 8);

    entries.push(write_hex_u32(
        out_dir,
        "gchip_tiny_prompt.hex",
        &trace.prompt_tokens,
        "gchip-tiny E2E prompt token IDs (with IMAGE_TOKEN=240 at pos=1)",
    )?);
    entries.push(write_hex_u16(
        out_dir,
        "gchip_tiny_vision_out.hex",
        &trace.vision_out_bf16,
        "gchip-tiny Phase 1 VisionPrefill output BF16",
    )?);
    entries.push(write_hex_u16(
        out_dir,
        "gchip_tiny_prefill_hidden.hex",
        &trace.prefill_last_hidden_bf16,
        "gchip-tiny Phase 2 BackbonePrefill final hidden BF16",
    )?);
    entries.push(write_hex_u32(
        out_dir,
        "gchip_tiny_generated_tokens.hex",
        &trace.generated_tokens,
        "gchip-tiny Phase 3/4 DSPark accepted token IDs",
    )?);

    // 7. Write JSON manifest (zero external dependencies)
    let profile = ArchProfile::gchip_tiny();
    let mut json = String::new();
    let _ = writeln!(json, "{{");
    let _ = writeln!(json, "  \"schema_version\": \"gc-golden-v1\",");
    let _ = writeln!(json, "  \"seed\": {},", seed);
    let _ = writeln!(json, "  \"profile\": \"{}\",", profile.name);
    let _ = writeln!(
        json,
        "  \"gchip_tiny_generated_tokens\": {:?},",
        trace.generated_tokens
    );
    let _ = writeln!(
        json,
        "  \"gchip_tiny_accepted_batches\": {},",
        trace.accepted_batches.len()
    );
    let _ = writeln!(json, "  \"vectors\": [");
    for (idx, e) in entries.iter().enumerate() {
        let comma = if idx + 1 < entries.len() { "," } else { "" };
        let _ = writeln!(
            json,
            "    {{\"file\": \"{}\", \"word_bits\": {}, \"words\": {}, \"fnv1a_64\": \"0x{:016x}\", \"description\": \"{}\"}}{}",
            e.file, e.word_bits, e.words, e.fnv1a, e.description, comma
        );
    }
    let _ = writeln!(json, "  ]");
    let _ = writeln!(json, "}}");
    fs::write(out_dir.join("manifest.json"), json.as_bytes())?;

    Ok(entries.len())
}
