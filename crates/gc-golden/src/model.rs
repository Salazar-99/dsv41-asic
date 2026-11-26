//! End-to-end deterministic `gchip-tiny` (`4x gchiplet`, `dim=128`, `layers=4`,
//! `mtp=1`, `experts=16`, `tp=4`) reference model executing all 4 hardware FSM phases:
//! `VisionPrefill -> BackbonePrefill -> DsparkDraft -> VerifyAccept`.

use crate::ops::{
    engram_prime_hash_addr, gelu_erf, hc_post_combine, hc_pre_combine, kv_fp4_pack, kv_fp4_unpack,
    moe_router_topk_vl, mxu_dot32_bf16_bf16, mxu_dot32_fp8_fp8, mxu_dot32_mxfp4_fp8,
    online_softmax_with_sink, quant_fp8_b32, quant_fp8_vec32, quant_mxfp4_vec32, rmsnorm,
    rope_1d_yarn, rope_1d_yarn_table, rope_2d_vit, sinkhorn_4x4_mix, sparse_indexer_relu_topk,
    swiglu_clamped, vision_unfold_3x3, KvFp4Mode,
};
use crate::prng::XorShift64Star;
use gc_types::{
    bf16_to_f32, f32_to_bf16_rne, ArchProfile, GcHostTokBatch, BLOCK_K, HC_MULT, TP_WAYS,
};

pub const EOS_TOKEN_ID: u32 = 2;

/// Block-32 MXFP4 matrix `[rows, cols]` where `cols % 32 == 0`.
#[derive(Clone, Debug)]
pub struct Mxfp4Matrix {
    pub rows: usize,
    pub cols: usize,
    /// Packed E2M1 nibbles: `rows * (cols / 2)` bytes.
    pub data: Vec<u8>,
    /// E8M0 scales: `rows * (cols / 32)` bytes.
    pub scales: Vec<u8>,
}

impl Mxfp4Matrix {
    pub fn from_bf16(w_bf16: &[u16], rows: usize, cols: usize) -> Self {
        assert_eq!(cols % BLOCK_K, 0);
        assert_eq!(w_bf16.len(), rows * cols);
        let kb = cols / BLOCK_K;
        let mut data = Vec::with_capacity(rows * cols / 2);
        let mut scales = Vec::with_capacity(rows * kb);
        for r in 0..rows {
            for b in 0..kb {
                let mut blk = [0u16; BLOCK_K];
                let off = r * cols + b * BLOCK_K;
                blk.copy_from_slice(&w_bf16[off..off + BLOCK_K]);
                let (packed, sc) = quant_mxfp4_vec32(&blk);
                data.extend_from_slice(&packed);
                scales.push(sc);
            }
        }
        Self {
            rows,
            cols,
            data,
            scales,
        }
    }

    /// Matrix-vector product `y = W * x` using `mxu_dot32_mxfp4_fp8`.
    pub fn matvec(&self, x_bf16: &[u16]) -> Vec<f32> {
        assert_eq!(x_bf16.len(), self.cols);
        let kb = self.cols / BLOCK_K;
        let mut x_q = Vec::with_capacity(kb);
        for b in 0..kb {
            let mut blk = [0u16; BLOCK_K];
            blk.copy_from_slice(&x_bf16[b * BLOCK_K..(b + 1) * BLOCK_K]);
            x_q.push(quant_fp8_vec32(&blk));
        }
        let mut out = vec![0.0f32; self.rows];
        for r in 0..self.rows {
            let mut acc = 0.0f32;
            for b in 0..kb {
                let w_off = (r * kb + b) * 16;
                let mut w_blk = [0u8; 16];
                w_blk.copy_from_slice(&self.data[w_off..w_off + 16]);
                let w_sc = self.scales[r * kb + b];
                let (ref x_blk, x_sc) = x_q[b];
                acc = mxu_dot32_mxfp4_fp8(&w_blk, w_sc, x_blk, x_sc, acc);
            }
            out[r] = acc;
        }
        out
    }
}

/// Block-32 FP8 matrix `[rows, cols]` where `rows % 32 == 0 && cols % 32 == 0`.
#[derive(Clone, Debug)]
pub struct Fp8Matrix {
    pub rows: usize,
    pub cols: usize,
    pub data: Vec<u8>,
    pub scales: Vec<u8>,
}

impl Fp8Matrix {
    pub fn from_bf16(w_bf16: &[u16], rows: usize, cols: usize) -> Self {
        let (data, scales) = quant_fp8_b32(w_bf16, rows, cols);
        Self {
            rows,
            cols,
            data,
            scales,
        }
    }

    /// Matrix-vector product `y = W * x` using `mxu_dot32_fp8_fp8`.
    pub fn matvec(&self, x_bf16: &[u16]) -> Vec<f32> {
        assert_eq!(x_bf16.len(), self.cols);
        let kb = self.cols / BLOCK_K;
        let mut x_q = Vec::with_capacity(kb);
        for b in 0..kb {
            let mut blk = [0u16; BLOCK_K];
            blk.copy_from_slice(&x_bf16[b * BLOCK_K..(b + 1) * BLOCK_K]);
            x_q.push(quant_fp8_vec32(&blk));
        }
        let mut out = vec![0.0f32; self.rows];
        for r in 0..self.rows {
            let mut acc = 0.0f32;
            let rb = r / BLOCK_K;
            for b in 0..kb {
                let w_off = r * self.cols + b * BLOCK_K;
                let mut w_blk = [0u8; BLOCK_K];
                w_blk.copy_from_slice(&self.data[w_off..w_off + BLOCK_K]);
                let w_sc = self.scales[rb * kb + b];
                let (ref x_blk, x_sc) = x_q[b];
                acc = mxu_dot32_fp8_fp8(&w_blk, w_sc, x_blk, x_sc, acc);
            }
            out[r] = acc;
        }
        out
    }
}

/// BF16 matrix `[rows, cols]` using `mxu_dot32_bf16_bf16`.
#[derive(Clone, Debug)]
pub struct Bf16Matrix {
    pub rows: usize,
    pub cols: usize,
    pub data: Vec<u16>,
}

impl Bf16Matrix {
    pub fn matvec(&self, x_bf16: &[u16]) -> Vec<f32> {
        assert_eq!(x_bf16.len(), self.cols);
        let kb = self.cols / BLOCK_K;
        let rem = self.cols % BLOCK_K;
        let mut out = vec![0.0f32; self.rows];
        for r in 0..self.rows {
            let mut acc = 0.0f32;
            let base = r * self.cols;
            for b in 0..kb {
                let mut w_blk = [0u16; BLOCK_K];
                let mut x_blk = [0u16; BLOCK_K];
                w_blk.copy_from_slice(&self.data[base + b * BLOCK_K..base + (b + 1) * BLOCK_K]);
                x_blk.copy_from_slice(&x_bf16[b * BLOCK_K..(b + 1) * BLOCK_K]);
                acc = mxu_dot32_bf16_bf16(&w_blk, &x_blk, acc);
            }
            for c in kb * BLOCK_K..kb * BLOCK_K + rem {
                acc += bf16_to_f32(self.data[base + c]) * bf16_to_f32(x_bf16[c]);
            }
            out[r] = acc;
        }
        out
    }
}

/// Per-rank sharded expert weights (`inter_per_rank = 32`).
#[derive(Clone, Debug)]
pub struct ExpertShardMxfp4 {
    pub w_gate: Mxfp4Matrix,
    pub w_up: Mxfp4Matrix,
    pub w_down: Mxfp4Matrix,
}

#[derive(Clone, Debug)]
pub struct SharedExpertShardFp8 {
    pub w_gate: Fp8Matrix,
    pub w_up: Fp8Matrix,
    pub w_down: Fp8Matrix,
}

/// Per-rank sharded layer weights for one `gchiplet` (`rank = 0..3`).
#[derive(Clone, Debug)]
pub struct LayerRankShard {
    pub wq: Fp8Matrix,
    pub wk: Fp8Matrix,
    pub wv: Fp8Matrix,
    pub wo: Fp8Matrix,
    pub attn_sink: Vec<f32>,
    pub routed_experts: Vec<ExpertShardMxfp4>,
    pub shared_expert: SharedExpertShardFp8,
}

/// Replicated/SRAM-pinned layer control weights + 4-rank HBM shards.
#[derive(Clone, Debug)]
pub struct BackboneLayer {
    pub layer_id: usize,
    pub has_engram: bool,
    pub kv_mode: KvFp4Mode,
    pub attn_norm: Vec<f32>,
    pub ffn_norm: Vec<f32>,
    pub hc_attn_logits: [[f32; HC_MULT]; HC_MULT],
    pub hc_attn_pre: [f32; HC_MULT],
    pub hc_attn_post: [f32; HC_MULT],
    pub hc_ffn_logits: [[f32; HC_MULT]; HC_MULT],
    pub hc_ffn_pre: [f32; HC_MULT],
    pub hc_ffn_post: [f32; HC_MULT],
    pub router_gate: Bf16Matrix,
    pub router_bias: Vec<f32>,
    pub router_bias_vl: Vec<f32>,
    pub idx_w: Vec<u16>,
    pub engram_table: Vec<u16>,
    pub engram_table_size: u64,
    pub ranks: [LayerRankShard; TP_WAYS],
}

/// Vision Tower for `gchip-tiny` (`vision_dim=64`, `inter=128`, 3x3 unfold + aligner).
#[derive(Clone, Debug)]
pub struct VisionTower {
    pub patch_in_dim: usize,
    pub patch_proj: Bf16Matrix,
    pub norm1: Vec<f32>,
    pub wqkv: Bf16Matrix,
    pub wo: Bf16Matrix,
    pub norm2: Vec<f32>,
    pub w_gate: Bf16Matrix,
    pub w_up: Bf16Matrix,
    pub w_down: Bf16Matrix,
    pub align1: Bf16Matrix,
    pub align2: Bf16Matrix,
}

/// DSPark MTP draft layer (`mtp_routed_experts=8`, `top_k=2`) + Markov/Confidence heads.
#[derive(Clone, Debug)]
pub struct DsparkMtp {
    pub norm: Vec<f32>,
    pub router_gate: Bf16Matrix,
    pub router_bias: Vec<f32>,
    pub experts: [Vec<ExpertShardMxfp4>; TP_WAYS],
    pub markov_proj: Bf16Matrix,
    pub conf_weight: Vec<f32>,
    pub conf_bias: f32,
}

/// Compressed `kv_fp4` cache entry for one token on one rank.
#[derive(Clone, Debug)]
struct KvFp4Slot {
    k_data: Vec<u8>,
    k_scales: Vec<u8>,
    v_data: Vec<u8>,
    v_scales: Vec<u8>,
    kc_idx: Vec<u16>,
}

/// Complete `gchip-tiny` (`4x gchiplet`) deterministic reference model.
#[derive(Clone, Debug)]
pub struct GchipTinyModel {
    pub seed: u64,
    pub profile: ArchProfile,
    pub embed_table: Vec<u16>,
    pub vision: VisionTower,
    pub layers: Vec<BackboneLayer>,
    pub final_norm: Vec<f32>,
    pub lm_head_ranks: [Fp8Matrix; TP_WAYS],
    pub dspark: DsparkMtp,
    pub rope_cos: Vec<f32>,
    pub rope_sin: Vec<f32>,
}

/// Deterministic trace recorded by running `GchipTinyModel::run_e2e`.
#[derive(Clone, Debug)]
pub struct GoldenRunTrace {
    pub seed: u64,
    pub prompt_tokens: Vec<u32>,
    pub image_spans: Vec<(usize, usize)>,
    pub vision_out_bf16: Vec<u16>,
    pub prefill_last_hidden_bf16: Vec<u16>,
    pub draft_steps: Vec<Vec<u32>>,
    pub accepted_batches: Vec<GcHostTokBatch>,
    pub generated_tokens: Vec<u32>,
}

impl GchipTinyModel {
    /// Builds a deterministic `gchip-tiny` model from `seed`, including 40x outliers,
    /// exact zeros, and saturation bounds in its synthetic weights.
    pub fn new(seed: u64) -> Self {
        let profile = ArchProfile::gchip_tiny();
        profile.validate().expect("gchip-tiny profile valid");
        let mut rng = XorShift64Star::new(seed);

        let dim = profile.model_dim;
        let inter_r = profile.inter_per_gchiplet(); // 32
        let heads_r = profile.heads_per_gchiplet(); // 2
        let hd = profile.head_dim; // 32
        let qkv_r = heads_r * hd; // 64
        let vdim = profile.vision_dim; // 64
        let vinter = profile.vision_inter_dim; // 128

        let embed_table = rng.gen_stress_bf16(profile.vocab_size * dim, 0.25, 4.0);

        // Vision tower (patch_in_dim = 32 for fast gchip-tiny synthesis)
        let patch_in_dim = 32;
        let vision = VisionTower {
            patch_in_dim,
            patch_proj: Bf16Matrix {
                rows: vdim,
                cols: patch_in_dim,
                data: rng.gen_stress_bf16(vdim * patch_in_dim, 0.15, 3.0),
            },
            norm1: (0..vdim).map(|_| rng.next_f32_range(0.8, 1.2)).collect(),
            wqkv: Bf16Matrix {
                rows: 3 * vdim,
                cols: vdim,
                data: rng.gen_stress_bf16(3 * vdim * vdim, 0.12, 3.0),
            },
            wo: Bf16Matrix {
                rows: vdim,
                cols: vdim,
                data: rng.gen_stress_bf16(vdim * vdim, 0.12, 3.0),
            },
            norm2: (0..vdim).map(|_| rng.next_f32_range(0.8, 1.2)).collect(),
            w_gate: Bf16Matrix {
                rows: vinter,
                cols: vdim,
                data: rng.gen_stress_bf16(vinter * vdim, 0.12, 3.0),
            },
            w_up: Bf16Matrix {
                rows: vinter,
                cols: vdim,
                data: rng.gen_stress_bf16(vinter * vdim, 0.12, 3.0),
            },
            w_down: Bf16Matrix {
                rows: vdim,
                cols: vinter,
                data: rng.gen_stress_bf16(vdim * vinter, 0.12, 3.0),
            },
            align1: Bf16Matrix {
                rows: dim,
                cols: vdim * 9,
                data: rng.gen_stress_bf16(dim * vdim * 9, 0.08, 3.0),
            },
            align2: Bf16Matrix {
                rows: dim,
                cols: dim,
                data: rng.gen_stress_bf16(dim * dim, 0.10, 3.0),
            },
        };

        let mut layers = Vec::with_capacity(profile.n_layers);
        for l in 0..profile.n_layers {
            let has_engram = profile.engram_layers.contains(&l);
            let kv_mode = if l % 2 == 0 {
                KvFp4Mode::Grp32E8m0
            } else {
                KvFp4Mode::Grp16E4m3
            };
            let mut hc_attn_logits = [[0.0f32; HC_MULT]; HC_MULT];
            let mut hc_ffn_logits = [[0.0f32; HC_MULT]; HC_MULT];
            for i in 0..HC_MULT {
                for j in 0..HC_MULT {
                    let diag = if i == j { 1.5 } else { -0.2 };
                    hc_attn_logits[i][j] = diag + rng.next_f32_centered() * 0.4;
                    hc_ffn_logits[i][j] = diag + rng.next_f32_centered() * 0.4;
                }
            }
            let hc_attn_pre = [
                rng.next_f32_range(0.15, 0.45),
                rng.next_f32_range(0.15, 0.45),
                rng.next_f32_range(0.15, 0.45),
                rng.next_f32_range(0.15, 0.45),
            ];
            let hc_attn_post = [
                rng.next_f32_range(0.2, 0.6),
                rng.next_f32_range(0.2, 0.6),
                rng.next_f32_range(0.2, 0.6),
                rng.next_f32_range(0.2, 0.6),
            ];
            let hc_ffn_pre = [
                rng.next_f32_range(0.15, 0.45),
                rng.next_f32_range(0.15, 0.45),
                rng.next_f32_range(0.15, 0.45),
                rng.next_f32_range(0.15, 0.45),
            ];
            let hc_ffn_post = [
                rng.next_f32_range(0.2, 0.6),
                rng.next_f32_range(0.2, 0.6),
                rng.next_f32_range(0.2, 0.6),
                rng.next_f32_range(0.2, 0.6),
            ];

            let mut make_rank = || {
                let wq = Fp8Matrix::from_bf16(&rng.gen_stress_bf16(qkv_r * dim, 0.12, 4.0), qkv_r, dim);
                let wk = Fp8Matrix::from_bf16(&rng.gen_stress_bf16(qkv_r * dim, 0.12, 4.0), qkv_r, dim);
                let wv = Fp8Matrix::from_bf16(&rng.gen_stress_bf16(qkv_r * dim, 0.12, 4.0), qkv_r, dim);
                let wo = Fp8Matrix::from_bf16(&rng.gen_stress_bf16(dim * qkv_r, 0.12, 4.0), dim, qkv_r);
                let attn_sink = (0..heads_r).map(|_| rng.next_f32_range(-1.0, 0.5)).collect();

                let mut routed_experts = Vec::with_capacity(profile.n_routed_experts);
                for _ in 0..profile.n_routed_experts {
                    let w_gate = Mxfp4Matrix::from_bf16(
                        &rng.gen_stress_bf16(inter_r * dim, 0.12, 6.0),
                        inter_r,
                        dim,
                    );
                    let w_up = Mxfp4Matrix::from_bf16(
                        &rng.gen_stress_bf16(inter_r * dim, 0.12, 6.0),
                        inter_r,
                        dim,
                    );
                    let w_down = Mxfp4Matrix::from_bf16(
                        &rng.gen_stress_bf16(dim * inter_r, 0.12, 6.0),
                        dim,
                        inter_r,
                    );
                    routed_experts.push(ExpertShardMxfp4 {
                        w_gate,
                        w_up,
                        w_down,
                    });
                }

                let shared_expert = SharedExpertShardFp8 {
                    w_gate: Fp8Matrix::from_bf16(
                        &rng.gen_stress_bf16(inter_r * dim, 0.10, 4.0),
                        inter_r,
                        dim,
                    ),
                    w_up: Fp8Matrix::from_bf16(
                        &rng.gen_stress_bf16(inter_r * dim, 0.10, 4.0),
                        inter_r,
                        dim,
                    ),
                    w_down: Fp8Matrix::from_bf16(
                        &rng.gen_stress_bf16(dim * inter_r, 0.10, 4.0),
                        dim,
                        inter_r,
                    ),
                };

                LayerRankShard {
                    wq,
                    wk,
                    wv,
                    wo,
                    attn_sink,
                    routed_experts,
                    shared_expert,
                }
            };

            let ranks = [make_rank(), make_rank(), make_rank(), make_rank()];
            let engram_table_size = 127u64; // Prime modulus for gchip-tiny
            let engram_table = if has_engram {
                rng.gen_stress_bf16((engram_table_size as usize) * dim, 0.08, 3.0)
            } else {
                Vec::new()
            };

            layers.push(BackboneLayer {
                layer_id: l,
                has_engram,
                kv_mode,
                attn_norm: (0..dim).map(|_| rng.next_f32_range(0.85, 1.15)).collect(),
                ffn_norm: (0..dim).map(|_| rng.next_f32_range(0.85, 1.15)).collect(),
                hc_attn_logits,
                hc_attn_pre,
                hc_attn_post,
                hc_ffn_logits,
                hc_ffn_pre,
                hc_ffn_post,
                router_gate: Bf16Matrix {
                    rows: profile.n_routed_experts,
                    cols: dim,
                    data: rng.gen_stress_bf16(profile.n_routed_experts * dim, 0.15, 3.0),
                },
                router_bias: (0..profile.n_routed_experts)
                    .map(|_| rng.next_f32_centered() * 0.2)
                    .collect(),
                router_bias_vl: (0..profile.n_routed_experts)
                    .map(|_| rng.next_f32_centered() * 0.35)
                    .collect(),
                idx_w: rng.gen_stress_bf16(heads_r, 0.5, 2.0),
                engram_table,
                engram_table_size,
                ranks,
            });
        }

        let final_norm = (0..dim).map(|_| rng.next_f32_range(0.9, 1.1)).collect();
        let vocab_r = profile.vocab_per_gchiplet(); // 64
        let lm_head_ranks = [
            Fp8Matrix::from_bf16(&rng.gen_stress_bf16(vocab_r * dim, 0.18, 4.0), vocab_r, dim),
            Fp8Matrix::from_bf16(&rng.gen_stress_bf16(vocab_r * dim, 0.18, 4.0), vocab_r, dim),
            Fp8Matrix::from_bf16(&rng.gen_stress_bf16(vocab_r * dim, 0.18, 4.0), vocab_r, dim),
            Fp8Matrix::from_bf16(&rng.gen_stress_bf16(vocab_r * dim, 0.18, 4.0), vocab_r, dim),
        ];

        // DSPark MTP layer
        let mtp_norm: Vec<f32> = (0..dim).map(|_| rng.next_f32_range(0.9, 1.1)).collect();
        let mtp_router_gate = Bf16Matrix {
            rows: profile.mtp_routed_experts,
            cols: dim,
            data: rng.gen_stress_bf16(profile.mtp_routed_experts * dim, 0.15, 3.0),
        };
        let mtp_router_bias: Vec<f32> = (0..profile.mtp_routed_experts)
            .map(|_| rng.next_f32_centered() * 0.2)
            .collect();
        let make_mtp_experts = |r: &mut XorShift64Star| {
            let mut exps = Vec::with_capacity(profile.mtp_routed_experts);
            for _ in 0..profile.mtp_routed_experts {
                exps.push(ExpertShardMxfp4 {
                    w_gate: Mxfp4Matrix::from_bf16(
                        &r.gen_stress_bf16(inter_r * dim, 0.12, 6.0),
                        inter_r,
                        dim,
                    ),
                    w_up: Mxfp4Matrix::from_bf16(
                        &r.gen_stress_bf16(inter_r * dim, 0.12, 6.0),
                        inter_r,
                        dim,
                    ),
                    w_down: Mxfp4Matrix::from_bf16(
                        &r.gen_stress_bf16(dim * inter_r, 0.12, 6.0),
                        dim,
                        inter_r,
                    ),
                });
            }
            exps
        };
        let mtp_experts = [
            make_mtp_experts(&mut rng),
            make_mtp_experts(&mut rng),
            make_mtp_experts(&mut rng),
            make_mtp_experts(&mut rng),
        ];

        let dspark = DsparkMtp {
            norm: mtp_norm,
            router_gate: mtp_router_gate,
            router_bias: mtp_router_bias,
            experts: mtp_experts,
            markov_proj: Bf16Matrix {
                rows: dim,
                cols: dim,
                data: rng.gen_stress_bf16(dim * dim, 0.15, 3.0),
            },
            conf_weight: (0..dim).map(|_| rng.next_f32_centered() * 0.1).collect(),
            conf_bias: 0.4,
        };

        let (rope_cos, rope_sin) = rope_1d_yarn_table(hd, 256, 64, 10_000.0, 2.0, 32.0, 1.0);

        Self {
            seed,
            profile,
            embed_table,
            vision,
            layers,
            final_norm,
            lm_head_ranks,
            dspark,
            rope_cos,
            rope_sin,
        }
    }

    /// Phase 1 (`FSM_VISION_PREFILL`): ViT block + 2D RoPE + 3x3 Unfold + Align1 (GELU) + Align2.
    pub fn run_vision_prefill(&self, patches_bf16: &[u16], grid_h: usize, grid_w: usize) -> Vec<u16> {
        let n_patches = grid_h * grid_w;
        let vdim = self.profile.vision_dim;
        let v_heads = 4usize;
        let v_hd = vdim / v_heads; // 16
        assert_eq!(patches_bf16.len(), n_patches * self.vision.patch_in_dim);

        // 1. Patch projection
        let mut h = vec![0u16; n_patches * vdim];
        for p in 0..n_patches {
            let x = &patches_bf16[p * self.vision.patch_in_dim..(p + 1) * self.vision.patch_in_dim];
            let proj = self.vision.patch_proj.matvec(x);
            for d in 0..vdim {
                h[p * vdim + d] = f32_to_bf16_rne(proj[d]);
            }
        }

        // 2. ViT Block: RMSNorm -> QKV -> 2D RoPE -> Dense SDPA -> O -> Residual
        let mut q_all = vec![0u16; n_patches * vdim];
        let mut k_all = vec![0u16; n_patches * vdim];
        let mut v_all = vec![0u16; n_patches * vdim];
        for p in 0..n_patches {
            let r = p / grid_w;
            let c = p % grid_w;
            let xn = rmsnorm(&h[p * vdim..(p + 1) * vdim], &self.vision.norm1, 1e-6);
            let qkv = self.vision.wqkv.matvec(&xn);
            for hd_i in 0..v_heads {
                let mut qh = vec![0u16; v_hd];
                let mut kh = vec![0u16; v_hd];
                for d in 0..v_hd {
                    qh[d] = f32_to_bf16_rne(qkv[hd_i * v_hd + d]);
                    kh[d] = f32_to_bf16_rne(qkv[vdim + hd_i * v_hd + d]);
                    v_all[p * vdim + hd_i * v_hd + d] =
                        f32_to_bf16_rne(qkv[2 * vdim + hd_i * v_hd + d]);
                }
                let qh_rot = rope_2d_vit(&qh, r, c, 10_000.0);
                let kh_rot = rope_2d_vit(&kh, r, c, 10_000.0);
                q_all[p * vdim + hd_i * v_hd..p * vdim + (hd_i + 1) * v_hd]
                    .copy_from_slice(&qh_rot);
                k_all[p * vdim + hd_i * v_hd..p * vdim + (hd_i + 1) * v_hd]
                    .copy_from_slice(&kh_rot);
            }
        }

        let scale = 1.0 / (v_hd as f32).sqrt();
        for p in 0..n_patches {
            let mut attn_cat = vec![0u16; vdim];
            for hd_i in 0..v_heads {
                let mut scores = vec![0.0f32; n_patches];
                for j in 0..n_patches {
                    let mut dot = 0.0f32;
                    for d in 0..v_hd {
                        dot += bf16_to_f32(q_all[p * vdim + hd_i * v_hd + d])
                            * bf16_to_f32(k_all[j * vdim + hd_i * v_hd + d]);
                    }
                    scores[j] = dot * scale;
                }
                let probs = online_softmax_with_sink(&scores, f32::NEG_INFINITY);
                for d in 0..v_hd {
                    let mut acc = 0.0f32;
                    for j in 0..n_patches {
                        acc += probs[j] * bf16_to_f32(v_all[j * vdim + hd_i * v_hd + d]);
                    }
                    attn_cat[hd_i * v_hd + d] = f32_to_bf16_rne(acc);
                }
            }
            let o = self.vision.wo.matvec(&attn_cat);
            for d in 0..vdim {
                let res = bf16_to_f32(h[p * vdim + d]) + o[d];
                h[p * vdim + d] = f32_to_bf16_rne(res);
            }
            // RMSNorm -> SwiGLU -> Residual
            let xn2 = rmsnorm(&h[p * vdim..(p + 1) * vdim], &self.vision.norm2, 1e-6);
            let gate: Vec<u16> = self.vision.w_gate.matvec(&xn2).into_iter().map(f32_to_bf16_rne).collect();
            let up: Vec<u16> = self.vision.w_up.matvec(&xn2).into_iter().map(f32_to_bf16_rne).collect();
            let swi = swiglu_clamped(&gate, &up, 7.0);
            let ffn = self.vision.w_down.matvec(&swi);
            for d in 0..vdim {
                let res = bf16_to_f32(h[p * vdim + d]) + ffn[d];
                h[p * vdim + d] = f32_to_bf16_rne(res);
            }
        }

        // 3. 3x3 Unfold -> Align1 (GELU) -> Align2
        let unfolded = vision_unfold_3x3(&h, grid_h, grid_w, vdim);
        let nh = grid_h.div_ceil(3);
        let nw = grid_w.div_ceil(3);
        let n_tiles = nh * nw;
        let dim = self.profile.model_dim;
        let mut aligned = vec![0u16; n_tiles * dim];
        for t in 0..n_tiles {
            let tile_in = &unfolded[t * vdim * 9..(t + 1) * vdim * 9];
            let a1_raw: Vec<u16> = self
                .vision
                .align1
                .matvec(tile_in)
                .into_iter()
                .map(f32_to_bf16_rne)
                .collect();
            let a1_gelu = gelu_erf(&a1_raw);
            let a2 = self.vision.align2.matvec(&a1_gelu);
            for d in 0..dim {
                aligned[t * dim + d] = f32_to_bf16_rne(a2[d]);
            }
        }
        aligned
    }

    /// Simulates UCIe BF16 Reduce-Scatter + All-Gather sum across all 4 `gchiplet` ranks.
    fn ucie_allreduce_bf16(partials: &[Vec<f32>; TP_WAYS], dim: usize) -> Vec<u16> {
        let mut out = vec![0u16; dim];
        for d in 0..dim {
            let mut sum = 0.0f32;
            for r in 0..TP_WAYS {
                // Quantize each rank's partial to BF16 (matching UCIe 256-bit BF16 flit wire format)
                sum += bf16_to_f32(f32_to_bf16_rne(partials[r][d]));
            }
            out[d] = f32_to_bf16_rne(sum);
        }
        out
    }

    /// Executes one token through all 4 backbone layers across 4 sharded `gchiplet` ranks,
    /// appending compressed `kv_fp4` cache slots. Returns `(final_hidden_bf16, argmax_token)`.
    fn forward_backbone_token(
        &self,
        token_id: u32,
        pos: usize,
        prev_tokens: &[u32],
        vision_embed: Option<&[u16]>,
        image_spans: &[(usize, usize)],
        kv_cache: &mut [Vec<Vec<KvFp4Slot>>], // [layer][rank][time]
    ) -> (Vec<u16>, u32) {
        let dim = self.profile.model_dim;
        let heads_r = self.profile.heads_per_gchiplet();
        let hd = self.profile.head_dim;

        // Initialize 4-stream Hyper-Connection highway
        let mut highway = vec![0u16; HC_MULT * dim];
        let base_emb = if let Some(v) = vision_embed {
            v
        } else {
            let tok = (token_id as usize) % self.profile.vocab_size;
            &self.embed_table[tok * dim..(tok + 1) * dim]
        };
        for c in 0..HC_MULT {
            highway[c * dim..(c + 1) * dim].copy_from_slice(base_emb);
        }

        for layer in &self.layers {
            // --- Attention sub-block ---
            let x_attn_in = hc_pre_combine(&highway, &layer.hc_attn_pre, dim);
            let x_norm = rmsnorm(&x_attn_in, &layer.attn_norm, 1e-6);

            let mut attn_partials: [Vec<f32>; TP_WAYS] = std::array::from_fn(|_| vec![0.0f32; dim]);
            for rank in 0..TP_WAYS {
                let rshard = &layer.ranks[rank];
                let q_raw = rshard.wq.matvec(&x_norm);
                let k_raw = rshard.wk.matvec(&x_norm);
                let v_raw = rshard.wv.matvec(&x_norm);

                let mut q_rot = vec![0u16; heads_r * hd];
                let mut k_rot = vec![0u16; heads_r * hd];
                let v_bf16: Vec<u16> = v_raw.iter().map(|&v| f32_to_bf16_rne(v)).collect();

                for h in 0..heads_r {
                    let qh: Vec<u16> = q_raw[h * hd..(h + 1) * hd]
                        .iter()
                        .map(|&v| f32_to_bf16_rne(v))
                        .collect();
                    let kh: Vec<u16> = k_raw[h * hd..(h + 1) * hd]
                        .iter()
                        .map(|&v| f32_to_bf16_rne(v))
                        .collect();
                    let qr = rope_1d_yarn(&qh, pos, &self.rope_cos, &self.rope_sin, hd);
                    let kr = rope_1d_yarn(&kh, pos, &self.rope_cos, &self.rope_sin, hd);
                    q_rot[h * hd..(h + 1) * hd].copy_from_slice(&qr);
                    k_rot[h * hd..(h + 1) * hd].copy_from_slice(&kr);
                }

                // Pack KV into kv_fp4 (G=32 E8M0 or G=16 E4M3) and append to cache
                let (k_data, k_scales, _) = kv_fp4_pack(&k_rot, layer.kv_mode);
                let (v_data, v_scales, _) = kv_fp4_pack(&v_bf16, layer.kv_mode);
                let kc_idx = k_rot[..hd].to_vec();
                kv_cache[layer.layer_id][rank].push(KvFp4Slot {
                    k_data,
                    k_scales,
                    v_data,
                    v_scales,
                    kc_idx,
                });

                let seq_len = kv_cache[layer.layer_id][rank].len();
                // Sparse indexer selects top-K historical positions (up to 8 in gchip-tiny)
                let mut kc_hist = Vec::with_capacity(seq_len * hd);
                for slot in &kv_cache[layer.layer_id][rank] {
                    kc_hist.extend_from_slice(&slot.kc_idx);
                }
                let (_idx_scores, topk_pos) = sparse_indexer_relu_topk(
                    &q_rot,
                    &layer.idx_w,
                    &kc_hist,
                    heads_r,
                    hd,
                    seq_len,
                    8,
                );

                let scale = 1.0 / (hd as f32).sqrt();
                let mut attn_out_r = vec![0u16; heads_r * hd];
                // Unpack selected KV slots via kv_fp4_unpack
                let unpacked_kv: Vec<(Vec<u16>, Vec<u16>)> = topk_pos
                    .iter()
                    .map(|&t| {
                        let slot = &kv_cache[layer.layer_id][rank][t];
                        (
                            kv_fp4_unpack(&slot.k_data, &slot.k_scales, heads_r * hd, layer.kv_mode),
                            kv_fp4_unpack(&slot.v_data, &slot.v_scales, heads_r * hd, layer.kv_mode),
                        )
                    })
                    .collect();

                for h in 0..heads_r {
                    let mut scores = Vec::with_capacity(unpacked_kv.len());
                    for (k_u, _) in &unpacked_kv {
                        let mut dot = 0.0f32;
                        for d in 0..hd {
                            dot += bf16_to_f32(q_rot[h * hd + d])
                                * bf16_to_f32(k_u[h * hd + d]);
                        }
                        scores.push(dot * scale);
                    }
                    let probs = online_softmax_with_sink(&scores, rshard.attn_sink[h]);
                    for d in 0..hd {
                        let mut acc = 0.0f32;
                        for (idx_i, (_, v_u)) in unpacked_kv.iter().enumerate() {
                            acc += probs[idx_i] * bf16_to_f32(v_u[h * hd + d]);
                        }
                        attn_out_r[h * hd + d] = f32_to_bf16_rne(acc);
                    }
                }
                attn_partials[rank] = rshard.wo.matvec(&attn_out_r);
            }

            let mut attn_reduced = Self::ucie_allreduce_bf16(&attn_partials, dim);

            // Engram conditional memory gather on Layer 1
            if layer.has_engram {
                let prev = prev_tokens.last().copied().unwrap_or(0);
                let ngram = [prev, token_id];
                let (slot, _addr) = engram_prime_hash_addr(
                    &ngram,
                    0,
                    layer.engram_table_size,
                    0x13_0000_0000,
                    (dim * 2) as u64,
                );
                let off = (slot as usize) * dim;
                for d in 0..dim {
                    let v = bf16_to_f32(attn_reduced[d])
                        + 0.25 * bf16_to_f32(layer.engram_table[off + d]);
                    attn_reduced[d] = f32_to_bf16_rne(v);
                }
            }

            let comb_attn =
                sinkhorn_4x4_mix(&layer.hc_attn_logits, self.profile.hc_sinkhorn_iters, 1e-6);
            highway = hc_post_combine(&highway, &attn_reduced, &comb_attn, &layer.hc_attn_post, dim);

            // --- MoE FFN sub-block ---
            let x_ffn_in = hc_pre_combine(&highway, &layer.hc_ffn_pre, dim);
            let x_ffn_norm = rmsnorm(&x_ffn_in, &layer.ffn_norm, 1e-6);
            let raw_scores = layer.router_gate.matvec(&x_ffn_norm);
            let (exp_ids, exp_weights) = moe_router_topk_vl(
                &raw_scores,
                &layer.router_bias,
                &layer.router_bias_vl,
                pos,
                image_spans,
                self.profile.top_k_experts,
                1.0,
            );

            let mut ffn_partials: [Vec<f32>; TP_WAYS] = std::array::from_fn(|_| vec![0.0f32; dim]);
            for rank in 0..TP_WAYS {
                let rshard = &layer.ranks[rank];
                // Shared FP8 expert
                let sg: Vec<u16> = rshard
                    .shared_expert
                    .w_gate
                    .matvec(&x_ffn_norm)
                    .into_iter()
                    .map(f32_to_bf16_rne)
                    .collect();
                let su: Vec<u16> = rshard
                    .shared_expert
                    .w_up
                    .matvec(&x_ffn_norm)
                    .into_iter()
                    .map(f32_to_bf16_rne)
                    .collect();
                let sact = swiglu_clamped(&sg, &su, 7.0);
                let mut acc = rshard.shared_expert.w_down.matvec(&sact);

                // Active Routed MXFP4 experts
                for (&eid, &ew) in exp_ids.iter().zip(exp_weights.iter()) {
                    let exp = &rshard.routed_experts[eid];
                    let eg: Vec<u16> = exp
                        .w_gate
                        .matvec(&x_ffn_norm)
                        .into_iter()
                        .map(f32_to_bf16_rne)
                        .collect();
                    let eu: Vec<u16> = exp
                        .w_up
                        .matvec(&x_ffn_norm)
                        .into_iter()
                        .map(f32_to_bf16_rne)
                        .collect();
                    let eact = swiglu_clamped(&eg, &eu, 7.0);
                    let edown = exp.w_down.matvec(&eact);
                    for d in 0..dim {
                        acc[d] += ew * edown[d];
                    }
                }
                ffn_partials[rank] = acc;
            }

            let ffn_reduced = Self::ucie_allreduce_bf16(&ffn_partials, dim);
            let comb_ffn =
                sinkhorn_4x4_mix(&layer.hc_ffn_logits, self.profile.hc_sinkhorn_iters, 1e-6);
            highway = hc_post_combine(&highway, &ffn_reduced, &comb_ffn, &layer.hc_ffn_post, dim);
        }

        // Collapse 4-stream highway by stream mean -> final RMSNorm -> sharded LM Head
        let mut h_final = vec![0u16; dim];
        for d in 0..dim {
            let mut s = 0.0f32;
            for c in 0..HC_MULT {
                s += bf16_to_f32(highway[c * dim + d]);
            }
            h_final[d] = f32_to_bf16_rne(s * 0.25);
        }
        let h_norm = rmsnorm(&h_final, &self.final_norm, 1e-6);
        let argmax = self.lm_head_argmax(&h_norm);
        (h_norm, argmax)
    }

    /// Sharded LM head across 4 `gchiplet` ranks + UCIe `TopkLogitSync` global argmax.
    fn lm_head_argmax(&self, h_norm: &[u16]) -> u32 {
        let vocab_r = self.profile.vocab_per_gchiplet();
        let mut best_id = 0u32;
        let mut best_val = f32::NEG_INFINITY;
        for rank in 0..TP_WAYS {
            let logits = self.lm_head_ranks[rank].matvec(h_norm);
            for (local_i, &v) in logits.iter().enumerate() {
                let global_id = (rank * vocab_r + local_i) as u32;
                if v > best_val {
                    best_val = v;
                    best_id = global_id;
                }
            }
        }
        best_id
    }

    /// Phase 3 (`FSM_DSPARK_DRAFT`): runs 1 MTP layer + Markov rounds + confidence gate
    /// to emit `1..=DSPARK_BLK` candidate draft tokens.
    fn run_dspark_draft(&self, hidden_bf16: &[u16], anchor_tok: u32) -> Vec<u32> {
        let dim = self.profile.model_dim;
        let mut cur_h = hidden_bf16.to_vec();
        let mut cur_tok = anchor_tok;
        let mut drafts = Vec::with_capacity(self.profile.dspark_blk);

        for step in 0..self.profile.dspark_blk {
            let tok_idx = (cur_tok as usize) % self.profile.vocab_size;
            let tok_emb = &self.embed_table[tok_idx * dim..(tok_idx + 1) * dim];
            let mut fused = vec![0u16; dim];
            for d in 0..dim {
                fused[d] = f32_to_bf16_rne(0.5 * (bf16_to_f32(cur_h[d]) + bf16_to_f32(tok_emb[d])));
            }
            let xn = rmsnorm(&fused, &self.dspark.norm, 1e-6);
            let scores = self.dspark.router_gate.matvec(&xn);
            let (ids, weights) = moe_router_topk_vl(
                &scores,
                &self.dspark.router_bias,
                &self.dspark.router_bias,
                step,
                &[],
                self.profile.mtp_top_k_experts,
                1.0,
            );
            let mut partials: [Vec<f32>; TP_WAYS] = std::array::from_fn(|_| vec![0.0f32; dim]);
            for rank in 0..TP_WAYS {
                let mut acc = vec![0.0f32; dim];
                for (&eid, &ew) in ids.iter().zip(weights.iter()) {
                    let exp = &self.dspark.experts[rank][eid];
                    let g: Vec<u16> = exp.w_gate.matvec(&xn).into_iter().map(f32_to_bf16_rne).collect();
                    let u: Vec<u16> = exp.w_up.matvec(&xn).into_iter().map(f32_to_bf16_rne).collect();
                    let act = swiglu_clamped(&g, &u, 7.0);
                    let down = exp.w_down.matvec(&act);
                    for d in 0..dim {
                        acc[d] += ew * down[d];
                    }
                }
                partials[rank] = acc;
            }
            let delta = Self::ucie_allreduce_bf16(&partials, dim);
            let mut next_h = vec![0u16; dim];
            for d in 0..dim {
                next_h[d] = f32_to_bf16_rne(bf16_to_f32(cur_h[d]) + bf16_to_f32(delta[d]));
            }
            let markov_h: Vec<u16> = self
                .dspark
                .markov_proj
                .matvec(&next_h)
                .into_iter()
                .map(f32_to_bf16_rne)
                .collect();
            let draft_tok = self.lm_head_argmax(&markov_h);
            drafts.push(draft_tok);

            // Confidence check (always emit at least 1 draft token, stop early if low confidence)
            let mut conf_logit = self.dspark.conf_bias;
            for d in 0..dim {
                conf_logit += self.dspark.conf_weight[d] * bf16_to_f32(markov_h[d]);
            }
            let conf = 1.0 / (1.0 + (-conf_logit).exp());
            cur_h = next_h;
            cur_tok = draft_tok;
            if conf < 0.2 && step >= 1 {
                break;
            }
        }
        drafts
    }

    /// Runs the full 4-Phase end-to-end `gchip-tiny` sequence:
    /// `VisionPrefill -> BackbonePrefill -> DsparkDraft -> VerifyAccept`.
    pub fn run_e2e(
        &self,
        seq_id: u32,
        prompt_tokens: &[u32],
        image_patches: Option<(&[u16], usize, usize, usize)>, // (patches, grid_h, grid_w, span_start)
        max_new_tokens: usize,
    ) -> GoldenRunTrace {
        let dim = self.profile.model_dim;
        let mut kv_cache: Vec<Vec<Vec<KvFp4Slot>>> = (0..self.profile.n_layers)
            .map(|_| (0..TP_WAYS).map(|_| Vec::new()).collect())
            .collect();

        // Phase 1: Vision Prefill
        let mut image_spans = Vec::new();
        let mut vision_out_bf16 = Vec::new();
        if let Some((patches, gh, gw, span_start)) = image_patches {
            vision_out_bf16 = self.run_vision_prefill(patches, gh, gw);
            let n_vis_tokens = vision_out_bf16.len() / dim;
            image_spans.push((span_start, span_start + n_vis_tokens));
        }

        // Phase 2: Backbone Prefill
        let mut history = Vec::with_capacity(prompt_tokens.len() + max_new_tokens);
        let mut last_hidden = vec![0u16; dim];
        let mut anchor_tok = 0u32;
        for (pos, &tok) in prompt_tokens.iter().enumerate() {
            let vis_slice = if let Some(&(start, end)) = image_spans.first() {
                if pos >= start && pos < end {
                    let v_idx = pos - start;
                    Some(&vision_out_bf16[v_idx * dim..(v_idx + 1) * dim])
                } else {
                    None
                }
            } else {
                None
            };
            let (h, next_tok) = self.forward_backbone_token(
                tok,
                pos,
                &history,
                vis_slice,
                &image_spans,
                &mut kv_cache,
            );
            history.push(tok);
            last_hidden = h;
            anchor_tok = next_tok;
        }
        let prefill_last_hidden_bf16 = last_hidden.clone();

        // Phase 3 & 4: DSPark Draft + Verify/Accept loop
        let mut generated = Vec::new();
        let mut draft_steps = Vec::new();
        let mut accepted_batches = Vec::new();
        let mut step_idx = 0u32;
        let mut pos = prompt_tokens.len();

        while generated.len() < max_new_tokens {
            let drafts = self.run_dspark_draft(&last_hidden, anchor_tok);
            draft_steps.push(drafts.clone());

            // Verify batch: [anchor_tok, drafts[0..k_draft]]
            let mut verify_inputs = Vec::with_capacity(1 + drafts.len());
            verify_inputs.push(anchor_tok);
            verify_inputs.extend_from_slice(&drafts);

            let kv_len_before = kv_cache[0][0].len();
            let mut verify_hiddens = Vec::with_capacity(verify_inputs.len());
            let mut target_nexts = Vec::with_capacity(verify_inputs.len());
            let mut temp_hist = history.clone();

            for (i, &tok) in verify_inputs.iter().enumerate() {
                let (h, tgt) = self.forward_backbone_token(
                    tok,
                    pos + i,
                    &temp_hist,
                    None,
                    &image_spans,
                    &mut kv_cache,
                );
                temp_hist.push(tok);
                verify_hiddens.push(h);
                target_nexts.push(tgt);
            }

            // Greedy speculative verification: accept anchor_tok, then match each draft[i] == target_nexts[i]
            let mut accepted = Vec::with_capacity(1 + drafts.len());
            accepted.push(anchor_tok);
            let mut matched = 0usize;
            for (i, &d_tok) in drafts.iter().enumerate() {
                if accepted.len() >= max_new_tokens - generated.len() {
                    break;
                }
                if d_tok == target_nexts[i] {
                    accepted.push(d_tok);
                    matched += 1;
                } else {
                    // Bonus correction token from target
                    accepted.push(target_nexts[i]);
                    break;
                }
            }
            // If all drafts matched and we still have budget, take the final bonus token
            if matched == drafts.len()
                && accepted.len() < max_new_tokens - generated.len()
                && accepted.len() < 9
            {
                accepted.push(target_nexts[drafts.len()]);
            }

            // Truncate at EOS if present
            let mut is_eos = false;
            if let Some(eos_pos) = accepted.iter().position(|&t| t == EOS_TOKEN_ID) {
                accepted.truncate(eos_pos + 1);
                is_eos = true;
            }

            let n_acc = accepted.len();
            // Commit only the accepted KV cache slots (rollback rejected speculative slots)
            let commit_kv_len = kv_len_before + n_acc.min(verify_inputs.len());
            for l in 0..self.profile.n_layers {
                for r in 0..TP_WAYS {
                    kv_cache[l][r].truncate(commit_kv_len);
                }
            }

            // Update anchor & hidden state from the last verified position
            let last_v_idx = (n_acc - 1).min(verify_hiddens.len() - 1);
            last_hidden = verify_hiddens[last_v_idx].clone();
            anchor_tok = target_nexts[last_v_idx];

            for &t in &accepted {
                history.push(t);
                generated.push(t);
            }
            pos += n_acc;

            let mut token_ids = [0u32; 9];
            for (i, &t) in accepted.iter().take(9).enumerate() {
                token_ids[i] = t;
            }
            // Deterministic synthetic cycle count for trace metadata
            let step_cycles: u32 = (128 + 32 * verify_inputs.len() as u32) & 0x7f_ffff;
            let status_and_cycles =
                ((n_acc as u32) << 24) | ((is_eos as u32) << 23) | step_cycles;

            accepted_batches.push(GcHostTokBatch {
                seq_id,
                step_idx,
                new_pos: pos as u32,
                status_and_cycles,
                token_ids,
                reserved: [0u8; 12],
            });
            step_idx += 1;

            if is_eos {
                break;
            }
        }

        GoldenRunTrace {
            seed: self.seed,
            prompt_tokens: prompt_tokens.to_vec(),
            image_spans,
            vision_out_bf16,
            prefill_last_hidden_bf16,
            draft_steps,
            accepted_batches,
            generated_tokens: generated,
        }
    }
}
