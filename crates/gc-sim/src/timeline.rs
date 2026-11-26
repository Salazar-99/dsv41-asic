//! Full 4-Phase Cycle Timeline & Roofline Simulator for `gchip` (`4x gchiplet` TP=4).
//!
//! Models:
//! - Phase 1 (`FSM_VISION_PREFILL`): ViT blocks, 3x3 patch unfold DMA, Align1/2 -> Highway SRAM
//! - Phase 2 (`FSM_BACKBONE_40L`): 40-layer MLA + Sparse Indexer + Engram overlap + SRAM-pinned MoE
//!   (for both 1M-token chunked prefill and DSPark verify batches)
//! - Phase 3 (`FSM_DSPARK_DRAFT`): 3x MTP layers + SRAM-pinned Markov & Confidence heads
//! - Phase 4 (`FSM_VERIFY_ACCEPT`): Draft verification, `kv_fp4` commit, `TOK_RING` + `msi_x_irq`
//! - UCIe 2x2 Mesh (`~90` Reduce-Scatters per DSPark `blk=8` step)

use gc_types::{ArchProfile, MxuMode, PwrMode};

use crate::hbm::{AccessPattern, HbmGen};
use crate::node::NodeTech;
use crate::sram::{SramAllocation, SramCapacity};

/// Top-level simulation configuration for a `gchip` / `gbox` design point.
#[derive(Clone, Debug)]
pub struct SimConfig {
    pub profile: ArchProfile,
    pub node: NodeTech,
    pub hbm: HbmGen,
    pub sram: SramCapacity,
    pub pwr_mode: PwrMode,
    /// Optional custom HBM bandwidth cap in TB/s (used only when `pwr_mode == PwrMode::Custom`).
    pub custom_hbm_cap_tb_s: Option<f64>,
    /// Mean accepted tokens per DSPark speculative decode step (`5.6` for `gchip-full` `blk=8`).
    pub accepted_tokens_per_step: f64,
    /// Ambient room air temperature in degrees Celsius (`25.0 C` nominal desktop).
    pub ambient_c: f64,
    /// Include `+100W` reverse USB-C laptop Power Delivery in `gbox` wall-plug power total.
    pub include_laptop_pd_100w: bool,
}

impl SimConfig {
    /// Production `gchip-full` (2nm GT2N, 16x HBM4, 128 MB/die SRAM, `Turbo770W`).
    pub fn gchip_full_turbo() -> Self {
        Self {
            profile: ArchProfile::gchip_full(),
            node: NodeTech::Gt2n2nm,
            hbm: HbmGen::Hbm4,
            sram: SramCapacity::Mb128,
            pwr_mode: PwrMode::Turbo770W,
            custom_hbm_cap_tb_s: None,
            accepted_tokens_per_step: 5.6,
            ambient_c: 25.0,
            include_laptop_pd_100w: true,
        }
    }

    /// Production `gchip-full` in whisper-quiet `Eco300W` mode (`~11 TB/s` token-bucket throttle).
    pub fn gchip_full_eco() -> Self {
        let mut cfg = Self::gchip_full_turbo();
        cfg.pwr_mode = PwrMode::Eco300W;
        cfg
    }

    /// Production `gchip-full` in `Sleep48W` standby mode.
    pub fn gchip_full_sleep() -> Self {
        let mut cfg = Self::gchip_full_turbo();
        cfg.pwr_mode = PwrMode::Sleep48W;
        cfg
    }

    /// Regression `gchip-tiny` (`4x gchiplet`, `2 gcore/die`, `dspark_blk=4`).
    pub fn gchip_tiny_turbo() -> Self {
        Self {
            profile: ArchProfile::gchip_tiny(),
            node: NodeTech::Gt2n2nm,
            hbm: HbmGen::Hbm4,
            sram: SramCapacity::Mb128,
            pwr_mode: PwrMode::Turbo770W,
            custom_hbm_cap_tb_s: None,
            accepted_tokens_per_step: 3.1,
            ambient_c: 25.0,
            include_laptop_pd_100w: false,
        }
    }

    /// Peak `gchip` (`4x gchiplet`) MXU throughput in TFLOP/s for the given precision mode.
    pub fn peak_tflops(&self, mode: MxuMode) -> f64 {
        let total_gcores = (self.profile.tp_ways * self.profile.gcores_per_die) as f64;
        // 16x32x32 = 16,384 MACs/cycle = 32,768 FLOPs/cycle for MXFP4 & FP8; half-rate for BF16.
        let flops_per_gcore_cycle = match mode {
            MxuMode::Mxfp4XFp8 | MxuMode::Fp8XFp8 => 32_768.0,
            MxuMode::Bf16XBf16 => 16_384.0,
        };
        // FLOPs/cycle * GHz / 1000 = TFLOP/s
        total_gcores * flops_per_gcore_cycle * self.node.params().clock_ghz / 1000.0
    }
}

/// Phase 1 (`FSM_VISION_PREFILL`) cycle timeline report.
#[derive(Clone, Copy, Debug)]
pub struct VisionPrefillReport {
    pub n_patches: usize,
    pub n_vit_blocks: usize,
    pub total_cycles: u64,
    pub latency_ms: f64,
    pub hbm_bytes: f64,
    pub mxu_flops: f64,
    pub mxu_utilization: f64,
}

/// Phase 2 (`FSM_BACKBONE_40L` Prefill) 1M-token prompt prefill report.
#[derive(Clone, Copy, Debug)]
pub struct PromptPrefillReport {
    pub prompt_tokens: usize,
    pub chunk_size: usize,
    pub total_cycles: u64,
    pub ttft_s: f64,
    pub prefill_tok_s: f64,
    pub hbm_bytes_total: f64,
    pub avg_hbm_bw_tb_s: f64,
    pub mxu_utilization: f64,
    pub ucie_reduce_scatters: usize,
}

/// Full DSPark `blk=8` speculative decode step timeline report (Phases 2, 3, and 4).
#[derive(Clone, Copy, Debug)]
pub struct DecodeStepReport {
    pub verify_batch_m: usize,
    pub accepted_tokens: f64,
    pub unique_experts_per_layer: f64,
    pub expert_shard_mb_per_die: f64,
    /// Phase 2: 40-layer backbone verification cycles.
    pub backbone_verify_cycles: u64,
    /// Phase 3: 3-layer DSPark MTP draft + Markov/Confidence head cycles.
    pub dspark_draft_cycles: u64,
    /// Phase 4: Verify/accept, `kv_fp4` commit, `TOK_RING` DMA + `msi_x_irq` cycles.
    pub verify_accept_cycles: u64,
    /// UCIe 2x2 mesh Reduce-Scatter / All-Gather cycles across the step.
    pub ucie_comm_cycles: u64,
    /// Total UCIe collective ops in the step (`~90` for `gchip-full`).
    pub ucie_reduce_scatters: usize,
    /// Extra HBM cycles incurred if SRAM spills (0 on `128 MB/die`).
    pub sram_spill_cycles: u64,
    pub total_cycles: u64,
    pub step_ms: f64,
    pub decode_tok_s: f64,
    pub hbm_bytes_per_step: f64,
    pub avg_hbm_bw_tb_s: f64,
    pub mxu_utilization: f64,
    pub engram_overlap_saved_us: f64,
    pub hbm_energy_mj: f64,
    pub compute_energy_mj: f64,
}

/// Expected number of unique routed experts activated across a batch of `m` tokens
/// selecting `top_k` of `n_experts` uniformly (coupon-collector / occupancy expectation).
#[inline]
pub fn expected_unique_experts(n_experts: usize, top_k: usize, m: usize) -> f64 {
    let e = n_experts as f64;
    let p_not_chosen = (1.0 - (top_k as f64) / e).clamp(0.0, 1.0);
    e * (1.0 - p_not_chosen.powi(m as i32))
}

/// Exact MXFP4 expert shard size per `gchiplet` in bytes (`gate`, `up`, `down` projections,
/// 4-bit weights + 1-byte E8M0 shared scale per K=32 elements = 0.53125 B/param).
#[inline]
pub fn expert_shard_bytes_per_die(profile: &ArchProfile) -> f64 {
    let params_per_die = 3.0 * (profile.model_dim as f64) * (profile.inter_per_gchiplet() as f64);
    params_per_die * (0.5 + 1.0 / 32.0)
}

/// Estimate UCIe 2x2 mesh Reduce-Scatter latency in clock cycles for a `(m x model_dim)` BF16 tensor.
fn ucie_reduce_scatter_cycles(profile: &ArchProfile, m: usize, clock_ghz: f64) -> f64 {
    // 256-bit flit interface across 2 orthogonal mesh edges per gchiplet:
    // ~512 GB/s bidirectional per edge in 2x2 mesh + 85 ns PHY/protocol hop latency.
    let tensor_bytes = (m * profile.model_dim * 2) as f64;
    let transfer_bytes = tensor_bytes * 0.75; // 3/4 of tensor traverses mesh in TP=4 Reduce-Scatter
    let mesh_bw_bytes_per_ns = 256.0; // effective 256 GB/s per die across 2 edges
    let hop_latency_ns = 85.0;
    let total_ns = hop_latency_ns + transfer_bytes / mesh_bw_bytes_per_ns;
    total_ns * clock_ghz
}

/// Simulate Phase 1 (`FSM_VISION_PREFILL`) for a single high-resolution image.
pub fn simulate_vision_prefill(cfg: &SimConfig) -> VisionPrefillReport {
    let p = &cfg.profile;
    let clock_ghz = cfg.node.params().clock_ghz;
    let is_tiny = p.gcores_per_die <= 4;

    let n_patches = if is_tiny { 64 } else { 4096 };
    let n_vit_blocks = if is_tiny { 2 } else { 24 };
    let d = p.vision_dim as f64;
    let inter = p.vision_inter_dim as f64;
    let n = n_patches as f64;

    // ViT BF16 FLOPs per block: QKV (6 n d^2) + O (2 n d^2) + Dense SDPA (4 n^2 d) + SwiGLU (6 n d inter)
    let flops_per_block = 8.0 * n * d * d + 4.0 * n * n * d + 6.0 * n * d * inter;
    let align_flops = 2.0 * (n / 9.0) * (9.0 * d * (p.model_dim as f64) + (p.model_dim as f64) * (p.model_dim as f64));
    let total_flops = flops_per_block * (n_vit_blocks as f64) + align_flops;

    // Vision tower weights (~0.9 GB BF16 on gchip-full, scaled on tiny) streamed once from HBM.
    let weight_bytes_per_block = (4.0 * d * d + 3.0 * d * inter) * 2.0;
    let hbm_bytes = weight_bytes_per_block * (n_vit_blocks as f64)
        + (n * d * 2.0) * 2.0; // patch ingress + unfold workspace

    if cfg.pwr_mode == PwrMode::Sleep48W {
        return VisionPrefillReport {
            n_patches,
            n_vit_blocks,
            total_cycles: 0,
            latency_ms: 0.0,
            hbm_bytes,
            mxu_flops: total_flops,
            mxu_utilization: 0.0,
        };
    }

    let peak_bf16_flops_per_cycle =
        (p.tp_ways * p.gcores_per_die) as f64 * 16_384.0 * 0.78; // 78% sustained BF16 pipeline eff
    let compute_cycles = total_flops / peak_bf16_flops_per_cycle;

    let hbm_stats = cfg.hbm.estimate_transfer(
        hbm_bytes,
        AccessPattern::DenseWeightStream,
        cfg.pwr_mode,
        clock_ghz,
        cfg.custom_hbm_cap_tb_s,
    );
    // 3x3 Unfold DMA + Highway Pack overhead
    let dma_overhead_cycles = (n_patches as f64) * 12.0;
    let total_cycles = compute_cycles.max(hbm_stats.total_cycles) + dma_overhead_cycles;
    let latency_ms = total_cycles / (clock_ghz * 1e6);
    let ideal_compute_cycles =
        total_flops / ((p.tp_ways * p.gcores_per_die) as f64 * 16_384.0);
    let mxu_utilization = (ideal_compute_cycles / total_cycles).clamp(0.0, 1.0);

    VisionPrefillReport {
        n_patches,
        n_vit_blocks,
        total_cycles: total_cycles.ceil() as u64,
        latency_ms,
        hbm_bytes,
        mxu_flops: total_flops,
        mxu_utilization,
    }
}

/// Simulate Phase 2 (`FSM_BACKBONE_40L`) chunked prefill for `prompt_tokens` (e.g., `1_048_576` for 1M context).
pub fn simulate_prompt_prefill(cfg: &SimConfig, prompt_tokens: usize) -> PromptPrefillReport {
    let p = &cfg.profile;
    let clock_ghz = cfg.node.params().clock_ghz;
    let is_tiny = p.gcores_per_die <= 4;
    let chunk_size = if is_tiny { 64 } else { 4096 }.min(prompt_tokens.max(1));
    let n_chunks = prompt_tokens.div_ceil(chunk_size);

    if cfg.pwr_mode == PwrMode::Sleep48W {
        return PromptPrefillReport {
            prompt_tokens,
            chunk_size,
            total_cycles: 0,
            ttft_s: 0.0,
            prefill_tok_s: 0.0,
            hbm_bytes_total: 0.0,
            avg_hbm_bw_tb_s: 0.0,
            mxu_utilization: 0.0,
            ucie_reduce_scatters: 0,
        };
    }

    let d = p.model_dim as f64;
    let inter = p.moe_inter_dim as f64;
    let h = p.n_heads as f64;
    let hd = p.head_dim as f64;
    let top_k_kv = if is_tiny { 32.0 } else { 2048.0 }; // ReLU Sparse Indexer keeps Top-K KV tokens

    // Per-chunk, per-layer compute FLOPs:
    // - MLA projections + sparse attention over Top-K KV tokens
    // - MoE routed (top_k) + 1 shared expert
    let c = chunk_size as f64;
    let mla_proj_flops = 2.0 * c * (d * 2048.0 + d * (h * hd) * 0.5 + (h * hd) * d);
    let sparse_attn_flops = 4.0 * c * top_k_kv * h * (hd * 0.5);
    let moe_flops = 6.0 * c * d * inter * ((p.top_k_experts + 1) as f64);
    let layer_flops = mla_proj_flops + sparse_attn_flops + moe_flops;

    // Sustained MXU FLOPs/cycle (~76% efficiency on chunked prefill GEMMs)
    let peak_flops_per_cycle = (p.tp_ways * p.gcores_per_die) as f64 * 32_768.0;
    let layer_compute_cycles = layer_flops / (peak_flops_per_cycle * 0.76);

    // Per-chunk, per-layer HBM bytes:
    // Across a 4096-token chunk, nearly all routed experts are touched once; weights amortized over chunk!
    let unique_exp = expected_unique_experts(p.n_routed_experts, p.top_k_experts, chunk_size);
    let expert_bytes_chip = unique_exp * expert_shard_bytes_per_die(p) * (p.tp_ways as f64);
    let shared_bytes_chip =
        3.0 * d * (p.inter_per_gchiplet() as f64) * 1.03125 * (p.tp_ways as f64);
    let mla_weight_bytes_chip = (d / 5120.0).powi(2) * 11.5 * 1024.0 * 1024.0 * (p.tp_ways as f64);
    // KV cache write + sparse KV read for chunk
    let kv_bytes_chip = c * 576.0 * 0.53125 * 2.0 + c.min(top_k_kv) * 576.0 * 0.53125;
    let layer_hbm_bytes = expert_bytes_chip + shared_bytes_chip + mla_weight_bytes_chip + kv_bytes_chip;

    let layer_hbm_stats = cfg.hbm.estimate_transfer(
        layer_hbm_bytes,
        AccessPattern::ExpertShardStream,
        cfg.pwr_mode,
        clock_ghz,
        cfg.custom_hbm_cap_tb_s,
    );

    // Engram gathers on `engram_layers` overlapped with MLA
    let engram_bytes_per_engram_layer = c * 8.0 * d; // 8 prime-hash FP8 probes per token
    let engram_stats = cfg.hbm.estimate_transfer(
        engram_bytes_per_engram_layer,
        AccessPattern::EngramRandomGather,
        cfg.pwr_mode,
        clock_ghz,
        cfg.custom_hbm_cap_tb_s,
    );

    // 2x UCIe Reduce-Scatter per layer per chunk (Attn + MoE)
    let layer_ucie_cycles = 2.0 * ucie_reduce_scatter_cycles(p, chunk_size, clock_ghz);

    let mut chunk_cycles = 0.0;
    let mut chunk_hbm_bytes = 0.0;
    for layer_idx in 0..p.n_layers {
        let mut hbm_cyc = layer_hbm_stats.total_cycles;
        chunk_hbm_bytes += layer_hbm_bytes;
        if p.engram_layers.contains(&layer_idx) {
            // Engram DMA runs in parallel with MLA compute; only excess over MLA compute stalls.
            let mla_cyc = (mla_proj_flops + sparse_attn_flops) / (peak_flops_per_cycle * 0.72);
            let engram_excess = (engram_stats.total_cycles - mla_cyc).max(0.0);
            hbm_cyc += engram_excess;
            chunk_hbm_bytes += engram_bytes_per_engram_layer;
        }
        chunk_cycles += layer_compute_cycles.max(hbm_cyc) + layer_ucie_cycles;
    }

    let total_cycles = chunk_cycles * (n_chunks as f64);
    let hbm_bytes_total = chunk_hbm_bytes * (n_chunks as f64);
    let ttft_s = total_cycles / (clock_ghz * 1e9);
    let prefill_tok_s = (prompt_tokens as f64) / ttft_s;
    let avg_hbm_bw_tb_s = (hbm_bytes_total / ttft_s) / 1e12;
    let ideal_compute_cycles =
        (layer_flops * (p.n_layers as f64) * (n_chunks as f64)) / peak_flops_per_cycle;
    let mxu_utilization = (ideal_compute_cycles / total_cycles).clamp(0.0, 1.0);
    let ucie_reduce_scatters = 2 * p.n_layers * n_chunks;

    PromptPrefillReport {
        prompt_tokens,
        chunk_size,
        total_cycles: total_cycles.ceil() as u64,
        ttft_s,
        prefill_tok_s,
        hbm_bytes_total,
        avg_hbm_bw_tb_s,
        mxu_utilization,
        ucie_reduce_scatters,
    }
}

/// Simulate one full DSPark speculative decode step (`FSM_DSPARK_DRAFT` + `FSM_BACKBONE_40L` verify
/// + `FSM_VERIFY_ACCEPT`) across 40 backbone + 3 MTP layers and ~90 UCIe 2x2 mesh Reduce-Scatters.
pub fn simulate_decode_step(cfg: &SimConfig) -> DecodeStepReport {
    let p = &cfg.profile;
    let clock_ghz = cfg.node.params().clock_ghz;
    let m = p.dspark_blk + 1; // Verify batch: [anchor, draft_0 .. draft_{blk-1}]
    let sram = SramAllocation::compute(p, cfg.sram, clock_ghz);
    let unique_experts = expected_unique_experts(p.n_routed_experts, p.top_k_experts, m);
    let shard_bytes_die = expert_shard_bytes_per_die(p);
    let shard_mb_die = shard_bytes_die / (1024.0 * 1024.0);
    let ucie_ops = 2 * p.n_layers + 2 * p.n_mtp_layers + 4; // 80 + 6 + 4 = 90 for gchip-full

    if cfg.pwr_mode == PwrMode::Sleep48W {
        return DecodeStepReport {
            verify_batch_m: m,
            accepted_tokens: 0.0,
            unique_experts_per_layer: unique_experts,
            expert_shard_mb_per_die: shard_mb_die,
            backbone_verify_cycles: 0,
            dspark_draft_cycles: 0,
            verify_accept_cycles: 0,
            ucie_comm_cycles: 0,
            ucie_reduce_scatters: ucie_ops,
            sram_spill_cycles: 0,
            total_cycles: 0,
            step_ms: 0.0,
            decode_tok_s: 0.0,
            hbm_bytes_per_step: 0.0,
            avg_hbm_bw_tb_s: 0.0,
            mxu_utilization: 0.0,
            engram_overlap_saved_us: 0.0,
            hbm_energy_mj: 0.0,
            compute_energy_mj: 0.0,
        };
    }

    let d = p.model_dim as f64;
    let inter = p.moe_inter_dim as f64;
    let h = p.n_heads as f64;
    let hd = p.head_dim as f64;
    let is_tiny = p.gcores_per_die <= 4;
    let peak_flops_per_cycle = (p.tp_ways * p.gcores_per_die) as f64 * 32_768.0;

    // -----------------------------------------------------------------------
    // Phase 2: 40-Layer Backbone Verification (m = dspark_blk + 1)
    // -----------------------------------------------------------------------
    let expert_bytes_layer = unique_experts * shard_bytes_die * (p.tp_ways as f64);
    let shared_bytes_layer =
        3.0 * d * (p.inter_per_gchiplet() as f64) * 1.03125 * (p.tp_ways as f64);
    let mla_weight_bytes_layer = (d / 5120.0).powi(2) * 11.5 * 1024.0 * 1024.0 * (p.tp_ways as f64);
    // Sparse KV cache read: Top-K=2048 tokens (32 on tiny) in kv_fp4 (G=32 -> 0.53125 B/elem)
    let top_k_kv = if is_tiny { 32.0 } else { 2048.0 };
    let kv_bytes_layer = top_k_kv * 576.0 * 0.53125 * (p.tp_ways as f64 * 0.25);

    let exp_xfer = cfg.hbm.estimate_transfer(
        expert_bytes_layer,
        AccessPattern::ExpertShardStream,
        cfg.pwr_mode,
        clock_ghz,
        cfg.custom_hbm_cap_tb_s,
    );
    let dense_xfer = cfg.hbm.estimate_transfer(
        shared_bytes_layer + mla_weight_bytes_layer,
        AccessPattern::DenseWeightStream,
        cfg.pwr_mode,
        clock_ghz,
        cfg.custom_hbm_cap_tb_s,
    );
    let kv_xfer = cfg.hbm.estimate_transfer(
        kv_bytes_layer,
        AccessPattern::KvCacheTile,
        cfg.pwr_mode,
        clock_ghz,
        cfg.custom_hbm_cap_tb_s,
    );

    // Compute FLOPs per backbone layer for m tokens:
    let m_f = m as f64;
    let mla_flops_layer = 2.0 * m_f * (d * 2048.0 + d * h * hd * 0.5 + h * hd * d)
        + 4.0 * m_f * top_k_kv * h * (hd * 0.5);
    let moe_flops_layer = 6.0 * m_f * d * inter * ((p.top_k_experts + 1) as f64);
    // SRAM-pinned MoE router + 4-stream Sinkhorn/RMSNorm SFU fixed pipeline cycles
    let sfu_router_cycles_layer = 140.0 + (p.hc_sinkhorn_iters as f64) * 16.0;

    let mla_compute_cycles = mla_flops_layer / (peak_flops_per_cycle * 0.45);
    let moe_compute_cycles = moe_flops_layer / (peak_flops_per_cycle * 0.55);

    // Engram 64-bit prime-hash random HBM gather on `engram_layers` (overlapped with MLA):
    let engram_bytes_layer = m_f * 8.0 * d; // 8 hash tables x model_dim FP8 per token
    let engram_xfer = cfg.hbm.estimate_transfer(
        engram_bytes_layer,
        AccessPattern::EngramRandomGather,
        cfg.pwr_mode,
        clock_ghz,
        cfg.custom_hbm_cap_tb_s,
    );

    let mut backbone_cycles = 0.0;
    let mut backbone_hbm_bytes = 0.0;
    let mut backbone_hbm_energy_uj = 0.0;
    let mut engram_overlap_saved_cycles = 0.0;

    for layer_idx in 0..p.n_layers {
        let mut mla_stage_cycles = mla_compute_cycles.max(dense_xfer.total_cycles * 0.55 + kv_xfer.total_cycles);
        if p.engram_layers.contains(&layer_idx) {
            // Overlap Engram DMA with MLA stage
            let overlapped = engram_xfer.total_cycles.min(mla_stage_cycles);
            engram_overlap_saved_cycles += overlapped;
            mla_stage_cycles = mla_stage_cycles.max(engram_xfer.total_cycles);
            backbone_hbm_bytes += engram_bytes_layer;
            backbone_hbm_energy_uj += engram_xfer.energy_uj;
        }
        let moe_stage_cycles =
            moe_compute_cycles.max(exp_xfer.total_cycles + dense_xfer.total_cycles * 0.45);

        backbone_cycles += mla_stage_cycles + moe_stage_cycles + sfu_router_cycles_layer;
        backbone_hbm_bytes +=
            expert_bytes_layer + shared_bytes_layer + mla_weight_bytes_layer + kv_bytes_layer;
        backbone_hbm_energy_uj += exp_xfer.energy_uj + dense_xfer.energy_uj + kv_xfer.energy_uj;
    }

    // LM Head FP8 projection for m tokens (vocab_size x model_dim FP8):
    let lm_head_bytes = (p.vocab_size as f64) * d * 1.03125;
    let lm_head_xfer = cfg.hbm.estimate_transfer(
        lm_head_bytes,
        AccessPattern::DenseWeightStream,
        cfg.pwr_mode,
        clock_ghz,
        cfg.custom_hbm_cap_tb_s,
    );
    let lm_head_flops = 2.0 * m_f * (p.vocab_size as f64) * d;
    backbone_cycles += lm_head_xfer.total_cycles.max(lm_head_flops / (peak_flops_per_cycle * 0.50));
    backbone_hbm_bytes += lm_head_bytes;
    backbone_hbm_energy_uj += lm_head_xfer.energy_uj;

    // -----------------------------------------------------------------------
    // Phase 3: DSPark Draft (`N_MTP_LAYERS`, top-3 of 128 experts + SRAM-pinned Markov/Conf)
    // -----------------------------------------------------------------------
    let mtp_unique_experts = expected_unique_experts(
        p.mtp_routed_experts,
        p.mtp_top_k_experts,
        p.dspark_blk.min(4), // batched/amortized draft reuse
    );
    let mtp_expert_bytes =
        (p.n_mtp_layers as f64) * mtp_unique_experts * shard_bytes_die * (p.tp_ways as f64);
    let mtp_dense_bytes =
        (p.n_mtp_layers as f64) * (shared_bytes_layer * 0.5 + mla_weight_bytes_layer * 0.5);
    let mtp_xfer = cfg.hbm.estimate_transfer(
        mtp_expert_bytes + mtp_dense_bytes,
        AccessPattern::ExpertShardStream,
        cfg.pwr_mode,
        clock_ghz,
        cfg.custom_hbm_cap_tb_s,
    );
    let mtp_flops = (p.n_mtp_layers as f64)
        * (6.0 * (p.dspark_blk as f64) * d * inter * (p.mtp_top_k_experts as f64));
    // SRAM-pinned Markov head + Confidence head: 1-cycle SRAM read latency, ~180 cycles per draft token.
    let markov_sram_cycles = (p.dspark_blk as f64) * 180.0;
    let dspark_draft_cycles =
        mtp_xfer.total_cycles.max(mtp_flops / (peak_flops_per_cycle * 0.45)) + markov_sram_cycles;

    // -----------------------------------------------------------------------
    // SRAM Spill Penalty (0 cycles on 128 MB/die; nonzero on 7nm 64 MB/die)
    // -----------------------------------------------------------------------
    let spill_bytes_chip = sram.spill_bytes_per_step_per_die * (p.tp_ways as f64);
    let spill_xfer = cfg.hbm.estimate_transfer(
        spill_bytes_chip,
        AccessPattern::SramSpillRead,
        cfg.pwr_mode,
        clock_ghz,
        cfg.custom_hbm_cap_tb_s,
    );

    // -----------------------------------------------------------------------
    // Phase 4: Verify/Accept, KV Commit, TOK_RING DMA + MSI-X IRQ
    // -----------------------------------------------------------------------
    let verify_accept_cycles = 420.0 + (m_f * 24.0);

    // -----------------------------------------------------------------------
    // UCIe 2x2 Mesh Collectives (~90 Reduce-Scatters / All-Gathers / Logit Syncs)
    // -----------------------------------------------------------------------
    let ucie_comm_cycles = (ucie_ops as f64) * ucie_reduce_scatter_cycles(p, m, clock_ghz);

    let total_cycles = backbone_cycles
        + dspark_draft_cycles
        + verify_accept_cycles
        + ucie_comm_cycles
        + spill_xfer.total_cycles;
    let step_ms = total_cycles / (clock_ghz * 1e6);
    let decode_tok_s = cfg.accepted_tokens_per_step / (step_ms / 1000.0);

    let total_hbm_bytes = backbone_hbm_bytes + mtp_expert_bytes + mtp_dense_bytes + spill_bytes_chip;
    let avg_hbm_bw_tb_s = (total_hbm_bytes / (step_ms * 1e-3)) / 1e12;

    let total_flops =
        (mla_flops_layer + moe_flops_layer) * (p.n_layers as f64) + lm_head_flops + mtp_flops;
    let ideal_compute_cycles = total_flops / peak_flops_per_cycle;
    let mxu_utilization = (ideal_compute_cycles / total_cycles).clamp(0.0, 1.0);

    let hbm_energy_mj = (backbone_hbm_energy_uj + mtp_xfer.energy_uj + spill_xfer.energy_uj) * 1e-3;
    // Compute energy: total MACs (= FLOPs / 2) * energy_fj_per_mac * 1e-12 mJ/fJ
    let compute_energy_mj = (total_flops * 0.5) * cfg.node.params().energy_fj_per_mac * 1e-12;

    DecodeStepReport {
        verify_batch_m: m,
        accepted_tokens: cfg.accepted_tokens_per_step,
        unique_experts_per_layer: unique_experts,
        expert_shard_mb_per_die: shard_mb_die,
        backbone_verify_cycles: backbone_cycles.ceil() as u64,
        dspark_draft_cycles: dspark_draft_cycles.ceil() as u64,
        verify_accept_cycles: verify_accept_cycles.ceil() as u64,
        ucie_comm_cycles: ucie_comm_cycles.ceil() as u64,
        ucie_reduce_scatters: ucie_ops,
        sram_spill_cycles: spill_xfer.total_cycles.ceil() as u64,
        total_cycles: total_cycles.ceil() as u64,
        step_ms,
        decode_tok_s,
        hbm_bytes_per_step: total_hbm_bytes,
        avg_hbm_bw_tb_s,
        mxu_utilization,
        engram_overlap_saved_us: engram_overlap_saved_cycles / (clock_ghz * 1e3),
        hbm_energy_mj,
        compute_energy_mj,
    }
}
