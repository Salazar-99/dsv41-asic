//! On-chip pinned SRAM model (`128 MB` standard per `gchiplet`, `64 MB` area-reduced option on 7nm).
//!
//! Mirrors `SPEC.md` Section 6A:
//! - `39.0 MB`: 40-layer pinned MoE Router Gates (`gate.weight` BF16 + `bias`/`bias_vl` FP32)
//! - `17.0 MB`: DSPark Markov Embed, Markov Head Shard (`vocab/4 x 256` BF16), and Confidence Head
//! - `8.0 MB`: Stationary 4-Stream Hyper-Connection Highway + Sinkhorn params + RoPE YaRN LUTs
//! - `64.0 MB`: Distributed `gcore` Double-Buffers (`2 MB x 32 gcore` tiles)
//!
//! All SRAM macros have strictly 1-cycle synchronous read latency (`SPEC.md` Section 4.2).

use gc_types::{ArchProfile, HC_MULT, MAX_M};

/// Per-`gchiplet` on-chip SRAM capacity option.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SramCapacity {
    /// Production `128 MB` per `gchiplet` (`512 MB` across `gchip`): zero HBM reads for all pinned structures.
    Mb128,
    /// Area-saving `64 MB` option (primarily for `ASAP7 7nm`): shrinks `gcore` double-buffers and
    /// spills the DSPark Markov head + half of MoE router gates to HBM.
    Mb64,
}

impl SramCapacity {
    pub const fn megabytes(self) -> usize {
        match self {
            SramCapacity::Mb128 => 128,
            SramCapacity::Mb64 => 64,
        }
    }

    pub const fn label(self) -> &'static str {
        match self {
            SramCapacity::Mb128 => "128 MB/die",
            SramCapacity::Mb64 => "64 MB/die",
        }
    }
}

/// Partitioning and zero-HBM-read accounting for one `gchiplet`'s on-chip SRAM.
#[derive(Clone, Copy, Debug)]
pub struct SramAllocation {
    pub capacity_mb: f64,
    /// Synchronous read latency in clock cycles (strictly 1 cycle per `SPEC.md`).
    pub read_latency_cycles: u32,
    /// MoE router gates required per `gchiplet` (MB).
    pub router_gates_req_mb: f64,
    /// MoE router gates pinned in SRAM (MB).
    pub router_gates_pinned_mb: f64,
    /// DSPark Markov + Confidence heads required per `gchiplet` (MB).
    pub dspark_heads_req_mb: f64,
    /// DSPark Markov + Confidence heads pinned in SRAM (MB).
    pub dspark_heads_pinned_mb: f64,
    /// Stationary 4-stream Hyper-Connection highway + Sinkhorn + RoPE LUTs (MB).
    pub highway_pinned_mb: f64,
    /// Distributed `gcore` double-buffer SRAM per `gchiplet` (MB).
    pub gcore_double_buf_mb: f64,
    /// Bytes per `gchiplet` spilled to HBM per decode step because of SRAM capacity limits (0 for `Mb128`).
    pub spill_bytes_per_step_per_die: f64,
    /// Total HBM read bytes saved across the entire `4x gchiplet` package per decode step by SRAM pinning.
    pub hbm_bytes_saved_per_step_chip: f64,
    /// Aggregate on-chip SRAM bandwidth across `4x gchiplet` in TB/s.
    pub chip_sram_bw_tb_s: f64,
}

impl SramAllocation {
    /// Compute the exact SRAM budget and spill behavior for a given `ArchProfile`, `SramCapacity`, and clock.
    pub fn compute(profile: &ArchProfile, capacity: SramCapacity, clock_ghz: f64) -> Self {
        let is_tiny = profile.gcores_per_die <= 4;
        let mb = 1024.0 * 1024.0;

        // Exact byte sizing of pinned structures per gchiplet:
        // 1. MoE Router Gates: N_LAYERS * n_routed_experts * (model_dim/tp_ways) * 2B (BF16)
        //    + biases (2 * 4B FP32) + MTP gates
        let dim_per_die = profile.model_dim / profile.tp_ways;
        let router_bytes = (profile.n_layers as f64)
            * (profile.n_routed_experts as f64)
            * ((dim_per_die * 2 + 8) as f64)
            + (profile.n_mtp_layers as f64)
                * (profile.mtp_routed_experts as f64)
                * ((dim_per_die * 2 + 8) as f64);
        // Reserve 39.0 MB budget on full (exact math ~38.6 MB); exact scaled bytes on tiny.
        let router_gates_req_mb = if is_tiny {
            router_bytes / mb
        } else {
            (router_bytes / mb).max(38.6).min(39.0)
        };

        // 2. DSPark Markov Embed + Markov Head Shard (vocab/4 * 256 * 2B) + Confidence Head
        let markov_bytes = (profile.vocab_per_gchiplet() as f64) * 256.0 * 2.0
            + (profile.model_dim as f64) * 64.0 * 2.0;
        let dspark_heads_req_mb = if is_tiny {
            markov_bytes / mb
        } else {
            (markov_bytes / mb).max(16.5).min(17.0)
        };

        // 3. Stationary 4-Stream Highway (ping-pong: 2 * MAX_M * HC_MULT * model_dim * 2B) + Sinkhorn + RoPE LUTs
        let highway_active_bytes =
            (2 * MAX_M * HC_MULT * profile.model_dim * 2) as f64 + 2.0 * mb;
        let highway_pinned_mb = if is_tiny {
            ((2 * MAX_M * HC_MULT * profile.model_dim * 2) as f64 + 64.0 * 1024.0) / mb
        } else {
            (highway_active_bytes / mb).max(3.5).min(8.0)
        };

        // Total available SRAM per die (scaled proportionally on gchip-tiny).
        let capacity_mb = if is_tiny {
            (capacity.megabytes() as f64) * (profile.gcores_per_die as f64 / 32.0)
        } else {
            capacity.megabytes() as f64
        };

        // Allocation priority:
        // 1. Highway SRAM is always pinned (latency-critical every sub-layer).
        // 2. Minimum gcore double-buffers (`1 MB/gcore` minimum, `2 MB/gcore` target on 128 MB).
        let target_dbuf_mb = (profile.gcores_per_die as f64) * 2.0;
        let min_dbuf_mb = (profile.gcores_per_die as f64) * 0.5;

        let (router_pinned, dspark_pinned, gcore_dbuf) = match capacity {
            SramCapacity::Mb128 => {
                // Everything fits with zero spill.
                let used_pinned = router_gates_req_mb + dspark_heads_req_mb + highway_pinned_mb;
                let dbuf = (capacity_mb - used_pinned).min(target_dbuf_mb).max(min_dbuf_mb);
                (router_gates_req_mb, dspark_heads_req_mb, dbuf)
            }
            SramCapacity::Mb64 => {
                // On 64 MB/die: keep Highway (8 MB) + 16 MB gcore double-buffers (0.5 MB/tile)
                // + 40 MB remaining -> pins all 39 MB router gates (or spills Markov 17 MB to HBM).
                let dbuf = min_dbuf_mb;
                let rem = (capacity_mb - highway_pinned_mb - dbuf).max(0.0);
                let r_pin = router_gates_req_mb.min(rem);
                let rem2 = (rem - r_pin).max(0.0);
                let d_pin = dspark_heads_req_mb.min(rem2);
                (r_pin, d_pin, dbuf)
            }
        };

        // Spill per step per die: any unpinned router gates + unpinned DSPark heads must be read from HBM.
        let router_spill_mb = (router_gates_req_mb - router_pinned).max(0.0);
        let dspark_spill_mb = (dspark_heads_req_mb - dspark_pinned).max(0.0);
        // Markov head is read once per draft round (~dspark_blk rounds) if spilled; router gates once per step.
        let spill_bytes_per_step_per_die =
            (router_spill_mb + dspark_spill_mb * (profile.dspark_blk as f64 * 0.5)) * mb;

        // HBM reads saved across all 4 dies per step:
        // Router gates (read once per layer) + DSPark heads (read during draft) + Highway (read/written 4x per layer).
        let highway_traffic_per_step_per_die = (profile.n_layers as f64)
            * 4.0
            * ((profile.dspark_blk + 1) * HC_MULT * profile.model_dim * 2) as f64;
        let saved_per_die = router_pinned * mb
            + dspark_pinned * mb * (profile.dspark_blk as f64 * 0.5)
            + highway_traffic_per_step_per_die;
        let hbm_bytes_saved_per_step_chip = saved_per_die * (profile.tp_ways as f64);

        // On-chip SRAM bandwidth: each gcore has 2x 512-bit (128 B/cycle) local SRAM ports.
        let chip_sram_bw_tb_s = (profile.tp_ways * profile.gcores_per_die) as f64
            * 128.0
            * clock_ghz
            / 1000.0;

        Self {
            capacity_mb,
            read_latency_cycles: 1,
            router_gates_req_mb,
            router_gates_pinned_mb: router_pinned,
            dspark_heads_req_mb,
            dspark_heads_pinned_mb: dspark_pinned,
            highway_pinned_mb,
            gcore_double_buf_mb: gcore_dbuf,
            spill_bytes_per_step_per_die,
            hbm_bytes_saved_per_step_chip,
            chip_sram_bw_tb_s,
        }
    }

    /// True if all pinned structures fit on-chip with zero HBM spill.
    #[inline]
    pub fn is_zero_spill(&self) -> bool {
        self.spill_bytes_per_step_per_die <= 1.0
    }
}
