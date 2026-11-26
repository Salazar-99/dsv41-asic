//! HBM4 / HBM3e 16-stack memory subsystem, bank-group timing, and `PwrMode` token-bucket model.
//!
//! Models 4 local HBM stacks per `gchiplet` (16 stacks per `gchip`), including:
//! - Row activation (`tRCD`), precharge (`tRP`), and periodic refresh (`tRFC`/`tREFI`) stalls
//! - Bank-group conflict efficiency on sequential `4.70 MB` MXFP4 expert shards vs. random Engram gathers
//! - `PwrMode` token-bucket throttling (`Sleep48W`, `Eco300W` ~11 TB/s, `Turbo770W` ~28 TB/s)

use gc_types::PwrMode;

/// HBM generation deployed on the `gchip` 20-die CoWoS interposer (16 stacks total).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HbmGen {
    /// 16x HBM4 stacks: `2.0 TB/s` per stack = `32.0 TB/s` aggregate peak, `768 GB` (`48 GB/stack`).
    Hbm4,
    /// 16x HBM3e stacks: `1.2 TB/s` per stack = `19.2 TB/s` aggregate peak, `576 GB` (`36 GB/stack`).
    Hbm3e,
}

/// Physical and bank-group timing specifications of an HBM generation.
#[derive(Clone, Copy, Debug)]
pub struct HbmSpec {
    pub gen: HbmGen,
    pub name: &'static str,
    pub stacks_total: usize,
    pub stacks_per_gchiplet: usize,
    pub capacity_gb_per_stack: usize,
    pub peak_bw_tb_s_per_stack: f64,
    pub channels_per_stack: usize,
    pub bank_groups_per_channel: usize,
    pub bus_width_bits_per_stack: usize,
    pub row_size_bytes: usize,
    /// Row-to-Column Delay (`tRCD`) in nanoseconds.
    pub t_rcd_ns: f64,
    /// Row Precharge (`tRP`) in nanoseconds.
    pub t_rp_ns: f64,
    /// All-bank / per-bank Refresh cycle time (`tRFC`) in nanoseconds.
    pub t_rfc_ns: f64,
    /// Refresh interval (`tREFI`) in nanoseconds.
    pub t_refi_ns: f64,
    /// Effective refresh stall fraction after per-bank refresh (PBR) hiding.
    pub effective_refresh_overhead: f64,
    /// Active data-transfer energy in pJ/bit (stack + interposer PHY).
    pub energy_pj_per_bit: f64,
    /// Static/idle background power per stack when active (Watts).
    pub idle_w_per_stack: f64,
    /// Deep self-refresh power per stack in `Sleep48W` mode (Watts).
    pub sleep_w_per_stack: f64,
}

/// Memory access pattern determining row-buffer hit rate and bank-group efficiency.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AccessPattern {
    /// Streaming `4.70 MB` MXFP4 expert shards striped across all 4 local stacks & bank groups.
    ExpertShardStream,
    /// Streaming dense FP8/BF16 weights (MLA, shared experts, vision tower, LM head).
    DenseWeightStream,
    /// Contiguous `kv_fp4` cache tile reads/writes.
    KvCacheTile,
    /// 64-bit prime-hash random 256B-512B gathers into the 50.7 GB/gchiplet Engram tables.
    EngramRandomGather,
    /// Spilled SRAM structures (e.g., Markov head on 7nm 64 MB config).
    SramSpillRead,
}

/// Cycle-level transfer breakdown for an HBM transaction burst across the `4x gchiplet` package.
#[derive(Clone, Copy, Debug)]
pub struct HbmTransferStats {
    pub total_bytes: f64,
    pub ideal_cycles: f64,
    pub row_conflict_cycles: f64,
    pub refresh_stall_cycles: f64,
    pub throttle_stall_cycles: f64,
    pub total_cycles: f64,
    pub latency_ns: f64,
    pub effective_bw_tb_s: f64,
    pub bank_efficiency: f64,
    pub energy_uj: f64,
}

impl HbmGen {
    pub const fn spec(self) -> HbmSpec {
        match self {
            HbmGen::Hbm4 => HbmSpec {
                gen: HbmGen::Hbm4,
                name: "16x HBM4",
                stacks_total: 16,
                stacks_per_gchiplet: 4,
                capacity_gb_per_stack: 48,
                peak_bw_tb_s_per_stack: 2.0,
                channels_per_stack: 32,
                bank_groups_per_channel: 8,
                bus_width_bits_per_stack: 2048,
                row_size_bytes: 2048,
                t_rcd_ns: 12.0,
                t_rp_ns: 12.0,
                t_rfc_ns: 260.0,
                t_refi_ns: 3900.0,
                // Raw tRFC/tREFI = 6.67%; per-bank refresh across 32 channels hides ~40% -> 4.0% stall
                effective_refresh_overhead: 0.040,
                energy_pj_per_bit: 1.40,
                idle_w_per_stack: 2.0,
                sleep_w_per_stack: 1.15,
            },
            HbmGen::Hbm3e => HbmSpec {
                gen: HbmGen::Hbm3e,
                name: "16x HBM3e",
                stacks_total: 16,
                stacks_per_gchiplet: 4,
                capacity_gb_per_stack: 36,
                peak_bw_tb_s_per_stack: 1.2,
                channels_per_stack: 16,
                bank_groups_per_channel: 4,
                bus_width_bits_per_stack: 1024,
                row_size_bytes: 2048,
                t_rcd_ns: 13.5,
                t_rp_ns: 13.5,
                t_rfc_ns: 295.0,
                t_refi_ns: 3900.0,
                // Raw tRFC/tREFI = 7.56%; per-bank refresh across 16 channels hides ~35% -> 4.9% stall
                effective_refresh_overhead: 0.049,
                energy_pj_per_bit: 2.15,
                idle_w_per_stack: 2.4,
                sleep_w_per_stack: 1.30,
            },
        }
    }

    /// Aggregate peak bandwidth across all 16 HBM stacks in TB/s.
    #[inline]
    pub fn peak_bw_tb_s(self) -> f64 {
        let s = self.spec();
        s.peak_bw_tb_s_per_stack * (s.stacks_total as f64)
    }

    /// Total HBM capacity across all 16 stacks in GB.
    #[inline]
    pub const fn total_capacity_gb(self) -> usize {
        let s = self.spec();
        s.capacity_gb_per_stack * s.stacks_total
    }

    /// Compute row-buffer + bank-group efficiency (0.0..1.0) BEFORE refresh overhead
    /// for a given access pattern, accounting for `tRCD` + `tRP` miss penalties.
    pub fn bank_group_efficiency(self, pattern: AccessPattern) -> f64 {
        let s = self.spec();
        // Burst transfer time for one full 2KB row on a single pseudo-channel.
        let bw_per_ch_gb_s = (s.peak_bw_tb_s_per_stack * 1000.0) / (s.channels_per_stack as f64);
        let row_xfer_ns = (s.row_size_bytes as f64) / bw_per_ch_gb_s;
        let miss_penalty_ns = s.t_rcd_ns + s.t_rp_ns;

        // Effective row-hit rate and bank-group parallelism hiding factor per workload.
        let (row_hit_rate, bg_hide_factor, payload_util) = match pattern {
            // 4.70 MB MXFP4 shard striped across 4 stacks x 32 channels: ~36 KB/channel -> ~18 consecutive rows
            AccessPattern::ExpertShardStream => (0.94, 0.85, 0.96),
            // Dense GEMM weights: large contiguous bursts
            AccessPattern::DenseWeightStream => (0.92, 0.82, 0.95),
            // KV cache tiles: medium contiguous bursts (e.g., 16-64 KB per head tile)
            AccessPattern::KvCacheTile => (0.86, 0.78, 0.92),
            // Prime-hash random 256B-512B Engram gathers: high row-miss rate and bank conflicts
            AccessPattern::EngramRandomGather => (0.08, 0.55, 0.68),
            // SRAM spill reads (e.g., Markov head): moderate sequential bursts
            AccessPattern::SramSpillRead => (0.84, 0.75, 0.90),
        };

        // HBM4 has 2x channels and 2x bank groups per channel, improving random-access hiding.
        let gen_bg_bonus = match self {
            HbmGen::Hbm4 => 1.0,
            HbmGen::Hbm3e => 0.96,
        };

        let avg_stall_ns = (1.0 - row_hit_rate) * miss_penalty_ns * (1.0 - bg_hide_factor);
        let timing_eff = row_xfer_ns / (row_xfer_ns + avg_stall_ns);
        (timing_eff * payload_util * gen_bg_bonus).clamp(0.15, 0.97)
    }

    /// Sustained bandwidth in TB/s for a given pattern and `PwrMode` (with optional custom cap).
    pub fn sustained_bw_tb_s(
        self,
        pattern: AccessPattern,
        mode: PwrMode,
        custom_cap_tb_s: Option<f64>,
    ) -> f64 {
        let s = self.spec();
        let raw_sustained =
            self.peak_bw_tb_s() * self.bank_group_efficiency(pattern) * (1.0 - s.effective_refresh_overhead);

        match mode {
            PwrMode::Sleep48W => 0.0,
            PwrMode::Eco300W => {
                // Token-bucket throttle caps aggregate HBM bandwidth to ~11.0 TB/s on HBM4
                // (or proportionally scaled for random patterns if already below cap).
                let cap = 11.0;
                raw_sustained.min(cap)
            }
            PwrMode::Turbo770W => {
                // Unthrottled hardware burst (~28.0 TB/s on 16x HBM4 for ExpertShardStream).
                raw_sustained
            }
            PwrMode::Custom => {
                let cap = custom_cap_tb_s.unwrap_or(raw_sustained).max(0.1);
                raw_sustained.min(cap)
            }
        }
    }

    /// Estimate cycle-accurate transfer statistics for `total_bytes` across the `4x gchiplet` package.
    pub fn estimate_transfer(
        self,
        total_bytes: f64,
        pattern: AccessPattern,
        mode: PwrMode,
        clock_ghz: f64,
        custom_cap_tb_s: Option<f64>,
    ) -> HbmTransferStats {
        let s = self.spec();
        if total_bytes <= 0.0 || mode == PwrMode::Sleep48W {
            return HbmTransferStats {
                total_bytes,
                ideal_cycles: 0.0,
                row_conflict_cycles: 0.0,
                refresh_stall_cycles: 0.0,
                throttle_stall_cycles: 0.0,
                total_cycles: 0.0,
                latency_ns: 0.0,
                effective_bw_tb_s: 0.0,
                bank_efficiency: self.bank_group_efficiency(pattern),
                energy_uj: 0.0,
            };
        }

        let peak_bw_bytes_per_ns = self.peak_bw_tb_s() * 1000.0; // TB/s == 1000 GB/s == 1000 B/ns
        let bank_eff = self.bank_group_efficiency(pattern);
        let refresh_frac = s.effective_refresh_overhead;

        let ideal_ns = total_bytes / peak_bw_bytes_per_ns;
        let after_bank_ns = ideal_ns / bank_eff;
        let row_conflict_ns = after_bank_ns - ideal_ns;
        let after_refresh_ns = after_bank_ns / (1.0 - refresh_frac);
        let refresh_stall_ns = after_refresh_ns - after_bank_ns;

        let eff_bw_tb_s = self.sustained_bw_tb_s(pattern, mode, custom_cap_tb_s);
        let total_ns = total_bytes / (eff_bw_tb_s * 1000.0);
        let throttle_stall_ns = (total_ns - after_refresh_ns).max(0.0);

        // Energy: bytes * 8 bits/byte * pJ/bit * 1e-6 uJ/pJ
        let energy_uj = total_bytes * 8.0 * s.energy_pj_per_bit * 1e-6;

        HbmTransferStats {
            total_bytes,
            ideal_cycles: ideal_ns * clock_ghz,
            row_conflict_cycles: row_conflict_ns * clock_ghz,
            refresh_stall_cycles: refresh_stall_ns * clock_ghz,
            throttle_stall_cycles: throttle_stall_ns * clock_ghz,
            total_cycles: total_ns * clock_ghz,
            latency_ns: total_ns,
            effective_bw_tb_s: eff_bw_tb_s,
            bank_efficiency: bank_eff,
            energy_uj,
        }
    }
}
