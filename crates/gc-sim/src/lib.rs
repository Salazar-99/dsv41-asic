//! Cycle-accurate `gchip` (`4× gchiplet`) Roofline, HBM4/HBM3e bank-group,
//! on-chip SRAM-pinning, and `gbox` power/thermal simulator.
//!
//! Owned by the `sim-arch` (and `signoff-thermal-ppa`) swarm workers.

pub mod compare;
pub mod hbm;
pub mod node;
pub mod power;
pub mod sram;
pub mod thermal;
pub mod timeline;

pub use compare::{
    format_node_scaling_md, format_power_and_competitor_md, format_profile_comparison_md,
    format_timeline_breakdown_md, ReferenceBaseline, REFERENCE_BASELINES,
};
pub use gc_types::{ArchProfile, MxuMode, PwrMode};
pub use hbm::{AccessPattern, HbmGen, HbmSpec, HbmTransferStats};
pub use node::{DieAreaBreakdown, NodeParams, NodeTech};
pub use power::{
    estimate_power_thermal, PowerThermalReport, GBOX_LAPTOP_PD_W, GBOX_PSU_VRM_EFFICIENCY,
    GBOX_WALL_VOLTAGE_V, HBM_THERMAL_LIMIT_C,
};
pub use sram::{SramAllocation, SramCapacity};
pub use thermal::{
    analyze_pdn_750a, analyze_pdn_rail, format_thermal_pdn_signoff_md, gchip_20die_floorplan,
    render_ascii_heatmap, run_thermal_pdn_signoff, solve_steady_state, solve_transient_burst,
    DieKind, DieRect, PdnRailParams, PdnRailReport, PdnSignoffReport, ThermalPdnSignoffSuite,
    ThermalScenario, ThermalSolveResult, TransientBurstResult, TransientSample,
    CORE_PEAK_CURRENT_A, CORE_VDD_V, HBM4_VDD_V, INTERPOSER_H_MM, INTERPOSER_W_MM,
    PDN_MAX_DROOP_PCT,
};
pub use timeline::{
    expected_unique_experts, expert_shard_bytes_per_die, simulate_decode_step,
    simulate_prompt_prefill, simulate_vision_prefill, DecodeStepReport, PromptPrefillReport,
    SimConfig, VisionPrefillReport,
};

/// Combined end-to-end simulation report for a `gchip` / `gbox` configuration.
#[derive(Clone, Debug)]
pub struct FullSimReport {
    pub config: SimConfig,
    pub area: DieAreaBreakdown,
    pub sram: SramAllocation,
    pub vision: VisionPrefillReport,
    pub prefill_1m: PromptPrefillReport,
    pub decode: DecodeStepReport,
    pub power_thermal: PowerThermalReport,
}

/// Run the full area, SRAM-pinning, 4-phase timeline, and `gbox` power/thermal simulation.
pub fn simulate_full(cfg: &SimConfig, prompt_tokens: usize) -> FullSimReport {
    cfg.profile
        .validate()
        .expect("ArchProfile must satisfy gchip hardware alignment invariants");
    let clock_ghz = cfg.node.params().clock_ghz;
    let area = cfg.node.estimate_area(&cfg.profile, cfg.sram, cfg.hbm);
    let sram = SramAllocation::compute(&cfg.profile, cfg.sram, clock_ghz);
    let vision = simulate_vision_prefill(cfg);
    let prefill_1m = simulate_prompt_prefill(cfg, prompt_tokens);
    let decode = simulate_decode_step(cfg);
    let power_thermal = estimate_power_thermal(cfg, &area, &decode);

    FullSimReport {
        config: cfg.clone(),
        area,
        sram,
        vision,
        prefill_1m,
        decode,
        power_thermal,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn node_area_scales_monotonically_and_hits_150mm2_target_on_2nm() {
        let full = ArchProfile::gchip_full();
        let a2 = NodeTech::Gt2n2nm.estimate_area(&full, SramCapacity::Mb128, HbmGen::Hbm4);
        let a5 = NodeTech::N4p5nm.estimate_area(&full, SramCapacity::Mb128, HbmGen::Hbm4);
        let a7_128 = NodeTech::Asap7_7nm.estimate_area(&full, SramCapacity::Mb128, HbmGen::Hbm4);
        let a7_64 = NodeTech::Asap7_7nm.estimate_area(&full, SramCapacity::Mb64, HbmGen::Hbm4);

        // SPEC.md: ~150 mm^2 per 2nm gchiplet die
        assert!(
            (140.0..=165.0).contains(&a2.per_gchiplet_mm2),
            "2nm gchiplet area should be ~150 mm^2, got {:.2}",
            a2.per_gchiplet_mm2
        );
        assert!(a2.per_gchiplet_mm2 < a5.per_gchiplet_mm2);
        assert!(a5.per_gchiplet_mm2 < a7_128.per_gchiplet_mm2);
        assert!(a7_64.per_gchiplet_mm2 < a7_128.per_gchiplet_mm2);
        assert_eq!(a2.interposer_mm2, 55.0 * 52.0);
    }

    #[test]
    fn hbm4_vs_hbm3e_and_bank_group_efficiency_invariants() {
        assert!((HbmGen::Hbm4.peak_bw_tb_s() - 32.0).abs() < 1e-9);
        assert!((HbmGen::Hbm3e.peak_bw_tb_s() - 19.2).abs() < 1e-9);

        let exp_eff = HbmGen::Hbm4.bank_group_efficiency(AccessPattern::ExpertShardStream);
        let eng_eff = HbmGen::Hbm4.bank_group_efficiency(AccessPattern::EngramRandomGather);
        assert!(
            exp_eff > 0.85 && eng_eff < 0.60 && exp_eff > eng_eff,
            "sequential 4.70 MB expert shard streaming ({exp_eff:.3}) must beat random Engram gathers ({eng_eff:.3})"
        );

        let turbo_bw = HbmGen::Hbm4.sustained_bw_tb_s(
            AccessPattern::ExpertShardStream,
            PwrMode::Turbo770W,
            None,
        );
        let eco_bw = HbmGen::Hbm4.sustained_bw_tb_s(
            AccessPattern::ExpertShardStream,
            PwrMode::Eco300W,
            None,
        );
        assert!(
            (26.5..=29.5).contains(&turbo_bw),
            "HBM4 Turbo sustained BW should be ~28 TB/s, got {turbo_bw:.2}"
        );
        assert!(
            (10.5..=11.5).contains(&eco_bw),
            "HBM4 Eco token-bucket BW should be ~11 TB/s, got {eco_bw:.2}"
        );
    }

    #[test]
    fn sram_128mb_is_zero_spill_while_64mb_spills_on_full() {
        let full = ArchProfile::gchip_full();
        let s128 = SramAllocation::compute(&full, SramCapacity::Mb128, 1.5);
        let s64 = SramAllocation::compute(&full, SramCapacity::Mb64, 1.0);

        assert_eq!(s128.read_latency_cycles, 1);
        assert!(s128.is_zero_spill(), "128 MB/die must pin all structures with zero HBM spill");
        assert!(s128.hbm_bytes_saved_per_step_chip > 100.0 * 1024.0 * 1024.0);
        assert!(!s64.is_zero_spill(), "64 MB/die on gchip-full must incur HBM spill");
    }

    #[test]
    fn expert_shard_size_matches_spec_4_70_mb() {
        let full = ArchProfile::gchip_full();
        let shard_mb = expert_shard_bytes_per_die(&full) / 1e6; // decimal MB: 4,700,160 B = 4.70 MB
        assert!(
            (4.65..=4.75).contains(&shard_mb),
            "expert shard per gchiplet must be ~4.70 MB, got {shard_mb:.3} MB"
        );
    }

    #[test]
    fn decode_timeline_and_ucie_ops_match_spec() {
        let turbo = simulate_full(&SimConfig::gchip_full_turbo(), 1_048_576);
        let eco = simulate_full(&SimConfig::gchip_full_eco(), 1_048_576);

        assert_eq!(turbo.decode.ucie_reduce_scatters, 90);
        assert_eq!(turbo.decode.verify_batch_m, 9);
        assert!(
            (1.2..=3.2).contains(&turbo.decode.step_ms),
            "Turbo step latency out of realistic bounds: {:.3} ms",
            turbo.decode.step_ms
        );
        assert!(
            turbo.decode.decode_tok_s > 1800.0,
            "Turbo decode tok/s should exceed 1800 tok/s, got {:.1}",
            turbo.decode.decode_tok_s
        );
        assert!(
            eco.decode.step_ms > turbo.decode.step_ms,
            "Eco mode must have higher step latency than Turbo"
        );
        assert!(
            turbo.decode.engram_overlap_saved_us > 0.0,
            "Engram overlap should hide DMA latency behind MLA"
        );
        assert!(turbo.vision.latency_ms > 0.0);
        assert!(turbo.prefill_1m.ttft_s > 0.0 && turbo.prefill_1m.prefill_tok_s > 5_000.0);
    }

    #[test]
    fn power_and_thermal_invariants_under_85c_across_modes_and_nodes() {
        let sleep = simulate_full(&SimConfig::gchip_full_sleep(), 1_048_576);
        let eco = simulate_full(&SimConfig::gchip_full_eco(), 1_048_576);
        let turbo = simulate_full(&SimConfig::gchip_full_turbo(), 1_048_576);

        // Sleep ~48W, Eco ~300W, Turbo <= 770W (wall plug excluding optional +100W laptop PD)
        assert!(
            (35.0..=60.0).contains(&sleep.power_thermal.gbox_wall_w),
            "Sleep wall power should be ~48W, got {:.1} W",
            sleep.power_thermal.gbox_wall_w
        );
        assert!(
            (220.0..=350.0).contains(&eco.power_thermal.gbox_wall_w),
            "Eco wall power should be ~300W, got {:.1} W",
            eco.power_thermal.gbox_wall_w
        );
        assert!(
            (550.0..=780.0).contains(&turbo.power_thermal.gbox_wall_w),
            "Turbo wall power should be ~700-770W, got {:.1} W",
            turbo.power_thermal.gbox_wall_w
        );
        // With +100W reverse laptop PD, still safely inside 1,000W GaN PSU and 120V/15A outlet
        assert!(turbo.power_thermal.gbox_wall_with_pd_w < 1000.0);
        assert!(turbo.power_thermal.wall_current_a < 12.0);

        // < 85 C HBM thermal invariant across all power modes and all 3 process nodes
        for rep in [&sleep, &eco, &turbo] {
            assert!(
                rep.power_thermal.thermal_pass && rep.power_thermal.peak_hbm_c < HBM_THERMAL_LIMIT_C,
                "HBM thermal limit violated: {:.1} C",
                rep.power_thermal.peak_hbm_c
            );
            assert!(rep.power_thermal.therm_max_decic < 850);
        }

        for node in NodeTech::all() {
            let mut cfg = SimConfig::gchip_full_turbo();
            cfg.node = node;
            let rep = simulate_full(&cfg, 1_048_576);
            assert!(
                rep.power_thermal.thermal_pass && rep.power_thermal.peak_hbm_c < HBM_THERMAL_LIMIT_C,
                "Node {:?} violated <85 C HBM thermal limit: {:.1} C",
                node,
                rep.power_thermal.peak_hbm_c
            );
        }
    }

    #[test]
    fn gchip_tiny_profile_simulates_cleanly() {
        let tiny = simulate_full(&SimConfig::gchip_tiny_turbo(), 1_024);
        assert!(tiny.decode.step_ms > 0.0);
        assert!(tiny.decode.decode_tok_s > 0.0);
        assert!(tiny.power_thermal.thermal_pass);
        assert!(tiny.area.per_gchiplet_mm2 < 30.0);
    }

    #[test]
    fn markdown_tables_render_non_empty() {
        let turbo = simulate_full(&SimConfig::gchip_full_turbo(), 1_048_576);
        assert!(format_profile_comparison_md().contains("gchip-full"));
        assert!(format_node_scaling_md().contains("ASAP7 7nm (64MB)"));
        assert!(format_power_and_competitor_md().contains("4x GB300"));
        assert!(format_timeline_breakdown_md(&turbo).contains("Total DSPark"));
    }
}
