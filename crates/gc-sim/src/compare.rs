//! Reference GPU cluster baselines (`4x GB300`, `8x B300`) and Markdown comparison table formatters.

use std::fmt::Write;

use gc_types::PwrMode;

use crate::hbm::HbmGen;
use crate::node::NodeTech;
use crate::sram::SramCapacity;
use crate::timeline::SimConfig;
use crate::{simulate_full, FullSimReport};

/// Reference datacenter GPU baseline for DeepSeek-V4.1-Flash DSPark `blk=8` decode comparison.
#[derive(Clone, Copy, Debug)]
pub struct ReferenceBaseline {
    pub name: &'static str,
    pub hbm_desc: &'static str,
    pub peak_hbm_bw_tb_s: f64,
    pub sustained_bw_tb_s: f64,
    pub step_ms: f64,
    pub decode_tok_s: f64,
    pub wall_power_w: f64,
    pub form_factor: &'static str,
}

/// Published/estimated datacenter baselines for DeepSeek-V4.1-Flash (`5.6` accepted tok/step):
/// - `4x GB300` (NVL4): 32 TB/s peak HBM3e, ~22.5 TB/s sustained after kernel/NVLink/router overhead, ~5,600 W rack
/// - `8x B300` (HGX): 64 TB/s peak HBM3e, ~41.0 TB/s sustained after all-reduce/kernel overhead, ~10,400 W rack
pub const REFERENCE_BASELINES: [ReferenceBaseline; 2] = [
    ReferenceBaseline {
        name: "4x GB300 (NVL4)",
        hbm_desc: "32x HBM3e (1.1 TB)",
        peak_hbm_bw_tb_s: 32.0,
        sustained_bw_tb_s: 22.5,
        step_ms: 2.55,
        decode_tok_s: 2196.0,
        wall_power_w: 5600.0,
        form_factor: "Rack / Liquid",
    },
    ReferenceBaseline {
        name: "8x B300 (HGX)",
        hbm_desc: "64x HBM3e (2.3 TB)",
        peak_hbm_bw_tb_s: 64.0,
        sustained_bw_tb_s: 41.0,
        step_ms: 1.58,
        decode_tok_s: 3544.0,
        wall_power_w: 10400.0,
        form_factor: "8U Server",
    },
];

/// Render Table 1: `gchip-full` vs `gchip-tiny` architectural & performance comparison.
pub fn format_profile_comparison_md() -> String {
    let full = simulate_full(&SimConfig::gchip_full_turbo(), 1_048_576);
    let tiny = simulate_full(&SimConfig::gchip_tiny_turbo(), 1_024);

    let mut out = String::new();
    let _ = writeln!(out, "## 1. `gchip-full` vs. `gchip-tiny` (`GT2N 2nm`, `16x HBM4`, `Turbo770W`)");
    let _ = writeln!(out);
    let _ = writeln!(
        out,
        "| Profile | `gcore`/die | Die Area (`mm²`) | Total Si (`mm²`) | Step (`ms`) | Decode (`tok/s`) | UCIe Ops | Vision (`ms`) | Package (`W`) | Peak HBM (`°C`) |"
    );
    let _ = writeln!(out, "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|");
    for rep in [&full, &tiny] {
        let _ = writeln!(
            out,
            "| `{}` | {} | {:.1} | {:.1} | {:.3} | {:.0} | {} | {:.2} | {:.1} | {:.1} |",
            rep.config.profile.name,
            rep.config.profile.gcores_per_die,
            rep.area.per_gchiplet_mm2,
            rep.area.total_compute_silicon_mm2,
            rep.decode.step_ms,
            rep.decode.decode_tok_s,
            rep.decode.ucie_reduce_scatters,
            rep.vision.latency_ms,
            rep.power_thermal.gchip_package_w,
            rep.power_thermal.peak_hbm_c,
        );
    }
    out
}

/// Render Table 2: Process node & SRAM-pinning comparison (`2nm` vs `5nm` vs `7nm 128MB` vs `7nm 64MB`).
pub fn format_node_scaling_md() -> String {
    let configs = [
        ("GT2N 2nm (128MB)", NodeTech::Gt2n2nm, SramCapacity::Mb128),
        ("N4P 5nm (128MB)", NodeTech::N4p5nm, SramCapacity::Mb128),
        ("ASAP7 7nm (128MB)", NodeTech::Asap7_7nm, SramCapacity::Mb128),
        ("ASAP7 7nm (64MB)", NodeTech::Asap7_7nm, SramCapacity::Mb64),
    ];

    let mut out = String::new();
    let _ = writeln!(out, "## 2. Process Node & SRAM-Pinning Scaling (`gchip-full`, `16x HBM4`, `Turbo770W`)");
    let _ = writeln!(out);
    let _ = writeln!(
        out,
        "| Node / SRAM | Clock (`GHz`) | `Vdd` (`V`) | `gchiplet` (`mm²`) | Step (`ms`) | Decode (`tok/s`) | 1M TTFT (`s`) | `gchip` (`W`) | `gbox` Wall (`W`) | Peak HBM (`°C`) |"
    );
    let _ = writeln!(out, "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|");

    for (label, node, sram) in configs {
        let mut cfg = SimConfig::gchip_full_turbo();
        cfg.node = node;
        cfg.sram = sram;
        let rep = simulate_full(&cfg, 1_048_576);
        let np = node.params();
        let _ = writeln!(
            out,
            "| {} | {:.2} | {:.2} | {:.1} | {:.3} | {:.0} | {:.2} | {:.1} | {:.1} | {:.1} |",
            label,
            np.clock_ghz,
            np.vdd_v,
            rep.area.per_gchiplet_mm2,
            rep.decode.step_ms,
            rep.decode.decode_tok_s,
            rep.prefill_1m.ttft_s,
            rep.power_thermal.gchip_package_w,
            rep.power_thermal.gbox_wall_w,
            rep.power_thermal.peak_hbm_c,
        );
    }
    out
}

/// Render Table 3: `Eco` vs `Turbo` (HBM4 & HBM3e) vs `4x GB300` & `8x B300`.
pub fn format_power_and_competitor_md() -> String {
    let sleep = simulate_full(&SimConfig::gchip_full_sleep(), 1_048_576);
    let eco = simulate_full(&SimConfig::gchip_full_eco(), 1_048_576);
    let turbo_hbm4 = simulate_full(&SimConfig::gchip_full_turbo(), 1_048_576);
    let mut cfg_hbm3e = SimConfig::gchip_full_turbo();
    cfg_hbm3e.hbm = HbmGen::Hbm3e;
    let turbo_hbm3e = simulate_full(&cfg_hbm3e, 1_048_576);

    let mut out = String::new();
    let _ = writeln!(out, "## 3. `gbox` Power Modes (`Sleep` / `Eco` / `Turbo`) vs. `4x GB300` & `8x B300`");
    let _ = writeln!(out);
    let _ = writeln!(
        out,
        "| System / Mode | Memory | Sust. BW (`TB/s`) | Step (`ms`) | Decode (`tok/s`) | Wall Power (`W`) | Eff (`tok/s/W`) | Peak HBM (`°C`) | Form Factor |"
    );
    let _ = writeln!(out, "|---|---|---:|---:|---:|---:|---:|---:|---|");

    let rows: [(&str, &FullSimReport); 4] = [
        ("`gbox` Sleep48W", &sleep),
        ("`gbox` Eco300W (HBM4)", &eco),
        ("`gbox` Turbo770W (HBM4)", &turbo_hbm4),
        ("`gbox` Turbo770W (HBM3e)", &turbo_hbm3e),
    ];

    for (label, rep) in rows {
        let eff = if rep.power_thermal.gbox_wall_w > 0.0 && rep.config.pwr_mode != PwrMode::Sleep48W {
            rep.decode.decode_tok_s / rep.power_thermal.gbox_wall_w
        } else {
            0.0
        };
        let _ = writeln!(
            out,
            "| {} | {} | {:.1} | {:.3} | {:.0} | {:.0} | {:.2} | {:.1} | Desktop USB4 |",
            label,
            rep.config.hbm.spec().name,
            rep.decode.avg_hbm_bw_tb_s,
            rep.decode.step_ms,
            rep.decode.decode_tok_s,
            rep.power_thermal.gbox_wall_w,
            eff,
            rep.power_thermal.peak_hbm_c,
        );
    }

    for base in REFERENCE_BASELINES {
        let eff = base.decode_tok_s / base.wall_power_w;
        let _ = writeln!(
            out,
            "| {} | {} | {:.1} | {:.3} | {:.0} | {:.0} | {:.2} | ~80.0 | {} |",
            base.name,
            base.hbm_desc,
            base.sustained_bw_tb_s,
            base.step_ms,
            base.decode_tok_s,
            base.wall_power_w,
            eff,
            base.form_factor,
        );
    }
    out
}

/// Render Table 4: Detailed 4-Phase Cycle Timeline for `gchip-full` `Turbo770W`.
pub fn format_timeline_breakdown_md(rep: &FullSimReport) -> String {
    let mut out = String::new();
    let clock_ghz = rep.config.node.params().clock_ghz;
    let _ = writeln!(
        out,
        "## 4. 4-Phase Cycle Timeline (`{}`, `{}`, `{}`, `Turbo770W`)",
        rep.config.profile.name,
        rep.config.node.params().name,
        rep.config.hbm.spec().name,
    );
    let _ = writeln!(out);
    let _ = writeln!(out, "| Phase / Workload | Cycles | Latency | Key Metric |");
    let _ = writeln!(out, "|---|---:|---:|---|");
    let _ = writeln!(
        out,
        "| Phase 1: Vision Prefill (`{} patches`, `{} ViT`) | {} | {:.2} ms | MXU util {:.1}% |",
        rep.vision.n_patches,
        rep.vision.n_vit_blocks,
        rep.vision.total_cycles,
        rep.vision.latency_ms,
        rep.vision.mxu_utilization * 100.0,
    );
    let _ = writeln!(
        out,
        "| Phase 2: 1M Prompt Prefill (`{} tok`) | {} | {:.2} s | {:.0} tok/s (MXU {:.1}%) |",
        rep.prefill_1m.prompt_tokens,
        rep.prefill_1m.total_cycles,
        rep.prefill_1m.ttft_s,
        rep.prefill_1m.prefill_tok_s,
        rep.prefill_1m.mxu_utilization * 100.0,
    );
    let _ = writeln!(
        out,
        "| Decode Phase 2: 40L Backbone Verify (`m={}`) | {} | {:.3} ms | {:.1} unique exp/L ({:.2} MB/die) |",
        rep.decode.verify_batch_m,
        rep.decode.backbone_verify_cycles,
        rep.decode.backbone_verify_cycles as f64 / (clock_ghz * 1e6),
        rep.decode.unique_experts_per_layer,
        rep.decode.expert_shard_mb_per_die,
    );
    let _ = writeln!(
        out,
        "| Decode Phase 3: 3L DSPark Draft + SRAM Markov | {} | {:.3} ms | Zero HBM spill: {} |",
        rep.decode.dspark_draft_cycles,
        rep.decode.dspark_draft_cycles as f64 / (clock_ghz * 1e6),
        rep.sram.is_zero_spill(),
    );
    let _ = writeln!(
        out,
        "| Decode Phase 4: Verify/Accept + `TOK_RING` IRQ | {} | {:.3} ms | {:.1} tok/step accepted |",
        rep.decode.verify_accept_cycles,
        rep.decode.verify_accept_cycles as f64 / (clock_ghz * 1e6),
        rep.decode.accepted_tokens,
    );
    let _ = writeln!(
        out,
        "| UCIe 2x2 Mesh Collectives (`{} ops`) | {} | {:.3} ms | Engram overlap saved {:.1} us |",
        rep.decode.ucie_reduce_scatters,
        rep.decode.ucie_comm_cycles,
        rep.decode.ucie_comm_cycles as f64 / (clock_ghz * 1e6),
        rep.decode.engram_overlap_saved_us,
    );
    let _ = writeln!(
        out,
        "| **Total DSPark `blk=8` Decode Step** | **{}** | **{:.3} ms** | **{:.0} tok/s @ {:.1} TB/s** |",
        rep.decode.total_cycles,
        rep.decode.step_ms,
        rep.decode.decode_tok_s,
        rep.decode.avg_hbm_bw_tb_s,
    );
    out
}
