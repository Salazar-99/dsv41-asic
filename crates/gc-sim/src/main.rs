//! `gc-sim` CLI: prints cycle-accurate `gchip` (`4x gchiplet`) and `gbox` Markdown PPA reports.

use gc_sim::{
    format_node_scaling_md, format_power_and_competitor_md, format_profile_comparison_md,
    format_thermal_pdn_signoff_md, format_timeline_breakdown_md, run_thermal_pdn_signoff,
    simulate_full, SimConfig,
};

fn main() {
    let turbo = simulate_full(&SimConfig::gchip_full_turbo(), 1_048_576);

    println!("# DeepSeek-V4.1-Flash ASIC (`gchip` & `gbox`) — Cycle-Accurate PPA Simulation\n");
    println!("{}", format_profile_comparison_md());
    println!("{}", format_node_scaling_md());
    println!("{}", format_power_and_competitor_md());
    println!("{}", format_timeline_breakdown_md(&turbo));

    let pt = &turbo.power_thermal;
    println!("## 5. `gbox` Wall-Plug Electrical & Cold-Plate Thermal Signoff (`gchip-full` Turbo770W)\n");
    println!(
        "- **Silicon TDP (`4x gchiplet` + `16x HBM4`):** `{:.1} W` (Compute dyn `{:.1} W`, Leakage `{:.1} W`, HBM4 `{:.1} W`)",
        pt.gchip_package_w, pt.compute_dynamic_w, pt.compute_leakage_w, pt.hbm_total_w
    );
    println!(
        "- **`gbox` Wall Plug (`120V`, `85%` PSU+VRM):** `{:.1} W` (`{:.1} W` with `+100W` reverse laptop USB-C PD, `{:.2} A` @ 120V)",
        pt.gbox_wall_w, pt.gbox_wall_with_pd_w, pt.wall_current_a
    );
    println!(
        "- **Cold-Plate / Junction / Peak HBM Temp:** `{:.1} °C` / `{:.1} °C` / `{:.1} °C` (`THERM_MAX_DECIC = {}`, `< 85.0 °C` Pass: `{}`)\n",
        pt.cold_plate_c, pt.gchiplet_junction_c, pt.peak_hbm_c, pt.therm_max_decic, pt.thermal_pass
    );

    let thermal_pdn = run_thermal_pdn_signoff();
    println!("{}", format_thermal_pdn_signoff_md(&thermal_pdn));
}
