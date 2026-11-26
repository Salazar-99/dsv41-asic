//! `gbox` wall-plug power (`120V`, `85%` PSU+VRM efficiency, `+100W` reverse laptop PD)
//! and steady-state cold-plate thermal estimator (`< 85 C` HBM thermal invariant).
//!
//! Uses a self-consistent fixed-point thermal-leakage solver coupling:
//! - `4x gchiplet` dynamic + temperature-dependent leakage power
//! - `16x HBM4` / `16x HBM3e` active + static stack power
//! - `gchip` cold-plate + TIM junction-to-case + interposer die-to-HBM thermal crosstalk
//! - `THERM_MAX_DECIC` (`0.1 C` units, matching `SPEC.md` `BAR0 0x050`, `850 = 85.0 C` trip)

use gc_types::PwrMode;

use crate::node::DieAreaBreakdown;
use crate::timeline::{DecodeStepReport, SimConfig};

/// `gbox` PSU + VRM conversion efficiency (`85%` per specification).
pub const GBOX_PSU_VRM_EFFICIENCY: f64 = 0.85;
/// Standard North American wall outlet voltage (`120 V` AC).
pub const GBOX_WALL_VOLTAGE_V: f64 = 120.0;
/// Reverse USB-C laptop Power Delivery output (`100 W`).
pub const GBOX_LAPTOP_PD_W: f64 = 100.0;
/// Maximum safe HBM junction temperature in degrees Celsius (`< 85 C` spec limit).
pub const HBM_THERMAL_LIMIT_C: f64 = 85.0;

/// Steady-state `gchip` + `gbox` power and cold-plate thermal report.
#[derive(Clone, Copy, Debug)]
pub struct PowerThermalReport {
    /// Dynamic power across all `4x gchiplet` compute dies (MXU + SRAM + UCIe + Host) in Watts.
    pub compute_dynamic_w: f64,
    /// Temperature-adjusted static leakage power across all `4x gchiplet` dies in Watts.
    pub compute_leakage_w: f64,
    /// Total power of all `16x HBM` stacks (active + background/self-refresh) in Watts.
    pub hbm_total_w: f64,
    /// Total `gchip` 20-die CoWoS package TDP (`4x gchiplet` + `16x HBM`) in Watts.
    pub gchip_package_w: f64,
    /// `gbox` board peripherals (2x M.2 Gen5 NVMe, USB4-to-PCIe bridge, pump/fans) in Watts.
    pub board_periph_w: f64,
    /// `gbox` wall-plug draw at `120 V` AC (excluding optional `+100W` laptop PD) in Watts.
    pub gbox_wall_w: f64,
    /// `gbox` wall-plug draw INCLUDING `+100W` reverse USB-C laptop PD (if enabled) in Watts.
    pub gbox_wall_with_pd_w: f64,
    /// AC wall current at `120 V` (Amps).
    pub wall_current_a: f64,
    /// Approximate VRM core rail current for `4x gchiplet` at `Vdd` (Amps).
    pub core_vrm_current_a: f64,
    /// Steady-state cold-plate base temperature (C).
    pub cold_plate_c: f64,
    /// Steady-state `gchiplet` junction temperature (C).
    pub gchiplet_junction_c: f64,
    /// Steady-state peak `HBM` stack temperature including interposer crosstalk (C).
    pub peak_hbm_c: f64,
    /// `BAR0 0x050` `THERM_MAX_DECIC` register value (`0.1 C` units, e.g., `742` = `74.2 C`).
    pub therm_max_decic: u16,
    /// True iff `peak_hbm_c < 85.0 C` (`therm_max_decic < 850`).
    pub thermal_pass: bool,
}

/// Estimate steady-state power and cold-plate temperature for a given `SimConfig`,
/// die area breakdown, and active decode step report.
pub fn estimate_power_thermal(
    cfg: &SimConfig,
    area: &DieAreaBreakdown,
    decode: &DecodeStepReport,
) -> PowerThermalReport {
    let np = cfg.node.params();
    let hs = cfg.hbm.spec();
    let is_tiny = cfg.profile.gcores_per_die <= 4;
    let active_stacks = if is_tiny { 4.0 } else { hs.stacks_total as f64 };

    if cfg.pwr_mode == PwrMode::Sleep48W {
        // Sleep48W: clock-gated gchiplets, HBM in deep self-refresh, standby board/USB4.
        let compute_leakage_w = area.total_compute_silicon_mm2 * np.leakage_w_per_mm2_at_70c * 0.45;
        let compute_dynamic_w = 2.0; // always-on USB4 BAR0 wake & PMU
        let hbm_total_w = active_stacks * hs.sleep_w_per_stack;
        let gchip_package_w = compute_dynamic_w + compute_leakage_w + hbm_total_w;
        let board_periph_w = 9.0;
        let gbox_wall_w = (gchip_package_w + board_periph_w) / GBOX_PSU_VRM_EFFICIENCY;
        let pd_w = if cfg.include_laptop_pd_100w { GBOX_LAPTOP_PD_W / 0.92 } else { 0.0 };
        let gbox_wall_with_pd_w = gbox_wall_w + pd_w;

        let cold_plate_c = cfg.ambient_c + gchip_package_w * 0.08;
        let gchiplet_junction_c = cold_plate_c + 1.5;
        let peak_hbm_c = cold_plate_c + 1.8;
        let therm_max_decic = (peak_hbm_c * 10.0).round() as u16;

        return PowerThermalReport {
            compute_dynamic_w,
            compute_leakage_w,
            hbm_total_w,
            gchip_package_w,
            board_periph_w,
            gbox_wall_w,
            gbox_wall_with_pd_w,
            wall_current_a: gbox_wall_with_pd_w / GBOX_WALL_VOLTAGE_V,
            core_vrm_current_a: (compute_dynamic_w + compute_leakage_w) / np.vdd_v,
            cold_plate_c,
            gchiplet_junction_c,
            peak_hbm_c,
            therm_max_decic,
            thermal_pass: peak_hbm_c < HBM_THERMAL_LIMIT_C,
        };
    }

    // 1. HBM stack power: dynamic data energy + static background power.
    let hbm_dyn_w = if decode.step_ms > 0.0 {
        decode.hbm_energy_mj / decode.step_ms // mJ / ms == Watts
    } else {
        0.0
    };
    let hbm_idle_scale = match cfg.pwr_mode {
        PwrMode::Eco300W => 0.72, // deeper bank power-down during token-bucket pauses
        _ => 1.0,
    };
    let hbm_total_w = hbm_dyn_w + active_stacks * hs.idle_w_per_stack * hbm_idle_scale;

    // 2. Compute die dynamic power:
    //    - Active MXU switching power from exact MAC energy (`compute_energy_mj / step_ms`)
    //    - Clock tree, SRAM pinning access, UCIe 2x2 mesh PHYs, and HBM controller logic
    let mxu_dyn_w = if decode.step_ms > 0.0 {
        decode.compute_energy_mj / decode.step_ms
    } else {
        0.0
    };
    let dvfs_scale = match cfg.pwr_mode {
        PwrMode::Eco300W => 0.48, // reduced activity & clock gating during Eco token-bucket throttle
        _ => 1.0,
    };
    // Base uncore/clock/SRAM/UCIe dynamic power scales with node C*V^2*f and chip size.
    let size_scale = (cfg.profile.gcores_per_die as f64 / 32.0).max(0.12);
    let uncore_clock_sram_w =
        125.0 * cfg.node.dynamic_power_scale() * dvfs_scale * size_scale;
    let compute_dynamic_w = mxu_dyn_w + uncore_clock_sram_w;

    // 3. Board peripherals (2x M.2 Gen5 NVMe idle/active, USB4 bridge, quiet cooler pump/fans)
    let board_periph_w = match cfg.pwr_mode {
        PwrMode::Eco300W => 22.0,
        _ => 32.0,
    };

    // 4. Cold-plate thermal resistances (quiet desktop liquid / vapor-chamber cold plate):
    //    Turbo ramps pump/fans to achieve lower R_th_cooler; Eco runs whisper-quiet.
    let r_th_cooler = match cfg.pwr_mode {
        PwrMode::Eco300W => 0.062, // C/W
        _ => 0.046,                // C/W
    };
    // Junction-to-cold-plate thermal resistance scales inversely with die area (150 mm^2 -> 0.16 C/W).
    let r_th_jc_die = 0.16 * (150.0 / area.per_gchiplet_mm2.max(15.0)).clamp(0.45, 2.5);
    // HBM stack junction-to-cold-plate thermal resistance (~0.52 C/W per 12-Hi/16-Hi stack).
    let r_th_jc_hbm = 0.52;
    // Lateral thermal crosstalk across the 55 x 52 mm silicon interposer from gchiplet to HBM.
    let crosstalk_coeff = 0.22;

    // 5. Self-consistent thermal-leakage fixed-point iteration (6 iterations converges to < 0.001 C).
    let mut t_j_die = 65.0_f64;
    let mut t_cp = cfg.ambient_c + 20.0;
    let mut t_hbm = 65.0_f64;
    let mut compute_leakage_w = 0.0_f64;

    for _ in 0..6 {
        // Exponential subthreshold leakage scaling with temperature (~2.5% per C around 70 C)
        let temp_factor = (0.025 * (t_j_die - 70.0)).exp().clamp(0.3, 4.0);
        compute_leakage_w =
            area.total_compute_silicon_mm2 * np.leakage_w_per_mm2_at_70c * temp_factor;

        let gchip_pkg_w = compute_dynamic_w + compute_leakage_w + hbm_total_w;
        t_cp = cfg.ambient_c + gchip_pkg_w * r_th_cooler;

        let power_per_die_w = (compute_dynamic_w + compute_leakage_w) / (cfg.profile.tp_ways as f64);
        t_j_die = t_cp + power_per_die_w * r_th_jc_die;

        let power_per_hbm_stack_w = hbm_total_w / active_stacks;
        t_hbm = t_cp
            + power_per_hbm_stack_w * r_th_jc_hbm
            + crosstalk_coeff * (t_j_die - t_cp);
    }

    let gchip_package_w = compute_dynamic_w + compute_leakage_w + hbm_total_w;
    let gbox_wall_w = (gchip_package_w + board_periph_w) / GBOX_PSU_VRM_EFFICIENCY;
    let pd_wall_w = if cfg.include_laptop_pd_100w {
        GBOX_LAPTOP_PD_W / 0.92 // dedicated high-efficiency USB-C PD buck-boost rail
    } else {
        0.0
    };
    let gbox_wall_with_pd_w = gbox_wall_w + pd_wall_w;
    let therm_max_decic = (t_hbm * 10.0).round() as u16;

    PowerThermalReport {
        compute_dynamic_w,
        compute_leakage_w,
        hbm_total_w,
        gchip_package_w,
        board_periph_w,
        gbox_wall_w,
        gbox_wall_with_pd_w,
        wall_current_a: gbox_wall_with_pd_w / GBOX_WALL_VOLTAGE_V,
        core_vrm_current_a: (compute_dynamic_w + compute_leakage_w) / np.vdd_v,
        cold_plate_c: t_cp,
        gchiplet_junction_c: t_j_die,
        peak_hbm_c: t_hbm,
        therm_max_decic,
        thermal_pass: t_hbm < HBM_THERMAL_LIMIT_C,
    }
}
