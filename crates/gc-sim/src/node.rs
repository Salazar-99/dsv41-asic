//! Semiconductor process node, clock, voltage, area, and power-scaling models.
//!
//! Supports:
//! - `Gt2n2nm`: 2nm GAAFET @ 1.5 GHz, 0.72 V (primary production target)
//! - `N4p5nm`: 5nm/4nm FinFET @ 1.25 GHz, 0.80 V (intermediate node benchmark)
//! - `Asap7_7nm`: 7nm FinFET @ 1.0 GHz, 0.85 V (open-source PDK signoff benchmark)

use gc_types::ArchProfile;

use crate::hbm::HbmGen;
use crate::sram::SramCapacity;

/// Target semiconductor process node for `gchiplet` dies.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NodeTech {
    /// 2nm GAAFET (`1.5 GHz`, `0.72 V`).
    Gt2n2nm,
    /// 5nm-class N4P FinFET (`1.25 GHz`, `0.80 V`).
    N4p5nm,
    /// 7nm ASAP7 FinFET (`1.0 GHz`, `0.85 V`).
    Asap7_7nm,
}

/// Process technology physical parameters.
#[derive(Clone, Copy, Debug)]
pub struct NodeParams {
    pub tech: NodeTech,
    pub name: &'static str,
    /// Nominal operating clock frequency in GHz.
    pub clock_ghz: f64,
    /// Nominal core supply voltage in Volts.
    pub vdd_v: f64,
    /// Effective macro-level SRAM density in MB/mm^2 (including banking, ECC, periphery).
    pub sram_mb_per_mm2: f64,
    /// Area of a single `gcore` compute tile (16x32x32 Tri-Mode MXU + MLA/SFU) in mm^2.
    pub gcore_area_mm2: f64,
    /// Area of one HBM4 controller + PHY macro on this node in mm^2.
    pub hbm4_ctrl_phy_mm2: f64,
    /// Area of one HBM3e controller + PHY macro on this node in mm^2.
    pub hbm3e_ctrl_phy_mm2: f64,
    /// Fixed die infrastructure area (UCIe 2x2 PHYs, NoC, 4-Phase FSM, BAR0/USB4, PLL/PMU) in mm^2.
    pub infra_area_mm2: f64,
    /// Routing, power grid, and seal-ring area overhead multiplier.
    pub overhead_factor: f64,
    /// Relative switched-capacitance scaling factor (1.0 at 2nm).
    pub cap_scale: f64,
    /// Nominal leakage power density at 70 C in W/mm^2.
    pub leakage_w_per_mm2_at_70c: f64,
    /// Dynamic energy per MXFP4/FP8 MAC operation in femtojoules (fJ/MAC) at nominal Vdd.
    pub energy_fj_per_mac: f64,
}

/// Detailed die area breakdown for one `gchiplet` and the full `4x gchiplet` package.
#[derive(Clone, Copy, Debug)]
pub struct DieAreaBreakdown {
    pub sram_mm2: f64,
    pub gcore_array_mm2: f64,
    pub hbm_phy_ctrl_mm2: f64,
    pub infra_mm2: f64,
    pub overhead_mm2: f64,
    /// Total area of a single `gchiplet` die in mm^2.
    pub per_gchiplet_mm2: f64,
    /// Total compute silicon area across all `tp_ways` (4) `gchiplet` dies in mm^2.
    pub total_compute_silicon_mm2: f64,
    /// Package silicon interposer area (`55 x 52 mm = 2860 mm^2` for `gchip-full`).
    pub interposer_mm2: f64,
}

impl NodeTech {
    /// Return all supported process nodes in order of scaling.
    pub const fn all() -> [NodeTech; 3] {
        [NodeTech::Gt2n2nm, NodeTech::N4p5nm, NodeTech::Asap7_7nm]
    }

    /// Return the physical parameters for this process node.
    pub const fn params(self) -> NodeParams {
        match self {
            NodeTech::Gt2n2nm => NodeParams {
                tech: NodeTech::Gt2n2nm,
                name: "GT2N 2nm",
                clock_ghz: 1.50,
                vdd_v: 0.72,
                sram_mb_per_mm2: 2.85,
                gcore_area_mm2: 1.50,
                hbm4_ctrl_phy_mm2: 7.50,
                hbm3e_ctrl_phy_mm2: 6.20,
                infra_area_mm2: 18.0,
                overhead_factor: 1.07,
                cap_scale: 1.00,
                leakage_w_per_mm2_at_70c: 0.018,
                energy_fj_per_mac: 42.0,
            },
            NodeTech::N4p5nm => NodeParams {
                tech: NodeTech::N4p5nm,
                name: "N4P 5nm",
                clock_ghz: 1.25,
                vdd_v: 0.80,
                sram_mb_per_mm2: 2.20,
                gcore_area_mm2: 2.32,
                hbm4_ctrl_phy_mm2: 8.25,
                hbm3e_ctrl_phy_mm2: 6.80,
                infra_area_mm2: 24.0,
                overhead_factor: 1.07,
                cap_scale: 1.32,
                leakage_w_per_mm2_at_70c: 0.024,
                energy_fj_per_mac: 68.0,
            },
            NodeTech::Asap7_7nm => NodeParams {
                tech: NodeTech::Asap7_7nm,
                name: "ASAP7 7nm",
                clock_ghz: 1.00,
                vdd_v: 0.85,
                sram_mb_per_mm2: 1.50,
                gcore_area_mm2: 3.52,
                hbm4_ctrl_phy_mm2: 9.00,
                hbm3e_ctrl_phy_mm2: 7.50,
                infra_area_mm2: 30.0,
                overhead_factor: 1.07,
                cap_scale: 1.75,
                leakage_w_per_mm2_at_70c: 0.030,
                energy_fj_per_mac: 102.0,
            },
        }
    }

    /// Cycle period in nanoseconds.
    #[inline]
    pub fn cycle_ns(self) -> f64 {
        1.0 / self.params().clock_ghz
    }

    /// Relative dynamic power scaling factor (`C * V^2 * f`) normalized to `Gt2n2nm = 1.0`.
    pub fn dynamic_power_scale(self) -> f64 {
        let base = NodeTech::Gt2n2nm.params();
        let p = self.params();
        let base_cv2f = base.cap_scale * base.vdd_v * base.vdd_v * base.clock_ghz;
        let cur_cv2f = p.cap_scale * p.vdd_v * p.vdd_v * p.clock_ghz;
        cur_cv2f / base_cv2f
    }

    /// Estimate `gchiplet` and total `gchip` silicon area for a given profile, SRAM option, and HBM generation.
    pub fn estimate_area(
        self,
        profile: &ArchProfile,
        sram_cap: SramCapacity,
        hbm_gen: HbmGen,
    ) -> DieAreaBreakdown {
        let p = self.params();
        let is_tiny = profile.gcores_per_die <= 4;

        // For gchip-tiny, scale SRAM and HBM controllers proportionally to the miniature verification die.
        let effective_sram_mb = if is_tiny {
            (sram_cap.megabytes() as f64) * (profile.gcores_per_die as f64 / 32.0)
        } else {
            sram_cap.megabytes() as f64
        };
        let sram_mm2 = effective_sram_mb / p.sram_mb_per_mm2;
        let gcore_array_mm2 = (profile.gcores_per_die as f64) * p.gcore_area_mm2;

        let hbm_stacks_per_die = if is_tiny { 1.0 } else { 4.0 };
        let phy_each = match hbm_gen {
            HbmGen::Hbm4 => p.hbm4_ctrl_phy_mm2,
            HbmGen::Hbm3e => p.hbm3e_ctrl_phy_mm2,
        };
        let hbm_phy_ctrl_mm2 = hbm_stacks_per_die * phy_each;

        let infra_mm2 = if is_tiny {
            p.infra_area_mm2 * 0.25
        } else {
            p.infra_area_mm2
        };

        let raw_sum = sram_mm2 + gcore_array_mm2 + hbm_phy_ctrl_mm2 + infra_mm2;
        let per_gchiplet_mm2 = raw_sum * p.overhead_factor;
        let overhead_mm2 = per_gchiplet_mm2 - raw_sum;
        let total_compute_silicon_mm2 = per_gchiplet_mm2 * (profile.tp_ways as f64);
        let interposer_mm2 = if is_tiny { 20.0 * 20.0 } else { 55.0 * 52.0 };

        DieAreaBreakdown {
            sram_mm2,
            gcore_array_mm2,
            hbm_phy_ctrl_mm2,
            infra_mm2,
            overhead_mm2,
            per_gchiplet_mm2,
            total_compute_silicon_mm2,
            interposer_mm2,
        }
    }
}
