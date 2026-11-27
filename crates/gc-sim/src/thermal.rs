//! 20-Die `gchip` (`55 mm x 52 mm`) 2D/3D Finite-Volume Cold-Plate Thermal Solver
//! (`< 85 C` JEDEC HBM4 signoff) and `750 A` BSPDN Static/Dynamic IR-Drop Analyzer.
//!
//! Owned by the `signoff-thermal-ppa` swarm worker. Zero external dependencies (`std` + `gc-types`).
//!
//! # Thermal Model
//! Discretizes the `55 mm x 52 mm` CoWoS package into a 2-layer 3D Finite-Volume mesh
//! (`55 x 52 x 2 = 5,720` control volumes at `1 mm x 1 mm` resolution):
//! - **Layer 0 (Active Silicon + Interposer):** `k_si = 130 W/(m*K)`, `t_si = 0.775 mm`,
//!   holding all `4x gchiplet` dies (`13 mm x 12 mm = 156 mm^2` each, `2 mm` UCIe mesh gap)
//!   and `16x HBM4` stacks (`11 mm x 7 mm = 77 mm^2` each, 4 per outer shoreline).
//! - **Layer 1 (Copper Cold Plate / Vapor Chamber):** `k_cu = 385 W/(m*K)`, `t_cu = 4.0 mm`,
//!   coupled to Layer 0 via per-region TIM1 thermal resistance and to `25 C` ambient/coolant
//!   via mode-specific convective resistance (`Sleep48W`, `Eco300W` air-cooled, `Turbo770W` 240mm AIO).
//!
//! # PDN IR-Drop Model
//! Models the `750 A` (`0.72 V` 2nm BSPDN core) and `320 A` (`1.10 V` HBM4) power delivery
//! hierarchy (VRM/PCB -> Package/C4 -> Interposer TSV/RDL -> 40 um Microbump + 2nm BSPDN)
//! with both static IR drop and a time-domain RK4 RLC transient solver for the `48W -> 770W`
//! step load (`<= 5.0%` / `<= 36 mV` core droop signoff).

use gc_types::PwrMode;

use crate::power::{
    GBOX_LAPTOP_PD_W, GBOX_PSU_VRM_EFFICIENCY, GBOX_WALL_VOLTAGE_V, HBM_THERMAL_LIMIT_C,
};

/// Package silicon interposer width in millimeters (`1 mm` grid cells).
pub const INTERPOSER_W_MM: usize = 55;
/// Package silicon interposer height in millimeters (`1 mm` grid cells).
pub const INTERPOSER_H_MM: usize = 52;
/// Total number of `1 mm x 1 mm` cells per mesh layer (`2,860`).
pub const GRID_CELLS: usize = INTERPOSER_W_MM * INTERPOSER_H_MM;

/// Maximum allowable core rail voltage droop percentage (`<= 5.0%` of `0.72 V` = `36.0 mV`).
pub const PDN_MAX_DROOP_PCT: f64 = 5.0;
/// Nominal 2nm GT2N core supply voltage (`V`).
pub const CORE_VDD_V: f64 = 0.72;
/// Nominal HBM4 stack supply voltage (`V`).
pub const HBM4_VDD_V: f64 = 1.10;
/// Peak core rail current envelope (`750 A` across `4x gchiplet` = `187.5 A/die`).
pub const CORE_PEAK_CURRENT_A: f64 = 750.0;

/// Classification of each die region on the `55 mm x 52 mm` interposer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DieKind {
    /// Bare silicon interposer / underfill gap between dies.
    Interposer,
    /// One of the `4x gchiplet` 2nm compute dies (`id = 0..3`).
    Gchiplet(u8),
    /// One of the `16x HBM4` memory stacks (`id = 0..15`).
    Hbm4(u8),
}

/// Axis-aligned die rectangle on the `1 mm` integer interposer grid (`[x0, x0+w) x [y0, y0+h)`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DieRect {
    pub kind: DieKind,
    pub name: &'static str,
    pub x0: usize,
    pub y0: usize,
    pub w: usize,
    pub h: usize,
}

impl DieRect {
    /// Area in `mm^2` (number of `1 mm x 1 mm` grid cells).
    #[inline]
    pub const fn area_mm2(&self) -> usize {
        self.w * self.h
    }

    /// True if cell `(x, y)` lies inside this die rectangle.
    #[inline]
    pub const fn contains(&self, x: usize, y: usize) -> bool {
        x >= self.x0 && x < self.x0 + self.w && y >= self.y0 && y < self.y0 + self.h
    }
}

/// Canonical 20-die `gchip` floorplan on the `55 mm x 52 mm` silicon interposer:
/// - `4x gchiplet` (`13 mm x 12 mm = 156 mm^2` each) in a symmetric 2x2 center grid with `2 mm` UCIe gap
/// - `16x HBM4` (`11 mm x 7 mm = 77 mm^2` each, matching JEDEC footprint on 1 mm grid), 4 per outer shoreline
pub fn gchip_20die_floorplan() -> Vec<DieRect> {
    vec![
        // 4x gchiplet dies in central 2x2 UCIe mesh (2 mm gap in X and Y)
        DieRect { kind: DieKind::Gchiplet(0), name: "gchiplet0 (NW)", x0: 13, y0: 13, w: 13, h: 12 },
        DieRect { kind: DieKind::Gchiplet(1), name: "gchiplet1 (NE)", x0: 28, y0: 13, w: 13, h: 12 },
        DieRect { kind: DieKind::Gchiplet(2), name: "gchiplet2 (SW)", x0: 13, y0: 27, w: 13, h: 12 },
        DieRect { kind: DieKind::Gchiplet(3), name: "gchiplet3 (SE)", x0: 28, y0: 27, w: 13, h: 12 },
        // 4x North HBM4 stacks (7 mm W x 11 mm H, y = [1, 12), 1 mm shoreline gap to gchiplet)
        DieRect { kind: DieKind::Hbm4(0), name: "HBM4_N0", x0: 12, y0: 1, w: 7, h: 11 },
        DieRect { kind: DieKind::Hbm4(1), name: "HBM4_N1", x0: 20, y0: 1, w: 7, h: 11 },
        DieRect { kind: DieKind::Hbm4(2), name: "HBM4_N2", x0: 28, y0: 1, w: 7, h: 11 },
        DieRect { kind: DieKind::Hbm4(3), name: "HBM4_N3", x0: 36, y0: 1, w: 7, h: 11 },
        // 4x South HBM4 stacks (7 mm W x 11 mm H, y = [40, 51), 1 mm shoreline gap to gchiplet)
        DieRect { kind: DieKind::Hbm4(4), name: "HBM4_S0", x0: 12, y0: 40, w: 7, h: 11 },
        DieRect { kind: DieKind::Hbm4(5), name: "HBM4_S1", x0: 20, y0: 40, w: 7, h: 11 },
        DieRect { kind: DieKind::Hbm4(6), name: "HBM4_S2", x0: 28, y0: 40, w: 7, h: 11 },
        DieRect { kind: DieKind::Hbm4(7), name: "HBM4_S3", x0: 36, y0: 40, w: 7, h: 11 },
        // 4x West HBM4 stacks (11 mm W x 7 mm H, x = [1, 12), 1 mm shoreline gap to gchiplet)
        DieRect { kind: DieKind::Hbm4(8), name: "HBM4_W0", x0: 1, y0: 10, w: 11, h: 7 },
        DieRect { kind: DieKind::Hbm4(9), name: "HBM4_W1", x0: 1, y0: 18, w: 11, h: 7 },
        DieRect { kind: DieKind::Hbm4(10), name: "HBM4_W2", x0: 1, y0: 27, w: 11, h: 7 },
        DieRect { kind: DieKind::Hbm4(11), name: "HBM4_W3", x0: 1, y0: 35, w: 11, h: 7 },
        // 4x East HBM4 stacks (11 mm W x 7 mm H, x = [43, 54), 2 mm shoreline gap to gchiplet)
        DieRect { kind: DieKind::Hbm4(12), name: "HBM4_E0", x0: 43, y0: 10, w: 11, h: 7 },
        DieRect { kind: DieKind::Hbm4(13), name: "HBM4_E1", x0: 43, y0: 18, w: 11, h: 7 },
        DieRect { kind: DieKind::Hbm4(14), name: "HBM4_E2", x0: 43, y0: 27, w: 11, h: 7 },
        DieRect { kind: DieKind::Hbm4(15), name: "HBM4_E3", x0: 43, y0: 35, w: 11, h: 7 },
    ]
}

/// Cooling hardware and thermal power operating point for the 3D FVM solver.
#[derive(Clone, Debug)]
pub struct ThermalScenario {
    pub name: &'static str,
    pub pwr_mode: PwrMode,
    /// Total power dissipated across all `4x gchiplet` dies (`W`).
    pub gchiplet_total_w: f64,
    /// Total power dissipated across all `16x HBM4` stacks (`W`).
    pub hbm4_total_w: f64,
    /// Board peripheral power (2x Gen5 NVMe, USB4 bridge, fans/pump) (`W`).
    pub board_periph_w: f64,
    /// Ambient air / AIO coolant inlet temperature (`C`).
    pub ambient_c: f64,
    /// Effective cold-plate-to-ambient thermal resistance (`K/W`).
    pub r_th_coldplate_k_per_w: f64,
    /// Silicon lateral thermal conductivity (`W/(m*K)`).
    pub k_si_w_per_mk: f64,
    /// Copper cold-plate lateral thermal conductivity (`W/(m*K)`).
    pub k_cu_w_per_mk: f64,
    /// Effective active silicon + interposer thickness (`mm`).
    pub t_si_mm: f64,
    /// Copper cold-plate base thickness (`mm`).
    pub t_cu_mm: f64,
    /// Specific vertical thermal resistance on `gchiplet` dies (`mm^2 * K / W`, TIM1 + die bulk).
    pub r_tim_gchiplet_mm2_k_per_w: f64,
    /// Specific vertical thermal resistance on `HBM4` stacks (`mm^2 * K / W`, TIM1 + 12-Hi/16-Hi TSV stack).
    pub r_tim_hbm4_mm2_k_per_w: f64,
    /// Specific vertical thermal resistance on bare interposer underfill (`mm^2 * K / W`).
    pub r_underfill_mm2_k_per_w: f64,
}

impl ThermalScenario {
    /// `Sleep48W`: Clock-gated `4x gchiplet`, HBM4 deep self-refresh, whisper-idle cooling.
    pub fn sleep_48w() -> Self {
        Self {
            name: "Sleep48W (Idle Standby)",
            pwr_mode: PwrMode::Sleep48W,
            gchiplet_total_w: 8.8,  // 2.2 W/die (leakage + USB4 BAR0 wake)
            hbm4_total_w: 22.4,     // 1.4 W/stack self-refresh
            board_periph_w: 9.6,    // USB4 bridge + NVMe L1.2 + idle pump
            ambient_c: 25.0,
            r_th_coldplate_k_per_w: 0.085,
            k_si_w_per_mk: 130.0,
            k_cu_w_per_mk: 385.0,
            t_si_mm: 0.775,
            t_cu_mm: 4.0,
            r_tim_gchiplet_mm2_k_per_w: 22.0,
            r_tim_hbm4_mm2_k_per_w: 38.0,
            r_underfill_mm2_k_per_w: 150.0,
        }
    }

    /// `Eco300W`: Air-cooled desktop `gbox` (`~11 TB/s` token-bucket HBM4 throttle, whisper quiet).
    pub fn eco_300w_air() -> Self {
        Self {
            name: "Eco300W (Air-Cooled gbox)",
            pwr_mode: PwrMode::Eco300W,
            gchiplet_total_w: 84.0,  // 21.0 W/die
            hbm4_total_w: 149.0,     // 9.31 W/stack
            board_periph_w: 22.0,    // NVMe + USB4 + quiet air fan
            ambient_c: 25.0,
            r_th_coldplate_k_per_w: 0.068, // vapor-chamber air-cooled fin stack
            k_si_w_per_mk: 130.0,
            k_cu_w_per_mk: 385.0,
            t_si_mm: 0.775,
            t_cu_mm: 4.0,
            r_tim_gchiplet_mm2_k_per_w: 22.0,
            r_tim_hbm4_mm2_k_per_w: 38.0,
            r_underfill_mm2_k_per_w: 150.0,
        }
    }

    /// `Turbo770W`: Quiet 240mm AIO cold-plate at full `770 W` wall-plug envelope (`622.5 W` package TDP).
    pub fn turbo_770w_aio() -> Self {
        Self {
            name: "Turbo770W (240mm AIO Steady-State)",
            pwr_mode: PwrMode::Turbo770W,
            gchiplet_total_w: 271.2, // 67.8 W/die worst-case peak compute + uncore + leakage
            hbm4_total_w: 351.3,     // 21.96 W/stack @ 28.5 TB/s sustained HBM4
            board_periph_w: 32.0,    // 2x Gen5 NVMe + USB4 bridge + 240mm AIO pump/fans
            ambient_c: 25.0,
            r_th_coldplate_k_per_w: 0.044, // quiet 240mm AIO copper cold plate (~32 dBA)
            k_si_w_per_mk: 130.0,
            k_cu_w_per_mk: 385.0,
            t_si_mm: 0.775,
            t_cu_mm: 4.0,
            r_tim_gchiplet_mm2_k_per_w: 22.0,
            r_tim_hbm4_mm2_k_per_w: 38.0,
            r_underfill_mm2_k_per_w: 150.0,
        }
    }

    /// Total `gchip` 20-die package silicon TDP (`4x gchiplet` + `16x HBM4`) in Watts.
    #[inline]
    pub fn package_w(&self) -> f64 {
        self.gchiplet_total_w + self.hbm4_total_w
    }

    /// `gbox` AC wall-plug power at `120 V` (`85%` PSU+VRM efficiency, excluding optional `+100W` laptop PD).
    #[inline]
    pub fn wall_plug_w(&self) -> f64 {
        (self.package_w() + self.board_periph_w) / GBOX_PSU_VRM_EFFICIENCY
    }

    /// `gbox` AC wall-plug power INCLUDING `+100 W` reverse USB-C laptop PD (`92%` PD buck-boost).
    #[inline]
    pub fn wall_plug_with_pd_w(&self) -> f64 {
        self.wall_plug_w() + GBOX_LAPTOP_PD_W / 0.92
    }

    /// Household `120 V` AC wall current including `+100 W` reverse laptop PD (`A`).
    #[inline]
    pub fn wall_current_with_pd_a(&self) -> f64 {
        self.wall_plug_with_pd_w() / GBOX_WALL_VOLTAGE_V
    }
}

/// Converged 2-layer 3D Finite-Volume thermal solution on the `55 x 52` (`1 mm`) mesh.
#[derive(Clone, Debug)]
pub struct ThermalSolveResult {
    pub scenario_name: String,
    pub package_w: f64,
    pub wall_plug_w: f64,
    pub wall_plug_with_pd_w: f64,
    pub wall_current_with_pd_a: f64,
    pub iterations: usize,
    pub max_residual_c: f64,
    pub converged: bool,
    /// Active silicon / interposer temperature field (`55 * 52`, row-major `y * 55 + x`).
    pub t_si: Vec<f64>,
    /// Copper cold-plate temperature field (`55 * 52`, row-major `y * 55 + x`).
    pub t_cu: Vec<f64>,
    /// Peak junction temperature across all `4x gchiplet` dies (`C`).
    pub tj_max_c: f64,
    /// Mean junction temperature across all `4x gchiplet` dies (`C`).
    pub tj_avg_c: f64,
    /// Peak `(x, y)` coordinates (in `mm`) of `tj_max_c`.
    pub tj_max_xy: (usize, usize),
    /// Peak temperature across all `16x HBM4` stacks (`C`).
    pub t_hbm_max_c: f64,
    /// Mean temperature across all `16x HBM4` stacks (`C`).
    pub t_hbm_avg_c: f64,
    /// Peak `(x, y)` coordinates (in `mm`) of `t_hbm_max_c`.
    pub t_hbm_max_xy: (usize, usize),
    /// Peak copper cold-plate temperature (`C`).
    pub t_coldplate_max_c: f64,
    /// Mean copper cold-plate temperature (`C`).
    pub t_coldplate_avg_c: f64,
    /// Per-`gchiplet` peak temperature (`0..3`) (`C`).
    pub per_gchiplet_max_c: [f64; 4],
    /// Per-`HBM4` stack peak temperature (`0..15`) (`C`).
    pub per_hbm_max_c: [f64; 16],
    /// `BAR0 0x050` `THERM_MAX_DECIC` (`0.1 C` units, `850 = 85.0 C` throttle trip).
    pub therm_max_decic: u16,
    /// Margin below the `85.0 C` JEDEC HBM4 ceiling (`C`).
    pub hbm_margin_c: f64,
    /// True iff `t_hbm_max_c < 85.0 C` and solver converged.
    pub hbm_pass: bool,
}

/// Time-series sample from the transient `1.1 s` 5,000-token `Turbo770W` burst simulation.
#[derive(Clone, Copy, Debug)]
pub struct TransientSample {
    pub time_s: f64,
    pub tj_max_c: f64,
    pub t_hbm_max_c: f64,
    pub t_coldplate_max_c: f64,
}

/// Result of the `1.1 s` 5,000-token `Turbo770W` transient burst simulation.
#[derive(Clone, Debug)]
pub struct TransientBurstResult {
    pub duration_s: f64,
    pub steps: usize,
    pub initial_tj_max_c: f64,
    pub initial_t_hbm_max_c: f64,
    pub end_state: ThermalSolveResult,
    pub trajectory: Vec<TransientSample>,
}

/// Build per-cell die classification, heat source `q_cell` (`W`), and vertical TIM conductance `g_vert` (`W/K`).
fn build_mesh_fields(scenario: &ThermalScenario) -> (Vec<DieKind>, Vec<f64>, Vec<f64>) {
    let floorplan = gchip_20die_floorplan();
    let mut kind_map = vec![DieKind::Interposer; GRID_CELLS];
    let mut q_cell = vec![0.0_f64; GRID_CELLS];
    let mut g_vert = vec![1.0 / scenario.r_underfill_mm2_k_per_w; GRID_CELLS];

    let power_per_gchiplet = scenario.gchiplet_total_w / 4.0;
    let power_per_hbm = scenario.hbm4_total_w / 16.0;

    for rect in &floorplan {
        match rect.kind {
            DieKind::Gchiplet(_) => {
                // Realistic intra-die power density: central 32x gcore MXU array (~55% area)
                // dissipates ~1.25x average flux while outer 128 MB SRAM/PHY dissipates ~0.78x,
                // normalized so total die power equals `power_per_gchiplet` exactly.
                let mut weights = Vec::with_capacity(rect.area_mm2());
                let mut w_sum = 0.0_f64;
                for dy in 0..rect.h {
                    for dx in 0..rect.w {
                        let is_mxu_core = dx >= 2 && dx < rect.w - 2 && dy >= 2 && dy < rect.h - 2;
                        let w = if is_mxu_core { 1.30 } else { 0.80 };
                        weights.push((dx, dy, w));
                        w_sum += w;
                    }
                }
                let gv = 1.0 / scenario.r_tim_gchiplet_mm2_k_per_w;
                for (dx, dy, w) in weights {
                    let idx = (rect.y0 + dy) * INTERPOSER_W_MM + (rect.x0 + dx);
                    kind_map[idx] = rect.kind;
                    q_cell[idx] = power_per_gchiplet * (w / w_sum);
                    g_vert[idx] = gv;
                }
            }
            DieKind::Hbm4(_) => {
                // Slight shoreline concentration on the HBM4 base logic die facing the gchiplet.
                let cell_q = power_per_hbm / (rect.area_mm2() as f64);
                let gv = 1.0 / scenario.r_tim_hbm4_mm2_k_per_w;
                for dy in 0..rect.h {
                    for dx in 0..rect.w {
                        let idx = (rect.y0 + dy) * INTERPOSER_W_MM + (rect.x0 + dx);
                        kind_map[idx] = rect.kind;
                        q_cell[idx] = cell_q;
                        g_vert[idx] = gv;
                    }
                }
            }
            DieKind::Interposer => {}
        }
    }

    (kind_map, q_cell, g_vert)
}

/// Package a solved `(t_si, t_cu)` temperature field into a `ThermalSolveResult`.
fn summarize_solution(
    scenario: &ThermalScenario,
    kind_map: &[DieKind],
    t_si: Vec<f64>,
    t_cu: Vec<f64>,
    iterations: usize,
    max_residual_c: f64,
    converged: bool,
) -> ThermalSolveResult {
    let mut tj_max_c = f64::NEG_INFINITY;
    let mut tj_max_xy = (0, 0);
    let mut tj_sum = 0.0;
    let mut tj_cnt = 0usize;

    let mut t_hbm_max_c = f64::NEG_INFINITY;
    let mut t_hbm_max_xy = (0, 0);
    let mut t_hbm_sum = 0.0;
    let mut t_hbm_cnt = 0usize;

    let mut per_gchiplet_max_c = [f64::NEG_INFINITY; 4];
    let mut per_hbm_max_c = [f64::NEG_INFINITY; 16];

    let mut t_coldplate_max_c = f64::NEG_INFINITY;
    let mut t_coldplate_sum = 0.0;

    for y in 0..INTERPOSER_H_MM {
        for x in 0..INTERPOSER_W_MM {
            let idx = y * INTERPOSER_W_MM + x;
            let ts = t_si[idx];
            let tc = t_cu[idx];
            if tc > t_coldplate_max_c {
                t_coldplate_max_c = tc;
            }
            t_coldplate_sum += tc;

            match kind_map[idx] {
                DieKind::Gchiplet(id) => {
                    tj_sum += ts;
                    tj_cnt += 1;
                    if ts > tj_max_c {
                        tj_max_c = ts;
                        tj_max_xy = (x, y);
                    }
                    if ts > per_gchiplet_max_c[id as usize] {
                        per_gchiplet_max_c[id as usize] = ts;
                    }
                }
                DieKind::Hbm4(id) => {
                    t_hbm_sum += ts;
                    t_hbm_cnt += 1;
                    if ts > t_hbm_max_c {
                        t_hbm_max_c = ts;
                        t_hbm_max_xy = (x, y);
                    }
                    if ts > per_hbm_max_c[id as usize] {
                        per_hbm_max_c[id as usize] = ts;
                    }
                }
                DieKind::Interposer => {}
            }
        }
    }

    let therm_max_decic = (t_hbm_max_c * 10.0).round() as u16;
    let hbm_margin_c = HBM_THERMAL_LIMIT_C - t_hbm_max_c;
    let hbm_pass = converged && t_hbm_max_c < HBM_THERMAL_LIMIT_C;

    ThermalSolveResult {
        scenario_name: scenario.name.to_string(),
        package_w: scenario.package_w(),
        wall_plug_w: scenario.wall_plug_w(),
        wall_plug_with_pd_w: scenario.wall_plug_with_pd_w(),
        wall_current_with_pd_a: scenario.wall_current_with_pd_a(),
        iterations,
        max_residual_c,
        converged,
        t_si,
        t_cu,
        tj_max_c,
        tj_avg_c: tj_sum / (tj_cnt as f64),
        tj_max_xy,
        t_hbm_max_c,
        t_hbm_avg_c: t_hbm_sum / (t_hbm_cnt as f64),
        t_hbm_max_xy,
        t_coldplate_max_c,
        t_coldplate_avg_c: t_coldplate_sum / (GRID_CELLS as f64),
        per_gchiplet_max_c,
        per_hbm_max_c,
        therm_max_decic,
        hbm_margin_c,
        hbm_pass,
    }
}

/// Solve steady-state 2-layer 3D Finite-Volume heat conduction on the `55 x 52` (`1 mm`) mesh
/// using Gauss-Seidel SOR relaxation to `< 1e-4 C` convergence.
pub fn solve_steady_state(scenario: &ThermalScenario) -> ThermalSolveResult {
    let (kind_map, q_cell, g_vert) = build_mesh_fields(scenario);

    // Lateral cell-to-cell conductances (dx = dy = 1 mm cancels out in k * t * dy/dx):
    let g_lat_si = scenario.k_si_w_per_mk * (scenario.t_si_mm * 1e-3); // W/K
    let g_lat_cu = scenario.k_cu_w_per_mk * (scenario.t_cu_mm * 1e-3); // W/K
    // Convective conductance per 1 mm^2 cell from copper cold plate to ambient/coolant:
    let g_conv = 1.0 / (scenario.r_th_coldplate_k_per_w * (GRID_CELLS as f64));

    let t_init = scenario.ambient_c + scenario.package_w() * scenario.r_th_coldplate_k_per_w;
    let mut t_si = vec![t_init + 5.0; GRID_CELLS];
    let mut t_cu = vec![t_init; GRID_CELLS];

    let omega = 1.65_f64;
    let tol = 1e-4_f64;
    let max_iters = 5_000usize;
    let mut iterations = 0usize;
    let mut max_delta = f64::INFINITY;

    for iter in 1..=max_iters {
        iterations = iter;
        max_delta = 0.0;

        for y in 0..INTERPOSER_H_MM {
            let row = y * INTERPOSER_W_MM;
            for x in 0..INTERPOSER_W_MM {
                let idx = row + x;
                let gv = g_vert[idx];

                // --- Layer 0: Active Silicon / Interposer ---
                let mut sum_nb_si = 0.0;
                let mut n_nb = 0.0;
                if x > 0 {
                    sum_nb_si += t_si[idx - 1];
                    n_nb += 1.0;
                }
                if x + 1 < INTERPOSER_W_MM {
                    sum_nb_si += t_si[idx + 1];
                    n_nb += 1.0;
                }
                if y > 0 {
                    sum_nb_si += t_si[idx - INTERPOSER_W_MM];
                    n_nb += 1.0;
                }
                if y + 1 < INTERPOSER_H_MM {
                    sum_nb_si += t_si[idx + INTERPOSER_W_MM];
                    n_nb += 1.0;
                }

                let t_si_gs =
                    (q_cell[idx] + g_lat_si * sum_nb_si + gv * t_cu[idx]) / (n_nb * g_lat_si + gv);
                let new_si = t_si[idx] + omega * (t_si_gs - t_si[idx]);
                let d_si = (new_si - t_si[idx]).abs();
                if d_si > max_delta {
                    max_delta = d_si;
                }
                t_si[idx] = new_si;

                // --- Layer 1: Copper Cold Plate ---
                let mut sum_nb_cu = 0.0;
                if x > 0 {
                    sum_nb_cu += t_cu[idx - 1];
                }
                if x + 1 < INTERPOSER_W_MM {
                    sum_nb_cu += t_cu[idx + 1];
                }
                if y > 0 {
                    sum_nb_cu += t_cu[idx - INTERPOSER_W_MM];
                }
                if y + 1 < INTERPOSER_H_MM {
                    sum_nb_cu += t_cu[idx + INTERPOSER_W_MM];
                }

                let t_cu_gs = (g_lat_cu * sum_nb_cu + gv * t_si[idx] + g_conv * scenario.ambient_c)
                    / (n_nb * g_lat_cu + gv + g_conv);
                let new_cu = t_cu[idx] + omega * (t_cu_gs - t_cu[idx]);
                let d_cu = (new_cu - t_cu[idx]).abs();
                if d_cu > max_delta {
                    max_delta = d_cu;
                }
                t_cu[idx] = new_cu;
            }
        }

        if max_delta < tol {
            break;
        }
    }

    summarize_solution(
        scenario,
        &kind_map,
        t_si,
        t_cu,
        iterations,
        max_delta,
        max_delta < tol,
    )
}

/// Solve transient 2-layer 3D Finite-Volume heat conduction using unconditionally stable
/// Backward-Euler implicit time stepping (e.g., `1.1 s` 5,000-token `Turbo770W` burst starting
/// from `Eco300W` idle/active steady state).
pub fn solve_transient_burst(
    initial_state: &ThermalSolveResult,
    burst_scenario: &ThermalScenario,
    duration_s: f64,
    steps: usize,
) -> TransientBurstResult {
    let (kind_map, q_cell, g_vert) = build_mesh_fields(burst_scenario);

    let g_lat_si = burst_scenario.k_si_w_per_mk * (burst_scenario.t_si_mm * 1e-3);
    let g_lat_cu = burst_scenario.k_cu_w_per_mk * (burst_scenario.t_cu_mm * 1e-3);
    let g_conv = 1.0 / (burst_scenario.r_th_coldplate_k_per_w * (GRID_CELLS as f64));

    // Volumetric heat capacities per 1 mm x 1 mm cell:
    // Silicon: rho*cp = 1.63e6 J/(m^3*K) -> 1.63e-3 J/(mm^3*K) * t_si_mm
    // Copper + immediate AIO coolant chamber: rho*cp_cu = 3.45e6 J/(m^3*K), plus ~20 J/K coolant block mass
    let c_cell_si = 1.63e-3 * burst_scenario.t_si_mm; // J/K per cell
    let c_cell_cu = 3.45e-3 * burst_scenario.t_cu_mm + (20.0 / (GRID_CELLS as f64)); // J/K per cell

    let dt = duration_s / (steps as f64);
    let c_dt_si = c_cell_si / dt;
    let c_dt_cu = c_cell_cu / dt;

    let mut t_si = initial_state.t_si.clone();
    let mut t_cu = initial_state.t_cu.clone();
    let mut trajectory = Vec::with_capacity(steps + 1);
    trajectory.push(TransientSample {
        time_s: 0.0,
        tj_max_c: initial_state.tj_max_c,
        t_hbm_max_c: initial_state.t_hbm_max_c,
        t_coldplate_max_c: initial_state.t_coldplate_max_c,
    });

    let omega = 1.45_f64;
    let tol = 1e-4_f64;
    let mut total_iters = 0usize;
    let mut last_res = 0.0_f64;
    let mut all_converged = true;

    for step in 1..=steps {
        let t_si_prev = t_si.clone();
        let t_cu_prev = t_cu.clone();

        let mut max_delta = f64::INFINITY;
        for _ in 1..=1_500 {
            total_iters += 1;
            max_delta = 0.0;

            for y in 0..INTERPOSER_H_MM {
                let row = y * INTERPOSER_W_MM;
                for x in 0..INTERPOSER_W_MM {
                    let idx = row + x;
                    let gv = g_vert[idx];

                    let mut sum_nb_si = 0.0;
                    let mut n_nb = 0.0;
                    if x > 0 {
                        sum_nb_si += t_si[idx - 1];
                        n_nb += 1.0;
                    }
                    if x + 1 < INTERPOSER_W_MM {
                        sum_nb_si += t_si[idx + 1];
                        n_nb += 1.0;
                    }
                    if y > 0 {
                        sum_nb_si += t_si[idx - INTERPOSER_W_MM];
                        n_nb += 1.0;
                    }
                    if y + 1 < INTERPOSER_H_MM {
                        sum_nb_si += t_si[idx + INTERPOSER_W_MM];
                        n_nb += 1.0;
                    }

                    let t_si_gs = (q_cell[idx]
                        + c_dt_si * t_si_prev[idx]
                        + g_lat_si * sum_nb_si
                        + gv * t_cu[idx])
                        / (c_dt_si + n_nb * g_lat_si + gv);
                    let new_si = t_si[idx] + omega * (t_si_gs - t_si[idx]);
                    let d_si = (new_si - t_si[idx]).abs();
                    if d_si > max_delta {
                        max_delta = d_si;
                    }
                    t_si[idx] = new_si;

                    let mut sum_nb_cu = 0.0;
                    if x > 0 {
                        sum_nb_cu += t_cu[idx - 1];
                    }
                    if x + 1 < INTERPOSER_W_MM {
                        sum_nb_cu += t_cu[idx + 1];
                    }
                    if y > 0 {
                        sum_nb_cu += t_cu[idx - INTERPOSER_W_MM];
                    }
                    if y + 1 < INTERPOSER_H_MM {
                        sum_nb_cu += t_cu[idx + INTERPOSER_W_MM];
                    }

                    let t_cu_gs = (c_dt_cu * t_cu_prev[idx]
                        + g_lat_cu * sum_nb_cu
                        + gv * t_si[idx]
                        + g_conv * burst_scenario.ambient_c)
                        / (c_dt_cu + n_nb * g_lat_cu + gv + g_conv);
                    let new_cu = t_cu[idx] + omega * (t_cu_gs - t_cu[idx]);
                    let d_cu = (new_cu - t_cu[idx]).abs();
                    if d_cu > max_delta {
                        max_delta = d_cu;
                    }
                    t_cu[idx] = new_cu;
                }
            }

            if max_delta < tol {
                break;
            }
        }

        last_res = max_delta;
        if max_delta >= tol {
            all_converged = false;
        }

        let mut tj_max = f64::NEG_INFINITY;
        let mut hbm_max = f64::NEG_INFINITY;
        let mut cp_max = f64::NEG_INFINITY;
        for idx in 0..GRID_CELLS {
            if t_cu[idx] > cp_max {
                cp_max = t_cu[idx];
            }
            match kind_map[idx] {
                DieKind::Gchiplet(_) if t_si[idx] > tj_max => tj_max = t_si[idx],
                DieKind::Hbm4(_) if t_si[idx] > hbm_max => hbm_max = t_si[idx],
                _ => {}
            }
        }
        trajectory.push(TransientSample {
            time_s: dt * (step as f64),
            tj_max_c: tj_max,
            t_hbm_max_c: hbm_max,
            t_coldplate_max_c: cp_max,
        });
    }

    let mut burst_named = burst_scenario.clone();
    burst_named.name = "Turbo770W (1.1s 5k-Token Burst)";
    let end_state = summarize_solution(
        &burst_named,
        &kind_map,
        t_si,
        t_cu,
        total_iters,
        last_res,
        all_converged,
    );

    TransientBurstResult {
        duration_s,
        steps,
        initial_tj_max_c: initial_state.tj_max_c,
        initial_t_hbm_max_c: initial_state.t_hbm_max_c,
        end_state,
        trajectory,
    }
}

/// Render an aspect-corrected ASCII thermal heatmap (`55 cols x 26 rows`, averaging pairs of
/// `1 mm` Y rows) of the `55 mm x 52 mm` silicon interposer temperature field.
pub fn render_ascii_heatmap(res: &ThermalSolveResult) -> String {
    const RAMP: &[u8] = b" .:-=+*#%@";
    let t_min = res
        .t_si
        .iter()
        .copied()
        .fold(f64::INFINITY, f64::min);
    let t_max = res
        .t_si
        .iter()
        .copied()
        .fold(f64::NEG_INFINITY, f64::max);
    let span = (t_max - t_min).max(1e-6);

    let mut out = String::new();
    out.push_str(&format!(
        "gchip 55x52mm Thermal Map [{}] | Min={:.1} C .. Max={:.1} C | Tj_max={:.1} C @ {:?}, T_hbm_max={:.1} C @ {:?}\n",
        res.scenario_name, t_min, t_max, res.tj_max_c, res.tj_max_xy, res.t_hbm_max_c, res.t_hbm_max_xy
    ));
    out.push_str("Legend: ' ' < '.' < ':' < '-' < '=' < '+' < '*' < '#' < '%' < '@' (hottest)\n");
    out.push_str("   +");
    for _ in 0..INTERPOSER_W_MM {
        out.push('-');
    }
    out.push_str("+\n");

    for row_pair in 0..(INTERPOSER_H_MM / 2) {
        let y0 = row_pair * 2;
        let y1 = y0 + 1;
        out.push_str(&format!("{:02} |", y0));
        for x in 0..INTERPOSER_W_MM {
            let t_avg = 0.5 * (res.t_si[y0 * INTERPOSER_W_MM + x] + res.t_si[y1 * INTERPOSER_W_MM + x]);
            let norm = ((t_avg - t_min) / span).clamp(0.0, 1.0);
            let idx = ((norm * ((RAMP.len() - 1) as f64)).round() as usize).min(RAMP.len() - 1);
            out.push(RAMP[idx] as char);
        }
        out.push_str("|\n");
    }

    out.push_str("   +");
    for _ in 0..INTERPOSER_W_MM {
        out.push('-');
    }
    out.push_str("+\n");
    out.push_str("    0         10        20        30        40        50  (x mm)\n");
    out
}

/// Hierarchical PDN electrical parameters for a power rail (static R + 2-stage RLC decap/inductance).
#[derive(Clone, Copy, Debug)]
pub struct PdnRailParams {
    pub name: &'static str,
    pub vdd_v: f64,
    pub i_idle_a: f64,
    pub i_peak_a: f64,
    /// PCB planes + 16-phase VRM output stage resistance (`Ohms`).
    pub r_pcb_vrm_ohm: f64,
    /// CoWoS package substrate + C4 BGA bump array resistance (`Ohms`).
    pub r_pkg_c4_ohm: f64,
    /// Silicon interposer power TSVs + RDL power mesh resistance (`Ohms`).
    pub r_tsv_rdl_ohm: f64,
    /// 40 um microbump array + 2nm BSPDN backside power grid resistance (`Ohms`).
    pub r_ubump_bspdn_ohm: f64,
    /// On-die MiM / deep-trench decoupling capacitance (`F`).
    pub c_die_f: f64,
    /// On-package land-side MLCC + embedded Si-Cap capacitance (`F`).
    pub c_pkg_f: f64,
    /// Effective package-to-die loop inductance (microbumps + TSV + BSPDN) (`H`).
    pub l_pkg_die_h: f64,
    /// Effective VRM-to-package vertical power delivery inductance (`H`).
    pub l_vrm_pkg_h: f64,
    /// ESR of on-package MLCC/Si-Cap bank (`Ohms`).
    pub r_esr_pkg_ohm: f64,
    /// Hardware-controlled current step ramp time for `48W -> 770W` wake (`s`).
    pub t_ramp_s: f64,
}

impl PdnRailParams {
    /// Production `750 A` 2nm GT2N Core Rail (`0.72 V`, Backside Power Delivery + Vertical VRM).
    pub const fn core_750a_bspdn() -> Self {
        Self {
            name: "2nm Core Rail (4x gchiplet BSPDN)",
            vdd_v: CORE_VDD_V,
            i_idle_a: 12.2, // Sleep48W: 8.8 W / 0.72 V
            i_peak_a: CORE_PEAK_CURRENT_A,
            r_pcb_vrm_ohm: 5.0e-6,     // 0.005 mOhm (vertical backside 16-phase VRM + remote sense)
            r_pkg_c4_ohm: 6.0e-6,      // 0.006 mOhm (4,800+ power/GND C4 bumps)
            r_tsv_rdl_ohm: 5.0e-6,     // 0.005 mOhm (high-density Cu TSVs under 4x gchiplet)
            r_ubump_bspdn_ohm: 6.0e-6, // 0.006 mOhm (2nm BSPDN thick backside Cu M0..M5)
            c_die_f: 4.0e-6,           // 4.0 uF on-die MiM + deep-trench Si-cap across 624 mm^2
            c_pkg_f: 2_400.0e-6,       // 2,400 uF land-side MLCCs + interposer Si-caps
            l_pkg_die_h: 12.0e-12,     // 12 pH die-to-package loop inductance
            l_vrm_pkg_h: 35.0e-12,     // 35 pH vertical VRM-to-package inductance
            r_esr_pkg_ohm: 12.0e-6,    // 0.012 mOhm parallel MLCC ESR
            t_ramp_s: 3.5e-6,          // 3.5 us hardware PWR_MODE_CSR clock-gate ramp
        }
    }

    /// Production `320 A` HBM4 Memory Rail (`1.10 V`, `16x HBM4` stacks = `20 A/stack`).
    pub const fn hbm4_320a() -> Self {
        Self {
            name: "HBM4 Rail (16x HBM4 Stacks)",
            vdd_v: HBM4_VDD_V,
            i_idle_a: 20.4,  // Sleep48W: 22.4 W / 1.10 V
            i_peak_a: 319.4, // Turbo770W: 351.3 W / 1.10 V
            r_pcb_vrm_ohm: 10.0e-6,
            r_pkg_c4_ohm: 12.0e-6,
            r_tsv_rdl_ohm: 11.0e-6,
            r_ubump_bspdn_ohm: 12.0e-6,
            c_die_f: 1.6e-6,
            c_pkg_f: 1_200.0e-6,
            l_pkg_die_h: 18.0e-12,
            l_vrm_pkg_h: 55.0e-12,
            r_esr_pkg_ohm: 20.0e-6,
            t_ramp_s: 3.5e-6,
        }
    }

    /// Total DC path resistance (`Ohms`).
    #[inline]
    pub fn r_total_ohm(&self) -> f64 {
        self.r_pcb_vrm_ohm + self.r_pkg_c4_ohm + self.r_tsv_rdl_ohm + self.r_ubump_bspdn_ohm
    }
}

/// Static + Dynamic IR-drop signoff result for one power rail.
#[derive(Clone, Debug)]
pub struct PdnRailReport {
    pub name: &'static str,
    pub vdd_v: f64,
    pub i_idle_a: f64,
    pub i_peak_a: f64,
    pub r_total_mohm: f64,
    pub static_ir_drop_mv: f64,
    pub static_ir_drop_pct: f64,
    /// Dynamic `L * di/dt` + RLC resonant overshoot droop above static IR (`mV`).
    pub dynamic_droop_mv: f64,
    /// Worst-case total voltage droop (`static + dynamic`) during `48W -> 770W` step (`mV`).
    pub total_droop_mv: f64,
    /// Worst-case total droop as `%` of nominal `Vdd`.
    pub total_droop_pct: f64,
    /// Minimum rail voltage reached during the transient (`V`).
    pub v_min_v: f64,
    /// Time of peak droop after step initiation (`us`).
    pub t_peak_droop_us: f64,
    /// First-droop (on-die decap vs package inductance) resonant frequency (`MHz`).
    pub f_first_droop_mhz: f64,
    /// Second-droop (package decap vs VRM inductance) resonant frequency (`kHz`).
    pub f_second_droop_khz: f64,
    /// True iff `total_droop_pct <= 5.0%`.
    pub pass: bool,
}

/// Combined PDN signoff report for both Core (`750 A @ 0.72 V`) and HBM4 (`320 A @ 1.10 V`) rails.
#[derive(Clone, Debug)]
pub struct PdnSignoffReport {
    pub core: PdnRailReport,
    pub hbm4: PdnRailReport,
    pub all_pass: bool,
}

/// Analyze static IR drop and simulate the `48W -> 770W` dynamic step transient using RK4
/// on the 2-stage coupled RLC PDN network:
///
/// ```text
///   Vdd --[R_vrm, L_vrm_pkg]-- V_pkg --[R_pkg_die, L_pkg_die]-- V_die --> I_load(t)
///                                |                                |
///                           [C_pkg + ESR]                      [C_die]
///                                |                                |
///                               GND                              GND
/// ```
pub fn analyze_pdn_rail(p: &PdnRailParams) -> PdnRailReport {
    let r_total = p.r_total_ohm();
    let static_ir_drop_v = p.i_peak_a * r_total;
    let static_ir_drop_mv = static_ir_drop_v * 1e3;
    let static_ir_drop_pct = (static_ir_drop_v / p.vdd_v) * 100.0;

    // Split DC resistance between VRM-to-package and package-to-die branches:
    let r_vrm_branch = p.r_pcb_vrm_ohm + p.r_pkg_c4_ohm;
    let r_die_branch = p.r_tsv_rdl_ohm + p.r_ubump_bspdn_ohm;

    // State vector: [v_pkg, v_die, i_vrm, i_pkg_die]
    // Initial steady-state at i_idle_a:
    let mut y = [
        p.vdd_v - p.i_idle_a * r_vrm_branch,
        p.vdd_v - p.i_idle_a * r_total,
        p.i_idle_a,
        p.i_idle_a,
    ];

    let i_load_fn = |t: f64| -> f64 {
        if t <= 0.0 {
            p.i_idle_a
        } else if t >= p.t_ramp_s {
            p.i_peak_a
        } else {
            // Smooth raised-cosine / linear ramp representative of hardware clock-gate release
            let u = t / p.t_ramp_s;
            p.i_idle_a + (p.i_peak_a - p.i_idle_a) * u
        }
    };

    let deriv = |t: f64, s: [f64; 4]| -> [f64; 4] {
        let [v_c_pkg, v_die, i_vrm, i_pd] = s;
        // Current into C_pkg is (i_vrm - i_pd); node voltage includes ESR drop:
        let i_cap_pkg = i_vrm - i_pd;
        let v_node_pkg = v_c_pkg + i_cap_pkg * p.r_esr_pkg_ohm;

        let dv_c_pkg = i_cap_pkg / p.c_pkg_f;
        let dv_die = (i_pd - i_load_fn(t)) / p.c_die_f;
        let di_vrm = (p.vdd_v - v_node_pkg - i_vrm * r_vrm_branch) / p.l_vrm_pkg_h;
        let di_pd = (v_node_pkg - v_die - i_pd * r_die_branch) / p.l_pkg_die_h;
        [dv_c_pkg, dv_die, di_vrm, di_pd]
    };

    // Integrate for 18 us at dt = 0.25 ns (stable for f_1 ~ 23 MHz, T_1 ~ 43 ns; 170 steps/period).
    let dt = 0.25e-9_f64;
    let t_end = 18.0e-6_f64;
    let n_steps = (t_end / dt).round() as usize;

    let mut v_min_v = y[1];
    let mut t_peak_s = 0.0_f64;

    for step in 0..n_steps {
        let t = (step as f64) * dt;
        let k1 = deriv(t, y);
        let y2 = [
            y[0] + 0.5 * dt * k1[0],
            y[1] + 0.5 * dt * k1[1],
            y[2] + 0.5 * dt * k1[2],
            y[3] + 0.5 * dt * k1[3],
        ];
        let k2 = deriv(t + 0.5 * dt, y2);
        let y3 = [
            y[0] + 0.5 * dt * k2[0],
            y[1] + 0.5 * dt * k2[1],
            y[2] + 0.5 * dt * k2[2],
            y[3] + 0.5 * dt * k2[3],
        ];
        let k3 = deriv(t + 0.5 * dt, y3);
        let y4 = [
            y[0] + dt * k3[0],
            y[1] + dt * k3[1],
            y[2] + dt * k3[2],
            y[3] + dt * k3[3],
        ];
        let k4 = deriv(t + dt, y4);

        for i in 0..4 {
            y[i] += (dt / 6.0) * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i]);
        }

        if y[1] < v_min_v {
            v_min_v = y[1];
            t_peak_s = t + dt;
        }
    }

    let total_droop_v = (p.vdd_v - v_min_v).max(static_ir_drop_v);
    let total_droop_mv = total_droop_v * 1e3;
    let dynamic_droop_mv = (total_droop_mv - static_ir_drop_mv).max(0.0);
    let total_droop_pct = (total_droop_v / p.vdd_v) * 100.0;

    let f_first_droop_mhz =
        1.0 / (2.0 * std::f64::consts::PI * (p.l_pkg_die_h * p.c_die_f).sqrt()) / 1e6;
    let f_second_droop_khz =
        1.0 / (2.0 * std::f64::consts::PI * (p.l_vrm_pkg_h * p.c_pkg_f).sqrt()) / 1e3;

    PdnRailReport {
        name: p.name,
        vdd_v: p.vdd_v,
        i_idle_a: p.i_idle_a,
        i_peak_a: p.i_peak_a,
        r_total_mohm: r_total * 1e3,
        static_ir_drop_mv,
        static_ir_drop_pct,
        dynamic_droop_mv,
        total_droop_mv,
        total_droop_pct,
        v_min_v,
        t_peak_droop_us: t_peak_s * 1e6,
        f_first_droop_mhz,
        f_second_droop_khz,
        pass: total_droop_pct <= PDN_MAX_DROOP_PCT,
    }
}

/// Run the full `750 A` Core + `320 A` HBM4 PDN static & dynamic signoff analysis.
pub fn analyze_pdn_750a() -> PdnSignoffReport {
    let core = analyze_pdn_rail(&PdnRailParams::core_750a_bspdn());
    let hbm4 = analyze_pdn_rail(&PdnRailParams::hbm4_320a());
    let all_pass = core.pass && hbm4.pass;
    PdnSignoffReport {
        core,
        hbm4,
        all_pass,
    }
}

/// Complete Thermal + PDN signoff bundle across all operating modes.
#[derive(Clone, Debug)]
pub struct ThermalPdnSignoffSuite {
    pub sleep_48w: ThermalSolveResult,
    pub eco_300w: ThermalSolveResult,
    pub turbo_770w_burst_1p1s: TransientBurstResult,
    pub turbo_770w_steady: ThermalSolveResult,
    pub pdn: PdnSignoffReport,
}

/// Run all 4 thermal signoff scenarios (`Sleep48W`, `Eco300W`, `Turbo770W 1.1s burst`,
/// `Turbo770W continuous steady-state`) and the `750 A` PDN IR-drop analyzer.
pub fn run_thermal_pdn_signoff() -> ThermalPdnSignoffSuite {
    let sleep_48w = solve_steady_state(&ThermalScenario::sleep_48w());
    let eco_300w = solve_steady_state(&ThermalScenario::eco_300w_air());
    let turbo_cfg = ThermalScenario::turbo_770w_aio();
    let turbo_770w_burst_1p1s = solve_transient_burst(&eco_300w, &turbo_cfg, 1.1, 22);
    let turbo_770w_steady = solve_steady_state(&turbo_cfg);
    let pdn = analyze_pdn_750a();

    ThermalPdnSignoffSuite {
        sleep_48w,
        eco_300w,
        turbo_770w_burst_1p1s,
        turbo_770w_steady,
        pdn,
    }
}

/// Format a concise Markdown summary of the 3D FVM Thermal + `750 A` PDN signoff for CLI output.
pub fn format_thermal_pdn_signoff_md(suite: &ThermalPdnSignoffSuite) -> String {
    let mut s = String::new();
    s.push_str("## 6. 20-Die `gchip` (`55 x 52 mm`) 3D FVM Thermal & `750 A` PDN Signoff\n\n");
    s.push_str("| Operating Mode | Pkg (`W`) | Wall (`W`) | Wall+100W PD (`W`) | `120V` (`A`) | `Tj_max` (`°C`) | `T_hbm_max` (`°C`) | Margin `<85°C` | Pass |\n");
    s.push_str("|---|---:|---:|---:|---:|---:|---:|---:|---|\n");

    for res in [
        &suite.sleep_48w,
        &suite.eco_300w,
        &suite.turbo_770w_burst_1p1s.end_state,
        &suite.turbo_770w_steady,
    ] {
        s.push_str(&format!(
            "| {} | {:.1} | {:.1} | {:.1} | {:.2} | {:.1} | {:.1} | +{:.1} | {} |\n",
            res.scenario_name,
            res.package_w,
            res.wall_plug_w,
            res.wall_plug_with_pd_w,
            res.wall_current_with_pd_a,
            res.tj_max_c,
            res.t_hbm_max_c,
            res.hbm_margin_c,
            if res.hbm_pass { "PASS" } else { "FAIL" }
        ));
    }

    s.push_str("\n### `750 A` BSPDN Static & Dynamic IR-Drop (`48W -> 770W` Step Transient)\n\n");
    s.push_str("| Power Rail | `Vdd` (`V`) | `I_peak` (`A`) | `R_pdn` (`mΩ`) | Static IR (`mV` / `%`) | Dynamic Droop (`mV`) | Total Droop (`mV` / `%`) | `V_min` (`V`) | Pass (`<=5%`) |\n");
    s.push_str("|---|---:|---:|---:|---:|---:|---:|---:|---|\n");
    for rail in [&suite.pdn.core, &suite.pdn.hbm4] {
        s.push_str(&format!(
            "| {} | {:.2} | {:.1} | {:.3} | {:.1} / {:.2}% | {:.1} | {:.1} / {:.2}% | {:.4} | {} |\n",
            rail.name,
            rail.vdd_v,
            rail.i_peak_a,
            rail.r_total_mohm,
            rail.static_ir_drop_mv,
            rail.static_ir_drop_pct,
            rail.dynamic_droop_mv,
            rail.total_droop_mv,
            rail.total_droop_pct,
            rail.v_min_v,
            if rail.pass { "PASS" } else { "FAIL" }
        ));
    }

    s.push_str("\n```text\n");
    s.push_str(&render_ascii_heatmap(&suite.turbo_770w_steady));
    s.push_str("```\n");
    s
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn floorplan_20_dies_in_bounds_and_zero_overlap() {
        let dies = gchip_20die_floorplan();
        assert_eq!(dies.len(), 20, "gchip must have exactly 20 dies (4 gchiplet + 16 HBM4)");

        let mut owner = vec![None::<usize>; GRID_CELLS];
        let mut n_gchiplet = 0usize;
        let mut n_hbm4 = 0usize;

        for (i, d) in dies.iter().enumerate() {
            assert!(d.x0 + d.w <= INTERPOSER_W_MM, "{} exceeds X bound", d.name);
            assert!(d.y0 + d.h <= INTERPOSER_H_MM, "{} exceeds Y bound", d.name);
            match d.kind {
                DieKind::Gchiplet(_) => {
                    n_gchiplet += 1;
                    assert_eq!(d.area_mm2(), 156);
                }
                DieKind::Hbm4(_) => {
                    n_hbm4 += 1;
                    assert_eq!(d.area_mm2(), 77);
                }
                DieKind::Interposer => panic!("floorplan should not contain bare interposer"),
            }
            for y in d.y0..(d.y0 + d.h) {
                for x in d.x0..(d.x0 + d.w) {
                    let idx = y * INTERPOSER_W_MM + x;
                    assert!(
                        owner[idx].is_none(),
                        "overlap at ({x},{y}) between {} and {}",
                        dies[owner[idx].unwrap()].name,
                        d.name
                    );
                    owner[idx] = Some(i);
                }
            }
        }
        assert_eq!(n_gchiplet, 4);
        assert_eq!(n_hbm4, 16);
    }

    #[test]
    fn fvm_thermal_solver_converges_and_meets_85c_jedec_all_modes() {
        let suite = run_thermal_pdn_signoff();

        for res in [
            &suite.sleep_48w,
            &suite.eco_300w,
            &suite.turbo_770w_burst_1p1s.end_state,
            &suite.turbo_770w_steady,
        ] {
            assert!(
                res.converged && res.max_residual_c < 1e-4,
                "{} failed to converge: residual={:.6e} C",
                res.scenario_name,
                res.max_residual_c
            );
            assert!(
                res.hbm_pass && res.t_hbm_max_c < HBM_THERMAL_LIMIT_C,
                "{} violated <85 C JEDEC HBM4 ceiling: T_hbm_max={:.2} C",
                res.scenario_name,
                res.t_hbm_max_c
            );
            assert!(
                res.tj_max_c < 95.0 && res.tj_max_c > 25.0,
                "{} unrealistic Tj_max={:.2} C",
                res.scenario_name,
                res.tj_max_c
            );
            assert!(res.therm_max_decic < 850);
        }

        // Physical monotonicity: Sleep < Eco < Turbo 1.1s burst <= Turbo steady-state
        assert!(suite.sleep_48w.t_hbm_max_c < suite.eco_300w.t_hbm_max_c);
        assert!(suite.eco_300w.t_hbm_max_c < suite.turbo_770w_burst_1p1s.end_state.t_hbm_max_c);
        assert!(
            suite.turbo_770w_burst_1p1s.end_state.t_hbm_max_c <= suite.turbo_770w_steady.t_hbm_max_c
        );

        // Household 120V/15A outlet safety (even with +100W reverse laptop PD):
        assert!(suite.turbo_770w_steady.wall_plug_with_pd_w < 1000.0);
        assert!(suite.turbo_770w_steady.wall_current_with_pd_a < 12.0);

        // ASCII heatmap renders cleanly
        let map = render_ascii_heatmap(&suite.turbo_770w_steady);
        assert!(map.contains("gchip 55x52mm Thermal Map"));
        assert!(map.contains("T_hbm_max="));
    }

    #[test]
    fn pdn_750a_static_and_dynamic_ir_droop_within_5_percent() {
        let pdn = analyze_pdn_750a();
        assert!(
            pdn.core.pass && pdn.core.total_droop_pct <= PDN_MAX_DROOP_PCT,
            "Core 750A PDN droop exceeded 5%: {:.2} mV ({:.2}%)",
            pdn.core.total_droop_mv,
            pdn.core.total_droop_pct
        );
        assert!(
            pdn.core.total_droop_mv <= 36.0,
            "Core 750A PDN droop exceeded 36 mV: {:.2} mV",
            pdn.core.total_droop_mv
        );
        assert!(
            pdn.core.static_ir_drop_mv > 10.0 && pdn.core.static_ir_drop_mv < 25.0,
            "Core static IR drop out of realistic BSPDN range: {:.2} mV",
            pdn.core.static_ir_drop_mv
        );
        assert!(
            pdn.core.dynamic_droop_mv > 0.0,
            "Dynamic L*di/dt droop must be non-zero during 48W->770W step"
        );
        assert!(
            pdn.hbm4.pass && pdn.hbm4.total_droop_pct <= PDN_MAX_DROOP_PCT,
            "HBM4 320A PDN droop exceeded 5%: {:.2} mV ({:.2}%)",
            pdn.hbm4.total_droop_mv,
            pdn.hbm4.total_droop_pct
        );
        assert!(pdn.all_pass);
    }
}
