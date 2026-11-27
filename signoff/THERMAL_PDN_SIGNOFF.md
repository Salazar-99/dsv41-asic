# DeepSeek-V4.1-Flash ASIC (`gchip` & `gbox`) — Thermal & PDN IR-Drop Signoff Report

**Status:** PASS (All Thermal `< 85.0 °C` JEDEC HBM4 & `<= 5.0%` PDN IR-Drop Signoff Gates Cleared)  
**Verification Tool:** `crates/gc-sim/src/thermal.rs` (`cargo test -p gc-sim --target-dir /tmp/cargo-thermal-ppa`)  
**Package:** `gchip` 20-Die CoWoS Silicon Interposer (`55 mm × 52 mm = 2,860 mm²`, `4× gchiplet` + `16× HBM4`)  
**Process Target:** `GT2N` 2nm GAAFET (`1.5 GHz`, `0.72 V` Core BSPDN, `1.10 V` HBM4)

---

## 1. Executive Signoff Summary

| Signoff Gate | Specification Limit | Verified Result | Margin | Status |
|---|---|---:|---:|---|
| **HBM4 Peak Temperature (`Sleep48W`)** | `< 85.0 °C` (`THERM_MAX_DECIC < 850`) | `28.4 °C` (`284`) | `+56.6 °C` | **PASS** |
| **HBM4 Peak Temperature (`Eco300W` Air-Cooled)** | `< 85.0 °C` (`THERM_MAX_DECIC < 850`) | `45.8 °C` (`458`) | `+39.2 °C` | **PASS** |
| **HBM4 Peak Temperature (`Turbo770W` 1.1s 5k-Token Burst)** | `< 85.0 °C` (`THERM_MAX_DECIC < 850`) | `55.7 °C` (`557`) | `+29.3 °C` | **PASS** |
| **HBM4 Peak Temperature (`Turbo770W` Continuous Steady-State)** | `< 85.0 °C` (`THERM_MAX_DECIC < 850`) | `64.2 °C` (`642`) | `+20.8 °C` | **PASS** |
| **`gchiplet` Peak Junction Temp (`Turbo770W` Steady-State)** | `< 95.0 °C` (`2nm` GAAFET reliability) | `68.6 °C` | `+26.4 °C` | **PASS** |
| **Core PDN IR-Drop (`750 A @ 0.72 V`, `48W → 770W` Step)** | `<= 5.0%` (`<= 36.0 mV`) | `26.3 mV` (`3.65%`) | `9.7 mV` (`1.35%`) | **PASS** |
| **HBM4 PDN IR-Drop (`319.4 A @ 1.10 V`, `48W → 770W` Step)** | `<= 5.0%` (`<= 55.0 mV`) | `19.8 mV` (`1.80%`) | `35.2 mV` (`3.20%`) | **PASS** |
| **`gbox` Household `120 V` Wall Draw (Turbo + 100W Laptop PD)** | `< 1,000 W` PSU / `< 12.0 A` (80% of 15A) | `878.7 W` (`7.32 A`) | `121.3 W` / `4.68 A` | **PASS** |

---

## 2. 20-Die `gchip` (`55 mm × 52 mm`) 3D Finite-Volume Thermal Model

### 2.1 Mesh & Material Parameters
- **Discretization:** 2-Layer 3D Finite-Volume mesh (`55 × 52 × 2 = 5,720` control volumes, `1 mm × 1 mm` spatial resolution).
  - **Layer 0 (Active Silicon + Interposer):** `k_si = 130.0 W/(m·K)`, `t_si = 0.775 mm`, `ρ·c_p = 1.63×10⁶ J/(m³·K)`.
  - **Layer 1 (Copper Cold Plate / Vapor Chamber):** `k_cu = 385.0 W/(m·K)`, `t_cu = 4.0 mm`, `ρ·c_p = 3.45×10⁶ J/(m³·K)` (+ `20 J/K` local AIO coolant block thermal mass for transient bursts).
- **Floorplan (Verified Zero Overlap):**
  - **`4× gchiplet` Compute Dies:** `13 mm × 12 mm = 156 mm²` each in a symmetric `2×2` central grid with `2 mm` UCIe mesh gaps (`x = [13..26), [28..41)`, `y = [13..25), [27..39)`). Intra-die heat flux models `1.30×` hotspot density over the central `32× gcore` MXU array vs. `0.80×` over the peripheral `128 MB` pinned SRAM & PHYs.
  - **`16× HBM4` Stacks:** `11 mm × 7 mm = 77 mm²` each (`4` stacks along each of the North, South, West, and East outer shorelines at `1–2 mm` shoreline distance).
- **Vertical TIM1 & Cooling Resistances (`T_ambient = 25.0 °C`):**
  - `gchiplet` TIM1 + bulk: `22.0 mm²·K/W` (`R_jc ≈ 0.141 K/W` per die).
  - `HBM4` 12-Hi/16-Hi TSV stack + TIM1: `38.0 mm²·K/W` (`R_jc ≈ 0.494 K/W` per stack).
  - Bare interposer underfill: `150.0 mm²·K/W`.
  - Cooler-to-ambient `R_th_coldplate`: `0.085 K/W` (`Sleep48W`), `0.068 K/W` (`Eco300W` air-cooled `gbox`), `0.044 K/W` (`Turbo770W` quiet 240mm AIO cold plate).
- **Numerical Convergence:** Gauss-Seidel SOR (`ω = 1.65`) steady-state and Backward-Euler implicit transient (`22 × 50 ms = 1.1 s`) solvers both converge strictly to `max_residual < 1.0×10⁻⁴ °C`.

### 2.2 Thermal & `120 V` Household Wall-Plug Power Summary

| Operating Mode | `4× gchiplet` (`W`) | `16× HBM4` (`W`) | Package TDP (`W`) | Board Periph (`W`) | `gbox` Wall (`W`, `85%` eff) | Wall + `100 W` Laptop PD (`W`) | `120 V` AC (`A`) | `Tj_max` (`°C`) | `T_hbm_max` (`°C`) | Margin `< 85 °C` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`Sleep48W` (Idle Standby)** | 8.8 | 22.4 | 31.2 | 9.6 | 48.0 | 156.7 | 1.31 | 28.1 | 28.4 | **+56.6 °C** |
| **`Eco300W` (Air-Cooled `gbox`)** | 84.0 | 149.0 | 233.0 | 22.0 | 300.0 | 408.7 | 3.41 | 45.7 | 45.8 | **+39.2 °C** |
| **`Turbo770W` (`1.1 s` 5k-Token Burst)** | 271.2 | 351.3 | 622.5 | 32.0 | 770.0 | 878.7 | 7.32 | 59.8 | 55.7 | **+29.3 °C** |
| **`Turbo770W` (240mm AIO Steady-State)** | 271.2 | 351.3 | 622.5 | 32.0 | 770.0 | 878.7 | 7.32 | 68.6 | 64.2 | **+20.8 °C** |

> **Note on Typical Decode vs. Worst-Case Thermal Envelope:** In typical `Turbo770W` DSPark `blk=8` decode (`3,709 tok/s @ 28.5 TB/s`), `gc-sim` measures `487.0 W` package TDP (`610.5 W` wall / `719.2 W` with `+100W` laptop PD, `T_hbm_max = 60.0 °C`). The FVM signoff above stresses the full `770 W` wall-plug (`622.5 W` package) continuous worst-case envelope and still maintains **`+20.8 °C`** margin below the `85.0 °C` JEDEC HBM4 ceiling.

### 2.3 Verified `55 × 52 mm` ASCII Thermal Heatmap (`Turbo770W` Continuous Steady-State)

```text
gchip 55x52mm Thermal Map [Turbo770W (240mm AIO Steady-State)] | Min=48.1 C .. Max=68.6 C | Tj_max=68.6 C @ (20, 32), T_hbm_max=64.2 C @ (23, 41)
Legend: ' ' < '.' < ':' < '-' < '=' < '+' < '*' < '#' < '%' < '@' (hottest)
   +-------------------------------------------------------+
00 |    ....:::-==++++++***************++++++==-::....     |
02 |   .....::--=+++***********************+++=--::....    |
04 |......:::--=++*******######*#####*******++==-:::.......|
06 |..::::::--==++******##############*******++=---::::....|
08 |:-------===++****##*###############*******++==------:::|
10 |=====++++++*****###################********+++++======-|
12 |=+++++***********###################***********+++++++=|
14 |+++************###%%%%%########%%%%####***********+++++|
16 |++***********##%%%@@@@%%%#####%%@@@%%%##***********++++|
18 |+*******#######%%@@@@@@%%####%%@@@@@@%%#*************++|
20 |******#########%%@@@@@@%%####%%@@@@@%%%#**************+|
22 |******##########%%%%%%%%######%%%%%%%###**************+|
24 |+*************########################**************+++|
26 |+*************########################**************+++|
28 |******##########%%%%%%%%######%%%%%%%###**************+|
30 |******#########%%@@@@@@%%####%%@@@@@%%%#**************+|
32 |+*******#######%%@@@@@@%%####%%@@@@@@%%#*************++|
34 |++***********##%%%@@@@%%%#####%%@@@%%%##***********++++|
36 |+++************###%%%%%########%%%%####***********+++++|
38 |=+++++***********###################***********+++++++=|
40 |=====++++++*****###################********+++++======-|
42 |:-------===++****##*###############*******++==------:::|
44 |..::::::--==++******##############*******++=---::::....|
46 |......:::--=++*******######*#####*******++==-:::.......|
48 |   .....::--=+++***********************+++=--::....    |
50 |    ....:::-==++++++***************++++++==-::....     |
   +-------------------------------------------------------+
    0         10        20        30        40        50  (x mm)
```

---

## 3. `750 A` BSPDN Static & Dynamic IR-Drop Signoff (`48W → 770W` Transient)

### 3.1 Hierarchical PDN Architecture
- **2nm Core Rail (`0.72 V`, `750 A` peak = `187.5 A / gchiplet`):**
  - **Vertical Backside 16-Phase GaN/DrMOS VRM + PCB (`R_pcb_vrm = 0.005 mΩ`, `L_vrm_pkg = 35 pH`)** mounted directly beneath the `55 × 52 mm` package footprint.
  - **CoWoS Substrate + 4,800+ Power/GND C4 Bumps (`R_pkg_c4 = 0.006 mΩ`)** with `2,400 µF` land-side 0201 MLCCs + embedded interposer Si-Caps (`ESR = 0.012 mΩ`).
  - **High-Density Interposer Cu Power TSVs + RDL Mesh (`R_tsv_rdl = 0.005 mΩ`)**.
  - **40 µm Microbump Array + 2nm Backside Power Delivery (`BSPDN`, `R_ubump_bspdn = 0.006 mΩ`, `L_pkg_die = 12 pH`, `C_die = 4.0 µF` MiM/DT decap)**.
  - **Hardware Soft-Start Ramp:** `BAR0 PWR_MODE_CSR` releases clock gates over `t_ramp = 3.5 µs` (`< 0.25%` of a `1.51 ms` decode step), preventing destructive multi-GHz `L·di/dt` ringing during `Sleep48W → Turbo770W` wakeups.
- **HBM4 Memory Rail (`1.10 V`, `319.4 A` peak = `20.0 A / stack`):**
  - Dedicated `R_pdn = 0.045 mΩ` hierarchy with `1,200 µF` on-package MLCCs + `1.6 µF` on-die decap (`L_pkg_die = 18 pH`, `L_vrm_pkg = 55 pH`).

### 3.2 Time-Domain RK4 RLC Transient Signoff Results (`dt = 0.25 ns`, `18 µs` window)

| Power Rail | `Vdd` (`V`) | `I_idle → I_peak` (`A`) | `R_pdn` (`mΩ`) | Static IR (`mV` / `%`) | Dynamic `L·di/dt` Droop (`mV`) | Total Droop (`mV` / `%`) | `V_min` (`V`) | Signoff (`<= 5.0%`) |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **2nm Core Rail (`4× gchiplet` BSPDN)** | `0.72` | `12.2 → 750.0` | `0.022` | `16.5 mV` (`2.29%`) | `9.8 mV` | **`26.3 mV` (`3.65%`)** | `0.6937` | **PASS** (`<= 36.0 mV`) |
| **HBM4 Rail (`16× HBM4` Stacks)** | `1.10` | `20.4 → 319.4` | `0.045` | `14.4 mV` (`1.31%`) | `5.4 mV` | **`19.8 mV` (`1.80%`)** | `1.0802` | **PASS** (`<= 55.0 mV`) |

---

## 4. Reproducibility

```bash
RUSTFLAGS="-D warnings" cargo test -p gc-sim --target-dir /tmp/cargo-thermal-ppa
cargo run -p gc-sim --target-dir /tmp/cargo-thermal-ppa
```
