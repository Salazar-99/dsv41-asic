# DeepSeek-V4.1-Flash ASIC (`gchip` & `gbox`) — Final Signoff Report

**Repository:** `/Users/gerardosalazar/src/dsv41-asic`  
**Hierarchy:** `gcore` (`×32`/die) → `gchiplet` (`×4`/package) → `gchip` (`20-die CoWoS` = `4× gchiplet` + `16× HBM4`) → `gbox` (`USB4 Desktop Appliance`)  
**Overall Signoff Status:** **PASS** *(All 7 Verification & Physical Signoff Rungs Passed)*

---

## 1. End-to-End Verification Matrix

| Rung | Subsystem / Suite | Command / Artifact | Result |
|---|---|---|---|
| **1. Architecture & HBM Sim** | `gc-sim` (`TP=4` Roofline, HBM4/HBM3e bank-group, SRAM pinning, 3D thermal, 750A PDN) | `cargo test -p gc-sim` | **11/11 PASS** (`0` warnings) |
| **2. Golden CPU Reference** | `gc-golden` (Leaf ops, `gchip-tiny` E2E, 45 `.hex` vectors, `DPI-C` C-ABI) | `cargo test -p gc-golden` | **9/9 PASS** (`0` warnings) |
| **3. `gbox` USB4 Host Driver** | `gc-gbox-host` (`BAR0` MMIO, `REQ`/`TOK` rings, NVMe boot, MSI-X, `DPI-C`) | `cargo test -p gc-gbox-host` | **10/10 PASS** (`0` warnings) |
| **4. Shared Wire Contracts** | `gc-types` + `gc_pkg.sv` bit-width smoke check | `cargo test -p gc-types` + `dv/pkg_smoke_tb.sv` | **PASS** (`0x6763_0100`, exact 512b/256b) |
| **5a. `gc_mxu` RTL** | Tri-mode (`MXFP4`/`FP8`/`BF16`) Block-32 Tensor Core + `gc_quant_fp8_b32` | `dv/mxu/tb_gc_mxu.sv` | **PASS** (`cos_sim = 1.000000`) |
| **5b. `gc_attn_kv` RTL** | MLA, ReLU Sparse Indexer + Top-K, `kv_fp4` (`G32`/`G16`), `attn_sink` Softmax | `dv/attn/tb_gc_attn_kv.sv` | **20/20 PASS** (`0-ULP` unpack) |
| **5c. `gc_hc_sfu` RTL** | Ping-Pong 4-Stream Highway SRAM, 4-iter Sinkhorn, RMSNorm/SwiGLU/GELU/RoPE | `dv/hc_sfu/tb_gc_hc_sfu.sv` | **PASS** (`cos_sim >= 0.999999`) |
| **5d. `gc_mem_route` RTL** | Modality-aware `bias`/`bias_vl` Router, 64-bit Engram AGU, `3×3` Unfold, HBM throttle | `dv/mem_route/tb_gc_mem_route.sv` | **115/115 PASS** |
| **5e. `gc_gbox_host_if` RTL** | `gchiplet 0` AXI4-Lite `BAR0`, `REQ`/`TOK` DMA rings, MSI-X, `85 °C` auto-Eco | `dv/host/tb_gc_gbox_host_if.sv` | **155/155 PASS** |
| **5f. `gc_gchiplet_top` RTL** | `gc_gcore`, `gc_ucie_mesh_ep`, Hardwired 4-Phase `gc_layer_fsm` (standalone) | `dv/chiplet/tb_gc_gchiplet_top.sv` | **8/8 PASS** |
| **6. Integrated 4-Die `gchip`** | `gc_gchip_top.sv` (`-DGC_INTEGRATED_SUBSYSTEMS`, all 7 RTL dirs + `gc-golden` `.hex`) | `dv/package/tb_gc_gchip_top.sv` | **15/15 PASS** (`0` errors) |
| **7a. 2nm & 7nm Tile GDSII** | `GT2N 2nm` (`667 ps`) & `ASAP7 7nm` (`1000 ps`) synthesis, STA, 16 `.gds` files | [TILE_PPA_SIGNOFF.md](tiles/TILE_PPA_SIGNOFF.md) | **16/16 TIMING CLOSED** (`TNS = 0 ps`) |
| **7b. 20-Die CoWoS Interposer** | `55 × 52 mm` `3Dblox` RDL routing, KLayout DRC/SI, `gc_gchip_interposer.gds` | [INTERPOSER_SIGNOFF.md](package/INTERPOSER_SIGNOFF.md) | **PASS** (`0` DRC violations) |
| **7c. 3D Thermal & 750A PDN** | `55 × 52 mm` 2-layer FVM thermal (`< 85 °C` HBM4) + 750A RK4 IR-drop (`<= 5%`) | [THERMAL_PDN_SIGNOFF.md](THERMAL_PDN_SIGNOFF.md) | **PASS** (`64.2 °C` max HBM4, `3.65%` droop) |

---

## 2. Physical PPA Signoff (`GT2N 2nm` vs. `ASAP7 7nm`)

* **`gc_gcore` Compute Tile** (`gc_mxu` + `gc_attn_kv` + `gc_hc_sfu` + `2 MB` `sram_gcore_buf`):
  * **`GT2N 2nm` (`1.5 GHz` target):** `1,211,988 GE` · `0.6991 mm²` · WNS **`+185.31 ps`** (`Fmax = 2.08 GHz`) · `0.306 W`
  * **`ASAP7 7nm` (`1.0 GHz` target):** `1,192,642 GE` · `1.3644 mm²` · WNS **`+234.44 ps`** (`Fmax = 1.31 GHz`) · `0.437 W`
* **Full `gchiplet` Production Roll-Up (`32× gcore` + `128 MB` FakeRAM + `4× HBM4` / `2× UCIe` / `USB4` PHYs):**
  * **`GT2N 2nm`:** **`143.89 mm²`** (`12.00 mm sq` — fits cleanly inside the `12.25 × 12.25 mm` CoWoS interposer slot) · `65.70 W/die` (`262.8 W` across 4 `gchiplet`s).
  * **`ASAP7 7nm`:** **`269.74 mm²`** (`16.42 mm sq`) · `100.38 W/die` (`401.5 W` across 4 `gchiplet`s).
* **Binary GDSII v600 Artifacts (all `parse_gds`-verified):**
  * 16 leaf & `gc_gcore` macro layouts in `signoff/tiles/*.gds` (`gc_gcore_gt2n_2nm.gds`, `gc_gcore_asap7_7nm.gds`, etc.).
  * 20-die CoWoS Silicon Interposer layout in `signoff/package/gc_gchip_interposer.gds` (`357,948 B`, `80,318` flattened polygons, `34,848` routed RDL traces, `69,664` `40 µm`-pitch microbumps, `17.04 ps` HBM4 & `30.39 ps` UCIe max RC flight time, `0` DRC violations).

---

## 3. System Performance, Power & Thermal Signoff (`gchip` Inside `gbox`)

* **Cycle-Accurate Decode (`gchip-full`, `16× HBM4`, `blk=8` DSPark, `5.6` accepted tok/step, realistic bank-conflict & `tRFC` stalls):**
  * **`Turbo770W` (`28.5 TB/s` sustained):** `1.51 ms/step` (**`3,709 tok/s`** — `2.13×` `4×GB300`, `1.80×` `8×B300`); 1M-token prefill TTFT `8.45 s`; Vision `1.76 ms`.
  * **`Eco300W` (`10.9 TB/s` air-cooled):** `3.95 ms/step` (`1,417 tok/s`), `300 W` wall (`409 W` / `3.4 A` w/ `+100 W` laptop PD).
  * **`Sleep48W` (idle):** `48 W` wall (`157 W` / `1.3 A` w/ `+100 W` laptop PD).
* **Thermal & Power Integrity (`25 °C` ambient):**
  * **Turbo `1.1 s` 5k-token burst (240mm AIO):** `Tj_max = 59.8 °C`, `T_hbm_max = 55.7 °C` (`+29.3 °C` below `85 °C` JEDEC limit).
  * **Turbo continuous steady-state:** `Tj_max = 68.6 °C`, `T_hbm_max = 64.2 °C` (`+20.8 °C` margin).
  * **750 A PDN Step Transient (`48 W → 770 W`):** `2nm` Core `0.72 V` BSPDN droop = **`26.3 mV` (`3.65% <= 5%`)**; `HBM4` `1.10 V` droop = **`19.8 mV` (`1.80% <= 5%`)**.
