# Real Gate-Level Synthesis & OpenSTA Timing Closure Report (`gchip`)

> [!IMPORTANT]
> **GT2N 2nm Timing Closed: 15 / 15 Modules PASS at `1.5 GHz` (`667 ps`)!**
> Every one of the 15 `gchip` SystemVerilog RTL modules now closes **real gate-level synthesis and Static Timing Analysis** (`Setup WNS >= 0 ps`, `Hold WNS >= 0 ps`, zero timeouts) at **`1.5 GHz` (`667 ps`) on GT2N 2nm GAAFET** using **Yosys 0.71 (`read_slang`) + OpenROAD 26Q4 Resizer + OpenSTA 3.2.0** inside `gchip-asic-dev`, up from `0 / 15` passing (`0.21 GHz` min $F_{\max}$ / 8 timeouts) in the unpipelined baseline.
>
> On **ASAP7 7nm FinFET**, **8 / 15 modules PASS at `1.0 GHz` (`1000 ps`)** and **all 15 / 15 close cleanly at `0.843 GHz`** (zero timeouts, zero hold violations), matching the physical ~1.77× gate-delay scaling between 2nm GAAFET and 7nm FinFET.

---

## 1. Real EDA Toolchain & PDK Signoff Setup

- **Reproducible Driver:** [run_real_sta.py](file:///Users/gerardosalazar/src/dsv41-asic/flow/scripts/run_real_sta.py)
- **Container Image:** `gchip-asic-dev` built from [.devcontainer/Dockerfile](file:///Users/gerardosalazar/src/dsv41-asic/.devcontainer/Dockerfile) (`hpretl/iic-osic-tools:latest`)
- **Synthesis Frontend & Mapper:** `Yosys 0.71` + `yosys-slang` (`read_slang --single-unit -D SYNTHESIS`, `synth -flatten`, `dfflibmap`, `abc -D <period> -script +...;buffer,-N,16;upsize,{D};dnsize,{D}`)
- **Buffer Insertion, Gate Sizing & STA:** `OpenROAD 26Q4-2518` (`repair_design`, `repair_timing -setup -max_passes 6`, `repair_timing -hold -max_buffer_percent 100`) + embedded `OpenSTA 3.2.0`
- **SRAM Macro Modeling:** 262 Kb `gc_sram_1rw_16k_16b` blackbox macro (`rtl/include/gc_sram_1rw_macro.sv`) with generated Liberty/LEF timing stub (`clk->Q = 220 ps`, `setup = 80 ps`, `hold = 40 ps`)
- **PDKs & Constraints:**
  1. **GT2N 2nm GAAFET Nanosheet + BSPDN** (Multi-Vt: `SVT` DFFs + `LVT` combinational, `0.7 V`, `25 °C`, `time_unit: 1 ps`):
     - Clock target: **`1.5 GHz` (`667 ps`)**, clock uncertainty `25 ps`, I/O delay `80 ps`, max transition `80 ps`
  2. **ASAP7 7nm FinFET** (Multi-Vt: `RVT` + `LVT`, `0.7 V`, `25 °C`, `time_unit: 1 ps`):
     - Clock target: **`1.0 GHz` (`1000 ps`)**, clock uncertainty `35 ps`, I/O delay `100 ps`, max transition `120 ps`

---

## 2. Measured Real OpenSTA Results — GT2N 2nm (`1.5 GHz` / `667 ps`)

**Result: `15 / 15 PASS` — Chip-Wide $F_{\max} = \mathbf{1.500\text{ GHz}}$ (zero setup/hold violations, zero timeouts)**

| Module | Baseline Status / $F_{\max}$ | Final Status | Area ($\mu\text{m}^2$) | Setup WNS (ps) | Hold WNS (ps) | Final $F_{\max}$ (GHz) | Key Microarchitectural Closure Technique |
| :--- | :--- | :---: | ---: | ---: | ---: | ---: | :--- |
| `gc_highway_sram` | `SYNTH_TIMEOUT` | **PASS** | 3,703.42 | `+287.59` | `+40.00` | **2.636** | Shift address + `SYNTHESIS` blackbox `gc_sram_1rw_16k_16b` SRAM macro |
| `gc_gbox_host_if` | `VIOLATED` (1.299 GHz) | **PASS** | 433.96 | `+269.74` | `+0.06` | **2.517** | Pre-registered DMA addrs, `base_hi + 1` carry-select, split 32b `perf_cycle_q` |
| `gc_quant_fp8_b32` | `VIOLATED` (0.853 GHz) | **PASS** | 583.35 | `+149.68` | `+0.15` | **1.933** | 2-stage split 32→8 and 8→1 max-abs reduction tree + registered FP8 quant |
| `gc_sparse_indexer_topk` | `VIOLATED` (0.640 GHz) | **PASS** | 227.27 | `+97.25` | `+0.12` | **1.755** | Shared 3-stage `gc_fp32_mul_pipe` + 3-cycle control delay |
| `gc_layer_fsm` | `VIOLATED` (0.936 GHz) | **PASS** | 472.94 | `+93.65` | `+0.13` | **1.744** | Registered `rem_tokens_r`, parallel 8-slot prefix-AND, carry-select 8b+32b counters |
| `gc_engram_hash_agu` | `STA_TIMEOUT` | **PASS** | 8,149.25 | `+87.00` | `+0.00` | **1.724** | 16×16 partial-product hash, 32b-split adders, 2-stage 32b+33b restoring mod (`II=1`) |
| `gc_vision_unfold_throttle` | `SYNTH_TIMEOUT` | **PASS** | 208.66 | `+71.23` | `+0.00` | **1.679** | 6-stage pipeline with constant `/3`, `/9`, 64-entry reciprocal ROM (zero dividers) |
| `gc_mxu_dot32` | `SYNTH_TIMEOUT` | **PASS** | 4,931.12 | `+31.14` | `+0.06` | **1.573** | 2-stage `gc_bf16_mul_fp32_pipe`, 5×3 `gc_fp32_add_en_pipe` tree, free-running + 32-entry credit FIFO |
| `gc_ucie_mesh_ep` | `VIOLATED` (0.519 GHz) | **PASS** | 910.82 | `+16.32` | `+0.06` | **1.537** | 8 shared 2-stage `gc_bf16_add_pipe` lanes + `c_red_busy_r` handshake |
| `gc_vector_sfu` | `SYNTH_TIMEOUT` | **PASS** | 549.05 | `+14.57` | `+0.12` | **1.533** | Micro-sequenced FSM sharing `gc_fp32_add_pipe`, `gc_fp32_mul_pipe`, 3-stage sin/cos & exp2 LUTs, 1b/cyc div/sqrt |
| `gc_gcore` | `VIOLATED` (0.397 GHz) | **PASS** | 1,275.72 | `+13.97` | `+0.04` | **1.531** | Zero-divider power-of-2 shard mask for standalone LM logit hash |
| `gc_kv_fp4_codec` | `VIOLATED` (0.210 GHz) | **PASS** | 824.28 | `+8.15` | `+0.14` | **1.518** | 3-stage pack (32→8 tree, 8→1 + E8M0/E4M3 scale, 32-lane E2M1 quant) |
| `gc_online_softmax_sink` | `SYNTH_TIMEOUT` | **PASS** | 536.94 | `+2.92` | `+0.04` | **1.506** | Multi-cycle FSM sharing 2× `gc_fp32_add_pipe`, 2× `gc_fp32_mul_pipe`, 2-stage exp2 LUT, 1b/cyc FP32 div |
| `gc_moe_vl_router` | `SYNTH_TIMEOUT` | **PASS** | 686.31 | `+0.36` | `+0.08` | **1.500** | Shared `gc_fp32_add_pipe`, balanced 16→1 argmax tree, 26-cycle 1b/cyc FP32 divider |
| `gc_sinkhorn_mix` | `SYNTH_TIMEOUT` | **PASS** | 879.13 | `+0.13` | `+0.12` | **1.500** | Multi-cycle Q2.24 FSM sharing `gc_fp32_add_pipe`/`mul_pipe`, split 26×24 mul, pipelined LZD/shift/LUT |

> **Shared Pipelined Primitives ([gc_fp_pipe.sv](file:///Users/gerardosalazar/src/dsv41-asic/rtl/include/gc_fp_pipe.sv)):** `gc_bf16_add_pipe` (`1.77 GHz`), `gc_fp32_add_pipe` (`1.55 GHz`), `gc_fp32_mul_pipe` (`1.75 GHz`), and `gc_fp32_add_en_pipe` (3-stage clock-enabled FP32 adder).

---

## 3. Measured Real OpenSTA Results — ASAP7 7nm (`1.0 GHz` / `1000 ps`)

**Result: `8 / 15 PASS` at `1.0 GHz` (`15 / 15` close at `0.843 GHz` — zero hold violations, zero timeouts)**

| Module | Baseline Status / $F_{\max}$ | Status (`1.0 GHz`) | Area ($\mu\text{m}^2$) | Setup WNS (ps) | Hold WNS (ps) | Achieved $F_{\max}$ (GHz) |
| :--- | :--- | :---: | ---: | ---: | ---: | ---: |
| `gc_highway_sram` | `SYNTH_TIMEOUT` | **PASS** | 10,409.72 | `+419.93` | `+40.00` | **1.724** |
| `gc_gbox_host_if` | `VIOLATED` (0.743 GHz) | **PASS** | 1,018.98 | `+232.23` | `+2.60` | **1.302** |
| `gc_gcore` | `VIOLATED` (0.193 GHz) | **PASS** | 2,991.35 | `+170.90` | `+1.46` | **1.206** |
| `gc_quant_fp8_b32` | `VIOLATED` (0.390 GHz) | **PASS** | 1,446.96 | `+12.15` | `+2.02` | **1.012** |
| `gc_vision_unfold_throttle` | `SYNTH_TIMEOUT` | **PASS** | 555.37 | `+2.53` | `+0.77` | **1.003** |
| `gc_layer_fsm` | `STA_TIMEOUT` | **PASS** | 1,095.21 | `+2.03` | `+1.75` | **1.002** |
| `gc_sparse_indexer_topk` | `VIOLATED` (0.282 GHz) | **PASS** | 590.42 | `+0.86` | `+0.77` | **1.001** |
| `gc_ucie_mesh_ep` | `STA_TIMEOUT` | **PASS** | 2,207.25 | `+0.03` | `+0.48` | **1.000** |
| `gc_engram_hash_agu` | `STA_TIMEOUT` | **0.966 GHz** | 19,578.68 | `-35.26` | `+0.46` | **0.966** |
| `gc_vector_sfu` | `SYNTH_TIMEOUT` | **0.954 GHz** | 1,401.33 | `-48.40` | `+0.47` | **0.954** |
| `gc_kv_fp4_codec` | `SYNTH_TIMEOUT` | **0.896 GHz** | 2,104.86 | `-115.60` | `+2.02` | **0.896** |
| `gc_sinkhorn_mix` | `SYNTH_TIMEOUT` | **0.892 GHz** | 2,213.35 | `-120.91` | `+0.47` | **0.892** |
| `gc_online_softmax_sink` | `SYNTH_TIMEOUT` | **0.875 GHz** | 1,390.41 | `-143.03` | `+0.47` | **0.875** |
| `gc_mxu_dot32` | `SYNTH_TIMEOUT` | **0.859 GHz** | 12,263.00 | `-164.38` | `+0.47` | **0.859** |
| `gc_moe_vl_router` | `SYNTH_TIMEOUT` | **0.843 GHz** | 1,635.37 | `-185.84` | `+0.47` | **0.843** |

---

## 4. Functional & Regression Verification Summary

All functional testbenches, Rust golden models, and EDA harness checks were re-executed after pipelining and passed with **zero errors**:

- `iverilog -g2012` unit testbenches: `dv/pkg_smoke_tb.sv`, `dv/host/tb_gc_gbox_host_if.sv` (`155/155`), `dv/mem_route/tb_gc_mem_route.sv` (`115/115`), `dv/mxu/tb_gc_mxu.sv` (`5/5` suites, `cos_sim = 1.0000000`), `dv/attn/tb_gc_attn_kv.sv` (`20/20`), `dv/hc_sfu/tb_gc_hc_sfu.sv` (`ALL PASS`), `dv/chiplet/tb_gc_gchiplet_top.sv` (`8/8`).
- Full 4-`gchiplet` integrated package verification (`dv/package/tb_gc_gchip_top.sv` with `-DGC_INTEGRATED_SUBSYSTEMS` and `gc-golden` `.hex` cross-checks): **`15 / 15 CHECKS PASSED (0 errors)`**.
- Rust workspace (`cargo test --workspace`): **`33 / 33 passed`**.
- EDA harness (`python3 flow/scripts/test_eda_harness.py`): **`5 / 5 passed`** (including `lint_sv.sh` with zero warnings).
