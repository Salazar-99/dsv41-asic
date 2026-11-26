# DeepSeek-V4.1-Flash ASIC (`gchip` & `gbox`) — Master Hardware Specification (`SPEC.md`)

**Status:** Frozen Root Contract (Step 0)  
**Naming Hierarchy:**
* **Code / RTL / Crate Prefix:** **`gc_`** (SystemVerilog: `gc_pkg.sv`, `gc_*`) / **`gc-`** (Rust: `gc-types`, `gc-sim`, `gc-golden`, `gc-gbox-host`), PCIe Device Magic `0x6763_0100` (`"gc"` v1.0)
* **`gcore` (Compute Tile, `×32` per `gchiplet`):** `16×32×32` Tri-Mode (`MXFP4`/`FP8`/`BF16`) `MXU` + MLA/Sparse Indexer + 4-Stream Sinkhorn/Vector SFU
* **`gchiplet` (2nm Compute Die, `×4` per `gchip`):** One `~150 mm²` die holding `32× gcore` tiles, `128 MB` pinned SRAM, Hardwired 4-Phase FSM, 4× HBM4 controllers, and UCIe ports (`gchiplet 0` adds the USB4/PCIe `BAR0` host port)
* **`gchip` (20-Die CoWoS Package, `×1` per `gbox`):** `55 × 52 mm` 4-layer RDL Silicon Interposer holding **`4× gchiplet`** (running 4-way tensor parallel, `TP=4`) + **`16× HBM4` stacks** (`576–768 GB`, `32 TB/s` peak)
* **`gbox` (USB4 Desktop Appliance):** Wall-powered (`120V`) Mac-Studio-sized desktop unit housing `gchip`, `1,000 W` GaN PSU + VRMs, quiet cold-plate cooler, `2× M.2 Gen5 NVMe` SSDs, and an off-the-shelf USB4-to-PCIe bridge connecting via a single USB-C cable (`+100W` reverse laptop charge)

**RTL Standard:** Synthesizable SystemVerilog-2012 (`rtl/include/gc_pkg.sv`) — Yosys & Verilator clean  
**PDK Targets:** Primary **GT2N (2nm GAAFET @ `1.5 GHz`)** + Secondary Benchmark **ASAP7 (7nm FinFET @ `1.0 GHz`)**

---

## 1. Swarm Directory Ownership Map (Strict Isolation Contract)

To guarantee zero merge conflicts across parallel `/swarm` worktrees (`workspace: "share"`), each subsystem owns dedicated paths. **Workers MUST NOT modify `rtl/include/gc_pkg.sv` or `crates/gc-types` without coordinator approval.**

| Worker / Subsystem | Exclusive Owned Paths | Primary Deliverable |
|---|---|---|
| **Step 0 (Root Contract)** | `SPEC.md`, `rtl/include/gc_pkg.sv`, `crates/gc-types/` | Frozen `gc_` wire types, `BAR0` register map, numeric codecs, `gchip-full`/`gchip-tiny` profiles |
| **`sim-arch`** | `crates/gc-sim/` | Cycle-accurate `gchip` Roofline, HBM4/HBM3e bank-group & `gbox` Eco/Turbo power simulator |
| **`golden-rust`** | `crates/gc-golden/` | Deterministic CPU reference math, binary golden vector generator, Verilator `DPI-C` oracle |
| **`usb4-host`** | `crates/gc-gbox-host/` | Laptop-side `gbox` USB4/PCIe `BAR0` ring-buffer driver, NVMe boot loader, Verilator `DPI-C` host |
| **`eda-harness`** | `flow/scripts/`, `flow/fakeram/` | Verilator + Yosys + OpenROAD (`GT2N` 2nm & `ASAP7` 7nm) runner + `FakeRAM` `.lef`/`.lib`/`.sv` |
| **`rtl-mxu`** | `rtl/mxu/`, `dv/mxu/` | `gc_mxu`: `16×32×32` Tri-Mode (`MXFP4`/`FP8`/`BF16`) Block-32 Tensor Core + `quant_fp8_b32` |
| **`rtl-attn-kv`** | `rtl/attn/`, `dv/attn/` | `gc_attn_kv`: MLA + Compressor + ReLU Sparse Indexer + Top-K + `kv_fp4` codec + ViT SDPA |
| **`rtl-hc-sfu`** | `rtl/hc_sfu/`, `dv/hc_sfu/` | `gc_hc_sfu`: 4-stream Highway SRAM + Sinkhorn mixer + RMSNorm + SwiGLU/GELU + 1D/2D RoPE |
| **`rtl-mem-route`** | `rtl/mem_route/`, `dv/mem_route/` | `gc_mem_route`: SRAM-pinned MoE Router (`bias`/`bias_vl`), prime-hash Engram AGU, 3×3 Vision DMA |
| **`rtl-host-usb4`** | `rtl/host/`, `dv/host/` | `gc_gbox_host_if`: `gchiplet 0` `BAR0` AXI4-Lite MMIO, `REQ_RING`, `TOK_RING` + MSI-X, HBM throttle |
| **`rtl-fsm-chiplet`** | `rtl/chiplet/`, `dv/chiplet/` | Hardwired 4-Phase FSM, `gc_gcore.sv` tile wrapper, UCIe mesh fabric, `gc_gchiplet_top.sv` |
| **`dv-4chiplet`** | `rtl/package/gc_gchip_top.sv`, `dv/package/` | Full `gchip` (`4× gchiplet` + UCIe 2×2 mesh + HBM4 + `gbox` USB4 host) end-to-end verification |
| **`pd-gds-tiles`** | `flow/designs/`, `signoff/tiles/` | `GT2N` 2nm & `ASAP7` 7nm synthesis, `OpenSTA` timing closure, and `gcore` `.gds` layouts |
| **`pkg-interposer`** | `flow/interposer/`, `signoff/package/` | `55 × 52 mm` `3Dblox` 20-die `gchip` Silicon Interposer RDL routing, KLayout DRC, `gc_gchip.gds` |
| **`signoff-thermal-ppa`** | `crates/gc-sim/src/thermal.rs`, `signoff/REPORT.md` | `750 A` PDN IR-drop analysis, `< 85 °C` HBM4 cold-plate thermal map, final `gchip`/`gbox` PPA report |

---

## 2. Dual-Scale Parameterization (`gchip-full` vs. `gchip-tiny`)

All top-level and datapath RTL modules MUST default to `gchip-full` production silicon dimensions while supporting `gchip-tiny` parameter overrides for sub-second end-to-end `4× gchiplet` Verilator regression:

| Parameter | `gchip-full` (Production `gchip`) | `gchip-tiny` (`4× gchiplet` Verilator Regression) | Notes |
|---|---:|---:|---|
| `TP_WAYS` | `4` | `4` | `4× gchiplet` dies (`rank_id = 0..3`) inside `1× gchip` |
| `MODEL_DIM` | `5120` | `128` | Divisible by `32` (`BLOCK_K`) and `TP_WAYS` |
| `MOE_INTER_DIM` | `2304` (`576`/`gchiplet`) | `128` (`32`/`gchiplet`) | Zero alignment gap across 4 `gchiplet`s |
| `N_LAYERS` | `40` | `4` | `gchip-tiny`: L0=KV+Idx, L1=Engram, L2=Cand, L3=Std |
| `N_MTP_LAYERS` | `3` | `1` | DSPark speculative draft layers |
| `N_ROUTED_EXP` | `384` (top-`6`) | `16` (top-`2`) | MTP uses `128` (top-`3`) in Full, `8` (top-`2`) in Tiny |
| `HC_MULT` | `4` | `4` | 4-stream Sinkhorn Hyper-Connection highway |
| `HC_SINKHORN_ITERS`| `4` | `4` | Iterative row/column Sinkhorn normalization |
| `DSPARK_BLK` | `8` (`MAX_M = 16`) | `4` (`MAX_M = 16`) | Drafts `blk` tokens, verifies up to `blk + 1` |
| `N_HEADS` | `16` (`4`/`gchiplet`, `hd=512`) | `8` (`2`/`gchiplet`, `hd=32`) | MLA head geometry |
| `VISION_DIM` | `1024` (`inter=2816`) | `64` (`inter=128`) | V4.1 Vision Tower (`3×3` patch unfold) |
| `VOCAB_SIZE` | `129280` (`32320`/`gchiplet`) | `256` (`64`/`gchiplet`) | `IMAGE_TOKEN = 129264` (`240` in `gchip-tiny`) |
| `GCORES_PER_DIE` | `32` | `2` | `gcore` tiles per `gchiplet` (`16×32×32` MXU) |

---

## 3. Numeric Formats & Tolerance Contract

1. **Formats (defined bit-accurately in `gc_pkg.sv` and `gc-types`):**
   * **`e2m1_t` (`4-bit` FP4):** `[3]=sign`, `[2:1]=exp` (bias `1`), `[0]=mantissa`. Exact magnitude table: `{0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0}`. No `NaN`/`Inf`.
   * **`e4m3_t` (`8-bit` OFP8):** `[7]=sign`, `[6:3]=exp` (bias `7`), `[2:0]=mantissa`. Max normal `±448.0` (`0x7E`/`0xFE`); `0x7F`/`0xFF` = `NaN`.
   * **`e8m0_t` (`8-bit` Block-32 Shared Scale):** Unsigned biased power-of-2 exponent (`value = 2^(byte - 127)`), shared across `K = 32` elements.
   * **`bf16_t` (`16-bit` BFloat16):** IEEE-754 upper 16 bits (`1-8-7`), Round-to-Nearest-Even (`RNE`) on FP32 → BF16 truncation.
   * **`kv_fp4` Block:** Supports both `G=32` (`E2M1` + `E8M0` scale) and `G=16` (`E2M1` + `E4M3` scale), matching `kv_fp4.cu`.
2. **Block-32 Dot-Product Contract (`gc_mxu`):**
   * Within each `K=32` group, `E2M1 × E4M3` and `E4M3 × E4M3` products are computed exactly as signed integer/fixed-point products, summed across the 32 lanes, scaled once by `2^(scale_w + scale_x - 254)`, and accumulated into an **FP32** running accumulator.
3. **Pass/Fail Verification Thresholds:**
   * Leaf/`gcore` numerical cosine similarity vs. `gc-golden` reference: **`cos_sim >= 0.9995`**, max relative L2 error **`<= 2.5e-2`**, and **zero** spurious `NaN`/`Inf` outputs on any finite input.
   * `kv_fp4` unpack and `E8M0` exponent math: **bit-exact (`0 ULP`)** against `gc-golden`.

---

## 4. Ready/Valid Streaming & SRAM Timing Protocols

1. **Standard Handshake:** Every inter-module data channel uses `valid` (source-driven) and `ready` (sink-driven). A transfer occurs on `posedge clk` iff `valid && ready`. `valid` MUST NOT depend combinationally on `ready` (no combinational loops).
2. **SRAM Read Latency:** All `FakeRAM` / SRAM wrappers (`Highway SRAM`, `Router Gate SRAM`, `Weight Double-Buffer`, `KV Tile SRAM`) have **strictly `1-cycle` synchronous read latency** (`rd_en` on cycle `T` → valid `rd_data` on cycle `T+1`).
3. **Reset:** Active-low synchronous-deassert reset **`rst_n`**.

---

## 5. `gchiplet 0` <-> `gbox` USB4 / PCIe Host Interface (`BAR0` MMIO & DMA)

`gchiplet 0` (`rank_id == 2'd0`) connects to `gbox`'s off-the-shelf USB4-to-PCIe Gen4×4 bridge and PCIe Gen5 NVMe switch via a **32-bit AXI4-Lite Slave (`BAR0`, 4 KB)** + **512-bit AXI4 Master/Slave DMA** + **`msi_x_irq` pulse**:

| Offset | Register Name | Access | Description |
|---:|---|---|---|
| `0x0000` | `DEV_ID_VERSION` | RO | Returns `32'h6763_0100` (ASCII `"gc"` rev `1.0`) |
| `0x0004` | `CHIP_STATUS` | RO | `[0]=idle`, `[1]=busy`, `[2]=boot_done`, `[7:4]=fsm_phase`, `[15:8]=active_m` |
| `0x0008` | `PWR_MODE_CSR` | RW | `[1:0]`: `0=Sleep (48W)`, `1=Eco (300W, ~11 TB/s)`, `2=Turbo (770W, ~28 TB/s)`; `[15:8]` HBM token-bucket credits/cycle |
| `0x000C` | `BOOT_DMA_CTRL` | RW | `[0]=start_nvme_boot` (P2P loads HBM4 shards & pinned SRAM gates), `[31:16]=shard_count` |
| `0x0010` | `BOOT_SRC_ADDR_LO/HI` | RW | `0x0010` (LO), `0x0014` (HI): `gbox` NVMe PCIe BAR/host source base address |
| `0x0020` | `REQ_RING_BASE_LO/HI`| RW | `0x0020` (LO), `0x0024` (HI): Host memory base of 64-byte `gc_host_req_desc_t` ring |
| `0x0028` | `REQ_RING_HEAD_TAIL` | RW | `[15:0]=head` (HW consumer RO), `[31:16]=tail` (Host producer RW doorbell) |
| `0x0030` | `TOK_RING_BASE_LO/HI`| RW | `0x0030` (LO), `0x0034` (HI): Host memory base of 64-byte `gc_host_tok_batch_t` output ring |
| `0x0038` | `TOK_RING_HEAD_TAIL` | RW | `[15:0]=head` (Host consumer RW), `[31:16]=tail` (HW producer RO; triggers `msi_x_irq`) |
| `0x0040` | `PERF_CYCLE_LO/HI` | RO | 64-bit free-running cycle counter during active request |
| `0x0048` | `PERF_STEP_STATS` | RO | `[15:0]=steps_completed`, `[31:16]=tokens_accepted_total` |
| `0x0050` | `THERM_MAX_DECIC` | RO | Simulated/sensor peak `gchip` HBM temperature in `0.1 °C` (`850` = `85.0 °C` throttle trip) |

---

## 6. Per-`gchiplet` Memory Map (40-bit HBM4 + 128 MB Pinned SRAM)

### A. On-Chip Stationary SRAM (`128 MB` per `gchiplet` — Zero HBM Reads)
* `0x000_0000 .. 0x26F_FFFF` (`39.0 MB`): **40-Layer Pinned MoE Router Gates** (`gate.weight` BF16 + `gate.bias` FP32 + `gate.bias_vl` FP32).
* `0x270_0000 .. 0x37F_FFFF` (`17.0 MB`): **DSPark Markov Embed, Markov Head Shard (`129280/4 × 256` BF16) & Confidence Head**.
* `0x380_0000 .. 0x3FF_FFFF` (`8.0 MB`): **Stationary 4-Stream Hyper-Connection Highway (`MAX_M × 4 × 5120` BF16 ping-pong)** + Sinkhorn `hc_attn`/`hc_ffn` parameters + RoPE YaRN `cos`/`sin` LUTs.
* `0x400_0000 .. 0x7FF_FFFF` (`64.0 MB`): **Distributed `gcore` Double-Buffers** (`2 MB × 32 gcore` tiles for streamed MXFP4/FP8 expert tiles, MLA activations, and `kv_fp4` unpack windows).

### B. Per-`gchiplet` HBM4 Address Space (`144–192 GB` across 4 Local HBM4 Stacks)
* `0x00_0000_0000 .. 0x12_FFFF_FFFF` (`76 GB`): Sharded 40-Layer Routed MXFP4 Experts (`384` experts × `4.70 MB`/`gchiplet`) + Shared FP8 Experts + MLA (`wqkv`, `wq_b`, `wo_a`, `wo_b`, `compressor`, `indexer`).
* `0x13_0000_0000 .. 0x20_FFFF_FFFF` (`56 GB`): Sharded FP8 Engram Conditional Memory Tables (Layers 1 & 14, `~50.7 GB`/`gchiplet`) + `engram.wkv`.
* `0x21_0000_0000 .. 0x22_FFFF_FFFF` (`8 GB`): 3× DSPark MTP Layer Shards (`128` MXFP4 experts/layer) + Token Embed + LM Head Shard (`FP8`/`BF16`) + V4.1 BF16 Vision Tower (`0.9 GB`).
* `0x23_0000_0000 .. 0x2F_FFFF_FFFF` (`52 GB`): 1M-Token `kv_fp4` Cache, Sliding Window Cache, Sparse Indexer Keys (`idx_k4`), and Prefill Workspace.

---

## 7. Hardwired 4-Phase Layer FSM & `gchip` UCIe 2×2 Mesh

1. **Phase 1 (`FSM_VISION_PREFILL`):** Triggered iff `req.n_image_spans > 0`. Runs `Patch Proj -> ViT Blocks (RMSNorm -> QKV -> 2D RoPE -> Dense SDPA -> O -> RMSNorm -> SwiGLU) -> 3×3 Unfold DMA -> Align1 (GELU) -> Align2 -> Vision Pack` into the `IMAGE_TOKEN` positions of Highway SRAM.
2. **Phase 2 (`FSM_BACKBONE_40L`):** Loops `layer_id = 0 .. N_LAYERS-1`, reading the static `layer_attr_t` ROM bitmask (`has_engram`, `is_kv_source`, `is_index_source`, `is_cand_source`, `compress_ratio`):
   * Overlaps Engram 64-bit prime-hash HBM gather on `eng_dma` while executing `HC_PreMix -> MLA (+ Compressor / ReLU Sparse Indexer + Top-K + kv_fp4 unpack) -> WO_A/B -> UCIe Reduce-Scatter + HC_PostMix`.
   * Immediately fires SRAM-pinned `MoE Router` (`bias_vl` if token pos inside image span, else `bias`), streams active MXFP4 experts + Shared FP8 expert into the 32 `gcore` tiles, and executes `UCIe Reduce-Scatter + HC_PostMix`.
3. **Phase 3 (`FSM_DSPARK_DRAFT`):** Projects `main_hidden`, runs `N_MTP_LAYERS` (`top-3` of `128` experts) + SRAM-pinned `markov_rounds` + `confidence_head` to emit `k_draft` (`1..DSPARK_BLK`) candidate draft tokens on-chip.
4. **Phase 4 (`FSM_VERIFY_ACCEPT`):** Feeds `[anchor_token, draft_tokens[0..k_draft-1]]` (`m = k_draft + 1`) into Phase 2, compares target tokens vs. drafts, commits `n_accepted` (`1..k_draft+1`) `kv_fp4` cache slots, pushes `gc_host_tok_batch_t` to `TOK_RING` + pulses `msi_x_irq` to `gbox`, advances `pos += n_accepted`, and loops back to Phase 3 until `EOS` or `max_new_tokens`.
5. **`gchip` UCIe 2×2 Mesh (`256-bit` Flit-Die Interface `ucie_flit_t`):** Deterministic XY routing across `gchiplet 0..3` supporting hardware-pipelined `UCIE_OP_REDUCE_SCATTER_BF16`, `UCIE_OP_ALL_GATHER_BF16`, `UCIE_OP_TOPK_LOGIT_SYNC`, and `UCIE_OP_BOOT_BCAST`.
