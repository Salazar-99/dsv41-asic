# DeepSeek-V4.1-Flash ASIC & USB4 Desk Pod — Master Hardware Specification (`SPEC.md`)

**Status:** Frozen Root Contract (Step 0)  
**Target System:** 20-Die CoWoS Module (`4× TP4 Compute Chiplets` + `16× HBM4 Stacks` on `55 × 52 mm` Silicon Interposer) inside a Wall-Powered USB4 Desktop Pod  
**RTL Standard:** Synthesizable SystemVerilog-2012 (`rtl/include/dsv41_pkg.sv`) — Yosys & Verilator clean  
**PDK Targets:** Primary **GT2N (2nm GAAFET @ `1.5 GHz`)** + Secondary Benchmark **ASAP7 (7nm FinFET @ `1.0 GHz`)**

---

## 1. Swarm Directory Ownership Map (Strict Isolation Contract)

To guarantee zero merge conflicts across parallel `/swarm` worktrees (`workspace: "share"`), each subsystem owns dedicated paths. **Workers MUST NOT modify `rtl/include/dsv41_pkg.sv` or `crates/dsv41-types` without coordinator approval.**

| Worker / Subsystem | Exclusive Owned Paths | Primary Deliverable |
|---|---|---|
| **Step 0 (Root Contract)** | `SPEC.md`, `rtl/include/dsv41_pkg.sv`, `crates/dsv41-types/` | Frozen wire types, register map, numeric codecs, dual-scale params |
| **`sim-arch`** | `crates/dsv41-sim/` | Cycle-accurate `TP4` Roofline, HBM4/HBM3e bank-group & Eco/Turbo power simulator |
| **`golden-rust`** | `crates/dsv41-golden/` | Deterministic CPU reference math, binary golden vector generator, Verilator `DPI-C` oracle |
| **`usb4-host`** | `crates/dsv41-usb4-host/` | Laptop-side USB4/PCIe BAR0 ring-buffer driver, NVMe cold-boot loader, Verilator `DPI-C` host |
| **`eda-harness`** | `flow/scripts/`, `flow/fakeram/` | Verilator + Yosys + OpenROAD (`GT2N` 2nm & `ASAP7` 7nm) runner + `FakeRAM` `.lef`/`.lib`/`.sv` |
| **`rtl-mxu`** | `rtl/mxu/`, `dv/mxu/` | `16×32×32` Tri-Mode (`MXFP4`/`FP8`/`BF16`) Block-32 Tensor Core + `quant_fp8_b32` unit |
| **`rtl-attn-kv`** | `rtl/attn/`, `dv/attn/` | MLA + Cross-Layer Compressor + ReLU Sparse Indexer + Top-K + `kv_fp4` codec + ViT SDPA |
| **`rtl-hc-sfu`** | `rtl/hc_sfu/`, `dv/hc_sfu/` | 4-stream stationary Highway SRAM + Sinkhorn-Knopp mixer + RMSNorm + SwiGLU/GELU + 1D/2D RoPE |
| **`rtl-mem-route`** | `rtl/mem_route/`, `dv/mem_route/` | SRAM-pinned MoE Router (`bias`/`bias_vl`), 64-bit prime-hash Engram AGU, 3×3 Vision unfold DMA |
| **`rtl-host-usb4`** | `rtl/host/`, `dv/host/` | Chiplet 0 BAR0 AXI4-Lite MMIO, `REQ_DESC_RING`, `TOKEN_OUT_RING` + MSI-X, Eco/Turbo HBM throttle |
| **`rtl-fsm-chiplet`** | `rtl/chiplet/`, `dv/chiplet/` | Hardwired 4-Phase Layer FSM, `FlashCore` tile wrapper, UCIe `TP4` fabric, `dsv41_chiplet_top.sv` |
| **`dv-4chiplet`** | `rtl/package/dsv41_package_top.sv`, `dv/package/` | 4-Chiplet + UCIe 2×2 mesh + HBM4 + USB4 end-to-end multimodal & DSPark verification |
| **`pd-gds-tiles`** | `flow/designs/`, `signoff/tiles/` | `GT2N` 2nm & `ASAP7` 7nm synthesis, `OpenSTA` timing closure, and `.gds` macro/tile layouts |
| **`pkg-interposer`** | `flow/interposer/`, `signoff/package/` | `55 × 52 mm` `3Dblox` 20-die CoWoS Silicon Interposer RDL routing, KLayout DRC, master `.gds` |
| **`signoff-thermal-ppa`** | `crates/dsv41-sim/src/thermal.rs`, `signoff/REPORT.md` | `750 A` PDN IR-drop analysis, `< 85 °C` HBM4 2D/3D cold-plate thermal map, final PPA report |

---

## 2. Dual-Scale Parameterization (`Full-TP4` vs. `Sim-Tiny`)

All top-level and datapath RTL modules MUST be parameterized with `Full-TP4` defaults while supporting `Sim-Tiny` overrides for sub-second end-to-end 4-chiplet Verilator simulation:

| Parameter | `Full-TP4` (Production Silicon) | `Sim-Tiny` (4-Chiplet Verilator Regression) | Notes |
|---|---:|---:|---|
| `TP_WAYS` | `4` | `4` | 4 identical chiplets (`rank_id = 0..3`) |
| `MODEL_DIM` | `5120` | `128` | Divisible by `32` (`BLOCK_K`) and `TP_WAYS` |
| `MOE_INTER_DIM` | `2304` (`576`/die) | `128` (`32`/die) | Zero alignment gap on `TP4` |
| `N_LAYERS` | `40` | `4` | `Sim-Tiny`: L0=KV+Idx, L1=Engram, L2=Cand, L3=Std |
| `N_MTP_LAYERS` | `3` | `1` | DSPark speculative draft layers |
| `N_ROUTED_EXP` | `384` (top-`6`) | `16` (top-`2`) | MTP uses `128` (top-`3`) in Full, `8` (top-`2`) in Sim-Tiny |
| `HC_MULT` | `4` | `4` | 4-stream Sinkhorn Hyper-Connection highway |
| `HC_SINKHORN_ITERS`| `4` | `4` | Iterative row/column Sinkhorn normalization |
| `DSPARK_BLK` | `8` (`MAX_M = 16`) | `4` (`MAX_M = 16`) | Drafts `blk` tokens, verifies up to `blk + 1` |
| `N_HEADS` | `16` (`4`/die, `hd=512`) | `8` (`2`/die, `hd=32`) | MLA head geometry |
| `VISION_DIM` | `1024` (`inter=2816`) | `64` (`inter=128`) | V4.1 Vision Tower (`3×3` patch unfold) |
| `VOCAB_SIZE` | `129280` (`32320`/die) | `256` (`64`/die) | `IMAGE_TOKEN = 129264` (`240` in `Sim-Tiny`) |
| `TILES_PER_DIE` | `32` | `2` | `FlashCore` tiles per chiplet (`16×32×32` MXU) |

---

## 3. Numeric Formats & Tolerance Contract

1. **Formats (defined bit-accurately in `dsv41_pkg.sv` and `dsv41-types`):**
   * **`e2m1_t` (`4-bit` FP4):** `[3]=sign`, `[2:1]=exp` (bias `1`), `[0]=mantissa`. Exact magnitude table: `{0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0}`. No `NaN`/`Inf`.
   * **`e4m3_t` (`8-bit` OFP8):** `[7]=sign`, `[6:3]=exp` (bias `7`), `[2:0]=mantissa`. Max normal `±448.0` (`0x7E`/`0xFE`); `0x7F`/`0xFF` = `NaN`.
   * **`e8m0_t` (`8-bit` Block-32 Shared Scale):** Unsigned biased power-of-2 exponent (`value = 2^(byte - 127)`), shared across `K = 32` elements.
   * **`bf16_t` (`16-bit` BFloat16):** IEEE-754 upper 16 bits (`1-8-7`), Round-to-Nearest-Even (`RNE`) on FP32 → BF16 truncation.
   * **`kv_fp4` Block:** Supports both `G=32` (`E2M1` + `E8M0` scale) and `G=16` (`E2M1` + `E4M3` scale), matching `kv_fp4.cu`.
2. **Block-32 Dot-Product Contract (`MXU`):**
   * Within each `K=32` group, `E2M1 × E4M3` and `E4M3 × E4M3` products are computed exactly as signed integer/fixed-point products, summed across the 32 lanes, scaled once by `2^(scale_w + scale_x - 254)`, and accumulated into an **FP32** running accumulator.
3. **Pass/Fail Verification Thresholds:**
   * Leaf/Tile numerical cosine similarity vs. `dsv41-golden` FP32/quantized reference: **`cos_sim >= 0.9995`**, max relative L2 error **`<= 2.5e-2`**, and **zero** spurious `NaN`/`Inf` outputs on any finite input.
   * `kv_fp4` unpack and `E8M0` exponent math: **bit-exact (`0 ULP`)** against `dsv41-golden`.

---

## 4. Ready/Valid Streaming & SRAM Timing Protocols

1. **Standard Handshake:** Every inter-module data channel uses `valid` (source-driven) and `ready` (sink-driven). A transfer occurs on `posedge clk` iff `valid && ready`. `valid` MUST NOT depend combinationally on `ready` (no combinational loops).
2. **SRAM Read Latency:** All `FakeRAM` / SRAM wrappers (`Highway SRAM`, `Router Gate SRAM`, `Weight Double-Buffer`, `KV Tile SRAM`) have **strictly `1-cycle` synchronous read latency** (`rd_en` on cycle `T` → valid `rd_data` on cycle `T+1`).
3. **Reset:** Active-low synchronous/asynchronous-assert, synchronous-deassert reset **`rst_n`**.

---

## 5. Chiplet 0 USB4 / PCIe Host Interface (`BAR0` MMIO & DMA)

Chiplet 0 (`rank_id == 2'd0`) connects to the Desk Pod's off-the-shelf USB4-to-PCIe Gen4×4 bridge and PCIe Gen5 NVMe switch via a **32-bit AXI4-Lite Slave (`BAR0`, 4 KB)** + **512-bit AXI4 Master/Slave DMA** + **`msi_x_irq` pulse**:

| Offset | Register Name | Access | Description |
|---:|---|---|---|
| `0x0000` | `DEV_ID_VERSION` | RO | Returns `32'hD541_0200` (`DSV4.1` rev `2.0`) |
| `0x0004` | `CHIP_STATUS` | RO | `[0]=idle`, `[1]=busy`, `[2]=boot_done`, `[7:4]=fsm_phase`, `[15:8]=active_m` |
| `0x0008` | `PWR_MODE_CSR` | RW | `[1:0]`: `0=Sleep (48W)`, `1=Eco (300W, ~11 TB/s)`, `2=Turbo (770W, ~28 TB/s)`; `[15:8]` HBM token-bucket credits/cycle |
| `0x000C` | `BOOT_DMA_CTRL` | RW | `[0]=start_nvme_boot` (P2P loads HBM4 shards & pinned SRAM gates), `[31:16]=shard_count` |
| `0x0010` | `BOOT_SRC_ADDR_LO/HI` | RW | `0x0010` (LO), `0x0014` (HI): NVMe PCIe BAR/host source base address |
| `0x0020` | `REQ_RING_BASE_LO/HI`| RW | `0x0020` (LO), `0x0024` (HI): Host memory base of 64-byte `host_req_desc_t` ring |
| `0x0028` | `REQ_RING_HEAD_TAIL` | RW | `[15:0]=head` (HW consumer RO), `[31:16]=tail` (Host producer RW doorbell) |
| `0x0030` | `TOK_RING_BASE_LO/HI`| RW | `0x0030` (LO), `0x0034` (HI): Host memory base of 64-byte `host_tok_batch_t` output ring |
| `0x0038` | `TOK_RING_HEAD_TAIL` | RW | `[15:0]=head` (Host consumer RW), `[31:16]=tail` (HW producer RO; triggers `msi_x_irq`) |
| `0x0040` | `PERF_CYCLE_LO/HI` | RO | 64-bit free-running cycle counter during active request |
| `0x0048` | `PERF_STEP_STATS` | RO | `[15:0]=steps_completed`, `[31:16]=tokens_accepted_total` |
| `0x0050` | `THERM_MAX_DECIC` | RO | Simulated/sensor peak HBM temperature in `0.1 °C` (`850` = `85.0 °C` throttle trip) |

---

## 6. Per-Chiplet Memory Map (40-bit HBM4 + 128 MB Pinned SRAM)

### A. On-Chip Stationary SRAM (`128 MB` per Chiplet — Zero HBM Reads)
* `0x000_0000 .. 0x26F_FFFF` (`39.0 MB`): **40-Layer Pinned MoE Router Gates** (`gate.weight` BF16 + `gate.bias` FP32 + `gate.bias_vl` FP32).
* `0x270_0000 .. 0x37F_FFFF` (`17.0 MB`): **DSPark Markov Embed, Markov Head Shard (`129280/4 × 256` BF16) & Confidence Head**.
* `0x380_0000 .. 0x3FF_FFFF` (`8.0 MB`): **Stationary 4-Stream Hyper-Connection Highway (`MAX_M × 4 × 5120` BF16 ping-pong)** + Sinkhorn `hc_attn`/`hc_ffn` parameters + RoPE YaRN `cos`/`sin` LUTs.
* `0x400_0000 .. 0x7FF_FFFF` (`64.0 MB`): **Distributed Tile Double-Buffers** (`2 MB × 32 FlashCore tiles` for streamed MXFP4/FP8 expert tiles, MLA activations, and `kv_fp4` unpack windows).

### B. Per-Chiplet HBM4 Address Space (`144–192 GB` across 4 Local HBM4 Stacks)
* `0x00_0000_0000 .. 0x12_FFFF_FFFF` (`76 GB`): Sharded 40-Layer Routed MXFP4 Experts (`384` experts × `4.70 MB`/die) + Shared FP8 Experts + MLA (`wqkv`, `wq_b`, `wo_a`, `wo_b`, `compressor`, `indexer`).
* `0x13_0000_0000 .. 0x20_FFFF_FFFF` (`56 GB`): Sharded FP8 Engram Conditional Memory Tables (Layers 1 & 14, `~50.7 GB`/die) + `engram.wkv`.
* `0x21_0000_0000 .. 0x22_FFFF_FFFF` (`8 GB`): 3× DSPark MTP Layer Shards (`128` MXFP4 experts/layer) + Token Embed + LM Head Shard (`FP8`/`BF16`) + V4.1 BF16 Vision Tower (`0.9 GB`).
* `0x23_0000_0000 .. 0x2F_FFFF_FFFF` (`52 GB`): 1M-Token `kv_fp4` Cache, Sliding Window Cache, Sparse Indexer Keys (`idx_k4`), and Prefill Workspace.

---

## 7. Hardwired 4-Phase Layer FSM & UCIe 2×2 Mesh

1. **Phase 1 (`FSM_VISION_PREFILL`):** Triggered iff `req.n_image_spans > 0`. Runs `Patch Proj -> ViT Blocks (RMSNorm -> QKV -> 2D RoPE -> Dense SDPA -> O -> RMSNorm -> SwiGLU) -> 3×3 Unfold DMA -> Align1 (GELU) -> Align2 -> Vision Pack` into the `IMAGE_TOKEN` positions of Highway SRAM.
2. **Phase 2 (`FSM_BACKBONE_40L`):** Loops `layer_id = 0 .. N_LAYERS-1`, reading the static `layer_attr_t` ROM bitmask (`has_engram`, `is_kv_source`, `is_index_source`, `is_cand_source`, `compress_ratio`):
   * Overlaps Engram 64-bit prime-hash HBM gather on `eng_dma` while executing `HC_PreMix -> MLA (+ Compressor / ReLU Sparse Indexer + Top-K + kv_fp4 unpack) -> WO_A/B -> UCIe Reduce-Scatter + HC_PostMix`.
   * Immediately fires SRAM-pinned `MoE Router` (`bias_vl` if token pos inside image span, else `bias`), streams active MXFP4 experts + Shared FP8 expert into the 32 `FlashCore` tiles, and executes `UCIe Reduce-Scatter + HC_PostMix`.
3. **Phase 3 (`FSM_DSPARK_DRAFT`):** Projects `main_hidden`, runs `N_MTP_LAYERS` (`top-3` of `128` experts) + SRAM-pinned `markov_rounds` + `confidence_head` to emit `k_draft` (`1..DSPARK_BLK`) candidate draft tokens on-chip.
4. **Phase 4 (`FSM_VERIFY_ACCEPT`):** Feeds `[anchor_token, draft_tokens[0..k_draft-1]]` (`m = k_draft + 1`) into Phase 2, compares target tokens vs. drafts, commits `n_accepted` (`1..k_draft+1`) `kv_fp4` cache slots, pushes `host_tok_batch_t` to `TOKEN_OUT_RING` + pulses `msi_x_irq`, advances `pos += n_accepted`, and loops back to Phase 3 until `EOS` or `max_new_tokens`.
5. **UCIe 2×2 Mesh (`256-bit` Flit-Die Interface `ucie_flit_t`):** Ring/mesh XY deterministic routing across Chiplets `0..3` supporting hardware-pipelined `UCIE_OP_REDUCE_SCATTER_BF16`, `UCIE_OP_ALL_GATHER_BF16`, `UCIE_OP_TOPK_LOGIT_SYNC`, and `UCIE_OP_BOOT_BCAST`.
