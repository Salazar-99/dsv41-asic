# DeepSeek-V4.1-Flash ASIC (`gchip` & `gbox`)

An open-source pre-silicon ASIC architecture, synthesizable SystemVerilog RTL, Rust simulator/verification stack, and physical layout repository for running **DeepSeek-V4.1-Flash** (552B total params: 40-layer 384-expert MXFP4 MoE, 196B FP8 Engram tables, V4.1 Vision Tower, 1M-token `kv_fp4` cache, and DSPark speculative decoding) on a custom **2nm / 7nm co-packaged accelerator** inside a wall-powered USB4 desktop appliance.

For a one-page visual summary, see [gbox_gchip_brief.pdf](gbox_gchip_brief.pdf). For exact wire contracts and register maps, see [SPEC.md](SPEC.md).

---

## Naming Hierarchy

| Name | Scope | Description |
|---|---|---|
| **`gcore`** | Compute Tile (`×32` per `gchiplet`) | Tri-mode (`MXFP4`/`FP8`/`BF16`) `16×32×32` Tensor Core, Sparse MLA + `kv_fp4`, and 4-stream Sinkhorn/Vector SFU. |
| **`gchiplet`** | Compute Die (`×4` per `gchip`) | One `~150 mm²` 2nm die (`32× gcore`, `128 MB` pinned SRAM for router gates/Markov/HC highway, Hardwired 4-Phase FSM, UCIe mesh ports). |
| **`gchip`** | 20-Die CoWoS Package (`×1` per `gbox`) | `55 × 52 mm` silicon interposer holding **4× `gchiplet`** (4-way tensor parallel) + **16× HBM4 stacks** (`576–768 GB`, `32 TB/s` peak). |
| **`gbox`** | USB4 Desktop Appliance | Wall-powered (`120V`) Mac-Studio-sized box housing `gchip`, dual M.2 Gen5 NVMe (`~18 s` cold boot), `1 kW` GaN PSU + cooler, and a USB4-to-PCIe bridge streaming tokens to a laptop over a single USB-C cable. |

---

## High-Level Architecture

```text
+-----------------------------------------------------------------------------+
|  User Laptop (macOS / Linux)  —  HTTP API (localhost:8000), Tokenizer, ViT  |
+--------------------------------------+--------------------------------------+
                                       |  1x USB-C Cable (USB4 40/80 Gbps)
                                       |  18.4 KB/s tokens + 100W Laptop Charge
                                       v
+-----------------------------------------------------------------------------+
|  gbox Desktop Appliance  (120V Wall Plug: 48W Idle | 300W Eco | 770W Turbo) |
|                                                                             |
|  +---------------------------+     +-------------------------------------+  |
|  | USB4-to-PCIe x4 Bridge IC |     | gchip: 55 x 52 mm Silicon Interposer|  |
|  +-------------+-------------+     |        (4x gchiplet + 16x HBM4)     |  |
|                |                   |                                     |  |
|  +-------------v-------------+     |     [HBM4] [HBM4]   [HBM4] [HBM4]   |  |
|  | PCIe Switch + 2x M.2 NVMe |     | [H] +-----------+   +-----------+[H]|  |
|  | (520 GB weights, ~18s boot|--+  | [H] | gchiplet0 |<=>| gchiplet1 |[H]|  |
|  +---------------------------+  |  |     | 32x gcore |   | 32x gcore |   |  |
|                                 |  |     +-----+-----+   +-----+-----+   |  |
|  +---------------------------+  +------->|BAR0 |  UCIe Mesh    ^         |  |
|  | 1kW GaN PSU, VRMs, Cooler |     |     |     v   (~2 mm)     v         |  |
|  | 12V -> 0.72V / 1.1V (<85C)|     |     +-----+-----+   +-----+-----+   |  |
|  +---------------------------+     | [H] | gchiplet2 |<=>| gchiplet3 |[H]|  |
|                                    | [H] | 32x gcore |   | 32x gcore |[H]|  |
|                                    |     +-----------+   +-----------+   |  |
|                                    |     [HBM4] [HBM4]   [HBM4] [HBM4]   |  |
|                                    +-------------------------------------+  |
+-----------------------------------------------------------------------------+
```

---

## End-to-End Flow: What Happens When You Send a Prompt

Every prompt moves through `gchip` in **4 hardware-sequenced phases** orchestrated by `gc_layer_fsm.sv` across all 4 `gchiplet`s in lockstep (`gc_gchip_top.sv`), with zero CPU intervention once the request starts:

```text
 [1. Ingress]       [2. Vision (Optional)]       [3. Backbone Prefill]
 Laptop -> USB4  ->  gc_gbox_host_if.sv       ->  40 Layers (gc_layer_fsm.sv)
 Token IDs +         writes REQ_RING &            Builds 1M kv_fp4 cache +
 Image Patches       DMAs prompt into SRAM        emits first anchor token
                                                           |
        +--------------------------------------------------+
        v
 [4. Autonomous On-Chip Speculative Decode Loop (No CPU Round-Trips!)]
   +---> 4a. DSPark Draft (3 MTP layers + SRAM-pinned Markov head)
   |         Drafts up to 8 candidate tokens on-chip (blk = 8)
   |                |
   |                v
   |     4b. Parallel Verify (All 40 Backbone Layers, M = blk + 1)
   |         Streams active MXFP4 experts once, reuses across all 8-9 tokens!
   |         Each layer: Highway SRAM -> MLA/kv_fp4 -> UCIe -> MoE -> UCIe
   |                |
   |                v
   |     4c. Accept / Rollback & Stream Out
   |         Commits accepted kv_fp4 slots (~5.6 toks/step), pushes batch to
   +-------- TOK_RING + fires MSI-X interrupt -> Laptop streams text live!
```

### Step-by-Step Mapping to SystemVerilog Modules

1. **Host Submission (`crates/gc-gbox-host` → `rtl/host/gc_gbox_host_if.sv`):**
   * Your laptop tokenizes the text (and slices any images into `14×14` patches), writes a 64-byte request descriptor into `REQ_RING`, and rings the `BAR0` doorbell over USB4/PCIe.
   * `gc_gbox_host_if.sv` (on `gchiplet 0`) DMA-fetches the descriptor and wakes `gc_layer_fsm.sv` across all 4 `gchiplet`s over the 2×2 UCIe mesh (`gc_ucie_mesh_ep.sv`).

2. **Phase 1 — Vision Prefill *(skipped on text-only prompts)*:**
   * If `n_image_spans > 0`, `gc_layer_fsm.sv` runs the V4.1 Vision Tower on the **exact same `gcore` tiles**: `gc_mxu.sv` switches to `BF16×BF16` mode, `gc_hc_sfu.sv` runs 2D RoPE + `GELU`, `gc_attn_kv.sv` switches to dense non-causal ViT attention (`vit_dense_mode_i=1`), and `gc_mem_route.sv` (`gc_vision_unfold_throttle.sv`) handles `3×3` patch unfolding into the `IMAGE_TOKEN` slots of Highway SRAM.

3. **Phase 2 — Backbone Prefill (40 Layers, `gc_gcore.sv` + `gc_layer_fsm.sv`):**
   * Prompt tokens stream through all 40 layers to populate the KV cache and produce the first anchor token. Inside every layer, each `gchiplet` runs:
     * **Hyper-Connections & Norms (`rtl/hc_sfu/gc_hc_sfu.sv`):** Reads the stationary 4-stream residual state from `gc_highway_sram.sv`, computes 4-stream Sinkhorn mixing (`gc_sinkhorn_mix.sv`), and runs RMSNorm / YaRN RoPE (`gc_vector_sfu.sv`).
     * **Attention & 1M-Context KV (`rtl/attn/gc_attn_kv.sv` + `rtl/mxu/gc_mxu.sv`):** `gc_mxu.sv` runs `FP8` MLA projections (`wq_a`/`wq_b`/`wkv`/`wo_a`/`wo_b`); `gc_kv_fp4_codec.sv` compresses new KV blocks to `kv_fp4` and unpacks prior blocks on the fly; `gc_sparse_indexer_topk.sv` selects the Top-K sparse context blocks; `gc_online_softmax_sink.sv` computes attention with learned `attn_sink`.
     * **Cross-Die Sync (`rtl/chiplet/gc_ucie_mesh_ep.sv`):** All 4 `gchiplet`s run a 2-hop `UCIE_OP_REDUCE_SCATTER_BF16` across the `~2 mm` interposer mesh (`gc_gchip_top.sv`) to combine tensor-parallel partial sums.
     * **Engram & Sparse MoE (`rtl/mem_route/gc_mem_route.sv` + `rtl/mxu/gc_mxu.sv`):** On Engram layers (`1`, `14`), `gc_engram_hash_agu.sv` prefetches prime-hashed FP8 rows from HBM4. Then `gc_moe_vl_router.sv` picks Top-6 experts (out of 384) directly from **pinned SRAM router gates** (switching `bias` → `bias_vl` on image spans), streams only those active `MXFP4` expert shards through the `gbox` HBM throttle, executes `E2M1×E4M3` SwiGLU FFN in `gc_mxu.sv`, and syncs again over UCIe.

4. **Phases 3 & 4 — Autonomous DSPark Speculative Decode & Token Streaming:**
   * **Draft (`FSM_DSPARK_DRAFT`):** `gc_layer_fsm.sv` runs the 3 lightweight MTP layers (`top-3` of `128` experts) + the SRAM-pinned Markov head to guess up to **`8` draft tokens** on-chip.
   * **Verify (`FSM_BACKBONE_VERIFY`):** All `blk + 1` tokens (`anchor + drafts`) are fed **together** through the exact same 40-layer backbone above—reusing every streamed `MXFP4` expert weight across the whole block at once.
   * **Accept, Rollback & Stream (`FSM_VERIFY_ACCEPT` → `gc_gbox_host_if.sv`):** `gc_layer_fsm.sv` compares target predictions vs. drafts, commits the `n_accepted` (`~5.6` avg) `kv_fp4` cache slots (rolling back rejected draft slots in lockstep across all 4 `gchiplet`s), packs a 64-byte `gc_host_tok_batch_t` into `TOK_RING`, pulses `msi_x_irq_o` back over USB4 to your laptop, and immediately loops to the next Draft step until `EOS`.

---

## Repository Layout

### `crates/` — Rust Simulation, Golden Oracle & Host Stack
Zero-dependency (`std`-only) Cargo workspace that models performance, generates hardware test vectors, and drives `gbox`:
* **`crates/gc-types`**: Frozen numeric codecs (`E2M1`, `E4M3`, `E8M0`, `BF16`), `gchip-full` / `gchip-tiny` profiles, `BAR0` CSR offsets, and 64-byte host descriptors mirroring `rtl/include/gc_pkg.sv`.
* **`crates/gc-sim`**: Cycle-accurate `gchip` Roofline, HBM4/HBM3e bank-group & `tRFC` simulator, `128 MB` SRAM-pinning model, `2nm`/`5nm`/`7nm` PPA sweeps, 3D finite-volume thermal solver (`< 85 °C` HBM4), and `750 A` PDN IR-drop analyzer.
* **`crates/gc-golden`**: Deterministic CPU reference math for every operator plus a full `gchip-tiny` 4-`gchiplet` end-to-end model; exports `$readmemh` `.hex` vectors and Verilator `DPI-C` C-ABI bindings.
* **`crates/gc-gbox-host`**: Laptop-side USB4/PCIe `BAR0` ring-buffer client, NVMe cold-boot orchestrator, mock `gchip` bus, and `DPI-C` host shims.

### `rtl/` — Synthesizable SystemVerilog-2012 Hardware
Parameterizable RTL (`gc_` prefix) supporting both `gchip-full` silicon dimensions and `gchip-tiny` fast simulation:
* **`rtl/include/gc_pkg.sv`**: Shared wire types, packed structs, opcodes, UCIe flit format, and `BAR0` register constants.
* **`rtl/mxu/`**: `gc_mxu` (`16×32×32` tri-mode `MXFP4`/`FP8`/`BF16` Block-32 Tensor Core) and `gc_quant_fp8_b32` hardware quantizer.
* **`rtl/attn/`**: `gc_attn_kv` (`kv_fp4` pack/unpack codec, ReLU Sparse Indexer + Top-K block selector, and `attn_sink` online Softmax / ViT SDPA).
* **`rtl/hc_sfu/`**: `gc_hc_sfu` (ping-pong 4-stream stationary Highway SRAM, 4-iter Sinkhorn-Knopp mixer, and Vector SFU for RMSNorm, SwiGLU, GELU, and 1D/2D RoPE).
* **`rtl/mem_route/`**: `gc_mem_route` (SRAM-pinned modality-aware `bias`/`bias_vl` MoE router, 64-bit prime-hash Engram AGU, `3×3` Vision unfold mapper, and `gbox` Eco/Turbo HBM throttle).
* **`rtl/host/`**: `gc_gbox_host_if` (`gchiplet 0` AXI4-Lite `BAR0` CSRs, `REQ`/`TOK` 64B DMA rings, MSI-X interrupts, and `85 °C` auto-Eco thermal trip).
* **`rtl/chiplet/`**: `gc_gcore` tile wrapper, `gc_ucie_mesh_ep` 2×2 collective router, Hardwired 4-Phase `gc_layer_fsm`, and `gc_gchiplet_top`.
* **`rtl/package/`**: `gc_gchip_top.sv` — instantiates all 4 `gchiplet`s in a 2×2 UCIe mesh with 1-cycle interposer flight-time slices.

### `dv/` — Design Verification Testbenches
Self-checking SystemVerilog testbenches mirroring each `rtl/` directory (`dv/mxu/`, `dv/attn/`, `dv/hc_sfu/`, `dv/mem_route/`, `dv/host/`, `dv/chiplet/`, plus `dv/pkg_smoke_tb.sv`), culminating in **`dv/package/tb_gc_gchip_top.sv`**, which links all 7 RTL directories together (`-DGC_INTEGRATED_SUBSYSTEMS`) and verifies NVMe boot, multimodal Vision + DSPark decoding, thermal throttling, and `gc-golden` `.hex` vector accuracy across all 4 `gchiplet`s.

### `flow/` — Open-Source Physical Design & Interposer Tooling
* **`flow/fakeram/`**: Parameterized SRAM macro generator (`gen_fakeram.py`) emitting `.sv`, `.lib`, and `.lef` collateral for `GT2N 2nm` (`1.5 GHz`) and `ASAP7 7nm` (`1.0 GHz`).
* **`flow/scripts/`**: RTL linting (`lint_sv.sh`), synthesis/STA/P&R driver (`synth_and_pnr.py`), and binary GDSII v600 stream writer/parser (`gds_stream.py`).
* **`flow/designs/`**: Batch runner (`run_all_tiles.py`) executing `GT2N 2nm` and `ASAP7 7nm` flows across all leaf macros and `gc_gcore`.
* **`flow/interposer/`**: `3Dblox` 20-die CoWoS floorplan (`gchip_3dblox.json`), RDL router/GDSII builder (`build_interposer_gds.py`), and DRC/SI verifier (`check_interposer_drc.py`).

### `signoff/` — Consolidated Signoff Reports & GDSII Layouts
* **`signoff/REPORT.md`**: Master signoff summary across simulation, RTL, PPA, interposer DRC, and thermal/PDN.
* **`signoff/THERMAL_PDN_SIGNOFF.md`**: `55 × 52 mm` 3D thermal maps (`< 85 °C` HBM4) and `750 A` PDN IR-drop results.
* **`signoff/tiles/`**: `GT2N 2nm` vs. `ASAP7 7nm` PPA report (`TILE_PPA_SIGNOFF.md`) and 16 verified `.gds` leaf/`gcore` layouts.
* **`signoff/package/`**: Interposer DRC/SI report (`INTERPOSER_SIGNOFF.md`) and 20-die `gc_gchip_interposer.gds` (inspectable in KLayout).

### `.devcontainer/` — Reproducible EDA & Rust Container
Multi-arch (`arm64` / `amd64`) `Dockerfile` and `devcontainer.json` bundling **OpenROAD**, **Yosys**, **OpenSTA**, **LibreLane**, **SiliconCompiler + `lambdapdk`**, **KLayout**, **Verilator**, **Icarus Verilog**, and **Rust**. See [.devcontainer/README.md](.devcontainer/README.md).

---

## Quickstart

```bash
# 1. Run all Rust crates (architecture sim, golden oracle, USB4 host driver)
cargo test --workspace
cargo run --release -p gc-sim

# 2. Export golden .hex vectors and run the full integrated 4-gchiplet RTL regression
cargo run -q -p gc-golden -- --out-dir /tmp/gc_vecs_dv4
iverilog -g2012 -DGC_INTEGRATED_SUBSYSTEMS -I rtl/include -o /tmp/tb_gchip_top.vvp \
  rtl/mxu/*.sv rtl/attn/*.sv rtl/hc_sfu/*.sv rtl/mem_route/*.sv \
  rtl/host/*.sv rtl/chiplet/*.sv rtl/package/gc_gchip_top.sv dv/package/tb_gc_gchip_top.sv
vvp /tmp/tb_gchip_top.vvp

# 3. Regenerate 2nm/7nm tile GDSII and 20-die interposer GDSII + DRC checks
python3 flow/designs/run_all_tiles.py
python3 flow/interposer/build_interposer_gds.py && python3 flow/interposer/check_interposer_drc.py
```
