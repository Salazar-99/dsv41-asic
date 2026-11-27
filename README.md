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
Before committing silicon area or trusting a single line of Verilog, a chip team needs fast software tools to size the architecture, define mathematical ground truth, and emulate the host driver. All four crates are `std`-only (zero external dependencies) so they compile offline in under a second:

* **`crates/gc-types` (The Shared Language Between Software and Silicon):** Defines the exact bit-level number formats (`E2M1` 4-bit FP4, `E4M3` 8-bit FP8, `E8M0` shared power-of-2 block scales, `BF16`), hardware size profiles (`gchip-full` vs. `gchip-tiny`), `BAR0` register addresses, and 64-byte ring descriptors. It exists so the Rust simulator, golden oracle, host driver, and SystemVerilog (`gc_pkg.sv`) never drift out of sync on a single bit width.
* **`crates/gc-sim` (Upfront Physics, Speed & Thermal Proof):** A cycle-accurate architectural simulator modeling `gchip`'s `16× HBM4` / `HBM3e` bank groups (including row conflicts and `tRFC` refresh stalls), `128 MB` pinned SRAM hits, `2nm`/`5nm`/`7nm` area/power scaling, a 3D finite-volume thermal solver, and a `750 A` PDN IR-drop analyzer. It is needed to prove that the chip will actually hit its `tok/s` targets, fit inside a `120V` household outlet, and keep HBM4 safely below its `85 °C` JEDEC ceiling before building hardware.
* **`crates/gc-golden` (The Mathematical Ground Truth):** A pure-Rust CPU reference implementation of every DeepSeek-V4.1-Flash math kernel plus a full `gchip-tiny` 4-`gchiplet` inference loop. It exports deterministic `$readmemh` `.hex` test vectors and Verilator `DPI-C` bindings so every hardware module can be automatically checked against known-good math (`cos_sim >= 0.9995`, zero `NaN`s) right on a laptop CPU—no GPUs or `520 GB` checkpoint required.
* **`crates/gc-gbox-host` (The Laptop-Side USB4 Driver):** Implements the software half of `gbox`—probing `gchiplet 0` over `BAR0` MMIO, kicking off the NVMe checkpoint cold boot, toggling `Eco`/`Turbo` power modes, submitting prompt descriptors, and draining accepted token batches from `TOK_RING`. It also provides a mock bus and `DPI-C` hooks so software and RTL can be co-tested together.

### `rtl/` — Synthesizable SystemVerilog-2012 Hardware
This is the actual chip design, written with the `gc_` prefix and parameterized so the exact same Verilog runs at full production width (`gchip-full`) or shrinks cleanly for fast multi-die simulation (`gchip-tiny`):

* **`rtl/include/gc_pkg.sv` (The Frozen Wire Contract):** Holds every packed struct, enum, UCIe flit format, and `BAR0` register offset shared across all hardware blocks. Freezing this single header upfront ensures independently built modules plug together cleanly with zero bus mismatches.
* **`rtl/mxu/` (The Tri-Mode Math Engine):** Contains `gc_mxu` (our `16×32×32` block-scaled Tensor Core) and `gc_quant_fp8_b32` (dynamic activation quantizer). It is needed because DeepSeek-V4.1-Flash mixes three precisions in the same forward pass—`MXFP4` (`E2M1`) for the 384 routed MoE experts, `FP8` (`E4M3`) for dense MLA and shared experts, and `BF16` for the Vision Tower and router gates—so unifying all three into one `E8M0` block-32 datapath avoids wasting silicon on separate matrix units.
* **`rtl/attn/` (1M-Context Sparse Attention & KV Compression):** Contains `gc_attn_kv`, `gc_kv_fp4_codec`, `gc_sparse_indexer_topk`, and `gc_online_softmax_sink`. Long-context inference normally chokes on KV-cache memory size and attention scans; these blocks compress/decompress KV entries to 4-bit FP4 inline, use a ReLU Sparse Indexer + hardware Top-K selector to attend only to the most relevant context blocks, and handle both causal `attn_sink` LLM attention and dense non-causal Vision attention.
* **`rtl/hc_sfu/` (Stationary Residual Highway & Non-Linear Math):** Contains `gc_highway_sram`, `gc_sinkhorn_mix`, `gc_vector_sfu`, and `gc_hc_sfu`. DeepSeek-V4.1 replaces simple residual adds with 4-stream Hyper-Connections mixed via iterative Sinkhorn-Knopp normalization—a painful memory bottleneck on GPUs. Keeping the 4-stream state permanently inside ping-pong on-chip SRAM right next to dedicated Sinkhorn, RMSNorm, SwiGLU, `GELU`, and 1D/2D RoPE pipelines eliminates off-chip residual traffic entirely.
* **`rtl/mem_route/` (Smart Routing, Engram Memory & Power Control):** Contains `gc_moe_vl_router`, `gc_engram_hash_agu`, `gc_vision_unfold_throttle`, and `gc_mem_route`. These blocks solve the irregular control and memory patterns that stall GPUs: picking Top-6 experts straight from pinned SRAM (automatically swapping `bias` → `bias_vl` on image tokens), computing 64-bit prime-modulo addresses to gather sparse FP8 Engram rows from HBM4, unfolding `3×3` vision patches, and rate-limiting HBM bursts so `gbox` can run silently in `300 W` Eco mode.
* **`rtl/host/` (The `gbox` USB4 / PCIe Front Door):** Contains `gc_gbox_host_if`, instantiated on `gchiplet 0`. It bridges the outside world (your laptop over USB4 and the internal Gen5 NVMe boot SSDs) into `gchip` via standard AXI4-Lite `BAR0` registers, 64-byte DMA ring buffers, MSI-X interrupts, and an automatic `85.0 °C` thermal safety trip that throttles `Turbo` down to `Eco` if HBM ever gets hot.
* **`rtl/chiplet/` (Tile Integration, Die-to-Die Fabric & Hardwired Brain):** Contains `gc_gcore` (one complete compute tile), `gc_ucie_mesh_ep` (the 2×2 die-to-die router that performs pipelined BF16 Reduce-Scatter/All-Gather across chiplets in nanoseconds), `gc_layer_fsm` (the zero-ISA hardwired state machine that sequences Vision, Backbone, DSPark drafting, and KV rollback without a CPU or instruction cache), and `gc_gchiplet_top` (one complete 2nm compute die).
* **`rtl/package/` (The Full 4-`gchiplet` `gchip` Superchip):** Contains `gc_gchip_top.sv`, which wires four identical `gc_gchiplet_top` dies (`rank 0..3`) into a 2×2 UCIe mesh separated by 1-cycle interposer flight-time register slices, exposing `gchiplet 0`'s host interface and all four HBM4 memory channels as one unified processor.

### `dv/` — Design Verification Testbenches
In silicon, bugs cannot be patched after tapeout, so every RTL subsystem has a dedicated self-checking testbench (`dv/mxu/`, `dv/attn/`, `dv/hc_sfu/`, `dv/mem_route/`, `dv/host/`, `dv/chiplet/`, and `dv/pkg_smoke_tb.sv`) that stresses edge cases, saturation bounds, and random `ready`/`valid` backpressure stalls. At the top sits **`dv/package/tb_gc_gchip_top.sv`**, which compiles all 7 RTL directories together (`-DGC_INTEGRATED_SUBSYSTEMS`) to prove that all 4 `gchiplet`s boot from NVMe, process multimodal Vision + DSPark speculative decode in lockstep, throttle safely at `85 °C`, and match `gc-golden`'s `.hex` vectors end-to-end.

### `flow/` — Open-Source Physical Design & Interposer Tooling
RTL alone is just logic; `flow/` turns that Verilog into physical silicon footprints, GHz timing reports, and manufacturable GDSII polygon layouts:
* **`flow/fakeram/`**: Open-source PDKs don't ship compiled 2nm/7nm SRAM bitcells, so `gen_fakeram.py` generates realistic `1-cycle` behavioral Verilog (`.sv`), timing/power Liberty models (`.lib`), and physical footprints (`.lef`) for all four on-chip SRAM classes (`128 MB/die`) at both `GT2N 2nm` and `ASAP7 7nm`.
* **`flow/scripts/`**: Houses `lint_sv.sh` (fast SV-2012 lint), `synth_and_pnr.py` (emits Yosys/OpenROAD/OpenSTA scripts and runs structural synthesis, STA, and GDSII generation for 2nm & 7nm), and `gds_stream.py` (a pure-Python binary GDSII v600 stream writer and strict round-trip parser).
* **`flow/designs/`**: Contains `run_all_tiles.py`, the batch automation script that synthesizes and signs off every leaf block plus the full `gc_gcore` tile on both `GT2N 2nm` (`1.5 GHz`) and `ASAP7 7nm` (`1.0 GHz`) so you can compare both nodes side-by-side.
* **`flow/interposer/`**: Holds the `3Dblox` 20-die CoWoS physical floorplan (`gchip_3dblox.json`), the RDL router/GDSII builder (`build_interposer_gds.py`), and the DRC + signal-integrity checker (`check_interposer_drc.py`). This is needed to prove all 4 `gchiplet`s and 16 HBM4 stacks actually fit on a `55 × 52 mm` interposer with zero overlaps, clean `40 µm` microbump pitch, and sub-`25 ps/mm` shoreline trace delays.

### `signoff/` — Consolidated Reports & GDSII Layouts
The final engineering deliverables produced by the verification, synthesis, interposer, and thermal flows—everything you would hand to an investor, foundry reviewer, or layout viewer like KLayout:
* **`signoff/REPORT.md`**: The master executive signoff table pulling together every Rust test, RTL regression, timing slack, DRC count, and thermal margin in one place.
* **`signoff/THERMAL_PDN_SIGNOFF.md`**: Full `55 × 52 mm` 3D thermal maps (`Sleep`, `Eco`, `Turbo` burst & steady-state) and `750 A` PDN droop analysis proving HBM4 stays well below `85 °C` and core voltage droop stays within `5%`.
* **`signoff/tiles/`**: Side-by-side `GT2N 2nm` vs. `ASAP7 7nm` PPA report (`TILE_PPA_SIGNOFF.md`) alongside 16 verified binary `.gds` files for the leaf macros and `gc_gcore` tile.
* **`signoff/package/`**: Interposer DRC/SI signoff report (`INTERPOSER_SIGNOFF.md`) and the hierarchical 20-die **`gc_gchip_interposer.gds`** layout ready to inspect in KLayout.

### `.devcontainer/` — Reproducible EDA & Rust Container
Open-source chip tools are notoriously painful to compile by hand on macOS. `.devcontainer/` provides a turnkey, multi-arch (`arm64` Apple Silicon & `amd64`) Docker environment built on `hpretl/iic-osic-tools` with **OpenROAD**, **Yosys**, **OpenSTA**, **LibreLane**, **SiliconCompiler + `lambdapdk`**, **KLayout**, **Verilator**, **Icarus Verilog**, and **Rust** pre-wired and ready to run. See [.devcontainer/README.md](.devcontainer/README.md).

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
