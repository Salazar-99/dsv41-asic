# `gchip` / `gbox` Open-Source ASIC DevContainer

All-in-one multi-architecture (`arm64` Apple Silicon & `amd64`) development container built on `hpretl/iic-osic-tools:latest` with every tool required to simulate, synthesize, place-and-route, and inspect the DeepSeek-V4.1 `gchip` / `gbox` ASIC:

* **Physical Design & Signoff:** OpenROAD, OpenSTA, Yosys, **LibreLane** (OpenLane 2), **SiliconCompiler + `lambdapdk`** (`GT2N` 2nm & `ASAP7` 7nm), **KLayout** (GUI + Python `pya`), Magic, Netgen
* **RTL Simulation:** Verilator, Icarus Verilog (`iverilog`/`vvp`), `cocotb`, GTKWave
* **Architecture & Host Stack:** Rust (`cargo`, `rustc`, `clippy`, `rustfmt`) for `gc-types`, `gc-sim`, `gc-golden`, and `gc-gbox-host`

---

## Quick Start

### Option A: Open in VS Code / Antigravity Dev Containers
1. Open `/Users/gerardosalazar/src/dsv41-asic`.
2. Run **Dev Containers: Reopen in Container**.
3. `postCreateCommand` automatically runs `gc-verify-env` to verify every tool.

### Option B: Build & Run Directly via Docker CLI
```bash
docker build -t gchip-asic-dev -f .devcontainer/Dockerfile .devcontainer
docker run --rm -it \
  -v "$(pwd):/workspaces/dsv41-asic" \
  -p 6080:6080 -p 8000:8000 \
  gchip-asic-dev
```

---

## Common Commands Inside the Container

```bash
# 1. Verify all EDA & Rust tools
gc-verify-env

# 2. Run Rust simulator, thermal/PDN solver, golden oracle & USB4 host tests
cargo test --workspace
cargo run --release -p gc-sim

# 3. Run full integrated 4-gchiplet RTL verification (Icarus or Verilator)
cargo run -q -p gc-golden -- --out-dir /tmp/gc_vecs_dv4
iverilog -g2012 -DGC_INTEGRATED_SUBSYSTEMS -I rtl/include -o /tmp/tb_gchip.vvp \
  rtl/mxu/*.sv rtl/attn/*.sv rtl/hc_sfu/*.sv rtl/mem_route/*.sv \
  rtl/host/*.sv rtl/chiplet/*.sv rtl/package/gc_gchip_top.sv dv/package/tb_gc_gchip_top.sv
vvp /tmp/tb_gchip.vvp

# 4. Run real Yosys + OpenROAD / SiliconCompiler synthesis & P&R (GT2N 2nm & ASAP7 7nm)
python3 flow/scripts/synth_and_pnr.py \
  --top gc_mxu --rtl rtl/mxu --pdk all --engine auto --out-dir /tmp/gc_pnr_mxu

# 5. Run LibreLane RTL-to-GDSII directly (in-container, no nested Docker needed)
librelane --version

# 6. Inspect 20-die CoWoS Interposer or 2nm gcore GDSII in KLayout (headless PNG or GUI)
xvfb-run -a klayout -zz -r /dev/null signoff/package/gc_gchip_interposer.gds
```
