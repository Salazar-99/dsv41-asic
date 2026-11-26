#!/usr/bin/env python3
"""
gen_fakeram.py — Parameterized FakeRAM SRAM Macro Collateral Generator
for gchiplet (DeepSeek-V4.1-Flash ASIC) targeting GT2N (2nm GAAFET @ 1.5 GHz)
and ASAP7 (7nm FinFET @ 1.0 GHz).

Pure Python 3 stdlib (zero external dependencies).

Generates for each SRAM class:
  - <macro>.sv   : Synthesizable SystemVerilog-2012 behavioral model
                   (strictly 1-cycle synchronous read latency per SPEC.md)
  - <macro>.lib  : Valid Synopsys Liberty (.lib) NLDM timing & power model
  - <macro>.lef  : Valid LEF 5.8 physical macro geometry (MACRO/SIZE/PIN/OBS)
  - <macro>.json : Structured PPA & geometry metadata for synth_and_pnr.py

Supported gchiplet SRAM classes (SPEC.md Section 6A — 128 MB per gchiplet):
  1. sram_router_gate : 39.0 MB/die (78 x 512 KB, 1RW, 8192 x 512b)
  2. sram_markov      : 17.0 MB/die (68 x 256 KB, 1RW, 4096 x 512b)
  3. sram_hc_highway  :  8.0 MB/die (32 x 256 KB, 1R1W, 4096 x 512b)
  4. sram_gcore_buf   : 64.0 MB/die (256 x 256 KB = 2 MB/gcore x 32, 1R1W, 4096 x 512b)
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple


# =============================================================================
# 1. PDK Physical & Electrical Technology Models (GT2N 2nm vs ASAP7 7nm)
# =============================================================================

@dataclass(frozen=True)
class SramPdkTech:
    pdk_id: str
    display_name: str
    node_nm: int
    clock_ghz: float
    clock_period_ps: float
    vdd_v: float
    temp_c: float
    bitcell_area_um2: float        # 6T HD bitcell area (0.0175 um^2 @ 2nm, 0.032 um^2 @ 7nm)
    array_efficiency: float        # Bitcell array area / total macro area (periphery overhead)
    dual_port_area_factor: float   # 1R1W (8T/pseudo-DP) area multiplier vs 1RW (6T)
    base_access_ps: float          # Base clk->q delay for small macro
    depth_delay_coeff_ps: float    # Delay scaling with sqrt(depth / 1024)
    width_delay_coeff_ps: float    # Delay scaling with log2(width / 64)
    setup_ps: float                # Address/data setup time
    hold_ps: float                 # Address/data hold time
    slew_out_ps: float             # Nominal output transition time
    pin_cap_pf: float              # Input pin capacitance (pF)
    clk_cap_pf: float              # Clock pin capacitance (pF)
    leakage_nw_per_bit: float      # Leakage power per bit at nominal corner (nW/bit)
    read_pj_per_bit: float         # Dynamic read energy per accessed bit (pJ/bit)
    write_pj_per_bit: float        # Dynamic write energy per accessed bit (pJ/bit)
    clk_pj_per_toggle: float       # Clock tree dynamic energy per cycle (pJ)
    mfg_grid_um: float             # Manufacturing grid snapping (um)
    pin_layer: str                 # Signal pin metal layer
    power_layer: str               # Power/ground ring metal layer
    obs_layers: Tuple[str, ...]    # Obstructed metal layers inside macro
    pin_width_um: float            # Signal pin geometry width (um)
    pin_pitch_um: float            # Minimum pin spacing pitch (um)


PDK_TECHS: Dict[str, SramPdkTech] = {
    "gt2n_2nm": SramPdkTech(
        pdk_id="gt2n_2nm",
        display_name="GT2N 2nm GAAFET (gt2_6t_w31_lvt)",
        node_nm=2,
        clock_ghz=1.5,
        clock_period_ps=667.0,
        vdd_v=0.72,
        temp_c=85.0,
        bitcell_area_um2=0.0175,
        array_efficiency=0.62,
        dual_port_area_factor=1.18,
        base_access_ps=210.0,
        depth_delay_coeff_ps=42.0,
        width_delay_coeff_ps=14.0,
        setup_ps=62.0,
        hold_ps=22.0,
        slew_out_ps=24.0,
        pin_cap_pf=0.0018,
        clk_cap_pf=0.0180,
        leakage_nw_per_bit=0.28,
        read_pj_per_bit=0.075,
        write_pj_per_bit=0.095,
        clk_pj_per_toggle=0.45,
        mfg_grid_um=0.010,
        pin_layer="M3",
        power_layer="M4",
        obs_layers=("M1", "M2", "M3", "M4"),
        pin_width_um=0.040,
        pin_pitch_um=0.120,
    ),
    "asap7_7nm": SramPdkTech(
        pdk_id="asap7_7nm",
        display_name="ASAP7 7nm FinFET (asap7sc7p5t)",
        node_nm=7,
        clock_ghz=1.0,
        clock_period_ps=1000.0,
        vdd_v=0.85,
        temp_c=85.0,
        bitcell_area_um2=0.0320,
        array_efficiency=0.60,
        dual_port_area_factor=1.20,
        base_access_ps=340.0,
        depth_delay_coeff_ps=68.0,
        width_delay_coeff_ps=22.0,
        setup_ps=92.0,
        hold_ps=34.0,
        slew_out_ps=38.0,
        pin_cap_pf=0.0032,
        clk_cap_pf=0.0320,
        leakage_nw_per_bit=0.52,
        read_pj_per_bit=0.145,
        write_pj_per_bit=0.185,
        clk_pj_per_toggle=0.92,
        mfg_grid_um=0.009,
        pin_layer="M3",
        power_layer="M4",
        obs_layers=("M1", "M2", "M3", "M4"),
        pin_width_um=0.072,
        pin_pitch_um=0.180,
    ),
}


# =============================================================================
# 2. gchiplet SRAM Macro Class Catalog (SPEC.md Section 6A)
# =============================================================================

@dataclass(frozen=True)
class SramClassSpec:
    sram_class: str
    description: str
    ports: str                    # "1rw" or "1r1w"
    full_depth: int               # Words per macro bank in gchip-full
    full_width: int               # Bits per word in gchip-full
    full_instances_per_die: int   # Bank instances per gchiplet (sum = 128 MB)
    tiny_depth: int               # Compact simulation depth for gchip-tiny
    tiny_width: int               # Compact simulation width for gchip-tiny
    tiny_instances_per_die: int
    aspect_ratio: float           # Target width / height ratio of macro


SRAM_CLASSES: Dict[str, SramClassSpec] = {
    "sram_router_gate": SramClassSpec(
        sram_class="sram_router_gate",
        description="40-Layer Pinned MoE Router Gates (39.0 MB/gchiplet: gate.weight BF16 + bias/bias_vl FP32)",
        ports="1rw",
        full_depth=8192,
        full_width=512,
        full_instances_per_die=78,     # 78 * 512 KB = 39.0 MB exact
        tiny_depth=256,
        tiny_width=64,
        tiny_instances_per_die=4,
        aspect_ratio=1.25,
    ),
    "sram_markov": SramClassSpec(
        sram_class="sram_markov",
        description="DSPark Markov Embed, Markov Head Shard & Confidence Head (17.0 MB/gchiplet)",
        ports="1rw",
        full_depth=4096,
        full_width=512,
        full_instances_per_die=68,     # 68 * 256 KB = 17.0 MB exact
        tiny_depth=256,
        tiny_width=64,
        tiny_instances_per_die=2,
        aspect_ratio=1.15,
    ),
    "sram_hc_highway": SramClassSpec(
        sram_class="sram_hc_highway",
        description="Stationary 4-Stream Hyper-Connection Highway Ping-Pong + Sinkhorn/RoPE LUTs (8.0 MB/gchiplet)",
        ports="1r1w",
        full_depth=4096,
        full_width=512,
        full_instances_per_die=32,     # 32 * 256 KB = 8.0 MB exact
        tiny_depth=256,
        tiny_width=64,
        tiny_instances_per_die=2,
        aspect_ratio=1.35,
    ),
    "sram_gcore_buf": SramClassSpec(
        sram_class="sram_gcore_buf",
        description="Distributed gcore Double-Buffers (64.0 MB/gchiplet = 2.0 MB x 32 gcores)",
        ports="1r1w",
        full_depth=4096,
        full_width=512,
        full_instances_per_die=256,    # 256 * 256 KB = 64.0 MB exact (8 banks per gcore)
        tiny_depth=256,
        tiny_width=64,
        tiny_instances_per_die=8,
        aspect_ratio=1.20,
    ),
}


@dataclass
class SramMacroMetrics:
    macro_name: str
    sram_class: str
    pdk: str
    profile: str
    ports: str
    depth: int
    width: int
    addr_width: int
    wmask_width: int
    capacity_bits: int
    capacity_bytes: int
    capacity_kb: float
    instances_per_die: int
    total_die_sram_mb: float
    bitcell_area_um2: float
    width_um: float
    height_um: float
    area_um2: float
    area_mm2: float
    total_die_area_mm2: float
    clock_ghz: float
    clock_period_ps: float
    vdd_v: float
    t_access_ps: float
    t_setup_ps: float
    t_hold_ps: float
    timing_slack_ps: float
    read_energy_pj: float
    write_energy_pj: float
    clk_energy_pj: float
    leakage_nw: float
    leakage_mw: float
    sv_path: str
    lib_path: str
    lef_path: str


def _snap(val: float, grid: float) -> float:
    return round(math.ceil(val / grid) * grid, 4)


def compute_macro_metrics(
    spec: SramClassSpec,
    tech: SramPdkTech,
    profile: str = "full",
    depth_override: Optional[int] = None,
    width_override: Optional[int] = None,
    ports_override: Optional[str] = None,
    macro_name_override: Optional[str] = None,
    sv_path: str = "",
    lib_path: str = "",
    lef_path: str = "",
) -> SramMacroMetrics:
    depth = depth_override if depth_override is not None else (
        spec.full_depth if profile == "full" else spec.tiny_depth
    )
    width = width_override if width_override is not None else (
        spec.full_width if profile == "full" else spec.tiny_width
    )
    ports = ports_override if ports_override is not None else spec.ports
    instances = spec.full_instances_per_die if profile == "full" else spec.tiny_instances_per_die

    if depth < 2 or (depth & (depth - 1)) != 0:
        # Allow arbitrary depth >= 2, compute exact ceil(log2(depth))
        addr_w = max(1, math.ceil(math.log2(max(2, depth))))
    else:
        addr_w = int(math.log2(depth))

    wmask_w = max(1, (width + 7) // 8)
    cap_bits = depth * width
    cap_bytes = cap_bits // 8
    cap_kb = cap_bytes / 1024.0
    total_die_mb = (cap_bytes * instances) / (1024.0 * 1024.0)

    port_area_mult = tech.dual_port_area_factor if ports == "1r1w" else 1.0
    # Effective area includes bitcell array + decoder/sense-amp/BIST periphery
    # Add small fixed periphery floor (120 um^2 @ 2nm, 220 um^2 @ 7nm) for tiny macros
    periph_floor = 120.0 if tech.node_nm <= 3 else 220.0
    raw_area_um2 = (cap_bits * tech.bitcell_area_um2 * port_area_mult) / tech.array_efficiency + periph_floor

    # Ensure macro perimeter can physically accommodate all signal pins cleanly
    n_pins = (addr_w + 2 * width + wmask_w + 4) if ports == "1rw" else (2 * addr_w + 2 * width + wmask_w + 5)
    min_perim_um = (n_pins * tech.pin_pitch_um) * 1.15
    raw_h = math.sqrt(raw_area_um2 / spec.aspect_ratio)
    raw_w = raw_h * spec.aspect_ratio
    if 2.0 * (raw_w + raw_h) < min_perim_um:
        scale = min_perim_um / (2.0 * (raw_w + raw_h))
        raw_w *= scale
        raw_h *= scale

    width_um = _snap(raw_w, tech.mfg_grid_um * 10.0)
    height_um = _snap(raw_h, tech.mfg_grid_um * 10.0)
    area_um2 = round(width_um * height_um, 4)
    area_mm2 = area_um2 / 1e6
    total_die_area_mm2 = area_mm2 * instances

    # Timing model: scales cleanly with depth (bitline RC) and width (wordline RC)
    depth_term = math.sqrt(max(depth, 64) / 1024.0)
    width_term = max(0.0, math.log2(max(width, 32) / 64.0))
    port_delay_mult = 1.06 if ports == "1r1w" else 1.0
    t_access_ps = round(
        (tech.base_access_ps + tech.depth_delay_coeff_ps * depth_term + tech.width_delay_coeff_ps * width_term)
        * port_delay_mult,
        2,
    )
    t_setup_ps = round(tech.setup_ps * (1.0 + 0.04 * width_term), 2)
    t_hold_ps = round(tech.hold_ps, 2)
    # Internal timing margin inside single-cycle clock period (allowing ~20% external logic/wire)
    timing_slack_ps = round(tech.clock_period_ps - (t_access_ps + t_setup_ps), 2)

    # Power/Energy model
    # Wordline + bitline capacitive scaling with sqrt(depth)
    bl_factor = 0.65 + 0.35 * math.sqrt(max(depth, 256) / 4096.0)
    read_energy_pj = round(width * tech.read_pj_per_bit * bl_factor * port_delay_mult, 4)
    write_energy_pj = round(width * tech.write_pj_per_bit * bl_factor * port_delay_mult, 4)
    clk_energy_pj = round(tech.clk_pj_per_toggle * (0.5 + 0.5 * math.sqrt(cap_bits / (256 * 1024 * 8))), 4)
    leakage_nw = round(cap_bits * tech.leakage_nw_per_bit * port_area_mult, 2)
    leakage_mw = round(leakage_nw / 1e6, 6)

    macro_name = macro_name_override or f"{spec.sram_class}_{tech.pdk_id}_{depth}x{width}"

    return SramMacroMetrics(
        macro_name=macro_name,
        sram_class=spec.sram_class,
        pdk=tech.pdk_id,
        profile=profile,
        ports=ports,
        depth=depth,
        width=width,
        addr_width=addr_w,
        wmask_width=wmask_w,
        capacity_bits=cap_bits,
        capacity_bytes=cap_bytes,
        capacity_kb=round(cap_kb, 3),
        instances_per_die=instances,
        total_die_sram_mb=round(total_die_mb, 4),
        bitcell_area_um2=tech.bitcell_area_um2,
        width_um=width_um,
        height_um=height_um,
        area_um2=area_um2,
        area_mm2=round(area_mm2, 6),
        total_die_area_mm2=round(total_die_area_mm2, 4),
        clock_ghz=tech.clock_ghz,
        clock_period_ps=tech.clock_period_ps,
        vdd_v=tech.vdd_v,
        t_access_ps=t_access_ps,
        t_setup_ps=t_setup_ps,
        t_hold_ps=t_hold_ps,
        timing_slack_ps=timing_slack_ps,
        read_energy_pj=read_energy_pj,
        write_energy_pj=write_energy_pj,
        clk_energy_pj=clk_energy_pj,
        leakage_nw=leakage_nw,
        leakage_mw=leakage_mw,
        sv_path=sv_path,
        lib_path=lib_path,
        lef_path=lef_path,
    )


# =============================================================================
# 3. Synthesizable SystemVerilog-2012 Behavioral Model Emitter (1-cycle read)
# =============================================================================

def render_sv(m: SramMacroMetrics, spec: SramClassSpec) -> str:
    """Emit synthesizable SystemVerilog-2012 SRAM with strictly 1-cycle sync read."""
    if m.ports == "1rw":
        return f"""// SPDX-License-Identifier: Apache-2.0
// Auto-generated by flow/fakeram/gen_fakeram.py
// Macro   : {m.macro_name}
// Class   : {m.sram_class} ({spec.description})
// PDK     : {m.pdk} ({m.clock_ghz:.2f} GHz / {m.clock_period_ps:.0f} ps, {m.bitcell_area_um2:.4f} um^2/bit)
// Geometry: {m.depth} words x {m.width} bits ({m.capacity_kb:.1f} KB), {m.width_um:.3f} x {m.height_um:.3f} um
// Latency : Strictly 1-cycle synchronous read (SPEC.md Section 4.2)

`timescale 1ns/1ps

module {m.macro_name} #(
  parameter int unsigned DEPTH   = {m.depth},
  parameter int unsigned DATA_W  = {m.width},
  parameter int unsigned ADDR_W  = {m.addr_width},
  parameter int unsigned WMASK_W = {m.wmask_width}
) (
  input  logic               clk,
  input  logic               rst_n,
  input  logic               ce_i,
  input  logic               we_i,
  input  logic [WMASK_W-1:0] wmask_i,
  input  logic [ADDR_W-1:0]  addr_i,
  input  logic [DATA_W-1:0]  wdata_i,
  output logic [DATA_W-1:0]  rdata_o,
  output logic               rvalid_o
);

  // Synthesizable SRAM storage array (mapped to hard macro in P&R)
  logic [DATA_W-1:0] mem [0:DEPTH-1];
  logic [DATA_W-1:0] rdata_q;
  logic              rvalid_q;

  integer b;

  // Strictly 1-cycle synchronous read / write-mask write
  always_ff @(posedge clk) begin
    if (!rst_n) begin
      rdata_q  <= {{DATA_W{{1'b0}}}};
      rvalid_q <= 1'b0;
    end else begin
      rvalid_q <= 1'b0;
      if (ce_i) begin
        if (we_i) begin
          for (b = 0; b < WMASK_W; b = b + 1) begin
            if (wmask_i[b]) begin
              mem[addr_i][b*8 +: 8] <= wdata_i[b*8 +: 8];
            end
          end
        end else begin
          rdata_q  <= mem[addr_i];
          rvalid_q <= 1'b1;
        end
      end
    end
  end

  assign rdata_o  = rdata_q;
  assign rvalid_o = rvalid_q;

endmodule
"""
    else:
        # 1R1W pseudo-dual-port (simultaneous 1 read + 1 write, 1-cycle read latency)
        return f"""// SPDX-License-Identifier: Apache-2.0
// Auto-generated by flow/fakeram/gen_fakeram.py
// Macro   : {m.macro_name}
// Class   : {m.sram_class} ({spec.description})
// PDK     : {m.pdk} ({m.clock_ghz:.2f} GHz / {m.clock_period_ps:.0f} ps, {m.bitcell_area_um2:.4f} um^2/bit)
// Geometry: {m.depth} words x {m.width} bits ({m.capacity_kb:.1f} KB, 1R1W), {m.width_um:.3f} x {m.height_um:.3f} um
// Latency : Strictly 1-cycle synchronous read (SPEC.md Section 4.2)

`timescale 1ns/1ps

module {m.macro_name} #(
  parameter int unsigned DEPTH   = {m.depth},
  parameter int unsigned DATA_W  = {m.width},
  parameter int unsigned ADDR_W  = {m.addr_width},
  parameter int unsigned WMASK_W = {m.wmask_width}
) (
  input  logic               clk,
  input  logic               rst_n,
  // Read Port (strictly 1-cycle synchronous latency)
  input  logic               re_i,
  input  logic [ADDR_W-1:0]  raddr_i,
  output logic [DATA_W-1:0]  rdata_o,
  output logic               rvalid_o,
  // Write Port (byte-masked synchronous write)
  input  logic               we_i,
  input  logic [WMASK_W-1:0] wmask_i,
  input  logic [ADDR_W-1:0]  waddr_i,
  input  logic [DATA_W-1:0]  wdata_i
);

  // Synthesizable 1R1W SRAM storage array (mapped to hard macro in P&R)
  logic [DATA_W-1:0] mem [0:DEPTH-1];
  logic [DATA_W-1:0] rdata_q;
  logic              rvalid_q;

  integer b;

  always_ff @(posedge clk) begin
    if (!rst_n) begin
      rdata_q  <= {{DATA_W{{1'b0}}}};
      rvalid_q <= 1'b0;
    end else begin
      // Synchronous write port
      if (we_i) begin
        for (b = 0; b < WMASK_W; b = b + 1) begin
          if (wmask_i[b]) begin
            mem[waddr_i][b*8 +: 8] <= wdata_i[b*8 +: 8];
          end
        end
      end
      // Synchronous 1-cycle read port (read-first semantics on same-cycle collision)
      if (re_i) begin
        rdata_q  <= mem[raddr_i];
        rvalid_q <= 1'b1;
      end else begin
        rvalid_q <= 1'b0;
      end
    end
  end

  assign rdata_o  = rdata_q;
  assign rvalid_o = rvalid_q;

endmodule
"""


# =============================================================================
# 4. Synopsys Liberty (.lib) Timing & Power Model Emitter
# =============================================================================

def _format_3x3_table(base: float, slew_step: float, load_step: float) -> str:
    rows = []
    for i in range(3):
        vals = [f"{base + i * slew_step + j * load_step:.3f}" for j in range(3)]
        rows.append(f'"{", ".join(vals)}"')
    return ", \\\n          ".join(rows)


def _format_2x2_table(base: float, step_i: float, step_j: float) -> str:
    rows = []
    for i in range(2):
        vals = [f"{base + i * step_i + j * step_j:.3f}" for j in range(2)]
        rows.append(f'"{", ".join(vals)}"')
    return ", \\\n          ".join(rows)


def _render_input_timing(setup_ps: float, hold_ps: float, indent: str = "      ") -> str:
    s_tbl = _format_2x2_table(setup_ps, 4.0, 3.0)
    h_tbl = _format_2x2_table(hold_ps, 2.0, 1.5)
    return f"""{indent}timing() {{
{indent}  related_pin : "clk";
{indent}  timing_type : setup_rising;
{indent}  rise_constraint(sram_constraint_2x2) {{
{indent}    values( \\
          {s_tbl} );
{indent}  }}
{indent}  fall_constraint(sram_constraint_2x2) {{
{indent}    values( \\
          {s_tbl} );
{indent}  }}
{indent}}}
{indent}timing() {{
{indent}  related_pin : "clk";
{indent}  timing_type : hold_rising;
{indent}  rise_constraint(sram_constraint_2x2) {{
{indent}    values( \\
          {h_tbl} );
{indent}  }}
{indent}  fall_constraint(sram_constraint_2x2) {{
{indent}    values( \\
          {h_tbl} );
{indent}  }}
{indent}}}"""


def _render_output_timing(access_ps: float, slew_ps: float, indent: str = "      ") -> str:
    d_tbl = _format_3x3_table(access_ps, 6.0, 11.0)
    t_tbl = _format_3x3_table(slew_ps, 3.5, 9.5)
    return f"""{indent}timing() {{
{indent}  related_pin : "clk";
{indent}  timing_type : rising_edge;
{indent}  timing_sense : non_unate;
{indent}  cell_rise(sram_delay_3x3) {{
{indent}    values( \\
          {d_tbl} );
{indent}  }}
{indent}  cell_fall(sram_delay_3x3) {{
{indent}    values( \\
          {d_tbl} );
{indent}  }}
{indent}  rise_transition(sram_delay_3x3) {{
{indent}    values( \\
          {t_tbl} );
{indent}  }}
{indent}  fall_transition(sram_delay_3x3) {{
{indent}    values( \\
          {t_tbl} );
{indent}  }}
{indent}}}"""


def render_lib(m: SramMacroMetrics, tech: SramPdkTech) -> str:
    """Emit valid Synopsys Liberty (.lib) file with NLDM timing & power models."""
    lib_name = f"{m.macro_name}_lib"
    # Energy in pJ per transition (Liberty energy unit when time=1ps, power=1nW => 1e-21 J;
    # or standard 1pJ when power=1mW and time=1ns; here we define energy explicitly in pJ via
    # standard OpenROAD convention: time_unit=1ps, voltage_unit=1V, current_unit=1mA => 1mW*1ps = 1fJ;
    # 1 pJ = 1000 fJ. We record both Liberty power tables in fJ and comment the exact pJ/access.)
    read_fj_per_bit = (m.read_energy_pj * 1000.0) / max(1, m.width)
    write_fj_per_bit = (m.write_energy_pj * 1000.0) / max(1, m.width)
    clk_fj = m.clk_energy_pj * 1000.0
    in_pwr_fj = round(write_fj_per_bit * 0.5, 3)
    out_pwr_fj = round(read_fj_per_bit, 3)

    in_timing = _render_input_timing(m.t_setup_ps, m.t_hold_ps)
    out_timing = _render_output_timing(m.t_access_ps, tech.slew_out_ps)
    ctrl_timing = _render_input_timing(m.t_setup_ps * 0.92, m.t_hold_ps)

    if m.ports == "1rw":
        bus_types = f"""  type (addr_bus) {{
    base_type : array;
    data_type : bit;
    bit_width : {m.addr_width};
    bit_from  : {m.addr_width - 1};
    bit_to    : 0;
    downto    : true;
  }}
  type (data_bus) {{
    base_type : array;
    data_type : bit;
    bit_width : {m.width};
    bit_from  : {m.width - 1};
    bit_to    : 0;
    downto    : true;
  }}
  type (wmask_bus) {{
    base_type : array;
    data_type : bit;
    bit_width : {m.wmask_width};
    bit_from  : {m.wmask_width - 1};
    bit_to    : 0;
    downto    : true;
  }}"""
        port_defs = f"""    pin(ce_i) {{
      direction : input;
      capacitance : {tech.pin_cap_pf:.4f};
      related_power_pin : VDD;
      related_ground_pin : VSS;
{ctrl_timing}
    }}
    pin(we_i) {{
      direction : input;
      capacitance : {tech.pin_cap_pf:.4f};
      related_power_pin : VDD;
      related_ground_pin : VSS;
{ctrl_timing}
    }}
    bus(addr_i) {{
      bus_type : addr_bus;
      direction : input;
      capacitance : {tech.pin_cap_pf:.4f};
      related_power_pin : VDD;
      related_ground_pin : VSS;
{in_timing}
    }}
    bus(wmask_i) {{
      bus_type : wmask_bus;
      direction : input;
      capacitance : {tech.pin_cap_pf:.4f};
      related_power_pin : VDD;
      related_ground_pin : VSS;
{in_timing}
    }}
    bus(wdata_i) {{
      bus_type : data_bus;
      direction : input;
      capacitance : {tech.pin_cap_pf:.4f};
      related_power_pin : VDD;
      related_ground_pin : VSS;
      internal_power() {{
        related_pin : "clk";
        when : "ce_i & we_i";
        rise_power(scalar) {{ values("{in_pwr_fj:.3f}"); }}
        fall_power(scalar) {{ values("{in_pwr_fj:.3f}"); }}
      }}
{in_timing}
    }}
    bus(rdata_o) {{
      bus_type : data_bus;
      direction : output;
      max_capacitance : 0.1500;
      related_power_pin : VDD;
      related_ground_pin : VSS;
      internal_power() {{
        related_pin : "clk";
        when : "ce_i & !we_i";
        rise_power(scalar) {{ values("{out_pwr_fj:.3f}"); }}
        fall_power(scalar) {{ values("{out_pwr_fj:.3f}"); }}
      }}
{out_timing}
    }}"""
    else:
        bus_types = f"""  type (addr_bus) {{
    base_type : array;
    data_type : bit;
    bit_width : {m.addr_width};
    bit_from  : {m.addr_width - 1};
    bit_to    : 0;
    downto    : true;
  }}
  type (data_bus) {{
    base_type : array;
    data_type : bit;
    bit_width : {m.width};
    bit_from  : {m.width - 1};
    bit_to    : 0;
    downto    : true;
  }}
  type (wmask_bus) {{
    base_type : array;
    data_type : bit;
    bit_width : {m.wmask_width};
    bit_from  : {m.wmask_width - 1};
    bit_to    : 0;
    downto    : true;
  }}"""
        port_defs = f"""    pin(re_i) {{
      direction : input;
      capacitance : {tech.pin_cap_pf:.4f};
      related_power_pin : VDD;
      related_ground_pin : VSS;
{ctrl_timing}
    }}
    pin(we_i) {{
      direction : input;
      capacitance : {tech.pin_cap_pf:.4f};
      related_power_pin : VDD;
      related_ground_pin : VSS;
{ctrl_timing}
    }}
    bus(raddr_i) {{
      bus_type : addr_bus;
      direction : input;
      capacitance : {tech.pin_cap_pf:.4f};
      related_power_pin : VDD;
      related_ground_pin : VSS;
{in_timing}
    }}
    bus(waddr_i) {{
      bus_type : addr_bus;
      direction : input;
      capacitance : {tech.pin_cap_pf:.4f};
      related_power_pin : VDD;
      related_ground_pin : VSS;
{in_timing}
    }}
    bus(wmask_i) {{
      bus_type : wmask_bus;
      direction : input;
      capacitance : {tech.pin_cap_pf:.4f};
      related_power_pin : VDD;
      related_ground_pin : VSS;
{in_timing}
    }}
    bus(wdata_i) {{
      bus_type : data_bus;
      direction : input;
      capacitance : {tech.pin_cap_pf:.4f};
      related_power_pin : VDD;
      related_ground_pin : VSS;
      internal_power() {{
        related_pin : "clk";
        when : "we_i";
        rise_power(scalar) {{ values("{in_pwr_fj:.3f}"); }}
        fall_power(scalar) {{ values("{in_pwr_fj:.3f}"); }}
      }}
{in_timing}
    }}
    bus(rdata_o) {{
      bus_type : data_bus;
      direction : output;
      max_capacitance : 0.1500;
      related_power_pin : VDD;
      related_ground_pin : VSS;
      internal_power() {{
        related_pin : "clk";
        when : "re_i";
        rise_power(scalar) {{ values("{out_pwr_fj:.3f}"); }}
        fall_power(scalar) {{ values("{out_pwr_fj:.3f}"); }}
      }}
{out_timing}
    }}"""

    return f"""/* Auto-generated by flow/fakeram/gen_fakeram.py
 * Macro: {m.macro_name} | PDK: {tech.display_name}
 * Target Clock: {m.clock_period_ps:.1f} ps ({m.clock_ghz:.2f} GHz) | VDD: {m.vdd_v:.2f} V
 * Bitcell: {m.bitcell_area_um2:.4f} um^2 | Macro Area: {m.area_um2:.2f} um^2 ({m.width_um:.3f} x {m.height_um:.3f} um)
 * Read Energy: {m.read_energy_pj:.3f} pJ/access | Write Energy: {m.write_energy_pj:.3f} pJ/access | Leakage: {m.leakage_mw:.4f} mW
 */
library({lib_name}) {{
  technology (cmos);
  delay_model : table_lookup;
  revision : 1.0;
  time_unit : "1ps";
  voltage_unit : "1V";
  current_unit : "1mA";
  leakage_power_unit : "1nW";
  capacitive_load_unit (1, pf);
  pulling_resistance_unit : "1kohm";

  nom_process : 1.0;
  nom_temperature : {tech.temp_c:.1f};
  nom_voltage : {tech.vdd_v:.2f};
  slew_lower_threshold_pct_rise : 20.0;
  slew_upper_threshold_pct_rise : 80.0;
  slew_lower_threshold_pct_fall : 20.0;
  slew_upper_threshold_pct_fall : 80.0;
  input_threshold_pct_rise : 50.0;
  input_threshold_pct_fall : 50.0;
  output_threshold_pct_rise : 50.0;
  output_threshold_pct_fall : 50.0;

  operating_conditions(typ_corner) {{
    process : 1.0;
    temperature : {tech.temp_c:.1f};
    voltage : {tech.vdd_v:.2f};
  }}
  default_operating_conditions : typ_corner;

  lu_table_template(sram_delay_3x3) {{
    variable_1 : input_net_transition;
    variable_2 : total_output_net_capacitance;
    index_1 ("10.0, 30.0, 60.0");
    index_2 ("0.005, 0.025, 0.080");
  }}

  lu_table_template(sram_constraint_2x2) {{
    variable_1 : constrained_pin_transition;
    variable_2 : related_pin_transition;
    index_1 ("10.0, 50.0");
    index_2 ("10.0, 50.0");
  }}

{bus_types}

  cell({m.macro_name}) {{
    area : {m.area_um2:.4f};
    dont_use : true;
    dont_touch : true;
    is_macro_cell : true;
    cell_leakage_power : {m.leakage_nw:.2f};

    pg_pin(VDD) {{
      voltage_name : VDD;
      pg_type : primary_power;
    }}
    pg_pin(VSS) {{
      voltage_name : VSS;
      pg_type : primary_ground;
    }}

    pin(clk) {{
      direction : input;
      clock : true;
      capacitance : {tech.clk_cap_pf:.4f};
      min_pulse_width_high : {m.clock_period_ps * 0.35:.1f};
      min_pulse_width_low  : {m.clock_period_ps * 0.35:.1f};
      related_power_pin : VDD;
      related_ground_pin : VSS;
      internal_power() {{
        rise_power(scalar) {{ values("{clk_fj:.3f}"); }}
        fall_power(scalar) {{ values("{clk_fj * 0.4:.3f}"); }}
      }}
    }}

    pin(rst_n) {{
      direction : input;
      capacitance : {tech.pin_cap_pf:.4f};
      related_power_pin : VDD;
      related_ground_pin : VSS;
{ctrl_timing}
    }}

    pin(rvalid_o) {{
      direction : output;
      max_capacitance : 0.1000;
      related_power_pin : VDD;
      related_ground_pin : VSS;
{out_timing}
    }}

{port_defs}
  }}
}}
"""


# =============================================================================
# 5. LEF 5.8 Physical Abstract Macro Emitter
# =============================================================================

def render_lef(m: SramMacroMetrics, tech: SramPdkTech) -> str:
    """Emit valid LEF 5.8 MACRO definition with signal/PG pins and metal OBS."""
    w = m.width_um
    h = m.height_um
    pw = tech.pin_width_um
    pd = max(pw * 2.0, 0.120)
    margin = max(0.500, tech.pin_pitch_um * 3.0)

    # Collect signal pins along edges:
    # South edge: control + clock + addr
    # West edge: wdata + wmask
    # East edge: rdata + rvalid
    south_pins: List[Tuple[str, str]] = [("clk", "INPUT"), ("rst_n", "INPUT")]
    if m.ports == "1rw":
        south_pins.extend([("ce_i", "INPUT"), ("we_i", "INPUT")])
        for i in range(m.addr_width):
            south_pins.append((f"addr_i[{i}]", "INPUT"))
    else:
        south_pins.extend([("re_i", "INPUT"), ("we_i", "INPUT")])
        for i in range(m.addr_width):
            south_pins.append((f"raddr_i[{i}]", "INPUT"))
        for i in range(m.addr_width):
            south_pins.append((f"waddr_i[{i}]", "INPUT"))

    west_pins: List[Tuple[str, str]] = []
    for i in range(m.wmask_width):
        west_pins.append((f"wmask_i[{i}]", "INPUT"))
    for i in range(m.width):
        west_pins.append((f"wdata_i[{i}]", "INPUT"))

    east_pins: List[Tuple[str, str]] = [("rvalid_o", "OUTPUT")]
    for i in range(m.width):
        east_pins.append((f"rdata_o[{i}]", "OUTPUT"))

    lines: List[str] = [
        "# Auto-generated by flow/fakeram/gen_fakeram.py",
        f"# Macro: {m.macro_name} | PDK: {tech.display_name} | Bitcell: {m.bitcell_area_um2:.4f} um^2",
        "VERSION 5.8 ;",
        'BUSBITCHARS "[]" ;',
        'DIVIDERCHAR "/" ;',
        "UNITS",
        "  DATABASE MICRONS 1000 ;",
        "END UNITS",
        "",
        f"MACRO {m.macro_name}",
        "  CLASS BLOCK ;",
        f"  FOREIGN {m.macro_name} 0.000 0.000 ;",
        "  ORIGIN 0.000 0.000 ;",
        f"  SIZE {w:.3f} BY {h:.3f} ;",
        "  SYMMETRY X Y R90 ;",
    ]

    def _emit_pin(name: str, direction: str, use: str, layer: str, x0: float, y0: float, x1: float, y1: float) -> None:
        lines.append(f"  PIN {name}")
        lines.append(f"    DIRECTION {direction} ;")
        lines.append(f"    USE {use} ;")
        lines.append("    PORT")
        lines.append(f"      LAYER {layer} ;")
        lines.append(f"        RECT {x0:.3f} {y0:.3f} {x1:.3f} {y1:.3f} ;")
        lines.append("    END")
        lines.append(f"  END {name}")

    # South edge pins
    s_span = max(0.5, w - 2.0 * margin)
    s_step = s_span / max(1, len(south_pins))
    for idx, (pname, pdir) in enumerate(south_pins):
        cx = margin + (idx + 0.5) * s_step
        use = "CLOCK" if pname == "clk" else "SIGNAL"
        _emit_pin(pname, pdir, use, tech.pin_layer, cx - pw / 2.0, 0.000, cx + pw / 2.0, pd)

    # West edge pins
    w_span = max(0.5, h - 2.0 * margin)
    w_step = w_span / max(1, len(west_pins))
    for idx, (pname, pdir) in enumerate(west_pins):
        cy = margin + (idx + 0.5) * w_step
        _emit_pin(pname, pdir, "SIGNAL", tech.pin_layer, 0.000, cy - pw / 2.0, pd, cy + pw / 2.0)

    # East edge pins
    e_span = max(0.5, h - 2.0 * margin)
    e_step = e_span / max(1, len(east_pins))
    for idx, (pname, pdir) in enumerate(east_pins):
        cy = margin + (idx + 0.5) * e_step
        _emit_pin(pname, pdir, "SIGNAL", tech.pin_layer, w - pd, cy - pw / 2.0, w, cy + pw / 2.0)

    # Power/Ground rings on power_layer (M4)
    ring_w = min(0.800, max(0.200, min(w, h) * 0.01))
    lines.extend([
        "  PIN VDD",
        "    DIRECTION INOUT ;",
        "    USE POWER ;",
        "    SHAPE RING ;",
        "    PORT",
        f"      LAYER {tech.power_layer} ;",
        f"        RECT 0.000 {h - ring_w:.3f} {w:.3f} {h:.3f} ;",
        f"        RECT {w - ring_w:.3f} {ring_w:.3f} {w:.3f} {h - ring_w:.3f} ;",
        "    END",
        "  END VDD",
        "  PIN VSS",
        "    DIRECTION INOUT ;",
        "    USE GROUND ;",
        "    SHAPE RING ;",
        "    PORT",
        f"      LAYER {tech.power_layer} ;",
        f"        RECT 0.000 0.000 {w:.3f} {ring_w:.3f} ;",
        f"        RECT 0.000 {ring_w:.3f} {ring_w:.3f} {h - ring_w:.3f} ;",
        "    END",
        "  END VSS",
    ])

    # Internal metal blockages (OBS)
    obs_inset = round(pd + 0.050, 3)
    if obs_inset * 2.5 < min(w, h):
        x0, y0, x1, y1 = obs_inset, obs_inset, w - obs_inset, h - obs_inset
    else:
        x0, y0, x1, y1 = 0.050, 0.050, w - 0.050, h - 0.050

    lines.append("  OBS")
    for layer in tech.obs_layers:
        lines.append(f"    LAYER {layer} ;")
        lines.append(f"      RECT {x0:.3f} {y0:.3f} {x1:.3f} {y1:.3f} ;")
    lines.append("  END")
    lines.append(f"END {m.macro_name}")
    lines.append("")
    lines.append("END LIBRARY")
    lines.append("")
    return "\n".join(lines)


# =============================================================================
# 6. CLI & Public Generation API
# =============================================================================

def generate_fakeram_set(
    out_dir: Path,
    pdks: List[str],
    sram_classes: List[str],
    profile: str = "full",
    depth_override: Optional[int] = None,
    width_override: Optional[int] = None,
    ports_override: Optional[str] = None,
) -> Dict[str, List[SramMacroMetrics]]:
    results: Dict[str, List[SramMacroMetrics]] = {}
    out_dir.mkdir(parents=True, exist_ok=True)

    for pdk_id in pdks:
        tech = PDK_TECHS[pdk_id]
        pdk_dir = out_dir / pdk_id
        pdk_dir.mkdir(parents=True, exist_ok=True)
        pdk_metrics: List[SramMacroMetrics] = []

        for cls_name in sram_classes:
            spec = SRAM_CLASSES[cls_name]
            base_m = compute_macro_metrics(
                spec=spec,
                tech=tech,
                profile=profile,
                depth_override=depth_override,
                width_override=width_override,
                ports_override=ports_override,
            )
            macro_dir = pdk_dir / base_m.macro_name
            macro_dir.mkdir(parents=True, exist_ok=True)

            sv_file = macro_dir / f"{base_m.macro_name}.sv"
            lib_file = macro_dir / f"{base_m.macro_name}.lib"
            lef_file = macro_dir / f"{base_m.macro_name}.lef"
            meta_file = macro_dir / f"{base_m.macro_name}.json"

            m = compute_macro_metrics(
                spec=spec,
                tech=tech,
                profile=profile,
                depth_override=depth_override,
                width_override=width_override,
                ports_override=ports_override,
                sv_path=str(sv_file),
                lib_path=str(lib_file),
                lef_path=str(lef_file),
            )

            sv_file.write_text(render_sv(m, spec), encoding="utf-8")
            lib_file.write_text(render_lib(m, tech), encoding="utf-8")
            lef_file.write_text(render_lef(m, tech), encoding="utf-8")
            meta_file.write_text(json.dumps(asdict(m), indent=2) + "\n", encoding="utf-8")
            pdk_metrics.append(m)

        manifest = {
            "pdk": pdk_id,
            "display_name": tech.display_name,
            "clock_ghz": tech.clock_ghz,
            "clock_period_ps": tech.clock_period_ps,
            "bitcell_area_um2": tech.bitcell_area_um2,
            "profile": profile,
            "total_die_sram_mb": round(sum(x.total_die_sram_mb for x in pdk_metrics), 4),
            "total_die_sram_area_mm2": round(sum(x.total_die_area_mm2 for x in pdk_metrics), 4),
            "macros": [asdict(x) for x in pdk_metrics],
        }
        (pdk_dir / "fakeram_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        results[pdk_id] = pdk_metrics

    return results


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate gchiplet FakeRAM SRAM macro collateral (.sv, .lib, .lef, .json) for GT2N 2nm and ASAP7 7nm."
    )
    parser.add_argument(
        "--pdk",
        default="all",
        choices=["all", "gt2n_2nm", "asap7_7nm"],
        help="Target PDK (default: all = both gt2n_2nm and asap7_7nm)",
    )
    parser.add_argument(
        "--class",
        dest="sram_class",
        default="all",
        choices=["all", *SRAM_CLASSES.keys()],
        help="SRAM macro class to generate (default: all 4 gchiplet classes)",
    )
    parser.add_argument(
        "--profile",
        default="full",
        choices=["full", "tiny"],
        help="Dimension profile: 'full' (128 MB/die production banks) or 'tiny' (fast sim banks)",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("/tmp/gc_eda_smoke/fakeram"),
        help="Output directory for generated macro collateral",
    )
    parser.add_argument("--depth", type=int, default=None, help="Optional word depth override")
    parser.add_argument("--width", type=int, default=None, help="Optional word bit-width override")
    parser.add_argument("--ports", choices=["1rw", "1r1w"], default=None, help="Optional port type override")
    parser.add_argument("--quiet", action="store_true", help="Suppress summary table output")
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    pdks = list(PDK_TECHS.keys()) if args.pdk == "all" else [args.pdk]
    classes = list(SRAM_CLASSES.keys()) if args.sram_class == "all" else [args.sram_class]

    results = generate_fakeram_set(
        out_dir=args.out_dir,
        pdks=pdks,
        sram_classes=classes,
        profile=args.profile,
        depth_override=args.depth,
        width_override=args.width,
        ports_override=args.ports,
    )

    if not args.quiet:
        for pdk_id, macros in results.items():
            total_mb = sum(m.total_die_sram_mb for m in macros)
            total_mm2 = sum(m.total_die_area_mm2 for m in macros)
            print(f"\n=== FakeRAM Collateral [{pdk_id}] (profile={args.profile}) ===")
            print(f"{'Macro':<42} {'Cfg':<12} {'Ports':<5} {'Size(um)':<17} {'Area(mm2)':<10} {'tAcc(ps)':<9} {'Rd(pJ)':<8} {'Leak(mW)':<9} {'DieMB':<7}")
            for m in macros:
                cfg = f"{m.depth}x{m.width}"
                sz = f"{m.width_um:.1f}x{m.height_um:.1f}"
                print(
                    f"{m.macro_name:<42} {cfg:<12} {m.ports:<5} {sz:<17} "
                    f"{m.area_mm2:<10.5f} {m.t_access_ps:<9.1f} {m.read_energy_pj:<8.2f} "
                    f"{m.leakage_mw:<9.4f} {m.total_die_sram_mb:<7.1f}"
                )
            print(f"  -> Die Total ({len(macros)} classes): {total_mb:.1f} MB SRAM, {total_mm2:.2f} mm^2 macro area")
            print(f"  -> Output directory: {args.out_dir / pdk_id}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
