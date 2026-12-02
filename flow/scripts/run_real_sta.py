#!/usr/bin/env python3
"""
Real Gate-Level Synthesis (Yosys 0.71 + Slang) and Static Timing Analysis
(OpenROAD 26Q4 Resizer + OpenSTA 3.2.0) for the gchip (DeepSeek-V4.1-Flash) ASIC.

Runs against real open-source standard-cell Liberty (.lib) & LEF views:
  - GT2N 2nm GAAFET Nanosheet + BSPDN (gt2_6t_w31_svt_tt_0p7v25c) @ 1.5 GHz (667 ps)
  - ASAP7 7nm FinFET (asap7sc7p5t RVT TT)                         @ 1.0 GHz (1000 ps)

Usage (inside gchip-asic-dev container):
  python3 flow/scripts/run_real_sta.py --pdks gt2n asap7 --out /tmp/real_sta_out
"""

from __future__ import annotations

import argparse
import gzip
import json
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
RTL_INC = REPO_ROOT / "rtl" / "include"

# Target synthesizable RTL modules covering every subsystem in gchip
MODULES: list[dict[str, Any]] = [
    {
        "name": "gc_gbox_host_if",
        "files": ["rtl/host/gc_gbox_host_if.sv"],
        "desc": "USB4/PCIe BAR0 Register File & DMA Ring-Buffer Engine",
    },
    {
        "name": "gc_layer_fsm",
        "files": ["rtl/chiplet/gc_layer_fsm.sv"],
        "desc": "Zero-ISA Hardwired 4-Phase Layer Sequencer",
    },
    {
        "name": "gc_ucie_mesh_ep",
        "files": ["rtl/chiplet/gc_ucie_mesh_ep.sv"],
        "desc": "UCIe 2x2 Torus Mesh Endpoint & BF16 Collective Engine",
    },
    {
        "name": "gc_gcore",
        "files": ["rtl/chiplet/gc_gcore.sv"],
        "desc": "gcore Compute Tile Controller & Local 1-Cycle SRAM",
    },
    {
        "name": "gc_mxu_dot32",
        "files": ["rtl/mxu/gc_mxu_fp_ops.sv", "rtl/mxu/gc_mxu_dot32.sv"],
        "desc": "Tri-Mode (MXFP4/FP8/BF16) K=32 Block-32 Dot-Product Engine",
    },
    {
        "name": "gc_quant_fp8_b32",
        "files": ["rtl/mxu/gc_mxu_fp_ops.sv", "rtl/mxu/gc_quant_fp8_b32.sv"],
        "desc": "Block-32 Online FP8 Activation Quantizer",
    },
    {
        "name": "gc_kv_fp4_codec",
        "files": ["rtl/attn/gc_kv_fp4_codec.sv"],
        "desc": "Inline KV-FP4 (E2M1 + Scale) Streaming Codec",
    },
    {
        "name": "gc_sparse_indexer_topk",
        "files": ["rtl/attn/gc_sparse_indexer_topk.sv"],
        "desc": "ReLU Sparse Indexer + Streaming Top-K Selector",
    },
    {
        "name": "gc_online_softmax_sink",
        "files": ["rtl/attn/gc_online_softmax_sink.sv"],
        "desc": "Online Sink-Softmax & ViT Dense SDPA Unit",
    },
    {
        "name": "gc_highway_sram",
        "files": ["rtl/hc_sfu/gc_highway_sram.sv"],
        "desc": "4-Stream Stationary Hyper-Connection Highway SRAM",
    },
    {
        "name": "gc_sinkhorn_mix",
        "files": ["rtl/hc_sfu/gc_sinkhorn_mix.sv"],
        "desc": "Iterative 4x4 Sinkhorn-Knopp Doubly-Stochastic Mixer",
    },
    {
        "name": "gc_vector_sfu",
        "files": ["rtl/hc_sfu/gc_vector_sfu.sv"],
        "desc": "Vector SFU (RMSNorm, SwiGLU, RoPE, Softmax LUT)",
    },
    {
        "name": "gc_moe_vl_router",
        "files": ["rtl/mem_route/gc_moe_vl_router.sv"],
        "desc": "Modality-Aware Top-K MoE Router (Text/Vision Bias)",
    },
    {
        "name": "gc_vision_unfold_throttle",
        "files": ["rtl/mem_route/gc_vision_unfold_throttle.sv"],
        "desc": "3x3 Vision Unfold AGU & HBM Token-Bucket Throttle",
    },
    {
        "name": "gc_engram_hash_agu",
        "files": ["rtl/mem_route/gc_engram_hash_agu.sv"],
        "desc": "64-Bit Prime-Hash Engram Gather AGU",
    },
]


def write_sram_macro_views(pdk_name: str, work_dir: Path) -> tuple[str, str]:
    """Generate realistic FakeRAM Liberty (.lib) and LEF (.lef) views for gc_sram_1rw_16k_16b."""
    macro_dir = work_dir / f"sram_macros_{pdk_name}"
    macro_dir.mkdir(parents=True, exist_ok=True)
    lib_path = macro_dir / "gc_sram_1rw_16k_16b.lib"
    lef_path = macro_dir / "gc_sram_1rw_16k_16b.lef"

    clk2q = 260.0 if pdk_name == "gt2n" else 420.0
    setup = 50.0 if pdk_name == "gt2n" else 80.0
    hold = 15.0 if pdk_name == "gt2n" else 25.0
    area = 1850.0 if pdk_name == "gt2n" else 5200.0
    cap_unit = "(1, pf)" if pdk_name == "gt2n" else "(1, ff)"
    pin_cap = 0.002 if pdk_name == "gt2n" else 2.0

    lib_txt = f"""library (gc_sram_1rw_16k_16b_lib) {{
  delay_model : table_lookup;
  time_unit : "1ps";
  voltage_unit : "1V";
  current_unit : "1mA";
  capacitive_load_unit {cap_unit};
  pulling_resistance_unit : "1kohm";
  leakage_power_unit : "1pW";
  input_threshold_pct_rise : 50;
  input_threshold_pct_fall : 50;
  output_threshold_pct_rise : 50;
  output_threshold_pct_fall : 50;
  slew_lower_threshold_pct_rise : 20;
  slew_upper_threshold_pct_rise : 80;
  slew_lower_threshold_pct_fall : 20;
  slew_upper_threshold_pct_fall : 80;
  default_max_transition : 150.0;
  type (addr14_bus) {{ base_type : array; data_type : bit; bit_width : 14; bit_from : 13; bit_to : 0; }}
  type (data16_bus) {{ base_type : array; data_type : bit; bit_width : 16; bit_from : 15; bit_to : 0; }}
  cell (gc_sram_1rw_16k_16b) {{
    area : {area};
    dont_touch : true;
    pin (clk) {{ direction : input; clock : true; capacitance : {pin_cap}; }}
    pin (ce_i) {{
      direction : input; capacitance : {pin_cap};
      timing () {{ related_pin : "clk"; timing_type : setup_rising; rise_constraint (scalar) {{ values ("{setup}"); }} fall_constraint (scalar) {{ values ("{setup}"); }} }}
      timing () {{ related_pin : "clk"; timing_type : hold_rising;  rise_constraint (scalar) {{ values ("{hold}"); }}  fall_constraint (scalar) {{ values ("{hold}"); }} }}
    }}
    pin (we_i) {{
      direction : input; capacitance : {pin_cap};
      timing () {{ related_pin : "clk"; timing_type : setup_rising; rise_constraint (scalar) {{ values ("{setup}"); }} fall_constraint (scalar) {{ values ("{setup}"); }} }}
      timing () {{ related_pin : "clk"; timing_type : hold_rising;  rise_constraint (scalar) {{ values ("{hold}"); }}  fall_constraint (scalar) {{ values ("{hold}"); }} }}
    }}
    bus (addr_i) {{
      bus_type : addr14_bus; direction : input; capacitance : {pin_cap};
      timing () {{ related_pin : "clk"; timing_type : setup_rising; rise_constraint (scalar) {{ values ("{setup}"); }} fall_constraint (scalar) {{ values ("{setup}"); }} }}
      timing () {{ related_pin : "clk"; timing_type : hold_rising;  rise_constraint (scalar) {{ values ("{hold}"); }}  fall_constraint (scalar) {{ values ("{hold}"); }} }}
    }}
    bus (din_i) {{
      bus_type : data16_bus; direction : input; capacitance : {pin_cap};
      timing () {{ related_pin : "clk"; timing_type : setup_rising; rise_constraint (scalar) {{ values ("{setup}"); }} fall_constraint (scalar) {{ values ("{setup}"); }} }}
      timing () {{ related_pin : "clk"; timing_type : hold_rising;  rise_constraint (scalar) {{ values ("{hold}"); }}  fall_constraint (scalar) {{ values ("{hold}"); }} }}
    }}
    bus (dout_o) {{
      bus_type : data16_bus; direction : output;
      timing () {{
        related_pin : "clk"; timing_type : rising_edge;
        cell_rise (scalar) {{ values ("{clk2q}"); }}
        cell_fall (scalar) {{ values ("{clk2q}"); }}
        rise_transition (scalar) {{ values ("15.0"); }}
        fall_transition (scalar) {{ values ("15.0"); }}
      }}
    }}
  }}
}}
"""
    lib_path.write_text(lib_txt)

    pin_defs = [
        "  PIN clk\n    DIRECTION INPUT ;\n    USE CLOCK ;\n  END clk",
        "  PIN ce_i\n    DIRECTION INPUT ;\n    USE SIGNAL ;\n  END ce_i",
        "  PIN we_i\n    DIRECTION INPUT ;\n    USE SIGNAL ;\n  END we_i",
    ]
    for i in range(14):
        pin_defs.append(f"  PIN addr_i[{i}]\n    DIRECTION INPUT ;\n    USE SIGNAL ;\n  END addr_i[{i}]")
    for i in range(16):
        pin_defs.append(f"  PIN din_i[{i}]\n    DIRECTION INPUT ;\n    USE SIGNAL ;\n  END din_i[{i}]")
    for i in range(16):
        pin_defs.append(f"  PIN dout_o[{i}]\n    DIRECTION OUTPUT ;\n    USE SIGNAL ;\n  END dout_o[{i}]")

    lef_txt = (
        "VERSION 5.8 ;\n"
        "BUSBITCHARS \"[]\" ;\n"
        "DIVIDERCHAR \"/\" ;\n"
        "MACRO gc_sram_1rw_16k_16b\n"
        "  CLASS BLOCK ;\n"
        "  ORIGIN 0 0 ;\n"
        "  SIZE 40.0 BY 46.25 ;\n"
        + "\n".join(pin_defs)
        + "\nEND gc_sram_1rw_16k_16b\n"
        "END LIBRARY\n"
    )
    lef_path.write_text(lef_txt)
    return str(lib_path), str(lef_path)


def prepare_pdk(pdk_name: str, work_dir: Path) -> dict[str, Any]:
    sram_lib, sram_lef = write_sram_macro_views(pdk_name, work_dir)
    if pdk_name == "gt2n":
        root = Path("/tmp/gt2n/GT2N-308b221b82e19199a9691f2f78cbc7ce981481ca")
        if not root.exists():
            raise FileNotFoundError(f"GT2N PDK not found at {root}")
        svt_lib = root / "lib" / "tt" / "gt2_6t_w31_svt_tt_0p7v25c.lib"
        lvt_lib = root / "lib" / "tt" / "gt2_6t_w31_lvt_tt_0p7v25c.lib"
        return {
            "name": "gt2n",
            "label": "GT2N 2nm GAAFET (W31 Multi-Vt SVT+LVT TT 0.7V 25C)",
            "period_ps": 667.0,
            "target_ghz": 1.5,
            "clock_uncertainty_ps": 25.0,
            "io_delay_ps": 80.0,
            "max_transition_ps": 80.0,
            "sig_res": 0.08,
            "sig_cap": 0.0002,
            "clk_res": 0.04,
            "clk_cap": 0.0002,
            "tlef": str(root / "techlib" / "gt2_tech.lef"),
            "clefs": [
                str(root / "lef" / "tt" / "gt2_6t_w31_svt.lef"),
                str(root / "lef" / "tt" / "gt2_6t_w31_lvt.lef"),
                sram_lef,
            ],
            "seq_libs": [str(svt_lib)],
            "comb_libs": [str(lvt_lib)],
            "all_libs": [str(svt_lib), str(lvt_lib), sram_lib],
        }
    elif pdk_name == "asap7":
        asap_root = Path("/foss/pdks/asap7/libs.ref/asap7sc7p5t")
        lib_dir = work_dir / "asap7_libs"
        lib_dir.mkdir(parents=True, exist_ok=True)
        gz_libs = sorted(
            list((asap_root / "lib").glob("*_RVT_TT_*.lib.gz"))
            + list((asap_root / "lib").glob("*_LVT_TT_*.lib.gz"))
        )
        if not gz_libs:
            raise FileNotFoundError(f"ASAP7 RVT/LVT TT libraries not found in {asap_root / 'lib'}")
        unpacked: list[str] = []
        seq_libs: list[str] = []
        comb_libs: list[str] = []
        for gz in gz_libs:
            out_lib = lib_dir / gz.name[:-3]
            if not out_lib.exists():
                with gzip.open(gz, "rb") as fin, open(out_lib, "wb") as fout:
                    shutil.copyfileobj(fin, fout)
            s = str(out_lib)
            unpacked.append(s)
            if "_LVT_" in out_lib.name:
                if "_SEQ_" in out_lib.name:
                    seq_libs.append(s)
                else:
                    comb_libs.append(s)
        return {
            "name": "asap7",
            "label": "ASAP7 7nm FinFET (Multi-Vt RVT+LVT TT 0.7V 25C)",
            "period_ps": 1000.0,
            "target_ghz": 1.0,
            "clock_uncertainty_ps": 35.0,
            "io_delay_ps": 100.0,
            "max_transition_ps": 120.0,
            "sig_res": 0.04,
            "sig_cap": 0.00018,
            "clk_res": 0.02,
            "clk_cap": 0.00018,
            "tlef": str(asap_root / "techlef" / "asap7_tech_1x_201209.lef"),
            "clefs": [
                str(asap_root / "lef" / "asap7sc7p5t_28_R_1x_220121a.lef"),
                str(asap_root / "lef" / "asap7sc7p5t_28_L_1x_220121a.lef"),
                sram_lef,
            ],
            "seq_libs": seq_libs,
            "comb_libs": comb_libs,
            "all_libs": unpacked + [sram_lib],
        }
    else:
        raise ValueError(f"Unknown PDK: {pdk_name}")


def run_module_sta(
    mod: dict[str, Any], pdk: dict[str, Any], out_dir: Path, timeout_sec: int
) -> dict[str, Any]:
    name = mod["name"]
    mod_dir = out_dir / pdk["name"] / name
    mod_dir.mkdir(parents=True, exist_ok=True)
    netlist = mod_dir / f"{name}_synth.v"
    ys_script = mod_dir / "synth.ys"
    or_script = mod_dir / "sta.tcl"

    sv_files = " ".join(str(REPO_ROOT / f) for f in mod["files"])
    dff_flags = " ".join(f"-liberty {lib}" for lib in pdk["seq_libs"])
    abc_flags = " ".join(f"-liberty {lib}" for lib in pdk["comb_libs"])
    stat_flags = " ".join(f"-liberty {lib}" for lib in pdk["all_libs"])

    ys_content = f"""read_slang --single-unit -D SYNTHESIS -I {RTL_INC} --top {name} {sv_files}
synth -top {name} -flatten
dfflibmap {dff_flags}
abc -D {int(pdk['period_ps'])} {abc_flags} -script +strash;ifraig;scorr;dc2;dretime;strash;&get,-n;&dch,-f;&nf,{{D}};&put;buffer,-N,16;upsize,{{D}};dnsize,{{D}}
opt_clean -purge
stat {stat_flags}
write_verilog -noattr {netlist}
"""
    ys_script.write_text(ys_content)

    t0 = time.time()
    try:
        ys_res = subprocess.run(
            ["yosys", "-m", "slang", "-s", str(ys_script)],
            capture_output=True,
            text=True,
            timeout=timeout_sec,
        )
    except subprocess.TimeoutExpired:
        return {
            "module": name,
            "desc": mod["desc"],
            "pdk": pdk["name"],
            "status": "SYNTH_TIMEOUT",
            "synth_sec": round(time.time() - t0, 2),
            "error": f"Yosys exceeded {timeout_sec}s timeout",
        }
    synth_sec = round(time.time() - t0, 2)
    (mod_dir / "yosys.log").write_text(ys_res.stdout + "\n" + ys_res.stderr)
    if ys_res.returncode != 0 or not netlist.exists():
        return {
            "module": name,
            "desc": mod["desc"],
            "pdk": pdk["name"],
            "status": "SYNTH_FAIL",
            "synth_sec": synth_sec,
            "error": (ys_res.stderr or ys_res.stdout)[-600:],
        }

    cell_count = None
    yosys_area = None
    m_cells = re.findall(r"^\s*(\d+)\s+[0-9.]+\s+cells\b", ys_res.stdout, flags=re.MULTILINE)
    if m_cells:
        cell_count = int(m_cells[-1])
    m_area = re.search(r"Chip area for module '[^']+':\s+([0-9.]+)", ys_res.stdout)
    if m_area:
        yosys_area = float(m_area.group(1))

    lef_cmds = f"read_lef {pdk['tlef']}\n" + "\n".join(f"read_lef {c}" for c in pdk["clefs"])
    lib_cmds = "\n".join(f"read_liberty {lib}" for lib in pdk["all_libs"])
    or_content = f"""{lef_cmds}
{lib_cmds}
read_verilog {netlist}
link_design {name}
create_clock -name clk -period {pdk['period_ps']} [get_ports clk]
set_clock_uncertainty {pdk['clock_uncertainty_ps']} [get_clocks clk]
set_input_delay {pdk['io_delay_ps']} -clock clk [all_inputs -no_clocks]
set_output_delay {pdk['io_delay_ps']} -clock clk [all_outputs]
set_max_transition {pdk['max_transition_ps']} [current_design]
set_max_fanout 16 [current_design]
set_wire_rc -signal -resistance {pdk['sig_res']} -capacitance {pdk['sig_cap']}
set_wire_rc -clock -resistance {pdk['clk_res']} -capacitance {pdk['clk_cap']}
puts "=== PRE_REPAIR ==="
report_wns
report_tns
report_worst_slack -max
report_worst_slack -min
repair_design
repair_timing -setup -max_passes 6
catch {{ repair_timing -hold -max_buffer_percent 100 }}
catch {{ repair_timing -hold -max_buffer_percent 100 }}
puts "=== POST_REPAIR ==="
report_design_area
report_tns
report_wns
report_worst_slack -max
report_worst_slack -min
puts "=== TOP_SETUP_PATH ==="
report_checks -path_delay max -group_count 1 -fields {{slew cap input_pins fanout}} -digits 2
puts "=== TOP_HOLD_PATH ==="
report_checks -path_delay min -group_count 1 -digits 2
"""
    or_script.write_text(or_content)

    t1 = time.time()
    try:
        or_res = subprocess.run(
            ["openroad", "-no_init", "-exit", str(or_script)],
            capture_output=True,
            text=True,
            timeout=timeout_sec,
        )
    except subprocess.TimeoutExpired:
        return {
            "module": name,
            "desc": mod["desc"],
            "pdk": pdk["name"],
            "status": "STA_TIMEOUT",
            "synth_sec": synth_sec,
            "sta_sec": round(time.time() - t1, 2),
            "cell_count_pre_rsz": cell_count,
            "area_um2": yosys_area,
            "error": f"OpenROAD exceeded {timeout_sec}s timeout",
        }
    sta_sec = round(time.time() - t1, 2)
    full_or_log = or_res.stdout + "\n" + or_res.stderr
    (mod_dir / "openroad_sta.log").write_text(full_or_log)

    if or_res.returncode != 0:
        return {
            "module": name,
            "desc": mod["desc"],
            "pdk": pdk["name"],
            "status": "STA_FAIL",
            "synth_sec": synth_sec,
            "sta_sec": sta_sec,
            "cell_count_pre_rsz": cell_count,
            "area_um2": yosys_area,
            "error": full_or_log[-600:],
        }

    post = full_or_log.split("=== POST_REPAIR ===")[-1]
    top_setup = post.split("=== TOP_SETUP_PATH ===")[-1].split("=== TOP_HOLD_PATH ===")[0]

    def grab_float(pattern: str, text: str) -> float | None:
        m = re.search(pattern, text)
        return float(m.group(1)) if m else None

    wns_max = grab_float(r"worst slack max\s+([-0-9.]+)", post)
    wns_min = grab_float(r"worst slack min\s+([-0-9.]+)", post)
    tns_max = grab_float(r"tns max\s+([-0-9.]+)", post)
    area_um2 = grab_float(r"Design area\s+([0-9.]+)\s+u\^2", post)

    clk_blocks = [b for b in re.split(r"(?=Startpoint:)", top_setup) if "Path Group: clk" in b]
    clk_path = clk_blocks[0] if clk_blocks else top_setup
    start_m = re.search(r"Startpoint:\s+(.+)", clk_path)
    end_m = re.search(r"Endpoint:\s+(.+)", clk_path)
    arr_m = re.search(r"([0-9.]+)\s+data arrival time", clk_path)
    req_m = re.search(r"([0-9.]+)\s+data required time", clk_path)

    period = pdk["period_ps"]
    fmax_ghz = None
    if wns_max is not None:
        eff_period = period - wns_max
        if eff_period > 0:
            fmax_ghz = round(1000.0 / eff_period, 3)

    status = "PASS" if (wns_max is not None and wns_max >= 0.0 and (wns_min is None or wns_min >= 0.0)) else "VIOLATED"

    return {
        "module": name,
        "desc": mod["desc"],
        "pdk": pdk["name"],
        "pdk_label": pdk["label"],
        "target_period_ps": period,
        "target_ghz": pdk["target_ghz"],
        "status": status,
        "cell_count_pre_rsz": cell_count,
        "area_um2": area_um2 if area_um2 is not None else yosys_area,
        "setup_wns_ps": wns_max,
        "setup_tns_ps": tns_max,
        "hold_wns_ps": wns_min,
        "achieved_fmax_ghz": fmax_ghz,
        "arrival_ps": float(arr_m.group(1)) if arr_m else None,
        "required_ps": float(req_m.group(1)) if req_m else None,
        "crit_startpoint": start_m.group(1).strip() if start_m else "",
        "crit_endpoint": end_m.group(1).strip() if end_m else "",
        "synth_sec": synth_sec,
        "sta_sec": sta_sec,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pdks", nargs="+", default=["gt2n", "asap7"], choices=["gt2n", "asap7"])
    ap.add_argument("--modules", nargs="*", default=None)
    ap.add_argument("--timeout", type=int, default=90, help="Per-tool timeout in seconds")
    ap.add_argument("--out", default="/tmp/real_sta_out")
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    selected = MODULES
    if args.modules:
        wanted = set(args.modules)
        selected = [m for m in MODULES if m["name"] in wanted]

    all_results: list[dict[str, Any]] = []
    for pdk_name in args.pdks:
        pdk = prepare_pdk(pdk_name, out_dir)
        print(f"\n==================== {pdk['label']} ({pdk['target_ghz']} GHz / {pdk['period_ps']} ps) ====================", flush=True)
        for mod in selected:
            print(f"-> Running {mod['name']} ...", end=" ", flush=True)
            res = run_module_sta(mod, pdk, out_dir, args.timeout)
            all_results.append(res)
            if res["status"] in ("PASS", "VIOLATED"):
                print(
                    f"[{res['status']}] cells={res['cell_count_pre_rsz']} area={res['area_um2']}um2 "
                    f"WNS={res['setup_wns_ps']}ps Hold={res['hold_wns_ps']}ps "
                    f"Fmax={res['achieved_fmax_ghz']}GHz ({res['synth_sec']}s+{res['sta_sec']}s)",
                    flush=True,
                )
            else:
                print(f"[{res['status']}] {res.get('error', '')[:200]}", flush=True)

    summary_path = out_dir / "sta_results.json"
    summary_path.write_text(json.dumps(all_results, indent=2))
    print(f"\nSaved full JSON results to {summary_path}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
