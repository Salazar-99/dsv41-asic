#!/usr/bin/env python3
"""
test_eda_harness.py — Self-Checking Verification Suite for gchip EDA Harness
(`flow/fakeram/gen_fakeram.py`, `flow/scripts/lint_sv.sh`,
 `flow/scripts/synth_and_pnr.py`, and `flow/scripts/gds_stream.py`).

All temporary build & smoke-test artifacts are isolated inside `/tmp/gc_eda_smoke/`.
"""

from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent.parent
FAKERAM_SCRIPT = REPO_ROOT / "flow" / "fakeram" / "gen_fakeram.py"
LINT_SCRIPT = REPO_ROOT / "flow" / "scripts" / "lint_sv.sh"
PNR_SCRIPT = REPO_ROOT / "flow" / "scripts" / "synth_and_pnr.py"
SMOKE_ROOT = Path("/tmp/gc_eda_smoke")

if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from gds_stream import float_to_gds_real64, gds_real64_to_float, parse_gds


def _find_bin(preferred: str, fallback: str) -> str:
    if os.access(preferred, os.X_OK):
        return preferred
    found = shutil.which(fallback)
    if not found:
        raise RuntimeError(f"Required binary '{fallback}' not found at {preferred} or in PATH")
    return found


def _run(cmd: list[str], cwd: Path = REPO_ROOT) -> subprocess.CompletedProcess[str]:
    proc = subprocess.run(cmd, cwd=str(cwd), capture_output=True, text=True)
    if proc.returncode != 0:
        raise AssertionError(
            f"Command failed (rc={proc.returncode}): {' '.join(cmd)}\n"
            f"--- STDOUT ---\n{proc.stdout}\n"
            f"--- STDERR ---\n{proc.stderr}"
        )
    return proc


def test_gds_real64_codec() -> None:
    print("[1/5] Testing GDSII excess-64 base-16 real64 codec...")
    test_vals = [0.0, 1e-3, 1e-9, 1e-6, 0.5, 1.0, 16.0, -42.75, 3.141592653589793, 667.0, 1000.0]
    for v in test_vals:
        enc = float_to_gds_real64(v)
        assert len(enc) == 8, f"Expected 8 bytes, got {len(enc)}"
        dec = gds_real64_to_float(enc)
        if v == 0.0:
            assert dec == 0.0
        else:
            rel_err = abs(dec - v) / abs(v)
            assert rel_err < 1e-13, f"GDS real64 mismatch for {v}: decoded {dec} (rel_err={rel_err})"
    print("      PASS: GDSII real64 round-trip accurate to <1e-13.")


def test_fakeram_generation_and_sim() -> None:
    print("[2/5] Testing flow/fakeram/gen_fakeram.py (full & tiny profiles, GT2N 2nm & ASAP7 7nm)...")
    full_dir = SMOKE_ROOT / "fakeram_full"
    tiny_dir = SMOKE_ROOT / "fakeram_tiny"

    _run([sys.executable, str(FAKERAM_SCRIPT), "--pdk", "all", "--class", "all", "--profile", "full", "--out-dir", str(full_dir)])
    _run([sys.executable, str(FAKERAM_SCRIPT), "--pdk", "all", "--class", "all", "--profile", "tiny", "--out-dir", str(tiny_dir)])

    manifests = {}
    for pdk in ("gt2n_2nm", "asap7_7nm"):
        mpath = full_dir / pdk / "fakeram_manifest.json"
        assert mpath.exists(), f"Missing manifest: {mpath}"
        mdata = json.loads(mpath.read_text(encoding="utf-8"))
        manifests[pdk] = mdata

        assert abs(mdata["total_die_sram_mb"] - 128.0) < 1e-3, (
            f"Expected 128.0 MB total die SRAM, got {mdata['total_die_sram_mb']}"
        )
        assert len(mdata["macros"]) == 4

        expected_clk = 667.0 if pdk == "gt2n_2nm" else 1000.0
        assert abs(mdata["clock_period_ps"] - expected_clk) < 1e-6

        for entry in mdata["macros"]:
            sv_p = Path(entry["sv_path"])
            lib_p = Path(entry["lib_path"])
            lef_p = Path(entry["lef_path"])
            for p in (sv_p, lib_p, lef_p):
                assert p.exists() and p.stat().st_size > 200, f"Invalid collateral file: {p}"

            # Validate Liberty structure & single-cycle timing closure
            lib_txt = lib_p.read_text(encoding="utf-8")
            assert f"cell({entry['macro_name']})" in lib_txt
            assert "timing_type : rising_edge;" in lib_txt
            assert "timing_type : setup_rising;" in lib_txt
            assert "timing_type : hold_rising;" in lib_txt
            assert "cell_leakage_power" in lib_txt
            assert "internal_power()" in lib_txt
            assert entry["t_access_ps"] + entry["t_setup_ps"] < expected_clk, (
                f"Macro {entry['macro_name']} violates {expected_clk} ps cycle!"
            )

            # Validate LEF 5.8 structure
            lef_txt = lef_p.read_text(encoding="utf-8")
            assert "VERSION 5.8 ;" in lef_txt
            assert f"MACRO {entry['macro_name']}" in lef_txt
            assert "SIZE " in lef_txt
            assert "PIN VDD" in lef_txt and "PIN VSS" in lef_txt
            assert "OBS" in lef_txt and "END LIBRARY" in lef_txt

    # Cross-PDK physical & timing scaling checks (2nm strictly denser & faster than 7nm)
    m2 = {x["sram_class"]: x for x in manifests["gt2n_2nm"]["macros"]}
    m7 = {x["sram_class"]: x for x in manifests["asap7_7nm"]["macros"]}
    for cls in ("sram_router_gate", "sram_markov", "sram_hc_highway", "sram_gcore_buf"):
        assert m2[cls]["bitcell_area_um2"] == 0.0175
        assert m7[cls]["bitcell_area_um2"] == 0.0320
        assert m2[cls]["area_um2"] < m7[cls]["area_um2"] * 0.65, (
            f"Expected 2nm macro area << 7nm for {cls}: {m2[cls]['area_um2']} vs {m7[cls]['area_um2']}"
        )
        assert m2[cls]["t_access_ps"] < m7[cls]["t_access_ps"], (
            f"Expected 2nm access faster than 7nm for {cls}"
        )

    # Compile ALL 4 tiny SV SRAMs with iverilog -g2012 -Wall AND simulate strict 1-cycle read latency!
    iverilog = _find_bin("/opt/homebrew/bin/iverilog", "iverilog")
    vvp = _find_bin("/opt/homebrew/bin/vvp", "vvp")

    tiny_manifest = json.loads((tiny_dir / "gt2n_2nm" / "fakeram_manifest.json").read_text(encoding="utf-8"))
    tiny_svs = [x["sv_path"] for x in tiny_manifest["macros"]]
    by_cls = {x["sram_class"]: x["macro_name"] for x in tiny_manifest["macros"]}

    tb_sv = SMOKE_ROOT / "tb_fakeram_smoke.sv"
    tb_sv.write_text(f"""`timescale 1ns/1ps
module tb_fakeram_smoke;
  logic clk = 1'b0;
  logic rst_n = 1'b0;
  always #5 clk = ~clk;

  // 1RW instance (sram_router_gate)
  logic        ce_1rw, we_1rw, rvalid_1rw;
  logic [7:0]  wmask_1rw, addr_1rw;
  logic [63:0] wdata_1rw, rdata_1rw;

  {by_cls['sram_router_gate']} u_1rw (
    .clk(clk), .rst_n(rst_n), .ce_i(ce_1rw), .we_i(we_1rw),
    .wmask_i(wmask_1rw), .addr_i(addr_1rw), .wdata_i(wdata_1rw),
    .rdata_o(rdata_1rw), .rvalid_o(rvalid_1rw)
  );

  // 1R1W instance (sram_gcore_buf)
  logic        re_dp, we_dp, rvalid_dp;
  logic [7:0]  wmask_dp, raddr_dp, waddr_dp;
  logic [63:0] wdata_dp, rdata_dp;

  {by_cls['sram_gcore_buf']} u_1r1w (
    .clk(clk), .rst_n(rst_n),
    .re_i(re_dp), .raddr_i(raddr_dp), .rdata_o(rdata_dp), .rvalid_o(rvalid_dp),
    .we_i(we_dp), .wmask_i(wmask_dp), .waddr_i(waddr_dp), .wdata_i(wdata_dp)
  );

  initial begin
    ce_1rw = 0; we_1rw = 0; wmask_1rw = 8'hFF; addr_1rw = 8'd0; wdata_1rw = 64'd0;
    re_dp = 0; we_dp = 0; wmask_dp = 8'hFF; raddr_dp = 8'd0; waddr_dp = 8'd0; wdata_dp = 64'd0;
    repeat (2) @(posedge clk);
    rst_n = 1'b1;

    // --- Test 1RW write, byte-masked partial write, and strictly 1-cycle sync read ---
    @(negedge clk);
    ce_1rw = 1; we_1rw = 1; wmask_1rw = 8'hFF; addr_1rw = 8'h12; wdata_1rw = 64'hCAFE_BABE_1234_5678;
    @(posedge clk); // Cycle T: write full word
    @(negedge clk);
    ce_1rw = 1; we_1rw = 1; wmask_1rw = 8'h03; addr_1rw = 8'h12; wdata_1rw = 64'hFFFF_FFFF_FFFF_BEEF;
    @(posedge clk); // Cycle T+1: overwrite low 2 bytes only
    @(negedge clk);
    ce_1rw = 1; we_1rw = 0; addr_1rw = 8'h12;
    #1;
    // Before posedge clk, read has NOT completed yet (strictly synchronous!)
    if (rvalid_1rw !== 1'b0) begin
      $display("FAIL: 1RW rvalid asserted combinationally!");
      $fatal(1);
    end
    @(posedge clk); // Cycle T+2: read issued -> data valid right after this clock edge!
    #1;
    if (rvalid_1rw !== 1'b1 || rdata_1rw !== 64'hCAFE_BABE_1234_BEEF) begin
      $display("FAIL: 1RW read mismatch: rvalid=%b rdata=%h", rvalid_1rw, rdata_1rw);
      $fatal(1);
    end
    @(negedge clk);
    ce_1rw = 0;

    // --- Test 1R1W simultaneous read + write & strictly 1-cycle sync read ---
    @(negedge clk);
    we_dp = 1; wmask_dp = 8'hFF; waddr_dp = 8'h05; wdata_dp = 64'hDEADBEEF_01234567;
    @(posedge clk);
    @(negedge clk);
    we_dp = 1; wmask_dp = 8'hFF; waddr_dp = 8'h06; wdata_dp = 64'hA5A5_5A5A_F00D_FACE;
    re_dp = 1; raddr_dp = 8'h05;
    @(posedge clk);
    #1;
    if (rvalid_dp !== 1'b1 || rdata_dp !== 64'hDEADBEEF_01234567) begin
      $display("FAIL: 1R1W read addr 0x05 mismatch: rvalid=%b rdata=%h", rvalid_dp, rdata_dp);
      $fatal(1);
    end
    @(negedge clk);
    we_dp = 0; re_dp = 1; raddr_dp = 8'h06;
    @(posedge clk);
    #1;
    if (rvalid_dp !== 1'b1 || rdata_dp !== 64'hA5A5_5A5A_F00D_FACE) begin
      $display("FAIL: 1R1W read addr 0x06 mismatch: rvalid=%b rdata=%h", rvalid_dp, rdata_dp);
      $fatal(1);
    end

    $display("FAKERAM_SIM_PASS");
    $finish;
  end
endmodule
""", encoding="utf-8")

    vvp_out = SMOKE_ROOT / "tb_fakeram_smoke.vvp"
    comp = _run([iverilog, "-g2012", "-Wall", "-o", str(vvp_out), *tiny_svs, str(tb_sv)])
    assert comp.stderr.strip() == "", f"iverilog warnings on FakeRAM SV:\n{comp.stderr}"
    sim = _run([vvp, str(vvp_out)])
    assert "FAKERAM_SIM_PASS" in sim.stdout, f"Simulation did not print PASS:\n{sim.stdout}"
    print("      PASS: All 4 SRAM classes verified (.sv/.lib/.lef + 1-cycle iverilog/vvp sim).")


def test_lint_sv_script() -> None:
    print("[3/5] Testing flow/scripts/lint_sv.sh...")
    sample_sv = SMOKE_ROOT / "gc_smoke_tile.sv"
    tiny_manifest = json.loads((SMOKE_ROOT / "fakeram_tiny" / "gt2n_2nm" / "fakeram_manifest.json").read_text(encoding="utf-8"))
    sram_entry = next(x for x in tiny_manifest["macros"] if x["sram_class"] == "sram_gcore_buf")

    sample_sv.write_text(f"""`timescale 1ns/1ps
module gc_smoke_tile import gc_pkg::*; #(
  parameter int unsigned LANES = 4
) (
  input  logic             clk,
  input  logic             rst_n,
  input  logic             in_valid_i,
  output logic             in_ready_o,
  input  mxu_mode_e        mode_i,
  input  logic [63:0]      act_i,
  input  logic [63:0]      wgt_i,
  input  logic [7:0]       sram_addr_i,
  output logic             out_valid_o,
  output logic [63:0]      out_data_o
);
  logic [63:0] sram_rdata;
  logic        sram_rvalid;
  logic [63:0] acc_q;
  logic [63:0] prod_d;
  logic        vld_q;

  assign in_ready_o = 1'b1;

  {sram_entry['macro_name']} u_tile_buf (
    .clk      (clk),
    .rst_n    (rst_n),
    .re_i     (in_valid_i),
    .raddr_i  (sram_addr_i),
    .rdata_o  (sram_rdata),
    .rvalid_o (sram_rvalid),
    .we_i     (in_valid_i && (mode_i == MXU_MODE_FP8_X_FP8)),
    .wmask_i  (8'hFF),
    .waddr_i  (sram_addr_i),
    .wdata_i  (act_i)
  );

  always_comb begin
    if (mode_i == MXU_MODE_MXFP4_X_FP8) begin
      prod_d = (act_i & 64'h0F0F_0F0F_0F0F_0F0F) + wgt_i;
    end else begin
      prod_d = act_i + wgt_i;
    end
  end

  always_ff @(posedge clk) begin
    if (!rst_n) begin
      acc_q <= 64'd0;
      vld_q <= 1'b0;
    end else begin
      vld_q <= sram_rvalid;
      if (sram_rvalid) begin
        acc_q <= prod_d ^ sram_rdata;
      end
    end
  end

  assign out_valid_o = vld_q;
  assign out_data_o  = acc_q;
endmodule
""", encoding="utf-8")

    proc = _run([
        str(LINT_SCRIPT),
        "--top", "gc_smoke_tile",
        "--out-dir", str(SMOKE_ROOT / "lint"),
        sram_entry["sv_path"],
        str(sample_sv),
    ])
    assert "iverilog -g2012 -Wall: PASS" in proc.stdout
    print("      PASS: lint_sv.sh passed with zero warnings.")


def test_synth_and_pnr_and_gds_parse() -> None:
    print("[4/5] Testing flow/scripts/synth_and_pnr.py (GT2N 2nm & ASAP7 7nm + Binary GDSII v600 parse)...")
    tiny_manifest = json.loads((SMOKE_ROOT / "fakeram_tiny" / "gt2n_2nm" / "fakeram_manifest.json").read_text(encoding="utf-8"))
    sram_entry = next(x for x in tiny_manifest["macros"] if x["sram_class"] == "sram_gcore_buf")
    sample_sv = SMOKE_ROOT / "gc_smoke_tile.sv"
    pnr_out = SMOKE_ROOT / "pnr_smoke"

    _run([
        sys.executable,
        str(PNR_SCRIPT),
        "--top", "gc_smoke_tile",
        "--rtl", sram_entry["sv_path"], str(sample_sv),
        "--pdk", "all",
        "--macros-manifest", str(SMOKE_ROOT / "fakeram_full"),
        "--macro-spec", "sram_gcore_buf:2",
        "--out-dir", str(pnr_out),
    ])

    reports = {}
    required_gds_records = {
        "HEADER", "BGNLIB", "LIBNAME", "UNITS", "BGNSTR", "STRNAME",
        "BOUNDARY", "LAYER", "DATATYPE", "XY", "SREF", "SNAME",
        "TEXT", "TEXTTYPE", "STRING", "ENDEL", "ENDSTR", "ENDLIB",
    }

    for pdk in ("gt2n_2nm", "asap7_7nm"):
        pdir = pnr_out / pdk
        rep_path = pdir / "gc_smoke_tile_report.json"
        gds_path = pdir / "gc_smoke_tile.gds"
        def_path = pdir / "gc_smoke_tile.def"
        lib_path = pdir / "gc_smoke_tile.lib"
        sdc_path = pdir / "gc_smoke_tile.sdc"
        ys_path = pdir / "gc_smoke_tile_yosys.ys"
        or_path = pdir / "gc_smoke_tile_openroad.tcl"

        for f in (rep_path, gds_path, def_path, lib_path, sdc_path, ys_path, or_path):
            assert f.exists() and f.stat().st_size > 100, f"Missing or empty output: {f}"

        rep = json.loads(rep_path.read_text(encoding="utf-8"))
        reports[pdk] = rep

        expected_clk = 667.0 if pdk == "gt2n_2nm" else 1000.0
        assert abs(rep["clock_period_ps"] - expected_clk) < 1e-6
        assert rep["macro_count"] == 3, f"Expected 3 macros (1 RTL + 2 CLI), got {rep['macro_count']}"
        assert rep["gate_equivalents"] > 50
        assert rep["timing_met"] is True, f"Expected timing closure on smoke tile ({pdk}): WNS={rep['wns_ps']}"
        assert rep["wns_ps"] >= 0.0
        assert rep["total_power_mw"] > 0.0

        # Parse back binary GDSII v600 stream independently!
        gds = parse_gds(gds_path)
        assert gds.version == 600, f"Bad GDSII version: {gds.version}"
        assert abs(gds.user_unit - 1e-3) / 1e-3 < 1e-9, f"Bad GDSII user_unit: {gds.user_unit}"
        assert abs(gds.dbu_meters - 1e-9) / 1e-9 < 1e-9, f"Bad GDSII dbu_meters: {gds.dbu_meters}"
        assert gds.closed_polygons_ok, "Detected unclosed BOUNDARY polygon in GDSII!"
        assert not gds.unresolved_srefs, f"Unresolved SREF targets in GDSII: {gds.unresolved_srefs}"
        assert "gc_smoke_tile" in gds.structures
        assert gds.boundary_count >= 40
        assert gds.sref_count >= 16
        assert gds.text_count >= 4
        missing_recs = required_gds_records - set(gds.record_histogram.keys())
        assert not missing_recs, f"Missing required GDSII records for {pdk}: {missing_recs}"

        # Validate DEF 5.8 structure
        def_txt = def_path.read_text(encoding="utf-8")
        for token in ("VERSION 5.8 ;", "DESIGN gc_smoke_tile ;", "DIEAREA", "ROW ROW_0", "TRACKS ", "COMPONENTS ", "PINS ", "SPECIALNETS 2 ;", "NETS ", "END DESIGN"):
            assert token in def_txt, f"Missing DEF token '{token}' in {def_path}"

    # Verify cross-PDK scaling invariants (2nm smaller & faster than 7nm)
    r2, r7 = reports["gt2n_2nm"], reports["asap7_7nm"]
    assert r2["die_area_um2"] < r7["die_area_um2"], (
        f"Expected 2nm die area ({r2['die_area_um2']}) < 7nm ({r7['die_area_um2']})"
    )
    assert r2["critical_arrival_ps"] < r7["critical_arrival_ps"], (
        f"Expected 2nm critical arrival ({r2['critical_arrival_ps']}) < 7nm ({r7['critical_arrival_ps']})"
    )
    assert r2["fmax_mhz"] > r7["fmax_mhz"], (
        f"Expected 2nm Fmax ({r2['fmax_mhz']}) > 7nm ({r7['fmax_mhz']})"
    )
    print(
        f"      PASS: GT2N 2nm ({r2['die_area_mm2']:.4f} mm^2, WNS={r2['wns_ps']:+.1f} ps, Fmax={r2['fmax_mhz']:.0f} MHz) "
        f"vs ASAP7 7nm ({r7['die_area_mm2']:.4f} mm^2, WNS={r7['wns_ps']:+.1f} ps, Fmax={r7['fmax_mhz']:.0f} MHz)."
    )


def test_clean_workspace_isolation() -> None:
    print("[5/5] Verifying smoke-test artifacts stay isolated in /tmp/gc_eda_smoke/...")
    assert SMOKE_ROOT.exists()
    assert not (REPO_ROOT / "flow" / "fakeram" / "gt2n_2nm").exists()
    assert not (REPO_ROOT / "flow" / "scripts" / "gc_smoke_tile.gds").exists()
    print("      PASS: Repository workspace is clean.")


def main() -> int:
    if SMOKE_ROOT.exists():
        shutil.rmtree(SMOKE_ROOT)
    SMOKE_ROOT.mkdir(parents=True, exist_ok=True)

    test_gds_real64_codec()
    test_fakeram_generation_and_sim()
    test_lint_sv_script()
    test_synth_and_pnr_and_gds_parse()
    test_clean_workspace_isolation()

    print("\nALL EDA HARNESS TESTS PASSED (5/5)!")
    return 0


if __name__ == "__main__":
    sys.exit(main())
