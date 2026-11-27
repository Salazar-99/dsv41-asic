#!/usr/bin/env python3
"""
build_interposer_gds.py — Hierarchical Binary GDSII v600 Generator for the
20-Die DeepSeek-V4.1-Flash `gchip` (`55.0 mm x 52.0 mm` 4-Layer RDL Silicon Interposer).

Reads the IEEE P3537 3Dblox floorplan (`flow/interposer/gchip_3dblox.json`),
constructs reusable hierarchical cells via `flow/scripts/gds_stream.py`,
writes `signoff/package/gc_gchip_interposer.gds`, and validates round-trip
binary GDSII stream integrity with `parse_gds`.

Layer Map:
  L1/0  : Interposer Substrate (55.0 mm x 52.0 mm)
  L1/1  : Interposer Seal Ring (0.50 mm perimeter keepout)
  L2/0  : 4x gchiplet Die Outlines (12.25 mm x 12.25 mm each)
  L2/1  : 32x gcore Sub-Tile Grids per gchiplet (128 total)
  L3/0  : 128 MB Pinned SRAM Macros per gchiplet (512 MB total)
  L4/0  : 16x HBM4 Stack Die Outlines
  L4/1  : 16-Channel HBM4 Internal Bank Arrays
  L10/0 : RDL M1 Copper Routing
  L11/0 : RDL M2 Copper Routing
  L12/0 : RDL M3 Copper Routing
  L13/0 : RDL M4 Copper Routing
  L20/0 : 40 um-Pitch Microbump Arrays (HBM4, UCIe, PCIe/BAR0)
  L21/0 : Through-Silicon Vias (TSV PDN Grid & PCIe West Escape)
  L30/0 : Text Labels (Dies, Bundles, SRAM Regions, Package Metadata)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
FLOW_SCRIPTS = REPO_ROOT / "flow" / "scripts"
if str(FLOW_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(FLOW_SCRIPTS))

from gds_stream import GdsCell, GdsWriter, parse_gds  # noqa: E402


SPEC_JSON_PATH = REPO_ROOT / "flow" / "interposer" / "gchip_3dblox.json"
OUT_GDS_PATH = REPO_ROOT / "signoff" / "package" / "gc_gchip_interposer.gds"

ORIENT_TO_ANGLE: Dict[str, float] = {
    "R0": 0.0,
    "R90": 90.0,
    "R180": 180.0,
    "R270": 270.0,
}

# GDSII Layer / Datatype tuples
L_SUBSTRATE = (1, 0)
L_SEAL_RING = (1, 1)
L_GCHIPLET = (2, 0)
L_GCORE = (2, 1)
L_SRAM = (3, 0)
L_HBM4 = (4, 0)
L_HBM4_BANK = (4, 1)
L_RDL = (10, 11, 12, 13)  # M1..M4
L_UBUMP = (20, 0)
L_TSV = (21, 0)
L_TEXT = (30, 0)


def _build_ubump_array_cell(
    writer: GdsWriter,
    cell_name: str,
    cols: int,
    rows: int,
    pitch_um: float,
    pad_size_um: float,
) -> GdsCell:
    """Create a microbump array centered in X around 0 and starting at Y = 0."""
    cell = writer.add_cell(cell_name)
    dbu = writer.dbu_per_um
    half_pad = pad_size_um / 2.0
    c_mid = (cols - 1) / 2.0
    for r in range(rows):
        yc = r * pitch_um
        y0 = yc - half_pad
        y1 = yc + half_pad
        for c in range(cols):
            xc = (c - c_mid) * pitch_um
            cell.add_rect(*L_UBUMP, xc - half_pad, y0, xc + half_pad, y1, dbu)
    return cell


def _build_hbm4_rdl_bundle_cell(
    writer: GdsWriter,
    spec: Dict[str, Any],
    ubump_cell_name: str,
) -> GdsCell:
    """
    Create the canonical North-facing 2048-bit HBM4 shoreline RDL bundle.

    Local coordinates:
      y = 0      : gchiplet shoreline edge
      y = +500um : HBM4 stack shoreline edge
      gchiplet bumps : y in [-650 .. -50] um (16 rows x 128 cols @ 40 um pitch)
      HBM4 bumps     : y in [+550 .. +1150] um (16 rows x 128 cols @ 40 um pitch)

    Planar monotonic block mapping across M1..M4 guarantees:
      - Zero same-layer crossings / shorts
      - 10.0 um vertical track pitch -> 8.0 um clear spacing (>= 2.0 um DRC)
      - Identical length distribution across M1..M4: 1.090 mm .. 1.350 mm (< 1.50 mm)
    """
    hb = spec["interconnects"]["hbm4_bundles"]
    gap_um = spec["design_rules"]["hbm4_shoreline_gap_mm"] * 1000.0
    cols = hb["bump_array_cols"]          # 128
    rows = hb["bump_array_rows"]          # 16
    pitch = hb["microbump_pitch_um"]      # 40.0
    edge_off = hb["phy_edge_offset_um"]   # 50.0
    width = hb["trace_width_um"]          # 2.0
    dbu = writer.dbu_per_um

    cell = writer.add_cell("HBM4_RDL_BUNDLE")

    # Instantiate gchiplet-side and HBM4-side 2048-bump arrays
    y_chip_deep = -(edge_off + (rows - 1) * pitch)
    y_hbm_near = gap_um + edge_off
    cell.add_sref(ubump_cell_name, 0.0, y_chip_deep, angle_deg=0.0, dbu_per_um=dbu)
    cell.add_sref(ubump_cell_name, 0.0, y_hbm_near, angle_deg=0.0, dbu_per_um=dbu)

    # 4 rows per layer -> planar monotonic sub-track offsets within each 40 um column
    dx_by_k = (-5.0, +5.0, -15.0, +15.0)
    c_mid = (cols - 1) / 2.0

    for l_idx in range(4):
        layer = L_RDL[l_idx]
        for k in range(4):
            r_chip = l_idx * 4 + k
            r_hbm = (3 - l_idx) * 4 + k
            y_chip = -(edge_off + r_chip * pitch)
            y_hbm = gap_um + edge_off + r_hbm * pitch
            dx = dx_by_k[k]
            for c in range(cols):
                x_c = (c - c_mid) * pitch
                x_t = x_c + dx
                cell.add_path(
                    layer,
                    0,
                    width,
                    [(x_c, y_chip), (x_t, y_chip), (x_t, y_hbm), (x_c, y_hbm)],
                    dbu,
                )

    return cell


def _build_ucie_rdl_bundle_cell(
    writer: GdsWriter,
    spec: Dict[str, Any],
    ubump_cell_name: str,
) -> GdsCell:
    """
    Create the canonical 512-wire (256-bit bidirectional FDI) UCIe RDL mesh bundle.

    Local coordinates:
      y = 0       : source gchiplet inner edge
      y = +2000um : destination gchiplet inner edge (2.0 mm UCIe mesh gap)
      src bumps   : y in [-330 .. -50] um (8 rows x 64 cols @ 40 um pitch)
      dst bumps   : y in [+2050 .. +2330] um (8 rows x 64 cols @ 40 um pitch)

    Planar monotonic mapping across M1..M4 (2 rows/layer):
      - 20.0 um track pitch -> 18.0 um clear spacing (>= 2.0 um DRC)
      - Trace lengths: 2.360 mm .. 2.440 mm (<= 3.00 mm)
    """
    link0 = spec["interconnects"]["ucie_mesh_links"][0]
    gap_um = link0["gap_mm"] * 1000.0
    cols = link0["bump_array_cols"]       # 64
    rows = link0["bump_array_rows"]       # 8
    pitch = link0["microbump_pitch_um"]   # 40.0
    edge_off = link0["phy_edge_offset_um"]  # 50.0
    width = link0["trace_width_um"]       # 2.0
    dbu = writer.dbu_per_um

    cell = writer.add_cell("UCIE_RDL_BUNDLE")

    y_src_deep = -(edge_off + (rows - 1) * pitch)
    y_dst_near = gap_um + edge_off
    cell.add_sref(ubump_cell_name, 0.0, y_src_deep, angle_deg=0.0, dbu_per_um=dbu)
    cell.add_sref(ubump_cell_name, 0.0, y_dst_near, angle_deg=0.0, dbu_per_um=dbu)

    dx_by_k = (-10.0, +10.0)
    c_mid = (cols - 1) / 2.0

    for l_idx in range(4):
        layer = L_RDL[l_idx]
        for k in range(2):
            r_src = l_idx * 2 + k
            r_dst = (3 - l_idx) * 2 + k
            y_src = -(edge_off + r_src * pitch)
            y_dst = gap_um + edge_off + r_dst * pitch
            dx = dx_by_k[k]
            for c in range(cols):
                x_c = (c - c_mid) * pitch
                x_t = x_c + dx
                cell.add_path(
                    layer,
                    0,
                    width,
                    [(x_c, y_src), (x_t, y_src), (x_t, y_dst), (x_c, y_dst)],
                    dbu,
                )

    return cell


def _build_gchiplet_cell(writer: GdsWriter, spec: Dict[str, Any]) -> GdsCell:
    """
    Build reusable `GCHIPLET_DIE` cell (12.25 mm x 12.25 mm):
      - L2/0 : Die outline
      - L2/1 : 32x gcore sub-tile grid (left 2x8 + right 2x8 wings)
      - L3/0 : 128 MB pinned SRAM macros (32 x 2 MB double-buffers + 64 MB central spine)
      - L30/0: Functional region labels
    """
    die0 = spec["dies"]["gchiplets"][0]
    w_um = die0["width_mm"] * 1000.0   # 12250.0
    h_um = die0["height_mm"] * 1000.0  # 12250.0
    dbu = writer.dbu_per_um

    cell = writer.add_cell("GCHIPLET_DIE")
    cell.add_rect(*L_GCHIPLET, 0.0, 0.0, w_um, h_um, dbu)

    # 32x gcore tiles: Left wing (2x8) + Right wing (2x8) with 1.20 mm PHY keepout perimeter
    tile_w = 1750.0
    tile_h = 1140.0
    gap_x = 120.0
    gap_y = 100.0
    left_x0 = 1200.0
    right_x0 = 7430.0
    base_y0 = 1200.0

    gcore_idx = 0
    for wing_x0 in (left_x0, right_x0):
        for col in range(2):
            for row in range(8):
                x0 = wing_x0 + col * (tile_w + gap_x)
                y0 = base_y0 + row * (tile_h + gap_y)
                x1 = x0 + tile_w
                y1 = y0 + tile_h
                cell.add_rect(*L_GCORE, x0, y0, x1, y1, dbu)
                # 2 MB distributed gcore double-buffer SRAM macro inside each tile
                cell.add_rect(*L_SRAM, x0 + 90.0, y0 + 90.0, x1 - 90.0, y0 + 380.0, dbu)
                cell.add_text(*L_TEXT, f"GCORE_{gcore_idx:02d}", (x0 + x1) / 2.0, (y0 + y1) / 2.0, dbu)
                gcore_idx += 1

    # Central 64 MB Stationary Pinned SRAM Spine (X = 5050..7200, Y = 1200..11020)
    spine_x0, spine_x1 = 5050.0, 7200.0
    # 1) Top: 39 MB 40-Layer Pinned MoE Router Gates (8 banked macros)
    y_cursor = 5320.0
    for b in range(8):
        by0 = y_cursor + b * 710.0
        cell.add_rect(*L_SRAM, spine_x0 + 60.0, by0, spine_x1 - 60.0, by0 + 610.0, dbu)
    cell.add_text(*L_TEXT, "SRAM_MOE_GATES_39MB", (spine_x0 + spine_x1) / 2.0, 8150.0, dbu)

    # 2) Middle: 17 MB DSPark Markov Embed/Head & Confidence Head (4 banked macros)
    y_cursor = 2660.0
    for b in range(4):
        by0 = y_cursor + b * 640.0
        cell.add_rect(*L_SRAM, spine_x0 + 60.0, by0, spine_x1 - 60.0, by0 + 540.0, dbu)
    cell.add_text(*L_TEXT, "SRAM_DSPARK_17MB", (spine_x0 + spine_x1) / 2.0, 3900.0, dbu)

    # 3) Bottom: 8 MB Stationary 4-Stream HC Highway + Sinkhorn/RoPE LUTs (2 banked macros)
    y_cursor = 1220.0
    for b in range(2):
        by0 = y_cursor + b * 680.0
        cell.add_rect(*L_SRAM, spine_x0 + 60.0, by0, spine_x1 - 60.0, by0 + 580.0, dbu)
    cell.add_text(*L_TEXT, "SRAM_HC_HWY_8MB", (spine_x0 + spine_x1) / 2.0, 1860.0, dbu)

    return cell


def _build_hbm4_stack_cell(writer: GdsWriter) -> GdsCell:
    """
    Build reusable centered `HBM4_STACK_DIE` cell (5.60 mm x 11.00 mm):
      - Centered at (0, 0) so R0/R90/R180/R270 align both bbox and PHY edge automatically.
      - Local bottom edge (y = -5500 um) is the 2048-bit PHY shoreline edge.
      - L4/0 : Die outline
      - L4/1 : 16-channel (4x4) HBM4 internal memory bank array
    """
    half_w = 2800.0   # 5.60 mm / 2
    half_h = 5500.0   # 11.00 mm / 2
    dbu = writer.dbu_per_um

    cell = writer.add_cell("HBM4_STACK_DIE")
    cell.add_rect(*L_HBM4, -half_w, -half_h, half_w, half_h, dbu)

    # 16 independent HBM4 channels (4 cols x 4 rows above the PHY keepout zone)
    bank_x0 = -half_w + 260.0
    bank_y0 = -half_h + 1400.0
    bw = 1170.0
    bh = 2150.0
    gx = 133.0
    gy = 160.0
    for r in range(4):
        for c in range(4):
            x0 = bank_x0 + c * (bw + gx)
            y0 = bank_y0 + r * (bh + gy)
            cell.add_rect(*L_HBM4_BANK, x0, y0, x0 + bw, y0 + bh, dbu)

    return cell


def _build_tsv_pdn_tile_cell(writer: GdsWriter, spec: Dict[str, Any]) -> GdsCell:
    """Build a 5.0 mm x 5.0 mm PDN TSV macro-tile (10x10 pillars @ 500 um pitch)."""
    tsv_cfg = spec["interposer"]["tsv_array"]
    pitch = tsv_cfg["pdn_pitch_um"]   # 500.0
    diam = tsv_cfg["diameter_um"]     # 10.0
    half_d = diam / 2.0
    dbu = writer.dbu_per_um

    cell = writer.add_cell("TSV_PDN_TILE_5MM")
    for r in range(10):
        yc = (r + 0.5) * pitch
        for c in range(10):
            xc = (c + 0.5) * pitch
            cell.add_rect(*L_TSV, xc - half_d, yc - half_d, xc + half_d, yc + half_d, dbu)
    return cell


def _build_pcie_bar0_escape_cell(writer: GdsWriter, spec: Dict[str, Any]) -> GdsCell:
    """
    Build `PCIE_BAR0_ESCAPE` cell routing 32 PCIe Gen4 x4 / BAR0 traces
    (16 on M3=L12, 16 on M4=L13, width=4.0 um, pitch=40.0 um -> 36.0 um spacing)
    from the West TSV landing array (X = 1.12..1.20 mm) through the 2.0 mm
    West corridor (Y = [25.60, 26.40]) into gchiplet_0 South edge (X = 15.60..16.84 mm).
    """
    pcie = spec["interconnects"]["pcie_bar0_escape"]
    width = pcie["trace_width_um"]  # 4.0
    pad_half = spec["design_rules"]["microbump_pad_size_um"] / 2.0  # 10.0
    tsv_half = spec["interposer"]["tsv_array"]["diameter_um"] / 2.0  # 5.0
    dbu = writer.dbu_per_um

    cell = writer.add_cell("PCIE_BAR0_ESCAPE")

    # 16 planar staircase wires on M3 (L12) + 16 planar staircase wires on M4 (L13)
    # Highest Y turns at smallest X -> strictly planar, zero same-layer crossings.
    for layer_idx, (gds_layer, x_tsv, x_entry_base, y_entry) in enumerate([
        (L_RDL[2], 1200.0, 15600.0, 27100.0),  # M3
        (L_RDL[3], 1120.0, 15640.0, 27180.0),  # M4
    ]):
        for i in range(16):
            y_corr = 26250.0 - i * 40.0
            x_turn = x_entry_base + i * 80.0
            # RDL path
            cell.add_path(
                gds_layer,
                0,
                width,
                [(x_tsv, y_corr), (x_turn, y_corr), (x_turn, y_entry)],
                dbu,
            )
            # West-edge TSV landing pillar
            cell.add_rect(
                *L_TSV,
                x_tsv - tsv_half,
                y_corr - tsv_half,
                x_tsv + tsv_half,
                y_corr + tsv_half,
                dbu,
            )
            # gchiplet_0 South-edge microbump landing pad
            cell.add_rect(
                *L_UBUMP,
                x_turn - pad_half,
                y_entry - pad_half,
                x_turn + pad_half,
                y_entry + pad_half,
                dbu,
            )
            # Extra ground shield TSVs adjacent to signal TSVs (64 total PCIe escape TSVs)
            x_gnd_tsv = x_tsv - 160.0 if layer_idx == 0 else x_tsv - 240.0
            cell.add_rect(
                *L_TSV,
                x_gnd_tsv - tsv_half,
                y_corr - tsv_half,
                x_gnd_tsv + tsv_half,
                y_corr + tsv_half,
                dbu,
            )

    cell.add_text(*L_TEXT, "PCIE_GEN4_X4_BAR0_ESCAPE", 8200.0, 26000.0, dbu)
    return cell


def _hbm_bundle_transform(
    hbm: Dict[str, Any],
    chiplet: Dict[str, Any],
) -> Tuple[float, float, float]:
    """Compute (tx_um, ty_um, angle_deg) for HBM4_RDL_BUNDLE SREF."""
    sh = hbm["shoreline"]
    if sh == "N":
        tx = 0.5 * (hbm["x0_mm"] + hbm["x1_mm"]) * 1000.0
        ty = chiplet["y1_mm"] * 1000.0
        return tx, ty, 0.0
    if sh == "S":
        tx = 0.5 * (hbm["x0_mm"] + hbm["x1_mm"]) * 1000.0
        ty = chiplet["y0_mm"] * 1000.0
        return tx, ty, 180.0
    if sh == "W":
        tx = chiplet["x0_mm"] * 1000.0
        ty = 0.5 * (hbm["y0_mm"] + hbm["y1_mm"]) * 1000.0
        return tx, ty, 90.0
    if sh == "E":
        tx = chiplet["x1_mm"] * 1000.0
        ty = 0.5 * (hbm["y0_mm"] + hbm["y1_mm"]) * 1000.0
        return tx, ty, 270.0
    raise ValueError(f"Unknown HBM shoreline orientation: {sh}")


def build_interposer_gds(
    spec_path: Path = SPEC_JSON_PATH,
    out_gds_path: Path = OUT_GDS_PATH,
) -> Dict[str, Any]:
    """Generate the complete hierarchical binary GDSII v600 interposer layout."""
    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    ip = spec["interposer"]
    dr = spec["design_rules"]

    writer = GdsWriter(
        lib_name="GC_GCHIP_INTERPOSER",
        user_unit_um=spec["units"]["gds_user_unit_um"],
        dbu_meters=spec["units"]["gds_dbu_meters"],
    )
    dbu = writer.dbu_per_um

    # 1. Build reusable leaf & sub-assembly cells (bottom-up for clean GDSII hierarchy)
    hb = spec["interconnects"]["hbm4_bundles"]
    ucie0 = spec["interconnects"]["ucie_mesh_links"][0]

    _build_ubump_array_cell(
        writer,
        "HBM4_UBUMP_2048",
        cols=hb["bump_array_cols"],
        rows=hb["bump_array_rows"],
        pitch_um=hb["microbump_pitch_um"],
        pad_size_um=dr["microbump_pad_size_um"],
    )
    _build_ubump_array_cell(
        writer,
        "UCIE_UBUMP_512",
        cols=ucie0["bump_array_cols"],
        rows=ucie0["bump_array_rows"],
        pitch_um=ucie0["microbump_pitch_um"],
        pad_size_um=dr["microbump_pad_size_um"],
    )
    _build_hbm4_rdl_bundle_cell(writer, spec, "HBM4_UBUMP_2048")
    _build_ucie_rdl_bundle_cell(writer, spec, "UCIE_UBUMP_512")
    _build_gchiplet_cell(writer, spec)
    _build_hbm4_stack_cell(writer)
    _build_tsv_pdn_tile_cell(writer, spec)
    _build_pcie_bar0_escape_cell(writer, spec)

    # 2. Build Top-Level Interposer Assembly Cell
    top = writer.add_cell("GC_GCHIP_INTERPOSER_TOP")
    ip_w_um = ip["width_mm"] * 1000.0   # 55000.0
    ip_h_um = ip["height_mm"] * 1000.0  # 52000.0
    sr_um = ip["seal_ring_keepout_mm"] * 1000.0  # 500.0

    # Interposer substrate outline & seal-ring keepout frame
    top.add_rect(*L_SUBSTRATE, 0.0, 0.0, ip_w_um, ip_h_um, dbu)
    top.add_rect(*L_SEAL_RING, sr_um, sr_um, ip_w_um - sr_um, ip_h_um - sr_um, dbu)
    top.add_text(
        *L_TEXT,
        "GC_GCHIP_55x52MM_20DIE_4RDL_INTERPOSER",
        ip_w_um / 2.0,
        ip_h_um - 400.0,
        dbu,
    )

    # 10x10 grid of 5mm PDN TSV tiles (10,000 PDN TSVs spanning [2.5..52.5] x [1.0..51.0])
    for ty_idx in range(10):
        for tx_idx in range(10):
            top.add_sref(
                "TSV_PDN_TILE_5MM",
                2500.0 + tx_idx * 5000.0,
                1000.0 + ty_idx * 5000.0,
                angle_deg=0.0,
                dbu_per_um=dbu,
            )

    # Place 4x gchiplet compute dies
    chiplet_by_id: Dict[str, Dict[str, Any]] = {}
    for ch in spec["dies"]["gchiplets"]:
        chiplet_by_id[ch["id"]] = ch
        x0_um = ch["x0_mm"] * 1000.0
        y0_um = ch["y0_mm"] * 1000.0
        cx_um = 0.5 * (ch["x0_mm"] + ch["x1_mm"]) * 1000.0
        cy_um = 0.5 * (ch["y0_mm"] + ch["y1_mm"]) * 1000.0
        top.add_sref("GCHIPLET_DIE", x0_um, y0_um, angle_deg=0.0, dbu_per_um=dbu)
        top.add_text(*L_TEXT, f"{ch['id'].upper()}_RANK{ch['rank_id']}", cx_um, cy_um, dbu)

    # Place 16x HBM4 stacks and their 16x 2048-bit RDL bundles
    for hbm in spec["dies"]["hbm4_stacks"]:
        cx_um = 0.5 * (hbm["x0_mm"] + hbm["x1_mm"]) * 1000.0
        cy_um = 0.5 * (hbm["y0_mm"] + hbm["y1_mm"]) * 1000.0
        angle = ORIENT_TO_ANGLE[hbm["orientation"]]
        top.add_sref("HBM4_STACK_DIE", cx_um, cy_um, angle_deg=angle, dbu_per_um=dbu)
        top.add_text(*L_TEXT, f"HBM4_{hbm['index']:02d}_48GB", cx_um, cy_um, dbu)

        tx_um, ty_um, b_angle = _hbm_bundle_transform(hbm, chiplet_by_id[hbm["parent_chiplet"]])
        top.add_sref("HBM4_RDL_BUNDLE", tx_um, ty_um, angle_deg=b_angle, dbu_per_um=dbu)

    # Place 4x UCIe 2x2 Mesh RDL bundles (256-bit FDI bidirectional = 512 wires/link)
    for link in spec["interconnects"]["ucie_mesh_links"]:
        tx_um = link["anchor_x_mm"] * 1000.0
        ty_um = link["anchor_y_mm"] * 1000.0
        angle = 270.0 if link["axis"] == "horizontal" else 0.0
        top.add_sref("UCIE_RDL_BUNDLE", tx_um, ty_um, angle_deg=angle, dbu_per_um=dbu)
        lbl_x = tx_um + (1000.0 if link["axis"] == "horizontal" else 0.0)
        lbl_y = ty_um + (0.0 if link["axis"] == "horizontal" else 1000.0)
        top.add_text(*L_TEXT, f"{link['id'].upper()}_256B_FDI", lbl_x, lbl_y, dbu)

    # Place PCIe Gen4 x4 / BAR0 escape tunnel into gchiplet_0
    top.add_sref("PCIE_BAR0_ESCAPE", 0.0, 0.0, angle_deg=0.0, dbu_per_um=dbu)

    # 3. Write binary GDSII and immediately parse back via parse_gds
    write_stats = writer.write(out_gds_path)
    summary = parse_gds(out_gds_path)

    if summary.version != 600:
        raise RuntimeError(f"Expected GDSII v600, got v{summary.version}")
    if summary.unresolved_srefs:
        raise RuntimeError(f"Unresolved GDSII SREF targets: {summary.unresolved_srefs}")
    if not summary.closed_polygons_ok:
        raise RuntimeError("GDSII contains unclosed BOUNDARY polygons")

    return {
        "gds_path": str(out_gds_path),
        "write_stats": write_stats,
        "summary": {
            "version": summary.version,
            "lib_name": summary.lib_name,
            "file_bytes": summary.file_bytes,
            "cells": len(summary.structures),
            "structures": summary.structures,
            "record_count": summary.record_count,
            "boundary_count": summary.boundary_count,
            "path_count": summary.path_count,
            "sref_count": summary.sref_count,
            "text_count": summary.text_count,
            "layers_used": summary.layers_used,
            "closed_polygons_ok": summary.closed_polygons_ok,
            "unresolved_srefs": summary.unresolved_srefs,
        },
    }


def main() -> int:
    result = build_interposer_gds()
    s = result["summary"]
    print(f"[build_interposer_gds] Wrote valid binary GDSII v{s['version']}: {result['gds_path']}")
    print(
        f"  Size: {s['file_bytes']:,} bytes ({s['file_bytes'] / (1024 * 1024):.2f} MB) | "
        f"Cells: {s['cells']} | Polygons: {s['boundary_count']:,} | "
        f"Paths: {s['path_count']:,} | SREFs: {s['sref_count']:,} | Texts: {s['text_count']:,}"
    )
    print(f"  Layers used: {s['layers_used']}")
    print(f"  Structures : {', '.join(s['structures'])}")
    print(f"  Closed polygons OK: {s['closed_polygons_ok']} | Unresolved SREFs: {len(s['unresolved_srefs'])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
