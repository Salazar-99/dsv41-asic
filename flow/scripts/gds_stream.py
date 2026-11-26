#!/usr/bin/env python3
"""
gds_stream.py — Pure Python 3 Binary GDSII Stream Format v600 Writer & Parser.

Implements strict GDSII v600 binary record framing (big-endian), IBM/GDSII excess-64
base-16 8-byte floating point (`UNITS`), hierarchical cells (`BGNSTR`/`STRNAME`/`ENDSTR`),
polygons (`BOUNDARY`), paths (`PATH`), structure references (`SREF`/`SNAME`),
labels (`TEXT`/`TEXTTYPE`/`STRING`), and full round-trip binary parsing & validation.

Reusable by:
  - flow/scripts/synth_and_pnr.py (tile/chiplet GDSII generation)
  - Wave 3 pd-gds-tiles & pkg-interposer (20-die CoWoS interposer GDSII)
"""

from __future__ import annotations

import datetime
import math
import struct
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple


# =============================================================================
# GDSII Record Type & Data Type Constants (Stream Format Version 600)
# =============================================================================

# (record_type << 8) | data_type
REC_HEADER = 0x0002
REC_BGNLIB = 0x0102
REC_LIBNAME = 0x0206
REC_UNITS = 0x0305
REC_ENDLIB = 0x0400
REC_BGNSTR = 0x0502
REC_STRNAME = 0x0606
REC_ENDSTR = 0x0700
REC_BOUNDARY = 0x0800
REC_PATH = 0x0900
REC_SREF = 0x0A00
REC_AREF = 0x0B00
REC_TEXT = 0x0C00
REC_LAYER = 0x0D02
REC_DATATYPE = 0x0E02
REC_WIDTH = 0x0F03
REC_XY = 0x1003
REC_ENDEL = 0x1100
REC_SNAME = 0x1206
REC_COLROW = 0x1302
REC_TEXTTYPE = 0x1602
REC_PRESENTATION = 0x1701
REC_STRING = 0x1906
REC_STRANS = 0x1A01
REC_MAG = 0x1B05
REC_ANGLE = 0x1C05

RECORD_NAMES: Dict[int, str] = {
    REC_HEADER: "HEADER",
    REC_BGNLIB: "BGNLIB",
    REC_LIBNAME: "LIBNAME",
    REC_UNITS: "UNITS",
    REC_ENDLIB: "ENDLIB",
    REC_BGNSTR: "BGNSTR",
    REC_STRNAME: "STRNAME",
    REC_ENDSTR: "ENDSTR",
    REC_BOUNDARY: "BOUNDARY",
    REC_PATH: "PATH",
    REC_SREF: "SREF",
    REC_AREF: "AREF",
    REC_TEXT: "TEXT",
    REC_LAYER: "LAYER",
    REC_DATATYPE: "DATATYPE",
    REC_WIDTH: "WIDTH",
    REC_XY: "XY",
    REC_ENDEL: "ENDEL",
    REC_SNAME: "SNAME",
    REC_COLROW: "COLROW",
    REC_TEXTTYPE: "TEXTTYPE",
    REC_PRESENTATION: "PRESENTATION",
    REC_STRING: "STRING",
    REC_STRANS: "STRANS",
    REC_MAG: "MAG",
    REC_ANGLE: "ANGLE",
}


# =============================================================================
# GDSII 8-Byte Real64 Encoding / Decoding (Excess-64 Base-16)
# =============================================================================

def float_to_gds_real64(value: float) -> bytes:
    """Encode Python float into 8-byte GDSII excess-64 base-16 real format."""
    if value == 0.0:
        return b"\x00" * 8

    sign = 0x80 if value < 0.0 else 0x00
    val = abs(value)

    # Normalize so that 1/16 <= mantissa < 1.0: val = mantissa * 16^exp
    exp = 0
    while val >= 1.0:
        val /= 16.0
        exp += 1
    while val < 0.0625:
        val *= 16.0
        exp -= 1

    biased_exp = exp + 64
    if not (0 <= biased_exp <= 127):
        raise ValueError(f"Value {value} out of GDSII real64 exponent range")

    mantissa = int(round(val * (1 << 56)))
    if mantissa == (1 << 56):
        mantissa >>= 4
        biased_exp += 1
        if biased_exp > 127:
            raise ValueError(f"Value {value} overflowed GDSII real64 exponent")

    header_byte = sign | (biased_exp & 0x7F)
    mantissa_bytes = mantissa.to_bytes(7, byteorder="big", signed=False)
    return bytes([header_byte]) + mantissa_bytes


def gds_real64_to_float(raw: bytes) -> float:
    """Decode 8-byte GDSII excess-64 base-16 real format into Python float."""
    if len(raw) != 8:
        raise ValueError(f"Expected 8 bytes for GDSII real64, got {len(raw)}")
    if raw == b"\x00" * 8:
        return 0.0

    sign = -1.0 if (raw[0] & 0x80) else 1.0
    biased_exp = raw[0] & 0x7F
    exp = biased_exp - 64
    mantissa = int.from_bytes(raw[1:8], byteorder="big", signed=False) / float(1 << 56)
    return sign * mantissa * (16.0 ** exp)


# =============================================================================
# Low-Level Record Packing
# =============================================================================

def _pack_record(rec_code: int, payload: bytes = b"") -> bytes:
    if len(payload) % 2 != 0:
        raise ValueError(f"GDSII payload must have even byte length, got {len(payload)}")
    total_len = 4 + len(payload)
    if total_len > 0xFFFF:
        raise ValueError(f"GDSII record length {total_len} exceeds 65535 bytes")
    return struct.pack(">HH", total_len, rec_code) + payload


def _pack_int16(rec_code: int, *values: int) -> bytes:
    payload = struct.pack(f">{len(values)}h", *values)
    return _pack_record(rec_code, payload)


def _pack_int32(rec_code: int, *values: int) -> bytes:
    payload = struct.pack(f">{len(values)}i", *values)
    return _pack_record(rec_code, payload)


def _pack_ascii(rec_code: int, text: str) -> bytes:
    encoded = text.encode("ascii", errors="replace")
    if len(encoded) % 2 == 1:
        encoded += b"\x00"
    return _pack_record(rec_code, encoded)


def _pack_timestamp(rec_code: int, dt: Optional[datetime.datetime] = None) -> bytes:
    if dt is None:
        dt = datetime.datetime(2026, 1, 1, 0, 0, 0)
    # GDSII year convention: full year or year-1900; KLayout accepts both, modern tools use year
    vals = (
        dt.year, dt.month, dt.day, dt.hour, dt.minute, dt.second,
        dt.year, dt.month, dt.day, dt.hour, dt.minute, dt.second,
    )
    return _pack_int16(rec_code, *vals)


# =============================================================================
# High-Level GDSII Cell & Library Writer
# =============================================================================

@dataclass
class GdsCell:
    name: str
    elements: List[bytes] = field(default_factory=list)
    polygon_count: int = 0
    sref_count: int = 0
    text_count: int = 0
    path_count: int = 0

    def add_rect(
        self,
        layer: int,
        datatype: int,
        x0_um: float,
        y0_um: float,
        x1_um: float,
        y1_um: float,
        dbu_per_um: float = 1000.0,
    ) -> None:
        ix0 = int(round(x0_um * dbu_per_um))
        iy0 = int(round(y0_um * dbu_per_um))
        ix1 = int(round(x1_um * dbu_per_um))
        iy1 = int(round(y1_um * dbu_per_um))
        if ix1 < ix0:
            ix0, ix1 = ix1, ix0
        if iy1 < iy0:
            iy0, iy1 = iy1, iy0
        pts = (ix0, iy0, ix1, iy0, ix1, iy1, ix0, iy1, ix0, iy0)
        el = b"".join([
            _pack_record(REC_BOUNDARY),
            _pack_int16(REC_LAYER, layer),
            _pack_int16(REC_DATATYPE, datatype),
            _pack_int32(REC_XY, *pts),
            _pack_record(REC_ENDEL),
        ])
        self.elements.append(el)
        self.polygon_count += 1

    def add_polygon(
        self,
        layer: int,
        datatype: int,
        points_um: Sequence[Tuple[float, float]],
        dbu_per_um: float = 1000.0,
    ) -> None:
        if len(points_um) < 3:
            raise ValueError("Polygon requires at least 3 points")
        pts_list: List[Tuple[int, int]] = [
            (int(round(x * dbu_per_um)), int(round(y * dbu_per_um))) for x, y in points_um
        ]
        if pts_list[0] != pts_list[-1]:
            pts_list.append(pts_list[0])
        flat: List[int] = []
        for x, y in pts_list:
            flat.extend((x, y))
        el = b"".join([
            _pack_record(REC_BOUNDARY),
            _pack_int16(REC_LAYER, layer),
            _pack_int16(REC_DATATYPE, datatype),
            _pack_int32(REC_XY, *flat),
            _pack_record(REC_ENDEL),
        ])
        self.elements.append(el)
        self.polygon_count += 1

    def add_path(
        self,
        layer: int,
        datatype: int,
        width_um: float,
        points_um: Sequence[Tuple[float, float]],
        dbu_per_um: float = 1000.0,
    ) -> None:
        if len(points_um) < 2:
            raise ValueError("Path requires at least 2 points")
        flat: List[int] = []
        for x, y in points_um:
            flat.extend((int(round(x * dbu_per_um)), int(round(y * dbu_per_um))))
        el = b"".join([
            _pack_record(REC_PATH),
            _pack_int16(REC_LAYER, layer),
            _pack_int16(REC_DATATYPE, datatype),
            _pack_int32(REC_WIDTH, max(1, int(round(width_um * dbu_per_um)))),
            _pack_int32(REC_XY, *flat),
            _pack_record(REC_ENDEL),
        ])
        self.elements.append(el)
        self.path_count += 1

    def add_sref(
        self,
        sname: str,
        x_um: float,
        y_um: float,
        angle_deg: float = 0.0,
        mirror_x: bool = False,
        dbu_per_um: float = 1000.0,
    ) -> None:
        ix = int(round(x_um * dbu_per_um))
        iy = int(round(y_um * dbu_per_um))
        parts = [
            _pack_record(REC_SREF),
            _pack_ascii(REC_SNAME, sname),
        ]
        if mirror_x or abs(angle_deg) > 1e-6:
            strans = 0x8000 if mirror_x else 0x0000
            parts.append(_pack_record(REC_STRANS, struct.pack(">H", strans)))
            if abs(angle_deg) > 1e-6:
                parts.append(_pack_record(REC_ANGLE, float_to_gds_real64(angle_deg)))
        parts.append(_pack_int32(REC_XY, ix, iy))
        parts.append(_pack_record(REC_ENDEL))
        self.elements.append(b"".join(parts))
        self.sref_count += 1

    def add_text(
        self,
        layer: int,
        texttype: int,
        text: str,
        x_um: float,
        y_um: float,
        dbu_per_um: float = 1000.0,
    ) -> None:
        ix = int(round(x_um * dbu_per_um))
        iy = int(round(y_um * dbu_per_um))
        el = b"".join([
            _pack_record(REC_TEXT),
            _pack_int16(REC_LAYER, layer),
            _pack_int16(REC_TEXTTYPE, texttype),
            _pack_int32(REC_XY, ix, iy),
            _pack_ascii(REC_STRING, text),
            _pack_record(REC_ENDEL),
        ])
        self.elements.append(el)
        self.text_count += 1

    def to_bytes(self, timestamp: Optional[datetime.datetime] = None) -> bytes:
        return b"".join([
            _pack_timestamp(REC_BGNSTR, timestamp),
            _pack_ascii(REC_STRNAME, self.name),
            *self.elements,
            _pack_record(REC_ENDSTR),
        ])


class GdsWriter:
    """Builds and writes a valid binary GDSII v600 stream file."""

    def __init__(
        self,
        lib_name: str,
        user_unit_um: float = 1e-3,
        dbu_meters: float = 1e-9,
        timestamp: Optional[datetime.datetime] = None,
    ) -> None:
        self.lib_name = lib_name
        self.user_unit_um = user_unit_um     # 0.001 um per DBU (1 nm DBU)
        self.dbu_meters = dbu_meters         # 1e-9 meters per DBU
        self.dbu_per_um = 1.0 / user_unit_um
        self.timestamp = timestamp or datetime.datetime(2026, 1, 1, 0, 0, 0)
        self.cells: Dict[str, GdsCell] = {}
        self.cell_order: List[str] = []

    def add_cell(self, name: str) -> GdsCell:
        if name in self.cells:
            return self.cells[name]
        cell = GdsCell(name=name)
        self.cells[name] = cell
        self.cell_order.append(name)
        return cell

    def to_bytes(self) -> bytes:
        units_payload = float_to_gds_real64(self.user_unit_um) + float_to_gds_real64(self.dbu_meters)
        chunks = [
            _pack_int16(REC_HEADER, 600),
            _pack_timestamp(REC_BGNLIB, self.timestamp),
            _pack_ascii(REC_LIBNAME, self.lib_name),
            _pack_record(REC_UNITS, units_payload),
        ]
        for cname in self.cell_order:
            chunks.append(self.cells[cname].to_bytes(self.timestamp))
        chunks.append(_pack_record(REC_ENDLIB))
        return b"".join(chunks)

    def write(self, path: Path) -> Dict[str, int]:
        raw = self.to_bytes()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)
        return {
            "bytes": len(raw),
            "cells": len(self.cell_order),
            "polygons": sum(c.polygon_count for c in self.cells.values()),
            "paths": sum(c.path_count for c in self.cells.values()),
            "srefs": sum(c.sref_count for c in self.cells.values()),
            "texts": sum(c.text_count for c in self.cells.values()),
        }


# =============================================================================
# Binary GDSII Stream Parser & Structural Verifier
# =============================================================================

@dataclass
class GdsSummary:
    version: int
    lib_name: str
    user_unit: float
    dbu_meters: float
    record_count: int
    record_histogram: Dict[str, int]
    structures: List[str]
    boundary_count: int
    path_count: int
    sref_count: int
    text_count: int
    layers_used: List[int]
    sref_targets: List[str]
    unresolved_srefs: List[str]
    closed_polygons_ok: bool
    file_bytes: int


def parse_gds(path: Path) -> GdsSummary:
    """Parse and strictly validate a binary GDSII v600 stream file."""
    data = path.read_bytes()
    n = len(data)
    if n < 12:
        raise ValueError(f"GDSII file too short ({n} bytes): {path}")

    pos = 0
    version = -1
    lib_name = ""
    user_unit = 0.0
    dbu_meters = 0.0
    record_count = 0
    histogram: Dict[str, int] = {}
    structures: List[str] = []
    layers_used = set()
    sref_targets: List[str] = []

    in_lib = False
    in_str = False
    cur_elem: Optional[str] = None
    saw_endlib = False
    closed_polygons_ok = True
    boundary_count = 0
    path_count = 0
    sref_count = 0
    text_count = 0

    while pos < n:
        if pos + 4 > n:
            raise ValueError(f"Truncated GDSII record header at byte {pos}")
        rec_len, rec_code = struct.unpack_from(">HH", data, pos)
        if rec_len < 4 or (rec_len % 2 != 0):
            raise ValueError(f"Invalid GDSII record length {rec_len} at byte {pos}")
        if pos + rec_len > n:
            raise ValueError(f"Truncated GDSII record payload at byte {pos} (need {rec_len}, have {n - pos})")

        payload = data[pos + 4 : pos + rec_len]
        pos += rec_len
        record_count += 1
        rname = RECORD_NAMES.get(rec_code, f"0x{rec_code:04X}")
        histogram[rname] = histogram.get(rname, 0) + 1

        if rec_code == REC_HEADER:
            if len(payload) != 2:
                raise ValueError("HEADER payload must be 2 bytes")
            (version,) = struct.unpack(">h", payload)
        elif rec_code == REC_BGNLIB:
            if len(payload) != 24:
                raise ValueError("BGNLIB payload must be 24 bytes")
            in_lib = True
        elif rec_code == REC_LIBNAME:
            lib_name = payload.rstrip(b"\x00").decode("ascii")
        elif rec_code == REC_UNITS:
            if len(payload) != 16:
                raise ValueError("UNITS payload must be 16 bytes")
            user_unit = gds_real64_to_float(payload[0:8])
            dbu_meters = gds_real64_to_float(payload[8:16])
        elif rec_code == REC_BGNSTR:
            if not in_lib or in_str:
                raise ValueError("Unexpected BGNSTR outside library or nested inside structure")
            in_str = True
        elif rec_code == REC_STRNAME:
            sname = payload.rstrip(b"\x00").decode("ascii")
            structures.append(sname)
        elif rec_code == REC_ENDSTR:
            if not in_str or cur_elem is not None:
                raise ValueError("Unexpected ENDSTR")
            in_str = False
        elif rec_code == REC_BOUNDARY:
            cur_elem = "BOUNDARY"
            boundary_count += 1
        elif rec_code == REC_PATH:
            cur_elem = "PATH"
            path_count += 1
        elif rec_code == REC_SREF:
            cur_elem = "SREF"
            sref_count += 1
        elif rec_code == REC_TEXT:
            cur_elem = "TEXT"
            text_count += 1
        elif rec_code == REC_LAYER:
            (lyr,) = struct.unpack(">h", payload)
            layers_used.add(lyr)
        elif rec_code == REC_SNAME:
            target = payload.rstrip(b"\x00").decode("ascii")
            sref_targets.append(target)
        elif rec_code == REC_XY:
            if len(payload) % 8 != 0 or len(payload) == 0:
                raise ValueError(f"Invalid XY payload length {len(payload)}")
            n_pts = len(payload) // 8
            coords = struct.unpack(f">{n_pts * 2}i", payload)
            if cur_elem == "BOUNDARY":
                if n_pts < 4 or (coords[0], coords[1]) != (coords[-2], coords[-1]):
                    closed_polygons_ok = False
        elif rec_code == REC_ENDEL:
            if cur_elem is None:
                raise ValueError("Unexpected ENDEL outside element")
            cur_elem = None
        elif rec_code == REC_ENDLIB:
            if in_str or cur_elem is not None:
                raise ValueError("ENDLIB encountered before ENDSTR/ENDEL")
            saw_endlib = True
            in_lib = False
            break

    if not saw_endlib:
        raise ValueError("Missing ENDLIB record in GDSII stream")
    if pos != n:
        raise ValueError(f"Trailing {n - pos} bytes after ENDLIB")

    struct_set = set(structures)
    unresolved = sorted({t for t in sref_targets if t not in struct_set})

    return GdsSummary(
        version=version,
        lib_name=lib_name,
        user_unit=user_unit,
        dbu_meters=dbu_meters,
        record_count=record_count,
        record_histogram=histogram,
        structures=structures,
        boundary_count=boundary_count,
        path_count=path_count,
        sref_count=sref_count,
        text_count=text_count,
        layers_used=sorted(layers_used),
        sref_targets=sorted(set(sref_targets)),
        unresolved_srefs=unresolved,
        closed_polygons_ok=closed_polygons_ok,
        file_bytes=n,
    )
