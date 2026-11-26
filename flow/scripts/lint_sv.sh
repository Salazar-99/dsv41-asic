#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# flow/scripts/lint_sv.sh — Open-Source SystemVerilog-2012 Lint Runner
# Runs /opt/homebrew/bin/iverilog -g2012 -Wall -I rtl/include (and verilator --lint-only when installed).
# Temporary outputs are always written under /tmp/gc_eda_smoke/ so the workspace stays clean.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

IVERILOG_BIN="/opt/homebrew/bin/iverilog"
if [[ ! -x "${IVERILOG_BIN}" ]]; then
  IVERILOG_BIN="$(command -v iverilog || true)"
fi
VERILATOR_BIN="$(command -v verilator || true)"

INCLUDE_DIRS=("${REPO_ROOT}/rtl/include")
TOP_MODULE=""
OUT_DIR="/tmp/gc_eda_smoke/lint"
STRICT_VERILATOR=0
SV_FILES=()

usage() {
  cat <<EOF
Usage: $(basename "$0") [OPTIONS] [sv_files_or_dirs...]

Options:
  -I, --include DIR       Add include search directory (default includes rtl/include)
  -t, --top MODULE        Specify top module name for elaboration
  -o, --out-dir DIR       Scratch directory for compiled lint output (default: /tmp/gc_eda_smoke/lint)
      --require-verilator Fail if verilator is not installed
  -h, --help              Show this help message

If no files are passed, all .sv files under rtl/ (excluding rtl/include/) are linted.
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    -I|--include)
      INCLUDE_DIRS+=("$2")
      shift 2
      ;;
    -t|--top)
      TOP_MODULE="$2"
      shift 2
      ;;
    -o|--out-dir)
      OUT_DIR="$2"
      shift 2
      ;;
    --require-verilator)
      STRICT_VERILATOR=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    -*)
      echo "[lint_sv] ERROR: Unknown option: $1" >&2
      usage >&2
      exit 2
      ;;
    *)
      if [[ -d "$1" ]]; then
        while IFS= read -r f; do
          SV_FILES+=("$f")
        done < <(find "$1" -type f -name '*.sv' | sort)
      else
        SV_FILES+=("$1")
      fi
      shift
      ;;
  esac
done

if [[ ${#SV_FILES[@]} -eq 0 ]]; then
  if [[ -d "${REPO_ROOT}/rtl" ]]; then
    while IFS= read -r f; do
      SV_FILES+=("$f")
    done < <(find "${REPO_ROOT}/rtl" -type f -name '*.sv' ! -path "${REPO_ROOT}/rtl/include/*" | sort)
  fi
fi

if [[ ${#SV_FILES[@]} -eq 0 ]]; then
  echo "[lint_sv] ERROR: No SystemVerilog files specified or found." >&2
  exit 1
fi

mkdir -p "${OUT_DIR}"

if [[ -z "${IVERILOG_BIN}" ]]; then
  echo "[lint_sv] ERROR: iverilog not found at /opt/homebrew/bin/iverilog or in PATH." >&2
  exit 1
fi

IVERILOG_ARGS=(-g2012 -Wall)
for inc in "${INCLUDE_DIRS[@]}"; do
  IVERILOG_ARGS+=(-I "${inc}")
done
if [[ -n "${TOP_MODULE}" ]]; then
  IVERILOG_ARGS+=(-s "${TOP_MODULE}")
fi

# Prepend gc_pkg.sv automatically if present and not already in file list
PKG_FILE="${REPO_ROOT}/rtl/include/gc_pkg.sv"
COMPILE_LIST=()
if [[ -f "${PKG_FILE}" ]]; then
  ALREADY_HAS_PKG=0
  for f in "${SV_FILES[@]}"; do
    if [[ "$(basename "$f")" == "gc_pkg.sv" ]]; then
      ALREADY_HAS_PKG=1
      break
    fi
  done
  if [[ ${ALREADY_HAS_PKG} -eq 0 ]]; then
    COMPILE_LIST+=("${PKG_FILE}")
  fi
fi
COMPILE_LIST+=("${SV_FILES[@]}")

OUT_VVP="${OUT_DIR}/lint_check.vvp"
echo "[lint_sv] Running ${IVERILOG_BIN} ${IVERILOG_ARGS[*]} (${#COMPILE_LIST[@]} files)..."
"${IVERILOG_BIN}" "${IVERILOG_ARGS[@]}" -o "${OUT_VVP}" "${COMPILE_LIST[@]}"
echo "[lint_sv] iverilog -g2012 -Wall: PASS"

if [[ -n "${VERILATOR_BIN}" ]]; then
  VERILATOR_ARGS=(--lint-only -Wall --sv)
  for inc in "${INCLUDE_DIRS[@]}"; do
    VERILATOR_ARGS+=("-I${inc}")
  done
  if [[ -n "${TOP_MODULE}" ]]; then
    VERILATOR_ARGS+=(--top-module "${TOP_MODULE}")
  fi
  echo "[lint_sv] Running ${VERILATOR_BIN} ${VERILATOR_ARGS[*]}..."
  "${VERILATOR_BIN}" "${VERILATOR_ARGS[@]}" "${COMPILE_LIST[@]}"
  echo "[lint_sv] verilator --lint-only: PASS"
else
  if [[ ${STRICT_VERILATOR} -eq 1 ]]; then
    echo "[lint_sv] ERROR: verilator requested (--require-verilator) but not installed." >&2
    exit 1
  fi
  echo "[lint_sv] INFO: verilator not found in PATH; skipped verilator --lint-only."
fi

exit 0
