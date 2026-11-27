#!/usr/bin/env bash
# Verifies all required ASIC EDA & Rust tools inside the gchip/gbox devcontainer.
set -euo pipefail

echo "================================================================"
echo " gchip / gbox ASIC DevContainer Environment Check"
echo "================================================================"

check_cmd() {
  local label="$1"
  local bin="$2"
  local ver_cmd="$3"
  if command -v "$bin" >/dev/null 2>&1; then
    local ver
    ver="$(eval "$ver_cmd" 2>&1 | head -n 1 || true)"
    printf "  [OK]   %-18s -> %s (%s)\n" "$label" "$(command -v "$bin")" "$ver"
  else
    printf "  [MISS] %-18s -> %s not found on PATH\n" "$label" "$bin"
  fi
}

check_cmd "OpenROAD"        openroad        "openroad -version"
check_cmd "Yosys"           yosys           "yosys -V"
check_cmd "OpenSTA"         sta             "sta -version"
check_cmd "KLayout"         klayout         "klayout -v"
check_cmd "Verilator"       verilator       "verilator --version"
check_cmd "Icarus Verilog"  iverilog        "iverilog -V"
check_cmd "Magic"           magic           "magic --version"
check_cmd "Netgen"          netgen          "netgen -batch quit"
check_cmd "LibreLane"       librelane       "librelane --version"
check_cmd "SiliconCompiler" sc              "sc --version"
check_cmd "Cargo (Rust)"    cargo           "cargo --version"
check_cmd "Python3 (venv)"  python3         "python3 --version"

echo "----------------------------------------------------------------"
python3 - <<'PY'
for pkg in ("librelane", "siliconcompiler", "lambdapdk", "cocotb", "klayout"):
    try:
        mod = __import__(pkg)
        ver = getattr(mod, "__version__", "installed")
        print(f"  [OK]   python:{pkg:<15} -> {ver}")
    except Exception as exc:
        print(f"  [MISS] python:{pkg:<15} -> {exc}")
PY
echo "================================================================"
