#!/usr/bin/env bash
# Runs all simulations: model accuracy, lockstep (3 random seeds) and direct link.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-python3}; [ -x .tools/venv/bin/python ] && PY=.tools/venv/bin/python
[ -d .tools/oss/oss-cad-suite/bin ] && PATH="$PWD/.tools/oss/oss-cad-suite/bin:$PATH"
mkdir -p build
OBJ=$(mktemp -d); trap 'rm -rf "$OBJ"' EXIT        # Verilator's makefiles fail in paths with spaces
RTL=$(ls rtl/*.v)
build() { verilator --binary --timing -j 2 -O3 -Irtl -Wno-fatal -Wno-lint -Wno-style \
          --top-module "$1" -Mdir "$OBJ/$1" $RTL "sim/$1.sv" >"build/$1.log" 2>&1 || { cat "build/$1.log"; exit 1; }; }
"$PY" sim/check_model.py
build tb_lockstep & a=$!; build tb_direct & b=$!
build tb_mouse & c=$!
wait $a; wait $b; wait $c
pids=()
for s in 1 2 3; do
  ( "$PY" sim/gen_vectors.py $s "${PERIODS:-400}"
    "$OBJ"/tb_lockstep/Vtb_lockstep +stim=sim/vectors/stim_$s.txt +expect=sim/vectors/expect_$s.txt ) >"build/lockstep_$s.log" 2>&1 & pids+=($!)
done
"$OBJ"/tb_direct/Vtb_direct >build/direct.log 2>&1 & pids+=($!)
"$OBJ"/tb_mouse/Vtb_mouse >build/mouse.log 2>&1 & pids+=($!)
for p in "${pids[@]}"; do wait "$p" || true; done
cat build/lockstep_?.log build/direct.log build/mouse.log | grep -v -e '^- '
[ "$(cat build/lockstep_?.log build/direct.log build/mouse.log | grep -c PASS)" = 5 ] && echo "ALL SIMULATIONS PASS" || { echo "SIMULATION FAILURE"; exit 1; }
