#!/usr/bin/env bash
# Builds build/screen: the picture on the monitor, computed from the real Verilog and the real C code of the ECU (sim/screen.cpp).
set -euo pipefail
cd "$(dirname "$0")/.."; . scripts/env.sh
for f in app uds isotp; do gcc -O2 -std=c11 -c firmware/$f.c -o "$OBJ/ecu_$f.o"; done; cp firmware/*.h sim/screen.cpp "$OBJ/"
verilator --cc --exe --build -j 4 -O3 -CFLAGS "-O3 -march=native -I$OBJ" --x-assign fast --noassert -Wno-fatal -Wno-lint -Wno-style --top-module screen_top -Irtl -Mdir "$OBJ/screen" \
  $RTL sim/screen_top.v "$OBJ/screen.cpp" "$OBJ"/ecu_{app,uds,isotp}.o > build/verilator_screen.log 2>&1 || { grep -i -A4 "error" build/verilator_screen.log | head -30; exit 1; }
cp "$OBJ/screen/Vscreen_top" build/screen
