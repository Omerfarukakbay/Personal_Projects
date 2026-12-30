#!/usr/bin/env bash
# CAN controller: clean bus and disturbed bus, about 5 minutes. Runs 1 and 2 are also judged by sigrok's decoder
# (without remote frames: sigrok 0.5 wrongly expects data bytes in a remote frame with a length above 0).
set -euo pipefail
cd "$(dirname "$0")/.."; . scripts/env.sh
vsim tb_can rtl/can_core.v sim/tb_can.sv
N=${N:-300}; run() { timeout 280 "$OBJ/tb_can/Vtb_can" +n=$N "$@" | grep -v '^- '; }
run +s=1 +exact +nortr +out=build/c1 & run +s=2 +exact +nortr +out=build/c2 & wait
for k in 3 4 5 6 7 8 9 10; do run +s=$k +out=build/c$k & [ $((k % 4)) = 2 ] && wait; done; wait
for k in 21 22 23 24; do run +s=$k +noise=6000 +out=build/n$k & done; wait
/usr/bin/python3 sim/judge.py build/c1; /usr/bin/python3 sim/judge.py build/c2
