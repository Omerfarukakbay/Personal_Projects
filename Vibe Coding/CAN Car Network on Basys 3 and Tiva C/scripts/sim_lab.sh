#!/usr/bin/env bash
# Complete FPGA design with a second CAN controller in the place of the Tiva C, and the mouse.
set -euo pipefail
cd "$(dirname "$0")/.."; . scripts/env.sh
vsim tb_lab $RTL sim/tb_lab.sv; vsim tb_mouse rtl/ps2_mouse.v sim/tb_mouse.sv
timeout 280 "$OBJ/tb_lab/Vtb_lab" | grep -v '^- '; timeout 100 "$OBJ/tb_mouse/Vtb_mouse" | grep -v '^- ' | grep -v " ok$"
