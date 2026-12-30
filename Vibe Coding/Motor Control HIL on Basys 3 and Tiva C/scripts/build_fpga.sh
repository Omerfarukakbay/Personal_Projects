#!/usr/bin/env bash
# Verilog -> bitstream with open-source tools: Yosys, nextpnr-xilinx (openXC7), Project X-Ray.
set -euo pipefail
cd "$(dirname "$0")/.."
T=${TOOLS:-$PWD/.tools}
XC=$T/apio/packages/openxc7
DB=$XC/share/nextpnr/external/prjxray-db/artix7
CHIP=$XC/share/nextpnr/himbaechel/xilinx/chipdb-xc7a50t.bin   # the 35T is a 50T die
PART=xc7a35tcpg236-1
export PATH="$T/oss/oss-cad-suite/bin:$PATH"
mkdir -p build
yosys -q -l build/yosys.log -p "read_verilog -Irtl $(echo rtl/*.v); \
   synth_xilinx -flatten -abc9 -arch xc7 -top hil_top; stat -tech xilinx; write_json build/hil.json"
"$XC/bin/nextpnr-xilinx" --device $PART --chipdb "$CHIP" -o xdc=constraints/basys3.xdc -o fasm=build/hil.fasm \
   --json build/hil.json --freq 100 --seed "${SEED:-3}" --report build/timing.json ${NPNR_ARGS:-} \
   -l build/nextpnr.log -q
"$XC/bin/fasm2frames" --part $PART --db-root "$DB" build/hil.fasm > build/hil.frames
"$XC/bin/xc7frames2bit" --part_file "$DB/$PART/part.yaml" --part_name $PART \
   --frm_file build/hil.frames --output_file build/hil.bit
ls -l build/hil.bit
