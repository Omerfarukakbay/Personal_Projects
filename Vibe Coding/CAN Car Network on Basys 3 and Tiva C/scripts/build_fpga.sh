#!/usr/bin/env bash
# Verilog -> bitstream with open-source tools: Yosys, nextpnr-xilinx (openXC7), Project X-Ray.
set -euo pipefail
cd "$(dirname "$0")/.."
T=${TOOLS:-$PWD/.tools}; [ -d "$T/oss" ] || T=$PWD/../motor-hil/.tools
XC=$T/apio/packages/openxc7
DB=$XC/share/nextpnr/external/prjxray-db/artix7
CHIP=$XC/share/nextpnr/himbaechel/xilinx/chipdb-xc7a50t.bin   # the 35T is a 50T die
PART=xc7a35tcpg236-1
export PATH="$T/oss/oss-cad-suite/bin:$PATH"
TOP=${1:?top module}; XDC=${2:?constraint file}; shift 2; SRC=$*; mkdir -p build
yosys -q -l build/yosys.log -p "read_verilog -Irtl $SRC; \
   synth_xilinx -flatten -abc9 -arch xc7 -top $TOP; stat -tech xilinx; write_json build/$TOP.json"
"$XC/bin/nextpnr-xilinx" --device $PART --chipdb "$CHIP" -o xdc=constraints/$XDC.xdc -o fasm=build/$TOP.fasm \
   --json build/$TOP.json --freq 100 --seed "${SEED:-5}" --report build/timing.json ${NPNR_ARGS:-} \
   -l build/nextpnr.log -q
"$XC/bin/fasm2frames" --part $PART --db-root "$DB" build/$TOP.fasm > build/$TOP.frames
"$XC/bin/xc7frames2bit" --part_file "$DB/$PART/part.yaml" --part_name $PART \
   --frm_file build/$TOP.frames --output_file build/$TOP.bit
ls -l build/$TOP.bit
