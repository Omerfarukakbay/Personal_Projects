#!/usr/bin/env bash
# Loads both boards. The FPGA comes first: its design keeps JC9 as an input, and the ECU program drives that wire.
#   scripts/load.sh            ready-made files from prebuilt/
#   scripts/load.sh build      files you built yourself
# The FPGA design is gone after a power cycle. The program on the Tiva C is replaced: save it first if you still need it.
set -euo pipefail
cd "$(dirname "$0")/.."; . scripts/env.sh
if [ "${1:-}" = build ]; then BIT=build/lab_top.bit; BIN=build/firmware/ecu.bin; else BIT=prebuilt/lab_top.bit; BIN=prebuilt/ecu.bin; fi
openFPGALoader --board basys3 $BIT
lm4flash -v $BIN
