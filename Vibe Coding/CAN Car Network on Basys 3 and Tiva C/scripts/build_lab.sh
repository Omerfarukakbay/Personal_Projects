#!/usr/bin/env bash
# Builds the FPGA design (build/lab_top.bit).
set -euo pipefail
cd "$(dirname "$0")/.."; . scripts/env.sh
TOOLS=$T scripts/build_fpga.sh lab_top lab $RTL
