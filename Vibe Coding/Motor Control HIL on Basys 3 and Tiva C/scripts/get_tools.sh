#!/usr/bin/env bash
# Downloads the FPGA tools and Python packages into .tools/ (about 5 GB, no root needed).
# The ARM compiler and the flasher come from the distribution:
#   sudo apt install gcc-arm-none-eabi libnewlib-arm-none-eabi lm4flash
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p .tools/oss && cd .tools
curl -fL https://github.com/YosysHQ/oss-cad-suite-build/releases/download/2026-12-21/oss-cad-suite-linux-x64-20261221.tgz | tar xz -C oss
python3 -m venv venv
./venv/bin/pip install apio==1.7.0 pyserial numpy matplotlib skia-python
APIO_HOME=$PWD/apio ./venv/bin/apio packages install     # includes openXC7: nextpnr-xilinx, Project X-Ray
