#!/usr/bin/env bash
# Downloads the FPGA tools into .tools/ (about 5 GB) and the Python packages into .venv/. No root needed.
# From the distribution:  sudo apt install gcc-arm-none-eabi libnewlib-arm-none-eabi lm4flash openocd sigrok-cli sigrok-firmware-fx2lafw ffmpeg
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p .tools/oss
curl -fL https://github.com/YosysHQ/oss-cad-suite-build/releases/download/2026-12-21/oss-cad-suite-linux-x64-20261221.tgz | tar xz -C .tools/oss
python3 -m venv .tools/venv && .tools/venv/bin/pip install apio==1.7.0
APIO_HOME=$PWD/.tools/apio .tools/venv/bin/apio packages install     # includes openXC7: nextpnr-xilinx, Project X-Ray
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
