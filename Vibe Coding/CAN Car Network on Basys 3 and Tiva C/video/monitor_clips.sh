#!/usr/bin/env bash
# Computes the monitor clips from the real Verilog and the ECU's real C code (about 1 to 2 minutes of computing per second of picture).
set -euo pipefail
cd "$(dirname "$0")/.."; [ -x build/screen ] || scripts/build_screen.sh; mkdir -p build/clips
for n in drive silent disturb destroy; do
  build/screen video/material/$n.txt build/clips/ 2 | ffmpeg -y -loglevel error -f rawvideo -pix_fmt rgb24 -s 800x600 -r 36.1 -i - -c:v libx264 -crf 14 -preset slow -pix_fmt yuv444p -r 30 video/material/$n.mp4 &
done; wait
