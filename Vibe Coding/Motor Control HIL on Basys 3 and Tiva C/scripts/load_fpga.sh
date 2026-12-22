#!/usr/bin/env bash
# Loads the bitstream over USB. It is gone after a power cycle; the board's flash is not touched.
cd "$(dirname "$0")/.." && PATH="$PWD/.tools/oss/oss-cad-suite/bin:$PATH" openFPGALoader --board basys3 "${1:-prebuilt/hil.bit}"
