"""Directed saturation vectors for the week 5 testbench (step 2b).
The random vectors.txt never gets near the 24-bit limit, so this file uses a
16-bit accumulator to force both clamps: up to 7fff, then down to 8000.
Format per line: a b expected_acc (hex, acc as 16-bit two's complement).
"""
import os
from golden_mac import mac_step

ACC_W = 16
PAIRS = [(-128, -128)] * 3 + [(-128, 127)] * 3 + [(-128, 127)] * 6

if __name__ == "__main__":
    acc = 0
    lines = []
    for a, b in PAIRS:
        acc = mac_step(acc, a, b, acc_w=ACC_W, saturate=True)
        lines.append(f"{a & 0xFF:02x} {b & 0xFF:02x} {acc & ((1 << ACC_W) - 1):04x}")
    # write next to this script, no matter which folder the terminal is in
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "vectors_sat.txt")
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"wrote {len(lines)} vectors to {path}")
    print("acc values:", " ".join(l.split()[2] for l in lines))
    # expected from the instructor sheet
    assert [l.split()[2] for l in lines[:6]] == ["4000", "7fff", "7fff", "407f", "00ff", "c17f"]
    assert lines[-1].split()[2] == "8000"
    print("self-checks passed")
