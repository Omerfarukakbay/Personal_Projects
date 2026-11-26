"""Week 6 step 1: vectors for the wrapping MAC with a sticky overflow flag.
16-bit accumulator, SATURATE = False. Each line: a b expected_acc expected_ovf (hex).
ovf goes to 1 the first time a sum does not fit in 16 bits and stays 1 (sticky).
"""
import os
from golden_mac import mac_step

ACC_W = 16
PAIRS = [(-128, -128)] * 3 + [(-128, 127)] * 3 + [(-128, 127)] * 6

if __name__ == "__main__":
    lo, hi = -(1 << (ACC_W - 1)), (1 << (ACC_W - 1)) - 1
    acc, ovf, lines = 0, 0, []
    for a, b in PAIRS:
        if not (lo <= acc + a * b <= hi):
            ovf = 1                                   # sticky: never goes back to 0
        acc = mac_step(acc, a, b, acc_w=ACC_W, saturate=False)
        lines.append(f"{a & 0xFF:02x} {b & 0xFF:02x} {acc & 0xFFFF:04x} {ovf}")
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "vectors_wrap16.txt")
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"wrote {len(lines)} vectors to {path}")
    for l in lines:
        print(" ", l)
