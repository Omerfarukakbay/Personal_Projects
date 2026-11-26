"""Golden model for week 6: 16-element dot product (dot16).
One fixed weight vector w[0..15] (stored in the weight ROM) and T input vectors x.
For each x the hardware computes acc = sum(w[i] * x[i]) with the same MAC as week 5
(Q1.7 inputs, Q2.14 products, 24-bit saturating accumulator), then rounds to Q1.7.

Writes, next to this script:
  weights.mem   16 lines, w[i] as 2-digit hex       ($readmemh into the ROM)
  x_tests.mem   16*T lines, x vectors one after another
  dot16_expected.mem  T lines: "acc_hex q17_hex" (24-bit acc, 8-bit rounded result)
"""
import os
import random
from golden_mac import mac_step, round_q

N = 16      # vector length
T = 8       # number of test vectors

def dot16(w, x):
    acc = 0
    for wi, xi in zip(w, x):
        acc = mac_step(acc, wi, xi)          # same saturating MAC as week 5
    return acc

if __name__ == "__main__":
    random.seed(6)
    w = [random.randint(-128, 127) for _ in range(N)]
    tests = [
        [127] * N,                            # all max
        [-128] * N,                           # all min
        [0] * N,                              # zeros
        [64 if i % 2 == 0 else -64 for i in range(N)],   # alternating +-0.5
    ] + [[random.randint(-128, 127) for _ in range(N)] for _ in range(T - 4)]

    here = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(here, "weights.mem"), "w") as f:
        f.write("\n".join(f"{v & 0xFF:02x}" for v in w) + "\n")
    with open(os.path.join(here, "x_tests.mem"), "w") as f:
        f.write("\n".join(f"{v & 0xFF:02x}" for x in tests for v in x) + "\n")
    lines = []
    for x in tests:
        acc = dot16(w, x)
        lines.append(f"{acc & 0xFFFFFF:06x} {round_q(acc) & 0xFF:02x}")
    with open(os.path.join(here, "dot16_expected.mem"), "w") as f:
        f.write("\n".join(lines) + "\n")

    print("weights:", w)
    for x, l in zip(tests, lines):
        acc = int(l.split()[0], 16)
        acc = acc - (1 << 24) if acc >> 23 else acc
        print(f"acc = {l.split()[0]} ({acc / 2**14:+.4f})  q1.7 = {l.split()[1]}   x[0..3] = {x[:4]}")
    # sanity: the largest possible |acc| is 16 * 16384 = 262144, far below the 24-bit limit
    assert max(abs(int(l.split()[0], 16) - ((1 << 24) if int(l.split()[0], 16) >> 23 else 0)) for l in lines) <= 16 * 16384
    print("self-checks passed")
