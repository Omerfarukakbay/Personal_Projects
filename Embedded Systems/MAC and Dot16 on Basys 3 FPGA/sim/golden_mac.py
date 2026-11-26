"""Golden model for the Phase 2 MAC (session 4.4).
Q1.7 signed inputs (8 bit), product Q2.14 (16 bit), accumulator ACC_W bits.
The Verilog MAC must match these outputs bit for bit.
"""
import random

DATA_W = 8        # input width, Q1.7 (1 sign bit, 7 fraction bits)
FRAC_W = 7
ACC_W = 24        # accumulator width (product is 16 bits, +8 bits of headroom)
SATURATE = True   # True: clamp on overflow, False: wrap like plain Verilog

def to_signed(x, w):
    x &= (1 << w) - 1
    return x - (1 << w) if x >> (w - 1) else x

def mac_step(acc, a, b, acc_w=ACC_W, saturate=SATURATE):
    """acc, a, b are signed Python ints (raw integers, not floats)."""
    full = acc + a * b                  # exact result, no overflow in Python
    lo, hi = -(1 << (acc_w - 1)), (1 << (acc_w - 1)) - 1
    if saturate:
        return max(lo, min(hi, full))
    return to_signed(full, acc_w)       # wrap

def round_q(acc):
    """Q2.14 accumulator -> Q1.7: round half up, then clamp to 8 bits."""
    return max(-128, min(127, (acc + (1 << (FRAC_W - 1))) >> FRAC_W))

def gen_vectors(n=1000, seed=1):
    random.seed(seed)
    corner = [(-128, -128), (-128, 127), (127, 127), (-1, -1), (0, 0), (1, -1)]
    pairs = corner + [(random.randint(-128, 127), random.randint(-128, 127))
                      for _ in range(n - len(corner))]
    acc = 0
    lines = []
    for a, b in pairs:
        acc = mac_step(acc, a, b)
        # hex of a, b as 8-bit two's complement, expected acc as ACC_W-bit two's complement
        lines.append(f"{a & 0xFF:02x} {b & 0xFF:02x} {acc & ((1 << ACC_W) - 1):06x}")
    return lines

if __name__ == "__main__":
    lines = gen_vectors()
    with open("vectors.txt", "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"wrote {len(lines)} vectors; first 3:", *lines[:3], sep="\n  ")
    # sanity: Q1.7 meaning, 0.5 * 0.5 = 0.25 -> raw 64*64 = 4096 -> 4096 / 2**14 = 0.25
    assert mac_step(0, 64, 64) == 4096
