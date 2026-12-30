"""Breaks the encoder at 100 different moments (simulation): the diagnosis must not depend on the exact time."""
import sys
from collections import Counter
from hil.params import *
from hil.plant import Plant
from hil.sil import Controller, fault_names


def run(t_fault, bit, speed):
    c, p = Controller(), Plant(); p.write("NOISE", 1); c.param("ENABLE", 1); c.param("TARGET", speed); d = 0, 0
    for k in range(t_fault + 400):
        if k == t_fault: p.write("FAULT", bit)
        t = c.step(p.period(*d)); d = t.duty, t.enable
        if t.faults: return fault_names(t.faults), k - t_fault
    return "none", 400


if __name__ == "__main__":
    good = True
    for bit, name in ((F_ENC_FREEZE, "encoder cut"), (F_ENC_A_STUCK, "line A stuck")):
        for speed in (100.0, 200.0, -300.0):
            R = [run(800 + k, bit, speed) for k in range(0, 100, 2)]; n = Counter(r[0] for r in R); ok = set(n) == {"ENCODER"}; good &= ok
            print(f"{'PASS' if ok else 'FAIL'}  {name}, {speed:.0f} rad/s: {dict(n)}, slowest {max(r[1] for r in R) / 10:.1f} ms")
    sys.exit(not good)
