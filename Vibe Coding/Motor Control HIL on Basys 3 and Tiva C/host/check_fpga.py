"""Hardware test of the FPGA alone: random commands, loads, faults and motor parameters.
Every sensor value and every internal state must equal the Python model."""
import random, sys, time
from hil.link import Fpga
from hil.params import *
from hil.plant import Plant

n = int(sys.argv[1]) if len(sys.argv) > 1 else 5000
rnd = random.Random(int(sys.argv[2]) if len(sys.argv) > 2 else 7)
f, p = Fpga(), Plant()
assert f.write("ID", 0) == ID_VALUE, "unexpected FPGA design"
f.write("USB_MODE", 1); f.write("CTRL", 1); f.set_motor(Motor())
for r in ("ILOAD", "FAULT", "NOISE"): f.write(r, 0)
def w(k, v): f.write(k, v); p.write(k, v)
bad = 0; t0 = time.time(); duty = 0
for k in range(1, n + 1):
    if k % 50 == 1: duty = rnd.randint(-32768, 32767)
    r = rnd.random()
    if r < .01: w("ILOAD", amps_to_i25(rnd.uniform(-12, 12)))
    elif r < .02: w("FAULT", rnd.choice([0, 0, 1, 2, 4, 8]))
    elif r < .03: w("NOISE", rnd.randint(0, 1))
    elif r < .035:
        for a, b in coeffs(Motor(R=rnd.uniform(.5, 2), J=rnd.uniform(1e-5, 6e-5), vbus=rnd.uniform(12, 30))).items(): w(a, b)
    en = rnd.random() > .02
    _, s, t = f.step(k & 0xFFFF, duty, en)
    want = p.period(duty, int(en)), (p.i25, p.w25, p.theta32)
    if (s, t) != want:
        bad += 1
        if bad < 5: print(k, (s, t), want)
dt = time.time() - t0
print(f"FPGA vs model: {n} control periods = {n*100} motor steps, {bad} mismatches, "
      f"{f.retries} retries, {n/dt:.0f} periods/s: {'PASS' if not bad else 'FAIL'}")
sys.exit(bool(bad))
