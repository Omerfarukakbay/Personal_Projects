"""Hardware test of the Tiva C alone: random but plausible sensor data goes to the board and to
the PC build of the same control.c. Every output must be bit-identical."""
import random, struct, sys, time
from hil import protocol as P
from hil.link import Tiva
from hil.sil import Controller, PARAMS
n = int(sys.argv[1]) if len(sys.argv) > 1 else 3000
baud = int(sys.argv[2]) if len(sys.argv) > 2 else 921600
rnd = random.Random(3); t, c = Tiva(baud=baud), Controller()
def par(k, v): t.param(k, v); c.param(k, v)
t.param("HW_MODE", 0); par("RESET", 0); par("ENABLE", 1); par("I_MAX", 9.5)
pos = v = 0.0; bad = 0; cyc = []; seen = set(); t0 = time.time()
for k in range(1, n + 1):
    if k % 400 == 0:
        par("CLEAR", 1); par("MODE", rnd.randint(0, 2)); par("ENABLE", 1)
    if k % 97 == 0: par("TARGET", rnd.uniform(-300, 300))
    v += rnd.uniform(-1, 1) - v * .02; pos += v
    sense = (int(pos) & 0xFFFF, int(rnd.gauss(0, 60)), 24000)
    raw = P.frame(P.SENSE, k, struct.pack("<HhHB", *sense, 0))
    _, (duty, en), tm = t.control_raw(raw, k)
    w = c.step(sense); cyc.append(tm[2]); seen.add(tm[0])
    if (duty, en, tm[0], tm[1], *tm[3:]) != (w.duty, w.enable, w.state, w.faults, w.w, w.i_ref, w.w_ref):
        bad += 1
        if bad < 4: print(k, (duty, en, tm), w.duty, w.enable, w.state, w.faults, w.w, w.i_ref, w.w_ref)
dt = time.time() - t0
print(f"Tiva C vs PC build: {n} steps, {bad} mismatches, states seen {sorted(seen)}, {t.retries} retries, "
      f"control step max {max(cyc)} cycles = {max(cyc)/80:.1f} us, {n/dt:.0f} steps/s: {'PASS' if not bad else 'FAIL'}")
sys.exit(bool(bad))
