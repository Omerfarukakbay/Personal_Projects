"""Monte Carlo in simulation: random motors (R -20..+40 %, J x0.6..2, K +-5 %, friction, supply),
random speed targets and loads. Healthy motors must never raise a fault; with the current sensor
dead or the encoder frozen, how often and how fast is it noticed?"""
import random, sys
import numpy as np
from concurrent.futures import ProcessPoolExecutor
from hil.params import *
from hil.runner import run_sil
from hil.scenarios import Scenario, ON

def one(a):
    seed, fault = a
    r = random.Random(seed); n = Motor()
    m = Motor(R=n.R*r.uniform(.8, 1.4), J=n.J*r.uniform(.6, 2), K=n.K*r.uniform(.95, 1.05), Tc=n.Tc*r.uniform(.3, 2), vbus=r.uniform(20, 27))
    load = r.choice([-1, 1]) * r.uniform(0, 6)
    ev = ON + [(100, "c", "TARGET", r.uniform(-300, 300)), (600, "p", "ILOAD", amps_to_i25(load)), (1000, "c", "TARGET", r.uniform(-300, 300))]
    if fault: ev.append((1500, "p", "FAULT", fault))
    L = run_sil(Scenario("mc", "", 2000, ev, None, m))
    hit = np.where(L["faults"] > 0)[0]
    return (hit[0] if len(hit) else -1), int(L["faults"][-1]), abs(L["i"][1400:1500].mean()), abs(L["w"][1400:1500].mean())

if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 40
    with ProcessPoolExecutor(3) as ex:
        h = list(ex.map(one, [(s, 0) for s in range(2 * n)]))
        z = list(ex.map(one, [(s, F_ADC_ZERO) for s in range(n)]))
        e = list(ex.map(one, [(s, F_ENC_FREEZE) for s in range(n)]))
    false = [x for x in h if x[0] >= 0]
    print(f"healthy: {len(h)} random motors, {len(false)} false alarms", false[:5])
    big = [x for x in z if x[2] > 3]
    print(f"dead current sensor: noticed {sum(x[0] >= 1500 for x in z)}/{n}; with more than 3 A flowing {sum(x[0] >= 1500 for x in big)}/{len(big)}")
    fast = [x for x in e if x[3] > 60]
    t = [(x[0] - 1500) / 10 for x in fast if x[0] >= 1500]
    print(f"encoder frozen above 60 rad/s: noticed {len(t)}/{len(fast)}, slowest {max(t):.1f} ms")
    sys.exit(bool(false))
