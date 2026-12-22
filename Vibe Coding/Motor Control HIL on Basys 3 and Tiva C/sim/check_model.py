"""How far is the FPGA's fixed-point motor from the true differential equations?

Reference: double precision RK4, averaged-voltage input, friction off (smooth problem).
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "host"))
from hil.params import *
from hil.plant import Plant, window_counts, compare_value

m = Motor(Tc=0.0)
p = Plant(m)
i = w = 0.0
def f(i, w, v): return (v - m.R*i - m.K*w)/m.L, (m.K*i - m.B*w)/m.J
ei = ew = 0.0
duties = [16000]*250 + [-12000]*250 + [30000]*200
act = 0
for d in duties:
    cmp_, neg = compare_value(act)
    for s in range(100):
        v = window_counts(cmp_)[s % 50] / 100 * m.vbus * (-1 if neg else 1)
        h = DT
        a = f(i, w, v); b = f(i+h/2*a[0], w+h/2*a[1], v)
        c = f(i+h/2*b[0], w+h/2*b[1], v); e = f(i+h*c[0], w+h*c[1], v)
        i += h/6*(a[0]+2*b[0]+2*c[0]+e[0]); w += h/6*(a[1]+2*b[1]+2*c[1]+e[1])
    p.period(d, 1)
    act = d          # the bridge applies a command one period later
    ei = max(ei, abs(p.i25/2**24*I_FS - i)); ew = max(ew, abs(p.w25/2**24*W_FS - w))
print(f"max |error| over {len(duties)*0.1:.0f} ms: current {ei*1000:.2f} mA, speed {ew:.4f} rad/s "
      f"(final speed {w:.1f} rad/s)")
sys.exit(0 if ei < 0.1 and ew < 0.5 else 1)
