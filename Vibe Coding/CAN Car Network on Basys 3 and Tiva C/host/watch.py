"""Only listens: writes down what somebody does with the mouse on the monitor.   .venv/bin/python host/watch.py [seconds] [file]"""
import sys, time
from bus import *
sec = float(sys.argv[1]) if len(sys.argv) > 1 else 60; out = open(sys.argv[2], "a") if len(sys.argv) > 2 else sys.stdout
def crc8(d):
    v = 0xFF
    for x in d:
        v ^= x
        for _ in range(8): v = (v << 1 ^ 0x1D if v & 0x80 else v << 1) & 0xFF
    return v ^ 0xFF
def say(t, m): print(f"{t:9.2f} s  {m}", file=out, flush=True)
with Bus(passive=True) as b:
    k = 0; end = time.time() + sec; seen = {0x0C0: None, 0x1A0: None}; state = {}; sp = None; hits = 0; hit_t = -9; stat = None; mem = None
    def put(t, name, v):
        if state.get(name, "ok") != v: state[name] = v; say(t, f"{name}: {v}")
    while time.time() < end:
        time.sleep(.05); ev = b.log[k:]; k = len(b.log)
        for e in ev:
            if e.kind == "rx" and e.id in seen:
                n = "engine" if e.id == 0x0C0 else "brakes"; good = e.data[7] == crc8(bytes([e.id & 255]) + e.data[:7]); p = seen[e.id]; seen[e.id] = e
                put(e.t, n, "wrong CRC" if not good else "counter frozen" if p and p.data[6] == e.data[6] else "ok")
                if n == "brakes":
                    v = int.from_bytes(e.data[:2], "big")
                    if sp is not None and abs(v - sp) >= 100: say(e.t, f"wheel or repair: speed {sp / 100:.1f} -> {v / 100:.1f} km/h")
                    sp = v
            elif e.kind == "hit":
                hits += 1
                if e.t - hit_t > .5: say(e.t, "bits are being disturbed")
                hit_t = e.t
            elif e.kind == "rx" and e.id == 0x2A0:
                s = ("too fast" if e.data[0] & 1 else "ok") if e.data[0] & 2 else "no speed"
                if s != stat: stat = s; say(e.t, f"ECU says: {s} ({int.from_bytes(e.data[1:3], 'big') / 100:.1f} km/h)")
            elif e.kind == "tx" and e.data[:2] == b"\x04\x14": say(e.t, "clear faults clicked")
            elif e.kind == "rx" and e.id == 0x7E8 and e.data[1:2] == b"\x59" or e.kind == "rx" and e.id == 0x7E8 and e.data[2:3] == b"\x59":
                if e.data != mem: mem = e.data; say(e.t, f"fault memory: {e.data.hex()}")
        if ev:
            for i, n in ((0x0C0, "engine"), (0x1A0, "brakes")):
                if seen[i] and ev[-1].t - seen[i].t > .1: put(ev[-1].t, n, "silent")
    say(b.log[-1].t, f"end: {len(b.log)} events, {hits} disturbed bits, {b.lost} lost")
