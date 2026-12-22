"""Runs a scenario in simulation (SIL) or on the two boards (HIL) and returns the same log."""
import random, time
import numpy as np
from . import protocol as P
from .params import *
from .plant import Plant
from .sil import Controller

FIELDS = ["i25", "w25", "theta", "pos", "iadc", "duty", "enable", "state", "faults", "w_est", "i_ref", "w_ref", "cycles"]


def finish(rows, wall, retries=0):
    a = np.array(rows, dtype=np.float64)
    L = {f: a[:, k] for k, f in enumerate(FIELDS)}
    L["i"], L["w"] = L["i25"] / 2**24 * I_FS, L["w25"] / 2**24 * W_FS
    L["th"] = np.unwrap(L["theta"] / 65536, period=65536)
    L["wall"], L["retries"] = wall, retries
    return L


def run_sil(sc):
    c, p, d, rows, t0 = Controller(), Plant(sc.motor), (0, 0), [], time.time()
    for k in range(sc.ticks):
        for t, tgt, name, val in sc.events:
            if t == k:
                (c.param if tgt == "c" else p.write)(name, val)
        s = p.period(*d)
        t = c.step(s)
        d = (t.duty, t.enable)
        rows.append((p.i25, p.w25, p.theta32, s[0], s[1], t.duty, t.enable, t.state, t.faults, t.w, t.i_ref, t.w_ref, 0))
    return finish(rows, time.time() - t0)


class Corruptor:
    """Damages bytes at random in both directions, repeatably."""
    def __init__(self, rate, seed=1):
        self.rate, self.rnd, self.hits = rate, random.Random(seed), 0

    def __call__(self, data):
        b = bytearray(data)
        for k in range(len(b)):
            if self.rnd.random() < self.rate:
                b[k] ^= 1 << self.rnd.randrange(8)
                self.hits += 1
        return bytes(b)


def run_hil(sc, fpga, tiva, on_row=None):
    """The PC only forwards frames. SENSE and STEP frames pass through byte for byte, so their
    CRC protects the whole path from one board to the other."""
    corr = Corruptor(0.001) if sc.noisy_link else None
    r0 = fpga.retries + tiva.retries
    fpga.write("CTRL", 1)
    for r in ("ILOAD", "FAULT", "NOISE"):
        fpga.write(r, 0)
    fpga.set_motor(sc.motor)
    tiva.param("RESET", 0)
    fpga.corrupt = tiva.corrupt = corr
    raw, rows, t0 = P.frame(P.STEP, 1, P.pack_step(0, 0)), [], time.time()
    try:
        for k in range(sc.ticks):
            for t, tgt, name, val in sc.events:
                if t == k:
                    tiva.param(name, val) if tgt == "c" else fpga.write(name, val)
            seq = (k + 1) & 0xFFFF
            sense_raw, s, truth = fpga.step_raw(raw, seq)
            raw, (duty, en), tm = tiva.control_raw(sense_raw, seq)
            rows.append((*truth, s[0], s[1], duty, en, tm[0], tm[1], tm[3], tm[4], tm[5], tm[2]))
            if on_row:
                on_row(k, rows[-1])
    finally:
        fpga.corrupt = tiva.corrupt = None
    L = finish(rows, time.time() - t0, fpga.retries + tiva.retries - r0)
    L["corrupted"] = corr.hits if corr else 0
    return L


def mismatches(a, b):
    """Control periods in which any logged value differs (cycle count excluded)."""
    return int(np.any([a[f] != b[f] for f in FIELDS[:-1]], axis=0).sum())
