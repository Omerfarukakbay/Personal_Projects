"""Independent timing measurement with an 8-channel logic analyzer (24 MHz, fx2lafw) on the free Tiva pins J1/J3.

    python host/logic.py [file]      records 0.5 s (12 million samples) with sigrok-cli, or reads a raw file

Channels: 0 = J3.3 PWM, 1 = J3.4 DIR, 2 = J1.8 SAMPLE, 3 = J1.5 interrupt, 4 = J1.6 EN,
          5 = J3.9 control step, 6 = J3.8 fault, 7 = J3.7 every tenth step.   Ground = J3.2 (J3.1 next to it is 5 V!)
"""
import json, pathlib, subprocess, sys, time
import numpy as np

FS = 24e6
root = pathlib.Path(__file__).resolve().parents[1]
NAMES = ["PWM", "DIR", "SAMPLE", "INTERRUPT", "EN", "STEP", "FAULT", "TENTH"]


def capture(n=12_000_000):
    f = root / "build/logic.bin"; f.parent.mkdir(exist_ok=True); f.unlink(missing_ok=True)
    subprocess.run(["sigrok-cli", "-d", "fx2lafw", "--config", "samplerate=24m", "--samples", str(n), "-O", "binary", "-o", str(f)], check=True, timeout=60)
    return f


def edges(d, ch):
    b = (d >> ch & 1).astype(np.int8); e = np.diff(b)
    return np.where(e == 1)[0] + 1, np.where(e == -1)[0] + 1


def pulses(d, ch):
    """(start, length) of all complete high pulses, in samples"""
    r, f = edges(d, ch)
    if len(r) and len(f):
        f = f[f > r[0]]; r = r[:len(f)]
    return r[:len(f)], f[:len(r)] - r[:len(f)]


def report(width_us):
    """state reports hidden in the width of the sample pulses -> list of (state, mode, faults), number of bad ones"""
    out, bad = [], 0
    s = np.where(width_us > 4)[0]
    for a in s:
        w = width_us[a + 1:a + 17]
        if len(w) < 16: break
        v = int("".join("1" if x > 2 else "0" for x in w), 2)
        if (v >> 12 ^ v >> 8 ^ v >> 4 ^ 10) & 15 == v & 15: out.append((v >> 14, v >> 12 & 3, v >> 4 & 255))
        else: bad += 1
    return out, bad


def analyse(d):
    us = 1e6 / FS; R = dict(seconds=round(len(d) / FS, 3), activity={n: int(len(edges(d, k)[0])) for k, n in enumerate(NAMES)})
    pr, pw = pulses(d, 0); sr, sw = pulses(d, 2); ir, iw = pulses(d, 3); cr, cw = pulses(d, 5)
    if len(pr) > 10:
        centre = pr + pw / 2; per = np.diff(centre) * us
        R["pwm_kHz"] = round(1e3 / per.mean(), 4); R["pwm_duty_%"] = [round(float(x), 2) for x in (pw.min() * us / 50 * 100, pw.max() * us / 50 * 100)]
        if len(sr):
            k = np.clip(np.searchsorted(centre, sr), 1, len(centre) - 1); near = np.where(abs(centre[k] - sr) < abs(centre[k - 1] - sr), centre[k], centre[k - 1])
            off = (sr - near) * us; off = off[abs(off) < 10]
            R["sample_after_pulse_centre_us"] = [round(float(x), 2) for x in (off.min(), off.mean(), off.max())]
    if len(sr) > 10:
        per = np.diff(sr) * us; R["control_period_us"] = [round(float(x), 2) for x in (per.min(), per.mean(), per.max())]
        rep, bad = report(sw * us); R["reports"] = len(rep); R["bad_reports"] = bad; R["last_report"] = rep[-1] if rep else None
    if len(iw): R["interrupt_us"] = [round(float(x), 2) for x in (iw.min() * us, iw.mean() * us, iw.max() * us)]
    if len(cw): R["control_step_us"] = [round(float(x), 2) for x in (cw.min() * us, cw.mean() * us, cw.max() * us)]
    t10, _ = pulses(d, 7)
    if len(t10) > 2: R["speed_loop_Hz"] = round(FS / np.diff(t10).mean(), 2)
    return R


if __name__ == "__main__":
    f = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else capture()
    R = analyse(np.fromfile(f, np.uint8)); R["date"] = time.strftime("%Y-%m-%d %H:%M")
    for k, v in R.items(): print(f"{k:32s}{v}")
    if len(sys.argv) < 2: (root / "results/logic.json").write_text(json.dumps(R, indent=1))
