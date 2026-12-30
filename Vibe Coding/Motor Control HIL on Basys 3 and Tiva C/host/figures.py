"""Draws the README figures from the hardware logs in results/."""
import ctypes, pathlib, subprocess, sys
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from hil import sil
from hil.runner import run_sil
from hil.scenarios import SCENARIOS

root = pathlib.Path(__file__).resolve().parents[1]
S1, S2, T1, T2, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.family": ["Ubuntu", "DejaVu Sans"], "font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": T2, "xtick.color": T2,
                     "ytick.color": T2, "axes.grid": True, "grid.color": GRID, "axes.axisbelow": True, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.titlesize": 10.5, "axes.titlelocation": "left", "axes.titlecolor": T1, "lines.linewidth": 2})
load = lambda k: np.load(root / f"results/{k}.npz")
ms = lambda a: np.arange(len(a)) * 0.1


def before_fix():
    """The dead-sensor scenario with the first version of the fault detector (simulation)."""
    src = (root / "firmware/control.c").read_text()
    old = src.replace("else if (c->t_emf > 0u) c->t_emf--;", "else c->t_emf = 0;").replace("EMF_DIFF     40.0f", "EMF_DIFF     120.0f") \
             .replace("EMF_DIFF_A   8.0f", "EMF_DIFF_A   0.0f").replace("EMF_TICKS    80u", "EMF_TICKS    100u")
    assert old != src
    d = root / "build/before"; d.mkdir(parents=True, exist_ok=True)
    (d / "control.c").write_text(old)
    subprocess.run(["gcc", "-std=c11", "-O2", "-ffp-contract=off", "-fno-math-errno", "-shared", "-fPIC", "-I", str(root / "firmware"),
                    str(d / "control.c"), str(root / "host/hil/sil_shim.c"), "-o", str(d / "libcontrol_before.so"), "-lm"], check=True)
    keep, sil.build = sil.build, lambda: d / "libcontrol_before.so"
    try: return run_sil(next(s for s in SCENARIOS if s.key == "adc_zero"))
    finally: sil.build = keep


def main():
    out = root / "docs/images"
    L = load("speed"); t = ms(L["w"])
    f, ax = plt.subplots(2, 1, figsize=(8, 4.8), sharex=True, layout="constrained")
    ax[0].plot(t, L["w_ref"], color=T2, lw=1.5, ls=(0, (4, 3)), label="reference"); ax[0].plot(t, L["w"], color=S1, label="motor speed")
    ax[0].set(title="Speed (rad/s)", ylim=(-10, 235)); ax[0].legend(frameon=False, loc="lower right", labelcolor=T2)
    ax[0].annotate("4 A load applied", (120, 175), (128, 120), color=T1, arrowprops=dict(arrowstyle="-", color=T2))
    ax[1].plot(t, L["i"], color=S2); ax[1].set(title="Motor current (A)", xlabel="time (ms)")
    f.savefig(out / "speed_step.png", dpi=150); plt.close(f)

    L = load("position"); t = ms(L["w"])
    f, ax = plt.subplots(figsize=(8, 2.8), layout="constrained")
    ax.plot(t, L["th"] / 4096 * 360, color=S1); ax.set(title="Shaft angle (degrees): two turns forward, then to -180", xlabel="time (ms)")
    f.savefig(out / "position.png", dpi=150); plt.close(f)

    f, ax = plt.subplots(1, 2, figsize=(9, 3.2), sharey=True, layout="constrained")
    for a, L, ttl in ((ax[0], before_fix(), "First version: loop oscillates, no fault (simulation)"),
                      (ax[1], load("adc_zero"), "Final version: bridge off after 11 ms (hardware)")):
        a.plot(ms(L["i"]), L["i"], color=S2); a.axvline(80, color=T2, lw=1.5, ls=(0, (4, 3)))
        a.set(title=ttl, xlabel="time (ms)", xlim=(60, 120)); a.text(79, 15, "sensor dies", ha="right", color=T2)
    ax[0].set_ylabel("motor current (A)")
    f.savefig(out / "dead_sensor.png", dpi=150); plt.close(f)

    # ---- direct link
    D = np.load(root / "results/direct_speed.npz"); t = ms(D["w"])
    f, ax = plt.subplots(2, 1, figsize=(8, 4.8), sharex=True, layout="constrained")
    for a, k, c, ttl in ((ax[0], "w", S1, "Speed (rad/s), real time over the direct link"), (ax[1], "i", S2, "Motor current (A)")):
        a.plot(t, D[k], color=c, label="measured in the FPGA"); a.plot(t, D["sim_" + k], color=T1, lw=1, ls=(0, (4, 3)), label="simulation"); a.set(title=ttl)
    ax[0].legend(frameon=False, loc="lower right", labelcolor=T2); ax[1].set(xlabel="time after the bridge is switched on (ms)")
    f.savefig(out / "direct_speed.png", dpi=150); plt.close(f)

    z = np.load(root / "results/logic_fault.npz"); d = z["d"]; tt = np.arange(len(d)) / 24.0; flt = np.argmax(d >> 6 & 1); smp = (d >> 2 & 1).astype(int)
    first = [k for k in np.where(np.diff(smp) == 1)[0] + 1 if k < flt][-1]; tt = tt - tt[first]
    f, ax = plt.subplots(figsize=(9, 4), layout="constrained"); names = ["PWM", "SAMPLE", "interrupt", "control step", "bridge enable", "fault flag"]
    for r, ch in enumerate((0, 2, 3, 5, 4, 6)):
        ax.plot(tt, (d >> ch & 1) * .7 + (5 - r), color=S1 if r < 4 else S2, lw=1.3, drawstyle="steps-post")
    off = tt[np.where(np.diff((d >> 4 & 1).astype(int)) == -1)[0][0] + 1]
    ax.axvline(0, color=T2, lw=1, ls=(0, (4, 3))); ax.axvline(off, color=T2, lw=1, ls=(0, (4, 3)))
    ax.set(xlim=(-230, 130), yticks=[5.35 - r for r in range(6)], yticklabels=names, xlabel="time after the decisive sample (µs)", title=f"Logic analyzer: broken encoder recognised, bridge off {off:.0f} µs after the sample"); ax.grid(False)
    f.savefig(out / "logic_fault.png", dpi=150); plt.close(f)


if __name__ == "__main__": main()
