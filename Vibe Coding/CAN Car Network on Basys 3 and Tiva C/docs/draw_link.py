"""Draws docs/images/link.png: the two cables that join the Tiva C's CAN controller to the FPGA."""
import pathlib
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Circle
J1 = ["3V3", "PB5", "PB0", "PB1", "PE4", "PE5", "PB4", "PA5", "PA6", "PA7"]
J3 = ["5V", "GND", "PD0", "PD1", "PD2", "PD3", "PE1", "PE2", "PE3", "PF1"]
STAY = {"PE4": "CH3", "PE5": "CH4", "PA5": "CH2", "GND": "GND", "PE1": "CH7", "PE2": "CH6", "PE3": "CH5"}
A, B = "#ffd23a", "#4fd1ff"
plt.rcParams.update({"font.family": ["Ubuntu", "DejaVu Sans"], "font.size": 13})
f, ax = plt.subplots(figsize=(14, 7.4), layout="constrained")
ax.add_patch(Rectangle((-13, -4.4), 27.5, 9.2, fc="#8f1f23"))
S = 1.35                                              # pin 1 is on the right when you look from the Basys 3
pos = {}
for name, pins, y in (("J1", J1, 2.4), ("J3", J3, -.6)):
    ax.text(3.2, y, name + (" (top row)" if name == "J1" else " (second row)"), color="w", va="center", fontsize=15, fontweight="bold")
    for i, p in enumerate(pins):
        x = 2 - i * S * 1.05; pos[p] = (x, y); new = p in ("PB5", "PD1", "PB4", "PD0")
        c = A if p in ("PB5", "PD1") else B if p in ("PB4", "PD0") else "#ff3b30" if p == "5V" else "#6a6a6a" if p in STAY else "#e8d9a0"
        ax.add_patch(Circle((x, y), .46 if new else .33, fc=c, ec="w", lw=2.5 if new or p == "5V" else .5, zorder=6))
        dy = .95 if name == "J1" else -.95
        ax.text(x, y + dy, p, color="w", ha="center", va="center", fontsize=16 if new else 11, fontweight="bold" if new or p == "5V" else "normal", zorder=7)
        if p in STAY: ax.text(x, y + dy * 1.62, STAY[p] + "\nstays", color="#e9b9bb", ha="center", va="center", fontsize=9)
for a, b, c in (("PB5", "PD1", A), ("PB4", "PD0", B)):
    ax.plot([pos[a][0], pos[b][0]], [pos[a][1], pos[b][1]], color=c, lw=7, solid_capstyle="round", zorder=5)
ax.text(pos["5V"][0] + .6, -1.55, "\u2190 5 VOLT: never connect", color="#ffd9d6", va="center", fontsize=12, fontweight="bold")
ax.text(3.2, -3.5, "DEBUG USB end \u2192", color="w", va="center"); ax.text(-12.6, -3.5, "\u2190 SW1 / SW2 end", color="w", va="center")
ax.set_title("What you see from the Basys 3, looking at the button side of the upright Tiva", fontsize=17, fontweight="bold")
ax.text(-12.8, -5.4, "Take off first:  CH0 from PD0,  CH1 from PD1.  Use these two cables again.", va="center", fontsize=14)
for y, c, t in ((-6.5, A, "Cable 1:  PB5  \u2192  PD1      top row, 2nd pin from the right  \u2192  second row, 4th pin from the right"),
                (-7.6, B, "Cable 2:  PB4  \u2192  PD0      top row, 7th pin from the right  \u2192  second row, 3rd pin from the right")):
    ax.add_patch(Rectangle((-12.8, y - .3), 1.3, .6, fc=c, ec="#555")); ax.text(-11.1, y, t, va="center", fontsize=14)
ax.set_xlim(-13.3, 14.8); ax.set_ylim(-8.3, 5); ax.set_aspect("equal"); ax.axis("off")
f.savefig(pathlib.Path(__file__).parent / "images/link.png", dpi=110)
