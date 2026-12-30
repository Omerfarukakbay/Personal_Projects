"""Draws the connection guide docs/images/connect.png."""
import pathlib
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Circle
from boards import HEAD
root = pathlib.Path(__file__).resolve().parents[1]
CH = {"J3.2": "GND", "J3.3": "0", "J3.4": "1", "J1.8": "2", "J1.5": "3", "J1.6": "4", "J3.9": "5", "J3.8": "6", "J3.7": "7"}
plt.rcParams.update({"font.family": ["Ubuntu", "DejaVu Sans"], "font.size": 11})
f, (a, b) = plt.subplots(1, 2, figsize=(14, 7.6), layout="constrained")
a.set_title("1  Analyzer cables: Tiva flat, button side up, DEBUG USB at the top", loc="center", fontsize=13)
a.add_patch(Rectangle((-1, -13), 20, 25, fc="#b3262a")); a.add_patch(Rectangle((3.9, 10.2), 2.6, 2.3, fc="#cfcfcf")); a.text(5.2, 9.3, "DEBUG\nUSB", color="w", ha="center", va="top")
for x, y, n in ((3, -11.5, "SW1"), (15, -11.5, "SW2"), (16.7, 4.8, "RESET")): a.add_patch(Rectangle((x - 1.2, y - 1.2), 2.4, 2.4, fc="#333")); a.text(x, y - .25 if n != "RESET" else y + 1.5, n, color="w", ha="center", fontsize=9)
for h, x in (("J1", 0), ("J3", 1), ("J4", 17), ("J2", 18)):
    for i, p in enumerate(HEAD[h]):
        k = f"{h}.{i+1}"; c = "#111" if CH.get(k) == "GND" else "#2fbf5b" if k in CH else "#ffd23a" if p == "5V" else "#e8d9a0"
        a.add_patch(Circle((x, -i), .33, fc=c, ec="w", lw=1.2 if k in CH else .3))
        if h == "J1": a.text(-1.4, -i, f"{p}" + (f"  \u2190 CH{CH[k]}" if k in CH else ""), ha="right", va="center", fontsize=12 if k in CH else 9, fontweight="bold" if k in CH else "normal", color="#111" if k in CH else "#888")
        if h == "J3": a.text(1.7, -i, p + ("  \u2190 GND of the analyzer" if CH.get(k) == "GND" else f"  \u2190 CH{CH[k]}" if k in CH else "   5 VOLT, NEVER CONNECT" if p == "5V" else ""), va="center", fontsize=12 if k in CH or p == "5V" else 9, fontweight="bold" if k in CH or p == "5V" else "normal", color="#ffd23a" if p == "5V" else "w")
a.text(0, .75, "J1", ha="center", color="w"); a.text(1, .75, "J3", ha="center", color="w"); a.text(17, .75, "J4", ha="center", color="w"); a.text(18, .75, "J2", ha="center", color="w")
a.text(16.3, -4.5, "goes into\nthe Basys 3\n(no cables)", color="w", ha="right", va="center")
a.text(-6.6, -11.6, "Analyzer with\nlabels CH1-CH8?\nCH0 is its CH1,\nCH1 is its CH2 ...", fontsize=10, color="#555", va="center")
a.set_xlim(-7, 19.5); a.set_ylim(-14.5, 13)
b.set_title("2  Plug together: Basys 3 from above, USB cables unplugged", loc="center", fontsize=13)
b.add_patch(Rectangle((-26, -14), 26, 28, fc="#1d4fa3")); b.text(-24, 12, "VGA side", color="w"); b.text(-24, -13, "switch side", color="w")
b.text(-14, 2, "BASYS 3", color="w", fontsize=20, ha="center")
for n, y0 in (("JB", 9.1), ("JC", 0.1)):
    b.add_patch(Rectangle((-1.9, y0 - 5.6), 3.4, 6.2, fc="#222")); b.text(-2.3, y0 - 2.5, n, color="w", ha="right", va="center", fontsize=15, fontweight="bold")
b.add_patch(Rectangle((2.3, -11.7), .65, 26, fc="#b3262a")); b.text(3.3, 9.5, "Tiva, standing upright:\nbutton side faces the Basys 3,\nJ2/J4 edge at the bottom,\nJ1/J3 with the cables at the top", va="center")
for i in range(10):
    y = 2.1 - i; inside = 2 <= i <= 7
    b.plot([2.3, -1.0], [y, y], color="#2fbf5b" if inside else "#ffb000", lw=3, zorder=5)
b.annotate("2 columns stay free on this side", (1.9, 1.6), (4.2, 3.2), arrowprops=dict(arrowstyle="-", color="#666"), va="center")
b.annotate("6 columns in JC", (1.9, -2.4), (4.2, -2.4), arrowprops=dict(arrowstyle="-", color="#666"), va="center", fontweight="bold")
b.annotate("2 columns stay free on this side", (1.9, -6.4), (4.2, -6.4), arrowprops=dict(arrowstyle="-", color="#666"), va="center")
b.text(3.3, -11, "DEBUG USB end points\nto the switch side", va="center"); b.text(3.3, 13.2, "SW1/SW2 end", va="center")
b.set_xlim(-27, 17); b.set_ylim(-15.5, 15.5)
for x in (a, b): x.set_aspect("equal"); x.axis("off")
f.savefig(root / "docs/images/connect.png", dpi=110)
