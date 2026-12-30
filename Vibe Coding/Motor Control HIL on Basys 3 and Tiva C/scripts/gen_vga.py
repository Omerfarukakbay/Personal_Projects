"""Writes the memory contents of the VGA scope: font, fixed texts, words and the sine table (rtl/*.hex).
The font is Terminus Bold 8x16 (SIL Open Font License 1.1), read from the console-setup package."""
import gzip, math, pathlib, sys
root = pathlib.Path(__file__).resolve().parents[1] / "rtl"
src = sys.argv[1] if len(sys.argv) > 1 else "/usr/share/consolefonts/Lat15-TerminusBold16.psf.gz"
f = gzip.open(src).read()
assert f[:2] == b"\x36\x04" and f[3] == 16
glyph = lambda c: f[4 + 16 * c:20 + 16 * c]
(root / "font.hex").write_text("".join(f"{b:02x}\n" for c in range(128) for b in glyph(c)))
DIM, WHITE, BLUE, ORANGE, GREEN, RED, AMBER = range(7)
# small text: 100 columns x 37 rows of 8x16, address {row[5:0], column[6:0]}; entry {colour[2:0], character[6:0]}
A = [32] * 8192
def small(row, col, text, colour=DIM):
    for k, ch in enumerate(text): A[row << 7 | col + k] = colour << 7 | ord(ch)
small(3, 6, "SPEED (rad/s)", BLUE);  small(19, 6, "CURRENT (A)", ORANGE)
for r, t in ((4, " 400"), (7, " 200"), (10, "   0"), (13, "-200"), (16, "-400"), (21, "  10"), (26, "   0"), (31, " -10")): small(r, 1, t)
small(33, 6, "WINDOW")
small(34, 1, "BREAK SOMETHING: SW0 TO SW7 OR MOUSE CLICK, RIGHT CLICK REPAIRS")
for r, t in ((12, "ROTOR, 1/16 SPEED"), (13, "SPEED, rpm"), (17, "CURRENT, A"), (21, "VOLTAGE, %"), (25, "CONTROLLER"), (29, "DIAGNOSIS"), (33, "SWITCH-OFF AFTER, ms")):
    small(r, 78, t)
for k, t in enumerate(["0 ENCODER CUT", "1 LINE A STUCK", "2 SENSOR DEAD", "3 SENSOR OFFSET", "4 ROTOR JAM", "5 SUPPLY 14 V", "6 LOAD 4 A", "7 NOISE"]):
    small(35 + k // 4, 16 * (k % 4) + 1, t)
(root / "text_small.hex").write_text("".join(f"{v:03x}\n" for v in A))
# large text: 50 columns x 18 rows of 16x32, address {row[4:0], column[5:0]}
B = [32] * 2048
for k, ch in enumerate("MOTOR TEST BENCH"): B[k + 1] = WHITE << 7 | ord(ch)
(root / "text_large.hex").write_text("".join(f"{v:03x}\n" for v in B))
WORDS = ["IDLE", "CALIBRATE", "RUNNING", "SHUT DOWN", "BRIDGE ON", "BRIDGE OFF", "NO LINK", "",
         "OVERCURRENT", "ENCODER", "SENSOR", "STALL", "UNDERVOLT", "OVERSPEED", "CALIBRATION", "LINK LOST",
         "NONE", "SEE PC", "DIRECT LINK", "USB STEPS", "", "", "", "", "280 ms", "112 ms", "1.1 s", "2.8 s", "", "", "", ""]
(root / "words.hex").write_text("".join(f"{ord(c):02x}\n" for w in WORDS for c in w.ljust(16)))
(root / "sine.hex").write_text("".join(f"{round(255 * math.sin(2 * math.pi * k / 1024)) & 0x3FF:03x}\n" for k in range(1024)))
