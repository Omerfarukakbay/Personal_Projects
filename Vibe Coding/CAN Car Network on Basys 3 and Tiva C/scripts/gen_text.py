"""Writes the fixed texts of the monitor (rtl/text_small.hex, rtl/text_large.hex) and the words (rtl/words.hex).
rtl/font.hex is Terminus Bold 8x16 (SIL Open Font License, rtl/font_LICENSE.txt)."""
import pathlib
root = pathlib.Path(__file__).resolve().parents[1] / "rtl"
DIM, WHITE, BLUE, ORANGE, GREEN, RED, AMBER = range(7)
A = [32] * 8192                                 # 100 x 37 characters of 8x16, address {row[5:0], column[6:0]}, entry {colour[2:0], character[6:0]}
def small(r, c, t, col=DIM):
    assert c + len(t) <= 100, t
    for k, ch in enumerate(t): A[r << 7 | c + k] = col << 7 | ord(ch)
small(3, 1, "THE CAR SENDS", BLUE); small(3, 36, "THE ECU SAYS (TIVA C)", GREEN); small(3, 70, "FAULT MEMORY OF THE ECU", AMBER)
for c, l in ((1, (("SPEED", "km/h"), ("ENGINE", "rpm"))), (36, (("SPEED", "km/h"), ("LIMIT", "km/h")))):
    for k, (a, b) in enumerate(l): small(4 + 2 * k, c, a, WHITE); small(5 + 2 * k, c, b)
for k, t in enumerate(["U0100 ENGINE MISSING", "U0121 BRAKES MISSING", "U0401 ENGINE BAD DATA", "U0415 BRAKES BAD DATA", "U0073 ECU LEFT BUS"]): small(4 + k, 70, t, WHITE)
small(11, 1, "MESSAGES ON THE BUS, 500 kbit/s", WHITE); small(12, 1, "ID   SENDER"); small(12, 21, "DATA"); small(12, 46, "EVERY ms"); small(12, 58, "COUNT")
for k, (i, t, c) in enumerate([("0C0", "ENGINE", BLUE), ("1A0", "BRAKES", BLUE), ("2A0", "ECU STATUS", GREEN), ("7E0", "TESTER ASKS", AMBER), ("7E8", "ECU ANSWERS", GREEN), ("...", "ANY OTHER", DIM)]): small(13 + k, 1, i, c); small(13 + k, 6, t, c)
small(12, 70, "BUS LOAD", WHITE); small(13, 70, "percent"); small(14, 70, "ERRORS", WHITE); small(15, 70, "seen"); small(17, 70, "LAST ERROR", WHITE)
small(20, 1, "ONE MESSAGE, BIT BY BIT", WHITE)
c = 1
for t, col in (("IDENTIFIER", BLUE), ("CONTROL", AMBER), ("DATA", GREEN), ("CHECKSUM", ORANGE), ("ACKNOWLEDGE, END", DIM), ("ERROR SIGNAL", RED), ("WHITE BAR = DISTURBED BIT", WHITE)): small(26, c, t, col); c += len(t) + 2
small(28, 1, "BREAK SOMETHING", WHITE); small(28, 18, "LEFT CLICK BREAKS OR REPAIRS, RIGHT CLICK REPAIRS ALL, THE WHEEL DRIVES THE CAR")
for k, t in enumerate(["ENGINE SILENT", "BRAKES SILENT", "ENGINE WRONG CRC", "BRAKES WRONG CRC", "REPAIR ALL", "ENGINE FROZEN", "BRAKES FROZEN", "DISTURB BITS", "DESTROY ECU MSGS", "CLEAR FAULTS"]):
    small(30 + 2 * (k // 5), 20 * (k % 5) + 1 + (18 - len(t)) // 2, t, WHITE)
small(34, 1, "SW0 SWITCHES THE CAR OFF, SW1 TO SW6 ARE THE FIRST SIX FAULTS. NO PC IS NEEDED.")
(root / "text_small.hex").write_text("".join(f"{v:03x}\n" for v in A))
B = [32] * 2048                                 # 50 x 18 characters of 16x32, address {row[4:0], column[5:0]}
for k, ch in enumerate("CAR NETWORK MONITOR"): B[k + 1] = WHITE << 7 | ord(ch)
(root / "text_large.hex").write_text("".join(f"{v:03x}\n" for v in B))
WORDS = ["DRIVING", "CAR IS OFF", "OK", "TOO FAST", "NO SPEED", "SILENT", "-", "PRESENT", "STORED", "?", "READ EVERY 0.5 s", "THE PC IS TESTER",
         "NORMAL", "DISTURBED", "NONE", "STUFFING", "FORM", "ACKNOWLEDGE", "BIT", "CHECKSUM", "IN START", "IN IDENTIFIER", "IN CONTROL", "IN DATA", "IN CHECKSUM", "IN ACK, END", "IN ERROR", "", "", "", "", ""]
assert len(WORDS) == 32
(root / "words.hex").write_text("".join(f"{ord(c):02x}\n" for w in WORDS for c in w[:16].ljust(16)))
