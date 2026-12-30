"""Geometry and pin functions of the two boards. Lengths in mm, 1 pitch P = 2.54 mm.

Sources: TI SPMU296 (fig. 4-1, 4-2, tables 2-3 to 2-6, BOM), Samtec SSW catalogue page, Digilent Basys 3 manual
(fig. 1, fig. 20, table 6) and Pmod interface specification. Values marked (photo) are scaled from the photo in the
manual, values marked (assumed) are typical and must be measured on the real board.

Common frame = looking at the Pmod ports from outside: r right, u up, d into the Basys 3.
  r = 0 at the right-most Pmod column (JB1 or JXADC1), u = 0 at the lower contact row, d = 0 at the face of the ports.
"""
P = 2.54
# ---- Tiva C LaunchPad, seen from the top. X, Y in pitches from J1 pin 1 (X right, Y towards the DEBUG USB port).
PIN_LEN  = 10.00 - 1.57      # Samtec SSW-110-23-S-D: 10.00 mm tail, minus the board thickness
PCB_T    = 1.57
T_BOARD  = (-1, 19, -14, 12)
HEAD_X   = {"J1": 0, "J3": 1, "J4": 17, "J2": 18}
HEAD = {
 "J1": ["3V3", "PB5", "PB0", "PB1", "PE4", "PE5", "PB4", "PA5", "PA6", "PA7"],
 "J2": ["GND", "PB2", "PE0", "PF0", "RESET", "PB7", "PB6", "PA4", "PA3", "PA2"],
 "J3": ["5V", "GND", "PD0", "PD1", "PD2", "PD3", "PE1", "PE2", "PE3", "PF1"],
 "J4": ["PF2", "PF3", "PB3", "PC4", "PC5", "PC6", "PC7", "PD6", "PD7", "PF4"],
}
def _sw(n, x, y):            # Omron B3S-1000: 6.6 x 6 mm body, 4.3 mm high including the button
    return [(n + " body", x - 1.3, x + 1.3, y - 1.3, y + 1.3, 3.4), (n + " button", x - .57, x + .57, y - .57, y + .57, 4.3)]
T_PARTS = [                  # name, x0, x1, y0, y1, height; positions from fig. 4-1
 *_sw("RESET", 16.70, 4.81), *_sw("SW1", 3.0, -12.0), *_sw("SW2", 15.0, -12.0),
 ("USB device J9", -1.7, 1.35, 2.5, 5.5, 2.9), ("USB debug J11", 3.7, 6.7, 9.6, 12.5, 2.9),
 ("power switch SW3", -.6, 3.0, 9.3, 10.9, 4.5),
 ("LED D1", 17.85, 18.25, 1.95, 2.4, .6), ("R3-R5", 16.5, 17.2, 1.3, 3.2, .5), ("Q1-Q3", 15.8, 16.15, 1.2, 3.3, 1.1),
 ("R8", 15.85, 16.55, -10.7, -10.3, .5), ("R22/R21", 18.35, 18.75, 8.9, 10.7, .5), ("R14", .75, 2.0, 5.9, 6.5, .5),
 ("R25/R29", 1.0, 2.2, .9, 2.1, .5), ("jumper H24/H25", 4.7, 6.7, 4.4, 5.6, 8.5), ("U1", 6.2, 11.8, -6.8, -1.2, 1.6),
 ("U2", 9.0, 13.0, 6.3, 10.3, 1.6), ("Y5", 15.5, 16.75, 7.25, 9.3, 1.3),
]
TIED = {"PD0": "PB6", "PB6": "PD0", "PD1": "PB7", "PB7": "PD1"}   # R9, R10: 0 ohm on the LaunchPad
# ---- Basys 3. Both sides carry two 2x6 ports, 0.9 inch apart: 6 columns, 3 empty positions, 6 columns.
EDGE = {"right": ("JB", "JC"), "left": ("JXADC", "JA")}           # first name = right-hand port seen from outside
HOUSING_DEPTH, PCB_FACE = 8.5, 3.9            # port length, ports stand 3.9 mm over the board edge (photo)
SOCKET_MIN, SOCKET_MAX = 3.68, 6.35           # insertion range of a .025 inch socket (Samtec); Digilent's part (assumed) equal
FPGA = {
 "JA": dict(zip((1,2,3,4,7,8,9,10), "J1 L2 J2 G2 H1 K2 H2 G3".split())),
 "JB": dict(zip((1,2,3,4,7,8,9,10), "A14 A16 B15 B16 A15 A17 C15 C16".split())),
 "JC": dict(zip((1,2,3,4,7,8,9,10), "K17 M18 N17 P18 L17 M19 P17 R18".split())),
 "JXADC": dict(zip((1,2,3,4,7,8,9,10), "J3 L3 M2 N2 K3 M3 M1 N1".split())),
}
def pmod(edge, k, row):
    """contact at column k (0..14 from the right), row 0 lower / 1 upper -> (port, pin, kind) or None"""
    if row not in (0, 1) or not (0 <= k <= 5 or 9 <= k <= 14): return None
    port, c = (EDGE[edge][0], k) if k <= 5 else (EDGE[edge][1], k - 9)
    return port, c + (1 if row else 7), ("IO", "IO", "IO", "IO", "GND", "VCC")[c]
def basys_parts(edge):
    """boxes r0, r1, u0, u1, d0, d1"""
    a, b = (12.4, 22.4) if edge == "right" else (22.4, 12.4)      # board beyond the outer columns (photo)
    hs = [(f"port {n}", -(c + 5) * P - 1.52, -c * P + 1.52, -1.27, 3.81, 0, HOUSING_DEPTH) for n, c in zip(EDGE[edge], (0, 9))]
    near = [("PROG button", 4.6, 10.4, -1.27, 3.3, 11.5, 17.5)] if edge == "right" else \
           [("power jumper JP2", -14 * P - 9.3, -14 * P - 2.6, -1.27, 10, 11, 16), ("switch SW15", 9, 21, -1.27, 8, 10.6, 18)]
    return hs + [("Basys 3 board", -14 * P - b, a, -2.87, -1.27, PCB_FACE, 125.8)] + near
