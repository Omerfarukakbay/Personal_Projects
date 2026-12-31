#!/usr/bin/env python3
"""Renders video/can_network.mp4: skia draws the frames, ffmpeg joins them with the finished narration.

    python3 video/deep/make_video.py            # the video and docs/images/video.png
    python3 video/deep/make_video.py --stills DIR   # four frames of every chapter, and a check for overlapping text

Needs ffmpeg, skia-python, numpy and the DejaVu fonts. Spoken text: script.json, audio: audio/*.ogg.
Every number on screen comes from README.md, the sources or results/system.json; CAN frames are calculated here."""
import json, math, pathlib, re, subprocess, sys, tempfile, wave
from concurrent.futures import ProcessPoolExecutor
import numpy as np, skia

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[1]
W, H, FPS = 1920, 1080, 30
LEAD, GAP, TAIL = 1.0, 0.5, 1.6              # seconds before the first line of a chapter, between lines, at the very end

BG, CARD, CARD2, LINE = 0xFF101217, 0xFF1B1F27, 0xFF252B36, 0xFF3A4150
T1, T2 = 0xFFF2F2F2, 0xFFB4BAC6
BLUE, ORANGE, GREEN, YELLOW, RED, VIOLET = 0xFF4A9DF5, 0xFFF08A3C, 0xFF35C27A, 0xFFF2C94C, 0xFFF0605D, 0xFFB08CF0

SCRIPT = json.loads((HERE / "script.json").read_text())
DUR = json.loads((HERE / "durations.json").read_text())
RESULTS = json.loads((ROOT / "results/system.json").read_text())


def result(start):
    """the info text of one check of results/system.json"""
    return next(x for x in RESULTS["tests"] if x["test"].startswith(start))


assert RESULTS["failed"] == 0 and len(RESULTS["tests"]) == 38
assert result("every request answered")["info"] == "29038 requests, longest 0.71 ms"
assert result("nothing lost on the way")["info"] == "323327 frames, 29038 disturbed bits"
assert result("1269 frames")["info"].startswith("0 differences")
assert result("6,000 frames")["info"].startswith("6000 sent")
assert result("Tiva C: bus-off")["info"].startswith("32 errors in 3.5 ms, silent for 54 ms")
assert result("our controller")["info"] == "3.2 ms, silent for 3.1 ms"


# ====================================================================== CAN and the ECU's checksums
def crc8(data, c=0xFF):
    """CRC-8 SAE J1850 as in firmware/app.c"""
    for b in data:
        c ^= b
        for _ in range(8):
            c = ((c << 1) ^ 0x1D if c & 0x80 else c << 1) & 0xFF
    return c


def crc15(bits):
    c = 0
    for b in bits:
        top = (c >> 14) ^ b
        c = (c << 1) & 0x7FFF
        if top:
            c ^= 0x4599
    return c


def can_frame(ident, data):
    """standard data frame as on the wire: list of (bit, field, is_stuff); rules as in rtl/can_core.v"""
    raw = [(0, "SOF", False)]
    raw += [((ident >> (10 - k)) & 1, "ID", False) for k in range(11)]
    raw += [(0, "CTRL", False)] * 3                                   # RTR, IDE, r0
    raw += [((len(data) >> (3 - k)) & 1, "CTRL", False) for k in range(4)]
    raw += [((byte >> (7 - k)) & 1, "DATA", False) for byte in data for k in range(8)]
    c = crc15([b for b, _, _ in raw])
    raw += [((c >> (14 - k)) & 1, "CRC", False) for k in range(15)]
    out, last, same = [], None, 0
    for b, f, _ in raw:
        out.append((b, f, False))
        same = same + 1 if b == last else 1
        last = b
        if same == 5:
            out.append((1 - b, f, True))
            last, same = 1 - b, 1
    out += [(1, "CDEL", False), (0, "ACK", False), (1, "ADEL", False)] + [(1, "EOF", False)] * 7
    return out, c


ECU_DATA = [0x06, 0x23, 0xF3, 0x00, 0x82, 0x00, 0x0D, 0x9A]           # status message in docs/images/monitor_disturbed.png
assert (~crc8(ECU_DATA[:7], crc8([0xA2])) & 0xFF) == ECU_DATA[7]      # same CRC-8 as firmware/app.c computes
FRAME, FRAME_CRC = can_frame(0x2A0, ECU_DATA)


def seed_key(seed):
    s = seed ^ 0x5A3C96E1
    return (((s << 7) | (s >> 25)) + 0x1F2E3D4C) & 0xFFFFFFFF          # uds_key() in firmware/uds.c


# ====================================================================== drawing helpers
FM = skia.FontMgr()
_fonts = {}
LOG = None                                   # list of (text, rect) when the layout is checked


def font(size, bold=False, mono=False):
    k = (size, bold, mono)
    if k not in _fonts:
        fam = "DejaVu Sans Mono" if mono else "DejaVu Sans"
        _fonts[k] = skia.Font(FM.matchFamilyStyle(fam, skia.FontStyle.Bold() if bold else skia.FontStyle.Normal()), size)
    return _fonts[k]


def paint(c, a=1.0, stroke=0, dash=None):
    p = skia.Paint(AntiAlias=True, Color=c)
    p.setAlphaf(max(0.0, min(1.0, a)) * ((c >> 24) / 255))
    if stroke:
        p.setStyle(skia.Paint.kStroke_Style)
        p.setStrokeWidth(stroke)
        p.setStrokeJoin(skia.Paint.kRound_Join)
        p.setStrokeCap(skia.Paint.kRound_Cap)
    if dash:
        p.setPathEffect(skia.DashPathEffect.Make(list(dash), 0))
    return p


def text(cv, s, x, y, size=34, c=T1, a=1.0, bold=False, align="l", mono=False):
    assert size >= 28, s
    if a <= 0.01:
        return 0
    f = font(size, bold, mono)
    w = f.measureText(s)
    x0 = x - (w if align == "r" else w / 2 if align == "c" else 0)
    cv.drawString(s, x0, y, f, paint(c, a))
    if LOG is not None and a > 0.3:
        LOG.append((s, (x0, y - size * 0.76, x0 + w, y + size * 0.2)))
    return w


def ease(t, start=0.0, dur=0.4):
    u = max(0.0, min(1.0, (t - start) / dur))
    return u * u * (3 - 2 * u)


def between(t, a, b=1e9, dur=0.3):
    """visible from a to b"""
    return min(ease(t, a, dur), 1 - ease(t, b - dur, dur))


def rect(cv, x, y, w, h, fill=None, edge=None, a=1.0, r=14, width=3, dash=None):
    if a <= 0.01:
        return
    rr = skia.RRect.MakeRectXY(skia.Rect.MakeXYWH(x, y, w, h), r, r)
    if fill is not None:
        cv.drawRRect(rr, paint(fill, a))
    if edge is not None:
        cv.drawRRect(rr, paint(edge, a, width, dash))


def box(cv, x, y, w, h, title, sub=(), c=BLUE, a=1.0, size=36, fill=CARD, hot=0.0):
    if a <= 0.01:
        return
    rect(cv, x, y, w, h, fill, c, a, width=3 + 4 * hot)
    n = len(sub)
    y0 = y + h / 2 - n * 20 + size * 0.36
    text(cv, title, x + w / 2, y0, size, T1, a, True, "c")
    for k, s in enumerate(sub):
        text(cv, s, x + w / 2, y0 + 46 + k * 40, 29, T2, a, align="c")


def line(cv, x0, y0, x1, y1, c=T2, a=1.0, width=4, dash=None):
    if a > 0.01:
        cv.drawLine(x0, y0, x1, y1, paint(c, a, width, dash))


def arrow(cv, x0, y0, x1, y1, c=T2, a=1.0, width=4, grow=1.0, dash=None):
    if a <= 0.01 or grow <= 0.02:
        return
    x1, y1 = x0 + (x1 - x0) * grow, y0 + (y1 - y0) * grow
    line(cv, x0, y0, x1, y1, c, a, width, dash)
    an = math.atan2(y1 - y0, x1 - x0)
    for d in (2.65, -2.65):
        line(cv, x1, y1, x1 + 20 * math.cos(an + d), y1 + 20 * math.sin(an + d), c, a, width)


def path(cv, pts, c, a=1.0, width=4, dash=None):
    if a <= 0.01 or len(pts) < 2:
        return
    p = skia.Path()
    p.moveTo(*pts[0])
    for q in pts[1:]:
        p.lineTo(*q)
    cv.drawPath(p, paint(c, a, width, dash))


def tick(cv, x, y, a=1.0, c=GREEN, s=1.0):
    path(cv, [(x - 16 * s, y), (x - 4 * s, y + 13 * s), (x + 18 * s, y - 14 * s)], c, a, 7 * s)


def cross(cv, x, y, a=1.0, c=RED, s=1.0):
    for d in (1, -1):
        line(cv, x - 15 * s, y - 15 * s * d, x + 15 * s, y + 15 * s * d, c, a, 7 * s)


def dot(cv, x, y, r, c, a=1.0):
    if a > 0.01:
        cv.drawCircle(x, y, r, paint(c, a))


def footer(cv, s, a=1.0):
    text(cv, s, W / 2, 1052, 28, T2, a, align="c")


# ====================================================================== timeline and speech cues
def pauses(wav_path):
    """middle and length of the silences inside one spoken line"""
    err = subprocess.run(["ffmpeg", "-i", str(wav_path), "-af", "silencedetect=noise=-35dB:d=0.12", "-f", "null", "-"],
                         capture_output=True, text=True).stderr
    ends = re.findall(r"silence_end: ([\d.]+) \| silence_duration: ([\d.]+)", err)
    return [(float(e) - float(d) / 2, float(d)) for e, d in ends]


def anchors(s, dur, gaps):
    """(character, second) pairs: sentence and clause ends of the text matched to the pauses of the voice"""
    marks = [m.end() for m in re.finditer(r"[.?!:,](?=\s)", s)]
    out = [(0, 0.05)]
    for m in marks:
        guess = m / len(s) * dur
        strong = s[m - 1] in ".?!:"
        cand = [(abs(g - guess) - (1.2 if strong else 0.4) * d, g) for g, d in gaps
                if g > out[-1][1] + 0.3 and abs(g - guess) < 1.7 and g < dur - 0.6 and (d > 0.35 or not strong)]
        if cand:
            out.append((m, min(cand)[1]))
    out.append((len(s), dur - 0.25))
    return out


class Chapter:
    def __init__(s, k, spec, gaps):
        s.k, s.id, s.title, s.lines = k, spec["id"], spec["chapter"], spec["lines"]
        s.dur = DUR[s.id]
        s.start, t = [], LEAD
        for d in s.dur:
            s.start.append(t)
            t += d + GAP
        s.length = t - GAP + (TAIL if k == len(SCRIPT) - 1 else 0)
        s.anch = [anchors(l, d, gaps[f"{s.id}_{i}"]) for i, (l, d) in enumerate(zip(s.lines, s.dur))]

    def at(s, i, phrase=None):
        """second in the chapter at which the voice reaches this phrase of line i"""
        if phrase is None:
            return s.start[i]
        c = s.lines[i].index(phrase)
        xs, ys = zip(*s.anch[i])
        return s.start[i] + float(np.interp(c, xs, ys))


def chapters():
    gaps = {f"{c['id']}_{i}": pauses(HERE / "audio" / f"{c['id']}_{i}.ogg") for c in SCRIPT for i in range(len(c["lines"]))}
    out = [Chapter(k, spec, gaps) for k, spec in enumerate(SCRIPT)]
    frame = 0
    t = 0.0
    for c in out:                            # whole frames per chapter, the audio is placed on the same grid
        c.first = frame
        t += c.length
        frame = round(t * FPS)
        c.frames = frame - c.first
    return out


# ====================================================================== shared pictures
def bus_pair(cv, x0, x1, y, a=1.0, c=YELLOW):
    line(cv, x0, y - 7, x1, y - 7, c, a, 5)
    line(cv, x0, y + 7, x1, y + 7, c, a, 5)


def mini_wave(cv, bits, x, y, bw, h, c, a=1.0, upto=None, width=5):
    n = len(bits) if upto is None else max(0, min(len(bits), int(upto)))
    pts = []
    for k in range(n):
        yy = y if bits[k] else y + h
        pts += [(x + k * bw, yy), (x + (k + 1) * bw, yy)]
    path(cv, pts, c, a, width)


FIELD = {"SOF": (T1, "start"), "ID": (BLUE, "identifier"), "CTRL": (YELLOW, "length"), "DATA": (GREEN, "8 bytes of data"),
         "CRC": (ORANGE, "checksum"), "CDEL": (T2, ""), "ACK": (VIOLET, "acknowledge"), "ADEL": (T2, ""), "EOF": (T2, "end")}


# ====================================================================== 1 intro
def s_intro(cv, t, ch):
    l1, l2 = ch.at(1), ch.at(2)
    a = between(t, ch.at(0), l1)
    if a > 0:
        rect(cv, 190, 230, 1540, 600, None, LINE, a, r=240, width=5)
        text(cv, "a modern car", 960, 300, 36, T2, a, align="c")
        yb = 620
        bus_pair(cv, 360, 1560, yb, a * ease(t, ch.at(0, "They talk")))
        for k, (n, col, cue) in enumerate((("engine", BLUE, "One controls"), ("brakes", GREEN, "one the brakes"), ("windows", ORANGE, "one the windows"))):
            b = a * ease(t, ch.at(0, cue))
            x = 360 + k * 450
            box(cv, x, 380, 300, 140, n, ["control unit"], col, b)
            line(cv, x + 150, 520, x + 150, yb - 7, col, b * ease(t, ch.at(0, "They talk")), 5)
        b = a * ease(t, ch.at(0, "the CAN bus"))
        text(cv, "CAN bus: one shared pair of wires", 960, 730, 46, YELLOW, b, True, "c")
        if t > ch.at(0, "They talk"):
            u = ((t * 0.45) % 1)
            dot(cv, 360 + 1200 * u, yb, 14, T1, b)
    a = between(t, l1, l2)
    if a > 0:
        text(cv, "A small piece of such a car on two boards", 960, 200, 52, T1, a, True, "c")
        b = a * ease(t, ch.at(1, "A Tiva C"))
        box(cv, 190, 380, 620, 330, "Tiva C", ["one control unit", "(ECU), written in C"], GREEN, b, 56)
        c = a * ease(t, ch.at(1, "A Basys 3"))
        box(cv, 1110, 380, 620, 330, "Basys 3 (FPGA)", ["the rest of the car", ""], BLUE, c, 52)
        d = a * ease(t, ch.at(1, "including"))
        rect(cv, 1140, 610, 560, 74, CARD2, BLUE, d, r=10)
        text(cv, "own CAN controller in Verilog", 1420, 658, 32, T1, d, True, "c")
        e = a * ease(t, ch.at(1, "A Basys 3"))
        bus_pair(cv, 810, 1110, 545, e)
        text(cv, "CAN bus", 960, 510, 36, YELLOW, e, True, "c")
    a = ease(t, l2)
    if a > 0:
        text(cv, "CAN car network", 960, 300, 100, T1, a, True, "c")
        text(cv, "Basys 3 FPGA + Tiva C microcontroller", 960, 375, 44, T2, a, align="c")
        text(cv, "A vibe-coding project: the code was written by Claude (AI)", 960, 480, 40, T1, a * ease(t, ch.at(2, "the code")), align="c")
        text(cv, "for Ömer Faruk Akbay", 960, 535, 40, T1, a * ease(t, ch.at(2, "for Ömer")), align="c")
        for k, (n, cue) in enumerate((("which part does which job", "which part"), ("how it works", "how it works"), ("what was really measured", "and what was"))):
            b = a * ease(t, ch.at(2, cue))
            box(cv, 130 + k * 570, 660, 520, 150, str(k + 1), [n], (BLUE, ORANGE, GREEN)[k], b, 44)


# ====================================================================== 2 who does what
def s_map(cv, t, ch):
    l = [ch.at(i) for i in range(4)]
    hot = lambda i: 1.0 if l[i] <= t < (l[i + 1] if i < 3 else 1e9) else 0.0
    andv = ease(t, l[3], 0.6)
    fa = ease(t, 1.0)
    rect(cv, 60, 270, 1360, 700, None, BLUE, fa, dash=(16, 10))
    text(cv, "Basys 3 (FPGA)", 90, 320, 36, BLUE, fa, True)
    ta = ease(t, l[1])
    rect(cv, 1470, 270, 390, 700, None, GREEN, ta, dash=(16, 10))
    text(cv, "Tiva C", 1500, 320, 36, GREEN, ta, True)
    yb = 800
    bus_pair(cv, 110, 1800, yb, fa)
    text(cv, "bus", 110, 852, 34, YELLOW, fa, True)
    nodes = [
        (110, "V: the car", ["engine 0x0C0", "every 10 ms", "brakes 0x1A0", "every 20 ms"], BLUE, ch.at(0, "The first one"), hot(0)),
        (530, "G: gateway", ["sends frames", "for the PC"], ORANGE, ch.at(2, "The third one"), hot(2) * (t < ch.at(2, "And the fourth"))),
        (950, "M: monitor", ["only listens,", "sees every bit,", "draws the screen"], VIOLET, ch.at(2, "And the fourth"), 1.0 * (ch.at(2, "And the fourth") <= t < l[3])),
        (1500, "ECU", ["warns above a", "speed limit,", "stores faults,", "answers a tester"], GREEN, ch.at(1, "The second"), hot(1)),
    ]
    for x, name, sub, col, start, h in nodes:
        a = ease(t, start)
        w = 320 if x < 1470 else 330
        box(cv, x, 490, w, 255, name, sub, col, a, hot=h)
        line(cv, x + w / 2, 745, x + w / 2, yb - 7, col, a, 6, (10, 10) if x == 950 else None)
    pc = ease(t, ch.at(2, "Over it"))
    box(cv, 530, 110, 320, 100, "PC (USB)", (), ORANGE, pc)
    arrow(cv, 690, 215, 690, 482, ORANGE, pc)
    mo = ease(t, ch.at(2, "draws the live"))
    box(cv, 1000, 110, 380, 100, "VGA monitor", (), VIOLET, mo)
    arrow(cv, 1190, 482, 1190, 218, VIOLET, mo)
    ms = ease(t, ch.at(2, "draws the live") + 0.5)
    box(cv, 180, 110, 300, 100, "USB mouse", (), BLUE, ms)
    arrow(cv, 270, 215, 270, 482, BLUE, ms)
    text(cv, "breaks things", 290, 252, 30, T2, ms)
    # one 0 wins
    if andv > 0:
        zero = t > ch.at(3, "so that one zero")
        for x in (270, 690, 1665):
            v = "0" if (zero and x == 1665) else "1"
            rect(cv, x + 26, 752, 62, 52, CARD2, YELLOW if v == "0" else LINE, andv, r=8)
            text(cv, v, x + 57, 790, 38, T1, andv, True, "c", True)
        rect(cv, 160, 880, 1150, 70, CARD, YELLOW, andv)
        text(cv, "one node sends 0  →  the bus reads 0" if zero else "all nodes send 1  →  the bus reads 1", 735, 927, 38, T1, andv, True, "c")
        text(cv, "0 wins (AND)", 1665, 927, 34, YELLOW, andv * zero, True, "c")
    footer(cv, "In the monitor clips later, the ECU uses a second copy of this project's controller instead of the Tiva C.", ease(t, l[1] + 1))


# ====================================================================== 3 wiring
def s_wiring(cv, t, ch):
    l1 = ch.at(1)
    a = between(t, ch.at(0), l1)
    if a > 0:
        b = a * ease(t, ch.at(0, "plugged"))
        rect(cv, 100, 230, 560, 640, CARD, GREEN, b)
        text(cv, "Tiva C", 380, 295, 46, T1, b, True, "c")
        text(cv, "stands upright in Pmod JC", 380, 345, 30, T2, b, align="c")
        rect(cv, 1150, 230, 670, 640, CARD, BLUE, a)
        text(cv, "Basys 3 (FPGA)", 1485, 295, 46, T1, a, True, "c")
        text(cv, "Pmod JC", 1485, 345, 30, T2, a, align="c")
        c1 = a * ease(t, ch.at(0, "Two short cables"))
        for y, tx, rx, col, word, right, cue in ((500, "PB5", "PD1", YELLOW, "CAN transmit", "PB7 = JC9", "One wire sends"),
                                                 (700, "PB4", "PD0", BLUE, "CAN receive", "PB6 = JC8", "one wire receives")):
            box(cv, 140, y - 55, 190, 110, tx, (), col, c1, 40)
            box(cv, 430, y - 55, 190, 110, rx, (), col, c1, 40)
            line(cv, 330, y, 430, y, col, c1, 10)
            text(cv, "cable", 380, y - 75, 30, col, c1, True, "c")
            box(cv, 1190, y - 55, 300, 110, right, (), col, c1, 40)
            line(cv, 620, y, 1190, y, col, c1, 6)
            text(cv, "on the boards' pins", 905, y + 46, 28, T2, c1, align="c")
            d = a * ease(t, ch.at(0, cue))
            text(cv, word, 1640, y + 12, 32, T1, d, True, "c")
            if d > 0:
                u = (t * 0.7) % 1
                if y == 500:
                    arrow(cv, 840, y - 34, 970, y - 34, col, d)
                    dot(cv, 330 + u * 860, y, 14, T1, d)
                else:
                    arrow(cv, 970, y - 34, 840, y - 34, col, d)
                    dot(cv, 1190 - u * 860, y, 14, T1, d)
        footer(cv, "Cables: PB5 to PD1 and PB4 to PD0. PD1 is joined with PB7, PD0 with PB6 on the Tiva board.", a)
    a = ease(t, l1)
    if a > 0:
        text(cv, "In a real car", 110, 190, 46, T1, a, True)
        y = 310
        box(cv, 110, y - 70, 330, 140, "CAN", ["controller"], BLUE, a)
        box(cv, 610, y - 70, 330, 140, "driver chip", ["(transceiver)"], ORANGE, a)
        arrow(cv, 440, y, 602, y, T2, a)
        bus_pair(cv, 940, 1800, y, a)
        text(cv, "two wires through the car", 1370, y - 40, 34, YELLOW, a, align="c")
        b = a * ease(t, ch.at(1, "Here they"))
        text(cv, "Here", 110, 500, 46, T1, b, True)
        y = 620
        box(cv, 110, y - 70, 330, 140, "CAN", ["controller"], GREEN, b)
        rect(cv, 610, y - 70, 330, 140, None, RED, b, dash=(12, 10))
        cross(cv, 775, y - 20, b, s=1.3)
        text(cv, "no driver chip", 775, y + 46, 32, T1, b, True, "c")
        line(cv, 440, y, 610, y, GREEN, b, 6)
        line(cv, 940, y, 1440, y, GREEN, b, 6)
        box(cv, 1440, y - 70, 360, 140, "FPGA pins", ["3.3 V signals"], BLUE, b)
        text(cv, "only a few centimeters", 1190, y - 30, 34, T1, b * ease(t, ch.at(1, "only a few")), align="c")
        c = a * ease(t, ch.at(1, "So this is"))
        tick(cv, 130, 765, c)
        text(cv, "a real CAN protocol", 175, 778, 38, T1, c)
        cross(cv, 750, 765, c)
        text(cv, "not a bus for long cables", 790, 778, 38, T1, c)
        d = a * ease(t, ch.at(1, "only a few") + 1.0)
        rect(cv, 110, 850, 1700, 120, 0xFF33270F, YELLOW, d)
        text(cv, "!  Power order: Tiva C on first, Basys 3 last. Switch the Basys 3 off first.", 960, 923, 38, T1, d, True, "c")


# ====================================================================== 4 one message
NB = len(FRAME)
BX, BW = 80, 1760 / (NB + 3)
RANGES = {}
for _k, (_b, _f, _s) in enumerate(FRAME):
    RANGES.setdefault(_f, [_k, _k])[1] = _k
STUFF = [k for k, x in enumerate(FRAME) if x[2]]


def zoom(cv, lo, n, y, a, mark=None, cap=""):
    """a large piece of the frame with its bits as digits"""
    if a <= 0.01:
        return
    bw = min(78, 1700 / n)
    x = 960 - bw * n / 2
    for k in range(n):
        b, f, st = FRAME[lo + k]
        col = FIELD[f][0]
        rect(cv, x + k * bw + 2, y, bw - 4, 92, CARD2 if not st else 0xFF4A2A10, col, a, r=8, width=3)
        text(cv, str(b), x + k * bw + bw / 2, y + 62, 46, T1, a, True, "c", True)
        if st:
            text(cv, "S", x + k * bw + bw / 2, y + 138, 38, ORANGE, a, True, "c")
    text(cv, cap, 960, y - 24, 36, T1, a, align="c")


def s_message(cv, t, ch):
    l = [ch.at(i) for i in range(4)]
    y0, hh = 330, 130
    steps = [(ch.at(0, "It starts"), 1), (ch.at(0, "Then comes"), RANGES["ID"][1] + 1), (ch.at(1), RANGES["CTRL"][1] + 1),
             (ch.at(1, "to eight bytes"), RANGES["DATA"][1] + 1), (ch.at(1, "Then a checksum"), RANGES["CRC"][1] + 1),
             (ch.at(2, "The sender leaves"), NB)]
    upto, prev = 0.0, 0
    for st, n in steps:
        upto = max(upto, prev + (n - prev) * ease(t, st, 1.2))
        prev = n
    a = ease(t, ch.at(0))
    text(cv, "Status message of the control unit, identifier 0x2A0", 80, 140, 40, T1, a, True)
    text(cv, "calculated example: data bytes from the monitor picture; stuff bits, CRC-15 and acknowledge computed", 80, 188, 30, T2, a)
    text(cv, "1", 40, y0 + 12, 34, T2, a, mono=True)
    text(cv, "0", 40, y0 + hh + 12, 34, T2, a, mono=True)
    # coloured fields and their names
    label = {"SOF": 232, "ID": 262, "CTRL": 262, "DATA": 262, "CRC": 262, "ACK": 232, "EOF": 262}
    for f, (lo, hi) in RANGES.items():
        if upto <= lo:
            continue
        col, name = FIELD[f]
        x0, x1 = BX + lo * BW, BX + (min(hi + 1, upto)) * BW
        rect(cv, x0, y0 - 20, x1 - x0, hh + 40, (col & 0x00FFFFFF) | 0x30000000, None, 1, r=0)
        line(cv, x0 + 2, y0 - 34, x0 + max(2, (hi + 1 - lo) * BW - 2), y0 - 34, col, ease(upto, lo, 1), 6)
        if f in label:
            x = {"SOF": BX - 40, "ACK": BX + (lo + 0.5) * BW}.get(f, BX + (lo + hi + 1) / 2 * BW)
            text(cv, name, x, label[f], 30, col, ease(upto, lo, 1), True, "l" if f == "SOF" else "c")
    bits = [b for b, _, _ in FRAME]
    n = int(upto)
    pts = [(BX - 20, y0), (BX, y0)]
    for k in range(n):
        yy = y0 if bits[k] else y0 + hh
        pts += [(BX + k * BW, yy), (BX + (k + 1) * BW, yy)]
    path(cv, pts, T1, a, 3.5)
    # stuff bits
    sa = ease(t, ch.at(3, "After five"))
    for k in STUFF:
        if k < upto:
            x = BX + (k + 0.5) * BW
            hot = sa
            p = skia.Path()
            p.moveTo(x, y0 + hh + 28)
            p.lineTo(x - 7 - 4 * hot, y0 + hh + 48 + 6 * hot)
            p.lineTo(x + 7 + 4 * hot, y0 + hh + 48 + 6 * hot)
            p.close()
            cv.drawPath(p, paint(ORANGE, 0.6 + 0.4 * hot))
            if hot:
                rect(cv, BX + k * BW, y0 - 10, BW, hh + 20, None, ORANGE, hot, r=2, width=2.5)
    text(cv, "▲ = stuff bit", 80, 556, 30, ORANGE, a)
    text(cv, f"{NB} bits  =  {NB * 2} µs at 500 kbit/s", 1500, 556, 30, T2, ease(t, ch.at(2)), align="r")

    # ---- explanation of the current sentence, in large
    w = between(t, ch.at(0), ch.at(0, "Then comes"))
    zoom(cv, 0, 1, 700, w, cap="start of frame: one 0 (the free bus is 1)")
    w = between(t, ch.at(0, "Then comes"), l[1])
    n_id = RANGES["ID"][1] - RANGES["ID"][0] + 1
    zoom(cv, RANGES["ID"][0], n_id, 700, w, cap="identifier 0x2A0 = 01010100000 (11 bits, plus stuff bits)")
    text(cv, "not “who is speaking”, but “what the message means”: here, status of the control unit", 960, 920, 34, T2,
         w * ease(t, ch.at(0, "It does not")), align="c")
    w = between(t, l[1], ch.at(1, "Then a checksum"))
    if w > 0:
        text(cv, "length = 8 bytes, then the data:", 960, 650, 38, T1, w, align="c")
        names = ["flags", "speed", "speed", "limit", "limit", "free", "counter", "CRC-8"]
        for k, v in enumerate(ECU_DATA):
            x = 190 + k * 195
            b = w * ease(t, ch.at(1, "the length") + k * 0.08, 0.25)
            rect(cv, x, 690, 180, 110, CARD2, GREEN, b)
            text(cv, f"{v:02X}", x + 90, 765, 56, T1, b, True, "c", True)
            text(cv, names[k], x + 90, 848, 30, T2, b, align="c")
        text(cv, "speed valid, engine value valid  ·  speed 0x23F3 = 92.03 km/h  ·  limit 0x0082 = 130 km/h  ·  counter 13", 960, 925, 30, T2,
             w * ease(t, ch.at(1, "to eight bytes"), 0.25), align="c")
    w = between(t, ch.at(1, "Then a checksum"), l[2])
    if w > 0:
        text(cv, "CRC-15 over everything before it (polynomial 0x4599)", 960, 660, 38, T1, w, align="c")
        box(cv, 340, 710, 500, 150, "sender", [f"calculates 0x{FRAME_CRC:04X}"], ORANGE, w)
        b = w * ease(t, ch.at(1, "Every receiver"))
        box(cv, 1080, 710, 500, 150, "every receiver", [f"calculates 0x{FRAME_CRC:04X} again"], BLUE, b)
        c = w * ease(t, ch.at(1, "and compares"))
        arrow(cv, 845, 785, 1072, 785, T2, b)
        tick(cv, 960, 740, c, s=1.3)
        text(cv, "equal", 960, 840, 34, GREEN, c, True, "c")
    w = between(t, l[2], l[3])
    if w > 0:
        k = RANGES["ACK"][0]
        x = BX + (k + 0.5) * BW
        arrow(cv, x, 600, x, y0 + hh + 58, VIOLET, w)
        for j, (name, v, col, cue) in enumerate((("sender puts", "1  (leaves it empty)", ORANGE, "The sender leaves"),
                                                 ("every receiver that understood puts", "0", BLUE, "and every receiver"),
                                                 ("the bus shows", "0  =  acknowledged", VIOLET, "That is the"))):
            b = w * ease(t, ch.at(2, cue))
            yy = 650 + j * 105
            rect(cv, 300, yy, 1320, 88, CARD, col, b)
            text(cv, name, 340, yy + 57, 36, T2, b)
            text(cv, v, 1090, yy + 57, 38, T1, b, True)
    w = ease(t, l[3])
    if w > 0:
        k = STUFF[0]
        zoom(cv, k - 5, 9, 710, w, cap="five equal bits  →  the sender inserts one opposite bit (S)")
        bw = 78
        x = 960 - bw * 9 / 2
        line(cv, x + 6, 822, x + 5 * bw - 6, 822, T1, w, 5)
        text(cv, "5 equal", x + 2.5 * bw, 872, 34, T1, w, True, "c")
        text(cv, "the receivers take it out again; every change of level is an edge to synchronise on", 960, 950, 32, T2,
             w * ease(t, ch.at(3, "These stuff")), align="c")


# ====================================================================== 5 arbitration
IDS = [(0x0C0, "engine message", BLUE), (0x1A0, "brake message", GREEN)]


def s_arbitration(cv, t, ch):
    l = [ch.at(i) for i in range(3)]
    A = [(0x0C0 >> (10 - k)) & 1 for k in range(11)]
    B = [(0x1A0 >> (10 - k)) & 1 for k in range(11)]
    diff = next(k for k in range(11) if A[k] != B[k])
    assert diff == 2 and B[diff] == 1
    x0, cw = 500, 116
    read = ch.at(1, "but reads a zero")
    # how many bits are on the wire
    u = 0.0
    s0 = ch.at(0, "Both send")
    u = 2 * ease(t, s0, l[1] - s0)
    u += 1 * ease(t, ch.at(1), 0.8)
    u += 8 * ease(t, ch.at(1, "It stops"), l[2] - ch.at(1, "It stops") - 1.0)
    n = int(u + 0.001)
    a = ease(t, ch.at(0, "So what"))
    text(cv, "Two senders start at the same moment (example)", 960, 140, 44, T1, a, True, "c")
    text(cv, "bit", 140, 225, 34, T2, a)
    for k in range(11):
        text(cv, str(k + 1), x0 + k * cw + cw / 2, 225, 34, T2, a, align="c")
    lost = ease(t, read)
    for r, (ident, name, col) in enumerate(IDS):
        y = 255 + r * 190
        bits = (A, B)[r]
        text(cv, f"0x{ident:03X}", 140, y + 50, 52, col, a, True, mono=True)
        text(cv, name, 140, y + 100, 32, T2, a)
        for k in range(11):
            stopped = r == 1 and k > diff
            rect(cv, x0 + k * cw + 5, y, cw - 10, 110, CARD, col if not stopped else LINE, a, r=10)
            if k < n:
                if not stopped:
                    text(cv, str(bits[k]), x0 + k * cw + cw / 2, y + 75, 58, T1, a, True, "c", True)
                else:
                    text(cv, "–", x0 + k * cw + cw / 2, y + 75, 58, T2, a, align="c")
    if lost > 0:
        rect(cv, x0 + diff * cw - 2, 243, cw + 4, 530, None, RED, lost, r=14, width=6)
    # the bus
    y = 660
    text(cv, "bus", 140, y + 50, 52, YELLOW, a, True)
    text(cv, "0 wins", 140, y + 100, 32, T2, a)
    for k in range(11):
        rect(cv, x0 + k * cw + 5, y, cw - 10, 110, CARD2, YELLOW, a, r=10)
        if k < n:
            text(cv, str(A[k] & B[k] if k <= diff else A[k]), x0 + k * cw + cw / 2, y + 75, 58, T1, a, True, "c", True)
    msg = a * between(t, s0, read)
    text(cv, "each sends a bit and reads the bus at the same time: equal so far", 960, 860, 38, T1, msg, align="c")
    w = between(t, read, l[2])
    if w > 0:
        text(cv, "bit 3: 0x1A0 sends 1, but reads 0  →  it stops and listens", 960, 850, 42, RED, w, True, "c")
        text(cv, "it tries again when the bus is free", 960, 915, 36, T1, w * ease(t, ch.at(1, "and tries")), align="c")
        b = w * ease(t, ch.at(1, "The other message"))
        tick(cv, 560, 970, b)
        text(cv, "0x0C0 has not lost a single bit", 600, 983, 36, T1, b)
    w = ease(t, l[2])
    if w > 0:
        text(cv, "lower identifier  =  higher priority", 960, 850, 50, T1, w, True, "c")
        b = w * ease(t, ch.at(2, "In simulation"))
        rect(cv, 250, 885, 1420, 105, CARD, BLUE, b)
        text(cv, "Simulation, two controllers: 8,400 random frames, 143 disturbances", 960, 928, 32, T2, b, align="c")
        text(cv, "0 lost, 0 wrong, 1 repeated as the standard allows", 960, 973, 34, T1, b, True, "c")
    footer(cv, "Stuff bits are left out in this picture.", a)


# ====================================================================== 6 bit timing
def s_clock(cv, t, ch):
    l1, l2 = ch.at(1), ch.at(2)
    a = between(t, ch.at(0), l1)
    if a > 0:
        text(cv, "Two boards, two clocks, no clock wire", 960, 170, 50, T1, a, True, "c")
        bits = [1, 0, 1, 0, 0, 1, 0, 1, 1, 0, 1, 0]
        for r, (name, bw, col) in enumerate((("sender's clock", 130, GREEN), ("receiver's clock (a little slower)", 136, BLUE))):
            y = 320 + r * 260
            b = a * ease(t, ch.at(0, "Every board") + r * 0.8)
            text(cv, name, 110, y - 40, 36, col, b, True)
            for k in range(13):
                line(cv, 180 + k * bw, y - 10, 180 + k * bw, y + 110, col, b * 0.8, 3, (8, 8))
            if r == 0:
                mini_wave(cv, bits, 180, y, 130, 90, T1, b)
            else:
                mini_wave(cv, bits, 180, y, 130, 90, T2, b * 0.8, width=3)
        b = a * ease(t, ch.at(0, "So how"))
        text(cv, "The boundaries drift apart (strongly exaggerated). When should the receiver look?", 960, 830, 38, YELLOW, b, True, "c")
    a = between(t, l1, l2)
    b = ease(t, l1)
    if b > 0:
        x0, cw, y = 110, 85, 300
        shift = 0
        edge = ch.at(1, "Whenever an edge")
        g = ease(t, edge + 1.0, 1.2) * a
        if a > 0:
            text(cv, "One bit = 20 small steps", 960, 160, 50, T1, a, True, "c")
            for k in range(20):
                col = VIOLET if k == 0 else (BLUE if k < 15 else ORANGE)
                c = a * ease(t, l1 + k * 0.05)
                rect(cv, x0 + k * cw + 3, y, cw - 6, 120, CARD2, col, c, r=8)
                text(cv, str(k + 1), x0 + k * cw + cw / 2, y + 75, 34, T1, c, align="c")
            text(cv, "1: sync", x0, y - 30, 32, VIOLET, a)
            text(cv, "14 steps before the sample point", x0 + 8 * cw, y - 30, 32, BLUE, a, align="c")
            text(cv, "5 after", x0 + 17.5 * cw, y - 30, 32, ORANGE, a, align="c")
            c = a * ease(t, ch.at(1, "and reads"))
            xs = x0 + 15 * cw
            arrow(cv, xs, 540, xs, y + 130, YELLOW, c, 7)
            text(cv, "sample point: 75 % of the bit", xs, 590, 38, YELLOW, c, True, "c")
            d = a * ease(t, edge)
            if d > 0:
                text(cv, "an edge arrives late (here 3 steps)  →  this bit is made longer", 960, 700, 38, T1, d, align="c")
                for k in range(20 + 3):
                    xx = 180 + k * 68
                    if k < 20 or g > 0:
                        extra = 3 <= k < 6
                        col = YELLOW if extra and g > 0 else LINE
                        rect(cv, xx + 2, 740, 64, 70, CARD2 if not extra or g == 0 else 0xFF4A3D12, col, d * (1 if k < 20 else g), r=6)
                        if extra:
                            text(cv, "+", xx + 34, 790, 38, YELLOW, d * g, True, "c")
                line(cv, 180 + 3 * 68, 722, 180 + 3 * 68, 830, RED, d, 6)
                text(cv, "edge", 180 + 3 * 68, 870, 32, RED, d, True, "c")
                text(cv, "early edge: the bit is made shorter. At most 4 steps either way.", 960, 940, 36, T2,
                     d * ease(t, ch.at(1, "by up to")), align="c")
    a = ease(t, l2)
    if a > 0:
        for k, (v, s) in enumerate((("500 kbit/s", "speed of the bus"), ("2 µs", "one bit"), ("100 ns", "one of the 20 steps"))):
            b = a * ease(t, l2 + k * 0.4)
            box(cv, 180 + k * 540, 140, 480, 170, v, [s], (BLUE, GREEN, ORANGE)[k], b, 56)
        b = a * ease(t, ch.at(2, "The first simulated"))
        rect(cv, 110, 390, 1700, 580, CARD, RED, b)
        text(cv, "A mistake in the first simulated version", 960, 465, 44, T1, b, True, "c")
        text(cv, "the bus:", 170, 590, 34, T2, b)
        mini_wave(cv, [1, 1, 0, 0, 1], 480, 540, 230, 80, T1, b)
        x = 480 + 2 * 230
        line(cv, x, 510, x, 660, YELLOW, b, 4, (10, 8))
        text(cv, "start bit arrives just at a sample point (or one clock later)", 960, 710, 34, YELLOW, b, align="c")
        c = b * ease(t, ch.at(2, "one bit was read"))
        text(cv, "read:", 170, 810, 34, T2, c)
        for k in range(2):
            arrow(cv, x + 40 + k * 120, 850, x + 40 + k * 120, 780, RED, c)
            text(cv, "0", x + 40 + k * 120, 900, 46, RED, c, True, "c", True)
        text(cv, "one bit, read twice", 1430, 830, 40, RED, c, True, "c")
        text(cv, "only visible because the two simulated clocks were different", 960, 945, 34, T2,
             c * ease(t, ch.at(2, "but only")), align="c")


# ====================================================================== 7 errors
def error_sequence():
    """the frame with one inverted data bit, the error flags, delimiter and the start of the repetition (calculated)"""
    start = RANGES["DATA"][0]
    flip = next(k for k in range(start + 5, NB) if FRAME[k][0] == 1 and not FRAME[k][2])
    seen = [b for b, _, _ in FRAME[:flip]] + [1 - FRAME[flip][0]]
    # the sender notices the wrong bit at once and sends 6 zeros; the others notice when 6 equal bits have passed
    bus = seen + [0] * 6
    run, first = 0, None
    for k, b in enumerate(bus):
        run = run + 1 if k and b == bus[k - 1] else 1
        if run == 6:
            first = k
            break
    end = max(len(bus), first + 1 + 6)
    bus += [0] * (end - len(bus))
    return flip, bus, len(seen), end


ERRSEQ = error_sequence()


def s_errors(cv, t, ch):
    l1, l2 = ch.at(1), ch.at(2)
    a = between(t, ch.at(0), l1)
    if a > 0:
        flip, bus, flag0, flag1 = ERRSEQ
        lo = flip - 14
        tail = [1] * 8 + [1] * 3 + [b for b, _, _ in FRAME[:14]]     # delimiter, pause, the same message again
        bits = bus[lo:] + tail
        bw = 1760 / len(bits)
        y, hh = 420, 160
        fl = flip - lo
        f0, f1 = flag0 - lo, flag1 - lo
        text(cv, "One inverted bit (calculated example, the status message again)", 960, 160, 42, T1, a, True, "c")
        upto = (fl + 1) * ease(t, ch.at(0), 2.0)
        upto += (f1 - fl - 1) * ease(t, ch.at(0, "it sends six"), 1.5)
        upto += (len(bits) - f1) * ease(t, ch.at(0, "and the sender repeats") - 1.0, 2.5)
        m = a * ease(t, ch.at(0, "notices"))
        rect(cv, 80 + fl * bw, y - 30, bw, hh + 60, 0xFFFFFFFF, None, m * 0.85, r=2)
        text(cv, "inverted bit", 80 + (fl + 0.5) * bw, y - 55, 34, T1, m, True, "c")
        e = a * ease(t, ch.at(0, "it sends six"))
        rect(cv, 80 + f0 * bw, y - 20, (f1 - f0) * bw, hh + 40, 0x60F0605D, RED, e, r=4)
        text(cv, "error signal", 80 + (f0 + f1) / 2 * bw, y + hh + 75, 36, RED, e, True, "c")
        text(cv, "zeros", 80 + (f0 + f1) / 2 * bw, y + hh + 118, 30, T2, e, align="c")
        mini_wave(cv, bits, 80, y, bw, hh, T1, a, upto, 4)
        text(cv, "1", 45, y + 12, 34, T2, a, mono=True)
        text(cv, "0", 45, y + hh + 12, 34, T2, a, mono=True)
        r = a * ease(t, ch.at(0, "and the sender repeats"))
        rs = f1 + 11
        rect(cv, 80 + rs * bw, y - 20, 14 * bw, hh + 40, None, GREEN, r, r=4)
        text(cv, "sent again", 80 + (rs + 7) * bw, y + hh + 75, 36, GREEN, r, True, "c")
        text(cv, "six zeros in a row break the stuffing rule: everybody notices and throws the message away", 960, 830, 36, T1,
             a * ease(t, ch.at(0, "This breaks")), align="c")
        extra = f1 - f0 - 6
        if extra:
            text(cv, f"the sender's 6 zeros and the others' 6 overlap: {f1 - f0} zeros here", 960, 895, 32, T2,
                 a * ease(t, ch.at(0, "This breaks")), align="c")
    a = between(t, l1, l2)
    b = ease(t, l1)
    if b > 0:
        # counter and scale
        n = int(32 * ease(t, ch.at(2, "That is thirty"), 3.5) + 0.001)
        tec = 8 * n
        if t < ch.at(1, "An error costs"):
            tec = 0
        elif t < l2:
            tec = 8 if t < ch.at(1, "a success") else 7
        if t >= l2:
            n = int(32 * ease(t, l2, 4.6) + 0.001)
            tec = 8 * n
        text(cv, "Every sender counts its own errors", 960, 150, 46, T1, b * ease(t, ch.at(1, "Every sender")), True, "c")
        x0, sw, y = 150, 1620, 420
        text(cv, "error counter", 150, 300, 36, T2, b)
        text(cv, str(tec), 640, 312, 88, RED if tec >= 256 else YELLOW if tec >= 128 else T1, b, True, "c", True)
        rect(cv, x0, y, sw, 90, CARD, LINE, b, r=10)
        fill = sw * min(tec, 256) / 256
        if fill > 1:
            rect(cv, x0, y, fill, 90, RED if tec >= 256 else YELLOW if tec >= 128 else GREEN, None, b, r=6)
        for v, s, al in ((0, "0", "l"), (128, "128: passive", "c"), (256, "256: off the bus", "r")):
            x = x0 + sw * v / 256
            line(cv, x, y - 14, x, y + 104, T1, b, 4)
            text(cv, s, x, y + 150, 36, T1, b, True, al)
        c = a * ease(t, ch.at(1, "An error costs"))
        box(cv, 380, 660, 500, 150, "error: +8", ["for the sender"], RED, c, 48)
        d = a * ease(t, ch.at(1, "a success"))
        box(cv, 1040, 660, 500, 150, "success: −1", ["one point back"], GREEN, d, 48)
        e = ease(t, l2)
        if e > 0:
            f = e * (1 - ease(t, ch.at(2, "The controller") - 0.4))
            text(cv, f"{n} errors in a row  ×  8  =  {tec}", 960, 740, 56, T1, f, True, "c")
            text(cv, "(below 256 it stays on the bus)", 960, 810, 34, T2, f, align="c")
            g = ease(t, ch.at(2, "The controller"))
            box(cv, 180, 620, 750, 250, "Controller in the Tiva", ["made by Texas Instruments", "off after exactly 32 errors (3.5 ms)", "silent 54 ms, then back"], GREEN, g)
            h = ease(t, ch.at(2, "and the one written"))
            box(cv, 990, 620, 750, 250, "This project's controller", ["rtl/can_core.v", "off after exactly 32 errors (3.2 ms)", "silent 3.1 ms, then back"], BLUE, h)
            footer(cv, "Measured on the real boards (results/system.json). 31 errors are not enough: counter 248.", g)


# ====================================================================== 8 trust nobody
def s_ecu(cv, t, ch):
    l1, l2 = ch.at(1), ch.at(2)
    a = between(t, ch.at(0), l1)
    if a > 0:
        text(cv, "The job: compare the vehicle speed with a limit", 960, 190, 46, T1, a, True, "c")
        b = a * ease(t, ch.at(0, "compare"))
        box(cv, 200, 380, 500, 220, "vehicle speed", ["from the brake", "message 0x1A0"], GREEN, b)
        box(cv, 1220, 380, 500, 220, "limit", ["130 km/h,", "can be changed"], ORANGE, b)
        text(cv, ">", 960, 525, 110, T1, b, True, "c")
        text(cv, "warning", 960, 600, 34, YELLOW, b, True, "c")
        c = a * ease(t, ch.at(0, "The difficult"))
        rect(cv, 280, 720, 1360, 120, CARD, RED, c)
        text(cv, "The difficult part: when must a value not be trusted?", 960, 795, 38, T1, c, True, "c")
    b = ease(t, l1)
    if b > 0:
        cues = [ch.at(1, "Did the message"), ch.at(1, "Is the checksum"), ch.at(1, "And does")]
        text(cv, "Every message carries a checksum and a counter", 960, 140, 44, T1, b, True, "c")
        msg = b * ease(t, ch.at(1, "Every message"))
        box(cv, 80, 300, 300, 200, "message", ["data, counter,", "CRC-8"], BLUE, msg)
        names = [("on time?", ["engine: 50 ms", "brakes: 100 ms"]), ("CRC-8 right?", ["over identifier", "and data"]),
                 ("counter moving?", ["not standing", "still"])]
        for k, (n, sub) in enumerate(names):
            x = 450 + k * 370
            c = b * ease(t, l1 + 0.3)
            on = ease(t, cues[k])
            box(cv, x, 300, 310, 200, n, sub, GREEN if on > 0.5 else LINE, c, 31, hot=on * (t < l2))
            arrow(cv, x - 66, 400, x - 6, 400, T2, c)
            tick(cv, x + 155, 545, b * on)
        arrow(cv, 1500, 400, 1575, 400, T2, b)
        d = b * ease(t, cues[2] + 1.0)
        bad = t > ch.at(2, "the value is marked")
        box(cv, 1580, 300, 270, 200, "value", ["not valid" if bad else "valid"], RED if bad else GREEN, d, 40)
    e = ease(t, l2)
    if e > 0:
        text(cv, "3 bad messages in a row, or nothing at all:", 110, 650, 36, T1, e, True)
        for k in range(3):
            x = 150 + k * 110
            c = e * ease(t, l2 + k * 0.4)
            rect(cv, x - 40, 680, 80, 70, CARD, RED, c, r=8)
            cross(cv, x, 715, c)
        c = e * ease(t, ch.at(2, "the value is marked"))
        arrow(cv, 440, 715, 560, 715, T2, c)
        text(cv, "value not valid", 590, 728, 40, RED, c, True)
        d = e * ease(t, ch.at(2, "No speed"))
        text(cv, "No speed is better than a wrong speed.", 110, 830, 42, YELLOW, d, True)
        text(cv, "3 good messages make it valid again.", 110, 890, 32, T2, d)
        f = e * ease(t, ch.at(2, "The fault is stored"))
        rect(cv, 1150, 610, 700, 360, CARD, ORANGE, f)
        text(cv, "fault memory", 1500, 665, 40, T1, f, True, "c")
        for k, (code, n) in enumerate((("U0100", "engine missing"), ("U0121", "brakes missing"), ("U0401", "engine bad data"),
                                       ("U0415", "brakes bad data"), ("U0073", "ECU left the bus"))):
            text(cv, code, 1190, 725 + k * 52, 34, ORANGE, f, True, mono=True)
            text(cv, n, 1370, 725 + k * 52, 34, T1, f)
    footer(cv, "Limits from firmware/app.c. Status 0x2A0, every 20 ms: warning, speed valid, engine value valid.", b)


# ====================================================================== 9 diagnosis
def frame_bytes(cv, x, y, s, a, c, align="l"):
    text(cv, s, x, y, 36, c, a, True, align, True)


def seq_msg(cv, y, to_ecu, bytes_, note, a, grow):
    if a <= 0.01:
        return
    x0, x1 = (330, 1590) if to_ecu else (1590, 330)
    col = ORANGE if to_ecu else GREEN
    arrow(cv, x0, y, x1, y, col, a, 5, grow)
    frame_bytes(cv, 960, y - 18, bytes_, a, T1, "c")
    text(cv, note, 960, y + 40, 30, T2, a, align="c")


def heads(cv, a, bottom=960):
    for x, n, c in ((330, "tester", ORANGE), (1590, "ECU", GREEN)):
        box(cv, x - 170, 110, 340, 80, n, (), c, a)
        line(cv, x, 195, x, bottom, c, a, 3, (10, 10))
    text(cv, "0x7E0 →", 560, 162, 32, ORANGE, a, mono=True)
    text(cv, "← 0x7E8", 1240, 162, 32, GREEN, a, mono=True)


def s_uds(cv, t, ch):
    l1, l2 = ch.at(1), ch.at(2)
    a = between(t, ch.at(0), l1)
    if a > 0:
        heads(cv, a)
        s = ch.at(0, "a tester asks")
        seq_msg(cv, 340, True, "03 19 02 08 CC CC CC CC", "3 bytes: read fault memory, confirmed faults only", a * ease(t, s), ease(t, s, 0.8))
        r = s + 1.6
        seq_msg(cv, 520, False, "07 59 02 0D C1 00 00 0D", "7 bytes: here they are", a * ease(t, r), ease(t, r, 0.8))
        b = a * ease(t, ch.at(0, "There is a standard"))
        rect(cv, 420, 640, 1080, 120, CARD, BLUE, b)
        text(cv, "UDS: Unified Diagnostic Services, ISO 14229-1", 960, 715, 40, T1, b, True, "c")
        c = a * ease(t, ch.at(0, "This control unit"))
        text(cv, "C1 00 00 = fault U0100, engine messages missing", 960, 850, 36, T1, c, align="c")
        text(cv, "0D = confirmed, and present now", 960, 905, 36, T1, c, align="c")
        footer(cv, "Frames as in the recording of the real boards (results/mouse_session.txt, monitor picture).", a)
    a = between(t, l1, l2)
    if a > 0:
        text(cv, "What the tester can do", 110, 160, 46, T1, a, True)
        for k, (sid, n, cue) in enumerate((("22", "read values", "read values"), ("19", "read the fault memory", "read and clear"),
                                           ("14", "clear the fault memory", "clear the fault"), ("2E", "change the speed limit", "and change"))):
            b = a * ease(t, ch.at(1, cue))
            rect(cv, 110, 210 + k * 105, 760, 88, CARD, BLUE, b)
            text(cv, sid, 150, 268 + k * 105, 40, BLUE, b, True, mono=True)
            text(cv, n, 260, 267 + k * 105, 36, T1, b)
        b = a * ease(t, ch.at(1, "For the last one"))
        # lock
        opened = t > ch.at(1, "like a key") + 0.3
        col = GREEN if opened else YELLOW
        lift = 40 if opened else 0
        if b > 0:
            p = skia.Path()
            p.addArc(skia.Rect.MakeXYWH(1330, 160 - lift, 140, 160), 180, 180)
            cv.drawPath(p, paint(col, b, 16))
            line(cv, 1330, 240 - lift, 1330, 290, col, b, 16)
            line(cv, 1470, 240 - lift, 1470, 260 - lift, col, b, 16)
            rect(cv, 1300, 280, 200, 150, col, None, b, r=18)
            dot(cv, 1400, 340, 20, BG, b)
            line(cv, 1400, 345, 1400, 390, BG, b, 14)
        text(cv, "open" if opened else "locked", 1400, 480, 38, col, b, True, "c")
        seed = 0x1234ABCD
        key = seed_key(seed)
        c = a * ease(t, ch.at(1, "For the last one"))
        for y, who, v, note, cc in ((700, "ECU → tester", f"seed  {seed:08X}", "27 01: a random number, the challenge", GREEN),
                                    (810, "tester → ECU", f"key   {key:08X}", "27 02: calculated from the seed", ORANGE),
                                    (920, "ECU → tester", "67 02", "unlocked: the limit may now be written", GREEN)):
            d = c * ease(t, ch.at(1, "For the last one") + (y - 700) / 110 * 1.2)
            rect(cv, 110, y - 60, 1700, 100, CARD, cc, d)
            text(cv, who, 150, y + 3, 34, T2, d)
            text(cv, v, 480, y + 5, 42, T1, d, True, mono=True)
            text(cv, note, 1010, y + 3, 32, T1, d)
        footer(cv, "Calculated example with the key rule of firmware/uds.c; needs the extended session first (10 03).", c)
    a = ease(t, l2)
    if a > 0:
        fade = 1 - ease(t, ch.at(2, "The longest time"))
        b = a * fade
        if b > 0:
            heads(cv, b)
            text(cv, "8 bytes per message: an answer of 11 bytes is cut in two", 960, 250, 36, YELLOW, b, True, "c")
            s = ch.at(2, "Longer answers")
            seq_msg(cv, 390, False, "10 0B 59 02 0D C1 21 00", "first frame: 11 bytes follow, here are the first 6", b * ease(t, s), ease(t, s, 0.8))
            f = ch.at(2, "The receiver says")
            seq_msg(cv, 570, True, "30 00 00 CC CC CC CC CC", "flow control: go on, send all the rest, no pause needed", b * ease(t, f), ease(t, f, 0.8))
            c = ch.at(2, "and then the rest")
            seq_msg(cv, 750, False, "21 0D C0 73 00 0D CC CC", "consecutive frame 1: the other 5 bytes", b * ease(t, c), ease(t, c, 0.8))
            text(cv, "two faults: U0121 (brakes missing) and U0073 (ECU left the bus)", 960, 880, 32, T2, b * ease(t, c), align="c")
            footer(cv, "Calculated example (ISO 15765-2); flow control and last frame as in the monitor picture.", b)
        d = ease(t, ch.at(2, "The longest time"))
        if d > 0:
            text(cv, "Longest time from a question to the first answer", 960, 260, 44, T1, d, True, "c")
            for k, (n, v, s, col) in enumerate((("measured", 0.71, "0.71 ms", GREEN), ("allowed", 50.0, "50 ms", ORANGE))):
                y = 420 + k * 210
                e = d if k == 0 else d * ease(t, ch.at(2, "Fifty"))
                text(cv, n, 110, y + 62, 40, T2, e)
                rect(cv, 360, y, 1200 * v / 50, 90, col, None, e, r=4)
                text(cv, s, 360 + 1200 * v / 50 + 30, y + 62, 46, T1, e, True)
            text(cv, "bars drawn to scale", 960, 830, 32, T2, d, align="c")
            footer(cv, "29,038 requests on the real boards, timed with the FPGA's clock (results/system.json).", d)


# ====================================================================== 10, 11 the monitor clips
CLIPS = {}
CW, CH, CX, CY = 1200, 900, 40, 100          # the 800 x 600 picture, 1.5 times
PX = 1270                                    # side panel
CLIPNOTE = "Computed from the real Verilog and C code, not filmed. Here the ECU uses this project's CAN controller; on the boards, the Tiva C's."


def clip_frame(name, sec):
    if name not in CLIPS:
        raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(ROOT / f"video/material/{name}.mp4"), "-f", "rawvideo",
                              "-pix_fmt", "bgra", "-"], capture_output=True, check=True).stdout
        CLIPS[name] = np.frombuffer(raw, np.uint8).reshape(-1, 600, 800, 4)
    v = CLIPS[name]
    k = max(0, min(len(v) - 1, int(round(sec * 30))))
    return skia.Image.fromarray(np.ascontiguousarray(v[k]), colorType=skia.kBGRA_8888_ColorType)


def white_bar(name, sec):
    """column of the white "disturbed bit" bar in the signal picture, in clip pixels"""
    clip_frame(name, sec)
    v = CLIPS[name]
    area = v[max(0, min(len(v) - 1, int(round(sec * 30)))), 345:405, 5:790, :3]
    cols = np.where((area.min(axis=2) > 225).sum(axis=0) > 50)[0]
    return int(cols[0]) + 5 if len(cols) else 135


def play(t, plan, first):
    """plan: (video second, clip second from, to): runs at real speed, holds its last picture in between"""
    sec = first
    for t0, c0, c1 in plan:
        if t >= t0:
            sec = min(c1, c0 + (t - t0))
    return sec


def show_clip(cv, name, sec, a=1.0):
    im = clip_frame(name, sec)
    p = skia.Paint()
    p.setAlphaf(a)
    cv.drawImageRect(im, skia.Rect.MakeXYWH(CX, CY, CW, CH), skia.SamplingOptions(skia.CubicResampler.Mitchell()), p)
    rect(cv, CX - 3, CY - 3, CW + 6, CH + 6, None, LINE, a, r=4)


def part(cv, x, y, w, h, c, a):
    """frame around a region given in clip pixels"""
    rect(cv, CX + x * 1.5, CY + y * 1.5, w * 1.5, h * 1.5, None, c, a, r=8, width=6)


def panel(cv, y, h, title, lines, c, a, size=36):
    if a <= 0.01:
        return
    rect(cv, PX, y, 610, h, CARD, c, a)
    text(cv, title, PX + 28, y + 56, size, T1, a, True)
    for k, s in enumerate(lines):
        text(cv, s, PX + 28, y + 108 + k * 44, 30, T2, a)


def monitor_plan(ch):
    on = ch.at(1, "too fast")
    off = ch.at(1, "only below")
    # wheel turns at 1.5 s of the clip, "too fast" appears at 4.4 s, "ok" again at 7.4 s
    down = max(on + 1.5, off + 1.2 - 1.5)
    return [(max(ch.at(1), on - 3.1), 1.3, 5.8), (down, 5.9, 8.8)]


def s_monitor(cv, t, ch):
    l1 = ch.at(1)
    sec = 1.2 if t < l1 else play(t, monitor_plan(ch), 1.3)
    a = ease(t, ch.at(0) - 0.2)
    show_clip(cv, "drive", sec, a)
    cues = [ch.at(0, "On the left"), ch.at(0, "In the middle"), ch.at(0, "On the right"), l1]
    boxes = [(3, 42, 275, 124, BLUE), (279, 42, 278, 124, GREEN), (558, 42, 239, 124, YELLOW)]
    for k, (x, y, w, h, c) in enumerate(boxes):
        part(cv, x, y, w, h, T1, between(t, cues[k], cues[k + 1]))
    f = between(t, ch.at(0), l1)
    panel(cv, 100, 170, "The live monitor", ["drawn by the FPGA itself,", "no PC involved"], VIOLET, f)
    for k, (ti, ls, c) in enumerate((("left", ["what the car sends"], BLUE), ("middle", ["what the control unit believes"], GREEN),
                                     ("right", ["the fault memory"], YELLOW))):
        panel(cv, 300 + k * 160, 135, ti, ls, c, f * ease(t, cues[k]))
    g = ease(t, l1)
    panel(cv, 100, 170, "The mouse wheel", ["drives the car:", "2 km/h per notch"], BLUE, g)
    h = g * ease(t, ch.at(1, "above one"))
    panel(cv, 300, 170, "warning ON", ["speed above 130 km/h:", "“too fast”"], YELLOW, h)
    i = g * ease(t, ch.at(1, "It goes back"))
    panel(cv, 500, 170, "warning OFF", ["only below 128 km/h:", "“ok”"], GREEN, i)
    j = g * ease(t, ch.at(1, "so the warning"))
    panel(cv, 700, 170, "2 km/h between them", ["so the warning does", "not flicker"], LINE, j)
    if t >= l1:
        part(cv, 279, 42, 278, 124, T1, ease(t, ch.at(1, "above one")))
    footer(cv, CLIPNOTE, a)


def break_plans(ch):
    silent = [(ch.at(0, "a click") - 0.9, 1.0, 3.9),                      # engine button: clip 2.0
              (ch.at(0, "After the repair") - 0.1, 4.2, 4.8),             # repair: clip 4.3
              (ch.at(0, "Then the brakes") - 0.3, 5.2, 7.4)]              # brakes button: clip 5.5
    disturb = [(ch.at(1, "inverts") - 1.0, 1.0, 7.2)]                     # click: clip 2.0
    destroy = [(ch.at(2, "every message") - 0.9, 1.1, 4.2),               # click: clip 2.0
               (ch.at(2, "As soon as") + 0.2, 4.3, 7.2)]                  # repair: clip 4.6
    return silent, disturb, destroy


def s_break(cv, t, ch):
    l1, l2 = ch.at(1), ch.at(2)
    silent, disturb, destroy = break_plans(ch)
    a = ease(t, ch.at(0) - 0.2)
    if t < l1:
        show_clip(cv, "silent", play(t, silent, 1.0), a)
        b = ease(t, ch.at(0, "the engine falls"))
        panel(cv, 100, 170, "Button: ENGINE SILENT", ["the engine messages stop"], BLUE, ease(t, ch.at(0, "a click")))
        panel(cv, 300, 170, "A fault is stored", ["U0100 engine missing:", "PRESENT"], RED, ease(t, ch.at(0, "and stores")))
        panel(cv, 500, 170, "Repaired", ["the fault stays: STORED"], YELLOW, ease(t, ch.at(0, "After the repair")))
        panel(cv, 700, 215, "Button: BRAKES SILENT", ["no trustworthy speed:", "the control unit says", "“NO SPEED”"], GREEN, ease(t, ch.at(0, "Then the brakes")))
        part(cv, 3, 473, 150, 28, T1, between(t, ch.at(0, "a click") - 0.6, ch.at(0, "The control")))
        part(cv, 558, 62, 239, 20, T1, between(t, ch.at(0, "and stores"), ch.at(0, "Then the brakes")))
        part(cv, 163, 473, 154, 28, T1, between(t, ch.at(0, "Then the brakes") - 0.3, ch.at(0, "without them") + 1))
        part(cv, 279, 42, 278, 124, T1, ease(t, ch.at(0, "and the control unit says")))
    elif t < l2:
        sec = play(t, disturb, 1.0)
        show_clip(cv, "disturb", sec)
        panel(cv, 100, 170, "Button: DISTURB BITS", ["inverts single bits,", "about 10 times per second"], ORANGE, ease(t, l1))
        b = ease(t, ch.at(1, "The picture shows"))
        if b > 0:
            rect(cv, PX, 300, 610, 330, CARD, RED, b)
            text(cv, "the same picture, enlarged:", PX + 28, 350, 30, T2, b)
            im = clip_frame("disturb", sec)
            x0 = min(max(white_bar("disturb", sec) - 130, 5), 530)
            p = skia.Paint()
            p.setAlphaf(b)
            cv.drawImageRect(im, skia.Rect.MakeXYWH(x0, 340, 240, 72), skia.Rect.MakeXYWH(PX + 15, 372, 580, 170),
                             skia.SamplingOptions(skia.CubicResampler.Mitchell()), p, skia.Canvas.kStrict_SrcRectConstraint)
            text(cv, "white bar: disturbed bit", PX + 28, 580, 30, T1, b)
            text(cv, "red line: error signal", PX + 28, 618, 30, RED, b, True)
            part(cv, 3, 318, 310, 100, T1, b * (1 - ease(t, ch.at(1, "And yet"))))
        panel(cv, 660, 220, "Every message arrives", ["it is simply sent again", "(10-minute test: 29,038", "inverted bits, 0 lost)"], GREEN, ease(t, ch.at(1, "And yet")))
    else:
        show_clip(cv, "destroy", play(t, destroy, 1.1))
        panel(cv, 100, 170, "Button: DESTROY ECU MSGS", ["every status message of", "the control unit is hit"], RED, ease(t, l2), 34)
        panel(cv, 300, 170, "After 32 errors", ["it leaves the bus,", "the screen says SILENT"], YELLOW, ease(t, ch.at(2, "After thirty")))
        b = ease(t, ch.at(2, "It tries"))
        if b > 0:
            rect(cv, PX, 500, 610, 200, CARD, ORANGE, b)
            text(cv, "It tries again and again:", PX + 28, 552, 32, T1, b, True)
            text(cv, "off the bus → wait 50 ms →", PX + 28, 605, 30, T2, b)
            text(cv, "come back → hit again", PX + 28, 649, 30, T2, b)
        panel(cv, 730, 215, "Disturbance ends", ["it is back, and the fault", "U0073 “ECU left bus”", "is written down"], GREEN, ease(t, ch.at(2, "As soon as")))
        part(cv, 643, 473, 154, 28, T1, 0)
        part(cv, 485, 505, 150, 28, T1, between(t, l2, ch.at(2, "After thirty")))
        part(cv, 279, 42, 278, 124, T1, between(t, ch.at(2, "and the screen"), ch.at(2, "It tries")))
        part(cv, 558, 126, 239, 20, T1, ease(t, ch.at(2, "and has written")))
    footer(cv, CLIPNOTE, a)


# ====================================================================== 12 measured
def s_tests(cv, t, ch):
    l1, l2 = ch.at(1), ch.at(2)
    a = between(t, ch.at(0), l1)
    if a > 0:
        text(cv, "Tested on the two real boards", 960, 150, 48, T1, a, True, "c")
        n = int(38 * ease(t, ch.at(0, "A program"), 3.0) + 0.001)
        text(cv, f"{n} of 38 checks passed", 960, 270, 72, GREEN, a, True, "c")
        for k in range(38):
            x = 200 + (k % 19) * 84
            y = 310 + (k // 19) * 66
            rect(cv, x, y, 64, 50, CARD, GREEN if k < n else LINE, a, r=8)
            if k < n:
                tick(cv, x + 32, y + 24, a, s=0.8)
        text(cv, "Judges that were not written for this project:", 960, 520, 38, T1, a * ease(t, ch.at(0, "The judges")), True, "c")
        for k, (n1, n2, cue) in enumerate((("udsoncan", "diagnosis", "two open source"), ("python-can-isotp", "long messages", "two open source"),
                                           ("sigrok", "logic analyzer decoder", "the decoder"), ("Tiva controller", "Texas Instruments", "and the commercial"))):
            b = a * ease(t, ch.at(0, cue) + (0.6 if k == 1 else 0))
            box(cv, 80 + k * 450, 580, 410, 200, n1, [n2], (BLUE, BLUE, ORANGE, GREEN)[k], b, 36)
    a = between(t, l1, l2)
    if a > 0:
        text(cv, "10 minutes of driving, diagnosis and random disturbances", 960, 150, 44, T1, a, True, "c")
        rows = [("messages on the bus", 323327, BLUE, ch.at(1, "In ten minutes")), ("bits inverted on purpose", 29038, ORANGE, ch.at(1, "More than twenty")),
                ("requests answered correctly", 29038, GREEN, ch.at(1, "and every question")), ("messages lost or doubled", 0, GREEN, ch.at(1, "No message"))]
        for k, (n, v, c, s) in enumerate(rows):
            y = 230 + k * 185
            b = a * ease(t, s)
            rect(cv, 110, y, 1700, 155, CARD, c, b)
            text(cv, n, 160, y + 62, 38, T1, b)
            text(cv, f"{int(v * ease(t, s, 1.6)):,}", 1760, y + 80, 70, T1, b, True, "r")
            if v:
                rect(cv, 160, y + 98, 1200 * v / 323327 * ease(t, s, 1.6), 30, c, None, b, r=4)
            else:
                tick(cv, 190, y + 108, b, s=1.3)
        footer(cv, "Also 0 faults stored by mistake. Source: results/system.json and the README.", a)
    a = ease(t, l2)
    if a > 0:
        text(cv, "Bus almost full", 500, 170, 46, T1, a, True, "c")
        rect(cv, 160, 240, 680, 120, CARD, LINE, a)
        rect(cv, 160, 240, 680 * 0.95 * ease(t, l2, 1.5), 120, ORANGE, None, a)
        text(cv, "about 95 % bus load", 500, 435, 44, T1, a, True, "c")
        b = a * ease(t, ch.at(2, "the Tiva still"))
        tick(cv, 500, 530, b, s=2)
        text(cv, "6,000 frames in bursts:", 500, 640, 38, T1, b, align="c")
        text(cv, "the Tiva C received all, 0 errors", 500, 695, 38, T1, b, True, "c")
        c = a * ease(t, ch.at(2, "And the independent"))
        text(cv, "Independent decoder (sigrok)", 1400, 170, 46, T1, c, True, "c")
        box(cv, 1040, 240, 720, 120, "real wire → logic analyzer", (), BLUE, c, 36)
        arrow(cv, 1400, 362, 1400, 440, T2, c)
        text(cv, f"{int(1269 * ease(t, ch.at(2, 'And the independent'), 2.0)):,}", 1400, 540, 100, T1, c, True, "c")
        text(cv, "messages compared with the FPGA's log", 1400, 610, 32, T2, c, align="c")
        d = a * ease(t, ch.at(2, "without one"))
        text(cv, "0 differences", 1400, 700, 60, GREEN, d, True, "c")


# ====================================================================== 13 bugs
def s_bugs(cv, t, ch):
    l = [ch.at(i) for i in range(3)]
    k = sum(t >= x for x in l[1:])
    titles = ["new controller counted too fast", "ECU blamed the wrong part", "the observer went blind"]
    for i in range(3):
        a = ease(t, l[i])
        on = i == k
        rect(cv, 60 + i * 610, 100, 580, 110, CARD2 if on else CARD, RED if on else LINE, a, width=5 if on else 2)
        text(cv, f"bug {i + 1}", 60 + i * 610 + 290, 145, 34, RED if on else T2, a, True, "c")
        text(cv, titles[i], 60 + i * 610 + 290, 188, 29, T1, a, align="c")
    if k == 0:
        a = ease(t, l[0])
        text(cv, "After a “passive” error flag, the controller waits for dominant bits (zeros):", 960, 290, 36, T1, a, align="c")
        for n in range(8):
            x = 270 + n * 180
            b = a * ease(t, ch.at(0, "the new controller") + n * 0.15)
            rect(cv, x, 440, 150, 110, CARD, LINE, b)
            text(cv, "0", x + 75, 518, 60, T1, b, True, "c", True)
            text(cv, f"{n + 1}.", x + 75, 596, 32, T2, b, align="c")
        w = a * ease(t, ch.at(0, "counted too fast"))
        arrow(cv, 525, 360, 525, 430, RED, w, 7)
        text(cv, "counter +8 here (wrong)", 525, 345, 34, RED, w, True, "c")
        r = a * ease(t, ch.at(0, "It would have"))
        arrow(cv, 1605, 690, 1605, 615, GREEN, r, 7)
        text(cv, "right: +8 only at the 8th zero", 1500, 740, 34, GREEN, r, True, "c")
        text(cv, "Too early off the bus.", 500, 830, 42, T1, r, True, "c")
        text(cv, "Found by the simulation of the complete design.", 1250, 830, 36, T2,
             a * ease(t, ch.at(0, "The simulation")), align="c")
    elif k == 1:
        a = ease(t, l[1])
        box(cv, 150, 380, 420, 220, "engine unit", ["works, keeps", "sending"], BLUE, a)
        bus_pair(cv, 570, 1350, 490, a)
        box(cv, 1350, 380, 420, 220, "ECU", ["off the bus itself"], GREEN, a)
        b = a * ease(t, ch.at(1, "While it was"))
        cross(cv, 1280, 490, b, s=2.6)
        text(cv, "hears nothing", 1140, 420, 36, RED, b, True, "c")
        c = a * ease(t, ch.at(1, "and stored"))
        rect(cv, 1090, 660, 700, 100, CARD, RED, c)
        text(cv, "stored: “engine messages missing”", 1440, 722, 34, T1, c, True, "c")
        d = a * ease(t, ch.at(1, "In a workshop"))
        arrow(cv, 1090, 710, 380, 615, RED, d, 5, dash=(14, 10))
        text(cv, "a workshop would replace the wrong part", 560, 780, 34, T1, d, align="c")
        e = a * ease(t, ch.at(1, "It happened"))
        text(cv, "Only sometimes, in a long test on the real boards.", 960, 890, 38, YELLOW, e, True, "c")
        f = a * ease(t, ch.at(1, "It happened") + 1.5)
        text(cv, "Fix (firmware/app.c): when we hear nothing, do not blame the others.", 960, 955, 32, T2, f, align="c")
    else:
        a = ease(t, l[2])
        bus_pair(cv, 200, 1720, 780, a)
        blind = a * ease(t, ch.at(2, "so it had")) * (1 - ease(t, ch.at(2, "Now the monitor")))
        fixed = a * ease(t, ch.at(2, "Now the monitor"))
        box(cv, 300, 450, 520, 220, "G: gateway", ["sends for the PC" if fixed > 0.5 else "sends and observes"], ORANGE, a)
        line(cv, 560, 670, 560, 773, ORANGE, a * (1 - (blind > 0.5)), 6)
        if blind > 0:
            line(cv, 560, 670, 560, 705, ORANGE, blind, 6)
            cross(cv, 560, 738, blind, s=1.4)
            text(cv, "has to leave the bus sometimes:", 1340, 500, 38, T1, blind, align="c")
            text(cv, "blind for 3 ms", 1340, 570, 60, RED, blind, True, "c")
        box(cv, 1080, 450, 520, 220, "M: monitor", ["only listens"], VIOLET, fixed)
        line(cv, 1340, 670, 1340, 773, VIOLET, fixed, 6, (10, 10))
        tick(cv, 1340, 390, fixed, s=2)
        text(cv, "Test setup: the observer was also a sender.", 960, 300, 40, T1, a, True, "c")


# ====================================================================== 14 limits and end
def s_end(cv, t, ch):
    l1 = ch.at(1)
    a = between(t, ch.at(0), l1)
    if a > 0:
        text(cv, "Limits", 960, 170, 60, T1, a, True, "c")
        rows = [("No CAN driver chips (transceivers)", "3.3 V signals, not for long cables", "There are no driver"),
                ("Only 500 kbit/s tested", "the Tiva driver uses standard identifiers only", "Only one speed"),
                ("Fault memory and limit survive a reset", "but not a power cycle", "The fault memory"),
                ("The security key is a demonstration", "not a secret; overload frames were not provoked", "And the key")]
        for k, (h, s, cue) in enumerate(rows):
            b = a * ease(t, ch.at(0, cue))
            y = 240 + k * 180
            rect(cv, 210, y, 1500, 150, CARD, YELLOW, b)
            text(cv, "!", 265, y + 100, 72, YELLOW, b, True, "c")
            text(cv, h, 340, y + 68, 40, T1, b, True)
            text(cv, s, 340, y + 118, 32, T2, b)
    a = ease(t, l1)
    if a > 0:
        text(cv, "A small car network", 960, 170, 56, T1, a, True, "c")
        for k, (s, cue) in enumerate((("every part can be broken with one click", "in which every part"), ("every reaction can be checked", "and every reaction"))):
            b = a * ease(t, ch.at(1, cue))
            tick(cv, 470, 270 + k * 80, b)
            text(cv, s, 520, 283 + k * 80, 42, T1, b)
        c = a * ease(t, ch.at(1, "All files"))
        rect(cv, 200, 450, 1520, 480, CARD, BLUE, c)
        text(cv, "github.com/Omerfarukakbay/Personal_Projects", 960, 540, 44, BLUE, c, True, "c")
        text(cv, "Vibe Coding / CAN Car Network on Basys 3 and Tiva C", 960, 610, 38, T1, c, align="c")
        for k, (n, s) in enumerate((("rtl/", "Verilog"), ("firmware/", "C for the Tiva"), ("host/", "tests"), ("sim/", "simulation"), ("results/", "measured"))):
            x = 240 + k * 292
            rect(cv, x, 660, 272, 140, CARD2, LINE, c)
            text(cv, n, x + 136, 720, 36, T1, c, True, "c", True)
            text(cv, s, x + 136, 770, 28, T2, c, align="c")
        text(cv, "Vibe-coded with Claude Code. Voice: Piper, synthetic.", 960, 880, 30, T2, c, align="c")


SCENES = [s_intro, s_map, s_wiring, s_message, s_arbitration, s_clock, s_errors, s_ecu, s_uds, s_monitor, s_break, s_tests, s_bugs, s_end]
assert len(SCENES) == len(SCRIPT)


# ====================================================================== frames, sound, film
def draw(ch, t):
    su = skia.Surface(W, H)
    cv = su.getCanvas()
    cv.clear(BG)
    title = between(t, -1, LEAD + 0.05, 0.25)
    if t >= LEAD - 0.25:
        SCENES[ch.k](cv, t, ch)
        ha = ease(t, LEAD - 0.1)
        text(cv, f"{ch.k + 1} / {len(SCRIPT)}   {ch.title}", 40, 56, 34, T2, ha, True)
        line(cv, 40, 76, 1880, 76, LINE, ha, 2)
    if title > 0:
        cv.drawRect(skia.Rect.MakeWH(W, H), paint(BG, title))
        text(cv, f"{ch.k + 1}", W / 2, 450, 60, YELLOW, title, True, "c")
        text(cv, ch.title, W / 2, 580, 84, T1, title, True, "c")
    end = ch.length - t
    if end < 0.25:
        cv.drawRect(skia.Rect.MakeWH(W, H), paint(BG, 1 - max(0.0, end / 0.25)))
    return su


def pixels(su):
    return su.makeImageSnapshot().tobytes()


def render(job):
    ch, tmp = job
    out = tmp / f"{ch.id}.mp4"
    p = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgra", "-s", f"{W}x{H}", "-r", str(FPS),
                          "-i", "-", "-c:v", "libx264", "-preset", "slow", "-crf", "20", "-pix_fmt", "yuv420p", "-threads", "2",
                          str(out)], stdin=subprocess.PIPE)
    for k in range(ch.frames):
        p.stdin.write(pixels(draw(ch, k / FPS)))
    p.stdin.close()
    assert p.wait() == 0
    print("rendered", ch.id, flush=True)
    return out


def soundtrack(chs, out):
    rate = 48000
    total = chs[-1].first + chs[-1].frames
    mix = np.zeros(round(total / FPS * rate), np.float32)
    for c in chs:
        for i, st in enumerate(c.start):
            raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(HERE / "audio" / f"{c.id}_{i}.ogg"), "-f", "f32le", "-ac", "1",
                                  "-ar", str(rate), "-"], capture_output=True, check=True).stdout
            x = np.frombuffer(raw, np.float32)
            n = round((c.first / FPS + st) * rate)
            assert n + len(x) <= len(mix) and st + len(x) / rate <= c.length + 0.05, (c.id, i)
            mix[n:n + len(x)] += x
    with wave.open(str(out), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes((np.clip(mix, -1, 1) * 32767).astype(np.int16).tobytes())


def thumbnail():
    su = skia.Surface(W, H)
    cv = su.getCanvas()
    cv.clear(BG)
    text(cv, "CAN car network", 960, 290, 150, T1, 1, True, "c")
    text(cv, "a CAN controller from scratch on an FPGA, a control unit in C", 960, 390, 46, T2, align="c")
    bits = [b for b, _, _ in FRAME]
    bw = 1760 / NB
    for f, (lo, hi) in RANGES.items():
        rect(cv, 80 + lo * bw, 500, (hi - lo + 1) * bw, 240, (FIELD[f][0] & 0x00FFFFFF) | 0x40000000, None, 1, r=0)
    mini_wave(cv, bits, 80, 540, bw, 160, T1, 1, None, 5)
    box(cv, 250, 820, 600, 150, "Basys 3 (FPGA)", ["the rest of the car"], BLUE, 1, 48)
    box(cv, 1070, 820, 600, 150, "Tiva C", ["the control unit"], GREEN, 1, 48)
    bus_pair(cv, 850, 1070, 895)
    su.makeImageSnapshot().resize(1280, 720, skia.SamplingOptions(skia.CubicResampler.Mitchell())).save(str(ROOT / "docs/images/video.png"), skia.kPNG)


def overlaps(rects):
    bad = []
    for i, (s, r) in enumerate(rects):
        if r[0] < 0 or r[2] > W or r[1] < 0 or r[3] > H:
            bad.append(f"outside: {s!r}")
        for s2, q in rects[i + 1:]:
            if s and s2 and min(r[2], q[2]) - max(r[0], q[0]) > 1 and min(r[3], q[3]) - max(r[1], q[1]) > 1:
                bad.append(f"overlap: {s!r} / {s2!r}")
    return bad


def stills(chs, folder):
    """four frames per chapter, and every 0.25 s a check of the text boxes"""
    global LOG
    folder.mkdir(parents=True, exist_ok=True)
    for c in chs:
        found = {}
        for k in range(int((c.length - LEAD - 0.3) * 4)):
            t = LEAD + 0.2 + k / 4
            LOG = []
            draw(c, t)
            for b in overlaps(LOG):
                found.setdefault(b, round(t, 2))
        LOG = None
        for b, t in found.items():
            print(c.id, t, b)
        picks = [(c.start[0] + c.dur[0] * 0.8)] + [c.start[i] + c.dur[i] * 0.85 for i in range(1, len(c.dur))] + [c.length - 0.4]
        for i in range(len(c.dur)):
            picks.append(c.start[i] + c.dur[i] * 0.4)
        for j, t in enumerate(sorted(picks)):
            draw(c, t).makeImageSnapshot().save(str(folder / f"{c.id}_{j}.png"), skia.kPNG)


def main():
    chs = chapters()
    total = (chs[-1].first + chs[-1].frames) / FPS
    print(f"length {total:.1f} s")
    for c in chs:
        print(f"  {int(c.first / FPS) // 60}:{int(c.first / FPS) % 60:02d}  {c.title}")
    if "--stills" in sys.argv:
        stills(chs, pathlib.Path(sys.argv[sys.argv.index("--stills") + 1]))
        return
    thumbnail()
    with tempfile.TemporaryDirectory() as d:
        tmp = pathlib.Path(d)
        soundtrack(chs, tmp / "sound.wav")
        with ProcessPoolExecutor(4) as ex:
            parts = list(ex.map(render, [(c, tmp) for c in chs]))
        (tmp / "list.txt").write_text("".join(f"file '{p}'\n" for p in parts))
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", str(tmp / "list.txt"), "-i",
                        str(tmp / "sound.wav"), "-c:v", "copy", "-c:a", "aac", "-b:a", "128k", "-ac", "2", "-movflags", "+faststart",
                        str(ROOT / "video/can_network.mp4")], check=True)


if __name__ == "__main__":
    main()
