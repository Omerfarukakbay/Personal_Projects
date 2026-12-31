"""Renders the long explanation video from script.json and the finished narration.

    python video/deep/make_deep_video.py              render video/motor_hil_explained.mp4 and the thumbnail
    python video/deep/make_deep_video.py --check      search every half second for overlapping or cut-off text
    python video/deep/make_deep_video.py --stills DIR [chapter ...]     export still frames

Needs ffmpeg, gcc, numpy, skia-python, matplotlib (through host/figures.py) and the DejaVu Sans font.
Pictures are drawn with skia. Every curve comes from results/, from the project's own bit-exact motor model
(labelled "simulated" on screen) or from the two recordings in video/material/. Working files go to build/deep_video/.
"""
import json, math, pathlib, re, shutil, subprocess, sys, wave
from concurrent.futures import ProcessPoolExecutor
import numpy as np, skia

here = pathlib.Path(__file__).resolve().parent
root = here.parents[1]
sys.path[:0] = [str(root / "host"), str(root / "connect")]
sys.dont_write_bytecode = True
import boards, simulate
from hil.plant import Plant, window_counts, compare_value
from hil.params import Motor, amps_to_i25, I_FS, W_FS

B = root / "build/deep_video"
W, H, FPS = 1920, 1080, 30
LEAD, GAP, TAIL = 1.0, 0.5, 1.6            # silence before a chapter, between lines, after the last chapter
BG, CARD, LINE, T1, T2 = 0xFF111111, 0xFF1C1C1C, 0xFF3A3A3A, 0xFFEFEFEF, 0xFFB0B0B0
S1, S2, S3, GOOD, CRIT, WARN = 0xFF4A9DF5, 0xFFF0782F, 0xFF00B894, 0xFF2FBF4A, 0xFFF05A5B, 0xFFF2C14E

SCRIPT = json.loads((here / "script.json").read_text())
DUR = json.loads((here / "durations.json").read_text())

# ====================================================================== timing
SIL = {}


def silences(cid, k):
    """(start, end) of the pauses inside one narration line"""
    if (cid, k) not in SIL:
        r = subprocess.run(["ffmpeg", "-hide_banner", "-nostats", "-i", str(here / f"audio/{cid}_{k}.ogg"), "-af", "silencedetect=noise=-38dB:d=0.22", "-f", "null", "-"],
                           capture_output=True, text=True, check=True).stderr
        a = [float(x) for x in re.findall(r"silence_start: ([0-9.]+)", r)]
        b = [float(x) for x in re.findall(r"silence_end: ([0-9.]+)", r)]
        SIL[cid, k] = list(zip(a, b))
    return SIL[cid, k]


class Chapter:
    def __init__(s, n, item):
        s.n, s.id, s.title, s.lines = n, item["id"], item["chapter"], item["lines"]
        t, s.L, s.E = LEAD, [], []
        for d in DUR[s.id]:
            s.L.append(t); s.E.append(t + d); t += d + GAP
        end = s.E[-1] + (TAIL if n == len(SCRIPT) else 0)
        s.frames = math.ceil(end * FPS)
        s.T = s.frames / FPS

    def cue(s, k, phrase):
        """time at which `phrase` of line k is spoken: position by characters over the voiced time, snapped to a pause"""
        text = s.lines[k]; p = text.index(phrase); d = DUR[s.id][k]
        sil = [(a, b) for a, b in silences(s.id, k) if b < d - .05]
        voiced, prev, spans = 0.0, 0.0, []
        for a, b in sil + [(d, d)]:
            spans.append((prev, a)); voiced += a - prev; prev = b
        want = p / len(text) * voiced
        for a, b in spans:
            if want <= b - a: break
            want -= b - a
        t = a + min(want, b - a)
        before = text[:p].rstrip()
        if before and before[-1] in ".,:?!":
            ends = [e for _, e in sil if abs(e - t) < 1.3]
            if ends: t = min(ends, key=lambda e: abs(e - t))
        return s.L[k] + t


CH = [Chapter(n + 1, item) for n, item in enumerate(SCRIPT)]
START = np.cumsum([0] + [c.frames for c in CH]) / FPS

# ====================================================================== drawing
_typeface = {}


def face(bold, mono):
    k = bold, mono
    if k not in _typeface:
        _typeface[k] = skia.FontMgr().matchFamilyStyle("DejaVu Sans Mono" if mono else "DejaVu Sans",
                                                       skia.FontStyle(700 if bold else 400, 5, skia.FontStyle.kUpright_Slant))
    return _typeface[k]


_font = {}


def font(size, bold=False, mono=False):
    assert size >= 28, size
    if (size, bold, mono) not in _font:
        _font[size, bold, mono] = skia.Font(face(bold, mono), size)
    return _font[size, bold, mono]


BOXES = None            # list of drawn text boxes while checking
FADE = [1.0]            # alpha of the current layer


def paint(c, a=1.0, stroke=0, dash=None):
    p = skia.Paint(AntiAlias=True, Color=c)
    p.setAlphaf(max(0.0, min(1.0, a * FADE[-1])))
    if stroke:
        p.setStyle(skia.Paint.kStroke_Style); p.setStrokeWidth(stroke)
        p.setStrokeJoin(skia.Paint.kRound_Join); p.setStrokeCap(skia.Paint.kRound_Cap)
    if dash: p.setPathEffect(skia.DashPathEffect.Make(list(dash), 0))
    return p


def width(s, size, bold=False, mono=False):
    return font(size, bold, mono).measureText(s)


def text(cv, s, x, y, size=32, c=T1, a=1.0, bold=False, align="l", mono=False):
    if a * FADE[-1] <= .01: return 0
    f = font(size, bold, mono); w = f.measureText(s)
    x0 = x - (w if align == "r" else w / 2 if align == "c" else 0)
    cv.drawString(s, x0, y, f, paint(c, a))
    if BOXES is not None and a * FADE[-1] > .35:
        m = cv.getTotalMatrix()
        r = m.mapRect(skia.Rect.MakeLTRB(x0, y - .74 * size, x0 + w, y + .22 * size))
        BOXES.append((s, r.left(), r.top(), r.right(), r.bottom()))
    return w


def ease(t, start=0.0, dur=0.5):
    u = max(0.0, min(1.0, (t - start) / dur))
    return u * u * (3 - 2 * u)


def span(t, a, b, fade=0.4):
    """1 between a and b, with soft edges"""
    return ease(t, a, fade) * (1 - ease(t, b - fade, fade))


class layer:
    def __init__(s, a): s.a = a
    def __enter__(s): FADE.append(FADE[-1] * s.a); return s.a > .01
    def __exit__(s, *e): FADE.pop()


def rrect(cv, x, y, w, h, c=CARD, a=1.0, r=14, stroke=0, dash=None):
    cv.drawRRect(skia.RRect.MakeRectXY(skia.Rect.MakeXYWH(x, y, w, h), r, r), paint(c, a, stroke, dash))


def card(cv, x, y, w, h, c=LINE, a=1.0, sw=3, dash=None):
    rrect(cv, x, y, w, h, CARD, a); rrect(cv, x, y, w, h, c, a, 14, sw, dash)


def line(cv, x0, y0, x1, y1, c=T2, a=1.0, w=4, dash=None):
    cv.drawLine(x0, y0, x1, y1, paint(c, a, w, dash))


def arrow(cv, x0, y0, x1, y1, c=T2, a=1.0, w=4, dash=None, head=18):
    line(cv, x0, y0, x1, y1, c, a, w, dash)
    an = math.atan2(y1 - y0, x1 - x0)
    for d in (2.6, -2.6):
        line(cv, x1, y1, x1 + head * math.cos(an + d), y1 + head * math.sin(an + d), c, a, w)


def dot(cv, x, y, r, c, a=1.0, stroke=0):
    cv.drawCircle(x, y, r, paint(c, a, stroke))


def poly(cv, pts, c, a=1.0, w=4, dash=None, fill=False, close=False):
    if len(pts) < 2: return
    p = skia.Path(); p.moveTo(*pts[0])
    for q in pts[1:]: p.lineTo(*q)
    if close or fill: p.close()
    cv.drawPath(p, paint(c, a, 0 if fill else w, dash))


def mark(cv, kind, x, y, r=16, a=1.0):
    """shape plus colour: ok = tick in a circle, bad = cross in a square, warn = ! in a triangle, few = open ring"""
    if kind == "ok":
        dot(cv, x, y, r, GOOD, a); poly(cv, [(x - r * .5, y), (x - r * .1, y + r * .4), (x + r * .55, y - r * .4)], 0xFF000000, a, r * .24)
    elif kind == "bad":
        rrect(cv, x - r, y - r, 2 * r, 2 * r, CRIT, a, 3)
        for s in (1, -1): line(cv, x - r * .5, y - r * .5 * s, x + r * .5, y + r * .5 * s, 0xFF000000, a, r * .24)
    elif kind == "warn":
        poly(cv, [(x, y - r * 1.15), (x + r * 1.15, y + r * .85), (x - r * 1.15, y + r * .85)], WARN, a, fill=True)
        line(cv, x, y - r * .4, x, y + r * .2, 0xFF000000, a, r * .24); dot(cv, x, y + r * .55, r * .14, 0xFF000000, a)
    else:
        dot(cv, x, y, r - 2, T2, a, 4)


class Axes:
    def __init__(s, x, y, w, h, x0, x1, y0, y1): s.__dict__.update(x=x, y=y, w=w, h=h, x0=x0, x1=x1, y0=y0, y1=y1)
    def X(s, v): return s.x + (v - s.x0) / (s.x1 - s.x0) * s.w
    def Y(s, v): return s.y + s.h - (v - s.y0) / (s.y1 - s.y0) * s.h

    def frame(s, cv, title, yt=(), xt=(), a=1.0, unit="ms"):
        for v in yt:
            line(cv, s.x, s.Y(v), s.x + s.w, s.Y(v), LINE, a, 1.5)
            text(cv, f"{v:g}", s.x - 14, s.Y(v) + 10, 28, T2, a, align="r")
        for v in xt: text(cv, f"{v:g} {unit}".strip(), s.X(v), s.y + s.h + 40, 28, T2, a, align="c")
        if title: text(cv, title, s.x, s.y - 22, 30, T1, a)

    def line(s, cv, xs, ys, c, upto=None, w=4, a=1.0, dash=None, head=False, step=False):
        xs, ys = np.asarray(xs, float), np.asarray(ys, float)
        sel = (xs >= s.x0) & (xs <= (s.x1 if upto is None else min(upto, s.x1)))
        xs, ys = xs[sel], ys[sel]
        if len(xs) < 2: return
        px = s.x + (xs - s.x0) / (s.x1 - s.x0) * s.w
        py = s.y + s.h - (np.clip(ys, s.y0, s.y1) - s.y0) / (s.y1 - s.y0) * s.h
        if step: px, py = np.repeat(px, 2)[1:], np.repeat(py, 2)[:-1]
        poly(cv, list(zip(px.tolist(), py.tolist())), c, a, w, dash)
        if head: dot(cv, px[-1], py[-1], 8, c, a)


def key(cv, x, y, c, label, a=1.0, dash=None, size=30):
    """legend entry: line style and text, so colour is not the only difference"""
    line(cv, x, y - 10, x + 56, y - 10, c, a, 5, dash)
    return 70 + text(cv, label, x + 70, y, size, T1, a)


def chip(cv, x, y, s, c, a=1.0, size=30, align="l", dash=None):
    w = width(s, size) + 36
    x0 = x - (w if align == "r" else w / 2 if align == "c" else 0)
    card(cv, x0, y - size - 6, w, size + 26, c, a, 3, dash)
    text(cv, s, x0 + 18, y + 2, size, T1, a)
    return w


# ====================================================================== data
_cache = {}


def cached(f):
    def g(*a):
        if (f.__name__, a) not in _cache: _cache[f.__name__, a] = f(*a)
        return _cache[f.__name__, a]
    return g


@cached
def npz(k): return dict(np.load(root / f"results/{k}.npz"))


@cached
def js(p): return json.loads((root / p).read_text())


@cached
def positions(): return js("connect/positions.json")


def ms(a): return np.arange(len(a)) * 0.1


@cached
def wrong_sign():
    """SIMULATED: rotor held, a current controller with the gains of control.c whose measurement has the wrong sign"""
    p = Plant(Motor()); p.write("ICOUL", amps_to_i25(30))
    integ, d, cur = 0.0, (0, 0), [0.0]
    for k in range(60):
        p.period(*d); i = p.i25 / 2**24 * I_FS; cur.append(i)
        e = 1.0 - (-i)                                  # sign error
        v = max(-23.28, min(23.28, 1.75 * e + integ))
        if abs(v) < 23.28: integ += 3500.0 * 1e-4 * e
        d = (int(v / 24.0 * 32767), 1)
    return np.array(cur)


@cached
def model_error():
    """SIMULATED: the comparison of sim/check_model.py, fixed point against double-precision RK4"""
    m = Motor(Tc=0.0); p = Plant(m); i = w = 0.0
    f = lambda i, w, v: ((v - m.R * i - m.K * w) / m.L, (m.K * i - m.B * w) / m.J)
    act, out = 0, []
    for d in [16000] * 250 + [-12000] * 250 + [30000] * 200:
        cmp_, neg = compare_value(act)
        for s in range(100):
            v = window_counts(cmp_)[s % 50] / 100 * m.vbus * (-1 if neg else 1); h = 1e-6
            a = f(i, w, v); b = f(i + h / 2 * a[0], w + h / 2 * a[1], v); c = f(i + h / 2 * b[0], w + h / 2 * b[1], v); e = f(i + h * c[0], w + h * c[1], v)
            i += h / 6 * (a[0] + 2 * b[0] + 2 * c[0] + e[0]); w += h / 6 * (a[1] + 2 * b[1] + 2 * c[1] + e[1])
        p.period(d, 1); act = d
        out.append((abs(p.i25 / 2**24 * I_FS - i) * 1000, abs(p.w25 / 2**24 * W_FS - w)))
    return np.array(out)


@cached
def ripple():
    """SIMULATED: current and PWM inside two PWM periods, rotor turning steadily (equations of rtl/plant.v, floating point)"""
    m, duty, load = Motor(), 0.5, 3.0
    cmp_ = compare_value(int(duty * 32767))[0]
    win = window_counts(cmp_)
    w = (duty * m.vbus - m.R * load) / m.K
    i, out = load, []
    for k in range(4000):
        v = win[k % 50] / 100 * m.vbus
        i += 1e-6 / m.L * (v - m.R * i - m.K * w)
        out.append((i, win[k % 50] / 100))
    return np.array(out[-100:])          # µs 0..99; the pulse centres are at 0, 50 and 100 µs


@cached
def emf_recomputed():
    """back-EMF speed as control.c computes it, from the recorded duty and current of the cut-encoder run"""
    L = npz("direct_enc_freeze"); v = L["duty"] / 100 * 24.0
    f, out = None, []
    for k in range(len(v)):
        e = (v[max(0, k - 2)] - 1.0 * L["i"][k]) / 0.05
        f = e if f is None else f + 0.03 * (e - f)
        out.append(f)
    return np.array(out)


@cached
def encoder_speed():
    """speed seen by the controller: difference of the recorded encoder counts, lightly smoothed"""
    pos = np.unwrap(npz("direct_enc_freeze")["pos"].astype(float), period=65536)
    raw = np.diff(pos, prepend=pos[0]) * (2 * math.pi / 4096) / 1e-4
    f, out = raw[1], []
    for x in raw:
        f += 0.25 * (x - f); out.append(f)
    return np.array(out)


@cached
def before_fix():
    import figures
    L = figures.before_fix()
    return {k: L[k] for k in ("i", "w")}


@cached
def logic_edges(name, ch):
    d = npz(name)["d"]; b = (d >> ch & 1).astype(np.int8); e = np.diff(b)
    return np.where(e == 1)[0] + 1, np.where(e == -1)[0] + 1


def extract(name):
    d = B / name
    if not (d / "done").exists():
        d.mkdir(parents=True, exist_ok=True)
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(root / f"video/material/{name}.mp4"), "-q:v", "2", str(d / "%04d.jpg")], check=True)
        (d / "done").write_text("")


_frames = {}


def clip_frame(name, seconds):
    n = len(list((B / name).glob("*.jpg"))) if (name, "n") not in _cache else _cache[name, "n"]
    _cache[name, "n"] = n
    k = max(1, min(n, int(seconds * 30) + 1))
    if (name, k) not in _frames:
        if len(_frames) > 4: _frames.clear()
        _frames[name, k] = skia.Image.open(str(B / name / f"{k:04d}.jpg"))
    return _frames[name, k]


def image(cv, im, x, y, w, h, a=1.0):
    cv.drawImageRect(im, skia.Rect.MakeXYWH(x, y, w, h), skia.SamplingOptions(skia.CubicResampler.Mitchell()), paint(0xFFFFFFFF, a))


# ====================================================================== the two boards in 3D (geometry of connect/)
def iso(r, u, d, yaw, pit):
    cy, sy, cp, sp = math.cos(yaw), math.sin(yaw), math.cos(pit), math.sin(pit)
    x, z = cy * r + sy * d, -sy * r + cy * d
    return x, cp * u + sp * z, -sp * u + cp * z


def boards_boxes(pos, extra):
    T = simulate.build(pos["place"], pos["edge"], pos["k0"], pos["shift"])
    g = pos["gap"] + extra
    out = []
    for n, r0, r1, u0, u1, d0, d1 in boards.basys_parts(pos["edge"]):
        c = (48, 48, 52) if n.startswith("port") else (31, 80, 160) if n.startswith("Basys") else (170, 170, 180)
        out.append(((r0, r1, u0, u1, d0, d1), c))
    for n, r0, r1, u0, u1, d0, d1 in simulate.tiva_boxes(T, g):
        if n == "Tiva board": c = (178, 38, 43)
        elif n.startswith("pin"): c = (225, 200, 120)
        else: c = (70, 70, 76) if "USB" not in n else (190, 190, 200)
        out.append(((r0, r1, u0, u1, d0, d1), c))
    # the header strips on the pin side of the Tiva board
    for h in simulate.PLACE[pos["place"]][0]:
        x = boards.HEAD_X[h]; (a, b), (c_, e) = T(x - .5, -9.5), T(x + .5, .5)
        out.append(((min(a, c_), max(a, c_), min(b, e), max(b, e), -g, -g + 2.5), (30, 30, 34)))
    return out


def draw_boards(cv, pos, extra, cx, cy, scale, a=1.0, yaw=0.95, pit=0.55):
    faces = []
    for (r0, r1, u0, u1, d0, d1), col in boards_boxes(pos, extra):
        lim = ((r0, r1), (u0, u1), (d0, d1))
        for ax in range(3):
            for side in (0, 1):
                nrm = [0, 0, 0]; nrm[ax] = 1 if side else -1
                nx, ny, nz = iso(*nrm, yaw, pit)
                if nz >= 0: continue                          # faces away from the viewer
                b, e = (ax + 1) % 3, (ax + 2) % 3
                nb = max(1, int(math.ceil((lim[b][1] - lim[b][0]) / 3.0))); ne = max(1, int(math.ceil((lim[e][1] - lim[e][0]) / 3.0)))
                shade = .55 + .3 * max(0, -nz) + .2 * max(0, ny)
                c = skia.ColorSetRGB(*[min(255, int(v * shade)) for v in col])
                for i in range(nb):
                    for j in range(ne):
                        pts = []
                        for di, dj in ((0, 0), (1, 0), (1, 1), (0, 1)):
                            v = [0, 0, 0]; v[ax] = lim[ax][side]
                            v[b] = lim[b][0] + (lim[b][1] - lim[b][0]) * (i + di) / nb
                            v[e] = lim[e][0] + (lim[e][1] - lim[e][0]) * (j + dj) / ne
                            pts.append(iso(*v, yaw, pit))
                        faces.append((sum(p[2] for p in pts) / 4, pts, c))
    faces.sort(key=lambda f: -f[0])
    # centre of the drawing: the port region
    ox, oy, _ = iso(-18, 8, 6, yaw, pit)
    for _, pts, c in faces:
        q = [(cx + (p[0] - ox) * scale, cy - (p[1] - oy) * scale) for p in pts]
        poly(cv, q, c, a, fill=True)
        poly(cv, q, c, a, .8, close=True)


# ====================================================================== scenes: f(canvas, t, chapter)
def s_01(cv, t, c):
    n_boards, n_nomotor, n_fpga, n_mcu = c.cue(0, "two small boards"), c.cue(1, "there is no motor"), c.cue(1, "The FPGA calculates"), c.cue(1, "The microcontroller believes")
    l2 = c.L[2]
    with layer(1 - ease(t, c.L[1] - .5)) as on:
        if on:
            text(cv, "A test bench", 90, 210, 80, T1, ease(t, c.L[0]), True)
            text(cv, "for motor controllers", 90, 310, 80, T1, ease(t, c.L[0] + .3), True)
            text(cv, "Hardware-in-the-loop on two boards", 90, 390, 40, T2, ease(t, c.L[0] + .8))
            a = ease(t, n_boards)
            if a > 0:
                u = ease(t, n_boards + .4, 5.0)
                cv.save(); cv.clipRect(skia.Rect.MakeLTRB(890, 100, W, H))
                draw_boards(cv, positions()[0], 45 * (1 - u), 1420, 600, 7.5, a)
                cv.restore()
            b = ease(t, c.cue(0, "a Basys 3"))
            line(cv, 90, 800, 90, 900, S1, b, 10); text(cv, "Basys 3", 120, 835, 42, T1, b, True); text(cv, "board with an FPGA (Artix-7), blue", 120, 890, 32, T2, b)
            b = ease(t, c.cue(0, "a Tiva C"))
            line(cv, 90, 930, 90, 1030, CRIT, b, 10, (22, 12)); text(cv, "Tiva C LaunchPad", 120, 965, 42, T1, b, True); text(cv, "board with a microcontroller, red", 120, 1020, 32, T2, b)
    with layer(span(t, c.L[1] - .4, l2)) as on:
        if on:
            u = ease(t, n_fpga, 2.0)
            mx, my = 400, 480
            with layer(1 - u):
                dot(cv, mx, my, 170, CARD); dot(cv, mx, my, 170, T1, 1, 6)
                text(cv, "M", mx, my + 40, 120, T1, 1, True, "c")
                for dx in (-190, 170): rrect(cv, mx + dx, my - 25, 22, 50, T2)
                k = ease(t, n_nomotor, .5)
                line(cv, mx - 150, my - 150, mx - 150 + 300 * k, my - 150 + 300 * k, CRIT, ease(t, n_nomotor, .2), 18)
                text(cv, "There is no motor", mx, 760, 46, T1, ease(t, n_nomotor), True, "c")
            if 0 < u < 1:
                rnd = np.random.default_rng(3)
                for k in range(130):
                    ang, rad = rnd.uniform(0, 6.283), 170 * math.sqrt(rnd.uniform())
                    x0, y0 = mx + rad * math.cos(ang), my + rad * math.sin(ang)
                    x1, y1 = rnd.uniform(230, 880), rnd.uniform(330, 640)
                    dot(cv, x0 + (x1 - x0) * u, y0 + (y1 - y0) * u, 6, S1, math.sin(math.pi * u))
            a = ease(t, n_fpga + .6)
            card(cv, 110, 210, 900, 600, S1, a, 4)
            text(cv, "FPGA on the Basys 3", 150, 280, 40, T1, a, True)
            for k, e in enumerate(("i  +=  dt/L · (V − R·i − K·ω)", "ω  +=  dt/J · (K·i − load − B·ω) ∓ friction", "θ  +=  dt · ω")):
                text(cv, e, 150, 400 + k * 100, 36, T1, ease(t, n_fpga + 1.2 + k * .5), mono=False)
            text(cv, "1,000,000 motor steps per second", 150, 750, 40, S1, ease(t, c.cue(1, "one million")), True)
            b = ease(t, n_mcu)
            card(cv, 1300, 340, 510, 340, S2, b, 4, (24, 14))
            text(cv, "Tiva C", 1555, 430, 48, T1, b, True, "c")
            text(cv, "microcontroller", 1555, 490, 34, T2, b, align="c")
            text(cv, "controls what it takes", 1555, 580, 34, T1, b, align="c")
            text(cv, "for a real machine", 1555, 630, 34, T1, b, align="c")
            arrow(cv, 1290, 440, 1025, 440, S2, b); arrow(cv, 1025, 580, 1290, 580, S1, b)
            text(cv, "commands", 1155, 420, 30, T2, b, align="c"); text(cv, "sensors", 1155, 625, 30, T2, b, align="c")
    with layer(ease(t, l2 - .2)) as on:
        if on:
            a = ease(t, l2)
            text(cv, "Code written by an AI: Claude", 960, 290, 68, T1, a, True, "c")
            text(cv, "A vibe-coding project for Ömer Faruk Akbay", 960, 380, 42, T2, ease(t, c.cue(2, "in a vibe")), align="c")
            for k, (h, sub, at) in enumerate((("1  Who does what", "the parts and their jobs", "which part"), ("2  How it works", "motor, sensors, control, faults", "how it works"), ("3  What was measured", "results and limits", "what was really"))):
                b = ease(t, c.cue(2, at)); x = 110 + k * 580
                card(cv, x, 520, 540, 250, (S1, S2, S3)[k], b, 4)
                text(cv, h, x + 270, 630, 40, T1, b, True, "c"); text(cv, sub, x + 270, 700, 30, T2, b, align="c")


def s_02(cv, t, c):
    l1, l2 = c.L[1], c.L[2]
    with layer(1 - ease(t, l1 - .5)) as on:
        if on:
            a = ease(t, c.L[0])
            text(cv, "With a real motor", 90, 180, 48, T1, a, True)
            for k, (n, x) in enumerate((("controller", 90), ("power stage", 450), ("motor", 810))):
                card(cv, x, 240, 280, 130, T2, a); text(cv, n, x + 140, 318, 36, T1, a, align="c")
                if k: arrow(cv, x - 75, 305, x - 8, 305, T2, a)
            poly(cv, [(950, 372), (950, 440), (230, 440)], T2, a, 4); arrow(cv, 230, 440, 230, 378, T2, a)
            text(cv, "measured current", 590, 485, 30, T2, a, align="c")
            b = ease(t, c.cue(0, "a wrong sign"))
            dot(cv, 230, 440, 34, CARD, b); dot(cv, 230, 440, 34, WARN, b, 5); text(cv, "−", 230, 456, 48, WARN, b, True, "c")
            text(cv, "wrong sign: − instead of +", 90, 560, 34, WARN, b, True)
            text(cv, "or a missing check", 90, 610, 34, T2, ease(t, c.cue(0, "or a missing")))
            d = wrong_sign(); x = ms(d)
            ax = Axes(1220, 260, 620, 540, 0, 4, 0, 26)
            g = ease(t, c.cue(0, "With a real"))
            ax.frame(cv, "Motor current (A)", (0, 8, 16, 24), (0, 1, 2, 3, 4), g)
            ax.line(cv, x, np.abs(d), S2, 4 * ease(t, c.cue(0, "the current rises"), 2.2), 6, head=True)
            text(cv, "SIMULATED example: rotor held,", 1150, 910, 30, T2, g)
            text(cv, "wrong sign, no protection", 1150, 955, 30, T2, g)
            b = ease(t, c.cue(0, "until something"))
            mark(cv, "warn", 140, 760, 38, b); text(cv, "until something burns", 210, 778, 48, T1, b, True)
    with layer(span(t, l1 - .4, l2)) as on:
        if on:
            text(cv, "Failures you want to test on purpose", 90, 200, 46, T1, ease(t, l1), True)
            for k, (s, at) in enumerate((("broken encoder cable", "a broken encoder"), ("jammed rotor", "a jammed rotor"), ("dead current sensor", "a dead current"))):
                a = ease(t, c.cue(1, at)); y = 270 + k * 190
                card(cv, 90, y, 760, 150, T2, a); mark(cv, "bad", 160, y + 75, 26, a); text(cv, s, 220, y + 90, 42, T1, a)
            a = ease(t, c.cue(1, "On real hardware"))
            text(cv, "On real hardware, every test is", 1000, 320, 40, T2, a)
            for k, (s, at) in enumerate((("expensive", "expensive"), ("dangerous", "dangerous"), ("never exactly the same twice", "and it never"))):
                b = ease(t, c.cue(1, at)); mark(cv, "warn", 1030, 430 + k * 110, 24, b); text(cv, s, 1085, 446 + k * 110, 46, T1, b, True)
    with layer(ease(t, l2 - .3)) as on:
        if on:
            text(cv, "Hardware-in-the-loop (HIL) testing", 960, 190, 54, T1, ease(t, l2), True, "c")
            text(cv, "used in the car and aerospace industries", 960, 250, 34, T2, ease(t, l2 + .3), align="c")
            a = ease(t, c.cue(2, "The controller is real"))
            card(cv, 150, 420, 560, 300, S2, a, 5)
            text(cv, "Controller", 430, 540, 56, T1, a, True, "c"); text(cv, "REAL", 430, 630, 48, S2, a, True, "c")
            b = ease(t, c.cue(2, "The machine around"))
            card(cv, 1210, 420, 560, 300, S1, b, 5, (24, 14))
            text(cv, "Machine around it", 1490, 540, 48, T1, b, True, "c"); text(cv, "SIMULATED", 1490, 630, 48, S1, b, True, "c")
            arrow(cv, 720, 500, 1195, 500, S2, b); arrow(cv, 1200, 640, 725, 640, S1, b)
            text(cv, "commands", 960, 470, 34, T1, b, align="c"); text(cv, "sensor signals", 960, 700, 34, T1, b, align="c")
            if b > 0:
                u = (t * .8) % 1
                dot(cv, 720 + 475 * u, 500, 13, S2, b); dot(cv, 1200 - 475 * u, 640, 13, S1, b)
            text(cv, "So fast that the controller cannot tell the difference.", 960, 870, 42, T1, ease(t, c.cue(2, "so fast")), align="c")


def s_03(cv, t, c):
    a = ease(t, c.L[0])
    card(cv, 70, 160, 420, 810, S2, a, 5); text(cv, "Tiva C", 280, 215, 48, T1, a, True, "c"); text(cv, "microcontroller", 280, 265, 32, T2, a, align="c")
    text(cv, "= controller", 280, 950, 36, T1, a, True, "c")
    card(cv, 1430, 160, 420, 810, S1, a, 5); text(cv, "Basys 3", 1640, 215, 48, T1, a, True, "c"); text(cv, "FPGA", 1640, 265, 32, T2, a, align="c")
    text(cv, "= motor + sensors", 1640, 950, 36, T1, a, True, "c")
    rows = [  # y, name, tiva pin, basys pin, to the right?, cue, colour, dash, meaning
        (320, "PWM, 20 kHz", "PB6", "JC8 (M19)", True, (0, "a P.W.M."), S2, None, "sets the voltage"),
        (410, "Direction", "PB7", "JC9 (P17)", True, (0, "a direction"), S2, None, ""),
        (500, "Bridge enable", "PC7", "JC2 (M18)", True, (0, "and an enable"), S2, None, "power stage on / off"),
        (590, "SAMPLE", "PA4", "JC7 (L17)", True, (0, "switches the power"), T2, (6, 10), "“measure now”"),
        (700, "Encoder A", "PC5", "JC4 (P18)", False, (1, "Two encoder"), S1, (20, 10), "rotation"),
        (780, "Encoder B", "PC6", "JC3 (N17)", False, (1, "report the rotation"), S1, (20, 10), ""),
        (870, "Serial, 10 Mbaud", "PD6", "JC1 (K17)", False, (1, "A serial line"), S3, (30, 8, 6, 8), "current + supply voltage"),
    ]
    for y, name, tp, bp, right, (k, at), col, dash, mean in rows:
        b = ease(t, c.cue(k, at))
        x0, x1 = (500, 1420) if right else (1420, 500)
        arrow(cv, x0, y, x1, y, col, b, 5, dash)
        label = name + (f"  ·  {mean}" if mean else "")
        text(cv, label, 960, y - 16, 32, T1, b, align="c")
        text(cv, tp, 465, y + 10, 32, T1, b, align="r", mono=True)
        text(cv, bp, 1450, y + 10, 32, T1, b, mono=True)
    lt = c.L[2]
    if t > lt:
        a = ease(t, lt)
        u = ((t - lt) / 2.4) % 1
        x, y = (500 + 920 * (u * 2), 410) if u < .5 else (1420 - 920 * (u * 2 - 1), 780)
        dot(cv, x, y, 17, T1, a)
    a = ease(t, c.cue(2, "One round"))
    text(cv, "one round = 100 µs  →  10,000 per second", 960, 135, 40, T1, a, True, "c")
    b = ease(t, c.cue(2, "A computer"))
    card(cv, 660, 930, 600, 120, T2, b, 3, (10, 10)); text(cv, "PC: only for the tests", 960, 1005, 36, T1, b, align="c")
    g = ease(t, c.cue(2, "In normal operation"))
    if g > 0:
        for s in (1, -1): line(cv, 1300, 990 - 40 * s, 1380, 990 + 40 * s, CRIT, g, 10)
        text(cv, "boards run alone", 1400, 1003, 36, T1, g)


# ---- chapter 4 -------------------------------------------------------------
VERDICT = {"works": ("ok", "work", 14), "tight": ("warn", "press a button", 74), "too few signals": ("few", "too few signals", 300), "dangerous": ("bad", "are dangerous", 188)}


@cached
def by_verdict(v):
    l = [p for p in positions() if p["verdict"] == v]
    rnd = np.random.default_rng(2); idx = rnd.permutation(len(l))
    return [l[i] for i in idx]


def front_view(cv, pos, x0, y0, w, h, a=1.0, upto=99, s=17.0):
    """looking at the Pmod ports from outside: sockets, the Tiva's outline and its pins"""
    P = boards.P
    card(cv, x0, y0, w, h, LINE, a, 2)
    cx, cy = x0 + w / 2 + 7 * P * s, y0 + h / 2 + 30
    X = lambda r: cx + r * s
    Y = lambda u: cy - u * s
    cv.save(); cv.clipRect(skia.Rect.MakeXYWH(x0 + 3, y0 + 3, w - 6, h - 6))
    T = simulate.build(pos["place"], pos["edge"], pos["k0"], pos["shift"])
    tx0, tx1, ty0, ty1 = boards.T_BOARD
    pts = [T(tx0, ty0), T(tx1, ty1)]
    rx, ry = sorted(p[0] for p in pts), sorted(p[1] for p in pts)
    rr = skia.Rect.MakeLTRB(X(rx[0]), Y(ry[1]), X(rx[1]), Y(ry[0]))
    cv.drawRect(rr, paint(0xFFB2262B, .25 * a)); cv.drawRect(rr, paint(CRIT, .7 * a, 3, (16, 10)))
    for name, off in zip(boards.EDGE[pos["edge"]], (0, 9)):
        cv.drawRect(skia.Rect.MakeLTRB(X(-(off + 5) * P - 1.52), Y(3.81), X(-off * P + 1.52), Y(-1.27)), paint(0xFF2E2E36, a))
        cv.drawRect(skia.Rect.MakeLTRB(X(-(off + 5) * P - 1.52), Y(3.81), X(-off * P + 1.52), Y(-1.27)), paint(T2, a, 3))
        for k in range(6):
            for row in (0, 1):
                xx, yy = X(-(off + k) * P), Y(row * P)
                cv.drawRect(skia.Rect.MakeXYWH(xx - 9, yy - 9, 18, 18), paint(0xFF000000, a))
    for hd in simulate.PLACE[pos["place"]][0]:
        for i in range(10):
            r, u = T(boards.HEAD_X[hd], -i); dot(cv, X(r), Y(u), 7, 0xFFE1C878, a)
    for n, q in enumerate(pos["contacts"][:upto]):
        k = boards.EDGE[pos["edge"]].index(q["port"]) * 9 + ((q["pin"] - 1) % 6)
        row = 1 if q["pin"] <= 6 else 0
        mark(cv, ("ok", "warn", "bad")[q["level"]], X(-k * P), Y(row * P), 16, a)
    cv.restore()
    for name, off in zip(boards.EDGE[pos["edge"]], (0, 9)):
        text(cv, name, X(-(off + 2.5) * P), Y(-1.27) + 52, 36, T1, a, True, "c")


def s_04(cv, t, c):
    l1, l2, l3 = c.L[1], c.L[2], c.L[3]
    P0 = positions()[0]
    five = next(p for p in by_verdict("dangerous") if p["edge"] == "right" and any(q["tiva"] == "5V" and q["kind"] == "IO" for q in p["contacts"]))
    with layer(1 - ease(t, l1 - .5)) as on:
        if on:
            t5 = c.cue(0, "and some would"); tm = c.cue(0, "You can,")
            with layer(1 - ease(t, tm - .2)) as on1:
                if on1:
                    cv.save(); cv.clipRect(skia.Rect.MakeLTRB(860, 100, W, H))
                    draw_boards(cv, P0, 22 * (1 - .6 * ease(t, c.cue(0, "So can you"), 2.0)), 1400, 620, 8.0, ease(t, c.L[0]))
                    cv.restore()
                    text(cv, "Tiva C: pins (red board)", 90, 250, 40, T1, ease(t, c.L[0]), True)
                    text(cv, "Basys 3: sockets (blue board)", 90, 340, 40, T1, ease(t, c.cue(0, "The Basys")), True)
                    text(cv, "same spacing: 2.54 mm", 90, 430, 40, T2, ease(t, c.cue(0, "with the same")))
                    text(cv, "Simply plug them together?", 90, 560, 46, WARN, ease(t, c.cue(0, "So can you")), True)
            with layer(ease(t, tm - .2)) as on2:
                if on2:
                    wrong = by_verdict("dangerous") + by_verdict("too few signals")
                    wrong = [p for p in wrong if p["edge"] == "right"]
                    pos = five if t >= t5 else wrong[int((t - tm) * 2.5) % len(wrong)]
                    front_view(cv, pos, 60, 140, 1160, 900)
                    text(cv, "Most positions", 1280, 260, 46, T1, 1, True); text(cv, "are wrong.", 1280, 320, 46, T1, 1, True)
                    a = ease(t, t5)
                    mark(cv, "bad", 1310, 450, 30, a); text(cv, "one Tiva pin", 1360, 440, 40, T1, a, True); text(cv, "carries 5 V", 1360, 492, 40, T1, a, True)
                    text(cv, "The FPGA pins take", 1280, 590, 34, T2, a); text(cv, "only 3.3 V.", 1280, 636, 34, T2, a)
                    mark(cv, "ok", 1300, 820, 18, 1); text(cv, "signal", 1340, 832, 32, T1)
                    mark(cv, "warn", 1300, 885, 18, 1); text(cv, "needs care", 1340, 897, 32, T1)
                    mark(cv, "bad", 1300, 950, 18, 1); text(cv, "forbidden", 1340, 962, 32, T1)
    with layer(span(t, l1 - .4, l2)) as on:
        if on:
            a = ease(t, l1)
            text(cv, "576 positions, all simulated first", 960, 160, 52, T1, a, True, "c")
            text(cv, "2 header pairs × 2 rotations × 2 board edges × 24 sideways × 3 height shifts", 960, 225, 34, T2, ease(t, l1 + .8), align="c")
            tp, tc = c.cue(1, "a program pushed"), c.cue(1, "and then checked")
            u = ease(t, tp, max(1.0, tc - tp - .6))
            card(cv, 60, 260, 900, 700, LINE, a, 2)
            cv.save(); cv.clipRect(skia.Rect.MakeXYWH(63, 263, 894, 694))
            draw_boards(cv, P0, 30 * (1 - u), 560, 660, 6.8, a)
            cv.restore()
            text(cv, "1  push until something touches", 90, 1020, 38, T1, ease(t, tp), True)
            front_view(cv, P0, 1000, 260, 860, 700, ease(t, tc - .8), upto=max(0, int((t - tc) * 5)), s=13)
            text(cv, "2  check every single contact", 1030, 1020, 38, T1, ease(t, tc), True)
    with layer(span(t, l2 - .4, l3)) as on:
        if on:
            order = [("dangerous", "One hundred"), ("too few signals", "Three hundred"), ("tight", "In seventy"), ("works", "Only fourteen")]
            times = [c.cue(2, at) for _, at in order]
            cur = sum(t >= x for x in times) - 1
            v = order[max(0, cur)][0]
            l = by_verdict(v)
            l = [p for p in l if p["edge"] == "right"] or l
            front_view(cv, l[int((t - l2) * 2.2) % len(l)], 60, 140, 1000, 900, s=14.5)
            total = 0
            for k, ((v, at), ta) in enumerate(zip(order, times)):
                m, label, n = VERDICT[v]
                a = ease(t, ta, .3); y = 170 + k * 185
                shown = int(round(n * ease(t, ta, .7)))
                total += shown
                card(cv, 1100, y, 760, 160, {"ok": GOOD, "warn": WARN, "few": T2, "bad": CRIT}[m], a, 5 if k == cur else 2)
                mark(cv, m, 1165, y + 80, 30, a)
                text(cv, str(shown), 1400, y + 108, 80, T1, a, True, "r")
                text(cv, label, 1430, y + 96, 36, T1, a)
            text(cv, f"sum: {total} of 576", 1480, 990, 40, T2, ease(t, times[0]), align="c")
    with layer(ease(t, l3 - .3)) as on:
        if on:
            a = ease(t, l3)
            text(cv, "The chosen position", 90, 165, 46, T1, a, True)
            rrect(cv, 90, 230, 640, 800, 0xFF1F4FA0, a, 8)
            text(cv, "Basys 3, from above", 130, 300, 36, T1, a, True)
            text(cv, "VGA side", 130, 370, 30, T1, a); text(cv, "switch side", 130, 990, 30, T1, a)
            for n, y in (("JB", 350), ("JC", 620)):
                rrect(cv, 640, y, 110, 220, 0xFF222226, a, 4); text(cv, n, 620, y + 125, 42, T1, a, True, "r")
            rrect(cv, 782, 250, 24, 770, 0xFFB2262B, a, 3)
            for k in range(10):
                y = 570 + k * 32
                inside = 620 <= y <= 840
                line(cv, 700, y, 782, y, GOOD if inside else WARN, a, 9, None if inside else (14, 8))
            text(cv, "Tiva, standing upright", 850, 330, 40, T1, ease(t, c.cue(3, "the Tiva stands")), True)
            text(cv, "in port JC", 850, 385, 40, T1, ease(t, c.cue(3, "in the port")), True)
            b = ease(t, c.cue(3, "in the port"))
            line(cv, 850, 620, 900, 620, GOOD, b, 9); text(cv, "6 columns inside JC", 920, 632, 32, T1, b)
            line(cv, 850, 680, 900, 680, WARN, b, 9, (14, 8)); text(cv, "2 + 2 columns stay free", 920, 692, 32, T1, b)
            text(cv, "DEBUG USB end points to the switch side", 850, 1010, 30, T2, b)
            g = ease(t, c.cue(3, "One rule"))
            card(cv, 1400, 270, 480, 280, WARN, g, 5)
            mark(cv, "warn", 1445, 325, 24, g); text(cv, "Power order", 1490, 340, 44, T1, g, True)
            text(cv, "on:  Tiva first", 1430, 420, 40, T1, g); text(cv, "off: Basys 3 first", 1430, 485, 40, T1, g)
            h = ease(t, c.cue(3, "because two"))
            text(cv, "PB3 and PE0 of the Tiva", 1400, 750, 36, T1, h); text(cv, "touch the 3.3 V supply", 1400, 800, 36, T1, h); text(cv, "of the Basys 3.", 1400, 850, 36, T1, h)


# ---- chapter 5 -------------------------------------------------------------
def equation(cv, parts, x, y, size, a, t):
    """parts: (string, highlight start or None, highlight end)"""
    for s, h0, h1 in parts:
        w = width(s, size)
        if h0 is not None:
            h = span(t, h0, h1, .25)
            if h > 0:
                rrect(cv, x - 4, y - size, w + 8, size * 1.36, 0xFF2B5C91, h * a, 8)
                line(cv, x - 2, y + size * .36, x + w + 2, y + size * .36, T1, h * a, 5)
        text(cv, s, x, y, size, T1, a)
        x += w


def circuit(cv, t, a, hv, hr, he):
    x0, x1, y0, y1 = 1230, 1800, 300, 640
    col = lambda h: T1 if h < .5 else S2
    wd = lambda h: 4 + 5 * h
    poly(cv, [(x0, 420), (x0, y0), (1330, y0)], T2, a)
    poly(cv, [(1490, y0), (1560, y0)], T2, a)
    poly(cv, [(1720, y0), (x1, y0), (x1, 420)], T2, a)
    poly(cv, [(x1, 520), (x1, y1), (x0, y1), (x0, 520)], T2, a)
    dot(cv, x0, 470, 50, col(hv), a, wd(hv)); text(cv, "V", x0 - 70, 485, 44, col(hv), a, True, "r")
    text(cv, "+", x0, 463, 34, col(hv), a, align="c"); text(cv, "−", x0, 505, 34, col(hv), a, align="c")
    cv.drawRect(skia.Rect.MakeXYWH(1330, y0 - 28, 160, 56), paint(col(hr), a, wd(hr))); text(cv, "R", 1410, y0 - 48, 44, col(hr), a, True, "c")
    pts = [(1560 + k * 2, y0 - 34 * abs(math.sin(k / 80 * 4 * math.pi))) for k in range(81)]
    poly(cv, pts, T1, a, 4); text(cv, "L", 1640, y0 - 58, 44, T1, a, True, "c")
    dot(cv, x1, 470, 50, col(he), a, wd(he)); text(cv, "M", x1, 486, 44, col(he), a, True, "c")
    text(cv, "K·ω", x1 - 70, 485, 44, col(he), a, True, "r")
    arrow(cv, 1380, y1, 1530, y1, S1, a, 5); text(cv, "current i", 1450, y1 + 55, 36, T1, a, align="c")


def s_05(cv, t, c):
    l1, l2, l3 = c.L[1], c.L[2], c.L[3]
    with layer(1 - ease(t, l2 - .5)) as on:
        if on:
            a = ease(t, c.cue(0, "The first one"))
            hv, hr, he, hi = c.cue(0, "the applied voltage"), c.cue(0, "minus the loss"), c.cue(0, "minus the voltage"), c.cue(0, "The first one")
            text(cv, "DC motor: three short equations", 90, 170, 46, T1, ease(t, c.L[0]), True)
            text(cv, "1  current", 90, 280, 34, T2, a)
            equation(cv, [("i", hi, hv), ("  +=  dt/L · ( ", None, 0), ("V", hv, hr), ("  −  ", None, 0), ("R·i", hr, he), ("  −  ", None, 0), ("K·ω", he, c.E[0]), (" )", None, 0)], 90, 360, 42, a, t)
            b = ease(t, c.cue(1, "The second one"))
            tq, tl, tf = c.cue(1, "the torque"), c.cue(1, "minus the load"), c.cue(1, "and the friction")
            text(cv, "2  speed", 90, 500, 34, T2, b)
            equation(cv, [("ω", c.cue(1, "how the speed"), tq), ("  +=  dt/J · ( ", None, 0), ("K·i", tq, tl), ("  −  ", None, 0), ("T_load", tl, tf), ("  −  ", None, 0), ("B·ω", tf, c.cue(1, "The third")), (" )  ∓  ", None, 0), ("friction", tf, c.cue(1, "The third"))], 90, 580, 42, b, t)
            g = ease(t, c.cue(1, "The third"))
            text(cv, "3  angle", 90, 720, 34, T2, g)
            equation(cv, [("θ", c.cue(1, "and gives"), l2), ("  +=  dt · ", None, 0), ("ω", c.cue(1, "adds up"), c.cue(1, "and gives"))], 90, 800, 42, g, t)
            circuit(cv, t, ease(t, c.cue(0, "The first one")), span(t, hv, hr, .25), span(t, hr, he, .25), span(t, he, c.E[0], .25))
            x = 1180
            for k, (s, at) in enumerate((("V: applied voltage", hv), ("R·i: loss in the winding", hr), ("K·ω: voltage made by turning", he), ("K·i: torque of the current", tq), ("T_load: load   B·ω: friction", tl))):
                text(cv, s, x, 780 + k * 58, 34, T1, ease(t, at))
    with layer(span(t, l2 - .4, l3)) as on:
        if on:
            a = ease(t, l2)
            text(cv, "One motor step every microsecond", 960, 165, 50, T1, a, True, "c")
            names = ["kv·V", "kr·i", "ke·ω", "kt·i", "kt·load", "kb·ω", "kt·fric.", "kth·ω"]
            slots = [1, 2, 3, 7, 8, 9, 10, 17]
            te, tone, t21 = c.cue(2, "Eight multiplications"), c.cue(2, "All of them"), c.cue(2, "That takes")
            text(cv, "8 multiplications", 90, 260, 40, T1, ease(t, te), True)
            now = 21 * ease(t, tone, max(1.0, t21 - tone + 1.5))
            for k, (n, s) in enumerate(zip(names, slots)):
                b = ease(t, te + k * .15); x = 90 + k * 222
                busy = s <= now < s + (4 if k < 7 else 4)
                card(cv, x, 290, 205, 140, S1 if busy else LINE, b, 8 if busy else 3)
                text(cv, n, x + 102, 355, 36, T1, b, True, "c"); text(cv, f"cycle {s}", x + 102, 405, 30, T2, b, align="c")
            b = ease(t, tone)
            card(cv, 610, 500, 700, 160, S2, b, 6)
            text(cv, "one multiplier (DSP48E1)", 960, 570, 42, T1, b, True, "c")
            text(cv, "used one after the other", 960, 625, 32, T2, b, align="c")
            if tone < t and now < 20.9:
                k = max(i for i, s in enumerate(slots) if s <= max(1, now))
                arrow(cv, 90 + k * 222 + 102, 438, 960, 492, S1, b, 4)
            x0, w = 90, 1740; cy = w / 100
            text(cv, "100 clock cycles at 100 MHz = 1 µs", x0, 745, 34, T1, b)
            rrect(cv, x0, 770, w, 110, CARD, b, 8)
            cv.drawRect(skia.Rect.MakeXYWH(x0, 770, cy * now, 110), paint(S1, .35 * b))
            for s in slots:
                if s <= now: rrect(cv, x0 + s * cy + 1, 782, cy - 3, 86, S1, b, 2)
            for v in (0, 21, 50, 100):
                line(cv, x0 + v * cy, 880, x0 + v * cy, 900, T2, b, 3)
                text(cv, str(v), x0 + v * cy, 940, 32, T2, b, align="c")
            g = ease(t, t21)
            line(cv, x0 + 21 * cy, 760, x0 + 21 * cy, 890, T1, g, 6)
            text(cv, "done after 21 cycles", x0 + 21 * cy + 30, 838, 44, T1, g, True)
            text(cv, "schedule from rtl/plant.v", 1830, 1030, 30, T2, b, align="r")
    with layer(ease(t, l3 - .3)) as on:
        if on:
            e = model_error(); x = ms(e[:, 0]); u = 70 * ease(t, l3, 4.0)
            text(cv, "Fixed-point motor against double-precision RK4", 960, 165, 48, T1, ease(t, l3), True, "c")
            text(cv, "SIMULATED comparison (sim/check_model.py), friction off", 960, 225, 34, T2, ease(t, l3), align="c")
            a1 = Axes(150, 330, 1150, 250, 0, 70, 0, 14); a1.frame(cv, "difference in current (mA)", (0, 5, 10), (), ease(t, l3))
            a1.line(cv, x, e[:, 0], S2, u, 3)
            a2 = Axes(150, 680, 1150, 250, 0, 70, 0, .08); a2.frame(cv, "difference in speed (rad/s)", (0, .03, .06), (0, 10, 20, 30, 40, 50, 60, 70), ease(t, l3))
            a2.line(cv, x, e[:, 1], S1, u, 3)
            b = ease(t, c.cue(3, "the error stays")); g = ease(t, c.cue(3, "and below"))
            line(cv, a1.x, a1.Y(11.1), a1.x + a1.w, a1.Y(11.1), T1, b, 3, (14, 10))
            line(cv, a2.x, a2.Y(.07), a2.x + a2.w, a2.Y(.07), T1, g, 3, (14, 10))
            text(cv, f"largest: {e[:, 0].max():.2f} mA", 1360, 420, 46, T1, b, True); text(cv, "below 11.1 mA", 1360, 480, 34, T2, b)
            text(cv, f"largest: {e[:, 1].max():.3f} rad/s", 1360, 770, 46, T1, g, True); text(cv, "below 0.07 rad/s", 1360, 830, 34, T2, g)


# ---- chapter 6 -------------------------------------------------------------
def s_06(cv, t, c):
    l1, l2 = c.L[1], c.L[2]
    with layer(1 - ease(t, l1 - .5)) as on:
        if on:
            a = ease(t, c.L[0])
            text(cv, "A controller only sees sensors", 960, 200, 52, T1, a, True, "c")
            for k, (n, s, col, at) in enumerate((("true motor", "never seen", T2, c.L[0]), ("sensors", "not perfect", WARN, c.cue(0, "It only sees")), ("controller", "Tiva C", S2, c.cue(0, "It only sees")))):
                b = ease(t, at); x = 130 + k * 630
                card(cv, x, 420, 400, 240, col, b, 5, (16, 10) if k == 0 else None)
                text(cv, n, x + 200, 525, 48, T1, b, True, "c"); text(cv, s, x + 200, 600, 34, T2, b, align="c")
                if k: arrow(cv, x - 220, 540, x - 15, 540, T1, b, 6)
            text(cv, "So the FPGA imitates the sensors too.", 960, 850, 44, T1, ease(t, c.cue(0, "So the FPGA")), align="c")
    with layer(span(t, l1 - .4, l2)) as on:
        if on:
            a = ease(t, l1)
            tdir, tcount, tcur, tnoise = c.cue(1, "The order"), c.cue(1, "and four thousand"), c.cue(1, "The current sensor"), c.cue(1, "and it can add")
            with layer(1 - ease(t, tcur - .4)) as on1:
                if on1:
                    text(cv, "Encoder: two lines that switch one after the other", 90, 170, 44, T1, a, True)
                    flip = tdir + 1.0
                    ang = (t - l1) * 2.2 if t < flip else (flip - l1) * 2.2 - (t - flip) * 2.2
                    cx, cy = 360, 560
                    dot(cv, cx, cy, 240, CARD, a); dot(cv, cx, cy, 240, T2, a, 4)
                    for k in range(12):
                        p = skia.Path(); r = skia.Rect.MakeXYWH(cx - 210, cy - 210, 420, 420)
                        p.addArc(r, math.degrees(ang) + k * 30, 15)
                        cv.drawPath(p, paint(T1, a, 46))
                    dot(cv, cx, cy, 30, T2, a)
                    fwd = t < flip
                    text(cv, "forward ↻" if fwd else "backward ↺", cx, 880, 40, T1, a, True, "c")
                    text(cv, "disc drawn with 12 slots (schematic)", cx, 940, 28, T2, a, align="c")
                    for row, (name, col, off) in enumerate((("A", S1, 0.0), ("B", S2, math.pi / 2))):
                        y = 420 + row * 220
                        text(cv, name, 690, y + 20, 56, T1, a, True)
                        pts = []
                        for px in range(0, 1001, 4):
                            back = (1000 - px) / 160.0
                            past = t - back / 2.2
                            ph = (past - l1) * 2.2 if past < flip else (flip - l1) * 2.2 - (past - flip) * 2.2
                            pts.append((760 + px, y - 60 * (1 if math.sin(ph * 3 + off) > 0 else -1) + 0))
                        poly(cv, pts, col, a, 6)
                    text(cv, "forward: B switches first", 760, 300, 34, T1, ease(t, tdir) * (1 if fwd else 0))
                    text(cv, "backward: A switches first", 760, 300, 34, T1, 0 if fwd else 1)
                    text(cv, "4096 steps = one turn", 1260, 860, 52, T1, ease(t, tcount), True, "c")
            with layer(ease(t, tcur - .4)) as on2:
                if on2:
                    L = npz("speed"); i0, i1 = 1700, 1760
                    true = L["i25"][i0:i1] / 2**24 * I_FS
                    clean = np.floor(L["i25"][i0:i1] / 4096) * (32 / 2048)
                    noisy = L["iadc"][i0:i1] * (32 / 2048)
                    mid = round(float(true.mean()) * 10) / 10
                    ax = Axes(190, 300, 1380, 600, 0, 6, mid - .3, mid + .3)
                    x = np.arange(i1 - i0) * .1
                    text(cv, "Current sensor: 12 bits over ±32 A  =  steps of 0.0156 A", 90, 170, 44, T1, ease(t, tcur), True)
                    ax.frame(cv, "Current (A), 6 ms of a run on the boards (USB mode)", [mid - .2, mid, mid + .2], (0, 1, 2, 3, 4, 5, 6), ease(t, tcur))
                    u = 6 * ease(t, tcur, 2.0)
                    g = ease(t, tnoise)
                    ax.line(cv, x, true, T1, u, 3, dash=(12, 8))
                    ax.line(cv, x, clean, S1, u, 5, 1 - g, step=True)
                    ax.line(cv, x, noisy, S2, 6 * ease(t, tnoise, 1.0), 5, g, step=True)
                    key(cv, 190, 1010, T1, "motor current in the FPGA", ease(t, tcur), (12, 8))
                    key(cv, 800, 1010, S1, "12-bit steps, no noise", ease(t, tcur) * (1 - g))
                    key(cv, 800, 1010, S2, "what the ADC reported (noise on)", g)
    with layer(ease(t, l2 - .3)) as on:
        if on:
            a = ease(t, l2)
            text(cv, "Every sensor can be broken on purpose", 960, 170, 50, T1, a, True, "c")
            names = ["0  ENCODER CUT", "1  LINE A STUCK", "2  SENSOR DEAD", "3  SENSOR OFFSET", "4  ROTOR JAM", "5  SUPPLY 14 V", "6  LOAD 4 A", "7  NOISE"]
            tm = c.cue(2, "or with a mouse")
            for k, n in enumerate(names):
                b = ease(t, l2 + .2 + k * .12); x = 130 + (k % 4) * 420; y = 320 + (k // 4) * 220
                hit = k == 0 and t > tm + .7
                card(cv, x, y, 390, 170, CRIT if hit else (T2 if k < 4 else LINE), b, 7 if hit else 3)
                text(cv, n, x + 195, y + 75, 34, T1, b, True, "c", True)
                text(cv, "BROKEN" if hit else f"switch SW{k}", x + 195, y + 135, 30, T1 if hit else T2, b, hit, "c")
            text(cv, "first row: sensor faults  ·  second row: motor, supply, load, noise", 960, 830, 32, T2, a, align="c")
            text(cv, "switch on the Basys 3, or a mouse click on the monitor", 960, 920, 40, T1, ease(t, c.cue(2, "with a switch")), align="c")
            u = ease(t, tm, .7)
            if u > 0:
                mx, my = 900 + (430 - 900) * u, 760 + (440 - 760) * u
                poly(cv, [(mx, my), (mx, my + 60), (mx + 16, my + 46), (mx + 28, my + 70), (mx + 42, my + 62), (mx + 30, my + 40), (mx + 48, my + 38)], T1, u, fill=True)


# ---- chapter 7 -------------------------------------------------------------
def nested(cv, t, c, a, hi):
    boxes = [(90, 240, 1260, 700, "Position loop · 1 kHz", S3, (16, 10)), (250, 390, 940, 480, "Speed loop · 1 kHz", S1, (32, 10)), (410, 540, 620, 260, "Current loop · 10 kHz", S2, None)]
    for k, (x, y, w, h, n, col, dash) in enumerate(boxes):
        card(cv, x, y, w, h, col, a, 9 if hi == k else 3, dash)
        text(cv, n, x + 30, y + 55, 38, T1, a, True)


def s_07(cv, t, c):
    l1, l2, l3 = c.L[1], c.L[2], c.L[3]
    with layer(1 - ease(t, l3 - .5)) as on:
        if on:
            a = ease(t, c.L[0])
            text(cv, "firmware/control.c: plain C, no operating system, no vendor libraries", 90, 165, 38, T1, a, True)
            t_out, t_mid, t_in = c.cue(1, "The outer"), c.cue(1, "The middle"), c.cue(1, "The inner")
            hi = -1 if t < t_out or t > l2 else 0 if t < t_mid else 1 if t < t_in else 2
            nested(cv, t, c, ease(t, c.cue(0, "It consists")), hi)
            b = ease(t, c.cue(1, "and asks for a speed"))
            text(cv, "asks for a speed ↓", 680, 355, 34, T1, b)
            g = ease(t, c.cue(1, "and asks for a current"))
            text(cv, "asks for a current ↓", 710, 505, 34, T1, g)
            h = ease(t, c.cue(1, "and sets the voltage"))
            text(cv, "sets the voltage (PWM)", 720, 700, 34, T1, h, align="c")
            for k, (s1, s2, at) in enumerate((("looks at the", "position", t_out), ("looks at the", "speed", t_mid), ("looks at the", "current", t_in))):
                e = ease(t, at) * (1 - ease(t, l2 - .4))
                y = 330 + k * 220
                text(cv, s1, 1430, y, 34, T2, e); text(cv, s2, 1430, y + 55, 48, T1, e, True)
            e = ease(t, l2)
            if e > 0:
                th = c.cue(2, "The other two")
                text(cv, "1 ms of control", 1420, 300, 36, T1, e, True)
                for k, (name, n, col, at) in enumerate((("current: 10 steps", 10, S2, c.cue(2, "so the inner")), ("speed: 1 step", 1, S1, th), ("position: 1 step", 1, S3, th))):
                    b = ease(t, at); y = 400 + k * 190
                    text(cv, name, 1420, y, 34, T1, b)
                    for i in range(n):
                        rrect(cv, 1420 + i * 440 / n + 2, y + 25, 440 / n - 8, 60, col, b, 4)
                text(cv, "10,000 / s", 1420, 960, 40, T1, ease(t, c.cue(2, "ten thousand")), True)
                text(cv, "1,000 / s", 1700, 960, 40, T1, ease(t, th), True)
            text(cv, "Current changes fastest.", 90, 1010, 40, T1, ease(t, l2), True)
    with layer(ease(t, l3 - .3)) as on:
        if on:
            a = ease(t, l3)
            r = ripple(); n = len(r)
            x = np.arange(101); i = np.append(r[:, 0], r[0, 0]); p = np.append(r[:, 1], r[0, 1])
            text(cv, "When to measure the current", 90, 165, 48, T1, a, True)
            text(cv, "SIMULATED, two PWM periods (50 µs each), 50 % duty", 90, 225, 34, T2, a)
            a1 = Axes(200, 300, 1400, 140, 0, 100, -.15, 1.15); a1.frame(cv, "PWM signal", (0, 1), (), a)
            a1.line(cv, x, p, S1, 100, 5, a, step=True)
            lo, hi = i.min(), i.max()
            a2 = Axes(200, 550, 1400, 370, 0, 100, lo - .1, hi + .1)
            tu = c.cue(3, "The current goes")
            a2.frame(cv, "motor current (A)", (round(lo + .02, 1), round(hi - .02, 1)), (0, 25, 50, 75, 100), a, "µs")
            a2.line(cv, x, i, S2, 100 * ease(t, tu, 2.5), 6)
            te = c.cue(3, "Exactly in the middle")
            b = ease(t, te)
            avg = r[:, 0].mean()
            line(cv, a2.x, a2.Y(avg), a2.x + a2.w, a2.Y(avg), T1, b, 3, (16, 10))
            text(cv, "average", 1630, a2.Y(avg) + 10, 34, T1, b)
            line(cv, a2.X(50), a1.y - 10, a2.X(50), a2.y + a2.h, T1, b, 4, (6, 8))
            dot(cv, a2.X(50), a2.Y(i[50]), 18, T1, b, 6)
            text(cv, "middle of the pulse", a2.X(50) + 18, 500, 32, T1, b)
            g = ease(t, c.cue(3, "and that is when"))
            text(cv, "SAMPLE: measure here", a2.X(50), 1010, 44, T1, g, True, "c")
            m = js("results/logic.json")["steady"]["sample_after_pulse_centre_us"]
            text(cv, f"measured: {m[1]:.2f} µs after it", 1840, 1048, 30, T2, g, align="r")


# ---- chapter 8 -------------------------------------------------------------
@cached
def period_info():
    """one control period of the analyzer recording, times in µs from the SAMPLE edge"""
    rise = logic_edges("logic_steady", 2)[0]
    s0 = int(rise[2])
    def pulse(ch):
        r, f = logic_edges("logic_steady", ch)
        a = int(r[r >= s0 - 24][0]); return (a - s0) / 24, (int(f[f > a][0]) - s0) / 24
    return s0, pulse(2), pulse(3), pulse(5)


def trace(cv, ax, ch, y, h, col, a=1.0, w=3):
    s0 = period_info()[0]
    d = npz("logic_steady")["d"]
    i0 = max(0, int(s0 + ax.x0 * 24)); i1 = min(len(d), int(s0 + ax.x1 * 24) + 1)
    b = (d[i0:i1] >> ch & 1).astype(int)
    idx = np.concatenate(([0], np.where(np.diff(b) != 0)[0] + 1, [len(b) - 1]))
    pts = []
    for n, k in enumerate(idx):
        x = ax.X((i0 + k - s0) / 24)
        if n: pts.append((x, y - h * b[idx[n - 1]]))
        pts.append((x, y - h * b[k]))
    poly(cv, pts, col, a, w)


def s_08(cv, t, c):
    l1, l2, l3 = c.L[1], c.L[2], c.L[3]
    s0, smp, irq, stp = period_info()
    with layer(1 - ease(t, l3 - .5)) as on:
        if on:
            a = ease(t, c.L[0])
            tz = c.cue(0, "We look at")
            u = ease(t, tz, 2.0)
            x0 = -180 + (180 - 6) * u; x1 = 330 + (100 - 330) * u
            text(cv, "Logic analyzer recording, watching the pins from outside (24 MHz)", 90, 165, 40, T1, a, True)
            ax = Axes(330, 0, 1500, 0, x0, x1, 0, 1)
            names = [(0, "PWM", T2), (2, "SAMPLE", S1), (3, "interrupt", S3), (5, "control step", S2)]
            ys = [330, 470, 610, 750]
            ts, tc_, tfin = c.cue(1, "raises the sample"), c.L[2], c.cue(2, "After about nineteen")
            hi = [None, span(t, ts, c.cue(1, "The FPGA measures")), span(t, tfin, c.cue(2, "and the new")), span(t, tc_, tfin)]
            for (ch, n, col), y, h in zip(names, ys, hi):
                if h: rrect(cv, 60, y - 100, 1800, 125, 0xFF263B52, h, 10)
                text(cv, n, 90, y - 20, 36, T1, a, bool(h and h > .5))
                trace(cv, ax, ch, y, 70, col, a, 3 + (2 if h and h > .5 else 0))
            if u > .98:
                for v in (0, 20, 40, 60, 80, 100):
                    line(cv, ax.X(v), 780, ax.X(v), 800, T2, a, 3); text(cv, f"{v} µs", ax.X(v), 840, 30, T2, a, align="c")
            g = ease(t, c.cue(1, "They arrive")) * (1 - ease(t, tc_ - .4))
            if g > 0:
                poly(cv, [(ax.X(0), 862), (ax.X(0), 880), (ax.X(6.2), 880), (ax.X(6.2), 862)], T1, g, 4)
                text(cv, "answer: 6 bytes in 6.2 µs (timing from the Verilog; that line was not recorded)", ax.X(0), 925, 30, T1, g)
                xx = ax.X(0)
                for k, (s, wd) in enumerate((("A | n", 160), ("current", 190), ("current", 190), ("supply", 180), ("supply", 180), ("CRC-8", 180))):
                    b = ease(t, c.cue(1, "and sends six") + k * .2) * g
                    card(cv, xx, 955, wd - 10, 80, WARN if k == 5 else LINE, b, 6 if k == 5 else 3)
                    text(cv, s, xx + (wd - 10) / 2, 1008, 32, T1, b, k == 5, "c"); xx += wd
                text(cv, "← checksum", xx + 20, 1008, 32, T1, ease(t, c.cue(1, "protected")) * g)
            e = ease(t, tc_)
            text(cv, f"control step: {stp[1] - stp[0]:.1f} µs here, longest {js('results/logic.json')['steady']['control_step_us'][2]:.1f} µs in this 0.5 s recording", 90, 905, 40, T1, e, True)
            text(cv, f"({js('results/logic.json')['encoder_cut']['control_step_us'][2]:.1f} µs in the recording with the cut encoder)", 1830, 1045, 30, T2, e, align="r")
            f = ease(t, tfin)
            if f > 0:
                line(cv, ax.X(irq[1]), 240, ax.X(irq[1]), 790, T1, f, 4, (10, 8))
                text(cv, f"finished at {irq[1]:.1f} µs: new duty is set", ax.X(irq[1]) + 14, 225, 34, T1, f)
            r = ease(t, c.cue(2, "The remaining"))
            if r > 0:
                xa, xb = ax.X(irq[1]) + 6, ax.X(100)
                cv.drawRect(skia.Rect.MakeLTRB(xa, 640, xb, 680), paint(GOOD, .25 * r))
                for k in range(int((xb - xa) / 30)): line(cv, xa + k * 30, 680, xa + k * 30 + 24, 640, GOOD, r, 3)
                text(cv, "about 80 µs of reserve", 90, 970, 44, T1, r, True)
    with layer(ease(t, l3 - .3)) as on:
        if on:
            a = ease(t, l3)
            m = js("results/logic.json")["steady"]
            lo, mean, hi = m["control_period_us"]
            text(cv, "The rhythm, measured from outside", 960, 200, 52, T1, a, True, "c")
            text(cv, f"{m['activity']['SAMPLE']:,} control periods in {m['seconds']} s", 960, 265, 36, T2, a, align="c")
            ax = Axes(260, 0, 1400, 0, 99.4, 100.6, 0, 1)
            line(cv, ax.X(99.4), 650, ax.X(100.6), 650, T2, a, 4)
            for v in (99.5, 99.75, 100, 100.25, 100.5):
                line(cv, ax.X(v), 640, ax.X(v), 670, T2, a, 4); text(cv, f"{v:.2f} µs", ax.X(v), 720, 32, T2, a, align="c")
            b = ease(t, c.cue(3, "one hundred point"))
            dot(cv, ax.X(mean), 610, 20, T1, b)
            line(cv, ax.X(mean), 510, ax.X(mean), 590, T1, b, 4)
            text(cv, f"average {mean:.2f} µs", ax.X(mean), 480, 56, T1, b, True, "c")
            g = ease(t, c.cue(3, "and never"))
            rrect(cv, ax.X(lo), 625, ax.X(hi) - ax.X(lo), 50, S1, .45 * g, 4)
            for v, s in ((lo, f"shortest {lo:.2f}"), (hi, f"longest {hi:.2f}")):
                line(cv, ax.X(v), 590, ax.X(v), 800, S1, g, 6); text(cv, s + " µs", ax.X(v), 850, 40, T1, g, True, "c")
            text(cv, "never more than a quarter of a microsecond from the average (0.26 µs)", 960, 960, 36, T2, g, align="c")


# ---- chapter 9 -------------------------------------------------------------
def s_09(cv, t, c):
    l1, l2, l3 = c.L[1], c.L[2], c.L[3]
    with layer(1 - ease(t, l1 - .5)) as on:
        if on:
            a = ease(t, c.L[0])
            text(cv, "Two opinions about the speed", 960, 185, 52, T1, ease(t, c.cue(0, "The controller compares")), True, "c")
            b = ease(t, c.cue(0, "One comes")); g = ease(t, c.cue(0, "The other one"))
            card(cv, 110, 300, 760, 300, S1, b, 5)
            text(cv, "from the encoder", 490, 390, 48, T1, b, True, "c")
            text(cv, "counted steps per time", 490, 480, 36, T2, b, align="c")
            card(cv, 1050, 300, 760, 300, S3, g, 5, (24, 14))
            text(cv, "from voltage and current", 1430, 390, 48, T1, g, True, "c")
            text(cv, "ω = (V − R·i) / K", 1430, 490, 56, T1, g, align="c")
            text(cv, "(voltage made by the turning motor)", 1430, 560, 30, T2, g, align="c")
            arrow(cv, 490, 610, 850, 790, S1, g, 5); arrow(cv, 1430, 610, 1070, 790, S3, g, 5)
            card(cv, 700, 800, 520, 160, T1, g, 4); text(cv, "do they agree?", 960, 898, 48, T1, g, True, "c")
    with layer(span(t, l1 - .4, l2)) as on:
        if on:
            a = ease(t, l1)
            card(cv, 560, 140, 800, 170, T1, a, 4)
            text(cv, "the two speeds disagree for too long", 960, 205, 36, T1, a, True, "c")
            text(cv, "more than 40 rad/s + 8 per ampere, 8 ms net", 960, 265, 30, T2, a, align="c")
            b = ease(t, c.cue(1, "a sensor must"))
            arrow(cv, 960, 318, 960, 390, T1, b)
            card(cv, 660, 400, 600, 140, T2, b, 4); text(cv, "does the encoder stand still?", 960, 485, 34, T1, b, align="c")
            g = ease(t, c.cue(1, "If the encoder"))
            arrow(cv, 660, 470, 420, 640, T1, g); text(cv, "yes", 480, 540, 36, T1, g, True, "r")
            card(cv, 170, 650, 500, 140, S1, g, 5); text(cv, "ENCODER fault", 420, 735, 44, T1, g, True, "c")
            h = ease(t, c.cue(1, "Otherwise"))
            arrow(cv, 1260, 470, 1500, 640, T1, h); text(cv, "no", 1440, 540, 36, T1, h, True)
            card(cv, 1250, 650, 500, 140, S3, h, 5, (24, 14)); text(cv, "SENSOR fault", 1500, 735, 44, T1, h, True, "c")
            k = ease(t, c.cue(1, "Then the power"))
            arrow(cv, 420, 800, 760, 890, T1, k); arrow(cv, 1500, 800, 1160, 890, T1, k)
            card(cv, 660, 900, 600, 140, CRIT, k, 6); mark(cv, "bad", 720, 970, 24, k); text(cv, "power stage OFF", 1000, 985, 44, T1, k, True, "c")
    with layer(span(t, l2 - .4, l3)) as on:
        if on:
            a = ease(t, l2)
            L = npz("direct_enc_freeze"); x = ms(L["w"])
            off = np.where(L["enable"] == 0)[0][0] * .1
            text(cv, "Encoder cable cut, run on the boards in real time", 90, 165, 44, T1, a, True)
            ax = Axes(190, 270, 1600, 560, 65, 110, -50, 450)
            ax.frame(cv, "speed (rad/s)", (0, 100, 200, 300, 400), (70, 80, 90, 100, 110), a)
            tcut, tfast, trec = c.cue(2, "Here the encoder"), c.cue(2, "so the real motor"), c.cue(2, "After nine")
            upto = 65 + 15 * ease(t, l2, max(.5, tcut - l2)) + (off - 80) * ease(t, c.cue(2, "The controller still"), max(1, trec - c.cue(2, "The controller still"))) + (110 - off) * ease(t, trec + .5, 1.5)
            ax.line(cv, x, L["w"], S1, upto, 6)
            ax.line(cv, x, encoder_speed(), S2, upto, 5, dash=(18, 10))
            ax.line(cv, x, emf_recomputed(), S3, min(upto, off), 4, dash=(4, 9))
            line(cv, ax.X(80), ax.y, ax.X(80), ax.y + ax.h, T1, ease(t, tcut), 3, (12, 8))
            text(cv, "cable cut", ax.X(80) - 14, ax.y + 40, 34, T1, ease(t, tcut), align="r")
            r = ease(t, trec)
            line(cv, ax.X(off), ax.y, ax.X(off), ax.y + ax.h, CRIT, r, 5)
            text(cv, "bridge off", ax.X(off) + 14, ax.y + 40, 34, T1, r, True)
            if r > 0:
                poly(cv, [(ax.X(80), ax.Y(-10)), (ax.X(80), ax.Y(-28)), (ax.X(off), ax.Y(-28)), (ax.X(off), ax.Y(-10))], T1, r, 4)
                text(cv, f"{off - 80:.1f} ms", ax.X((80 + off) / 2), ax.Y(8), 48, T1, r, True, "c")
            key(cv, 190, 940, S1, "true motor speed (in the FPGA)", a)
            key(cv, 1000, 940, S2, "what the encoder says", a, (18, 10))
            key(cv, 190, 1005, S3, "from voltage and current (recomputed from the recording)", a, (4, 9))
    with layer(ease(t, l3 - .3)) as on:
        if on:
            a = ease(t, l3)
            z = npz("logic_fault"); d = z["d"]; tt = np.arange(len(d)) / 24.0
            flt = np.argmax(d >> 6 & 1); smp = (d >> 2 & 1).astype(int)
            first = [k for k in np.where(np.diff(smp) == 1)[0] + 1 if k < flt][-1]
            off = tt[np.where(np.diff((d >> 4 & 1).astype(int)) == -1)[0][0] + 1] - tt[first]
            tt = tt - tt[first]
            text(cv, "The last moment, logic analyzer (same kind of fault)", 90, 165, 44, T1, a, True)
            ax = Axes(360, 0, 1500, 0, -150, 90, 0, 1)
            sel = np.where((tt >= -150) & (tt <= 90))[0]
            for r, (ch, n, col) in enumerate(((0, "PWM", S1), (2, "SAMPLE", S1), (3, "interrupt", S3), (5, "control step", S3), (4, "bridge enable", S2), (6, "fault flag", S2))):
                y = 300 + r * 108
                text(cv, n, 90, y - 12, 36, T1, a)
                b = (d[sel] >> ch & 1).astype(int)
                idx = np.concatenate(([0], np.where(np.diff(b) != 0)[0] + 1, [len(b) - 1]))
                pts = []
                for q, k in enumerate(idx):
                    px = ax.X(tt[sel[k]])
                    if q: pts.append((px, y - 60 * b[idx[q - 1]]))
                    pts.append((px, y - 60 * b[k]))
                poly(cv, pts, col, a, 4)
            g = ease(t, c.cue(3, "eighteen"))
            for v in (0, off): line(cv, ax.X(v), 220, ax.X(v), 870, T1, g, 4, (12, 8))
            poly(cv, [(ax.X(0), 890), (ax.X(0), 915), (ax.X(off), 915), (ax.X(off), 890)], T1, g, 5)
            text(cv, f"{off:.0f} µs", ax.X(off) + 30, 925, 60, T1, g, True)
            text(cv, "from the decisive measurement to “power stage off”", ax.X(0), 995, 36, T1, g, align="c")
            text(cv, "no further PWM pulse follows", 1850, 1055, 32, T2, ease(t, c.cue(3, "the power stage is off")), align="r")


# ---- chapter 10 ------------------------------------------------------------
def scope_time(t, c):
    """clip time in seconds; the clip either stands still or plays at its own speed (20x slower than the motor)"""
    l0, l1, l2 = c.L
    load, cut, jam = c.cue(1, "First a load"), c.cue(1, "then the encoder"), c.cue(1, "and finally")
    off_say = c.cue(2, "before it switches")
    if t < load: return 3.6, True
    if t < cut: return min(1.8 + (t - load), 4.0), t - load > 2.2
    if t < jam: return min(4.9 + (t - cut), 6.4), t - cut > 1.5
    if t < l2: return min(7.8 + (t - jam), 9.0), t - jam > 1.2
    start = off_say + .3 - (13.35 - 9.0)
    if t < start: return 9.0, True
    u = 9.0 + (t - start)
    return min(u, 14.4), u > 14.4


def tag(cv, n, x, y, a):
    dot(cv, x, y, 26, T1, a); text(cv, str(n), x, y + 11, 32, 0xFF000000, a, True, "c")


def s_10(cv, t, c):
    K = 1.75
    u, paused = scope_time(t, c)
    image(cv, clip_frame("scope", u), 10, 15, 800 * K, 600 * K, ease(t, .2))
    R = lambda x, y, w, h, a: rrect(cv, 10 + x * K, 15 + y * K, w * K, h * K, T1, a, 10, 5, (18, 10))
    x = 1440
    a = ease(t, c.L[0])
    text(cv, "Drawn by the FPGA", x, 150, 38, T1, a, True)
    text(cv, "800 × 600, 72 per second", x, 205, 30, T2, a)
    card(cv, x - 5, 240, 465, 250, WARN, a, 4)
    text(cv, "SLOWED DOWN 20×", x + 15, 300, 38, T1, a, True)
    for k, s in enumerate(("computed from the", "Verilog with recorded", "hardware data")):
        text(cv, s, x + 15, 355 + k * 44, 30, T1, a)
    text(cv, "❚❚ paused" if paused else "▶ playing", x, 545, 34, T2, a)
    marks = [(c.cue(1, "The upper"), (46, 62, 566, 212), "speed (upper)", (600, 70)),
             (c.cue(1, "the lower"), (46, 318, 566, 204), "current (lower)", (600, 326)),
             (c.cue(1, "On the right"), (646, 62, 134, 130), "rotor", (640, 62)),
             (c.cue(1, "the numbers"), (622, 204, 170, 178), "numbers", (782, 234)),
             (c.cue(1, "and what the"), (622, 396, 170, 111), "controller report", (782, 420))]
    end = c.cue(1, "First a load")
    for n, (at, box, label, pt) in enumerate(marks, 1):
        g = span(t, at, end)
        R(*box, g); tag(cv, n, 10 + pt[0] * K, 15 + pt[1] * K, g)
        tag(cv, n, x + 26, 610 + (n - 1) * 74, g); text(cv, label, x + 68, 622 + (n - 1) * 74, 34, T1, g)
    steps = [(end, "load: 4 A"), (c.cue(1, "then the encoder"), "encoder cable cut"), (c.cue(1, "and finally"), "rotor jammed")]
    for k, (at, s) in enumerate(steps):
        g = ease(t, at) * (1 - ease(t, c.L[2] - .4))
        cur = k == sum(t >= q for q, _ in steps) - 1
        card(cv, x, 590 + k * 110, 440, 85, T1 if cur else LINE, g, 6 if cur else 2)
        text(cv, f"{k + 1}  {s}", x + 22, 645 + k * 110, 34, T1, g, cur)
    g = ease(t, c.L[2])
    text(cv, "Jammed rotor:", x, 625, 42, T1, g, True)
    text(cv, "high current is also", x, 690, 32, T1, ease(t, c.cue(2, "because a high")))
    text(cv, "normal at start-up", x, 735, 32, T1, ease(t, c.cue(2, "because a high")))
    h = ease(t, c.cue(2, "So the controller"))
    text(cv, "waits 250 ms at the", x, 820, 32, T1, h); text(cv, "current limit (10 A)", x, 865, 32, T1, h)
    text(cv, "then switches off", x, 910, 32, T1, ease(t, c.cue(2, "before it switches")))
    text(cv, "measured: 257.7 ms", x, 990, 36, T1, ease(t, c.cue(2, "before it switches")), True)


# ---- chapter 11 ------------------------------------------------------------
def s_11(cv, t, c):
    l1, l2 = c.L[1], c.L[2]
    with layer(1 - ease(t, l2 - .4)) as on:
        if on:
            u = max(0, t - c.L[0]) + 2.0
            image(cv, clip_frame("dashboard", u), 160, 85, 1600, 950, ease(t, .5))
            text(cv, "Recording of the dashboard, USB mode: motor time runs 20 to 40 times slower than real time", 960, 1068, 30, T1, ease(t, c.L[0]), align="c")
            a = ease(t, c.L[0] + .2) * (1 - ease(t, c.cue(0, "The boards exchange") - .4))
            card(cv, 460, 780, 1000, 110, T1, a, 3); text(cv, "How do you know the FPGA is right?", 960, 850, 42, T1, a, True, "c")
            b = ease(t, c.cue(0, "the motor waits")) * (1 - ease(t, l1 - .4))
            card(cv, 360, 780, 1200, 190, S1, b, 4)
            text(cv, "board ⇄ PC ⇄ board: the motor waits for each answer", 960, 850, 38, T1, b, True, "c")
            text(cv, "slower, but nothing depends on timing", 960, 925, 34, T2, ease(t, c.cue(0, "This is slower")) * b, align="c")
            g = ease(t, l1)
            card(cv, 300, 700, 1320, 320, T1, g, 4)
            text(cv, "boards compared with the same test on a computer", 960, 770, 38, T1, g, True, "c")
            h = ease(t, c.cue(1, "In twenty"))
            n = int(22600 * ease(t, c.cue(1, "In twenty"), 2.0))
            k = ease(t, c.cue(1, "not a single"))
            text(cv, f"{n:,}", 650, 900, 90, T1, h, True, "c"); text(cv, "control periods (13 scenarios)", 650, 975, 32, T2, h, align="c")
            text(cv, "0", 1300, 900, 90, T1, k, True, "c"); text(cv, "bits different", 1300, 975, 32, T2, k, align="c")
    with layer(ease(t, l2 - .3)) as on:
        if on:
            a = ease(t, l2)
            D = npz("direct_speed"); x = ms(D["w"])
            tt = c.cue(2, "Even so"); tx = c.cue(2, "except with")
            text(cv, "Real time: the boards have their own clocks", 90, 165, 46, T1, a, True)
            with layer(1 - ease(t, tt - .4)) as on1:
                if on1:
                    ax = Axes(190, 280, 1600, 600, 0, 200, -10, 230)
                    ax.frame(cv, "speed (rad/s), step to 200 rad/s then a 4 A load", (0, 50, 100, 150, 200), (0, 50, 100, 150, 200), a)
                    u = 200 * ease(t, l2, 4.0)
                    ax.line(cv, x, D["w"], S1, u, 8)
                    ax.line(cv, x, D["sim_w"], T1, u, 3, dash=(10, 10))
                    key(cv, 800, 720, S1, "measured on the boards", a)
                    key(cv, 800, 790, T1, "simulated", a, (10, 10))
            with layer(ease(t, tt - .4)) as on2:
                if on2:
                    S = js("results/direct.json")["scenarios"]
                    text(cv, "Largest speed difference to the simulation, per test (rad/s)", 90, 245, 36, T1, ease(t, tt))
                    sc = 90.0; x0 = 800
                    for k, s in enumerate(S):
                        y = 320 + k * 76; b = ease(t, tt + k * .1)
                        odd = s["key"] == "adc_zero"
                        h = ease(t, tx) if odd else 0
                        text(cv, s["title"].replace("Fault: ", ""), x0 - 30, y + 12, 30, T1, b, h > .5, "r")
                        w = s["dw"] * sc * ease(t, tt + k * .1, .8)
                        rrect(cv, x0, y - 24, max(3, w), 48, S2 if odd else S1, b, 4)
                        if odd:
                            for q in range(int(w / 28)): line(cv, x0 + q * 28, y + 24, x0 + q * 28 + 24, y - 24, 0xFF000000, b, 6)
                        text(cv, f"{s['dw']:.1f}", x0 + max(w, 2 * sc) + 18, y + 12, 32, T1, b)
                    line(cv, x0 + 2 * sc, 280, x0 + 2 * sc, 980, T1, ease(t, tt + .8), 4, (14, 8))
                    text(cv, "2 rad/s", x0 + 2 * sc + 14, 1010, 34, T1, ease(t, tt + .8))
                    text(cv, "dead current sensor:", 1340, 940, 36, T1, ease(t, tx), True)
                    text(cv, "the loop oscillates", 1340, 990, 36, T1, ease(t, c.cue(2, "where the loop")))


# ---- chapter 12 ------------------------------------------------------------
def s_12(cv, t, c):
    l1, l2 = c.L[1], c.L[2]
    with layer(1 - ease(t, l1 - .5)) as on:
        if on:
            a = ease(t, c.L[0])
            text(cv, "A test bench is only useful", 960, 300, 62, T1, a, True, "c")
            text(cv, "if it finds mistakes.", 960, 385, 62, T1, a, True, "c")
            g = ease(t, c.cue(0, "This one found"))
            for k, s in enumerate(("dead current sensor not noticed", "broken encoder got the wrong name", "speed overshoot of 9 %")):
                b = ease(t, c.cue(0, "This one found") + k * .35)
                card(cv, 460, 500 + k * 150, 1000, 120, WARN, b, 4); mark(cv, "warn", 530, 560 + k * 150, 24, b)
                text(cv, s, 590, 573 + k * 150, 40, T1, b)
            text(cv, "found in its own controller (see README)", 960, 1010, 34, T2, g, align="c")
    with layer(span(t, l1 - .4, l2)) as on:
        if on:
            a = ease(t, l1)
            text(cv, "Mistake 1: a dead current sensor was not noticed", 90, 165, 46, T1, a, True)
            B0, A0 = before_fix(), npz("adc_zero")
            tsw, tres = c.cue(1, "and the current swung"), c.cue(1, "The warning counter")
            for k, (L, ttl, sub, at) in enumerate(((B0, "First version", "SIMULATED", l1), (A0, "Final version", "measured on the boards (USB)", tsw + 2.0))):
                ax = Axes(190 + k * 900, 340, 720, 440, 60, 120, -32, 25); g = ease(t, at)
                ax.frame(cv, "", (-28, -14, 0, 10, 20), (60, 80, 100, 120), g)
                text(cv, ttl, ax.x, 250, 40, T1, g, True); text(cv, sub + ": current in A", ax.x, 300, 30, T2, g)
                line(cv, ax.X(80), ax.y, ax.X(80), ax.y + ax.h, T1, g, 3, (12, 8))
                text(cv, "sensor dies", ax.X(80) - 10, ax.y + ax.h - 16, 28, T1, g, align="r")
                upto = 60 + 20 * ease(t, at, 1.0) + 40 * ease(t, tsw if k == 0 else at + .6, 2.0)
                ax.line(cv, ms(L["i"]), L["i"], S2, upto, 4)
            h = ease(t, tres + 1.6)
            text(cv, "switched off after 11.3 ms", 1450, 870, 36, T1, h, True, "c")
            text(cv, f"swings from {B0['i'].max():+.0f} A to {B0['i'].min():+.0f} A", 550, 870, 36, T1, ease(t, tsw + 2), True, "c")
            e = ease(t, tres)
            card(cv, 90, 910, 1740, 140, T2, e, 3)
            text(cv, "before:  c->t_emf = 0;", 130, 970, 34, T1, e, mono=True)
            text(cv, "one good sample reset the counter", 130, 1025, 30, T2, e)
            f = ease(t, tres + 1.2)
            text(cv, "after:   c->t_emf--;", 990, 970, 34, T1, f, mono=True)
            text(cv, "one step back; the limit grows with current", 990, 1025, 30, T2, f)
    with layer(ease(t, l2 - .3)) as on:
        if on:
            a = ease(t, l2)
            text(cv, "Mistake 2: detected, but with the wrong name", 90, 165, 46, T1, a, True)
            text(cv, "schematic", 1830, 165, 32, T2, a, align="r")
            tr, tnow = c.cue(2, "The reason"), c.cue(2, "Now it measures")
            x0, x1 = 160, 1700
            X = lambda v: x0 + v / 16 * (x1 - x0)
            for row, (y, ttl, at) in enumerate(((330, "before: “did the encoder move?” asked at fixed 5 ms marks", tr), (680, "now: time since the last real movement", tnow))):
                g = ease(t, at)
                text(cv, ttl, x0, y - 60, 36, T1, g, True)
                line(cv, X(0), y + 60, X(16), y + 60, T2, g, 4)
                for k in range(17):
                    if k / 1 <= 6.0: line(cv, X(k * 1.0), y + 20, X(k * 1.0), y + 58, S1, g, 6)
                line(cv, X(6.3), y - 20, X(6.3), y + 100, CRIT, g, 6, (14, 8))
                text(cv, "encoder breaks", X(6.3) + 14, y + 5, 32, T1, g)
                text(cv, "moving", X(2.5), y + 115, 32, T2, g, align="c")
                text(cv, "no movement any more", X(11.5), y + 115, 32, T2, g, align="c")
            g = ease(t, tr + .8)
            for v in (5, 10, 15):
                line(cv, X(v), 340, X(v), 405, T1, g, 6); text(cv, f"mark {v} ms", X(v), 480, 30, T1, g, align="c")
            h = ease(t, tr + 2.2)
            text(cv, "at the 10 ms mark: it moved since 5 ms → reported as a SENSOR fault (12 to 16 % of moments, simulated)", 960, 540, 30, T1, h, align="c")
            k = ease(t, tnow + .8)
            if k > 0:
                last, lim = 6.0, 11.0
                arrow(cv, X(last), 815, X(lim), 815, T1, k, 6); line(cv, X(last), 790, X(last), 840, T1, k, 6)
                text(cv, "5 ms without movement → standing still → ENCODER", X(last), 875, 34, T1, k)
            f = ease(t, c.cue(2, "and three hundred"))
            card(cv, 260, 920, 1400, 130, GOOD, f, 5); mark(cv, "ok", 330, 985, 28, f)
            text(cv, "300 of 300 moments named correctly (simulation)", 1000, 1000, 40, T1, f, True, "c")


# ---- chapter 13 / 14 -------------------------------------------------------
def s_13(cv, t, c):
    D, S = js("results/direct.json"), js("results/summary.json")["scenarios"]
    e = D["endurance"]
    a = ease(t, c.L[0]); b = ease(t, c.L[1])
    card(cv, 60, 130, 880, 920, GOOD, a, 4); mark(cv, "ok", 120, 195, 28, a); text(cv, "Results, on the real boards", 170, 210, 46, T1, a, True)
    card(cv, 980, 130, 880, 920, WARN, b, 4, (24, 12)); mark(cv, "warn", 1040, 195, 28, b); text(cv, "Limits", 1090, 210, 46, T1, b, True)
    n9, n13 = sum(s["passed"] for s in D["scenarios"]), sum(s["passed"] for s in S)
    for y, big, small, at in ((340, f"{n9} of {len(D['scenarios'])}", "real-time scenarios passed", c.cue(0, "all nine")),
                              (520, f"{n13} of {len(S)}", "exact-mode scenarios passed, 0 bits differ", c.cue(0, "and all thirteen")),
                              (720, f"{e['periods']:,}", f"control periods in {e['seconds']:.0f} s of endurance run", c.cue(0, "In a two"))):
        g = ease(t, at); text(cv, big, 110, y, 84, T1, g, True); text(cv, small, 110, y + 60, 34, T2, g)
    g = ease(t, c.cue(0, "without one"))
    text(cv, f"{e['bad']} damaged messages", 110, 900, 44, T1, g, True); text(cv, f"{e['encoder_counts_lost']} encoder counts lost", 110, 965, 44, T1, g, True)
    rows = [(c.cue(1, "the motor is a model"), "The motor is a model with constant values", "no heating, saturation or cogging"),
            (c.cue(1, "No real motor"), "No real motor was driven", ""),
            (c.cue(1, "The direct connection"), "Direct link: tested for minutes, not days", "on one pair of boards"),
            (c.cue(1, "And a real drive"), "A real drive needs a hardware switch-off", ""),
            (c.cue(1, "because with a dead"), "Dead current sensor: 28 A flow", "before the bridge opens"),
            (c.cue(1, "And a real drive") + 1.6, "Cut encoder: speeds up before shutdown", "1430 to about 3180 rpm in one live run"),
            (c.cue(1, "high currents"), "At very low load a dead sensor", "can stay hidden")]
    y = 300
    for at, h, sub in rows:
        g = ease(t, at)
        dot(cv, 1030, y - 11, 8, WARN, g); text(cv, h, 1060, y, 30, T1, g, True)
        if sub: text(cv, sub, 1060, y + 44, 30, T2, g)
        y += 116 if sub else 74


def s_14(cv, t, c):
    a = ease(t, c.L[0])
    text(cv, "Try it yourself", 960, 200, 80, T1, a, True, "c")
    card(cv, 260, 270, 1400, 190, S1, a, 4)
    text(cv, "github.com/Omerfarukakbay/Personal_Projects", 960, 345, 46, T1, ease(t, c.cue(0, "Everything is")), True, "c")
    text(cv, "Vibe Coding / Motor Control HIL on Basys 3 and Tiva C", 960, 420, 36, T2, ease(t, c.cue(0, "Everything is") + .3), align="c")
    for k, (s, at) in enumerate((("hardware description (Verilog)", "the hardware"), ("controller in C", "the C code"), ("tests", "the tests"), ("all measurements", "all measurements"), ("3D viewer of the plug positions", "and a three"))):
        g = ease(t, c.cue(0, at)); x = 260 + (k % 2) * 720; y = 570 + (k // 2) * 85
        mark(cv, "ok", x + 20, y - 12, 18, g); text(cv, s, x + 60, y, 36, T1, g)
    h = ease(t, c.cue(0, "Most of it"))
    text(cv, "Without boards:  scripts/sim.sh   ·   host/run_tests.py --sil", 960, 850, 34, T1, h, align="c", mono=True)
    text(cv, "Thank you for watching.", 960, 935, 48, T1, ease(t, c.cue(0, "Thank you")), True, "c")
    text(cv, "Vibe-coded with Claude Code. Voice: Piper, synthetic.", 960, 1030, 32, T2, a, align="c")


SCENES = [s_01, s_02, s_03, s_04, s_05, s_06, s_07, s_08, s_09, s_10, s_11, s_12, s_13, s_14]


def draw(cv, i, t):
    c = CH[i]
    cv.clear(BG)
    FADE[:] = [1.0]
    title_end = LEAD + .25
    with layer(ease(t, title_end - .25, .4)) as on:
        if on:
            SCENES[i](cv, t, c)
            # the header stays out of the way of the two recordings
            if c.id not in ("10_monitor", "11_exact"):
                text(cv, f"{c.n} · {c.title}", 40, 62, 30, T2)
                line(cv, 40, 88, 1880, 88, LINE, 1, 2)
            elif c.id == "10_monitor":
                text(cv, f"chapter {c.n}", 1880, 62, 30, T2, align="r")
            else:
                text(cv, f"{c.n} · {c.title}", 160, 58, 30, T2)
    with layer(1 - ease(t, title_end - .25, .3)) as on:
        if on:
            a = ease(t, 0, .25)
            text(cv, f"Chapter {c.n} of {len(CH)}", 960, 470, 40, T2, a, align="c")
            text(cv, c.title, 960, 580, 72, T1, a, True, "c")
            line(cv, 960 - 200 * a, 640, 960 + 200 * a, 640, S1, a, 6)
    f = min(1.0, (c.T - t) / .25)
    if f < 1: cv.drawRect(skia.Rect.MakeWH(W, H), paint(BG, 1 - max(0.0, f)))


def surface(i, t):
    su = skia.Surface.MakeRasterN32Premul(W, H)
    draw(su.getCanvas(), i, t)
    return su


def thumbnail(path):
    su = skia.Surface.MakeRasterN32Premul(W, H); cv = su.getCanvas(); cv.clear(BG); FADE[:] = [1.0]
    cv.save(); cv.clipRect(skia.Rect.MakeLTRB(900, 0, W, H)); draw_boards(cv, positions()[0], 4, 1440, 560, 8.5); cv.restore()
    text(cv, "A motor that", 90, 280, 104, T1, 1, True); text(cv, "does not exist", 90, 410, 104, T1, 1, True)
    text(cv, "Motor controller test bench", 90, 540, 48, T1)
    text(cv, "Basys 3 FPGA + Tiva C", 90, 610, 48, T2)
    total = int(round(START[-1]))
    card(cv, 90, 760, 870, 150, S1, 1, 6)
    text(cv, f"▶ explained in {total // 60}:{total % 60:02d} minutes", 130, 855, 48, T1, 1, True)
    su.makeImageSnapshot().save(str(path))


def prepare():
    B.mkdir(parents=True, exist_ok=True)
    extract("scope"); extract("dashboard")
    before_fix()


def render(i):
    c = CH[i]; out = B / f"{c.id}.mp4"
    p = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgra", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
                          "-c:v", "libx264", "-preset", "medium", "-crf", "23", "-pix_fmt", "yuv420p", "-threads", "2", "-g", "60", str(out)], stdin=subprocess.PIPE)
    su = skia.Surface.MakeRasterN32Premul(W, H)
    for k in range(c.frames):
        draw(su.getCanvas(), i, k / FPS)
        p.stdin.write(su.makeImageSnapshot().tobytes())
    p.stdin.close()
    assert p.wait() == 0
    return c.id


def soundtrack(path):
    R = 48000
    mix = np.zeros(int(round(START[-1] * R)), np.float32)
    for i, c in enumerate(CH):
        for k, t in enumerate(c.L):
            raw = subprocess.run(["ffmpeg", "-loglevel", "error", "-i", str(here / f"audio/{c.id}_{k}.ogg"), "-f", "f32le", "-ac", "1", "-ar", str(R), "-"], capture_output=True, check=True).stdout
            a = np.frombuffer(raw, np.float32); s = int(round((START[i] + t) * R))
            assert s + len(a) <= len(mix), (c.id, k)
            assert not mix[s:s + len(a)].any(), "lines overlap"
            mix[s:s + len(a)] = a
    with wave.open(str(path), "wb") as q:
        q.setnchannels(1); q.setsampwidth(2); q.setframerate(R)
        q.writeframes((np.clip(mix, -1, 1) * 32767).astype("<i2").tobytes())


def check():
    """every half second: text outside the picture, or two texts on top of each other"""
    global BOXES
    bad = []
    su = skia.Surface.MakeRasterN32Premul(W, H)
    for i, c in enumerate(CH):
        for t in np.arange(0.1, c.T, 0.5):
            BOXES = []
            draw(su.getCanvas(), i, float(t))
            for n, (s, x0, y0, x1, y1) in enumerate(BOXES):
                if x0 < 4 or y0 < 4 or x1 > W - 4 or y1 > H - 2: bad.append((c.id, round(float(t), 1), "outside", s, round(x1), round(y1)))
                for s2, a0, b0, a1, b1 in BOXES[n + 1:]:
                    if min(x1, a1) - max(x0, a0) > 2 and min(y1, b1) - max(y0, b0) > 2: bad.append((c.id, round(float(t), 1), "overlap", s, s2))
        BOXES = None
    seen = {}
    for b in bad: seen.setdefault((b[0],) + tuple(b[2:4]) + (b[4] if b[2] == "overlap" else "",), []).append(b[1])
    for k, v in seen.items(): print(k, f"at {v[0]} .. {v[-1]} s ({len(v)} samples)")
    print(len(seen), "problems")
    return bool(seen)


def stills(d, names):
    d = pathlib.Path(d); d.mkdir(parents=True, exist_ok=True)
    for i, c in enumerate(CH):
        if names and c.id[:2] not in names: continue
        times = []
        for k in range(len(c.L)):
            times += [c.L[k] + (c.E[k] - c.L[k]) * f for f in ((.35, .92) if len(c.L) > 1 else (.2, .55, .95))]
        for n, t in enumerate(times):
            surface(i, t).makeImageSnapshot().resize(960, 540, skia.SamplingOptions(skia.CubicResampler.Mitchell())).save(str(d / f"{c.id[:2]}_{n}.png"))


def main():
    prepare()
    if "--check" in sys.argv: sys.exit(check())
    if "--stills" in sys.argv:
        k = sys.argv.index("--stills"); stills(sys.argv[k + 1], sys.argv[k + 2:]); return
    print(f"length {START[-1]:.1f} s")
    for c, s in zip(CH, START): print(f"  {int(s) // 60}:{int(s) % 60:02d}  {c.title}")
    soundtrack(B / "audio.wav")
    with ProcessPoolExecutor(4) as ex:
        for n in ex.map(render, sorted(range(len(CH)), key=lambda i: -CH[i].frames)): print("rendered", n, flush=True)
    (B / "list.txt").write_text("".join(f"file '{c.id}.mp4'\n" for c in CH))
    out = root / "video/motor_hil_explained.mp4"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", str(B / "list.txt"), "-i", str(B / "audio.wav"),
                    "-map", "0:v", "-map", "1:a", "-c:v", "copy", "-c:a", "aac", "-b:a", "96k", "-ac", "2", "-movflags", "+faststart", str(out)], check=True)
    thumbnail(root / "docs/images/video_explained.png")
    print(out, f"{out.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__": main()
