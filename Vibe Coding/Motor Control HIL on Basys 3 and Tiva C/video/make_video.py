"""Renders the project video: skia for the pictures, Piper for the voice, ffmpeg to join them.
Plots come from the hardware logs in results/; the dashboard part is a recording of host/live.py."""
import json, math, pathlib, subprocess, sys, wave
from concurrent.futures import ProcessPoolExecutor
import numpy as np, skia
root = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root / "host"))
from hil.params import *
B = root / "build/video"; W, H, FPS = 1920, 1080, 30
BG, CARD, LINE, T1, T2 = 0xFF111111, 0xFF1C1C1C, 0xFF333333, 0xFFEFEFEF, 0xFFA8A8A8
S1, S2, S3, GOOD, CRIT = 0xFF338CED, 0xFFE76624, 0xFF00A888, 0xFF0AAC23, 0xFFDC3C3D

SAY = [
 ("title", ["This is a hardware in the loop test bench for motor control. It runs on two boards: a Basys 3 FPGA, and a Tiva C microcontroller. The code was written by an A.I., Claude, in a vibe coding session for Omer Faruk Akbay."]),
 ("why", ["Testing a motor controller on a real motor is slow, and it can be dangerous. A wrong sign, or a broken sensor, can destroy the hardware. So here, there is no real motor. The FPGA calculates how the motor would behave."]),
 ("arch", ["The FPGA solves the motor equations in steps of one microsecond, and produces the sensor signals: current, and encoder position. The microcontroller reads them, and answers with a new PWM command. A laptop passes the messages along over USB. Every message carries a sequence number and a checksum."]),
 ("fpga", ["Inside the FPGA, all eight multiplications of the motor model share one single DSP slice. One motor step takes twenty one clock cycles, and one hundred are available. The design was built with open source tools, without Vivado."]),
 ("ctrl", ["The microcontroller runs three nested control loops, in bare metal C: position, speed, and current. One complete control step takes at most seven point four microseconds, out of a budget of one hundred."]),
 ("proof", ["Here is a speed step, followed by a sudden load. This was recorded on the two boards. The same run was also simulated on the laptop, and every logged value was compared, over twenty two thousand six hundred control periods. Not a single bit was different."]),
 ("dash", ["This is the live dashboard, running on the real boards.", "We raise the speed.", "Now a load pulls on the motor. The speed dips, and the controller brings it back.",
           "We cut the encoder cable. Voltage and speed no longer fit together, so the controller switches the motor off.", "Repair, and restart.",
           "Finally, we jam the rotor. The current rises to its limit of ten amps.", "After a quarter of a second of motor time, the stall is detected, and the motor is switched off."]),
 ("bug", ["The test bench also found a real mistake. When the current sensor died, the first version of the controller did not notice, and the current swung between plus twenty and minus twenty eight amps. The error signal kept crossing zero, and every crossing reset the fault counter. With a better counter, the motor is switched off after eleven milliseconds."]),
 ("noise", ["We also damaged the data on the cable on purpose: one hundred seventy eight corrupted bytes in one run. Checksums and retries repaired everything, and the result was still identical."]),
 ("limits", ["All thirteen test scenarios pass on the hardware. But there are limits. The motor is a model, not a real motor. And the second mode, with real wires between the boards, is written, but its signals have only been tested in simulation so far."]),
 ("end", ["The source code, the test results, and the instructions are on GitHub. Thank you for watching."]),
]

# ------------------------------------------------------------------ drawing helpers
FM = skia.FontMgr()
def face(bold): return FM.matchFamilyStyle("Ubuntu", skia.FontStyle(700 if bold else 400, 5, skia.FontStyle.kUpright_Slant))
_f = {}
def font(size, bold=False):
    if (size, bold) not in _f: _f[size, bold] = skia.Font(face(bold), size)
    return _f[size, bold]
def paint(c, a=1.0, stroke=0, dash=None):
    p = skia.Paint(AntiAlias=True, Color=c); p.setAlphaf(max(0, min(1, a)))
    if stroke: p.setStyle(skia.Paint.kStroke_Style); p.setStrokeWidth(stroke); p.setStrokeJoin(skia.Paint.kRound_Join); p.setStrokeCap(skia.Paint.kRound_Cap)
    if dash: p.setPathEffect(skia.DashPathEffect.Make(list(dash), 0))
    return p
def text(cv, s, x, y, size, c=T1, a=1.0, bold=False, align="l"):
    f = font(size, bold); w = f.measureText(s)
    cv.drawString(s, x - (w if align == "r" else w / 2 if align == "c" else 0), y, f, paint(c, a))
def ease(t, start=0.0, dur=0.6):
    u = max(0, min(1, (t - start) / dur)); return u * u * (3 - 2 * u)
def box(cv, x, y, w, h, title, sub=(), c=S1, a=1.0):
    r = skia.RRect.MakeRectXY(skia.Rect.MakeXYWH(x, y, w, h), 14, 14)
    cv.drawRRect(r, paint(CARD, a)); cv.drawRRect(r, paint(c, a, 3))
    n = len(sub); y0 = y + h / 2 - (n * 40) / 2 + 12
    text(cv, title, x + w / 2, y0, 36, T1, a, True, "c")
    for k, s in enumerate(sub): text(cv, s, x + w / 2, y0 + 44 + k * 38, 27, T2, a, False, "c")
def arrow(cv, x0, y0, x1, y1, c=T2, a=1.0):
    cv.drawLine(x0, y0, x1, y1, paint(c, a, 4)); an = math.atan2(y1 - y0, x1 - x0)
    for d in (2.6, -2.6): cv.drawLine(x1, y1, x1 + 18 * math.cos(an + d), y1 + 18 * math.sin(an + d), paint(c, a, 4))
def head(cv, s, t): text(cv, s, 110, 130, 54, T1, ease(t), True)

class Axes:
    def __init__(s, x, y, w, h, x0, x1, y0, y1): s.__dict__.update(x=x, y=y, w=w, h=h, x0=x0, x1=x1, y0=y0, y1=y1)
    def X(s, v): return s.x + (v - s.x0) / (s.x1 - s.x0) * s.w
    def Y(s, v): return s.y + s.h - (v - s.y0) / (s.y1 - s.y0) * s.h
    def frame(s, cv, title, yt, xt, a=1.0):
        for v in yt:
            cv.drawLine(s.x, s.Y(v), s.x + s.w, s.Y(v), paint(LINE, a, 1.5)); text(cv, f"{v:g}", s.x - 16, s.Y(v) + 9, 26, T2, a, align="r")
        for v in xt: text(cv, f"{v:g} ms", s.X(v), s.y + s.h + 38, 26, T2, a, align="c")
        text(cv, title, s.x, s.y - 22, 30, T1, a)
    def line(s, cv, xs, ys, c, upto, width=4, a=1.0, dash=None):
        n = int(np.searchsorted(xs, upto, "right"))
        if n < 2: return
        p = skia.Path(); p.moveTo(s.X(xs[0]), s.Y(ys[0]))
        for k in range(1, n): p.lineTo(s.X(xs[k]), s.Y(ys[k]))
        cv.drawPath(p, paint(c, a, width, dash))
        if not dash and upto < s.x1: cv.drawCircle(s.X(xs[n-1]), s.Y(ys[n-1]), 8, paint(c, a))

D = {}
def data(k):
    if k not in D:
        if k == "before":
            import figures; L = figures.before_fix(); D[k] = {f: L[f] for f in ("i", "w")}
        elif k == "summary": D[k] = json.loads((root / "results/summary.json").read_text())["scenarios"]
        else: D[k] = dict(np.load(root / f"results/{k}.npz"))
    return D[k]

# ------------------------------------------------------------------ scenes: f(canvas, seconds, length, marks)
def s_title(cv, t, T, m):
    L = data("speed"); n = len(L["w"]); ax = Axes(0, 640, W, 330, 0, n, 0, 215)
    ax.line(cv, np.arange(n), L["w"], S1, min(n, t / 6 * n), 5, .8)
    text(cv, "Motor control,", 110, 300, 104, T1, ease(t, .1), True); text(cv, "hardware in the loop", 110, 420, 104, T1, ease(t, .3), True)
    text(cv, "Basys 3 FPGA + Tiva C microcontroller", 110, 510, 44, T2, ease(t, 1.5))
    text(cv, "A vibe-coding project: Ömer Faruk Akbay with Claude", 110, 572, 36, T2, ease(t, 7))
def s_why(cv, t, T, m):
    head(cv, "Why simulate the motor?", t)
    L = [("With a real motor", CRIT, ["A wrong sign can burn the driver", "Cutting a sensor cable is risky", "No two runs are the same"], .6),
         ("With a simulated motor", GOOD, ["Every mistake is free", "Any fault at the push of a button", "The same test gives the same result"], 7.5)]
    for k, (ti, c, rows, st) in enumerate(L):
        a = ease(t, st); x = 110 + k * 870
        cv.drawRRect(skia.RRect.MakeRectXY(skia.Rect.MakeXYWH(x, 260, 830, 480), 14, 14), paint(CARD, a)); cv.drawRect(skia.Rect.MakeXYWH(x + 50, 380, 90, 6), paint(c, a))
        text(cv, ti, x + 50, 350, 46, T1, a, True)
        for j, r in enumerate(rows): text(cv, r, x + 50, 470 + j * 84, 38, T1, ease(t, st + .8 + j * 1.2))
def s_arch(cv, t, T, m):
    head(cv, "Two boards, one closed loop", t)
    box(cv, 110, 330, 520, 330, "Basys 3 (FPGA)", ["is the motor", "1 step per microsecond", "current, encoder, faults"], S1, ease(t, .3))
    box(cv, 1290, 330, 520, 330, "Tiva C (Cortex-M4F)", ["is the controller", "10,000 steps per second", "of motor time"], S2, ease(t, 6))
    a = ease(t, 12); box(cv, 790, 420, 340, 150, "Laptop", ["passes messages on"], T2, a)
    for y, x0, x1, s, st, c in ((380, 650, 1270, "SENSE: position, current, supply voltage", 7, S1), (620, 1270, 650, "STEP: PWM duty, bridge on / off", 9.5, S2)):
        b = ease(t, st); arrow(cv, x0, y, x1, y, T2, b); text(cv, s, 960, y - 34 if y < 500 else y + 54, 28, T1, b, align="c")
        if t > st + .5:
            u = ((t - st) * .55 + (0 if y < 500 else .5)) % 1; cv.drawCircle(x0 + (x1 - x0) * u, y, 13, paint(c))
    a = ease(t, 15); fx = 330; 
    for k, (s, w) in enumerate((("A5", 110), ("type", 150), ("length", 170), ("sequence no.", 260), ("data", 300), ("CRC-16", 200))):
        hot = k in (3, 5); r = skia.RRect.MakeRectXY(skia.Rect.MakeXYWH(fx, 800, w - 8, 84), 8, 8); cv.drawRRect(r, paint(S3 if hot else CARD, a)); 
        text(cv, s, fx + (w - 8) / 2, 852, 30, T1, a, hot, "c"); fx += w
    text(cv, "A repeated message gets the same answer, and the motor does not move twice.", 960, 950, 30, T2, a, align="c")
def s_fpga(cv, t, T, m):
    head(cv, "A DC motor on one DSP slice", t)
    for k, (e, d) in enumerate((("i  +=  dt/L · (V − R·i − K·ω)", "electrical: current"), ("ω  +=  dt/J · (K·i − load − B·ω) − friction", "mechanical: speed"), ("θ  +=  dt · ω", "position, drives the encoder"))):
        a = ease(t, .4 + k * .7); text(cv, e, 110, 270 + k * 92, 44, T1, a, True); text(cv, d, 1180, 270 + k * 92, 32, T2, a)
    a = ease(t, 3); x0, w = 110, 1700; cy = w / 100
    text(cv, "100 clock cycles = 1 microsecond", x0, 600, 30, T2, a)
    cv.drawRRect(skia.RRect.MakeRectXY(skia.Rect.MakeXYWH(x0, 630, w, 90), 8, 8), paint(CARD, a))
    names = [1, 2, 3, 7, 8, 9, 10, 17]; u = ease(t, 4, 3) * 21
    cv.drawRect(skia.Rect.MakeXYWH(x0, 630, cy * u, 90), paint(S1, .35 * a))
    for c in names:
        if c < u: cv.drawRect(skia.Rect.MakeXYWH(x0 + c * cy + 1, 640, cy - 2, 70), paint(S1))
    text(cv, "8 multiplications, done after 21 cycles", x0 + 21 * cy + 24, 686, 32, T1, ease(t, 7))
    for k, (v, l) in enumerate((("3 of 90", "DSP slices in the whole design"), ("139 MHz", "possible clock (100 needed)"), ("Yosys + nextpnr", "open-source build, no Vivado"))):
        a = ease(t, 9 + k * .5); text(cv, v, 110 + k * 580, 860, 58, T1, a, True); text(cv, l, 110 + k * 580, 912, 29, T2, a)
def s_ctrl(cv, t, T, m):
    head(cv, "Three nested control loops", t)
    for k, (n, s, c, st) in enumerate((("Position", ["smooth motion profile", "1 kHz"], S3, 4), ("Speed", ["with load rejection", "1 kHz"], S1, 5), ("Current", ["torque of the motor", "10 kHz"], S2, 6), ("PWM duty", ["to the FPGA"], T2, 6.8))):
        a = ease(t, st - 2.6); x = 110 + k * 445; box(cv, x, 290, 360, 210, n, s, c, a)
        if k: arrow(cv, x - 78, 395, x - 8, 395, T2, a)
    text(cv, "Second opinion: speed estimated from voltage and current", 110, 610, 34, T1, ease(t, 5), True)
    text(cv, "If it disagrees with the encoder, a sensor is broken and the motor is switched off.", 110, 660, 32, T2, ease(t, 5.4))
    a = ease(t, 7); text(cv, "Time used per control step (100 µs available)", 110, 800, 32, T2, a)
    cv.drawRRect(skia.RRect.MakeRectXY(skia.Rect.MakeXYWH(110, 830, 1700, 60), 8, 8), paint(CARD, a)); cv.drawRRect(skia.RRect.MakeRectXY(skia.Rect.MakeXYWH(110, 830, 1700 * .074 * ease(t, 7.6, 1), 60), 8, 8), paint(S2, a))
    text(cv, "7.4 µs, worst case measured", 260, 872, 32, T1, ease(t, 8.4))
def s_proof(cv, t, T, m):
    head(cv, "Recorded on the boards: speed step, then load", t); L = data("speed"); x = np.arange(len(L["w"])) * .1; u = ease(t, 1, 8) * 200
    a1 = Axes(190, 250, 1100, 290, 0, 200, 0, 220); a1.frame(cv, "Speed (rad/s)", (0, 100, 200), (), ease(t)); a1.line(cv, x, L["w_ref"], T2, u, 3, 1, (12, 8)); a1.line(cv, x, L["w"], S1, u)
    a2 = Axes(190, 650, 1100, 270, 0, 200, -2, 8); a2.frame(cv, "Current (A)", (0, 4, 8), (0, 50, 100, 150, 200), ease(t)); a2.line(cv, x, L["i"], S2, u)
    if u > 121: text(cv, "4 A load", a1.X(124), a1.Y(140), 28, T1)
    st = T * .52; n = int(22600 * ease(t, st, 3.5)); a = ease(t, st - .4)
    for k, (v, l) in enumerate(((f"{n:,}", "control periods compared"), (f"{n*100:,}", "motor steps"), ("0", "differences to simulation"))):
        text(cv, v, 1390, 330 + k * 220, 84, T1, a if k < 2 else ease(t, st + 3.2), True); text(cv, l, 1390, 380 + k * 220, 32, T2, a if k < 2 else ease(t, st + 3.2))
_img = {}
def s_dash(cv, t, T, m):
    j = json.loads((B / "dash.json").read_text()) if "dj" not in D else D["dj"]; D["dj"] = j
    seg = m["seg"]; k = max(i for i, s in enumerate(seg) if t >= s[0] - 1e-6); s = seg[k]
    rt = s[2] + (s[3] - s[2]) * min(1, (t - s[0]) / (s[1] - s[0]))
    ts = np.array([x[1] for x in j["log"]]); i = max(0, int(np.searchsorted(ts - ts[0], rt, "right")) - 1); fn = j["log"][i][0]
    if fn not in _img: _img.clear(); _img[fn] = skia.Image.open(str(B / "dash" / fn))
    im = _img[fn]; w = 1700; h = w * im.height() / im.width()
    cv.drawImageRect(im, skia.Rect.MakeXYWH(110, 25, w, h), skia.SamplingOptions(skia.CubicResampler.Mitchell()))
    text(cv, "Live recording. Over USB, the motor's time runs about 40 times slower than real time.", W / 2, 1062, 26, T2, align="c")
def s_bug(cv, t, T, m):
    head(cv, "A real mistake, found by the test bench", t); st = [1.0, T * .72]
    for k, (key, ttl) in enumerate((("before", "First version (simulation): not noticed"), ("adc_zero", "Final version (hardware): off after 11 ms"))):
        L = data(key); x = np.arange(len(L["i"])) * .1; ax = Axes(190 + k * 860, 300, 760, 480, 70, 120, -30, 25); a = ease(t, st[k] - .6)
        ax.frame(cv, ttl, (-30, -20, -10, 0, 10, 20) if k == 0 else (), (80, 100, 120), a); sel = x >= 70
        if k: [cv.drawLine(ax.x, ax.Y(v), ax.x + ax.w, ax.Y(v), paint(LINE, a, 1.5)) for v in (-30, -20, -10, 0, 10, 20)]
        cv.drawLine(ax.X(80), ax.y, ax.X(80), ax.y + ax.h, paint(T2, a, 2.5, (12, 8))); text(cv, "sensor dies", ax.X(80) - 12, ax.Y(17), 26, T2, a, align="r")
        ax.line(cv, x[sel], L["i"][sel], S2, 70 + 50 * ease(t, st[k], 7 if k == 0 else 3.5))
    text(cv, "Motor current in ampere", 190, 890, 30, T2, ease(t, .5))
    text(cv, "Before: one good sample reset the fault counter.   After: it only counts one step back.", 190, 960, 36, T1, ease(t, T * .5))
def s_noise(cv, t, T, m):
    head(cv, "Damaged data, same result", t); n = data("summary")[-1]; r = np.random.default_rng(4)
    for k in range(18 * 7):
        a = ease(t, .3 + k * .01); bad = r.random() < .09; x, y = 190 + (k % 18) * 87, 230 + (k // 18) * 66; hit = bad and t > 2 + (k % 18) * .12; fix = bad and t > T * .55
        text(cv, f"{r.integers(256):02X}", x, y, 40, T1 if not bad or not hit else (GOOD if fix else CRIT), a, bad and hit)
    for k, (v, l, s) in enumerate(((str(n["corrupted"]), "damaged bytes", 3), (str(n["retries"]), "messages sent again", T * .5), (str(n["mismatches"]), "differences in the result", T * .72))):
        text(cv, v, 190 + k * 560, 850, 100, T1, ease(t, s), True); text(cv, l, 190 + k * 560, 905, 34, T2, ease(t, s))
def s_limits(cv, t, T, m):
    head(cv, "Results, and limits", t); S = data("summary")
    for k, s in enumerate(S):
        a = ease(t, .4 + k * .2, .3); y = 225 + k * 58; cv.drawCircle(130, y - 11, 14, paint(GOOD if s["passed"] else CRIT, a))
        cv.drawPath((lambda p: (p.moveTo(123, y - 11), p.lineTo(128, y - 5), p.lineTo(138, y - 17), p)[-1])(skia.Path()), paint(T1, a, 3)); text(cv, s["title"], 165, y, 31, T1, a)
    x = 1130; a = ease(t, T * .3); cv.drawRRect(skia.RRect.MakeRectXY(skia.Rect.MakeXYWH(x, 215, 680, 560), 14, 14), paint(CARD, a)); text(cv, "What is not proven", x + 45, 290, 42, T1, a, True)
    for k, (l1, l2) in enumerate((("The motor is a model.", "No real motor was driven."), ("The wired mode is written,", "but tested in simulation only."), ("Over USB the loop is exact,", "but slower than real time."))):
        b = ease(t, T * (.4 + k * .17)); text(cv, l1, x + 45, 380 + k * 135, 35, T1, b); text(cv, l2, x + 45, 426 + k * 135, 31, T2, b)
def s_end(cv, t, T, m):
    text(cv, "Code, results and instructions", 110, 440, 76, T1, ease(t, .1), True)
    text(cv, "github.com/Omerfarukakbay/Personal_Projects", 110, 540, 48, S1, ease(t, .8)); text(cv, "Vibe Coding / Motor Control HIL on Basys 3 and Tiva C", 110, 605, 36, T2, ease(t, 1.2))
    text(cv, "Vibe-coded with Claude Code. Voice: Piper, synthetic.", 110, 760, 30, T2, ease(t, 2))

def frame(name, t, T, m):
    su = skia.Surface.MakeRasterN32Premul(W, H); cv = su.getCanvas(); cv.clear(BG); globals()["s_" + name](cv, t, T, m)
    f = min(1, t / .25, (T - t) / .25)
    if f < 1: cv.drawRect(skia.Rect.MakeWH(W, H), paint(BG, 1 - max(0, f)))
    return su

def plan():
    """speak every line, derive scene lengths"""
    out = []; V = root / ".tools/piper"
    for n, lines in SAY:
        d = []
        for k, s in enumerate(lines):
            w = B / f"{n}_{k}.wav"; subprocess.run([str(V / "piper"), "--model", str(V / "en_US-lessac-medium.onnx"), "--length_scale", "1.05", "--output_file", str(w)], input=s.encode(), check=True, capture_output=True)
            with wave.open(str(w)) as q: d.append(q.getnframes() / q.getframerate())
        m, starts = {}, [0.5]
        if n == "dash":
            ev = [0.0] + [e[1] for e in json.loads((B / "dash.json").read_text())["ev"]]; seg, starts, t = [], [], 0
            for k in range(len(d)):
                L = max(d[k] + .5, ev[k+1] - ev[k]); seg.append((t, t + L, ev[k], ev[k+1])); starts.append(t + .15); t += L
            m, T = {"seg": seg}, t + .6
        else: T = d[0] + 1.3
        out.append((n, math.ceil(T * FPS) / FPS, m, starts))
    return out

def render(a):
    n, T, m, starts = a; sys.stdout.flush(); o = B / f"{n}.mp4"
    au = [x for k in range(len(starts)) for x in ("-i", str(B / f"{n}_{k}.wav"))]
    fl = ";".join(f"[{k+1}:a]aresample=48000,adelay={int(s*1000)}:all=1[a{k}]" for k, s in enumerate(starts)) + ";" + "".join(f"[a{k}]" for k in range(len(starts))) + f"amix={len(starts)}:normalize=0,apad,atrim=0:{T},aformat=channel_layouts=stereo[a]"
    p = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgra", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", *au, "-filter_complex", fl, "-map", "0:v", "-map", "[a]",
                          "-c:v", "libx264", "-preset", "veryfast", "-crf", "21", "-pix_fmt", "yuv420p", "-threads", "2", "-c:a", "aac", "-b:a", "128k", str(o)], stdin=subprocess.PIPE)
    for k in range(round(T * FPS)): p.stdin.write(frame(n, k / FPS, T, m).makeImageSnapshot().tobytes())
    p.stdin.close(); assert p.wait() == 0; return n

if __name__ == "__main__":
    P = plan(); print("length", round(sum(p[1] for p in P), 1), "s", [(p[0], round(p[1], 1)) for p in P], flush=True)
    if "--stills" in sys.argv:
        for n, T, m, _ in P: frame(n, T * .93, T, m).makeImageSnapshot().save(str(B / f"still_{n}.png"))
        sys.exit()
    with ProcessPoolExecutor(3) as ex: list(ex.map(render, sorted(P, key=lambda p: -p[1])))
    (B / "list.txt").write_text("".join(f"file '{n}.mp4'\n" for n, *_ in P))
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", str(B / "list.txt"), "-c", "copy", "-movflags", "+faststart", str(root / "video/motor_hil.mp4")], check=True)
