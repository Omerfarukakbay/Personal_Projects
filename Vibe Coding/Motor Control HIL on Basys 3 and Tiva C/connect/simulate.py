"""Plugs the Tiva C into the Basys 3 in every possible position and checks collision, voltages and usable signals.

Positions: 2 headers x 2 rotations x 2 board edges x 24 sideways shifts x 3 height shifts = 576.
Writes positions.csv (one line per position), contacts.csv (every pin contact) and positions.json (for the viewer).
"""
import csv, json, itertools, pathlib, random, sys
from boards import *
here = pathlib.Path(__file__).resolve().parent

PLACE = {   # header pair, rotation (+1: X up, Y right; -1: turned by 180 degrees), where the rest of the Tiva is
 "J1/J3 up": (("J1", "J3"), 1, "up"), "J1/J3 down": (("J1", "J3"), -1, "down"),
 "J2/J4 up": (("J2", "J4"), -1, "up"), "J2/J4 down": (("J2", "J4"), 1, "down"),
}
def build(place, edge, k0, shift):
    """transform (X, Y) -> (r, u); k0 = column of the right-most header pin; shift 1 = one row too high, -1 = too low"""
    hs, s, _ = PLACE[place]
    low = min(s * HEAD_X[h] for h in hs)
    y0 = 0 if s > 0 else -9                                       # right-most pin number is 1 or 10
    return lambda X, Y: ((s * (Y - y0) - k0) * P, (s * X - low + shift) * P)
def tiva_boxes(T, g=0.0, jitter=(0, 0)):
    def box(n, x0, x1, y0, y1, d0, d1):
        (a, b), (c, e) = T(x0, y0), T(x1, y1)
        return n, min(a, c) + jitter[0], max(a, c) + jitter[0], min(b, e) + jitter[1], max(b, e) + jitter[1], d0 - g, d1 - g
    out = [box("Tiva board", *T_BOARD, -PCB_T, 0)] + [box(n, *q, 0, h) for n, *q, h in T_PARTS]
    for h, x in HEAD_X.items():
        for i in range(10): out.append(box(f"pin {h}.{i+1}", x - .125, x + .125, -i - .125, -i + .125, 0, PIN_LEN))
    return out
def slide(place, edge, k0, shift, jitter=(0, 0)):
    """push the Tiva in until something touches; returns gap between the port face and the Tiva board, and what stopped it"""
    T = build(place, edge, k0, shift); g, stop = PIN_LEN - SOCKET_MAX, "pins fully in"
    B = basys_parts(edge)
    for n, r0, r1, u0, u1, _, h in tiva_boxes(T, 0, jitter):
        for m, a0, a1, b0, b1, f, _ in B:
            if r1 <= a0 + 1e-6 or r0 >= a1 - 1e-6 or u1 <= b0 + 1e-6 or u0 >= b1 - 1e-6: continue
            if n.startswith("pin") and m.startswith("port"):      # a pin in front of a port: is there a hole?
                k, row = round(-(r0 + r1) / 2 / P), round((u0 + u1) / 2 / P)
                if pmod(edge, k, row): continue
            if h - f > g + 1e-9: g, stop = h - f, f"{n} touches {m}"
    return g, stop
def kind(p): return {"3V3": "V33", "5V": "V5", "GND": "GND", "RESET": "RST"}.get(p, "IO")
def judge(t, b):
    """(level, text): 2 = forbidden, 1 = needs care, 0 = fine"""
    k = kind(t)
    if k == "V5":  return 2, {"IO": "5 V on a 3.3 V FPGA pin", "GND": "5 V shorted to ground", "VCC": "5 V into the 3.3 V supply of the FPGA board"}[b]
    if k == "V33": return {"IO": (1, "3.3 V supply on an FPGA pin: pin is lost, must stay an input"), "GND": (2, "3.3 V shorted to ground"), "VCC": (2, "two 3.3 V regulators connected together")}[b]
    if k == "GND": return {"IO": (1, "ground on an FPGA pin: pin is lost, must stay an input"), "GND": (0, "ground to ground"), "VCC": (2, "3.3 V shorted to ground")}[b]
    if k == "RST": return {"IO": (1, "reset line on an FPGA pin: must stay an input"), "GND": (2, "Tiva is held in reset"), "VCC": (2, "RESET button and debugger short 3.3 V to ground")}[b]
    if b == "VCC" and t in ("PF0", "PF4"): return 2, f"pressing {'SW2' if t == 'PF0' else 'SW1'} shorts 3.3 V to ground"
    if b == "IO": return 0, "signal"
    if t in ("PF1", "PF2", "PF3"): return 1, f"LED pin on {'ground' if b == 'GND' else '3.3 V'}: a blinky program would drive against the supply"
    return 1, f"Tiva pin on {'ground' if b == 'GND' else '3.3 V'}: must stay an input"
PWM = set("PB4 PB5 PB6 PB7 PC4 PC5 PD0 PD1 PE4 PE5 PA6 PA7 PF0 PF1 PF2 PF3".split())
QEI = [("PD6", "PD7", "QEI0"), ("PF0", "PF1", "QEI0"), ("PC5", "PC6", "QEI1")]
SPI = [("PA2", "PA3", "PA4", "SSI0"), ("PD0", "PD1", "PD2", "SSI1/3"), ("PF2", "PF3", "PF0", "SSI1"), ("PB4", "PB5", "PB6", "SSI2")]
RX = {"PB0": "UART1", "PC4": "UART1", "PC6": "UART3", "PD6": "UART2", "PE0": "UART7", "PE4": "UART5"}
NEED = {"PWM", "DIR", "EN", "ENC A", "ENC B"}
def assign(pins):
    """best use of the connected GPIOs: PWM, DIR, EN, encoder A/B, and the current value over SPI (3 pins) or UART (1 pin)"""
    have = {}                                                     # function name -> physical header pin (0 ohm links count)
    for p in pins: have[p] = p
    for p in pins:
        if p in TIED: have.setdefault(TIED[p], p)
    best = (-1, {}, "", "", False)
    cur = [("SPI " + s[3], {"SPI clock": s[0], "SPI select": s[1], "SPI data": s[2]}) for s in SPI] + \
          [(u, {"serial data": p}) for p, u in RX.items()] + [("", {})]
    for q, (cn, cu) in itertools.product([*QEI, None], cur):
        use = dict(cu)
        if q: use |= {"ENC A": q[0], "ENC B": q[1]}
        if any(v not in have for v in use.values()): continue
        phys = [have[v] for v in use.values()]
        if len(set(phys)) < len(phys): continue
        rest = sorted((p for p in pins if p not in phys), key=lambda p: (p in ("PF0", "PF4"), pins.index(p)))
        w = [p for p in rest if p in PWM or TIED.get(p) in PWM]
        if w: use["PWM"] = w[0]; rest.remove(w[0])
        for n in ("DIR", "EN"):
            if rest: use[n] = rest.pop(0)
        full = NEED <= set(use) and bool(cn)
        score = len(NEED & set(use)) + bool(cn) + (.5 if cn.startswith("SPI") else 0)
        if score > best[0]: best = (score, use, q[2] if q else "", cn, full)
    return best
def robust(place, edge, k0, shift, n=400):
    """share of random boards (part positions +-0.5 mm, heights and pin length +-0.4 mm, port overhang +-0.7 mm) that still plug in"""
    import boards
    rnd = random.Random(1); ok = 0; keep = (globals()["T_PARTS"], globals()["PIN_LEN"], boards.PCB_FACE)
    for _ in range(n):
        j = lambda w: rnd.uniform(-w, w)
        groups = {}
        def move(p):
            dx, dy = groups.setdefault(p[0].split()[0], (j(.5 / P), j(.5 / P)))
            return (p[0], p[1] + dx, p[2] + dx, p[3] + dy, p[4] + dy, p[5] + j(.4))
        globals()["T_PARTS"] = [move(p) for p in keep[0]]; globals()["PIN_LEN"] = keep[1] + j(.4); boards.PCB_FACE = keep[2] + j(.7)
        g, stop = slide(place, edge, k0, shift)
        ok += globals()["PIN_LEN"] - g >= SOCKET_MIN and "button" not in stop
    globals()["T_PARTS"], globals()["PIN_LEN"], boards.PCB_FACE = keep
    return round(ok / n, 3)
def simulate(place, edge, k0, shift):
    hs, s, way = PLACE[place]; T = build(place, edge, k0, shift)
    g, stop = slide(place, edge, k0, shift); ins = PIN_LEN - g
    contacts = []
    for h in hs:
        for i, t in enumerate(HEAD[h]):
            r, u = T(HEAD_X[h], -i); q = pmod(edge, round(-r / P), round(u / P))
            if q: contacts.append(dict(tiva=t, header=f"{h}.{i+1}", port=q[0], pin=q[1], kind=q[2], fpga=FPGA[q[0]].get(q[1], ""), **dict(zip(("level", "note"), judge(t, q[2])))))
    bad = [f"{c['header']} {c['tiva']} on {c['port']}{c['pin']}: {c['note']}" for c in contacts if c["level"] == 2]
    io = [c["tiva"] for c in contacts if c["kind"] == "IO" and kind(c["tiva"]) == "IO"]
    _, use, qei, spi, full = assign(io); n = len(use)
    fits = ins >= SOCKET_MIN
    pressed = "button" in stop
    care = [c for c in contacts if c["level"] == 1]
    ground = any(c["tiva"] == "GND" and c["kind"] == "GND" for c in contacts)
    if not contacts: verdict = "no contact"
    elif bad: verdict = "dangerous"
    elif not fits: verdict = "does not fit"
    elif pressed: verdict = "tight"
    elif full: verdict = "works"
    else: verdict = "too few signals"
    base = EDGE[edge]
    return dict(place=place, edge=edge, k0=k0, shift=shift, ports="+".join(sorted({c["port"] for c in contacts}, key=base.index)),
                verdict=verdict, contacts=contacts, io=len(io), signals=n, use=use, qei=qei, spi=spi, full=full, robust=robust(place, edge, k0, shift) if full and not bad else None, bad=bad, care=len(care),
                led=any("LED pin" in c["note"] for c in contacts), ground=ground, gap=round(g, 2), insertion=round(ins, 2), stop=stop, table=way == "down")
def main():
    R = [simulate(p, e, k, s) for p in PLACE for e in EDGE for k in range(-9, 15) for s in (0, 1, -1)]
    order = ["works", "tight", "too few signals", "does not fit", "dangerous", "no contact"]
    R.sort(key=lambda x: (order.index(x["verdict"]), not x["full"], x["table"], -(x["robust"] or 0), x["led"], "JXADC" in x["ports"], x["care"], -x["io"]))
    for i, x in enumerate(R): x["id"] = i + 1
    with open(here / "positions.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow("id place edge first_column height_shift ports verdict signals gpio_contacts encoder current_link direct_ground plugs_in_with_tolerances insertion_mm gap_mm stopped_by needs_table_edge assignment dangers".split())
        for x in R: w.writerow([x["id"], x["place"], x["edge"], x["k0"], x["shift"], x["ports"], x["verdict"], x["signals"], x["io"], x["qei"], x["spi"], x["ground"], x["robust"], x["insertion"], x["gap"], x["stop"], x["table"], "; ".join(f"{a}={b}" for a, b in x["use"].items()), "; ".join(x["bad"])])
    with open(here / "contacts.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow("position tiva_header tiva_pin port port_pin fpga_pin type level note".split())
        for x in R:
            for c in x["contacts"]: w.writerow([x["id"], c["header"], c["tiva"], c["port"], c["pin"], c["fpga"], c["kind"], c["level"], c["note"]])
    (here / "positions.json").write_text(json.dumps(R))
    geo = dict(P=P, pin=PIN_LEN, t=PCB_T, board=T_BOARD, headx=HEAD_X, head=HEAD, parts=T_PARTS, edges=EDGE, basys={e: basys_parts(e) for e in EDGE},
               place={k: [v[0], v[1]] for k, v in PLACE.items()})
    page = (here / "viewer_template.html").read_text().replace("/*DATA*/null", json.dumps(dict(geo=geo, pos=R), separators=(",", ":")))
    (here / "viewer.html").write_text(page)
    print(len(R), "positions"); [print(f"  {v:16s}{sum(x['verdict'] == v for x in R)}") for v in order]
    for x in R:
        if x["full"] and x["verdict"] in order[:3]:
            print(f"#{x['id']} {x['place']} {x['ports']} k0={x['k0']} shift={x['shift']} {x['verdict']} n={x['signals']} {x['qei']} {x['spi']} gnd={x['ground']} robust={x['robust']} care={x['care']} ins={x['insertion']} [{x['stop']}]", x["use"])
if __name__ == "__main__": main()
