"""Real-time test campaign over the direct link (Tiva C plugged into Pmod JC, SW15 up, other switches down).

    python host/run_direct.py               all scenarios, then the endurance run (60 s)
    python host/run_direct.py speed stall   only the named ones;   --endurance SECONDS

The recorder in the FPGA starts when the bridge is switched on and applies loads and faults at exact times,
so USB delays do not matter. Every run is compared with the simulation of the same scenario.
"""
import json, math, pathlib, sys, threading, time
import numpy as np
from hil.link import Fpga, Tiva
from hil.params import *
from hil.runner import FIELDS
from hil.scenarios import FLT, le, ms, ok, settle
from hil.sil import Controller, STATES, fault_names
from hil.plant import Plant

out = pathlib.Path(__file__).resolve().parents[1] / "results"
A = amps_to_i25


def chk_speed(L):
    w = L["w"]
    return [le("overshoot", (w[:1100].max() / 200 - 1) * 100, 5, "%"), le("settling to 2 %", ms(settle(w, 200, 4, 0, 1100)), 60, "ms"),
            le("steady-state error", abs(w[900:1100].mean() - 200), .5, "rad/s"), le("speed dip at 4 A load", 200 - w[1100:].min(), 40, "rad/s"),
            le("load recovery to 2 %", ms(settle(w, 200, 4, 1100, len(w))), 20, "ms")]
def chk_current(L):
    i = L["i"]
    return [le("rise time to 90 %", ms(np.argmax(i > 4.5)), 1, "ms"), le("overshoot", (i.max() / 5 - 1) * 100, 10, "%"), le("settling to 5 %", ms(settle(i, 5, .25, 0, len(i))), 3, "ms")]
def chk_position(L):
    th = np.unwrap(L["pos"].astype(float), period=65536); th -= th[0]
    return [le("overshoot", max(0, th.max() - 8192), 4, "counts"), le("two turns settled in", ms(settle(th, 8192, 8, 0, len(th))), 130, "ms"), le("final error", abs(th[-200:] - 8192).max(), 4, "counts")]
def chk_fault(limit):
    def f(L):
        off = np.where(L["enable"] == 0)[0]; t = off[0] - 800 if len(off) else 10**6
        return [le("bridge off within", ms(t), limit, "ms"), ok("no false alarm before", t >= 0)]
    return f

# key, title, recorded periods, controller settings, events (tick, register, value), checks, expected fault, motor
S = [("speed", "Speed step to 200 rad/s, then a 4 A load", 2000, dict(TARGET=200.0), [(1100, "ILOAD", A(4))], chk_speed, 0, Motor()),
     ("hot", "Hot winding (resistance +40 %)", 2000, dict(TARGET=200.0), [(1100, "ILOAD", A(4))], chk_speed, 0, Motor(R=1.4)),
     ("current", "Current step to 5 A, rotor held", 400, dict(MODE=0, TARGET=5.0), [], chk_current, 0, Motor(Tc=1.5)),
     ("position", "Position: two turns", 2000, dict(MODE=2, TARGET=4 * math.pi), [], chk_position, 0, Motor()),
     ("enc_freeze", "Fault: encoder cable breaks", 1300, dict(TARGET=200.0), [(800, "FAULT", F_ENC_FREEZE)], chk_fault(30), FLT["ENCODER"], Motor()),
     ("enc_a", "Fault: encoder line A stuck low", 1300, dict(TARGET=200.0), [(800, "FAULT", F_ENC_A_STUCK)], chk_fault(30), FLT["ENCODER"], Motor()),
     ("adc_zero", "Fault: current sensor dead", 1500, dict(TARGET=200.0), [(800, "FAULT", F_ADC_ZERO), (801, "ILOAD", A(6))], chk_fault(50), FLT["SENSOR"], Motor()),
     ("stall", "Fault: rotor jammed", 4000, dict(TARGET=200.0), [(800, "ICOUL", A(30))], chk_fault(300), FLT["STALL"], Motor()),
     ("undervolt", "Fault: supply drops to 14 V", 1000, dict(TARGET=200.0), [(800, "VBUS", 14000), (800, "KV", coeffs(Motor(vbus=14.0))["KV"])], chk_fault(1), FLT["UV"], Motor())]


def simulate(sc):
    """same scenario in the model, aligned to the moment the bridge is switched on"""
    key, _, n, par, ev, *_, motor = sc
    c, p = Controller(), Plant(motor); p.write("NOISE", 1)
    for k, v in par.items(): c.param(k, v)
    c.param("ENABLE", 1); d, rows, on = (0, 0), [], None
    while len(rows) < n:
        if on is not None:
            for t, r, v in ev:
                if t == len(rows): p.write(r, v)
        s = p.period(*d); t = c.step(s)
        if p.active[1] and on is None: on = True
        if on: rows.append((p.w25 / 2**24 * W_FS, p.i25 / 2**24 * I_FS, p.pos, p.active[1]))
        d = t.duty, t.enable
    w, i, pos, en = np.array(rows).T
    return dict(w=w, i=i, pos=pos, enable=en)


class KeepAlive:
    """The controller stops when the PC is silent for 0.5 s."""
    def __init__(self, tiva): self.t, self.on = tiva, True; self.th = threading.Thread(target=self.run, daemon=True)
    def run(self):
        while self.on: self.last = self.t.get(); time.sleep(.05)
    def __enter__(self): self.th.start(); return self
    def __exit__(self, *a): self.on = False; self.th.join()


def prepare(fpga, tiva, motor):
    for r in ("ILOAD", "FAULT"): fpga.write(r, 0)
    fpga.write("NOISE", 1); fpga.set_motor(motor)
    tiva.param("HW_MODE", 1)                      # resets the controller
    time.sleep(.02)
    # brake the simulated motor to a standstill with the bridge open
    fpga.write("ICOUL", A(30)); time.sleep(.1); fpga.write("ICOUL", coeffs(motor)["ICOUL"])


def main():
    args = sys.argv[1:]; secs = 60
    if "--endurance" in args: k = args.index("--endurance"); secs = float(args[k + 1]); del args[k:k + 2]
    fpga, tiva = Fpga(), Tiva()
    assert fpga.write("ID", 0) == ID_VALUE, "the FPGA does not run this design"
    fpga.write("USB_MODE", 0)
    st = fpga.status()
    if not st["wired"]: sys.exit("SW15 of the Basys 3 must be up (direct link).")
    if st["switches"]: sys.exit(f"SW7 to SW0 must be down for the tests (now {st['switches']:08b}).")
    summary, good = [], True
    for sc in S:
        key, title, n, par, ev, check, want, motor = sc
        if args and key not in args: continue
        prepare(fpga, tiva, motor); fpga.record(ev)
        for k, v in par.items(): tiva.param(k, v)
        tiva.param("ENABLE", 1)
        with KeepAlive(tiva): time.sleep(n * 1e-4 + .1)
        tm, st, s = tiva.get(), fpga.status(), tiva.stats()
        L = fpga.recording(min(n, st["recorded"])); M = simulate(sc)
        m = min(len(L["w"]), len(M["w"])); live = (L["enable"][:m] == 1) & (M["enable"][:m] == 1)
        dw, di = np.abs(L["w"][:m] - M["w"][:m])[live].max(), np.abs(L["i"][:m] - M["i"][:m])[live].max()
        checks = check(L) + [ok("correct diagnosis" if want else "no fault raised", tm[1] == want), ok("diagnosis shown by the FPGA", st["fresh"] and st["faults"] == want),
                             ok("no damaged sensor message", s["bad"] == 0), ok("complete recording", st["recorded"] >= n)]
        if want and key not in (): checks.append(ok("FPGA stopwatch agrees", abs(st["react"] - (np.where(L["enable"] == 0)[0][:1].sum() - 800)) <= 1))
        p = all(c[4] for c in checks); good &= p
        print(f"{'PASS' if p else 'FAIL'}  {title}   [{fault_names(tm[1])}]")
        for a, v, lim, u, q in checks: print(f"        {'ok  ' if q else 'FAIL'} {a}" + (f"{'':{34 - len(a)}}{v:9.2f} {u:7s} ({lim})" if lim != "true" else ""))
        print(f"             largest difference to the simulation: {dw:.2f} rad/s, {di:.2f} A;  interrupt at most {s['max_cycles'] / 80:.1f} us")
        np.savez_compressed(out / f"direct_{key}.npz", **L, sim_w=M["w"], sim_i=M["i"])
        summary.append(dict(key=key, title=title, passed=p, faults=fault_names(tm[1]), dw=round(float(dw), 3), di=round(float(di), 3), max_us=round(s["max_cycles"] / 80, 2),
                            checks=[dict(name=a, value=round(v, 3), limit=l, unit=u, passed=q) for a, v, l, u, q in checks]))
    end = None
    if not args and secs:
        prepare(fpga, tiva, Motor()); time.sleep(.1)      # the two counters differ by a constant from switch-on
        offset = tiva.stats()["pos"] - fpga_pos(fpga); tiva.param("TARGET", 100.0); tiva.param("ENABLE", 1); time.sleep(.3)
        n0, t0, s0, e0 = fpga.status()["samples"], time.time(), tiva.stats(), None; k = 0; mx = 0; rnd = np.random.default_rng(1)
        while time.time() - t0 < secs:
            tiva.param("TARGET", float(rnd.uniform(-350, 350))); fpga.write("ILOAD", A(float(rnd.uniform(-3, 3))))
            for _ in range(5): time.sleep(.05); mx = max(mx, tiva.stats()["max_cycles"])
        tm = tiva.get(); fpga.write("ILOAD", 0); tiva.param("TARGET", 0.0); time.sleep(.3); tiva.param("ENABLE", 0); fpga.write("ICOUL", A(30)); time.sleep(.2); s = tiva.stats(); f = fpga.status()
        pos = fpga_pos(fpga)
        end = dict(seconds=round(time.time() - t0, 1), periods=s["periods"] - s0["periods"], bad=s["bad"] - s0["bad"], max_us=round(mx / 80, 2),
                   fpga_samples=f["samples"] - n0, encoder_counts_lost=((s["pos"] - pos) - offset + 32768) % 65536 - 32768, state=STATES[tm[0]], faults=fault_names(tm[1]))
        p = end["bad"] == 0 and end["encoder_counts_lost"] == 0 and tm[1] == 0 and STATES[tm[0]] == "RUN"; good &= p; end["passed"] = p
        print(f"{'PASS' if p else 'FAIL'}  Endurance:", end)
    if not args: (out / "direct.json").write_text(json.dumps(dict(date=time.strftime("%Y-%m-%d %H:%M"), scenarios=summary, endurance=end), indent=1))
    tiva.param("ENABLE", 0)
    print(f"\n{sum(s['passed'] for s in summary)}/{len(summary)} scenarios passed" + ("" if good else "   NOT ALL GOOD")); return not good


def fpga_pos(fpga):
    from hil import protocol as P
    return P.unpack_sense(fpga.request(P.frame(P.STEP, 0, P.pack_step(0, 0)), (P.SENSE, P.TRUTH), 0)[P.SENSE][0])[0]


if __name__ == "__main__": sys.exit(main())
