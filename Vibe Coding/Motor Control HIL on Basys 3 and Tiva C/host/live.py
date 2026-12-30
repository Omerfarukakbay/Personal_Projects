"""Live dashboard: drive the motor from the browser while a simulated twin checks every period.

    python host/live.py          both boards     ->  http://localhost:8790
    python host/live.py --sil    no boards, simulation only
"""
import json, pathlib, queue, sys, threading, time
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from hil import protocol as P
from hil.params import *
from hil.plant import Plant
from hil.sil import Controller, STATES, fault_names

SIL = "--sil" in sys.argv
PORT = 8790
page = (pathlib.Path(__file__).parent / "live.html").read_bytes()
cmds = queue.Queue()
rows = deque(maxlen=4000)              # [tick, speed, speed reference, current, current reference, duty %]
info = dict(tick=0, mismatches=0, state="IDLE", fault="none", retries=0, cycles=0, rate=0, source="simulation" if SIL else "hardware")
FAULT_BITS = dict(enc_freeze=F_ENC_FREEZE, enc_a=F_ENC_A_STUCK, adc_zero=F_ADC_ZERO)


def translate(c):
    """one browser command -> list of (target, name, value)"""
    k, v = c["cmd"], c.get("value", 0)
    if k == "target": return [("c", "TARGET", max(-400.0, min(400.0, float(v))))]
    if k == "load":   return [("p", "ILOAD", amps_to_i25(max(-8.0, min(8.0, float(v)))))]
    if k == "jam":    return [("p", "ICOUL", amps_to_i25(30))]
    if k == "fault" and v in FAULT_BITS: return [("p", "FAULT", FAULT_BITS[v])]
    return []


def worker():
    twin_c, twin_p, fpga, tiva = Controller(), Plant(), None, None
    if not SIL:
        from hil.link import Fpga, Tiva
        fpga, tiva = Fpga(), Tiva()
        fpga.write("USB_MODE", 1); tiva.param("HW_MODE", 0)

    def apply(tgt, name, val):
        (twin_c.param if tgt == "c" else twin_p.write)(name, val)
        if fpga: (tiva.param if tgt == "c" else fpga.write)(name, val)

    def restart(target):
        """Everything repaired, motor at standstill, sequence numbers back to zero."""
        for a in [("p", "CTRL", 1), ("p", "FAULT", 0), ("p", "ILOAD", 0), ("p", "NOISE", 1),
                  *(("p", n, v) for n, v in coeffs(Motor()).items()),
                  ("c", "RESET", 0), ("c", "TARGET", target), ("c", "ENABLE", 1)]:
            apply(*a)
        return 0, (0, 0), P.frame(P.STEP, 1, P.pack_step(0, 0))

    target = 150.0
    seq, d, raw = restart(target)
    k, t0, k0 = 0, time.time(), 0
    while True:
        while not cmds.empty():
            c = cmds.get()
            if c["cmd"] == "restart":
                seq, d, raw = restart(target)
            for a in translate(c):
                if a[1] == "TARGET": target = a[2]
                apply(*a)
        seq = (seq + 1) & 0xFFFF
        s = twin_p.period(*d); t = twin_c.step(s); d = (t.duty, t.enable)
        twin = (twin_p.i25, twin_p.w25, twin_p.theta32, t.duty, t.enable, t.state, t.faults, t.w, t.i_ref)
        got, cyc = twin, 0
        if fpga:
            sense_raw, _, truth = fpga.step_raw(raw, seq)
            raw, (duty, en), tm = tiva.control_raw(sense_raw, seq)
            got, cyc = (*truth, duty, en, tm[0], tm[1], tm[3], tm[4]), tm[2]
            info["retries"] = fpga.retries + tiva.retries
        else:
            time.sleep(0.002)
        k += 1
        info["mismatches"] += got != twin
        info.update(tick=k, state=STATES[got[5]], fault=fault_names(got[6]), cycles=max(cyc, info["cycles"]))
        if k % 4 == 0:
            rows.append((k, round(got[1] / 2**24 * W_FS, 2), round(t.w_ref, 2), round(got[0] / 2**24 * I_FS, 3), round(got[8], 3), round(got[3] / 327.67, 1)))
        if time.time() - t0 > 1:
            info["rate"] = round((k - k0) / (time.time() - t0)); t0, k0 = time.time(), k


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def reply(self, body, kind="application/json"):
        self.send_response(200); self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)
    def do_GET(self):
        if self.path.startswith("/data?since="):
            since = int(self.path.split("=")[1])
            self.reply(json.dumps(dict(info=info, rows=[r for r in list(rows) if r[0] > since])).encode())
        elif self.path == "/": self.reply(page, "text/html; charset=utf-8")
        else: self.send_error(404)
    def do_POST(self):
        if self.headers.get("Content-Type") != "application/json": return self.send_error(415)
        cmds.put(json.loads(self.rfile.read(min(1000, int(self.headers["Content-Length"])))))
        self.reply(b"{}")


if __name__ == "__main__":
    def guarded():
        try: worker()
        except BaseException as e: info.update(state="STOPPED", fault=str(e)[:120]); raise
    threading.Thread(target=guarded, daemon=True).start()
    print(f"Dashboard: http://localhost:{PORT}  (Ctrl+C to stop)", flush=True)
    try: ThreadingHTTPServer(("127.0.0.1", PORT), Handler).serve_forever()
    except KeyboardInterrupt: pass
