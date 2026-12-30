"""Serial links to the two boards. Every request is retried until its answer arrives; both
boards ignore repeats, so a lost or damaged frame never changes the result."""
import glob, struct, time
import serial
from . import protocol as P
from .params import REG, coeffs, W_FS, I_FS


def find_port(kind):
    pat = {"fpga": "/dev/serial/by-id/usb-Digilent*-if01-port0",
           "tiva": "/dev/serial/by-id/usb-Texas_Instruments_In-Circuit_Debug_Interface*"}[kind]
    hits = glob.glob(pat)
    if not hits:
        raise SystemExit(f"{kind} board not found ({pat}). Check the cable and the power switch.")
    return hits[0]


class Link:
    def __init__(self, port, baud, corrupt=None):
        self.ser = serial.Serial(port, baud, timeout=0.002)
        try:
            self.ser.set_low_latency_mode(True)     # FTDI: 1 ms instead of 16 ms latency
        except Exception:
            pass
        time.sleep(0.05)
        self.ser.reset_input_buffer()
        self.parser = P.Parser()
        self.corrupt = corrupt                      # optional function(bytes) -> bytes, for tests
        self.retries = 0

    def send(self, raw):
        self.ser.write(self.corrupt(raw) if self.corrupt else raw)

    def request(self, raw, want, seq, timeout=0.02, tries=200):
        """Send raw until all frame types in `want` with this seq came back. -> {type: (payload, raw)}"""
        for n in range(tries):
            if n:
                self.retries += 1
            self.send(raw)
            got, t_end = {}, time.perf_counter() + timeout
            while time.perf_counter() < t_end:
                data = self.ser.read(max(1, self.ser.in_waiting))
                if data and self.corrupt:
                    data = self.corrupt(data)
                for t, s, pay, r in self.parser.feed(data):
                    if s == seq and t in want:
                        got[t] = (pay, r)
                if len(got) == len(want):
                    return got
        raise RuntimeError(f"no answer from {self.ser.port} (wanted {[hex(w) for w in want]}, seq {seq})")

    def close(self):
        self.ser.close()


class Fpga(Link):
    def __init__(self, port=None, baud=1_000_000, **kw):
        super().__init__(port or find_port("fpga"), baud, **kw)

    def write(self, name, value, seq=0):
        pay = struct.pack("<Bi", REG[name], value)
        ans = self.request(P.frame(P.WRITE, seq, pay), (P.ACK,), seq)[P.ACK][0]
        got = struct.unpack("<Bi", ans)
        if name != "ID" and got != (REG[name], value):
            raise RuntimeError(f"bad ACK for {name}: {got}")
        return got[1]

    def set_motor(self, motor):
        for k, v in coeffs(motor).items():
            self.write(k, v)

    # ---- direct link: recorder and status
    def status(self):
        g = self.request(P.frame(P.READ, 0, struct.pack("<HH", 0xFFFF, 0)), (P.FSTAT,), 0)
        return P.unpack_fstat(g[P.FSTAT][0])

    def record(self, events=()):
        """Arms the recorder; it starts when the bridge is switched on. events: up to four (tick, register, value)."""
        self.write("TRACE", 2)
        for t, name, v in sorted(events):
            self.write("EV_AT", REG[name] << 16 | t)
            self.write("EV_VALUE", v)
        self.write("TRACE", 1)

    def recording(self, n):
        """Reads n recorded control periods, asking again for lost rows. -> dict of arrays"""
        import numpy as np
        rows = {}
        while len(rows) < n:
            a = next(k for k in range(n) if k not in rows)
            self.send(P.frame(P.READ, 0, struct.pack("<HH", a, min(256, n - a))))
            t_end = time.perf_counter() + 0.1
            while time.perf_counter() < t_end and not all(k in rows for k in range(a, min(n, a + 256))):
                for t, s, pay, _ in self.parser.feed(self.ser.read(max(1, self.ser.in_waiting))):
                    if t == P.TRACE:
                        rows[s] = pay
        w, i, pos, d = np.array([struct.unpack("<hhHH", rows[k]) for k in range(n)]).T
        duty = d & 0x7FFF
        duty = np.where(duty >= 0x4000, duty - 0x8000, duty)
        return dict(w=w / 2**15 * W_FS, i=i / 2**15 * I_FS, pos=pos, duty=duty / 100.0, enable=d >> 15)

    def step_raw(self, raw, seq):
        """Forward a STEP frame byte for byte. -> (raw SENSE frame, sense tuple, truth tuple)"""
        g = self.request(raw, (P.SENSE, P.TRUTH), seq)
        return g[P.SENSE][1], P.unpack_sense(g[P.SENSE][0]), P.unpack_truth(g[P.TRUTH][0])

    def step(self, seq, duty, enable):
        return self.step_raw(P.frame(P.STEP, seq, P.pack_step(duty, enable)), seq)


class Tiva(Link):
    def __init__(self, port=None, baud=921600, **kw):
        super().__init__(port or find_port("tiva"), baud, **kw)
        self.pseq = 0

    def param(self, name, value):
        from .sil import PARAMS
        self.pseq = (self.pseq + 1) & 0xFFFF
        pay = struct.pack("<Bf", PARAMS.index(name), value)
        self.request(P.frame(P.PARAM, self.pseq, pay), (P.PARAM_ACK,), self.pseq)

    def get(self):
        self.pseq = (self.pseq + 1) & 0xFFFF
        g = self.request(P.frame(P.GET, self.pseq), (P.TELEM,), self.pseq)
        return P.unpack_telem(g[P.TELEM][0])

    def stats(self):
        self.pseq = (self.pseq + 1) & 0xFFFF
        return P.unpack_stats(self.request(P.frame(P.STATS, self.pseq), (P.STATS_R,), self.pseq)[P.STATS_R][0])

    def control_raw(self, sense_raw, seq):
        """Forward the FPGA's SENSE frame. -> (raw STEP frame, (duty, enable), telemetry)"""
        for n in range(200):
            if n:
                self.retries += 1
            self.send(sense_raw)
            step = telem = None
            t_stop = time.perf_counter() + 0.02
            while time.perf_counter() < t_stop:
                data = self.ser.read(max(1, self.ser.in_waiting))
                if data and self.corrupt:
                    data = self.corrupt(data)
                for t, s, pay, raw in self.parser.feed(data):
                    if t == P.STEP and s == (seq + 1) & 0xFFFF:
                        step = raw, pay
                    elif t == P.TELEM and s == seq:
                        telem = pay
                if step and telem:
                    duty, en = struct.unpack("<hB", step[1])
                    return step[0], (duty, en), P.unpack_telem(telem)
        raise RuntimeError("the Tiva C does not answer")
