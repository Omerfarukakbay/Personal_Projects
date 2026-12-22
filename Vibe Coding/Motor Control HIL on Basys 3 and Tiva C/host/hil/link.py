"""Serial links to the two boards. Every request is retried until its answer arrives; both
boards ignore repeats, so a lost or damaged frame never changes the result."""
import glob, struct, time
import serial
from . import protocol as P
from .params import REG, coeffs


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
