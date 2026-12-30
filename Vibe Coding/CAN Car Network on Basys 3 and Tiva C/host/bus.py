"""The PC's access to the CAN bus: the gateway inside the FPGA (rtl/lab_top.v) over a 4 Mbaud serial port."""
import collections, glob, pathlib, queue, struct, subprocess, sys, threading, time
import serial
root = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(root / "sim"))
SEND, WRITE, STATUS, READ, ACK, EVENT, ASTATUS, AREC = 0x10, 0x11, 0x12, 0x13, 0x50, 0x51, 0x52, 0x53
CTRL, VFAULT, RPM, SPEED, INJECT, FLUSH, RECORD, TESTER = range(8)
SILENT, VEHICLE, PROFILE = 1, 2, 4                                  # bits of CTRL
F = dict(sof=2, ida=3, rtr=4, ide=5, r0=9, dlc=10, data=11, crc=12, crc_del=13, ack=14, ack_del=15, eof=16, ifs=17)      # fields of can_core
FIELD = {v: k for k, v in F.items()} | {6: "idb", 7: "rtr", 8: "r1", 19: "error flag", 20: "after error flag", 21: "error delimiter", 0: "start", 1: "idle", 18: "suspend", 22: "bus off"}
CODE = {1: "stuff", 2: "form", 3: "ack", 4: "bit", 5: "crc"}
Event = collections.namedtuple("Event", "t kind ext rtr id dlc data")     # t in seconds; kind rx, tx, error, hit

_T = []
for _b in range(256):
    c = _b << 8
    for _ in range(8): c = (c << 1 ^ 0x1021 if c & 0x8000 else c << 1) & 0xFFFF
    _T.append(c)
def crc16(d):
    c = 0xFFFF
    for b in d: c = (c << 8 & 0xFFFF) ^ _T[c >> 8 ^ b]
    return c

class Bus:
    def __init__(self, port=None, passive=False):       # passive: only listen, the stand-alone demonstration goes on
        port = port or (glob.glob("/dev/serial/by-id/usb-Digilent*-if01-port0") or [None])[0]
        if not port: raise SystemExit("Basys 3 not found on USB")
        self.s = serial.Serial(port, 4_000_000, timeout=.02)
        try: self.s.set_low_latency_mode(True)
        except Exception: pass
        self.log, self.subs, self.ans, self.rec = [], [], {}, {}; self.cv = threading.Condition(); self.lost = self.damaged = 0
        self.last = None; self.seq = int(time.time() * 1000) & 0xFFFF; self.wrap = 0; self.t32 = 0; self.lock = threading.Lock(); self.on = True
        self.s.reset_input_buffer(); self.th = threading.Thread(target=self._read, daemon=True); self.th.start(); self.passive = passive
        if passive: return
        self.write(TESTER, 0); self.write(FLUSH, 0); time.sleep(.6)      # the FPGA's own tester stops; its last question is over; self.log.clear(); self.lost = 0
    def close(self):                       # the stand-alone demonstration goes on
        try: self.passive or [self.write(*x) for x in ((INJECT, 0), (VFAULT, 0), (CTRL, VEHICLE | PROFILE), (TESTER, 1))]
        except IOError: pass
        self.on = False; self.th.join(); self.s.close()
    def __enter__(self): return self
    def __exit__(self, *a): self.close()
    # ---- receive
    def _read(self):
        b = bytearray()
        while self.on:
            b += self.s.read(max(1, self.s.in_waiting)); i = 0; n = len(b)
            while i < n:
                if b[i] != 0xA5: i += 1; continue
                if n - i < 3: break
                l = b[i + 2]
                if l > 20: i += 1; continue
                if n - i < l + 7: break
                m = b[i + 1:i + l + 5]
                if crc16(m) != b[i + l + 5] | b[i + l + 6] << 8: i += 1; self.damaged += 1; continue
                self._msg(m[0], m[2] | m[3] << 8, bytes(m[4:])); i += l + 7
            del b[:i]
    def _msg(self, t, seq, p):
        if t == EVENT:
            if self.last is not None and seq != (self.last + 1) & 0xFFFF: self.lost += (seq - self.last - 1) & 0xFFFF
            self.last = seq; t32, kind, fl, i, dlc = struct.unpack("<IBBIB", p[:11]); d = p[11 - 0:]; d = p[11:19]
            if t32 < self.t32 - 2**31: self.wrap += 1
            self.t32 = t32; now = (t32 + self.wrap * 2**32) * 1e-7
            if kind == 2: e = Event(now, "error", bool(fl & 1), CODE.get(dlc), i, 0, dict(field=FIELD.get(d[0], d[0]), pos=d[1], rec=d[2] | d[3] << 8, tec=int.from_bytes(d[4:8], "little")))
            else: e = Event(now, ("rx", "tx", "", "hit")[kind], bool(fl & 1), bool(fl & 2), i, dlc, d[:min(dlc, 8)])
            with self.cv: self.log.append(e); self.cv.notify_all()
            for f in self.subs: f(e)
        else:
            with self.cv:
                if t == AREC: self.rec[seq] = p
                else: self.ans[(t, seq)] = p
                self.cv.notify_all()
    # ---- commands
    def _out(self, t, p, seq): h = bytes([t, len(p)]) + struct.pack("<H", seq) + p; self.s.write(b"\xA5" + h + struct.pack("<H", crc16(h)))
    def _ask(self, t, p, want, tries=20):
        with self.lock: self.seq = (self.seq + 1) & 0xFFFF; seq = self.seq
        for _ in range(tries):
            self._out(t, p, seq); end = time.time() + .05
            with self.cv:
                while (want, seq) not in self.ans and time.time() < end: self.cv.wait(max(0, end - time.time()))
                if (want, seq) in self.ans: return self.ans.pop((want, seq))
        raise IOError("the FPGA does not answer")
    def write(self, reg, v): self._ask(WRITE, struct.pack("<BI", reg, v), ACK)
    def send(self, i, data, ext=False, rtr=False, dlc=None):
        p = struct.pack("<BIB", ext | rtr << 1, i, len(data) if dlc is None else dlc) + bytes(data).ljust(8, b"\0")
        while not self._ask(SEND, p, ACK)[0]: time.sleep(.001)      # queue full
    def burst(self, frames):
        """many frames without waiting for each acknowledgement; at most 60 at a time"""
        assert len(frames) <= 60
        for i, d in frames:
            self.seq = (self.seq + 1) & 0xFFFF; self._out(SEND, struct.pack("<BIB", 0, i, len(d)) + bytes(d).ljust(8, b"\0"), self.seq)
    def inject(self, field, pos, ident=None, count=1): self.write(INJECT, F[field] | pos << 5 | (ident is None) << 12 | (ident or 0) << 13 | count << 24)
    def status(self):
        v = struct.unpack("<HHHBHHHH", self._ask(STATUS, b"", ASTATUS)[:15]); return dict(zip("tec rec vehicle_tec flags dropped injected events version".split(), v))
    def mark(self): return len(self.log)
    def wait(self, cond, start=0, limit=1.0):
        """first event from log position start on that fulfils cond"""
        end = time.time() + limit; k = start
        with self.cv:
            while True:
                while k < len(self.log):
                    if cond(self.log[k]): return self.log[k]
                    k += 1
                if time.time() > end or not self.cv.wait(max(0.0005, end - time.time())) and time.time() > end: return None
    # ---- raw recording of the bus, read by sigrok's decoder
    def record(self, base, limit=5):
        self.write(RECORD, 0); t = time.time()
        while not self.status()["flags"] & 2:
            if time.time() - t > limit: raise IOError("recording is not full (bus too quiet)")
            time.sleep(.02)
        self.rec.clear(); t = time.time()
        while len(self.rec) < 2048:
            if time.time() - t > 10: raise IOError("recording incomplete")
            a = next(k for k in range(2048) if k not in self.rec); self._out(READ, struct.pack("<HB", a, min(64, 2048 - a)), 0); end = time.time() + .05
            with self.cv:
                while a + min(64, 2048 - a) - 1 not in self.rec and time.time() < end: self.cv.wait(.01)
        runs = [struct.unpack("<H", self.rec[r][2 * k:2 * k + 2])[0] for r in range(2048) for k in range(8)]
        raw = b"".join(bytes([v >> 15]) * (v & 0x7FFF) for v in runs); k = raw.find(b"\1" * (50 * 11))            # 25 MHz; begin in a pause
        pathlib.Path(base).write_bytes(raw[k:]); return len(raw) / 25e6
