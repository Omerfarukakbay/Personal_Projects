"""Tests the C code of the control unit on the PC. The other side is not our own code: python-can-isotp and udsoncan."""
import ctypes as C, logging, pathlib, queue, random, subprocess, sys, threading, time
import isotp, udsoncan
from udsoncan.client import Client
from udsoncan.connections import BaseConnection
root = pathlib.Path(__file__).resolve().parents[1]; so = root / "build/libecu.so"; so.parent.mkdir(exist_ok=True)
subprocess.run(["gcc", "-std=c11", "-O1", "-g", "-Wall", "-Wextra", "-Werror", "-fsanitize=undefined", "-fno-sanitize-recover=all", "--coverage", "-shared", "-fPIC", "-I", str(root / "firmware"),
                *(str(root / p) for p in ("firmware/isotp.c", "firmware/uds.c", "host/ecu_shim.c")), "-o", str(so)], check=True, cwd=root / "build")
L = C.CDLL(str(so)); L.ecu_key.restype = C.c_uint32
u32 = lambda v: C.c_uint32(v & 0xFFFFFFFF)
ms = lambda: int(time.perf_counter() * 1000)
fails = 0; logging.disable(logging.CRITICAL)
def check(name, cond, info=""):
    global fails; fails += not cond; print(f"  {'ok  ' if cond else 'FAIL'} {name}" + (f"  {info}" if info and not cond else ""))
def out():
    b = C.create_string_buffer(8); return b.raw if L.ecu_out(b) else None

class Peer:
    """python-can-isotp on the other end of a perfect bus"""
    def __init__(self, uds=False, bs=8, st=0, ebs=8, est=0):
        self.q = queue.Queue(); self.uds = uds; L.ecu_init(ebs, est); self.errors = []
        self.t = isotp.TransportLayerLogic(rxfn=self.rx, txfn=self.tx, address=isotp.Address(isotp.AddressingMode.Normal_11bits, txid=0x7E0, rxid=0x7E8), error_handler=self.errors.append,
                                           params=dict(stmin=st, blocksize=bs, tx_padding=0xAA, max_frame_size=4095))
    def rx(self, timeout=0): return isotp.CanMessage(arbitration_id=0x7E8, dlc=8, data=self.q.get_nowait()) if not self.q.empty() else None
    def tx(self, m):
        L.ecu_frame(bytes(m.data), len(m.data), u32(ms())); self.serve() if self.uds else None      # like the main loop: after every frame
    def serve(self):
        L.ecu_poll(u32(ms()), int(self.uds))
        while (f := out()): self.q.put(f)
    def pump(self):
        self.t.process(); self.serve()
    def run(self, cond, limit=4.0):
        t = time.time()
        while time.time() - t < limit:
            self.pump(); r = cond()
            if r is not None and r is not False: return r
        return None

def tp_recv():
    b = C.create_string_buffer(512); n = L.tp_recv(b); return b.raw[:n] if n >= 0 else None

def test_transport():
    print("Transport against python-can-isotp"); rnd = random.Random(5); bad = 0; n = 0
    for bs, st, ebs, est in ((8, 0, 8, 0), (0, 0, 0, 0), (1, 0, 1, 0), (3, 1, 5, 1), (15, 0xF3, 4, 0)):
        p = Peer(bs=bs, st=st, ebs=ebs, est=est)
        for size in [1, 6, 7, 8, 9, 12, 13, 14, 62, 63, 64, 111, 112, 113, 511, 512] + [rnd.randint(1, 512) for _ in range(8)]:
            d = rnd.randbytes(size); p.t.send(d); got = p.run(tp_recv); bad += got != d
            d = rnd.randbytes(size); L.tp_send(d, size, u32(ms())); got = p.run(lambda: p.t.recv()); bad += got is None or bytes(got) != d; n += 2
        bad += len(p.errors)
    check(f"{n} messages of 1 to 512 bytes in both directions, 5 flow control settings", bad == 0, f"{bad} wrong")

def test_transport_errors():
    print("Transport, faults"); f = lambda *b: L.ecu_frame(bytes(b).ljust(8, b"\0"), 8, u32(f.now)); f.now = 0
    L.ecu_init(8, 0); f(0x10, 20, *range(6)); L.ecu_poll(u32(0), 0); check("first frame is answered with flow control", out()[:3] == b"\x30\x08\x00")
    f(0x22, *range(7)); check("wrong sequence number ends the message", L.tp_error() == 3); f(0x21, *range(7)); check("nothing is delivered after that", tp_recv() is None)
    f(0x10, 20, *range(6)); L.ecu_poll(u32(0), 0); out(); L.ecu_poll(u32(1000), 0); check("1000 ms without the next frame is allowed", L.tp_error() == 0); L.ecu_poll(u32(1001), 0); check("1001 ms is a timeout", L.tp_error() == 2)
    f(0x12, 0x01, *range(6)); L.ecu_poll(u32(0), 0); check("a message that is too long is refused (overflow)", out()[:1] == b"\x32")
    f(0x05, 1, 2, 3, 4, 5); f(0x02, 9, 9); check("an unread message is not overwritten", tp_recv() == b"\1\2\3\4\5")
    for frame, name in ((b"\x00", "length 0"), (b"\x08" + bytes(7), "length 8"), (b"\x21" + bytes(7), "unexpected consecutive frame"), (b"\x30\x00\x00", "unexpected flow control"), (b"\x70", "unknown type"), (b"\x05\x01", "shorter than announced")):
        L.ecu_frame(frame, len(frame), u32(0)); check(f"ignored: {name}", tp_recv() is None)
    L.ecu_init(8, 0); L.tp_send(bytes(20), 20, u32(0)); out(); L.ecu_poll(u32(1001), 0); check("no flow control: timeout", L.tp_error() == 1 and not L.tp_busy())
    L.tp_send(bytes(20), 20, u32(0)); out(); f(0x32, 0, 0); check("other side reports overflow", L.tp_error() == 4 and not L.tp_busy())
    L.tp_send(bytes(20), 20, u32(0)); out(); [f(0x31, 0, 0) for _ in range(10)]; a = L.tp_error(); f(0x31, 0, 0); check("at most 10 wait frames", a == 0 and L.tp_error() == 6)
    L.tp_send(bytes(20), 20, u32(0)); out(); f(0x35, 0, 0); check("invalid flow status", L.tp_error() == 5)
    check("empty and too long messages are refused", L.tp_send(b"", 0, u32(0)) == 2 and L.tp_send(bytes(513), 513, u32(0)) == 2)
    L.ecu_space(1); L.tp_send(bytes(20), 20, u32(0)); check("busy while sending", L.tp_send(b"1", 1, u32(0)) == 1); out(); f(0x30, 0, 0); L.ecu_poll(u32(0), 0); a = out(); L.ecu_space(-1); L.ecu_poll(u32(0), 0); check("no free mailbox: tries again, order kept", a is None and out()[0] == 0x21 and out()[0] == 0x22)
    top = 0xFFFFFF00; f.now = top; L.ecu_init(8, 0); f(0x10, 20, *range(6)); L.ecu_poll(u32(top), 0); out(); f.now = top + 0x200; f(0x21, *range(7)); f(0x22, *range(7)); check("clock overflow after 49 days", tp_recv() is not None and L.tp_error() == 0)

class Conn(BaseConnection):
    def __init__(self): super().__init__("ecu"); self.p = Peer(uds=True); self.run_ = False; self.lock = threading.Lock()
    def open(self):
        self.run_ = True; self.th = threading.Thread(target=self.loop, daemon=True); self.th.start(); return self
    def loop(self):
        while self.run_:
            with self.lock: self.p.pump()
            time.sleep(0)
    def close(self): self.run_ = False; self.th.join()
    def is_open(self): return self.run_
    def __enter__(self): return self
    def __exit__(self, *a): self.close()
    def empty_rxqueue(self):
        with self.lock:
            while self.p.t.recv(): pass
    def specific_send(self, payload, timeout=None):
        with self.lock: self.p.t.send(payload)
    def specific_wait_frame(self, timeout=2):
        t = time.time()
        while time.time() - t < (timeout or 2):
            with self.lock: r = self.p.t.recv()
            if r: return bytes(r)
            time.sleep(.0005)
        raise udsoncan.exceptions.TimeoutException("no answer")

def nrc(fn, *a, **k):
    try: fn(*a, **k); return 0
    except udsoncan.exceptions.NegativeResponseException as e: return e.response.code

def test_uds():
    print("Diagnosis against udsoncan")
    class Raw(udsoncan.DidCodec):
        def __init__(s, n): s.n = n
        def encode(s, v): return bytes(v)
        def decode(s, p): return bytes(p)
        def __len__(s): return s.n
    cfg = dict(udsoncan.configs.default_client_config, data_identifiers={0xF190: Raw(17), 0x0100: Raw(2), 0x0200: Raw(2), 0x0300: Raw(4), 0x0999: Raw(1)},
               security_algo=lambda level, seed, params=None: L.ecu_key(int.from_bytes(seed, "big")).to_bytes(4, "big"), request_timeout=2, p2_timeout=1, exception_on_negative_response=True)
    with Conn().open() as conn, Client(conn, config=cfg) as c:
        v = c.read_data_by_identifier([0xF190]).service_data.values; check("read the vehicle number (17 bytes, several frames)", v[0xF190] == b"VIBE0CAN0ECU0LAB1")
        v = c.read_data_by_identifier([0x0100, 0x0200]).service_data.values; check("read two values at once", v[0x0100] == b"\x07\x76" and v[0x0200] == b"\x01\x2c")
        check("unknown identifier: 0x31", nrc(c.read_data_by_identifier, [0x0999]) == 0x31)
        check("protected identifier: 0x33", nrc(c.read_data_by_identifier, [0x0300]) == 0x33)
        check("writing in the default session: 0x7F", nrc(c.write_data_by_identifier, 0x0200, b"\0\x64") == 0x7F)
        r = c.change_session(3); check("extended session with timing", abs(r.service_data.p2_server_max - .05) < 1e-6 and abs(r.service_data.p2_star_server_max - 5) < 1e-6)
        check("writing while locked: 0x33", nrc(c.write_data_by_identifier, 0x0200, b"\0\x64") == 0x33)
        check("wrong key: 0x35", (c.request_seed(1), nrc(c.send_key, 2, b"\0\0\0\0"))[1] == 0x35); check("key without a new seed: 0x24", nrc(c.send_key, 2, b"\0\0\0\0") == 0x24)
        c.unlock_security_access(1); check("unlocked with the right key", c.read_data_by_identifier([0x0300]).service_data.values[0x0300] == b"BBBB")
        c.write_data_by_identifier(0x0200, b"\0\x64"); check("write a value and read it back", c.read_data_by_identifier([0x0200]).service_data.values[0x0200] == b"\0\x64")
        check("value out of range: 0x31", nrc(c.write_data_by_identifier, 0x0200, b"\x01\x91") == 0x31)
        c.tester_present()
        with c.suppress_positive_response: c.tester_present()
        check("suppressed answer: next request still works", c.read_data_by_identifier([0x0100]).positive)
        check("no fault stored at first", len(c.get_dtc_by_status_mask(0xFF).service_data.dtcs) == 0)
        for k in range(3):
            L.ecu_fault(0xC10000, 1)
            d = c.get_dtc_by_status_mask(0xFF).service_data.dtcs[0]; ok = d.status.confirmed == (k == 2) and d.status.test_failed
            if not ok: break
        check("a fault is confirmed by the third failed check", ok and d.id == 0xC10000)
        L.ecu_fault(0xC10000, 0); d = c.get_dtc_by_status_mask(0x08).service_data.dtcs; check("it stays stored when the fault is gone", len(d) == 1 and not d[0].status.test_failed)
        check("number of faults", c.get_number_of_dtc_by_status_mask(0x08).service_data.dtc_count == 1)
        check("clearing an unknown fault: 0x31", nrc(c.clear_dtc, 0x123456) == 0x31); c.clear_dtc(0xFFFFFF); check("faults cleared", len(c.get_dtc_by_status_mask(0xFF).service_data.dtcs) == 0)
        check("reset is confirmed", c.ecu_reset(1).positive); check("session unsupported: 0x12", nrc(c.change_session, 2) == 0x12)
        c.change_session(3)
        for _ in range(2): c.request_seed(1); a = nrc(c.send_key, 2, b"\0\0\0\0")
        c.request_seed(1); b = nrc(c.send_key, 2, b"\0\0\0\0"); check("third wrong key locks: 0x36, then 0x37", (a, b, nrc(c.request_seed, 1)) == (0x35, 0x36, 0x37), (a, b))

def test_uds_raw():
    print("Diagnosis, time and random data"); o = C.create_string_buffer(256)
    def ask(r, t): n = L.ecu_raw(bytes(r), len(r), o, u32(t)); return o.raw[:n]
    L.ecu_init(8, 0); ask([0x10, 3], 0); ask([0x3E, 0x80], 4000); L.ecu_poll(u32(9000), 1); a = L.ecu_session(); L.ecu_poll(u32(9001), 1); check("session ends 5 s after the last request, not earlier", (a, L.ecu_session()) == (3, 1))
    check("suppressed answers are silent, errors are not", ask([0x3E, 0x80], 0) == b"" and ask([0x3E, 0x81], 0) == b"\x7f\x3e\x12")
    L.ecu_init(8, 0); a = [ask(r, 0)[:3].hex() for r in ([0x10], [0x11], [0x11, 2], [0x14, 1], [0x19], [0x19, 9, 1], [0x19, 2], [0x22, 1], [0x3E], [0x99, 1])]
    check("wrong lengths and unknown services", a == ["7f1013", "7f1113", "7f1112", "7f1413", "7f1913", "7f1912", "7f1913", "7f2213", "7f3e13", "7f9911"], a)
    ask([0x10, 3], 0); a = [ask(r, 0)[:3].hex() for r in ([0x2E, 1], [0x2E, 1, 0, 5], [0x2E, 2, 0, 5], [0x27], [0x27, 1, 1], [0x27, 2, 1], [0x27, 5])]
    check("wrong lengths in the extended session", a == ["7f2e13", "7f2e31", "7f2e13", "7f2713", "7f2713", "7f2713", "7f2712"], a)
    s0 = ask([0x27, 1], 0)[2:]; ask([0x27, 2, *L.ecu_key(int.from_bytes(s0, "big")).to_bytes(4, "big")], 0); check("seed is 0 when already unlocked", ask([0x27, 1], 0) == bytes([0x67, 1, 0, 0, 0, 0]))
    check("answer that would be too long: 0x14", ask([0x22] + [0xF1, 0x90] * 14, 0) == b"\x7f\x22\x14")
    for t in range(3): ask([0x10, 3], 0); ask([0x27, 1], 0); a = ask([0x27, 2, 0, 0, 0, 0], 100)
    check("lock ends after 10 s, then one attempt", (ask([0x27, 1], 10099)[:3], ask([0x10, 3], 10100)[:1], ask([0x27, 1], 10100)[:2], ask([0x27, 2, 0, 0, 0, 0], 10100)) == (b"\x7f\x27\x7f", b"\x50", b"\x67\x01", b"\x7f\x27\x36"))
    rnd = random.Random(9); worst = 0; sids = [0x10, 0x11, 0x14, 0x19, 0x22, 0x27, 0x2E, 0x3E]
    for k in range(200_000):
        r = bytes([rnd.choice(sids) if rnd.random() < .9 else rnd.randrange(256)]) + rnd.randbytes(rnd.choice((0, 1, 2, 3, 4, 5, 8, 30, 255))); a = ask(r, k * 3); worst = max(worst, len(a))
        if a and not (a[0] == r[0] + 0x40 or a[:2] == bytes([0x7F, r[0]])): check("answer belongs to the request", False, r.hex()); return
    check(f"200,000 random requests: no crash, no undefined behaviour, longest answer {worst} bytes", worst <= 256)
    for k in range(200_000): L.ecu_frame(rnd.randbytes(8), rnd.randint(1, 8), u32(k)); L.ecu_poll(u32(k), 1); out()
    check("200,000 random CAN frames: no crash, no undefined behaviour", True)

if __name__ == "__main__":
    for t in (test_transport, test_transport_errors, test_uds, test_uds_raw): t()
    print("ALL PASS" if not fails else f"{fails} FAILED"); L.__gcov_dump() if hasattr(L, "__gcov_dump") else None; sys.exit(bool(fails))
