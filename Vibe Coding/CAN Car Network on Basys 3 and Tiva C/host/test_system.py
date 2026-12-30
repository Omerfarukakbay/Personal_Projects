"""Tests the real system: Tiva C (ECU) and Basys 3 (rest of the car) on one CAN bus. Judges that are not our own code:
udsoncan and python-can-isotp talk to the ECU, sigrok's decoder reads a raw recording of the bus.
   .venv/bin/python host/test_system.py [seconds of the endurance test]"""
import json, random, struct, sys, time, warnings
warnings.filterwarnings("ignore")
import isotp, udsoncan, logging
from udsoncan.client import Client
from udsoncan.connections import BaseConnection
from bus import *
from judge import decode
REQ, ANS, STAT, ENG, BRK = 0x7E0, 0x7E8, 0x2A0, 0x0C0, 0x1A0
fails, results = 0, []; logging.disable(logging.CRITICAL); rnd = random.Random(11)
def title(t): print(t)
def check(name, cond, info=""):
    global fails; cond = bool(cond); fails += not cond; results.append(dict(test=name, ok=cond, info=str(info))); print(f"  {'ok  ' if cond else 'FAIL'} {name}" + (f"  [{info}]" if info != "" else ""), flush=True)

class Conn(BaseConnection):
    """udsoncan -> python-can-isotp -> FPGA gateway -> real bus"""
    def __init__(self, b):
        super().__init__("ecu"); self.b = b; self.q = queue.Queue(); self.out = queue.Queue(); self.on = False; self.errors = []; b.subs.append(self.hear); self.bs, self.st = 8, 0
        self.new()
    def new(self, bs=8, st=0):
        self.t = isotp.TransportLayerLogic(rxfn=lambda timeout=0: self.q.get_nowait() if not self.q.empty() else None, txfn=lambda m: self.b.send(m.arbitration_id, bytes(m.data)),
            address=isotp.Address(isotp.AddressingMode.Normal_11bits, txid=REQ, rxid=ANS), error_handler=self.errors.append, params=dict(stmin=st, blocksize=bs, tx_padding=0xAA))
    def hear(self, e):
        if e.kind == "rx" and e.id == ANS: self.q.put(isotp.CanMessage(arbitration_id=ANS, dlc=e.dlc, data=e.data))
    def open(self): self.on = True; return self
    def close(self): self.on = False
    def is_open(self): return self.on
    def __enter__(self): return self
    def __exit__(self, *a): self.close()
    def empty_rxqueue(self):                                                # answers to requests that were sent without this connection
        while not self.q.empty(): self.q.get_nowait()
        while self.t.recv(): pass
    def specific_send(self, payload, timeout=None): self.t.send(payload); self.t.process()
    def specific_wait_frame(self, timeout=2):
        end = time.time() + (timeout or 2)
        while time.time() < end:
            self.t.process(); r = self.t.recv()
            if r: return bytes(r)
            time.sleep(.0002)
        raise udsoncan.exceptions.TimeoutException("no answer")

class Raw(udsoncan.DidCodec):
    def __init__(s, n): s.n = n
    def encode(s, v): return bytes(v)
    def decode(s, p): return bytes(p)
    def __len__(s): return s.n
def key(seed): s = int.from_bytes(seed, "big") ^ 0x5A3C96E1; return (((s << 7 | s >> 25) & 0xFFFFFFFF) + 0x1F2E3D4C & 0xFFFFFFFF).to_bytes(4, "big")
CFG = dict(udsoncan.configs.default_client_config, data_identifiers={i: Raw(n) for i, n in {0xF190: 17, 0xF195: 8, 0x100: 2, 0x101: 2, 0x200: 2, 0x110: 26, 0x111: 12, 0x999: 1}.items()},
           security_algo=lambda level, seed, params=None: key(seed), request_timeout=2, p2_timeout=1, use_server_timing=False)     # the PC may be slow; the 50 ms are checked with the FPGA's clock
def nrc(fn, *a):
    try: fn(*a); return 0
    except udsoncan.exceptions.NegativeResponseException as e: return e.response.code

def did(i): return c.read_data_by_identifier([i]).service_data.values[i]
def can_info():
    v = struct.unpack(">IIHHBB6H", did(0x110)); return dict(zip("received sent overrun bus_off tec rec stuff form ack bit1 bit0 crc".split(), v))
def dtcs(mask=0x0C): return {d.id: d.status for d in c.get_dtc_by_status_mask(mask).service_data.dtcs}
def quiet_clear(): time.sleep(.25); c.clear_dtc(0xFFFFFF)
def status(e): return dict(warning=e.data[0] & 1, speed_ok=e.data[0] >> 1 & 1, rpm_ok=e.data[0] >> 2 & 1, speed=int.from_bytes(e.data[1:3], "big"), limit=int.from_bytes(e.data[3:5], "big"), n=e.data[6])
def stat(): m = b.mark(); return status(b.wait(is_stat, m, .2))
is_stat = lambda e: e.kind == "rx" and e.id == STAT
def crc8(d):
    v = 0xFF
    for x in d:
        v ^= x
        for _ in range(8): v = (v << 1 ^ 0x1D if v & 0x80 else v << 1) & 0xFF
    return v ^ 0xFF
def stat_ok(ev):                          # every status message: CRC right, counter +1
    return all(e.data[7] == crc8(b"\xA2" + e.data[:7]) for e in ev) and all((y.data[6] - x.data[6]) & 15 == 1 for x, y in zip(ev, ev[1:]))

def t_link():
    title("Link between the two CAN controllers"); b.write(CTRL, VEHICLE); b.write(RPM, 2500); b.write(SPEED, 8000); a = can_info(); r0 = b.mark(); n = 0; t = time.time()
    while n < 6000:
        while b.status()["events"] and len([1 for e in b.log[r0:] if e.kind == "tx"]) < n - 20: time.sleep(.001)
        b.burst([(REQ, bytes([2, 0x3E, 0x80, *rnd.randbytes(5)])) for _ in range(30)]); n += 30
    time.sleep(.3); ev = b.log[r0:]; tx = [e for e in ev if e.kind == "tx"]; dt = tx[-1].t - tx[0].t; z = can_info(); veh = sum(e.kind == "rx" and e.id in (ENG, BRK) for e in ev)
    got = (z["received"] - a["received"]) & 0xFFFFFFFF; bits = sum(47 + 8 * e.dlc for e in ev if e.kind in ("rx", "tx"))
    late = [e for e in b.log[b.mark():]]
    check("6,000 frames in bursts: the ECU received every one", len(tx) == n and abs(got - (n + veh)) <= 4, f"{len(tx)} sent + {veh} from the car, ECU counted {got}, {n/dt:.0f} per second")
    check("no error on the bus, nothing overwritten", not [e for e in ev if e.kind == "error"] and z["overrun"] == a["overrun"], f"about {bits/dt/5000:.0f} % bus load")
    s = [e for e in ev if is_stat(e)]; check("status messages of the ECU: CRC right, none missing", stat_ok(s) and len(s) > 20, f"{len(s)} messages")

def t_sigrok():
    title("Raw recording of the bus, read by sigrok's decoder"); tot = bad = 0; notes = []; sec = 0
    for r in range(4):
        m = b.mark(); b.write(RECORD, 0); run = time.time() + 6
        while not b.status()["flags"] & 2 and time.time() < run: b.burst([(rnd.choice([REQ, 0x123, 0x7FF, 0x001, 0x555]), bytes([2, 0x3E, 0x80, *rnd.randbytes(5)])) for _ in range(10)]); time.sleep(.004)
        f = str(root / "build/bus.bin"); sec += read_recording(f); F_, no = decode(f, 25_000_000, 0); notes += no
        want = [(e.ext, e.id, e.dlc, e.data) for e in b.log[m:] if e.kind in ("rx", "tx")]; got = [(bool(x["ide"]), x["id"], x["dlc"], bytes(x["data"])) for x in F_ if x["ack"]]
        k = next((k for k in range(len(want)) if want[k:k + 5] == got[:5]), None)
        if k is None: bad += 1; continue
        d = sum(x != y for x, y in zip(want[k:], got)); tot += len(got); bad += d
    check(f"{tot} frames on the real wire decoded, compared with the FPGA's log", tot > 500 and bad == 0 and not notes, f"{bad} differences, {sec:.2f} s recorded")
def read_recording(f):
    b.rec.clear(); t = time.time()
    while len(b.rec) < 2048:
        a = next(k for k in range(2048) if k not in b.rec); n = min(64, 2048 - a); b._out(READ, struct.pack("<HB", a, n), 0); end = time.time() + .05
        with b.cv:
            while a + n - 1 not in b.rec and time.time() < end: b.cv.wait(.01)
        if time.time() - t > 15: raise IOError("recording incomplete")
    raw = b"".join(bytes([v >> 15]) * (v & 0x7FFF) for r in range(2048) for v in struct.unpack("<8H", b.rec[r])); k = raw.find(b"\1" * 550); pathlib.Path(f).write_bytes(raw[k:]); return len(raw) / 25e6

def t_uds():
    title("Diagnosis with udsoncan over the real bus"); b.write(VFAULT, 0); b.write(CTRL, VEHICLE); c.change_session(1); quiet_clear()
    check("vehicle number (17 bytes, several frames)", did(0xF190) == b"VIBE0CAN0ECU0LAB1"); check("software version", did(0xF195) == b"ECU 1.0 ")
    check("speed and engine values from the car", did(0x100) == struct.pack(">H", 8000) and did(0x101) == struct.pack(">H", 2500))
    check("unknown identifier 0x31, writing in the default session 0x7F", (nrc(c.read_data_by_identifier, [0x999]), nrc(c.write_data_by_identifier, 0x200, b"\0\x64")) == (0x31, 0x7F))
    c.change_session(3); check("writing while locked 0x33", nrc(c.write_data_by_identifier, 0x200, b"\0\x64") == 0x33); c.request_seed(1); check("wrong key 0x35", nrc(c.send_key, 2, b"\0\0\0\0") == 0x35)
    c.unlock_security_access(1); c.write_data_by_identifier(0x200, b"\0\x64"); check("limit written with the right key, used at once", did(0x200) == b"\0\x64" and stat()["limit"] == 100)
    check("limit out of range 0x31", (nrc(c.write_data_by_identifier, 0x200, b"\0\x09"), nrc(c.write_data_by_identifier, 0x200, b"\0\xFB")) == (0x31, 0x31))
    bad = 0
    for bs, st in ((8, 0), (0, 0), (1, 0), (2, 5), (4, 0xF5)):
        conn.new(bs, st)
        for _ in range(5): v = c.read_data_by_identifier([0xF190, 0x110, 0xF195]).service_data.values; bad += v[0xF190] != b"VIBE0CAN0ECU0LAB1" or v[0xF195] != b"ECU 1.0 "
    conn.new(); check("answers of 58 bytes with 5 flow control settings", bad == 0 and not conn.errors)
    ts = []
    for k in range(300):
        m = b.mark(); b.send(REQ, bytes([3, 0x22, 1, 0, 0, 0, 0, 0])); q = b.wait(lambda e: e.kind == "tx" and e.id == REQ, m); a = b.wait(lambda e: e.kind == "rx" and e.id == ANS, m); ts.append((a.t - q.t) * 1e3)
    conn.empty_rxqueue(); ts.sort(); check("300 requests: time from request to answer", ts[-1] < 50, f"middle {ts[150]:.2f} ms, longest {ts[-1]:.2f} ms, allowed 50 ms"); results[-1]["ms"] = [ts[0], ts[150], ts[-1]]

def t_app():
    title("The job of the ECU"); b.write(CTRL, VEHICLE); b.write(VFAULT, 0); c.change_session(3); c.unlock_security_access(1); c.write_data_by_identifier(0x200, struct.pack(">H", 100)); b.write(SPEED, 9000); time.sleep(.2); quiet_clear()
    s = stat(); check("90 km/h, limit 100: valid, no warning", (s["warning"], s["speed_ok"], s["rpm_ok"], s["speed"]) == (0, 1, 1, 9000)); seq = []
    for v in (10000, 10001, 9900, 9801, 9800, 9799, 10000): b.write(SPEED, v); time.sleep(.08); seq.append(stat()["warning"])
    check("warning above 100.00, off below 98.00 km/h", seq == [0, 1, 1, 1, 1, 0, 0], seq); ts = []
    for k in range(20):
        b.write(SPEED, 5000); time.sleep(.06 + rnd.random() * .02); m = b.mark(); b.write(SPEED, 15000)
        a = b.wait(lambda e: e.kind == "rx" and e.id == BRK and e.data[:2] == b"\x3a\x98", m); z = b.wait(lambda e: is_stat(e) and e.data[0] & 1, m); ts.append((z.t - a.t) * 1e3)
    check("time from the speed message to the warning on the bus", max(ts) < 21, f"longest {max(ts):.1f} ms, status is sent every 20 ms"); b.write(SPEED, 5000); time.sleep(.1)
    for bit, name, code, key_, limit in ((0, "engine messages missing", 0xC10000, "rpm_ok", 75), (1, "brake messages missing", 0xC12100, "speed_ok", 130), (2, "engine CRC wrong", 0xC40100, "rpm_ok", 60),
                                         (3, "brake CRC wrong", 0xC41500, "speed_ok", 90), (4, "engine counter stands still", 0xC40100, "rpm_ok", 60), (5, "brake counter stands still", 0xC41500, "speed_ok", 90)):
        quiet_clear(); pre = dtcs(); m = b.mark(); k = 0 if key_ == "rpm_ok" else 1; t0 = b.log[-1].t; b.write(VFAULT, 1 << bit); z = b.wait(lambda e: is_stat(e) and not status(e)[key_], m, 1); time.sleep(.35); d = dtcs(); s = stat()
        other = s["speed_ok" if key_ == "rpm_ok" else "rpm_ok"]; b.write(VFAULT, 0); time.sleep(.25); after, s2 = dtcs(), stat()
        ms_ = (z.t - t0) * 1e3 if z else -1
        check(f"{name}: value not trusted, right fault stored, other value still valid", not pre and z and ms_ < limit and list(d) == [code] and d[code].confirmed and other and s2[key_] and code in after and not after[code].test_failed, f"noticed after {ms_:.0f} ms")
    quiet_clear(); c.change_session(3); c.unlock_security_access(1); c.write_data_by_identifier(0x200, struct.pack(">H", 77)); b.write(VFAULT, 1); time.sleep(.4); b.write(VFAULT, 0); time.sleep(.2); r = struct.unpack(">H", did(0x111)[10:])[0]
    m = b.mark(); ok = c.ecu_reset(1).positive; t1 = b.log[-1].t; z = b.wait(lambda e: is_stat(e) and e.data[6] == 0 and e.t > t1, m, 1); time.sleep(.3)
    check("reset: back on the bus, limit and stored fault survive", ok and z and did(0x200) == struct.pack(">H", 77) and 0xC10000 in dtcs() and struct.unpack(">H", did(0x111)[10:])[0] == r + 1, f"first message {(z.t - t1) * 1e3:.0f} ms after the answer" if z else "")
    c.change_session(3); time.sleep(5.6); check("session ends after 5 s of silence", nrc(c.write_data_by_identifier, 0x200, b"\0\x64") == 0x7F)

def t_faults():
    title("Disturbed bits, exactly placed"); b.write(CTRL, VEHICLE); b.write(VFAULT, 0); b.write(SPEED, 5000); time.sleep(.3); quiet_clear()
    places = [("dlc", 1)] + [("data", k) for k in (0, 7, 20, 41, 63)] + [("crc", k) for k in (0, 7, 14)] + [("crc_del", 0), ("ack_del", 0)] + [("eof", k) for k in range(6)]
    a = can_info(); wrong = []; m0 = b.mark()
    for f, k in places:
        m = b.mark(); b.inject(f, k, STAT); h = b.wait(lambda e: e.kind == "hit", m, .2); time.sleep(.05); ev = b.log[m:]; er = [e for e in ev if e.kind == "error"]
        s = [e for e in ev if is_stat(e)]
        if not h or not er or not stat_ok(s) or len(s) < 2 or len(er) > 1: wrong.append((f, k, len(er), [e.data[6] for e in s]))
    s = [e for e in b.log[m0:] if is_stat(e)]; z = can_info()
    check(f"one inverted bit in {len(places)} places of the ECU's frame: noticed, repeated, nothing lost or doubled", not wrong and stat_ok(s), wrong or f"ECU counted {sum(z[x] - a[x] for x in ('stuff','form','ack','bit1','bit0','crc'))} errors")
    m = b.mark(); b.inject("eof", 6, STAT); h = b.wait(lambda e: e.kind == "hit", m, .2); time.sleep(.06); s = [e.data[6] for e in b.log[m:] if is_stat(e)]
    check("last bit of the frame: the sender repeats it, the receiver has it already (doubled, as the standard says)", h and any(x == y for x, y in zip(s, s[1:])), s)
    wrong = []; n0 = can_info()["received"]
    for f, k in places:
        time.sleep(.012); m = b.mark(); b.inject(f, k, REQ); b.send(REQ, bytes([3, 0x22, 1, 0, 0, 0, 0, 0])); time.sleep(.04); ev = b.log[m:]
        if sum(e.kind == "hit" for e in ev) != 1 or sum(e.kind == "rx" and e.id == ANS for e in ev) != 1: wrong.append((f, k, [(e.kind, hex(e.id)) for e in ev][:8]))
    conn.empty_rxqueue(); check(f"the same places in a request: answered exactly once", not wrong, wrong)
    time.sleep(1.2); quiet_clear(); title("A node that disturbs the bus switches itself off")
    for _ in range(60):
        if can_info()["tec"] == 0: break
        time.sleep(.2)
    a = can_info(); m = b.mark(); b.inject("data", 5, STAT, 255); time.sleep(.045); ev = b.log[m:]; h = [e for e in ev if e.kind == "hit"]; b.write(INJECT, 0); z = b.wait(is_stat, m, .5); time.sleep(.3); q = can_info(); d = dtcs()
    check("Tiva C: bus-off after exactly 32 errors, comes back alone, fault stored", a["tec"] == 0 and len(h) == 32 and z and q["bus_off"] == a["bus_off"] + 1 and list(d) == [0xC07300], f"{len(h)} errors in {(h[-1].t - h[0].t) * 1e3:.1f} ms, silent for {(z.t - h[-1].t) * 1e3:.0f} ms, counter before {a['tec']}, bus-off +{q['bus_off'] - a['bus_off']}, faults {[hex(x) for x in d]}")
    r = can_info()["received"]; check("other nodes were not affected", b.status()["vehicle_tec"] == 0); quiet_clear()
    for _ in range(300): b.send(0x123, b"\0")          # brings the gateway's own counter down to 0
    time.sleep(.2); t0 = b.status(); m = b.mark(); b.inject("data", 5, 0x456, 32); b.send(0x456, b"\x55" * 8); z = b.wait(lambda e: e.kind == "tx" and e.id == 0x456, m, 1); h = [e for e in b.log[m:] if e.kind == "hit"]; t1 = b.status()
    check("our controller: the same 32 errors, then sent after 128 x 11 free bits", t0["tec"] == 0 and len(h) == 32 and z and t1["tec"] == 0, f"{(h[-1].t - h[0].t) * 1e3:.1f} ms, silent for {(z.t - h[-1].t) * 1e3:.1f} ms" if z else t1)
    m = b.mark(); b.inject("data", 5, 0x456, 31); b.send(0x456, b"\x55" * 8); z = b.wait(lambda e: e.kind == "tx" and e.id == 0x456, m, 1); t1 = b.status(); check("31 errors are not enough: counter 248, then minus 1", z and t1["tec"] == 247 and not t1["flags"] & 1, t1["tec"])
    for _ in range(260): b.send(0x123, b"\0")
    title("Nobody else on the bus"); time.sleep(.5); a = can_info(); b.write(CTRL, SILENT); time.sleep(1); m = b.mark(); b.write(CTRL, VEHICLE); z = b.wait(is_stat, m, .2); q = can_info()
    check("without acknowledge the ECU keeps trying, but never switches itself off (counter stays at 128)", z and q["bus_off"] == a["bus_off"] and 100 <= q["tec"] <= 128 and q["ack"] != a["ack"], f"counter {q['tec']} just afterwards"); time.sleep(.5); quiet_clear()

def t_endurance(sec):
    title(f"Endurance: {sec} s of driving, diagnosis and random disturbances"); b.write(CTRL, VEHICLE | PROFILE); a = can_info(); m = b.mark(); s0 = b.status(); end = time.time() + sec; asks = hits = wrong = 0
    while time.time() < end:
        f, k = rnd.choice([("data", rnd.randrange(64)), ("crc", rnd.randrange(15)), ("eof", rnd.randrange(6)), ("ack_del", 0)]); b.inject(f, k, None, 1); hits += 1
        v = c.read_data_by_identifier([0xF190, 0x100, 0x101]).service_data.values; asks += 1; wrong += v[0xF190] != b"VIBE0CAN0ECU0LAB1"; time.sleep(rnd.random() * .03)
    b.write(INJECT, 0); time.sleep(.3); ev = b.log[m:]; s = [e for e in ev if is_stat(e)]; z = can_info(); fr = sum(e.kind in ("rx", "tx") for e in ev); inj = sum(e.kind == "hit" for e in ev)
    warn = all((status(e)["warning"] == 1) <= (status(e)["speed"] > 9000 - 0) for e in s)
    late, t0 = [], None
    for e in ev:
        if e.kind == "tx" and e.id == REQ and e.data[0] >> 4 == 0: t0 = e.t
        elif e.kind == "rx" and e.id == ANS and e.data[0] >> 4 in (0, 1) and t0 is not None: late.append((e.t - t0) * 1e3); t0 = None
    check("every request answered correctly, in time (FPGA clock)", wrong == 0 and len(late) >= asks - 1 and max(late) < 50, f"{asks} requests, longest {max(late):.2f} ms"); check("every status message arrived once and in order", stat_ok(s), f"{len(s)} messages")
    check("nothing lost on the way to the PC, no message overwritten, no bus-off", b.lost == 0 and b.status()["dropped"] == 0 and z["overrun"] == 0 and z["bus_off"] == a["bus_off"], f"{fr} frames, {inj} disturbed bits")
    d = dtcs(); check("no fault stored by mistake", not d, d); t = struct.unpack(">IHIH", did(0x111)); check("computing time of the ECU", t[2] < 80_000, f"interrupt at most {t[1] / 80:.1f} us, main loop at most {t[2] / 80:.0f} us")

if __name__ == "__main__":
    sec = int(sys.argv[1]) if len(sys.argv) > 1 else 30
    with Bus() as b:
        conn = Conn(b); b.write(CTRL, VEHICLE); b.write(VFAULT, 0); b.write(INJECT, 0); time.sleep(.3)
        with conn, Client(conn, config=CFG) as c:
            for t in (t_link, t_sigrok, t_uds, t_app, t_faults, lambda: t_endurance(sec)):
                try: t()
                except Exception as e: check(f"{getattr(t, '__name__', 'test')} stopped: {type(e).__name__}: {e}", False)
            b.write(INJECT, 0); b.write(VFAULT, 0)
            try: b.write(CTRL, VEHICLE); time.sleep(.3); c.change_session(3); c.unlock_security_access(1); c.write_data_by_identifier(0x200, struct.pack('>H', 130)); quiet_clear(); c.change_session(1)      # leave the ECU as it was
            except Exception as e: check(f'limit restored: {e}', False)
        print(f"serial link: {b.lost} events lost, {b.damaged} messages damaged")
    (root / "results").mkdir(exist_ok=True); (root / "results/system.json").write_text(json.dumps(dict(date=time.strftime("%Y-%m-%d %H:%M"), failed=fails, tests=results), indent=1))
    print("ALL PASS" if not fails else f"{fails} FAILED"); sys.exit(bool(fails))
