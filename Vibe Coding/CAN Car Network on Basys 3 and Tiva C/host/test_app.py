"""The application of the ECU (firmware/app.c, unmodified) on the PC: exact limits, one millisecond at a time."""
import ctypes as C, pathlib, random, subprocess, sys
root = pathlib.Path(__file__).resolve().parents[1]; so = root / "build/libapp.so"; so.parent.mkdir(exist_ok=True)
shim = root / "build/app_shim.c"; shim.write_text('''#include "app.h"
static app_t a; static uds_t u;
void init(int limit, uint32_t t) { app_init(&a, (uint16_t)limit, t); uds_init(&u, 0, 0, app_dtcs, APP_N_DTC, 1); }
void frame(int id, const uint8_t *d, int n, uint32_t t) { app_frame(&a, (uint16_t)id, d, (uint8_t)n, t); }
void check(int ok, uint32_t t) { app_check(&a, &u, ok, t); }
void status(uint8_t *o) { app_status(&a, o); }
int dtc(uint32_t c) { for (int k = 0; k < u.n_dtc; k++) if (u.dtc[k].code == c) return u.dtc[k].status; return -1; }
''')
subprocess.run(["gcc", "-std=c11", "-O1", "-g", "-Wall", "-Wextra", "-Werror", "-fsanitize=undefined", "-fno-sanitize-recover=all", "--coverage", "-shared", "-fPIC", "-I", str(root / "firmware"), str(root / "firmware/app.c"), str(root / "firmware/uds.c"), str(shim), "-o", str(so)], check=True, cwd=root / "build")
L = C.CDLL(str(so)); u32 = lambda v: C.c_uint32(v & 0xFFFFFFFF); fails = 0; n = {}
ENG, BRK = 0x0C0, 0x1A0; LOST_E, LOST_B, BAD_E, BAD_B = 0xC10000, 0xC12100, 0xC40100, 0xC41500
def check(name, ok, info=""):
    global fails; fails += not ok; print(f"  {'ok  ' if ok else 'FAIL'} {name}" + (f"  [{info}]" if info != "" else ""))
def crc8(d):                                    # written separately from the C code, table-free, bit by bit
    v = 0xFF
    for x in d:
        for k in range(7, -1, -1): b = (v >> 7) ^ (x >> k & 1); v = (v << 1 & 0xFF) ^ (0x1D if b else 0)
    return v ^ 0xFF
def put(i, v, t, step=1, bad=False, dlc=8): n[i] = (n.get(i, 0) + step) & 15; d = v.to_bytes(2, "big") + bytes(4) + bytes([n[i]]); d += bytes([crc8(bytes([i & 0xFF]) + d) ^ bad]); L.frame(i, d, dlc, u32(t))
def st(): b = C.create_string_buffer(8); L.status(b); b = b.raw; assert b[7] == crc8(b"\xA2" + b[:7]); return dict(warn=b[0] & 1, brk=b[0] >> 1 & 1, eng=b[0] >> 2 & 1, v=b[1] << 8 | b[2])
def run(t0, t1, speed=5000, eng=True, brk=True, ok=1):
    for t in range(t0, t1):
        if eng and t % 10 == 0: put(ENG, 2000, t)
        if brk and t % 20 == 5: put(BRK, speed, t)
        L.check(ok, u32(t))
check("CRC-8 SAE J1850 check value", crc8(b"123456789") == 0x4B)
L.init(100, u32(0)); [put(BRK, 5000, t) for t in (0, 20)]; a = st()["brk"]; put(BRK, 5000, 40); check("valid after three good messages, not after two", (a, st()["brk"]) == (0, 1))
L.init(100, u32(0)); run(0, 200); L.check(1, u32(200)); w = []
for v in (10000, 10001, 9800, 9799, 10001, 0): put(BRK, v, 200); L.check(1, u32(201)); w.append(st()["warn"])
check("warning from 100.01, off below 98.00 km/h", w == [0, 1, 1, 0, 1, 0], w)
for i, name, lim, code, key in ((ENG, "engine", 50, LOST_E, "eng"), (BRK, "brakes", 100, LOST_B, "brk")):
    L.init(100, u32(0)); run(0, 200); put(ENG, 2000, 200); put(BRK, 5000, 200); L.check(1, u32(200 + lim)); a = st()[key]; L.check(1, u32(200 + lim + 1)); check(f"{name}: {lim} ms without a message allowed, {lim + 1} not", (a, st()[key]) == (1, 0))
    L.init(100, u32(0)); run(0, 200); run(200, 600, eng=i != ENG, brk=i != BRK); d = {c: L.dtc(c) for c in (LOST_E, LOST_B, BAD_E, BAD_B)}; check(f"{name} missing: this fault confirmed and no other", d[code] == 0x0D and sum(d.values()) == 0x0D)
    run(600, 1000); check(f"{name} back: stored, but not present any more", L.dtc(code) == 0x0C and st()[key] == 1)
for what, kw in (("wrong CRC", dict(bad=True)), ("counter stands still", dict(step=0)), ("counter jumps by 3", dict(step=3)), ("too short", dict(dlc=7))):
    L.init(100, u32(0)); run(0, 200); r = []
    for k in range(3): put(BRK, 9000, 205 + 20 * k, **kw); L.check(1, u32(206 + 20 * k)); r.append((st()["brk"], st()["v"]))
    check(f"{what}: value kept twice, not trusted from the third time", r == [(1, 5000), (1, 5000), (0, 5000)], r)
L.init(100, u32(0)); run(0, 200); put(BRK, 6000, 205, step=2); check("one lost message is tolerated", st()["brk"] == 1 and st()["v"] == 6000)
L.init(100, u32(0)); run(0, 200, speed=15000); a = st()["warn"]; run(200, 1200, eng=False, brk=False, ok=0); s = st(); check("off the bus ourselves: nothing trusted, no warning, nobody blamed", a == 1 and (s["warn"], s["brk"], s["eng"]) == (0, 0, 0) and all(L.dtc(c) == 0 for c in (LOST_E, LOST_B, BAD_E, BAD_B)))
run(1200, 1400); check("back on the bus: valid again, still no fault", st()["brk"] == 1 and all(L.dtc(c) == 0 for c in (LOST_E, LOST_B)))
T = 2**32 - 100; L.init(100, u32(T)); run(T, T + 400); check("clock overflow after 49 days", st()["brk"] == 1 and st()["eng"] == 1 and L.dtc(LOST_E) == 0 and L.dtc(LOST_B) == 0)
rnd = random.Random(4); L.init(100, u32(0))
for t in range(200_000): L.frame(rnd.choice((ENG, BRK, 0x123)), rnd.randbytes(8), rnd.randint(0, 8), u32(t)); L.check(1, u32(t))
check("200,000 random messages: no crash, value never trusted", st()["brk"] == 0 and st()["eng"] == 0)
print("ALL PASS" if not fails else f"{fails} FAILED"); sys.exit(bool(fails))
