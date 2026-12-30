"""Records the CAN bus with the logic analyzer, lets sigrok's CAN decoder read it and checks every byte of every frame.
   python3 host/check_selftest.py [recordings] [channel]        analyzer: 0 = transmit line of node A, 1 = bus"""
import json, pathlib, re, subprocess, sys, time
root = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(root / "sim"))
from judge import decode
FS = 24_000_000; runs = int(sys.argv[1]) if len(sys.argv) > 1 else 3; ch = int(sys.argv[2]) if len(sys.argv) > 2 else 1
pat = lambda n: b"".join(((x) & 0xFFFF).to_bytes(2, "big") for x in (n, n ^ 0xA5C3, n + 0x1234, ~n))
tot = dict(frames=0, a=0, b=0, wrong=0, gaps=0, noack=0, notes=0, seconds=0.0)
for r in range(runs):
    f = root / "build/hw.bin"
    subprocess.run(["sigrok-cli", "-d", "fx2lafw", "--config", "samplerate=24m", "--samples", str(FS // 2), "-O", "binary", "-o", str(f)], check=True, timeout=60, capture_output=True)
    raw = f.read_bytes(); hi = raw.translate(bytes(b >> ch & 1 for b in range(256)))      # start after 11 recessive bits: a recording begins inside a frame
    f.write_bytes(raw[re.search(b"\x01{%d}" % (FS // 500_000 * 21 // 2), hi).start():])
    F, notes = decode(str(f), FS, ch); tot["notes"] += len(notes); tot["seconds"] += f.stat().st_size / FS; last = {}
    for k, x in enumerate(F):
        if not x["ack"]: tot["noack"] += 1; continue
        ide, d, l = x["ide"], bytes(x["data"]), x["dlc"]
        if l >= 2: n = int.from_bytes(d[:2], "big")
        elif ide in last: n = (last[ide] + 1) & 0xFFFF                 # one byte is not enough for the number: use the sequence
        else: continue
        want_id = ((0x100 | n & 255) << 18 | n) if ide else 0x100 | n & 255
        good = x["id"] == want_id and l == (n & 7) + 1 and d == pat(n)[:l] and not x["rtr"]
        tot["frames"] += 1; tot["b" if ide else "a"] += 1; tot["wrong"] += not good
        if good and ide in last and n != (last[ide] + 1) & 0xFFFF: tot["gaps"] += 1
        if good: last[ide] = n
        elif tot["wrong"] < 4: print("wrong:", x, "expected number", n)
tot["seconds"] = round(tot["seconds"], 2); tot["passed"] = tot["frames"] > 100 * runs and not (tot["wrong"] or tot["gaps"] or tot["notes"] or tot["noack"])
print(tot); (root / "results/selftest.json").write_text(json.dumps(dict(date=time.strftime("%Y-%m-%d %H:%M"), **tot), indent=1)); sys.exit(not tot["passed"])
