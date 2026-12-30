"""Outside judge: the CAN decoder of the sigrok project reads the recorded bus and must find exactly the frames that were sent.
   python sim/judge.py build/can      (reads .bin = one bus sample per 100 ns, .txt = sent frames in bus order)"""
import re, subprocess, sys


def decode(binfile, rate=10_000_000, channel=0, bitrate=500_000, sample=75):
    r = subprocess.run(["sigrok-cli", "-i", binfile, "-I", f"binary:numchannels=8:samplerate={rate}", "-P",
                        f"can:can_rx={channel}:nominal_bitrate={bitrate}:sample_point={sample}", "-A", "can"], capture_output=True, text=True, check=True).stdout
    F, cur, notes = [], None, []
    for line in r.splitlines():
        t = line.split(": ", 1)[1] if ": " in line else line
        if t.startswith("Start of frame"): cur = dict(ide=0, rtr=0, id=0, dlc=0, data=[], ack=False)
        elif cur is None: continue
        elif m := re.match(r"(Extended |Full )?[Ii]dentifier(?: extension)?.*?: (\d+) \(0x([0-9a-f]+)\)", t):
            if t.startswith("Full"): cur["ide"], cur["id"] = 1, int(m[3], 16)
            elif not t.startswith("Ext"): cur["id"] = int(m[3], 16)
        elif t.startswith("Remote transmission request: remote"): cur["rtr"] = 1
        elif m := re.match(r"Data length code: (\d+)", t): cur["dlc"] = int(m[1])
        elif m := re.match(r"Data byte \d+: 0x([0-9a-f]+)", t): cur["data"].append(int(m[1], 16))
        elif t.startswith("ACK slot: ACK"): cur["ack"] = True
        elif t.startswith("End of frame"): F.append(cur); cur = None
        elif re.search(r"error|invalid|must be", t, re.I): notes.append(t)
    return F, notes


if __name__ == "__main__":
    base = sys.argv[1]; F, notes = decode(base + ".bin")
    want = [(int(a), int(b), int(c, 16), int(d), bytes.fromhex(e)[:0 if int(b) else int(d)]) for a, b, c, d, e in (l.split() for l in open(base + ".txt"))]
    got = [(f["ide"], f["rtr"], f["id"], f["dlc"], bytes(f["data"])) for f in F if f["ack"]]
    bad = sum(a != b for a, b in zip(want, got)) + abs(len(want) - len(got))
    for a, b in list(zip(want, got))[:2000]:
        if a != b: print("first difference: sent", a, "decoded", b); break
    print(f"sigrok decoder: {len(got)} acknowledged frames decoded, {len(want)} sent, {bad} differences, complaints: {sorted(set(notes))[:3]}: {'PASS' if not bad else 'FAIL'}"); sys.exit(bool(bad))
