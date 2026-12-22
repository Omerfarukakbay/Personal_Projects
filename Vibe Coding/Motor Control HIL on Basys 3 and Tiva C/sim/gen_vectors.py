"""Builds the lockstep testbench stimulus and the expected replies from the Python model.

stim.txt    S <hex byte>   send a byte      R <n>  wait until n reply bytes have arrived
            W <n>          stay silent for n clocks
expect.txt  one expected reply byte per line (hex)
"""
import pathlib, random, struct, sys
root = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root / "host"))
from hil import protocol as P
from hil.params import *
from hil.plant import Plant

seed = int(sys.argv[1]) if len(sys.argv) > 1 else 1
periods = int(sys.argv[2]) if len(sys.argv) > 2 else 400
rnd = random.Random(seed)
out = root / "sim/vectors"; out.mkdir(exist_ok=True)
stim, exp = [], bytearray()
plant, seq = Plant(), 0
count = dict(step=0, resend=0, nak=0, badcrc=0, gap=0, write=0)

def send(b): stim.extend(f"S {x:02x}" for x in b)
def wait(): stim.append(f"R {len(exp)}")
def sense(): 
    pos, iadc, vbus, st = plant.sense()
    return P.frame(P.SENSE, seq, struct.pack("<HhHB", pos, iadc, vbus, st)) + \
           P.frame(P.TRUTH, seq, struct.pack("<iii", plant.i25, plant.w25, plant.theta32))

def write(name, val):
    send(P.frame(P.WRITE, seq, struct.pack("<Bi", REG[name], val)))
    val = ID_VALUE if name == "ID" else val
    exp.extend(P.frame(P.ACK, seq, struct.pack("<Bi", REG[name], val)))
    if name != "ID": plant.write(name, val)
    count["write"] += 1; wait()

def step(duty, en):
    global seq
    seq = (seq + 1) & 0xFFFF
    send(P.frame(P.STEP, seq, P.pack_step(duty, en)))
    plant.period(duty, 1 if en else 0); exp.extend(sense()); wait(); count["step"] += 1

write("ID", 0); write("CTRL", 1)
duty, en = 0, 1
for n in range(periods):
    if n % 40 == 0: duty = rnd.choice([0, 32767, -32768, -32767, rnd.randint(-32768, 32767)])
    if rnd.random() < 0.3: duty = max(-32768, min(32767, duty + rnd.randint(-3000, 3000)))
    if rnd.random() < 0.02: en ^= 1
    elif not en and rnd.random() < 0.2: en = 1
    r = rnd.random()
    if r < 0.03: write("ILOAD", amps_to_i25(rnd.uniform(-12, 12)))
    elif r < 0.05: write("ICOUL", amps_to_i25(rnd.uniform(0, 8)))
    elif r < 0.10: write("FAULT", rnd.choice([0, 0, 0, 1, 2, 4, 8, 15]))
    elif r < 0.13: write("NOISE", rnd.randint(0, 1))
    elif r < 0.15:
        for k, v in coeffs(Motor(R=rnd.uniform(.5, 2), J=rnd.uniform(1e-5, 6e-5), vbus=rnd.uniform(12, 30))).items():
            write(k, v)
    step(duty, en)
    r = rnd.random()
    if r < 0.05:                                   # duplicate frame: same answer, motor must not move
        send(P.frame(P.STEP, seq, P.pack_step(-duty // 2, en))); exp.extend(sense()); wait(); count["resend"] += 1
    elif r < 0.10:                                 # wrong sequence number: refused
        s = (seq + rnd.randint(2, 60000)) & 0xFFFF
        if s != seq:
            send(P.frame(P.STEP, s, P.pack_step(duty, en)))
            exp.extend(P.frame(P.NAK, s, struct.pack("<H", seq))); wait(); count["nak"] += 1
    elif r < 0.15:                                 # one flipped bit: silently dropped
        b = bytearray(P.frame(P.STEP, (seq + 1) & 0xFFFF, P.pack_step(duty, en)))
        k = rnd.randrange(3, len(b)); b[k] ^= 1 << rnd.randrange(8)
        send(b); stim.append("W 3000"); count["badcrc"] += 1
    elif r < 0.18:                                 # frame cut off in the middle, then silence
        b = P.frame(P.STEP, (seq + 1) & 0xFFFF, P.pack_step(duty, en))
        send(b[:rnd.randrange(1, len(b))]); stim.append("W 25000"); count["gap"] += 1
write("CTRL", 1); seq = 0
for d in (20000, 20000, 20000): step(d, 1)
(out / f"stim_{seed}.txt").write_text("\n".join(stim) + "\n")
(out / f"expect_{seed}.txt").write_text("".join(f"{b:02x}\n" for b in exp))
print(f"seed {seed}: {len(exp)} expected bytes, {count}")
