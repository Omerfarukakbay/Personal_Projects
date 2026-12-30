"""Monitor clip: tonight's hardware recordings (results/direct_*.npz) drawn by the real Verilog of the VGA scope, slowed down.
Result: video/material/scope.mp4 and docs/images/monitor.png"""
import pathlib, subprocess, sys, tempfile
import numpy as np
root = pathlib.Path(__file__).resolve().parents[1]; SLOW = 20
W = lambda w: int(round(w / 1024 * 2**24)); I = lambda i: int(round(i / 64 * 2**24))
P = {"free": (640, 480), "0": (70, 570), "4": (70, 586), "6": (330, 586)}
def seq(name, t_ev, brk, sw, fault, label):
    L = np.load(root / f"results/direct_{name}.npz"); n = len(L["w"]); off = np.where(L["enable"] == 0)[0]; off = off[0] if len(off) else n
    th = np.unwrap(L["pos"].astype(float), period=65536) / 4096 * 1024 / 16
    for k in range(n):
        dead = k >= off; ev = k >= t_ev; m = min(1, max(0, (k - t_ev + 250) / 250)); a, b = np.array(P["free"]), np.array(P[label]); x, y = (a + (b - a) * m).astype(int)
        yield W(L["w"][k]), I(L["i"][k]), int(th[k]) & 1023, int(L["duty"][k] * 100), int(L["enable"][k]), 3 if dead else 2, 1, fault if dead else 0, int(ev and brk), \
              min(k, off) - t_ev if (ev and brk) else 0, (1 << sw if ev else 0) | 0x000, x, y
rows = [*seq("speed", 1100, 0, 6, 0, "6"), *seq("enc_freeze", 800, 1, 0, 2, "0"), *list(seq("stall", 800, 1, 4, 8, "4"))[:3900]]
inp = "\n".join(" ".join(map(str, r)) for r in rows).encode(); oss = root / ".tools/oss/oss-cad-suite/bin/verilator"
with tempfile.TemporaryDirectory() as o:
    subprocess.run([str(oss) if oss.exists() else "verilator", "--cc", "--exe", "--build", "-O3", "-CFLAGS", "-O3", "-Wno-fatal", "-Wno-lint", "-Wno-style", f"-I{root}/rtl", "--top-module", "vga_scope",
                    "-Mdir", o, str(root / "rtl/vga_scope.v"), str(root / "sim/scope_movie.cpp")], check=True, capture_output=True, cwd=root)
    p = subprocess.Popen([o + "/Vvga_scope", str(SLOW), "2"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, cwd=root)
    e = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "800x600", "-r", "36.1", "-i", "-", "-c:v", "libx264", "-crf", "16", "-pix_fmt", "yuv444p", "-r", "30",
                          str(root / "video/material/scope.mp4")], stdin=p.stdout)
    p.stdin.write(inp); p.stdin.close(); e.wait(); p.wait()
