"""Runs the motor over the direct link while the logic analyzer listens (host/logic.py lists the cables).
First a steady run at 200 rad/s with 2 A load, then a run in which the encoder is cut."""
import json, sys, threading, time
import numpy as np
import logic
from logic import FS, analyse, capture, edges, pulses
from run_direct import *


def main():
    fpga, tiva = Fpga(), Tiva(); R = {}; fpga.write("USB_MODE", 0)
    for name in ("steady", "encoder_cut"):
        prepare(fpga, tiva, Motor()); tiva.param("TARGET", 200.0); tiva.param("ENABLE", 1)
        with KeepAlive(tiva):
            time.sleep(.3); fpga.write("ILOAD", A(2)); time.sleep(.3)
            box = []; th = threading.Thread(target=lambda: box.append(capture())); th.start()
            if name == "encoder_cut": time.sleep(0.2 if len(sys.argv) < 2 else float(sys.argv[1])); fpga.write("FAULT", F_ENC_FREEZE)
            th.join(); time.sleep(.05); st = fpga.status()
        d = np.fromfile(box[0], np.uint8); r = analyse(d); print(name); [print(f"   {k:32s}{v}") for k, v in r.items()]
        if name == "encoder_cut":
            rf, _ = edges(d, 6); _, fe = edges(d, 4); _, fp = edges(d, 0)
            if len(rf) and len(fe):
                sm = edges(d, 2)[0]; first = sm[sm <= rf[0]][-1]
                r["fault_flag_to_bridge_off_us"] = round((fe[0] - rf[0]) / FS * 1e6, 2); r["sample_to_bridge_off_us"] = round((fe[0] - first) / FS * 1e6, 2)
                r["pwm_edges_after_bridge_off"] = int((fp > fe[0] + 50e-6 * FS).sum())
                print("   ", {k: r[k] for k in ("fault_flag_to_bridge_off_us", "sample_to_bridge_off_us", "pwm_edges_after_bridge_off")}, "FPGA stopwatch", st["react"] / 10, "ms")
                a = max(0, rf[0] - int(400e-6 * FS)); np.savez_compressed(out / "logic_fault.npz", d=d[a:a + int(700e-6 * FS)], start=a)
            else: print("    the fault was not inside the capture")
        else: np.savez_compressed(out / "logic_steady.npz", d=d[:int(2.5e-3 * FS)])
        R[name] = r
        tiva.param("ENABLE", 0); fpga.write("FAULT", 0); fpga.write("ILOAD", 0)
    conv = lambda x: x.item() if hasattr(x, "item") else str(x)
    (out / "logic.json").write_text(json.dumps(dict(date=time.strftime("%Y-%m-%d %H:%M"), **R), indent=1, default=conv))


if __name__ == "__main__": main()
