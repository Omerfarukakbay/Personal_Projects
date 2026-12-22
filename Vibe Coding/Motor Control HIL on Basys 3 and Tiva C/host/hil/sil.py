"""Software-in-the-loop: the unmodified firmware/control.c, compiled for this PC."""
import ctypes as C, pathlib, subprocess, struct

ROOT = pathlib.Path(__file__).resolve().parents[2]
PARAMS = ["RESET", "ENABLE", "CLEAR", "MODE", "TARGET", "KP_I", "KI_I", "KP_W", "KI_W", "KP_POS",
          "I_MAX", "W_MAX", "ACC_MAX", "HW_MODE"]
STATES = ["IDLE", "CALIB", "RUN", "FAULT"]
FAULTS = ["OVERCURRENT", "ENCODER", "SENSOR", "STALL", "UNDERVOLT", "OVERSPEED", "CALIB", "LINK"]


def fault_names(f):
    return "+".join(n for k, n in enumerate(FAULTS) if f >> k & 1) or "none"


def f32(x):
    return struct.unpack("<f", struct.pack("<f", x))[0]


def build():
    so = ROOT / "build/libcontrol.so"
    src = ROOT / "firmware/control.c"
    shim = ROOT / "host/hil/sil_shim.c"
    if not so.exists() or so.stat().st_mtime < max(p.stat().st_mtime for p in (src, shim, src.with_suffix(".h"))):
        so.parent.mkdir(exist_ok=True)
        subprocess.run(["gcc", "-std=c11", "-O2", "-Wall", "-Wextra", "-Werror", "-ffp-contract=off", "-fno-math-errno",
                        "-shared", "-fPIC", "-I", str(src.parent), str(src), str(shim), "-o", str(so), "-lm"], check=True)
    return so


class Telem(C.Structure):
    _fields_ = [("duty", C.c_int16), ("enable", C.c_uint8), ("state", C.c_uint8), ("faults", C.c_uint8),
                ("w", C.c_float), ("i_ref", C.c_float), ("w_ref", C.c_float)]


class Controller:
    """Same interface as the Tiva C: param() and step()."""
    def __init__(self):
        self.lib = C.CDLL(str(build()))
        self.lib.sil_step.argtypes = [C.c_uint16, C.c_int16, C.c_uint16, C.POINTER(Telem)]
        self.lib.sil_param.argtypes = [C.c_int, C.c_float]
        self.param("RESET", 0)

    def param(self, name, value):
        if not self.lib.sil_param(PARAMS.index(name), value):
            raise ValueError(f"{name}={value} rejected")

    def step(self, sense):
        t = Telem()
        self.lib.sil_step(sense[0], sense[1], sense[2], C.byref(t))
        return t
