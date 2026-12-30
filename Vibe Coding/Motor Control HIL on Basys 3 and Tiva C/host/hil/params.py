"""Motor parameters (SI units) and their conversion to the FPGA's fixed-point coefficients.

State formats inside the FPGA (all signed two's complement):
    i48   current,  full scale 2^47 = 64 A       (i25 = i48 >> 23)
    w48   speed,    full scale 2^47 = 1024 rad/s (w25 = w48 >> 23)
    th56  position, encoder counts with 40 fractional bits, wraps at 2^16 counts
"""
from dataclasses import dataclass, replace
import math

DT = 1e-6            # plant step: 1 us
I_FS = 64.0          # A
W_FS = 1024.0        # rad/s
CPR = 4096           # encoder counts per revolution (1024 lines x4)
STEPS_PER_PERIOD = 100        # plant steps per control period
T_CTRL = DT * STEPS_PER_PERIOD  # 100 us -> 10 kHz control
CNT_TO_RAD = 2 * math.pi / CPR
ADC_LSB_A = 32.0 / 2048       # 12-bit ADC, +-32 A
VBUS_LSB = 1.0 / 1000         # bus voltage is reported in mV


@dataclass(frozen=True)
class Motor:
    R: float = 1.0        # ohm
    L: float = 0.5e-3     # H
    K: float = 0.05       # V s/rad = N m/A
    J: float = 2.0e-5     # kg m^2
    B: float = 1.0e-6     # N m s/rad
    Tc: float = 5.0e-3    # N m, Coulomb friction
    vbus: float = 24.0    # V

    def but(self, **kw):
        return replace(self, **kw)


# register address of each coefficient in the FPGA
REG = dict(CTRL=0x00, KV=0x01, KR=0x02, KE=0x03, KT=0x04, KB=0x05, KTH=0x06,
           ILOAD=0x07, ICOUL=0x08, VBUS=0x09, FAULT=0x0A, NOISE=0x0B, ID=0x0F, TRACE=0x10, EV_AT=0x11, EV_VALUE=0x12, USB_MODE=0x13)
ID_VALUE = 0x48494C32  # "HIL2"

# FPGA fault-injection bits
F_ENC_FREEZE, F_ENC_A_STUCK, F_ADC_ZERO, F_ADC_OFFSET = 1, 2, 4, 8


def amps_to_i25(a):
    return int(round(a / I_FS * 2**24))


def coeffs(m: Motor):
    """Fixed-point coefficients. Every product is 25x18 bits -> one DSP48E1."""
    c = dict(
        KV=round(DT / m.L * m.vbus / 100 / I_FS * 2**47 / 2**16),
        KR=round(DT / m.L * m.R * 2**23),
        KE=round(DT / m.L * m.K * W_FS / I_FS * 2**23),
        KT=round(DT / m.J * m.K * I_FS / W_FS * 2**28),
        KB=round(DT / m.J * m.B * 2**28),
        KTH=round(W_FS * DT / CNT_TO_RAD * 2**40 / 2**24),
        ICOUL=amps_to_i25(m.Tc / m.K),
        VBUS=round(m.vbus / VBUS_LSB),
    )
    for k in ("KV", "KR", "KE", "KT", "KB", "KTH"):
        if not 0 <= c[k] < 2**17:
            raise ValueError(f"{k}={c[k]} does not fit the 18-bit DSP port")
    return c
