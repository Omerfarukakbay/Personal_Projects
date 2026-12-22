"""Bit-exact Python model of the FPGA motor (rtl/plant.v, pwm_gen.v, sensors in hil_core.v).

Integer arithmetic only. Python's >> floors, exactly like Verilog's >>>.
"""
from .params import (Motor, coeffs, F_ENC_FREEZE, F_ENC_A_STUCK, F_ADC_ZERO, F_ADC_OFFSET,
                     STEPS_PER_PERIOD, REG)

M48 = (1 << 47) - 1
CLK_PER_STEP = 100
PWM_HALF = 2500          # clocks from valley to peak: 20 kHz centre-aligned at 100 MHz
ADC_OFFSET_CODES = 96    # injected offset: 1.5 A


def sat48(x):
    return M48 if x > M48 else (-M48 - 1 if x < -M48 - 1 else x)


def wrap(x, bits):
    x &= (1 << bits) - 1
    return x - (1 << bits) if x >> (bits - 1) else x


def compare_value(duty):
    """16-bit signed duty -> PWM compare (0..2500) and direction."""
    mag = min(abs(duty), 32767)
    return (mag * PWM_HALF + 16384) >> 15, duty < 0


# high clocks inside each 1 us window of one 50 us carrier period, per compare value
_WIN = {}


def window_counts(cmp_):
    if cmp_ not in _WIN:
        hi = lambda a, b: max(0, min(b, cmp_) - a) + max(0, b - max(a, 5000 - cmp_))
        _WIN[cmp_] = [hi(s * CLK_PER_STEP, (s + 1) * CLK_PER_STEP) for s in range(50)]
    return _WIN[cmp_]


class Plant:
    def __init__(self, motor=Motor()):
        self.regs = {"ILOAD": 0, "FAULT": 0, "NOISE": 0, **coeffs(motor)}
        self.reset()

    def reset(self):
        self.i48 = self.w48 = self.th56 = 0
        self.ab = 0
        self.pos = 0
        self.lfsr = 0xACE1
        self.active = (0, 0)     # duty/enable driving the bridge now
        self.shadow = (0, 0)     # loaded at the next period boundary
        self.iadc = 0

    def write(self, name, value):
        if name == "CTRL":
            if value & 1:
                self.reset()
        else:
            self.regs[name] = value
            self._encoder()          # an encoder fault acts at once

    i25 = property(lambda s: s.i48 >> 23)
    w25 = property(lambda s: s.w48 >> 23)
    theta32 = property(lambda s: wrap(s.th56 >> 24, 32))

    def _encoder(self):
        """Quadrature lines from the position, then the x4 decoder that reads them back."""
        f = self.regs["FAULT"]
        if f & F_ENC_FREEZE:
            new = self.ab
        else:
            q = (self.th56 >> 40) & 3
            new = ((q >> 1) << 1) | ((q >> 1) ^ (q & 1))
        if f & F_ENC_A_STUCK:
            new &= 1
        if new != self.ab:
            d = {(0, 1): 1, (1, 3): 1, (3, 2): 1, (2, 0): 1,
                 (1, 0): -1, (3, 1): -1, (2, 3): -1, (0, 2): -1}.get((self.ab, new), 0)
            self.pos = (self.pos + d) & 0xFFFF
            self.ab = new

    def period(self, duty, enable):
        """One 100 us control period. The new command takes effect one period later,
        like the double-buffered compare register of a real PWM timer."""
        self.active, self.shadow = self.shadow, (duty, enable)
        r = self.regs
        kv, kr, ke, kt, kb, kth = (r[k] for k in ("KV", "KR", "KE", "KT", "KB", "KTH"))
        cmp_, neg = compare_value(self.active[0])
        en = self.active[1]
        win = window_counts(cmp_)
        load = kt * r["ILOAD"]
        fric = (kt * r["ICOUL"]) >> 5
        i48, w48, th = self.i48, self.w48, self.th56
        for s in range(STEPS_PER_PERIOD):
            v = win[s % 50]
            if neg:
                v = -v
            if en:
                i48 = sat48(i48 + kv * (v << 16) - kr * (i48 >> 23) - ke * (w48 >> 23))
            else:
                i48 = 0
            w1 = sat48(w48 + ((kt * (i48 >> 23) - load - kb * (w48 >> 23)) >> 5))
            lo, hi = w1 - fric, w1 + fric
            w48 = lo if lo >= 0 else (hi if hi < 0 else 0)
            th = wrap(th + kth * (w48 >> 23), 56)
            if (th ^ self.th56) >> 40:
                self.th56 = th
                self._encoder()
            self.th56 = th
        self.i48, self.w48 = i48, w48
        self._encoder()
        self._adc()
        return self.sense()

    def _adc(self):
        l = self.lfsr
        bit = (l ^ (l >> 2) ^ (l >> 3) ^ (l >> 5)) & 1
        self.lfsr = (l >> 1) | (bit << 15)
        f = self.regs["FAULT"]
        code = self.i25 >> 12
        if self.regs["NOISE"] & 1:
            code += (self.lfsr & 3) + ((self.lfsr >> 2) & 3) - 3   # triangular, +-3 LSB
        if f & F_ADC_OFFSET:
            code += ADC_OFFSET_CODES
        if f & F_ADC_ZERO:
            code = 0
        self.iadc = max(-2048, min(2047, code))

    def sense(self):
        """(pos, iadc, vbus, status) as sent to the controller."""
        return self.pos, self.iadc, self.regs["VBUS"], 0
