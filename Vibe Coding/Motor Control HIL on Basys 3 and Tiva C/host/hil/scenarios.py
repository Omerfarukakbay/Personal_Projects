"""Test scenarios with measurable requirements.

An event is (tick, target, name, value); target "c" = controller parameter, "p" = motor register.
A tick is one control period, 100 us. The controller calibrates during the first 64 ticks.
"""
from dataclasses import dataclass, field
import numpy as np
from .params import *

ON = [(0, "p", "NOISE", 1), (0, "c", "ENABLE", 1)]
RUN = 2; FAULT = 3
FLT = dict(OC=1, ENCODER=2, SENSOR=4, STALL=8, UV=16, OS=32, CALIB=64)


@dataclass
class Scenario:
    key: str
    title: str
    ticks: int
    events: list
    check: object                       # f(log) -> [(requirement, value, limit, unit, passed)]
    motor: Motor = field(default_factory=Motor)
    y: str = "w"                        # main signal for plots
    noisy_link: bool = False


def le(name, v, lim, unit): return (name, float(v), f"<= {lim:g}", unit, bool(v <= lim))
def ok(name, cond): return (name, float(bool(cond)), "true", "", bool(cond))
def ms(n): return n * 0.1
def settle(x, target, band, start, stop):
    """ticks after `start` until x stays inside target +-band"""
    out = np.where(np.abs(x[start:stop] - target) > band)[0]
    return 0 if len(out) == 0 else out[-1] + 1
def no_fault(L): return ok("no fault raised", L["faults"].max() == 0 and L["state"][-1] == RUN)


def chk_current(L):
    i = L["i"]; up = i[100:400]
    return [le("rise time to 90 %", ms(np.argmax(up > 4.5)), 1.0, "ms"),
            le("overshoot", (up.max() / 5 - 1) * 100, 10, "%"),
            le("settling to 5 %", ms(settle(i, 5, .25, 100, 200)), 3.0, "ms"), no_fault(L)]

def chk_speed(limit_os, limit_rec):
    def f(L):
        w = L["w"]
        return [le("overshoot", (w[100:1200].max() / 200 - 1) * 100, limit_os, "%"),
                le("settling to 2 %", ms(settle(w, 200, 4, 100, 1200)), 60, "ms"),
                le("steady-state error", abs(w[1000:1200].mean() - 200), 0.5, "rad/s"),
                le("speed dip at 4 A load", 200 - w[1200:].min(), 40, "rad/s"),
                le("load recovery to 2 %", ms(settle(w, 200, 4, 1200, len(w))), limit_rec, "ms"), no_fault(L)]
    return f

def chk_reverse(L):
    w = L["w"]
    return [le("reversal +300 to -300 settled in", ms(settle(w, -300, 6, 900, len(w))), 100, "ms"),
            le("peak current", np.abs(L["i"]).max(), 12, "A"), no_fault(L)]

def chk_position(L):
    e = L["th"] - np.where(np.arange(len(L["th"])) < 1600, 8192, -2048)
    return [le("overshoot", max(0, L["th"].max() - 8192), 4, "counts"),
            le("two turns settled in", ms(settle(L["th"], 8192, 8, 100, 1600)), 130, "ms"),
            le("final error", np.abs(e[-200:]).max(), 4, "counts"), no_fault(L)]

def chk_fault(bit, t0, limit_ms):
    def f(L):
        hit = np.where(L["faults"] > 0)[0]
        t = hit[0] - t0 if len(hit) else 10**6
        return [le("detected within", ms(t), limit_ms, "ms"), ok("correct diagnosis", L["faults"][-1] == bit),
                ok("no false alarm before", t >= 0), ok("bridge switched off", L["enable"][-1] == 0 and L["state"][-1] == FAULT)]
    return f


SPEED = ON + [(100, "c", "TARGET", 200.0), (1200, "p", "ILOAD", amps_to_i25(4))]
CRUISE = ON + [(100, "c", "TARGET", 200.0)]
SCENARIOS = [
    Scenario("current", "Current steps, +5 A then -5 A", 500,
             ON + [(0, "p", "ICOUL", amps_to_i25(30)), (0, "c", "MODE", 0), (100, "c", "TARGET", 5.0), (400, "c", "TARGET", -5.0)],
             chk_current, y="i"),
    Scenario("speed", "Speed step to 200 rad/s, then a 4 A load", 2000, SPEED, chk_speed(5, 20)),
    Scenario("reverse", "Full-speed reversal", 2000, ON + [(100, "c", "TARGET", 300.0), (900, "c", "TARGET", -300.0)], chk_reverse),
    Scenario("position", "Position: two turns forward, then back", 3300,
             ON + [(0, "c", "MODE", 2), (100, "c", "TARGET", 4 * math.pi), (1600, "c", "TARGET", -math.pi)], chk_position, y="th"),
    Scenario("hot", "Hot winding (resistance +40 %)", 2000, SPEED, chk_speed(5, 20), Motor(R=1.4)),
    Scenario("inertia", "Double inertia", 2000, SPEED, chk_speed(8, 25), Motor(J=4e-5)),
    Scenario("enc_freeze", "Fault: encoder cable breaks", 1200, CRUISE + [(800, "p", "FAULT", F_ENC_FREEZE)], chk_fault(FLT["ENCODER"], 800, 30)),
    Scenario("enc_a", "Fault: encoder line A stuck low", 1200, CRUISE + [(800, "p", "FAULT", F_ENC_A_STUCK)], chk_fault(FLT["ENCODER"], 800, 30)),
    Scenario("adc_zero", "Fault: current sensor dead", 1200, CRUISE + [(800, "p", "FAULT", F_ADC_ZERO), (801, "p", "ILOAD", amps_to_i25(6))],
             chk_fault(FLT["SENSOR"], 800, 50), y="i"),
    Scenario("stall", "Fault: rotor jammed", 4000, CRUISE + [(800, "p", "ICOUL", amps_to_i25(30))], chk_fault(FLT["STALL"], 800, 300)),
    Scenario("undervolt", "Fault: supply drops to 14 V", 1000, CRUISE + [(800, "p", "VBUS", 14000), (800, "p", "KV", coeffs(Motor(vbus=14.0))["KV"])],
             chk_fault(FLT["UV"], 800, 1)),
    Scenario("calib", "Fault: current sensor offset at start-up", 200, [(0, "p", "FAULT", F_ADC_OFFSET)] + ON, chk_fault(FLT["CALIB"], 0, 10), y="i"),
    Scenario("noisy", "Speed step again, over a damaged serial link", 2000, SPEED, chk_speed(5, 20), noisy_link=True),
]
