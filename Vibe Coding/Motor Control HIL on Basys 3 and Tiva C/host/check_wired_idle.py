"""Wired-mode smoke test with NO jumper wires fitted: the controller must run at 10 kHz from its
own timer, notice that no encoder answers, and shut the bridge off; and it must trip when the
host goes silent. This does not replace a test with the wires connected."""
import sys, time
from hil.link import Tiva
from hil.sil import STATES, fault_names
t = Tiva(); good = True
def show(what, want):
    global good
    s = t.get(); txt = f"{STATES[s[0]]}, faults: {fault_names(s[1])}, step {s[2]} cycles"
    p = want(s); good &= p; print(f"{'ok  ' if p else 'FAIL'} {what}: {txt}")
t.param("HW_MODE", 1); show("wired mode, disabled", lambda s: STATES[s[0]] == "IDLE")
t.param("TARGET", 200.0); t.param("ENABLE", 1); time.sleep(0.2)
show("enabled without a motor", lambda s: STATES[s[0]] == "FAULT" and fault_names(s[1]) == "ENCODER")
t.param("CLEAR", 1); t.param("MODE", 0); t.param("TARGET", 0.0); t.param("ENABLE", 1); time.sleep(0.05)
show("current mode, 0 A", lambda s: STATES[s[0]] == "RUN")
time.sleep(0.8); show("after 0.8 s of host silence", lambda s: STATES[s[0]] == "FAULT" and fault_names(s[1]) == "LINK")
t.param("HW_MODE", 0); show("back in lockstep mode", lambda s: STATES[s[0]] == "IDLE")
sys.exit(not good)
