"""Quick look at loop behaviour in simulation (no boards)."""
import sys, numpy as np
from hil.sil import Controller, fault_names, STATES
from hil.plant import Plant
from hil.params import *
def run(events, n, motor=Motor()):
    c, p = Controller(), Plant(motor); d = (0, 0); log = []
    for k in range(n):
        for t, tgt, a, b in events:
            if t == k: (c.param if tgt == "c" else p.write)(a, b)
        s = p.period(*d); t = c.step(s); d = (t.duty, t.enable)
        log.append((p.i25/2**24*64, p.w25/2**24*1024, t.i_ref, t.w_ref, t.w, t.state, t.faults, t.duty, p.theta32/65536))
    return np.array(log)
if __name__ == "__main__":
    a = run([(0,"c","MODE",0),(0,"c","ENABLE",1),(100,"c","TARGET",5.0),(130,"c","TARGET",-5.0)],160)
    print("current step:", np.round(a[98:125,0],2))
    a = run([(0,"p","NOISE",1),(0,"c","ENABLE",1),(100,"c","TARGET",200.0),(2000,"p","ILOAD",amps_to_i25(5))],4000)
    w=a[:,1]; print("speed: peak %.1f, at 100ms %.2f, dip %.1f, end %.2f, ripple %.3f, irms noise %.3f"%(w[:2000].max(),w[1100],w[2000:].min(),w[-1],w[1500:2000].std(),a[1500:2000,0].std()), fault_names(int(a[-1,6])))
    print("settle 2%% at %d ticks after step; recover %d"%(max(np.where(abs(w[:2000]-200)>4)[0])-100, max(np.where(abs(w[2000:]-200)>4)[0])))
    a = run([(0,"p","NOISE",1),(0,"c","MODE",2),(0,"c","ENABLE",1),(100,"c","TARGET",6.283185*2)],3500)
    th=a[:,8]; print("position: final %.1f counts of 8192, max %.1f; settle(8cnt) %d"%(th[-1],th.max(),max(np.where(abs(th-8192)>8)[0])-100), fault_names(int(a[-1,6])))
