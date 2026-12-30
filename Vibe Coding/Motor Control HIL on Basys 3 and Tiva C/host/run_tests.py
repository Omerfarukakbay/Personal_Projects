"""Runs the test campaign.

    python host/run_tests.py            simulation, then the boards, then compare bit for bit
    python host/run_tests.py --sil      simulation only (no boards needed)
    python host/run_tests.py speed ...  only the named scenarios
"""
import json, pathlib, sys, time
import numpy as np
from hil.runner import *
from hil.scenarios import SCENARIOS
from hil.sil import fault_names

out = pathlib.Path(__file__).resolve().parents[1] / "results"
sil_only = "--sil" in sys.argv
names = [a for a in sys.argv[1:] if not a.startswith("-")]
if not sil_only:
    from hil.link import Fpga, Tiva
    fpga, tiva = Fpga(), Tiva()
    assert fpga.write("ID", 0) == ID_VALUE, "the FPGA does not run this design"
    fpga.write("USB_MODE", 1); tiva.param("HW_MODE", 0)      # lockstep, whatever SW15 says
summary, all_ok = [], True
for sc in SCENARIOS:
    if names and sc.key not in names:
        continue
    sil = run_sil(sc)
    L = sil if sil_only else run_hil(sc, fpga, tiva)
    diff = mismatches(sil, L)
    checks = sc.check(L)
    good = diff == 0 and all(c[4] for c in checks)
    all_ok &= good
    print(f"{'PASS' if good else 'FAIL'}  {sc.title}")
    for n, v, lim, unit, p in checks:
        print(f"        {'ok  ' if p else 'FAIL'} {n:36s} {v:9.2f} {unit:7s} ({lim})" if lim != "true" else f"        {'ok  ' if p else 'FAIL'} {n}")
    if not sil_only:
        print(f"        {'ok  ' if diff == 0 else 'FAIL'} hardware = simulation: {sc.ticks - diff}/{sc.ticks} periods identical, "
              f"{L['wall']:.1f} s, {L['retries']} retries, {L['corrupted']} damaged bytes")
        np.savez_compressed(out / f"{sc.key}.npz", **{f: L[f] for f in FIELDS + ["i", "w", "th"]})
    summary.append(dict(key=sc.key, title=sc.title, ticks=sc.ticks, passed=good, mismatches=diff,
                        faults=fault_names(int(L["faults"][-1])), wall=round(L["wall"], 2), retries=int(L["retries"]),
                        corrupted=int(L.get("corrupted", 0)), max_cycles=int(L["cycles"].max()),
                        checks=[dict(name=n, value=round(v, 3), limit=l, unit=u, passed=p) for n, v, l, u, p in checks]))
if not sil_only and not names:
    (out / "summary.json").write_text(json.dumps(dict(date=time.strftime("%Y-%m-%d %H:%M"), scenarios=summary), indent=1))
print(f"\n{sum(s['passed'] for s in summary)}/{len(summary)} scenarios passed" + ("" if sil_only else
      f", {sum(s['ticks'] for s in summary)} control periods on hardware, {sum(s['mismatches'] for s in summary)} mismatches"))
sys.exit(not all_ok)
