"""Extra checks for: (i) fast-creep limit of the base-pressure rise, (ii) long-time
forgetting in the constrained column without recovery (uncoupled limit alpha -> 0)."""
import json, sys, numpy as np, observable_column as C
from pathlib import Path
out = {}
G, Se, c1, cs = C.derived(C.BASE)
p0 = (C.BASE["alpha"] / C.BASE["M"]) / Se
BK = (C.BASE["alpha"] / C.BASE["K"]) / (C.BASE["S"] + C.BASE["alpha"] ** 2 / C.BASE["K"])
out["bound_ratio_BK_over_BM"] = BK / p0
t = np.geomspace(1e-6, 6.0, 500)
rows = {}
for a in (20.0, 2e2, 2e3, 2e4, 2e5):
    par = dict(C.BASE, a=a, g=1e9, rho0=0.0, tau=np.inf)     # no hardening: pure Norton n = 3
    u, pb, _ = C.column(par, C.HIST["constant"], t, N=80)
    rows[str(a)] = {"p_max_over_p0": float(pb.max() / p0), "t_peak": float(t[pb.argmax()])}
out["pressure_rise_norton"] = rows
tt = np.geomspace(1e-2, 1e6, 50)
d = 1e-5
res = {}
for tau in (np.inf, 2.0):
    par = dict(C.BASE, alpha=1e-8, tau=tau)
    u0, _, y0 = C.column(par, [(1e6, 1.0, 1.0)], tt, N=2)
    u1, _, y1 = C.column(dict(par, rho0=par["rho0"] + d), [(1e6, 1.0, 1.0)], tt, N=2)
    res[str(tau)] = {"t": tt[::7].tolist(), "du_drho0": ((u1 - u0) / d)[::7].tolist(),
                     "dr_drho0_final": float((y1[-1] - y0[-1]) / (d * par["g"])),
                     "e_final": float(y0[2]), "e_inf": float(c1 / cs)}
out["constrained_longtime"] = res
OUT = Path(sys.argv[1] if len(sys.argv) > 1 else "results/observable_memory")
OUT.mkdir(parents=True, exist_ok=True)
json.dump(out, open(OUT / "observable_checks.json", "w"), indent=1)
print(json.dumps(out))
