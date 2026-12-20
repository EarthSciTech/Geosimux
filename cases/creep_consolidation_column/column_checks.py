"""Column side checks: deep slug (averaging away from the boundary) and the flushing boundary."""
from __future__ import annotations
import json, sys
import numpy as np
from column_core import Par, law, run_hm, run_E, run_P

out = {}
g = lambda x: float(x["mvar"][-1] - x["mvar"][0])
for L in ("L0", "L1", "L3"):
    p = law(Par(), L)
    hm = run_hm(p)
    for z0 in (0.30, 0.60):
        P = run_P(hm, z0=z0, Nm=400, every=p.n_out)
        A = run_P(hm, z0=z0, Nm=400, averaged=True)
        Amin = run_P(hm, z0=z0, Nm=400, averaged=True, avg_top="min")
        E = run_E(hm, z0=z0, every=p.n_out)
        m0 = P["mass"][0]
        out[f"{L}_z{z0:g}"] = dict(mvar_P=g(P), mvar_E=g(E), mvar_avg=g(A), mvar_avgmin=g(Amin),
                                   out_P=float(P["out"][-1] / m0), out_E=float(E["out"][-1] / E["mass0"]),
                                   out_avg=float(A["out"][-1] / m0), out_avgmin=float(Amin["out"][-1] / m0))
        d = out[f"{L}_z{z0:g}"]
        print(L, z0, {k: float(f"{v:.4g}") for k, v in d.items()}, "avg rel", round((d["mvar_avg"] - d["mvar_P"]) / d["mvar_P"], 4),
              "avgmin rel", round((d["mvar_avgmin"] - d["mvar_P"]) / d["mvar_P"], 4), flush=True)
    # slug near the top: outflow closure
    P = run_P(hm, z0=0.10, Nm=400, every=p.n_out); A = run_P(hm, z0=0.10, Nm=400, averaged=True); Amin = run_P(hm, z0=0.10, Nm=400, averaged=True, avg_top="min")
    E = run_E(hm, z0=0.10, every=p.n_out)
    out[f"{L}_z0.1_out"] = dict(E=float(E["out"][-1] / E["mass0"]), P=float(P["out"][-1] / P["mass"][0]), avg=float(A["out"][-1] / P["mass"][0]), avgmin=float(Amin["out"][-1] / P["mass"][0]))
    print(L, "z0.1 out", out[f"{L}_z0.1_out"], flush=True)
json.dump(out, open(sys.argv[1], "w"), indent=1)
