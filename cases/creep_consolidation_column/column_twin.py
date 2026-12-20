"""Column test T4 (twin): identical fields at t = 20, hidden state r reset to 0 in the copy."""
from __future__ import annotations
import json, sys
from dataclasses import replace
import numpy as np
from column_core import Par, law, run_hm, run_E, run_P, cycle_series

out = {}
for L in ("L2", "L3"):
    p = law(Par(), L)
    N = p.N
    a = run_hm(replace(p, T=20.0))
    Ea = run_E(a, every=p.n_out)
    y_ref = a.Y[-1].copy()
    y_twin = y_ref.copy()
    y_twin[3 * N :] = 0.0
    res = {}
    for tag, y0 in (("ref", y_ref), ("twin", y_twin)):
        b = run_hm(p, y0=y0, t0=20.0)
        Eb = run_E(b, c_init=Ea["c"], every=p.n_out)
        cs = cycle_series(b)
        res[tag] = dict(Q=b.Q[:: p.n_out].tolist(), mvar=Eb["mvar"].tolist(), zbar=Eb["zbar"].tolist(),
                        out=Eb["out"].tolist(), path=cs["path"].tolist(), dQ=cs["dQ"].tolist(),
                        phi_slug0=float(b.Y[0, int(0.3 * N)]))
    res["fields_identical_at_20"] = bool(np.array_equal(y_ref[: 3 * N], y_twin[: 3 * N]))
    res["mvar_at_20"] = float(Ea["mvar"][-1])
    out[L] = res
    r, t = res["ref"], res["twin"]
    print(L, "Q(20->40) ref", r["Q"][-1], "twin", t["Q"][-1], "ratio", t["Q"][-1] / r["Q"][-1],
          "| mvar growth ref", r["mvar"][-1] - r["mvar"][0], "twin", t["mvar"][-1] - t["mvar"][0],
          "| first-cycle dQ", r["dQ"][0], t["dQ"][0], "| path", r["path"][0], t["path"][0], flush=True)
json.dump(out, open(sys.argv[1], "w"))
