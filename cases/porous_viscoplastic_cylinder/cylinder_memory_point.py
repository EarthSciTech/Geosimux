"""Creep accumulation against static recovery of the hardening
state over the cycles, at a drained K material point, with the Geosimux laws (L2, L3).

Per cycle and per interval (high: loading ramp and hold, 0 < phase <= 0.5; low: unloading ramp
and rest, 0.5 < phase <= 1): accumulated creep (sum of d gamma), recovery (sum of d gamma - d r),
net change of r, and the state at the end of each interval. NumPy only. Run with CYL_AMEND=1 for
the amended set; without it for the frozen loads (contrast)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

import cylinder_model as c
from cylinder_point import k_point

OUT = Path("results/porous_viscoplastic_cylinder/point") / c.SUBDIR


def study(law: str, a: float, n_cycles: int = 20, spc: int = 80, tau_r: float = c.TAU_R) -> dict:
    r = k_point(c.make_model(law, a, tau_r=tau_r), n_cycles, spc)
    g = np.concatenate([[0.0], r["gamma"]])
    h = np.concatenate([[0.0], r["r"]])
    ez = np.concatenate([[0.0], r["ecr_z"]])
    dt = c.T_CYC / spc
    rows = []
    for k in range(n_cycles):
        i0, im, i1 = k * spc, k * spc + spc // 2, (k + 1) * spc
        row = {"cycle": k + 1}
        for name, (a0, a1) in (("hi", (i0, im)), ("lo", (im, i1))):
            dg, dr = g[a1] - g[a0], h[a1] - h[a0]
            row[name] = {
                "creep": float(dg), "recovery": float(dg - dr), "net_dr": float(dr),
                "axial_creep_strain": float(ez[a1] - ez[a0]),
                "r_end": float(h[a1]), "gamma_end": float(g[a1]),
                "q_end": float(r["q"][a1 - 1]), "pp_end": float(r["pp"][a1 - 1]),
                "g_end": float(r["g"][a1 - 1]),
                "gamma_rate_end": float((g[a1] - g[a1 - 1]) / dt),
                "r_rate_end": float((h[a1] - h[a1 - 1]) / dt),
                "q_max": float(r["q"][a0:a1].max()), "q_min": float(r["q"][a0:a1].min()),
            }
        rows.append(row)
    return {"law": law, "rows": rows, "violations": int(r["violations"]),
            "series": {k2: r[k2][:: spc // 8].tolist() for k2 in ("t", "gamma", "r", "q", "pp")}}


def main() -> None:
    a = c.frozen_a()
    res = {"A": a, "sigma_lo": c.S_LO, "sigma_hi": c.S_HI,
           "elastic_q": {"initial": (1 - c.K0) * c.S_LO,
                         "after_loading": (1 - c.K0) * c.S_LO + 2 * c.G / c.M_C * (c.S_HI - c.S_LO)},
           "L2": study("L2", a), "L3": study("L3", a),
           "L3_tau0.5": study("L3", a, tau_r=0.5), "L3_tau50": study("L3", a, tau_r=50.0)}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "memory_point.json").write_text(json.dumps(res))
    print("A", a, "sigma_lo", c.S_LO, res["elastic_q"])
    for key in ("L2", "L3", "L3_tau0.5", "L3_tau50"):
        print("==", key)
        for row in res[key]["rows"]:
            if row["cycle"] in (1, 2, 5, 10, 20):
                hi, lo = row["hi"], row["lo"]
                print(" c%2d | hi: creep %.3e rec %.3e r_end %.3e q_end %.3e rate %.2e | lo: creep %.3e rec %.3e net_dr %+.3e r_end %.3e q %.3e..%.3e pp %.3e rate %.2e axial %+.2e"
                      % (row["cycle"], hi["creep"], hi["recovery"], hi["r_end"], hi["q_end"], hi["gamma_rate_end"],
                         lo["creep"], lo["recovery"], lo["net_dr"], lo["r_end"], lo["q_min"], lo["q_max"], lo["pp_end"],
                         lo["gamma_rate_end"], lo["axial_creep_strain"]))


if __name__ == "__main__":
    main()
