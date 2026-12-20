"""Comparison with laboratory tests, case B: creep of Bleurswiller sandstone.

Usage: PYTHONPATH=src:cases/creep_test_comparisons python3 cases/creep_test_comparisons/fit_b.py <results/creep_test_comparisons/B> <T> <law> <out.json> [refine]
T in {20, 75, 150}; law in {L1, L2, L3}. Calibration and held-out sets are fixed in ``DESIGN``.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

import creep_point as P

DESIGN = {"150": {"cal": ["SS56"], "val": ["SS59", "SS51"]},
          "75": {"cal": ["SS67"], "val": ["SS60"]},
          "20": {"cal": ["SS50"], "val": ["SS73"]}}
SIGMA_REF, YOUNG, NU, NOBS = 100.0, 10000.0, 0.2, 200
STARTS = {"L1": [(-8.0, 10.0), (-7.0, 20.0), (-9.0, 5.0)],
          "L2": [(-8.0, 10.0, -3.0), (-6.0, 20.0, -3.5), (-9.0, 5.0, -2.5)],
          "L3": [(-8.0, 10.0, -3.0, 6.0), (-6.0, 20.0, -3.5, 5.0), (-9.0, 5.0, -2.5, 7.0)]}


def load(d: Path, name: str, refine: int = 1) -> dict:
    z = np.load(d / f"{name}.npz")
    t, q, p, ea, por = z["seconds"], z["stress"], z["ems"], z["strain"], z["porositychange"]
    st = [(int(i), int(j), float(s)) for i, j, s in z["stages"]]
    idx, last = {0}, 0
    for i, j, _ in st:
        idx |= set(np.unique(np.linspace(last, i, 40 * refine).astype(int)))
        idx |= set(i + np.unique(np.round(np.logspace(0, np.log10(j - 1 - i), 80 * refine)).astype(int)))
        idx |= {i, j - 1}
        last = j - 1
    k = np.array(sorted(idx))
    obs = []
    for i, j, s in st:
        to = np.logspace(np.log10(60.0), np.log10(t[j - 1] - t[i]), NOBS)
        obs.append({"i": i, "j": j, "stress": s, "to": to, "y": np.interp(t[i] + to, t, ea) - ea[i],
                    "dpor": float(por[j - 1] - por[i]), "dea": float(ea[j - 1] - ea[i])})
    return {"name": name, "t": t[k], "q": np.maximum(q[k], 0.0), "p": p[k], "ti": t, "obs": obs}


def simulate(par: dict, law: str, test: dict, production: bool = False) -> list[dict]:
    if production:
        m = P.make(law, YOUNG, NU, SIGMA_REF, **par)
        ctrl = [("stress", float(a), float(b)) for a, b in zip(test["q"], test["p"])]
        o = P.run(m, test["t"], ctrl)
    else:
        o = P.fast_stress(law, test["t"], test["q"], test["p"], SIGMA_REF, **par)
    res = []
    for ob in test["obs"]:
        t0 = test["ti"][ob["i"]]
        ym = np.interp(t0 + ob["to"], test["t"], o["eca"]) - np.interp(t0, test["t"], o["eca"])
        pm = np.interp(test["ti"][ob["j"] - 1], test["t"], o["evc"]) - np.interp(t0, test["t"], o["evc"])
        res.append({"test": test["name"], "stress": ob["stress"], "nrmse": float(np.sqrt(np.mean((ym - ob["y"]) ** 2)) / abs(ob["y"][-1])),
                    "ratio": float(ym[-1] / ob["y"][-1]), "data_end": float(ob["y"][-1]), "model_end": float(ym[-1]),
                    "dpor_data": ob["dpor"], "dpor_model": float(pm), "dur_h": float(ob["to"][-1] / 3600),
                    "curve": {"t": ob["to"].tolist(), "data": ob["y"].tolist(), "model": ym.tolist()}})
    return res


def unpack(x: np.ndarray, law: str, beta: float) -> dict | None:
    par = {"a": 10.0 ** x[0], "n": float(x[1]), "beta": beta}
    if not 1.0 <= par["n"] <= 60.0 or not -30 < x[0] < 5:
        return None
    if law in ("L2", "L3"):
        if not -6.0 <= x[2] <= 0.0:
            return None
        par["gamma_star"] = 10.0 ** x[2]
    if law == "L3":
        if not 3.0 <= x[3] <= 9.0:
            return None
        par["tau_r"] = 10.0 ** x[3]
    return par


def main() -> None:
    d, temp, law, out = Path(sys.argv[1]), sys.argv[2], sys.argv[3], Path(sys.argv[4])
    cal = [load(d, n) for n in DESIGN[temp]["cal"]]
    val = [load(d, n) for n in DESIGN[temp]["val"]]
    r = np.array([ob["dpor"] / ob["dea"] for te in cal for ob in te["obs"]])
    rr = float(np.mean(r))
    beta = float(min(max(rr / (1.0 - rr / 3.0), 0.0), 3.0))

    def obj(x: np.ndarray) -> float:
        par = unpack(x, law, beta)
        if par is None:
            return 1e6
        try:
            return float(sum(s["nrmse"] ** 2 for te in cal for s in simulate(par, law, te)))
        except Exception:
            return 1e6

    best = None
    fits = []
    for s in STARTS[law]:
        x, f, ne = P.nelder_mead(obj, np.array(s), step=0.4, iters=400)
        fits.append({"start": list(s), "x": x.tolist(), "objective": f, "evaluations": ne})
        print(temp, law, s, x, f, ne, flush=True)
        if best is None or f < best[1]:
            best = (x, f)
    par = unpack(best[0], law, beta)
    strip = lambda rs: [{k: v for k, v in s.items()} for s in rs]
    res = {"temperature_C": temp, "law": law, "sigma_ref": SIGMA_REF, "beta_ratio_stages": r.tolist(), "beta": beta,
           "parameters": par, "objective": best[1], "fits": fits,
           "calibration": [s for te in cal for s in strip(simulate(par, law, te, True))],
           "held_out": [s for te in val for s in strip(simulate(par, law, te, True))]}
    fast = [s for te in cal + val for s in simulate(par, law, te)]
    fine = [s for n in DESIGN[temp]["cal"] + DESIGN[temp]["val"] for s in simulate(par, law, load(d, n, 3), True)]
    coarse = res["calibration"] + res["held_out"]
    res["search_vs_production_max_diff_nrmse"] = float(max(abs(a["nrmse"] - b["nrmse"]) for a, b in zip(coarse, fast)))
    res["refinement_max_change_nrmse"] = float(max(abs(a["nrmse"] - b["nrmse"]) for a, b in zip(coarse, fine)))
    res["refined"] = [{k: s[k] for k in ("test", "stress", "nrmse", "ratio")} for s in fine]
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res))
    for s in coarse:
        print(temp, law, s["test"], round(s["stress"], 1), "nrmse %.3f ratio %.3f" % (s["nrmse"], s["ratio"]), flush=True)


if __name__ == "__main__":
    main()
