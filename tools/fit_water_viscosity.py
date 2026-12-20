"""fit of the water viscosity correlation to IAPWS 2008.

Usage::

    python tools/fit_water_viscosity.py data/water/iapws2008_viscosity_grid.json \
        data/water/water_viscosity_fit.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import minimize_scalar

FORMS = ("V3", "V3p", "V3pt", "V4pt")
CRITERION = 0.01


def basis(form: str, t: np.ndarray, p: np.ndarray, c: float) -> np.ndarray:
    tau, pi = (t - 273.15) / 150.0, (p - 1e6) / 39e6
    x = 1.0 / (t - c)
    cols = [np.ones_like(t), x]
    if form == "V4pt":
        cols.append(x**2)
    if form != "V3":
        cols.append(pi)
    if form in ("V3pt", "V4pt"):
        cols.append(tau * pi)
    if form == "V4pt":
        cols.append(tau**2 * pi)
    return np.stack(cols, axis=1)


def fit(form: str, t: np.ndarray, p: np.ndarray, lnmu: np.ndarray) -> tuple[float, np.ndarray]:
    def sse(c: float) -> float:
        a = basis(form, t, p, c)
        coef = np.linalg.lstsq(a, lnmu, rcond=None)[0]
        return float(np.sum((a @ coef - lnmu) ** 2))

    r = minimize_scalar(sse, bounds=(100.0, 260.0), method="bounded", options={"xatol": 1e-6})
    c = float(r.x)
    return c, np.linalg.lstsq(basis(form, t, p, c), lnmu, rcond=None)[0]


def main(data: str, out: str) -> None:
    d = json.loads(Path(data).read_text(encoding="utf-8"))
    tg, pg = np.meshgrid(d["T_K"], d["p_Pa"], indexing="ij")
    mu = np.asarray(d["mu_Pa_s"])
    tc, pc = np.meshgrid(d["check_T_K"], d["check_p_Pa"], indexing="ij")
    muc = np.asarray(d["check_mu_Pa_s"])
    res: dict[str, Any] = {"source": d["source"], "criterion_max_rel": CRITERION, "forms": {}}
    for form in FORMS:
        c, coef = fit(form, tg.ravel(), pg.ravel(), np.log(mu.ravel()))
        pred = np.exp(basis(form, tc.ravel(), pc.ravel(), c) @ coef)
        err = np.abs(pred / muc.ravel() - 1.0)
        k = int(np.argmax(err))
        res["forms"][form] = {
            "c_K": c,
            "coefficients": coef.tolist(),
            "max_rel_error": float(err.max()),
            "at_T_K": float(tc.ravel()[k]),
            "at_p_Pa": float(pc.ravel()[k]),
            "rms_rel_error": float(np.sqrt(np.mean(err**2))),
            "passes": bool(err.max() <= CRITERION),
        }
        print(form, f"c={c:.3f}", f"max={err.max():.4%}", f"rms={np.sqrt(np.mean(err**2)):.4%}")
    res["adopted"] = next((f for f in FORMS if res["forms"][f]["passes"]), None)
    Path(out).write_text(json.dumps(res, indent=1), encoding="utf-8")
    print("adopted", res["adopted"])


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
