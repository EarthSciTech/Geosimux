"""Fit the water fugacity coefficient of the H₂-rich phase (MP-A5 (d)).

y_H2O = K⁰_H2O(T) a_w exp[(P − 1) V̄_H2O/(RT)] / (C P) (Spycher et al. 2003 form) with the
correction ln C = c0 + c1 τ + c2 τ² + (P − 1)[c3 + c4 τ] + (P − 1)²[c5 + c6 τ],
τ = (T − 298.15)/100, P in bar. C combines the water fugacity coefficient in the H₂-rich phase (the
P-dependent terms) and the difference between the K⁰_H2O polynomial and the water vapour pressure
of the e-PR-CPA model (the P-independent terms). Fitted by linear least squares on ln y to Chabab
et al. (2020, Table 6) at 298.15–373.15 K and 10–200 bar (a_w from the Chabab et al. 2020 H₂
solubility, pure water). A first form without the P-independent terms failed the criterion
(maximum residual 3.9 % > 3 %). Prints the coefficients and the residuals in and out
of the fit range. Usage::

    python tools/fit_h2_water_content.py
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from geosimux.fluids.equilibrium import ChababH2  # noqa: E402

TABLE = ROOT / "tests" / "data" / "chabab2020" / "table6_yH2O.csv"
FIT_T = (298.15, 323.15, 348.15, 373.15)
FIT_P = (10.0, 200.0)


def read_table() -> list[tuple[float, float, float]]:
    out = []
    with open(TABLE, newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            p = float(row["P_bar"])
            for key, val in row.items():
                if key.startswith("T") and val:
                    out.append((p, float(key[1:]), float(val)))
    return out


def fit() -> dict[str, object]:
    data = np.array(read_table())
    p, t, y = data[:, 0], data[:, 1], data[:, 2]
    model = ChababH2(0.0)
    y_ideal = model.state(p * 1e5, t).y_water * np.exp(model.ln_correction(p, t))  # C = 1
    sel = np.isin(t, FIT_T) & (p >= FIT_P[0]) & (p <= FIT_P[1])
    tau, dp = (t - 298.15) / 100.0, p - 1.0
    one = np.ones_like(p)
    basis = np.column_stack([one, tau, tau * tau, dp, dp * tau, dp * dp, dp * dp * tau])
    target = np.log(y_ideal) - np.log(y)  # = ln C
    coef, *_ = np.linalg.lstsq(basis[sel], target[sel], rcond=None)
    y_fit = y_ideal / np.exp(basis @ coef)
    rel = np.abs(y_fit / y - 1.0)
    out_sel = (~np.isin(t, FIT_T)) & (p >= FIT_P[0]) & (p <= FIT_P[1])
    return {
        "coefficients": [float(c) for c in coef],
        "fit_points": int(sel.sum()),
        "max_rel_residual_fit_range": float(rel[sel].max()),
        "mean_rel_residual_fit_range": float(rel[sel].mean()),
        "max_rel_residual_398_423K": float(rel[out_sel].max()) if out_sel.any() else None,
        "max_rel_error_with_phi1_fit_range": float(np.abs(y_ideal / y - 1.0)[sel].max()),
    }


if __name__ == "__main__":
    print(json.dumps(fit(), indent=1))
