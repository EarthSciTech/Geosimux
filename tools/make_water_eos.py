"""Fit ln ρ_w(p, T) of liquid water to IAPWS-95 (CoolProp) for the THM residual.

Usage (Docker image, CoolProp installed)::

    python tools/make_water_eos.py data/water/iapws95_lnrho_poly.json

Fit: ln ρ = Σ_{i≤m, j≤n} a_ij τ^i π^j, with (m, n) the first of DEGREES that meets all three
criteria below (fixed before the fit), τ = (T − 273.15)/150, π = (p − 1 MPa)/39 MPa, least
squares on a 2.5 K × 1 MPa grid over 275.15–423.15 K and 1–40 MPa (liquid everywhere: the
saturation pressure at 423.15 K is 0.48 MPa). Checked on a staggered grid against CoolProp's
density, isobaric expansion and isothermal compressibility, with the criteria
fixed before the fit:

* density: max relative error ≤ 1e-4;
* β_f: max absolute error ≤ 5e-6 1/K (1 % of β_f at 80 °C);
* c_f = 1/K_f: max relative error ≤ 1e-2.

The Arrhenius viscosity μ = μ₀ exp[b(1/T − 1/T₀)] of spec 01 B.5 is fitted over 288.15–373.15 K
at 5 MPa and its maximum relative error against IAPWS 2008 (CoolProp) is reported (no
criterion).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

DEGREES = ((4, 1), (5, 2), (6, 2), (7, 3), (8, 3))
T_C, T_S = 273.15, 150.0
P_C, P_S = 1e6, 39e6
T_RANGE = (275.15, 423.15)
P_RANGE = (1e6, 40e6)


def _basis(t: np.ndarray, p: np.ndarray, deg_t: int, deg_p: int) -> np.ndarray:
    tau, pi = (t - T_C) / T_S, (p - P_C) / P_S
    cols = [tau**i * pi**j for i in range(deg_t + 1) for j in range(deg_p + 1)]
    return np.stack(cols, axis=1)


def main(out: str) -> int:
    import CoolProp
    import CoolProp.CoolProp as CP

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    from geosimux.fluids.water import PolynomialWaterDensity

    def props(t: float, p: float) -> tuple[float, float, float, float]:
        return (
            CP.PropsSI("D", "T", t, "P", p, "Water"),
            CP.PropsSI("isobaric_expansion_coefficient", "T", t, "P", p, "Water"),
            CP.PropsSI("isothermal_compressibility", "T", t, "P", p, "Water"),
            CP.PropsSI("V", "T", t, "P", p, "Water"),
        )

    tg = np.arange(T_RANGE[0], T_RANGE[1] + 1e-9, 2.5)
    pg = np.arange(P_RANGE[0], P_RANGE[1] + 1e-9, 1e6)
    tt, pp = (a.ravel() for a in np.meshgrid(tg, pg, indexing="ij"))
    rho = np.array([props(t, p)[0] for t, p in zip(tt, pp, strict=True)])
    tc = np.arange(T_RANGE[0] + 1.25, T_RANGE[1], 2.5)
    pc = np.arange(P_RANGE[0] + 0.5e6, P_RANGE[1], 1e6)
    t2, p2 = (x.ravel() for x in np.meshgrid(tc, pc, indexing="ij"))
    ref = np.array([props(t, p) for t, p in zip(t2, p2, strict=True)])
    crit = {"density_rel": 1e-4, "beta_abs": 5e-6, "compressibility_rel": 1e-2}
    tried = []
    for deg_t, deg_p in DEGREES:
        a, *_ = np.linalg.lstsq(_basis(tt, pp, deg_t, deg_p), np.log(rho), rcond=None)
        coeffs = a.reshape(deg_t + 1, deg_p + 1)
        model = PolynomialWaterDensity(
            coeffs=tuple(tuple(float(v) for v in row) for row in coeffs),
            t_c=T_C,
            t_s=T_S,
            p_c=P_C,
            p_s=P_S,
            t_range=T_RANGE,
            p_range=P_RANGE,
        )
        errs = {
            "density_rel": float(np.max(np.abs(model.density(p2, t2) / ref[:, 0] - 1.0))),
            "beta_abs": float(np.max(np.abs(model.expansion(p2, t2) - ref[:, 1]))),
            "compressibility_rel": float(
                np.max(np.abs(model.compressibility(p2, t2) / ref[:, 2] - 1.0))
            ),
        }
        tried.append({"degrees": [deg_t, deg_p], "check_errors": errs})
        if all(errs[k] <= crit[k] for k in crit):
            break
    # viscosity: Arrhenius fit (spec 01 B.5)
    tv = np.arange(288.15, 373.15 + 1e-9, 2.5)
    mu = np.array([CP.PropsSI("V", "T", t, "P", 5e6, "Water") for t in tv])
    t0v = 293.15
    b_mu, ln_mu0 = np.polyfit(1.0 / tv - 1.0 / t0v, np.log(mu), 1)
    mu_fit = np.exp(ln_mu0 + b_mu * (1.0 / tv - 1.0 / t0v))
    visc = {
        "mu0_Pa_s": float(np.exp(ln_mu0)),
        "b_mu_K": float(b_mu),
        "t_ref_K": t0v,
        "max_rel_error": float(np.max(np.abs(mu_fit / mu - 1.0))),
        "range_K": [288.15, 373.15],
        "p_Pa": 5e6,
    }
    res = {
        "model": "ln rho = sum a_ij tau^i pi^j",
        "reference": "IAPWS-95 (Wagner and Pruss 2002) via CoolProp " + CoolProp.__version__,
        "coeffs": coeffs.tolist(),
        "t_c": T_C,
        "t_s": T_S,
        "p_c": P_C,
        "p_s": P_S,
        "t_range": list(T_RANGE),
        "p_range": list(P_RANGE),
        "degrees": [deg_t, deg_p],
        "tried": tried,
        "fit_points": int(tt.size),
        "check_points": int(t2.size),
        "check_errors": errs,
        "criteria": crit,
        "passed": {k: errs[k] <= crit[k] for k in crit},
        "viscosity_arrhenius": visc,
        "samples": [
            {"T": t, "p": p, "rho": r[0], "beta": r[1], "c_f": r[2], "mu": r[3]}
            for t, p, r in zip(
                (293.15, 323.15, 353.15, 373.15),
                (5e6, 5e6, 5e6, 5e6),
                (props(293.15, 5e6), props(323.15, 5e6), props(353.15, 5e6), props(373.15, 5e6)),
                strict=True,
            )
        ],
    }
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps({"check_errors": errs, "passed": res["passed"], "viscosity": visc}, indent=1))
    return 0 if all(res["passed"].values()) else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
