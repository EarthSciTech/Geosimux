"""Fluid-property verification against NIST WebBook values (MP-A1, MP-A2).

Criteria (made precise before the comparison was run):

* density and viscosity: relative error ≤ 1e-3 (CO₂ viscosity ≤ 2e-3);
* enthalpy: differences from the first state of each isotherm, relative error ≤ 1e-3, compared
  only where the rounding of the six printed digits contributes less than 1e-4 relative;
* CO₂ states with T_c − 15 K ≤ T ≤ T_c + 15 K and p ≤ 15 MPa are excluded (critical and
  pseudo-critical region), as are states in excluded table cells (liquid–vapour band);
* thermal conductivity is reported, not tested.

The NIST and CoolProp values come from the same reference correlations, so this verifies the
tables (generation, transfer, interpolation), not the equations of state themselves.
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

import numpy as np

from geosimux.fluids.tables import load_property

ROOT = Path(__file__).resolve().parents[3]
TABLES = ROOT / "data" / "fluid_tables"
NIST = ROOT / "tests" / "data" / "nist_webbook"
T_CRIT_CO2 = 304.1282
"""CO₂ critical temperature [K] (Span & Wagner 1996)."""

FLUIDS = {"CO2": "CO2", "H2": "H2", "H2O": "H2O_liquid"}
TOLERANCE = {
    ("CO2", "density"): 1e-3,
    ("CO2", "enthalpy"): 1e-3,
    ("CO2", "viscosity"): 2e-3,
    ("H2", "density"): 1e-3,
    ("H2", "enthalpy"): 1e-3,
    ("H2", "viscosity"): 1e-3,
    ("H2O", "density"): 1e-3,
    ("H2O", "enthalpy"): 1e-3,
    ("H2O", "viscosity"): 1e-3,
}


def _read(fluid: str) -> dict[str, np.ndarray]:
    with open(NIST / f"{fluid}.csv", newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    return {
        "T": np.array([float(r["T_K"]) for r in rows]),
        "p": np.array([float(r["p_MPa"]) for r in rows]) * 1e6,
        "density": np.array([float(r["density_kg_m3"]) for r in rows]),
        "enthalpy": np.array([float(r["enthalpy_kJ_kg"]) for r in rows]) * 1e3,
        "viscosity": np.array([float(r["viscosity_Pa_s"]) for r in rows]),
        "conductivity": np.array([float(r["conductivity_W_mK"]) for r in rows]),
        # half a unit of the last printed digit of the enthalpy (six significant digits)
        "h_round": np.array(
            [
                0.5 * 10.0 ** (np.floor(np.log10(abs(float(r["enthalpy_kJ_kg"])))) - 5) * 1e3
                for r in rows
            ]
        ),
    }


def compare(fluid: str) -> dict[str, Any]:
    ref = _read(fluid)
    T, p = ref["T"], ref["p"]
    keep = np.ones(T.size, dtype=bool)
    if fluid == "CO2":
        keep &= ~((np.abs(T - T_CRIT_CO2) <= 15.0) & (p <= 15e6))
    out: dict[str, Any] = {"fluid": fluid, "states": int(T.size)}
    stem = FLUIDS[fluid]
    rho = load_property(TABLES, f"{stem}_density")
    in_table = rho.cell_valid(p, T) & rho.valid_range.inside(p, T)
    out["excluded_band"] = int(np.count_nonzero(~keep))
    out["excluded_table_cells"] = int(np.count_nonzero(keep & ~in_table))
    use = keep & in_table
    out["compared"] = int(np.count_nonzero(use))
    passed = True
    for q in ("density", "viscosity", "conductivity", "enthalpy"):
        prop = load_property(TABLES, f"{stem}_{q}")
        val = np.full(T.size, np.nan)
        val[use] = prop.evaluate(p[use], T[use]).value
        if q == "enthalpy":
            rel_all = []
            for t0 in np.unique(T[use]):
                sel = np.flatnonzero(use & (t0 == T))
                i0 = sel[0]
                dh_ref = ref["enthalpy"][sel[1:]] - ref["enthalpy"][i0]
                dh_tab = val[sel[1:]] - val[i0]
                rounding = ref["h_round"][sel[1:]] + ref["h_round"][i0]
                ok = rounding <= 1e-4 * np.abs(dh_ref)
                rel_all.extend((np.abs(dh_tab - dh_ref) / np.abs(dh_ref))[ok].tolist())
            rel = np.array(rel_all)
            out["enthalpy_differences_compared"] = int(rel.size)
        else:
            rel = np.abs(val[use] - ref[q][use]) / np.abs(ref[q][use])
        entry: dict[str, Any] = {"max_rel_error": float(np.max(rel)) if rel.size else float("nan")}
        tol = TOLERANCE.get((fluid, q))
        if tol is not None:
            entry["tolerance"] = tol
            entry["passed"] = bool(rel.size and np.max(rel) <= tol)
            passed &= entry["passed"]
        out[q] = entry
    out["passed"] = bool(passed)
    return out


def run_all() -> dict[str, Any]:
    return {f: compare(f) for f in FLUIDS}


if __name__ == "__main__":
    import json

    res = run_all()
    print(json.dumps(res, indent=1))
    raise SystemExit(0 if all(r["passed"] for r in res.values()) else 1)
