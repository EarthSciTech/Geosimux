"""Application B: comparison with the Mont Terri CS-D long-term injection. A comparison, not a
validation.

A quarter of a hydraulic fault plane (z = 0) in a poroelastic Opalinus Clay matrix; a well of
radius r_w at the corner held at 4.5 MPa from a background of 0.1 MPa for 446 days (12 June
2019 – 31 August 2020, Weber et al. 2023); the injected rate, its decline and the pressure at
2.5 m are compared with the stated observations.

Run:      ``python -m geosimux.applications.cs_d_comparison CSD-T2 --out DIR``
Analyse:  ``python -m geosimux.applications.cs_d_comparison --analyse DIR``
"""

from __future__ import annotations

import argparse
import json
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

DAY = 86400.0
ML_MIN = 1e-6 / 60.0  # m³/s per ml/min
CASE: dict[str, Any] = {
    "L": 20.0,  # quarter-plane size [m]
    "H": 10.0,  # matrix half-thickness [m]
    "n_xy": 20,
    "n_z": 12,  # per side
    "r_w": 0.0505,  # BCS-D1 radius (101 mm), Zappone et al. (2021) Table 1
    "h_z0": 0.02,  # first matrix cell next to the fault [m]
    "p0": 0.1e6,  # background pressure, Weber et al. (2023) Fig. 2 caption
    "p_w": 4.5e6,  # injection pressure, Weber et al. (2023)
    "a": 2e-3,  # fault thickness [m], Weber et al. (2023): 1–3 mm
    "phi_f": 0.07,  # fault porosity, Weber et al. (2023): 4–11 %
    "k_m": 5e-20,  # matrix permeability, Gens et al. (2007) via opa_hed_L0
    "t_end": 446.0 * DAY,
    "r_m1": 2.5,  # M1 distance [m], Weber et al. (2023)
}
OBS = {"Q5_ml_min": 0.1, "Q120_ml_min": 0.035, "ratio": 0.35, "dp_m1_120_MPa": 0.08}
"""Stated observations (Weber et al. 2023, text): initial and October-2019 rates, M1 change."""
T_BRACKET = {"T1": 2.3e-13, "T2": 6.8e-13, "T3": 9.2e-12}
"""Fault transmissivity [m²/s]: mean of PST1/LST, PST2 and PST3 (Zappone et al. 2021 Table 3)."""
VARIANTS: dict[str, dict[str, Any]] = {
    "CSD-T1": {"T": "T1"},
    "CSD-T2": {"T": "T2"},
    "CSD-T3": {"T": "T3"},
    "CSD-T2-dt": {"T": "T2", "dt_factor": 0.5},
    "CSD-T2-h": {"T": "T2", "refine": 2},
    # post hoc: CSD-T2-h cannot finish (0.002 of 446 days in 33 h), so the mesh
    # term of U is taken from a coarsened mesh: half the cells in each direction, the same
    # first cells at the well and the fault. A coarser mesh bounds the base-mesh error from
    # above, so this U is conservative.
    "CSD-T2-hc": {"T": "T2", "coarsen": 2},
    "CSD-T2-klab": {"T": "T2", "k_m": 3e-21},  # Kivi et al. (2022), laboratory
}


def graded(xi: np.ndarray, length: float, h0: float, n: int) -> np.ndarray:
    """Geometric map of ξ ∈ [0, 1] (uniform nodes i/n) to [0, length] with first cell h0."""
    from scipy.optimize import brentq

    if h0 * n >= length:
        return xi * length
    r = brentq(lambda q: h0 * (q**n - 1.0) / (q - 1.0) - length, 1.0 + 1e-12, 10.0)
    return h0 * (r ** (n * xi) - 1.0) / (r - 1.0)


def _marker(fn: Callable[[np.ndarray], Any]) -> Callable[[np.ndarray], np.ndarray]:
    def f(x: np.ndarray) -> np.ndarray:
        return np.asarray(fn(x))

    return f


def build(variant: str) -> Any:
    from dolfinx import mesh
    from mpi4py import MPI

    from geosimux.config.loader import load_material
    from geosimux.coupling.flow_models.compositional_fv import (
        DisplacementBC,
        FVRegion,
        PhaseFluid,
        Poromechanics,
        PoroRegion,
        StateBoundary,
        TwoPhaseFV,
    )
    from geosimux.coupling.flow_models.fault_flow import Fault, FaultStateBoundary
    from geosimux.coupling.flow_models.mpfa import vertex_ghost_partitioner
    from geosimux.fluids.properties import LinearisedDensity
    from geosimux.multiphase.saturation import BrooksCorey
    from geosimux.verification.creep_benchmarks import elastic_model
    from geosimux.verification.fault_benchmarks import _const, _dissolution, _facet_tags
    from geosimux.verification.thm_benchmarks import REPO_ROOT

    v = VARIANTS[variant]
    c = CASE
    ref = int(v.get("refine", 1))
    crs = int(v.get("coarsen", 1))
    nxy, nz = c["n_xy"] * ref // crs, c["n_z"] * ref // crs
    L, H = c["L"], c["H"]
    msh = mesh.create_box(
        MPI.COMM_WORLD, [[0.0, 0.0, -1.0], [1.0, 1.0, 1.0]], [nxy, nxy, 2 * nz],
        mesh.CellType.hexahedron, partitioner=vertex_ghost_partitioner(),
    )  # fmt: skip
    gx = msh.geometry.x
    h_xy = c["r_w"] / ref
    gx[:, 0] = graded(gx[:, 0], L, h_xy, nxy)
    gx[:, 1] = graded(gx[:, 1], L, h_xy, nxy)
    gx[:, 2] = np.sign(gx[:, 2]) * graded(np.abs(gx[:, 2]), H, c["h_z0"] / ref, nz)
    ft = _facet_tags(msh, {
        1: _marker(lambda x: np.isclose(x[0], L) | np.isclose(x[1], L)
                   | np.isclose(np.abs(x[2]), H)),
        2: _marker(lambda x: np.isclose(x[0], 0.0)),
        3: _marker(lambda x: np.isclose(x[1], 0.0)),
        4: _marker(lambda x: np.isclose(x[0], L)),
        5: _marker(lambda x: np.isclose(x[1], L)),
        6: _marker(lambda x: np.isclose(np.abs(x[2]), H)),
    })  # fmt: skip
    mat = load_material(REPO_ROOT / "configs" / "materials" / "clay" / "opa_hed_L0.yaml")
    pb = mat.poro
    assert mat.elastic.K_d is not None and mat.elastic.G is not None and pb is not None
    assert pb.K_s is not None
    kd, g, ks = float(mat.elastic.K_d), float(mat.elastic.G), float(pb.K_s)
    phi = float(pb.phi0)
    biot = 1.0 - kd / ks
    k_m = float(v.get("k_m", c["k_m"]))
    t_f = T_BRACKET[v["T"]]
    mu, rho, gravity = 1e-3, 1000.0, 9.81
    k_t = t_f * mu / (rho * gravity * c["a"])
    law = BrooksCorey(1e6, 2.0, 0.1, 0.0)
    liq = PhaseFluid(LinearisedDensity(rho, 2.2e9, 0.0, c["p0"], 293.15), _const(mu))
    gas = PhaseFluid(_const(100.0, "rho_g", "kg/m3"), _const(2e-5, "mu_g", "Pa s"))
    fault = Fault("plane", _marker(lambda x: np.isclose(x[2], 0.0)), c["a"], law,
                  porosity=c["phi_f"], permeability_t=k_t)  # fmt: skip
    rw = c["r_w"] + 1e-9
    well = FaultStateBoundary(
        "plane",
        _marker(lambda x: (np.isclose(x[0], 0.0) & (x[1] <= rw))
                | (np.isclose(x[1], 0.0) & (x[0] <= rw))),
        c["p_w"], 0.0, phases=("l",),
    )  # fmt: skip
    poro = Poromechanics(
        [PoroRegion(kd, g, biot, ks / (biot - phi), model=elastic_model(kd, g))],
        [DisplacementBC(2, 0), DisplacementBC(3, 1), DisplacementBC(4, 0),
         DisplacementBC(5, 1), DisplacementBC(6, 2)],
        degree=1,  # the mechanics only supply the poroelastic storage
    )  # fmt: skip
    fv = TwoPhaseFV(
        msh, [FVRegion((k_m, k_m, k_m), phi, law)], liq, gas, facet_tags=ft,
        boundaries=[StateBoundary(1, c["p0"], 0.0, phases=("l",)), well],
        dissolution=_dissolution(1e-3), mechanics=poro, faults=[fault],
    )  # fmt: skip
    fv.set_initial(c["p0"], 0.0, 0.0)
    return fv


def well_rate(fv: Any) -> float:
    """Injected volume rate of the full well [m³/s]: 4 × the inflow through the quarter well
    edges (rows of the Darcy operator centred within r_w of the axis on the fault)."""
    _, outflow, _ = fv._comp_assemble(jacobian=False)
    cen = fv._mpfa["l"]["op"].centre  # one row per facet (and fault edge), as MP-G2 uses it
    rw = CASE["r_w"] + 1e-9
    sel = (cen[:, 0] <= rw) & (cen[:, 1] <= rw) & (np.abs(cen[:, 2]) < 1e-9)
    return -4.0 * float(np.sum(outflow["b"][sel])) / 1000.0


def m1_pressure(fv: Any) -> float:
    """Fault pressure change at r = r_M1 on the diagonal (nearest fault cell) [Pa]."""
    fvv = fv.fault_values()
    x = fvv["x"]
    d = np.hypot(x[:, 0] - CASE["r_m1"] / np.sqrt(2.0), x[:, 1] - CASE["r_m1"] / np.sqrt(2.0))
    return float(fvv["p_l"][int(np.argmin(d))] - CASE["p0"])


def run(variant: str, out: Path | None = None, stop_at: float | None = None) -> dict[str, Any]:
    v = VARIANTS[variant]
    fv = build(variant)
    f = float(v.get("dt_factor", 1.0))
    hist: list[dict[str, float]] = []
    t0 = time.perf_counter()

    def cb(fv_: Any, r: Any) -> None:
        q = well_rate(fv_)
        hist.append({"t": fv_.t, "Q_m3s": q, "Q_ml_min": q / ML_MIN,
                     "dp_m1": m1_pressure(fv_), "newton": r.iterations})  # fmt: skip
        h = hist[-1]
        print(f"{h['t'] / DAY:.3f} d  Q {h['Q_ml_min']:.4g} ml/min  dp_M1 {h['dp_m1'] / 1e6:.4g} "
              f"MPa  it {r.iterations}  {time.perf_counter() - t0:.0f} s", flush=True)  # fmt: skip

    marks = [d * DAY for d in (5.0, 120.0)]
    t_end = CASE["t_end"] if stop_at is None else stop_at
    failure = None
    try:
        for t_stop in [*(m for m in marks if m < t_end), t_end]:
            if fv.t < t_stop * (1 - 1e-12):
                fv.run(t_stop, 60.0 * f, callback=cb, growth=1.3, dt_max=5.0 * DAY * f)
    except RuntimeError as exc:
        failure = str(exc)
    res = {"variant": variant, "config": v, "case": CASE, "history": hist,
           "steps": len(hist), "seconds": time.perf_counter() - t0, "failed": failure,
           "partial": failure is not None or stop_at is not None}  # fmt: skip
    if out is not None:
        out.mkdir(parents=True, exist_ok=True)
        name = variant if not res["partial"] else f"{variant}_partial"
        (out / f"{name}.json").write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8")
    return res


def _at(rec: dict[str, Any], day: float, key: str) -> float:
    h = rec["history"]
    best = min(h, key=lambda r: abs(r["t"] - day * DAY))
    return float(best[key])


def quantities(rec: dict[str, Any]) -> dict[str, float]:
    q5, q120 = _at(rec, 5.0, "Q_ml_min"), _at(rec, 120.0, "Q_ml_min")
    return {"Q5_ml_min": q5, "Q120_ml_min": q120, "ratio": q120 / q5,
            "dp_m1_120_MPa": _at(rec, 120.0, "dp_m1") / 1e6,
            "Q_end_ml_min": float(rec["history"][-1]["Q_ml_min"])}  # fmt: skip


def analyse(out_dir: Path) -> dict[str, Any]:
    files = [p for p in sorted(out_dir.glob("CSD-*.json")) if not p.stem.endswith("_partial")]
    recs = {p.stem: json.loads(p.read_text(encoding="utf-8")) for p in files}
    qs = {k: quantities(r) for k, r in recs.items()}
    res: dict[str, Any] = {"quantities": qs, "observed": OBS}
    # the mesh term: CSD-T2-h as designed; CSD-T2-hc (post hoc, §4l) when -h is missing
    h_case = "CSD-T2-h" if "CSD-T2-h" in qs else "CSD-T2-hc"
    need = ("CSD-T2", "CSD-T3", "CSD-T2-dt", h_case)
    res["mesh_variant"] = h_case
    if all(k in qs for k in need):
        cs1: dict[str, Any] = {}
        for key, obs in OBS.items():
            a, b = qs["CSD-T2"][key], qs["CSD-T3"][key]
            u = max(abs(a - qs["CSD-T2-dt"][key]), abs(a - qs[h_case][key]))
            lo, hi = min(a, b) - u, max(a, b) + u
            cs1[key] = {"band": [lo, hi], "U": u, "consistent": bool(lo <= obs <= hi),
                        "ratio_pred_obs": {k: q[key] / obs for k, q in qs.items()}}  # fmt: skip
        res["CS-1"] = cs1
    (out_dir / "csd_analysis.json").write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8")
    return res


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("variant", nargs="?", default="")
    ap.add_argument("--out", type=Path, default=Path("build") / "cs_d")
    ap.add_argument("--analyse", action="store_true")
    ap.add_argument("--stop-at-days", type=float, default=None)
    a = ap.parse_args(argv)
    if a.analyse:
        print(json.dumps(analyse(a.out), indent=1))
        return 0
    stop = None if a.stop_at_days is None else a.stop_at_days * DAY
    r = run(a.variant, a.out, stop)
    print(a.variant, "steps", r["steps"], "seconds", round(r["seconds"]), "failed", r["failed"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
