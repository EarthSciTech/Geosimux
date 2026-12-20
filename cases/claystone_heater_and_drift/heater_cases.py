"""HE-D heater test cases (axisymmetric THM, IAPWS water, claystone branches).

Usage::

    python cases/claystone_heater_and_drift/heater_cases.py CASE OUT_DIR [--until DAY]
    python cases/claystone_heater_and_drift/heater_cases.py --list

Geometry, history and initial state follow Gens et al. (2007) Table 4, Fig. 5 and their
axisymmetric analysis A1 (doi:10.1680/geot.2007.57.2.207).
Model time τ = day + 29 (the excavation of D0 starts at day −29). Writes OUT_DIR/CASE.json with
the probe histories (sensors D03, D14–D17; heater walls; displacements) and the energy budget.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

DAY = 86400.0
T0_DAY = -29.0
R_B, R_OUT, Z_TOP, Z_END = 0.15, 14.0, 24.0, 14.0
H1, H2 = (8.0, 10.0), (10.8, 12.8)
S0, P0, T0 = 4.2e6, 0.9e6, 288.15
P_ATM = 0.1e6
RAMP = 0.01  # day; power and pressure changes (positive durations)
SENSORS = {
    "D03": (1.11, 8.0),
    "D14": (0.775, 12.3),
    "D15": (0.952, 11.8),
    "D16": (1.42, 11.2),
    "D17": (2.96, 12.2),
}
EXTRA = {
    "T_H1": ("T", (R_B, 9.0), None),
    "T_H2": ("T", (R_B, 11.8), None),
    "ur_wall_z5": ("M", (R_B, 5.0), 0),
    "ur_wall_H2": ("M", (R_B, 11.8), 0),
    "ur_r0.5_z10.4": ("M", (0.5, 10.4), 0),
    "ur_r1.0_z10.4": ("M", (1.0, 10.4), 0),
    "ur_r1.5_z10.4": ("M", (1.5, 10.4), 0),
    "p_r0.5_z10.4": ("H", (0.5, 10.4), None),
}

CASES: dict[str, dict[str, Any]] = {
    "OPA-L0": {"material": "opa_hed_L0"},
    "OPA-L1": {"material": "opa_hed_L1"},
    "OPA-E": {"material": "opa_hed_L2bE"},
    "OPA-E-cb": {"material": "opa_hed_L2bE", "water": "constant"},
    "OPA-E-h": {"material": "opa_hed_L2bE", "refine": 2},
    "OPA-E-dt": {"material": "opa_hed_L2bE", "dt_max": 0.5},
    "COX-L0": {"material": "cox_bure_L0"},
    "COX-L1": {"material": "cox_bure_L1"},
    "COX-E": {"material": "cox_bure_L2bE"},
}


def tau(day: float) -> float:
    return (day - T0_DAY) * DAY


def power_w(day: float) -> float:
    """Power per heater [W] (Table 4): 325 W days 0–91, 975 W days 91–339, then off."""
    knots = [
        (-1e9, 0.0),
        (0.0, 0.0),
        (RAMP, 325.0),
        (91.0, 325.0),
        (91.0 + RAMP, 975.0),
        (339.0, 975.0),
        (339.0 + RAMP, 0.0),
        (1e9, 0.0),
    ]
    return float(np.interp(day, [k[0] for k in knots], [k[1] for k in knots]))


def mesh(refine: int) -> Any:
    """Structured graded quadrilateral mesh of [0, R_OUT] × [0, Z_TOP] without the borehole
    [0, R_B] × [0, Z_END]. Grid lines at r = R_B and at the heater ends; radial
    cells graded from 12 mm at the wall (``refine`` = 1); ``refine`` multiplies every count."""
    import basix.ufl
    import ufl
    from dolfinx import default_real_type
    from dolfinx import mesh as dmesh
    from mpi4py import MPI

    from geosimux.geometry.structured import axis_nodes

    k = int(refine)
    r = axis_nodes(
        [0.0, R_B, 0.5, 2.0, 5.0, R_OUT],
        [3 * k, 10 * k, 12 * k, 8 * k, 9 * k],
        [1.0, -6.0, -4.0, -2.0, -2.0],
    )
    z = axis_nodes(
        [0.0, 4.0, 8.0, H1[1], H2[0], H2[1], Z_END, 17.0, Z_TOP],
        [8 * k, 16 * k, 10 * k, 4 * k, 10 * k, 6 * k, 10 * k, 8 * k],
        [3.0, 1.0, 1.0, 1.0, 1.0, 1.0, -3.0, -3.0],
    )
    nr = len(r)
    xx, zz = np.meshgrid(r, z, indexing="xy")
    pts = np.c_[xx.ravel(), zz.ravel()]
    cells = []
    for j in range(len(z) - 1):
        for i in range(nr - 1):
            rc, zc = 0.5 * (r[i] + r[i + 1]), 0.5 * (z[j] + z[j + 1])
            if rc < R_B and zc < Z_END:
                continue
            v0 = j * nr + i
            cells.append([v0, v0 + 1, v0 + nr, v0 + nr + 1])  # basix quadrilateral order
    cells_a = np.asarray(cells, dtype=np.int64)
    used = np.unique(cells_a)
    remap = -np.ones(len(pts), dtype=np.int64)
    remap[used] = np.arange(len(used))
    element = ufl.Mesh(
        basix.ufl.element("Lagrange", "quadrilateral", 1, shape=(2,), dtype=default_real_type)
    )
    return dmesh.create_mesh(
        MPI.COMM_SELF, remap[cells_a], element, pts[used].astype(default_real_type)
    )


def build(name: str) -> tuple[Any, list[float]]:
    from geosimux.config.loader import load_material
    from geosimux.constitutive.registry import build_model
    from geosimux.coupling.materials import Region, all_local_cells, properties_from_material
    from geosimux.coupling.thm_problem import THMProblem, THMSettings
    from geosimux.fluids.water import PolynomialWaterDensity
    from geosimux.geometry.structured import boundary_facets
    from geosimux.loading.heaters import heater_wall_flux
    from geosimux.loading.waveforms import PiecewiseLinear

    c = CASES[name]
    msh = mesh(int(c.get("refine", 1)))
    mat = load_material(ROOT / "configs/materials/clay" / f"{c['material']}.yaml")
    region = Region("clay", all_local_cells(msh), build_model(mat), properties_from_material(mat))
    rho_w = (
        None
        if c.get("water") == "constant"
        else PolynomialWaterDensity.from_json(ROOT / "data/water/iapws95_lnrho_poly.json")
    )
    prob = THMProblem(msh, [region], THMSettings("axisymmetric", fluid_density=rho_w))
    tol = 1e-6

    def on_wall(x: np.ndarray, lo: float = 0.0, hi: float = Z_END) -> np.ndarray:
        return (np.abs(x[0] - R_B) < tol) & (x[1] >= lo - tol) & (x[1] <= hi + tol)

    def end_face(x: np.ndarray) -> np.ndarray:
        return (np.abs(x[1] - Z_END) < tol) & (x[0] <= R_B + tol)

    reg = {
        "h1": boundary_facets(msh, lambda x: on_wall(x, *H1)),
        "h2": boundary_facets(msh, lambda x: on_wall(x, *H2)),
        "wall_a": boundary_facets(msh, lambda x: on_wall(x, 0.0, H1[0])),
        "wall_b": boundary_facets(msh, lambda x: on_wall(x, H1[1], H2[0])),
        "wall_c": boundary_facets(msh, lambda x: on_wall(x, H2[1], Z_END)),
        "end": boundary_facets(msh, end_face),
        "outer": boundary_facets(msh, lambda x: np.abs(x[0] - R_OUT) < tol),
        "top": boundary_facets(msh, lambda x: np.abs(x[1] - Z_TOP) < tol),
        "niche": boundary_facets(msh, lambda x: (np.abs(x[1]) < tol) & (x[0] >= R_B - tol)),
        "axis": boundary_facets(msh, lambda x: (np.abs(x[0]) < tol) & (x[1] >= Z_END - tol)),
    }
    for k, v in reg.items():
        prob.boundary(k, v)
    prob.boundary(
        "hole", np.concatenate([reg[k] for k in ("h1", "h2", "wall_a", "wall_b", "wall_c", "end")])
    )
    t = lambda d: tau(d) / DAY  # noqa: E731
    exc = PiecewiseLinear((tau(-29.0), tau(-27.75)), (S0, 0.0))
    packer_h1 = PiecewiseLinear(
        (tau(-29.0), tau(-27.75), tau(-23.75), tau(-23.75 + 0.1)), (S0, 0.0, 0.0, 1e6)
    )
    packer_h2 = PiecewiseLinear(
        (tau(-29.0), tau(-27.75), tau(-23.75), tau(-23.75 + 0.1), tau(109.0), tau(109.1)),
        (S0, 0.0, 0.0, 1e6, 1e6, 0.0),
    )
    for k in ("wall_a", "wall_b", "wall_c", "end"):
        prob.add_normal_load(k, exc)
    prob.add_normal_load("h1", packer_h1)
    prob.add_normal_load("h2", packer_h2)
    prob.add_normal_load("outer", S0)
    prob.add_dirichlet("M", "axis", 0.0, component=0)
    prob.add_dirichlet("M", "niche", 0.0, component=1)
    prob.add_dirichlet("M", "top", 0.0, component=1)
    drain = PiecewiseLinear((tau(-29.0), tau(-27.75)), (P0, P_ATM))
    prob.add_dirichlet("H", "hole", drain)
    prob.add_dirichlet("H", "outer", P0)
    prob.add_dirichlet("H", "top", P0)
    prob.add_dirichlet("T", "outer", T0)
    prob.add_dirichlet("T", "top", T0)
    knots_d = [-29.0, 0.0, RAMP, 91.0, 91.0 + RAMP, 339.0, 339.0 + RAMP, 518.0]
    pw = PiecewiseLinear(tuple(tau(d) for d in knots_d), tuple(power_w(d) for d in knots_d))
    for k in ("h1", "h2"):
        prob.add_heat_flux(k, heater_wall_flux(pw, R_B, H1[1] - H1[0]))
    prob.set_initial_state(stress=-S0 * np.eye(3), pressure=P0, temperature=T0)
    _ = t
    return prob, knots_d


def probes(prob: Any) -> dict[str, float]:
    from geosimux.io.thm_output import point_value

    out = {}
    for k, (r, z) in SENSORS.items():
        out[f"p_{k}"] = point_value("H", (r, z))(prob)
        out[f"T_{k}"] = point_value("T", (r, z))(prob)
    for k, (f, pt, comp) in EXTRA.items():
        out[k] = point_value(f, pt, comp)(prob)
    return out


def main(name: str, out_dir: str, until_day: float | None = None) -> int:
    from geosimux.solvers.time_control import TimeStepPolicy

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    c = CASES[name]
    t_wall = time.time()
    status, msg = "completed", ""
    hist: list[dict[str, Any]] = []
    rec: dict[str, Any] = {}
    try:
        prob, _ = build(name)
        end_day = 518.0 if until_day is None else until_day
        out_days = [float(d) for d in np.arange(-28.0, end_day + 1e-9, 1.0)]
        dt_max = float(c.get("dt_max", 1.0)) * DAY
        policy = TimeStepPolicy(
            dt_initial=600.0, dt_min=1.0, dt_max=dt_max, max_dgamma=2e-4, max_dp=0.25e6, max_dT=2.0
        )
        nxt = [0]

        def on_accept(t_acc: float, _m: Any) -> None:
            day = t_acc / DAY + T0_DAY
            while nxt[0] < len(out_days) and day >= out_days[nxt[0]] - 1e-6:
                nxt[0] += 1
                hist.append({"day": float(day), **probes(prob)})

        rep = prob.run(tau(end_day), policy, on_accept=on_accept, t_start=0.0)
        rec_steps = {"n_accepted": rep.n_accepted, "n_rejected": rep.n_rejected}
        cum = prob.cumulative["energy"]
        rec = {
            "energy_cumulative_J_per_rad": dict(cum),
            **rec_steps,
            "n_cells": int(prob.msh.topology.index_map(2).size_local),
        }
    except Exception as exc:  # report, do not hide
        import traceback

        status, msg = "failed", f"{type(exc).__name__}: {exc}"[:600]
        traceback.print_exc()
    res = {
        "case": name,
        "config": c,
        "status": status,
        "message": msg,
        "wall_s": time.time() - t_wall,
        "history": hist,
        **rec,
    }
    (out / f"{name}.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    print(f"{name}: {status} {msg} rows={len(hist)} wall={res['wall_s']:.0f}s")
    return 0 if status == "completed" else 1


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--list":
        print(" ".join(CASES))
        sys.exit(0)
    until = float(sys.argv[sys.argv.index("--until") + 1]) if "--until" in sys.argv else None
    sys.exit(main(sys.argv[1], sys.argv[2], until))
