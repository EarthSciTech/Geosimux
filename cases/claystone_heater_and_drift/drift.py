"""A disposal drift of the Mont Terri FE experiment, 100 years, nested levels.

Usage::

    python cases/claystone_heater_and_drift/drift.py CASE OUT_DIR
    python cases/claystone_heater_and_drift/drift.py --analyse OUT_DIR

2D plane strain across the drift: wall radius 1.5 m, outer radius 60 m, full annulus (the
bedding normal lies in the section at 45°). Excavation release over 1 day; heating from day 30
with 293 W/m (1 350 W per 4.6 m heater, Müller et al. 2017) for 3 years, then off. Wall drained
at atmospheric pressure; outer boundary fixed (u = 0, p₀, T₀). OPA L2bA with the skeleton
expansion of Gens et al. (2007) and its memoryless member L1A (the OPA L1 creep law); Q = 0 or
45 kJ/mol (bracket).
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

DAY = 86400.0
YEAR = 365.25 * DAY
R_W, R_OUT = 1.5, 60.0
S0, P0, T0 = 4.2e6, 0.9e6, 288.15
P_ATM = 0.1e6
POWER = 1350.0 / 4.6  # W per metre of heater (Müller et al. 2017)
T_HEAT_ON, T_HEAT_OFF = 30.0 * DAY, 30.0 * DAY + 3.0 * YEAR
T_END = 100.0 * YEAR
BEDDING_NORMAL = (math.cos(math.pi / 4), math.sin(math.pi / 4), 0.0)
L1_A, L1_N = 5.024706683e-12, 1.0  # configs/materials/clay/opa_hed_L1.yaml

CASES: dict[str, dict[str, Any]] = {}
for _lv in ("L1A", "L2bA"):
    for _q in (0, 45):
        CASES[f"D-{_lv}-Q{_q}"] = {"level": _lv, "Q": _q * 1e3}
CASES["D-L2bA-Q45-dt"] = {"level": "L2bA", "Q": 45e3, "dt_factor": 0.5}
CASES["D-L2bA-Q45-h"] = {"level": "L2bA", "Q": 45e3, "refine": 2}

OUT_YEARS = (0.1, 0.5, 1.0, 2.0, 3.0, 3.1, 3.5, 5.0, 10.0, 20.0, 30.0, 50.0, 70.0, 100.0)


def mesh(refine: int = 1) -> Any:
    """Full annulus, quadrilaterals, radial nodes graded towards the wall."""
    import basix.ufl
    import ufl
    from dolfinx import default_real_type
    from dolfinx import mesh as dmesh
    from mpi4py import MPI

    n_r, n_t = 30 * refine, 64 * refine
    s = np.linspace(0.0, 1.0, n_r + 1)
    r = R_W * (R_OUT / R_W) ** s  # geometric grading
    th = np.linspace(0.0, 2.0 * math.pi, n_t, endpoint=False)
    rr, tt = np.meshgrid(r, th, indexing="ij")
    pts = np.c_[(rr * np.cos(tt)).ravel(), (rr * np.sin(tt)).ravel()]
    cells = []
    for i in range(n_r):
        for j in range(n_t):
            jn = (j + 1) % n_t
            v00, v01 = i * n_t + j, i * n_t + jn
            v10, v11 = (i + 1) * n_t + j, (i + 1) * n_t + jn
            cells.append([v00, v10, v01, v11])  # basix quadrilateral order
    element = ufl.Mesh(
        basix.ufl.element("Lagrange", "quadrilateral", 1, shape=(2,), dtype=default_real_type)
    )
    return dmesh.create_mesh(
        MPI.COMM_SELF, np.asarray(cells, dtype=np.int64), element, pts.astype(default_real_type)
    )


def material(case: dict[str, Any]) -> Any:
    from geosimux.config.loader import load_material

    mat = load_material(ROOT / "configs/materials/clay/opa_hed3d_L2bA_ath.yaml")
    tr = mat.elastic.transverse.model_copy(update={"axis": BEDDING_NORMAL})  # type: ignore[union-attr]
    el = mat.elastic.model_copy(update={"transverse": tr})
    c = mat.constitutive
    creep = c.creep.model_copy(update={"Q": float(case["Q"])})  # type: ignore[union-attr]
    if case["level"] == "L1A":
        creep = creep.model_copy(update={"A": L1_A, "n": L1_N})
        cons = c.model_copy(update={"level": "L1A", "creep": creep, "isotropic": None})
    else:
        cons = c.model_copy(update={"creep": creep})
    return mat.model_copy(update={"elastic": el, "constitutive": cons})


def build(name: str) -> Any:
    from geosimux.constitutive.registry import build_model
    from geosimux.coupling.materials import Region, all_local_cells, properties_from_material
    from geosimux.coupling.thm_problem import THMProblem, THMSettings
    from geosimux.fluids.water import PolynomialWaterDensity, VogelWaterViscosity
    from geosimux.geometry.structured import boundary_facets
    from geosimux.loading.waveforms import PiecewiseLinear

    c = CASES[name]
    msh = mesh(int(c.get("refine", 1)))
    mat = material(c)
    region = Region("clay", all_local_cells(msh), build_model(mat), properties_from_material(mat))
    settings = THMSettings(
        "plane_strain",
        fluid_density=PolynomialWaterDensity.from_json(ROOT / "data/water/iapws95_lnrho_poly.json"),
        fluid_viscosity=VogelWaterViscosity.from_json(ROOT / "data/water/water_viscosity_fit.json"),
    )
    prob = THMProblem(msh, [region], settings)
    tol = 1e-6

    def radius(x: np.ndarray) -> np.ndarray:
        return np.asarray(np.hypot(x[0], x[1]))

    prob.boundary("wall", boundary_facets(msh, lambda x: np.abs(radius(x) - R_W) < tol))
    prob.boundary("outer", boundary_facets(msh, lambda x: np.abs(radius(x) - R_OUT) < 1e-4))
    prob.add_normal_load("wall", PiecewiseLinear((0.0, DAY), (S0, 0.0)))
    for d in range(2):
        prob.add_dirichlet("M", "outer", 0.0, component=d)
    prob.add_dirichlet("H", "wall", PiecewiseLinear((0.0, DAY), (P0, P_ATM)))
    prob.add_dirichlet("H", "outer", P0)
    prob.add_dirichlet("T", "outer", T0)
    q = -POWER / (2.0 * math.pi * R_W)  # outward flux (heat into the rock)
    prob.add_heat_flux(
        "wall",
        PiecewiseLinear(
            (T_HEAT_ON, T_HEAT_ON + DAY, T_HEAT_OFF, T_HEAT_OFF + DAY), (0.0, q, q, 0.0)
        ),
    )
    prob.set_initial_state(stress=-S0 * np.eye(3), pressure=P0, temperature=T0)
    return prob


def probes(prob: Any) -> dict[str, float]:
    from geosimux.io.thm_output import point_value

    n = np.asarray(BEDDING_NORMAL[:2])
    b = np.array([n[1], -n[0]])
    out: dict[str, float] = {}
    for tag, d in (("b", b), ("n", n)):
        up = [point_value("M", tuple(R_W * d), k)(prob) for k in range(2)]
        um = [point_value("M", tuple(-R_W * d), k)(prob) for k in range(2)]
        out[f"conv_{tag}"] = -float((np.asarray(up) - np.asarray(um)) @ d) / (2.0 * R_W)
        out[f"T_wall_{tag}"] = point_value("T", tuple(R_W * d))(prob)
        for dist in (1.0, 3.0, 5.0):
            out[f"p_{tag}_{dist:g}m"] = point_value("H", tuple((R_W + dist) * d))(prob)
    return out


def run(name: str, out_dir: str) -> int:
    from geosimux.solvers.time_control import TimeStepPolicy

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    c = CASES[name]
    fac = float(c.get("dt_factor", 1.0))
    t_wall = time.time()
    status, msg = "completed", ""
    hist: list[dict[str, Any]] = []
    rec: dict[str, Any] = {}
    try:
        prob = build(name)
        marks = sorted({y * YEAR for y in OUT_YEARS} | set(np.arange(0.0, 3.2, 0.05) * YEAR))
        policy = TimeStepPolicy(
            dt_initial=600.0 * fac,
            dt_min=1.0,
            dt_max=20.0 * DAY * fac,
            max_dgamma=2e-4,
            max_dp=0.25e6,
            max_dT=2.0,
        )
        nxt = [0]
        targets = [m for m in marks if m > 0.0]

        def on_accept(t_acc: float, _m: Any) -> None:
            while nxt[0] < len(targets) and t_acc >= targets[nxt[0]] - 1.0:
                nxt[0] += 1
                hist.append({"year": t_acc / YEAR, **probes(prob)})

        rep = prob.run(T_END, policy, on_accept=on_accept, t_start=0.0, extra_breakpoints=marks)
        rec = {"n_accepted": rep.n_accepted, "n_rejected": rep.n_rejected}
        cum = prob.cumulative.get("energy")
        if cum:
            rec["energy_cumulative_J_per_m"] = dict(cum)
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


def _at(r: dict[str, Any], key: str, year: float) -> float:
    ys = np.array([h["year"] for h in r["history"]])
    vs = np.array([h[key] for h in r["history"]])
    return float(np.interp(year, ys, vs))


def analyse(out_dir: str) -> dict[str, Any]:
    d = Path(out_dir)
    rs = {}
    for p in sorted(d.glob("D-*.json")):
        r = json.loads(p.read_text(encoding="utf-8"))
        if r.get("status") == "completed" and r["history"]:
            rs[r["case"]] = r
    res: dict[str, Any] = {"status": sorted(rs)}
    m: dict[str, Any] = {}
    for k, r in rs.items():
        row = {f"conv_{t}_{y:g}y": _at(r, f"conv_{t}", y) for t in ("b", "n") for y in (3, 10, 100)}
        row["T_wall_max_C"] = max(max(h["T_wall_b"], h["T_wall_n"]) for h in r["history"]) - 273.15
        for key in ("p_b_1m", "p_b_3m", "p_b_5m", "p_n_1m", "p_n_3m", "p_n_5m"):
            row[f"{key}_max_MPa"] = max(h[key] for h in r["history"]) / 1e6
        m[k] = row
    res["metrics"] = m
    base = "D-L2bA-Q45"
    if all(k in m for k in (base, base + "-dt", base + "-h")):
        u = {
            t: max(
                abs(m[base][f"conv_{t}_100y"] - m[base + "-dt"][f"conv_{t}_100y"]),
                abs(m[base][f"conv_{t}_100y"] - m[base + "-h"][f"conv_{t}_100y"]),
            )
            for t in ("b", "n")
        }
        res["U_conv_100y"] = u
        dec = {}
        for q in (0, 45):
            a, b = m.get(f"D-L2bA-Q{q}"), m.get(f"D-L1A-Q{q}")
            if a and b:
                dec[f"Q{q}"] = {
                    t: {
                        "difference": a[f"conv_{t}_100y"] - b[f"conv_{t}_100y"],
                        "supported": bool(
                            abs(a[f"conv_{t}_100y"] - b[f"conv_{t}_100y"]) > 2.0 * u[t]
                        ),
                    }
                    for t in ("b", "n")
                }
        res["H-W4"] = dec
    (d / "d8_analysis.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps(res, indent=1)[:3000])
    return res


if __name__ == "__main__":
    if sys.argv[1] == "--analyse":
        analyse(sys.argv[2])
    elif sys.argv[1] == "--list":
        print(" ".join(CASES))
    else:
        sys.exit(run(sys.argv[1], sys.argv[2]))
