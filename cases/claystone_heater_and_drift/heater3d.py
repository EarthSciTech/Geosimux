"""3D HE-D heater test with bedding anisotropy.

Usage::

    python cases/claystone_heater_and_drift/heater3d.py CASE OUT_DIR [--until DAY]
    python cases/claystone_heater_and_drift/heater3d.py --list

The conduction cases T-iso, T-ani, T-ani-h, T-ani-dt are in ``cases/claystone_heater_and_drift/heater3d_conduction.py``.

Quarter model in the bedding frame: x along the bedding trace in the cross-section (dip 45°,
strike parallel to D0, Gens et al. 2007 Fig. 5), y along the bedding normal, z along D0 from the
HE-D niche. With the material axes on the coordinate axes and an isotropic initial stress the
planes x = 0 and y = 0 are mirror planes. History, loads and the rest of the set-up as the
axisymmetric cases (``cases/claystone_heater_and_drift/heater_cases.py``). Writes OUT_DIR/CASE.json.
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
sys.path.insert(0, str(Path(__file__).resolve().parent))
import heater_cases as A  # noqa: E402

DAY, T0_DAY = A.DAY, A.T0_DAY
R_B, R_OUT, Z_TOP, Z_END = A.R_B, A.R_OUT, A.Z_TOP, A.Z_END
H1, H2 = A.H1, A.H2
S0, P0, T0, P_ATM, RAMP = A.S0, A.P0, A.T0, A.P_ATM, A.RAMP
LAM_PAR, LAM_PER, LAM_ISO = 2.8, 1.6, 2.2
"""Gens et al. (2007) Table 5: λ parallel and perpendicular to bedding; axisymmetric 2.2."""

_D = json.loads((ROOT / "data/clay/hed_gens2007.json").read_text(encoding="utf-8"))
SENSORS = {
    k: (abs(v["s_m"]), abs(v["n_m"]), _D["sensors"][k]["y_m"])
    for k, v in _D["sensors_fig5_xy"]["points"].items()
    if k in ("D03", "D14", "D15", "D16", "D17")
}
"""(|s|, |n|, z) of each sensor; the quarter model folds the four quadrants (mirror planes)."""

WALL_ANGLES = (0.0, 22.5, 45.0, 67.5, 90.0)

CASES: dict[str, dict[str, Any]] = {
    # coupled THM, Q1 displacements
    "M-iso": {"material": "opa_hed_L2bE", "lam": "iso"},
    "M-ani": {"material": "opa_hed3d_L2bA", "lam": "ani"},
    "M-ani-Q40": {"material": "opa_hed3d_L2bA_Q40", "lam": "ani"},
    "M-ani-dt": {"material": "opa_hed3d_L2bA", "lam": "ani", "dt_max": 0.5},
    # anisotropic skeleton thermal expansion (Gens et al. 2007 Table 5)
    "M-ani-ath": {"material": "opa_hed3d_L2bA_ath", "lam": "ani"},
}


def axis_nodes(breaks: list[float], counts: list[int], grade: list[float]) -> np.ndarray:
    from geosimux.geometry.structured import axis_nodes as nodes

    return np.asarray(nodes(breaks, counts, grade), dtype=float)


def mesh(refine: int = 1) -> tuple[Any, float]:
    """Quarter-cylinder O-grid hexahedral mesh; returns the mesh and the arc/chord factor of
    the wall facets (the heat flux is scaled by it so the facets carry the exact power)."""
    import basix.ufl
    import ufl
    from dolfinx import default_real_type
    from dolfinx import mesh as dmesh
    from mpi4py import MPI

    k = int(refine)
    m = 4 * k  # core m × m cells; 2m segments along the quarter arc
    u = np.linspace(0.0, 1.0, m + 1)
    uu, vv = np.meshgrid(u, u, indexing="ij")
    # elliptical grid mapping (square → disk): the edges u = 1 and v = 1 land on the arc
    cx = R_B * uu * np.sqrt(1.0 - 0.5 * vv**2)
    cy = R_B * vv * np.sqrt(1.0 - 0.5 * uu**2)
    core = np.c_[cx.ravel(), cy.ravel()]

    def cid(i: int, j: int) -> int:
        return i * (m + 1) + j

    arc = [cid(m, j) for j in range(m + 1)] + [cid(i, m) for i in range(m - 1, -1, -1)]
    theta = np.arctan2(core[arc, 1], core[arc, 0])
    rr = axis_nodes([R_B, 0.5, 2.0, 5.0, R_OUT], [8 * k, 8 * k, 5 * k, 5 * k], [-5, -3, -2, -2])
    pts2 = [core]
    aid = {}
    nxt = len(core)
    for i in range(1, len(rr)):
        ring = np.c_[rr[i] * np.cos(theta), rr[i] * np.sin(theta)]
        pts2.append(ring)
        for j in range(len(theta)):
            aid[(i, j)] = nxt + j
        nxt += len(theta)
    for j in range(len(theta)):
        aid[(0, j)] = arc[j]
    p2 = np.vstack(pts2)
    quads, is_core = [], []
    for i in range(m):
        for j in range(m):
            quads.append([cid(i, j), cid(i + 1, j), cid(i, j + 1), cid(i + 1, j + 1)])
            is_core.append(True)
    for i in range(len(rr) - 1):
        for j in range(len(theta) - 1):
            quads.append([aid[(i, j)], aid[(i + 1, j)], aid[(i, j + 1)], aid[(i + 1, j + 1)]])
            is_core.append(False)
    zz = axis_nodes(
        [0.0, 4.0, 8.0, H1[1], H2[0], H2[1], Z_END, 17.0, Z_TOP],
        [3 * k, 6 * k, 6 * k, 2 * k, 6 * k, 3 * k, 4 * k, 4 * k],
        [3.0, 1.0, 1.0, 1.0, 1.0, 1.0, -3.0, -3.0],
    )
    n2 = len(p2)
    pts = np.vstack([np.c_[p2, np.full(n2, z)] for z in zz])
    cells = []
    for lz in range(len(zz) - 1):
        zc = 0.5 * (zz[lz] + zz[lz + 1])
        for q, c in zip(quads, is_core, strict=True):
            if c and zc < Z_END:
                continue
            cells.append([lz * n2 + v for v in q] + [(lz + 1) * n2 + v for v in q])
    cells_a = np.asarray(cells, dtype=np.int64)
    used = np.unique(cells_a)
    remap = -np.ones(len(pts), dtype=np.int64)
    remap[used] = np.arange(len(used))
    element = ufl.Mesh(
        basix.ufl.element("Lagrange", "hexahedron", 1, shape=(3,), dtype=default_real_type)
    )
    msh = dmesh.create_mesh(
        MPI.COMM_SELF, remap[cells_a], element, pts[used].astype(default_real_type)
    )
    chords = 2.0 * np.sin(0.5 * np.diff(theta))
    return msh, float((0.5 * math.pi) / np.sum(chords))


def build(name: str) -> Any:
    from geosimux.config.loader import load_material
    from geosimux.constitutive.registry import build_model
    from geosimux.coupling.materials import Region, all_local_cells, properties_from_material
    from geosimux.coupling.thm_problem import THMProblem, THMSettings
    from geosimux.fluids.water import PolynomialWaterDensity, VogelWaterViscosity
    from geosimux.geometry.structured import boundary_facets
    from geosimux.loading.heaters import heater_wall_flux
    from geosimux.loading.waveforms import PiecewiseLinear

    c = CASES[name]
    msh, arc_factor = mesh(int(c.get("refine", 1)))
    fields = tuple(c.get("fields", ("M", "H", "T")))
    mat = load_material(
        ROOT / "configs/materials/clay" / f"{c.get('material', 'opa_hed_L2bE')}.yaml"
    )
    if c["lam"] == "ani":
        ratios = (LAM_PAR / LAM_ISO, LAM_PER / LAM_ISO, LAM_PAR / LAM_ISO)
    else:
        ratios = (1.0, 1.0, 1.0)
    props = properties_from_material(mat, lambda_ratios=ratios)
    region = Region("clay", all_local_cells(msh), build_model(mat), props)
    thermal_only = "H" not in fields
    settings = THMSettings(
        "three_dimensional",
        fields=fields,
        u_degree=1,
        fluid_density=None
        if thermal_only
        else PolynomialWaterDensity.from_json(ROOT / "data/water/iapws95_lnrho_poly.json"),
        fluid_viscosity=None
        if thermal_only
        else VogelWaterViscosity.from_json(ROOT / "data/water/water_viscosity_fit.json"),
        inactive_pressure=P0,
    )
    prob = THMProblem(msh, [region], settings)
    tol = 1e-6

    def radius(x: np.ndarray) -> np.ndarray:
        return np.hypot(x[0], x[1])

    def on_wall(x: np.ndarray, lo: float = 0.0, hi: float = Z_END) -> np.ndarray:
        return (np.abs(radius(x) - R_B) < tol) & (x[2] >= lo - tol) & (x[2] <= hi + tol)

    reg = {
        "h1": boundary_facets(msh, lambda x: on_wall(x, *H1)),
        "h2": boundary_facets(msh, lambda x: on_wall(x, *H2)),
        "wall_a": boundary_facets(msh, lambda x: on_wall(x, 0.0, H1[0])),
        "wall_b": boundary_facets(msh, lambda x: on_wall(x, H1[1], H2[0])),
        "wall_c": boundary_facets(msh, lambda x: on_wall(x, H2[1], Z_END)),
        "end": boundary_facets(
            msh, lambda x: (np.abs(x[2] - Z_END) < tol) & (radius(x) <= R_B + tol)
        ),
        "outer": boundary_facets(msh, lambda x: np.abs(radius(x) - R_OUT) < 1e-6 * R_OUT),
        "top": boundary_facets(msh, lambda x: np.abs(x[2] - Z_TOP) < tol),
        "niche": boundary_facets(msh, lambda x: np.abs(x[2]) < tol),
        "sym_x": boundary_facets(msh, lambda x: np.abs(x[0]) < tol),
        "sym_y": boundary_facets(msh, lambda x: np.abs(x[1]) < tol),
    }
    for key, v in reg.items():
        prob.boundary(key, v)
    if not thermal_only:
        prob.boundary(
            "hole",
            np.concatenate([reg[k] for k in ("h1", "h2", "wall_a", "wall_b", "wall_c", "end")]),
        )
    tau = A.tau
    if thermal_only:
        for comp in (0, 1, 2):
            prob.add_point_dirichlet("M", lambda x: np.full(x.shape[1], True), 0.0, component=comp)
    else:
        exc = PiecewiseLinear((tau(-29.0), tau(-27.75)), (S0, 0.0))
        packer_h1 = PiecewiseLinear(
            (tau(-29.0), tau(-27.75), tau(-23.75), tau(-23.75 + 0.1)), (S0, 0.0, 0.0, 1e6)
        )
        packer_h2 = PiecewiseLinear(
            (tau(-29.0), tau(-27.75), tau(-23.75), tau(-23.75 + 0.1), tau(109.0), tau(109.1)),
            (S0, 0.0, 0.0, 1e6, 1e6, 0.0),
        )
        for key in ("wall_a", "wall_b", "wall_c", "end"):
            prob.add_normal_load(key, exc)
        prob.add_normal_load("h1", packer_h1)
        prob.add_normal_load("h2", packer_h2)
        prob.add_normal_load("outer", S0)
        prob.add_dirichlet("M", "sym_x", 0.0, component=0)
        prob.add_dirichlet("M", "sym_y", 0.0, component=1)
        prob.add_dirichlet("M", "niche", 0.0, component=2)
        prob.add_dirichlet("M", "top", 0.0, component=2)
        drain = PiecewiseLinear((tau(-29.0), tau(-27.75)), (P0, P_ATM))
        prob.add_dirichlet("H", "hole", drain)
        prob.add_dirichlet("H", "outer", P0)
        prob.add_dirichlet("H", "top", P0)
    prob.add_dirichlet("T", "outer", T0)
    prob.add_dirichlet("T", "top", T0)
    knots_d = [-29.0, 0.0, RAMP, 91.0, 91.0 + RAMP, 339.0, 339.0 + RAMP, 518.0]
    pw = PiecewiseLinear(
        tuple(tau(d) for d in knots_d), tuple(arc_factor * A.power_w(d) for d in knots_d)
    )
    for key in ("h1", "h2"):
        prob.add_heat_flux(key, heater_wall_flux(pw, R_B, H1[1] - H1[0]))
    prob.set_initial_state(stress=-S0 * np.eye(3), pressure=P0, temperature=T0)
    return prob


def probes(prob: Any, fields: tuple[str, ...]) -> dict[str, float]:
    from geosimux.io.thm_output import point_value

    out: dict[str, float] = {}
    for key, pt in SENSORS.items():
        out[f"T_{key}"] = point_value("T", pt)(prob)
        if "H" in fields:
            out[f"p_{key}"] = point_value("H", pt)(prob)
    for hname, zc in (("H1", 9.0), ("H2", 11.8)):
        vals = [
            point_value(
                "T", (R_B * math.cos(math.radians(a)), R_B * math.sin(math.radians(a)), zc)
            )(prob)
            for a in WALL_ANGLES
        ]
        out[f"T_{hname}"] = float(np.mean(vals))
        out[f"T_{hname}_par"], out[f"T_{hname}_per"] = vals[0], vals[-1]
    if "H" in fields:
        for lab, pt, comp in (
            ("ux_s1.0_z10.4", (1.0, 0.0, 10.4), 0),
            ("uy_n1.0_z10.4", (0.0, 1.0, 10.4), 1),
            ("ux_wall_z5", (R_B, 0.0, 5.0), 0),
            ("uy_wall_z5", (0.0, R_B, 5.0), 1),
        ):
            out[lab] = point_value("M", pt, comp)(prob)
    return out


def main(name: str, out_dir: str, until_day: float | None = None) -> int:
    from geosimux.solvers.time_control import TimeStepPolicy

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    c = CASES[name]
    fields = tuple(c.get("fields", ("M", "H", "T")))
    t_wall = time.time()
    status, msg = "completed", ""
    hist: list[dict[str, Any]] = []
    rec: dict[str, Any] = {}
    try:
        prob = build(name)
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
                hist.append({"day": float(day), **probes(prob, fields)})

        rep = prob.run(A.tau(end_day), policy, on_accept=on_accept, t_start=0.0)
        rec = {
            "energy_cumulative_J": dict(prob.cumulative["energy"]),
            "n_accepted": rep.n_accepted,
            "n_rejected": rep.n_rejected,
            "n_cells": int(prob.msh.topology.index_map(3).size_local),
        }
    except Exception as exc:  # report, do not hide
        import traceback

        status, msg = "failed", f"{type(exc).__name__}: {exc}"[:600]
        traceback.print_exc()
    res = {
        "case": name,
        "config": {k: (list(v) if isinstance(v, tuple) else v) for k, v in c.items()},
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
