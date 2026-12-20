"""3D HE-D conduction cases (T-iso, T-ani, T-ani-h, T-ani-dt).

Usage::

    python cases/claystone_heater_and_drift/heater3d_conduction.py CASE OUT_DIR

Linear transient conduction on the quarter mesh of ``cases/claystone_heater_and_drift/heater3d.py``:
(ρc)_eff ∂T/∂t − ∇·(λ_eff ∇T) = 0, heater wall flux P(t)/(2π r_b L) (times the arc/chord
factor), T = T₀ on the outer and top boundaries, adiabatic elsewhere. (ρc)_eff and λ_eff are
those of the THM problem with constant porosity (no flow). Backward Euler; the
operator is factorised once per step size. The THM coupling does not change the conduction in
these cases (no advection without flow; the reversible coupling is off), so the field equals
the THM temperature field of a case with fixed displacements and no flow.
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import itertools

import heater3d as H

DAY = H.DAY
CASES: dict[str, dict[str, Any]] = {
    "T-iso": {"lam": "iso"},
    "T-ani": {"lam": "ani"},
    "T-ani-h": {"lam": "ani", "refine": 2},
    "T-ani-dt": {"lam": "ani", "dt_scale": 0.5},
}
CHANGES = (0.0, 91.0, 339.0)
"""Power changes [day]; steps restart small after each (heating starts at day 0)."""


def schedule(dt_scale: float = 1.0) -> list[float]:
    """Step ends [day] over days 0–518: 0.01 day after each change, doubling to 0.5 day."""
    ends: list[float] = []
    t = 0.0
    seg = [*CHANGES, 518.0]
    for a, b in itertools.pairwise(seg):
        t, dt = a, 0.01 * dt_scale
        while t < b - 1e-9:
            nxt = min(t + dt, b)
            # land on whole days so the probes are taken there
            nd = math.floor(t + 1e-9) + 1.0
            if t < nd < nxt - 1e-9:
                nxt = nd
            ends.append(nxt)
            t = nxt
            dt = min(2.0 * dt, 0.5 * dt_scale)
    return ends


def main(name: str, out_dir: str) -> int:
    import ufl
    from dolfinx import fem, geometry
    from dolfinx.fem.petsc import apply_lifting, assemble_matrix, assemble_vector, set_bc
    from petsc4py import PETSc

    from geosimux.config.loader import load_material
    from geosimux.coupling.materials import properties_from_material
    from geosimux.geometry.structured import boundary_facets
    from geosimux.solvers.petsc_options import default_lu_package

    c = CASES[name]
    t_wall = time.time()
    msh, arc = H.mesh(int(c.get("refine", 1)))
    mat = load_material(H.ROOT / "configs/materials/clay/opa_hed_L0.yaml")
    p = properties_from_material(mat)
    lam_eff = (1.0 - p.phi0) * p.lambda_s + p.phi0 * p.lambda_f
    if c["lam"] == "ani":
        shape = np.diag([H.LAM_PAR / H.LAM_ISO, H.LAM_PER / H.LAM_ISO, H.LAM_PAR / H.LAM_ISO])
    else:
        shape = np.eye(3)
    rho_c = (1.0 - p.phi0) * p.rho_s * p.c_s + p.phi0 * p.rho_f0 * p.c_f
    V = fem.functionspace(msh, ("Lagrange", 1))
    T, v = ufl.TrialFunction(V), ufl.TestFunction(V)
    Tn = fem.Function(V)
    Tn.x.array[:] = H.T0
    lam = fem.Constant(msh, (lam_eff * shape).astype(PETSc.ScalarType))
    dt_c = fem.Constant(msh, PETSc.ScalarType(1.0))
    q_c = fem.Constant(msh, PETSc.ScalarType(0.0))
    tol = 1e-6

    def on_heater(x: np.ndarray, lo: float, hi: float) -> np.ndarray:
        r = np.hypot(x[0], x[1])
        return (np.abs(r - H.R_B) < tol) & (x[2] >= lo - tol) & (x[2] <= hi + tol)

    from dolfinx.mesh import meshtags

    f1 = boundary_facets(msh, lambda x: on_heater(x, *H.H1))
    f2 = boundary_facets(msh, lambda x: on_heater(x, *H.H2))
    fac = np.concatenate([f1, f2])
    order = np.argsort(fac)
    tags = meshtags(msh, 2, fac[order].astype(np.int32), np.ones(fac.size, dtype=np.int32))
    ds = ufl.Measure("ds", domain=msh, subdomain_data=tags)
    outer = boundary_facets(msh, lambda x: np.abs(np.hypot(x[0], x[1]) - H.R_OUT) < 1e-6 * H.R_OUT)
    top = boundary_facets(msh, lambda x: np.abs(x[2] - H.Z_TOP) < tol)
    dofs = fem.locate_dofs_topological(V, 2, np.concatenate([outer, top]))
    bc = fem.dirichletbc(PETSc.ScalarType(H.T0), dofs, V)
    a = fem.form(rho_c / dt_c * T * v * ufl.dx + ufl.inner(lam * ufl.grad(T), ufl.grad(v)) * ufl.dx)
    L = fem.form(rho_c / dt_c * Tn * v * ufl.dx + q_c * v * ds(1))
    Th = fem.Function(V)
    # probes
    pts = []
    for key, pt in H.SENSORS.items():
        pts.append((f"T_{key}", pt))
    for hname, zc in (("H1", 9.0), ("H2", 11.8)):
        for ang in H.WALL_ANGLES:
            rad = math.radians(ang)
            pts.append((f"T_{hname}@{ang}", (H.R_B * math.cos(rad), H.R_B * math.sin(rad), zc)))
    xs = np.array([p_[1] for p_ in pts], dtype=float)
    tree = geometry.bb_tree(msh, 3)
    cells = geometry.compute_colliding_cells(msh, geometry.compute_collisions_points(tree, xs), xs)
    cell_of = [int(cells.links(i)[0]) for i in range(len(pts))]

    def probe() -> dict[str, float]:
        vals = Th.eval(xs, np.asarray(cell_of, dtype=np.int32))[:, 0]
        out = {k: float(vv) for (k, _), vv in zip(pts, vals, strict=True)}
        for hname in ("H1", "H2"):
            ring = [out.pop(f"T_{hname}@{ang}") for ang in H.WALL_ANGLES]
            out[f"T_{hname}"] = float(np.mean(ring))
            out[f"T_{hname}_par"], out[f"T_{hname}_per"] = ring[0], ring[-1]
        return out

    solvers: dict[float, Any] = {}
    Th.x.array[:] = H.T0
    hist: list[dict[str, Any]] = [{"day": 0.0, **probe()}]
    status, msg = "completed", ""
    try:
        t = 0.0
        for end in schedule(float(c.get("dt_scale", 1.0))):
            dt = round((end - t) * DAY, 6)
            dt_c.value = dt
            # flux at t_{n+1} (backward Euler), with the ramps (0.01 day)
            q_c.value = arc * H.A.power_w(end) / (2.0 * math.pi * H.R_B * (H.H1[1] - H.H1[0]))
            if dt not in solvers:
                A = assemble_matrix(a, bcs=[bc])
                A.assemble()
                ksp = PETSc.KSP().create(msh.comm)
                ksp.setOperators(A)
                ksp.setType("preonly")
                ksp.getPC().setType("lu")
                ksp.getPC().setFactorSolverType(default_lu_package())
                solvers[dt] = (ksp, A)
            ksp, _A = solvers[dt]
            bvec = assemble_vector(L)
            apply_lifting(bvec, [a], bcs=[[bc]])
            bvec.ghostUpdate(addv=PETSc.InsertMode.ADD, mode=PETSc.ScatterMode.REVERSE)
            set_bc(bvec, [bc])
            ksp.solve(bvec, Th.x.petsc_vec)
            Th.x.scatter_forward()
            bvec.destroy()
            Tn.x.array[:] = Th.x.array
            t = end
            if abs(end - round(end)) < 1e-9:
                hist.append({"day": float(end), **probe()})
    except Exception as exc:  # report, do not hide
        status, msg = "failed", f"{type(exc).__name__}: {exc}"[:600]
    res = {
        "case": name,
        "config": c,
        "status": status,
        "message": msg,
        "wall_s": time.time() - t_wall,
        "n_cells": int(msh.topology.index_map(3).size_local),
        "arc_factor": arc,
        "history": hist,
    }
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{name}.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(f"{name}: {status} {msg} rows={len(hist)} wall={res['wall_s']:.0f}s")
    return 0 if status == "completed" else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1], sys.argv[2]))
