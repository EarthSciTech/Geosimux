"""MP-B6: two-point flux (TPFA) errors outside the K-orthogonal validity domain.

Steady single-phase Darcy flow −∇·(K∇p) = f with a smooth exact solution, discretised with the
transmissibilities of :mod:`geosimux.coupling.flow_models.tpfa` (the expressions used by
``TwoPhaseFV``), on (c) an aligned control, (i) the sheared cells of Examples 5–7, (ii) a
rotated anisotropic K and (iii) simplices. The decision rule is applied to (i)
and (ii); (iii) and the extra variants are reported only.

Run: ``python -m geosimux.verification.tpfa_consistency --out benchmarks/results_multiphase``.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

ANGLE_DEG = 30.0
DIP_DEG = 60.0
ERROR_LIMIT = 0.05
"""Decision rule: relative L2 flux error on the finest mesh above 5 % …"""
MIN_ORDER = 0.1
"""… or no decrease, made operational as an observed order below 0.1."""


def exact_pressure(x: Any, gdim: int) -> Any:
    """Smooth exact solution (UFL)."""
    import ufl

    pi = ufl.pi
    if gdim == 2:
        return ufl.sin(pi * x[0] + 0.3) * ufl.cos(0.8 * pi * x[1]) + 0.5 * x[0] * x[1]
    return (
        ufl.sin(pi * x[0] + 0.3) * ufl.cos(0.8 * pi * x[1]) * ufl.cos(0.6 * pi * x[2] + 0.2)
        + 0.5 * x[0] * x[1] * x[2]
    )


def exact_pressure_np(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """NumPy value and gradient of :func:`exact_pressure` at points x (n × gdim)."""
    pi = np.pi
    if x.shape[1] == 2:
        a, b = pi * x[:, 0] + 0.3, 0.8 * pi * x[:, 1]
        p = np.sin(a) * np.cos(b) + 0.5 * x[:, 0] * x[:, 1]
        g = np.column_stack(
            [
                pi * np.cos(a) * np.cos(b) + 0.5 * x[:, 1],
                -0.8 * pi * np.sin(a) * np.sin(b) + 0.5 * x[:, 0],
            ]
        )
        return p, g
    a, b, c = pi * x[:, 0] + 0.3, 0.8 * pi * x[:, 1], 0.6 * pi * x[:, 2] + 0.2
    xyz = x[:, 0] * x[:, 1] * x[:, 2]
    p = np.sin(a) * np.cos(b) * np.cos(c) + 0.5 * xyz
    g = np.column_stack(
        [
            pi * np.cos(a) * np.cos(b) * np.cos(c) + 0.5 * x[:, 1] * x[:, 2],
            -0.8 * pi * np.sin(a) * np.sin(b) * np.cos(c) + 0.5 * x[:, 0] * x[:, 2],
            -0.6 * pi * np.sin(a) * np.cos(b) * np.sin(c) + 0.5 * x[:, 0] * x[:, 1],
        ]
    )
    return p, g


def rotated_tensor(angle_deg: float, ratio: float) -> np.ndarray:
    """K = R diag(1, 1/ratio) Rᵀ (2D)."""
    a = np.radians(angle_deg)
    r = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    return r @ np.diag([1.0, 1.0 / ratio]) @ r.T


def tpfa_errors(msh: Any, k: np.ndarray, full_tensor: bool = False) -> dict[str, float]:
    """Solve the TPFA problem on ``msh`` with the constant tensor ``k`` (gdim × gdim) and return
    the flux error E_q, the pressure error E_p and the maximum skewness.

    A diagonal ``k`` uses the diagonal path of ``TwoPhaseFV`` unless ``full_tensor``."""
    import dolfinx.fem.petsc as fp
    import ufl
    from dolfinx import fem
    from mpi4py import MPI
    from petsc4py import PETSc

    from geosimux.coupling.flow_models.tpfa import max_skewness_deg, two_point_transmissibilities
    from geosimux.solvers.petsc_options import default_lu_package

    comm = msh.comm
    gdim = msh.geometry.dim
    V0 = fem.functionspace(msh, ("DG", 0))
    Vc = fem.functionspace(msh, ("DG", 0, (gdim,)))
    xc = fem.Function(Vc)
    xc.interpolate(lambda x: x[:gdim])
    diagonal = bool(np.allclose(k, np.diag(np.diag(k)))) and not full_tensor
    if diagonal:
        kf = fem.Function(Vc)
        kf.x.array[:] = np.tile(np.diag(k), kf.x.array.size // gdim)
    else:
        kf = fem.Function(fem.functionspace(msh, ("DG", 0, (gdim, gdim))))
        kf.x.array[:] = np.tile(k.reshape(-1), kf.x.array.size // (gdim * gdim))
    kf.x.scatter_forward()
    t_f, t_b = two_point_transmissibilities(msh, xc, kf, diagonal)
    x = ufl.SpatialCoordinate(msh)
    kmat = ufl.as_matrix(k.tolist())
    p_ex = exact_pressure(x, gdim)
    flux_ex = -ufl.dot(kmat, ufl.grad(p_ex))
    f = ufl.div(flux_ex)
    md = {"quadrature_degree": 6}
    dx = ufl.Measure("dx", msh, metadata=md)
    dS = ufl.Measure("dS", msh, metadata=md)
    ds = ufl.Measure("ds", msh, metadata=md)
    p, q = ufl.TrialFunction(V0), ufl.TestFunction(V0)
    a = t_f * (p("+") - p("-")) * (q("+") - q("-")) * dS + t_b * p * q * ds
    rhs = f * q * dx + t_b * p_ex * q * ds
    A = fp.assemble_matrix(fem.form(a))
    A.assemble()
    b: Any = fp.assemble_vector(fem.form(rhs))
    b.ghostUpdate(addv=PETSc.InsertMode.ADD, mode=PETSc.ScatterMode.REVERSE)
    ksp = PETSc.KSP().create(comm)
    ksp.setOperators(A)
    ksp.setType("preonly")
    ksp.getPC().setType("lu")
    ksp.getPC().setFactorSolverType(default_lu_package())
    ph = fem.Function(V0)
    ksp.solve(b, ph.x.petsc_vec)
    ph.x.scatter_forward()
    ksp.destroy()
    A.destroy()
    b.destroy()

    # flux error: one-point (midpoint) facet quadrature, weights |f| d_f
    n = ufl.FacetNormal(msh)
    m1 = {"quadrature_degree": 1}
    dS1 = ufl.Measure("dS", msh, metadata=m1)
    ds1 = ufl.Measure("ds", msh, metadata=m1)
    dxc = xc("+") - xc("-")
    d_int = ufl.sqrt(ufl.dot(dxc, dxc))
    d_bnd = abs(ufl.dot(x - xc, n))
    qh_int = t_f * (ph("+") - ph("-"))
    qe_int = ufl.dot(flux_ex("+"), n("+"))
    qh_bnd = t_b * (ph - p_ex)
    qe_bnd = ufl.dot(flux_ex, n)

    def total(form: Any) -> float:
        return float(comm.allreduce(fem.assemble_scalar(fem.form(form)), op=MPI.SUM))

    num = total((qh_int - qe_int) ** 2 * d_int * dS1) + total((qh_bnd - qe_bnd) ** 2 * d_bnd * ds1)
    den = total(qe_int**2 * d_int * dS1) + total(qe_bnd**2 * d_bnd * ds1)
    # pressure error at the cell centres (volume-weighted discrete L2)
    pex = fem.Function(V0)
    pex.interpolate(fem.Expression(p_ex, V0.element.interpolation_points))
    psi = ufl.TestFunction(V0)
    vol = fem.assemble_vector(fem.form(psi * ufl.dx(msh)))
    n0 = V0.dofmap.index_map.size_local
    w = vol.array[:n0]
    e2 = comm.allreduce(float(np.sum(w * (ph.x.array[:n0] - pex.x.array[:n0]) ** 2)), op=MPI.SUM)
    p2 = comm.allreduce(float(np.sum(w * pex.x.array[:n0] ** 2)), op=MPI.SUM)
    skew = comm.allreduce(max_skewness_deg(msh, xc.x.array.reshape(-1, gdim)), op=MPI.MAX)
    return {
        "E_q": float(np.sqrt(num / den)),
        "E_p": float(np.sqrt(e2 / p2)),
        "max_skewness_deg": float(skew),
    }


def scheme_errors(msh: Any, k: np.ndarray, scheme: str = "mpfa") -> dict[str, float]:
    """The MP-B6 problem and measures with the NumPy flux operators of
    :mod:`geosimux.coupling.flow_models.mpfa` (``scheme`` "mpfa" or "tpfa"); serial.

    The "tpfa" operator reproduces :func:`tpfa_errors` (same measure, other assembly), which
    checks the NumPy measure; "mpfa" is the P10-R scheme (R-2)."""
    import scipy.sparse.linalg as spla
    import ufl
    from dolfinx import fem

    from geosimux.coupling.flow_models import mpfa as mp

    gdim = msh.geometry.dim
    V0 = fem.functionspace(msh, ("DG", 0))
    Vc = fem.functionspace(msh, ("DG", 0, (gdim,)))
    xcf = fem.Function(Vc)
    xcf.interpolate(lambda x: x[:gdim])
    dof = V0.dofmap.list.reshape(-1)  # cell -> DG0 dof
    xc = xcf.x.array.reshape(-1, gdim)[dof]
    n_c = xc.shape[0]
    kk = np.tile(k, (n_c, 1, 1))
    geo = mp.mesh_geometry(msh)
    bnd = np.array([len(geo["f2c"].links(f)) == 1 for f in range(geo["n_f"])])
    build = mp.mpfa_transmissibility if scheme == "mpfa" else mp.tpfa_transmissibility
    op = build(msh, xc, kk, bnd, geo)
    x = ufl.SpatialCoordinate(msh)
    f = ufl.div(-ufl.dot(ufl.as_matrix(k.tolist()), ufl.grad(exact_pressure(x, gdim))))
    psi = ufl.TestFunction(V0)
    md = {"quadrature_degree": 6}
    src = fem.assemble_vector(fem.form(f * psi * ufl.dx(metadata=md))).array[dof]
    vol = fem.assemble_vector(fem.form(psi * ufl.dx)).array[dof]
    pb, _ = exact_pressure_np(op.centre[op.dirichlet_facets])
    div = mp.divergence(op, n_c)
    sol = spla.spsolve((div @ op.T).tocsc(), src - div @ (op.Tb @ pb))
    q_h = (op.T @ sol + op.Tb @ pb) / op.area
    _, gf = exact_pressure_np(op.centre)
    q_ex = -np.einsum("fi,ij,fj->f", op.normal, k, gf)
    inner = op.cells[:, 1] >= 0
    closed = (~inner) & ~np.isin(np.arange(op.cells.shape[0]), op.dirichlet_facets)
    w = (
        np.where(
            inner,
            np.linalg.norm(xc[op.cells[:, 0]] - xc[np.where(inner, op.cells[:, 1], 0)], axis=1),
            np.abs(np.einsum("fi,fi->f", op.centre - xc[op.cells[:, 0]], op.normal)),
        )
        * op.area
    )
    w[closed] = 0.0
    e_q = float(np.sqrt(np.sum(w * (q_h - q_ex) ** 2) / np.sum(w * q_ex**2)))
    pex, _ = exact_pressure_np(xc)
    e_p = float(np.sqrt(np.sum(vol * (sol - pex) ** 2) / np.sum(vol * pex**2)))
    return {"E_q": e_q, "E_p": e_p}


def _scheme_case(
    name: str, make: Callable[[int], Any], k: np.ndarray, ns: tuple[int, ...], scheme: str
) -> dict[str, Any]:
    rows = [{"n": n, **scheme_errors(make(n), k, scheme)} for n in ns]
    eq = [r["E_q"] for r in rows]
    return {
        "case": name,
        "rows": rows,
        "orders_E_q": _orders(ns, eq),
        "orders_E_p": _orders(ns, [r["E_p"] for r in rows]),
    }


def mp_b6_mpfa(quick: bool = False) -> dict[str, Any]:
    """R-2: the MP-B6 cases with MPFA-O; E_q(finest) ≤ 5 % and order ≥ 0.9 in (i)
    and (ii); the aligned control must equal TPFA (≤ 1e-10 relative)."""
    ns2 = (8, 16, 32) if quick else (16, 32, 64)
    iso2 = np.eye(2)
    specs = {
        "c_control_aligned": ("control", _quad_square, np.diag([1.0, 0.1])),
        "i_example_shear": ("Example 5-7 shear", example_shear_square, iso2),
        "i_constant_shear_30": ("constant 30° shear", constant_shear_square, iso2),
        "ii_rotated_r2": ("K rotated 30°, r = 2", _quad_square, rotated_tensor(30.0, 2.0)),
        "ii_rotated_r10": ("K rotated 30°, r = 10", _quad_square, rotated_tensor(30.0, 10.0)),
    }
    cases = {key: _scheme_case(nm, mk, k, ns2, "mpfa") for key, (nm, mk, k) in specs.items()}
    ruled = ("i_example_shear", "ii_rotated_r2", "ii_rotated_r10")
    for key in ruled:
        c = cases[key]
        c["passed"] = bool(c["rows"][-1]["E_q"] <= ERROR_LIMIT and c["orders_E_q"][-1] >= 0.9)
    ctrl_tpfa = _scheme_case("control (TPFA)", _quad_square, np.diag([1.0, 0.1]), ns2, "tpfa")
    diff = max(
        abs(a["E_q"] - b["E_q"]) / b["E_q"]
        for a, b in zip(cases["c_control_aligned"]["rows"], ctrl_tpfa["rows"], strict=True)
    )
    return {
        "cases": cases,
        "control_vs_tpfa_rel": float(diff),
        "criteria": "R-2: (i), (ii) r = 2, 10: E_q(finest) ≤ 5 % and E_q order ≥ 0.9 between the "
        "two finest meshes; control equal to TPFA ≤ 1e-10",
        "passed": bool(all(cases[k]["passed"] for k in ruled) and diff <= 1e-10),
    }


def _dipping_cube(n: int) -> Any:
    """Unit cube of hexahedra mapped by the Example 5–7 dipping-plane map (x–z, 60°)."""
    from dolfinx import mesh
    from mpi4py import MPI

    from geosimux.geometry.structured import dipping_plane_map

    msh = mesh.create_unit_cube(MPI.COMM_WORLD, n, n, n, mesh.CellType.hexahedron)
    msh.geometry.x[:] = dipping_plane_map(0.5, 0.5, DIP_DEG, 0.0, 1.0)(msh.geometry.x.copy())
    return msh


def _cube(n: int) -> Any:
    from dolfinx import mesh
    from mpi4py import MPI

    return mesh.create_unit_cube(MPI.COMM_WORLD, n, n, n, mesh.CellType.hexahedron)


def rotated_tensor_3d(angle_y_deg: float, ratio: float) -> np.ndarray:
    """K = R_y diag(1, 1, 1/ratio) R_yᵀ (bedding tilted about the y axis)."""
    a = np.radians(angle_y_deg)
    r = np.array([[np.cos(a), 0.0, np.sin(a)], [0.0, 1.0, 0.0], [-np.sin(a), 0.0, np.cos(a)]])
    return r @ np.diag([1.0, 1.0, 1.0 / ratio]) @ r.T


def mp_b6_mpfa_3d(quick: bool = False) -> dict[str, Any]:
    """R-2 in 3D: sheared hexahedra (Example 5–7 map) and K tilted 30° (r = 10);
    E_q(finest) ≤ 5 % and order ≥ 0.9; TPFA reported for comparison."""
    ns = (2, 4, 8) if quick else (4, 8, 16)
    specs = {
        "i_dipping_hex": ("dipping hexahedra, K = 1", _dipping_cube, np.eye(3)),
        "ii_rotated_r10": ("cube, K tilted 30°, r = 10", _cube, rotated_tensor_3d(30.0, 10.0)),
    }
    out: dict[str, Any] = {}
    for key, (nm, mk, k) in specs.items():
        c = _scheme_case(nm, mk, k, ns, "mpfa")
        c["passed"] = bool(c["rows"][-1]["E_q"] <= ERROR_LIMIT and c["orders_E_q"][-1] >= 0.9)
        c["tpfa_finest_E_q"] = scheme_errors(mk(ns[-1]), k, "tpfa")["E_q"]
        out[key] = c
    return {
        "cases": out,
        "criteria": "R-2 (3D): E_q(finest) ≤ 5 % and E_q order ≥ 0.9",
        "passed": bool(all(c["passed"] for c in out.values())),
    }


# ----------------------------------------------------------------------------- meshes
def _quad_square(n: int) -> Any:
    from dolfinx import mesh
    from mpi4py import MPI

    return mesh.create_unit_square(MPI.COMM_WORLD, n, n, mesh.CellType.quadrilateral)


def _map_geometry(msh: Any, fn: Callable[[np.ndarray], np.ndarray]) -> Any:
    msh.geometry.x[:] = fn(msh.geometry.x.copy())
    return msh


def example_shear_square(n: int) -> Any:
    """Unit square of quadrilaterals mapped by the Example 5–7 dipping-plane map (dip 60°,
    fault through (0.5, 0.5), lateral faces x = 0, 1; y plays the role of z)."""
    from geosimux.geometry.structured import dipping_plane_map

    fmap = dipping_plane_map(0.5, 0.5, DIP_DEG, 0.0, 1.0)

    def to2d(g: np.ndarray) -> np.ndarray:
        q = np.column_stack([g[:, 0], np.zeros(len(g)), g[:, 1]])
        out = g.copy()
        out[:, 0] = fmap(q)[:, 0]
        return out

    return _map_geometry(_quad_square(n), to2d)


def constant_shear_square(n: int) -> Any:
    """Parallelogram cells, every cell sheared by 30° (x ↦ x + tan 30°·(y − 0.5))."""
    t = np.tan(np.radians(ANGLE_DEG))

    def shear(g: np.ndarray) -> np.ndarray:
        out = g.copy()
        out[:, 0] = g[:, 0] + t * (g[:, 1] - 0.5)
        return out

    return _map_geometry(_quad_square(n), shear)


def crossed_triangles(n: int) -> Any:
    from dolfinx import mesh
    from mpi4py import MPI

    return mesh.create_unit_square(
        MPI.COMM_WORLD, n, n, mesh.CellType.triangle, diagonal=mesh.DiagonalType.crossed
    )


def tetrahedra(n: int) -> Any:
    from dolfinx import mesh
    from mpi4py import MPI

    return mesh.create_unit_cube(MPI.COMM_WORLD, n, n, n, mesh.CellType.tetrahedron)


# ----------------------------------------------------------------------------- study
def _orders(ns: tuple[int, ...], e: list[float]) -> list[float]:
    return [float(np.log(e[i] / e[i + 1]) / np.log(ns[i + 1] / ns[i])) for i in range(len(e) - 1)]


def _case(
    name: str, make: Callable[[int], Any], k: np.ndarray, ns: tuple[int, ...]
) -> dict[str, Any]:
    rows = []
    for n in ns:
        r = tpfa_errors(make(n), k)
        rows.append({"n": n, **r})
    eq = [r["E_q"] for r in rows]
    out: dict[str, Any] = {
        "case": name,
        "rows": rows,
        "orders_E_q": _orders(ns, eq),
        "orders_E_p": _orders(ns, [r["E_p"] for r in rows]),
    }
    out["rule_triggered"] = bool(eq[-1] > ERROR_LIMIT or out["orders_E_q"][-1] < MIN_ORDER)
    return out


def mp_b6(quick: bool = False) -> dict[str, Any]:
    """All MP-B6 cases and the decision-rule verdict for (i) and (ii)."""
    ns2 = (8, 16, 32) if quick else (16, 32, 64)
    ns3 = (2, 4, 8) if quick else (4, 8, 16)
    iso2, iso3 = np.eye(2), np.eye(3)
    cases = {
        "c_control_aligned": _case("control", _quad_square, np.diag([1.0, 0.1]), ns2),
        "i_example_shear": _case("Example 5-7 shear", example_shear_square, iso2, ns2),
        "i_constant_shear_30": _case("constant 30° shear", constant_shear_square, iso2, ns2),
        "ii_rotated_r2": _case(
            "K rotated 30°, r = 2", _quad_square, rotated_tensor(30.0, 2.0), ns2
        ),
        "ii_rotated_r10": _case(
            "K rotated 30°, r = 10", _quad_square, rotated_tensor(30.0, 10.0), ns2
        ),
        "iii_tetrahedra": _case("tetrahedra", tetrahedra, iso3, ns3),
        "iii_crossed_triangles": _case("crossed triangles", crossed_triangles, iso2, ns2),
    }
    ruled = ("i_example_shear", "ii_rotated_r2", "ii_rotated_r10")
    control = cases["c_control_aligned"]
    return {
        "cases": cases,
        "control_check": {
            "criterion": "control E_q decreasing with order ≥ 0.9 (check of the measure)",
            "passed": bool(min(control["orders_E_q"]) >= 0.9),
        },
        "rule": "remedy required before Stage E if, in (i) or (ii), E_q(finest) > 5 % or the "
        "observed order between the two finest meshes < 0.1",
        "rule_cases": list(ruled),
        "remedy_required": bool(any(cases[c]["rule_triggered"] for c in ruled)),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args(argv)
    res = mp_b6(args.quick)
    text = json.dumps(res, indent=1, ensure_ascii=False)
    if args.out:
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / "MP-B6.json").write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
