"""Numerical verification II: B-06, B-13, B-14, B-11 and 4-rank equivalence.

* B-06: Kirsch circular opening, exact outer tractions, stress concentration factor.
* B-13: spatial convergence orders (Lamé, Kirsch, steady radial conduction).
* B-14: backward-Euler time order by self-convergence on one mesh (Terzaghi, Mandel).
* B-11: Booker–Savvidou point heat source on a shell octant with exact Dirichlet data.
* B-10-MPI4: the Cryer parallel check on four ranks (B-37-MPI4 is in
  :mod:`.thm_benchmarks`).

Criteria were fixed before the runs.
All materials are synthetic.
"""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np

from geosimux.verification import analytical as an
from geosimux.verification.benchmarks import BenchmarkResult
from geosimux.verification.fem_common import (
    GEOM_TOL,
    _assemble_scalar,
    _comm,
    _owned_dofs_on,
    _require_success,
    _time_grid,
    poroelastic_properties,
)

KIRSCH_A, KIRSCH_B, KIRSCH_SIGMA = 1.0, 4.0, -10.0e6


def convergence_orders(errors: Sequence[float], sizes: Sequence[float]) -> list[float]:
    """Observed orders log(e_k/e_{k+1}) / log(h_k/h_{k+1}) between successive meshes."""
    return [
        float(math.log(errors[i] / errors[i + 1]) / math.log(sizes[i] / sizes[i + 1]))
        for i in range(len(errors) - 1)
    ]


def _gather_sum(value: float) -> float:
    from mpi4py import MPI

    return float(_comm().allreduce(value, op=MPI.SUM))


# ----------------------------------------------------------------------------- B-06 Kirsch
def _kirsch_sigma_ufl(x: Any, sigma_inf: float, a: float) -> Any:
    """Kirsch stress tensor as a UFL expression of the coordinates."""
    import ufl

    r2 = x[0] ** 2 + x[1] ** 2
    c2, s2 = (x[0] ** 2 - x[1] ** 2) / r2, 2.0 * x[0] * x[1] / r2
    cc, ss, sc = x[0] ** 2 / r2, x[1] ** 2 / r2, x[0] * x[1] / r2
    q2, q4 = a**2 / r2, a**4 / r2**2
    h = 0.5 * sigma_inf
    srr = h * (1 - q2) + h * (1 - 4 * q2 + 3 * q4) * c2
    stt = h * (1 + q2) - h * (1 + 3 * q4) * c2
    srt = -h * (1 + 2 * q2 - 3 * q4) * s2
    sxx = srr * cc + stt * ss - 2 * srt * sc
    syy = srr * ss + stt * cc + 2 * srt * sc
    sxy = (srr - stt) * sc + srt * (cc - ss)
    return ufl.as_matrix(((sxx, sxy), (sxy, syy)))


def kirsch_level(n_r: int, n_t: int) -> tuple[float, float]:
    """One Kirsch solve: (relative L² displacement error, SCF = σ_θθ(a, 90°)/σ∞)."""
    import ufl
    from dolfinx import fem

    from geosimux.coupling.field_problem import FieldProblem
    from geosimux.geometry.structured import boundary_facets, facet_measure, quarter_annulus
    from geosimux.physics.mechanics import ElasticMechanics

    props = poroelastic_properties()
    K, G = props.K, props.G
    nu = (3 * K - 2 * G) / (2 * (3 * K + G))
    a, b, s = KIRSCH_A, KIRSCH_B, KIRSCH_SIGMA
    msh = quarter_annulus(_comm(), a, b, n_r, n_t)
    outer = boundary_facets(msh, lambda x: np.abs(np.hypot(x[0], x[1]) - b) < GEOM_TOL)
    x_axis = boundary_facets(msh, lambda x: np.abs(x[1]) < GEOM_TOL)
    y_axis = boundary_facets(msh, lambda x: np.abs(x[0]) < GEOM_TOL)
    ds = facet_measure(msh, {1: outer})
    x = ufl.SpatialCoordinate(msh)
    n = ufl.FacetNormal(msh)
    prob = FieldProblem(msh, ("M",), f"b06_{n_r}")
    block = ElasticMechanics(K, G, tractions=[(_kirsch_sigma_ufl(x, s, a) * n, ds(1))])
    prob.add_block(block)
    prob.add_dirichlet("M", x_axis, component=1)
    prob.add_dirichlet("M", y_axis, component=0)
    _require_success(prob.solve(1.0), f"B-06 {n_r}x{n_t}")
    u = prob.field("M")
    # exact displacement in Cartesian components
    r = ufl.sqrt(x[0] ** 2 + x[1] ** 2)
    cth, sth = x[0] / r, x[1] / r
    c2, s2 = cth**2 - sth**2, 2 * cth * sth
    kap = 3 - 4 * nu
    f = s / (8 * G * r)
    ur = f * ((kap - 1) * r**2 + 2 * a**2 + 2 * (r**2 + (kap + 1) * a**2 - a**4 / r**2) * c2)
    ut = -f * 2 * (r**2 + (kap - 1) * a**2 + a**4 / r**2) * s2
    u_ex = ufl.as_vector((ur * cth - ut * sth, ur * sth + ut * cth))
    dx_hi = ufl.Measure("dx", domain=msh, metadata={"quadrature_degree": 8})
    err = math.sqrt(_assemble_scalar(ufl.inner(u - u_ex, u - u_ex) * dx_hi))
    ref = math.sqrt(_assemble_scalar(ufl.inner(u_ex, u_ex) * dx_hi))
    # σ_θθ at (0, a) = σ_xx there (e_θ = −e_x): DG1 interpolant of the P2 stress (exact on
    # affine triangles), averaged over the cells sharing that vertex
    eps = ufl.sym(ufl.grad(u))
    sxx = (K - 2 * G / 3) * ufl.tr(eps) + 2 * G * eps[0, 0]
    v_dg = fem.functionspace(msh, ("DG", 1))
    s_h = fem.Function(v_dg)
    s_h.interpolate(fem.Expression(sxx, v_dg.element.interpolation_points))
    coords = v_dg.tabulate_dof_coordinates()
    n_owned = v_dg.dofmap.index_map.size_local  # DG dofs belong to (owned) cells
    hit = np.flatnonzero(np.hypot(coords[:n_owned, 0], coords[:n_owned, 1] - a) < 1e-9)
    total = _gather_sum(float(np.sum(s_h.x.array[hit])))
    count = _gather_sum(float(hit.size))
    return err / ref, total / count / s


def b06_kirsch(levels: int = 4) -> BenchmarkResult:
    """Kirsch circular opening, plane strain, P2."""
    errors, scfs, sizes = [], [], []
    for level in range(levels):
        n_r, n_t = 6 * 2**level, 8 * 2**level
        e, scf = kirsch_level(n_r, n_t)
        errors.append(e)
        scfs.append(scf)
        sizes.append((n_r, n_t))
    scf_error = abs(scfs[-1] - 3.0) / 3.0
    monotone = all(errors[i + 1] < errors[i] for i in range(len(errors) - 1))
    return BenchmarkResult(
        "B-06",
        "Kirsch circular opening, plane strain, exact outer tractions (P2, affine)",
        "|SCF − 3|/3 on the finest mesh",
        scf_error,
        1e-2,
        scf_error <= 1e-2 and monotone,
        {
            "grids_n_r_n_theta": sizes,
            "scf": scfs,
            "relative_l2_errors": errors,
            "l2_monotone": monotone,
            "orders": convergence_orders(errors, [1.0 / s[0] for s in sizes]),
        },
    )


# ----------------------------------------------------------------------------- B-13
def _steady_annulus_level(n_r: int, n_t: int) -> float:
    """Steady radial conduction in the quarter annulus, P1: relative L² error of T − T_a."""
    import ufl

    from geosimux.coupling.field_problem import FieldProblem
    from geosimux.geometry.structured import boundary_facets, quarter_annulus
    from geosimux.physics.thermal import HeatConduction

    a, b, t_a, t_b = KIRSCH_A, KIRSCH_B, 300.0, 310.0
    msh = quarter_annulus(_comm(), a, b, n_r, n_t)
    inner = boundary_facets(msh, lambda x: np.abs(np.hypot(x[0], x[1]) - a) < GEOM_TOL)
    outer = boundary_facets(msh, lambda x: np.abs(np.hypot(x[0], x[1]) - b) < GEOM_TOL)
    prob = FieldProblem(msh, ("T",), f"b13c_{n_r}")
    prob.add_block(HeatConduction(2.5e6, 1.6))
    prob.add_dirichlet("T", inner).set(t_a)
    prob.add_dirichlet("T", outer).set(t_b)
    prob.w_n.x.array[:] = t_a
    _require_success(prob.solve(1e15), f"B-13c {n_r}")  # one BE step: steady in practice
    x = ufl.SpatialCoordinate(msh)
    r = ufl.sqrt(x[0] ** 2 + x[1] ** 2)
    t_ex = t_a + (t_b - t_a) * ufl.ln(r / a) / math.log(b / a)
    temp = prob.field("T")
    dx_hi = ufl.Measure("dx", domain=msh, metadata={"quadrature_degree": 8})
    err = math.sqrt(_assemble_scalar((temp - t_ex) ** 2 * dx_hi))
    ref = math.sqrt(_assemble_scalar((t_ex - t_a) ** 2 * dx_hi))
    return err / ref


def b13_mesh_convergence(levels: int = 4) -> BenchmarkResult:
    """Observed spatial L² orders of B-13a (Lamé), B-13b (Kirsch), B-13c (conduction)."""
    from geosimux.verification.fem_benchmarks import b05_lame

    lame = b05_lame(levels)
    kirsch = b06_kirsch(levels)
    n_r = [6 * 2**k for k in range(levels)]
    h = [1.0 / v for v in n_r]
    heat = [_steady_annulus_level(v, 8 * 2**k) for k, v in enumerate(n_r)]
    studies = {
        "B-13a_lame": (lame.details["relative_l2_errors"], 2.0),
        "B-13b_kirsch": (kirsch.details["relative_l2_errors"], 2.0),
        "B-13c_conduction": (heat, 2.0),
    }
    details: dict[str, Any] = {"n_r": n_r}
    worst = 0.0
    for name, (errs, theory) in studies.items():
        orders = convergence_orders(errs, h)
        dev = abs(orders[-1] - theory) / theory
        worst = max(worst, dev)
        details[name] = {"errors": list(errs), "orders": orders, "theoretical": theory}
    return BenchmarkResult(
        "B-13",
        "Mesh convergence: Lamé, Kirsch (P2, affine) and steady conduction (P1)",
        "max |p_obs − p_th|/p_th on the finest pair",
        worst,
        0.1,
        worst <= 0.1,
        details,
    )


# ----------------------------------------------------------------------------- B-14
STEP_COUNTS = (10, 20, 40, 80, 160)


def _terzaghi_at(n_y: int, n_steps: int, t_star: float) -> np.ndarray:
    from geosimux.verification.fem_benchmarks import terzaghi_problem

    _, prob = terzaghi_problem(n_y, f"b14a_{n_steps}")
    _require_success(prob.solve(0.0), "B-14a undrained")
    prob.commit()
    dt = t_star / n_steps
    for k in range(n_steps):
        _require_success(prob.solve(dt), f"B-14a step {k}")
        prob.commit()
    idx, _ = _owned_dofs_on(prob, "H", lambda x: np.full(x.shape[1], True))
    return np.asarray(prob.values("H")[idx])


def _mandel_at(n: int, n_steps: int, t_star: float) -> np.ndarray:
    from geosimux.verification.fem_benchmarks import MandelPlate

    mandel = MandelPlate(n, 1.0, f"b14b_{n_steps}")
    mandel.step(0.0, "B-14b undrained")
    mandel.prob.commit()
    dt = t_star / n_steps
    for k in range(n_steps):
        mandel.step(dt, f"B-14b step {k}")
        mandel.prob.commit()
    idx, _ = _owned_dofs_on(mandel.prob, "H", lambda x: np.full(x.shape[1], True))
    return np.asarray(mandel.prob.values("H")[idx])


def _self_convergence(
    fields: Sequence[np.ndarray], scale: float
) -> tuple[list[float], list[float]]:
    from mpi4py import MPI

    diffs = []
    for i in range(len(fields) - 1):
        local = float(np.max(np.abs(fields[i] - fields[i + 1]))) if fields[i].size else 0.0
        diffs.append(float(_comm().allreduce(local, op=MPI.MAX)) / scale)
    return diffs, [float(math.log2(diffs[i] / diffs[i + 1])) for i in range(len(diffs) - 1)]


def b14_time_convergence(step_counts: Sequence[int] = STEP_COUNTS) -> BenchmarkResult:
    """Backward-Euler time order by self-convergence on one mesh."""
    props = poroelastic_properties()
    und = props.undrained
    from geosimux.verification.fem_benchmarks import (
        MANDEL_HALF_WIDTH,
        MANDEL_LOAD,
        TERZAGHI_HEIGHT,
        TERZAGHI_LOAD,
    )

    p0_t = an.terzaghi_initial_pressure(
        TERZAGHI_LOAD, props.alpha, props.M, props.constrained_modulus
    )
    t_terz = 0.2 * TERZAGHI_HEIGHT**2 / props.c_v
    c_m = an.mandel_consolidation_coefficient(
        props.mobility, props.G, und["B"], und["nu"], und["nu_u"]
    )
    p0_m = und["B"] * (1 + und["nu_u"]) * MANDEL_LOAD / 3.0
    t_mand = 0.1 * MANDEL_HALF_WIDTH**2 / c_m
    terz = [_terzaghi_at(100, n, t_terz) for n in step_counts]
    mand = [_mandel_at(16, n, t_mand) for n in step_counts]
    d_t, o_t = _self_convergence(terz, p0_t)
    d_m, o_m = _self_convergence(mand, p0_m)
    worst = max(abs(o_t[-1] - 1.0), abs(o_m[-1] - 1.0))
    return BenchmarkResult(
        "B-14",
        "Time-step convergence of backward Euler: Terzaghi and Mandel (self-convergence)",
        "max |p_obs − 1| on the finest triple",
        worst,
        0.1,
        worst <= 0.1,
        {
            "step_counts": list(step_counts),
            "B-14a_terzaghi": {"differences_over_p0": d_t, "orders": o_t, "t_star_s": t_terz},
            "B-14b_mandel": {"differences_over_p0": d_m, "orders": o_m, "t_star_s": t_mand},
            "meshes": {"terzaghi_n_y": 100, "mandel_n": 16},
        },
    )


# ----------------------------------------------------------------------------- B-11
B11_RADII = (0.5, 1.0, 1.5)
B11_TIMES = (1.0e5, 1.0e6)


def point_source_parameters() -> dict[str, float]:
    """Synthetic B-11 parameters; mobility so that c = κ_T/2."""
    props = poroelastic_properties()
    phi, beta_f, beta_s, rho_c, lam = 0.15, 3.0e-4, 4.5e-5, 2.5e6, 1.6
    k_v = props.K + 4.0 * props.G / 3.0
    s_c = 1.0 / props.M + props.alpha**2 / k_v
    return {
        "K": props.K,
        "G": props.G,
        "alpha": props.alpha,
        "M": props.M,
        "mobility": 0.5 * (lam / rho_c) * s_c,
        "beta_s": beta_s,
        "beta_d": phi * beta_f + (props.alpha - phi) * beta_s,
        "rho_c": rho_c,
        "conductivity": lam,
        "power": 50.0,
    }


def b11_point_heat_source(
    n_r: int = 18,
    n_t: int = 6,
    steps_per_decade: int = 100,
    r_inner: float = 0.25,
    r_outer: float = 2.5,
) -> BenchmarkResult:
    """Booker–Savvidou point heat source on a shell octant, Q2–Q1–Q1.

    ``n_r`` must be a multiple of 9 so that R = 0.5, 1.0, 1.5 m are vertex radii.
    """
    from mpi4py import MPI

    from geosimux.coupling.field_problem import FieldProblem
    from geosimux.geometry.structured import boundary_facets, spherical_shell_octant
    from geosimux.physics.hydraulics import DarcyMassBalance
    from geosimux.physics.mechanics import ElasticMechanics
    from geosimux.physics.thermal import HeatConduction

    par = point_source_parameters()
    ref = an.PointHeatSource(**par)
    t0 = 293.15
    msh = spherical_shell_octant(_comm(), r_inner, r_outer, n_r, n_t)
    radius = lambda x: np.sqrt(x[0] ** 2 + x[1] ** 2 + x[2] ** 2)  # noqa: E731
    spheres = boundary_facets(
        msh,
        lambda x: (np.abs(radius(x) - r_inner) < 1e-8) | (np.abs(radius(x) - r_outer) < 1e-8),
    )
    prob = FieldProblem(msh, ("M", "H", "T"), "b11")
    prob.add_block(
        ElasticMechanics(
            par["K"],
            par["G"],
            biot_alpha=par["alpha"],
            thermal_expansion=par["beta_s"],
            reference_temperature=t0,
        )
    )
    prob.add_block(
        DarcyMassBalance(
            par["M"], par["alpha"], par["mobility"], thermal_pressurisation=par["beta_d"]
        )
    )
    prob.add_block(HeatConduction(par["rho_c"], par["conductivity"]))

    def on_plane(ax: int) -> Callable[[np.ndarray], np.ndarray]:
        return lambda x: np.abs(x[ax]) < 1e-10

    for axis in range(3):
        prob.add_dirichlet("M", boundary_facets(msh, on_plane(axis)), component=axis).set(0.0)
    bc_u = [prob.add_dirichlet("M", spheres, component=i) for i in range(3)]
    bc_p = prob.add_dirichlet("H", spheres)
    bc_t = prob.add_dirichlet("T", spheres)
    # initial state: zero displacement and excess pressure, T = T₀
    w_n = prob.w_n
    sub_t = prob.subspace("T")
    _, dofs_t = sub_t.collapse()
    w_n.x.array[dofs_t] = t0
    w_n.x.scatter_forward()

    def u_component(i: int, t: float) -> Callable[[np.ndarray], np.ndarray]:
        return lambda x: np.asarray(ref.radial_displacement(radius(x), t) * x[i] / radius(x))

    def set_bcs(t: float) -> None:
        for i, h in enumerate(bc_u):
            h.set(u_component(i, t))
        bc_p.set(lambda x: np.asarray(ref.pressure(radius(x), t)))
        bc_t.set(lambda x: np.asarray(t0 + ref.temperature(radius(x), t)))

    grid = _time_grid(1e3, B11_TIMES[-1], steps_per_decade, B11_TIMES)
    idx_t, xyz_t = _owned_dofs_on(prob, "T", lambda x: np.full(x.shape[1], True))
    idx_p, xyz_p = _owned_dofs_on(prob, "H", lambda x: np.full(x.shape[1], True))
    errors: dict[str, float] = {}
    t_prev = 0.0
    for t in grid[1:]:
        set_bcs(float(t))
        _require_success(prob.solve(float(t - t_prev)), f"B-11 t={t:.3e}")
        prob.commit()
        t_prev = float(t)
        for tm in B11_TIMES:
            if not math.isclose(t, tm, rel_tol=1e-12):
                continue
            r_shell = np.linspace(r_inner, r_outer, 2001)
            t_scale = float(np.max(np.abs(ref.temperature(r_shell, tm))))
            p_scale = float(np.max(np.abs(ref.pressure(r_shell, tm))))
            for field, idx, xyz, exact, scale in (
                ("T", idx_t, xyz_t, lambda r, tm=tm: t0 + ref.temperature(r, tm), t_scale),
                ("p", idx_p, xyz_p, lambda r, tm=tm: ref.pressure(r, tm), p_scale),
            ):
                values = prob.values("T" if field == "T" else "H")[idx]
                rr = np.linalg.norm(xyz, axis=1)
                for r_probe in B11_RADII:
                    near = np.abs(rr - r_probe) < 1e-8
                    local = (
                        float(np.max(np.abs(values[near] - exact(rr[near])))) if near.any() else 0.0
                    )
                    worst_here = float(_comm().allreduce(local, op=MPI.MAX)) / scale
                    found = _comm().allreduce(int(near.sum()), op=MPI.SUM)
                    if found == 0:
                        raise RuntimeError(f"B-11: no {field} nodes on R = {r_probe}")
                    errors[f"{field}_R{r_probe}_t{tm:.0e}"] = worst_here
            errors[f"scale_T_t{tm:.0e}_K"] = t_scale
            errors[f"scale_p_t{tm:.0e}_Pa"] = p_scale
    e_t = max(v for k, v in errors.items() if k.startswith("T_"))
    e_p = max(v for k, v in errors.items() if k.startswith("p_"))
    ok = e_t <= 1e-2 and e_p <= 2e-2
    return BenchmarkResult(
        "B-11",
        "Booker–Savvidou point heat source, shell octant with exact Dirichlet data (Q2–Q1–Q1)",
        "max(ΔT error/1e-2, p error/2e-2) at three radii and two times",
        max(e_t / 1e-2, e_p / 2e-2),
        1.0,
        ok,
        {
            "errors": errors,
            "max_T_error_over_scale": e_t,
            "max_p_error_over_scale": e_p,
            "c_over_kappa_T": ref.c / ref.kappa_t,
            "parameters": par,
            "mesh": {"n_r": n_r, "n_t": n_t, "r_inner": r_inner, "r_outer": r_outer},
            "steps_per_decade": steps_per_decade,
            "n_steps": int(len(grid) - 1),
        },
    )


# -----------------------------------------------------------------------------
def b10_mpi4() -> BenchmarkResult:
    """B-10-MPI on 1 and 4 ranks."""
    from geosimux.verification.fem_benchmarks_3d import b10_mpi_equivalence

    return dataclasses.replace(b10_mpi_equivalence(ranks=4), benchmark_id="B-10-MPI4")


NUMERICS_REGISTRY: dict[str, Callable[..., BenchmarkResult]] = {
    "B-06": b06_kirsch,
    "B-13": b13_mesh_convergence,
    "B-14": b14_time_convergence,
    "B-11": b11_point_heat_source,
}
"""Serial FEM benchmarks (registered with the FEM group)."""
