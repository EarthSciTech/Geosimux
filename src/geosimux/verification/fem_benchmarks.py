"""FEM baseline benchmarks.

Each function builds a :class:`geosimux.coupling.field_problem.FieldProblem` from the L0 physics
blocks, runs it, and compares with a closed-form solution from :mod:`.analytical`. Acceptance
criteria were fixed **before** the first run.

Criteria (B-20 patch tests; B-05 Lamé; B-07 slab conduction; B-08 Terzaghi; B-09 Mandel) are
listed in the register. The 3D benchmarks live in
:mod:`.fem_benchmarks_3d` and are included in :data:`FEM_REGISTRY`.

All materials are the synthetic verification material ``configs/materials/
synthetic_poroelastic.yaml`` (or round numbers stated in the function). Nothing here describes
a real rock.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from geosimux.verification import analytical as an
from geosimux.verification.benchmarks import BenchmarkResult
from geosimux.verification.fem_benchmarks_3d import FEM3D_REGISTRY, FEM3D_WITH_OUTPUT
from geosimux.verification.fem_common import (
    GEOM_TOL,
    MANDEL_REDUCED_ELEMENTS,
    POROELASTIC_MATERIAL,
    REPO_ROOT,
    PoroElasticProperties,
    _assemble_scalar,
    _comm,
    _orders,
    _owned_dofs_on,
    _require_success,
    _time_grid,
    poroelastic_properties,
)

__all__ = [
    "FEM_REGISTRY",
    "FEM_WITH_OUTPUT",
    "GEOM_TOL",
    "MANDEL_REDUCED_ELEMENTS",
    "POROELASTIC_MATERIAL",
    "REPO_ROOT",
    "PoroElasticProperties",
    "b05_lame",
    "b07_heat",
    "b08_terzaghi",
    "b09_mandel",
    "b20_patch_tests",
    "poroelastic_properties",
    "run_fem",
]


# ----------------------------------------------------------------------------- B-20 patch tests
def b20_patch_tests() -> BenchmarkResult:
    """Three patch tests whose exact solutions are linear, so P2 must reproduce them exactly.

    (a) uniaxial traction s₀ on x = 1, rollers on x = 0 and y = 0 (mechanics only);
    (b) free thermal expansion in plane strain: T ≡ T₀ + ΔT imposed, no in-plane traction →
        u = K β_s ΔT x / (2(λ + G)) (ε_zz = 0, so not the 3D value β_s ΔT/3);
    (c) uniform pore pressure p₀ imposed, no traction → plane-strain u = α p₀ x / (2(λ + G)).
    In (c) p is prescribed at every pressure dof (all mesh facets), because otherwise the mass
    balance would let interior pressures respond to the deformation.
    Checks the elastic operator, the thermal-strain term (C6) and the effective-stress term
    (C1) with their signs.
    """
    from dolfinx import fem
    from mpi4py import MPI

    from geosimux.coupling.field_problem import FieldProblem
    from geosimux.geometry.structured import boundary_facets, facet_measure, rectangle
    from geosimux.physics.base import FieldName
    from geosimux.physics.hydraulics import DarcyMassBalance
    from geosimux.physics.mechanics import ElasticMechanics
    from geosimux.physics.thermal import HeatConduction

    K, G, alpha, beta_s, T0 = 10e9, 6e9, 0.75, 3e-5, 293.15
    lam = K - 2.0 * G / 3.0
    E, nu = 9 * K * G / (3 * K + G), (3 * K - 2 * G) / (2 * (3 * K + G))
    errors: dict[str, float] = {}

    def run(case: str) -> None:
        msh = rectangle(_comm(), 1.0, 1.0, 4, 4)
        left = boundary_facets(msh, lambda x: np.isclose(x[0], 0.0))
        bottom = boundary_facets(msh, lambda x: np.isclose(x[1], 0.0))
        right = boundary_facets(msh, lambda x: np.isclose(x[0], 1.0))
        case_fields: dict[str, tuple[FieldName, ...]] = {
            "a": ("M",),
            "b": ("M", "T"),
            "c": ("M", "H"),
        }
        fields = case_fields[case]
        prob = FieldProblem(msh, fields, f"b20{case}")
        ds = facet_measure(msh, {1: right})
        s0 = 1e6
        tractions = [(fem.Constant(msh, np.array([s0, 0.0])), ds(1))] if case == "a" else []
        prob.add_block(
            ElasticMechanics(
                K,
                G,
                biot_alpha=alpha,
                thermal_expansion=beta_s,
                reference_temperature=T0,
                tractions=tractions,
            )
        )
        prob.add_dirichlet("M", left, component=0)
        prob.add_dirichlet("M", bottom, component=1)
        all_facets = boundary_facets(msh, lambda x: np.full(x.shape[1], True))
        if case == "b":
            dT = 50.0
            prob.add_block(HeatConduction(2e6, 2.0))
            prob.add_dirichlet("T", all_facets).set(T0 + dT)
            e = K * beta_s * dT / (2.0 * (lam + G))
            exact = (e, e)
            # start from the final temperature so the heat residual is satisfied exactly
            prob.w_n.x.array[prob.dof_map("T")] = T0 + dT
        elif case == "c":
            p0 = 5e6
            prob.add_block(DarcyMassBalance(1e10, alpha, 1e-16))
            msh.topology.create_entities(msh.topology.dim - 1)
            n_facets = msh.topology.index_map(msh.topology.dim - 1).size_local
            prob.add_dirichlet("H", np.arange(n_facets, dtype=np.int32)).set(p0)
            prob.w_n.x.array[prob.dof_map("H")] = p0
            e = alpha * p0 / (2.0 * (lam + G))
            exact = (e, e)
        else:
            exact = (s0 * (1 - nu**2) / E, -s0 * nu * (1 + nu) / E)
        info = prob.solve(1.0)
        _require_success(info, f"B-20{case}")
        u = prob.field("M")
        ue = fem.Function(u.function_space)
        ue.interpolate(lambda x: np.vstack((exact[0] * x[0], exact[1] * x[1])))
        err = float(np.max(np.abs(u.x.array - ue.x.array))) if u.x.array.size else 0.0
        scale = float(np.max(np.abs(ue.x.array))) if ue.x.array.size else 1.0
        errors[case] = _comm().allreduce(err, op=MPI.MAX) / _comm().allreduce(scale, op=MPI.MAX)

    for case in ("a", "b", "c"):
        run(case)
    worst = max(errors.values())
    return BenchmarkResult(
        "B-20",
        "FEM patch tests: traction, thermal strain, Biot pressure (P2, L0)",
        "max relative nodal displacement error",
        worst,
        1e-10,
        worst <= 1e-10,
        {"errors": errors},
    )


# ----------------------------------------------------------------------------- B-05 Lamé
def b05_lame(levels: int = 4, output_dir: Path | None = None) -> BenchmarkResult:
    """Lamé cylinder: quarter annulus, internal pressure, symmetry rollers, plane strain.

    Affine (polygonal) geometry, so the L² displacement order is limited to 2 by the boundary
    approximation.
    """
    import ufl

    from geosimux.coupling.field_problem import FieldProblem
    from geosimux.geometry.structured import boundary_facets, facet_measure, quarter_annulus
    from geosimux.physics.mechanics import ElasticMechanics

    props = poroelastic_properties()
    K, G = props.K, props.G
    nu = (3 * K - 2 * G) / (2 * (3 * K + G))
    a, b, P = 1.0, 4.0, 10e6
    l2_errors, hoop_errors, sizes = [], [], []
    for level in range(levels):
        n_r, n_t = 6 * 2**level, 8 * 2**level
        msh = quarter_annulus(_comm(), a, b, n_r, n_t)
        inner = boundary_facets(msh, lambda x: np.abs(np.hypot(x[0], x[1]) - a) < GEOM_TOL)
        x_axis = boundary_facets(msh, lambda x: np.abs(x[1]) < GEOM_TOL)
        y_axis = boundary_facets(msh, lambda x: np.abs(x[0]) < GEOM_TOL)
        ds = facet_measure(msh, {1: inner})
        n = ufl.FacetNormal(msh)
        prob = FieldProblem(msh, ("M",), f"b05_{level}")
        block = ElasticMechanics(K, G, tractions=[(-P * n, ds(1))])
        prob.add_block(block)
        prob.add_dirichlet("M", x_axis, component=1)
        prob.add_dirichlet("M", y_axis, component=0)
        info = prob.solve(1.0)
        _require_success(info, f"B-05 level {level}")
        if output_dir is not None and level == levels - 1:
            from geosimux.coupling.run_output import RunOutput

            out = RunOutput(
                output_dir,
                prob,
                nodal={"displacement": "M"},
                cells={"total_stress": block.total_stress(prob.ctx)},
                config={"benchmark": "B-05", "n_r": n_r, "n_theta": n_t, "pressure_Pa": P},
            )
            out.record_solve(1.0, 1.0, info, 0.0)
            out.write_fields(1.0)
            out.save_state(0, 1.0)
            out.close()
        u = prob.field("M")
        x = ufl.SpatialCoordinate(msh)
        r = ufl.sqrt(x[0] ** 2 + x[1] ** 2)
        A, B = an.lame_coefficients(P, a, b)
        ur = ((1 - 2 * nu) * A * r + B / r) / (2 * G)
        u_ex = ur * x / r
        dx_hi = ufl.Measure("dx", domain=msh, metadata={"quadrature_degree": 8})
        err = math.sqrt(_assemble_scalar(ufl.inner(u - u_ex, u - u_ex) * dx_hi))
        ref = math.sqrt(_assemble_scalar(ufl.inner(u_ex, u_ex) * dx_hi))
        l2_errors.append(err / ref)
        eps = ufl.sym(ufl.grad(u))
        lam = K - 2 * G / 3
        sigma = lam * ufl.tr(eps) * ufl.Identity(2) + 2 * G * eps
        t_vec = ufl.as_vector((-x[1] / r, x[0] / r))
        hoop = _assemble_scalar(ufl.dot(t_vec, sigma * t_vec) * ds(1)) / _assemble_scalar(
            1.0 * ds(1)
        )
        hoop_exact = float(an.lame_hoop_stress(a, P, a, b))
        hoop_errors.append(abs(hoop - hoop_exact) / abs(hoop_exact))
        sizes.append((n_r, n_t))
    orders = _orders(l2_errors)
    ok = orders[-1] >= 1.9 and l2_errors[-1] <= 1e-3 and hoop_errors[-1] <= 1e-2
    return BenchmarkResult(
        "B-05",
        "Lamé thick-walled cylinder, plane strain (P2, affine geometry)",
        "observed L² displacement order (finest pair)",
        orders[-1],
        1.9,
        ok,
        {
            "grids_n_r_n_theta": sizes,
            "relative_l2_errors": l2_errors,
            "orders": orders,
            "inner_hoop_stress_relative_errors": hoop_errors,
            "nu": nu,
        },
    )


# ----------------------------------------------------------------------------- B-07 heat
def b07_heat(step_counts: Sequence[int] = (10, 20, 40, 80), n_x: int = 400) -> BenchmarkResult:
    """Slab 0 ≤ x ≤ L with sudden surface temperature at x = 0 and an insulated face at x = L.

    Fine P1 mesh (spatial error well below the time error); backward Euler with N uniform
    steps to t* = 0.1 L²/κ; error = max nodal |T − T_ex| / |T_s − T_i| at t*.
    """
    from mpi4py import MPI

    from geosimux.coupling.field_problem import FieldProblem
    from geosimux.geometry.structured import boundary_facets, rectangle
    from geosimux.physics.thermal import HeatConduction

    L, rho_c, lam = 1.0, 2.0e6, 2.0
    kappa = lam / rho_c
    T_i, T_s = 293.15, 303.15
    t_star = 0.1 * L**2 / kappa
    errors = []
    for n_steps in step_counts:
        msh = rectangle(_comm(), L, L / 50.0, n_x, 1)
        prob = FieldProblem(msh, ("T",), f"b07_{n_steps}")
        prob.add_block(HeatConduction(rho_c, lam))
        prob.add_dirichlet("T", boundary_facets(msh, lambda x: np.isclose(x[0], 0.0))).set(T_s)
        prob.w_n.x.array[:] = T_i
        dt = t_star / n_steps
        for _ in range(n_steps):
            _require_success(prob.solve(dt), "B-07")
            prob.commit()
        idx, coords = _owned_dofs_on(prob, "T", lambda x: np.full(x.shape[1], True))
        Th = prob.values("T")[idx]
        Te = an.slab_temperature(coords[:, 0], t_star, T_i, T_s, L, kappa)
        local = float(np.max(np.abs(Th - Te))) if idx.size else 0.0
        errors.append(_comm().allreduce(local, op=MPI.MAX) / abs(T_s - T_i))
    orders = _orders(errors)
    ok = abs(orders[-1] - 1.0) <= 0.1 and errors[-1] <= 1e-2
    return BenchmarkResult(
        "B-07",
        "Transient conduction in a slab, backward Euler (Carslaw & Jaeger)",
        "observed time order (finest pair)",
        orders[-1],
        0.1,
        ok,
        {
            "step_counts": list(step_counts),
            "relative_max_errors": errors,
            "orders": orders,
            "n_x": n_x,
            "t_star_s": t_star,
            "criterion": "|order − 1| ≤ 0.1 and finest error ≤ 1e-2",
        },
    )


# ----------------------------------------------------------------------------- B-08 Terzaghi
TERZAGHI_HEIGHT, TERZAGHI_WIDTH, TERZAGHI_LOAD = 10.0, 0.5, 1e6


def terzaghi_problem(ny: int, tag: str) -> tuple[Any, Any]:
    """The B-08 column (also used by B-14a): laterally confined, loaded and drained at the top."""
    from dolfinx import fem

    from geosimux.coupling.field_problem import FieldProblem
    from geosimux.geometry.structured import boundary_facets, facet_measure, rectangle
    from geosimux.physics.hydraulics import DarcyMassBalance
    from geosimux.physics.mechanics import ElasticMechanics

    props = poroelastic_properties()
    H, width = TERZAGHI_HEIGHT, TERZAGHI_WIDTH
    msh = rectangle(_comm(), width, H, 1, ny)
    top = boundary_facets(msh, lambda x: np.isclose(x[1], H))
    bottom = boundary_facets(msh, lambda x: np.isclose(x[1], 0.0))
    sides = boundary_facets(msh, lambda x: np.isclose(x[0], 0.0) | np.isclose(x[0], width))
    ds = facet_measure(msh, {1: top})
    prob = FieldProblem(msh, ("M", "H"), tag)
    prob.add_block(
        ElasticMechanics(
            props.K,
            props.G,
            biot_alpha=props.alpha,
            tractions=[(fem.Constant(msh, np.array([0.0, -TERZAGHI_LOAD])), ds(1))],
        )
    )
    prob.add_block(DarcyMassBalance(props.M, props.alpha, props.mobility))
    prob.add_dirichlet("M", sides, component=0)
    prob.add_dirichlet("M", bottom, component=1)
    prob.add_dirichlet("H", top)
    return msh, prob


def b08_terzaghi(
    n_y: int = 200, steps_per_decade: int = 2000, output_dir: Path | None = None
) -> BenchmarkResult:
    """Terzaghi consolidation of a 10 m column: instantaneous load, drained top.

    Step 0 has Δt = 0 (undrained response); the column is laterally confined and impermeable
    except at the top. p(z, t) is compared with :func:`analytical.terzaghi_pressure` at
    T_v = c_v t/H² ∈ {0.01, 0.05, 0.2, 0.5, 1.0}. Also reports the Vermeer–Verruijt minimum
    first step (spec 01 H.5), measured as the smallest Δt after the undrained step for which
    the pressure stays within [0, p₀] (to 1e-9 p₀), expressed as C = Δt_min c_v/h².
    """
    props = poroelastic_properties()
    H = TERZAGHI_HEIGHT
    c_v = props.c_v
    p0 = an.terzaghi_initial_pressure(
        TERZAGHI_LOAD, props.alpha, props.M, props.constrained_modulus
    )
    build = terzaghi_problem

    marks_tv = (0.01, 0.05, 0.2, 0.5, 1.0)
    marks = [tv * H**2 / c_v for tv in marks_tv]
    _, prob = build(n_y, "b08")
    idx, coords = _owned_dofs_on(prob, "H", lambda x: np.isclose(x[0], 0.0))
    grid = _time_grid(1e-4 * H**2 / c_v, marks[-1], steps_per_decade, marks)
    out = None
    if output_dir is not None:
        from geosimux.coupling.run_output import RunOutput

        out = RunOutput(
            output_dir,
            prob,
            nodal={"displacement": "M", "pore_pressure": "H"},
            config={"benchmark": "B-08", "n_y": n_y, "steps_per_decade": steps_per_decade},
        )
    errors: dict[float, float] = {}
    t_prev = 0.0
    undrained = None
    for t in grid:
        wall = time.perf_counter()
        info = prob.solve(t - t_prev)
        _require_success(info, f"B-08 t={t:.3e}")
        prob.commit()
        if out is not None:
            out.record_solve(t, t - t_prev, info, time.perf_counter() - wall)
            if t == 0.0 or any(math.isclose(t, tm, rel_tol=1e-12) for tm in marks):
                out.write_fields(t)
        if t == 0.0:
            p = prob.values("H")[idx]
            interior = coords[:, 1] < H - 2.0 * H / n_y - 1e-9
            undrained = float(np.max(np.abs(p[interior] - p0)) / p0) if interior.any() else 0.0
        for tv, tm in zip(marks_tv, marks, strict=True):
            if math.isclose(t, tm, rel_tol=1e-12):
                p = prob.values("H")[idx]
                pe = an.terzaghi_pressure(H - coords[:, 1], t, p0, H, c_v)
                errors[tv] = float(np.max(np.abs(p - pe)) / p0)
        t_prev = t
    worst = max(errors.values())
    if out is not None:
        out.save_state(len(grid) - 1, float(grid[-1]))
        out.close({"errors_by_Tv": errors})

    # Vermeer–Verruijt minimum first step on a coarser mesh (measurement, not a criterion)
    ny_vv = 40
    h_vv = H / ny_vv
    calls = [0]

    def overshoot(dt: float) -> float:
        calls[0] += 1
        _, pr = build(ny_vv, f"b08vv_{calls[0]}")
        _require_success(pr.solve(0.0), "B-08 VV undrained")
        pr.commit()
        _require_success(pr.solve(dt), "B-08 VV step")
        values = pr.field("H").x.array
        return float(max(np.max(values) - p0, -np.min(values), 0.0) / p0)

    lo, hi = 1e-4 * h_vv**2 / c_v, 10.0 * h_vv**2 / c_v
    if overshoot(hi) > 1e-9 or overshoot(lo) <= 1e-9:
        vv_constant = float("nan")
    else:
        for _ in range(20):
            mid = math.sqrt(lo * hi)
            if overshoot(mid) > 1e-9:
                lo = mid
            else:
                hi = mid
        vv_constant = hi * c_v / h_vv**2
    return BenchmarkResult(
        "B-08",
        "Terzaghi consolidation, monolithic P2–P1",
        "max |p − p_ex|/p₀ over five times",
        worst,
        1e-3,
        worst <= 1e-3,
        {
            "errors_by_Tv": errors,
            "undrained_step_error": undrained,
            "p0_Pa": p0,
            "c_v_m2_s": c_v,
            "n_y": n_y,
            "steps_per_decade": steps_per_decade,
            "n_steps": int(len(grid) - 1),
            "vermeer_verruijt_constant_measured": vv_constant,
            "vv_mesh_h_m": h_vv,
            "vermeer_verruijt_constant_linear_elements": 1.0 / 6.0,
        },
    )


# ----------------------------------------------------------------------------- B-09 Mandel
MANDEL_HALF_WIDTH, MANDEL_HALF_HEIGHT, MANDEL_LOAD = 1.0, 1.0, 1e6


class MandelPlate:
    """The B-09 quarter domain with a rigid frictionless plate (also used by B-14b).

    Each :meth:`step` solves twice (plate displacement d = 0 and d = 1) from the same committed
    state; the problem is linear, so the solution and the plate reaction are affine in d, and d
    is chosen so the reaction equals −σ₀a. The caller commits.
    """

    def __init__(self, n: int, grading: float, tag: str) -> None:
        from mpi4py import MPI

        from geosimux.coupling.field_problem import FieldProblem
        from geosimux.geometry.structured import boundary_facets, rectangle
        from geosimux.physics.hydraulics import DarcyMassBalance
        from geosimux.physics.mechanics import ElasticMechanics

        props = poroelastic_properties()
        a, b = MANDEL_HALF_WIDTH, MANDEL_HALF_HEIGHT
        msh = rectangle(_comm(), a, b, n, n, x_grading=grading)
        left = boundary_facets(msh, lambda x: np.isclose(x[0], 0.0))
        right = boundary_facets(msh, lambda x: np.isclose(x[0], a))
        bottom = boundary_facets(msh, lambda x: np.isclose(x[1], 0.0))
        top = boundary_facets(msh, lambda x: np.isclose(x[1], b))
        prob = FieldProblem(msh, ("M", "H"), tag)
        prob.add_block(ElasticMechanics(props.K, props.G, biot_alpha=props.alpha))
        prob.add_block(DarcyMassBalance(props.M, props.alpha, props.mobility))
        prob.add_dirichlet("M", left, component=0)
        prob.add_dirichlet("M", bottom, component=1)
        self.plate = prob.add_dirichlet("M", top, component=1)
        prob.add_dirichlet("H", right)
        dofs, n_owned = self.plate.bc.dof_indices()
        self._plate_dofs = dofs[:n_owned]
        self._sum = MPI.SUM
        self.prob = prob

    def reaction(self) -> float:
        local = float(np.sum(self.prob.residual_vector()[self._plate_dofs]))
        return float(_comm().allreduce(local, op=self._sum))

    def step(self, dt: float, label: str) -> tuple[Any, float, dict[str, float]]:
        """Solve one step with the plate resultant −σ₀a; returns (info, d, residual_inf)."""
        prob, plate = self.prob, self.plate
        plate.set(0.0)
        _require_success(prob.solve(dt), f"{label} (d=0)")
        w0, r0 = prob.w.x.array.copy(), self.reaction()
        plate.set(1.0)
        info1 = prob.solve(dt)
        _require_success(info1, f"{label} (d=1)")
        w1, r1 = prob.w.x.array.copy(), self.reaction()
        d = (-MANDEL_LOAD * MANDEL_HALF_WIDTH - r0) / (r1 - r0)
        prob.w.x.array[:] = w0 + d * (w1 - w0)
        prob.w.x.scatter_forward()
        plate.set(d)
        return info1, d, prob.residual_inf()


def b09_mandel(
    n: int = 32,
    steps_per_decade: int = 200,
    grading: float = 1.0,
    output_dir: Path | None = None,
) -> BenchmarkResult:
    """Mandel's problem on the quarter domain [0, a] × [0, b] with a rigid frictionless plate.

    Compared with two references: the series (:func:`analytical.mandel_pressure`) and the
    reduced 1D system derived independently from the governing equations
    (:func:`analytical.mandel_reduced_pressure`), which must agree with each other to 1e-5 p₀.

    The plate is a uniform vertical displacement d(t) of the top edge whose resultant equals the
    applied force. Each step is solved twice (d = 0 and d = 1) from the same committed state;
    the problem is linear, so the solution and the top reaction are affine in d, and d is chosen
    so the reaction equals −σ₀a. No analytical quantity enters the boundary conditions.
    """
    from geosimux.physics.mechanics import ElasticMechanics

    props = poroelastic_properties()
    und = props.undrained
    a, sigma0 = MANDEL_HALF_WIDTH, MANDEL_LOAD
    c = an.mandel_consolidation_coefficient(
        props.mobility, props.G, und["B"], und["nu"], und["nu_u"]
    )
    p0 = und["B"] * (1 + und["nu_u"]) * sigma0 / 3.0
    mandel = MandelPlate(n, grading, "b09")
    prob = mandel.prob

    marks_t = (0.01, 0.05, 0.1, 0.5, 1.0)
    marks = [tt * a**2 / c for tt in marks_t]
    grid = _time_grid(1e-4 * a**2 / c, 2.0 * a**2 / c, steps_per_decade, marks)
    idx, coords = _owned_dofs_on(prob, "H", lambda x: np.isclose(x[1], 0.0))
    centre = np.flatnonzero(np.isclose(coords[:, 0], 0.0))
    errors: dict[float, float] = {}
    snapshots: dict[float, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    centre_history: list[tuple[float, float]] = []
    t_prev = 0.0
    worst_residual = 0.0
    out = None
    if output_dir is not None:
        import ufl

        from geosimux.coupling.run_output import RunOutput

        mech = prob.blocks[0]
        assert isinstance(mech, ElasticMechanics)
        out = RunOutput(
            output_dir,
            prob,
            nodal={"displacement": "M", "pore_pressure": "H"},
            cells={
                "effective_stress": mech.effective_stress(prob.ctx),
                "darcy_flux": -props.mobility * ufl.grad(prob.ctx.trial["H"]),
            },
            config={"benchmark": "B-09", "n": n, "steps_per_decade": steps_per_decade},
        )
    for t in grid:
        dt = t - t_prev
        wall = time.perf_counter()
        info1, d, res = mandel.step(dt, f"B-09 t={t:.3e}")
        worst_residual = max(worst_residual, *res.values())
        prob.commit()
        if out is not None:
            out.record_solve(
                t,
                dt,
                info1,
                time.perf_counter() - wall,
                plate_displacement_m=d,
                residual_inf_after_superposition=res,
            )
            if t == 0.0 or any(math.isclose(t, tm, rel_tol=1e-12) for tm in marks):
                out.write_fields(t)
        p = prob.values("H")[idx]
        if centre.size:
            centre_history.append((t, float(p[centre[0]])))
        for tt, tm in zip(marks_t, marks, strict=True):
            if math.isclose(t, tm, rel_tol=1e-12):
                pe = an.mandel_pressure(
                    coords[:, 0], t, sigma0 * a, a, und["B"], und["nu"], und["nu_u"], c
                )
                errors[tt] = float(np.max(np.abs(p - pe)) / p0)
                snapshots[tt] = (coords[:, 0].copy(), p.copy(), pe)
        t_prev = t
    if out is not None:
        out.save_state(len(grid) - 1, float(grid[-1]))
        out.close({"errors_by_ct_over_a2": errors})
    # Second, independent reference: the reduced 1D system (analytical.mandel_reduced_pressure)
    reduced_vs_series: dict[float, float] = {}
    fem_vs_reduced: dict[float, float] = {}
    for tt, (xs, ph, pe) in snapshots.items():
        pr = an.mandel_reduced_pressure(
            xs,
            tt * a**2 / c,
            sigma0,
            a,
            props.K,
            props.G,
            props.alpha,
            props.M,
            props.mobility,
            MANDEL_REDUCED_ELEMENTS,
        )[0]
        reduced_vs_series[tt] = float(np.max(np.abs(pr - pe)) / p0)
        fem_vs_reduced[tt] = float(np.max(np.abs(ph - pr)) / p0)
    hist = np.asarray(centre_history)
    exact_centre = np.array(
        [
            an.mandel_pressure(
                np.array([0.0]), t, sigma0 * a, a, und["B"], und["nu"], und["nu_u"], c
            )[0]
            for t in hist[:, 0]
        ]
    )
    peak_h = float(np.max(hist[1:, 1]))
    peak_e = float(np.max(exact_centre[1:]))
    cryer = peak_h > p0 * (1 + 1e-3)
    peak_error = abs(peak_h - peak_e) / p0
    worst = max(errors.values())
    second_ref_ok = max(reduced_vs_series.values()) <= 1e-5 and max(fem_vs_reduced.values()) <= 1e-2
    ok = cryer and peak_error <= 1e-2 and worst <= 1e-2 and second_ref_ok
    return BenchmarkResult(
        "B-09",
        "Mandel's problem, rigid frictionless plate, monolithic P2–P1 (hard gate M2)",
        "max |p − p_ex|/p₀ over five times",
        worst,
        1e-2,
        ok,
        {
            "errors_by_ct_over_a2": errors,
            "second_reference": "reduced 1D system, exact in time, "
            f"{MANDEL_REDUCED_ELEMENTS} linear elements",
            "reduced_vs_series_by_ct_over_a2": reduced_vs_series,
            "fem_vs_reduced_by_ct_over_a2": fem_vs_reduced,
            "p0_Pa": p0,
            "c_m2_s": c,
            "centre_peak_over_p0": peak_h / p0,
            "centre_peak_over_p0_exact": peak_e / p0,
            "peak_error_over_p0": peak_error,
            "mandel_cryer_effect": bool(cryer),
            "n": n,
            "grading": grading,
            "steps_per_decade": steps_per_decade,
            "n_steps": int(len(grid) - 1),
            "max_residual_inf_after_superposition": worst_residual,
            "B": und["B"],
            "nu": und["nu"],
            "nu_u": und["nu_u"],
        },
    )


FEM_REGISTRY: dict[str, Callable[..., BenchmarkResult]] = {
    "B-20": b20_patch_tests,
    "B-05": b05_lame,
    "B-07": b07_heat,
    "B-08": b08_terzaghi,
    "B-09": b09_mandel,
    **FEM3D_REGISTRY,
}
"""2D baselines (this module), the 3D benchmarks (mod:`.fem_benchmarks_3d`) and the
benchmarks (:mod:`.fem_numerics`: B-06, B-13, B-14, B-11, B-10-MPI4)."""


def _register_numerics() -> None:
    from geosimux.verification.fem_numerics import NUMERICS_REGISTRY, b10_mpi4

    FEM_REGISTRY.update(NUMERICS_REGISTRY)
    FEM_REGISTRY["B-10-MPI4"] = b10_mpi4


_register_numerics()


FEM_WITH_OUTPUT = ("B-05", "B-08", "B-09", *FEM3D_WITH_OUTPUT)
"""Benchmarks that write fields, diagnostics, state and a manifest when given ``output_dir``."""


def run_fem(benchmark_id: str, output_dir: Path | None = None) -> BenchmarkResult:
    """Run one FEM benchmark; with ``output_dir``, also write its run outputs there."""
    start = time.perf_counter()
    if output_dir is not None and benchmark_id in FEM_WITH_OUTPUT:
        result = FEM_REGISTRY[benchmark_id](output_dir=Path(output_dir) / benchmark_id)
    else:
        result = FEM_REGISTRY[benchmark_id]()
    result.duration_s = time.perf_counter() - start
    return result
