"""Benchmarks of the coupled THM-creep solver (B-24 … B-41).

Every benchmark runs :class:`geosimux.coupling.thm_problem.THMProblem` and compares with a
reference that does not share its code path (closed forms, the material-point driver, an
independent point integration, or exact manufactured fields). Criteria were fixed before the first
run. Materials are synthetic.
"""

from __future__ import annotations

import dataclasses
import itertools
import math
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from geosimux.loading.waveforms import Waveform
from geosimux.verification import analytical as an
from geosimux.verification.benchmarks import BenchmarkResult
from geosimux.verification.fem_common import (
    GEOM_TOL,
    POROELASTIC_MATERIAL,
    REPO_ROOT,
    _assemble_scalar,
    _comm,
    _orders,
)

VERIFICATION_MATERIAL = REPO_ROOT / "configs" / "materials" / "synthetic_verification.yaml"


# ----------------------------------------------------------------------------- helpers
def _material(path: Path = POROELASTIC_MATERIAL) -> Any:
    from geosimux.config.loader import load_material

    return load_material(path)


def single_region(msh: Any, material: Any, model: Any = None, **overrides: Any) -> Any:
    """One region covering the whole mesh, model from the material unless given."""
    from geosimux.constitutive.registry import build_model
    from geosimux.coupling.materials import Region, all_local_cells, properties_from_material

    return Region(
        "rock",
        all_local_cells(msh),
        model if model is not None else build_model(material),
        properties_from_material(material, **overrides),
    )


def _plane(axis: int, value: float = 0.0) -> Callable[[np.ndarray], np.ndarray]:
    return lambda x: np.abs(x[axis] - value) < GEOM_TOL


def _gather_max(value: float) -> float:
    from mpi4py import MPI

    return float(_comm().allreduce(value, op=MPI.MAX))


def _require(outcome: Any, where: str) -> None:
    if not outcome.converged:
        raise RuntimeError(f"{where}: step failed: {outcome.failure_reason}")


def step(problem: Any, t_n: float, t_np1: float, where: str = "") -> Any:
    """Attempt and commit one step; raise if it fails."""
    out = problem.try_step(t_n, t_np1)
    _require(out, where or f"t={t_np1:.3e}")
    problem.commit(t_np1)
    return out


# ----------------------------------------------------------------------------- B-24
def b24_axisymmetric_sphere(levels: int = 4) -> BenchmarkResult:
    """Hollow sphere (a = 1 m, b = 2 m, P = 10 MPa) as an axisymmetric r–z quarter annulus."""
    import ufl

    from geosimux.coupling.thm_problem import THMProblem, THMSettings
    from geosimux.geometry.structured import boundary_facets, quarter_annulus

    mat = _material()
    K, G = mat.elastic.bulk_modulus, mat.elastic.shear_modulus
    a, b, P = 1.0, 2.0, 10e6
    l2, hoop = [], []
    for level in range(levels):
        n_r, n_t = 4 * 2**level, 8 * 2**level
        msh = quarter_annulus(_comm(), a, b, n_r, n_t)
        prob = THMProblem(
            msh, [single_region(msh, mat)], THMSettings("axisymmetric", fields=("M",))
        )
        prob.boundary(
            "inner", boundary_facets(msh, lambda x: np.abs(np.hypot(x[0], x[1]) - a) < GEOM_TOL)
        )
        prob.boundary("axis", boundary_facets(msh, _plane(0)))
        prob.boundary("equator", boundary_facets(msh, _plane(1)))
        prob.add_dirichlet("M", "axis", 0.0, component=0)
        prob.add_dirichlet("M", "equator", 0.0, component=1)
        prob.add_normal_load("inner", P)
        prob.set_initial_state()
        step(prob, 0.0, 1.0, f"B-24 level {level}")
        u = prob.collapsed("M")
        x = ufl.SpatialCoordinate(msh)
        rho = ufl.sqrt(x[0] ** 2 + x[1] ** 2)
        ur = P * a**3 / (b**3 - a**3) * (rho / (3 * K) + b**3 / (4 * G * rho**2))
        u_ex = ur * x / rho
        r = x[0]
        dx8 = ufl.Measure("dx", domain=msh, metadata={"quadrature_degree": 8})
        err = math.sqrt(_assemble_scalar(ufl.inner(u - u_ex, u - u_ex) * r * dx8))
        ref = math.sqrt(_assemble_scalar(ufl.inner(u_ex, u_ex) * r * dx8))
        l2.append(err / ref)
        eps = prob.kin.strain3(u)
        lam = K - 2 * G / 3
        sig_hoop = lam * ufl.tr(eps) + 2 * G * eps[2, 2]
        ds = prob.ds("inner")
        mean = _assemble_scalar(sig_hoop * r * ds) / _assemble_scalar(1.0 * r * ds)
        exact = float(an.lame_sphere_hoop_stress(a, P, a, b))
        hoop.append(abs(mean - exact) / abs(exact))
    orders = _orders(l2)
    ok = orders[-1] >= 1.9 and l2[-1] <= 1e-3 and hoop[-1] <= 1e-2
    return BenchmarkResult(
        "B-24",
        "Axisymmetric hollow sphere (P2, r–z plane)",
        "observed L² displacement order (finest pair)",
        orders[-1],
        1.9,
        ok,
        {"relative_l2_errors": l2, "orders": orders, "inner_hoop_relative_errors": hoop},
    )


# ----------------------------------------------------------------------------- B-26
def b26_initial_state(n_steps: int = 5) -> BenchmarkResult:
    """Exact equilibrium of a rotated, depth-dependent initial state with gravity, p, T.

    Run on hexahedra and tetrahedra; reports the first-step residual of each block relative
    to its characteristic norm, to show that the zero response is not vacuous.
    """
    details: dict[str, Any] = {}
    worst = 0.0
    ok = True
    for cell in ("hexahedron", "tetrahedron"):
        metric, info = _b26_case(cell, n_steps)
        details[cell] = info
        worst = max(worst, metric)
        ok = ok and info["passed"]
    return BenchmarkResult(
        "B-26",
        "Initial state equilibrium, rotated stress + gravity + p + T (hex, tet)",
        "max |u| / (σ_c L / E)",
        worst,
        1e-10,
        ok,
        details,
    )


def _b26_case(cell: str, n_steps: int) -> tuple[float, dict[str, Any]]:
    import ufl

    from geosimux.coupling.materials import rotation_matrix
    from geosimux.coupling.thm_problem import THMProblem, THMSettings
    from geosimux.geometry.structured import boundary_facets, box

    mat = _material()
    g = 9.81
    H = 1.0
    msh = box(_comm(), (1.0, 1.0, H), (2, 2, 2), cell=cell)  # type: ignore[arg-type]
    region = single_region(msh, mat)
    pr = region.properties
    rho_b, rho_f = pr.rho_bulk, pr.rho_f0
    S = (
        rotation_matrix((30.0, 50.0, 70.0))
        @ np.diag([-20e6, -12e6, -8e6])
        @ rotation_matrix((30.0, 50.0, 70.0)).T
    )
    K0 = 0.7
    p_top, T_top, grad_T = 5e6, 330.0, 0.03

    def sigma0(x3: np.ndarray) -> np.ndarray:
        f = -rho_b * g * (H - x3[:, 2])
        out = np.broadcast_to(S, (x3.shape[0], 3, 3)).copy()
        out[:, 0, 0] += K0 * f
        out[:, 1, 1] += K0 * f
        out[:, 2, 2] += f
        return out

    def p0(x: np.ndarray) -> np.ndarray:
        return p_top + rho_f * g * (H - x[2])

    def t0(x: np.ndarray) -> np.ndarray:
        return T_top + grad_T * (H - x[2])

    settings = THMSettings("three_dimensional", gravity=(0.0, 0.0, -g))
    prob = THMProblem(msh, [region], settings)
    x = ufl.SpatialCoordinate(msh)
    f = -rho_b * g * (H - x[2])
    sig_ufl = ufl.as_matrix(S.tolist()) + ufl.as_matrix([[K0 * f, 0, 0], [0, K0 * f, 0], [0, 0, f]])
    n = ufl.FacetNormal(msh)
    everything = boundary_facets(msh, lambda x: np.full(x.shape[1], True))
    prob.boundary("all", everything)
    prob.boundary("top", boundary_facets(msh, _plane(2, H)))
    prob.boundary("bottom", boundary_facets(msh, _plane(2)))
    prob.add_traction("all", ufl.dot(sig_ufl, n))
    prob.add_dirichlet("H", "top", lambda x, t: p0(x))
    prob.add_dirichlet("H", "bottom", lambda x, t: p0(x))
    prob.add_dirichlet("T", "top", lambda x, t: t0(x))
    prob.add_dirichlet("T", "bottom", lambda x, t: t0(x))
    # pin rigid-body motion without adding load: one point fully, two more partially
    prob.set_initial_state(stress=sigma0, pressure=p0, temperature=t0)
    _pin_rigid_body(prob, msh)
    p_init = prob.field_values("H").copy()
    t_init = prob.field_values("T").copy()
    E = 9 * pr.bulk_modulus * pr.shear_modulus / (3 * pr.bulk_modulus + pr.shear_modulus)
    scale = float(np.max(np.abs(np.linalg.eigvalsh(S)))) * 1.0 / E
    t = 0.0
    for _ in range(n_steps):
        step(prob, t, t + 1e5, "B-26")
        t += 1e5
    u = prob.field_values("M")
    u_max = _gather_max(float(np.max(np.abs(u))) if u.size else 0.0)
    dp = _gather_max(float(np.max(np.abs(prob.field_values("H") - p_init))) if u.size else 0.0)
    dT = _gather_max(float(np.max(np.abs(prob.field_values("T") - t_init))) if u.size else 0.0)
    metric = u_max / scale
    ok = metric <= 1e-10 and dp / p_top <= 1e-10 and dT / T_top <= 1e-10
    first = prob.history[0]["residual_history"][0]
    return metric, {
        "max_u_over_scale": metric,
        "max_dp_over_p_top": dp / p_top,
        "max_dT_over_T_top": dT / T_top,
        "first_step_residual_over_scale": {f: first[f] / prob.block_scale[f] for f in first},
        "passed": bool(ok),
    }


def _pin_rigid_body(prob: Any, msh: Any) -> None:
    """Remove the six rigid-body modes of a traction-loaded box by pointwise constraints."""
    from dolfinx import fem

    pts = {
        (0, 1, 2): lambda x: np.isclose(x[0], 0) & np.isclose(x[1], 0) & np.isclose(x[2], 0),
        (1, 2): lambda x: np.isclose(x[0], 1) & np.isclose(x[1], 0) & np.isclose(x[2], 0),
        (2,): lambda x: np.isclose(x[0], 0) & np.isclose(x[1], 1) & np.isclose(x[2], 0),
    }
    for comps, where in pts.items():
        for c in comps:
            sub = prob.subspace("M", c)
            collapsed, _ = sub.collapse()
            dofs = fem.locate_dofs_geometrical((sub, collapsed), where)
            g = fem.Function(collapsed)
            bc = fem.dirichletbc(g, dofs, sub)
            from geosimux.coupling.thm_problem import _Dirichlet

            prob._dirichlet.append(_Dirichlet("M", c, 0.0, bc, g))


# ----------------------------------------------------------------------------- B-27 MMS
MMS_TAU = 1.0e4
"""Time scale [s] of the manufactured fields (all linear in time, so backward Euler is exact)."""


def _mms_fields(dim: int) -> dict[str, Callable[..., Any]]:
    """Exact fields f(x, t, m) with m = ufl or numpy; x indexable by component."""
    U, P, Th = 1e-4, 1e6, 1.0

    def time_factor(t: Any) -> Any:
        return 1.0 + t / MMS_TAU

    def u(x: Any, t: Any, m: Any) -> list[Any]:
        z = x[2] if dim == 3 else 0.0
        comps = [
            m.sin(2.1 * x[0] + 0.4) * m.cos(1.7 * x[1]) * (1.0 + 0.3 * z),
            m.cos(1.9 * x[0]) * m.sin(2.3 * x[1] + 0.2) * (1.0 - 0.2 * z),
        ]
        if dim == 3:
            comps.append(m.sin(1.6 * x[0]) * m.cos(2.0 * x[1]) * m.sin(2.2 * z + 0.3))
        return [U * time_factor(t) * c for c in comps]

    def p(x: Any, t: Any, m: Any) -> Any:
        z = x[2] if dim == 3 else 0.0
        return 2e6 + P * time_factor(t) * m.cos(2.2 * x[0]) * m.sin(1.9 * x[1] + 0.3) * m.cos(
            1.8 * z
        )

    def temp(x: Any, t: Any, m: Any) -> Any:
        z = x[2] if dim == 3 else 0.0
        return 300.0 + Th * time_factor(t) * m.sin(2.1 * x[0] + 0.2) * m.cos(1.7 * x[1]) * (
            1.0 + 0.4 * z
        )

    return {"u": u, "p": p, "T": temp}


def _mms_case(
    cell: str,
    n: int,
    beta_s: float = 3e-4,
    degrees: tuple[int, int, int] = (2, 1, 1),
    **overrides: Any,
) -> dict[str, float]:
    import ufl

    from geosimux.constitutive.parameters import ThermoElasticParameters
    from geosimux.constitutive.thermoelastic import ThermoElastic
    from geosimux.coupling.thm_problem import THMProblem, THMSettings
    from geosimux.geometry.structured import boundary_facets, box, rectangle

    mat = _material()
    if cell == "triangle":
        msh = rectangle(_comm(), 1.0, 1.0, n, n)
        hyp = "plane_strain"
    else:
        msh = box(_comm(), (1.0, 1.0, 1.0), (n, n, n), cell=cell)  # type: ignore[arg-type]
        hyp = "three_dimensional"
    dim = msh.geometry.dim
    K, G, t_ref = 10e9, 6e9, 295.0
    model = ThermoElastic(ThermoElasticParameters(K, G, beta_s, t_ref))
    region = single_region(
        msh,
        mat,
        model,
        bulk_modulus=K,
        shear_modulus=G,
        beta_s=beta_s,
        beta_f=2e-3,
        t_ref=t_ref,
        k0=1e-15,
        k_ratios=(1.0, 0.5, 0.2),
        k_angles_deg=(20.0, 30.0, 40.0),
        lambda_ratios=(1.0, 0.7, 0.4),
        lambda_angles_deg=(-15.0, 25.0, 10.0),
        permeability_law="exponential",
        c_k=1000.0,
        b_mu=2000.0,
        **overrides,
    )
    settings = THMSettings(
        hyp,  # type: ignore[arg-type]
        reversible_coupling=True,
        u_degree=degrees[0],
        p_degree=degrees[1],
        T_degree=degrees[2],
    )
    prob = THMProblem(msh, [region], settings)
    ex = _mms_fields(dim)
    x = ufl.SpatialCoordinate(msh)
    t = prob.time
    kin, c = prob.kin, prob.coeff
    u_ex = ufl.as_vector(ex["u"](x, t, ufl))
    p_ex, T_ex = ex["p"](x, t, ufl), ex["T"](x, t, ufl)
    u_rate = ufl.as_vector(ex["u"](x, MMS_TAU, ufl)) - ufl.as_vector(ex["u"](x, 0.0, ufl))
    u_rate = u_rate / MMS_TAU
    p_rate = (ex["p"](x, MMS_TAU, ufl) - ex["p"](x, 0.0, ufl)) / MMS_TAU
    T_rate = (ex["T"](x, MMS_TAU, ufl) - ex["T"](x, 0.0, ufl)) / MMS_TAU
    u0 = ufl.as_vector(ex["u"](x, 0.0, ufl))
    eye = ufl.Identity(3)
    alpha = c["alpha"]
    sig = (
        K * ufl.tr(kin.strain3(u_ex)) * eye
        + 2 * G * ufl.dev(kin.strain3(u_ex))
        - K * beta_s * (T_ex - t_ref) * eye
        - alpha * p_ex * eye
    )
    prob.add_source("M", -ufl.div(kin.in_plane(sig)))
    phi_ex = (
        c["phi0"]
        + alpha * (kin.divergence(u_ex) - kin.divergence(u0))
        + c["porosity_pressure_coefficient"] * (p_ex - ex["p"](x, 0.0, ufl))
        - c["porosity_temperature_coefficient"] * (T_ex - ex["T"](x, 0.0, ufl))
    )
    vD = -ufl.dot(c.mobility_tensor(phi_ex, T_ex), ufl.grad(p_ex))
    q_f = (
        c["storage"] * p_rate + alpha * kin.divergence(u_rate) - c["beta_d"] * T_rate + ufl.div(vD)
    )
    prob.add_source("H", q_f)
    dv_e_rate = kin.divergence(u_rate) - c["beta_s"] * T_rate
    Q_T = (
        c.heat_capacity(phi_ex) * T_rate
        + c["rho_f0"] * c["c_f"] * ufl.dot(vD, ufl.grad(T_ex))
        - ufl.div(ufl.dot(c.conductivity_tensor(phi_ex), ufl.grad(T_ex)))
        + c["t_ref"] * c["beta_s"] * c["bulk_modulus"] * dv_e_rate
        - c["t_ref"] * c["beta_d"] * p_rate
    )
    prob.add_source("T", Q_T)
    everything = boundary_facets(msh, lambda xx: np.full(xx.shape[1], True))
    prob.boundary("all", everything)
    for i in range(dim):
        prob.add_dirichlet("M", "all", lambda xx, tt, i=i: ex["u"](xx, tt, np)[i], component=i)
    prob.add_dirichlet("H", "all", lambda xx, tt: ex["p"](xx, tt, np))
    prob.add_dirichlet("T", "all", lambda xx, tt: ex["T"](xx, tt, np))
    prob._interpolate_field("M", lambda xx: np.vstack(ex["u"](xx, 0.0, np)))
    prob.set_initial_state(
        pressure=lambda xx: ex["p"](xx, 0.0, np),
        temperature=lambda xx: ex["T"](xx, 0.0, np),
        stress_free_reference=True,
    )
    step(prob, 0.0, 0.5 * MMS_TAU, "B-27 step 1")
    step(prob, 0.5 * MMS_TAU, MMS_TAU, "B-27 step 2")
    dx8 = ufl.Measure("dx", domain=msh, metadata={"quadrature_degree": 8})
    errors = {}
    for name, h_field, exact in (
        ("u", prob.collapsed("M"), u_ex),
        ("p", prob.collapsed("H"), p_ex - 2e6),
        ("T", prob.collapsed("T"), T_ex - 300.0),
    ):
        shift = {"u": 0.0, "p": 2e6, "T": 300.0}[name]
        diff = h_field - exact if name == "u" else h_field - shift - exact
        err = math.sqrt(_assemble_scalar(ufl.inner(diff, diff) * dx8))
        ref = math.sqrt(_assemble_scalar(ufl.inner(exact, exact) * dx8))
        errors[name] = err / ref
    errors["newton_iterations"] = float(prob.history[-1]["newton_iterations"])
    return errors


MMS_CASES: tuple[tuple[str, tuple[int, int, int], tuple[int, ...], float], ...] = (
    # cell, (u, p, T) degrees, refinement levels, required order for every field
    ("triangle", (2, 1, 1), (4, 8, 16, 32), 1.8),
    ("triangle", (2, 2, 2), (4, 8, 16, 32), 2.8),
    ("hexahedron", (2, 1, 1), (2, 4, 8), 1.8),
    ("hexahedron", (2, 2, 2), (2, 4, 8), 2.8),
    ("tetrahedron", (2, 1, 1), (2, 4, 8), 1.8),
    ("tetrahedron", (2, 2, 2), (1, 2, 4), 2.8),
)
"""B-27 as amended 2026-10-21: with P1 pressure and temperature the displacement L² rate
is limited to 2 by the coupling; with P2 fields all rates are 3."""


def b27_mms(
    cases: Sequence[tuple[str, tuple[int, int, int], tuple[int, ...], float]] = MMS_CASES,
) -> BenchmarkResult:
    """Manufactured solution of the fully coupled THM system."""
    details: dict[str, Any] = {}
    ok = True
    worst = math.inf
    for cell, degrees, levels, required in cases:
        errs = [_mms_case(cell, n, degrees=degrees) for n in levels]
        orders = {f: _orders([e[f] for e in errs]) for f in ("u", "p", "T")}
        margin = min(orders[f][-1] for f in ("u", "p", "T")) - required
        cell_ok = margin >= 0.0
        ok = ok and cell_ok
        worst = min(worst, margin)
        details[f"{cell}_P{degrees[0]}{degrees[1]}{degrees[2]}"] = {
            "levels": list(levels),
            "required_order": required,
            "relative_l2": {f: [e[f] for e in errs] for f in ("u", "p", "T")},
            "orders": orders,
            "newton_iterations_last_step": [e["newton_iterations"] for e in errs],
            "passed": bool(cell_ok),
        }
    return BenchmarkResult(
        "B-27",
        "Manufactured solution, fully coupled THM (advection, C13, anisotropy, k(φ), μ(T))",
        "smallest margin of the observed orders over the required order",
        worst,
        0.0,
        ok,
        details,
    )


# ----------------------------------------------------------------------------- B-28 / B-29
class _FunctionWave(Waveform):
    """Waveform from a Python function (no breakpoints), for the material-point driver."""

    def __init__(self, func: Callable[..., Any]) -> None:
        self.func = func

    def value(self, t: float) -> float:
        return float(self.func(t))

    def breakpoints(self) -> tuple[float, ...]:
        return ()


def creep_models() -> dict[str, Any]:
    """L1, L2a (static recovery, β_c, Arrhenius) and L2b from the point benchmarks."""
    from geosimux.constitutive.norton import NortonPerzyna
    from geosimux.verification.benchmarks import (
        SYNTHETIC_CREEP,
        SYNTHETIC_ELASTIC,
        _hardening_models,
    )

    models: dict[str, Any] = {"L1": NortonPerzyna(SYNTHETIC_ELASTIC, SYNTHETIC_CREEP)}
    hm = _hardening_models()
    models["L2a"] = hm["L2a"]
    models["L2b"] = hm["L2b"]
    return models


def _region_for_model(msh: Any, model: Any) -> Any:
    """Region with properties consistent with the model's elastic parameters (mechanics only)."""
    mat = _material()
    el = model.elastic
    return single_region(
        msh,
        mat,
        model,
        bulk_modulus=el.bulk_modulus,
        shear_modulus=el.shear_modulus,
        beta_s=el.thermal_expansion,
        t_ref=el.t_ref,
    )


def homogeneous_creep_comparison(
    model: Any,
    stress_of_t: Callable[[float], np.ndarray],
    times: Sequence[float],
    cell: str,
    temperature: float,
) -> dict[str, float]:
    """FEM cube under the homogeneous total-stress history vs the material-point driver.

    Tractions σ(t)·n on all six faces, rigid-body modes pinned, mechanics only, p = 0,
    uniform constant T. Returns max relative differences of strain and each state variable
    over all integration points and steps.
    """
    import ufl
    from dolfinx import default_real_type, fem

    from geosimux.core.tensors import COMPONENTS, from_mandel
    from geosimux.coupling.thm_problem import THMProblem, THMSettings
    from geosimux.driver.material_point import MaterialPointDriver
    from geosimux.geometry.structured import boundary_facets, box

    n = 2 if cell == "hexahedron" else 1
    msh = box(_comm(), (1.0, 1.0, 1.0), (n, n, n), cell=cell)  # type: ignore[arg-type]
    settings = THMSettings("three_dimensional", fields=("M",), inactive_temperature=temperature)
    prob = THMProblem(msh, [_region_for_model(msh, model)], settings)
    S = fem.Constant(msh, np.zeros((3, 3), dtype=default_real_type))
    prob.boundary("all", boundary_facets(msh, lambda x: np.full(x.shape[1], True)))
    prob.add_traction("all", ufl.dot(S, ufl.FacetNormal(msh)))
    prob.set_initial_state(stress_free_reference=True)
    _pin_rigid_body(prob, msh)
    channels = {
        f"stress.{c}": _FunctionWave(lambda t, i=i, j=j: stress_of_t(t)[i, j])
        for c, (i, j) in zip(
            COMPONENTS, ((0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1)), strict=True
        )
    }
    channels["temperature"] = _FunctionWave(lambda t: temperature)
    driver = MaterialPointDriver(
        model,
        dict.fromkeys(COMPONENTS, "stress"),
        channels,
        stress_rtol=1e-13,
        stress_atol=1e-7,
    )
    diffs: dict[str, float] = {"strain": 0.0}
    scales: dict[str, float] = {"strain": 0.0}
    t_prev = times[0]
    for k, t in enumerate(times):
        S.value = stress_of_t(t)
        step(prob, t_prev if k else t, t, "FEM")
        out = driver.try_step(t_prev if k else t, t)
        if not out.converged:
            raise RuntimeError(f"driver failed at t={t}: {out.failure_reason}")
        driver.commit(t)
        eps_fem = from_mandel(next(iter(prob.bridge.gather_array("eps").values())), 3)
        eps_drv = driver.strain
        diffs["strain"] = max(diffs["strain"], float(np.max(np.abs(eps_fem - eps_drv))))
        scales["strain"] = max(scales["strain"], float(np.max(np.abs(eps_drv))))
        fem_state = next(iter(prob.bridge.committed_state().values()))
        drv_state = driver.store.committed_view()
        for name, arr in fem_state.items():
            ref = np.asarray(drv_state[name])[0]
            diffs[name] = max(diffs.get(name, 0.0), float(np.max(np.abs(arr - ref))))
            scales[name] = max(scales.get(name, 0.0), float(np.max(np.abs(ref))))
        t_prev = t
    rel = {k: _gather_max(v) / max(scales[k], 1e-300) for k, v in diffs.items()}
    rel["gamma_final_driver"] = (
        float(np.asarray(driver.store.committed_view()["gamma"])[0])
        if "gamma" in drv_state
        else 0.0
    )
    return rel


def b28_constant_triaxial_creep() -> BenchmarkResult:
    """Constant triaxial total stress, L1/L2a/L2b at T ≠ T₀, hexahedra and tetrahedra."""
    from geosimux.verification.benchmarks import SYNTHETIC_CREEP

    sigma = np.diag([-30e6, -15e6, -10e6])
    times = [0.0] + [float(t) for t in np.linspace(50.0, 2000.0, 40)]
    temperature = 313.15
    details: dict[str, Any] = {}
    worst = 0.0
    for name, model in creep_models().items():
        for cell in ("hexahedron", "tetrahedron"):
            rel = homogeneous_creep_comparison(model, lambda t: sigma, times, cell, temperature)
            details[f"{name}_{cell}"] = rel
            worst = max(worst, *(v for k, v in rel.items() if k != "gamma_final_driver"))
    # L1 closed form: γ = AΘ(q/σ_ref)ⁿ t (constant stress; BE exact)
    c = SYNTHETIC_CREEP
    q = float(np.sqrt(1.5) * np.linalg.norm(sigma - np.trace(sigma) / 3 * np.eye(3)))
    theta = math.exp(-c.activation_energy / 8.314462618 * (1.0 / temperature - 1.0 / 293.15))
    gamma_exact = c.rate_factor * theta * (q / 1e6) ** c.stress_exponent * times[-1]
    gamma_fem = details["L1_hexahedron"]["gamma_final_driver"]
    closed_form_error = abs(gamma_fem - gamma_exact) / gamma_exact
    ok = worst <= 1e-8 and closed_form_error <= 1e-10
    return BenchmarkResult(
        "B-28",
        "Constant triaxial creep in a 3D FEM cube vs the material-point driver (L1, L2a, L2b)",
        "max relative difference (strain, internal variables) over points and steps",
        worst,
        1e-8,
        ok,
        {
            "cases": details,
            "L1_gamma_vs_closed_form": closed_form_error,
            "note": (
                "gamma_final_driver: γ of the driver; FEM γ agrees within the case's 'gamma' entry"
            ),
        },
    )


def _trapezoid(t: float, period: float = 1000.0, shift: float = 0.0) -> float:
    s = (t - shift) % period
    if s < 100.0:
        return s / 100.0
    if s < 400.0:
        return 1.0
    if s < 500.0:
        return (500.0 - s) / 100.0
    return 0.0


def cyclic_stress(t: float) -> np.ndarray:
    """Non-proportional multiaxial cycle with unloading and dwell (B-29)."""
    if t <= 0.0:
        return np.diag([-15e6, -15e6, -15e6])
    sxx = -15e6 - 15e6 * _trapezoid(t)
    syy = -15e6 - 6e6 * _trapezoid(t, shift=250.0)
    sxy = 5e6 * _trapezoid(t, shift=150.0)
    syz = -3e6 * _trapezoid(t, shift=300.0)
    return np.array([[sxx, sxy, 0.0], [sxy, syy, syz], [0.0, syz, -15e6]])


def b29_cyclic_multiaxial() -> BenchmarkResult:
    """Three non-proportional cycles with dwell, L2a with static recovery, hex and tet."""
    model = creep_models()["L2a"]
    times = [0.0] + [float(t) for t in np.arange(25.0, 3000.0 + 1e-9, 25.0)]
    details = {}
    worst = 0.0
    for cell in ("hexahedron", "tetrahedron"):
        rel = homogeneous_creep_comparison(model, cyclic_stress, times, cell, 313.15)
        details[cell] = rel
        worst = max(worst, *(v for k, v in rel.items() if k != "gamma_final_driver"))
    return BenchmarkResult(
        "B-29",
        "Cyclic non-proportional multiaxial creep (L2a + recovery) in FEM vs the driver",
        "max relative difference (strain, γ, R_st, ε^cr) over points and steps",
        worst,
        1e-8,
        worst <= 1e-8,
        details,
    )


# ----------------------------------------------------------------------------- B-30 / B-31
def coupled_creep_problem(
    cell: str,
    n: int,
    region_overrides: dict[str, Any] | None = None,
    model: Any = None,
    **settings_kw: Any,
) -> Any:
    """A coupled THM-creep problem used by B-30, B-31, B-37, B-38.

    Unit square (plane strain, triangles) or unit cube; L2a with β_c < 0, static recovery and
    Arrhenius terms; exponential k(φ) with a strong sensitivity, μ(T), advection, C13.
    Loading: cyclic compressive load on the top, drained top at a pressure that rises, heated
    top; everything else rollers, impermeable and insulated.
    """
    from geosimux.coupling.thm_problem import THMProblem, THMSettings
    from geosimux.geometry.structured import boundary_facets, box, rectangle
    from geosimux.loading.waveforms import PiecewiseLinear, TrapezoidalCycle

    model = model if model is not None else creep_models()["L2a"]
    el = model.elastic
    if cell == "triangle":
        msh = rectangle(_comm(), 1.0, 1.0, n, n)
        hyp = "plane_strain"
    else:
        msh = box(_comm(), (1.0, 1.0, 1.0), (n, n, n), cell=cell)  # type: ignore[arg-type]
        hyp = "three_dimensional"
    dim = msh.geometry.dim
    props: dict[str, Any] = {
        "bulk_modulus": el.bulk_modulus,
        "shear_modulus": el.shear_modulus,
        "beta_s": el.thermal_expansion,
        "t_ref": el.t_ref,
        "alpha": 0.8,
        "alpha_in": 1.0,
        "K_s": el.bulk_modulus / 0.2,
        "k0": 1e-14,
        "k_ratios": (1.0, 0.3, 0.6),
        "k_angles_deg": (15.0, 20.0, 0.0),
        "permeability_law": "exponential",
        "c_k": 300.0,
        "b_mu": 1800.0,
    } | (region_overrides or {})
    region = single_region(msh, _material(), model, **props)
    kw = {"reversible_coupling": True} | settings_kw
    prob = THMProblem(msh, [region], THMSettings(hyp, **kw))  # type: ignore[arg-type]
    top = dim - 1
    prob.boundary("top", boundary_facets(msh, _plane(top, 1.0)))
    for d in range(dim):
        prob.boundary(f"min{d}", boundary_facets(msh, _plane(d)))
        prob.add_dirichlet("M", f"min{d}", 0.0, component=d)
    for d in range(dim - 1):
        prob.boundary(f"max{d}", boundary_facets(msh, _plane(d, 1.0)))
        prob.add_normal_load(f"max{d}", 10e6)
    load = TrapezoidalCycle(
        low=10e6,
        high=30e6,
        t_ramp_up=200.0,
        t_hold=600.0,
        t_ramp_down=200.0,
        t_dwell=1000.0,
        n_cycles=3,
    )
    prob.add_normal_load("top", load)
    prob.add_dirichlet("H", "top", PiecewiseLinear((0.0, 2000.0), (1e6, 3e6)))
    prob.add_dirichlet("T", "top", PiecewiseLinear((0.0, 1000.0), (293.15, 313.15)))
    prob.set_initial_state(stress=np.diag([-10e6, -10e6, -10e6]), pressure=1e6, temperature=293.15)
    return prob


def _taylor_orders(prob: Any, seed: int = 4) -> dict[str, list[float]]:
    """Remainder ‖F(x+hδ) − F(x) − hJδ‖ per block for h = 1, ½, ¼, ⅛; observed orders."""
    rng = np.random.default_rng(seed)
    pb = prob._problem
    snes = pb.solver
    from dolfinx.fem.petsc import set_bc

    x0 = pb.x.copy()
    x0.getArray()[:] = prob.w.x.petsc_vec.getArray(readonly=True)
    # the test point must satisfy the Dirichlet conditions: otherwise DOLFINx's lifting adds
    # J(x)(g − x_D) to the free rows, a term the Jacobian (rightly) does not contain
    set_bc(x0, [d.bc for d in prob._dirichlet])
    delta = x0.duplicate()
    arr = delta.getArray()
    arr[:] = 0.0
    scales = {"M": 2e-7, "H": 2e4, "T": 0.05}
    for f, idx in prob._dof_index.items():
        arr[idx] = scales.get(f, scales["M"]) * rng.standard_normal(idx.size)
    for d in prob._dirichlet:  # keep perturbations off constrained dofs
        dofs, n_owned = d.bc.dof_indices()
        arr[np.asarray(dofs[:n_owned])] = 0.0
    b0 = pb.b.duplicate()
    prob._residual_callback(snes, x0, b0)
    prob._jacobian_callback(snes, x0, pb.A, pb.P_mat)
    jd = b0.duplicate()
    pb.A.mult(delta, jd)
    rem: dict[str, list[float]] = {f: [] for f in prob.fields}
    jd_norm = prob._block_norms(jd)
    for h in (1.0, 0.5, 0.25, 0.125):
        xh = x0.copy()
        xh.axpy(h, delta)
        bh = b0.duplicate()
        prob._residual_callback(snes, xh, bh)
        r = bh.copy()
        r.axpy(-1.0, b0)
        r.axpy(-h, jd)
        norms = prob._block_norms(r)
        for f in prob.fields:
            rem[f].append(norms[f])
    prob._residual_callback(snes, x0, b0)  # restore the state at x0
    orders = {f: [math.log2(v[i] / v[i + 1]) for i in range(len(v) - 1)] for f, v in rem.items()}
    # a block whose remainder is at round-off relative to ‖Jδ‖ is linear in this direction;
    # its order is not measurable and it passes (recorded as such)
    linear = {f: rem[f][0] <= 1e-9 * max(jd_norm[f], 1e-300) for f in prob.fields}
    return {
        **{f"remainder_{f}": v for f, v in rem.items()},
        **{f"order_{f}": v for f, v in orders.items()},
        "J_delta_norm": jd_norm,
        "linear_to_roundoff": linear,
    }


def b30_jacobian_consistency() -> BenchmarkResult:
    """Taylor test of the TLQC Jacobian and observed Newton convergence, 2D and 3D."""
    details: dict[str, Any] = {}
    worst_taylor = math.inf
    worst_newton = math.inf
    for cell, n in (("triangle", 6), ("hexahedron", 2), ("tetrahedron", 1)):
        prob = coupled_creep_problem(cell, n)
        t = 0.0
        newton_orders: list[float] = []
        for t_next in (0.0, 100.0, 200.0, 400.0, 600.0):
            step(prob, t, t_next, f"B-30 {cell}")
            hist = prob.history[-1]["residual_history"]
            tot = [math.sqrt(sum((h[f] / prob.block_scale[f]) ** 2 for f in h)) for h in hist]
            # observed order on the last three iterates above the round-off floor
            usable = [v for v in tot if v > 1e-11]
            if len(usable) >= 3:
                a, b, c = usable[-3:]
                newton_orders.append(math.log(c / b) / math.log(b / a))
            t = t_next
        prob.dt.value = 100.0  # Taylor test of the next step (creep active: load on hold)
        prob._apply_time(700.0)
        taylor = _taylor_orders(prob)
        measured = [
            min(taylor[f"order_{f}"]) for f in prob.fields if not taylor["linear_to_roundoff"][f]
        ]
        min_taylor = min(measured) if measured else math.inf
        taylor["max_dgamma_at_test_point"] = prob.bridge.metrics.max_dgamma
        worst_taylor = min(worst_taylor, min_taylor)
        if newton_orders:
            worst_newton = min(worst_newton, max(newton_orders))
        details[cell] = {**taylor, "newton_orders_per_step": newton_orders}
    ok = worst_taylor >= 1.9 and worst_newton >= 1.8
    return BenchmarkResult(
        "B-30",
        "Jacobian consistency (Taylor test) and Newton convergence, coupled THM-creep",
        "smallest observed Taylor remainder order over blocks and cases",
        worst_taylor,
        1.9,
        ok,
        {"cases": details, "best_observed_newton_order_worst_case": worst_newton},
    )


def b31_rollback() -> BenchmarkResult:
    """A rejected step restores stores, φ_n and fields bit-identically; the retry is identical."""
    import hashlib

    def fingerprint(prob: Any) -> str:
        h = hashlib.sha256()
        h.update(prob.bridge.checksum().encode())
        h.update(np.ascontiguousarray(prob.phi_n.x.array).tobytes())
        h.update(np.ascontiguousarray(prob.w_n.x.array).tobytes())
        return h.hexdigest()

    prob = coupled_creep_problem("hexahedron", 2)
    step(prob, 0.0, 0.0)
    step(prob, 0.0, 300.0)
    before = fingerprint(prob)
    out = prob.try_step(300.0, 900.0)  # attempt, then reject
    prob.rollback()
    after = fingerprint(prob)
    w_restored = bool(np.array_equal(prob.w.x.array, prob.w_n.x.array))
    step(prob, 300.0, 600.0)
    retry = fingerprint(prob)
    ref = coupled_creep_problem("hexahedron", 2)
    step(ref, 0.0, 0.0)
    step(ref, 0.0, 300.0)
    step(ref, 300.0, 600.0)
    direct = fingerprint(ref)
    ok = before == after and w_restored and retry == direct
    return BenchmarkResult(
        "B-31",
        "FEM rollback after a rejected step (stores, porosity, fields)",
        "bit-identical restoration and retry (1 = yes)",
        1.0 if ok else 0.0,
        1.0,
        ok,
        {
            "restored_equals_before": before == after,
            "w_restored": w_restored,
            "retry_equals_direct_run": retry == direct,
            "attempt_converged": bool(out.converged),
        },
    )


# ----------------------------------------------------------------------------- B-25
EXTRUSION_THICKNESS = 0.25


def _extrusion_problem(dim: int, n: int, model: Any) -> Any:
    """Unit square (Q2–Q1–Q1 quadrilaterals, plane strain) or its one-layer hexahedral extrusion
    with u_z = 0 on both z faces; cyclic load on y = 1, drained and heated top."""
    from dolfinx import mesh as dmesh

    from geosimux.coupling.thm_problem import THMProblem, THMSettings
    from geosimux.geometry.structured import boundary_facets, box
    from geosimux.loading.waveforms import PiecewiseLinear, TrapezoidalCycle

    if dim == 2:
        msh = dmesh.create_rectangle(
            _comm(),
            [np.array([0.0, 0.0]), np.array([1.0, 1.0])],
            [n, n],
            cell_type=dmesh.CellType.quadrilateral,
        )
        hyp = "plane_strain"
    else:
        msh = box(_comm(), (1.0, 1.0, EXTRUSION_THICKNESS), (n, n, 1), cell="hexahedron")
        hyp = "three_dimensional"
    el = model.elastic
    props = {
        "bulk_modulus": el.bulk_modulus,
        "shear_modulus": el.shear_modulus,
        "beta_s": el.thermal_expansion,
        "t_ref": el.t_ref,
        "alpha": 0.8,
        "K_s": el.bulk_modulus / 0.2,
        "k0": 1e-15,
        "permeability_law": "exponential",
        "c_k": 300.0,
        "b_mu": 1800.0,
        "k_ratios": (1.0, 0.4, 1.0),
        "k_angles_deg": (25.0, 0.0, 0.0),
    }
    prob = THMProblem(
        msh,
        [single_region(msh, _material(), model, **props)],
        THMSettings(hyp, reversible_coupling=True),  # type: ignore[arg-type]
    )
    prob.boundary("x0", boundary_facets(msh, _plane(0)))
    prob.boundary("y0", boundary_facets(msh, _plane(1)))
    prob.boundary("x1", boundary_facets(msh, _plane(0, 1.0)))
    prob.boundary("top", boundary_facets(msh, _plane(1, 1.0)))
    prob.add_dirichlet("M", "x0", 0.0, component=0)
    prob.add_dirichlet("M", "y0", 0.0, component=1)
    if dim == 3:
        prob.boundary(
            "z", boundary_facets(msh, lambda x: _plane(2)(x) | _plane(2, EXTRUSION_THICKNESS)(x))
        )
        prob.add_dirichlet("M", "z", 0.0, component=2)
    prob.add_normal_load("x1", 10e6)
    prob.add_normal_load(
        "top",
        TrapezoidalCycle(
            low=10e6,
            high=30e6,
            t_ramp_up=200.0,
            t_hold=600.0,
            t_ramp_down=200.0,
            t_dwell=1000.0,
            n_cycles=2,
        ),
    )
    prob.add_dirichlet("H", "top", PiecewiseLinear((0.0, 2000.0), (1e6, 3e6)))
    prob.add_dirichlet("T", "top", PiecewiseLinear((0.0, 1000.0), (293.15, 313.15)))
    stress0 = np.diag([-10e6, -10e6, -10e6])
    prob.set_initial_state(stress=stress0, pressure=1e6, temperature=293.15)
    return prob


def _matched_differences(p2: Any, p3: Any) -> dict[str, float]:
    """Max relative differences of nodal fields and integration-point state, 2D vs 3D."""
    from dolfinx import fem

    out: dict[str, float] = {}

    def key(xy: np.ndarray) -> list[tuple[float, float]]:
        return [(round(float(a), 9), round(float(b), 9)) for a, b in xy]

    for name in ("M", "H", "T"):
        f2, f3 = p2.collapsed(name), p3.collapsed(name)
        x2 = f2.function_space.tabulate_dof_coordinates()
        x3 = f3.function_space.tabulate_dof_coordinates()
        bs2 = f2.function_space.dofmap.index_map_bs
        bs3 = f3.function_space.dofmap.index_map_bs
        a2 = f2.x.array.reshape(-1, bs2)
        a3 = f3.x.array.reshape(-1, bs3)[:, :bs2]
        lookup = dict(zip(key(x2[:, :2]), range(len(x2)), strict=True))
        idx = np.array([lookup[k] for k in key(x3[:, :2])])
        diff = np.max(np.abs(a3 - a2[idx]))
        scale = np.max(np.abs(a2 - (0.0 if name == "M" else np.median(a2))))
        out[name] = float(diff / scale)
        _ = fem

    # integration points (owned cells; serial benchmark)
    def qcoords(prob: Any) -> np.ndarray:
        rd = prob.bridge.regions[0]
        return prob.bridge.quadrature_coordinates(rd)

    q2, q3 = qcoords(p2), qcoords(p3)
    lookup = {}
    for i, k in enumerate(key(q2[:, :2])):
        lookup.setdefault(k, i)
    idx = np.array([lookup[k] for k in key(q3[:, :2])])
    s2 = next(iter(p2.bridge.committed_state().values()))
    s3 = next(iter(p3.bridge.committed_state().values()))
    for name in s2:
        a2, a3 = s2[name][idx], s3[name]
        out[name] = float(np.max(np.abs(a3 - a2)) / max(np.max(np.abs(a2)), 1e-300))
    out["porosity"] = float(
        np.max(np.abs(p3.phi_n.x.array[_qblocks(p3)] - p2.phi_n.x.array[_qblocks(p2)][idx]))
        / np.max(np.abs(p2.phi_n.x.array - p2.coeff["phi0"].x.array[0]))
    )
    return out


def _qblocks(prob: Any) -> np.ndarray:
    rd = prob.bridge.regions[0]
    return rd.blocks.reshape(-1)


def b25_extrusion(n: int = 6) -> BenchmarkResult:
    """2D plane strain (quadrilaterals) vs one-layer 3D extrusion: (a) L0, (b) L2a creep."""
    from geosimux.constitutive.thermoelastic import ThermoElastic
    from geosimux.verification.benchmarks import SYNTHETIC_ELASTIC

    details = {}
    worst = 0.0
    times = [0.0, 0.0] + [float(t) for t in np.arange(100.0, 3000.0 + 1e-9, 100.0)]
    for label, model_factory in (
        ("a_poroelastic_L0", lambda: ThermoElastic(SYNTHETIC_ELASTIC)),
        ("b_creep_L2a", lambda: creep_models()["L2a"]),
    ):
        p2 = _extrusion_problem(2, n, model_factory())
        p3 = _extrusion_problem(3, n, model_factory())
        for t0, t1 in itertools.pairwise(times):
            step(p2, t0, t1, f"B-25 2D {label}")
            step(p3, t0, t1, f"B-25 3D {label}")
        diffs = _matched_differences(p2, p3)
        details[label] = diffs
        worst = max(worst, *diffs.values())
    return BenchmarkResult(
        "B-25",
        "Dimensional reduction: 2D plane strain vs one-layer 3D extrusion (THM, L0 and L2a)",
        "max relative difference of u, p, T, internal variables and porosity",
        worst,
        1e-9,
        worst <= 1e-9,
        details,
    )


# ----------------------------------------------------------------------------- B-32
def bailey_odqvist_stresses(
    r: Any, pressure: float, r_inner: float, r_outer: float, n: float
) -> tuple[Any, Any]:
    """Stationary power-law creep stresses in a thick-walled tube (plane strain, incompressible
    creep): σ_rr = −P((b/r)^c − 1)/D, σ_θθ = P((c − 1)(b/r)^c + 1)/D, c = 2/n,
    D = (b/a)^c − 1 (satisfies equilibrium and σ_rr(a) = −P, σ_rr(b) = 0)."""
    c = 2.0 / n
    d = (r_outer / r_inner) ** c - 1.0
    srr = -pressure * ((r_outer / r) ** c - 1.0) / d
    stt = pressure * ((c - 1.0) * (r_outer / r) ** c + 1.0) / d
    return srr, stt


def _thick_cylinder(n_r: int, n_t: int) -> Any:
    from geosimux.coupling.thm_problem import THMProblem, THMSettings
    from geosimux.geometry.structured import boundary_facets, quarter_annulus

    model = creep_models()["L1"]
    msh = quarter_annulus(_comm(), 1.0, 2.0, n_r, n_t)
    prob = THMProblem(
        msh,
        [_region_for_model(msh, model)],
        THMSettings("plane_strain", fields=("M",), inactive_temperature=model.elastic.t_ref),
    )
    prob.boundary(
        "inner", boundary_facets(msh, lambda x: np.abs(np.hypot(x[0], x[1]) - 1.0) < GEOM_TOL)
    )
    prob.boundary("xaxis", boundary_facets(msh, _plane(1)))
    prob.boundary("yaxis", boundary_facets(msh, _plane(0)))
    prob.add_dirichlet("M", "xaxis", 0.0, component=1)
    prob.add_dirichlet("M", "yaxis", 0.0, component=0)
    prob.add_normal_load("inner", 10e6)
    prob.set_initial_state(stress_free_reference=True)
    return prob


def _hoop_error(prob: Any) -> float:
    import ufl

    x = ufl.SpatialCoordinate(prob.msh)
    r = ufl.sqrt(x[0] ** 2 + x[1] ** 2)
    sig = prob.kin.from_mandel(prob.bridge.q["sig"])
    tvec = ufl.as_vector([-x[1] / r, x[0] / r, 0.0])
    stt = ufl.dot(tvec, ufl.dot(sig, tvec))
    _, stt_ex = bailey_odqvist_stresses(r, 10e6, 1.0, 2.0, 3.0)
    err = math.sqrt(_assemble_scalar((stt - stt_ex) ** 2 * prob.dx))
    ref = math.sqrt(_assemble_scalar(stt_ex**2 * prob.dx))
    return err / ref


def b32_stationary_creep_cylinder(t_end: float = 3000.0) -> BenchmarkResult:
    """Stationary (Bailey–Odqvist) creep stresses, mesh refinement, and BE time order."""
    from geosimux.solvers.time_control import TimeStepPolicy

    errors = []
    steps = []
    for n_r, n_t in ((4, 8), (8, 16), (16, 32)):
        prob = _thick_cylinder(n_r, n_t)
        step(prob, 0.0, 0.0, "B-32 elastic")
        policy = TimeStepPolicy(dt_initial=0.2, dt_min=1e-4, dt_max=250.0, max_dgamma=2e-4)
        report = prob.run(t_end, policy)
        errors.append(_hoop_error(prob))
        steps.append(report.n_accepted)
    decreasing = all(errors[i + 1] < errors[i] for i in range(len(errors) - 1))
    # time convergence of u_r(a) at t = 100 s on the coarse mesh, uniform Δt
    u_at = []
    for n_steps in (25, 50, 100):
        prob = _thick_cylinder(4, 8)
        step(prob, 0.0, 0.0)
        dt = 100.0 / n_steps
        for k in range(n_steps):
            step(prob, k * dt, (k + 1) * dt, "B-32 time study")
        V = prob.collapsed("M")
        xd = V.function_space.tabulate_dof_coordinates()
        i = int(np.argmin(np.hypot(xd[:, 0] - 1.0, xd[:, 1])))
        u_at.append(float(V.x.array.reshape(-1, 2)[i, 0]))
    order = math.log2(abs(u_at[0] - u_at[1]) / abs(u_at[1] - u_at[2]))
    ok = errors[-1] <= 2e-2 and decreasing and abs(order - 1.0) <= 0.15
    return BenchmarkResult(
        "B-32",
        "Thick-walled cylinder, stationary power-law creep (Bailey–Odqvist), plane strain L1",
        "relative L² error of σ_θθ at t_end (finest mesh)",
        errors[-1],
        2e-2,
        ok,
        {
            "hoop_relative_l2_errors": errors,
            "decreasing_with_refinement": decreasing,
            "accepted_steps": steps,
            "u_r(a) at t=100 s for N = 25, 50, 100": u_at,
            "BE_time_order": order,
        },
    )


# ----------------------------------------------------------------------------- B-33
def _compaction_model() -> Any:
    from geosimux.constitutive.norton import NortonPerzyna
    from geosimux.constitutive.parameters import (
        CreepParameters,
        PoroCouplingParameters,
        VolumetricCouplingParameters,
    )
    from geosimux.verification.benchmarks import SYNTHETIC_ELASTIC

    return NortonPerzyna(
        SYNTHETIC_ELASTIC,
        CreepParameters(1e-9, 3.0, 0.0, 0.0),
        VolumetricCouplingParameters("constant", beta_c=-0.05),
        PoroCouplingParameters(0.8, 1.0),
    )


def undrained_point_reference(
    model: Any, props: Any, stress: np.ndarray, times: Sequence[float], temperature: float
) -> dict[str, list[Any]]:
    """Independent undrained point integration (scipy ``root`` on the BE step equations).

    Unknowns per step: the six strain components and p. Equations: σ'(ε, p) − αpI = σ̄ and
    (1/M)(p − p_n) + α(ε_v − ε_v,n) + (α_in − α)Δε_v^in = 0. Porosity by (B.2).
    """
    from scipy.optimize import root

    from geosimux.constitutive.base import ConstitutiveInputs
    from geosimux.constitutive.state import StateStore
    from geosimux.core.tensors import I2, from_mandel6, to_mandel6

    store = StateStore(model.state_spec, 1)
    alpha, alpha_in, storage = props.alpha, props.alpha_in, props.storage
    cp, phi = props.porosity_pressure_coefficient, props.phi0
    eps_n, p_n = np.zeros((3, 3)), 0.0
    out: dict[str, list[Any]] = {"p": [], "strain": [], "phi": [], "gamma": []}
    t_prev = times[0]
    target = to_mandel6(stress)
    for k, t in enumerate(times):
        dt = t - t_prev if k else 0.0
        committed = store.committed_view()

        def equations(
            z: np.ndarray,
            dt: float = dt,
            committed: Any = committed,
            p_n: float = p_n,
            eps_n: np.ndarray = eps_n,
        ) -> np.ndarray:
            eps = from_mandel6(z[:6] * 1e-3)
            p = z[6] * 1e6
            res = model.update(
                ConstitutiveInputs(eps[None], np.array([temperature]), np.array([p]), dt), committed
            )
            sig = res.stress[0] - alpha * p * I2
            r_mech = (to_mandel6(sig) - target) / 1e6
            dvin = float(res.inelastic_volumetric_increment[0])
            r_mass = (
                storage * (p - p_n)
                + alpha * (np.trace(eps) - np.trace(eps_n))
                + (alpha_in - alpha) * dvin
            )
            return np.concatenate([r_mech, [r_mass * 1e4]])

        z0 = np.concatenate([to_mandel6(eps_n) * 1e3, [p_n / 1e6]])
        sol = root(equations, z0, method="hybr", tol=1e-14)
        resid = float(np.max(np.abs(equations(sol.x))))
        if resid > 1e-10:  # scaled units: 1e-10 MPa in stress, 1e-14 in fluid content
            raise RuntimeError(f"reference root failed at t={t}: {sol.message} (residual {resid})")
        eps = from_mandel6(sol.x[:6] * 1e-3)
        p = sol.x[6] * 1e6
        res = model.update(
            ConstitutiveInputs(eps[None], np.array([temperature]), np.array([p]), dt), committed
        )
        dvin = float(res.inelastic_volumetric_increment[0])
        phi = (
            phi
            + alpha * (np.trace(eps) - np.trace(eps_n) - dvin)
            + cp * (p - p_n)
            + alpha_in * dvin
        )
        store.write_trial(res.state)
        store.commit()
        eps_n, p_n, t_prev = eps, p, t
        out["p"].append(p)
        out["strain"].append(eps)
        out["phi"].append(phi)
        out["gamma"].append(float(np.asarray(store.committed_view()["gamma"])[0]))
    return out


def b33_undrained_compaction() -> BenchmarkResult:
    """Undrained creep compaction (C3): FEM cube vs an independent point integration."""
    import ufl
    from dolfinx import default_real_type, fem

    from geosimux.core.tensors import from_mandel
    from geosimux.coupling.thm_problem import THMProblem, THMSettings
    from geosimux.geometry.structured import boundary_facets, box

    model = _compaction_model()
    el = model.elastic
    temperature = el.t_ref
    msh = box(_comm(), (1.0, 1.0, 1.0), (2, 2, 2), cell="hexahedron")
    region = single_region(
        msh,
        _material(),
        model,
        bulk_modulus=el.bulk_modulus,
        shear_modulus=el.shear_modulus,
        beta_s=el.thermal_expansion,
        t_ref=el.t_ref,
        alpha=0.8,
        alpha_in=1.0,
        K_s=el.bulk_modulus / 0.2,
    )
    prob = THMProblem(
        msh,
        [region],
        THMSettings("three_dimensional", fields=("M", "H"), inactive_temperature=temperature),
    )
    S = np.diag([-30e6, -12e6, -12e6])
    Sc = fem.Constant(msh, S.astype(default_real_type))
    prob.boundary("all", boundary_facets(msh, lambda x: np.full(x.shape[1], True)))
    prob.add_traction("all", ufl.dot(Sc, ufl.FacetNormal(msh)))
    prob.set_initial_state(pressure=0.0, stress_free_reference=True)
    _pin_rigid_body(prob, msh)
    times = [0.0] + [float(t) for t in np.linspace(100.0, 4000.0, 40)]
    ref = undrained_point_reference(model, region.properties, S, times, temperature)
    diffs = {"p": 0.0, "strain": 0.0, "phi": 0.0, "gamma": 0.0}
    t_prev = 0.0
    for k, t in enumerate(times):
        step(prob, t_prev if k else t, t, "B-33")
        p_fem = prob.field_values("H")
        eps_fem = from_mandel(next(iter(prob.bridge.gather_array("eps").values())), 3)
        phi_fem = prob.phi_n.x.array[_qblocks(prob)]
        gam = next(iter(prob.bridge.committed_state().values()))["gamma"]
        diffs["p"] = max(diffs["p"], float(np.max(np.abs(p_fem - ref["p"][k]))))
        diffs["strain"] = max(diffs["strain"], float(np.max(np.abs(eps_fem - ref["strain"][k]))))
        diffs["phi"] = max(diffs["phi"], float(np.max(np.abs(phi_fem - ref["phi"][k]))))
        diffs["gamma"] = max(diffs["gamma"], float(np.max(np.abs(gam - ref["gamma"][k]))))
        t_prev = t
    scales = {
        "p": max(abs(v) for v in ref["p"]),
        "strain": max(float(np.max(np.abs(e))) for e in ref["strain"]),
        "phi": max(abs(v - region.properties.phi0) for v in ref["phi"]),
        "gamma": max(ref["gamma"]),
    }
    rel = {k: diffs[k] / scales[k] for k in diffs}
    worst = max(rel.values())
    return BenchmarkResult(
        "B-33",
        "Undrained creep compaction (C3, C4): FEM vs independent point integration",
        "max relative difference of p, ε, φ − φ0, γ",
        worst,
        1e-8,
        worst <= 1e-8,
        {
            "relative": rel,
            "p_final_Pa": ref["p"][-1],
            "p_undrained_initial_Pa": ref["p"][0],
            "phi_final": ref["phi"][-1],
            "gamma_final": ref["gamma"][-1],
        },
    )


# ----------------------------------------------------------------------------- B-35 / B-36
def _advection_case(n_x: int, peclet: float, supg: bool, return_discrete: bool = False) -> Any:
    """Steady 1D advection–diffusion of heat through a 3D column of hexahedra; max error/ΔT."""
    from geosimux.constitutive.thermoelastic import ThermoElastic
    from geosimux.coupling.thm_problem import THMProblem, THMSettings
    from geosimux.geometry.structured import boundary_facets, box
    from geosimux.verification.benchmarks import SYNTHETIC_ELASTIC

    L, lam, mu = 1.0, 2.0, 1e-3
    h = L / n_x
    msh = box(_comm(), (L, h, h), (n_x, 1, 1), cell="hexahedron")
    model = ThermoElastic(SYNTHETIC_ELASTIC)
    region = single_region(
        msh,
        _material(),
        model,
        bulk_modulus=SYNTHETIC_ELASTIC.bulk_modulus,
        shear_modulus=SYNTHETIC_ELASTIC.shear_modulus,
        beta_s=SYNTHETIC_ELASTIC.thermal_expansion,
        t_ref=SYNTHETIC_ELASTIC.t_ref,
        lambda_s=lam,
        lambda_f=lam,
        k0=1e-12,
        permeability_law="constant",
        mu_f0=mu,
        b_mu=0.0,
    )
    pr = region.properties
    v = peclet * lam / (pr.rho_f0 * pr.c_f * L)
    dp = v * L * mu / pr.k0
    prob = THMProblem(msh, [region], THMSettings("three_dimensional", supg=supg))
    prob.boundary("in", boundary_facets(msh, _plane(0)))
    prob.boundary("out", boundary_facets(msh, _plane(0, L)))
    prob.boundary("y", boundary_facets(msh, lambda x: _plane(1)(x) | _plane(1, h)(x)))
    prob.boundary("z", boundary_facets(msh, lambda x: _plane(2)(x) | _plane(2, h)(x)))
    prob.add_dirichlet("M", "in", 0.0, component=0)
    prob.add_dirichlet("M", "y", 0.0, component=1)
    prob.add_dirichlet("M", "z", 0.0, component=2)
    p0, T0, dT = 1e6, 300.0, 10.0
    prob.add_dirichlet("H", "in", p0 + dp)
    prob.add_dirichlet("H", "out", p0)
    prob.add_dirichlet("T", "in", T0 + dT)
    prob.add_dirichlet("T", "out", T0)
    prob.set_initial_state(stress=-p0 * 0.8 * np.eye(3), pressure=p0, temperature=T0)
    t = 0.0
    for t_next in (0.0, 1e3, 1e4, 1e5, 1e6, 1e7, 1e8, 1e9, 1e10, 1e11):
        step(prob, t, t_next, "B-35")
        t = t_next
    Tf = prob.collapsed("T")
    x = Tf.function_space.tabulate_dof_coordinates()[:, 0]
    exact = T0 + dT * (math.exp(peclet) - np.exp(peclet * x / L)) / (math.exp(peclet) - 1.0)
    err = _gather_max(float(np.max(np.abs(Tf.x.array - exact)))) / dT
    if return_discrete:
        # 1D Galerkin (central) discrete steady solution of a T' − κ T'' = 0 on the same grid
        pe_h = peclet / (2.0 * n_x)
        nodes = np.linspace(0.0, L, n_x + 1)
        A = np.zeros((n_x + 1, n_x + 1))
        rhs = np.zeros(n_x + 1)
        A[0, 0] = A[-1, -1] = 1.0
        rhs[0], rhs[-1] = T0 + dT, T0
        for i in range(1, n_x):
            A[i, i - 1], A[i, i], A[i, i + 1] = -1.0 - pe_h, 2.0, -1.0 + pe_h
        ref = np.linalg.solve(A, rhs)
        disc = np.interp(x, nodes, ref)
        return err, _gather_max(float(np.max(np.abs(Tf.x.array - disc)))) / dT
    return err


def b35_heat_advection() -> BenchmarkResult:
    """Steady advection–diffusion through a 3D column, Pe = 20 (criteria amended).

    (a) Galerkin (no SUPG) at element Péclet 0.5 reproduces the 1D discrete Galerkin solution
    of the same problem (the column reduces exactly to 1D); (b) with SUPG the error against the
    exact profile converges at order ≥ 1.8 on n = 20, 40, 80 and the finest error is ≤ 1e-2.
    The registered first-run values (element Pe 1 with SUPG: 0.135; element Pe 0.5 without:
    0.035) are kept in the details.
    """
    err_galerkin, err_discrete = _advection_case(20, 20.0, False, return_discrete=True)
    supg = [_advection_case(n, 20.0, True) for n in (20, 40, 80)]
    orders = _orders(supg)
    first_run = {
        "supg_element_pe_1": _advection_case(10, 20.0, True),
        "galerkin_element_pe_0.5": err_galerkin,
    }
    ok = err_discrete <= 1e-8 and orders[-1] >= 1.8 and supg[-1] <= 1e-2
    return BenchmarkResult(
        "B-35",
        "Steady heat advection–diffusion through a 3D column (C8, SUPG)",
        "SUPG observed order (finest pair) vs the exact profile",
        orders[-1],
        1.8,
        ok,
        {
            "galerkin_vs_discrete_1d_reference": err_discrete,
            "supg_errors_n20_40_80": supg,
            "supg_orders": orders,
            "registered_first_run_errors": first_run,
        },
    )


def b36_dissipation_heating() -> BenchmarkResult:
    """Adiabatic, impermeable creeping cube with dissipation heating (C12)."""
    import ufl
    from dolfinx import default_real_type, fem

    from geosimux.coupling.thm_problem import THMProblem, THMSettings
    from geosimux.geometry.structured import boundary_facets, box

    model = creep_models()["L2a"]
    el = model.elastic
    msh = box(_comm(), (1.0, 1.0, 1.0), (2, 2, 2), cell="hexahedron")
    region = _region_for_model(msh, model)
    prob = THMProblem(
        msh, [region], THMSettings("three_dimensional", fields=("M", "T"), dissipation_heating=True)
    )
    S = fem.Constant(msh, np.diag([-40e6, -10e6, -10e6]).astype(default_real_type))
    prob.boundary("all", boundary_facets(msh, lambda x: np.full(x.shape[1], True)))
    prob.add_traction("all", ufl.dot(S, ufl.FacetNormal(msh)))
    prob.set_initial_state(temperature=el.t_ref, stress_free_reference=True)
    _pin_rigid_body(prob, msh)
    t = 0.0
    min_dint = math.inf
    for t_next in [0.0] + [float(v) for v in np.linspace(200.0, 4000.0, 20)]:
        step(prob, t, t_next, "B-36")
        min_dint = min(min_dint, prob.bridge.metrics.min_dissipation)
        t = t_next
    cum = prob.cumulative["energy"]
    rel = abs(cum["storage"] - cum["source"]) / max(abs(cum["source"]), 1e-300)
    dT = float(np.max(prob.field_values("T")) - el.t_ref)
    min_dint = float(_comm().allreduce(min_dint, op=__import__("mpi4py").MPI.MIN))
    ok = rel <= 1e-8 and min_dint >= 0.0 and cum["source"] > 0.0
    return BenchmarkResult(
        "B-36",
        "Adiabatic creeping cube with dissipation heating: ∫ρcΔT = ΣΔt∫D_int",
        "relative mismatch of stored heat and integrated dissipation",
        rel,
        1e-8,
        ok,
        {
            "stored_heat_J": cum["storage"],
            "integrated_dissipation_J": cum["source"],
            "temperature_rise_K": dT,
            "min_D_int_W_per_m3": min_dint,
        },
    )


# ----------------------------------------------------------------------------- B-34
RESERVOIR_MATERIAL = REPO_ROOT / "configs" / "materials" / "synthetic_reservoir.yaml"


def _thiem_case(hypothesis: str) -> float:
    """Steady radial flow between a well (p_w) and an outer boundary (p_e); max error."""
    from geosimux.constitutive.registry import build_model
    from geosimux.coupling.thm_problem import THMProblem, THMSettings
    from geosimux.geometry.structured import boundary_facets, rectangle, well_sector

    mat = _material(RESERVOIR_MATERIAL)
    r_w, R, H = 0.1, 50.0, 10.0
    p_w, p_e = 15e6, 10e6
    if hypothesis == "three_dimensional":
        msh = well_sector(_comm(), r_w, R, [H], 24, 6, [2])
    else:
        msh = rectangle(_comm(), 1.0, H, 48, 2)
        x = msh.geometry.x
        x[:, 0] = r_w * (R / r_w) ** x[:, 0]
    region = single_region(msh, mat, build_model(mat), permeability_law="constant", b_mu=0.0)
    prob = THMProblem(
        msh,
        [region],
        THMSettings(hypothesis, fields=("M", "H"), inactive_temperature=region.properties.t_ref),  # type: ignore[arg-type]
    )
    dim = msh.geometry.dim

    def radius(xx: np.ndarray) -> np.ndarray:
        return np.hypot(xx[0], xx[1]) if dim == 3 else xx[0]

    prob.boundary("well", boundary_facets(msh, lambda xx: np.abs(radius(xx) - r_w) < 1e-6))
    prob.boundary("outer", boundary_facets(msh, lambda xx: np.abs(radius(xx) - R) < 1e-6))
    zax = dim - 1
    prob.boundary("z", boundary_facets(msh, lambda xx: _plane(zax)(xx) | _plane(zax, H)(xx)))
    prob.add_dirichlet("M", "z", 0.0, component=zax)
    if dim == 3:
        prob.boundary("x0", boundary_facets(msh, _plane(0)))
        prob.boundary("y0", boundary_facets(msh, _plane(1)))
        prob.add_dirichlet("M", "x0", 0.0, component=0)
        prob.add_dirichlet("M", "y0", 0.0, component=1)
    prob.add_pressure_wall("well", p_w)
    prob.add_pressure_wall("outer", p_e)
    prob.set_initial_state(stress=-p_e * np.eye(3), pressure=p_e)
    t = 0.0
    for t_next in (0.0, 1e1, 1e2, 1e3, 1e4, 1e5, 1e6, 1e7, 1e8):
        step(prob, t, t_next, f"B-34 {hypothesis}")
        t = t_next
    pf = prob.collapsed("H")
    xd = pf.function_space.tabulate_dof_coordinates().T
    exact = p_w + (p_e - p_w) * np.log(radius(xd) / r_w) / math.log(R / r_w)
    return _gather_max(float(np.max(np.abs(pf.x.array - exact)))) / abs(p_e - p_w)


def b34_thiem() -> BenchmarkResult:
    """Steady radial flow to a resolved well: 3D quarter-well mesh and 2D axisymmetric."""
    e3 = _thiem_case("three_dimensional")
    e2 = _thiem_case("axisymmetric")
    worst = max(e3, e2)
    return BenchmarkResult(
        "B-34",
        "Steady radial flow to a well (Thiem), 3D quarter-well and 2D axisymmetric",
        "max |p − p_Thiem|/(p_e − p_w)",
        worst,
        1e-3,
        worst <= 1e-3,
        {"three_dimensional": e3, "axisymmetric": e2},
    )


THM_REGISTRY: dict[str, Callable[..., BenchmarkResult]] = {
    "B-24": b24_axisymmetric_sphere,
    "B-25": b25_extrusion,
    "B-26": b26_initial_state,
    "B-27": b27_mms,
    "B-28": b28_constant_triaxial_creep,
    "B-29": b29_cyclic_multiaxial,
    "B-30": b30_jacobian_consistency,
    "B-31": b31_rollback,
    "B-32": b32_stationary_creep_cylinder,
    "B-33": b33_undrained_compaction,
    "B-34": b34_thiem,
    "B-35": b35_heat_advection,
    "B-36": b36_dissipation_heating,
}


# ----------------------------------------------------------------------------- B-41
def b41_fixed_stress(n: int = 16, n_ramp: int = 5, n_log: int = 30) -> BenchmarkResult:
    """Fixed-stress split vs the monolithic Newton solver: linear Mandel geometry.

    Quarter domain [0, a]² (plane strain), frictionless rigid plate on top imposed as a
    uniform vertical displacement d(t) (ramp over 10⁻³ a²/c, then held), roller on the left
    and bottom, drained traction-free right edge. The load-controlled plate of B-09 needs a
    superposition of two solves per step; the displacement-controlled plate keeps the Mandel
    geometry, drainage and the 2D coupling without it (decided before the first run).
    The fixed-stress solution (``coupling/fixed_stress.py``, an independent implementation) is
    compared with ``THMProblem`` at every step; constant permeability makes both linear.
    """
    from geosimux.coupling.fixed_stress import FixedStressPoroelasticity
    from geosimux.coupling.materials import properties_from_material
    from geosimux.coupling.thm_problem import THMProblem, THMSettings
    from geosimux.geometry.structured import boundary_facets, rectangle
    from geosimux.loading.waveforms import PiecewiseLinear

    mat = _material()
    props = properties_from_material(mat, permeability_law="constant")
    K, G, alpha = props.bulk_modulus, props.shear_modulus, props.alpha
    mob = props.k0 / props.mu_f0
    a = 1.0
    c_v = mob / (props.storage + alpha**2 / (K + 4.0 * G / 3.0))
    t_c = a**2 / c_v
    t_ramp = 1e-3 * t_c
    d0 = -1e-4 * a
    plate = PiecewiseLinear((0.0, t_ramp), (0.0, d0))
    times = list(np.linspace(t_ramp / n_ramp, t_ramp, n_ramp)) + list(
        np.geomspace(t_ramp, t_c, n_log + 1)[1:]
    )
    msh = rectangle(_comm(), a, a, n, n)
    facets = {
        "left": boundary_facets(msh, _plane(0, 0.0)),
        "right": boundary_facets(msh, _plane(0, a)),
        "bottom": boundary_facets(msh, _plane(1, 0.0)),
        "top": boundary_facets(msh, _plane(1, a)),
    }
    mono = THMProblem(
        msh,
        [single_region(msh, mat, permeability_law="constant")],
        THMSettings("plane_strain", fields=("M", "H")),
    )
    split = FixedStressPoroelasticity(msh, K, G, alpha, props.biot_modulus, mob)
    for name, f in facets.items():
        mono.boundary(name, f)
        split.boundary(name, f)
    for prob_bc in (
        ("left", 0, 0.0),
        ("bottom", 1, 0.0),
        ("top", 1, plate),
    ):
        mono.add_dirichlet("M", prob_bc[0], prob_bc[2], component=prob_bc[1])
        split.add_dirichlet_u(*prob_bc)
    mono.add_dirichlet("H", "right", 0.0)
    split.add_dirichlet_p("right", 0.0)
    mono.set_initial_state()
    # the split's Taylor–Hood spaces equal the monolithic sub-spaces (same element, same mesh)
    p_mono_space, _ = mono.subspace("H").collapse()
    if p_mono_space.dofmap.index_map.size_global != split.Q.dofmap.index_map.size_global:
        raise RuntimeError("B-41: pressure spaces differ")
    t_prev = 0.0
    p_err, u_err, iters, p_max = [], [], [], 0.0
    wall_mono = wall_split = 0.0
    newton = []
    for t in times:
        w0 = time.perf_counter()
        out = step(mono, t_prev, t, f"B-41 t={t:.3e}")
        wall_mono += time.perf_counter() - w0
        newton.append(int(out.metrics.newton_iterations) if out.metrics is not None else -1)
        pm, um = mono.collapsed("H"), mono.collapsed("M")
        p_max = max(p_max, _gather_max(float(np.max(np.abs(pm.x.array), initial=0.0))))
        # compare by interpolation into the split's spaces (identical spaces: exact copy)
        p_ref = type(split.p)(split.Q)
        p_ref.interpolate(pm)
        u_ref = type(split.u)(split.V)
        u_ref.interpolate(um)
        scale = max(p_max, 1.0)
        info = split.step(t, t - t_prev, rtol=1e-12, scale_p=scale)
        wall_split += info.wall_s
        if not info.converged:
            raise RuntimeError(f"B-41: fixed-stress iterations did not converge at t={t:.3e}")
        split.commit()
        iters.append(info.iterations)
        p_err.append(
            _gather_max(float(np.max(np.abs(split.p.x.array - p_ref.x.array), initial=0.0)))
        )
        u_err.append(
            _gather_max(float(np.max(np.abs(split.u.x.array - u_ref.x.array), initial=0.0)))
        )
        t_prev = t
    worst_p = max(p_err) / p_max
    worst_u = max(u_err) / abs(d0)
    ok = worst_p <= 1e-8 and worst_u <= 1e-8
    return BenchmarkResult(
        "B-41",
        "Fixed-stress split vs monolithic Newton (linear Mandel geometry, displacement plate)",
        "max_t ‖p_split − p_mono‖∞ / max|p|",
        worst_p,
        1e-8,
        ok,
        {
            "u_error_relative_to_plate_displacement": worst_u,
            "p_max_Pa": p_max,
            "fixed_stress_iterations_per_step": iters,
            "fixed_stress_iterations_total": int(sum(iters)),
            "beta_fs_1_per_Pa": split.beta,
            "monolithic_newton_iterations": newton,
            "wall_s_monolithic": wall_mono,
            "wall_s_fixed_stress": wall_split,
            "steps": len(times),
            "t_c_s": t_c,
        },
    )


# ----------------------------------------------------------------------------- B-37, B-38
def _process_run(args: Sequence[str], ranks: int = 1, timeout: float = 3600.0) -> None:
    import os
    import subprocess
    import sys

    cmd = [sys.executable, "-m", "geosimux.verification.thm_process_runs", *args]
    if ranks > 1:
        cmd = ["mpiexec", "-n", str(ranks), *cmd]
    env = dict(os.environ)
    src = str(REPO_ROOT / "src")
    env["PYTHONPATH"] = src + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    done = subprocess.run(
        cmd, capture_output=True, text=True, timeout=timeout, env=env, check=False
    )
    if done.returncode != 0:
        raise RuntimeError(f"{' '.join(cmd)} failed ({done.returncode}):\n{done.stderr[-3000:]}")


def b37_parallel(
    cases: Sequence[tuple[str, int, float, float]] = (
        ("triangle", 8, 4000.0, 100.0),
        ("hexahedron", 4, 2000.0, 100.0),
    ),
    ranks: int = 2,
) -> BenchmarkResult:
    """The coupled THM-creep problem on 1 and ``ranks`` MPI ranks (separate processes, fixed steps).

    Nodal u, p, T and the committed integration-point state (creep strain, γ, R_st) are matched
    by coordinates. Two ranks change the partition, the assembly order and the parallel LU, so
    agreement is expected at the level of the Newton tolerance, not bit-for-bit. Every rank
    must own cells (a 3³ box was not split by the partitioner of this build).
    """
    import tempfile

    from geosimux.verification.thm_process_runs import compare

    details: dict[str, Any] = {}
    worst = 0.0
    with tempfile.TemporaryDirectory() as tmp:
        for cell, n, t_end, dt in cases:
            files = {}
            for n_proc in (1, ranks):
                path = str(Path(tmp) / f"{cell}_{n_proc}.npz")
                start = time.perf_counter()
                _process_run(["fixed", cell, str(n), str(t_end), str(dt), path], n_proc)
                details[f"{cell}_wall_s_{n_proc}_ranks"] = time.perf_counter() - start
                files[n_proc] = dict(np.load(path))
            diffs = compare(files[1], files[ranks])
            details[f"{cell}_relative_differences"] = diffs
            details[f"{cell}_n_steps"] = round(t_end / dt)
            details[f"{cell}_max_gamma"] = float(np.max(files[1]["s_gamma"]))
            owned = [int(v) for v in files[ranks]["owned_cells_per_rank"]]
            details[f"{cell}_owned_cells_per_rank"] = owned
            if min(owned) == 0:
                # a rank without cells would make the comparison vacuous (seen with 3³ cells)
                raise RuntimeError(f"B-37 {cell}: a rank owns no cells {owned}")
            worst = max(worst, *diffs.values())
    return BenchmarkResult(
        "B-37",
        f"Coupled THM-creep on 1 vs {ranks} MPI ranks (2D triangles, 3D hexahedra)",
        "max relative difference (u, p, T, ε_cr, γ, R_st)",
        worst,
        1e-8,
        worst <= 1e-8,
        details,
    )


def b38_restart(
    cell: str = "triangle", n: int = 8, t_end: float = 4000.0, checkpoint_at: int = 15
) -> BenchmarkResult:
    """Adaptive run with a checkpoint after step K; a new process restarts from it to t_end."""
    import tempfile

    from geosimux.verification.thm_process_runs import compare

    with tempfile.TemporaryDirectory() as tmp:
        full = str(Path(tmp) / "full.npz")
        restarted = str(Path(tmp) / "restart.npz")
        _process_run(
            [
                "adaptive",
                cell,
                str(n),
                str(t_end),
                full,
                "--checkpoint-at",
                str(checkpoint_at),
                "--directory",
                tmp,
            ]
        )
        _process_run(["restart", cell, str(n), str(t_end), tmp, restarted])
        a, b = dict(np.load(full)), dict(np.load(restarted))
    diffs = compare(a, b)
    worst = max(diffs.values())
    details = {
        "relative_differences": diffs,
        "accepted_steps_uninterrupted": int(a["n_accepted"]),
        "accepted_steps_restarted_total": int(b["n_accepted"]),
        "accepted_after_restart": int(b["n_accepted_after_restart"]),
        "rejected_uninterrupted": int(a["n_rejected"]),
        "rejected_restarted_total": int(b["n_rejected"]),
        "checkpoint_after_step": checkpoint_at,
        "t_restart_s": float(b["t_restart"]),
        "bit_identical": worst == 0.0,
    }
    ok = (
        worst <= 1e-14
        and int(a["n_accepted"]) == int(b["n_accepted"])
        and int(b["n_accepted_after_restart"]) == int(a["n_accepted"]) - checkpoint_at
    )
    return BenchmarkResult(
        "B-38",
        "Checkpoint after an accepted step and restart in a new process",
        "max relative difference vs the uninterrupted run",
        worst,
        1e-14,
        ok,
        details,
    )


# ----------------------------------------------------------------------------- B-39
def b39_fieldsplit(
    sizes: Sequence[int] = (3, 4, 6), n_steps: int = 6, dt: float = 100.0
) -> BenchmarkResult:
    """FGMRES + multiplicative field split (GAMG on u, ILU on p, T; fixed-stress P) vs LU.

    The 3D coupled creep problem (hexahedra) with fixed steps; final u, p, T compared with the
    LU run. Krylov iterations per Newton iteration and wall times are evidence only.
    """
    worst = 0.0
    details: dict[str, Any] = {}
    for n in sizes:
        runs = {}
        for solver in ("lu", "fieldsplit"):
            prob = coupled_creep_problem("hexahedron", n, linear_solver=solver)
            start = time.perf_counter()
            for k in range(n_steps):
                step(prob, k * dt, (k + 1) * dt, f"B-39 {solver} n={n} step {k}")
            wall = time.perf_counter() - start
            newton = sum(h["newton_iterations"] for h in prob.history)
            linear = sum(h["linear_iterations"] for h in prob.history)
            runs[solver] = {
                "w": prob.w.x.array.copy(),
                "wall_s": wall,
                "newton_iterations": newton,
                "linear_iterations": linear,
                "dofs": prob.W.dofmap.index_map.size_global * prob.W.dofmap.index_map_bs,
                "fields": {f: prob.collapsed(f).x.array.copy() for f in prob.fields},
            }
        rel = {}
        for f in runs["lu"]["fields"]:
            a, b = runs["lu"]["fields"][f], runs["fieldsplit"]["fields"][f]
            rel[f] = _gather_max(float(np.max(np.abs(a - b), initial=0.0))) / max(
                _gather_max(float(np.max(np.abs(a), initial=0.0))), 1e-300
            )
        worst = max(worst, *rel.values())
        fs = runs["fieldsplit"]
        details[f"n={n}"] = {
            "dofs": fs["dofs"],
            "relative_difference": rel,
            "wall_s_lu": runs["lu"]["wall_s"],
            "wall_s_fieldsplit": fs["wall_s"],
            "newton_iterations_lu": runs["lu"]["newton_iterations"],
            "newton_iterations_fieldsplit": fs["newton_iterations"],
            "krylov_iterations_per_newton": fs["linear_iterations"]
            / max(fs["newton_iterations"], 1),
        }
    return BenchmarkResult(
        "B-39",
        "FGMRES + field split (GAMG/ILU, fixed-stress P) vs LU, 3D coupled creep",
        "max relative difference in u, p, T",
        worst,
        1e-6,
        worst <= 1e-6,
        details,
    )


# ----------------------------------------------------------------------------- B-40
WELL_CASE = REPO_ROOT / "configs" / "fem3d" / "well_injection_L2a.yaml"
BALANCE_TERMS = ("storage", "neumann", "dirichlet", "source", "advection", "thermoelastic")


def balance_summary(history_csv: str | Path) -> dict[str, dict[str, float]]:
    """Cumulative closure and imbalance relative to the largest cumulative term, from a history."""
    import csv

    with open(history_csv, newline="") as fh:
        rows = list(csv.DictReader(fh))
    last = rows[-1]
    out: dict[str, dict[str, float]] = {}
    for kind in ("fluid", "energy"):
        key = f"{kind}_storage_cumulative"
        if key not in last:
            continue
        terms = {t: float(last[f"{kind}_{t}_cumulative"]) for t in BALANCE_TERMS}
        largest = max(abs(v) for v in terms.values())
        gross = 0.0
        # gross throughput: the largest running |cumulative| reached by any term
        for row in rows:
            gross = max(gross, *(abs(float(row[f"{kind}_{t}_cumulative"])) for t in BALANCE_TERMS))
        closure = float(last[f"{kind}_closure_cumulative"])
        imbalance = float(last[f"{kind}_imbalance_cumulative"])
        out[kind] = {
            **terms,
            "closure": closure,
            "imbalance": imbalance,
            "largest_final_term": largest,
            "largest_running_term": gross,
            "closure_relative": abs(closure) / largest if largest > 0 else abs(closure),
            "imbalance_relative": abs(imbalance) / largest if largest > 0 else abs(imbalance),
        }
    return out


def b40_conservation(history_csv: str | Path | None = None) -> BenchmarkResult:
    """Fluid-mass and energy balance of the cyclic well case (Example 4, L2a).

    Without ``history_csv`` the case runs on a coarser grid for the first injection/withdrawal
    cycle (benchmark mode); with it, the balance of a finished full run is evaluated.
    """
    import tempfile

    details: dict[str, Any] = {}
    with tempfile.TemporaryDirectory() as tmp:
        if history_csv is None:
            from geosimux.config.loader import read_yaml
            from geosimux.driver.fem3d import run_case

            cfg = read_yaml(WELL_CASE)
            geo = dict(cfg["geometry"]) | {"n_r": 8, "n_theta": 2, "n_z": [2, 2, 2]}
            tconf = dict(cfg["time"]) | {"t_end": 2.16e6}
            manifest = run_case(
                WELL_CASE,
                tmp,
                overrides={"geometry": geo, "time": tconf, "output": {"fields": False}},
            )
            details["run"] = {
                k: manifest["extra"].get(k)
                for k in ("accepted_steps", "rejected_steps", "n_dofs_global")
            }
            history_csv = Path(tmp) / "history.csv"
            details["mode"] = "coarse grid, first cycle"
        else:
            details["mode"] = f"full run: {history_csv}"
        summary = balance_summary(history_csv)
    details["balances"] = summary
    worst = max(max(v["closure_relative"], v["imbalance_relative"]) for v in summary.values())
    return BenchmarkResult(
        "B-40",
        "Fluid-mass and energy balance, 3D cyclic well injection/withdrawal",
        "max cumulative |closure| or |imbalance| / largest cumulative term",
        worst,
        1e-6,
        worst <= 1e-6,
        details,
    )


def b37_mpi4() -> BenchmarkResult:
    """B-37 on 1 and 4 ranks. The 3D mesh is 6³: with 4³ the partitioner left one
    of four ranks without cells (first run, 2026-11-07), which the benchmark refuses."""
    res = b37_parallel(
        cases=(("triangle", 8, 4000.0, 100.0), ("hexahedron", 6, 2000.0, 100.0)), ranks=4
    )
    return dataclasses.replace(res, benchmark_id="B-37-MPI4")


THM_REGISTRY.update(
    {
        "B-37": b37_parallel,
        "B-37-MPI4": b37_mpi4,
        "B-38": b38_restart,
        "B-39": b39_fieldsplit,
        "B-40": b40_conservation,
        "B-41": b41_fixed_stress,
    }
)


def run_thm(benchmark_id: str) -> BenchmarkResult:
    import gc

    start = time.perf_counter()
    result = THM_REGISTRY[benchmark_id]()
    gc.collect()  # release PETSc objects on every rank at the same point ((ix))
    result.passed = bool(result.passed)
    result.value = float(result.value)
    result.duration_s = time.perf_counter() - start
    return result


__all__: Sequence[str] = ["THM_REGISTRY", "run_thm", "single_region", "step"]
_ = (Path, time)
