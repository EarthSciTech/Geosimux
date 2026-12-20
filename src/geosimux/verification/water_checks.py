"""Checks of the log-density fluid storage.

* :func:`undrained_heating`: a closed plane-strain block, traction-free in plane, heated
  uniformly; the end pore pressure against the algebraic reference (WD-2).
* :func:`linear_model_regression`: a drained heating problem solved twice, with the constant
  coefficients and with :class:`~geosimux.fluids.water.LinearWaterDensity` of the same K_f and
  β_f; the fields must agree to round-off (WD-1).

Material: the synthetic poro-thermo-elastic verification material (not a real rock).
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.optimize import brentq

from geosimux.verification.thm_benchmarks import _material, single_region, step

T0 = 293.15
P0 = 5e6


def undrained_reference(
    model: Any, props: Any, t_end: float, p0: float = P0, t0: float = T0
) -> float:
    """End pressure of the undrained, in-plane traction-free plane-strain block.

    With σ_xx = σ_yy = 0, ε_zz = 0: ε_v = 2(Kβ_sΔT + αΔp)/(2λ + 2G), λ = K − 2G/3, and the
    closed mass balance
    φ₀[ln ρ(p, T) − ln ρ(p₀, T₀)] + (α − φ₀)/K_s Δp − (α − φ₀)β_s ΔT + α ε_v = 0.
    """
    k, g = props.bulk_modulus, props.shear_modulus
    lam = k - 2.0 * g / 3.0
    a, phi, bs = props.alpha, props.phi0, props.beta_s
    cpp, cpt = props.porosity_pressure_coefficient, props.porosity_temperature_coefficient
    d_t = t_end - t0

    def f(p: float) -> float:
        dp = p - p0
        ev = 2.0 * (k * bs * d_t + a * dp) / (2.0 * lam + 2.0 * g)
        return float(
            phi * (model.log_density(p, t_end) - model.log_density(p0, t0))
            + cpp * dp
            - cpt * d_t
            + a * ev
        )

    return float(brentq(f, p0 - 1e8, p0 + 2e8, xtol=1e-6, rtol=1e-14))


def _block(model: Any, *, drained: bool) -> Any:
    from mpi4py import MPI

    from geosimux.coupling.thm_problem import THMProblem, THMSettings
    from geosimux.geometry.structured import boundary_facets, rectangle

    mat = _material()
    msh = rectangle(MPI.COMM_SELF, 1.0, 1.0, 2, 2)
    region = single_region(msh, mat)
    settings = THMSettings("plane_strain", fluid_density=model)
    prob = THMProblem(msh, [region], settings)
    prob.boundary("left", boundary_facets(msh, lambda x: np.abs(x[0]) < 1e-12))
    prob.boundary("bottom", boundary_facets(msh, lambda x: np.abs(x[1]) < 1e-12))
    prob.add_dirichlet("M", "left", 0.0, component=0)
    prob.add_dirichlet("M", "bottom", 0.0, component=1)
    if drained:
        prob.add_dirichlet("H", "left", P0)
    return prob, region


def undrained_heating(model: Any, n_steps: int, t_end: float = 373.15) -> dict[str, float]:
    """WD-2: heat the closed block from T₀ to ``t_end`` in ``n_steps`` equal steps."""
    from geosimux.loading.waveforms import PiecewiseLinear

    prob, region = _block(model, drained=False)
    total = 1e5
    prob.add_point_dirichlet(
        "T",
        lambda x: np.full(x.shape[1], True),
        PiecewiseLinear((0.0, total), (T0, t_end)),
    )
    prob.set_initial_state(stress=np.zeros((3, 3)), pressure=P0, temperature=T0)
    t = 0.0
    for k in range(n_steps):
        t_new = total * (k + 1) / n_steps
        step(prob, t, t_new, "WD-2")
        t = t_new
    p = prob.field_values("H")
    ref = undrained_reference(model, region.properties, t_end)
    return {
        "p_min": float(np.min(p)),
        "p_max": float(np.max(p)),
        "p_ref": ref,
        "rel_error": float(np.max(np.abs(p - ref)) / abs(ref - P0)),
    }


def linear_model_regression(n_steps: int = 5) -> dict[str, float]:
    """WD-1: constant coefficients against LinearWaterDensity (same K_f, β_f)."""
    from geosimux.fluids.water import LinearWaterDensity
    from geosimux.loading.waveforms import PiecewiseLinear

    out: dict[str, np.ndarray] = {}
    for label in ("constant", "log"):
        mat_props = single_region(_rect(), _material()).properties
        model = (
            None
            if label == "constant"
            else LinearWaterDensity(
                rho0=mat_props.rho_f0, bulk_modulus=mat_props.K_f, beta=mat_props.beta_f
            )
        )
        prob, _ = _block(model, drained=True)
        prob.add_point_dirichlet(
            "T",
            lambda x: np.abs(x[0] - 1.0) < 1e-12,
            PiecewiseLinear((0.0, 1e6), (T0, 353.15)),
        )
        prob.set_initial_state(stress=np.zeros((3, 3)), pressure=P0, temperature=T0)
        t = 0.0
        for k in range(n_steps):
            t_new = 1e6 * (k + 1) / n_steps
            step(prob, t, t_new, "WD-1")
            t = t_new
        for f in ("M", "H", "T"):
            out[f"{label}_{f}"] = prob.field_values(f).copy()
    rel = {}
    for f in ("M", "H", "T"):
        a, b = out[f"constant_{f}"], out[f"log_{f}"]
        ref = P0 if f == "H" else (T0 if f == "T" else 1.0)
        scale = float(np.max(np.abs(a - (ref if f != "M" else 0.0))))
        rel[f] = float(np.max(np.abs(b - a))) / scale
    return rel


def _rect() -> Any:
    from mpi4py import MPI

    from geosimux.geometry.structured import rectangle

    return rectangle(MPI.COMM_SELF, 1.0, 1.0, 2, 2)


def steady_viscosity_column(model: Any, n: int = 64) -> dict[str, float]:
    """VW-2: steady 1D flow at uniform 423.15 K between 40 and 1 MPa with
    μ_w(p, T) from ``model``; the mid-column pressure against the exact steady profile
    ∫_p^{p₁} dp/μ = (x/L) ∫_{p₂}^{p₁} dp/μ (plane strain, displacements fixed)."""
    from mpi4py import MPI
    from scipy.integrate import quad

    from geosimux.coupling.thm_problem import THMProblem, THMSettings
    from geosimux.geometry.structured import boundary_facets, rectangle

    t1, p1, p2 = 423.15, 40e6, 1e6
    msh = rectangle(MPI.COMM_SELF, 1.0, 1.0 / n, n, 1)
    # constant permeability: the material's Kozeny–Carman k(φ(p)) would add its own p-dependence
    region = single_region(msh, _material(), permeability_law="constant", k0=1e-15)
    prob = THMProblem(msh, [region], THMSettings("plane_strain", fluid_viscosity=model))
    prob.boundary("left", boundary_facets(msh, lambda x: np.abs(x[0]) < 1e-12))
    prob.boundary("right", boundary_facets(msh, lambda x: np.abs(x[0] - 1.0) < 1e-12))
    for comp in (0, 1):
        prob.add_point_dirichlet("M", lambda x: np.full(x.shape[1], True), 0.0, component=comp)
    prob.add_point_dirichlet("T", lambda x: np.full(x.shape[1], True), t1)
    prob.add_dirichlet("H", "left", p1)
    prob.add_dirichlet("H", "right", p2)
    prob.set_initial_state(stress=np.zeros((3, 3)), pressure=p2, temperature=t1)
    t = 0.0
    for k in range(6):
        t_new = 10.0 ** (6 + 2 * k)
        step(prob, t, t_new, "VW-2")
        t = t_new
    ph = prob.collapsed("H")
    x = ph.function_space.tabulate_dof_coordinates()[:, 0]
    p = np.asarray(ph.x.array)
    j = int(np.argmin(np.abs(x - 0.5)))

    def inv_mu(q: float) -> float:
        return float(1.0 / model.viscosity(q, t1))

    total = quad(inv_mu, p2, p1, epsabs=0.0, epsrel=1e-13)[0]
    target = x[j] * total  # ∫_p^{p₁} dp/μ = (x/L) total, x from the left (p = p₁)
    p_ref = float(
        brentq(lambda q: quad(inv_mu, q, p1, epsabs=0.0, epsrel=1e-13)[0] - target, p2, p1)
    )
    p_lin = p1 + (p2 - p1) * x[j]
    return {
        "x": float(x[j]),
        "p_num": float(p[j]),
        "p_ref": p_ref,
        "p_constant_mu": p_lin,
        "rel_error": abs(float(p[j]) - p_ref) / (p1 - p2),
        "model_effect": abs(p_ref - p_lin) / (p1 - p2),
    }
