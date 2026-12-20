"""Excavation by release of the wall traction from an initial stress.

EX-1: plane strain, quarter annulus a ≤ r ≤ b, initial total stress −σ₀ I, the outer arc
loaded by σ₀ throughout, the hole wall by σ₀(1 − λ(t)) with λ the deconfinement ratio
(convergence–confinement). The increment from the initial state is Lamé's thick cylinder
with an internal pressure change −λσ₀, so

    u_r(r) = lame_radial_displacement(r, −λσ₀, a, b, G, ν).

Material: the synthetic poro-thermo-elastic verification material, mechanics only.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from geosimux.verification import analytical as an
from geosimux.verification.thm_benchmarks import _material, single_region, step

SIGMA0 = 10e6


def ex1_release(n_r: int = 16, n_t: int = 16, a: float = 1.0, b: float = 10.0) -> dict[str, Any]:
    from mpi4py import MPI

    from geosimux.coupling.thm_problem import THMProblem, THMSettings
    from geosimux.geometry.structured import boundary_facets, quarter_annulus
    from geosimux.loading.waveforms import PiecewiseLinear

    mat = _material()
    msh = quarter_annulus(MPI.COMM_SELF, a, b, n_r, n_t)
    region = single_region(msh, mat)
    k, g = region.properties.bulk_modulus, region.properties.shear_modulus
    nu = (3.0 * k - 2.0 * g) / (2.0 * (3.0 * k + g))
    prob = THMProblem(msh, [region], THMSettings("plane_strain", fields=("M",)))
    tol = 1e-9

    def radius(x: np.ndarray) -> np.ndarray:
        return np.asarray(np.hypot(x[0], x[1]))

    prob.boundary("inner", boundary_facets(msh, lambda x: np.abs(radius(x) - a) < tol))
    prob.boundary("outer", boundary_facets(msh, lambda x: np.abs(radius(x) - b) < tol))
    prob.boundary("x_axis", boundary_facets(msh, lambda x: np.abs(x[1]) < tol))
    prob.boundary("y_axis", boundary_facets(msh, lambda x: np.abs(x[0]) < tol))
    prob.add_dirichlet("M", "x_axis", 0.0, component=1)
    prob.add_dirichlet("M", "y_axis", 0.0, component=0)
    prob.add_normal_load("outer", SIGMA0)
    prob.add_normal_load("inner", PiecewiseLinear((1.0, 3.0), (SIGMA0, 0.0)))
    prob.set_initial_state(stress=-SIGMA0 * np.eye(3))

    u_space = prob.collapsed("M").function_space
    x_dofs = u_space.tabulate_dof_coordinates()
    wall = np.flatnonzero(np.abs(radius(x_dofs.T) - a) < tol)

    def wall_ur() -> float:
        u = prob.collapsed("M").x.array.reshape(-1, 2)
        xy = x_dofs[wall, :2]
        ur = np.sum(u[wall] * xy, axis=1) / np.hypot(xy[:, 0], xy[:, 1])
        return float(np.mean(ur))

    out: dict[str, Any] = {"nu": nu}
    t = 0.0
    for t_new, lam in ((1.0, 0.0), (2.0, 0.5), (3.0, 1.0)):
        step(prob, t, t_new, f"EX-1 λ={lam}")
        t = t_new
        ur = wall_ur()
        if lam == 0.0:
            out["u_max_at_lambda0_m"] = float(np.max(np.abs(prob.field_values("M"))))
            continue
        ref = float(an.lame_radial_displacement(a, -lam * SIGMA0, a, b, g, nu))
        out[f"lambda_{lam}"] = {
            "ur_wall_m": ur,
            "ur_ref_m": ref,
            "rel_error": abs(ur - ref) / abs(ref),
        }
    out["infinite_medium_ur_m"] = SIGMA0 * a / (2.0 * g)
    out["passed"] = bool(
        out["u_max_at_lambda0_m"] <= 1e-12 * a
        and all(out[f"lambda_{x}"]["rel_error"] <= 1e-3 for x in (0.5, 1.0))
        and math.isfinite(out["lambda_1.0"]["ur_wall_m"])
    )
    return out
