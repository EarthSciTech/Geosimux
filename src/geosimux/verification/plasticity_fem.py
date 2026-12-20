"""FEM benchmark F-P1: thick-walled cylinder, plane strain, von Mises EP.

A quarter annulus a ≤ r ≤ b, one element thick, rollers on the symmetry planes and on both z
faces (plane strain), internal pressure ramped towards Hill's limit pressure
p_L = 2k ln(b/a). Reference: Hill (1950), elastic–perfectly plastic with shear yield k:

    p(ρ) = k [1 − ρ²/b² + 2 ln(ρ/a)],    σ_r(r) = −p + 2k ln(r/a)  (a ≤ r ≤ ρ).

Criteria (fixed before the run): (a) every load step converges up to 0.97 p_L;
(b) at 0.9 p_L the outermost plastic quadrature point lies within one radial element of ρ;
(c) σ_r in the plastic zone matches −p + 2k ln(r/a) to 2 % of p.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np

from geosimux.verification.result import BenchmarkResult

ROOT = Path(__file__).resolve().parents[3]
MATERIAL = ROOT / "configs" / "materials" / "synthetic_vonmises_EP.yaml"
A_IN, B_OUT, K_YIELD = 1.0, 2.0, 10.0e6


def hill_pressure(rho: float, a: float = A_IN, b: float = B_OUT, k: float = K_YIELD) -> float:
    return k * (1.0 - rho**2 / b**2 + 2.0 * math.log(rho / a))


def hill_radius(p: float, a: float = A_IN, b: float = B_OUT, k: float = K_YIELD) -> float:
    lo, hi = a, b
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if hill_pressure(mid, a, b, k) < p:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def _config(n_r: int, n_theta: int, p_max: float) -> dict[str, Any]:
    return {
        "name": "fp1_thick_cylinder",
        "geometry": {
            "type": "well_sector",
            "r_well": A_IN,
            "r_outer": B_OUT,
            "layer_tops": [0.1],
            "n_r": n_r,
            "n_theta": n_theta,
            "n_z": [1],
        },
        "layers": [{"name": "rock", "material": str(MATERIAL)}],
        "settings": {"fields": ["M"], "max_newton": 25},
        "initial": {"stress": {"type": "uniform", "tensor": [[0.0] * 3 for _ in range(3)]}},
        "boundaries": {
            "x0": {"plane": [0, 0.0]},
            "y0": {"plane": [1, 0.0]},
            "bottom": {"plane": [2, 0.0]},
            "top": {"plane": [2, 0.1]},
            "inner": {"cylinder": A_IN},
        },
        "conditions": [
            {"boundary": "x0", "type": "roller", "component": "x"},
            {"boundary": "y0", "type": "roller", "component": "y"},
            {"boundary": "bottom", "type": "roller", "component": "z"},
            {"boundary": "top", "type": "roller", "component": "z"},
            {
                "boundary": "inner",
                "type": "normal_load",
                "value": {"type": "piecewise", "times": [0.0, 1.0], "values": [0.0, p_max]},
            },
        ],
        "time": {"t_end": 1.0},
    }


def _points_and_fields(prob: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Quadrature-point coordinates, committed ᾱ and last-update stress (one region)."""
    import ufl
    from dolfinx import fem

    bridge = prob.bridge
    rd = bridge.regions[0]
    expr = fem.Expression(ufl.SpatialCoordinate(bridge.msh), bridge.points)
    x = np.asarray(expr.eval(bridge.msh, rd.cells)).reshape(-1, 3)
    # copies: the committed view and the result arrays change at later steps
    alpha = np.array(rd.store.committed_view()["alpha_p"], copy=True)
    stress = np.array(bridge.last_results[rd.region.name].stress, copy=True)
    return x, alpha, stress


def f_p1(n_r: int = 24, n_theta: int = 8) -> BenchmarkResult:
    from geosimux.driver.fem3d import build_problem

    p_lim = 2.0 * K_YIELD * math.log(B_OUT / A_IN)
    p_max = p_lim  # the waveform reaches p_L at t = 1; steps stop at 0.97
    prob, _init, _t = build_problem(_config(n_r, n_theta, p_max), ROOT)
    levels = [*np.linspace(0.0, 0.9, 10)[1:], 0.93, 0.95, 0.96, 0.97]
    outcome = prob.try_step(0.0, 0.0)
    if not outcome.converged:
        raise RuntimeError("F-P1: initial step failed")
    prob.commit(0.0)
    t_prev, converged, newton, at90 = 0.0, [], [], None
    for lev in levels:
        out = prob.try_step(t_prev, float(lev))
        converged.append(bool(out.converged))
        if not out.converged:
            break
        newton.append(int(out.metrics.newton_iterations))
        prob.commit(float(lev))
        t_prev = float(lev)
        if math.isclose(lev, 0.9):
            at90 = _points_and_fields(prob)
    ok_a = all(converged) and len(converged) == len(levels)
    details: dict[str, Any] = {
        "p_limit_Pa": p_lim,
        "levels_p_over_pL": levels,
        "converged": converged,
        "newton_iterations": newton,
        "n_r": n_r,
        "n_theta": n_theta,
    }
    ok_b = ok_c = False
    if at90 is not None:
        x, alpha, stress = at90
        r = np.hypot(x[:, 0], x[:, 1])
        p90 = 0.9 * p_lim
        rho = hill_radius(p90)
        plastic = alpha > 0.0
        rho_fem = float(np.max(r[plastic])) if np.any(plastic) else A_IN
        dr = rho * math.log(B_OUT / A_IN) / n_r  # radial element size at ρ (log spacing)
        ok_b = abs(rho_fem - rho) <= dr
        er = np.stack([x[:, 0] / r, x[:, 1] / r, np.zeros_like(r)], axis=1)
        sig_r = np.einsum("ni,nij,nj->n", er, stress, er)
        inside = r < rho - dr
        ref = -p90 + 2.0 * K_YIELD * np.log(r[inside] / A_IN)
        err_c = float(np.max(np.abs(sig_r[inside] - ref)) / p90) if np.any(inside) else math.inf
        ok_c = err_c <= 0.02
        details.update(
            {
                "rho_hill_m": rho,
                "rho_fem_m": rho_fem,
                "radial_element_m": dr,
                "sigma_r_max_error_over_p": err_c,
                "plastic_points": int(np.count_nonzero(plastic)),
            }
        )
    ok = bool(ok_a and ok_b and ok_c)
    details.update({"criterion_a": ok_a, "criterion_b": ok_b, "criterion_c": ok_c})
    return BenchmarkResult(
        "F-P1",
        "Thick-walled cylinder, plane strain, von Mises EP vs Hill (1950)",
        "criteria (a) convergence to 0.97 p_L, (b) plastic radius, (c) σ_r in the plastic zone",
        details.get("sigma_r_max_error_over_p", math.inf),
        0.02,
        ok,
        details,
    )
