"""Heater power schedule: discrete energy closure (HT-1).

Axisymmetric conduction with thermo-elastic mechanics (fields M and T; M is mandatory) in
r_h ≤ r ≤ R, 0 ≤ z ≤ L, all outer boundaries adiabatic, the wall heated by
``heater_wall_flux``. Backward Euler with the natural flux is conservative: the stored energy
accumulated step by step, 2π Σ_n ∫ (ρc)_{n+1}(T_{n+1} − T_n) r dA (the problem's energy budget;
(ρc) depends on porosity, so it does not telescope), equals Σ P(t_{n+1}) Δt to the solver
tolerance. The difference to the exact ∫P dt (time discretisation) is reported.
"""

from __future__ import annotations

import itertools
import math
from typing import Any

import numpy as np

from geosimux.verification.fem_common import _assemble_scalar
from geosimux.verification.thm_benchmarks import _material, single_region, step

DAY = 86400.0


def ht1_energy_closure(n_steps_per_day: int = 4) -> dict[str, Any]:
    from dolfinx import mesh as dmesh
    from mpi4py import MPI

    from geosimux.coupling.thm_problem import THMProblem, THMSettings
    from geosimux.geometry.structured import boundary_facets
    from geosimux.loading.heaters import heater_wall_flux
    from geosimux.loading.waveforms import PiecewiseLinear

    r_h, r_out, length = 0.15, 5.0, 2.0
    msh = dmesh.create_rectangle(
        MPI.COMM_SELF, [[r_h, 0.0], [r_out, length]], [40, 8], dmesh.CellType.quadrilateral
    )
    region = single_region(msh, _material())
    t0 = region.properties.t_ref
    prob = THMProblem(msh, [region], THMSettings("axisymmetric", fields=("M", "T")))
    prob.boundary("wall", boundary_facets(msh, lambda x: np.abs(x[0] - r_h) < 1e-12))
    prob.boundary("bottom", boundary_facets(msh, lambda x: np.abs(x[1]) < 1e-12))
    prob.add_dirichlet("M", "bottom", 0.0, component=1)
    power = PiecewiseLinear(
        (0.0, 1 * DAY, 10 * DAY, 10.5 * DAY, 20 * DAY), (0.0, 1000.0, 1000.0, 0.0, 0.0)
    )
    prob.add_heat_flux("wall", heater_wall_flux(power, r_h, length))
    prob.set_initial_state(temperature=t0)
    knots = [0.0, 1 * DAY, 10 * DAY, 10.5 * DAY, 20 * DAY]
    times: list[float] = []
    for a, b in itertools.pairwise(knots):
        n = max(1, round((b - a) / DAY * n_steps_per_day))
        times.extend(np.linspace(a, b, n + 1)[1:].tolist())
    t = 0.0
    delivered = 0.0
    for t_new in times:
        step(prob, t, t_new, "HT-1")
        delivered += power.value(t_new) * (t_new - t)
        t = t_new
    stored = 2.0 * math.pi * prob.cumulative["energy"]["storage"]
    rc = prob.coeff.heat_capacity(prob.porosity())
    stored_end_state = (
        2.0 * math.pi * _assemble_scalar(rc * (prob.T_ - t0) * prob.kin.weight * prob.dx)
    )
    exact = 1000.0 * (0.5 * DAY + 9 * DAY + 0.25 * DAY)
    rel = abs(stored - delivered) / delivered
    return {
        "stored_J": stored,
        "stored_with_end_heat_capacity_J": stored_end_state,
        "delivered_discrete_J": delivered,
        "delivered_exact_J": exact,
        "closure_rel": rel,
        "time_discretisation_rel": abs(delivered - exact) / exact,
        "T_wall_max_K": float(np.max(prob.field_values("T"))),
        "passed": bool(rel <= 1e-8),
    }
