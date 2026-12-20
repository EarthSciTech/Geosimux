"""Check PE-2 of the EDZ permeability evolution: the FEM flux with k₀ e^{gκ}.

A plane-strain column is strained homogeneously into plastic flow (level EP, drained, uniform
pore pressure), then held while a small pressure drop drives steady flow (elastic unloading:
the effective stress becomes more compressive). The Darcy flux uses the lagged permeability
factor of the committed state; the steady mean flux must equal −k₀ e^{gκ} Δp/(μ L).
"""

from __future__ import annotations

from typing import Any

import numpy as np

from geosimux.verification.fem_common import REPO_ROOT
from geosimux.verification.thm_benchmarks import step

EP_MATERIAL = REPO_ROOT / "configs" / "materials" / "synthetic_caprock_EP.yaml"
DAY = 86400.0


def _real(v: Any) -> float:
    """Real part of an assembled scalar (typed for both real and complex PETSc stubs)."""
    return float(np.real(np.asarray(v, dtype=complex)))


def pe2_column(g: float = 300.0, n: int = 8) -> dict[str, float]:
    import ufl
    from dolfinx import fem
    from mpi4py import MPI

    from geosimux.config.loader import load_material
    from geosimux.constitutive.permeability_evolution import (
        PermeabilityEvolution,
        PermeabilityEvolutionParameters,
    )
    from geosimux.constitutive.registry import build_model
    from geosimux.coupling.materials import Region, all_local_cells, properties_from_material
    from geosimux.coupling.thm_problem import THMProblem, THMSettings
    from geosimux.geometry.structured import boundary_facets, rectangle
    from geosimux.loading.waveforms import PiecewiseLinear

    mat = load_material(EP_MATERIAL)
    model = PermeabilityEvolution(build_model(mat), PermeabilityEvolutionParameters(g))
    k0 = 1e-14  # drained on the time scale of the loading steps: homogeneous plastic state
    props = properties_from_material(mat, permeability_law="constant", k0=k0)
    length, p0, dp = 1.0, 10e6, 1e3
    msh = rectangle(MPI.COMM_SELF, length, length / n, n, 1)
    prob = THMProblem(
        msh, [Region("rock", all_local_cells(msh), model, props)], THMSettings("plane_strain")
    )
    tol = 1e-12
    for name, f in (
        ("left", lambda x: np.abs(x[0]) < tol),
        ("right", lambda x: np.abs(x[0] - length) < tol),
        ("bottom", lambda x: np.abs(x[1]) < tol),
        ("top", lambda x: np.abs(x[1] - length / n) < tol),
    ):
        prob.boundary(name, boundary_facets(msh, f))
    t1 = DAY
    prob.add_dirichlet("M", "left", 0.0, component=0)
    prob.add_dirichlet("M", "right", PiecewiseLinear((0.0, t1), (0.0, 6e-3 * length)), component=0)
    prob.add_dirichlet("M", "bottom", 0.0, component=1)
    prob.add_dirichlet(
        "M", "top", PiecewiseLinear((0.0, t1), (0.0, -1.2e-2 * length / n)), component=1
    )
    prob.add_dirichlet("H", "left", p0)
    prob.add_dirichlet("H", "right", PiecewiseLinear((0.0, t1, 2 * t1), (p0, p0, p0 - dp)))
    t_ref = props.t_ref
    prob.add_point_dirichlet("T", lambda x: np.full(x.shape[1], True), t_ref)
    prob.set_initial_state(stress=-20e6 * np.eye(3), pressure=p0, temperature=t_ref)
    t = 0.0
    for t_new in (0.25 * t1, 0.5 * t1, t1, 2 * t1, 1e3 * t1, 1e5 * t1, 1e7 * t1):
        step(prob, t, t_new, "PE-2")
        t = t_new
    rd = prob.bridge.regions[0]
    kappa = np.asarray(rd.store.committed_view()["kappa_k"])
    vd = prob.darcy_velocity()
    area = length * length / n
    flux = _real(fem.assemble_scalar(fem.form(vd[0] * ufl.dx))) / area
    mu = props.mu_f0
    # κ varies slightly along x (the pressure drop strains the column a little more); the
    # steady 1D flux is set by the harmonic mean of the factor over x
    kq = prob.bridge.q["kfac"]
    inv_mean = _real(fem.assemble_scalar(fem.form((1.0 / kq) * ufl.dx))) / area
    ref = k0 / inv_mean / mu * dp / length
    kappa_mean = float(np.mean(kappa))
    return {
        "kappa_mean": kappa_mean,
        "kappa_spread": float(np.ptp(kappa)),
        "flux": flux,
        "flux_ref": float(ref),
        "rel_error": abs(flux - ref) / abs(ref),
        "factor_vs_exp": float(np.max(np.abs(kq.x.array - np.exp(g * kappa)))),
        "factor_harmonic": 1.0 / inv_mean,
    }
