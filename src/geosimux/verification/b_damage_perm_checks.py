"""Application B: damage permeability in the two-phase model.

- **B3-1:** steady single-phase flow through a three-layer column whose middle layer carries the
  constant permeability factor f = 1e3 (a test level): the outflow equals the series value with
  f = 1 in the first step and with f after the lag step (≤ 1e-10).
- **B3-2:** the same column with f_n = 1 + (f − 1) e^{−t_n/τ}: the outflow of every step equals
  the series value with the factor of the previous commit (≤ 1e-10).
- **B3-3:** two-phase compositional injection below a Mohr–Coulomb caprock whose plastic
  variable drives k = k₀ exp(g κ) (`PermeabilityEvolution`): per-step closure of both
  components ≤ 1e-10 relative to their mass, with the factor exceeding 1.01 somewhere.

Test doubles and parameters are synthetic (no rock is described).
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from geosimux.constitutive.thermoelastic import ThermoElastic
from geosimux.multiphase.saturation import BrooksCorey
from geosimux.verification.fault_benchmarks import (
    _boundary_flux,
    _dissolution,
    _facet_tags,
    _fluids,
    _rect,
)

TAU0 = 5.8e6
"""Initial caprock shear stress of B3-3 [Pa]: below the Mohr–Coulomb bound at σ' = −10 MPa
(6.73 MPa), reached when the effective mean stress falls by about 1.9 MPa (set-up
correction before recording, from 6.6 MPa, which was past the bound after the first step)."""
COL = {"L": 3.0, "h": 0.1, "n": 30, "k": 1e-15, "p1": 1.1e7, "p2": 1.0e7, "f": 1e3}


class FactorElastic(ThermoElastic):
    """Test double: L0 with a prescribed permeability factor. ``factor`` is a number or a
    function of ``self.clock`` (the end time of the step, set by the driver before each step)."""

    provides_permeability_factor = True

    def __init__(self, elastic: Any, factor: Any) -> None:
        super().__init__(elastic)
        self.factor = factor
        self.clock = 0.0

    def update(self, inputs: Any, state_n: Any) -> Any:
        res = super().update(inputs, state_n)
        f = self.factor(self.clock) if callable(self.factor) else self.factor
        res.permeability_factor = np.full(inputs.n_points, float(f))
        return res


def series_flux(f: float) -> float:
    """Outflow [kg/s per unit depth] of the three-layer column with factor f in the middle."""
    c = COL
    third = c["L"] / 3.0
    mu, rho = 1e-3, 1000.0
    return rho / mu * (c["p1"] - c["p2"]) * c["h"] / (third / c["k"] * (2.0 + 1.0 / f))


def column(factor: Any) -> tuple[Any, FactorElastic]:
    from dolfinx import mesh

    from geosimux.coupling.flow_models.compositional_fv import (
        DisplacementBC,
        FVRegion,
        Poromechanics,
        PoroRegion,
        StateBoundary,
        TwoPhaseFV,
    )
    from geosimux.verification.creep_benchmarks import elastic_model

    c = COL
    L, n = c["L"], int(c["n"])
    msh = _rect([0.0, 0.0], [L, c["h"]], [n, 1])
    tdim = 2
    cells = np.arange(msh.topology.index_map(tdim).size_local, dtype=np.int32)
    mid = mesh.compute_midpoints(msh, tdim, cells)
    tag = np.where(mid[:, 0] < L / 3.0, 1, np.where(mid[:, 0] < 2.0 * L / 3.0, 2, 3))
    ct = mesh.meshtags(msh, tdim, cells, tag.astype(np.int32))
    ft = _facet_tags(msh, {
        1: lambda x: np.isclose(x[0], 0.0),
        2: lambda x: np.isclose(x[0], L),
        3: lambda x: np.isclose(x[1], 0.0) | np.isclose(x[1], c["h"]),
    })  # fmt: skip
    law = BrooksCorey(1e4, 2.0, 0.1, 0.0)
    liq, gas = _fluids(True)
    k_b, g_b = 5e9, 3e9
    el = elastic_model(k_b, g_b)
    mid_model = FactorElastic(el.elastic, factor)
    regs = [FVRegion((c["k"], c["k"]), 0.2, law, tag=t) for t in (1, 2, 3)]
    poro = Poromechanics(
        [PoroRegion(k_b, g_b, 0.8, 1e10, model=m) for m in (elastic_model(k_b, g_b), mid_model,
                                                            elastic_model(k_b, g_b))],
        [DisplacementBC(t, i) for t in (1, 2, 3) for i in (0, 1)],
        initial_effective_stress=-10e6 * np.eye(3),
    )  # fmt: skip
    fv = TwoPhaseFV(
        msh, regs, liq, gas, cell_tags=ct, facet_tags=ft,
        boundaries=[StateBoundary(1, c["p1"], 0.0, phases=("l",)),
                    StateBoundary(2, c["p2"], 0.0, phases=("l",))],
        dissolution=_dissolution(1e-3), mechanics=poro,
    )  # fmt: skip
    fv.set_initial(c["p2"], 0.0, 0.0)
    return fv, mid_model


def _outflow(fv: Any) -> float:
    return _boundary_flux(fv, "b", lambda x: np.isclose(x[0], COL["L"]))


def _step(fv: Any, model: FactorElastic, dt: float) -> float:
    model.clock = fv.t + dt
    snap = fv._snapshot()
    r = fv.solve(dt)
    if not r.converged:
        fv._restore(snap)
        raise RuntimeError(f"B3: {r.reason}")
    q = _outflow(fv)
    fv.accept(dt)
    return q


def b3_1(dt: float = 1e10) -> dict[str, Any]:
    fv, model = column(COL["f"])
    q1 = _step(fv, model, dt)
    q2 = _step(fv, model, dt)
    e1 = abs(q1 - series_flux(1.0)) / series_flux(1.0)
    e2 = abs(q2 - series_flux(COL["f"])) / series_flux(COL["f"])
    return {
        "q_step1": q1, "q_step2": q2, "err_step1": e1, "err_step2": e2,
        "factor_in_use": float(np.max(fv.permeability_factor)),
        "criterion": "B3-1: ≤ 1e-10 (f = 1 in step 1, f in step 2)",
        "passed": bool(max(e1, e2) <= 1e-10),
    }  # fmt: skip


def b3_2(dt: float = 1e10, tau: float = 3e10, n_steps: int = 6) -> dict[str, Any]:
    f = COL["f"]

    def fac(t: float) -> float:
        return 1.0 + (f - 1.0) * math.exp(-t / tau)

    fv, model = column(fac)
    errs = []
    f_prev = 1.0  # no committed factor before the first step
    for _ in range(n_steps):
        t_end = fv.t + dt
        q = _step(fv, model, dt)
        errs.append(abs(q - series_flux(f_prev)) / series_flux(f_prev))
        f_prev = fac(t_end)
    return {
        "errors": errs, "final_factor": f_prev,
        "criterion": "B3-2: every step ≤ 1e-10 against the previous commit's factor",
        "passed": bool(max(errs) <= 1e-10),
    }  # fmt: skip


def injection_case(g: float = 100.0, tau_seal: float | None = None, n: int = 4) -> Any:
    """Two-phase compositional injection below a Mohr–Coulomb caprock (synthetic material
    ``synthetic_caprock_MC``) near failure, wrapped with k = k₀ exp(g κ)."""
    from dolfinx import mesh

    from geosimux.config.loader import load_material
    from geosimux.constitutive.permeability_evolution import (
        PermeabilityEvolution,
        PermeabilityEvolutionParameters,
    )
    from geosimux.constitutive.registry import build_model
    from geosimux.coupling.flow_models.compositional_fv import (
        ComponentFluxBoundary,
        DisplacementBC,
        FVRegion,
        Poromechanics,
        PoroRegion,
        StateBoundary,
        TwoPhaseFV,
    )
    from geosimux.verification.creep_benchmarks import elastic_model
    from geosimux.verification.thm_benchmarks import REPO_ROOT

    msh = _rect([0.0, 0.0], [1.0, 2.0], [n, 4 * n], ghost_vertex=True)
    tdim = 2
    cells = np.arange(msh.topology.index_map(tdim).size_local, dtype=np.int32)
    mid = mesh.compute_midpoints(msh, tdim, cells)
    ct = mesh.meshtags(msh, tdim, cells, np.where(mid[:, 1] < 1.0, 1, 2).astype(np.int32))
    ft = _facet_tags(msh, {
        1: lambda x: np.isclose(x[1], 0.0),
        2: lambda x: np.isclose(x[1], 2.0),
        3: lambda x: np.isclose(x[0], 0.0),
    })  # fmt: skip
    mat = load_material(REPO_ROOT / "configs" / "materials" / "synthetic_caprock_MC.yaml")
    base = build_model(mat)
    cap = PermeabilityEvolution(base, PermeabilityEvolutionParameters(g, tau_seal))
    el = base.elastic  # type: ignore[attr-defined]
    kb, gb = float(el.bulk_modulus), float(el.shear_modulus)
    liq, gas = _fluids(False)
    law = BrooksCorey(5e3, 2.0, 0.1, 0.05)
    regs = [
        FVRegion((1e-14, 1e-14), 0.2, law, tag=1),
        FVRegion((1e-16, 1e-16), 0.15, BrooksCorey(5e4, 2.0, 0.2, 0.05), tag=2),
    ]

    def sig0(x3: np.ndarray) -> np.ndarray:
        s = np.zeros((x3.shape[0], 3, 3))
        s[:, 0, 0] = s[:, 1, 1] = s[:, 2, 2] = -10e6
        s[:, 0, 1] = s[:, 1, 0] = np.where(x3[:, 1] > 1.0, TAU0, 0.0)
        return s

    poro = Poromechanics(
        [PoroRegion(8e9, 6e9, 0.8, 2e10, model=elastic_model(8e9, 6e9)),
         PoroRegion(kb, gb, 0.8, 2e10, model=cap)],
        [DisplacementBC(1, 0), DisplacementBC(1, 1), DisplacementBC(3, 0)],
        initial_effective_stress=sig0,
    )  # fmt: skip
    fv = TwoPhaseFV(
        msh, regs, liq, gas, cell_tags=ct, facet_tags=ft,
        boundaries=[ComponentFluxBoundary(1, "c", 2e-4),
                    StateBoundary(2, 1.0e7, 0.0, phases=("l",))],
        dissolution=_dissolution(diffusivity=1e-9), mechanics=poro,
    )  # fmt: skip
    fv.set_initial(1.0e7, 0.0, 0.0)
    return fv


def b3_3(
    t_end: float = 2e5, dt0: float = 100.0, dt_max: float = 2e4, g: float = 100.0
) -> dict[str, Any]:
    fv = injection_case(g=g)
    worst = {"b": 0.0, "c": 0.0}
    rebuilt = 0
    h = dt0
    n = 0
    f_max = 1.0
    # the accumulation of step n + 1 is measured against the masses of step n *before* its
    # commit (the values the commit stores); masses() right after a commit with an inelastic
    # level counts the step's inelastic volume change twice until the next update
    m0 = fv.masses()
    while fv.t < t_end * (1 - 1e-12):
        dt = min(h, t_end - fv.t)
        snap = fv._snapshot()
        r = fv.solve(dt)
        if not r.converged:
            fv._restore(snap)
            h = dt / 2.0
            if h < 1e-6 * dt0:
                raise RuntimeError(f"B3-3: time step below {1e-6 * dt0:g}: {r.reason}")
            continue
        net_out = fv.boundary_outflow()  # transmissive and prescribed (injection) fluxes
        m1 = fv.masses()
        for k in worst:
            dm = m1[k] - m0[k]
            worst[k] = max(worst[k], abs(dm + dt * net_out[k]) / max(abs(m1[k]), 1e-300))
        m0 = m1
        f_before = fv.permeability_factor.copy()
        fv.accept(dt)
        rebuilt += int(not np.array_equal(f_before, fv.permeability_factor))
        f_max = max(f_max, float(np.max(fv.permeability_factor)))
        n += 1
        h = min(dt_max, dt * 1.5)
    return {
        "closure_rel_mass": worst, "steps": n, "operator_rebuilds": rebuilt,
        "factor_max": f_max, "max_sg": float(np.max(fv.cell_values()["s_g"])),
        "criterion": "B3-3: ≤ 1e-10 relative to the mass; factor > 1.01 (else void)",
        "void": bool(f_max <= 1.01),
        "passed": bool(max(worst.values()) <= 1e-10 and f_max > 1.01),
    }  # fmt: skip


__all__ = ["COL", "FactorElastic", "b3_1", "b3_2", "b3_3", "column", "injection_case",
           "series_flux"]  # fmt: skip
