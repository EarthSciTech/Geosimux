"""permeability evolution with plastic damage and self-sealing (PE-1)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from geosimux.config.loader import load_material
from geosimux.constitutive.permeability_evolution import (
    PermeabilityEvolution,
    PermeabilityEvolutionParameters,
)
from geosimux.constitutive.registry import build_model
from geosimux.verification.nonlocal_benchmarks import _update

ROOT = Path(__file__).resolve().parents[2]
EP = ROOT / "configs" / "materials" / "synthetic_caprock_EP.yaml"
DAY = 86400.0


def _path(model: PermeabilityEvolution) -> tuple[list[float], list[float], list[float]]:
    """A plastic loading step, then three elastic steps at a fixed strain."""
    state = {k: v[0] for k, v in model.initial_state(1).items()}
    eps = np.diag([2e-3, 2e-3, -1.2e-2])
    alphas, kappas, factors = [], [], []
    for dt in (DAY, 10 * DAY, 10 * DAY, 30 * DAY):
        r = _update(model, eps, state, 323.15, 0.0, dt, None)
        state = {k: v[0] for k, v in r.state.items()}
        alphas.append(float(state["alpha_p"]))
        kappas.append(float(state["kappa_k"]))
        assert r.permeability_factor is not None
        factors.append(float(r.permeability_factor[0]))
    return alphas, kappas, factors


@pytest.mark.parametrize("tau", [None, 20 * DAY])
def test_pe1_factor_and_sealing(tau: float | None) -> None:
    base = build_model(load_material(EP))
    m = PermeabilityEvolution(base, PermeabilityEvolutionParameters(300.0, tau))
    alphas, kappas, factors = _path(m)
    assert alphas[0] > 0.0 and alphas[1] == alphas[0] == alphas[-1]  # plastic once, then elastic
    ref_k, k = [], 0.0
    prev = 0.0
    for a, dt in zip(alphas, (DAY, 10 * DAY, 10 * DAY, 30 * DAY), strict=True):
        k = (k + max(a - prev, 0.0)) / (1.0 if tau is None else 1.0 + dt / tau)
        prev = a
        ref_k.append(k)
    err_k = max(abs(x - y) for x, y in zip(kappas, ref_k, strict=True))
    err_f = max(
        abs(f - np.exp(300.0 * y)) / np.exp(300.0 * y) for f, y in zip(factors, ref_k, strict=True)
    )
    print(f"MEAS PE-1 tau={tau} alpha={alphas[0]:.4e} kappa={kappas} factor={factors}")
    assert err_k <= 1e-15 and err_f <= 1e-12
    if tau is None:
        assert factors[-1] == pytest.approx(np.exp(300.0 * alphas[0]), rel=1e-12)
    else:
        assert factors[-1] < factors[0]


def test_pe_mechanics_unchanged() -> None:
    base = build_model(load_material(EP))
    m = PermeabilityEvolution(base, PermeabilityEvolutionParameters(300.0, None))
    eps = np.diag([2e-3, 2e-3, -1.2e-2])
    s0 = {k: v[0] for k, v in base.initial_state(1).items()}
    a = _update(base, eps, s0, 323.15, 0.0, DAY, None)
    b = _update(m, eps, {**s0, "kappa_k": np.array(0.0)}, 323.15, 0.0, DAY, None)
    assert np.array_equal(a.stress, b.stress) and np.array_equal(a.tangent, b.tangent)


def test_pe_rejects_base_without_plastic_variable() -> None:
    from geosimux.constitutive.norton import NortonPerzyna
    from geosimux.constitutive.parameters import CreepParameters, ThermoElasticParameters

    base = NortonPerzyna(ThermoElasticParameters(5e9, 3e9), CreepParameters(1e-12, 3.0))
    with pytest.raises(ValueError, match="alpha_p"):
        PermeabilityEvolution(base, PermeabilityEvolutionParameters(300.0))
