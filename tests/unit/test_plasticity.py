"""Drucker–Prager levels EP and L1P: parameters, configuration and B-P1 … B-P7."""

import math
from pathlib import Path

import numpy as np
import pytest

from geosimux.config.loader import load_material
from geosimux.constitutive.base import ConstitutiveInputs
from geosimux.constitutive.parameters import ThermoElasticParameters
from geosimux.constitutive.plasticity import DruckerPragerParameters, ElastoPlastic
from geosimux.constitutive.registry import build_model
from geosimux.core.errors import LocalSolveFailure
from geosimux.verification.benchmarks import REGISTRY
from geosimux.verification.plasticity_benchmarks import PLASTICITY_REGISTRY

ROOT = Path(__file__).resolve().parents[2]
MATS = ROOT / "configs" / "materials"
ELASTIC = ThermoElasticParameters(5e9, 3e9, 0.0, 293.15)


def test_outer_cone_coefficients_at_30_degrees():
    d = DruckerPragerParameters.from_angles(30.0, 30.0, 1e6, "outer")
    assert d.eta == pytest.approx(6 * 0.5 / (math.sqrt(3) * 2.5))
    assert d.xi == pytest.approx(6 * math.cos(math.radians(30)) / (math.sqrt(3) * 2.5))
    assert d.eta_bar == pytest.approx(d.eta)  # associated


@pytest.mark.parametrize("match", ["outer", "inner", "plane_strain"])
def test_zero_friction_is_von_mises(match):
    d = DruckerPragerParameters.from_angles(0.0, 0.0, 1e6, match)  # type: ignore[arg-type]
    assert d.eta == 0.0 and d.eta_bar == 0.0 and d.xi > 0.0


def test_inadmissible_parameters_are_refused():
    with pytest.raises(ValueError, match="η̄ <= η"):
        DruckerPragerParameters(0.2, 1.0, 0.3, 1e6)
    with pytest.raises(ValueError, match="softening too steep"):
        ElastoPlastic(ELASTIC, DruckerPragerParameters(0.5, 1.0, 0.1, 1e6, h=-1e13))


def test_apex_without_dilation_uses_the_tension_cutoff():
    """η̄ = 0 beyond the apex: return to p″ = ξc/η, no hardening change."""
    m = ElastoPlastic(ELASTIC, DruckerPragerParameters(0.5, 1.0, 0.0, 1e6))
    eps = np.array([1e-3 * np.eye(3)])
    state = {"eps_p": np.zeros((1, 3, 3)), "alpha_p": np.zeros(1)}
    res = m.update(ConstitutiveInputs(eps, np.array([293.15]), np.zeros(1), 1.0), state)
    assert np.allclose(res.stress[0], 2e6 * np.eye(3), rtol=1e-14, atol=0.0)  # ξc/η = 2 MPa
    assert res.state["alpha_p"][0] == 0.0 and res.dissipation[0] >= 0.0


def test_von_mises_cone_never_needs_the_apex():
    m = ElastoPlastic(ELASTIC, DruckerPragerParameters(0.0, 1.0, 0.0, 1e6))
    eps = np.array([1e-3 * np.eye(3) + np.diag([1e-6, 0.0, 0.0])])
    state = {"eps_p": np.zeros((1, 3, 3)), "alpha_p": np.zeros(1)}
    res = m.update(ConstitutiveInputs(eps, np.array([293.15]), np.zeros(1), 1.0), state)
    assert np.all(np.isfinite(res.stress))  # η = 0: the cone return is always feasible
    _ = LocalSolveFailure


def test_plastic_return_acts_at_zero_time_step():
    """Rate independence: Δt = 0 still enforces the yield condition."""
    d = DruckerPragerParameters.from_angles(30.0, 10.0, 2e6, "outer")
    m = ElastoPlastic(ELASTIC, d)
    eps = np.array([np.diag([2e-3, 2e-3, -6e-3])])
    state = {"eps_p": np.zeros((1, 3, 3)), "alpha_p": np.zeros(1)}
    res = m.update(ConstitutiveInputs(eps, np.array([293.15]), np.zeros(1), 0.0), state)
    s = res.stress[0] - np.trace(res.stress[0]) / 3 * np.eye(3)
    j = math.sqrt(0.5 * np.sum(s * s))
    p = np.trace(res.stress[0]) / 3
    assert j + d.eta * p - d.xi * d.c0 == pytest.approx(0.0, abs=1e-6 * d.c0)
    assert res.state["alpha_p"][0] > 0.0


@pytest.mark.parametrize("name", ["EP", "L1P"])
def test_materials_build(name):
    m = build_model(load_material(MATS / f"synthetic_caprock_{name}.yaml"))
    assert m.level == name


def test_plasticity_block_is_required_and_forbidden_by_level():
    from pydantic import ValidationError

    from geosimux.config.schema import ConstitutiveBlock

    with pytest.raises(ValidationError, match="requires 'plasticity'"):
        ConstitutiveBlock(level="EP")
    with pytest.raises(ValidationError, match="forbids 'plasticity'"):
        ConstitutiveBlock(
            level="L0",
            plasticity={"match": "direct", "eta": 0, "xi": 1, "eta_bar": 0, "cohesion": 1e6},
        )
    with pytest.raises(ValidationError, match="dilation angle"):
        ConstitutiveBlock(
            level="EP",
            plasticity={"friction_angle_deg": 20, "dilation_angle_deg": 30, "cohesion": 1e6},
        )


@pytest.mark.parametrize("bid", sorted(PLASTICITY_REGISTRY))
def test_plasticity_benchmarks_pass(bid):
    assert bid in REGISTRY
    res = PLASTICITY_REGISTRY[bid]()
    assert res.passed, (bid, res.value, res.details)
