import numpy as np
import pytest

from geosimux.constitutive.base import ConstitutiveInputs
from geosimux.constitutive.hardening import (
    AdditiveKinematicHardening,
    MultiplicativeKinematicHardening,
)
from geosimux.constitutive.norton import NortonPerzyna
from geosimux.constitutive.parameters import (
    AdditiveHardeningParameters,
    KelvinParameters,
    KinematicHardeningParameters,
    MultiplicativeHardeningParameters,
    PoroCouplingParameters,
    VolumetricCouplingParameters,
)
from geosimux.constitutive.thermoelastic import ThermoElastic
from geosimux.core.tensors import I2, contract42, ddot, dev, sym, trace, von_mises


def _inputs(eps, temp=293.15, p=0.0, dt=600.0):
    n = eps.shape[0]
    return ConstitutiveInputs(eps, np.full(n, temp), np.full(n, p), dt)


def test_thermoelastic_stress_and_free_expansion(elastic, rng):
    model = ThermoElastic(elastic)
    eps = sym(rng.normal(size=(5, 3, 3))) * 1e-3
    res = model.update(_inputs(eps), {})
    assert np.allclose(res.stress, contract42(res.tangent, eps))
    # free thermal expansion: ε = (β_s/3)ΔT I gives zero stress
    d_t = 40.0
    free = np.broadcast_to(elastic.thermal_expansion / 3 * d_t * I2, (1, 3, 3)).copy()
    res_t = model.update(_inputs(free, temp=293.15 + d_t), {})
    assert np.allclose(res_t.stress, 0.0, atol=1e-6)
    assert np.allclose(
        res_t.dstress_dtemperature, -elastic.bulk_modulus * elastic.thermal_expansion * I2
    )


def test_norton_below_threshold_is_elastic(elastic, creep, rng):
    model = NortonPerzyna(elastic, creep)
    eps = np.zeros((1, 3, 3))
    eps[0, 0, 1] = eps[0, 1, 0] = 1e-5  # q = √3·2G·1e-5 ≈ 0.28 MPa < σ_t = 2 MPa
    res = model.update(_inputs(eps), model.initial_state(1))
    assert res.dgamma[0] == 0.0
    assert res.dissipation[0] == 0.0


def test_norton_dt_zero_is_elastic(elastic, creep, rng):
    model = NortonPerzyna(elastic, creep)
    eps = sym(rng.normal(size=(4, 3, 3))) * 2e-3
    res = model.update(_inputs(eps, dt=0.0), model.initial_state(4))
    assert np.all(res.dgamma == 0.0)


def test_norton_satisfies_discrete_rate_equation(elastic, creep, rng):
    model = NortonPerzyna(elastic, creep)
    eps = sym(rng.normal(size=(50, 3, 3))) * 2e-3
    dt = 600.0
    res = model.update(_inputs(eps, dt=dt), model.initial_state(50))
    q_new = von_mises(dev(res.stress))
    expected = (
        dt * creep.rate_factor * np.maximum((q_new - creep.threshold) / creep.sigma_ref, 0.0) ** 3
    )
    assert np.allclose(res.dgamma, expected, rtol=1e-10, atol=1e-300)
    # creep is isochoric for β_c = 0 and coaxial with the deviator (radial return)
    d_eps = res.state["eps_cr"]
    assert np.allclose(trace(d_eps), 0.0, atol=1e-14 * np.abs(d_eps).max())
    assert np.all(ddot(dev(res.stress), d_eps) >= 0.0)


def test_norton_tangent_matches_finite_differences(elastic, creep, rng):
    model = NortonPerzyna(
        elastic,
        creep,
        VolumetricCouplingParameters("constant", beta_c=-0.05),
        PoroCouplingParameters(0.8, 1.0),
    )
    eps = sym(rng.normal(size=(40, 3, 3))) * 2e-3
    temp = 293.15 + rng.uniform(0, 60, 40)
    p = rng.uniform(0, 20e6, 40)
    state = model.initial_state(40)
    base = model.update(ConstitutiveInputs(eps, temp, p, 600.0), state)
    assert np.count_nonzero(base.dgamma) > 30
    h, worst = 1e-9, 0.0
    for i in range(3):
        for j in range(i, 3):
            e = np.zeros((3, 3))
            e[i, j] += 0.5
            e[j, i] += 0.5
            sp = model.update(ConstitutiveInputs(eps + h * e, temp, p, 600.0), state).stress
            sm = model.update(ConstitutiveInputs(eps - h * e, temp, p, 600.0), state).stress
            exact = contract42(base.tangent, np.broadcast_to(e, eps.shape))
            worst = max(worst, np.abs((sp - sm) / (2 * h) - exact).max() / np.abs(exact).max())
    assert worst < 1e-6


def test_constant_compaction_in_tension_is_flagged(elastic, creep):
    model = NortonPerzyna(
        elastic,
        creep,
        VolumetricCouplingParameters("constant", beta_c=-0.1),
        PoroCouplingParameters(0.8, 1.0),
    )
    eps = np.zeros((1, 3, 3))
    eps[0] = np.diag([2e-3, 2e-3, 2e-3])  # tensile mean stress
    eps[0, 0, 1] = eps[0, 1, 0] = 1.5e-3
    res = model.update(_inputs(eps), model.initial_state(1))
    assert res.admissibility_violations == 1
    assert res.dissipation[0] < 0.0


def test_compaction_form_is_available_for_l1(elastic, creep):
    """F.13: implemented for L1; details in tests/unit/test_compaction_form.py."""
    model = NortonPerzyna(
        elastic, creep, VolumetricCouplingParameters("compaction", beta_c0=0.1, sigma_c=5e6)
    )
    assert model.beta_c == 0.0  # the constant ratio is not used by the compaction form
    with pytest.raises(ValueError, match="sigma_c"):
        NortonPerzyna(elastic, creep, VolumetricCouplingParameters("compaction", beta_c0=0.1))


@pytest.mark.parametrize(
    ("cls", "isotropic", "kinematic", "extra"),
    [
        (
            AdditiveKinematicHardening,
            AdditiveHardeningParameters(0.0, 5e6, 1e9, None),
            KinematicHardeningParameters(1e9, 100.0, 86400.0),
            {"R_st", "X"},
        ),
        (
            MultiplicativeKinematicHardening,
            MultiplicativeHardeningParameters(9.0, 1e-5, None),
            KinematicHardeningParameters(1e9, 100.0, None),
            {"r", "X"},
        ),
    ],
)
def test_kinematic_levels_state_layout_and_kelvin_refusal(
    elastic, creep, cls, isotropic, kinematic, extra
):
    model = cls(elastic, creep, isotropic=isotropic, kinematic=kinematic)
    assert set(model.state_spec.names) == {"eps_cr", "gamma"} | extra
    assert model.implemented  # done
    with pytest.raises(NotImplementedError, match="planned"):
        cls(
            elastic,
            creep,
            isotropic=isotropic,
            kinematic=kinematic,
            kelvin=KelvinParameters(5e9, 1e15),
        )
