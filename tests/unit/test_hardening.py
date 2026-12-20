"""Unit tests for the L2a and L2b constitutive updates (spec 01 §D.4–D.5, §F, §G).

Closed-form time histories (11.1), (11.2), (D.12), (D.14) are registered benchmarks and run in
``tests/verification/test_benchmarks.py``; this module tests the single-step update, its
limits, its invariants and short loading paths.
"""

import math

import numpy as np
import pytest

from geosimux.constitutive.base import ConstitutiveInputs
from geosimux.constitutive.hardening import AdditiveHardening, MultiplicativeHardening
from geosimux.constitutive.norton import NortonPerzyna
from geosimux.constitutive.parameters import (
    AdditiveHardeningParameters,
    CreepParameters,
    KelvinParameters,
    MultiplicativeHardeningParameters,
    ThermoElasticParameters,
    VolumetricCouplingParameters,
)
from geosimux.core.tensors import COMPONENTS, contract42, ddot, dev, sym, trace, von_mises
from geosimux.driver.material_point import MaterialPointDriver
from geosimux.loading.waveforms import Constant, PiecewiseLinear
from geosimux.solvers.time_control import TimeStepPolicy

ELASTIC = ThermoElasticParameters(20e9, 8e9, 3e-5, 293.15)
CREEP = CreepParameters(1e-9, 3.0, 1e6, 50e3)
L2A = AdditiveHardeningParameters(0.5e6, 10e6, 5e9, 3600.0, 30e3)
L2B = MultiplicativeHardeningParameters(4.0, 1e-4, 7200.0, 30e3)


def l2a(**kw):
    return AdditiveHardening(ELASTIC, kw.pop("creep", CREEP), isotropic=kw.pop("iso", L2A), **kw)


def l2b(**kw):
    return MultiplicativeHardening(
        ELASTIC, kw.pop("creep", CREEP), isotropic=kw.pop("iso", L2B), **kw
    )


def states(model, n=300, seed=0, scale=2e-3):
    rng = np.random.default_rng(seed)
    eps = sym(rng.normal(size=(n, 3, 3))) * scale
    st = model.initial_state(n)
    st["eps_cr"] = dev(sym(rng.normal(size=(n, 3, 3)))) * 1e-5
    if "R_st" in st:
        st["R_st"] = rng.uniform(0.0, 0.5 * min(model.delta_r, 8e6), n)
    if "r" in st:
        st["r"] = rng.uniform(0.0, 1e-3, n)
    temp = 293.15 + rng.uniform(0.0, 60.0, n)
    return eps, st, temp


def update(model, eps, st, temp, dt=600.0):
    return model.update(ConstitutiveInputs(eps, temp, np.zeros(len(temp)), dt), st)


# ----------------------------------------------------------------------------- discrete equations
def test_l2a_solution_satisfies_backward_euler_equations():
    model = l2a()
    eps, st, temp = states(model)
    dt = 600.0
    res = update(model, eps, st, temp, dt)
    act = res.dgamma > 0
    assert act.sum() > 100
    q = von_mises(dev(res.stress))
    theta_c = np.exp(-CREEP.activation_energy / 8.314462618 * (1 / temp - 1 / 293.15))
    theta_r = np.exp(-L2A.activation_energy / 8.314462618 * (1 / temp - 1 / 293.15))
    r_new = res.state["R_st"]
    over = (q - L2A.r0 - r_new - CREEP.threshold) / CREEP.sigma_ref
    rate = dt * CREEP.rate_factor * theta_c * np.maximum(over, 0) ** 3
    assert np.allclose(res.dgamma[act], rate[act], rtol=1e-10)
    # Ṙ_st = h_R(1 − R_st/ΔR)γ̇ − Θ_R R_st/τ_R, backward Euler, for every point
    lhs = r_new - st["R_st"]
    rhs = L2A.h_r * (1 - r_new / model.delta_r) * res.dgamma - dt * theta_r / L2A.tau_r * r_new
    assert np.allclose(lhs, rhs, rtol=1e-10, atol=1e-6)


def test_l2b_solution_satisfies_backward_euler_equations():
    model = l2b()
    eps, st, temp = states(model)
    dt = 600.0
    res = update(model, eps, st, temp, dt)
    act = res.dgamma > 0
    q = von_mises(dev(res.stress))
    theta_c = np.exp(-CREEP.activation_energy / 8.314462618 * (1 / temp - 1 / 293.15))
    theta_r = np.exp(-L2B.activation_energy / 8.314462618 * (1 / temp - 1 / 293.15))
    r_new = res.state["r"]
    hardening = ((L2B.r0 + r_new) / L2B.r0) ** (-L2B.c)
    rate = dt * CREEP.rate_factor * theta_c * np.maximum((q - 1e6) / 1e6, 0) ** 3 * hardening
    assert np.allclose(res.dgamma[act], rate[act], rtol=1e-10)
    assert np.allclose(r_new - st["r"], res.dgamma - dt * theta_r / L2B.tau_r * r_new, atol=1e-15)


# ----------------------------------------------------------------------------- limiting cases
def test_l2a_without_hardening_reduces_to_l1_exactly():
    plain = l2a(iso=AdditiveHardeningParameters(0.0, 1e7, 0.0, None))
    eps, st, temp = states(plain, seed=1)
    st["R_st"] = np.zeros_like(st["R_st"])  # with h_R = 0 a non-zero R_st is a frozen drag
    a = update(plain, eps, st, temp)
    st1 = {"eps_cr": st["eps_cr"], "gamma": st["gamma"]}
    b = update(NortonPerzyna(ELASTIC, CREEP), eps, st1, temp)
    assert np.allclose(a.stress, b.stress, rtol=1e-13, atol=1e-6)
    assert np.allclose(a.tangent, b.tangent, rtol=1e-12, atol=1e-3)
    assert np.allclose(a.dgamma, b.dgamma, rtol=1e-12, atol=0)


def test_l2b_with_zero_exponent_reduces_to_l1():
    plain = l2b(iso=MultiplicativeHardeningParameters(0.0, 1e-4, None))
    eps, st, temp = states(plain, seed=2)
    a = update(plain, eps, st, temp)
    b = update(
        NortonPerzyna(ELASTIC, CREEP), eps, {"eps_cr": st["eps_cr"], "gamma": st["gamma"]}, temp
    )
    assert np.allclose(a.stress, b.stress, rtol=1e-13, atol=1e-6)
    assert np.allclose(a.dgamma, b.dgamma, rtol=1e-12, atol=0)


@pytest.mark.parametrize("factory", [l2a, l2b])
def test_zero_time_step_is_elastic_and_leaves_state_unchanged(factory):
    model = factory()
    eps, st, temp = states(model, seed=3)
    res = update(model, eps, st, temp, dt=0.0)
    assert np.all(res.dgamma == 0.0)
    for k, v in st.items():
        assert np.array_equal(res.state[k], v), k
    assert np.all(res.dissipation == 0.0)


def test_zero_rate_factor_gives_elasticity_but_still_recovers():
    model = l2a(creep=CreepParameters(0.0, 3.0))
    eps, st, temp = states(model, seed=4)
    res = update(model, eps, st, temp)
    assert np.all(res.dgamma == 0.0)
    assert np.all(res.state["R_st"] < st["R_st"][...] + 1e-30)
    assert np.all(res.state["R_st"][st["R_st"] > 0] < st["R_st"][st["R_st"] > 0])


# ----------------------------------------------------------------------------- branch
@pytest.mark.parametrize(("factory", "key"), [(l2a, "R_st"), (l2b, "r")])
def test_no_flow_branch_applies_static_recovery(factory, key):
    """Spec 01 §G.3 step 7: no flow is not 'no state change'."""
    model = factory()
    n = 50
    st = model.initial_state(n)
    st[key] = np.linspace(1e5, 4e6, n) if key == "R_st" else np.linspace(1e-6, 1e-3, n)
    temp = np.full(n, 293.15)
    res = update(model, np.zeros((n, 3, 3)), st, temp, dt=1800.0)
    assert np.all(res.dgamma == 0.0)
    tau = model.params.tau_r
    assert np.allclose(res.state[key], st[key] / (1 + 1800.0 / tau), rtol=1e-14)
    assert np.allclose(res.recovery_increment, 1800.0 / tau)


def test_without_static_recovery_dwell_changes_nothing():
    model = l2a(iso=AdditiveHardeningParameters(0.5e6, 10e6, 5e9, None))
    st = model.initial_state(5)
    st["R_st"] = np.full(5, 3e6)
    res = update(model, np.zeros((5, 3, 3)), st, np.full(5, 293.15), dt=1e6)
    assert np.array_equal(res.state["R_st"], st["R_st"])


# ----------------------------------------------------------------------------- invariants
@pytest.mark.parametrize("factory", [l2a, l2b])
def test_overstress_non_negative_and_hardening_within_bounds(factory):
    model = factory()
    eps, st, temp = states(model, n=500, seed=5, scale=8e-3)
    res = update(model, eps, st, temp, dt=1e7)  # very long step
    q = von_mises(dev(res.stress))
    if factory is l2a:
        assert np.all((res.state["R_st"] >= 0) & (res.state["R_st"] < model.delta_r))
        drag = L2A.r0 + res.state["R_st"] + CREEP.threshold
    else:
        assert np.all(res.state["r"] >= 0)
        drag = np.full_like(q, CREEP.threshold)
    flowing = res.dgamma > 0
    assert np.all(q[flowing] >= drag[flowing] * (1 - 1e-12))


@pytest.mark.parametrize("factory", [l2a, l2b])
def test_creep_is_isochoric_coaxial_and_does_positive_work(factory):
    model = factory()
    eps, st, temp = states(model, seed=6)
    res = update(model, eps, st, temp)
    d = res.state["eps_cr"] - st["eps_cr"]
    assert np.allclose(trace(d), 0.0, atol=1e-14 * np.abs(d).max())
    s = dev(res.stress)
    flowing = res.dgamma > 0
    cos = ddot(s, d)[flowing] / (np.sqrt(ddot(s, s)[flowing]) * np.sqrt(ddot(d, d)[flowing]))
    assert np.allclose(cos, 1.0, atol=1e-12)  # Theorem E.2: s:Δε^cr = q Δγ ≥ 0


@pytest.mark.parametrize("factory", [l2a, l2b])
def test_update_is_isotropic(factory):
    model = factory()
    eps, st, temp = states(model, n=40, seed=7)
    rng = np.random.default_rng(8)
    rot, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    rotate = lambda a: np.einsum("ij,njk,lk->nil", rot, a, rot)  # noqa: E731
    st_rot = {**st, "eps_cr": rotate(st["eps_cr"])}
    a = update(model, rotate(eps), st_rot, temp)
    b = update(model, eps, st, temp)
    assert np.allclose(a.stress, rotate(b.stress), rtol=1e-10, atol=1e-3)
    assert np.allclose(a.dgamma, b.dgamma, rtol=1e-10, atol=1e-20)


# ----------------------------------------------------------------------------- tangents
@pytest.mark.parametrize(
    "factory",
    [
        l2a,
        lambda: l2a(volumetric=VolumetricCouplingParameters("constant", beta_c=-0.05)),
        lambda: l2a(iso=AdditiveHardeningParameters(0.0, math.inf, 5e9, None)),
        l2b,
        lambda: l2b(volumetric=VolumetricCouplingParameters("constant", beta_c=-0.05)),
    ],
)
def test_consistent_tangent_and_temperature_sensitivity_match_finite_differences(factory):
    model = factory()
    eps, st, temp = states(model, n=60, seed=9)
    dt = 600.0
    base = update(model, eps, st, temp, dt)
    assert np.count_nonzero(base.dgamma) > 30
    h = 1e-9
    for i, j in [(0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2)]:
        e = np.zeros((3, 3))
        e[i, j] += 0.5
        e[j, i] += 0.5
        fd = (
            update(model, eps + h * e, st, temp, dt).stress
            - update(model, eps - h * e, st, temp, dt).stress
        ) / (2 * h)
        exact = contract42(base.tangent, np.broadcast_to(e, eps.shape))
        assert np.abs(fd - exact).max() <= 1e-6 * np.abs(base.tangent).max()
    ht = 1e-4
    fd_t = (
        update(model, eps, st, temp + ht, dt).stress - update(model, eps, st, temp - ht, dt).stress
    ) / (2 * ht)
    assert (
        np.abs(fd_t - base.dstress_dtemperature).max()
        <= 1e-6 * np.abs(base.dstress_dtemperature).max()
    )


def test_inelastic_volumetric_sensitivity_matches_finite_difference():
    model = l2a(volumetric=VolumetricCouplingParameters("constant", beta_c=-0.05))
    eps, st, temp = states(model, n=40, seed=10)
    base = update(model, eps, st, temp)
    e = np.zeros((3, 3))
    e[0, 1] = e[1, 0] = 0.5
    h = 1e-9
    fd = (
        update(model, eps + h * e, st, temp).inelastic_volumetric_increment
        - update(model, eps - h * e, st, temp).inelastic_volumetric_increment
    ) / (2 * h)
    exact = ddot(base.dinelastic_volumetric_dstrain, np.broadcast_to(e, eps.shape))
    assert np.allclose(fd, exact, rtol=1e-5, atol=1e-6 * np.abs(exact).max())


# ----------------------------------------------------------------------------- thermodynamics
@pytest.mark.parametrize("factory", [l2a, l2b])
def test_intrinsic_dissipation_is_non_negative(factory):
    model = factory()
    eps, st, temp = states(model, n=2000, seed=11)
    eps[::2] *= 1e-3  # half the points only recover
    res = update(model, eps, st, temp)
    assert res.dissipation.min() >= 0.0
    assert res.admissibility_violations == 0


def test_stored_energy_is_quadratic_and_bounded():
    """ψ^R = R_st²/(2h_R), so dψ/dR_st = R_st/h_R and ψ ≤ ΔR²/(2h_R) (spec 01 F.6)."""
    model = l2a()
    h_r = model.params.h_r
    r = np.linspace(1e3, 0.999 * model.delta_r, 200)
    step = 1e-6 * r  # ψ is quadratic: central differences are exact up to round-off
    dpsi = (model.stored_energy(r + step) - model.stored_energy(r - step)) / (2 * step)
    assert np.allclose(dpsi, r / h_r, rtol=1e-8)
    assert model.stored_energy(np.array(model.delta_r)) == pytest.approx(
        model.delta_r**2 / (2 * h_r)
    )
    lin = l2a(iso=AdditiveHardeningParameters(0.0, math.inf, 5e9, None))
    assert lin.stored_energy(np.array(2e6)) == pytest.approx(2e6**2 / (2 * 5e9))


def test_stored_fraction_vanishes_at_saturation():
    """F.7: the stored power R_st·α̇ = γ̇ R_st (1 − R_st/ΔR) → 0 as R_st → ΔR.

    Checked through the returned dissipation: with recovery off, D/γ̇ = q − R_st(1 − R_st/ΔR)
    + β_c σ''_m, so the stored part of the flow power is q + β_c σ''_m − D/γ̇.
    """
    model = l2a(iso=AdditiveHardeningParameters(2e6, 12e6, 5e9, None))
    delta_r, dt, shear = model.delta_r, 600.0, ELASTIC.shear_modulus
    fractions = []
    for x in (0.1, 0.5, 0.9, 0.999):
        st = model.initial_state(1)
        st["R_st"] = np.array([x * delta_r])
        # pure-shear trial stress 3 MPa above the current drag R0 + R_st + σ_t
        e = (2e6 + x * delta_r + CREEP.threshold + 3e6) / (3.0 * shear)
        eps = np.diag([e, -e / 2.0, -e / 2.0])[None]
        res = update(model, eps, st, np.array([293.15]), dt)
        assert res.dgamma[0] > 0.0
        r_new = res.state["R_st"][0]
        q_new = von_mises(dev(res.stress))[0]
        sigma_m = trace(res.stress)[0] / 3.0
        stored_power = q_new + model.beta_c * sigma_m - res.dissipation[0] * dt / res.dgamma[0]
        assert stored_power == pytest.approx(r_new * (1.0 - r_new / delta_r), rel=1e-8)
        fractions.append(stored_power / q_new)
    assert fractions[-1] < 1e-2 < fractions[1]


def test_heating_accelerates_creep_and_recovery():
    model = l2a()
    eps, st, _ = states(model, n=100, seed=12)
    cold = update(model, eps, st, np.full(100, 293.15))
    hot = update(model, eps, st, np.full(100, 333.15))
    flowing = cold.dgamma > 0
    assert np.all(hot.dgamma[flowing] > cold.dgamma[flowing])
    assert np.all(hot.recovery_increment > cold.recovery_increment)


# ----------------------------------------------------------------------------- loading paths
def _driver(model, waves, controlled="stress", initial_state=None):
    control = {c: controlled for c in COMPONENTS}
    channels = {f"{controlled}.{c}": waves.get(c, Constant(0.0)) for c in COMPONENTS}
    return MaterialPointDriver(model, control, channels, initial_state=initial_state)


POLICY = TimeStepPolicy(dt_initial=1.0, dt_min=1e-4, dt_max=600.0, max_dgamma=2e-5)


def test_constant_stress_creep_rate_decays_with_hardening_but_not_for_l1():
    creep = CreepParameters(1e-11, 3.0)
    waves = {"xy": PiecewiseLinear((0.0, 60.0), (0.0, 10e6))}
    hard = _driver(l2a(creep=creep, iso=AdditiveHardeningParameters(0.0, 8e6, 4e9, None)), waves)
    soft = _driver(NortonPerzyna(ELASTIC, creep), waves)
    rates = []
    for d in (hard, soft):
        res = d.run(POLICY, 2 * 86400.0)
        t = res.array("time")
        rate = np.asarray(res.dgamma[1:]) / np.diff(t)
        rates.append(rate[t[1:] > 600.0])
    assert np.all(np.diff(rates[0]) <= 1e-12 * rates[0][0])  # monotone primary creep
    assert rates[0][-1] < 0.5 * rates[0][0]
    assert np.allclose(rates[1], rates[1][0], rtol=1e-9)  # Norton: constant


def test_strain_controlled_relaxation_is_slower_with_hardening():
    creep = CreepParameters(1e-11, 3.0)
    waves = {"xy": PiecewiseLinear((0.0, 10.0), (0.0, 1.2e-3))}
    out = []
    for model in (
        l2a(creep=creep, iso=AdditiveHardeningParameters(0.0, 8e6, 4e9, None)),
        NortonPerzyna(ELASTIC, creep),
    ):
        res = _driver(model, waves, controlled="strain").run(POLICY, 86400.0)
        out.append(abs(res.component("stress", "xy")[-1]))
    assert out[0] > out[1]  # the hardened material holds more stress


def test_unload_reload_memory_without_and_with_recovery():
    """No recovery: creep resumes where it stopped (strain-hardening memory, S1′).
    Recovery: R_st decays as exp(−t_d/τ_R) in the dwell (D.14) and reload creep is faster by
    the factor ((q − R_reload)/(q − R_unload))ⁿ (S2)."""
    creep = CreepParameters(1e-11, 3.0)
    t = (0.0, 60.0, 86400.0, 86460.0, 3 * 86400.0, 3 * 86400.0 + 60.0, 4 * 86400.0)
    tau = (0.0, 10e6, 10e6, 0.0, 0.0, 10e6, 10e6)
    q = np.sqrt(3.0) * 10e6
    for tau_r in (None, 86400.0):
        model = l2a(creep=creep, iso=AdditiveHardeningParameters(0.0, 8e6, 4e9, tau_r))
        res = _driver(model, {"xy": PiecewiseLinear(t, tau)}).run(POLICY, t[-1])
        time = res.array("time")
        rate = np.asarray(res.dgamma[1:]) / np.diff(time)
        r_st = res.array("R_st")
        i_unload, i_dwell_end = np.searchsorted(time, t[2]), np.searchsorted(time, t[4])
        before = rate[i_unload - 1]
        after = rate[np.searchsorted(time, t[5])]  # first step after the reload ramp
        r_unload, r_reload = r_st[i_unload], r_st[i_dwell_end]
        if tau_r is None:
            assert r_reload == pytest.approx(r_unload, rel=1e-12)
            assert after == pytest.approx(before, rel=0.02)
        else:
            dwell = t[4] - t[3]
            # the unload ramp itself recovers a little; BE with ρ ≤ 0.2 smears the decay
            assert r_reload == pytest.approx(r_unload * np.exp(-dwell / tau_r), rel=0.1)
            expected = ((q - r_reload) / (q - r_unload)) ** 3
            assert after / before == pytest.approx(expected, rel=0.03)
            assert after > 1.5 * before


def test_rollback_restores_hardening_state_bit_identically():
    model = l2a()
    driver = _driver(model, {"xy": Constant(6e6)}, initial_state={"R_st": 1e6})
    driver.initialise()
    for k in range(3):
        assert driver.try_step(k * 600.0, (k + 1) * 600.0).converged
        driver.commit((k + 1) * 600.0)
    before = driver.store.checksum()
    assert driver.try_step(1800.0, 1e5).converged
    driver.rollback()
    assert driver.store.checksum() == before


# ----------------------------------------------------------------------------- admissibility
@pytest.mark.parametrize(
    "iso",
    [
        AdditiveHardeningParameters(5e6, 5e6, 1e9, None),
        AdditiveHardeningParameters(-1.0, 5e6, 1e9, None),
        AdditiveHardeningParameters(0.0, 5e6, -1.0, None),
        AdditiveHardeningParameters(0.0, 5e6, 1e9, 0.0),
    ],
)
def test_inadmissible_l2a_parameters_are_rejected(iso):
    with pytest.raises(ValueError):
        l2a(iso=iso)


@pytest.mark.parametrize(
    "iso",
    [
        MultiplicativeHardeningParameters(-1.0, 1e-4, None),
        MultiplicativeHardeningParameters(2.0, 0.0, None),
        MultiplicativeHardeningParameters(2.0, 1e-4, -5.0),
    ],
)
def test_inadmissible_l2b_parameters_are_rejected(iso):
    with pytest.raises(ValueError):
        l2b(iso=iso)


def test_unsupported_options_name_their_backlog_items():
    with pytest.raises(NotImplementedError, match="planned"):
        l2a(kelvin=KelvinParameters(5e9, 1e15))
    with pytest.raises(NotImplementedError, match="planned"):
        # F.13 is implemented for L1 and L2b (tests/unit/test_compaction_form.py), not for L2a
        l2a(volumetric=VolumetricCouplingParameters("compaction", beta_c0=0.1, sigma_c=5e6))


def test_committed_hardening_outside_admissible_range_is_rejected():
    model = l2a()
    st = model.initial_state(1)
    st["R_st"] = np.array([model.delta_r * (1.0 + 1e-9)])
    with pytest.raises(ValueError, match="R_st"):
        update(model, np.zeros((1, 3, 3)), st, np.array([293.15]))
    st["R_st"] = np.array([-1.0])
    with pytest.raises(ValueError, match="R_st"):
        update(model, np.zeros((1, 3, 3)), st, np.array([293.15]))


def test_saturated_hardening_is_admissible():
    # R_st = ΔR is reached to round-off without static recovery
    model = l2a()
    st = model.initial_state(1)
    st["R_st"] = np.array([model.delta_r])
    update(model, np.zeros((1, 3, 3)), st, np.array([293.15]))
