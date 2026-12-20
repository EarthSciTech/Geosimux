"""Unit tests for the L3a and L3b updates (spec 01 D.6, G.3–G.8).

The closed-form histories (B-03a, B-03b-X), the work sign (B-03d-L3), the tangents (B-04-L3,
B-04-CS) and the dissipation (B-18-L3) are registered benchmarks; this module tests the single
step, its limits and invariants.
"""

import numpy as np
import pytest

from geosimux.constitutive.base import ConstitutiveInputs
from geosimux.constitutive.hardening import (
    AdditiveHardening,
    AdditiveKinematicHardening,
    MultiplicativeHardening,
    MultiplicativeKinematicHardening,
)
from geosimux.constitutive.parameters import (
    AdditiveHardeningParameters,
    CreepParameters,
    KelvinParameters,
    KinematicHardeningParameters,
    MultiplicativeHardeningParameters,
    ThermoElasticParameters,
)
from geosimux.core.tensors import COMPONENTS, dev, sym, von_mises
from geosimux.driver.material_point import MaterialPointDriver
from geosimux.loading.waveforms import Constant

R_GAS = 8.314462618
ELASTIC = ThermoElasticParameters(20e9, 8e9, 3e-5, 293.15)
CREEP = CreepParameters(1e-9, 3.0, 1e6, 50e3)
L2A = AdditiveHardeningParameters(0.5e6, 10e6, 5e9, 3600.0, 30e3)
L2B = MultiplicativeHardeningParameters(4.0, 1e-4, 7200.0, 30e3)
KIN = KinematicHardeningParameters(3e9, 300.0, 3600.0, 40e3)


def l3a(kin=KIN, **kw):
    return AdditiveKinematicHardening(ELASTIC, CREEP, isotropic=L2A, kinematic=kin, **kw)


def l3b(kin=KIN, **kw):
    return MultiplicativeKinematicHardening(ELASTIC, CREEP, isotropic=L2B, kinematic=kin, **kw)


def states(model, n=300, seed=0, scale=2e-3, x_frac=0.9):
    rng = np.random.default_rng(seed)
    eps = sym(rng.normal(size=(n, 3, 3))) * scale
    st = model.initial_state(n)
    st["eps_cr"] = dev(sym(rng.normal(size=(n, 3, 3)))) * 1e-5
    if "R_st" in st:
        st["R_st"] = rng.uniform(0.0, 4e6, n)
    if "r" in st:
        st["r"] = rng.uniform(0.0, 1e-3, n)
    x = dev(sym(rng.normal(size=(n, 3, 3))))
    sat = model.kin.c_x / model.kin.gamma_x if model.kin.gamma_x > 0 else 10e6
    st["X"] = x * (rng.uniform(0.0, x_frac, n) * sat / von_mises(x))[:, None, None]
    temp = 293.15 + rng.uniform(0.0, 60.0, n)
    return eps, st, temp


def update(model, eps, st, temp, dt=600.0):
    return model.update(ConstitutiveInputs(eps, temp, np.zeros(len(temp)), dt), st)


def theta(q_act, temp):
    return np.exp(-q_act / R_GAS * (1 / temp - 1 / 293.15))


@pytest.mark.parametrize("factory", [l3a, l3b])
def test_solution_satisfies_backward_euler_equations(factory):
    model = factory()
    eps, st, temp = states(model, seed=1, scale=1e-3)
    dt = 600.0
    res = update(model, eps, st, temp, dt)
    act = res.dgamma > 0
    assert act.sum() > 100
    x_new = res.state["X"]
    xi = dev(res.stress) - x_new
    q = von_mises(xi)
    d_eps = res.state["eps_cr"] - st["eps_cr"]
    # flow along N = (3/2) ξ_{n+1}/q_{n+1}
    flow = 1.5 * xi / q[:, None, None]
    assert np.allclose(d_eps[act], (res.dgamma[:, None, None] * flow)[act], rtol=1e-9, atol=1e-18)
    # Ẋ = (2/3)C_X γ̇ N − γ_X γ̇ X − (Θ_X/τ_X) X, backward Euler, every point
    rate_x = dt * theta(KIN.activation_energy, temp) / KIN.tau_x
    rhs = (2 / 3) * KIN.c_x * res.dgamma[:, None, None] * flow
    rhs = rhs - (KIN.gamma_x * res.dgamma + rate_x)[:, None, None] * x_new
    assert np.allclose(x_new - st["X"], rhs, rtol=1e-9, atol=1e-6)
    # the rate equation in q_ξ
    theta_c = theta(CREEP.activation_energy, temp)
    if factory is l3a:
        over = (q - L2A.r0 - res.state["R_st"] - CREEP.threshold) / CREEP.sigma_ref
        mult = 1.0
    else:
        over = (q - CREEP.threshold) / CREEP.sigma_ref
        mult = ((L2B.r0 + res.state["r"]) / L2B.r0) ** (-L2B.c)
    rate = dt * CREEP.rate_factor * theta_c * np.maximum(over, 0) ** 3 * mult
    assert np.allclose(res.dgamma[act], rate[act], rtol=1e-10)


@pytest.mark.parametrize(
    ("kin_factory", "l2_factory"),
    [
        (l3a, lambda: AdditiveHardening(ELASTIC, CREEP, isotropic=L2A)),
        (l3b, lambda: MultiplicativeHardening(ELASTIC, CREEP, isotropic=L2B)),
    ],
)
def test_vanishing_back_stress_reduces_to_l2(kin_factory, l2_factory):
    model = kin_factory(kin=KinematicHardeningParameters(1e-12 * ELASTIC.shear_modulus, 0.0, None))
    ref = l2_factory()
    eps, st, temp = states(model, seed=2)
    st["X"] = np.zeros_like(st["X"])
    st_l2 = {k: v for k, v in st.items() if k != "X"}
    a = update(model, eps, st, temp)
    b = update(ref, eps, st_l2, temp)
    assert np.allclose(a.stress, b.stress, rtol=1e-10, atol=1e-10 * np.abs(b.stress).max())
    assert np.allclose(a.dgamma, b.dgamma, rtol=1e-10, atol=0.0)
    assert np.allclose(a.tangent, b.tangent, rtol=1e-8, atol=1e-10 * np.abs(b.tangent).max())


@pytest.mark.parametrize("factory", [l3a, l3b])
def test_update_is_isotropic(factory):
    model = factory()
    eps, st, temp = states(model, n=40, seed=3)
    rot, _ = np.linalg.qr(np.random.default_rng(4).normal(size=(3, 3)))
    rotate = lambda a: np.einsum("ij,njk,lk->nil", rot, a, rot)  # noqa: E731
    st_rot = {**st, "eps_cr": rotate(st["eps_cr"]), "X": rotate(st["X"])}
    a = update(model, rotate(eps), st_rot, temp)
    b = update(model, eps, st, temp)
    assert np.allclose(a.stress, rotate(b.stress), rtol=1e-10, atol=1e-3)
    assert np.allclose(a.state["X"], rotate(b.state["X"]), rtol=1e-10, atol=1e-3)
    assert np.allclose(a.dgamma, b.dgamma, rtol=1e-10, atol=1e-20)


@pytest.mark.parametrize("factory", [l3a, l3b])
def test_zero_time_step_is_elastic_and_leaves_state_unchanged(factory):
    model = factory()
    eps, st, temp = states(model, n=50, seed=5)
    res = update(model, eps, st, temp, dt=0.0)
    assert np.all(res.dgamma == 0.0)
    assert np.array_equal(res.state["X"], st["X"])
    assert np.array_equal(res.state["eps_cr"], st["eps_cr"])


def test_no_flow_branch_recovers_back_stress():
    model = l3a()
    eps, st, temp = states(model, n=50, seed=6, scale=1e-7)
    st["X"] *= 0.3  # q_ξ ≈ ‖X‖ ≤ 2.7 MPa: most points stay below the drag (asserted below)
    res = update(model, eps, st, temp)
    idle = res.dgamma == 0
    assert idle.sum() > 10
    rho = 600.0 * theta(KIN.activation_energy, temp) / KIN.tau_x
    expected = st["X"] / (1.0 + rho)[:, None, None]
    assert np.allclose(res.state["X"][idle], expected[idle], rtol=1e-14, atol=0.0)


def test_back_stress_stays_within_saturation_for_a_very_long_step():
    model = l3b()
    eps, st, temp = states(model, n=500, seed=7, scale=8e-3, x_frac=1.0)
    res = update(model, eps, st, temp, dt=1e8)
    sat = KIN.c_x / KIN.gamma_x
    assert von_mises(res.state["X"]).max() <= sat * (1 + 1e-12)


@pytest.mark.parametrize("factory", [l3a, l3b])
def test_intrinsic_dissipation_is_non_negative(factory):
    model = factory()
    eps, st, temp = states(model, n=2000, seed=8)
    eps[::2] *= 1e-3
    res = update(model, eps, st, temp)
    assert res.dissipation.min() >= 0.0
    assert res.admissibility_violations == 0


@pytest.mark.parametrize(
    "kin",
    [
        KinematicHardeningParameters(0.0, 1.0, None),
        KinematicHardeningParameters(1e9, -1.0, None),
        KinematicHardeningParameters(1e9, 1.0, 0.0),
    ],
)
def test_inadmissible_kinematic_parameters_are_rejected(kin):
    with pytest.raises(ValueError):
        l3a(kin=kin)


def test_l3_requires_kinematic_parameters_and_l2_refuses_them():
    with pytest.raises(ValueError, match="requires"):
        AdditiveKinematicHardening(ELASTIC, CREEP, isotropic=L2A)
    with pytest.raises(ValueError, match="no back stress"):
        AdditiveHardening(ELASTIC, CREEP, isotropic=L2A, kinematic=KIN)


def test_kelvin_branch_with_l3_names_its_backlog_item():
    with pytest.raises(NotImplementedError, match="planned"):
        l3a(kelvin=KelvinParameters(5e9, 1e15))


def test_committed_back_stress_beyond_saturation_is_rejected():
    model = l3a()
    eps, st, temp = states(model, n=3, seed=9)
    st["X"][0] *= 1.2 * (KIN.c_x / KIN.gamma_x) / von_mises(st["X"][:1])[0]
    with pytest.raises(ValueError, match="saturation"):
        update(model, eps, st, temp)


def test_stored_back_stress_energy():
    model = l3a()
    x = np.diag([2.0, -1.0, -1.0])[None] / 3.0 * 6e6  # ‖X‖ = 6 MPa
    assert model.stored_back_stress_energy(x)[0] == pytest.approx(6e6**2 / (2 * KIN.c_x))


def test_rollback_restores_back_stress_bit_identically():
    model = l3a()
    control = dict.fromkeys(COMPONENTS, "stress")
    channels = {f"stress.{c}": Constant(6e6 if c == "xy" else 0.0) for c in COMPONENTS}
    driver = MaterialPointDriver(model, control, channels)
    driver.initialise()
    for k in range(3):
        assert driver.try_step(k * 600.0, (k + 1) * 600.0).converged
        driver.commit((k + 1) * 600.0)
    before = driver.store.checksum()
    assert driver.try_step(1800.0, 1e5).converged
    driver.rollback()
    assert driver.store.checksum() == before
    assert np.abs(driver.store.committed_view()["X"]).max() > 0.0
