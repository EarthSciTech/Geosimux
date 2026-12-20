"""NumPy interface return map: closed-form checks of each branch."""

import numpy as np
import pytest

from geosimux.fractures.interface import OPEN, SLIP, STICK, InterfaceLaw, return_map_numpy

N = np.array([[0.0, 0.0, 1.0]])
Z3, Z1 = np.zeros((1, 3)), np.zeros(1)


def _map(law, jump, sp=Z3, gd=Z1, kappa=Z1, t0=Z3, dt=1.0):
    return return_map_numpy(law, np.atleast_2d(jump), N, sp, gd, kappa, t0, dt)


def test_stick_is_linear_elastic():
    law = InterfaceLaw(kn=1e11, kt=5e10, friction=0.6)
    out = _map(law, [1e-5, 0.0, -1e-4])  # σ′_N = 10 MPa, τ = 0.5 MPa
    assert out["mode"][0] == STICK
    assert out["sigma_n"][0] == pytest.approx(1e7)
    np.testing.assert_allclose(out["t_eff"][0], [5e5, 0.0, -1e7])


def test_slip_satisfies_coulomb_and_dissipates():
    law = InterfaceLaw(kn=1e11, kt=5e10, friction=0.6, tan_dilation=0.2)
    out = _map(law, [2e-3, 0.0, -1e-4])
    assert out["mode"][0] == SLIP
    tau = np.linalg.norm(out["tau"][0])
    assert tau == pytest.approx(law.friction * out["sigma_n"][0], rel=1e-12)
    dlam = out["dlam"][0]
    assert out["gd"][0] == pytest.approx(law.tan_dilation * dlam)
    # plastic dissipation Δλ (|τ| − σ′_N tanψ) ≥ 0 (tanψ ≤ μ)
    assert dlam * (tau - out["sigma_n"][0] * law.tan_dilation) >= 0.0


def test_tension_opens_and_unloads_shear_spring():
    law = InterfaceLaw(kn=1e11, kt=5e10, friction=0.6)
    out = _map(law, [3e-5, 0.0, 1e-5])
    assert out["mode"][0] == OPEN
    np.testing.assert_array_equal(out["t_eff"][0], 0.0)
    np.testing.assert_allclose(out["sp"][0], [3e-5, 0.0, 0.0])  # s + τ₀/k_t with τ₀ = 0


def test_stress_free_closed_interface_is_stick():
    out = _map(InterfaceLaw(kn=1e11, kt=5e10, friction=0.6), [0.0, 0.0, 0.0])
    assert out["mode"][0] == STICK


def test_dilatant_slip_from_tensile_trial_state_stays_in_contact():
    """item 1: a large dilatant slip increment turns a tensile trial normal stress
    into compressive contact; the state is contact-slip, not open (found while designing F-10)."""
    law = InterfaceLaw(kn=1e11, kt=5e10, friction=0.6, tan_dilation=0.1)
    out = _map(law, [1e-3, 0.0, 2e-5])  # σ′_N^tr = −2 MPa, |τ^tr| = 50 MPa
    assert out["mode"][0] == SLIP
    assert out["sigma_n"][0] > 0.0
    tau = np.linalg.norm(out["tau"][0])
    assert tau == pytest.approx(law.friction * out["sigma_n"][0], rel=1e-12)
    # the same normal opening without shear opens the interface
    assert _map(law, [0.0, 0.0, 2e-5])["mode"][0] == OPEN
    # and without dilation the rule reduces to the trial test
    assert _map(InterfaceLaw(kn=1e11, kt=5e10, friction=0.6), [1e-3, 0.0, 2e-5])["mode"][0] == OPEN


def test_viscous_slip_rate_is_overstress_over_viscosity():
    eta, dt = 2e15, 1e4
    law = InterfaceLaw(kn=1e11, kt=5e10, friction=0.6, viscosity=eta)
    out = _map(law, [1e-3, 0.0, -1e-4], dt=dt)
    tau = np.linalg.norm(out["tau"][0])
    f = tau - law.friction * out["sigma_n"][0]
    assert out["dlam"][0] / dt == pytest.approx(f / eta, rel=1e-12)


def test_dilation_stops_at_max_dilation_slip():
    law = InterfaceLaw(kn=1e11, kt=5e10, friction=0.6, tan_dilation=0.1, max_dilation_slip=1e-4)
    out = _map(law, [2e-3, 0.0, -1e-4], kappa=np.array([1e-4]), gd=np.array([1e-5]))
    assert out["mode"][0] == SLIP
    assert out["gd"][0] == pytest.approx(1e-5)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"kn": 0.0, "kt": 1.0, "friction": 0.5},
        {"kn": 1.0, "kt": 1.0, "friction": 0.5, "tan_dilation": 0.6},
        {"kn": 1.0, "kt": 1.0, "friction": 0.5, "viscosity": -1.0},
        {"kn": 1.0, "kt": 1.0, "friction": -0.1},
    ],
)
def test_invalid_parameters_rejected(kwargs):
    with pytest.raises(ValueError):
        InterfaceLaw(**kwargs)
