import numpy as np
import pytest
from scipy.integrate import solve_ivp

from geosimux.verification import analytical as an


def test_linear_hardening_solution_solves_its_ode():
    A, h, q = 1e-8, 2e9, 10e6
    sol = solve_ivp(
        lambda t, g: [A * (q - h * g[0]) / 1e6], [0, 5e5], [0.0], rtol=1e-12, atol=1e-16
    )
    assert an.linear_hardening_gamma(5e5, A, h, q) == pytest.approx(sol.y[0, -1], rel=1e-9)


def test_multiplicative_hardening_solution_and_asymptotic_exponent():
    A, n, c, r0, q = 1e-8, 1.0, 9.0, 1e-6, 10e6
    sol = solve_ivp(
        lambda t, g: [A * (q / 1e6) ** n * ((r0 + g[0]) / r0) ** (-c)],
        [0, 1e6],
        [0.0],
        rtol=1e-11,
        atol=1e-18,
        method="LSODA",
    )
    assert an.multiplicative_hardening_gamma(1e6, A, n, c, r0, q) == pytest.approx(
        sol.y[0, -1], rel=1e-8
    )
    g1, g2 = an.multiplicative_hardening_gamma([1e17, 1e18], A, n, c, r0, q)
    assert np.log(g2 / g1) / np.log(10.0) == pytest.approx(1 / (c + 1), abs=3e-3)


def test_relaxation_solution_solves_its_ode():
    G, A, n, q0 = 8e9, 1e-9, 3.0, 2e7
    sol = solve_ivp(
        lambda t, q: [-3 * G * A * (q[0] / 1e6) ** n], [0, 100.0], [q0], rtol=1e-12, atol=1e-6
    )
    assert an.norton_relaxation_q(100.0, q0, G, A, n) == pytest.approx(sol.y[0, -1], rel=1e-8)


def test_linear_kinematic_reverse_creep_is_negative_after_large_drop():
    x1 = float(an.linear_kinematic_back_stress(1e9, 10e6, 1e-8, 5e9))
    assert x1 == pytest.approx(10e6, rel=1e-6)
    assert an.linear_kinematic_reverse_strain(1e12, 2e6, x1, 1e-8, 5e9) == pytest.approx(
        (2e6 - x1) / 5e9
    )


def test_static_recovery_time_constant():
    assert an.static_recovery(100.0, 5e6, 1e6, 100.0) == pytest.approx(1e6 + 4e6 / np.e)


def test_terzaghi_limits():
    z = np.linspace(0.0, 10.0, 11)
    # early time: diffusion length 2*sqrt(c_v t) = 0.2 m, well inside the first node spacing.
    # t is not taken smaller: a truncated Fourier series cannot resolve a sharper layer.
    p_early = an.terzaghi_pressure(z, 1e-2, p0=1.0, height=10.0, c_v=1.0)
    assert p_early[0] == 0.0 and np.allclose(p_early[2:], 1.0, atol=1e-6)
    assert np.all(an.terzaghi_pressure(z, 1e4, 1.0, 10.0, 1.0) < 1e-10)


def test_mandel_coefficients_agree_with_generalised_consolidation():
    K, G, alpha, M = 10e9, 6e9, 0.75, 13e9
    pars = an.biot_undrained_parameters(K, G, alpha, M)
    c1 = an.consolidation_coefficient(1e-16, M, alpha, K + 4 * G / 3)
    c2 = an.mandel_consolidation_coefficient(1e-16, G, pars["B"], pars["nu"], pars["nu_u"])
    assert c1 == pytest.approx(c2, rel=1e-12)


def test_mandel_initial_value_and_cryer_overshoot():
    pars = an.biot_undrained_parameters(10e9, 6e9, 0.75, 13e9)
    B, nu, nu_u = pars["B"], pars["nu"], pars["nu_u"]
    a, F = 1.0, 1e6
    p0 = F * B * (1 + nu_u) / (3 * a)
    x = np.linspace(0.0, 0.99, 12)
    # the series at very small t must reproduce the uniform undrained pressure away from x = a
    assert np.allclose(
        an.mandel_pressure(x[:6], 1e-7, F, a, B, nu, nu_u, c=1.0, n_roots=2000), p0, rtol=2e-3
    )
    # Mandel–Cryer effect: centre pressure first rises above p0, then decays
    t = np.logspace(-3, 0.5, 40)
    centre = np.array([an.mandel_pressure([0.0], ti, F, a, B, nu, nu_u, c=1.0)[0] for ti in t])
    assert centre.max() > p0 * 1.001
    assert centre[-1] < 0.5 * p0
    assert np.allclose(an.mandel_pressure([a], 0.1, F, a, B, nu, nu_u, c=1.0), 0.0, atol=1e-6 * p0)


def test_lame_solution_satisfies_boundary_conditions_and_plane_strain():
    P, a, b, G, nu = 10e6, 1.0, 4.0, 6e9, 0.25
    A, B = an.lame_coefficients(P, a, b)
    assert A - B / a**2 == pytest.approx(-P)
    assert A - B / b**2 == pytest.approx(0.0, abs=1e-6 * P)
    # ε_rr = du/dr and ε_θθ = u/r must match plane-strain Hooke's law for (σ_rr, σ_θθ)
    r, h = np.linspace(1.1, 3.9, 9), 1e-6
    u = an.lame_radial_displacement(r, P, a, b, G, nu)
    du = (
        an.lame_radial_displacement(r + h, P, a, b, G, nu)
        - an.lame_radial_displacement(r - h, P, a, b, G, nu)
    ) / (2 * h)
    s_rr, s_tt = A - B / r**2, an.lame_hoop_stress(r, P, a, b)
    assert np.allclose(du, (s_rr - nu * (s_rr + s_tt)) / (2 * G), rtol=1e-7)
    assert np.allclose(u / r, (s_tt - nu * (s_rr + s_tt)) / (2 * G), rtol=1e-10)


def test_slab_temperature_limits_and_equivalence_with_terzaghi_series():
    L, kappa, Ti, Ts = 1.0, 1e-6, 293.15, 303.15
    x = np.linspace(0.0, L, 11)
    t = 0.05 * L**2 / kappa
    T = an.slab_temperature(x, t, Ti, Ts, L, kappa)
    assert T[0] == pytest.approx(Ts)
    assert np.allclose(T - Ts, an.terzaghi_pressure(x, t, Ti - Ts, L, kappa))
    # late time: the whole slab approaches T_s
    assert np.allclose(an.slab_temperature(x, 20 * L**2 / kappa, Ti, Ts, L, kappa), Ts, atol=1e-6)


def test_mandel_reduced_system_matches_the_series_and_the_undrained_start():
    """Independent second reference for B-09: reduced 1D system vs series."""
    K, G, alpha, M, kappa = 10e9, 6e9, 0.75, 1.62e10, 1e-16
    und = an.biot_undrained_parameters(K, G, alpha, M)
    c = an.mandel_consolidation_coefficient(kappa, G, und["B"], und["nu"], und["nu_u"])
    a, s0 = 1.0, 1e6
    p0 = und["B"] * (1 + und["nu_u"]) * s0 / 3
    x = np.linspace(0.0, a, 101)
    times = np.array([1e-12, 0.01, 0.1, 1.0]) * a**2 / c
    reduced = an.mandel_reduced_pressure(x, times, s0, a, K, G, alpha, M, kappa, 1000)
    # undrained start: the Galerkin projection of the jump at x = a perturbs it by O(h)
    assert reduced[0, :90] == pytest.approx(np.full(90, p0), rel=1e-4)
    for k, t in enumerate(times[1:], start=1):
        series = an.mandel_pressure(x, t, s0 * a, a, und["B"], und["nu"], und["nu_u"], c)
        assert np.max(np.abs(series - reduced[k])) / p0 < 1e-5
    # Mandel–Cryer: the centre pressure first rises above p0
    early = an.mandel_reduced_pressure([0.0], 0.02 * a**2 / c, s0, a, K, G, alpha, M, kappa, 1000)
    assert early[0, 0] > p0


# ----------------------------------------------------------------------------- 3D
def test_lame_sphere_satisfies_traction_conditions():
    K, G, P, a, b = 10e9, 6e9, 10e6, 1.0, 2.0
    h = 1e-6

    def sigma_rr(r):
        u = an.lame_sphere_radial_displacement(r, P, a, b, K, G)
        du = (
            an.lame_sphere_radial_displacement(r + h, P, a, b, K, G)
            - an.lame_sphere_radial_displacement(r - h, P, a, b, K, G)
        ) / (2 * h)
        lam = K - 2 * G / 3
        return lam * (du + 2 * u / r) + 2 * G * du

    def sigma_tt(r):
        u = an.lame_sphere_radial_displacement(r, P, a, b, K, G)
        du = (
            an.lame_sphere_radial_displacement(r + h, P, a, b, K, G)
            - an.lame_sphere_radial_displacement(r - h, P, a, b, K, G)
        ) / (2 * h)
        lam = K - 2 * G / 3
        return lam * (du + 2 * u / r) + 2 * G * u / r

    assert sigma_rr(a) == pytest.approx(-P, rel=1e-6)
    assert sigma_rr(b) == pytest.approx(0.0, abs=1e-6 * P)
    for r in (1.0, 1.3, 2.0):
        assert sigma_tt(r) == pytest.approx(an.lame_sphere_hoop_stress(r, P, a, b), rel=1e-6)
    assert an.lame_sphere_hoop_stress(a, P, a, b) == pytest.approx(P * (2 + 8) / (2 * 7))


def test_cube_mode_solves_the_heat_equation():
    kappa, h, dt = 1e-6, 1e-4, 1.0
    x = np.array([[0.3], [0.6], [0.45]])

    def T(xx, t):
        return an.cube_mode_temperature(xx, t, 293.15, 10.0, kappa)[0]

    lap = sum(
        (T(x + h * e[:, None], 5.0) - 2 * T(x, 5.0) + T(x - h * e[:, None], 5.0)) / h**2
        for e in np.eye(3)
    )
    dTdt = (T(x, 5.0 + dt) - T(x, 5.0 - dt)) / (2 * dt)
    assert dTdt == pytest.approx(kappa * lap, rel=1e-5)
    face = np.array([[0.0, 1.0], [0.5, 0.2], [0.7, 0.9]])
    assert np.allclose(an.cube_mode_temperature(face, 3.0, 293.15, 10.0, kappa), 293.15)


def test_cryer_reduced_system_undrained_start_overshoot_and_decay():
    K, G, alpha, M, mob = 10e9, 6e9, 0.75, 16e9, 1e-16
    sigma0, a = 1e6, 1.0
    und = an.biot_undrained_parameters(K, G, alpha, M)
    p0 = an.cryer_undrained_pressure(sigma0, K, G, alpha, M)
    assert p0 == pytest.approx(und["B"] * sigma0, rel=1e-12)
    Mc = K + 4 * G / 3
    c = an.consolidation_coefficient(mob, M, alpha, Mc)
    times = np.array([0.0, 0.04, 2.0]) / c
    p = an.cryer_reduced_pressure(np.array([0.0, 1.0]), times, sigma0, a, K, G, alpha, M, mob, 400)
    assert p[0, 0] == pytest.approx(p0, rel=2e-3)  # undrained start (Galerkin projection)
    assert np.all(p[:, 1] == 0.0)  # drained surface
    assert p[1, 0] > 1.05 * p0  # Mandel–Cryer overshoot
    assert p[2, 0] < 1e-3 * p0  # drained in the long run
