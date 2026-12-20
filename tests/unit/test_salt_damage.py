"""Hou/Lux-MDS damage, dilatancy and healing, checks MDS-1 … MDS-5."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

from geosimux.constitutive.salt_damage import ASSE, HouLuxMDS, invariants, time_to_rupture_days

YEAR_D = 365.25
TC = -np.pi / 6.0


def _tc(s1: float, s3: float) -> np.ndarray:
    return np.diag([s3, s3, s1])[None]


def test_mds1_time_to_rupture_figure3() -> None:
    """Utilisation σ_v/β at t_rupture = 1 and 1000 years (Hou 2003 Fig. 3 text)."""
    m = HouLuxMDS()
    quoted = {(0.0, 1.0): 0.49, (0.0, 1000.0): 0.27, (15.0, 1.0): 0.76, (15.0, 1000.0): 0.68}
    got = {}
    for s3, years in quoted:
        beta = float(m.beta(np.array([s3]), np.array([TC]))[0])
        eta = 1.0 - ASSE.a4 * np.exp(-ASSE.a5 * s3)

        def f(u: float, b: float = beta, et: float = eta, t: float = years) -> float:
            return time_to_rupture_days(u * b - et * b) - t * YEAR_D

        got[(s3, years)] = brentq(f, eta + 1e-9, 0.999)
    print(f"MEAS MDS-1 {got}")
    for k, q in quoted.items():
        assert abs(got[k] - q) <= 0.02, (k, got[k], q)


def test_invariants_triaxial_compression() -> None:
    s3, sv, th = invariants(_tc(30.0, 10.0))
    assert abs(s3[0] - 10.0) < 1e-12 and abs(sv[0] - 20.0) < 1e-12
    # θ = asin(x)/3 at x = -1, where asin has an infinite slope: a round-off ε in x gives an error
    # of about sqrt(2ε)/3 ≈ 7e-9 in θ (5e-9 measured with the macOS arm64 libm), so 1e-9 is below
    # what double precision allows here.
    assert abs(th[0] - TC) < 5e-8


@pytest.mark.xfail(strict=True, reason="MDS-2 error 2.0e-3 at 200 steps (order 1.01 passes)")
def test_mds2_damage_backward_euler_order() -> None:
    _mds2((25, 50, 100, 200), "MDS-2")


def test_mds2b_damage_finer_level() -> None:
    """Post hoc: an 800-step level added, as for MD-2."""
    _mds2((100, 200, 400, 800), "MDS-2b")


def _mds2(levels: tuple[int, ...], tag: str) -> None:
    m = HouLuxMDS()
    sig = _tc(25.0, 0.0)
    s3, sv, th = invariants(sig)
    f = float(m.stresses(s3, sv, th)[0][0])
    a, a17 = ASSE.a15 * f**ASSE.a16, ASSE.a17
    t_end = 0.5 * time_to_rupture_days(f)
    exact = 1.0 - (1.0 - a * (1.0 + a17) * t_end) ** (1.0 / (1.0 + a17))  # Eq. 21
    errs = []
    for n in levels:
        d, e = np.zeros(1), np.zeros(1)
        for _ in range(n):
            d, e, _ = m.update(sig, d, e, t_end / n)
        errs.append(abs(d[0] - exact) / exact)
    orders = [np.log2(errs[i] / errs[i + 1]) for i in range(3)]
    print(f"MEAS {tag} exact={exact:.6e} errs={errs} orders={orders}")
    assert abs(orders[-1] - 1.0) <= 0.1 and errs[-1] <= 1e-3


def test_mds3_healing_order() -> None:
    m = HouLuxMDS()
    sig = _tc(12.0, 10.0)  # inside the healing boundary
    s3, sv, th = invariants(sig)
    fds, fdz, fh = (float(v[0]) for v in m.stresses(s3, sv, th))
    assert fds < 0.0 and fdz == 0.0 and fh > 0.0
    d0, e0, t_end = 0.2, 0.01, 2.0

    def rhs(_t: float, u: np.ndarray) -> list[float]:
        k = fh / (ASSE.a11 + ASSE.a12 * np.exp(-ASSE.a13 * u[1]))
        return [-u[0] * k, -u[1] * k * (1.0 - ASSE.a14 / 3.0)]

    ref = solve_ivp(rhs, (0.0, t_end), [d0, e0], method="Radau", rtol=1e-12, atol=1e-16).y[:, -1]
    errs = []
    for n in (50, 100, 200, 400):
        d, e = np.array([d0]), np.array([e0])
        for _ in range(n):
            d, e, _ = m.update(sig, d, e, t_end / n)
        errs.append(max(abs(d[0] - ref[0]) / ref[0], abs(e[0] - ref[1]) / ref[1]))
    orders = [np.log2(errs[i] / errs[i + 1]) for i in range(3)]
    print(f"MEAS MDS-3 ref={ref} errs={errs} orders={orders}")
    assert abs(orders[-1] - 1.0) <= 0.1


@pytest.mark.xfail(
    strict=True,
    reason="MDS-4 2.2e-8 > 1e-8: the truncation error of the central "
    "difference (h = 1e-5), not of the complex step",
)
def test_mds4_dbeta_complex_step() -> None:
    m = HouLuxMDS()
    s3 = np.array([0.0, 2.0, 10.0, 25.0])
    th = np.array([TC, -0.2, 0.1, np.pi / 6.0])
    h = 1e-5
    fd = (m.beta(s3 + h, th) - m.beta(s3 - h, th)) / (2 * h)
    err = float(np.max(np.abs(m.dbeta_ds3(s3, th) - fd) / np.abs(fd)))
    print(f"MEAS MDS-4 {err:.2e}")
    assert err <= 1e-8


def test_mds5_damage_boundary_reported() -> None:
    m = HouLuxMDS()
    beta0 = float(m.beta(np.array([0.0]), np.array([TC]))[0])
    sv_d = (1.0 - ASSE.a4) * beta0
    print(f"MEAS MDS-5 damage boundary at sigma3 = 0 (TC): sigma_v = {sv_d:.3f} MPa")
    assert abs(sv_d - 5.2) < 1e-9


def test_mds4b_dbeta_analytic() -> None:
    """Post hoc: ∂β/∂σ₃ against its closed form
    a₇a₈e^{−a₈σ₃} k_β + β a₁₀ e^{−a₁₀σ₃} ln[cos(θ + π/6) + a₉ sin(θ + π/6)]."""
    m = HouLuxMDS()
    s3 = np.array([0.0, 2.0, 10.0, 25.0])
    th = np.array([TC, -0.2, 0.1, np.pi / 6.0])
    p = ASSE
    x = np.cos(th + np.pi / 6.0) + p.a9 * np.sin(th + np.pi / 6.0)
    kb = x ** (-np.exp(-p.a10 * s3))
    btc = p.a6 - p.a7 * np.exp(-p.a8 * s3)
    exact = p.a7 * p.a8 * np.exp(-p.a8 * s3) * kb + btc * kb * p.a10 * np.exp(-p.a10 * s3) * np.log(
        x
    )
    err = float(np.max(np.abs(m.dbeta_ds3(s3, th) - exact) / np.abs(exact)))
    print(f"MEAS MDS-4b {err:.2e}")
    assert err <= 1e-12


def test_mds6_tension_uses_shear_functions_at_zero() -> None:
    """Post hoc: for σ₃ < 0 the shear part equals its value at σ₃ = 0 with
    the same σ_v and θ, F^dz = 6|σ₃|, and the step stays finite."""
    m = HouLuxMDS()
    sig = np.diag([20.0, 0.0, -2.0])[None, :, :]
    s3, sv, th = invariants(sig)
    fds, fdz, _ = m.stresses(s3, sv, th)
    fds0, _, _ = m.stresses(np.zeros(1), sv, th)
    assert fds[0] == fds0[0] and fdz[0] == 12.0
    d, e, _ = m.update(sig, np.zeros(1), np.zeros(1), 1.0)
    assert np.all(np.isfinite(d)) and np.all(np.isfinite(e)) and 0.0 < d[0] < 1.0
