"""Independent checks of the B-06 and B-11 references."""

import math

import numpy as np
import pytest

from geosimux.verification import analytical as an

G, NU, A, SIG = 2.0e9, 0.25, 1.0, -10.0e6


def _u_cart(x: float, y: float) -> tuple[float, float]:
    r, th = math.hypot(x, y), math.atan2(y, x)
    ur, ut = an.kirsch_displacement_polar(r, th, SIG, A, G, NU)
    return (
        float(ur * math.cos(th) - ut * math.sin(th)),
        float(ur * math.sin(th) + ut * math.cos(th)),
    )


def test_kirsch_displacement_reproduces_the_stress_through_hooke():
    lam = 2.0 * G * NU / (1.0 - 2.0 * NU)
    rng = np.random.default_rng(0)
    h = 1e-5
    worst = 0.0
    for _ in range(50):
        r, th = 1.0 + 3.0 * rng.random(), 0.5 * math.pi * rng.random()
        x, y = r * math.cos(th), r * math.sin(th)
        uxp, uyp = _u_cart(x + h, y)
        uxm, uym = _u_cart(x - h, y)
        uxq, uyq = _u_cart(x, y + h)
        uxn, uyn = _u_cart(x, y - h)
        exx, eyy = (uxp - uxm) / (2 * h), (uyq - uyn) / (2 * h)
        exy = 0.5 * ((uxq - uxn) / (2 * h) + (uyp - uym) / (2 * h))
        ref = an.kirsch_stress_cartesian(x, y, SIG, A)
        got = (lam * (exx + eyy) + 2 * G * exx, lam * (exx + eyy) + 2 * G * eyy, 2 * G * exy)
        worst = max(worst, *(abs(g - float(e)) / abs(SIG) for g, e in zip(got, ref, strict=True)))
    assert worst < 1e-6


def test_kirsch_limits():
    _, stt, _ = an.kirsch_stress_polar(A, 0.5 * math.pi, SIG, A)
    assert float(stt) == pytest.approx(3.0 * SIG, rel=1e-14)
    srr, _, srt = an.kirsch_stress_polar(A, 0.3, SIG, A)  # traction-free wall
    assert abs(float(srr)) < 1e-6 and abs(float(srt)) < 1e-6
    sxx, syy, sxy = an.kirsch_stress_cartesian(1e4, 2e4, SIG, A)  # far field
    assert float(sxx) == pytest.approx(SIG, rel=1e-6)
    assert abs(float(syy)) < 1e-6 * abs(SIG) and abs(float(sxy)) < 1e-6 * abs(SIG)


def _source(c_over_kt: float = 0.5) -> an.PointHeatSource:
    k, g, alpha, m = 6.0e9, 4.0e9, 0.8, 20.0e9
    k_v = k + 4.0 * g / 3.0
    s_c = 1.0 / m + alpha**2 / k_v
    kt = 1.6 / 2.5e6
    return an.PointHeatSource(
        K=k,
        G=g,
        alpha=alpha,
        M=m,
        mobility=c_over_kt * kt * s_c,
        beta_s=4.5e-5,
        beta_d=8.0e-5,
        rho_c=2.5e6,
        conductivity=1.6,
        power=50.0,
    )


@pytest.mark.parametrize("ratio", [0.5, 3.0])
def test_point_source_satisfies_its_equations(ratio):
    """Heat, mass (with ε_v eliminated) and the displacement–strain relation, by FD."""
    src = _source(ratio)
    r = np.array([0.3, 0.7, 1.4])
    t, hr, ht = 2.0e5, 1e-3, 1.0

    def lap_sph(fun, tt):
        g = lambda x: fun(x, tt)  # noqa: E731
        # ∇²f = f'' + 2f'/R = (R f)''/R
        return (g(r + hr) * (r + hr) - 2 * g(r) * r + g(r - hr) * (r - hr)) / (hr**2 * r)

    dT = (src.temperature(r, t + ht) - src.temperature(r, t - ht)) / (2 * ht)
    heat = src.rho_c * dT - src.conductivity * lap_sph(src.temperature, t)
    assert np.max(np.abs(heat)) <= 1e-5 * np.max(np.abs(src.rho_c * dT))
    dp = (src.pressure(r, t + ht) - src.pressure(r, t - ht)) / (2 * ht)
    mass = src.s_c * dp - src.mobility * lap_sph(src.pressure, t) - src.b * dT
    assert np.max(np.abs(mass)) <= 1e-5 * np.max(np.abs(src.s_c * dp))
    ur = lambda x: src.radial_displacement(x, t)  # noqa: E731
    div = ((r + hr) ** 2 * ur(r + hr) - (r - hr) ** 2 * ur(r - hr)) / (2 * hr * r**2)
    ev = src.volumetric_strain(r, t)
    assert np.max(np.abs(div - ev)) <= 1e-5 * np.max(np.abs(ev))  # FD truncation ~1e-6
