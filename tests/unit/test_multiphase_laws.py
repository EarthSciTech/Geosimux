"""Two-phase constitutive laws and Buckley–Leverett reference (U-B1 … U-B5)."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.integrate import quad

from geosimux.multiphase import BrooksCorey, SaturationLaw, VanGenuchten
from geosimux.multiphase.references import BuckleyLeverett, capillary_gravity_equilibrium

LAWS: list[SaturationLaw] = [
    BrooksCorey(1e4, 2.0, 0.1, 0.05),
    BrooksCorey(5e3, 0.5),
    BrooksCorey(2e4, 4.0, 0.2, 0.1),
    VanGenuchten(1e-4, 1.5, 0.1, 0.05),
    VanGenuchten(5e-5, 2.0),
    VanGenuchten(2e-4, 4.0, 0.2, 0.1),
]
IDS = [f"{type(L).__name__}-{i}" for i, L in enumerate(LAWS)]


def _functions(law: SaturationLaw):  # type: ignore[no-untyped-def]
    return (law.capillary_pressure, law.relperm_liquid, law.relperm_gas)


@pytest.mark.parametrize("law", LAWS, ids=IDS)
def test_u_b1_derivatives_and_c1(law: SaturationLaw) -> None:
    rng = np.random.default_rng(3)
    s = rng.uniform(0.0, 1.0, 4000)
    se, _ = law.effective_saturation(s)
    edges = np.array([0.0, law.eps, 1.0 - law.eps, 1.0])
    away = np.all(np.abs(se[:, None] - edges[None, :]) > 1e-4, axis=1) & (s > 1e-4) & (s < 1 - 1e-4)
    s = s[away]
    grid = np.linspace(0.0, 1.0, 2001)
    for fn in _functions(law):
        _, d = fn(s)
        h = 1e-7
        fd = (fn(s + h)[0] - fn(s - h)[0]) / (2 * h)
        slope_scale = np.max(np.abs(fn(grid)[1]))
        assert np.max(np.abs(d - fd) / np.maximum(np.abs(d), 1e-6 * slope_scale)) <= 1e-6
        vals = fn(grid)
        vsc, dsc = np.max(np.abs(vals[0])), np.max(np.abs(vals[1]))
        for e in edges:
            sb = law.s_lr + (1.0 - law.s_lr - law.s_gr) * e
            if 0.0 < sb < 1.0:
                vl, dl = fn(np.array([sb * (1 - 1e-15)]))
                vr, dr = fn(np.array([sb * (1 + 1e-15)]))
                assert abs(vl[0] - vr[0]) <= 1e-10 * vsc
                assert abs(dl[0] - dr[0]) <= 1e-10 * dsc


@pytest.mark.parametrize("law", LAWS, ids=IDS)
def test_u_b2_end_values_and_range(law: SaturationLaw) -> None:
    s_full, s_res = np.array([1.0 - law.s_gr]), np.array([law.s_lr])
    pc_end = law.p_e if isinstance(law, BrooksCorey) else 0.0
    assert law.capillary_pressure(s_full)[0][0] == pc_end
    assert law.relperm_liquid(s_full)[0][0] == 1.0
    assert law.relperm_gas(s_res)[0][0] == 1.0
    assert law.relperm_liquid(s_res)[0][0] == 0.0
    assert law.relperm_gas(s_full)[0][0] == 0.0
    g = np.linspace(-0.2, 1.2, 3001)  # includes clamped Newton iterates
    for k in (law.relperm_liquid(g)[0], law.relperm_gas(g)[0]):
        assert k.min() >= 0.0 and k.max() <= 1.0


@pytest.mark.parametrize(
    "law",
    LAWS
    + [BrooksCorey(1e4, lam) for lam in (0.5, 2.0, 4.0)]
    + [VanGenuchten(1e-4, n) for n in (1.5, 2.0, 4.0)],
)
def test_u_b3_monotone(law: SaturationLaw) -> None:
    s = np.linspace(0.0, 1.0, 20001)
    pc, kl, kg = (fn(s)[0] for fn in _functions(law))
    assert np.all(np.diff(pc) <= 0.0)
    assert np.all(np.diff(kl) >= 0.0)
    assert np.all(np.diff(kg) <= 0.0)


@pytest.mark.parametrize("law", LAWS, ids=IDS)
def test_u_b4_interfacial_energy(law: SaturationLaw) -> None:
    sl = np.array([0.0, 0.05, 0.2, 0.5, 0.9, 0.99, 1.0])
    u, du = law.interfacial_energy(sl)
    span = 1.0 - law.s_lr - law.s_gr
    breaks = sorted(
        {min(max(law.s_lr + span * b, 0.0), 1.0) for b in (0.0, law.eps, 1 - law.eps, 1.0)}
    )

    def pc(x: float) -> float:
        return float(law.capillary_pressure(np.array([x]))[0][0])

    ref = np.array(
        [
            quad(
                pc,
                a,
                1.0,
                limit=1000,
                epsabs=0.0,
                epsrel=1e-13,
                points=[p for p in breaks if a < p < 1.0],
            )[0]
            for a in sl
        ]
    )
    nz = ref != 0.0
    assert np.max(np.abs(u[nz] / ref[nz] - 1.0)) <= 1e-8
    assert np.all(u[~nz] == 0.0)
    assert np.array_equal(du, -law.capillary_pressure(sl)[0])


def test_u_b5_buckley_leverett() -> None:
    # classic quadratic mobilities: shock at 1/√2 (exact)
    bl = BuckleyLeverett(
        lambda s: s**2 / (s**2 + (1 - s) ** 2),
        0.0,
        1.0,
        1.0,
        1.0,
        derivative=lambda s: 2 * s * (1 - s) / (s**2 + (1 - s) ** 2) ** 2,
    )
    assert bl.s_shock == pytest.approx(1 / np.sqrt(2), abs=1e-14)
    assert abs(bl._tangent_gap(bl.s_shock)) <= 1e-12
    assert bl.injected_volume_balance(0.3) <= 1e-10
    # gas displacing brine with Brooks–Corey laws
    law = BrooksCorey(1e4, 2.0, 0.1, 0.05)
    mu_l, mu_g = 1e-3, 5e-5

    def f(sg):  # type: ignore[no-untyped-def]
        sl = 1 - np.asarray(sg)
        lg, ll = law.relperm_gas(sl)[0] / mu_g, law.relperm_liquid(sl)[0] / mu_l
        return lg / (lg + ll)

    def df(sg):  # type: ignore[no-untyped-def]
        sl = 1 - np.asarray(sg)
        kg, dkg = law.relperm_gas(sl)
        kl, dkl = law.relperm_liquid(sl)
        lg, ll = kg / mu_g, kl / mu_l
        return (-dkg / mu_g * ll + lg * dkl / mu_l) / (lg + ll) ** 2

    bl2 = BuckleyLeverett(f, 0.0, 0.9, 1e-5, 0.2, derivative=df)
    assert abs(bl2._tangent_gap(bl2.s_shock)) <= 1e-12
    assert bl2.injected_volume_balance(1e4) <= 1e-10
    x = np.linspace(0.0, 2.0 * bl2.shock_position(1e4), 401)
    s = bl2.saturation(x, 1e4)
    assert np.all(np.diff(s) <= 1e-14)  # non-increasing profile


def test_reference_rejects_unsuitable_curves() -> None:
    with pytest.raises(ValueError):
        BuckleyLeverett(lambda s: 1.0 - s, 0.0, 1.0, 1.0, 1.0)


def test_capillary_gravity_profile() -> None:
    law = BrooksCorey(1e4, 2.0)

    def inverse(pc: np.ndarray) -> np.ndarray:  # S_l = (p_c/p_e)^(−λ) above entry
        return np.where(pc <= law.p_e, 1.0, (np.maximum(pc, law.p_e) / law.p_e) ** (-law.lam))

    z = np.linspace(0.0, 10.0, 11)
    s = capillary_gravity_equilibrium(z, 2.0, 1000.0, 200.0, 9.81, inverse)
    pc = law.capillary_pressure(s)[0]
    above = (1000.0 - 200.0) * 9.81 * (z - 2.0) > law.p_e
    assert np.allclose(pc[above], (800.0 * 9.81 * (z - 2.0))[above], rtol=1e-12)
    assert np.all(s[~above] == 1.0)


# ---------------------------------------------------------------------- McWhorter–Sunada (MP-B2)
MS_TABLE1 = {  # McWhorter & Sunada (1990), Table 1: (A_n, S_0), Parker et al. m = 0.5, S_i = 0
    2.0: [(0.850, 0.9999), (0.703, 0.9995), (0.534, 0.9900), (0.395, 0.9500), (0.308, 0.9000),
          (0.138, 0.7000), (0.058, 0.5000), (0.011, 0.2500)],
    50.0: [(0.709, 0.9999), (0.629, 0.9995), (0.516, 0.9900), (0.392, 0.9500), (0.307, 0.9000),
           (0.138, 0.7000), (0.058, 0.5000), (0.011, 0.2500)],
}  # fmt: skip


def _ms(ratio: float, s0: float, unidirectional: bool = True, n: int = 8000):  # type: ignore[no-untyped-def]
    from geosimux.multiphase.references import McWhorterSunada

    law = VanGenuchten(1e-4, 2.0, eps=1e-9)  # P_0 = 1e4 Pa, m = 0.5
    return McWhorterSunada(law, ratio * 1e-3, 1e-3, 0.0, s0, 1e-12, 0.3, unidirectional, n=n)


def _bvp_an(ms, s0: float, p0: float = 1e4) -> float:  # type: ignore[no-untyped-def]
    """Independent check: their Eq. 15 as a boundary-value problem with A as unknown
    parameter (SciPy solve_bvp), F(S_i) = 0, F(S_0) = 1, F′(S_0) = 0."""
    from scipy.integrate import solve_bvp

    d0 = ms.k * p0 / ms.mu_w
    r, fi = ms.r, ms.f_i

    def rhs(x, y, p):  # type: ignore[no-untyped-def]
        sw = s0 * x
        fn = (ms._f(sw) - fi) * r / (1.0 - fi * r)
        dn = ms._diffusivity(sw) / d0
        return np.vstack([y[1], -p[0] * s0**2 * dn / np.maximum(y[0] - fn, 1e-14)])

    def bc(ya, yb, p):  # type: ignore[no-untyped-def]
        return np.array([ya[0], yb[0] - 1.0, yb[1]])

    x = 0.5 * (1.0 - np.cos(np.pi * np.linspace(0.0, 1.0, 2001)))
    f0 = np.interp(x, ms.s, ms.F)
    an = ms.normalised_injection_parameter(p0)
    sol = solve_bvp(rhs, bc, x, np.vstack([f0, np.gradient(f0, x)]), p=[1.0 / an**2], tol=1e-8,
                    max_nodes=200000)  # fmt: skip
    assert sol.success
    return float(sol.p[0] ** -0.5)


@pytest.mark.parametrize("ratio", [2.0, 50.0])
def test_u_b6_mcwhorter_sunada_unidirectional(ratio: float) -> None:
    for an_table, s0 in MS_TABLE1[ratio]:
        ms = _ms(ratio, s0)
        an = ms.normalised_injection_parameter(1e4)
        assert abs(_bvp_an(ms, s0) / an - 1.0) <= 1e-6  # independent algorithm
        assert abs(_ms(ratio, s0, n=2000).normalised_injection_parameter(1e4) / an - 1) <= 1e-5
        if s0 <= 0.99 and not (ratio == 50.0 and s0 == 0.95):
            assert abs(an - an_table) <= 1e-3  # published values


def test_u_b6_mcwhorter_sunada_countercurrent_profile() -> None:
    ms = _ms(2.0, 0.9, unidirectional=False)
    # f_i = 0 here, so A_n = A (2/(φ D_0))^½ for R = 0 as well
    assert abs(_bvp_an(ms, 0.9) / ms.normalised_injection_parameter(1e4) - 1.0) <= 1e-6
    t = 3600.0
    x = ms.position(t)
    assert np.all(np.diff(x) <= 1e-15 * x.max())  # x decreases with S_w
    # wetting volume in the column equals the inflow 2 A t^½ (their Eq. 5a with Eq. 10)
    vol = ms.phi * float(np.trapezoid(ms.sw - ms.s_i, -x))
    assert vol == pytest.approx(ms.wetting_inflow(t), rel=1e-6)
