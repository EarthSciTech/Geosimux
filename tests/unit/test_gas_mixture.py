"""M-1, M-3: consistency of the Peng–Robinson gas mixture and of its stability test.

These tests check identities of the model (fugacity–Gibbs consistency, enthalpy departure,
derivatives, Joule–Thomson coefficient, dew point by two algorithms), which hold for any
constants. They use **illustrative constants** (``_illustrative_data``), not the CoolProp data
of ``fluids/data/shale_components.json``; no result of these tests is a property value.
M-2 (accuracy against CoolProp) is in ``test_gas_mixture_reference.py``.
"""

from __future__ import annotations

import numpy as np
import pytest

from geosimux.fluids.constants import GAS_CONSTANT
from geosimux.fluids.gas_mixture import SQRT2, BinaryGas, ComponentData, PengRobinsonMixture

NAMES = ("CH4", "C2H6", "C3H8", "nC4H10", "N2", "CO2")


def _illustrative_data(shift: bool = True) -> ComponentData:
    """Rounded literature-like constants, for identity tests only (not model data)."""
    tc = np.array([190.56, 305.32, 369.83, 425.12, 126.2, 304.13])
    pc = np.array([4.599, 4.872, 4.248, 3.796, 3.396, 7.377]) * 1e6
    om = np.array([0.0114, 0.0995, 0.1523, 0.2002, 0.0372, 0.2239])
    mm = np.array([16.043, 30.069, 44.097, 58.122, 28.013, 44.010]) * 1e-3
    vc = np.array([98.6, 145.5, 200.0, 255.0, 89.2, 94.0]) * 1e-6
    cp = np.array(
        [
            [19.25, 5.213e-2, 1.197e-5, -1.132e-8],
            [5.409, 1.781e-1, -6.938e-5, 8.713e-9],
            [-4.224, 3.063e-1, -1.586e-4, 3.215e-8],
            [9.487, 3.313e-1, -1.108e-4, -2.822e-9],
            [31.15, -1.357e-2, 2.680e-5, -1.168e-8],
            [19.80, 7.344e-2, -5.602e-5, 1.715e-8],
        ]
    )
    c = np.array([-4.0, -5.5, -6.0, -7.0, -3.0, -1.5]) * 1e-6 if shift else np.zeros(6)
    k = np.zeros((6, 6))
    k[5, :4] = k[:4, 5] = [0.10, 0.13, 0.13, 0.13]
    k[4, :4] = k[:4, 4] = [0.03, 0.05, 0.08, 0.08]
    return ComponentData(NAMES, tc, pc, om, mm, vc, cp, c, k)


RICH = {"CH4": 0.60, "C2H6": 0.20, "C3H8": 0.12, "nC4H10": 0.08}


@pytest.fixture(scope="module")
def gas() -> BinaryGas:
    return BinaryGas({"CH4": 1.0}, {"CO2": 0.7, "C2H6": 0.2, "N2": 0.1}, _illustrative_data())


STATES = [(5e6, 330.0, 0.0), (20e6, 360.0, 0.3), (45e6, 400.0, 0.7), (70e6, 420.0, 1.0)]


@pytest.mark.parametrize("p,t,w", STATES)
def test_m1a_fugacity_gibbs_consistency(gas: BinaryGas, p: float, t: float, w: float) -> None:
    eos = gas.eos
    pa, ta = np.array([p]), np.array([t])
    x = gas.mole_fractions(np.array([w]))
    a, _, b, _ = eos.mixture_parameters(ta, x)
    rt = GAS_CONSTANT * t
    aa, bb = a * p / rt**2, b * p / rt
    z = eos.z_factor(pa, ta, x)
    ln_phi_mix = (
        z
        - 1.0
        - np.log(z - bb)
        - aa / (2.0 * SQRT2 * bb) * np.log((z + (1.0 + SQRT2) * bb) / (z + (1.0 - SQRT2) * bb))
        - p * float(eos.data.shift @ x[:, 0]) / rt
    )
    lhs = float(np.sum(x[:, 0] * eos.ln_phi(pa, ta, x)[:, 0]))
    assert abs(lhs - float(ln_phi_mix[0])) <= 1e-12


@pytest.mark.parametrize("p,t,w", STATES)
def test_m1b_departure_enthalpy_integral(gas: BinaryGas, p: float, t: float, w: float) -> None:
    eos = gas.eos
    x1 = gas.mole_fractions(np.array([w]))
    nodes, weights = np.polynomial.legendre.leggauss(400)
    pp = 0.5 * p * (nodes + 1.0)
    x = np.repeat(x1, pp.size, axis=1)
    tt = np.full(pp.size, t)
    ht = 1e-20 * t
    vc = eos.molar_volume(pp.astype(complex), tt + 1j * ht, x.astype(complex))
    v, dvdt = np.real(vc), np.imag(vc) / ht
    integral = 0.5 * p * float(np.sum(weights * (v - t * dvdt)))
    h_dep = float(eos.departure_enthalpy(np.array([p]), np.array([t]), x1)[0])
    assert abs(integral - h_dep) <= 1e-6 * abs(h_dep)


@pytest.mark.parametrize("name", ["density", "enthalpy", "viscosity"])
@pytest.mark.parametrize("p,t,w", [*STATES[:3], (70e6, 420.0, 0.95)])
def test_m1c_derivatives_vs_central_differences(
    gas: BinaryGas, name: str, p: float, t: float, w: float
) -> None:
    v = gas.evaluate(name, p, t, w)

    def f(pp: float, tt: float, ww: float) -> float:
        return float(gas.evaluate(name, pp, tt, ww).value[0])

    hp, ht, hw = 1e-5 * p, 1e-5 * t, 1e-5
    fd = {
        "dp": (f(p + hp, t, w) - f(p - hp, t, w)) / (2 * hp),
        "dt": (f(p, t + ht, w) - f(p, t - ht, w)) / (2 * ht),
        "dw": (f(p, t, w + hw) - f(p, t, w - hw)) / (2 * hw),
    }
    scale = {"dp": abs(v.value[0]) / p, "dt": abs(v.value[0]) / t, "dw": abs(v.value[0])}
    if name == "enthalpy":  # h is relative to T_REF; scale by c_p-like magnitudes
        scale = {"dp": abs(v.dp[0]) + 1e-12, "dt": abs(v.dt[0]), "dw": abs(v.dw[0]) + 1.0}
    for k, d in fd.items():
        cs = float(getattr(v, k)[0])
        assert abs(cs - d) <= 1e-6 * max(scale[k], abs(cs)), (k, cs, d)


@pytest.mark.parametrize("p,t,w", STATES)
def test_m1d_joule_thomson_isenthalpic_step(gas: BinaryGas, p: float, t: float, w: float) -> None:
    mu = float(gas.joule_thomson(p, t, w)[0])
    h0 = float(gas.evaluate("enthalpy", p, t, w).value[0])
    dp = 1e-4 * p

    def t_at(pp: float) -> float:
        tt = t
        for _ in range(30):
            v = gas.evaluate("enthalpy", pp, tt, w)
            step = (float(v.value[0]) - h0) / float(v.dt[0])
            tt -= step
            if abs(step) < 1e-13 * t:
                break
        return tt

    fd = (t_at(p + dp) - t_at(p - dp)) / (2 * dp)
    assert abs(fd - mu) <= 1e-4 * abs(mu)


def _flash_lnk(eos: PengRobinsonMixture, z: np.ndarray, t: float, p: float) -> np.ndarray:
    """ln K from a two-phase Rachford–Rice flash (successive substitution, inside the envelope)."""
    pa, ta = np.array([p]), np.array([t])
    k = eos.wilson_k(pa, ta)[:, 0]
    for _ in range(20000):
        lo, hi = 1.0 / (1.0 - k.max()) + 1e-12, 1.0 / (1.0 - k.min()) - 1e-12
        for _ in range(200):  # bisection on the Rachford–Rice function for the vapour fraction
            v = 0.5 * (lo + hi)
            f = np.sum(z * (k - 1.0) / (1.0 + v * (k - 1.0)))
            lo, hi = (v, hi) if f > 0 else (lo, v)
        x = z / (1.0 + v * (k - 1.0))
        y = k * x
        k_new = np.exp(
            eos.ln_phi(pa, ta, (x / x.sum())[:, None], "liquid")[:, 0]
            - eos.ln_phi(pa, ta, (y / y.sum())[:, None], "gas")[:, 0]
        )
        if np.max(np.abs(np.log(k_new / k))) < 1e-12:
            return np.log(k_new)
        k = k_new
    return np.log(k)


def _dew_point_independent(eos: PengRobinsonMixture, z: np.ndarray, t: float, p0: float) -> float:
    """PR dew point by Newton on (ln Kᵢ, ln p), independent of the tangent-plane test.

    Equations: ln Kᵢ − ln φᵢᴸ(y) + ln φᵢⱽ(z) = 0 (Kᵢ = φᵢᴸ/φᵢⱽ) with yᵢ = zᵢ/Kᵢ, and
    Σ zᵢ/Kᵢ − 1 = 0; start from a flash inside the envelope; Jacobian by central
    differences; the solution must be non-trivial.
    """
    ta = np.array([t])
    n = z.size

    def res(u: np.ndarray) -> np.ndarray:
        lnk, lnp = u[:n], u[n]
        pa = np.array([np.exp(lnp)])
        y = z / np.exp(lnk)
        r = np.empty(n + 1)
        r[:n] = (
            lnk
            - eos.ln_phi(pa, ta, (y / y.sum())[:, None], "liquid")[:, 0]
            + eos.ln_phi(pa, ta, z[:, None], "gas")[:, 0]
        )
        r[n] = y.sum() - 1.0
        return r

    u = np.concatenate([_flash_lnk(eos, z, t, p0), [np.log(p0)]])
    for _ in range(100):
        r = res(u)
        jac = np.empty((n + 1, n + 1))
        for k in range(n + 1):
            e = np.zeros(n + 1)
            e[k] = 1e-6
            jac[:, k] = (res(u + e) - res(u - e)) / 2e-6
        du = np.linalg.solve(jac, -r)
        du[n] = np.clip(du[n], -0.02, 0.02)  # stay on the branch (upper vs lower dew point)
        u = u + np.clip(du, -0.5, 0.5)
        if np.max(np.abs(du)) < 1e-12:
            break
    assert np.max(np.abs(u[:n])) > 1e-3, "trivial solution"
    return float(np.exp(u[n]))


@pytest.mark.parametrize("t", [300.0, 310.0])
def test_m3_dew_point_two_algorithms(t: float) -> None:
    """Upper (retrograde) dew point of the rich test gas: tangent-plane bisection vs Newton.

    Post hoc: first run at 250 K, where the upper dew point lies next to the
    mixture critical point (K ≈ 1) and the independent solver reaches the trivial solution;
    moved to 300 and 310 K, away from the critical region.
    """
    data = _illustrative_data()
    eos = PengRobinsonMixture(data)
    z = data.composition(RICH)
    ps = np.linspace(1e6, 15e6, 57)
    unstable = [p for p in ps if not eos.stability(p, t, z)[0]]
    p_lo = max(unstable)
    p_hi = p_lo + ps[1] - ps[0]
    assert eos.stability(p_hi, t, z)[0]
    for _ in range(60):
        pm = 0.5 * (p_lo + p_hi)
        if eos.stability(pm, t, z)[0]:
            p_hi = pm
        else:
            p_lo = pm
    p_tpd = 0.5 * (p_lo + p_hi)
    # start near the upper dew point; the converged root is set by the equations
    p_ss = _dew_point_independent(eos, z, t, 0.97 * p_tpd)
    assert abs(p_tpd - p_ss) <= 1e-6 * p_ss, (p_tpd, p_ss)
