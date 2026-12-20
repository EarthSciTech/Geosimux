"""Phase equilibrium of the binary gas–brine systems.

Under local equilibrium with the liquid present, the gas fraction dissolved in the brine phase
and the water fraction of the gas phase are explicit functions of the gas pressure, the
temperature and the (uniform) NaCl molality:

* **CO₂–H₂O–NaCl** — Spycher, Pruess & Ennis-King (2003), Eqs. 11–14, Tables 1–2 and Appendix B
  (Redlich–Kwong with infinite dilution of water in the CO₂-rich phase, non-iterative), with the
  brine extension of Spycher & Pruess (2005), Eqs. 5–10, and the Duan & Sun (2003) activity
  coefficient (their Eq. A-4), used as Spycher & Pruess (2005) describe: pure-water solubility
  m₀ first, then m_CO₂ = m₀/γ*. Range 12–100 °C, 1–600 bar, 0–6 mol/kg NaCl.
* **H₂–H₂O–NaCl** — Chabab et al. (2020), Eqs. 12–13 and Table 7 (salt-free mole fraction of
  H₂), and the water content of the H₂-rich phase from the Spycher et al. (2003) form with a
  water fugacity coefficient fitted to Chabab et al. (2020, Table 6).

Units inside the correlations are those of the sources (P in bar, T in K or °C, molar volumes in
cm³/mol, R = 83.14462618 bar cm³/(mol K)); the public interface uses SI (Pa, K) and returns mass
fractions: X_l^gas, the mass fraction of the dissolved gas in the brine phase (brine = water +
NaCl + dissolved gas), and X_g^w, the mass fraction of water in the gas phase.

All functions are complex-safe, so derivatives come from the complex step; the cubic of the
Redlich–Kwong equation is solved in real arithmetic and then polished by one Newton step in
complex arithmetic, which carries the derivative of the root exactly.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

import numpy as np
from numpy.typing import NDArray

from geosimux.fluids.constants import GAS_CONSTANT, MOLAR_MASS
from geosimux.fluids.properties import (
    FloatArray,
    FunctionProperty,
    PropertyModel,
    PropertyRangeError,
    PropertyValue,
    ValidityRange,
)

CArray = NDArray[np.complex128]
R_BAR = 83.14462618
"""Molar gas constant in bar cm³/(mol K)."""
WATER_MOLALITY = 55.508
"""Moles of water per kg of water, as used by Spycher et al. (2003, 2005)."""
NU_NACL = 2
"""Stoichiometric number of ions of NaCl (Spycher & Pruess 2005, Eq. 8)."""

# ----------------------------------------------------------------- Spycher et al. (2003)
SP2003: Mapping[str, Any] = MappingProxyType(
    {
        # Table 1: a_CO2 = k0 + k1 T(K) [bar cm6 K^0.5 mol^-2]; b [cm3/mol]
        "a_co2": (7.54e7, -4.13e4),
        "b_co2": 27.80,
        "b_h2o": 18.18,
        "a_h2o_co2": 7.89e7,
        # Table 2: log10 K0 = a + b T + c T^2 + d T^3, T in °C
        "logk_h2o": (-2.209, 3.097e-2, -1.098e-4, 2.048e-7),
        "logk_co2_g": (1.189, 1.304e-2, -5.446e-5, 0.0),
        "logk_co2_l": (1.169, 1.368e-2, -5.380e-5, 0.0),
        # Table 2: average partial molar volumes [cm3/mol]
        "v_h2o": 18.1,
        "v_co2": 32.6,
        # Section 4.1: switch to K0_CO2(l) below 31 °C when V < 94 cm3/mol
        "t_switch_c": 31.0,
        "v_switch": 94.0,
        "p0_bar": 1.0,
    }
)

# ----------------------------------------------------------------- Duan & Sun (2003) via SP2005
DUAN_SUN_LAMBDA = (
    -0.411370585,
    6.07632013e-4,
    97.5347708,
    -0.0237622469,
    0.0170656236,
    1.41335834e-5,
)
"""λ = c0 + c1 T + c2/T + c3 P/T + c4 P/(630 − T) + c5 T ln P (T in K, P in bar)."""
DUAN_SUN_XI = (3.36389723e-4, -1.98298980e-5, 2.12220830e-3, -5.24873303e-3)
"""ξ = c0 + c1 T + c2 P/T + c3 P/(630 − T)."""

# ----------------------------------------------------------------- Chabab et al. (2020)
CHABAB2020 = MappingProxyType(
    {
        "a1": 0.018519,
        "a2": -0.30185103,
        "b1": 3.338844e-7,
        "b2": 0.0363161,
        "b3": -0.00020734,
        "b4": -2.1301815e-9,
    }
)


# ----------------------------------------------------------------- Span & Wagner (1996)
T_CRIT_CO2 = 304.1282
P_CRIT_CO2 = 7.3773e6
SW1996_VAPOUR_PRESSURE = (
    (-7.0602087, 1.0),
    (1.9391218, 1.5),
    (-1.6463597, 2.0),
    (-3.2995634, 4.0),
)
"""(coefficient, exponent) of the ancillary vapour-pressure equation of CO₂, Span & Wagner (1996),
J. Phys. Chem. Ref. Data 25, 1509–1596, doi:10.1063/1.555991; reproduces the NIST WebBook
saturation pressures at 273–303 K to 3e-5 (tests/data/nist_webbook/CO2_saturation.csv)."""


def co2_saturation_pressure(t_k: Any) -> Any:
    """p_sat(T) [Pa] of CO₂ for T ≤ T_c (Span & Wagner 1996 ancillary equation)."""
    th = 1.0 - t_k / T_CRIT_CO2
    s = sum(a * th**e for a, e in SW1996_VAPOUR_PRESSURE)
    return P_CRIT_CO2 * np.exp(T_CRIT_CO2 / t_k * s)


def _poly(c: tuple[float, ...], x: Any) -> Any:
    return c[0] + c[1] * x + c[2] * x**2 + c[3] * x**3


def log10_k0(species: str, t_k: Any) -> Any:
    """log10 K⁰ at 1 bar (Spycher et al. 2003, Table 2); species ``h2o``, ``co2_g``, ``co2_l``."""
    return _poly(SP2003[f"logk_{species}"], t_k - 273.15)


def a_co2(t_k: Any) -> Any:
    """Redlich–Kwong attraction parameter of CO₂ (Spycher et al. 2003, Table 1)."""
    k0, k1 = SP2003["a_co2"]
    return k0 + k1 * t_k


def _cubic_coefficients(p: Any, t: Any) -> tuple[Any, Any, Any, Any, Any]:
    """V³ + c2 V² + c1 V + c0 = 0 (Spycher et al. 2003, Eq. B8), pure CO₂."""
    a, b = a_co2(t), SP2003["b_co2"]
    rt = R_BAR * t
    sq = np.sqrt(t)
    c2 = -rt / p
    c1 = -(rt * b / p - a / (p * sq) + b * b)
    c0 = -a * b / (p * sq)
    return c2, c1, c0, a, b


def rk_volume(p_bar: FloatArray, t_k: FloatArray) -> FloatArray:
    """Molar volume [cm³/mol] of the CO₂-rich phase, Eqs. B8–B10 (real arithmetic)."""
    p = np.asarray(p_bar, dtype=float)
    t = np.asarray(t_k, dtype=float)
    c2, c1, c0, a, b = _cubic_coefficients(p, t)
    # depressed cubic s^3 + P s + Q = 0, V = s - c2/3
    pp = c1 - c2 * c2 / 3.0
    qq = 2.0 * c2**3 / 27.0 - c2 * c1 / 3.0 + c0
    disc = (qq / 2.0) ** 2 + (pp / 3.0) ** 3
    shift = -c2 / 3.0
    one = disc > 0.0
    v = np.empty_like(p)
    # one real root
    sd = np.sqrt(np.where(one, disc, 0.0))
    v1 = np.cbrt(-qq / 2.0 + sd) + np.cbrt(-qq / 2.0 - sd) + shift
    # three real roots
    m = 2.0 * np.sqrt(np.maximum(-pp / 3.0, 0.0))
    safe = np.where(one, 1.0, pp * m)
    arg = np.where(one, 0.0, 3.0 * qq / safe)
    theta = np.arccos(np.clip(arg, -1.0, 1.0)) / 3.0
    roots = np.stack([m * np.cos(theta - 2.0 * np.pi * k / 3.0) + shift for k in range(3)])
    vg = roots.max(axis=0)
    vl = roots.min(axis=0)
    vl = np.where(vl > b, vl, vg)  # a smallest root at or below b is not physical
    rt = R_BAR * t
    with np.errstate(divide="ignore", invalid="ignore"):
        w1 = p * (vg - vl)
        w2 = rt * np.log((vg - b) / (vl - b)) + a / (np.sqrt(t) * b) * np.log(
            (vg + b) * vl / ((vl + b) * vg)
        )
    v3 = np.where(w2 - w1 >= 0.0, vg, vl)
    v[:] = np.where(one, v1, v3)
    return v


def _polished_volume(p: CArray, t: CArray) -> CArray:
    """The real root with one Newton step in complex arithmetic (complex-step derivatives)."""
    v0 = rk_volume(np.real(p), np.real(t)).astype(complex)
    c2, c1, c0, _, _ = _cubic_coefficients(p, t)
    f = v0**3 + c2 * v0**2 + c1 * v0 + c0
    df = 3.0 * v0**2 + 2.0 * c2 * v0 + c1
    return v0 - f / df


def rk_fugacity_coefficients(p: Any, t: Any, v: Any) -> tuple[Any, Any]:
    """ln Φ of H₂O and CO₂ in the CO₂-rich phase at infinite water dilution (Eq. B7)."""
    a, b = a_co2(t), SP2003["b_co2"]
    rt15 = R_BAR * t**1.5
    lv = np.log(v / (v - b))
    lvb = np.log((v + b) / v)
    lz = np.log(p * v / (R_BAR * t))

    def lnphi(b_k: float, a_k: Any) -> Any:
        return (
            lv
            + b_k / (v - b)
            - 2.0 * a_k / (rt15 * b) * lvb
            + a * b_k / (rt15 * b * b) * (lvb - b / (v + b))
            - lz
        )

    return lnphi(SP2003["b_h2o"], SP2003["a_h2o_co2"]), lnphi(b, a)


def duan_sun_ln_gamma(p_bar: Any, t_k: Any, m_nacl: float) -> Any:
    """ln γ* = 2 λ m + ξ m² for NaCl (Duan & Sun 2003, Eq. A-4 of Spycher & Pruess 2005)."""
    c = DUAN_SUN_LAMBDA
    lam = (
        c[0]
        + c[1] * t_k
        + c[2] / t_k
        + c[3] * p_bar / t_k
        + c[4] * p_bar / (630.0 - t_k)
        + c[5] * t_k * np.log(p_bar)
    )
    x = DUAN_SUN_XI
    xi = x[0] + x[1] * t_k + x[2] * p_bar / t_k + x[3] * p_bar / (630.0 - t_k)
    return 2.0 * lam * m_nacl + xi * m_nacl * m_nacl


@dataclass(frozen=True)
class EquilibriumState:
    """Equilibrium compositions (arrays; complex when evaluated for derivatives)."""

    x_gas: Any
    """Mole fraction of the dissolved gas in the aqueous phase (basis of the source)."""
    y_water: Any
    """Mole fraction of water in the gas phase."""
    m_gas: Any
    """Molality of the dissolved gas [mol/kg water]."""
    X_l_gas: Any
    """Mass fraction of the dissolved gas in the brine phase."""
    X_g_water: Any
    """Mass fraction of water in the gas phase."""


class BinaryEquilibrium:
    """Equilibrium of one gas component with brine; see the subclasses."""

    gas: str = ""
    valid_range = ValidityRange()

    max_molality: float = 0.0

    def __init__(self, salinity_molality: float = 0.0) -> None:
        if not 0.0 <= salinity_molality <= self.max_molality:
            raise ValueError(
                f"NaCl molality {salinity_molality} outside [0, {self.max_molality}] mol/kg"
            )
        self.m_s = float(salinity_molality)

    def state(self, p_pa: Any, t_k: Any) -> EquilibriumState:
        raise NotImplementedError

    def _mass_fractions(self, m_gas: Any, y: Any) -> tuple[Any, Any]:
        mg, mw, ms = MOLAR_MASS[self.gas], MOLAR_MASS["H2O"], MOLAR_MASS["NaCl"]
        x_l = m_gas * mg / (1.0 + self.m_s * ms + m_gas * mg)
        x_g = y * mw / (y * mw + (1.0 - y) * mg)
        return x_l, x_g

    def properties(self) -> tuple[PropertyModel, PropertyModel]:
        """(X_l^gas, X_g^w) as property models of (p, T) with complex-step derivatives."""
        rng = self.valid_range

        def xl(p: CArray, t: CArray) -> CArray:
            return np.asarray(self.state(p, t).X_l_gas, dtype=complex)

        def xg(p: CArray, t: CArray) -> CArray:
            return np.asarray(self.state(p, t).X_g_water, dtype=complex)

        return (
            FunctionProperty(xl, f"X_l^{self.gas}", "-", rng),
            FunctionProperty(xg, f"X_g^H2O ({self.gas})", "-", rng),
        )


T_SWITCH_HALF_WIDTH = 2.0
"""Half-width [K] of the C² blend of K0_CO2(l) into K0_CO2(g) around 31 °C.

Spycher & Pruess (2005, §4.1) switch the CO₂ equilibrium constant from the liquid to the gas
value at 31 °C, for molar volumes below 94 cm³/mol. The switch makes x_eq, and above all the
van 't Hoff dissolution enthalpy (through d ln K/dT), discontinuous in T. A reservoir cooled
through 31 °C then has cells where the energy residual jumps across T = 304.15 K. In the
refined Stage I run this made Newton stagnate. The blend is C² over
31 ± 2 °C `[CHOICE]` (a narrower window produces a larger artificial bump in the dissolution
enthalpy: ±30 % at ±0.5 K, ±8 % at ±2 K); outside it the published model is unchanged."""


def _liquid_weight(t_k: Any) -> Any:
    """Weight of K0_CO2(l): 1 below 31 − δ °C, 0 above 31 + δ °C, C² smootherstep between.

    Complex-safe (analytic inside the window; the region is chosen from the real part)."""
    t = np.asarray(t_k)
    xi = (t - 273.15 - (SP2003["t_switch_c"] - T_SWITCH_HALF_WIDTH)) / (2.0 * T_SWITCH_HALF_WIDTH)
    xr = np.real(xi)
    inner = 1.0 - xi**3 * (10.0 - 15.0 * xi + 6.0 * xi**2)
    return np.where(xr <= 0.0, 1.0, np.where(xr >= 1.0, 0.0, inner))


class SpycherPruessCO2(BinaryEquilibrium):
    """CO₂–H₂O–NaCl mutual solubilities (Spycher et al. 2003; Spycher & Pruess 2005)."""

    gas = "CO2"
    valid_range = ValidityRange(p_min=1.0e5, p_max=6.0e7, t_min=285.15, t_max=373.15)
    max_molality = 6.0

    def pure_water(self, p_bar: Any, t_k: Any) -> tuple[Any, Any, Any, Any]:
        """(y_H2O, x_CO2, A, B) for pure water, Eqs. 11–14 (γ' = 1)."""
        cplx = np.iscomplexobj(p_bar) or np.iscomplexobj(t_k)
        p = np.asarray(p_bar, dtype=complex if cplx else float)
        t = np.asarray(t_k, dtype=complex if cplx else float)
        v = _polished_volume(p.astype(complex), t.astype(complex)) if cplx else rk_volume(p, t)
        lnphi_w, lnphi_c = rk_fugacity_coefficients(p, t, v)
        dense = np.real(v) < SP2003["v_switch"]
        w = _liquid_weight(t)
        logk_c = np.where(
            dense, w * log10_k0("co2_l", t) + (1.0 - w) * log10_k0("co2_g", t), log10_k0("co2_g", t)
        )
        k_w = 10.0 ** log10_k0("h2o", t)
        k_c = 10.0**logk_c
        dp = (p - SP2003["p0_bar"]) / (R_BAR * t)
        aa = k_w / (np.exp(lnphi_w) * p) * np.exp(dp * SP2003["v_h2o"])
        bb = np.exp(lnphi_c) * p / (WATER_MOLALITY * k_c) * np.exp(-dp * SP2003["v_co2"])
        y = (1.0 - bb) / (1.0 / aa - bb)
        x = bb * (1.0 - y)
        return y, x, aa, bb

    def state(self, p_pa: Any, t_k: Any) -> EquilibriumState:
        p = p_pa / 1.0e5
        _, x0, aa, _ = self.pure_water(p, t_k)
        m0 = WATER_MOLALITY * x0 / (1.0 - x0)  # Eq. 9 with m_salt = 0
        # one code path for all salinities: at m_s = 0, γ* = 1 and this returns the pure-water
        # solution to round-off (MP-A4 (f))
        m = m0 / np.exp(duan_sun_ln_gamma(p, t_k, self.m_s))
        denom = WATER_MOLALITY + NU_NACL * self.m_s + m
        x = m / denom  # Eq. 9 inverted (fully ionised basis)
        x_salt = NU_NACL * self.m_s / denom  # Eq. 8
        y = aa * (1.0 - x - x_salt)  # Eq. 5
        x_l, x_g = self._mass_fractions(m, y)
        return EquilibriumState(x, y, m, x_l, x_g)


class ChababH2(BinaryEquilibrium):
    """H₂–H₂O–NaCl: Chabab et al. (2020) solubility; water content."""

    gas = "H2"
    max_molality = 5.0
    RANGE_PURE = ValidityRange(p_min=1.0e6, p_max=2.0e7, t_min=298.15, t_max=373.15)
    """m_s = 0: Eq. 13 (273.15–373.15 K, 1–203 bar) ∩ the water-content fit (298.15–373.15 K,
    10–200 bar); below 10 bar Eq. 13 departs from the e-PR-CPA model of the same paper by up to
    18 % at 373 K (no water-vapour-pressure term)."""
    RANGE_BRINE = ValidityRange(p_min=1.0e6, p_max=2.0e7, t_min=323.15, t_max=373.15)
    """m_s > 0: Eq. 12 (323.15–373.15 K, 10–230 bar, 0–5 mol/kg) ∩ the water-content fit."""

    def __init__(self, salinity_molality: float = 0.0) -> None:
        super().__init__(salinity_molality)
        self.valid_range = self.RANGE_PURE if self.m_s == 0.0 else self.RANGE_BRINE

    CORRECTION: tuple[float, ...] = (
        -2.1484351e-02,
        1.4521730e-01,
        -2.4451901e-01,
        -1.1316080e-03,
        1.4204757e-03,
        1.3538534e-06,
        -1.2430108e-06,
    )
    """ln C = c0 + c1 τ + c2 τ² + (P − 1)[c3 + c4 τ] + (P − 1)²[c5 + c6 τ], τ = (T − 298.15)/100,
    P in bar: the water fugacity coefficient in the H₂-rich phase and the difference between
    K⁰_H2O and the e-PR-CPA water vapour pressure, fitted to Chabab et al. (2020, Table 6) at
    298.15–373.15 K and 10–200 bar by ``tools/fit_h2_water_content.py``."""

    def x_saltfree(self, p_bar: Any, t_k: Any) -> Any:
        c = CHABAB2020
        x0 = c["b1"] * p_bar * t_k + c["b2"] * p_bar / t_k + c["b3"] * p_bar + c["b4"] * p_bar**2
        return x0 * np.exp(c["a1"] * self.m_s**2 + c["a2"] * self.m_s)

    def ln_correction(self, p_bar: Any, t_k: Any) -> Any:
        c = self.CORRECTION
        tau = (t_k - 298.15) / 100.0
        dp = p_bar - 1.0
        return (
            c[0]
            + c[1] * tau
            + c[2] * tau * tau
            + dp * (c[3] + c[4] * tau)
            + dp * dp * (c[5] + c[6] * tau)
        )

    def state(self, p_pa: Any, t_k: Any) -> EquilibriumState:
        p = p_pa / 1.0e5
        xs = self.x_saltfree(p, t_k)
        m = WATER_MOLALITY * xs / (1.0 - xs)
        denom = WATER_MOLALITY + NU_NACL * self.m_s + m
        a_w = WATER_MOLALITY / denom  # 1 − x_H2 − x_salt on the fully ionised basis
        k_w = 10.0 ** log10_k0("h2o", t_k)
        dp = (p - SP2003["p0_bar"]) / (R_BAR * t_k)
        y = k_w * a_w / (np.exp(self.ln_correction(p, t_k)) * p) * np.exp(dp * SP2003["v_h2o"])
        x_l, x_g = self._mass_fractions(m, y)
        return EquilibriumState(xs, y, m, x_l, x_g)


IAPWS_HENRY: Mapping[str, tuple[float, float, float, float, float]] = MappingProxyType(
    {
        "N2": (-9.67578, 4.72162, 11.70585, 278.12, 636.46),
        "O2": (-9.44833, 4.43822, 11.42005, 274.15, 616.52),
        "Ar": (-8.40954, 4.29587, 10.52779, 273.19, 568.36),
        "CH4": (-10.44708, 4.66491, 12.12986, 275.46, 633.11),
    }
)
"""(A, B, C, T_min, T_max) of ln(k_H/p₁*) = A/T_R + B τ^0.355/T_R + C T_R^−0.41 exp(τ) for the
solute in H₂O, T_R = T/T_c, τ = 1 − T_R (IAPWS Guideline G7-04, 2004, Table 2; Fernández-Prini,
Alvarez & Harvey 2003, doi:10.1063/1.1564818, Eq. 15). Reproduces the guideline's check values
(Table 6) within rounding of the printed digits (test SH-1)."""

IAPWS_WATER_TC = 647.096
IAPWS_WATER_PC = 22.064e6
WAGNER_PRUSS: tuple[tuple[float, float], ...] = (
    (-7.85951783, 1.0),
    (1.84408259, 1.5),
    (-11.7866497, 3.0),
    (22.6807411, 3.5),
    (-15.9618719, 4.0),
    (1.80122502, 7.5),
)
"""(a_i, b_i) of ln(p_sat/p_c) = (T_c/T) Σ a_i τ^b_i (Wagner & Pruß vapour-pressure equation, as
given in the IAPWS guideline G7-04)."""

DRY_AIR: Mapping[str, float] = MappingProxyType({"N2": 0.78084, "O2": 0.20946, "Ar": 0.00934})
"""Mole fractions of the main constituents of dry air (normalised in use; the remainder, mainly
CO₂, is lumped into them)."""


def water_vapour_pressure(t_k: Any) -> Any:
    """Saturation pressure of pure water [Pa], complex-safe."""
    tr = t_k / IAPWS_WATER_TC
    tau = 1.0 - tr
    return IAPWS_WATER_PC * np.exp(sum(a * tau**b for a, b in WAGNER_PRUSS) / tr)


def ln_henry_constant(solute: str, t_k: Any) -> Any:
    """ln(k_H / Pa) of a solute in pure water on the saturation curve, complex-safe."""
    a, b, c, _, _ = IAPWS_HENRY[solute]
    tr = t_k / IAPWS_WATER_TC
    tau = 1.0 - tr
    return a / tr + b * tau**0.355 / tr + c * tr**-0.41 * np.exp(tau) + np.log(
        water_vapour_pressure(t_k)
    )


def _table_cs(prop: Any, p: Any, t: Any) -> Any:
    """A tabulated property at a complex-step point: value at the real part plus i times the
    first-order change from the table's own derivatives (exact for the complex-step method,
    which needs only first order)."""
    pr, tr = np.real(p), np.real(t)
    v = prop.evaluate(pr, tr)
    if np.iscomplexobj(p) or np.iscomplexobj(t):
        return v.value + 1j * (v.dp * np.imag(p) + v.dT * np.imag(t))
    return v.value


class HenryKK(BinaryEquilibrium):
    """CH₄ or dry air with fresh water: Henry's law with the Krichevsky–Kasarnovsky correction
    .

    Dissolved gas (mole fraction in the liquid):
        x = φ(p, T) p / [k_H(T) exp(v̄∞ (p − p_sat)/(R T))],
    k_H from the IAPWS guideline; for air 1/k_H = Σ y_i/k_H,i over N₂, O₂, Ar (the dissolved
    constituents are lumped into one component of the molar mass of air). φ is the fugacity
    coefficient of the pure gas (reference equation tables). One pressure p (the gas pressure)
    is used for the gas fugacity and for the correction, as in the other models of this module.

    Water in the gas (Raoult with the Poynting factor, ideal vapour, no enhancement factor):
        y_w = p_sat(T) (1 − x) exp(v_w (p − p_sat)/(R T)) / p.

    Parameters
    ----------
    gas
        ``"CH4"`` or ``"air"``.
    fugacity_coefficient
        Property model φ(p, T) of the pure gas (``catalogue.gas_fugacity_coefficient``).
    partial_molar_volume
        v̄∞ [m³/mol] of the dissolved gas at infinite dilution. No default: the value and its
        source are part of the case configuration (shale and claystone protocols).
    """

    max_molality = 0.0  # fresh pore water only (no salting-out model)

    def __init__(
        self, gas: str, fugacity_coefficient: Any, partial_molar_volume: float,
        salinity_molality: float = 0.0,
    ) -> None:
        super().__init__(salinity_molality)
        if gas not in ("CH4", "air"):
            raise ValueError(f"HenryKK: gas must be CH4 or air, got {gas!r}")
        if not partial_molar_volume >= 0.0:
            raise ValueError("HenryKK: partial_molar_volume must be >= 0 [m^3/mol]")
        self.gas = gas
        self.phi = fugacity_coefficient
        self.v_inf = float(partial_molar_volume)
        self.solutes = ("CH4",) if gas == "CH4" else tuple(DRY_AIR)
        t_lo = max(IAPWS_HENRY[k][3] for k in self.solutes)
        t_hi = min(IAPWS_HENRY[k][4] for k in self.solutes)
        r = fugacity_coefficient.valid_range
        self.valid_range = ValidityRange(
            p_min=r.p_min, p_max=r.p_max, t_min=max(t_lo, r.t_min), t_max=min(t_hi, r.t_max)
        )

    def ln_kh(self, t_k: Any) -> Any:
        """ln(k_H/Pa) of the gas (for air the mole-fraction-weighted combination)."""
        if self.gas == "CH4":
            return ln_henry_constant("CH4", t_k)
        tot = sum(DRY_AIR.values())
        inv = sum((y / tot) * np.exp(-ln_henry_constant(k, t_k)) for k, y in DRY_AIR.items())
        return -np.log(inv)

    def state(self, p_pa: Any, t_k: Any) -> EquilibriumState:
        rt = GAS_CONSTANT * t_k
        ps = water_vapour_pressure(t_k)
        phi = _table_cs(self.phi, p_pa, t_k)
        x = phi * p_pa / (np.exp(self.ln_kh(t_k)) * np.exp(self.v_inf * (p_pa - ps) / rt))
        v_w = SP2003["v_h2o"] * 1.0e-6  # m³/mol (same liquid molar volume as the other models)
        y = ps * (1.0 - x) * np.exp(v_w * (p_pa - ps) / rt) / p_pa
        m = WATER_MOLALITY * x / (1.0 - x)
        x_l, x_g = self._mass_fractions(m, y)
        return EquilibriumState(x, y, m, x_l, x_g)


class VantHoffDissolutionEnthalpy(PropertyModel):
    """Dissolution enthalpy per kg of dissolved gas from the temperature dependence of an
    equilibrium model at fixed total pressure:

      Δh_sol(p, T) = R T² (∂ ln x/∂T)_p / M_gas,

    x the equilibrium mole fraction of the dissolved gas `[EST]` (van 't Hoff relation, applied at
    fixed total pressure `[CHOICE]`; the bound of this choice is reported in MP-D7). The value is
    exact through the complex-step derivative of x; its own p and T derivatives (Jacobian only)
    are central differences of that value with relative step ``rel_step`` `[CHOICE]`."""

    units = "J/kg"

    def __init__(self, equilibrium: BinaryEquilibrium, rel_step: float = 1e-5) -> None:
        from geosimux.fluids.constants import GAS_CONSTANT

        self.eq = equilibrium
        self.name = f"van 't Hoff dissolution enthalpy of {equilibrium.gas}"
        self.valid_range = equilibrium.valid_range
        self.rel = float(rel_step)
        self._r_over_m = GAS_CONSTANT / MOLAR_MASS[equilibrium.gas]

    def value(self, p: FloatArray, t: FloatArray) -> FloatArray:
        """Δh_sol without derivatives (no range check)."""
        p = np.asarray(p, dtype=float)
        t = np.asarray(t, dtype=float)
        h = 1e-20 * np.maximum(np.abs(t), 1.0)
        x = np.asarray(self.eq.state(p.astype(complex), t + 1j * h).x_gas, dtype=complex)
        dlnx = np.imag(x) / h / np.real(x)
        return np.asarray(self._r_over_m * t * t * dlnx, dtype=float)

    def _evaluate(self, p: FloatArray, t: FloatArray) -> PropertyValue:
        hp = self.rel * np.maximum(np.abs(p), 1.0)
        ht = self.rel * np.maximum(np.abs(t), 1.0)
        dp = (self.value(p + hp, t) - self.value(p - hp, t)) / (2.0 * hp)
        dt = (self.value(p, t + ht) - self.value(p, t - ht)) / (2.0 * ht)
        return PropertyValue(self.value(p, t), dp, dt)


# ----------------------------------------------------------------- Spycher & Pruess (2010)
SP2010_HT: Mapping[str, Any] = MappingProxyType(
    {
        # Table 1, high-temperature set (99–300 °C). a_ii = a + b T_K [bar cm6 K^0.5 mol^-2]
        "a_co2": (8.008e7, -4.984e4),
        "a_h2o": (1.337e8, -1.4e4),
        # K_ij = a + b T_K (Eqs. A-6, A-7); k_ij = K_ij y_i + K_ji y_j
        "k_h2o_co2": (1.427e-2, -4.037e-4),
        "k_co2_h2o": (0.4228, -7.422e-4),
        # [cm3/mol]
        "b_co2": 28.25,
        "b_h2o": 15.70,
        # log10 K0 = a + b T + c T^2 + d T^3 + e T^4, T in °C (Eq. 6)
        "logk_h2o": (-2.1077, 2.8127e-2, -8.4298e-5, 1.4969e-7, -1.1812e-10),
        "logk_co2": (1.668, 3.992e-3, -1.156e-5, 1.593e-9, 0.0),
        # V = a + b (T_K - 373.15), b = 0 at T_K < 373.15 (Eq. 7) [cm3/mol]
        "v_co2": (32.6, 3.413e-2),
        "v_h2o": (18.1, 3.137e-2),
        # A_M = a (T_K - 373.15) + b (T_K - 373.15)^2 above 100 °C, 0 at or below (Eqs. 14-15)
        "a_m": (-3.084e-2, 1.927e-5),
        # P_ref [bar] above 100 °C (water saturation pressure, Eq. 6, T in °C); 1 bar at or below
        "p_ref": (-1.9906e-1, 2.0471e-3, 1.0152e-4, -1.4234e-6, 1.4168e-8),
    }
)
"""High-temperature parameters of Spycher & Pruess (2010), Transp. Porous Med. 82:173-196,
doi:10.1007/s11242-009-9425-y, Table 1 (read from the page images and the text layer, both
agreeing; A1)."""

SP2010_SALT: Mapping[str, tuple[float, float, float]] = MappingProxyType(
    {"lambda": (2.217e-4, 1.074, 2648.0), "xi": (1.30e-5, -20.12, 5259.0)}
)
"""λ, ξ = a T_K + b/T_K + c/T_K² (Spycher & Pruess 2010, Eq. 19 and Table 1)."""

SP2010_BLEND_K = (372.15, 382.15)
"""Window [K] in which the low- and high-temperature parameter sets are blended (99-109 °C,
Spycher & Pruess 2010, Sec. 2.2)."""


def _poly4(c: tuple[float, ...], x: Any) -> Any:
    return c[0] + c[1] * x + c[2] * x**2 + c[3] * x**3 + c[4] * x**4


def sp2010_salt_gamma(t_k: Any, m_nacl: float) -> Any:
    """γ′_CO₂ for NaCl on the CO₂-free mole-fraction scale (Spycher & Pruess 2010, Eqs. 18-19):
    (1 + 2m/55.508) exp(2λm + ξm²)."""
    la, lb, lc = SP2010_SALT["lambda"]
    xa, xb, xc = SP2010_SALT["xi"]
    lam = la * t_k + lb / t_k + lc / t_k**2
    xi = xa * t_k + xb / t_k + xc / t_k**2
    m = m_nacl
    return (1.0 + NU_NACL * m / WATER_MOLALITY) * np.exp(2.0 * lam * m + xi * m * m)


def _cubic_largest_root(c2: Any, c1: Any, c0: Any) -> Any:
    """Largest real root of V³ + c2 V² + c1 V + c0 (real parts of the coefficients), then two
    Newton steps in the coefficients' own arithmetic (carries the complex-step derivative)."""
    r2, r1, r0 = np.real(c2), np.real(c1), np.real(c0)
    pp = r1 - r2 * r2 / 3.0
    qq = 2.0 * r2**3 / 27.0 - r2 * r1 / 3.0 + r0
    disc = (qq / 2.0) ** 2 + (pp / 3.0) ** 3
    shift = -r2 / 3.0
    one = disc > 0.0
    sd = np.sqrt(np.where(one, disc, 0.0))
    v1 = np.cbrt(-qq / 2.0 + sd) + np.cbrt(-qq / 2.0 - sd) + shift
    m = 2.0 * np.sqrt(np.maximum(-pp / 3.0, 0.0))
    safe = np.where(one, 1.0, pp * m)
    arg = np.where(one, 0.0, 3.0 * qq / safe)
    theta = np.arccos(np.clip(arg, -1.0, 1.0)) / 3.0
    v3 = m * np.cos(theta) + shift  # the largest of the three real roots
    v = np.where(one, v1, v3).astype(np.result_type(c2, c1, c0, float))
    for _ in range(2):
        f = ((v + c2) * v + c1) * v + c0
        v = v - f / ((3.0 * v + 2.0 * c2) * v + c1)
    return v


def sp2010_ht_pure(t_k: Any) -> dict[str, Any]:
    """a_ii, b_i, K_ij of the high-temperature set at T_K (Eq. A-7)."""
    c = SP2010_HT
    return {
        "a_w": c["a_h2o"][0] + c["a_h2o"][1] * t_k,
        "a_c": c["a_co2"][0] + c["a_co2"][1] * t_k,
        "k_wc": c["k_h2o_co2"][0] + c["k_h2o_co2"][1] * t_k,
        "k_cw": c["k_co2_h2o"][0] + c["k_co2_h2o"][1] * t_k,
        "b_w": c["b_h2o"],
        "b_c": c["b_co2"],
    }


def sp2010_mixing(y_w: Any, t_k: Any) -> tuple[Any, Any, Any, Any]:
    """(a_mix, b_mix, D_w, D_c) of the CO₂-rich phase (Eqs. A-3 to A-6), with
    D_k = (1/n) ∂(n² a_mix)/∂n_k derived from A-3 to A-6."""
    q = sp2010_ht_pure(t_k)
    y_c = 1.0 - y_w
    a0 = np.sqrt(q["a_w"] * q["a_c"])
    kw, kc = q["k_wc"], q["k_cw"]
    a_mix = y_w * y_w * q["a_w"] + y_c * y_c * q["a_c"] + 2.0 * y_w * y_c * a0 * (
        1.0 - kw * y_w - kc * y_c
    )
    b_mix = y_w * q["b_w"] + y_c * q["b_c"]
    s3 = a0 * (kw * y_w * y_w * y_c + kc * y_c * y_c * y_w)  # Σ Σ a0_ij K_ij y_i² y_j
    d_w = 2.0 * (y_w * q["a_w"] + y_c * a0) - 2.0 * (2.0 * y_w * a0 * kw * y_c + a0 * kc * y_c**2)
    d_c = 2.0 * (y_w * a0 + y_c * q["a_c"]) - 2.0 * (2.0 * y_c * a0 * kc * y_w + a0 * kw * y_w**2)
    return a_mix, b_mix, d_w + 2.0 * s3, d_c + 2.0 * s3


def sp2010_printed_numerator(y_w: Any, t_k: Any) -> tuple[Any, Any]:
    """Numerator of the fourth term of Eq. A-8 as printed (Panagiotopoulos & Reid 1986), read in
    the gas phase with the P&R constants k^PR_ij = K_ji. For test HT-8."""
    q = sp2010_ht_pure(t_k)
    y = [y_w, 1.0 - y_w]
    a = [q["a_w"], q["a_c"]]
    kpr = [[0.0, q["k_cw"]], [q["k_wc"], 0.0]]  # k^PR_wc = K_cw, k^PR_cw = K_wc

    def aij(i: int, j: int) -> Any:
        return np.sqrt(a[i] * a[j]) * (1.0 - kpr[i][j] + (kpr[i][j] - kpr[j][i]) * y[i])

    out = []
    for k in (0, 1):
        s1 = sum(y[i] * (aij(i, k) + aij(k, i)) for i in (0, 1))
        s2 = sum(
            y[i] * y[i] * y[j] * (kpr[i][j] - kpr[j][i]) * np.sqrt(a[i] * a[j])
            for i in (0, 1)
            for j in (0, 1)
        )
        s3 = y[k] * sum(y[i] * (kpr[k][i] - kpr[i][k]) * np.sqrt(a[i] * a[k]) for i in (0, 1))
        out.append(s1 - s2 + s3)
    return out[0], out[1]


def sp2010_ht_lnphi(p_bar: Any, t_k: Any, y_w: Any) -> tuple[Any, Any, Any]:
    """(ln Φ_H2O, ln Φ_CO2, V) of the CO₂-rich phase, high-temperature set (Eqs. A-1, A-2, A-8)."""
    a, b, d_w, d_c = sp2010_mixing(y_w, t_k)
    rt = R_BAR * t_k
    sq = np.sqrt(t_k)
    c2 = -rt / p_bar
    c1 = -(rt * b / p_bar - a / (p_bar * sq) + b * b)
    c0 = -a * b / (p_bar * sq)
    v = _cubic_largest_root(c2, c1, c0)
    z1 = p_bar * v / rt - 1.0
    lnz = np.log(p_bar * (v - b) / rt)
    att = a / (b * R_BAR * t_k**1.5) * np.log(v / (v + b))
    q = sp2010_ht_pure(t_k)
    out = []
    for b_k, d_k in ((q["b_w"], d_w), (q["b_c"], d_c)):
        out.append(b_k / b * z1 - lnz + (d_k / a - b_k / b) * att)
    return out[0], out[1], v


def sp2010_ht_lnk(p_bar: Any, t_k: Any) -> tuple[Any, Any]:
    """(ln K_H2O, ln K_CO2) at (T, P), high-temperature set (Eqs. 5-7)."""
    c = SP2010_HT
    tc = t_k - 273.15
    above = np.real(tc) > 100.0
    p_ref = np.where(above, _poly4(c["p_ref"], tc), 1.0)
    dt = np.where(np.real(t_k) > 373.15, t_k - 373.15, 0.0)
    v_w = c["v_h2o"][0] + c["v_h2o"][1] * dt
    v_c = c["v_co2"][0] + c["v_co2"][1] * dt
    dp = (p_bar - p_ref) / (R_BAR * t_k)
    ln10 = np.log(10.0)
    return ln10 * _poly4(c["logk_h2o"], tc) + dp * v_w, ln10 * _poly4(c["logk_co2"], tc) + dp * v_c


def sp2010_margules(t_k: Any) -> Any:
    """A_M (Eqs. 14-15)."""
    a, b = SP2010_HT["a_m"]
    d = t_k - 373.15
    return np.where(np.real(t_k) > 373.15, a * d + b * d * d, 0.0)


def _lt_logs(p_bar: Any, t_k: Any) -> tuple[Any, Any, Any, Any]:
    """(ln Φ_H2O, ln Φ_CO2, ln K_H2O, ln K_CO2) of the low-temperature set at (T, P), as
    SpycherPruessCO2.pure_water evaluates them (infinite water dilution)."""
    cplx = np.iscomplexobj(p_bar) or np.iscomplexobj(t_k)
    v = _polished_volume(p_bar.astype(complex), t_k.astype(complex)) if cplx else rk_volume(
        p_bar, t_k
    )
    lnphi_w, lnphi_c = rk_fugacity_coefficients(p_bar, t_k, v)
    dense = np.real(v) < SP2003["v_switch"]
    w = _liquid_weight(t_k)
    logk_c = np.where(
        dense,
        w * log10_k0("co2_l", t_k) + (1.0 - w) * log10_k0("co2_g", t_k),
        log10_k0("co2_g", t_k),
    )
    dp = (p_bar - SP2003["p0_bar"]) / (R_BAR * t_k)
    ln10 = np.log(10.0)
    return (
        lnphi_w,
        lnphi_c,
        ln10 * log10_k0("h2o", t_k) + dp * SP2003["v_h2o"],
        ln10 * logk_c + dp * SP2003["v_co2"],
    )


def sp2010_blend_weight(t_k: Any, kind: str = "smooth") -> Any:
    """Weight of the high-temperature set: 0 below 99 °C, 1 above 109 °C; between, the C²
    smootherstep (``smooth``, production) or linear (``linear``, the paper's), complex-safe."""
    lo, hi = SP2010_BLEND_K
    xi = (np.asarray(t_k) - lo) / (hi - lo)
    xr = np.real(xi)
    if kind == "linear":
        inner = xi
    elif kind == "smooth":
        inner = xi**3 * (10.0 - 15.0 * xi + 6.0 * xi**2)
    else:
        raise ValueError(f"unknown blend {kind!r}")
    return np.where(xr <= 0.0, 0.0, np.where(xr >= 1.0, 1.0, inner))


class EquilibriumNotConverged(PropertyRangeError):
    """The mutual-solubility iteration did not converge (for example below the water saturation
    pressure, where no liquid exists). A PropertyRangeError, so the flow solver rejects the step
    and cuts it."""


class SpycherPruess2010CO2(BinaryEquilibrium):
    """CO₂–H₂O–NaCl mutual solubilities, Spycher & Pruess (2010), 12–300 °C, 1–600 bar, 0–6 m.

    Below 99 °C the low-temperature model of Spycher et al. (2003) (the parameters and the code
    path of :class:`SpycherPruessCO2`); above 109 °C the high-temperature model (Redlich–Kwong
    with asymmetric mixing rules, Margules activity coefficients, iterative); between, the
    fugacity coefficients and equilibrium constants of both sets blended.
    Salt by Eqs. 17-19 and Appendix B at all temperatures (so below 99 °C it equals
    :class:`SpycherPruessCO2` only for pure water).
    """

    gas = "CO2"
    valid_range = ValidityRange(p_min=1.0e5, p_max=6.0e7, t_min=285.15, t_max=573.15)
    max_molality = 6.0
    tol = 1.0e-14
    tol_cs = 1.0e-12
    max_iter = 200

    def __init__(self, salinity_molality: float = 0.0, blend: str = "smooth") -> None:
        super().__init__(salinity_molality)
        sp2010_blend_weight(300.0, blend)  # validates the name
        self.blend = blend
        self._lt = SpycherPruessCO2(0.0)
        self.last_iterations = 0

    def _solve_ht(self, p: Any, t: Any) -> tuple[Any, Any]:
        """(y_H2O, x_CO2) at points above 99 °C by back-substitution in Eq. B-7."""
        w = sp2010_blend_weight(t, self.blend)
        in_window = np.real(t) < SP2010_BLEND_K[1]
        zero = np.zeros_like(p)
        lt = [zero, zero, zero, zero]
        if np.any(in_window):
            got = _lt_logs(p[in_window], t[in_window])
            for i in range(4):
                lt[i] = zero.copy()
                lt[i][in_window] = got[i]
        ln_kw_h, ln_kc_h = sp2010_ht_lnk(p, t)
        ln_kw = (1.0 - w) * lt[2] + w * ln_kw_h
        ln_kc = (1.0 - w) * lt[3] + w * ln_kc_h
        a_m = sp2010_margules(t)
        nu_m = NU_NACL * self.m_s
        g_s = sp2010_salt_gamma(t, self.m_s)
        y = np.minimum(water_vapour_pressure(np.real(t)) / 1.0e5 / np.real(p), 0.9) + 0.0 * p
        x = 0.009 + 0.0 * p
        for it in range(1, self.max_iter + 1):
            lnphi_w_h, lnphi_c_h, _ = sp2010_ht_lnphi(p, t, y)
            lnphi_w = (1.0 - w) * lt[0] + w * lnphi_w_h
            lnphi_c = (1.0 - w) * lt[1] + w * lnphi_c_h
            m_c = x * (nu_m + WATER_MOLALITY) / (1.0 - x)  # Eq. B-6
            xc = m_c / (WATER_MOLALITY + m_c)  # salt-free basis (Sec. 2.3)
            xw = 1.0 - xc
            ln_gw = (a_m - 2.0 * a_m * xw) * xc * xc  # Eq. 12
            ln_gc = 2.0 * a_m * xc * xw * xw  # Eq. 13
            aa = np.exp(ln_kw + ln_gw - lnphi_w) / p  # Eq. 10
            bb = np.exp(lnphi_c - ln_kc - ln_gc) * p / (WATER_MOLALITY * g_s)  # Eq. 17
            y_new = (1.0 - bb) * WATER_MOLALITY / (
                (1.0 / aa - bb) * (nu_m + WATER_MOLALITY) + nu_m * bb
            )  # Eq. B-7
            x_new = bb * (1.0 - y_new)  # Eq. B-2
            dy = y_new - y
            y, x = y_new, x_new
            ok = np.abs(np.real(dy)) <= self.tol
            if np.iscomplexobj(dy):
                # the complex-step part converges to tol_cs relative to its own size, or to the
                # size it would have for a unit logarithmic derivative (|y| times the relative
                # imaginary step of the arguments) where the derivative is near zero (
                # the purely relative test could not be met at the minimum of y over P)
                h_rel = np.abs(np.imag(p)) / np.abs(np.real(p)) + np.abs(np.imag(t)) / np.abs(np.real(t))
                floor = np.abs(np.real(y)) * h_rel
                ok &= np.abs(np.imag(dy)) <= self.tol_cs * (np.abs(np.imag(y)) + floor) + 1e-300
            if np.all(ok):
                self.last_iterations = it
                return y, x
        bad = int(np.count_nonzero(~ok))
        raise EquilibriumNotConverged(
            f"Spycher-Pruess 2010 iteration not converged at {bad} point(s) after {it} iterations"
        )

    def mole_fractions(self, p_bar: Any, t_k: Any) -> tuple[Any, Any]:
        """(y_H2O, x_CO2) on the fully ionised basis of Appendix B; arrays of the broadcast shape."""
        pb, tb = np.broadcast_arrays(np.asarray(p_bar), np.asarray(t_k))
        cplx = np.iscomplexobj(pb) or np.iscomplexobj(tb)
        dt = complex if cplx else float
        shape = pb.shape
        p = pb.astype(dt).ravel()
        t = tb.astype(dt).ravel()
        y = np.empty_like(p)
        x = np.empty_like(p)
        low = np.real(t) <= SP2010_BLEND_K[0]
        if np.any(low):
            _, _, aa, bb = self._lt.pure_water(p[low], t[low])
            nu_m = NU_NACL * self.m_s
            bp = bb / sp2010_salt_gamma(t[low], self.m_s)  # Eq. 17 with γ = 1 (Eq. 14)
            yl = (1.0 - bp) * WATER_MOLALITY / ((1.0 / aa - bp) * (nu_m + WATER_MOLALITY) + nu_m * bp)
            y[low] = yl
            x[low] = bp * (1.0 - yl)
        if np.any(~low):
            yh, xh = self._solve_ht(p[~low], t[~low])
            y[~low] = yh
            x[~low] = xh
        return y.reshape(shape), x.reshape(shape)

    def state(self, p_pa: Any, t_k: Any) -> EquilibriumState:
        y, x = self.mole_fractions(np.asarray(p_pa) / 1.0e5, t_k)
        m = x * (NU_NACL * self.m_s + WATER_MOLALITY) / (1.0 - x)  # Eq. B-6
        x_l, x_g = self._mass_fractions(m, y)
        return EquilibriumState(x, y, m, x_l, x_g)
