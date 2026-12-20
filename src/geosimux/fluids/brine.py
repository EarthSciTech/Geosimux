"""NaCl brine density and viscosity (MP-A3).

Pure water comes from the verified IAPWS-95 tables (:func:`geosimux.fluids.catalogue.liquid_water`);
Batzle & Wang (1992) supply only the effect of salinity:

* density:   ρ_b(p, T, S) = ρ_w,IAPWS(p, T) + 1000 [ρ_B,BW(P, T, S) − ρ_w,BW(P, T)]   [kg/m³]
* viscosity: μ_b(p, T, S) = μ_w,IAPWS(p, T) · η_BW(T, S)/η_BW(T, 0)

with Batzle & Wang (1992) Eqs. 27a (ρ_w,BW), 27b (ρ_B,BW) and 32 (η_BW) in their units: densities
in g/cm³, T in °C, P in MPa, η in cP, S the NaCl weight fraction (mass of salt per mass of brine).
At S = 0 both reduce exactly to the IAPWS-95 water. The salinity is a uniform parameter of the
brine pseudo-component (-8); dissolved gas does not change the density (Stage C).

Batzle & Wang state that Eq. 32 holds "for temperatures below about 250 °C" without a pressure
effect, and that Eq. 27b is limited to NaCl solutions. Salinity is limited here to 6 mol/kg (the
range of the CO₂ solubility model), close to halite saturation.
"""

from __future__ import annotations

from pathlib import Path
from types import MappingProxyType
from typing import Any

import numpy as np

from geosimux.fluids.catalogue import liquid_water
from geosimux.fluids.constants import MOLAR_MASS
from geosimux.fluids.properties import (
    FloatArray,
    PropertyModel,
    PropertyValue,
    ValidityRange,
    complex_step,
)

MAX_MOLALITY = 6.0
"""Largest NaCl molality accepted [mol/kg water]."""
T_MAX_VISCOSITY = 523.15
"""Upper temperature of Batzle & Wang (1992) Eq. 32 ("below about 250 °C") [K]."""

BW1992 = MappingProxyType(
    {
        # Eq. 27a: 1e-6 × (T, T², T³, P, TP, T²P, T³P, P², TP²)
        "rho_w": (-80.0, -3.3, 0.00175, 489.0, -2.0, 0.016, -1.3e-5, -0.333, -0.002),
        # Eq. 27b: S {c0 + c1 S + 1e-6 [P(c2 + c3 S) + T(c4 + c5 T + c6 S + c7 P + c8 P S)]}
        "rho_b": (0.668, 0.44, 300.0, -2400.0, 80.0, 3.0, -3300.0, -13.0, 47.0),
        # Eq. 32: η = e0 + e1 S + (e2 + e3 S³) exp{−[e4 (S^0.8 − e5)² + e6] T^0.8}
        "eta": (0.1, 0.333, 1.65, 91.9, 0.42, 0.17, 0.045),
    }
)


def molality_to_mass_fraction(m_nacl: float) -> float:
    """NaCl weight fraction S of a brine of molality m [mol/kg water]."""
    w = m_nacl * MOLAR_MASS["NaCl"]
    return w / (1.0 + w)


def bw_water_density(p_mpa: Any, t_c: Any) -> Any:
    """ρ_w [g/cm³], Batzle & Wang (1992) Eq. 27a."""
    c = BW1992["rho_w"]
    T, P = t_c, p_mpa
    return 1.0 + 1e-6 * (
        c[0] * T
        + c[1] * T**2
        + c[2] * T**3
        + c[3] * P
        + c[4] * T * P
        + c[5] * T**2 * P
        + c[6] * T**3 * P
        + c[7] * P**2
        + c[8] * T * P**2
    )


def bw_brine_density(p_mpa: Any, t_c: Any, s: float) -> Any:
    """ρ_B [g/cm³], Batzle & Wang (1992) Eq. 27b."""
    c = BW1992["rho_b"]
    T, P = t_c, p_mpa
    inner = P * (c[2] + c[3] * s) + T * (c[4] + c[5] * T + c[6] * s + c[7] * P + c[8] * P * s)
    return bw_water_density(P, T) + s * (c[0] + c[1] * s + 1e-6 * inner)


def bw_viscosity(t_c: Any, s: float) -> Any:
    """η [cP], Batzle & Wang (1992) Eq. 32 (no pressure dependence)."""
    e = BW1992["eta"]
    return (
        e[0]
        + e[1] * s
        + (e[2] + e[3] * s**3) * np.exp(-(e[4] * (s**0.8 - e[5]) ** 2 + e[6]) * t_c**0.8)
    )


def _check_salinity(m_nacl: float) -> float:
    if not 0.0 <= m_nacl <= MAX_MOLALITY:
        raise ValueError(f"NaCl molality {m_nacl} outside [0, {MAX_MOLALITY}] mol/kg")
    return molality_to_mass_fraction(m_nacl)


class BrineDensity(PropertyModel):
    """ρ_b(p, T) [kg/m³] of NaCl brine of fixed molality (IAPWS-95 water + BW increment)."""

    name, units = "brine density", "kg/m3"

    def __init__(self, molality: float, directory: Path | None = None) -> None:
        self.molality = float(molality)
        self.s = _check_salinity(self.molality)
        self.water = liquid_water(directory).density
        self.valid_range = self.water.valid_range

    def increment(self, p: Any, t: Any) -> Any:
        """1000 [ρ_B,BW − ρ_w,BW] at absolute p [Pa], T [K]; complex-safe."""
        pm, tc = p * 1e-6, t - 273.15
        return 1000.0 * (bw_brine_density(pm, tc, self.s) - bw_water_density(pm, tc))

    def _evaluate(self, p: FloatArray, t: FloatArray) -> PropertyValue:
        w = self.water.evaluate(p, t, clamp=True)
        d = complex_step(self.increment, p, t)
        return PropertyValue(w.value + d.value, w.dp + d.dp, w.dT + d.dT)


class BrineViscosity(PropertyModel):
    """μ_b(p, T) [Pa s] of NaCl brine of fixed molality (IAPWS-95 water × BW salinity ratio)."""

    name, units = "brine viscosity", "Pa s"

    def __init__(self, molality: float, directory: Path | None = None) -> None:
        self.molality = float(molality)
        self.s = _check_salinity(self.molality)
        self.water = liquid_water(directory).viscosity
        r = self.water.valid_range
        t_max = T_MAX_VISCOSITY if r.t_max is None else min(r.t_max, T_MAX_VISCOSITY)
        self.valid_range = ValidityRange(p_min=r.p_min, p_max=r.p_max, t_min=r.t_min, t_max=t_max)

    def ratio(self, p: Any, t: Any) -> Any:
        """η_BW(T, S)/η_BW(T, 0); complex-safe, independent of p."""
        tc = t - 273.15 + 0.0 * p
        return bw_viscosity(tc, self.s) / bw_viscosity(tc, 0.0)

    def _evaluate(self, p: FloatArray, t: FloatArray) -> PropertyValue:
        w = self.water.evaluate(p, t, clamp=True)
        r = complex_step(self.ratio, p, t)
        return PropertyValue(w.value * r.value, w.dp * r.value, w.dT * r.value + w.value * r.dT)
