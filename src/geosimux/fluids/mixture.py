"""Properties of the gas phase with dissolved water vapour (MP-A9).

MP-A9 showed that the water vapour cannot be neglected in the gas density and viscosity over the
ranges of the solubility models, so the gas phase uses these mixing rules
`[CHOICE]`:

* **density** — ideal mixing of molar volumes (Amagat), with the pure gas from its reference
  table at (p, T) and water vapour as an ideal gas at (p, T):
  v = (1 − y) M_g/ρ_g(p, T) + y R T/p,  ρ = [(1 − y) M_g + y M_w]/v;
* **viscosity** — Wilke (1950), J. Chem. Phys. 18, 517–519, doi:10.1063/1.1747673, with the pure
  gas viscosity from its table at (p, T) and the dilute-gas viscosity of water μ₀(T) of the IAPWS
  2008 formulation (Huber et al. 2009, J. Phys. Chem. Ref. Data 38, 101–125,
  doi:10.1063/1.3088050, Eq. 11 and Table 1; checked against the NIST WebBook at 1 kPa);
* **enthalpy** — h = (1 − X) h_g(p, T) + X h_v(T), mass-fraction weighted, with h_v from
  :class:`geosimux.fluids.catalogue.VapourEnthalpy` (no mixing enthalpy).

Wilke's rule is derived for low-density gases; it is applied here with the dense pure-gas
viscosity as a correction for a minor component. y is the water mole fraction,
X = X_g^w the water mass fraction. Derivatives with respect to X are added with the
compositional flow model (Stage C).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from geosimux.fluids.catalogue import VapourEnthalpy, gas_phase
from geosimux.fluids.constants import GAS_CONSTANT, MOLAR_MASS
from geosimux.fluids.properties import FloatArray, PropertyModel

IAPWS2008_H = (1.67752, 2.20462, 0.6366564, -0.241605)
"""Coefficients H_i of the dilute-gas viscosity of water (Huber et al. 2009, Table 1)."""
T_CRIT_H2O = 647.096
"""Critical temperature of water [K] (IAPWS-95), the reducing temperature of μ₀."""


def water_vapour_viscosity_dilute(t_k: Any) -> Any:
    """μ₀(T) [Pa s] of water vapour at zero density (Huber et al. 2009, Eq. 11)."""
    tb = t_k / T_CRIT_H2O
    s = sum(h / tb**i for i, h in enumerate(IAPWS2008_H))
    return 1.0e-6 * 100.0 * np.sqrt(tb) / s


def mole_fraction_water(x_mass: Any, gas: str) -> Any:
    """Water mole fraction y from the water mass fraction X of a water–gas mixture."""
    mw, mg = MOLAR_MASS["H2O"], MOLAR_MASS[gas]
    return (x_mass / mw) / (x_mass / mw + (1.0 - x_mass) / mg)


def wilke(y: tuple[Any, ...], mu: tuple[Any, ...], molar_mass: tuple[float, ...]) -> Any:
    """Wilke (1950) mixture viscosity: Σ_i y_i μ_i / Σ_j y_j Φ_ij,
    Φ_ij = [1 + (μ_i/μ_j)^½ (M_j/M_i)^¼]² / [8 (1 + M_i/M_j)]^½."""
    n = len(y)
    total = 0.0
    for i in range(n):
        den = 0.0
        for j in range(n):
            phi = (1.0 + (mu[i] / mu[j]) ** 0.5 * (molar_mass[j] / molar_mass[i]) ** 0.25) ** 2 / (
                8.0 * (1.0 + molar_mass[i] / molar_mass[j])
            ) ** 0.5
            den = den + y[j] * phi
        total = total + y[i] * mu[i] / den
    return total


class GasMixture:
    """Gas phase of one gas component (CO₂ or H₂) with water vapour."""

    def __init__(self, gas: str, directory: Path | None = None) -> None:
        self.gas = gas
        pure = gas_phase(gas, directory)
        self.density_pure: PropertyModel = pure.density
        self.viscosity_pure: PropertyModel = pure.viscosity
        self.enthalpy_pure: PropertyModel = pure.enthalpy
        self.vapour_enthalpy = VapourEnthalpy(directory)

    # each method takes absolute p [Pa], T [K] and the water mass fraction X; real arrays
    def density(self, p: FloatArray, t: FloatArray, x_w: FloatArray) -> FloatArray:
        rho_g = self.density_pure.evaluate(p, t, clamp=True).value
        return self._density(p, t, x_w, rho_g)

    def _density(self, p: Any, t: Any, x_w: Any, rho_g: Any) -> Any:
        y = mole_fraction_water(x_w, self.gas)
        mg, mw = MOLAR_MASS[self.gas], MOLAR_MASS["H2O"]
        v = (1.0 - y) * mg / rho_g + y * GAS_CONSTANT * t / p
        return ((1.0 - y) * mg + y * mw) / v

    def viscosity(self, p: FloatArray, t: FloatArray, x_w: FloatArray) -> FloatArray:
        mu_g = self.viscosity_pure.evaluate(p, t, clamp=True).value
        y = mole_fraction_water(np.asarray(x_w, dtype=float), self.gas)
        mu_w = water_vapour_viscosity_dilute(np.asarray(t, dtype=float))
        return np.asarray(
            wilke((1.0 - y, y), (mu_g, mu_w), (MOLAR_MASS[self.gas], MOLAR_MASS["H2O"]))
        )

    def enthalpy(self, p: FloatArray, t: FloatArray, x_w: FloatArray) -> FloatArray:
        hg = self.enthalpy_pure.evaluate(p, t, clamp=True).value
        hv = self.vapour_enthalpy.evaluate(p, t, clamp=True).value
        return np.asarray((1.0 - np.asarray(x_w)) * hg + np.asarray(x_w) * hv)


class EquilibriumGasProperty(PropertyModel):
    """Density or viscosity of the gas phase at its equilibrium water content, as a property
    of (p_g, T) for the compositional flow model.

    value = mixing rule (``GasMixture``) at X_g^w = Y(p, T); derivatives through the chain rule,
    with the pure-gas property and Y supplying their own derivatives and the mixing rule
    differentiated by complex step."""

    def __init__(self, mixture: GasMixture, y_water: PropertyModel, kind: str) -> None:
        if kind not in ("density", "viscosity"):
            raise ValueError("kind must be 'density' or 'viscosity'")
        self.mixture, self.y, self.kind = mixture, y_water, kind
        self.name = f"{kind} of {mixture.gas} gas at equilibrium water content"
        self.units = "kg/m³" if kind == "density" else "Pa s"
        pure = mixture.density_pure if kind == "density" else mixture.viscosity_pure
        self.pure = pure
        # intersection of the two validity ranges
        a, b = pure.valid_range, y_water.valid_range
        from geosimux.fluids.properties import ValidityRange

        def lo(u: float | None, v: float | None) -> float | None:
            return v if u is None else (u if v is None else max(u, v))

        def hi(u: float | None, v: float | None) -> float | None:
            return v if u is None else (u if v is None else min(u, v))

        self.valid_range = ValidityRange(
            lo(a.p_min, b.p_min), hi(a.p_max, b.p_max), lo(a.t_min, b.t_min), hi(a.t_max, b.t_max)
        )

    def _rule(self, p: Any, t: Any, x_w: Any, g: Any) -> Any:
        if self.kind == "density":
            return self.mixture._density(p, t, x_w, g)
        y = mole_fraction_water(x_w, self.mixture.gas)
        mu_w = water_vapour_viscosity_dilute(t)
        return wilke((1.0 - y, y), (g, mu_w), (MOLAR_MASS[self.mixture.gas], MOLAR_MASS["H2O"]))

    def _evaluate(self, p: FloatArray, t: FloatArray) -> Any:
        from geosimux.fluids.properties import PropertyValue

        yv = self.y.evaluate(p, t)
        gv = self.pure.evaluate(p, t)
        out = []
        for var, h_scale in (("p", np.maximum(np.abs(p), 1.0)), ("t", np.maximum(np.abs(t), 1.0))):
            h = 1e-20 * h_scale
            dy = yv.dp if var == "p" else yv.dT
            dg = gv.dp if var == "p" else gv.dT
            pc = p + 1j * h if var == "p" else p.astype(complex)
            tc = t + 1j * h if var == "t" else t.astype(complex)
            f = self._rule(pc, tc, yv.value + 1j * h * dy, gv.value + 1j * h * dg)
            out.append((np.real(f), np.imag(f) / h))
        return PropertyValue(out[0][0], out[0][1], out[1][1])
