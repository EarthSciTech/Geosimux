"""Two-phase split of a gas–water–NaCl mixture at local equilibrium (MP-A7).

Given the overall mass fraction z_g of the gas component in the mixture (water + NaCl + gas), the
NaCl molality m_s of the brine and the equilibrium mass fractions X_l^g (gas in brine) and X_g^w
(water in gas) at (p, T), the liquid mass fraction L of the mixture follows from the gas-component
balance (the lever rule):

    L X_l^g + (1 − L)(1 − X_g^w) = z_g   ⇒   L = (1 − X_g^w − z_g)/(1 − X_g^w − X_l^g).

Salt is in the liquid only. Both phases are present for X_l^g < z_g < 1 − X_g^w; at z_g ≤ X_l^g
the gas is fully dissolved (L = 1; the equilibrium fraction X_l^g is the appearance threshold of
the gas phase). Gas saturation from the phase volumes, S_g = (G/ρ_g)/(G/ρ_g + L/ρ_l).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from geosimux.fluids.constants import MOLAR_MASS
from geosimux.fluids.properties import FloatArray


@dataclass(frozen=True)
class Split:
    """Phase split (arrays)."""

    liquid: FloatArray
    """Liquid mass fraction L of the mixture (gas fraction G = 1 − L)."""
    saturation_gas: FloatArray
    """Gas saturation S_g."""
    liquid_composition: tuple[FloatArray, FloatArray, FloatArray]
    """(water, NaCl, gas) mass fractions of the liquid phase."""
    gas_composition: tuple[FloatArray, FloatArray]
    """(water, gas) mass fractions of the gas phase."""


def salt_mass_fraction(m_s: float, m_gas: FloatArray, gas: str) -> FloatArray:
    """NaCl mass fraction of the brine phase for molalities m_s (NaCl) and m_gas (dissolved gas)."""
    ms = m_s * MOLAR_MASS["NaCl"]
    return ms / (1.0 + ms + np.asarray(m_gas) * MOLAR_MASS[gas])


def split(
    z_gas: FloatArray,
    x_l_gas: FloatArray,
    x_g_water: FloatArray,
    x_l_salt: FloatArray,
    rho_l: FloatArray,
    rho_g: FloatArray,
) -> Split:
    """Liquid fraction, gas saturation and phase compositions; single-phase liquid if z ≤ X_l."""
    z, xl, xg, xs = (np.asarray(a, dtype=float) for a in (z_gas, x_l_gas, x_g_water, x_l_salt))
    if np.any(z >= 1.0 - xg):
        raise ValueError("no liquid at equilibrium: z_gas ≥ 1 − X_g^w")
    lv = np.where(z <= xl, 1.0, (1.0 - xg - z) / (1.0 - xg - xl))
    g = 1.0 - lv
    vg = g / np.asarray(rho_g)
    sg = vg / (vg + lv / np.asarray(rho_l))
    xl_eff = np.where(z <= xl, z, xl)  # undersaturated liquid holds all the gas
    xs_eff = np.where(z <= xl, xs * (1.0 - z) / (1.0 - xl), xs)  # salt-to-water ratio unchanged
    return Split(lv, sg, (1.0 - xl_eff - xs_eff, xs_eff, xl_eff), (xg, 1.0 - xg))
