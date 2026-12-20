"""Competitive (extended Langmuir) adsorption of the gas groups on shale.

    q_κ = q_L,κ (f_κ/P_L,κ) / (1 + Σ_j f_j/P_L,j)      [mol/kg rock],

with f_κ the fugacity of group κ in the gas. Single-gas Langmuir parameters of CH₄ and CO₂ on four
shales from Heller & Zoback (2014), Table 2 (absolute adsorption, 40 °C; their isotherms were
fitted gas by gas, the extended form is the usual combination `[EST]`). Functions are
complex-safe (derivatives by complex step in the flow model).

Unit conversions (exact definitions): 1 psi = 6894.757293168 Pa; 1 short ton = 907.18474 kg;
1 scf = 0.028316846592 m³ of ideal gas at 60 °F (288.7056 K) and 14.696 psia (101325 Pa), i.e.
101325 · 0.028316846592/(R · 288.70556) mol.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from geosimux.fluids.constants import GAS_CONSTANT

PSI = 6894.757293168361
SHORT_TON = 907.18474
MOL_PER_SCF = 101325.0 * 0.028316846592 / (GAS_CONSTANT * ((60.0 - 32.0) / 1.8 + 273.15))

HELLER_ZOBACK_2014: dict[str, dict[str, tuple[float, float]]] = {
    # sample: gas → (P_L [psia], V_L [scf/ton]); Table 2, absolute adsorption at 40 °C
    "Barnett 31": {"CH4": (580.5, 74.4), "CO2": (475.1, 147.4)},
    "Eagle Ford 127": {"CH4": (694.7, 12.7), "CO2": (409.6, 33.1)},
    "Marcellus": {"CH4": (556.2, 28.3), "CO2": (263.2, 63.7)},
    "Montney": {"CH4": (1283.0, 54.3), "CO2": (456.0, 153.0)},
}
"""Heller, R., Zoback, M. (2014). J. Unconv. Oil Gas Resour. 8, 14–24,
https://doi.org/10.1016/j.juogr.2014.06.001, Table 2."""


@dataclass(frozen=True)
class Langmuir:
    """Single-gas Langmuir parameters: capacity q_L [mol/kg], pressure P_L [Pa]."""

    q_l: float
    p_l: float

    @classmethod
    def heller_zoback(cls, sample: str, gas: str) -> Langmuir:
        """Table 2 of Heller & Zoback (2014), converted to SI."""
        p_l_psia, v_l = HELLER_ZOBACK_2014[sample][gas]
        return cls(q_l=v_l * MOL_PER_SCF / SHORT_TON, p_l=p_l_psia * PSI)


def extended_langmuir(f: Any, params: list[Langmuir]) -> list[Any]:
    """Adsorbed amounts q_κ [mol/kg] for fugacities f[κ] [Pa] (complex-safe)."""
    den = 1.0 + sum(fk / pk.p_l for fk, pk in zip(f, params, strict=True))
    return [pk.q_l * (fk / pk.p_l) / den for fk, pk in zip(f, params, strict=True)]


def adsorption_strain(f: Any, params: list[Langmuir], eps_l: list[float]) -> Any:
    """Volumetric adsorption strain Σ ε_L,κ (f_κ/P_L,κ)/(1 + Σ_j f_j/P_L,j) (step 9)."""
    den = 1.0 + sum(fk / pk.p_l for fk, pk in zip(f, params, strict=True))
    return sum(e * (fk / pk.p_l) for fk, pk, e in zip(f, params, eps_l, strict=True)) / den


def selectivity(f: Any, params: list[Langmuir]) -> Any:
    """q_1/q_0 for two groups (A-1 check)."""
    q = extended_langmuir(f, params)
    return q[1] / q[0]


__all__ = [
    "HELLER_ZOBACK_2014",
    "MOL_PER_SCF",
    "PSI",
    "SHORT_TON",
    "Langmuir",
    "adsorption_strain",
    "extended_langmuir",
    "selectivity",
]
