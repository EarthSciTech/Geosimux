"""Physical constants used by the fluid layer.

Sources
-------
* Molar gas constant R = 8.314462618 J/(mol K): exact in the 2019 SI (CODATA 2018); the value
  already used in ``materials/thermal_activation.py``.
* Molar masses from IUPAC standard atomic weights (conventional values H 1.008, C 12.011,
  O 15.999, Na 22.990, Cl 35.45), rounded to the precision of those weights. They enter only
  unit conversions (mole ↔ mass fractions, molalities); their uncertainty (< 1e-4 relative) is
  far below every tolerance.
"""

from __future__ import annotations

from types import MappingProxyType

GAS_CONSTANT = 8.314462618
"""Molar gas constant R [J/(mol K)]."""

MOLAR_MASS = MappingProxyType(
    {
        "H2O": 18.015e-3,
        "CO2": 44.009e-3,
        "H2": 2.016e-3,
        "NaCl": 58.440e-3,
        "CH4": 16.043e-3,
        "N2": 28.0134e-3,
        "O2": 31.9988e-3,
        "Ar": 39.948e-3,
        "air": 28.9586e-3,
    }
)
"""Molar masses [kg/mol] (IUPAC conventional atomic weights; dry air as the pseudo-pure fluid of
Lemmon et al. 2000, doi:10.1063/1.1285884)."""
