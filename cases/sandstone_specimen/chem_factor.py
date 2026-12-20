"""Chemical creep-rate factor of the sandstone specimen cases.

ln F = (X_l / X_ref) * ln(A) * exp(-(E/R) (1/T - 1/T_ref))

X_l is the dissolved CO2 mass fraction in the liquid; X_ref the equilibrium X_l at 10 MPa,
75 C and 1 mol/kg NaCl (Spycher-Pruess model of geosimux); A the factor at X_l = X_ref and
T = T_ref; E the activation energy of the chemical effect (0 in the main block).
"""

from __future__ import annotations

import numpy as np

R_GAS = 8.314462618  # J/(mol K)
CHEM_XREF = 0.02992  # equilibrium X_l at 10 MPa, 348.15 K, 1 mol/kg NaCl (frozen)
CHEM_TREF = 348.15  # K


def chem_factor(x_l, t_k, a: float, e: float = 0.0, x_ref: float = CHEM_XREF,
                t_ref: float = CHEM_TREF) -> np.ndarray:
    """F_chem per cell. F = 1 exactly where X_l = 0; F > 0 for every finite input."""
    if not a > 0.0:
        raise ValueError("A must be positive")
    if not x_ref > 0.0:
        raise ValueError("X_ref must be positive")
    x = np.maximum(np.asarray(x_l, dtype=float), 0.0)
    t = np.asarray(t_k, dtype=float)
    theta = np.exp(-(e / R_GAS) * (1.0 / t - 1.0 / t_ref)) if e != 0.0 else np.ones_like(t)
    f = np.exp((x / x_ref) * np.log(a) * theta)
    return np.where(x > 0.0, f, 1.0)
