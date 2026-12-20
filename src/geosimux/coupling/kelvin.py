"""Kelvin lowering of the water vapour fraction of the gas.

Over a curved meniscus the vapour pressure of the pore water is lowered,

    p_v = p_v,flat exp(−p_c M_w / (ρ_l R T)),

p_c = p_g − p_l ≥ 0 the capillary pressure, M_w the molar mass of water, ρ_l the liquid density
(Philip & de Vries 1957; Olivella et al. 1994, doi:10.1007/BF00613282) `[EST]`. The equilibrium
model of the flat interface gives the water MASS fraction X of the gas; the factor applies to
the vapour MOLE fraction y (ideal vapour), so the corrected mass fraction is

    y = (X/M_w) / (X/M_w + (1 − X)/M_g),   y_K = K y,   X_K = y_K M_w / (y_K M_w + (1 − y_K) M_g),

with M_g the molar mass of the non-aqueous gas component.

Two forms of the same expression: :func:`kelvin_ufl` for the variational forms (exact at the
iterate; UFL differentiates it) and :func:`kelvin_cells` for the cell arrays of the NumPy flux
assembly, with the derivatives with respect to p_l, S_g and T chained from the cell inputs (the
partial derivatives by complex step, exact to round-off).
"""

from __future__ import annotations

from typing import Any

import numpy as np

from geosimux.fluids.constants import GAS_CONSTANT, MOLAR_MASS

M_W = MOLAR_MASS["H2O"]


def _kelvin(x: Any, pc: Any, rho: Any, t: Any, m_g: float, exp: Any) -> Any:
    a = x / M_W
    b = (1.0 - x) / m_g
    y = a / (a + b)
    yk = exp(-pc * M_W / (rho * GAS_CONSTANT * t)) * y
    return yk * M_W / (yk * M_W + (1.0 - yk) * m_g)


def kelvin_ufl(x_flat: Any, pc: Any, rho_l: Any, t: Any, gas_molar_mass: float) -> Any:
    """UFL: water mass fraction of the gas over the curved interface."""
    import ufl

    return _kelvin(x_flat, pc, rho_l, t, gas_molar_mass, ufl.exp)


def kelvin_value(x_flat: Any, pc: Any, rho_l: Any, t: Any, gas_molar_mass: float) -> Any:
    """NumPy value (complex-safe)."""
    return _kelvin(x_flat, pc, rho_l, t, gas_molar_mass, np.exp)


def kelvin_cells(
    x: np.ndarray, dx_dpg: np.ndarray, dx_dt: np.ndarray,
    pc: np.ndarray, dpc_ds: np.ndarray,
    rho: np.ndarray, drho_dp: np.ndarray, drho_dt: np.ndarray,
    t: np.ndarray, gas_molar_mass: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Value and d/dp_l, d/dS_g, d/dT of the corrected mass fraction per cell.

    Inputs: the flat-interface fraction X with its derivatives in p_g and T (bridge entries), the
    capillary pressure and dp_c/dS_g, the liquid density with its derivatives in p_l and T, and
    the temperature. p_g = p_l + p_c, so ∂X/∂p_l = X_pg and ∂X/∂S_g gains X_pg dp_c/dS_g.
    """
    h = 1e-30
    args = [np.asarray(v, dtype=float) for v in (x, pc, rho, t)]
    parts = []
    for k in range(4):
        z = [a.astype(complex) for a in args]
        z[k] = z[k] + 1j * h * np.maximum(np.abs(args[k]), 1.0)
        parts.append(np.imag(kelvin_value(*z, gas_molar_mass)) / (h * np.maximum(np.abs(args[k]), 1.0)))
    f_x, f_pc, f_rho, f_t = parts
    val = kelvin_value(*args, gas_molar_mass)
    d_p = f_x * dx_dpg + f_rho * drho_dp
    d_s = (f_x * dx_dpg + f_pc) * dpc_ds
    d_t = f_x * dx_dt + f_rho * drho_dt + f_t
    return val, d_p, d_s, d_t
