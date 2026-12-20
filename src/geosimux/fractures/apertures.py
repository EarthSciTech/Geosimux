"""Mechanical and hydraulic aperture and transmissivity (spec 01 eqs. J.1–J.3).

Pure functions on NumPy arrays, usable now for verification and later on the fracture submesh.
Barton's JRC relation for the hydraulic aperture is not included until its source is verified
``constant_ratio`` and ``identity`` are provided.
"""

from __future__ import annotations

from typing import Literal

import numpy as np
from numpy.typing import ArrayLike

from geosimux.core.tensors import FloatArray


def mechanical_aperture(
    normal_gap: ArrayLike,
    slip_norm: ArrayLike,
    *,
    a0: float,
    a_res: float,
    tan_dilation: float = 0.0,
) -> FloatArray:
    """a_m = max(a_res, a0 + g_N + tanψ_d ‖g_T‖) [m]; ``a_res > 0`` keeps transmissivity finite."""
    if a_res <= 0.0 or a0 < a_res:
        raise ValueError("require a_res > 0 and a0 >= a_res")
    g_n = np.asarray(normal_gap, dtype=float)
    g_t = np.asarray(slip_norm, dtype=float)
    if np.any(g_t < 0.0):
        raise ValueError("slip_norm must be non-negative")
    return np.maximum(a_res, a0 + g_n + tan_dilation * g_t)


def hydraulic_aperture(
    a_m: ArrayLike, *, law: Literal["identity", "constant_ratio"] = "identity", ratio: float = 1.0
) -> FloatArray:
    """a_h = f_h(a_m) [m]."""
    am = np.asarray(a_m, dtype=float)
    if law == "identity":
        return am.copy()
    if not 0.0 < ratio <= 1.0:
        raise ValueError("constant hydraulic/mechanical aperture ratio must lie in (0, 1]")
    return ratio * am


def transmissivity(a_h: ArrayLike) -> FloatArray:
    """Cubic law a_h³/12 [m³]; fracture flux = −(a_h³/(12 μ_f)) ∇_Γ p_f."""
    return np.asarray(a_h, dtype=float) ** 3 / 12.0
