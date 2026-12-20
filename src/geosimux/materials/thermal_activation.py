"""Normalised Arrhenius factors (spec 01 eq. B.4).

``Θ(T) = exp[−(Q/R)(1/T − 1/T₀)]`` equals 1 at the reference temperature ``T₀``, so rate
pre-factors keep the meaning "rate at ``T₀``" and stay at moderate magnitudes.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike

from geosimux.core.tensors import FloatArray

R_GAS = 8.314462618
"""Universal gas constant [J/(mol·K)]."""


def arrhenius_factor(temperature: ArrayLike, activation_energy: float, t_ref: float) -> FloatArray:
    """Normalised Arrhenius factor Θ(T) [-]. ``activation_energy`` in J/mol, temperatures in K."""
    t = np.asarray(temperature)
    t = t.astype(float) if not np.iscomplexobj(t) else t  # complex kept for complex-step checks
    if np.any(np.real(t) <= 0.0) or t_ref <= 0.0:
        raise ValueError("absolute temperatures must be positive")
    return np.exp(-(activation_energy / R_GAS) * (1.0 / t - 1.0 / t_ref))


def dlog_arrhenius_dT(temperature: ArrayLike, activation_energy: float) -> FloatArray:
    """d ln Θ / dT = Q / (R T²) [1/K]."""
    t = np.asarray(temperature)
    t = t.astype(float) if not np.iscomplexobj(t) else t
    return activation_energy / (R_GAS * t**2)
