"""Linearised pore-fluid properties (spec 01 eq. B.5)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike

from geosimux.core.tensors import FloatArray


@dataclass(frozen=True)
class LinearisedFluid:
    """Weakly compressible, thermally expanding fluid with Arrhenius-type viscosity.

    Attributes
    ----------
    bulk_modulus
        K_f [Pa].
    density_ref
        ρ_f0 at (p0, T0) [kg/m³].
    viscosity_ref
        μ_f0 at T0 [Pa·s].
    thermal_expansion
        Volumetric β_f [1/K].
    p_ref, t_ref
        Reference state [Pa], [K].
    viscosity_b
        b_μ [K] in μ_f = μ_f0 exp[b_μ(1/T − 1/T0)]; ``None`` keeps viscosity constant.
    """

    bulk_modulus: float
    density_ref: float
    viscosity_ref: float
    thermal_expansion: float
    p_ref: float
    t_ref: float
    viscosity_b: float | None = None

    def density(self, p: ArrayLike, t: ArrayLike) -> FloatArray:
        pa, ta = np.asarray(p, dtype=float), np.asarray(t, dtype=float)
        return self.density_ref * (
            1.0 + (pa - self.p_ref) / self.bulk_modulus - self.thermal_expansion * (ta - self.t_ref)
        )

    def viscosity(self, t: ArrayLike) -> FloatArray:
        ta = np.asarray(t, dtype=float)
        if self.viscosity_b is None:
            return np.full_like(ta, self.viscosity_ref)
        return self.viscosity_ref * np.exp(self.viscosity_b * (1.0 / ta - 1.0 / self.t_ref))
