"""Porosity–permeability laws (spec 01 eqs. B.3a–c). All return ``k/k₀`` and its φ-derivative."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike

from geosimux.core.tensors import FloatArray

PermeabilityLawName = Literal["constant", "power", "kozeny_carman", "exponential"]


@dataclass(frozen=True)
class PermeabilityLaw:
    """Permeability multiplier ``k(φ)/k₀`` with ``k(φ₀) = k₀``.

    Attributes
    ----------
    law
        ``"constant"``, ``"power"`` (B.3a), ``"kozeny_carman"`` (B.3b) or ``"exponential"`` (B.3c).
    phi0
        Reference porosity [-].
    m_k
        Exponent of the power law [-].
    c_k
        Exponent coefficient of the exponential law [-].
    """

    law: PermeabilityLawName
    phi0: float
    m_k: float | None = None
    c_k: float | None = None

    def __post_init__(self) -> None:
        if not 0.0 < self.phi0 < 1.0:
            raise ValueError(f"phi0 must lie in (0, 1), got {self.phi0}")
        if self.law == "power" and self.m_k is None:
            raise ValueError("power law requires m_k")
        if self.law == "exponential" and self.c_k is None:
            raise ValueError("exponential law requires c_k")

    def multiplier(self, phi: ArrayLike) -> FloatArray:
        """``k(φ)/k₀``. Raises if any porosity leaves (0, 1) (spec 01 assumption A7)."""
        p = np.asarray(phi, dtype=float)
        if np.any((p <= 0.0) | (p >= 1.0)):
            raise ValueError("porosity left the admissible interval (0, 1)")
        if self.law == "constant":
            return np.ones_like(p)
        if self.law == "power":
            assert self.m_k is not None
            return (p / self.phi0) ** self.m_k
        if self.law == "kozeny_carman":
            return (p / self.phi0) ** 3 * ((1.0 - self.phi0) / (1.0 - p)) ** 2
        assert self.c_k is not None
        return np.exp(self.c_k * (p - self.phi0))

    def dmultiplier_dphi(self, phi: ArrayLike) -> FloatArray:
        """Derivative of :meth:`multiplier` with respect to porosity."""
        p = np.asarray(phi, dtype=float)
        m = self.multiplier(p)
        if self.law == "constant":
            return np.zeros_like(p)
        if self.law == "power":
            assert self.m_k is not None
            return m * self.m_k / p
        if self.law == "kozeny_carman":
            return m * (3.0 / p + 2.0 / (1.0 - p))
        assert self.c_k is not None
        return m * self.c_k
