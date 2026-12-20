"""Interface for fracture contact laws (stage 4, spec 01 §J.3). Interface only.

Implementations provide a hyperbolic normal closure and Coulomb friction enforced
by Nitsche or augmented Lagrangian with a semismooth-Newton active set, on zero-thickness
interfaces in a conforming cut mesh.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

from geosimux.core.tensors import FloatArray


@dataclass(frozen=True)
class ContactState:
    """Committed fracture state at interface quadrature points."""

    normal_gap: FloatArray
    slip: FloatArray
    sticking: FloatArray


class FractureContactLaw(ABC):
    """Normal and tangential traction–jump relations of a fracture."""

    @abstractmethod
    def normal_traction(self, normal_gap: FloatArray, fluid_pressure: FloatArray) -> FloatArray:
        """Effective normal traction σ'_N [Pa] (tension positive) as a function of the gap."""

    @abstractmethod
    def friction_bound(self, effective_normal_traction: FloatArray) -> FloatArray:
        """Coulomb bound μ⟨−σ'_N⟩ + c [Pa]."""
