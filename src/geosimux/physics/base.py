"""Interface of a physics block (docs/02 §2.6). Implementations: the mechanics, thermal and
hydraulics blocks. Interface only in the scaffold.

A block owns one balance equation. It contributes its residual (spec 01 H.1–H.3) and declares
which quadrature fields it reads, so the coupled problem can assemble the Jacobian table of
spec 01 §H.3 from the constitutive tangents rather than by differentiating through the return
map (which UFL cannot do).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

if TYPE_CHECKING:
    import ufl

FieldName = Literal["M", "H", "T"]


@dataclass(frozen=True)
class FieldContext:
    """Symbols available to a block when it builds forms.

    Attributes
    ----------
    trial
        Current iterate of each active field (``ufl`` expressions from the mixed function).
    previous
        Committed values at ``t_n``.
    test
        Test functions per field.
    quadrature
        Quadrature-space mirrors of integration-point fields (σ', tangents, Δε_v^in, D_int, φ).
    dt
        Time step as a ``dolfinx.fem.Constant`` so forms are not recompiled when it changes.
    measures
        ``dx`` with the quadrature metadata of spec 01 §H.1, and ``ds`` with facet tags.
    """

    trial: Mapping[FieldName, Any]
    previous: Mapping[FieldName, Any]
    test: Mapping[FieldName, Any]
    quadrature: Mapping[str, Any]
    dt: Any
    measures: Mapping[str, Any]


class PhysicsBlock(ABC):
    """One balance law of the THM system."""

    field: FieldName

    @abstractmethod
    def residual(self, ctx: FieldContext) -> ufl.Form:
        """Residual contribution R_field (spec 01 H.1, H.2 or H.3), already multiplied by Δt
        where the spec does so."""

    @abstractmethod
    def jacobian(self, ctx: FieldContext, wrt: FieldName) -> ufl.Form | None:
        """Block ∂R_field/∂wrt assembled from quadrature tangents (spec 01 §H.3), or ``None``."""

    @property
    @abstractmethod
    def required_quadrature_fields(self) -> tuple[str, ...]:
        """Names of quadrature mirrors this block reads."""

    def assembled_terms(self, active_fields: frozenset[str]) -> tuple[str, ...]:
        """Coupling terms (ids of :data:`geosimux.coupling.terms.COUPLING_TERMS`) this block
        actually assembles for the given active fields. Recorded in every run manifest, so the
        retained/neglected list is what was assembled, not what was configured."""
        return ()
