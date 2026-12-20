"""Quasi-static momentum balance, level L0 (spec 01 H.1, A.3, C.3).

Residual (plane strain, tension-positive stress, compression-positive pore pressure):

    R_u = ∫ (σ'(u, T) − α p I) : ∇ˢw dx − Σ_k ∫_{Γ_k} t̄_k · w ds,
    σ'  = λ tr ε I + 2G ε − K β_s (T − T₀) I,     ε = ∇ˢu,

with β_s the *volumetric* thermal expansion (spec 01 C.3), so ε_th = (β_s/3)(T − T₀) I.
The pore-pressure term is present only when field ``"H"`` is active, the thermal term only when
``"T"`` is active. Body force (ρ_b g) is not included in this block yet: no baseline problem
needs it, and it is recorded as a limitation.

This is the elastic reference block. Inelastic levels (L1–L3) replace σ' by the quadrature
mirror of the integration-point update (spec 01 §H.3); this block remains the
verified L0 limit of that path.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from dataclasses import field as dc_field
from typing import Any

from geosimux.constitutive.parameters import DEFAULT_REFERENCE_TEMPERATURE
from geosimux.physics.base import FieldContext, FieldName, PhysicsBlock


@dataclass
class ElasticMechanics(PhysicsBlock):
    """L0 momentum balance with Biot effective stress and volumetric thermal expansion.

    Parameters
    ----------
    bulk_modulus, shear_modulus
        Drained skeleton moduli K_d, G [Pa].
    biot_alpha
        Biot coefficient α [-]; used only if field ``"H"`` is active.
    thermal_expansion
        Volumetric skeleton expansion β_s [1/K]; used only if field ``"T"`` is active.
    reference_temperature
        T₀ [K] at which the thermal strain vanishes.
    tractions
        ``(t̄, ds)`` pairs: a UFL vector expression of the applied traction [Pa] and the
        measure of the boundary it acts on.
    """

    bulk_modulus: float
    shear_modulus: float
    biot_alpha: float = 0.0
    thermal_expansion: float = 0.0
    reference_temperature: float = DEFAULT_REFERENCE_TEMPERATURE
    tractions: Sequence[tuple[Any, Any]] = dc_field(default_factory=tuple)
    field: FieldName = "M"

    def effective_stress(self, ctx: FieldContext) -> Any:
        """σ'(u, T) as a UFL expression (spec 01 A.3, C.3)."""
        import ufl

        u = ctx.trial["M"]
        dim = len(u)
        eps = ufl.sym(ufl.grad(u))
        lam = self.bulk_modulus - 2.0 * self.shear_modulus / 3.0
        identity = ufl.Identity(dim)
        sigma = lam * ufl.tr(eps) * identity + 2.0 * self.shear_modulus * eps
        if "T" in ctx.trial and self.thermal_expansion != 0.0:
            sigma = (
                sigma
                - self.bulk_modulus
                * self.thermal_expansion
                * (ctx.trial["T"] - self.reference_temperature)
                * identity
            )
        return sigma

    def total_stress(self, ctx: FieldContext) -> Any:
        """σ = σ' − α p I (spec 01 A.3)."""
        import ufl

        sigma = self.effective_stress(ctx)
        if "H" in ctx.trial and self.biot_alpha != 0.0:
            sigma = sigma - self.biot_alpha * ctx.trial["H"] * ufl.Identity(len(ctx.trial["M"]))
        return sigma

    def residual(self, ctx: FieldContext) -> Any:
        import ufl

        w = ctx.test["M"]
        form = ufl.inner(self.total_stress(ctx), ufl.sym(ufl.grad(w))) * ctx.measures["dx"]
        for traction, ds in self.tractions:
            form = form - ufl.dot(traction, w) * ds
        return form

    def assembled_terms(self, active_fields: frozenset[str]) -> tuple[str, ...]:
        """C1 (effective stress) with ``H``; C6 (thermal strain) with ``T``."""
        terms = []
        if "H" in active_fields and self.biot_alpha != 0.0:
            terms.append("C1")
        if "T" in active_fields and self.thermal_expansion != 0.0:
            terms.append("C6")
        return tuple(terms)

    def jacobian(self, ctx: FieldContext, wrt: FieldName) -> None:
        """``None``: the block is linear in (u, p, T); the problem differentiates with UFL."""
        return None

    @property
    def required_quadrature_fields(self) -> tuple[str, ...]:
        return ()
