"""Fluid mass balance with Darcy flow, linearised poroelastic form (spec 01 H.2, A.6).

Residual, multiplied through by Δt as in (H.2):

    R_p = ∫ [ (1/M)(p − p_n) + α ∇·(u − u_n) − β_d (T − T_n) ] ψ dx
          + Δt ∫ κ ∇p · ∇ψ dx − Δt ∫ q_f ψ dx + Δt Σ_k ∫_{Γ_k} q̄_k ψ ds,

with κ = k/μ_f the constant mobility [m²/(Pa·s)], q̄ the prescribed outward Darcy flux
(> 0 = outflow) and p compression-positive. The coupling term α ∇·Δu is present only when
field ``"M"`` is active and β_d (T − T_n) only when ``"T"`` is active.

Not in this block (each recorded): porosity and permeability evolution (spec 01
B.1–B.3, coupling terms C4–C5), gravity in Darcy's law, the inelastic volumetric term
(α_in − α)Δε_v^in, and temperature-dependent fluid properties. The baseline problems are the
linear poroelastic limit in which all of these vanish.

With Δt = 0 the residual reduces to the undrained response (1/M)Δp + α ∇·Δu = 0, which is
how the instantaneous loading step of B-08 and B-09 is computed.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from dataclasses import field as dc_field
from typing import Any

from geosimux.physics.base import FieldContext, FieldName, PhysicsBlock


@dataclass
class DarcyMassBalance(PhysicsBlock):
    """Linear poroelastic fluid mass balance.

    Parameters
    ----------
    biot_modulus
        M [Pa], with 1/M = φ/K_f + (α − φ)/K_s.
    biot_alpha
        α [-].
    mobility
        κ = k/μ_f [m²/(Pa·s)], constant.
    thermal_pressurisation
        β_d [1/K] multiplying (T − T_n); used only if field ``"T"`` is active.
    fluxes
        ``(q̄, ds)`` pairs: prescribed outward Darcy flux [m/s] and its boundary measure.
    """

    biot_modulus: float
    biot_alpha: float
    mobility: float
    thermal_pressurisation: float = 0.0
    fluxes: Sequence[tuple[Any, Any]] = dc_field(default_factory=tuple)
    field: FieldName = "H"

    def residual(self, ctx: FieldContext) -> Any:
        import ufl

        p, p_n, psi = ctx.trial["H"], ctx.previous["H"], ctx.test["H"]
        dx, dt = ctx.measures["dx"], ctx.dt
        storage = (p - p_n) / self.biot_modulus
        if "M" in ctx.trial and self.biot_alpha != 0.0:
            storage = storage + self.biot_alpha * ufl.div(ctx.trial["M"] - ctx.previous["M"])
        if "T" in ctx.trial and self.thermal_pressurisation != 0.0:
            storage = storage - self.thermal_pressurisation * (ctx.trial["T"] - ctx.previous["T"])
        form = storage * psi * dx + dt * self.mobility * ufl.inner(ufl.grad(p), ufl.grad(psi)) * dx
        for flux, ds in self.fluxes:
            form = form + dt * flux * psi * ds
        return form

    def assembled_terms(self, active_fields: frozenset[str]) -> tuple[str, ...]:
        """C2 (α ∂ε_v/∂t) with ``M``; C7 (thermal pressurisation) with ``T``."""
        terms = []
        if "M" in active_fields and self.biot_alpha != 0.0:
            terms.append("C2")
        if "T" in active_fields and self.thermal_pressurisation != 0.0:
            terms.append("C7")
        return tuple(terms)

    def jacobian(self, ctx: FieldContext, wrt: FieldName) -> None:
        """``None``: linear block; the problem differentiates with UFL."""
        return None

    @property
    def required_quadrature_fields(self) -> tuple[str, ...]:
        return ()
