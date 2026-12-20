"""Energy balance, conduction only (spec 01 H.3, A.10).

Residual, multiplied through by Δt as in (H.3):

    R_T = ∫ (ρc)_eff (T − T_n) θ dx + Δt ∫ λ_eff ∇T · ∇θ dx − Δt ∫ Q_T θ dx
          + Δt Σ_k ∫_{Γ_k} q̄_T,k θ ds,

with q̄_T the prescribed outward heat flux [W/m²]. Advection by the Darcy velocity, the
dissipation source χ_D D_int, SUPG and the reversible thermo-mechanical terms of (H.3) are not
in this block yet; with them absent the block is the classical heat equation that
B-07 verifies.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from dataclasses import field as dc_field
from typing import Any

from geosimux.physics.base import FieldContext, FieldName, PhysicsBlock


@dataclass
class HeatConduction(PhysicsBlock):
    """Transient isotropic heat conduction.

    Parameters
    ----------
    volumetric_heat_capacity
        (ρc)_eff [J/(m³·K)].
    conductivity
        λ_eff [W/(m·K)].
    source
        Q_T [W/m³] as a float or UFL expression.
    fluxes
        ``(q̄_T, ds)`` pairs: prescribed outward heat flux [W/m²] and its boundary measure.
    """

    volumetric_heat_capacity: float
    conductivity: float
    source: Any = 0.0
    fluxes: Sequence[tuple[Any, Any]] = dc_field(default_factory=tuple)
    field: FieldName = "T"

    def residual(self, ctx: FieldContext) -> Any:
        import ufl

        temp, temp_n, theta = ctx.trial["T"], ctx.previous["T"], ctx.test["T"]
        dx, dt = ctx.measures["dx"], ctx.dt
        form = (
            self.volumetric_heat_capacity * (temp - temp_n) * theta * dx
            + dt * self.conductivity * ufl.inner(ufl.grad(temp), ufl.grad(theta)) * dx
        )
        if not (isinstance(self.source, float | int) and self.source == 0):
            form = form - dt * self.source * theta * dx
        for flux, ds in self.fluxes:
            form = form + dt * flux * theta * ds
        return form

    def jacobian(self, ctx: FieldContext, wrt: FieldName) -> None:
        """``None``: linear block; the problem differentiates with UFL."""
        return None

    @property
    def required_quadrature_fields(self) -> tuple[str, ...]:
        return ()
