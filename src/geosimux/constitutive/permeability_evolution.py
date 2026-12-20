"""Permeability evolution with plastic damage of the EDZ and optional self-sealing.

A wrapper around any level with the plastic variable ᾱ (state ``alpha_p``):

    κ_{n+1} = (κ_n + Δᾱ⁺)/(1 + Δt/τ_s),     k = k₀ exp(g κ),

Δᾱ⁺ the non-negative plastic increment of the step; τ_s an optional self-sealing time (no
relaxation if None). After Mánica et al. (2017), doi:10.1016/j.compgeo.2016.11.004, eq. (17),
with ᾱ in place of the plastic multiplier `[CHOICE]`. The factor is applied by the FEM at the
committed state (lagged, the damage path); the mechanical response is the base
level's, unchanged.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace

import numpy as np

from geosimux.constitutive.base import (
    ConstitutiveInputs,
    ConstitutiveModel,
    ConstitutiveResult,
    StateSpec,
    StateVariable,
)
from geosimux.core.tensors import FloatArray

KAPPA_K = StateVariable(
    "kappa_k", (), "-", "plastic variable of the permeability law after sealing"
)


@dataclass(frozen=True)
class PermeabilityEvolutionParameters:
    g: float
    """Rate g of k = k₀ exp(g κ) [-]."""
    tau_seal: float | None = None
    """Self-sealing time τ_s [s]; None: no sealing."""
    driver: str = "alpha_p"

    def __post_init__(self) -> None:
        if not self.g >= 0.0:
            raise ValueError("permeability evolution: g >= 0")
        if self.tau_seal is not None and not self.tau_seal > 0.0:
            raise ValueError("permeability evolution: tau_seal > 0 or None")


class PermeabilityEvolution(ConstitutiveModel):
    """k = k₀ exp(g κ) with κ the (sealed) accumulated plastic variable of the base level."""

    provides_permeability_factor = True

    def __init__(self, base: ConstitutiveModel, params: PermeabilityEvolutionParameters) -> None:
        if params.driver not in base.state_spec:
            raise ValueError(
                f"permeability evolution needs the state {params.driver!r} of the base level"
            )
        if "kappa_k" in base.state_spec:
            raise ValueError("state name 'kappa_k' clashes with the base level")
        self.base = base
        self.params = params
        self.level = base.level  # type: ignore[misc]
        self.needs_cell_geometry = base.needs_cell_geometry  # type: ignore[misc]
        for attr in ("elastic", "creep"):
            if hasattr(base, attr):
                setattr(self, attr, getattr(base, attr))

    @property
    def base_level(self) -> str:
        return self.base.level

    def nonlocal_lengths(self) -> dict[str, float]:
        return self.base.nonlocal_lengths()

    @property
    def state_spec(self) -> StateSpec:
        return StateSpec((*self.base.state_spec.variables, KAPPA_K))

    def reference_creep_rate(self, stress: FloatArray, temperature: FloatArray) -> FloatArray:
        return self.base.reference_creep_rate(stress, temperature)

    def factor(self, kappa: FloatArray) -> FloatArray:
        return np.asarray(np.exp(self.params.g * kappa), dtype=float)

    def update(
        self, inputs: ConstitutiveInputs, state_n: Mapping[str, FloatArray]
    ) -> ConstitutiveResult:
        p = self.params
        names = self.base.state_spec.names
        r = self.base.update(inputs, {k: state_n[k] for k in names})
        d_alpha = np.maximum(np.asarray(r.state[p.driver]) - np.asarray(state_n[p.driver]), 0.0)
        relax = 1.0 if p.tau_seal is None else 1.0 + inputs.dt / p.tau_seal
        kappa = (np.asarray(state_n["kappa_k"]) + d_alpha) / relax
        state = dict(r.state)
        state["kappa_k"] = kappa
        return replace(r, state=state, permeability_factor=self.factor(kappa))


__all__ = ["KAPPA_K", "PermeabilityEvolution", "PermeabilityEvolutionParameters"]
