"""Plain-data parameter sets consumed by constitutive models.

These are deliberately decoupled from the YAML/pydantic configuration layer: models depend
only on SI floats, so they can be unit-tested and reused without the configuration system.
:mod:`geosimux.constitutive.registry` builds them from validated material configurations.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np

SIGMA_REF = 1.0e6
"""Normalising stress σ_ref of the rate function [Pa] (spec 01 §13.2)."""


DEFAULT_REFERENCE_TEMPERATURE = 293.15
"""Reference temperature T₀ [K] used only when a material has no thermal block (isothermal runs).

It enters only through T − T₀ in thermal strain and Arrhenius normalisation; with no thermal block
both are inactive, so the value has no physical effect.
"""


@dataclass(frozen=True)
class ThermoElasticParameters:
    """Isotropic thermoelastic skeleton: K_d, G [Pa]; volumetric β_s [1/K]; T₀ [K]."""

    bulk_modulus: float
    shear_modulus: float
    thermal_expansion: float = 0.0
    t_ref: float = DEFAULT_REFERENCE_TEMPERATURE

    def __post_init__(self) -> None:
        if self.bulk_modulus <= 0.0 or self.shear_modulus <= 0.0:
            raise ValueError("elastic moduli must be positive")
        if self.t_ref <= 0.0:
            raise ValueError("reference temperature must be positive (absolute)")


@dataclass(frozen=True)
class CreepParameters:
    """Rate function (spec 01 D.4): A [1/s], n [-], σ_t [Pa], Q [J/mol], σ_ref [Pa]."""

    rate_factor: float
    stress_exponent: float
    threshold: float = 0.0
    activation_energy: float = 0.0
    sigma_ref: float = SIGMA_REF

    def __post_init__(self) -> None:
        if self.rate_factor < 0.0:
            raise ValueError("A must be non-negative")
        if self.stress_exponent < 1.0:
            raise ValueError("n must be >= 1")
        if self.threshold < 0.0 or self.activation_energy < 0.0:
            raise ValueError("sigma_t and Q must be non-negative (spec 01 §F.5)")


@dataclass(frozen=True)
class VolumetricCouplingParameters:
    """Creep volumetric coupling β_c (spec 01 D.3, F.13)."""

    form: Literal["none", "constant", "compaction"] = "none"
    beta_c: float = 0.0
    beta_c0: float = 0.0
    sigma_c: float = math.inf


@dataclass(frozen=True)
class PoroCouplingParameters:
    """Biot α and inelastic α_in, used for σ''_m = σ'_m + (α_in − α)p (spec 01 F.3)."""

    alpha: float = 0.0
    alpha_in: float = 1.0


@dataclass(frozen=True)
class AdditiveHardeningParameters:
    """L2a Voce hardening with static recovery (spec 01 D.7); τ_R=None disables recovery."""

    r0: float
    r_sat: float
    h_r: float
    tau_r: float | None
    activation_energy: float = 0.0


@dataclass(frozen=True)
class MultiplicativeHardeningParameters:
    """L2b strain hardening (spec 01 D.5, D.8): the rate is multiplied by exp(−c L(r)).

    ``form="power"`` (default): L(r) = ln((r₀ + r)/r₀), i.e. ((r₀ + r)/r₀)^(−c).
    ``form="exponential"``: L(r) = r/r₀, i.e. exp(−c r/r₀). This is the limit of the
    power form for c → ∞ at fixed r₀/c. Only γ* = r₀/c is identified, so use c = 1 and r₀ = γ*.
    """

    c: float
    r0: float
    tau_r: float | None
    activation_energy: float = 0.0
    form: str = "power"

    def __post_init__(self) -> None:
        if self.form not in ("power", "exponential"):
            raise ValueError("form must be 'power' or 'exponential'")

    def log_factor(self, r: Any) -> Any:
        """L(r): the rate factor is exp(−c L(r)). Works for complex r (complex-step tests)."""
        if self.form == "exponential":
            return r / self.r0
        return np.log((self.r0 + r) / self.r0)

    def dlog_factor(self, r: Any) -> Any:
        """dL/dr."""
        if self.form == "exponential":
            return 1.0 / self.r0 + 0.0 * r
        return 1.0 / (self.r0 + r)


@dataclass(frozen=True)
class KinematicHardeningParameters:
    """L3 Armstrong–Frederick back stress with static recovery (spec 01 D.9)."""

    c_x: float
    gamma_x: float
    tau_x: float | None
    activation_energy: float = 0.0


@dataclass(frozen=True)
class KelvinParameters:
    """Kelvin–Voigt viscoelastic branch (spec 01 C.4): G_K [Pa], η_K [Pa·s]."""

    shear_modulus: float
    viscosity: float
