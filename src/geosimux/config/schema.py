"""Configuration schemas (schema_version 1).

Two document kinds:

``MaterialConfig``
    One rock material: elasticity, poro-, fluid- and thermal properties, the constitutive
    level of the nested family (spec 01 §D) with its parameters, and provenance.
``MaterialPointCase`` / ``FemCase``
    A runnable case: what is loaded, how, for how long, with which numerics and outputs.

All quantities are converted to SI floats at validation (``geosimux.config.quantities``).
Admissibility conditions of spec 01 §13.1 are enforced here, so a model never receives
inadmissible parameters. Every model forbids unknown keys, which catches misspellings.
"""

from __future__ import annotations

import math
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationInfo, model_validator

from geosimux.config.quantities import (
    AbsoluteTemperature,
    ActivationEnergy,
    Density,
    Duration,
    FractureEnergy,
    HeatTransferCoefficient,
    LeakageCoefficient,
    Length,
    NonNegativeDuration,
    NonNegativePressure,
    NonNegativeRate,
    NonNegativeThermalExpansion,
    OpenFraction,
    Permeability,
    PositiveLength,
    PositivePressure,
    Pressure,
    RawQuantity,
    SpecificHeat,
    TemperatureGradient,
    TemperatureScale,
    ThermalConductivity,
    ThermalExpansion,
    Viscosity,
    to_si_value,
)
from geosimux.core import units as u
from geosimux.core.tensors import COMPONENTS

SCHEMA_VERSION = 1


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


# ============================================================================ materials
class Provenance(_Strict):
    """Where the parameter values come from. ``doi``: never invent sources."""

    source: str
    doi: str | None = None
    notes: str | None = None


class TransverseBlock(_Strict):
    """Transversely isotropic elasticity; ``axis`` is the bedding normal."""

    E_h: PositivePressure
    E_v: PositivePressure
    nu_hh: Annotated[float, Field(gt=-1.0, lt=1.0)]
    nu_vh: float
    G_vh: PositivePressure
    axis: tuple[float, float, float] = (0.0, 0.0, 1.0)

    def compliance6(self) -> Any:
        """Local Mandel compliance; raises ``ValueError`` when not positive definite."""
        from geosimux.core.tensors import transverse_compliance6

        return transverse_compliance6(self.E_h, self.E_v, self.nu_hh, self.nu_vh, self.G_vh)


class ElasticBlock(_Strict):
    """Give exactly one pair: (K_d, G) or (E, nu); or a ``transverse`` block."""

    K_d: PositivePressure | None = None
    G: PositivePressure | None = None
    E: PositivePressure | None = None
    nu: Annotated[float, Field(gt=-1.0, lt=0.5)] | None = None
    transverse: TransverseBlock | None = None

    @model_validator(mode="after")
    def _one_pair(self) -> ElasticBlock:
        kg = self.K_d is not None and self.G is not None
        enu = self.E is not None and self.nu is not None
        if self.transverse is not None:
            if kg or enu or any(v is not None for v in (self.K_d, self.G, self.E, self.nu)):
                raise ValueError("give either a transverse block or an isotropic pair, not both")
            self.transverse.compliance6()  # positive definiteness
            return self
        if kg == enu:
            raise ValueError("give exactly one complete pair: (K_d, G) or (E, nu)")
        return self

    @property
    def bulk_modulus(self) -> float:
        """Isotropic K; for transverse isotropy the Reuss bulk modulus 1/(I:𝕊:I)."""
        if self.transverse is not None:
            from geosimux.core.tensors import reuss_moduli6

            return reuss_moduli6(self.transverse.compliance6())[0]
        if self.K_d is not None:
            return self.K_d
        assert self.E is not None and self.nu is not None
        return self.E / (3.0 * (1.0 - 2.0 * self.nu))

    @property
    def shear_modulus(self) -> float:
        """Isotropic G; for transverse isotropy the Reuss shear modulus."""
        if self.transverse is not None:
            from geosimux.core.tensors import reuss_moduli6

            return reuss_moduli6(self.transverse.compliance6())[1]
        if self.G is not None:
            return self.G
        assert self.E is not None and self.nu is not None
        return self.E / (2.0 * (1.0 + self.nu))


class DensityBlock(_Strict):
    rho_s: Density


class PermeabilityBlock(_Strict):
    """Porosity–permeability law (spec 01 B.3)."""

    law: Literal["constant", "power", "kozeny_carman", "exponential"]
    k0: Permeability
    m_k: float | None = None
    c_k: float | None = None

    @model_validator(mode="after")
    def _law_parameters(self) -> PermeabilityBlock:
        if self.law == "power" and self.m_k is None:
            raise ValueError("permeability law 'power' requires m_k")
        if self.law == "exponential" and self.c_k is None:
            raise ValueError("permeability law 'exponential' requires c_k")
        return self


class PoroBlock(_Strict):
    """Biot poroelasticity. Give K_s or alpha (or both, consistently)."""

    K_s: PositivePressure | None = None
    alpha: Annotated[float, Field(gt=0.0, le=1.0)] | None = None
    phi0: OpenFraction
    alpha_in: Annotated[float, Field(gt=0.0, le=1.0)] = 1.0
    permeability: PermeabilityBlock

    @model_validator(mode="after")
    def _alpha_source(self) -> PoroBlock:
        if self.K_s is None and self.alpha is None:
            raise ValueError("poro block requires K_s or alpha")
        return self


class FluidBlock(_Strict):
    """Linearised pore fluid (spec 01 B.5). ``b_mu: null`` keeps viscosity constant."""

    K_f: PositivePressure
    rho_f0: Density
    mu_f0: Viscosity
    beta_f: ThermalExpansion
    c_f: SpecificHeat
    lambda_f: ThermalConductivity
    p_ref: Pressure = 0.0
    b_mu: TemperatureScale | None = None


class SkeletonExpansionBlock(_Strict):
    """Linear drained thermal expansion of the skeleton, transversely isotropic about the elastic
    ``transverse.axis``; levels L1A and L2bA."""

    parallel: NonNegativeThermalExpansion
    normal: NonNegativeThermalExpansion


class ThermalBlock(_Strict):
    beta_s: NonNegativeThermalExpansion
    c_s: SpecificHeat
    lambda_s: ThermalConductivity
    T0: AbsoluteTemperature
    skeleton_linear: SkeletonExpansionBlock | None = None


class CreepBlock(_Strict):
    """Rate function (spec 01 D.4). σ_ref is fixed at 1 MPa and is not configurable."""

    A: NonNegativeRate
    n: Annotated[float, Field(ge=1.0)]
    sigma_t: NonNegativePressure = 0.0
    Q: ActivationEnergy = 0.0


class VolumetricBlock(_Strict):
    """Creep volumetric coupling β_c (spec 01 D.3, F.13)."""

    form: Literal["none", "constant", "compaction"] = "none"
    beta_c: float = 0.0
    beta_c0: Annotated[float, Field(ge=0.0)] = 0.0
    sigma_c: PositivePressure | None = None

    @model_validator(mode="after")
    def _form_parameters(self) -> VolumetricBlock:
        if self.form == "none" and self.beta_c != 0.0:
            raise ValueError("form 'none' requires beta_c = 0")
        if self.form == "compaction" and self.sigma_c is None:
            raise ValueError("form 'compaction' (spec 01 F.13) requires sigma_c")
        return self


class AdditiveIsotropicBlock(_Strict):
    """L2a Voce hardening (spec 01 D.7). Static recovery exponent m_R = 1 in schema v1;
    ``tau_R: null`` disables static recovery."""

    form: Literal["additive_voce"]
    R0: NonNegativePressure = 0.0
    R_sat: PositivePressure
    h_R: NonNegativePressure
    tau_R: Duration | None = None
    Q_R: ActivationEnergy = 0.0

    @model_validator(mode="after")
    def _bounds(self) -> AdditiveIsotropicBlock:
        if not self.R_sat > self.R0:
            raise ValueError("admissibility requires 0 <= R0 < R_sat (spec 01 §F.5)")
        return self


class MultiplicativeIsotropicBlock(_Strict):
    """L2b strain hardening (spec 01 D.5). r0 is a calibrated strain scale.

    ``multiplicative_power``: rate × ((r₀ + r)/r₀)^(−c). ``multiplicative_exponential``
    rate × exp(−c r/r₀); only r₀/c is identified (use c = 1, r₀ = γ*).
    """

    form: Literal["multiplicative_power", "multiplicative_exponential"]
    c: Annotated[float, Field(ge=0.0)]
    r0: Annotated[float, Field(gt=0.0)]
    tau_R: Duration | None = None
    Q_R: ActivationEnergy = 0.0


class KinematicBlock(_Strict):
    """L3 Armstrong–Frederick back stress (spec 01 D.9); m_X = 1 in schema v1."""

    C_X: PositivePressure
    gamma_X: Annotated[float, Field(ge=0.0)]
    tau_X: Duration | None = None
    Q_X: ActivationEnergy = 0.0


class KelvinBlock(_Strict):
    G_K: PositivePressure
    eta_K: Viscosity


class PlasticityBlock(_Strict):
    """Rate-independent Drucker–Prager plasticity of levels EP and L1P.

    ``match`` selects how η, ξ, η̄ follow from the friction and dilation angles (degrees);
    ``direct`` takes η, ξ, η̄ as given.
    """

    model: Literal["drucker_prager", "mohr_coulomb"] = "drucker_prager"
    match: Literal["outer", "inner", "plane_strain", "direct"] = "outer"
    friction_angle_deg: Annotated[float, Field(ge=0.0, lt=90.0)] | None = None
    dilation_angle_deg: Annotated[float, Field(ge=0.0, lt=90.0)] | None = None
    eta: Annotated[float, Field(ge=0.0)] | None = None
    xi: Annotated[float, Field(gt=0.0)] | None = None
    eta_bar: Annotated[float, Field(ge=0.0)] | None = None
    cohesion: PositivePressure
    hardening: Literal["linear", "exponential"] = "linear"
    H: Pressure = 0.0
    c_res: NonNegativePressure = 0.0
    alpha_s: Annotated[float, Field(gt=0.0)] | None = None
    regularisation: Literal["none", "gradient"] = "none"
    """``gradient``: nonlocal hardening variable, channel ``alpha``."""
    length: PositiveLength | None = None
    over_nonlocal: Annotated[float, Field(ge=1.0)] = 2.0

    @model_validator(mode="after")
    def _parameters(self) -> PlasticityBlock:
        if (self.regularisation == "gradient") != (self.length is not None):
            raise ValueError(
                "plasticity: regularisation 'gradient' requires a length (and only it)"
            )
        if self.match == "direct":
            if self.eta is None or self.xi is None or self.eta_bar is None:
                raise ValueError("match 'direct' requires eta, xi and eta_bar")
        else:
            if self.friction_angle_deg is None or self.dilation_angle_deg is None:
                raise ValueError(f"match {self.match!r} requires friction and dilation angles")
            if self.dilation_angle_deg > self.friction_angle_deg:
                raise ValueError("admissibility requires dilation angle <= friction angle")
        if self.hardening == "exponential" and self.alpha_s is None:
            raise ValueError("exponential cohesion law requires alpha_s")
        return self


class TensileDamageBlock(_Strict):
    """Tensile damage driver: strength and fracture energy (crack band) or
    softening strain κ_s (gradient mode)."""

    f_t: PositivePressure
    G_f: FractureEnergy | None = None
    kappa_s: Annotated[float, Field(gt=0.0)] | None = None


class DilatantDamageBlock(_Strict):
    """Dilatant damage driver: ζ threshold and scale, crack-band reference."""

    zeta0: Annotated[float, Field(ge=0.0)] = 0.0
    zeta_D: Annotated[float, Field(gt=0.0)]
    D_max: Annotated[float, Field(gt=0.0, le=1.0)] = 0.99
    h_ref: PositiveLength | None = None


class PermeabilityEvolutionBlock(_Strict):
    """k = k₀ exp(g κ) from the accumulated plastic variable, optional sealing."""

    g: Annotated[float, Field(ge=0.0)]
    tau_seal: NonNegativeDuration | None = None
    """Self-sealing time τ_s; None (or 0): no sealing."""


class DamageBlock(_Strict):
    """Isotropic damage attachable to every level."""

    tensile: TensileDamageBlock | None = None
    dilatant: DilatantDamageBlock | None = None
    D_max: Annotated[float, Field(gt=0.0, lt=1.0)] = 0.99
    b_k: Annotated[float, Field(ge=0.0)] = 0.0
    band_width: Literal["projected", "reference"] = "projected"
    h_ref: PositiveLength | None = None
    eta_D: NonNegativeDuration = 0.0
    regularisation: Literal["crack_band", "gradient"] = "crack_band"
    length: PositiveLength | None = None
    """Nonlocal length ℓ of the gradient mode."""
    over_nonlocal: Annotated[float, Field(ge=1.0)] = 2.0
    """m of the over-nonlocal dilatant driver."""

    @model_validator(mode="after")
    def _driver(self) -> DamageBlock:
        if self.tensile is None and self.dilatant is None:
            raise ValueError("damage needs a tensile or a dilatant driver")
        t = self.tensile
        if self.regularisation == "gradient":
            if self.length is None or (t is not None and (t.kappa_s is None or t.G_f is not None)):
                raise ValueError(
                    "gradient damage needs a length and, for the tensile driver, "
                    "tensile.kappa_s (no G_f)"
                )
        elif self.length is not None or (
            t is not None and (t.G_f is None or t.kappa_s is not None)
        ):
            raise ValueError("crack-band damage needs tensile.G_f (no kappa_s, no length)")
        return self


IsotropicBlock = Annotated[
    AdditiveIsotropicBlock | MultiplicativeIsotropicBlock, Field(discriminator="form")
]

_LEVEL_REQUIREMENTS: dict[str, tuple[bool, str | None, bool]] = {
    # level: (creep required, isotropic form or None, kinematic required)
    "L0": (False, None, False),
    "L1": (True, None, False),
    "L2a": (True, "additive_voce", False),
    "L2b": (True, "multiplicative_power", False),
    "L3a": (True, "additive_voce", True),
    "L3b": (True, "multiplicative_power", True),
    "EP": (False, None, False),
    "L1P": (True, None, False),
    "MCC": (False, None, False),
    "L2aP": (True, "additive_voce", False),
    "L2bP": (True, "multiplicative_power", False),
    "L3aP": (True, "additive_voce", True),
    "L3bP": (True, "multiplicative_power", True),
    "MC": (False, None, False),
    "L1A": (True, None, False),
    "L2bA": (True, "multiplicative_power", False),
}
_PLASTIC_LEVELS = ("EP", "L1P", "L2aP", "L2bP", "L3aP", "L3bP", "MC")


class CamClayBlock(_Strict):
    """Modified Cam-Clay parameters of level MCC.

    Give either ``M`` or the critical-state friction angle (triaxial compression), and either
    ``chi`` = λ* − κ* or ``lambda``, ``kappa`` and ``e0`` (χ = (λ − κ)/(1 + e₀)).
    """

    M: Annotated[float, Field(gt=0.0)] | None = None
    friction_angle_deg: Annotated[float, Field(gt=0.0, lt=90.0)] | None = None
    chi: Annotated[float, Field(gt=0.0)] | None = None
    lambda_: float | None = Field(default=None, gt=0.0, alias="lambda")
    kappa: Annotated[float, Field(gt=0.0)] | None = None
    e0: Annotated[float, Field(gt=0.0)] | None = None
    p_c0: PositivePressure
    regularisation: Literal["none", "gradient"] = "none"
    """``gradient``: nonlocal ε_vc, channel ``alpha``."""
    length: PositiveLength | None = None
    over_nonlocal: Annotated[float, Field(ge=1.0)] = 2.0

    @model_validator(mode="after")
    def _choices(self) -> CamClayBlock:
        if (self.regularisation == "gradient") != (self.length is not None):
            raise ValueError("camclay: regularisation 'gradient' requires a length (and only it)")
        if (self.M is None) == (self.friction_angle_deg is None):
            raise ValueError("camclay: give exactly one of M and friction_angle_deg")
        given = [self.lambda_ is not None, self.kappa is not None, self.e0 is not None]
        if (self.chi is not None) == all(given) or (any(given) and not all(given)):
            raise ValueError("camclay: give chi, or lambda, kappa and e0 (not both)")
        if self.chi is None and not (self.lambda_ or 0.0) > (self.kappa or 0.0):
            raise ValueError("camclay: lambda must exceed kappa")
        return self

    @property
    def chi_value(self) -> float:
        if self.chi is not None:
            return self.chi
        assert self.lambda_ is not None and self.kappa is not None and self.e0 is not None
        return (self.lambda_ - self.kappa) / (1.0 + self.e0)


class HillBlock(_Strict):
    """Hill (1948) coefficients in the material frame; von Mises: ½ and 3/2."""

    F: Annotated[float, Field(ge=0.0)]
    G: Annotated[float, Field(ge=0.0)]
    H: Annotated[float, Field(ge=0.0)]
    L: Annotated[float, Field(gt=0.0)]
    M: Annotated[float, Field(gt=0.0)]
    N: Annotated[float, Field(gt=0.0)]
    axis: tuple[float, float, float] = (0.0, 0.0, 1.0)


class ConstitutiveBlock(_Strict):
    """Level of the nested family and its parameter blocks (spec 01 §D.1, §13.1)."""

    level: Literal[
        "L0",
        "L1",
        "L2a",
        "L2b",
        "L3a",
        "L3b",
        "EP",
        "L1P",
        "MCC",
        "L2aP",
        "L2bP",
        "L3aP",
        "L3bP",
        "MC",
        "L1A",
        "L2bA",
    ]
    equivalent_stress: Literal["von_mises", "hosford", "hill"] = "von_mises"
    # a >= 2: the flow direction derivative is singular at equal principal values for a < 2
    hosford_exponent: Annotated[float, Field(ge=2.0)] | None = None
    hill: HillBlock | None = None
    creep: CreepBlock | None = None
    volumetric: VolumetricBlock = VolumetricBlock()
    isotropic: IsotropicBlock | None = None
    kinematic: KinematicBlock | None = None
    kelvin: KelvinBlock | None = None
    plasticity: PlasticityBlock | None = None
    camclay: CamClayBlock | None = None
    damage: DamageBlock | None = None
    permeability_evolution: PermeabilityEvolutionBlock | None = None

    @model_validator(mode="after")
    def _level_consistency(self) -> ConstitutiveBlock:
        needs_creep, iso_form, needs_kin = _LEVEL_REQUIREMENTS[self.level]
        needs_plastic = self.level in _PLASTIC_LEVELS
        if needs_plastic != (self.plasticity is not None):
            raise ValueError(
                f"level {self.level} {'requires' if needs_plastic else 'forbids'} 'plasticity'"
            )
        if (self.level == "MCC") != (self.camclay is not None):
            raise ValueError(
                f"level {self.level} {'requires' if self.level == 'MCC' else 'forbids'} 'camclay'"
            )
        if needs_creep != (self.creep is not None):
            raise ValueError(
                f"level {self.level} {'requires' if needs_creep else 'forbids'} 'creep'"
            )
        actual_form = None if self.isotropic is None else self.isotropic.form
        if actual_form == "multiplicative_exponential":
            actual_form = "multiplicative_power"  # same levels; only the hardening function differs
        if actual_form != iso_form:
            raise ValueError(
                f"level {self.level} requires isotropic form {iso_form!r}, got {actual_form!r}"
            )
        if needs_kin != (self.kinematic is not None):
            raise ValueError(
                f"level {self.level} {'requires' if needs_kin else 'forbids'} 'kinematic'"
            )
        if self.plasticity is not None and (
            (self.level == "MC") != (self.plasticity.model == "mohr_coulomb")
        ):
            raise ValueError("level MC uses plasticity.model 'mohr_coulomb', and only it does")
        if self.level in ("L0", "EP", "MCC", "MC") and self.volumetric.form != "none":
            raise ValueError(f"{self.level} has no creep, so volumetric coupling must be 'none'")
        if (self.equivalent_stress == "hill") != (self.hill is not None):
            raise ValueError("the hill equivalent stress needs a hill block (and only it)")
        if self.level in ("L1A", "L2bA") and self.volumetric.form != "none":
            raise ValueError(f"{self.level} has deviatoric flow only: volumetric coupling 'none'")
        if self.equivalent_stress == "hosford" and self.hosford_exponent is None:
            raise ValueError(
                "hosford equivalent stress requires hosford_exponent (>= 4 recommended)"
            )
        return self


class InitialStateBlock(_Strict):
    """Initial internal state (spec 01 §I.4)."""

    option: Literal["virgin", "in_situ_steady", "user"] = "virgin"
    gamma_geo: Annotated[float, Field(ge=0.0)] | None = None


class MaterialConfig(_Strict):
    """One rock material (schema_version 1)."""

    schema_version: Literal[1]
    material_id: str
    description: str = ""
    synthetic: bool = False
    sign_convention: Literal["tension_positive"]
    provenance: Provenance
    elastic: ElasticBlock
    density: DensityBlock
    poro: PoroBlock | None = None
    fluid: FluidBlock | None = None
    thermal: ThermalBlock | None = None
    constitutive: ConstitutiveBlock
    initial_state: InitialStateBlock = InitialStateBlock()

    @model_validator(mode="after")
    def _cross_block(self) -> MaterialConfig:
        if self.poro is not None:
            alpha = self.biot_alpha
            if self.poro.K_s is not None and self.poro.alpha is not None:
                derived = 1.0 - self.elastic.bulk_modulus / self.poro.K_s
                if not math.isclose(derived, self.poro.alpha, rel_tol=1e-6, abs_tol=1e-9):
                    raise ValueError(
                        f"alpha={self.poro.alpha} inconsistent with 1 - K_d/K_s = {derived:.6g}"
                    )
            if not self.poro.phi0 <= alpha <= 1.0:
                raise ValueError(
                    f"admissibility requires phi0 <= alpha <= 1, got alpha={alpha:.6g}"
                )
            if self.fluid is None:
                raise ValueError("a poro block requires a fluid block")
        c = self.constitutive
        activation = [
            c.creep.Q if c.creep else 0.0,
            c.isotropic.Q_R if c.isotropic else 0.0,
            c.kinematic.Q_X if c.kinematic else 0.0,
        ]
        if any(q > 0.0 for q in activation) and self.thermal is None:
            raise ValueError("an activation energy > 0 requires a thermal block (for T0)")
        return self

    @property
    def biot_alpha(self) -> float:
        """Biot coefficient α (given, or derived as 1 − K_d/K_s); 0 without a poro block."""
        if self.poro is None:
            return 0.0
        if self.poro.alpha is not None:
            return self.poro.alpha
        assert self.poro.K_s is not None
        return 1.0 - self.elastic.bulk_modulus / self.poro.K_s


# ============================================================================ waveforms
class ConstantWave(_Strict):
    type: Literal["constant"]
    value: RawQuantity


class PiecewiseLinearWave(_Strict):
    type: Literal["piecewise_linear"]
    times: list[NonNegativeDuration]
    values: list[RawQuantity]

    @model_validator(mode="after")
    def _shapes(self) -> PiecewiseLinearWave:
        if len(self.times) < 2 or len(self.times) != len(self.values):
            raise ValueError("times and values need equal length >= 2")
        if any(b <= a for a, b in zip(self.times, self.times[1:], strict=False)):
            raise ValueError("times must be strictly increasing")
        return self


class TrapezoidalCycleWave(_Strict):
    """Spec 01 §I.3. Ramps must have non-zero duration."""

    type: Literal["trapezoidal_cycle"]
    low: RawQuantity
    high: RawQuantity
    t_ramp_up: Duration
    t_hold: NonNegativeDuration
    t_ramp_down: Duration
    t_dwell: NonNegativeDuration
    n_cycles: Annotated[int, Field(ge=1)]
    t_start: NonNegativeDuration = 0.0


class SinusoidalWave(_Strict):
    type: Literal["sinusoidal"]
    low: RawQuantity
    high: RawQuantity
    period: Duration
    n_cycles: Annotated[int, Field(ge=1)]
    t_start: NonNegativeDuration = 0.0


class StepSequenceWave(_Strict):
    """Multi-stage loading: ramp from ``initial`` to each level, then hold."""

    type: Literal["step_sequence"]
    initial: RawQuantity
    levels: list[RawQuantity]
    hold_durations: list[NonNegativeDuration]
    t_ramp: Duration

    @model_validator(mode="after")
    def _shapes(self) -> StepSequenceWave:
        if not self.levels or len(self.levels) != len(self.hold_durations):
            raise ValueError("levels and hold_durations need equal, non-zero length")
        return self


WaveformConfig = Annotated[
    ConstantWave | PiecewiseLinearWave | TrapezoidalCycleWave | SinusoidalWave | StepSequenceWave,
    Field(discriminator="type"),
]

_WAVE_VALUE_FIELDS = {
    "constant": ("value",),
    "piecewise_linear": ("values",),
    "trapezoidal_cycle": ("low", "high"),
    "sinusoidal": ("low", "high"),
    "step_sequence": ("initial", "levels"),
}


def resolve_wave_values(
    wave: Any, dimension: u.Dimension, *, strict: bool = False
) -> dict[str, float | list[float]]:
    """Convert the dimension-dependent value fields of a waveform to SI."""
    out: dict[str, float | list[float]] = {}
    for name in _WAVE_VALUE_FIELDS[wave.type]:
        raw = getattr(wave, name)
        if isinstance(raw, list):
            out[name] = [to_si_value(r, dimension, strict=strict) for r in raw]
        else:
            out[name] = to_si_value(raw, dimension, strict=strict)
    return out


def channel_dimension(target: str) -> u.Dimension:
    """Physical dimension of a load-channel target such as ``stress.xx`` or ``temperature``."""
    head = target.split(".", 1)[0]
    table = {
        "stress": u.PRESSURE,
        "strain": u.DIMENSIONLESS,
        "temperature": u.TEMPERATURE,
        "pore_pressure": u.PRESSURE,
    }
    if head not in table:
        raise ValueError(f"unknown load target {target!r}")
    return table[head]


class LoadChannel(_Strict):
    """A time-dependent prescribed value: ``target`` driven by ``waveform``."""

    target: str
    waveform: WaveformConfig

    @model_validator(mode="after")
    def _check_values(self, info: ValidationInfo) -> LoadChannel:
        strict = bool((info.context or {}).get("strict_units", False))
        resolve_wave_values(self.waveform, channel_dimension(self.target), strict=strict)
        return self


# ============================================================================ numerics
class TimeBlock(_Strict):
    """Adaptive time stepping (spec 01 §G.6)."""

    t_end: Duration
    dt_initial: Duration
    dt_min: Duration
    dt_max: Duration
    growth: Annotated[float, Field(gt=1.0)] = 1.5
    cut: Annotated[float, Field(gt=0.0, lt=1.0)] = 0.5
    dt_after_breakpoint: Duration | None = None
    target_newton_iterations: Annotated[int, Field(ge=1)] = 6
    max_newton_iterations: Annotated[int, Field(ge=1)] = 12
    max_dgamma: Annotated[float, Field(gt=0.0)] = 1e-3
    max_recovery_increment: Annotated[float, Field(gt=0.0)] = 0.2
    max_dslip: Annotated[float, Field(gt=0.0)] | None = None  # m per step
    max_dp: Annotated[float, Field(gt=0.0)] | None = None  # Pa per step
    max_dT: Annotated[float, Field(gt=0.0)] | None = None  # K per step

    @model_validator(mode="after")
    def _ordering(self) -> TimeBlock:
        if not self.dt_min <= self.dt_initial <= self.dt_max <= self.t_end:
            raise ValueError("require dt_min <= dt_initial <= dt_max <= t_end")
        return self


class OutputBlock(_Strict):
    directory: str = "results"
    every_n_steps: Annotated[int, Field(ge=1)] = 1
    write_state_checkpoints: bool = False


# ============================================================================ material point
class MaterialPointCase(_Strict):
    """Single integration point under mixed stress/strain control (spec 01 §I.5)."""

    schema_version: Literal[1]
    kind: Literal["material_point"]
    case_id: str
    description: str = ""
    sign_convention: Literal["tension_positive"]
    material: str
    control: dict[Literal["xx", "yy", "zz", "yz", "xz", "xy"], Literal["stress", "strain"]]
    loading: list[LoadChannel]
    drainage: Literal["drained"] = "drained"
    time: TimeBlock
    output: OutputBlock = OutputBlock()

    @model_validator(mode="after")
    def _control_matches_loading(self) -> MaterialPointCase:
        if set(self.control) != set(COMPONENTS):
            raise ValueError(f"control must specify all six components {COMPONENTS}")
        targets = [ch.target for ch in self.loading]
        if len(set(targets)) != len(targets):
            raise ValueError("each load target may appear only once")
        for comp, mode in self.control.items():
            if f"{mode}.{comp}" not in targets:
                raise ValueError(
                    f"component {comp} is {mode}-controlled but has no '{mode}.{comp}' channel"
                )
            other = "strain" if mode == "stress" else "stress"
            if f"{other}.{comp}" in targets:
                raise ValueError(f"component {comp} cannot be both stress- and strain-controlled")
        allowed = {f"{m}.{c}" for c, m in self.control.items()} | {"temperature", "pore_pressure"}
        unknown = set(targets) - allowed
        if unknown:
            raise ValueError(f"unexpected load targets {sorted(unknown)}")
        return self


# ============================================================================ FEM cases
class RectangleGeometry(_Strict):
    """Axis-aligned rectangle: boundaries left/right/bottom/top, region ``domain``."""

    generator: Literal["rectangle"]
    width: PositiveLength
    height: PositiveLength
    mesh_size: PositiveLength
    refine_boundary: Literal["left", "right", "bottom", "top"] | None = None
    refine_size: PositiveLength | None = None

    @property
    def dim(self) -> int:
        return 2

    def boundary_names(self) -> set[str]:
        return {"left", "right", "bottom", "top"}


class QuarterAnnulusGeometry(_Strict):
    """Quarter annulus (Lamé problem); boundaries ``inner``, ``outer``, ``x_axis``, ``y_axis``."""

    generator: Literal["quarter_annulus"]
    r_inner: PositiveLength
    r_outer: PositiveLength
    mesh_size: PositiveLength

    @model_validator(mode="after")
    def _radii(self) -> QuarterAnnulusGeometry:
        if not self.r_inner < self.r_outer:
            raise ValueError("r_inner must be smaller than r_outer")
        return self

    @property
    def dim(self) -> int:
        return 2

    def boundary_names(self) -> set[str]:
        return {"inner", "outer", "x_axis", "y_axis"}


CellType3D = Literal["tetrahedron", "hexahedron"]


class _Geometry3D(_Strict):
    """Common 3D options.

    ``mesher: structured`` uses the mapped-block meshes of :mod:`geosimux.geometry.structured`
    (tetrahedra by the 24-split, or hexahedra); ``gmsh`` generates unstructured tetrahedra.
    Hexahedra require ``structured``.
    """

    mesh_size: PositiveLength
    cell_type: CellType3D = "tetrahedron"
    mesher: Literal["structured", "gmsh"] = "structured"

    @property
    def dim(self) -> int:
        return 3

    @model_validator(mode="after")
    def _mesher(self) -> _Geometry3D:
        if self.cell_type == "hexahedron" and self.mesher != "structured":
            raise ValueError("hexahedral meshes require mesher: structured")
        return self


class BoxGeometry(_Geometry3D):
    """Box [0, Lx] × [0, Ly] × [0, Lz]; boundaries x_min … z_max, region ``domain``."""

    generator: Literal["box"]
    length_x: PositiveLength
    length_y: PositiveLength
    length_z: PositiveLength

    def boundary_names(self) -> set[str]:
        return {"x_min", "x_max", "y_min", "y_max", "z_min", "z_max"}


class SphereOctantGeometry(_Geometry3D):
    """Sphere octant x, y, z ≥ 0, solid (``r_inner`` omitted) or hollow.

    Boundaries: ``outer`` (r = radius), ``inner`` (r = r_inner, hollow only), and the symmetry
    planes ``symmetry_x`` (x = 0), ``symmetry_y``, ``symmetry_z``; region ``domain``.
    """

    generator: Literal["sphere_octant"]
    radius: PositiveLength
    r_inner: PositiveLength | None = None

    @model_validator(mode="after")
    def _radii(self) -> SphereOctantGeometry:
        if self.r_inner is not None and not self.r_inner < self.radius:
            raise ValueError("r_inner must be smaller than radius")
        return self

    def boundary_names(self) -> set[str]:
        names = {"outer", "symmetry_x", "symmetry_y", "symmetry_z"}
        return names | ({"inner"} if self.r_inner is not None else set())


GeometryConfig = Annotated[
    RectangleGeometry | QuarterAnnulusGeometry | BoxGeometry | SphereOctantGeometry,
    Field(discriminator="generator"),
]


class RegionMaterial(_Strict):
    region: str = "domain"
    material: str


class DiscretisationBlock(_Strict):
    """FE spaces (spec 01 §H.1)."""

    element_layout: Literal["mixed"] = "mixed"
    u_degree: Literal[2] = 2
    p_degree: Literal[1] = 1
    T_degree: Literal[1] = 1
    quadrature_degree: Annotated[int, Field(ge=1)] = 2
    advection_stabilisation: Literal["auto", "off", "supg"] = "auto"
    hypothesis: Literal["plane_strain", "axisymmetric", "three_dimensional"] = "plane_strain"
    """2D geometries: plane strain or axisymmetric; 3D geometries: ``three_dimensional``."""


class _BC(_Strict):
    boundary: str


class DisplacementBC(_BC):
    type: Literal["displacement"]
    components: list[Literal["x", "y", "z"]]
    waveform: WaveformConfig | None = None  # None means zero (fixed)


class RollerBC(_BC):
    type: Literal["roller"]
    component: Literal["x", "y", "z"]


class NormalLoadBC(_BC):
    """Compressive normal load of magnitude σ_L > 0: t̄ = −σ_L n (spec 01 §I.1)."""

    type: Literal["normal_compressive_load"]
    waveform: WaveformConfig


class RigidPlateBC(_BC):
    """Rigid, frictionless plate on a straight boundary: uniform normal displacement d(t) whose
    resultant equals −σ_L(t) × (boundary length), σ_L > 0 compressive; the tangential
    displacement is free. Implemented by superposition for linear problems
    and used by Mandel's problem (B-09); not yet available for nonlinear (inelastic) runs."""

    type: Literal["rigid_plate"]
    component: Literal["x", "y", "z"]
    waveform: WaveformConfig
    friction: Literal["frictionless"] = "frictionless"


class PorePressureBC(_BC):
    type: Literal["pore_pressure"]
    waveform: WaveformConfig


class FluidFluxBC(_BC):
    """Prescribed outward Darcy flux v_D·n [m/s]; zero means impermeable."""

    type: Literal["fluid_flux"]
    waveform: WaveformConfig


class TemperatureBC(_BC):
    type: Literal["temperature"]
    waveform: WaveformConfig


class HeatFluxBC(_BC):
    type: Literal["heat_flux"]
    waveform: WaveformConfig


class ConvectiveBC(_BC):
    type: Literal["convective"]
    h_T: HeatTransferCoefficient
    ambient_temperature: WaveformConfig


class FluidPressureWallBC(_BC):
    """One wall pressure p_w(t) acting consistently on all fields (spec 01 eq. I.1)."""

    type: Literal["fluid_pressure_wall"]
    p_w: WaveformConfig
    wall: Literal["permeable", "impermeable", "leaky"]
    leakage_coefficient: LeakageCoefficient | None = None
    wall_temperature: WaveformConfig | None = None
    h_T: HeatTransferCoefficient | None = None

    @model_validator(mode="after")
    def _consistency(self) -> FluidPressureWallBC:
        if (self.wall == "leaky") != (self.leakage_coefficient is not None):
            raise ValueError("leakage_coefficient is required for, and only for, a leaky wall")
        if (self.wall_temperature is None) != (self.h_T is None):
            raise ValueError("wall_temperature and h_T must be given together")
        return self


BoundaryConditionConfig = Annotated[
    DisplacementBC
    | RollerBC
    | NormalLoadBC
    | RigidPlateBC
    | PorePressureBC
    | FluidFluxBC
    | TemperatureBC
    | HeatFluxBC
    | ConvectiveBC
    | FluidPressureWallBC,
    Field(discriminator="type"),
]

_BC_FIELD = {
    "displacement": "M",
    "roller": "M",
    "normal_compressive_load": "M",
    "rigid_plate": "M",
    "pore_pressure": "H",
    "fluid_flux": "H",
    "temperature": "T",
    "heat_flux": "T",
    "convective": "T",
    "fluid_pressure_wall": "M",
}

_BC_DIMENSION = {
    "displacement": u.LENGTH,
    "normal_compressive_load": u.PRESSURE,
    "rigid_plate": u.PRESSURE,
    "pore_pressure": u.PRESSURE,
    "fluid_flux": u.VELOCITY,
    "temperature": u.TEMPERATURE,
    "heat_flux": u.HEAT_FLUX,
}


class UniformStressIC(_Strict):
    type: Literal["uniform"]
    xx: Pressure = 0.0
    yy: Pressure = 0.0
    zz: Pressure = 0.0
    xy: Pressure = 0.0
    yz: Pressure = 0.0
    xz: Pressure = 0.0


class GeostaticStressIC(_Strict):
    """Lithostatic vertical stress from overburden density and a constant ratio K0."""

    type: Literal["geostatic"]
    z_surface: Length
    rho_overburden: Density
    K0: Annotated[float, Field(gt=0.0)]
    vertical_axis: Literal["y", "z"] = "y"
    """``y`` in 2D, ``z`` in 3D."""


class UniformScalarIC(_Strict):
    type: Literal["uniform"]
    value: RawQuantity


class HydrostaticIC(_Strict):
    type: Literal["hydrostatic"]
    z_surface: Length
    p_surface: Pressure = 0.0


class GradientTemperatureIC(_Strict):
    type: Literal["gradient"]
    z_surface: Length
    T_surface: AbsoluteTemperature
    gradient: TemperatureGradient


class InitialConditions(_Strict):
    """Initial fields (spec 01 §I.4). Pressure/temperature entries are needed only if active."""

    stress: Annotated[UniformStressIC | GeostaticStressIC, Field(discriminator="type")]
    pore_pressure: (
        Annotated[UniformScalarIC | HydrostaticIC, Field(discriminator="type")] | None
    ) = None
    temperature: (
        Annotated[UniformScalarIC | GradientTemperatureIC, Field(discriminator="type")] | None
    ) = None
    internal_state: Literal["virgin", "in_situ_steady", "user"] = "virgin"
    spin_up_duration: NonNegativeDuration = 0.0


class CouplingFlags(_Strict):
    """Switchable couplings (spec 01 §B table). 'Always' couplings have no switch."""

    reversible_thermal_coupling: bool = False
    dissipation_heating: bool = True
    temperature_dependent_fluid: bool = True
    lag_permeability: bool = True
    lag_dissipation: bool = False


class BlockTolerance(_Strict):
    rtol: Annotated[float, Field(gt=0.0)] = 1e-8
    atol: Annotated[float, Field(ge=0.0)] = 1e-10
    stol: Annotated[float, Field(ge=0.0)] = 1e-10


FieldBlock = Literal["u", "p", "T"]


def _default_tolerances() -> dict[FieldBlock, BlockTolerance]:
    return {"u": BlockTolerance(), "p": BlockTolerance(), "T": BlockTolerance()}


class SolverBlock(_Strict):
    linear_solver: Literal["mumps_lu"] = "mumps_lu"
    max_newton_iterations: Annotated[int, Field(ge=1)] = 12
    tolerances: dict[FieldBlock, BlockTolerance] = Field(default_factory=_default_tolerances)


class FemCase(_Strict):
    """2D or 3D coupled THM case. ``status: design`` until the solver phase that runs it exists."""

    schema_version: Literal[1]
    kind: Literal["fem"]
    case_id: str
    description: str = ""
    status: Literal["design", "runnable"] = "design"
    benchmark_id: str | None = None
    sign_convention: Literal["tension_positive"]
    processes: list[Literal["M", "H", "T"]]
    geometry: GeometryConfig
    regions: list[RegionMaterial]
    discretisation: DiscretisationBlock = DiscretisationBlock()
    boundary_conditions: list[BoundaryConditionConfig]
    initial_conditions: InitialConditions
    time: TimeBlock
    coupling: CouplingFlags = CouplingFlags()
    solver: SolverBlock = SolverBlock()
    output: OutputBlock = OutputBlock()

    @model_validator(mode="after")
    def _consistency(self, info: ValidationInfo) -> FemCase:
        strict = bool((info.context or {}).get("strict_units", False))
        procs = set(self.processes)
        if "M" not in procs or len(procs) != len(self.processes):
            raise ValueError("processes must contain 'M' and no duplicates")
        names = self.geometry.boundary_names()
        dim = self.geometry.dim
        three_d = self.discretisation.hypothesis == "three_dimensional"
        if three_d != (dim == 3):
            raise ValueError(
                f"discretisation.hypothesis {self.discretisation.hypothesis!r} does not match "
                f"the {dim}D geometry {self.geometry.generator!r}"
            )
        for bc in self.boundary_conditions:
            components = (
                bc.components
                if isinstance(bc, DisplacementBC)
                else [bc.component]
                if isinstance(bc, RollerBC | RigidPlateBC)
                else []
            )
            if dim == 2 and "z" in components:
                raise ValueError(f"BC on {bc.boundary!r}: component z needs a 3D geometry")
            if bc.boundary not in names:
                raise ValueError(
                    f"boundary {bc.boundary!r} not produced by "
                    f"{self.geometry.generator}: {sorted(names)}"
                )
            field_needed = _BC_FIELD[bc.type]
            if field_needed not in procs:
                raise ValueError(f"BC '{bc.type}' needs process {field_needed}")
            if isinstance(bc, FluidPressureWallBC):
                _resolve(bc.p_w, u.PRESSURE, strict)
                if bc.wall != "impermeable" and "H" not in procs:
                    raise ValueError("a permeable or leaky wall needs process H")
                if bc.wall_temperature is not None:
                    if "T" not in procs:
                        raise ValueError("wall_temperature needs process T")
                    _resolve(bc.wall_temperature, u.TEMPERATURE, strict)
            elif isinstance(bc, ConvectiveBC):
                _resolve(bc.ambient_temperature, u.TEMPERATURE, strict)
            elif not isinstance(bc, RollerBC):
                wave = getattr(bc, "waveform", None)
                if wave is not None:
                    _resolve(wave, _BC_DIMENSION[bc.type], strict)
        ic = self.initial_conditions
        if dim == 2 and isinstance(ic.stress, UniformStressIC) and (ic.stress.yz or ic.stress.xz):
            raise ValueError("initial stress yz and xz must be zero in 2D")
        if isinstance(ic.stress, GeostaticStressIC) and ic.stress.vertical_axis != (
            "z" if dim == 3 else "y"
        ):
            raise ValueError("geostatic vertical_axis must be 'y' in 2D and 'z' in 3D")
        if "H" in procs and ic.pore_pressure is None:
            raise ValueError("process H requires initial_conditions.pore_pressure")
        if "T" in procs and ic.temperature is None:
            raise ValueError("process T requires initial_conditions.temperature")
        if isinstance(ic.pore_pressure, UniformScalarIC):
            to_si_value(ic.pore_pressure.value, u.PRESSURE, strict=strict)
        if isinstance(ic.temperature, UniformScalarIC):
            to_si_value(ic.temperature.value, u.TEMPERATURE, strict=strict)
        return self


def _resolve(wave: Any, dimension: u.Dimension, strict: bool) -> None:
    resolve_wave_values(wave, dimension, strict=strict)


CaseConfig = MaterialPointCase | FemCase
