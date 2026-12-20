"""Interface shared by every constitutive model (spec 01 §G.2, §14.1).

Contract
--------
``update(inputs, state_n)`` is a **pure function** of the inputs at ``t_{n+1}`` and the
committed state at ``t_n``:

* it must not modify ``state_n`` (the arrays it receives are read-only views);
* it returns the effective stress σ', the complete trial state and every tangent the
  monolithic Newton method needs (spec 01 §H.3);
* it raises :class:`geosimux.core.errors.LocalSolveFailure` instead of returning a partial
  result when the local solve fails anywhere.

Shapes: ``n`` integration points; tensors ``(n, 3, 3)``; tangents ``(n, 3, 3, 3, 3)``.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import ClassVar, TypedDict

import numpy as np
from numpy.typing import NDArray

from geosimux.core.tensors import FloatArray

IntArray = NDArray[np.int64]


@dataclass(frozen=True)
class StateVariable:
    """Declaration of one integration-point history variable.

    Attributes
    ----------
    name
        Identifier, used as the key in state dictionaries and output files.
    shape
        Per-point shape: ``()`` for scalars, ``(3, 3)`` for tensors.
    units
        SI unit string for documentation and output headers (``"-"`` if dimensionless).
    description
        One-line physical meaning, with the spec equation reference.
    initial
        Default initial value (broadcast to ``shape``).
    """

    name: str
    shape: tuple[int, ...]
    units: str
    description: str
    initial: float = 0.0


@dataclass(frozen=True)
class StateSpec:
    """Ordered collection of :class:`StateVariable` declarations for one model."""

    variables: tuple[StateVariable, ...] = ()

    def __post_init__(self) -> None:
        names = [v.name for v in self.variables]
        if len(set(names)) != len(names):
            raise ValueError(f"duplicate state variable names in {names}")

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(v.name for v in self.variables)

    def __getitem__(self, name: str) -> StateVariable:
        for v in self.variables:
            if v.name == name:
                return v
        raise KeyError(name)

    def __contains__(self, name: object) -> bool:
        return any(v.name == name for v in self.variables)


@dataclass(frozen=True)
class ConstitutiveInputs:
    """Kinematic and field inputs at ``t_{n+1}`` for ``n`` integration points.

    Attributes
    ----------
    strain
        Total small strain ε at ``t_{n+1}``, shape ``(n, 3, 3)`` [-].
    temperature
        Absolute temperature at ``t_{n+1}``, shape ``(n,)`` [K].
    pore_pressure
        Pore pressure at ``t_{n+1}`` (compression positive), shape ``(n,)`` [Pa]. Needed for
        the inelastic effective mean stress σ''_m (spec 01 F.3).
    dt
        Time increment ``t_{n+1} − t_n`` [s]. ``dt = 0`` means an instantaneous (elastic)
        update with no inelastic flow and no recovery (rate-independent plasticity still acts).
    cell_jacobian
        Optional cell Jacobian dx/dξ at each point, ``(n, 3, 3)`` (2D embedded with e_z), for
        models that need the element size (crack band). ``None`` at a material point.
    cell_kind
        ``"hexahedron"``, ``"tetrahedron"``, ``"quadrilateral"``, ``"triangle"`` or ``"none"``.
    points_per_cell
        Number of consecutive points that belong to one cell (the bridge orders points cell by
        cell); 1 at a material point. Used for element-wise damage.
    nonlocal_values
        Optional values of the nonlocal channels at each point, channel → ``(n,)``
        (``"eq"``: ē of gradient damage; ``"zeta"``, ``"alpha"``:). ``None`` at
        a material point: models then use their local source (the uniform-state limit).
    rate_multiplier
        Optional positive factor on the viscous (creep) rate at each point, ``(n,)``, held
        constant over the step: a chemical creep-rate factor F_chem.
        ``None`` means 1; models without a creep rate ignore it.
    """

    strain: FloatArray
    temperature: FloatArray
    pore_pressure: FloatArray
    dt: float
    cell_jacobian: FloatArray | None = None
    cell_kind: str = "none"
    points_per_cell: int = 1
    nonlocal_values: Mapping[str, FloatArray] | None = None
    rate_multiplier: FloatArray | None = None

    @property
    def n_points(self) -> int:
        return int(self.strain.shape[0])

    def __post_init__(self) -> None:
        n = self.strain.shape[0]
        if self.strain.shape != (n, 3, 3):
            raise ValueError(f"strain must have shape (n, 3, 3), got {self.strain.shape}")
        if self.temperature.shape != (n,) or self.pore_pressure.shape != (n,):
            raise ValueError("temperature and pore_pressure must have shape (n,)")
        if self.dt < 0.0:
            raise ValueError(f"dt must be non-negative, got {self.dt}")
        for name, v in (self.nonlocal_values or {}).items():
            if np.shape(v) != (n,):
                raise ValueError(f"nonlocal value {name!r} must have shape (n,)")
        if self.rate_multiplier is not None:
            m = np.asarray(self.rate_multiplier)
            if m.shape != (n,):
                raise ValueError("rate_multiplier must have shape (n,)")
            if not (np.all(np.isfinite(m)) and np.all(np.real(m) > 0.0)):
                raise ValueError("rate_multiplier must be finite and positive")


@dataclass
class NonlocalSource:
    """Local source s of a nonlocal channel and its sensitivities."""

    value: FloatArray
    """s at the points, ``(n,)``."""
    d_strain: FloatArray
    """ds/dε, ``(n, 3, 3)``."""
    d_temperature: FloatArray
    """ds/dT, ``(n,)``."""
    d_pressure: FloatArray
    """ds/dp, ``(n,)``."""
    d_nonlocal: dict[str, FloatArray] = field(default_factory=dict)
    """ds/ds̄_k per channel, ``(n,)`` (e.g. ᾱ depends on ᾱ̄ through the return)."""


@dataclass
class ConstitutiveResult:
    """Output of :meth:`ConstitutiveModel.update` (spec 01 §14.2).

    Attributes
    ----------
    stress
        Effective stress σ' at ``t_{n+1}`` (tension positive) [Pa], ``(n, 3, 3)``.
    state
        Complete trial state, keyed as in the model's :class:`StateSpec`.
    tangent
        Algorithmic tangent dσ'/dε [Pa], ``(n, 3, 3, 3, 3)``. Not symmetric in general.
    dstress_dtemperature
        dσ'/dT [Pa/K], ``(n, 3, 3)``.
    dstress_dpressure
        dσ'/dp [-], ``(n, 3, 3)``. Zero unless the flow rule depends on σ''_m.
    inelastic_volumetric_increment
        Δε_v^in over the step [-], ``(n,)``; enters the fluid mass balance (spec 01 H.2).
    dinelastic_volumetric_dstrain, dinelastic_volumetric_dtemperature,
    dinelastic_volumetric_dpressure
        Its sensitivities, ``(n, 3, 3)``, ``(n,)``, ``(n,)``.
    dissipation
        Intrinsic dissipation D_int over the step (spec 01 F.10) [W/m³], ``(n,)``.
    dgamma
        Equivalent creep strain increment Δγ [-], ``(n,)``; used by step control.
    recovery_increment
        Largest ``Δt·r·Θ`` over the static-recovery terms [-], ``(n,)``; used by step control.
    local_iterations
        Local Newton/bisection iterations per point, ``(n,)``.
    admissibility_violations
        Number of points where the volumetric dissipation condition (spec 01 F.12) failed.
    """

    stress: FloatArray
    state: dict[str, FloatArray]
    tangent: FloatArray
    dstress_dtemperature: FloatArray
    dstress_dpressure: FloatArray
    inelastic_volumetric_increment: FloatArray
    dinelastic_volumetric_dstrain: FloatArray
    dinelastic_volumetric_dtemperature: FloatArray
    dinelastic_volumetric_dpressure: FloatArray
    dissipation: FloatArray
    dgamma: FloatArray
    recovery_increment: FloatArray
    local_iterations: IntArray = field(default_factory=lambda: np.zeros(0, dtype=np.int64))
    admissibility_violations: int = 0
    permeability_factor: FloatArray | None = None
    """Optional multiplier of the permeability, ``(n)`` (damage); applied by the FEM
    at the next step (lagged at the committed state)."""
    nonlocal_sources: dict[str, NonlocalSource] = field(default_factory=dict)
    """Local sources of the nonlocal channels this model drives."""
    dstress_dnonlocal: dict[str, FloatArray] = field(default_factory=dict)
    """dσ'/ds̄_k per channel, ``(n, 3, 3)``; missing channels: zero."""
    dinelastic_volumetric_dnonlocal: dict[str, FloatArray] = field(default_factory=dict)
    """dΔε_v^in/ds̄_k per channel, ``(n,)``; missing channels: zero."""


class ConstitutiveModel(ABC):
    """Abstract base for every level of the constitutive family (spec 01 §D.1).

    Subclasses set :attr:`level` and :attr:`implemented`, declare their state through
    :attr:`state_spec`, and implement :meth:`update`.
    """

    level: ClassVar[str]
    """Nested-family level: ``"L0"``, ``"L1"``, ``"L2a"``, ``"L2b"``, ``"L3a"`` or ``"L3b"``."""

    implemented: ClassVar[bool] = True
    """``False`` for declared-but-not-yet-implemented levels."""

    needs_cell_geometry: ClassVar[bool] = False
    """``True`` if :meth:`update` uses ``inputs.cell_jacobian`` (crack band)."""

    provides_permeability_factor: ClassVar[bool] = False
    """``True`` if results carry ``permeability_factor`` (damage)."""

    def nonlocal_lengths(self) -> dict[str, float]:
        """Nonlocal channels this model drives and their lengths ℓ."""
        return {}

    @property
    @abstractmethod
    def state_spec(self) -> StateSpec:
        """Integration-point history variables carried by this model."""

    @abstractmethod
    def update(
        self, inputs: ConstitutiveInputs, state_n: Mapping[str, FloatArray]
    ) -> ConstitutiveResult:
        """Integrate from committed state ``state_n`` to ``t_{n+1}`` (backward Euler)."""

    def reference_creep_rate(self, stress: FloatArray, temperature: FloatArray) -> FloatArray:
        """Frozen-state creep strain rate ε̇^ref [1/s], shape (n, 3, 3).

        The rate of this level's own law at effective stress ``stress`` (n, 3, 3) and
        ``temperature`` (n,), with every internal variable held at its initial value. It is
        memoryless by construction and is the reference of the memory decomposition.
        """
        raise NotImplementedError(f"{self.level}: no frozen-state reference rate")

    def initial_state(self, n_points: int) -> dict[str, FloatArray]:
        """Virgin initial state (spec 01 §I.4 option a)."""
        return {
            v.name: np.full((n_points, *v.shape), v.initial, dtype=float)
            for v in self.state_spec.variables
        }


class ZeroCouplingFields(TypedDict):
    """Keyword arguments of :class:`ConstitutiveResult` returned by :func:`zero_result_fields`."""

    dstress_dpressure: FloatArray
    inelastic_volumetric_increment: FloatArray
    dinelastic_volumetric_dstrain: FloatArray
    dinelastic_volumetric_dtemperature: FloatArray
    dinelastic_volumetric_dpressure: FloatArray


def zero_result_fields(n: int) -> ZeroCouplingFields:
    """Zero-filled sensitivity arrays shared by models without volumetric creep coupling."""
    return {
        "dstress_dpressure": np.zeros((n, 3, 3)),
        "inelastic_volumetric_increment": np.zeros(n),
        "dinelastic_volumetric_dstrain": np.zeros((n, 3, 3)),
        "dinelastic_volumetric_dtemperature": np.zeros(n),
        "dinelastic_volumetric_dpressure": np.zeros(n),
    }
