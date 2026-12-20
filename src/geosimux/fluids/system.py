"""Phases, components and fluid systems.

A *phase* is a thermodynamically distinguishable fluid state; a *component* is a conserved
chemical constituent that may be present in several phases. Which component may appear in which
phase is part of the system definition: an immiscible system puts every component in exactly one
phase, a partially miscible one lets the gas dissolve in the liquid and water evaporate into the
gas.

The aqueous solvent of brine systems is a **brine pseudo-component** (water + NaCl at a uniform,
constant molality;-8): its molar mass is that of water, and its mass includes the
dissolved salt. Water evaporating into the gas phase is counted as brine (the salinity change this
implies is neglected and bounded in Stage D).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Literal

from geosimux.core.errors import ConfigurationError
from geosimux.fluids.constants import MOLAR_MASS

PhaseKind = Literal["aqueous", "nonaqueous"]


@dataclass(frozen=True)
class Component:
    """A conserved chemical component.

    Attributes
    ----------
    name
        Identifier used in configurations and outputs (``"brine"``, ``"CO2"``, ``"H2"``, …).
    molar_mass
        Molar mass [kg/mol] of the species that carries the component (for the brine
        pseudo-component: water).
    """

    name: str
    molar_mass: float

    def __post_init__(self) -> None:
        if not self.name:
            raise ConfigurationError("component name must not be empty")
        if not self.molar_mass > 0.0:
            raise ConfigurationError(f"component {self.name!r}: molar mass must be positive")


@dataclass(frozen=True)
class Phase:
    """A fluid phase: ``"aqueous"`` (liquid l) or ``"nonaqueous"`` (gas or CO₂-rich fluid g)."""

    name: str
    kind: PhaseKind


@dataclass(frozen=True)
class FluidSystem:
    """N phases, C components, and the phases each component may occupy.

    Attributes
    ----------
    name
        Identifier of the system.
    phases
        One to three phases. Stages A–H use ("l", "g").
    components
        At least one component.
    presence
        Component name → names of the phases in which it may be present.
    salinity_molality
        NaCl molality of the aqueous solvent [mol/kg water] (uniform, constant;-8).
    """

    name: str
    phases: tuple[Phase, ...]
    components: tuple[Component, ...]
    presence: Mapping[str, tuple[str, ...]]
    salinity_molality: float = 0.0
    _phase_index: Mapping[str, int] = field(init=False, repr=False, compare=False)
    _component_index: Mapping[str, int] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if not 1 <= len(self.phases) <= 3:
            raise ConfigurationError("a fluid system has one to three phases")
        if not self.components:
            raise ConfigurationError("a fluid system needs at least one component")
        pnames = [p.name for p in self.phases]
        cnames = [c.name for c in self.components]
        if len(set(pnames)) != len(pnames) or len(set(cnames)) != len(cnames):
            raise ConfigurationError("phase and component names must be unique")
        if sum(p.kind == "aqueous" for p in self.phases) > 1:
            raise ConfigurationError("at most one aqueous phase")
        if self.salinity_molality < 0.0:
            raise ConfigurationError("salinity molality must be non-negative")
        if set(self.presence) != set(cnames):
            raise ConfigurationError("presence must list every component exactly once")
        for c, ph in self.presence.items():
            if not ph or not set(ph) <= set(pnames):
                raise ConfigurationError(f"component {c!r}: unknown or empty phase list {ph}")
        for p in pnames:
            if not any(p in ph for ph in self.presence.values()):
                raise ConfigurationError(f"phase {p!r} holds no component")
        object.__setattr__(self, "presence", MappingProxyType(dict(self.presence)))
        object.__setattr__(
            self, "_phase_index", MappingProxyType({n: i for i, n in enumerate(pnames)})
        )
        object.__setattr__(
            self, "_component_index", MappingProxyType({n: i for i, n in enumerate(cnames)})
        )

    @property
    def n_phases(self) -> int:
        return len(self.phases)

    @property
    def n_components(self) -> int:
        return len(self.components)

    def phase_index(self, name: str) -> int:
        return self._phase_index[name]

    def component_index(self, name: str) -> int:
        return self._component_index[name]

    def component(self, name: str) -> Component:
        return self.components[self._component_index[name]]

    def present(self, component: str, phase: str) -> bool:
        """Whether ``component`` may be present in ``phase``."""
        return phase in self.presence[component]

    @property
    def miscible(self) -> bool:
        """True if some component may be present in more than one phase."""
        return any(len(ph) > 1 for ph in self.presence.values())


# ---------------------------------------------------------------- predefined systems
def _brine() -> Component:
    return Component("brine", MOLAR_MASS["H2O"])


def _phases(names: Sequence[str] = ("l", "g")) -> tuple[Phase, ...]:
    kinds: dict[str, PhaseKind] = {"l": "aqueous", "g": "nonaqueous"}
    return tuple(Phase(n, kinds[n]) for n in names)


def single_phase_water(salinity_molality: float = 0.0) -> FluidSystem:
    """One aqueous phase, one component (the single-phase limit)."""
    return FluidSystem(
        "water",
        _phases(("l",)),
        (_brine(),),
        {"brine": ("l",)},
        salinity_molality,
    )


def immiscible_water_gas(gas: str = "CO2", salinity_molality: float = 0.0) -> FluidSystem:
    """Two phases, no mass transfer: brine only in l, the gas only in g (Stage B)."""
    return FluidSystem(
        f"immiscible-brine-{gas}",
        _phases(),
        (_brine(), Component(gas, MOLAR_MASS[gas])),
        {"brine": ("l",), gas: ("g",)},
        salinity_molality,
    )


def brine_gas(gas: str, salinity_molality: float = 0.0) -> FluidSystem:
    """Two phases with mutual solubility: the gas dissolves in l, water evaporates into g."""
    if gas not in ("CO2", "H2", "CH4", "air"):
        raise ConfigurationError(f"no equilibrium model for gas {gas!r} (CO2, H2, CH4 or air)")
    return FluidSystem(
        f"brine-{gas}",
        _phases(),
        (_brine(), Component(gas, MOLAR_MASS[gas])),
        {"brine": ("l", "g"), gas: ("l", "g")},
        salinity_molality,
    )
