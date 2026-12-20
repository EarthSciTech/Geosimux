"""The coupling terms of spec 01 §B as data, with their retention policy.

``always`` terms cannot be switched off from configuration. ``default_on``/``default_off``
terms map to :class:`geosimux.config.schema.CouplingFlags`. Physics blocks query
:func:`active_terms` instead of reading flags ad hoc, so the retained/neglected list in every
run manifest is exactly what was assembled.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

Retention = Literal["always", "default_on", "default_off"]


@dataclass(frozen=True)
class CouplingTerm:
    term_id: str
    name: str
    direction: str
    equation: str
    retention: Retention
    flag: str | None = None


COUPLING_TERMS: tuple[CouplingTerm, ...] = (
    CouplingTerm("C1", "effective stress", "H→M", "A.3", "always"),
    CouplingTerm("C2", "volumetric coupling α ∂ε_v/∂t", "M→H", "A.6", "always"),
    CouplingTerm("C3", "inelastic volumetric coupling α_in ∂ε_v^in/∂t", "M→H", "A.6", "always"),
    CouplingTerm("C4", "porosity evolution", "M→H", "B.1–B.2", "always"),
    CouplingTerm("C5", "permeability evolution", "H↔M", "B.3", "always"),
    CouplingTerm("C6", "thermal strain", "T→M", "C.3", "always"),
    CouplingTerm("C7", "thermal pressurisation β_d ∂T/∂t", "T→H", "A.6", "always"),
    CouplingTerm("C8", "heat advection", "H→T", "A.10", "always"),
    CouplingTerm("C9", "Arrhenius creep", "T→M", "D.4", "always"),
    CouplingTerm("C10", "Arrhenius static recovery", "T→M", "D.7, D.9", "always"),
    CouplingTerm(
        "C11",
        "temperature-dependent fluid",
        "T→H",
        "B.5",
        "default_on",
        "temperature_dependent_fluid",
    ),
    CouplingTerm(
        "C12", "dissipation heating", "M→T", "A.10, F.10", "default_on", "dissipation_heating"
    ),
    CouplingTerm(
        "C13",
        "reversible thermo-mechanical terms",
        "M,H→T",
        "A.10",
        "default_off",
        "reversible_thermal_coupling",
    ),
    CouplingTerm("C14", "porosity-dependent thermal properties", "M→T", "A.11", "always"),
)


def active_terms(processes: set[str], flags: dict[str, bool]) -> list[CouplingTerm]:
    """Terms assembled for a run, given active processes and the coupling flags."""
    out: list[CouplingTerm] = []
    for term in COUPLING_TERMS:
        fields = {ch for ch in term.direction if ch in "MHT"}
        if not fields <= processes:
            continue
        if term.retention == "always":
            out.append(term)
        else:
            assert term.flag is not None
            default = term.retention == "default_on"
            if flags.get(term.flag, default):
                out.append(term)
    return out
