"""Primitive boundary conditions and the consistent expansion of a fluid-pressure wall.

A pressure-controlled wall (cavern wall, borehole, open fracture face) is not three
independent conditions but one physical pressure acting on all fields (spec 01 eq. I.1):

* mechanics:  total traction −p_w(t) n;
* hydraulics: p = p_w (permeable) | v_D·n = 0 (impermeable) | v_D·n = c_L (p − p_w) (leaky);
* thermal:    Robin −λ∇T·n = h_T (T − T_w(t)) if a wall temperature is given.

:func:`expand_fluid_wall` produces exactly these primitives from one waveform object, which
prevents the common inconsistency of a traction without the matching hydraulic condition.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from geosimux.loading.waveforms import Waveform

Field = Literal["M", "H", "T"]


@dataclass(frozen=True)
class PrimitiveBC:
    """One condition on one field on one named boundary."""

    boundary: str
    field: Field
    kind: Literal[
        "dirichlet_u",
        "normal_traction",
        "dirichlet_p",
        "flux_p",
        "robin_p",
        "dirichlet_T",
        "flux_T",
        "robin_T",
    ]
    waveform: Waveform | None = None
    component: Literal["x", "y"] | None = None
    coefficient: float | None = None


def expand_fluid_wall(
    boundary: str,
    p_w: Waveform,
    wall: Literal["permeable", "impermeable", "leaky"],
    *,
    leakage_coefficient: float | None = None,
    wall_temperature: Waveform | None = None,
    h_T: float | None = None,
) -> list[PrimitiveBC]:
    """Primitive conditions equivalent to spec 01 eq. (I.1).

    The mechanical entry is a **total** normal traction of magnitude ``p_w`` in compression;
    the assembler applies it as t̄ = −p_w n.
    """
    out = [PrimitiveBC(boundary, "M", "normal_traction", p_w)]
    if wall == "permeable":
        out.append(PrimitiveBC(boundary, "H", "dirichlet_p", p_w))
    elif wall == "leaky":
        if leakage_coefficient is None or leakage_coefficient <= 0.0:
            raise ValueError("a leaky wall needs a positive leakage coefficient")
        out.append(PrimitiveBC(boundary, "H", "robin_p", p_w, coefficient=leakage_coefficient))
    elif wall != "impermeable":
        raise ValueError(f"unknown wall type {wall!r}")
    if (wall_temperature is None) != (h_T is None):
        raise ValueError("wall_temperature and h_T must be given together")
    if wall_temperature is not None:
        out.append(PrimitiveBC(boundary, "T", "robin_T", wall_temperature, coefficient=h_T))
    return out


def check_conflicts(bcs: list[PrimitiveBC]) -> None:
    """Reject two essential conditions on the same field, boundary and component."""
    seen: set[tuple[str, str, str | None]] = set()
    for bc in bcs:
        if bc.kind.startswith("dirichlet"):
            key = (bc.boundary, bc.kind, bc.component)
            if key in seen:
                raise ValueError(f"duplicate essential condition {key}")
            seen.add(key)
