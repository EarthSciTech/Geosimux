"""Wells and operating schedules for the shale flow model.

One bottom-hole pressure (BHP) unknown per well. Connections are cells (Peaceman index) or the
facets of a tag (half-cell transmissibility). Modes:

* ``"bhp"``: p_w = target;
* ``"rate"``: total mass rate of the rated components (producer) or of the injected stream
  (injector) = target, with an optional BHP limit (maximum for injectors, minimum for producers);
* ``"shut"``: connections closed, p_w = index-weighted cell pressure.

In 2D the model is per unit out-of-plane thickness: rates in kg/(s m), indices in m².
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

KINDS = ("producer", "injector")
MODES = ("bhp", "rate", "shut")


@dataclass(frozen=True)
class WellPeriod:
    """One period of a well schedule, active until ``end`` [s]."""

    end: float
    kind: str = "producer"
    mode: str = "bhp"
    target: float = 0.0
    """BHP [Pa] (mode "bhp") or mass rate [kg/s; kg/(s m) in 2D] (mode "rate"), positive."""
    limit: float | None = None
    """BHP limit of a rate-controlled well [Pa]: maximum (injector), minimum (producer)."""
    w_inj: float = 1.0
    """Injectant-group mass fraction of the injected gas (1 − w_inj of the resident group)."""
    temperature: float | None = None
    """Injection temperature [K] (thermal mode); None: the model's reference temperature."""
    rated: tuple[str, ...] | None = None
    """Components counted in a producer's rate (None: all)."""

    def __post_init__(self) -> None:
        if self.kind not in KINDS:
            raise ValueError(f"kind must be one of {KINDS}")
        if self.mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        if self.mode == "rate" and self.target <= 0.0:
            raise ValueError("a rate target must be positive (use mode 'shut' for no flow)")
        if not 0.0 <= self.w_inj <= 1.0:
            raise ValueError("w_inj must lie in [0, 1]")


@dataclass
class Well:
    """A well: connections and a schedule (periods ordered by end time)."""

    name: str
    schedule: Sequence[WellPeriod]
    cells: Sequence[int] | None = None
    """Connected cells (local indices); alternatively ``facet_tag`` or ``fracture_tag``."""
    facet_tag: int | None = None
    fracture_tag: int | None = None
    """Connection to the segment of this propped fracture nearest ``point``."""
    point: Sequence[float] | None = None
    index: Sequence[float] | None = None
    """Well index per cell connection [m² in 2D]; None: Peaceman from r_w and skin (2D)."""
    r_w: float = 0.1
    skin: float = 0.0
    angle: float = 0.5 * math.pi
    """3D fracture well: in-plane angle θ of the fracture sector the model holds around the
    well [rad] (π/2: two symmetry planes through the well)."""
    bhp0: float | None = None
    """Initial BHP guess [Pa]; None: index-weighted cell pressure."""
    history: list[dict[str, Any]] = field(default_factory=list)
    """Per accepted step: t, p_w, mode, period, net rates into the domain per balance."""

    def __post_init__(self) -> None:
        given = [self.cells is not None, self.facet_tag is not None, self.fracture_tag is not None]
        if sum(given) != 1:
            raise ValueError("give exactly one of cells, facet_tag, fracture_tag")
        ends = [p.end for p in self.schedule]
        if not ends or any(b <= a for a, b in itertools.pairwise(ends)):
            raise ValueError("the schedule needs periods with increasing end times")

    def period_index(self, t: float) -> int:
        """Index of the period containing time t (the last one after the schedule ends)."""
        for k, p in enumerate(self.schedule):
            if t <= p.end:
                return k
        return len(self.schedule) - 1


def peaceman_index(
    kx: float, ky: float, dx: float, dy: float, r_w: float, skin: float = 0.0
) -> float:
    """Peaceman (1983) index of a well in a rectangular cell, per unit thickness [m²].

    WI = 2π √(k_x k_y)/(ln(r_o/r_w) + s),
    r_o = 0.28 [√(k_y/k_x) Δx² + √(k_x/k_y) Δy²]^{1/2}/[(k_y/k_x)^{1/4} + (k_x/k_y)^{1/4}].
    """
    a, b = math.sqrt(ky / kx), math.sqrt(kx / ky)
    r_o = 0.28 * math.sqrt(a * dx**2 + b * dy**2) / (a**0.5 + b**0.5)
    return 2.0 * math.pi * math.sqrt(kx * ky) / (math.log(r_o / r_w) + skin)


__all__ = ["KINDS", "MODES", "Well", "WellPeriod", "peaceman_index"]
