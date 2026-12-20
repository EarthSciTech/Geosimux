"""Triaxial loading programs for material-point experiments (spec 01 §I.2, §I.3, §I.5).

A program fixes everything about the *applied* history:

- a constant confining stress σ₃ on the lateral faces (xx, yy);
- a controlled axial quantity: the deviator ``q(t) = σ₁ − σ₃`` in stress control, or the axial
  shortening in strain control;
- zero shear strains.

The convention for reporting is **compression positive** (rock mechanics). Internally the
driver works in the package convention (tension positive), so the axial stress channel is
``σ_zz = −(σ₃ + q(t))``.

Every program also lists its **intervals** (initial, ramp_up, hold, ramp_down, dwell), with
cycle numbers. Metrics are evaluated over these intervals, so comparisons between programs
refer to identical phases of the applied history.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

from geosimux.core.tensors import COMPONENTS
from geosimux.driver.material_point import ControlMode
from geosimux.loading.waveforms import (
    Affine,
    Constant,
    PiecewiseLinear,
    StepSequence,
    TrapezoidalCycle,
    Waveform,
)

IntervalKind = Literal["ramp_up", "hold", "ramp_down", "dwell", "stage"]


@dataclass(frozen=True)
class Interval:
    """One phase of the applied history: ``kind`` in cycle ``cycle``, from ``t0`` to ``t1`` [s]."""

    kind: IntervalKind
    cycle: int
    t0: float
    t1: float

    @property
    def duration(self) -> float:
        return self.t1 - self.t0


@dataclass(frozen=True)
class TriaxialProgram:
    """A complete applied history at one material point.

    Attributes
    ----------
    name
        Identifier used in file names.
    axial
        Stress control: deviator q(t) [Pa], ≥ 0 for compression. Strain control: axial
        shortening e(t) [-], ≥ 0 for shortening.
    confining
        Lateral stress σ₃ [Pa], compression positive; constant.
    t_end
        End of the program [s].
    intervals
        The phases over which metrics are evaluated.
    control
        ``"stress"`` or ``"strain"`` for the axial direction (lateral faces are always
        stress-controlled).
    description
        One line for tables and figure captions.
    strain_offset
        Strain control only: axial strain of the isotropic reference state (σ₃/3K, compression
        positive), so that ``axial = 0`` means "no deviator" rather than "no axial strain".
    meta
        Program parameters, for reports.
    """

    name: str
    axial: Waveform
    confining: float
    t_end: float
    intervals: tuple[Interval, ...]
    control: ControlMode = "stress"
    description: str = ""
    strain_offset: float = 0.0
    meta: dict[str, float] = field(default_factory=dict)

    def driver_inputs(self) -> tuple[dict[str, ControlMode], dict[str, Waveform]]:
        """Control modes and channels for the material-point driver."""
        control: dict[str, ControlMode] = {c: "strain" for c in COMPONENTS}
        control.update({"xx": "stress", "yy": "stress", "zz": self.control})
        channels: dict[str, Waveform] = {
            "stress.xx": Constant(-self.confining),
            "stress.yy": Constant(-self.confining),
            "strain.yz": Constant(0.0),
            "strain.xz": Constant(0.0),
            "strain.xy": Constant(0.0),
        }
        if self.control == "stress":
            channels["stress.zz"] = Affine(self.axial, scale=-1.0, offset=-self.confining)
        else:
            channels["strain.zz"] = Affine(self.axial, scale=-1.0, offset=-self.strain_offset)
        return control, channels

    def by_kind(self, kind: IntervalKind) -> list[Interval]:
        return [iv for iv in self.intervals if iv.kind == kind]

    @property
    def n_cycles(self) -> int:
        return 1 + max((iv.cycle for iv in self.intervals), default=0)


def continuous(
    name: str, q_low: float, q_high: float, t_ramp: float, t_end: float, confining: float
) -> TriaxialProgram:
    """Ramp the deviator from ``q_low`` to ``q_high`` in ``t_ramp`` and hold to ``t_end``."""
    wave = PiecewiseLinear((0.0, t_ramp), (q_low, q_high))
    intervals = (Interval("ramp_up", 0, 0.0, t_ramp), Interval("hold", 0, t_ramp, t_end))
    return TriaxialProgram(
        name,
        wave,
        confining,
        t_end,
        intervals,
        description=f"continuous creep at q = {q_high / 1e6:g} MPa",
        meta={"q_low": q_low, "q_high": q_high, "t_ramp": t_ramp},
    )


def cyclic(
    name: str,
    q_low: float,
    q_high: float,
    t_ramp: float,
    t_hold: float,
    t_dwell: float,
    n_cycles: int,
    confining: float,
) -> TriaxialProgram:
    """Trapezoidal cycles (spec 01 §I.3): ramp up, hold at q_high, ramp down, dwell at q_low."""
    wave = TrapezoidalCycle(q_low, q_high, t_ramp, t_hold, t_ramp, t_dwell, n_cycles, 0.0)
    intervals: list[Interval] = []
    for k in range(n_cycles):
        t = k * wave.period
        for kind, length in (
            ("ramp_up", t_ramp),
            ("hold", t_hold),
            ("ramp_down", t_ramp),
            ("dwell", t_dwell),
        ):
            intervals.append(Interval(kind, k, t, t + length))  # type: ignore[arg-type]
            t += length
    return TriaxialProgram(
        name,
        wave,
        confining,
        wave.t_end,
        tuple(intervals),
        description=(
            f"{n_cycles} cycles {q_low / 1e6:g}–{q_high / 1e6:g} MPa, hold "
            f"{t_hold / 86400:g} d, dwell {t_dwell / 86400:g} d"
        ),
        meta={
            "q_low": q_low,
            "q_high": q_high,
            "t_ramp": t_ramp,
            "t_hold": t_hold,
            "t_dwell": t_dwell,
            "period": wave.period,
        },
    )


def stepped(
    name: str,
    q_initial: float,
    levels: tuple[float, ...],
    t_stage: float,
    t_ramp: float,
    confining: float,
) -> TriaxialProgram:
    """Multi-stage creep: ramp to each deviator level and hold it for ``t_stage``."""
    wave = StepSequence(q_initial, levels, (t_stage,) * len(levels), t_ramp)
    intervals = []
    t = 0.0
    for k in range(len(levels)):
        intervals.append(Interval("ramp_up", k, t, t + t_ramp))
        intervals.append(Interval("stage", k, t + t_ramp, t + t_ramp + t_stage))
        t += t_ramp + t_stage
    return TriaxialProgram(
        name,
        wave,
        confining,
        t,
        tuple(intervals),
        description="stepped creep " + "/".join(f"{q / 1e6:g}" for q in levels) + " MPa",
        meta={"q_initial": q_initial, "t_stage": t_stage, "t_ramp": t_ramp},
    )


def unload_reload(
    name: str,
    q_low: float,
    q_high: float,
    t_ramp: float,
    t_hold_1: float,
    t_dwell: float,
    t_hold_2: float,
    confining: float,
) -> TriaxialProgram:
    """Creep, unload to ``q_low``, dwell, reload to the same deviator, creep again."""
    t1 = t_ramp + t_hold_1
    t2 = t1 + t_ramp
    t3 = t2 + t_dwell
    t4 = t3 + t_ramp
    t5 = t4 + t_hold_2
    wave = PiecewiseLinear(
        (0.0, t_ramp, t1, t2, t3, t4), (q_low, q_high, q_high, q_low, q_low, q_high)
    )
    intervals = (
        Interval("ramp_up", 0, 0.0, t_ramp),
        Interval("hold", 0, t_ramp, t1),
        Interval("ramp_down", 0, t1, t2),
        Interval("dwell", 0, t2, t3),
        Interval("ramp_up", 1, t3, t4),
        Interval("hold", 1, t4, t5),
    )
    return TriaxialProgram(
        name,
        wave,
        confining,
        t5,
        intervals,
        description=f"creep–unload–dwell {t_dwell / 86400:g} d–reload at {q_high / 1e6:g} MPa",
        meta={"q_low": q_low, "q_high": q_high, "t_dwell": t_dwell},
    )


def relaxation(
    name: str,
    e_hold: float,
    t_ramp: float,
    t_end: float,
    confining: float,
    strain_offset: float = 0.0,
) -> TriaxialProgram:
    """Strain control: ramp the axial shortening to ``e_hold`` and hold it (stress relaxation)."""
    wave = PiecewiseLinear((0.0, t_ramp), (0.0, e_hold))
    intervals = (Interval("ramp_up", 0, 0.0, t_ramp), Interval("hold", 0, t_ramp, t_end))
    return TriaxialProgram(
        name,
        wave,
        confining,
        t_end,
        intervals,
        control="strain",
        description=f"relaxation at axial shortening {e_hold:.2e}",
        strain_offset=strain_offset,
        meta={"e_hold": e_hold, "t_ramp": t_ramp},
    )


def strain_cycles(
    name: str,
    e_low: float,
    e_high: float,
    t_ramp: float,
    t_hold: float,
    t_dwell: float,
    n_cycles: int,
    confining: float,
    strain_offset: float = 0.0,
) -> TriaxialProgram:
    """Strain control: trapezoidal cycles of axial shortening (stress relaxes during holds)."""
    base = cyclic(name, e_low, e_high, t_ramp, t_hold, t_dwell, n_cycles, confining)
    return TriaxialProgram(
        name,
        base.axial,
        confining,
        base.t_end,
        base.intervals,
        control="strain",
        description=f"{n_cycles} axial-strain cycles {e_low:.1e}–{e_high:.1e}",
        strain_offset=strain_offset,
        meta={**base.meta, "e_low": e_low, "e_high": e_high},
    )
