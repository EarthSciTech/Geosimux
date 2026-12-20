"""Scalar waveforms ``b(t)`` with exact breakpoint lists.

Every waveform exposes :meth:`Waveform.breakpoints`: the times at which its derivative is
discontinuous. The time stepper must land on each of them exactly (spec 01 §G.6), because the
creep rate is discontinuous there and backward Euler across a corner smears it.

Ramps must have strictly positive duration. An instantaneous jump has no
well-defined value at the jump time under backward Euler, and real loading (laboratory or
field) always has a finite rate; model a fast load with a short ramp.
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from geosimux.core.errors import ConfigurationError
from geosimux.core.tensors import FloatArray


class Waveform(ABC):
    """Scalar function of time with known derivative discontinuities."""

    @abstractmethod
    def value(self, t: float) -> float:
        """Value at time ``t`` [SI]."""

    @abstractmethod
    def breakpoints(self) -> tuple[float, ...]:
        """Sorted times of derivative discontinuities [s]."""

    def values(self, times: Sequence[float] | FloatArray) -> FloatArray:
        """Vectorised :meth:`value`."""
        return np.array([self.value(float(t)) for t in times])


@dataclass(frozen=True)
class Constant(Waveform):
    level: float

    def value(self, t: float) -> float:
        return self.level

    def breakpoints(self) -> tuple[float, ...]:
        return ()


@dataclass(frozen=True)
class PiecewiseLinear(Waveform):
    """Linear interpolation between (time, value) knots; constant outside the knot range."""

    times: tuple[float, ...]
    levels: tuple[float, ...]

    def __post_init__(self) -> None:
        if len(self.times) < 2 or len(self.times) != len(self.levels):
            raise ValueError("need >= 2 knots with matching times and values")
        if any(b <= a for a, b in zip(self.times, self.times[1:], strict=False)):
            raise ValueError("knot times must be strictly increasing")

    def value(self, t: float) -> float:
        return float(np.interp(t, self.times, self.levels))

    def breakpoints(self) -> tuple[float, ...]:
        return tuple(self.times)


@dataclass(frozen=True)
class TrapezoidalCycle(Waveform):
    """Cyclic loading of spec 01 §I.3: ramp up, hold, ramp down, dwell; ``n_cycles`` times.

    ``b(t) = low`` before ``t_start`` and after the last cycle.
    """

    low: float
    high: float
    t_ramp_up: float
    t_hold: float
    t_ramp_down: float
    t_dwell: float
    n_cycles: int
    t_start: float = 0.0

    def __post_init__(self) -> None:
        if self.t_ramp_up <= 0.0 or self.t_ramp_down <= 0.0:
            raise ValueError("ramp durations must be > 0")
        if self.t_hold < 0.0 or self.t_dwell < 0.0 or self.t_start < 0.0:
            raise ValueError("hold, dwell and start times must be >= 0")
        if self.n_cycles < 1:
            raise ValueError("n_cycles must be >= 1")

    @property
    def period(self) -> float:
        return self.t_ramp_up + self.t_hold + self.t_ramp_down + self.t_dwell

    @property
    def t_end(self) -> float:
        return self.t_start + self.n_cycles * self.period

    def phase(self, t: float) -> tuple[int, str, float]:
        """``(cycle, phase, time in phase)``; phase is ``"before"``/``"after"`` outside."""
        if t < self.t_start:
            return -1, "before", t
        if t >= self.t_end:
            return self.n_cycles, "after", t - self.t_end
        k = min(int((t - self.t_start) // self.period), self.n_cycles - 1)
        tau = t - self.t_start - k * self.period
        for name, length in (
            ("ramp_up", self.t_ramp_up),
            ("hold", self.t_hold),
            ("ramp_down", self.t_ramp_down),
        ):
            if tau < length:
                return k, name, tau
            tau -= length
        return k, "dwell", tau

    def value(self, t: float) -> float:
        _, name, tau = self.phase(t)
        if name == "ramp_up":
            return self.low + (self.high - self.low) * tau / self.t_ramp_up
        if name == "hold":
            return self.high
        if name == "ramp_down":
            return self.high - (self.high - self.low) * tau / self.t_ramp_down
        return self.low

    def breakpoints(self) -> tuple[float, ...]:
        offsets = np.cumsum([0.0, self.t_ramp_up, self.t_hold, self.t_ramp_down])
        points = [self.t_start + k * self.period + o for k in range(self.n_cycles) for o in offsets]
        points.append(self.t_end)
        return tuple(sorted(set(points)))


@dataclass(frozen=True)
class Sinusoidal(Waveform):
    """``low + (high − low)·½[1 − cos(2π τ/period)]`` for ``n_cycles``. Has no dwell, so it
    cannot test hypothesis S2 (spec 01 §I.3)."""

    low: float
    high: float
    period: float
    n_cycles: int
    t_start: float = 0.0

    def __post_init__(self) -> None:
        if self.period <= 0.0 or self.n_cycles < 1 or self.t_start < 0.0:
            raise ValueError("period > 0, n_cycles >= 1 and t_start >= 0 required")

    def value(self, t: float) -> float:
        tau = t - self.t_start
        if tau <= 0.0 or tau >= self.n_cycles * self.period:
            return self.low
        return self.low + (self.high - self.low) * 0.5 * (
            1.0 - math.cos(2.0 * math.pi * tau / self.period)
        )

    def breakpoints(self) -> tuple[float, ...]:
        return (self.t_start, self.t_start + self.n_cycles * self.period)


@dataclass(frozen=True)
class StepSequence(Waveform):
    """Multi-stage loading: from ``initial``, ramp (``t_ramp``) to each level and hold it."""

    initial: float
    levels: tuple[float, ...]
    hold_durations: tuple[float, ...]
    t_ramp: float

    def __post_init__(self) -> None:
        if self.t_ramp <= 0.0:
            raise ValueError("t_ramp must be > 0")
        if not self.levels or len(self.levels) != len(self.hold_durations):
            raise ValueError("levels and hold_durations need equal, non-zero length")
        if any(h < 0.0 for h in self.hold_durations):
            raise ValueError("hold durations must be >= 0")

    def _knots(self) -> tuple[list[float], list[float]]:
        times, values = [0.0], [self.initial]
        t = 0.0
        for level, hold in zip(self.levels, self.hold_durations, strict=True):
            t += self.t_ramp
            times.append(t)
            values.append(level)
            if hold > 0.0:
                t += hold
                times.append(t)
                values.append(level)
        return times, values

    def value(self, t: float) -> float:
        times, values = self._knots()
        return float(np.interp(t, times, values))

    def breakpoints(self) -> tuple[float, ...]:
        return tuple(self._knots()[0])


@dataclass(frozen=True)
class Affine(Waveform):
    """``offset + scale·base(t)``, keeping the breakpoints of ``base``.

    Used to turn a deviator history q(t) into an axial stress −(σ₃ + q(t)) without losing the
    load-history corners the time controller must land on.
    """

    base: Waveform
    scale: float = 1.0
    offset: float = 0.0

    def value(self, t: float) -> float:
        return self.offset + self.scale * self.base.value(t)

    def breakpoints(self) -> tuple[float, ...]:
        return self.base.breakpoints()


def merge_breakpoints(
    waveforms: Sequence[Waveform], t_start: float, t_end: float
) -> tuple[float, ...]:
    """Sorted, unique breakpoints of several waveforms strictly inside ``(t_start, t_end)``."""
    points: set[float] = set()
    for wave in waveforms:
        points.update(b for b in wave.breakpoints() if t_start < b < t_end)
    ordered = sorted(points)
    merged: list[float] = []
    for b in ordered:
        if not merged or b - merged[-1] > 1e-12 * max(1.0, abs(b)):
            merged.append(b)
    return tuple(merged)


def waveform_from_config(wave: Any, si_values: Mapping[str, float | list[float]]) -> Waveform:
    """Build a runtime waveform from a validated config model and its SI-converted values.

    ``wave`` is one of the waveform models of :mod:`geosimux.config.schema` (its durations are
    already in seconds); ``si_values`` holds its load-level entries converted to SI.
    """

    def level(key: str) -> float:
        value = si_values[key]
        if isinstance(value, list):
            raise ConfigurationError(f"waveform entry {key!r} must be a scalar")
        return float(value)

    def levels(key: str) -> tuple[float, ...]:
        value = si_values[key]
        if not isinstance(value, list):
            raise ConfigurationError(f"waveform entry {key!r} must be a list")
        return tuple(float(v) for v in value)

    kind = wave.type
    if kind == "constant":
        return Constant(level("value"))
    if kind == "piecewise_linear":
        return PiecewiseLinear(tuple(wave.times), levels("values"))
    if kind == "trapezoidal_cycle":
        return TrapezoidalCycle(
            low=level("low"),
            high=level("high"),
            t_ramp_up=wave.t_ramp_up,
            t_hold=wave.t_hold,
            t_ramp_down=wave.t_ramp_down,
            t_dwell=wave.t_dwell,
            n_cycles=wave.n_cycles,
            t_start=wave.t_start,
        )
    if kind == "sinusoidal":
        return Sinusoidal(
            low=level("low"),
            high=level("high"),
            period=wave.period,
            n_cycles=wave.n_cycles,
            t_start=wave.t_start,
        )
    if kind == "step_sequence":
        return StepSequence(
            initial=level("initial"),
            levels=levels("levels"),
            hold_durations=tuple(wave.hold_durations),
            t_ramp=wave.t_ramp,
        )
    raise ValueError(f"unknown waveform type {kind!r}")
