"""Adaptive time stepping and the generic step loop (spec 01 §G.4, §G.6).

The same loop drives the material-point solver now and the FEM solver later. A
:class:`StepDriver` attempts one step *without committing*; the loop decides whether to accept
it (driver commits integration-point state) or reject it (driver rolls back, step is cut).
"""

from __future__ import annotations

import bisect
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Protocol

from geosimux.core.errors import TimeStepTooSmall


@dataclass(frozen=True)
class TimeStepPolicy:
    """Step-size rules (defaults from spec 01 §G.6)."""

    dt_initial: float
    dt_min: float
    dt_max: float
    growth: float = 1.5
    cut: float = 0.5
    dt_after_breakpoint: float | None = None
    target_iterations: int = 6
    max_iterations: int = 12
    max_dgamma: float = 1e-3
    max_recovery_increment: float = 0.2
    max_local_error: float | None = None
    snap_factor: float = 1.25
    max_dslip: float | None = None
    """Largest accepted fault-slip increment per step [m]; ``None``: off."""
    max_dp: float | None = None
    """Largest accepted nodal pore-pressure change per step [Pa]; ``None``: off."""
    max_dT: float | None = None
    """Largest accepted nodal temperature change per step [K]; ``None``: off."""

    def __post_init__(self) -> None:
        if not 0.0 < self.dt_min <= self.dt_initial <= self.dt_max:
            raise ValueError("require 0 < dt_min <= dt_initial <= dt_max")
        if self.growth <= 1.0 or not 0.0 < self.cut < 1.0:
            raise ValueError("require growth > 1 and 0 < cut < 1")
        for name in ("max_dslip", "max_dp", "max_dT"):
            value = getattr(self, name)
            if value is not None and not value > 0.0:
                raise ValueError(f"{name} must be positive (or None)")


@dataclass(frozen=True)
class StepMetrics:
    """Quantities used to accept or reject a converged step."""

    newton_iterations: int
    max_dgamma: float = 0.0
    max_recovery_increment: float = 0.0
    local_error: float | None = None
    admissibility_violations: int = 0
    max_dslip: float = 0.0
    """Largest fault-slip increment of the step [m] (0 without interfaces)."""
    max_dp: float = 0.0
    """Largest nodal pore-pressure change of the step [Pa] (0 without H)."""
    max_dT: float = 0.0
    """Largest nodal temperature change of the step [K] (0 without T)."""


@dataclass(frozen=True)
class StepOutcome:
    """Result of :meth:`StepDriver.try_step`."""

    converged: bool
    metrics: StepMetrics | None = None
    failure_reason: str | None = None


class StepDriver(Protocol):
    """Anything that can attempt, commit and roll back one time step."""

    def try_step(self, t_n: float, t_np1: float) -> StepOutcome:
        """Attempt ``[t_n, t_np1]``; must leave committed state untouched."""
        ...

    def commit(self, t_np1: float) -> None:
        """Accept the last attempted step."""
        ...

    def rollback(self) -> None:
        """Discard the last attempted step."""
        ...


class TimeController:
    """Proposes step ends that land exactly on breakpoints, and adapts the step size."""

    def __init__(
        self,
        policy: TimeStepPolicy,
        t_start: float,
        t_end: float,
        breakpoints: Sequence[float] = (),
    ) -> None:
        if t_end <= t_start:
            raise ValueError("t_end must exceed t_start")
        self.policy = policy
        self.t = t_start
        self.t_end = t_end
        self.dt = min(policy.dt_initial, t_end - t_start)
        self.breakpoints = sorted(b for b in breakpoints if t_start < b < t_end)
        self.n_accepted = 0
        self.n_rejected = 0
        self.rejection_reasons: list[str] = []
        self._eps = 1e-12 * max(1.0, abs(t_end))

    @property
    def finished(self) -> bool:
        return self.t >= self.t_end - self._eps

    def _next_target(self) -> float:
        i = bisect.bisect_right(self.breakpoints, self.t + self._eps)
        return self.breakpoints[i] if i < len(self.breakpoints) else self.t_end

    def propose(self) -> float:
        """End time of the next step; snaps to the next breakpoint when close to it."""
        target = self._next_target()
        dt = min(self.dt, self.policy.dt_max)
        if self.t + self.policy.snap_factor * dt >= target - self._eps:
            span = target - self.t
            if span > self.policy.dt_max * (1.0 + 1e-12):
                return self.t + 0.5 * span
            return target
        return self.t + dt

    def assess(self, metrics: StepMetrics) -> tuple[bool, str | None]:
        """Accept/reject a converged step on accuracy criteria (spec 01 §G.6)."""
        p = self.policy
        if metrics.newton_iterations > p.max_iterations:
            return False, f"Newton iterations {metrics.newton_iterations} > {p.max_iterations}"
        if metrics.max_dgamma > p.max_dgamma:
            return False, f"max Δγ {metrics.max_dgamma:.3e} > {p.max_dgamma:.3e}"
        if p.max_dslip is not None and metrics.max_dslip > p.max_dslip:
            return False, f"max Δslip {metrics.max_dslip:.3e} m > {p.max_dslip:.3e} m"
        if p.max_dp is not None and metrics.max_dp > p.max_dp:
            return False, f"max Δp {metrics.max_dp:.3e} Pa > {p.max_dp:.3e} Pa"
        if p.max_dT is not None and metrics.max_dT > p.max_dT:
            return False, f"max ΔT {metrics.max_dT:.3e} K > {p.max_dT:.3e} K"
        if metrics.max_recovery_increment > p.max_recovery_increment:
            return (
                False,
                f"max Δt·r·Θ {metrics.max_recovery_increment:.3e} > {p.max_recovery_increment}",
            )
        if (
            p.max_local_error is not None
            and metrics.local_error is not None
            and metrics.local_error > p.max_local_error
        ):
            return False, f"local error {metrics.local_error:.3e} > {p.max_local_error:.3e}"
        return True, None

    def accept(self, t_new: float, metrics: StepMetrics) -> None:
        """Advance to ``t_new`` and choose the next step size."""
        landed_on_breakpoint = any(abs(t_new - b) <= self._eps for b in self.breakpoints)
        taken = t_new - self.t
        self.t = t_new
        self.n_accepted += 1
        p = self.policy
        dt = max(self.dt, taken)
        if metrics.newton_iterations <= p.target_iterations:
            dt *= p.growth
        # Predictive accuracy control: scale the step that was actually taken so the next
        # increment is expected to reach 90 % of each limit. Avoids grow-then-reject cycles.
        limits = [
            (metrics.max_dgamma, p.max_dgamma),
            (metrics.max_recovery_increment, p.max_recovery_increment),
        ]
        if p.max_dslip is not None:
            limits.append((metrics.max_dslip, p.max_dslip))
        if p.max_dp is not None:
            limits.append((metrics.max_dp, p.max_dp))
        if p.max_dT is not None:
            limits.append((metrics.max_dT, p.max_dT))
        for value, limit in limits:
            if value > 0.0 and taken > 0.0:
                dt = min(dt, 0.9 * taken * limit / value)
        dt = min(dt, p.dt_max)
        if landed_on_breakpoint and p.dt_after_breakpoint is not None:
            dt = min(dt, p.dt_after_breakpoint)
        self.dt = max(dt, p.dt_min)

    def reject(self, reason: str, attempted_end: float) -> None:
        """Cut the step after a failed or inaccurate attempt."""
        self.n_rejected += 1
        self.rejection_reasons.append(f"t={self.t:.6e}: {reason}")
        self.dt = self.policy.cut * min(self.dt, attempted_end - self.t)
        if self.dt < self.policy.dt_min * (1.0 - 1e-12):
            raise TimeStepTooSmall(
                f"step size {self.dt:.3e} s below dt_min {self.policy.dt_min:.3e} s "
                f"at t={self.t:.6e} s "
                f"(last reason: {reason})"
            )


@dataclass
class IntegrationReport:
    n_accepted: int = 0
    n_rejected: int = 0
    rejection_reasons: list[str] = field(default_factory=list)


def integrate(
    driver: StepDriver,
    controller: TimeController,
    on_accept: Callable[[float, StepMetrics], None] | None = None,
    max_steps: int = 10_000_000,
) -> IntegrationReport:
    """Run the accept/reject loop until ``controller.t_end``."""
    attempts = 0
    while not controller.finished:
        attempts += 1
        if attempts > max_steps:
            raise RuntimeError(f"exceeded max_steps={max_steps}")
        t_n, t_np1 = controller.t, controller.propose()
        outcome = driver.try_step(t_n, t_np1)
        if not outcome.converged or outcome.metrics is None:
            driver.rollback()
            controller.reject(outcome.failure_reason or "not converged", t_np1)
            continue
        ok, reason = controller.assess(outcome.metrics)
        if not ok:
            driver.rollback()
            controller.reject(reason or "rejected", t_np1)
            continue
        driver.commit(t_np1)
        controller.accept(t_np1, outcome.metrics)
        if on_accept is not None:
            on_accept(t_np1, outcome.metrics)
    return IntegrationReport(
        controller.n_accepted, controller.n_rejected, controller.rejection_reasons
    )
