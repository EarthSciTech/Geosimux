"""Single integration point under mixed stress/strain control.

The driver uses exactly the same constitutive ``update`` and tangent as the FEM code, so it
doubles as the test bench for both (spec 01 §I.5). Stress-controlled components are found by
Newton iteration on

    C^alg_SS δε_S = σ̄_S − σ_S                                         (spec 01 I.2)

where ``σ`` is the **total** stress ``σ' − αpI`` (laboratory confining pressure is a total
stress). Drained conditions only in the scaffold; undrained is planned.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike

from geosimux.constitutive.base import ConstitutiveInputs, ConstitutiveModel, ConstitutiveResult
from geosimux.constitutive.parameters import DEFAULT_REFERENCE_TEMPERATURE
from geosimux.constitutive.state import StateStore
from geosimux.core.errors import LocalSolveFailure
from geosimux.core.tensors import COMPONENT_INDEX, COMPONENTS, I2, FloatArray
from geosimux.loading.waveforms import Constant, Waveform, merge_breakpoints
from geosimux.solvers.time_control import (
    IntegrationReport,
    StepMetrics,
    StepOutcome,
    TimeController,
    TimeStepPolicy,
    integrate,
)

ControlMode = Literal["stress", "strain"]


@dataclass
class MaterialPointResult:
    """Accepted-step history. Tensors are total stress/strain, tension positive, SI."""

    time: list[float] = field(default_factory=list)
    temperature: list[float] = field(default_factory=list)
    pore_pressure: list[float] = field(default_factory=list)
    stress: list[FloatArray] = field(default_factory=list)
    effective_stress: list[FloatArray] = field(default_factory=list)
    strain: list[FloatArray] = field(default_factory=list)
    state: list[dict[str, FloatArray]] = field(default_factory=list)
    dgamma: list[float] = field(default_factory=list)
    dissipation: list[float] = field(default_factory=list)
    newton_iterations: list[int] = field(default_factory=list)
    report: IntegrationReport | None = None

    def array(self, name: str) -> FloatArray:
        """History of ``time``, ``stress``, ``strain``, ... or a state variable, as an array."""
        if hasattr(self, name) and name not in ("state", "report"):
            return np.asarray(getattr(self, name))
        return np.asarray([s[name] for s in self.state])

    def component(
        self, quantity: Literal["stress", "strain", "effective_stress"], comp: str
    ) -> FloatArray:
        i, j = COMPONENT_INDEX[comp]
        return np.asarray(getattr(self, quantity))[:, i, j]

    def to_csv(self, path: str | Path, state_units: Mapping[str, str] | None = None) -> None:
        """Write the history as CSV with units in every header."""
        cols: list[FloatArray] = [
            np.asarray(self.time),
            np.asarray(self.temperature),
            np.asarray(self.pore_pressure),
        ]
        header = ["t[s]", "T[K]", "p[Pa]"]
        for quantity, unit in (("stress", "Pa"), ("effective_stress", "Pa"), ("strain", "-")):
            for comp in COMPONENTS:
                cols.append(self.component(quantity, comp))  # type: ignore[arg-type]
                header.append(f"{quantity}_{comp}[{unit}]")
        units = dict(state_units or {})
        for name in self.state[0] if self.state else {}:
            values = self.array(name)
            unit = units.get(name, "")
            if values.ndim == 1:
                cols.append(values)
                header.append(f"{name}[{unit}]")
            else:
                for comp in COMPONENTS:
                    i, j = COMPONENT_INDEX[comp]
                    cols.append(values[:, i, j])
                    header.append(f"{name}_{comp}[{unit}]")
        cols += [
            np.asarray(self.dgamma),
            np.asarray(self.dissipation),
            np.asarray(self.newton_iterations, dtype=float),
        ]
        header += ["dgamma[-]", "D_int[W/m^3]", "newton_iterations[-]"]
        np.savetxt(path, np.column_stack(cols), delimiter=",", header=",".join(header), comments="")


class MaterialPointDriver:
    """Mixed-control material-point solver implementing :class:`StepDriver`."""

    def __init__(
        self,
        model: ConstitutiveModel,
        control: Mapping[str, ControlMode],
        channels: Mapping[str, Waveform],
        *,
        biot_alpha: float = 0.0,
        reference_temperature: float = DEFAULT_REFERENCE_TEMPERATURE,
        stress_atol: float = 1e-6,
        stress_rtol: float = 1e-11,
        max_iterations: int = 25,
        initial_state: Mapping[str, ArrayLike] | None = None,
    ) -> None:
        if set(control) != set(COMPONENTS):
            raise ValueError(f"control must cover all components {COMPONENTS}")
        for comp, mode in control.items():
            if f"{mode}.{comp}" not in channels:
                raise ValueError(f"missing channel '{mode}.{comp}'")
        self.model = model
        self.control = dict(control)
        self.channels = dict(channels)
        self.channels.setdefault("temperature", Constant(reference_temperature))
        self.channels.setdefault("pore_pressure", Constant(0.0))
        self.alpha = biot_alpha
        self.atol, self.rtol, self.max_iterations = stress_atol, stress_rtol, max_iterations
        self.stress_controlled = [c for c in COMPONENTS if control[c] == "stress"]
        self.store = StateStore(model.state_spec, 1)
        for name, value in (initial_state or {}).items():
            # Non-virgin internal state (spec 01 §I.4 options b/c), e.g. a pre-hardened R_st.
            if name not in model.state_spec:
                raise ValueError(f"unknown state variable {name!r} for {model.level}")
            self.store.set_committed(name, np.asarray(value, dtype=float))
        self.strain = np.zeros((3, 3))
        self._trial: tuple[FloatArray, ConstitutiveResult, int, float, float] | None = None
        self.result = MaterialPointResult()

    # ------------------------------------------------------------------ helpers
    def _target(self, mode: ControlMode, comp: str, t: float) -> float:
        return self.channels[f"{mode}.{comp}"].value(t)

    def _solve(
        self, t: float, dt: float
    ) -> tuple[FloatArray, ConstitutiveResult, int, float, float]:
        temp = self.channels["temperature"].value(t)
        p = self.channels["pore_pressure"].value(t)
        eps = self.strain.copy()
        for comp in COMPONENTS:
            if self.control[comp] == "strain":
                i, j = COMPONENT_INDEX[comp]
                eps[i, j] = eps[j, i] = self._target("strain", comp, t)
        targets = np.array([self._target("stress", c, t) for c in self.stress_controlled])
        committed = self.store.committed_view()
        for iteration in range(self.max_iterations + 1):
            res = self.model.update(
                ConstitutiveInputs(eps[None], np.array([temp]), np.array([p]), dt), committed
            )
            if not self.stress_controlled:
                return eps, res, iteration, temp, p
            sigma = res.stress[0] - self.alpha * p * I2
            current = np.array([sigma[COMPONENT_INDEX[c]] for c in self.stress_controlled])
            residual = current - targets
            scale = max(np.max(np.abs(targets)), np.max(np.abs(sigma)), 1.0)
            if np.max(np.abs(residual)) <= self.atol + self.rtol * scale:
                return eps, res, iteration, temp, p
            if iteration == self.max_iterations:
                break
            c4 = res.tangent[0]
            jac = np.empty((len(self.stress_controlled),) * 2)
            for a, ca in enumerate(self.stress_controlled):
                i, j = COMPONENT_INDEX[ca]
                for b, cb in enumerate(self.stress_controlled):
                    k, m = COMPONENT_INDEX[cb]
                    jac[a, b] = c4[i, j, k, m] + (c4[i, j, m, k] if k != m else 0.0)
            delta = np.linalg.solve(jac, -residual)
            for b, cb in enumerate(self.stress_controlled):
                k, m = COMPONENT_INDEX[cb]
                eps[k, m] += delta[b]
                if k != m:
                    eps[m, k] = eps[k, m]
        raise RuntimeError(
            f"mixed-control Newton did not converge in {self.max_iterations} iterations"
        )

    # ------------------------------------------------------------------ StepDriver protocol
    def try_step(self, t_n: float, t_np1: float) -> StepOutcome:
        try:
            eps, res, its, temp, p = self._solve(t_np1, t_np1 - t_n)
        except (LocalSolveFailure, RuntimeError, np.linalg.LinAlgError) as exc:
            return StepOutcome(converged=False, failure_reason=str(exc))
        self.store.write_trial(res.state)
        self._trial = (eps, res, its, temp, p)
        metrics = StepMetrics(
            newton_iterations=its,
            max_dgamma=float(np.max(res.dgamma)),
            max_recovery_increment=float(np.max(res.recovery_increment)),
            admissibility_violations=res.admissibility_violations,
        )
        return StepOutcome(converged=True, metrics=metrics)

    def commit(self, t_np1: float) -> None:
        if self._trial is None:
            raise RuntimeError("commit() without a successful try_step()")
        eps, res, its, temp, p = self._trial
        self.store.commit()
        self.strain = eps
        self._record(t_np1, eps, res, its, temp, p)
        self._trial = None

    def rollback(self) -> None:
        self.store.rollback()
        self._trial = None

    def _record(
        self, t: float, eps: FloatArray, res: ConstitutiveResult, its: int, temp: float, p: float
    ) -> None:
        r = self.result
        r.time.append(t)
        r.temperature.append(temp)
        r.pore_pressure.append(p)
        r.effective_stress.append(res.stress[0].copy())
        r.stress.append(res.stress[0] - self.alpha * p * I2)
        r.strain.append(eps.copy())
        r.state.append({k: np.array(v[0]) for k, v in self.store.committed_view().items()})
        r.dgamma.append(float(res.dgamma[0]))
        r.dissipation.append(float(res.dissipation[0]))
        r.newton_iterations.append(its)

    # ------------------------------------------------------------------ public API
    def initialise(self, t0: float = 0.0) -> None:
        """Instantaneous (``dt = 0``, purely elastic) equilibrium at ``t0``; recorded as step 0."""
        outcome = self.try_step(t0, t0)
        if not outcome.converged:
            raise RuntimeError(f"initial equilibrium failed: {outcome.failure_reason}")
        self.commit(t0)

    def run(
        self, policy: TimeStepPolicy, t_end: float, t_start: float = 0.0
    ) -> MaterialPointResult:
        """Initialise at ``t_start`` and integrate to ``t_end`` with adaptive steps."""
        self.initialise(t_start)
        breakpoints = merge_breakpoints(list(self.channels.values()), t_start, t_end)
        controller = TimeController(policy, t_start, t_end, breakpoints)
        self.result.report = integrate(self, controller)
        return self.result
