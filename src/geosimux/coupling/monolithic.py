"""Interface of the monolithic coupled problem (spec 01 §G, §H; docs/02 §2.7). Interface only.

The implementation wraps ``dolfinx.fem.petsc.NonlinearProblem`` (DOLFINx 0.11,
PETSc SNES) with:

* the residual = Σ blocks' residuals and the Jacobian from :meth:`PhysicsBlock.jacobian`;
* a SNES pre-residual hook that runs the vectorised constitutive update on all integration
  points, writes **trial** state, and refreshes the quadrature mirrors;
* a per-block convergence test (:mod:`geosimux.solvers.convergence`);
* the :class:`geosimux.solvers.time_control.StepDriver` protocol, so the same accept/reject
  loop as the material-point driver commits or rolls back integration-point state.
"""

from __future__ import annotations

from abc import abstractmethod

from geosimux.solvers.time_control import StepDriver, StepOutcome


class CoupledProblem(StepDriver):
    """Monolithic u–p–T problem driven by the generic step loop."""

    @abstractmethod
    def try_step(self, t_n: float, t_np1: float) -> StepOutcome:
        """Update time-dependent BCs to ``t_np1``, run SNES, return metrics; never commit."""

    @abstractmethod
    def commit(self, t_np1: float) -> None:
        """Commit integration-point state, copy fields to ``previous``, write outputs."""

    @abstractmethod
    def rollback(self) -> None:
        """Restore fields and integration-point state to ``t_n``."""
