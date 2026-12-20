"""Flow models: the hydraulic and thermal balances of the coupled problem.

A flow model contributes the residuals of the fluid and energy balances to
:class:`~geosimux.coupling.thm_problem.THMProblem`; mechanics, the constitutive bridge, faults,
time control and outputs stay in the problem.

* :class:`~geosimux.coupling.flow_models.single_phase_cg.SinglePhaseCG` — the verified
  single-phase, continuous-Galerkin H and T equations of Prompts 5–6 (spec 01 B, H), moved here
  without change (regression R-10: identical UFL signatures).
* ``CompositionalFV`` — the multiphase DG0 model (Stage B onwards).
"""

from geosimux.coupling.flow_models.base import FlowModel
from geosimux.coupling.flow_models.single_phase_cg import SinglePhaseCG

FLOW_MODELS: dict[str, type[FlowModel]] = {"single_phase_cg": SinglePhaseCG}

__all__ = ["FLOW_MODELS", "FlowModel", "SinglePhaseCG"]
