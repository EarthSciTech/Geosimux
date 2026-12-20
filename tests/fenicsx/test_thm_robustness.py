"""A diverging Newton iterate (non-finite fields) must reject the step, not corrupt the state."""

import numpy as np
import pytest

pytest.importorskip("dolfinx")
pytest.importorskip("petsc4py")

from geosimux.core.errors import LocalSolveFailure
from geosimux.verification.thm_benchmarks import coupled_creep_problem, step

pytestmark = pytest.mark.fenicsx


def test_non_finite_iterate_raises_local_failure_and_keeps_committed_state():
    prob = coupled_creep_problem("triangle", 2)
    step(prob, 0.0, 100.0)
    before = prob.bridge.checksum()
    prob.w.x.array[:] = np.nan
    with pytest.raises(LocalSolveFailure, match="non-finite iterate"):
        prob.bridge.update(100.0)
    prob.rollback()
    assert prob.bridge.checksum() == before
    # the controller can continue from the committed state
    step(prob, 100.0, 200.0)
