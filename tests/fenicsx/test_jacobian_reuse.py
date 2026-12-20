"""Factorisation reuse across steps of equal Δt, incl. Δt equal up to round-off."""

import numpy as np
import pytest

pytest.importorskip("dolfinx")
pytest.importorskip("petsc4py")

from mpi4py import MPI

from geosimux.coupling.field_problem import FieldProblem
from geosimux.geometry.structured import boundary_facets, rectangle
from geosimux.physics.thermal import HeatConduction

pytestmark = pytest.mark.fenicsx


def test_jacobian_rebuilt_only_when_dt_really_changes():
    msh = rectangle(MPI.COMM_WORLD, 1.0, 1.0, 4, 4)
    prob = FieldProblem(msh, ("T",), "reuse_test")
    prob.add_block(HeatConduction(2e6, 2.0))
    prob.add_dirichlet("T", boundary_facets(msh, lambda x: np.isclose(x[0], 0.0))).set(1.0)
    steps = np.diff(np.linspace(0.1, 1.0, 11)) * 1e5  # equal up to round-off, not bitwise
    assert len(set(steps.tolist())) > 1
    for dt in steps:
        assert prob.solve(float(dt)).converged
        prob.commit()
    assert prob.n_jacobian_rebuilds == 1
    assert prob.solve(2.0e4).converged
    assert prob.n_jacobian_rebuilds == 2
