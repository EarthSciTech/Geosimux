"""Classification of intersecting interfaces: crossing, abutting (T/Y), rejected corners
."""

import numpy as np
import pytest

pytest.importorskip("dolfinx")

from mpi4py import MPI

from geosimux.fractures.geometry import InterfaceSpec, build_interface, find_junctions
from geosimux.geometry.structured import axis_nodes, grid_box

pytestmark = [pytest.mark.fenicsx]


def _box():
    return grid_box(
        MPI.COMM_WORLD,
        axis_nodes([0, 0.5, 1], [2, 2]),
        axis_nodes([0, 0.25], [1]),
        axis_nodes([0, 0.5, 1], [2, 2]),
        ghost_mode="shared_facet",
    )


def _plane(msh, name, axis, value, extent=None):
    n = np.zeros(3)
    n[axis] = 1.0
    return build_interface(
        msh,
        InterfaceSpec(
            name,
            lambda x: x[axis] - value,
            lambda x: np.tile(n[:, None], x.shape[1]),
            extent=extent,
        ),
    )


def test_t_junction_is_abutting_and_frees_the_branch_tip():
    msh = _box()
    main = _plane(msh, "main", 2, 0.5)
    branch = _plane(msh, "branch", 0, 0.5, extent=lambda x: x[2] >= 0.5 - 1e-9)
    n_tips_before = msh.comm.allreduce(len(branch.tip_edges))
    (j,) = find_junctions(msh, [main, branch])
    assert j["kind"] == "abutting"
    assert (j["main"], j["branch"], j["side"]) == (0, 1, 1.0)
    assert n_tips_before > 0
    assert msh.comm.allreduce(len(branch.tip_edges)) == 0


def test_branch_below_has_negative_side():
    msh = _box()
    main = _plane(msh, "main", 2, 0.5)
    branch = _plane(msh, "branch", 0, 0.5, extent=lambda x: x[2] <= 0.5 + 1e-9)
    (j,) = find_junctions(msh, [branch, main])
    assert j["kind"] == "abutting"
    assert (j["main"], j["branch"], j["side"]) == (1, 0, -1.0)


def test_crossing_unchanged():
    msh = _box()
    (j,) = find_junctions(msh, [_plane(msh, "a", 2, 0.5), _plane(msh, "b", 0, 0.5)])
    assert j["kind"] == "crossing" and j["field"] == "J1_2"


def test_corner_is_rejected():
    msh = _box()
    a = _plane(msh, "a", 2, 0.5, extent=lambda x: x[0] <= 0.5 + 1e-9)
    b = _plane(msh, "b", 0, 0.5, extent=lambda x: x[2] >= 0.5 - 1e-9)
    with pytest.raises(NotImplementedError):
        find_junctions(msh, [a, b])


def test_tip_mode_keeps_the_tip():
    msh = _box()
    main = _plane(msh, "main", 2, 0.5)
    branch = _plane(msh, "branch", 0, 0.5, extent=lambda x: x[2] >= 0.5 - 1e-9)
    n_tips = msh.comm.allreduce(len(branch.tip_edges))
    assert find_junctions(msh, [main, branch], abutting="tip") == []
    assert msh.comm.allreduce(len(branch.tip_edges)) == n_tips
