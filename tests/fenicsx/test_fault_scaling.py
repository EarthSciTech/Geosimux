"""Fault supports, colouring and the reduced factorisation."""

import numpy as np
import pytest

pytest.importorskip("dolfinx")
pytest.importorskip("petsc4py")

from mpi4py import MPI

from geosimux.fractures.geometry import (
    InterfaceSpec,
    build_interface,
    colour_faults,
    fault_support_cells,
)
from geosimux.geometry.structured import axis_nodes, grid_box

pytestmark = [pytest.mark.fenicsx]


def _box(nz_per_unit: int = 2, height: int = 4):
    return grid_box(
        MPI.COMM_WORLD,
        axis_nodes([0, 1], [2]),
        axis_nodes([0, 1], [2]),
        axis_nodes(np.arange(height + 1, dtype=float), [nz_per_unit] * height),
        ghost_mode="shared_facet",
    )


def _plane(msh, name, z0=None, x0=None):
    if z0 is not None:
        return build_interface(
            msh,
            InterfaceSpec(
                name, lambda x: x[2] - z0, lambda x: np.tile([[0.0], [0.0], [1.0]], x.shape[1])
            ),
        )
    return build_interface(
        msh,
        InterfaceSpec(
            name, lambda x: x[0] - x0, lambda x: np.tile([[1.0], [0.0], [0.0]], x.shape[1])
        ),
    )


def test_support_contains_the_cells_of_gamma_facets():
    msh = _box()
    geo = _plane(msh, "f", z0=2.0)
    S = fault_support_cells(msh, geo)
    tdim = msh.topology.dim
    msh.topology.create_connectivity(tdim - 1, tdim)
    f2c = msh.topology.connectivity(tdim - 1, tdim)
    adjacent = (
        np.unique(np.concatenate([f2c.links(f) for f in geo.facets])) if len(geo.facets) else []
    )
    assert set(np.asarray(adjacent).tolist()) <= set(S.tolist())
    # cells touching the plane z = 2: the two cell layers 1.5–2 and 2–2.5 (2 × 2 cells each)
    n = msh.comm.allreduce(int(np.sum(msh.topology.index_map(tdim).size_local > S)))
    assert n == 8


def test_colouring_separated_adjacent_and_crossing():
    msh = _box()
    sep = [_plane(msh, f"f{k}", z0=z) for k, z in enumerate((1.0, 2.0, 3.0))]
    assert colour_faults(msh, [fault_support_cells(msh, g) for g in sep]) == [0, 0, 0]
    # one cell apart (cell height 0.5): the cell between them touches both planes
    near = [_plane(msh, "a", z0=1.0), _plane(msh, "b", z0=1.5)]
    assert colour_faults(msh, [fault_support_cells(msh, g) for g in near]) == [0, 1]
    cross = [_plane(msh, "h", z0=2.0), _plane(msh, "v", x0=0.5)]
    assert colour_faults(msh, [fault_support_cells(msh, g) for g in cross]) == [0, 1]


def test_reduced_factorisation_equals_full_solve():
    from geosimux.fractures.interface import InterfaceLaw
    from geosimux.verification.fracture_benchmarks import _multi_patch, _multi_patch_solution

    law = InterfaceLaw(kn=2e11, kt=8e10, friction=10.0)
    sig = np.array([[-4e6, 0.0, 2e6], [0.0, -3e6, 0.0], [2e6, 0.0, -10e6]])
    sols = []
    for reduced in (True, False):
        r = _multi_patch(2, law, sig, "coloured", reduced=reduced)
        sols.append(_multi_patch_solution(r))
        assert (getattr(r["prob"], "_reduced", None) is not None) == reduced
        r["prob"].close()
    a, b = sols
    scale = np.max(np.abs(b["u"]))
    assert np.max(np.abs(a["u"] - b["u"])) <= 1e-12 * scale
    for k in range(2):
        assert np.max(np.abs(a[f"J{k}"] - b[f"J{k}"])) <= 1e-12 * scale
