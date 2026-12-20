"""A split case distributed so that some ranks own no split edges builds and solves a step.
Run with MPI, e.g. ``mpirun -n 8 python3 -m pytest -q tests/mpi/test_fault_rank_without_edges.py``
(the test is skipped in serial and if no rank happens to be without split edges)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

dolfinx = pytest.importorskip("dolfinx")
from mpi4py import MPI  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "cases" / "sandstone_specimen"))


def test_split_case_with_ranks_without_edges(tmp_path_factory: pytest.TempPathFactory) -> None:
    comm = MPI.COMM_WORLD
    if comm.size < 2:
        pytest.skip("needs MPI ranks")
    import sandstone_specimen as S

    out = comm.bcast(str(tmp_path_factory.mktemp("split")) if comm.rank == 0 else None, root=0)
    o = S.options(["frac=F", "law=M1", "hist=HA", "mesh=coarse", f"out={out}", "id=SPLIT",
                   "bridge=total"])
    fv, _info = S.build(o)
    n_edges = len(fv.faults.e_cells)
    empty = comm.allreduce(int(n_edges == 0), op=MPI.SUM)
    if empty == 0:
        pytest.skip("no rank without split edges in this partition")
    assert fv.faults.e_len.shape == (n_edges,)
    r = fv.solve(60.0)
    assert comm.allreduce(int(r.converged), op=MPI.MIN) == 1
    assert np.all(np.isfinite(fv.p.x.array))
