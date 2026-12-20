"""Coupled THM-creep benchmarks B-24 … B-41.

Each runs the registered benchmark and asserts its registered (or recorded amended) acceptance
criterion. Long runs are marked ``slow``;
``geosimux-benchmarks --thm`` runs every one regardless.
"""

import shutil

import pytest

pytest.importorskip("dolfinx")
pytest.importorskip("petsc4py")

from geosimux.verification.thm_benchmarks import THM_REGISTRY, run_thm

pytestmark = [pytest.mark.fenicsx, pytest.mark.benchmark]

#: wall time above about one minute on a laptop core
SLOW = {"B-25", "B-27", "B-30", "B-32", "B-35", "B-37", "B-37-MPI4", "B-39", "B-40"}
NEEDS_MPIEXEC = {"B-37", "B-37-MPI4"}


def _param(bid):
    marks = [pytest.mark.slow] if bid in SLOW else []
    if bid in NEEDS_MPIEXEC:
        marks.append(pytest.mark.skipif(shutil.which("mpiexec") is None, reason="needs mpiexec"))
    return pytest.param(bid, marks=marks)


@pytest.mark.parametrize("benchmark_id", [_param(b) for b in THM_REGISTRY])
def test_thm_benchmark_passes(benchmark_id):
    result = run_thm(benchmark_id)
    assert result.passed, (result.metric, result.value, result.tolerance, result.details)
