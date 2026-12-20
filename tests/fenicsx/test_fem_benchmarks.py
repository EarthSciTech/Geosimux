"""FEM benchmarks: 2D baselines and 3D benchmarks.

Each runs the registered benchmark at its registered resolution and asserts its registered
acceptance criterion. The heavy 3D runs (B-21, B-23, B-10,
B-10-MPI) are marked ``slow``; ``geosimux-benchmarks --fem`` runs every benchmark regardless.
"""

import pytest

pytest.importorskip("dolfinx")
pytest.importorskip("petsc4py")

from geosimux.verification.fem_benchmarks import FEM_REGISTRY, run_fem

pytestmark = [pytest.mark.fenicsx, pytest.mark.benchmark]

SLOW = {"B-21", "B-23", "B-10", "B-10-MPI", "B-11", "B-10-MPI4"}


@pytest.mark.parametrize(
    "benchmark_id",
    [pytest.param(b, marks=pytest.mark.slow) if b in SLOW else b for b in FEM_REGISTRY],
)
def test_fem_benchmark_passes(benchmark_id):
    result = run_fem(benchmark_id)
    assert result.passed, (result.metric, result.value, result.tolerance, result.details)
