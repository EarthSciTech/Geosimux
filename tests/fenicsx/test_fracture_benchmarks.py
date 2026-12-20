"""Interface benchmarks F-00..F-18.

Each runs the registered benchmark at its registered resolution and asserts its registered
acceptance criterion. The long runs are marked ``slow``;
``geosimux-benchmarks --frac`` runs every case regardless.
"""

import pytest

pytest.importorskip("dolfinx")
pytest.importorskip("petsc4py")

from geosimux.verification.fracture_benchmarks import FRACTURE_REGISTRY, run_fracture

pytestmark = [pytest.mark.fenicsx, pytest.mark.benchmark]

SLOW = {"F-02", "F-04", "F-06", "F-07", "F-08", "F-12", "F-16", "F-17", "F-18"}


@pytest.mark.parametrize(
    "benchmark_id",
    [pytest.param(b, marks=pytest.mark.slow) if b in SLOW else b for b in FRACTURE_REGISTRY],
)
def test_fracture_benchmark_passes(benchmark_id):
    result = run_fracture(benchmark_id)
    assert result.passed, (result.metric, result.value, result.tolerance, result.details)
