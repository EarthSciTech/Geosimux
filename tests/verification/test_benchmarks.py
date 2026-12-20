import pytest

from geosimux.verification.benchmarks import REGISTRY, run


@pytest.mark.benchmark
@pytest.mark.parametrize("benchmark_id", sorted(REGISTRY))
def test_registered_benchmark_passes(benchmark_id):
    result = run(benchmark_id)
    assert result.passed, (
        f"{benchmark_id}: {result.metric} = {result.value} (tol {result.tolerance}); "
        f"{result.details}"
    )


def test_baseline_comparison_flags_regression_drift_and_missing():
    from geosimux.verification.run_benchmarks import compare_to_baseline

    base = {
        "results": [
            {"benchmark_id": "B-x", "metric": "m", "value": 1.0, "passed": True},
            {"benchmark_id": "B-y", "metric": "m", "value": 2.0, "passed": True},
            {"benchmark_id": "B-z", "metric": "m", "value": 3.0, "passed": True},
        ]
    }
    now = [
        {"benchmark_id": "B-x", "metric": "m", "value": 1.0 + 1e-9, "passed": True},
        {"benchmark_id": "B-y", "metric": "m", "value": 2.1, "passed": False},
        {"benchmark_id": "B-n", "metric": "m", "value": 0.0, "passed": True},
    ]
    msgs = compare_to_baseline(now, base, drift_rtol=1e-6)
    kinds = sorted(m.split()[0] for m in msgs)
    assert kinds == ["DRIFT", "MISSING", "NEW", "REGRESSION"]
    assert not any("B-x" in m for m in msgs)


def test_runner_against_committed_baseline(tmp_path, repo_root):
    from geosimux.verification.run_benchmarks import main

    baseline = repo_root / "benchmarks" / "results" / "summary.json"
    assert baseline.exists(), "commit benchmarks/results (geosimux-benchmarks) before CI"
    assert main(["B-01a", "--out", str(tmp_path), "--baseline", str(baseline)]) == 0
