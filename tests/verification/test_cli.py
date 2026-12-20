import json

import numpy as np

from geosimux.driver.cli import main as mp_main
from geosimux.environment import check_versions
from geosimux.verification.run_benchmarks import main as bench_main


def test_material_point_cli_end_to_end(configs_dir, tmp_path):
    assert (
        mp_main([str(configs_dir / "cases" / "mp_norton_cyclic.yaml"), "--out", str(tmp_path)]) == 0
    )
    manifest = json.loads((tmp_path / "manifest.json").read_text())
    assert manifest["config_sha256"] and manifest["extra"]["rejected_steps"] == 0
    data = np.genfromtxt(tmp_path / "history.csv", delimiter=",", names=True)
    assert data.size > 100
    assert (tmp_path / "diagnostics.jsonl").stat().st_size > 0


def test_cli_reports_configuration_errors(tmp_path, capsys):
    bad = tmp_path / "bad.yaml"
    bad.write_text("kind: material_point\n")
    assert mp_main([str(bad), "--out", str(tmp_path)]) == 2
    assert "validation error" in capsys.readouterr().err


def test_benchmark_runner_writes_results(tmp_path):
    assert bench_main(["B-01a", "B-15", "--out", str(tmp_path)]) == 0
    summary = json.loads((tmp_path / "summary.json").read_text())
    assert [r["benchmark_id"] for r in summary["results"]] == ["B-01a", "B-15"]


def test_environment_check_reports_without_crashing():
    problems = check_versions(strict=False)
    assert isinstance(problems, list)
