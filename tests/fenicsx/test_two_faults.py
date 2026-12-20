"""F-21, F-22: a faulted section with two faults."""

import csv
from pathlib import Path

import numpy as np
import pytest
import yaml

pytest.importorskip("dolfinx")
pytest.importorskip("petsc4py")

from geosimux.config.loader import read_yaml
from geosimux.driver.fem3d import build_problem, run_case
from geosimux.io.thm_output import THMOutput, fault_summary

pytestmark = [pytest.mark.fenicsx]

CASES = Path(__file__).resolve().parents[2] / "configs" / "fem3d"
CASE = CASES / "faulted_caprock_two_faults_L1.yaml"


def test_two_fault_initial_state(tmp_path):
    """F-21: both faults built, one colour, elastic initial step in equilibrium, all stick."""
    prob, _, _ = build_problem(read_yaml(CASE), CASES)
    assert [i.name for i in prob.interfaces] == ["fault_a", "fault_b"]
    assert len(set(prob.colours)) == 1  # separated faults share one colour
    out = THMOutput(prob, tmp_path, fields=False)
    assert prob.try_step(0.0, 0.0).converged
    prob.commit(0.0)
    assert float(np.max(np.abs(prob.collapsed("M").x.array))) < 1e-9
    assert float(np.max(np.abs(prob.collapsed("J1").x.array))) < 1e-9
    for k in range(2):
        assert prob.msh.comm.allreduce(len(prob.interfaces[k].geometry.facets)) > 0
        assert fault_summary(prob, k)["fraction_stick"] == 1.0
        td = out.fault_indicators(k)["max_dilation_tendency"]
        assert td == pytest.approx(0.75, abs=1e-9)
    prob.close()


def test_two_fault_run_slips_the_fault_near_the_injection(tmp_path):
    """F-22: the first 3 days with slip control complete and fault_a slips."""
    cfg = read_yaml(CASE)
    for layer in cfg["layers"]:
        layer["material"] = str((CASES / layer["material"]).resolve())
    cfg["time"].update({"t_end": 3.0 * 86400.0, "max_dslip": 1.0e-3})
    cfg["output"] = {"fields": False, "every": 1000}
    path = tmp_path / "case.yaml"
    path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    manifest = run_case(path, tmp_path / "out", verbose=False)
    with open(tmp_path / "out" / "history.csv", newline="", encoding="utf-8") as fh:
        last = list(csv.DictReader(fh))[-1]
    assert float(last["fault_a_max_slip_m"]) > 0.0
    assert manifest["extra"]["max_accepted_dslip_m"] <= 1.0e-3
