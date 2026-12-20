"""F-S1: the slip-increment step criterion on Example 6 L0, first 1.5 days.

Without the criterion this case slips up to 7 mm per step on day 2.
"""

import csv
from pathlib import Path

import pytest
import yaml

pytest.importorskip("dolfinx")
pytest.importorskip("petsc4py")

from geosimux.config.loader import read_yaml
from geosimux.driver.fem3d import run_case

pytestmark = [pytest.mark.fenicsx]

CASES = Path(__file__).resolve().parents[2] / "configs" / "fem3d"
MAX_DSLIP = 1.0e-3


def test_slip_increments_stay_below_max_dslip(tmp_path):
    cfg = read_yaml(CASES / "faulted_caprock_reactivation_L0.yaml")
    for layer in cfg["layers"]:
        layer["material"] = str((CASES / layer["material"]).resolve())
    cfg["time"].update({"t_end": 1.5 * 86400.0, "max_dslip": MAX_DSLIP})
    cfg["output"] = {"fields": False, "every": 1000}
    path = tmp_path / "case.yaml"
    path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    manifest = run_case(path, tmp_path / "out", verbose=False)
    extra = manifest["extra"]
    with open(tmp_path / "out" / "history.csv", newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    first, last = rows[0], rows[-1]
    # F-20: no conductive part at t = 0; the slipping, dilating fault conducts later
    assert float(first["fault_conductive_run_m"]) == 0.0
    assert float(first["fault_conductive_spans_fault"]) == 0.0
    assert float(last["fault_conductive_run_m"]) > 0.0
    slip = max(float(last["slip_fault_caprock_m"]), float(last["slip_fault_reservoir_m"]))
    assert slip > 0.0  # the fault slips after the day-1 ramp
    assert 0.0 < extra["max_accepted_dslip_m"] <= MAX_DSLIP


def test_pressure_increments_stay_below_max_dp(tmp_path):
    """F-T1: the pore-pressure increment criterion on Example 6 L0."""
    max_dp = 5.0e5
    cfg = read_yaml(CASES / "faulted_caprock_reactivation_L0.yaml")
    for layer in cfg["layers"]:
        layer["material"] = str((CASES / layer["material"]).resolve())
    cfg["time"].update({"t_end": 1.5 * 86400.0, "max_dslip": MAX_DSLIP, "max_dp": max_dp})
    cfg["output"] = {"fields": False, "every": 1000}
    path = tmp_path / "case.yaml"
    path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    extra = run_case(path, tmp_path / "out", verbose=False)["extra"]
    assert 0.0 < extra["max_accepted_dp_Pa"] <= max_dp
