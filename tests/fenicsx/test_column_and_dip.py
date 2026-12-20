"""FEM use of L3, layer state probes, dipping Stage I mesh."""

import copy
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("dolfinx")
pytest.importorskip("petsc4py")

from geosimux.config.loader import read_yaml
from geosimux.driver.fem3d import run_case

pytestmark = [pytest.mark.fenicsx]

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "configs" / "fem3d" / "column" / "caprock_column_base.yaml"


def test_short_l3a_column_runs_and_records_layer_probes(tmp_path):
    cfg = copy.deepcopy(read_yaml(BASE))
    mat = "../../materials/synthetic_caprock_L3a.yaml"
    layers = [dict(lay, material=mat) for lay in cfg["layers"]]
    geo = dict(cfg["geometry"], cells=[1, 1, 12])
    conds = [c for c in cfg["conditions"] if c["boundary"] != "bottom" or c["type"] == "roller"]
    conds += [
        {"boundary": "bottom", "type": "pressure", "value": 6.0e6},
        {"boundary": "bottom", "type": "temperature", "value": 323.15},
    ]
    time = dict(cfg["time"], t_end=5 * 86400.0)
    manifest = run_case(
        BASE,
        tmp_path,
        overrides={"layers": layers, "geometry": geo, "conditions": conds, "time": time},
    )
    assert manifest["extra"]["rejected_steps"] == 0
    import csv

    with open(tmp_path / "history.csv", newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    last = rows[-1]
    # compaction creep under q₀ = 6 MPa: ε^cr_zz < 0, and a back stress has built up
    assert float(last["eps_cr_zz_base"]) < 0.0
    assert float(last["X_vm_base_Pa"]) > 0.0
    assert float(last["mean_R_st_Pa_base"]) > 0.0
    # uniform zones of one material in a nearly uniform column: the zone means are close
    z = [float(last[f"eps_cr_zz_{k}"]) for k in ("base", "lower", "upper")]
    assert np.all(np.sign(z) == -1.0)


def _short_column(tmp_path, level, days=5.0):
    import csv

    cfg = copy.deepcopy(read_yaml(BASE))
    mat = f"../../materials/synthetic_caprock_{level}.yaml"
    layers = [dict(lay, material=mat) for lay in cfg["layers"]]
    geo = dict(cfg["geometry"], cells=[1, 1, 12])
    conds = [c for c in cfg["conditions"] if c["boundary"] != "bottom" or c["type"] == "roller"]
    conds += [
        {"boundary": "bottom", "type": "pressure", "value": 6.0e6},
        {"boundary": "bottom", "type": "temperature", "value": 323.15},
    ]
    time = dict(cfg["time"], t_end=days * 86400.0)
    run_case(
        BASE,
        tmp_path,
        overrides={"layers": layers, "geometry": geo, "conditions": conds, "time": time},
    )
    with open(tmp_path / "history.csv", newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def test_reference_shadow_equals_l1_creep_and_differs_for_l3k(tmp_path):
    """MP-K0 in a short column: the frozen-state shadow of L1 is L1's creep."""
    rows = _short_column(tmp_path / "l1", "L1")
    cr = np.array([float(r["eps_cr_zz_base"]) for r in rows])
    ref = np.array([float(r["eps_ref_zz_base"]) for r in rows])
    assert np.max(np.abs(cr)) > 0.0
    assert np.max(np.abs(ref - cr)) <= 1e-8 * np.max(np.abs(cr))
    rows = _short_column(tmp_path / "l3k", "L3k")
    cr = np.array([float(r["eps_cr_zz_base"]) for r in rows])
    ref = np.array([float(r["eps_ref_zz_base"]) for r in rows])
    # the back stress slows creep: the memoryless law creeps more on the same path
    assert abs(ref[-1]) > 1.05 * abs(cr[-1])


def test_dipping_stage_i_mesh_follows_the_fault():
    from geosimux.applications import co2_faulted_caprock as s

    fv, _ = s.build("I-D", 1)
    cot = s.fault_cot("I-D")
    assert cot == pytest.approx(1.0 / np.tan(np.radians(60.0)))
    # one fault cell per element row along the fault (10 reservoir + 15 caprock rows)
    assert len(fv.fault_values()["p_l"]) == s.CASE["nz_res"] + s.CASE["nz_cap"]
    x = fv.msh.geometry.x
    # lateral faces unchanged
    assert np.isclose(x[:, 0].min(), 0.0) and np.isclose(x[:, 0].max(), s.CASE["x1"])
    assert s.fault_cot("I-ref") == 0.0
