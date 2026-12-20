"""Level MCC: parameters, configuration, benchmarks B-M1 … B-M5."""

from pathlib import Path

import numpy as np
import pytest
import yaml

from geosimux.config.loader import load_material
from geosimux.constitutive.camclay import CamClayParameters, ModifiedCamClay
from geosimux.constitutive.registry import build_model
from geosimux.verification.benchmarks import REGISTRY
from geosimux.verification.camclay_benchmarks import CAMCLAY_REGISTRY

ROOT = Path(__file__).resolve().parents[2]
MATS = ROOT / "configs" / "materials"


def test_parameters():
    with pytest.raises(ValueError, match="positive"):
        CamClayParameters(1.0, 0.0, 1e6)
    cc = CamClayParameters.from_friction_angle(30.0, 0.01, 1e6)
    assert cc.m_cs == pytest.approx(1.2)


def test_material_file_builds_mcc():
    m = build_model(load_material(MATS / "synthetic_caprock_MCC.yaml"))
    assert isinstance(m, ModifiedCamClay)
    assert m.camclay.p_c0 == pytest.approx(8e6) and m.camclay.m_cs == pytest.approx(1.2)
    st = m.initial_state(2)
    assert np.all(st["p_c"] == 8e6)


def test_lambda_kappa_form(tmp_path):
    mat = yaml.safe_load((MATS / "synthetic_caprock_MCC.yaml").read_text(encoding="utf-8"))
    mat["constitutive"]["camclay"] = {
        "M": 1.0,
        "lambda": 0.1,
        "kappa": 0.02,
        "e0": 0.6,
        "p_c0": 1e6,
    }
    path = tmp_path / "m.yaml"
    path.write_text(yaml.safe_dump(mat), encoding="utf-8")
    m = build_model(load_material(path))
    assert m.camclay.chi == pytest.approx(0.08 / 1.6)
    mat["constitutive"]["camclay"]["chi"] = 0.05
    path.write_text(yaml.safe_dump(mat), encoding="utf-8")
    with pytest.raises(ValueError, match="give chi, or lambda"):
        load_material(path)


@pytest.mark.parametrize("bid", sorted(CAMCLAY_REGISTRY))
def test_camclay_benchmarks_pass(bid):
    assert bid in REGISTRY
    res = CAMCLAY_REGISTRY[bid]()
    assert res.passed, (bid, res.value, res.details)
