"""nonlocal channel ``alpha`` for MCC and creep + DP (B-P16, B-M6, configuration)."""

from pathlib import Path

import pytest

from geosimux.config.loader import load_material
from geosimux.constitutive.camclay import ModifiedCamClay
from geosimux.constitutive.creep_plasticity import CreepPlastic
from geosimux.constitutive.registry import build_model
from geosimux.verification.benchmarks import REGISTRY
from geosimux.verification.nonlocal_benchmarks_ii import NONLOCAL_II_REGISTRY

MATS = Path(__file__).resolve().parents[2] / "configs" / "materials"


@pytest.mark.parametrize("bid", sorted(NONLOCAL_II_REGISTRY))
def test_benchmarks_pass(bid):
    assert bid in REGISTRY
    res = NONLOCAL_II_REGISTRY[bid]()
    assert res.passed, (bid, res.value, res.details)


@pytest.mark.parametrize(("name", "cls"), [("L3aP", CreepPlastic), ("MCC", ModifiedCamClay)])
def test_materials_build_with_the_channel(name, cls):
    m = build_model(load_material(MATS / f"synthetic_caprock_{name}_nonlocal.yaml"))
    assert isinstance(m, cls) and m.nonlocal_lengths() == {"alpha": 0.05}
    local = build_model(load_material(MATS / f"synthetic_caprock_{name}.yaml"))
    assert local.nonlocal_lengths() == {}


def test_invalid_nonlocal_parameters():
    from geosimux.verification.nonlocal_benchmarks_ii import _mcc

    with pytest.raises(ValueError, match="length"):
        _mcc(-1.0)
