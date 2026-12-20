"""Plasticity in series with hardening creep: levels L2aP … L3bP, B-P10 … B-P12."""

from pathlib import Path

import pytest

from geosimux.config.loader import load_material
from geosimux.constitutive.creep_plasticity import CreepPlastic
from geosimux.constitutive.registry import build_model
from geosimux.verification.benchmarks import REGISTRY
from geosimux.verification.creep_plasticity_benchmarks import CREEP_PLASTIC_REGISTRY

MATS = Path(__file__).resolve().parents[2] / "configs" / "materials"


def test_material_builds_l3ap():
    m = build_model(load_material(MATS / "synthetic_caprock_L3aP.yaml"))
    assert isinstance(m, CreepPlastic) and m.name == "L3aP"
    assert {"X", "R_st", "eps_p", "alpha_p"} <= set(m.state_spec.names)


@pytest.mark.parametrize("bid", sorted(CREEP_PLASTIC_REGISTRY))
def test_creep_plastic_benchmarks_pass(bid):
    assert bid in REGISTRY
    res = CREEP_PLASTIC_REGISTRY[bid]()
    assert res.passed, (bid, res.value, res.details)
