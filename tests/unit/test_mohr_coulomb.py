"""Level MC: parameters, configuration, B-P13 … B-P15."""

from pathlib import Path

import pytest

from geosimux.config.loader import load_material
from geosimux.constitutive.mohr_coulomb import MohrCoulomb, MohrCoulombParameters
from geosimux.constitutive.registry import build_model
from geosimux.verification.benchmarks import REGISTRY
from geosimux.verification.mohr_coulomb_benchmarks import MOHR_COULOMB_REGISTRY

MATS = Path(__file__).resolve().parents[2] / "configs" / "materials"


def test_parameters():
    with pytest.raises(ValueError, match="ψ <= φ"):
        MohrCoulombParameters(20.0, 30.0, 1e6)
    with pytest.raises(ValueError, match="softening"):
        MohrCoulombParameters(30.0, 10.0, 1e6, -1e6)


def test_material_builds_mc():
    m = build_model(load_material(MATS / "synthetic_caprock_MC.yaml"))
    assert isinstance(m, MohrCoulomb)
    assert m.params.phi_deg == 30.0 and m.params.psi_deg == 10.0 and m.params.h == 50e6


@pytest.mark.parametrize("bid", sorted(MOHR_COULOMB_REGISTRY))
def test_mohr_coulomb_benchmarks_pass(bid):
    assert bid in REGISTRY
    res = MOHR_COULOMB_REGISTRY[bid]()
    assert res.passed, (bid, res.value, res.details)
