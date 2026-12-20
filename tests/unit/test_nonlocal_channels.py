"""Nonlocal dilatant damage and softening plasticity: configuration and references."""

from pathlib import Path

import numpy as np
import pytest
import yaml

from geosimux.config.loader import load_material
from geosimux.constitutive.damage import DamageParameters, IsotropicDamage
from geosimux.constitutive.plasticity import ElastoPlastic, NortonPlastic
from geosimux.constitutive.registry import build_model
from geosimux.verification.benchmarks import REGISTRY
from geosimux.verification.nonlocal_benchmarks import NONLOCAL_REGISTRY, SOFT
from geosimux.verification.plasticity_benchmarks import ELASTIC, _dp
from geosimux.verification.softening_reference import SofteningBar, solve_softening_bar

ROOT = Path(__file__).resolve().parents[2]
MATS = ROOT / "configs" / "materials"


def test_over_nonlocal_is_validated():
    with pytest.raises(ValueError, match="over_nonlocal"):
        DamageParameters(zeta0=0.0, regularisation="gradient", length=0.1, over_nonlocal=0.5)
    with pytest.raises(ValueError, match="over_nonlocal"):
        ElastoPlastic(ELASTIC, _dp(), nonlocal_length=0.1, over_nonlocal=0.9)


def test_softening_beyond_the_local_limit_is_allowed_only_when_nonlocal():
    steep = _dp(hardening="exponential", alpha_s=1e-5, c_res=0.0)  # c′ = −2e11 Pa
    with pytest.raises(ValueError, match="softening too steep"):
        ElastoPlastic(ELASTIC, steep)
    ElastoPlastic(ELASTIC, steep, nonlocal_length=0.01, over_nonlocal=2.0)


def test_channels_reported_by_the_models():
    ep = ElastoPlastic(ELASTIC, _dp(**SOFT), nonlocal_length=0.02)
    assert ep.nonlocal_lengths() == {"alpha": 0.02}
    dmg = IsotropicDamage(
        ep,
        DamageParameters(zeta0=0.0, regularisation="gradient", length=0.01, f_t=2e6, kappa_s=4e-3),
    )
    assert dmg.nonlocal_lengths() == {"alpha": 0.02, "eq": 0.01, "zeta": 0.01}
    assert "kappa_v" in dmg.state_spec.names


def test_configuration_blocks(tmp_path):
    mat = yaml.safe_load((MATS / "synthetic_caprock_L1P.yaml").read_text(encoding="utf-8"))
    mat["constitutive"]["plasticity"].update(
        {
            "hardening": "exponential",
            "alpha_s": 0.01,
            "regularisation": "gradient",
            "length": "2 cm",
        }
    )
    mat["constitutive"]["damage"] = {
        "regularisation": "gradient",
        "length": "1 cm",
        "over_nonlocal": 3.0,
        "dilatant": {"zeta0": 1e-4, "zeta_D": 2e-3},
    }
    path = tmp_path / "m.yaml"
    path.write_text(yaml.safe_dump(mat), encoding="utf-8")
    m = build_model(load_material(path))
    assert isinstance(m, IsotropicDamage) and isinstance(m.base, NortonPlastic)
    assert m.nonlocal_lengths() == {"alpha": pytest.approx(0.02), "zeta": pytest.approx(0.01)}
    assert m.params.over_nonlocal == 3.0 and m.base.over_nonlocal == 2.0
    mat["constitutive"]["plasticity"].pop("length")
    path.write_text(yaml.safe_dump(mat), encoding="utf-8")
    with pytest.raises(ValueError, match="requires a length"):
        load_material(path)


@pytest.mark.parametrize("bid", sorted(NONLOCAL_REGISTRY))
def test_nonlocal_benchmarks_pass(bid):
    assert bid in REGISTRY
    res = NONLOCAL_REGISTRY[bid]()
    assert res.passed, (bid, res.value, res.details)


def test_reference_needs_over_nonlocal_and_converges():
    w = [
        solve_softening_bar(SofteningBar(over_nonlocal=2.0), "plastic", n, 800)["energy_J_per_m2"]
        for n in (100, 200)
    ]
    assert abs(w[0] - w[1]) / w[1] < 0.02
    with pytest.raises(RuntimeError, match="Newton failed"):
        solve_softening_bar(SofteningBar(over_nonlocal=1.0), "plastic", 50, 800)
    d = solve_softening_bar(SofteningBar(over_nonlocal=2.0), "dilatant", 50, 800)
    assert d["final_Pa"] < 0.01 * d["peak_Pa"] and np.isfinite(d["energy_J_per_m2"])
