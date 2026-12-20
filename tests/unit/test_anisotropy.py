"""Level L1A, transverse isotropy, Hill and Hosford: configuration and B-A1 … B-A6."""

from pathlib import Path

import numpy as np
import pytest

from geosimux.config.loader import load_material
from geosimux.constitutive.anisotropic_creep import AnisotropicNorton
from geosimux.constitutive.anisotropy import TransverseIsotropy, frame
from geosimux.constitutive.equivalent_stress import Hill, Hosford
from geosimux.constitutive.registry import build_model
from geosimux.verification.anisotropy_benchmarks import ANISOTROPY_REGISTRY
from geosimux.verification.benchmarks import REGISTRY

MATS = Path(__file__).resolve().parents[2] / "configs" / "materials"


def test_frame_is_orthonormal_with_e3_along_axis():
    r = frame((1.0, 2.0, -0.5))
    assert np.allclose(r.T @ r, np.eye(3), atol=1e-14)
    assert np.allclose(r[:, 2], np.array([1.0, 2.0, -0.5]) / np.linalg.norm([1.0, 2.0, -0.5]))
    with pytest.raises(ValueError, match="non-zero"):
        frame((0.0, 0.0, 0.0))


def test_transverse_isotropy_rejects_inadmissible_inputs():
    with pytest.raises(ValueError, match="positive definite"):
        TransverseIsotropy(8e9, 1e9, 0.2, 0.6, 1e9)
    with pytest.raises(ValueError, match="positive"):
        TransverseIsotropy(8e9, -1e9, 0.2, 0.2, 1e9)


def test_reuss_bulk_modulus_of_isotropic_inputs():
    e, nu = 6e9, 0.25
    ti = TransverseIsotropy(e, e, nu, nu, e / (2.0 * (1.0 + nu)))
    assert ti.reuss_bulk_modulus == pytest.approx(e / (3.0 * (1.0 - 2.0 * nu)), rel=1e-12)
    assert ti.mean_shear_modulus == pytest.approx(e / (2.0 * (1.0 + nu)), rel=1e-12)


def test_hosford_exponent_limits():
    with pytest.raises(ValueError, match="convexity"):
        Hosford(0.5)
    from pydantic import ValidationError

    from geosimux.config.schema import ConstitutiveBlock

    with pytest.raises(ValidationError, match="hosford_exponent"):  # the flow needs ∂N/∂σ: a >= 2
        ConstitutiveBlock.model_validate(
            {"level": "L1A", "equivalent_stress": "hosford", "hosford_exponent": 1.5}
        )


def test_material_builds_l1a():
    m = build_model(load_material(MATS / "synthetic_caprock_L1A.yaml"))
    assert isinstance(m, AnisotropicNorton)
    assert isinstance(m.measure, Hill)
    assert m.elastic.bulk_modulus == pytest.approx(5e9, rel=1e-12)  # Reuss


@pytest.mark.parametrize("bid", sorted(ANISOTROPY_REGISTRY))
def test_anisotropy_benchmarks_pass(bid):
    assert bid in REGISTRY
    res = ANISOTROPY_REGISTRY[bid]()
    assert res.passed, (bid, res.value, res.details)
