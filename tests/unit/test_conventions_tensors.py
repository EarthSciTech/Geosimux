import numpy as np
import pytest

from geosimux.core import tensors as t
from geosimux.core.conventions import stress_to_internal, triaxial_stress_tensor


def test_triaxial_tensor_from_compression_positive_data():
    sigma = triaxial_stress_tensor(axial_stress=40e6, confining_pressure=10e6)
    assert np.allclose(np.diag(sigma), [-10e6, -10e6, -40e6])
    assert np.allclose(sigma, sigma.T)


def test_stress_conversion_signs():
    assert stress_to_internal(5.0, "compression_positive") == -5.0
    assert stress_to_internal(5.0, "tension_positive") == 5.0
    with pytest.raises(ValueError):
        stress_to_internal(5.0, "bogus")  # type: ignore[arg-type]


def test_projectors_are_idempotent_and_complementary():
    assert np.allclose(np.einsum("ijkl,klmn->ijmn", t.I4_DEV, t.I4_DEV), t.I4_DEV)
    assert np.allclose(np.einsum("ijkl,klmn->ijmn", t.I4_VOL, t.I4_VOL), t.I4_VOL)
    assert np.allclose(t.I4_DEV + t.I4_VOL, t.I4_SYM)


def test_von_mises_of_uniaxial_stress(rng):
    s = np.zeros((1, 3, 3))
    s[0, 2, 2] = -30e6
    assert t.von_mises(t.dev(s))[0] == pytest.approx(30e6)


def test_mandel4_is_an_isometry_with_consistent_tangent(rng):
    a = t.sym(rng.normal(size=(7, 3, 3)))
    b = t.sym(rng.normal(size=(7, 3, 3)))
    for m in (a, b):
        m[..., 0, 2] = m[..., 2, 0] = m[..., 1, 2] = m[..., 2, 1] = 0.0
    assert np.allclose(t.ddot(a, b), np.einsum("...i,...i", t.to_mandel4(a), t.to_mandel4(b)))
    assert np.allclose(t.from_mandel4(t.to_mandel4(a)), a)
    c = t.isotropic_stiffness(10e9, 6e9)
    lhs = t.to_mandel4(t.contract42(c, a))
    rhs = np.einsum("ij,...j->...i", t.tangent_to_mandel4(c), t.to_mandel4(a))
    assert np.allclose(lhs, rhs)


def test_mandel6_is_an_isometry_with_consistent_tangent(rng):
    """3D packing: isometry, round trip and tangent consistency, incl. a
    non-isotropic tangent with no symmetry in its last pair (stress symmetric, so the first
    pair is symmetric)."""
    a = t.sym(rng.normal(size=(7, 3, 3)))
    b = t.sym(rng.normal(size=(7, 3, 3)))
    assert np.allclose(t.ddot(a, b), np.einsum("...i,...i", t.to_mandel6(a), t.to_mandel6(b)))
    assert np.allclose(t.from_mandel6(t.to_mandel6(a)), a)
    general = rng.normal(size=(3, 3, 3, 3))
    general = 0.5 * (general + general.swapaxes(0, 1))
    for c in (t.isotropic_stiffness(10e9, 6e9), general):
        lhs = t.to_mandel6(t.contract42(c, a))
        rhs = np.einsum("ij,...j->...i", t.tangent_to_mandel6(c), t.to_mandel6(a))
        assert np.allclose(lhs, rhs)


def test_mandel_dispatch_by_dimension(rng):
    a = t.sym(rng.normal(size=(3, 3)))
    assert t.mandel_size(2) == 4 and t.mandel_size(3) == 6
    assert np.allclose(t.to_mandel(a, 3), t.to_mandel6(a))
    assert np.allclose(t.to_mandel(a, 2), t.to_mandel4(a))
    assert np.allclose(t.from_mandel(t.to_mandel(a, 3), 3), a)
    with pytest.raises(ValueError):
        t.mandel_size(1)
