"""T-G1: the several-fault map of the faulted section."""

import numpy as np
import pytest

from geosimux.geometry.structured import dipping_plane_map, dipping_planes_map


def _grid() -> np.ndarray:
    x = np.array([0.0, 50.0, 130.0, 200.0, 270.0, 330.0, 400.0])
    z = np.linspace(0.0, 100.0, 11)
    X, Z = np.meshgrid(x, z, indexing="ij")
    return np.column_stack([X.ravel(), np.full(X.size, 5.0), Z.ravel()])


def test_one_plane_equals_the_original_map():
    q = _grid()
    a = dipping_plane_map(200.0, 50.0, 60.0, 0.0, 400.0)(q)
    b = dipping_planes_map([(200.0, 50.0, 60.0)], 0.0, 400.0)(q)
    assert np.array_equal(a, b)


def test_two_planes_land_on_their_faults_and_keep_the_sides():
    q = _grid()
    planes = [(130.0, 50.0, 60.0), (270.0, 40.0, 70.0)]
    out = dipping_planes_map(planes, 0.0, 400.0)(q)
    for xp, zr, dip in planes:
        on = np.isclose(q[:, 0], xp)
        d = np.radians(dip)
        level = (out[on, 0] - xp) * np.sin(d) + (out[on, 2] - zr) * np.cos(d)
        assert np.max(np.abs(level)) <= 1e-12
    sides = np.isclose(q[:, 0], 0.0) | np.isclose(q[:, 0], 400.0)
    assert np.array_equal(out[sides], q[sides])
    assert np.array_equal(out[:, 1:], q[:, 1:])  # y and z untouched


def test_invalid_planes_are_refused():
    with pytest.raises(ValueError, match="distinct"):
        dipping_planes_map([(100.0, 0.0, 60.0), (100.0, 10.0, 60.0)], 0.0, 400.0)
    with pytest.raises(ValueError, match="x_left"):
        dipping_planes_map([(0.0, 0.0, 60.0)], 0.0, 400.0)
