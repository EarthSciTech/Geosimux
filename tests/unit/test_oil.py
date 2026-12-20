"""M-4(b): consistency of the black-oil correlations (fluids/oil.py).

M-4(a) (reproduction of a published worked example) is reported: no worked example
with its inputs was found, so it is unverified.
"""

from __future__ import annotations

import numpy as np
import pytest

from geosimux.fluids.oil import PSI, SCF_PER_STB_TO_M3_PER_M3, OilModel


@pytest.fixture(scope="module")
def oil() -> OilModel:
    return OilModel.from_data(api=45.0, gamma_gas=0.8)


def test_unit_conversions_exact() -> None:
    assert pytest.approx(0.45359237 * 9.80665 / 0.0254**2, rel=1e-15) == PSI
    assert pytest.approx(0.3048**3 / (42 * 231 * 0.0254**3), rel=1e-15) == SCF_PER_STB_TO_M3_PER_M3


@pytest.mark.parametrize("t", [330.0, 380.0, 420.0])
@pytest.mark.parametrize("rs", [20.0, 100.0, 250.0])
def test_bubble_point_inverse_and_continuity(oil: OilModel, t: float, rs: float) -> None:
    pb = float(oil.bubble_point(np.array([t]), np.array([rs]))[0])
    assert float(oil.saturated_rs(np.array([pb]), np.array([t]))[0]) == pytest.approx(rs, rel=1e-12)
    for f in (oil.formation_volume_factor, oil.viscosity, oil.density):
        lo = float(f(np.array([pb * (1 - 1e-13)]), np.array([t]), np.array([rs]))[0])
        hi = float(f(np.array([pb * (1 + 1e-13)]), np.array([t]), np.array([rs]))[0])
        assert abs(hi - lo) <= 1e-12 * abs(lo)


def test_compressibility_positive_and_derivatives(oil: OilModel) -> None:
    rng = np.random.default_rng(1)
    t = rng.uniform(330.0, 420.0, 50)
    rs = rng.uniform(10.0, 250.0, 50)
    pb = oil.bubble_point(t, rs)
    p = pb * rng.uniform(1.05, 3.0, 50)
    assert np.all(oil.compressibility(p, t, rs) > 0.0)
    for name in ("density", "viscosity"):
        v = oil.evaluate(name, p, t, rs)
        h = 1e-6
        fd = (getattr(oil, name)(p * (1 + h), t, rs) - getattr(oil, name)(p * (1 - h), t, rs)) / (
            2 * h * p
        )
        assert np.max(np.abs(v.dp - fd) / np.abs(fd)) < 1e-6
        fd = (getattr(oil, name)(p, t * (1 + h), rs) - getattr(oil, name)(p, t * (1 - h), rs)) / (
            2 * h * t
        )
        assert np.max(np.abs(v.dt - fd) / np.abs(fd)) < 1e-6
