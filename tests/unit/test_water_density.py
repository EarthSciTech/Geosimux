"""Water-density models: derivatives and the linear model."""

import math

import numpy as np

from geosimux.fluids.water import LinearWaterDensity, PolynomialWaterDensity

POLY = PolynomialWaterDensity(
    coeffs=((math.log(1000.0), 1e8 / 2.2e9), (-0.02, 0.002), (-0.02, 0.0)),
    t_c=293.15,
    t_s=100.0,
    p_c=0.0,
    p_s=1e8,
    t_range=(273.15, 423.15),
    p_range=(0.0, 1e8),
)


def test_polynomial_derivatives_match_finite_differences():
    p = np.array([1e6, 5e6, 3e7])
    t = np.array([280.0, 330.0, 410.0])
    beta_fd = WaterFD.expansion(POLY, p, t)
    c_fd = WaterFD.compressibility(POLY, p, t)
    assert np.allclose(POLY.expansion(p, t), beta_fd, rtol=1e-7)
    assert np.allclose(POLY.compressibility(p, t), c_fd, rtol=1e-7)


def test_linear_model_constants():
    m = LinearWaterDensity(rho0=998.0, bulk_modulus=2.2e9, beta=2e-4, p0=1e5, t0=293.15)
    assert math.isclose(float(m.density(1e5, 293.15)), 998.0, rel_tol=1e-14)
    assert math.isclose(float(m.expansion(5e6, 350.0)), 2e-4)
    assert math.isclose(float(m.compressibility(5e6, 350.0)), 1 / 2.2e9)


def test_range_check():
    assert POLY.check_range([1e6, 2e6], [300.0, 400.0])
    assert not POLY.check_range([1e6], [450.0])


class WaterFD:
    """Central differences through the base-class defaults."""

    @staticmethod
    def expansion(m, p, t):
        h = 1e-3
        return -(m.log_density(p, t + h) - m.log_density(p, t - h)) / (2 * h)

    @staticmethod
    def compressibility(m, p, t):
        h = 1e3
        return (m.log_density(p + h, t) - m.log_density(p - h, t)) / (2 * h)


def test_iapws95_fit_reproduces_its_reference_samples():
    """WD-3 file (Docker batch D-1): the stored CoolProp samples within the WD-3 criteria."""
    import json
    from pathlib import Path

    path = Path(__file__).resolve().parents[2] / "data/water/iapws95_lnrho_poly.json"
    d = json.loads(path.read_text(encoding="utf-8"))
    m = PolynomialWaterDensity.from_json(path)
    assert all(d["passed"].values())
    for s in d["samples"]:
        assert abs(float(m.density(s["p"], s["T"])) / s["rho"] - 1.0) <= 1e-4
        assert abs(float(m.expansion(s["p"], s["T"])) - s["beta"]) <= 5e-6
        assert abs(float(m.compressibility(s["p"], s["T"])) / s["c_f"] - 1.0) <= 1e-2
