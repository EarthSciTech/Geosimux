"""the pair tables (Hermite in (ln p, T), not-a-knot cubic spline in w).

Synthetic smooth properties tabulated with ``table_from_function``; the interpolant and its
derivatives are compared with the exact function. M-2T (against CoolProp) is in
``test_gas_mixture_reference.py``.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from geosimux.fluids.gas_tables import GasPairTables, natural_spline_matrix, spline_weights
from geosimux.fluids.tables import table_from_function

W = np.round(np.linspace(0.0, 1.0, 11), 10)


def _f(p, t, w):  # smooth, complex-safe
    return 300.0 * (1.0 + 0.4 * w + 0.1 * w**3) * (p / 1e7) ** 0.8 * np.exp(-(t - 350.0) / 200.0)


@pytest.fixture(scope="module")
def pair(tmp_path_factory: pytest.TempPathFactory) -> GasPairTables:
    root = tmp_path_factory.mktemp("gas_tables")
    p = np.geomspace(1e6, 8e7, 41)
    t = np.arange(280.0, 440.1, 5.0)
    meta = {"resident": {"CH4": 1.0}, "injectant": {"CO2": 1.0}}
    for k, w in enumerate(W):
        for q in ("density", "enthalpy"):
            tab = table_from_function(
                lambda pp, tt, w=w: _f(pp, tt, w), p, t, q, "-", metadata=meta | {"w": float(w)}
            )
            tab.save(Path(root) / "TEST" / f"w{k:02d}_{q}")
    return GasPairTables("TEST", root)


def test_spline_reproduces_cubics_exactly() -> None:
    x = np.linspace(0.0, 1.0, 11)
    g = natural_spline_matrix(x)
    w = np.array([0.0, 0.05, 0.33, 0.97, 1.0])
    wv, wd = spline_weights(x, g, w)
    v = 2.0 - x + 0.5 * x**2 - 0.7 * x**3  # not-a-knot reproduces cubics exactly
    assert np.allclose(v @ wv, 2.0 - w + 0.5 * w**2 - 0.7 * w**3, atol=1e-13)
    assert np.allclose(v @ wd, -1.0 + w - 2.1 * w**2, atol=1e-12)


def test_pair_table_interpolation_and_derivatives(pair: GasPairTables) -> None:
    rng = np.random.default_rng(3)
    p = np.exp(rng.uniform(np.log(2e6), np.log(7e7), 200))
    t = rng.uniform(290.0, 430.0, 200)
    w = rng.uniform(0.0, 1.0, 200)
    r = pair.evaluate("density", p, t, w)
    exact = _f(p, t, w)
    assert np.max(np.abs(r.value / exact - 1.0)) < 2e-4
    h = 1e-6
    fd_w = (_f(p, t, w + h) - _f(p, t, w - h)) / (2 * h)
    fd_p = (_f(p * (1 + h), t, w) - _f(p * (1 - h), t, w)) / (2 * h * p)
    fd_t = (_f(p, t + h * t, w) - _f(p, t - h * t, w)) / (2 * h * t)
    assert np.max(np.abs(r.dw - fd_w) / np.abs(exact)) < 1e-3
    assert np.max(np.abs(r.dp - fd_p) / np.abs(fd_p)) < 1e-3
    assert np.max(np.abs(r.dt - fd_t) / np.abs(fd_t)) < 1e-3
    # consistency of the interpolant's own derivatives (central differences of the interpolant)
    e = 1e-6
    rp = pair.evaluate("density", p * (1 + e), t, w).value
    rm = pair.evaluate("density", p * (1 - e), t, w).value
    assert np.max(np.abs((rp - rm) / (2 * e * p) - r.dp) / np.abs(r.dp)) < 1e-6
    wp = pair.evaluate("density", p, t, np.minimum(w + e, 1.0)).value
    wm = pair.evaluate("density", p, t, np.maximum(w - e, 0.0)).value
    dw_fd = (wp - wm) / (np.minimum(w + e, 1.0) - np.maximum(w - e, 0.0))
    assert np.max(np.abs(dw_fd - r.dw) / np.abs(exact)) < 1e-6
