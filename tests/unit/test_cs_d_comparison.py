"""CS-D comparison set-up."""

from __future__ import annotations

import numpy as np
import pytest

from geosimux.applications import cs_d_comparison as C


def test_graded_mesh_map() -> None:
    n = 20
    xi = np.arange(n + 1) / n
    x = C.graded(xi, 20.0, 0.0505, n)
    assert x[0] == 0.0 and x[-1] == pytest.approx(20.0, rel=1e-12)
    assert x[1] == pytest.approx(0.0505, rel=1e-12)
    h = np.diff(x)
    assert np.allclose(h[1:] / h[:-1], h[1] / h[0], rtol=1e-10)  # geometric


def test_cited_values() -> None:
    assert C.CASE["r_w"] == 0.0505 and C.CASE["p_w"] == 4.5e6 and C.CASE["p0"] == 0.1e6
    assert C.T_BRACKET["T2"] == 6.8e-13 and C.T_BRACKET["T3"] == 9.2e-12
    assert C.OBS["ratio"] == pytest.approx(C.OBS["Q120_ml_min"] / C.OBS["Q5_ml_min"])
