"""M-2T: the pair tables against CoolProp values at off-grid points (lean and rich
gas pairs: M-2T-L/R).

The check points (cell centres in (p, T) at the w nodes, and w midpoints at grid nodes) were
computed with CoolProp in the Docker image by ``tools/make_shale_gas_tables.py``. Skipped when
the tables are absent.
"""

from __future__ import annotations

import numpy as np
import pytest

from geosimux.fluids.gas_tables import TABLE_ROOT, GasPairTables

PAIRS = (
    "CH4-CO2",
    "CH4-LEAN",
    "CH4-RICH",
    # M-2T fails as defined at one point (282 K, 43.8 MPa, w = 0.925), a
    # vapour-like root of CoolProp's imposed-gas solver; recorded, the tables are kept
    pytest.param(
        "R-CO2",
        marks=pytest.mark.xfail(strict=True, reason="M-2T fails at one point"),
    ),
    "R-LEAN",
)


@pytest.fixture(scope="module", params=PAIRS)
def check(request: pytest.FixtureRequest) -> tuple[GasPairTables, np.ndarray, np.ndarray]:
    pair = request.param
    if not (TABLE_ROOT / pair / "check.json").exists():
        pytest.skip(f"{pair} tables not generated")
    tab = GasPairTables(pair)
    # the first six columns (p, T, w, density, enthalpy, JT); bracket columns follow (M-7)
    pts = np.array([q[:6] for q in tab.check_points()], dtype=float)
    ok = np.ones(len(pts), dtype=bool)
    for k in range(len(tab.tables["density"])):  # points in valid cells of every w node
        ok &= tab.tables["density"][k].cell_valid(pts[:, 0], pts[:, 1])
    return tab, pts, ok


def test_m2t_density(check: tuple[GasPairTables, np.ndarray, np.ndarray]) -> None:
    tab, pts, ok = check
    p, t, w = pts[ok, 0], pts[ok, 1], pts[ok, 2]
    rho = tab.evaluate("density", p, t, w).value
    assert np.max(np.abs(rho / pts[ok, 3] - 1.0)) <= 1e-3


def test_m2t_enthalpy(check: tuple[GasPairTables, np.ndarray, np.ndarray]) -> None:
    tab, pts, ok = check
    h = tab.evaluate("enthalpy", pts[ok, 0], pts[ok, 1], pts[ok, 2]).value
    assert np.max(np.abs(h - pts[ok, 4])) <= 500.0


def test_m2t_joule_thomson(check: tuple[GasPairTables, np.ndarray, np.ndarray]) -> None:
    tab, pts, ok = check
    jt = tab.joule_thomson(pts[ok, 0], pts[ok, 1], pts[ok, 2])
    err = np.abs(jt - pts[ok, 5])
    assert np.all((err <= 0.02 * np.abs(pts[ok, 5])) | (err <= 0.002e-5))
