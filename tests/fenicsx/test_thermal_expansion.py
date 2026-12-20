"""anisotropic skeleton thermal expansion, checks TE-1 … TE-4."""

from __future__ import annotations

import pytest

pytestmark = pytest.mark.fenicsx

dolfinx = pytest.importorskip("dolfinx")


def test_te1_te3_material_point() -> None:
    from geosimux.verification.thermal_expansion_checks import material_point_checks

    r = material_point_checks()
    print(f"MEAS TE-1..3 {r}")
    assert r["passed"], r


def test_te4_free_block() -> None:
    from geosimux.verification.thermal_expansion_checks import fem_check

    r = fem_check()
    print(f"MEAS TE-4 {r}")
    assert r["passed"], r
