"""PE-2: the FEM Darcy flux uses k₀ exp(g κ) of the committed plastic state."""

from __future__ import annotations

import pytest

pytest.importorskip("dolfinx")
pytestmark = [pytest.mark.fenicsx]


def test_pe2_column_flux() -> None:
    from geosimux.verification.edz_checks import pe2_column

    r = pe2_column()
    print(f"MEAS PE-2 {r}")
    assert r["kappa_mean"] > 1e-3 and r["factor_vs_exp"] == 0.0
    assert r["rel_error"] <= 1e-8
