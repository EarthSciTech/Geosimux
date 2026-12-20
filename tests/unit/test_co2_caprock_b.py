"""Application B data."""

from __future__ import annotations

from pathlib import Path

import pytest

from geosimux.materials import co2_caprock_b as B

ROOT = Path(__file__).resolve().parents[2]


def test_fault_permeability_from_transmissivity() -> None:
    # T = 2.3e-13 m²/s over 2 m: k = 2.3e-13 · 1e-3/(1000 · 9.81 · 2) = 1.17e-20 m²
    assert B.MAIN_FAULT.permeability_before() == pytest.approx(1.1723e-20, rel=1e-4)
    assert B.MAIN_FAULT.permeability_after() / B.MAIN_FAULT.permeability_before() == (
        pytest.approx(9.2e-12 / 2.3e-13)
    )


def test_values_inside_cited_ranges() -> None:
    f = B.MAIN_FAULT
    assert f.thickness_range[0] <= f.thickness <= f.thickness_range[1]
    assert f.friction_residual < f.friction_static
    lo, hi = f.friction_steady_range
    assert lo <= f.friction_static <= hi
    s = B.STRESS_FS
    assert s.sigma1 > s.sigma2 > s.sigma3 > 0.0
    assert B.CAPROCK.permeability_lab < B.CAPROCK.permeability
    assert B.SHEAR_ZONE.entry_pressure < B.CAPROCK.entry_pressure


def test_caprock_files_exist_and_cited() -> None:
    for rel in B.CAPROCK_FILES.values():
        text = (ROOT / "configs" / "materials" / rel).read_text(encoding="utf-8")
        assert "synthetic: false" in text and "doi:10.1680/geot.2007.57.2.207" in text
