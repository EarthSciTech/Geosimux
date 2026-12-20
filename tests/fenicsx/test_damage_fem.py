"""FEM use of the damage model: F-D2 and the viscous bar (F-D1 diagnosis)."""

import pytest

pytest.importorskip("dolfinx")
pytest.importorskip("petsc4py")

from geosimux.verification.damage_fem import bar_energy, f_d2

pytestmark = [pytest.mark.fenicsx]


def test_fd2_permeability_factor_in_series_flow():
    res = f_d2()
    assert res.passed, res.details


def test_viscous_damage_bar_runs_through_softening():
    """With η_D the softening branch is followed to the end (energy not objective)."""
    out = bar_energy(4, "projected", steps=400, eta_d=0.02)
    assert out["converged"]
    assert out["D_weak"] > 0.99 and out["final_over_peak"] < 1e-3
