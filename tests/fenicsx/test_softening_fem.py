"""FEM nonlocal softening plasticity and dilatant damage: fields Ga and Gz run."""

import pytest

pytest.importorskip("dolfinx")
pytest.importorskip("petsc4py")

pytestmark = [pytest.mark.fenicsx]


@pytest.mark.parametrize("mode", ["plastic", "dilatant"])
def test_coarse_softening_bar_runs_and_localises(mode):
    from geosimux.verification.softening_fem import softening_bar

    r = softening_bar(mode, 16, steps=400)
    assert r["converged"], r
    assert r["final_Pa"] < 0.1 * r["peak_Pa"]  # softened
    assert 0.0 < r["zone_width_m"] < 0.25  # the plastic zone does not span the bar
