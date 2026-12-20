"""Log-density fluid storage in the THM residual (WD-1 and WD-2)."""

import math

import pytest

pytest.importorskip("dolfinx")
pytest.importorskip("petsc4py")

pytestmark = [pytest.mark.fenicsx]


def test_wd1_linear_model_reproduces_constant_coefficients():
    from geosimux.verification.water_checks import linear_model_regression

    rel = linear_model_regression()
    assert all(v <= 1e-10 for v in rel.values()), rel


@pytest.mark.parametrize("n_steps", [2, 16])
def test_wd2_undrained_heating_is_exact_for_any_step_count(n_steps):
    from geosimux.fluids.water import PolynomialWaterDensity
    from geosimux.verification.water_checks import undrained_heating

    model = PolynomialWaterDensity(
        coeffs=((math.log(1000.0), 1e8 / 2.2e9), (-0.02, 0.002), (-0.02, 0.0)),
        t_c=293.15,
        t_s=100.0,
        p_c=0.0,
        p_s=1e8,
        t_range=(273.15, 423.15),
        p_range=(0.0, 1e8),
    )
    res = undrained_heating(model, n_steps)
    assert res["rel_error"] <= 1e-10, res


def test_vw2_steady_column_with_viscosity_model() -> None:
    """VW-2: the Darcy flux uses μ_w(p, T); steady profile to 1e-4 of Δp."""
    from pathlib import Path

    from geosimux.fluids.water import VogelWaterViscosity
    from geosimux.verification.water_checks import steady_viscosity_column

    root = Path(__file__).resolve().parents[2]
    model = VogelWaterViscosity.from_json(root / "data" / "water" / "water_viscosity_fit.json")
    r = steady_viscosity_column(model)
    print(f"MEAS VW-2 {r}")
    assert r["model_effect"] > 10 * r["rel_error"]
    assert r["rel_error"] <= 1e-4
