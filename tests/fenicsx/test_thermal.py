"""Thermal mode of TwoPhaseFV: isothermal limit, 0D cells, Jacobian, guards."""

from __future__ import annotations

import numpy as np
import pytest

pytestmark = pytest.mark.fenicsx

dolfinx = pytest.importorskip("dolfinx")


def test_isothermal_limit_matches_stage_c() -> None:
    from geosimux.verification.thermal_benchmarks import mp_d0

    r = mp_d0()
    assert r["passed"], r


def test_heated_closed_cell_matches_0d() -> None:
    from geosimux.verification.thermal_benchmarks import mp_d4

    r = mp_d4(steps=4)
    assert r["passed"], r
    assert r["balance_worst"] <= 1e-10


def test_gas_injection_matches_0d() -> None:
    from geosimux.verification.thermal_benchmarks import mp_d2

    r = mp_d2(steps=4)
    assert r["passed"], r


def test_thermal_jacobian_tpfa_mech() -> None:
    from geosimux.verification.thermal_benchmarks import _d6_case, _taylor_thermal

    r = _taylor_thermal(_d6_case({"flux_scheme": "tpfa"}, True), True)
    assert min(min(o) for o in r["orders"].values()) >= 1.9


def test_thermal_jacobian_mpfa_sheared() -> None:
    from geosimux.verification.thermal_benchmarks import _d6_case, _taylor_thermal

    case = {"flux_scheme": "mpfa", "shear": True, "rotated": True}
    r = _taylor_thermal(_d6_case(case, False), False)
    assert min(min(o) for o in r["orders"].values()) >= 1.9


def test_conduction_column_coarse() -> None:
    from geosimux.verification.thermal_benchmarks import _d1a_run

    e25, e50 = _d1a_run(25), _d1a_run(50)
    assert e50 < 0.3 * e25  # second order with Δt ∝ h²


def test_thermal_stress_dg0() -> None:
    from geosimux.verification.thermal_benchmarks import _d3_run

    e8, e16 = _d3_run(8), _d3_run(16)
    assert 1.8 < e8 / e16 < 2.2  # O(h): the DG0 temperature


def test_thermal_guards() -> None:
    from geosimux.coupling.flow_models.compositional_fv import (
        ComponentFluxBoundary,
        Dissolution,
        FVRegion,
        HeatFluxBoundary,
        PhaseFluid,
        ThermalRegion,
        TwoPhaseFV,
    )
    from geosimux.fluids.properties import Constant
    from geosimux.multiphase import BrooksCorey
    from geosimux.verification.multiphase_benchmarks import _column, _facet_tags
    from geosimux.verification.thermal_benchmarks import _test_enthalpies, _thermal

    msh = _column(4, 1.0, 0.1, 0)
    ft = _facet_tags(msh, {1: lambda x: np.isclose(x[0], 0.0)})
    args = (
        msh,
        [FVRegion((1e-13, 1e-13), 0.2, BrooksCorey(1e4, 2.0))],
        PhaseFluid(Constant(1000.0), Constant(1e-3)),
        PhaseFluid(Constant(100.0), Constant(2e-5)),
    )
    th = _thermal([(2650.0, 900.0, 2.5)], **_test_enthalpies())
    dis = Dissolution(Constant(0.05), Constant(0.0))
    with pytest.raises(ValueError, match="compositional"):
        TwoPhaseFV(*args, facet_tags=ft, thermal=th)
    with pytest.raises(ValueError, match="thermal mode"):
        TwoPhaseFV(*args, facet_tags=ft, dissolution=dis, boundaries=[HeatFluxBoundary(1, 1.0)])
    with pytest.raises(ValueError, match="enthalpy"):
        TwoPhaseFV(
            *args,
            facet_tags=ft,
            dissolution=dis,
            thermal=th,
            boundaries=[ComponentFluxBoundary(1, "c", 1e-5)],
        )
    with pytest.raises(ValueError, match="positive"):
        ThermalRegion(2650.0, 0.0, 2.5)
