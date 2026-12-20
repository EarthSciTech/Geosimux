"""Stage E: Liakopoulos laws and reference reader, interior-mobility boundaries,
partially saturated consolidation, 3D Jacobian."""

from __future__ import annotations

import numpy as np
import pytest

pytestmark = pytest.mark.fenicsx

dolfinx = pytest.importorskip("dolfinx")


def test_liakopoulos_laws() -> None:
    from geosimux.verification.hm_benchmarks import mp_e0

    r = mp_e0()
    assert r["passed"], r


def test_ogs_reference_readable() -> None:
    from geosimux.verification.hm_benchmarks import P_ATM, ogs_profile

    p = ogs_profile(7200.0)
    assert p["y"].size == 101
    assert p["p_g"].max() == pytest.approx(P_ATM)
    assert -0.005 < p["u_y"].min() < -0.004


def test_liakopoulos_coarse_runs_and_settles_like_ogs() -> None:
    from geosimux.verification.hm_benchmarks import ogs_profile, run_liakopoulos

    r = run_liakopoulos(25)
    ours = r["profiles"]["7200"]["u_y"][-1]
    ref = ogs_profile(7200.0)["u_y"][-1]
    assert abs(ours - ref) / abs(ref) < 0.02


def test_interior_mobility_equals_upwind_for_outflow() -> None:
    """For a pure outflow boundary the two mobility options give the same flux."""
    from geosimux.coupling.flow_models.compositional_fv import (
        FVRegion,
        PhaseFluid,
        StateBoundary,
        TwoPhaseFV,
    )
    from geosimux.fluids.properties import Constant, LinearisedDensity
    from geosimux.multiphase import BrooksCorey
    from geosimux.verification.multiphase_benchmarks import _column, _facet_tags

    out = []
    for mob in ("upwind", "interior"):
        msh = _column(5, 1.0, 0.1, 0)
        ft = _facet_tags(msh, {1: lambda x: np.isclose(x[0], 1.0)})
        fv = TwoPhaseFV(
            msh,
            [FVRegion((1e-13, 1e-13), 0.2, BrooksCorey(1e4, 2.0))],
            PhaseFluid(LinearisedDensity(1000.0, 2e9, 0.0, 1e7, 293.15), Constant(1e-3)),
            None,
            facet_tags=ft,
            boundaries=[StateBoundary(1, 9e6, 0.0, mobility=mob)],  # type: ignore[arg-type]
        )
        fv.set_initial(1e7, 0.0)  # single phase, pressure falls towards the boundary: outflow
        assert fv.step(1e3).converged
        out.append(fv.cell_values())
    assert np.allclose(out[0]["p_l"], out[1]["p_l"], rtol=0, atol=1e-6)
    assert np.allclose(out[0]["s_g"], out[1]["s_g"], rtol=0, atol=1e-12)


def test_partially_saturated_consolidation() -> None:
    from geosimux.verification.hm_benchmarks import _E4, _e4_model, _e4_undrained_0d

    fv = _e4_model(20)
    c = _E4
    m = c["K"] + 4.0 * c["G"] / 3.0
    t_ref = c["H"] ** 2 / (c["k"] / c["mu_l"] * m)
    assert fv.step(1e-6 * t_ref).converged
    p0d, s0d, _ = _e4_undrained_0d(fv._e4["law"])
    cv = fv.cell_values()
    low = cv["x"][:, 1] < 0.5
    assert np.max(np.abs(cv["p_l"][low] - p0d)) / abs(p0d - c["p_l0"]) < 1e-6
    assert np.max(np.abs(cv["s_g"][low] - s0d)) / s0d < 1e-8


def test_3d_jacobian() -> None:
    from geosimux.verification.hm_benchmarks import _e6_case
    from geosimux.verification.thermal_benchmarks import _taylor_thermal

    r = _taylor_thermal(_e6_case("mpfa", True), True)
    assert min(min(o) for o in r["orders"].values()) >= 1.9
