"""DG0 two-phase flow model (part 2): Jacobian, orientation, conservation, limits."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

pytestmark = pytest.mark.fenicsx

dolfinx = pytest.importorskip("dolfinx")


def _strip(n: int, length: float = 1.0):  # type: ignore[no-untyped-def]
    from geosimux.verification.multiphase_benchmarks import _column, _facet_tags

    msh = _column(n, length, 0.01, 0)
    ft = _facet_tags(
        msh, {1: lambda x: np.isclose(x[0], 0.0), 2: lambda x: np.isclose(x[0], length)}
    )
    return msh, ft


def test_taylor_remainder_second_order() -> None:
    from geosimux.verification.multiphase_benchmarks import mp_b10

    r = mp_b10(4)
    assert min(min(o) for o in r["orders"].values()) >= 1.9


def test_mirror_image_equal(tmp_path: Path) -> None:
    from geosimux.verification.multiphase_benchmarks import b11_dump

    b11_dump(tmp_path / "a.npz", steps=3)
    b11_dump(tmp_path / "b.npz", mirror=True, steps=3)
    a, b = np.load(tmp_path / "a.npz"), np.load(tmp_path / "b.npz")
    assert np.allclose(a["x"], b["x"], atol=1e-12)
    assert np.max(np.abs(a["p"] - b["p"])) <= 1e-10 * np.max(np.abs(a["p"]))
    assert np.max(np.abs(a["s"] - b["s"])) <= 1e-10


def test_buckley_leverett_coarse_and_conservation() -> None:
    from geosimux.verification.multiphase_benchmarks import mp_b1

    r = mp_b1((25, 50))
    assert r["MP-B7_worst"] <= 1e-10
    assert r["rows"][-1]["L1"] < 0.03
    assert r["order"] > 0.5


def test_single_phase_limit_and_linear_steady_state() -> None:
    from geosimux.coupling.flow_models.compositional_fv import (
        FVRegion,
        PhaseFluid,
        StateBoundary,
        TwoPhaseFV,
    )
    from geosimux.fluids.properties import Constant, LinearisedDensity
    from geosimux.multiphase import BrooksCorey

    liquid = PhaseFluid(LinearisedDensity(1000.0, 2e9, 0.0, 1e7, 293.15), Constant(1e-3))
    gas = PhaseFluid(Constant(100.0), Constant(2e-5))
    out = []
    for gas_model in (None, gas):
        msh, ft = _strip(40)
        bcs = [StateBoundary(1, 1.1e7, 0.0), StateBoundary(2, 1e7, 0.0)]
        fv = TwoPhaseFV(
            msh,
            [FVRegion((1e-13, 1e-13), 0.2, BrooksCorey(1e4, 2.0))],
            liquid,
            gas_model,
            facet_tags=ft,
            boundaries=bcs,
        )
        fv.set_initial(1e7, 0.0)
        fv.run(2e4, 1e3)
        out.append(fv.cell_values())
    # (a) two-phase model with gas absent equals the one-phase model (MP-B5 (a), rigid part)
    assert np.max(np.abs(out[0]["p_l"] - out[1]["p_l"])) <= 1e-6
    assert np.all(out[1]["s_g"] == 0.0)
    # steady state: linear pressure (two-point fluxes are exact in 1D), long time
    msh, ft = _strip(20)
    fv = TwoPhaseFV(
        msh,
        [FVRegion((1e-13, 1e-13), 0.2, BrooksCorey(1e4, 2.0))],
        PhaseFluid(Constant(1000.0), Constant(1e-3)),
        None,
        facet_tags=ft,
        boundaries=[StateBoundary(1, 1.1e7, 0.0), StateBoundary(2, 1e7, 0.0)],
    )
    fv.set_initial(1e7, 0.0)
    fv.run(1e3, 1e3)
    cv = fv.cell_values()
    exact = 1.1e7 - 1e6 * cv["x"][:, 0]
    assert np.max(np.abs(cv["p_l"] - exact)) <= 1e-6 * 1e6


def test_rejects_simplex_meshes() -> None:
    from dolfinx import mesh
    from mpi4py import MPI

    from geosimux.coupling.flow_models.compositional_fv import FVRegion, PhaseFluid, TwoPhaseFV
    from geosimux.fluids.properties import Constant
    from geosimux.multiphase import BrooksCorey

    msh = mesh.create_unit_square(MPI.COMM_WORLD, 2, 2)
    with pytest.raises(ValueError, match="quadrilateral"):
        TwoPhaseFV(
            msh,
            [FVRegion((1e-13, 1e-13), 0.2, BrooksCorey(1e4, 2.0))],
            PhaseFluid(Constant(1000.0), Constant(1e-3)),
            None,
        )


# ------------------------------------------------------------------ part 4: poromechanics
def test_taylor_remainder_with_mechanics() -> None:
    from geosimux.verification.multiphase_benchmarks import mp_b10

    r = mp_b10(3, mech=True)
    assert min(min(o) for o in r["orders"].values()) >= 1.9


def test_gas_absent_equals_single_phase_with_mechanics() -> None:
    from geosimux.verification.multiphase_benchmarks import _gas_absent_vs_single

    r = _gas_absent_vs_single(20, 10)
    assert r["max_dp_Pa"] <= 1e-5 and r["max_du_m"] <= 1e-11 and r["max_Sg"] <= 1e-9


def test_terzaghi_coarse_and_undrained_first_step() -> None:
    from geosimux.verification.multiphase_benchmarks import _terzaghi, _undrained_overshoot

    assert _terzaghi(50, 50)["max"] < 1e-2
    over = _undrained_overshoot(40, (1e-6,))
    assert over["1e-06"]["overshoot"] <= 1e-9


def test_rigid_limit_ratio() -> None:
    from geosimux.verification.multiphase_benchmarks import mp_b8

    r = mp_b8(20)
    assert 8.0 <= r["ratio"] <= 12.0


def test_initial_porosity_is_reference_at_nonzero_pressure() -> None:
    """Regression (part 4): set_initial at π_0 ≠ 0 must give φ(t = 0) = φ_0, not φ_0 + π_0/N."""
    from geosimux.verification.multiphase_benchmarks import _small_case

    fv = _small_case(4, mech=True)
    fv.set_initial(1e7, 0.3)
    n0 = fv.V0.dofmap.index_map.size_local
    assert np.max(np.abs(fv.phi_n.x.array[:n0] - fv.phi.x.array[:n0])) <= 1e-15
    assert np.max(np.abs(fv.pi_n.x.array[:n0] - fv.pi_0.x.array[:n0])) == 0.0
