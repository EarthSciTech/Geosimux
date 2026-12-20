"""Compositional mode of TwoPhaseFV: limits, equilibrium, trapping, Jacobian."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

pytestmark = pytest.mark.fenicsx

dolfinx = pytest.importorskip("dolfinx")


def test_zero_solubility_equals_immiscible() -> None:
    from geosimux.coupling.flow_models.compositional_fv import Dissolution
    from geosimux.fluids.properties import Constant
    from geosimux.verification.multiphase_benchmarks import _small_case

    for kw in ({"flux_scheme": "tpfa"}, {"flux_scheme": "mpfa", "shear": True, "rotated": True}):
        out = []
        for dis in (None, Dissolution(Constant(0.0), Constant(0.0))):
            fv = _small_case(3, dissolution=dis, **kw)
            fv.set_initial(lambda x: 1e7 - 9.81e3 * (x[1] - 0.5), 0.1)
            for _ in range(2):
                assert fv.step(2e4).converged
            out.append(fv.cell_values())
        a, b = out
        assert np.abs(a["p_l"] - b["p_l"]).max() <= 1e-10 * np.abs(a["p_l"]).max()
        assert np.abs(a["s_g"] - b["s_g"]).max() <= 1e-10
        assert np.all(b["x_l"] == 0.0)


def test_closed_cell_reaches_equilibrium_and_matches_0d() -> None:
    from geosimux.verification.compositional_benchmarks import mp_c2

    r = mp_c2()
    assert r["passed"], r


def test_gas_disappears_with_reservoir() -> None:
    from geosimux.verification.compositional_benchmarks import mp_c3

    r = mp_c3()
    assert r["passed"], r


def test_land_trapping_and_rollback() -> None:
    from geosimux.verification.compositional_benchmarks import mp_c6

    r = mp_c6()
    assert r["passed"], r


def test_compositional_jacobian() -> None:
    from geosimux.coupling.flow_models.compositional_fv import Dissolution, Trapping
    from geosimux.verification import compositional_benchmarks as cb
    from geosimux.verification.multiphase_benchmarks import _small_case

    dis = Dissolution(cb.henry(3e-9), cb.linear_y(1e-3, 2e-11), diffusivity=1e-9, x_ref=0.03)
    fv = _small_case(3, mech=True, flux_scheme="mpfa", shear=True, rotated=True, dissolution=dis)
    for reg in fv.regions:
        reg.trapping = Trapping(0.25)
    r = cb._taylor(fv, mech=True)
    assert min(min(o) for o in r["orders"].values()) >= 1.9


def test_mirror_compositional(tmp_path: Path) -> None:
    from geosimux.verification.compositional_benchmarks import c8_dump

    c8_dump(tmp_path / "a.npz", n=3, steps=2)
    c8_dump(tmp_path / "b.npz", mirror=True, n=3, steps=2)
    a, b = np.load(tmp_path / "a.npz"), np.load(tmp_path / "b.npz")
    assert np.allclose(a["x"], b["x"], atol=1e-12)
    for k in ("s_g", "x_l"):
        assert np.max(np.abs(a[k] - b[k])) <= 1e-10
    assert np.max(np.abs(a["p_l"] - b["p_l"])) <= 1e-10 * np.max(np.abs(a["p_l"]))


def test_component_flux_needs_dissolution() -> None:
    from geosimux.coupling.flow_models.compositional_fv import (
        ComponentFluxBoundary,
        FVRegion,
        PhaseFluid,
        TwoPhaseFV,
    )
    from geosimux.fluids.properties import Constant
    from geosimux.multiphase import BrooksCorey
    from geosimux.verification.multiphase_benchmarks import _column, _facet_tags

    msh = _column(4, 1.0, 0.1, 0)
    ft = _facet_tags(msh, {1: lambda x: np.isclose(x[0], 0.0)})
    with pytest.raises(ValueError, match="compositional"):
        TwoPhaseFV(
            msh,
            [FVRegion((1e-13, 1e-13), 0.2, BrooksCorey(1e4, 2.0))],
            PhaseFluid(Constant(1000.0), Constant(1e-3)),
            PhaseFluid(Constant(100.0), Constant(2e-5)),
            facet_tags=ft,
            boundaries=[ComponentFluxBoundary(1, "c", 1.0)],
        )


def test_factorization_reuse_matches_full_newton() -> None:
    """modified Newton (reused factorisation) converges to the same state as full Newton
    and factorises less often."""
    from geosimux.coupling.flow_models.compositional_fv import Dissolution
    from geosimux.verification import compositional_benchmarks as cb
    from geosimux.verification.multiphase_benchmarks import _small_case

    out, n_fac = [], []
    for reuse in (False, True):
        dis = Dissolution(cb.henry(3e-9), cb.linear_y(1e-3, 2e-11), diffusivity=1e-9, x_ref=0.03)
        fv = _small_case(3, dissolution=dis, flux_scheme="tpfa")
        fv.newton.reuse_factorization = reuse
        fv.set_initial(lambda x: 1e7 - 9.81e3 * (x[1] - 0.5), 0.1)
        for _ in range(3):
            assert fv.step(2e4).converged
        out.append(fv.cell_values())
        n_fac.append(getattr(fv, "n_factorizations", 0))
    a, b = out
    assert np.abs(a["p_l"] - b["p_l"]).max() <= 1e-9 * np.abs(a["p_l"]).max()
    assert np.abs(a["s_g"] - b["s_g"]).max() <= 1e-9
    assert np.abs(a["x_l"] - b["x_l"]).max() <= 1e-9 * max(np.abs(a["x_l"]).max(), 1e-30)
    assert 0 < n_fac[1] < n_fac[0]
