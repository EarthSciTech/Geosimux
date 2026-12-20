"""Stage G: two-phase flow in faults with fault-surface unknowns."""

from __future__ import annotations

import numpy as np
import pytest

pytestmark = pytest.mark.fenicsx

dolfinx = pytest.importorskip("dolfinx")


def test_sealing_fault_series_resistance() -> None:
    from geosimux.verification.fault_benchmarks import mp_g2

    r = mp_g2()
    assert r["passed"], r


def test_leaky_conduit_second_order() -> None:
    from geosimux.verification.fault_benchmarks import mp_g3

    r = mp_g3((40, 80))
    assert r["orders"][-1] >= 1.9, r


def test_extruded_conduit_equals_2d() -> None:
    from geosimux.verification.fault_benchmarks import mp_g7

    assert mp_g7(10)["passed"]


def test_taylor_with_crossing_faults() -> None:
    from geosimux.verification.fault_benchmarks import mp_g6

    r = mp_g6()
    assert r["passed"], r["orders"]
    assert not r["round_off_blocks"]


def test_capillary_barrier_holds_gas() -> None:
    from geosimux.verification.fault_benchmarks import _g4_hc, run_g4

    r = run_g4(0.75 * _g4_hc(), t_end=1e5)
    assert r["max_sg_fault"] <= 1e-6 and r["max_sg_above"] <= 1e-6, r
    assert r["sg_below_top_cell"] > 0.5


def _box_case(**kw):  # type: ignore[no-untyped-def]
    from geosimux.coupling.flow_models.compositional_fv import FVRegion, TwoPhaseFV
    from geosimux.coupling.flow_models.fault_flow import Fault
    from geosimux.multiphase.saturation import BrooksCorey
    from geosimux.verification.fault_benchmarks import _dissolution, _fluids, _rect

    msh = _rect([0.0, 0.0], [1.0, 1.0], [4, 4])
    law = BrooksCorey(1e4, 2.0, 0.1, 0.0)
    liq, gas = _fluids(True)
    faults = kw.pop(
        "faults", [Fault("f", lambda x: np.isclose(x[0], 0.5), 1e-3, law, permeability_t=1e-12)]
    )
    args = {"dissolution": _dissolution(1e-3)} | kw
    return TwoPhaseFV(msh, [FVRegion((1e-13, 1e-13), 0.2, law)], liq, gas, faults=faults, **args)


def test_faults_need_compositional_mode() -> None:
    with pytest.raises(ValueError, match="compositional"):
        _box_case(dissolution=None)
    # MPFA with faults is available (before: TPFA only)
    fv = _box_case(flux_scheme="mpfa")
    assert fv.faults is not None and fv._mpfa["l"]["fault"]["recipe"].get("mpfa") is not None


def test_fault_on_boundary_and_overlap_rejected() -> None:
    from geosimux.coupling.flow_models.fault_flow import Fault
    from geosimux.multiphase.saturation import BrooksCorey

    law = BrooksCorey(1e4, 2.0, 0.1, 0.0)
    with pytest.raises(ValueError, match="boundary facets"):
        _box_case(faults=[Fault("b", lambda x: np.isclose(x[0], 0.0), 1e-3, law,
                                permeability_t=1e-12)])  # fmt: skip
    f1 = Fault("a", lambda x: np.isclose(x[0], 0.5), 1e-3, law, permeability_t=1e-12)
    f2 = Fault("b", lambda x: np.isclose(x[0], 0.5) & (x[1] < 0.6), 1e-3, law,
               permeability_t=1e-12)  # fmt: skip
    with pytest.raises(ValueError, match="overlap"):
        _box_case(faults=[f1, f2])


def test_fault_masses_counted() -> None:
    fv = _box_case()
    fv.set_initial(1e7, 0.0, 0.0)
    m = fv.masses()
    fm = fv.faults.masses()
    # fault brine mass = ρ_l φ_f a L (per unit depth): 1000 · 1 · 1e-3 · 1
    assert abs(fm["b"] - 1.0) < 1e-12
    assert m["b"] > fm["b"]
