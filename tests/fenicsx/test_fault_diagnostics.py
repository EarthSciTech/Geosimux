"""Fault diagnostics and MPFA with faults: quick checks."""

from __future__ import annotations

import numpy as np
import pytest

pytestmark = pytest.mark.fenicsx

dolfinx = pytest.importorskip("dolfinx")


def test_traction_diagnostic_matches_equilibrium_and_viscous_return() -> None:
    from geosimux.verification.fault_diagnostic_benchmarks import mp_t1

    r = mp_t1(n_steps=12)
    assert r["passed"], r
    assert r["err_sigma_n"] < 1e-10 and r["err_tau"] < 1e-10


def test_fault_budget_closes_on_whole_fault_and_segment() -> None:
    from geosimux.verification import fault_mech_benchmarks as fm

    fv = fm.box_model(n=4, viscosity=2e13, thermoelastic_heat=False)
    fm._box_initial(fv)
    fv.record_fault_budget = True
    seg = fv.faults.centre[:, 0] < 1.0
    worst = 0.0
    for _ in range(6):
        assert fv.step(20.0).converged
        for sel in (None, seg):
            b = fv.fault_budget(sel)
            worst = max(worst, *(abs(b["defect"][k]) / b["scale"][k] for k in b["dM"]))
    assert worst < 1e-10


def test_mpfa_with_faults_reduces_to_tpfa_on_orthogonal_mesh() -> None:
    from geosimux.verification import fault_mech_benchmarks as fm

    a = fm.box_model(n=4, viscosity=2e13, flux_scheme="tpfa")
    b = fm.box_model(n=4, viscosity=2e13, flux_scheme="mpfa")
    for ph in a._mpfa:
        ta, tb = a._mpfa[ph]["op"].T, b._mpfa[ph]["op"].T
        assert abs(ta - tb).max() <= 1e-12 * abs(ta).max()
    tc, td = a._cond["op"].T, b._cond["op"].T
    assert abs(tc - td).max() <= 1e-12 * abs(tc).max()


def test_mpfa_dipping_fault_is_linear_exact() -> None:
    from geosimux.verification.mpfa_fault_checks import mpf_2

    r = mpf_2(n=4)
    assert r["mpfa"]["err_flux"] < 1e-12 and r["mpfa"]["err_solution"] < 1e-10
    assert r["tpfa"]["err_flux"] > 1e-4  # the TPFA control is inconsistent on this mesh
    assert np.isfinite(r["tpfa"]["err_solution"])
