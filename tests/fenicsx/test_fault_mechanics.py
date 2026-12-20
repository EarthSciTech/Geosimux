"""Stage H: fault mechanics coupled to two-phase fault flow."""

from __future__ import annotations

import numpy as np
import pytest

pytestmark = pytest.mark.fenicsx

dolfinx = pytest.importorskip("dolfinx")


def test_dilatant_slip_matches_ode() -> None:
    from geosimux.verification.fault_mech_benchmarks import mp_h2

    r = mp_h2((10, 20))
    assert r["orders_slip"][0] >= 0.9 and r["orders_dp"][0] >= 0.9, r
    assert r["err_slip"][-1] < 0.02


def test_reactivation_onset_and_slip() -> None:
    from geosimux.verification.fault_mech_benchmarks import h3_exact, run_h3

    r = run_h3(24)
    t_star, lam = h3_exact(np.array([2.0 * 86400.0]))
    assert abs(r["onset"] - t_star) / t_star < 0.06
    assert abs(r["slip_end"] - lam[0]) / lam[0] < 0.08


def test_taylor_with_fault_mechanics() -> None:
    from geosimux.verification.fault_mech_benchmarks import mp_h4

    r = mp_h4()
    assert r["passed"], r["orders"]
    assert r["n_stick"] > 0 and r["n_slip"] > 0
    assert not r["round_off_blocks"]


def test_rejected_step_restores_interface() -> None:
    from geosimux.verification.fault_mech_benchmarks import mp_h5

    assert mp_h5()["passed"]


def test_conservation_with_opening_fault() -> None:
    from geosimux.verification.fault_mech_benchmarks import mp_h6

    r = mp_h6(t_end=500.0)
    assert r["passed"], r


def test_initial_state_is_equilibrium() -> None:
    """Below the friction bound and without loads, nothing moves (Δt = 0 at J = 0)."""
    from geosimux.verification.fault_mech_benchmarks import _fault_state, column_model

    fv, _ = column_model(tau0=3e6, tanpsi=0.0)
    r = fv.step(1e4)
    assert r.converged
    s = _fault_state(fv)
    assert abs(s["slip"]) < 1e-14 and abs(s["dp"]) < 1e-6
    assert float(np.max(np.abs(fv.u.x.array))) < 1e-14


def _mixed_biot_column(alpha_f: float, b: float, p_fault: float, p_matrix: float) -> object:
    """Column of ``column_model`` without shear load, interface coefficient alpha_f, matrix
    coefficient b, initial fault and matrix pressures set separately."""
    from geosimux.coupling.flow_models.compositional_fv import (
        DisplacementBC,
        FVRegion,
        Poromechanics,
        PoroRegion,
        TwoPhaseFV,
    )
    from geosimux.coupling.flow_models.fault_flow import Fault
    from geosimux.coupling.flow_models.fault_mechanics import FaultMechanics
    from geosimux.fractures.interface import InterfaceLaw
    from geosimux.multiphase.saturation import BrooksCorey
    from geosimux.verification.fault_mech_benchmarks import (
        _COL,
        _dissolution,
        _facet_tags,
        _fluids,
        _horizontal_fault_spec,
        _rect,
    )

    c = dict(_COL)
    msh = _rect([0.0, -1.0], [1.0, 1.0], [1, 2])
    ft = _facet_tags(msh, {1: lambda x: np.isclose(x[1], -1.0)})
    law = BrooksCorey(1e4, 2.0, 0.1, 0.0)
    liq, gas = _fluids(False)
    ilaw = InterfaceLaw(kn=c["kn"], kt=c["kt"], friction=c["mu"], biot=alpha_f)
    fault = Fault("fault", lambda x: np.isclose(x[1], 0.0), c["a0"], law, porosity=1.0,
                  hydraulics="cubic",
                  mechanics=FaultMechanics(_horizontal_fault_spec(), ilaw, a_res=c["a_res"]))
    sig = -c["sigma_n0"] * np.eye(3)
    poro = Poromechanics([PoroRegion(2e10, 1e10, b, 1e11)],
                         [DisplacementBC(1, i) for i in range(2)], initial_effective_stress=sig)
    fv = TwoPhaseFV(msh, [FVRegion((1e-30, 1e-30), 0.1, law)], liq, gas, facet_tags=ft,
                    dissolution=_dissolution(1e-3), mechanics=poro, faults=[fault])
    fv.set_initial(lambda x: np.where(np.isclose(x[1], 0.0), p_fault, p_matrix), 0.0, 0.0)
    return fv, c


def test_interface_biot_different_from_matrix() -> None:
    """alpha_f != b (salt: b = 0, alpha_f = 1). The reference traction carries the
    shift (alpha_f pi_f0 - b pi_m0) N; the initial state is still in equilibrium."""
    p_f, p_m = 1.0e6, 1.0e7
    fv, c = _mixed_biot_column(1.0, 0.0, p_f, p_m)
    mf = fv.fmech.faults[0]
    t0 = mf.states["t0"].x.array.reshape(-1, 2)
    nodes = np.flatnonzero(mf.mask_s)
    sn = t0[nodes] @ np.array([0.0, 1.0])  # normal (0, 1) of the horizontal fault
    assert np.allclose(sn, -c["sigma_n0"] + 1.0 * p_f, rtol=0.0, atol=1e-6)
    r = fv.step(1e4)
    assert r.converged
    assert float(np.max(np.abs(fv.u.x.array))) < 1e-12
    assert float(np.max(np.abs(mf.uJ.x.array))) < 1e-12


def test_interface_biot_equal_unchanged() -> None:
    """alpha_f = b: the reference traction is sigma'_0 N exactly, as."""
    fv, c = _mixed_biot_column(1.0, 1.0, 1.0e7, 1.0e7)
    mf = fv.fmech.faults[0]
    t0 = mf.states["t0"].x.array.reshape(-1, 2)
    nodes = np.flatnonzero(mf.mask_s)
    assert np.array_equal(t0[nodes, 1], np.full(nodes.size, -c["sigma_n0"]))
    assert np.array_equal(t0[nodes, 0], np.zeros(nodes.size))


def _creep_column(bridge_strain: str) -> object:
    """Column of ``_mixed_biot_column`` with a Munson-Dawson salt model (Calibration 3B, Hosford
    16), a deviatoric initial stress and a jump that varies along the fault."""
    from geosimux.coupling.flow_models.compositional_fv import (
        DisplacementBC,
        FVRegion,
        Poromechanics,
        PoroRegion,
        TwoPhaseFV,
    )
    from geosimux.constitutive import salt_md_sets as smd
    from geosimux.constitutive.equivalent_stress import Hosford
    from geosimux.constitutive.munson_dawson import MunsonDawson
    from geosimux.constitutive.parameters import ThermoElasticParameters
    from geosimux.coupling.flow_models.fault_flow import Fault
    from geosimux.coupling.flow_models.fault_mechanics import FaultMechanics
    from geosimux.fractures.interface import InterfaceLaw
    from geosimux.multiphase.saturation import BrooksCorey
    from geosimux.verification.fault_mech_benchmarks import (
        _COL,
        _dissolution,
        _facet_tags,
        _fluids,
        _horizontal_fault_spec,
        _rect,
    )

    c = dict(_COL)
    msh = _rect([0.0, -1.0], [1.0, 1.0], [2, 2])
    ft = _facet_tags(msh, {1: lambda x: np.isclose(x[1], -1.0)})
    law = BrooksCorey(1e4, 2.0, 0.1, 0.0)
    liq, gas = _fluids(False)
    ilaw = InterfaceLaw(kn=c["kn"], kt=c["kt"], friction=c["mu"], biot=1.0)
    fault = Fault("fault", lambda x: np.isclose(x[1], 0.0), c["a0"], law, porosity=1.0,
                  hydraulics="cubic",
                  mechanics=FaultMechanics(_horizontal_fault_spec(), ilaw, a_res=c["a_res"]))
    el = ThermoElasticParameters(smd.BULK_MODULUS, smd.SHEAR_MODULUS, 3.0 * 4e-5, 333.15)
    model = MunsonDawson(el, smd.SETS["cal_3b"], Hosford(16.0))
    sig = -np.diag([14e6, c["sigma_n0"], 12e6])
    poro = Poromechanics([PoroRegion(smd.BULK_MODULUS, smd.SHEAR_MODULUS, 0.0, 1e18, model=model,
                                     alpha_in=0.0)],
                         [DisplacementBC(1, i) for i in range(2)], initial_effective_stress=sig,
                         bridge_strain=bridge_strain)  # fmt: skip
    fv = TwoPhaseFV(msh, [FVRegion((1e-30, 1e-30), 0.1, law)], liq, gas, facet_tags=ft,
                    dissolution=_dissolution(1e-3), mechanics=poro, faults=[fault],
                    temperature=333.15)
    fv.set_initial(lambda x: np.full(x.shape[1], c["p0"]), 0.0, 0.0)
    mf = fv.fmech.faults[0]
    mf.uJ.interpolate(lambda x: np.vstack([2e-6 * (0.5 + x[0]), 3e-6 * (1.0 + x[0] ** 2)]))
    for bc in fv._bcs_J[0]:
        bc.set(mf.uJ.x.array)
    mf.uJ.x.scatter_forward()
    fv.u.interpolate(lambda x: np.vstack([1e-5 * x[0] * (1.0 + x[1]), -2e-5 * (1.0 + x[1])]))
    fv.u.x.scatter_forward()
    fv.dt.value = 3600.0
    fv.update_properties()
    return fv


def _bridge_strain_gap(fv: object) -> tuple[float, float]:
    """max |ε_q − ε(u_tot)| and max |ε(H u_J)| over the integration points (Mandel)."""
    from dolfinx import fem

    br = fv.bridge
    nm = br.n_mandel
    e_tot = fem.Expression(fv.kin.strain_mandel(fv.u_tot), br.points)
    e_cont = fem.Expression(fv.kin.strain_mandel(fv.u), br.points)
    gap = enr = 0.0
    for rd in br.regions:
        eq = br._get("eps", rd.blocks)
        et = br._eval(e_tot, rd.cells, nm)
        ec = br._eval(e_cont, rd.cells, nm)
        gap = max(gap, float(np.max(np.abs(eq - et))))
        enr = max(enr, float(np.max(np.abs(et - ec))))
    return gap, enr


def test_constitutive_update_sees_the_total_strain() -> None:
    """with a mechanical fault the constitutive update uses ε(u_c + H u_J);
    the legacy option reproduces the previous ε(u_c)."""
    gap, enr = _bridge_strain_gap(_creep_column("total"))
    assert enr > 1e-7  # the enrichment strain is not negligible in this test
    assert gap <= 1e-12 * enr
    gap_c, enr_c = _bridge_strain_gap(_creep_column("continuous"))
    assert abs(gap_c - enr_c) <= 1e-12 * enr_c


def test_jump_rows_consistent_with_creep_model() -> None:
    """per-row Taylor ratios of the jump rows in the displacement and jump columns with a
    Munson-Dawson model (the block norm of MP-H4 hides single-row errors)."""
    fv = _creep_column("total")
    rng = np.random.default_rng(5)
    names = [f.name for f in fv.unknowns]
    sizes = [f.function_space.dofmap.index_map.size_local * f.function_space.dofmap.bs
             for f in fv.unknowns]  # fmt: skip
    offs = np.concatenate([[0], np.cumsum(sizes)]).astype(int)
    base = [f.x.array.copy() for f in fv.unknowns]

    def residual(delta: list[np.ndarray]) -> np.ndarray:
        for f, b0, d in zip(fv.unknowns, base, delta, strict=True):
            f.x.array[:] = b0
            f.x.array[: d.size] += d
            f.x.scatter_forward()
        fv.update_properties(clamp=False)
        b = fv.assemble_residual()
        r = b.getArray(readonly=True).copy()
        b.destroy()
        return r

    zero = [np.zeros(m) for m in sizes]
    r0 = residual(zero)
    A = fv.assemble_jacobian(with_bcs=False)
    i_j = [i for i, n in enumerate(names) if n.startswith("u_J")][0]
    i_u = names.index("u")
    worst = 0.0
    for j in (i_u, i_j):
        d = rng.uniform(-1.0, 1.0, sizes[j]) * 1e-8
        dirs = [d if k == j else np.zeros(m) for k, m in enumerate(sizes)]
        v = A.createVecRight()
        v.setArray(np.concatenate(dirs))
        jv = A.createVecLeft()
        A.mult(v, jv)
        e = 1e-3
        dr = (residual([e * x for x in dirs]) - residual([-e * x for x in dirs])) / 2.0
        sl = slice(offs[i_j], offs[i_j + 1])
        a, b_ = e * jv.getArray(readonly=True)[sl], dr[sl]
        big = np.abs(b_) > 1e-6 * np.max(np.abs(b_))
        worst = max(worst, float(np.max(np.abs(a[big] / b_[big] - 1.0))))
    residual(zero)
    assert worst <= 1e-4, worst


def test_numerical_failure_in_model_rejects_step() -> None:
    """a numerical failure inside a constitutive model's local solve (here LinAlgError, as
    in the Hosford eigen-decomposition) rejects the Newton step instead of ending the
    run."""
    fv = _creep_column("total")
    model = fv.bridge.regions[0].region.model

    def broken(*args: object, **kwargs: object) -> object:
        raise np.linalg.LinAlgError("Eigenvalues did not converge")

    model.update = broken  # type: ignore[method-assign]
    r = fv.solve(10.0)
    assert not r.converged
    assert "constitutive update failed" in r.reason and "LinAlgError" in r.reason
