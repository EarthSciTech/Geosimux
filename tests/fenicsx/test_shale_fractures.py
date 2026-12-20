"""F-3 … F-5: propped fractures in the shale flow model.

Pack and rock parameters are illustrative test values, not calibrated data.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pytest

pytestmark = pytest.mark.fenicsx

dolfinx = pytest.importorskip("dolfinx")

R_GAS = 8.314462618
DAY = 86400.0


def _rect(lx: float, ly: float, nx: int, ny: int):  # type: ignore[no-untyped-def]
    from dolfinx import mesh as dmesh
    from mpi4py import MPI

    from geosimux.verification.multiphase_benchmarks import _facet_tags

    msh = dmesh.create_rectangle(
        MPI.COMM_SELF, [[0.0, 0.0], [lx, ly]], [nx, ny], dmesh.CellType.quadrilateral
    )
    ft = _facet_tags(msh, {3: lambda x: np.isclose(x[0], 0.0), 4: lambda x: np.isclose(x[0], lx)})
    return msh, ft


class _Const:
    def __init__(self, rho: float, mu: float) -> None:
        self.v = {"density": rho, "viscosity": mu}

    def evaluate(self, name: str, p: Any, t: Any, w: Any) -> Any:
        from geosimux.fluids.gas_mixture import GasPropertyValues

        p = np.atleast_1d(np.asarray(p, dtype=float))
        z = np.zeros_like(p)
        return GasPropertyValues(np.full_like(p, self.v[name]), z, z, z)


class _Ideal:
    """Ideal gas, one molar mass, constant viscosity, simple enthalpy."""

    def __init__(self, molar_mass: float = 16.043e-3, mu: float = 2e-5) -> None:
        self.m_r = self.m_i = molar_mass
        self.mu = mu

    def evaluate(self, name: str, p: Any, t: Any, w: Any) -> Any:
        from geosimux.fluids.gas_mixture import GasPropertyValues

        p, t, w = np.broadcast_arrays(*(np.atleast_1d(np.asarray(v, float)) for v in (p, t, w)))
        z = np.zeros_like(p)
        if name == "density":
            c = self.m_r / (R_GAS * t)
            return GasPropertyValues(c * p, c, -c * p / t, z)
        if name == "viscosity":
            return GasPropertyValues(np.full_like(p, self.mu), z, z, z)
        if name == "enthalpy":
            return GasPropertyValues(2200.0 * (t - 300.0), z, np.full_like(p, 2200.0), z)
        raise KeyError(name)


def _ch4_co2() -> Any:
    from geosimux.fluids.gas_mixture import BinaryGas
    from geosimux.fluids.gas_tables import TABLE_ROOT, GasPairTables

    if not (TABLE_ROOT / "CH4-CO2" / "check.json").exists():
        pytest.skip("CH4-CO2 tables not generated")
    return BinaryGas({"CH4": 1.0}, {"CO2": 1.0}, tables=GasPairTables("CH4-CO2"))


def _pack(stiff: bool = False, beta_k: float = 1.0, history: bool = False) -> Any:
    from geosimux.fractures.proppant import ContactCreep, ProppantPack

    # stiff: Hertz approaches ∝ E^{-2/3} below 1e-15 of the aperture (constant C to round-off)
    e = 1e30 if stiff else None
    creep = (
        ContactCreep(1e-9, 3.0, 100e6, h_r=2e9, r_sat=400e6, tau_r=30 * DAY, c_l=1.0)
        if history
        else None
    )
    return ProppantPack(
        d=3e-4,
        layers=3.0,
        phi0=0.35,
        e_p=e or 70e9,
        nu_p=0.2,
        e_r=e or 20e9,
        nu_r=0.25,
        hardness=0.5e9 if history else None,
        beta_k=beta_k,
        creep=creep,
    )


def _steady_fracture(pack: Any, s_n: float, p_in: float, p_out: float) -> tuple[Any, float]:
    from geosimux.coupling.flow_models.shale_fv import (
        ShaleFracture,
        ShaleFV,
        ShaleNewton,
        ShaleRegion,
    )
    from geosimux.coupling.flow_models.shale_wells import Well, WellPeriod

    length = 10.0
    msh, ft = _rect(1.0, length, 4, 40)
    frac = ShaleFracture(3, pack, s_n, ShaleRegion((1.0, 1.0), 0.3), half=False)
    wells = [
        Well(
            "I",
            [WellPeriod(1e30, "injector", "bhp", p_in, w_inj=0.0)],
            fracture_tag=3,
            point=(0.0, 0.0),
        ),
        Well(
            "P", [WellPeriod(1e30, "producer", "bhp", p_out)], fracture_tag=3, point=(0.0, length)
        ),
    ]
    sh = ShaleFV(
        msh,
        [ShaleRegion((1e-30, 1e-30), 0.05)],
        _Const(1000.0, 1e-3),
        facet_tags=ft,
        wells=wells,
        fractures=[frac],
        newton=ShaleNewton(tol=1e-12),
    )
    sh.set_initial(p_out)
    for _ in range(3):  # incompressible: each step is steady (stiff or not, after compaction)
        assert sh.step(1e3).converged
    return sh, length


def test_f3a_isolated_fracture_constant_conductivity() -> None:
    from geosimux.fractures.proppant import pack_response

    pack = _pack(stiff=True)
    sh, length = _steady_fracture(pack, 50e6, 12e6, 10e6)
    c = float(pack_response(pack, 40e6)["cond"])
    q_an = 1000.0 * c * 2e6 / (1e-3 * length)
    q_in = sh.w_rates[0]["R"] + sh.w_rates[0]["I"]
    q_out = -(sh.w_rates[1]["R"] + sh.w_rates[1]["I"])
    err = max(abs(q_in - q_an), abs(q_out - q_an)) / q_an
    print(f"MEAS F-3a q_an={q_an:.6e} q_in={q_in:.6e} q_out={q_out:.6e} rel={err:.3e}")
    assert err <= 1e-10, err


def test_f3b_isolated_fracture_stress_dependent_conductivity() -> None:
    from scipy.integrate import quad

    from geosimux.fractures.proppant import pack_response

    pack = _pack()
    s_n = 40e6
    sh, length = _steady_fracture(pack, s_n, 30e6, 10e6)
    integral, _ = quad(lambda p: float(pack_response(pack, s_n - p)["cond"]), 10e6, 30e6)
    q_an = 1000.0 * integral / (1e-3 * length)
    q_in = sh.w_rates[0]["R"] + sh.w_rates[0]["I"]
    c_lo = float(pack_response(pack, 30e6)["cond"])
    c_hi = float(pack_response(pack, 10e6)["cond"])
    err = abs(q_in - q_an) / q_an
    print(
        f"MEAS F-3b q_an={q_an:.6e} q_num={q_in:.6e} rel={err:.3e} "
        f"C(10MPa)={c_hi:.3e} C(30MPa)={c_lo:.3e}"
    )
    assert err <= 5e-3, err


def test_f3c_high_conductivity_fracture_equals_facet_well() -> None:
    """Post hoc setup: incompressible fluid (steady in one step) and a sequence of
    conductivities; the deviation from the facet well scales as k_m L/C."""
    from geosimux.coupling.flow_models.shale_fv import (
        ShaleFracture,
        ShaleFV,
        ShaleNewton,
        ShaleRegion,
        ShaleStateBoundary,
    )
    from geosimux.coupling.flow_models.shale_wells import Well, WellPeriod
    from geosimux.fractures.proppant import pack_response

    length, k_m = 10.0, 1e-15

    def run(beta: float | None) -> Any:
        msh, ft = _rect(2.0, length, 8, 20)
        kw: dict[str, Any] = {}
        if beta is not None:
            pack = _pack(stiff=True, beta_k=beta)
            kw["fractures"] = [ShaleFracture(3, pack, 50e6, ShaleRegion((1.0, 1.0), 0.3))]
            kw["wells"] = [
                Well("P", [WellPeriod(1e30, "producer", "bhp", 10e6)], fracture_tag=3, point=(0, 0))
            ]
        else:
            kw["wells"] = [Well("P", [WellPeriod(1e30, "producer", "bhp", 10e6)], facet_tag=3)]
        sh = ShaleFV(
            msh,
            [ShaleRegion((k_m, k_m), 0.05)],
            _Const(1000.0, 1e-3),
            facet_tags=ft,
            boundaries=[ShaleStateBoundary(4, 20e6)],
            newton=ShaleNewton(tol=1e-12),
            **kw,
        )
        sh.set_initial(20e6)
        for _ in range(2):
            assert sh.step(1.0).converged
        return sh.p[: sh.n_m].copy()

    ref = run(None)
    ratios, errs = [], []
    for beta in (3e5, 3e6, 3e7):
        c = float(pack_response(_pack(stiff=True, beta_k=beta), 30e6)["cond"])
        ratios.append(c / (k_m * length))
        errs.append(float(np.max(np.abs(run(beta) - ref) / ref)))
    print(f"MEAS F-3c C/(k_m L)={ratios} max_rel_dp={errs}")
    assert ratios[-1] >= 1e6 and errs[-1] <= 1e-6, (ratios, errs)


def _cycle_model(case: str, gas: Any, thermal: bool, dt_hint: float = 0.0) -> Any:
    from geosimux.coupling.flow_models.shale_fv import (
        ShaleFracture,
        ShaleFV,
        ShaleNewton,
        ShaleRegion,
        ShaleThermal,
    )
    from geosimux.coupling.flow_models.shale_wells import Well, WellPeriod
    from geosimux.fluids.oil import OilModel
    from geosimux.multiphase import BrooksCorey

    oil = OilModel.from_data(45.0, 0.8) if case == "oil" else None
    law = BrooksCorey(5e4, 2.0, s_lr=0.1, s_gr=0.05) if oil else None
    flaw = BrooksCorey(1e3, 2.0, s_lr=0.0, s_gr=0.0) if oil else None
    msh, ft = _rect(2.0, 10.0, 6, 10)
    schedule = [
        WellPeriod(5 * DAY, "producer", "bhp", 10e6),
        WellPeriod(10 * DAY, "injector", "rate", 2e-5, limit=40e6, w_inj=1.0, temperature=320.0),
    ]
    sh = ShaleFV(
        msh,
        [ShaleRegion((1e-17, 1e-17), 0.06, s_wi=0.2, law=law, conductivity=2.0)],
        gas,
        oil,
        facet_tags=ft,
        temperature=360.0,
        rs=50.0,
        thermal=ShaleThermal() if thermal else None,
        wells=[Well("W", schedule, fracture_tag=3, point=(0.0, 0.0))],
        fractures=[
            ShaleFracture(
                3,
                _pack(history=True),
                45e6,
                ShaleRegion((1.0, 1.0), 0.3, law=flaw, conductivity=3.0),
            )
        ],
        newton=ShaleNewton(tol=1e-11),
    )
    sh.set_initial(30e6, 0.0, s_g=0.1, temperature=360.0)
    return sh


@pytest.mark.parametrize("case", ["gas", "oil"])
def test_f4_balance_and_taylor_with_fractures(case: str) -> None:
    sh = _cycle_model(case, _ch4_co2(), thermal=True)
    tot0 = sh.totals()
    worst = dict.fromkeys(sh.eqs, 0.0)
    n_steps = 0
    t = 0.0
    while t < 10 * DAY - 1.0:
        t = min(t + 0.5 * DAY, 10 * DAY)
        before = sh.totals()
        in0 = dict(sh.well_in[0])
        n0 = len(sh.wells[0].history)
        sh.run(t, 0.5 * DAY)
        n_steps += len(sh.wells[0].history) - n0
        after = sh.totals()
        for e in sh.eqs:
            budget = sh.well_in[0][e] - in0[e]
            ref = abs(tot0[e]) + abs(budget) if e == "E" else sum(abs(tot0[c]) for c in sh.comps)
            worst[e] = max(worst[e], abs(after[e] - before[e] - budget) / ref)
    a = sh.apertures()[0]
    st = sh.f_state[0]
    # Taylor test with the committed embedment of the run, at a smooth state strictly inside
    # the property ranges (post hoc: at the final state w = 0 and w = 1 exactly,
    # where the clipped-w properties have kinks)
    xx, yy = sh.xc[:, 0], sh.xc[:, 1]
    sh.p = 20e6 + 1e5 * yy + 5e4 * xx
    sh.T = 350.0 + 2.0 * yy
    if sh.oil_shale:
        sg = 0.15 + 0.01 * yy
        wv = 0.2 + 0.02 * yy
        sh.a, sh.b = sg * (1.0 - wv), sg * wv
        sh._derive()
    else:
        sh.w = 0.2 + 0.02 * yy
    sh.pw[:] = float(np.max(sh.p)) + 2e6
    x0 = sh._unknowns().copy()
    r0, jac, _ = sh.assemble(1e3)
    rng = np.random.default_rng(3)
    base = [1e4] + ([1e-4, 1e-4] if case == "oil" else [1e-4]) + [0.1]
    d = rng.standard_normal(x0.size) * np.concatenate([np.tile(base, sh.n_c), [1e4]])
    rem = []
    for eps in (2.5e-2, 1.25e-2, 6.25e-3):
        sh._set_unknowns(x0 + eps * d)
        r1, _, _ = sh.assemble(1e3)
        rem.append(float(np.linalg.norm(r1 - r0 - eps * (jac @ d))))
    sh._set_unknowns(x0)
    orders = [math.log2(rem[i] / rem[i + 1]) for i in range(2)]
    print(
        f"MEAS F-4 case={case} balances={worst} steps={n_steps} taylor={orders} "
        f"aperture_mm=[{1e3 * a.min():.5f}, {1e3 * a.max():.5f}] h_p_um={1e6 * st.h_p.max():.3f} "
        f"h_c_um={1e6 * st.h_c(sh.fractures[0].pack).max():.4f}"
    )
    assert max(worst.values()) <= 1e-10, worst
    assert min(orders) >= 1.9, orders


def test_f5_lagged_embedment_convergence() -> None:
    finals = []
    for k in range(4):
        sh = _cycle_model("gas", _Ideal(), thermal=False)
        dt = DAY / 2**k
        sh.run(10 * DAY, dt)
        finals.append(float(np.mean(sh.apertures()[0])))
    diffs = [abs(finals[i] - finals[i + 1]) for i in range(3)]
    orders = [math.log2(diffs[i] / diffs[i + 1]) for i in range(2)]
    print(f"MEAS F-5 mean_aperture_m={finals} diffs={diffs} orders={orders}")
    assert min(orders) >= 0.8, orders
