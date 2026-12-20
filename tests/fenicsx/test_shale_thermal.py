"""H-1 … H-4: non-isothermal shale flow, Joule–Thomson cooling."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

pytestmark = pytest.mark.fenicsx

dolfinx = pytest.importorskip("dolfinx")


def _strip(n: int, length: float, axis: int = 0):  # type: ignore[no-untyped-def]
    from geosimux.verification.multiphase_benchmarks import _column, _facet_tags

    msh = _column(n, length, 0.01 * length, axis)

    def lo(x: Any) -> Any:
        return np.isclose(x[axis], 0.0)

    def hi(x: Any) -> Any:
        return np.isclose(x[axis], length)

    return msh, _facet_tags(msh, {1: lo, 2: hi})


def _gas() -> Any:
    from geosimux.fluids.gas_mixture import BinaryGas
    from geosimux.fluids.gas_tables import TABLE_ROOT, GasPairTables

    if not (TABLE_ROOT / "CH4-CO2" / "check.json").exists():
        pytest.skip("CH4-CO2 tables not generated")
    return BinaryGas({"CH4": 1.0}, {"CO2": 1.0}, tables=GasPairTables("CH4-CO2"))


def _t_of_h(gas: Any, h: float, p: float, w: float, t0: float) -> float:
    t = t0
    for _ in range(50):
        v = gas.evaluate("enthalpy", p, t, w)
        step = (float(v.value[0]) - h) / float(v.dt[0])
        t -= step
        if abs(step) < 1e-12:
            break
    return t


@pytest.mark.parametrize("w", [0.0, 0.8])
def test_h1_isenthalpic_throttling(w: float) -> None:
    from geosimux.coupling.flow_models.shale_fv import (
        ShaleFV,
        ShaleNewton,
        ShaleRegion,
        ShaleStateBoundary,
        ShaleThermal,
    )

    gas = _gas()
    p1, t1, p2 = 40e6, 380.0, 15e6
    msh, ft = _strip(40, 1.0)
    sh = ShaleFV(
        msh,
        [ShaleRegion((1e-15, 1e-15), 0.1, conductivity=0.0)],
        gas,
        facet_tags=ft,
        boundaries=[
            ShaleStateBoundary(1, p1, w, temperature=t1),
            ShaleStateBoundary(2, p2, w, temperature=t1),
        ],
        temperature=t1,
        thermal=ShaleThermal(),
        newton=ShaleNewton(tol=1e-12),
    )
    x = sh.xc[:, 0]
    sh.set_initial(p1 + (p2 - p1) * x, w, temperature=t1)
    sh.run(5e5, 2e4)
    h_in = float(gas.evaluate("enthalpy", p1, t1, w).value[0])
    t_iso = np.array([_t_of_h(gas, h_in, float(p), w, t1) for p in sh.p])
    print(
        f"MEAS H-1 w={w} max_dT_iso={np.max(np.abs(sh.T - t_iso)):.3e} cooling={t1 - sh.T[-1]:.4f}K"
    )
    assert np.max(np.abs(sh.T - t_iso)) <= 1e-6, np.max(np.abs(sh.T - t_iso))
    # outlet cooling against the integral of μ_JT along the isenthalp (RK4 in p)
    p_end = float(sh.p[-1])
    ps = np.linspace(p1, p_end, 4001)
    t = t1
    for i in range(ps.size - 1):
        hstep = ps[i + 1] - ps[i]

        def mu(pp: float, tt: float) -> float:
            return float(gas.joule_thomson(pp, tt, w)[0])

        k1 = mu(ps[i], t)
        k2 = mu(ps[i] + hstep / 2, t + hstep / 2 * k1)
        k3 = mu(ps[i] + hstep / 2, t + hstep / 2 * k2)
        k4 = mu(ps[i + 1], t + hstep * k3)
        t += hstep / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    print(f"MEAS H-1 w={w} outlet_vs_rk4={abs(sh.T[-1] - t):.3e}")
    assert abs(sh.T[-1] - t) <= 1e-3, (sh.T[-1], t)


def test_h2_thermal_front() -> None:
    from geosimux.coupling.flow_models.shale_fv import (
        ComponentRate,
        ShaleFV,
        ShaleNewton,
        ShaleRegion,
        ShaleStateBoundary,
        ShaleThermal,
    )

    gas = _gas()
    p0, t0, t_inj = 30e6, 380.0, 340.0
    length, n, phi, k = 1.0, 200, 0.1, 1e-12
    rho_s, c_s, s_wi = 2600.0, 900.0, 0.2
    th = ShaleThermal()
    msh, ft = _strip(n, length)
    rate = 0.02  # kg/(m² s)
    sh = ShaleFV(
        msh,
        [
            ShaleRegion(
                (k, k),
                phi,
                s_wi=s_wi,
                solid_density=rho_s,
                solid_heat_capacity=c_s,
                conductivity=0.0,
            )
        ],
        gas,
        facet_tags=ft,
        boundaries=[
            ComponentRate(1, "R", rate, temperature=t_inj, pressure=p0),
            ShaleStateBoundary(2, p0, 0.0, temperature=t0),
        ],
        temperature=t0,
        thermal=th,
        newton=ShaleNewton(tol=1e-11),
    )
    sh.set_initial(p0, 0.0, temperature=t0)
    tm = 0.5 * (t0 + t_inj)
    g = gas.evaluate("enthalpy", p0, tm, 0.0)
    cpg = float(g.dt[0])
    rho_g = float(gas.evaluate("density", p0, tm, 0.0).value[0])
    rc = (1 - phi) * rho_s * c_s + phi * (
        s_wi * th.water_density * th.water_heat_capacity + (1 - s_wi) * rho_g * cpg
    )
    v_t = rate * cpg / rc
    t_end = 0.5 * length / v_t
    dt = t_end / 200
    sh.run(t_end, dt)
    x = sh.xc[:, 0]
    i = int(np.argmax(tm < sh.T))
    x_num = float(np.interp(tm, [sh.T[i - 1], sh.T[i]], [x[i - 1], x[i]]))
    dx = length / n
    d_num = 0.5 * v_t * dx + 0.5 * v_t**2 * dt
    tol = 2 * dx + 2 * np.sqrt(d_num * t_end)
    print(f"MEAS H-2 x_num={x_num:.4f} x_an={v_t * t_end:.4f} tol={tol:.4f}")
    assert abs(x_num - v_t * t_end) <= tol, (x_num, v_t * t_end, tol)


def _taylor(sh: Any, dt: float, scales: list[float]) -> list[float]:
    x0 = sh._unknowns().copy()
    r0, jac, _ = sh.assemble(dt)
    rng = np.random.default_rng(11)
    d = rng.standard_normal(x0.size) * np.tile(scales, sh.n_c)
    out = []
    for eps in (2.5e-2, 1.25e-2, 6.25e-3):  # post hoc: 1e-1 crosses an upwind switch
        sh._set_unknowns(x0 + eps * d)
        r1, _, _ = sh.assemble(dt)
        out.append(float(np.linalg.norm(r1 - r0 - eps * (jac @ d))))
    sh._set_unknowns(x0)
    return [float(np.log2(out[i] / out[i + 1])) for i in range(len(out) - 1)]


def _model(case: str, gravity: Any = (0.0, -9.81)) -> Any:
    from geosimux.coupling.flow_models.shale_fv import (
        ComponentRate,
        ShaleFV,
        ShaleNewton,
        ShaleRegion,
        ShaleStateBoundary,
        ShaleThermal,
    )
    from geosimux.fluids.oil import OilModel
    from geosimux.multiphase import BrooksCorey

    gas = _gas()
    msh, ft = _strip(12, 2.0, axis=1)
    oil = OilModel.from_data(45.0, 0.8) if case == "oil" else None
    law = BrooksCorey(5e4, 2.0, s_lr=0.1, s_gr=0.05) if oil else None
    sh = ShaleFV(
        msh,
        [ShaleRegion((1e-15, 1e-15), 0.1, s_wi=0.2, law=law, conductivity=2.0)],
        gas,
        oil,
        facet_tags=ft,
        boundaries=[
            ShaleStateBoundary(2, 20e6, 0.3, s_g=0.4 if oil else 0.0, temperature=370.0),
            ComponentRate(1, "I", 1e-4, temperature=320.0, pressure=25e6),
        ],
        gravity=gravity,
        temperature=380.0,
        rs=50.0,
        thermal=ShaleThermal(),
        newton=ShaleNewton(tol=1e-12),
    )
    y = sh.xc[:, 1]
    sh.set_initial(
        25e6 + 1e5 * y, 0.2 + 0.2 * y / 2.0, s_g=0.15 + 0.1 * y / 2.0, temperature=360.0 + 5.0 * y
    )
    return sh


@pytest.mark.parametrize("case", ["gas", "oil"])
def test_h4_taylor(case: str) -> None:
    sh = _model(case)
    sh._set_unknowns(sh._unknowns() * (1.0 + 1e-3 * np.sin(np.arange(sh._unknowns().size))))
    scales = [1e5] + ([1e-3, 1e-3] if case == "oil" else [1e-3]) + [1.0]
    orders = _taylor(sh, 1e3, scales)
    print(f"MEAS H-4 case={case} orders={orders}")
    assert min(orders) >= 1.9, orders


@pytest.mark.parametrize("case", ["gas", "oil"])
def test_h3_energy_and_mass_balance(case: str) -> None:
    sh = _model(case)
    total = sh.totals()
    worst = dict.fromkeys(sh.eqs, 0.0)
    for _ in range(15):
        before = sh.totals()
        out0, in0 = dict(sh.boundary_out), dict(sh.rate_in)
        assert sh.step(5e3).converged
        after = sh.totals()
        for e in sh.eqs:
            change = after[e] - before[e]
            budget = (sh.rate_in[e] - in0[e]) - (sh.boundary_out[e] - out0[e])
            ref = abs(total[e]) if e == "E" else sum(abs(total[c]) for c in sh.comps)
            worst[e] = max(worst[e], abs(change - budget) / ref)
    print(f"MEAS H-3 case={case} balances={worst}")
    assert max(worst.values()) <= 1e-10, worst
