"""W-1 … W-5: wells and schedules in the shale flow model."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pytest

pytestmark = pytest.mark.fenicsx

dolfinx = pytest.importorskip("dolfinx")

R_GAS = 8.314462618
DAY = 86400.0


def _strip(n: int, length: float, axis: int = 0):  # type: ignore[no-untyped-def]
    from geosimux.verification.multiphase_benchmarks import _column, _facet_tags

    msh = _column(n, length, 0.01 * length, axis)

    def lo(x: Any) -> Any:
        return np.isclose(x[axis], 0.0)

    def hi(x: Any) -> Any:
        return np.isclose(x[axis], length)

    return msh, _facet_tags(msh, {1: lo, 2: hi})


class _Const:
    """Constant density/viscosity provider (incompressible limit), any w."""

    def __init__(self, rho: float, mu: float) -> None:
        self.v = {"density": rho, "viscosity": mu}

    def evaluate(self, name: str, p: Any, t: Any, w: Any) -> Any:
        from geosimux.fluids.gas_mixture import GasPropertyValues

        p = np.atleast_1d(np.asarray(p, dtype=float))
        z = np.zeros_like(p)
        return GasPropertyValues(np.full_like(p, self.v[name]), z, z, z)


class _Ideal:
    """Ideal gas, one molar mass for both groups, constant viscosity; fugacity = y p."""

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
        if name == "fugacity_R":
            return GasPropertyValues((1.0 - w) * p, 1.0 - w, z, -p)
        if name == "fugacity_I":
            return GasPropertyValues(w * p, w, z, p)
        raise KeyError(name)


def _ch4_co2() -> Any:
    from geosimux.fluids.gas_mixture import BinaryGas
    from geosimux.fluids.gas_tables import TABLE_ROOT, GasPairTables

    if not (TABLE_ROOT / "CH4-CO2" / "check.json").exists():
        pytest.skip("CH4-CO2 tables not generated")
    return BinaryGas({"CH4": 1.0}, {"CO2": 1.0}, tables=GasPairTables("CH4-CO2"))


# ------------------------------------------------------------------ W-1
@pytest.mark.parametrize("case", ["gas", "oil"])
def test_w1_bhp_facet_well_equals_pressure_boundary(case: str) -> None:
    from geosimux.coupling.flow_models.shale_fv import (
        ShaleFV,
        ShaleNewton,
        ShaleRegion,
        ShaleStateBoundary,
    )
    from geosimux.coupling.flow_models.shale_wells import Well, WellPeriod
    from geosimux.fluids.oil import OilModel
    from geosimux.multiphase import BrooksCorey

    gas = _ch4_co2()
    oil = OilModel.from_data(45.0, 0.8) if case == "oil" else None
    law = BrooksCorey(5e4, 2.0, s_lr=0.1, s_gr=0.05) if oil else None
    region = ShaleRegion((1e-15, 1e-15), 0.1, s_wi=0.2, law=law, capillarity=False)

    def model(with_well: bool) -> Any:
        msh, ft = _strip(20, 2.0)
        kw: dict[str, Any] = {}
        if with_well:
            kw["wells"] = [Well("P", [WellPeriod(1e9, "producer", "bhp", 10e6)], facet_tag=2)]
        else:
            kw["boundaries"] = [ShaleStateBoundary(2, 10e6, 0.0, s_g=0.3)]
        sh = ShaleFV(
            msh,
            [region],
            gas,
            oil,
            facet_tags=ft,
            temperature=360.0,
            rs=50.0,
            newton=ShaleNewton(tol=1e-12),
            **kw,
        )
        x = sh.xc[:, 0]
        sh.set_initial(20e6 - 1e6 * x, 0.3 + 0.1 * x, s_g=0.2 + 0.05 * x)
        return sh

    a, b = model(True), model(False)
    worst = 0.0
    for _ in range(10):
        assert a.step(2e4).converged and b.step(2e4).converged
        for v in a.vars:
            va, vb = getattr(a, v), getattr(b, v)
            worst = max(worst, float(np.max(np.abs(va - vb) / np.maximum(np.abs(vb), 1e-3))))
    prod = max(abs(-a.well_in[0][c] - b.boundary_out[c]) / abs(b.boundary_out[c]) for c in a.comps)
    print(f"MEAS W-1 case={case} max_rel_state={worst:.3e} produced_rel={prod:.3e}")
    assert worst <= 1e-10 and prod <= 1e-10, (worst, prod)


# ------------------------------------------------------------------ W-2
def test_w2_peaceman_index() -> None:
    from dolfinx import mesh as dmesh
    from mpi4py import MPI

    from geosimux.coupling.flow_models.shale_fv import (
        ShaleFV,
        ShaleNewton,
        ShaleRegion,
        ShaleStateBoundary,
    )
    from geosimux.coupling.flow_models.shale_wells import Well, WellPeriod
    from geosimux.verification.multiphase_benchmarks import _facet_tags

    n, h = 61, 1.0
    length = n * h
    msh = dmesh.create_rectangle(
        MPI.COMM_SELF, [[0.0, 0.0], [length, length]], [n, n], dmesh.CellType.quadrilateral
    )
    ft = _facet_tags(msh, {1: lambda x: np.full(x.shape[1], True)})
    rho, mu, k, q, r_w = 1000.0, 1e-3, 1e-14, 1e-4, 0.1
    probe = ShaleFV(msh, [ShaleRegion((k, k), 0.1)], _Const(rho, mu), facet_tags=ft)
    c = 0.5 * length
    centre = int(np.argmin(np.hypot(probe.xc[:, 0] - c, probe.xc[:, 1] - c)))
    well = Well("P", [WellPeriod(1e9, "producer", "rate", q)], cells=[centre], r_w=r_w)
    sh = ShaleFV(
        msh,
        [ShaleRegion((k, k), 0.1)],
        _Const(rho, mu),
        facet_tags=ft,
        boundaries=[ShaleStateBoundary(1, 10e6)],
        wells=[well],
        newton=ShaleNewton(tol=1e-12),
    )
    sh.set_initial(10e6)
    assert sh.step(1e6).converged
    pw = float(sh.pw[0])
    errs = []
    for m in (3, 4, 5):
        cell = int(np.argmin(np.hypot(sh.xc[:, 0] - (c + m * h), sh.xc[:, 1] - c)))
        num = sh.p[cell] - pw
        an = q * mu / (2.0 * math.pi * k * rho) * math.log(m * h / r_w)
        errs.append(abs(num - an) / an)
    print(f"MEAS W-2 rel_errors(r=3,4,5 dx)={errs}")
    assert max(errs) <= 0.02, errs


# ------------------------------------------------------------------ W-3
def test_w3_rate_injector_bhp_limit_switching() -> None:
    from geosimux.coupling.flow_models.shale_fv import (
        ShaleFV,
        ShaleNewton,
        ShaleRegion,
        ShaleStateBoundary,
    )
    from geosimux.coupling.flow_models.shale_wells import Well, WellPeriod

    msh, ft = _strip(20, 1.0)
    target, limit = 1e-4, 12e6
    well = Well("I", [WellPeriod(1e9, "injector", "rate", target, limit=limit)], facet_tag=1)

    def p_out(t: float) -> float:
        return 11e6 if t <= 10.0 else 5e6

    sh = ShaleFV(
        msh,
        [ShaleRegion((1e-15, 1e-15), 0.1)],
        _Const(100.0, 2e-5),
        facet_tags=ft,
        boundaries=[ShaleStateBoundary(2, p_out)],
        wells=[well],
        newton=ShaleNewton(tol=1e-12),
    )
    sh.set_initial(10e6)
    for _ in range(5):
        assert sh.step(2.0).converged
    q1 = sh.w_rates[0]["R"] + sh.w_rates[0]["I"]
    mode1, pw1 = sh.w_mode[0], float(sh.pw[0])
    for _ in range(5):
        assert sh.step(2.0).converged
    q2 = sh.w_rates[0]["R"] + sh.w_rates[0]["I"]
    mode2, pw2 = sh.w_mode[0], float(sh.pw[0])
    print(
        f"MEAS W-3 phase1 mode={mode1} p_w={pw1:.6e} rate={q1:.6e}; "
        f"phase2 mode={mode2} p_w={pw2:.6e} rate={q2:.6e}"
    )
    assert mode1 == "bhp" and abs(pw1 - limit) <= 1e-10 * limit and q1 < target
    assert mode2 == "rate" and abs(q2 - target) <= 1e-10 * target and pw2 < limit


# ------------------------------------------------------------------ W-4
def test_w4_schedule_balances() -> None:
    from geosimux.coupling.flow_models.shale_fv import (
        ShaleFV,
        ShaleNewton,
        ShaleRegion,
        ShaleThermal,
    )
    from geosimux.coupling.flow_models.shale_wells import Well, WellPeriod
    from geosimux.fluids.adsorption import Langmuir

    ends = [10.5 * DAY, 15.25 * DAY, 20.5 * DAY, 30.0 * DAY]
    schedule = [
        WellPeriod(ends[0], "producer", "bhp", 5e6),
        WellPeriod(ends[1], "injector", "rate", 2e-5, limit=30e6, w_inj=1.0, temperature=300.0),
        WellPeriod(ends[2], "injector", "shut"),
        WellPeriod(ends[3], "producer", "bhp", 5e6),
    ]
    well = Well("W", schedule, facet_tag=1)
    msh, ft = _strip(20, 10.0)
    ads = {
        "R": Langmuir.heller_zoback("Barnett 31", "CH4"),
        "I": Langmuir.heller_zoback("Barnett 31", "CO2"),
    }
    sh = ShaleFV(
        msh,
        [ShaleRegion((1e-17, 1e-17), 0.06, s_wi=0.3, adsorption=ads, slip_factor=5e5)],
        _Ideal(),
        facet_tags=ft,
        temperature=360.0,
        thermal=ShaleThermal(),
        diffusivity=1e-8,
        wells=[well],
        newton=ShaleNewton(tol=1e-11),
    )
    sh.set_initial(20e6, 0.0, temperature=360.0)
    tot0 = sh.totals()
    worst = dict.fromkeys(sh.eqs, 0.0)
    t = 0.0
    while t < ends[-1] - 1.0:
        t = min(t + DAY, ends[-1])
        sh.run(t, 0.37 * DAY)
        tot = sh.totals()
        for e in sh.eqs:
            budget = sh.well_in[0][e]
            ref = abs(tot0[e]) + abs(budget) if e == "E" else sum(abs(tot0[c]) for c in sh.comps)
            worst[e] = max(worst[e], abs(tot[e] - tot0[e] - budget) / ref)
    hist = well.history
    times = np.array([h["t"] for h in hist])
    hit = [float(np.min(np.abs(times - b)) / b) for b in ends[:-1]]
    crossed = [bool(np.any((times[:-1] < b) & (times[1:] > b))) for b in ends[:-1]]
    soak = [h for h in hist if h["period"] == 2]
    soak_flux = max(abs(h[f"q_{e}"]) for h in soak for e in sh.eqs)
    print(
        f"MEAS W-4 balances={worst} breakpoint_hits={hit} crossed={crossed} "
        f"soak_flux={soak_flux:.3e} steps={len(hist)} injected_I={sh.well_in[0]['I']:.4e} "
        f"modes={sorted({h['mode'] for h in hist})}"
    )
    assert max(worst.values()) <= 1e-10, worst
    assert max(hit) <= 1e-9 and not any(crossed), (hit, crossed)
    assert soak_flux == 0.0 and soak


# ------------------------------------------------------------------ W-5
def _taylor(sh: Any, dt: float, scales: list[float]) -> list[float]:
    x0 = sh._unknowns().copy()
    r0, jac, _ = sh.assemble(dt)
    rng = np.random.default_rng(5)
    sc = np.concatenate([np.tile(scales, sh.n_c), np.full(sh.nw, 1e5)])
    d = rng.standard_normal(x0.size) * sc
    out = []
    for eps in (2.5e-2, 1.25e-2, 6.25e-3):
        sh._set_unknowns(x0 + eps * d)
        r1, _, _ = sh.assemble(dt)
        out.append(float(np.linalg.norm(r1 - r0 - eps * (jac @ d))))
    sh._set_unknowns(x0)
    return [float(np.log2(out[i] / out[i + 1])) for i in range(len(out) - 1)]


@pytest.mark.parametrize("case", ["gas", "oil"])
def test_w5_taylor_with_wells(case: str) -> None:
    from geosimux.coupling.flow_models.shale_fv import (
        ShaleFV,
        ShaleNewton,
        ShaleRegion,
        ShaleThermal,
    )
    from geosimux.coupling.flow_models.shale_wells import Well, WellPeriod
    from geosimux.fluids.oil import OilModel
    from geosimux.multiphase import BrooksCorey

    gas = _ch4_co2()
    oil = OilModel.from_data(45.0, 0.8) if case == "oil" else None
    law = BrooksCorey(5e4, 2.0, s_lr=0.1, s_gr=0.05) if oil else None
    msh, ft = _strip(12, 2.0, axis=1)
    wells = [
        Well("Pb", [WellPeriod(1e9, "producer", "bhp", 15e6)], facet_tag=2),
        Well("Pr", [WellPeriod(1e9, "producer", "rate", 1e-6, rated=("R",))], cells=[3]),
        Well(
            "Ir",
            [WellPeriod(1e9, "injector", "rate", 1e-6, w_inj=0.8, temperature=300.0)],
            cells=[6],
        ),
        Well("Ib", [WellPeriod(1e9, "injector", "bhp", 40e6, temperature=310.0)], facet_tag=1),
        Well("S", [WellPeriod(1e9, "injector", "shut")], cells=[9]),
    ]
    sh = ShaleFV(
        msh,
        [ShaleRegion((1e-15, 1e-15), 0.1, s_wi=0.2, law=law, conductivity=2.0)],
        gas,
        oil,
        facet_tags=ft,
        gravity=(0.0, -9.81),
        temperature=380.0,
        rs=50.0,
        thermal=ShaleThermal(),
        wells=wells,
        newton=ShaleNewton(tol=1e-12),
    )
    y = sh.xc[:, 1]
    sh.set_initial(
        25e6 + 1e5 * y, 0.2 + 0.2 * y / 2.0, s_g=0.15 + 0.1 * y / 2.0, temperature=360.0 + 5.0 * y
    )
    sh.pw[:] = [15e6, 18e6, 32e6, 40e6, 25e6]
    scales = [1e5] + ([1e-3, 1e-3] if case == "oil" else [1e-3]) + [1.0]
    orders = _taylor(sh, 1e3, scales)
    print(f"MEAS W-5 case={case} orders={orders}")
    assert min(orders) >= 1.9, orders
