"""C-1 … C-6: mechanics coupling of the shale flow model (part 9a)."""

from __future__ import annotations

import itertools
import math
from typing import Any

import numpy as np
import pytest

pytestmark = pytest.mark.fenicsx

dolfinx = pytest.importorskip("dolfinx")

R_GAS = 8.314462618
DAY = 86400.0
P_REF = 10e6


def _rect(lx: float, ly: float, nx: int, ny: int):  # type: ignore[no-untyped-def]
    """Rectangle; facet tags 3 left, 4 right, 5 bottom, 6 top."""
    from dolfinx import mesh as dmesh
    from mpi4py import MPI

    from geosimux.verification.multiphase_benchmarks import _facet_tags

    msh = dmesh.create_rectangle(
        MPI.COMM_SELF, [[0.0, 0.0], [lx, ly]], [nx, ny], dmesh.CellType.quadrilateral
    )
    ft = _facet_tags(
        msh,
        {
            3: lambda x: np.isclose(x[0], 0.0),
            4: lambda x: np.isclose(x[0], lx),
            5: lambda x: np.isclose(x[1], 0.0),
            6: lambda x: np.isclose(x[1], ly),
        },
    )
    return msh, ft


class _Liquid:
    """Slightly compressible liquid, ρ = ρ₀ exp(c (p − p_ref)), constant μ, h = c_p (T − 300)."""

    def __init__(self, rho0: float = 1000.0, c: float = 4.4e-10, mu: float = 1e-3) -> None:
        self.rho0, self.c, self.mu = rho0, c, mu

    def evaluate(self, name: str, p: Any, t: Any, w: Any) -> Any:
        from geosimux.fluids.gas_mixture import GasPropertyValues

        p, t = np.broadcast_arrays(*(np.atleast_1d(np.asarray(v, float)) for v in (p, t)))
        z = np.zeros_like(p)
        if name == "density":
            r = self.rho0 * np.exp(self.c * (p - P_REF))
            return GasPropertyValues(r, self.c * r, z, z)
        if name == "viscosity":
            return GasPropertyValues(np.full_like(p, self.mu), z, z, z)
        if name == "enthalpy":
            return GasPropertyValues(4000.0 * (t - 300.0), z, np.full_like(p, 4000.0), z)
        raise KeyError(name)


class _Ideal:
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


K_S, G_S = 1e9, 0.6e9
M_S = K_S + 4.0 * G_S / 3.0


def _column_bcs(load: float = 0.0) -> Any:
    from geosimux.coupling.flow_models.shale_mech import (
        ShaleDisplacementBC,
        ShaleMechanics,
        ShaleSkeleton,
        ShaleTractionBC,
    )

    return ShaleMechanics(
        [ShaleSkeleton(K_S, G_S, biot=1.0, thermal_expansion=1e-5)],
        displacement_bcs=[
            ShaleDisplacementBC(3, 0),
            ShaleDisplacementBC(4, 0),
            ShaleDisplacementBC(5, 1),
        ],
        tractions=[ShaleTractionBC(6, (0.0, -load))] if load else [],
    )


# ------------------------------------------------------------------ C-1, C-5 Terzaghi
H, PHI, K_PERM, C_F, MU = 10.0, 0.2, 1e-15, 4.4e-10, 1e-3
SIGMA0 = 1e5


def _terzaghi_series(z_from_top: Any, t: float, n_terms: int = 400) -> Any:
    s = PHI * C_F
    p0 = SIGMA0 / (M_S * s + 1.0)
    cv = (K_PERM / MU) / (s + 1.0 / M_S)
    z = np.asarray(z_from_top, dtype=float)
    out = np.zeros_like(z)
    for m in range(n_terms):
        k = 2 * m + 1
        out += (
            4.0
            * p0
            / (k * math.pi)
            * np.sin(k * math.pi * z / (2.0 * H))
            * math.exp(-(k**2) * math.pi**2 * cv * t / (4.0 * H**2))
        )
    return out, p0, cv


def _terzaghi(ny: int, dt: float, t_obs: list[float]) -> tuple[list[Any], Any]:
    from geosimux.coupling.flow_models.shale_fv import (
        ShaleFV,
        ShaleNewton,
        ShaleRegion,
        ShaleStateBoundary,
    )

    msh, ft = _rect(0.1, H, 1, ny)
    sh = ShaleFV(
        msh,
        [ShaleRegion((K_PERM, K_PERM), PHI)],
        _Liquid(c=C_F, mu=MU),
        facet_tags=ft,
        boundaries=[ShaleStateBoundary(6, P_REF)],
        mechanics=_column_bcs(SIGMA0),
        newton=ShaleNewton(tol=1e-11),
    )
    sh.set_initial(P_REF)
    out = []
    for t in t_obs:
        sh.run(t, dt)
        out.append(sh.p[: sh.n_m] - P_REF)
    return out, sh


def test_c1_terzaghi() -> None:
    _, p0, cv = _terzaghi_series(np.array([0.0]), 0.0)
    t_obs = [tv * H**2 / cv for tv in (0.05, 0.2, 0.5)]
    num, sh = _terzaghi(200, t_obs[0] / 200, t_obs)
    y = sh.xc[: sh.n_m, 1]
    worst = 0.0
    for t, pn in zip(t_obs, num, strict=True):
        for depth in (0.25 * H, 0.5 * H, 0.95 * H):
            yv = H - depth
            pn_at = float(np.interp(yv, y, pn))
            pa = float(_terzaghi_series(np.array([depth]), t)[0][0])
            worst = max(worst, abs(pn_at - pa) / p0)
    print(f"MEAS C-1 p0={p0:.2f} cv={cv:.4e} max_err/p0={worst:.3e}")
    assert worst <= 1e-3, worst


def test_c5_terzaghi_convergence() -> None:
    _, p0, cv = _terzaghi_series(np.array([0.0]), 0.0)
    t_obs = 0.2 * H**2 / cv

    def err(ny: int, dt: float) -> float:
        num, sh = _terzaghi(ny, dt, [t_obs])
        y = sh.xc[: sh.n_m, 1]
        pa = _terzaghi_series(H - y, t_obs)[0]
        return float(np.max(np.abs(num[0] - pa))) / p0

    e_t = [err(400, t_obs / n) for n in (25, 50, 100)]
    # post hoc: 20000 steps; with 2000 the time error (~5e-5) masked the mesh
    # error at 100 cells (orders 1.36, 0.70)
    e_x = [err(ny, t_obs / 20000) for ny in (25, 50, 100)]
    o_t = [math.log2(e_t[i] / e_t[i + 1]) for i in range(2)]
    o_x = [math.log2(e_x[i] / e_x[i + 1]) for i in range(2)]
    print(f"MEAS C-5 time_err={e_t} orders_t={o_t} mesh_err={e_x} orders_x={o_x}")
    assert min(o_t) >= 0.9 and min(o_x) >= 0.9, (o_t, o_x)


# ------------------------------------------------------------------ C-2, C-3
def _uniaxial(thermal: bool) -> Any:
    from geosimux.coupling.flow_models.shale_fv import (
        ShaleFV,
        ShaleNewton,
        ShaleRegion,
        ShaleStateBoundary,
        ShaleThermal,
    )

    msh, ft = _rect(1.0, 5.0, 2, 10)
    p_top = P_REF if thermal else 8e6
    t_top = 300.0 if thermal else 350.0
    sh = ShaleFV(
        msh,
        [ShaleRegion((1e-14, 1e-14), PHI, conductivity=2.0)],
        _Liquid(),
        facet_tags=ft,
        temperature=350.0,
        boundaries=[ShaleStateBoundary(6, p_top, temperature=t_top)],
        mechanics=_column_bcs(),
        thermal=ShaleThermal() if thermal else None,
        newton=ShaleNewton(tol=1e-12),
    )
    sh.set_initial(P_REF, temperature=350.0)
    dt = 1e3
    for _ in range(80):  # to steady state (diffusion times ~1e2 s flow, ~1e6 s heat)
        assert sh.step(dt).converged
        dt = min(2.0 * dt, 1e9)
    return sh


def _u_top(sh: Any) -> float:
    vu = sh.mech.Vu
    x = vu.tabulate_dof_coordinates()
    top = np.isclose(x[:, 1], 5.0)
    uy = sh.u.reshape(-1, 2)[:, 1]
    return float(np.mean(uy[top]))


def test_c2_depletion_uniaxial_strain() -> None:
    sh = _uniaxial(thermal=False)
    dp = 8e6 - P_REF
    u_an = 5.0 * 1.0 * dp / M_S
    u_num = _u_top(sh)
    err = abs(u_num - u_an) / abs(u_an)
    spread = float(np.ptp(sh.p))
    print(f"MEAS C-2 u_top={u_num:.10e} analytic={u_an:.10e} rel={err:.3e} p_spread={spread:.3e}")
    assert err <= 1e-8, err


def test_c3_cooling_uniaxial_strain() -> None:
    sh = _uniaxial(thermal=True)
    d_t, alpha = 300.0 - 350.0, 1e-5
    e_y = _u_top(sh) / 5.0
    lam = K_S - 2.0 * G_S / 3.0
    sxx = lam * e_y - 3.0 * K_S * alpha * d_t
    nu = (3.0 * K_S - 2.0 * G_S) / (2.0 * (3.0 * K_S + G_S))
    e_mod = 9.0 * K_S * G_S / (3.0 * K_S + G_S)
    s_an = -e_mod * alpha * d_t / (1.0 - nu)
    err = abs(sxx - s_an) / abs(s_an)
    print(f"MEAS C-3 sxx={sxx:.10e} analytic={s_an:.10e} rel={err:.3e} T_spread={np.ptp(sh.T):.3e}")
    assert err <= 1e-8, err


# ------------------------------------------------------------------ C-4 Taylor
@pytest.mark.parametrize("case", ["gas", "oil"])
def test_c4_taylor_monolithic(case: str) -> None:
    from geosimux.coupling.flow_models.shale_fv import (
        ShaleFracture,
        ShaleFV,
        ShaleNewton,
        ShaleRegion,
        ShaleThermal,
    )
    from geosimux.coupling.flow_models.shale_wells import Well, WellPeriod
    from geosimux.fluids.oil import OilModel
    from geosimux.fractures.proppant import ProppantPack
    from geosimux.multiphase import BrooksCorey

    oil = OilModel.from_data(45.0, 0.8) if case == "oil" else None
    law = BrooksCorey(5e4, 2.0, s_lr=0.1, s_gr=0.05) if oil else None
    msh, ft = _rect(2.0, 10.0, 4, 8)
    pack = ProppantPack(3e-4, 3.0, 0.35, 70e9, 0.2, 20e9, 0.25)
    sh = ShaleFV(
        msh,
        [ShaleRegion((1e-17, 1e-17), 0.06, s_wi=0.2, law=law, conductivity=2.0)],
        _ch4_co2(),
        oil,
        facet_tags=ft,
        temperature=360.0,
        rs=50.0,
        thermal=ShaleThermal(),
        wells=[
            Well(
                "W",
                [WellPeriod(1e9, "injector", "rate", 1e-5, w_inj=0.9, temperature=320.0)],
                fracture_tag=3,
                point=(0.0, 0.0),
            )
        ],
        fractures=[ShaleFracture(3, pack, 45e6, ShaleRegion((1.0, 1.0), 0.3, law=law))],
        mechanics=_column_bcs(2e6),
        newton=ShaleNewton(tol=1e-11),
    )
    sh.set_initial(30e6, 0.2, s_g=0.2, temperature=360.0)
    assert sh.step(0.2 * DAY).converged
    xx, yy = sh.xc[:, 0], sh.xc[:, 1]
    sh.p = 25e6 + 1e5 * yy + 5e4 * xx
    sh.T = 350.0 + 2.0 * yy
    if sh.oil_shale:
        sg, wv = 0.15 + 0.01 * yy, 0.2 + 0.02 * yy
        sh.a, sh.b = sg * (1.0 - wv), sg * wv
        sh._derive()
    else:
        sh.w = 0.2 + 0.02 * yy
    sh.pw[:] = float(np.max(sh.p)) + 2e6
    x0 = sh._unknowns().copy()
    r0, jac, _ = sh.assemble(1e3)
    rng = np.random.default_rng(9)
    base = [1e4] + ([1e-4, 1e-4] if case == "oil" else [1e-4]) + [0.1]
    sc = np.concatenate([np.tile(base, sh.n_c), [1e4], np.full(sh.u.size, 1e-6)])
    d = rng.standard_normal(x0.size) * sc
    rem = []
    for eps in (2.5e-2, 1.25e-2, 6.25e-3):
        sh._set_unknowns(x0 + eps * d)
        r1, _, _ = sh.assemble(1e3)
        rem.append(float(np.linalg.norm(r1 - r0 - eps * (jac @ d))))
    sh._set_unknowns(x0)
    orders = [math.log2(rem[i] / rem[i + 1]) for i in range(2)]
    print(f"MEAS C-4 case={case} orders={orders} n_u={sh.u.size}")
    assert min(orders) >= 1.9, orders


# ------------------------------------------------------------------ C-6 balances
def test_c6_coupled_balances() -> None:
    from geosimux.coupling.flow_models.shale_fv import (
        ShaleFV,
        ShaleNewton,
        ShaleRegion,
        ShaleThermal,
    )
    from geosimux.coupling.flow_models.shale_wells import Well, WellPeriod

    msh, ft = _rect(2.0, 10.0, 6, 10)
    schedule = [
        WellPeriod(5 * DAY, "producer", "bhp", 10e6),
        WellPeriod(10 * DAY, "injector", "rate", 2e-6, limit=40e6, w_inj=1.0, temperature=320.0),
    ]
    sh = ShaleFV(
        msh,
        [ShaleRegion((1e-17, 1e-17), 0.06, s_wi=0.2, conductivity=2.0)],
        _Ideal(),
        facet_tags=ft,
        temperature=360.0,
        thermal=ShaleThermal(),
        wells=[Well("W", schedule, facet_tag=3)],
        mechanics=_column_bcs(1e6),
        newton=ShaleNewton(tol=1e-11),
    )
    sh.set_initial(30e6, 0.0, temperature=360.0)
    tot0 = sh.totals()
    worst = dict.fromkeys(sh.eqs, 0.0)
    t = 0.0
    while t < 10 * DAY - 1.0:
        t = min(t + 0.5 * DAY, 10 * DAY)
        before, in0 = sh.totals(), dict(sh.well_in[0])
        sh.run(t, 0.5 * DAY)
        after = sh.totals()
        for e in sh.eqs:
            budget = sh.well_in[0][e] - in0[e]
            ref = abs(tot0[e]) + abs(budget) if e == "E" else sum(abs(tot0[c]) for c in sh.comps)
            worst[e] = max(worst[e], abs(after[e] - before[e] - budget) / ref)
    print(f"MEAS C-6 balances={worst} u_max={np.max(np.abs(sh.u)):.4e}")
    assert max(worst.values()) <= 1e-10, worst


# ------------------------------------------------------------------ part 9b (constitutive)
T_REF = 293.15


def _l2b_model(alpha: float = 0.0) -> Any:
    from geosimux.constitutive.hardening import MultiplicativeHardening
    from geosimux.constitutive.parameters import (
        CreepParameters,
        MultiplicativeHardeningParameters,
        ThermoElasticParameters,
    )

    el = ThermoElasticParameters(
        bulk_modulus=K_S, shear_modulus=G_S, thermal_expansion=3.0 * alpha, t_ref=T_REF
    )
    creep = CreepParameters(rate_factor=1e-8, stress_exponent=3.0, sigma_ref=10e6)
    iso = MultiplicativeHardeningParameters(c=4.0, r0=1e-4, tau_r=30 * DAY)
    return MultiplicativeHardening(el, creep, isotropic=iso)


def test_c7_homogeneous_block_equals_material_point() -> None:
    from geosimux.core.tensors import COMPONENTS
    from geosimux.coupling.flow_models.shale_fv import ShaleFV, ShaleNewton, ShaleRegion
    from geosimux.coupling.flow_models.shale_mech import (
        ShaleDisplacementBC,
        ShaleMechanics,
        ShaleSkeleton,
        ShaleTractionBC,
    )
    from geosimux.driver.material_point import MaterialPointDriver
    from geosimux.loading.waveforms import Constant

    sx, sy = 8e6, 20e6
    model = _l2b_model()
    msh, ft = _rect(1.0, 1.0, 2, 2)
    # b = 0: the pore pressure does not load the skeleton (the drained limit at constant p).
    # The first run used b = 1 in a closed block, i.e. an undrained test.
    mech = ShaleMechanics(
        [ShaleSkeleton(K_S, G_S, biot=0.0, model=model)],
        displacement_bcs=[ShaleDisplacementBC(3, 0), ShaleDisplacementBC(5, 1)],
        tractions=[ShaleTractionBC(4, (-sx, 0.0)), ShaleTractionBC(6, (0.0, -sy))],
    )
    sh = ShaleFV(
        msh,
        [ShaleRegion((1e-18, 1e-18), 0.1)],
        _Liquid(),
        facet_tags=ft,
        temperature=T_REF,
        mechanics=mech,
        newton=ShaleNewton(tol=1e-12),
    )
    sh.set_initial(P_REF)
    times = np.concatenate([[0.0], np.geomspace(10.0, 10 * DAY, 60)])
    control = {c: "stress" for c in COMPONENTS}
    control["zz"] = "strain"
    channels = {f"{control[c]}.{c}": Constant(0.0) for c in COMPONENTS}
    channels["stress.xx"] = Constant(-sx)
    channels["stress.yy"] = Constant(-sy)
    drv = MaterialPointDriver(model, control, channels, reference_temperature=T_REF)
    drv.initialise(0.0)
    vu = sh.mech.Vu
    xd = vu.tabulate_dof_coordinates()
    right = np.isclose(xd[:, 0], 1.0)
    top = np.isclose(xd[:, 1], 1.0)
    worst = 0.0
    for t0, t1 in itertools.pairwise(times):
        assert sh.step(float(t1 - t0)).converged
        out = drv.try_step(float(t0), float(t1))
        assert out.converged
        drv.commit(float(t1))
        uu = sh.u.reshape(-1, 2)
        exx, eyy = float(np.mean(uu[right, 0])), float(np.mean(uu[top, 1]))
        e_mp = drv.strain
        for num, ref in ((exx, e_mp[0, 0]), (eyy, e_mp[1, 1])):
            worst = max(worst, abs(num - ref) / abs(ref))
    creep = float(drv.strain[1, 1]) - float(-sy * 0)  # total strain for the report
    print(f"MEAS C-7 max_rel={worst:.3e} eyy_end={creep:.6e} steps={times.size - 1}")
    assert worst <= 1e-6, worst


@pytest.mark.parametrize("case", ["gas", "oil"])
def test_c8_taylor_with_l2b(case: str) -> None:
    from geosimux.coupling.flow_models.shale_fv import (
        ShaleFracture,
        ShaleFV,
        ShaleNewton,
        ShaleRegion,
        ShaleThermal,
    )
    from geosimux.coupling.flow_models.shale_mech import (
        ShaleDisplacementBC,
        ShaleMechanics,
        ShaleSkeleton,
        ShaleTractionBC,
    )
    from geosimux.coupling.flow_models.shale_wells import Well, WellPeriod
    from geosimux.fluids.oil import OilModel
    from geosimux.fractures.proppant import ProppantPack
    from geosimux.multiphase import BrooksCorey

    alpha = 1e-5
    oil = OilModel.from_data(45.0, 0.8) if case == "oil" else None
    law = BrooksCorey(5e4, 2.0, s_lr=0.1, s_gr=0.05) if oil else None
    msh, ft = _rect(2.0, 10.0, 4, 8)
    pack = ProppantPack(3e-4, 3.0, 0.35, 70e9, 0.2, 20e9, 0.25)
    sig0 = np.diag([-20e6, -30e6, -25e6])
    mech = ShaleMechanics(
        [ShaleSkeleton(K_S, G_S, biot=1.0, thermal_expansion=alpha, model=_l2b_model(alpha))],
        displacement_bcs=[
            ShaleDisplacementBC(3, 0),
            ShaleDisplacementBC(4, 0),
            ShaleDisplacementBC(5, 1),
        ],
        tractions=[ShaleTractionBC(6, (0.0, -5e6))],
        initial_effective_stress=sig0,
    )
    sh = ShaleFV(
        msh,
        [ShaleRegion((1e-17, 1e-17), 0.06, s_wi=0.2, law=law, conductivity=2.0)],
        _ch4_co2(),
        oil,
        facet_tags=ft,
        temperature=360.0,
        rs=50.0,
        thermal=ShaleThermal(),
        wells=[
            Well(
                "W",
                [WellPeriod(1e9, "injector", "rate", 1e-5, w_inj=0.9, temperature=320.0)],
                fracture_tag=3,
                point=(0.0, 0.0),
            )
        ],
        fractures=[ShaleFracture(3, pack, 45e6, ShaleRegion((1.0, 1.0), 0.3, law=law))],
        mechanics=mech,
        newton=ShaleNewton(tol=1e-11),
    )
    sh.set_initial(30e6, 0.2, s_g=0.2, temperature=360.0)
    assert sh.step(0.2 * DAY).converged
    xx, yy = sh.xc[:, 0], sh.xc[:, 1]
    sh.p = 25e6 + 1e5 * yy + 5e4 * xx
    sh.T = 350.0 + 2.0 * yy
    if sh.oil_shale:
        sg, wv = 0.15 + 0.01 * yy, 0.2 + 0.02 * yy
        sh.a, sh.b = sg * (1.0 - wv), sg * wv
        sh._derive()
    else:
        sh.w = 0.2 + 0.02 * yy
    sh.pw[:] = float(np.max(sh.p)) + 2e6
    dt = 0.5 * DAY
    x0 = sh._unknowns().copy()
    r0, jac, _ = sh.assemble(dt)
    rng = np.random.default_rng(13)
    base = [1e4] + ([1e-4, 1e-4] if case == "oil" else [1e-4]) + [0.1]
    sc = np.concatenate([np.tile(base, sh.n_c), [1e4], np.full(sh.u.size, 1e-6)])
    d = rng.standard_normal(x0.size) * sc
    rem = []
    for eps in (2.5e-2, 1.25e-2, 6.25e-3):
        sh._set_unknowns(x0 + eps * d)
        r1, _, _ = sh.assemble(dt)
        rem.append(float(np.linalg.norm(r1 - r0 - eps * (jac @ d))))
    sh._set_unknowns(x0)
    orders = [math.log2(rem[i] / rem[i + 1]) for i in range(2)]
    dg = float(sh.mech.bridge.metrics.max_dgamma)
    print(f"MEAS C-8 case={case} orders={orders} max_dgamma={dg:.3e}")
    assert dg > 0.0 and min(orders) >= 1.9, (orders, dg)


def test_c9_failed_step_keeps_history() -> None:
    from geosimux.coupling.flow_models.shale_fv import ShaleFV, ShaleNewton, ShaleRegion
    from geosimux.coupling.flow_models.shale_mech import (
        ShaleDisplacementBC,
        ShaleMechanics,
        ShaleSkeleton,
        ShaleTractionBC,
    )

    msh, ft = _rect(1.0, 1.0, 2, 2)
    mech = ShaleMechanics(
        [ShaleSkeleton(K_S, G_S, biot=1.0, model=_l2b_model())],
        displacement_bcs=[ShaleDisplacementBC(3, 0), ShaleDisplacementBC(5, 1)],
        tractions=[ShaleTractionBC(4, (-8e6, 0.0)), ShaleTractionBC(6, (0.0, -20e6))],
    )
    sh = ShaleFV(
        msh,
        [ShaleRegion((1e-18, 1e-18), 0.1)],
        _Liquid(),
        facet_tags=ft,
        temperature=T_REF,
        mechanics=mech,
        newton=ShaleNewton(tol=1e-12),
    )
    sh.set_initial(P_REF)
    assert sh.step(100.0).converged
    c0 = sh.mech.bridge.checksum()
    sh.newton = ShaleNewton(tol=1e-30, max_iter=1, r_floor=0.0)
    failed = sh.step(1e5)
    c1 = sh.mech.bridge.checksum()
    sh.newton = ShaleNewton(tol=1e-12)
    assert sh.step(1e5).converged
    c2 = sh.mech.bridge.checksum()
    ok = (not failed.converged, c0 == c1, c2 != c1)
    print(f"MEAS C-9 failed={ok[0]} unchanged={ok[1]} changed_after_accept={ok[2]}")
    assert not failed.converged and c0 == c1 and c2 != c1


# ------------------------------------------------------------------ part 9c (coupled fracture)
def _pack_real() -> Any:
    from geosimux.fractures.proppant import ProppantPack

    return ProppantPack(3e-4, 3.0, 0.35, 70e9, 0.2, 20e9, 0.25)


def test_c10_coupled_fracture_1d_compression() -> None:
    from scipy.optimize import brentq

    from geosimux.coupling.flow_models.shale_fv import (
        ShaleFracture,
        ShaleFV,
        ShaleNewton,
        ShaleRegion,
    )
    from geosimux.coupling.flow_models.shale_mech import (
        ShaleDisplacementBC,
        ShaleMechanics,
        ShaleSkeleton,
    )
    from geosimux.coupling.flow_models.shale_wells import Well, WellPeriod
    from geosimux.fractures.proppant import pack_response, pack_stress

    s_n0, p0, p1, length = 40e6, 20e6, 25e6, 1.0
    pack = _pack_real()
    msh, ft = _rect(length, 1.0, 4, 4)
    mech = ShaleMechanics(
        [ShaleSkeleton(K_S, G_S, biot=0.0)],
        displacement_bcs=[
            ShaleDisplacementBC(4, 0),
            ShaleDisplacementBC(5, 1),
            ShaleDisplacementBC(6, 1),
        ],
    )
    sh = ShaleFV(
        msh,
        [ShaleRegion((1e-20, 1e-20), 0.1)],
        _Liquid(),
        facet_tags=ft,
        wells=[
            Well(
                "I",
                [WellPeriod(1e30, "injector", "bhp", p1, w_inj=0.0)],
                fracture_tag=3,
                point=(0, 0),
            )
        ],
        fractures=[ShaleFracture(3, pack, s_n0, ShaleRegion((1.0, 1.0), 0.3), coupled=True)],
        mechanics=mech,
        newton=ShaleNewton(tol=1e-12),
    )
    sh.set_initial(p0)
    dt = 1.0
    for _ in range(60):
        assert sh.step(dt).converged
        dt = min(2.0 * dt, 1e6)
    a_init = float(pack_response(pack, s_n0 - p0)["a"])
    m_mod = K_S + 4.0 * G_S / 3.0

    def f(u: float) -> float:
        sig = float(pack_stress(pack, np.array([a_init + 2.0 * u]))[0][0])
        return p1 + sig - s_n0 - m_mod * u / length

    u_an = brentq(f, 0.0, 1e-2, xtol=1e-18, rtol=1e-14)
    a_mat = sh.f_A[0]
    u_num = float(np.mean(a_mat @ sh.u))
    pf = sh.p[sh.f_seg[0]]
    err = abs(u_num - u_an) / abs(u_an)
    print(
        f"MEAS C-10 u_an={u_an:.10e} u_num={u_num:.10e} rel={err:.3e} "
        f"pf_spread={np.ptp(pf):.3e} aperture_mm={1e3 * float(np.mean(sh.apertures()[0])):.6f}"
    )
    assert err <= 1e-8, err


def _coupled_model(case: str, gas: Any, model: Any = None) -> Any:
    from geosimux.coupling.flow_models.shale_fv import (
        ShaleFracture,
        ShaleFV,
        ShaleNewton,
        ShaleRegion,
        ShaleThermal,
    )
    from geosimux.coupling.flow_models.shale_mech import (
        ShaleDisplacementBC,
        ShaleMechanics,
        ShaleSkeleton,
        ShaleTractionBC,
    )
    from geosimux.coupling.flow_models.shale_wells import Well, WellPeriod
    from geosimux.fluids.oil import OilModel
    from geosimux.multiphase import BrooksCorey

    alpha = 1e-5
    oil = OilModel.from_data(45.0, 0.8) if case == "oil" else None
    law = BrooksCorey(5e4, 2.0, s_lr=0.1, s_gr=0.05) if oil else None
    msh, ft = _rect(2.0, 10.0, 4, 8)
    mech = ShaleMechanics(
        [ShaleSkeleton(K_S, G_S, biot=1.0, thermal_expansion=alpha, model=model)],
        displacement_bcs=[ShaleDisplacementBC(4, 0), ShaleDisplacementBC(5, 1)],
        tractions=[ShaleTractionBC(6, (0.0, -5e6))],
        initial_effective_stress=np.diag([-15e6, -25e6, -20e6]) if model is not None else None,
    )
    schedule = [
        WellPeriod(5 * DAY, "producer", "bhp", 15e6),
        WellPeriod(10 * DAY, "injector", "rate", 2e-6, limit=40e6, w_inj=1.0, temperature=320.0),
    ]
    sh = ShaleFV(
        msh,
        [ShaleRegion((1e-17, 1e-17), 0.06, s_wi=0.2, law=law, conductivity=2.0)],
        gas,
        oil,
        facet_tags=ft,
        temperature=360.0,
        rs=50.0,
        thermal=ShaleThermal(),
        wells=[Well("W", schedule, fracture_tag=3, point=(0.0, 0.0))],
        fractures=[
            ShaleFracture(
                3, _pack_real(), 45e6, ShaleRegion((1.0, 1.0), 0.3, law=law), coupled=True
            )
        ],
        mechanics=mech,
        newton=ShaleNewton(tol=1e-11),
    )
    sh.set_initial(30e6, 0.0, s_g=0.1, temperature=360.0)
    return sh


@pytest.mark.parametrize("case", ["gas", "oil"])
def test_c11_taylor_coupled_fracture(case: str) -> None:
    sh = _coupled_model(case, _ch4_co2(), model=_l2b_model(1e-5))
    assert sh.step(0.2 * DAY).converged
    xx, yy = sh.xc[:, 0], sh.xc[:, 1]
    sh.p = 25e6 + 1e5 * yy + 5e4 * xx
    sh.T = 350.0 + 2.0 * yy
    if sh.oil_shale:
        sg, wv = 0.15 + 0.01 * yy, 0.2 + 0.02 * yy
        sh.a, sh.b = sg * (1.0 - wv), sg * wv
        sh._derive()
    else:
        sh.w = 0.2 + 0.02 * yy
    sh.pw[:] = float(np.min(sh.p)) - 2e6  # producer, open
    dt = 0.5 * DAY
    x0 = sh._unknowns().copy()
    r0, jac, _ = sh.assemble(dt)
    rng = np.random.default_rng(17)
    base = [1e4] + ([1e-4, 1e-4] if case == "oil" else [1e-4]) + [0.1]
    sc = np.concatenate([np.tile(base, sh.n_c), [1e4], np.full(sh.u.size, 1e-7)])
    d = rng.standard_normal(x0.size) * sc
    rem = []
    for eps in (2.5e-2, 1.25e-2, 6.25e-3):
        sh._set_unknowns(x0 + eps * d)
        r1, _, _ = sh.assemble(dt)
        rem.append(float(np.linalg.norm(r1 - r0 - eps * (jac @ d))))
    sh._set_unknowns(x0)
    orders = [math.log2(rem[i] / rem[i + 1]) for i in range(2)]
    sig = sh._coupled_state(0)[1]
    rng_s = f"[{sig.min() / 1e6:.3f}, {sig.max() / 1e6:.3f}]"
    print(f"MEAS C-11 case={case} orders={orders} sigma_n_MPa={rng_s}")
    assert min(orders) >= 1.9, orders


def test_c12_balances_coupled_fracture() -> None:
    sh = _coupled_model("gas", _Ideal())
    tot0 = sh.totals()
    worst = dict.fromkeys(sh.eqs, 0.0)
    t = 0.0
    while t < 10 * DAY - 1.0:
        t = min(t + 0.5 * DAY, 10 * DAY)
        before, in0 = sh.totals(), dict(sh.well_in[0])
        sh.run(t, 0.5 * DAY)
        after = sh.totals()
        for e in sh.eqs:
            budget = sh.well_in[0][e] - in0[e]
            ref = abs(tot0[e]) + abs(budget) if e == "E" else sum(abs(tot0[c]) for c in sh.comps)
            worst[e] = max(worst[e], abs(after[e] - before[e] - budget) / ref)
    a = sh.apertures()[0]
    print(f"MEAS C-12 balances={worst} aperture_mm=[{1e3 * a.min():.5f}, {1e3 * a.max():.5f}]")
    assert max(worst.values()) <= 1e-10, worst


# ------------------------------------------------------------------ part 9d
EPS_L = (0.004, 0.012)


def _ads() -> dict[str, Any]:
    from geosimux.fluids.adsorption import Langmuir

    return {
        "R": Langmuir.heller_zoback("Barnett 31", "CH4"),
        "I": Langmuir.heller_zoback("Barnett 31", "CO2"),
    }


def test_d1_adsorption_strain_uniaxial() -> None:
    """Flush the column with w = 0.5 (top inflow, bottom outflow), then stop the flow (bottom
    pressure raised to the top value): uniform (p₀, w₁) against the reference (p₀, 0)."""
    from geosimux.coupling.flow_models.shale_fv import (
        ShaleFV,
        ShaleNewton,
        ShaleRegion,
        ShaleStateBoundary,
    )
    from geosimux.coupling.flow_models.shale_mech import (
        ShaleDisplacementBC,
        ShaleMechanics,
        ShaleSkeleton,
    )
    from geosimux.fluids.adsorption import adsorption_strain

    p0, w1, t_s = 20e6, 0.5, 1e11

    def p_bot(t: float) -> float:
        return p0 - 1e5 if t <= t_s else p0

    msh, ft = _rect(1.0, 5.0, 2, 10)
    mech = ShaleMechanics(
        [ShaleSkeleton(K_S, G_S, biot=0.0, adsorption_strain=EPS_L)],
        displacement_bcs=[
            ShaleDisplacementBC(3, 0),
            ShaleDisplacementBC(4, 0),
            ShaleDisplacementBC(5, 1),
        ],
    )
    sh = ShaleFV(
        msh,
        [ShaleRegion((1e-15, 1e-15), 0.06, adsorption=_ads())],
        _Ideal(),
        facet_tags=ft,
        temperature=360.0,
        boundaries=[ShaleStateBoundary(6, p0, w1), ShaleStateBoundary(5, p_bot, w1)],
        mechanics=mech,
        newton=ShaleNewton(tol=1e-12),
    )
    sh.set_initial(p0, 0.0)
    dt = 1e3
    while sh.t < t_s * (1 - 1e-12):
        assert sh.step(min(dt, t_s - sh.t)).converged
        dt = min(2.0 * dt, 1e9)
    for _ in range(40):
        assert sh.step(1e9).converged
    ads = _ads()
    params = [ads["R"], ads["I"]]
    # post hoc: competitive adsorption fractionates the free gas while the
    # pressure equalises, so the final w is not exactly w₁; the closed form is applied cell by
    # cell (each layer strains by K Δε_ads/M under uniaxial strain), u_top = Σ h K Δε_ads/M
    nm = sh.n_m
    pc, wc, yc = sh.p[:nm], sh.w[:nm], sh.xc[:nm, 1]
    e_c = np.array(
        [
            adsorption_strain([(1.0 - wi) * pi, wi * pi], params, list(EPS_L))
            for pi, wi in zip(pc, wc, strict=True)
        ]
    )
    e0 = adsorption_strain([p0, 0.0], params, list(EPS_L))
    rows = np.unique(np.round(yc, 9))
    u_an = sum(0.5 * K_S * (float(np.mean(e_c[np.isclose(yc, y)])) - e0) / M_S for y in rows)
    x_spread = max(float(np.ptp(e_c[np.isclose(yc, y)])) for y in rows)
    u_num = _u_top(sh)
    err = abs(u_num - u_an) / abs(u_an)
    spread = f"w=[{wc.min():.9f}, {wc.max():.9f}] p_spread={np.ptp(pc):.2e} x={x_spread:.1e}"
    print(f"MEAS D-1 u_top={u_num:.10e} analytic={u_an:.10e} rel={err:.3e} {spread}")
    assert err <= 1e-8, err


def test_d2_porosity_permeability() -> None:
    from geosimux.coupling.flow_models.shale_fv import (
        ShaleFV,
        ShaleNewton,
        ShaleRegion,
        ShaleStateBoundary,
    )

    p0, p1, delta, k0, n_k = P_REF, 8e6, 1.0, 1e-15, 3.0
    t1 = 1e8

    def p_bot(t: float) -> float:
        return p1 if t <= t1 else p1 + delta

    msh, ft = _rect(1.0, 5.0, 2, 10)
    fluid = _Liquid()
    sh = ShaleFV(
        msh,
        [ShaleRegion((k0, k0), PHI, perm_exponent=n_k)],
        fluid,
        facet_tags=ft,
        boundaries=[ShaleStateBoundary(6, p1), ShaleStateBoundary(5, p_bot)],
        mechanics=_column_bcs(),
        newton=ShaleNewton(tol=1e-13),
    )
    sh.set_initial(p0)
    dt = 1e2
    while sh.t < t1 * (1 - 1e-12):
        h = min(dt, t1 - sh.t)
        assert sh.step(h).converged
        dt = min(2.0 * dt, 1e7)
    for _ in range(6):
        assert sh.step(1e7).converged
    _, _, rate = sh.assemble(1e7)
    top = sh.facet_tag_of[sh.f_b] == 6
    q_num = float(np.sum(rate["R"][top]))
    eps_v = (p1 - p0) / M_S
    phi1 = PHI + eps_v
    k1 = k0 * (phi1 / PHI) ** n_k
    rho = float(fluid.evaluate("density", p1, 300.0, 0.0).value[0])
    q_an = rho * k1 * delta * 1.0 / (MU * 5.0)
    err = abs(q_num - q_an) / q_an
    print(f"MEAS D-2 q_num={q_num:.10e} q_an={q_an:.10e} rel={err:.3e} k1/k0={k1 / k0:.6f}")
    assert err <= 1e-8, err


def test_d3_taylor_adsorption_strain_permeability() -> None:
    from geosimux.coupling.flow_models.shale_fv import (
        ShaleFV,
        ShaleNewton,
        ShaleRegion,
        ShaleThermal,
    )
    from geosimux.coupling.flow_models.shale_mech import (
        ShaleDisplacementBC,
        ShaleMechanics,
        ShaleSkeleton,
        ShaleTractionBC,
    )
    from geosimux.coupling.flow_models.shale_wells import Well, WellPeriod

    alpha = 1e-5
    msh, ft = _rect(2.0, 10.0, 4, 8)
    mech = ShaleMechanics(
        [
            ShaleSkeleton(
                K_S,
                G_S,
                biot=0.9,
                biot_modulus=5e10,
                thermal_expansion=alpha,
                model=_l2b_model(alpha),
                adsorption_strain=EPS_L,
            )
        ],
        displacement_bcs=[
            ShaleDisplacementBC(3, 0),
            ShaleDisplacementBC(4, 0),
            ShaleDisplacementBC(5, 1),
        ],
        tractions=[ShaleTractionBC(6, (0.0, -5e6))],
        initial_effective_stress=np.diag([-15e6, -25e6, -20e6]),
    )
    sh = ShaleFV(
        msh,
        [
            ShaleRegion(
                (1e-17, 1e-17),
                0.06,
                s_wi=0.2,
                adsorption=_ads(),
                conductivity=2.0,
                perm_exponent=3.0,
            )
        ],
        _Ideal(),
        facet_tags=ft,
        temperature=360.0,
        thermal=ShaleThermal(),
        wells=[Well("W", [WellPeriod(1e9, "injector", "rate", 1e-6, w_inj=1.0)], facet_tag=3)],
        mechanics=mech,
        newton=ShaleNewton(tol=1e-11),
    )
    sh.set_initial(25e6, 0.1, temperature=360.0)
    assert sh.step(0.2 * DAY).converged
    xx, yy = sh.xc[:, 0], sh.xc[:, 1]
    sh.p = 25e6 + 1e5 * yy + 5e4 * xx
    sh.T = 350.0 + 2.0 * yy
    sh.w = 0.2 + 0.02 * yy
    sh.pw[:] = float(np.max(sh.p)) + 2e6
    dt = 0.5 * DAY
    x0 = sh._unknowns().copy()
    r0, jac, _ = sh.assemble(dt)
    rng = np.random.default_rng(23)
    sc = np.concatenate([np.tile([1e4, 1e-4, 0.1], sh.n_c), [1e4], np.full(sh.u.size, 1e-6)])
    d = rng.standard_normal(x0.size) * sc
    rem = []
    for eps in (2.5e-2, 1.25e-2, 6.25e-3):
        sh._set_unknowns(x0 + eps * d)
        r1, _, _ = sh.assemble(dt)
        rem.append(float(np.linalg.norm(r1 - r0 - eps * (jac @ d))))
    sh._set_unknowns(x0)
    orders = [math.log2(rem[i] / rem[i + 1]) for i in range(2)]
    print(f"MEAS D-3 orders={orders}")
    assert min(orders) >= 1.9, orders
