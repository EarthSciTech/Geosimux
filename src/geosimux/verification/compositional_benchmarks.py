"""Stage C benchmarks: dissolution, exsolution, diffusion, trapping.

MP-C0 zero-solubility limit; MP-C1 diffusion (erfc); MP-C2 closed-cell dissolution vs a 0D root;
MP-C3 gas disappearance; MP-C4 exsolution with entry pressure; MP-C5 1D injection with
dissolution (self-convergence, conservation); MP-C6 Land trapping (material point, rollback);
MP-C7 Taylor test; MP-C8 mirror and 1 vs 2 ranks.

Run: ``python -m geosimux.verification.compositional_benchmarks [--only MP-C1,...] --out <dir>``.
"""

from __future__ import annotations

import argparse
import itertools
import json
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from geosimux.fluids.properties import Constant, FunctionProperty, LinearisedDensity
from geosimux.multiphase import BrooksCorey
from geosimux.verification.multiphase_benchmarks import (
    _Balance,
    _column,
    _facet_tags,
    _fit_order,
    _gather_sorted,
    _small_case,
)


def henry(h: float, x0: float = 0.0) -> FunctionProperty:
    """A linear 'Henry' equilibrium X_eq = x0 + h p (test model; complex-safe)."""
    return FunctionProperty(lambda p, t: x0 + h * p + 0.0 * t, "Henry X_eq", "-")


def linear_y(a: float, b: float) -> FunctionProperty:
    """A linear water fraction of the gas Y = a + b p (test model)."""
    return FunctionProperty(lambda p, t: a + b * p + 0.0 * t, "test Y", "-")


class _ComponentBalance(_Balance):
    """MP-B7 per component (b, c): masses() and boundary_outflow() return component keys."""


# ----------------------------------------------------------------------------- MP-C0
def mp_c0() -> dict[str, Any]:
    """Zero solubility vs the immiscible model: small two-region case (TPFA, and MPFA on sheared
    cells with rotated K) and the MP-B1 column; ≤ 1e-10 relative, X ≡ 0."""
    from geosimux.coupling.flow_models.compositional_fv import Dissolution

    zero = Dissolution(Constant(0.0), Constant(0.0), x_ref=1e-2)
    out: dict[str, Any] = {}
    for label, kw in (
        ("small_tpfa", {"flux_scheme": "tpfa"}),
        ("small_mpfa_sheared", {"flux_scheme": "mpfa", "shear": True, "rotated": True}),
    ):
        runs = []
        for dis in (None, zero):
            fv = _small_case(6, dissolution=dis, **kw)
            fv.set_initial(lambda x: 1e7 - 9.81e3 * (x[1] - 0.5), 0.1)
            for _ in range(5):
                r = fv.step(2e4)
                if not r.converged:
                    raise RuntimeError(f"MP-C0 {label}: {r.reason}")
            runs.append((fv.cell_values(), fv.x.x.array.copy()))
        (a, _), (b, xb) = runs
        out[label] = _diff(a, b, xb)
    out["column_MP-B1"] = _c0_column(zero)
    worst = max(max(v["dp_rel"], v["ds"]) for v in out.values() if isinstance(v, dict))
    out["criterion"] = "MP-C0: p_l, S_g ≤ 1e-10 relative; X ≡ 0"
    out["passed"] = bool(
        worst <= 1e-10 and all(v["max_x"] == 0.0 for v in out.values() if isinstance(v, dict))
    )
    return out


def _diff(a: dict[str, Any], b: dict[str, Any], xb: np.ndarray) -> dict[str, float]:
    return {
        "dp_rel": float(np.abs(a["p_l"] - b["p_l"]).max() / np.abs(a["p_l"]).max()),
        "ds": float(np.abs(a["s_g"] - b["s_g"]).max()),
        "max_x": float(np.abs(xb).max()),
    }


def _c0_column(zero: Any, n: int = 100) -> dict[str, float]:
    from geosimux.coupling.flow_models.compositional_fv import (
        ComponentFluxBoundary,
        FluxBoundary,
        FVRegion,
        PhaseFluid,
        StateBoundary,
        TwoPhaseFV,
    )

    q, rho_g = 1e-5, 100.0
    law = BrooksCorey(1e4, 2.0, 0.1, 0.0)
    runs = []
    for dis in (None, zero):
        msh = _column(n, 1.0, 0.01, 0)
        ft = _facet_tags(
            msh, {1: lambda x: np.isclose(x[0], 0.0), 2: lambda x: np.isclose(x[0], 1.0)}
        )
        inj: Any = (
            FluxBoundary(1, "g", q * rho_g)
            if dis is None
            else ComponentFluxBoundary(1, "c", q * rho_g)
        )
        fv = TwoPhaseFV(
            msh,
            [FVRegion((1e-12, 1e-12), 0.2, law, capillarity=False)],
            PhaseFluid(Constant(1000.0), Constant(1e-3)),
            PhaseFluid(Constant(rho_g), Constant(5e-5)),
            facet_tags=ft,
            boundaries=[inj, StateBoundary(2, 1e7, 0.0)],
            dissolution=dis,
        )
        fv.set_initial(1e7, 0.0)
        fv.run(4000.0, 100.0)
        runs.append((fv.cell_values(), fv.x.x.array.copy()))
    (a, _), (b, xb) = runs
    return _diff(a, b, xb)


# ----------------------------------------------------------------------------- MP-C1
def _c1_run(n: int, length: float = 1.0, dcoef: float = 1e-9, t_end: float = 1e7) -> float:
    from scipy.special import erfc

    from geosimux.coupling.flow_models.compositional_fv import (
        Dissolution,
        FVRegion,
        PhaseFluid,
        StateBoundary,
        TwoPhaseFV,
    )

    x0 = 0.01
    msh = _column(n, length, 0.01, 0)
    ft = _facet_tags(msh, {1: lambda x: np.isclose(x[0], 0.0)})
    dis = Dissolution(Constant(0.05), Constant(0.0), diffusivity=dcoef, tortuosity=1.0)
    fv = TwoPhaseFV(
        msh,
        [FVRegion((1e-13, 1e-13), 0.3, BrooksCorey(1e4, 2.0, 0.1, 0.0))],
        PhaseFluid(Constant(1000.0), Constant(1e-3)),
        PhaseFluid(Constant(100.0), Constant(2e-5)),
        facet_tags=ft,
        boundaries=[StateBoundary(1, 1e7, 0.0, phases=("l",), x_l=x0)],
        dissolution=dis,
    )
    fv.set_initial(1e7, 0.0, 0.0)
    h = length / n
    dt = 0.5 * h * h / dcoef
    steps = int(np.ceil(t_end / dt))
    for _ in range(steps):
        r = fv.step(t_end / steps)
        if not r.converged:
            raise RuntimeError(f"MP-C1 n = {n}: {r.reason}")
    xs, xl = _gather_sorted(fv, "x_l", 0)
    ref = x0 * erfc(xs / (2.0 * np.sqrt(dcoef * t_end)))
    return float(np.sqrt(np.sum((xl - ref) ** 2) / np.sum(ref**2)))


def mp_c1(ns: tuple[int, ...] = (50, 100, 200, 400)) -> dict[str, Any]:
    """Diffusion of dissolved gas into a liquid column vs X0 erfc(x/(2√(Dt))); Δt ∝ h²."""
    errs = [_c1_run(n) for n in ns]
    order = _fit_order([1.0 / n for n in ns], errs)
    return {
        "rows": [{"n": n, "L2_rel": e} for n, e in zip(ns, errs, strict=True)],
        "order": order,
        "criterion": "MP-C1: L2 ≤ 1e-3 at N = 400; order ≥ 1.8",
        "passed": bool(errs[-1] <= 1e-3 and ns[-1] >= 400 and order >= 1.8),
    }


# ----------------------------------------------------------------------------- MP-C2/C3
def _co2_models(m_s: float = 1.0, **dis_kw: Any) -> dict[str, Any]:
    from geosimux.coupling.flow_models.compositional_fv import Dissolution, PhaseFluid
    from geosimux.fluids.brine import BrineDensity, BrineViscosity
    from geosimux.fluids.equilibrium import SpycherPruessCO2
    from geosimux.fluids.mixture import EquilibriumGasProperty, GasMixture

    eq = SpycherPruessCO2(m_s)
    xl, yw = eq.properties()
    mix = GasMixture("CO2")
    return {
        "liquid": PhaseFluid(BrineDensity(m_s), BrineViscosity(m_s)),
        "gas": PhaseFluid(
            EquilibriumGasProperty(mix, yw, "density"),
            EquilibriumGasProperty(mix, yw, "viscosity"),
        ),
        "dis": Dissolution(xl, yw, **dis_kw),
        "xl": xl,
        "yw": yw,
    }


def _closed_cell(s0: float, p0: float = 1e7, t_k: float = 323.15, **dis_kw: Any) -> Any:
    from dolfinx import mesh
    from mpi4py import MPI

    from geosimux.coupling.flow_models.compositional_fv import FVRegion, TwoPhaseFV

    m = _co2_models(**dis_kw)
    msh = mesh.create_rectangle(
        MPI.COMM_WORLD, [[0, 0], [1, 1]], [1, 1], mesh.CellType.quadrilateral
    )
    fv = TwoPhaseFV(
        msh,
        [FVRegion((1e-13, 1e-13), 0.2, BrooksCorey(1e4, 2.0, 0.1, 0.0), capillarity=False)],
        m["liquid"],
        m["gas"],
        temperature=t_k,
        dissolution=m["dis"],
    )
    fv.set_initial(p0, s0, 0.0)
    return fv, m


def mp_c2() -> dict[str, Any]:
    """Closed cell: CO₂ gas (S_g = 0.2) + gas-free brine (1 mol/kg NaCl), 10 MPa, 50 °C →
    equilibrium; compared with a 0D SciPy root on the same models."""
    from scipy.optimize import root

    fv, m = _closed_cell(0.2)
    m0 = fv.masses()
    steps = 0
    for dt in np.geomspace(1.0, 1e6, 25):
        r = fv.step(float(dt))
        steps += 1
        if not r.converged:
            raise RuntimeError(f"MP-C2: {r.reason}")
    m1 = fv.masses()
    cv = fv.cell_values()
    p, sg, xl = float(cv["p_l"][0]), float(cv["s_g"][0]), float(fv.x.x.array[0])
    t_k = fv.T
    x_eq = float(m["xl"].evaluate(np.array([p]), np.array([t_k])).value[0])
    phi, vol = 0.2, 1.0
    rho_l = m["liquid"].density

    def masses(pp: float, ss: float) -> np.ndarray:
        a = np.array([pp])
        tt = np.array([t_k])
        rl = float(rho_l.evaluate(a, tt).value[0])
        rg = float(m["gas"].density.evaluate(a, tt).value[0])
        xe = float(m["xl"].evaluate(a, tt).value[0])
        y = float(m["yw"].evaluate(a, tt).value[0])
        mb = phi * vol * ((1 - ss) * rl * (1 - xe) + ss * rg * y)
        mc = phi * vol * ((1 - ss) * rl * xe + ss * rg * (1 - y))
        return np.array([mb, mc])

    target = np.array([m0["b"], m0["c"]])
    sol = root(lambda z: masses(z[0] * 1e7, z[1]) / target - 1.0, [p / 1e7, sg], tol=1e-14)
    p_ref, s_ref = float(sol.x[0] * 1e7), float(sol.x[1])
    out = {
        "state": {"p": p, "S_g": sg, "X": xl, "X_eq": x_eq},
        "zero_d": {"p": p_ref, "S_g": s_ref, "converged": bool(sol.success)},
        "X_minus_Xeq": abs(xl - x_eq),
        "mass_rel": max(abs(m1[k] - m0[k]) / abs(m0[k]) for k in m0),
        "p_rel_vs_0d": abs(p - p_ref) / p_ref,
        "S_vs_0d": abs(sg - s_ref),
        "steps": steps,
        "criterion": "MP-C2: |X − X_eq| ≤ 1e-10; masses ≤ 1e-12; (p, S_g) vs 0D ≤ 1e-8",
    }
    out["passed"] = bool(
        out["X_minus_Xeq"] <= 1e-10
        and out["mass_rel"] <= 1e-12
        and out["p_rel_vs_0d"] <= 1e-8
        and out["S_vs_0d"] <= 1e-8
        and sol.success
    )
    return out


def mp_c3() -> dict[str, Any]:
    """Gas disappearance: one cell with S_g = 0.01 of CO₂ in gas-free brine, connected through
    one face to a brine reservoir (p = 10 MPa, X = 0) that replaces the dissolved gas volume.

    Set-up revised before a recorded run: in a closed rigid cell the gas cannot
    dissolve completely with a brine density independent of the dissolved gas — the pressure
    would have to become negative."""
    from dolfinx import mesh
    from mpi4py import MPI

    from geosimux.coupling.flow_models.compositional_fv import FVRegion, StateBoundary, TwoPhaseFV

    m = _co2_models()
    msh = mesh.create_rectangle(
        MPI.COMM_WORLD, [[0, 0], [1, 1]], [1, 1], mesh.CellType.quadrilateral
    )
    ft = _facet_tags(msh, {1: lambda x: np.isclose(x[0], 0.0)})
    fv = TwoPhaseFV(
        msh,
        [FVRegion((1e-13, 1e-13), 0.2, BrooksCorey(1e4, 2.0, 0.1, 0.05), capillarity=False)],
        m["liquid"],
        m["gas"],
        facet_tags=ft,
        temperature=323.15,
        boundaries=[StateBoundary(1, 1e7, 0.0, phases=("l",), x_l=0.0)],
        dissolution=m["dis"],
    )
    fv.set_initial(1e7, 0.01, 0.0)
    min_s, max_it = np.inf, 0
    for dt in np.geomspace(1.0, 1e8, 33):
        r = fv.step(float(dt))
        if not r.converged:
            raise RuntimeError(f"MP-C3: {r.reason}")
        min_s = min(min_s, float(fv.s.x.array.min()))
        max_it = max(max_it, r.iterations)
    sg = float(fv.s.x.array[0])
    xl = float(fv.x.x.array[0])
    p = float(fv.p.x.array[0])
    x_eq = float(m["xl"].evaluate(np.array([p]), np.array([fv.T])).value[0])
    out = {
        "final_S_g": sg,
        "final_X": xl,
        "X_eq_final": x_eq,
        "min_S_g_on_accepted_steps": min_s,
        "max_newton": max_it,
        "criterion": "MP-C3: |S_g| ≤ 1e-10 at the end; S_g ≥ −1e-10 on every step; no failure",
    }
    out["passed"] = bool(abs(sg) <= 1e-10 and min_s >= -1e-10 and xl <= x_eq)
    return out


# ----------------------------------------------------------------------------- MP-C4
def mp_c4(n: int = 50) -> dict[str, Any]:
    """Exsolution on depressurisation: a 10 m column of brine with uniform X0 (undersaturated
    at the initial pressure) is depressurised at the top; gas must appear above the depth where
    X0 = X_eq(p_l + p_e) (Henry model, Brooks–Corey p_e, residual gas keeps it immobile)."""
    from geosimux.coupling.flow_models.compositional_fv import (
        Dissolution,
        FVRegion,
        PhaseFluid,
        StateBoundary,
        TwoPhaseFV,
    )

    height, g, rho, pe = 10.0, 9.81, 1000.0, 5e4
    hc = 1e-10  # X_eq = hc p
    # X0 = hc (p_l(z*) + p_e) with z* near mid-column after depressurisation: p_l(z*) = 5.95 MPa
    # (set-up corrected: the first values put z* below the column, gas everywhere, and the
    # interpolation clamped z* to the lowest cell centre)
    x0 = hc * 6e6
    p_top0, p_top1 = 12e6, 5.9e6
    msh = _column(n, height, 0.1, 1)
    ft = _facet_tags(msh, {1: lambda x: np.isclose(x[1], height)})
    law = BrooksCorey(pe, 2.0, 0.1, 0.05)
    fv = TwoPhaseFV(
        msh,
        [FVRegion((1e-13, 1e-13), 0.2, law)],
        PhaseFluid(LinearisedDensity(rho, 2e9, 0.0, 1e7, 293.15), Constant(1e-3)),
        PhaseFluid(Constant(100.0), Constant(2e-5)),
        facet_tags=ft,
        gravity=(0.0, -g),
        boundaries=[
            StateBoundary(1, lambda t: p_top1 if t > 0 else p_top0, 0.0, phases=("l",), x_l=x0)
        ],
        dissolution=Dissolution(henry(hc), Constant(0.0)),
    )
    fv.set_initial(lambda x: p_top0 + rho * g * (height - x[1]), 0.0, x0)
    fv.run(2e5, 1e2, growth=1.5, dt_max=2e4)
    z, sg = _gather_sorted(fv, "s_g", 1)
    _, pl = _gather_sorted(fv, "p_l", 1)
    gas = z[sg > 1e-12]
    # analytical: X0 = hc (p_l(z*) + p_e) with the final (hydrostatic) liquid pressure
    p_star = x0 / hc - pe
    if not pl.min() < p_star < pl.max():
        raise RuntimeError("MP-C4 set-up: z* outside the column")
    zstar = float(np.interp(p_star, pl[::-1], z[::-1]))
    lowest_gas = float(gas.min()) if gas.size else float("nan")
    h = height / n
    offset = (lowest_gas - zstar) / h
    out: dict[str, Any] = {
        "z_star_analytical": zstar,
        "lowest_gas_cell_centre": lowest_gas,
        "offset_cells": offset,
        "max_S_g": float(sg.max()),
        "criterion": "MP-C4: lowest gas cell within one cell of z*",
    }
    out["passed"] = bool(gas.size and abs(offset) <= 1.0)
    return out


# ----------------------------------------------------------------------------- MP-C5
def _c5_run(n: int, t_end: float) -> tuple[np.ndarray, np.ndarray, float]:
    from geosimux.coupling.flow_models.compositional_fv import (
        ComponentFluxBoundary,
        Dissolution,
        FVRegion,
        PhaseFluid,
        StateBoundary,
        TwoPhaseFV,
    )

    length, q = 1.0, 1e-5 * 100.0
    msh = _column(n, length, 0.01, 0)
    ft = _facet_tags(
        msh, {1: lambda x: np.isclose(x[0], 0.0), 2: lambda x: np.isclose(x[0], length)}
    )
    fv = TwoPhaseFV(
        msh,
        [FVRegion((1e-12, 1e-12), 0.2, BrooksCorey(1e4, 2.0, 0.1, 0.0))],
        PhaseFluid(LinearisedDensity(1000.0, 2e9, 0.0, 1e7, 293.15), Constant(1e-3)),
        PhaseFluid(Constant(100.0), Constant(5e-5)),
        facet_tags=ft,
        boundaries=[ComponentFluxBoundary(1, "c", q), StateBoundary(2, 1e7, 0.0, phases=("l",))],
        dissolution=Dissolution(henry(4e-9), linear_y(1e-3, 0.0), diffusivity=1e-9),
    )
    fv.set_initial(1e7, 0.0, 0.0)
    bal = _ComponentBalance(fv)
    fv.run(t_end, 20.0 * length / n / 0.01 * 0.1, callback=bal, growth=1.2, dt_max=t_end / 50)
    x, sg = _gather_sorted(fv, "s_g", 0)
    return x, sg, bal.worst


def mp_c5(ns: tuple[int, ...] = (50, 100, 200, 400), t_end: float = 6e3) -> dict[str, Any]:
    """1D CO₂ injection into brine with dissolution: self-convergence of S_g and conservation
    per component."""
    runs = [_c5_run(n, t_end) for n in ns]
    diffs = []
    for (_xa, sa, _), (_xb, sb, _) in itertools.pairwise(runs):
        fine_on_coarse = 0.5 * (sb[0::2] + sb[1::2])  # cell averages of the refined solution
        diffs.append(float(np.sqrt(np.sum((sa - fine_on_coarse) ** 2) / sa.size)))
    order = float(np.log2(diffs[-2] / diffs[-1])) if len(diffs) >= 2 else float("nan")
    worst = max(r[2] for r in runs)
    return {
        "self_differences_L2": diffs,
        "order": order,
        "MP-B7_worst_per_component": worst,
        "max_S_g_finest": float(runs[-1][1].max()),
        "criterion": "MP-C5: self-convergence order ≥ 0.5; conservation ≤ 1e-10",
        "passed": bool(order >= 0.5 and worst <= 1e-10),
    }


# ----------------------------------------------------------------------------- MP-C6
def mp_c6() -> dict[str, Any]:
    """Land trapping at a material point and history rollback in the flow model."""
    from geosimux.multiphase.hysteresis import (
        free_saturation,
        imbibition_krg,
        land_constant,
        trapped_saturation,
    )

    law = BrooksCorey(1e4, 2.0, 0.2, 0.0)
    c = land_constant(0.3, 1.0 - law.s_lr)
    smax = np.linspace(0.05, 0.8, 16)
    sgt = trapped_saturation(smax, c)
    land_err = float(np.max(np.abs(1.0 / sgt - 1.0 / smax - c)))
    # S_gf: S_gf(S_gt) = 0, S_gf(S_g^max) = S_g^max; inverse: S_g = S_gt + S_gf²/(S_gf + 1/C)
    ends = []
    inv = 0.0
    below = True
    for smx, st in zip(smax, sgt, strict=True):
        f0, _ = free_saturation(np.array([st]), np.array([smx]), c)
        f1, _ = free_saturation(np.array([smx]), np.array([smx]), c)
        ends.append(max(abs(float(f0[0])), abs(float(f1[0]) - smx)))
        sg = np.linspace(st, smx, 41)
        sf, _ = free_saturation(sg, np.full_like(sg, smx), c)
        inv = max(inv, float(np.max(np.abs(st + sf * sf / (sf + 1.0 / c) - sg))))
        kr_i, _ = imbibition_krg(law, sg, np.full_like(sg, smx), c)
        kr_d = law.relperm_gas(1.0 - sg)[0]
        below = below and bool(np.all(kr_i <= kr_d + 1e-15))
    # loop closure: imbibition to S_gt and back reaches the drainage curve at S_g^max
    sm = 0.6  # turning point of the loop
    kr_back, _ = imbibition_krg(law, np.array([sm]), np.array([sm]), c)
    closure = float(abs(kr_back[0] - law.relperm_gas(np.array([1.0 - sm]))[0][0]))
    # derivative vs central differences on the scanning path
    sg = np.linspace(trapped_saturation(sm, c) + 0.01, sm - 0.01, 9)
    _k, dk = imbibition_krg(law, sg, np.full_like(sg, sm), c)
    h = 1e-7
    kp, _ = imbibition_krg(law, sg + h, np.full_like(sg, sm), c)
    km, _ = imbibition_krg(law, sg - h, np.full_like(sg, sm), c)
    d_err = float(np.max(np.abs(dk - (kp - km) / (2 * h)) / np.maximum(np.abs(dk), 1e-12)))
    rollback = _c6_rollback()
    out = {
        "land_relation_err": land_err,
        "free_saturation_ends_err": float(max(ends)),
        "free_saturation_inverse_err": inv,
        "imbibition_below_drainage": below,
        "loop_closure_err": closure,
        "derivative_rel_err": d_err,
        "rollback": rollback,
        "criterion": "MP-C6: Land, S_gf ends and inverse ≤ 1e-14 (× scale); k_rg^imb ≤ k_rg^dr; "
        "closure ≤ 1e-14; S_g^max unchanged by a rejected step",
    }
    out["passed"] = bool(
        land_err <= 1e-12
        and max(ends) <= 1e-14
        and inv <= 1e-13
        and below
        and closure <= 1e-14
        and d_err <= 1e-6
        and rollback["unchanged_after_rejection"]
    )
    return out


def _c6_rollback() -> dict[str, Any]:
    """A rejected step (forced by an iteration limit of 1) must leave S_g^max unchanged."""
    from geosimux.coupling.flow_models.compositional_fv import FVRegion, Trapping

    fv = _small_case(4)
    for r in fv.regions:
        r.trapping = Trapping(0.25)
    fv.set_initial(lambda x: 1e7 - 9.81e3 * (x[1] - 0.5), 0.1)
    for _ in range(3):
        fv.step(2e4)
    before = fv.sg_max.x.array.copy()
    limit = fv.newton.max_iterations
    fv.newton.max_iterations = 1
    r = fv.step(2e4)
    fv.newton.max_iterations = limit
    _ = FVRegion
    return {
        "step_rejected": not r.converged,
        "unchanged_after_rejection": bool(
            (not r.converged) and np.array_equal(before, fv.sg_max.x.array)
        ),
    }


# ----------------------------------------------------------------------------- MP-C7
def mp_c7() -> dict[str, Any]:
    """Taylor test of the compositional residual (Henry + linear Y, diffusion, trapping),
    TPFA and MPFA (sheared, rotated K), rigid and with mechanics."""
    from geosimux.coupling.flow_models.compositional_fv import Dissolution, Trapping
    from geosimux.verification import multiphase_benchmarks as mb

    dis = Dissolution(henry(3e-9), linear_y(1e-3, 2e-11), diffusivity=1e-9, x_ref=0.03)
    out: dict[str, Any] = {}
    for label, kw in (
        ("tpfa", {"flux_scheme": "tpfa"}),
        ("mpfa_sheared", {"flux_scheme": "mpfa", "shear": True, "rotated": True}),
    ):
        for mech in (False, True):
            fv = mb._small_case(4, mech=mech, dissolution=dis, x_boundary=0.01, **kw)
            for r in fv.regions:
                r.trapping = Trapping(0.25)
            out[f"{label}_{'mech' if mech else 'rigid'}"] = _taylor(fv, mech)
    out["criterion"] = "MP-C7: remainder order ≥ 1.9 for every block"
    out["passed"] = bool(
        all(
            min(min(o) for o in v["orders"].values()) >= 1.9
            for k, v in out.items()
            if isinstance(v, dict)
        )
    )
    return out


def _taylor(fv: Any, mech: bool) -> dict[str, Any]:
    rng = np.random.default_rng(11)
    fv.set_initial(
        lambda x: 1e7 + 2e5 * np.sin(2 * x[0]) * np.cos(3 * x[1]) - 1e4 * x[1],
        lambda x: 0.3 + 0.15 * np.sin(1.7 * x[0] + 0.5) * np.cos(2.3 * x[1]),
        0.0,
    )
    n0 = fv.V0.dofmap.index_map.size_local
    # both branches of the equilibrium condition, away from the min-kink: even cells on the
    # X branch ((X_eq − X)/X_ref = 0.3 S_g < S_g), odd cells on the S_g branch (X = X_eq/2, so
    # (X_eq − X)/X_ref ≈ 0.5 > S_g). Set-up revised after the first run, which had all cells on
    # the linear S_g branch (equilibrium remainders at round-off). S_g^max above S_g: imbibition.
    fv.update_properties()
    xeq = fv._bg._entries["x_eq"].value.x.array
    sg = fv.s.x.array
    even = (np.arange(xeq.size) % 2) == 0
    xref = fv.comp.x_ref
    fv.x.x.array[:] = np.where(even, xeq - 0.3 * sg * xref, 0.5 * xeq)
    fv.sg_max.x.array[:] = fv.s.x.array + 0.2
    fv.dt.value = 1e5
    fv.t_src.value = 1e5
    fv._boundary_state(1e5)
    fv._mechanics_state(1e5)
    sizes = [n0, n0, n0]
    if mech:
        sizes.append(fv.Vu.dofmap.index_map.size_local * fv.Vu.dofmap.bs)
        fv.u.interpolate(lambda x: np.vstack([1e-5 * np.sin(x[0]) * x[1], -2e-5 * x[1] ** 2]))
        fv.u.x.scatter_forward()
    base = [f.x.array.copy() for f in fv.unknowns]

    def residual(delta: list[np.ndarray]) -> np.ndarray:
        for f, b0, d in zip(fv.unknowns, base, delta, strict=True):
            f.x.array[: d.size] = b0[: d.size] + d
            f.x.scatter_forward()
        fv.update_properties(clamp=False)
        b = fv.assemble_residual()
        out = b.getArray(readonly=True).copy()
        b.destroy()
        return out

    r0 = residual([np.zeros(m) for m in sizes])
    A = fv.assemble_jacobian(with_bcs=False)
    scales = [1e4, 0.02, 1e-4, 1e-5][: len(sizes)]
    dirs = [rng.uniform(-1, 1, m) * sc for m, sc in zip(sizes, scales, strict=True)]
    v = A.createVecRight()
    v.setArray(np.concatenate(dirs))
    jv = A.createVecLeft()
    A.mult(v, jv)
    jd = jv.getArray(readonly=True).copy()
    eps = [1e-1 / 2**i for i in range(6)]
    offs = np.concatenate([[0], np.cumsum(sizes)])
    names = ["brine", "gas_component", "equilibrium", "momentum"][: len(sizes)]
    rem: dict[str, list[float]] = {k: [] for k in names}
    for e in eps:
        diff = residual([e * d for d in dirs]) - r0 - e * jd
        for i, k in enumerate(names):
            rem[k].append(float(np.linalg.norm(diff[offs[i] : offs[i + 1]])))
    residual([np.zeros(m) for m in sizes])
    orders = {
        k: [float(np.log2(r[i] / r[i + 1])) for i in range(len(r) - 1) if r[i + 1] > 0.0]
        for k, r in rem.items()
    }
    return {"remainder": rem, "orders": orders}


# ----------------------------------------------------------------------------- MP-C8
def c8_dump(path: Path, mirror: bool = False, n: int = 6, steps: int = 4) -> None:
    from mpi4py import MPI

    from geosimux.coupling.flow_models.compositional_fv import Dissolution

    dis = Dissolution(henry(3e-9), linear_y(1e-3, 2e-11), diffusivity=1e-9)
    fv = _small_case(
        n,
        mirror=mirror,
        shear=True,
        rotated=True,
        flux_scheme="mpfa",
        dissolution=dis,
        x_boundary=0.0,
    )

    # initial liquid at the equilibrium of its pressure (consistent initial state; from X = 0
    # the first fixed step needs 26 Newton iterations, one above the limit)
    def p0(x: np.ndarray) -> np.ndarray:
        return 1e7 - 9.81e3 * (x[1] - 0.5)

    fv.set_initial(p0, 0.1, lambda x: 3e-9 * p0(x))
    # ramped steps (post hoc after the Docker batch F–H): the original first fixed
    # step of 2e4 s needed 22–23 Newton iterations here and did not converge in the Docker
    # environment of record (iteration limit, then a non-finite update with 40 allowed); the
    # ramp needs ≤ 11. ``steps`` is kept for the call signature.
    del steps
    for dt in (1e3, 2e3, 4e3, 8e3, 1.6e4, 2e4, 2e4, 2e4):
        r = fv.step(dt)
        if not r.converged:
            raise RuntimeError(f"MP-C8 step failed: {r.reason}")
    n0 = fv.V0.dofmap.index_map.size_local
    cv = fv.cell_values()
    cv["x_l"] = fv.x.x.array[:n0].copy()
    parts = MPI.COMM_WORLD.gather(cv, root=0)
    if MPI.COMM_WORLD.rank == 0 and parts is not None:
        x = np.concatenate([q["x"] for q in parts])
        arrs = {k: np.concatenate([q[k] for q in parts]) for k in ("p_l", "s_g", "x_l")}
        if mirror:
            x = x.copy()
            x[:, 0] = 2.0 - x[:, 0]
        o = np.lexsort((x[:, 0].round(9), x[:, 1].round(9)))
        np.savez(path, x=x[o], p_l=arrs["p_l"][o], s_g=arrs["s_g"][o], x_l=arrs["x_l"][o])


def mp_c8(workdir: Path = Path("build") / "compositional") -> dict[str, Any]:
    import shutil
    import subprocess
    import sys

    workdir.mkdir(parents=True, exist_ok=True)
    files = {k: workdir / f"c8_{k}.npz" for k in ("serial", "mirror", "mpi2")}
    c8_dump(files["serial"])
    c8_dump(files["mirror"], mirror=True)
    ref = np.load(files["serial"])

    def diff(o: Any) -> float:
        assert np.allclose(o["x"], ref["x"], atol=1e-12)
        return max(
            float(np.max(np.abs(o["p_l"] - ref["p_l"])) / np.max(np.abs(ref["p_l"]))),
            float(np.max(np.abs(o["s_g"] - ref["s_g"]))),
            float(np.max(np.abs(o["x_l"] - ref["x_l"]))),
        )

    out: dict[str, Any] = {
        "criterion": "MP-C8: ≤ 1e-10 relative",
        "mirror": diff(np.load(files["mirror"])),
    }
    mpiexec = shutil.which("mpiexec")
    if mpiexec is None:
        out["mpi2"] = None
    else:
        cmd = [
            mpiexec,
            "-n",
            "2",
            sys.executable,
            "-m",
            "geosimux.verification.compositional_benchmarks",
            "c8-dump",
            str(files["mpi2"]),
        ]
        subprocess.run(cmd, check=True, timeout=1800)
        out["mpi2"] = diff(np.load(files["mpi2"]))
    out["passed"] = bool(
        out["mirror"] <= 1e-10 and out["mpi2"] is not None and out["mpi2"] <= 1e-10
    )
    return out


# ----------------------------------------------------------------------------- driver
def run_all(only: list[str] | None = None) -> dict[str, Any]:
    runs: dict[str, Callable[[], dict[str, Any]]] = {
        "MP-C0": mp_c0,
        "MP-C1": mp_c1,
        "MP-C2": mp_c2,
        "MP-C3": mp_c3,
        "MP-C4": mp_c4,
        "MP-C5": mp_c5,
        "MP-C6": mp_c6,
        "MP-C7": mp_c7,
        "MP-C8": mp_c8,
    }
    names = only if only else list(runs)
    out = {}
    for nm in names:
        t0 = time.perf_counter()
        out[nm] = runs[nm]()
        out[nm]["seconds"] = time.perf_counter() - t0
    return out


def main(argv: list[str] | None = None) -> int:
    import sys

    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "c8-dump":
        c8_dump(Path(argv[1]))
        return 0
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--only", default="")
    args = ap.parse_args(argv)
    only = [n.strip() for n in args.only.split(",") if n.strip()] or None
    res = run_all(only)
    for k, v in res.items():
        print(k, "passed" if v.get("passed", True) else "FAILED", flush=True)
    if args.out:
        args.out.mkdir(parents=True, exist_ok=True)
        name = "MP-C.json" if not only else "MP-C_" + "_".join(only) + ".json"
        (args.out / name).write_text(
            json.dumps(res, indent=1, ensure_ascii=False, default=float) + "\n", encoding="utf-8"
        )
    return 0 if all(v.get("passed", True) for v in res.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
