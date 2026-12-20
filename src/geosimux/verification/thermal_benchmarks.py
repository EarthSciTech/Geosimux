"""Stage D benchmarks: non-isothermal compositional flow with poromechanics.

MP-D0 isothermal limit vs Stage C; MP-D1 conduction (erfc) and steady advection–conduction;
MP-D2 closed-cell gas injection vs a 0D solution; MP-D3 thermal stress with a DG0 temperature
(manufactured); MP-D4 heated closed cell with phase change vs a 0D solution; MP-D5 energy
conservation; MP-D6 Taylor test with T; MP-D7 consistency bounds (reported).

Run: ``python -m geosimux.verification.thermal_benchmarks [--only MP-D1,...] --out <dir>``.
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

from geosimux.fluids.properties import Constant, FunctionProperty
from geosimux.multiphase import BrooksCorey
from geosimux.verification.multiphase_benchmarks import (
    _Balance,
    _column,
    _facet_tags,
    _fit_order,
    _gather_sorted,
    _small_case,
)

T_R = 293.15


def linear_enthalpy(c: float, h0: float = 0.0, dp: float = 0.0) -> FunctionProperty:
    """h = h0 + c (T − T_R) + dp · p (test model; complex-safe)."""
    return FunctionProperty(lambda p, t: h0 + c * (t - T_R) + dp * p, "test enthalpy", "J/kg")


def _thermal(
    regions: list[tuple[float, float, float]],
    h_water: Any,
    h_gas: Any,
    h_vapour: Any,
    h_dissolution: Any = None,
    **kw: Any,
) -> Any:
    from geosimux.coupling.flow_models.compositional_fv import Thermal, ThermalRegion

    return Thermal(
        [ThermalRegion(*r) for r in regions], h_water, h_gas, h_vapour, h_dissolution, **kw
    )


def _test_enthalpies() -> dict[str, Any]:
    return {
        "h_water": linear_enthalpy(4180.0),
        "h_gas": linear_enthalpy(850.0, 4.0e5),
        "h_vapour": linear_enthalpy(1900.0, 2.54e6),
    }


class _EnergyBalance(_Balance):
    """MP-D5: |ΔE − Δt (inflow − outflow)| per step relative to max(E, injected energy), for
    every key (components as in MP-B7, and energy). "Injected" counts the gross inflow through
    the boundary facets (Σ_f max(−F_f, 0) Δt plus prescribed inflow rates), not the net inflow:
    in a flow-through column at steady state the net inflow is zero while the energy passing
    through a step is ≫ E (interpretation fixed before the recorded run)."""

    def __call__(self, fv: Any, _r: Any) -> None:
        from mpi4py import MPI

        _, faces, _ = fv._comp_assemble(jacobian=False)
        dt = fv.t - self.t
        out = fv.boundary_outflow()
        for k, f in faces.items():
            ufl_part = out.get(k, 0.0) - float(
                fv.msh.comm.allreduce(float(f.sum()), op=MPI.SUM)
            )  # prescribed rates (UFL forms): negative when injecting
            gross = float(fv.msh.comm.allreduce(float(np.maximum(-f, 0.0).sum()), op=MPI.SUM))
            self.injected[k] += (gross + max(-ufl_part, 0.0)) * dt
        m = fv.masses()
        for k in m:
            o = out.get(k, 0.0)
            err = abs(m[k] - self.prev[k] + dt * o)
            ref = max(abs(m[k]), self.injected[k], 1e-300)
            self.worst = max(self.worst, err / ref)
        self.prev, self.t = m, fv.t


# ============================================================================== MP-D0
def mp_d0() -> dict[str, Any]:
    """Thermal mode with T-independent properties and (ρc)_s = 1e20 J/(m³ K), t_ref = T_0:
    the energy balance is met with T = T_0 to round-off and the flow rows must equal Stage C
    (set-up choice: with compressible phases the fluid energy changes with p, so T
    can only stay at T_0 when the solid heat capacity dominates)."""
    from geosimux.coupling.flow_models.compositional_fv import Dissolution, PhaseFluid
    from geosimux.verification.compositional_benchmarks import henry, linear_y

    t0 = 293.15
    props = {
        "liquid": PhaseFluid(
            FunctionProperty(lambda p, t: 1000.0 * (1.0 + (p - 1e7) / 2e9) + 0.0 * t, "rho_l"),
            Constant(1e-3),
        ),
        "gas": PhaseFluid(
            FunctionProperty(lambda p, t: p * 0.044 / (8.314462618 * t0) + 0.0 * t, "rho_g"),
            Constant(2e-5),
        ),
    }
    out: dict[str, Any] = {}
    for label, kw in (
        ("tpfa", {"flux_scheme": "tpfa"}),
        ("mpfa_sheared", {"flux_scheme": "mpfa", "shear": True, "rotated": True}),
    ):
        res = []
        for thermal in (False, True):
            dis = Dissolution(henry(3e-9), linear_y(1e-3, 2e-11), diffusivity=1e-9)
            th = (
                _thermal([(1e10, 1e10, 2.0)] * 2, **_test_enthalpies(), t_ref=t0)
                if thermal
                else None
            )
            fv = _small_case(3, dissolution=dis, thermal=th, properties=props, **kw)
            fv.set_initial(lambda x: 1e7 - 9.81e3 * (x[1] - 0.5), 0.1, 0.0)
            for _ in range(3):
                r = fv.step(2e4)
                if not r.converged:
                    raise RuntimeError(f"MP-D0 {label}: {r.reason}")
            res.append(fv.cell_values())
        a, b = res
        out[label] = {
            "p_rel": float(np.abs(a["p_l"] - b["p_l"]).max() / np.abs(a["p_l"]).max()),
            "S_g": float(np.abs(a["s_g"] - b["s_g"]).max()),
            "X": float(np.abs(a["x_l"] - b["x_l"]).max()),
            "T_minus_T0": float(np.abs(b["T"] - t0).max()),
        }
    out["criterion"] = "MP-D0: p_l (relative), S_g, X ≤ 1e-10; |T − T_0| ≤ 1e-10 K"
    out["passed"] = bool(
        all(
            v["p_rel"] <= 1e-10 and v["S_g"] <= 1e-10 and v["X"] <= 1e-10
            and v["T_minus_T0"] <= 1e-10
            for k, v in out.items()
            if isinstance(v, dict)
        )
    )  # fmt: skip
    return out


# ============================================================================== MP-D1
_D1 = {"phi": 0.2, "rho_l": 1000.0, "c_w": 4180.0, "rho_s": 2650.0, "c_s": 900.0,
       "lam_s": 2.5, "lam_l": 0.6, "k": 1e-13, "mu": 1e-3}  # fmt: skip


def _d1_model(n: int, boundaries: list[Any], length: float = 1.0) -> Any:
    from geosimux.coupling.flow_models.compositional_fv import (
        Dissolution,
        FVRegion,
        PhaseFluid,
        TwoPhaseFV,
    )

    c = _D1
    msh = _column(n, length, 0.01, 0)
    ft = _facet_tags(
        msh, {1: lambda x: np.isclose(x[0], 0.0), 2: lambda x: np.isclose(x[0], length)}
    )
    # x_eq > X keeps the equilibrium condition on the S_g = 0 branch (no gas, as MP-C1)
    dis = Dissolution(Constant(0.05), Constant(0.0))
    th = _thermal(
        [(c["rho_s"], c["c_s"], c["lam_s"])],
        linear_enthalpy(c["c_w"]),
        linear_enthalpy(850.0, 4.0e5),
        linear_enthalpy(1900.0, 2.54e6),
        lambda_l=c["lam_l"],
    )
    return TwoPhaseFV(
        msh,
        [FVRegion((c["k"], c["k"]), c["phi"], BrooksCorey(1e4, 2.0, 0.1, 0.0))],
        PhaseFluid(Constant(c["rho_l"]), Constant(c["mu"])),
        PhaseFluid(Constant(100.0), Constant(2e-5)),
        facet_tags=ft,
        boundaries=boundaries,
        dissolution=dis,
        thermal=th,
        temperature=323.15,
    )


def _d1_props() -> tuple[float, float]:
    c = _D1
    lam = (1 - c["phi"]) * c["lam_s"] + c["phi"] * c["lam_l"]
    rc = (1 - c["phi"]) * c["rho_s"] * c["c_s"] + c["phi"] * c["rho_l"] * c["c_w"]
    return lam, rc


def _d1a_run(n: int, t_end: float = 1.2e4, dtemp: float = 20.0) -> float:
    from scipy.special import erfc

    from geosimux.coupling.flow_models.compositional_fv import StateBoundary

    t0 = 323.15
    fv = _d1_model(n, [StateBoundary(1, 1e7, 0.0, phases=("l",), temperature=t0 + dtemp)])
    fv.set_initial(1e7, 0.0, 0.0)
    lam, rc = _d1_props()
    kappa = lam / rc
    h = 1.0 / n
    steps = int(np.ceil(t_end / (0.5 * h * h / kappa)))
    for _ in range(steps):
        r = fv.step(t_end / steps)
        if not r.converged:
            raise RuntimeError(f"MP-D1a n = {n}: {r.reason}")
    xs, temp = _gather_sorted(fv, "T", 0)
    ref = dtemp * erfc(xs / (2.0 * np.sqrt(kappa * t_end)))
    return float(np.sqrt(np.sum((temp - t0 - ref) ** 2) / np.sum(ref**2)))


def _d1b_run(n: int, peclet: float = 1.0, balance: bool = False) -> tuple[float, float]:
    from geosimux.coupling.flow_models.compositional_fv import StateBoundary

    c = _D1
    t_in, t_out, p_out = 343.15, 323.15, 1e7
    lam, _ = _d1_props()
    v = peclet * lam / (c["rho_l"] * c["c_w"] * 1.0)
    p_in = p_out + v * c["mu"] / c["k"] * 1.0
    fv = _d1_model(
        n,
        [
            StateBoundary(1, p_in, 0.0, phases=("l",), temperature=t_in),
            StateBoundary(2, p_out, 0.0, phases=("l",), temperature=t_out),
        ],
    )
    fv.set_initial(lambda x: p_in + (p_out - p_in) * x[0], 0.0, 0.0, t_out)
    bal = _EnergyBalance(fv)
    # Δt up to 1e7 s, then 20 steps of 1e7 s (total ≈ 2e8 s ≫ L²/κ ≈ 1.3e6 s, L/v ≈ 2e6 s):
    # steady to round-off. Revised twice after failures: with 1e9 s (trial, N = 25)
    # and 1e8 s (recorded run, N = 400: step 4.6e7 s) the scaled residual's floor, which grows
    # ∝ Δt, exceeded the fixed stagnation bound r_floor = 1e-8
    for dt in list(np.geomspace(1e2, 1e7, 16)) + [1e7] * 20:
        r = fv.step(float(dt))
        if not r.converged:
            raise RuntimeError(f"MP-D1b n = {n}: {r.reason}")
        if balance:
            bal(fv, r)
    xs, temp = _gather_sorted(fv, "T", 0)
    ref = t_out + (t_in - t_out) * (1.0 - np.expm1(peclet * xs) / np.expm1(peclet))
    # T(0) = T_in, T(1) = T_out: the profile is 1 − (e^{Pe x} − 1)/(e^{Pe} − 1) of the difference
    err = float(np.sqrt(np.sum((temp - ref) ** 2) / np.sum((ref - t_out) ** 2)))
    return err, bal.worst


def mp_d1(ns: tuple[int, ...] = (50, 100, 200, 400)) -> dict[str, Any]:
    """(a) conduction into a liquid-saturated column vs T₀ + ΔT erfc(x/(2√(κt))), Δt ∝ h²;
    (b) steady advection–conduction (Péclet number 1, fixed before the first run) vs the
    exponential profile, upwind enthalpy."""
    ea = [_d1a_run(n) for n in ns]
    eb = [_d1b_run(n)[0] for n in ns]
    h = [1.0 / n for n in ns]
    oa, ob = _fit_order(h, ea), _fit_order(h, eb)
    out = {
        "a_rows": [{"n": n, "L2_rel": e} for n, e in zip(ns, ea, strict=True)],
        "a_order": oa,
        "b_rows": [{"n": n, "L2_rel": e} for n, e in zip(ns, eb, strict=True)],
        "b_order": ob,
        "criterion": "MP-D1: (a) L2 ≤ 1e-3 at N = 400, order ≥ 1.8; (b) L2 ≤ 1e-3 at N = 400, "
        "order ≥ 0.9",
    }
    out["passed"] = bool(
        ns[-1] >= 400 and ea[-1] <= 1e-3 and oa >= 1.8 and eb[-1] <= 1e-3 and ob >= 0.9
    )
    return out


# ============================================================================== MP-D2/D4
def _co2_thermal_models(m_s: float = 1.0) -> dict[str, Any]:
    from geosimux.fluids.catalogue import VapourEnthalpy, gas_phase, liquid_water
    from geosimux.fluids.equilibrium import SpycherPruessCO2, VantHoffDissolutionEnthalpy
    from geosimux.verification.compositional_benchmarks import _co2_models

    m = _co2_models(m_s)
    m["h_water"] = liquid_water().enthalpy
    m["h_gas"] = gas_phase("CO2").enthalpy
    m["h_vapour"] = VapourEnthalpy()
    m["h_dis"] = VantHoffDissolutionEnthalpy(SpycherPruessCO2(m_s))
    return m


_CELL = {"phi": 0.2, "rho_s": 2650.0, "c_s": 900.0, "lam_s": 2.5}


def _closed_thermal_cell(
    s0: float, p0: float, t0: float, boundaries: list[Any], m: dict[str, Any]
) -> Any:
    from dolfinx import mesh
    from mpi4py import MPI

    from geosimux.coupling.flow_models.compositional_fv import FVRegion, TwoPhaseFV

    msh = mesh.create_rectangle(
        MPI.COMM_WORLD, [[0, 0], [1, 1]], [1, 1], mesh.CellType.quadrilateral
    )
    ft = _facet_tags(msh, {1: lambda x: np.isclose(x[0], 0.0)})
    th = _thermal(
        [(_CELL["rho_s"], _CELL["c_s"], _CELL["lam_s"])],
        m["h_water"],
        m["h_gas"],
        m["h_vapour"],
        m["h_dis"],
    )
    fv = TwoPhaseFV(
        msh,
        [
            FVRegion(
                (1e-13, 1e-13), _CELL["phi"], BrooksCorey(1e4, 2.0, 0.1, 0.0), capillarity=False
            )
        ],
        m["liquid"],
        m["gas"],
        facet_tags=ft,
        temperature=t0,
        boundaries=boundaries,
        dissolution=m["dis"],
        thermal=th,
    )
    x_eq = float(m["xl"].evaluate(np.array([p0]), np.array([t0])).value[0])
    fv.set_initial(p0, s0, x_eq, t0)
    return fv


def _cell_totals(m: dict[str, Any], p: float, s: float, t: float) -> np.ndarray:
    """0D masses (b, c) and energy of the closed unit cell at equilibrium X = X_eq(p, T) with
    S_g > 0 (same models and expressions as the FV model, no capillarity)."""
    a, tt = np.array([p]), np.array([t])

    def ev(model: Any) -> float:
        return float(model.evaluate(a, tt).value[0])

    phi = _CELL["phi"]
    rl, rg = ev(m["liquid"].density), ev(m["gas"].density)
    xe, y = ev(m["xl"]), ev(m["yw"])
    hl = (1 - xe) * ev(m["h_water"]) + xe * (ev(m["h_gas"]) + ev(m["h_dis"]))
    hg = (1 - y) * ev(m["h_gas"]) + y * ev(m["h_vapour"])
    mb = phi * ((1 - s) * rl * (1 - xe) + s * rg * y)
    mc = phi * ((1 - s) * rl * xe + s * rg * (1 - y))
    e = (1 - phi) * _CELL["rho_s"] * _CELL["c_s"] * (t - T_R) + phi * (
        (1 - s) * (rl * hl - p) + s * (rg * hg - p)
    )
    return np.array([mb, mc, e])


def _gas_phase_co2(m: dict[str, Any], p: float, s: float, t: float) -> float:
    """CO₂ mass in the gas phase of the unit cell [kg]."""
    a, tt = np.array([p]), np.array([t])
    rg = float(m["gas"].density.evaluate(a, tt).value[0])
    y = float(m["yw"].evaluate(a, tt).value[0])
    return _CELL["phi"] * s * rg * (1.0 - y)


def _zero_d(m: dict[str, Any], target: np.ndarray, guess: tuple[float, float, float]) -> Any:
    from scipy.optimize import root

    scale = np.array([1e7, 1.0, 100.0])
    ref = np.abs(target)

    def f(z: np.ndarray) -> np.ndarray:
        p, s, t = z * scale
        return (_cell_totals(m, p, s, t) - target) / ref

    sol = root(f, np.asarray(guess) / scale, tol=1e-15, method="hybr")
    # converged when the scaled residual is at round-off (hybr's own flag reports "no
    # progress" once it is there)
    sol.res_max = float(np.max(np.abs(f(sol.x))))
    return sol


def _compare_0d(fv: Any, m: dict[str, Any], totals: np.ndarray) -> dict[str, float]:
    p, s = float(fv.p.x.array[0]), float(fv.s.x.array[0])
    t, x = float(fv.Tf.x.array[0]), float(fv.x.x.array[0])
    sol = _zero_d(m, totals, (p, s, t))
    p0, s0, t0 = sol.x * np.array([1e7, 1.0, 100.0])
    x0 = float(m["xl"].evaluate(np.array([p0]), np.array([t0])).value[0])
    return {
        "p": p, "S_g": s, "T": t, "X": x, "p_0d": float(p0), "S_0d": float(s0),
        "T_0d": float(t0), "X_0d": x0, "0d_converged": bool(sol.res_max <= 1e-12),
        "p_rel": abs(p - p0) / p0, "S_rel": abs(s - s0) / s0, "T_abs": abs(t - t0),
        "T_rel": abs(t - t0) / t0, "X_rel": abs(x - x0) / x0,
    }  # fmt: skip


def mp_d2(steps: int = 20, rate: float = 1e-5, t_end: float = 1e6) -> dict[str, Any]:
    """Rigid adiabatic closed cell (brine 1 mol/kg NaCl with CO₂ gas, S_g = 0.3, 10 MPa, 50 °C,
    at equilibrium) with CO₂ injected through one face at a fixed rate and enthalpy
    h_CO₂(10 MPa, 40 °C); compared at every step with the 0D solution of the totals
    m_b = const, m_c = m_c0 + ṁ t, E = E_0 + ṁ h_in t (backward Euler is exact for the constant
    rates, so the 0D integration is an algebraic solve per step)."""
    from geosimux.coupling.flow_models.compositional_fv import ComponentFluxBoundary

    m = _co2_thermal_models()
    h_in = float(m["h_gas"].evaluate(np.array([1e7]), np.array([313.15])).value[0])
    fv = _closed_thermal_cell(
        0.3, 1e7, 323.15, [ComponentFluxBoundary(1, "c", rate, enthalpy=h_in)], m
    )
    tot0 = fv.masses()
    totals = np.array([tot0["b"], tot0["c"], tot0["E"]])
    bal = _EnergyBalance(fv)
    worst_t, worst_cons, last = 0.0, 0.0, {}
    dt = t_end / steps
    for k in range(1, steps + 1):
        r = fv.step(dt)
        if not r.converged:
            raise RuntimeError(f"MP-D2: {r.reason}")
        bal(fv, r)
        target = totals + np.array([0.0, rate * k * dt, rate * h_in * k * dt])
        last = _compare_0d(fv, m, target)
        worst_t = max(worst_t, last["T_abs"])
        e = fv.masses()["E"]
        worst_cons = max(worst_cons, abs(e - target[2]) / max(abs(target[2]), rate * h_in * k * dt))
    out = {
        "final": last,
        "max_T_abs_vs_0d": worst_t,
        "energy_conservation": worst_cons,
        "balance_worst": bal.worst,
        "h_in": h_in,
        "criterion": "MP-D2: |T − T_0D| ≤ 1e-6 K at every step; energy conservation ≤ 1e-10",
    }
    out["passed"] = bool(
        worst_t <= 1e-6 and worst_cons <= 1e-10 and bal.worst <= 1e-10 and last["0d_converged"]
    )
    return out


def mp_d4(steps: int = 20, q: float = 50.0, t_end: float = 1e6) -> dict[str, Any]:
    """Rigid closed cell (brine with CO₂ gas, S_g = 0.1, 10 MPa, 50 °C, at equilibrium) heated
    through one face at q = 50 W/m²; dissolution/exsolution as T and p change; (p, S_g, X, T)
    compared at every step with the 0D solution of m_b, m_c = const, E = E_0 + q t."""
    from geosimux.coupling.flow_models.compositional_fv import HeatFluxBoundary

    m = _co2_thermal_models()
    fv = _closed_thermal_cell(0.1, 1e7, 323.15, [HeatFluxBoundary(1, q)], m)
    tot0 = fv.masses()
    totals = np.array([tot0["b"], tot0["c"], tot0["E"]])
    bal = _EnergyBalance(fv)
    worst = {"p_rel": 0.0, "S_rel": 0.0, "X_rel": 0.0, "T_rel": 0.0}
    all_0d = True
    rows = []
    dt = t_end / steps
    for k in range(1, steps + 1):
        r = fv.step(dt)
        if not r.converged:
            raise RuntimeError(f"MP-D4: {r.reason}")
        bal(fv, r)
        c = _compare_0d(fv, m, totals + np.array([0.0, 0.0, q * k * dt]))
        all_0d = all_0d and bool(c["0d_converged"])
        for key in worst:
            worst[key] = max(worst[key], c[key])
        rows.append({k2: c[k2] for k2 in ("p", "S_g", "X", "T")})
        rows[-1]["gas_phase_co2"] = _gas_phase_co2(m, c["p"], c["S_g"], c["T"])
    out = {
        "rows": rows,
        "worst": worst,
        "balance_worst": bal.worst,
        "gas_phase_co2_initial": _gas_phase_co2(m, 1e7, 0.1, 323.15),
        "dissolved_change": rows[-1]["X"]
        - float(m["xl"].evaluate(np.array([1e7]), np.array([323.15])).value[0]),
        "criterion": "MP-D4: (p, S_g, X, T) vs 0D ≤ 1e-8 relative at every step",
    }
    out["passed"] = bool(all(v <= 1e-8 for v in worst.values()) and all_0d)
    return out


# ============================================================================== MP-D3
def _d3_run(n: int) -> float:
    import ufl
    from dolfinx import fem, mesh
    from dolfinx.fem import petsc as fp
    from mpi4py import MPI
    from petsc4py import PETSc

    from geosimux.coupling.flow_models.compositional_fv import (
        DisplacementBC,
        Dissolution,
        FVRegion,
        PhaseFluid,
        Poromechanics,
        PoroRegion,
        TwoPhaseFV,
    )

    kb, g, alpha, t0, amp = 1e10, 6e9, 1e-5, 323.15, 10.0
    msh = mesh.create_unit_square(MPI.COMM_WORLD, n, n, mesh.CellType.quadrilateral)
    ft = _facet_tags(msh, {1: lambda x: np.isclose(x[0], 0.0) | np.isclose(x[0], 1.0)
                           | np.isclose(x[1], 0.0) | np.isclose(x[1], 1.0)})  # fmt: skip
    x = ufl.SpatialCoordinate(msh)
    pi_ = np.pi
    u_e = ufl.as_vector([1e-5 * ufl.sin(pi_ * x[0]) * ufl.sin(pi_ * x[1]),
                         -2e-5 * ufl.sin(2 * pi_ * x[0]) * ufl.sin(pi_ * x[1])])  # fmt: skip
    theta = amp * ufl.cos(1.3 * x[0] + 0.4) * ufl.sin(2.1 * x[1] + 0.3)

    def sig(u: Any, th: Any) -> Any:
        eps = ufl.sym(ufl.grad(u))
        lam = kb - 2.0 * g / 3.0
        i2 = ufl.Identity(2)
        return 2.0 * g * eps + lam * ufl.tr(eps) * i2 - 3.0 * kb * alpha * th * i2

    s_e = sig(u_e, theta)
    th = _thermal([(2650.0, 900.0, 0.0)], **_test_enthalpies(), lambda_l=0.0, lambda_g=0.0)
    fv = TwoPhaseFV(
        msh,
        [FVRegion((1e-13, 1e-13), 0.2, BrooksCorey(1e4, 2.0, 0.1, 0.0))],
        PhaseFluid(Constant(1000.0), Constant(1e-3)),
        PhaseFluid(Constant(100.0), Constant(2e-5)),
        facet_tags=ft,
        temperature=t0,
        dissolution=Dissolution(Constant(0.05), Constant(0.0)),
        thermal=th,
        mechanics=Poromechanics(
            [PoroRegion(kb, g, 1.0, 1e10, thermal_expansion=alpha)],
            [DisplacementBC(1, 0), DisplacementBC(1, 1)],
        ),
        body_force=lambda xx, t: -ufl.div(s_e),
    )
    fv.set_initial(1e7, 0.0, 0.0, lambda xx: t0 + amp * np.cos(1.3 * xx[0] + 0.4)
                   * np.sin(2.1 * xx[1] + 0.3))  # fmt: skip
    fv.T_0.x.array[:] = t0  # thermal-strain reference T_0 uniform, T = T_0 + θ_h (DG0)
    fv.T_0.x.scatter_forward()
    fv._mechanics_state(0.0)
    # the momentum balance alone (the temperature is prescribed: MP-D3 tests the thermal-strain
    # term with a DG0 temperature; set-up choice)
    fv.u.x.array[:] = 0.0
    a = fem.form(ufl.derivative(fv._R_u, fv.u))
    L = fem.form(-fv._R_u)
    A = fp.assemble_matrix(a, bcs=fv._bcs)
    A.assemble()
    b: Any = fp.assemble_vector(L)  # typed Any: petsc4py stub versions differ (Docker E3)
    fp.apply_lifting(b, [a], bcs=[fv._bcs])
    b.ghostUpdate(addv=PETSc.InsertMode.ADD, mode=PETSc.ScatterMode.REVERSE)
    fp.set_bc(b, fv._bcs)
    ksp = PETSc.KSP().create(msh.comm)
    ksp.setOperators(A)
    ksp.setType("preonly")
    ksp.getPC().setType("lu")
    du = b.duplicate()
    ksp.solve(b, du)
    fv.u.x.array[: du.getLocalSize()] = du.getArray()
    fv.u.x.scatter_forward()
    err = fem.assemble_scalar(fem.form(ufl.inner(fv.sigma - s_e, fv.sigma - s_e) * ufl.dx))
    ref = fem.assemble_scalar(fem.form(ufl.inner(s_e, s_e) * ufl.dx))
    e2 = msh.comm.allreduce(err, op=MPI.SUM)
    r2 = msh.comm.allreduce(ref, op=MPI.SUM)
    for o in (ksp, A, b, du):
        o.destroy()
    return float(np.sqrt(e2 / r2))


def mp_d3(ns: tuple[int, ...] = (8, 16, 32, 64)) -> dict[str, Any]:
    """Thermal stress with a DG0 temperature: clamped unit square, manufactured u (P2) and a
    smooth θ; the temperature enters as its DG0 interpolation, so the stress error is O(h)."""
    errs = [_d3_run(n) for n in ns]
    order = _fit_order([1.0 / n for n in ns], errs)
    return {
        "rows": [{"n": n, "L2_rel_stress": e} for n, e in zip(ns, errs, strict=True)],
        "order": order,
        "criterion": "MP-D3: stress error decreasing, order ≥ 0.9",
        "passed": bool(all(b < a for a, b in itertools_pairs(errs)) and order >= 0.9),
    }


def itertools_pairs(v: list[float]) -> list[tuple[float, float]]:
    return list(itertools.pairwise(v))


# ============================================================================== MP-D5
def mp_d5() -> dict[str, Any]:
    """Energy (and component) conservation per accepted step in MP-D1 b (N = 100), MP-D2 and
    MP-D4: |ΔE − Δt (inflow − outflow)| / max(E, injected)."""
    _, b1 = _d1b_run(100, balance=True)
    d2 = mp_d2(steps=10)
    d4 = mp_d4(steps=10)
    out = {
        "D1b": b1,
        "D2": d2["balance_worst"],
        "D4": d4["balance_worst"],
        "criterion": "MP-D5: ≤ 1e-10 of max(E, injected energy)",
    }
    out["passed"] = bool(max(b1, d2["balance_worst"], d4["balance_worst"]) <= 1e-10)
    return out


# ============================================================================== MP-D6
def _taylor_thermal(fv: Any, mech: bool, deviatoric: bool = False) -> dict[str, Any]:
    """``deviatoric``: constitutive mode with an initial effective stress that activates creep
    (MP-F3)."""
    rng = np.random.default_rng(13)
    if deviatoric:
        fv.mech.initial_effective_stress = np.diag([-12e6, -20e6, -12e6])
    fv.set_initial(
        lambda x: 1e7 + 2e5 * np.sin(2 * x[0]) * np.cos(3 * x[1]) - 1e4 * x[1],
        lambda x: 0.3 + 0.15 * np.sin(1.7 * x[0] + 0.5) * np.cos(2.3 * x[1]),
        0.0,
        lambda x: 330.0 + 8.0 * np.sin(1.1 * x[0] + 0.2) * np.cos(1.9 * x[1]),
    )
    n0 = fv.V0.dofmap.index_map.size_local
    # both branches of the equilibrium condition (as MP-C7)
    fv.update_properties()
    xeq = fv._bg._entries["x_eq"].value.x.array
    sg = fv.s.x.array
    even = (np.arange(xeq.size) % 2) == 0
    fv.x.x.array[:] = np.where(even, xeq - 0.3 * sg * fv.comp.x_ref, 0.5 * xeq)
    fv.sg_max.x.array[:] = fv.s.x.array + 0.2
    fv.commit()
    fv.T_n.x.array[:] = fv.Tf.x.array - 1.5  # a committed temperature different from T
    fv.dt.value = 1e5
    fv.t_src.value = 1e5
    fv._boundary_state(1e5)
    fv._mechanics_state(1e5)
    sizes = [n0] * 4
    if mech:
        sizes.append(fv.Vu.dofmap.index_map.size_local * fv.Vu.dofmap.bs)
        if fv.msh.geometry.dim == 2:
            fv.u.interpolate(lambda x: np.vstack([1e-5 * np.sin(x[0]) * x[1], -2e-5 * x[1] ** 2]))
        else:
            fv.u.interpolate(
                lambda x: np.vstack(
                    [1e-5 * np.sin(x[0]) * x[2], 2e-6 * x[0] * x[1], -2e-5 * x[2] ** 2]
                )
            )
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
    scales = [1e4, 0.02, 1e-4, 0.5, 1e-5][: len(sizes)]
    dirs = [rng.uniform(-1, 1, m) * sc for m, sc in zip(sizes, scales, strict=True)]
    v = A.createVecRight()
    v.setArray(np.concatenate(dirs))
    jv = A.createVecLeft()
    A.mult(v, jv)
    jd = jv.getArray(readonly=True).copy()
    # ε from 1e-2 (MP-C7: 1e-1): the first trial from 1e-1 crossed an upwind switch on a facet
    # whose gas flux is 1e-4 of the largest (orders 1.3 and 6.2 over ε = 0.1 … 0.025, 2.0 after);
    # revised before the recorded run
    eps = [1e-2 / 2**i for i in range(6)]
    offs = np.concatenate([[0], np.cumsum(sizes)])
    names = ["brine", "gas_component", "equilibrium", "energy", "momentum"][: len(sizes)]
    rem: dict[str, list[float]] = {k: [] for k in names}
    for e in eps:
        diff = residual([e * d for d in dirs]) - r0 - e * jd
        for i, k in enumerate(names):
            rem[k].append(float(np.linalg.norm(diff[offs[i] : offs[i + 1]])))
    residual([np.zeros(m) for m in sizes])
    orders = {
        k: [float(np.log2(a / b)) for a, b in itertools_pairs(r) if b > 0.0 and a > 0.0]
        for k, r in rem.items()
    }
    # a block whose remainder is at round-off from the start (linear in the unknowns) is
    # reported with its remainder and not judged by the order
    lin = {k: max(r) for k, r in rem.items()}
    return {"remainders": rem, "orders": orders, "max_remainder": lin}


def _d6_case(scheme: dict[str, Any], mech: bool) -> Any:
    return _d6_case_with(scheme, mech, None)


def _d6_case_with(scheme: dict[str, Any], mech: bool, models: Any, n: int = 3) -> Any:
    """The MP-D6 case; ``models``: constitutive models of the two regions."""
    from geosimux.coupling.flow_models.compositional_fv import Dissolution, Trapping

    t_dep = FunctionProperty(
        lambda p, t: 3e-9 * p * (1.0 - 0.01 * (t - 323.15)), "Henry X_eq(T)", "-"
    )
    y_dep = FunctionProperty(lambda p, t: 1e-3 + 2e-11 * p + 4e-5 * (t - 323.15), "Y(T)", "-")
    dis = Dissolution(t_dep, y_dep, diffusivity=1e-9, x_ref=0.03)
    th = _thermal(
        [(2600.0, 850.0, 2.5), (2400.0, 950.0, 1.8)],
        linear_enthalpy(4180.0, 0.0, 1e-3),
        linear_enthalpy(850.0, 4.0e5, -2e-3),
        linear_enthalpy(1900.0, 2.54e6),
        FunctionProperty(lambda p, t: -1.8e5 + 300.0 * (t - 323.15) + 4e-3 * p, "dh", "J/kg"),
    )
    fv = _small_case(
        n, mech=mech, dissolution=dis, thermal=th, thermal_expansion=1e-5, poro_models=models,
        **scheme,
    )  # fmt: skip
    for reg in fv.regions:
        reg.trapping = Trapping(0.25)
    return fv


def mp_d6() -> dict[str, Any]:
    """Taylor test of the full residual (p, S, X, T, u): TPFA and MPFA on sheared cells with
    full tensors, rigid and with mechanics; T-dependent densities, solubility, water content,
    enthalpies and dissolution enthalpy."""
    out: dict[str, Any] = {}
    for label, scheme in (
        ("tpfa", {"flux_scheme": "tpfa"}),
        ("mpfa_sheared", {"flux_scheme": "mpfa", "shear": True, "rotated": True}),
    ):
        for mech in (False, True):
            out[f"{label}_{'mech' if mech else 'rigid'}"] = _taylor_thermal(
                _d6_case(scheme, mech), mech
            )
    out["criterion"] = "MP-D6: remainder order ≥ 1.9 for every block"
    out["passed"] = bool(
        all(
            min(min(o) for o in v["orders"].values()) >= 1.9
            for v in out.values()
            if isinstance(v, dict)
        )
    )
    return out


# ============================================================================== MP-D7
def mp_d7() -> dict[str, Any]:
    """Consistency bounds (reported).

    (a) The van 't Hoff dissolution enthalpy at fixed total pressure vs the standard-state
    enthalpy of solution from the equilibrium constant, −R T² ln10 d log₁₀K/dT, minus the
    residual enthalpy of the gas, h_CO₂(p, T) − h_CO₂(0.1 MPa, T) (the difference of the
    reference enthalpies), plus the Poynting term (p − p₀) v̄_CO₂ of the equilibrium model (the
    pressure dependence of the aqueous partial molar enthalpy at constant v̄). The remainder is
    the contribution of the water content and activity (salting-out) terms, of the RK vs table
    residual enthalpy and of the 0.1 MPa reference. Post-hoc: the first trial
    compared with Δh° − h_res only (differences up to 40 % at 40 MPa); both are reported.
    (b) The salinity increase by evaporation in MP-D4: the water moved into the gas relative to
    the liquid water mass (the salt mass is not tracked)."""
    from geosimux.fluids.catalogue import gas_phase
    from geosimux.fluids.constants import GAS_CONSTANT, MOLAR_MASS
    from geosimux.fluids.equilibrium import (
        SP2003,
        SpycherPruessCO2,
        VantHoffDissolutionEnthalpy,
        log10_k0,
    )

    vh = VantHoffDissolutionEnthalpy(SpycherPruessCO2(1.0))
    hg = gas_phase("CO2").enthalpy
    rows = []
    for p in (5e6, 1e7, 2e7, 4e7):
        for t in (313.15, 323.15, 343.15):
            h = 1e-20
            dlogk = float(np.imag(log10_k0("co2_g", t + 1j * h)) / h)
            dh0 = -GAS_CONSTANT * t * t * np.log(10.0) * dlogk / MOLAR_MASS["CO2"]
            hres = float(
                hg.evaluate(np.array([p]), np.array([t])).value[0]
                - hg.evaluate(np.array([1e5]), np.array([t])).value[0]
            )
            v = float(vh.value(np.array([p]), np.array([t]))[0])
            ref = dh0 - hres
            # bar cm³/mol = 0.1 J/mol
            poy = (p / 1e5 - SP2003["p0_bar"]) * SP2003["v_co2"] * 0.1 / MOLAR_MASS["CO2"]
            rows.append(
                {"p": p, "T": t, "dh_vant_hoff": v, "dh0": dh0, "h_residual": hres,
                 "poynting": poy, "rel_diff_without_poynting": abs(v - ref) / abs(ref),
                 "rel_diff": abs(v - ref - poy) / abs(v)}
            )  # fmt: skip
    # (b) from the MP-D4 end state
    m = _co2_thermal_models()
    from geosimux.coupling.flow_models.compositional_fv import HeatFluxBoundary

    fv = _closed_thermal_cell(0.1, 1e7, 323.15, [HeatFluxBoundary(1, 50.0)], m)

    def water_in_gas(f: Any) -> tuple[float, float]:
        p, s, t = float(f.p.x.array[0]), float(f.s.x.array[0]), float(f.Tf.x.array[0])
        a, tt = np.array([p]), np.array([t])
        rg = float(m["gas"].density.evaluate(a, tt).value[0])
        rl = float(m["liquid"].density.evaluate(a, tt).value[0])
        y = float(m["yw"].evaluate(a, tt).value[0])
        x = float(f.x.x.array[0])
        return _CELL["phi"] * s * rg * y, _CELL["phi"] * (1 - s) * rl * (1 - x)

    w0, l0 = water_in_gas(fv)
    for _ in range(20):
        r = fv.step(5e4)
        if not r.converged:
            raise RuntimeError(f"MP-D7 (b): {r.reason}")
    w1, _ = water_in_gas(fv)
    evap = (w1 - w0) / l0
    worst_a = max(r_["rel_diff"] for r_ in rows)
    return {
        "a_rows": rows,
        "a_max_rel_diff": worst_a,
        "b_water_to_gas_over_liquid_water": evap,
        "b_salinity_rel_increase": evap / (1.0 - evap) if evap < 1 else float("inf"),
        "decision_rule": "a bound above 5 % of the quantity it corrects is brought back as a "
        "decision",
        "a_max_abs_remainder": max(
            abs(r_["dh_vant_hoff"] - r_["dh0"] + r_["h_residual"] - r_["poynting"]) for r_ in rows
        ),
        "bring_back": {"a": bool(worst_a > 0.05), "b": bool(abs(evap) > 0.05)},
        "passed": True,
    }


# ============================================================================== extra
def par_dump(path: Path) -> None:
    """Thermal mode with mechanics, MPFA on sheared cells: three steps; cell values sorted by
    position written to ``path`` (run on 1 and 2 ranks and compare; extra check)."""
    from mpi4py import MPI

    fv = _d6_case({"flux_scheme": "mpfa", "shear": True, "rotated": True}, True)
    fv.set_initial(
        lambda x: 1e7 - 9.81e3 * (x[1] - 0.5),
        0.1,
        0.0,
        lambda x: 330.0 + 5.0 * np.sin(1.1 * x[0]) * np.cos(1.9 * x[1]),
    )
    for _ in range(3):
        r = fv.step(2e4)
        if not r.converged:
            raise RuntimeError(f"par_dump: {r.reason}")
    cv = fv.cell_values()
    comm = MPI.COMM_WORLD
    g = {k: np.concatenate(comm.allgather(v)) for k, v in cv.items()}
    if comm.rank == 0:
        x = g["x"]
        o = np.lexsort((np.round(x[:, 1], 9), np.round(x[:, 0], 9)))
        np.savez(path, x=x[o], p_l=g["p_l"][o], s_g=g["s_g"][o], x_l=g["x_l"][o], T=g["T"][o])


# ============================================================================== driver
def run_all(only: list[str] | None = None) -> dict[str, Any]:
    runs: dict[str, Callable[[], dict[str, Any]]] = {
        "MP-D0": mp_d0,
        "MP-D1": mp_d1,
        "MP-D2": mp_d2,
        "MP-D3": mp_d3,
        "MP-D4": mp_d4,
        "MP-D5": mp_d5,
        "MP-D6": mp_d6,
        "MP-D7": mp_d7,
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
    if argv and argv[0] == "par-dump":
        par_dump(Path(argv[1]))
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
        name = "MP-D.json" if not only else "MP-D_" + "_".join(only) + ".json"
        (args.out / name).write_text(
            json.dumps(res, indent=1, ensure_ascii=False, default=float) + "\n", encoding="utf-8"
        )
    return 0 if all(v.get("passed", True) for v in res.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
