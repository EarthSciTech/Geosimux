"""Stage G verification: two-phase flow in faults (MP-G0 … MP-G8).

Run: ``python -m geosimux.verification.fault_benchmarks [--only MP-G2,...] [--out DIR]``.
"""

from __future__ import annotations

import argparse
import itertools
import json
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from geosimux.fluids.properties import Constant, FunctionProperty, IdealGasDensity
from geosimux.multiphase.saturation import BrooksCorey
from geosimux.verification.thermal_benchmarks import _thermal, linear_enthalpy


def _rel(a: np.ndarray, b: np.ndarray) -> float:
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    return float(np.max(np.abs(a - b)) / max(float(np.max(np.abs(b))), 1e-300))


def _facet_tags(msh: Any, markers: dict[int, Callable[[np.ndarray], np.ndarray]]) -> Any:
    from dolfinx import mesh

    fdim = msh.topology.dim - 1
    facets, values = [], []
    for tag, m in markers.items():
        f = mesh.locate_entities_boundary(msh, fdim, m)
        facets.append(f)
        values.append(np.full(f.size, tag, dtype=np.int32))
    fa = np.concatenate(facets)
    va = np.concatenate(values)
    order = np.argsort(fa)
    return mesh.meshtags(msh, fdim, fa[order].astype(np.int32), va[order])


def _const(v: float, name: str = "c", unit: str = "-") -> Any:
    return Constant(v, name, unit)


def _fluids(constant: bool) -> tuple[Any, Any]:
    from geosimux.coupling.flow_models.compositional_fv import PhaseFluid

    if constant:
        return (
            PhaseFluid(_const(1000.0, "rho_l", "kg/m3"), _const(1e-3, "mu_l", "Pa s")),
            PhaseFluid(_const(100.0, "rho_g", "kg/m3"), _const(2e-5, "mu_g", "Pa s")),
        )
    from geosimux.fluids.properties import ArrheniusViscosity, LinearisedDensity

    return (
        PhaseFluid(LinearisedDensity(1000.0, 2e9, 3e-4, 1e7, 293.15), _const(1e-3)),
        PhaseFluid(IdealGasDensity(0.044), ArrheniusViscosity(2e-5, 293.15, 0.0)),
    )


def _dissolution(x_eq: float | None = None, diffusivity: float = 0.0) -> Any:
    from geosimux.coupling.flow_models.compositional_fv import Dissolution

    if x_eq is not None:
        return Dissolution(
            _const(x_eq, "x_eq"), _const(1e-3, "y_w"), diffusivity, x_ref=max(x_eq, 1e-6)
        )
    return Dissolution(
        FunctionProperty(lambda p, t: 3e-9 * p * (1.0 - 0.01 * (t - 323.15)), "Henry", "-"),
        FunctionProperty(lambda p, t: 1e-3 + 2e-11 * p + 4e-5 * (t - 323.15), "Y(T)", "-"),
        diffusivity,
        x_ref=0.03,
    )


def _thermal_mode(n_regions: int = 1, **kw: Any) -> Any:
    return _thermal(
        [(2600.0, 850.0, 2.5)] * n_regions,
        linear_enthalpy(4180.0, 0.0, 1e-3),
        linear_enthalpy(850.0, 4.0e5, -2e-3),
        linear_enthalpy(1900.0, 2.54e6),
        FunctionProperty(lambda p, t: -1.8e5 + 300.0 * (t - 323.15) + 4e-3 * p, "dh", "J/kg"),
        **kw,
    )


def _rect(
    x0: Sequence[float], x1: Sequence[float], n: Sequence[int], ghost_vertex: bool = False
) -> Any:
    from dolfinx import mesh
    from mpi4py import MPI

    kw: dict[str, Any] = {"ghost_mode": mesh.GhostMode.shared_facet}
    if ghost_vertex:
        from geosimux.coupling.flow_models.mpfa import vertex_ghost_partitioner

        kw = {"partitioner": vertex_ghost_partitioner()}
    if len(n) == 2:
        return mesh.create_rectangle(
            MPI.COMM_WORLD, [list(x0), list(x1)], list(n), mesh.CellType.quadrilateral, **kw
        )
    return mesh.create_box(
        MPI.COMM_WORLD, [list(x0), list(x1)], list(n), mesh.CellType.hexahedron, **kw
    )


def _boundary_flux(fv: Any, key: str, where: Callable[[np.ndarray], np.ndarray]) -> float:
    """Outflow of row ``key`` through the boundary rows whose centre satisfies ``where``."""
    from mpi4py import MPI

    _, outflow, _ = fv._comp_assemble(jacobian=False)
    cen = fv._mpfa["l"]["op"].centre
    sel = where(cen.T)
    return float(fv.msh.comm.allreduce(float(outflow[key][sel].sum()), op=MPI.SUM))


# ============================================================================== MP-G2
_G2 = {"L": 2.0, "a": 0.01, "k": 1e-13, "k_perp": 1e-17, "p1": 1.1e7, "p2": 1.0e7, "n": 20}


def mp_g2() -> dict[str, Any]:
    """1D steady single-phase flow across a sealing fault: series resistances."""
    from geosimux.coupling.flow_models.compositional_fv import FVRegion, StateBoundary, TwoPhaseFV
    from geosimux.coupling.flow_models.fault_flow import Fault

    c = _G2
    L, n = c["L"], int(c["n"])
    msh = _rect([0.0, 0.0], [L, 0.1], [n, 1])
    ft = _facet_tags(msh, {1: lambda x: np.isclose(x[0], 0.0), 2: lambda x: np.isclose(x[0], L)})
    law = BrooksCorey(1e4, 2.0, 0.1, 0.0)
    liq, gas = _fluids(True)
    fault = Fault(
        "seal", lambda x: np.isclose(x[0], 0.5 * L), c["a"], law, porosity=0.2,
        permeability_t=1e-18, permeability_n=c["k_perp"],
    )  # fmt: skip
    fv = TwoPhaseFV(
        msh, [FVRegion((c["k"], c["k"]), 0.2, law)], liq, gas, facet_tags=ft,
        boundaries=[StateBoundary(1, c["p1"], 0.0, phases=("l",)),
                    StateBoundary(2, c["p2"], 0.0, phases=("l",))],
        dissolution=_dissolution(1e-3), faults=[fault],
    )  # fmt: skip
    fv.set_initial(c["p2"], 0.0, 0.0)
    r = fv.step(1e6)
    if not r.converged:
        raise RuntimeError(f"MP-G2: {r.reason}")
    mu, rho, h = 1e-3, 1000.0, 0.1
    R = L / c["k"] + c["a"] / c["k_perp"]
    q = rho / mu * (c["p1"] - c["p2"]) * h / R  # kg/s per unit depth
    q_out = _boundary_flux(fv, "b", lambda x: np.isclose(x[0], L))
    cv = fv.cell_values()
    xs = cv["x"][:, 0]
    # exact profile: linear in each half, with the fault drop q μ a/(ρ k_⊥ h)
    dp_f = q * mu * c["a"] / (rho * c["k_perp"] * h)
    grad = q * mu / (rho * c["k"] * h)
    p_ex = np.where(xs < 0.5 * L, c["p1"] - grad * xs, c["p1"] - grad * xs - dp_f)
    fvv = fv.fault_values()
    pf_ex = c["p1"] - grad * 0.5 * L - 0.5 * dp_f
    res: dict[str, Any] = {
        "flux_rel": abs(q_out - q) / q,
        "q_exact": q,
        "q_out": q_out,
        "pressure_rel": _rel(cv["p_l"] - c["p2"], p_ex - c["p2"]),
        "fault_pressure_rel": _rel(fvv["p_l"] - c["p2"], np.full(fvv["p_l"].size, pf_ex - c["p2"])),
        "newton": r.iterations,
        "criterion": "MP-G2: flux and pressures ≤ 1e-10 relative",
    }
    errs = [float(res[k]) for k in ("flux_rel", "pressure_rel", "fault_pressure_rel")]
    res["passed"] = bool(max(errs) <= 1e-10)
    return res


# ============================================================================== MP-G3 / G7
_G3 = {"L": 10.0, "Lm": 1.0, "a": 1e-3, "kt": 1e-10, "km": 1e-14, "p0": 1.1e7, "pm": 1.0e7}


def _g3_model(nx: int, dim: int = 2, nz: int = 2) -> Any:
    from geosimux.coupling.flow_models.compositional_fv import FVRegion, StateBoundary, TwoPhaseFV
    from geosimux.coupling.flow_models.fault_flow import Fault, FaultStateBoundary

    c = _G3
    L, Lm = c["L"], c["Lm"]
    W = 1.0
    k: tuple[float, ...]
    if dim == 2:
        msh = _rect([0.0, -Lm], [L, Lm], [nx, 2])
        k = (1e-30, c["km"])
    else:
        msh = _rect([0.0, -Lm, 0.0], [L, Lm, W], [nx, 2, nz])
        k = (1e-30, c["km"], 1e-30)
    ft = _facet_tags(msh, {1: lambda x: np.isclose(np.abs(x[1]), Lm)})
    law = BrooksCorey(1e4, 2.0, 0.1, 0.0)
    liq, gas = _fluids(True)
    fault = Fault("conduit", lambda x: np.isclose(x[1], 0.0), c["a"], law, permeability_t=c["kt"])
    fv = TwoPhaseFV(
        msh, [FVRegion(k, 0.2, law)], liq, gas, facet_tags=ft,
        boundaries=[
            StateBoundary(1, c["pm"], 0.0, phases=("l",)),
            FaultStateBoundary("conduit", lambda x: np.isclose(x[0], 0.0), c["p0"], 0.0,
                               phases=("l",)),
        ],
        dissolution=_dissolution(1e-3), faults=[fault],
    )  # fmt: skip
    fv.set_initial(c["pm"], 0.0, 0.0)
    r = fv.step(1e9)
    if not r.converged:
        raise RuntimeError(f"MP-G3: {r.reason}")
    return fv


def _g3_exact(x: np.ndarray) -> np.ndarray:
    c = _G3
    lam = np.sqrt(2.0 * c["km"] / (c["Lm"] * c["a"] * c["kt"]))
    return c["pm"] + (c["p0"] - c["pm"]) * np.cosh(lam * (c["L"] - x)) / np.cosh(lam * c["L"])


def mp_g3(ns: Sequence[int] = (20, 40, 80)) -> dict[str, Any]:
    """Steady leaky conduit vs the cosh solution; second-order convergence."""
    c = _G3
    errs = []
    for nx in ns:
        fv = _g3_model(nx)
        fvv = fv.fault_values()
        e = np.max(np.abs(fvv["p_l"] - _g3_exact(fvv["x"][:, 0]))) / (c["p0"] - c["pm"])
        errs.append(float(e))
    orders = [float(np.log2(a / b)) for a, b in itertools.pairwise(errs)]
    lam_L = float(np.sqrt(2.0 * c["km"] / (c["Lm"] * c["a"] * c["kt"])) * c["L"])
    return {
        "n": list(ns),
        "linf_rel": errs,
        "orders": orders,
        "lambda_L": lam_L,
        "criterion": "MP-G3: order ≥ 1.9",
        "passed": bool(min(orders) >= 1.9),
    }


def g3_fine() -> dict[str, Any]:
    """Post hoc: MP-G3 on finer meshes, after the defined sequence 20/40/80 gave
    orders 1.88 and 1.94 (pre-asymptotic first pair)."""
    out = mp_g3((40, 80, 160, 320))
    out["passed"] = None  # post hoc, no criterion
    return out


def mp_g7(nx: int = 20) -> dict[str, Any]:
    """MP-G3 extruded to 3D (vertical fault plane): equals 2D."""
    a = _g3_model(nx).fault_values()
    b = _g3_model(nx, dim=3).fault_values()
    pa = dict(zip(np.round(a["x"][:, 0], 9), a["p_l"], strict=True))
    diff = max(abs(p - pa[round(float(x), 9)]) for x, p in zip(b["x"][:, 0], b["p_l"], strict=True))
    rel = float(diff / (_G3["p0"] - _G3["pm"]))
    return {"rel_diff": rel, "criterion": "MP-G7: ≤ 1e-10", "passed": bool(rel <= 1e-10)}


# ============================================================================== MP-G1
def _g1_case(with_fault: bool, case: str, n: int = 8) -> Any:
    from geosimux.coupling.flow_models.compositional_fv import FVRegion, StateBoundary, TwoPhaseFV
    from geosimux.coupling.flow_models.fault_flow import Fault, FaultThermal

    msh = _rect([0.0, 0.0], [2.0, 1.0], [2 * n, n])
    ft = _facet_tags(msh, {
        1: lambda x: np.isclose(x[0], 0.0),
        2: lambda x: np.isclose(x[0], 2.0),
        3: lambda x: np.isclose(x[1], 1.0),
    })  # fmt: skip
    law = BrooksCorey(5e3, 2.0, 0.1, 0.05)
    liq, gas = _fluids(True)
    thermal = case == "conduction"
    th = _thermal_mode() if thermal else None
    if case == "flow":
        bnd = [StateBoundary(1, 1.05e7, 0.4), StateBoundary(2, 1.0e7, 0.0, phases=("l",))]
    else:
        # hydrostatic liquid state on the top as the pressure reference (incompressible, rigid,
        # otherwise closed: no flow), at 330 K
        bnd = [StateBoundary(3, 1.0e7 - 9.81e3 * 0.5, 0.0, phases=("l",), temperature=330.0)]
    faults = []
    if with_fault:
        faults = [
            Fault(
                "transparent", lambda x: np.isclose(x[0], 1.0), 1e-12, law, porosity=1.0,
                permeability_t=0.0, capillarity=False,
                thermal=FaultThermal(2600.0, 850.0, 2.5) if thermal else None,
            )
        ]  # fmt: skip
    fv = TwoPhaseFV(
        msh, [FVRegion((2e-13, 1e-13), 0.2, law, capillarity=False)], liq, gas, facet_tags=ft,
        gravity=(0.0, -9.81), boundaries=bnd, dissolution=_dissolution(1e-3), thermal=th,
        faults=faults,
    )  # fmt: skip
    return fv


def mp_g1() -> dict[str, Any]:
    """Transparent fault: (a) two-phase compositional flow with constant phase
    properties, no capillarity, no diffusion; (b) pure conduction (thermal mode, no flow)."""
    out: dict[str, Any] = {}
    for case in ("flow", "conduction"):
        res = []
        for wf in (False, True):
            fv = _g1_case(wf, case)
            if case == "flow":
                fv.set_initial(lambda x: 1.0e7 - 9.81e3 * (x[1] - 0.5), 0.0, 0.0)
            else:
                fv.set_initial(
                    lambda x: 1.0e7 - 9.81e3 * (x[1] - 0.5),
                    0.0,
                    0.0,
                    lambda x: 330.0 + 10.0 * np.tanh(4.0 * (x[0] - 1.0)) + 2.0 * x[1],
                )
            snaps = []
            # Δt = 200 s, 30 steps: the gas front crosses the fault (Δt = 2e3 s did not converge
            # even without the fault; set before the first completed run)
            for _ in range(30):
                r = fv.step(200.0)
                if not r.converged:
                    raise RuntimeError(f"MP-G1 {case}: {r.reason}")
                snaps.append(fv.cell_values())
            res.append(snaps)
        d: dict[str, float] = {}
        for k in ("p_l", "s_g", "x_l", "T"):
            vals = []
            for a, b in zip(res[0], res[1], strict=True):
                base = a[k] - (np.mean(a[k]) if k in ("p_l", "T") else 0.0)
                # dimensionless S_g and X that vanish identically (conduction case): an absolute
                # floor of 1e-12 (post hoc after the Docker batch F–H, where they were 1e-298
                # instead of 0)
                floor = 1e-12 if k in ("s_g", "x_l") else 1e-300
                scale = max(float(np.max(np.abs(base))), floor)
                vals.append(float(np.max(np.abs(a[k] - b[k]))) / scale)
            d[k] = max(vals)
        out[case] = d
    worst = max(max(v.values()) for v in out.values())
    out["worst"] = worst
    out["criterion"] = "MP-G1: ≤ 1e-8 relative (deviations from the mean for p and T)"
    out["passed"] = bool(worst <= 1e-8)
    return out


# ============================================================================== MP-G4
_G4 = {"Pe_m": 1e3, "Pe_f": 2e4, "sg_b": 0.3, "above": 1.0, "dy": 0.05, "rho_l": 1000.0,
       "rho_g": 100.0, "g": 9.81}  # fmt: skip


def _g4_hc() -> float:
    c = _G4
    law = BrooksCorey(c["Pe_m"], 2.0, 0.1, 0.0)
    pcb = float(law.capillary_pressure(np.array([1.0 - c["sg_b"]]))[0][0])
    return (c["Pe_f"] - pcb) / ((c["rho_l"] - c["rho_g"]) * c["g"])


def run_g4(h: float, t_end: float = 5e5) -> dict[str, Any]:
    """Gas supplied at the base of a column of height h below a horizontal fault."""
    from geosimux.coupling.flow_models.compositional_fv import FVRegion, StateBoundary, TwoPhaseFV
    from geosimux.coupling.flow_models.fault_flow import Fault

    c = _G4
    y0, y1 = -h, c["above"]
    nb, na = max(round(h / c["dy"]), 1), round(y1 / c["dy"])
    msh = _rect([0.0, 0.0], [0.1, 1.0], [1, nb + na])
    gx = msh.geometry.x  # piecewise-linear map: the fault (node row nb) at y = 0
    eta = gx[:, 1] * (nb + na)
    gx[:, 1] = np.where(eta <= nb, y0 * (1.0 - eta / nb), y1 * (eta - nb) / na)
    ft = _facet_tags(msh, {1: lambda x: np.isclose(x[1], y0), 2: lambda x: np.isclose(x[1], y1)})
    law_m = BrooksCorey(c["Pe_m"], 2.0, 0.1, 0.0)
    law_f = BrooksCorey(c["Pe_f"], 2.0, 0.1, 0.0)
    liq, gas = _fluids(True)
    rl, g = c["rho_l"], c["g"]

    def p_hyd(y: Any) -> Any:
        return 1.0e7 - rl * g * y

    fault = Fault(
        "seal", lambda x: np.isclose(x[1], 0.0), 0.01, law_f, porosity=0.2,
        permeability_t=1e-15, permeability_n=1e-15,
    )  # fmt: skip
    fv = TwoPhaseFV(
        msh, [FVRegion((1e-12, 1e-12), 0.2, law_m)], liq, gas, facet_tags=ft,
        gravity=(0.0, -g),
        boundaries=[StateBoundary(1, float(p_hyd(y0)), c["sg_b"]),
                    StateBoundary(2, float(p_hyd(y1)), 0.0)],
        dissolution=_dissolution(1e-3), faults=[fault],
    )  # fmt: skip
    fv.set_initial(lambda x: p_hyd(x[1]), 0.0, 0.0)
    steps = fv.run(t_end, 10.0, growth=1.5, dt_max=2e4)
    cv, fvv = fv.cell_values(), fv.fault_values()
    above = cv["x"][:, 1] > 0.0
    below = ~above
    return {
        "h": h,
        "steps": len(steps),
        "newton_max": max(s.iterations for s in steps),
        "max_sg_fault": float(np.max(fvv["s_g"])),
        "max_sg_above": float(np.max(cv["s_g"][above])),
        "sg_below_top_cell": float(cv["s_g"][below][np.argmax(cv["x"][below, 1])]),
    }


def mp_g4() -> dict[str, Any]:
    """Capillary barrier: h = 0.75 h_c holds the gas, h = 1.25 h_c passes it."""
    hc = _g4_hc()
    low, high = run_g4(0.75 * hc), run_g4(1.25 * hc)
    held = low["max_sg_fault"] <= 1e-6 and low["max_sg_above"] <= 1e-6
    passed_gas = high["max_sg_fault"] > 1e-3 and high["max_sg_above"] > 1e-3
    return {
        "h_c": hc,
        "below": low,
        "above": high,
        "criterion": "MP-G4: h = 0.75 h_c: S_g,f ≤ 1e-6 and no gas above; 1.25 h_c: > 1e-3",
        "passed": bool(held and passed_gas),
    }


# ============================================================================== MP-G5 / G6 / G8
def _g5_case(n: int = 8, mech: bool = False) -> Any:
    """Two crossing faults (a cubic-law conduit and a gouge barrier) in a two-phase thermal
    compositional box; gas and heat enter through the conduit's upper end."""
    from geosimux.coupling.flow_models.compositional_fv import (
        DisplacementBC,
        FVRegion,
        Poromechanics,
        PoroRegion,
        StateBoundary,
        TwoPhaseFV,
    )
    from geosimux.coupling.flow_models.fault_flow import Fault, FaultStateBoundary, FaultThermal

    # vertex-neighbour ghosts: the NumPy flux path checks them in parallel
    msh = _rect([0.0, 0.0], [2.0, 1.0], [2 * n, n], ghost_vertex=True)
    ft = _facet_tags(msh, {
        1: lambda x: np.isclose(x[0], 2.0),
        2: lambda x: np.isclose(x[1], 0.0),
        3: lambda x: np.isclose(x[0], 0.0),
    })  # fmt: skip
    liq, gas = _fluids(False)
    law = BrooksCorey(5e3, 2.0, 0.1, 0.05)
    faults = [
        Fault("conduit", lambda x: np.isclose(x[0], 1.0), 1e-4, BrooksCorey(1e3, 2.0, 0.05, 0.0),
              hydraulics="cubic", thermal=FaultThermal(2600.0, 850.0, 2.5)),
        Fault("barrier", lambda x: np.isclose(x[1], 0.5), 0.02, BrooksCorey(2e4, 2.0, 0.2, 0.0),
              porosity=0.15, permeability_t=1e-14, permeability_n=1e-16,
              thermal=FaultThermal(2500.0, 900.0, 1.5)),
    ]  # fmt: skip
    poro = None
    if mech:
        poro = Poromechanics(
            [PoroRegion(2e9, 1e9, 0.8, 1e10, thermal_expansion=1e-5)],
            [DisplacementBC(2, 1), DisplacementBC(3, 0)],
        )
    fv = TwoPhaseFV(
        msh, [FVRegion((2e-13, 1e-13), 0.2, law)], liq, gas, facet_tags=ft,
        gravity=(0.0, -9.81),
        boundaries=[
            StateBoundary(1, 1.0e7, 0.0, phases=("l",), temperature=330.0),
            FaultStateBoundary("conduit", lambda x: np.isclose(x[1], 1.0), 1.06e7, 0.4,
                               temperature=360.0),
        ],
        dissolution=_dissolution(diffusivity=1e-9), thermal=_thermal_mode(), mechanics=poro,
        faults=faults,
    )  # fmt: skip
    return fv


def _g5_initial(fv: Any) -> None:
    fv.set_initial(lambda x: 1.0e7 - 9.81e3 * (x[1] - 0.5), 0.0, 0.0, 330.0)


def balance_run(
    fv: Any, t_end: float, dt0: float, growth: float = 1.5, dt_max: float = 2e3,
    after_accept: Callable[[Any], None] | None = None,
) -> tuple[dict[str, float], list[Any]]:  # fmt: skip
    """Adaptive stepping (as ``TwoPhaseFV.run``) with the per-step balance of b, c and E:
    |ΔM + Δt · net outflow| / max(|ΔM|, Δt · gross boundary flux). The boundary fluxes are
    evaluated at the converged state *before* the commit (the commit moves the porosity
    reference that the diffusive and conductive coefficients use)."""
    worst: dict[str, float] = {"b": 0.0, "c": 0.0, "E": 0.0}
    steps = []
    h = dt0
    while fv.t < t_end * (1 - 1e-12):
        dt = min(h, t_end - fv.t)
        m0 = fv.masses()
        snap = fv._snapshot()
        r = fv.solve(dt)
        if not r.converged:
            fv._restore(snap)
            h = dt / 2.0
            if h < 1e-6 * dt0:
                raise RuntimeError(f"time step below {1e-6 * dt0:g}: {r.reason}")
            continue
        _, outflow, _ = fv._comp_assemble(jacobian=False)
        fv.accept(dt)
        if after_accept is not None:
            after_accept(fv)
        m1 = fv.masses()
        for k in worst:
            if k not in outflow:
                continue
            net = float(np.sum(outflow[k]))
            gross = float(np.sum(np.abs(outflow[k])))
            dm = m1[k] - m0[k]
            worst[k] = max(worst[k], abs(dm + dt * net) / max(abs(dm), dt * gross, 1e-300))
        steps.append(r)
        h = min(dt_max, max(2.0 * dt if dt < dt0 else dt, dt * growth))
    return worst, steps


def mp_g5(t_end: float = 2e4) -> dict[str, Any]:
    """Per-step balance of b, c and E, matrix + faults, with the X-intersection (steps from
    1 s, growing by 1.5 up to 2000 s)."""
    fv = _g5_case()
    _g5_initial(fv)
    worst, steps = balance_run(fv, t_end, 1.0, 1.5, 2e3)
    fvv = fv.fault_values()
    return {
        "rel_defect": worst,
        "steps": len(steps),
        "newton_max": max(s.iterations for s in steps),
        "max_sg_conduit": float(np.max(fvv["s_g"][fvv["fault"] == 0])),
        "max_sg_barrier": float(np.max(fvv["s_g"][fvv["fault"] == 1])),
        "max_sg_matrix": float(np.max(fv.cell_values()["s_g"])),
        "max_T_fault": float(np.max(fvv["T"])),
        "criterion": "MP-G5: ≤ 1e-10 relative per step",
        "passed": bool(max(worst.values()) <= 1e-10),
    }


def mp_g6() -> dict[str, Any]:
    """Taylor test of the full residual with the two faults and mechanics (continuous u)."""
    rng = np.random.default_rng(21)
    fv = _g5_case(n=4, mech=True)
    fv.set_initial(
        lambda x: 1e7 + 2e5 * np.sin(2 * x[0]) * np.cos(3 * x[1]) - 1e4 * x[1],
        lambda x: 0.3 + 0.15 * np.sin(1.7 * x[0] + 0.5) * np.cos(2.3 * x[1]),
        0.0,
        lambda x: 330.0 + 8.0 * np.sin(1.1 * x[0] + 0.2) * np.cos(1.9 * x[1]),
    )
    fv.update_properties()
    fs = fv.faults
    # both branches of the equilibrium condition, in the matrix and in the faults
    for xf, bg, sf in ((fv.x, fv._bg, fv.s), (fs.x, fs._bg, fs.s)):
        xeq = bg._entries["x_eq"].value.x.array
        even = (np.arange(xeq.size) % 2) == 0
        xf.x.array[:] = np.where(even, xeq - 0.3 * sf.x.array * fv.comp.x_ref, 0.5 * xeq)
    fv.commit()
    fv.T_n.x.array[:] = fv.Tf.x.array - 1.5
    fv.dt.value = 1e4
    fv.t_src.value = 1e4
    fv._boundary_state(1e4)
    fv._mechanics_state(1e4)
    fv.u.interpolate(lambda x: np.vstack([1e-5 * np.sin(x[0]) * x[1], -2e-5 * x[1] ** 2]))
    fv.u.x.scatter_forward()
    sizes = [f.function_space.dofmap.index_map.size_local * f.function_space.dofmap.bs
             for f in fv.unknowns]  # fmt: skip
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
    per = [1e4, 0.02, 1e-4, 0.5]
    scales = per + per + [1e-5]
    dirs = [rng.uniform(-1, 1, m) * sc for m, sc in zip(sizes, scales, strict=True)]
    v = A.createVecRight()
    v.setArray(np.concatenate(dirs))
    jv = A.createVecLeft()
    A.mult(v, jv)
    jd = jv.getArray(readonly=True).copy()
    eps = [1e-2 / 2**i for i in range(6)]
    offs = np.concatenate([[0], np.cumsum(sizes)])
    rows = ["brine", "gas_component", "equilibrium", "energy"]
    names = rows + [f"fault_{k}" for k in rows] + ["momentum"]
    rem: dict[str, list[float]] = {k: [] for k in names}
    for e in eps:
        diff = residual([e * d for d in dirs]) - r0 - e * jd
        for i, k in enumerate(names):
            rem[k].append(float(np.linalg.norm(diff[offs[i] : offs[i + 1]])))
    residual([np.zeros(m) for m in sizes])
    orders = {
        k: [float(np.log2(a / b)) for a, b in itertools.pairwise(r) if b > 0.0 and a > 0.0]
        for k, r in rem.items()
    }
    # blocks at round-off from the start (linear in the unknowns) carry no order information
    scale = {k: max(float(np.linalg.norm(r0[offs[i] : offs[i + 1]])), 1e-300)
             for i, k in enumerate(names)}  # fmt: skip
    informative = {k: o for k, o in orders.items() if rem[k][0] > 1e-12 * scale[k]}
    ok = all(min(o) >= 1.9 for o in informative.values() if o)
    return {
        "remainders": rem,
        "orders": orders,
        "round_off_blocks": sorted(set(orders) - set(informative)),
        "criterion": "MP-G6: order ≥ 1.9 for every block",
        "passed": bool(ok),
    }


def g8_dump(path: Path, t_end: float = 5e3) -> None:
    """MP-G5 case stepped; matrix and fault fields gathered and sorted by coordinates."""
    from mpi4py import MPI

    fv = _g5_case()
    _g5_initial(fv)
    fv.run(t_end, 1.0, growth=1.5, dt_max=2e3)
    comm = fv.msh.comm
    out = {}
    for tag, vals in (("m", fv.cell_values()), ("f", fv.fault_values())):
        g = comm.gather(vals, root=0)
        if comm.rank == 0:
            x = np.vstack([d["x"] for d in g])
            order = np.lexsort(np.round(x.T, 9)[::-1])
            for k in ("p_l", "s_g", "x_l", "T"):
                out[f"{tag}_{k}"] = np.concatenate([d[k] for d in g])[order]
    fs = fv.faults
    counts = comm.gather(np.bincount(fs.fault_id[: fs.n_own], minlength=2), root=0)
    if comm.rank == 0:
        out["owned_fault_cells_per_rank"] = np.array(counts)
        save: Any = np.savez
        save(path, **out)
        print("dumped", path, MPI.COMM_WORLD.size)


def mp_g8(workdir: Path = Path("build") / "faults") -> dict[str, Any]:
    """1 vs 2 ranks (subprocesses with mpirun), the faults crossing the partition."""
    import os
    import subprocess
    import sys

    workdir.mkdir(parents=True, exist_ok=True)
    files = {k: workdir / f"g8_{k}.npz" for k in ("np1", "np2")}
    cmd = [sys.executable, "-m", "geosimux.verification.fault_benchmarks", "g8-dump"]
    env = dict(os.environ)
    subprocess.run([*cmd, str(files["np1"])], check=True, env=env)
    subprocess.run(["mpirun", "-n", "2", *cmd, str(files["np2"])], check=True, env=env)
    a, b = np.load(files["np1"]), np.load(files["np2"])
    key = "owned_fault_cells_per_rank"
    diff = {k: _rel(b[k], a[k]) for k in a.files if k != key}
    return {
        "rel_diff": diff,
        "owned_fault_cells_per_rank_np2": b[key].tolist(),
        "criterion": "MP-G8: ≤ 1e-10 relative",
        "passed": bool(max(diff.values()) <= 1e-10),
    }


# ============================================================================== MP-G0
def mp_g0(workdir: Path = Path("build") / "faults") -> dict[str, Any]:
    """Regression without faults: the stepped cases of ``tools/regress_g0.py`` with the code
    before the Stage G restructuring (``build/src_pre``, if present) and now."""
    import os
    import subprocess
    import sys

    workdir.mkdir(parents=True, exist_ok=True)
    pre = Path("build") / "src_pre"
    tool = Path("tools") / "regress_g0.py"
    if not pre.exists() or not tool.exists():
        return {"passed": None, "note": "no pre-Stage-G source tree;"}
    out = {}
    for tag, src in (("old", str(pre)), ("new", "src")):
        env = dict(os.environ, PYTHONPATH=src)
        f = workdir / f"g0_{tag}.npz"
        subprocess.run([sys.executable, str(tool), str(f)], check=True, env=env)
        out[tag] = np.load(f)
    diff = {k: _rel(out["new"][k], out["old"][k]) for k in out["old"].files}
    worst = max(diff.values())
    return {
        "n_quantities": len(diff),
        "worst_rel": worst,
        "criterion": "MP-G0: ≤ 1e-10 relative",
        "passed": bool(worst <= 1e-10),
    }


# ============================================================================== driver
def _json_default(o: Any) -> Any:
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(type(o))


def run_all(only: list[str] | None = None) -> dict[str, Any]:
    runs: dict[str, Callable[[], dict[str, Any]]] = {
        "MP-G0": mp_g0,
        "MP-G1": mp_g1,
        "MP-G2": mp_g2,
        "MP-G3": mp_g3,
        "MP-G4": mp_g4,
        "MP-G5": mp_g5,
        "MP-G6": mp_g6,
        "MP-G7": mp_g7,
        "MP-G8": mp_g8,
        "G3-fine": g3_fine,
    }
    out: dict[str, Any] = {}
    for nm in only or list(runs):
        t0 = time.perf_counter()
        out[nm] = runs[nm]()
        out[nm]["seconds"] = time.perf_counter() - t0
    return out


def main(argv: list[str] | None = None) -> int:
    import sys

    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "g8-dump":
        g8_dump(Path(argv[1]))
        return 0
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--only", default="")
    args = ap.parse_args(argv)
    only = [n.strip() for n in args.only.split(",") if n.strip()] or None
    res = run_all(only)
    for k, v in res.items():
        ok = v.get("passed", True)
        print(k, "no criterion" if ok is None else ("passed" if ok else "FAILED"), flush=True)
    if args.out:
        args.out.mkdir(parents=True, exist_ok=True)
        name = "MP-G.json" if not only else "MP-G_" + "_".join(only) + ".json"
        (args.out / name).write_text(
            json.dumps(res, indent=1, ensure_ascii=False, default=_json_default) + "\n",
            encoding="utf-8",
        )
    return 0 if all(v.get("passed", True) is not False for v in res.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
