"""Stage H verification: fault mechanics coupled to two-phase fault flow.

Run: ``python -m geosimux.verification.fault_mech_benchmarks [--only MP-H2,...] [--out DIR]``.
"""

from __future__ import annotations

import argparse
import itertools
import json
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, Literal

import numpy as np

from geosimux.multiphase.saturation import BrooksCorey
from geosimux.verification.fault_benchmarks import (
    _dissolution,
    _facet_tags,
    _fluids,
    _rect,
    _rel,
)

# ============================================================================== column
_COL = {
    "sigma_n0": 10e6,  # initial effective normal stress on the fault (compression +)
    "tau0": 6.5e6,  # shear traction (constant load)
    "mu": 0.6,
    "tanpsi": 0.1,
    "kn": 1e11,
    "kt": 1e11,
    "eta": 4.9e14,
    "a0": 1e-3,
    "a_res": 1e-5,
    "p0": 1e7,
    "biot": 1.0,
}


def _horizontal_fault_spec(y0: float = 0.0) -> Any:
    from geosimux.fractures.geometry import InterfaceSpec

    def normal(x: np.ndarray) -> np.ndarray:
        n = np.zeros((3, x.shape[1]))
        n[1] = 1.0
        return n

    return InterfaceSpec("fault", lambda x: x[1] - y0, normal)


def column_model(
    dim: int = 2,
    tau0: float | None = None,
    tanpsi: float | None = None,
    eta: float | None = None,
    boundary_pressure: Callable[[float], float] | None = None,
) -> Any:
    """A 1-cell-wide column with a horizontal fault at y = 0 under a constant initial stress
    (MP-H2/H3): bottom fixed, all other faces free (zero traction increments);
    impermeable matrix; the fault closed, or connected at x = 0 to a prescribed pressure."""
    from geosimux.coupling.flow_models.compositional_fv import (
        DisplacementBC,
        FVRegion,
        Poromechanics,
        PoroRegion,
        TwoPhaseFV,
    )
    from geosimux.coupling.flow_models.fault_flow import Fault, FaultStateBoundary
    from geosimux.coupling.flow_models.fault_mechanics import FaultMechanics
    from geosimux.fractures.interface import InterfaceLaw

    c = dict(_COL)
    if tau0 is not None:
        c["tau0"] = tau0
    if tanpsi is not None:
        c["tanpsi"] = tanpsi
    if eta is not None:
        c["eta"] = eta
    if dim == 2:
        msh = _rect([0.0, -1.0], [1.0, 1.0], [1, 2])
        k: tuple[float, ...] = (1e-30, 1e-30)
    else:
        msh = _rect([0.0, -1.0, 0.0], [1.0, 1.0, 1.0], [1, 2, 1])
        k = (1e-30, 1e-30, 1e-30)
    ft = _facet_tags(msh, {1: lambda x: np.isclose(x[1], -1.0)})
    law = BrooksCorey(1e4, 2.0, 0.1, 0.0)
    liq, gas = _fluids(False)
    ilaw = InterfaceLaw(
        kn=c["kn"], kt=c["kt"], friction=c["mu"], tan_dilation=c["tanpsi"],
        viscosity=c["eta"], biot=c["biot"],
    )  # fmt: skip
    fault = Fault(
        "fault", lambda x: np.isclose(x[1], 0.0), c["a0"], law, porosity=1.0,
        hydraulics="cubic",
        mechanics=FaultMechanics(_horizontal_fault_spec(), ilaw, a_res=c["a_res"]),
    )  # fmt: skip
    gdim = msh.geometry.dim
    sig = -c["sigma_n0"] * np.eye(3)
    sig[0, 1] = sig[1, 0] = c["tau0"]
    bcs = [DisplacementBC(1, i) for i in range(gdim)]
    poro = Poromechanics(
        [PoroRegion(2e10, 1e10, c["biot"], 1e11)], bcs, initial_effective_stress=sig
    )
    bnd = []
    if boundary_pressure is not None:
        bnd = [FaultStateBoundary("fault", lambda x: np.isclose(x[0], 0.0), boundary_pressure,
                                  0.0, phases=("l",))]  # fmt: skip
    fv = TwoPhaseFV(
        msh, [FVRegion(k, 0.1, law)], liq, gas, facet_tags=ft, boundaries=bnd,
        dissolution=_dissolution(1e-3), mechanics=poro, faults=[fault],
    )  # fmt: skip
    fv.set_initial(c["p0"], 0.0, 0.0)
    return fv, c


def _fault_state(fv: Any) -> dict[str, float]:
    nv = fv.fmech.nodal_values(0)
    fvv = fv.fault_values()
    return {
        "slip": float(np.mean(nv["kappa"])),
        "dp": float(np.mean(fvv["p_l"]) - _COL["p0"]),
        "aperture": float(np.mean(fv.faults.a.x.array)),
    }


# ============================================================================== MP-H2
def h2_reference(t: np.ndarray, c: dict[str, float] | None = None) -> dict[str, np.ndarray]:
    """ODE reference of the closed dilatant fault: λ̇ = ⟨τ₀ − μ(σ′_N0 − αΔp)⟩/η with the fault
    mass ā ρ(p) = a₀ ρ(p₀), ā = a₀ + tanψ λ + αΔp/k_n."""
    from scipy.integrate import solve_ivp
    from scipy.optimize import brentq

    c = c or _COL
    liq, _ = _fluids(False)
    T = np.array([293.15])

    def rho(p: float) -> float:
        return float(liq.density.evaluate(np.array([p]), T).value[0])

    m0 = c["a0"] * rho(c["p0"])

    def dp_of(lam: float) -> float:
        def g(dp: float) -> float:
            a = c["a0"] + c["tanpsi"] * lam + c["biot"] * dp / c["kn"]
            return a * rho(c["p0"] + dp) - m0

        return float(brentq(g, -0.5 * c["p0"], 0.5 * c["p0"], xtol=1e-6, rtol=1e-15))

    def rhs(_t: float, y: np.ndarray) -> list[float]:
        dp = dp_of(float(y[0]))
        over = c["tau0"] - c["mu"] * (c["sigma_n0"] - c["biot"] * dp)
        return [max(over, 0.0) / c["eta"]]

    sol = solve_ivp(rhs, (0.0, float(t[-1])), [0.0], t_eval=t, rtol=1e-11, atol=1e-18,
                    method="LSODA")  # fmt: skip
    lam = sol.y[0]
    return {"slip": lam, "dp": np.array([dp_of(float(v)) for v in lam])}


def _h2_tc(c: dict[str, float]) -> float:
    liq, _ = _fluids(False)
    cf = 1.0 / liq.density.K
    return c["eta"] * (cf * c["a0"] + c["biot"] / c["kn"]) / (c["mu"] * c["biot"] * c["tanpsi"])


def run_h2(n_steps: int, dim: int = 2) -> dict[str, Any]:
    fv, c = column_model(dim)
    t_end = 2.0 * _h2_tc(c)
    dt = t_end / n_steps
    hist = []
    for _ in range(n_steps):
        r = fv.step(dt)
        if not r.converged:
            raise RuntimeError(f"MP-H2: {r.reason}")
        hist.append(_fault_state(fv) | {"t": fv.t, "newton": r.iterations})
    return {"t_end": t_end, "history": hist}


def mp_h2(ns: Sequence[int] = (10, 20, 40)) -> dict[str, Any]:
    """Dilatant viscous slip of a closed fault vs the ODE reference; first order in Δt."""
    runs = {n: run_h2(n) for n in ns}
    t_end = runs[ns[0]]["t_end"]
    ref = h2_reference(np.array([0.0, t_end]))
    s_ref, p_ref = float(ref["slip"][-1]), float(ref["dp"][-1])
    err_s = [abs(runs[n]["history"][-1]["slip"] - s_ref) / abs(s_ref) for n in ns]
    err_p = [abs(runs[n]["history"][-1]["dp"] - p_ref) / abs(p_ref) for n in ns]
    o_s = [float(np.log2(a / b)) for a, b in itertools.pairwise(err_s)]
    o_p = [float(np.log2(a / b)) for a, b in itertools.pairwise(err_p)]
    ok = min(o_s + o_p) >= 0.9 and max(err_s[-1], err_p[-1]) <= 0.01
    return {
        "t_end": t_end,
        "slip_ref": s_ref,
        "dp_ref": p_ref,
        "slip": [runs[n]["history"][-1]["slip"] for n in ns],
        "dp": [runs[n]["history"][-1]["dp"] for n in ns],
        "err_slip": err_s,
        "err_dp": err_p,
        "orders_slip": o_s,
        "orders_dp": o_p,
        "newton_max": max(h["newton"] for n in ns for h in runs[n]["history"]),
        "criterion": "MP-H2: order ≥ 0.9 (slip, Δp), finest error ≤ 1 %",
        "passed": bool(ok),
    }


# ============================================================================== MP-H3
_H3 = {"tau0": 5.5e6, "rate": 1e6 / 86400.0, "t_end": 2.0 * 86400.0}


def h3_exact(t: np.ndarray) -> tuple[float, np.ndarray]:
    """Onset t* = (σ′_N0 − τ₀/μ)/(α r) and slip μ α r (t − t*)²/(2η) after it."""
    c = _COL
    r = _H3["rate"]
    t_star = (c["sigma_n0"] - _H3["tau0"] / c["mu"]) / (c["biot"] * r)
    lam = c["mu"] * c["biot"] * r * np.maximum(t - t_star, 0.0) ** 2 / (2.0 * c["eta"])
    return t_star, lam


def run_h3(n_steps: int) -> dict[str, Any]:
    r = _H3["rate"]
    fv, _ = column_model(
        tau0=_H3["tau0"], tanpsi=0.0, boundary_pressure=lambda t: _COL["p0"] + r * t
    )
    dt = _H3["t_end"] / n_steps
    hist = []
    for _ in range(n_steps):
        res = fv.step(dt)
        if not res.converged:
            raise RuntimeError(f"MP-H3: {res.reason}")
        hist.append(_fault_state(fv) | {"t": fv.t, "newton": res.iterations})
    # onset: back-extrapolation of √slip (linear in t after onset) from the last two steps
    t1, t2 = hist[-2]["t"], hist[-1]["t"]
    s1, s2 = np.sqrt(hist[-2]["slip"]), np.sqrt(hist[-1]["slip"])
    t_on = t1 - s1 * (t2 - t1) / (s2 - s1)
    return {"history": hist, "onset": float(t_on), "slip_end": hist[-1]["slip"]}


def mp_h3(ns: Sequence[int] = (12, 24, 48)) -> dict[str, Any]:
    """Injection-induced reactivation vs the closed form; first order in Δt."""
    runs = {n: run_h3(n) for n in ns}
    t_star, lam = h3_exact(np.array([_H3["t_end"]]))
    s_ex = float(lam[0])
    err_s = [abs(runs[n]["slip_end"] - s_ex) / s_ex for n in ns]
    err_t = [abs(runs[n]["onset"] - t_star) / t_star for n in ns]
    o_s = [float(np.log2(a / b)) for a, b in itertools.pairwise(err_s)]
    o_t = [float(np.log2(a / b)) for a, b in itertools.pairwise(err_t)]
    lag = max(abs(h["dp"] - _H3["rate"] * h["t"]) for n in ns for h in runs[n]["history"])
    return {
        "t_star": t_star,
        "slip_exact": s_ex,
        "onset": [runs[n]["onset"] for n in ns],
        "slip": [runs[n]["slip_end"] for n in ns],
        "err_onset": err_t,
        "err_slip": err_s,
        "orders_onset": o_t,
        "orders_slip": o_s,
        "max_fault_pressure_lag_Pa": float(lag),
        "criterion": "MP-H3: onset and slip errors decrease with Δt, order ≥ 0.9",
        "passed": bool(min(o_s + o_t) >= 0.9),
    }


# ============================================================================== 2D faulted box
def box_model(n: int = 4, thermal: bool = True, ghost_vertex: bool = True, shear: float = 4e6,
              dilation: float = 0.05, viscosity: float = 0.0,
              mechanical: str = "slip",
    thermoelastic_heat: bool = True, flux_scheme: Literal["tpfa", "mpfa"] | None = None,
    msh: Any = None, k_perp: float | None = None) -> Any:  # fmt: skip
    """Two-phase (thermal) compositional box [0, 2] × [0, 1] with a horizontal mechanical fault
    at y = 0.5 (through-going), a gas/heat source at the fault's left end, a liquid outlet on
    the right; bottom fixed, left u_x = 0, top loaded; initial shear growing with x so that
    part of the fault slips (MP-H4 … MP-H8)."""
    from geosimux.coupling.flow_models.compositional_fv import (
        DisplacementBC,
        FVRegion,
        Poromechanics,
        PoroRegion,
        StateBoundary,
        TractionBC,
        TwoPhaseFV,
    )
    from geosimux.coupling.flow_models.fault_flow import Fault, FaultStateBoundary, FaultThermal
    from geosimux.coupling.flow_models.fault_mechanics import FaultMechanics
    from geosimux.fractures.interface import InterfaceLaw
    from geosimux.verification.fault_benchmarks import _thermal_mode

    if msh is None:
        msh = _rect([0.0, 0.0], [2.0, 1.0], [2 * n, n], ghost_vertex=ghost_vertex)
    ft = _facet_tags(msh, {
        1: lambda x: np.isclose(x[1], 0.0),
        2: lambda x: np.isclose(x[0], 0.0),
        3: lambda x: np.isclose(x[1], 1.0),
        4: lambda x: np.isclose(x[0], 2.0),
    })  # fmt: skip
    law = BrooksCorey(5e3, 2.0, 0.1, 0.05)
    liq, gas = _fluids(False)
    if mechanical == "glued":  # MP-H1: k = 1e6 E/h, no slip, no dilation
        h = 1.0 / n
        e_mod = 9.0 * 2e9 * 1e9 / (3.0 * 2e9 + 1e9)
        ilaw = InterfaceLaw(kn=1e6 * e_mod / h, kt=1e6 * e_mod / h, friction=0.6,
                            cohesion=1e15, tensile_strength=1e15, biot=0.8)  # fmt: skip
        ratio = 1.0
    else:
        ilaw = InterfaceLaw(kn=5e10, kt=5e10, friction=0.6, tan_dilation=dilation,
                            viscosity=viscosity, biot=0.8)  # fmt: skip
        ratio = 0.8
    fm = None
    if mechanical != "none":
        fm = FaultMechanics(_horizontal_fault_spec(0.5), ilaw, a_res=1e-5, hydraulic_ratio=ratio)
    fault = Fault(
        "fault", lambda x: np.isclose(x[1], 0.5), 2e-4, BrooksCorey(2e3, 2.0, 0.05, 0.0),
        hydraulics="cubic", thermal=FaultThermal(2600.0, 850.0, 2.5) if thermal else None,
        mechanics=fm, permeability_n=k_perp,
    )  # fmt: skip

    def sigma0(x3: np.ndarray) -> np.ndarray:
        s = np.zeros((x3.shape[0], 3, 3))
        s[:, 0, 0] = s[:, 1, 1] = s[:, 2, 2] = -10e6
        s[:, 0, 1] = s[:, 1, 0] = shear * (1.0 + x3[:, 0])
        return s

    poro = Poromechanics(
        [PoroRegion(2e9, 1e9, 0.8, 1e10, thermal_expansion=1e-5 if thermal else 0.0)],
        [DisplacementBC(1, 0), DisplacementBC(1, 1), DisplacementBC(2, 0)],
        [TractionBC(3, (0.0, -2e5))],
        initial_effective_stress=sigma0,
    )
    bnd: list[Any] = [
        StateBoundary(4, 1.0e7, 0.0, phases=("l",), temperature=330.0),
        FaultStateBoundary("fault", lambda x: np.isclose(x[0], 0.0), 1.04e7, 0.4,
                           temperature=350.0),
    ]  # fmt: skip
    fv = TwoPhaseFV(
        msh, [FVRegion((2e-13, 1e-13), 0.2, law)], liq, gas, facet_tags=ft,
        gravity=(0.0, -9.81), boundaries=bnd, dissolution=_dissolution(diffusivity=1e-9),
        thermal=_thermal_mode(thermoelastic_heat=thermoelastic_heat) if thermal else None,
        mechanics=poro, faults=[fault], flux_scheme=flux_scheme,
    )  # fmt: skip
    return fv


def _box_initial(fv: Any) -> None:
    t0 = 330.0 if fv.therm is not None else None
    fv.set_initial(lambda x: 1.0e7 - 9.81e3 * (x[1] - 0.5), 0.0, 0.0, t0)


# ============================================================================== MP-H4
def mp_h4(fv: Any = None) -> dict[str, Any]:
    """Taylor test of the full residual with a mechanical fault (stick and slip nodes); ``fv``
    replaces the default box (MPF-4)."""
    rng = np.random.default_rng(31)
    fv = fv if fv is not None else box_model(n=4, viscosity=2e13)
    fv.set_initial(
        lambda x: 1e7 + 2e5 * np.sin(2 * x[0]) * np.cos(3 * x[1]) - 1e4 * x[1],
        lambda x: 0.3 + 0.15 * np.sin(1.7 * x[0] + 0.5) * np.cos(2.3 * x[1]),
        0.0,
        lambda x: 330.0 + 8.0 * np.sin(1.1 * x[0] + 0.2) * np.cos(1.9 * x[1]),
    )
    fv.update_properties()
    fs = fv.faults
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
    gd = fv.msh.geometry.dim  # B2-2 runs this on a 3D box
    u_xy = [lambda x: 1e-5 * np.sin(x[0]) * x[1], lambda x: -2e-5 * x[1] ** 2,
            lambda x: 5e-6 * np.cos(x[0]) * x[2]][:gd]  # fmt: skip
    fv.u.interpolate(lambda x: np.vstack([f(x) for f in u_xy]))
    fv.u.x.scatter_forward()
    mf = fv.fmech.faults[0]
    # a jump with opening and slip that varies along the fault (stick on the left, slip on
    # the right, where the initial shear exceeds the friction bound)
    j_xy = [lambda x: 2e-5 * (0.3 + x[0]), lambda x: 1e-5 * (1.0 + 0.5 * x[0]),
            lambda x: 5e-6 * (1.0 + x[2])][:gd]  # fmt: skip
    mf.uJ.interpolate(lambda x: np.vstack([f(x) for f in j_xy]))
    for bc in fv._bcs_J[0]:
        bc.set(mf.uJ.x.array)
    mf.uJ.x.scatter_forward()
    fv.update_properties()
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
    scales = per + per + [1e-6, 1e-7]
    dirs = [rng.uniform(-1, 1, m) * sc for m, sc in zip(sizes, scales, strict=True)]
    v = A.createVecRight()
    v.setArray(np.concatenate(dirs))
    jv = A.createVecLeft()
    A.mult(v, jv)
    jd = jv.getArray(readonly=True).copy()
    eps = [1e-2 / 2**i for i in range(6)]
    offs = np.concatenate([[0], np.cumsum(sizes)])
    rows = ["brine", "gas_component", "equilibrium", "energy"]
    names = rows + [f"fault_{k}" for k in rows] + ["momentum", "jump"]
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
    scale = {k: max(float(np.linalg.norm(r0[offs[i] : offs[i + 1]])), 1e-300)
             for i, k in enumerate(names)}  # fmt: skip
    informative = {k: o for k, o in orders.items() if rem[k][0] > 1e-12 * scale[k]}
    # stick/slip state of the GLL nodes at the base point (both must occur)
    from dolfinx import fem

    from geosimux.fractures.interface import traction_ufl

    st = mf.states
    law = traction_ufl(mf.spec.law, mf.uJ, mf.N, st["sp"], st["gd"], st["kappa"], st["t0"],
                       0.0, fv.dt)  # fmt: skip
    tmp = fem.Function(fv.fmech.Vs)
    tmp.interpolate(fem.Expression(law.mode, fv.fmech.Vs.element.interpolation_points),
                    cells0=mf.support)  # fmt: skip
    modes = tmp.x.array[mf.mask_s]
    return {
        "remainders": rem,
        "orders": orders,
        "round_off_blocks": sorted(set(orders) - set(informative)),
        "n_stick": int(np.sum(modes == 1.0)),
        "n_slip": int(np.sum(modes == 2.0)),
        "criterion": "MP-H4: order ≥ 1.9 every block",
        "passed": bool(all(min(o) >= 1.9 for o in informative.values() if o)),
    }


# ============================================================================== MP-H0
def mp_h0(record: Path = Path("benchmarks") / "results_multiphase" / "MP-G.json") -> dict[str, Any]:
    """Regression: (a) no faults, before/after Stage G (MP-G0); (b) the Stage G records."""
    from geosimux.verification import fault_benchmarks as fb

    new = fb.run_all(["MP-G0", "MP-G2", "MP-G3", "MP-G5", "MP-G6"])
    a = new.pop("MP-G0")
    if not record.exists():
        return {"passed": None, "note": f"no record {record}"}
    old = json.loads(record.read_text(encoding="utf-8"))
    worst = [0.0]
    count = [0]

    # round-off measures (Taylor remainders and orders, conservation defects, values below
    # 1e-9) are not reproducible across platforms and are judged by their own criteria
    # (post hoc after the Docker batch F–H)
    skip = ("seconds", "remainders", "orders", "rel_defect")

    def cmp(x: Any, y: Any) -> None:
        if isinstance(x, dict):
            for k in x:
                if k not in skip and k in y:
                    cmp(x[k], y[k])
        elif isinstance(x, list):
            for u, v in zip(x, y, strict=False):
                cmp(u, v)
        elif isinstance(x, float) and isinstance(y, float):
            if max(abs(x), abs(y)) < 1e-9:
                return
            count[0] += 1
            worst[0] = max(worst[0], abs(x - y) / max(abs(y), 1e-300))

    for k, v in new.items():
        cmp(v, old[k])
    ok_a = a.get("passed") is not False
    return {
        "a_no_faults": {"worst_rel": a.get("worst_rel"), "passed": a.get("passed")},
        "b_stage_g_records": {"n_values": count[0], "worst_rel": worst[0]},
        "criterion": "MP-H0: (a) ≤ 1e-10; (b) Stage G records ≤ 1e-10",
        "passed": bool(ok_a and worst[0] <= 1e-10),
    }


# ============================================================================== MP-H1
def mp_h1(t_end: float = 1e3) -> dict[str, Any]:
    """Glued fault (stiff, cohesive) vs a hydraulic-only fault: same fields to O(1/k)."""
    out = []
    n_steps = []
    for mech in ("none", "glued"):
        fv = box_model(n=4, mechanical=mech)
        _box_initial(fv)
        n_steps.append(len(fv.run(t_end, 1.0, growth=1.5, dt_max=200.0)))
        cv = fv.cell_values()
        cv["u"] = fv.u.x.array.copy()
        fvv = fv.fault_values()
        cv |= {f"fault_{k}": fvv[k] for k in ("p_l", "s_g", "T")}
        out.append(cv)
    keys = ("p_l", "s_g", "x_l", "T", "u", "fault_p_l", "fault_s_g", "fault_T")
    d = {}
    for k in keys:
        a, b = out[0][k], out[1][k]
        base = a - np.mean(a) if k in ("p_l", "T", "fault_p_l", "fault_T") else a
        d[k] = float(np.max(np.abs(a - b)) / max(float(np.max(np.abs(base))), 1e-300))
    return {
        "rel_diff": d,
        "steps": n_steps,
        "criterion": "MP-H1: ≤ 1e-5 relative (deviations from the mean for p and T)",
        "passed": bool(max(d.values()) <= 1e-5),
    }


# ============================================================================== MP-H5
def _h5_checksum(fv: Any) -> list[np.ndarray]:
    fm = fv.fmech
    return (
        [f.x.array.copy() for f in fv.unknowns]
        + fm.state_arrays()
        + [fv.faults.a.x.array.copy(), fv.faults.a_n.x.array.copy(), fv.sg_max.x.array.copy()]
    )


def mp_h5() -> dict[str, Any]:
    """A rejected step leaves fields, interface states and apertures as they were; the
    repeated step equals a fresh run."""
    ref = box_model(n=4, viscosity=2e13)
    _box_initial(ref)
    ref.run(200.0, 1.0, growth=1.5, dt_max=50.0)
    assert ref.step(20.0).converged
    fv = box_model(n=4, viscosity=2e13)
    _box_initial(fv)
    fv.run(200.0, 1.0, growth=1.5, dt_max=50.0)
    before = _h5_checksum(fv)
    fv.newton.max_iterations = 1
    r = fv.step(20.0)
    rejected = not r.converged
    after = _h5_checksum(fv)
    fv.newton.max_iterations = ref.newton.max_iterations
    assert fv.step(20.0).converged
    restored = all(np.array_equal(a, b) for a, b in zip(before, after, strict=True))
    rep = max(
        float(np.max(np.abs(a - b)))
        for a, b in zip(_h5_checksum(fv), _h5_checksum(ref), strict=True)
    )
    return {
        "step_rejected": rejected,
        "restored": restored,
        "repeat_max_diff": rep,
        "criterion": "MP-H5: restored bit-identically; repeat = fresh run",
        "passed": bool(rejected and restored and rep == 0.0),
    }


# ============================================================================== MP-H6
def mp_h6(t_end: float = 4e3, fv: Any = None,
          after_accept: Callable[[Any], None] | None = None) -> dict[str, Any]:  # fmt: skip
    """Per-step balance with an opening and slipping fault (aperture-dependent storage).

    Without the skeleton's thermoelastic heat, which is a volumetric energy source and not a
    boundary flux (post hoc)."""
    from geosimux.verification.fault_benchmarks import balance_run

    if fv is None:
        fv = box_model(n=4, viscosity=2e13, thermoelastic_heat=False)
    _box_initial(fv)
    worst, steps = balance_run(fv, t_end, 1.0, 1.5, 500.0, after_accept=after_accept)
    nv = fv.fmech.nodal_values(0)
    a = fv.faults.a.x.array
    return {
        "rel_defect": worst,
        "steps": len(steps),
        "newton_max": max(s.iterations for s in steps),
        "max_slip": float(np.max(nv["kappa"])),
        "aperture_range": [float(np.min(a)), float(np.max(a))],
        "max_sg_fault": float(np.max(fv.fault_values()["s_g"])),
        "criterion": "MP-H6: ≤ 1e-10 relative per step",
        "passed": bool(max(worst.values()) <= 1e-10),
    }


# ============================================================================== MP-H7
def mp_h7(n_steps: int = 10) -> dict[str, Any]:
    """MP-H2 extruded to 3D: equals 2D."""
    a = run_h2(n_steps, dim=2)["history"]
    b = run_h2(n_steps, dim=3)["history"]
    d = {k: max(abs(x[k] - y[k]) / max(abs(x[k]), 1e-300) for x, y in zip(a, b, strict=True))
         for k in ("slip", "dp", "aperture")}  # fmt: skip
    return {"rel_diff": d, "criterion": "MP-H7: ≤ 1e-8", "passed": bool(max(d.values()) <= 1e-8)}


# ============================================================================== MP-H8
def distorted_box_mesh(n: int = 4, delta: float = 0.4, ghost_vertex: bool = True) -> Any:
    """The MP-H box mesh with the interior nodes moved by δ h sin(πx/2) sin(2πy): the
    boundaries and the fault line y = 0.5 are kept, the cells next to the fault are skewed
    (MPF-4 … MPF-6)."""
    msh = _rect([0.0, 0.0], [2.0, 1.0], [2 * n, n], ghost_vertex=ghost_vertex)
    x = msh.geometry.x
    h = 1.0 / n
    x[:, 0] += delta * h * np.sin(np.pi * x[:, 0] / 2.0) * np.sin(2.0 * np.pi * x[:, 1])
    return msh


def h8_dump(path: Path, t_end: float = 2e3, traction: bool = False,
            distorted: bool = False) -> None:  # fmt: skip
    """MP-H8 run and dump; ``traction`` adds the fault-traction diagnostics (MP-T2);
    ``distorted`` uses the distorted box with MPFA (MPF-6)."""
    from mpi4py import MPI

    if distorted:
        fv = box_model(n=4, viscosity=2e13, flux_scheme="mpfa", msh=distorted_box_mesh())
    else:
        fv = box_model(n=4, viscosity=2e13)
    _box_initial(fv)
    fv.run(t_end, 1.0, growth=1.5, dt_max=500.0)
    comm = fv.msh.comm
    out: dict[str, np.ndarray] = {}
    nv = fv.fmech.nodal_values(0)
    nodal = {"x": nv["x"][:, :2], "kappa": nv["kappa"], "gd": nv["gd"]}
    groups: list[tuple[str, dict[str, np.ndarray]]] = [
        ("m", fv.cell_values()), ("f", fv.fault_values()), ("n", nodal),
    ]  # fmt: skip
    if traction:
        td = fv.fmech.traction_diagnostics(0)
        tvals = {"x": td["x"][:, :2], "sigma_n": td["sigma_n"], "tau_x": td["tau"][:, 0]}
        tvals |= {"tau_y": td["tau"][:, 1], "U": td["U"]}
        groups.append(("t", tvals))
    for tag, vals in groups:
        g = comm.gather(vals, root=0)
        if comm.rank == 0:
            x = np.vstack([d_["x"] for d_ in g])
            keys = [k for k in vals if k not in ("x", "fault")]
            xr = np.round(x, 9)
            _, first = np.unique(xr, axis=0, return_index=True)  # Γ nodes shared by ranks
            order = first[np.lexsort(xr[first].T[::-1])]
            for k in keys:
                out[f"{tag}_{k}"] = np.concatenate([d_[k] for d_ in g])[order]
    fs = fv.faults
    counts = comm.gather(int(fs.n_own), root=0)
    if comm.rank == 0:
        out["owned_fault_cells_per_rank"] = np.array(counts)
        save: Any = np.savez
        save(path, **out)
        print("dumped", path, MPI.COMM_WORLD.size)


def mp_h8(workdir: Path = Path("build") / "faults") -> dict[str, Any]:
    """1 vs 2 ranks with a slipping, opening fault split between the ranks."""
    import os
    import subprocess
    import sys

    workdir.mkdir(parents=True, exist_ok=True)
    files = {k: workdir / f"h8_{k}.npz" for k in ("np1", "np2")}
    cmd = [sys.executable, "-m", "geosimux.verification.fault_mech_benchmarks", "h8-dump"]
    env = dict(os.environ)
    subprocess.run([*cmd, str(files["np1"])], check=True, env=env)
    subprocess.run(["mpirun", "-n", "2", *cmd, str(files["np2"])], check=True, env=env)
    a, b = np.load(files["np1"]), np.load(files["np2"])
    key = "owned_fault_cells_per_rank"
    diff = {k: _rel(b[k], a[k]) for k in a.files if k != key}
    return {
        "rel_diff": diff,
        "owned_fault_cells_per_rank_np2": b[key].tolist(),
        "criterion": "MP-H8: ≤ 1e-10 relative",
        "passed": bool(max(diff.values()) <= 1e-10),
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
        "MP-H0": mp_h0,
        "MP-H2": mp_h2,
        "MP-H3": mp_h3,
        "MP-H4": mp_h4,
        "MP-H1": mp_h1,
        "MP-H5": mp_h5,
        "MP-H6": mp_h6,
        "MP-H7": mp_h7,
        "MP-H8": mp_h8,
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
    if argv and argv[0] == "h8-dump":
        h8_dump(Path(argv[1]), traction="traction" in argv[2:], distorted="distorted" in argv[2:])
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
        name = "MP-H.json" if not only else "MP-H_" + "_".join(only) + ".json"
        (args.out / name).write_text(
            json.dumps(res, indent=1, ensure_ascii=False, default=_json_default) + "\n",
            encoding="utf-8",
        )
    return 0 if all(v.get("passed", True) is not False for v in res.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
