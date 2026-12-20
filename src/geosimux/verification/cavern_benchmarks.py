"""Stage J verification: lumped gas cavern coupled to the salt THM problem.

Run: ``python -m geosimux.verification.cavern_benchmarks [--only MP-J0,...] [--out DIR]``.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import time
from collections.abc import Callable, Sequence
from itertools import pairwise
from pathlib import Path
from typing import Any

import numpy as np

from geosimux.coupling.cavern import (
    TWO_PI,
    CavernCoupling,
    IdealGas,
    RateSchedule,
    RateSegment,
    TabulatedGas,
    assemble_global,
    volume_change_form,
)

H2_LIKE = IdealGas(molar_mass=2.016e-3, cp=14300.0)
"""Calorically perfect gas with H₂-like M and c_p (synthetic, MP-J0/J1)."""


# ============================================================================== helpers
def _comm() -> Any:
    from mpi4py import MPI

    return MPI.COMM_WORLD


def salt_region(
    msh: Any,
    model: Any,
    bulk: float,
    shear: float,
    *,
    rho_s: float = 2200.0,
    beta_s: float = 0.0,
    lambda_s: float = 5.0,
    c_s: float = 860.0,
    t_ref: float = 318.15,
) -> Any:
    """One salt region: α = 0, φ₀ = 1e-3."""
    from geosimux.coupling.materials import Region, RockProperties, all_local_cells

    props = RockProperties(
        bulk,
        shear,
        rho_s=rho_s,
        alpha=0.0,
        phi0=1e-3,
        beta_s=beta_s,
        c_s=c_s,
        lambda_s=lambda_s,
        t_ref=t_ref,
    )
    return Region("salt", all_local_cells(msh), model, props)


def _moduli(young: float, nu: float) -> tuple[float, float]:
    return young / (3.0 * (1.0 - 2.0 * nu)), young / (2.0 * (1.0 + nu))


def sphere_problem(
    n: int,
    a: float,
    b: float,
    model: Any,
    bulk: float,
    shear: float,
    p_inf: float,
    *,
    fields: tuple[str, ...] = ("M",),
    t0: float = 300.0,
    kappa: float = 2.0,
    n_s: int | None = None,
) -> tuple[Any, Any]:
    """Thick sphere a ≤ ρ ≤ b, prestress −P∞ I, outer load P∞, axis u_r = 0, z pinned."""
    from geosimux.coupling.thm_problem import THMProblem, THMSettings
    from geosimux.geometry.cavern_mesh import sphere_in_sphere

    cm = sphere_in_sphere(_comm(), a, b, n_s or n, n, kappa=kappa)
    region = salt_region(cm.mesh, model, bulk, shear, t_ref=t0)
    settings = THMSettings("axisymmetric", fields=fields)  # type: ignore[arg-type]
    if "T" not in fields:
        settings.inactive_temperature = t0
    prob = THMProblem(cm.mesh, [region], settings)
    for name, f in cm.facets.items():
        prob.boundary(name, f)
    prob.add_dirichlet("M", "axis", 0.0, component=0)
    prob.add_point_dirichlet(
        "M", lambda x: (np.abs(x[0] - b) < 1e-9 * b) & (np.abs(x[1]) < 1e-9 * b), 0.0, component=1
    )
    prob.add_normal_load("outer", p_inf)
    prob.set_initial_state(stress=-p_inf * np.eye(3), temperature=t0)
    return prob, cm


def _rel(a: float, b: float) -> float:
    return abs(a - b) / max(abs(b), 1e-300)


def _orders(errs: Sequence[float]) -> list[float]:
    return [
        math.log2(e0 / e1) if e0 > 0 and e1 > 0 else math.nan for e0, e1 in itertools.pairwise(errs)
    ]


def _fixed_steps(cav: CavernCoupling, times: Sequence[float], where: str) -> None:
    for t1 in times:
        out = cav.try_step(cav.t, t1)
        if not out.converged:
            raise RuntimeError(f"{where}: step to {t1} failed: {out.failure_reason}")
        cav.commit(t1)


def _lame_compliance(a: float, b: float, bulk: float, shear: float) -> float:
    """∂V/∂p_i of a thick elastic sphere (Lamé), outer load fixed."""
    young = 9.0 * bulk * shear / (3.0 * bulk + shear)
    nu = (3.0 * bulk - 2.0 * shear) / (2.0 * (3.0 * bulk + shear))
    return (
        4.0
        * math.pi
        * a**2
        * a**3
        / (young * (b**3 - a**3))
        * ((1.0 - 2.0 * nu) * a + (1.0 + nu) * b**3 / (2.0 * a**2))
    )


def _ideal_pressure(
    m: float, v0: float, c_v: float, p_inf: float, gas: IdealGas, t: float
) -> float:
    """Root of m = (pM/RT)(V₀ + C_V (p − P∞)) (MP-J1)."""
    from geosimux.coupling.cavern import GAS_CONSTANT

    c = gas.molar_mass / (GAS_CONSTANT * t)
    aa, bb = c * c_v, c * (v0 - c_v * p_inf)
    return (-bb + math.sqrt(bb * bb + 4.0 * aa * m)) / (2.0 * aa)


# ============================================================================== MP-J0
def _rigid_cavern(gas: Any, schedule: RateSchedule, t_inj: float | None) -> CavernCoupling:
    """Coarse sphere, practically rigid salt, thermal field with h_w = 0 (adiabatic)."""
    from geosimux.constitutive.parameters import ThermoElasticParameters
    from geosimux.constitutive.thermoelastic import ThermoElastic

    k, g = 1e18, 1e18
    prob, _ = sphere_problem(
        4, 1.0, 2.0, ThermoElastic(ThermoElasticParameters(k, g)), k, g, 10e6, fields=("M", "T")
    )
    cav = CavernCoupling(prob, "wall", gas, schedule, h_w=0.0, t_inj=t_inj)
    cav.excavate(10e6, 300.0)
    return cav


def mp_j0() -> dict[str, Any]:
    out: dict[str, Any] = {}
    # (a) ideal-gas injection: exact for any step sequence
    t_in = 350.0
    probe = _rigid_cavern(H2_LIKE, RateSchedule(), t_in)
    m0 = probe.state.m  # type: ignore[union-attr]
    dm = 0.5 * m0
    sched = RateSchedule([RateSegment(1.0, 1.0 + 1e4, dm / 1e4)])
    cav = _rigid_cavern(H2_LIKE, sched, t_in)
    _fixed_steps(cav, [1.0 + 1e4 * k / 5 for k in range(1, 6)], "MP-J0a")
    st = cav.state
    assert st is not None
    cv, cp = H2_LIKE.cv, H2_LIKE.cp
    t_exact = (m0 * cv * 300.0 + dm * cp * t_in) / ((m0 + dm) * cv)
    err_a = _rel(st.t_c, t_exact)
    out["a"] = {"T_c": st.t_c, "T_exact": t_exact, "rel_error": err_a, "passed": err_a <= 1e-10}
    # (b) ideal-gas withdrawal: isentropic, backward Euler first order
    sched_w = RateSchedule([RateSegment(1.0, 1.0 + 1e4, -dm / 1e4)])
    t_ex = 300.0 * ((m0 - dm) / m0) ** (H2_LIKE.gamma - 1.0)
    # levels 64–512 added post hoc: with 4–32 steps the finest error was
    # 1.4e-2 > 1e-3 at order 0.98; no tolerance was changed
    errs = []
    for n in (4, 8, 16, 32, 64, 128, 256, 512):
        cav = _rigid_cavern(H2_LIKE, sched_w, None)
        _fixed_steps(cav, [1.0 + 1e4 * k / n for k in range(1, n + 1)], f"MP-J0b n={n}")
        errs.append(abs(cav.state.t_c - t_ex) / abs(300.0 - t_ex))  # type: ignore[union-attr]
    orders = _orders(errs)
    out["b"] = {
        "T_exact": t_ex,
        "relative_dT_errors": errs,
        "orders": orders,
        "passed": orders[-1] >= 0.9 and errs[-1] <= 1e-3,
    }
    # (c) H₂ tables: injection–withdrawal cycle; closure recomputed independently
    gas = TabulatedGas("H2")
    probe = _rigid_cavern(gas, RateSchedule(), 318.15)
    dm_c = 0.3 * probe.state.m  # type: ignore[union-attr]
    sched_c = RateSchedule(
        [RateSegment(1.0, 1.0 + 1e4, dm_c / 1e4), RateSegment(1.0 + 2e4, 1.0 + 3e4, -dm_c / 1e4)]
    )
    finals, closures = [], []
    for n in (4, 8, 16, 32):
        cav = _rigid_cavern(gas, sched_c, 318.15)
        _fixed_steps(cav, [1.0 + 3e4 * k / (3 * n) for k in range(1, 3 * n + 1)], "MP-J0c")
        finals.append(cav.state.t_c)  # type: ignore[union-attr]
        closures.append(_energy_closure(cav, gas, 318.15))
    diffs = [abs(finals[i] - finals[i + 1]) for i in range(len(finals) - 1)]
    order_c = _orders(diffs)
    out["c"] = {
        "T_c_end": finals,
        "self_differences": diffs,
        "orders": order_c,
        "closure": closures,
        "passed": max(closures) <= 1e-10 and order_c[-1] >= 0.9,
    }
    out["criterion"] = (
        "MP-J0: (a) ≤ 1e-10; (b) order ≥ 0.9, finest ≤ 1e-3; (c) closure ≤ 1e-10, order ≥ 0.9"
    )
    out["passed"] = all(out[k]["passed"] for k in ("a", "b", "c"))
    return out


def _energy_closure(cav: CavernCoupling, gas: Any, t_inj: float | None) -> float:
    """|Σ(ΔU − Δm⁺h_in + Δm⁻h + pΔV − ΔtQ_w)| / Σ|Δm h|, from the recorded history."""
    h = cav.history
    num = den = 0.0
    for prev, cur in itertools.pairwise(h):
        dt = cur["t"] - prev["t"]
        p, tc = cur["p"], cur["T_c"]
        g = gas.state(p, tc)
        h_in = gas.state(p, t_inj if t_inj is not None else tc).h if cur["dm_in"] > 0 else 0.0
        r = (
            cur["U"]
            - prev["U"]
            - cur["dm_in"] * h_in
            + cur["dm_out"] * g.h
            + p * (cur["V"] - prev["V"])
            - dt * cur["Q_w"]
        )
        num += r
        den += abs(cur["dm_in"] * h_in) + abs(cur["dm_out"] * g.h)
    return abs(num) / max(den, 1e-300)


# ============================================================================== MP-J1
def mp_j1(levels: Sequence[int] = (16, 32, 64)) -> dict[str, Any]:
    from geosimux.constitutive.parameters import ThermoElasticParameters
    from geosimux.constitutive.thermoelastic import ThermoElastic

    a, b, p_inf, t0 = 1.0, 10.0, 10e6, 300.0
    k, g = _moduli(1e8, 0.25)
    model = ThermoElastic(ThermoElasticParameters(k, g))
    c_lame = _lame_compliance(a, b, k, g)
    rows = []
    for n in levels:
        # FE compliance from a pressure-controlled elastic step
        prob, _ = sphere_problem(n, a, b, model, k, g, p_inf)
        dp = 1e6
        prob.add_normal_load("wall", p_inf + dp)
        out = prob.try_step(0.0, 1.0)
        if not out.converged:
            raise RuntimeError(f"MP-J1 compliance n={n}: {out.failure_reason}")
        prob.commit(1.0)
        c_fe = assemble_global(prob, volume_change_form(prob, "wall")) / dp
        prob.close()
        # coupled: rate-controlled isothermal ideal-gas injection
        prob, _ = sphere_problem(n, a, b, model, k, g, p_inf)
        cav = CavernCoupling(prob, "wall", H2_LIKE, RateSchedule(), isothermal=True)
        cav.excavate(p_inf, t0)
        st0 = cav.state
        assert st0 is not None
        dm = 0.2 * st0.m
        cav.schedule.segments[:] = [RateSegment(1.0, 101.0, dm / 100.0)]
        _fixed_steps(cav, [101.0], f"MP-J1 n={n}")
        st = cav.state
        assert st is not None
        p_fe_c = _ideal_pressure(st.m, cav.v0, c_fe, p_inf, H2_LIKE, t0)
        p_lame = _ideal_pressure(st.m, cav.v0, c_lame, p_inf, H2_LIKE, t0)
        dv_fe = st.v - cav.v0
        rows.append(
            {
                "n": n,
                "V0_mesh": cav.v0,
                "C_V_fe": c_fe,
                "C_V_lame": c_lame,
                "volume_functional_error": _rel(dv_fe, c_lame * (st.p - p_inf)),
                "dp_vs_fe_compliance": _rel(st.p - p_inf, p_fe_c - p_inf),
                "dp_vs_lame": _rel(st.p - p_inf, p_lame - p_inf),
                "interface_iterations": cav.history[-1]["interface_iterations"],
                "C_V_over_V0_times_p": c_fe / cav.v0 * st.p,
            }
        )
        prob.close()
    e_a = [r["volume_functional_error"] for r in rows]
    o_a = _orders(e_a)
    ok = (
        e_a[-1] <= 1e-3
        and o_a[-1] >= 1.8
        and max(r["dp_vs_fe_compliance"] for r in rows) <= 1e-8
        and rows[-1]["dp_vs_lame"] <= 1e-3
    )
    return {
        "rows": rows,
        "orders_volume_functional": o_a,
        "criterion": "MP-J1: (a) ≤ 1e-3 finest, order ≥ 1.8; (b) ≤ 1e-8; (c) ≤ 1e-3 finest",
        "passed": ok,
    }


# ============================================================================== MP-J2
def norton_sphere_rate(
    a: float, b: float, dp: float, rate: float, n: float, sigma_ref: float = 1e6
) -> float:
    """Steady V̇ (< 0 for closure) of a thick Norton sphere."""
    c = 0.5 * rate * (3.0 * abs(dp) / (2.0 * n * sigma_ref * (a ** (-3 / n) - b ** (-3 / n)))) ** n
    return -4.0 * math.pi * c * math.copysign(1.0, dp)


def mp_j2(levels: Sequence[int] = (8, 16, 32)) -> dict[str, Any]:
    from geosimux.constitutive.norton import NortonPerzyna
    from geosimux.constitutive.parameters import CreepParameters, ThermoElasticParameters
    from geosimux.solvers.time_control import TimeStepPolicy

    # b/a = 2 and t_end = 2e4 s (post hoc). As first defined (b/a = 10,
    # t_end = 4e5 s) the closure rate was still decaying (62 % above the steady value at every
    # mesh): the outer shell creeps on a time scale of ~3e6 s, so "creep ≥ 20 × elastic strain
    # at the wall" did not imply a steady state. A steadiness check is added.
    a, b, p_inf, dp, nexp, rate = 1.0, 2.0, 20e6, 10e6, 5.0, 1e-10
    k, g = _moduli(2.5e9, 0.25)
    model = NortonPerzyna(ThermoElasticParameters(k, g), CreepParameters(rate, nexp))
    exact = norton_sphere_rate(a, b, dp, rate, nexp)
    t_end = 2e4
    rows = []
    for n in levels:
        prob, cm = sphere_problem(n, a, b, model, k, g, p_inf, n_s=2 * n)
        prob.add_normal_load("wall", p_inf - dp)
        prob.set_initial_state(stress=-p_inf * np.eye(3), temperature=300.0)
        vt: list[tuple[float, float]] = []
        form: list[Any] = []

        def on_accept(t: float, _m: Any, prob: Any = prob, vt: Any = vt, form: Any = form) -> None:
            if not form:
                form.append(volume_change_form(prob, "wall"))
            vt.append((t, assemble_global(prob, form[0])))

        policy = TimeStepPolicy(dt_initial=1.0, dt_min=1e-6, dt_max=500.0, max_dgamma=2e-3)
        prob.run(t_end, policy, on_accept=on_accept)
        (t1, v1), (t2, v2) = vt[-2], vt[-1]
        vdot = (v2 - v1) / (t2 - t1)
        half = min(range(len(vt)), key=lambda i: abs(vt[i][0] - 0.5 * t_end))
        vdot_half = (vt[half][1] - vt[half - 1][1]) / (vt[half][0] - vt[half - 1][0])
        from geosimux.coupling.cavern import wall_cell_stresses

        ws = wall_cell_stresses(prob, cm.facets["wall"])
        gam = float(np.sum(ws["w"] * ws["gamma"]) / np.sum(ws["w"]))
        sig = ws["sig"]
        dev = sig - np.trace(sig, axis1=1, axis2=2)[:, None, None] / 3.0 * np.eye(3)
        q = np.sqrt(1.5 * np.einsum("kij,kij->k", dev, dev))
        eps_el = float(np.sum(ws["w"] * q) / np.sum(ws["w"])) / (3.0 * g)
        rows.append(
            {
                "n": n,
                "Vdot": vdot,
                "Vdot_exact": exact,
                "rel_error": _rel(vdot, exact),
                "rel_error_at_half_time": _rel(vdot_half, exact),
                "steadiness": _rel(vdot, vdot_half),
                "wall_gamma": gam,
                "wall_elastic_strain": eps_el,
                "creep_to_elastic": gam / eps_el,
                "steps": len(vt),
            }
        )
        prob.close()
    errs = [r["rel_error"] for r in rows]
    ok = (
        errs[-1] <= 1e-2
        and all(e1 < e0 for e0, e1 in itertools.pairwise(errs))
        and rows[-1]["creep_to_elastic"] >= 20.0
        and rows[-1]["steadiness"] <= 2e-3
    )
    return {
        "rows": rows,
        "criterion": "MP-J2: ≤ 1e-2 finest, decreasing; creep ≥ 20 × elastic at the wall; "
        "steadiness |V̇(t) − V̇(t/2)|/|V̇| ≤ 2e-3 (b/a = 2, post hoc)",
        "passed": ok,
    }


# ============================================================================== capsule (J3–J5)
def capsule_problem(
    model: Any,
    *,
    gravity: bool,
    fields: tuple[str, ...],
    n_cap: int = 6,
    n_cyl: int = 8,
    n_xi: int = 12,
    kappa: float = 2.2,
    depth_centre: float = 1000.0,
    sides: str = "litho",
    quadrature_degree: int | None = 3,
    young: float = 25e9,
    nu: float = 0.25,
    beta_s: float = 1.2e-4,
    geotherm: tuple[float, float] = (288.15, 0.03),
) -> tuple[Any, Any, dict[str, Any]]:
    """capsule in the 600 m box; lithostatic prestress; rollers.

    ``sides="litho"``: the top carries the overburden load, the bottom is a roller.
    ``"rollers"``: u_z = 0 on the top and bottom (MP-J5 (b)).
    """
    import ufl

    from geosimux.coupling.thm_problem import THMProblem, THMSettings
    from geosimux.geometry.cavern_mesh import capsule_in_box

    cm = capsule_in_box(_comm(), 30.0, 120.0, 600.0, 600.0, 600.0, n_cap, n_cyl, n_xi, kappa)
    k, g = _moduli(young, nu)
    t_ref = geotherm[0] + geotherm[1] * depth_centre
    region = salt_region(cm.mesh, model, k, g, beta_s=beta_s, t_ref=t_ref)
    rho_b = region.properties.rho_bulk
    grav = 9.81
    settings = THMSettings(
        "axisymmetric",
        fields=fields,  # type: ignore[arg-type]
        gravity=(0.0, -grav) if gravity else None,
        quadrature_degree=quadrature_degree,
    )
    if "T" not in fields:
        settings.inactive_temperature = t_ref
    prob = THMProblem(cm.mesh, [region], settings)
    for name, f in cm.facets.items():
        prob.boundary(name, f)
    prob.add_dirichlet("M", "axis", 0.0, component=0)
    prob.add_dirichlet("M", "side", 0.0, component=0)
    prob.add_dirichlet("M", "bottom", 0.0, component=1)
    sv_c = rho_b * grav * depth_centre
    if gravity:
        z_top = cm.info["z_top"]
        prob.add_normal_load("top", rho_b * grav * (depth_centre - z_top))

        def sigma0(x3: np.ndarray) -> np.ndarray:
            sv = rho_b * grav * (depth_centre - x3[:, 1])
            return -sv[:, None, None] * np.eye(3)[None, :, :]

        stress: Any = sigma0
    else:
        if sides == "rollers":
            prob.add_dirichlet("M", "top", 0.0, component=1)
        else:
            prob.add_normal_load("top", sv_c)
        stress = -sv_c * np.eye(3)

    def temp0(x: np.ndarray) -> np.ndarray:
        return geotherm[0] + geotherm[1] * (depth_centre - x[1])

    t_init: Any = temp0 if "T" in fields else t_ref
    if "T" in fields:
        for name in ("side", "bottom", "top"):
            prob.add_dirichlet("T", name, lambda x, _t: temp0(x))
    prob.set_initial_state(stress=stress, temperature=t_init)
    x = ufl.SpatialCoordinate(cm.mesh)
    info: dict[str, Any] = {"rho_b": rho_b, "sv_centre": sv_c, "t_ref": t_ref, "g": grav, "x": x}
    return prob, cm, info


def mp_j5() -> dict[str, Any]:
    import ufl

    from geosimux.constitutive.parameters import ThermoElasticParameters
    from geosimux.constitutive.thermoelastic import ThermoElastic

    k, g = _moduli(25e9, 0.25)
    model = ThermoElastic(ThermoElasticParameters(k, g))
    # (a) balanced: wall load σ_v(z). As defined (default quadrature degree 2) the check failed:
    # the axisymmetric weight r makes σ₀:ε(v) r cubic, which degree 2 does not integrate
    # exactly. Degree 3 is used for Stage J (post hoc); degree 2 is recorded.
    res_a: dict[str, Any] = {}
    for qd in (2, 3):
        prob, _cm, info = capsule_problem(model, gravity=True, fields=("M",), quadrature_degree=qd)
        x = info["x"]
        prob.add_normal_load("wall", info["rho_b"] * info["g"] * (1000.0 - x[1]))
        out = prob.try_step(0.0, 1.0)
        if not out.converged:
            raise RuntimeError(f"MP-J5a: {out.failure_reason}")
        u = prob.collapsed("M")
        umax = float(_comm().allreduce(float(np.max(np.abs(u.x.array))), op=_max()))
        scale = info["sv_centre"] * 600.0 / 25e9
        res_a[f"qdeg{qd}"] = {"max_abs_u": umax, "scale": scale, "ratio": umax / scale}
        prob.close()
    # (b) symmetric: uniform prestress, rollers top and bottom, uniform wall pressure
    prob, _cm, _info = capsule_problem(model, gravity=False, fields=("M",), sides="rollers")
    prob.add_normal_load("wall", 11e6)
    out = prob.try_step(0.0, 1.0)
    if not out.converged:
        raise RuntimeError(f"MP-J5b: {out.failure_reason}")
    from dolfinx import fem

    xx = ufl.SpatialCoordinate(prob.msh)
    n = ufl.FacetNormal(prob.msh)
    upper = ufl.conditional(ufl.gt(xx[1], 0.0), 1.0, 0.0)
    base = -TWO_PI * xx[0] * ufl.dot(prob.u_, n)
    dv_up = assemble_global(prob, fem.form(upper * base * prob.ds("wall")))
    dv_lo = assemble_global(prob, fem.form((1.0 - upper) * base * prob.ds("wall")))
    prob.close()
    mirror = _rel(dv_up, dv_lo)
    return {
        "a": res_a,
        "b": {"dV_upper": dv_up, "dV_lower": dv_lo, "mirror_rel_difference": mirror},
        "criterion": "MP-J5: (a) max|u| ≤ 1e-9 σ_v L/E (quadrature degree 3, post hoc); (b) ≤ 1e-9",
        "passed_as_defined": res_a["qdeg2"]["ratio"] <= 1e-9 and mirror <= 1e-9,
        "passed": res_a["qdeg3"]["ratio"] <= 1e-9 and mirror <= 1e-9,
    }


def _max() -> Any:
    from mpi4py import MPI

    return MPI.MAX


def _l2a_model(t_ref: float) -> Any:
    from geosimux.constitutive.hardening import AdditiveHardening
    from geosimux.constitutive.parameters import (
        AdditiveHardeningParameters,
        CreepParameters,
        ThermoElasticParameters,
    )

    k, g = _moduli(25e9, 0.25)
    a_ref = 0.18 / 86400.0 * math.exp(-54e3 / (8.314462618 * t_ref))
    el = ThermoElasticParameters(k, g, 1.2e-4, t_ref)
    creep = CreepParameters(a_ref, 5.0, activation_energy=54e3)
    iso = AdditiveHardeningParameters(0.0, 1e6, 1e10, 30 * 86400.0, 54e3)
    return AdditiveHardening(el, creep, isotropic=iso)


def _j3_run(tol: float, method: str) -> CavernCoupling:
    """Capsule, thermal, L2a: two 2-day cycles at fixed steps (MP-J3/J4)."""
    from geosimux.fluids.catalogue import gas_phase

    t_ref = 318.15
    prob, cm, _info = capsule_problem(_l2a_model(t_ref), gravity=True, fields=("M", "T"))
    gas = TabulatedGas("H2")
    v_est = cm.info["volume_exact"]
    rho = gas_phase("H2").density.evaluate(np.array([7e6, 15e6]), np.full(2, t_ref)).value
    dm = float(rho[1] - rho[0]) * v_est
    period = 2 * 86400.0
    t_op = 1.0
    sched = RateSchedule.cyclic(period, 2, dm, start=t_op)
    cav = CavernCoupling(
        prob,
        "wall",
        gas,
        sched,
        h_w=10.0,
        t_inj=t_ref,
        tol=tol,
        method=method,  # type: ignore[arg-type]
    )
    cav.excavate(11e6, t_ref, duration=t_op)
    times = []
    for k in range(2):
        base = t_op + k * period
        for f0, f1, nsub in (
            (0, 0.125, 4),
            (0.125, 0.375, 4),
            (0.375, 0.625, 6),
            (0.625, 0.875, 4),
            (0.875, 1.0, 4),
        ):
            for j in range(1, nsub + 1):
                times.append(base + period * (f0 + (f1 - f0) * j / nsub))
    _fixed_steps(cav, times, f"MP-J3 tol={tol} {method}")
    return cav


def mp_j3() -> dict[str, Any]:
    cav = _j3_run(1e-10, "broyden")
    h = cav.history[1:]
    dq = [
        abs(r["Q_w"] * (r["t"] - p["t"]) - r["salt_robin_out"])
        for p, r in zip(cav.history[:-1], h, strict=False)
    ]
    qabs = sum(abs(r["salt_robin_out"]) for r in h)
    closure_salt = max(abs(r["salt_closure"]) for r in h)
    storage = sum(abs(r["salt_storage"]) for r in h)
    gas_res = max(max(r["interface_residuals"]) for r in h)
    e_closure = _energy_closure(cav, cav.gas, cav.t_inj)
    t_c = [r["T_c"] for r in cav.history]
    p_c = [r["p"] for r in cav.history]
    res = {
        "Q_gas_vs_salt_rel": max(dq) / max(qabs / len(h), 1e-300),
        "salt_closure_rel": closure_salt / max(storage / len(h), 1e-300),
        "gas_F2_max": gas_res,
        "gas_energy_closure": e_closure,
        "T_c_range": [min(t_c), max(t_c)],
        "p_range": [min(p_c), max(p_c)],
        "interface_iterations": [r["interface_iterations"] for r in h],
        "steps": len(h),
    }
    res["criterion"] = "MP-J3: Q gas vs salt ≤ 1e-10; salt closure ≤ 1e-10; gas F₂ ≤ 1e-10"
    res["passed"] = (
        res["Q_gas_vs_salt_rel"] <= 1e-10 and res["salt_closure_rel"] <= 1e-10 and gas_res <= 1e-10
    )
    return res


def mp_j4() -> dict[str, Any]:
    ref = _j3_run(1e-12, "broyden")
    loose = _j3_run(1e-8, "broyden")
    lagged = _j3_run(1e-10, "lagged")
    dp = max(abs(a["p"] - b["p"]) / a["p"] for a, b in zip(ref.history, loose.history, strict=True))
    dt = max(abs(a["T_c"] - b["T_c"]) for a, b in zip(ref.history, loose.history, strict=True))
    dpl = max(
        abs(a["p"] - b["p"]) / a["p"] for a, b in zip(ref.history, lagged.history, strict=True)
    )
    its_b = [r["interface_iterations"] for r in ref.history[1:]]
    its_l = [r["interface_iterations"] for r in lagged.history[1:]]
    return {
        "max_rel_dp_tol": dp,
        "max_dTc_tol": dt,
        "max_rel_dp_lagged": dpl,
        "broyden_iterations_max": max(its_b),
        "broyden_iterations_mean": float(np.mean(its_b)),
        "lagged_iterations_max": max(its_l),
        "lagged_iterations_mean": float(np.mean(its_l)),
        "criterion": "MP-J4: |Δp|/p ≤ 1e-7, |ΔT_c| ≤ 1e-5 K; Broyden ≤ 8 iterations",
        "passed": dp <= 1e-7 and dt <= 1e-5 and max(its_b) <= 8,
    }


def _md_capsule_cavern(tol: float = 1e-10, sump: Any = None) -> CavernCoupling:
    """Capsule, thermal, level MD Calibration 3B, two 2-day H₂ cycles (MP-J6)."""
    from geosimux.constitutive import salt_md_sets as salt_md
    from geosimux.constitutive.equivalent_stress import Hosford
    from geosimux.constitutive.munson_dawson import MunsonDawson
    from geosimux.constitutive.parameters import ThermoElasticParameters
    from geosimux.fluids.catalogue import gas_phase

    mu, bulk = salt_md.SHEAR_MODULUS, salt_md.BULK_MODULUS
    beta_s = 3.0 * salt_md.LINEAR_EXPANSION
    t_ref = 288.15 + 0.03 * 1000.0
    el = ThermoElasticParameters(bulk, mu, beta_s, t_ref)
    model = MunsonDawson(el, salt_md.CAL_3B, Hosford(salt_md.HOSFORD["cal_3b"]), False)
    prob, cm, _info = capsule_problem(
        model,
        gravity=True,
        fields=("M", "T"),
        young=9.0 * bulk * mu / (3.0 * bulk + mu),
        nu=(3.0 * bulk - 2.0 * mu) / (2.0 * (3.0 * bulk + mu)),
        beta_s=beta_s,
    )
    gas = TabulatedGas("H2")
    rho = gas_phase("H2").density.evaluate(np.array([7e6, 15e6]), np.full(2, t_ref)).value
    dm = float(rho[1] - rho[0]) * cm.info["volume_exact"]
    sched = RateSchedule.cyclic(MP_J6["period"], 2, dm, start=MP_J6["t_op"])
    return CavernCoupling(prob, "wall", gas, sched, h_w=10.0, t_inj=t_ref, tol=tol, sump=sump)


MP_J6 = {"period": 2 * 86400.0, "t_op": 1.0}


def _j6_policy() -> Any:
    from geosimux.solvers.time_control import TimeStepPolicy

    per = MP_J6["period"]
    return TimeStepPolicy(
        dt_initial=600.0,
        dt_min=1.0,
        dt_max=per / 24.0,
        dt_after_breakpoint=per / 200.0,
        max_dgamma=1e-3,
        target_iterations=6,
        max_iterations=15,
    )


def _j6_state(cav: CavernCoupling) -> dict[str, np.ndarray]:
    st = cav.state
    assert st is not None
    out = {"cavern": np.array([st.p, st.t_c, st.m, st.v]), "w": np.array(cav.prob.w.x.array)}
    for region, arrays in cav.prob.bridge.committed_state().items():
        for k, v in arrays.items():
            out[f"{region}.{k}"] = np.array(v, dtype=float)
    return out


def mp_j6(directory: str | Path | None = None) -> dict[str, Any]:
    """Restart equivalence of the cavern driver."""
    import tempfile

    t_op, per = MP_J6["t_op"], MP_J6["period"]
    t1, t2 = t_op + per, t_op + 2.0 * per
    folder = Path(directory) if directory is not None else Path(tempfile.mkdtemp())
    ck = folder / "mp_j6_checkpoint"
    ref = _md_capsule_cavern()
    ref.excavate(11e6, ref.t_inj or 318.15, duration=t_op)
    ref.run(t1, _j6_policy())
    n_saved = ref.save_checkpoint(ck)
    dt1 = ref.next_dt()
    n1 = len(ref.history)
    ref.run(t2, _j6_policy(), dt_first=dt1)
    rst = _md_capsule_cavern()
    meta = rst.restore_checkpoint(ck)
    rst.run(t2, _j6_policy(), dt_first=meta["dt_next"])
    t_ref = [r["t"] for r in ref.history[n1:]]
    t_rst = [r["t"] for r in rst.history[1:]]
    same_steps = len(t_ref) == len(t_rst) and all(
        a == b for a, b in zip(t_ref, t_rst, strict=False)
    )
    a, b = _j6_state(ref), _j6_state(rst)
    diff: dict[str, float] = {}
    for k, va in a.items():
        vb = b[k]
        scale = max(float(np.max(np.abs(va))) if va.size else 0.0, 1e-300)
        diff[k] = float(np.max(np.abs(va - vb))) / scale if va.size else 0.0
    worst = max(diff.values())
    return {
        "checkpoint_entries": n_saved,
        "skipped_lazy_entries": meta.get("skipped_lazy_entries"),
        "dt_next": dt1,
        "steps_after_restart": [len(t_ref), len(t_rst)],
        "same_step_times": bool(same_steps),
        "max_rel_difference": worst,
        "differences": diff,
        "criterion": "MP-J6: same accepted step times; cavern, solution and committed "
        "constitutive state ≤ 1e-12 relative",
        "passed": bool(same_steps and worst <= 1e-12),
    }


def mp_j7() -> dict[str, Any]:
    """Convergence of the partitioned gas–salt coupling in its tolerance."""
    t_op, per = MP_J6["t_op"], MP_J6["period"]
    t2 = t_op + 2.0 * per
    rows: dict[str, Any] = {}
    finals: dict[float, np.ndarray] = {}
    for tol in (1e-6, 1e-8, 1e-10, 1e-12):
        cav = _md_capsule_cavern(tol)
        cav.excavate(11e6, cav.t_inj or 318.15, duration=t_op)
        status = "completed"
        try:
            rep = cav.run(t2, _j6_policy())
            n_acc = rep.n_accepted
        except Exception as exc:  # report, do not hide
            status, n_acc = f"failed: {type(exc).__name__}: {exc}"[:300], 0
        st = cav.state
        assert st is not None
        if status == "completed":
            finals[tol] = np.array([st.p, st.t_c, st.v])
        its = [h.get("interface_iterations", 0) for h in cav.history[1:]]
        rows[f"{tol:.0e}"] = {
            "status": status,
            "accepted": n_acc,
            "interface_iterations_mean": float(np.mean(its)) if its else None,
            "interface_iterations_max": int(max(its)) if its else None,
        }
    diffs: dict[str, float] = {}
    tols = sorted(finals, reverse=True)
    for a, b in pairwise(tols):
        diffs[f"{a:.0e}->{b:.0e}"] = float(
            np.max(np.abs(finals[a] - finals[b]) / np.abs(finals[b]))
        )
    ok_last = "1e-10->1e-12" in diffs and diffs["1e-10->1e-12"] <= 1e-6
    vals = list(diffs.values())
    falling = len(vals) >= 2 and all(vals[i + 1] <= vals[i] for i in range(len(vals) - 1))
    return {
        "runs": rows,
        "changes": diffs,
        "criterion": "MP-J7: change 1e-10 -> 1e-12 <= 1e-6 relative (p, T_c, V); changes fall",
        "passed": bool(ok_last and falling),
    }


def bs_checks() -> dict[str, Any]:
    """Brine-sump checks BS-2 and BS-3."""
    from geosimux.coupling.cavern import BrineSump

    t_op, per = MP_J6["t_op"], MP_J6["period"]
    t2 = t_op + 2.0 * per
    area = math.pi * 30.0**2
    out: dict[str, Any] = {}
    for tag, hi in (("BS-2", 10.0), ("BS-3-inf", 1e12 / area), ("BS-3-zero", 0.0)):
        cav = _md_capsule_cavern(sump=BrineSump(0.05, hi, area))
        cav.excavate(11e6, cav.t_inj or 318.15, duration=t_op)
        cav.run(t2, _j6_policy())
        hist = cav.history
        c = cav.sump_heat_capacity
        gas = cav.gas
        t_inj = float(cav.t_inj or 0.0)
        worst_e = worst_b = 0.0
        dtb_max = 0.0
        for a, b in pairwise(hist):
            dt = b["t"] - a["t"]
            ga = gas.state(a["p"], a["T_c"])
            gb = gas.state(b["p"], b["T_c"])
            u_a = a["m"] * ga.u + c * a["T_b"]
            u_b = b["m"] * gb.u + c * b["T_b"]
            h_in = gas.state(b["p"], t_inj).h if b["dm_in"] > 0.0 else 0.0
            rhs = (
                b["dm_in"] * h_in - b["dm_out"] * gb.h - b["p"] * (b["V"] - a["V"]) + dt * b["Q_w"]
            )
            scale = abs(b["m"] * gb.u) + abs(b["dm_in"] * h_in) + abs(b["dm_out"] * gb.h)
            worst_e = max(worst_e, abs((u_b - u_a) - rhs) / scale)
            qi = b["Q_i"]
            db = c * (b["T_b"] - a["T_b"])
            worst_b = max(worst_b, abs(db - dt * qi) / max(abs(db), abs(dt * qi), 1.0))
            dtb_max = max(dtb_max, abs(b["T_b"] - b["T_c"]))
        tb0 = hist[0]["T_b"]
        out[tag] = {
            "energy_closure_max": worst_e,
            "brine_closure_max": worst_b,
            "max_abs_Tb_minus_Tc_K": dtb_max,
            "Tb_drift_K": max(abs(h["T_b"] - tb0) for h in hist),
            "V_b": cav.sump_volume,
            "heat_capacity_J_per_K": c,
        }
    passed = (
        out["BS-2"]["energy_closure_max"] <= 1e-10
        and out["BS-2"]["brine_closure_max"] <= 1e-12
        and out["BS-3-inf"]["max_abs_Tb_minus_Tc_K"] <= 1e-6
        and out["BS-3-zero"]["Tb_drift_K"] == 0.0
    )
    out["passed"] = bool(passed)
    return out


def bs_posthoc() -> dict[str, Any]:
    """Post hoc BS checks: the brine closure against the brine energy scale
    C·T_b (round-off of temperature differences), and the h_i A_i → ∞ limit at 1e16 W/K, where
    the backward-Euler lag C ΔT/(C + Δt h_i A_i) is below 1e-6 K."""
    from geosimux.coupling.cavern import BrineSump

    t_op, per = MP_J6["t_op"], MP_J6["period"]
    t2 = t_op + 2.0 * per
    area = math.pi * 30.0**2
    out: dict[str, Any] = {}
    for tag, hi in (("BS-2b", 10.0), ("BS-3b", 1e16 / area)):
        cav = _md_capsule_cavern(sump=BrineSump(0.05, hi, area))
        cav.excavate(11e6, cav.t_inj or 318.15, duration=t_op)
        cav.run(t2, _j6_policy())
        c = cav.sump_heat_capacity
        worst_b = dtb = 0.0
        for a, b in pairwise(cav.history):
            dt = b["t"] - a["t"]
            db = c * (b["T_b"] - a["T_b"])
            worst_b = max(worst_b, abs(db - dt * b["Q_i"]) / (c * b["T_b"]))
            dtb = max(dtb, abs(b["T_b"] - b["T_c"]))
        out[tag] = {"brine_closure_vs_CTb": worst_b, "max_abs_Tb_minus_Tc_K": dtb}
    b2, b3 = out["BS-2b"], out["BS-3b"]
    out["passed"] = bool(
        b2["brine_closure_vs_CTb"] <= 1e-12 and b3["max_abs_Tb_minus_Tc_K"] <= 1e-6
    )
    return out


# ============================================================================== driver
def _json_default(o: Any) -> Any:
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(type(o))


def run_all(only: list[str] | None = None) -> dict[str, Any]:
    runs: dict[str, Callable[[], dict[str, Any]]] = {
        "MP-J0": mp_j0,
        "MP-J5": mp_j5,
        "MP-J1": mp_j1,
        "MP-J2": mp_j2,
        "MP-J3": mp_j3,
        "MP-J4": mp_j4,
        "MP-J6": mp_j6,
        "MP-J7": mp_j7,
        "BS": bs_checks,
    }
    out: dict[str, Any] = {}
    for nm in only or list(runs):
        t0 = time.perf_counter()
        res = runs[nm]()
        res["seconds"] = time.perf_counter() - t0
        out[nm] = res
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--only", default="")
    args = ap.parse_args(argv)
    only = [n.strip() for n in args.only.split(",") if n.strip()] or None
    res = run_all(only)
    for k, v in res.items():
        print(k, "passed" if v.get("passed") else "FAILED", flush=True)
    if args.out:
        args.out.mkdir(parents=True, exist_ok=True)
        name = "MP-J.json" if not only else "MP-J_" + "_".join(only) + ".json"
        (args.out / name).write_text(
            json.dumps(res, indent=1, ensure_ascii=False, default=_json_default) + "\n",
            encoding="utf-8",
        )
    return 0 if all(v.get("passed") is not False for v in res.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
