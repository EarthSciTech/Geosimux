"""Application: cyclic H₂ storage in a salt cavern.

Run one variant:  ``python -m geosimux.applications.h2_salt_cavern J-ref --out DIR``
Analyse records:  ``python -m geosimux.applications.h2_salt_cavern --analyse DIR``

All parameters are synthetic or from the cited generic BGRa law. The hardening
variants are matched to J-L1-cont through q_ref (§5.2): their runs read ``matching.json``,
which ``--match DIR`` writes from the J-L1-cont record.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

from geosimux.coupling.cavern import (
    BrineSump,
    CavernCoupling,
    RateSchedule,
    TabulatedGas,
    wall_cell_stresses,
)

DAY = 86400.0
R_GAS = 8.314462618

CASE: dict[str, Any] = {
    "depth_centre": 1000.0,
    "radius": 30.0,
    "cylinder_height": 120.0,
    "box": 600.0,
    "rho_s": 2200.0,
    "young": 25e9,
    "nu": 0.25,
    "lambda_s": 5.0,
    "c_s": 860.0,
    "beta_s": 1.2e-4,
    "t_surface": 288.15,
    "gradient": 0.03,
    "A_bgra": 0.18 / DAY,
    "Q": 54e3,
    "n": 5.0,
    "h_w": 10.0,
    "p0": 11e6,
    "p_low": 7e6,
    "p_high": 15e6,
    "duration": 720 * DAY,
    "t_op": 1.0,
    "mesh": (10, 16, 20, 2.2),
    "dt_max_cont": 10 * DAY,
}

VARIANTS: dict[str, dict[str, Any]] = {
    "J-L1-cont": {"law": "L1", "period": None},
    "J-L1-30": {"law": "L1", "period": 30},
    "J-L1-6": {"law": "L1", "period": 6},
    "J-L1-360": {"law": "L1", "period": 360},
    "J-ref-cont": {"law": "L2a", "tau": 30, "period": None},
    "J-ref": {"law": "L2a", "tau": 30, "period": 30},
    "J-L2a-6": {"law": "L2a", "tau": 30, "period": 6},
    "J-L2a-360": {"law": "L2a", "tau": 30, "period": 360},
    "J-L2ai-cont": {"law": "L2a", "tau": None, "period": None},
    "J-L2ai-30": {"law": "L2a", "tau": None, "period": 30},
    "J-L2b-cont": {"law": "L2b", "tau": 30, "period": None},
    "J-L2b-30": {"law": "L2b", "tau": 30, "period": 30},
    "J-iso": {"law": "L2a", "tau": 30, "period": 30, "isothermal": True},
    "J-iso-cont": {"law": "L2a", "tau": 30, "period": None, "isothermal": True},
    "J-ref-dt": {"law": "L2a", "tau": 30, "period": 30, "dt_factor": 0.5},
    "J-ref-h": {"law": "L2a", "tau": 30, "period": 30, "refine": 2},
}


def t_ref() -> float:
    return float(CASE["t_surface"] + CASE["gradient"] * CASE["depth_centre"])


def moduli() -> tuple[float, float]:
    e, nu = CASE["young"], CASE["nu"]
    return e / (3.0 * (1.0 - 2.0 * nu)), e / (2.0 * (1.0 + nu))


def a_ref() -> float:
    """BGRa rate factor at T_ref [1/s] (σ_ref = 1 MPa)."""
    return float(CASE["A_bgra"] * math.exp(-CASE["Q"] / (R_GAS * t_ref())))


# ============================================================================ matching
def matching(q_ref: float) -> dict[str, Any]:
    """Matched hardening parameters from the reference wall stress q_ref [Pa]."""
    n = CASE["n"]
    a = a_ref()
    g_ref = a * (q_ref / 1e6) ** n
    eps_h = g_ref * 30 * DAY
    d_r = 0.3 * q_ref
    h_r = d_r / eps_h
    out: dict[str, Any] = {"q_ref": q_ref, "gamma_dot_ref": g_ref, "eps_h": eps_h, "A": a}
    for tau_d in (30, None):
        if tau_d is None:
            r_star = d_r
        else:
            x = h_r * g_ref * tau_d * DAY
            r_star = d_r * x / (d_r + x)
        out[f"L2a_tau{tau_d}"] = {
            "R0": 0.0,
            "R_sat": d_r,
            "h_R": h_r,
            "tau_R": None if tau_d is None else tau_d * DAY,
            "R_star": r_star,
            "A": a * (q_ref / (q_ref - r_star)) ** n,
        }
    c = 2.0
    out["L2b_tau30"] = {"c": c, "r0": eps_h, "tau_R": 30 * DAY, "A": a * 2.0**c}
    return out


def build_model(variant: dict[str, Any], match: dict[str, Any] | None) -> Any:
    from geosimux.constitutive.hardening import AdditiveHardening, MultiplicativeHardening
    from geosimux.constitutive.norton import NortonPerzyna
    from geosimux.constitutive.parameters import (
        AdditiveHardeningParameters,
        CreepParameters,
        MultiplicativeHardeningParameters,
        ThermoElasticParameters,
    )

    k, g = moduli()
    el = ThermoElasticParameters(k, g, CASE["beta_s"], t_ref())
    q, n = CASE["Q"], CASE["n"]
    law = variant["law"]
    if law == "L1":
        return NortonPerzyna(el, CreepParameters(a_ref(), n, activation_energy=q))
    if match is None:
        raise ValueError("hardening variants need matching.json (run --match after J-L1-cont)")
    if law == "L2a":
        m = match[f"L2a_tau{variant['tau']}"]
        iso = AdditiveHardeningParameters(m["R0"], m["R_sat"], m["h_R"], m["tau_R"], q)
        return AdditiveHardening(el, CreepParameters(m["A"], n, activation_energy=q), isotropic=iso)
    if law == "L2b":
        m = match["L2b_tau30"]
        iso_b = MultiplicativeHardeningParameters(m["c"], m["r0"], m["tau_R"], q)
        return MultiplicativeHardening(
            el, CreepParameters(m["A"], n, activation_energy=q), isotropic=iso_b
        )
    raise ValueError(law)


# ============================================================================ build
def build(
    name: str, match: dict[str, Any] | None = None, excavate: bool = True
) -> tuple[CavernCoupling, Any, dict]:
    """Salt problem and cavern coupling of one variant (excavated, at t = t_op). With
    ``excavate=False`` the coupling is left fresh for :meth:`CavernCoupling.restore_checkpoint`."""
    from mpi4py import MPI

    from geosimux.coupling.materials import Region, RockProperties, all_local_cells
    from geosimux.coupling.thm_problem import THMProblem, THMSettings
    from geosimux.fluids.catalogue import gas_phase
    from geosimux.geometry.cavern_mesh import capsule_in_box

    var = VARIANTS[name]
    iso = bool(var.get("isothermal", False))
    n_cap, n_cyl, n_xi, kappa = CASE["mesh"]
    f = int(var.get("refine", 1))
    box = CASE["box"]
    cm = capsule_in_box(
        MPI.COMM_WORLD,
        CASE["radius"],
        CASE["cylinder_height"],
        box,
        box,
        box,
        f * n_cap,
        f * n_cyl,
        f * n_xi,
        kappa,
    )
    k, g = moduli()
    tr = t_ref()
    props = RockProperties(
        k,
        g,
        rho_s=CASE["rho_s"],
        alpha=0.0,
        phi0=1e-3,
        beta_s=CASE["beta_s"],
        c_s=CASE["c_s"],
        lambda_s=CASE["lambda_s"],
        t_ref=tr,
    )
    region = Region("salt", all_local_cells(cm.mesh), build_model(var, match), props)
    fields = ("M",) if iso else ("M", "T")
    grav = 9.81
    # quadrature degree 3: exact balance of the lithostatic prestress (MP-J5)
    settings = THMSettings(
        "axisymmetric",
        fields=fields,  # type: ignore[arg-type]
        gravity=(0.0, -grav),
        quadrature_degree=3,
    )
    if iso:
        settings.inactive_temperature = tr
    prob = THMProblem(cm.mesh, [region], settings)
    for nm, facets in cm.facets.items():
        prob.boundary(nm, facets)
    prob.add_dirichlet("M", "axis", 0.0, component=0)
    prob.add_dirichlet("M", "side", 0.0, component=0)
    prob.add_dirichlet("M", "bottom", 0.0, component=1)
    rho_b, dc = props.rho_bulk, CASE["depth_centre"]
    prob.add_normal_load("top", rho_b * grav * (dc - cm.info["z_top"]))

    def temp0(x: np.ndarray) -> np.ndarray:
        return CASE["t_surface"] + CASE["gradient"] * (dc - x[1])

    if not iso:
        for nm in ("side", "bottom", "top"):
            prob.add_dirichlet("T", nm, lambda x, _t: temp0(x))

    def sigma0(x3: np.ndarray) -> np.ndarray:
        sv = rho_b * grav * (dc - x3[:, 1])
        return -sv[:, None, None] * np.eye(3)[None, :, :]

    prob.set_initial_state(stress=sigma0, temperature=tr if iso else temp0)
    gas = TabulatedGas("H2")
    rho = (
        gas_phase("H2")
        .density.evaluate(np.array([CASE["p_low"], CASE["p_high"]]), np.full(2, tr))
        .value
    )
    working = float(rho[1] - rho[0]) * cm.info["volume_exact"]
    period = var.get("period")
    t_op = CASE["t_op"]
    if period is None:
        sched = RateSchedule()
    else:
        p_s = period * DAY
        sched = RateSchedule.cyclic(p_s, round(CASE["duration"] / p_s), working, start=t_op)
    cav = CavernCoupling(
        prob,
        "wall",
        gas,
        sched,
        h_w=0.0 if iso else CASE["h_w"],
        t_inj=tr,
        isothermal=iso,
        tol=1e-8,  # MP-J4: results change by ≤ 2e-8 p, 4e-6 K against 1e-12
        sump=BrineSump(**var["sump"]) if var.get("sump") else None,
    )
    if excavate:
        cav.excavate(CASE["p0"], tr, duration=t_op)
    meta = {"working_mass": working, "volume_mesh": cav.v0, "facets": cm.facets, "info": cm.info}
    return cav, prob, meta


# ============================================================================ diagnostics
def _wall_temperature_dofs(prob: Any, facets: np.ndarray) -> np.ndarray:
    from dolfinx import fem

    sub = prob.subspace("T")
    collapsed, _ = sub.collapse()
    return fem.locate_dofs_topological(collapsed, prob.msh.topology.dim - 1, facets)


def diagnostics(cav: CavernCoupling, wall_facets: np.ndarray, t_dofs: Any) -> dict[str, Any]:
    """Wall stress and temperature diagnostics of the committed state."""
    prob = cav.prob
    ws = wall_cell_stresses(prob, wall_facets)
    sig = -ws["sig"]  # compression positive
    p = cav.state.p if cav.state is not None else 0.0
    t = ws["t"]
    s_tt = (
        t[:, 0] ** 2 * sig[:, 0, 0]
        + t[:, 1] ** 2 * sig[:, 1, 1]
        + 2.0 * t[:, 0] * t[:, 1] * sig[:, 0, 1]
    )
    s_hoop = sig[:, 2, 2]
    s_eff = np.minimum(s_tt, s_hoop) - p
    i1 = np.trace(sig, axis1=1, axis2=2)
    dev = sig - i1[:, None, None] / 3.0 * np.eye(3)
    j2 = 0.5 * np.einsum("kij,kij->k", dev, dev)
    q = np.sqrt(3.0 * j2)
    dil = np.sqrt(j2) / (0.27 * i1)
    w = ws["w"]
    out: dict[str, Any] = {
        "wall_q_mean": float(np.sum(w * q) / np.sum(w)),
        "wall_q_max": float(np.max(q)),
        "eff_tangential_min": float(np.min(s_eff)),
        "eff_tangential_min_z": float(ws["z"][int(np.argmin(s_eff))]),
        "dilatancy_max": float(np.max(dil)),
        "dilatancy_max_z": float(ws["z"][int(np.argmax(dil))]),
        "wall_gamma_mean": float(np.sum(w * ws["gamma"]) / np.sum(w)),
        "wall_gamma_max": float(np.max(ws["gamma"])),
    }
    if t_dofs is not None:
        tt = prob.collapsed("T").x.array[t_dofs]
        out["T_wall_min"] = float(np.min(tt))
        out["T_wall_max"] = float(np.max(tt))
    u = prob.collapsed("M").x.array.reshape(-1, 2)
    out["u_max"] = float(np.max(np.hypot(u[:, 0], u[:, 1])))
    return out


# ============================================================================ run
def run(name: str, out_dir: Path) -> dict[str, Any]:
    from geosimux.solvers.time_control import TimeStepPolicy

    var = VARIANTS[name]
    match = None
    if var["law"] != "L1":
        match = json.loads((out_dir / "matching.json").read_text(encoding="utf-8"))
    t0 = time.perf_counter()
    cav, prob, meta = build(name, match)
    t_dofs = None if var.get("isothermal") else _wall_temperature_dofs(prob, meta["facets"]["wall"])
    wall = meta["facets"]["wall"]
    cav.on_commit.append(lambda c: diagnostics(c, wall, t_dofs))
    cav.history[-1].update(diagnostics(cav, wall, t_dofs))
    period = var.get("period")
    fac = float(var.get("dt_factor", 1.0))
    if period is None:
        dt_max = CASE["dt_max_cont"] * fac
        dt_bp = None
    else:
        dt_max = period * DAY / 24.0 * fac
        dt_bp = period * DAY / 200.0 * fac
    policy = TimeStepPolicy(
        dt_initial=600.0 * fac,
        dt_min=1.0,
        dt_max=dt_max,
        dt_after_breakpoint=dt_bp,
        max_dgamma=1e-3,
        target_iterations=6,
        max_iterations=15,
    )
    t_end = CASE["t_op"] + CASE["duration"]
    marks = [CASE["t_op"] + k * 30 * DAY for k in range(1, 25)]
    report = cav.run(t_end, policy, extra_breakpoints=marks)
    rec = {
        "variant": name,
        "spec": var,
        "case": {k: (list(v) if isinstance(v, tuple) else v) for k, v in CASE.items()},
        "matching": match,
        "working_mass": meta["working_mass"],
        "V0_mesh": meta["volume_mesh"],
        "V0_exact": meta["info"]["volume_exact"],
        "accepted": report.n_accepted,
        "rejected": report.n_rejected,
        "rejections": report.rejection_reasons[:50],
        "seconds": time.perf_counter() - t0,
        "timings": cav.timings,
        "history": cav.history,
    }
    rec["summary"] = summarise(rec)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"{name}.json").write_text(
        json.dumps(rec, indent=1, default=_json_default) + "\n", encoding="utf-8"
    )
    prob.close()
    return rec


def _at(history: list[dict[str, Any]], t: float, key: str) -> float:
    best = min(history, key=lambda r: abs(r["t"] - t))
    if abs(best["t"] - t) > 1.0:
        raise ValueError(f"no record at t = {t}")
    return float(best[key])


def summarise(rec: dict[str, Any]) -> dict[str, Any]:
    h = rec["history"]
    t_op = CASE["t_op"]
    t1, t2 = t_op + 360 * DAY, t_op + 720 * DAY
    v0 = rec["V0_mesh"]
    out: dict[str, Any] = {
        "dV_year2": _at(h, t1, "V") - _at(h, t2, "V"),
        "loss_total_rel": (v0 - h[-1]["V"]) / v0,
        "loss_year1_rel": (v0 - _at(h, t1, "V")) / v0,
        "p_range": [min(r["p"] for r in h[1:]), max(r["p"] for r in h[1:])],
        "T_c_range": [min(r["T_c"] for r in h), max(r["T_c"] for r in h)],
        "eff_tangential_min": min(r["eff_tangential_min"] for r in h[1:]),
        "dilatancy_max": max(r["dilatancy_max"] for r in h[1:]),
        "wall_q_mean_360d": _at(h, t1, "wall_q_mean"),
        "wall_gamma_mean_end": h[-1]["wall_gamma_mean"],
        "u_max_over_radius": max(r["u_max"] for r in h) / CASE["radius"],
        "interface_iterations_max": max(r["interface_iterations"] for r in h),
        "interface_iterations_mean": float(np.mean([r["interface_iterations"] for r in h[1:]])),
    }
    if "T_wall_min" in h[0]:
        out["T_wall_range"] = [min(r["T_wall_min"] for r in h), max(r["T_wall_max"] for r in h)]
    tension = [r["t"] for r in h[1:] if r["eff_tangential_min"] < 0.0]
    out["tension_steps"] = len(tension)
    out["tension_first_t_days"] = (tension[0] - t_op) / DAY if tension else None
    return out


def write_matching(out_dir: Path) -> dict[str, Any]:
    rec = json.loads((out_dir / "J-L1-cont.json").read_text(encoding="utf-8"))
    q_ref = rec["summary"]["wall_q_mean_360d"]
    m = matching(q_ref)
    m["source"] = "J-L1-cont wall-mean von Mises stress at t = 360 d"
    (out_dir / "matching.json").write_text(json.dumps(m, indent=1) + "\n", encoding="utf-8")
    return m


# ============================================================================ analysis
PAIRS = {
    "L1-30": ("J-L1-30", "J-L1-cont"),
    "L1-6": ("J-L1-6", "J-L1-cont"),
    "L1-360": ("J-L1-360", "J-L1-cont"),
    "L2a-30": ("J-ref", "J-ref-cont"),
    "L2a-6": ("J-L2a-6", "J-ref-cont"),
    "L2a-360": ("J-L2a-360", "J-ref-cont"),
    "L2ai-30": ("J-L2ai-30", "J-L2ai-cont"),
    "L2b-30": ("J-L2b-30", "J-L2b-cont"),
    "iso-L2a-30": ("J-iso", "J-iso-cont"),
    "L2a-30-dt": ("J-ref-dt", "J-ref-cont"),
    "L2a-30-h": ("J-ref-h", "J-ref-cont"),
}


def analyse(out_dir: Path) -> dict[str, Any]:
    recs = {}
    for p in sorted(out_dir.glob("J-*.json")):
        r = json.loads(p.read_text(encoding="utf-8"))
        recs[r["variant"]] = r["summary"]
    lam = {}
    for key, (cyc, cont) in PAIRS.items():
        if cyc in recs and cont in recs:
            lam[key] = recs[cyc]["dV_year2"] / recs[cont]["dV_year2"]
    pred: dict[str, Any] = {}
    if "L1-30" in lam:
        pred["P-J1"] = {"Lambda_L1": lam["L1-30"], "true": 1.5 <= lam["L1-30"] <= 2.5}
    if "L2a-30" in lam and "L1-30" in lam:
        pred["P-J2"] = {"Lambda_L2a": lam["L2a-30"], "true": lam["L2a-30"] > lam["L1-30"]}
    if "L2b-30" in lam and "L1-30" in lam:
        pred["P-J3"] = {"Lambda_L2b": lam["L2b-30"], "true": lam["L2b-30"] < lam["L1-30"]}
    if all(k in lam for k in ("L2a-6", "L2a-30", "L2a-360", "L1-6", "L1-30", "L1-360")):

        def spread(keys: tuple[str, ...]) -> float:
            v = [lam[k] for k in keys]
            return (max(v) - min(v)) / min(v)

        s2 = spread(("L2a-6", "L2a-30", "L2a-360"))
        s1 = spread(("L1-6", "L1-30", "L1-360"))
        pred["P-J4"] = {"spread_L2a": s2, "spread_L1": s1, "true": s2 > 0.1 and s1 < 0.1}
    if all(k in recs for k in ("J-L1-6", "J-ref", "J-iso")):
        th = recs["J-L1-6"]["tension_steps"] > 0 and recs["J-ref"]["tension_steps"] > 0
        pred["P-J5"] = {
            "tension_steps": {k: recs[k]["tension_steps"] for k in ("J-L1-6", "J-ref", "J-iso")},
            "true": th and recs["J-iso"]["tension_steps"] == 0,
        }
    if recs:
        worst = max(r["loss_total_rel"] for r in recs.values())
        pred["P-J6"] = {"max_loss": worst, "true": worst < 0.01}
    out = {"summaries": recs, "Lambda": lam, "predictions": pred}
    (out_dir / "analysis.json").write_text(
        json.dumps(out, indent=1, default=_json_default) + "\n", encoding="utf-8"
    )
    return out


def _json_default(o: Any) -> Any:
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(type(o))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("variant", nargs="?", default=None)
    ap.add_argument("--out", type=Path, default=Path("build/stage_j/app"))
    ap.add_argument("--analyse", type=Path, default=None)
    ap.add_argument("--match", type=Path, default=None)
    args = ap.parse_args(argv)
    if args.analyse is not None:
        res = analyse(args.analyse)
        print(json.dumps({"Lambda": res["Lambda"], "predictions": res["predictions"]}, indent=1))
        return 0
    if args.match is not None:
        print(json.dumps(write_matching(args.match), indent=1))
        return 0
    if args.variant is None:
        ap.error("variant required")
    rec = run(args.variant, args.out)
    print(json.dumps(rec["summary"], indent=1, default=_json_default))
    return 0


if __name__ == "__main__":
    sys.exit(main())
