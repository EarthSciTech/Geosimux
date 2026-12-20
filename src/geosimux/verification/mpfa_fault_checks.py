"""MPFA with faults: verification MPF-0 … MPF-6.

Run: ``python -m geosimux.verification.mpfa_fault_checks [--only MPF-1,...] [--out DIR]``.
"""

from __future__ import annotations

import argparse
import json
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from geosimux.verification import fault_mech_benchmarks as fm
from geosimux.verification.fault_benchmarks import _const, _dissolution, _facet_tags, _fluids


def _rel(a: Any, b: Any) -> float:
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    return float(np.max(np.abs(a - b)) / max(float(np.max(np.abs(b))), 1e-300))


def _op_diff(opa: Any, opb: Any) -> float:
    s = max(float(abs(opa.T).max()), 1e-300)
    d = abs(opa.T - opb.T)
    db = abs(opa.Tb - opb.Tb)
    return max(float(d.max()) if d.nnz else 0.0, float(db.max()) if db.nnz else 0.0) / s


# ============================================================================== MPF-0
def mpf_0() -> dict[str, Any]:
    """TPFA path unchanged: MP-H0 against the Stage G records."""
    r = fm.mp_h0()
    return {"MP-H0": r, "criterion": "MPF-0: MP-H0 passes as recorded", "passed": bool(r["passed"])}


# ============================================================================== MPF-1
def _ops(fv: Any) -> dict[str, Any]:
    out = {f"darcy_{ph}": d["op"] for ph, d in fv._mpfa.items()}
    out["diff"] = fv._diff_op
    if fv.therm is not None:
        out["cond"] = fv._cond["op"]
    return out


def _weights(fv: Any) -> dict[str, Any]:
    return {n: w for n, w in (("diff", fv._diff_w), ("cond", fv._cond_w)) if w is not None}


def mpf_1() -> dict[str, Any]:
    """Reduction to the TPFA-extended operators on K-orthogonal meshes, and a box run.

    The box with k⊥ = ∞ and with a finite k⊥; the same check on the Stage I mesh is in
    ``tools/mpfa_reduction_stage_i.py`` (verification does not import applications)."""
    diffs: dict[str, float] = {}
    cases: dict[str, Callable[[Literal["tpfa", "mpfa"]], Any]] = {
        "box": lambda s: fm.box_model(n=4, viscosity=2e13, flux_scheme=s),
        "box_kperp": lambda s: fm.box_model(n=4, viscosity=2e13, flux_scheme=s, k_perp=1e-17),
    }
    for name, make in cases.items():
        diffs |= operator_differences(make("tpfa"), make("mpfa"), name)
    states = {}
    pair: tuple[Literal["tpfa", "mpfa"], ...] = ("tpfa", "mpfa")
    for s in pair:
        fv = fm.box_model(n=4, viscosity=2e13, flux_scheme=s)
        fm._box_initial(fv)
        fv.run(2e3, 1.0, growth=1.5, dt_max=500.0)
        states[s] = fv._snapshot()
    run = max(_rel(y, x) for x, y in zip(states["tpfa"], states["mpfa"], strict=True))
    return {
        "operator_rel_diff": diffs,
        "box_run_rel_diff": run,
        "criterion": "MPF-1: operators ≤ 1e-12; box run ≤ 1e-10",
        "passed": bool(max(diffs.values()) <= 1e-12 and run <= 1e-10),
    }


def operator_differences(a: Any, b: Any, name: str) -> dict[str, float]:
    """Relative differences of the extended operators and weights of a TPFA (``a``) and an
    MPFA (``b``) build of the same case."""
    diffs: dict[str, float] = {}
    for key, op in _ops(a).items():
        diffs[f"{name}_{key}"] = _op_diff(op, _ops(b)[key])
    for key, w in _weights(a).items():
        wb = _weights(b)[key]
        same = np.array_equal(w["weighted"], wb["weighted"])
        diffs[f"{name}_{key}_weights"] = (
            max(_rel(wb["t0"], w["t0"]), _rel(wb["t1"], w["t1"])) if same else 1.0
        )
    return diffs


# ============================================================================== dipping fault
SHEAR = 0.5


def dipping_square(n: int, scheme: Literal["tpfa", "mpfa"], k_perp: float | None,
                   closed_top_bottom: bool, aperture: float = 1e-3) -> Any:  # fmt: skip
    """Unit square, y′ = y + s(x − 0.5): the grid line y = 0.5 becomes a fault dipping at
    atan(s); constant-density liquid, single phase, no gravity."""
    from geosimux.coupling.flow_models.compositional_fv import (
        FVRegion,
        PhaseFluid,
        StateBoundary,
        TwoPhaseFV,
    )
    from geosimux.coupling.flow_models.fault_flow import Fault, FaultStateBoundary
    from geosimux.multiphase.saturation import BrooksCorey
    from geosimux.verification.fault_benchmarks import _rect

    msh = _rect([0.0, 0.0], [1.0, 1.0], [n, n])
    x = msh.geometry.x
    x[:, 1] += SHEAR * (x[:, 0] - 0.5)

    def z0(x: np.ndarray) -> np.ndarray:
        return x[1] - SHEAR * (x[0] - 0.5)

    ft = _facet_tags(msh, {
        1: lambda x: np.isclose(x[0], 0.0),
        2: lambda x: np.isclose(x[0], 1.0),
        3: lambda x: np.isclose(z0(x), 0.0),
        4: lambda x: np.isclose(z0(x), 1.0),
    })  # fmt: skip
    law = BrooksCorey(1e4, 2.0, 0.1, 0.0)
    liq, _ = _fluids(True)
    gas = PhaseFluid(_const(100.0, "rho_g", "kg/m3"), _const(2e-5, "mu_g", "Pa s"))
    k = aperture**3 / 120.0  # a k_t / (k L) = 10 with the cubic law
    kn = None if k_perp is None else k_perp * k
    fault = Fault("fault", lambda x: np.isclose(z0(x), 0.5), aperture, law, porosity=1.0,
                  hydraulics="cubic", permeability_n=kn)  # fmt: skip
    tags = (1, 2) if closed_top_bottom else (1, 2, 3, 4)
    bnd: list[Any] = [StateBoundary(t, 1e7, 0.0, phases=("l",)) for t in tags]
    for where in (lambda x: np.isclose(x[0], 0.0), lambda x: np.isclose(x[0], 1.0)):
        bnd.append(FaultStateBoundary("fault", where, 1e7, 0.0, phases=("l",)))
    fv = TwoPhaseFV(
        msh, [FVRegion((k, k), 0.2, law)], liq, gas, facet_tags=ft, gravity=(0.0, 0.0),
        boundaries=bnd, dissolution=_dissolution(1e-3), faults=[fault], flux_scheme=scheme,
    )  # fmt: skip
    fv.set_initial(1e7, 0.0, 0.0)
    return fv


def _linear(x: np.ndarray) -> np.ndarray:
    return 1.0 + 0.3 * x[:, 0] + 0.7 * x[:, 1]


def mpf_2(n: int = 8) -> dict[str, Any]:
    """Linear exactness with a dipping fault (k⊥ = ∞), operator level."""
    out: dict[str, Any] = {}
    schemes: tuple[Literal["tpfa", "mpfa"], ...] = ("mpfa", "tpfa")
    for scheme in schemes:
        fv = dipping_square(n, scheme, None, closed_top_bottom=False)
        d = fv._mpfa["l"]
        op = d["op"]
        xe = fv._xe
        phi = _linear(xe)
        phib = _linear(op.centre[op.dirichlet_facets])
        F = op.T @ phi + op.Tb @ phib
        # exact fluxes: −K∇Φ·n A on matrix rows, along-fault −a k_t dΦ/ds on fault rows
        k = float(fv._k_cell[0, 0, 0])
        grad = np.array([0.3, 0.7])
        n_m = fv._dof_of_cell.size
        fs = fv.faults
        ex = np.zeros(F.size)
        c0, c1 = op.cells[:, 0], op.cells[:, 1]
        for r in range(F.size):
            if c0[r] < n_m and c1[r] < n_m:  # matrix facet (or matrix boundary facet)
                ex[r] = -k * float(grad @ op.normal[r]) * op.area[r]
            elif c0[r] < n_m <= c1[r]:  # exchange K → fault: outward normal of K
                i = c1[r] - n_m
                nrm = fs.normal[i] * np.sign(
                    float(np.dot(fs.centre[i] - fv._xe[c0[r]], fs.normal[i]))
                )
                ex[r] = -k * float(grad @ nrm) * fs.area[i]
            else:  # fault–fault and fault-boundary rows: −a k_t dΦ/ds along the straight fault
                pa = phi[c0[r]]
                pb = phi[c1[r]] if c1[r] >= 0 else phib[list(op.dirichlet_facets).index(r)]
                xb = xe[c1[r]] if c1[r] >= 0 else op.centre[r]
                a = float(fs.a.x.array[fs.dof[c0[r] - n_m]])
                ex[r] = a**3 / 12.0 * (pa - pb) / float(np.linalg.norm(xb - xe[c0[r]]))
        err_flux = float(np.max(np.abs(F - ex)) / np.max(np.abs(ex)))
        # discrete steady problem with linear boundary data
        div = d["div"]
        A = (div @ op.T).tocsr()
        rhs = -(div @ (op.Tb @ phib))
        sol = spla.spsolve(sp.csc_matrix(A), rhs)
        err_sol = float(np.max(np.abs(sol - phi)) / np.ptp(phi))
        out[scheme] = {"err_flux": err_flux, "err_solution": err_sol}
    ok = out["mpfa"]["err_flux"] <= 1e-12 and out["mpfa"]["err_solution"] <= 1e-10
    return out | {
        "criterion": "MPF-2: MPFA fluxes ≤ 1e-12, steady solution ≤ 1e-10 (TPFA reported)",
        "passed": bool(ok),
    }


def _outflow(fv: Any) -> float:
    """Steady problem (unit mobility): Φ = 1 left, 0 right (matrix and fault ends); Q right."""
    d = fv._mpfa["l"]
    op = d["op"]
    cen = op.centre[op.dirichlet_facets]
    phib = np.where(cen[:, 0] < 0.5, 1.0, 0.0)
    div = d["div"]
    A = (div @ op.T).tocsr()
    sol = spla.spsolve(sp.csc_matrix(A), -(div @ (op.Tb @ phib)))
    F = op.T @ sol + op.Tb @ phib
    right = np.isin(np.arange(F.size), op.dirichlet_facets[cen[:, 0] > 0.5])
    return float(np.sum(F[right]))


def mpf_3(ns: tuple[int, ...] = (8, 16, 32, 64)) -> dict[str, Any]:
    """Convergence of the total outflow with a dipping, conductive, resistive fault."""
    out: dict[str, Any] = {}
    schemes: tuple[Literal["tpfa", "mpfa"], ...] = ("mpfa", "tpfa")
    for scheme in schemes:
        q = [_outflow(dipping_square(n, scheme, 1e-3, closed_top_bottom=True)) for n in ns]
        orders = [float(np.log2(abs(q[i] - q[i + 1]) / abs(q[i + 1] - q[i + 2])))
                  for i in range(len(q) - 2)]  # fmt: skip
        p = orders[-1]
        q_ext = q[-1] + (q[-1] - q[-2]) / (2.0**p - 1.0) if p > 0 else float("nan")
        out[scheme] = {"Q": q, "orders": orders, "Q_richardson": q_ext,
                       "rel_to_richardson": abs(q[-1] - q_ext) / abs(q_ext)}  # fmt: skip
    m = out["mpfa"]
    ok = min(m["orders"]) >= 0.9 and m["rel_to_richardson"] <= 0.01
    out["mpfa_vs_tpfa_finest"] = abs(out["tpfa"]["Q"][-1] - m["Q"][-1]) / abs(m["Q"][-1])
    return out | {
        "criterion": "MPF-3: MPFA order ≥ 0.9 (two finest pairs), Q(64) within 1 % of Richardson",
        "passed": bool(ok),
    }


# ============================================================================== MPF-4 … 6
def _distorted(**kw: Any) -> Any:
    return fm.box_model(n=4, flux_scheme="mpfa", msh=fm.distorted_box_mesh(), **kw)


def mpf_4() -> dict[str, Any]:
    """Taylor test of the full residual on the distorted box (MP-H4 with MPFA)."""
    r = fm.mp_h4(_distorted(viscosity=2e13))
    return r | {"criterion": "MPF-4: order ≥ 1.9 every block"}


def mpf_5() -> dict[str, Any]:
    """Conservation and fault budget on the distorted box (MP-H6 with MPFA)."""
    fv = _distorted(viscosity=2e13, thermoelastic_heat=False)
    fv.record_fault_budget = True
    worst = [0.0]

    def closure(fv_: Any) -> None:
        b = fv_.fault_budget()
        worst[0] = max(worst[0], *(abs(b["defect"][k]) / b["scale"][k] for k in b["dM"]))

    r = fm.mp_h6(fv=fv, after_accept=closure)
    return r | {
        "fault_budget_closure": worst[0],
        "criterion": "MPF-5: ≤ 1e-10 per step (b, c, E) and fault closure per step",
        "passed": bool(r["passed"] and worst[0] <= 1e-10),
    }


def mpf_6(workdir: Path = Path("build") / "faults") -> dict[str, Any]:
    """1 vs 2 ranks on the distorted box (MP-H8 settings, MPFA)."""
    import os
    import subprocess
    import sys

    workdir.mkdir(parents=True, exist_ok=True)
    files = {k: workdir / f"mpf6_{k}.npz" for k in ("np1", "np2")}
    cmd = [sys.executable, "-m", "geosimux.verification.fault_mech_benchmarks", "h8-dump"]
    env = dict(os.environ)
    subprocess.run([*cmd, str(files["np1"]), "distorted"], check=True, env=env)
    subprocess.run(["mpirun", "-n", "2", *cmd, str(files["np2"]), "distorted"], check=True,
                   env=env)  # fmt: skip
    a, b = np.load(files["np1"]), np.load(files["np2"])
    key = "owned_fault_cells_per_rank"
    diff = {k: _rel(b[k], a[k]) for k in a.files if k != key}
    return {
        "rel_diff": diff,
        "owned_fault_cells_per_rank_np2": b[key].tolist(),
        "criterion": "MPF-6: ≤ 1e-10 relative",
        "passed": bool(max(diff.values()) <= 1e-10),
    }


# ============================================================================== driver
RUNS: dict[str, Callable[[], dict[str, Any]]] = {
    "MPF-0": mpf_0,
    "MPF-1": mpf_1,
    "MPF-2": mpf_2,
    "MPF-3": mpf_3,
    "MPF-4": mpf_4,
    "MPF-5": mpf_5,
    "MPF-6": mpf_6,
}


def _json_default(o: Any) -> Any:
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(type(o))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--only", default="")
    args = ap.parse_args(argv)
    only = [n.strip() for n in args.only.split(",") if n.strip()] or list(RUNS)
    res: dict[str, Any] = {}
    for nm in only:
        t0 = time.perf_counter()
        res[nm] = RUNS[nm]()
        res[nm]["seconds"] = time.perf_counter() - t0
        print(nm, "passed" if res[nm].get("passed") else "FAILED", flush=True)
    if args.out:
        args.out.mkdir(parents=True, exist_ok=True)
        name = "MPF.json" if len(only) == len(RUNS) else "MPF_" + "_".join(only) + ".json"
        (args.out / name).write_text(
            json.dumps(res, indent=1, ensure_ascii=False, default=_json_default) + "\n",
            encoding="utf-8",
        )
    return 0 if all(v.get("passed") for v in res.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
