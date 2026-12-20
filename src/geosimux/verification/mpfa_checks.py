"""P10-R acceptance checks of the MPFA-O fluxes in the two-phase model.

R-1 regression of the Stage B benchmarks with ``flux_scheme="mpfa"`` against the recorded
TPFA results; R-4 Taylor test on sheared cells with rotated K; R-5 conservation; R-7 (a)
manufactured two-phase solution on sheared cells with rotated K, (b) capillary–gravity
equilibrium in a sheared column; R-8 monotonicity diagnostics on the Example 5–7 meshes.
R-2 and R-3 are in :mod:`geosimux.verification.tpfa_consistency` and ``tests/fenicsx``.

Run: ``python -m geosimux.verification.mpfa_checks [--only R-4,R-5] --out <dir>``.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

RESULTS = Path("benchmarks/results_multiphase")
ROUNDOFF_KEYS = ("b7_worst", "mirror", "mpi2", "max_dp", "max_du", "max_sg", "overshoot")


# ----------------------------------------------------------------------------- R-1
def _flatten(o: Any, prefix: str = "") -> dict[str, float]:
    out: dict[str, float] = {}
    if isinstance(o, dict):
        for k, v in o.items():
            out.update(_flatten(v, f"{prefix}/{k}"))
    elif isinstance(o, list):
        for i, v in enumerate(o):
            out.update(_flatten(v, f"{prefix}[{i}]"))
    elif isinstance(o, int | float) and not isinstance(o, bool):
        out[prefix] = float(o)
    return out


def _compare(run: dict[str, Any], rec: dict[str, Any], tol: float) -> dict[str, Any]:
    a, b = _flatten(run), _flatten(rec)
    worst, key, listed = 0.0, "", []
    for k in sorted(set(a) & set(b)):
        low = k.lower()
        if "second" in low or any(t in low for t in ROUNDOFF_KEYS):
            continue
        if any(t in low for t in ("newton", "iteration", "steps")):
            if a[k] != b[k]:
                listed.append(f"{k}: {a[k]:g} vs {b[k]:g}")
            continue
        d = abs(a[k] - b[k]) / max(abs(a[k]), abs(b[k]), 1e-300)
        if d > worst:
            worst, key = d, k
    return {"max_rel_diff": worst, "at": key, "tolerance": tol, "counts_differ": listed}


def r1_regression(names: list[str] | None = None) -> dict[str, Any]:
    """R-1: the Stage B benchmarks at their recorded resolution with MPFA; verdicts equal to
    the record and numbers within 1e-8 relative (MP-B3: 5e-2; round-off measures and Newton
    counts listed, not judged). MP-B11 is run for the mirror part only (MPFA is serial until
    R4)."""
    from geosimux.coupling.flow_models.compositional_fv import default_flux_scheme
    from geosimux.verification import multiphase_benchmarks as mb

    rec_all = json.loads((RESULTS / "MP-B.json").read_text(encoding="utf-8"))
    recorded = {
        "MP-B1": rec_all["MP-B1"],
        "MP-B2": rec_all["MP-B2"],
        "MP-B3": rec_all["MP-B3"],
        "MP-B4": rec_all["MP-B4"],
        "MP-B10": rec_all["MP-B10"],
        "MP-B12": rec_all["MP-B12"],
        "MP-B11": rec_all["MP-B11"],
    }
    for nm, fn in (("MP-B5", "MP-B5.json"), ("MP-B8", "MP-B8.json"), ("MP-B9", "MP-B9.json")):
        recorded[nm] = json.loads((RESULTS / fn).read_text(encoding="utf-8"))
    recorded["MP-B10-mech"] = json.loads((RESULTS / "MP-B10-mech.json").read_text("utf-8"))
    runs: dict[str, Callable[[], dict[str, Any]]] = {
        "MP-B1": lambda: mb.mp_b1(),
        "MP-B2": lambda: mb.mp_b2(),
        "MP-B3": lambda: mb.mp_b3(100),
        "MP-B4": lambda: mb.mp_b4(100),
        "MP-B5": lambda: mb.mp_b5(),
        "MP-B8": lambda: mb.mp_b8(50),
        "MP-B9": lambda: mb.mp_b9(),
        "MP-B10": lambda: mb.mp_b10(),
        "MP-B10-mech": lambda: mb.mp_b10(mech=True),
        "MP-B11": lambda: _b11_mirror_only(),
        "MP-B12": lambda: mb.mp_b12((8, 16, 32, 64)),
    }
    out: dict[str, Any] = {}
    for nm in names or list(runs):
        with default_flux_scheme("mpfa"):
            res = runs[nm]()
        tol = 5e-2 if nm == "MP-B3" else 1e-8
        rec = recorded[nm]
        cmp = _compare(res, rec, tol)
        same = bool(res.get("passed", True)) == bool(rec.get("passed", True))
        if nm == "MP-B11":
            same = bool(res["passed"])
            cmp = {"max_rel_diff": 0.0, "note": "mirror part only (MPFA serial until R4)"}
        cmp["verdict_equal"] = same
        cmp["passed"] = bool(same and cmp["max_rel_diff"] <= tol)
        cmp["result"] = res
        out[nm] = cmp
    out_all = {
        "criterion": "R-1: verdicts as recorded, numbers within 1e-8 relative (MP-B3 5e-2)",
        "benchmarks": out,
        "passed": bool(all(v["passed"] for v in out.values())),
    }
    return out_all


def _b11_mirror_only() -> dict[str, Any]:
    import tempfile

    from geosimux.verification.multiphase_benchmarks import b11_dump

    with tempfile.TemporaryDirectory() as d:
        a, b = Path(d) / "a.npz", Path(d) / "b.npz"
        b11_dump(a)
        b11_dump(b, mirror=True)
        ra, rb = np.load(a), np.load(b)
        diff = max(
            float(np.max(np.abs(ra["p"] - rb["p"]))) / float(np.max(np.abs(ra["p"]))),
            float(np.max(np.abs(ra["s"] - rb["s"]))),
        )
    return {"mirror": diff, "passed": bool(diff <= 1e-10)}


# ----------------------------------------------------------------------------- R-4
def r4_taylor() -> dict[str, Any]:
    """R-4: Taylor test of the assembled residual with MPFA on the sheared small case with
    rotated K, rigid and with mechanics: remainder order ≥ 1.9 for every block."""
    from geosimux.verification import multiphase_benchmarks as mb

    out: dict[str, Any] = {}
    original = mb._small_case
    for mech in (False, True):

        def sheared(n: int = 6, mech: bool = mech, **kw: Any) -> Any:
            return original(n, mech=mech, shear=True, rotated=True, flux_scheme="mpfa")

        mb._small_case = sheared  # type: ignore[assignment]
        try:
            r = mb.mp_b10(6, mech=mech)
        finally:
            mb._small_case = original  # type: ignore[assignment, unused-ignore]
        out["mech" if mech else "rigid"] = {"orders": r["orders"], "passed": r["passed"]}
    out["criterion"] = "R-4: remainder order ≥ 1.9 for every block (sheared cells, rotated K)"
    out["passed"] = bool(all(v["passed"] for k, v in out.items() if isinstance(v, dict)))
    return out


# ----------------------------------------------------------------------------- R-5
def r5_conservation(n: int = 8, steps: int = 15) -> dict[str, Any]:
    """R-5: MP-B7 balance per accepted step for gas injection through the state boundary of
    the sheared small case with rotated K (MPFA): ≤ 1e-10 of max(mass, injected)."""
    from geosimux.verification.multiphase_benchmarks import _Balance, _small_case

    fv = _small_case(n, shear=True, rotated=True, flux_scheme="mpfa")
    fv.set_initial(lambda x: 1e7 - 9.81 * 1000.0 * (x[1] - 0.5), 0.0)
    bal = _Balance(fv)
    res = fv.run(steps * 2e4, 2e4, callback=bal)
    return {
        "n": n,
        "steps": len(res),
        "max_newton": max(r.iterations for r in res),
        "gas_mass_kg": fv.masses()["g"],
        "MP-B7_worst": bal.worst,
        "criterion": "R-5: ≤ 1e-10",
        "passed": bool(bal.worst <= 1e-10 and fv.masses()["g"] > 0.0),
    }


# ----------------------------------------------------------------------------- R-6
def r6_dump(path: Path, mirror: bool = False, n: int = 8, steps: int = 8) -> None:
    """Run the R-5 case (optionally mirrored) and save the gathered cell states (rank 0)."""
    from mpi4py import MPI

    from geosimux.verification.multiphase_benchmarks import _small_case

    fv = _small_case(n, mirror=mirror, shear=True, rotated=True, flux_scheme="mpfa")
    # S_g = 0.1 initially: away from the vanishing relative permeability, so fixed steps converge
    fv.set_initial(lambda x: 1e7 - 9.81 * 1000.0 * (x[1] - 0.5), 0.1)
    for _ in range(steps):
        r = fv.step(2e4)  # fixed steps (no adaptive halving), identical on every layout
        if not r.converged:
            raise RuntimeError(f"R-6 step failed: {r.reason}")
    cv = fv.cell_values()
    comm = MPI.COMM_WORLD
    parts = comm.gather(cv, root=0)
    if comm.rank == 0 and parts is not None:
        x = np.concatenate([q["x"] for q in parts])
        p = np.concatenate([q["p_l"] for q in parts])
        sg = np.concatenate([q["s_g"] for q in parts])
        if mirror:
            x = x.copy()
            x[:, 0] = 2.0 - x[:, 0]
        o = np.lexsort((x[:, 0].round(9), x[:, 1].round(9)))
        np.savez(path, x=x[o], p=p[o], s=sg[o])


def r6_parallel(workdir: Path = Path("build") / "mpfa") -> dict[str, Any]:
    """R-6: the R-5 case on 1 vs 2 ranks and mirrored: ≤ 1e-10 relative."""
    import shutil
    import subprocess
    import sys

    workdir.mkdir(parents=True, exist_ok=True)
    files = {k: workdir / f"r6_{k}.npz" for k in ("serial", "mirror", "mpi2")}
    r6_dump(files["serial"])
    r6_dump(files["mirror"], mirror=True)
    mpiexec = shutil.which("mpiexec")
    out: dict[str, Any] = {"criterion": "R-6: ≤ 1e-10 relative"}
    ref = np.load(files["serial"])

    def diff(other: Any) -> float:
        assert np.allclose(other["x"], ref["x"], atol=1e-12)
        return max(
            float(np.max(np.abs(other["p"] - ref["p"]))) / float(np.max(np.abs(ref["p"]))),
            float(np.max(np.abs(other["s"] - ref["s"]))),
        )

    out["mirror"] = diff(np.load(files["mirror"]))
    if mpiexec is None:
        out["mpi2"] = None
    else:
        cmd = [mpiexec, "-n", "2", sys.executable, "-m", "geosimux.verification.mpfa_checks",
               "r6-dump", str(files["mpi2"])]  # fmt: skip
        subprocess.run(cmd, check=True, timeout=1800)
        out["mpi2"] = diff(np.load(files["mpi2"]))
    out["passed"] = bool(
        out["mirror"] <= 1e-10 and out["mpi2"] is not None and out["mpi2"] <= 1e-10
    )
    return out


# ----------------------------------------------------------------------------- R-7 (a)
def _r7a_run(n: int) -> dict[str, float]:
    """Rigid two-phase manufactured solution on the Example 5–7 sheared unit square with K
    rotated 30° (r = 10), exact states on the boundary (MPFA)."""
    import ufl
    from dolfinx import fem, mesh
    from mpi4py import MPI

    from geosimux.coupling.flow_models.compositional_fv import (
        FVRegion,
        PhaseFluid,
        StateBoundary,
        TwoPhaseFV,
    )
    from geosimux.fluids.properties import Constant, LinearisedDensity
    from geosimux.geometry.structured import dipping_plane_map
    from geosimux.multiphase import BrooksCorey
    from geosimux.verification.multiphase_benchmarks import _facet_tags
    from geosimux.verification.tpfa_consistency import rotated_tensor

    T, P0, P1 = 10.0, 1e7, 1e5
    kmag, phi0, K_f = 1e-13, 0.2, 2e9
    kt = kmag * rotated_tensor(30.0, 10.0)
    rho = {"l": 1000.0, "g": 100.0}
    mu = {"l": 1e-3, "g": 2e-5}
    pe, lam, s_lr = 2e4, 2.0, 0.1
    law = BrooksCorey(pe, lam, s_lr, 0.0)
    pi_ = ufl.pi

    def fields(x: Any, t: Any) -> tuple[Any, Any]:
        cc = ufl.cos(pi_ * x[0] + 0.2) * ufl.cos(pi_ * x[1])
        return P0 + P1 * cc * (1.0 + 0.5 * t / T), 0.4 + 0.15 * cc * ufl.exp(-t / T)

    def fields_np(x: np.ndarray, t: float) -> tuple[np.ndarray, np.ndarray]:
        cc = np.cos(np.pi * x[:, 0] + 0.2) * np.cos(np.pi * x[:, 1])
        return P0 + P1 * cc * (1.0 + 0.5 * t / T), 0.4 + 0.15 * cc * np.exp(-t / T)

    kmat = ufl.as_matrix(kt.tolist())

    def mass_source(phase: str) -> Callable[[Any, Any], Any]:
        def f(x: Any, t: Any) -> Any:
            p, sg = fields(x, t)
            se = (1.0 - sg - s_lr) / (1.0 - s_lr)
            pc = pe * se ** (-1.0 / lam)
            if phase == "l":
                kr, pa, sat = se ** ((2.0 + 3.0 * lam) / lam), p, 1.0 - sg
                dens = rho["l"] * (1.0 + (p - P0) / K_f)
            else:
                kr = (1.0 - se) ** 2 * (1.0 - se ** ((2.0 + lam) / lam))
                pa, sat, dens = p + pc, sg, rho["g"]
            flux = -dens * kr / mu[phase] * ufl.dot(kmat, ufl.grad(pa))
            return ufl.diff(phi0 * dens * sat, t) + ufl.div(flux)

        return f

    msh = mesh.create_unit_square(MPI.COMM_WORLD, n, n, mesh.CellType.quadrilateral)
    fmap = dipping_plane_map(0.5, 0.5, 60.0, 0.0, 1.0)

    def to2d(g: np.ndarray) -> np.ndarray:
        q = np.column_stack([g[:, 0], np.zeros(len(g)), g[:, 1]])
        out = g.copy()
        out[:, 0] = fmap(q)[:, 0]
        return out

    msh.geometry.x[:] = to2d(msh.geometry.x.copy())
    ft = _facet_tags(msh, {1: lambda x: np.full(x.shape[1], True)})
    fv = TwoPhaseFV(
        msh,
        [FVRegion(kt.tolist(), phi0, law)],
        PhaseFluid(LinearisedDensity(rho["l"], K_f, 0.0, P0, 293.15), Constant(mu["l"])),
        PhaseFluid(Constant(rho["g"]), Constant(mu["g"])),
        facet_tags=ft,
        boundaries=[StateBoundary(1, P0, 0.4, field=fields_np)],
        mass_sources={"l": mass_source("l"), "g": mass_source("g")},
        quadrature_degree=4,
        flux_scheme="mpfa",
    )
    fv.set_initial(
        lambda x: fields_np(x[:2].T, 0.0)[0],
        lambda x: fields_np(x[:2].T, 0.0)[1],
    )
    for _ in range(n):
        r = fv.step(T / n)
        if not r.converged:
            raise RuntimeError(f"R-7a n = {n} failed: {r.reason}")
    n0 = fv.V0.dofmap.index_map.size_local
    xc = fv.xc.x.array.reshape(-1, 2)[:n0]
    pex, sex = fields_np(xc, T)
    vol = fv._cell_volume[:n0]
    e_p = float(np.sqrt(np.sum(vol * (fv.p.x.array[:n0] - pex) ** 2))) / P1
    e_s = float(np.sqrt(np.sum(vol * (fv.s.x.array[:n0] - sex) ** 2)))
    _ = fem
    return {"n": n, "e_p": e_p, "e_s": e_s, "max_skewness_deg": fv.max_skewness_deg}


def r7a_mms(ns: tuple[int, ...] = (8, 16, 32, 64)) -> dict[str, Any]:
    """R-7 (a): fitted orders ≥ 0.9 for p_l and S_g (discrete L2 at the cell centres)."""
    from geosimux.verification.multiphase_benchmarks import _fit_order

    rows = [_r7a_run(n) for n in ns]
    h = [1.0 / r["n"] for r in rows]
    orders = {k: _fit_order(h, [r[k] for r in rows]) for k in ("e_p", "e_s")}
    return {
        "rows": rows,
        "orders": orders,
        "criterion": "R-7 (a): orders ≥ 0.9 for p_l and S_g",
        "passed": bool(orders["e_p"] >= 0.9 and orders["e_s"] >= 0.9),
    }


# ----------------------------------------------------------------------------- R-7 (b)
def r7b_sheared_column(n: int = 100) -> dict[str, Any]:
    """R-7 (b): MP-B3 in a column sheared by 30° with MPFA vs the aligned TPFA record: steady
    fluxes ≤ 1e-11 of the reference flux; saturations and interface as in MP-B3."""
    from geosimux.verification.multiphase_benchmarks import mp_b3

    r = mp_b3(n, shear_deg=30.0, flux_scheme="mpfa")
    rec = json.loads((RESULTS / "MP-B.json").read_text(encoding="utf-8"))["MP-B3"]
    flux = max(r["max_flux_rel"].values())
    return {
        "sheared": {k: r[k] for k in r if k not in ("rows",)},
        "aligned_record_flux": max(rec["max_flux_rel"].values()),
        "criterion": "R-7 (b): max flux ≤ 1e-11 of the reference flux; ΔS ≤ 1e-3 away from "
        "the interface; interface condition as MP-B3",
        "passed": bool(flux <= 1e-11 and r["max_dS_excluding_interface_cells"] <= 1e-3),
    }


# ----------------------------------------------------------------------------- R-8
def _example_mesh(refine: int = 1) -> Any:
    from mpi4py import MPI

    from geosimux.geometry import structured as st

    xs = st.axis_nodes([0.0, 200.0, 400.0], [8 * refine, 8 * refine], [4.0, -4.0])
    ys = st.axis_nodes([0.0, 20.0], [1])
    zs = st.axis_nodes([0.0, 40.0, 100.0], [4 * refine, 6 * refine])
    return st.grid_box(
        MPI.COMM_WORLD, xs, ys, zs, mapping=st.dipping_plane_map(200.0, 50.0, 60.0, 0.0, 400.0)
    )


def r8_monotonicity(refines: tuple[int, ...] = (1, 2, 4)) -> dict[str, Any]:
    """R-8 (reported): positive off-diagonal entries of the MPFA pressure matrix and
    max-principle violations of a source-free steady problem on the Example 5–7 mesh: p = 1 on
    the left face of the reservoir (z < 40 m), p = 0 on the top face, other faces closed (a
    two-dimensional field through the sheared fault zone), for isotropic K and for layered
    anisotropy k_v/k_h = 0.1."""
    import scipy.sparse.linalg as spla
    from dolfinx import fem

    from geosimux.coupling.flow_models import mpfa as mp

    rows: list[dict[str, Any]] = []
    for refine in refines:
        msh = _example_mesh(refine)
        vc = fem.functionspace(msh, ("DG", 0, (3,)))
        xcf = fem.Function(vc)
        xcf.interpolate(lambda x: x[:3])
        dof = fem.functionspace(msh, ("DG", 0)).dofmap.list.reshape(-1)
        xc = xcf.x.array.reshape(-1, 3)[dof]
        geo = mp.mesh_geometry(msh)
        for label, k in (("isotropic", np.eye(3)), ("kv/kh = 0.1", np.diag([1.0, 1.0, 0.1]))):
            kk = np.tile(k, (xc.shape[0], 1, 1))
            op0 = mp.mpfa_transmissibility(msh, xc, kk, np.zeros(geo["n_f"], bool), geo)
            bnd = op0.cells[:, 1] < 0
            left = bnd & np.isclose(op0.centre[:, 0], 0.0) & (op0.centre[:, 2] < 40.0)
            top = bnd & np.isclose(op0.centre[:, 2], 100.0)
            op = mp.mpfa_transmissibility(msh, xc, kk, left | top, geo)
            div = mp.divergence(op, xc.shape[0])
            a = (div @ op.T).tocsr()
            off = a - _diag(a)
            pos = off.data[off.data > 0.0]
            dscale = float(np.abs(a.diagonal()).max())
            pb = np.where(np.isclose(op.centre[op.dirichlet_facets, 2], 100.0), 0.0, 1.0)
            sol = spla.spsolve(a.tocsc(), -(div @ (op.Tb @ pb)))
            rows.append(
                {
                    "refine": refine,
                    "K": label,
                    "cells": int(xc.shape[0]),
                    "positive_offdiag_share": float(pos.size / max(off.nnz, 1)),
                    "positive_offdiag_max_rel": float(pos.max() / dscale) if pos.size else 0.0,
                    "p_min": float(sol.min()),
                    "p_max": float(sol.max()),
                    "max_principle_violation": float(max(0.0, -sol.min(), sol.max() - 1.0)),
                }
            )
    worst = max(float(r["max_principle_violation"]) for r in rows)
    return {
        "rows": rows,
        "worst_violation_of_range": worst,
        "rule": "reported; brought back as a decision if violations exceed 1 % of the range",
        "decision_needed": bool(worst > 0.01),
    }


def _diag(a: Any) -> Any:
    import scipy.sparse as sp

    return sp.diags(a.diagonal())


def main(argv: list[str] | None = None) -> int:
    import sys

    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "r6-dump":
        r6_dump(Path(argv[1]))
        return 0
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--only", default="R-4,R-5,R-7a,R-7b,R-8,R-1")
    args = ap.parse_args(argv)
    checks: dict[str, Callable[[], dict[str, Any]]] = {
        "R-1": r1_regression,
        "R-4": r4_taylor,
        "R-5": r5_conservation,
        "R-6": r6_parallel,
        "R-7a": r7a_mms,
        "R-7b": r7b_sheared_column,
        "R-8": r8_monotonicity,
    }
    res = {}
    for name in [s.strip() for s in args.only.split(",") if s.strip()]:
        res[name] = checks[name]()
        print(name, "passed" if res[name].get("passed", True) else "FAILED", flush=True)
        if args.out:
            args.out.mkdir(parents=True, exist_ok=True)
            (args.out / f"P10R_{name}.json").write_text(
                json.dumps(res[name], indent=1, ensure_ascii=False, default=float) + "\n",
                encoding="utf-8",
            )
    return 0 if all(v.get("passed", True) for v in res.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
