"""3D cavern cases (C-3D): a cavern in an infinite row, and the 3D–axisymmetric check.

Usage (MPI-parallel; rank 0 writes)::

    mpirun -n 8 python3 cases/salt_cavern/cavern3d.py CASE OUT_DIR [--days D] [--solver S]
        [--checkpoint-every SECONDS]

A completed case is skipped; an interrupted one resumes from its last checkpoint (same rank
count). Progress: ``OUT_DIR/CASE_progress.txt``; partial record ``OUT_DIR/CASE.json``.
    python3 cases/salt_cavern/cavern3d.py --analyse OUT_DIR [AXISYM_DIR ...]

The salt laws, the gas, the schedules and the policy are those of ``cases/salt_cavern/cavern_cases.py``.
The mesh is the axisymmetric meridian mesh revolved over a quarter (8 θ-segments per
refinement level), squeezed onto a row cell of centre spacing 180 m for the row cases
(:mod:`geosimux.geometry.cavern_mesh3d`). P2 displacements on tetrahedra, quadrature degree 2
(exact for the linear prestress and the gravity load of P2 test functions in Cartesian 3D).
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import cavern_cases as P  # noqa: E402  (sets the MD salt constants and laws on J)

from geosimux.applications import h2_salt_cavern as J  # noqa: E402

DAY = J.DAY
ROW_HALF_X = 90.0
"""Half the centre spacing S = 180 m = 3 × diameter [CHOICE]."""
SYMMETRY = 4.0
N_THETA = 8

CASES: dict[str, dict[str, Any]] = {
    "C3D-0": {"law": "ss", "period": None, "domain": "isolated", "days": 120.0},
    "C3D-0-h": {"law": "ss", "period": None, "domain": "isolated", "days": 120.0, "refine": 2},
}
for _law in ("ss", "md", "rb1c", "rb1a1"):
    for _per in (None, 30):
        _tag = "cont" if _per is None else str(_per)
        CASES[f"C3D-{_law}-{_tag}"] = {"law": _law, "period": _per, "domain": "row"}
CASES["C3D-md-30-dt"] = {"law": "md", "period": 30, "domain": "row", "dt_factor": 0.5}
# A4 check: isolated cavern, MD, 10 days, against the axisymmetric C-cont-md (reported)
CASES["C3D-0md"] = {"law": "md", "period": None, "domain": "isolated", "days": 10.0}
CASES["C3D-md-30-h"] = {"law": "md", "period": 30, "domain": "row", "refine": 2}
CASES["C3D-md-cont-h"] = {"law": "md", "period": None, "domain": "row", "refine": 2}
# solver check: LU against fieldsplit, isolated SS, first 10 days
CASES["C3D-S1-lu"] = {"law": "ss", "period": None, "domain": "isolated", "days": 10.0,
                      "solver": "lu"}  # fmt: skip
CASES["C3D-S1-fs"] = {"law": "ss", "period": None, "domain": "isolated", "days": 10.0}
# workspace smoke tests only (coarse mesh; not a case)
for _sv in ("lu", "fieldsplit"):
    CASES[f"C3D-smoke-{_sv}"] = {"law": "md", "period": 30, "domain": "row", "days": 2.0,
                                 "coarse": 2, "solver": _sv}  # fmt: skip


def build3d(name: str, excavate: bool = True) -> tuple[Any, Any, dict[str, Any]]:
    """Salt problem and cavern coupling of one 3D case (excavated, at t = t_op, unless
    ``excavate`` is false: then a checkpoint is to be restored into it)."""
    from mpi4py import MPI

    from geosimux.coupling.cavern import CavernCoupling, RateSchedule, TabulatedGas
    from geosimux.coupling.materials import Region, RockProperties, all_local_cells
    from geosimux.coupling.thm_problem import THMProblem, THMSettings
    from geosimux.fluids.catalogue import gas_phase
    from geosimux.geometry.cavern_mesh3d import capsule_quarter

    var = CASES[name]
    if str(var["law"]).startswith("rb"):
        P._use_rb_elasticity()
    c = J.CASE
    n_cap, n_cyl, n_xi, kappa = c["mesh"]
    f = int(var.get("refine", 1))
    if "coarse" in var:  # smoke tests: fewer cells in every direction
        q = int(var["coarse"])
        n_cap, n_cyl, n_xi = max(2, n_cap // q), max(2, n_cyl // q), max(2, n_xi // q)
    n_th = max(2, f * N_THETA // int(var.get("coarse", 1)))
    row = var["domain"] == "row"
    box = c["box"]
    cm = capsule_quarter(
        MPI.COMM_WORLD,
        c["radius"],
        c["cylinder_height"],
        box,
        box,
        box,
        f * n_cap,
        f * n_cyl,
        f * n_xi,
        kappa,
        n_theta=n_th,
        half_x=ROW_HALF_X if row else None,
    )
    k, g = J.moduli()
    tr = J.t_ref()
    props = RockProperties(
        k,
        g,
        rho_s=c["rho_s"],
        alpha=0.0,
        phi0=1e-3,
        beta_s=c["beta_s"],
        c_s=c["c_s"],
        lambda_s=c["lambda_s"],
        t_ref=tr,
    )
    region = Region("salt", all_local_cells(cm.mesh), J.build_model(var, None), props)
    grav = 9.81
    settings = THMSettings(
        "three_dimensional",
        fields=("M", "T"),
        gravity=(0.0, 0.0, -grav),
        quadrature_degree=2,
        linear_solver=var.get("solver", "fieldsplit"),
    )
    prob = THMProblem(cm.mesh, [region], settings)
    for nm, facets in cm.facets.items():
        prob.boundary(nm, facets)
    prob.add_dirichlet("M", "sym_x", 0.0, component=0)
    prob.add_dirichlet("M", "sym_y", 0.0, component=1)
    if row:
        prob.add_dirichlet("M", "far_x", 0.0, component=0)  # pillar midplane (mirror)
        prob.add_dirichlet("M", "far_y", 0.0, component=1)
    else:  # outer cylinder sectors: no horizontal displacement
        for nm in ("far_x", "far_y"):
            prob.add_dirichlet("M", nm, 0.0, component=0)
            prob.add_dirichlet("M", nm, 0.0, component=1)
    prob.add_dirichlet("M", "bottom", 0.0, component=2)
    rho_b, dc = props.rho_bulk, c["depth_centre"]
    prob.add_normal_load("top", rho_b * grav * (dc - cm.info["z_top"]))

    def temp0(x: np.ndarray) -> np.ndarray:
        return c["t_surface"] + c["gradient"] * (dc - x[2])

    t_bnd = ["far_y", "bottom", "top"] + ([] if row else ["far_x"])
    for nm in t_bnd:
        prob.add_dirichlet("T", nm, lambda x, _t: temp0(x))

    def sigma0(x3: np.ndarray) -> np.ndarray:
        sv = rho_b * grav * (dc - x3[:, 2])
        return -sv[:, None, None] * np.eye(3)[None, :, :]

    prob.set_initial_state(stress=sigma0, temperature=temp0)
    gas = TabulatedGas("H2")
    rho = (
        gas_phase("H2").density.evaluate(np.array([c["p_low"], c["p_high"]]), np.full(2, tr)).value
    )
    working = float(rho[1] - rho[0]) * cm.info["volume_exact"]
    period = var.get("period")
    t_op = c["t_op"]
    if period is None:
        sched = RateSchedule()
    else:
        p_s = period * DAY
        sched = RateSchedule.cyclic(p_s, round(c["duration"] / p_s), working, start=t_op)
    cav = CavernCoupling(
        prob,
        "wall",
        gas,
        sched,
        h_w=c["h_w"],
        t_inj=tr,
        tol=1e-8,
        symmetry=SYMMETRY,
    )
    if excavate:
        cav.excavate(c["p0"], tr, duration=t_op)
    meta = {"working_mass": working, "volume_mesh": cav.v0, "facets": cm.facets, "info": cm.info}
    return cav, prob, meta


class WallDiagnostics:
    """Wall temperature extremes and the most tensile wall stress per plan sector.

    Sectors by the cell-centroid azimuth θ: ``pillar`` θ < 22.5° (towards the neighbour),
    ``free`` θ > 67.5°. σ'_max = max principal total stress (tension positive) + p_gas, the
    effective tension. Cell means of the quadrature values (O(h), diagnostics).
    """

    def __init__(self, prob: Any, wall_facets: np.ndarray) -> None:
        msh = prob.msh
        tdim = msh.topology.dim
        msh.topology.create_connectivity(tdim - 1, tdim)
        f2c = msh.topology.connectivity(tdim - 1, tdim)
        n_owned_f = msh.topology.index_map(tdim - 1).size_local
        n_owned_c = msh.topology.index_map(tdim).size_local
        cells = {
            int(f2c.links(int(f))[0])
            for f in np.asarray(wall_facets)
            if f < n_owned_f and int(f2c.links(int(f))[0]) < n_owned_c
        }
        from dolfinx import mesh as dmesh

        self.prob = prob
        rd = prob.bridge.regions[0]
        pos = {cc: i for i, cc in enumerate(rd.cells.tolist())}
        pairs = sorted((pos[cc], cc) for cc in cells if cc in pos)
        self.idx = np.array([p for p, _ in pairs], dtype=np.int64)
        ccell = np.array([cc for _, cc in pairs], dtype=np.int32)
        mid = dmesh.compute_midpoints(msh, tdim, ccell) if ccell.size else np.zeros((0, 3))
        th = np.degrees(np.arctan2(mid[:, 1], mid[:, 0])) if mid.size else np.zeros(0)
        self.pillar = th < 22.5
        self.free = th > 67.5
        self.t_dofs = J._wall_temperature_dofs(prob, wall_facets)

    def __call__(self, cav: Any) -> dict[str, Any]:
        from mpi4py import MPI

        from geosimux.core.tensors import from_mandel

        prob = self.prob
        comm = prob.msh.comm
        nq = prob.bridge.n_qp
        sig_all = next(iter(prob.bridge.gather_array("sig").values()))
        p = cav.state.p if cav.state is not None else 0.0
        out: dict[str, Any] = {}
        if self.idx.size:
            s = sig_all.reshape(-1, nq, sig_all.shape[-1])[self.idx].mean(axis=1)
            smax = np.linalg.eigvalsh(from_mandel(s, 3))[:, -1] + p
        else:
            smax = np.zeros(0)
        for tag, sel in (("pillar", self.pillar), ("free", self.free)):
            loc = float(np.max(smax[sel])) if np.any(sel) else -np.inf
            out[f"eff_tension_max_{tag}"] = float(comm.allreduce(loc, op=MPI.MAX))
        tt = prob.collapsed("T").x.array[self.t_dofs]
        out["T_wall_min"] = float(comm.allreduce(float(np.min(tt)) if tt.size else np.inf,
                                                 op=MPI.MIN))  # fmt: skip
        out["T_wall_max"] = float(comm.allreduce(float(np.max(tt)) if tt.size else -np.inf,
                                                 op=MPI.MAX))  # fmt: skip
        return out


def summarise3d(rec: dict[str, Any], days: float | None) -> dict[str, Any]:
    h = rec["history"]
    t_op = J.CASE["t_op"]
    v0 = rec["V0_mesh"]
    out: dict[str, Any] = {
        "loss_total_rel": (v0 - h[-1]["V"]) / v0,
        "p_range": [min(r["p"] for r in h[1:]), max(r["p"] for r in h[1:])],
        "T_c_range": [min(r["T_c"] for r in h), max(r["T_c"] for r in h)],
        "T_wall_range": [min(r["T_wall_min"] for r in h), max(r["T_wall_max"] for r in h)],
        "interface_iterations_max": max(r["interface_iterations"] for r in h),
    }
    for tag in ("pillar", "free"):
        vals = [r[f"eff_tension_max_{tag}"] for r in h[1:]]
        out[f"eff_tension_max_{tag}"] = max(vals)
        out[f"tension_steps_{tag}"] = int(sum(v > 0.0 for v in vals))
    if days is None:
        # A3: Λ over the first year (t_op … t_op + 360 d)
        out["dV_year1"] = J._at(h, t_op, "V") - J._at(h, t_op + 360 * DAY, "V")
        out["loss_year1_rel"] = (v0 - J._at(h, t_op + 360 * DAY, "V")) / v0
    else:
        out["dV_end"] = v0 - h[-1]["V"]
        out["t_end_days"] = (h[-1]["t"] - t_op) / DAY
    return out


HORIZON_DAYS = 360.0
"""Run length of the row cases (A3): one year of twelve 30-day cycles; Λ is taken
over this year (the 2D cases ran two years and used year 2)."""
STEP_GROWTH = 1.2
"""Step growth factor (A3; the package default 1.5 led to about one rejected step in three)."""
MAX_DGAMMA = 4e-3
"""Creep-strain increment allowed per step (A4). The MD transient at the bottom cap
limits the step; the Δt × ½ case halves this limit too, so U measures it."""

STOP_AFTER_CHECKPOINT = False
"""Test only (restart equivalence): end the run after its first checkpoint."""


class StopForTest(Exception):
    """Raised after the first checkpoint when STOP_AFTER_CHECKPOINT is set."""


def _save_cavern(cav: Any, base: Path) -> None:
    """Cavern checkpoint (per rank) plus the step history (rank 0), hooks detached."""
    hooks, cav.on_commit = cav.on_commit, []
    try:
        cav.save_checkpoint(base, {"dt_next": cav.next_dt()})
    finally:
        cav.on_commit = hooks
    if cav.prob.msh.comm.rank == 0:
        hist = base.with_name(base.name + "_history.json")
        hist.write_text(json.dumps(cav.history, default=J._json_default), encoding="utf-8")


def run(name: str, out_dir: Path, days: float | None = None, every_s: float = 3600.0) -> int:
    """Run one case. Resumes from ``<out>/checkpoints`` if a checkpoint exists; writes a
    checkpoint every ``every_s`` s of wall time and a partial ``<case>.json`` with it
    (status ``running``), and the partial record on failure (A2)."""
    from mpi4py import MPI

    from geosimux.io.run_control import RunControl, completed
    from geosimux.solvers.time_control import TimeStepPolicy

    comm = MPI.COMM_WORLD
    var = CASES[name]
    days = days if days is not None else var.get("days")
    if (out_dir / "HOLD").exists() and var.get("domain") == "row":
        # user hold of the row cases: start nothing, write no record
        if comm.rank == 0:
            print(f"{name}: held ({out_dir / 'HOLD'} exists), not run", flush=True)
        return 0
    if completed(out_dir, name):
        if comm.rank == 0:
            print(f"{name}: already completed, skipped", flush=True)
        return 0
    t0 = time.perf_counter()
    status, msg = "completed", ""
    rc = RunControl(comm, out_dir, name, every_s)
    state: dict[str, Any] = {"cav": None, "meta": None, "counts": [0, 0], "seconds_before": 0.0}

    def record(final: bool) -> dict[str, Any]:
        cav, meta = state["cav"], state["meta"]
        if cav is None:
            return {}
        rec = {
            "V0_mesh": meta["volume_mesh"],
            "V0_exact": meta["info"]["volume_exact"],
            "working_mass": meta["working_mass"],
            "accepted": state["counts"][0],
            "rejected": state["counts"][1],
            "ranks": comm.size,
            "history": cav.history,
            "timings": cav.timings,
            "restarts": state.get("restarts", 0),
        }
        if final:
            rec["summary"] = summarise3d(rec, days)
        return rec

    def write(stat: str, message: str, final: bool) -> None:
        res = {"case": name, "spec": var, "status": stat, "message": message,
               "seconds": state["seconds_before"] + time.perf_counter() - t0,
               **record(final)}  # fmt: skip
        if comm.rank == 0:
            tmp = out_dir / f"{name}.json.tmp"
            tmp.write_text(json.dumps(res, indent=1, default=J._json_default) + "\n",
                           encoding="utf-8")  # fmt: skip
            tmp.replace(out_dir / f"{name}.json")

    try:
        info = rc.latest()
        cav, prob, meta = build3d(name, excavate=info is None)
        state["cav"], state["meta"] = cav, meta
        dt_next = None
        if info is not None:
            base = rc.slot_path(str(info["slot"]))
            ck = cav.restore_checkpoint(base)
            meta["volume_mesh"] = cav.v0  # set by the restore (forms built there)
            hist = base.with_name(base.name + "_history.json")
            hist_all = json.loads(hist.read_text(encoding="utf-8")) if comm.rank == 0 else None
            cav.history = comm.bcast(hist_all, root=0)
            dt_next = ck.get("dt_next")
            state["counts"] = [int(info.get("accepted", 0)), int(info.get("rejected", 0))]
            state["seconds_before"] = float(info.get("seconds", 0.0))
            state["restarts"] = int(info.get("restarts", 0)) + 1
            rc.progress(f"# resumed at t = {(cav.t - J.CASE['t_op']) / DAY:.4f} d from slot "
                        f"{info['slot']}")  # fmt: skip
        else:
            rc.progress(f"# {name}: t [d], p [MPa], T_c [K], V [m3], wall [s]")
        diag = WallDiagnostics(prob, meta["facets"]["wall"])
        cav.on_commit.append(diag)
        if info is None:
            cav.history[-1].update(diag(cav))
        period = var.get("period")
        fac = float(var.get("dt_factor", 1.0))
        if period is None:
            dt_max, dt_bp = J.CASE["dt_max_cont"] * fac, None
        else:
            dt_max, dt_bp = period * DAY / 24.0 * fac, period * DAY / 200.0 * fac
        policy = TimeStepPolicy(
            dt_initial=600.0 * fac,
            dt_min=1.0,
            dt_max=dt_max,
            dt_after_breakpoint=dt_bp,
            max_dgamma=MAX_DGAMMA * fac,
            target_iterations=6,
            max_iterations=15,
            growth=STEP_GROWTH,
        )
        t_op = J.CASE["t_op"]
        t_end = t_op + (HORIZON_DAYS * DAY if days is None else float(days) * DAY)
        marks = [t_op + k * 30 * DAY for k in range(1, 25) if t_op + k * 30 * DAY < t_end]
        n0 = list(state["counts"])

        def on_accept(_t: float, _m: Any) -> None:
            ctl = cav.controller
            state["counts"] = [n0[0] + ctl.n_accepted, n0[1] + ctl.n_rejected]
            st = cav.state
            rc.progress(f"{(cav.t - t_op) / DAY:.5f} {st.p / 1e6:.4f} {st.t_c:.3f} {st.v:.6e} "
                        f"{state['seconds_before'] + time.perf_counter() - t0:.0f}")  # fmt: skip
            if rc.due():
                meta_ck = {
                    "t": cav.t,
                    "accepted": state["counts"][0],
                    "rejected": state["counts"][1],
                    "restarts": state.get("restarts", 0),
                    "seconds": state["seconds_before"] + time.perf_counter() - t0,
                }
                rc.commit(lambda b: _save_cavern(cav, b), meta_ck)
                write("running", f"checkpoint at t = {(cav.t - t_op) / DAY:.3f} d", False)
                if STOP_AFTER_CHECKPOINT:
                    raise StopForTest(cav.t)

        if cav.t < t_end * (1 - 1e-12):
            cav.run(t_end, policy, on_accept=on_accept, extra_breakpoints=marks,
                    dt_first=dt_next)  # fmt: skip
        write("completed", "", True)
        prob.close()
    except StopForTest:
        if comm.rank == 0:
            print(f"{name}: stopped after the first checkpoint (test)", flush=True)
        return 0
    except Exception as exc:  # report, do not hide; keep the partial record
        import traceback

        traceback.print_exc()
        status, msg = "failed", f"{type(exc).__name__}: {exc}"[:600]
        try:
            write(status, msg, False)
        except Exception:  # the record itself may be what failed
            traceback.print_exc()
    if comm.rank == 0:
        print(f"{name}: {status} {msg} {time.perf_counter() - t0:.0f}s", flush=True)
    return 0 if status == "completed" else 1


def analyse(out_dir: Path, axisym_dirs: list[Path] | None = None) -> dict[str, Any]:
    """Λ (year 1), U and the H-C1-3D / H-C3-3D decisions; C3D-0 against
    C-cont-ss.

    ``axisym_dirs``: directories searched in order for the axisymmetric case files.
    """

    def axi(name: str) -> Path | None:
        for d in axisym_dirs or []:
            if (d / name).exists():
                return d / name
        return None

    s: dict[str, Any] = {}
    for p in sorted(out_dir.glob("C3D-*.json")):
        r = json.loads(p.read_text(encoding="utf-8"))
        if r.get("status") == "completed":
            s[r["case"]] = r
    sm = {k: v["summary"] for k, v in s.items()}
    lam: dict[str, float] = {}
    for law in ("ss", "md", "rb1c", "rb1a1"):
        cyc, cont = f"C3D-{law}-30", f"C3D-{law}-cont"
        if cyc in sm and cont in sm:
            lam[law] = sm[cyc]["dV_year1"] / sm[cont]["dV_year1"]
    res: dict[str, Any] = {"status": sorted(s), "Lambda": lam}

    def lam2d_year1(cyc: str, cont: str) -> float | None:
        """Axisymmetric Λ over year 1 from the case histories (A3)."""
        pa, pb = axi(f"{cyc}.json"), axi(f"{cont}.json")
        if pa is None or pb is None:
            return None
        ha = json.loads(pa.read_text(encoding="utf-8"))["history"]
        hb = json.loads(pb.read_text(encoding="utf-8"))["history"]
        t0 = J.CASE["t_op"]

        def dv(h: list[dict[str, Any]]) -> float:
            return float(J._at(h, t0, "V") - J._at(h, t0 + 360 * DAY, "V"))

        return dv(ha) / dv(hb)

    u = None
    # A3: U = max(|Λ_md − Λ_md,dt| (3D), |Λ_2D,md7 − Λ_2D,md7,h| (2D mesh term, year 1))
    if all(k in sm for k in ("C3D-md-30", "C3D-md-30-dt", "C3D-md-cont")):
        l_dt = sm["C3D-md-30-dt"]["dV_year1"] / sm["C3D-md-cont"]["dV_year1"]
        l7 = lam2d_year1("C-7-md", "C-cont-md")
        l7h = lam2d_year1("C-7-md-h", "C-cont-md-h")
        if l7 is not None and l7h is not None:
            u_mesh = abs(l7 - l7h)
            u = max(abs(lam["md"] - l_dt), u_mesh)
            res["U"] = {"U": u, "Lambda_dt": l_dt, "U_mesh_2D": u_mesh, "Lambda_2D_md7": l7,
                        "Lambda_2D_md7_h": l7h}  # fmt: skip
    for hyp, (a, b) in {"H-C1-3D": ("md", "ss"), "H-C3-3D": ("rb1c", "rb1a1")}.items():
        if a in lam and b in lam:
            d = lam[a] - lam[b]
            res[hyp] = {"difference": d, "supported": None if u is None else bool(abs(d) > 2 * u)}
    if axisym_dirs:
        ax: dict[str, Any] = {}
        for law in ("ss", "md", "rb1c", "rb1a1"):
            l_ax = lam2d_year1(f"C-30-{law}", f"C-cont-{law}")
            if l_ax is not None and law in lam:
                ax[law] = {"Lambda_axisym_year1": l_ax, "row_minus_axisym": lam[law] - l_ax}
        res["row_vs_axisym"] = ax
        p0 = axi("C-cont-ss.json")
        if "C3D-0" in s and p0 is not None:
            r2 = json.loads(p0.read_text(encoding="utf-8"))
            t_e = J.CASE["t_op"] + float(s["C3D-0"]["spec"]["days"]) * DAY
            v2 = r2["V0_mesh"] - J._at(r2["history"], t_e, "V")
            v3 = sm["C3D-0"]["dV_end"]
            tc2 = J._at(r2["history"], t_e, "T_c")
            tc3 = s["C3D-0"]["history"][-1]["T_c"]
            res["C3D-0"] = {
                "dV_axisym": v2,
                "dV_3d": v3,
                "rel": abs(v3 - v2) / abs(v2),
                "dTc": abs(tc3 - tc2),
                "passed": bool(abs(v3 - v2) / abs(v2) <= 0.03 and abs(tc3 - tc2) <= 0.5),
            }
            if "C3D-0-h" in sm:
                res["C3D-0"]["dV_3d_h"] = sm["C3D-0-h"]["dV_end"]
    p_md = axi("C-cont-md.json") if axisym_dirs else None
    if "C3D-0md" in s and p_md is not None:  # A4: MD transient, 3D isolated against 2D
        r2 = json.loads(p_md.read_text(encoding="utf-8"))
        t_e = J.CASE["t_op"] + float(s["C3D-0md"]["spec"]["days"]) * DAY
        v2 = r2["V0_mesh"] - J._at(r2["history"], t_e, "V")
        v3 = sm["C3D-0md"]["dV_end"]
        res["C3D-0md"] = {"dV_axisym": v2, "dV_3d": v3, "rel": abs(v3 - v2) / abs(v2),
                          "accepted_3d": s["C3D-0md"].get("accepted"),
                          "rejected_3d": s["C3D-0md"].get("rejected")}  # fmt: skip
    if "C3D-S1-lu" in sm and "C3D-S1-fs" in sm:  # (A1)
        a, b = sm["C3D-S1-lu"], sm["C3D-S1-fs"]
        tca, tcb = s["C3D-S1-lu"]["history"][-1]["T_c"], s["C3D-S1-fs"]["history"][-1]["T_c"]
        rel_v = abs(a["dV_end"] - b["dV_end"]) / abs(a["dV_end"])
        rel_t = abs(tca - tcb) / abs(tca)
        res["C3D-S1"] = {"rel_dV": rel_v, "rel_Tc": rel_t,
                         "passed": bool(rel_v <= 1e-6 and rel_t <= 1e-6)}  # fmt: skip
    res["summaries"] = sm
    (out_dir / "c3d_analysis.json").write_text(
        json.dumps(res, indent=1, default=J._json_default) + "\n", encoding="utf-8"
    )
    print(json.dumps({k: res[k] for k in res if k != "summaries"}, indent=1, default=str))
    return res


if __name__ == "__main__":
    if sys.argv[1] == "--analyse":
        analyse(Path(sys.argv[2]), [Path(a) for a in sys.argv[3:]])
    elif sys.argv[1] == "--list":
        print(" ".join(CASES))
    else:
        d = None
        if "--days" in sys.argv:
            d = float(sys.argv[sys.argv.index("--days") + 1])
        if "--solver" in sys.argv:  # batch override after the C3D-S1 check
            solver = sys.argv[sys.argv.index("--solver") + 1]
            if solver not in ("lu", "fieldsplit", "mumps"):
                raise SystemExit(f"--solver: unknown value {solver!r}")
            CASES[sys.argv[1]]["solver"] = solver
        STOP_AFTER_CHECKPOINT = "--stop-after-checkpoint" in sys.argv
        every = 3600.0
        if "--checkpoint-every" in sys.argv:
            every = float(sys.argv[sys.argv.index("--checkpoint-every") + 1])
        raise SystemExit(run(sys.argv[1], Path(sys.argv[2]), d, every))
    _ = math
