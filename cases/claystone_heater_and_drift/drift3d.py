"""Long-term 3D disposal-drift cases, COx primary and OPA contrast.

Usage::

    mpirun -n 4 python3 cases/claystone_heater_and_drift/drift3d.py CASE OUT_DIR [--until YEARS] [--solver S]
        [--checkpoint-every SECONDS]
    python3 cases/claystone_heater_and_drift/drift3d.py --analyse OUT_DIR

Symmetry cell of an infinite drift array: x ∈ [0, 20] m (half spacing), y ∈ [0, 500] m (y = 0 the
repository plane), z ∈ [0, 3.8] m (half the canister pitch; canister z ≤ 2.3 m). Hexahedral
O-grid (uniform angles to r = 10 m) joined by straight lines to graded points on the rectangle;
Q1 displacements, FGMRES/fieldsplit (D9-S1 checks LU).
Canister heat P(t) of Hökmark & Fälth (2003) SKB TR-03-09 Eq. 2-1 (40-year fuel). Buffer bracket
B0 (open, drained) and B3 (3 MPa support and resaturation over 10 years; Müller et al. 2017).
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

DAY = 86400.0
YEAR = 365.25 * DAY
R_W = 1.5
HALF_X, Y_TOP, HALF_PITCH, CAN_HALF = 20.0, 500.0, 3.8, 2.3
CAN_LENGTH = 4.6
# Bure main level (Simo et al. 2025, anisotropic case): σ_h along x, σ_v along y, σ_H along z
SIG_H_MIN, SIG_V, SIG_H_MAX = 12.4e6, 12.7e6, 16.4e6
P0, T0 = 4.7e6, 295.15
P_ATM = 0.1e6
T_EMPLACE = 30.0 * DAY
P0_CAN = 1545.3  # W, 40-year fuel (Hökmark & Fälth 2003, Table 2-1)
DECAY = ((20.0, 0.049), (50.0, 0.696), (200.0, -0.059), (500.0, 0.271), (2000.0, 0.027),
         (5000.0, -0.010), (20000.0, 0.026))  # fmt: skip
"""(t_i [years], a_i) of Hökmark & Fälth (2003) Eq. 2-1, Table 2-1, 40-year fuel."""
SUPPORT_B3, T_RAMP_B3 = 3.0e6, 10.0 * YEAR
Q_COX = 45e3  # Zhang (2018), COx
CONV_STOP = 0.15
"""Validity stop: wall convergence beyond the small-strain range."""
L1A_A, L1A_N = 5.024706683e-12, 1.0  # OPA L1 (configs/materials/clay/opa_hed_L1.yaml)
OUT_YEARS = (0.1, 1.0, 3.0, 10.0, 30.0, 100.0, 300.0, 1e3, 3e3, 1e4, 3e4, 1e5, 3e5, 1e6)
SEGMENTS = ((5.0, 20.0 * DAY), (100.0, YEAR), (1e4, 50.0 * YEAR), (1e6, 5000.0 * YEAR))
"""(end [years], dt_max [s]) of the run segments."""

CASES: dict[str, dict[str, Any]] = {}
for _lv in ("L1", "L2bE"):
    CASES[f"D9-COX-{_lv}"] = {"rock": "cox", "level": _lv, "buffer": "B0"}
    CASES[f"D9-COX-{_lv}-B3"] = {"rock": "cox", "level": _lv, "buffer": "B3"}
for _lv in ("L1A", "L2bA"):
    CASES[f"D9-OPA-{_lv}"] = {"rock": "opa", "level": _lv, "buffer": "B0"}
CASES["D9-COX-L2bE-dt"] = {"rock": "cox", "level": "L2bE", "buffer": "B0", "dt_factor": 0.5}
CASES["D9-COX-L2bE-h"] = {"rock": "cox", "level": "L2bE", "buffer": "B0", "refine": 2}
CASES["D9-S1-lu"] = {"rock": "cox", "level": "L2bE", "buffer": "B0", "until": 2.0, "solver": "lu"}
CASES["D9-S1-fs"] = {"rock": "cox", "level": "L2bE", "buffer": "B0", "until": 2.0}


def canister_power(t_after: np.ndarray | float) -> np.ndarray:
    """P(t) [W] of one canister, t [s] after emplacement (Hökmark & Fälth 2003 Eq. 2-1)."""
    ty = np.asarray(t_after, dtype=float) / YEAR
    return P0_CAN * sum(a * np.exp(-ty / ti) for ti, a in DECAY)


def _rect_boundary_points() -> np.ndarray:
    """Points on the rectangle boundary x = HALF_X, then y = Y_TOP, counter-clockwise."""
    ys = [0.0, 1.0, 2.0, 3.5, 5.0, 7.0, 9.5, 12.5, 16.0, 20.0, 26.0, 35.0, 50.0, 75.0, 110.0,
          170.0, 260.0, 380.0, Y_TOP]  # fmt: skip
    xs = [15.0, 10.0, 5.0, 0.0]
    return np.array([(HALF_X, y) for y in ys] + [(x, Y_TOP) for x in xs])


def _radial(n: int, a: float, b: float, ratio: float) -> np.ndarray:
    """n + 1 points from a to b, geometric with last/first spacing ``ratio``."""
    if n == 1:
        return np.array([a, b])
    q = ratio ** (1.0 / (n - 1))
    w = q ** np.arange(n)
    c = np.concatenate([[0.0], np.cumsum(w)]) / w.sum()
    return a + (b - a) * c


def section_nodes(refine: int = 1) -> tuple[np.ndarray, int, int]:
    """Cross-section nodes (n_theta+1) × (n_rad+1): O-grid ring to r_c, then lines to the
    rectangle boundary."""
    bpts = _rect_boundary_points()
    if refine > 1:  # insert midpoints along the boundary
        mids = 0.5 * (bpts[1:] + bpts[:-1])
        out = np.empty((2 * len(bpts) - 1, 2))
        out[0::2], out[1::2] = bpts, mids
        bpts = out
    # uniform angles inside the core r ≤ r_c; straight lines from the core circle to the
    # (graded) boundary points outside it, so the wall cells keep a moderate aspect ratio
    theta = np.linspace(0.0, 0.5 * math.pi, len(bpts))
    r_c = 10.0
    inner = _radial(12 * refine, R_W, r_c, 8.0)
    outer_s = _radial(14 * refine, 0.0, 1.0, 12.0)[1:]
    d = np.column_stack([np.cos(theta), np.sin(theta)])
    nodes = []
    for j in range(len(theta)):
        ring = [rr * d[j] for rr in inner]
        p_c = r_c * d[j]
        ring += [p_c + s * (bpts[j] - p_c) for s in outer_s]
        nodes.append(ring)
    arr = np.asarray(nodes)  # (n_theta + 1, n_rad + 1, 2)
    return arr, arr.shape[0] - 1, arr.shape[1] - 1


def z_nodes(refine: int = 1) -> np.ndarray:
    z = np.array([0.0, 0.5, 1.0, 1.5, 1.9, 2.15, CAN_HALF, 2.45, 2.7, 3.1, 3.5, HALF_PITCH])
    if refine > 1:
        z = np.sort(np.concatenate([z, 0.5 * (z[1:] + z[:-1])]))
    return z


def mesh(refine: int = 1) -> Any:
    import basix.ufl
    import ufl
    from dolfinx import default_real_type
    from dolfinx import mesh as dmesh
    from mpi4py import MPI

    comm = MPI.COMM_WORLD
    if comm.rank == 0:
        sec, n_t, n_r = section_nodes(refine)
        zz = z_nodes(refine)
        n_z = zz.size - 1
        p2 = sec.reshape(-1, 2)
        pts = np.vstack([np.column_stack([p2, np.full(len(p2), z)]) for z in zz])
        n2 = len(p2)

        def nid(j: int, i: int, k: int) -> int:
            return k * n2 + j * (n_r + 1) + i

        cells = []
        for k in range(n_z):
            for j in range(n_t):
                for i in range(n_r):
                    # basix hexahedron order: (0,0,0),(1,0,0),(0,1,0),(1,1,0), then z + 1
                    v = [nid(j, i, k), nid(j, i + 1, k), nid(j + 1, i, k), nid(j + 1, i + 1, k)]
                    cells.append(v + [q + n2 for q in v])
        cells_a = np.asarray(cells, dtype=np.int64)
    else:
        pts, cells_a = np.zeros((0, 3)), np.zeros((0, 8), dtype=np.int64)
    element = ufl.Mesh(
        basix.ufl.element("Lagrange", "hexahedron", 1, shape=(3,), dtype=default_real_type)
    )
    return dmesh.create_mesh(comm, cells_a, element, np.asarray(pts, dtype=default_real_type))


def material(case: dict[str, Any]) -> Any:
    from geosimux.config.loader import load_material

    if case["rock"] == "cox":
        mat = load_material(ROOT / f"configs/materials/clay/cox_bure_{case['level']}.yaml")
        c = mat.constitutive
        creep = c.creep.model_copy(update={"Q": Q_COX})  # type: ignore[union-attr]
        return mat.model_copy(update={"constitutive": c.model_copy(update={"creep": creep})})
    mat = load_material(ROOT / "configs/materials/clay/opa_hed3d_L2bA_ath.yaml")
    tr = mat.elastic.transverse.model_copy(update={"axis": (0.0, 1.0, 0.0)})  # type: ignore[union-attr]
    el = mat.elastic.model_copy(update={"transverse": tr})
    c = mat.constitutive
    creep = c.creep.model_copy(update={"Q": 45e3})  # type: ignore[union-attr]
    if case["level"] == "L1A":
        creep = creep.model_copy(update={"A": L1A_A, "n": L1A_N})
        cons = c.model_copy(update={"level": "L1A", "creep": creep, "isotropic": None})
    else:
        cons = c.model_copy(update={"creep": creep})
    return mat.model_copy(update={"elastic": el, "constitutive": cons})


def build(name: str) -> Any:
    import ufl

    from geosimux.constitutive.registry import build_model
    from geosimux.coupling.materials import Region, all_local_cells, properties_from_material
    from geosimux.coupling.thm_problem import THMProblem, THMSettings
    from geosimux.fluids.water import PolynomialWaterDensity, VogelWaterViscosity
    from geosimux.geometry.structured import boundary_facets
    from geosimux.loading.waveforms import PiecewiseLinear

    c = CASES[name]
    msh = mesh(int(c.get("refine", 1)))
    mat = material(c)
    region = Region("clay", all_local_cells(msh), build_model(mat), properties_from_material(mat))
    settings = THMSettings(
        "three_dimensional",
        u_degree=1,
        quadrature_degree=2,  # 2×2×2 Gauss, full integration of trilinear hexahedra (A1)
        linear_solver=c.get("solver", "fieldsplit"),
        fluid_density=PolynomialWaterDensity.from_json(ROOT / "data/water/iapws95_lnrho_poly.json"),
        fluid_viscosity=VogelWaterViscosity.from_json(ROOT / "data/water/water_viscosity_fit.json"),
    )
    prob = THMProblem(msh, [region], settings)
    tol = 1e-6

    def rad(x: np.ndarray) -> np.ndarray:
        return np.asarray(np.hypot(x[0], x[1]))

    on_wall = lambda x: np.abs(rad(x) - R_W) < tol  # noqa: E731
    prob.boundary("wall_can", boundary_facets(msh, lambda x: on_wall(x) & (x[2] <= CAN_HALF + tol)))
    prob.boundary("wall_gap", boundary_facets(msh, lambda x: on_wall(x) & (x[2] >= CAN_HALF - tol)))
    planes = {"x0": (0, 0.0), "y0": (1, 0.0), "x1": (0, HALF_X), "z0": (2, 0.0),
              "z1": (2, HALF_PITCH), "top": (1, Y_TOP)}  # fmt: skip
    for nm, (ax, val) in planes.items():
        prob.boundary(nm, boundary_facets(msh, lambda x, ax=ax, val=val: np.abs(x[ax] - val) < tol))
    for nm, ax in (("x0", 0), ("x1", 0), ("y0", 1), ("z0", 2), ("z1", 2)):
        prob.add_dirichlet("M", nm, 0.0, component=ax)
    # wall: release of the anisotropic in-situ traction over 1 day; B3 support afterwards
    x = ufl.SpatialCoordinate(msh)
    r = ufl.sqrt(x[0] ** 2 + x[1] ** 2)
    n = ufl.as_vector([-x[0] / r, -x[1] / r, 0.0])  # outward normal of the rock at the wall
    t = prob.time
    keep = 1.0 - ufl.min_value(t / DAY, 1.0)
    sig0_n = ufl.as_vector([-SIG_H_MIN * n[0], -SIG_V * n[1], 0.0])
    trac = keep * sig0_n
    b3 = c["buffer"] == "B3"
    if b3:
        ramp = ufl.max_value(0.0, ufl.min_value((t - T_EMPLACE) / T_RAMP_B3, 1.0))
        trac = trac - SUPPORT_B3 * ramp * n
    for wall in ("wall_can", "wall_gap"):
        prob.add_traction(wall, trac)
        if b3:
            pw = PiecewiseLinear((0.0, DAY, T_EMPLACE, T_EMPLACE + T_RAMP_B3),
                                 (P0, P_ATM, P_ATM, P0))  # fmt: skip
        else:
            pw = PiecewiseLinear((0.0, DAY), (P0, P_ATM))
        prob.add_dirichlet("H", wall, pw)
    # canister heat into the rock over the canister section of the wall
    ta = ufl.max_value(t - T_EMPLACE, 0.0)
    on = ufl.conditional(ufl.ge(t, T_EMPLACE), 1.0, 0.0) * ufl.min_value(ta / DAY, 1.0)
    power = P0_CAN * sum(a * ufl.exp(-ta / (ti * YEAR)) for ti, a in DECAY)
    prob.add_heat_flux("wall_can", -on * power / (2.0 * math.pi * R_W * CAN_LENGTH))
    prob.add_traction("top", [0.0, -SIG_V, 0.0])
    prob.add_dirichlet("H", "top", P0)
    prob.add_dirichlet("T", "top", T0)
    prob.set_initial_state(
        stress=-np.diag([SIG_H_MIN, SIG_V, SIG_H_MAX]), pressure=P0, temperature=T0
    )
    return prob


PROBE_Z = {"can": 0.0, "gap": HALF_PITCH}


def probes(prob: Any) -> dict[str, float]:
    from geosimux.io.thm_output import point_value

    out: dict[str, float] = {}
    for tag, z in PROBE_Z.items():
        ux = point_value("M", (R_W, 0.0, z), 0)(prob)
        uy = point_value("M", (0.0, R_W, z), 1)(prob)
        out[f"conv_x_{tag}"] = -ux / R_W  # mirror: diameter change / diameter = −u/R
        out[f"conv_y_{tag}"] = -uy / R_W
        out[f"T_wall_{tag}"] = point_value("T", (R_W, 0.0, z))(prob)
    for d in (1.0, 3.0, 5.0):
        out[f"p_x_{d:g}m"] = point_value("H", (R_W + d, 0.0, 0.0))(prob)
        out[f"p_y_{d:g}m"] = point_value("H", (0.0, R_W + d, 0.0))(prob)
    return out


STOP_AFTER_CHECKPOINT = False
"""Test only (restart equivalence): end the run after its first checkpoint."""


def _arm_watchdog() -> None:
    """Hang diagnosis: with GEOSIMUX_WATCHDOG_S set, every rank writes the Python stack of
    all its threads to stderr if no step is accepted for that many seconds (re-armed at each
    accepted step; works while a rank is stuck in compiled code)."""
    import faulthandler
    import os

    sec = float(os.environ.get("GEOSIMUX_WATCHDOG_S") or os.environ.get("THMC_WATCHDOG_S") or 0)
    if sec > 0:
        faulthandler.cancel_dump_traceback_later()
        faulthandler.dump_traceback_later(sec, repeat=True)


class StopForTest(Exception):
    """Raised after the first checkpoint when STOP_AFTER_CHECKPOINT is set."""


class ClosureStop(Exception):
    """The wall convergence passed CONV_STOP."""


def run(name: str, out_dir: str, until: float | None = None, every_s: float = 3600.0) -> int:
    """Run one case. A completed case is skipped; an interrupted one resumes from its last
    checkpoint (same rank count). Every ``every_s`` s of wall time: a checkpoint and a partial
    ``<case>.json`` (status ``running``); one progress line per accepted step in
    ``<case>_progress.txt``; the partial record on failure (A2)."""
    from mpi4py import MPI

    from geosimux.io.checkpoint import load_checkpoint, save_checkpoint
    from geosimux.io.run_control import RunControl, completed
    from geosimux.solvers.time_control import TimeController, TimeStepPolicy

    comm = MPI.COMM_WORLD
    out = Path(out_dir)
    c = CASES[name]
    if completed(out, name):
        if comm.rank == 0:
            print(f"{name}: already completed, skipped", flush=True)
        return 0
    until = until if until is not None else c.get("until")
    fac = float(c.get("dt_factor", 1.0))
    t_wall = time.time()
    status, msg = "completed", ""
    hist: list[dict[str, Any]] = []
    st: dict[str, Any] = {"n": [0, 0], "wall_before": 0.0, "restarts": 0, "out_idx": 0}
    rc = RunControl(comm, out, name, every_s)
    _arm_watchdog()

    def wall() -> float:
        return float(st["wall_before"] + time.time() - t_wall)

    def write(stat: str, message: str) -> None:
        res = {"case": name, "config": c, "status": stat, "message": message,
               "wall_s": wall(), "history": hist, "n_accepted": st["n"][0],
               "n_rejected": st["n"][1], "restarts": st["restarts"]}  # fmt: skip
        if comm.rank == 0:
            tmp = out / f"{name}.json.tmp"
            tmp.write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
            tmp.replace(out / f"{name}.json")

    try:
        prob = build(name)
        info = rc.latest()
        dt_next = None
        if info is not None:
            slot = str(info["slot"])
            load_checkpoint(prob, rc.ck_dir, f"{name}_{slot}")
            hp = rc.slot_path(slot).with_name(f"{name}_{slot}_history.json")
            h_all = json.loads(hp.read_text(encoding="utf-8")) if comm.rank == 0 else None
            hist.extend(comm.bcast(h_all, root=0))
            dt_next = info.get("dt_next")
            st["n"] = [int(info.get("accepted", 0)), int(info.get("rejected", 0))]
            st["wall_before"] = float(info.get("wall_s", 0.0))
            st["restarts"] = int(info.get("restarts", 0)) + 1
            st["out_idx"] = int(info.get("out_idx", 0))
            rc.progress(f"# resumed at t = {prob.t / YEAR:.6g} y from slot {slot}")
        else:
            rc.progress(f"# {name}: t [y], max convergence, T_wall,can [K], newton, wall [s]")
        targets = [y * YEAR for y in OUT_YEARS]

        def save(base: Path) -> None:
            save_checkpoint(prob, rc.ck_dir, base.name, controller=prob.controller)
            if comm.rank == 0:
                hp = base.with_name(base.name + "_history.json")
                hp.write_text(json.dumps(hist, default=float), encoding="utf-8")

        def on_accept(t_acc: float, m: Any) -> None:
            _arm_watchdog()
            row = {"year": t_acc / YEAR, **probes(prob)}
            conv = max(abs(row[k]) for k in row if k.startswith("conv_"))
            ctl = prob.controller
            st["n"] = [n0[0] + ctl.n_accepted, n0[1] + ctl.n_rejected]
            rc.progress(f"{t_acc / YEAR:.6g} {conv:.5g} {row['T_wall_can']:.3f} "
                        f"{getattr(m, 'newton_iterations', -1)} {wall():.0f}")  # fmt: skip
            k = st["out_idx"]
            if k < len(targets) and t_acc >= targets[k] - 1.0:
                while k < len(targets) and t_acc >= targets[k] - 1.0:
                    k += 1
                st["out_idx"] = k
                hist.append(row)
            elif len(hist) == 0 or t_acc / YEAR > 1.05 * hist[-1]["year"]:
                hist.append(row)
            if conv > CONV_STOP:
                hist.append(row)
                raise ClosureStop(f"convergence {conv:.3f} at {t_acc / YEAR:.4g} years")
            if rc.due():
                rc.commit(save, {"t": prob.t, "dt_next": ctl.dt, "accepted": st["n"][0],
                                 "rejected": st["n"][1], "restarts": st["restarts"],
                                 "out_idx": st["out_idx"], "wall_s": wall()})  # fmt: skip
                write("running", f"checkpoint at {prob.t / YEAR:.6g} years")
                if STOP_AFTER_CHECKPOINT:
                    raise StopForTest(prob.t)

        t_end_all = (until if until is not None else SEGMENTS[-1][0]) * YEAR
        breaks = [T_EMPLACE, T_EMPLACE + DAY, *targets]
        for y_end, dt_max in SEGMENTS:
            t_seg = min(y_end * YEAR, t_end_all)
            if prob.t >= t_seg * (1 - 1e-12):
                continue
            policy = TimeStepPolicy(
                dt_initial=600.0 * fac,
                dt_min=1.0,
                dt_max=dt_max * fac,
                max_dgamma=2e-4,
                max_dp=0.25e6,
                max_dT=2.0,
            )
            extra = [b for b in breaks if prob.t < b < t_seg]
            bps = sorted(set(prob.breakpoints(prob.t, t_seg)) | set(extra))
            ctl = TimeController(policy, prob.t, t_seg, bps)
            if dt_next is not None:  # continue with the step of the interrupted controller
                ctl.dt = min(float(dt_next), policy.dt_max, t_seg - prob.t)
                dt_next = None
            n0 = list(st["n"])
            prob.run(t_seg, policy, on_accept=on_accept, controller=ctl)
            if t_seg >= t_end_all * (1 - 1e-12):
                break
    except ClosureStop as stop:
        status, msg = "closure_stop", str(stop)
    except StopForTest:
        if comm.rank == 0:
            print(f"{name}: stopped after the first checkpoint (test)", flush=True)
        return 0
    except Exception as exc:  # report, do not hide; keep the partial record
        import traceback

        status, msg = "failed", f"{type(exc).__name__}: {exc}"[:600]
        traceback.print_exc()
    write(status, msg)
    if comm.rank == 0:
        print(f"{name}: {status} {msg} rows={len(hist)} wall={wall():.0f}s", flush=True)
    return 0 if status in ("completed", "closure_stop") else 1


def _conv_at(r: dict[str, Any], year: float) -> float | None:
    """Larger convergence direction at the canister middle, interpolated in log time; None
    when the run did not reach ``year`` (a closure stop is handled by the caller)."""
    h = r["history"]
    ys = np.array([q["year"] for q in h])
    if ys.size == 0 or ys[-1] < year * (1 - 1e-9):
        return None
    vals = np.array([max(q["conv_x_can"], q["conv_y_can"]) for q in h])
    return float(np.interp(np.log10(year), np.log10(np.maximum(ys, 1e-6)), vals))


def analyse(out_dir: str) -> dict[str, Any]:
    out = Path(out_dir)
    rs = {p.stem: json.loads(p.read_text(encoding="utf-8")) for p in out.glob("D9-*.json")}
    res: dict[str, Any] = {"status": {k: v["status"] for k, v in rs.items()}}

    def conv(name: str, year: float) -> float | None:
        r = rs.get(name)
        if r is None:
            return None
        v = _conv_at(r, year)
        if v is None and r["status"] == "closure_stop":
            return CONV_STOP  # lower bound
        return v

    u = None
    base, dt, hh = (conv(f"D9-COX-L2bE{s}", 1e3) for s in ("", "-dt", "-h"))
    if None not in (base, dt, hh):
        assert base is not None and dt is not None and hh is not None
        u = max(abs(base - dt), abs(base - hh))
        res["U"] = {"U": u, "base": base, "dt": dt, "h": hh}
    for tag, (a, b) in {"H-W4-3D": ("D9-COX-L1", "D9-COX-L2bE"),
                        "OPA": ("D9-OPA-L1A", "D9-OPA-L2bA"),
                        "B3": ("D9-COX-L1-B3", "D9-COX-L2bE-B3")}.items():  # fmt: skip
        ca, cb = conv(a, 1e3), conv(b, 1e3)
        if ca is not None and cb is not None:
            d = ca - cb
            res[tag] = {"D": d, "c_memoryless": ca, "c_hardening": cb,
                        "supported": None if u is None else bool(d > 2 * u)}  # fmt: skip
    if "B3" in res and "H-W4-3D" in res:
        res["buffer_effect"] = abs(res["B3"]["D"] - res["H-W4-3D"]["D"])
    s1 = (rs.get("D9-S1-lu"), rs.get("D9-S1-fs"))
    if all(r is not None and r["history"] for r in s1):
        a, b = s1[0]["history"][-1], s1[1]["history"][-1]  # type: ignore[index]
        keys = [k for k in a if k != "year"]
        rel = max(abs(a[k] - b[k]) / max(abs(a[k]), 1e-12) for k in keys)
        res["D9-S1"] = {"max_rel": rel, "passed": bool(rel <= 1e-6)}
    table = {}
    for k, r in rs.items():
        table[k] = {f"{y:g}y": _conv_at(r, y) for y in (10, 100, 1e3, 1e4, 1e5, 1e6)}
        h = r["history"]
        if h:
            table[k]["T_wall_max"] = max(q["T_wall_can"] for q in h)
            ts = [q["year"] for q in h if max(q["conv_x_can"], q["conv_y_can"]) >= 0.05]
            table[k]["t_5pct_years"] = ts[0] if ts else None
    res["table"] = table
    (out / "d9_analysis.json").write_text(json.dumps(res, indent=1, default=float) + "\n",
                                          encoding="utf-8")  # fmt: skip
    print(json.dumps({k: v for k, v in res.items() if k != "table"}, indent=1, default=str))
    return res


if __name__ == "__main__":
    if sys.argv[1] == "--analyse":
        analyse(sys.argv[2])
    elif sys.argv[1] == "--list":
        print(" ".join(CASES))
    else:
        u_arg = None
        if "--until" in sys.argv:
            u_arg = float(sys.argv[sys.argv.index("--until") + 1])
        if "--solver" in sys.argv:  # batch override after the D9-S1 check
            solver = sys.argv[sys.argv.index("--solver") + 1]
            if solver not in ("lu", "fieldsplit", "mumps"):
                raise SystemExit(f"--solver: unknown value {solver!r}")
            CASES[sys.argv[1]]["solver"] = solver
        STOP_AFTER_CHECKPOINT = "--stop-after-checkpoint" in sys.argv
        every = 3600.0
        if "--checkpoint-every" in sys.argv:
            every = float(sys.argv[sys.argv.index("--checkpoint-every") + 1])
        raise SystemExit(run(sys.argv[1], sys.argv[2], u_arg, every))
