"""Separate-process runs used by the parallel (B-37) and restart (B-38) benchmarks.

Each command builds the coupled THM-creep test problem of
:func:`geosimux.verification.thm_benchmarks.coupled_creep_problem`, runs it, and writes the
final nodal fields and committed integration-point state **with coordinates** (gathered on
rank 0) to an ``.npz`` file, so that runs on different numbers of ranks or in different
processes can be compared point by point.

Usage (normally invoked by the benchmarks)::

    mpiexec -n 2 python -m geosimux.verification.thm_process_runs fixed  CELL N T_END DT OUT.npz
    python -m geosimux.verification.thm_process_runs adaptive CELL N T_END OUT.npz \
        [--checkpoint-at K --directory DIR]
    python -m geosimux.verification.thm_process_runs restart  CELL N T_END DIR OUT.npz
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

#: adaptive-step policy shared by the uninterrupted and the restarted run (B-38)
POLICY: dict[str, Any] = {"dt_initial": 50.0, "dt_min": 1e-3, "dt_max": 200.0, "max_dgamma": 1e-3}


def snapshot(prob: Any) -> dict[str, np.ndarray]:
    """Owned nodal values and committed quadrature state with coordinates, gathered on rank 0."""
    comm = prob.msh.comm
    local: dict[str, np.ndarray] = {}
    for f in prob.fields:
        fun = prob.collapsed(f)
        V = fun.function_space
        n_owned = V.dofmap.index_map.size_local
        bs = V.dofmap.index_map_bs
        x = V.tabulate_dof_coordinates()[:n_owned]
        local[f"x_{f}"] = x
        local[f"v_{f}"] = fun.x.array[: n_owned * bs].reshape(n_owned, bs)
    # every region carries the same state names in the coupled test problem (one region)
    parts: dict[str, list[np.ndarray]] = {}
    for rd in prob.bridge.regions:
        xq = prob.bridge.quadrature_coordinates(rd)
        parts.setdefault("x_state", []).append(xq)
        for name, values in rd.store.committed_view().items():
            arr = np.asarray(values)
            width = int(np.prod(arr.shape[1:])) if arr.ndim > 1 else 1
            parts.setdefault(f"s_{name}", []).append(arr.reshape(arr.shape[0], width))
    local.update({k: np.concatenate(v, axis=0) for k, v in parts.items()})
    local["n_cells"] = np.array([prob.msh.topology.index_map(prob.msh.topology.dim).size_local])
    gathered = comm.gather(local, root=0)
    if comm.rank != 0:
        return {}
    assert gathered is not None
    out = {
        k: np.concatenate([g[k] for g in gathered], axis=0) for k in gathered[0] if k != "n_cells"
    }
    out["t"] = np.array(prob.t)
    out["n_ranks"] = np.array(comm.size)
    out["owned_cells_per_rank"] = np.array([g["n_cells"][0] for g in gathered])
    return out


def _save(path: str | Path, data: dict[str, np.ndarray]) -> None:
    if data:
        arrays: dict[str, Any] = dict(data)
        np.savez(path, **arrays)


def _problem(cell: str, n: int) -> Any:
    from geosimux.verification.thm_benchmarks import coupled_creep_problem

    return coupled_creep_problem(cell, n)


def run_fixed(cell: str, n: int, t_end: float, dt: float, out: str | Path) -> None:
    """Fixed steps (identical step sequence on any number of ranks)."""
    from geosimux.verification.thm_benchmarks import step

    prob = _problem(cell, n)
    n_steps = round(t_end / dt)
    for k in range(n_steps):
        step(prob, k * dt, (k + 1) * dt, f"fixed step {k}")
    _save(out, snapshot(prob))


def _controller(prob: Any, t_end: float) -> Any:
    from geosimux.solvers.time_control import TimeController, TimeStepPolicy

    return TimeController(TimeStepPolicy(**POLICY), 0.0, t_end, prob.breakpoints(0.0, t_end))


def run_adaptive(
    cell: str,
    n: int,
    t_end: float,
    out: str | Path,
    checkpoint_at: int | None = None,
    directory: str | None = None,
) -> None:
    """Uninterrupted adaptive run; optionally writes a checkpoint after accepted step K."""
    from geosimux.io.checkpoint import save_checkpoint
    from geosimux.solvers.time_control import integrate

    prob = _problem(cell, n)
    ctrl = _controller(prob, t_end)
    count = [0]

    def on_accept(_t: float, _m: Any) -> None:
        count[0] += 1
        if checkpoint_at is not None and count[0] == checkpoint_at:
            assert directory is not None
            save_checkpoint(prob, directory, "b38", controller=ctrl)

    report = integrate(prob, ctrl, on_accept)
    data = snapshot(prob)
    if data:
        data["n_accepted"] = np.array(report.n_accepted)
        data["n_rejected"] = np.array(report.n_rejected)
    _save(out, data)


def run_restart(cell: str, n: int, t_end: float, directory: str, out: str | Path) -> None:
    """New process: rebuild, load the checkpoint, continue to ``t_end``."""
    from geosimux.io.checkpoint import load_checkpoint
    from geosimux.solvers.time_control import integrate

    prob = _problem(cell, n)
    ctrl = _controller(prob, t_end)
    t_restart = load_checkpoint(prob, directory, "b38", controller=ctrl)
    n_before = ctrl.n_accepted
    integrate(prob, ctrl)
    data = snapshot(prob)
    if data:
        data["n_accepted"] = np.array(ctrl.n_accepted)
        data["n_rejected"] = np.array(ctrl.n_rejected)
        data["n_accepted_after_restart"] = np.array(ctrl.n_accepted - n_before)
        data["t_restart"] = np.array(t_restart)
    _save(out, data)


def compare(a: dict[str, np.ndarray], b: dict[str, np.ndarray]) -> dict[str, float]:
    """Max difference per quantity relative to its max magnitude, matched by coordinates."""
    from scipy.spatial import cKDTree

    out: dict[str, float] = {}
    for key in a:
        if not (key.startswith("v_") or key.startswith("s_")):
            continue
        xkey = "x_state" if key.startswith("s_") else f"x_{key[2:]}"
        xa, xb = a[xkey], b[xkey]
        tree = cKDTree(xb)
        dist, idx = tree.query(xa)
        scale = max(float(np.max(np.abs(xa))), 1.0)
        if dist.size and float(np.max(dist)) > 1e-10 * scale:
            raise ValueError(f"{key}: point sets differ (max distance {float(np.max(dist)):.3e})")
        if np.unique(idx).size != idx.size:
            raise ValueError(f"{key}: coordinate matching is not one-to-one")
        va, vb = a[key], b[key][idx]
        ref = float(np.max(np.abs(va)))
        diff = float(np.max(np.abs(va - vb))) if va.size else 0.0
        out[key] = diff / ref if ref > 0.0 else diff
    return out


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="thm_process_runs")
    sub = parser.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fixed")
    f.add_argument("cell")
    f.add_argument("n", type=int)
    f.add_argument("t_end", type=float)
    f.add_argument("dt", type=float)
    f.add_argument("out")
    a = sub.add_parser("adaptive")
    a.add_argument("cell")
    a.add_argument("n", type=int)
    a.add_argument("t_end", type=float)
    a.add_argument("out")
    a.add_argument("--checkpoint-at", type=int, default=None)
    a.add_argument("--directory", default=None)
    r = sub.add_parser("restart")
    r.add_argument("cell")
    r.add_argument("n", type=int)
    r.add_argument("t_end", type=float)
    r.add_argument("directory")
    r.add_argument("out")
    args = parser.parse_args(argv)
    if args.cmd == "fixed":
        run_fixed(args.cell, args.n, args.t_end, args.dt, args.out)
    elif args.cmd == "adaptive":
        run_adaptive(args.cell, args.n, args.t_end, args.out, args.checkpoint_at, args.directory)
    else:
        run_restart(args.cell, args.n, args.t_end, args.directory, args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
