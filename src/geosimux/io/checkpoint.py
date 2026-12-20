"""Checkpoint and restart of a :class:`geosimux.coupling.thm_problem.THMProblem`.

Per MPI rank one ``.npz`` file with: the full local arrays (owned and ghost) of the current and
committed solution vectors and of the committed porosity, every region's committed
integration-point state, the time, the convergence reference norms, the cumulative balances and
the time-controller state when given. Restart requires the same mesh, the same problem set-up
and the same number of ranks (the partition is checked: local cell count, array layout and a
SHA-1 fingerprint of the local mesh geometry); the run then continues bit-identically.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np


def _path(directory: str | Path, tag: str, rank: int) -> Path:
    return Path(directory) / f"checkpoint_{tag}_rank_{rank}.npz"


def save_checkpoint(
    problem: Any, directory: str | Path, tag: str = "latest", controller: Any = None
) -> Path:
    """Write the checkpoint of this rank; returns its path."""
    comm = problem.msh.comm
    folder = Path(directory)
    folder.mkdir(parents=True, exist_ok=True)
    arrays: dict[str, Any] = {
        "w": problem.w.x.array.copy(),
        "w_n": problem.w_n.x.array.copy(),
        "phi_n": problem.phi_n.x.array.copy(),
        "t": np.array(problem.t),
        "n_ranks": np.array(comm.size),
        "n_cells_local": np.array(
            problem.msh.topology.index_map(problem.msh.topology.dim).size_local
        ),
        "geometry_sha1": np.array(_fingerprint(problem)),
        "meta": np.array(
            json.dumps(
                {
                    "block_ref": problem.block_ref,
                    "cumulative": problem.cumulative,
                    "n_history": len(problem.history),
                    "controller": _controller_state(controller),
                }
            )
        ),
    }
    for rd in problem.bridge.regions:
        for name, values in rd.store.committed_view().items():
            arrays[f"state__{rd.region.name}__{name}"] = np.asarray(values).copy()
    path = _path(folder, tag, comm.rank)
    np.savez(path, **arrays)
    return path


def load_checkpoint(
    problem: Any, directory: str | Path, tag: str = "latest", controller: Any = None
) -> float:
    """Restore a checkpoint into an identically built problem; returns the time."""
    comm = problem.msh.comm
    path = _path(directory, tag, comm.rank)
    with np.load(path) as data:
        if int(data["n_ranks"]) != comm.size:
            raise ValueError(
                f"{path}: written on {int(data['n_ranks'])} ranks, restarting on {comm.size}"
            )
        n_local = problem.msh.topology.index_map(problem.msh.topology.dim).size_local
        if int(data["n_cells_local"]) != n_local or data["w"].shape != problem.w.x.array.shape:
            raise ValueError(f"{path}: different partition or problem layout")
        if "geometry_sha1" in data and str(data["geometry_sha1"]) != _fingerprint(problem):
            raise ValueError(f"{path}: different mesh partition (geometry fingerprint)")
        problem.w.x.array[:] = data["w"]
        problem.w_n.x.array[:] = data["w_n"]
        problem.phi_n.x.array[:] = data["phi_n"]
        for f in (problem.w, problem.w_n, problem.phi_n):
            f.x.scatter_forward()
        for rd in problem.bridge.regions:
            for name in rd.store.spec.names:
                rd.store.set_committed(name, data[f"state__{rd.region.name}__{name}"])
        problem.t = float(data["t"])
        meta = json.loads(str(data["meta"]))
    problem.block_ref = {k: float(v) for k, v in meta["block_ref"].items()}
    problem.cumulative = {
        k: {kk: float(vv) for kk, vv in v.items()} for k, v in meta["cumulative"].items()
    }
    if controller is not None and meta.get("controller"):
        c = meta["controller"]
        controller.t = c["t"]
        controller.dt = c["dt"]
        controller.n_accepted = c["n_accepted"]
        controller.n_rejected = c["n_rejected"]
    return problem.t


def mesh_fingerprint(obj: Any) -> str | None:
    """SHA-1 of the local mesh geometry of ``obj`` (coordinates rounded to 1e-9 relative).

    The mesh is ``obj.msh`` or, failing that, ``obj.prob.msh``; ``None`` when there is none.
    Also used by :mod:`geosimux.coupling.checkpoint` (coupling may import io, io may not import
    coupling: docs/02 §2.2). Moved here unchanged from ``coupling/checkpoint.py``.
    """
    msh = getattr(obj, "msh", None)
    if msh is None:
        msh = getattr(getattr(obj, "prob", None), "msh", None)
    if msh is None:
        return None
    x = np.asarray(msh.geometry.x)
    scale = max(1.0, float(np.max(np.abs(x)))) if x.size else 1.0
    q = np.round(x / scale * 1e9).astype(np.int64)
    return hashlib.sha1(q.tobytes()).hexdigest()


def _fingerprint(problem: Any) -> str:
    out = mesh_fingerprint(problem)
    assert out is not None
    return out


def _controller_state(controller: Any) -> dict[str, Any] | None:
    if controller is None:
        return None
    return {
        "t": controller.t,
        "dt": controller.dt,
        "n_accepted": controller.n_accepted,
        "n_rejected": controller.n_rejected,
    }
