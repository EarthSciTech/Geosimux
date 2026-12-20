"""Checkpoint and restart of a solver object graph (serial).

A checkpoint is the complete numerical state of an object such as a
:class:`~geosimux.coupling.flow_models.compositional_fv.TwoPhaseFV`: every DOLFINx
``Function`` and ``Constant``, every NumPy array, and every Python scalar reachable from it
through attributes and containers of ``geosimux`` objects. Each is stored under its attribute
path (``"faults.s"``, ``"bridge.regions[0].store._committed[R_st]"``, ...).

Restart rebuilds the case with the same code and inputs, then restores the arrays in place.
The object graph of a deterministic build is identical, so paths match one to one. A path or
shape mismatch is an error, never skipped silently. Geometry and operator caches are
restored too (identical values), which is harmless and keeps the rule simple.

Not covered: PETSc objects (rebuilt on demand) and SciPy sparse operators (constants of the
build).

**Parallel runs** (A2): each rank writes its own pair of files,
``<path>.r<rank>of<size>.npz/.json``, holding its local arrays (owned and ghost entries). A
restart needs the same build and the same number of ranks. The partition is checked with a
SHA-1 fingerprint of the rank's local mesh geometry, stored in the metadata: a different
partition, even one with equal array sizes, is refused.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np

from geosimux.io.checkpoint import mesh_fingerprint

_SCALARS = (bool, int, float)


def _is_function(o: Any) -> bool:
    return type(o).__name__ == "Function" and hasattr(o, "x") and hasattr(o.x, "array")


def _is_constant(o: Any) -> bool:
    # a DOLFINx Constant (``value`` is a property); geosimux property laws named Constant have a
    # ``value`` method and are walked as ordinary objects
    return type(o).__name__ == "Constant" and hasattr(o, "value") and not callable(o.value)


def _owned(o: Any) -> bool:
    mod = type(o).__module__ or ""
    return mod.startswith("geosimux")


def _walk(root: Any) -> Iterator[tuple[str, Any, Any, Any]]:
    """Yield (path, parent, key, value) for every leaf of interest, first path wins."""
    seen: set[int] = set()
    stack: list[tuple[str, Any]] = [("", root)]
    while stack:
        path, obj = stack.pop()
        if id(obj) in seen:
            continue
        seen.add(id(obj))
        if isinstance(obj, dict):
            items: list[tuple[Any, Any]] = [(k, v) for k, v in obj.items() if _plain_key(k)]
            fmt = "{}[{}]"
        elif isinstance(obj, list | tuple):
            items = list(enumerate(obj))
            fmt = "{}[{}]"
        elif _owned(obj) and hasattr(obj, "__dict__"):
            items = list(vars(obj).items())
            fmt = "{}.{}" if path else "{}{}"
        else:
            continue
        for key, val in items:
            p = fmt.format(path, key)
            if _is_function(val) or _is_constant(val):
                if id(val) not in seen:
                    seen.add(id(val))
                    yield p, obj, key, val
            elif isinstance(val, np.ndarray):
                if id(val) not in seen and val.dtype.kind in "fiub":
                    seen.add(id(val))
                    yield p, obj, key, val
            elif isinstance(val, _SCALARS) and not isinstance(obj, tuple):
                yield p, obj, key, val
            elif isinstance(val, dict | list | tuple) or _owned(val):
                stack.append((p, val))


def _plain_key(k: Any) -> bool:
    return isinstance(k, str | int)


def _value(leaf: Any) -> np.ndarray:
    if _is_function(leaf):
        return np.array(leaf.x.array, copy=True)
    if _is_constant(leaf):
        return np.array(leaf.value, copy=True)
    return np.array(leaf, copy=True)


def save_checkpoint(obj: Any, path: str | Path, meta: dict[str, Any] | None = None) -> int:
    """Write the state of ``obj`` to ``path`` (.npz) and ``meta`` to ``path``.json.

    Returns the number of stored entries.
    """
    path = _rank_path(Path(path), obj)
    arrays: dict[str, np.ndarray] = {}
    kinds: dict[str, str] = {}
    for p, _parent, _key, leaf in _walk(obj):
        arrays[p] = _value(leaf)
        if arrays[p].dtype == object:
            raise TypeError(f"{p}: not a numerical entry ({type(leaf).__name__})")
        kinds[p] = (
            "function"
            if _is_function(leaf)
            else "constant"
            if _is_constant(leaf)
            else "array"
            if isinstance(leaf, np.ndarray)
            else type(leaf).__name__
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    meta = dict(meta or {})
    fp = _fingerprint(obj)
    if fp is not None:
        meta["geometry_sha1"] = fp
    payload: dict[str, Any] = {f"a{i}": a for i, a in enumerate(arrays.values())}
    np.savez_compressed(path.with_suffix(".npz"), **payload)
    index = {"paths": list(arrays), "kinds": kinds, "meta": meta}
    path.with_suffix(".json").write_text(json.dumps(index, indent=1, default=str) + "\n")
    return len(arrays)


def load_checkpoint(obj: Any, path: str | Path) -> dict[str, Any]:
    """Restore the state written by :func:`save_checkpoint` into a freshly built ``obj``.

    Returns the stored metadata. Raises ``ValueError`` on any path or shape mismatch.
    """
    path = _rank_path(Path(path), obj)
    index = json.loads(path.with_suffix(".json").read_text())
    fp_saved, fp = index["meta"].get("geometry_sha1"), _fingerprint(obj)
    if fp_saved is not None and fp is not None and fp_saved != fp:
        raise ValueError(f"{path}: written for a different mesh partition (geometry fingerprint)")
    with np.load(path.with_suffix(".npz")) as data:
        saved = {p: data[f"a{i}"] for i, p in enumerate(index["paths"])}
    leaves = {p: (parent, key, leaf) for p, parent, key, leaf in _walk(obj)}
    # entries a fresh build has not created yet (caches and scratch fields made by the first
    # step, e.g. the bridge's last results) are rebuilt by the next step: they are skipped and
    # counted. An entry of the fresh object that the checkpoint lacks is a mismatch.
    lazy = sorted(set(saved) - set(leaves))
    extra = sorted(set(leaves) - set(saved))
    if extra:
        raise ValueError(
            f"checkpoint does not match the object: not in the checkpoint {extra[:10]}"
        )
    for p in lazy:
        del saved[p]
    for p, val in saved.items():
        parent, key, leaf = leaves[p]
        if _is_function(leaf):
            if leaf.x.array.shape != val.shape:
                raise ValueError(f"{p}: shape {leaf.x.array.shape} vs saved {val.shape}")
            leaf.x.array[:] = val
            leaf.x.scatter_forward()
        elif _is_constant(leaf):
            leaf.value = val
        elif isinstance(leaf, np.ndarray):
            if leaf.shape != val.shape:
                raise ValueError(f"{p}: shape {leaf.shape} vs saved {val.shape}")
            if np.array_equal(leaf, val, equal_nan=leaf.dtype.kind == "f"):
                continue  # unchanged (constants of the build, read-only views included)
            writeable = leaf.flags.writeable
            if not writeable:
                try:
                    leaf.flags.writeable = True
                except ValueError as exc:
                    raise ValueError(f"{p}: read-only array differs from the checkpoint") from exc
            leaf[...] = val
            leaf.flags.writeable = writeable
        else:
            new = type(leaf)(val.item())
            if new == leaf:
                continue  # unchanged (settings of the build, frozen dataclasses included)
            if isinstance(parent, dict | list):
                parent[key] = new
            else:
                setattr(parent, key, new)
    meta = dict(index["meta"])
    meta["skipped_lazy_entries"] = len(lazy)
    return meta


def _mesh(obj: Any) -> Any:
    msh = getattr(obj, "msh", None)
    if msh is None:
        msh = getattr(getattr(obj, "prob", None), "msh", None)
    return msh


def _rank_path(path: Path, obj: Any) -> Path:
    """``path`` on one rank; ``<path>.r<rank>of<size>`` (suffix kept) on several."""
    msh = _mesh(obj)
    comm = getattr(msh, "comm", None)
    if comm is None or comm.size == 1:
        return path
    stem = path.with_suffix("")
    return stem.with_name(f"{stem.name}.r{comm.rank}of{comm.size}.npz")


def _fingerprint(obj: Any) -> str | None:
    """SHA-1 of the local mesh geometry (:func:`geosimux.io.checkpoint.mesh_fingerprint`)."""
    return mesh_fingerprint(obj)
