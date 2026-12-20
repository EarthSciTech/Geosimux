"""CSV export with units in every column header (docs/02 §6).

Two shapes are supported:

* column tables — ``{name: (unit, array)}``, written as ``name[unit]`` headers (time series);
* row tables — a list of dicts with identical keys (per-cycle or per-run metrics). Units are
  carried in the key names by convention (``_s``, ``_Pa``, ``_1_s``, ``_J_m3``; no suffix
  means dimensionless).

Values are written with 17 significant digits, so a CSV round trip is lossless for float64.
"""

from __future__ import annotations

import csv
import json
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from geosimux.core.tensors import FloatArray

_FMT = "%.17g"


def write_columns(path: str | Path, columns: Mapping[str, tuple[str, FloatArray]]) -> Path:
    """Write equal-length columns; header entries are ``name[unit]``."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays = [np.asarray(v, dtype=float).reshape(-1) for _, v in columns.values()]
    lengths = {a.size for a in arrays}
    if len(lengths) != 1:
        raise ValueError(f"columns have different lengths: {sorted(lengths)}")
    header = ",".join(f"{name}[{unit}]" for name, (unit, _) in columns.items())
    np.savetxt(path, np.column_stack(arrays), delimiter=",", header=header, comments="", fmt=_FMT)
    return path


def write_rows(path: str | Path, rows: Sequence[Mapping[str, Any]]) -> Path:
    """Write a list of flat dicts; the union of keys, in first-seen order, forms the header."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    keys: list[str] = []
    for row in rows:
        keys += [k for k in row if k not in keys]
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=keys, restval="")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: _cell(v) for k, v in row.items()})
    return path


def read_columns(path: str | Path) -> dict[str, FloatArray]:
    """Read a :func:`write_columns` file back, keyed by ``name[unit]``."""
    data = np.genfromtxt(path, delimiter=",", names=None, skip_header=1)
    header = Path(path).read_text(encoding="utf-8").splitlines()[0].split(",")
    data = np.atleast_2d(data)
    return {h: data[:, i] for i, h in enumerate(header)}


def write_json(path: str | Path, payload: Mapping[str, Any]) -> Path:
    """JSON with NaN/inf written as ``null`` (strict JSON) and NumPy scalars converted."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_jsonable(payload), indent=2), encoding="utf-8")
    return path


def _cell(v: Any) -> Any:
    if isinstance(v, float | np.floating):
        return _FMT % float(v)
    return v


def _jsonable(obj: Any) -> Any:
    if isinstance(obj, Mapping):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, list | tuple):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return [_jsonable(v) for v in obj.tolist()]
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, float | np.floating):
        f = float(obj)
        return f if math.isfinite(f) else None
    return obj
