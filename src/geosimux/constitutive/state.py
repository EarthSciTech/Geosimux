"""Integration-point history storage with an explicit commit/rollback protocol (spec 01 §G.4).

The store keeps two buffers for every variable:

``committed``
    The state at the last accepted time ``t_n``. Exposed to models only as **read-only**
    views; any attempted write raises ``ValueError`` from NumPy.
``trial``
    Written by every global Newton iteration. Becomes committed only through
    :meth:`StateStore.commit`.

Protocol
--------
1. Before a step: nothing to do — ``trial`` is ignored until written.
2. Each iteration: ``model.update(inputs, store.committed_view())`` → ``store.write_trial(...)``.
3. Step accepted: ``store.commit()`` (one copy per variable).
4. Step rejected / Newton diverged / local solve failed: ``store.rollback()``.

``commit()`` without a preceding ``write_trial()`` is an error: it would silently re-commit
stale state. The SHA-256 :meth:`checksum` supports the bit-identical restoration test B-15.

In the FEM layer the store is the single source of truth; DOLFINx quadrature-space functions
mirror it and are refreshed from it before each assembly (docs/02 §3).
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping
from pathlib import Path
from types import MappingProxyType
from typing import Any

import numpy as np

from geosimux.constitutive.base import StateSpec
from geosimux.core.errors import StateProtocolError
from geosimux.core.tensors import FloatArray


class StateStore:
    """Committed and trial integration-point state for one constitutive model."""

    def __init__(self, spec: StateSpec, n_points: int) -> None:
        if n_points < 0:
            raise ValueError("n_points must be non-negative")
        self.spec = spec
        self.n_points = n_points
        self._committed: dict[str, FloatArray] = {}
        self._trial: dict[str, FloatArray] = {}
        for var in spec.variables:
            committed = np.full((n_points, *var.shape), var.initial, dtype=float)
            committed.flags.writeable = False
            self._committed[var.name] = committed
            self._trial[var.name] = committed.copy()
        self._trial_written = False
        self.n_commits = 0
        self.n_rollbacks = 0

    # ------------------------------------------------------------------ read access
    def committed_view(self) -> Mapping[str, FloatArray]:
        """Read-only mapping of read-only committed arrays (what models receive)."""
        return MappingProxyType(self._committed)

    def trial_view(self) -> Mapping[str, FloatArray]:
        """Read-only mapping of the current trial arrays (for assembly between iterations)."""
        views = {}
        for name, arr in self._trial.items():
            view = arr.view()
            view.flags.writeable = False
            views[name] = view
        return MappingProxyType(views)

    @property
    def has_trial(self) -> bool:
        return self._trial_written

    # ------------------------------------------------------------------ protocol
    def write_trial(self, state: Mapping[str, FloatArray]) -> None:
        """Copy a model's trial state into the trial buffers after validating it."""
        missing = set(self.spec.names) - set(state)
        extra = set(state) - set(self.spec.names)
        if missing or extra:
            raise StateProtocolError(f"trial state mismatch: missing={missing}, extra={extra}")
        for var in self.spec.variables:
            value = np.asarray(state[var.name], dtype=float)
            expected = (self.n_points, *var.shape)
            if value.shape != expected:
                raise StateProtocolError(
                    f"trial '{var.name}' has shape {value.shape}, expected {expected}"
                )
            if not np.all(np.isfinite(value)):
                raise StateProtocolError(f"trial '{var.name}' contains non-finite values")
            self._trial[var.name][...] = value
        self._trial_written = True

    def commit(self) -> None:
        """Accept the trial state as the new committed state."""
        if not self._trial_written:
            raise StateProtocolError("commit() called without write_trial() since last commit")
        for name, trial in self._trial.items():
            committed = self._committed[name]
            committed.flags.writeable = True
            committed[...] = trial
            committed.flags.writeable = False
        self._trial_written = False
        self.n_commits += 1

    def rollback(self) -> None:
        """Discard the trial state; committed state is untouched by construction."""
        for name, committed in self._committed.items():
            self._trial[name][...] = committed
        self._trial_written = False
        self.n_rollbacks += 1

    # ------------------------------------------------------------------ initialisation
    def set_committed(self, name: str, values: FloatArray) -> None:
        """Set an initial committed value (spec 01 §I.4); only allowed before the first commit."""
        if self.n_commits > 0:
            raise StateProtocolError("set_committed() is only allowed before the first commit")
        var = self.spec[name]
        arr = np.broadcast_to(np.asarray(values, dtype=float), (self.n_points, *var.shape))
        committed = self._committed[name]
        committed.flags.writeable = True
        committed[...] = arr
        committed.flags.writeable = False
        self._trial[name][...] = arr

    # ------------------------------------------------------------------ integrity and I/O
    def checksum(self) -> str:
        """SHA-256 over all committed arrays in declaration order (test B-15)."""
        digest = hashlib.sha256()
        for var in self.spec.variables:
            digest.update(var.name.encode())
            digest.update(np.ascontiguousarray(self._committed[var.name]).tobytes())
        return digest.hexdigest()

    def save(self, path: str | Path) -> None:
        """Write committed state to a compressed ``.npz`` file (one file per MPI rank)."""
        arrays: dict[str, Any] = {k: np.asarray(v) for k, v in self._committed.items()}
        np.savez_compressed(path, **arrays)

    def load(self, path: str | Path) -> None:
        """Restore committed state from :meth:`save` output (restart)."""
        with np.load(path) as data:
            for var in self.spec.variables:
                value = data[var.name]
                committed = self._committed[var.name]
                committed.flags.writeable = True
                committed[...] = value
                committed.flags.writeable = False
                self._trial[var.name][...] = value
        self._trial_written = False
