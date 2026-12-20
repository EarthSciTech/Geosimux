"""Long-run control for MPI-parallel case scripts: progress lines, wall-time checkpoints in two
alternating slots, and partial records.

- **Progress:** rank 0 appends one line per accepted step to ``<out>/<case>_progress.txt``, so
  a run can be followed while it goes on; a resumed run appends to the same file.
- **Checkpoints:** written into slot ``a`` or ``b`` under ``<out>/checkpoints``, alternately.
  After every rank has written its files, rank 0 replaces the marker
  ``<case>_latest.json`` (write to a temporary file, then an atomic rename). A run killed
  while writing leaves the previous slot and its marker intact.
- **Decisions agreed by all ranks:** whether a checkpoint is due is decided on rank 0 and
  broadcast, so every rank takes the same branch (collective writes and barriers).
"""

from __future__ import annotations

import json
import os
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any


class RunControl:
    """Progress file and slotted checkpoints of one case."""

    def __init__(self, comm: Any, out_dir: Path, case: str, every_s: float = 3600.0) -> None:
        self.comm = comm
        self.out = Path(out_dir)
        self.case = case
        self.every_s = float(every_s)
        self.ck_dir = self.out / "checkpoints"
        self.marker = self.ck_dir / f"{case}_latest.json"
        self.progress_file = self.out / f"{case}_progress.txt"
        self._last = time.time()
        self._slot: str | None = None
        if comm.rank == 0:
            self.out.mkdir(parents=True, exist_ok=True)
            self.ck_dir.mkdir(parents=True, exist_ok=True)
        comm.Barrier()

    # ------------------------------------------------------------------ checkpoints
    def latest(self) -> dict[str, Any] | None:
        """The committed marker (slot, metadata) or ``None``; the same on every rank."""
        info = None
        if self.comm.rank == 0 and self.marker.exists():
            info = json.loads(self.marker.read_text(encoding="utf-8"))
        info = self.comm.bcast(info, root=0)
        if info is not None:
            if int(info.get("ranks", 1)) != self.comm.size:
                raise ValueError(
                    f"{self.marker}: written on {info.get('ranks')} ranks, now {self.comm.size}"
                )
            self._slot = str(info["slot"])
        return info

    def slot_path(self, slot: str) -> Path:
        """Base path of a slot (files of the checkpoint writer append their own suffixes)."""
        return self.ck_dir / f"{self.case}_{slot}"

    def due(self) -> bool:
        """True on every rank once ``every_s`` of wall time passed since the last checkpoint."""
        flag = self.every_s > 0 and time.time() - self._last >= self.every_s
        return bool(self.comm.bcast(flag, root=0))

    def commit(self, save: Callable[[Path], None], meta: dict[str, Any]) -> str:
        """Write the next slot with ``save`` (called on every rank), then move the marker."""
        slot = "b" if self._slot == "a" else "a"
        save(self.slot_path(slot))
        self.comm.Barrier()
        if self.comm.rank == 0:
            info = {"slot": slot, "ranks": self.comm.size, "written": time.time(), **meta}
            tmp = self.marker.with_suffix(".tmp")
            tmp.write_text(json.dumps(info, indent=1, default=float) + "\n", encoding="utf-8")
            os.replace(tmp, self.marker)
        self.comm.Barrier()
        self._slot = slot
        self._last = time.time()
        return slot

    # ------------------------------------------------------------------ progress
    def progress(self, line: str) -> None:
        if self.comm.rank == 0:
            with self.progress_file.open("a", encoding="utf-8") as fh:
                fh.write(line.rstrip("\n") + "\n")


def completed(out_dir: Path, case: str) -> bool:
    """True if ``<out>/<case>.json`` exists with status ``completed`` (or a closure stop)."""
    p = Path(out_dir) / f"{case}.json"
    if not p.exists():
        return False
    try:
        st = json.loads(p.read_text(encoding="utf-8")).get("status")
    except (OSError, ValueError):
        return False
    return st in ("completed", "closure_stop")


__all__ = ["RunControl", "completed"]
