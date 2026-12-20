"""Run control of the long 3D cases: slots, marker, progress, skip."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest


class _Comm:
    """Single-rank stand-in for an MPI communicator."""

    rank, size = 0, 1

    def bcast(self, obj: object, root: int = 0) -> object:
        return obj

    def Barrier(self) -> None:
        return None


def test_slots_alternate_and_marker_moves_last(tmp_path: Path) -> None:
    from geosimux.io.run_control import RunControl

    rc = RunControl(_Comm(), tmp_path, "X", every_s=0.0)
    assert rc.latest() is None
    assert not rc.due()  # every_s = 0 disables checkpoints
    written: list[str] = []

    def save(base: Path) -> None:
        # the marker must still point to the previous slot while a slot is written
        if rc.marker.exists():
            prev = json.loads(rc.marker.read_text(encoding="utf-8"))["slot"]
            assert prev != base.name[-1]
        base.with_suffix(".npz").write_text("x", encoding="utf-8")
        written.append(base.name)

    assert rc.commit(save, {"t": 1.0}) == "a"
    assert rc.commit(save, {"t": 2.0}) == "b"
    assert rc.commit(save, {"t": 3.0}) == "a"
    assert written == ["X_a", "X_b", "X_a"]
    info = RunControl(_Comm(), tmp_path, "X").latest()
    assert info is not None and info["slot"] == "a" and info["t"] == 3.0


def test_marker_from_other_rank_count_is_refused(tmp_path: Path) -> None:
    from geosimux.io.run_control import RunControl

    rc = RunControl(_Comm(), tmp_path, "Y")
    rc.marker.write_text(json.dumps({"slot": "a", "ranks": 8}), encoding="utf-8")
    with pytest.raises(ValueError, match="ranks"):
        rc.latest()


def test_progress_appends_and_completed_skips(tmp_path: Path) -> None:
    from geosimux.io.run_control import RunControl, completed

    rc = RunControl(_Comm(), tmp_path, "Z")
    rc.progress("# header")
    rc.progress("1 2 3")
    assert rc.progress_file.read_text(encoding="utf-8").splitlines() == ["# header", "1 2 3"]
    assert not completed(tmp_path, "Z")
    (tmp_path / "Z.json").write_text(json.dumps({"status": "running"}), encoding="utf-8")
    assert not completed(tmp_path, "Z")
    (tmp_path / "Z.json").write_text(json.dumps({"status": "completed"}), encoding="utf-8")
    assert completed(tmp_path, "Z")


def test_rank_path_naming() -> None:
    from geosimux.coupling.checkpoint import _rank_path

    serial = SimpleNamespace(msh=SimpleNamespace(comm=SimpleNamespace(rank=0, size=1)))
    comm8 = SimpleNamespace(rank=3, size=8)
    par = SimpleNamespace(prob=SimpleNamespace(msh=SimpleNamespace(comm=comm8)))
    base = Path("/c/C3D-md-30_a")
    assert _rank_path(base, serial) == base
    p = _rank_path(base, par)
    assert p.name == "C3D-md-30_a.r3of8.npz"
    assert p.with_suffix(".json").name == "C3D-md-30_a.r3of8.json"
