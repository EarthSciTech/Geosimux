"""Stage I: the application case builds and takes a step."""

from __future__ import annotations

import pytest

pytestmark = pytest.mark.fenicsx

dolfinx = pytest.importorskip("dolfinx")


def test_co2_faulted_caprock_first_step() -> None:
    from geosimux.applications.co2_faulted_caprock import _diagnostics, build

    fv, ref = build("I-ref")
    p0 = fv.fault_values()["p_l"].copy()
    r = fv.step(1e3)
    assert r.converged, r.reason
    d = _diagnostics(fv, p0, ref)
    assert d["dp_max_res"] > 0.0 and d["slip_max"] == 0.0


def test_checkpoint_restart_reproduces_continuous_run(tmp_path) -> None:  # type: ignore[no-untyped-def]
    """a restart continues the same step sequence to round-off."""
    import numpy as np

    from geosimux.applications.co2_faulted_caprock import build
    from geosimux.coupling.checkpoint import load_checkpoint, save_checkpoint

    def fields(fv):  # type: ignore[no-untyped-def]
        return np.concatenate([fv.p.x.array, fv.s.x.array, fv.x.x.array, fv.u.x.array])

    fv, _ = build("I-ref")
    count = [0]

    def cb(f, _r):  # type: ignore[no-untyped-def]
        count[0] += 1
        if count[0] == 2:
            save_checkpoint(f, tmp_path / "ck.npz", {"h_next": f.h_next})

    fv.run(1e4, 1e3, callback=cb, growth=1.3, dt_max=864000.0)
    a = fields(fv)
    fv2, _ = build("I-ref")
    meta = load_checkpoint(fv2, tmp_path / "ck.npz")
    fv2.run(1e4, 1e3, growth=1.3, dt_max=864000.0, h0=meta["h_next"])
    b = fields(fv2)
    big = np.abs(a) > 1e-12
    assert np.max(np.abs(a - b)[big] / np.abs(a[big])) < 1e-9


def test_collapse_checkpoint_is_written(tmp_path) -> None:  # type: ignore[no-untyped-def]
    import json

    import pytest

    from geosimux.applications import co2_faulted_caprock as ap

    ap.VARIANTS["I-ref-collapse-test"] = dict(ap.VARIANTS["I-ref"], newton={"max_iterations": 2})
    try:
        with pytest.raises(RuntimeError, match="collapsed"):
            ap.run("I-ref-collapse-test", tmp_path, checkpoint_below=1e9)
    finally:
        del ap.VARIANTS["I-ref-collapse-test"]
    meta = json.loads((tmp_path / "I-ref-collapse-test_collapse.json").read_text())["meta"]
    assert meta["variant"] == "I-ref-collapse-test" and meta["t"] == 0.0
    assert (tmp_path / "I-ref-collapse-test_partial.json").exists()
