"""Stage J: cavern mesh, wall volume and the coupled gas step."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

pytestmark = pytest.mark.fenicsx

dolfinx = pytest.importorskip("dolfinx")


def test_capsule_mesh_volume_converges() -> None:
    from mpi4py import MPI

    from geosimux.geometry.cavern_mesh import capsule_in_box

    errs = []
    for f in (1, 2):
        cm = capsule_in_box(MPI.COMM_WORLD, 30.0, 120.0, 600.0, 600.0, 600.0, 4 * f, 6 * f, 4)
        for name in ("wall", "axis", "bottom", "side", "top"):
            assert MPI.COMM_WORLD.allreduce(len(cm.facets[name])) > 0
        import ufl
        from dolfinx import fem, mesh

        tags = mesh.meshtags(
            cm.mesh,
            1,
            np.sort(cm.facets["wall"]).astype(np.int32),
            np.ones(len(cm.facets["wall"]), dtype=np.int32),
        )
        ds = ufl.Measure("ds", domain=cm.mesh, subdomain_data=tags)
        x = ufl.SpatialCoordinate(cm.mesh)
        n = ufl.FacetNormal(cm.mesh)
        v = fem.assemble_scalar(fem.form(-2 * math.pi / 3 * x[0] * ufl.dot(x, n) * ds(1)))
        v = MPI.COMM_WORLD.allreduce(v)
        errs.append(abs(v - cm.info["volume_exact"]) / cm.info["volume_exact"])
    assert errs[1] < 0.3 * errs[0] and errs[1] < 2e-2


def test_rigid_ideal_gas_injection_exact() -> None:
    from geosimux.coupling.cavern import RateSchedule, RateSegment
    from geosimux.verification.cavern_benchmarks import H2_LIKE, _fixed_steps, _rigid_cavern

    probe = _rigid_cavern(H2_LIKE, RateSchedule(), 350.0)
    m0 = probe.state.m  # type: ignore[union-attr]
    dm = 0.4 * m0
    cav = _rigid_cavern(H2_LIKE, RateSchedule([RateSegment(1.0, 1001.0, dm / 1000.0)]), 350.0)
    _fixed_steps(cav, [501.0, 1001.0], "test")
    cv, cp = H2_LIKE.cv, H2_LIKE.cp
    t_exact = (m0 * cv * 300.0 + dm * cp * 350.0) / ((m0 + dm) * cv)
    assert cav.state.t_c == pytest.approx(t_exact, rel=1e-10)  # type: ignore[union-attr]
    assert cav.history[-1]["interface_iterations"] <= 4


@pytest.mark.slow
def test_mp_j6_restart_equivalence(tmp_path: Path) -> None:
    """a checkpoint restored into a fresh build continues identically."""
    from geosimux.verification.cavern_benchmarks import mp_j6

    res = mp_j6(tmp_path)
    assert res["same_step_times"], res["steps_after_restart"]
    assert res["max_rel_difference"] <= 1e-12, res["differences"]
