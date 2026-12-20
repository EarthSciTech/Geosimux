"""revolved 3D cavern meshes (conformity, tags, volumes) and the 3D wall weight."""

from __future__ import annotations

import math
from collections import Counter

import numpy as np
import pytest

pytestmark = pytest.mark.fenicsx

dolfinx = pytest.importorskip("dolfinx")


def test_split_prism_conforming_and_positive() -> None:
    from geosimux.geometry.cavern_mesh3d import _meridian, revolved_points_cells

    mp, tris = _meridian(30.0, 120.0, 600.0, 600.0, 600.0, 3, 4, 3, 2.0)
    theta = np.linspace(0.0, 0.5 * math.pi, 4)
    p3, cells = revolved_points_cells(mp, tris, theta)
    x = p3[cells]
    vol = np.einsum("ij,ij->i", np.cross(x[:, 1] - x[:, 0], x[:, 2] - x[:, 0]), x[:, 3] - x[:, 0])
    assert np.all(np.abs(vol) > 0.0)
    faces: Counter[tuple[int, ...]] = Counter()
    for c in cells:
        for k in range(4):
            faces[tuple(sorted(np.delete(c, k)))] += 1
    # conforming: every face belongs to one (boundary) or two (interior) tetrahedra
    assert set(faces.values()) <= {1, 2}
    # the quarter volume equals the sum of |tet volumes| (no overlaps, no holes)
    n_seg = 4 * (theta.size - 1)  # the outer cylinder is a polygon of n_seg sides
    quarter = 0.25 * n_seg / (2.0 * math.pi) * math.sin(2.0 * math.pi / n_seg)
    quarter *= math.pi * 600.0**2 * 1200.0
    cavity = 0.25 * (math.pi * 30.0**2 * 120.0 + 4.0 / 3.0 * math.pi * 30.0**3)
    assert np.sum(np.abs(vol)) / 6.0 == pytest.approx(quarter - cavity, rel=2e-2)


@pytest.mark.parametrize("half_x", [None, 90.0])
def test_capsule_quarter_tags_and_volumes(half_x: float | None) -> None:
    import ufl
    from dolfinx import fem, mesh
    from mpi4py import MPI

    from geosimux.geometry.cavern_mesh3d import capsule_quarter

    comm = MPI.COMM_WORLD
    cm = capsule_quarter(comm, 30.0, 120.0, 600.0, 600.0, 600.0, 4, 6, 4, 2.0, n_theta=8,
                         half_x=half_x)  # fmt: skip
    assert cm.info["symmetry"] == 4.0
    msh = cm.mesh
    msh.topology.create_connectivity(2, 3)
    ext = mesh.exterior_facet_indices(msh.topology)
    tagged = np.unique(np.concatenate([cm.facets[k] for k in cm.facets]))
    assert comm.allreduce(np.setdiff1d(ext, tagged).size) == 0
    for name in ("wall", "sym_x", "sym_y", "far_x", "far_y", "bottom", "top"):
        assert comm.allreduce(len(cm.facets[name])) > 0
    keys = sorted(cm.facets)
    idx = np.concatenate([cm.facets[k] for k in keys]).astype(np.int32)
    val = np.concatenate([np.full(len(cm.facets[k]), i + 1, np.int32) for i, k in enumerate(keys)])
    order = np.argsort(idx, kind="stable")
    tags = mesh.meshtags(msh, 2, idx[order], val[order])
    ds = ufl.Measure("ds", domain=msh, subdomain_data=tags)
    x = ufl.SpatialCoordinate(msh)
    n = ufl.FacetNormal(msh)
    wall = keys.index("wall") + 1

    def total(form: object) -> float:
        return float(comm.allreduce(fem.assemble_scalar(fem.form(form))))

    v_cav = total(-4.0 / 3.0 * ufl.dot(x, n) * ds(wall))  # m_s = 4
    assert v_cav == pytest.approx(cm.info["volume_exact"], rel=3e-2)
    v_mesh = total(1.0 * ufl.dx(domain=msh))
    # the divergence theorem over all boundaries (the faceted cavity is closed by the mirrors);
    # ∫dx sums |det J|, so a folded cell would make the two differ
    assert total(ufl.dot(x, n) * ufl.ds(domain=msh)) / 3.0 == pytest.approx(v_mesh, rel=1e-10)
    if half_x is not None:
        # row cell: the outer cylinder lands on the planes x = half_x and y = 600 m
        box = half_x * 600.0 * 1200.0
        assert v_mesh == pytest.approx(box - v_cav / 4.0, rel=1e-8)
        far = keys.index("far_x") + 1
        assert total((x[0] - half_x) ** 2 * ds(far)) == pytest.approx(0.0, abs=1e-8)
