"""Two-point flux approximation (TPFA) transmissibilities and mesh skewness.

Shared by :class:`~geosimux.coupling.flow_models.compositional_fv.TwoPhaseFV` and the TPFA
consistency study (MP-B6), so that the study measures the same expressions.

The TPFA is consistent only on K-orthogonal meshes (facet normals principal directions of K and
the cell-centre connections parallel to the normals); outside that domain the transmissibilities
below are still defined (k_n = n·K n), and MP-B6 measures the resulting error.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np


def normal_permeability(n: Any, k: Any, diagonal: bool) -> Any:
    """k_n = n·K n for a diagonal K given as a vector (Σ n_i² k_i) or a full tensor."""
    import ufl

    if diagonal:
        return sum(n[i] ** 2 * k[i] for i in range(len(n)))
    return ufl.dot(n, ufl.dot(k, n))


def two_point_transmissibilities(
    msh: Any, xc: Any, k: Any, diagonal: bool = True
) -> tuple[Any, Any]:
    """Interior and boundary transmissibilities per unit facet area [m].

    T_f = 1/(d₊/k_n,₊ + d₋/k_n,₋) on interior facets, T_b = k_n/d on boundary facets, with
    d = |(x − x_K)·n| the centre-to-facet distance (evaluated at the facet quadrature points)
    and k_n = n·K n. ``xc`` is the DG0 vector field of cell centres, ``k`` a DG0 field: the
    diagonal entries (``diagonal=True``) or the full tensor.
    """
    import ufl

    n = ufl.FacetNormal(msh)
    x = ufl.SpatialCoordinate(msh)

    # n("+") on both sides: k_n and d are even in n, and this keeps the expressions identical
    # to those used before the function was shared
    def kn(side: str | None) -> Any:
        nn = n("+") if side else n
        kk = k(side) if side else k
        return normal_permeability(nn, kk, diagonal)

    def dist(side: str | None) -> Any:
        nn = n("+") if side else n
        xx = xc(side) if side else xc
        return abs(ufl.dot(x - xx, nn))

    t_f = 1.0 / (dist("+") / kn("+") + dist("-") / kn("-"))
    t_b = kn(None) / dist(None)
    return t_f, t_b


def max_skewness_deg(msh: Any, xc: np.ndarray) -> float:
    """Largest angle [°] between an interior facet's normal and the line joining the centres
    of its two cells (0 on K-orthogonal meshes with aligned centres); local to this rank.

    ``xc``: cell centres (local cells incl. ghosts, shape (n_cells, gdim)). Facet normals from
    the facet vertices (2D: the edge; 3D: cross product of the two diagonals of a
    quadrilateral facet or of two edges of a triangle).
    """
    from dolfinx import mesh

    tdim = msh.topology.dim
    gdim = msh.geometry.dim
    fdim = tdim - 1
    msh.topology.create_connectivity(fdim, tdim)
    f2c = msh.topology.connectivity(fdim, tdim)
    n_f = msh.topology.index_map(fdim).size_local
    facets = np.array([f for f in range(n_f) if len(f2c.links(f)) == 2], dtype=np.int32)
    if facets.size == 0:
        return 0.0
    geo = msh.geometry.x[:, :gdim]
    fv = mesh.entities_to_geometry(msh, fdim, facets, False)
    worst = 0.0
    for f, verts in zip(facets, fv, strict=True):
        pts = geo[verts]
        if gdim == 2:
            t = pts[1] - pts[0]
            nrm = np.array([t[1], -t[0]])
        elif len(pts) == 4:  # quadrilateral facet; DOLFINx vertex order 0-1-3-2
            nrm = np.cross(pts[3] - pts[0], pts[2] - pts[1])
        else:
            nrm = np.cross(pts[1] - pts[0], pts[2] - pts[0])
        c0, c1 = f2c.links(f)
        d = xc[c1] - xc[c0]
        denom = float(np.linalg.norm(nrm)) * float(np.linalg.norm(d))
        cosang = min(1.0, abs(float(np.dot(nrm, d))) / denom)
        worst = max(worst, math.degrees(math.acos(cosang)))
    return worst
