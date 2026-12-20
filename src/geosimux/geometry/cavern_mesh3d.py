"""3D cavern meshes by revolving the mapped meridian mesh.

The crossed-triangle meridian mesh of :func:`geosimux.geometry.cavern_mesh.capsule_in_box`
(same curves, same node distribution) is revolved over θ ∈ [0, π/2]. Each triangle × θ-segment
is a prism, split into three tetrahedra by the rule of Dompierre et al. (1999), "How to
subdivide pyramids, prisms and hexahedra into tetrahedra" (8th International Meshing
Roundtable): the vertex of least global number decides the split, so that neighbouring prisms
choose the same diagonal on their shared quadrilateral face, and the mesh is conforming.

Nodes on the axis (r = 0) exist once. Their prisms degenerate into pyramids or tetrahedra, and
the tetrahedra of zero volume (a repeated vertex) are dropped.

**Row domain.** With ``half_x`` the mesh is mapped onto the quarter of a row cell
[0, half_x] × [0, box_radius] in plan, and the meridian is built in two parts
(:func:`_row_meridian`): the capsule in a small inner box r ≤ r_i, |z| ≤ h_i (the mapped mesh
above), surrounded by a tensor (r, z) grid out to the full box. The θ grid is uniform. Each grid
direction θ_k gets a point B_k on the cell boundary, spaced uniformly along the boundary with
the corner as one of them. A node at (r ≥ r_i, θ_k) moves to the point at the fraction
s = (r − r_i)/(R − r_i) of the straight segment from r_i(cos θ_k, sin θ_k) to B_k (a transfinite
map). Only tensor-grid rectangles are mapped, and a rectangle stays a rectangle in each θ-plane,
so no cell folds; the cavity and the inner box are unchanged. The outer cylinder r = R lands on
the planes x = half_x and y = R, and every outer facet lies in one plane. (Two rejected
versions: a radial squeeze of the revolved single-block mesh, and the transfinite map on it,
both folded skewed cells that straddle r_i — up to 26 tetrahedra on the test meshes.)

Boundary facets (by geometric predicates on the vertices):
- ``wall`` (the cavity);
- ``sym_x`` (x = 0) and ``sym_y`` (y = 0), the mirror planes through the axis;
- ``far_x`` (x = half_x, or the outer cylinder sector nearest x for the isolated domain) and
  ``far_y``;
- ``bottom`` and ``top``.

For the isolated domain the outer cylinder is split into ``far_x`` and ``far_y`` at θ = π/4.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from geosimux.geometry.cavern_mesh import CavernMesh, capsule_curves

_DOMPIERRE = (
    (0, 1, 2, 3, 4, 5),
    (1, 2, 0, 4, 5, 3),
    (2, 0, 1, 5, 3, 4),
    (3, 5, 4, 0, 2, 1),
    (4, 3, 5, 1, 0, 2),
    (5, 4, 3, 2, 1, 0),
)


def split_prism(v: tuple[int, ...]) -> list[tuple[int, int, int, int]]:
    """Three tetrahedra of the prism (v0 v1 v2 | v3 v4 v5), v_{i+3} above v_i (Dompierre)."""
    k = int(np.argmin(v))
    w = [v[i] for i in _DOMPIERRE[k]]
    if min(w[1], w[5]) < min(w[2], w[4]):
        return [(w[0], w[1], w[2], w[5]), (w[0], w[1], w[5], w[4]), (w[0], w[4], w[5], w[3])]
    return [(w[0], w[1], w[2], w[4]), (w[0], w[4], w[2], w[5]), (w[0], w[4], w[5], w[3])]


def _meridian(
    radius: float,
    cylinder_height: float,
    box_radius: float,
    below: float,
    above: float,
    n_cap: int,
    n_cylinder: int,
    n_xi: int,
    kappa: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Nodes (r, z) and crossed triangles of the meridian mesh (as ``capsule_in_box``)."""
    inner, outer, _, _ = capsule_curves(
        radius, cylinder_height, box_radius, below, above, n_cap, n_cylinder
    )
    n_s = 2 * n_cap + n_cylinder
    s = np.linspace(0.0, 1.0, n_s + 1)
    xi = np.linspace(0.0, 1.0, n_xi + 1)
    ss, xx = np.meshgrid(s, xi, indexing="ij")
    sc, xc = np.meshgrid(0.5 * (s[1:] + s[:-1]), 0.5 * (xi[1:] + xi[:-1]), indexing="ij")
    s_all = np.concatenate([ss.ravel(), sc.ravel()])
    x_all = np.concatenate([xx.ravel(), xc.ravel()])
    g = x_all**kappa
    pin, pout = inner(s_all), outer(s_all)
    pts = (1.0 - g)[:, None] * pin + g[:, None] * pout
    pts[np.abs(pts[:, 0]) < 1e-9 * max(1.0, float(np.max(np.abs(pts[:, 1])))), 0] = 0.0
    n_grid = (n_s + 1) * (n_xi + 1)

    def gid(i: int, j: int) -> int:
        return i * (n_xi + 1) + j

    tris = []
    for i in range(n_s):
        for j in range(n_xi):
            c = n_grid + i * n_xi + j
            a, b, d, e = gid(i, j), gid(i + 1, j), gid(i + 1, j + 1), gid(i, j + 1)
            tris += [(a, b, c), (b, d, c), (d, e, c), (e, a, c)]
    return pts, np.asarray(tris, dtype=np.int64)


def _graded(a: float, b: float, n: int, h0: float) -> np.ndarray:
    """n + 1 points from a to b, geometric, first spacing about ``h0`` (uniform if n·h0 ≥ b − a)."""
    length = b - a
    if n * h0 >= length:
        return np.linspace(a, b, n + 1)
    lo, hi = 1.0, 10.0
    while hi**n * h0 < length:  # bracket the growth factor q of h0 (q^n − 1)/(q − 1) = length
        hi *= 2.0
    for _ in range(200):
        q = 0.5 * (lo + hi)
        if h0 * (q**n - 1.0) / (q - 1.0) > length:
            hi = q
        else:
            lo = q
    w = h0 * q ** np.arange(n)
    return a + np.concatenate([[0.0], np.cumsum(w)]) * length / w.sum()


def _row_meridian(
    radius: float,
    cylinder_height: float,
    box_radius: float,
    below: float,
    above: float,
    n_cap: int,
    n_cylinder: int,
    n_xi: int,
    r_inner: float,
    h_inner: float,
    n_out: int,
    n_vert: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Meridian of the row cell: capsule in the inner box r ≤ r_inner, |z| ≤ h_inner (crossed
    triangles, ``n_xi`` layers, linear ξ), then a tensor grid out to (box_radius, −below, above)
    with ``n_out`` graded radial and ``n_vert`` graded vertical cells beyond the inner box."""
    mp, tris = _meridian(radius, cylinder_height, r_inner, h_inner, h_inner, n_cap, n_cylinder,
                         n_xi, 1.0)  # fmt: skip
    r_in = np.linspace(0.0, r_inner, n_cap + 1)
    h_side = 2.0 * h_inner / n_cylinder
    r_out = _graded(r_inner, box_radius, n_out, h_side)
    rg = np.concatenate([r_in, r_out[1:]])
    z_up = _graded(h_inner, above, n_vert, h_side)
    z_dn = -_graded(h_inner, below, n_vert, h_side)[::-1]
    zg = np.concatenate([z_dn, np.linspace(-h_inner, h_inner, n_cylinder + 1)[1:-1], z_up])
    scale = max(box_radius, below, above)
    key = {}
    pts = [p for p in mp]
    for j, p in enumerate(mp):
        key[(round(p[0] / scale * 1e9), round(p[1] / scale * 1e9))] = j
    gid = -np.ones((rg.size, zg.size), dtype=np.int64)
    for a, r in enumerate(rg):
        for b, z in enumerate(zg):
            inside = r < r_inner * (1 - 1e-12) and abs(z) < h_inner * (1 - 1e-12)
            if inside:
                continue
            k = (round(r / scale * 1e9), round(z / scale * 1e9))
            if k not in key:
                key[k] = len(pts)
                pts.append(np.array([r, z]))
            gid[a, b] = key[k]
    new = []
    for a in range(rg.size - 1):
        for b in range(zg.size - 1):
            c = (gid[a, b], gid[a + 1, b], gid[a + 1, b + 1], gid[a, b + 1])
            rc, zc = 0.5 * (rg[a] + rg[a + 1]), 0.5 * (zg[b] + zg[b + 1])
            if rc < r_inner and abs(zc) < h_inner:
                continue  # the inner box (meshed by the mapped capsule mesh)
            if min(c) < 0:
                raise RuntimeError("tensor grid does not match the inner box nodes")
            new += [(c[0], c[1], c[2]), (c[0], c[2], c[3])]
    allp = np.asarray(pts)
    allp[np.abs(allp[:, 0]) < 1e-9 * scale, 0] = 0.0
    return allp, np.vstack([tris, np.asarray(new, dtype=np.int64)])


def _theta_grid(n_theta: int, corner: float | None) -> np.ndarray:
    """θ nodes on [0, π/2]; with ``corner`` the nearest node is moved onto it."""
    th = np.linspace(0.0, 0.5 * math.pi, n_theta + 1)
    if corner is not None:
        k = int(np.argmin(np.abs(th[1:-1] - corner))) + 1
        th[k] = corner
    return th


def revolved_points_cells(
    meridian_pts: np.ndarray,
    tris: np.ndarray,
    theta: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Revolve (r, z) nodes and triangles over the θ grid; return 3D points and tetrahedra."""
    n2 = meridian_pts.shape[0]
    on_axis = meridian_pts[:, 0] == 0.0
    nth = theta.size
    ids = -np.ones((n2, nth), dtype=np.int64)
    pts: list[np.ndarray] = []
    nxt = 0
    for j in range(n2):
        r, z = meridian_pts[j]
        if on_axis[j]:
            ids[j, :] = nxt
            pts.append(np.array([0.0, 0.0, z]))
            nxt += 1
        else:
            ids[j, :] = nxt + np.arange(nth)
            pts.extend(np.column_stack([r * np.cos(theta), r * np.sin(theta), np.full(nth, z)]))
            nxt += nth
    p3 = np.vstack(pts)
    tets: list[tuple[int, int, int, int]] = []
    for a, b, c in tris:
        for k in range(nth - 1):
            prism = (ids[a, k], ids[b, k], ids[c, k], ids[a, k + 1], ids[b, k + 1], ids[c, k + 1])
            for t in split_prism(tuple(int(q) for q in prism)):
                if len(set(t)) == 4:
                    tets.append(t)
    cells = np.asarray(tets, dtype=np.int64)
    # drop tetrahedra of zero volume (a degenerate split at the axis)
    x = p3[cells]
    vol = np.einsum("ij,ij->i", np.cross(x[:, 1] - x[:, 0], x[:, 2] - x[:, 0]), x[:, 3] - x[:, 0])
    keep = np.abs(vol) > 1e-12 * float(np.max(np.abs(vol)))
    return p3, cells[keep]


def row_boundary_points(n_theta: int, box_radius: float, half_x: float) -> np.ndarray:
    """B_k, k = 0..n_theta: uniform along x = half_x (y 0→R), the corner, then along y = R
    (x half_x→0); the corner index is the nearest to the arc-length fraction, within 1..n−1."""
    side, top = float(box_radius), float(half_x)
    k_c = min(max(1, round(n_theta * side / (side + top))), n_theta - 1)
    pts = [(top, side * k / k_c) for k in range(k_c + 1)]
    pts += [(top * (n_theta - k) / (n_theta - k_c), side) for k in range(k_c + 1, n_theta + 1)]
    return np.asarray(pts)


def squeeze_to_row(
    p3: np.ndarray, theta: np.ndarray, box_radius: float, half_x: float, core_radius: float
) -> np.ndarray:
    """Map the annulus r_c < r ≤ R of the revolved mesh onto the row cell (module doc)."""
    out = p3.copy()
    r = np.hypot(p3[:, 0], p3[:, 1])
    far = r > core_radius
    th = np.arctan2(p3[far, 1], p3[far, 0])
    k = np.argmin(np.abs(th[:, None] - theta[None, :]), axis=1)
    if np.max(np.abs(theta[k] - th)) > 1e-9:
        raise ValueError("nodes beyond the core must lie on the θ grid")
    b = row_boundary_points(theta.size - 1, box_radius, half_x)[k]
    c = core_radius * np.column_stack([np.cos(theta[k]), np.sin(theta[k])])
    sfrac = (r[far] - core_radius) / (box_radius - core_radius)
    out[far, :2] = c + sfrac[:, None] * (b - c)
    return out


def capsule_quarter(
    comm: Any,
    radius: float,
    cylinder_height: float,
    box_radius: float,
    box_below: float,
    box_above: float,
    n_cap: int,
    n_cylinder: int,
    n_xi: int,
    kappa: float = 2.0,
    n_theta: int = 8,
    half_x: float | None = None,
    core_radius: float | None = None,
    inner_half_height: float | None = None,
) -> CavernMesh:
    """Quarter (x, y ≥ 0) of the revolved capsule-in-box mesh; a row cell with ``half_x``.

    Row cell: inner box r ≤ ``core_radius`` (default 2 × radius), |z| ≤ ``inner_half_height``
    (default cylinder_height/2 + 2 × radius) with n_xi/2 layers; n_xi·3/5 graded cells beyond
    it radially and vertically (first size = the inner-box side spacing).

    Points carry the cavity centre at z = 0 (the meridian z becomes the 3D z).
    """
    import basix.ufl
    import ufl
    from dolfinx import default_real_type
    from dolfinx import mesh as dmesh

    big_r = float(box_radius)
    if half_x is not None:
        if core_radius is None:
            core_radius = 2.0 * radius
        if not radius < core_radius < half_x:
            raise ValueError("need radius < core_radius < half_x")
        if inner_half_height is None:
            inner_half_height = 0.5 * cylinder_height + 2.0 * radius
    if comm.rank == 0:
        if half_x is None:
            mp, tris = _meridian(
                radius, cylinder_height, big_r, box_below, box_above, n_cap, n_cylinder, n_xi,
                kappa,
            )  # fmt: skip
        else:
            assert core_radius is not None and inner_half_height is not None
            mp, tris = _row_meridian(
                radius, cylinder_height, big_r, box_below, box_above, n_cap, n_cylinder,
                max(2, n_xi // 2), core_radius, inner_half_height, max(2, (3 * n_xi) // 5),
                max(2, (3 * n_xi) // 5),
            )  # fmt: skip
        theta = _theta_grid(n_theta, None)
        p3, cells = revolved_points_cells(mp, tris, theta)
        if half_x is not None:
            assert core_radius is not None
            p3 = squeeze_to_row(p3, theta, big_r, half_x, core_radius)
    else:
        p3, cells = np.zeros((0, 3)), np.zeros((0, 4), dtype=np.int64)
    element = ufl.Mesh(
        basix.ufl.element("Lagrange", "tetrahedron", 1, shape=(3,), dtype=default_real_type)
    )
    msh = dmesh.create_mesh(comm, cells, element, p3.astype(default_real_type))
    fdim = 2
    msh.topology.create_connectivity(fdim, 3)
    a, c = float(radius), 0.5 * float(cylinder_height)
    zb, zt = -float(box_below), float(box_above)
    xmax = big_r if half_x is None else float(half_x)
    tol = 1e-6 * big_r

    def on_capsule(x: np.ndarray) -> np.ndarray:
        rr = np.hypot(x[0], x[1])
        zc = np.clip(x[2], -c, c)
        d = np.hypot(rr, x[2] - zc)  # distance to the capsule axis segment
        return np.asarray(np.abs(d - a) < 1e-6 * a)

    def far_x(x: np.ndarray) -> np.ndarray:
        if half_x is not None:
            return np.asarray(np.abs(x[0] - xmax) < tol)
        rr = np.hypot(x[0], x[1])
        return np.asarray((np.abs(rr - big_r) < tol) & (x[0] >= x[1] - tol))

    def far_y(x: np.ndarray) -> np.ndarray:
        if half_x is not None:
            return np.asarray(np.abs(x[1] - big_r) < tol)
        rr = np.hypot(x[0], x[1])
        return np.asarray((np.abs(rr - big_r) < tol) & (x[1] >= x[0] - tol))

    preds = {
        "wall": on_capsule,
        "sym_x": lambda x: np.abs(x[0]) < tol,
        "sym_y": lambda x: np.abs(x[1]) < tol,
        "far_x": far_x,
        "far_y": far_y,
        "bottom": lambda x: np.abs(x[2] - zb) < tol,
        "top": lambda x: np.abs(x[2] - zt) < tol,
    }
    facets = {k: dmesh.locate_entities_boundary(msh, fdim, f) for k, f in preds.items()}
    info = {
        "radius": a,
        "cylinder_height": 2.0 * c,
        "volume_exact": math.pi * a * a * 2.0 * c + 4.0 / 3.0 * math.pi * a**3,
        "area_exact": 2.0 * math.pi * a * 2.0 * c + 4.0 * math.pi * a * a,
        "box_radius": big_r,
        "half_x": xmax,
        "z_bottom": zb,
        "z_top": zt,
        "symmetry": 4.0,
    }
    return CavernMesh(msh, facets, info)


__all__ = [
    "capsule_quarter",
    "revolved_points_cells",
    "row_boundary_points",
    "split_prism",
    "squeeze_to_row",
]
