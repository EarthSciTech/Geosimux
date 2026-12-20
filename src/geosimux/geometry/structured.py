"""Structured meshes built directly with DOLFINx (no Gmsh), for verification problems.

Structured meshes make refinement studies exact: each level halves h everywhere, so observed
convergence orders are not polluted by unstructured mesh-size variation. The geometry is
affine (simplices) or trilinear (hexahedra) per cell; curved boundaries are therefore
faceted, which limits the displacement error to O(h²) in B-05 and B-21.

3D meshes are assembled from **mapped hexahedral blocks**: a block is a map
[0, 1]³ → ℝ³ with a cell count per parameter direction. Coincident nodes of neighbouring
blocks are merged, so blocks must induce the same points on shared faces. Cells are either the
hexahedra or a split of every hexahedron into 24 tetrahedra (one per hexahedron-face edge,
joined to the face centre and the cell centre). The 24-split is conforming whatever the
relative orientation of neighbouring blocks, and every tetrahedron has the cell centre as an
interior vertex, which is the Taylor–Hood P2–P1 mesh condition (spec 01 §H.1). Face and cell
centres are mapped from the parametric centres, so they lie on curved boundaries.

Meshes are generated on rank 0 and distributed by DOLFINx's default partitioner.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np

Predicate = Callable[[np.ndarray], np.ndarray]
BlockMap = Callable[[np.ndarray], np.ndarray]
"""Map from parameters of shape (N, 3) in [0, 1]³ to physical points of shape (N, 3)."""
CellKind = Literal["hexahedron", "tetrahedron"]

MERGE_TOL = 1e-10
"""Relative tolerance (to the mesh extent) under which nodes of different blocks are merged."""

# basix/DOLFINx hexahedron vertex order: lexicographic, x fastest (v = i + 2j + 4k)
_HEX_CORNERS = np.array([[i, j, k] for k in (0, 1) for j in (0, 1) for i in (0, 1)], dtype=float)
# the six faces as cyclic corner loops, and their parametric centres
_HEX_FACES = ((0, 2, 6, 4), (1, 3, 7, 5), (0, 1, 5, 4), (2, 3, 7, 6), (0, 1, 3, 2), (4, 5, 7, 6))
_FACE_CENTRES = np.array(
    [
        [0.0, 0.5, 0.5],
        [1.0, 0.5, 0.5],
        [0.5, 0.0, 0.5],
        [0.5, 1.0, 0.5],
        [0.5, 0.5, 0.0],
        [0.5, 0.5, 1.0],
    ]
)
_MIRROR_X = np.array([1, 0, 3, 2, 5, 4, 7, 6])


def rectangle(
    comm: Any,
    width: float,
    height: float,
    nx: int,
    ny: int,
    *,
    x_grading: float = 1.0,
    y_grading: float = 1.0,
    crossed: bool = True,
) -> Any:
    """Triangulated rectangle [0, width] × [0, height] on an ``nx × ny`` grid.

    ``crossed=True`` splits each grid square into four triangles around a centre node, so no
    triangle has all its vertices on the boundary (the Taylor–Hood mesh condition of spec 01
    §H.1); ``False`` gives two triangles per square. ``x_grading > 1`` clusters nodes towards
    ``x = width`` (``y_grading`` towards ``y = height``) through ξ ↦ 1 − (1 − ξ)^g.
    """
    from dolfinx import mesh

    msh = mesh.create_rectangle(
        comm,
        [np.array([0.0, 0.0]), np.array([1.0, 1.0])],
        [nx, ny],
        cell_type=mesh.CellType.triangle,
        diagonal=mesh.DiagonalType.crossed if crossed else mesh.DiagonalType.right,
    )
    x = msh.geometry.x
    x[:, 0] = width * (1.0 - (1.0 - x[:, 0]) ** x_grading)
    x[:, 1] = height * (1.0 - (1.0 - x[:, 1]) ** y_grading)
    return msh


def quarter_annulus(comm: Any, r_inner: float, r_outer: float, n_r: int, n_theta: int) -> Any:
    """Quarter annulus r ∈ [r_inner, r_outer], θ ∈ [0, π/2], mapped from a structured grid."""
    from dolfinx import mesh

    msh = mesh.create_rectangle(
        comm,
        [np.array([r_inner, 0.0]), np.array([r_outer, 0.5 * math.pi])],
        [n_r, n_theta],
        cell_type=mesh.CellType.triangle,
    )
    x = msh.geometry.x
    r, theta = x[:, 0].copy(), x[:, 1].copy()
    x[:, 0] = r * np.cos(theta)
    x[:, 1] = r * np.sin(theta)
    return msh


def boundary_facets(msh: Any, predicate: Predicate) -> np.ndarray:
    """Exterior facets whose vertices all satisfy ``predicate(x)`` (x of shape (3, n))."""
    from dolfinx import mesh

    fdim = msh.topology.dim - 1
    msh.topology.create_connectivity(fdim, msh.topology.dim)
    return mesh.locate_entities_boundary(msh, fdim, predicate)


def facet_measure(msh: Any, facets: Mapping[int, np.ndarray]) -> Any:
    """``ds`` measure with integer tags for the given facet sets (the first tag wins on overlap)."""
    import ufl
    from dolfinx import mesh

    fdim = msh.topology.dim - 1
    if facets:
        indices = np.concatenate([np.asarray(f, dtype=np.int32) for f in facets.values()])
        values = np.concatenate([np.full(len(f), tag, dtype=np.int32) for tag, f in facets.items()])
    else:
        indices = np.zeros(0, dtype=np.int32)
        values = np.zeros(0, dtype=np.int32)
    indices, unique = np.unique(indices, return_index=True)
    tags = mesh.meshtags(msh, fdim, indices, values[unique])
    return ufl.Measure("ds", domain=msh, subdomain_data=tags)


# ----------------------------------------------------------------------------- 3D blocks
@dataclass(frozen=True)
class HexBlock:
    """A mapped structured block: ``mapping`` on [0, 1]³ with ``cells`` per direction."""

    mapping: BlockMap
    cells: tuple[int, int, int]


def graded(xi: np.ndarray, grading: float) -> np.ndarray:
    """ξ ↦ 1 − (1 − ξ)^g: ``grading > 1`` clusters points towards ξ = 1."""
    return 1.0 - (1.0 - xi) ** grading


def _merge_nodes(points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Merge coincident points; returns (unique points, map old index → unique index)."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    from scipy.spatial import cKDTree

    extent = float(np.max(np.ptp(points, axis=0))) or 1.0
    pairs = cKDTree(points).query_pairs(MERGE_TOL * extent, output_type="ndarray")
    n = len(points)
    graph = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(n, n))
    _, labels = connected_components(graph, directed=False)
    # representative = first point of each component, ordered by first appearance
    first = np.full(labels.max() + 1, n, dtype=np.int64)
    np.minimum.at(first, labels, np.arange(n))
    order = np.argsort(first)
    rank = np.empty_like(order)
    rank[order] = np.arange(len(order))
    return points[first[order]], rank[labels]


def _block_cells(block: HexBlock, cell: CellKind) -> tuple[np.ndarray, np.ndarray]:
    """Points and cells (local indices) of one block."""
    nx, ny, nz = block.cells
    ii, jj, kk = np.meshgrid(np.arange(nx), np.arange(ny), np.arange(nz), indexing="ij")
    origin = np.stack([ii.ravel() / nx, jj.ravel() / ny, kk.ravel() / nz], axis=1)
    size = np.array([1.0 / nx, 1.0 / ny, 1.0 / nz])
    n_hex = len(origin)
    corners = origin[:, None, :] + _HEX_CORNERS[None, :, :] * size  # (n_hex, 8, 3)
    if cell == "hexahedron":
        params = corners.reshape(-1, 3)
        x = block.mapping(np.clip(params, 0.0, 1.0))
        conn = np.arange(8 * n_hex, dtype=np.int64).reshape(n_hex, 8)
        # make every hexahedron right-handed (positive Jacobian at its centre)
        xc = x[conn]
        jac = np.stack([xc[:, 1] - xc[:, 0], xc[:, 2] - xc[:, 0], xc[:, 4] - xc[:, 0]], axis=1)
        flip = np.linalg.det(jac) < 0.0
        conn[flip] = conn[flip][:, _MIRROR_X]
        return x, conn
    faces = origin[:, None, :] + _FACE_CENTRES[None, :, :] * size  # (n_hex, 6, 3)
    centre = origin + 0.5 * size
    params = np.concatenate([corners, faces, centre[:, None, :]], axis=1).reshape(-1, 3)
    x = block.mapping(np.clip(params, 0.0, 1.0))
    base = 15 * np.arange(n_hex, dtype=np.int64)[:, None]
    local = []
    for f, loop in enumerate(_HEX_FACES):
        for e in range(4):
            local.append((loop[e], loop[(e + 1) % 4], 8 + f, 14))
    conn = (base[:, None, :] + np.asarray(local, dtype=np.int64)[None, :, :]).reshape(-1, 4)
    return x, conn


GhostMode = Literal["none", "shared_facet"]


def hex_block_mesh(
    comm: Any,
    blocks: Sequence[HexBlock],
    cell: CellKind = "hexahedron",
    ghost_mode: GhostMode = "none",
) -> Any:
    """DOLFINx mesh from mapped hexahedral blocks (hexahedra or the 24-tetrahedron split).

    The mesh is built on rank 0 and distributed by DOLFINx. Coincident nodes (relative
    tolerance :data:`MERGE_TOL`) are merged across and within blocks. ``ghost_mode=
    "shared_facet"`` is required for interior-facet integrals in parallel (internal
    interfaces).
    """
    import basix.ufl
    import ufl
    from dolfinx import default_real_type, mesh

    if cell not in ("hexahedron", "tetrahedron"):
        raise ValueError(f"unsupported cell '{cell}'")
    n_vertices = 8 if cell == "hexahedron" else 4
    if comm.rank == 0:
        xs, cs, offset = [], [], 0
        for block in blocks:
            x, c = _block_cells(block, cell)
            xs.append(x)
            cs.append(c + offset)
            offset += len(x)
        points, index = _merge_nodes(np.concatenate(xs))
        cells = index[np.concatenate(cs)].astype(np.int64)
    else:
        points = np.zeros((0, 3))
        cells = np.zeros((0, n_vertices), dtype=np.int64)
    element = ufl.Mesh(basix.ufl.element("Lagrange", cell, 1, shape=(3,), dtype=default_real_type))
    partitioner = None
    if ghost_mode == "shared_facet":
        from dolfinx import graph

        partitioner = mesh.create_cell_partitioner(
            graph.partitioner(), mesh.GhostMode.shared_facet, 2
        )
    return mesh.create_mesh(comm, cells, element, points.astype(default_real_type), partitioner)


def box(
    comm: Any,
    lengths: Sequence[float],
    cells: Sequence[int],
    *,
    cell: CellKind = "tetrahedron",
    grading: Sequence[float] = (1.0, 1.0, 1.0),
    ghost_mode: GhostMode = "none",
) -> Any:
    """Box [0, Lx] × [0, Ly] × [0, Lz]; ``grading[d] > 1`` clusters nodes towards x_d = L_d."""
    L = np.asarray(lengths, dtype=float)
    g = tuple(float(v) for v in grading)

    def mapping(p: np.ndarray) -> np.ndarray:
        return np.stack([L[d] * graded(p[:, d], g[d]) for d in range(3)], axis=1)

    n = (int(cells[0]), int(cells[1]), int(cells[2]))
    return hex_block_mesh(comm, [HexBlock(mapping, n)], cell, ghost_mode)


def axis_nodes(
    breaks: Sequence[float], cells: Sequence[int], grading: Sequence[float] | None = None
) -> np.ndarray:
    """1D grid coordinates through every breakpoint (faults, layer tops lie on grid planes).

    Segment i spans [breaks[i], breaks[i+1]] with ``cells[i]`` cells. ``grading[i]`` > 1
    clusters the segment's nodes towards its end, < -1 towards its start (geometric ratio of
    neighbouring cell sizes |g|^(1/(n−1))), 1 uniform.
    """
    b = np.asarray(breaks, dtype=float)
    if b.ndim != 1 or len(b) != len(cells) + 1 or np.any(np.diff(b) <= 0.0):
        raise ValueError("need increasing breaks with len(cells) + 1 entries")
    g = [1.0] * len(cells) if grading is None else [float(v) for v in grading]
    out = [b[:1]]
    for (a, c), n, gr in zip(itertools.pairwise(b), cells, g, strict=True):
        n = int(n)
        if n < 1:
            raise ValueError("every segment needs at least one cell")
        if abs(gr) <= 1.0 or n == 1:
            sizes = np.ones(n)
        else:
            q = abs(gr) ** (1.0 / (n - 1))
            sizes = q ** np.arange(n)
            sizes = sizes[::-1] if gr > 0 else sizes  # gr > 0: smallest cells at the end
        nodes = a + (c - a) * np.cumsum(sizes) / sizes.sum()
        nodes[-1] = c
        out.append(nodes)
    return np.concatenate(out)


def grid_box(
    comm: Any,
    xs: Sequence[float] | np.ndarray,
    ys: Sequence[float] | np.ndarray,
    zs: Sequence[float] | np.ndarray,
    *,
    mapping: Callable[[np.ndarray], np.ndarray] | None = None,
    cell: CellKind = "hexahedron",
    ghost_mode: GhostMode = "none",
) -> Any:
    """Tensor-product hexahedral grid on the node coordinates ``xs × ys × zs``, then mapped.

    ``mapping`` (points (N, 3) → (N, 3)) deforms the box; grid planes become the physical
    surfaces of faults, fractures and layers (dip by shear, curvature by a smooth offset). The map
    must be smooth and orientation-preserving; every hexahedron's Jacobian
    sign is checked by :func:`hex_jacobian_check`.
    """
    X, Y, Z = (np.asarray(v, dtype=float) for v in (xs, ys, zs))
    n = (len(X) - 1, len(Y) - 1, len(Z) - 1)

    def block_map(p: np.ndarray) -> np.ndarray:
        q = np.stack(
            [
                np.interp(p[:, 0] * n[0], np.arange(n[0] + 1), X),
                np.interp(p[:, 1] * n[1], np.arange(n[1] + 1), Y),
                np.interp(p[:, 2] * n[2], np.arange(n[2] + 1), Z),
            ],
            axis=1,
        )
        return q if mapping is None else np.asarray(mapping(q), dtype=float)

    return hex_block_mesh(comm, [HexBlock(block_map, n)], cell, ghost_mode)


def hex_jacobian_check(msh: Any) -> dict[str, float]:
    """Minimum and maximum of det(∂x/∂ξ) at the 8 vertices of every local hexahedron.

    A non-positive value means an inverted or degenerate cell (quality check).
    Also returns the largest ratio of a cell's longest to shortest edge.
    """
    from mpi4py import MPI

    if msh.topology.cell_name() != "hexahedron":
        raise ValueError("hexahedral meshes only")
    x = msh.geometry.x
    dofs = np.asarray(msh.geometry.dofmaps[0])
    n_local = msh.topology.index_map(3).size_local
    xc = x[dofs[:n_local]]  # (n, 8, 3), basix vertex order v = i + 2j + 4k
    jmin, jmax, aspect = np.inf, -np.inf, 1.0
    for v in range(8):
        i, j, k = v & 1, (v >> 1) & 1, (v >> 2) & 1
        a = xc[:, v ^ 1] - xc[:, v]
        b = xc[:, v ^ 2] - xc[:, v]
        c = xc[:, v ^ 4] - xc[:, v]
        sign = (1 if i == 0 else -1) * (1 if j == 0 else -1) * (1 if k == 0 else -1)
        det = sign * np.einsum("ni,ni->n", a, np.cross(b, c))
        if det.size:
            jmin, jmax = min(jmin, float(det.min())), max(jmax, float(det.max()))
    edges = [
        (0, 1),
        (2, 3),
        (4, 5),
        (6, 7),
        (0, 2),
        (1, 3),
        (4, 6),
        (5, 7),
        (0, 4),
        (1, 5),
        (2, 6),
        (3, 7),
    ]
    if n_local:
        lengths = np.stack([np.linalg.norm(xc[:, a] - xc[:, b], axis=1) for a, b in edges], axis=1)
        aspect = float(np.max(lengths.max(axis=1) / lengths.min(axis=1)))
    comm = msh.comm
    return {
        "min_jacobian": float(comm.allreduce(jmin, op=MPI.MIN)),
        "max_jacobian": float(comm.allreduce(jmax, op=MPI.MAX)),
        "max_aspect_ratio": float(comm.allreduce(aspect, op=MPI.MAX)),
    }


def _octant_direction(major: int, s: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Unit vectors of the octant block with major axis ``major`` (equiangular in s, t).

    The two other axes, in increasing order, carry tan(πs/4) and tan(πt/4); this makes
    neighbouring blocks induce identical points on their shared faces.
    """
    others = [d for d in range(3) if d != major]
    d = np.empty((len(s), 3))
    d[:, major] = 1.0
    d[:, others[0]] = np.tan(0.25 * math.pi * s)
    d[:, others[1]] = np.tan(0.25 * math.pi * t)
    return d / np.linalg.norm(d, axis=1)[:, None]


def _core_face(major: int, c: float, s: np.ndarray, t: np.ndarray) -> np.ndarray:
    others = [d for d in range(3) if d != major]
    x = np.empty((len(s), 3))
    x[:, major] = c
    x[:, others[0]] = c * s
    x[:, others[1]] = c * t
    return x


def spherical_shell_octant(
    comm: Any,
    r_inner: float,
    r_outer: float,
    n_r: int,
    n_t: int,
    *,
    cell: CellKind = "hexahedron",
    radial_grading: float = 1.0,
) -> Any:
    """Shell octant r_inner ≤ r ≤ r_outer, x, y, z ≥ 0: three equiangular blocks.

    ``n_r`` cells radially and ``n_t`` cells along each tangential block edge (45°).
    """

    def block(major: int) -> HexBlock:
        def mapping(p: np.ndarray) -> np.ndarray:
            r = r_inner + (r_outer - r_inner) * graded(p[:, 0], radial_grading)
            return r[:, None] * _octant_direction(major, p[:, 1], p[:, 2])

        return HexBlock(mapping, (n_r, n_t, n_t))

    return hex_block_mesh(comm, [block(m) for m in range(3)], cell)


def sphere_octant(
    comm: Any,
    radius: float,
    n: int,
    n_r: int,
    *,
    cell: CellKind = "hexahedron",
    core_fraction: float = 0.55,
    radial_grading: float = 1.0,
) -> Any:
    """Solid sphere octant r ≤ radius, x, y, z ≥ 0, as an O-grid.

    A cube core [0, c]³ (c = ``core_fraction``·radius, ``n`` cells per edge) and three blocks
    blending the core faces linearly into the sphere (``n_r`` cells radially, ``n`` along each
    tangential edge). No cell degenerates at the centre.
    """
    c = core_fraction * radius

    def core(p: np.ndarray) -> np.ndarray:
        return c * p

    def block(major: int) -> HexBlock:
        def mapping(p: np.ndarray) -> np.ndarray:
            w = graded(p[:, 0], radial_grading)[:, None]
            inner = _core_face(major, c, p[:, 1], p[:, 2])
            outer = radius * _octant_direction(major, p[:, 1], p[:, 2])
            return (1.0 - w) * inner + w * outer

        return HexBlock(mapping, (n_r, n, n))

    return hex_block_mesh(comm, [HexBlock(core, (n, n, n))] + [block(m) for m in range(3)], cell)


def well_sector(
    comm: Any,
    r_well: float,
    r_outer: float,
    layer_tops: Sequence[float],
    n_r: int,
    n_theta: int,
    n_z: Sequence[int],
    *,
    z_bottom: float = 0.0,
    cell: CellKind = "hexahedron",
    log_radial: bool = True,
) -> Any:
    """Quarter-cylinder annulus r_well ≤ r ≤ r_outer, 0 ≤ θ ≤ π/2, z_bottom ≤ z ≤ layer_tops[-1].

    A vertical well of radius ``r_well`` along the z axis, resolved geometrically, in a layered
    domain: one block per layer (``n_z[k]`` cells between consecutive ``layer_tops``), radial
    spacing logarithmic (``log_radial``) or uniform, symmetry planes x = 0 and y = 0.
    """
    if len(n_z) != len(layer_tops):
        raise ValueError("give one n_z per layer")

    def block(z0: float, z1: float, nz: int) -> HexBlock:
        def mapping(p: np.ndarray) -> np.ndarray:
            if log_radial:
                r = r_well * (r_outer / r_well) ** p[:, 0]
            else:
                r = r_well + (r_outer - r_well) * p[:, 0]
            th = 0.5 * math.pi * p[:, 1]
            return np.stack([r * np.cos(th), r * np.sin(th), z0 + (z1 - z0) * p[:, 2]], axis=1)

        return HexBlock(mapping, (n_r, n_theta, nz))

    blocks = []
    z0 = z_bottom
    for z1, nz in zip(layer_tops, n_z, strict=True):
        blocks.append(block(z0, z1, int(nz)))
        z0 = z1
    return hex_block_mesh(comm, blocks, cell)


def tilted_plane_map(
    z_plane: float, z_bottom: float, z_top: float, slope: float, x_centre: float
) -> Callable[[np.ndarray], np.ndarray]:
    """Map z ↦ z + slope·(x − x_c)·w(z): the grid plane z = z_plane becomes a dipping plane.

    w is piecewise linear, 1 at z_plane and 0 at z_bottom and z_top, so the bottom and top
    faces stay horizontal and the lateral faces vertical (saw-cut samples). The
    map is orientation-preserving while |slope|·max|x − x_c| < min(z_plane − z_bottom,
    z_top − z_plane).
    """

    def mapping(q: np.ndarray) -> np.ndarray:
        z = q[:, 2]
        w = np.where(
            z <= z_plane,
            (z - z_bottom) / (z_plane - z_bottom),
            (z_top - z) / (z_top - z_plane),
        )
        out = q.copy()
        out[:, 2] = z + slope * (q[:, 0] - x_centre) * np.clip(w, 0.0, 1.0)
        return out

    return mapping


def dipping_plane_map(
    x_plane: float, z_ref: float, dip_deg: float, x_left: float, x_right: float
) -> Callable[[np.ndarray], np.ndarray]:
    """Map x ↦ x + (z − z_ref)·cot(dip)·w(x): the grid plane x = x_plane becomes a fault
    dipping at ``dip_deg`` (towards +x for z decreasing) through (x_plane, z_ref).

    w is piecewise linear, 1 at x_plane and 0 at x_left and x_right, so the lateral faces stay
    vertical and the top and bottom faces horizontal (faulted sections). The map
    is orientation-preserving while cot(dip)·max|z − z_ref| < min(x_plane − x_left,
    x_right − x_plane); check the result with :func:`hex_jacobian_check`.
    """
    if not 0.0 < dip_deg <= 90.0:
        raise ValueError("dip must lie in (0, 90] degrees")
    if not x_left < x_plane < x_right:
        raise ValueError("require x_left < x_plane < x_right")
    cot = 1.0 / np.tan(np.radians(dip_deg))

    def mapping(q: np.ndarray) -> np.ndarray:
        x = q[:, 0]
        w = np.where(
            x <= x_plane,
            (x - x_left) / (x_plane - x_left),
            (x_right - x) / (x_right - x_plane),
        )
        out = q.copy()
        out[:, 0] = x - (q[:, 2] - z_ref) * cot * np.clip(w, 0.0, 1.0)
        return out

    return mapping


def dipping_planes_map(
    planes: Sequence[tuple[float, float, float]], x_left: float, x_right: float
) -> Callable[[np.ndarray], np.ndarray]:
    """Several faults: x ↦ x − Σ_k (z − z_ref,k) cot(dip_k) w_k(x).

    ``planes`` are (x_plane, z_ref, dip_deg) with distinct grid planes x_plane. w_k is the hat
    function that is 1 at x_plane,k and 0 at the neighbouring grid planes (the next fault plane
    or the lateral boundary), so every grid plane x = x_plane,k becomes exactly its fault plane
    and the lateral faces stay vertical. One plane gives :func:`dipping_plane_map`. Check the
    result with :func:`hex_jacobian_check` (faults that converge too fast invert cells).
    """
    pl = sorted((float(x), float(z), float(d)) for x, z, d in planes)
    xs = [p[0] for p in pl]
    if not pl:
        raise ValueError("at least one plane is needed")
    if len(set(xs)) != len(xs):
        raise ValueError("fault planes must lie on distinct grid planes")
    if not x_left < xs[0] or not xs[-1] < x_right:
        raise ValueError("require x_left < every x_plane < x_right")
    for _x, _z, d in pl:
        if not 0.0 < d <= 90.0:
            raise ValueError("dip must lie in (0, 90] degrees")
    knots = [x_left, *xs, x_right]

    def mapping(q: np.ndarray) -> np.ndarray:
        x = q[:, 0]
        shift = np.zeros_like(x)
        for k, (xp, zr, d) in enumerate(pl):
            a, b = knots[k], knots[k + 2]
            w = np.where(x <= xp, (x - a) / (xp - a), (b - x) / (b - xp))
            cot = 1.0 / np.tan(np.radians(d))  # same operations as dipping_plane_map
            shift += (q[:, 2] - zr) * cot * np.clip(w, 0.0, 1.0)
        out = q.copy()
        out[:, 0] = x - shift
        return out

    return mapping
