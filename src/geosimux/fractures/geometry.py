"""Internal interfaces (faults, fractures) on conforming hexahedral meshes.

An interface Γ is a set of **interior** facets on which the displacement is discontinuous. It is
described by

- a level set φ(x) whose zero set contains Γ; the "+" side is φ > 0;
- the unit normal **N**(x), pointing from the − side to the + side;
- an optional extent predicate selecting the part of the zero set that belongs to Γ (finite
  faults); its edges inside the domain are the **tip lines**, where the jump is held at zero.

:func:`build_interface` locates the facets, builds the cell-wise Heaviside function H = ±½, the
nodal normal field, the jump dofs that are free (on Γ, not on a tip) and runs the topology
checks. Everything is MPI-safe for meshes created with shared-facet ghosts.

DOLFINx is imported lazily.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np

PointFunction = Callable[[np.ndarray], np.ndarray]
"""f(x) with x of shape (3, n) → values of shape (n,) or (3, n)."""


@dataclass(frozen=True)
class InterfaceSpec:
    """Geometric definition of one interface."""

    name: str
    level_set: PointFunction
    normal: PointFunction
    extent: PointFunction | None = None
    tol: float = 1e-8
    """Absolute tolerance on |φ| for facet location (in the units of φ, normally m)."""


@dataclass
class InterfaceGeometry:
    """Discrete interface on a mesh (local data; collective construction)."""

    spec: InterfaceSpec
    facets: np.ndarray
    """Local interior facet indices of Γ (owned and ghost facets present on this rank)."""
    heaviside: Any
    """DG0 function H = ±½."""
    tip_edges: np.ndarray
    """Local edge indices on tip lines (3D) or local vertex indices (2D)."""
    checks: dict[str, Any] = field(default_factory=dict)

    @property
    def name(self) -> str:
        return self.spec.name


def facet_vertex_coordinates(msh: Any, facets: np.ndarray) -> np.ndarray:
    """Vertex coordinates (n, k, 3) of the given local facets."""
    from dolfinx import mesh as dmesh

    fdim = msh.topology.dim - 1
    if len(facets) == 0:
        n_v = 4 if msh.topology.cell_name() == "hexahedron" else 2
        return np.zeros((0, n_v, 3))
    geom = dmesh.entities_to_geometry(msh, fdim, np.asarray(facets, dtype=np.int32), False)
    return msh.geometry.x[geom]


def _facet_normals_and_areas(xf: np.ndarray, dim: int) -> tuple[np.ndarray, np.ndarray]:
    """Unit normals and areas of planar quadrilateral (3D) or segment (2D) facets."""
    if dim == 3:
        # basix quadrilateral vertex order: 0 (0,0), 1 (1,0), 2 (0,1), 3 (1,1)
        d1 = xf[:, 3] - xf[:, 0]
        d2 = xf[:, 2] - xf[:, 1]
        c = 0.5 * np.cross(d1, d2)
        area = np.linalg.norm(c, axis=1)
        return c / np.maximum(area, 1e-300)[:, None], area
    t = xf[:, 1] - xf[:, 0]
    length = np.linalg.norm(t, axis=1)
    n = (
        np.stack([-t[:, 1], t[:, 0], np.zeros(len(t))], axis=1)
        / np.maximum(length, 1e-300)[:, None]
    )
    return n, length


def build_interface(msh: Any, spec: InterfaceSpec) -> InterfaceGeometry:
    """Locate Γ, build H, find the tip lines and run the topology checks (collective)."""
    import basix.ufl
    from dolfinx import default_real_type, fem
    from dolfinx import mesh as dmesh
    from mpi4py import MPI

    comm = msh.comm
    tdim = msh.topology.dim
    fdim = tdim - 1
    if msh.topology.cell_name() not in ("hexahedron", "quadrilateral"):
        raise ValueError("interfaces need hexahedral (or quadrilateral) meshes")
    msh.topology.create_connectivity(fdim, tdim)
    msh.topology.create_connectivity(tdim, fdim)
    extent = spec.extent

    def on_gamma(x: np.ndarray) -> np.ndarray:
        inside = np.abs(spec.level_set(x)) < spec.tol
        return inside & extent(x) if extent is not None else inside

    candidates = dmesh.locate_entities(msh, fdim, on_gamma)
    f2c = msh.topology.connectivity(fdim, tdim)
    n_cells = np.array([len(f2c.links(f)) for f in candidates], dtype=np.int64)
    # facets on the boundary of this rank's local mesh can have one cell locally; with
    # shared-facet ghosts every interior facet has both cells present
    exterior = dmesh.exterior_facet_indices(msh.topology)
    on_boundary = np.isin(candidates, exterior) & (n_cells == 1)
    if np.any(on_boundary):
        raise ValueError(
            f"interface '{spec.name}': {int(on_boundary.sum())} facets lie on the domain boundary"
        )
    # ghost facets at the outer edge of the ghost layer have one local cell: not needed here
    n_owned_facets = msh.topology.index_map(fdim).size_local
    if np.any((n_cells != 2) & (candidates < n_owned_facets)):
        raise ValueError(
            f"interface '{spec.name}': owned interior facets with one local cell; create the "
            "mesh with ghost_mode='shared_facet' for parallel runs"
        )
    facets = np.sort(candidates[n_cells == 2].astype(np.int32))

    # Heaviside H = ±½ from the level set at cell midpoints
    V0 = fem.functionspace(
        msh, basix.ufl.element("DG", msh.basix_cell(), 0, dtype=default_real_type)
    )
    H = fem.Function(V0, name=f"H_{spec.name}")
    H.interpolate(lambda x: np.where(spec.level_set(x) > 0.0, 0.5, -0.5))
    H.x.scatter_forward()

    checks: dict[str, Any] = {}
    # (1) one + and one − cell per facet; (2) orientation of N; (3) N vs facet normal
    cell_mid = dmesh.compute_midpoints(
        msh,
        tdim,
        np.arange(
            msh.topology.index_map(tdim).size_local + msh.topology.index_map(tdim).num_ghosts,
            dtype=np.int32,
        ),
    )
    h_vals = H.x.array
    bad_sides = 0
    min_alignment = 1.0
    xf = facet_vertex_coordinates(msh, facets)
    normals, areas = _facet_normals_and_areas(xf, tdim)
    fmid = xf.mean(axis=1)
    N = np.asarray(spec.normal(fmid.T)).T if len(facets) else np.zeros((0, 3))
    orientation_ok = True
    for i, f in enumerate(facets):
        c0, c1 = f2c.links(f)
        h0, h1 = h_vals[V0.dofmap.cell_dofs(c0)[0]], h_vals[V0.dofmap.cell_dofs(c1)[0]]
        if h0 * h1 >= 0.0:
            bad_sides += 1
            continue
        cp = c0 if h0 > 0 else c1
        if np.dot(cell_mid[cp] - fmid[i], N[i]) <= 0.0:
            orientation_ok = False
        min_alignment = min(min_alignment, abs(float(np.dot(normals[i], N[i]))))
    # owned facets only for global sums
    n_owned_f = msh.topology.index_map(fdim).size_local
    owned = facets < n_owned_f
    checks["n_facets"] = int(comm.allreduce(int(owned.sum()), op=MPI.SUM))
    checks["area"] = float(comm.allreduce(float(areas[owned].sum()), op=MPI.SUM))
    checks["facets_without_opposite_sides"] = int(comm.allreduce(bad_sides, op=MPI.SUM))
    checks["normal_orientation_ok"] = bool(comm.allreduce(orientation_ok, op=MPI.LAND))
    checks["min_normal_alignment"] = float(comm.allreduce(min_alignment, op=MPI.MIN))
    if checks["facets_without_opposite_sides"]:
        raise ValueError(f"interface '{spec.name}': facets whose cells lie on the same side")
    if not checks["normal_orientation_ok"]:
        raise ValueError(f"interface '{spec.name}': normal does not point to the + side")

    tip = _tip_entities(msh, facets, owned)
    # distinct tip entities over all ranks, by coordinates: a tip edge may be owned by a rank
    # that holds no Γ facet next to it, so an owned-edge count misses it (F-00 on two ranks)
    checks["n_tip_entities"] = _count_distinct(msh, tdim - 2, tip)
    return InterfaceGeometry(spec, facets, H, tip, checks)


def _count_distinct(msh: Any, edim: int, entities: np.ndarray) -> int:
    """Number of distinct entities in the union over ranks (keyed by rounded midpoints)."""
    from dolfinx import mesh as dmesh

    if len(entities):
        geom = dmesh.entities_to_geometry(msh, edim, entities.astype(np.int32), False)
        mid = msh.geometry.x[geom].mean(axis=1)
    else:
        mid = np.zeros((0, 3))
    keys = {tuple(k) for k in np.round(mid / 1e-9).astype(np.int64)}
    return len(set().union(*msh.comm.allgather(keys)))


def _tip_entities(msh: Any, facets: np.ndarray, owned: np.ndarray) -> np.ndarray:
    """Edges (3D) or vertices (2D) of Γ used by exactly one Γ facet and not on ∂Ω.

    Usage is counted globally by coordinates (allgather), so partition boundaries do not create
    false tips.
    """
    from dolfinx import mesh as dmesh

    comm = msh.comm
    tdim = msh.topology.dim
    edim = tdim - 2
    fdim = tdim - 1
    msh.topology.create_connectivity(fdim, edim)
    msh.topology.create_connectivity(edim, 0)
    msh.topology.create_connectivity(edim, tdim)
    f2e = msh.topology.connectivity(fdim, edim)
    local_edges = (
        np.unique(np.concatenate([f2e.links(f) for f in facets]))
        if len(facets)
        else np.zeros(0, np.int32)
    )

    def key_of(entities: np.ndarray) -> np.ndarray:
        if len(entities) == 0:
            return np.zeros((0, 3))
        if edim == 0:
            return msh.geometry.x[
                dmesh.entities_to_geometry(msh, 0, entities.astype(np.int32), False)
            ].reshape(-1, 3)
        geom = dmesh.entities_to_geometry(msh, edim, entities.astype(np.int32), False)
        return msh.geometry.x[geom].mean(axis=1)

    # global length scale (a rank may hold no cells of a small mesh: no local reduction)
    from mpi4py import MPI

    xg = msh.geometry.x
    lo = xg.min(axis=0) if len(xg) else np.full(3, np.inf)
    hi = xg.max(axis=0) if len(xg) else np.full(3, -np.inf)
    lo, hi = np.ascontiguousarray(lo, dtype=np.float64), np.ascontiguousarray(hi, dtype=np.float64)
    comm.Allreduce(MPI.IN_PLACE, lo, op=MPI.MIN)
    comm.Allreduce(MPI.IN_PLACE, hi, op=MPI.MAX)
    scale = float(np.max(hi - lo)) or 1.0
    q = 1e-9 * scale
    # usage of each edge by owned Γ facets, counted on every rank and summed globally
    owned_facets = facets[owned]
    edges_of_owned = (
        np.concatenate([f2e.links(f) for f in owned_facets])
        if len(owned_facets)
        else np.zeros(0, np.int32)
    )
    keys = np.round(key_of(edges_of_owned) / q).astype(np.int64)
    all_keys = comm.allgather(keys)
    counts: dict[tuple[int, int, int], int] = {}
    for arr in all_keys:
        for k in map(tuple, arr):
            counts[k] = counts.get(k, 0) + 1
    # candidates: Γ edges used by exactly one Γ facet (identical on every rank). Those on ∂Ω are
    # not tips. "On ∂Ω" is decided globally from the edges of OWNED exterior facets: a rank's
    # ghost edges at the edge of its ghost layer are not reported as boundary entities locally,
    # which made them false tips in parallel (found by F-12 on two ranks)
    candidates = {k for k, n in counts.items() if n == 1}
    n_owned_f = msh.topology.index_map(fdim).size_local
    ext = dmesh.exterior_facet_indices(msh.topology)
    ext = ext[ext < n_owned_f]
    msh.topology.create_connectivity(fdim, edim)
    ext_edges = (
        np.unique(np.concatenate([f2e.links(f) for f in ext]))
        if len(ext)
        else np.zeros(0, np.int32)
    )
    ext_keys = {
        k for k in map(tuple, np.round(key_of(ext_edges) / q).astype(np.int64)) if k in candidates
    }
    on_boundary: set[tuple[int, ...]] = set().union(*comm.allgather(ext_keys))
    local_keys = np.round(key_of(local_edges) / q).astype(np.int64)
    tips = [
        e
        for e, k in zip(local_edges, map(tuple, local_keys), strict=True)
        if k in candidates and k not in on_boundary
    ]
    return np.asarray(tips, dtype=np.int32)


def find_junctions(
    msh: Any, interfaces: list[InterfaceGeometry], abutting: str = "enriched"
) -> list[dict[str, Any]]:
    """Pairs of intersecting interfaces and their intersection entities (collective).

    Two interfaces k < l intersect when their facets share edges (3D) or vertices (2D).

    - **Crossing** (every common entity is interior to both): a junction field
      ``J{k+1}_{l+1}``; record ``kind="crossing"``.
    - **Abutting** (every common entity is a tip of exactly one interface, the *branch*, and
      interior to the other, the *main* fault): record ``kind="abutting"`` with ``main``,
      ``branch`` and ``side`` (+1/−1: the side of the main fault on which the branch lies). The
      common entities are removed from the branch's tip set, so its jump is free there
      . No junction field.
    - Anything else (both end there, or a mixture) is rejected.

    ``abutting="tip"`` keeps the branch's tip constraint on the junction line and returns no
    abutting record: the wrong kinematics, used only as the negative control of F-14.
    """
    from mpi4py import MPI

    comm = msh.comm
    tdim = msh.topology.dim
    edim, fdim = tdim - 2, tdim - 1
    msh.topology.create_connectivity(fdim, edim)
    msh.topology.create_connectivity(fdim, tdim)
    f2e = msh.topology.connectivity(fdim, edim)
    f2c = msh.topology.connectivity(fdim, tdim)
    n_owned_e = msh.topology.index_map(edim).size_local

    def entities(g: InterfaceGeometry) -> np.ndarray:
        if len(g.facets) == 0:
            return np.zeros(0, dtype=np.int32)
        return np.unique(np.concatenate([f2e.links(f) for f in g.facets])).astype(np.int32)

    def lor(flag: bool) -> bool:
        return bool(comm.allreduce(bool(flag), op=MPI.LOR))

    ents = [entities(g) for g in interfaces]
    tips0 = [g.tip_edges.copy() for g in interfaces]
    out: list[dict[str, Any]] = []
    for k in range(len(interfaces)):
        for l in range(k + 1, len(interfaces)):
            common = np.intersect1d(ents[k], ents[l]).astype(np.int32)
            n_global = comm.allreduce(int(np.sum(common < n_owned_e)), op=MPI.SUM)
            if n_global == 0:
                continue
            tip_k = np.isin(common, tips0[k])
            tip_l = np.isin(common, tips0[l])
            pair = f"'{interfaces[k].name}' and '{interfaces[l].name}'"
            if not lor(bool(np.any(tip_k | tip_l))):
                out.append(
                    {
                        "kind": "crossing",
                        "k": k,
                        "l": l,
                        "field": f"J{k + 1}_{l + 1}",
                        "edges": common,
                        "n_entities": int(n_global),
                    }
                )
                continue
            all_l = not lor(bool(np.any(~tip_l | tip_k)))
            all_k = not lor(bool(np.any(~tip_k | tip_l)))
            if not (all_l or all_k):
                raise NotImplementedError(
                    f"interfaces {pair} meet in a corner or a mixed junction (both end there, "
                    "or partly crossing): only crossing and abutting (T/Y) junctions are "
                    "supported"
                )
            main, branch = (k, l) if all_l else (l, k)
            gm, gb = interfaces[main], interfaces[branch]
            if abutting == "tip":
                continue
            # side of the main fault on which the branch lies: H_main on the cells of Γ_branch
            hm = gm.heaviside
            dofs0 = hm.function_space.dofmap
            vals = [hm.x.array[dofs0.cell_dofs(c)[0]] for f in gb.facets for c in f2c.links(f)]
            local = (float(np.min(vals)), float(np.max(vals))) if vals else (np.inf, -np.inf)
            lo = comm.allreduce(local[0], op=MPI.MIN)
            hi = comm.allreduce(local[1], op=MPI.MAX)
            if lo * hi <= 0.0:
                raise ValueError(
                    f"interfaces {pair}: the branch '{gb.name}' lies on both sides of "
                    f"'{gm.name}' (not an abutting junction)"
                )
            gb.tip_edges = np.setdiff1d(gb.tip_edges, common).astype(np.int32)
            out.append(
                {
                    "kind": "abutting",
                    "k": main,
                    "l": branch,
                    "main": main,
                    "branch": branch,
                    "side": 1.0 if lo > 0.0 else -1.0,
                    "edges": common,
                    "n_entities": int(n_global),
                }
            )
    return out


def fault_support_cells(msh: Any, geometry: InterfaceGeometry) -> np.ndarray:
    """Local cells (owned and ghost) that contain a vertex of a Γ facet (collective).

    This is a superset of the cells in which a free jump basis function of the interface is
    non-zero. The Γ vertices are gathered globally by coordinates, so a ghost
    cell gets the same answer as on its owner.
    """
    from dolfinx import mesh as dmesh
    from scipy.spatial import cKDTree

    comm = msh.comm
    tdim = msh.topology.dim
    fdim = tdim - 1
    msh.topology.create_connectivity(fdim, 0)
    msh.topology.create_connectivity(tdim, 0)
    msh.topology.create_connectivity(0, tdim)  # entities_to_geometry of vertices
    f2v = msh.topology.connectivity(fdim, 0)
    n_owned_f = msh.topology.index_map(fdim).size_local
    owned = geometry.facets[geometry.facets < n_owned_f]
    if len(owned):
        verts = np.unique(np.concatenate([f2v.links(f) for f in owned])).astype(np.int32)
        xg = msh.geometry.x[dmesh.entities_to_geometry(msh, 0, verts, False)].reshape(-1, 3)
    else:
        xg = np.zeros((0, 3))
    gamma_x = np.vstack(comm.allgather(xg))
    n_cells = msh.topology.index_map(tdim).size_local + msh.topology.index_map(tdim).num_ghosts
    if len(gamma_x) == 0 or n_cells == 0:
        return np.zeros(0, dtype=np.int32)
    imap_v = msh.topology.index_map(0)
    all_v = np.arange(imap_v.size_local + imap_v.num_ghosts, dtype=np.int32)
    xv = msh.geometry.x[dmesh.entities_to_geometry(msh, 0, all_v, False)].reshape(-1, 3)
    scale = float(np.max(np.ptp(gamma_x, axis=0))) if len(gamma_x) > 1 else 1.0
    dist, _ = cKDTree(gamma_x).query(xv, k=1)
    on_gamma = dist <= 1e-9 * max(scale, 1e-300) + 1e-14
    c2v = msh.topology.connectivity(tdim, 0)
    nv = int(c2v.offsets[1] - c2v.offsets[0])
    cells_v = np.asarray(c2v.array).reshape(-1, nv)[:n_cells]
    return np.flatnonzero(on_gamma[cells_v].any(axis=1)).astype(np.int32)


def colour_faults(msh: Any, supports: list[np.ndarray]) -> list[int]:
    """Greedy colouring of faults whose supports overlap (collective).

    Faults of one colour have disjoint support cells and can share one enrichment field. Two
    faults conflict if any owned cell lies in both supports. Faults are coloured in input
    order with the smallest colour not used by a conflicting, already coloured fault, so the
    result is identical on every rank.
    """
    from mpi4py import MPI

    comm = msh.comm
    n_owned = msh.topology.index_map(msh.topology.dim).size_local
    owned = [s[s < n_owned] for s in supports]
    n = len(supports)
    local = np.zeros((n, n), dtype=np.int32)
    for k in range(n):
        for m in range(k + 1, n):
            if len(np.intersect1d(owned[k], owned[m])):
                local[k, m] = local[m, k] = 1
    conflict = np.zeros_like(local)
    comm.Allreduce(local, conflict, op=MPI.MAX)
    colours: list[int] = []
    for k in range(n):
        used = {colours[m] for m in range(k) if conflict[k, m]}
        c = 0
        while c in used:
            c += 1
        colours.append(c)
    return colours


def fault_zone_cells(
    msh: Any, signed_distance: PointFunction, core_width: float, damage_width: float
) -> dict[str, np.ndarray]:
    """Local cells (owned and ghost) of a fault core, damage zone and host.

    Cells are classified by the signed distance d of their midpoint to the fault surface:
    core |d| < w_c/2, damage zone w_c/2 ≤ |d| < w_d/2, host otherwise. Align the zone
    boundaries with mesh planes (``axis_nodes`` breaks) for an exact zone geometry.
    """
    from dolfinx import mesh as dmesh

    if not 0.0 < core_width <= damage_width:
        raise ValueError("require 0 < core_width <= damage_width")
    tdim = msh.topology.dim
    imap = msh.topology.index_map(tdim)
    cells = np.arange(imap.size_local + imap.num_ghosts, dtype=np.int32)
    d = np.abs(
        np.asarray(signed_distance(dmesh.compute_midpoints(msh, tdim, cells).T), dtype=float)
    )
    core = d < 0.5 * core_width
    damage = ~core & (d < 0.5 * damage_width)
    return {"core": cells[core], "damage": cells[damage], "host": cells[~core & ~damage]}


def fault_frame_angles(strike_deg: float, dip_deg: float) -> tuple[float, float, float]:
    """z–x–z Euler angles (degrees) of the fault frame (e1 along strike, e2 down dip, e3 normal).

    Strike is measured clockwise from north (+y) in the horizontal plane, dip downwards to the
    right of strike (right-hand rule). Used to rotate fault-zone permeability tensors
    principal values (k_strike, k_dip, k_normal).
    """
    # rotation from (x, y, z) to the fault frame: about z by (90° − strike), then about the new x
    # (strike direction) by the dip
    return (90.0 - float(strike_deg), float(dip_deg), 0.0)


def interface_measure_tags(msh: Any, interfaces: list[InterfaceGeometry]) -> Any:
    """MeshTags of all interface facets, tag k + 1 for interface k (for ``dS``)."""
    from dolfinx import mesh as dmesh

    fdim = msh.topology.dim - 1
    if interfaces:
        idx = np.concatenate([g.facets for g in interfaces])
        val = np.concatenate(
            [np.full(len(g.facets), k + 1, dtype=np.int32) for k, g in enumerate(interfaces)]
        )
    else:
        idx, val = np.zeros(0, np.int32), np.zeros(0, np.int32)
    order = np.argsort(idx, kind="stable")
    idx, val = idx[order], val[order]
    if len(idx) and np.any(np.diff(idx) == 0):
        raise ValueError("a facet belongs to two interfaces")
    return dmesh.meshtags(msh, fdim, idx.astype(np.int32), val)
