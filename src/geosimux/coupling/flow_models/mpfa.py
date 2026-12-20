"""MPFA-O transmissibilities on quadrilateral and hexahedral meshes (P10-R).

The O-method (Aavatsmark 2002, doi:10.1023/A:1021291114475) with continuity points at the facet
centres (η = 0): around every mesh vertex an interaction region couples the cells sharing the
vertex; in each sub-cell the potential is linear, fixed by its values at the centres of the
facets of the cell that touch the vertex; flux continuity across the sub-faces of the region
eliminates the facet-centre potentials, and every facet flux becomes a linear combination of
cell potentials and prescribed boundary potentials,

    F_f = Σ_K T[f, K] Φ_K + Σ_b T_b[f, b] Φ_b       (oriented from cell c₀(f) to c₁(f), or
                                                     outward on boundary facets),

with Σ_K T[f, K] + Σ_b T_b[f, b] = 0 (constant potentials give no flux) and linear potentials
reproduced exactly. On K-orthogonal meshes (centre connections normal to the facets, K diagonal
in the facet frame) the local systems decouple and T reduces to the two-point
transmissibilities (R-1).

Boundary facets are either Dirichlet (prescribed potential at the facet centre; column b of
T_b) or closed (zero flux in the local system; prescribed mass rates are added by the caller).

Indices are local (this rank's cells and facets, ghosts included). In parallel the mesh must
hold every cell that shares a vertex with an owned cell; DOLFINx 0.11 has no vertex ghost mode,
so meshes are created with :func:`vertex_ghost_partitioner`. Interaction regions
are then built only around vertices of owned cells, which makes the fluxes of every facet of an
owned cell complete; rows of ghost cells are incomplete and must not be used.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import scipy.sparse as sp


@dataclass
class MPFATransmissibility:
    """Facet flux operator F = T Φ_cells + T_b Φ_dirichlet (per facet, oriented c₀ → c₁)."""

    T: sp.csr_matrix
    """(n_facets × n_cells) cell coefficients [m³ for K in m², per unit potential]."""
    Tb: sp.csr_matrix
    """(n_facets × n_dirichlet) coefficients of the prescribed boundary potentials."""
    dirichlet_facets: np.ndarray
    """Local facet indices of the Dirichlet facets (column order of ``Tb``)."""
    cells: np.ndarray
    """(n_facets × 2) local cells of each facet: c₀ and c₁ (−1 on boundary facets)."""
    centre: np.ndarray
    """(n_facets × gdim) facet centres (vertex averages); continuity points."""
    area: np.ndarray
    """(n_facets,) facet measures."""
    normal: np.ndarray
    """(n_facets × gdim) unit normals oriented from c₀ to c₁ (outward on boundary facets)."""


def vertex_ghost_partitioner() -> Any:
    """Cell partitioner (for ``mesh.create_*``/``create_mesh``) that ghosts, on every rank,
    all cells sharing a vertex with an owned cell (the MPFA stencil)."""
    from dolfinx import graph, mesh

    base = mesh.create_cell_partitioner(graph.partitioner(), mesh.GhostMode.none, 2)

    def partition(comm: Any, nparts: int, cell_types: Any, cells: Any) -> Any:
        dest = base(comm, nparts, cell_types, cells)
        n = len(dest.offsets) - 1
        owners = np.array([dest.links(i)[0] for i in range(n)], dtype=np.int64)
        loc = np.asarray(cells[0]).reshape(n, -1) if n else np.zeros((0, 1), dtype=np.int64)
        all_cells, all_owners = loc, owners
        if comm.size > 1:  # cell data spread over several ranks: gather the vertex owners
            all_cells = np.concatenate(comm.allgather(loc))
            all_owners = np.concatenate(comm.allgather(owners))
        vranks: dict[int, set[int]] = {}
        for c, o in zip(all_cells, all_owners, strict=True):
            for v in c:
                vranks.setdefault(int(v), set()).add(int(o))
        data: list[int] = []
        offs = [0]
        for c, o in zip(loc, owners, strict=True):
            ranks = set().union(*(vranks[int(v)] for v in c))
            ranks.discard(int(o))
            data += [int(o), *sorted(ranks)]
            offs.append(len(data))
        out = graph.adjacencylist(
            np.array(data, dtype=dest.array.dtype), np.array(offs, dtype=dest.offsets.dtype)
        )
        return getattr(out, "_cpp_object", out)

    return partition


def mesh_geometry(msh: Any) -> dict[str, Any]:
    """Vertex coordinates and the topology needed by :func:`mpfa_transmissibility`."""
    from dolfinx import mesh

    tdim = msh.topology.dim
    gdim = msh.geometry.dim
    fdim = tdim - 1
    for a, b in ((0, tdim), (0, fdim), (fdim, tdim), (tdim, fdim), (fdim, 0), (tdim, 0)):
        msh.topology.create_connectivity(a, b)
    n_v = msh.topology.index_map(0).size_local + msh.topology.index_map(0).num_ghosts
    n_f = msh.topology.index_map(fdim).size_local + msh.topology.index_map(fdim).num_ghosts
    n_c = msh.topology.index_map(tdim).size_local + msh.topology.index_map(tdim).num_ghosts
    vg = mesh.entities_to_geometry(msh, 0, np.arange(n_v, dtype=np.int32), False).reshape(-1)
    xv = msh.geometry.x[vg, :gdim]
    return {
        "tdim": tdim,
        "gdim": gdim,
        "n_v": n_v,
        "n_f": n_f,
        "n_c": n_c,
        "xv": xv,
        "v2c": msh.topology.connectivity(0, tdim),
        "v2f": msh.topology.connectivity(0, fdim),
        "f2c": msh.topology.connectivity(fdim, tdim),
        "c2f": msh.topology.connectivity(tdim, fdim),
        "f2v": msh.topology.connectivity(fdim, 0),
        "c2v": msh.topology.connectivity(tdim, 0),
        "n_owned_cells": msh.topology.index_map(tdim).size_local,
    }


def _facet_data(
    g: dict[str, Any], xc: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Cells, centres, measures, oriented unit normals and the vertex lists of all facets."""
    n_f, gdim, xv = g["n_f"], g["gdim"], g["xv"]
    cells = np.full((n_f, 2), -1, dtype=np.int64)
    centre = np.zeros((n_f, gdim))
    area = np.zeros(n_f)
    normal = np.zeros((n_f, gdim))
    verts = []
    for f in range(n_f):
        cs = g["f2c"].links(f)
        cells[f, : len(cs)] = cs
        vs = g["f2v"].links(f)
        verts.append(vs)
        p = xv[vs]
        centre[f] = p.mean(axis=0)
        if gdim == 2:
            t = p[1] - p[0]
            nv = np.array([t[1], -t[0]])
        elif len(vs) == 4:  # DOLFINx quadrilateral facet: vertices 0-1-3-2 in cyclic order
            nv = 0.5 * np.cross(p[3] - p[0], p[2] - p[1])
        else:
            raise ValueError("MPFA: only quadrilateral and hexahedral meshes are supported")
        a = float(np.linalg.norm(nv))
        nv = nv / a
        if np.dot(nv, centre[f] - xc[cells[f, 0]]) < 0.0:
            nv = -nv
        area[f], normal[f] = a, nv
    return cells, centre, area, normal, np.asarray(verts, dtype=np.int64)


def _subface_vector(
    g: dict[str, Any], f: int, v: int, verts: np.ndarray, centre: np.ndarray, normal: np.ndarray,
    area: np.ndarray,
) -> np.ndarray:  # fmt: skip
    """Area vector of the part of facet f attached to vertex v, oriented like ``normal[f]``."""
    if g["gdim"] == 2:
        return 0.5 * area[f] * normal[f]
    xv = g["xv"]
    vs = verts[f]
    cyc = [vs[0], vs[1], vs[3], vs[2]]
    i = cyc.index(v)
    nxt, prv = cyc[(i + 1) % 4], cyc[(i - 1) % 4]
    m_next = 0.5 * (xv[v] + xv[nxt])
    m_prev = 0.5 * (xv[v] + xv[prv])
    s = 0.5 * np.cross(centre[f] - xv[v], m_next - m_prev)
    return s if np.dot(s, normal[f]) >= 0.0 else -s


def mpfa_transmissibility(
    msh: Any,
    xc: np.ndarray,
    k: np.ndarray,
    dirichlet: np.ndarray,
    geometry: dict[str, Any] | None = None,
) -> MPFATransmissibility:
    """Assemble the MPFA-O facet flux operator.

    Parameters
    ----------
    msh
        Quadrilateral (2D) or hexahedral (3D) DOLFINx mesh.
    xc
        (n_cells × gdim) cell centres, indexed by local cell.
    k
        (n_cells × gdim × gdim) permeability (or any SPD conductivity) per local cell.
    dirichlet
        (n_facets,) bool: boundary facets with a prescribed potential; other boundary facets
        are closed in the local systems.
    """
    g = geometry or mesh_geometry(msh)
    tdim = g["tdim"]
    cells, centre, area, normal, verts = _facet_data(g, xc)
    is_bnd = cells[:, 1] < 0
    dmask = np.asarray(dirichlet, dtype=bool) & is_bnd
    dir_facets = np.flatnonzero(dmask)
    dcol = -np.ones(g["n_f"], dtype=np.int64)
    dcol[dir_facets] = np.arange(dir_facets.size)
    c2f = g["c2f"]
    rows: list[int] = []
    cols: list[int] = []
    vals: list[float] = []
    brows: list[int] = []
    bcols: list[int] = []
    bvals: list[float] = []
    # interaction regions around the vertices of owned cells only (complete in parallel)
    n_own = g["n_owned_cells"]
    region_vertices = np.unique(
        np.concatenate([g["c2v"].links(c) for c in range(n_own)]) if n_own else np.zeros(0)
    ).astype(np.int64)
    for v in region_vertices:
        v = int(v)
        cv = g["v2c"].links(v)
        fv = g["v2f"].links(v)
        lc = {int(c): i for i, c in enumerate(cv)}
        unknown = [int(f) for f in fv if not dmask[f]]
        known = [int(f) for f in fv if dmask[f]]
        lu = {f: i for i, f in enumerate(unknown)}
        lk = {f: i for i, f in enumerate(known)}
        nu, nk, nc = len(unknown), len(known), len(cv)
        # q_{K,f} (outward of K) = a·Φ̄_U + b·Φ̄_D + c·Φ_cells, per (K, f)
        qrows: dict[tuple[int, int], tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        fset = {int(f) for f in fv}
        for kc in cv:
            kc = int(kc)
            subs = [int(f) for f in c2f.links(kc) if int(f) in fset]
            if len(subs) != tdim:
                raise ValueError(f"MPFA: cell {kc} has {len(subs)} facets at vertex {v}")
            xmat = centre[subs] - xc[kc]
            gmat = np.linalg.inv(xmat)  # g = G (Φ̄_subs − Φ_K)
            for f in subs:
                sgn = 1.0 if cells[f, 0] == kc else -1.0
                avec = sgn * _subface_vector(g, f, v, verts, centre, normal, area)
                r = -(avec @ k[kc] @ gmat)  # coefficients of (Φ̄_subs − Φ_K)
                a, b, c = np.zeros(nu), np.zeros(nk), np.zeros(nc)
                for j, fs in enumerate(subs):
                    if fs in lu:
                        a[lu[fs]] += r[j]
                    else:
                        b[lk[fs]] += r[j]
                c[lc[kc]] -= r.sum()
                qrows[(kc, f)] = (a, b, c)
        # flux continuity (interior) or zero flux (closed boundary) for each unknown facet
        eu, ed, ec = np.zeros((nu, nu)), np.zeros((nu, nk)), np.zeros((nu, nc))
        for i, f in enumerate(unknown):
            for kc in cells[f]:
                if kc < 0:
                    continue
                a, b, c = qrows[(int(kc), f)]
                eu[i] += a
                ed[i] += b
                ec[i] += c
        if nu:
            sol_d = -np.linalg.solve(eu, ed)  # Φ̄_U = sol_d Φ̄_D + sol_c Φ_cells
            sol_c = -np.linalg.solve(eu, ec)
        else:
            sol_d, sol_c = np.zeros((0, nk)), np.zeros((0, nc))
        for f in fv:
            f = int(f)
            if is_bnd[f] and not dmask[f]:
                continue  # closed boundary sub-face: zero flux
            a, b, c = qrows[(int(cells[f, 0]), f)]
            coef_c = c + a @ sol_c
            coef_d = b + a @ sol_d
            for j, kc in enumerate(cv):
                if coef_c[j] != 0.0:
                    rows.append(f)
                    cols.append(int(kc))
                    vals.append(float(coef_c[j]))
            for j, fk in enumerate(known):
                if coef_d[j] != 0.0:
                    brows.append(f)
                    bcols.append(int(dcol[fk]))
                    bvals.append(float(coef_d[j]))
    n_f, n_c = g["n_f"], g["n_c"]
    T = sp.csr_matrix((vals, (rows, cols)), shape=(n_f, n_c))
    Tb = sp.csr_matrix((bvals, (brows, bcols)), shape=(n_f, dir_facets.size))
    T.sum_duplicates()
    Tb.sum_duplicates()
    return MPFATransmissibility(T, Tb, dir_facets, cells, centre, area, normal)


def tpfa_transmissibility(
    msh: Any,
    xc: np.ndarray,
    k: np.ndarray,
    dirichlet: np.ndarray,
    geometry: dict[str, Any] | None = None,
) -> MPFATransmissibility:
    """The two-point operator in the same layout (k_n = n·K n, centre–facet distances), for
    comparisons with :func:`mpfa_transmissibility` (R-1) and NumPy studies."""
    g = geometry or mesh_geometry(msh)
    cells, centre, area, normal, _ = _facet_data(g, xc)
    is_bnd = cells[:, 1] < 0
    dmask = np.asarray(dirichlet, dtype=bool) & is_bnd
    dir_facets = np.flatnonzero(dmask)
    dcol = -np.ones(g["n_f"], dtype=np.int64)
    dcol[dir_facets] = np.arange(dir_facets.size)
    rows, cols, vals, brows, bcols, bvals = [], [], [], [], [], []
    for f in range(g["n_f"]):
        n = normal[f]
        c0 = int(cells[f, 0])
        d0 = abs(float(np.dot(centre[f] - xc[c0], n)))
        k0 = float(n @ k[c0] @ n)
        if not is_bnd[f]:
            c1 = int(cells[f, 1])
            d1 = abs(float(np.dot(centre[f] - xc[c1], n)))
            k1 = float(n @ k[c1] @ n)
            # impermeable cell (k = 0, e.g. intact rock salt): no connection; the
            # expression for k > 0 is the previous one, unchanged
            t = 0.0 if k0 == 0.0 or k1 == 0.0 else area[f] / (d0 / k0 + d1 / k1)
            rows += [f, f]
            cols += [c0, c1]
            vals += [t, -t]
        elif dmask[f]:
            t = area[f] * k0 / d0
            rows.append(f)
            cols.append(c0)
            vals.append(t)
            brows.append(f)
            bcols.append(int(dcol[f]))
            bvals.append(-t)
    T = sp.csr_matrix((vals, (rows, cols)), shape=(g["n_f"], g["n_c"]))
    Tb = sp.csr_matrix((bvals, (brows, bcols)), shape=(g["n_f"], dir_facets.size))
    return MPFATransmissibility(T, Tb, dir_facets, cells, centre, area, normal)


def divergence(op: MPFATransmissibility, n_cells: int) -> sp.csr_matrix:
    """(n_cells × n_facets) signed incidence: +1 for c₀ (outflow), −1 for c₁."""
    n_f = op.cells.shape[0]
    r0 = op.cells[:, 0]
    inner = op.cells[:, 1] >= 0
    rows = np.concatenate([r0, op.cells[inner, 1]])
    cols = np.concatenate([np.arange(n_f), np.flatnonzero(inner)])
    vals = np.concatenate([np.ones(n_f), -np.ones(int(inner.sum()))])
    return sp.csr_matrix((vals, (rows, cols)), shape=(n_cells, n_f))


# ============================================================================== faults
@dataclass
class FaultSlots:
    """Fault facets as two-sided internal boundaries of the MPFA local systems.

    Each fault facet f (local facet index) carries a fault cell i (extended column n_c + i).
    Its two sides are separate sub-faces. On side K the continuity potential Φ̄_K,f is
    coupled to the fault potential by the normal conductance per unit area t⊥ [K/length]:
    q_K,f = t⊥ |A_K,f| (Φ̄_K,f − Φ_i), with Φ̄_K,f = Φ_i for t⊥ = ∞."""

    facet_cell: dict[int, int]
    """Fault facet → fault cell index i."""
    t_perp: np.ndarray
    """(n_fault_cells,) normal conductance per unit area (np.inf: no resistance)."""
    side1_row: dict[int, int]
    """Fault cell i → row of the exchange flux of side 1 (cells[f, 1] → fault)."""
    n_rows: int
    """Total rows: the facets, then the side-1 exchange rows."""


def fault_vertices(g: dict[str, Any], slots: FaultSlots) -> np.ndarray:
    """Vertices of the fault facets: the interaction regions that depend on t⊥."""
    vs = [g["f2v"].links(f) for f in slots.facet_cell]
    return np.unique(np.concatenate(vs)).astype(np.int64) if vs else np.zeros(0, dtype=np.int64)


def mpfa_fault_entries(
    g: dict[str, Any],
    xc: np.ndarray,
    k: np.ndarray,
    dirichlet: np.ndarray,
    slots: FaultSlots,
    vertices: np.ndarray,
) -> tuple[sp.csr_matrix, sp.csr_matrix]:
    """MPFA-O coefficients of the interaction regions around ``vertices`` with fault facets as
    two-sided internal boundaries.

    Returns (T, T_b): T has ``slots.n_rows`` rows and n_c + n_fault columns (matrix cells,
    then fault cells); the row of a fault facet f is the exchange flux from cells[f, 0] into
    its fault cell, the row ``slots.side1_row[i]`` the one from cells[f, 1]; other rows are
    facet fluxes oriented c₀ → c₁ as in :func:`mpfa_transmissibility`."""
    tdim = g["tdim"]
    cells, centre, area, normal, verts = _facet_data(g, xc)
    n_c = g["n_c"]
    n_fc = slots.t_perp.size
    is_bnd = cells[:, 1] < 0
    dmask = np.asarray(dirichlet, dtype=bool) & is_bnd
    dir_facets = np.flatnonzero(dmask)
    dcol = -np.ones(g["n_f"], dtype=np.int64)
    dcol[dir_facets] = np.arange(dir_facets.size)
    c2f = g["c2f"]
    fc = slots.facet_cell
    rows: list[int] = []
    cols: list[int] = []
    vals: list[float] = []
    brows: list[int] = []
    bcols: list[int] = []
    bvals: list[float] = []
    for v in vertices:
        v = int(v)
        cv = [int(c) for c in g["v2c"].links(v)]
        fv = [int(f) for f in g["v2f"].links(v)]
        # columns: region cells, then the fault cells of fault facets at v
        colz = list(cv) + sorted({n_c + fc[f] for f in fv if f in fc})
        lc = {c: j for j, c in enumerate(colz)}
        # slots: shared facets (f, -1) and fault sides (f, K); unknown or known
        unknown: list[tuple[int, int]] = []
        known_d: list[int] = []  # Dirichlet facets
        for f in fv:
            if f in fc:
                for kc in cells[f]:
                    if kc >= 0 and np.isfinite(slots.t_perp[fc[f]]):
                        unknown.append((f, int(kc)))
            elif dmask[f]:
                known_d.append(f)
            else:
                unknown.append((f, -1))
        lu = {s: j for j, s in enumerate(unknown)}
        lk = {f: j for j, f in enumerate(known_d)}
        nu, nk, nc = len(unknown), len(known_d), len(colz)
        fset = set(fv)
        qrows: dict[tuple[int, int], tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        sub_area: dict[int, float] = {}
        for kc in cv:
            subs = [int(f) for f in c2f.links(kc) if int(f) in fset]
            if len(subs) != tdim:
                raise ValueError(f"MPFA: cell {kc} has {len(subs)} facets at vertex {v}")
            gmat = np.linalg.inv(centre[subs] - xc[kc])
            for f in subs:
                sgn = 1.0 if cells[f, 0] == kc else -1.0
                svec = _subface_vector(g, f, v, verts, centre, normal, area)
                sub_area[f] = float(np.linalg.norm(svec))
                r = -((sgn * svec) @ k[kc] @ gmat)
                a, b, c = np.zeros(nu), np.zeros(nk), np.zeros(nc)
                for j, fs in enumerate(subs):
                    if fs in fc:
                        slot = (fs, kc)
                        if slot in lu:
                            a[lu[slot]] += r[j]
                        else:  # t⊥ = ∞: the fault potential itself
                            c[lc[n_c + fc[fs]]] += r[j]
                    elif fs in lk:
                        b[lk[fs]] += r[j]
                    else:
                        a[lu[(fs, -1)]] += r[j]
                c[lc[kc]] -= r.sum()
                qrows[(kc, f)] = (a, b, c)
        eu, ed, ec = np.zeros((nu, nu)), np.zeros((nu, nk)), np.zeros((nu, nc))
        for i, (f, side) in enumerate(unknown):
            if side < 0:  # flux continuity, or zero flux on a closed boundary
                for kc in cells[f]:
                    if kc < 0:
                        continue
                    a, b, c = qrows[(int(kc), f)]
                    eu[i] += a
                    ed[i] += b
                    ec[i] += c
            else:  # q_K,f − t⊥ |A| (Φ̄ − Φ_fault) = 0
                a, b, c = qrows[(side, f)]
                tp = slots.t_perp[fc[f]] * sub_area[f]
                eu[i] += a
                ed[i] += b
                ec[i] += c
                eu[i, i] -= tp
                ec[i, lc[n_c + fc[f]]] += tp
        if nu:
            sol_d = -np.linalg.solve(eu, ed)
            sol_c = -np.linalg.solve(eu, ec)
        else:
            sol_d, sol_c = np.zeros((0, nk)), np.zeros((0, nc))
        for f in fv:
            if is_bnd[f] and not dmask[f]:
                continue  # closed boundary sub-face
            if f in fc:
                outs = [(int(cells[f, 0]), f)]
                if cells[f, 1] >= 0:
                    outs.append((int(cells[f, 1]), slots.side1_row[fc[f]]))
            else:
                outs = [(int(cells[f, 0]), f)]
            for kc, row in outs:
                a, b, c = qrows[(kc, f)]
                coef_c = c + a @ sol_c
                coef_d = b + a @ sol_d
                for j, col in enumerate(colz):
                    if coef_c[j] != 0.0:
                        rows.append(row)
                        cols.append(col)
                        vals.append(float(coef_c[j]))
                for j, fk in enumerate(known_d):
                    if coef_d[j] != 0.0:
                        brows.append(row)
                        bcols.append(int(dcol[fk]))
                        bvals.append(float(coef_d[j]))
    T = sp.csr_matrix((vals, (rows, cols)), shape=(slots.n_rows, n_c + n_fc))
    Tb = sp.csr_matrix((bvals, (brows, bcols)), shape=(slots.n_rows, dir_facets.size))
    T.sum_duplicates()
    Tb.sum_duplicates()
    return T, Tb


def region_vertices_of_owned(g: dict[str, Any]) -> np.ndarray:
    n_own = g["n_owned_cells"]
    return np.unique(
        np.concatenate([g["c2v"].links(c) for c in range(n_own)]) if n_own else np.zeros(0)
    ).astype(np.int64)
