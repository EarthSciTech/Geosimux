"""Build DOLFINx meshes with named boundaries from geometry configuration.

2D geometries and 3D geometries with ``mesher: gmsh`` use
``dolfinx.io.gmsh.model_to_mesh(model, comm, rank, gdim=...)`` (renamed from ``gmshio`` in
DOLFINx 0.10), which returns a ``MeshData`` named tuple with ``mesh``, ``cell_tags``,
``facet_tags``, ``ridge_tags``, ``peak_tags`` and ``physical_groups``. 3D geometries with
``mesher: structured`` use the mapped-block meshes of :mod:`geosimux.geometry.structured`
and are tagged here by geometric predicates; they do not need Gmsh.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np

from geosimux.geometry.gmsh_models import (
    box_model,
    gmsh_session,
    quarter_annulus_model,
    rectangle_model,
    sphere_octant_model,
)

STRUCTURED_TOL = 1e-8
"""Relative tolerance for tagging boundary facets of structured meshes."""
CORE_FRACTION = 0.55
"""Core-cube size of the solid sphere O-grid, relative to the radius."""


@dataclass
class MeshBundle:
    mesh: Any
    cell_tags: Any
    facet_tags: Any
    boundaries: dict[str, int]
    regions: dict[str, int]


def build_mesh(geometry: Any, comm: Any = None) -> MeshBundle:
    """Mesh a geometry configuration (rank 0 generates, DOLFINx distributes)."""
    from mpi4py import MPI

    comm = comm or MPI.COMM_WORLD
    if getattr(geometry, "mesher", "gmsh") == "structured":
        return _structured_mesh(geometry, comm)
    from dolfinx.io import gmsh as gmshio

    with gmsh_session() as gmsh:
        tags = None
        if comm.rank == 0:
            if geometry.generator == "rectangle":
                tags = rectangle_model(
                    geometry.width,
                    geometry.height,
                    geometry.mesh_size,
                    geometry.refine_boundary,
                    geometry.refine_size,
                )
            elif geometry.generator == "quarter_annulus":
                tags = quarter_annulus_model(geometry.r_inner, geometry.r_outer, geometry.mesh_size)
            elif geometry.generator == "box":
                tags = box_model(
                    geometry.length_x, geometry.length_y, geometry.length_z, geometry.mesh_size
                )
            elif geometry.generator == "sphere_octant":
                tags = sphere_octant_model(geometry.radius, geometry.mesh_size, geometry.r_inner)
            else:
                raise ValueError(f"unknown generator {geometry.generator!r}")
        tags = comm.bcast(tags, root=0)
        data = gmshio.model_to_mesh(gmsh.model, comm, 0, gdim=geometry.dim)
    return MeshBundle(
        data.mesh, data.cell_tags, data.facet_tags, tags["boundaries"], tags["regions"]
    )


Predicate = Callable[[np.ndarray], np.ndarray]


def _plane(axis: int, value: float, tol: float) -> Predicate:
    return lambda x: np.abs(x[axis] - value) < tol


def _sphere(radius: float, tol: float) -> Predicate:
    return lambda x: np.abs(np.linalg.norm(x, axis=0) - radius) < tol


def _cells(length: float, size: float) -> int:
    return max(1, math.ceil(length / size - 1e-9))


def _structured_mesh(geometry: Any, comm: Any) -> MeshBundle:
    """Structured 3D mesh and predicate-based facet tags (boundary order as in Gmsh models)."""
    from dolfinx import mesh as dmesh

    from geosimux.geometry import structured as st

    h = geometry.mesh_size
    predicates: dict[str, Predicate] = {}
    if geometry.generator == "box":
        lengths = (geometry.length_x, geometry.length_y, geometry.length_z)
        msh = st.box(comm, lengths, [_cells(L, h) for L in lengths], cell=geometry.cell_type)
        tol = STRUCTURED_TOL * max(lengths)
        for d, axis in enumerate("xyz"):
            predicates[f"{axis}_min"] = _plane(d, 0.0, tol)
            predicates[f"{axis}_max"] = _plane(d, lengths[d], tol)
    elif geometry.generator == "sphere_octant":
        R, ri = geometry.radius, geometry.r_inner
        n_t = _cells(0.25 * math.pi * R, h)
        if ri is None:
            msh = st.sphere_octant(
                comm,
                R,
                n_t,
                _cells((1.0 - CORE_FRACTION) * R, h),
                cell=geometry.cell_type,
                core_fraction=CORE_FRACTION,
            )
        else:
            msh = st.spherical_shell_octant(
                comm, ri, R, _cells(R - ri, h), n_t, cell=geometry.cell_type
            )
        tol = STRUCTURED_TOL * R
        predicates["outer"] = _sphere(R, tol)
        for d, axis in enumerate("xyz"):
            predicates[f"symmetry_{axis}"] = _plane(d, 0.0, tol)
        if ri is not None:
            predicates["inner"] = _sphere(ri, tol)
    else:
        raise ValueError(f"no structured mesher for generator {geometry.generator!r}")
    facets = {tag: st.boundary_facets(msh, pred) for tag, pred in enumerate(predicates.values(), 1)}
    fdim = msh.topology.dim - 1
    indices = np.concatenate([f.astype(np.int32) for f in facets.values()])
    values = np.concatenate([np.full(len(f), t, dtype=np.int32) for t, f in facets.items()])
    order = np.argsort(indices, kind="stable")
    facet_tags = dmesh.meshtags(msh, fdim, indices[order], values[order])
    n_cells = msh.topology.index_map(msh.topology.dim).size_local
    cell_tags = dmesh.meshtags(
        msh, msh.topology.dim, np.arange(n_cells, dtype=np.int32), np.ones(n_cells, dtype=np.int32)
    )
    boundaries = {name: tag for tag, name in enumerate(predicates, 1)}
    return MeshBundle(msh, cell_tags, facet_tags, boundaries, {"domain": 1})
