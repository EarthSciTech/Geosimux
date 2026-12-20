"""Gmsh models for the 2D examples (docs/02 §8.2) and 3D geometries.

Requires the ``gmsh`` module (4.15). Each generator builds the model in the current Gmsh
session and returns the physical-group tags it created:
``{"regions": {name: tag}, "boundaries": {name: tag}}``. The 3D generators mesh tetrahedra,
except :func:`faulted_section_model` (hexahedra with a conforming fault surface);
the other hexahedral meshes come from :mod:`geosimux.geometry.structured`.
"""

from __future__ import annotations

import math
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any


@contextmanager
def gmsh_session(verbose: bool = False) -> Iterator[Any]:
    """Initialise Gmsh if needed; finalise on exit only if initialised here."""
    import gmsh

    started = not gmsh.isInitialized()
    if started:
        gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 1 if verbose else 0)
    try:
        yield gmsh
    finally:
        if started:
            gmsh.finalize()


def _classify(entities: list[tuple[int, int]], rule: Any) -> dict[str, list[int]]:
    """Group boundary entities by ``rule(x, y)`` (2D) or ``rule(x, y, z)`` (3D) of the centroid."""
    import gmsh

    groups: dict[str, list[int]] = {}
    for dim, tag in entities:
        x, y, z = gmsh.model.occ.getCenterOfMass(dim, tag)
        name = rule(x, y) if dim == 1 else rule(x, y, z)
        groups.setdefault(name, []).append(tag)
    return groups


def _finish_3d(
    volumes: list[int], groups: dict[str, list[int]], names: tuple[str, ...], mesh_size: float
) -> dict[str, dict[str, int]]:
    import gmsh

    missing = [n for n in names if n not in groups]
    if missing:
        raise RuntimeError(f"boundary classification found no surfaces for {missing}")
    tags: dict[str, dict[str, int]] = {"regions": {"domain": 1}, "boundaries": {}}
    gmsh.model.addPhysicalGroup(3, volumes, tag=1, name="domain")
    for i, name in enumerate(names, start=1):
        gmsh.model.addPhysicalGroup(2, groups[name], tag=i, name=name)
        tags["boundaries"][name] = i
    gmsh.option.setNumber("Mesh.CharacteristicLengthMax", mesh_size)
    gmsh.model.mesh.generate(3)
    return tags


def box_model(lx: float, ly: float, lz: float, mesh_size: float) -> dict[str, dict[str, int]]:
    """Box [0, lx]×[0, ly]×[0, lz], tetrahedra; boundaries x_min … z_max; region 'domain'."""
    import gmsh

    gmsh.model.add("box")
    volume = gmsh.model.occ.addBox(0.0, 0.0, 0.0, lx, ly, lz)
    gmsh.model.occ.synchronize()
    tol = 1e-8 * max(lx, ly, lz)

    def rule(x: float, y: float, z: float) -> str:
        for name, value, length in (("x", x, lx), ("y", y, ly), ("z", z, lz)):
            if abs(value) < tol:
                return f"{name}_min"
            if abs(value - length) < tol:
                return f"{name}_max"
        raise RuntimeError(f"unclassified box face at ({x}, {y}, {z})")

    groups = _classify(gmsh.model.getBoundary([(3, volume)], oriented=False), rule)
    names = ("x_min", "x_max", "y_min", "y_max", "z_min", "z_max")
    return _finish_3d([volume], groups, names, mesh_size)


def sphere_octant_model(
    radius: float, mesh_size: float, r_inner: float | None = None
) -> dict[str, dict[str, int]]:
    """Sphere octant x, y, z ≥ 0 (hollow if ``r_inner``), tetrahedra.

    Boundaries ``outer``, ``inner`` (hollow only), ``symmetry_x`` (x = 0), ``symmetry_y``,
    ``symmetry_z``; region 'domain'. Spherical faces are told apart by the distance of their
    centroid from the origin (√3/2 of their radius for an octant face).
    """
    import gmsh

    gmsh.model.add("sphere_octant")
    ball = [(3, gmsh.model.occ.addSphere(0.0, 0.0, 0.0, radius))]
    if r_inner is not None:
        ball, _ = gmsh.model.occ.cut(ball, [(3, gmsh.model.occ.addSphere(0.0, 0.0, 0.0, r_inner))])
    box = gmsh.model.occ.addBox(0.0, 0.0, 0.0, radius, radius, radius)
    octant, _ = gmsh.model.occ.intersect(ball, [(3, box)])
    gmsh.model.occ.synchronize()
    volumes = [tag for _, tag in octant]
    tol = 1e-8 * radius
    split = 0.5 * math.sqrt(3.0) / 2.0 * (radius + (r_inner or 0.0))

    def rule(x: float, y: float, z: float) -> str:
        for name, value in (("x", x), ("y", y), ("z", z)):
            if abs(value) < tol:
                return f"symmetry_{name}"
        if r_inner is None:
            return "outer"
        return "inner" if math.sqrt(x * x + y * y + z * z) < split else "outer"

    groups = _classify(gmsh.model.getBoundary(octant, oriented=False), rule)
    names: tuple[str, ...] = ("outer", "symmetry_x", "symmetry_y", "symmetry_z")
    names = names + (("inner",) if r_inner is not None else ())
    return _finish_3d(volumes, groups, names, mesh_size)


def rectangle_model(
    width: float,
    height: float,
    mesh_size: float,
    refine_boundary: str | None = None,
    refine_size: float | None = None,
) -> dict[str, dict[str, int]]:
    """Rectangle [0, W]×[0, H] with boundaries left/right/bottom/top and region 'domain'."""
    import gmsh

    gmsh.model.add("rectangle")
    surface = gmsh.model.occ.addRectangle(0.0, 0.0, 0.0, width, height)
    gmsh.model.occ.synchronize()
    tol = 1e-8 * max(width, height)

    def rule(x: float, y: float) -> str:
        if abs(x) < tol:
            return "left"
        if abs(x - width) < tol:
            return "right"
        if abs(y) < tol:
            return "bottom"
        return "top"

    groups = _classify(gmsh.model.getBoundary([(2, surface)], oriented=False), rule)
    tags = {"regions": {"domain": 1}, "boundaries": {}}
    gmsh.model.addPhysicalGroup(2, [surface], tag=1, name="domain")
    for i, name in enumerate(("left", "right", "bottom", "top"), start=1):
        gmsh.model.addPhysicalGroup(1, groups[name], tag=i, name=name)
        tags["boundaries"][name] = i
    gmsh.option.setNumber("Mesh.CharacteristicLengthMax", mesh_size)
    if refine_boundary is not None:
        if refine_size is None:
            raise ValueError("refine_size is required with refine_boundary")
        dist = gmsh.model.mesh.field.add("Distance")
        gmsh.model.mesh.field.setNumbers(dist, "CurvesList", groups[refine_boundary])
        thr = gmsh.model.mesh.field.add("Threshold")
        gmsh.model.mesh.field.setNumber(thr, "InField", dist)
        gmsh.model.mesh.field.setNumber(thr, "SizeMin", refine_size)
        gmsh.model.mesh.field.setNumber(thr, "SizeMax", mesh_size)
        gmsh.model.mesh.field.setNumber(thr, "DistMin", 2.0 * refine_size)
        gmsh.model.mesh.field.setNumber(thr, "DistMax", 0.25 * max(width, height))
        gmsh.model.mesh.field.setAsBackgroundMesh(thr)
    gmsh.model.mesh.generate(2)
    return tags


def quarter_annulus_model(
    r_inner: float, r_outer: float, mesh_size: float
) -> dict[str, dict[str, int]]:
    """Quarter annulus (Lamé); boundaries inner/outer/x_axis/y_axis; region 'domain'."""
    import gmsh

    gmsh.model.add("quarter_annulus")
    outer = gmsh.model.occ.addDisk(0.0, 0.0, 0.0, r_outer, r_outer)
    inner = gmsh.model.occ.addDisk(0.0, 0.0, 0.0, r_inner, r_inner)
    ring, _ = gmsh.model.occ.cut([(2, outer)], [(2, inner)])
    box = gmsh.model.occ.addRectangle(0.0, 0.0, 0.0, r_outer, r_outer)
    quarter, _ = gmsh.model.occ.intersect(ring, [(2, box)])
    gmsh.model.occ.synchronize()
    surface = quarter[0][1]
    tol = 1e-8 * r_outer
    mid = 0.5 * (r_inner + r_outer) * 2.0 * math.sqrt(2.0) / math.pi  # arc centroids lie at 0.9 r

    def rule(x: float, y: float) -> str:
        if abs(x) < tol:
            return "y_axis"
        if abs(y) < tol:
            return "x_axis"
        return "inner" if math.hypot(x, y) < mid else "outer"

    groups = _classify(gmsh.model.getBoundary([(2, surface)], oriented=False), rule)
    tags = {"regions": {"domain": 1}, "boundaries": {}}
    gmsh.model.addPhysicalGroup(2, [surface], tag=1, name="domain")
    for i, name in enumerate(("inner", "outer", "x_axis", "y_axis"), start=1):
        gmsh.model.addPhysicalGroup(1, groups[name], tag=i, name=name)
        tags["boundaries"][name] = i
    gmsh.option.setNumber("Mesh.CharacteristicLengthMax", mesh_size)
    gmsh.model.mesh.generate(2)
    return tags


def faulted_section_model(
    lx: float,
    ly: float,
    z_breaks: list[float],
    z_cells: list[int],
    fault: tuple[float, float, float],
    nx_left: int,
    nx_right: int,
    ny: int,
) -> dict[str, dict[str, int]]:
    """Section [0, lx]×[0, ly]×[z_0, z_end] cut by a fault dipping towards +x.

    ``fault`` = (x₀, z_ref, dip_deg): the trace is x_f(z) = x₀ − (z − z_ref) cot(dip). Each z
    segment gives two transfinite, recombined quadrilaterals (left and right of the trace),
    extruded in y with ``ny`` recombined layers: hexahedra, conforming across the fault.
    Region 'domain' (tag 1); boundaries are assigned by coordinates in the case file.
    """
    import gmsh

    x0, zr, dip = fault
    cot = 1.0 / math.tan(math.radians(dip))
    if len(z_cells) != len(z_breaks) - 1:
        raise ValueError("z_cells needs one entry per z segment")

    def xf(z: float) -> float:
        return x0 - (z - zr) * cot

    if not all(0.0 < xf(z) < lx for z in z_breaks):
        raise ValueError("the fault trace must stay inside 0 < x < lx")
    geo = gmsh.model.geo
    gmsh.model.add("faulted_section")
    pts = [
        (geo.addPoint(0.0, 0.0, z), geo.addPoint(xf(z), 0.0, z), geo.addPoint(lx, 0.0, z))
        for z in z_breaks
    ]
    h_left = [geo.addLine(a, b) for a, b, _ in pts]
    h_right = [geo.addLine(b, c) for _, b, c in pts]
    surfaces = []
    for k, nz in enumerate(z_cells):
        (aL, aF, aR), (bL, bF, bR) = pts[k], pts[k + 1]
        v_left, v_fault, v_right = geo.addLine(aL, bL), geo.addLine(aF, bF), geo.addLine(aR, bR)
        for line in (v_left, v_fault, v_right):
            geo.mesh.setTransfiniteCurve(line, nz + 1)
        left = geo.addPlaneSurface(
            [geo.addCurveLoop([h_left[k], v_fault, -h_left[k + 1], -v_left])]
        )
        right = geo.addPlaneSurface(
            [geo.addCurveLoop([h_right[k], v_right, -h_right[k + 1], -v_fault])]
        )
        surfaces += [left, right]
    for line in h_left:
        geo.mesh.setTransfiniteCurve(line, nx_left + 1)
    for line in h_right:
        geo.mesh.setTransfiniteCurve(line, nx_right + 1)
    for surf in surfaces:
        geo.mesh.setTransfiniteSurface(surf)
        geo.mesh.setRecombine(2, surf)
    out = geo.extrude([(2, t) for t in surfaces], 0.0, ly, 0.0, numElements=[ny], recombine=True)
    geo.removeAllDuplicates()  # one shared fault surface (conforming nodes)
    geo.synchronize()
    volumes = [tag for dim, tag in out if dim == 3]
    gmsh.model.addPhysicalGroup(3, volumes, tag=1, name="domain")
    gmsh.model.mesh.generate(3)
    gmsh.model.mesh.removeDuplicateNodes()
    return {"regions": {"domain": 1}, "boundaries": {}}
