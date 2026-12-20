"""Mapped structured meshes of axisymmetric cavities, built without Gmsh.

The meridian plane (r = x ≥ 0, z = y) between a cavity wall Γ_in(s) and an outer boundary
Γ_out(s), s ∈ [0, 1], is mapped from the unit square:

    x(s, ξ) = (1 − g(ξ)) Γ_in(s) + g(ξ) Γ_out(s),    g(ξ) = ξ^κ,

so that κ > 1 clusters cells at the wall. Both curves run counter-clockwise from the axis
below the cavity (s = 0) to the axis above it (s = 1). They are parametrised piecewise, by arc
length within matching segments. Each segment spans a whole number of grid columns, so
corners fall on grid lines:
- capsule: bottom cap ↔ bottom edge, cylinder ↔ side, top cap ↔ top edge;
- sphere: one segment.

Each grid square is split into four triangles around its centre (DOLFINx "crossed"
diagonal). Boundary facets are classified on the unit square **before** the map, so the tags
do not depend on geometric tolerances:
- ``wall`` (ξ = 0);
- ``axis`` (s = 0 or 1);
- the outer segments (ξ = 1): ``bottom``/``side``/``top`` for the box, ``outer`` for the sphere.

The wall is faceted (affine triangles). Cavity volumes are therefore evaluated on the mesh
(:func:`geosimux.coupling.cavern.wall_volume`), never from the analytic shape.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

Curve = Callable[[np.ndarray], np.ndarray]
"""Map s of shape (n,) in [0, 1] to points of shape (n, 2) (r, z)."""


@dataclass
class CavernMesh:
    """A mesh with its named boundary facets and the parameters of the cavity."""

    mesh: Any
    facets: dict[str, np.ndarray]
    info: dict[str, float]


def _polyline(points: Sequence[tuple[float, float]]) -> Curve:
    """Piecewise-linear curve through ``points``, by arc length."""
    pts = np.asarray(points, dtype=float)
    seg = np.hypot(*np.diff(pts, axis=0).T)
    cum = np.concatenate([[0.0], np.cumsum(seg)]) / seg.sum()

    def curve(s: np.ndarray) -> np.ndarray:
        return np.column_stack([np.interp(s, cum, pts[:, 0]), np.interp(s, cum, pts[:, 1])])

    return curve


def _arc(centre: tuple[float, float], radius: float, theta0: float, theta1: float) -> Curve:
    """Circular arc (r, z) = centre + radius (sin θ, −cos θ), θ from θ₀ to θ₁ (θ = 0 below)."""

    def curve(s: np.ndarray) -> np.ndarray:
        th = theta0 + (theta1 - theta0) * s
        return np.column_stack([centre[0] + radius * np.sin(th), centre[1] - radius * np.cos(th)])

    return curve


def _segmented(curves: Sequence[Curve], breaks: Sequence[float]) -> Curve:
    """Concatenate curves on s-intervals [breaks[i], breaks[i+1]]."""
    b = np.asarray(breaks, dtype=float)

    def curve(s: np.ndarray) -> np.ndarray:
        out = np.zeros((s.size, 2))
        for i, c in enumerate(curves):
            lo, hi = b[i], b[i + 1]
            last = i == len(curves) - 1
            sel = (s >= lo) & ((s <= hi) if last else (s < hi))
            if np.any(sel):
                out[sel] = c((s[sel] - lo) / (hi - lo))
        return out

    return curve


def mapped_cavity_mesh(
    comm: Any,
    inner: Curve,
    outer: Curve,
    n_s: int,
    n_xi: int,
    kappa: float,
    outer_segments: Sequence[tuple[str, float, float]],
) -> tuple[Any, dict[str, np.ndarray]]:
    """Map the crossed-triangle unit square; classify boundary facets first (module doc).

    ``outer_segments`` names s-intervals of the outer boundary ξ = 1.
    """
    from dolfinx import mesh

    msh = mesh.create_rectangle(
        comm,
        [np.array([0.0, 0.0]), np.array([1.0, 1.0])],
        [n_s, n_xi],
        cell_type=mesh.CellType.triangle,
        diagonal=mesh.DiagonalType.crossed,
    )
    fdim = msh.topology.dim - 1
    msh.topology.create_connectivity(fdim, msh.topology.dim)
    tol = 1e-12
    facets: dict[str, np.ndarray] = {
        "wall": mesh.locate_entities_boundary(msh, fdim, lambda x: np.abs(x[1]) < tol),
        "axis": mesh.locate_entities_boundary(
            msh, fdim, lambda x: (np.abs(x[0]) < tol) | (np.abs(x[0] - 1.0) < tol)
        ),
    }
    for name, lo, hi in outer_segments:
        facets[name] = mesh.locate_entities_boundary(
            msh,
            fdim,
            lambda x, lo=lo, hi=hi: (
                (np.abs(x[1] - 1.0) < tol) & (x[0] >= lo - tol) & (x[0] <= hi + tol)
            ),
        )
    x = msh.geometry.x
    s, xi = x[:, 0].copy(), x[:, 1].copy()
    g = xi**kappa
    pin, pout = inner(s), outer(s)
    x[:, 0] = (1.0 - g) * pin[:, 0] + g * pout[:, 0]
    x[:, 1] = (1.0 - g) * pin[:, 1] + g * pout[:, 1]
    x[np.abs(x[:, 0]) < 1e-12 * max(1.0, float(np.max(np.abs(x[:, 1])))), 0] = 0.0
    return msh, facets


def capsule_curves(
    radius: float,
    cylinder_height: float,
    box_radius: float,
    box_below: float,
    box_above: float,
    n_cap: int,
    n_cylinder: int,
) -> tuple[Curve, Curve, list[float], list[tuple[str, float, float]]]:
    """Wall and box curves of the capsule meridian, their s-breaks and the outer segments."""
    if n_cylinder <= 0:
        raise ValueError("use sphere_in_sphere for a spherical cavity")
    a, c = float(radius), 0.5 * float(cylinder_height)
    big_r, zb, zt = float(box_radius), -float(box_below), float(box_above)
    n_s = 2 * n_cap + n_cylinder
    b1, b2 = n_cap / n_s, (n_cap + n_cylinder) / n_s
    breaks = [0.0, b1, b2, 1.0]
    inner = _segmented(
        [
            _arc((0.0, -c), a, 0.0, 0.5 * math.pi),
            _polyline([(a, -c), (a, c)]),
            _arc((0.0, c), a, 0.5 * math.pi, math.pi),
        ],
        breaks,
    )
    outer = _segmented(
        [
            _polyline([(0.0, zb), (big_r, zb)]),
            _polyline([(big_r, zb), (big_r, zt)]),
            _polyline([(big_r, zt), (0.0, zt)]),
        ],
        breaks,
    )
    return inner, outer, breaks, [("bottom", 0.0, b1), ("side", b1, b2), ("top", b2, 1.0)]


def capsule_in_box(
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
) -> CavernMesh:
    """Capsule cavity (hemispherical caps), centre at z = 0, in the box r ≤ R, −below ≤ z ≤ above.

    The box sides are matched to the cavity segments: the bottom edge to the bottom cap
    (``n_cap`` columns), the side to the cylinder (``n_cylinder``) and the top edge to the top cap.
    """
    a, c = float(radius), 0.5 * float(cylinder_height)
    big_r, zb, zt = float(box_radius), -float(box_below), float(box_above)
    n_s = 2 * n_cap + n_cylinder
    inner, outer, _, segments = capsule_curves(
        radius, cylinder_height, box_radius, box_below, box_above, n_cap, n_cylinder
    )
    msh, facets = mapped_cavity_mesh(comm, inner, outer, n_s, n_xi, kappa, segments)
    info = {
        "radius": a,
        "cylinder_height": 2.0 * c,
        "volume_exact": math.pi * a * a * 2.0 * c + 4.0 / 3.0 * math.pi * a**3,
        "area_exact": 2.0 * math.pi * a * 2.0 * c + 4.0 * math.pi * a * a,
        "box_radius": big_r,
        "z_bottom": zb,
        "z_top": zt,
    }
    return CavernMesh(msh, facets, info)


def sphere_in_sphere(
    comm: Any, inner_radius: float, outer_radius: float, n_s: int, n_xi: int, kappa: float = 1.0
) -> CavernMesh:
    """Thick spherical shell a ≤ ρ ≤ b in the meridian half-plane (r ≥ 0)."""
    a, b = float(inner_radius), float(outer_radius)
    inner = _arc((0.0, 0.0), a, 0.0, math.pi)
    outer = _arc((0.0, 0.0), b, 0.0, math.pi)
    msh, facets = mapped_cavity_mesh(comm, inner, outer, n_s, n_xi, kappa, [("outer", 0.0, 1.0)])
    info = {
        "radius": a,
        "outer_radius": b,
        "volume_exact": 4.0 / 3.0 * math.pi * a**3,
        "area_exact": 4.0 * math.pi * a * a,
    }
    return CavernMesh(msh, facets, info)
