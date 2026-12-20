"""Function spaces (spec 01 §H.1), written for DOLFINx 0.11.

Verified against the 0.11 documentation (2026-10-17): ``msh.basix_cell()``,
``basix.ufl.element(family, cell, degree, shape=..., dtype=...)``,
``basix.ufl.mixed_element([...])``, ``basix.ufl.quadrature_element(cell, value_shape=...,
scheme=..., degree=...)``, ``dolfinx.fem.functionspace(mesh, element)``.

Layout: one mixed space ``W`` = [P2 vector | P1 | P1] over the active processes, solved
monolithically. Quadrature spaces hold integration-point fields; their degree must equal the
``quadrature_degree`` used in every form's ``dx`` metadata (spec 01 §H.1).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

PROCESS_ORDER = ("M", "H", "T")


@dataclass
class THMSpaces:
    mesh: Any
    processes: tuple[str, ...]
    W: Any
    field_index: dict[str, int]
    quadrature_degree: int

    def subspace(self, field: str) -> Any:
        """Sub-space of ``W`` for one field (``W`` itself when only one process is active)."""
        if len(self.field_index) == 1:
            return self.W
        return self.W.sub(self.field_index[field])


def create_thm_spaces(
    msh: Any,
    processes: Sequence[str],
    *,
    u_degree: int = 2,
    p_degree: int = 1,
    T_degree: int = 1,
    quadrature_degree: int = 2,
) -> THMSpaces:
    """Mixed P2–P1–P1 space over the active processes (``"M"`` is mandatory)."""
    import basix.ufl
    from dolfinx import default_real_type, fem

    active = tuple(p for p in PROCESS_ORDER if p in processes)
    if "M" not in active:
        raise ValueError("process 'M' is mandatory")
    cell = msh.basix_cell()
    gdim = msh.geometry.dim
    elements: list[Any] = []
    index: dict[str, int] = {}
    for name in active:
        if name == "M":
            el = basix.ufl.element(
                "Lagrange", cell, u_degree, shape=(gdim,), dtype=default_real_type
            )
        else:
            degree = p_degree if name == "H" else T_degree
            el = basix.ufl.element("Lagrange", cell, degree, dtype=default_real_type)
        index[name] = len(elements)
        elements.append(el)
    element = elements[0] if len(elements) == 1 else basix.ufl.mixed_element(elements)
    return THMSpaces(msh, active, fem.functionspace(msh, element), index, quadrature_degree)


def create_quadrature_space(msh: Any, value_shape: tuple[int, ...], degree: int) -> Any:
    """Quadrature function space for integration-point data (e.g. ``(4,)`` Mandel tensors)."""
    import basix.ufl
    from dolfinx import fem

    element = basix.ufl.quadrature_element(
        msh.basix_cell(), value_shape=value_shape, scheme="default", degree=degree
    )
    return fem.functionspace(msh, element)


def quadrature_points_per_cell(msh: Any, degree: int) -> int:
    """Number of points of the default quadrature rule of ``degree`` on the mesh cell."""
    import basix

    points, _ = basix.make_quadrature(msh.basix_cell(), degree)
    return int(np.asarray(points).shape[0])
