"""Shared helpers of the FEM benchmarks (2D: :mod:`.fem_benchmarks`; 3D: :mod:`.fem_benchmarks_3d`).

All helpers are MPI-safe: reductions use ``COMM_WORLD`` and dof selections are restricted to
owned dofs.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from geosimux.verification import analytical as an

REPO_ROOT = Path(__file__).resolve().parents[3]
POROELASTIC_MATERIAL = REPO_ROOT / "configs" / "materials" / "synthetic_poroelastic.yaml"
MANDEL_REDUCED_ELEMENTS = 2000
"""Elements of the reduced 1D Mandel reference: O(h²) error ≈ 4e-7 p₀."""
GEOM_TOL = 1e-8
"""Absolute tolerance [m] for locating boundary facets on meshes of O(1 m) size."""


# ----------------------------------------------------------------------------- material
@dataclass(frozen=True)
class PoroElasticProperties:
    """Linear poroelastic constants derived from a material file (spec 01 A.3, A.6, B.1)."""

    K: float
    G: float
    alpha: float
    M: float
    mobility: float

    @property
    def constrained_modulus(self) -> float:
        return self.K + 4.0 * self.G / 3.0

    @property
    def undrained(self) -> dict[str, float]:
        return an.biot_undrained_parameters(self.K, self.G, self.alpha, self.M)

    @property
    def c_v(self) -> float:
        """Consolidation coefficient (spec 01 H.5)."""
        return an.consolidation_coefficient(
            self.mobility, self.M, self.alpha, self.constrained_modulus
        )


def poroelastic_properties(path: Path = POROELASTIC_MATERIAL) -> PoroElasticProperties:
    """Constants of the synthetic L0 verification material, with constant permeability k₀.

    1/M = φ₀/K_f + (α − φ₀)/K_s (spec 01 A.6); κ = k₀/μ_f0.
    """
    from geosimux.config.loader import load_material

    mat = load_material(path)
    if mat.poro is None or mat.fluid is None:
        raise ValueError(f"{path} has no poro/fluid block")
    K, G = mat.elastic.bulk_modulus, mat.elastic.shear_modulus
    alpha = mat.biot_alpha
    K_s = mat.poro.K_s if mat.poro.K_s is not None else K / (1.0 - alpha)
    phi = mat.poro.phi0
    inv_M = phi / mat.fluid.K_f + (alpha - phi) / K_s
    return PoroElasticProperties(
        K=K, G=G, alpha=alpha, M=1.0 / inv_M, mobility=mat.poro.permeability.k0 / mat.fluid.mu_f0
    )


# ----------------------------------------------------------------------------- helpers
def _comm() -> Any:
    from mpi4py import MPI

    return MPI.COMM_WORLD


def _orders(errors: Sequence[float]) -> list[float]:
    return [float(math.log2(errors[i] / errors[i + 1])) for i in range(len(errors) - 1)]


def _assemble_scalar(form: Any) -> float:
    from dolfinx import fem
    from mpi4py import MPI

    value = fem.assemble_scalar(fem.form(form))
    return float(_comm().allreduce(value, op=MPI.SUM))


def _owned_dofs_on(
    problem: Any, name: str, predicate: Callable[[np.ndarray], np.ndarray]
) -> tuple[np.ndarray, np.ndarray]:
    """Owned dofs of a field that satisfy ``predicate``.

    Returns indices into the field's collapsed vector and the dof coordinates.
    """
    sub = problem.subspace(name)
    V = sub if sub is problem.W else sub.collapse()[0]
    x = V.tabulate_dof_coordinates()
    n_owned = V.dofmap.index_map.size_local
    mask = predicate(x[:n_owned].T)
    idx = np.flatnonzero(mask)
    return idx, x[idx]


def _require_success(info: Any, where: str) -> None:
    if not info.converged:
        raise RuntimeError(
            f"{where}: linear solve failed (SNES {info.snes_reason}, KSP {info.ksp_reason})"
        )


def _time_grid(
    t_first: float, t_end: float, steps_per_decade: int, marks: Sequence[float]
) -> np.ndarray:
    """Piecewise-uniform grid: constant Δt within each decade [10^k t_first, 10^(k+1) t_first].

    The output ``marks`` are inserted; a grid point within a relative 1e-9 of a mark is replaced
    by the mark, so a mark that falls on the grid up to round-off does not create a spurious
    tiny step (and an extra Jacobian factorisation). A mark falls on the grid when
    ``steps_per_decade`` is chosen accordingly (e.g. a multiple of 9 for marks 5·10^k when
    t_first is a power of ten).
    """
    times = [0.0]
    start = t_first
    times.append(start)
    while start < t_end * (1 - 1e-12):
        stop = min(10.0 * start, t_end)
        seg = np.linspace(start, stop, steps_per_decade + 1)[1:]
        times.extend(seg.tolist())
        start = stop
    grid = np.asarray(times)
    mark_arr = np.asarray(marks, dtype=float)
    if mark_arr.size:
        near = np.abs(grid[:, None] - mark_arr[None, :]) <= 1e-9 * np.abs(mark_arr)[None, :]
        grid = grid[~near.any(axis=1)]
    return np.unique(np.concatenate([grid, mark_arr]))
