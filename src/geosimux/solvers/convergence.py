"""Per-block Newton convergence (spec 01 §G.6): never a single combined norm.

A combined norm is dominated by whichever block has the largest natural scale (usually the
momentum residual in newtons) and can declare convergence while the thermal residual is
still large. The FEM layer evaluates these norms on PETSc sub-vectors inside a custom
SNES convergence test; the decision logic lives here so it is testable.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass


@dataclass(frozen=True)
class BlockTolerance:
    rtol: float = 1e-8
    atol: float = 1e-10
    stol: float = 1e-10


@dataclass(frozen=True)
class BlockNorms:
    """Norms for one field block at the current Newton iterate."""

    residual: float
    residual_initial: float
    update: float
    solution: float


def block_converged(norms: BlockNorms, tol: BlockTolerance) -> bool:
    """``‖R‖ ≤ rtol‖R⁰‖ + atol`` **and** ``‖δx‖ ≤ stol‖x‖`` (or the update is exactly zero)."""
    residual_ok = norms.residual <= tol.rtol * norms.residual_initial + tol.atol
    update_ok = norms.update <= tol.stol * norms.solution or norms.update == 0.0
    return residual_ok and update_ok


def all_blocks_converged(
    norms: Mapping[str, BlockNorms], tolerances: Mapping[str, BlockTolerance]
) -> tuple[bool, dict[str, bool]]:
    """Convergence of every block, and the per-block verdicts for diagnostics."""
    missing = set(norms) - set(tolerances)
    if missing:
        raise KeyError(f"no tolerance for blocks {sorted(missing)}")
    verdicts = {name: block_converged(n, tolerances[name]) for name, n in norms.items()}
    return all(verdicts.values()), verdicts
