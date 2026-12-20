"""PETSc option sets for :class:`dolfinx.fem.petsc.NonlinearProblem` (DOLFINx 0.11).

DOLFINx 0.10 deprecated ``dolfinx.nls.petsc.NewtonSolver``; 0.11 solves nonlinear problems
through ``dolfinx.fem.petsc.NonlinearProblem(F, u, petsc_options_prefix=..., petsc_options=...)``
backed by ``petsc4py.PETSc.SNES``. ``petsc_options_prefix`` is mandatory and must be identical
on all ranks. ``solve()`` does not raise on divergence: check
``problem.solver.getConvergedReason() > 0`` (verified against the 0.11 documentation and
Cahn–Hilliard demo, 2026-10-17).

This module returns plain dictionaries so that it can be imported and tested without PETSc.
"""

from __future__ import annotations

from typing import Any

PREFIX = "geosimux_"

LU_PREFERENCE = ("mumps", "superlu_dist")
"""Parallel direct solvers in order of preference (amended)."""


def _forced_lu() -> str | None:
    """``GEOSIMUX_LU_PACKAGE``, else the pre-rename ``THMC_LU_PACKAGE``."""
    import os

    return os.environ.get("GEOSIMUX_LU_PACKAGE") or os.environ.get("THMC_LU_PACKAGE")


def default_lu_package() -> str:
    """First package of :data:`LU_PREFERENCE` that the installed PETSc provides.

    MUMPS is the project default. SuperLU_dist is accepted when PETSc was built
    without MUMPS (for example without a Fortran compiler). Without petsc4py
    (core-only installs) the preferred package is returned, so option sets stay inspectable.
    Falls back to PETSc's own serial LU (``"petsc"``) only if neither is available.
    The environment variable ``GEOSIMUX_LU_PACKAGE`` (or its pre-rename name ``THMC_LU_PACKAGE``)
    forces a package.
    """

    try:
        from petsc4py import PETSc
    except ImportError:
        return _forced_lu() or LU_PREFERENCE[0]
    forced = _forced_lu()
    if forced:  # run-level override, e.g. superlu_dist where MUMPS hung (D9-OPA-L2bA)
        if not PETSc.Sys.hasExternalPackage(forced):
            raise RuntimeError(f"GEOSIMUX_LU_PACKAGE={forced!r} is not available in this PETSc")
        return forced
    for package in LU_PREFERENCE:
        if PETSc.Sys.hasExternalPackage(package):
            return package
    return "petsc"


def direct_newton_options(
    *, max_iterations: int = 12, custom_convergence: bool = True, monitor: bool = False
) -> dict[str, Any]:
    """Monolithic Newton with a direct LU (MUMPS by default).

    With ``custom_convergence=True`` (production) SNES's own tolerances are zeroed, because
    convergence is decided per block by :mod:`geosimux.solvers.convergence` through a
    convergence test installed on the SNES object. Without that test SNES
    would always stop at ``snes_max_it``; use ``custom_convergence=False`` for standard
    SNES tolerances (single-physics verification, environment checks).
    """
    options: dict[str, Any] = {
        "snes_type": "newtonls",
        "snes_linesearch_type": "none",
        "snes_max_it": max_iterations,
        "ksp_type": "preonly",
        "pc_type": "lu",
        "pc_factor_mat_solver_type": default_lu_package(),
        "ksp_error_if_not_converged": True,
    }
    if custom_convergence:
        options.update({"snes_rtol": 0.0, "snes_atol": 0.0, "snes_stol": 0.0})
    else:
        options.update({"snes_rtol": 1e-10, "snes_atol": 1e-12, "snes_stol": 1e-12})
    if monitor:
        options["snes_monitor"] = None
    return options


def linear_direct_options() -> dict[str, Any]:
    """Direct LU for linear verification problems (e.g. the environment patch test)."""
    return {
        "ksp_type": "preonly",
        "pc_type": "lu",
        "pc_factor_mat_solver_type": default_lu_package(),
    }


def linear_snes_options() -> dict[str, Any]:
    """One linearised solve per SNES call (``ksponly``) with direct LU, for linear (L0) problems.

    Exact for problems linear in the unknowns: the single Newton step from any initial guess
    is the solution. :class:`geosimux.coupling.field_problem.FieldProblem` re-assembles the
    residual after the step and reports it, so a failed factorisation cannot pass silently.
    """
    return {
        "snes_type": "ksponly",
        "ksp_type": "preonly",
        "pc_type": "lu",
        "pc_factor_mat_solver_type": default_lu_package(),
        "ksp_error_if_not_converged": True,
    }


def prefix_for(case_id: str) -> str:
    """Unique, PETSc-safe options prefix for a case."""
    safe = "".join(ch if ch.isalnum() else "_" for ch in case_id)
    return f"{PREFIX}{safe}_"
