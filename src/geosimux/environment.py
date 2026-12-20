"""``geosimux-check-env``: verify the FEniCSx toolchain and run end-to-end smoke tests.

Checks, in order:

1. Report Python and pure-Python dependency versions (installation enforces Python ≥ 3.12).
2. Pinned FEniCSx versions: DOLFINx 0.11.x, Basix 0.11.x, FFCx 0.11.x, UFL 2026.1.x
   (from the DOLFINx 0.11.0 ``pyproject.toml``); petsc4py present with a **real, double**
   scalar type; a parallel direct solver (MUMPS preferred, SuperLU_dist accepted:); Gmsh 4.15.x;
   ADIOS2/VTX availability (XDMF fallback).
3. Smoke tests that exercise every DOLFINx API the scaffold relies on:
   Gmsh → ``dolfinx.io.gmsh.model_to_mesh``; mixed P2–P1–P1 space; quadrature space;
   a linear-elastic patch test through ``fem.petsc.LinearProblem``; a nonlinear problem
   through ``fem.petsc.NonlinearProblem`` (SNES); file output.

The FEniCSx-dependent code in this file was written against the DOLFINx 0.11 documentation but
could not be executed where it was authored (no FEniCSx available there). Running this command
is therefore the first acceptance test of the scaffold.
"""

from __future__ import annotations

import argparse
import tempfile
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, cast

import numpy as np

from geosimux.core.provenance import collect_versions

PINS = {"dolfinx": "0.11.", "basix": "0.11.", "ffcx": "0.11.", "ufl": "2026.1.", "gmsh": "4.15."}


class CheckFailed(Exception):
    pass


# ----------------------------------------------------------------------------- smoke tests
def smoke_gmsh_mesh() -> dict[str, Any]:
    """Gmsh rectangle with named boundaries → DOLFINx mesh with facet tags."""
    from mpi4py import MPI

    from geosimux.config.schema import RectangleGeometry
    from geosimux.geometry.meshes import build_mesh

    geo = RectangleGeometry(generator="rectangle", width=1.0, height=2.0, mesh_size=0.25)
    bundle = build_mesh(geo, MPI.COMM_WORLD)
    n_cells = bundle.mesh.topology.index_map(2).size_local
    counts = {name: len(bundle.facet_tags.find(tag)) for name, tag in bundle.boundaries.items()}
    if n_cells == 0 or (MPI.COMM_WORLD.size == 1 and min(counts.values()) == 0):
        raise CheckFailed(f"empty mesh or untagged boundary: cells={n_cells}, facets={counts}")
    return {"cells": n_cells, "boundary_facets": counts}


def smoke_spaces() -> dict[str, Any]:
    """Mixed P2–P1–P1 space and a (4,)-valued quadrature space of degree 2."""
    from dolfinx import mesh
    from mpi4py import MPI

    from geosimux.fem.spaces import (
        create_quadrature_space,
        create_thm_spaces,
        quadrature_points_per_cell,
    )

    msh = mesh.create_rectangle(
        MPI.COMM_WORLD,
        [np.array([0.0, 0.0]), np.array([1.0, 1.0])],
        [4, 4],
        cell_type=mesh.CellType.triangle,
    )
    spaces = create_thm_spaces(msh, ("M", "H", "T"))
    q_space = create_quadrature_space(msh, (4,), 2)
    nq = quadrature_points_per_cell(msh, 2)
    n_cells = msh.topology.index_map(2).size_local
    q_owned = q_space.dofmap.index_map.size_local * q_space.dofmap.bs
    if q_owned != n_cells * nq * 4:
        raise CheckFailed(f"quadrature space size {q_owned} != cells*points*4 = {n_cells * nq * 4}")
    w_dofs = spaces.W.dofmap.index_map.size_global * spaces.W.dofmap.index_map_bs
    return {"mixed_global_dofs": int(w_dofs), "quadrature_points_per_cell": nq}


def smoke_patch_test() -> dict[str, Any]:
    """Plane-strain uniaxial tension: P2 must reproduce the linear exact field to round-off."""
    import basix.ufl
    import ufl
    from dolfinx import default_real_type, fem, mesh
    from dolfinx.fem.petsc import LinearProblem
    from mpi4py import MPI

    from geosimux.solvers.petsc_options import linear_direct_options

    E, nu, s0 = 10e9, 0.25, 1e6
    lam, mu = E * nu / ((1 + nu) * (1 - 2 * nu)), E / (2 * (1 + nu))
    msh = mesh.create_rectangle(
        MPI.COMM_WORLD,
        [np.array([0.0, 0.0]), np.array([1.0, 1.0])],
        [6, 6],
        cell_type=mesh.CellType.triangle,
    )
    fdim = msh.topology.dim - 1
    V = fem.functionspace(
        msh,
        basix.ufl.element(
            "Lagrange",
            msh.basix_cell(),
            2,
            shape=(2,),
            dtype=default_real_type,
        ),
    )
    left = mesh.locate_entities_boundary(msh, fdim, lambda x: np.isclose(x[0], 0.0))
    bottom = mesh.locate_entities_boundary(msh, fdim, lambda x: np.isclose(x[1], 0.0))
    right = mesh.locate_entities_boundary(msh, fdim, lambda x: np.isclose(x[0], 1.0))
    # a value of the mesh's real type; cast because the DOLFINx stubs expect a float
    zero = cast(float, default_real_type(0.0))
    bcs = [
        fem.dirichletbc(zero, fem.locate_dofs_topological(V.sub(0), fdim, left), V.sub(0)),
        fem.dirichletbc(zero, fem.locate_dofs_topological(V.sub(1), fdim, bottom), V.sub(1)),
    ]
    order = np.argsort(right)
    tags = mesh.meshtags(msh, fdim, right[order], np.full(len(right), 1, dtype=np.int32))
    ds = ufl.Measure("ds", domain=msh, subdomain_data=tags)
    u, v = ufl.TrialFunction(V), ufl.TestFunction(V)

    def sigma(w: Any) -> Any:
        eps = ufl.sym(ufl.grad(w))
        return lam * ufl.tr(eps) * ufl.Identity(2) + 2 * mu * eps

    traction = fem.Constant(msh, np.array([s0, 0.0], dtype=default_real_type))
    a = ufl.inner(sigma(u), ufl.sym(ufl.grad(v))) * ufl.dx
    L = ufl.dot(traction, v) * ds(1)
    problem = LinearProblem(
        a,
        L,
        bcs=bcs,
        petsc_options_prefix="geosimux_envcheck_patch_",
        petsc_options=linear_direct_options(),
    )
    uh = cast(Any, problem.solve())  # a single Function for a single-field problem
    exx, eyy = s0 * (1 - nu**2) / E, -s0 * nu * (1 + nu) / E
    exact = fem.Function(V)
    exact.interpolate(lambda x: np.vstack((exx * x[0], eyy * x[1])))
    err = float(np.max(np.abs(uh.x.array - exact.x.array))) if uh.x.array.size else 0.0
    err = MPI.COMM_WORLD.allreduce(err, op=MPI.MAX)
    if err > 1e-10 * max(abs(exx), abs(eyy)):
        raise CheckFailed(f"patch test error {err:.3e} m")
    return {"max_nodal_error_m": err, "uniaxial_strain": exx}


def smoke_nonlinear() -> dict[str, Any]:
    """−∇·((1+u²)∇u) = f with linear exact u: SNES via fem.petsc.NonlinearProblem must hit it."""
    import basix.ufl
    import ufl
    from dolfinx import default_real_type, fem, mesh
    from dolfinx.fem.petsc import NonlinearProblem
    from mpi4py import MPI

    from geosimux.solvers.petsc_options import direct_newton_options

    msh = mesh.create_rectangle(
        MPI.COMM_WORLD,
        [np.array([0.0, 0.0]), np.array([1.0, 1.0])],
        [8, 8],
        cell_type=mesh.CellType.triangle,
    )
    V = fem.functionspace(
        msh, basix.ufl.element("Lagrange", msh.basix_cell(), 1, dtype=default_real_type)
    )

    def exact_fn(x: np.ndarray) -> np.ndarray:
        return 1.0 + x[0] + 2.0 * x[1]

    u_ex = fem.Function(V)
    u_ex.interpolate(exact_fn)
    fdim = msh.topology.dim - 1
    facets = mesh.locate_entities_boundary(msh, fdim, lambda x: np.full(x.shape[1], True))
    bc = fem.dirichletbc(u_ex, fem.locate_dofs_topological(V, fdim, facets))
    uh = fem.Function(V)
    uh.x.array[:] = 1.0
    v = ufl.TestFunction(V)
    x = ufl.SpatialCoordinate(msh)
    ue = 1.0 + x[0] + 2.0 * x[1]
    f = -ufl.div((1 + ue**2) * ufl.grad(ue))
    F = ufl.inner((1 + uh**2) * ufl.grad(uh), ufl.grad(v)) * ufl.dx - f * v * ufl.dx
    problem = NonlinearProblem(
        F,
        uh,
        bcs=[bc],
        petsc_options_prefix="geosimux_envcheck_nl_",
        petsc_options=direct_newton_options(custom_convergence=False),
    )
    problem.solve()
    snes: Any = problem.solver
    reason = int(snes.getConvergedReason())
    iterations = int(snes.getIterationNumber())
    err = float(np.max(np.abs(uh.x.array - u_ex.x.array))) if uh.x.array.size else 0.0
    err = MPI.COMM_WORLD.allreduce(err, op=MPI.MAX)
    if reason <= 0 or err > 1e-9:
        raise CheckFailed(f"SNES reason {reason}, error {err:.3e}")
    return {"snes_reason": int(reason), "snes_iterations": int(iterations), "max_error": err}


def smoke_output() -> dict[str, Any]:
    """Write a P1 function with VTX (ADIOS2) if available, otherwise XDMF."""
    import basix.ufl
    from dolfinx import default_real_type, fem, io, mesh
    from mpi4py import MPI

    msh = mesh.create_unit_square(MPI.COMM_WORLD, 4, 4)
    V = fem.functionspace(
        msh, basix.ufl.element("Lagrange", msh.basix_cell(), 1, dtype=default_real_type)
    )
    f = fem.Function(V, name="probe")
    f.interpolate(lambda x: x[0] + x[1])
    with tempfile.TemporaryDirectory() as tmp:
        if hasattr(io, "VTXWriter"):
            try:
                writer = io.VTXWriter(msh.comm, Path(tmp) / "probe.bp", [f])
                writer.write(0.0)
                writer.close()
                return {"writer": "VTXWriter (ADIOS2)"}
            except RuntimeError:
                pass
        xdmf = io.XDMFFile(msh.comm, Path(tmp) / "probe.xdmf", "w")
        xdmf.write_mesh(msh)
        xdmf.write_function(f, 0.0)
        xdmf.close()
        return {"writer": "XDMFFile (VTX unavailable)"}


SMOKE_TESTS: dict[str, Callable[[], dict[str, Any]]] = {
    "gmsh_mesh": smoke_gmsh_mesh,
    "spaces": smoke_spaces,
    "patch_test": smoke_patch_test,
    "nonlinear_snes": smoke_nonlinear,
    "output": smoke_output,
}


# ----------------------------------------------------------------------------- version checks
def check_versions(strict: bool) -> list[str]:
    """Return a list of problems (fatal ones prefixed 'ERROR')."""
    problems: list[str] = []
    versions = collect_versions(include_fenicsx=True)
    for name, prefix in PINS.items():
        found = versions.get(name)
        if found is None:
            problems.append(f"ERROR {name} not importable")
        elif not str(found).startswith(prefix):
            level = "ERROR" if strict or name != "gmsh" else "WARN"
            problems.append(f"{level} {name} {found} does not match pin {prefix}x")
    try:
        from petsc4py import PETSc

        if np.dtype(PETSc.ScalarType) != np.float64:
            problems.append(
                f"ERROR PETSc scalar type is {np.dtype(PETSc.ScalarType)}, need real float64"
            )
        try:
            if not PETSc.Sys.hasExternalPackage("mumps"):
                if PETSc.Sys.hasExternalPackage("superlu_dist"):
                    problems.append("WARN PETSc has no MUMPS; SuperLU_dist is used instead")
                else:
                    problems.append("ERROR PETSc has neither MUMPS nor SuperLU_dist")
        except AttributeError:
            problems.append("WARN cannot query PETSc external packages; direct solver unverified")
    except ImportError:
        problems.append(
            "ERROR petsc4py not importable (on Windows use WSL2 or Docker; docs/INSTALL.md)"
        )
    return problems


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="geosimux-check-env", description=__doc__.split("\n")[0])
    parser.add_argument("--strict", action="store_true", help="treat any version mismatch as fatal")
    parser.add_argument("--skip-smoke", action="store_true", help="only check versions")
    args = parser.parse_args(argv)

    print("Geosimux environment check")
    for name, version in collect_versions(include_fenicsx=True).items():
        print(f"  {name:10s} {version}")
    problems = check_versions(args.strict)
    for p in problems:
        print(f"  {p}")
    fatal = [p for p in problems if p.startswith("ERROR")]
    gmsh_missing = any(p.startswith("ERROR gmsh") for p in fatal)
    blocking = [p for p in fatal if not p.startswith("ERROR gmsh")]
    if blocking:
        print(f"FAILED: {len(blocking)} environment error(s); smoke tests not run")
        return 1
    if args.skip_smoke:
        print("OK (versions only)" if not fatal else f"FAILED: {len(fatal)} environment error(s)")
        return 1 if fatal else 0
    failures = 0
    for name, test in SMOKE_TESTS.items():
        if name == "gmsh_mesh" and gmsh_missing:
            failures += 1
            print(f"  FAIL {name}: not run, gmsh is not importable")
            continue
        try:
            info = test()
            print(f"  PASS {name}: {info}")
        except Exception as exc:
            failures += 1
            print(f"  FAIL {name}: {type(exc).__name__}: {exc}")
    print(
        "OK"
        if failures == 0 and not fatal
        else f"FAILED: {failures} smoke test(s), {len(fatal)} environment error(s)"
    )
    return 1 if failures or fatal else 0


if __name__ == "__main__":
    raise SystemExit(main())
