"""Krylov alternative to direct LU for large coupled problems (B-39).

GMRES on the monolithic Jacobian, preconditioned by a **multiplicative field split**
(block Gauss–Seidel over u, p, T) built from a preconditioning matrix P that equals the
Jacobian plus the **fixed-stress** stabilisation (α²/K_dr) δp ψ in the pressure block
(White, Castelletto & Tchelepi 2016, doi:10.1016/j.cma.2016.02.008; the fixed-stress split of
Kim, Tchelepi & Juanes 2011, doi:10.1016/j.cma.2010.12.022, used as a preconditioner, so the
system stays monolithic). Sub-solvers: smoothed-aggregation AMG (PETSc GAMG) for the
displacement block, ILU(0) (block Jacobi in parallel) for p and T.

With interfaces the displacement is split into the continuous part u_c (AMG),
the **active** jump and junction dofs (direct LU on a block whose size is proportional to Γ)
and the jump dofs held at zero off Γ (identity rows, Jacobi).

This is an evaluated option, not the default: it is verified against LU in B-39 and F-18 and
its iteration counts are reported, but no large-scale scalability is claimed.
"""

from __future__ import annotations

from typing import Any

import numpy as np

FIELD_PREFIX = {"M": "u", "H": "p", "T": "T"}
SPLIT_JUMP_ACTIVE = "j"
SPLIT_JUMP_INACTIVE = "z"


def split_sets(problem: Any) -> list[tuple[str, np.ndarray]]:
    """Owned local dof indices of each field-split block, in split order (u, j, z, p, T)."""
    sets: list[tuple[str, np.ndarray]] = [("u", np.asarray(problem._dof_index["M"]))]
    enriched = [f for f in problem.fields if f not in FIELD_PREFIX]
    if enriched:
        n_owned = problem.W.dofmap.index_map.size_local * problem.W.dofmap.index_map_bs
        all_j = np.concatenate([np.asarray(problem._dof_index[f]) for f in enriched])
        constrained = (
            np.unique(np.concatenate([np.asarray(c) for c in problem._enrichment_constrained]))
            if problem._enrichment_constrained
            else np.zeros(0, dtype=np.int64)
        )
        constrained = constrained[constrained < n_owned]
        inactive = np.isin(all_j, constrained)
        sets.append((SPLIT_JUMP_ACTIVE, np.sort(all_j[~inactive])))
        sets.append((SPLIT_JUMP_INACTIVE, np.sort(all_j[inactive])))
    for f in ("H", "T"):
        if f in problem.fields:
            sets.append((FIELD_PREFIX[f], np.asarray(problem._dof_index[f])))
    return sets


def fieldsplit_options(fields: tuple[str, ...], rtol: float = 1e-12) -> dict[str, Any]:
    """PETSc options for GMRES + multiplicative field split (prefixes relative to the SNES).

    ``fields``: field names ("M", "H", "T", jump fields "J…") or split names; with jump fields
    present, the split names u, j, z, p, T of :func:`split_sets` are used.
    """
    from geosimux.solvers.petsc_options import default_lu_package

    opts: dict[str, Any] = {
        "ksp_type": "fgmres",
        "ksp_rtol": rtol,
        "ksp_atol": 0.0,
        "ksp_max_it": 500,
        "ksp_gmres_restart": 200,
        "pc_type": "fieldsplit",
        "pc_fieldsplit_type": "multiplicative",
        # symmetric diagonal scaling: the blocks carry forces [N], fluid volumes [m³] and
        # energies [J] of very different magnitudes; unscaled, GMRES stagnated in the coupled
        # fracture-flow case of F-18
        "ksp_diagonal_scale": None,
        "ksp_diagonal_scale_fix": None,
    }
    names = [FIELD_PREFIX.get(f, f) for f in fields if f in FIELD_PREFIX]
    if any(f not in FIELD_PREFIX for f in fields):
        names[1:1] = [SPLIT_JUMP_ACTIVE, SPLIT_JUMP_INACTIVE]
    for name in names:
        opts[f"fieldsplit_{name}_ksp_type"] = "preonly"
        if name == "u":
            opts[f"fieldsplit_{name}_pc_type"] = "gamg"
            opts[f"fieldsplit_{name}_pc_gamg_type"] = "agg"
        elif name == SPLIT_JUMP_ACTIVE:
            opts[f"fieldsplit_{name}_pc_type"] = "lu"
            opts[f"fieldsplit_{name}_pc_factor_mat_solver_type"] = default_lu_package()
        elif name == SPLIT_JUMP_INACTIVE:
            opts[f"fieldsplit_{name}_pc_type"] = "jacobi"
        else:
            opts[f"fieldsplit_{name}_pc_type"] = "bjacobi"
            opts[f"fieldsplit_{name}_sub_pc_type"] = "ilu"
    return opts


def preconditioner_form(problem: Any, jacobian: Any) -> Any:
    """P = J + (α²/K_dr) δp ψ (fixed-stress term) in the pressure block."""
    import ufl

    if "H" not in problem.fields:
        return jacobian
    c = problem.coeff
    trial = ufl.TrialFunction(problem.W)
    test = ufl.TestFunction(problem.W)
    parts_t = ufl.split(trial)
    parts_v = ufl.split(test)
    i = problem.fields.index("H")
    bulk = c["bulk_modulus"]
    stab = c["alpha"] ** 2 / bulk * parts_t[i] * parts_v[i] * problem.kin.weight * problem.dx
    # fracture analogue ("fixed normal traction"): an aperture change b δp / k_n per unit
    # pressure on every conductive interface
    dS = getattr(problem, "_dS_measure", None)
    for k, iface in enumerate(problem.interfaces):
        if iface.hydraulics is None or dS is None:
            continue
        b = iface.law.biot
        stab += b**2 / iface.law.kn * parts_t[i]("+") * parts_v[i]("+") * dS(k + 1)
    return jacobian + stab


def attach_fieldsplit(problem: Any) -> None:
    """Give the KSP the index sets of the u, p, T blocks (after the SNES exists)."""
    from petsc4py import PETSc

    snes = problem._problem.solver
    pc = snes.getKSP().getPC()
    W = problem.W
    imap = W.dofmap.index_map
    bs = W.dofmap.index_map_bs
    offset = imap.local_range[0] * bs
    sets = []
    for name, local in split_sets(problem):
        indices: Any = np.asarray(local + offset, dtype=PETSc.IntType)
        is_ = PETSc.IS().createGeneral(indices, comm=W.mesh.comm)
        if name == "u":
            # rigid-body modes for the AMG of the displacement block: PCFieldSplit passes a
            # "nearnullspace" composed on the IS to the sub-matrix
            problem._u_nearnullspace = _rigid_body_modes(problem)
            is_.compose("nearnullspace", problem._u_nearnullspace)
        sets.append((name, is_))
    pc.setFieldSplitIS(*sets)
    snes.getKSP().setFromOptions()


def _rigid_body_modes(problem: Any) -> Any:
    """Orthonormal rigid-body modes of the u_c block, in the order of its field-split IS."""
    from petsc4py import PETSc

    sub = problem.W if len(problem.fields) == 1 else problem.W.sub(problem.index["M"])
    Vu, parent = sub.collapse() if sub is not problem.W else (problem.W, None)
    bs = Vu.dofmap.index_map_bs
    n_owned_w = problem.W.dofmap.index_map.size_local * problem.W.dofmap.index_map_bs
    parent_arr = np.arange(n_owned_w) if parent is None else np.asarray(parent, dtype=np.int64)
    keep = np.flatnonzero(parent_arr < n_owned_w)  # same filter and order as _dof_index["M"]
    x = Vu.tabulate_dof_coordinates()[keep // bs]
    comp = keep % bs
    gdim = bs
    modes = []
    for c in range(gdim):
        modes.append((comp == c).astype(float))
    if problem.settings.hypothesis == "axisymmetric":
        modes = [modes[1]]  # only the axial translation is a rigid-body mode in (r, z)
    elif gdim == 2:
        modes.append(np.where(comp == 0, -x[:, 1], x[:, 0]))
    else:
        X, Y, Z = x[:, 0], x[:, 1], x[:, 2]
        modes.append(np.where(comp == 0, -Y, np.where(comp == 1, X, 0.0)))
        modes.append(np.where(comp == 1, -Z, np.where(comp == 2, Y, 0.0)))
        modes.append(np.where(comp == 2, -X, np.where(comp == 0, Z, 0.0)))
    comm = problem.msh.comm
    vecs = []
    for m in modes:
        v = PETSc.Vec().createMPI((len(m), PETSc.DECIDE), comm=comm)
        v.setArray(m)
        vecs.append(v)
    # Gram–Schmidt (PETSc requires an orthonormal basis)
    for i, v in enumerate(vecs):
        for w in vecs[:i]:
            v.axpy(-v.dot(w), w)
        v.normalize()
    return PETSc.NullSpace().create(vectors=vecs, comm=comm)


def krylov_iterations(problem: Any) -> int:
    """Linear iterations of the last SNES solve."""
    return int(problem._problem.solver.getLinearSolveIterations())


class ReducedDirectSolver:
    """PETSc shell preconditioner: direct factorisation on the active dofs only.

    The Jacobian of a problem with interfaces contains jump dofs that are held at zero off Γ.
    Their rows and columns are zero apart from a unit diagonal, but they remain in the sparsity
    structure, which direct solvers analyse and fill. This context extracts A_aa = P[a, a] for
    the active dofs ``a`` (reusing the sub-matrix, so the symbolic analysis is reused between
    Newton iterations) and solves A_aa y_a = r_a with the given LU package. The inactive rows
    are identity rows: y_i = r_i. The result equals the full direct solve.

    Use: ``pc.setType("python"); pc.setPythonContext(ReducedDirectSolver(is_active, pkg))``.
    """

    def __init__(self, active: Any, lu_package: str, prefix: str = "") -> None:
        from petsc4py import PETSc

        self.active = active
        self.sub: Any = None
        self.ksp: Any = PETSc.KSP().create(active.getComm())
        self.ksp.setOptionsPrefix(prefix + "reduced_")
        self.ksp.setType("preonly")
        pc = self.ksp.getPC()
        pc.setType("lu")
        pc.setFactorSolverType(lu_package)
        self.ksp.setFromOptions()
        self.n_active = active.getSize()

    def setUp(self, pc: Any) -> None:
        _, P = pc.getOperators()
        self.sub = P.createSubMatrix(self.active, self.active, submat=self.sub)
        self.ksp.setOperators(self.sub)
        self.ksp.setUp()

    def apply(self, pc: Any, x: Any, y: Any) -> None:
        x.copy(y)  # inactive rows: identity
        xs = x.getSubVector(self.active)
        ys = y.getSubVector(self.active)
        self.ksp.solve(xs, ys)
        x.restoreSubVector(self.active, xs)
        y.restoreSubVector(self.active, ys)

    def destroy(self, pc: Any = None) -> None:
        """Collective: release the inner solver and the sub-matrix."""
        if self.ksp is not None:
            self.ksp.destroy()
            self.ksp = None
        if self.sub is not None:
            self.sub.destroy()
            self.sub = None
