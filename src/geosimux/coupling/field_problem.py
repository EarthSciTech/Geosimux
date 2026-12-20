"""Monolithic problem for the linear (L0) physics blocks: the verified core of P3–P4.

:class:`FieldProblem` assembles the residual Σ blocks, differentiates it with UFL for the
Jacobian (valid because every L0 block is linear in the fields), and solves each time step with
``dolfinx.fem.petsc.NonlinearProblem`` (DOLFINx 0.11, PETSc SNES). Fields are discretised as in
spec 01 §H.1: P2 displacement, P1 pressure, P1 temperature, in one mixed space when more than
one is active.

Linear solves. The L0 problems are linear, so one Newton step is exact. SNES runs as
``ksponly`` (one linearised solve) with a direct LU factorisation. The Jacobian and its
factorisation are reused across steps of equal Δt (``-snes_lag_jacobian -2`` is requested
whenever Δt changes, with lagging persisting across solves). After each solve the residual is
re-assembled and its ∞-norm per field is returned, so a non-converged linear solve cannot pass
silently.

The inelastic path (quadrature tangents, local updates inside the residual hook, per-block
convergence, commit/rollback of integration-point state) is planned and builds on
this class; nothing here assumes linearity except the solver options.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from geosimux.physics.base import FieldContext, FieldName, PhysicsBlock
from geosimux.solvers.petsc_options import linear_snes_options, prefix_for

FIELD_ORDER: tuple[FieldName, ...] = ("M", "H", "T")
DEFAULT_DEGREES: Mapping[FieldName, int] = {"M": 2, "H": 1, "T": 1}


@dataclass
class DirichletHandle:
    """A Dirichlet condition whose prescribed value can be changed between solves."""

    bc: Any
    values: Any

    def set(self, value: float | Callable[[np.ndarray], np.ndarray]) -> None:
        """Set a uniform value, or interpolate ``value(x)`` (x of shape (3, n))."""
        if callable(value):
            self.values.interpolate(value)
        else:
            self.values.x.array[:] = value
        self.values.x.scatter_forward()


@dataclass(frozen=True)
class SolveInfo:
    """Outcome of one :meth:`FieldProblem.solve`."""

    converged: bool
    snes_reason: int
    ksp_reason: int
    residual_inf: dict[str, float]


class FieldProblem:
    """Mixed P2/P1/P1 problem over the active fields, solved monolithically.

    Parameters
    ----------
    msh
        DOLFINx mesh.
    fields
        Active fields, a subset of ``("M", "H", "T")``, in any order.
    case_id
        Used for the PETSc options prefix (must be unique per live problem).
    degrees
        Polynomial degree per field (default P2/P1/P1, spec 01 §H.1).
    quadrature_degree
        Degree of the cell quadrature rule used by every form (``None``: UFL estimate).
    """

    def __init__(
        self,
        msh: Any,
        fields: Sequence[FieldName],
        case_id: str,
        *,
        degrees: Mapping[FieldName, int] | None = None,
        quadrature_degree: int | None = None,
    ) -> None:
        import basix.ufl
        import ufl
        from dolfinx import default_real_type, fem

        self.msh = msh
        self.fields: tuple[FieldName, ...] = tuple(f for f in FIELD_ORDER if f in fields)
        if not self.fields or set(fields) - set(FIELD_ORDER):
            raise ValueError(f"fields must be a non-empty subset of {FIELD_ORDER}, got {fields}")
        self.case_id = case_id
        deg = dict(DEFAULT_DEGREES) | dict(degrees or {})
        gdim = msh.geometry.dim
        elements = []
        for name in self.fields:
            shape = (gdim,) if name == "M" else None
            elements.append(
                basix.ufl.element(
                    "Lagrange", msh.basix_cell(), deg[name], shape=shape, dtype=default_real_type
                )
            )
        element = elements[0] if len(elements) == 1 else basix.ufl.mixed_element(elements)
        self.W = fem.functionspace(msh, element)
        self.index = {name: i for i, name in enumerate(self.fields)}
        self.w = fem.Function(self.W, name="state")
        self.w_n = fem.Function(self.W, name="state_n")
        self.dt = fem.Constant(msh, default_real_type(0.0))
        metadata = {} if quadrature_degree is None else {"quadrature_degree": quadrature_degree}
        self.dx = ufl.Measure("dx", domain=msh, metadata=metadata)
        test = ufl.TestFunction(self.W)
        if len(self.fields) == 1:
            trial, previous, tests = (self.w,), (self.w_n,), (test,)
        else:
            trial, previous, tests = ufl.split(self.w), ufl.split(self.w_n), ufl.split(test)
        self.ctx = FieldContext(
            trial=dict(zip(self.fields, trial, strict=True)),
            previous=dict(zip(self.fields, previous, strict=True)),
            test=dict(zip(self.fields, tests, strict=True)),
            quadrature={},
            dt=self.dt,
            measures={"dx": self.dx},
        )
        self.blocks: list[PhysicsBlock] = []
        self.bcs: list[Any] = []
        self._problem: Any = None
        self._residual_form: Any = None
        self._last_dt: float | None = None
        self.n_jacobian_rebuilds = 0
        """Number of Jacobian assemblies + factorisations requested (one per Δt change)."""
        self._dof_maps: dict[str, np.ndarray] = {}

    # ------------------------------------------------------------------ set-up
    def subspace(self, name: FieldName, component: int | None = None) -> Any:
        """Sub-space of ``W`` for a field (and vector component)."""
        space = self.W if len(self.fields) == 1 else self.W.sub(self.index[name])
        return space if component is None else space.sub(component)

    def add_block(self, block: PhysicsBlock) -> None:
        if self._problem is not None:
            raise RuntimeError("blocks must be added before the first solve")
        if block.field not in self.fields:
            raise ValueError(f"block field {block.field!r} is not active in {self.fields}")
        self.blocks.append(block)

    def add_dirichlet(
        self, name: FieldName, facets: np.ndarray, component: int | None = None
    ) -> DirichletHandle:
        """Dirichlet condition on ``facets`` for a field or one displacement component.

        The value starts at zero; change it with :meth:`DirichletHandle.set`.
        """
        from dolfinx import fem

        if self._problem is not None:
            raise RuntimeError("boundary conditions must be added before the first solve")
        sub = self.subspace(name, component)
        fdim = self.msh.topology.dim - 1
        if sub is self.W:  # a single scalar field: W is not a subspace and cannot be collapsed
            values = fem.Function(self.W)
            bc = fem.dirichletbc(values, fem.locate_dofs_topological(self.W, fdim, facets))
        else:
            collapsed, _ = sub.collapse()
            dofs = fem.locate_dofs_topological((sub, collapsed), fdim, facets)
            values = fem.Function(collapsed)
            bc = fem.dirichletbc(values, dofs, sub)
        self.bcs.append(bc)
        return DirichletHandle(bc, values)

    def _build(self) -> None:
        import ufl
        from dolfinx import fem
        from dolfinx.fem.petsc import NonlinearProblem

        if not self.blocks:
            raise RuntimeError("no physics blocks added")
        residual = sum(
            (b.residual(self.ctx) for b in self.blocks[1:]), self.blocks[0].residual(self.ctx)
        )
        jacobian = ufl.derivative(residual, self.w, ufl.TrialFunction(self.W))
        self._problem = NonlinearProblem(
            residual,
            self.w,
            bcs=self.bcs,
            J=jacobian,
            petsc_options_prefix=prefix_for(self.case_id),
            petsc_options=linear_snes_options(),
        )
        self._residual_form = fem.form(residual)

    # ------------------------------------------------------------------ solve
    def solve(self, dt: float) -> SolveInfo:
        """Solve one step of length ``dt`` from the committed state ``w_n``.

        The initial guess is the committed state; Dirichlet values must already be set.
        """
        if self._problem is None:
            self._build()
        snes = self._problem.solver
        dt_constant: Any = self.dt  # stubs type Constant.value as a float32 array
        dt_constant.value = dt
        if self._last_dt is None or not _same_dt(dt, self._last_dt):
            _request_jacobian_rebuild(snes, prefix_for(self.case_id))
            self.n_jacobian_rebuilds += 1
            self._last_dt = dt
        self.w.x.array[:] = self.w_n.x.array
        self.w.x.scatter_forward()
        self._problem.solve()
        self.w.x.scatter_forward()
        reason = int(snes.getConvergedReason())
        ksp_reason = int(snes.getKSP().getConvergedReason())
        res = self.residual_inf()
        return SolveInfo(reason > 0 and ksp_reason > 0, reason, ksp_reason, res)

    def residual_inf(self) -> dict[str, float]:
        """∞-norm of the assembled residual per field, Dirichlet rows excluded."""
        from dolfinx import fem
        from dolfinx.la import InsertMode

        vec = fem.assemble_vector(self._residual_form)
        vec.scatter_reverse(InsertMode.add)
        array = vec.array.copy()
        for bc in self.bcs:
            dofs, n_owned = bc.dof_indices()
            array[dofs[:n_owned]] = 0.0
        n_owned_dofs = self.W.dofmap.index_map.size_local * self.W.dofmap.index_map_bs
        out: dict[str, float] = {}
        for name in self.fields:
            idx = self.dof_map(name)
            idx = idx[idx < n_owned_dofs]
            local = float(np.max(np.abs(array[idx]))) if idx.size else 0.0
            out[name] = float(self.msh.comm.allreduce(local, op=_mpi_max()))
        return out

    def coupling_report(self, flags: Mapping[str, bool] | None = None) -> dict[str, Any]:
        """Coupling terms assembled by the blocks vs those spec 01 retains for these fields.

        ``assembled`` comes from the blocks themselves; ``not_assembled`` lists the terms that
        :func:`geosimux.coupling.terms.active_terms` would retain for the active fields but no
        L0 block implements yet (each is a documented limitation).
        """
        from geosimux.coupling.terms import COUPLING_TERMS, active_terms

        active = frozenset(self.fields)
        assembled = sorted({t for b in self.blocks for t in b.assembled_terms(active)})
        expected = [t.term_id for t in active_terms(set(active), dict(flags or {}))]
        names = {t.term_id: t.name for t in COUPLING_TERMS}
        return {
            "fields": list(self.fields),
            "assembled": [{"id": t, "name": names[t]} for t in assembled],
            "not_assembled": [{"id": t, "name": names[t]} for t in expected if t not in assembled],
        }

    def commit(self) -> None:
        """Accept the current solution as the state at the new time level."""
        self.w_n.x.array[:] = self.w.x.array
        self.w_n.x.scatter_forward()

    def dof_map(self, name: FieldName) -> np.ndarray:
        """Indices in ``W`` of the dofs of one field, in the order of its collapsed space."""
        if name not in self._dof_maps:
            if len(self.fields) == 1:
                n = len(self.w.x.array)
                self._dof_maps[name] = np.arange(n)
            else:
                _, sub_map = self.W.sub(self.index[name]).collapse()
                # DOLFINx 0.11 returns the map as a one-element list of arrays
                self._dof_maps[name] = np.asarray(sub_map).reshape(-1)
        return self._dof_maps[name]

    def values(self, name: FieldName, *, committed: bool = False) -> np.ndarray:
        """Dof values of one field (view order of :meth:`dof_map`), without collapsing."""
        source = self.w_n if committed else self.w
        return source.x.array[self.dof_map(name)]

    def field(self, name: FieldName, *, committed: bool = False) -> Any:
        """Collapsed copy of one field (current solution, or committed state)."""
        source = self.w_n if committed else self.w
        if len(self.fields) == 1:
            return source.copy()
        return source.sub(self.index[name]).collapse()

    def residual_vector(self) -> np.ndarray:
        """Assembled residual of the current solution, Dirichlet rows **included** (reactions)."""
        from dolfinx import fem
        from dolfinx.la import InsertMode

        if self._residual_form is None:
            self._build()
        vec = fem.assemble_vector(self._residual_form)
        vec.scatter_reverse(InsertMode.add)
        return vec.array.copy()


DT_REUSE_RTOL = 1e-10
"""Relative change of Δt below which the Jacobian and its factorisation are reused.

Uniform steps computed as differences of ``linspace`` points differ in the last bits; treating
them as a change of Δt forced a refactorisation at almost every step (fixed 2026-10-20). The
Jacobian then carries Δt with a relative error ≤ 1e-10, while the residual always uses the exact
Δt; for the linear (``ksponly``) solves this perturbs the step by O(1e-10) relative at most.
"""


def _same_dt(dt: float, previous: float) -> bool:
    return abs(dt - previous) <= DT_REUSE_RTOL * max(abs(dt), abs(previous))


def _request_jacobian_rebuild(snes: Any, prefix: str) -> None:
    """Rebuild the Jacobian and its factorisation at the next solve, then reuse them.

    ``-snes_lag_jacobian -2`` (and the preconditioner equivalent) with ``*_persists`` keeps the
    lagging across SNES solves. petsc4py 3.25 has no setter for these, so they are passed
    through the options database and removed again after ``setFromOptions``.
    """
    from petsc4py import PETSc

    opts = PETSc.Options()
    keys = {
        "snes_lag_jacobian": -2,
        "snes_lag_jacobian_persists": True,
        "snes_lag_preconditioner": -2,
        "snes_lag_preconditioner_persists": True,
    }
    for key, value in keys.items():
        opts.setValue(f"{prefix}{key}", value)
    snes.setFromOptions()
    for key in keys:
        opts.delValue(f"{prefix}{key}")


def _mpi_max() -> Any:
    from mpi4py import MPI

    return MPI.MAX
