"""Fixed-stress split for linear Biot poroelasticity: a comparison method only.

The monolithic Newton solver of :class:`~geosimux.coupling.thm_problem.THMProblem` is the
solver of Geosimux. This module is an independent, deliberately small implementation of the
fixed-stress sequential scheme (Settari & Mourits 1998; Kim, Tchelepi & Juanes 2011,
doi:10.1016/j.cma.2010.12.022; convergence analysis Mikelić & Wheeler 2013,
doi:10.1007/s10596-013-9393-8) used to compare against the monolithic solution (benchmark
B-41). It shares no form code with ``THMProblem``.

Per time step, iterate k = 0, 1, … until the pressure and displacement updates are small:

1. flow, with the volumetric strain rate frozen and the stabilisation β = α²/K_dr::

       (1/M + β)(p^{k+1} − p_n) ψ + Δt (k/μ) ∇p^{k+1}·∇ψ
           = −α ∇·(u^k − u_n) ψ + β (p^k − p_n) ψ + Δt q̄ terms

2. mechanics with the new pressure::

       (λ tr ε(u^{k+1}) I + 2G ε(u^{k+1})) : ε(v) − α p^{k+1} ∇·v = t̄·v

with K_dr = λ + 2G/d (d = 2 plane strain, 3 in 3D), the value for which the scheme is a
contraction (Mikelić & Wheeler 2013). Linear isotropic, homogeneous properties; Dirichlet
conditions (numbers or :class:`~geosimux.loading.waveforms.Waveform`) and compressive normal
loads only. Tension positive; p > 0 compression of the pore fluid.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from geosimux.loading.waveforms import Waveform


@dataclass
class SplitStepInfo:
    """Outcome of one fixed-stress step."""

    iterations: int
    converged: bool
    dp_history: list[float] = field(default_factory=list)
    wall_s: float = 0.0


class FixedStressPoroelasticity:
    """Linear plane-strain or 3D poroelasticity solved by the fixed-stress split.

    Parameters
    ----------
    msh
        DOLFINx mesh (2D: plane strain; 3D).
    K, G, alpha, biot_modulus, mobility
        Drained bulk and shear moduli [Pa], Biot coefficient [-], Biot modulus M [Pa],
        k/μ [m²/(Pa s)].
    degree_u, degree_p
        Lagrange degrees (Taylor–Hood P2/P1 by default).
    """

    def __init__(
        self,
        msh: Any,
        K: float,
        G: float,
        alpha: float,
        biot_modulus: float,
        mobility: float,
        degree_u: int = 2,
        degree_p: int = 1,
        quadrature_degree: int | None = None,
    ) -> None:
        import basix.ufl
        import ufl
        from dolfinx import default_real_type, fem

        self.msh = msh
        dim = msh.topology.dim
        self.dim = dim
        cell = msh.basix_cell()
        self.V = fem.functionspace(
            msh,
            basix.ufl.element("Lagrange", cell, degree_u, shape=(dim,), dtype=default_real_type),
        )
        self.Q = fem.functionspace(
            msh, basix.ufl.element("Lagrange", cell, degree_p, dtype=default_real_type)
        )
        self.u, self.u_n, self.u_k = (fem.Function(self.V) for _ in range(3))
        self.p, self.p_n, self.p_k = (fem.Function(self.Q) for _ in range(3))
        self.lmbda = K - 2.0 * G / 3.0
        self.G = G
        self.alpha = alpha
        self.K_dr = self.lmbda + 2.0 * G / dim
        self.beta = alpha**2 / self.K_dr
        self.dt: Any = fem.Constant(msh, default_real_type(1.0))
        self._real = default_real_type
        meta = {} if quadrature_degree is None else {"quadrature_degree": quadrature_degree}
        self.dx = ufl.Measure("dx", domain=msh, metadata=meta)
        self._facets: dict[str, np.ndarray] = {}
        self._bcs_u: list[tuple[Any, Any, float | Waveform]] = []
        self._bcs_p: list[tuple[Any, Any, float | Waveform]] = []
        self._loads: list[tuple[str, Any, float | Waveform]] = []
        self.storage = 1.0 / biot_modulus
        self.mobility = mobility
        self._built = False

    # ------------------------------------------------------------------ set-up
    def boundary(self, name: str, facets: np.ndarray) -> None:
        self._facets[name] = np.unique(np.asarray(facets, dtype=np.int32))

    def add_dirichlet_u(self, boundary: str, component: int, value: float | Waveform) -> None:
        from dolfinx import fem

        sub = self.V.sub(component)
        collapsed, _ = sub.collapse()
        dofs = fem.locate_dofs_topological((sub, collapsed), self.dim - 1, self._facets[boundary])
        g = fem.Function(collapsed)
        self._bcs_u.append((fem.dirichletbc(g, dofs, sub), g, value))

    def add_dirichlet_p(self, boundary: str, value: float | Waveform) -> None:
        from dolfinx import fem

        dofs = fem.locate_dofs_topological(self.Q, self.dim - 1, self._facets[boundary])
        g = fem.Function(self.Q)
        self._bcs_p.append((fem.dirichletbc(g, dofs), g, value))

    def add_normal_load(self, boundary: str, value: float | Waveform) -> None:
        """Compressive normal load σ_L > 0 (traction −σ_L n)."""
        from dolfinx import fem

        c = fem.Constant(self.msh, self._real(0.0))
        self._loads.append((boundary, c, value))

    # ------------------------------------------------------------------ forms
    def _build(self) -> None:
        import ufl
        from dolfinx.fem.petsc import LinearProblem

        from geosimux.solvers.petsc_options import default_lu_package

        tags = []
        ids = {}
        for k, (name, facets) in enumerate(self._facets.items()):
            ids[name] = k + 1
            tags.append((np.full(facets.size, k + 1, dtype=np.int32), facets))
        from dolfinx import mesh as dmesh

        if tags:
            values = np.concatenate([t[0] for t in tags])
            entities = np.concatenate([t[1] for t in tags])
            order = np.argsort(entities, kind="stable")
            entities, values = entities[order], values[order]
            # one tag per facet: keep the first (named boundaries may overlap only at corners)
            keep = (
                np.concatenate(([True], entities[1:] != entities[:-1]))
                if entities.size
                else entities.astype(bool)
            )
            mt = dmesh.meshtags(self.msh, self.dim - 1, entities[keep], values[keep])
        else:
            mt = None
        ds = ufl.Measure("ds", domain=self.msh, subdomain_data=mt)
        n = ufl.FacetNormal(self.msh)
        lu = {
            "ksp_type": "preonly",
            "pc_type": "lu",
            "pc_factor_mat_solver_type": default_lu_package(),
        }

        def eps(w: Any) -> Any:
            return ufl.sym(ufl.grad(w))

        du, v = ufl.TrialFunction(self.V), ufl.TestFunction(self.V)
        dp, q = ufl.TrialFunction(self.Q), ufl.TestFunction(self.Q)
        identity = ufl.Identity(self.dim)
        a_u = (
            ufl.inner(self.lmbda * ufl.tr(eps(du)) * identity + 2.0 * self.G * eps(du), eps(v))
            * self.dx
        )
        L_u = self.alpha * self.p * ufl.div(v) * self.dx
        for name, c, _ in self._loads:
            L_u = L_u - c * ufl.dot(n, v) * ds(ids[name])
        s, b, a = self.storage, self.beta, self.alpha
        a_p = (s + b) * dp * q * self.dx + self.dt * self.mobility * ufl.dot(
            ufl.grad(dp), ufl.grad(q)
        ) * self.dx
        L_p = (s * self.p_n + b * self.p_k - a * ufl.div(self.u_k - self.u_n)) * q * self.dx
        # β(p^{k+1} − p_n) on the left and β(p^k − p_n) on the right: the p_n terms cancel
        self._mech = LinearProblem(
            a_u,
            L_u,
            bcs=[bc for bc, _, _ in self._bcs_u],
            u=self.u,
            petsc_options=lu,
            petsc_options_prefix="fs_u_",
        )
        self._flow = LinearProblem(
            a_p,
            L_p,
            bcs=[bc for bc, _, _ in self._bcs_p],
            u=self.p,
            petsc_options=lu,
            petsc_options_prefix="fs_p_",
        )
        self._built = True

    def _set_time(self, t: float) -> None:
        for _, g, value in self._bcs_u + self._bcs_p:
            g.x.array[:] = value.value(t) if isinstance(value, Waveform) else float(value)
        for _, c, value in self._loads:
            c.value = value.value(t) if isinstance(value, Waveform) else float(value)

    # ------------------------------------------------------------------ stepping
    def step(
        self,
        t_np1: float,
        dt: float,
        rtol: float = 1e-12,
        scale_p: float = 1.0,
        max_iter: int = 500,
    ) -> SplitStepInfo:
        """One backward-Euler step by fixed-stress iterations from the committed state."""
        from mpi4py import MPI

        if not self._built:
            self._build()
        wall = time.perf_counter()
        self._set_time(t_np1)
        self.dt.value = dt
        self.u_k.x.array[:] = self.u_n.x.array
        self.p_k.x.array[:] = self.p_n.x.array
        comm = self.msh.comm
        info = SplitStepInfo(0, False)
        for k in range(1, max_iter + 1):
            self._flow.solve()
            self._mech.solve()
            dp = float(
                comm.allreduce(
                    np.max(np.abs(self.p.x.array - self.p_k.x.array), initial=0.0), op=MPI.MAX
                )
            )
            du = float(
                comm.allreduce(
                    np.max(np.abs(self.u.x.array - self.u_k.x.array), initial=0.0), op=MPI.MAX
                )
            )
            u_size = float(comm.allreduce(np.max(np.abs(self.u.x.array), initial=0.0), op=MPI.MAX))
            info.dp_history.append(dp / scale_p)
            self.u_k.x.array[:] = self.u.x.array
            self.p_k.x.array[:] = self.p.x.array
            info.iterations = k
            # both updates small; the first iteration only starts the exchange
            if k > 1 and dp <= rtol * scale_p and du <= rtol * max(u_size, 1e-300):
                info.converged = True
                break
        info.wall_s = time.perf_counter() - wall
        return info

    def commit(self) -> None:
        self.u_n.x.array[:] = self.u.x.array
        self.p_n.x.array[:] = self.p.x.array
