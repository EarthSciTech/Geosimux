"""Fault mechanics in :class:`~geosimux.coupling.flow_models.compositional_fv.TwoPhaseFV`
(Stage H).

Heaviside-enriched displacement u = u_c + Σ_k H_k u_J,k with separate u_J
blocks; the interface law loaded by the fault's own fluid (Bishop equivalent
pressure of the fault cells); mechanical aperture a_m = max(a_res, a₀ + J·N), its facet mean ā
(GLL nodes) entering the fault storage and the Darcy transmissibilities of the fault
connections.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import scipy.sparse as sp

from geosimux.fractures.geometry import InterfaceSpec
from geosimux.fractures.interface import InterfaceLaw


@dataclass(frozen=True)
class FaultMechanics:
    """Mechanical description of a :class:`~.fault_flow.Fault`."""

    interface: InterfaceSpec
    law: InterfaceLaw
    a_res: float
    hydraulic_ratio: float = 1.0

    def __post_init__(self) -> None:
        if self.a_res <= 0.0:
            raise ValueError("a_res must be positive")
        if not 0.0 < self.hydraulic_ratio <= 1.0:
            raise ValueError("hydraulic_ratio must lie in (0, 1]")


@dataclass
class _MechFault:
    k: int
    spec: FaultMechanics
    a0: float
    geometry: Any
    V: Any
    """The jump field's own space (a separate object, so that block boundary conditions are
    matched to the right block)."""
    uJ: Any
    H: Any
    N: Any
    states: dict[str, Any]
    mask_s: np.ndarray
    mask_v: np.ndarray
    support: np.ndarray
    cells_f: np.ndarray
    """Fault cells (submesh indices) of this fault."""
    nodes: list[np.ndarray] = field(default_factory=list)
    weights: list[np.ndarray] = field(default_factory=list)
    normals: list[np.ndarray] = field(default_factory=list)
    B: Any = None
    expr: dict[str, Any] = field(default_factory=dict)


class FaultMechanicsSystem:
    """Enrichment fields, interface states and the aperture map of the mechanical faults."""

    def __init__(self, fv: Any, Vu: Any, degree: int) -> None:
        import basix.ufl
        import ufl
        from dolfinx import default_real_type, fem, mesh

        from geosimux.coupling.thm_problem import _match_coordinates
        from geosimux.fractures.geometry import build_interface, fault_support_cells

        fs = fv.faults
        msh = fv.msh
        tdim = msh.topology.dim
        fdim, edim = tdim - 1, tdim - 2
        gdim = msh.geometry.dim
        self.fv, self.fs, self.Vu = fv, fs, Vu
        cell = msh.basix_cell()
        self.Vdv = fem.functionspace(
            msh,
            basix.ufl.element(
                "Lagrange", cell, degree, shape=(gdim,), discontinuous=True,
                dtype=default_real_type,
            ),
        )  # fmt: skip
        self.Vs = fem.functionspace(
            msh,
            basix.ufl.element(
                "Lagrange", cell, degree, discontinuous=True, dtype=default_real_type
            ),
        )
        self.dS = ufl.Measure(
            "dS",
            domain=msh,
            subdomain_data=fs.tags,
            metadata={"quadrature_rule": "GLL", "quadrature_degree": 2 * degree - 1},
        )
        self.faults: list[_MechFault] = []
        self._bcs: list[Any] = []
        vert_sets: list[set[tuple[float, ...]]] = []
        for k, f in enumerate(fs.faults):
            if f.mechanics is None:
                continue
            spec: FaultMechanics = f.mechanics
            geo = build_interface(msh, spec.interface)
            # build_interface leaves out ghost facets with one local cell (outer ghost edge)
            mine = np.sort(fs.pfacet[(fs.fault_id == k) & (fs.side[:, 1] >= 0)])
            if not np.array_equal(np.sort(np.asarray(geo.facets)), mine):
                raise ValueError(
                    f"fault {f.name!r}: the interface facets differ from the fault facets"
                )
            # no intersections between mechanical faults (no junction enrichment)
            mine32 = mine.astype(np.int32)
            xv = np.round(
                msh.geometry.x[mesh.entities_to_geometry(msh, fdim, mine32, False)].reshape(-1, 3),
                9,
            )
            vs = {tuple(r) for r in xv}
            if any(vs & other for other in vert_sets):
                raise NotImplementedError("intersecting mechanical faults")
            vert_sets.append(vs)
            VJ = fem.functionspace(msh, ("Lagrange", degree, (gdim,)))
            bs = VJ.dofmap.index_map_bs
            n_blocks = VJ.dofmap.index_map.size_local + VJ.dofmap.index_map.num_ghosts
            uJ = fem.Function(VJ, name=f"u_J_{f.name}")
            on_gamma = np.asarray(fem.locate_dofs_topological(VJ, fdim, geo.facets))
            tip = np.asarray(fem.locate_dofs_topological(VJ, edim, geo.tip_edges))
            free = np.setdiff1d(on_gamma, tip)
            constrained = np.setdiff1d(np.arange(n_blocks, dtype=np.int32), free).astype(np.int32)
            zero = fem.Function(VJ)
            self._bcs.append(fem.dirichletbc(zero, constrained))
            support = fault_support_cells(msh, geo)
            N = fem.Function(self.Vdv, name=f"N_{f.name}")
            N.interpolate(
                lambda x, s=spec: np.asarray(s.interface.normal(x), dtype=float)[:gdim],
                cells0=support,
            )
            N.x.scatter_forward()
            states = {
                "sp": fem.Function(self.Vdv, name=f"sp_{f.name}"),
                "t0": fem.Function(self.Vdv, name=f"t0_{f.name}"),
                "gd": fem.Function(self.Vs, name=f"gd_{f.name}"),
                "kappa": fem.Function(self.Vs, name=f"kappa_{f.name}"),
            }
            mask_v = np.zeros(n_blocks * bs, dtype=bool)
            for c in range(bs):
                mask_v[free * bs + c] = True
            x_free = VJ.tabulate_dof_coordinates()[free]
            n_s = self.Vs.dofmap.index_map.size_local + self.Vs.dofmap.index_map.num_ghosts
            cand = np.unique(np.asarray(self.Vs.dofmap.list)[support].reshape(-1))
            mask_s = np.zeros(n_s, dtype=bool)
            if len(cand):
                xs = self.Vs.tabulate_dof_coordinates()[cand]
                mask_s[cand[_match_coordinates(xs, x_free)]] = True
            mf = _MechFault(
                k, spec, float(f.aperture), geo, VJ, uJ, geo.heaviside, N, states, mask_s,
                mask_v, support, np.flatnonzero(fs.fault_id == k),
            )  # fmt: skip
            self._facet_nodes(mf)
            self.faults.append(mf)
        self.u_tot: Any = None

    # ------------------------------------------------------------------------- geometry
    def _facet_nodes(self, mf: _MechFault) -> None:
        """Q2 facet nodes of every fault cell, their GLL weights (normalised) and normals."""
        from dolfinx import mesh

        fv, fs, Vu = self.fv, self.fs, mf.V
        msh = fv.msh
        tdim = msh.topology.dim
        fdim = tdim - 1
        gdim = msh.geometry.dim
        msh.topology.create_connectivity(tdim, fdim)
        c2f = msh.topology.connectivity(tdim, fdim)
        layout = Vu.dofmap.dof_layout
        xdof = Vu.tabulate_dof_coordinates()
        for i in mf.cells_f:
            facet = int(fs.pfacet[i])
            c = int(fs.side[i, 0])
            lf = int(np.flatnonzero(c2f.links(c) == facet)[0])
            blocks = np.asarray(Vu.dofmap.cell_dofs(c))[layout.entity_closure_dofs(fdim, lf)]
            xv = msh.geometry.x[mesh.entities_to_geometry(msh, fdim, np.array([facet],
                                dtype=np.int32), False)[0]]  # fmt: skip
            xn = xdof[blocks]
            w = np.empty(blocks.size)
            for n_, x in enumerate(xn):
                if np.min(np.linalg.norm(xv - x, axis=1)) < 1e-9 * max(1.0, np.ptp(xv)):
                    w[n_] = 1.0
                elif tdim == 3 and np.linalg.norm(x - xv.mean(axis=0)) < 1e-9 * np.ptp(xv):
                    w[n_] = 16.0
                else:
                    w[n_] = 4.0
            w = w / w.sum()  # GLL: (1, 4, 1)/6 per direction
            nrm = np.asarray(mf.spec.interface.normal(xn.T), dtype=float)[:gdim].T
            mf.nodes.append(blocks)
            mf.weights.append(w)
            mf.normals.append(nrm)

    def update_apertures(self) -> None:
        """ā per fault cell (owned and ghost) from the u_J nodal values, and B = ∂ā/∂u_J."""
        fs = self.fs
        for mf in self.faults:
            bs = mf.V.dofmap.index_map_bs
            n_dofs = (mf.V.dofmap.index_map.size_local + mf.V.dofmap.index_map.num_ghosts) * bs
            u = mf.uJ.x.array.reshape(-1, bs)
            rows, cols, vals = [], [], []
            for m, i in enumerate(mf.cells_f):
                nodes, w, nrm = mf.nodes[m], mf.weights[m], mf.normals[m]
                g = np.einsum("nd,nd->n", u[nodes], nrm)
                arg = mf.a0 + g
                act = arg > mf.spec.a_res
                fs.a.x.array[fs.dof[i]] = float(np.sum(w * np.where(act, arg, mf.spec.a_res)))
                for n_ in np.flatnonzero(act):
                    for c in range(bs):
                        rows.append(int(i))
                        cols.append(int(nodes[n_]) * bs + c)
                        vals.append(w[n_] * nrm[n_, c])
            mf.B = sp.csr_matrix((vals, (rows, cols)), shape=(fs.n, n_dofs))

    # ------------------------------------------------------------------------- forms
    def aperture_ufl(self, mf: _MechFault) -> Any:
        import ufl

        return ufl.max_value(mf.spec.a_res, mf.a0 + ufl.dot(mf.uJ("+"), mf.N("+")))

    def total_displacement(self, u: Any) -> Any:
        out = u
        for mf in self.faults:
            out = out + mf.H * mf.uJ
        self.u_tot = out
        return out

    def interface_terms(self) -> list[Any]:
        """∫_Γk Δt_k · v_J dΓ for every mechanical fault."""
        import ufl

        from geosimux.fractures.interface import traction_ufl

        fs = self.fs
        out = []
        for mf in self.faults:
            v = ufl.TestFunction(mf.V)
            st = mf.states
            law = traction_ufl(
                mf.spec.law,
                mf.uJ("+"),
                mf.N("+"),
                st["sp"]("+"),
                st["gd"]("+"),
                st["kappa"]("+"),
                st["t0"]("+"),
                (fs.pi - fs.pi_0)("+"),
                self.fv.dt,
            )
            dt_k = law.t_total - st["t0"]("+")
            out.append(ufl.dot(dt_k, v("+")) * self.dS(mf.k + 1))
        return out

    # ------------------------------------------------------------------------- states
    def set_initial_traction(self, sigma0: Any, biot: float | None) -> None:
        """t′₀ = σ′₀ N at the free nodes of Γ.

        With α_f = b (every case) this is the reference. With an
        interface coefficient α_f different from the matrix one b (rock salt: b = 0, α_f = 1) the
        reference is t′₀ = σ′₀ N + (α_f π_f0 − b π_m0) N, for uniform
        initial equivalent pressures π_f0 of the fault and π_m0 of the matrix. The interface
        residual is written in increments of t′₀, so the shift fixes only the effective normal
        stress of the contact, opening and friction criteria, not the equilibrium."""
        gdim = self.fv.msh.geometry.dim
        for mf in self.faults:
            shift = 0.0
            if biot is not None and abs(mf.spec.law.biot - biot) > 1e-12:
                shift = mf.spec.law.biot * self._uniform_pressure("fault", mf.k) - biot * (
                    self._uniform_pressure("matrix", mf.k)
                )
            t0 = mf.states["t0"]
            nodes = np.flatnonzero(mf.mask_s)
            x3 = self._inside_coordinates(nodes)
            arr = t0.x.array.reshape(-1, gdim)
            if sigma0 is None:
                arr[nodes] = 0.0
            else:
                n = x3.shape[0]
                sig = (
                    np.asarray(sigma0(x3), dtype=float).reshape(n, 3, 3)
                    if callable(sigma0)
                    else np.broadcast_to(np.asarray(sigma0, dtype=float), (n, 3, 3)).copy()
                )
                N = np.asarray(mf.spec.interface.normal(x3.T), dtype=float)[:gdim].T
                arr[nodes] = np.einsum("nij,nj->ni", sig[:, :gdim, :gdim], N)
                if shift != 0.0:
                    arr[nodes] += shift * N
            t0.x.scatter_forward()
            for key in ("sp", "gd", "kappa"):
                mf.states[key].x.array[:] = 0.0

    def _uniform_pressure(self, which: str, k: int) -> float:
        """Initial equivalent pressure of fault k ("fault") or of the matrix ("matrix"),
        required uniform: a non-uniform initial pressure with α_f ≠ b is not handled."""
        from mpi4py import MPI

        comm = self.fv.msh.comm
        if which == "fault":
            fs = self.fs
            own = fs.dof[: fs.n_own][fs.fault_id[: fs.n_own] == k]
            vals = fs.pi_0.x.array[own]
        else:
            fv = self.fv
            own = fv.V0.dofmap.index_map.size_local
            if np.any(fv.s.x.array[:own] != 0.0):
                raise NotImplementedError("α_f ≠ b needs a liquid-saturated matrix initially")
            vals = fv.p.x.array[:own] + getattr(fv, "p_ref", 0.0)  # absolute
        lo = comm.allreduce(float(vals.min(initial=np.inf)), op=MPI.MIN)
        hi = comm.allreduce(float(vals.max(initial=-np.inf)), op=MPI.MAX)
        if not np.isfinite(lo) or hi - lo > 1e-12 * max(abs(hi), 1.0):
            raise NotImplementedError(
                f"α_f ≠ b needs a uniform initial {which} pressure (range {lo:g} to {hi:g} Pa)"
            )
        return 0.5 * (lo + hi)

    def _inside_coordinates(self, nodes: np.ndarray) -> np.ndarray:
        """Coordinates of DG nodes of the support cells, pulled 1e-9 of the way towards
        their cell centroid. A node on a material interface (e.g. the caprock base) then
        belongs to its own cell for a piecewise initial stress, whatever the round-off of the
        node coordinate (before, the side was decided by the last digit of z)."""
        from dolfinx import mesh

        V = self.Vdv
        msh = self.fv.msh
        tdim = msh.topology.dim
        n_cells = msh.topology.index_map(tdim).size_local + msh.topology.index_map(tdim).num_ghosts
        cell_of = np.full(V.dofmap.index_map.size_local + V.dofmap.index_map.num_ghosts, -1)
        for c in range(n_cells):
            cell_of[V.dofmap.cell_dofs(c)] = c
        x = V.tabulate_dof_coordinates()[nodes]
        cells = cell_of[nodes]
        mid = mesh.compute_midpoints(msh, tdim, cells.astype(np.int32))
        return x + 1e-9 * (mid - x)

    # ------------------------------------------------------------------------- tractions
    def _traction_forms(self, mf: _MechFault) -> dict[str, Any]:
        """Facet integrals of the return-map tractions against the fault-cell indicator
        ∫_f q dΓ, ∫_f σ′_N q dΓ, ∫_f τ_i q dΓ and ∫_f σ′_N0 q dΓ (GLL nodes)."""
        import ufl
        from dolfinx import fem

        from geosimux.fractures.interface import traction_ufl

        fs = self.fs
        st = mf.states
        law = traction_ufl(
            mf.spec.law, mf.uJ("+"), mf.N("+"), st["sp"]("+"), st["gd"]("+"),
            st["kappa"]("+"), st["t0"]("+"), 0.0, self.fv.dt,
        )  # fmt: skip
        q = ufl.TestFunction(fs.Q)
        dS = self.dS(mf.k + 1)
        em = [fs.emap]
        gdim = self.fv.msh.geometry.dim
        forms = {
            "area": fem.form(q("+") * dS, entity_maps=em),
            "sigma_n": fem.form(law.sigma_n * q("+") * dS, entity_maps=em),
            "sigma_n0": fem.form(-ufl.dot(st["t0"]("+"), mf.N("+")) * q("+") * dS, entity_maps=em),
        }
        t0, N = st["t0"]("+"), mf.N("+")
        tau0 = t0 - ufl.dot(t0, N) * N
        for i in range(gdim):
            forms[f"tau{i}"] = fem.form(law.tau[i] * q("+") * dS, entity_maps=em)
            forms[f"tau0_{i}"] = fem.form(tau0[i] * q("+") * dS, entity_maps=em)
        return forms

    def _evaluate_tractions(self) -> None:
        """Facet means of σ′_N, τ and σ′_N0 at the converged state, before the interface
        states are updated (the tractions of the accepted step)."""
        from dolfinx import fem, la

        for mf in self.faults:
            if "traction_forms" not in mf.expr:
                mf.expr["traction_forms"] = self._traction_forms(mf)
            vals: dict[str, np.ndarray] = {}
            for name, form in mf.expr["traction_forms"].items():
                vec = fem.assemble_vector(form)
                vec.scatter_reverse(la.InsertMode.add)
                vec.scatter_forward()
                vals[name] = np.asarray(vec.array, dtype=float).copy()
            area = np.where(vals["area"] > 0.0, vals["area"], 1.0)
            gdim = self.fv.msh.geometry.dim
            diag = {
                "sigma_n": vals["sigma_n"] / area,
                "sigma_n0": vals["sigma_n0"] / area,
                "tau": np.stack([vals[f"tau{i}"] / area for i in range(gdim)], axis=1),
                "tau0": np.stack([vals[f"tau0_{i}"] / area for i in range(gdim)], axis=1),
            }
            mf.expr["tractions"] = diag

    def traction_diagnostics(self, k: int = 0) -> dict[str, np.ndarray]:
        """Owned fault cells of mechanical fault k at the last accepted step.

        Returns the cell centres ``x``, the facet means ``sigma_n`` (σ′_N, compression +),
        ``sigma_n0`` (initial), ``tau`` (vector), ``tau_abs`` and ``tau0_abs`` (initial), the
        fault equivalent pressure change ``dpi`` = π_f − π_f,0, the Coulomb utilisation
        ``U`` = |τ|/(c + μσ′_N), the stress margin ``margin`` = c + μσ′_N − |τ| [Pa], and
        ``dpi_crit`` = margin/(μ α_f), the rise of π_f that would reach failure at frozen
        total stress [Pa]. Empty before the first accepted step.
        """
        from dolfinx import fem

        mf = self.faults[k]
        fs = self.fs
        diag = mf.expr.get("tractions")
        if diag is None:
            return {}
        cells = mf.cells_f[fs.dof[mf.cells_f] < fs.n_own]
        d = fs.dof[cells]
        if "pi_tmp" not in mf.expr:
            mf.expr["pi_tmp"] = fem.Function(fs.Q)
            mf.expr["pi_expr"] = fem.Expression(fs.pi, fs.Q.element.interpolation_points)
        pi = mf.expr["pi_tmp"]
        pi.interpolate(mf.expr["pi_expr"])
        law = mf.spec.law
        sn = diag["sigma_n"][d]
        tau = diag["tau"][d]
        tabs = np.linalg.norm(tau, axis=1)
        strength = law.cohesion + law.friction * sn
        with np.errstate(divide="ignore", invalid="ignore"):
            util = np.where(strength > 0.0, tabs / np.where(strength > 0.0, strength, 1.0),
                            np.where(tabs > 0.0, np.inf, 0.0))  # fmt: skip
        margin = strength - tabs
        mu_alpha = law.friction * law.biot
        return {
            "x": fs.centre[cells].copy(),
            "sigma_n": sn.copy(),
            "sigma_n0": diag["sigma_n0"][d].copy(),
            "tau": tau.copy(),
            "tau_abs": tabs,
            "tau0_abs": np.linalg.norm(diag["tau0"][d], axis=1),
            "dpi": pi.x.array[d] - fs.pi_0.x.array[d],
            "U": util,
            "margin": margin,
            "dpi_crit": margin / mu_alpha if mu_alpha > 0.0 else np.full_like(margin, np.inf),
        }

    def commit(self) -> None:
        """Interpolate the updated nodal states from the return map on the support cells."""
        from dolfinx import fem

        from geosimux.fractures.interface import traction_ufl

        self._evaluate_tractions()
        for mf in self.faults:
            if "mode" not in mf.expr:
                st = mf.states
                law = traction_ufl(
                    mf.spec.law, mf.uJ, mf.N, st["sp"], st["gd"], st["kappa"], st["t0"],
                    0.0, self.fv.dt,
                )  # fmt: skip
                pv = self.Vdv.element.interpolation_points
                ps = self.Vs.element.interpolation_points
                mf.expr.update(
                    {
                        "sp": fem.Expression(law.sp_new, pv),
                        "gd": fem.Expression(law.gd_new, ps),
                        "kappa": fem.Expression(law.kappa_new, ps),
                        "mode": fem.Expression(law.mode, ps),
                        "tmp_v": fem.Function(self.Vdv),
                        "tmp_s": fem.Function(self.Vs),
                        "mode_last": fem.Function(self.Vs),
                    }
                )
            ex = mf.expr
            ex["tmp_s"].interpolate(ex["mode"], cells0=mf.support)
            ex["mode_last"].x.array[mf.mask_s] = ex["tmp_s"].x.array[mf.mask_s]
            mv = np.repeat(mf.mask_s, self.fv.msh.geometry.dim)
            new = {}
            for name in ("sp", "gd", "kappa"):
                tmp = ex["tmp_v"] if name == "sp" else ex["tmp_s"]
                tmp.interpolate(ex[name], cells0=mf.support)
                mask = mv if name == "sp" else mf.mask_s
                new[name] = (mask, tmp.x.array[mask].copy())
            for name, (mask, values) in new.items():
                mf.states[name].x.array[mask] = values
                mf.states[name].x.scatter_forward()

    def state_arrays(self) -> list[np.ndarray]:
        return [f.x.array.copy() for mf in self.faults for f in mf.states.values()]

    def nodal_values(self, k: int) -> dict[str, np.ndarray]:
        """Free Γ nodes of mechanical fault k: coordinates, jump, slip, dilation, mode."""
        mf = self.faults[k]
        gdim = self.fv.msh.geometry.dim
        nodes = np.flatnonzero(mf.mask_s)
        x = self.Vs.tabulate_dof_coordinates()[nodes]
        out = {
            "x": x,
            "sp": mf.states["sp"].x.array.reshape(-1, gdim)[nodes].copy(),
            "gd": mf.states["gd"].x.array[nodes].copy(),
            "kappa": mf.states["kappa"].x.array[nodes].copy(),
        }
        if "mode_last" in mf.expr:
            out["mode"] = mf.expr["mode_last"].x.array[nodes].copy()
        return out
