"""Displacement block of the shale flow model.

Quasi-static momentum balance in UFL (as in `TwoPhaseFV`), tension
positive, increments from an equilibrated initial state:

    ∫ [C:ε(u) − b (π − π₀) 1 − 3Kα_s (T − T₀) 1] : ε(v) dx − ∫ t̄·v ds = 0,

with π and T piecewise constant per cell (DG0 functions filled from the `ShaleFV` arrays). The
blocks are assembled by DOLFINx and returned as SciPy matrices for the monolithic solve of
`ShaleFV` (serial):

* R_u, J_uu = ∂R_u/∂u, J_uπ = ∂R_u/∂π, J_uT = ∂R_u/∂T (n_u × n_cells);
* D: cell integrals of div u (n_cells × n_u), so ε_v = D u/|K|.

Dirichlet rows: R_u = u − ḡ, unit diagonal, zero coupling rows.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import scipy.sparse as sp
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]
Value = float | Callable[[float], float]


def _value(v: Value, t: float) -> float:
    return float(v(t)) if callable(v) else float(v)


def _scipy(form: Any) -> sp.csr_matrix:
    """Assemble a bilinear form (any block sizes) through PETSc and return it as SciPy CSR
    (serial; DOLFINx's MatrixCSR refuses non-square block sizes)."""
    import dolfinx.fem.petsc as fp

    a = fp.assemble_matrix(form)
    a.assemble()
    indptr, indices, data = a.getValuesCSR()
    shape = a.getSize()
    a.destroy()
    return sp.csr_matrix((data, indices, indptr), shape=shape)


@dataclass(frozen=True)
class ShaleSkeleton:
    """Linear poro-thermo-elastic skeleton of one `ShaleFV` region (same order)."""

    bulk_modulus: float
    shear_modulus: float
    biot: float = 1.0
    biot_modulus: float = 1e30
    """N [Pa]: 1/N is the porosity change per unit π at fixed strain."""
    thermal_expansion: float = 0.0
    """Linear α_s [1/K] (with ``model``: must equal β_s/3 of the model, whose thermal strain is
    inside the constitutive update)."""
    model: Any = None
    """Constitutive model (``geosimux.constitutive``) of the skeleton (part 9b: creep, hardening,
    plasticity through `ConstitutiveBridge`); None: linear elastic. All regions or none."""
    solid_density: float = 2600.0
    adsorption_strain: tuple[float, float] = (0.0, 0.0)
    """Langmuir strains ε_L of the groups (R, I): ε_ads = Σ ε_L,κ θ_κ."""


@dataclass(frozen=True)
class ShaleDisplacementBC:
    tag: int
    component: int
    value: Value = 0.0


@dataclass(frozen=True)
class ShaleTractionBC:
    tag: int
    traction: Sequence[Value]


@dataclass
class ShaleMechanics:
    """Mechanics configuration for `ShaleFV(..., mechanics=...)`."""

    skeletons: Sequence[ShaleSkeleton]
    displacement_bcs: Sequence[ShaleDisplacementBC] = ()
    tractions: Sequence[ShaleTractionBC] = ()
    degree: int = 2
    initial_effective_stress: Any = None
    """σ'₀ (tension positive) for constitutive models: 3 × 3 array or f(x (n × 3)) → (n, 3, 3);
    None: zero. Assumed in equilibrium with the initial π, T."""
    stress_scale: float = 1e6
    """Scale of the momentum residual [Pa] (convergence: |R_u|/(stress_scale h^{d−1}))."""


class MechanicsBlock:
    """UFL forms and SciPy blocks of the momentum balance."""

    def __init__(
        self,
        msh: Any,
        facet_tags: Any,
        config: ShaleMechanics,
        region_of: NDArray[np.int64],
        vol: FloatArray,
    ) -> None:
        import ufl
        from dolfinx import fem

        self.cfg = config
        self.msh = msh
        gdim = msh.geometry.dim
        n_m = vol.size
        V0 = fem.functionspace(msh, ("DG", 0))
        self.V0 = V0
        # DG0 dof of each ShaleFV cell (cell index = mesh cell index)
        self.dof = np.array([V0.dofmap.cell_dofs(c)[0] for c in range(n_m)], dtype=np.int64)
        Vu = fem.functionspace(msh, ("Lagrange", config.degree, (gdim,)))
        self.Vu = Vu
        self.u = fem.Function(Vu, name="u")
        self.pi = fem.Function(V0, name="pi")
        self.pi0 = fem.Function(V0, name="pi0")
        self.T = fem.Function(V0, name="T")
        self.T0 = fem.Function(V0, name="T0")
        self.eads = fem.Function(V0, name="eps_ads")
        self.eads0 = fem.Function(V0, name="eps_ads0")
        sk = [config.skeletons[k] for k in region_of[:n_m]]

        def cellwise(vals: Sequence[float]) -> Any:
            f = fem.Function(V0)
            f.x.array[self.dof] = np.asarray(vals, dtype=float)
            return f

        K = cellwise([s.bulk_modulus for s in sk])
        G = cellwise([s.shear_modulus for s in sk])
        b = cellwise([s.biot for s in sk])
        alpha = cellwise([s.thermal_expansion for s in sk])
        self.b = np.array([s.biot for s in sk])
        self.inv_n = np.array([1.0 / s.biot_modulus for s in sk])
        self.alpha = np.array([s.thermal_expansion for s in sk])
        self.eps_l = np.array([s.adsorption_strain for s in sk]).reshape(-1, 2)
        self.has_ads = bool(np.any(self.eps_l != 0.0))
        u, v = self.u, ufl.TestFunction(Vu)
        qd = 2 * config.degree
        dx = ufl.Measure("dx", msh, metadata={"quadrature_degree": qd})
        ds = ufl.Measure("ds", msh, subdomain_data=facet_tags)
        models = [s_.model is not None for s_ in config.skeletons]
        if any(models) and not all(models):
            raise ValueError("give a constitutive model for every skeleton or for none")
        self.bridge: Any = None
        if all(models):
            # σ = σ̂'(ε + ε₀) − σ'₀ − b (π − π₀) 1, thermal strain inside the model
            self._setup_bridge(msh, config, region_of, qd, gdim)
            kin = self.kin
            br: Any = self.bridge
            total = (
                br.linearised_stress(u, self.pi, self.T)
                - self.sig0
                - b * (self.pi - self.pi0) * kin.identity_mandel()
                - K * (self.eads - self.eads0) * kin.identity_mandel()
            )
            R = ufl.dot(total, kin.strain_mandel(v)) * dx
        else:
            eps = ufl.sym(ufl.grad(u))
            lam = K - 2.0 * G / 3.0
            ident = ufl.Identity(gdim)
            sigma = 2.0 * G * eps + lam * ufl.tr(eps) * ident
            sigma = sigma - b * (self.pi - self.pi0) * ident
            sigma = sigma - 3.0 * K * alpha * (self.T - self.T0) * ident
            sigma = sigma - K * (self.eads - self.eads0) * ident
            R = ufl.inner(sigma, ufl.sym(ufl.grad(v))) * dx
        self._tr: list[tuple[ShaleTractionBC, Any]] = []
        for tb in config.tractions:
            c = fem.Constant(msh, np.zeros(gdim))
            self._tr.append((tb, c))
            R = R - ufl.dot(c, v) * ds(tb.tag)
        q0 = ufl.TestFunction(V0)
        w0 = ufl.TrialFunction(V0)
        self.F = fem.form(R)
        self.J_uu = fem.form(ufl.derivative(R, u, ufl.TrialFunction(Vu)))
        self.J_upi = fem.form(ufl.derivative(R, self.pi, w0))
        self.J_uT = fem.form(ufl.derivative(R, self.T, w0))
        self.J_uE = fem.form(ufl.derivative(R, self.eads, w0))
        self.D = _scipy(fem.form(ufl.div(ufl.TrialFunction(Vu)) * q0 * dx))[self.dof, :]
        """Cell integrals of div u, rows in ShaleFV cell order."""
        self.vol = vol
        fdim = msh.topology.dim - 1
        self.bc_dofs: list[tuple[ShaleDisplacementBC, NDArray[np.int32]]] = []
        bs = Vu.dofmap.index_map_bs
        for db in config.displacement_bcs:
            if facet_tags is None:
                raise ValueError("displacement boundary conditions need facet_tags")
            blocks = fem.locate_dofs_topological(Vu, fdim, facet_tags.find(db.tag))
            self.bc_dofs.append((db, (blocks * bs + db.component).astype(np.int32)))
        self.n_u = Vu.dofmap.index_map.size_local * bs
        h = float(np.sqrt(np.mean(vol))) if gdim == 2 else float(np.cbrt(np.mean(vol)))
        self.force_scale = config.stress_scale * h ** (gdim - 1)
        self.free = np.ones(self.n_u, dtype=bool)
        for _db, dofs in self.bc_dofs:
            self.free[dofs] = False

    def _setup_bridge(
        self, msh: Any, config: ShaleMechanics, region_of: NDArray[np.int64], qd: int, gdim: int
    ) -> None:
        """Constitutive regions and the integration-point bridge (as `TwoPhaseFV`)."""
        import math

        from dolfinx import fem

        from geosimux.coupling.constitutive_bridge import ConstitutiveBridge
        from geosimux.coupling.kinematics import Kinematics
        from geosimux.coupling.materials import Region, RockProperties

        self.kin = Kinematics(msh, "plane_strain" if gdim == 2 else "three_dimensional")
        regions = []
        for i, sk in enumerate(config.skeletons):
            el = sk.model.elastic
            beta = float(el.thermal_expansion)
            if not math.isclose(3.0 * sk.thermal_expansion, beta, rel_tol=1e-12, abs_tol=1e-30):
                raise ValueError(
                    f"skeleton {i}: thermal_expansion must equal β_s/3 of the model ({beta / 3:g})"
                )
            props = RockProperties(
                bulk_modulus=float(el.bulk_modulus),
                shear_modulus=float(el.shear_modulus),
                rho_s=sk.solid_density,
                alpha=sk.biot,
                alpha_in=sk.biot,
                phi0=0.1,
                beta_s=beta,
                t_ref=float(el.t_ref),
            )
            cells = np.flatnonzero(region_of == i).astype(np.int32)
            regions.append(Region(f"skeleton{i}", cells, sk.model, props))
        self.bridge = ConstitutiveBridge(self.kin, regions, qd, self.u, self.pi, self.T)
        self.sig0 = fem.Function(self.bridge.space_v, name="sigma_eff_0")

    def _initial_constitutive_state(self) -> None:
        """ε₀ = C⁻¹:σ'₀ + (β_s/3)(T₀ − T_ref) 1 and σ'₀ at the integration points."""
        from dolfinx import fem

        from geosimux.core.tensors import I2, contract42, to_mandel

        br = self.bridge
        d = 3 if self.msh.geometry.dim == 3 else 2
        sig_of = self.cfg.initial_effective_stress
        t_expr = fem.Expression(self.T, br.points)
        bs = self.sig0.function_space.dofmap.bs
        for rd in br.regions:
            x3 = br.quadrature_coordinates(rd)
            n = x3.shape[0]
            if sig_of is None:
                sig = np.zeros((n, 3, 3))
            elif callable(sig_of):
                sig = np.asarray(sig_of(x3), dtype=float).reshape(n, 3, 3)
            else:
                sig = np.broadcast_to(np.asarray(sig_of, dtype=float), (n, 3, 3)).copy()
            temp = br._eval(t_expr, rd.cells, 1)[:, 0]
            pr = rd.region.properties
            eps0 = (
                contract42(pr.compliance(), sig)
                + (pr.beta_s / 3.0 * (temp - pr.t_ref))[:, None, None] * I2
            )
            br._put("eps0", rd.blocks, to_mandel(eps0, d))
            br._put("sig", rd.blocks, to_mandel(sig, d))
            idx = (rd.blocks.reshape(-1)[:, None] * bs + np.arange(bs)[None, :]).reshape(-1)
            self.sig0.x.array[idx] = np.asarray(to_mandel(sig, d), dtype=float).reshape(-1)
        br.scatter()
        self.sig0.x.scatter_forward()

    def commit(self) -> None:
        """Commit the integration-point history of an accepted step."""
        if self.bridge is not None:
            self.bridge.commit()

    def rollback(self) -> None:
        if self.bridge is not None:
            self.bridge.rollback()

    # ------------------------------------------------------------------ fields
    def set_reference(
        self, pi: FloatArray, temperature: FloatArray, eads: FloatArray | None = None
    ) -> None:
        self.pi0.x.array[self.dof] = pi
        self.T0.x.array[self.dof] = temperature
        if eads is not None:
            self.eads0.x.array[self.dof] = eads
            self.eads.x.array[self.dof] = eads
        self.pi.x.array[self.dof] = pi
        self.T.x.array[self.dof] = temperature
        if self.bridge is not None:
            self._initial_constitutive_state()

    def ev(self, u: FloatArray) -> FloatArray:
        """Cell-average volumetric strain of the ShaleFV cells."""
        return np.asarray(self.D @ u, dtype=float) / self.vol

    def assemble(
        self,
        u: FloatArray,
        pi: FloatArray,
        temperature: FloatArray,
        t: float,
        dt: float,
        eads: FloatArray | None = None,
    ) -> tuple[FloatArray, sp.csr_matrix, sp.csr_matrix, sp.csr_matrix]:
        """R_u (Dirichlet rows: u − ḡ), J_uu, J_uπ, J_uT (n_u × n_cells, ShaleFV order). With a
        constitutive model the integration points are updated first (trial state, raises
        `LocalSolveFailure`)."""
        from dolfinx import fem

        self.u.x.array[: self.n_u] = u
        self.u.x.scatter_forward()
        self.pi.x.array[self.dof] = pi
        self.T.x.array[self.dof] = temperature
        if eads is not None:
            self.eads.x.array[self.dof] = eads
        if self.bridge is not None:
            self.bridge.update(dt)
        for tb, c in self._tr:
            c.value = np.array([_value(x, t) for x in tb.traction])
        r = fem.assemble_vector(self.F).array[: self.n_u].copy()
        juu = _scipy(self.J_uu)
        jup = _scipy(self.J_upi).tocsc()[:, self.dof].tocsr()
        jut = _scipy(self.J_uT).tocsc()[:, self.dof].tocsr()
        fixed = ~self.free
        for db, dofs in self.bc_dofs:
            r[dofs] = u[dofs] - _value(db.value, t)
        keep = sp.diags(self.free.astype(float))
        juu = (keep @ juu + sp.diags(fixed.astype(float))).tocsr()
        self.last_jue = (
            (keep @ _scipy(self.J_uE).tocsc()[:, self.dof]).tocsr() if self.has_ads else None
        )
        return r, juu, (keep @ jup).tocsr(), (keep @ jut).tocsr()

    def facet_operator(self, facet_tags: Any, tag: int) -> sp.csr_matrix:
        """Q (cells × n_u, ShaleFV order): ∫_{facets of tag} u·(−n) q₀ ds; a cell's row holds
        the opening of its boundary facet times the facet length."""
        import ufl
        from dolfinx import fem

        ds = ufl.Measure("ds", self.msh, subdomain_data=facet_tags)
        n = ufl.FacetNormal(self.msh)
        q0 = ufl.TestFunction(self.V0)
        form = fem.form(-ufl.dot(ufl.TrialFunction(self.Vu), n) * q0 * ds(tag))
        return _scipy(form)[self.dof, :]

    def scaled_residual(self, r: FloatArray) -> float:
        return float(np.max(np.abs(r[self.free]), initial=0.0)) / self.force_scale


__all__ = [
    "MechanicsBlock",
    "ShaleDisplacementBC",
    "ShaleMechanics",
    "ShaleSkeleton",
    "ShaleTractionBC",
]
