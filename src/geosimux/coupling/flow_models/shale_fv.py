"""Shale flow model: oil, resident gas and injectant on finite volumes.

Components o (oil), R (resident or associated gas) and I (injectant); phases oil and gas; water
immobile at a constant pore fraction S_wi. Two cases:

* gas shale (``oil=None``): one mobile gas phase, unknowns (p, w) per cell, S_g = 1 − S_wi;
* oil shale: oil and gas, unknowns (p_o, a, b) with a = S_g (1 − w), b = S_g w, so that
  M_R = φ ρ_g a and M_I = φ ρ_g b stay non-singular where the gas is absent (S_g = a + b → 0,
  where w is undefined); w = b/(a + b + ε_w) for the properties, and the component fractions
  of the gas flux a/(a + b + ε_w), b/(a + b + ε_w); p_g = p_o + p_c(S_g).

With ``thermal`` the temperature is a further unknown with the energy balance; the
Joule–Thomson effect follows from the pressure-dependent gas enthalpy.

For each component κ and cell K (backward Euler):

    |K| [M_κ^{n+1} − M_κ^n]/Δt + Σ_f F_κ,f − Q_κ = 0,
    F_κ,f = (ρ_α ξ_κ k_rα/μ_α)_up T_f [p_α,K − p_α,L − ρ̄_α,f g·(x_K − x_L)],

two-point transmissibilities, phase upwinding on the sign of the potential difference (frozen
within a Newton iteration), ρ̄ the arithmetic face mean. Residual and Jacobian are assembled in
NumPy with forward derivatives (:class:`~geosimux.coupling.flow_models.dual.Dual`) of every cell
quantity with respect to the cell's unknowns; Newton with chopping and a sparse direct solve.
Serial; TPFA only (structured fracture-stage meshes). Wells add one bottom-hole
pressure unknown each, after the cell unknowns. Propped fractures on boundary facets
add hybrid-dimensional segments after the matrix cells, with aperture, porosity and
conductivity from a proppant-pack law. With ``mechanics`` a P2 displacement block
joins the Newton system: Lagrangian porosity from ε_v, π and T in the matrix cells, the
momentum balance with b π and the thermal stress.

The saturation law of an oil-shale region acts on the mobile-pore oil saturation
s = S_o/(1 − S_wi) (its "liquid" is the oil).

With ``dissolution`` both gas groups dissolve in the oil: unknowns
(p_o, S_g, w, r_R, r_I) per cell, r_κ the dissolved mass of κ per unit mass of stock-tank oil,
closed by min(S_g, 1 − r_R/H_R − r_I/H_I) = 0 and r_I/H_I = y_I(w) (r_R/H_R + r_I/H_I).
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol, cast

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from numpy.typing import NDArray

from geosimux.core.errors import LocalSolveFailure
from geosimux.coupling.flow_models.dual import Dual
from geosimux.coupling.flow_models.mpfa import divergence, mesh_geometry, tpfa_transmissibility
from geosimux.coupling.flow_models.shale_mech import MechanicsBlock, ShaleMechanics
from geosimux.coupling.flow_models.shale_wells import Well, WellPeriod, peaceman_index
from geosimux.fluids.adsorption import Langmuir
from geosimux.fluids.gas_mixture import GasPropertyValues
from geosimux.fluids.properties import PropertyRangeError
from geosimux.fractures.proppant import (
    EmbedmentState,
    ProppantPack,
    pack_response,
    pack_stress,
    update_embedment,
)
from geosimux.multiphase.saturation import SaturationLaw

FloatArray = NDArray[np.float64]
Value = float | Callable[[float], float]

EPS_W = 1e-6
"""Regularisation of w = b/(a + b + ε_w) where the gas vanishes (oil shale)."""


class PropertyProvider(Protocol):
    def evaluate(self, name: str, p: Any, t: Any, w: Any) -> GasPropertyValues: ...


@dataclass
class ShaleRegion:
    """Material region (cells with ``tag``; all cells if None)."""

    permeability: Sequence[float]
    """Diagonal of K [m²] in the global axes."""
    porosity: float
    s_wi: float = 0.0
    """Immobile water saturation (fraction of the pore space)."""
    law: SaturationLaw | None = None
    """Oil–gas law (oil shale), acting on s = S_o/(1 − S_wi)."""
    capillarity: bool = True
    tag: int | None = None
    solid_density: float = 2600.0
    solid_heat_capacity: float = 900.0
    """c_s [J/(kg K)] (thermal mode)."""
    conductivity: float = 2.0
    """Bulk thermal conductivity λ [W/(m K)] (thermal mode)."""
    adsorption: dict[str, Langmuir] | None = None
    """Langmuir parameters of the groups ("R", "I") on this rock; None: none."""
    slip_factor: float = 0.0
    """Klinkenberg b_K [Pa]: k_app = k (1 + b_K/p_g) for the gas."""
    tortuosity: float = 1.0
    """τ of the gas diffusion flux."""
    perm_exponent: float = 0.0
    """n_k of k = k₀ (φ/φ₀)^{n_k} with mechanics; 0: constant."""


@dataclass
class ShaleThermal:
    """Thermal mode: immobile-water and reference constants `[CHOICE]`."""

    water_density: float = 1000.0
    water_heat_capacity: float = 4180.0
    t_ref: float = 293.15
    max_dt: float = 20.0
    """Chopping: |δT| per Newton iteration [K]."""


@dataclass
class ShaleStateBoundary:
    """Prescribed state on a facet tag (weak, half-cell): pressure (oil pressure in the oil
    shale), injectant fraction of the gas, gas saturation and temperature (thermal mode)."""

    tag: int
    p: Value
    w: Value = 0.0
    s_g: Value = 0.0
    region: int = 0
    temperature: Value | None = None
    r_R: Value = 0.0
    """Dissolved R per unit stock-tank oil mass (dissolution mode)."""
    r_I: Value = 0.0


@dataclass
class ComponentRate:
    """Prescribed mass flux of one component into the domain [kg/(m² s)] on a facet tag; in the
    thermal mode the stream carries the enthalpy at (pressure, temperature)."""

    tag: int
    component: str
    rate: Value
    temperature: Value | None = None
    pressure: Value | None = None


@dataclass
class ShaleFracture:
    """Propped fracture on the boundary facets with ``tag``: segments with their own
    unknowns; the pack law gives aperture, porosity and conductivity from σ'_n = S_n − p_f."""

    tag: int
    pack: ProppantPack
    normal_stress: Value
    """Total normal stress S_n [Pa] (prescribed until the mechanics coupling, step 9)."""
    region: ShaleRegion
    """Flow and thermal properties of the segments: s_wi, law, capillarity, solid density and
    heat capacity, pack conductivity λ_p (permeability and porosity come from the pack)."""
    half: bool = True
    """The facets lie on a symmetry plane: the element holds half the aperture and conductivity."""
    coupled: bool = False
    """With mechanics: aperture from the face displacement, σ'_n from the inverse pack law, the
    face loaded by p_f + σ'_n − S_n0; ``normal_stress`` at t = 0 is S_n0."""


@dataclass
class ShaleNewton:
    max_iter: int = 30
    tol: float = 1e-10
    """Scaled residual: max |R_κ| Δt/(|K| φ ρ_scale) (energy: /(|K| e_scale))."""
    rho_scale: float = 100.0
    energy_scale: float = 2.5e6
    """Energy-residual scale [J/m³] (ρc of 1 K)."""
    r_floor: float = 1e-6
    """Stagnation: converged if the scaled residual is below r_floor and the last update was
    below dx_tol (relative in p, absolute in the saturation, fraction and temperature): the
    update is then at round-off and the residual cannot decrease further (stiff high-k cells
    reach a floor ~1e-7)."""
    dx_tol: float = 1e-12
    max_ds: float = 0.2
    max_dw: float = 0.2
    max_dp_rel: float = 0.5
    """Chopping: |δp| per Newton iteration ≤ max_dp_rel |p| per cell (tiny fracture segments
    next to a well can overshoot to negative pressures)."""
    max_dr: float = 0.1
    """Chopping of the dissolved-gas ratios r_κ per iteration (dissolution mode)."""
    lu_reuse: bool = False
    """Newton–Krylov with a lagged LU preconditioner: a stored factorisation
    preconditions GMRES on the current Jacobian; a fresh factorisation only when GMRES does not
    reach ``krylov_rtol`` within ``krylov_max`` iterations. The converged state meets the same
    residual tolerance; only the path changes."""
    lu_reuse_scope: str = "step"
    """"step": the factor is dropped at the start of every step; "lagged": kept
    across steps (the 2026-11-09 variant)."""
    krylov_rtol: float = 1e-10
    krylov_max: int = 20
    equilibrate: bool = False
    """Ruiz row/column equilibration of the Jacobian before the linear solve."""
    linear_solver: str = "auto"
    """Direct solver: "superlu" (SciPy, COLAMD), "mumps" (PETSc MUMPS with its default
    ordering; falls back to SuperLU with a note in ``solver_stats`` where PETSc lacks MUMPS) or
    "auto" (MUMPS where PETSc has it, else SuperLU; the default was accepted)."""


class SolubilityModel(Protocol):
    def evaluate(self, p: Any, t: Any) -> Any: ...


@dataclass
class ShaleDissolution:
    """Gas dissolution in the oil."""

    solubility: Mapping[str, SolubilityModel]
    """Pure-gas solubility H_κ(p_g, T) [kg κ / kg stock-tank oil] for κ = "R", "I"; each
    ``evaluate(p, T)`` returns value, dp and dT (a :class:`PropertyValue`)."""
    molar_mass: tuple[float, float]
    """Molar masses of the gas groups (R, I) [kg/mol], for y_I(w)."""
    rs_per_r: float | None = None
    """Equivalent solution gas–oil ratio [m³/m³] per unit dissolved mass ratio, ρ_STO/ρ_g,sc:
    the live-oil properties are evaluated at R_s = (r_R + r_I) rs_per_r. None:
    from the oil model (``rho_sto``/(``gamma_gas`` ``rho_air_sc``)), the value for which the
    oil density's dissolved mass equals r_κ."""
    gas_threshold: float = 1e-6
    """Free gas (S_g above it) in a cell above a solubility's ``branch_end(T)`` fails the step
    (miscible region, out of scope). Well above the S_g left in undersaturated cells
    by the Newton tolerance on min(S_g, ·) (~1e-9)."""


@dataclass
class ShaleStepResult:
    converged: bool
    iterations: int
    residual: float
    message: str = ""
    history: list[float] = field(default_factory=list)


def _mumps_available() -> bool:
    try:
        from petsc4py import PETSc
    except ImportError:
        return False
    return bool(PETSc.Sys.hasExternalPackage("mumps"))


class _MumpsFactor:
    """PETSc MUMPS LU factorisation of one matrix (serial), reusable for several solves."""

    def __init__(self, ksp: Any, mat: Any, x: Any, b: Any) -> None:
        self._ksp, self._mat, self._x, self._b = ksp, mat, x, b

    @classmethod
    def create(cls, a: sp.spmatrix) -> _MumpsFactor | None:
        try:
            from petsc4py import PETSc as _petsc
        except ImportError:
            return None
        PETSc: Any = _petsc  # the stubs of some petsc4py builds reject the CSR tuple
        if not PETSc.Sys.hasExternalPackage("mumps"):
            return None
        c = sp.csr_matrix(a)
        m = PETSc.Mat().createAIJ(
            size=c.shape,
            csr=(c.indptr.astype(PETSc.IntType), c.indices.astype(PETSc.IntType), c.data),
            comm=PETSc.COMM_SELF,
        )
        ksp = PETSc.KSP().create(PETSc.COMM_SELF)
        ksp.setOperators(m)
        ksp.setType("preonly")
        pc = ksp.getPC()
        pc.setType("lu")
        pc.setFactorSolverType("mumps")
        xv, bv = m.createVecs()
        try:
            ksp.setUp()
        except PETSc.Error:
            for obj in (ksp, m, xv, bv):
                obj.destroy()
            return None
        return cls(ksp, m, xv, bv)

    def solve(self, rhs: FloatArray) -> FloatArray:
        self._b.array[:] = rhs
        self._ksp.solve(self._b, self._x)
        if int(self._ksp.getConvergedReason()) < 0:
            raise RuntimeError("MUMPS solve failed")
        return np.asarray(self._x.array, dtype=float).copy()

    def destroy(self) -> None:
        for obj in (self._ksp, self._mat, self._x, self._b):
            obj.destroy()


def _mumps_solve(a: sp.spmatrix, rhs: FloatArray) -> FloatArray | None:
    """Solve with PETSc MUMPS (serial); None if PETSc has no MUMPS or the factorisation fails."""
    f = _MumpsFactor.create(a)
    if f is None:
        return None
    try:
        return f.solve(rhs)
    except Exception:
        return None
    finally:
        f.destroy()


def ruiz_equilibrate(a: sp.spmatrix, sweeps: int = 3) -> tuple[FloatArray, FloatArray]:
    """Row and column scalings (d_r, d_c) with diag(d_r) A diag(d_c) near unit ∞-norms (Ruiz).

    Empty rows or columns keep the scale 1.
    """
    c = sp.csc_matrix(a, copy=True)
    c.data = np.abs(c.data)
    dr = np.ones(c.shape[0])
    dc = np.ones(c.shape[1])
    for _ in range(sweeps):
        s = sp.diags(dr) @ c @ sp.diags(dc)
        r = np.asarray(s.max(axis=1).toarray()).ravel()
        k = np.asarray(s.max(axis=0).toarray()).ravel()
        dr /= np.sqrt(np.where(r > 0.0, r, 1.0))
        dc /= np.sqrt(np.where(k > 0.0, k, 1.0))
    return dr, dc


def _value(v: Value, t: float) -> float:
    return float(v(t)) if callable(v) else float(v)


def _prop(gv: GasPropertyValues, p: Dual, t: Dual, w: Dual) -> Dual:
    """Dual of a property f(p, T, w) from its value and partial derivatives."""
    out = Dual(gv.value)
    for x, dx in ((p, gv.dp), (t, gv.dt), (w, gv.dw)):
        for k, v in x.d.items():
            out.d[k] = out.d[k] + dx * v if k in out.d else dx * v
    return out


def _pt(pv: Any, p: Dual, t: Dual) -> Dual:
    """Dual of f(p, T) from a PropertyValue (value, dp, dT)."""
    out = Dual(np.asarray(pv.value, dtype=float))
    for x, dx in ((p, pv.dp), (t, pv.dT)):
        for k, v in x.d.items():
            out.d[k] = out.d[k] + dx * v if k in out.d else dx * v
    return out


class ShaleFV:
    """Finite-volume shale flow."""

    def __init__(
        self,
        msh: Any,
        regions: Sequence[ShaleRegion],
        gas: PropertyProvider,
        oil: PropertyProvider | None = None,
        *,
        cell_tags: Any = None,
        facet_tags: Any = None,
        gravity: Sequence[float] | None = None,
        temperature: float = 293.15,
        rs: float = 0.0,
        boundaries: Sequence[ShaleStateBoundary | ComponentRate] = (),
        newton: ShaleNewton | None = None,
        thermal: ShaleThermal | None = None,
        diffusivity: float = 0.0,
        wells: Sequence[Well] = (),
        fractures: Sequence[ShaleFracture] = (),
        mechanics: ShaleMechanics | None = None,
        dissolution: ShaleDissolution | None = None,
        w_scheme: str = "upwind",
    ) -> None:
        import ufl
        from dolfinx import fem
        from dolfinx import mesh as dmesh

        if msh.comm.size > 1:
            raise NotImplementedError("ShaleFV is serial")
        if msh.topology.cell_type not in (dmesh.CellType.quadrilateral, dmesh.CellType.hexahedron):
            raise ValueError("ShaleFV needs quadrilateral or hexahedral meshes (TPFA)")
        self.gas, self.oil = gas, oil
        self.oil_shale = oil is not None
        self.regions = list(regions)
        if self.oil_shale and any(r.law is None for r in self.regions):
            raise ValueError("an oil-shale region needs an oil–gas saturation law")
        if dissolution is not None and not self.oil_shale:
            raise ValueError("dissolution needs an oil (oil shale)")
        self.diss = dissolution
        if dissolution is not None and dissolution.rs_per_r is None:
            o = cast("Any", oil)
            dissolution.rs_per_r = float(o.rho_sto / (o.gamma_gas * o.rho_air_sc))
        self.therm = thermal
        self.T0 = float(temperature)
        self.rs = float(rs)
        self.newton = newton or ShaleNewton()
        self._lu: Any = None
        self._scal: Any = None
        self._lu_shape: tuple[int, int] | None = None
        self.solver_stats = {"factorisations": 0, "krylov_iterations": 0, "solves": 0}
        self.boundaries = list(boundaries)
        self.t = 0.0
        g = mesh_geometry(msh)
        self.gdim = g["gdim"]
        n_c = g["n_c"]
        self.n_c = n_c
        xv, c2v = g["xv"], g["c2v"]
        self.xc = np.array([xv[c2v.links(c)].mean(axis=0) for c in range(n_c)])
        V0 = fem.functionspace(msh, ("DG", 0))
        vol = fem.assemble_vector(fem.form(ufl.TestFunction(V0) * ufl.dx))
        self.vol = np.asarray(vol.array[:n_c], dtype=float).copy()
        self.region_of = np.zeros(n_c, dtype=np.int64)
        if cell_tags is not None:
            for k, r in enumerate(self.regions):
                if r.tag is not None:
                    self.region_of[cell_tags.find(r.tag)] = k
        reg = [self.regions[k] for k in self.region_of]
        self.phi = np.array([r.porosity for r in reg])
        self.s_wi = np.array([r.s_wi for r in reg])
        self.rho_c_solid = np.array([r.solid_density * r.solid_heat_capacity for r in reg])
        self.rho_s = np.array([r.solid_density for r in reg])
        self.slip = np.array([r.slip_factor for r in reg])
        self.n_k = np.array([r.perm_exponent for r in reg])
        self.tau = np.array([r.tortuosity for r in reg])
        self.diffusivity = float(diffusivity)
        self.adsorbing = any(r.adsorption for r in self.regions)
        self.ql = {k: np.zeros(n_c) for k in ("R", "I")}
        self.inv_pl = {k: np.zeros(n_c) for k in ("R", "I")}
        for i, r in enumerate(reg):
            for k, lg in (r.adsorption or {}).items():
                self.ql[k][i] = lg.q_l
                self.inv_pl[k][i] = 1.0 / lg.p_l
        if self.adsorbing:
            self.m_group = {"R": float(gas.m_r), "I": float(gas.m_i)}  # type: ignore[attr-defined]
        gd = self.gdim

        def tensor(vals: Any) -> FloatArray:
            k = np.zeros((n_c, gd, gd))
            for i in range(gd):
                k[:, i, i] = vals[:, i]
            return k

        kdiag = np.array([r.permeability for r in reg], dtype=float)
        # λ = 0 (no conduction) floored to keep the harmonic two-point formula finite
        lam = np.repeat(np.array([[max(r.conductivity, 1e-300)] for r in reg]), gd, axis=1)
        self.facet_tag_of = np.full(g["n_f"], -1, dtype=np.int64)
        if facet_tags is not None:
            self.facet_tag_of[facet_tags.indices] = facet_tags.values
        state_tags = {b.tag for b in self.boundaries if isinstance(b, ShaleStateBoundary)}
        self.wells = list(wells)
        well_tags = {wl.facet_tag for wl in self.wells if wl.facet_tag is not None}
        self.fractures = list(fractures)
        frac_tags = {fr.tag for fr in self.fractures}
        if (well_tags & state_tags) or (frac_tags & (state_tags | well_tags)):
            raise ValueError("a facet tag carries one of: state boundary, well, fracture")
        # well and fracture facets get half-cell transmissibilities as pressure boundaries

        dirichlet = np.isin(self.facet_tag_of, list(state_tags | well_tags | frac_tags))
        op = tpfa_transmissibility(msh, self.xc, tensor(kdiag), dirichlet, g)
        opl = tpfa_transmissibility(msh, self.xc, tensor(lam), dirichlet, g)
        self.op = op
        cells = op.cells
        inner = cells[:, 1] >= 0

        def face_values(o: Any) -> FloatArray:
            coo = o.T.tocoo()
            tv = np.zeros(g["n_f"])
            m0 = coo.col == cells[coo.row, 0]
            tv[coo.row[m0]] = coo.data[m0]
            return tv

        tval, lval = face_values(op), face_values(opl)
        ones = np.repeat(np.ones((n_c, 1)), gd, axis=1)
        geo = face_values(tpfa_transmissibility(msh, self.xc, tensor(ones), dirichlet, g))
        gv = np.zeros(gd) if gravity is None else np.asarray(gravity, dtype=float)
        self.f_in = np.flatnonzero(inner)
        self.c0, self.c1 = cells[self.f_in, 0], cells[self.f_in, 1]
        self.n_mm = self.f_in.size
        """Matrix–matrix faces come first among the interior faces."""
        self.t_in, self.l_in = tval[self.f_in], lval[self.f_in]
        self.geo_in = geo[self.f_in]
        """|f|/(d₀ + d₁): geometric factor of the diffusion flux."""
        self.dz_in = (self.xc[self.c0] - self.xc[self.c1]) @ gv
        dfac = op.dirichlet_facets
        self.f_b = dfac[np.isin(self.facet_tag_of[dfac], list(state_tags))]
        self.cb = cells[self.f_b, 0]
        self.t_b, self.l_b = tval[self.f_b], lval[self.f_b]
        self.dz_b = (self.xc[self.cb] - op.centre[self.f_b]) @ gv
        self.b_of = [
            next(b for b in self.boundaries if isinstance(b, ShaleStateBoundary) and b.tag == tag)
            for tag in self.facet_tag_of[self.f_b]
        ]
        self.rates = [
            (b, np.flatnonzero(self.facet_tag_of == b.tag))
            for b in self.boundaries
            if isinstance(b, ComponentRate)
        ]
        self.div = divergence(op, n_c)
        self.n_m = n_c
        """Number of matrix cells; fracture segments follow."""
        self._setup_fractures(msh, op, cells, tval, lval, geo, gv)
        n_c = self.n_c
        if w_scheme not in ("upwind", "vanleer"):
            raise ValueError(f"unknown w_scheme {w_scheme!r}")
        if w_scheme != "upwind" and (oil is not None or dissolution is not None):
            raise ValueError("the w reconstruction is for gas shales only")
        self.w_scheme = w_scheme
        if w_scheme != "upwind":
            self._setup_reconstruction(op.centre[self.f_in])
        self.w_cells: list[NDArray[np.int64]] = []
        self.w_index: list[FloatArray] = []
        self.w_frac: list[FloatArray | None] = []
        for wl in self.wells:
            self.w_frac.append(None)
            if wl.fracture_tag is not None:
                kf = next(
                    (j for j, fr in enumerate(self.fractures) if fr.tag == wl.fracture_tag), None
                )
                if kf is None or wl.point is None:
                    raise ValueError(f"well {wl.name}: no fracture {wl.fracture_tag} or no point")
                seg = self.f_seg[kf]
                dist = np.linalg.norm(self.xc[seg, :gd] - np.asarray(wl.point)[:gd], axis=1)
                j = int(np.argmin(dist))
                fr = self.fractures[kf]
                c0 = float(pack_response(fr.pack, 0.0)["cond"]) * (0.5 if fr.half else 1.0)
                if gd == 2:
                    # linear flow along the segment line to the well point
                    d_w = max(float(dist[j]), 1e-6 * float(self.f_len[kf][j]))
                    gfac = 1.0 / d_w
                else:
                    # radial flow in the fracture plane over the sector θ the model holds:
                    # q = θ C (p_f − p_w)/ln(d/r_w), C the stored conductivity
                    d_w = float(dist[j])
                    if d_w <= wl.r_w:
                        raise ValueError(f"well {wl.name}: segment centre within r_w")
                    gfac = float(wl.angle) / float(np.log(d_w / wl.r_w))
                self.w_cells.append(np.array([seg[j]], dtype=np.int64))
                self.w_index.append(np.array([c0 * gfac]))
                self.w_frac[-1] = np.array([gfac])
                continue
            if wl.facet_tag is not None:
                fac = np.flatnonzero(self.facet_tag_of == wl.facet_tag)
                if not fac.size:
                    raise ValueError(f"well {wl.name}: no facets with tag {wl.facet_tag}")
                self.w_cells.append(cells[fac, 0].astype(np.int64))
                self.w_index.append(tval[fac].copy())
                continue
            wc = np.asarray(wl.cells, dtype=np.int64)
            if wl.index is not None:
                wi = np.asarray(wl.index, dtype=float)
            else:
                if gd != 2:
                    raise ValueError("Peaceman indices are computed in 2D only; give index")
                wi = np.empty(wc.size)
                for j, c in enumerate(wc):
                    span = np.ptp(xv[c2v.links(int(c))][:, :2], axis=0)
                    kx, ky = kdiag[c, 0], kdiag[c, 1]
                    wi[j] = peaceman_index(kx, ky, span[0], span[1], wl.r_w, wl.skin)
            if wi.shape != wc.shape:
                raise ValueError(f"well {wl.name}: one index per connected cell")
            self.w_cells.append(wc)
            self.w_index.append(wi)
        self.nw = len(self.wells)
        self.pw = np.zeros(self.nw)
        self.w_mode = [wl.schedule[0].mode for wl in self.wells]
        self.w_period = [0] * self.nw
        self.w_switched = [False] * self.nw
        self.w_rates: list[dict[str, float]] = [{} for _ in self.wells]
        self._frozen: list[dict[str, NDArray[np.bool_]]] = []
        """Connection status frozen within a Newton solve (empty: by the sign, e.g. in Taylor
        tests that call ``assemble`` directly)."""
        self.comps: tuple[str, ...] = ("o", "R", "I") if self.oil_shale else ("R", "I")
        if self.diss is not None:
            base = ["p", "s", "w", "rR", "rI"]
        else:
            base = ["p", "a", "b"] if self.oil_shale else ["p", "w"]
        self.vars: tuple[str, ...] = (*base, "T") if thermal else tuple(base)
        self.nv = len(self.vars)
        self.bal: tuple[str, ...] = (*self.comps, "E") if thermal else self.comps
        """The balance equations (components, energy)."""
        local = ("eqA", "eqB") if self.diss is not None else ()
        self.eqs: tuple[str, ...] = (*self.bal, *local)
        """All equations per cell: balances, then the local equilibrium conditions."""
        self.ne = len(self.eqs)
        self.p = np.zeros(n_c)
        self.a = np.zeros(n_c)
        self.b = np.zeros(n_c)
        self.s = np.zeros(n_c)
        self.rR = np.zeros(n_c)
        self.rI = np.zeros(n_c)
        self.sg = np.zeros(n_c) if self.oil_shale else 1.0 - self.s_wi
        self.w = np.zeros(n_c)
        self.T = np.full(n_c, self.T0)
        self.acc_n = np.zeros((len(self.bal), n_c))
        self.boundary_out = dict.fromkeys(self.bal, 0.0)
        """Cumulative amount (component mass [kg], energy [J]) that left through the state
        boundaries."""
        self.rate_in = dict.fromkeys(self.bal, 0.0)
        """Cumulative amount that entered through the rate boundaries."""
        self.mech: MechanicsBlock | None = None
        self.u = np.zeros(0)
        if mechanics is not None:
            nm = self.n_m
            self.mech = MechanicsBlock(
                msh, facet_tags, mechanics, self.region_of[:nm], self.vol[:nm].copy()
            )
            self.u = np.zeros(self.mech.n_u)
            self.phi_n = self.phi.copy()
            self.ev_n = np.zeros(nm)
            self.pi_n = np.zeros(nm)
            self.T_n = np.zeros(nm)
            pad = np.zeros(n_c - nm)
            self.m_b = np.concatenate([self.mech.b, pad])
            self.m_invn = np.concatenate([self.mech.inv_n, pad])
            self.m_alpha3 = np.concatenate([3.0 * self.mech.alpha, pad])
            self.is_matrix = np.arange(n_c) < nm
        # coupled fractures: opening operators
        self.f_A: list[sp.csr_matrix | None] = []
        self.f_Q: list[sp.csr_matrix | None] = []
        self.f_ainit: list[FloatArray] = []
        self.f_sn0: list[float] = []
        self.seg_row = np.full(n_c, -1, dtype=np.int64)
        rows_all: list[sp.csr_matrix] = []
        off = 0
        for k, fr in enumerate(self.fractures):
            self.f_ainit.append(np.zeros(self.f_seg[k].size))
            self.f_sn0.append(0.0)
            if not fr.coupled:
                self.f_A.append(None)
                self.f_Q.append(None)
                continue
            if self.mech is None:
                raise ValueError("a coupled fracture needs mechanics")
            q_all = self.mech.facet_operator(facet_tags, fr.tag)
            mc = self.f_cell[k]
            qk = q_all[mc, :].tocsr()
            self.f_Q.append(qk)
            self.f_A.append((sp.diags(1.0 / self.f_len[k]) @ qk).tocsr())
            self.seg_row[self.f_seg[k]] = off + np.arange(mc.size)
            off += mc.size
            rows_all.append(self.f_A[-1])
        self.A_open = sp.vstack(rows_all).tocsr() if rows_all else None
        """Facet-mean opening ū of all coupled segments (rows in ``seg_row`` order)."""
        self.well_in = [dict.fromkeys(self.bal, 0.0) for _ in self.wells]
        """Cumulative net amount that entered through each well (production negative)."""

    def _setup_fractures(
        self,
        msh: Any,
        op: Any,
        cells: Any,
        tval: FloatArray,
        lval: FloatArray,
        geo: FloatArray,
        gv: FloatArray,
    ) -> None:
        """Append the fracture segments as cells and their connections."""
        self.f_seg: list[NDArray[np.int64]] = []
        self.f_cell: list[NDArray[np.int64]] = []
        self.f_len: list[FloatArray] = []
        self.f_state: list[EmbedmentState] = []
        self.ff0 = np.zeros(0, dtype=np.int64)
        self.ff1 = np.zeros(0, dtype=np.int64)
        self.ff_d0 = np.zeros(0)
        self.ff_d1 = np.zeros(0)
        self.dz_ff = np.zeros(0)
        if not self.fractures:
            return
        from dolfinx.mesh import entities_to_geometry

        fd = msh.topology.dim - 1
        rd = fd - 1  # ridges: what two segments share (vertices in 2D, edges in 3D)
        msh.topology.create_connectivity(fd, rd)
        msh.topology.create_connectivity(rd, msh.topology.dim)  # for entities_to_geometry
        f2r = msh.topology.connectivity(fd, rd)
        gx = msh.geometry.x
        gdm = msh.geometry.dim
        n0 = self.n_m
        xs, vols, regs = [], [], []
        c0s, c1s, ts, ls, geos, dzs = [], [], [], [], [], []
        ff = ([], [], [], [], [])  # type: tuple[list[Any], list[Any], list[Any], list[Any], list[Any]]
        for fr in self.fractures:
            fac = np.flatnonzero(self.facet_tag_of == fr.tag)
            if not fac.size:
                raise ValueError(f"fracture: no facets with tag {fr.tag}")
            seg = n0 + np.arange(fac.size)
            n0 += fac.size
            self.regions.append(fr.region)
            regs.append(np.full(fac.size, len(self.regions) - 1))
            length = np.asarray(op.area[fac], dtype=float)
            half = 0.5 if fr.half else 1.0
            xs.append(op.centre[fac])
            vols.append(half * fr.pack.a0 * length)
            # matrix–fracture: half-cell transmissibility of the facet
            mc = cells[fac, 0]
            c0s.append(mc)
            c1s.append(seg)
            ts.append(tval[fac])
            ls.append(lval[fac])
            geos.append(geo[fac])
            dzs.append((self.xc[mc] - op.centre[fac]) @ gv)
            # fracture–fracture: segments sharing a ridge (a vertex in 2D, an edge in 3D);
            # T = w/(d₀/C₀ + d₁/C₁), d the centre–ridge distances, w the ridge measure (1 in 2D)
            owner: dict[int, list[int]] = {}
            for j, f in enumerate(fac):
                for r in f2r.links(int(f)):
                    owner.setdefault(int(r), []).append(j)
            for ridge, js in owner.items():
                if len(js) < 2:
                    continue
                nodes = entities_to_geometry(msh, rd, np.array([ridge], dtype=np.int32))[0]
                ends = gx[nodes, :gdm]
                rc = ends.mean(axis=0)
                width = 1.0 if rd == 0 else float(np.linalg.norm(ends[-1] - ends[0]))
                for a_ in range(len(js)):
                    for b_ in range(a_ + 1, len(js)):
                        i0, i1 = js[a_], js[b_]
                        ff[0].append(seg[i0])
                        ff[1].append(seg[i1])
                        ff[2].append(float(np.linalg.norm(op.centre[fac[i0]] - rc)) / width)
                        ff[3].append(float(np.linalg.norm(op.centre[fac[i1]] - rc)) / width)
                        ff[4].append((op.centre[fac[i0]] - op.centre[fac[i1]]) @ gv)
            self.f_seg.append(seg)
            self.f_cell.append(np.asarray(mc, dtype=np.int64))
            self.f_len.append(length)
            self.f_state.append(EmbedmentState.zeros(fac.size))
        nf = n0 - self.n_m
        self.xc = np.vstack([self.xc, *xs])
        self.vol = np.concatenate([self.vol, *vols])
        self.region_of = np.concatenate([self.region_of, *regs])
        freg = [self.regions[k] for k in self.region_of[self.n_m :]]
        phi0 = np.concatenate(
            [
                np.full(sg.size, fr.pack.phi0)
                for fr, sg in zip(self.fractures, self.f_seg, strict=True)
            ]
        )
        self.phi = np.concatenate([self.phi, phi0])
        self.s_wi = np.concatenate([self.s_wi, [r.s_wi for r in freg]])
        self.rho_c_solid = np.concatenate(
            [self.rho_c_solid, [r.solid_density * r.solid_heat_capacity for r in freg]]
        )
        self.rho_s = np.concatenate([self.rho_s, [r.solid_density for r in freg]])
        self.lam_p = np.concatenate([np.zeros(self.n_m), [r.conductivity for r in freg]])
        self.slip = np.concatenate([self.slip, np.zeros(nf)])
        self.n_k = np.concatenate([self.n_k, np.zeros(nf)])
        self.tau = np.concatenate([self.tau, np.ones(nf)])
        for k in ("R", "I"):
            self.ql[k] = np.concatenate([self.ql[k], np.zeros(nf)])
            self.inv_pl[k] = np.concatenate([self.inv_pl[k], np.zeros(nf)])
        self.c0 = np.concatenate([self.c0, *c0s])
        self.c1 = np.concatenate([self.c1, *c1s])
        self.t_in = np.concatenate([self.t_in, *ts])
        self.l_in = np.concatenate([self.l_in, *ls])
        self.geo_in = np.concatenate([self.geo_in, *geos])
        self.dz_in = np.concatenate([self.dz_in, *dzs])
        self.ff0 = np.asarray(ff[0], dtype=np.int64)
        self.ff1 = np.asarray(ff[1], dtype=np.int64)
        self.ff_d0 = np.asarray(ff[2], dtype=float)
        self.ff_d1 = np.asarray(ff[3], dtype=float)
        self.dz_ff = np.asarray(ff[4], dtype=float)
        self.n_c = n0

    def _setup_reconstruction(self, centres: FloatArray) -> None:
        """Back cells and distances of the limited w reconstruction.

        For every matrix–matrix face (c0, c1): the neighbour of c0 opposite c1 (b0) and of c1
        opposite c0 (b1), found among the matrix–matrix neighbours by an alignment cosine
        > 0.99; −1 where there is none.
        """
        nf = self.n_mm
        c0, c1 = self.c0[:nf], self.c1[:nf]
        x = self.xc
        nbrs: list[list[int]] = [[] for _ in range(self.n_m)]
        for a, b in zip(c0, c1, strict=True):
            nbrs[int(a)].append(int(b))
            nbrs[int(b)].append(int(a))

        def back(cu: FloatArray, cd: FloatArray) -> NDArray[np.int64]:
            out = np.full(nf, -1, dtype=np.int64)
            for j in range(nf):
                u, dn = int(cu[j]), int(cd[j])
                e = x[u] - x[dn]
                e = e / np.linalg.norm(e)
                for m in nbrs[u]:
                    if m == dn:
                        continue
                    f = x[m] - x[u]
                    if float(e @ f) / float(np.linalg.norm(f)) > 0.99:
                        out[j] = m
                        break
            return out

        b0, b1 = back(c0, c1), back(c1, c0)
        h01 = np.linalg.norm(x[c1] - x[c0], axis=1)
        e01 = (x[c1] - x[c0]) / h01[:, None]
        self.r_b0, self.r_b1 = b0, b1
        self.r_h01 = h01
        self.r_hb0 = np.where(b0 >= 0, np.linalg.norm(x[np.maximum(b0, 0)] - x[c0], axis=1), 1.0)
        self.r_hb1 = np.where(b1 >= 0, np.linalg.norm(x[np.maximum(b1, 0)] - x[c1], axis=1), 1.0)
        self.r_d0 = np.einsum("ij,ij->i", centres[:, : x.shape[1]] - x[c0], e01)
        self.r_d1 = np.einsum("ij,ij->i", x[c1] - centres[:, : x.shape[1]], e01)

    def _face_w(self, w: Dual) -> tuple[Dual, Dual]:
        """Face values of w for upwind c0 and for upwind c1 on all interior faces of group 0
        (van Leer limited reconstruction on matrix–matrix faces)."""
        nf = self.n_mm
        n_all = self.c0.size
        c0, c1 = self.c0, self.c1

        def vl(su: Dual, sd: Dual) -> Dual:
            prod = su * sd
            # slopes below 1e-12 per metre count as flat (underflow of the quotient otherwise)
            pos = prod.v > 1e-24
            den = su + sd
            den_safe = Dual.where(pos, den, Dual(np.ones_like(den.v)))
            return Dual.where(pos, 2.0 * prod / den_safe, Dual(np.zeros_like(den.v)))

        mm = np.arange(n_all) < nf
        pad = np.zeros(n_all - nf)
        out = []
        for cu, cd, bk, hb, d, su_side, sd_side, sb_side in (
            (c0, c1, self.r_b0, self.r_hb0, self.r_d0, 0, 1, 2),
            (c1, c0, self.r_b1, self.r_hb1, self.r_d1, 1, 0, 3),
        ):
            bsafe = np.concatenate([np.where(bk >= 0, bk, cu[:nf]), cu[nf:]])
            has = np.concatenate([bk >= 0, np.zeros(n_all - nf, dtype=bool)]) & mm
            wu = w.take(cu, su_side)
            wd = w.take(cd, sd_side)
            wb = w.take(bsafe, sb_side)
            hbf = np.concatenate([hb, np.ones(n_all - nf)])
            h01 = np.concatenate([self.r_h01, np.ones(n_all - nf)])
            df = np.concatenate([d, pad])
            slope = vl((wu - wb) / hbf, (wd - wu) / h01)
            out.append(Dual.where(has, wu + slope * df, wu))
        return out[0], out[1]

    def _fracture_fields(self, p: Dual) -> dict[str, Dual]:
        """Pore and solid volume factors, conductivity and λ_p a of all cells (matrix: φ, 1 − φ,
        0, 0) with their p-derivatives (complex step in σ'_n)."""
        n = self.n_c
        out = {
            "phi": [self.phi.copy(), np.zeros(n)],
            "solid": [1.0 - self.phi, np.zeros(n)],
            "cond": [np.zeros(n), np.zeros(n)],
            "lama": [np.zeros(n), np.zeros(n)],
        }
        h = 1e-30
        dua = {key: np.zeros(n) for key in out}
        for k, (fr, seg, st) in enumerate(
            zip(self.fractures, self.f_seg, self.f_state, strict=True)
        ):
            half = 0.5 if fr.half else 1.0
            if fr.coupled:
                # aperture from the face opening ū (complex step in ū), σ'_n = g(a)
                a_u, sig, dsig = self._coupled_state(k)
                a_c = a_u + 2j * h
                r = pack_response(fr.pack, sig + 1j * h * 2.0 * dsig, st.h_p, st.h_c(fr.pack))
                v_s = (1.0 - r["phi"]) * r["a"]  # solid in the gap (pack law)
                phi_g = 1.0 - v_s / a_c
                k_g = fr.pack.beta_k * fr.pack.d**2 * phi_g**3 / (180.0 * (1.0 - phi_g) ** 2)
                vals = {
                    "phi": (a_c - v_s) / fr.pack.a0,
                    "solid": v_s / fr.pack.a0,
                    "cond": half * k_g * a_c,
                    "lama": half * self.lam_p[seg] * a_c,
                }
                for key, v in vals.items():
                    out[key][0][seg] = np.real(v)
                    dua[key][seg] = np.imag(v) / h  # d/dū
                continue
            sn = _value(fr.normal_stress, self.t) - p.v[seg]
            r = pack_response(fr.pack, sn + 1j * h, st.h_p, st.h_c(fr.pack))
            m = r["a"] / fr.pack.a0
            vals = {
                "phi": m * r["phi"] / 1.0,
                "solid": m * (1.0 - r["phi"]),
                "cond": half * r["cond"],
                "lama": half * self.lam_p[seg] * r["a"],
            }
            for key, v in vals.items():
                out[key][0][seg] = np.real(v)
                out[key][1][seg] = -np.imag(v) / h  # d/dp = −d/dσ'_n
        res = {}
        for key, (v, dv) in out.items():
            dd: dict[Any, Any] = {"p": dv}
            if np.any(dua[key]):
                dd["ua"] = dua[key]
            res[key] = Dual(v, dd)
        return res

    def _coupled_state(self, k: int) -> tuple[FloatArray, FloatArray, FloatArray]:
        """Aperture a = a_init + 2ū, σ'_n = g(a) and dσ'_n/dū of coupled fracture k."""
        fr, st = self.fractures[k], self.f_state[k]
        a_mat = self.f_A[k]
        assert a_mat is not None
        a_u = self.f_ainit[k] + 2.0 * np.asarray(a_mat @ self.u, dtype=float)
        sig, dsda = pack_stress(fr.pack, a_u, st.h_p, st.h_c(fr.pack))
        return a_u, sig, 2.0 * dsda

    def apertures(self) -> list[FloatArray]:
        """Current aperture of each fracture's segments [m] (full aperture)."""
        out = []
        for k, (fr, seg, st) in enumerate(
            zip(self.fractures, self.f_seg, self.f_state, strict=True)
        ):
            if fr.coupled:
                out.append(self._coupled_state(k)[0])
                continue
            sn = _value(fr.normal_stress, self.t) - self.p[seg]
            out.append(np.asarray(pack_response(fr.pack, sn, st.h_p, st.h_c(fr.pack))["a"]))
        return out

    def _update_embedment(self, dt: float) -> None:
        """Lagged plastic and creep embedment after a converged step."""
        for k, (fr, seg) in enumerate(zip(self.fractures, self.f_seg, strict=True)):
            if fr.coupled:
                sn = self._coupled_state(k)[1]
            else:
                sn = _value(fr.normal_stress, self.t) - self.p[seg]
            self.f_state[k] = update_embedment(fr.pack, self.f_state[k], sn, self.T[seg], dt)

    # ---------------------------------------------------------------- state
    def set_initial(
        self,
        p: Any,
        w: Any = 0.0,
        s_g: Any = 0.0,
        temperature: Any = None,
        r_R: Any = 0.0,
        r_I: Any = 0.0,
    ) -> None:
        """Initial state; with dissolution also the dissolved ratios r_R, r_I (a consistent
        state has S_g = 0 and r_R/H_R + r_I/H_I ≤ 1, or S_g > 0 and the equilibrium values)."""
        n = self.n_c
        self.p = np.broadcast_to(np.asarray(p, dtype=float), (n,)).copy()
        w = np.broadcast_to(np.asarray(w, dtype=float), (n,)).copy()
        if temperature is not None:
            self.T = np.broadcast_to(np.asarray(temperature, dtype=float), (n,)).copy()
        if self.diss is not None:
            self.s = np.broadcast_to(np.asarray(s_g, dtype=float), (n,)).copy()
            self.w = w
            self.rR = np.broadcast_to(np.asarray(r_R, dtype=float), (n,)).copy()
            self.rI = np.broadcast_to(np.asarray(r_I, dtype=float), (n,)).copy()
            self._derive()
        elif self.oil_shale:
            sg = np.broadcast_to(np.asarray(s_g, dtype=float), (n,)).copy()
            self.a, self.b = sg * (1.0 - w), sg * w
            self._derive()
        else:
            self.w = w
        for i, wl in enumerate(self.wells):
            wi = self.w_index[i]
            pc = float(np.sum(wi * self.p[self.w_cells[i]]) / np.sum(wi))
            self.pw[i] = pc if wl.bhp0 is None else float(wl.bhp0)
        if self.mech is not None:
            # reference state: u = 0 and σ'₀ in equilibrium with π₀, T₀
            nm = self.n_m
            self.u[:] = 0.0
            self.phi_n = self.phi.copy()
            self.ev_n = np.zeros(nm)
            for k, fr in enumerate(self.fractures):
                if fr.coupled:
                    # in-situ total normal stress and the pack aperture it holds
                    sn0 = _value(fr.normal_stress, 0.0)
                    self.f_sn0[k] = sn0
                    pf = self.p[self.f_seg[k]]
                    self.f_ainit[k] = np.asarray(pack_response(fr.pack, sn0 - pf)["a"], float)
            d0 = self._cell()
            self.pi_n = d0["pi"].v[:nm].copy()
            self.T_n = self.T[:nm].copy()
            e0 = d0["eads"].v[:nm].copy() if "eads" in d0 else None
            self.mech.set_reference(self.pi_n, self.T_n, e0)
        self.commit()

    def _derive(self) -> None:
        if self.diss is not None:
            self.sg = self.s.copy()
            return
        self.sg = self.a + self.b
        self.w = self.b / (self.sg + EPS_W)

    def commit(self) -> None:
        d = self._cell()
        self.acc_n = np.array([q.v for q in self._accumulation(d)])
        if self.mech is not None:
            nm = self.n_m
            self.phi_n = np.where(self.is_matrix, d["phi"].v, self.phi_n)
            self.ev_n = self.mech.ev(self.u)
            self.pi_n = d["pi"].v[:nm].copy()
            self.T_n = self.T[:nm].copy()

    def _pi_values(self) -> FloatArray:
        """Equivalent pore pressure π per cell."""
        return np.asarray(self._cell()["pi"].v, dtype=float)

    # ---------------------------------------------------------------- cell quantities
    def _law(self, s: Dual) -> tuple[Dual, Dual, Dual]:
        n = self.n_c
        kro, krg, pc = np.ones(n), np.ones(n), np.zeros(n)
        dkro, dkrg, dpc = np.zeros(n), np.zeros(n), np.zeros(n)
        for k, r in enumerate(self.regions):
            m = self.region_of == k
            if not m.any() or r.law is None:
                continue
            span = 1.0 - r.s_wi
            s_l = (span - s.v[m]) / span
            x, dx = r.law.relperm_liquid(s_l)
            y, dy = r.law.relperm_gas(s_l)
            kro[m], dkro[m] = x, -dx / span
            krg[m], dkrg[m] = y, -dy / span
            if r.capillarity:
                c, dc = r.law.capillary_pressure(s_l)
                pc[m], dpc[m] = c, -dc / span

        def chain(v: FloatArray, dv: FloatArray) -> Dual:
            return Dual(v, {k: dv * x for k, x in s.d.items()})

        return chain(kro, dkro), chain(krg, dkrg), chain(pc, dpc)

    def _cell(self) -> dict[str, Any]:
        n = self.n_c
        one = np.ones(n)
        p = Dual(self.p, {"p": one})
        T = Dual(self.T, {"T": one}) if self.therm else Dual(self.T)
        d: dict[str, Any] = {"p": p, "T": T}
        if self.diss is not None:
            assert self.oil is not None
            sg = Dual(self.s, {"s": one})
            w = Dual(self.w, {"w": one})
            r_r = Dual(self.rR, {"rR": one})
            r_i = Dual(self.rI, {"rI": one})
            kro, krg, pc = self._law(sg)
            pg = p + pc
            r_tot = r_r + r_i
            rs = r_tot * float(self.diss.rs_per_r or 0.0)
            rsv = np.maximum(rs.v, 0.0)
            d.update(sg=sg, so=1.0 - self.s_wi - sg, kro=kro, krg=krg, pc=pc, r_R=r_r, r_I=r_i)
            d["ro"] = _prop(self.oil.evaluate("density", p.v, T.v, rsv), p, T, rs)
            d["mo"] = _prop(self.oil.evaluate("viscosity", p.v, T.v, rsv), p, T, rs)
            if self.therm:
                d["ho"] = _prop(self.oil.evaluate("enthalpy", p.v, T.v, rsv), p, T, rs)
            inv = 1.0 / (1.0 + r_tot)
            d["xo"] = {"o": inv, "R": r_r * inv, "I": r_i * inv}
            # equilibrium conditions
            h = {k: _pt(self.diss.solubility[k].evaluate(pg.v, T.v), pg, T) for k in ("R", "I")}
            u_r, u_i = r_r / h["R"], r_i / h["I"]
            m_r, m_i = self.diss.molar_mass
            # y_I(w) of the unclipped w (Newton iterates may leave [0, 1] by ≤ 1e-6): its
            # derivative must not vanish there, since E_B is the only equation in w where the
            # gas is absent
            wv = w.v
            den = (1.0 - wv) / m_r + wv / m_i
            y_i = Dual((wv / m_i) / den, {"w": (1.0 / (m_i * m_r)) / den**2})
            g = 1.0 - u_r - u_i
            d["eqA"] = Dual.where(sg.v <= g.v, sg, g)
            d["eqB"] = u_i - y_i * (u_r + u_i)
        elif self.oil_shale:
            a = Dual(self.a, {"a": one})
            b = Dual(self.b, {"b": one})
            sg = a + b
            den = self.sg + EPS_W
            w = Dual(self.w, {"a": -self.b / den**2, "b": (self.a + EPS_W) / den**2})
            kro, krg, pc = self._law(sg)
            assert self.oil is not None
            rs = Dual(np.full(n, self.rs))
            d.update(a=a, b=b, sg=sg, so=1.0 - self.s_wi - sg, kro=kro, krg=krg, pc=pc)
            d["ro"] = _prop(self.oil.evaluate("density", p.v, T.v, rs.v), p, T, rs)
            d["mo"] = _prop(self.oil.evaluate("viscosity", p.v, T.v, rs.v), p, T, rs)
            if self.therm:
                d["ho"] = _prop(self.oil.evaluate("enthalpy", p.v, T.v, rs.v), p, T, rs)
            pg = p + pc
        else:
            w = Dual(self.w, {"w": one})
            d.update(sg=Dual(self.sg * one), krg=Dual(one), so=Dual(np.zeros(n)))
            pg = p
        d.update(w=w, pg=pg)
        if self.fractures:
            d.update(self._fracture_fields(p))
        else:
            d["phi"] = Dual(self.phi)
            d["solid"] = Dual(1.0 - self.phi)
        # equivalent pore pressure: gas pressure (gas shale), p_o + S_g p_c (oil shale)
        d["pi"] = p + d["sg"] * d["pc"] if self.oil_shale else p
        if self.mech is not None:
            # Lagrangian porosity of the matrix cells
            nm = self.n_m
            ev = np.zeros(n)
            ev[:nm] = self.mech.ev(self.u)
            ev_d = Dual(ev, {"ev": self.is_matrix.astype(float)})
            pi_n = np.zeros(n)
            pi_n[:nm] = self.pi_n
            t_n = np.zeros(n)
            t_n[:nm] = self.T_n
            ev_n = np.zeros(n)
            ev_n[:nm] = self.ev_n
            phi_m = (
                Dual(self.phi_n)
                + (ev_d - ev_n) * self.m_b
                + (d["pi"] - pi_n) * self.m_invn
                - (T - t_n) * ((self.m_b - self.phi_n) * self.m_alpha3)
            )
            d["phi"] = Dual.where(self.is_matrix, phi_m, d["phi"])
            d["solid"] = Dual.where(self.is_matrix, 1.0 - phi_m, d["solid"])
            if np.any(self.n_k):
                # k = k₀ (φ/φ₀)^{n_k} of the matrix cells
                ratio = phi_m.v / self.phi
                mult = np.where(self.is_matrix, ratio**self.n_k, 1.0)
                fac = np.where(self.is_matrix, self.n_k * mult / phi_m.v, 0.0)
                d["kmult"] = Dual(mult, {k_: fac * dv for k_, dv in phi_m.d.items()})
        # properties at w clipped to [0, 1]: Newton iterates may leave the range slightly
        # the converged w of a cell without injectant is exactly 0
        wv = np.clip(w.v, 0.0, 1.0)
        inside = (w.v >= 0.0) & (w.v <= 1.0)
        # w as seen by the properties: clipped, with zero derivative outside [0, 1]
        wp = Dual(wv, {k: np.where(inside, v, 0.0) for k, v in w.d.items()})
        d["rg"] = _prop(self.gas.evaluate("density", pg.v, T.v, wv), pg, T, wp)
        d["mg"] = _prop(self.gas.evaluate("viscosity", pg.v, T.v, wv), pg, T, wp)
        if self.therm:
            d["hg"] = _prop(self.gas.evaluate("enthalpy", pg.v, T.v, wv), pg, T, wp)
        if self.adsorbing:
            f = {
                k: _prop(self.gas.evaluate(f"fugacity_{k}", pg.v, T.v, wv), pg, T, wp)
                for k in ("R", "I")
            }
            lang = 1.0 + f["R"] * self.inv_pl["R"] + f["I"] * self.inv_pl["I"]
            for k in ("R", "I"):
                q = f[k] * (self.ql[k] * self.inv_pl[k]) / lang
                d[f"ads_{k}"] = q * ((1.0 - self.phi) * self.rho_s * self.m_group[k])
            if self.mech is not None and self.mech.has_ads:
                # adsorption strain Σ ε_L,κ θ_κ
                el = np.zeros((n, 2))
                el[: self.n_m] = self.mech.eps_l
                th_r = f["R"] * self.inv_pl["R"] / lang
                th_i = f["I"] * self.inv_pl["I"] / lang
                d["eads"] = th_r * el[:, 0] + th_i * el[:, 1]
        if np.any(self.slip > 0.0):
            d["slip"] = 1.0 + self.slip * (1.0 / pg)
        return d

    def _accumulation(self, d: dict[str, Any]) -> list[Dual]:
        """Amount per unit volume of each balance (components, then energy)."""
        phi = d["phi"]
        rg = d["rg"]
        if self.diss is not None:
            so_ro = phi * d["so"] * d["ro"]
            sg_rg = phi * d["sg"] * rg
            xo = d["xo"]
            out = {
                "o": so_ro * xo["o"],
                "R": so_ro * xo["R"] + sg_rg * (1.0 - d["w"]),
                "I": so_ro * xo["I"] + sg_rg * d["w"],
            }
        elif self.oil_shale:
            out = {"o": phi * d["so"] * d["ro"], "R": phi * rg * d["a"], "I": phi * rg * d["b"]}
        else:
            sg, w = d["sg"], d["w"]
            out = {"R": phi * sg * rg * (1.0 - w), "I": phi * sg * rg * w}
        if self.adsorbing:
            out["R"] = out["R"] + d["ads_R"]
            out["I"] = out["I"] + d["ads_I"]
        res = [out[c] for c in self.comps]
        if self.therm:
            th = self.therm
            dT = d["T"] - th.t_ref
            e = (d["solid"] * self.rho_c_solid) * dT
            e = e + (phi * self.s_wi * th.water_density * th.water_heat_capacity) * dT
            e = e + phi * d["sg"] * (rg * d["hg"] - d["pg"])
            if self.oil_shale:
                e = e + phi * d["so"] * (d["ro"] * d["ho"] - d["p"])
            res.append(e)
        return res

    def _boundary_state(self, b: ShaleStateBoundary) -> dict[str, float]:
        t = self.t
        p, w, sg = _value(b.p, t), _value(b.w, t), _value(b.s_g, t)
        T = self.T0 if b.temperature is None else _value(b.temperature, t)
        tt = np.array([T])
        out: dict[str, float] = {"p": p, "w": w, "T": T}
        r = self.regions[b.region]
        if self.oil_shale:
            assert r.law is not None and self.oil is not None
            span = 1.0 - r.s_wi
            s_l = np.array([(span - sg) / span])
            krg = float(r.law.relperm_gas(s_l)[0][0])
            pc = float(r.law.capillary_pressure(s_l)[0][0]) if r.capillarity else 0.0
            rs = np.array([self.rs])
            if self.diss is not None:
                rr, ri = _value(b.r_R, t), _value(b.r_I, t)
                rs = np.array([(rr + ri) * float(self.diss.rs_per_r or 0.0)])
                inv = 1.0 / (1.0 + rr + ri)
                out.update(xo_o=inv, xo_R=rr * inv, xo_I=ri * inv)
            out["ro"] = float(self.oil.evaluate("density", p, tt, rs).value[0])
            out["mo"] = float(self.oil.evaluate("viscosity", p, tt, rs).value[0])
            out["kro"] = float(r.law.relperm_liquid(s_l)[0][0])
            if self.therm:
                out["ho"] = float(self.oil.evaluate("enthalpy", p, tt, rs).value[0])
        else:
            krg, pc = 1.0, 0.0
        out["pg"] = p + pc
        out["krg"] = krg
        for key, name in (("rg", "density"), ("mg", "viscosity"), ("hg", "enthalpy")):
            if key == "hg" and not self.therm:
                continue
            out[key] = float(self.gas.evaluate(name, p + pc, tt, w).value[0])
        return out

    # ---------------------------------------------------------------- assembly
    def assemble(self, dt: float) -> tuple[FloatArray, sp.csr_matrix, dict[str, FloatArray]]:
        """Residual (ne·n_c), Jacobian, and the boundary outflow of each balance per facet."""
        d = self._cell()
        n, ne, nv = self.n_c, self.ne, self.nv
        vidx = {v: j for j, v in enumerate(self.vars)}
        res = np.zeros((ne, n))
        rows: list[FloatArray] = []
        cols: list[FloatArray] = []
        vals: list[FloatArray] = []

        ev_rows: list[FloatArray] = []
        ev_cols: list[FloatArray] = []
        ev_vals: list[FloatArray] = []
        self._aux: dict[str, tuple[list[Any], list[Any], list[Any]]] = {
            "ev": (ev_rows, ev_cols, ev_vals),
            "ua": ([], [], []),
        }

        def add(k: int, r_cells: Any, var: str, c_cells: Any, v: Any) -> None:
            if var in self._aux:
                # ∂R/∂ε_v or ∂R/∂ū of a cell, chained to u later
                lr, lc, lv = self._aux[var]
                lr.append(np.asarray(r_cells) * ne + k)
                lc.append(np.asarray(c_cells))
                lv.append(np.asarray(v, dtype=float))
                return
            rows.append(np.asarray(r_cells) * ne + k)
            cols.append(np.asarray(c_cells) * nv + vidx[var])
            vals.append(np.asarray(v, dtype=float))

        cell = np.arange(n)
        for k, q in enumerate(self._accumulation(d)):
            res[k] += self.vol * (q.v - self.acc_n[k]) / dt
            for var, dv in q.d.items():
                add(k, cell, str(var), cell, self.vol * dv / dt)
        if self.diss is not None:
            # local equilibrium conditions
            for name in ("eqA", "eqB"):
                k = self.eqs.index(name)
                q = d[name]
                res[k] += q.v
                for var, dv in q.d.items():
                    add(k, cell, str(var), cell, dv)

        back: dict[int, Any] = {}

        def face_add(k: int, f: Dual, c0: Any, c1: Any | None) -> None:
            np.add.at(res[k], c0, f.v)
            if c1 is not None:
                np.add.at(res[k], c1, -f.v)
            for key, dv in f.d.items():
                side, var = cast("tuple[int, str]", key)
                cc = c0 if side == 0 else (c1 if side == 1 else back[side])
                add(k, c0, var, cc, dv)
                if c1 is not None:
                    add(k, c1, var, cc, -dv)

        phases: list[tuple[str, Dual, Dual, Dual, Dual, Any, dict[str, Any]]] = []
        if self.oil_shale:
            one = Dual(np.ones(n))
            ofr = d["xo"] if self.diss is not None else {"o": one}
            phases.append(("o", d["ro"], d["mo"], d["kro"], d["p"], d.get("ho"), ofr))
        w = d["w"]
        if self.diss is not None:
            gfr = {"R": 1.0 - w, "I": w}
        elif self.oil_shale:
            # ξ_R = a/(S_g + ε), ξ_I = b/(S_g + ε): each exactly zero where its amount is
            # (1 − w with the regularised w is not)
            den = d["sg"] + EPS_W
            gfr = {"R": d["a"] / den, "I": d["b"] / den}
        else:
            gfr = {"R": 1.0 - w, "I": w}
        krg_eff = d["krg"] * d["slip"] if "slip" in d else d["krg"]
        phases.append(("g", d["rg"], d["mg"], krg_eff, d["pg"], d.get("hg"), gfr))
        out_rate = {e: np.zeros(self.f_b.size) for e in self.bal}
        bstates = [self._boundary_state(b) for b in self.b_of]
        iE = self.eqs.index("E") if self.therm else -1
        c0, c1, cb = self.c0, self.c1, self.cb
        keys = {"o": ("ro", "mo", "kro", "p", "ho"), "g": ("rg", "mg", "krg", "pg", "hg")}
        t_int: Any = self.t_in
        t_bnd: Any = self.t_b
        if "kmult" in d:
            # harmonic mean between matrix cells, the matrix cell's factor elsewhere
            km = d["kmult"]
            m0, m1 = km.take(c0, 0), km.take(c1, 1)
            mf = np.arange(c0.size) >= self.n_mm
            t_int = Dual.where(mf, m0, (2.0 * m0 * m1) / (m0 + m1)) * self.t_in
            t_bnd = km.take(self.cb, 0) * self.t_b
        groups: list[tuple[Any, Any, Any, FloatArray]] = [(c0, c1, t_int, self.dz_in)]
        if self.ff0.size:
            # along the fractures: T = 1/[(ℓ₀/2)/C₀ + (ℓ₁/2)/C₁] with C(p_f)
            cf = d["cond"]
            t_ff = 1.0 / (self.ff_d0 / cf.take(self.ff0, 0) + self.ff_d1 / cf.take(self.ff1, 1))
            groups.append((self.ff0, self.ff1, t_ff, self.dz_ff))
        phase_flux: Dual | None
        for ph, rho, mu, kr, pa, h, fracs in phases:
            lam = rho * kr / mu
            # interior faces (matrix–matrix, matrix–fracture), then fracture–fracture
            for ig, (g0, g1, trans, dz) in enumerate(groups):
                rbar = 0.5 * (rho.take(g0, 0) + rho.take(g1, 1))
                dphi = pa.take(g0, 0) - pa.take(g1, 1) - rbar * dz
                cond = dphi.v >= 0.0
                phase_flux = None
                recon = ph == "g" and ig == 0 and self.w_scheme != "upwind"
                if recon:
                    # limited reconstruction of w at the faces
                    wf0, wf1 = self._face_w(w)
                    wf = Dual.where(cond, wf0, wf1)
                    lam_up = Dual.where(cond, lam.take(g0, 0), lam.take(g1, 1))
                    nf = self.n_mm
                    n_all = g0.size
                    back[2] = np.concatenate(
                        [np.where(self.r_b0 >= 0, self.r_b0, g0[:nf]), g0[nf:]]
                    )[:n_all]
                    back[3] = np.concatenate(
                        [np.where(self.r_b1 >= 0, self.r_b1, g1[:nf]), g1[nf:]]
                    )[:n_all]
                for comp, xi in fracs.items():
                    if recon:
                        xf = wf if comp == "I" else 1.0 - wf
                        f = lam_up * xf * (dphi * trans)
                        face_add(self.comps.index(comp), f, g0, g1)
                        phase_flux = f if phase_flux is None else phase_flux + f
                        continue
                    mob = lam * xi
                    up = Dual.where(cond, mob.take(g0, 0), mob.take(g1, 1))
                    f = up * (dphi * trans)
                    face_add(self.comps.index(comp), f, g0, g1)
                    phase_flux = f if phase_flux is None else phase_flux + f
                if self.therm and phase_flux is not None:
                    h_up = Dual.where(cond, h.take(g0, 0), h.take(g1, 1))
                    face_add(iE, h_up * phase_flux, g0, g1)
            # Dirichlet faces
            if self.f_b.size:
                kr_, km, kk, kp, kh = keys[ph]
                rb = np.array([s[kr_] for s in bstates])
                mb = np.array([s[km] for s in bstates])
                krb = np.array([s[kk] for s in bstates])
                pb = np.array([s[kp] for s in bstates])
                wb = np.array([s["w"] for s in bstates])
                xob = {
                    c: np.array([s.get(f"xo_{c}", 1.0 if c == "o" else 0.0) for s in bstates])
                    for c in ("o", "R", "I")
                }
                # boundary gravity term with the cell density, as TwoPhaseFV
                dphi = pa.take(cb, 0) - pb - rho.take(cb, 0) * self.dz_b
                outflow = dphi.v >= 0.0
                lam_b = rb * krb / mb
                phase_flux = None
                for comp, xi in fracs.items():
                    xib = xob[comp] if ph == "o" else {"R": 1.0 - wb, "I": wb}[comp]
                    mob = (lam * xi).take(cb, 0)
                    up = Dual.where(outflow, mob, Dual(lam_b * xib))
                    f = up * (dphi * t_bnd)
                    face_add(self.comps.index(comp), f, cb, None)
                    out_rate[comp] = out_rate[comp] + f.v
                    phase_flux = f if phase_flux is None else phase_flux + f
                if self.therm and phase_flux is not None:
                    hb = np.array([s[kh] for s in bstates])
                    h_up = Dual.where(outflow, h.take(cb, 0), Dual(hb))
                    fe = h_up * phase_flux
                    face_add(iE, fe, cb, None)
                    out_rate["E"] = out_rate["E"] + fe.v
        if self.diffusivity > 0.0:
            # Fick: J_I = −φ S_g τ ρ_g D ∇w, J_R = −J_I; interior faces only
            a_cell = d["sg"] * (self.phi * self.tau)
            a0, a1 = a_cell.take(c0, 0), a_cell.take(c1, 1)
            # harmonic mean; zero (with zero derivatives) where both cells hold no gas, which
            # the dissolution mode allows (S_g = 0)
            den = a0 + a1
            has = den.v > 1e-30
            den_safe = Dual.where(has, den, Dual(np.ones_like(den.v)))
            harm = Dual.where(has, (2.0 * a0 * a1) / den_safe, Dual(np.zeros_like(den.v)))
            rbar = 0.5 * (d["rg"].take(c0, 0) + d["rg"].take(c1, 1))
            jd = harm * rbar * (w.take(c0, 0) - w.take(c1, 1)) * (self.diffusivity * self.geo_in)
            face_add(self.comps.index("I"), jd, c0, c1)
            face_add(self.comps.index("R"), -jd, c0, c1)
        if self.therm:
            tc = d["T"]
            fc = (tc.take(c0, 0) - tc.take(c1, 1)) * self.l_in
            face_add(iE, fc, c0, c1)
            if self.ff0.size:
                la = d["lama"]
                t_e = 1.0 / (self.ff_d0 / la.take(self.ff0, 0) + self.ff_d1 / la.take(self.ff1, 1))
                face_add(
                    iE, (tc.take(self.ff0, 0) - tc.take(self.ff1, 1)) * t_e, self.ff0, self.ff1
                )
            if self.f_b.size:
                tb = np.array([s["T"] for s in bstates])
                fcb = (tc.take(cb, 0) - tb) * self.l_b
                face_add(iE, fcb, cb, None)
                out_rate["E"] = out_rate["E"] + fcb.v
        for b, facets in self.rates:
            k = self.comps.index(b.component)
            area = self.op.area[facets]
            r = _value(b.rate, self.t)
            np.add.at(res[k], self.op.cells[facets, 0], -r * area)
            if self.therm:
                np.add.at(res[iE], self.op.cells[facets, 0], -r * self._rate_enthalpy(b) * area)
        res_w = np.zeros(self.nw)
        if self.nw:
            self._assemble_wells(d, phases, res, res_w, rows, cols, vals, vidx)
        jac = sp.csr_matrix(
            (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
            shape=(ne * n + self.nw, nv * n + self.nw),
        )
        r_flow = np.concatenate([res.T.reshape(-1), res_w])
        if self.mech is None:
            return r_flow, jac, out_rate
        return self._couple_mechanics(d, r_flow, jac, ev_rows, ev_cols, ev_vals, vidx, out_rate, dt)

    def _couple_mechanics(
        self,
        d: dict[str, Any],
        r_flow: FloatArray,
        jac: sp.csr_matrix,
        ev_rows: list[FloatArray],
        ev_cols: list[FloatArray],
        ev_vals: list[FloatArray],
        vidx: dict[str, int],
        out_rate: dict[str, FloatArray],
        dt: float,
    ) -> tuple[FloatArray, sp.csr_matrix, dict[str, FloatArray]]:
        """Monolithic residual and Jacobian with the displacement block."""
        mech = self.mech
        assert mech is not None
        n, nv, nm = self.n_c, self.nv, self.n_m
        n_rows, n_cols = jac.shape
        pi = d["pi"]
        eads = d.get("eads")
        r_u, juu, jup, jut = mech.assemble(
            self.u, pi.v[:nm], self.T[:nm], self.t, dt, None if eads is None else eads.v[:nm]
        )
        cells = np.arange(nm)

        def chain(x: Dual) -> sp.csr_matrix:
            """d(cell quantity)/d(unknowns) of the matrix cells, (nm × n_cols)."""
            rr, cc, vv = [cells], [cells], [np.zeros(nm)]
            for var, dv in x.d.items():
                rr.append(cells)
                cc.append(cells * nv + vidx[str(var)])
                vv.append(np.asarray(dv, dtype=float)[:nm])
            return sp.csr_matrix(
                (np.concatenate(vv), (np.concatenate(rr), np.concatenate(cc))),
                shape=(nm, n_cols),
            )

        j_uf = jup @ chain(pi)
        if eads is not None and mech.last_jue is not None:
            j_uf = j_uf + mech.last_jue @ chain(eads)
        if self.therm:
            p_t = sp.csr_matrix((np.ones(nm), (cells, cells * nv + vidx["T"])), shape=(nm, n_cols))
            j_uf = j_uf + jut @ p_t
        if ev_rows:
            e_ev = sp.csr_matrix(
                (np.concatenate(ev_vals), (np.concatenate(ev_rows), np.concatenate(ev_cols))),
                shape=(n_rows, n),
            )[:, :nm]
            j_fu = e_ev @ sp.diags(1.0 / mech.vol) @ mech.D
        else:
            j_fu = sp.csr_matrix((n_rows, mech.n_u))
        ua_r, ua_c, ua_v = self._aux["ua"]
        if ua_r and self.A_open is not None:
            # ∂R/∂ū of the coupled segments, ū = A u
            cc_ = self.seg_row[np.concatenate(ua_c)]
            on = cc_ >= 0  # entries of other cells carry zero derivatives
            e_ua = sp.csr_matrix(
                (np.concatenate(ua_v)[on], (np.concatenate(ua_r)[on], cc_[on])),
                shape=(n_rows, self.A_open.shape[0]),
            )
            j_fu = j_fu + e_ua @ self.A_open
        # face load of the coupled fractures: R_u −= Qᵀ (π_f + σ'_n − S_n0)
        keep = sp.diags(mech.free.astype(float))
        for k, fr in enumerate(self.fractures):
            if not fr.coupled:
                continue
            qk, ak = self.f_Q[k], self.f_A[k]
            assert qk is not None and ak is not None
            seg = self.f_seg[k]
            _a, sig, dsig = self._coupled_state(k)
            load = pi.v[seg] + sig - self.f_sn0[k]
            r_u = r_u - mech.free * np.asarray(qk.T @ load, dtype=float)
            juu = (juu - keep @ qk.T @ sp.diags(dsig) @ ak).tocsr()
            rr2, cc2, vv2 = [], [], []
            for var, dv in pi.d.items():
                rr2.append(np.arange(seg.size))
                cc2.append(seg * nv + vidx[str(var)])
                vv2.append(np.asarray(dv, dtype=float)[seg])
            p_seg = sp.csr_matrix(
                (np.concatenate(vv2), (np.concatenate(rr2), np.concatenate(cc2))),
                shape=(seg.size, n_cols),
            )
            j_uf = j_uf - keep @ qk.T @ p_seg
        full = sp.bmat([[jac, j_fu], [j_uf, juu]], format="csr")
        return np.concatenate([r_flow, r_u]), full, out_rate

    # ---------------------------------------------------------------- wells
    def _period(self, i: int) -> WellPeriod:
        return self.wells[i].schedule[self.w_period[i]]

    def _bhp_target(self, i: int) -> float:
        per = self._period(i)
        if self.w_switched[i]:
            assert per.limit is not None
            return float(per.limit)
        return float(per.target)

    def _assemble_wells(
        self,
        d: dict[str, Any],
        phases: list[tuple[str, Dual, Dual, Dual, Dual, Any, dict[str, Any]]],
        res: FloatArray,
        res_w: FloatArray,
        rows: list[FloatArray],
        cols: list[FloatArray],
        vals: list[FloatArray],
        vidx: dict[str, int],
    ) -> None:
        """Connection terms in the cell balances and the well equations."""
        n, ne, nv = self.n_c, self.ne, self.nv
        iE = self.eqs.index("E") if self.therm else -1

        def cols_of(key: Any, cc: Any) -> Any:
            if key[0] == "W":
                return np.full(np.size(cc), nv * n + key[1])
            return np.asarray(cc) * nv + vidx[key[1]]

        aux = getattr(self, "_aux", {})

        def put(r: Any, key: Any, cc: Any, dv: Any) -> None:
            if key[0] != "W" and key[1] in aux:
                lr, lc, lv = aux[key[1]]
                lr.append(np.asarray(r))
                lc.append(np.asarray(cc))
                lv.append(np.asarray(dv, dtype=float))
                return
            rows.append(np.asarray(r))
            cols.append(cols_of(key, cc))
            vals.append(np.asarray(dv, dtype=float))

        def add_cells(k: int, f: Dual, cc: Any) -> None:
            """f (outflow from the cells cc) into balance k."""
            np.add.at(res[k], cc, f.v)
            for key, dv in f.d.items():
                put(np.asarray(cc) * ne + k, key, cc, dv)

        def add_row(i: int, f: Dual, cc: Any) -> None:
            """Sum over the connections of f into the equation of well i."""
            res_w[i] += float(np.sum(f.v))
            for key, dv in f.d.items():
                put(np.full(np.size(cc), ne * n + i), key, cc, dv)

        def add_bhp(i: int) -> None:
            rows.append(np.array([ne * n + i]))
            cols.append(np.array([nv * n + i]))
            vals.append(np.array([1.0]))

        for i in range(self.nw):
            per = self._period(i)
            mode = self.w_mode[i]
            cc = self.w_cells[i]
            wref = self.w_index[i]
            dw = self.w_frac[i]
            # fracture well: index C(p_f) g of the segment, g = 1/d_w (2D) or θ/ln(d/r_w) (3D)
            wi: Any = wref if dw is None else d["cond"].take(cc, 0) * dw
            m = cc.size
            zero = Dual(np.zeros(m))
            pw = Dual(np.full(m, self.pw[i]), {("W", i): np.ones(m)})
            rates = dict.fromkeys(self.bal, 0.0)
            rated = zero
            if mode != "shut" and per.kind == "producer":
                comps = per.rated or self.comps
                for ph, rho, mu, kr, pa, h, fracs in phases:
                    lam = (rho * kr / mu).take(cc, 0)
                    dphi = pa.take(cc, 0) - pw
                    is_open = self._frozen[i][ph] if self._frozen else dphi.v > 0.0
                    q = Dual.where(is_open, lam * dphi * wi, zero)
                    for comp, xi in fracs.items():
                        f = q * Dual.lift(xi).take(cc, 0)
                        add_cells(self.comps.index(comp), f, cc)
                        rates[comp] -= float(np.sum(f.v))
                        if comp in comps:
                            rated = rated + f
                    if self.therm:
                        fe = h.take(cc, 0) * q
                        add_cells(iE, fe, cc)
                        rates["E"] -= float(np.sum(fe.v))
            elif mode != "shut":
                use_t = self.therm is not None and per.temperature is not None
                t_inj = float(per.temperature) if use_t else self.T0  # type: ignore[arg-type]
                tt = Dual(np.full(m, t_inj))
                wj = Dual(np.full(m, per.w_inj))
                rho_i = _prop(self.gas.evaluate("density", pw.v, tt.v, wj.v), pw, tt, wj)
                lam_t: Dual = zero
                for _ph, _rho, mu, kr, _pa, _h, _fr in phases:
                    lam_t = lam_t + (kr / mu).take(cc, 0)
                dphi = pw - d["p"].take(cc, 0)
                is_open = self._frozen[i]["inj"] if self._frozen else dphi.v > 0.0
                q = Dual.where(is_open, rho_i * lam_t * dphi * wi, zero)
                for comp, frac in (("R", 1.0 - per.w_inj), ("I", per.w_inj)):
                    if frac > 0.0:
                        add_cells(self.comps.index(comp), q * (-frac), cc)
                        rates[comp] += frac * float(np.sum(q.v))
                if self.therm:
                    h_i = _prop(self.gas.evaluate("enthalpy", pw.v, tt.v, wj.v), pw, tt, wj)
                    fe = h_i * q
                    add_cells(iE, -fe, cc)
                    rates["E"] += float(np.sum(fe.v))
                rated = q
            self.w_rates[i] = rates
            if mode == "rate":
                add_row(i, rated, cc)
                res_w[i] -= per.target
            elif mode == "bhp":
                res_w[i] += self.pw[i] - self._bhp_target(i)
                add_bhp(i)
            else:
                add_row(i, -(d["p"].take(cc, 0) * (wref / float(np.sum(wref)))), cc)
                res_w[i] += self.pw[i]
                add_bhp(i)

    def _miscible_cells(self) -> NDArray[np.bool_]:
        """Cells with free gas above the bubble-point branch end of the gas present: the ends of
        the groups mixed by the gas mole fractions, p_end = (1 − y_I) p_end,R + y_I p_end,I
        so that an absent group does not count."""
        assert self.diss is not None
        gas = self.sg > self.diss.gas_threshold
        out = np.zeros(self.n_c, dtype=bool)
        sol_r, sol_i = self.diss.solubility["R"], self.diss.solubility["I"]
        if not gas.any() or not (hasattr(sol_r, "branch_end") and hasattr(sol_i, "branch_end")):
            return out
        pg = np.asarray(self._cell()["pg"].v, dtype=float)
        m_r, m_i = self.diss.molar_mass
        w = np.clip(self.w, 0.0, 1.0)
        y_i = (w / m_i) / ((1.0 - w) / m_r + w / m_i)
        p_end = (1.0 - y_i) * sol_r.branch_end(self.T) + y_i * sol_i.branch_end(self.T)
        return gas & (pg > p_end)

    def _well_scale(self, i: int) -> float:
        """Scale of the residual of well i (Pa, or the rate target)."""
        if self.w_mode[i] == "rate":
            return max(abs(self._period(i).target), 1e-300)
        return max(abs(self._bhp_target(i)) if self.w_mode[i] == "bhp" else 0.0, 1e5)

    def _set_periods(self, t_mid: float) -> None:
        """Period of each well for a step whose midpoint is t_mid; modes reset on a change."""
        for i, wl in enumerate(self.wells):
            k = wl.period_index(t_mid)
            if k != self.w_period[i]:
                self.w_period[i] = k
                self.w_mode[i] = wl.schedule[k].mode
                self.w_switched[i] = False

    def _potentials(self) -> list[dict[str, FloatArray]]:
        """Connection potentials of each well at the current state: producer p_α − p_w per
        phase ("o", "g"), injector p_w − p ("inj")."""
        if not self.nw:
            return []
        d = self._cell()
        out = []
        for i in range(self.nw):
            cc = self.w_cells[i]
            if self._period(i).kind == "producer":
                pot = {"g": d["pg"].v[cc] - self.pw[i]}
                if self.oil_shale:
                    pot["o"] = d["p"].v[cc] - self.pw[i]
            else:
                pot = {"inj": self.pw[i] - d["p"].v[cc]}
            out.append(pot)
        return out

    def _connection_status(self) -> list[dict[str, NDArray[np.bool_]]]:
        """Open (potential > 0) or closed connections, frozen during a Newton solve so that the
        residual and the Jacobian use the same branch (C-10)."""
        return [{k: v > 0.0 for k, v in pot.items()} for pot in self._potentials()]

    def _check_connections(self) -> bool:
        """Flip frozen connections whose converged potential has the wrong sign (beyond a
        round-off band); True if any changed (the step is solved again)."""
        changed = False
        for i, pot in enumerate(self._potentials()):
            band = 1e-9 * abs(self.pw[i]) + 1e-3
            for k, v in pot.items():
                st = self._frozen[i][k]
                flip = (st & (v < -band)) | (~st & (v > band))
                if flip.any():
                    self._frozen[i][k] = np.where(flip, ~st, st)
                    changed = True
        return changed

    def _open_rate_wells(self) -> None:
        """BHP of a rate-controlled well whose connections are all closed (at the start of a
        step or after a Newton update): 1 % (at least 0.1 MPa) beyond the extreme connected cell
        pressure, so that the rate equation has a non-zero Jacobian (an iterate change only;
        nothing committed)."""
        for i in range(self.nw):
            if self.w_mode[i] != "rate":
                continue
            pc = self.p[self.w_cells[i]]
            if self._period(i).kind == "producer":
                if self.pw[i] >= np.max(pc):
                    self.pw[i] = np.max(pc) - max(0.01 * abs(np.max(pc)), 1e5)
            elif self.pw[i] <= np.min(pc):
                self.pw[i] = np.min(pc) + max(0.01 * abs(np.min(pc)), 1e5)

    def _check_limits(self) -> bool:
        """Switch wells whose limit is violated (converged state); True if any switched."""
        changed = False
        for i in range(self.nw):
            per = self._period(i)
            if per.limit is None or per.mode != "rate":
                continue
            inj = per.kind == "injector"
            if self.w_mode[i] == "rate":
                over = self.pw[i] > per.limit if inj else self.pw[i] < per.limit
                if over and abs(self.pw[i] - per.limit) > 1e-9 * abs(per.limit):
                    self.w_mode[i], self.w_switched[i] = "bhp", True
                    changed = True
            elif self.w_switched[i]:
                r = self.w_rates[i]
                q = sum(r[c] for c in self.comps)
                q = q if inj else -sum(r[c] for c in (per.rated or self.comps))
                if q > per.target * (1.0 + 1e-9):
                    self.w_mode[i], self.w_switched[i] = "rate", False
                    changed = True
        return changed

    def breakpoints(self) -> list[float]:
        """Period end times of all well schedules."""
        return sorted({p.end for wl in self.wells for p in wl.schedule})

    def _rate_enthalpy(self, b: ComponentRate) -> float:
        if b.component == "o":
            raise ValueError("oil injection is not supported")
        T = self.T0 if b.temperature is None else _value(b.temperature, self.t)
        p = float(np.mean(self.p)) if b.pressure is None else _value(b.pressure, self.t)
        w = 1.0 if b.component == "I" else 0.0
        return float(self.gas.evaluate("enthalpy", p, np.array([T]), w).value[0])

    # ---------------------------------------------------------------- Newton
    def _unknowns(self) -> FloatArray:
        cols = [getattr(self, v) for v in self.vars]
        return np.concatenate([np.column_stack(cols).reshape(-1), self.pw, self.u])

    def _set_unknowns(self, x: FloatArray) -> None:
        nc = self.n_c * self.nv
        self.pw = np.array(x[nc : nc + self.nw], dtype=float)
        self.u = np.array(x[nc + self.nw :], dtype=float)
        x = x[:nc].reshape(self.n_c, self.nv)
        for j, v in enumerate(self.vars):
            setattr(self, v, x[:, j].copy())
        if self.oil_shale:
            self._derive()

    def step(self, dt: float, t_new: float | None = None) -> ShaleStepResult:
        """One backward-Euler step from the committed state; committed on convergence, restored
        on failure. Wells whose BHP limit is violated switch control and the step is solved
        again (at most three switches). ``t_new`` (= t + dt up to round-off) sets
        the end time exactly (schedule breakpoints)."""
        snap = (
            self._unknowns().copy(),
            self.t,
            list(self.w_mode),
            list(self.w_period),
            list(self.w_switched),
        )
        self.t = snap[1] + dt if t_new is None else float(t_new)
        self._set_periods(snap[1] + 0.5 * dt)
        self._open_rate_wells()
        self._frozen = self._connection_status()
        hist: list[float] = []
        total = 0
        for n_switch in range(4):
            ok, it, r_s, msg, rate = self._newton(dt, hist)
            total += it
            if ok and self.diss is not None:
                n_mis = int(np.count_nonzero(self._miscible_cells()))
                if n_mis:
                    ok, msg = (
                        False,
                        f"miscible region: free gas above the branch end in {n_mis} cells",
                    )
            if not ok:
                return self._fail(snap, total, r_s, msg, hist)
            switched = self._check_limits()
            switched = self._check_connections() or switched
            if n_switch < 3 and switched:
                continue
            break
        for e in self.bal:
            self.boundary_out[e] += float(np.sum(rate[e])) * dt
        for b, facets in self.rates:
            area = float(np.sum(self.op.area[facets]))
            r = _value(b.rate, self.t)
            self.rate_in[b.component] += r * area * dt
            if self.therm:
                self.rate_in["E"] += r * self._rate_enthalpy(b) * area * dt
        for i, wl in enumerate(self.wells):
            for e, v in self.w_rates[i].items():
                self.well_in[i][e] += v * dt
            wl.history.append(
                {
                    "t": self.t,
                    "p_w": float(self.pw[i]),
                    "mode": self.w_mode[i],
                    "period": self.w_period[i],
                    **{f"q_{e}": v for e, v in self.w_rates[i].items()},
                }
            )
        self._frozen = []
        self.commit()
        if self.mech is not None:
            self.mech.commit()
        if self.fractures:
            self._update_embedment(dt)
        return ShaleStepResult(True, total, r_s, history=hist)

    def _newton(
        self, dt: float, hist: list[float]
    ) -> tuple[bool, int, float, str, dict[str, FloatArray]]:
        """Newton on the current well modes; (converged, iterations, residual, message, rates)."""
        nw = self.newton
        if nw.lu_reuse and nw.lu_reuse_scope == "step":
            self._drop_factor()
        sc = [self.vol * self.phi * nw.rho_scale / dt] * len(self.comps)
        if self.therm:
            sc.append(self.vol * nw.energy_scale / dt)
        sc.extend([np.ones(self.n_c)] * (self.ne - len(self.bal)))  # local conditions: O(1)
        scale = np.column_stack(sc)
        nc = self.n_c * self.ne
        dx_max = np.inf
        j_t = self.vars.index("T") if self.therm else None
        r_s = np.inf
        for it in range(1, nw.max_iter + 1):
            try:
                res, jac, rate = self.assemble(dt)
            except PropertyRangeError as exc:
                # an iterate left the property tables: a failed step (halved by run)
                return False, it, r_s, f"property range: {exc}"[:200], {}
            except LocalSolveFailure as exc:
                # a constitutive update failed at some integration point
                return False, it, r_s, f"constitutive: {exc}"[:200], {}
            r_s = float(np.max(np.abs(res[:nc].reshape(self.n_c, -1) / scale)))
            for i in range(self.nw):
                r_s = max(r_s, abs(res[nc + i]) / self._well_scale(i))
            if self.mech is not None:
                r_u = res[nc + self.nw :]
                r_s = max(r_s, self.mech.scaled_residual(r_u))
                fixed = ~self.mech.free
                if fixed.any():
                    r_s = max(r_s, float(np.max(np.abs(r_u[fixed]))) / 1e-6)
            hist.append(r_s)
            stagnated = r_s < nw.r_floor and dx_max < nw.dx_tol
            if (r_s < nw.tol and it > 1) or stagnated:
                return True, it - 1, r_s, "", rate
            try:
                dx = self._linear_solve(jac, -res)
            except Exception as exc:
                return False, it, r_s, f"linear solve: {exc}", rate
            if not np.all(np.isfinite(dx)):
                return False, it, r_s, "non-finite update", rate
            ncv = self.n_c * self.nv
            dpw = dx[ncv : ncv + self.nw]
            du = dx[ncv + self.nw :]
            dx = dx[:ncv].reshape(self.n_c, self.nv)
            x = self._unknowns()[:ncv].reshape(self.n_c, self.nv)
            if j_t is not None and self.therm is not None:
                dx[:, j_t] = np.clip(dx[:, j_t], -self.therm.max_dt, self.therm.max_dt)
            lim = nw.max_dp_rel * np.abs(x[:, 0])
            dx[:, 0] = np.clip(dx[:, 0], -lim, lim)
            if self.diss is not None:
                dx[:, 1] = np.clip(dx[:, 1], -nw.max_ds, nw.max_ds)
                dx[:, 2] = np.clip(dx[:, 2], -nw.max_dw, nw.max_dw)
                dx[:, 3:5] = np.clip(dx[:, 3:5], -nw.max_dr, nw.max_dr)
                x = x + dx
                x[:, 1] = np.clip(x[:, 1], 0.0, 1.0 - self.s_wi)
                x[:, 2] = np.clip(x[:, 2], -1e-6, 1.0 + 1e-6)
                x[:, 3:5] = np.maximum(x[:, 3:5], 0.0)
            elif self.oil_shale:
                dx[:, 1:3] = np.clip(dx[:, 1:3], -nw.max_ds, nw.max_ds)
                x = x + dx
                x[:, 1:3] = np.maximum(x[:, 1:3], 0.0)
                tot = x[:, 1] + x[:, 2]
                cap = 1.0 - self.s_wi
                f = np.where(tot > cap, cap / np.maximum(tot, 1e-300), 1.0)
                x[:, 1] *= f
                x[:, 2] *= f
            else:
                dx[:, 1] = np.clip(dx[:, 1], -nw.max_dw, nw.max_dw)
                x = x + dx
                # w kept within [−δ, 1 + δ]: small excursions are allowed (properties use the
                # clipped value), large ones are cut
                x[:, 1] = np.clip(x[:, 1], -1e-6, 1.0 + 1e-6)
            dp_rel = np.abs(dx[:, 0]) / np.maximum(np.abs(x[:, 0]), 1.0)
            dx_max = float(max(np.max(dp_rel), np.max(np.abs(dx[:, 1:]))))
            if self.nw:
                dx_max = max(dx_max, float(np.max(np.abs(dpw) / np.maximum(np.abs(self.pw), 1.0))))
            self._set_unknowns(np.concatenate([x.reshape(-1), self.pw + dpw, self.u + du]))
            # an update can close every connection of a rate-controlled well (zero Jacobian
            # row); reopen it as at the start of the step
            self._open_rate_wells()
        return False, nw.max_iter, r_s, "no convergence", {}

    def _drop_factor(self) -> None:
        if isinstance(self._lu, _MumpsFactor):
            self._lu.destroy()
        self._lu = None
        self._scal = None

    def _wants_mumps(self) -> bool:
        ls = self.newton.linear_solver
        return ls == "mumps" or (ls == "auto" and _mumps_available())

    def _factorise(self, a: sp.spmatrix) -> Any:
        if self._wants_mumps():
            f = _MumpsFactor.create(a)
            if f is not None:
                self.solver_stats["mumps"] = self.solver_stats.get("mumps", 0) + 1
                return f
            self.solver_stats["mumps_unavailable"] = 1
        return spla.splu(sp.csc_matrix(a))

    def _linear_solve(self, jac: sp.spmatrix, rhs: FloatArray) -> FloatArray:
        """Direct solve, or GMRES preconditioned by a stored factorisation (``lu_reuse``).

        With ``equilibrate`` the system is solved as (D_r J D_c) y = D_r b, x = D_c y; a stored
        factorisation keeps the scalings it was made with.
        """
        nw = self.newton
        a = sp.csc_matrix(jac)
        self.solver_stats["solves"] += 1
        if nw.lu_reuse and self._lu is not None and self._lu_shape == a.shape:
            dr, dc = self._scal
            asc = sp.diags(dr) @ a @ sp.diags(dc)
            b = dr * rhs
            count = [0]

            def cb(_: Any) -> None:
                count[0] += 1

            prec = spla.LinearOperator(a.shape, matvec=self._lu.solve, dtype=float)
            y, info = spla.gmres(
                asc,
                b,
                M=prec,
                rtol=nw.krylov_rtol,
                atol=0.0,
                restart=nw.krylov_max,
                maxiter=1,
                callback=cb,
                callback_type="pr_norm",
            )
            self.solver_stats["krylov_iterations"] += count[0]
            if info == 0 and np.all(np.isfinite(y)):
                true = float(np.linalg.norm(asc @ y - b))
                if true <= 10.0 * nw.krylov_rtol * max(float(np.linalg.norm(b)), 1e-300):
                    self.solver_stats["reused"] = self.solver_stats.get("reused", 0) + 1
                    return np.asarray(dc * y, dtype=float)
        self._drop_factor()
        if nw.equilibrate:
            dr, dc = ruiz_equilibrate(a)
        else:
            dr, dc = np.ones(a.shape[0]), np.ones(a.shape[1])
        asc = sp.csc_matrix(sp.diags(dr) @ a @ sp.diags(dc))
        if not nw.lu_reuse and not self._wants_mumps():
            # the pre-2026-11-10 path, unchanged: SciPy spsolve (SuperLU, COLAMD)
            self.solver_stats["factorisations"] += 1
            return dc * np.asarray(spla.spsolve(asc, dr * rhs), dtype=float)
        lu = self._factorise(asc)
        self.solver_stats["factorisations"] += 1
        try:
            y = np.asarray(lu.solve(dr * rhs), dtype=float)
        finally:
            if not nw.lu_reuse and isinstance(lu, _MumpsFactor):
                lu.destroy()
        if nw.lu_reuse:
            self._lu, self._scal, self._lu_shape = lu, (dr, dc), a.shape
        return dc * y

    def _fail(
        self, snap: tuple[Any, ...], it: int, r: float, msg: str, hist: list[float]
    ) -> ShaleStepResult:
        self._set_unknowns(snap[0])
        self.t = snap[1]
        self.w_mode, self.w_period, self.w_switched = list(snap[2]), list(snap[3]), list(snap[4])
        if self.mech is not None:
            self.mech.rollback()
        self._frozen = []
        return ShaleStepResult(False, it, r, msg, hist)

    def run(self, t_end: float, dt: float, dt_min: float | None = None) -> list[ShaleStepResult]:
        """Steps of at most dt (halved on failure, down to dt_min) until t_end."""
        out: list[ShaleStepResult] = []
        h = dt
        dt_min = dt * 1e-6 if dt_min is None else dt_min
        bps = [b for b in self.breakpoints() if b < t_end]
        while self.t < t_end * (1.0 - 1e-12):
            h = min(h, t_end - self.t)
            # no step crosses a schedule period end; a step cut short by one does
            # not shrink the following steps
            nxt = [b for b in bps if b > self.t * (1.0 + 1e-12) + 1e-300]
            hit = bool(nxt) and nxt[0] - self.t <= h
            h_try = nxt[0] - self.t if hit else h
            r = self.step(h_try, nxt[0] if hit else None)
            out.append(r)
            if not r.converged:
                h = 0.5 * h_try
                if h < dt_min:
                    raise RuntimeError(f"ShaleFV: step collapsed at t = {self.t:.6e}: {r.message}")
                continue
            if not hit:
                h = min(dt, 2.0 * h)
        return out

    def totals(self) -> dict[str, float]:
        """Total committed amount of each balance: component masses [kg], energy [J] (the
        amounts of the last commit; with lagged embedment they hold the pore volume of the step
        that produced them)."""
        return {e: float(np.sum(self.vol * self.acc_n[k])) for k, e in enumerate(self.bal)}

    def masses(self) -> dict[str, float]:
        """Total component masses [kg]."""
        t = self.totals()
        return {c: t[c] for c in self.comps}
