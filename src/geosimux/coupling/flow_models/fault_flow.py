"""Fault-surface flow for :class:`~geosimux.coupling.flow_models.compositional_fv.TwoPhaseFV`
(Stage G).

A fault Γ is a set of interior facets with its own DG0 unknowns (p_l, S_g, X, T) on a
codimension-1 submesh. Accumulation and equilibrium rows are UFL interior-facet forms of the
parent mesh with submesh coefficients (``entity_maps``); all fluxes are assembled in NumPy on an
*extended cell graph* (matrix cells followed by fault cells) with two-point connections:

- matrix–fault, per side K: T = |f| / (d_K/k_n,K + (a/2)/k_⊥);
- fault–fault across a submesh facet e with cells S_e: half-transmissibilities
  t_i = a_i ℓ_e k_t,i / d_i,e; T_ij = t_i t_j/(t_i + t_j) for two cells, the star–delta
  transform t_i t_j / Σ_k t_k at intersections (Karimi-Fard, Durlofsky & Aziz 2004);
- fault boundaries (:class:`FaultStateBoundary`): T = t_i.

Diffusion and conduction use the geometric half-transmissibilities and the series sum of the
coefficient-weighted halves.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import scipy.sparse as sp

from geosimux.coupling.flow_models.mpfa import MPFATransmissibility
from geosimux.multiphase.saturation import SaturationLaw

Value = float | Callable[[float], float]


@dataclass(frozen=True)
class FaultThermal:
    """Solid (gouge or wall rock in the fault) thermal properties."""

    solid_density: float
    solid_heat_capacity: float
    solid_conductivity: float


@dataclass(frozen=True)
class Fault:
    """One fault or fracture.

    ``marker(x)`` selects the fault facets (all vertices, x of shape (3, n)); they must be
    interior facets. ``hydraulics="cubic"`` sets k_t = a²/12; ``"porous"`` uses
    ``permeability_t``. ``permeability_n=None`` means no normal resistance (k_⊥ = ∞).
    """

    name: str
    marker: Callable[[np.ndarray], np.ndarray]
    aperture: float
    law: SaturationLaw
    porosity: float = 1.0
    permeability_t: float | None = None
    permeability_n: float | None = None
    hydraulics: Literal["porous", "cubic"] = "porous"
    capillarity: bool = True
    thermal: FaultThermal | None = None
    trapping: Any = None
    mechanics: Any = None
    """:class:`~.fault_mechanics.FaultMechanics` (Stage H), or None (hydraulic only)."""

    def __post_init__(self) -> None:
        if self.aperture <= 0.0:
            raise ValueError(f"fault {self.name!r}: the aperture must be positive")
        if not 0.0 < self.porosity <= 1.0:
            raise ValueError(f"fault {self.name!r}: porosity must lie in (0, 1]")
        if self.hydraulics == "porous" and (self.permeability_t is None or self.permeability_t < 0):
            raise ValueError(f"fault {self.name!r}: 'porous' needs permeability_t >= 0")
        if self.permeability_n is not None and self.permeability_n <= 0.0:
            raise ValueError(f"fault {self.name!r}: permeability_n must be positive or None")

    def tangential_permeability(self, a: np.ndarray) -> np.ndarray:
        if self.hydraulics == "cubic":
            return np.asarray(a, dtype=float) ** 2 / 12.0
        assert self.permeability_t is not None
        return np.full(np.shape(a), float(self.permeability_t))


@dataclass(frozen=True)
class FaultStateBoundary:
    """Prescribed state at fault edges on the domain boundary selected by ``where(x)``
    (x of shape (3, n), the edge centres; vertices in 2D)."""

    fault: str
    where: Callable[[np.ndarray], np.ndarray]
    p_l: Value
    s_g: Value
    x_l: Value = 0.0
    temperature: Value | None = None
    phases: tuple[str, ...] = ("l", "g")
    mobility: Literal["upwind", "interior"] = "upwind"
    field: None = None
    open: Value | None = None
    """Opening in [0, 1] (constant or function of t), as ``StateBoundary.open``."""
    """Compatibility with :class:`StateBoundary` (no field-valued fault states)."""


def weighted_series(
    c0: np.ndarray, c1: np.ndarray, t0: np.ndarray, t1: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """h = c0 c1 (t0 + t1)/(c0 t0 + c1 t1) and its derivatives, so that h · t0 t1/(t0 + t1) is
    the series sum of the halves c0 t0 and c1 t1; zero where both products vanish."""
    den = c0 * t0 + c1 * t1
    ok = den > 0.0
    safe = np.where(ok, den, 1.0)
    s = t0 + t1
    h = np.where(ok, c0 * c1 * s / safe, 0.0)
    d0 = np.where(ok, c1**2 * t1 * s / safe**2, 0.0)
    d1 = np.where(ok, c0**2 * t0 * s / safe**2, 0.0)
    return h, d0, d1


class FaultSystem:
    """Fault cells, their fields and forms, and the extension of the flux operators."""

    def __init__(self, fv: Any, faults: Sequence[Fault], geo: dict[str, Any]) -> None:
        import ufl
        from dolfinx import fem, la, mesh
        from mpi4py import MPI

        from geosimux.coupling.flow_models.mpfa import _facet_data
        from geosimux.coupling.property_bridge import CellPropertyBridge

        if fv.comp is None:
            raise ValueError("faults need the compositional mode (dissolution=)")
        if fv.flux_scheme not in ("tpfa", "mpfa"):
            raise ValueError(f"unknown flux_scheme {fv.flux_scheme!r}")
        names = [f.name for f in faults]
        if len(set(names)) != len(names):
            raise ValueError("fault names must be unique")
        self.fv, self.faults = fv, list(faults)
        msh = fv.msh
        tdim = msh.topology.dim
        fdim = tdim - 1
        gdim = msh.geometry.dim
        comm = msh.comm
        msh.topology.create_connectivity(fdim, tdim)
        exterior = set(mesh.exterior_facet_indices(msh.topology).tolist())
        fid_of: dict[int, int] = {}
        for k, f in enumerate(self.faults):
            fac = mesh.locate_entities(msh, fdim, f.marker)
            if any(int(x) in exterior for x in fac):
                raise ValueError(f"fault {f.name!r} contains boundary facets")
            for x in fac.tolist():
                if x in fid_of:
                    other = self.faults[fid_of[x]].name
                    raise ValueError(f"faults {other!r} and {f.name!r} overlap")
                fid_of[x] = k
        n_any = comm.allreduce(len(fid_of), op=MPI.SUM)
        if n_any == 0:
            raise ValueError("no fault facets found")
        facets = np.array(sorted(fid_of), dtype=np.int32)
        self.sub, self.emap = mesh.create_submesh(msh, fdim, facets)[:2]
        sub = self.sub
        sdim = sub.topology.dim
        im_s = sub.topology.index_map(sdim)
        self.n_own = im_s.size_local
        self.n = im_s.size_local + im_s.num_ghosts
        cells_s = np.arange(self.n, dtype=np.int32)
        self.pfacet = np.asarray(self.emap.sub_topology_to_topology(cells_s, False), dtype=np.int64)
        self.fault_id = np.array([fid_of[int(f)] for f in self.pfacet], dtype=np.int64)
        # tag k + 1 for fault k (per-fault measures)
        self.tags = mesh.meshtags(
            msh, fdim, facets, np.array([fid_of[int(x)] + 1 for x in facets], dtype=np.int32)
        )
        self.dS = ufl.Measure(
            "dS", domain=msh, subdomain_data=self.tags, metadata={"quadrature_degree": 1}
        )
        # ------------------------------------------------------------------ geometry
        xc = fv.xc.x.array.reshape(-1, gdim)[fv._dof_of_cell]
        fcells, centre, area, normal, _ = _facet_data(geo, xc)
        self.side = fcells[self.pfacet]  # (n, 2) local matrix cells (−1 if not local)
        self.centre = centre[self.pfacet]
        self.area = area[self.pfacet]
        self.normal = normal[self.pfacet]
        if np.any(self.side[: self.n_own, 1] < 0):
            raise ValueError("an owned fault facet lacks one of its cells on this rank")
        # ------------------------------------------------------------------ fields
        Q = fem.functionspace(sub, ("DG", 0))
        self.Q = Q
        self.dof = Q.dofmap.list.reshape(-1)

        def fn(name: str) -> Any:
            return fem.Function(Q, name=name)

        self.p, self.s, self.x, self.Tf = fn("p_l_f"), fn("S_g_f"), fn("X_l_f"), fn("T_f")
        if getattr(fv, "_ld", False):  # liquid disappearance: gas water fraction
            self.yv = fn("Y_g_f")
        self.Tf.x.array[:] = fv.T
        self.m_b_n, self.m_c_n, self.e_n = fn("m_b_n_f"), fn("m_c_n_f"), fn("E_n_f")
        self.sg_max = fn("S_g_max_f")
        self.a, self.a_n, self.phi = fn("aperture"), fn("aperture_n"), fn("porosity_f")
        self.rcs = fn("rho_c_s_f")
        self._lam_s = np.zeros(self.n)
        for k, f in enumerate(self.faults):
            sel = self.dof[self.fault_id == k]
            self.a.x.array[sel] = f.aperture
            self.phi.x.array[sel] = f.porosity
            if fv.therm is not None:
                if f.thermal is None:
                    raise ValueError(f"fault {f.name!r} needs FaultThermal in thermal mode")
                self.rcs.x.array[sel] = f.thermal.solid_density * f.thermal.solid_heat_capacity
                self._lam_s[self.fault_id == k] = f.thermal.solid_conductivity
        self.a_n.x.array[:] = self.a.x.array
        self.s_q = fn("S_g_f_lin")
        self._sat = {k: (fn(k + "_f"), fn("d" + k + "_f")) for k in ("pc", "krl", "krg")}

        def lin(key: str) -> Any:
            v, d = self._sat[key]
            return v + d * (self.s - self.s_q)

        self.pc = lin("pc")
        self.p_g = self.p + self.pc
        # absolute pressures: the unknown p holds p_l − p_ref; the same objects when
        # p_ref = 0. Potentials use p and p_g, properties and π the absolute values
        p_ref = float(getattr(fv, "p_ref", 0.0))
        self.p_abs = self.p + p_ref if p_ref != 0.0 else self.p
        self.p_g_abs = self.p_abs + self.pc if p_ref != 0.0 else self.p_g
        # Bishop equivalent pressure of the fault fluid (χ = S_l) and its reference
        self.pi = self.p_abs + self.s * self.pc
        if getattr(fv, "_ld", False):  # bounded form as S_l → 0; same value
            self.pi = self.p_g_abs - (1.0 - self.s) * self.pc
        self.pi_0 = fn("pi_0_f")
        self.a_ufl: dict[int, Any] = {}
        """Pointwise aperture expressions of mechanical faults (set by Stage H)."""
        self.dS_gll: Any = None
        th, dis = fv.therm, fv.comp
        t_arg: Any = self.Tf if th is not None else fv.T
        self._bl = CellPropertyBridge(sub, self.p_abs, t_arg)
        self.rho_l = self._bl.add("rho_l", fv.liquid.density)
        self._bl.add("mu_l", fv.liquid.viscosity)
        self._bg = CellPropertyBridge(sub, self.p_g_abs, t_arg)
        self.rho_g = self._bg.add("rho_g", fv.gas.density)
        self._bg.add("mu_g", fv.gas.viscosity)
        self.x_eq = self._bg.add("x_eq", dis.x_eq)
        self.y_w = self._bg.add("y_w", dis.y_water)
        if getattr(dis, "vapour_diffusivity", None) is not None:
            self._bg.add("d_va", dis.vapour_diffusivity)
        self.y_eq: Any = self.y_w
        if getattr(dis, "kelvin", False):  # Kelvin-corrected Y_eq
            from geosimux.coupling.kelvin import kelvin_ufl

            self.y_eq = kelvin_ufl(self.y_w, self.pc, self.rho_l, t_arg, dis.gas_molar_mass)
        self._gy: Any = None
        self.rho_g_Y: Any = None
        if getattr(fv, "_ld", False):
            from geosimux.coupling.gas_composition import GasAtY, composition_dependent

            if composition_dependent(fv.gas.density) and composition_dependent(fv.gas.viscosity):
                self._gy = GasAtY(Q, self.p_g_abs, t_arg, self.yv, fv.gas.density, fv.gas.viscosity)
                self.rho_g_Y = self._gy.ufl("rho")
        if th is not None:
            from geosimux.fluids.properties import Constant as _ConstantProperty

            self.h_w = self._bl.add("h_w", th.h_water)
            self.h_gc_l = self._bl.add("h_gc_l", th.h_gas)
            self.dh_sol = self._bl.add(
                "dh_sol", th.h_dissolution or _ConstantProperty(0.0, "zero", "J/kg")
            )
            self.h_gc = self._bg.add("h_gc", th.h_gas)
            self.h_v = self._bg.add("h_v", th.h_vapour)
        self.unknowns: list[Any] = (
            [self.p, self.s, self.x]
            + ([self.yv] if getattr(fv, "_ld", False) else [])
            + ([self.Tf] if th is not None else [])
        )
        self.n_fields = len(self.unknowns)
        # ------------------------------------------------------------------ fault–fault graph
        self._graph(fv, comm, la)

    # ------------------------------------------------------------------------------- graph
    def _graph(self, fv: Any, comm: Any, la: Any) -> None:
        from dolfinx import mesh
        from mpi4py import MPI

        sub = self.sub
        sdim = sub.topology.dim
        edim = sdim - 1
        gdim = fv.msh.geometry.dim
        sub.topology.create_connectivity(edim, sdim)
        e2c = sub.topology.connectivity(edim, sdim)
        im_e = sub.topology.index_map(edim)
        n_e = im_e.size_local + im_e.num_ghosts
        # global number of fault cells at each submesh facet (owned cells summed on the owners)
        cnt = la.vector(im_e, 1)
        cnt.array[:] = 0.0
        for e in range(n_e):
            cnt.array[e] = float(sum(1 for c in e2c.links(e) if c < self.n_own))
        cnt.scatter_reverse(la.InsertMode.add)
        cnt.scatter_forward()
        g_count = np.rint(cnt.array).astype(np.int64)
        local = np.array([len(e2c.links(e)) for e in range(n_e)], dtype=np.int64)
        bad = 0
        for e in range(n_e):
            if any(c < self.n_own for c in e2c.links(e)) and local[e] < g_count[e]:
                bad += 1
        if comm.allreduce(bad, op=MPI.SUM):
            raise ValueError(
                "fault cells miss neighbours on this rank (fault-fault connections need the "
                "neighbouring fault facets in the ghost layer)"
            )
        ev = mesh.entities_to_geometry(sub, edim, np.arange(n_e, dtype=np.int32), False)
        xv = sub.geometry.x[:, :gdim]
        self.e_centre = np.array([xv[v].mean(axis=0) for v in ev]) if n_e else np.zeros((0, gdim))
        if edim == 0:
            self.e_len = np.ones(n_e)
            tang = np.zeros((n_e, gdim))
        else:
            # (n_e, gdim) also on a rank without fault edges
            d = np.array([xv[v[1]] - xv[v[0]] for v in ev]).reshape(-1, gdim)
            self.e_len = np.linalg.norm(d, axis=1)
            tang = d / np.maximum(self.e_len, 1e-300)[:, None]
        self.e_cells = [np.asarray(e2c.links(e), dtype=np.int64) for e in range(n_e)]
        self.e_global_count = g_count
        # distance from each fault-cell centre to the edge, in the fault plane normal to it
        self._dist: dict[tuple[int, int], float] = {}
        for e in range(n_e):
            for c in self.e_cells[e]:
                r = self.e_centre[e] - self.centre[c]
                if edim == 0:
                    dd = float(np.linalg.norm(r))
                else:
                    nu = np.cross(self.normal[c], tang[e])
                    nu = nu / max(float(np.linalg.norm(nu)), 1e-300)
                    dd = abs(float(np.dot(r, nu)))
                self._dist[(e, int(c))] = dd

    # ------------------------------------------------------------------------------- forms
    def residual_forms(self) -> list[Any]:
        """Accumulation rows b, c, the equilibrium row and (thermal) the energy row."""
        import ufl

        fv = self.fv
        psi = ufl.TestFunction(self.Q)
        sg, xl = self.s, self.x
        m = self.mass_density()
        keys = ["b", "c"] + (["E"] if fv.therm is not None else [])
        stored = {"b": self.m_b_n, "c": self.m_c_n, "E": self.e_n}
        acc: dict[str, Any] = {k: 0 for k in keys}
        eq: Any = 0
        eqy: Any = 0
        for k in range(len(self.faults)):
            if k in self.a_ufl:  # mechanical fault: pointwise a_m(⟦u⟧), GLL nodes
                dS, a = self.dS_gll(k + 1), self.a_ufl[k]
                for key in keys:
                    acc[key] = acc[key] + (
                        (a * m[key]("+") - (self.a_n * stored[key])("+")) / fv.dt * psi("+") * dS
                    )
            else:
                dS = self.dS(k + 1)
                for key in keys:
                    acc[key] = acc[key] + (
                        (self.a * m[key] - self.a_n * stored[key])("+") / fv.dt * psi("+") * dS
                    )
            g_x = ufl.min_value(sg, (self.x_eq - xl) / fv.comp.x_ref)
            if fv._ld:  # branch guard as in the matrix
                g_x = ufl.conditional(ufl.gt(sg, 0.5), (self.x_eq - xl) / fv.comp.x_ref, g_x)
            eq = eq + g_x("+") * psi("+") * dS
            if fv._ld:  # liquid presence
                g_y = ufl.min_value(1.0 - sg, (self.y_eq - self.yv) / fv.comp.y_ref)
                g_y = ufl.conditional(ufl.lt(sg, 0.5), (self.y_eq - self.yv) / fv.comp.y_ref, g_y)
                eqy = eqy + g_y("+") * psi("+") * dS
        r = [acc["b"], acc["c"], eq] + ([eqy] if fv._ld else [])
        if fv.therm is not None:
            r.append(acc["E"])
        return r

    def mass_density(self) -> dict[str, Any]:
        """Component masses and energy per unit fault volume (UFL on the submesh)."""
        fv = self.fv
        sg, xl = self.s, self.x
        sl = 1.0 - sg
        phi, y = self.phi, (self.yv if fv._ld else self.y_eq)
        rho_g = self.rho_g_Y if self._gy is not None else self.rho_g
        out = {
            "b": phi * (sl * self.rho_l * (1.0 - xl) * (1.0 - fv.comp.salt_mass_fraction)
                        + sg * rho_g * y),
            "c": phi * (sl * self.rho_l * xl + sg * rho_g * (1.0 - y)),
        }
        if fv.therm is not None:
            h_l = (1.0 - xl) * self.h_w + xl * (self.h_gc_l + self.dh_sol)
            h_g = (1.0 - y) * self.h_gc + y * self.h_v
            out["E"] = (1.0 - phi) * self.rcs * (self.Tf - fv.therm.t_ref) + phi * (
                sl * (self.rho_l * h_l - self.p_abs) + sg * (rho_g * h_g - self.p_g_abs)
            )
        return out

    # ------------------------------------------------------------------------------- operators
    def boundary_edges(self, fb: FaultStateBoundary) -> list[tuple[int, int]]:
        """(fault cell, edge) pairs of a fault boundary."""
        k = [f.name for f in self.faults].index(fb.fault)
        out = []
        for e, cs in enumerate(self.e_cells):
            if self.e_global_count[e] != 1 or cs.size != 1:
                continue
            c = int(cs[0])
            if self.fault_id[c] != k:
                continue
            x3 = np.zeros((3, 1))
            x3[: self.e_centre.shape[1], 0] = self.e_centre[e]
            if bool(np.asarray(fb.where(x3)).reshape(-1)[0]):
                out.append((c, e))
        return out

    def _ratio(self) -> np.ndarray:
        """Hydraulic/mechanical aperture ratio per fault cell (1 without mechanics)."""
        r = np.ones(self.n)
        for k, f in enumerate(self.faults):
            if getattr(f, "mechanics", None) is not None:
                r[self.fault_id == k] = f.mechanics.hydraulic_ratio
        return r

    def _half(self, kind: str, a: np.ndarray, c: int, e: int) -> tuple[float, float]:
        """Tangential half-transmissibility of fault cell c towards edge e, and d/dā."""
        ell, d = self.e_len[e], self._dist[(e, c)]
        if kind != "darcy":
            return a[c] * ell / d, ell / d
        f = self.faults[self.fault_id[c]]
        r = self._r[c]
        ah = r * a[c]
        kk = float(f.tangential_permeability(np.array([ah]))[0])
        t = ah * ell * kk / d
        dk = 3.0 if f.hydraulics == "cubic" else 1.0  # t ∝ a_h³ (cubic) or a_h (porous)
        return t, dk * t / a[c] if a[c] > 0.0 else 0.0

    def row_values(
        self, recipe: dict[str, Any], a: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, sp.csr_matrix]:
        """Transmissibility T, the half-transmissibilities (t0, t1) and dT/dā of every fault
        row of an operator recipe."""
        kind = recipe["kind"]
        n_r = len(recipe["rows"])
        T = np.zeros(n_r)
        t0 = np.full(n_r, np.nan)
        t1 = np.full(n_r, np.nan)
        dr: list[int] = []
        dc: list[int] = []
        dv: list[float] = []
        for m, item in enumerate(recipe["rows"]):
            typ = item[0]
            if typ == "x":  # exchange: matrix cell K with fault cell i
                _, i, tK, A, kp = item
                tf = (A / (0.5 * a[i]) if kind != "darcy" else
                      (np.inf if not np.isfinite(kp) else A * kp / (0.5 * a[i])))  # fmt: skip
                T[m] = tK if not np.isfinite(tf) else tK * tf / (tK + tf)
                t0[m], t1[m] = tK, tf
                if kind == "darcy" and np.isfinite(tf):
                    dr.append(m)
                    dc.append(i)
                    dv.append(tK**2 / (tK + tf) ** 2 * (-tf / a[i]))
            elif typ == "t":  # fault-fault pair (p, q) at edge e
                _, e, cs, p_, q_ = item
                hs = [self._half(kind, a, int(c), e) for c in cs]
                t = np.array([h[0] for h in hs])
                dt = np.array([h[1] for h in hs])
                tot = float(t.sum())
                if cs.size == 2:
                    s2 = t[p_] + t[q_]
                    T[m] = t[p_] * t[q_] / s2 if s2 > 0.0 else 0.0
                    if s2 > 0.0:
                        for o, other in ((p_, q_), (q_, p_)):
                            dr.append(m)
                            dc.append(int(cs[o]))
                            dv.append(t[other] ** 2 / s2**2 * dt[o])
                else:
                    T[m] = t[p_] * t[q_] / tot if tot > 0.0 else 0.0
                    if tot > 0.0:
                        for o in range(cs.size):
                            g = -t[p_] * t[q_] / tot**2
                            if o == p_:
                                g += t[q_] / tot
                            if o == q_:
                                g += t[p_] / tot
                            dr.append(m)
                            dc.append(int(cs[o]))
                            dv.append(g * dt[o])
                t0[m], t1[m] = t[p_], t[q_]
            else:  # boundary edge
                _, i, e = item
                tb, dt_ = self._half(kind, a, i, e)
                T[m] = tb
                t0[m] = tb
                if kind == "darcy":
                    dr.append(m)
                    dc.append(i)
                    dv.append(dt_)
        dT = sp.csr_matrix((dv, (dr, dc)), shape=(n_r, self.n))
        return T, t0, t1, dT

    def extend(
        self,
        op: MPFATransmissibility,
        kind: Literal["darcy", "geo"],
        xc: np.ndarray,
        k_cell: np.ndarray,
        bnd: Sequence[tuple[FaultStateBoundary, int]],
        scheme: str | None = None,
    ) -> tuple[MPFATransmissibility, dict[str, Any]]:
        """The operator on the extended graph and, per new Dirichlet column, its entry index.

        ``kind="darcy"`` uses the permeabilities, ``"geo"`` K = I (diffusion, conduction; the
        rows carry the half-transmissibilities for the coefficient weighting). ``bnd`` lists
        every fault boundary, in the same order for every operator, with its entry index, or
        −1 where it does not apply (a phase it excludes): such rows are no-flow rows, so that
        all operators have the same rows. The returned dict holds the recipe from which
        :meth:`refresh` recomputes the fault rows for a new aperture. ``scheme`` is the scheme
        of ``op`` ("tpfa" or "mpfa"); default the solver's flux scheme (the conduction operator
        may differ from it)."""
        self._r = self._ratio()
        n_c = xc.shape[0]
        n_ext = n_c + self.n
        a = self.a.x.array[self.dof]
        k_perp = np.full(self.n, np.inf)
        for k, f in enumerate(self.faults):
            if f.permeability_n is not None:
                k_perp[self.fault_id == k] = f.permeability_n
        if (scheme or self.fv.flux_scheme) == "mpfa":
            return self._extend_mpfa(op, kind, xc, k_cell, bnd, a, k_perp)
        T0 = op.T.tocoo()
        drop = np.zeros(op.cells.shape[0], dtype=bool)
        drop[self.pfacet] = True
        keep = ~drop[T0.row]
        cells = op.cells.copy()
        centre = list(op.centre)
        n_rows = op.cells.shape[0]
        items: list[tuple[Any, ...]] = []
        r_rows: list[int] = []
        r_cells: list[tuple[int, int]] = []
        extra_cells: list[tuple[int, int]] = []

        def exchange(K: int, i: int) -> tuple[float, float, float]:
            n_ = self.normal[i]
            dK = abs(float(np.dot(self.centre[i] - xc[K], n_)))
            A = self.area[i]
            tK = A * float(n_ @ k_cell[K] @ n_) / dK if kind == "darcy" else A / dK
            return tK, A, k_perp[i]

        for i in range(self.n):
            pf = int(self.pfacet[i])
            for side in (0, 1):
                K = int(self.side[i, side])
                if K < 0:
                    continue
                tK, A, kp = exchange(K, i)
                items.append(("x", i, tK, A, kp))
                if side == 0:
                    cells[pf] = (K, n_c + i)
                    r_rows.append(pf)
                else:
                    extra_cells.append((K, n_c + i))
                    centre.append(self.centre[i])
                    r_rows.append(n_rows + len(extra_cells) - 1)
                r_cells.append((K, n_c + i))
        for e, cs in enumerate(self.e_cells):
            if cs.size < 2:
                continue
            for p_ in range(cs.size):
                for q_ in range(p_ + 1, cs.size):
                    items.append(("t", e, cs, p_, q_))
                    extra_cells.append((n_c + int(cs[p_]), n_c + int(cs[q_])))
                    centre.append(self.e_centre[e])
                    r_rows.append(n_rows + len(extra_cells) - 1)
                    r_cells.append(extra_cells[-1])
        b_rows: list[int] = []
        b_entry: list[int] = []
        for fb, entry in bnd:
            for c, e in self.boundary_edges(fb):
                extra_cells.append((n_c + c, -1))
                centre.append(self.e_centre[e])
                if entry < 0:
                    continue  # a no-flow row: no recipe item, no entries
                items.append(("b", c, e))
                r_rows.append(n_rows + len(extra_cells) - 1)
                r_cells.append((n_c + c, -1))
                b_rows.append(n_rows + len(extra_cells) - 1)
                b_entry.append(entry)
        n_tot = n_rows + len(extra_cells)
        ext_cells = np.vstack([cells, np.array(extra_cells, dtype=np.int64).reshape(-1, 2)])
        recipe: dict[str, Any] = {
            "kind": kind,
            "rows": items,
            "row": np.array(r_rows, dtype=np.int64),
            "cells": np.array(r_cells, dtype=np.int64).reshape(-1, 2),
            "base": (T0.row[keep], T0.col[keep], T0.data[keep]),
            "Tb0": op.Tb.tocoo(),
            "n_d0": op.dirichlet_facets.size,
            "b_rows": np.array(b_rows, dtype=np.int64),
            "shape": (n_tot, n_ext),
        }
        dirichlet = np.concatenate([op.dirichlet_facets, recipe["b_rows"]])
        gdim = op.centre.shape[1]
        cen = np.array(centre).reshape(-1, gdim)
        area = np.concatenate([op.area, np.zeros(len(extra_cells))])
        normal = np.vstack([op.normal, np.zeros((len(extra_cells), gdim))])
        new = MPFATransmissibility(
            sp.csr_matrix(recipe["shape"]), sp.csr_matrix((n_tot, 1)), dirichlet, ext_cells,
            cen, area, normal,
        )  # fmt: skip
        recipe["op"] = new
        out = self.refresh(recipe, a)
        out["entry"] = np.array(b_entry, dtype=np.int64)
        return new, out

    # ------------------------------------------------------------------------------- MPFA
    def _extend_mpfa(
        self,
        op: MPFATransmissibility,
        kind: Literal["darcy", "geo"],
        xc: np.ndarray,
        k_cell: np.ndarray,
        bnd: Sequence[tuple[FaultStateBoundary, int]],
        a: np.ndarray,
        k_perp: np.ndarray,
    ) -> tuple[MPFATransmissibility, dict[str, Any]]:
        """The extended operator with MPFA-O matrix and exchange rows: fault
        facets are two-sided internal boundaries of the interaction regions; fault–fault and
        fault-boundary rows stay two-point (recipe items, live aperture). The exchange rows
        depend on the aperture through t⊥ and are rebuilt at commit (:meth:`rebase`)."""
        from geosimux.coupling.flow_models.mpfa import (
            FaultSlots,
            fault_vertices,
            mpfa_fault_entries,
            region_vertices_of_owned,
        )

        geo = self.fv._geo
        n_c = xc.shape[0]
        n_ext = n_c + self.n
        n_rows = op.cells.shape[0]
        cells = op.cells.copy()
        centre = list(op.centre)
        extra_cells: list[tuple[int, int]] = []
        side1_row: dict[int, int] = {}
        x_rows: list[int] = []
        x_cell: list[int] = []
        x_tk: list[float] = []

        def t_matrix(K: int, i: int) -> float:
            n_ = self.normal[i]
            dK = abs(float(np.dot(self.centre[i] - xc[K], n_)))
            kn = float(n_ @ k_cell[K] @ n_) if kind == "darcy" else 1.0
            return self.area[i] * kn / dK

        for i in range(self.n):
            pf = int(self.pfacet[i])
            for side in (0, 1):
                K = int(self.side[i, side])
                if K < 0:
                    continue
                if side == 0:
                    cells[pf] = (K, n_c + i)
                    row = pf
                else:
                    extra_cells.append((K, n_c + i))
                    centre.append(self.centre[i])
                    row = n_rows + len(extra_cells) - 1
                    side1_row[i] = row
                x_rows.append(row)
                x_cell.append(i)
                x_tk.append(t_matrix(K, i))
        n_x = len(extra_cells)
        items: list[tuple[Any, ...]] = []
        r_rows: list[int] = []
        r_cells: list[tuple[int, int]] = []
        for e, cs in enumerate(self.e_cells):
            if cs.size < 2:
                continue
            for p_ in range(cs.size):
                for q_ in range(p_ + 1, cs.size):
                    items.append(("t", e, cs, p_, q_))
                    extra_cells.append((n_c + int(cs[p_]), n_c + int(cs[q_])))
                    centre.append(self.e_centre[e])
                    r_rows.append(n_rows + len(extra_cells) - 1)
                    r_cells.append(extra_cells[-1])
        b_rows: list[int] = []
        b_entry: list[int] = []
        for fb, entry in bnd:
            for c, e in self.boundary_edges(fb):
                extra_cells.append((n_c + c, -1))
                centre.append(self.e_centre[e])
                if entry < 0:
                    continue
                items.append(("b", c, e))
                r_rows.append(n_rows + len(extra_cells) - 1)
                r_cells.append((n_c + c, -1))
                b_rows.append(n_rows + len(extra_cells) - 1)
                b_entry.append(entry)
        n_tot = n_rows + len(extra_cells)
        ext_cells = np.vstack([cells, np.array(extra_cells, dtype=np.int64).reshape(-1, 2)])
        dmask = np.zeros(geo["n_f"], dtype=bool)
        dmask[op.dirichlet_facets] = True
        slots = FaultSlots(
            {int(self.pfacet[i]): i for i in range(self.n)},
            np.zeros(self.n),
            side1_row,
            n_rows + n_x,
        )
        fverts = fault_vertices(geo, slots)
        allv = region_vertices_of_owned(geo)
        static_v = np.setdiff1d(allv, fverts)
        fault_v = np.intersect1d(allv, fverts)
        T_s, Tb_s = mpfa_fault_entries(geo, xc, k_cell, dmask, slots, static_v)
        recipe: dict[str, Any] = {
            "kind": kind,
            "rows": items,
            "row": np.array(r_rows, dtype=np.int64),
            "cells": np.array(r_cells, dtype=np.int64).reshape(-1, 2),
            "n_d0": op.dirichlet_facets.size,
            "b_rows": np.array(b_rows, dtype=np.int64),
            "shape": (n_tot, n_ext),
            "mpfa": {
                "slots": slots,
                "xc": xc,
                "k": k_cell,
                "dmask": dmask,
                "static": (T_s, Tb_s),
                "fault_v": fault_v,
                "k_perp": k_perp,
                "x_rows": np.array(x_rows, dtype=np.int64),
                "x_cell": np.array(x_cell, dtype=np.int64),
                "x_tk": np.array(x_tk),
            },
        }
        dirichlet = np.concatenate([op.dirichlet_facets, recipe["b_rows"]])
        gdim = op.centre.shape[1]
        cen = np.array(centre).reshape(-1, gdim)
        area = np.concatenate([op.area, np.zeros(len(extra_cells))])
        normal = np.vstack([op.normal, np.zeros((len(extra_cells), gdim))])
        new = MPFATransmissibility(
            sp.csr_matrix(recipe["shape"]), sp.csr_matrix((n_tot, 1)), dirichlet, ext_cells,
            cen, area, normal,
        )  # fmt: skip
        recipe["op"] = new
        self.rebase(recipe, a)
        out = self.refresh(recipe, a)
        out["entry"] = np.array(b_entry, dtype=np.int64)
        return new, out

    def _t_perp(self, recipe: dict[str, Any], a: np.ndarray) -> np.ndarray:
        """Normal conductance per unit area of the fault half: k⊥/(a/2) (Darcy) or 1/(a/2)
        (geometric operators; the coefficients are weighted on the rows)."""
        m = recipe["mpfa"]
        half = 0.5 * np.maximum(a, 1e-300)
        if recipe["kind"] == "darcy":
            kp = m["k_perp"]
            return np.where(np.isfinite(kp), kp / half, np.inf)
        return 1.0 / half

    def rebase(self, recipe: dict[str, Any], a: np.ndarray) -> None:
        """MPFA mode: recompute the interaction regions at the fault vertices for the aperture
        ā (the exchange rows). No effect in TPFA mode."""
        m = recipe.get("mpfa")
        if m is None:
            return
        from geosimux.coupling.flow_models.mpfa import mpfa_fault_entries

        slots = m["slots"]
        slots.t_perp[:] = self._t_perp(recipe, a)
        T_f, Tb_f = mpfa_fault_entries(self.fv._geo, m["xc"], m["k"], m["dmask"], slots,
                                       m["fault_v"])  # fmt: skip
        T = (m["static"][0] + T_f).tocoo()
        recipe["base"] = (T.row, T.col, T.data)
        Tb = (m["static"][1] + Tb_f).tocoo()
        recipe["Tb0"] = sp.coo_matrix((Tb.data, (Tb.row, Tb.col)),
                                      shape=(recipe["shape"][0], recipe["n_d0"]))  # fmt: skip
        recipe["a_base"] = np.array(a, copy=True)

    def refresh(self, recipe: dict[str, Any], a: np.ndarray) -> dict[str, Any]:
        """Recompute the fault rows of an extended operator (in place) for the aperture ā;
        returns the weighting data and dT/dā."""
        op: MPFATransmissibility = recipe["op"]
        T, t0, t1, dT = self.row_values(recipe, a)
        rr, rc = recipe["row"], recipe["cells"]
        inner = rc[:, 1] >= 0
        br, bc, bv = recipe["base"]
        rows = np.concatenate([br, rr, rr[inner]])
        cols = np.concatenate([bc, rc[:, 0], rc[inner, 1]])
        vals = np.concatenate([bv, T, -T[inner]])
        op.T = sp.csr_matrix((vals, (rows, cols)), shape=recipe["shape"])
        n_d0 = recipe["n_d0"]
        Tb0 = recipe["Tb0"]
        b_rows = recipe["b_rows"]
        pos = {int(r): m for m, r in enumerate(rr)}
        bval = np.array([T[pos[int(r)]] for r in b_rows], dtype=float)
        b_cols = np.concatenate([Tb0.col, n_d0 + np.arange(b_rows.size)])
        op.Tb = sp.csr_matrix(
            (np.concatenate([Tb0.data, -bval]), (np.concatenate([Tb0.row, b_rows]), b_cols)),
            shape=(recipe["shape"][0], n_d0 + b_rows.size),
        )
        n_tot = recipe["shape"][0]
        th0 = np.full(n_tot, np.nan)
        th1 = np.full(n_tot, np.nan)
        th0[rr[inner]], th1[rr[inner]] = t0[inner], t1[inner]
        m = recipe.get("mpfa")
        if m is not None:  # exchange rows: two-point halves of the matrix and fault sides
            ab = recipe["a_base"]
            i = m["x_cell"]
            tp = self._t_perp(recipe, ab)[i]
            th0[m["x_rows"]] = m["x_tk"]
            th1[m["x_rows"]] = self.area[i] * tp
        weighted = np.isfinite(th0) & np.isfinite(th1)
        return {
            "recipe": recipe,
            "T": T,
            "weighted": weighted,
            "t0": np.where(weighted, th0, 0.0),
            "t1": np.where(weighted, th1, 0.0),
            "dT": dT,
        }

    # ------------------------------------------------------------------------------- state
    def _pc_of(self, s_g: np.ndarray) -> np.ndarray:
        """p_c of the fault DG0 dofs at the given S_g (pressure update)."""
        sl = 1.0 - s_g
        out = np.zeros_like(sl)
        for k, f in enumerate(self.faults):
            if not f.capillarity:
                continue
            idx = self.dof[self.fault_id == k]
            out[idx] = f.law.capillary_pressure(sl[idx])[0]
        return out

    def update_properties(self, clamp: bool = True) -> None:
        from geosimux.multiphase.hysteresis import imbibition_krg, land_constant

        s = self.s.x.array
        self.s_q.x.array[:] = s
        sl = 1.0 - s
        for k, f in enumerate(self.faults):
            idx = self.dof[self.fault_id == k]
            if f.capillarity:
                pc, dpc = f.law.capillary_pressure(sl[idx])
            else:
                pc, dpc = np.zeros(idx.size), np.zeros(idx.size)
            krl, dkrl = f.law.relperm_liquid(sl[idx])
            krg, dkrg = f.law.relperm_gas(sl[idx])
            if f.trapping is not None:
                c = land_constant(f.trapping.s_gt_max, 1.0 - f.law.s_lr)
                krg, dkrg_dsg = imbibition_krg(f.law, s[idx], self.sg_max.x.array[idx], c)
                dkrg = -dkrg_dsg
            for key, v, d in (("pc", pc, dpc), ("krl", krl, dkrl), ("krg", krg, dkrg)):
                self._sat[key][0].x.array[idx] = v
                self._sat[key][1].x.array[idx] = -d
        for g in [self.s_q] + [g for pair in self._sat.values() for g in pair]:
            g.x.scatter_forward()
        self._bl.update(clamp=clamp)
        self._bg.update(clamp=clamp)
        if self._gy is not None:
            self._gy.update()

    def phase_state(self, ph: str, thermal: bool) -> dict[str, np.ndarray]:
        """Fault-cell analogue of ``TwoPhaseFV._mpfa_phase_state``."""
        dof = self.dof
        p = self.p.x.array[dof]
        pc, dpc = (f.x.array[dof] for f in self._sat["pc"])
        if ph == "l":
            ents = self._bl._entries
            er, em = ents["rho_l"], ents["mu_l"]
            pa, dpa_ds = p, np.zeros_like(p)
            kr, dkr = (f.x.array[dof] for f in self._sat["krl"])
        else:
            ents = self._bg._entries
            er, em = ents["rho_g"], ents["mu_g"]
            pa, dpa_ds = p + pc, dpc
            kr, dkr = (f.x.array[dof] for f in self._sat["krg"])
        rho, drho = er.value.x.array[dof], er.dp.x.array[dof]
        mu, dmu = em.value.x.array[dof], em.dp.x.array[dof]
        drho_t, dmu_t = er.dT.x.array[dof], em.dT.x.array[dof]
        drho_y, dmu_y = np.zeros_like(rho), np.zeros_like(mu)
        if ph != "l" and self._gy is not None:  # gas at Y
            rho, drho, drho_t, drho_y = self._gy.arrays("rho", dof)
            mu, dmu, dmu_t, dmu_y = self._gy.arrays("mu", dof)
        mob = rho * kr / mu
        dmob_dpa = kr * (drho * mu - rho * dmu) / mu**2
        if not thermal:
            drho_t, dmu_t = np.zeros_like(rho), np.zeros_like(mu)
        out = {
            "drho_dT": drho_t,
            "dmob_dT": kr * (drho_t * mu - rho * dmu_t) / mu**2,
            "pa": pa,
            "dpa_ds": dpa_ds,
            "rho": rho,
            "drho_dp": drho,
            "drho_ds": drho * dpa_ds,
            "mob": mob,
            "dmob_dp": dmob_dpa,
            "dmob_ds": dmob_dpa * dpa_ds + rho * dkr / mu,
        }
        if getattr(self.fv, "_ld", False):
            out["drho_dy"] = drho_y
            out["dmob_dy"] = kr * (drho_y * mu - rho * dmu_y) / mu**2
        return out

    def entry(self, bridge: str, key: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        e = (self._bl if bridge == "l" else self._bg)._entries[key]
        return e.value.x.array[self.dof], e.dp.x.array[self.dof], e.dT.x.array[self.dof]

    def conductivity(self) -> tuple[np.ndarray, np.ndarray]:
        """Λ_f and dΛ_f/dS_g per fault cell."""
        th = self.fv.therm
        phi = self.phi.x.array[self.dof]
        sg = self.s.x.array[self.dof]
        lam = (1.0 - phi) * self._lam_s + phi * ((1.0 - sg) * th.lambda_l + sg * th.lambda_g)
        return lam, phi * (th.lambda_g - th.lambda_l)

    def law_of(self, fault: str) -> tuple[SaturationLaw, bool]:
        f = self.faults[[g.name for g in self.faults].index(fault)]
        return f.law, f.capillarity

    def commit(self) -> None:
        from dolfinx import fem

        pts = self.Q.element.interpolation_points
        if not hasattr(self, "_mass_expr"):
            m = self.mass_density()
            self._mass_expr = {k: fem.Expression(v, pts) for k, v in m.items()}
        for k, out in (("b", self.m_b_n), ("c", self.m_c_n), ("E", self.e_n)):
            if k in self._mass_expr:
                out.interpolate(self._mass_expr[k])
                out.x.scatter_forward()
        np.maximum(self.sg_max.x.array, self.s.x.array, out=self.sg_max.x.array)
        self.a_n.x.array[:] = self.a.x.array

    def liquid_water_cells(self) -> np.ndarray:
        """Liquid-water mass of every fault cell [kg] (fault-cell order; S-A)."""
        from dolfinx import fem
        import ufl  # noqa: F401

        fv = self.fv
        if not hasattr(self, "_lw_expr"):
            w = self.phi * (1.0 - self.s) * self.rho_l * (1.0 - self.x) * (1.0 - fv.comp.salt_mass_fraction)
            self._lw_expr = fem.Expression(w, self.Q.element.interpolation_points)
            self._lw = fem.Function(self.Q)
        self._lw.interpolate(self._lw_expr)
        return self._lw.x.array[self.dof] * self.a.x.array[self.dof] * self.area

    def masses(self) -> dict[str, float]:
        """Fault component masses and energy [kg, J] (per unit depth in 2D)."""
        from dolfinx import fem
        from mpi4py import MPI

        pts = self.Q.element.interpolation_points
        out = {}
        g = fem.Function(self.Q)
        for k, v in self.mass_density().items():
            g.interpolate(fem.Expression(v, pts))
            arr = g.x.array[self.dof] * self.a.x.array[self.dof] * self.area
            out[k] = float(self.fv.msh.comm.allreduce(float(arr[: self.n_own].sum()), op=MPI.SUM))
        return out

    def set_initial(self, p_l: Any, s_g: Any, x_l: Any, temperature: Any) -> None:
        """Fault initial state: numbers, or callables of the facet centres x (3, n)."""
        gdim = self.centre.shape[1]
        x3 = np.zeros((3, self.n))
        x3[:gdim] = self.centre.T
        for f, v in ((self.p, p_l), (self.s, s_g), (self.x, x_l), (self.Tf, temperature)):
            vals = np.asarray(v(x3), dtype=float) if callable(v) else np.full(self.n, float(v))
            f.x.array[self.dof] = vals - (float(getattr(self.fv, "p_ref", 0.0)) if f is self.p else 0.0)
            f.x.scatter_forward()
        self.sg_max.x.array[:] = self.s.x.array

    def set_reference_pressure(self) -> None:
        """π_f,0 = π_f at the current (initial) state; needs the saturation functions."""
        from dolfinx import fem

        self.pi_0.interpolate(fem.Expression(self.pi, self.Q.element.interpolation_points))
        self.pi_0.x.scatter_forward()
