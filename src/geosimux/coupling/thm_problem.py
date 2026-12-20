"""Monolithic, bidirectionally coupled u–p–T problem with integration-point creep.

:class:`THMProblem` assembles the residuals for plane strain, axisymmetry or 3D
(:mod:`.kinematics`), with region-wise materials (:mod:`.materials`) and the constitutive
update at the integration points (:mod:`.constitutive_bridge`). The Jacobian is the UFL
derivative of the residual written with Taylor-linearised quadrature data, so it
contains the algorithmic tangents and every coupling chain. It is solved by PETSc SNES (Newton)
with a per-block convergence test (spec 01 §G.6) and implements the
:class:`geosimux.solvers.time_control.StepDriver` protocol, so the adaptive step loop accepts,
rejects and rolls back steps exactly as for the material point.

Units: SI. Signs: tension-positive stress, compression-positive absolute pore pressure p,
absolute temperature T [K].
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal, cast

import numpy as np

from geosimux.core.errors import LocalSolveFailure
from geosimux.coupling.constitutive_bridge import ConstitutiveBridge
from geosimux.coupling.kinematics import Hypothesis, Kinematics
from geosimux.coupling.materials import CoefficientFields, Region
from geosimux.fractures.geometry import colour_faults, fault_support_cells, find_junctions
from geosimux.fractures.interface import Interface
from geosimux.loading.waveforms import Constant as ConstantWave
from geosimux.loading.waveforms import Waveform, merge_breakpoints
from geosimux.physics.base import FieldName
from geosimux.solvers.convergence import BlockNorms, BlockTolerance, all_blocks_converged
from geosimux.solvers.time_control import (
    IntegrationReport,
    StepMetrics,
    StepOutcome,
    TimeController,
    TimeStepPolicy,
    integrate,
)

FIELD_ORDER: tuple[FieldName, ...] = ("M", "H", "T")
NONLOCAL_FIELDS: dict[str, str] = {"eq": "G", "zeta": "Gz", "alpha": "Ga"}
"""Nonlocal channel → field name, in field order."""
ValueLike = float | Waveform | Callable[..., Any]


# ============================================================================ settings
@dataclass
class THMSettings:
    """Numerical and modelling switches."""

    hypothesis: Hypothesis
    fields: tuple[FieldName, ...] = ("M", "H", "T")
    u_degree: int = 2
    p_degree: int = 1
    T_degree: int = 1
    g_degree: int = 1
    """Degree of the nonlocal equivalent-strain field "G" (gradient damage)."""
    quadrature_degree: int | None = None
    source_quadrature_degree: int = 6
    gravity: tuple[float, ...] | None = None
    supg: bool = False
    reversible_coupling: bool = False
    dissipation_heating: bool = False
    lag_permeability: bool = False
    inactive_pressure: float | Waveform = 0.0
    """Uniform pore pressure when 'H' is not solved; a Waveform makes it time dependent."""
    inactive_temperature: float | None = None
    linear_solver: Literal["lu", "fieldsplit"] = "lu"
    max_newton: int = 15
    line_search: Literal["basic", "bt"] = "basic"
    tolerances: Mapping[str, BlockTolerance] = field(
        default_factory=lambda: {
            "M": BlockTolerance(rtol=1e-10, atol=0.0, stol=1e-9),
            "H": BlockTolerance(rtol=1e-10, atol=0.0, stol=1e-9),
            "T": BlockTolerance(rtol=1e-10, atol=0.0, stol=1e-9),
        }
    )
    residual_floor: float = 1e-12
    """Absolute residual floor per block, relative to its characteristic norm (1 MPa, 1 K)."""
    porosity_bounds: tuple[float, float] = (1e-4, 1.0 - 1e-4)
    petsc_prefix: str = "thm_"
    enrichment: Literal["coloured", "per_fault"] = "coloured"
    """Interfaces with disjoint supports share one jump field ("coloured"), or
    every interface gets its own field ("per_fault", the layout)."""
    reduced_factorisation: bool = True
    """With interfaces and LU: factorise only the active dofs."""
    split_cell_integrals: bool = True
    """With interfaces: integrate cells off every fault support without the enrichment terms
    (exact: the jump fields vanish there)."""
    fluid_density: Any = None
    """A :class:`geosimux.fluids.water.WaterDensityModel`. If set, the matrix fluid storage of
    the single-phase model uses the exact increment φ₀[ln ρ_w(p, T) − ln ρ_w(p_n, T_n)] instead
    of φ₀Δp/K_f − φ₀β_fΔT; K_f, β_f and ``biot_modulus_override`` of the regions
    are then not used there. Fracture storage, heat capacity and advection keep ρ_f0, K_f."""
    fluid_viscosity: Any = None
    """A :class:`geosimux.fluids.water.VogelWaterViscosity`. If set, the matrix Darcy flux uses
    μ_w(p, T) of the model instead of the regions' Arrhenius μ_f(T). Fracture flow
    and the permeability output keep the regions' law."""
    flow_model: Literal["single_phase_cg"] = "single_phase_cg"
    """Hydraulic and thermal balances: the verified single-phase CG model.
    The multiphase DG0 model is added in Stage B."""
    abutting: Literal["enriched", "tip"] = "enriched"
    """Abutting (T/Y) junctions: restricted branch enrichment, or "tip" (the
    branch's jump held at zero on the junction line: wrong kinematics, negative control only)."""


# ============================================================================ boundary data
@dataclass
class _Dirichlet:
    field: str  # FieldName or an interface field ("J1", "J1_2", ...)
    component: int | None
    value: ValueLike
    bc: Any
    function: Any


@dataclass
class _Boundary:
    kind: str
    boundary: str
    value: Any
    extra: dict[str, Any] = field(default_factory=dict)


def _wave(value: ValueLike) -> Waveform | None:
    if isinstance(value, Waveform):
        return value
    if isinstance(value, int | float):
        return ConstantWave(float(value))
    return None


# ============================================================================ problem
class THMProblem:
    """Monolithic THM problem with creep at the integration points."""

    def __init__(
        self,
        msh: Any,
        regions: Sequence[Region],
        settings: THMSettings,
        interfaces: Sequence[Interface] = (),
    ) -> None:
        import basix.ufl
        import ufl
        from dolfinx import default_real_type, fem

        self.msh = msh
        self.settings = settings
        self.kin = Kinematics(msh, settings.hypothesis)
        base_fields: tuple[FieldName, ...] = tuple(f for f in FIELD_ORDER if f in settings.fields)
        if "M" not in base_fields:
            raise ValueError("field 'M' is mandatory")
        self.interfaces = list(interfaces)
        if self.interfaces and settings.hypothesis == "axisymmetric":
            raise ValueError("interfaces are implemented for plane strain and 3D")
        # jump fields follow the displacement:
        # ("M", "J1", ..., "J1_2", ..., "H", "T"). Interfaces with disjoint supports share one
        # field ("colour"), so the field count does not grow with the number of faults
        self.supports: list[np.ndarray] = [
            fault_support_cells(msh, i.geometry) for i in self.interfaces
        ]
        if settings.enrichment == "per_fault":
            self.colours: list[int] = list(range(len(self.interfaces)))
        else:
            self.colours = colour_faults(msh, self.supports)
        n_colours = max(self.colours) + 1 if self.colours else 0
        self.jump_fields: tuple[str, ...] = tuple(f"J{c + 1}" for c in range(n_colours))
        # crossing interfaces: junction enrichment H_k H_l u_Jkl (Daux et al. 2000);
        # abutting (T/Y) interfaces: the branch's Heaviside restricted to its side of the main
        # fault, no extra field
        all_junctions = find_junctions(
            msh, [i.geometry for i in self.interfaces], abutting=settings.abutting
        )
        self.junctions: list[dict[str, Any]] = [j for j in all_junctions if j["kind"] == "crossing"]
        self.abutments: list[dict[str, Any]] = [j for j in all_junctions if j["kind"] == "abutting"]
        self.junction_fields: tuple[str, ...] = tuple(j["field"] for j in self.junctions)
        self.enriched_fields: tuple[str, ...] = self.jump_fields + self.junction_fields
        # nonlocal channels: one field per channel, one ℓ per channel
        lengths: dict[str, set[float]] = {}
        for r in regions:
            for ch, ell in r.model.nonlocal_lengths().items():
                lengths.setdefault(ch, set()).add(float(ell))
        bad = {ch: v for ch, v in lengths.items() if len(v) > 1}
        if bad:
            raise ValueError(f"nonlocal channels need one length per problem, got {bad}")
        unknown = set(lengths) - set(NONLOCAL_FIELDS)
        if unknown:
            raise ValueError(f"unknown nonlocal channels {unknown}")
        self.nonlocal_lengths: dict[str, float] = {
            ch: next(iter(lengths[ch])) for ch in NONLOCAL_FIELDS if ch in lengths
        }
        if self.nonlocal_lengths and settings.linear_solver != "lu":
            raise ValueError(
                "gradient damage (field 'G') needs linear_solver 'lu'; so do the nonlocal fields"
            )
        self.fields: tuple[str, ...] = (
            "M",
            *self.enriched_fields,
            *(f for f in base_fields if f != "M"),
            *(NONLOCAL_FIELDS[ch] for ch in self.nonlocal_lengths),
        )
        self.regions = list(regions)
        if settings.fluid_density is not None and any(
            r.properties.biot_modulus_override is not None for r in self.regions
        ):
            raise ValueError("fluid_density cannot be combined with biot_modulus_override")
        cell_name = msh.topology.cell_name()
        self.tensor_cells = cell_name in ("quadrilateral", "hexahedron")
        q = settings.quadrature_degree
        self.qdeg = q if q is not None else (4 if self.tensor_cells else 2)
        gdim = msh.geometry.dim
        elements = []
        degrees = {
            "M": settings.u_degree,
            "H": settings.p_degree,
            "T": settings.T_degree,
            **dict.fromkeys(NONLOCAL_FIELDS.values(), settings.g_degree),
        }
        degrees |= dict.fromkeys(self.enriched_fields, settings.u_degree)
        for name in self.fields:
            shape = (gdim,) if name == "M" or name in self.enriched_fields else None
            elements.append(
                basix.ufl.element(
                    "Lagrange",
                    msh.basix_cell(),
                    degrees[name],
                    shape=shape,
                    dtype=default_real_type,
                )
            )
        element = elements[0] if len(elements) == 1 else basix.ufl.mixed_element(elements)
        self.W = fem.functionspace(msh, element)
        self.index = {name: i for i, name in enumerate(self.fields)}
        self.warm_start = False
        """Start the next ``try_step`` Newton from the current iterate instead of the committed
        state (outer interface iterations). The constitutive update always starts
        from the committed history, so this changes only the Newton initial guess."""
        self.w = fem.Function(self.W, name="state")
        self.w_n = fem.Function(self.W, name="state_n")
        # Any: the dolfinx stubs type Constant.value as an array, scalars are assigned here
        self.dt: Any = fem.Constant(msh, default_real_type(0.0))
        self.time: Any = fem.Constant(msh, default_real_type(0.0))
        self.t = 0.0
        if len(self.fields) == 1:
            trial, prev = (self.w,), (self.w_n,)
            tests: tuple[Any, ...] = (ufl.TestFunction(self.W),)
        else:
            trial, prev = ufl.split(self.w), ufl.split(self.w_n)
            tests = ufl.split(ufl.TestFunction(self.W))
        self.u_, self.un_, self.v_ = _pick(self.fields, "M", trial, prev, tests)
        # u = u_c + Σ_c H̃_c u_Jc; u_c is the continuous part. H̃_c
        # equals H_k on the support of each interface k of colour c and 0 elsewhere, where all
        # jump dofs of the colour are held at zero anyway (exact)
        self.uc_, self.ucn_, self.vc_ = self.u_, self.un_, self.v_
        self.colour_heaviside = [self._colour_heaviside(c) for c in range(n_colours)]
        colour_fields = []
        for c, jf in enumerate(self.jump_fields):
            J, Jn, vJ = _pick(self.fields, jf, trial, prev, tests)
            Hc = self.colour_heaviside[c]
            self.u_ = self.u_ + Hc * J
            self.un_ = self.un_ + Hc * Jn
            self.v_ = self.v_ + Hc * vJ
            colour_fields.append((J, Jn, vJ))
        for k, iface in enumerate(self.interfaces):
            c = self.colours[k]
            J, Jn, vJ = colour_fields[c]
            iface.data.update(
                {
                    "field": self.jump_fields[c],
                    "colour": c,
                    "index": k,
                    "support_cells": self.supports[k],
                    "J": J,
                    "Jn": Jn,
                    "vJ": vJ,
                    "jump": J,
                    "jump_n": Jn,
                    "vjump": vJ,
                }
            )
        for ab in self.abutments:
            # ⟦u⟧ across the main fault k picks up D_kl u_Jl
            k, l = ab["main"], ab["branch"]
            ab["D"] = self._abutment_jump_factor(ab)
            d, dl = self.interfaces[k].data, self.interfaces[l].data
            d["jump"] = d["jump"] + ab["D"] * dl["J"]
            d["jump_n"] = d["jump_n"] + ab["D"] * dl["Jn"]
            d["vjump"] = d["vjump"] + ab["D"] * dl["vJ"]
        for jn in self.junctions:
            Jkl, Jkln, vJkl = _pick(self.fields, jn["field"], trial, prev, tests)
            k, l = jn["k"], jn["l"]
            Hk = self.interfaces[k].geometry.heaviside
            Hl = self.interfaces[l].geometry.heaviside
            self.u_ = self.u_ + Hk * Hl * Jkl
            self.un_ = self.un_ + Hk * Hl * Jkln
            self.v_ = self.v_ + Hk * Hl * vJkl
            # the jump across Γ_k picks up H_l u_Jkl (H_l is single-valued on every Γ_k facet)
            for a_, b_ in ((k, l), (l, k)):
                d = self.interfaces[a_].data
                Hb = self.interfaces[b_].geometry.heaviside
                d["jump"] = d["jump"] + Hb * Jkl
                d["jump_n"] = d["jump_n"] + Hb * Jkln
                d["vjump"] = d["vjump"] + Hb * vJkl
        t_inactive = settings.inactive_temperature
        if "T" not in self.fields and t_inactive is None:
            t_inactive = float(regions[0].properties.t_ref)
        p_in = settings.inactive_pressure
        p_in_wave = p_in if isinstance(p_in, Waveform) else None
        self._p_inactive: Any = fem.Constant(
            msh,
            default_real_type(
                p_in_wave.value(0.0) if p_in_wave is not None else float(cast(float, p_in))
            ),
        )
        self._T_inactive: Any = fem.Constant(msh, default_real_type(t_inactive or 0.0))
        if "H" in self.fields:
            self.p_, self.pn_, self.q_ = _pick(self.fields, "H", trial, prev, tests)
        else:
            self.p_, self.pn_, self.q_ = self._p_inactive, self._p_inactive, None
        if "T" in self.fields:
            self.T_, self.Tn_, self.th_ = _pick(self.fields, "T", trial, prev, tests)
        else:
            self.T_, self.Tn_, self.th_ = self._T_inactive, self._T_inactive, None
        self.nonlocal_trial: dict[str, tuple[Any, Any, Any]] = {
            ch: _pick(self.fields, NONLOCAL_FIELDS[ch], trial, prev, tests)
            for ch in self.nonlocal_lengths
        }
        self.coeff = CoefficientFields(msh, self.regions)
        from geosimux.coupling.flow_models import FLOW_MODELS

        self.flow = FLOW_MODELS[settings.flow_model]()
        self._fluid_storage: Any = None
        self.bridge = ConstitutiveBridge(
            self.kin,
            self.regions,
            self.qdeg,
            self.u_,
            self.p_,
            self.T_,
            nonlocal_fields={ch: t[0] for ch, t in self.nonlocal_trial.items()},
        )
        self.phi_n = fem.Function(self.bridge.space_s, name="porosity_n")
        phi0_q = fem.Expression(self.coeff["phi0"], self.bridge.points)
        self._fill_quadrature(self.phi_n, phi0_q)
        self.dx = ufl.Measure("dx", domain=msh, metadata={"quadrature_degree": self.qdeg})
        self.dx_src = ufl.Measure(
            "dx", domain=msh, metadata={"quadrature_degree": settings.source_quadrature_degree}
        )
        self._boundaries: dict[str, np.ndarray] = {}
        self._dirichlet: list[_Dirichlet] = []
        self._natural: list[_Boundary] = []
        self._sources: dict[FieldName, list[Any]] = {"M": [], "H": [], "T": []}
        self._wave_constants: list[tuple[Any, list[Waveform]]] = []
        if p_in_wave is not None:
            self._wave_constants.append((self._p_inactive, [p_in_wave]))
        self._problem: Any = None
        self._closed = False
        self._failed = False
        self._failure_msg = ""
        self.block_ref: dict[str, float] = {f: 0.0 for f in self.fields}
        self.history: list[dict[str, Any]] = []
        self._newton_log: list[dict[str, float]] = []
        self.timings: dict[str, float] = {
            "update": 0.0,
            "residual": 0.0,
            "jacobian": 0.0,
            "solve": 0.0,
        }
        self.n_residual_evals = 0
        self.stagnation_exits = 0
        """Steps accepted because Newton updates reached machine precision (diagnostic)."""
        self.n_jacobian_evals = 0
        self._dof_index: dict[str, np.ndarray] = {}
        n_owned = self.W.dofmap.index_map.size_local * self.W.dofmap.index_map_bs
        for name in self.fields:
            sub = self.W if len(self.fields) == 1 else self.W.sub(self.index[name])
            dofs = (
                np.arange(n_owned)
                if sub is self.W
                else np.asarray(sub.collapse()[1], dtype=np.int64)
            )
            self._dof_index[name] = dofs[dofs < n_owned]
        keys = (
            "storage",
            "neumann",
            "dirichlet",
            "source",
            "advection",
            "thermoelastic",
            "closure",
            "imbalance",
        )
        self.cumulative = {"fluid": dict.fromkeys(keys, 0.0), "energy": dict.fromkeys(keys, 0.0)}
        self._enrichment_constrained: list[np.ndarray] = []
        """Local W dofs of jump fields held at zero off Γ (excluded from the reduced solve)."""
        self._colour_data = [self._setup_colour(c) for c in range(n_colours)]
        for iface in self.interfaces:
            self._setup_interface(iface)
        for c in range(n_colours):
            self._constrain_colour(c)
        for jn in self.junctions:
            self._setup_junction(jn)

    # ------------------------------------------------------------------ interfaces
    def _tol(self, f: str) -> BlockTolerance:
        """Block tolerance; jump fields use the displacement tolerance."""
        tol = self.settings.tolerances
        return tol[f] if f in tol else tol["M"]

    def _colour_heaviside(self, c: int) -> Any:
        """DG0 field H̃_c: H_k on the support cells of every interface k of colour c, else 0."""
        import basix.ufl
        from dolfinx import default_real_type, fem

        V0 = fem.functionspace(
            self.msh, basix.ufl.element("DG", self.msh.basix_cell(), 0, dtype=default_real_type)
        )
        Hc = fem.Function(V0, name=f"H_colour{c + 1}")
        for k, iface in enumerate(self.interfaces):
            if self.colours[k] != c:
                continue
            cells = self.supports[k]
            Hk = iface.geometry.heaviside
            src = np.asarray(Hk.function_space.dofmap.list)[cells, 0]
            dst = np.asarray(V0.dofmap.list)[cells, 0]
            Hc.x.array[dst] = self._enrichment_heaviside(k)[src]
        Hc.x.scatter_forward()
        return Hc

    def _enrichment_heaviside(self, k: int) -> np.ndarray:
        """Cell values of the enrichment function of interface k (DG0 dof order of H_k).

        H_k, restricted to its side of every main fault on which k ends (an abutting branch,
        E_l = H_l χ_s(k)).
        """
        Hk = self.interfaces[k].geometry.heaviside
        vals = np.array(Hk.x.array, copy=True)
        for ab in self.abutments:
            if ab["branch"] != k:
                continue
            Hm = self.interfaces[ab["main"]].geometry.heaviside
            # same DG0 layout for all Heavisides (built in the same space type on one mesh)
            vals = np.where(Hm.x.array * ab["side"] > 0.0, vals, 0.0)
        return vals

    def _abutment_jump_factor(self, ab: dict[str, Any]) -> Any:
        """DG0 field D_kl = ⟦E_l⟧ across the main fault k, single-valued across Γ_k.

        Both cells of a Γ_k facet get σ_s H_l(cell on side s); zero elsewhere.
        """
        import basix.ufl
        from dolfinx import default_real_type, fem

        k, l, side = ab["main"], ab["branch"], ab["side"]
        gk, gl = self.interfaces[k].geometry, self.interfaces[l].geometry
        V0 = fem.functionspace(
            self.msh, basix.ufl.element("DG", self.msh.basix_cell(), 0, dtype=default_real_type)
        )
        D = fem.Function(V0, name=f"D_{gk.name}_{gl.name}")
        tdim = self.msh.topology.dim
        self.msh.topology.create_connectivity(tdim - 1, tdim)
        f2c = self.msh.topology.connectivity(tdim - 1, tdim)
        dm0 = V0.dofmap
        hk_dm = gk.heaviside.function_space.dofmap
        in_support = np.zeros(
            self.msh.topology.index_map(tdim).size_local
            + self.msh.topology.index_map(tdim).num_ghosts,
            dtype=bool,
        )
        in_support[self.supports[l]] = True
        assigned: dict[int, float] = {}
        for f in gk.facets:
            cells = f2c.links(f)
            if len(cells) != 2:
                continue
            hk = [gk.heaviside.x.array[hk_dm.cell_dofs(c)[0]] for c in cells]
            near = cells[0] if hk[0] * side > 0.0 else cells[1]
            if not in_support[near]:
                continue
            value = side * float(
                gl.heaviside.x.array[gl.heaviside.function_space.dofmap.cell_dofs(near)[0]]
            )
            for c in cells:
                c = int(c)
                if c in assigned and assigned[c] != value:
                    raise ValueError(
                        f"abutting junction '{gl.name}' on '{gk.name}': a cell has two "
                        "Γ facets with different jump factors (non-planar main fault)"
                    )
                assigned[c] = value
                D.x.array[dm0.cell_dofs(c)[0]] = value
        D.x.scatter_forward()
        return D

    def _setup_colour(self, c: int) -> dict[str, Any]:
        """Spaces and shared state fields of one colour.

        States live in cell-wise (DG) Lagrange spaces of the jump degree: at the nodes of Γ they
        coincide with the GLL points, and at a junction line they are two-valued like the jump
        . Every interface of the colour writes only its own nodes.
        """
        import basix.ufl
        from dolfinx import default_real_type, fem

        jf = self.jump_fields[c]
        sub = self.W.sub(self.index[jf])
        Vv, parent = sub.collapse()
        gdim = self.msh.geometry.dim
        cell = self.msh.basix_cell()
        deg = self.settings.u_degree
        Vdv = fem.functionspace(
            self.msh,
            basix.ufl.element(
                "Lagrange", cell, deg, shape=(gdim,), discontinuous=True, dtype=default_real_type
            ),
        )
        Vs = fem.functionspace(
            self.msh,
            basix.ufl.element("Lagrange", cell, deg, discontinuous=True, dtype=default_real_type),
        )
        mode_last = fem.Function(Vs, name=f"mode_colour{c + 1}")
        mode_last.x.array[:] = -1.0
        return {
            "field": jf,
            "sub": sub,
            "Vv": Vv,
            "parent": np.asarray(parent, dtype=np.int32).reshape(-1),
            "Vdv": Vdv,
            "Vs": Vs,
            "normal": fem.Function(Vdv, name=f"N_colour{c + 1}"),
            "states": {
                "sp": fem.Function(Vdv, name=f"sp_colour{c + 1}"),
                "t0": fem.Function(Vdv, name=f"t0_colour{c + 1}"),
                "gd": fem.Function(Vs, name=f"gd_colour{c + 1}"),
                "kappa": fem.Function(Vs, name=f"kappa_colour{c + 1}"),
            },
            "mode_last": mode_last,
            "tmp_v": fem.Function(Vdv),
            "tmp_s": fem.Function(Vs),
            "free": [],
        }

    def _setup_interface(self, iface: Interface) -> None:
        """Free jump dofs, state masks and the nodal normal of one interface."""
        from dolfinx import fem

        geo = iface.geometry
        cd = self._colour_data[iface.data["colour"]]
        sub, Vv, Vdv, Vs = cd["sub"], cd["Vv"], cd["Vdv"], cd["Vs"]
        gdim = self.msh.geometry.dim
        fdim = self.msh.topology.dim - 1
        edim = self.msh.topology.dim - 2
        cells = iface.data["support_cells"]
        cd["normal"].interpolate(
            lambda x: np.asarray(geo.spec.normal(x), dtype=float)[:gdim], cells0=cells
        )
        cd["normal"].x.scatter_forward()
        # free jump dofs: on Γ facets, not on tip lines; the colour holds every other dof at zero
        on_gamma = fem.locate_dofs_topological((sub, Vv), fdim, geo.facets)
        tip = fem.locate_dofs_topological((sub, Vv), edim, geo.tip_edges)
        free_c = np.setdiff1d(np.asarray(on_gamma[1]), np.asarray(tip[1]))
        cd["free"].append(free_c)
        n_blocks = Vv.dofmap.index_map.size_local + Vv.dofmap.index_map.num_ghosts
        bs = Vv.dofmap.index_map_bs
        mask_v = np.zeros(n_blocks * bs, dtype=bool)
        mask_v[free_c] = True
        # state masks: the DG dofs of the support cells located at free nodes of Γ, matched by
        # coordinates (each space has its own numbering; a mask built in another numbering
        # scrambled the states, F-03)
        free_nodes = np.unique(free_c // bs)
        x_free = Vv.tabulate_dof_coordinates()[free_nodes]
        n_s = Vs.dofmap.index_map.size_local + Vs.dofmap.index_map.num_ghosts
        cand = np.unique(np.asarray(Vs.dofmap.list)[cells].reshape(-1))
        mask_s = np.zeros(n_s, dtype=bool)
        if len(cand):
            mask_s[cand[_match_coordinates(Vs.tabulate_dof_coordinates()[cand], x_free)]] = True
        iface.data.update(
            {
                "Vv": Vv,
                "Vs": Vs,
                "Vdv": Vdv,
                "normal": cd["normal"],
                "states": cd["states"],
                "colour_data": cd,
                "mask_v": mask_v,
                "mask_s": mask_s,
                "mask_state_v": np.repeat(mask_s, gdim),
                "n_free_dofs": len(free_c),
            }
        )

    def _constrain_colour(self, c: int) -> None:
        """Hold the colour's jump dofs at zero except the free dofs of its interfaces."""
        from dolfinx import fem

        cd = self._colour_data[c]
        Vv = cd["Vv"]
        n_blocks = Vv.dofmap.index_map.size_local + Vv.dofmap.index_map.num_ghosts
        bs = Vv.dofmap.index_map_bs
        free_c = np.unique(np.concatenate(cd["free"])) if cd["free"] else np.zeros(0, np.int32)
        constrained_c = np.setdiff1d(np.arange(n_blocks * bs, dtype=np.int32), free_c).astype(
            np.int32
        )
        parent_arr = cd["parent"]
        g = fem.Function(Vv)
        # (parent, collapsed) dof pair for a subspace: the stubs type only the single-array form
        bc = fem.dirichletbc(g, cast(Any, [parent_arr[constrained_c], constrained_c]), cd["sub"])
        self._dirichlet.append(_Dirichlet(cd["field"], None, 0.0, bc, g))
        self._enrichment_constrained.append(parent_arr[constrained_c])

    def _setup_junction(self, jn: dict[str, Any]) -> None:
        """Hold the junction dofs at zero off the intersection line."""
        from dolfinx import fem

        sub = self.W.sub(self.index[jn["field"]])
        Vj, parent = sub.collapse()
        edim = self.msh.topology.dim - 2
        line = fem.locate_dofs_topological((sub, Vj), edim, jn["edges"])
        free_c = np.asarray(line[1])
        bs = Vj.dofmap.index_map_bs
        n_blocks = Vj.dofmap.index_map.size_local + Vj.dofmap.index_map.num_ghosts
        constrained_c = np.setdiff1d(np.arange(n_blocks * bs, dtype=np.int32), free_c).astype(
            np.int32
        )
        parent_arr = np.asarray(parent, dtype=np.int32).reshape(-1)
        g = fem.Function(Vj)
        # (parent, collapsed) dof pair for a subspace: the stubs type only the single-array form
        bc = fem.dirichletbc(g, cast(Any, [parent_arr[constrained_c], constrained_c]), sub)
        self._dirichlet.append(_Dirichlet(jn["field"], None, 0.0, bc, g))
        self._enrichment_constrained.append(parent_arr[constrained_c])
        jn["n_free_dofs"] = len(free_c)

    def _interface_pressure(self, iface: Interface, restricted: bool) -> Any:
        """Fluid pressure acting in Γ: prescribed, or the trace of the matrix pressure."""
        if iface.fluid_pressure is not None:
            if "const" not in iface.data:
                iface.data["const"] = self._scalar_value(iface.fluid_pressure)
            return iface.data["const"]
        if "H" in self.fields:
            return self.p_("+") if restricted else self.p_
        return self._p_inactive

    def _interface_law(self, iface: Interface, restricted: bool) -> Any:
        from geosimux.fractures.interface import traction_ufl

        st = iface.data["states"]
        r = (lambda f: f("+")) if restricted else (lambda f: f)
        return traction_ufl(
            iface.law,
            r(iface.data["jump"]),
            r(iface.data["normal"]),
            r(st["sp"]),
            r(st["gd"]),
            r(st["kappa"]),
            r(st["t0"]),
            self._interface_pressure(iface, restricted),
            self.dt,
        )

    def _dS(self) -> Any:
        """Interior-facet measure on all interfaces with nodal (GLL) quadrature."""
        import ufl

        from geosimux.fractures.geometry import interface_measure_tags

        tags = interface_measure_tags(self.msh, [i.geometry for i in self.interfaces])
        self._interface_tags = tags
        deg = 2 * self.settings.u_degree - 1
        return ufl.Measure(
            "dS",
            domain=self.msh,
            subdomain_data=tags,
            metadata={"quadrature_rule": "GLL", "quadrature_degree": deg},
        )

    def _interface_hydraulic_terms(
        self, iface: Interface, restricted: bool = True
    ) -> dict[str, Any]:
        """Apertures, transmissivity and tangential flux on Γ as UFL."""
        import ufl

        from geosimux.fractures.interface import apertures_ufl

        hyd = iface.hydraulics
        assert hyd is not None
        r = (lambda f: f("+")) if restricted else (lambda f: f)
        N = r(iface.data["normal"])
        gN = ufl.dot(r(iface.data["jump"]), N)
        gN_n = ufl.dot(r(iface.data["jump_n"]), N)
        am, ah = apertures_ufl(hyd, gN)
        am_n, _ = apertures_ufl(hyd, gN_n)
        P = ufl.Identity(len(N)) - ufl.outer(N, N)
        mu = r(self.coeff.viscosity(self.T_))
        rho = r(self.coeff["rho_f0"])
        grad_p = ufl.dot(P, r(ufl.grad(self.p_)) - rho * self._gravity())
        q_gamma = -(ah**3 / 12.0) / mu * grad_p
        return {"am": am, "ah": ah, "am_n": am_n, "P": P, "q": q_gamma, "N": N, "gN": gN}

    # ------------------------------------------------------------------ helpers
    def _fill_quadrature(self, func: Any, expr: Any) -> None:
        cells = np.arange(
            self.msh.topology.index_map(self.msh.topology.dim).size_local, dtype=np.int32
        )
        blocks = np.asarray(func.function_space.dofmap.list)[cells]
        values = np.asarray(expr.eval(self.msh, cells)).reshape(-1)
        func.x.array[blocks.reshape(-1)] = values
        func.x.scatter_forward()

    def subspace(self, name: str, component: int | None = None) -> Any:
        """Subspace of a field: "M", "H", "T" or an interface field ("J1", "J1_2", ...)."""
        space = self.W if len(self.fields) == 1 else self.W.sub(self.index[name])
        return space if component is None else space.sub(component)

    def field_values(
        self, name: FieldName, which: Literal["current", "committed"] = "current"
    ) -> np.ndarray:
        func = self.w if which == "current" else self.w_n
        return np.asarray(func.x.array[self._dof_index[name]])

    def collapsed(self, name: FieldName, which: Literal["current", "committed"] = "current") -> Any:
        """A collapsed copy of one field (for output and post-processing)."""
        func = self.w if which == "current" else self.w_n
        if len(self.fields) == 1:
            return func
        return func.sub(self.index[name]).collapse()

    # ------------------------------------------------------------------ set-up API
    def boundary(self, name: str, facets: np.ndarray) -> str:
        """Register a named set of boundary facets (local indices)."""
        if self._problem is not None:
            raise RuntimeError("boundaries must be registered before the first solve")
        self._boundaries[name] = np.unique(np.asarray(facets, dtype=np.int32))
        return name

    def add_dirichlet(
        self,
        name: FieldName,
        boundary: str | np.ndarray,
        value: ValueLike,
        component: int | None = None,
    ) -> None:
        """Dirichlet condition; ``value`` is a number, a :class:`Waveform` or ``f(x, t)``."""
        from dolfinx import fem

        if self._problem is not None:
            raise RuntimeError("conditions must be added before the first solve")
        facets = (
            self._boundaries[boundary]
            if isinstance(boundary, str)
            else np.asarray(boundary, dtype=np.int32)
        )
        sub = self.subspace(name, component)
        fdim = self.msh.topology.dim - 1
        if sub is self.W:
            g = fem.Function(self.W)
            bc = fem.dirichletbc(g, fem.locate_dofs_topological(self.W, fdim, facets))
        else:
            collapsed, _ = sub.collapse()
            dofs = fem.locate_dofs_topological((sub, collapsed), fdim, facets)
            g = fem.Function(collapsed)
            bc = fem.dirichletbc(g, dofs, sub)
        self._dirichlet.append(_Dirichlet(name, component, value, bc, g))
        if name == "M":
            # a prescribed displacement acts on both sides of every interface: jump = 0
            for jf in self.enriched_fields:
                jsub = self.subspace(jf, component)
                jc, _ = jsub.collapse()
                jdofs = fem.locate_dofs_topological((jsub, jc), fdim, facets)
                jg = fem.Function(jc)
                self._dirichlet.append(
                    _Dirichlet(jf, component, 0.0, fem.dirichletbc(jg, jdofs, jsub), jg)
                )

    def add_point_dirichlet(
        self,
        name: FieldName,
        where: Callable[[np.ndarray], np.ndarray],
        value: ValueLike,
        component: int | None = None,
    ) -> None:
        """Dirichlet condition on the dofs at points selected by ``where(x)`` (e.g. a pin)."""
        from dolfinx import fem

        if self._problem is not None:
            raise RuntimeError("conditions must be added before the first solve")
        sub = self.subspace(name, component)
        collapsed, _ = sub.collapse()
        dofs = fem.locate_dofs_geometrical((sub, collapsed), where)
        g = fem.Function(collapsed)
        self._dirichlet.append(_Dirichlet(name, component, value, fem.dirichletbc(g, dofs, sub), g))

    def add_traction(self, boundary: str, value: Sequence[ValueLike] | Any) -> None:
        """Total traction t̄: a vector of numbers/Waveforms, or a UFL vector of x and ``time``."""
        self._natural.append(_Boundary("traction", boundary, self._vector_value(value)))

    def add_normal_load(self, boundary: str, value: ValueLike) -> None:
        """Compressive normal load σ_L(t) > 0: t̄ = −σ_L n (spec 01 I.1)."""
        self._natural.append(_Boundary("normal_load", boundary, self._scalar_value(value)))

    def add_fluid_flux(self, boundary: str, value: ValueLike | Any) -> None:
        """Prescribed outward Darcy flux q̄ [m/s] (> 0 out)."""
        self._natural.append(_Boundary("fluid_flux", boundary, self._scalar_value(value)))

    def add_leaky(self, boundary: str, coefficient: float, pressure: ValueLike) -> None:
        """Leaky wall v_D·n = c_L (p − p_w(t)) [c_L in m/(Pa·s)]."""
        self._natural.append(
            _Boundary("leaky", boundary, self._scalar_value(pressure), {"c": coefficient})
        )

    def add_heat_flux(self, boundary: str, value: ValueLike | Any) -> None:
        """Prescribed outward heat flux q̄_T [W/m²]."""
        self._natural.append(_Boundary("heat_flux", boundary, self._scalar_value(value)))

    def add_convective(self, boundary: str, h_T: float, ambient: ValueLike) -> None:
        """Robin exchange −λ∇T·n = h_T (T − T_∞(t))."""
        self._natural.append(
            _Boundary("convective", boundary, self._scalar_value(ambient), {"h": h_T})
        )

    def add_pressure_wall(
        self,
        boundary: str,
        pressure: ValueLike,
        wall: Literal["permeable", "impermeable"] = "permeable",
        temperature: ValueLike | None = None,
        h_T: float | None = None,
    ) -> None:
        """Fluid-pressure wall (spec 01 I.1): traction −p_w n and, if permeable, p = p_w."""
        self.add_normal_load(boundary, pressure)
        if wall == "permeable" and "H" in self.fields:
            self.add_dirichlet("H", boundary, pressure)
        if temperature is not None:
            if h_T is None:
                self.add_dirichlet("T", boundary, temperature)
            else:
                self.add_convective(boundary, h_T, temperature)

    def add_source(self, name: FieldName, expr: Any) -> None:
        """Volumetric source: body force [N/m³] for M, q_f [1/s] for H, Q_T [W/m³] for T.

        ``expr`` may depend on ``ufl.SpatialCoordinate`` and :attr:`time` (t_{n+1}).
        """
        self._sources[name].append(expr)

    def _scalar_value(self, value: Any) -> Any:
        from dolfinx import default_real_type, fem

        wave = _wave(value)
        if wave is None:
            return value  # UFL expression
        c = fem.Constant(self.msh, default_real_type(wave.value(0.0)))
        self._wave_constants.append((c, [wave]))
        return c

    def _vector_value(self, value: Any) -> Any:
        from dolfinx import default_real_type, fem

        if isinstance(value, list | tuple):
            maybe = [_wave(v) for v in value]
            waves = [wv for wv in maybe if wv is not None]
            if len(waves) != len(maybe):
                raise TypeError("vector values must be numbers or Waveforms")
            c = fem.Constant(
                self.msh, np.array([wv.value(0.0) for wv in waves], dtype=default_real_type)
            )
            self._wave_constants.append((c, waves))
            return c
        return value

    def breakpoints(self, t_start: float = 0.0, t_end: float = math.inf) -> tuple[float, ...]:
        """Corners of every waveform in (t_start, t_end): mandatory step ends (spec 01 §G.6)."""
        waves: list[Waveform] = []
        for _, ws in self._wave_constants:
            waves.extend(ws)
        for d in self._dirichlet:
            if isinstance(d.value, Waveform):
                waves.append(d.value)
        return tuple(merge_breakpoints(waves, t_start, t_end)) if waves else ()

    # ------------------------------------------------------------------ initial state
    def set_initial_state(
        self,
        stress: Callable[[np.ndarray], np.ndarray] | np.ndarray | None = None,
        pressure: float | Callable[[np.ndarray], np.ndarray] = 0.0,
        temperature: float | Callable[[np.ndarray], np.ndarray] | None = None,
        stress_free_reference: bool = False,
    ) -> None:
        """Initial total stress σ₀(x), pore pressure p₀(x), temperature T_init(x).

        ``stress`` is a (3, 3) array or ``f(x) -> (n, 3, 3)`` with x of shape (n, 3); the scalar
        callables take x of shape (3, n) (DOLFINx convention). Sets w, w_n and ε₀ such that the
        initial total stress is σ₀ and thermal stress arises only from T − T_init.

        ``stress_free_reference=True`` instead sets ε₀ = 0: σ' = 𝔺:(ε(u) − ε^th(T − T_ref)),
        i.e. the effective stress is zero at u = 0, T = T_ref (manufactured solutions).
        """
        from geosimux.core.tensors import I2, contract42

        t_init = temperature
        if "T" not in self.fields:
            # isothermal problem: the problem temperature is the inactive one (settings, or T₀ of
            # the first region). The initial state starts at it unless told otherwise; it is never
            # silently replaced (the old default, T₀, overwrote an inactive temperature ≠ T₀ and
            # applied a thermal load; found with B-28 and Example 5)
            t_problem = float(np.asarray(self._T_inactive.value))
            if t_init is None:
                t_init = t_problem
            elif (
                not callable(t_init)
                and self.settings.inactive_temperature is not None
                and not math.isclose(float(t_init), t_problem, rel_tol=0.0, abs_tol=1e-9)
            ):
                raise ValueError(
                    f"initial temperature {float(t_init)} K differs from the inactive problem "
                    f"temperature {t_problem} K: that is a thermal load, not an initial state"
                )
        elif t_init is None:
            t_init = float(self.regions[0].properties.t_ref)
        if "H" in self.fields:
            self._interpolate_field("H", pressure)
        else:
            if not isinstance(self.settings.inactive_pressure, Waveform):
                self._p_inactive.value = float(pressure) if not callable(pressure) else 0.0
        if "T" in self.fields:
            self._interpolate_field("T", t_init)
        elif not callable(t_init):
            self._T_inactive.value = float(t_init)

        def eps0_of(region: Region, x3: np.ndarray) -> np.ndarray:
            from geosimux.core.tensors import to_mandel

            n = x3.shape[0]
            pr = region.properties
            if stress is None:
                sig = np.zeros((n, 3, 3))
            elif callable(stress):
                sig = np.asarray(stress(x3), dtype=float).reshape(n, 3, 3)
            else:
                sig = np.broadcast_to(np.asarray(stress, dtype=float), (n, 3, 3)).copy()
            p0 = (
                _evaluate_scalar(pressure, x3)
                if "H" in self.fields or callable(pressure)
                else np.full(n, float(pressure))
            )
            temp0 = _evaluate_scalar(t_init, x3)
            eff = sig + (pr.alpha * p0)[:, None, None] * I2
            a_th = (
                pr.beta_s / 3.0 * I2
                if pr.thermal_strain_tensor is None
                else np.asarray(pr.thermal_strain_tensor)
            )
            eps = contract42(pr.compliance(), eff) + (temp0 - pr.t_ref)[:, None, None] * a_th
            return to_mandel(eps, 3 if self.kin.dim == 3 else 2)

        for iface in self.interfaces:
            self._initial_interface_traction(iface, stress, pressure, stress_free_reference)
        if stress_free_reference:
            self.bridge.set_initial_strain(
                lambda region, x3: np.zeros((x3.shape[0], self.kin.n_mandel))
            )
        else:
            self.bridge.set_initial_strain(eps0_of)
        self.w_n.x.array[:] = self.w.x.array
        self.w_n.x.scatter_forward()

    def _initial_interface_traction(
        self, iface: Interface, stress: Any, pressure: Any, stress_free: bool
    ) -> None:
        """t′₀ = (σ₀ + α_f p₀ I)·N at the free nodes of Γ."""
        Vdv = iface.data["Vdv"]
        t0 = iface.data["states"]["t0"]
        gdim = self.msh.geometry.dim
        # only this interface's nodes: the field is shared by the interfaces of a colour
        nodes = np.flatnonzero(iface.data["mask_s"])
        x3 = Vdv.tabulate_dof_coordinates()[nodes]
        n = x3.shape[0]
        t0_nodes = t0.x.array.reshape(-1, gdim)
        if stress_free or stress is None:
            t0_nodes[nodes] = 0.0
            t0.x.scatter_forward()
            return
        sig = (
            np.asarray(stress(x3), dtype=float).reshape(n, 3, 3)
            if callable(stress)
            else np.broadcast_to(np.asarray(stress, dtype=float), (n, 3, 3)).copy()
        )
        if iface.fluid_pressure is not None:
            wave = _wave(iface.fluid_pressure)
            p0 = np.full(n, wave.value(0.0) if wave is not None else 0.0)
        else:
            p0 = (
                _evaluate_scalar(pressure, x3)
                if callable(pressure)
                else np.full(n, float(pressure))
            )
        N = np.asarray(iface.geometry.spec.normal(x3.T), dtype=float)[:gdim].T
        eff = sig[:, :gdim, :gdim] + (iface.law.biot * p0)[:, None, None] * np.eye(gdim)
        t0_nodes[nodes] = np.einsum("nij,nj->ni", eff, N)
        t0.x.scatter_forward()

    def _interpolate_field(self, name: FieldName, value: Any) -> None:
        from dolfinx import fem

        sub = self.subspace(name)
        if sub is self.W:
            target = self.w
            if callable(value):
                target.interpolate(value)
            else:
                target.x.array[:] = float(value)
        else:
            collapsed, dofs = sub.collapse()
            f = fem.Function(collapsed)
            if callable(value):
                f.interpolate(value)
            else:
                f.x.array[:] = float(value)
            self.w.x.array[np.asarray(dofs)] = f.x.array
        self.w.x.scatter_forward()

    # ------------------------------------------------------------------ forms
    def porosity(self, lagged: bool = False) -> Any:
        """φ_{n+1} (spec 01 B.2) as a UFL expression; ``lagged`` returns φ_n."""
        if lagged:
            return self.phi_n
        c = self.coeff
        dvin = self.bridge.linearised_dvin(self.u_, self.p_, self.T_)
        dv = self.kin.divergence(self.u_ - self.un_)
        phi = self.phi_n + c["alpha"] * (dv - dvin) + c["alpha_in"] * dvin
        if "H" in self.fields:
            phi = phi + c["porosity_pressure_coefficient"] * (self.p_ - self.pn_)
        if "T" in self.fields:
            phi = phi - c["porosity_temperature_coefficient"] * (self.T_ - self.Tn_)
        return phi

    def darcy_velocity(self) -> Any:
        """v_D = −(k(φ)/μ_f(T))(∇p − ρ_f0 g) (UFL)."""
        import ufl

        if "H" not in self.fields:
            return ufl.as_vector([0.0] * self.kin.dim)
        phi = self.porosity(lagged=self.settings.lag_permeability)
        visc = self.settings.fluid_viscosity
        mu = None if visc is None else visc.viscosity(self.p_, self.T_)
        mob = self.coeff.mobility_tensor(phi, self.T_, mu)
        if getattr(self.bridge, "has_permeability_factor", False):
            # damage: k × exp(b_k D) of the committed state
            mob = self.bridge.q["kfac"] * mob
        return -ufl.dot(mob, ufl.grad(self.p_) - self.coeff["rho_f0"] * self._gravity())

    def _gravity(self) -> Any:
        import ufl

        g = self.settings.gravity
        if g is None:
            return ufl.as_vector([0.0] * self.kin.dim)
        return ufl.as_vector([float(v) for v in g])

    def _ds(self) -> Any:
        """Facet measure with one tag per distinct combination of named boundaries."""
        import ufl
        from dolfinx import mesh as dmesh

        fdim = self.msh.topology.dim - 1
        owners: dict[int, list[str]] = {}
        for name, facets in self._boundaries.items():
            for f in facets.tolist():
                owners.setdefault(f, []).append(name)
        local_keys = {tuple(sorted(names)) for names in owners.values()}
        all_keys = sorted(set().union(*self.msh.comm.allgather(local_keys)))
        combos = {key: i + 1 for i, key in enumerate(all_keys)}
        indices, values = [], []
        for f, names in sorted(owners.items()):
            indices.append(f)
            values.append(combos[tuple(sorted(names))])
        self._boundary_tags = {
            name: tuple(tag for key, tag in combos.items() if name in key)
            for name in self._boundaries
        }
        tags = dmesh.meshtags(
            self.msh, fdim, np.asarray(indices, dtype=np.int32), np.asarray(values, dtype=np.int32)
        )
        self._facet_tags = tags
        return ufl.Measure(
            "ds",
            domain=self.msh,
            subdomain_data=tags,
            metadata={"quadrature_degree": max(self.qdeg, 4)},
        )

    def ds(self, name: str) -> Any:
        tags = self._boundary_tags.get(name, ())
        if not tags:
            raise KeyError(f"boundary {name!r} has no facets on this rank's mesh")
        return self._ds_measure(tags)

    def _residual_forms(self) -> dict[FieldName, Any]:
        import ufl

        kin, c, s = self.kin, self.coeff, self.settings
        wgt = kin.weight
        dx, dxs = self.dx, self.dx_src
        u, v = self.u_, self.v_
        p, temp = self.p_, self.T_
        self._ds_measure = self._ds()
        n = ufl.FacetNormal(self.msh)
        sig = self.bridge.linearised_stress(u, p, temp)
        alpha = c["alpha"]
        total = sig - alpha * p * kin.identity_mandel()
        forms: dict[FieldName, Any] = {}
        R_u = ufl.dot(total, kin.strain_mandel(v)) * wgt * dx
        if s.gravity is not None:
            R_u -= ufl.dot(c["rho_bulk"] * self._gravity(), v) * wgt * dx
        for src in self._sources["M"]:
            R_u -= ufl.dot(src, v) * wgt * dxs
        for b in self._natural:
            if b.kind == "traction":
                R_u -= ufl.dot(b.value, v) * wgt * self.ds(b.boundary)
            elif b.kind == "normal_load":
                R_u += b.value * ufl.dot(n, v) * wgt * self.ds(b.boundary)
        if self.interfaces:
            dS = self._dS()
            self._dS_measure = dS
            for k, iface in enumerate(self.interfaces):
                law = self._interface_law(iface, restricted=True)
                iface.data["law_restricted"] = law
                R_u += ufl.dot(law.t_total, iface.data["vjump"]("+")) * dS(k + 1)
        forms["M"] = R_u
        # fluid-mass and energy balances: the flow model
        self.flow.residuals(self, forms)
        if self.nonlocal_trial:
            from dolfinx import default_real_type, fem

        for ch, (g, _gn, w) in self.nonlocal_trial.items():
            # s̄ − ℓ²∇²s̄ = s with natural boundaries
            ell2 = fem.Constant(self.msh, default_real_type(self.nonlocal_lengths[ch] ** 2))
            src = self.bridge.linearised_source(ch, u, p, temp)
            r_g = ((g - src) * w + ell2 * ufl.inner(ufl.grad(g), ufl.grad(w))) * wgt * dx
            forms[NONLOCAL_FIELDS[ch]] = r_g  # type: ignore[index]
        return forms

    def _build(self) -> None:
        import gc

        import ufl
        from dolfinx import fem
        from dolfinx.fem.petsc import NonlinearProblem

        from geosimux.solvers.petsc_options import default_lu_package

        # Free unreachable PETSc objects (e.g. a previous problem's solver, kept alive by its
        # callback cycle) here, at the same program point on every rank. Left to the cyclic
        # garbage collector, one rank destroyed them (a collective operation) in the middle of
        # a collective form compilation and F-12 deadlocked on two ranks ((ix)).
        gc.collect()

        self._forms_by_field = self._residual_forms()
        parts = list(self._forms_by_field.values())
        residual = sum(parts[1:], parts[0])
        if self.interfaces and self.settings.split_cell_integrals:
            residual = self._split_by_support(residual)
        self.residual_ufl = residual
        jacobian = ufl.derivative(residual, self.w, ufl.TrialFunction(self.W))
        opts: dict[str, Any] = {
            "snes_type": "newtonls",
            "snes_linesearch_type": self.settings.line_search,
            "snes_max_it": self.settings.max_newton,
            "snes_rtol": 0.0,
            "snes_atol": 0.0,
            "snes_stol": 0.0,
        }
        precond = None
        if self.settings.linear_solver == "lu":
            opts |= {
                "ksp_type": "preonly",
                "pc_type": "lu",
                "pc_factor_mat_solver_type": default_lu_package(),
            }
        else:
            from geosimux.solvers.linear import fieldsplit_options, preconditioner_form

            opts |= fieldsplit_options(self.fields)
            precond = preconditioner_form(self, jacobian)
        self._problem = NonlinearProblem(
            residual,
            self.w,
            bcs=[d.bc for d in self._dirichlet],
            J=jacobian,
            P=precond,
            petsc_options_prefix=self.settings.petsc_prefix,
            petsc_options=opts,
        )
        if self.settings.linear_solver == "fieldsplit":
            from geosimux.solvers.linear import attach_fieldsplit

            attach_fieldsplit(self)
        snes = self._problem.solver
        self._reduced: Any = None
        if (
            self.settings.linear_solver == "lu"
            and self.settings.reduced_factorisation
            and self._enrichment_constrained
        ):
            self._attach_reduced_solver(snes, default_lu_package())
        snes.setFunction(self._residual_callback, self._problem.b)
        snes.setJacobian(self._jacobian_callback, self._problem.A, self._problem.P_mat)
        snes.setConvergenceTest(self._convergence_test)
        self._compute_scales()
        if self.settings.linear_solver == "fieldsplit":
            # absolute Krylov floor well below the Newton floors: a purely relative tolerance
            # cannot be met once the Newton residual is at round-off (F-18)
            ksp = snes.getKSP()
            floor = min(self._floor(f) for f in self.block_scale)
            ksp.setTolerances(atol=1e-3 * floor)
        self._residual_form = self._problem.F
        self._jacobian_form = self._problem.J
        self._phi_expr = fem.Expression(self.porosity(), self.bridge.points)
        self._x_at_update: Any = None

    def _attach_reduced_solver(self, snes: Any, lu_package: str) -> None:
        """Factorise only the active dofs: all minus the jump dofs held at zero."""
        from petsc4py import PETSc

        from geosimux.solvers.linear import ReducedDirectSolver

        imap = self.W.dofmap.index_map
        bs = self.W.dofmap.index_map_bs
        n_owned = imap.size_local * bs
        inactive = np.zeros(n_owned, dtype=bool)
        for idx in self._enrichment_constrained:
            idx = np.asarray(idx)
            inactive[idx[idx < n_owned]] = True
        start = imap.local_range[0] * bs
        active = (start + np.flatnonzero(~inactive)).astype(PETSc.IntType)
        is_active = PETSc.IS().createGeneral(active, comm=self.msh.comm)
        self._reduced = ReducedDirectSolver(is_active, lu_package, self.settings.petsc_prefix)
        pc = snes.getKSP().getPC()
        pc.setType("python")
        pc.setPythonContext(self._reduced)
        self.n_active_dofs = int(is_active.getSize())

    def _split_by_support(self, form: Any) -> Any:
        """Split every cell integral into the union of fault supports (tag 1, unchanged) and the
        rest (tag 0, all Heaviside-type coefficients replaced by 0)."""
        import ufl
        from dolfinx import mesh as dmesh

        tdim = self.msh.topology.dim
        imap = self.msh.topology.index_map(tdim)
        n_cells = imap.size_local + imap.num_ghosts
        support = np.zeros(n_cells, dtype=np.int32)
        for cells in self.supports:
            support[cells] = 1
        tags = dmesh.meshtags(self.msh, tdim, np.arange(n_cells, dtype=np.int32), support)
        self._support_tags = tags
        zero = ufl.as_ufl(0.0)
        mapping: dict[Any, Any] = {h: zero for h in self.colour_heaviside}
        for i in self.interfaces:
            mapping[i.geometry.heaviside] = zero
        for ab in self.abutments:
            mapping[ab["D"]] = zero
        integrals = []
        for itg in form.integrals():
            if itg.integral_type() != "cell" or itg.subdomain_id() != "everywhere":
                integrals.append(itg)
                continue
            integrals.append(itg.reconstruct(subdomain_id=1, subdomain_data=tags))
            off = ufl.replace(itg.integrand(), mapping)
            if not isinstance(off, ufl.constantvalue.Zero):
                integrals.append(
                    itg.reconstruct(integrand=off, subdomain_id=0, subdomain_data=tags)
                )
        return ufl.Form(integrals)

    def _compute_scales(self) -> None:
        """Characteristic residual norms per block (1 MPa stress, 1 MPa storage, 1 K energy)."""
        import ufl
        from dolfinx import fem

        c, wgt = self.coeff, self.kin.weight
        test = ufl.TestFunction(self.W)
        parts = ufl.split(test) if len(self.fields) > 1 else (test,)
        tests = dict(zip(self.fields, parts, strict=True))
        form = 1e6 * self.kin.divergence(tests["M"]) * wgt * self.dx
        for jf in self.enriched_fields:
            form += 0.0 * self.kin.divergence(tests[jf]) * wgt * self.dx
        if "H" in self.fields:
            form += (c["storage"] * 1e6 + c["alpha"] * 1e-4) * tests["H"] * wgt * self.dx
        if "T" in self.fields:
            form += c.heat_capacity(c["phi0"]) * tests["T"] * wgt * self.dx
        for ch in self.nonlocal_lengths:  # a strain of 1e-3
            form += 1e-3 * tests[NONLOCAL_FIELDS[ch]] * wgt * self.dx
        vec = fem.assemble_vector(fem.form(form))
        vec.scatter_reverse(_insert_add())
        self.block_scale = {}
        for name, idx in self._dof_index.items():
            local = float(np.dot(vec.array[idx], vec.array[idx]))
            self.block_scale[name] = math.sqrt(self.msh.comm.allreduce(local))
        # global dof count: a rank-local count made the stopping test rank-dependent (B-37)
        n_u = self.msh.comm.allreduce(len(self._dof_index["M"]))
        self.solution_floor = {
            "M": 1e-12 * max(1.0, math.sqrt(n_u)),
            "H": 1.0,
            "T": 1e-6,
        }
        for ch in self.nonlocal_lengths:
            fg = NONLOCAL_FIELDS[ch]
            n_g = self.msh.comm.allreduce(len(self._dof_index[fg]))
            self.solution_floor[fg] = 1e-14 * max(1.0, math.sqrt(n_g))
        for jf in self.enriched_fields:
            # jump blocks carry forces in N like the displacement block
            self.block_scale[jf] = self.block_scale["M"]
            self.solution_floor[jf] = self.solution_floor["M"]

    def _floor(self, f: str) -> float:
        return max(self._tol(f).atol, self.settings.residual_floor * self.block_scale[f])

    # ------------------------------------------------------------------ SNES callbacks
    def _constitutive_update(self, x: Any) -> None:
        from dolfinx.fem.petsc import assign
        from petsc4py import PETSc

        x.ghostUpdate(addv=PETSc.InsertMode.INSERT, mode=PETSc.ScatterMode.FORWARD)
        assign(x, cast(Any, self.w))  # Vec → Function; the stub types only the reverse
        start = time.perf_counter()
        self.bridge.update(float(self.dt.value))
        self.timings["update"] += time.perf_counter() - start
        if self._x_at_update is None:
            self._x_at_update = x.copy()
        else:
            x.copy(self._x_at_update)

    def _collective_update(self, x: Any) -> str | None:
        """Constitutive update at ``x``; ``None`` on success, else a message — on **every** rank.

        A failure on one rank (e.g. T ≤ 0 after an overshooting Newton step, a non-finite
        iterate) must be known to all ranks before any collective assembly, otherwise the ranks
        take different branches and deadlock (found in B-37).
        """
        from mpi4py import MPI

        msg = ""
        try:
            self._constitutive_update(x)
        except (LocalSolveFailure, ValueError, FloatingPointError) as exc:
            msg = f"rank {self.msh.comm.rank}: {exc}"
        msgs = [m for m in self.msh.comm.allgather(msg) if m]
        if msgs:
            self._x_at_update = None
            return "; ".join(msgs)
        _ = MPI
        return None

    def _residual_callback(self, snes: Any, x: Any, b: Any) -> None:
        from dolfinx.fem.petsc import assemble_residual

        self.n_residual_evals += 1
        failure = self._collective_update(x)
        if failure is not None:
            # outside the admissible domain of the local update: report a function-domain error
            # on every rank so the step is cut, not a crash or a deadlock
            self._failed = True
            self._failure_msg = f"local update failed: {failure}"
            b.set(np.nan)
            return
        start = time.perf_counter()
        assemble_residual(
            snes,
            x,
            b,
            self.w,
            self._residual_form,
            self._jacobian_form,
            [d.bc for d in self._dirichlet],
        )
        self.timings["residual"] += time.perf_counter() - start

    def _jacobian_callback(self, snes: Any, x: Any, J: Any, P: Any) -> None:
        from dolfinx.fem.petsc import assemble_jacobian

        self.n_jacobian_evals += 1
        stale = self._x_at_update is None or not _same_vector(x, self._x_at_update)
        if self.msh.comm.allreduce(stale, op=_mpi_lor()):
            failure = self._collective_update(x)
            if failure is not None:
                self._failed = True
                self._failure_msg = f"local update failed: {failure}"
                J.zeroEntries()
                J.assemble()
                return
        start = time.perf_counter()
        assemble_jacobian(
            snes,
            x,
            J,
            P,
            self.w,
            self._jacobian_form,
            self._problem.preconditioner,
            [d.bc for d in self._dirichlet],
        )
        self.timings["jacobian"] += time.perf_counter() - start

    def _block_norms(self, vec: Any) -> dict[str, float]:
        arr = vec.getArray(readonly=True)
        out = {}
        for name, idx in self._dof_index.items():
            local = float(np.dot(arr[idx], arr[idx]))
            out[name] = math.sqrt(self.msh.comm.allreduce(local))
        return out

    def _convergence_test(self, snes: Any, it: int, norms: Any) -> int:
        # every rank must take the same decision; rank 0's is broadcast as a safeguard
        return int(self.msh.comm.bcast(self._local_convergence_test(snes, it), root=0))

    def _local_convergence_test(self, snes: Any, it: int) -> int:
        from petsc4py import PETSc

        reason = PETSc.SNES.ConvergedReason
        if self._failed:
            return int(reason.DIVERGED_FUNCTION_DOMAIN)
        res = self._block_norms(snes.getFunction()[0])
        if any(not math.isfinite(v) for v in res.values()):
            return int(reason.DIVERGED_FUNCTION_NANORINF)
        tol = {f: self._tol(f) for f in self.fields}
        if it == 0:
            self._r0 = res
            self._newton_log = [dict(res)]
            ok = all(res[f] <= self._floor(f) for f in self.fields)
            return int(reason.CONVERGED_FNORM_ABS) if ok else int(reason.ITERATING)
        upd = self._block_norms(snes.getSolutionUpdate())
        sol = self._block_norms(snes.getSolution())
        self._newton_log.append(dict(res))
        block_norms: dict[str, BlockNorms] = {
            f: BlockNorms(
                residual=res[f],
                residual_initial=max(self._r0[f], self.block_ref[f]),
                update=upd[f],
                solution=max(sol[f], self.solution_floor[f] / max(tol[f].stol, 1e-300)),
            )
            for f in self.fields
        }
        effective: dict[str, BlockTolerance] = {
            f: BlockTolerance(
                rtol=tol[f].rtol,
                atol=self._floor(f),
                stol=tol[f].stol,
            )
            for f in self.fields
        }
        ok, _ = all_blocks_converged(block_norms, effective)
        if ok:
            return int(reason.CONVERGED_FNORM_RELATIVE)
        # Stagnation at machine precision: with very large Δt the residual round-off level
        # (∝ Δt) exceeds the Δt-independent floor; Newton updates are then pure round-off.
        if it >= 2 and all(
            upd[f] <= 64.0 * np.finfo(float).eps * max(sol[f], self.solution_floor[f])
            for f in self.fields
        ):
            self.stagnation_exits += 1
            return int(reason.CONVERGED_SNORM_RELATIVE)
        if it >= self.settings.max_newton:
            return int(reason.DIVERGED_MAX_IT)
        return int(reason.ITERATING)

    # ------------------------------------------------------------------ step driver
    def _apply_time(self, t: float) -> None:
        self.time.value = t
        for const, waves in self._wave_constants:
            vals = [wv.value(t) for wv in waves]
            const.value = (
                vals[0] if len(vals) == 1 and np.ndim(const.value) == 0 else np.asarray(vals)
            )
        for d in self._dirichlet:
            if isinstance(d.value, Waveform):
                d.function.x.array[:] = d.value.value(t)
            elif isinstance(d.value, int | float):
                d.function.x.array[:] = float(d.value)
            else:
                d.function.interpolate(lambda x, f=d.value: f(x, t))
            d.function.x.scatter_forward()

    def try_step(self, t_n: float, t_np1: float) -> StepOutcome:
        from mpi4py import MPI

        if self._closed:
            raise RuntimeError("this problem was closed (close()); create a new one")
        if self._problem is None:
            self._build()
        self.dt.value = t_np1 - t_n
        self._apply_time(t_np1)
        if not self.warm_start:
            self.w.x.array[:] = self.w_n.x.array
            self.w.x.scatter_forward()
        self._failed = False
        self._failure_msg = ""
        self._x_at_update = None
        start = time.perf_counter()
        try:
            self._problem.solve()
        except LocalSolveFailure as exc:
            self._failed = True
            self._failure_msg = str(exc)
        self.timings["solve"] += time.perf_counter() - start
        snes = self._problem.solver
        reason = int(snes.getConvergedReason())
        its = int(snes.getIterationNumber())
        self.w.x.scatter_forward()
        if self._failed or reason <= 0:
            return StepOutcome(
                False, None, self._failure_msg or f"SNES reason {reason} after {its} its"
            )
        # make sure the stored quadrature data correspond to the final iterate
        x = self._problem.x
        stale = self._x_at_update is None or not _same_vector(x, self._x_at_update)
        if self.msh.comm.allreduce(stale, op=_mpi_lor()):
            failure = self._collective_update(x)
            if failure is not None:
                return StepOutcome(False, None, f"local solve failed: {failure}")
        phi = self._evaluate_porosity()
        lo, hi = self.settings.porosity_bounds
        comm = self.msh.comm
        phi_min = comm.allreduce(float(np.min(phi)) if phi.size else math.inf, op=MPI.MIN)
        phi_max = comm.allreduce(float(np.max(phi)) if phi.size else -math.inf, op=MPI.MAX)
        if phi_min <= lo or phi_max >= hi:
            return StepOutcome(
                False, None, f"porosity out of bounds [{phi_min:.3e}, {phi_max:.3e}]"
            )
        m = self.bridge.metrics
        metrics = StepMetrics(
            newton_iterations=its,
            max_dgamma=comm.allreduce(m.max_dgamma, op=MPI.MAX),
            max_recovery_increment=comm.allreduce(m.max_recovery_increment, op=MPI.MAX),
            admissibility_violations=comm.allreduce(m.admissibility_violations, op=MPI.SUM),
            max_dslip=comm.allreduce(self._trial_slip_increment(), op=MPI.MAX),
            max_dp=comm.allreduce(self._field_increment("H"), op=MPI.MAX),
            max_dT=comm.allreduce(self._field_increment("T"), op=MPI.MAX),
        )
        self._last = {
            "phi": phi,
            "its": its,
            "linear_its": int(snes.getLinearSolveIterations()),
            "reason": reason,
            "phi_min": phi_min,
            "phi_max": phi_max,
        }
        return StepOutcome(True, metrics)

    def _evaluate_porosity(self) -> np.ndarray:
        cells = np.arange(
            self.msh.topology.index_map(self.msh.topology.dim).size_local, dtype=np.int32
        )
        if cells.size == 0:
            return np.zeros(0)
        return np.asarray(self._phi_expr.eval(self.msh, cells)).reshape(-1)

    def commit(self, t_np1: float) -> None:
        dt = t_np1 - self.t
        balance = self.conservation_step(dt)
        self.bridge.commit()
        self._commit_interfaces()
        cells = np.arange(
            self.msh.topology.index_map(self.msh.topology.dim).size_local, dtype=np.int32
        )
        blocks = np.asarray(self.phi_n.function_space.dofmap.list)[cells].reshape(-1)
        self.phi_n.x.array[blocks] = self._last["phi"]
        self.phi_n.x.scatter_forward()
        self.w_n.x.array[:] = self.w.x.array
        self.w_n.x.scatter_forward()
        for f in self.fields:
            if self._r0.get(f, 0.0) > 0:
                self.block_ref[f] = max(self.block_ref[f], self._r0[f])
        self.t = t_np1
        self.history.append(
            {
                "t": t_np1,
                "dt": dt,
                "newton_iterations": self._last["its"],
                "linear_iterations": self._last["linear_its"],
                "residual_history": list(self._newton_log),
                "phi_min": self._last["phi_min"],
                "phi_max": self._last["phi_max"],
                "balance": balance,
            }
        )

    def _interface_state_expressions(self, iface: Interface) -> dict[str, Any]:
        """Compiled expressions of the updated interface states and mode (built once)."""
        from dolfinx import fem

        d = iface.data
        if "expr_states" not in d:
            law = self._interface_law(iface, restricted=False)
            Vdv, Vs = d["Vdv"], d["Vs"]
            d["expr_states"] = {
                "sp": fem.Expression(law.sp_new, Vdv.element.interpolation_points),
                "gd": fem.Expression(law.gd_new, Vs.element.interpolation_points),
                "kappa": fem.Expression(law.kappa_new, Vs.element.interpolation_points),
            }
            d["expr_mode"] = fem.Expression(law.mode, Vs.element.interpolation_points)
        return dict(d["expr_states"])

    def _field_increment(self, name: str) -> float:
        """Rank-local max |w − w_n| over the owned dofs of field ``name`` (0 if absent)."""
        if name not in self.fields:
            return 0.0
        cache = self.__dict__.setdefault("_owned_field_dofs", {})
        if name not in cache:
            if len(self.fields) == 1:
                idx = np.arange(self.W.dofmap.index_map.size_local * self.W.dofmap.index_map_bs)
            else:
                v_sub, dof_map = self.W.sub(self.index[name]).collapse()
                n_own = v_sub.dofmap.index_map.size_local * v_sub.dofmap.index_map_bs
                idx = np.asarray(dof_map[:n_own], dtype=np.int64)
            cache[name] = idx
        idx = cache[name]
        if idx.size == 0:
            return 0.0
        return float(np.max(np.abs(self.w.x.array[idx] - self.w_n.x.array[idx])))

    def _trial_slip_increment(self) -> float:
        """Rank-local max of κ_{n+1} − κ_n over the interface nodes of the current iterate.

        κ is the accumulated slip, so this is the largest slip increment of the
        step. Nothing is written to the committed states.
        """
        worst = 0.0
        for iface in self.interfaces:
            d = iface.data
            expr = self._interface_state_expressions(iface)["kappa"]
            tmp_s = d["colour_data"]["tmp_s"]
            tmp_s.interpolate(expr, cells0=d["support_cells"])
            ms = d["mask_s"]
            if np.size(ms):
                inc = tmp_s.x.array[ms] - d["states"]["kappa"].x.array[ms]
                if inc.size:
                    worst = max(worst, float(np.max(inc)))
        return worst

    def _commit_interfaces(self) -> None:
        """Interpolate the updated nodal interface states from the law.

        Each interface is evaluated on its support cells only and writes only its own nodes of
        the colour's shared state fields.
        """
        touched = set()
        for iface in self.interfaces:
            d = iface.data
            cd = d["colour_data"]
            self._interface_state_expressions(iface)
            cells = d["support_cells"]
            ms, mv = d["mask_s"], d["mask_state_v"]
            # the accepted step's mode, before the states move (afterwards a slipping node sits
            # on the yield surface and its label is round-off); kept for output
            tmp_s, tmp_v = cd["tmp_s"], cd["tmp_v"]
            tmp_s.interpolate(d["expr_mode"], cells0=cells)
            cd["mode_last"].x.array[ms] = tmp_s.x.array[ms]
            st = d["states"]
            new = {}
            for name, expr in d["expr_states"].items():
                f = tmp_v if name == "sp" else tmp_s
                f.interpolate(expr, cells0=cells)
                mask = mv if name == "sp" else ms
                new[name] = (mask, f.x.array[mask].copy())
            for name, (mask, values) in new.items():
                st[name].x.array[mask] = values
            touched.add(id(cd))
        for cd in self._colour_data:
            if id(cd) in touched:
                cd["mode_last"].x.scatter_forward()
                for f in cd["states"].values():
                    f.x.scatter_forward()

    def interface_fields(self, k: int) -> dict[str, Any]:
        """Nodal output fields of interface k at the current (committed) state.

        Cell-wise (DG) functions of the jump degree, zero off Γ (mode −1): ``jump`` (u⁺ − u⁻,
        incl. junction terms), ``traction`` (total t), ``sigma_n_eff`` (σ′_N, compression +),
        ``tau`` (|τ|), ``slip`` (κ), ``dilation`` (g_d), ``slip_tendency`` (|τ|/σ′_N where
        σ′_N > 0, else 0), ``mode`` (of the last accepted step: 0 open, 1 stick, 2 slip) and,
        for conductive interfaces, ``aperture_mech``, ``aperture_hyd`` and ``transmissivity``
        (a_h³/12, m³). Call after :meth:`commit`; the returned functions are refreshed in
        place by every call, so a writer can hold them.
        """
        import ufl
        from dolfinx import fem

        iface = self.interfaces[k]
        d = iface.data
        Vdv, Vs = d["Vdv"], d["Vs"]
        if "out_exprs" not in d:
            law = self._interface_law(iface, restricted=False)
            sn = law.sigma_n
            tau = ufl.sqrt(ufl.dot(law.tau, law.tau))
            exprs: dict[str, Any] = {
                "jump": (d["jump"], Vdv),
                "traction": (law.t_total, Vdv),
                "sigma_n_eff": (sn, Vs),
                "tau": (tau, Vs),
                "slip_tendency": (
                    ufl.conditional(ufl.gt(sn, 0.0), tau / ufl.max_value(sn, 1e-300), 0.0),
                    Vs,
                ),
            }
            if iface.hydraulics is not None:
                from geosimux.fractures.interface import apertures_ufl

                am, ah = apertures_ufl(iface.hydraulics, ufl.dot(d["jump"], d["normal"]))
                exprs |= {
                    "aperture_mech": (am, Vs),
                    "aperture_hyd": (ah, Vs),
                    "transmissivity": (ah**3 / 12.0, Vs),
                }
            d["out_exprs"] = {
                n: (
                    fem.Expression(e, V.element.interpolation_points),
                    fem.Function(V, name=f"{n}_{iface.name}"),
                )
                for n, (e, V) in exprs.items()
            }
            d["out_states"] = {
                "slip": fem.Function(Vs, name=f"slip_{iface.name}"),
                "dilation": fem.Function(Vs, name=f"dilation_{iface.name}"),
            }
        out: dict[str, Any] = {}
        cells = d["support_cells"]
        for name, (expr, f) in d["out_exprs"].items():
            f.interpolate(expr, cells0=cells)
            mask = d["mask_state_v"] if f.function_space is Vdv else d["mask_s"]
            f.x.array[:] = np.where(mask, f.x.array, 0.0)
            f.x.scatter_forward()
            out[name] = f
        for name, src in (("slip", "kappa"), ("dilation", "gd")):
            f = d["out_states"][name]
            f.x.array[:] = np.where(d["mask_s"], d["states"][src].x.array, 0.0)
            out[name] = f
        if "mode_out" not in d:
            d["mode_out"] = fem.Function(Vs, name=f"mode_{iface.name}")
        shared = d["colour_data"]["mode_last"].x.array
        # before the first commit the shared mode is −1 everywhere: report stick on Γ
        d["mode_out"].x.array[:] = np.where(d["mask_s"], np.where(shared >= 0.0, shared, 1.0), -1.0)
        out["mode"] = d["mode_out"]
        return out

    def fault_indicators(self, k: int, cells: np.ndarray, stress: np.ndarray) -> dict[str, float]:
        """Dilation tendency and conductive connectivity of interface k.

        ``max_dilation_tendency``: max over the fault's support cells of T_d (Ferrill et al.
        1999) from the cell-mean total stress and the fault normal at the cell midpoint.
        ``cells`` (local indices) and ``stress`` (cell-mean total stress, (n, 3, 3)) come from
        the output layer (:meth:`geosimux.io.thm_output.THMOutput.total_stress_cell_means`).
        For conductive faults, ``conductive_run_m`` and ``conductive_spans_fault`` (1/0):
        :func:`geosimux.fractures.indicators.conductive_run` along the in-plane dip direction of
        the mean fault normal,
        with a node conductive where the transmissivity exceeds its initial value a₀³/12.
        """
        from dolfinx import mesh as dmesh
        from mpi4py import MPI

        from geosimux.fractures.indicators import conductive_run, dilation_tendency

        prob = self
        comm = prob.msh.comm
        iface = prob.interfaces[k]
        d = iface.data
        tdim = prob.msh.topology.dim
        n_owned_cells = prob.msh.topology.index_map(tdim).size_local
        support = np.asarray(d["support_cells"], dtype=np.int32)
        support = support[support < n_owned_cells]
        pos = {int(c): i for i, c in enumerate(cells)}
        sel = np.array([pos[int(c)] for c in support if int(c) in pos], dtype=np.int64)
        local = -np.inf
        if sel.size:
            mids = dmesh.compute_midpoints(prob.msh, tdim, cells[sel].astype(np.int32))
            normal = np.asarray(iface.geometry.spec.normal(mids.T), dtype=float)[:3].T
            td = dilation_tendency(stress[sel], normal)
            local = float(np.max(td))
        out = {"max_dilation_tendency": float(comm.allreduce(local, op=MPI.MAX))}
        if iface.hydraulics is None:
            return out
        fields = prob.interface_fields(k)
        trans = fields["transmissivity"]
        V = trans.function_space
        n_owned = V.dofmap.index_map.size_local
        mask = np.asarray(d["mask_s"][:n_owned], dtype=bool)
        x = V.tabulate_dof_coordinates()[:n_owned][mask]
        tv = trans.x.array[:n_owned][mask]
        # mean fault normal over the Γ nodes (planar faults: the plane normal)
        nl = np.asarray(iface.geometry.spec.normal(x.T), dtype=float)[:3].T if len(x) else None
        nsum = np.sum(nl, axis=0) if nl is not None else np.zeros(3)
        n0 = np.asarray(comm.allreduce(nsum, op=MPI.SUM), dtype=float)
        n0 = n0 / np.linalg.norm(n0)
        dip = np.array([0.0, 0.0, 1.0]) - n0[2] * n0
        if np.linalg.norm(dip) < 1e-12:  # horizontal fault: use x
            dip = np.array([1.0, 0.0, 0.0])
        dip = dip / np.linalg.norm(dip)
        t0 = iface.hydraulics.a0**3 / 12.0
        coord = np.concatenate(comm.allgather(x @ dip))
        cond = np.concatenate(comm.allgather(tv > t0 * (1.0 + 1e-6)))
        run, spans = conductive_run(coord, cond)
        out["conductive_run_m"] = run
        out["conductive_spans_fault"] = float(spans)
        return out

    def close(self) -> None:
        """Destroy this problem's PETSc objects now. **Collective**: call on every rank.

        Call it before dropping a problem in a parallel run. Otherwise each rank's garbage
        collector destroys the solver objects (a collective operation) at a different moment,
        which can deadlock ((ix)). The problem cannot be stepped after ``close``.
        Calling it twice is harmless; DOLFINx's own destructor then finds nothing to destroy.
        """
        pb = self._problem
        reduced = getattr(self, "_reduced", None)
        if reduced is not None:
            reduced.destroy()
            reduced.active.destroy()
            self._reduced = None
        if pb is not None:
            for name in ("_snes", "_A", "_b", "_x", "_P_mat"):
                obj = getattr(pb, name, None)
                if obj is not None:
                    obj.destroy()
        self._problem = None
        self._closed = True

    def rollback(self) -> None:
        self.bridge.rollback()
        self.w.x.array[:] = self.w_n.x.array
        self.w.x.scatter_forward()

    # ------------------------------------------------------------------ conservation
    def conservation_step(self, dt: float) -> dict[str, dict[str, float]]:
        """Fluid-mass and energy bookkeeping of the converged step."""
        import ufl
        from dolfinx import fem

        out: dict[str, dict[str, float]] = {}
        comm = self.msh.comm
        wgt = self.kin.weight

        def total(form: Any) -> float:
            from mpi4py import MPI

            return float(comm.allreduce(fem.assemble_scalar(fem.form(form)), op=MPI.SUM))

        vec = None
        for field_name, key in (("H", "fluid"), ("T", "energy")):
            if field_name not in self.fields:
                continue
            if vec is None:
                vec = fem.assemble_vector(self._residual_form)
                vec.scatter_reverse(_insert_add())
                arr = vec.array
                bc_dofs = set()
                for d in self._dirichlet:
                    dofs, n_owned = d.bc.dof_indices()
                    bc_dofs.update(np.asarray(dofs[:n_owned]).tolist())
            idx = self._dof_index[field_name]
            is_bc = (
                np.isin(idx, np.fromiter(bc_dofs, dtype=np.int64))
                if bc_dofs
                else np.zeros(idx.size, dtype=bool)
            )
            r_free = float(comm.allreduce(float(np.sum(arr[idx[~is_bc]]))))
            r_bc = float(comm.allreduce(float(np.sum(arr[idx[is_bc]]))))
            advection = thermoelastic = 0.0
            if field_name == "H":
                storage = total(self._fluid_storage * wgt * self.dx)
                # fracture storage on the interfaces
                for k, iface in enumerate(self.interfaces):
                    if "fluid_storage" in iface.data:
                        storage += total(iface.data["fluid_storage"] * self._dS_measure(k + 1))
                sources = sum((total(dt * s * wgt * self.dx_src) for s in self._sources["H"]), 0.0)
                neumann = 0.0
                for b in self._natural:
                    if b.kind == "fluid_flux":
                        neumann += total(dt * b.value * wgt * self.ds(b.boundary))
                    elif b.kind == "leaky":
                        neumann += total(
                            dt * b.extra["c"] * (self.p_ - b.value) * wgt * self.ds(b.boundary)
                        )
            else:
                phi = self.porosity()
                storage = total(
                    self.coeff.heat_capacity(phi) * (self.T_ - self.Tn_) * wgt * self.dx
                )
                sources = sum((total(dt * s * wgt * self.dx_src) for s in self._sources["T"]), 0.0)
                if self.settings.dissipation_heating:
                    sources += total(dt * self.bridge.q["dint"] * wgt * self.dx)
                if "H" in self.fields:
                    # non-conservative advection ρ_f c_f v·∇T: with ψ = 1 it does not vanish;
                    # it is the net advective heat import minus ρ_f c_f T ∇·v
                    adv = self.coeff["rho_f0"] * self.coeff["c_f"] * self.darcy_velocity()
                    advection = total(dt * ufl.dot(adv, ufl.grad(self.T_)) * wgt * self.dx)
                # fracture fluid heat capacity and advection on the interfaces
                for k, iface in enumerate(self.interfaces):
                    hyd = iface.hydraulics
                    if hyd is None or not hyd.include_heat or "H" not in self.fields:
                        continue
                    hy = self._interface_hydraulic_terms(iface)
                    rcf = self.coeff["rho_f0"]("+") * self.coeff["c_f"]("+")
                    gT = ufl.dot(hy["P"], ufl.grad(self.T_)("+"))
                    dSk = self._dS_measure(k + 1)
                    storage += total(rcf * hy["am"] * (self.T_("+") - self.Tn_("+")) * dSk)
                    advection += total(dt * rcf * ufl.dot(hy["q"], gT) * dSk)
                if self.settings.reversible_coupling:
                    kin, c = self.kin, self.coeff
                    dvin = self.bridge.linearised_dvin(self.u_, self.p_, self.T_)
                    dv_e = (
                        kin.divergence(self.u_ - self.un_)
                        - dvin
                        - c["beta_s"] * (self.T_ - self.Tn_)
                    )
                    rev = c["t_ref"] * c["beta_s"] * c["bulk_modulus"] * dv_e
                    if "H" in self.fields:
                        rev = rev - c["t_ref"] * c["beta_d"] * (self.p_ - self.pn_)
                    thermoelastic = total(rev * wgt * self.dx)
                neumann = 0.0
                for b in self._natural:
                    if b.kind == "heat_flux":
                        neumann += total(dt * b.value * wgt * self.ds(b.boundary))
                    elif b.kind == "convective":
                        neumann += total(
                            dt * b.extra["h"] * (self.T_ - b.value) * wgt * self.ds(b.boundary)
                        )
            dirichlet_out = -r_bc
            # independent closure from separately assembled terms; equals the free-dof residual
            # sum when the bookkeeping is complete (SUPG has ∇ψ = 0 for ψ = 1 and drops out)
            closure = storage + advection + thermoelastic + neumann + dirichlet_out - sources
            record = {
                "storage": storage,
                "neumann_out": neumann,
                "dirichlet_out": dirichlet_out,
                "source": sources,
                "advection": advection,
                "thermoelastic": thermoelastic,
                "closure": closure,
                "imbalance": r_free,
            }
            out[key] = record
            cum = self.cumulative[key]
            cum["storage"] += storage
            cum["neumann"] += neumann
            cum["dirichlet"] += dirichlet_out
            cum["source"] += sources
            cum["advection"] += advection
            cum["thermoelastic"] += thermoelastic
            cum["closure"] += closure
            cum["imbalance"] += r_free
            _ = ufl
        return out

    # ------------------------------------------------------------------ run
    def run(
        self,
        t_end: float,
        policy: TimeStepPolicy,
        on_accept: Callable[[float, StepMetrics], None] | None = None,
        extra_breakpoints: Sequence[float] = (),
        t_start: float | None = None,
        controller: TimeController | None = None,
    ) -> IntegrationReport:
        """Adaptive step loop (spec 01 §G.6) from the current time to ``t_end``."""
        if controller is None:
            t0 = self.t if t_start is None else t_start
            bps = sorted(set(self.breakpoints(t0, t_end)) | set(extra_breakpoints))
            controller = TimeController(policy, t0, t_end, bps)
        self.controller = controller
        return integrate(self, controller, on_accept)

    def coupling_report(self) -> dict[str, Any]:
        """Coupling terms of spec 01 §B assembled by this configuration."""
        s = self.settings
        terms = ["C1", "C6", "C9", "C10"] if "H" in self.fields else ["C6", "C9", "C10"]
        if "H" in self.fields:
            terms += ["C2", "C3", "C4", "C5", "C11"]
        if "T" in self.fields:
            terms += ["C14"]
            if "H" in self.fields:
                terms += ["C7", "C8"]
            if s.dissipation_heating:
                terms.append("C12")
            if s.reversible_coupling:
                terms.append("C13")
        return {
            "assembled": sorted(set(terms), key=lambda x: int(x[1:])),
            "lagged_in_jacobian": (["C12"] if s.dissipation_heating else [])
            + (["C5 (k(φ_n))"] if s.lag_permeability else []),
            "notes": (
                "C9/C10 are active only for creep levels with activation energies; "
                "C3 only with β_c ≠ 0"
            ),
        }


# ============================================================================ utilities
def _match_coordinates(x_all: np.ndarray, x_sel: np.ndarray) -> np.ndarray:
    """Boolean mask of the rows of ``x_all`` that coincide with a row of ``x_sel``."""
    from scipy.spatial import cKDTree

    mask = np.zeros(len(x_all), dtype=bool)
    if len(x_sel) == 0 or len(x_all) == 0:
        return mask
    scale = float(np.max(np.ptp(np.vstack([x_all, x_sel]), axis=0))) or 1.0
    dist, _ = cKDTree(x_sel).query(x_all, k=1)
    mask[dist <= 1e-9 * scale] = True
    return mask


def _pick(
    fields: tuple[str, ...], name: str, trial: Any, prev: Any, tests: Any
) -> tuple[Any, Any, Any]:
    i = fields.index(name)
    return trial[i], prev[i], tests[i]


def _mpi_lor() -> Any:
    from mpi4py import MPI

    return MPI.LOR


def _same_vector(a: Any, b: Any) -> bool:
    """Collective: True on every rank iff the vectors are identical on every rank."""
    from mpi4py import MPI

    local = bool(np.array_equal(a.getArray(readonly=True), b.getArray(readonly=True)))
    return bool(a.comm.tompi4py().allreduce(local, op=MPI.LAND))


def _evaluate_scalar(value: Any, x3: np.ndarray) -> np.ndarray:
    """Scalar or callable f(x) with x of shape (3, n), at points x3 of shape (n, 3)."""
    n = x3.shape[0]
    if callable(value):
        return np.asarray(value(x3.T), dtype=float).reshape(n)
    return np.full(n, float(value))


def _insert_add() -> Any:
    from dolfinx.la import InsertMode

    return InsertMode.add
