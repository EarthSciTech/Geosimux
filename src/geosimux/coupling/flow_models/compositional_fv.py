"""Cell-centred (DG0) two-phase flow with two-point fluxes.

Stage B, parts 2 (rigid skeleton) — :class:`TwoPhaseFV`. Unknowns per cell: the liquid
pressure p_l and the gas saturation S_g (DG0), assembled as a block system (-2).
For each phase α ∈ {l, g} and cell K (backward Euler, immiscible: components = phases):

    |K| [(φ S_α ρ_α)^{n+1} − m_α^n]/Δt + Σ_f F_α,f − |K| Q_α = 0,
    F_α,f = (ρ_α k_rα/μ_α)_up T_f ΔΦ_α,f,
    ΔΦ_α,f = p_α,K − p_α,L − ρ̄_α,f g·(x_K − x_L),  p_g = p_l + p_c(S_l),

T_f = |f| / (d_K/k_K + d_L/k_L) (k = n·K n, d the centroid-to-facet distance), the upstream cell
chosen by the sign of ΔΦ (frozen within a Newton iteration), ρ̄ the arithmetic face average.
Boundary conditions are weak: a prescribed state (p_l, S_g) on a facet tag enters
through the half-cell transmissibility with the boundary mobility on inflow and the cell
mobility on outflow (phases may be excluded, e.g. a gas-tight inlet); a prescribed mass flux
enters directly.

Saturation laws (:mod:`geosimux.multiphase`) and fluid properties (:mod:`geosimux.fluids`) are
NumPy models evaluated per cell at the current iterate and enter UFL Taylor-linearised in S_g
and p (property bridge): the residual is exact and the Jacobian consistent at every
iterate. The accumulation at t_n uses committed per-cell masses. Newton with
saturation chopping and LU; steps are rejected (and halved by the caller) on non-convergence or
inadmissible states.

Part 4: optional linear poroelasticity in the same block Newton system
[p_l, S_g, u] — P2 displacement, σ = C:ε(u) − b(π − π₀)1 with the equivalent pore pressure
π = p_l + S_g p_c − U (Coussy) or p_l + S_g p_c (Bishop, χ = S_l), Lagrangian porosity
φ = φ_n + b(ε_v − ε_v,n) + (π − π_n)/N, and the buoyancy change (ρ̄ − ρ̄₀) g.

Restrictions: quadrilateral or hexahedral K-orthogonal meshes, diagonal
permeability per region. Stage G: faults with their own DG0 unknowns on a
codimension-1 submesh (:mod:`geosimux.coupling.flow_models.fault_flow`), compositional mode and
TPFA only.
"""

from __future__ import annotations

import os

import math
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Literal, cast

import numpy as np
import scipy.sparse as sp

from geosimux.coupling.flow_models.fault_flow import (
    Fault,
    FaultStateBoundary,
    FaultSystem,
    weighted_series,
)
from geosimux.coupling.flow_models.fault_mechanics import FaultMechanicsSystem
from geosimux.coupling.flow_models.mpfa import (
    MPFATransmissibility,
    divergence,
    mesh_geometry,
    mpfa_transmissibility,
    tpfa_transmissibility,
)
from geosimux.coupling.flow_models.tpfa import max_skewness_deg, two_point_transmissibilities
from geosimux.coupling.property_bridge import CellPropertyBridge
from geosimux.fluids.properties import PropertyModel, PropertyRangeError
from geosimux.multiphase.hysteresis import imbibition_krg, land_constant
from geosimux.multiphase.saturation import SaturationLaw

LU_FALLBACK = True
"""Re-solve with SuperLU_dist when MUMPS returns a non-finite Newton update."""
MUMPS_ICNTL: dict[int, int] = {}
"""MUMPS ICNTL settings for the Newton solves (diagnosis; empty = MUMPS defaults)."""


def _lu_ksp(comm: Any, a: Any, package: str) -> Any:
    """A preonly/LU KSP on ``a`` with the given factorisation package."""
    from petsc4py import PETSc

    ksp = PETSc.KSP().create(comm)
    ksp.setOperators(a)
    ksp.setType("preonly")
    pc = ksp.getPC()
    pc.setType("lu")
    pc.setFactorSolverType(package)
    if package == "mumps" and MUMPS_ICNTL:
        pc.setFactorSetUpSolverType()
        f = pc.getFactorMatrix()
        for k, v in MUMPS_ICNTL.items():
            f.setMumpsIcntl(k, v)
    return ksp


P_GUARD = (-1e9, 1e11)
"""Physical range of pressure iterates [Pa]; a Newton iterate outside it rejects the step
attempt before properties are evaluated."""

P_GUARD_LD = (-1e10, 1e11)
"""With liquid disappearance the liquid pressure of a dry cell is p_g − p_c,max (p_c,max
1 GPa by default, Webb 2000), so the lower guard is wider; still far from divergent iterates."""

Phase = Literal["l", "g"]
Value = float | Callable[[float], float]


@dataclass
class PhaseFluid:
    """Density [kg/m³] and viscosity [Pa s] of one phase as property models of (p, T)."""

    density: PropertyModel
    viscosity: PropertyModel


@dataclass
class FVRegion:
    """Material region: cells with ``tag`` in the cell tags (or all cells if tag is None)."""

    permeability: Sequence[float] | Sequence[Sequence[float]]
    """K [m²] in the global axes: its diagonal (gdim values) or the full symmetric tensor
    (gdim × gdim, ``flux_scheme="mpfa"`` only)."""
    porosity: float
    law: SaturationLaw
    capillarity: bool = True
    """False: p_c ≡ 0 (Buckley–Leverett limit); the relative permeabilities stay."""
    tag: int | None = None
    trapping: Trapping | None = None
    """Land (1968) gas trapping and imbibition k_rg; None: no hysteresis."""


@dataclass
class Trapping:
    """Land trapping: S_gt = S_g^max/(1 + C S_g^max), C = 1/s_gt_max − 1/(1 − S_lr)."""

    s_gt_max: float
    """Trapped gas saturation after imbibition from the largest gas saturation 1 − S_lr."""


@dataclass
class StateBoundary:
    """Prescribed liquid pressure and gas saturation on a facet tag (weak, half-cell)."""

    tag: int
    p_l: Value
    s_g: Value
    phases: tuple[Phase, ...] = ("l", "g")
    region: int = 0
    """Index of the region whose saturation law gives p_c and k_r of the boundary state."""
    x_l: Value = 0.0
    """Dissolved gas mass fraction of inflowing liquid (compositional mode)."""
    temperature: Value | None = None
    """Temperature of the boundary state [K] (thermal mode; None: the reference temperature)."""
    mobility: Literal["upwind", "interior"] = "upwind"
    """Mobility of the boundary flux: "upwind" (the boundary state's for inflow, the cell's for
    outflow) or "interior" (the cell's in both directions, as a nodal Dirichlet condition in a
    Galerkin code; used for the OpenGeoSys comparison)."""
    y_g: Value | None = None
    """Water mass fraction of inflowing gas (compositional mode); None: the equilibrium
    Y_eq of the boundary state (saturated gas, the previous behaviour). For a face open to
    ventilated air, the air's own Y (from its relative humidity)."""
    field: Callable[[np.ndarray, float], tuple[np.ndarray, np.ndarray]] | None = None
    """Optional spatially varying state: (x [n × gdim], t) → (p_l, S_g) at the facet centres;
    replaces ``p_l``/``s_g`` (``flux_scheme="mpfa"`` only; manufactured solutions)."""
    open: Value | None = None
    """Opening of the boundary in [0, 1] (constant or function of t): it multiplies the
    boundary's advective and diffusive mass fluxes (and their derivatives); 0 closes it (no
    flow), 1 or None leaves it unchanged. ``flux_scheme="tpfa"`` only (two-point boundary
    fluxes). Heat conduction through the boundary is not affected."""


@dataclass
class EvaporationBoundary:
    """Vapour exchange with ventilated air on a facet tag (compositional mode; Sec. 4.4,
    decision D4):

        q_v = β (ρ_v,face − ρ_v,air)  [kg/(m² s)], outward, on the water component,

    ρ_v = M_w p_v/(R T); p_v,face = y p_g of the cell next to the facet (y the vapour mole fraction
    of its gas: the unknown Y with liquid disappearance, otherwise Y_eq, Kelvin-corrected when
    enabled); ρ_v,air = RH(t) p_sat(T_air) M_w/(R T_air). In thermal mode the flux carries the
    vapour enthalpy h_v(T_cell). No liquid crosses the facet; the gas pressure at an open face is
    set separately (a gas-only ``StateBoundary`` with ``y_g``). Needs Dissolution.gas_molar_mass."""

    tag: int
    beta: float
    """Transfer coefficient β [m/s]."""
    rh: Value
    """Relative humidity of the air [-] (constant or function of t)."""
    t_air: Value = 296.15
    """Air temperature [K]."""
    open: Value | None = None
    """Opening in [0, 1] (constant or function of t): multiplies q_v and its
    derivatives; 0 stops the exchange; None: always open."""


@dataclass
class FluxBoundary:
    """Prescribed inward mass flux [kg/(m² s)] of one phase on a facet tag."""

    tag: int
    phase: Phase
    rate: Value


@dataclass
class ComponentFluxBoundary:
    """Prescribed inward mass flux [kg/(m² s)] of one component ("b" brine, "c" gas) on a
    facet tag (compositional mode)."""

    tag: int
    component: Literal["b", "c"]
    rate: Value
    enthalpy: Value | None = None
    """Specific enthalpy of the injected stream [J/kg] (thermal mode: required for injection;
    the energy rate is rate · enthalpy)."""


@dataclass
class HeatFluxBoundary:
    """Prescribed inward heat flux [W/m²] on a facet tag (thermal mode)."""

    tag: int
    rate: Value


@dataclass
class ThermalRegion:
    """Solid thermal properties of one flow region (same order as the FV regions)."""

    solid_density: float
    solid_heat_capacity: float
    """c_s [J/(kg K)]."""
    solid_conductivity: float
    """λ_s [W/(m K)]."""

    def __post_init__(self) -> None:
        if not (self.solid_density > 0.0 and self.solid_heat_capacity > 0.0):
            raise ValueError("solid density and heat capacity must be positive")
        if self.solid_conductivity < 0.0:
            raise ValueError("solid conductivity must be non-negative")


@dataclass
class Thermal:
    """Thermal mode: temperature as a fourth DG0 unknown with the energy balance."""

    regions: Sequence[ThermalRegion]
    h_water: PropertyModel
    """Liquid-water specific enthalpy h_w(p, T) [J/kg] (brine: salinity neglected)."""
    h_gas: PropertyModel
    """Pure-gas specific enthalpy h_g^c(p, T) [J/kg]."""
    h_vapour: PropertyModel
    """Water-vapour specific enthalpy h_v(T) [J/kg] (p ignored)."""
    h_dissolution: PropertyModel | None = None
    """Dissolution enthalpy Δh_sol(p, T) per kg of dissolved gas [J/kg]; None: 0."""
    lambda_l: float = 0.6
    lambda_g: float = 0.05
    t_ref: float = 293.15
    """Reference temperature of the solid internal energy and of the thermoelastic term."""
    max_dt_newton: float = 20.0
    """Chopping: |δT| per Newton iteration [K]."""
    t_tol: float = 1e-8
    """Convergence: |δT| ≤ t_tol [K]."""
    thermoelastic_heat: bool = True
    """Skeleton thermoelastic heat T_n 3α_s K ∂ε_v/∂t (with mechanics; linearised
    about the committed cell temperature T_n, not T_r: post-hoc change)."""


@dataclass
class Dissolution:
    """Compositional mode: brine b and one gas component c with local-equilibrium
    dissolution, the equilibrium written as min(S_g, (X_eq − X)/X_ref) = 0."""

    x_eq: PropertyModel
    """Equilibrium dissolved-gas mass fraction X_l,eq^c(p_g, T)."""
    y_water: PropertyModel
    """Equilibrium water mass fraction of the gas X_g,eq^w(p_g, T)."""
    diffusivity: float = 0.0
    """Molecular diffusion coefficient D of the dissolved gas in brine [m²/s]."""
    tortuosity: float = 1.0
    """τ in J = −ρ_l φ S_l τ D ∇X (constant)."""
    x_ref: float = 1.0
    """Scale of the equilibrium condition min(S_g, (X_eq − X)/x_ref). The default 1 compares
    S_g with the plain fraction deficit; a scale O(X_eq) steers semi-smooth Newton onto the
    S_g branch from undersaturated states and failed."""
    max_dx: float = 0.5
    """Chopping: |δX| ≤ max_dx · x_ref per Newton iteration."""
    x_tol: float = 1e-12
    """Convergence: |δX| ≤ x_tol."""
    liquid_disappearance: bool = False
    """Liquid-phase disappearance: the water mass fraction of the gas Y becomes a
    persistent unknown with min(S_l, (Y_eq − Y)/y_ref) = 0 (liquid present: Y = Y_eq; liquid
    absent: Y ≤ Y_eq). Off: the previous model and unknown layout exactly."""
    y_ref: float = 1.0
    """Scale of the liquid-presence condition (as x_ref)."""
    max_dy: float = 0.5
    """Chopping: |δY| ≤ max_dy · y_ref per Newton iteration."""
    y_tol: float = 1e-12
    """Convergence: |δY| ≤ y_tol."""
    kelvin: bool = False
    """Kelvin lowering of the water fraction of the gas: the flat-interface Y_eq is
    corrected over the curved meniscus with exp(−p_c M_w/(ρ_l R T)) on the vapour mole fraction
    (``coupling.kelvin``). Off: the previous forms exactly."""
    gas_molar_mass: float = 0.0
    """Molar mass of the non-aqueous gas component [kg/mol]; required with ``kelvin``."""
    vapour_diffusivity: Any = None
    """Binary diffusion coefficient D_va(p_g, T) [m²/s] of water vapour in the gas (a property
    model). None: no vapour diffusion (the previous model exactly). The vapour flux is
    j_v = −φ S_g τ_g ρ_g D_va ∇Y with the gas component counter-diffusing (−j_v), so the gas
    mass flux is unchanged; in thermal mode it carries (h_v − h_gc) j_v. On state-boundary
    facets Y is taken equal to the adjacent cell (no diffusive exchange there `[CHOICE]`);
    drying faces use the evaporation boundary."""
    gas_tortuosity: float = 1.0
    """τ_g of the vapour diffusion (constant)."""
    salt_mass_fraction: float = 0.0
    """S-A: NaCl mass fraction w_s of the CO2-free brine. With w_s > 0 the component b is
    water (not brine): its liquid share is (1 − X)(1 − w_s), the gas carries water only, and the
    NaCl stays with the liquid; NaCl left behind by evaporation is booked as precipitate
    (``salt_bookkeeping``), without feedback on porosity. 0: b is the brine (previous model)."""


@dataclass
class GasConsumption:
    """Kinetic consumption of the dissolved gas component (Stage L).

    Sink in the gas-component balance [kg/(m³ s)]:

        r_c = k Θ_r(T) φ S_l ρ_l X / (1 + X/X_half),   Θ_r = exp[−(Q_r/R)(1/T − 1/T_ref)]

    first order in the dissolved mass for X ≪ X_half and zero order (k X_half φ S_l ρ_l) for
    X ≫ X_half (Monod form in the dissolved concentration). The consumed mass leaves the
    system: products (e.g. CH₄, water) are not tracked. In the thermal mode it removes the
    partial enthalpy of the dissolved gas; the heat of reaction is neglected.
    """

    rate: float
    """k [1/s]."""
    x_half: float = math.inf
    """Half-saturation mass fraction X_half [-] (∞: first order)."""
    activation_energy: float = 0.0
    """Q_r [J/mol] (thermal mode only)."""
    t_ref: float = 298.15

    def __post_init__(self) -> None:
        if self.rate < 0.0 or self.x_half <= 0.0 or self.activation_energy < 0.0:
            raise ValueError("GasConsumption needs k ≥ 0, X_half > 0, Q_r ≥ 0")


@dataclass
class PoroRegion:
    """Linear poroelastic skeleton of one flow region (same order as the FV regions)."""

    bulk_modulus: float
    shear_modulus: float
    biot: float
    biot_modulus: float
    """N [Pa]: 1/N is the porosity change per unit equivalent pore pressure at fixed strain."""
    solid_density: float = 2650.0
    thermal_expansion: float = 0.0
    """Linear thermal expansion coefficient α_s of the skeleton [1/K] (thermal mode)."""
    model: Any = None
    """Constitutive model (``geosimux.constitutive``) of the skeleton; None: linear elastic with
    ``bulk_modulus``/``shear_modulus``. Either every region has one or none."""
    alpha_in: float = 1.0
    """b_in: porosity change per unit inelastic volumetric strain."""


@dataclass
class DisplacementBC:
    """Prescribed displacement component on a facet tag (strong)."""

    tag: int
    component: int
    value: Value = 0.0


@dataclass
class TractionBC:
    """Prescribed traction vector [Pa] on a facet tag (weak); components may depend on t."""

    tag: int
    traction: Sequence[Value]


@dataclass
class Poromechanics:
    regions: Sequence[PoroRegion]
    displacement_bcs: Sequence[DisplacementBC] = ()
    tractions: Sequence[TractionBC] = ()
    effective_pressure: Literal["coussy", "bishop"] = "coussy"
    degree: int = 2
    quadrature_degree: int | None = None
    """Quadrature of the momentum balance; None: 2 × degree, exact for the stiffness on affine
    cells. The flow forms' degree (2) under-integrated the Q2 stiffness, which is singular on
    hexahedra (found by MP-E2)."""
    initial_effective_stress: Any = None
    """σ'₀ (tension positive) for constitutive models: a 3 × 3 array or f(x (n × 3)) → (n, 3, 3);
    None: zero. The initial state is assumed to be in equilibrium."""
    bridge_strain: str = "total"
    """Strain of the constitutive update with mechanical faults: "total" ε(u_c + Σ H_k u_J,k), as
    requires; "continuous" ε(u_c) only, the behaviour before 27 November 2026,
    kept solely to finish runs started with it (inconsistent: the inelastic model does not see
    the enrichment strain, and the Jacobian misses ∂C/∂u : ε(H u_J)). Same result without faults
    or for linear elastic models."""


@dataclass
class NewtonSettings:
    max_iterations: int = 25
    s_tol: float = 1e-10
    """Convergence: max |δS_g| ≤ s_tol …"""
    p_tol: float = 1e-6
    """… and max |δp_l| ≤ p_tol [Pa] …"""
    r_tol: float = 1e-11
    """… and every scaled residual ≤ max(r_tol, r_rel × the largest scaled residual of the
    step); scaled residual = residual / (φ ρ_l/Δt), a relative mass error per cell and step."""
    r_rel: float = 1e-9
    r_floor: float = 1e-8
    """Residual accepted when it stagnates below this value with converged updates."""
    max_ds: float = 0.2
    max_dlnpc: float = 1.0
    freeze_upwind_after: int | None = None
    """Compositional mode: from this Newton iteration on, the upwind cell of every facet flux is the
    one of the step's first iterate (the committed state); residual and Jacobian stay consistent. Breaks cycles of upwind
    switching on facets with near-zero phase-potential difference. None: 3 with liquid
    disappearance, off otherwise; 0: off."""
    """Liquid disappearance only: a saturation update is also limited so that ln p_c changes
    by at most this much per iteration (the dry-region branch of p_c is exponential in S_l), and the
    pressure update is recomposed so that the gas-pressure update of the Newton step is kept."""
    """Saturation chopping: per-cell |δS_g| per iteration limited to this value."""
    s_keep: float = 0.0
    """Relative saturation chopping (0: off): a positive S_g decreases at most to s_keep · S_g per
    iteration (for laws with an infinite p_c slope at S_g → 0; with it, gas cannot
    disappear within a step)."""
    u_tol: float = 1e-12
    """… and max |δu| ≤ u_tol [m] (with mechanics)."""
    verbose: bool = False
    """Print the residual and the largest updates per iteration (rank 0)."""
    reuse_factorization: bool = False
    """Modified Newton (off by default): the LU factorisation of the first iteration of
    a step is reused for later iterations, without assembling the Jacobian again, while the
    largest scaled residual contracts by at least ``reuse_contraction`` per iteration and for
    at most ``reuse_max`` consecutive iterations; otherwise the Jacobian is assembled and
    factorised again. The converged state satisfies the same residual and update tests."""
    reuse_contraction: float = 0.5
    """Reuse only if the scaled residual fell to at most this fraction of the previous one."""
    reuse_max: int = 6
    """Most consecutive iterations solved with one factorisation after the one that made it."""
    reuse_until: float = 0.5
    """No reuse after this fraction of ``max_iterations`` in a step: a step that is still
    iterating then finishes with full Newton (a gas-appearance step needed 27 modified
    Newton iterations against 20 full Newton iterations)."""
    linear_solver: str = "lu"
    """Linear solver of the Newton systems: "lu" (default: MUMPS, or the package of
    ``default_lu_package``) or "cudss" (evaluated option: equilibrated GPU
    factorisation with double-precision refinement and a MUMPS fallback,
    geosimux.solvers.gpu_direct)."""
    gpu_precision: str = "double"
    """Precision of the GPU factorisation with ``linear_solver = "cudss"``."""
    gpu_ir_tol: float = 1e-10
    """Relative residual target of the refinement of each GPU solve, on the equilibrated
    system (the refinement levels off at 1e-13 to 3e-13 on the base sandstone Jacobians, so a
    1e-13 target sent one solve per step to the MUMPS fallback)."""


@dataclass
class StepResult:
    converged: bool
    iterations: int
    reason: str = ""
    residuals: list[float] = field(default_factory=list)


FluxScheme = Literal["tpfa", "mpfa"]
_DEFAULT_FLUX_SCHEME: list[FluxScheme] = ["tpfa"]


@contextmanager
def default_flux_scheme(name: FluxScheme) -> Iterator[None]:
    """Within the block, ``TwoPhaseFV`` objects created without ``flux_scheme`` use ``name``
    (used to rerun the Stage B benchmarks with MPFA R-1)."""
    old = _DEFAULT_FLUX_SCHEME[0]
    _DEFAULT_FLUX_SCHEME[0] = name
    try:
        yield
    finally:
        _DEFAULT_FLUX_SCHEME[0] = old


def _harmonic_mean(
    a0: np.ndarray, a1: np.ndarray, inner: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Facet harmonic mean 2 a0 a1/(a0 + a1) (the cell value on boundary facets) and its
    derivatives; 0 with zero derivatives where both coefficients vanish."""
    den = a0 + a1
    ok = inner & (den > 0.0)
    safe = np.where(ok, den, 1.0)
    hm = np.where(inner, np.where(ok, 2.0 * a0 * a1 / safe, 0.0), a0)
    dh0 = np.where(inner, np.where(ok, 2.0 * a1**2 / safe**2, 0.0), 1.0)
    dh1 = np.where(inner, np.where(ok, 2.0 * a0**2 / safe**2, 0.0), 0.0)
    return hm, dh0, dh1


def _value(v: Value, t: float) -> float:
    return float(v(t)) if callable(v) else float(v)


class TwoPhaseFV:
    """Immiscible two-phase flow on a rigid skeleton (``n_phases=2``) or one phase (``1``)."""

    def __init__(
        self,
        msh: Any,
        regions: Sequence[FVRegion],
        liquid: PhaseFluid,
        gas: PhaseFluid | None,
        *,
        cell_tags: Any = None,
        facet_tags: Any = None,
        gravity: Sequence[float] | None = None,
        temperature: float = 293.15,
        boundaries: Sequence[
            StateBoundary
            | FluxBoundary
            | ComponentFluxBoundary
            | HeatFluxBoundary
            | FaultStateBoundary
        ] = (),
        newton: NewtonSettings | None = None,
        quadrature_degree: int = 2,
        mechanics: Poromechanics | None = None,
        mass_sources: dict[str, Callable[[Any, Any], Any]] | None = None,
        body_force: Callable[[Any, Any], Any] | None = None,
        flux_scheme: FluxScheme | None = None,
        conduction_scheme: FluxScheme | None = None,
        dissolution: Dissolution | None = None,
        thermal: Thermal | None = None,
        faults: Sequence[Fault] = (),
        reaction: GasConsumption | None = None,
        pressure_reference: float = 0.0,
    ) -> None:
        """``flux_scheme``: "tpfa" (two-point, K-orthogonal meshes and diagonal K only) or
        "mpfa" (MPFA-O, sheared cells and full tensors); default "tpfa" (or the value
        set by :func:`default_flux_scheme`). ``conduction_scheme``: the operator of the heat
        conduction (thermal mode), "tpfa" or "mpfa"; default the flux scheme. With "mpfa" the
        conduction is consistent on skewed cells while the fluid fluxes keep ``flux_scheme`` (
        the two-point conduction failed the heating check H-1 on the half-cylinder mesh). ``dissolution``: compositional mode with brine and
        one dissolving gas component; fluxes are then assembled in NumPy with the TPFA
        or MPFA operator. ``faults``: fault-surface flow (compositional mode, TPFA).

        ``mass_sources`` (phase "l"/"g" → f(x, t) [kg/(m³ s)]) and ``body_force``
        (f(x, t) [N/m³]) are UFL expressions of the spatial coordinate and of the time variable
        t (a ``ufl.variable``, evaluated at the end of the step); used by manufactured
        solutions (MP-B9).

        ``pressure_reference`` p_ref [Pa]: the liquid-pressure unknowns hold p_l − p_ref,
        so that potential differences are resolved to ε|p_l − p_ref| instead of ε|p_l|; inputs
        (set_initial, boundary states) and outputs (``pressure_absolute``, ``cell_values``) stay
        absolute. 0 (default) keeps every form identical to the absolute formulation."""
        import ufl
        from dolfinx import fem, mesh

        if msh.topology.cell_type not in (mesh.CellType.quadrilateral, mesh.CellType.hexahedron):
            raise ValueError("TwoPhaseFV needs quadrilateral or hexahedral (K-orthogonal) meshes")
        self.msh, self.regions = msh, list(regions)
        self.n_phases = 1 if gas is None else 2
        self.liquid, self.gas = liquid, gas
        self.newton = newton or NewtonSettings()
        self.boundaries = list(boundaries)
        self.T = float(temperature)
        self.mech = mechanics
        self.flux_scheme: FluxScheme = flux_scheme or _DEFAULT_FLUX_SCHEME[0]
        if self.flux_scheme not in ("tpfa", "mpfa"):
            raise ValueError(f"unknown flux scheme {self.flux_scheme!r}")
        self.conduction_scheme: FluxScheme = conduction_scheme or self.flux_scheme
        if self.conduction_scheme not in ("tpfa", "mpfa"):
            raise ValueError(f"unknown conduction scheme {self.conduction_scheme!r}")
        self.comp = dissolution
        self.reaction = reaction
        if reaction is not None and dissolution is None:
            raise ValueError("a gas-consumption reaction needs the compositional mode")
        self._reaction_ufl: Any = None
        if dissolution is not None and gas is None:
            raise ValueError("the compositional mode needs a gas phase")
        self.therm = thermal
        if faults and dissolution is None:
            raise ValueError("faults need the compositional mode")
        if thermal is not None and dissolution is None:
            raise ValueError("the thermal mode needs the compositional mode (dissolution=)")
        # boundary opening switch: two-point boundary fluxes of the compositional mode
        self._has_open = any(getattr(b, "open", None) is not None for b in self.boundaries)
        if self._has_open and (dissolution is None or self.flux_scheme != "tpfa"):
            raise ValueError("boundary 'open' needs the compositional mode and flux_scheme='tpfa'")
        # facet fluxes in NumPy (MPFA, or any scheme in the compositional mode)
        self._np_flux = self.flux_scheme == "mpfa" or dissolution is not None
        gdim = msh.geometry.dim
        self.g = np.zeros(gdim) if gravity is None else np.asarray(gravity, dtype=float)
        self.t = 0.0
        self.lu_fallbacks = 0
        """Newton solves re-done with SuperLU_dist after a non-finite MUMPS update."""
        self.h_next = 0.0
        """Step that :meth:`run` would take next (for restarts)."""

        V0 = fem.functionspace(msh, ("DG", 0))
        self.V0 = V0
        self.p = fem.Function(V0, name="p_l")
        self.p_ref = float(pressure_reference)
        """Reference pressure [Pa]: ``p`` holds p_l − p_ref; 0 = absolute pressures."""
        self.s = fem.Function(V0, name="S_g")
        self.m_l_n = fem.Function(V0, name="m_l_n")
        self.m_g_n = fem.Function(V0, name="m_g_n")
        self.x = fem.Function(V0, name="X_l")
        self._ld = dissolution is not None and dissolution.liquid_disappearance
        """Liquid disappearance on: the unknown Y_g follows X in the layout."""
        if self._ld:
            self.yv = fem.Function(V0, name="Y_g")
        self.Tf = fem.Function(V0, name="T")
        """Temperature [K] (thermal mode); uniform ``temperature`` otherwise."""
        self.Tf.x.array[:] = self.T
        self.e_n = fem.Function(V0, name="E_n")
        self.T_n = fem.Function(V0, name="T_n")
        self.T_0 = fem.Function(V0, name="T_0")
        """Dissolved gas mass fraction of the liquid (compositional mode; zero otherwise)."""
        self.dt = fem.Constant(msh, 1.0)
        # ------------------------------------------------------------------ geometry and media
        Vc = fem.functionspace(msh, ("DG", 0, (gdim,)))
        self.xc = fem.Function(Vc, name="centroid")
        self.xc.interpolate(lambda x: x[:gdim])
        self.kdiag = fem.Function(Vc, name="K_diag")
        self.phi = fem.Function(V0, name="porosity")
        n_local = V0.dofmap.index_map.size_local + V0.dofmap.index_map.num_ghosts
        self.region_of_cell = np.full(n_local, -1, dtype=np.int32)
        self._k_cell = np.zeros((n_local, gdim, gdim))
        for i, r in enumerate(self.regions):
            if r.tag is None:
                cells = np.arange(n_local, dtype=np.int32)
            else:
                if cell_tags is None:
                    raise ValueError("regions with tags need cell_tags")
                cells = cell_tags.find(r.tag)
            self.region_of_cell[cells] = i
            dofs = V0.dofmap.list[cells].reshape(-1)
            self.phi.x.array[dofs] = r.porosity
            kd = np.asarray(r.permeability, dtype=float)
            if kd.shape == (gdim,):
                kt = np.diag(kd)
            elif kd.shape == (gdim, gdim):
                if not np.allclose(kd, kd.T, rtol=1e-12, atol=0.0):
                    raise ValueError(f"region {i}: permeability tensor must be symmetric")
                kt = kd
            else:
                raise ValueError(f"region {i}: permeability needs {gdim} or {gdim}×{gdim} values")
            full = not np.allclose(kt, np.diag(np.diag(kt)), rtol=0.0, atol=0.0)
            if full and self.flux_scheme != "mpfa":
                raise ValueError(
                    f"region {i}: a full permeability tensor needs flux_scheme='mpfa' "
                    "(TPFA is inconsistent for it)"
                )
            self._k_cell[cells] = kt
            for c in range(gdim):
                self.kdiag.x.array[dofs * gdim + c] = kt[c, c]
        if np.any(self.region_of_cell < 0):
            raise ValueError("cells without a region")
        # cell → DG0 dof map (identity in DOLFINx for DG0, kept explicit)
        self._dof_of_cell = V0.dofmap.list.reshape(-1)
        for f in (self.phi, self.kdiag):
            f.x.scatter_forward()
        # solid thermal properties (thermal mode): (ρc)_s as DG0, λ_s cell-indexed
        self.rcs = fem.Function(V0, name="rho_c_s")
        self._lam_s = np.zeros(n_local)
        if thermal is not None:
            if len(thermal.regions) != len(self.regions):
                raise ValueError("one ThermalRegion per FV region is required")
            for i, tr in enumerate(thermal.regions):
                cells = np.flatnonzero(self.region_of_cell == i)
                self.rcs.x.array[self._dof_of_cell[cells]] = (
                    tr.solid_density * tr.solid_heat_capacity
                )
                self._lam_s[cells] = tr.solid_conductivity
            self.rcs.x.scatter_forward()

        # ------------------------------------------------------------------ saturation bridge
        def cell_fn(name: str) -> Any:
            return fem.Function(V0, name=name)

        self.s_q = cell_fn("S_g_lin")
        self._sat = {k: (cell_fn(k), cell_fn("d" + k)) for k in ("pc", "krl", "krg", "U")}

        def lin(key: str) -> Any:
            v, d = self._sat[key]
            return v + d * (self.s - self.s_q)

        self.pc = lin("pc")
        self.krl = lin("krl")
        self.krg = lin("krg")
        self.U = lin("U")
        self.p_g = self.p + self.pc
        # absolute pressures for properties, equilibrium, energy and the effective pressure
        # the same objects as p and p_g when p_ref = 0, so the forms are unchanged then.
        # Darcy potentials use p and p_g (differences only).
        self.p_abs = self.p + self.p_ref if self.p_ref != 0.0 else self.p
        self.p_g_abs = self.p_abs + self.pc if self.p_ref != 0.0 else self.p_g
        self._need_U = bool(
            mechanics is not None and mechanics.effective_pressure == "coussy" and gas is not None
        )
        # ------------------------------------------------------------------ fluid bridges
        t_arg: Any = self.Tf if thermal is not None else self.T
        self._bl = CellPropertyBridge(msh, self.p_abs, t_arg)
        rho_l = self._bl.add("rho_l", liquid.density)
        mu_l = self._bl.add("mu_l", liquid.viscosity)
        self.rho_l, self.mu_l = rho_l, mu_l
        if thermal is not None:
            from geosimux.fluids.properties import Constant as _ConstantProperty

            self.h_w = self._bl.add("h_w", thermal.h_water)
            self.h_gc_l = self._bl.add("h_gc_l", thermal.h_gas)
            self.dh_sol = self._bl.add(
                "dh_sol", thermal.h_dissolution or _ConstantProperty(0.0, "zero", "J/kg")
            )
        if gas is not None:
            self._bg = CellPropertyBridge(msh, self.p_g_abs, t_arg)
            self.rho_g = self._bg.add("rho_g", gas.density)
            self.mu_g = self._bg.add("mu_g", gas.viscosity)
            if dissolution is not None:
                self.x_eq = self._bg.add("x_eq", dissolution.x_eq)
                self.y_w = self._bg.add("y_w", dissolution.y_water)
                if dissolution.vapour_diffusivity is not None:
                    self._bg.add("d_va", dissolution.vapour_diffusivity)
                self.y_eq: Any = self.y_w
                """Equilibrium water fraction of the gas used in the forms (Kelvin-corrected
                when ``Dissolution.kelvin``; otherwise the same object as y_w)."""
                if dissolution.kelvin:
                    if not dissolution.gas_molar_mass > 0.0:
                        raise ValueError("Dissolution.kelvin needs gas_molar_mass > 0")
                    from geosimux.coupling.kelvin import kelvin_ufl

                    self.y_eq = kelvin_ufl(
                        self.y_w, self.pc, self.rho_l, t_arg, dissolution.gas_molar_mass
                    )
            self._gy: Any = None
            self.rho_g_Y: Any = None
            if self._ld:
                from geosimux.coupling.gas_composition import GasAtY, composition_dependent

                if composition_dependent(gas.density) and composition_dependent(gas.viscosity):
                    # gas density and viscosity at the actual water fraction Y
                    self._gy = GasAtY(V0, self.p_g_abs, t_arg, self.yv, gas.density, gas.viscosity)
                    self.rho_g_Y = self._gy.ufl("rho")
            if thermal is not None:
                self.h_gc = self._bg.add("h_gc", thermal.h_gas)
                self.h_v = self._bg.add("h_v", thermal.h_vapour)
        # ------------------------------------------------------------------ forms
        self._cm = mechanics is not None and any(r.model is not None for r in mechanics.regions)
        if self._cm:
            assert mechanics is not None
            if any(r.model is None for r in mechanics.regions):
                raise ValueError("either every PoroRegion has a constitutive model or none")
            # the porosity contains the quadrature field Δε_v^in: one rule for all forms
            quadrature_degree = mechanics.quadrature_degree or 2 * mechanics.degree
        md = {"quadrature_degree": quadrature_degree}
        self.dx = ufl.Measure("dx", msh, metadata=md)
        self.dS = ufl.Measure("dS", msh, metadata=md)
        self.ds = ufl.Measure("ds", msh, subdomain_data=facet_tags, metadata=md)
        # one point per facet (its centre) for the upwinded state-boundary fluxes: one upwind
        # choice per facet, exact for the linear potential along the facet
        # (with the default rule the gravity term varies along a non-horizontal facet and the
        # upwind switch could change inside it; corrected in P10-R)
        self._ds1 = ufl.Measure(
            "ds", msh, subdomain_data=facet_tags, metadata={"quadrature_degree": 1}
        )
        x = ufl.SpatialCoordinate(msh)
        self.t_src = fem.Constant(msh, 0.0)
        self.t_var = ufl.variable(self.t_src)
        gvec = ufl.as_vector([float(c) for c in self.g])

        self.T_f, self.T_b = two_point_transmissibilities(msh, self.xc, self.kdiag)
        # largest facet-normal/centre-connection angle (0 on K-orthogonal meshes)
        from mpi4py import MPI

        skew = max_skewness_deg(msh, self.xc.x.array.reshape(-1, gdim))
        self.max_skewness_deg = float(msh.comm.allreduce(skew, op=MPI.MAX))

        # ------------------------------------------------------------------ faults
        self._geo = mesh_geometry(msh)
        self.faults: FaultSystem | None = None
        if any(isinstance(b, FaultStateBoundary) for b in self.boundaries) and not faults:
            raise ValueError("FaultStateBoundary needs faults")
        if faults:
            self.faults = FaultSystem(self, faults, self._geo)
        # ------------------------------------------------------------------ poromechanics
        self.bridge: Any = None
        self.porosity: Any = self.phi
        self.u: Any = None
        self.u_tot: Any = None
        """Total displacement u_c + Σ H_k u_J,k (UFL; u without mechanical faults)."""
        self.fmech: FaultMechanicsSystem | None = None
        self._bcs: list[Any] = []
        if mechanics is not None:
            self._setup_mechanics(mechanics, x, gvec)
            if body_force is not None:
                v = ufl.TestFunction(self.Vu)
                self._R_u -= ufl.dot(body_force(x, self.t_var), v) * self.dx_u
        phi_acc = self.porosity
        q = ufl.TestFunction(V0)
        r = ufl.TestFunction(V0)
        self._tests = (q, r)
        phases: list[tuple[Any, Any, Any, Any, Any, Any, Any]] = [
            (q, self.p, rho_l, rho_l * self.krl / mu_l, 1.0 - self.s, self.m_l_n, "l")
        ]
        if gas is not None:
            phases.append(
                (
                    r,
                    self.p_g,
                    self.rho_g,
                    self.rho_g * self.krg / self.mu_g,
                    self.s,
                    self.m_g_n,
                    "g",
                )
            )
        self._flux_forms: dict[str, Any] = {}
        self._bnd_consts: list[dict[str, Any]] = []
        residuals = []
        if dissolution is not None:
            residuals = self._component_residuals(dissolution, phi_acc, x, mass_sources)
            phases = []
        for test, pa, rho, mob, sat, m_n, name in phases:
            dphi = (
                pa("+")
                - pa("-")
                - 0.5 * (rho("+") + rho("-")) * ufl.dot(gvec, self.xc("+") - self.xc("-"))
            )
            up = ufl.conditional(ufl.gt(dphi, 0.0), mob("+"), mob("-"))
            flux = up * self.T_f * dphi
            R = (phi_acc * rho * sat - m_n) / self.dt * test * self.dx
            if not self._np_flux:
                R += flux * (test("+") - test("-")) * self.dS
            bflux: Any = 0  # outward mass flux on boundaries (for the balance bookkeeping)
            for b in self.boundaries:
                if isinstance(b, ComponentFluxBoundary):
                    raise ValueError("ComponentFluxBoundary needs the compositional mode")
                if isinstance(b, EvaporationBoundary):
                    raise ValueError("EvaporationBoundary needs the compositional mode")
                if isinstance(b, HeatFluxBoundary):
                    raise ValueError("HeatFluxBoundary needs the thermal mode")
                if isinstance(b, FluxBoundary):
                    if b.phase != name:
                        continue
                    rate = fem.Constant(msh, 0.0)
                    self._bnd_consts.append({"bc": b, "rate": rate})
                    R += -rate * test * self.ds(b.tag)
                    bflux = bflux - rate * self.ds(b.tag)
                elif name in b.phases:
                    if b.field is not None and not self._np_flux:
                        raise ValueError("StateBoundary.field needs flux_scheme='mpfa'")
                    cs = {k: fem.Constant(msh, 0.0) for k in ("p", "mob", "rho")}
                    self._bnd_consts.append({"bc": b, "phase": name, **cs})
                    if self._np_flux:
                        continue  # flux assembled in NumPy (_mpfa_assemble)
                    assert isinstance(b, StateBoundary)  # faults need the NumPy flux path
                    dphi_b = pa - cs["p"] - rho * ufl.dot(gvec, self.xc - x)
                    mob_b = mob if b.mobility == "interior" else cs["mob"]
                    fb = ufl.conditional(ufl.gt(dphi_b, 0.0), mob, mob_b) * self.T_b * dphi_b
                    R += fb * test * self._ds1(b.tag)
                    bflux = bflux + fb * self._ds1(b.tag)
            if mass_sources and name in mass_sources:
                R -= mass_sources[name](x, self.t_var) * test * self.dx
            residuals.append(R)
            self._flux_forms[name] = bflux
        self.unknowns: list[Any] = [self.p, self.s][: self.n_phases]
        if dissolution is not None:
            self.unknowns.append(self.x)
        if self._ld:
            self.unknowns.append(self.yv)
        if thermal is not None:
            self.unknowns.append(self.Tf)
        self.n_fields = len(self.unknowns)
        """Number of DG0 flow fields (p_l, S_g, X[, Y][, T])."""
        # named block positions of the flow fields: the energy row / temperature column
        # is always the last flow field; the gas water fraction Y (liquid disappearance) follows X
        self._iT: int | None = self.n_fields - 1 if thermal is not None else None
        self._iY: int | None = 3 if self._ld else None
        if self.faults is not None:
            residuals.extend(self.faults.residual_forms())
            self.unknowns.extend(self.faults.unknowns)
        i_u = len(residuals)
        if mechanics is not None:
            residuals.append(self._R_u)
            # self.u is declared Any but narrowed to None by its initial assignment (mypy ≥ 2)
            self.unknowns.append(cast(Any, self.u))
            if self.fmech is not None:  # jump blocks
                residuals.extend(self._R_J)
                self.unknowns.extend(mf.uJ for mf in self.fmech.faults)
        self.residual_ufl = residuals
        em = None if self.faults is None else [self.faults.emap]
        F = [fem.form(R, entity_maps=em) for R in residuals]
        J = [
            [fem.form(ufl.derivative(R, u), entity_maps=em) for u in self.unknowns]
            for R in residuals
        ]
        # one block: plain (non-block) forms; DOLFINx block assembly needs two or more blocks
        self._blocked = len(residuals) >= 2
        self.F_forms: Any = F if self._blocked else F[0]
        self.J_forms: Any = J if self._blocked else J[0][0]
        if mechanics is not None:
            self._F_u = F[i_u]
        self._bflux_forms = {
            k: fem.form(v) for k, v in self._flux_forms.items() if not isinstance(v, int)
        }
        # masses (exact at the linearisation point); cell averages because φ may contain ∇·u
        self._mass_ufl = {"l": phi_acc * rho_l * (1.0 - self.s)}
        if gas is not None:
            self._mass_ufl["g"] = phi_acc * self.rho_g * self.s
        if dissolution is not None:
            self._mass_ufl = self._component_masses(phi_acc)
        pts = V0.element.interpolation_points
        self._scale_expr = fem.Expression(self.phi * rho_l, pts)
        psi = ufl.TestFunction(V0)
        self._psi = psi
        vol = fem.assemble_vector(fem.form(psi * self.dx))
        vol.scatter_reverse(__import__("dolfinx").la.InsertMode.add)
        vol.scatter_forward()
        self._cell_volume = vol.array.copy()
        self._avg_forms: dict[str, Any] = {}
        self._A: Any = None
        self._mpfa: dict[str, dict[str, Any]] = {}
        self.sg_max = fem.Function(V0, name="S_g_max")
        """Largest committed gas saturation per cell (trapping history)."""
        if self._np_flux:
            self._setup_mpfa(facet_tags)

    # ======================================================================= compositional
    def _component_masses(self, phi_acc: Any) -> dict[str, Any]:
        """m^b, m^c per unit volume."""
        sg, xl = self.s, self.x
        sl = 1.0 - sg
        y = self.yv if self._ld else self.y_eq
        rho_g = self.rho_g_Y if getattr(self, "_gy", None) is not None else self.rho_g
        out = {
            "b": phi_acc * (sl * self.rho_l * (1.0 - xl) * (1.0 - self.comp.salt_mass_fraction)
                            + sg * rho_g * y),
            "c": phi_acc * (sl * self.rho_l * xl + sg * rho_g * (1.0 - y)),
        }
        if self.therm is not None:
            # energy per unit volume: solid + Σ φ S_α (ρ_α h_α − p_α)
            h_l = (1.0 - xl) * self.h_w + xl * (self.h_gc_l + self.dh_sol)
            h_g = (1.0 - y) * self.h_gc + y * self.h_v
            out["E"] = (1.0 - phi_acc) * self.rcs * (self.Tf - self.therm.t_ref) + phi_acc * (
                sl * (self.rho_l * h_l - self.p_abs) + sg * (rho_g * h_g - self.p_g_abs)
            )
        return out

    def _component_residuals(
        self,
        dis: Dissolution,
        phi_acc: Any,
        x: Any,
        mass_sources: dict[str, Callable[[Any, Any], Any]] | None,
    ) -> list[Any]:
        """Cell forms of the brine and gas-component balances (accumulation, prescribed
        component rates, sources) and of the equilibrium condition; the facet fluxes are added
        in NumPy."""
        import ufl
        from dolfinx import fem

        q = ufl.TestFunction(self.V0)
        m = self._component_masses(phi_acc)
        res = {
            "b": (m["b"] - self.m_l_n) / self.dt * q * self.dx,
            "c": (m["c"] - self.m_g_n) / self.dt * q * self.dx,
        }
        bflux: dict[str, Any] = {"b": 0, "c": 0, "E": 0}
        r_e: Any = 0
        th = self.therm
        if th is not None:
            r_e = (m["E"] - self.e_n) / self.dt * q * self.dx
        for b in self.boundaries:
            if isinstance(b, EvaporationBoundary):  # handled in the facet-flux assembly
                continue
            if isinstance(b, FluxBoundary):
                raise ValueError("use ComponentFluxBoundary in the compositional mode")
            if isinstance(b, HeatFluxBoundary):
                if th is None:
                    raise ValueError("HeatFluxBoundary needs the thermal mode")
                rate = fem.Constant(self.msh, 0.0)
                self._bnd_consts.append({"bc": b, "rate": rate})
                r_e = r_e - rate * q * self.ds(b.tag)
                bflux["E"] = bflux["E"] - rate * self.ds(b.tag)
            elif isinstance(b, ComponentFluxBoundary):
                rate = fem.Constant(self.msh, 0.0)
                h_in = fem.Constant(self.msh, 0.0)
                self._bnd_consts.append({"bc": b, "rate": rate, "h": h_in})
                res[b.component] = res[b.component] - rate * q * self.ds(b.tag)
                bflux[b.component] = bflux[b.component] - rate * self.ds(b.tag)
                if th is not None:
                    if b.enthalpy is None:
                        raise ValueError("ComponentFluxBoundary needs an enthalpy in thermal mode")
                    r_e = r_e - rate * h_in * q * self.ds(b.tag)
                    bflux["E"] = bflux["E"] - rate * h_in * self.ds(b.tag)
            else:
                for name in b.phases:
                    if b.field is not None:
                        raise ValueError("StateBoundary.field is not available with dissolution")
                    cs = {k: fem.Constant(self.msh, 0.0) for k in ("p", "mob", "rho")}
                    frac = {"b": 0.0, "c": 0.0, "E": 0.0}
                    self._bnd_consts.append(
                        {"bc": b, "phase": name, **cs, "frac": frac, "T": self.T}
                    )
        if mass_sources:
            for k in ("b", "c"):
                if k in mass_sources:
                    res[k] = res[k] - mass_sources[k](x, self.t_var) * q * self.dx
            if th is not None and "E" in mass_sources:
                r_e = r_e - mass_sources["E"](x, self.t_var) * q * self.dx
        rx = self.reaction
        if rx is not None and rx.rate > 0.0:
            # kinetic sink of the dissolved gas
            theta = 1.0
            if th is not None and rx.activation_energy > 0.0:
                theta = ufl.exp(
                    -(rx.activation_energy / 8.314462618) * (1.0 / self.Tf - 1.0 / rx.t_ref)
                )
            sat = 1.0 if math.isinf(rx.x_half) else 1.0 + self.x / rx.x_half
            r_c = rx.rate * theta * phi_acc * (1.0 - self.s) * self.rho_l * self.x / sat
            self._reaction_ufl = r_c
            res["c"] = res["c"] + r_c * q * self.dx
            if th is not None:
                r_e = r_e + r_c * (self.h_gc_l + self.dh_sol) * q * self.dx
        if th is not None and self.mech is not None and th.thermoelastic_heat:
            # skeleton thermoelastic heat, linearised about the committed temperature
            dev = ufl.div(self.u_tot) - self.ev_n
            r_e = r_e + self.T_n * self._te_coef * dev / self.dt * q * self.dx
        if th is None:
            del bflux["E"]
        self._flux_forms.update(bflux)
        g_x = ufl.min_value(self.s, (self.x_eq - self.x) / dis.x_ref)
        if self._ld:
            # branch guard: with S_g > 1/2 the gas-disappearance branch can never hold at a
            # solution, so the row is its X branch; this removes iterates in which a (nearly) dry
            # cell, whose X no longer enters any mass, selects the S_g branch (zero X column)
            g_x = ufl.conditional(ufl.gt(self.s, 0.5), (self.x_eq - self.x) / dis.x_ref, g_x)
        r_eq = g_x * q * self.dx
        out = [res["b"], res["c"], r_eq]
        if self._ld:  # liquid presence, with the symmetric guard for S_l > 1/2
            g_y = ufl.min_value(1.0 - self.s, (self.y_eq - self.yv) / dis.y_ref)
            g_y = ufl.conditional(ufl.lt(self.s, 0.5), (self.y_eq - self.yv) / dis.y_ref, g_y)
            out.append(g_y * q * self.dx)
        if th is not None:
            out.append(r_e)
        return out

    # ======================================================================= MPFA
    def _setup_mpfa(self, facet_tags: Any) -> None:
        """Transmissibilities per phase (the Dirichlet facets depend on the phase), gravity
        terms, the signed incidence and the global indices of the flow unknowns. In parallel
        the mesh must ghost all vertex neighbours (``mpfa.vertex_ghost_partitioner``)."""
        from mpi4py import MPI

        gdim = self.msh.geometry.dim
        geo = self._geo
        dof = self._dof_of_cell
        xc = self.xc.x.array.reshape(-1, gdim)[dof]  # indexed by cell
        n_c = xc.shape[0]
        fs = self.faults
        # extended cell graph: matrix cells, then fault cells
        xe = xc if fs is None else np.vstack([xc, fs.centre])
        self._xe = xe
        n_e = xe.shape[0]
        self._n_ext = n_e
        self._diff_w: dict[str, Any] | None = None
        self._cond_w: dict[str, Any] | None = None
        eye = np.broadcast_to(np.eye(gdim), self._k_cell.shape).copy()
        phases = ["l"] + (["g"] if self.n_phases == 2 else [])
        for ph in phases:
            entries = [e for e in self._bnd_consts if e.get("phase") == ph]
            dirichlet = np.zeros(geo["n_f"], dtype=bool)
            owner = -np.ones(geo["n_f"], dtype=np.int64)
            # every fault boundary in the same order for all operators (−1: not this phase)
            fbnd: list[tuple[FaultStateBoundary, int]] = []
            for b in self.boundaries:
                if isinstance(b, FaultStateBoundary):
                    js = [j for j, e in enumerate(entries) if e["bc"] is b]
                    fbnd.append((b, js[0] if js else -1))
            for j, e in enumerate(entries):
                if isinstance(e["bc"], FaultStateBoundary):
                    continue
                if facet_tags is None:
                    raise ValueError("boundary conditions need facet_tags")
                fac = self._facets_on_all_ranks(facet_tags.find(e["bc"].tag))
                dirichlet[fac] = True
                owner[fac] = j
            build = mpfa_transmissibility if self.flux_scheme == "mpfa" else tpfa_transmissibility
            op: MPFATransmissibility = build(self.msh, xc, self._k_cell, dirichlet, geo)
            col_entry = owner[op.dirichlet_facets]
            ext: dict[str, Any] | None = None
            if fs is not None:
                op, ext = fs.extend(op, "darcy", xc, self._k_cell, fbnd)
                col_entry = np.concatenate([col_entry, ext["entry"]])
            grav = op.T @ (xe @ self.g) + op.Tb @ (op.centre[op.dirichlet_facets] @ self.g)
            interior = np.zeros(op.cells.shape[0], dtype=bool)
            for j, e in enumerate(entries):
                if getattr(e["bc"], "mobility", "upwind") == "interior":
                    interior[op.dirichlet_facets[col_entry == j]] = True
            self._mpfa[ph] = {
                "op": op,
                "G": grav,
                "entries": entries,
                "col_entry": col_entry,
                "div": divergence(op, n_e),
                "interior": interior,
                "fault": ext,
                "dirichlet": dirichlet,
                "fbnd": fbnd,
            }
            if ph == "l" and self.comp is not None:
                # geometric operator (K = I) for the dissolved-gas diffusion, same Dirichlet facets
                self._diff_op = build(self.msh, xc, eye, dirichlet, geo)
                if fs is not None:
                    self._diff_op, self._diff_w = fs.extend(self._diff_op, "geo", xc, eye, fbnd)
        if fs is not None:
            rows = {d["op"].cells.shape[0] for d in self._mpfa.values()}
            rows.add(self._diff_op.cells.shape[0])
            if len(rows) != 1:
                raise RuntimeError("extended operators with different rows")
        # evaporation facets: boundary facets of the matrix with their cell and measure
        self._evap: list[tuple[Any, np.ndarray, np.ndarray, np.ndarray]] = []
        evb = [b for b in self.boundaries if isinstance(b, EvaporationBoundary)]
        if evb:
            if self.comp is None or not self.comp.gas_molar_mass > 0.0:
                raise ValueError("EvaporationBoundary needs Dissolution with gas_molar_mass > 0")
            if facet_tags is None:
                raise ValueError("EvaporationBoundary needs facet_tags")
            op = self._diff_op
            for b in evb:
                f = np.asarray(facet_tags.find(b.tag), dtype=np.int64)
                f = f[(f < op.cells.shape[0])]
                f = f[op.cells[f, 1] < 0]  # boundary facets only
                self._evap.append((b, f, op.cells[f, 0].copy(), op.area[f].copy()))
        if self.therm is not None:
            # conduction: geometric operator with every StateBoundary as a temperature condition;
            # other boundaries are adiabatic
            bcs = [b for b in self.boundaries if isinstance(b, StateBoundary | FaultStateBoundary)]
            dirichlet = np.zeros(geo["n_f"], dtype=bool)
            owner = -np.ones(geo["n_f"], dtype=np.int64)
            cbnd: list[tuple[FaultStateBoundary, int]] = []
            for j, b in enumerate(bcs):
                if isinstance(b, FaultStateBoundary):
                    cbnd.append((b, j))
                    continue
                if facet_tags is None:
                    raise ValueError("boundary conditions need facet_tags")
                fac = self._facets_on_all_ranks(facet_tags.find(b.tag))
                dirichlet[fac] = True
                owner[fac] = j
            build = mpfa_transmissibility if self.conduction_scheme == "mpfa" else tpfa_transmissibility
            cop = build(self.msh, xc, eye, dirichlet, geo)
            col = owner[cop.dirichlet_facets]
            if fs is not None:
                cop, self._cond_w = fs.extend(cop, "geo", xc, eye, cbnd, scheme=self.conduction_scheme)
                col = np.concatenate([col, self._cond_w["entry"]])
            self._cond = {
                "op": cop,
                "bcs": bcs,
                "col": col,
                "div": divergence(cop, n_e),
            }
        # permutation cell -> DG0 dof
        self._perm = sp.csr_matrix((np.ones(n_c), (dof, np.arange(n_c))), shape=(n_c, n_c))
        # global indices of the flow unknowns in the monolithic block matrix: on every rank the
        # owned dofs of the blocks are numbered contiguously, block after block
        comm = self.msh.comm
        im = self.V0.dofmap.index_map
        n0 = im.size_local
        nu = 0 if self.u is None else self.Vu.dofmap.index_map.size_local * self.Vu.dofmap.bs
        nb = self.n_fields
        imf = None if fs is None else fs.Q.dofmap.index_map
        nf0 = 0 if imf is None else imf.size_local
        sizes = comm.allgather((n0, nf0, nu))
        n_jump = 0 if self.fmech is None else len(self.fmech.faults)
        # per rank: matrix blocks, fault blocks, displacement, jump blocks (DOLFINx layout)
        starts = np.cumsum([0] + [(a + f) * nb + b * (1 + n_jump) for a, f, b in sizes])

        def block_indices(imap: Any, k_of: int, base_of: Callable[[int], int]) -> np.ndarray:
            n_own = imap.size_local
            gh = np.asarray(imap.ghosts, dtype=np.int64)
            own = np.asarray(imap.owners, dtype=np.int64)
            dst = np.cumsum([0] + [sz[k_of] for sz in sizes])
            out = np.zeros((nb, n_own + gh.size), dtype=np.int64)
            for i in range(nb):
                first = starts[comm.rank] + base_of(comm.rank) + i * n_own
                out[i, :n_own] = first + np.arange(n_own)
                if gh.size:
                    n_ow = np.array([sizes[q][k_of] for q in own], dtype=np.int64)
                    base = np.array([base_of(int(q)) for q in own], dtype=np.int64)
                    out[i, n_own:] = starts[own] + base + i * n_ow + (gh - dst[own])
            return out

        gidx = block_indices(im, 0, lambda q: 0)
        self._gidx = gidx
        # global index of every (block, extended cell) and the owned extended cells
        gext = gidx[:, dof]
        owned = dof < n0
        if fs is not None:
            assert imf is not None
            gf = block_indices(imf, 1, lambda q: sizes[q][0] * nb)
            gext = np.hstack([gext, gf[:, fs.dof]])
            owned = np.concatenate([owned, fs.dof < nf0])
        self._gext = gext
        self._owned_ext = owned
        # global indices of the jump dofs (local blocked dof → global)
        self._guJ: list[np.ndarray] = []
        if self.fmech is not None:
            for k, mf in enumerate(self.fmech.faults):
                imu = mf.V.dofmap.index_map
                bsu = mf.V.dofmap.index_map_bs
                n_own = imu.size_local
                if n_own * bsu != nu:
                    raise RuntimeError("jump and displacement spaces differ in size")
                gh = np.asarray(imu.ghosts, dtype=np.int64)
                own_r = np.asarray(imu.owners, dtype=np.int64)
                ub = np.cumsum([0] + [sz[2] // bsu for sz in sizes])  # owned blocks per rank

                def base(q: int, k: int = k) -> int:
                    return int(starts[q] + (sizes[q][0] + sizes[q][1]) * nb + sizes[q][2] * (1 + k))

                gl = np.zeros((n_own + gh.size) * bsu, dtype=np.int64)
                blk = np.arange(n_own)
                for c in range(bsu):
                    gl[blk * bsu + c] = base(comm.rank) + blk * bsu + c
                    if gh.size:
                        loc = gh - ub[own_r]
                        bq = np.array([base(int(q)) for q in own_r], dtype=np.int64)
                        gl[(n_own + np.arange(gh.size)) * bsu + c] = bq + loc * bsu + c
                self._guJ.append(gl)
        if comm.size > 1:
            # the vertex-neighbour ghost layer: every vertex of an owned cell must see the same
            # number of cells on every rank that holds it
            counts = np.array([len(geo["v2c"].links(v)) for v in range(geo["n_v"])])
            vim = self.msh.topology.index_map(0)
            gv = vim.local_to_global(np.arange(geo["n_v"], dtype=np.int32))
            own_v = np.unique(
                np.concatenate(
                    [np.zeros(0, dtype=np.int64)]
                    + [geo["c2v"].links(c) for c in range(geo["n_owned_cells"])]
                )
            ).astype(np.int64)
            local = dict(zip(gv[own_v].tolist(), counts[own_v].tolist(), strict=True))
            ref: dict[int, int] = {}
            for d in comm.allgather(local):
                for key, val in d.items():
                    ref[key] = max(ref.get(key, 0), val)
            bad = sum(1 for v in own_v if counts[v] < ref[int(gv[v])])
            if comm.allreduce(bad, op=MPI.SUM):
                raise ValueError(
                    "flux_scheme='mpfa' in parallel needs the vertex-neighbour ghost layer: "
                    "create the mesh with mpfa.vertex_ghost_partitioner()"
                )

    def _facets_on_all_ranks(self, facets: np.ndarray) -> np.ndarray:
        """Local facets marked on any rank that holds them. Boundary facets of ghost cells are
        not tagged by ``locate_entities_boundary`` on the ghosting rank, but the interaction
        regions of owned cells need them; the marks are summed on the owners and
        sent back to every ghost copy."""
        from dolfinx import la

        if self.msh.comm.size == 1:
            return np.asarray(facets)
        fdim = self.msh.topology.dim - 1
        imap = self.msh.topology.index_map(fdim)
        vec = la.vector(imap, 1)
        vec.array[:] = 0.0
        vec.array[np.asarray(facets, dtype=np.int64)] = 1.0
        vec.scatter_reverse(la.InsertMode.add)
        vec.scatter_forward()
        return np.flatnonzero(vec.array > 0.0)

    def _mpfa_phase_state(self, ph: str) -> dict[str, np.ndarray]:
        """Cell-indexed phase pressure, density, mobility and their derivatives with respect
        to p_l and S_g at the current iterate (bridges evaluated by update_properties)."""
        dof = self._dof_of_cell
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
        if ph != "l" and getattr(self, "_gy", None) is not None:  # gas at Y
            rho, drho, drho_t, drho_y = self._gy.arrays("rho", dof)
            mu, dmu, dmu_t, dmu_y = self._gy.arrays("mu", dof)
        mob = rho * kr / mu
        dmob_dpa = kr * (drho * mu - rho * dmu) / mu**2
        if self.therm is None:  # T is not an unknown (the bridges see a constant)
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
        if self._ld:
            out["drho_dy"] = drho_y
            out["dmob_dy"] = kr * (drho_y * mu - rho * dmu_y) / mu**2
        if self.faults is not None:  # extended graph: fault cells after the matrix cells
            fst = self.faults.phase_state(ph, self.therm is not None)
            out = {k: np.concatenate([v, fst[k]]) for k, v in out.items()}
        return out

    def _facet_open(self, op: Any, data: dict[str, Any]) -> np.ndarray | None:
        """Opening factor per facet row of ``op`` (1 on interior facets and on boundaries
        without ``open``); None when no boundary has an opening switch."""
        if not self._has_open:
            return None
        of = np.ones(op.cells.shape[0])
        for j, e in enumerate(data["entries"]):
            if "open" in e:
                of[op.dirichlet_facets[data["col_entry"] == j]] = e["open"]
        return of

    def _mpfa_boundary_states(self, ph: str, data: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
        """Phase pressure and mobility of the prescribed state at every Dirichlet facet."""
        ents = data["entries"]
        cols = data["col_entry"]
        pb = np.array([float(ents[j]["p"].value) for j in cols])
        mob = np.array([float(ents[j]["mob"].value) for j in cols])
        op: MPFATransmissibility = data["op"]
        t = float(np.asarray(self.t_src.value))
        tk = np.array([self.T])
        for j, e in enumerate(ents):
            b = e["bc"]
            if b.field is None:
                continue
            sel = np.flatnonzero(cols == j)
            if sel.size == 0:
                continue
            pl, sg = b.field(op.centre[op.dirichlet_facets[sel]], t)
            pl, sg = np.asarray(pl, dtype=float), np.asarray(sg, dtype=float)
            reg = self.regions[b.region]
            sl = 1.0 - sg
            pc = reg.law.capillary_pressure(sl)[0] if reg.capillarity else np.zeros_like(sl)
            if ph == "l":
                pa, fluid, kr = pl, self.liquid, reg.law.relperm_liquid(sl)[0]
            else:
                assert self.gas is not None
                pa, fluid, kr = pl + pc, self.gas, reg.law.relperm_gas(sl)[0]
            tt = np.full(pa.size, tk[0])
            rho = fluid.density.evaluate(pa, tt).value
            mu = fluid.viscosity.evaluate(pa, tt).value
            pb[sel] = pa - self.p_ref  # potentials relative to p_ref
            mob[sel] = rho * kr / mu
        return pb, mob

    def _mpfa_assemble(
        self, jacobian: bool
    ) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], sp.csr_matrix | None]:
        """MPFA phase mass fluxes: residual per phase (DG0-dof indexed, outflow positive), the
        boundary outflow per phase [kg/s], and the Jacobian of the flux terms with respect to
        (p_l, S_g) in the layout [phase rows] × [p_l, S_g columns] (DG0 dofs)."""
        n_c = self._k_cell.shape[0]
        res: dict[str, np.ndarray] = {}
        outflow: dict[str, np.ndarray] = {}
        blocks: dict[tuple[int, int], sp.csr_matrix] = {}
        for i, (ph, data) in enumerate(self._mpfa.items()):
            st = self._mpfa_phase_state(ph)
            op: MPFATransmissibility = data["op"]
            c0 = op.cells[:, 0]
            inner = op.cells[:, 1] >= 0
            c1 = np.where(inner, op.cells[:, 1], c0)
            pb, mob_d = self._mpfa_boundary_states(ph, data)
            mob_b = np.zeros(op.cells.shape[0])
            mob_b[op.dirichlet_facets] = mob_d
            w0 = np.where(inner, 0.5, 1.0)
            w1 = np.where(inner, 0.5, 0.0)
            rho_f = w0 * st["rho"][c0] + w1 * st["rho"][c1]
            flux = op.T @ st["pa"] + op.Tb @ pb - rho_f * data["G"]
            # upwind side; facets with mobility="interior" always take the cell
            pos = (flux > 0.0) | data["interior"]
            mob_up = np.where(pos, st["mob"][c0], np.where(inner, st["mob"][c1], mob_b))
            m = mob_up * flux
            res[ph] = self._perm @ (data["div"] @ m)
            owned_c0 = c0 < self.msh.topology.index_map(self.msh.topology.dim).size_local
            outflow[ph] = np.where(inner | ~owned_c0, 0.0, m)
            if not jacobian:
                continue
            nf_ = op.cells.shape[0]
            frows = np.arange(nf_)
            up = np.where(pos, c0, c1)
            up_is_cell = pos | inner
            for jv, var in enumerate(("p", "s")[: self.n_phases]):
                dpa = np.ones(n_c) if var == "p" else st["dpa_ds"]
                drho = st["drho_dp"] if var == "p" else st["drho_ds"]
                dmob = st["dmob_dp"] if var == "p" else st["dmob_ds"]
                rho_j = sp.csr_matrix(
                    (
                        np.concatenate([w0 * drho[c0], (w1 * drho[c1])[inner]]),
                        (np.concatenate([frows, frows[inner]]), np.concatenate([c0, c1[inner]])),
                    ),
                    shape=(nf_, n_c),
                )
                dflux = op.T @ sp.diags(dpa) - sp.diags(data["G"]) @ rho_j
                up_j = sp.csr_matrix(
                    (dmob[up][up_is_cell], (frows[up_is_cell], up[up_is_cell])), shape=(nf_, n_c)
                )
                dm = sp.diags(mob_up) @ dflux + sp.diags(flux) @ up_j
                blocks[(i, jv)] = (self._perm @ (data["div"] @ dm) @ self._perm.T).tocsr()
        jac = None
        if jacobian:
            nb = self.n_phases
            jac = sp.bmat([[blocks[(i, j)] for j in range(nb)] for i in range(nb)], format="csr")
        return res, outflow, jac

    def _comp_phase_terms(self, ph: str, data: dict[str, Any]) -> dict[str, Any]:
        """Phase potential flux and the carried coefficients q_k = (ρ_α k_rα/μ_α) c_k of the
        flux rows k: components (c_k the mass fraction X_α^κ) and, in thermal mode, energy
        (c_E = h_α). Cell values with derivatives in (p_l, S_g, X, T); boundary values from the
        prescribed state."""
        dof = self._dof_of_cell
        st = self._mpfa_phase_state(ph)
        op: MPFATransmissibility = data["op"]
        c0 = op.cells[:, 0]
        inner = op.cells[:, 1] >= 0
        c1 = np.where(inner, op.cells[:, 1], c0)
        pb, mob_d = self._mpfa_boundary_states(ph, data)
        w0 = np.where(inner, 0.5, 1.0)
        w1 = np.where(inner, 0.5, 0.0)
        rho_f = w0 * st["rho"][c0] + w1 * st["rho"][c1]
        flux = op.T @ st["pa"] + op.Tb @ pb - rho_f * data["G"]
        of = self._facet_open(op, data)
        if of is not None:  # closed or partly open boundary facets
            flux = of * flux
        n_c = st["pa"].size
        zero = np.zeros(n_c)
        one = np.ones(n_c)

        def ent(bridge: Any, key: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            e = bridge._entries[key]
            v = (e.value.x.array[dof], e.dp.x.array[dof], e.dT.x.array[dof])
            if self.faults is None:
                return v
            fv_ = self.faults.entry("l" if bridge is self._bl else "g", key)
            return tuple(np.concatenate([a, b]) for a, b in zip(v, fv_, strict=True))  # type: ignore[return-value]

        # carried fractions: (value, d/dp_l, d/dS_g, d/dX, d/dT)
        fr: dict[str, tuple[np.ndarray, ...]]
        if ph == "l":
            xl = self._ext_x()
            aw = 1.0 - self.comp.salt_mass_fraction  # water share of the CO2-free brine (S-A)
            fr = {"b": (aw * (1.0 - xl), zero, zero, -aw * one, zero), "c": (xl, zero, zero, one, zero)}
            if self.therm is not None:
                hw, hwp, hwt = ent(self._bl, "h_w")
                g, gp, gt = ent(self._bl, "h_gc_l")
                d, dp_, dt_ = ent(self._bl, "dh_sol")
                hc = g + d
                fr["E"] = (
                    (1.0 - xl) * hw + xl * hc,
                    (1.0 - xl) * hwp + xl * (gp + dp_),
                    zero,
                    hc - hw,
                    (1.0 - xl) * hwt + xl * (gt + dt_),
                )
        else:
            y, dy, dyt = ent(self._bg, "y_w")  # dY/dp_g, dY/dT
            dpc = st["dpa_ds"]
            dys = dy * dpc
            if self._ld:  # Y is an unknown: no dependence on p_g or T through Y_eq
                y = self._ext_y()
                dy, dyt, dys = zero, zero, zero
            elif self.comp.kelvin:  # Kelvin-corrected Y_eq with its p_l, S_g, T columns
                y, dy, dys, dyt = self._kelvin_cells()
            fr = {
                "b": (y, dy, dys, zero, dyt),
                "c": (1.0 - y, -dy, -dys, zero, -dyt),
            }
            if self.therm is not None:
                g, gp, gt = ent(self._bg, "h_gc")
                hv, hvp, hvt = ent(self._bg, "h_v")
                hp = (1.0 - y) * gp + y * hvp + dy * (hv - g)
                if self.comp.kelvin and not self._ld:
                    hs = ((1.0 - y) * gp + y * hvp) * dpc + dys * (hv - g)
                else:  # the previous expression, unchanged (SC-2: bitwise identical when off)
                    hs = hp * dpc
                ht = (1.0 - y) * gt + y * hvt + dyt * (hv - g)
                fr["E"] = ((1.0 - y) * g + y * hv, hp, hs, zero, ht)
        # d(carried fraction)/dY: gas phase with liquid disappearance only
        fry: dict[str, np.ndarray] = {k: zero for k in fr}
        if self._ld and ph != "l":
            fry = {"b": one, "c": -one}
            if self.therm is not None:
                fry["E"] = hv - g
        q: dict[str, dict[str, np.ndarray]] = {}
        for k, (cv, cp, cs, cx, ct) in fr.items():
            q[k] = {
                "v": st["mob"] * cv,
                "p": st["dmob_dp"] * cv + st["mob"] * cp,
                "s": st["dmob_ds"] * cv + st["mob"] * cs,
                "x": st["mob"] * cx,
                "T": st["dmob_dT"] * cv + st["mob"] * ct,
            }
            if self._ld:
                q[k]["y"] = st["mob"] * fry[k] + st["dmob_dy"] * cv
        # boundary inflow: the carried fractions of the prescribed state (_boundary_state)
        nf_ = op.cells.shape[0]
        cb = {k: np.zeros(nf_) for k in fr}
        for j, e in enumerate(data["entries"]):
            sel = op.dirichlet_facets[data["col_entry"] == j]
            for k in fr:
                cb[k][sel] = e["frac"][k]
        mob_b = np.zeros(nf_)
        mob_b[op.dirichlet_facets] = mob_d
        qb = {k: mob_b * cb[k] for k in fr}
        return {"st": st, "flux": flux, "c0": c0, "c1": c1, "inner": inner, "q": q, "qb": qb,
                "w0": w0, "w1": w1, "open": of}  # fmt: skip

    def _y_eq_array(self, owner: Any) -> np.ndarray:
        """Equilibrium water fraction of the gas on all local cells of ``owner`` (the matrix
        model or its fault model): the bridge value, Kelvin-corrected when enabled."""
        y = owner._bg._entries["y_w"].value.x.array
        if not self.comp.kelvin:
            return y.copy()
        from geosimux.coupling.kelvin import kelvin_value

        pc = owner._sat["pc"][0].x.array
        rho = owner._bl._entries["rho_l"].value.x.array
        t = owner.Tf.x.array if self.therm is not None else np.full_like(y, self.T)
        return np.asarray(kelvin_value(y, pc, rho, t, self.comp.gas_molar_mass), dtype=float)

    def _kelvin_cells(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Kelvin-corrected Y_eq on the flux cell set (matrix cells, then fault cells) with its
        derivatives in p_l, S_g and T."""
        from geosimux.coupling.kelvin import kelvin_cells

        dof = self._dof_of_cell
        eg, el = self._bg._entries["y_w"], self._bl._entries["rho_l"]
        x, xp, xt = (a.x.array[dof] for a in (eg.value, eg.dp, eg.dT))
        rho, rp, rt = (a.x.array[dof] for a in (el.value, el.dp, el.dT))
        pc, dpc = (f.x.array[dof] for f in self._sat["pc"])
        if self.faults is not None:  # fault cells follow the matrix cells (as in ``ent``)
            fs = self.faults
            fx, fr_ = fs.entry("g", "y_w"), fs.entry("l", "rho_l")
            fpc, fdpc = (f.x.array[fs.dof] for f in fs._sat["pc"])
            x, xp, xt = (np.concatenate([a, b]) for a, b in zip((x, xp, xt), fx, strict=True))
            rho, rp, rt = (np.concatenate([a, b]) for a, b in zip((rho, rp, rt), fr_, strict=True))
            pc, dpc = np.concatenate([pc, fpc]), np.concatenate([dpc, fdpc])
        if self.therm is not None:
            t = self._ext_cells(self.Tf.x.array[dof], self._fault_array("Tf"))
        else:
            t = np.full_like(x, self.T)
            rt = np.zeros_like(x)
            xt = np.zeros_like(x)
        return kelvin_cells(x, xp, xt, pc, dpc, rho, rp, rt, t, self.comp.gas_molar_mass)

    def _ext_y(self) -> np.ndarray:
        """Gas water fraction Y on the extended cells (matrix, then fault cells)."""
        yv = self.yv.x.array[self._dof_of_cell]
        if self.faults is None:
            return yv
        return np.concatenate([yv, self.faults.yv.x.array[self.faults.dof]])

    def _ext_x(self) -> np.ndarray:
        """X per extended cell (matrix cells, then fault cells)."""
        xl = self.x.x.array[self._dof_of_cell]
        if self.faults is None:
            return xl
        return np.concatenate([xl, self.faults.x.x.array[self.faults.dof]])

    def _ext_cells(self, matrix: np.ndarray, fault: np.ndarray) -> np.ndarray:
        return matrix if self.faults is None else np.concatenate([matrix, fault])

    @staticmethod
    def _face_matrix(
        c0: np.ndarray, c1: np.ndarray, inner: np.ndarray, a0: np.ndarray, a1: np.ndarray, n_c: int
    ) -> sp.csr_matrix:
        """Facet × cell matrix with a0 at (f, c0_f) and, for interior facets, a1 at (f, c1_f)."""
        nf_ = c0.size
        frows = np.arange(nf_)
        return sp.csr_matrix(
            (
                np.concatenate([a0, a1[inner]]),
                (np.concatenate([frows, frows[inner]]), np.concatenate([c0, c1[inner]])),
            ),
            shape=(nf_, n_c),
        )

    def _comp_assemble(
        self, jacobian: bool
    ) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], sp.csr_matrix | None]:
        """Facet fluxes of the compositional (and thermal) mode: component mass fluxes
        (advection by both phases + dissolved-gas diffusion) and, in thermal mode, the energy
        flux (advected enthalpy, diffusion enthalpy, conduction). Returns the residual rows
        (DG0 dofs, outflow positive), the boundary outflow per row and the Jacobian of the flux
        terms in [b, c, eq, (E)] rows × [p_l, S_g, X, (T)] columns."""
        assert self.comp is not None
        dof = self._dof_of_cell
        n_c = self._n_ext  # extended cells (matrix, then fault cells)
        own = self._owned_ext
        fs = self.faults
        thermal = self.therm is not None
        rows = ["b", "c"] + (["E"] if thermal else [])
        row_idx = {"b": 0, "c": 1, "E": self._iT}
        variables = ["p", "s", "x"] + (["y"] if self._ld else []) + (["T"] if thermal else [])
        res = {k: np.zeros(n_c) for k in rows}
        outflow: dict[str, np.ndarray] = {}
        jb: dict[tuple[int, int], Any] = {}

        def add_out(k: str, v: np.ndarray) -> None:
            outflow[k] = v if k not in outflow else outflow[k] + v

        def add_jac(i: int, j: int, blk: Any) -> None:
            jb[(i, j)] = blk if (i, j) not in jb else jb[(i, j)] + blk

        # per-row fluxes by mechanism, when requested (fault budget)
        col: dict[str, dict[str, np.ndarray]] | None = getattr(self, "_collect", None)
        # derivatives of the flux rows with respect to the fault apertures ā
        jac_a: dict[int, Any] = {}
        mech_faults = jacobian and self.fmech is not None

        for ph, data in self._mpfa.items():
            tr = self._comp_phase_terms(ph, data)
            op: MPFATransmissibility = data["op"]
            st, flux, c0, c1, inner = tr["st"], tr["flux"], tr["c0"], tr["c1"], tr["inner"]
            pos = (flux > 0.0) | data["interior"]  # mobility="interior": always the cell
            rec = getattr(self, "_upwind_record", None)
            if rec is not None and ph not in rec:  # directions of the step's first iterate
                rec[ph] = pos.copy()
            fz = getattr(self, "_upwind_frozen", None)
            if fz is not None and ph in fz:  # NewtonSettings.freeze_upwind_after
                self._upwind_flips[ph] = int(np.count_nonzero(fz[ph] != pos))
                pos = fz[ph]
            up = np.where(pos, c0, c1)
            up_cell = pos | inner
            nf_ = flux.size
            frows = np.arange(nf_)
            dflux = {}
            if jacobian:
                for var in ("p", "s") + (("y",) if self._ld else ()) + (("T",) if thermal else ()):
                    drho = st["drho_d" + var]
                    rho_j = self._face_matrix(c0, c1, inner, tr["w0"] * drho[c0],
                                              tr["w1"] * drho[c1], n_c)  # fmt: skip
                    dflux[var] = -(sp.diags(data["G"]) @ rho_j)
                    if var not in ("T", "y"):
                        dpa = np.ones(n_c) if var == "p" else st["dpa_ds"]
                        dflux[var] = dflux[var] + op.T @ sp.diags(dpa)
                    if tr["open"] is not None:
                        dflux[var] = sp.diags(tr["open"]) @ dflux[var]
            dflux_da = None
            if mech_faults:
                fdat = data["fault"]
                rr = fdat["recipe"]["row"]
                Tr = fdat["T"]
                dphi = np.where(Tr > 0.0, flux[rr] / np.where(Tr > 0.0, Tr, 1.0), 0.0)
                P = sp.csr_matrix(
                    (np.ones(rr.size), (rr, np.arange(rr.size))), shape=(nf_, rr.size)
                )
                dflux_da = P @ (sp.diags(dphi) @ fdat["dT"])  # the scaled flux carries the opening
            for k in rows:
                qd = tr["q"][k]
                q_up = np.where(pos, qd["v"][c0], np.where(inner, qd["v"][c1], tr["qb"][k]))
                mflux = q_up * flux
                res[k] += data["div"] @ mflux
                if dflux_da is not None:
                    blk_a = data["div"] @ (sp.diags(q_up) @ dflux_da)
                    ik = row_idx[k]
                    jac_a[ik] = blk_a if ik not in jac_a else jac_a[ik] + blk_a
                add_out(k, np.where(inner | ~own[c0], 0.0, mflux))
                if col is not None:
                    col.setdefault("adv_" + ph, {"cells": op.cells.copy()})[k] = mflux.copy()
                if not jacobian:
                    continue
                for jv, var in enumerate(variables):
                    upj = sp.csr_matrix(
                        (qd[var][up][up_cell], (frows[up_cell], up[up_cell])), shape=(nf_, n_c)
                    )
                    dm = sp.diags(flux) @ upj
                    if var in dflux:
                        dm = dm + sp.diags(q_up) @ dflux[var]
                    add_jac(row_idx[k], jv, data["div"] @ dm)
        phi = (self.phi_n if self.mech is not None else self.phi).x.array[dof]
        sl = 1.0 - self.s.x.array[dof]
        if fs is not None:
            phi = np.concatenate([phi, fs.phi.x.array[fs.dof]])
            sl = np.concatenate([sl, 1.0 - fs.s.x.array[fs.dof]])
        t_now = float(np.asarray(self.t_src.value))
        # dissolved-gas diffusion in the liquid (and its enthalpy h_l^c − h_w in thermal mode)
        dis = self.comp
        if dis.diffusivity > 0.0:
            op = self._diff_op
            st = self._mpfa_phase_state("l")
            xl = self._ext_x()
            cd = dis.tortuosity * dis.diffusivity
            coef = st["rho"] * phi * sl * cd
            dcoef = {
                "p": st["drho_dp"] * phi * sl * cd,
                "s": -st["rho"] * phi * cd,
                "T": st["drho_dT"] * phi * sl * cd,
            }
            c0 = op.cells[:, 0]
            inner = op.cells[:, 1] >= 0
            c1 = np.where(inner, op.cells[:, 1], c0)
            a0, a1 = coef[c0], coef[c1]
            hm, dh0, dh1 = self._weighted_means(a0, a1, inner, self._diff_w)
            data_l = self._mpfa["l"]
            xb = np.zeros(op.dirichlet_facets.size)
            for j, e in enumerate(data_l["entries"]):
                xb[data_l["col_entry"] == j] = _value(e["bc"].x_l, t_now)
            gx = op.T @ xl + op.Tb @ xb
            of_d = self._facet_open(op, data_l)
            if of_d is not None:  # no diffusion through a closed boundary
                gx = of_d * gx
            jflux = hm * gx
            if col is not None:
                col["diff"] = {"cells": op.cells.copy(), "c": jflux.copy(),
                               "b": -jflux * (1.0 - dis.salt_mass_fraction)}  # fmt: skip
            dv = divergence(op, n_c)
            aw = 1.0 - dis.salt_mass_fraction  # the counter-diffusing brine carries water share aw (S-A)
            res["c"] += dv @ jflux
            res["b"] -= aw * (dv @ jflux)
            ob = np.where(inner | ~own[c0], 0.0, jflux)
            add_out("c", ob)
            add_out("b", -aw * ob)
            djf: dict[str, Any] = {}
            if jacobian:
                for var in ("p", "s") + (("T",) if thermal else ()):
                    dh = self._face_matrix(c0, c1, inner, dh0 * dcoef[var][c0],
                                           dh1 * dcoef[var][c1], n_c)  # fmt: skip
                    djf[var] = sp.diags(gx) @ dh
                djf["x"] = sp.diags(hm) @ op.T
                if of_d is not None:
                    djf["x"] = sp.diags(of_d) @ djf["x"]
                for var, blk0 in djf.items():
                    blk = dv @ blk0
                    jv = variables.index(var)
                    add_jac(1, jv, blk)
                    add_jac(0, jv, -aw * blk)
            if thermal:
                e_ = self._bl._entries
                dhs = {
                    key: getattr(e_["h_gc_l"], a).x.array[dof]
                    + getattr(e_["dh_sol"], a).x.array[dof]
                    - getattr(e_["h_w"], a).x.array[dof]
                    for key, a in (("v", "value"), ("p", "dp"), ("T", "dT"))
                }
                if fs is not None:
                    fe = [fs.entry("l", k) for k in ("h_gc_l", "dh_sol", "h_w")]
                    for n_, key in enumerate(("v", "p", "T")):
                        dhs[key] = np.concatenate([dhs[key], fe[0][n_] + fe[1][n_] - fe[2][n_]])
                w0 = np.where(inner, 0.5, 1.0)
                w1 = np.where(inner, 0.5, 0.0)
                dh_f = w0 * dhs["v"][c0] + w1 * dhs["v"][c1]
                ef = dh_f * jflux
                if col is not None:
                    col["diff"]["E"] = ef.copy()
                res["E"] += dv @ ef
                add_out("E", np.where(inner | ~own[c0], 0.0, ef))
                if jacobian:
                    for var, blk0 in djf.items():
                        blk = sp.diags(dh_f) @ blk0
                        if var in ("p", "T"):
                            blk = blk + sp.diags(jflux) @ self._face_matrix(
                                c0, c1, inner, w0 * dhs[var][c0], w1 * dhs[var][c1], n_c
                            )
                        add_jac(self._iT, variables.index(var), dv @ blk)
        # vapour diffusion in the gas: j_v = −φ S_g τ_g ρ_g D_va ∇Y; the gas component
        # counter-diffuses; Y on state-boundary facets equals the adjacent cell (no exchange)
        if dis.vapour_diffusivity is not None:
            op = self._diff_op
            st = self._mpfa_phase_state("g")
            sgc = 1.0 - sl

            def gent(key: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
                e = self._bg._entries[key]
                v = (e.value.x.array[dof], e.dp.x.array[dof], e.dT.x.array[dof])
                if fs is None:
                    return v
                return tuple(np.concatenate([a, b]) for a, b in zip(v, fs.entry("g", key), strict=True))  # type: ignore[return-value]

            dva, dva_p, dva_t = gent("d_va")
            dpc = st["dpa_ds"]
            tau = dis.gas_tortuosity
            coef = st["rho"] * phi * sgc * tau * dva
            dcoef = {
                "p": (st["drho_dp"] * dva + st["rho"] * dva_p) * phi * sgc * tau,
                "s": st["rho"] * phi * tau * dva
                + (st["drho_ds"] * dva + st["rho"] * dva_p * dpc) * phi * sgc * tau,
                "T": (st["drho_dT"] * dva + st["rho"] * dva_t) * phi * sgc * tau,
            }
            if self._ld:
                y = self._ext_y()
                dyv: dict[str, np.ndarray] = {}
                dcoef["y"] = st["drho_dy"] * phi * sgc * tau * dva
            else:
                if self.comp.kelvin:
                    y, yp, ys, yt = self._kelvin_cells()
                else:
                    y, yp, yt = gent("y_w")
                    ys = yp * dpc
                dyv = {"p": yp, "s": ys, "T": yt}
            c0 = op.cells[:, 0]
            inner = op.cells[:, 1] >= 0
            c1 = np.where(inner, op.cells[:, 1], c0)
            hm, dh0, dh1 = self._weighted_means(coef[c0], coef[c1], inner, self._diff_w)
            nd = op.dirichlet_facets.size
            adj = sp.csr_matrix(
                (np.ones(nd), (np.arange(nd), op.cells[op.dirichlet_facets, 0])), shape=(nd, n_c)
            )
            a_y = (op.T + op.Tb @ adj).tocsr()  # Y_b = Y of the adjacent cell
            gy = a_y @ y
            jv = hm * gy
            if col is not None:
                col["vdiff"] = {"cells": op.cells.copy(), "b": jv.copy(), "c": -jv}
            dv = divergence(op, n_c)
            res["b"] += dv @ jv
            res["c"] -= dv @ jv
            ob = np.where(inner | ~own[c0], 0.0, jv)
            add_out("b", ob)
            add_out("c", -ob)
            djv: dict[str, Any] = {}
            if jacobian:
                for var in ("p", "s") + (("y",) if self._ld else ()) + (("T",) if thermal else ()):
                    dh = self._face_matrix(c0, c1, inner, dh0 * dcoef[var][c0],
                                           dh1 * dcoef[var][c1], n_c)  # fmt: skip
                    blk = sp.diags(gy) @ dh
                    if var in dyv:
                        blk = blk + sp.diags(hm) @ a_y @ sp.diags(dyv[var])
                    elif var == "y":
                        blk = blk + sp.diags(hm) @ a_y
                    djv[var] = blk
                for var, blk0 in djv.items():
                    blk = dv @ blk0
                    jx = variables.index(var)
                    add_jac(0, jx, blk)
                    add_jac(1, jx, -blk)
            if thermal:
                hv_, hvp, hvt = gent("h_v")
                hg_, hgp, hgt = gent("h_gc")
                dhs = {"v": hv_ - hg_, "p": hvp - hgp, "s": (hvp - hgp) * dpc, "T": hvt - hgt}
                w0 = np.where(inner, 0.5, 1.0)
                w1 = np.where(inner, 0.5, 0.0)
                dh_f = w0 * dhs["v"][c0] + w1 * dhs["v"][c1]
                ef = dh_f * jv
                if col is not None:
                    col["vdiff"]["E"] = ef.copy()
                res["E"] += dv @ ef
                add_out("E", np.where(inner | ~own[c0], 0.0, ef))
                if jacobian:
                    for var, blk0 in djv.items():
                        blk = sp.diags(dh_f) @ blk0
                        if var in ("p", "s", "T"):
                            blk = blk + sp.diags(jv) @ self._face_matrix(
                                c0, c1, inner, w0 * dhs[var][c0], w1 * dhs[var][c1], n_c
                            )
                        add_jac(self._iT, variables.index(var), dv @ blk)
        # evaporation to ventilated air on tagged facets: q_v = β (ρ_v,face − ρ_v,air)
        if getattr(self, "_evap", None):
            from geosimux.fluids.constants import GAS_CONSTANT, MOLAR_MASS
            from geosimux.fluids.equilibrium import water_vapour_pressure

            mw, mg, rg = MOLAR_MASS["H2O"], dis.gas_molar_mass, GAS_CONSTANT
            nm = dof.size
            pc_c, dpc_c = (f_.x.array[dof] for f_ in self._sat["pc"])
            pg = self.p.x.array[dof] + self.p_ref + pc_c
            tc = self.Tf.x.array[dof] if thermal else np.full(nm, self.T)
            zero_m = np.zeros(nm)
            if self._ld:
                yc = self.yv.x.array[dof]
                yp_, ys_, yt_ = zero_m, zero_m, zero_m
            elif dis.kelvin:
                yk = self._kelvin_cells()
                yc, yp_, ys_, yt_ = (a[:nm] for a in yk)
            else:
                ey = self._bg._entries["y_w"]
                yc, yp_ = ey.value.x.array[dof], ey.dp.x.array[dof]
                ys_, yt_ = yp_ * dpc_c, (ey.dT.x.array[dof] if thermal else zero_m)
            a_ = yc / mw
            b_ = (1.0 - yc) / mg
            ym = a_ / (a_ + b_)
            dym = (b_ / mw + a_ / mg) / (a_ + b_) ** 2
            k_ = mw / (rg * tc)
            rho_v = k_ * ym * pg
            d_rho = {"p": k_ * (ym + pg * dym * yp_), "s": k_ * (ym * dpc_c + pg * dym * ys_)}
            if self._ld:
                d_rho["y"] = k_ * pg * dym
            if thermal:
                d_rho["T"] = k_ * pg * dym * yt_ - rho_v / tc
                eh = self._bg._entries["h_v"]
                hv_c, hvt_c = eh.value.x.array[dof], eh.dT.x.array[dof]
            t_now_e = float(np.asarray(self.t_src.value))
            n_rows = self._diff_op.cells.shape[0]
            for b, f_, c_, area_ in self._evap:
                ta = _value(b.t_air, t_now_e)
                rho_air = _value(b.rh, t_now_e) * float(water_vapour_pressure(ta)) * mw / (rg * ta)
                w_ = np.where(own[c_], area_, 0.0)
                if getattr(b, "open", None) is not None:  # opening of the exchange
                    w_ = w_ * min(1.0, max(0.0, float(_value(b.open, t_now_e))))
                q_ = b.beta * (rho_v[c_] - rho_air)
                fl = w_ * q_
                np.add.at(res["b"], c_, fl)
                ob = np.zeros(n_rows)
                ob[f_] = fl
                add_out("b", ob)
                if jacobian:
                    for var, dr in d_rho.items():
                        blk = sp.csr_matrix((w_ * b.beta * dr[c_], (c_, c_)), shape=(n_c, n_c))
                        add_jac(0, variables.index(var), blk)
                if thermal:
                    ef = fl * hv_c[c_]
                    np.add.at(res["E"], c_, ef)
                    oe = np.zeros(n_rows)
                    oe[f_] = ef
                    add_out("E", oe)
                    if jacobian:
                        for var, dr in d_rho.items():
                            v_ = w_ * b.beta * dr[c_] * hv_c[c_]
                            if var == "T":
                                v_ = v_ + fl * hvt_c[c_]
                            add_jac(self._iT, variables.index(var), sp.csr_matrix((v_, (c_, c_)), shape=(n_c, n_c)))
        # heat conduction, Λ = (1 − φ) λ_s + φ (S_l λ_l + S_g λ_g), harmonic mean on facets
        if thermal:
            assert self.therm is not None
            th = self.therm
            cond = self._cond
            op = cond["op"]
            phm = phi[: dof.size]
            sg = self.s.x.array[dof]
            lam = (1.0 - phm) * self._lam_s + phm * ((1.0 - sg) * th.lambda_l + sg * th.lambda_g)
            dlam_ds = phm * (th.lambda_g - th.lambda_l)
            if fs is not None:
                lf, dlf = fs.conductivity()
                lam = np.concatenate([lam, lf])
                dlam_ds = np.concatenate([dlam_ds, dlf])
            c0 = op.cells[:, 0]
            inner = op.cells[:, 1] >= 0
            c1 = np.where(inner, op.cells[:, 1], c0)
            a0, a1 = lam[c0], lam[c1]
            hm, dh0, dh1 = self._weighted_means(a0, a1, inner, self._cond_w)
            tb = np.zeros(op.dirichlet_facets.size)
            for j, b in enumerate(cond["bcs"]):
                tb[cond["col"] == j] = self._boundary_temperature(b, t_now)
            tc = self._ext_cells(self.Tf.x.array[dof], self._fault_array("Tf"))
            gt = op.T @ tc + op.Tb @ tb
            qf = hm * gt
            if col is not None:
                col["cond"] = {"cells": op.cells.copy(), "E": qf.copy()}
            dv = cond["div"]
            res["E"] += dv @ qf
            add_out("E", np.where(inner | ~own[c0], 0.0, qf))
            if jacobian:
                dhs_ = self._face_matrix(c0, c1, inner, dh0 * dlam_ds[c0], dh1 * dlam_ds[c1], n_c)
                add_jac(self._iT, 1, dv @ (sp.diags(gt) @ dhs_))
                add_jac(self._iT, self._iT, dv @ (sp.diags(hm) @ op.T))
        # residual rows in DG0-dof order: matrix dofs, then fault dofs
        n_m = dof.size
        out_res = {}
        for k, v in res.items():
            out_res[k] = self._perm @ v[:n_m]
            if fs is not None:
                fr_ = np.zeros(fs.n)
                fr_[fs.dof] = v[n_m:]
                out_res[k] = np.concatenate([out_res[k], fr_])
        self._jac_a = jac_a
        jac = None
        if jacobian:
            # extended-cell order (rows and columns); global indices in self._gext
            nb = self.n_fields
            z = sp.csr_matrix((n_c, n_c))
            jac = sp.bmat(
                [[jb.get((i, j), z) for j in range(nb)] for i in range(nb)],
                format="csr",
            )
        return out_res, outflow, jac

    def _fault_array(self, name: str) -> np.ndarray:
        """Fault-cell values of a fault field (empty without faults)."""
        if self.faults is None:
            return np.zeros(0)
        return getattr(self.faults, name).x.array[self.faults.dof]

    def _weighted_means(
        self,
        a0: np.ndarray,
        a1: np.ndarray,
        inner: np.ndarray,
        w: dict[str, np.ndarray] | None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Facet coefficient: the harmonic mean on matrix connections and the series sum of the
        coefficient-weighted half-transmissibilities on fault connections."""
        hm, dh0, dh1 = _harmonic_mean(a0, a1, inner)
        if w is not None and np.any(w["weighted"]):
            m = w["weighted"]
            h, d0, d1 = weighted_series(a0[m], a1[m], w["t0"][m], w["t1"][m])
            hm, dh0, dh1 = hm.copy(), dh0.copy(), dh1.copy()
            hm[m], dh0[m], dh1[m] = h, d0, d1
        return hm, dh0, dh1

    def _boundary_temperature(self, b: StateBoundary, t: float) -> float:
        """Temperature of a prescribed state (default: the constructor ``temperature``)."""
        return self.T if b.temperature is None else _value(b.temperature, t)

    def assemble_residual(self) -> Any:
        """Residual vector (PETSc) of the current iterate, including the MPFA flux terms."""
        import dolfinx.fem.petsc as fp
        from petsc4py import PETSc

        b: Any = fp.assemble_vector(self.F_forms)
        b.ghostUpdate(addv=PETSc.InsertMode.ADD, mode=PETSc.ScatterMode.REVERSE)
        if self._np_flux:
            n0 = self.V0.dofmap.index_map.size_local
            arr = b.getArray()
            if self.comp is not None:
                res, _, _ = self._comp_assemble(jacobian=False)
                n_m = self._dof_of_cell.size
                fs = self.faults
                nf0 = 0 if fs is None else fs.n_own
                for k, i in (("b", 0), ("c", 1), ("E", self._iT)):
                    if k in res:
                        arr[i * n0 : (i + 1) * n0] += res[k][:n0]
                        if nf0:
                            off = n0 * self.n_fields + i * nf0
                            arr[off : off + nf0] += res[k][n_m : n_m + nf0]
            else:
                res, _, _ = self._mpfa_assemble(jacobian=False)
                for i, ph in enumerate(self._mpfa):
                    arr[i * n0 : (i + 1) * n0] += res[ph][:n0]
        return b

    def assemble_jacobian(self, with_bcs: bool = True) -> Any:
        """Jacobian matrix (PETSc) of the current iterate (``with_bcs=False``: without the
        displacement constraints, for Taylor tests). With MPFA the matrix is kept between calls
        (its pattern includes the vertex-neighbour stencil); do not destroy it."""
        import dolfinx.fem.petsc as fp
        from petsc4py import PETSc

        bcs = self._bcs if with_bcs else []
        if not self._np_flux:
            A = fp.assemble_matrix(self.J_forms, bcs=bcs)
            A.assemble()
            return A
        if self.comp is not None:
            _, _, jac = self._comp_assemble(jacobian=True)
        else:
            _, _, jac = self._mpfa_assemble(jacobian=True)
        assert jac is not None
        n0 = self.V0.dofmap.index_map.size_local
        jac = jac.tocsr()
        if self.comp is not None:
            # extended-cell layout (block · n_ext + cell) -> global
            nloc = self._n_ext
            flat = self._gext.reshape(-1).astype(PETSc.IntType)
            own_rows = np.flatnonzero(self._owned_ext)
        else:
            nloc = self._gidx.shape[1]
            # local block index (block · nloc + dof) -> global, in PETSc's integer type
            flat = self._gidx.reshape(-1).astype(PETSc.IntType)
            own_rows = np.arange(n0)
        # rows with facet fluxes (the equilibrium rows have none)
        flux_rows = list(range(self.n_phases)) if self.comp is None else [0, 1]
        if self.therm is not None:
            flux_rows.append(self._iT)  # energy row: last flow field (was the literal 3)
        fault_blocks: list[tuple[int, Any, Any]] = []
        if self.fmech is not None and self.comp is not None:
            # flux rows × jump dofs: (∂R/∂ā) B, B = ∂ā/∂u_J
            for i, blk_a in self._jac_a.items():
                for mf, gcol in zip(self.fmech.faults, self._guJ, strict=True):
                    fault_blocks.append((i, (blk_a @ mf.B).tocsr(), gcol))
        if self._A is None:
            self._A = self._preallocated_matrix(
                jac, nloc, flat, own_rows, flux_rows, fault_blocks, bcs
            )
        A = self._A
        A.zeroEntries()
        # in-place overload of the singledispatch function (the stub types only the first)
        cast(Any, fp.assemble_matrix)(A, self.J_forms, bcs)
        A.assemble(PETSc.Mat.AssemblyType.FLUSH)
        for i in flux_rows:
            for r in own_rows:  # owned rows only (ghost rows are incomplete)
                row = i * nloc + r
                lo, hi = jac.indptr[row], jac.indptr[row + 1]
                if hi > lo:
                    A.setValues(
                        int(flat[row]),
                        flat[jac.indices[lo:hi]],
                        jac.data[lo:hi],
                        addv=PETSc.InsertMode.ADD,
                    )
        for i, C, gcol in fault_blocks:
            for r in own_rows:
                lo, hi = C.indptr[r], C.indptr[r + 1]
                if hi > lo:
                    A.setValues(
                        int(self._gext[i, r]),
                        gcol[C.indices[lo:hi]].astype(PETSc.IntType),
                        C.data[lo:hi],
                        addv=PETSc.InsertMode.ADD,
                    )
        A.assemble()
        return A

    def _preallocated_matrix(
        self,
        jac: Any,
        nloc: int,
        flat: np.ndarray,
        own_rows: np.ndarray,
        flux_rows: list[int],
        fault_blocks: list[tuple[int, Any, Any]],
        bcs: Any,
    ) -> Any:
        """The Jacobian matrix with its full pattern allocated and inserted once.

        The pattern is the union of the finite-element pattern of ``J_forms`` and, for every
        flux row block, all unknown blocks of every cell coupled to the row's cell in ``jac``
        (made symmetric, so that a change of upwind direction adds no entry), plus the fault
        (∂R/∂ā) B blocks. Without it, the facet fluxes were inserted into a matrix allocated
        for the finite-element pattern only, and PETSc reallocated row by row: the first
        Newton iteration of the 2D B cases took 43 s of 102 s on a two-core machine, and hours on
        the refined and 3D meshes. New entries outside the pattern are still allowed.
        """
        import dolfinx.fem.petsc as fp
        from petsc4py import PETSc

        a0 = fp.create_matrix(self.J_forms)
        # the finite-element pattern: what the forms (and the constraints) actually insert
        cast(Any, fp.assemble_matrix)(a0, self.J_forms, bcs)
        a0.assemble()
        rs, re = a0.getOwnershipRange()
        ip0, ix0, _ = a0.getValuesCSR()
        rows_fe = rs + np.repeat(np.arange(re - rs), np.diff(ip0))
        parts_r = [rows_fe.astype(np.int64)]
        parts_c = [np.asarray(ix0, dtype=np.int64)]
        nblk = flat.size // nloc
        # cell graph of the flux couplings (local cell numbers), symmetric
        coo = jac.tocoo()
        rc, cc = coo.row % nloc, coo.col % nloc
        own = np.zeros(nloc, dtype=bool)
        own[own_rows] = True
        a = np.concatenate([rc, cc])
        b = np.concatenate([cc, rc])
        keep = own[a]
        pairs = np.unique(np.stack([a[keep], b[keep]], axis=1), axis=0)
        pairs = np.concatenate([pairs, np.stack([own_rows, own_rows], axis=1)])
        for i in flux_rows:
            gr = flat[i * nloc + pairs[:, 0]].astype(np.int64)
            for bb in range(nblk):
                parts_r.append(gr)
                parts_c.append(flat[bb * nloc + pairs[:, 1]].astype(np.int64))
        for i, C, gcol in fault_blocks:
            cc_ = C.tocoo()
            sel = own[cc_.row]
            parts_r.append(np.asarray(self._gext[i, cc_.row[sel]], dtype=np.int64))
            parts_c.append(np.asarray(gcol[cc_.col[sel]], dtype=np.int64))
        r_all = np.concatenate(parts_r)
        c_all = np.concatenate(parts_c)
        inside = (r_all >= rs) & (r_all < re)
        r_all, c_all = r_all[inside], c_all[inside]
        ncol = int(a0.getSize()[1])
        key = np.unique(r_all * ncol + c_all)
        r_u, c_u = key // ncol, key % ncol
        indptr = np.zeros(re - rs + 1, dtype=PETSc.IntType)
        np.add.at(indptr, r_u - rs + 1, 1)
        indptr = np.cumsum(indptr).astype(PETSc.IntType)
        A: Any = PETSc.Mat().create(comm=a0.getComm())  # untyped: stubs differ by version
        A.setSizes(a0.getSizes())
        A.setType(a0.getType())
        A.setPreallocationCSR((indptr, c_u.astype(PETSc.IntType)))  # inserts the pattern
        A.setLGMap(*a0.getLGMap())
        A.setOption(PETSc.Mat.Option.NEW_NONZERO_ALLOCATION_ERR, False)
        A.setOption(PETSc.Mat.Option.KEEP_NONZERO_PATTERN, True)
        a0.destroy()
        return A

    # ======================================================================= mechanics
    def _setup_mechanics(self, mech: Poromechanics, x: Any, gvec: Any) -> None:
        """P2 displacement, equivalent pore pressure, porosity, momentum residual."""
        import ufl
        from dolfinx import fem

        msh, V0 = self.msh, self.V0
        gdim = msh.geometry.dim
        if len(mech.regions) != len(self.regions):
            raise ValueError("one PoroRegion per FV region is required")
        Vu = fem.functionspace(msh, ("Lagrange", mech.degree, (gdim,)))
        self.Vu = Vu
        self.u = fem.Function(Vu, name="u")
        self.u_n = fem.Function(Vu, name="u_n")
        u_tot: Any = self.u
        if self.faults is not None and any(f.mechanics is not None for f in self.faults.faults):
            if msh.topology.cell_type not in (
                __import__("dolfinx").mesh.CellType.quadrilateral,
                __import__("dolfinx").mesh.CellType.hexahedron,
            ):
                raise ValueError("fault mechanics need quadrilateral/hexahedral meshes (GLL)")
            self.fmech = FaultMechanicsSystem(self, Vu, mech.degree)
            u_tot = self.fmech.total_displacement(self.u)
            fs_ = self.faults
            fs_.dS_gll = self.fmech.dS
            for mf in self.fmech.faults:
                fs_.a_ufl[mf.k] = self.fmech.aperture_ufl(mf)
        self.u_tot = u_tot

        def cellwise(name: str, attr: str) -> Any:
            f = fem.Function(V0, name=name)
            for i, r in enumerate(mech.regions):
                f.x.array[self._dof_of_cell[self.region_of_cell == i]] = getattr(r, attr)
            f.x.scatter_forward()
            return f

        K = cellwise("K", "bulk_modulus")
        G = cellwise("G", "shear_modulus")
        b = cellwise("biot", "biot")
        N = cellwise("N", "biot_modulus")
        rho_s = cellwise("rho_s", "solid_density")
        self.phi_n = fem.Function(V0, name="phi_n")
        self.phi_n.x.array[:] = self.phi.x.array
        self.phi_tmp = fem.Function(V0)
        self.ev_n = fem.Function(V0, name="ev_n")
        self.pi_n = fem.Function(V0, name="pi_n")
        self.pi_0 = fem.Function(V0, name="pi_0")
        self.rhobar_0 = fem.Function(V0, name="rhobar_0")
        if self.n_phases == 1:
            pi = self.p_abs
        elif getattr(self, "_ld", False):
            # liquid disappearance: the identity p_l + S_g p_c = p_g − S_l p_c, in the
            # form that stays bounded as S_l → 0 (in a dry cell π = p_g)
            pi = self.p_g_abs - (1.0 - self.s) * self.pc
            if mech.effective_pressure == "coussy":
                pi = pi - self.U
        elif mech.effective_pressure == "coussy":
            pi = self.p_abs + self.s * self.pc - self.U
        else:
            pi = self.p_abs + self.s * self.pc
        self.pi_ufl = pi
        self.porosity = self.phi_n + b * (ufl.div(u_tot) - self.ev_n) + (pi - self.pi_n) / N
        qd = mech.quadrature_degree or 2 * mech.degree
        if self._cm:
            self._setup_bridge(mech, pi, qd)
            b_in = cellwise("alpha_in", "alpha_in")
            dvin = self.bridge.linearised_dvin(u_tot, pi, self._t_bridge)
            self.porosity = self.porosity + (b_in - b) * dvin
        self._te_coef: Any = None
        if self.therm is not None:
            # thermal porosity change α_φ = (b − φ) 3α_s and thermal strain
            alpha = cellwise("alpha_s", "thermal_expansion")
            self.porosity = self.porosity - (b - self.phi_n) * 3.0 * alpha * (self.Tf - self.T_n)
            self._te_coef = 3.0 * alpha * K
        rho_fluid = (1.0 - self.s) * self.rho_l
        if self.n_phases == 2:
            rho_fluid = rho_fluid + self.s * (
                self.rho_g_Y if getattr(self, "_gy", None) is not None else self.rho_g
            )
        self.rhobar_ufl = (1.0 - self.porosity) * rho_s + self.porosity * rho_fluid
        v = ufl.TestFunction(Vu)
        self.dx_u = ufl.Measure("dx", msh, metadata={"quadrature_degree": qd})
        if self._cm:
            # σ = σ̂'(ε + ε₀) − σ'₀ − b (π − π₀) 1 (Mandel; thermal strain inside the model)
            kin = self.kin
            total = (
                self.bridge.linearised_stress(u_tot, pi, self._t_bridge)
                - self.sig0
                - b * (pi - self.pi_0) * kin.identity_mandel()
            )
            self.sigma = kin.in_plane(kin.from_mandel(total))
        else:
            eps = ufl.sym(ufl.grad(u_tot))
            lam = K - 2.0 * G / 3.0
            sigma = 2.0 * G * eps + lam * ufl.tr(eps) * ufl.Identity(gdim)
            sigma = sigma - b * (pi - self.pi_0) * ufl.Identity(gdim)
            if self._te_coef is not None:
                sigma = sigma - self._te_coef * (self.Tf - self.T_0) * ufl.Identity(gdim)
            self.sigma = sigma
        self._traction_consts: list[tuple[TractionBC, Any]] = []
        for tb in mech.tractions:
            c = fem.Constant(msh, np.zeros(gdim))
            self._traction_consts.append((tb, c))

        def bulk(vt: Any) -> Any:
            """Bulk momentum form for a test expression (v_c, or H_k v_J)."""
            if self._cm:
                R_ = ufl.dot(total, self.kin.strain_mandel(vt)) * self.dx_u
            else:
                R_ = ufl.inner(self.sigma, ufl.sym(ufl.grad(vt))) * self.dx_u
            R_ -= (self.rhobar_ufl - self.rhobar_0) * ufl.dot(gvec, vt) * self.dx_u
            for tb_, c_ in self._traction_consts:
                R_ -= ufl.dot(c_, vt) * self.ds(tb_.tag)
            return R_

        self._R_u = bulk(v)
        self._R_J: list[Any] = []
        if self.fmech is not None:
            for mf, term in zip(self.fmech.faults, self.fmech.interface_terms(), strict=True):
                vJ = ufl.TestFunction(mf.V)
                self._R_J.append(bulk(mf.H * vJ) + term)
        fdim = msh.topology.dim - 1
        self._u_bcs: list[tuple[DisplacementBC, Any, Any]] = []
        facet_tags = self.ds.subdomain_data()
        for db in mech.displacement_bcs:
            if facet_tags is None:
                raise ValueError("displacement boundary conditions need facet_tags")
            sub = Vu.sub(db.component)
            dofs = fem.locate_dofs_topological(sub, fdim, facet_tags.find(db.tag))
            c = fem.Constant(msh, 0.0)
            bc = fem.dirichletbc(c, dofs, sub)
            self._u_bcs.append((db, c, bc))
            self._bcs.append(bc)
        # jump fields: zero off Γ and on tips, and zero where a displacement is prescribed
        self._bcs_J: list[list[Any]] = []
        if self.fmech is not None:
            for mf, bc_c in zip(self.fmech.faults, self.fmech._bcs, strict=True):
                lst = [bc_c]
                for db in mech.displacement_bcs:
                    sub = mf.V.sub(db.component)
                    dofs = fem.locate_dofs_topological(sub, fdim, facet_tags.find(db.tag))
                    lst.append(fem.dirichletbc(fem.Constant(msh, 0.0), dofs, sub))
                self._bcs_J.append(lst)
                self._bcs.extend(lst)

    def _setup_bridge(self, mech: Poromechanics, pi: Any, qd: int) -> None:
        """Constitutive regions and the integration-point bridge."""
        from dolfinx import fem

        from geosimux.coupling.constitutive_bridge import ConstitutiveBridge
        from geosimux.coupling.kinematics import Kinematics
        from geosimux.coupling.materials import Region, RockProperties

        gdim = self.msh.geometry.dim
        self.kin = Kinematics(self.msh, "plane_strain" if gdim == 2 else "three_dimensional")
        regions = []
        for i, (r, fr) in enumerate(zip(mech.regions, self.regions, strict=True)):
            el = r.model.elastic
            beta = float(el.thermal_expansion)
            if self.therm is not None and not math.isclose(
                3.0 * r.thermal_expansion, beta, rel_tol=1e-12, abs_tol=1e-30
            ):
                raise ValueError(
                    f"region {i}: thermal_expansion must equal β_s/3 of the model "
                    f"({beta / 3.0:g}); the thermal strain is inside the model"
                )
            props = RockProperties(
                bulk_modulus=float(el.bulk_modulus),
                shear_modulus=float(el.shear_modulus),
                rho_s=r.solid_density,
                alpha=r.biot,
                alpha_in=r.alpha_in,
                phi0=float(fr.porosity),
                beta_s=beta,
                t_ref=float(el.t_ref),
            )
            cells = np.flatnonzero(self.region_of_cell == i).astype(np.int32)
            regions.append(Region(f"region{i}", cells, r.model, props))
        self._t_bridge: Any = self.Tf if self.therm is not None else self.T
        if mech.bridge_strain not in ("total", "continuous"):
            raise ValueError("Poromechanics.bridge_strain must be 'total' or 'continuous'")
        disp = self.u_tot if mech.bridge_strain == "total" else self.u
        self.bridge = ConstitutiveBridge(self.kin, regions, qd, disp, pi, self._t_bridge)
        self.sig0 = fem.Function(self.bridge.space_v, name="sigma_eff_0")

    def _initial_constitutive_state(self) -> None:
        """ε₀ = C⁻¹:σ'₀ + (β_s/3)(T₀ − T_ref) 1 and σ'₀ at the integration points."""
        from dolfinx import fem

        from geosimux.core.tensors import I2, contract42, to_mandel

        br = self.bridge
        d = 3 if self.msh.geometry.dim == 3 else 2
        sig_of = self.mech.initial_effective_stress if self.mech is not None else None
        t_expr = fem.Expression(self.Tf, br.points) if self.therm is not None else None
        for rd in br.regions:
            x3 = br.quadrature_coordinates(rd)
            n = x3.shape[0]
            if sig_of is None:
                sig = np.zeros((n, 3, 3))
            elif callable(sig_of):
                sig = np.asarray(sig_of(x3), dtype=float).reshape(n, 3, 3)
            else:
                sig = np.broadcast_to(np.asarray(sig_of, dtype=float), (n, 3, 3)).copy()
            temp = br._eval(t_expr, rd.cells, 1)[:, 0] if t_expr is not None else np.full(n, self.T)
            pr = rd.region.properties
            eps0 = (
                contract42(pr.compliance(), sig)
                + (pr.beta_s / 3.0 * (temp - pr.t_ref))[:, None, None] * I2
            )
            br._put("eps0", rd.blocks, to_mandel(eps0, d))
            br._put("sig", rd.blocks, to_mandel(sig, d))
            self._put_sig0(rd.blocks, to_mandel(sig, d))
        br.scatter()
        self.sig0.x.scatter_forward()

    def _put_sig0(self, blocks: np.ndarray, values: np.ndarray) -> None:
        bs = self.sig0.function_space.dofmap.bs
        idx = (blocks.reshape(-1)[:, None] * bs + np.arange(bs)[None, :]).reshape(-1)
        self.sig0.x.array[idx] = np.asarray(values, dtype=float).reshape(-1)

    def constitutive_state(self) -> dict[str, dict[str, np.ndarray]]:
        """Committed integration-point state per region (constitutive mode)."""
        return {} if self.bridge is None else self.bridge.committed_state()

    def _mechanics_state(self, t: float) -> None:
        """Boundary displacements and tractions at time t; impose the displacements on u."""
        if self.mech is None:
            return
        for tb, c in self._traction_consts:
            c.value = np.array([_value(v, t) for v in tb.traction])
        for db, c, bc in self._u_bcs:
            c.value = _value(db.value, t)
            bc.set(self.u.x.array)
        self.u.x.scatter_forward()

    def mechanics_residual(self) -> np.ndarray:
        """Local (owned + ghost) momentum residual vector at the current state, without the
        Dirichlet rows removed: its entries at constrained dofs are the reactions."""
        from dolfinx import fem, la

        self.update_properties()
        v = fem.assemble_vector(self._F_u)
        v.scatter_reverse(la.InsertMode.add)
        return v.array.copy()

    # ======================================================================= state handling
    def set_initial(
        self,
        p_l: Callable[[Any], Any] | float,
        s_g: Callable[[Any], Any] | float,
        x_l: Callable[[Any], Any] | float = 0.0,
        temperature: Callable[[Any], Any] | float | None = None,
    ) -> None:
        """Initial state; ``x_l`` the dissolved gas mass fraction (compositional mode),
        ``temperature`` (thermal mode; default the constructor ``temperature``), also the
        reference T_0 of the thermal strain. The trapping history starts at S_g^max = S_g."""
        t_init: Callable[[Any], Any] | float = self.T if temperature is None else temperature
        if self.therm is None and temperature is not None:
            raise ValueError("an initial temperature field needs the thermal mode")
        for f, v in ((self.p, p_l), (self.s, s_g), (self.x, x_l), (self.Tf, t_init)):
            if callable(v):
                f.interpolate(v)
            else:
                f.x.array[:] = float(v)
            f.x.scatter_forward()
        if self.p_ref != 0.0:  # the unknown is p_l − p_ref; p_l is given absolute
            self.p.x.array[:] -= self.p_ref
            self.p.x.scatter_forward()
        if self.n_phases == 1:
            self.s.x.array[:] = 0.0
        if self.comp is None:
            self.x.x.array[:] = 0.0
        for f in (self.T_n, self.T_0):
            f.x.array[:] = self.Tf.x.array
        self.sg_max.x.array[:] = self.s.x.array
        if self.faults is not None:
            self.faults.set_initial(p_l, s_g, x_l, t_init)
        if self.bridge is not None:
            self._initial_constitutive_state()
        self.update_properties(constitutive=False)  # the initial state is not a step
        if self._ld:  # initial gas water fraction at equilibrium (liquid present)
            self.yv.x.array[:] = self._y_eq_array(self)
            self.yv.x.scatter_forward()
            if self.faults is not None:
                fs = self.faults
                fs.yv.x.array[:] = self._y_eq_array(fs)
                fs.yv.x.scatter_forward()
            self.update_properties(constitutive=False)
        if self.faults is not None:
            self.faults.set_reference_pressure()
        if self.mech is not None:
            self.u.x.array[:] = 0.0
            self.u.x.scatter_forward()
            if self.fmech is not None:
                for mf in self.fmech.faults:
                    mf.uJ.x.array[:] = 0.0
                    mf.uJ.x.scatter_forward()
                biots = {r.biot for r in self.mech.regions}
                self.fmech.set_initial_traction(
                    self.mech.initial_effective_stress, biots.pop() if len(biots) == 1 else None
                )
                if biots:
                    raise ValueError("fault mechanics need one Biot coefficient in the matrix")
                self.update_properties(constitutive=False)
                self._initialising = True
            self._cell_average("pi", self.pi_ufl, self.pi_0)
            # the initial state is the porosity reference: φ = φ_0, ε_v,n = 0, π_n = π_0, so that
            # φ(t=0) = φ_0 exactly (without this, φ(0) = φ_0 + π_0/N; corrected in part 4)
            self.pi_n.x.array[:] = self.pi_0.x.array
            self.ev_n.x.array[:] = 0.0
            self.phi_n.x.array[:] = self.phi.x.array
            for f in (self.pi_n, self.ev_n, self.phi_n):
                f.x.scatter_forward()
            self._cell_average("rhobar", self.rhobar_ufl, self.rhobar_0)
        self.commit()
        self._initialising = False

    def update_properties(self, clamp: bool = True, constitutive: bool = True) -> None:
        """Evaluate the saturation laws and fluid properties at the current iterate, and (with
        ``constitutive``) the integration-point constitutive update for the step Δt."""
        s = self.s.x.array
        self.s_q.x.array[:] = s
        sl = 1.0 - s
        for i, reg in enumerate(self.regions):
            idx = self._dof_of_cell[self.region_of_cell == i]
            if reg.capillarity:
                pc, dpc = reg.law.capillary_pressure(sl[idx])
            else:
                pc, dpc = np.zeros(idx.size), np.zeros(idx.size)
            krl, dkrl = reg.law.relperm_liquid(sl[idx])
            krg, dkrg = reg.law.relperm_gas(sl[idx])
            if reg.trapping is not None:
                c = land_constant(reg.trapping.s_gt_max, 1.0 - reg.law.s_lr)
                krg, dkrg_dsg = imbibition_krg(reg.law, s[idx], self.sg_max.x.array[idx], c)
                dkrg = -dkrg_dsg  # stored below as −d/dS_l
            if self._need_U and reg.capillarity:
                uu, duu = reg.law.interfacial_energy(sl[idx])
            else:
                uu, duu = np.zeros(idx.size), np.zeros(idx.size)
            # derivatives with respect to S_g = 1 − S_l
            for key, v, d in (
                ("pc", pc, dpc),
                ("krl", krl, dkrl),
                ("krg", krg, dkrg),
                ("U", uu, duu),
            ):
                self._sat[key][0].x.array[idx] = v
                self._sat[key][1].x.array[idx] = -d
        for f in [self.s_q] + [g for pair in self._sat.values() for g in pair]:
            f.x.scatter_forward()
        self._bl.update(clamp=clamp)
        if self.n_phases == 2:
            self._bg.update(clamp=clamp)
            if getattr(self, "_gy", None) is not None:
                self._gy.update()
        if self.faults is not None:
            self.faults.update_properties(clamp=clamp)
        self._check_fluid_properties()
        if self.fmech is not None:
            self._refresh_apertures()
        if self.bridge is not None and constitutive:
            self.bridge.update(float(np.asarray(self.dt.value)))

    def _liquid_water_ext(self) -> np.ndarray:
        """Liquid-water mass per extended cell [kg] (matrix cells, then fault cells; S-A)."""
        from dolfinx import fem

        if not hasattr(self, "_lw_fn"):
            w = (self.porosity * (1.0 - self.s) * self.rho_l * (1.0 - self.x)
                 * (1.0 - self.comp.salt_mass_fraction))  # fmt: skip
            self._lw_ufl = w
            self._lw_fn = fem.Function(self.V0)
        self._cell_average("lw", self._lw_ufl, self._lw_fn)
        dof = self._dof_of_cell
        m = self._lw_fn.x.array[dof] * self._cell_volume[dof]
        if self.faults is not None:
            m = np.concatenate([m, self.faults.liquid_water_cells()])
        return m

    def _salt_bookkeeping(self) -> None:
        """S-A: NaCl of the brine moves with the liquid only; what evaporation leaves behind
        is booked per cell as precipitate P [kg] (no porosity feedback). Called at every commit:
        P_{n+1} = P_n − (D_{n+1} − D_n) − Δt div(F_NaCl), D = r × liquid water, F_NaCl = r × the
        liquid-water fluxes (advection and the counter-diffusion of brine), r = w_s/(1 − w_s).
        The first call (set_initial) only stores D."""
        ws = self.comp.salt_mass_fraction
        r = ws / (1.0 - ws)
        d_new = r * self._liquid_water_ext()
        if getattr(self, "_salt_D", None) is None or getattr(self, "_initialising", False):
            self._salt_D = d_new
            self.salt_precip = np.zeros_like(d_new)
            self.salt_out = 0.0
            return
        n_c = d_new.size
        self._collect = {}
        try:
            self._comp_assemble(jacobian=False)
            col = self._collect
        finally:
            self._collect = None
        net = np.zeros(n_c)
        out_b = 0.0
        own = self._owned_ext
        for key in ("adv_l", "diff"):
            if key not in col or "b" not in col[key]:
                continue
            cells, flx = col[key]["cells"], r * col[key]["b"]
            c0, c1 = cells[:, 0], cells[:, 1]
            np.add.at(net, c0, flx)
            inner = c1 >= 0
            np.add.at(net, c1[inner], -flx[inner])
            out_b += float(np.sum(flx[(~inner) & own[c0]]))
        dt = float(np.asarray(self.dt.value))
        self.salt_precip = self.salt_precip - (d_new - self._salt_D) - dt * net
        self._salt_D = d_new
        self.salt_out += dt * out_b

    def salt_summary(self) -> dict[str, float]:
        """Totals of the S-A bookkeeping on this rank's owned cells (kg, per unit depth in 2D):
        dissolved NaCl, precipitate, NaCl that left through boundaries, and the smallest cell
        precipitate (negative values would mean dilution, outside S-A)."""
        own = self._owned_ext
        return {"dissolved": float(self._salt_D[own].sum()), "precipitate": float(self.salt_precip[own].sum()),
                "out": float(self.salt_out), "min_cell_precipitate": float(self.salt_precip[own].min())}  # fmt: skip

    def _fluid_property_arrays(self) -> list[tuple[str, np.ndarray, Any]]:
        """(name, local values, owner) of every density and viscosity used in the fluxes and
        masses: matrix and fault cells, owned and ghost entries (zero-viscosity note)."""
        out: list[tuple[str, np.ndarray, Any]] = []
        holders: list[tuple[str, Any]] = [("", self)]
        if self.faults is not None:
            holders.append(("fault ", self.faults))
        for tag, h in holders:
            ents = h._bl._entries
            for k in ("rho_l", "mu_l"):
                if k in ents:
                    out.append((tag + k, ents[k].value.x.array, h))
            if self.n_phases == 2 and getattr(h, "_bg", None) is not None:
                ents = h._bg._entries
                for k in ("rho_g", "mu_g"):
                    if k in ents:
                        out.append((tag + k, ents[k].value.x.array, h))
                gy = getattr(h, "_gy", None)
                if gy is not None:
                    for k in ("rho", "mu"):
                        out.append((tag + k + "_g(Y)", gy.f[k]["v"].x.array, h))
        return out

    def _check_fluid_properties(self) -> None:
        """Every fluid density and viscosity must be finite and positive at an iterate; otherwise
        PropertyRangeError on every rank, so that Newton rejects the step (path) instead of
        passing infinite mobilities to the linear solver (zero-viscosity note). The
        offending entries are written to stderr once per occurrence."""
        import sys

        from mpi4py import MPI

        comm = self.msh.comm
        bad_local = []
        for name, arr, h in self._fluid_property_arrays():
            sel = np.flatnonzero(~np.isfinite(arr) | (arr <= 0.0))
            if sel.size:
                bad_local.append((name, sel, arr, h))
        n_bad = comm.allreduce(sum(b[1].size for b in bad_local), op=MPI.SUM)
        if not n_bad:
            return
        if bad_local:
            lines = []
            for name, sel, arr, h in bad_local:
                n_own = h.Q.dofmap.index_map.size_local if hasattr(h, "Q") else self.V0.dofmap.index_map.size_local
                for i in sel[:10]:
                    p = h.p.x.array[i] + self.p_ref
                    lines.append(f"  rank {comm.rank} {name}[{i}] = {arr[i]!r} ({'owned' if i < n_own else 'ghost'}) "
                                 f"p_l {p:.6g} S_g {h.s.x.array[i]:.6g} X {h.x.x.array[i]:.3g} T {h.Tf.x.array[i]:.6g}"
                                 + (f" Y {h.yv.x.array[i]:.3g}" if getattr(h, "yv", None) is not None else ""))  # fmt: skip
            sys.stderr.write(f"t = {self.t:.6g} s: non-finite or non-positive fluid property in {n_bad} entries\n"
                             + "\n".join(lines) + "\n")  # fmt: skip
            sys.stderr.flush()
        raise PropertyRangeError(f"non-finite or non-positive fluid density/viscosity in {n_bad} entries")

    def pressure_absolute(self, fault: bool = False) -> np.ndarray:
        """Absolute liquid pressure p_l [Pa] of all local matrix dofs (or fault dofs, in the fault
        system's dof order), whatever the reference pressure."""
        f = self.faults.p if fault else self.p
        assert f is not None
        return f.x.array + self.p_ref

    def _dry_branch_present(self) -> bool:
        """True if any owned cell (matrix or fault) has S_l below the junction S_m of a
        DryRegionExtension p_c law."""
        from mpi4py import MPI

        n0 = self.V0.dofmap.index_map.size_local
        sl = 1.0 - self.s.x.array
        hit = False
        for i, reg in enumerate(self.regions):
            s_m = getattr(reg.law, "s_m", None)
            if s_m is None:
                continue
            idx = self._dof_of_cell[self.region_of_cell == i]
            idx = idx[idx < n0]
            hit = hit or bool(np.any(sl[idx] < s_m))
        fs = self.faults
        if fs is not None:
            slf = 1.0 - fs.s.x.array
            for k, f in enumerate(fs.faults):
                s_m = getattr(f.law, "s_m", None)
                if s_m is None:
                    continue
                idx = fs.dof[fs.fault_id == k]
                idx = idx[idx < fs.n_own]
                hit = hit or bool(np.any(slf[idx] < s_m))
        return bool(self.msh.comm.allreduce(int(hit), op=MPI.MAX))

    def _pc_of(self, s_g: np.ndarray) -> np.ndarray:
        """p_c of the matrix DG0 dofs at the given S_g (all local dofs; pressure update)."""
        sl = 1.0 - s_g
        out = np.zeros_like(sl)
        for i, reg in enumerate(self.regions):
            if not reg.capillarity:
                continue
            idx = self._dof_of_cell[self.region_of_cell == i]
            out[idx] = reg.law.capillary_pressure(sl[idx])[0]
        return out

    def _refresh_apertures(self, lagged: bool = False) -> None:
        """ā from the jump and the fault rows of the Darcy operators; with
        ``lagged`` also the conduction/diffusion operators at the committed aperture."""
        fs, fm = self.faults, self.fmech
        assert fs is not None and fm is not None
        fm.update_apertures()
        fs.a.x.scatter_forward()
        if not self._mpfa:
            return  # before _setup_mpfa
        a = fs.a.x.array[fs.dof]
        if lagged:  # MPFA mode: exchange rows at the committed aperture
            an_ = fs.a_n.x.array[fs.dof]
            for data in self._mpfa.values():
                fs.rebase(data["fault"]["recipe"], an_)
            for w in (self._diff_w, self._cond_w):
                if w is not None:
                    fs.rebase(w["recipe"], an_)
        for data in self._mpfa.values():
            data["fault"] = fs.refresh(data["fault"]["recipe"], a)
            op = data["op"]
            data["G"] = op.T @ (self._xe @ self.g) + op.Tb @ (
                op.centre[op.dirichlet_facets] @ self.g
            )
        if lagged:
            an = fs.a_n.x.array[fs.dof]
            if self._diff_w is not None:
                self._diff_w = fs.refresh(self._diff_w["recipe"], an) | {
                    "entry": self._diff_w["entry"]
                }
            if self._cond_w is not None:
                self._cond_w = fs.refresh(self._cond_w["recipe"], an) | {
                    "entry": self._cond_w["entry"]
                }

    def _boundary_state(self, t: float) -> None:
        """Boundary constants (pressure, upstream mobility, density, and the carried fractions
        of the compositional/thermal mode) at time t."""
        for e in self._bnd_consts:
            b = e["bc"]
            if isinstance(b, FluxBoundary | ComponentFluxBoundary | HeatFluxBoundary):
                e["rate"].value = _value(b.rate, t)
                if isinstance(b, ComponentFluxBoundary) and b.enthalpy is not None:
                    e["h"].value = _value(b.enthalpy, t)
                continue
            T = np.array([self._boundary_temperature(b, t)])
            e["T"] = float(T[0])
            if self._has_open:  # opening of the boundary at t, in [0, 1]
                ov = getattr(b, "open", None)
                e["open"] = 1.0 if ov is None else min(1.0, max(0.0, float(_value(ov, t))))
            pl, sg = _value(b.p_l, t), _value(b.s_g, t)
            if isinstance(b, FaultStateBoundary):
                assert self.faults is not None
                law, cap = self.faults.law_of(b.fault)
            else:
                law, cap = self.regions[b.region].law, self.regions[b.region].capillarity
            sl = np.array([1.0 - sg])
            pc = float(law.capillary_pressure(sl)[0][0]) if cap else 0.0
            if e["phase"] == "l":
                p, fluid, kr = pl, self.liquid, float(law.relperm_liquid(sl)[0][0])
            else:
                assert self.gas is not None
                p, fluid, kr = pl + pc, self.gas, float(law.relperm_gas(sl)[0][0])
            rho = float(fluid.density.evaluate(np.array([p]), T).value[0])
            mu = float(fluid.viscosity.evaluate(np.array([p]), T).value[0])
            # the boundary pressure enters potentials only: relative to p_ref
            e["p"].value, e["rho"].value, e["mob"].value = p - self.p_ref, rho, rho * kr / mu
            if self.comp is not None:
                pa = np.array([p])

                def ev(model: PropertyModel, pa: np.ndarray = pa, T: np.ndarray = T) -> float:
                    return float(np.asarray(model.evaluate(pa, T).value)[0])

                if e["phase"] == "l":
                    xb = _value(b.x_l, t)
                    frac = {"b": (1.0 - xb) * (1.0 - self.comp.salt_mass_fraction), "c": xb}
                    if self.therm is not None:
                        th = self.therm
                        h_c = ev(th.h_gas)
                        if th.h_dissolution is not None:
                            h_c += ev(th.h_dissolution)
                        frac["E"] = (1.0 - xb) * ev(th.h_water) + xb * h_c
                else:
                    ygb = getattr(e["bc"], "y_g", None)
                    yb = ev(self.comp.y_water) if ygb is None else _value(ygb, t)
                    frac = {"b": yb, "c": 1.0 - yb}
                    if self.therm is not None:
                        th = self.therm
                        frac["E"] = (1.0 - yb) * ev(th.h_gas) + yb * ev(th.h_vapour)
                e["frac"] = frac

    def _cell_average(self, key: str, expr: Any, out: Any) -> None:
        """out_K = (1/|K|) ∫_K expr dx (L2 projection onto DG0)."""
        from dolfinx import fem, la

        if key not in self._avg_forms:
            self._avg_forms[key] = fem.form(expr * self._psi * self.dx)
        v = fem.assemble_vector(self._avg_forms[key])
        v.scatter_reverse(la.InsertMode.add)
        n0 = self.V0.dofmap.index_map.size_local
        out.x.array[:n0] = v.array[:n0] / self._cell_volume[:n0]
        out.x.scatter_forward()

    def commit(self) -> None:
        """Store the per-cell masses (cell averages) of the current (accepted) state as the t_n
        accumulation, and the mechanical references φ_n, ε_v,n, π_n."""
        keys = ("b", "c") if self.comp is not None else ("l", "g")
        self._cell_average("m_l", self._mass_ufl[keys[0]], self.m_l_n)
        if self.n_phases == 2:
            self._cell_average("m_g", self._mass_ufl[keys[1]], self.m_g_n)
        # trapping history: the largest accepted gas saturation (rejected steps never reach
        # commit, so they leave it unchanged)
        np.maximum(self.sg_max.x.array, self.s.x.array, out=self.sg_max.x.array)
        if self.therm is not None:
            self._cell_average("E", self._mass_ufl["E"], self.e_n)
        if self.mech is not None:
            import ufl

            self._cell_average("phi", self.porosity, self.phi_tmp)
            self._cell_average("ev", ufl.div(self.u_tot), self.ev_n)
            self._cell_average("pi", self.pi_ufl, self.pi_n)
            self.phi_n.x.array[:] = self.phi_tmp.x.array
            self.phi_n.x.scatter_forward()
            self.u_n.x.array[:] = self.u.x.array
            self.u_n.x.scatter_forward()
        if self.faults is not None:
            self.faults.commit()
            if self.fmech is not None:
                # the initial state is not a step: the interface states stay at zero
                if not getattr(self, "_initialising", False):
                    self.fmech.commit()
                self._refresh_apertures(lagged=True)
        if self.comp is not None and self.comp.salt_mass_fraction > 0.0:
            self._salt_bookkeeping()
        # after the porosity reference, which uses T − T_n of the step
        self.T_n.x.array[:] = self.Tf.x.array
        if self.bridge is not None and any(rd.store.has_trial for rd in self.bridge.regions):
            self.bridge.commit()
            if getattr(self.bridge, "has_permeability_factor", False):
                self._apply_permeability_factor()

    # ============================================================ damage permeability
    def _apply_permeability_factor(self) -> None:
        """Lagged damage permeability: k_c = f_c k_c,0 with f_c the mean committed
        factor of cell c; the Darcy operators of both phases (with their fault extensions and
        gravity terms) are rebuilt when some f_c changed. The diffusion and conduction
        operators stay geometric."""
        from dolfinx import fem
        from mpi4py import MPI

        if not self._np_flux:
            raise NotImplementedError(
                "damage permeability needs the NumPy flux path (compositional or faults)"
            )
        br = self.bridge
        if not hasattr(self, "_kfac_cell"):
            self._kfac_cell = fem.Function(self.V0, name="k_factor")
            self._kfac_cell.x.array[:] = 1.0
            self._k_cell0 = self._k_cell.copy()
            self._kfac_applied = np.ones(self._k_cell.shape[0])
        arr = self._kfac_cell.x.array
        for rd in br.regions:
            vals = br._get("kfac", rd.blocks).reshape(rd.cells.size, -1).mean(axis=1)
            arr[self._dof_of_cell[rd.cells]] = vals
        self._kfac_cell.x.scatter_forward()
        fc = arr[self._dof_of_cell].copy()
        change = float(np.max(np.abs(fc - self._kfac_applied) / self._kfac_applied, initial=0.0))
        if self.msh.comm.allreduce(change, op=MPI.MAX) <= 1e-12:
            return
        self._kfac_applied = fc
        self._k_cell = self._k_cell0 * fc[:, None, None]
        self._rebuild_darcy()

    def _rebuild_darcy(self) -> None:
        gdim = self.msh.geometry.dim
        xc = self.xc.x.array.reshape(-1, gdim)[self._dof_of_cell]
        fs = self.faults
        build = mpfa_transmissibility if self.flux_scheme == "mpfa" else tpfa_transmissibility
        for data in self._mpfa.values():
            op = build(self.msh, xc, self._k_cell, data["dirichlet"], self._geo)
            if fs is not None:
                op, data["fault"] = fs.extend(op, "darcy", xc, self._k_cell, data["fbnd"])
            data["op"] = op
            data["G"] = op.T @ (self._xe @ self.g) + op.Tb @ (
                op.centre[op.dirichlet_facets] @ self.g
            )
            data["div"] = divergence(op, self._n_ext)

    @property
    def permeability_factor(self) -> np.ndarray:
        """The cell permeability factor in use (ones before any damage), indexed by cell."""
        return getattr(self, "_kfac_applied", np.ones(self._k_cell.shape[0]))

    def masses(self) -> dict[str, float]:
        """Total mass of each phase [kg] (per unit depth in 2D) at the linearisation point."""
        from dolfinx import fem
        from mpi4py import MPI

        out = {}
        for k, e in self._mass_ufl.items():
            val = fem.assemble_scalar(fem.form(e * self.dx))
            out[k] = float(self.msh.comm.allreduce(val, op=MPI.SUM))
        if self.faults is not None:  # matrix + faults
            for k, v in self.faults.masses().items():
                out[k] = out.get(k, 0.0) + v
        return out

    def reaction_rate(self) -> dict[str, float]:
        """Consumed gas-component mass rate [kg/s] (per unit depth in 2D) and, in the thermal
        mode, the enthalpy it removes [W], at the current state (zero without a reaction)."""
        from dolfinx import fem
        from mpi4py import MPI

        if self._reaction_ufl is None:
            return {"c": 0.0, "E": 0.0}
        val = fem.assemble_scalar(fem.form(self._reaction_ufl * self.dx))
        out = {"c": float(self.msh.comm.allreduce(val, op=MPI.SUM)), "E": 0.0}
        if self.therm is not None:
            e = self._reaction_ufl * (self.h_gc_l + self.dh_sol) * self.dx
            out["E"] = float(self.msh.comm.allreduce(fem.assemble_scalar(fem.form(e)), op=MPI.SUM))
        return out

    def boundary_outflow(self) -> dict[str, float]:
        """Outward mass flux of each phase through the boundaries [kg/s] at the current state."""
        from dolfinx import fem
        from mpi4py import MPI

        out = {
            k: float(self.msh.comm.allreduce(fem.assemble_scalar(f), op=MPI.SUM))
            for k, f in self._bflux_forms.items()
        }
        if self._np_flux:
            if self.comp is not None:
                _, outflow, _ = self._comp_assemble(jacobian=False)
            else:
                _, outflow, _ = self._mpfa_assemble(jacobian=False)
            for k, v in outflow.items():
                out[k] = out.get(k, 0.0) + float(
                    self.msh.comm.allreduce(float(v.sum()), op=MPI.SUM)
                )
        return out

    # ======================================================================= Newton
    def _snapshot(self) -> list[np.ndarray]:
        return [f.x.array.copy() for f in self.unknowns]

    def _restore(self, snap: list[np.ndarray]) -> None:
        for f, a in zip(self.unknowns, snap, strict=True):
            f.x.array[:] = a
            f.x.scatter_forward()
        if self.bridge is not None:
            self.bridge.rollback()
        self.update_properties(constitutive=False)

    def step(self, dt: float) -> StepResult:
        """Advance from self.t by dt; on failure the state is restored and ``converged`` False."""
        snap = self._snapshot()
        result = self.solve(dt)
        if result.converged:
            self.accept(dt)
        else:
            self._restore(snap)
        return result

    def accept(self, dt: float) -> None:
        """Commit the current (converged) state as time self.t + dt.

        With ``record_fault_budget = True`` (and faults), the row fluxes of the converged state
        and the fault inventories before and after the commit are kept in
        ``last_fault_step`` for :meth:`fault_budget`."""
        record = self.faults is not None and getattr(self, "record_fault_budget", False)
        if record:
            m0 = self._fault_inventory()
            fluxes = self._row_fluxes()
        self.t += dt
        self.commit()
        if record:
            self.last_fault_step = {"dt": dt, "M0": m0, "M1": self._fault_inventory(),
                                    "fluxes": fluxes}  # fmt: skip

    # ======================================================================= fault budget
    def _row_fluxes(self) -> dict[str, dict[str, np.ndarray]]:
        """Fluxes of every operator row at the current state, by mechanism (``adv_l``,
        ``adv_g``, ``diff``, ``cond``) and quantity (b, c, E), positive from ``cells[:, 0]`` to
        ``cells[:, 1]`` (−1: boundary). Extended cell indices: matrix cells, then fault cells."""
        self._collect: dict[str, dict[str, np.ndarray]] | None = {}
        try:
            self._comp_assemble(jacobian=False)
            out = self._collect
        finally:
            self._collect = None
        assert out is not None
        return out

    def _fault_inventory(self) -> dict[str, np.ndarray]:
        """Committed component masses and energy of every local fault cell [kg, J per unit
        depth in 2D]: m_n ā_n |f| (the accumulation term)."""
        fs = self.faults
        assert fs is not None
        a = fs.a_n.x.array[fs.dof] * fs.area
        out = {"b": fs.m_b_n.x.array[fs.dof] * a, "c": fs.m_c_n.x.array[fs.dof] * a}
        if self.therm is not None:
            out["E"] = fs.e_n.x.array[fs.dof] * a
        return out

    def transfer(self, src: np.ndarray | str, dst: np.ndarray) -> dict[str, dict[str, float]]:
        """Step-integrated net transfer [kg, J] from a set of extended cells ``src`` into a
        disjoint set ``dst`` over the last accepted step, by mechanism and quantity
        . Masks are over the local extended cells (matrix cells, then fault
        cells); ``src="boundary"`` takes the domain and fault boundaries. Rows are counted
        where their ``dst`` cell is owned, and the sums are reduced over ranks."""
        from mpi4py import MPI

        rec = getattr(self, "last_fault_step", None)
        if rec is None:
            raise RuntimeError("transfer needs record_fault_budget = True")
        comm = self.msh.comm
        dst = np.asarray(dst, dtype=bool) & self._owned_ext
        out: dict[str, dict[str, float]] = {}
        for mech, data in rec["fluxes"].items():
            c0, c1 = data["cells"][:, 0], data["cells"][:, 1]
            inner = c1 >= 0
            d0 = dst[c0]
            d1 = np.where(inner, dst[np.maximum(c1, 0)], False)
            if isinstance(src, str):
                s0 = np.zeros_like(d0)
                s1 = ~inner
            else:
                srcm = np.asarray(src, dtype=bool)
                s0 = srcm[c0]
                s1 = np.where(inner, srcm[np.maximum(c1, 0)], False)
            into = s0 & d1
            outof = d0 & s1
            out[mech] = {
                k: float(comm.allreduce(
                    rec["dt"] * (float(np.sum(v[into])) - float(np.sum(v[outof]))), op=MPI.SUM))
                for k, v in data.items() if k != "cells"
            }  # fmt: skip
        return out

    def fault_budget(self, select: np.ndarray | None = None) -> dict[str, Any]:
        """Budget of the last accepted step for a set of local fault cells.

        ``select`` is a boolean mask over the local fault cells (default: all); only owned
        cells are counted, so the sums are reduced over ranks. Returns, per quantity k
        (b, c, E), the inventory change ``dM`` and the step-integrated inflows into the set:
        ``exchange[mech]`` (from the matrix), ``along[mech]`` (from fault cells outside the
        set), ``boundary[mech]`` (through fault boundaries), the ``defect`` dM − Σ inflows
        and its ``scale`` max(|dM|, Σ|inflow terms|). Per-cell exchange (owned cells of the
        set): ``cells`` and ``exchange_cells[mech][k]``.
        """
        from mpi4py import MPI

        fs = self.faults
        rec = getattr(self, "last_fault_step", None)
        if fs is None or rec is None:
            raise RuntimeError("fault_budget needs faults and record_fault_budget = True")
        comm = self.msh.comm
        n_m = self._dof_of_cell.size
        sel = np.ones(fs.n, dtype=bool) if select is None else np.asarray(select, dtype=bool)
        mine = sel & (fs.dof < fs.n_own)
        dt = rec["dt"]
        keys = list(rec["M0"])
        dM = {k: float(np.sum((rec["M1"][k] - rec["M0"][k])[mine])) for k in keys}
        own_cells = np.flatnonzero(mine)
        inflow: dict[str, dict[str, dict[str, float]]] = {"exchange": {}, "along": {},
                                                          "boundary": {}}  # fmt: skip
        per_cell: dict[str, dict[str, np.ndarray]] = {}
        gross = dict.fromkeys(keys, 0.0)
        for mech, data in rec["fluxes"].items():
            cells = data["cells"]
            c0, c1 = cells[:, 0], cells[:, 1]
            f0 = np.where(c0 >= n_m, c0 - n_m, -1)
            f1 = np.where(c1 >= n_m, c1 - n_m, -1)
            in0 = (f0 >= 0) & mine[np.maximum(f0, 0)]
            in1 = (f1 >= 0) & mine[np.maximum(f1, 0)]
            m0 = (c0 >= 0) & (c0 < n_m)
            m1 = (c1 >= 0) & (c1 < n_m)
            classes = {
                "exchange": (in1 & m0, in0 & m1),
                "along": (in1 & (f0 >= 0) & ~in0, in0 & (f1 >= 0) & ~in1),
                "boundary": (np.zeros_like(in0), in0 & (c1 < 0)),
            }
            for name, (into1, out0) in classes.items():
                d = inflow[name].setdefault(mech, {})
                for k in keys:
                    if k not in data:
                        continue
                    q = data[k]
                    v = dt * (float(np.sum(q[into1])) - float(np.sum(q[out0])))
                    d[k] = d.get(k, 0.0) + v
                    gross[k] += dt * (
                        float(np.sum(np.abs(q[into1]))) + float(np.sum(np.abs(q[out0])))
                    )
            pc = per_cell.setdefault(mech, {})
            for k in keys:
                if k not in data:
                    continue
                q = data[k]
                acc = np.zeros(fs.n)
                ex1, ex0 = classes["exchange"]
                np.add.at(acc, f1[ex1], dt * q[ex1])
                np.add.at(acc, f0[ex0], -dt * q[ex0])
                pc[k] = acc[own_cells]
        red = lambda v: float(comm.allreduce(v, op=MPI.SUM))  # noqa: E731
        dM = {k: red(v) for k, v in dM.items()}
        for name in inflow:
            for mech in inflow[name]:
                inflow[name][mech] = {k: red(v) for k, v in inflow[name][mech].items()}
        gross = {k: red(v) for k, v in gross.items()}
        total = {k: sum(inflow[n][m].get(k, 0.0) for n in inflow for m in inflow[n]) for k in keys}
        return {
            "dt": dt,
            "dM": dM,
            **inflow,
            "defect": {k: dM[k] - total[k] for k in keys},
            "scale": {k: max(abs(dM[k]), gross[k], 1e-300) for k in keys},
            "cells": own_cells,
            "exchange_cells": per_cell,
        }

    def _newton_ksp(self, comm: Any, a: Any, package: str) -> Any:
        """Solver of one Newton system: LU (default) or the GPU option.

        Returns an object with ``solve(b, x)`` and ``destroy()``. With ``linear_solver =
        "cudss"`` the factorisation belongs to the solver object kept on ``self`` (its analysis
        is reused while the sparsity pattern is unchanged)."""
        kind = self.newton.linear_solver
        if kind == "lu":
            return _lu_ksp(comm, a, package)
        if kind != "cudss":
            raise ValueError(f"unknown linear_solver {kind!r} (expected 'lu' or 'cudss')")
        from geosimux.solvers.gpu_direct import CudssKsp, CudssLU

        lu = getattr(self, "_cudss", None)
        if lu is None:
            lu = CudssLU(comm, precision=self.newton.gpu_precision,
                         ir_tol=self.newton.gpu_ir_tol)  # fmt: skip
            self._cudss = lu
        lu.factor(a)
        return CudssKsp(lu)

    def solve(self, dt: float) -> StepResult:
        """Newton for the step t → t + dt from the current state; nothing is committed.

        The caller restores (``step``) or accepts; used directly for superposition (Mandel)."""
        from dolfinx import fem
        from mpi4py import MPI
        from petsc4py import PETSc

        from geosimux.solvers.petsc_options import default_lu_package

        self.dt.value = dt  # type: ignore[assignment, unused-ignore]
        self.t_src.value = self.t + dt  # type: ignore[assignment, unused-ignore]
        self._boundary_state(self.t + dt)
        self._mechanics_state(self.t + dt)
        ns = self.newton
        comm = self.msh.comm
        n0 = self.V0.dofmap.index_map.size_local
        fs = self.faults
        nf0 = 0 if fs is None else fs.n_own
        nb = self.n_fields
        nf = (n0 + nf0) * nb  # displacement offset: matrix blocks, fault blocks, u
        nu = 0 if self.u is None else self.Vu.dofmap.index_map.size_local * self.Vu.dofmap.bs
        n_mass = 2 if self.comp is not None else self.n_phases  # mass rows (scaled residuals)
        bc_rows = np.zeros(0, dtype=np.int64)
        if self._bcs:
            rows = []
            # displacement block at nf, jump block k at nf + (1 + k) nu
            groups = [(0, [bc for _, _, bc in self._u_bcs])]
            groups += [(1 + k, lst) for k, lst in enumerate(getattr(self, "_bcs_J", []))]
            for off, lst in groups:
                for bc in lst:
                    idx, n_owned = bc.dof_indices()
                    rows.append(off * nu + np.asarray(idx[:n_owned], dtype=np.int64))
            if rows:
                bc_rows = nf + np.unique(np.concatenate(rows)).astype(np.int64)
        result = StepResult(False, 0)
        self._upwind_frozen = None
        self._upwind_record: dict[str, np.ndarray] | None = None
        self._upwind_flips: dict[str, int] = {}
        # the liquid-disappearance Newton measures (upwind freezing, exact gas-pressure update,
        # ln p_c chop, p_l tolerance floor) act only while some cell is in the dry-region branch of
        # its p_c law (S_l below the junction of DryRegionExtension); otherwise Newton is unchanged
        self._ld_active = self._ld and self._dry_branch_present()
        n_freeze = ns.freeze_upwind_after
        if n_freeze is None:
            n_freeze = 3 if self._ld_active else 0
        if n_freeze and self.comp is not None:
            self._upwind_record = {}  # filled at the first facet-flux assembly (committed state)
        scale_f = fem.Function(self.V0)
        from geosimux.core.errors import LocalSolveFailure

        # factorisation kept for reuse within this step (NewtonSettings.reuse_factorization)
        ksp_keep: Any = None
        a_keep: Any = None
        n_reuse = 0

        for it in range(1, ns.max_iterations + 1):
            if n_freeze and it == n_freeze and self.comp is not None:
                # from here on the upwind cells are those of the step's first iterate (the
                # committed state), not of an unconverged intermediate iterate
                self._upwind_frozen = self._upwind_record
            try:
                self.update_properties()
            except LocalSolveFailure as exc:
                result.reason = f"constitutive update failed: {exc}"
                break
            except PropertyRangeError as exc:
                # an iterate in an excluded property region (e.g. the near-critical band of the
                # CO₂ tables): reject the step so that the caller retries with a smaller one
                # (serial-safe; in parallel the error must occur on all ranks, Stage I)
                result.reason = f"property range: {exc}"
                break
            scale_f.interpolate(self._scale_expr)
            scale = scale_f.x.array[:n0] / dt
            b: Any = self.assemble_residual()
            if bc_rows.size:
                b.array[bc_rows] = 0.0
            arr = b.getArray(readonly=True)
            if comm.allreduce(int(not np.all(np.isfinite(arr))), op=MPI.SUM):
                # never hand a non-finite residual to the linear solver (zero-viscosity note)
                result.reason = "non-finite residual"
                break
            res = [np.abs(arr[i * n0 : (i + 1) * n0]) / scale for i in range(n_mass)]
            if self.comp is not None:  # equilibrium rows, dimensionless (× cell volume)
                vol = self._cell_volume[:n0]
                res.append(np.abs(arr[n_mass * n0 : (n_mass + 1) * n0]) / vol)
                if self._ld:  # liquid-presence rows, the same scaling
                    iY = self._iY
                    res.append(np.abs(arr[iY * n0 : (iY + 1) * n0]) / vol)
            if self.therm is not None:  # energy rows / ((1 − φ)(ρc)_s/Δt): a temperature × volume
                e_scale = (1.0 - self.phi.x.array[:n0]) * self.rcs.x.array[:n0] / dt
                iT = self._iT
                res.append(np.abs(arr[iT * n0 : (iT + 1) * n0]) / e_scale)
            if nf0:
                # fault rows: the scale factors of the two adjacent matrix cells
                assert fs is not None
                own = np.flatnonzero(fs.dof < nf0)
                sd = self._dof_of_cell[fs.side[own]]
                sc_all = scale_f.x.array / dt
                fsc = np.zeros(nf0)
                fsc[fs.dof[own]] = 0.5 * (sc_all[sd[:, 0]] + sc_all[sd[:, 1]])
                off = n0 * nb
                for i in range(n_mass):
                    res.append(np.abs(arr[off + i * nf0 : off + (i + 1) * nf0]) / fsc)
                area = np.zeros(nf0)
                area[fs.dof[own]] = fs.area[own]
                res.append(np.abs(arr[off + 2 * nf0 : off + 3 * nf0]) / area)
                if self._ld:
                    iY = self._iY
                    res.append(np.abs(arr[off + iY * nf0 : off + (iY + 1) * nf0]) / area)
                if self.therm is not None:
                    es_all = (1.0 - self.phi.x.array) * self.rcs.x.array / dt
                    fes = np.zeros(nf0)
                    fes[fs.dof[own]] = 0.5 * (es_all[sd[:, 0]] + es_all[sd[:, 1]])
                    iT = self._iT
                    res.append(np.abs(arr[off + iT * nf0 : off + (iT + 1) * nf0]) / fes)
            rmax = comm.allreduce(max(float(np.max(r)) if r.size else 0.0 for r in res), op=MPI.MAX)
            result.residuals.append(rmax)
            if ns.verbose and comm.rank == 0:
                # per-block maxima and their local index (diagnosis)
                parts = [
                    f"{i}:{float(np.max(r)):.2e}@{int(np.argmax(r))}"
                    for i, r in enumerate(res)
                    if r.size
                ]
                print("    blocks " + " ".join(parts), flush=True)
            reuse = (
                ns.reuse_factorization
                and ksp_keep is not None
                and n_reuse < ns.reuse_max
                and it <= ns.reuse_until * ns.max_iterations
                and len(result.residuals) >= 2
                and rmax <= ns.reuse_contraction * result.residuals[-2]
            )
            pkg = default_lu_package()
            if reuse:
                A, ksp = a_keep, ksp_keep
                n_reuse += 1
            else:
                if ksp_keep is not None:
                    ksp_keep.destroy()
                    if a_keep is not self._A:
                        a_keep.destroy()
                    ksp_keep = a_keep = None
                A = self.assemble_jacobian()
                ksp = self._newton_ksp(comm, A, pkg)
                n_reuse = 0
                self.n_factorizations = getattr(self, "n_factorizations", 0) + 1
                if ns.reuse_factorization:
                    ksp_keep, a_keep = ksp, A
            dx = b.duplicate()
            b.scale(-1.0)
            ksp.solve(b, dx)
            if os.environ.get("GEOSIMUX_LD_IR", "") == "1" and not reuse:  # diagnostic switch
                # two steps of iterative refinement of the linear solve; with p_l of order
                # p_c (up to 1 GPa) next to saturations of order 1 the LU backward error otherwise
                # sets a residual floor above the component-balance tolerance
                rr, cc, ax = b.duplicate(), b.duplicate(), b.duplicate()
                for _ in range(2):
                    A.mult(dx, ax)
                    b.copy(rr)
                    rr.axpy(-1.0, ax)
                    ksp.solve(rr, cc)
                    dx.axpy(1.0, cc)
                for v in (rr, cc, ax):
                    v.destroy()
            d = np.asarray(dx.getArray(readonly=True), dtype=np.float64)
            bad = comm.allreduce(int(not np.all(np.isfinite(d))), op=MPI.SUM)
            if (
                bad
                and pkg == "mumps"
                and LU_FALLBACK
                and PETSc.Sys.hasExternalPackage("superlu_dist")
            ):
                # MUMPS returned a non-finite solution (B2-1b at n = 32 in
                # Docker AC-2b); the same system is solved once with SuperLU_dist
                ksp.destroy()
                ksp = _lu_ksp(comm, A, "superlu_dist")
                ksp.solve(b, dx)
                d = np.asarray(dx.getArray(readonly=True), dtype=np.float64)
                self.lu_fallbacks += 1
                if ns.reuse_factorization:
                    ksp_keep = ksp
            dp = d[:n0]
            ds = d[n0 : 2 * n0] if self.n_phases == 2 else np.zeros(n0)
            dxl = d[2 * n0 : 3 * n0] if self.comp is not None else np.zeros(n0)
            iY = self._iY
            dyg = d[iY * n0 : (iY + 1) * n0] if iY is not None else np.zeros(n0)
            iT = self._iT
            dT = d[iT * n0 : (iT + 1) * n0] if iT is not None else np.zeros(n0)
            n_jump = 0 if self.fmech is None else len(self.fmech.faults)
            du = d[nf : nf + nu * (1 + n_jump)]
            dfa = [d[n0 * nb + i * nf0 : n0 * nb + (i + 1) * nf0] for i in range(nb if nf0 else 0)]
            if nf0:
                dp = np.concatenate([dp, dfa[0]])
                ds = np.concatenate([ds, dfa[1]])
                dxl = np.concatenate([dxl, dfa[2]])
                dyg = np.concatenate([dyg, dfa[iY] if iY is not None else np.zeros(nf0)])
                dT = np.concatenate([dT, dfa[iT] if iT is not None else np.zeros(nf0)])
            finite = [bool(np.all(np.isfinite(a))) for a in (dp, ds, dxl, dT, du, dyg)]
            if not all(finite):
                result.reason = "non-finite update"
                break
            dpg = None
            if self._ld_active and self.n_phases == 2:
                # chop S_g in terms of ln p_c and keep the linearised gas-pressure update
                # δp_g = δp_l + (dp_c/dS_g) δS_g (the stored derivative is with respect to S_g), so a
                # chopped saturation step does not throw p_l
                pcv = self._sat["pc"][0].x.array[:n0]
                dpcv = self._sat["pc"][1].x.array[:n0]
                if nf0:
                    assert fs is not None
                    pcv = np.concatenate([pcv, fs._sat["pc"][0].x.array[:nf0]])
                    dpcv = np.concatenate([dpcv, fs._sat["pc"][1].x.array[:nf0]])
                dpg = dp + dpcv * ds
                cap = np.where(np.abs(dpcv) > 0.0,
                               ns.max_dlnpc * np.abs(pcv) / np.maximum(np.abs(dpcv), 1e-300), np.inf)
                ds = np.clip(np.clip(ds, -ns.max_ds, ns.max_ds), -cap, cap)
                dp = dpg - dpcv * ds
            # a diverging iterate (fault pressure −9e31 Pa in a rejected 10-day attempt
            # in Docker) is rejected before its properties are evaluated
            p_new = self.p.x.array[:n0] + dp[:n0]
            if nf0:
                assert fs is not None
                p_new = np.concatenate([p_new, fs.p.x.array[:nf0] + dp[n0:]])
            guard = P_GUARD_LD if self._ld else P_GUARD
            out_of_range = comm.allreduce(
                int(np.count_nonzero((p_new + self.p_ref < guard[0]) | (p_new + self.p_ref > guard[1]))),
                op=MPI.SUM
            )
            if out_of_range:
                result.reason = f"pressure iterate outside {guard} Pa in {out_of_range} cells"
                break
            ds = np.clip(ds, -ns.max_ds, ns.max_ds)
            if ns.s_keep > 0.0:
                s_old = self.s.x.array[:n0]
                if nf0:
                    assert fs is not None
                    s_old = np.concatenate([s_old, fs.s.x.array[:nf0]])
                s_lim = np.where(s_old > 0.0, (ns.s_keep - 1.0) * s_old, -np.inf)
                ds = np.maximum(ds, s_lim)
            if self.comp is not None:
                lim = self.comp.max_dx * self.comp.x_ref
                dxl = np.clip(dxl, -lim, lim)
                if self._ld:
                    ylim = self.comp.max_dy * self.comp.y_ref
                    dyg = np.clip(dyg, -ylim, ylim)
            if self.therm is not None:
                dT = np.clip(dT, -self.therm.max_dt_newton, self.therm.max_dt_newton)
            # matrix fields, then (with faults) the fault fields: owned dofs, then ghosts
            targets = [(self.p, self.s, self.x, self.Tf, 0, n0)]
            if nf0:
                assert fs is not None
                targets.append((fs.p, fs.s, fs.x, fs.Tf, n0, nf0))
            for fp_, fs_, fx_, ft_, o, n_ in targets:
                if dpg is not None:
                    # the gas pressure takes its Newton update and p_l follows from the
                    # exact p_c at the new S_g (p_g = p_l + p_c(S_g)); with p_c up to 1 GPa the
                    # linearised p_l update alone leaves p_g errors far above the flow potentials
                    owner = self if fp_ is self.p else fs
                    pc_old = owner._sat["pc"][0].x.array[:n_].copy()
                    s_new = fs_.x.array.copy()
                    s_new[:n_] += ds[o : o + n_]
                    pc_new = owner._pc_of(s_new)[:n_]
                    fp_.x.array[:n_] += dpg[o : o + n_] + pc_old - pc_new
                else:
                    fp_.x.array[:n_] += dp[o : o + n_]
                fs_.x.array[:n_] += ds[o : o + n_]
                fp_.x.scatter_forward()
                fs_.x.scatter_forward()
                if self.comp is not None:
                    fx_.x.array[:n_] += dxl[o : o + n_]
                    if self._ld:
                        fy_ = self.yv if fx_ is self.x else fs.yv
                        fy_.x.array[:n_] += dyg[o : o + n_]
                        fy_.x.scatter_forward()
                    fx_.x.scatter_forward()
                if self.therm is not None:
                    ft_.x.array[:n_] += dT[o : o + n_]
                    ft_.x.scatter_forward()
            if self.u is not None:
                self.u.x.array[:nu] += du[:nu]
                if self.fmech is not None:
                    for k, mf in enumerate(self.fmech.faults):
                        mf.uJ.x.array[:nu] += du[(1 + k) * nu : (2 + k) * nu]
                        mf.uJ.x.scatter_forward()
                self.u.x.scatter_forward()
            dpm = comm.allreduce(float(np.max(np.abs(dp))) if dp.size else 0.0, op=MPI.MAX)
            dsm = comm.allreduce(float(np.max(np.abs(ds))) if ds.size else 0.0, op=MPI.MAX)
            dum = comm.allreduce(float(np.max(np.abs(du))) if du.size else 0.0, op=MPI.MAX)
            dxm = comm.allreduce(float(np.max(np.abs(dxl))) if dxl.size else 0.0, op=MPI.MAX)
            dym = comm.allreduce(float(np.max(np.abs(dyg))) if dyg.size else 0.0, op=MPI.MAX)
            y_tol = self.comp.y_tol if self._ld else np.inf
            dtm = comm.allreduce(float(np.max(np.abs(dT))) if dT.size else 0.0, op=MPI.MAX)
            x_tol = self.comp.x_tol if self.comp is not None else np.inf
            t_tol = self.therm.t_tol if self.therm is not None else np.inf
            if not ns.reuse_factorization:
                ksp.destroy()
                if A is not self._A:
                    A.destroy()
            b.destroy()
            dx.destroy()
            # round-off floor of the scaled residual grows with Δt (fluxes ≫ storage); accept a
            # residual 1e-9 below the largest one of the step once the updates are converged
            r_ok = rmax <= max(ns.r_tol, ns.r_rel * max(result.residuals))
            # stagnation at the round-off floor of the linear solve (large Δt near equilibrium):
            # accept once the updates are converged, the residual no longer decreases and it is
            # below r_floor
            stalled = len(result.residuals) >= 2 and rmax >= 0.5 * result.residuals[-2]
            r_ok = r_ok or (stalled and rmax <= ns.r_floor)
            if ns.verbose and comm.rank == 0:
                print(
                    f"  it {it}: r {rmax:.2e} dp {dpm:.2e} dS {dsm:.2e} du {dum:.2e} "
                    f"dX {dxm:.2e} dT {dtm:.2e}",
                    flush=True,
                )
            p_tol = ns.p_tol
            if self._ld_active:
                # in a (nearly) dry cell p_l = p_g − p_c with p_c up to 1 GPa; the update of
                # p_l cannot fall below the round-off of numbers of that size, so the absolute
                # tolerance is floored at 1e-14 of the largest |p_l| (1e-5 Pa at 1 GPa)
                pmax = comm.allreduce(float(np.max(np.abs(self.p.x.array[:n0]), initial=0.0)), op=MPI.MAX)
                if nf0:
                    assert fs is not None
                    pmax = max(pmax, comm.allreduce(float(np.max(np.abs(fs.p.x.array[:nf0]), initial=0.0)), op=MPI.MAX))
                p_tol = max(p_tol, 1e-14 * pmax)
            upd_ok = dpm <= p_tol and dsm <= ns.s_tol and dum <= ns.u_tol
            if upd_ok and dxm <= x_tol and dym <= y_tol and dtm <= t_tol and r_ok:
                result.converged, result.iterations = True, it
                break
            result.iterations = it
        if ksp_keep is not None:
            ksp_keep.destroy()
            if a_keep is not self._A:
                a_keep.destroy()
        if result.converged:
            try:
                self.update_properties(clamp=True)
            except LocalSolveFailure as exc:
                result.converged, result.reason = False, f"constitutive update failed: {exc}"
            except PropertyRangeError as exc:
                result.converged, result.reason = False, f"property range: {exc}"
            sg = self.s.x.array[:n0]
            if nf0:
                assert fs is not None
                sg = np.concatenate([sg, fs.s.x.array[:nf0]])
            bad = comm.allreduce(
                int(np.count_nonzero((sg < -1e-10) | (sg > 1 + 1e-10))), op=MPI.SUM
            )
            if bad:
                result.converged, result.reason = False, f"{bad} cells with S_g outside [0, 1]"
            elif self.comp is not None:
                xl = self.x.x.array[:n0]
                xeq = self._bg._entries["x_eq"].value.x.array[:n0]
                if nf0:
                    assert fs is not None
                    xl = np.concatenate([xl, fs.x.x.array[:nf0]])
                    xeq = np.concatenate([xeq, fs._bg._entries["x_eq"].value.x.array[:nf0]])
                over = (sg <= 1e-10) & (xl > xeq + 1e-10)
                badx = comm.allreduce(int(np.count_nonzero((xl < -1e-12) | over)), op=MPI.SUM)
                if badx:
                    result.converged = False
                    result.reason = f"{badx} cells with X outside [0, X_eq] (gas absent)"
                elif self._ld:  # §3.5: Y in [0, Y_eq] where the liquid is absent
                    yv = self.yv.x.array[:n0]
                    yeq = self._y_eq_array(self)[:n0]
                    if nf0:
                        assert fs is not None
                        yv = np.concatenate([yv, fs.yv.x.array[:nf0]])
                        yeq = np.concatenate([yeq, self._y_eq_array(fs)[:nf0]])
                    dry = (1.0 - sg) <= 1e-10
                    bady = comm.allreduce(
                        int(np.count_nonzero((yv < -1e-12) | (dry & (yv > yeq + 1e-10)))), op=MPI.SUM
                    )
                    if bady:
                        result.converged = False
                        result.reason = f"{bady} cells with Y outside [0, Y_eq] (liquid absent)"
        elif not result.reason:
            result.reason = "Newton iteration limit"
        return result

    def run(
        self,
        t_end: float,
        dt: float,
        dt_min: float | None = None,
        callback: Callable[[TwoPhaseFV, StepResult], None] | None = None,
        growth: float = 1.0,
        dt_max: float | None = None,
        collapse_dt: float | None = None,
        on_collapse: Callable[[TwoPhaseFV, float], None] | None = None,
        h0: float | None = None,
    ) -> list[StepResult]:
        """Advance to t_end from step dt, halving a step that fails (down to dt_min).

        After a successful step the step grows by ``growth`` up to ``dt_max`` (default: no
        growth beyond dt; a halved step recovers by doubling). ``on_collapse(self, h)`` is called
        once, with the committed state restored, when a failure halves the step below
        ``collapse_dt`` (checkpoint of a pathological state). ``h0`` is the first
        step (default ``dt``; a restart passes the step the interrupted run would have taken,
        recorded as ``self.h_next`` before every callback)."""
        dt_min = dt * 1e-6 if dt_min is None else dt_min
        top = dt if dt_max is None else dt_max
        out = []
        h = dt if h0 is None else h0
        while self.t < t_end * (1 - 1e-12):
            h_try = min(h, t_end - self.t)
            r = self.step(h_try)
            if r.converged:
                out.append(r)
                h = min(top, max(2.0 * h_try if h_try < dt else h_try, h_try * growth))
                self.h_next = h
                if callback is not None:
                    callback(self, r)
            else:
                h = h_try / 2.0
                if collapse_dt is not None and on_collapse is not None and h < collapse_dt:
                    callback_collapse, on_collapse = on_collapse, None
                    callback_collapse(self, h)
                if h < dt_min:
                    raise RuntimeError(f"time step below {dt_min:g} at t = {self.t:g}: {r.reason}")
        return out

    # ======================================================================= output helpers
    def fault_values(self) -> dict[str, np.ndarray]:
        """Owned fault cells: centres, fault index, p_l, S_g, X_l, T (serial or per rank)."""
        fs = self.faults
        if fs is None:
            return {}
        own = np.flatnonzero(fs.dof < fs.n_own)
        d = fs.dof[own]
        return {
            "x": fs.centre[own].copy(),
            "fault": fs.fault_id[own].copy(),
            "p_l": fs.p.x.array[d] + self.p_ref,
            "s_g": fs.s.x.array[d].copy(),
            "x_l": fs.x.x.array[d].copy(),
            "T": fs.Tf.x.array[d].copy(),
        }

    def cell_values(self) -> dict[str, np.ndarray]:
        """Owned cell centroids, p_l, S_g (serial or per rank)."""
        n0 = self.V0.dofmap.index_map.size_local
        gdim = self.msh.geometry.dim
        return {
            "x": self.xc.x.array.reshape(-1, gdim)[:n0].copy(),
            "p_l": self.p.x.array[:n0] + self.p_ref,
            "s_g": self.s.x.array[:n0].copy(),
            "x_l": self.x.x.array[:n0].copy(),
            "T": self.Tf.x.array[:n0].copy(),
        }
