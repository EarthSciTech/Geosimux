"""Interface constitutive law, hydraulics and the solver-facing interface bundle.

Two implementations of the same contact–friction–dilation law:

- :func:`return_map_numpy`: vectorised NumPy reference, used by the semi-analytic benchmark
  references and the interface point driver. It shares no code with the UFL path.
- :func:`traction_ufl`: the same closed-form return map in UFL, used inside the coupled residual.
  ``ufl.derivative`` of it is the consistent (semismooth) tangent.

Conventions: jump J = u⁺ − u⁻; N from − to +; σ′_N compression positive; effective traction t′
tension positive; total traction t = t′ − α_f p N.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np

from geosimux.fractures.geometry import InterfaceGeometry

TAU_EPS = 1e-6
"""Regularisation of |τ^tr| (Pa) in the UFL return map; negligible against any traction."""

OPEN, STICK, SLIP = 0, 1, 2


@dataclass(frozen=True)
class InterfaceLaw:
    """Linear elastic contact, Coulomb friction with tension cut-off, dilation, optional rate.

    Parameters
    ----------
    kn, kt
        Normal and shear stiffness [Pa/m] (physical joint stiffness or penalty).
    friction
        Friction coefficient μ = tan φ [-].
    cohesion
        c [Pa] (≥ 0).
    tensile_strength
        σ_t [Pa] (≥ 0): the interface opens when σ′_N^tr < −σ_t.
    tan_dilation
        tan ψ [-], must not exceed μ (non-negative dissipation).
    max_dilation_slip
        κ_max [m]: dilation stops once the cumulative slip κ reaches it.
    viscosity
        η [Pa·s/m]: 0 rate-independent; > 0 Perzyna-type rate dependence.
    biot
        α_f [-] in t = t′ − α_f p N.
    """

    kn: float
    kt: float
    friction: float
    cohesion: float = 0.0
    tensile_strength: float = 0.0
    tan_dilation: float = 0.0
    max_dilation_slip: float = math.inf
    viscosity: float = 0.0
    biot: float = 1.0

    def __post_init__(self) -> None:
        if self.kn <= 0.0 or self.kt <= 0.0:
            raise ValueError("interface stiffnesses must be positive")
        if self.friction < 0.0 or self.cohesion < 0.0 or self.tensile_strength < 0.0:
            raise ValueError("friction, cohesion and tensile strength must be non-negative")
        if self.tan_dilation < 0.0 or self.tan_dilation > self.friction:
            raise ValueError("require 0 <= tan(ψ) <= μ (non-negative plastic dissipation)")
        if self.viscosity < 0.0 or self.max_dilation_slip <= 0.0:
            raise ValueError("viscosity must be >= 0 and max_dilation_slip > 0")


@dataclass(frozen=True)
class InterfaceHydraulics:
    """Aperture and transmissivity of a conductive interface."""

    a0: float
    """Mechanical aperture at the initial state [m]."""
    a_res: float
    """Residual aperture [m] (> 0)."""
    hydraulic_law: Literal["identity", "ratio"] = "identity"
    ratio: float = 1.0
    include_heat: bool = True
    """Fracture-fluid heat capacity, advection and conduction on Γ."""

    def __post_init__(self) -> None:
        if self.a_res <= 0.0 or self.a0 < self.a_res:
            raise ValueError("require a_res > 0 and a0 >= a_res")
        if self.hydraulic_law == "ratio" and not 0.0 < self.ratio <= 1.0:
            raise ValueError("hydraulic/mechanical aperture ratio must lie in (0, 1]")


@dataclass
class Interface:
    """One discontinuity: geometry + law (+ hydraulics) as given to ``THMProblem``."""

    geometry: InterfaceGeometry
    law: InterfaceLaw
    hydraulics: InterfaceHydraulics | None = None
    fluid_pressure: Any = None
    """Optional prescribed interface fluid pressure (number or Waveform) replacing the trace of
    the matrix pressure in t = t′ − α_f p N (mechanics-only problems, e.g. Sneddon)."""
    data: dict[str, Any] = field(default_factory=dict)
    """Filled by ``THMProblem``: field name, state functions, measures."""

    @property
    def name(self) -> str:
        return self.geometry.name


# ============================================================================ NumPy reference
def return_map_numpy(
    law: InterfaceLaw,
    jump: np.ndarray,
    normal: np.ndarray,
    sp: np.ndarray,
    gd: np.ndarray,
    kappa: np.ndarray,
    t0: np.ndarray,
    dt: float,
) -> dict[str, np.ndarray]:
    """Closed-form backward-Euler return map at points (arrays (n, d) / (n,)).

    Returns effective traction ``t_eff`` (n, d), ``sigma_n`` (σ′_N, compression +), ``tau``,
    the updated ``sp``, ``gd``, ``kappa``, the multiplier ``dlam``, the ``mode``
    (0 open, 1 stick, 2 slip), the trial yield value ``f_trial`` and its scale
    ``yield_scale`` = |c + μσ′_N^tr| (to identify states on the yield surface).
    """
    J = np.atleast_2d(np.asarray(jump, dtype=float))
    N = np.atleast_2d(np.asarray(normal, dtype=float))
    sp = np.atleast_2d(np.asarray(sp, dtype=float))
    t0 = np.atleast_2d(np.asarray(t0, dtype=float))
    gd = np.atleast_1d(np.asarray(gd, dtype=float))
    kappa = np.atleast_1d(np.asarray(kappa, dtype=float))
    gN = np.einsum("nd,nd->n", J, N)
    s = J - gN[:, None] * N
    sigN0 = -np.einsum("nd,nd->n", t0, N)
    tau0 = t0 + sigN0[:, None] * N
    sigN_tr = sigN0 - law.kn * (gN - gd)
    tau_tr = tau0 + law.kt * (s - sp)
    tnorm = np.linalg.norm(tau_tr, axis=1)
    tanpsi = np.where(kappa < law.max_dilation_slip, law.tan_dilation, 0.0)
    f_tr = tnorm - (law.cohesion + law.friction * sigN_tr)
    visc = 0.0 if law.viscosity == 0.0 else (law.viscosity / dt if dt > 0.0 else math.inf)
    denom = law.kt + law.friction * law.kn * tanpsi + visc
    dlam = np.where(f_tr > 0.0, f_tr / denom, 0.0)
    # open: tensile trial state (strictly below: a stress-free closed interface counts as closed)
    # AND no admissible contact-slip state. With dilation the slip return raises σ′_N by
    # k_n tanψ Δλ, so a tensile trial state can still end in compressive contact
    sigN_slip = sigN_tr + law.kn * tanpsi * dlam
    slip_contact = (f_tr > 0.0) & (sigN_slip >= -law.tensile_strength)
    is_open = (sigN_tr < -law.tensile_strength) & ~slip_contact
    dlam = np.where(is_open, 0.0, dlam)
    m = tau_tr / np.maximum(tnorm, 1e-300)[:, None]
    sigN = sigN_tr + law.kn * tanpsi * dlam
    tau = tau_tr - (law.kt * dlam)[:, None] * m
    t_eff = -sigN[:, None] * N + tau
    t_eff = np.where(is_open[:, None], 0.0, t_eff)
    sigN = np.where(is_open, 0.0, sigN)
    tau = np.where(is_open[:, None], 0.0, tau)
    sp_new = np.where(is_open[:, None], s + tau0 / law.kt, sp + dlam[:, None] * m)
    gd_new = np.where(is_open, gd, gd + tanpsi * dlam)
    kappa_new = np.where(is_open, kappa, kappa + dlam)
    mode = np.where(is_open, OPEN, np.where(dlam > 0.0, SLIP, STICK))
    return {
        "t_eff": t_eff,
        "sigma_n": sigN,
        "tau": tau,
        "sp": sp_new,
        "gd": gd_new,
        "kappa": kappa_new,
        "dlam": dlam,
        "mode": mode,
        "f_trial": np.where(is_open, 0.0, f_tr),
        "yield_scale": np.abs(law.cohesion + law.friction * sigN_tr) + 1e-300,
    }


def apertures_numpy(
    hyd: InterfaceHydraulics, normal_jump: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """(a_m, a_h) for a normal jump g_N measured from the initial state."""
    am = np.maximum(hyd.a_res, hyd.a0 + np.asarray(normal_jump, dtype=float))
    ah = am if hyd.hydraulic_law == "identity" else hyd.ratio * am
    return am, ah


# ============================================================================ UFL
@dataclass
class UFLLaw:
    """UFL expressions of the return map at the current state (one interface)."""

    t_eff: Any
    t_total: Any
    sigma_n: Any
    tau: Any
    dlam: Any
    mode: Any
    sp_new: Any
    gd_new: Any
    kappa_new: Any
    gN: Any


def traction_ufl(
    law: InterfaceLaw,
    jump: Any,
    normal: Any,
    sp: Any,
    gd: Any,
    kappa: Any,
    t0: Any,
    pressure: Any,
    dt: Any,
) -> UFLLaw:
    """The return map of :func:`return_map_numpy` as UFL expressions (same formulas)."""
    import ufl

    N = normal
    gN = ufl.dot(jump, N)
    s = jump - gN * N
    sigN0 = -ufl.dot(t0, N)
    tau0 = t0 + sigN0 * N
    sigN_tr = sigN0 - law.kn * (gN - gd)
    tau_tr = tau0 + law.kt * (s - sp)
    tnorm = ufl.sqrt(ufl.dot(tau_tr, tau_tr) + TAU_EPS**2)
    if math.isfinite(law.max_dilation_slip):
        tanpsi = ufl.conditional(ufl.lt(kappa, law.max_dilation_slip), law.tan_dilation, 0.0)
    else:
        tanpsi = law.tan_dilation
    # tnorm ≥ τ_ε: subtracting it keeps a traction-free, stress-free node in stick (f = 0)
    f_tr = tnorm - TAU_EPS - (law.cohesion + law.friction * sigN_tr)
    denom = law.kt + law.friction * law.kn * tanpsi
    if law.viscosity > 0.0:
        # Δt = 0 (initial elastic step): no rate-dependent slip
        denom = denom + ufl.conditional(
            ufl.gt(dt, 0.0), law.viscosity / ufl.max_value(dt, 1e-300), 1e300
        )
    dlam_c = ufl.conditional(ufl.gt(f_tr, 0.0), f_tr / denom, 0.0)
    slip_contact = ufl.And(
        ufl.gt(f_tr, 0.0), ufl.ge(sigN_tr + law.kn * tanpsi * dlam_c, -law.tensile_strength)
    )
    is_open = ufl.And(ufl.lt(sigN_tr, -law.tensile_strength), ufl.Not(slip_contact))
    dlam = ufl.conditional(is_open, 0.0, dlam_c)
    m = tau_tr / tnorm
    sigN = sigN_tr + law.kn * tanpsi * dlam
    tau = tau_tr - law.kt * dlam * m
    zero = 0.0 * N
    t_eff = ufl.conditional(is_open, zero, -sigN * N + tau)
    t_total = t_eff - law.biot * pressure * N
    mode = ufl.conditional(
        is_open, float(OPEN), ufl.conditional(ufl.gt(dlam, 0.0), float(SLIP), float(STICK))
    )
    sp_new = ufl.conditional(is_open, s + tau0 / law.kt, sp + dlam * m)
    gd_new = ufl.conditional(is_open, gd, gd + tanpsi * dlam)
    kappa_new = ufl.conditional(is_open, kappa, kappa + dlam)
    return UFLLaw(
        t_eff=t_eff,
        t_total=t_total,
        sigma_n=ufl.conditional(is_open, 0.0, sigN),
        tau=ufl.conditional(is_open, zero, tau),
        dlam=dlam,
        mode=mode,
        sp_new=sp_new,
        gd_new=gd_new,
        kappa_new=kappa_new,
        gN=gN,
    )


def apertures_ufl(hyd: InterfaceHydraulics, gN: Any) -> tuple[Any, Any]:
    """(a_m, a_h) in UFL."""
    import ufl

    am = ufl.max_value(hyd.a_res, hyd.a0 + gN)
    ah = am if hyd.hydraulic_law == "identity" else hyd.ratio * am
    return am, ah
