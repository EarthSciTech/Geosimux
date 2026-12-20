"""Proppant-pack law of a propped hydraulic fracture.

Aperture, pack porosity and permeability from the effective normal stress σ'_n and the
embedment history. Grains of diameter d = 2R in n_l layers; contacts per unit area 1/d² (regular
arrangement for the contact count), grain load F = σ'_n d².

* Hertz (Johnson 1985, ch. 4): approach δ = (9F²/(16 R_e E*²))^{1/3}, contact radius
  a_H² = R_e δ; grain–grain (R_e = R/2, 1/E* = 2(1 − ν_p²)/E_p) and grain–rock
  (R_e = R, 1/E* = (1 − ν_p²)/E_p + (1 − ν_r²)/E_r), rock share h_e = δ_gr (1 − ν_r²) E*_gr/E_r.
* Plastic embedment (rigid-plastic, Tabor 1951): h_p = max(0, (F/(πH) − a_H²)/d), irreversible.
* Creep embedment h_c = c_ℓ R γ with the scalar L2a-type contact law

      γ̇ = A Θ ⟨(p_m − R₀ − R_st)/σ_ref⟩ⁿ,   Ṙ_st = h_R (1 − R_st/ΔR) γ̇ − (Θ_R/τ_R) R_st,
      p_m = F/[π (a_H² + d (h_p + h_c))].

* a = n_l d − (n_l − 1) δ_gg − 2 δ_gr − 2 (h_p + h_c);
  φ_p = 1 − [(1 − φ₀) n_l d − 2 V_cap(h_e + h_p + h_c)/d²]/a, V_cap(h) = π h² (3R − h)/3;
  k_p = β_k d² φ_p³/[180 (1 − φ_p)²] (Kozeny–Carman), C = k_p a.

The instantaneous part (:func:`pack_response`) is complex-safe for complex-step derivatives in
σ'_n; plastic and creep embedment are history variables updated after converged steps
(:func:`update_embedment`).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]

GAS_CONSTANT = 8.314462618
"""J/(mol K), exact (SI 2019); local, as `fractures` may not import `fluids` (layering)."""

SIGMA_MIN = 1e4
"""Below σ'_n = SIGMA_MIN [Pa] the Hertz approaches fall linearly to 0 at σ'_n = 0 (dδ/dσ ∝ σ^{−1/3}
is unbounded at 0); a tensile σ'_n leaves the pack unloaded."""


@dataclass(frozen=True)
class ContactCreep:
    """Scalar contact-creep law with the structure of L2a: A [1/s], n, σ_ref [Pa],
    threshold R₀ [Pa], hardening modulus h_R [Pa], saturation R_sat [Pa] (None: linear),
    static recovery time τ_R [s] (None: none), length factor c_ℓ (h_c = c_ℓ R γ), activation
    energies of creep and recovery [J/mol] at the reference temperature t0 [K]."""

    a: float
    n: float
    sigma_ref: float
    r0: float = 0.0
    h_r: float = 0.0
    r_sat: float | None = None
    tau_r: float | None = None
    c_l: float = 1.0
    q_c: float = 0.0
    q_r: float = 0.0
    t0: float = 293.15

    def theta(self, q: float, t: Any) -> Any:
        return np.exp(-q / GAS_CONSTANT * (1.0 / np.asarray(t, float) - 1.0 / self.t0))


@dataclass(frozen=True)
class ProppantPack:
    """Proppant pack and fracture face (SI units)."""

    d: float
    """Grain diameter [m]."""
    layers: float
    """Number of grain layers n_l ≥ 1."""
    phi0: float
    """Unstressed pack porosity."""
    e_p: float
    nu_p: float
    e_r: float
    nu_r: float
    hardness: float | None = None
    """Indentation hardness of the fracture face [Pa]; None: no plastic embedment."""
    beta_k: float = 1.0
    """Multiplier of the Kozeny–Carman permeability (calibration)."""
    creep: ContactCreep | None = None
    phi_min: float = 0.02
    """Lower bound of the pack porosity (Kozeny–Carman is singular at 0)."""

    def __post_init__(self) -> None:
        if self.layers < 1.0 or not 0.0 < self.phi0 < 1.0 or self.d <= 0.0:
            raise ValueError("invalid proppant pack")

    @property
    def a0(self) -> float:
        """Unstressed aperture n_l d [m]."""
        return self.layers * self.d

    @property
    def e_gg(self) -> float:
        return self.e_p / (2.0 * (1.0 - self.nu_p**2))

    @property
    def e_gr(self) -> float:
        return 1.0 / ((1.0 - self.nu_p**2) / self.e_p + (1.0 - self.nu_r**2) / self.e_r)


def hertz_approach(force: Any, r_e: float, e_star: float) -> Any:
    """Hertz approach δ = (9F²/(16 R_e E*²))^{1/3} (complex-safe for F > 0)."""
    return (9.0 * force**2 / (16.0 * r_e * e_star**2)) ** (1.0 / 3.0)


def _cap(h: Any, r: float) -> Any:
    return math.pi * h**2 * (3.0 * r - h) / 3.0


def pack_response(
    pack: ProppantPack, sn_eff: Any, h_p: Any = 0.0, h_c: Any = 0.0
) -> dict[str, Any]:
    """Aperture a, porosity φ_p, permeability k_p, conductivity C and the Hertz terms at σ'_n.

    Below SIGMA_MIN the Hertz approaches are scaled linearly to zero (exact Hertz above it);
    only real parts decide the branch, so complex steps pass through."""
    s = np.asarray(sn_eff)
    sr = np.real(s)
    s_h = np.where(sr >= SIGMA_MIN, s, SIGMA_MIN + 0.0 * s)
    scale = np.where(sr >= SIGMA_MIN, 1.0 + 0.0 * s, np.where(sr > 0.0, s / SIGMA_MIN, 0.0 * s))
    r = 0.5 * pack.d
    force = s_h * pack.d**2
    d_gg = hertz_approach(force, 0.5 * r, pack.e_gg) * scale
    d_gr = hertz_approach(force, r, pack.e_gr) * scale
    force = force * scale
    h_e = d_gr * (1.0 - pack.nu_r**2) / pack.e_r * pack.e_gr
    a = pack.a0 - (pack.layers - 1.0) * d_gg - 2.0 * d_gr - 2.0 * (h_p + h_c)
    v_s = (1.0 - pack.phi0) * pack.a0 - 2.0 * _cap(h_e + h_p + h_c, r) / pack.d**2
    phi = 1.0 - v_s / a
    phi = np.where(np.real(phi) > pack.phi_min, phi, pack.phi_min + 0.0 * phi)
    k = pack.beta_k * pack.d**2 * phi**3 / (180.0 * (1.0 - phi) ** 2)
    return {
        "a": a,
        "phi": phi,
        "k": k,
        "cond": k * a,
        "force": force,
        "d_gr": d_gr,
        "a_h2": r * d_gr,
        "h_e": h_e,
    }


def pack_stress(
    pack: ProppantPack, aperture: Any, h_p: Any = 0.0, h_c: Any = 0.0, tol: float = 1e-14
) -> tuple[FloatArray, FloatArray]:
    """Inverse of the pack law: σ'_n with a_pack(σ'_n) = a, and dσ'_n/da.

    σ'_n = 0 and the derivative 0 where a ≥ a_pack(0) (contact lost). Safeguarded Newton on
    the monotone a_pack(σ'_n)."""
    a = np.asarray(aperture, dtype=float)
    a_free = np.asarray(pack_response(pack, np.zeros_like(a), h_p, h_c)["a"], dtype=float)
    contact = a < a_free
    lo = np.zeros_like(a)
    hi = np.full_like(a, 1e8)
    for _ in range(60):  # bracket: a_pack(hi) < a
        ah = np.asarray(pack_response(pack, hi, h_p, h_c)["a"], dtype=float)
        need = contact & (ah >= a)
        if not need.any():
            break
        hi = np.where(need, 4.0 * hi, hi)
    x = np.where(contact, 0.5 * hi, 0.0)
    eta = 1e-30
    da = np.ones_like(a)
    for _ in range(200):
        r = pack_response(pack, x + 1j * eta, h_p, h_c)["a"]
        f = np.real(r) - a  # decreasing in σ'
        da = np.imag(r) / eta
        lo = np.where(contact & (f > 0.0), x, lo)
        hi = np.where(contact & (f <= 0.0), x, hi)
        with np.errstate(divide="ignore", invalid="ignore"):
            xn = x - f / da
        bad = ~np.isfinite(xn) | (xn <= lo) | (xn >= hi)
        xn = np.where(bad, 0.5 * (lo + hi), xn)
        conv = np.abs(xn - x) <= tol * np.maximum(np.abs(xn), 1.0)
        x = np.where(contact, xn, 0.0)
        if np.all(conv | ~contact):
            break
    r = pack_response(pack, x + 1j * eta, h_p, h_c)["a"]
    da = np.imag(r) / eta
    with np.errstate(divide="ignore"):
        dsda = np.where(contact, 1.0 / da, 0.0)
    return x, dsda


def plastic_depth(pack: ProppantPack, sn_eff: Any) -> FloatArray:
    """Rigid-plastic rock indentation at σ'_n (no history): max(0, (F/(πH) − a_H²)/d)."""
    if pack.hardness is None:
        return np.zeros(np.shape(sn_eff))
    rsp = pack_response(pack, np.real(np.asarray(sn_eff, dtype=float)))
    h = (rsp["force"] / (math.pi * pack.hardness) - rsp["a_h2"]) / pack.d
    return np.asarray(np.maximum(h, 0.0), dtype=float)


@dataclass
class EmbedmentState:
    """History of plastic and creep embedment per fracture segment."""

    h_p: FloatArray
    gamma: FloatArray
    r_st: FloatArray

    @classmethod
    def zeros(cls, n: int) -> EmbedmentState:
        return cls(np.zeros(n), np.zeros(n), np.zeros(n))

    def h_c(self, pack: ProppantPack) -> FloatArray:
        c_l = pack.creep.c_l if pack.creep is not None else 0.0
        return np.asarray(c_l * 0.5 * pack.d * self.gamma, dtype=float)

    def copy(self) -> EmbedmentState:
        return EmbedmentState(self.h_p.copy(), self.gamma.copy(), self.r_st.copy())


def update_embedment(
    pack: ProppantPack,
    state: EmbedmentState,
    sn_eff: FloatArray,
    temperature: FloatArray,
    dt: float,
    tol: float = 1e-14,
) -> EmbedmentState:
    """Backward-Euler update over dt at the end-of-step σ'_n and T: plastic first (historical
    maximum), then creep (L2a structure, no-flow branch with static recovery)."""
    sn = np.asarray(sn_eff, dtype=float)
    out = state.copy()
    out.h_p = np.maximum(state.h_p, plastic_depth(pack, sn))
    cr = pack.creep
    if cr is None or dt <= 0.0:
        return out
    rsp = pack_response(pack, sn)
    force, a_h2 = rsp["force"], rsp["a_h2"]
    r = 0.5 * pack.d
    th_c = cr.theta(cr.q_c, temperature)
    rho = dt * cr.theta(cr.q_r, temperature) / cr.tau_r if cr.tau_r else np.zeros_like(sn)
    dr = math.inf if cr.r_sat is None else cr.r_sat - cr.r0

    def drag(dg: FloatArray) -> FloatArray:
        return (state.r_st + cr.h_r * dg) / (1.0 + cr.h_r * dg / dr + rho)

    def pm(dg: FloatArray) -> FloatArray:
        h_c = cr.c_l * r * (state.gamma + dg)
        return force / np.maximum(math.pi * (a_h2 + pack.d * (out.h_p + h_c)), 1e-300)

    def g(dg: FloatArray) -> FloatArray:
        rate = (dg / (dt * cr.a * th_c)) ** (1.0 / cr.n)
        return (pm(dg) - cr.r0 - drag(dg)) / cr.sigma_ref - rate

    zero = np.zeros_like(sn)
    over0 = (pm(zero) - cr.r0 - drag(zero)) / cr.sigma_ref
    flow = over0 > 0.0
    lo = np.zeros_like(sn)
    hi = np.where(flow, dt * cr.a * th_c * np.maximum(over0, 0.0) ** cr.n, 0.0)
    x = 0.5 * (lo + hi)
    # safeguarded Newton (g decreases in Δγ): bracket kept by sign, bisection when outside
    for _ in range(200):
        gx = g(x)
        hstep = np.maximum(1e-8 * np.maximum(x, 1e-300), 1e-300)
        dg = (g(x + hstep) - gx) / hstep
        lo = np.where(gx > 0.0, x, lo)
        hi = np.where(gx > 0.0, hi, x)
        with np.errstate(divide="ignore", invalid="ignore"):
            xn = x - gx / dg
        bad = ~np.isfinite(xn) | (xn <= lo) | (xn >= hi)
        xn = np.where(bad, 0.5 * (lo + hi), xn)
        conv = np.abs(xn - x) <= tol * np.maximum(hi, 1e-300)
        x = np.where(flow, xn, 0.0)
        if np.all(conv | ~flow):
            break
    out.gamma = state.gamma + x
    out.r_st = drag(x)
    return out


__all__ = [
    "SIGMA_MIN",
    "ContactCreep",
    "EmbedmentState",
    "ProppantPack",
    "hertz_approach",
    "pack_response",
    "pack_stress",
    "plastic_depth",
    "update_embedment",
]
