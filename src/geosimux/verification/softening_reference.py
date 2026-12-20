"""Independent 1D references for nonlocal softening plasticity and dilatant damage.

A bar 0 ≤ z ≤ L in uniaxial stress, with ν = 0 and Drucker–Prager coefficients
η = ξ = η̄ = √3/2. Under uniaxial tension these make the lateral plastic strain
vanish and give Δε^p_zz = Δε_v^p = Δᾱ = Δκ and the yield stress σ_y = c. The bar is then
exactly 1D:

* mode ``"plastic"``: σ = E(ε − ε^p) ≤ c(κ̂), κ̂ = m κ̄ + (1 − m) κ,
  c = c_res + (c₀ − c_res) exp(−κ̂/κ_s); κ̄ − ℓ² κ̄″ = κ (κ local, accumulated);
* mode ``"dilatant"``: linear hardening σ̃ = E(ε − ε^p) ≤ c₀ + H κ; ζ = κ (accumulated plastic
  dilation); κ_v = max(κ_v,n, ζ̄), ζ̄ − ℓ² ζ̄″ = ζ; D = D_max (1 − exp(−⟨κ_v − ζ₀⟩/ζ_D));
  σ = (1 − D) σ̃.

The strength is reduced by ``weak`` for z < z_weak. The bar is displacement-controlled:
u(0) = 0, u(L) = u_end t.

Discretisation: linear elements for u and the nonlocal variable, two-point Gauss quadrature,
a monolithic Newton with the exact tangent (incl. the dependence of the local source on the
nonlocal variable), sparse direct solves and uniform steps. This module shares no code with the
FEM path or with ``constitutive/``; it is the independent reference of F-P2 and F-D5.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

import numpy as np


@dataclass(frozen=True)
class SofteningBar:
    """Parameters of the softening bar."""

    young: float = 7.5e9
    c0: float = 2.0e6
    c_res: float = 0.0
    kappa_s: float = 2.0e-3
    over_nonlocal: float = 1.0
    zeta0: float = 0.0
    zeta_d: float = 2.0e-3
    h_hardening: float = 1.5e8
    """Linear hardening H of the dilatant mode [Pa]; perfect plasticity is singular at onset."""
    d_max: float = 0.999
    length_scale: float = 0.01
    bar_length: float = 0.25
    weak: float = 0.95
    z_weak: float = 0.25 / 16
    u_end: float = 1.2e-3


def solve_softening_bar(
    bar: SofteningBar,
    mode: Literal["plastic", "dilatant"],
    n_elements: int,
    steps: int,
    *,
    max_newton: int = 60,
) -> dict[str, Any]:
    """Solve the 1D bar; return energy, peak, final stress and the plastic-zone width.

    Raises ``RuntimeError`` if Newton fails in a step.
    """
    import scipy.sparse as sp
    import scipy.sparse.linalg as spl

    n = int(n_elements)
    nd = n + 1
    h = bar.bar_length / n
    gp = np.array([-1.0, 1.0]) / np.sqrt(3.0)
    shape = np.stack([(1.0 - gp) / 2.0, (1.0 + gp) / 2.0], axis=1)
    dshape = np.array([-1.0, 1.0]) / h
    x = np.linspace(0.0, bar.bar_length, nd)
    zg = x[:-1, None] + h * (1.0 + gp[None, :]) / 2.0
    c0 = np.where(zg < bar.z_weak, bar.weak * bar.c0, bar.c0)
    conn = np.stack([np.arange(n), np.arange(1, nd)], axis=1)
    dofs = np.concatenate([conn, conn + nd], axis=1)
    rows = np.repeat(dofs, 4, axis=1).ravel()
    cols = np.tile(dofs, (1, 4)).ravel()
    jw = h / 2.0
    ell2 = bar.length_scale**2
    E = bar.young
    m = bar.over_nonlocal
    eps_p = np.zeros((n, 2))
    kap = np.zeros((n, 2))  # local accumulated κ (= ε^p)
    kap_v = np.zeros((n, 2))  # dilatant damage history
    sol = np.zeros(2 * nd)

    def cohesion(c0e: np.ndarray, k: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        e = np.exp(-k / bar.kappa_s)
        return bar.c_res + (c0e - bar.c_res) * e, -(c0e - bar.c_res) / bar.kappa_s * e

    def local(eps: np.ndarray, kb: np.ndarray) -> tuple[np.ndarray, ...]:
        """Stress, source and their derivatives in ε and in the nonlocal variable."""
        sig_tr = E * (eps[:, None] - eps_p)
        if mode == "plastic":
            c, _dc = cohesion(c0, m * kb + (1.0 - m) * kap)
            plast = sig_tr > c
            dl = np.zeros_like(sig_tr)
            for _ in range(60):  # scalar Newton per point (exact for linear laws)
                cc, dcc = cohesion(c0, m * kb + (1.0 - m) * (kap + dl))
                r = sig_tr - E * dl - cc
                dr = -E - (1.0 - m) * dcc
                step = np.where(plast, -r / dr, 0.0)
                dl = np.maximum(dl + step, 0.0)
                if np.max(np.abs(step)) <= 1e-15:
                    break
            cc, dcc = cohesion(c0, m * kb + (1.0 - m) * (kap + dl))
            den = E + (1.0 - m) * dcc
            dl_de = np.where(plast, E / den, 0.0)
            dl_dk = np.where(plast, -m * dcc / den, 0.0)
            sig = sig_tr - E * dl
            return sig, E - E * dl_de, -E * dl_dk, kap + dl, dl_de, dl_dk, dl, np.zeros_like(sig)
        # dilatant: linear hardening c0 + H κ, damage from ζ̄
        hh = bar.h_hardening
        plast = sig_tr > c0 + hh * kap
        dl = np.where(plast, (sig_tr - c0 - hh * kap) / (E + hh), 0.0)
        sig_t = sig_tr - E * dl
        dst_de = np.where(plast, E * hh / (E + hh), E)
        # over-nonlocal driver ζ̂ = m ζ̄ + (1 − m) ζ
        zl = kap + dl
        zh = m * kb + (1.0 - m) * zl
        kv = np.maximum(kap_v, zh)
        load = zh > kap_v
        on = kv > bar.zeta0
        ex = np.exp(-np.maximum(kv - bar.zeta0, 0.0) / bar.zeta_d)
        dmg = np.where(on, bar.d_max * (1.0 - ex), 0.0)
        ddmg = np.where(on & load, bar.d_max / bar.zeta_d * ex, 0.0)
        sig = (1.0 - dmg) * sig_t
        src_de = np.where(plast, E / (E + hh), 0.0)
        return (
            sig,
            (1.0 - dmg) * dst_de - sig_t * ddmg * (1.0 - m) * src_de,
            -sig_t * ddmg * m,
            kap + dl,
            src_de,
            np.zeros_like(sig),
            dl,
            dmg,
        )

    def evaluate(sol: np.ndarray) -> tuple[np.ndarray, Any, tuple[np.ndarray, ...]]:
        ue, ke = sol[conn], sol[conn + nd]
        eps = ue @ dshape
        kb = ke @ shape.T
        out = local(eps, kb)
        sig, ds_de, ds_dk, src, dsrc_de, dsrc_dk = out[:6]
        res = np.zeros(2 * nd)
        np.add.at(res, conn, (sig.sum(axis=1) * jw)[:, None] * dshape[None, :])
        rk = (kb - src) @ shape * jw + ell2 * (ke @ dshape)[:, None] * dshape[None, :] * (2.0 * jw)
        np.add.at(res, conn + nd, rk)
        k_e = np.zeros((n, 4, 4))
        k_e[:, :2, :2] = (ds_de.sum(axis=1) * jw)[:, None, None] * np.outer(dshape, dshape)[None]
        k_e[:, :2, 2:] = np.einsum("a,ng,gb->nab", dshape, ds_dk * jw, shape)
        k_e[:, 2:, 2:] = (
            np.einsum("ng,ga,gb->nab", 1.0 - dsrc_dk, shape, shape) * jw
            + (ell2 * np.outer(dshape, dshape) * 2.0 * jw)[None]
        )
        k_e[:, 2:, :2] = -np.einsum("ng,ga,b->nab", dsrc_de, shape, dshape) * jw
        jac = sp.csr_matrix((k_e.ravel(), (rows, cols)), shape=(2 * nd, 2 * nd))
        return res, jac, out

    fixed = np.array([0, nd - 1])
    free = np.setdiff1d(np.arange(2 * nd), fixed)
    us, force = [0.0], [0.0]
    newton = []
    out: tuple[np.ndarray, ...] = ()
    for s in range(1, steps + 1):
        # predictor: the end-displacement increment spread linearly over the bar
        sol[:nd] += (bar.u_end * s / steps - sol[nd - 1]) * x / bar.bar_length
        for it in range(max_newton):
            res, jac, out = evaluate(sol)
            ru = float(np.linalg.norm(res[1 : nd - 1]))
            rk = float(np.linalg.norm(res[nd:]))
            if it > 0 and ru <= 1e-9 * bar.c0 and rk <= 1e-12 * np.sqrt(h):
                break
            sol[free] += spl.spsolve(jac[free][:, free].tocsc(), -res[free])
        else:
            raise RuntimeError(
                f"1D softening reference: Newton failed in step {s} (|R_u| = {ru:.3e})"
            )
        newton.append(it)
        sig, dl = out[0], out[6]
        kb = sol[conn + nd] @ shape.T
        eps_p = eps_p + dl
        kap = kap + dl
        if mode == "dilatant":
            kap_v = np.maximum(kap_v, m * kb + (1.0 - m) * kap)
        us.append(bar.u_end * s / steps)
        force.append(float(np.mean(sig)))
    u = np.asarray(us)
    f = np.asarray(force)
    zone = zg[kap > 1e-6]
    return {
        "mode": mode,
        "n_elements": n,
        "steps": steps,
        "energy_J_per_m2": float(np.trapezoid(f, u)),
        "peak_Pa": float(np.max(f)),
        "final_Pa": float(f[-1]),
        "zone_width_m": float(np.max(zone)) if zone.size else 0.0,
        "max_plastic_strain": float(np.max(kap)),
        "max_newton": int(max(newton)) if newton else 0,
        "u": u.tolist(),
        "force": f.tolist(),
    }
