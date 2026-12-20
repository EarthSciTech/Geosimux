"""Independent 1D reference for gradient-enhanced damage.

A bar 0 ≤ z ≤ L in uniaxial stress σ = (1 − D) E ε, with the implicit-gradient equation
ē − ℓ² ē″ = ⟨ε⟩ (natural boundaries) and the tensile law,

    κ = max(κ_n, ē),  D = 1 − (κ₀/κ) exp(−(κ − κ₀)/κ_s)  (κ > κ₀),  capped at D_max,

where κ₀ = f_t/E, and the strength is reduced by ``weak`` for z < z_weak. The bar is
displacement-controlled: u(0) = 0, u(L) = u_end t/t_end.

Localizing variant (Poh and Sun 2017): with ``interaction = (R, η)`` the
gradient term is ∇·(g ℓ² ∇ē) with g(D) = ((1 − R) e^(−ηD) + R − e^(−η))/(1 − e^(−η)), evaluated
with the damage of the previous converged step (lagged, as in the FEM path).

Discretisation: linear elements for u and ē, two-point Gauss quadrature, a monolithic Newton
with the exact tangent and sparse direct solves, and uniform load steps. This module shares no
code with the FEM path (``constitutive/damage.py``, the bridge, ``THMProblem``); it is the
independent reference of F-D3.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class GradientBar:
    """Parameters of the gradient-damage bar."""

    young: float = 7.5e9
    f_t: float = 2.0e6
    kappa_s: float = 4.0e-3
    length_scale: float = 0.01
    bar_length: float = 0.25
    weak: float = 0.95
    z_weak: float = 0.25 / 16
    u_end: float = 1.2e-3
    d_max: float = 1.0 - 1e-6


def solve_bar(
    bar: GradientBar,
    n_elements: int,
    steps: int,
    *,
    u_end: float | None = None,
    max_newton: int = 60,
    interaction: tuple[float, float] | None = None,
    width_threshold: float = 0.9,
    line_search: bool = False,
    control: str = "end",
    control_point: float | None = None,
    patched: bool = False,
) -> dict[str, Any]:
    """Solve the 1D bar; return the force–displacement history, energy and damage profile.

    Force is per unit area (σ, uniform in 1D equilibrium; the mean over the Gauss points is
    stored). The energy is ∫ σ du by the trapezoidal rule. Raises ``RuntimeError`` if Newton
    fails in a step.
    """
    import scipy.sparse as sp
    import scipy.sparse.linalg as spl

    u_max = bar.u_end if u_end is None else u_end
    n = int(n_elements)
    nd = n + 1
    h = bar.bar_length / n
    k0 = bar.f_t / bar.young
    gp = np.array([-1.0, 1.0]) / np.sqrt(3.0)
    shape = np.stack([(1.0 - gp) / 2.0, (1.0 + gp) / 2.0], axis=1)  # (gauss, node)
    dshape = np.array([-1.0, 1.0]) / h
    x = np.linspace(0.0, bar.bar_length, nd)
    zg = x[:-1, None] + h * (1.0 + gp[None, :]) / 2.0  # Gauss-point coordinates (n, 2)
    k0e = np.where(zg < bar.z_weak, bar.weak * k0, k0)
    conn = np.stack([np.arange(n), np.arange(1, nd)], axis=1)
    dofs = np.concatenate([conn, conn + nd], axis=1)
    rows = np.repeat(dofs, 4, axis=1).ravel()
    cols = np.tile(dofs, (1, 4)).ravel()
    jw = h / 2.0  # Jacobian × Gauss weight (weights 1)
    ell2 = bar.length_scale**2
    kappa = np.zeros((n, 2))
    sol = np.zeros(2 * nd)
    ginter = np.ones((n, 2))  # interaction factor g(D_n) per Gauss point (1: standard model)

    def interaction_factor(d: np.ndarray) -> np.ndarray:
        if interaction is None:
            return np.ones_like(d)
        r_res, eta = interaction
        e1 = np.exp(-eta)
        g = ((1.0 - r_res) * np.exp(-eta * d) + r_res - e1) / (1.0 - e1)
        if patched:  # g ℓ² >= h²/6 (Vandoren and Simone 2018)
            g = np.maximum(g, h**2 / (6.0 * ell2))
        return g

    def evaluate(
        sol: np.ndarray,
    ) -> tuple[np.ndarray, Any, np.ndarray, np.ndarray, np.ndarray]:
        ue, ee = sol[conn], sol[conn + nd]
        eps = ue @ dshape
        ebar = ee @ shape.T
        kk = np.maximum(kappa, ebar)
        load = (ebar > kappa) & (ebar > k0e)
        on = kk > k0e
        sk = np.where(on, kk, k0e)
        ex = np.exp(-(sk - k0e) / bar.kappa_s)
        dmg = np.where(on, 1.0 - k0e / sk * ex, 0.0)
        ddmg = np.where(on & load, k0e / sk * ex * (1.0 / sk + 1.0 / bar.kappa_s), 0.0)
        cap = dmg > bar.d_max
        dmg = np.where(cap, bar.d_max, dmg)
        ddmg = np.where(cap, 0.0, ddmg)
        sig = (1.0 - dmg) * bar.young * eps[:, None]
        eq = np.maximum(eps, 0.0)
        deq = (eps > 0.0).astype(float)
        res = np.zeros(2 * nd)
        np.add.at(res, conn, (sig.sum(axis=1) * jw)[:, None] * dshape[None, :])
        gsum = ginter.sum(axis=1)  # Σ_gauss g (the gradient of ē is constant per element)
        re = (ebar - eq[:, None]) @ shape * jw + (ell2 * gsum * jw * (ee @ dshape))[
            :, None
        ] * dshape[None, :]
        np.add.at(res, conn + nd, re)
        ke = np.zeros((n, 4, 4))
        ke[:, :2, :2] = ((1.0 - dmg).sum(axis=1) * bar.young * jw)[:, None, None] * np.outer(
            dshape, dshape
        )[None]
        ke[:, :2, 2:] = np.einsum(
            "a,ng,gb->nab", dshape, -bar.young * eps[:, None] * ddmg * jw, shape
        )
        ke[:, 2:, 2:] = (np.einsum("ga,gb->ab", shape, shape) * jw)[None] + (ell2 * gsum * jw)[
            :, None, None
        ] * np.outer(dshape, dshape)[None]
        ke[:, 2:, :2] = np.einsum("ga,b->ab", shape, -dshape)[None] * (deq * jw)[:, None, None]
        jac = sp.csr_matrix((ke.ravel(), (rows, cols)), shape=(2 * nd, 2 * nd))
        return res, jac, kk, dmg, sig

    fixed = np.array([0, nd - 1])
    free = np.setdiff1d(np.arange(2 * nd), fixed)
    # indirect ("opening") control: prescribe u at an interior node z_c beyond the
    # band and solve for the end displacement λ = u(L), so snap-back can be followed
    if control not in ("end", "opening"):
        raise ValueError("control must be 'end' or 'opening'")
    i_c = int(
        np.argmin(np.abs(x - (0.4 * bar.bar_length if control_point is None else control_point)))
    )
    pos_c = int(np.flatnonzero(free == i_c)[0]) if control == "opening" else -1
    snap: np.ndarray | None = None
    peak_seen = 0.0
    us, force = [0.0], [0.0]
    dmg = np.zeros((n, 2))
    newton = []
    widths: list[float] = [0.0]
    for s in range(1, steps + 1):
        target = u_max * s / steps
        if control == "end":
            sol[nd - 1] = target
        for it in range(max_newton):
            res, jac, kk, dmg, sig = evaluate(sol)
            ru = float(np.linalg.norm(res[1 : nd - 1]))
            re = float(np.linalg.norm(res[nd:]))
            rc = abs(sol[i_c] - target) if control == "opening" else 0.0
            if (
                it > 0
                and ru <= 1e-9 * bar.f_t
                and re <= 1e-12 * np.sqrt(h)
                and rc <= 1e-14 * max(target, 1e-12)
            ):
                break
            if control == "opening":
                jff = jac[free][:, free]
                col = jac[free][:, [nd - 1]]
                row = sp.csr_matrix(([1.0], ([0], [pos_c])), shape=(1, free.size))
                aug = sp.bmat([[jff, col], [row, None]], format="csc")
                rhs = -np.concatenate([res[free], [sol[i_c] - target]])
                step = spl.spsolve(aug, rhs)
                sol[free] += step[:-1]
                sol[nd - 1] += step[-1]
                continue
            dsol = spl.spsolve(jac[free][:, free].tocsc(), -res[free])
            if not line_search:
                sol[free] += dsol
                continue

            # backtracking on a scaled residual norm (does not change the converged solution)
            def merit(r: np.ndarray) -> float:
                return float(
                    (np.linalg.norm(r[1 : nd - 1]) / bar.f_t) ** 2
                    + (np.linalg.norm(r[nd:]) / (k0 * np.sqrt(h))) ** 2
                )

            m0, lam, base = merit(res), 1.0, sol[free].copy()
            for _ in range(12):
                sol[free] = base + lam * dsol
                if merit(evaluate(sol)[0]) < m0:
                    break
                lam *= 0.5
        else:
            raise RuntimeError(f"1D reference: Newton failed in step {s} (|R_u| = {ru:.3e})")
        newton.append(it)
        kappa = kk
        ginter = interaction_factor(dmg)
        band = zg[dmg >= width_threshold]
        widths.append(float(band.max() - band.min() + h) if band.size else 0.0)
        us.append(float(sol[nd - 1]))
        force.append(float(np.mean(sig)))
        peak_seen = max(peak_seen, force[-1])
        if snap is None and peak_seen > 0.0 and force[-1] < 0.1 * peak_seen and s > 1:
            snap = dmg.copy()
    u = np.asarray(us)
    f = np.asarray(force)
    damaged = zg[dmg > 0.01]
    return {
        "n_elements": n,
        "steps": steps,
        "energy_J_per_m2": float(np.trapezoid(f, u)),
        "peak_Pa": float(np.max(f)),
        "final_Pa": float(f[-1]),
        "zone_width_m": float(np.max(damaged)) if damaged.size else 0.0,
        "max_newton": int(max(newton)) if newton else 0,
        "u": u.tolist(),
        "force": f.tolist(),
        "band_width_m": widths,
        "late_active_width_m": (
            float(np.ptp(zg[(dmg - snap) > 1e-3])) + h
            if snap is not None and np.any((dmg - snap) > 1e-3)
            else 0.0
        ),
        "damage_profile": {"z": zg.ravel().tolist(), "D": dmg.ravel().tolist()},
    }
