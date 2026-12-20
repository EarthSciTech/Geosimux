"""Hou/Lux-MDS damage, dilatancy and healing of rock salt.

Hou (2003), Int. J. Rock Mech. Min. Sci. 40:725–738, doi:10.1016/S1365-1609(03)00064-9,
Eqs. 10–25 and Table 1 (Asse salt). Source convention: compression positive, principal stresses
σ₁ ≥ σ₂ ≥ σ₃, von Mises stress σ_v, Lode angle θ (−30° in triaxial compression), stresses in MPa,
F* = 1 MPa, times in days:

    F^ds = σ_v − η_D(σ₃) β(σ₃, θ),  η_D = 1 − a₄ e^{−a₅σ₃},
    β = β_TC k_β,  β_TC = a₆ − a₇ e^{−a₈σ₃},  k_β = [cos(θ + π/6) + a₉ sin(θ + π/6)]^{−e^{−a₁₀σ₃}},
    F^dz = 6⟨−σ₃⟩,
    Ḋ = a₁₅ [⟨F^ds⟩ + ⟨F^dz⟩]^{a₁₆}/(1 − D)^{a₁₇}                          (damage, Eq. 20)
    ė = a₃ [⟨F^ds⟩^{a₁} a₀ ∂β/∂σ₃ + 6 ⟨F^dz⟩^{a₁}]/(1 − D)^{a₂}             (dilatancy, Eq. 24)
    F^h = (2/3) σ₃ + (2/(3a₅)) ln((a₆ − σ_v)/a₆)                            (Eq. 17)
    Ḋ = −D ⟨F^h⟩/(a₁₁ + a₁₂ e^{−a₁₃ e}),  ė = −e ⟨F^h⟩ (1 − a₁₄/3)/(a₁₁ + a₁₂ e^{−a₁₃ e})
                                                                (healing, Eqs. 23 and 25)

with e = −ε_Vol ≥ 0 the dilatancy. Hou's shear boundaries are stated for σ₃ ≥ 0 (his Fig. 2);
for σ₃ < 0 their exponentials grow without bound (η_D < 0 below σ₃ = ln(a₄)/a₅ = −4.1 MPa), so
η_D, β and ∂β/∂σ₃ are evaluated at ⟨σ₃⟩ and tension enters through F^dz only `[CHOICE]`
(post hoc after the smoke run of §10.3).

Damage and healing are exclusive (Hou §2.3.5): damage where F^ds > 0 or F^dz > 0, healing
where neither is and F^h > 0. Backward Euler: D implicit (scalar
Newton with bisection safeguard), e with the end-of-step D. The model is used one-way along a
computed stress history; permeability by the Peach relation of Chan, Bodner &
Munson (2001), K = K₀ + C_P e³.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]
DAY = 86400.0


@dataclass(frozen=True)
class HouLuxMDSParameters:
    """Hou (2003) Table 1, Hou/Lux-MDS (MPa, days)."""

    a0: float = 1.0 / 35.0
    a1: float = 6.0
    a2: float = 4.0
    a3: float = 2.0e-10
    a4: float = 0.8
    a5: float = 0.055
    a6: float = 67.0
    a7: float = 41.0
    a8: float = 0.25
    a9: float = 1.0
    a10: float = 0.25
    a11: float = 1.67
    a12: float = 3.34e4
    a13: float = 5.0e3
    a14: float = 1.14
    a15: float = 1.67e-8
    a16: float = 5.0
    a17: float = 5.5


ASSE = HouLuxMDSParameters()
PEACH_CP = 3e-8
"""C_P [m²] of the Peach relation for damaged intact WIPP salt (Chan et al. 2001)."""
K_INTACT = 1e-24
D_RUPTURE = 1.0 - 1e-9
"""Cap of D (rupture, Eq. 22 with critical damage → 1); it keeps the dilatancy rate finite."""
"""Primary permeability of rock salt [m²] (Hou 2003, §4)."""


def invariants(sig_c: Any) -> tuple[Any, Any, Any]:
    """(σ₃, σ_v, θ) of compression-positive stresses (n, 3, 3) [MPa]; σ₃ the minimum principal
    stress, θ ∈ [−30°, 30°] with −30° in triaxial compression."""
    s = np.asarray(sig_c, dtype=float)
    lam = np.linalg.eigvalsh(s)
    s3 = lam[:, 0]
    dev = s - np.trace(s, axis1=1, axis2=2)[:, None, None] / 3.0 * np.eye(3)
    j2 = 0.5 * np.einsum("nij,nij->n", dev, dev)
    j3 = np.linalg.det(dev)
    sv = np.sqrt(3.0 * j2)
    arg = np.where(j2 > 0.0, -1.5 * np.sqrt(3.0) * j3 / np.maximum(j2, 1e-300) ** 1.5, 0.0)
    theta = np.arcsin(np.clip(arg, -1.0, 1.0)) / 3.0
    return s3, sv, theta


class HouLuxMDS:
    """Damage, dilatancy and healing (module docstring); states D and e per point."""

    def __init__(self, params: HouLuxMDSParameters = ASSE) -> None:
        self.p = params

    def beta(self, s3: Any, theta: Any) -> Any:
        p = self.p
        btc = p.a6 - p.a7 * np.exp(-p.a8 * s3)
        x = np.cos(theta + np.pi / 6.0) + p.a9 * np.sin(theta + np.pi / 6.0)
        return btc * x ** (-np.exp(-p.a10 * s3))

    def dbeta_ds3(self, s3: FloatArray, theta: FloatArray) -> FloatArray:
        """∂β/∂σ₃ at fixed θ, by complex step."""
        h = 1e-30
        return np.asarray(np.imag(self.beta(s3 + 1j * h, theta + 0j)) / h, dtype=float)

    def stresses(self, s3: Any, sv: Any, theta: Any) -> tuple[Any, Any, Any]:
        """(F^ds, F^dz, F^h) [MPa]. The shear functions η_D, β are taken at ⟨σ₃⟩ (module
        docstring: Hou's boundaries are stated for σ₃ ≥ 0; tension acts through F^dz)."""
        p = self.p
        s3p = np.maximum(s3, 0.0)
        eta = 1.0 - p.a4 * np.exp(-p.a5 * s3p)
        fds = sv - eta * self.beta(s3p, theta)
        fdz = 6.0 * np.maximum(-s3, 0.0)
        fh = (2.0 / 3.0) * s3 + 2.0 / (3.0 * p.a5) * np.log(np.maximum(p.a6 - sv, 1e-300) / p.a6)
        return fds, fdz, fh

    def update(
        self, sig_c: FloatArray, d_n: FloatArray, e_n: FloatArray, dt_days: float
    ) -> tuple[FloatArray, FloatArray, dict[str, FloatArray]]:
        """Backward-Euler step at the stress σ_{n+1} (compression positive, MPa)."""
        p = self.p
        s3, sv, theta = invariants(sig_c)
        fds, fdz, fh = self.stresses(s3, sv, theta)
        sp_s, sp_z = np.maximum(fds, 0.0), np.maximum(fdz, 0.0)
        damaging = (sp_s > 0.0) | (sp_z > 0.0)
        healing = ~damaging & (fh > 0.0) & ((d_n > 0.0) | (e_n > 0.0))
        d = d_n.copy()
        e = e_n.copy()
        if np.any(damaging):
            i = np.flatnonzero(damaging)
            c = dt_days * p.a15 * (sp_s[i] + sp_z[i]) ** p.a16
            d[i] = np.minimum(self._implicit_damage(d_n[i], c), D_RUPTURE)
            w = (1.0 - d[i]) ** p.a2
            rate = p.a3 * (
                sp_s[i] ** p.a1 * p.a0 * self.dbeta_ds3(np.maximum(s3[i], 0.0), theta[i])
                + 6.0 * sp_z[i] ** p.a1
            )
            e[i] = e_n[i] + dt_days * rate / w
        if np.any(healing):
            i = np.flatnonzero(healing)
            k = fh[i] / (p.a11 + p.a12 * np.exp(-p.a13 * e_n[i]))
            d[i] = d_n[i] / (1.0 + dt_days * k)
            e[i] = e_n[i] / (1.0 + dt_days * k * (1.0 - p.a14 / 3.0))
        return d, e, {"F_ds": fds, "F_dz": fdz, "F_h": fh, "sigma3": s3, "sigma_v": sv}

    def _implicit_damage(self, d_n: FloatArray, c: FloatArray) -> FloatArray:
        """Solve D − D_n − c/(1 − D)^{a17} = 0 on [D_n, 1) (monotone); D → 1 at rupture."""
        a = self.p.a17
        lo = d_n.copy()
        hi = np.ones_like(d_n)
        d = np.minimum(d_n + c, 0.5 * (d_n + 1.0))
        for _ in range(200):
            om = np.maximum(1.0 - d, 1e-300)  # near rupture: g → −∞, handled by the bracket
            with np.errstate(over="ignore", divide="ignore"):  # om**a may underflow to 0
                g = d - d_n - c / om**a
                gp = 1.0 - a * c / om ** (a + 1.0)
            lo = np.where(g < 0.0, d, lo)
            hi = np.where(g > 0.0, d, hi)
            step = np.where(gp > 0.0, d - g / np.where(gp > 0.0, gp, 1.0), 0.5 * (lo + hi))
            new = np.where((step > lo) & (step < hi), step, 0.5 * (lo + hi))
            if np.all(np.abs(new - d) <= 1e-15 * np.maximum(1.0, d)):
                d = new
                break
            d = new
        return np.asarray(d, dtype=float)


def time_to_rupture_days(f_ds: float, params: HouLuxMDSParameters = ASSE) -> float:
    """Eq. 22 with critical damage → 1 and no tension: 1/[a₁₅ (1 + a₁₇) F^{a₁₆}] [d]."""
    return 1.0 / (params.a15 * (1.0 + params.a17) * f_ds**params.a16)


def peach_permeability(e: Any, k0: float = K_INTACT, c_p: float = PEACH_CP) -> Any:
    """K = K₀ + C_P e³ [m²] (Chan, Bodner & Munson 2001, Eq. 5)."""
    return k0 + c_p * np.maximum(np.asarray(e, dtype=float), 0.0) ** 3


__all__ = [
    "ASSE",
    "D_RUPTURE",
    "K_INTACT",
    "PEACH_CP",
    "HouLuxMDS",
    "HouLuxMDSParameters",
    "invariants",
    "peach_permeability",
    "time_to_rupture_days",
]
