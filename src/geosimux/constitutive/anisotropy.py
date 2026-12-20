"""Transverse isotropy and anisotropic equivalent stresses.

* :class:`TransverseIsotropy`: elasticity of a bedded rock with symmetry axis ``axis`` (the
  bedding normal, "v"). The local compliance (axes 1, 2 in the bedding plane, 3 = axis) is

      S₁₁ = S₂₂ = 1/E_h, S₃₃ = 1/E_v, S₁₂ = −ν_hh/E_h, S₁₃ = S₂₃ = −ν_vh/E_v,
      S₄₄ = S₅₅ = 1/G_vh, S₆₆ = 2(1 + ν_hh)/E_h   (engineering shear),

  with ν_vh the horizontal contraction under a vertical stress. Positive definiteness requires
  E_h, E_v, G_vh > 0, |ν_hh| < 1 and 1 − ν_hh − 2 ν_vh² E_h/E_v > 0.
* :func:`hill_projector`: Hill (1948) quadratic measure q² = σ:P:σ in the material frame,
  F(σ₂₂−σ₃₃)² + G(σ₃₃−σ₁₁)² + H(σ₁₁−σ₂₂)² + 2Lσ₂₃² + 2Mσ₃₁² + 2Nσ₁₂², rotated to the global
  frame (von Mises: F = G = H = ½, L = M = N = 3/2).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from geosimux.core.tensors import (
    FloatArray,
    mandel6_to_tangent,
    reuss_moduli6,
    transverse_compliance6,
)


def frame(axis: tuple[float, float, float] | np.ndarray) -> np.ndarray:
    """Orthonormal frame R (columns e₁, e₂, e₃) with e₃ along ``axis``."""
    e3 = np.asarray(axis, dtype=float)
    norm = float(np.linalg.norm(e3))
    if not norm > 0.0:
        raise ValueError("the symmetry axis must be a non-zero vector")
    e3 = e3 / norm
    trial = np.array([1.0, 0.0, 0.0]) if abs(e3[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    e1 = trial - (trial @ e3) * e3
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(e3, e1)
    return np.stack([e1, e2, e3], axis=1)


def rotate4(c_local: FloatArray, r: np.ndarray) -> FloatArray:
    """C_ijkl = R_ia R_jb R_kc R_ld C'_abcd (local → global)."""
    return np.asarray(np.einsum("ia,jb,kc,ld,abcd->ijkl", r, r, r, r, c_local))


@dataclass(frozen=True)
class TransverseIsotropy:
    """Transversely isotropic elasticity."""

    e_h: float
    e_v: float
    nu_hh: float
    nu_vh: float
    g_vh: float
    axis: tuple[float, float, float] = (0.0, 0.0, 1.0)

    def __post_init__(self) -> None:
        self.compliance6()  # admissibility (raises ValueError)

    @classmethod
    def from_block(cls, block: Any) -> TransverseIsotropy:
        """From a configuration ``elastic.transverse`` block (E_h, E_v, ν_hh, ν_vh, G_vh, axis)."""
        return cls(block.E_h, block.E_v, block.nu_hh, block.nu_vh, block.G_vh, tuple(block.axis))

    def compliance6(self) -> np.ndarray:
        """Local Mandel compliance (6×6)."""
        return transverse_compliance6(self.e_h, self.e_v, self.nu_hh, self.nu_vh, self.g_vh)

    def stiffness(self) -> FloatArray:
        """Global stiffness ℂ (3, 3, 3, 3)."""
        return rotate4(mandel6_to_tangent(np.linalg.inv(self.compliance6())), frame(self.axis))

    def compliance(self) -> FloatArray:
        """Global compliance 𝕊 (3, 3, 3, 3)."""
        return rotate4(mandel6_to_tangent(self.compliance6()), frame(self.axis))

    @property
    def reuss_bulk_modulus(self) -> float:
        """1/(I:𝕊:I): the bulk modulus under hydrostatic stress (used for the Biot α)."""
        return reuss_moduli6(self.compliance6())[0]

    @property
    def mean_shear_modulus(self) -> float:
        """A representative isotropic shear modulus (Reuss average), for isotropic consumers."""
        return reuss_moduli6(self.compliance6())[1]


def hill_projector(
    f: float,
    g: float,
    h: float,
    l_: float,
    m: float,
    n: float,
    axis: tuple[float, float, float] = (0.0, 0.0, 1.0),
) -> FloatArray:
    """Hill's P (3, 3, 3, 3) in the global frame: q² = σ : P : σ."""
    p6 = np.zeros((6, 6))
    p6[:3, :3] = [[g + h, -h, -g], [-h, f + h, -f], [-g, -f, f + g]]
    p6[3, 3], p6[4, 4], p6[5, 5] = l_, m, n
    return rotate4(mandel6_to_tangent(p6), frame(axis))
