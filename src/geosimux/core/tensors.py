"""Second- and fourth-order tensor algebra on batched NumPy arrays.

All functions act on arrays whose trailing dimensions are ``(3, 3)`` (second order) or
``(3, 3, 3, 3)`` (fourth order); any leading dimensions are batch dimensions (integration
points). Constitutive models work with full 3D tensors even in plane strain, because
``ε_zz = 0`` does not imply ``ε^cr_zz = 0`` or ``σ_zz = 0`` (spec 01 §G.2).

Packing to Mandel vectors for finite element quadrature storage (spec 01 §14.2): the
4-component plane-strain/axisymmetric form ``[xx, yy, zz, √2·xy]`` (:func:`to_mandel4`) in 2D
and the 6-component form ``[xx, yy, zz, √2·yz, √2·xz, √2·xy]`` (:func:`to_mandel6`) in 3D
. The factor √2 on shear components makes both packings isometries
(``a:b == to_mandel(a) · to_mandel(b)``). :func:`to_mandel` / :func:`from_mandel` /
:func:`tangent_to_mandel` dispatch on the spatial dimension.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]

I2: FloatArray = np.eye(3)
"""Second-order identity tensor."""

COMPONENTS: tuple[str, ...] = ("xx", "yy", "zz", "yz", "xz", "xy")
"""Independent components of a symmetric 3×3 tensor, in Voigt order."""

COMPONENT_INDEX: dict[str, tuple[int, int]] = {
    "xx": (0, 0),
    "yy": (1, 1),
    "zz": (2, 2),
    "yz": (1, 2),
    "xz": (0, 2),
    "xy": (0, 1),
}

_SQRT2 = float(np.sqrt(2.0))


def _outer_identity() -> tuple[FloatArray, FloatArray, FloatArray]:
    eye = np.eye(3)
    i_sym = 0.5 * (np.einsum("ik,jl->ijkl", eye, eye) + np.einsum("il,jk->ijkl", eye, eye))
    i_vol = np.einsum("ij,kl->ijkl", eye, eye) / 3.0
    return i_sym, i_vol, i_sym - i_vol


I4_SYM, I4_VOL, I4_DEV = _outer_identity()
"""Fourth-order symmetric identity, volumetric projector (I⊗I/3) and deviatoric projector."""


def trace(a: FloatArray) -> FloatArray:
    """Trace of batched second-order tensors."""
    return np.trace(a, axis1=-2, axis2=-1)


def dev(a: FloatArray) -> FloatArray:
    """Deviatoric part ``a − tr(a)/3 I``."""
    return a - (trace(a) / 3.0)[..., None, None] * I2


def sym(a: FloatArray) -> FloatArray:
    """Symmetric part."""
    return 0.5 * (a + np.swapaxes(a, -1, -2))


def ddot(a: FloatArray, b: FloatArray) -> FloatArray:
    """Double contraction ``a : b`` for batched second-order tensors."""
    return np.einsum("...ij,...ij->...", a, b)


def von_mises(xi: FloatArray) -> FloatArray:
    """Equivalent stress ``q = sqrt(3/2 ξ:ξ)`` of a (shifted) deviator."""
    return np.sqrt(1.5 * ddot(xi, xi))


def outer(a: FloatArray, b: FloatArray) -> FloatArray:
    """Dyadic product ``a ⊗ b`` → fourth-order tensor."""
    return np.einsum("...ij,...kl->...ijkl", a, b)


def contract42(c: FloatArray, a: FloatArray) -> FloatArray:
    """Fourth-order tensor applied to a second-order tensor, ``C : a``."""
    return np.einsum("...ijkl,...kl->...ij", c, a)


def isotropic_stiffness(bulk: float, shear: float) -> FloatArray:
    """Isotropic elasticity tensor ``3K 𝕀_vol + 2G 𝕀_dev``."""
    return 3.0 * bulk * I4_VOL + 2.0 * shear * I4_DEV


def to_mandel4(a: FloatArray) -> FloatArray:
    """Pack plane-strain/axisymmetric tensors to ``[xx, yy, zz, √2·xy]``."""
    return np.stack([a[..., 0, 0], a[..., 1, 1], a[..., 2, 2], _SQRT2 * a[..., 0, 1]], axis=-1)


def from_mandel4(v: FloatArray) -> FloatArray:
    """Unpack ``[xx, yy, zz, √2·xy]`` into full 3×3 tensors (xz = yz = 0)."""
    out = np.zeros((*v.shape[:-1], 3, 3))
    out[..., 0, 0] = v[..., 0]
    out[..., 1, 1] = v[..., 1]
    out[..., 2, 2] = v[..., 2]
    out[..., 0, 1] = out[..., 1, 0] = v[..., 3] / _SQRT2
    return out


def tangent_to_mandel4(c: FloatArray) -> FloatArray:
    """Pack a fourth-order tangent to a 4×4 Mandel matrix consistent with :func:`to_mandel4`."""
    pairs = [(0, 0), (1, 1), (2, 2), (0, 1)]
    weights = [1.0, 1.0, 1.0, _SQRT2]
    out = np.zeros((*c.shape[:-4], 4, 4))
    for a, ((i, j), wi) in enumerate(zip(pairs, weights, strict=True)):
        for b, ((k, m), wk) in enumerate(zip(pairs, weights, strict=True)):
            if b == 3:
                value = 0.5 * (c[..., i, j, k, m] + c[..., i, j, m, k])
            else:
                value = c[..., i, j, k, m]
            out[..., a, b] = wi * wk * value
    return out


_MANDEL6_PAIRS: tuple[tuple[int, int], ...] = ((0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1))
_MANDEL6_WEIGHTS: tuple[float, ...] = (1.0, 1.0, 1.0, _SQRT2, _SQRT2, _SQRT2)


def to_mandel6(a: FloatArray) -> FloatArray:
    """Pack symmetric 3×3 tensors to ``[xx, yy, zz, √2·yz, √2·xz, √2·xy]``."""
    return np.stack(
        [w * a[..., i, j] for (i, j), w in zip(_MANDEL6_PAIRS, _MANDEL6_WEIGHTS, strict=True)],
        axis=-1,
    )


def from_mandel6(v: FloatArray) -> FloatArray:
    """Unpack ``[xx, yy, zz, √2·yz, √2·xz, √2·xy]`` into full symmetric 3×3 tensors."""
    out = np.zeros((*v.shape[:-1], 3, 3), dtype=np.result_type(v, float))
    for k, ((i, j), w) in enumerate(zip(_MANDEL6_PAIRS, _MANDEL6_WEIGHTS, strict=True)):
        out[..., i, j] = v[..., k] / w
        out[..., j, i] = v[..., k] / w
    return out


def tangent_to_mandel6(c: FloatArray) -> FloatArray:
    """Pack a fourth-order tangent to a 6×6 Mandel matrix consistent with :func:`to_mandel6`.

    The tangent acts on symmetric tensors, so the minor-symmetric part in the last index pair is
    used: ``C̃_ab = w_a w_b · ½(C_ijkm + C_ijmk)``.
    """
    out = np.zeros((*c.shape[:-4], 6, 6), dtype=np.result_type(c, float))
    for a, ((i, j), wi) in enumerate(zip(_MANDEL6_PAIRS, _MANDEL6_WEIGHTS, strict=True)):
        for b, ((k, m), wk) in enumerate(zip(_MANDEL6_PAIRS, _MANDEL6_WEIGHTS, strict=True)):
            out[..., a, b] = wi * wk * 0.5 * (c[..., i, j, k, m] + c[..., i, j, m, k])
    return out


def mandel_size(dim: int) -> int:
    """Length of the Mandel vector used for quadrature storage in ``dim`` space dimensions."""
    if dim == 2:
        return 4
    if dim == 3:
        return 6
    raise ValueError(f"no Mandel packing for dimension {dim}")


def to_mandel(a: FloatArray, dim: int) -> FloatArray:
    """:func:`to_mandel4` for ``dim = 2`` (plane strain), :func:`to_mandel6` for ``dim = 3``."""
    return to_mandel4(a) if mandel_size(dim) == 4 else to_mandel6(a)


def from_mandel(v: FloatArray, dim: int) -> FloatArray:
    """Inverse of :func:`to_mandel`."""
    return from_mandel4(v) if mandel_size(dim) == 4 else from_mandel6(v)


def tangent_to_mandel(c: FloatArray, dim: int) -> FloatArray:
    """:func:`tangent_to_mandel4` or :func:`tangent_to_mandel6` by dimension."""
    return tangent_to_mandel4(c) if mandel_size(dim) == 4 else tangent_to_mandel6(c)


def mandel6_to_tangent(m: FloatArray) -> FloatArray:
    """Unpack a 6×6 Mandel matrix into a minor-symmetric fourth-order tensor.

    Inverse of :func:`tangent_to_mandel6` on minor-symmetric tangents: C_ijkm = M_ab/(w_a w_b).
    """
    out = np.zeros((*m.shape[:-2], 3, 3, 3, 3), dtype=np.result_type(m, float))
    for a, ((i, j), wi) in enumerate(zip(_MANDEL6_PAIRS, _MANDEL6_WEIGHTS, strict=True)):
        for b, ((k, l), wk) in enumerate(zip(_MANDEL6_PAIRS, _MANDEL6_WEIGHTS, strict=True)):
            v = m[..., a, b] / (wi * wk)
            for ii, jj in {(i, j), (j, i)}:
                for kk, ll in {(k, l), (l, k)}:
                    out[..., ii, jj, kk, ll] = v
    return out


def transverse_compliance6(
    e_h: float, e_v: float, nu_hh: float, nu_vh: float, g_vh: float
) -> np.ndarray:
    """Local Mandel compliance (6×6) of a transversely isotropic solid, axis 3.

    S₁₁ = S₂₂ = 1/E_h, S₃₃ = 1/E_v, S₁₂ = −ν_hh/E_h, S₁₃ = S₂₃ = −ν_vh/E_v, shear terms
    1/(2G_vh) (yz, xz) and 1/(2G_hh) (xy) with G_hh = E_h/(2(1 + ν_hh)). Raises ``ValueError``
    for inputs that are not positive definite.
    """
    if not (e_h > 0.0 and e_v > 0.0 and g_vh > 0.0):
        raise ValueError("transverse isotropy: E_h, E_v and G_vh must be positive")
    if not -1.0 < nu_hh < 1.0:
        raise ValueError("transverse isotropy: -1 < nu_hh < 1")
    if not 1.0 - nu_hh - 2.0 * nu_vh**2 * e_h / e_v > 0.0:
        raise ValueError(
            "transverse isotropy: not positive definite (1 − ν_hh − 2ν_vh² E_h/E_v <= 0)"
        )
    s = np.zeros((6, 6))
    s[0, 0] = s[1, 1] = 1.0 / e_h
    s[2, 2] = 1.0 / e_v
    s[0, 1] = s[1, 0] = -nu_hh / e_h
    s[0, 2] = s[2, 0] = s[1, 2] = s[2, 1] = -nu_vh / e_v
    g_hh = e_h / (2.0 * (1.0 + nu_hh))
    s[3, 3] = s[4, 4] = 1.0 / (2.0 * g_vh)
    s[5, 5] = 1.0 / (2.0 * g_hh)
    return s


def reuss_moduli6(s6: np.ndarray) -> tuple[float, float]:
    """Reuss bulk and shear moduli of a Mandel compliance (6×6): K = 1/(I:𝕊:I) and

    15/G = 4(S₁₁ + S₂₂ + S₃₃) − 4(S₁₂ + S₂₃ + S₁₃) + 3(S₄₄ + S₅₅ + S₆₆)  (engineering shear,
    S^eng = 2 S^Mandel on the shear diagonal).
    """
    k = 1.0 / float(np.sum(s6[:3, :3]))
    normal = 4.0 * (s6[0, 0] + s6[1, 1] + s6[2, 2]) - 4.0 * (s6[0, 1] + s6[1, 2] + s6[0, 2])
    shear = 3.0 * 2.0 * (s6[3, 3] + s6[4, 4] + s6[5, 5])
    return k, float(15.0 / (normal + shear))
