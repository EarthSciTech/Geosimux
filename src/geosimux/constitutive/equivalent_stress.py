"""Pluggable equivalent-stress measures q(ξ) (spec 01 §D.2).

Each measure supplies ``q``, the flow direction ``N = ∂q/∂ξ`` and its derivative. Von Mises,
Hosford (salt, spec 01 §J.1) and Hill (anisotropic clays, §J.2) are implemented;
Hosford and Hill are used by level L1A (anisotropic Norton creep).
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np

from geosimux.core.tensors import I4_DEV, FloatArray, outer, von_mises


class EquivalentStress(ABC):
    """Equivalent stress of a deviatoric (shifted) stress ξ."""

    name: str

    @abstractmethod
    def value(self, xi: FloatArray) -> FloatArray:
        """q(ξ) [Pa], shape ``(n,)``."""

    @abstractmethod
    def direction(self, xi: FloatArray) -> FloatArray:
        """Flow direction N = ∂q/∂ξ [-], shape ``(n, 3, 3)``."""

    @abstractmethod
    def direction_derivative(self, xi: FloatArray) -> FloatArray:
        """∂N/∂ξ [1/Pa], shape ``(n, 3, 3, 3, 3)``."""


class VonMises(EquivalentStress):
    """q = √(3/2 ξ:ξ); N = (3/2) ξ/q; ∂N/∂ξ = (3/(2q)) 𝕀_dev − (1/q) N⊗N."""

    name = "von_mises"

    def value(self, xi: FloatArray) -> FloatArray:
        return von_mises(xi)

    def direction(self, xi: FloatArray) -> FloatArray:
        q = self.value(xi)
        safe = np.where(q > 0.0, q, 1.0)
        return np.where((q > 0.0)[:, None, None], 1.5 * xi / safe[:, None, None], 0.0)

    def direction_derivative(self, xi: FloatArray) -> FloatArray:
        q = self.value(xi)
        if np.any(q <= 0.0):
            raise ValueError("flow-direction derivative undefined at q = 0")
        n = self.direction(xi)
        return (
            1.5 / q[:, None, None, None, None] * I4_DEV - outer(n, n) / q[:, None, None, None, None]
        )


class Hosford(EquivalentStress):
    """Hosford measure (rock salt; Reedlunn 2018), q = [½ Σ_{i<j} |s_i − s_j|^a]^{1/a}.

    a = 2 is von Mises; the measure is convex for a ≥ 1. The direction and its derivative are
    those of an isotropic function of the principal values (spin terms with the limit
    ½(H_aa − H_ab − H_ba + H_bb) for equal principal values); they need a ≥ 2.
    """

    name = "hosford"
    PAIRS = ((0, 1), (1, 2), (2, 0))

    def __init__(self, exponent: float) -> None:
        if not exponent >= 1.0:
            raise ValueError("Hosford exponent must be >= 1 (convexity)")
        self.exponent = float(exponent)

    def _principal(self, xi: FloatArray) -> tuple[FloatArray, FloatArray]:
        w, v = np.linalg.eigh(np.asarray(xi, dtype=float))
        return w, v

    def _phi(self, w: FloatArray) -> FloatArray:
        a = self.exponent
        out = np.zeros(w.shape[0])
        for i, j in self.PAIRS:
            out += np.abs(w[:, i] - w[:, j]) ** a
        return 0.5 * out

    def value(self, xi: FloatArray) -> FloatArray:
        w, _ = self._principal(xi)
        return np.asarray(self._phi(w) ** (1.0 / self.exponent))

    def _derivatives(self, w: FloatArray) -> tuple[FloatArray, FloatArray, FloatArray]:
        a = self.exponent
        n = w.shape[0]
        phi = self._phi(w)
        dphi = np.zeros((n, 3))
        hphi = np.zeros((n, 3, 3))
        for i, j in self.PAIRS:
            d = w[:, i] - w[:, j]
            g1 = 0.5 * a * np.abs(d) ** (a - 1.0) * np.sign(d)
            g2 = 0.5 * a * (a - 1.0) * np.abs(d) ** (a - 2.0) if a >= 2.0 else None
            e = np.zeros((n, 3))
            e[:, i], e[:, j] = 1.0, -1.0
            dphi += g1[:, None] * e
            if g2 is not None:
                hphi += g2[:, None, None] * np.einsum("na,nb->nab", e, e)
        q = phi ** (1.0 / a)
        safe = np.where(phi > 0.0, phi, 1.0)
        dq = (1.0 / a) * (safe ** (1.0 / a - 1.0))[:, None] * dphi
        hq = (1.0 / a) * (safe ** (1.0 / a - 1.0))[:, None, None] * hphi + (1.0 / a) * (
            1.0 / a - 1.0
        ) * (safe ** (1.0 / a - 2.0))[:, None, None] * np.einsum("na,nb->nab", dphi, dphi)
        return q, dq, hq

    def direction(self, xi: FloatArray) -> FloatArray:
        w, v = self._principal(xi)
        _q, dq, _h = self._derivatives(w)
        return np.asarray(np.einsum("na,nia,nja->nij", dq, v, v))

    def direction_derivative(self, xi: FloatArray) -> FloatArray:
        if self.exponent < 2.0:
            raise ValueError("Hosford direction derivative needs exponent >= 2")
        w, v = self._principal(xi)
        q, dq, hq = self._derivatives(w)
        if np.any(q <= 0.0):
            raise ValueError("flow-direction derivative undefined at q = 0")
        out = np.einsum("nab,nia,nja,nkb,nlb->nijkl", hq, v, v, v, v)
        scale = np.maximum(np.max(np.abs(w), axis=1), 1e-300)
        for a_ in range(3):
            for b_ in range(3):
                if a_ == b_:
                    continue
                dw = w[:, a_] - w[:, b_]
                near = np.abs(dw) <= 1e-10 * scale
                theta = np.where(
                    near,
                    0.5 * (hq[:, a_, a_] - hq[:, a_, b_] - hq[:, b_, a_] + hq[:, b_, b_]),
                    (dq[:, a_] - dq[:, b_]) / np.where(near, 1.0, dw),
                )
                gs = np.einsum("ni,nj->nij", v[:, :, a_], v[:, :, b_])
                gs = gs + np.swapaxes(gs, 1, 2)
                out += 0.25 * theta[:, None, None, None, None] * np.einsum("nij,nkl->nijkl", gs, gs)
        return np.asarray(out)


class Hill(EquivalentStress):
    """Hill (1948) quadratic measure q = √(ξ : P : ξ) with P from :func:`hill_projector`.

    N = P:ξ/q and ∂N/∂ξ = P/q − N⊗N/q. Isotropic coefficients give von Mises.
    """

    name = "hill"

    def __init__(self, projector: FloatArray) -> None:
        self.p = np.asarray(projector, dtype=float)

    def value(self, xi: FloatArray) -> FloatArray:
        q2 = np.einsum("nij,ijkl,nkl->n", xi, self.p, xi)
        return np.asarray(np.sqrt(np.maximum(q2, 0.0)))

    def direction(self, xi: FloatArray) -> FloatArray:
        q = self.value(xi)
        safe = np.where(q > 0.0, q, 1.0)
        px = np.einsum("ijkl,nkl->nij", self.p, xi)
        return np.asarray(np.where((q > 0.0)[:, None, None], px / safe[:, None, None], 0.0))

    def direction_derivative(self, xi: FloatArray) -> FloatArray:
        q = self.value(xi)
        if np.any(q <= 0.0):
            raise ValueError("flow-direction derivative undefined at q = 0")
        n_ = self.direction(xi)
        return np.asarray(
            self.p[None] / q[:, None, None, None, None]
            - outer(n_, n_) / q[:, None, None, None, None]
        )
