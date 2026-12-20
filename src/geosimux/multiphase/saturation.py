"""Capillary pressure and relative permeabilities with endpoint regularisation.

Laws (`[EST]`, sources):

* :class:`BrooksCorey` — p_c = p_e S_e^(−1/λ), k_rl = S_e^((2+3λ)/λ),
  k_rg = (1 − S_e)² (1 − S_e^((2+λ)/λ)) (Brooks & Corey 1964 with Burdine 1953);
* :class:`VanGenuchten` — p_c = (1/α)(S_e^(−1/m) − 1)^(1/n), k_rl = S_e^½ [1 − (1 − S_e^(1/m))^m]²
  (Mualem 1976), k_rg = (1 − S_e)^½ (1 − S_e^(1/m))^(2m) (Parker et al. 1987), m = 1 − 1/n;

with S_e = (S_l − S_lr)/(1 − S_lr − S_gr). Regularisation `[CHOICE]`, width ε:

* an end where the function diverges (p_c at S_e → 0): C¹ linear extension from S_e = ε;
* an end where the function is finite but its slope is not (van Genuchten p_c, k_rl, k_rg at
  S_e → 1): cubic Hermite segment on [1 − ε, 1] matching value and slope at 1 − ε and the exact
  end value, with the secant slope at the end;
* beyond S_e ∈ [0, 1]: p_c continues linearly with its end slope; k_rα is 0 beyond its residual
  end and equal to its end value beyond the other (zero slope).

S_l outside [0, 1] (Newton iterates) is clamped, with zero derivative. Every method returns
(value, derivative with respect to S_l). Derivatives of the raw laws are taken by the complex
step at points strictly inside (0, 1); everything else is analytic.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable
from itertools import pairwise
from typing import Any, Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray

FloatArray = NDArray[np.float64]
Raw = Callable[[Any], Any]
EndMode = Literal["linear", "hermite", "smooth"]

_GL_X, _GL_W = np.polynomial.legendre.leggauss(12)


def _raw_with_slope(f: Raw, se: float) -> tuple[float, float]:
    """Value and derivative of a complex-safe raw law at an interior point."""
    h = 1e-30
    z = f(np.complex128(se + 1j * h))
    return float(np.real(z)), float(np.imag(z) / h)


def _hermite(
    x: FloatArray, a: float, b: float, fa: float, da: float, fb: float, db: float
) -> tuple[FloatArray, FloatArray]:
    h = b - a
    t = (x - a) / h
    t2, t3 = t * t, t * t * t
    h00, h10, h01, h11 = 2 * t3 - 3 * t2 + 1, t3 - 2 * t2 + t, -2 * t3 + 3 * t2, t3 - t2
    g00, g10, g01, g11 = 6 * t2 - 6 * t, 3 * t2 - 4 * t + 1, -6 * t2 + 6 * t, 3 * t2 - 2 * t
    v = h00 * fa + h10 * h * da + h01 * fb + h11 * h * db
    d = (g00 * fa + g10 * h * da + g01 * fb + g11 * h * db) / h
    return v, d


def regularised(
    f: Raw,
    se: FloatArray,
    eps: float,
    low: EndMode,
    high: EndMode,
    end_values: tuple[float, float],
    beyond: Literal["extend", "hold"],
) -> tuple[FloatArray, FloatArray]:
    """Evaluate the raw law ``f`` of S_e with the end treatments of the module docstring.

    ``end_values`` are the exact values at S_e = 0 and 1 (used by "hermite" and "smooth" ends and
    by ``beyond="hold"``); ``beyond`` selects linear continuation (p_c) or holding the end value
    (k_r, whose zero end is handled by ``end_values``).
    """
    se = np.asarray(se, dtype=float)
    v = np.empty_like(se)
    d = np.empty_like(se)
    lo_edge = eps if low != "smooth" else 0.0
    hi_edge = 1.0 - eps if high != "smooth" else 1.0
    inner = (se > lo_edge) & (se < hi_edge)
    if np.any(inner):
        z = f(se[inner] + 1j * 1e-30)
        v[inner], d[inner] = np.real(z), np.imag(z) / 1e-30
    # low end ----------------------------------------------------------------------------------
    if low == "linear":
        fa, da = _raw_with_slope(f, eps)
        sel = se <= eps
        v[sel], d[sel] = fa + da * (se[sel] - eps), da
    elif low == "hermite":
        fa, da = _raw_with_slope(f, eps)
        f0 = end_values[0]
        s0 = (fa - f0) / eps
        sel = (se >= 0.0) & (se <= eps)
        v[sel], d[sel] = _hermite(se[sel], 0.0, eps, f0, s0, fa, da)
        out = se < 0.0
        v[out], d[out] = (f0 + s0 * se[out], s0) if beyond == "extend" else (f0, 0.0)
    else:  # smooth to the end: exact end value at 0, slope by a one-sided evaluation
        sel = se <= 0.0
        f0 = end_values[0]
        s0 = _raw_with_slope(f, 1e-12)[1] if beyond == "extend" else 0.0
        v[sel], d[sel] = f0 + s0 * se[sel], s0
    # high end ---------------------------------------------------------------------------------
    if high == "linear":
        fb, db = _raw_with_slope(f, 1.0 - eps)
        sel = se >= 1.0 - eps
        v[sel], d[sel] = fb + db * (se[sel] - (1.0 - eps)), db
    elif high == "hermite":
        fa, da = _raw_with_slope(f, 1.0 - eps)
        f1 = end_values[1]
        s1 = (f1 - fa) / eps
        sel = (se >= 1.0 - eps) & (se <= 1.0)
        v[sel], d[sel] = _hermite(se[sel], 1.0 - eps, 1.0, fa, da, f1, s1)
        out = se > 1.0
        v[out], d[out] = (f1 + s1 * (se[out] - 1.0), s1) if beyond == "extend" else (f1, 0.0)
    else:
        sel = se >= 1.0
        f1 = end_values[1]
        s1 = _raw_with_slope(f, 1.0 - 1e-12)[1] if beyond == "extend" else 0.0
        v[sel], d[sel] = f1 + s1 * (se[sel] - 1.0), s1
    return v, d


class SaturationLaw(ABC):
    """p_c(S_l), k_rl(S_l), k_rg(S_l) of one material region, with derivatives in S_l."""

    def __init__(self, s_lr: float = 0.0, s_gr: float = 0.0, eps: float = 1e-3) -> None:
        if not (0.0 <= s_lr < 1.0 and 0.0 <= s_gr < 1.0 and s_lr + s_gr < 1.0):
            raise ValueError("residual saturations must satisfy 0 ≤ S_lr, S_gr and S_lr + S_gr < 1")
        if not 0.0 < eps < 0.1:
            raise ValueError("regularisation width eps must be in (0, 0.1)")
        self.s_lr, self.s_gr, self.eps = float(s_lr), float(s_gr), float(eps)
        self._span = 1.0 - self.s_lr - self.s_gr

    # ---------------------------------------------------------------- raw laws (complex-safe)
    @abstractmethod
    def _pc(self, se: Any) -> Any: ...

    @abstractmethod
    def _krl(self, se: Any) -> Any: ...

    @abstractmethod
    def _krg(self, se: Any) -> Any: ...

    pc_modes: tuple[EndMode, EndMode] = ("linear", "smooth")
    krl_modes: tuple[EndMode, EndMode] = ("smooth", "smooth")
    krg_modes: tuple[EndMode, EndMode] = ("smooth", "smooth")
    pc_end_values: tuple[float, float] = (np.inf, 0.0)

    # ---------------------------------------------------------------- public interface
    def effective_saturation(self, s_l: ArrayLike) -> tuple[FloatArray, FloatArray]:
        """S_e of the clamped S_l and dS_e/dS_l (zero where S_l was clamped)."""
        s = np.asarray(s_l, dtype=float)
        sc = np.clip(s, 0.0, 1.0)
        dse = np.where(s == sc, 1.0 / self._span, 0.0)
        se = (sc - self.s_lr) / self._span
        # snap round-off at the residual ends so that end values are exact (U-B2)
        se = np.where(np.abs(se) < 1e-14, 0.0, np.where(np.abs(se - 1.0) < 1e-14, 1.0, se))
        return se, dse

    def _eval(
        self,
        raw: Raw,
        modes: tuple[EndMode, EndMode],
        ends: tuple[float, float],
        beyond: Any,
        s_l: ArrayLike,
    ) -> tuple[FloatArray, FloatArray]:
        se, dse = self.effective_saturation(s_l)
        v, d = regularised(raw, se, self.eps, modes[0], modes[1], ends, beyond)
        return v, d * dse

    def capillary_pressure(self, s_l: ArrayLike) -> tuple[FloatArray, FloatArray]:
        """p_c = p_g − p_l [Pa] and dp_c/dS_l."""
        return self._eval(self._pc, self.pc_modes, self.pc_end_values, "extend", s_l)

    def relperm_liquid(self, s_l: ArrayLike) -> tuple[FloatArray, FloatArray]:
        v, d = self._eval(self._krl, self.krl_modes, (0.0, 1.0), "hold", s_l)
        se, _ = self.effective_saturation(s_l)
        zero = se <= 0.0
        return np.where(zero, 0.0, v), np.where(zero, 0.0, d)

    def relperm_gas(self, s_l: ArrayLike) -> tuple[FloatArray, FloatArray]:
        v, d = self._eval(self._krg, self.krg_modes, (1.0, 0.0), "hold", s_l)
        se, _ = self.effective_saturation(s_l)
        zero = se >= 1.0
        return np.where(zero, 0.0, v), np.where(zero, 0.0, d)

    def interfacial_energy(self, s_l: ArrayLike) -> tuple[FloatArray, FloatArray]:
        """U(S_l) = ∫_{S_l}^{1} p_c(s) ds [Pa] (Coussy 2004) and dU/dS_l = −p_c(S_l).

        Composite 12-point Gauss–Legendre quadrature on the pieces of the regularised p_c, with
        geometric subdivision towards both ends (U-B4). The integrals from every break
        point to 1 are cached; a query adds one 12-point rule from S_l to the next break point
        (vectorised)."""
        s = np.clip(np.asarray(s_l, dtype=float), 0.0, 1.0)
        if not hasattr(self, "_u_cache"):
            breaks = np.unique(np.concatenate([self._breaks_in_sl(), [1.0]]))
            seg = np.array([self._integrate(lo, hi) for lo, hi in pairwise(breaks)])
            tail = np.concatenate([np.cumsum(seg[::-1])[::-1], [0.0]])  # ∫ from breaks[j] to 1
            self._u_cache = (breaks, tail)
        breaks, tail = self._u_cache
        flat = s.reshape(-1)
        j = np.searchsorted(breaks, flat, side="right")  # first break strictly above S_l
        j = np.minimum(j, breaks.size - 1)
        hi = breaks[j]
        lo = flat
        x = 0.5 * (hi - lo)[:, None] * _GL_X[None, :] + 0.5 * (hi + lo)[:, None]
        pcq = self.capillary_pressure(x.reshape(-1))[0].reshape(x.shape)
        part = 0.5 * (hi - lo) * (pcq @ _GL_W)
        u = np.where(flat >= 1.0, 0.0, part + tail[j]).reshape(s.shape)
        return u, -self.capillary_pressure(s)[0]

    def _breaks_in_sl(self) -> FloatArray:
        se_breaks = np.array([0.0, self.eps, 1.0 - self.eps, 1.0])
        # geometric subdivision towards both ends of the raw law: p_c is steep at small S_e and
        # may have an infinite slope at S_e → 1 (van Genuchten)
        lo = np.geomspace(self.eps, 0.5, 30)
        hi = 1.0 - np.geomspace(self.eps, 0.5, 30)
        se = np.concatenate([se_breaks, lo, hi])
        return np.unique(np.clip(self.s_lr + self._span * se, 0.0, 1.0))

    def _integrate(self, lo: float, hi: float) -> float:
        x = 0.5 * (hi - lo) * _GL_X + 0.5 * (hi + lo)
        return float(0.5 * (hi - lo) * np.dot(_GL_W, self.capillary_pressure(x)[0]))


class BrooksCorey(SaturationLaw):
    """Brooks & Corey (1964) with Burdine (1953) relative permeabilities."""

    def __init__(
        self,
        entry_pressure: float,
        lam: float,
        s_lr: float = 0.0,
        s_gr: float = 0.0,
        eps: float = 1e-3,
    ) -> None:
        if not (entry_pressure > 0.0 and lam > 0.0):
            raise ValueError("entry pressure and λ must be positive")
        super().__init__(s_lr, s_gr, eps)
        self.p_e, self.lam = float(entry_pressure), float(lam)
        self.pc_end_values = (np.inf, self.p_e)

    pc_modes = ("linear", "smooth")
    krl_modes = ("smooth", "smooth")
    krg_modes = ("smooth", "smooth")

    def _pc(self, se: Any) -> Any:
        return self.p_e * se ** (-1.0 / self.lam)

    def _krl(self, se: Any) -> Any:
        return se ** ((2.0 + 3.0 * self.lam) / self.lam)

    def _krg(self, se: Any) -> Any:
        return (1.0 - se) ** 2 * (1.0 - se ** ((2.0 + self.lam) / self.lam))


class VanGenuchten(SaturationLaw):
    """van Genuchten (1980) p_c, Mualem (1976) k_rl, Parker et al. (1987) k_rg; m = 1 − 1/n."""

    def __init__(
        self, alpha: float, n: float, s_lr: float = 0.0, s_gr: float = 0.0, eps: float = 1e-3
    ) -> None:
        if not (alpha > 0.0 and n > 1.0):
            raise ValueError("α must be positive and n > 1")
        super().__init__(s_lr, s_gr, eps)
        self.alpha, self.n = float(alpha), float(n)
        self.m = 1.0 - 1.0 / self.n
        self.pc_end_values = (np.inf, 0.0)

    pc_modes = ("linear", "hermite")
    krl_modes = ("smooth", "hermite")
    krg_modes = ("smooth", "hermite")

    def _pc(self, se: Any) -> Any:
        return (se ** (-1.0 / self.m) - 1.0) ** (1.0 / self.n) / self.alpha

    def _krl(self, se: Any) -> Any:
        return se**0.5 * (1.0 - (1.0 - se ** (1.0 / self.m)) ** self.m) ** 2

    def _krg(self, se: Any) -> Any:
        return (1.0 - se) ** 0.5 * (1.0 - se ** (1.0 / self.m)) ** (2.0 * self.m)


class LiakopoulosLaw(SaturationLaw):
    """The laws of the Liakopoulos (1965) drainage benchmark as implemented in OpenGeoSys
    (MaterialLib/MPL, commit 325a1bf3):

    * S_l = 1 − a p_c^b (a = 1.9722e-11, b = 2.4279), inverted: p_c = ((1 − S_l)/a)^(1/b);
    * k_rl = max(0, 1 − c (1 − S_l)^d) (c = 2.207, d = 1.0121) for S_l > S_lr = 0.2, else 0;
    * k_rg = max(k_min, (1 − S_e)² (1 − S_e^((2+λ)/λ))) with λ = 3, k_min = 1e-4,
      S_e = (S_l − S_lr)/(1 − S_lr); k_rg = k_min for S_e ≥ 1 and 1 for S_e ≤ 0.

    Evaluated in 1 − S_l directly (no loss of digits near saturation). Regularisation
    `[CHOICE]`: p_c has an infinite slope at S_l = 1; on 1 − S_l ≤ (1 − S_lr) ε a cubic Hermite
    segment joins the law to p_c(1) = 0 (ε = 1e-9: p_c < 3 Pa there); below S_lr, p_c continues
    linearly. The OGS saturation cap S_l ≥ S_lr is not needed with S_l as the unknown."""

    def __init__(
        self,
        a: float = 1.9722e-11,
        b: float = 2.4279,
        c: float = 2.207,
        d: float = 1.0121,
        lam: float = 3.0,
        k_min: float = 1e-4,
        s_lr: float = 0.2,
        eps: float = 1e-9,
    ) -> None:
        super().__init__(s_lr, 0.0, eps)
        self.a, self.b, self.c, self.d = float(a), float(b), float(c), float(d)
        self.lam, self.k_min = float(lam), float(k_min)
        self.pc_end_values = (np.inf, 0.0)

    # the raw laws in S_e (used by nothing but the abstract interface)
    def _pc(self, se: Any) -> Any:
        return (self._span * (1.0 - se) / self.a) ** (1.0 / self.b)

    def _krl(self, se: Any) -> Any:
        return 1.0 - self.c * (self._span * (1.0 - se)) ** self.d

    def _krg(self, se: Any) -> Any:
        return (1.0 - se) ** 2 * (1.0 - se ** ((2.0 + self.lam) / self.lam))

    def capillary_pressure(self, s_l: ArrayLike) -> tuple[FloatArray, FloatArray]:
        s = np.asarray(s_l, dtype=float)
        sc = np.clip(s, 0.0, 1.0)
        inside = s == sc
        dd = 1.0 - sc  # 1 − S_l
        d_eps = self._span * self.eps
        d_max = self._span  # S_l = S_lr

        def law(x: Any) -> tuple[Any, Any]:
            v = (x / self.a) ** (1.0 / self.b)
            return v, v / (self.b * x)  # dp_c/d(1 − S_l)

        v = np.empty_like(dd)
        g = np.empty_like(dd)  # derivative with respect to (1 − S_l)
        mid = (dd > d_eps) & (dd < d_max)
        if np.any(mid):
            v[mid], g[mid] = law(dd[mid])
        fe, ge = law(d_eps)
        lo = dd <= d_eps
        if np.any(lo):
            v[lo], g[lo] = _hermite(dd[lo], 0.0, d_eps, 0.0, fe / d_eps, float(fe), float(ge))
        fm, gm = law(d_max)
        hi = dd >= d_max
        v[hi], g[hi] = fm + gm * (dd[hi] - d_max), gm
        return v, np.where(inside, -g, 0.0)

    def relperm_liquid(self, s_l: ArrayLike) -> tuple[FloatArray, FloatArray]:
        s = np.asarray(s_l, dtype=float)
        sc = np.clip(s, 0.0, 1.0)
        dd = 1.0 - sc
        raw = 1.0 - self.c * dd**self.d
        draw = self.c * self.d * dd ** (self.d - 1.0) if self.d >= 1.0 else np.inf
        ok = (sc > self.s_lr) & (raw > 0.0)
        return np.where(ok, raw, 0.0), np.where(ok & (s == sc), draw, 0.0)

    def relperm_gas(self, s_l: ArrayLike) -> tuple[FloatArray, FloatArray]:
        s = np.asarray(s_l, dtype=float)
        sc = np.clip(s, 0.0, 1.0)
        se = (sc - self.s_lr) / self._span
        sei = np.clip(se, 0.0, 1.0)
        e = (2.0 + self.lam) / self.lam
        raw = (1.0 - sei) ** 2 * (1.0 - sei**e)
        draw = (-2.0 * (1.0 - sei) * (1.0 - sei**e) - (1.0 - sei) ** 2 * e * sei ** (e - 1.0)) / (
            self._span
        )
        val = np.where(se >= 1.0, self.k_min, np.where(se <= 0.0, 1.0, np.maximum(raw, self.k_min)))
        active = (se > 0.0) & (se < 1.0) & (raw > self.k_min) & (s == sc)
        return val, np.where(active, draw, 0.0)


class DryRegionExtension(SaturationLaw):
    """Bounded extension of a law's capillary pressure to S_l = 0 (Webb 2000).

    Webb, S. W. (2000), A simple extension of two-phase characteristic curves to include the dry
    region, *Water Resources Research* 36(6), 1425–1430, doi:10.1029/2000WR900057: below a
    junction S_m the curve is replaced by a straight line in (S_l, ln p_c) through
    (0, ln p_c,max), tangent to the original curve at S_m (value and slope continuous):

        p_c = p_c,max (p_c(S_m)/p_c,max)^(S_l/S_m),   S_l < S_m.

    No refit of the original curve; the relative permeabilities are those of the original law
    (k_rl = 0 below the residual saturation: the liquid leaves only by evaporation).
    ``pc_max`` defaults to 1 GPa, the oven-dry value fitted by Rossi & Nimmo (1994) and Webb (2000)
    (as reported by later work; [CHECK] against the paper's table when the PDF is at hand).
    """

    def __init__(self, base: SaturationLaw, pc_max: float = 1.0e9) -> None:
        super().__init__(base.s_lr, base.s_gr, base.eps)
        self.base, self.pc_max = base, float(pc_max)
        self.s_m, self.pc_m = self._junction()
        self._slope = (np.log(self.pc_m) - np.log(self.pc_max)) / self.s_m  # d ln p_c / dS_l

    def _junction(self) -> tuple[float, float]:
        """Tangency of the line from (0, ln p_c,max): F(S) = S d(ln p_c)/dS − ln(p_c/p_c,max) = 0
        on the raw part of the curve (S_e > eps), by bisection."""
        lo = self.s_lr + self._span * self.base.eps * (1.0 + 1e-9)
        hi = self.s_lr + self._span * (1.0 - self.base.eps)

        def f(s: float) -> float:
            pc, dpc = self.base.capillary_pressure(np.array([s]))
            return float(s * dpc[0] / pc[0] - np.log(pc[0] / self.pc_max))

        flo, fhi = f(lo), f(hi)
        if not (flo < 0.0 < fhi):
            raise ValueError(
                "DryRegionExtension: no tangent junction on the raw curve "
                f"(F({lo:.4g}) = {flo:.3g}, F({hi:.4g}) = {fhi:.3g}); p_c,max too small?"
            )
        for _ in range(200):
            mid = 0.5 * (lo + hi)
            if f(mid) < 0.0:
                lo = mid
            else:
                hi = mid
            if hi - lo < 1e-15:
                break
        s_m = 0.5 * (lo + hi)
        return s_m, float(self.base.capillary_pressure(np.array([s_m]))[0][0])

    # raw laws are those of the base law (used only through the base's own methods)
    def _pc(self, se: Any) -> Any:
        return self.base._pc(se)

    def _krl(self, se: Any) -> Any:
        return self.base._krl(se)

    def _krg(self, se: Any) -> Any:
        return self.base._krg(se)

    def capillary_pressure(self, s_l: ArrayLike) -> tuple[FloatArray, FloatArray]:
        # below S_m the log-linear branch also continues smoothly to S_l < 0 (Newton iterates of a
        # dry cell sit at S_l = 0, where a clamp would put a kink in p_c and its derivative)
        s = np.asarray(s_l, dtype=float)
        sc = np.minimum(s, 1.0)
        v, d = self.base.capillary_pressure(np.clip(sc, self.s_m, 1.0))
        dry = sc < self.s_m
        ve = self.pc_max * np.exp(self._slope * np.minimum(sc, self.s_m))
        v = np.where(dry, ve, v)
        d = np.where(dry, ve * self._slope, np.where(s == sc, d, 0.0))
        return v, d

    def relperm_liquid(self, s_l: ArrayLike) -> tuple[FloatArray, FloatArray]:
        return self.base.relperm_liquid(s_l)

    def relperm_gas(self, s_l: ArrayLike) -> tuple[FloatArray, FloatArray]:
        return self.base.relperm_gas(s_l)

    def _breaks_in_sl(self) -> FloatArray:
        b = self.base._breaks_in_sl()
        return np.unique(np.concatenate([b[b > self.s_m], [0.0, self.s_m],
                                         np.linspace(0.0, self.s_m, 9)]))  # fmt: skip
