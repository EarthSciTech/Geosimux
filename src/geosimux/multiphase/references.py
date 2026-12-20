"""Reference solutions for immiscible two-phase flow (Stage B).

* :class:`BuckleyLeverett` — horizontal, incompressible, no capillarity (Buckley & Leverett
  1942, Trans. AIME 146, 107–116, doi:10.2118/942107-G): one shock from the initial state
  followed by a rarefaction (Welge tangent construction), for fractional-flow curves whose
  concave envelope on [S_init, S_inj] is one tangent segment followed by the curve itself
  (S-shaped curves); other shapes are rejected.
* :class:`McWhorterSunada` — horizontal displacement with capillarity, exact integral solution
  (McWhorter & Sunada 1990), unidirectional or countercurrent (MP-B2).
* :func:`capillary_gravity_equilibrium` — hydrostatic two-phase column with a free-water level
  (MP-B3, MP-B4): p_c(S_l(z)) = (ρ_l − ρ_g) g (z − z_fwl), layer by layer.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from itertools import pairwise

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.optimize import brentq

FloatArray = NDArray[np.float64]
Curve = Callable[[FloatArray], FloatArray]


@dataclass
class BuckleyLeverett:
    """Displacement of the resident phase by injection of saturation ``s_inj`` > ``s_init``.

    ``fractional_flow(S)`` is the fractional flow of the injected phase as a function of its own
    saturation, f = λ_inj/(λ_inj + λ_res); ``q`` the total Darcy velocity [m/s] and ``phi`` the
    porosity. Positions are measured from the inlet.
    """

    fractional_flow: Curve
    s_init: float
    s_inj: float
    q: float
    phi: float
    derivative: Curve | None = None
    """df/dS; central differences when not given (accuracy ~1e-9 then)."""
    n_grid: int = 20001

    def __post_init__(self) -> None:
        if not self.s_inj > self.s_init:
            raise ValueError("this solution assumes s_inj > s_init")
        s = np.linspace(self.s_init, self.s_inj, self.n_grid)
        f = np.asarray(self.fractional_flow(s), dtype=float)
        self._check_shape(s, f)
        self.s_shock = self._welge(s, f)
        self.f_shock = float(self.fractional_flow(np.array([self.s_shock]))[0])

    # ------------------------------------------------------------------------------------------
    def _fprime(self, s: ArrayLike) -> FloatArray:
        s = np.asarray(s, dtype=float)
        if self.derivative is not None:
            return np.asarray(self.derivative(s), dtype=float)
        h = 1e-7 * (self.s_inj - self.s_init)
        lo = np.clip(s - h, self.s_init, self.s_inj)
        hi = np.clip(s + h, self.s_init, self.s_inj)
        return (self.fractional_flow(hi) - self.fractional_flow(lo)) / (hi - lo)

    def _tangent_gap(self, s: float) -> float:
        f_i = float(self.fractional_flow(np.array([self.s_init]))[0])
        f_s = float(self.fractional_flow(np.array([s]))[0])
        return float(self._fprime(np.array([s]))[0]) * (s - self.s_init) - (f_s - f_i)

    def _check_shape(self, s: FloatArray, f: FloatArray) -> None:
        if np.any(np.diff(f) < -1e-12):
            raise ValueError("fractional flow must be non-decreasing in the injected saturation")

    def _welge(self, s: FloatArray, f: FloatArray) -> float:
        # largest secant slope from (s_init, f_init) locates the tangent point
        slope = (f[1:] - f[0]) / (s[1:] - s[0])
        k = int(np.argmax(slope)) + 1
        if k >= s.size - 1:  # chord to the injection state: a single shock
            return float(self.s_inj)
        lo, hi = s[max(k - 2, 1)], s[min(k + 2, s.size - 1)]
        if self._tangent_gap(lo) * self._tangent_gap(hi) > 0.0:
            raise ValueError("Welge tangent not bracketed: fractional flow not S-shaped")
        s_star = float(brentq(self._tangent_gap, lo, hi, xtol=1e-15, rtol=1e-15))
        # behind the shock the curve must be concave (speeds decreasing in S)
        ss = np.linspace(s_star, self.s_inj, 2001)
        if np.any(np.diff(self._fprime(ss)) > 1e-9 * np.max(np.abs(self._fprime(ss)))):
            raise ValueError("fractional flow not concave behind the shock")
        return s_star

    # ------------------------------------------------------------------------------------------
    def shock_position(self, t: float) -> float:
        return float(self.q * t / self.phi * self._fprime(np.array([self.s_shock]))[0])

    def saturation(self, x: ArrayLike, t: float) -> FloatArray:
        """S(x, t) of the injected phase."""
        x = np.asarray(x, dtype=float)
        out = np.full(x.shape, self.s_init)
        if t <= 0.0:
            return out
        xi = x * self.phi / (self.q * t)  # similarity variable = f'(S)
        v_max = float(self._fprime(np.array([self.s_inj]))[0])
        v_shock = float(self._fprime(np.array([self.s_shock]))[0])
        out[xi <= v_max] = self.s_inj
        fan = (xi > v_max) & (xi <= v_shock)
        for i in np.flatnonzero(fan):
            target = xi[i]
            out[i] = brentq(
                lambda s, v=target: float(self._fprime(np.array([s]))[0]) - v,
                self.s_shock,
                self.s_inj,
                xtol=1e-14,
            )
        return out

    def injected_volume_balance(self, t: float) -> float:
        """Relative error of ∫ (S − S_init) dx against q t (f_inj − f_init)/φ (U-B5).

        The constant inlet part is integrated exactly, the rarefaction fan by composite
        Gauss–Legendre quadrature of :meth:`saturation` on a graded partition."""
        tau = self.q * t / self.phi
        x_max = tau * float(self._fprime(np.array([self.s_inj]))[0])
        x_sh = self.shock_position(t)
        integral = x_max * (self.s_inj - self.s_init)
        gx, gw = np.polynomial.legendre.leggauss(32)
        # graded towards x_max, where S(x) may have a square-root singularity (f″(S_inj) = 0)
        edges = x_max + (x_sh - x_max) * np.linspace(0.0, 1.0, 61) ** 4
        for lo, hi in pairwise(edges):
            xq = 0.5 * (hi - lo) * gx + 0.5 * (hi + lo)
            integral += 0.5 * (hi - lo) * float(np.dot(gw, self.saturation(xq, t) - self.s_init))
        f = self.fractional_flow(np.array([self.s_init, self.s_inj]))
        return abs(integral / (tau * float(f[1] - f[0])) - 1.0)


def capillary_gravity_equilibrium(
    z: ArrayLike,
    z_fwl: float,
    rho_l: float,
    rho_g: float,
    g: float,
    inverse_pc: Callable[[FloatArray], FloatArray],
) -> FloatArray:
    """Liquid saturation of a hydrostatic column above a free-water level z_fwl (z upwards).

    p_c(z) = (ρ_l − ρ_g) g (z − z_fwl) for z > z_fwl, zero below; ``inverse_pc`` maps p_c ≥ 0 to
    S_l for the layer that contains the points (call per layer).
    """
    z = np.asarray(z, dtype=float)
    pc = np.maximum((rho_l - rho_g) * g * (z - z_fwl), 0.0)
    return np.asarray(inverse_pc(pc), dtype=float)


class McWhorterSunada:
    """Exact integral solution for horizontal displacement of a nonwetting phase by a wetting
    phase with capillarity (McWhorter & Sunada 1990, Water Resour. Res. 26(3), 399–413,
    doi:10.1029/WR026i003p00399).

    Wetting phase = liquid (S_w = S_l). ``unidirectional=True`` (R = 1): wetting fluid injected
    at x = 0 with q_w = A t^(−1/2) and no nonwetting outflow there (their Eqs. 5–19);
    ``unidirectional=False`` (R = 0): countercurrent (spontaneous) imbibition from x = 0 at the
    saturation S_0, nonwetting fluid leaving through x = 0 (their Eqs. 23–24). Both start from the
    uniform saturation S_i < S_0.

    The fractional-flow function F(S_w) is the fixed point of their Eq. 18,
    F = 1 − ∫_{S_w}^{S_0} (β − S_w) g dβ / ∫_{S_i}^{S_0} (β − S_i) g dβ, g = D/(F − f_n),
    solved by relaxed fixed-point iteration (as their Eq. 50) on a grid clustered at both ends,
    with g at the cell midpoints. A from Eq. 17 (24 for R = 0), F′ from Eq. 19, the profile from
    Eq. 10: x(S_w, t) = 2A(1 − f_i R)/φ · F′(S_w) · t^½. D (their Eq. 4) and f (Eq. 3) come from
    the saturation law with intrinsic permeability ``k``.
    """

    def __init__(
        self,
        law: object,
        mu_w: float,
        mu_nw: float,
        s_i: float,
        s_0: float,
        k: float,
        phi: float,
        unidirectional: bool,
        n: int = 20000,
        tol: float = 1e-13,
        relax: float = 0.5,
        max_iter: int = 20000,
    ) -> None:
        if not s_0 > s_i:
            raise ValueError("McWhorter–Sunada: S_0 must exceed S_i (wetting-phase invasion)")
        self.law, self.mu_w, self.mu_nw = law, float(mu_w), float(mu_nw)
        self.s_i, self.s_0, self.k, self.phi = float(s_i), float(s_0), float(k), float(phi)
        self.r = 1.0 if unidirectional else 0.0
        xi = np.linspace(0.0, 1.0, n + 1)
        self.s = 0.5 * (1.0 - np.cos(np.pi * xi))  # normalised S ∈ [0, 1], clustered at ends
        self.sw = self.s_i + (self.s_0 - self.s_i) * self.s
        sm = 0.5 * (self.s[1:] + self.s[:-1])
        self._ds = np.diff(self.s)
        self._sm = sm
        swm = self.s_i + (self.s_0 - self.s_i) * sm
        self.f_i = float(self._f(np.array([self.s_i]))[0])
        fm = self._f(swm)
        self._fn = (fm - self.f_i) * self.r / (1.0 - self.f_i * self.r)
        self._d = self._diffusivity(swm) * (self.s_0 - self.s_i)  # D per unit normalised S
        self.iterations = self._solve(tol, relax, max_iter)

    # ------------------------------------------------------------------------- hydraulic laws
    def _f(self, sw: FloatArray) -> FloatArray:
        lw = self.law.relperm_liquid(sw)[0] / self.mu_w  # type: ignore[attr-defined]
        ln = self.law.relperm_gas(sw)[0] / self.mu_nw  # type: ignore[attr-defined]
        return np.asarray(lw / (lw + ln))

    def _diffusivity(self, sw: FloatArray) -> FloatArray:
        """D(S_w) = −k k_rnw f/μ_nw dP_c/dS_w (their Eq. 4) [m²/s]."""
        _, dpc = self.law.capillary_pressure(sw)  # type: ignore[attr-defined]
        krn = self.law.relperm_gas(sw)[0]  # type: ignore[attr-defined]
        return np.asarray(-self.k * krn * self._f(sw) / self.mu_nw * dpc)

    # ------------------------------------------------------------------------- fixed point
    def _integrals(self, f_nodes: FloatArray) -> tuple[FloatArray, FloatArray, float]:
        fm = 0.5 * (f_nodes[1:] + f_nodes[:-1])
        g = self._d / np.maximum(fm - self._fn, 1e-300)
        w0 = g * self._ds
        w1 = self._sm * g * self._ds
        # G0(S) = ∫_S^1 g, G1(S) = ∫_S^1 β g (cumulative from the top, midpoint rule)
        g0 = np.concatenate([np.cumsum(w0[::-1])[::-1], [0.0]])
        g1 = np.concatenate([np.cumsum(w1[::-1])[::-1], [0.0]])
        return g0, g1, float(g1[0])

    def _solve(self, tol: float, relax: float, max_iter: int) -> int:
        f = np.ones_like(self.s)
        f[0] = 0.0
        it = 0
        while it < max_iter:
            it += 1
            g0, g1, total = self._integrals(f)
            new = 1.0 - (g1 - self.s * g0) / total
            change = float(np.max(np.abs(new - f)))
            f = relax * new + (1.0 - relax) * f
            if change < tol:
                break
        if change >= tol:
            raise RuntimeError(f"McWhorter–Sunada iteration did not converge (change {change:.2e})")
        self.F = f
        g0, _, total = self._integrals(f)
        self.F_prime = g0 / total / (self.s_0 - self.s_i)  # dF/dS_w at the nodes
        # A² = φ/(2(1 − f_i R)²) ∫ (S_w − S_i) D/(F − f_n) dS_w; in normalised S the integrand
        # carries (S_0 − S_i) S and dS_w = (S_0 − S_i) dS (D already includes one factor)
        self.A = float(
            np.sqrt(
                self.phi / (2.0 * (1.0 - self.f_i * self.r) ** 2) * (self.s_0 - self.s_i) * total
            )
        )
        return it

    # ------------------------------------------------------------------------- outputs
    def normalised_injection_parameter(self, p0: float) -> float:
        """A_n = A (1 − f_i)(2/(φ D_0))^½ with D_0 = k P_0/μ_w (their Eqs. B3–B4)."""
        d0 = self.k * p0 / self.mu_w
        return self.A * (1.0 - self.f_i) * np.sqrt(2.0 / (self.phi * d0))

    def position(self, t: float) -> FloatArray:
        """x(S_w, t) at the grid saturations ``self.sw`` (their Eq. 10)."""
        return 2.0 * self.A * (1.0 - self.f_i * self.r) / self.phi * self.F_prime * np.sqrt(t)

    def saturation(self, x: ArrayLike, t: float) -> FloatArray:
        """S_w(x, t): inverse of :meth:`position` (x decreases monotonically with S_w)."""
        xs = self.position(t)
        x = np.asarray(x, dtype=float)
        order = np.argsort(xs)
        out = np.interp(x, xs[order], self.sw[order])
        return np.where(x >= xs.max(), self.s_i, out)

    def wetting_inflow(self, t: float) -> float:
        """Cumulative wetting volume per unit area entered at x = 0: 2 A t^½ (Eq. 5a)."""
        return 2.0 * self.A * np.sqrt(t)
