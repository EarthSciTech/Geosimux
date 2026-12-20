"""Weighted nonlinear least squares with Wald, profile-likelihood and bootstrap uncertainty.

. The module is model-agnostic: a forward model is any
callable ``model(theta) -> y_pred`` on a fixed observation grid. Parameters are in the
transformed space the caller chooses (e.g. ln A).

Profile likelihood: with the variance profiled out, ln L = −(n/2) ln(RSS) + const, so the 95 %
interval of θ_j is {θ_j : n ln(RSS_j(θ_j)/RSS_min) ≤ χ²₁,₀.₉₅ = 3.84}.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

import numpy as np
from numpy.typing import ArrayLike, NDArray

FloatArray = NDArray[np.float64]
Model = Callable[[FloatArray], FloatArray]

CHI2_1_95 = 3.841458820694124
Z_95 = 1.959963984540054


@dataclass
class FitResult:
    """Outcome of :func:`fit`."""

    theta: FloatArray
    names: tuple[str, ...]
    rss: float
    n_observations: int
    jacobian: FloatArray
    success: bool
    message: str
    n_evaluations: int
    residuals: FloatArray = field(repr=False)

    @property
    def n_parameters(self) -> int:
        return int(self.theta.size)

    @property
    def s2(self) -> float:
        """Residual variance estimate RSS/(n − k)."""
        return self.rss / max(self.n_observations - self.n_parameters, 1)

    @property
    def covariance(self) -> FloatArray:
        jtj = self.jacobian.T @ self.jacobian
        return np.asarray(self.s2 * np.linalg.pinv(jtj), dtype=np.float64)

    def wald_interval(self, z: float = Z_95) -> FloatArray:
        """(k, 2) intervals θ̂ ± z √Cov_ii."""
        se = np.sqrt(np.maximum(np.diag(self.covariance), 0.0))
        return np.column_stack([self.theta - z * se, self.theta + z * se])

    def correlation(self) -> FloatArray:
        c = self.covariance
        d = np.sqrt(np.maximum(np.diag(c), 1e-300))
        return np.asarray(c / np.outer(d, d))


def _check_bounds(theta0: FloatArray, lower: FloatArray, upper: FloatArray) -> None:
    if theta0.shape != lower.shape or theta0.shape != upper.shape:
        raise ValueError("theta0, lower and upper must have the same shape")
    if np.any(~np.isfinite(theta0)):
        raise ValueError("non-finite starting value")
    if np.any(lower >= upper):
        raise ValueError(f"inadmissible bounds: lower ≥ upper at {np.where(lower >= upper)[0]}")
    if np.any(theta0 < lower) or np.any(theta0 > upper):
        raise ValueError("starting value outside the admissible bounds")


def fit(
    model: Model,
    y: ArrayLike,
    theta0: ArrayLike,
    lower: ArrayLike,
    upper: ArrayLike,
    names: Sequence[str] | None = None,
    weights: ArrayLike | None = None,
    x_scale: ArrayLike | str = "jac",
    max_nfev: int = 2000,
    diff_step: float = 1e-7,
) -> FitResult:
    """Minimise Σ w_i (y_i − model(θ)_i)² within bounds (TRF); refuse inadmissible input."""
    from scipy.optimize import least_squares

    yv = np.asarray(y, dtype=float)
    t0 = np.asarray(theta0, dtype=float).copy()
    lo, hi = np.asarray(lower, dtype=float), np.asarray(upper, dtype=float)
    _check_bounds(t0, lo, hi)
    w = np.ones_like(yv) if weights is None else np.sqrt(np.asarray(weights, dtype=float))
    nfev = [0]

    def resid(theta: FloatArray) -> FloatArray:
        nfev[0] += 1
        return np.asarray(w * (model(theta) - yv), dtype=float)

    res = least_squares(
        resid,
        t0,
        bounds=(lo, hi),
        method="trf",
        x_scale=x_scale,
        xtol=1e-12,
        ftol=1e-12,
        gtol=1e-12,
        max_nfev=max_nfev,
        diff_step=diff_step,
    )
    r = np.asarray(res.fun, dtype=float)
    return FitResult(
        theta=np.asarray(res.x, dtype=float),
        names=tuple(names) if names is not None else tuple(f"p{i}" for i in range(t0.size)),
        rss=float(r @ r),
        n_observations=int(yv.size),
        jacobian=np.asarray(res.jac, dtype=float),
        success=bool(res.success),
        message=str(res.message),
        n_evaluations=nfev[0],
        residuals=r,
    )


@dataclass
class Profile:
    """Profile of one parameter: grid, minimised RSS, and the likelihood-ratio interval."""

    index: int
    grid: FloatArray
    rss: FloatArray
    rss_min: float
    n_observations: int

    @property
    def statistic(self) -> FloatArray:
        return np.asarray(self.n_observations * np.log(self.rss / self.rss_min))

    def interval(self, threshold: float = CHI2_1_95) -> tuple[float, float, bool, bool]:
        """(lo, hi, open_lo, open_hi): the grid range with statistic ≤ threshold.

        The ends are linearly interpolated; an end is *open* when the statistic does not
        exceed the threshold at that end of the grid.
        """
        s = self.statistic
        inside = np.where(s <= threshold)[0]
        if inside.size == 0:
            return (float("nan"), float("nan"), False, False)
        i0, i1 = int(inside[0]), int(inside[-1])
        g = self.grid
        if i0 == 0:
            lo, open_lo = float(g[0]), True
        else:
            lo = float(np.interp(threshold, [s[i0], s[i0 - 1]], [g[i0], g[i0 - 1]]))
            open_lo = False
        if i1 == g.size - 1:
            hi, open_hi = float(g[-1]), True
        else:
            hi = float(np.interp(threshold, [s[i1], s[i1 + 1]], [g[i1], g[i1 + 1]]))
            open_hi = False
        return lo, hi, open_lo, open_hi


def profile(
    model: Model,
    y: ArrayLike,
    best: FitResult,
    index: int,
    grid: ArrayLike,
    lower: ArrayLike,
    upper: ArrayLike,
    weights: ArrayLike | None = None,
) -> Profile:
    """Profile likelihood of parameter ``index``: refit the others at each grid value.

    Each refit starts from the previous grid point's solution (continuation outward from the
    optimum).
    """
    g = np.asarray(grid, dtype=float)
    lo, hi = np.asarray(lower, dtype=float), np.asarray(upper, dtype=float)
    free = np.array([i for i in range(best.theta.size) if i != index])
    rss = np.full(g.size, np.nan)
    order = np.argsort(np.abs(g - best.theta[index]))
    start: dict[int, FloatArray] = {}
    for j in order:
        # continuation: start from the nearest already-profiled point
        done = [k for k in start if (g[k] - best.theta[index]) * (g[j] - best.theta[index]) >= 0]
        if done:
            k = min(done, key=lambda k: abs(g[k] - g[j]))
            t0 = start[k]
        else:
            t0 = best.theta[free]
        t0 = np.clip(t0, lo[free] + 1e-12 * (hi[free] - lo[free]), hi[free])

        def sub(theta_free: FloatArray, j: int = int(j)) -> FloatArray:
            th = best.theta.copy()
            th[free] = theta_free
            th[index] = g[j]
            return model(th)

        r = fit(sub, y, t0, lo[free], hi[free], weights=weights)
        rss[j] = r.rss
        start[int(j)] = r.theta
    return Profile(index, g, rss, min(best.rss, float(np.nanmin(rss))), best.n_observations)


def block_bootstrap(
    model: Model,
    y: ArrayLike,
    best: FitResult,
    lower: ArrayLike,
    upper: ArrayLike,
    block: int,
    n_boot: int,
    rng: np.random.Generator,
) -> FloatArray:
    """Circular moving-block residual bootstrap: (n_boot, k) refitted parameters."""
    yv = np.asarray(y, dtype=float)
    fitted = yv + best.residuals  # residuals are model − y (unweighted fits)
    e = -best.residuals
    n = e.size
    n_blocks = int(np.ceil(n / block))
    out = np.zeros((n_boot, best.theta.size))
    for b in range(n_boot):
        starts = rng.integers(0, n, size=n_blocks)
        idx = (starts[:, None] + np.arange(block)[None, :]).reshape(-1)[:n] % n
        y_star = fitted + e[idx]
        r = fit(model, y_star, best.theta, lower, upper)
        out[b] = r.theta
    return out


def yule_walker_ar(e: ArrayLike, p_max: int | None = None) -> FloatArray:
    """AR coefficients a_1 … a_p of a centred series by Yule–Walker, p chosen by AIC.

    Levinson–Durbin recursion on the biased autocovariances; p ≤ p_max (default
    ⌊10 log₁₀ n⌋, Bühlmann 1997). AIC(p) = n ln σ²_p + 2p. Returns an empty array for p = 0.
    """
    x = np.asarray(e, dtype=float)
    x = x - float(np.mean(x))
    n = x.size
    pm = int(10.0 * np.log10(n)) if p_max is None else int(p_max)
    pm = max(0, min(pm, n - 1))
    acov = np.array([np.dot(x[: n - k], x[k:]) / n for k in range(pm + 1)])
    if acov[0] <= 0.0:
        return np.zeros(0)
    best_aic, best = n * np.log(acov[0]), np.zeros(0)
    a = np.zeros(0)
    sigma2 = acov[0]
    for k in range(1, pm + 1):
        refl = (acov[k] - np.dot(a, acov[k - 1 : 0 : -1])) / sigma2
        a = np.concatenate([a - refl * a[::-1], [refl]])
        sigma2 *= 1.0 - refl**2
        if sigma2 <= 0.0:
            break
        aic = n * np.log(sigma2) + 2.0 * k
        if aic < best_aic:
            best_aic, best = aic, a.copy()
    return best


def sieve_bootstrap(
    model: Model,
    y: ArrayLike,
    best: FitResult,
    lower: ArrayLike,
    upper: ArrayLike,
    n_boot: int,
    rng: np.random.Generator,
    p_max: int | None = None,
    burn_in: int = 100,
) -> FloatArray:
    """Sieve (AR) residual bootstrap: (n_boot, k) refitted parameters.

    The centred residuals are fitted by an AR(p) model (:func:`yule_walker_ar`); replicates are
    generated from i.i.d. draws of the centred innovations with a discarded burn-in.
    """
    yv = np.asarray(y, dtype=float)
    fitted = yv + best.residuals  # residuals are model − y (unweighted fits)
    e = -best.residuals
    e = e - float(np.mean(e))
    n = e.size
    a = yule_walker_ar(e, p_max)
    p = a.size
    innov = np.array([e[i] - np.dot(a, e[i - p : i][::-1]) for i in range(p, n)]) if p else e.copy()
    innov = innov - float(np.mean(innov))
    m = n + burn_in + p
    out = np.zeros((n_boot, best.theta.size))
    for b in range(n_boot):
        eps = rng.choice(innov, size=m, replace=True)
        es = np.zeros(m)
        for i in range(m):
            es[i] = eps[i] + (np.dot(a, es[i - p : i][::-1]) if p and i >= p else 0.0)
        r = fit(model, fitted + es[-n:], best.theta, lower, upper)
        out[b] = r.theta
    return out


def fgls_ar_fit(
    model: Model,
    y: ArrayLike,
    theta0: ArrayLike,
    lower: ArrayLike,
    upper: ArrayLike,
    p_max: int | None = None,
    iterations: int = 2,
) -> tuple[FitResult, FloatArray]:
    """Feasible GLS with an AR(p) error model (Cochrane–Orcutt type).

    OLS first; then, ``iterations`` times: AR(p) from the current residuals
    (:func:`yule_walker_ar`) and a refit of the prewhitened problem
    r̃_i = r_i − Σ_j a_j r_{i−j} (i > p). Returns the last fit (its covariance and Wald interval
    refer to the prewhitened problem) and the AR coefficients.
    """
    yv = np.asarray(y, dtype=float)
    best = fit(model, yv, theta0, lower, upper)
    a = np.zeros(0)
    for _ in range(iterations):
        # AR from the raw residuals y − f(θ̂) (not the prewhitened residuals of the last fit)
        a = yule_walker_ar(yv - np.asarray(model(best.theta), dtype=float), p_max)
        p = a.size
        if p == 0:
            break

        def filt(v: FloatArray, a: FloatArray = a, p: int = p) -> FloatArray:
            out = v[p:].copy()
            for j in range(1, p + 1):
                out -= a[j - 1] * v[p - j : v.size - j]
            return out

        yf = filt(yv)
        best = fit(
            lambda th: filt(np.asarray(model(th), dtype=float)), yf, best.theta, lower, upper
        )
    return best, a
