"""Shared pieces of the isotropic radial return (spec 01 §G.3 with X = 0 and no Kelvin branch).

For every level without a back stress, backward Euler on the flow rule (D.1) gives

    s_{n+1} = s^tr − 2G Δγ N,   N = (3/2) s^tr / q^tr,   q_{n+1} = q^tr − 3G Δγ,

so the direction is fixed by the elastic predictor and only the scalar Δγ is unknown. Each
model supplies a scalar residual F̃(Δγ) in overstress form (spec 01 G.8). It is strictly
decreasing, with F̃(0) > 0 and F̃(Δγ_ub) < 0 (spec 01 §G.3 step 8), and is solved here by
safeguarded Newton inside the bracket.

**Complex-step safety.** Every branch decision (active set, bracket updates,
guards) uses the real part, arrays are allocated with the input dtype, and complex iterates
get :data:`COMPLEX_POLISH_STEPS` final Newton steps. A strain or temperature with an
imaginary perturbation i·h therefore propagates analytically, and Im(σ)/h is the exact
directional derivative of the discrete update. Real inputs follow exactly the same path as
before.

The consistent tangent follows from the implicit-function theorem (spec 01 G.11). With
dΔγ/dε = a N (``a`` from the model, a = (2G/σ_ref)/(−∂F̃/∂Δγ)), the tangent is

    C = 3K 𝕀_vol + 2G(1 − 3GΔγ/q^tr) 𝕀_dev + (4G²Δγ/q^tr − 2G a) N⊗N − K β_c a I⊗N,

which equals (G.13) for L1 and its (G.14) extension for L2a.

**Pressure-dependent compaction (spec 01 F.13).** For the levels whose scalar
residual does not depend on the mean stress (L1, L2b), Δγ is solved first and the mean stress
follows from one scalar equation, solved in closed form by :func:`compaction_return`.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from geosimux.constitutive.base import IntArray
from geosimux.core.errors import LocalSolveFailure
from geosimux.core.tensors import I2, I4_DEV, I4_VOL, FloatArray, dev, outer, von_mises

MAX_LOCAL_ITERATIONS = 200
"""Bisection alone halves the bracket each time, so 200 iterations always suffice."""

RESIDUAL_TOLERANCE = 1e-13
"""Relative tolerance on the dimensionless overstress residual F̃ (spec 01 §G.3 step 8)."""

COMPLEX_POLISH_STEPS = 3
"""Extra Newton steps applied only to complex iterates, so the imaginary part (the complex-step
derivative) converges even if the real part met the tolerance right after a bisection step."""

ScalarResidual = Callable[[FloatArray], tuple[FloatArray, FloatArray]]
"""``x ↦ (F̃(x), dF̃/dx)``, elementwise over the active points."""


def elastic_trial(
    shear: float, strain: FloatArray, eps_cr_n: FloatArray
) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Trial deviator ``s^tr``, its von Mises measure ``q^tr`` and the flow direction ``N``.

    ``N = (3/2) s^tr / q^tr`` where ``q^tr > 0`` and zero elsewhere, shapes (n,3,3), (n,), (n,3,3).
    """
    s_tr = 2.0 * shear * dev(strain - eps_cr_n)
    q_tr = von_mises(s_tr)
    positive = np.real(q_tr) > 0.0
    safe_q = np.where(positive, q_tr, 1.0)
    flow = np.where(positive[:, None, None], 1.5 * s_tr / safe_q[:, None, None], 0.0)
    return s_tr, q_tr, flow


def solve_bracketed(
    residual: ScalarResidual,
    upper: FloatArray,
    initial: FloatArray,
    scale: FloatArray,
    model_name: str,
) -> tuple[FloatArray, IntArray]:
    """Root of a strictly decreasing ``F̃`` on ``(0, upper)`` by safeguarded Newton.

    Parameters
    ----------
    residual
        Returns ``(F̃, dF̃/dx)``; requires ``F̃(0⁺) > 0`` and ``F̃(upper) < 0``.
    upper
        Upper end of the bracket (Δγ at which the overstress vanishes).
    initial
        Starting point, strictly inside the bracket.
    scale
        Convergence scale: converged when ``|F̃| ≤ RESIDUAL_TOLERANCE·(1 + scale)``.
    model_name
        Used in the error message.

    Raises
    ------
    LocalSolveFailure
        If any point fails to converge (it then triggers a global step cut, spec 01 §G.6).
    """
    lo = np.zeros_like(upper)
    hi = upper.copy()
    x = initial.copy()
    its = np.zeros(upper.shape, dtype=np.int64)
    done = np.zeros(upper.shape, dtype=bool)
    for _ in range(MAX_LOCAL_ITERATIONS):
        f, df = residual(x)
        # Residual test first: a converged point keeps its current x (see the L1 note in
        # norton.py: stepping again could land outside a bracket that collapsed onto x).
        done |= np.abs(np.real(f)) <= RESIDUAL_TOLERANCE * (1.0 + np.real(scale))
        if np.all(done):
            return polish(residual, x), its
        positive = np.real(f) > 0.0
        lo = np.where(positive, x, lo)
        hi = np.where(positive, hi, x)
        with np.errstate(divide="ignore", invalid="ignore"):
            x_new = x - f / df
        bad = (
            ~np.isfinite(x_new) | (np.real(x_new) <= np.real(lo)) | (np.real(x_new) >= np.real(hi))
        )
        x_new = np.where(bad, 0.5 * (lo + hi), x_new)
        stagnated = np.abs(np.real(x_new - x)) <= 1e-15 * np.maximum(np.abs(np.real(x)), 1e-300)
        its = its + (~done).astype(np.int64)
        x = np.where(done, x, x_new)
        done |= stagnated
    failed = tuple(int(i) for i in np.flatnonzero(~done))
    raise LocalSolveFailure(f"{model_name} local solve did not converge", failed)


def polish(residual: ScalarResidual, x: FloatArray) -> FloatArray:
    """Complex iterates only: :data:`COMPLEX_POLISH_STEPS` plain Newton steps (no-op if real)."""
    if not np.iscomplexobj(x):
        return x
    for _ in range(COMPLEX_POLISH_STEPS):
        f, df = residual(x)
        x = x - f / df
    return x


def isotropic_tangent(
    bulk: float,
    shear: float,
    beta_c: float,
    flow: FloatArray,
    dgamma: FloatArray,
    q_tr: FloatArray,
    a: FloatArray,
) -> FloatArray:
    """Algorithmic tangent dσ'/dε for a radial return with ``dΔγ/dε = a N`` (module docstring).

    ``a`` must be zero at points without flow; the result is then the elastic stiffness.
    """
    n_pts = flow.shape[0]
    safe_q = np.where(np.real(q_tr) > 0.0, q_tr, 1.0)
    ratio = np.where(np.real(dgamma) > 0.0, dgamma / safe_q, 0.0)
    expand = (slice(None), None, None, None, None)
    return (
        3.0 * bulk * I4_VOL
        + (2.0 * shear * (1.0 - 3.0 * shear * ratio))[expand] * I4_DEV
        + (4.0 * shear**2 * ratio - 2.0 * shear * a)[expand] * outer(flow, flow)
        - (bulk * beta_c * a)[expand] * outer(np.broadcast_to(I2, (n_pts, 3, 3)), flow)
    )


def rate_root(x: FloatArray, w: FloatArray, inv_n: float) -> tuple[FloatArray, FloatArray]:
    """``(x/w)^{1/n}`` and its x-derivative, guarded at ``x = 0`` (derivative → +∞ for n > 1)."""
    ratio = x / w
    value = ratio**inv_n
    with np.errstate(divide="ignore"):
        derivative = inv_n * ratio ** (inv_n - 1.0) / w
    return value, derivative


@dataclass(frozen=True)
class CompactionReturn:
    """Mean-stress update with the compaction form (F.13); all arrays of shape (n,)."""

    mean: FloatArray
    """σ'_m at t_{n+1} (tension positive)."""
    beta_c: FloatArray
    """β_c(σ''_m) = −β_c0 g ≤ 0 at the end-of-step state."""
    inv_dh: FloatArray
    """1/D_h with D_h = 1 + K β_c0 Δγ ∂g/∂p'' ≥ 1: scales every derivative of σ'_m."""
    dbeta_dpp: FloatArray
    """β_c0 ∂g/∂p'' (so that ∂β_c/∂p'' = −``dbeta_dpp``)."""


def compaction_return(
    bulk: float,
    beta_c0: float,
    sigma_c: float,
    mean_trial: FloatArray,
    pressure_shift: FloatArray,
    dgamma: FloatArray,
) -> CompactionReturn:
    """Solve σ'_m for the compaction form β_c = −β_c0 ⟨p''⟩/(⟨p''⟩ + σ_c), p'' = −σ''_m (F.13).

    Parameters
    ----------
    bulk, beta_c0, sigma_c
        Drained bulk modulus K, saturation ratio β_c0 ≥ 0 and pressure scale σ_c > 0.
    mean_trial
        K (ε_v − ε_v,n^cr − β_s ΔT): the mean effective stress without this step's volumetric
        creep (tension positive).
    pressure_shift
        (α_in − α) p, so that σ''_m = σ'_m + ``pressure_shift``.
    dgamma
        The solved creep increment Δγ ≥ 0.

    Notes
    -----
    With p''_tr = −(``mean_trial`` + ``pressure_shift``) and c₁ = K β_c0 Δγ, (G.9) becomes
    p'' + c₁ g(p'') = p''_tr. For p''_tr ≤ 0, g = 0 and p'' = p''_tr. For p''_tr > 0 it is the
    quadratic p''² + (σ_c + c₁ − p''_tr) p'' − p''_tr σ_c = 0, whose positive root lies in
    (0, p''_tr]. The root is written in the form that avoids cancellation for either sign of
    the linear coefficient. Branches use the real part (complex-step safe). The update is
    continuous at p''_tr = 0; its derivatives jump there (∂g/∂p'' from 0 to 1/σ_c).
    """
    pp_tr = -(mean_trial + pressure_shift)
    compressive = np.real(pp_tr) > 0.0
    safe_tr = np.where(compressive, pp_tr, 1.0)
    c1 = bulk * beta_c0 * dgamma
    b = sigma_c + c1 - safe_tr
    disc = np.sqrt(b * b + 4.0 * safe_tr * sigma_c)
    root_pos = 2.0 * safe_tr * sigma_c / np.where(np.real(b) > 0.0, b + disc, 1.0)
    root_neg = 0.5 * (disc - b)
    pp_c = np.where(np.real(b) > 0.0, root_pos, root_neg)
    pp = np.where(compressive, pp_c, pp_tr)
    g = np.where(compressive, pp_c / (pp_c + sigma_c), 0.0)
    dg = np.where(compressive, sigma_c / (pp_c + sigma_c) ** 2, 0.0)
    return CompactionReturn(
        mean=-pp - pressure_shift,
        beta_c=-beta_c0 * g,
        inv_dh=1.0 / (1.0 + c1 * dg),
        dbeta_dpp=beta_c0 * dg,
    )
