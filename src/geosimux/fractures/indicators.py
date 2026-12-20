"""Fault-stability indicators from a stress state and a plane.

Conventions follow: tension-positive total stress σ; effective stress σ′ = σ + α p I;
indicators use the **compression-positive** resolved effective normal stress
σ′_n = −n·σ′·n and the resolved shear traction τ = σ′n − (n·σ′n) n.

- slip tendency T_s = |τ| / σ′_n (Morris, Ferrill & Henderson 1996, Geology 24(3):275–278,
  doi:10.1130/0091-7613(1996)024<0275:STAAFR>2.3.CO;2), here with the effective normal stress;
- dilation tendency T_d = (σ₁ − σ_n)/(σ₁ − σ₃) with σ₁ ≥ σ₃ the maximum and minimum principal
  compressive stresses (Ferrill et al. 1999, GSA Today 9(5), p. 4). An isotropic pore pressure
  cancels, so total and effective stresses give the same T_d;
- Coulomb failure function CFF = |τ| − (c + μ σ′_n) (> 0: frictional failure);
- critical pore-pressure increase Δp_c = [σ′_n − (|τ| − c)/μ] / α_f (≤ 0: already critical),
  for a pressure change that does not alter the total stress (no poroelastic stress path).

These are point indicators for a given stress; the coupled simulator evaluates the actual
interface state (stick, slip, open) with the return map of :mod:`geosimux.fractures.interface`.

- :func:`conductive_run`: the longest run of consecutive conductive levels of a
  fault along one coordinate (e.g. the dip coordinate) and whether it covers the whole fault.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ResolvedStress:
    """Resolved effective stress on planes (arrays of shape (n,))."""

    sigma_n: np.ndarray
    """Effective normal stress, compression positive [Pa]."""
    tau: np.ndarray
    """Magnitude of the resolved shear traction [Pa]."""


def resolve(
    stress: np.ndarray, normal: np.ndarray, pressure: np.ndarray | float = 0.0, biot: float = 1.0
) -> ResolvedStress:
    """Resolve tension-positive total stress (n, 3, 3) or (3, 3) on unit normals (n, 3) or (3,)."""
    sig = np.asarray(stress, dtype=float)
    N = np.asarray(normal, dtype=float)
    sig = sig[None] if sig.ndim == 2 else sig
    N = N[None] if N.ndim == 1 else N
    n = max(len(sig), len(N))
    sig = np.broadcast_to(sig, (n, 3, 3))
    N = np.broadcast_to(N, (n, 3))
    N = N / np.linalg.norm(N, axis=1)[:, None]
    p = np.broadcast_to(np.asarray(pressure, dtype=float), (len(N),))
    eff = sig + (biot * p)[:, None, None] * np.eye(3)
    t = np.einsum("nij,nj->ni", eff, N)
    tn = np.einsum("ni,ni->n", t, N)
    tau = np.linalg.norm(t - tn[:, None] * N, axis=1)
    return ResolvedStress(sigma_n=-tn, tau=tau)


def slip_tendency(r: ResolvedStress) -> np.ndarray:
    """T_s = |τ|/σ′_n; +inf where σ′_n ≤ 0 (no frictional resistance)."""
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(r.sigma_n > 0.0, r.tau / np.where(r.sigma_n > 0.0, r.sigma_n, 1.0), np.inf)


def dilation_tendency(stress: np.ndarray, normal: np.ndarray) -> np.ndarray:
    """T_d = (σ₁ − σ_n)/(σ₁ − σ₃) from tension-positive stress (compressive principal stresses).

    Returns 0 where the stress is isotropic (σ₁ = σ₃).
    """
    sig = np.asarray(stress, dtype=float)
    sig = sig[None] if sig.ndim == 2 else sig
    r = resolve(sig, normal)
    comp = -np.linalg.eigvalsh(sig)  # compression positive, ascending order of σ → descending here
    s1, s3 = comp.max(axis=1), comp.min(axis=1)
    diff = s1 - s3
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(diff > 0.0, (s1 - r.sigma_n) / np.where(diff > 0.0, diff, 1.0), 0.0)


def coulomb_failure_function(
    r: ResolvedStress, friction: float, cohesion: float = 0.0
) -> np.ndarray:
    """CFF = |τ| − (c + μ σ′_n) [Pa]; positive means the Coulomb criterion is exceeded."""
    return r.tau - (cohesion + friction * r.sigma_n)


def critical_pressure_increase(
    r: ResolvedStress, friction: float, cohesion: float = 0.0, biot: float = 1.0
) -> np.ndarray:
    """Δp_c = [σ′_n − (|τ| − c)/μ]/α_f [Pa] at constant total stress (≤ 0: already critical)."""
    if friction <= 0.0:
        raise ValueError("friction must be positive")
    return (r.sigma_n - (r.tau - cohesion) / friction) / biot


def conductive_run(
    coord: np.ndarray, conductive: np.ndarray, rel_tol: float = 1e-6
) -> tuple[float, bool]:
    """Longest run of consecutive conductive levels along ``coord``.

    Nodes are grouped into levels of equal ``coord`` (to ``rel_tol`` of the coordinate range);
    a level is conductive if any of its nodes is. Returns the length of the longest run of
    consecutive conductive levels (from its first to its last level; 0 for a single level or
    none) and whether that run spans every level. Empty input gives (0.0, False).
    """
    c = np.asarray(coord, dtype=float).ravel()
    k = np.asarray(conductive, dtype=bool).ravel()
    if c.size == 0:
        return 0.0, False
    span = float(np.ptp(c))
    tol = rel_tol * span if span > 0.0 else rel_tol
    order = np.argsort(c)
    c, k = c[order], k[order]
    starts = np.concatenate([[0], np.flatnonzero(np.diff(c) > tol) + 1])
    level_c = c[starts]
    level_k = np.logical_or.reduceat(k, starts)
    best, best_all = 0.0, False
    i = 0
    n = len(level_k)
    while i < n:
        if not level_k[i]:
            i += 1
            continue
        j = i
        while j + 1 < n and level_k[j + 1]:
            j += 1
        length = float(level_c[j] - level_c[i])
        best = max(best, length)
        if i == 0 and j == n - 1:
            best_all = True
        i = j + 1
    return best, best_all
