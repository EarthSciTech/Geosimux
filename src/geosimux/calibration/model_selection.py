"""Information criteria for nested-model comparison (spec 01 §D.1, prediction P5′).

The nested family L1 ⊂ L2 ⊂ L3 makes likelihood-based comparison legitimate. Residuals are
assumed independent and Gaussian with unknown variance (profiled out), so
ln L = −(n/2)[ln(2π RSS/n) + 1]. Independence is optimistic for creep curves (residuals are
autocorrelated in time); adds a block-bootstrap check.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass


@dataclass(frozen=True)
class FitSummary:
    """Calibration outcome of one model on one dataset."""

    name: str
    rss: float
    n_observations: int
    n_parameters: int

    def __post_init__(self) -> None:
        if self.rss <= 0.0 or self.n_observations <= self.n_parameters + 1:
            raise ValueError("need rss > 0 and n_observations > n_parameters + 1")

    @property
    def log_likelihood(self) -> float:
        n = self.n_observations
        return -0.5 * n * (math.log(2.0 * math.pi * self.rss / n) + 1.0)

    @property
    def aic(self) -> float:
        return 2.0 * self.n_parameters - 2.0 * self.log_likelihood

    @property
    def aicc(self) -> float:
        k, n = self.n_parameters, self.n_observations
        return self.aic + 2.0 * k * (k + 1) / (n - k - 1)

    @property
    def bic(self) -> float:
        return self.n_parameters * math.log(self.n_observations) - 2.0 * self.log_likelihood


def rank_models(
    fits: Mapping[str, FitSummary], criterion: str = "aicc"
) -> list[tuple[str, float, float]]:
    """Models sorted by criterion: ``(name, value, Δ to best)``."""
    values = {name: getattr(f, criterion) for name, f in fits.items()}
    best = min(values.values())
    return sorted(((n, v, v - best) for n, v in values.items()), key=lambda x: x[1])
