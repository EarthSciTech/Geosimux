"""Liquid-water density models for the single-phase THM residual.

The fluid mass balance uses the exact increment of ln ρ_w between two states, so a
model only has to provide ``log_density(p, T)``. It is written with + and * only, so the same
code evaluates NumPy arrays and UFL expressions.

Two models:

* :class:`LinearWaterDensity`: ln ρ = ln ρ₀ + (p − p₀)/K_f − β_f (T − T₀). With it, the
  log-density residual equals the constant-coefficient residual term by term
  (the regression check).
* :class:`PolynomialWaterDensity`: ln ρ = Σ a_ij τ^i π^j with τ = (T − T_c)/T_s and
  π = (p − p_c)/p_s, fitted to IAPWS-95 by ``tools/make_water_eos.py``. The
  coefficient file records the reference, the fit range and the fit errors.

Viscosity: :class:`VogelWaterViscosity`, ln μ = a + b/(T − c) +
b₂/(T − c)² + (d + e τ + f τ²) π, fitted to IAPWS 2008 by ``tools/fit_water_viscosity.py``
(max error 0.81 % over 275–423 K, 1–40 MPa).

Units: SI (Pa, K, kg/m³, Pa s). Pressures are absolute.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

__all__ = [
    "LinearWaterDensity",
    "PolynomialWaterDensity",
    "VogelWaterViscosity",
    "WaterDensityModel",
]


class WaterDensityModel:
    """Interface: ln ρ_w(p, T) and its partial derivatives (NumPy)."""

    def log_density(self, p: Any, t: Any) -> Any:  # pragma: no cover - interface
        raise NotImplementedError

    def density(self, p: Any, t: Any) -> Any:
        return np.exp(self.log_density(p, t))

    def expansion(self, p: Any, t: Any, dt: float = 1e-3) -> Any:
        """β_f = −∂ln ρ/∂T [1/K] (central difference unless overridden)."""
        return -(self.log_density(p, t + dt) - self.log_density(p, t - dt)) / (2.0 * dt)

    def compressibility(self, p: Any, t: Any, dp: float = 1e3) -> Any:
        """c_f = 1/K_f = ∂ln ρ/∂p [1/Pa] (central difference unless overridden)."""
        return (self.log_density(p + dp, t) - self.log_density(p - dp, t)) / (2.0 * dp)


@dataclass(frozen=True)
class LinearWaterDensity(WaterDensityModel):
    """ln ρ = ln ρ₀ + (p − p₀)/K_f − β_f (T − T₀): constant K_f and β_f."""

    rho0: float = 1000.0
    bulk_modulus: float = 2.2e9
    beta: float = 0.0
    p0: float = 0.0
    t0: float = 293.15

    def log_density(self, p: Any, t: Any) -> Any:
        return (
            math.log(self.rho0)
            + (p - self.p0) * (1.0 / self.bulk_modulus)
            - self.beta * (t - self.t0)
        )

    def expansion(self, p: Any, t: Any, dt: float = 1e-3) -> Any:
        return self.beta + 0.0 * t

    def compressibility(self, p: Any, t: Any, dp: float = 1e3) -> Any:
        return 1.0 / self.bulk_modulus + 0.0 * p


@dataclass(frozen=True)
class PolynomialWaterDensity(WaterDensityModel):
    """ln ρ = Σ_ij a_ij τ^i π^j, τ = (T − t_c)/t_s, π = (p − p_c)/p_s.

    ``coeffs[i][j]`` multiplies τ^i π^j. ``t_range`` and ``p_range`` are the fit ranges; the
    model is not used outside them (:meth:`check_range`).
    """

    coeffs: tuple[tuple[float, ...], ...]
    t_c: float
    t_s: float
    p_c: float
    p_s: float
    t_range: tuple[float, float]
    p_range: tuple[float, float]
    meta: dict[str, Any] = field(default_factory=dict, compare=False)

    @classmethod
    def from_json(cls, path: str | Path) -> PolynomialWaterDensity:
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(
            coeffs=tuple(tuple(float(v) for v in row) for row in d["coeffs"]),
            t_c=float(d["t_c"]),
            t_s=float(d["t_s"]),
            p_c=float(d["p_c"]),
            p_s=float(d["p_s"]),
            t_range=(float(d["t_range"][0]), float(d["t_range"][1])),
            p_range=(float(d["p_range"][0]), float(d["p_range"][1])),
            meta={k: v for k, v in d.items() if k not in {"coeffs"}},
        )

    def log_density(self, p: Any, t: Any) -> Any:
        tau = (t - self.t_c) * (1.0 / self.t_s)
        pi = (p - self.p_c) * (1.0 / self.p_s)
        out: Any = 0.0
        # Horner in τ, then in π
        for row in reversed(self.coeffs):
            inner: Any = 0.0
            for a in reversed(row):
                inner = inner * pi + a
            out = out * tau + inner
        return out

    def _d_tau(self, p: Any, t: Any) -> Any:
        tau = (t - self.t_c) / self.t_s
        pi = (p - self.p_c) / self.p_s
        out: Any = 0.0
        for i, row in enumerate(self.coeffs):
            if i == 0:
                continue
            for j, a in enumerate(row):
                out = out + i * a * tau ** (i - 1) * pi**j
        return out

    def _d_pi(self, p: Any, t: Any) -> Any:
        tau = (t - self.t_c) / self.t_s
        pi = (p - self.p_c) / self.p_s
        out: Any = 0.0
        for i, row in enumerate(self.coeffs):
            for j, a in enumerate(row):
                if j == 0:
                    continue
                out = out + j * a * tau**i * pi ** (j - 1)
        return out

    def expansion(self, p: Any, t: Any, dt: float = 1e-3) -> Any:
        return -self._d_tau(p, t) / self.t_s

    def compressibility(self, p: Any, t: Any, dp: float = 1e3) -> Any:
        return self._d_pi(p, t) / self.p_s

    def check_range(self, p: Any, t: Any) -> bool:
        """True if every (p, T) lies inside the fit ranges."""
        pa, ta = np.asarray(p, dtype=float), np.asarray(t, dtype=float)
        return bool(
            np.all((pa >= self.p_range[0]) & (pa <= self.p_range[1]))
            and np.all((ta >= self.t_range[0]) & (ta <= self.t_range[1]))
        )


@dataclass(frozen=True)
class VogelWaterViscosity:
    """μ_w(p, T) = exp[a + b x + b₂ x² + (d + e τ + f τ²) π], x = 1/(T − c),
    τ = (T − 273.15)/150, π = (p − 1 MPa)/39 MPa (form V4pt).

    ``viscosity`` evaluates NumPy arrays or UFL expressions (``ufl.exp`` for the latter).
    """

    a: float
    b: float
    b2: float
    c: float
    d: float
    e: float
    f: float
    t_range: tuple[float, float] = (275.15, 423.15)
    p_range: tuple[float, float] = (1e6, 40e6)

    @classmethod
    def from_json(cls, path: str | Path) -> VogelWaterViscosity:
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        if d.get("adopted") != "V4pt":
            raise ValueError(f"{path}: adopted form {d.get('adopted')!r}, expected V4pt")
        fm = d["forms"]["V4pt"]
        a, b, b2, dd, e, f = (float(v) for v in fm["coefficients"])
        return cls(a, b, b2, float(fm["c_K"]), dd, e, f)

    def log_viscosity(self, p: Any, t: Any) -> Any:
        x = 1.0 / (t - self.c)
        tau = (t - 273.15) * (1.0 / 150.0)
        pi = (p - 1e6) * (1.0 / 39e6)
        return (
            self.a
            + self.b * x
            + self.b2 * x * x
            + (self.d + self.e * tau + self.f * tau * tau) * pi
        )

    def viscosity(self, p: Any, t: Any) -> Any:
        z = self.log_viscosity(p, t)
        if hasattr(z, "ufl_shape"):
            import ufl

            return ufl.exp(z)
        return np.exp(z)
