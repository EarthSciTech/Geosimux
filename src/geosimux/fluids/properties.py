"""Fluid-property models with derivatives and validity ranges.

Every model maps arrays of absolute pressure p [Pa] and temperature T [K] (and, where needed,
further state arguments) to a :class:`PropertyValue` holding the value and its partial
derivatives ∂/∂p and ∂/∂T, which the property bridge needs for a consistent Jacobian.

Validity is explicit: each model carries a :class:`ValidityRange`. Range checks are applied to
**accepted** states only; during Newton iterations the arguments may be clamped
(:meth:`PropertyModel.evaluate` with ``clamp=True``), and the number of clamped points is
reported, so that a transient excursion does not trigger a local-failure cut.

Derivatives are analytic where the model provides them; otherwise :func:`complex_step` gives
them to round-off for models written with complex-safe NumPy operations.
"""

from __future__ import annotations

import warnings
from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray

from geosimux.core.errors import GeosimuxError
from geosimux.fluids.constants import GAS_CONSTANT

FloatArray = NDArray[np.float64]
RangePolicy = Literal["raise", "warn", "ignore"]


class PropertyRangeError(GeosimuxError, ValueError):
    """A property was evaluated outside the validity range of its model."""


@dataclass(frozen=True)
class ValidityRange:
    """Rectangular validity range in (p, T) [Pa, K]; ``None`` means unbounded."""

    p_min: float | None = None
    p_max: float | None = None
    t_min: float | None = None
    t_max: float | None = None

    def inside(self, p: FloatArray, t: FloatArray) -> NDArray[np.bool_]:
        ok = np.ones(np.broadcast(p, t).shape, dtype=bool)
        if self.p_min is not None:
            ok &= p >= self.p_min
        if self.p_max is not None:
            ok &= p <= self.p_max
        if self.t_min is not None:
            ok &= t >= self.t_min
        if self.t_max is not None:
            ok &= t <= self.t_max
        return ok

    def clamp(self, p: FloatArray, t: FloatArray) -> tuple[FloatArray, FloatArray]:
        lo_p = -np.inf if self.p_min is None else self.p_min
        hi_p = np.inf if self.p_max is None else self.p_max
        lo_t = -np.inf if self.t_min is None else self.t_min
        hi_t = np.inf if self.t_max is None else self.t_max
        return np.clip(p, lo_p, hi_p), np.clip(t, lo_t, hi_t)


@dataclass(frozen=True)
class PropertyValue:
    """Value and partial derivatives of a property (arrays of a common shape)."""

    value: FloatArray
    dp: FloatArray
    dT: FloatArray
    n_clamped: int = 0
    """Number of points whose arguments were clamped into the validity range."""


def _as_arrays(p: ArrayLike, t: ArrayLike) -> tuple[FloatArray, FloatArray]:
    pa, ta = np.broadcast_arrays(np.asarray(p, dtype=float), np.asarray(t, dtype=float))
    return np.array(pa, dtype=float), np.array(ta, dtype=float)


def complex_step(
    f: Callable[[NDArray[np.complex128], NDArray[np.complex128]], NDArray[np.complex128]],
    p: FloatArray,
    t: FloatArray,
) -> PropertyValue:
    """Value and derivatives of ``f(p, T)`` by the complex-step method.

    ``f`` must use complex-safe operations only (no ``abs``, comparisons or ``np.real``
    inside). The step is relative to the argument scale, so derivatives are exact to round-off.
    """
    hp = 1e-20 * np.maximum(np.abs(p), 1.0)
    ht = 1e-20 * np.maximum(np.abs(t), 1.0)
    fp = f(p + 1j * hp, t.astype(complex))
    ft = f(p.astype(complex), t + 1j * ht)
    return PropertyValue(np.real(fp), np.imag(fp) / hp, np.imag(ft) / ht)


class PropertyModel(ABC):
    """A scalar fluid property of (p, T) with derivatives and a validity range."""

    name: str = "property"
    units: str = ""
    valid_range: ValidityRange = ValidityRange()

    @abstractmethod
    def _evaluate(self, p: FloatArray, t: FloatArray) -> PropertyValue:
        """Evaluate at arguments already inside the validity range."""

    def evaluate(
        self,
        p: ArrayLike,
        t: ArrayLike,
        *,
        clamp: bool = False,
        policy: RangePolicy = "raise",
    ) -> PropertyValue:
        """Evaluate the property.

        Parameters
        ----------
        clamp
            Clamp arguments into the validity range and count them (Newton iterates). With
            ``clamp=False`` the range is checked according to ``policy`` (accepted states).
        policy
            What to do with out-of-range arguments when not clamping.
        """
        pa, ta = _as_arrays(p, t)
        inside = self.valid_range.inside(pa, ta)
        n_out = int(inside.size - np.count_nonzero(inside))
        if clamp:
            pc, tc = self.valid_range.clamp(pa, ta)
            res = self._evaluate(pc, tc)
            # derivative with respect to a clamped argument is zero (C0 extension)
            dp = np.where((pa == pc), res.dp, 0.0)
            dT = np.where((ta == tc), res.dT, 0.0)
            return PropertyValue(res.value, dp, dT, n_clamped=n_out)
        if n_out and policy != "ignore":
            idx = np.flatnonzero(~inside.reshape(-1))[0]
            msg = (
                f"{self.name}: {n_out} point(s) outside the validity range {self.valid_range} "
                f"(first: p = {pa.reshape(-1)[idx]:.6g} Pa, T = {ta.reshape(-1)[idx]:.6g} K)"
            )
            if policy == "raise":
                raise PropertyRangeError(msg)
            warnings.warn(msg, stacklevel=2)
        return self._evaluate(pa, ta)


class Constant(PropertyModel):
    """A constant property (verification cases: incompressible phases, constant viscosity)."""

    def __init__(self, value: float, name: str = "constant", units: str = "") -> None:
        self.value = float(value)
        self.name, self.units = name, units

    def _evaluate(self, p: FloatArray, t: FloatArray) -> PropertyValue:
        z = np.zeros_like(p)
        return PropertyValue(np.full_like(p, self.value), z, z.copy())


class LinearisedDensity(PropertyModel):
    """ρ = ρ₀ [1 + (p − p₀)/K − β (T − T₀)] (spec 01 B.5; the existing single-phase fluid)."""

    name, units = "linearised density", "kg/m3"

    def __init__(
        self, rho0: float, bulk_modulus: float, expansion: float, p0: float, t0: float
    ) -> None:
        if not (rho0 > 0.0 and bulk_modulus > 0.0):
            raise ValueError("rho0 and bulk_modulus must be positive")
        self.rho0, self.K, self.beta, self.p0, self.t0 = rho0, bulk_modulus, expansion, p0, t0

    def _evaluate(self, p: FloatArray, t: FloatArray) -> PropertyValue:
        v = self.rho0 * (1.0 + (p - self.p0) / self.K - self.beta * (t - self.t0))
        return PropertyValue(
            v, np.full_like(p, self.rho0 / self.K), np.full_like(p, -self.rho0 * self.beta)
        )


class IdealGasDensity(PropertyModel):
    """ρ = p M / (R T) for a pure ideal gas of molar mass M [kg/mol]."""

    name, units = "ideal-gas density", "kg/m3"
    valid_range = ValidityRange(p_min=0.0, t_min=1.0)

    def __init__(self, molar_mass: float) -> None:
        if not molar_mass > 0.0:
            raise ValueError("molar mass must be positive")
        self.M = molar_mass

    def _evaluate(self, p: FloatArray, t: FloatArray) -> PropertyValue:
        c = self.M / GAS_CONSTANT
        return PropertyValue(c * p / t, c / t, -c * p / t**2)


class ArrheniusViscosity(PropertyModel):
    """μ = μ₀ exp[b (1/T − 1/T₀)] (the existing single-phase viscosity; b = 0: constant)."""

    name, units = "Arrhenius viscosity", "Pa s"
    valid_range = ValidityRange(t_min=1.0)

    def __init__(self, mu0: float, t0: float, b: float = 0.0) -> None:
        if not mu0 > 0.0:
            raise ValueError("mu0 must be positive")
        self.mu0, self.t0, self.b = mu0, t0, b

    def _evaluate(self, p: FloatArray, t: FloatArray) -> PropertyValue:
        v = self.mu0 * np.exp(self.b * (1.0 / t - 1.0 / self.t0))
        return PropertyValue(v, np.zeros_like(p), -self.b / t**2 * v)


class FunctionProperty(PropertyModel):
    """A property given by a complex-safe function f(p, T); derivatives by complex step."""

    def __init__(
        self,
        f: Callable[[NDArray[np.complex128], NDArray[np.complex128]], NDArray[np.complex128]],
        name: str,
        units: str = "",
        valid_range: ValidityRange | None = None,
    ) -> None:
        self.f, self.name, self.units = f, name, units
        if valid_range is not None:
            self.valid_range = valid_range

    def _evaluate(self, p: FloatArray, t: FloatArray) -> PropertyValue:
        return complex_step(self.f, p, t)


def central_difference(
    model: PropertyModel, p: FloatArray, t: FloatArray, rel: float = 1e-6
) -> tuple[FloatArray, FloatArray]:
    """Central-difference derivatives (for checking analytic or complex-step ones, MP-A6)."""
    hp = rel * np.maximum(np.abs(p), 1.0)
    ht = rel * np.maximum(np.abs(t), 1.0)
    fpp = model.evaluate(p + hp, t, policy="ignore").value
    fpm = model.evaluate(p - hp, t, policy="ignore").value
    ftp = model.evaluate(p, t + ht, policy="ignore").value
    ftm = model.evaluate(p, t - ht, policy="ignore").value
    return (fpp - fpm) / (2.0 * hp), (ftp - ftm) / (2.0 * ht)


__all__ = [
    "ArrheniusViscosity",
    "Constant",
    "FunctionProperty",
    "IdealGasDensity",
    "LinearisedDensity",
    "PropertyModel",
    "PropertyRangeError",
    "PropertyValue",
    "RangePolicy",
    "ValidityRange",
    "central_difference",
    "complex_step",
]
