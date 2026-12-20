"""Arrays with first derivatives with respect to named local variables (forward mode).

Used by the NumPy finite-volume models to assemble residuals and consistent
Jacobians: a :class:`Dual` holds a value array and a dict ``var → derivative array`` of the same
shape. On faces the keys are ``(side, var)`` with side 0/1 for the two cells of the face.
"""

from __future__ import annotations

from collections.abc import Hashable
from typing import Any

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]


class Dual:
    __slots__ = ("d", "v")
    __array_ufunc__ = None
    """NumPy arrays on the left of an operator defer to the reflected Dual operators."""

    def __init__(self, v: Any, d: dict[Hashable, Any] | None = None) -> None:
        self.v = np.asarray(v, dtype=float)
        self.d: dict[Hashable, FloatArray] = {} if d is None else d

    # -- arithmetic ----------------------------------------------------------------------------
    @staticmethod
    def lift(x: Any) -> Dual:
        return x if isinstance(x, Dual) else Dual(x)

    def __add__(self, o: Any) -> Dual:
        o = Dual.lift(o)
        d = dict(self.d)
        for k, v in o.d.items():
            d[k] = d[k] + v if k in d else v
        return Dual(self.v + o.v, d)

    __radd__ = __add__

    def __neg__(self) -> Dual:
        return Dual(-self.v, {k: -v for k, v in self.d.items()})

    def __sub__(self, o: Any) -> Dual:
        return self + (-Dual.lift(o))

    def __rsub__(self, o: Any) -> Dual:
        return Dual.lift(o) + (-self)

    def __mul__(self, o: Any) -> Dual:
        o = Dual.lift(o)
        d = {k: v * o.v for k, v in self.d.items()}
        for k, v in o.d.items():
            d[k] = d[k] + self.v * v if k in d else self.v * v
        return Dual(self.v * o.v, d)

    __rmul__ = __mul__

    def __truediv__(self, o: Any) -> Dual:
        o = Dual.lift(o)
        inv = 1.0 / o.v
        d = {k: v * inv for k, v in self.d.items()}
        for k, v in o.d.items():
            t = -self.v * v * inv**2
            d[k] = d[k] + t if k in d else t
        return Dual(self.v * inv, d)

    def __rtruediv__(self, o: Any) -> Dual:
        return Dual.lift(o) / self

    # -- selection on faces ----------------------------------------------------------------------
    def take(self, idx: Any, side: int | None = None) -> Dual:
        """Values at ``idx``; with ``side`` the derivative keys become (side, var)."""
        d = {(k if side is None else (side, k)): v[idx] for k, v in self.d.items()}
        return Dual(self.v[idx], d)

    @staticmethod
    def where(cond: Any, a: Dual, b: Dual) -> Dual:
        # insertion-ordered union (a set would make the assembly order, and so the round-off,
        # depend on the hash seed)
        keys = list(dict.fromkeys([*a.d, *b.d]))
        z = np.zeros_like(a.v)
        d = {k: np.where(cond, a.d.get(k, z), b.d.get(k, z)) for k in keys}
        return Dual(np.where(cond, a.v, b.v), d)
