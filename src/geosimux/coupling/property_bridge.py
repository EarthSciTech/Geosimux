"""Cell-wise fluid properties in UFL forms.

Fluid properties come from NumPy models (:mod:`geosimux.fluids`), which UFL cannot
differentiate. As the constitutive bridge does for stresses (TLQC), this bridge
evaluates every property at the current iterate, one value per cell (DG0, the discretisation of
the flow model-1), stores the value and its derivatives with respect to p and T in
DG0 functions, and returns the Taylor-linearised UFL expression

    f̂(p, T) = f_q + (∂f/∂p)_q (p − p_q) + (∂f/∂T)_q (T − T_q),

where (p_q, T_q) is the linearisation point. When :meth:`CellPropertyBridge.update` is called at
the current Newton iterate, f̂ equals the model value there and ∂f̂/∂p, ∂f̂/∂T equal the model
derivatives, so the residual is exact and the Jacobian consistent.

Rules:

* during Newton iterations properties are evaluated with clamped arguments (``clamp=True``) and
  the clamped points are counted; :meth:`check` evaluates the accepted state with range checks;
* the accumulation at t_n must never be computed from these expressions (committed per-cell
  values are stored by the flow model).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from geosimux.fluids.properties import PropertyModel, PropertyRangeError, RangePolicy


@dataclass
class _Entry:
    model: PropertyModel
    value: Any
    dp: Any
    dT: Any


class CellPropertyBridge:
    """Per-cell evaluation of fluid properties of (p, T) with linearised UFL expressions.

    Parameters
    ----------
    msh
        DOLFINx mesh.
    p, T
        UFL expressions of the pressure argument (e.g. the liquid pressure, or the gas pressure
        p_l + p_c(S_l)) and the temperature; ``T`` may be a constant (isothermal problems).
        They must be cell-wise constant (DG0 fields and expressions of them): the bridge
        evaluates them at the cell midpoint.
    """

    def __init__(self, msh: Any, p: Any, T: Any) -> None:
        from dolfinx import fem

        self.msh = msh
        self.V0 = fem.functionspace(msh, ("DG", 0))
        pts = self.V0.element.interpolation_points
        self._p_ufl, self._T_ufl = p, T
        self._p_expr = fem.Expression(p, pts)
        self._T_expr = fem.Expression(T, pts) if _is_ufl(T) else None
        self._T_const: Any = None if _is_ufl(T) else T
        self.p_q = fem.Function(self.V0, name="p_lin")
        self.T_q = fem.Function(self.V0, name="T_lin")
        self._entries: dict[str, _Entry] = {}
        self.n_clamped: dict[str, int] = {}

    def add(self, name: str, model: PropertyModel) -> Any:
        """Register a property and return its linearised UFL expression."""
        from dolfinx import fem

        if name in self._entries:
            raise ValueError(f"property {name!r} is already registered")
        e = _Entry(
            model,
            fem.Function(self.V0, name=f"{name}"),
            fem.Function(self.V0, name=f"d{name}_dp"),
            fem.Function(self.V0, name=f"d{name}_dT"),
        )
        self._entries[name] = e
        expr = e.value + e.dp * (self._p_ufl - self.p_q)
        if self._T_expr is not None:
            expr = expr + e.dT * (self._T_ufl - self.T_q)
        return expr

    def value(self, name: str) -> Any:
        """DG0 function with the property at the linearisation point."""
        return self._entries[name].value

    def _arguments(self) -> tuple[np.ndarray, np.ndarray]:
        self.p_q.interpolate(self._p_expr)
        self.p_q.x.scatter_forward()
        if self._T_expr is not None:
            self.T_q.interpolate(self._T_expr)
        else:
            c = self._T_const
            self.T_q.x.array[:] = float(np.asarray(c.value if hasattr(c, "value") else c))
        self.T_q.x.scatter_forward()
        return self.p_q.x.array.copy(), self.T_q.x.array.copy()

    def update(self, clamp: bool = True, policy: RangePolicy = "raise") -> dict[str, int]:
        """Evaluate every property at the current fields (owned and ghost cells).

        Returns the number of clamped points per property on this rank.
        """
        p, t = self._arguments()
        self.n_clamped = {}
        # evaluate every property first (no communication), agree on a failure across
        # ranks, then scatter. A PropertyRangeError on some ranks only would otherwise leave the
        # other ranks waiting in the scatter (a hang instead of a rejected step).
        from mpi4py import MPI

        results = {}
        err: PropertyRangeError | None = None
        try:
            for name, e in self._entries.items():
                results[name] = e.model.evaluate(p, t, clamp=clamp, policy=policy)
        except PropertyRangeError as exc:
            err = exc
        n_fail = self.msh.comm.allreduce(0 if err is None else 1, op=MPI.SUM)
        if n_fail:
            if err is not None:
                raise err
            raise PropertyRangeError(f"property evaluation failed on {n_fail} other rank(s)")
        for name, e in self._entries.items():
            r = results[name]
            e.value.x.array[:] = r.value
            e.dp.x.array[:] = r.dp
            e.dT.x.array[:] = r.dT
            for f in (e.value, e.dp, e.dT):
                f.x.scatter_forward()
            self.n_clamped[name] = r.n_clamped
        return self.n_clamped

    def check(self, policy: RangePolicy = "raise") -> None:
        """Range-check the current (accepted) state; raises ``PropertyRangeError`` if outside."""
        n_owned = self.V0.dofmap.index_map.size_local
        p, t = self._arguments()
        for e in self._entries.values():
            e.model.evaluate(p[:n_owned], t[:n_owned], policy=policy)


def _is_ufl(obj: Any) -> bool:
    """True for UFL expressions that are not plain numbers or ``fem.Constant``."""
    from dolfinx import fem

    if isinstance(obj, int | float):
        return False
    return not isinstance(obj, fem.Constant)
