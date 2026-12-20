"""Gas density and viscosity at the actual water mass fraction Y of the gas.

With liquid disappearance the gas may be undersaturated (Y < Y_eq(p_g, T)); its density and
viscosity are then those of the mixture at Y, from the same mixing rules as the equilibrium
properties (``fluids.mixture.GasMixture``). Per cell (DG0) the value and the
derivatives with respect to p_g, T and Y are stored, and the Taylor-linearised UFL expression

    f̂ = f_q + (∂f/∂p)_q (p_g − p_q) + (∂f/∂Y)_q (Y − Y_q) + (∂f/∂T)_q (T − T_q)

is used in the forms (as ``property_bridge.CellPropertyBridge`` does for (p, T)), so the
residual is exact at the iterate and the Jacobian consistent. The mixing rule is differentiated
by complex step; the pure-gas property supplies its own derivatives.
"""
from __future__ import annotations

from typing import Any

import numpy as np



def composition_dependent(prop: Any) -> bool:
    """True for an equilibrium mixture property (it carries the mixture and the pure model)."""
    return hasattr(prop, "mixture") and hasattr(prop, "pure") and hasattr(prop, "kind")


class GasAtY:
    """Density ``rho`` and viscosity ``mu`` of the gas at (p_g, T, Y), cell-wise."""

    def __init__(self, V0: Any, p: Any, T: Any, y: Any, density: Any, viscosity: Any) -> None:
        from dolfinx import fem

        self.V0, self._p_ufl, self._T_ufl, self.y = V0, p, T, y
        self._T_is_field = not isinstance(T, int | float) and not isinstance(T, fem.Constant)
        pts = V0.element.interpolation_points
        self._p_expr = fem.Expression(p, pts)
        self._T_expr = fem.Expression(T, pts) if self._T_is_field else None
        self.models = {"rho": density, "mu": viscosity}
        self.p_q = fem.Function(V0, name="pg_lin_y")
        self.T_q = fem.Function(V0, name="T_lin_y")
        self.y_q = fem.Function(V0, name="Y_lin")
        self.f = {k: {d: fem.Function(V0, name=f"{k}_Y_{d}") for d in ("v", "dp", "dy", "dT")}
                  for k in ("rho", "mu")}  # fmt: skip

    def ufl(self, key: str) -> Any:
        f = self.f[key]
        out = f["v"] + f["dp"] * (self._p_ufl - self.p_q) + f["dy"] * (self.y - self.y_q)
        if self._T_is_field:
            out = out + f["dT"] * (self._T_ufl - self.T_q)
        return out

    def update(self) -> None:
        self.p_q.interpolate(self._p_expr)
        if self._T_expr is not None:
            self.T_q.interpolate(self._T_expr)
        else:
            c = self._T_ufl
            self.T_q.x.array[:] = float(np.asarray(c.value if hasattr(c, "value") else c))
        self.y_q.x.array[:] = self.y.x.array
        p0, t0 = self.p_q.x.array.copy(), self.T_q.x.array.copy()
        y0 = self.y_q.x.array.copy()
        y = np.clip(y0, 0.0, 1.0)
        for key, model in self.models.items():
            # same C0 extension as PropertyModel.evaluate(clamp=True): clamp (p, T) into the
            # validity range, zero derivative with respect to a clamped argument
            p, t = model.valid_range.clamp(p0, t0)
            gv = model.pure.evaluate(p, t)
            out: dict[str, np.ndarray] = {}
            for var in ("p", "T", "y"):
                scale = {"p": np.maximum(np.abs(p), 1.0), "T": np.maximum(np.abs(t), 1.0),
                         "y": np.ones_like(y)}[var]  # fmt: skip
                h = 1e-20 * scale
                pc = p + 1j * h if var == "p" else p.astype(complex)
                tc = t + 1j * h if var == "T" else t.astype(complex)
                yc = y + 1j * h if var == "y" else y.astype(complex)
                dg = gv.dp if var == "p" else (gv.dT if var == "T" else 0.0)
                val = model._rule(pc, tc, yc, gv.value + 1j * h * dg)
                out["v"] = np.real(val)
                out["d" + var] = np.imag(val) / h
            out["dp"] = np.where(p == p0, out["dp"], 0.0)
            out["dT"] = np.where(t == t0, out["dT"], 0.0)
            out["dy"] = np.where(y == y0, out["dy"], 0.0)
            for d, arr in out.items():
                fn = self.f[key][d]
                fn.x.array[:] = arr
                fn.x.scatter_forward()

    def arrays(self, key: str, idx: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        f = self.f[key]
        return (f["v"].x.array[idx], f["dp"].x.array[idx], f["dT"].x.array[idx], f["dy"].x.array[idx])
