"""Property bridge (MP-A8): exact values at the linearisation point, second-order
Taylor remainder, and quadratic Newton convergence on a closed-cell gas compression."""

from __future__ import annotations

import numpy as np
import pytest

pytestmark = pytest.mark.fenicsx

dolfinx = pytest.importorskip("dolfinx")


def _real_gas(p, t):  # type: ignore[no-untyped-def]
    # a smooth non-ideal density (Z = 1 + 1e-8 p (300/T)²), complex-safe
    return p * 0.044 / (8.314462618 * t) / (1.0 + 1e-8 * p * (300.0 / t) ** 2)


def _models():  # type: ignore[no-untyped-def]
    from geosimux.fluids.properties import FunctionProperty, ValidityRange
    from geosimux.fluids.tables import TabulatedProperty, table_from_function

    f = FunctionProperty(_real_gas, "real-gas-like", valid_range=ValidityRange(1e5, 6e7, 250, 450))
    tab = table_from_function(
        _real_gas, np.geomspace(1e5, 6e7, 41), np.linspace(250, 450, 41), "density", "kg/m3"
    )
    return {"function": f, "table": TabulatedProperty(tab)}


def _setup():  # type: ignore[no-untyped-def]
    from dolfinx import fem, mesh
    from mpi4py import MPI

    msh = mesh.create_unit_cube(MPI.COMM_WORLD, 2, 2, 2, mesh.CellType.hexahedron)
    V = fem.functionspace(msh, ("DG", 0))
    p, T = fem.Function(V), fem.Function(V)
    rng = np.random.default_rng(3)
    p.x.array[:] = rng.uniform(2e6, 3e7, p.x.array.size)
    T.x.array[:] = rng.uniform(290, 400, T.x.array.size)
    return msh, V, p, T


def _eval_cells(expr, msh, V):  # type: ignore[no-untyped-def]
    from dolfinx import fem

    out = fem.Function(V)
    out.interpolate(fem.Expression(expr, V.element.interpolation_points))
    return out.x.array.copy()


@pytest.mark.parametrize("which", ["function", "table"])
def test_exact_at_linearisation_point_and_taylor(which: str) -> None:
    from geosimux.coupling.property_bridge import CellPropertyBridge

    model = _models()[which]
    msh, V, p, T = _setup()
    br = CellPropertyBridge(msh, p, T)
    rho = br.add("rho", model)
    br.update()
    ref = model.evaluate(p.x.array, T.x.array)
    np.testing.assert_allclose(_eval_cells(rho, msh, V), ref.value, rtol=1e-14)
    # perturb the fields without updating: the linearisation error is second order
    p0, T0 = p.x.array.copy(), T.x.array.copy()
    errs = []
    for eps in (1e-2, 5e-3, 2.5e-3):
        p.x.array[:] = p0 * (1 + eps)
        T.x.array[:] = T0 * (1 + eps)
        lin = _eval_cells(rho, msh, V)
        exact = model.evaluate(p.x.array, T.x.array).value
        errs.append(np.max(np.abs(lin - exact) / exact))
    orders = np.log2(np.array(errs[:-1]) / np.array(errs[1:]))
    assert np.all(orders > 1.9), orders


@pytest.mark.parametrize("which", ["function", "table"])
def test_newton_quadratic_closed_cell_compression(which: str) -> None:
    """MP-A8: Newton on φ ρ(p, T) = m per cell converges quadratically to the exact p."""
    import ufl
    from dolfinx import fem
    from scipy.optimize import brentq

    from geosimux.coupling.property_bridge import CellPropertyBridge

    model = _models()[which]
    msh, V, p, T = _setup()
    phi = 0.2
    target_p = p.x.array.copy()
    m = fem.Function(V)
    m.x.array[:] = phi * model.evaluate(target_p, T.x.array).value
    p.x.array[:] = 1e7  # start far from the solution
    br = CellPropertyBridge(msh, p, T)
    rho = br.add("rho", model)
    q, dp_ = ufl.TestFunction(V), ufl.TrialFunction(V)
    F = (phi * rho - m) * q * ufl.dx
    J = ufl.derivative(F, p, dp_)
    Fc, Jc = fem.form(F), fem.form(J)
    errs = []
    for _ in range(30):
        br.update()
        b = fem.assemble_vector(Fc)
        A = fem.assemble_matrix(Jc).to_scipy()  # diagonal (one dof per cell, no coupling)
        dx = -b.array / A.diagonal()
        p.x.array[:] += dx
        errs.append(np.max(np.abs(p.x.array - target_p) / target_p))
        if errs[-1] < 1e-13:
            break
    # independent reference: root of the model itself (equals target_p by construction)
    t0 = T.x.array[0]
    root = brentq(
        lambda x: phi * model.evaluate([x], [t0]).value[0] - m.x.array[0], 1e5, 6e7, xtol=1e-6
    )
    assert abs(root - target_p[0]) / target_p[0] < 1e-9
    assert errs[-1] < 1e-12
    e = np.array(errs)
    ratios = e[1:] / e[:-1] ** 2
    use = (e[:-1] > 1e-10) & (e[:-1] < 1e-1)
    assert use.sum() >= 2, errs
    assert np.all(ratios[use] < 10.0), (errs, ratios)
