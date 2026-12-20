"""Application B: 3D fault checks.

- **B2-1:** steady flow in a horizontal fault plane with leakage to the matrix on both sides,
  two-dimensional in the fault plane: u = u₀ cosh(α(L − x)) cosh(β(L − y)), α² + β² = λ²,
  λ² = 2k_m/(L_m a k_t); criterion: observed order ≥ 1.8 on n = 16, 32, 64.
- **B2-2:** the MP-H4 Taylor test of the full residual (two-phase, thermal, compositional,
  mechanical fault with stick and slip) on a 3D box; criterion as MP-H4.

The 3D extrusion checks MP-G7 and MP-H7 are the third acceptance.
"""

from __future__ import annotations

import itertools
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np

from geosimux.multiphase.saturation import BrooksCorey
from geosimux.verification.fault_benchmarks import (
    _G3,
    _dissolution,
    _facet_tags,
    _fluids,
    _rect,
)

PHI = np.radians(30.0)


def _lam() -> float:
    c = _G3
    return float(np.sqrt(2.0 * c["km"] / (c["Lm"] * c["a"] * c["kt"])))


def b21_exact(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Exact fault pressure of B2-1 [Pa]; p = p₀ at the corner (0, 0)."""
    c = _G3
    lam, L = _lam(), c["L"]
    al, be = lam * np.cos(PHI), lam * np.sin(PHI)
    u0 = (c["p0"] - c["pm"]) / (np.cosh(al * L) * np.cosh(be * L))
    return c["pm"] + u0 * np.cosh(al * (L - x)) * np.cosh(be * (L - y))


def _edge(axis: int, centre: float) -> Callable[[np.ndarray], np.ndarray]:
    """The fault edge segment on the face x[axis] = 0 centred at ``centre`` along the other
    in-plane axis."""
    other = 1 - axis

    def f(x: np.ndarray) -> np.ndarray:
        return np.asarray(np.isclose(x[axis], 0.0) & np.isclose(x[other], centre))

    return f


def b21_model(n: int) -> Any:
    from geosimux.coupling.flow_models.compositional_fv import FVRegion, StateBoundary, TwoPhaseFV
    from geosimux.coupling.flow_models.fault_flow import Fault, FaultStateBoundary

    c = _G3
    L, Lm = c["L"], c["Lm"]
    msh = _rect([0.0, 0.0, -Lm], [L, L, Lm], [n, n, 2])
    ft = _facet_tags(msh, {1: lambda x: np.isclose(np.abs(x[2]), Lm)})
    law = BrooksCorey(1e4, 2.0, 0.1, 0.0)
    liq, gas = _fluids(True)
    fault = Fault("plane", lambda x: np.isclose(x[2], 0.0), c["a"], law, permeability_t=c["kt"])
    h = L / n
    centres = (np.arange(n) + 0.5) * h
    bnd: list[Any] = [StateBoundary(1, c["pm"], 0.0, phases=("l",))]
    for yc in centres:  # edge x = 0, one exact state per edge segment
        bnd.append(
            FaultStateBoundary(
                "plane",
                _edge(0, float(yc)),
                float(b21_exact(np.array(0.0), np.array(yc))),
                0.0,
                phases=("l",),
            )
        )
    for xc in centres:  # edge y = 0
        bnd.append(
            FaultStateBoundary(
                "plane",
                _edge(1, float(xc)),
                float(b21_exact(np.array(xc), np.array(0.0))),
                0.0,
                phases=("l",),
            )
        )
    fv = TwoPhaseFV(
        msh, [FVRegion((1e-30, 1e-30, c["km"]), 0.2, law)], liq, gas, facet_tags=ft,
        boundaries=bnd, dissolution=_dissolution(1e-3), faults=[fault],
    )  # fmt: skip
    fv.set_initial(c["pm"], 0.0, 0.0)
    r = fv.step(1e9)
    if not r.converged:
        raise RuntimeError(f"B2-1: {r.reason}")
    return fv


def b2_1(ns: Sequence[int] = (16, 32, 64)) -> dict[str, Any]:
    """B2-1."""
    c = _G3
    errs = []
    for n in ns:
        fvv = b21_model(n).fault_values()
        xy = fvv["x"]
        e = np.max(np.abs(fvv["p_l"] - b21_exact(xy[:, 0], xy[:, 1]))) / (c["p0"] - c["pm"])
        errs.append(float(e))
    orders = [float(np.log2(a / b)) for a, b in itertools.pairwise(errs)]
    return {
        "n": list(ns),
        "linf_rel": errs,
        "orders": orders,
        "lambda_L": _lam() * c["L"],
        "criterion": "B2-1: order ≥ 1.8 (both pairs)",
        "passed": bool(min(orders) >= 1.8),
    }


def box_model_3d(n: int = 2, depth: float = 0.5) -> Any:
    """MP-H4's box extruded to [0, 2] × [0, 1] × [0, depth]: two-phase, thermal,
    compositional, horizontal mechanical fault at y = 0.5; u_z = 0 on the faces z = 0 and
    z = depth (plane-strain-like supports), so that the 3D residual has all its blocks."""
    from geosimux.coupling.flow_models.compositional_fv import (
        DisplacementBC,
        FVRegion,
        Poromechanics,
        PoroRegion,
        StateBoundary,
        TractionBC,
        TwoPhaseFV,
    )
    from geosimux.coupling.flow_models.fault_flow import Fault, FaultStateBoundary, FaultThermal
    from geosimux.coupling.flow_models.fault_mechanics import FaultMechanics
    from geosimux.fractures.interface import InterfaceLaw
    from geosimux.verification.fault_benchmarks import _thermal_mode
    from geosimux.verification.fault_mech_benchmarks import _horizontal_fault_spec

    msh = _rect([0.0, 0.0, 0.0], [2.0, 1.0, depth], [2 * n, n, max(1, n // 2)], ghost_vertex=True)
    ft = _facet_tags(msh, {
        1: lambda x: np.isclose(x[1], 0.0),
        2: lambda x: np.isclose(x[0], 0.0),
        3: lambda x: np.isclose(x[1], 1.0),
        4: lambda x: np.isclose(x[0], 2.0),
        5: lambda x: np.isclose(x[2], 0.0) | np.isclose(x[2], depth),
    })  # fmt: skip
    law = BrooksCorey(5e3, 2.0, 0.1, 0.05)
    liq, gas = _fluids(False)
    ilaw = InterfaceLaw(kn=5e10, kt=5e10, friction=0.6, tan_dilation=0.05, biot=0.8)
    fm = FaultMechanics(_horizontal_fault_spec(0.5), ilaw, a_res=1e-5, hydraulic_ratio=0.8)
    fault = Fault(
        "fault", lambda x: np.isclose(x[1], 0.5), 2e-4, BrooksCorey(2e3, 2.0, 0.05, 0.0),
        hydraulics="cubic", thermal=FaultThermal(2600.0, 850.0, 2.5), mechanics=fm,
    )  # fmt: skip

    def sigma0(x3: np.ndarray) -> np.ndarray:
        s = np.zeros((x3.shape[0], 3, 3))
        s[:, 0, 0] = s[:, 1, 1] = s[:, 2, 2] = -10e6
        s[:, 0, 1] = s[:, 1, 0] = 4e6 * (1.0 + x3[:, 0])
        return s

    poro = Poromechanics(
        [PoroRegion(2e9, 1e9, 0.8, 1e10, thermal_expansion=1e-5)],
        [DisplacementBC(1, 0), DisplacementBC(1, 1), DisplacementBC(1, 2), DisplacementBC(2, 0),
         DisplacementBC(5, 2)],
        [TractionBC(3, (0.0, -2e5, 0.0))],
        initial_effective_stress=sigma0,
    )  # fmt: skip
    bnd: list[Any] = [
        StateBoundary(4, 1.0e7, 0.0, phases=("l",), temperature=330.0),
        FaultStateBoundary("fault", lambda x: np.isclose(x[0], 0.0), 1.04e7, 0.4,
                           temperature=350.0),
    ]  # fmt: skip
    return TwoPhaseFV(
        msh, [FVRegion((2e-13, 1e-13, 2e-13), 0.2, law)], liq, gas, facet_tags=ft,
        gravity=(0.0, -9.81, 0.0), boundaries=bnd, dissolution=_dissolution(diffusivity=1e-9),
        thermal=_thermal_mode(), mechanics=poro, faults=[fault],
    )  # fmt: skip


def b2_2() -> dict[str, Any]:
    """B2-2: MP-H4 on the 3D box."""
    from geosimux.verification.fault_mech_benchmarks import mp_h4

    out = mp_h4(box_model_3d())
    out["criterion"] = "B2-2: order ≥ 1.9 every informative block; stick and slip occur"
    out["passed"] = bool(out["passed"] and out["n_stick"] > 0 and out["n_slip"] > 0)
    return out


__all__ = ["b2_1", "b2_2", "b21_exact", "b21_model", "box_model_3d"]
