"""the preallocated Jacobian pattern gives the same matrix as dynamic insertion.

``TwoPhaseFV._preallocated_matrix`` allocates the full flux stencil once. The matrix it gives
must equal the matrix assembled into the finite-element pattern with new entries allowed (the
code), for MPFA without dissolution, with dissolution and faults, and with fault
mechanics in 3D.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import pytest

pytest.importorskip("dolfinx")


def _dynamic(fv: Any, *args: Any) -> Any:
    import dolfinx.fem.petsc as fp
    from petsc4py import PETSc

    a = fp.create_matrix(fv.J_forms)
    a.setOption(PETSc.Mat.Option.NEW_NONZERO_ALLOCATION_ERR, False)
    return a


def _compare(fv: Any) -> tuple[float, float]:
    from geosimux.coupling.flow_models import compositional_fv as C

    a1 = fv.assemble_jacobian().copy()
    original = C.TwoPhaseFV._preallocated_matrix
    try:
        C.TwoPhaseFV._preallocated_matrix = _dynamic  # type: ignore[method-assign]
        fv._A = None
        a2 = fv.assemble_jacobian()
    finally:
        C.TwoPhaseFV._preallocated_matrix = original  # type: ignore[method-assign]
        fv._A = None
    d = a1.copy()
    d.axpy(-1.0, a2)
    return float(d.norm()), float(a2.norm())


def _mpfa() -> Any:
    from geosimux.verification.multiphase_benchmarks import _small_case

    fv = _small_case(6, mech=True, shear=True, rotated=True, flux_scheme="mpfa")
    fv.set_initial(  # a two-phase state with gas flowing both ways (as MP-B10)
        lambda x: 1e7 + 2e5 * np.sin(2 * x[0]) * np.cos(3 * x[1]) - 1e4 * x[1],
        lambda x: 0.35 + 0.25 * np.sin(1.7 * x[0] + 0.5) * np.cos(2.3 * x[1]),
    )
    fv.dt.value = 1e5
    fv._boundary_state(1e5)
    fv._mechanics_state(1e5)
    fv.update_properties(clamp=False)
    return fv


def _fault_flow() -> Any:
    from geosimux.verification.b_fault3d_checks import b21_model

    return b21_model(4)


def _fault_mech_3d() -> Any:
    from geosimux.verification.b_fault3d_checks import box_model_3d

    fv = box_model_3d()
    fv.set_initial(  # the MP-H4 state: two-phase, warm, stick and slip
        lambda x: 1e7 + 2e5 * np.sin(2 * x[0]) * np.cos(3 * x[1]) - 1e4 * x[1],
        lambda x: 0.3 + 0.15 * np.sin(1.7 * x[0] + 0.5) * np.cos(2.3 * x[1]),
        0.0,
        lambda x: 330.0 + 8.0 * np.sin(1.1 * x[0] + 0.2) * np.cos(1.9 * x[1]),
    )
    fv.update_properties()
    fv.dt.value = 1e4
    fv.t_src.value = 1e4
    fv._boundary_state(1e4)
    fv._mechanics_state(1e4)
    fv.u.interpolate(
        lambda x: np.vstack([1e-5 * np.sin(x[0]) * x[1], -2e-5 * x[1] ** 2, 5e-6 * x[2]])
    )
    mf = fv.fmech.faults[0]
    mf.uJ.interpolate(
        lambda x: np.vstack([2e-5 * (0.3 + x[0]), 1e-5 * (1.0 + 0.5 * x[0]), 5e-6 * (1.0 + x[2])])
    )
    for bc in fv._bcs_J[0]:
        bc.set(mf.uJ.x.array)
    mf.uJ.x.scatter_forward()
    fv.update_properties()
    return fv


@pytest.mark.parametrize(
    "make", [_mpfa, _fault_flow, _fault_mech_3d], ids=["mpfa", "fault-flow", "fault-mech-3d"]
)
def test_preallocated_jacobian_equals_dynamic(make: Callable[[], Any]) -> None:
    fv = make()
    diff, ref = _compare(fv)
    print(f"MEAS {make.__name__}: |A_pre - A_dyn| {diff:.3e}, |A| {ref:.3e}")
    assert ref > 0.0
    assert diff <= 1e-14 * ref
