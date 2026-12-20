"""3D shale model with propped fractures (3D): checks 3F-1 and 3F-2.

3F-1: in 3D a fracture of very high conductivity behaves as a facet well; the deviation falls
as k_m L/C (the 3D analogue of F-3c, with the radial fracture-well index).
3F-2: a one-layer extrusion of a 2D coupled case (plane strain by u_z = 0 on both z faces, no
flow through them) reproduces the 2D solution: fracture ridges, opening operator, mechanics and
energy in 3D.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

pytestmark = pytest.mark.fenicsx

DAY = 86400.0
R_GAS = 8.314462618
K_S, G_S = 1e9, 0.6e9


class _Const:
    def __init__(self, rho: float, mu: float) -> None:
        self.v = {"density": rho, "viscosity": mu}

    def evaluate(self, name: str, p: Any, t: Any, w: Any) -> Any:
        from geosimux.fluids.gas_mixture import GasPropertyValues

        p = np.atleast_1d(np.asarray(p, dtype=float))
        z = np.zeros_like(p)
        return GasPropertyValues(np.full_like(p, self.v[name]), z, z, z)


class _Ideal:
    """Ideal gas, one molar mass, constant viscosity, simple enthalpy."""

    def __init__(self, molar_mass: float = 16.043e-3, mu: float = 2e-5) -> None:
        self.m_r = self.m_i = molar_mass
        self.mu = mu

    def evaluate(self, name: str, p: Any, t: Any, w: Any) -> Any:
        from geosimux.fluids.gas_mixture import GasPropertyValues

        p, t, w = np.broadcast_arrays(*(np.atleast_1d(np.asarray(v, float)) for v in (p, t, w)))
        z = np.zeros_like(p)
        if name == "density":
            c = self.m_r / (R_GAS * t)
            return GasPropertyValues(c * p, c, -c * p / t, z)
        if name == "viscosity":
            return GasPropertyValues(np.full_like(p, self.mu), z, z, z)
        if name == "enthalpy":
            return GasPropertyValues(2200.0 * (t - 300.0), z, np.full_like(p, 2200.0), z)
        raise KeyError(name)


def _box(lx: float, ly: float, lz: float, n: tuple[int, int, int]) -> tuple[Any, Any]:
    from dolfinx import mesh as dmesh
    from mpi4py import MPI

    from geosimux.verification.multiphase_benchmarks import _facet_tags

    msh = dmesh.create_box(
        MPI.COMM_SELF, [[0.0, 0.0, 0.0], [lx, ly, lz]], list(n), dmesh.CellType.hexahedron
    )
    ft = _facet_tags(
        msh,
        {
            3: lambda x: np.isclose(x[0], 0.0),
            4: lambda x: np.isclose(x[0], lx),
            5: lambda x: np.isclose(x[1], 0.0),
            6: lambda x: np.isclose(x[1], ly),
            8: lambda x: np.isclose(x[2], 0.0),
            9: lambda x: np.isclose(x[2], lz),
        },
    )
    return msh, ft


def _rect(lx: float, ly: float, n: tuple[int, int]) -> tuple[Any, Any]:
    from dolfinx import mesh as dmesh
    from mpi4py import MPI

    from geosimux.verification.multiphase_benchmarks import _facet_tags

    msh = dmesh.create_rectangle(
        MPI.COMM_SELF, [[0.0, 0.0], [lx, ly]], list(n), dmesh.CellType.quadrilateral
    )
    ft = _facet_tags(
        msh,
        {
            3: lambda x: np.isclose(x[0], 0.0),
            4: lambda x: np.isclose(x[0], lx),
            5: lambda x: np.isclose(x[1], 0.0),
            6: lambda x: np.isclose(x[1], ly),
        },
    )
    return msh, ft


def _stiff_pack(beta_k: float) -> Any:
    from geosimux.fractures.proppant import ProppantPack

    return ProppantPack(
        d=3e-4, layers=3.0, phi0=0.35, e_p=1e30, nu_p=0.2, e_r=1e30, nu_r=0.25, beta_k=beta_k
    )


def test_3f1_high_conductivity_fracture_equals_facet_well_3d() -> None:
    from geosimux.coupling.flow_models.shale_fv import (
        ShaleFracture,
        ShaleFV,
        ShaleNewton,
        ShaleRegion,
        ShaleStateBoundary,
    )
    from geosimux.coupling.flow_models.shale_wells import Well, WellPeriod
    from geosimux.fractures.proppant import pack_response

    length, k_m = 10.0, 1e-15

    def run(beta: float | None) -> Any:
        msh, ft = _box(2.0, length, 4.0, (4, 20, 4))
        kw: dict[str, Any] = {}
        sched = [WellPeriod(1e30, "producer", "bhp", 10e6)]
        if beta is not None:
            kw["fractures"] = [
                ShaleFracture(3, _stiff_pack(beta), 50e6, ShaleRegion((1.0, 1.0, 1.0), 0.3))
            ]
            kw["wells"] = [Well("P", sched, fracture_tag=3, point=(0.0, 0.0, 0.0))]
        else:
            kw["wells"] = [Well("P", sched, facet_tag=3)]
        sh = ShaleFV(
            msh,
            [ShaleRegion((k_m, k_m, k_m), 0.05)],
            _Const(1000.0, 1e-3),
            facet_tags=ft,
            boundaries=[ShaleStateBoundary(4, 20e6)],
            newton=ShaleNewton(tol=1e-12),
            **kw,
        )
        sh.set_initial(20e6)
        for _ in range(2):
            assert sh.step(1.0).converged
        return sh.p[: sh.n_m].copy()

    ref = run(None)
    ratios, errs = [], []
    for beta in (3e5, 3e6, 3e7):
        c = float(pack_response(_stiff_pack(beta), 30e6)["cond"])
        ratios.append(c / (k_m * length))
        errs.append(float(np.max(np.abs(run(beta) - ref) / ref)))
    print(f"MEAS 3F-1 C/(k_m L)={ratios} max_rel_dp={errs}")
    # first-order decay in 1/C and the F-3c tolerance at the largest ratio
    assert ratios[-1] >= 1e6 and errs[-1] <= 1e-6, (ratios, errs)
    assert errs[0] / errs[2] >= 50.0, errs


def _coupled(dim: int) -> Any:
    from geosimux.coupling.flow_models.shale_fv import (
        ShaleFracture,
        ShaleFV,
        ShaleNewton,
        ShaleRegion,
        ShaleThermal,
    )
    from geosimux.coupling.flow_models.shale_mech import (
        ShaleDisplacementBC,
        ShaleMechanics,
        ShaleSkeleton,
    )
    from geosimux.coupling.flow_models.shale_wells import Well, WellPeriod
    from geosimux.fractures.proppant import ProppantPack

    h = 0.5  # layer thickness of the extrusion
    if dim == 2:
        msh, ft = _rect(2.0, 10.0, (4, 8))
        bcs = [ShaleDisplacementBC(4, 0), ShaleDisplacementBC(5, 1)]
        kdiag: tuple[float, ...] = (1e-17, 1e-17)
        scale = 1.0
    else:
        msh, ft = _box(2.0, 10.0, h, (4, 8, 1))
        bcs = [
            ShaleDisplacementBC(4, 0),
            ShaleDisplacementBC(5, 1),
            ShaleDisplacementBC(8, 2),
            ShaleDisplacementBC(9, 2),
        ]
        kdiag = (1e-17, 1e-17, 1e-17)
        scale = h
    mech = ShaleMechanics(
        [ShaleSkeleton(K_S, G_S, biot=1.0, thermal_expansion=1e-5)],
        displacement_bcs=bcs,
    )
    schedule = [
        WellPeriod(2 * DAY, "producer", "bhp", 15e6),
        WellPeriod(
            4 * DAY, "injector", "rate", 2e-6 * scale, limit=40e6, w_inj=1.0, temperature=320.0
        ),
    ]
    pack = ProppantPack(3e-4, 3.0, 0.35, 70e9, 0.2, 20e9, 0.25)
    sh = ShaleFV(
        msh,
        [ShaleRegion(kdiag, 0.06, s_wi=0.2, conductivity=2.0)],
        _Ideal(),
        facet_tags=ft,
        temperature=360.0,
        thermal=ShaleThermal(),
        wells=[Well("W", schedule, facet_tag=6)],
        fractures=[
            ShaleFracture(3, pack, 45e6, ShaleRegion(tuple(1.0 for _ in kdiag), 0.3), coupled=True)
        ],
        mechanics=mech,
        newton=ShaleNewton(tol=1e-11),
    )
    sh.set_initial(30e6, 0.0, temperature=360.0)
    return sh


def test_3f2_extruded_layer_equals_2d() -> None:
    res = {}
    for dim in (2, 3):
        sh = _coupled(dim)
        t = 0.0
        for _ in range(8):
            t += 0.5 * DAY
            sh.run(t, 0.25 * DAY, dt_min=60.0)
        nm = sh.n_m
        key = np.lexsort((sh.xc[:nm, 1], sh.xc[:nm, 0]))
        seg = sh.f_seg[0]
        fkey = np.argsort(sh.xc[seg, 1])
        res[dim] = {
            "p": sh.p[:nm][key],
            "T": sh.T[:nm][key],
            "pf": sh.p[seg][fkey],
            "a": sh._coupled_state(0)[0][fkey],
            "pw": float(sh.pw[0]),
        }
    a, b = res[2], res[3]
    errs = {
        "p": float(np.max(np.abs(b["p"] - a["p"]) / a["p"])),
        "T": float(np.max(np.abs(b["T"] - a["T"]))),
        "pf": float(np.max(np.abs(b["pf"] - a["pf"]) / a["pf"])),
        "a": float(np.max(np.abs(b["a"] - a["a"]) / a["a"])),
        "pw": abs(b["pw"] - a["pw"]) / a["pw"],
    }
    print(f"MEAS 3F-2 {errs}")
    assert errs["p"] <= 1e-8 and errs["pf"] <= 1e-8 and errs["a"] <= 1e-8, errs
    assert errs["T"] <= 1e-6 and errs["pw"] <= 1e-8, errs
