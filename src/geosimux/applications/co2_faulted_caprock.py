"""Stage I application: CO₂ injection below a faulted clay caprock.

**Synthetic parameters throughout** (the ``synthetic_*`` material files and the constants
below); real CO₂/brine property models. The results describe no site.

Run: ``python -m geosimux.applications.co2_faulted_caprock --only I-ref,I-iso --out DIR``.
"""

from __future__ import annotations

import argparse
import json
import signal
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

YEAR = 365.25 * 86400.0

CASE: dict[str, Any] = {
    "x1": 600.0,
    "z_bot": -1100.0,
    "z_res": -1050.0,
    "z_top": -900.0,
    "x_fault": 300.0,
    "nx": 30,
    "nz_res": 10,
    "nz_cap": 15,
    "g": 9.81,
    "rho_bulk": 2300.0,
    "k_ratio": 0.7,  # σ'_xx / σ'_zz
    "tau_ratio": 0.52,  # τ/σ'_n on the fault in the reservoir (μ = 0.6: 87 % of failure)
    "cap_shear": False,  # design v2: no tectonic shear in the caprock
    "T_1000": 318.0,
    "dTdz": 0.03,
    "T_inj_cold": 298.0,
    "rate": 0.04 / 50.0,  # CO₂ [kg/(m² s)]: 0.04 kg/(s m) over the 50 m reservoir face
    "t_inj": YEAR,
    "t_end": 2.0 * YEAR,
    "m_s": 1.0,
    "biot": 0.8,
    "mu": 0.6,
}

DIP = 60.0
"""Dip [deg] of the dipping-fault variants. The fault passes through the cap-base point
(x_fault, z_res) and leans towards +x upwards: x_f(z) = x_fault + (z − z_res)·cot(dip)."""


def fault_cot(variant: str) -> float:
    """cot(dip) of a variant's fault; exactly 0 for the vertical fault."""
    dip = float(VARIANTS[variant].get("dip", 90.0))
    return 0.0 if dip == 90.0 else 1.0 / float(np.tan(np.radians(dip)))


def fault_x(z: Any, cot: float) -> Any:
    """Horizontal position of the fault at elevation z."""
    return CASE["x_fault"] + (z - CASE["z_res"]) * cot


VARIANTS: dict[str, dict[str, Any]] = {
    "I-ref": {"thermal": "cold", "mech": True, "cap": "L1"},
    "I-ctl": {"thermal": "cold", "mech": True, "cap": "L1", "rate": 0.0},
    "I-iso": {"thermal": "iso", "mech": True, "cap": "L1"},
    "I-hyd": {"thermal": "cold", "mech": False, "cap": "L1"},
    # post hoc: hydraulic-only fault with the initial *hydraulic* aperture of
    # I-ref (0.5 × 0.1 mm), so that the initial transmissivities agree
    "I-hyd-a": {"thermal": "cold", "mech": False, "cap": "L1", "a0": 5e-5},
    "I-L0": {"thermal": "cold", "mech": True, "cap": "L0"},
    "I-L2a": {"thermal": "cold", "mech": True, "cap": "L2a"},
    "I-ref-h": {"thermal": "cold", "mech": True, "cap": "L1", "refine": 2},
    "I-ref-dt": {"thermal": "cold", "mech": True, "cap": "L1", "dt_factor": 0.5},
    # added after the mesh check: the comparison partners of the §8
    # findings on the refined mesh, so that each effect can be checked on both meshes
    "I-L0-h": {"thermal": "cold", "mech": True, "cap": "L0", "refine": 2},
    "I-L2a-h": {"thermal": "cold", "mech": True, "cap": "L2a", "refine": 2},
    "I-iso-h": {"thermal": "iso", "mech": True, "cap": "L1", "refine": 2},
    "I-hyd-a-h": {"thermal": "cold", "mech": False, "cap": "L1", "a0": 5e-5, "refine": 2},
    # added after the Docker batch I–L: I-ref-h stopped at t = 1.82e7 s, when gas
    # appears in the fault cells (Newton iteration limit at every step size). Same model, more
    # Newton iterations and stronger saturation chopping; numerical settings only.
    "I-ref-h2": {
        "thermal": "cold",
        "mech": True,
        "cap": "L1",
        "refine": 2,
        "newton": {"max_iterations": 50, "max_ds": 0.05},
    },
    # dipping-fault variants: MPFA (TPFA is inconsistent on the sheared
    # mesh), and the vertical reference with the same flux scheme
    "I-ref-m": {"thermal": "cold", "mech": True, "cap": "L1", "flux": "mpfa"},
    "I-D": {"thermal": "cold", "mech": True, "cap": "L1", "flux": "mpfa", "dip": DIP},
    "I-D-L0": {"thermal": "cold", "mech": True, "cap": "L0", "flux": "mpfa", "dip": DIP},
    "I-ref-m-h": {"thermal": "cold", "mech": True, "cap": "L1", "flux": "mpfa", "refine": 2},
    "I-D-h": {"thermal": "cold", "mech": True, "cap": "L1", "flux": "mpfa", "dip": DIP,
              "refine": 2},
    "I-D-L0-h": {"thermal": "cold", "mech": True, "cap": "L0", "flux": "mpfa", "dip": DIP,
                 "refine": 2},
}  # fmt: skip


def _fracture_marker(
    xf: float, z0: float, z1: float, zi: int = 1
) -> Callable[[np.ndarray], np.ndarray]:
    """Facets on the vertical line (2D) or plane (3D) x = xf between z0 and z1 (application B)."""

    def f(x: np.ndarray) -> np.ndarray:
        return np.asarray(np.isclose(x[0], xf) & (x[zi] >= z0 - 1e-6) & (x[zi] <= z1 + 1e-6))

    return f


def _rate_function(rate: float) -> Callable[[float], float]:
    """Injection rate at the step end t: Stage I injects ``rate`` until t_inj (inclusive);
    application B may set ``CASE["schedule"]`` (a factor of t)."""
    sched = CASE.get("schedule")
    t_inj = CASE["t_inj"]

    def f(t: float) -> float:
        if t > t_inj * (1 + 1e-12):
            return 0.0
        return rate if sched is None else rate * float(sched(t))

    return f


def temperature(z: Any) -> Any:
    return CASE["T_1000"] + CASE["dTdz"] * (-1000.0 - z)


def hydrostatic(models: dict[str, Any]) -> Callable[[Any], Any]:
    """p(z) from dp/dz = −ρ_brine(p, T(z)) g, p(−900 m) = ρ_w g · 900 m (integrated finely)."""
    zs = np.linspace(CASE["z_top"], CASE["z_bot"], 2001)
    p = np.empty_like(zs)
    p[0] = 1000.0 * CASE["g"] * (-CASE["z_top"])
    rho = models["liquid"].density
    for i in range(1, zs.size):
        dz = zs[i] - zs[i - 1]
        r = float(rho.evaluate(np.array([p[i - 1]]), np.array([temperature(zs[i - 1])])).value[0])
        p_mid = p[i - 1] - r * CASE["g"] * dz / 2.0
        zm = 0.5 * (zs[i] + zs[i - 1])
        r = float(rho.evaluate(np.array([p_mid]), np.array([temperature(zm)])).value[0])
        p[i] = p[i - 1] - r * CASE["g"] * dz
    zz, pp = zs[::-1], p[::-1]

    def f(z: Any) -> Any:
        return np.interp(z, zz, pp)

    return f


def _models() -> dict[str, Any]:
    from geosimux.verification.thermal_benchmarks import _co2_thermal_models

    return _co2_thermal_models(CASE["m_s"])


def build(variant: str, refine: int = 1) -> tuple[Any, dict[str, Any]]:
    from dolfinx import mesh
    from mpi4py import MPI

    from geosimux.coupling.flow_models.compositional_fv import (
        ComponentFluxBoundary,
        DisplacementBC,
        Dissolution,
        FVRegion,
        Poromechanics,
        PoroRegion,
        StateBoundary,
        Thermal,
        ThermalRegion,
        TwoPhaseFV,
    )
    from geosimux.coupling.flow_models.fault_flow import Fault, FaultThermal
    from geosimux.coupling.flow_models.fault_mechanics import FaultMechanics
    from geosimux.coupling.flow_models.mpfa import vertex_ghost_partitioner
    from geosimux.fractures.geometry import InterfaceSpec
    from geosimux.fractures.interface import InterfaceLaw
    from geosimux.multiphase.saturation import BrooksCorey
    from geosimux.verification.creep_benchmarks import CAPROCKS, _material_model, elastic_model

    v = VARIANTS[variant]
    c = CASE
    m = _models()
    nx, nzr, nzc = c["nx"] * refine, c["nz_res"] * refine, c["nz_cap"] * refine
    dim = int(v.get("dim", 2))  # application B set B-III: 3D extrusion
    zi = dim - 1  # index of the vertical coordinate
    if dim == 2:
        msh = mesh.create_rectangle(
            MPI.COMM_WORLD, [[0.0, 0.0], [c["x1"], 1.0]], [nx, nzr + nzc],
            mesh.CellType.quadrilateral, partitioner=vertex_ghost_partitioner(),
        )  # fmt: skip
    else:
        if fault_cot(variant) != 0.0:
            raise ValueError("3D variants need the vertical fault")
        msh = mesh.create_box(
            MPI.COMM_WORLD, [[0.0, 0.0, 0.0], [c["x1"], c["y1"], 1.0]],
            [nx, int(c["ny"]) * refine, nzr + nzc], mesh.CellType.hexahedron,
            partitioner=vertex_ghost_partitioner(),
        )  # fmt: skip
    gx = msh.geometry.x
    eta = gx[:, zi] * (nzr + nzc)
    hr, hc = c["z_res"] - c["z_bot"], c["z_top"] - c["z_res"]
    # reservoir uniform; caprock graded quadratically towards its base (lesson)
    gx[:, zi] = np.where(
        eta <= nzr,
        c["z_bot"] + hr * eta / nzr,
        c["z_res"] + hc * np.clip((eta - nzr) / nzc, 0.0, 1.0) ** 2,
    )
    cot = fault_cot(variant)
    if cot != 0.0:
        # shear the grid so that the column line x = x_fault follows the dipping fault; the
        # weight is 1 on that line and 0 on the lateral faces, which stay vertical
        xg = gx[:, 0].copy()
        xf = c["x_fault"]
        w = np.where(xg <= xf, xg / xf, (c["x1"] - xg) / (c["x1"] - xf))
        gx[:, 0] = xg + (gx[:, 1] - c["z_res"]) * cot * np.clip(w, 0.0, 1.0)
    tdim = dim
    ncl = msh.topology.index_map(tdim).size_local + msh.topology.index_map(tdim).num_ghosts
    cells = np.arange(ncl, dtype=np.int32)
    mid = mesh.compute_midpoints(msh, tdim, cells)
    ct = mesh.meshtags(msh, tdim, cells, np.where(mid[:, zi] < c["z_res"], 1, 2).astype(np.int32))
    eps = 1e-6
    zr = c["z_res"]
    rows = np.linspace(c["z_bot"], zr, nzr + 1)
    w_inj = float(v.get("w_inj", c.get("y1", 1.0)))  # 3D: injection over y ≤ w_inj
    markers: dict[int, Callable[[np.ndarray], np.ndarray]] = {
        1: lambda x: (np.isclose(x[0], 0.0) & (x[zi] <= zr + eps)
                      & (x[1] <= w_inj + eps if dim == 3 else True)),
        2: lambda x: np.isclose(x[0], 0.0) & (x[zi] >= zr - eps),
        4: lambda x: np.isclose(x[0], c["x1"]) & (x[zi] >= zr - eps),
        5: lambda x: np.isclose(x[zi], c["z_bot"]),
        6: lambda x: np.isclose(x[zi], c["z_top"]),
    }  # fmt: skip
    if dim == 3:
        markers[3] = lambda x: (np.isclose(x[0], 0.0) & (x[zi] <= zr + eps)
                                & (x[1] >= w_inj - eps))  # fmt: skip
        markers[7] = lambda x: np.isclose(x[1], 0.0) | np.isclose(x[1], c["y1"])

    def row_marker(lo: float, hi: float) -> Callable[[np.ndarray], np.ndarray]:
        def f(x: np.ndarray) -> np.ndarray:
            return np.isclose(x[0], c["x1"]) & (x[zi] >= lo - eps) & (x[zi] <= hi + eps)

        return f

    for i in range(nzr):  # right reservoir face: one tag per cell row (hydrostatic states)
        markers[100 + i] = row_marker(float(rows[i]), float(rows[i + 1]))
    from geosimux.verification.fault_benchmarks import _facet_tags

    ft = _facet_tags(msh, markers)
    # ------------------------------------------------------------------ materials
    cap_mat, cap_model = _material_model(CAPROCKS[v["cap"]])
    el = cap_model.elastic
    b = c["biot"]
    k_res, g_res = 8e9, 6e9
    t_ref = float(el.t_ref)
    res_model = elastic_model(k_res, g_res, 3e-5, t_ref)
    phi_res, phi_cap = 0.2, float(cap_mat.poro.phi0)
    # application B sets the optional CASE keys; the defaults are Stage I's
    k_r, k_c = float(c.get("k_res", 1e-13)), float(c.get("k_cap", 1e-19))
    regions = [
        FVRegion((k_r,) * dim, phi_res, BrooksCorey(1e4, 2.0, 0.2, 0.0), tag=1),
        FVRegion((k_c,) * dim, phi_cap, BrooksCorey(*c.get("bc_cap", (2e6, 2.0, 0.3, 0.0))),
                 tag=2),
    ]  # fmt: skip
    b_cap = float(c.get("biot_cap", b))
    k_s_res, k_s_cap = k_res / (1.0 - b), float(el.bulk_modulus) / (1.0 - b_cap)
    poro = [
        PoroRegion(k_res, g_res, b, k_s_res / (b - phi_res), solid_density=2650.0,
                   thermal_expansion=1e-5, model=res_model),
        PoroRegion(float(el.bulk_modulus), float(el.shear_modulus), b_cap,
                   k_s_cap / (b_cap - phi_cap),
                   solid_density=float(cap_mat.density.rho_s),
                   thermal_expansion=float(el.thermal_expansion) / 3.0, model=cap_model,
                   alpha_in=float(cap_mat.poro.alpha_in)),
    ]  # fmt: skip
    p_h = hydrostatic(m)

    hz = 2 if dim == 2 else 1  # the horizontal axis normal to the section (2D: θθ/zz slot)

    def sig0(x3: np.ndarray) -> np.ndarray:
        z = x3[:, zi]
        sv = -c["rho_bulk"] * c["g"] * (-z)
        szz = sv + np.where(z < c["z_res"], b, b_cap) * p_h(z)
        out = np.zeros((z.size, 3, 3))
        out[:, zi, zi] = szz
        out[:, 0, 0] = out[:, hz, hz] = c["k_ratio"] * szz
        tau = -c["tau_ratio"] * c["k_ratio"] * szz  # τ = tau_ratio · σ'_n on a vertical plane
        if not c["cap_shear"]:
            tau = np.where(z < c["z_res"], tau, 0.0)
        out[:, 0, zi] = out[:, zi, 0] = tau
        return out

    dbcs = [DisplacementBC(t, 0) for t in ((1, 2, 4) if dim == 2 else (1, 2, 3, 4))] + [
        DisplacementBC(100 + i, 0) for i in range(nzr)
    ]  # fmt: skip
    dbcs.append(DisplacementBC(5, zi))
    if dim == 3:
        dbcs.append(DisplacementBC(7, 1))
    mech = Poromechanics(poro, dbcs, [], initial_effective_stress=sig0)
    # ------------------------------------------------------------------ fault
    fm = None
    if v["mech"]:

        def normal(x: np.ndarray) -> np.ndarray:
            n = np.zeros((3, x.shape[1]))
            n[0] = 1.0
            if cot != 0.0:  # the vertical fault keeps exactly n = (1, 0)
                n[0], n[1] = 1.0 / np.hypot(1.0, cot), -cot / np.hypot(1.0, cot)
            return n

        fm = FaultMechanics(
            InterfaceSpec("F1", lambda x: x[0] - fault_x(x[zi], cot), normal),
            InterfaceLaw(kn=c.get("fault_kn", 5e10), kt=c.get("fault_kt", 5e10),
                         friction=c["mu"], tan_dilation=c.get("fault_tan_dil", 0.05),
                         max_dilation_slip=5e-3, biot=b),
            a_res=c.get("fault_a_res", 1e-5), hydraulic_ratio=c.get("fault_h_ratio", 0.5),
        )  # fmt: skip
    intact = bool(v.get("intact", False))  # B: no main fault
    fault = Fault(
        "F1", lambda x: np.isclose(x[0], fault_x(x[zi], cot)),
        float(v.get("a0", c.get("fault_a0", 1e-4))),
        BrooksCorey(*c.get("bc_fault", (1e6, 2.0, 0.2, 0.0))), porosity=1.0,
        permeability_n=c.get("fault_kperp", 1e-17), hydraulics="cubic",
        thermal=FaultThermal(2600.0, 900.0, 2.0), mechanics=fm,
    )  # fmt: skip
    # application B set B-II: vertical hydraulic fractures (x, z0, z1)
    fracs = [
        Fault(
            f"FR{j}", _fracture_marker(xz[0], xz[1], xz[2], zi=zi), float(c["frac_a"]),
            BrooksCorey(*c.get("bc_fault", (1e6, 2.0, 0.2, 0.0))), porosity=1.0,
            permeability_n=c.get("fault_kperp", 1e-17), hydraulics="cubic",
            thermal=FaultThermal(2600.0, 900.0, 2.0),
        )
        for j, xz in enumerate(c.get("fractures", ()) if v.get("fractures") else ())
    ]  # fmt: skip
    # ------------------------------------------------------------------ boundaries
    t_inj = c["T_inj_cold"] if v["thermal"] == "cold" else float(temperature(-1075.0))
    rate = float(v.get("rate", c["rate"]))
    h_inj = float(m["h_gas"].evaluate(np.array([12e6]), np.array([t_inj])).value[0])
    bnd: list[Any] = [
        ComponentFluxBoundary(
            1, "c", _rate_function(rate), enthalpy=h_inj,
        )
    ]  # fmt: skip
    for i in range(nzr):
        zc = 0.5 * (rows[i] + rows[i + 1])
        bnd.append(StateBoundary(100 + i, float(p_h(zc)), 0.0, phases=("l",),
                                 temperature=float(temperature(zc))))  # fmt: skip
    th = Thermal(
        [
            ThermalRegion(2650.0, 900.0, 2.5),
            ThermalRegion(*c.get("thermal_cap", (2650.0, 900.0, 1.6))),
        ],
        m["h_water"],
        m["h_gas"],
        m["h_vapour"],
        m["h_dis"],
    )
    dis = m["dis"]
    if not isinstance(dis, Dissolution):
        raise TypeError("dissolution model")
    fv = TwoPhaseFV(
        msh, regions, m["liquid"], m["gas"], cell_tags=ct, facet_tags=ft,
        gravity=(0.0,) * zi + (-c["g"],), temperature=float(temperature(-1000.0)),
        boundaries=bnd,
        mechanics=mech, dissolution=dis, thermal=th, faults=([] if intact else [fault]) + fracs,
        flux_scheme=v.get("flux"),
    )  # fmt: skip
    fv.set_initial(lambda x: p_h(x[zi]), 0.0, 0.0, lambda x: temperature(x[zi]))
    return fv, {"p_h": p_h, "sig0": sig0, "h_inj": h_inj, "t_inj_K": t_inj}


def _cellwise_mass(fv: Any, key: str) -> np.ndarray:
    from dolfinx import fem

    if not hasattr(fv, "_app_tmp"):
        fv._app_tmp = fem.Function(fv.V0)
    fv._cell_average("app_" + key, fv._mass_ufl[key], fv._app_tmp)
    return fv._app_tmp.x.array[fv._dof_of_cell] * fv._cell_volume[fv._dof_of_cell]


def _zi(fv: Any) -> int:
    """Index of the vertical coordinate (1 in 2D, 2 in 3D)."""
    return int(fv.msh.geometry.dim) - 1


def _diagnostics(fv: Any, p0f: np.ndarray, ref: dict[str, Any]) -> dict[str, float]:
    c = CASE
    gd = fv.msh.geometry.dim
    zi = gd - 1
    n_own = fv.msh.topology.index_map(gd).size_local
    xc = fv.xc.x.array.reshape(-1, gd)[fv._dof_of_cell]
    own = np.arange(xc.shape[0]) < n_own
    above = (xc[:, zi] > c["z_res"]) & own
    res_c = (xc[:, zi] < c["z_res"]) & own
    above_1000 = (xc[:, zi] > -1000.0) & own
    mc = _cellwise_mass(fv, "c")
    mb = _cellwise_mass(fv, "b")
    fs = fv.faults
    out: dict[str, float]
    if fs is None:  # intact medium (application B): matrix diagnostics only
        cvp = fv.cell_values()["p_l"] - ref["p_h"](xc[own, zi])
        out = {
            "t": fv.t,
            "dp_max_res": float(np.max(cvp[res_c[own]])),
            "dp_max_cap": float(np.max(cvp[above[own]])),
            "dp_min_cap": float(np.min(cvp[above[own]])),
            "co2_above_cap_base_matrix": float(np.sum(mc[above])),
            "brine_above_1000_matrix": float(np.sum(mb[above_1000])),
            "T_min_res": float(np.min(fv.cell_values()["T"])),
        }
        return out | _constitutive_columns(fv) | _cooling_front(fv)
    fvv = fv.fault_values()
    zf = fvv["x"][:, zi]
    a = fs.a.x.array[fs.dof][: fs.n_own]
    area = fs.area[: fs.n_own]
    md = fs.mass_density()
    from dolfinx import fem

    g = fem.Function(fs.Q)
    out = {
        "t": fv.t,
        "dp_max_res": float(
            np.max((fv.cell_values()["p_l"] - ref["p_h"](xc[own, zi]))[res_c[own]])
        ),
        "dp_max_cap": float(
            np.max((fv.cell_values()["p_l"] - ref["p_h"](xc[own, zi]))[above[own]])
        ),
        "dp_min_cap": float(
            np.min((fv.cell_values()["p_l"] - ref["p_h"](xc[own, zi]))[above[own]])
        ),
        "dp_fault_res": _mx((fvv["p_l"] - p0f)[zf < c["z_res"]]),
        "sg_fault_cap": _mx(fvv["s_g"][zf > c["z_res"]]),
        "sg_fault_res": _mx(fvv["s_g"][zf < c["z_res"]]),
        "co2_above_cap_base_matrix": float(np.sum(mc[above])),
        "brine_above_1000_matrix": float(np.sum(mb[above_1000])),
        "T_min_res": float(np.min(fv.cell_values()["T"])),
        "aperture_max": float(np.max(a)) if a.size else 0.0,
    }
    for key, name in (("c", "co2_above_cap_base_fault"), ("b", "brine_above_1000_fault")):
        g.interpolate(fem.Expression(md[key], fs.Q.element.interpolation_points))
        mass = g.x.array[fs.dof][: fs.n_own] * a * area
        sel = zf > (c["z_res"] if key == "c" else -1000.0)
        out[name] = float(np.sum(mass[sel]))
    if fv.fmech is not None:
        nv = fv.fmech.nodal_values(0)
        out["slip_max"] = float(np.max(nv["kappa"]))
        out["dilation_max"] = float(np.max(nv["gd"]))
        zn = nv["x"][:, zi]
        res_nodes = zn < c["z_res"]
        out["slip_max_res"] = float(np.max(nv["kappa"][res_nodes])) if res_nodes.any() else 0.0
        out["slip_max_cap"] = (float(np.max(nv["kappa"][~res_nodes]))
                               if (~res_nodes).any() else 0.0)  # fmt: skip
        out |= _traction_columns(fv)
    if getattr(fv, "last_fault_step", None) is not None and "masks" in ref:
        out |= _budget_columns(fv, ref["masks"])
    return out | _constitutive_columns(fv) | _cooling_front(fv)


def _mx(a: np.ndarray) -> float:
    """Maximum, 0 for an empty selection (application B fractures end in the caprock)."""
    return float(np.max(a)) if a.size else 0.0


def _cooling_front(fv: Any) -> dict[str, float]:
    """Largest x of a reservoir cell cooled by more than 5 K below its initial temperature
    (application B control H-B4); 0 if none."""
    cv = fv.cell_values()
    x, t = cv["x"], cv["T"]
    zi = _zi(fv)
    cool = (x[:, zi] < CASE["z_res"]) & (t < temperature(x[:, zi]) - 5.0)
    return {"cool_front_x": float(np.max(x[cool, 0])) if np.any(cool) else 0.0}


def _constitutive_columns(fv: Any) -> dict[str, float]:
    st = fv.constitutive_state()
    gam = [np.max(np.asarray(s["gamma"])) for s in st.values() if "gamma" in s]
    rmax = [np.max(np.asarray(s["R_st"])) for s in st.values() if "R_st" in s]
    alp = [np.max(np.asarray(s["alpha_p"])) for s in st.values() if "alpha_p" in s]
    return {
        "creep_gamma_max": float(max(gam)) if gam else 0.0,
        "R_max": float(max(rmax)) if rmax else 0.0,
        # application B set B-II: plastic variable and damage permeability
        "alpha_p_max": float(max(alp)) if alp else 0.0,
        "k_factor_max": float(np.max(fv.permeability_factor)),
    }


def budget_masks(fv: Any) -> dict[str, np.ndarray]:
    """Extended-cell masks of the Stage I exchange budget: caprock and reservoir
    matrix, fault cells in the caprock and reservoir segments."""
    n_m = fv._dof_of_cell.size
    gd = fv.msh.geometry.dim
    xc = fv.xc.x.array.reshape(-1, gd)[fv._dof_of_cell]
    zf = fv.faults.centre[:, gd - 1]
    z = CASE["z_res"]
    no_f = np.zeros(fv.faults.n, dtype=bool)
    no_m = np.zeros(n_m, dtype=bool)
    return {
        "cap": np.concatenate([xc[:, gd - 1] > z, no_f]),
        "res": np.concatenate([xc[:, gd - 1] < z, no_f]),
        "fcap": np.concatenate([no_m, zf > z]),
        "fres": np.concatenate([no_m, zf < z]),
    }


def _budget_columns(fv: Any, m: dict[str, np.ndarray]) -> dict[str, float]:
    """Step-integrated transfers of CO₂ (c) and brine (b) [kg/m] between the budget sets
    keys X_<k>_<from>_<to>, plus the diffusive part of the cap-base route."""
    fault = m["fcap"] | m["fres"]
    pairs = {
        "res_cap": (m["res"], m["cap"]),  # matrix route through the caprock base
        "fault_cap": (fault, m["cap"]),  # leak-off from the fault into the caprock matrix
        "bnd_cap": ("boundary", m["cap"]),
        "res_fres": (m["res"], m["fres"]),  # reservoir matrix into the fault
        "fres_fcap": (m["fres"], m["fcap"]),  # up the fault through the caprock base
    }
    out: dict[str, float] = {}
    for name, (a, b) in pairs.items():
        t = fv.transfer(a, b)
        for k in ("c", "b"):
            out[f"X_{k}_{name}"] = float(sum(v.get(k, 0.0) for v in t.values()))
        if name == "res_cap":
            out["X_c_res_cap_diff"] = float(t.get("diff", {}).get("c", 0.0))
    # committed caprock inventories (the accumulation term the transfers balance)
    n_own = fv.msh.topology.index_map(fv.msh.topology.dim).size_local
    n_m = fv._dof_of_cell.size
    cap = m["cap"][:n_m] & (np.arange(n_m) < n_own)
    vol = fv._cell_volume[fv._dof_of_cell]
    for k, f in (("b", fv.m_l_n), ("c", fv.m_g_n)):
        out[f"M_{k}_cap"] = float(np.sum((f.x.array[fv._dof_of_cell] * vol)[cap]))
    return out


PROFILE_YEARS = (0.1, 0.25, 0.5, 1.0, 1.5, 2.0)
"""Times of the fault-traction profiles in the Stage I records."""


def _traction_columns(fv: Any) -> dict[str, float]:
    """Fault-traction diagnostic of the step: utilisation, margin and the
    reservoir-segment means of the stress-path quantities."""
    td = fv.fmech.traction_diagnostics(0)
    if not td:
        return {}
    res = td["x"][:, _zi(fv)] < CASE["z_res"]
    cap = ~res
    return {
        "U_max_res": float(np.max(td["U"][res])),
        "U_max_cap": float(np.max(td["U"][cap])),
        "dpi_crit_min_res": float(np.min(td["dpi_crit"][res])),
        "dsig_n_res": float(np.mean(td["sigma_n"][res] - td["sigma_n0"][res])),
        "dtau_res": float(np.mean(td["tau_abs"][res] - td["tau0_abs"][res])),
        "dpi_f_res": float(np.mean(td["dpi"][res])),
    }


def _fault_profile(fv: Any) -> dict[str, Any]:
    """Fault-cell profile of the traction diagnostic."""
    td = fv.fmech.traction_diagnostics(0)
    zi = _zi(fv)
    order = np.argsort(td["x"][:, zi])
    keys = ("sigma_n", "sigma_n0", "tau_abs", "tau0_abs", "dpi", "U", "dpi_crit")
    return {"t": fv.t, "z": td["x"][order, zi].tolist()} | {
        k: np.asarray(td[k])[order].tolist() for k in keys
    }


def run(
    variant: str,
    out: Path | None = None,
    stop_at: float | None = None,
    checkpoint_below: float | None = None,
    checkpoint_every: float | None = None,
    restart: Path | None = None,
) -> dict[str, Any]:
    """Run one variant; on a step failure the partial record is saved before re-raising.

    - ``stop_at`` [s]: end the run early (diagnosis); the record is then marked ``partial``.
    - ``checkpoint_below`` [s]: when a failure halves the step below this value, write the
      committed state to ``<out>/<variant>_collapse.npz`` and stop.
    - ``checkpoint_every`` [s of wall time]: write ``<out>/<variant>_latest.npz`` periodically,
      so a run cut by a time limit can continue with ``restart``.
    - ``restart``: continue from a checkpoint of the same variant. The history then starts at
      the checkpoint time.
    """
    from geosimux.coupling.checkpoint import load_checkpoint, save_checkpoint

    v = VARIANTS[variant]
    fv, ref = build(variant, v.get("refine", 1))
    for key, val in v.get("newton", {}).items():
        setattr(fv.newton, key, val)
    fv.record_fault_budget = True  # fault-matrix exchange budget
    if fv.faults is not None:
        ref["masks"] = budget_masks(fv)
    f = float(v.get("dt_factor", 1.0))
    p0f = fv.fault_values()["p_l"].copy() if fv.faults is not None else np.zeros(0)
    restarted_from = None
    if restart is not None:
        meta = load_checkpoint(fv, restart)
        if meta.get("variant") != variant:
            raise ValueError(f"checkpoint of {meta.get('variant')!r}, not {variant!r}")
        restarted_from = {"file": str(restart), "t": fv.t, "meta": meta}
    h_first = None if restarted_from is None else restarted_from["meta"].get("h_next")
    last_ck = [time.perf_counter()]

    def _meta(**extra: Any) -> dict[str, Any]:
        return {"variant": variant, "t": fv.t, "newton": dict(vars(fv.newton))} | extra

    hist: list[dict[str, float]] = []
    t0 = time.perf_counter()
    iters: list[int] = []

    progress = None
    if out is not None:
        out.mkdir(parents=True, exist_ok=True)
        progress = out / f"{variant}_progress.txt"
        progress.write_text(f"# {variant}: t [s], t [yr], newton, wall [s]\n", encoding="utf-8")

    profiles: list[dict[str, Any]] = []
    targets = [y * YEAR for y in PROFILE_YEARS if y * YEAR > fv.t * (1 + 1e-12)]

    def cb(fv_: Any, r: Any) -> None:
        iters.append(r.iterations)
        hist.append(_diagnostics(fv_, p0f, ref) | {"newton": r.iterations})
        if fv_.fmech is not None:  # first accepted step at or after each profile time
            while targets and fv_.t >= targets[0] * (1 - 1e-9):
                profiles.append(_fault_profile(fv_))
                targets.pop(0)
        if progress is not None:  # one line per accepted step, readable while the run goes on
            with progress.open("a", encoding="utf-8") as fh:
                fh.write(
                    f"{fv_.t:.6e} {fv_.t / YEAR:.4f} {r.iterations} "
                    f"{time.perf_counter() - t0:.0f}\n"
                )
        if (
            out is not None
            and checkpoint_every is not None
            and time.perf_counter() - last_ck[0] >= checkpoint_every
        ):
            save_checkpoint(
                fv_, out / f"{variant}_latest.npz", _meta(steps=len(hist), h_next=fv_.h_next)
            )
            # the record so far, so that a run killed without SIGTERM (container restart)
            # can still be joined with its restart (tools/merge_restart_records.py)
            snapshot = {
                "variant": variant, "config": v, "history": hist, "steps": len(hist),
                "newton_max": max(iters) if iters else 0, "seconds": time.perf_counter() - t0,
                "fault_profiles": profiles, "partial": True, "failed": "snapshot",
                "restarted_from": restarted_from,
            }  # fmt: skip
            (out / f"{variant}_latest_record.json").write_text(
                json.dumps(snapshot) + "\n", encoding="utf-8"
            )
            last_ck[0] = time.perf_counter()

    def on_collapse(fv_: Any, h: float) -> None:
        if out is None:
            return
        save_checkpoint(fv_, out / f"{variant}_collapse.npz", _meta(h_next=h, steps=len(hist)))
        raise RuntimeError(
            f"step collapsed below {checkpoint_below:g} s at t = {fv_.t:.9g}: "
            f"state written to {variant}_collapse.npz"
        )

    failure: str | None = None

    def _terminated(signum: int, _frame: Any) -> None:
        # a job time limit (SIGTERM) also leaves a partial record
        raise RuntimeError(f"terminated by signal {signum} at t = {fv.t:g}")

    previous = signal.signal(signal.SIGTERM, _terminated)
    try:
        for t_stop in CASE.get("breakpoints", (CASE["t_inj"], CASE["t_end"])):
            if stop_at is not None and fv.t >= stop_at:
                break
            if fv.t >= t_stop * (1 - 1e-12):
                continue  # a restart beyond this segment
            t_to = t_stop if stop_at is None else min(t_stop, stop_at)
            fv.run(
                t_to,
                1e3 * f,
                callback=cb,
                growth=1.3,
                dt_max=10 * 86400.0 * f,
                collapse_dt=checkpoint_below,
                on_collapse=on_collapse if checkpoint_below is not None else None,
                h0=h_first,
            )
            h_first = None
    except RuntimeError as exc:
        failure = str(exc)
    finally:
        signal.signal(signal.SIGTERM, previous)
    res = {
        "variant": variant,
        "config": v,
        "history": hist,
        "steps": len(hist),
        "newton_max": max(iters) if iters else 0,
        "seconds": time.perf_counter() - t0,
        "h_inj": ref["h_inj"],
        "t_inj_K": ref["t_inj_K"],
        "failed": failure,
        "partial": failure is not None or stop_at is not None,
        "restarted_from": restarted_from,
        "fault_profiles": profiles,
    }
    if out is not None:
        out.mkdir(parents=True, exist_ok=True)
        name = variant if not res["partial"] else f"{variant}_partial"
        (out / f"{name}.json").write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8")
    if failure is not None:
        raise RuntimeError(failure)
    return res


def onset(hist: list[dict[str, float]], thr: float = 1e-6) -> float | None:
    for h in hist:
        if h.get("slip_max", 0.0) > thr:
            return h["t"]
    return None


def delta_p_star(z: float = -1075.0) -> dict[str, float]:
    """P-I1 estimate: Δp* = (σ′_n0 − τ₀/μ)/α_f on the fault at depth z."""
    m = _models()
    p_h = hydrostatic(m)
    c = CASE
    sv = -c["rho_bulk"] * c["g"] * (-z)
    szz = sv + c["biot"] * float(p_h(z))
    sn = -c["k_ratio"] * szz  # (v2: reservoir mid-depth, where the shear is applied)
    tau = c["tau_ratio"] * sn
    return {"sigma_n0": sn, "tau0": tau, "dp_star": (sn - tau / c["mu"]) / c["biot"]}


def analyse(results: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Numerical acceptance and the predictions P-I1 … P-I4 (§4)."""
    out: dict[str, Any] = {}

    def last(r: dict[str, Any], key: str, t: float | None = None) -> float:
        h = r["history"]
        if t is not None:
            h = [x for x in h if x["t"] <= t * (1 + 1e-9)]
        return float(h[-1].get(key, 0.0))

    ref = results.get("I-ref")
    if ref is None:
        return out
    t_s = onset(ref["history"])
    out["onset_ref"] = t_s
    num: dict[str, dict[str, Any]] = {}
    for v in ("I-ref-h", "I-ref-dt"):
        if v in results:
            t_v = onset(results[v]["history"])
            num[v] = {
                "onset": t_v,
                "onset_rel": (abs(t_v - t_s) / t_s) if (t_s and t_v) else None,
                "slip_rel": abs(last(results[v], "slip_max") - last(ref, "slip_max"))
                / max(last(ref, "slip_max"), 1e-300),
            }
    out["numerical"] = num
    ok = [
        d["onset_rel"] is not None and d["onset_rel"] <= 0.10 and d["slip_rel"] <= 0.15
        for d in num.values()
    ]
    out["numerically_converged"] = bool(ok and all(ok)) if num else None
    # substitute measures (post hoc: no run slipped, so §5 cannot be applied)
    sub = {}
    for v in ("I-ref-h", "I-ref-dt"):
        if v in results:
            u0, u1 = (
                last(ref, "co2_above_cap_base_matrix"),
                last(results[v], "co2_above_cap_base_matrix"),
            )
            a0 = max(h["aperture_max"] for h in ref["history"])
            a1 = max(h["aperture_max"] for h in results[v]["history"])
            sub[v] = {"uptake_rel": abs(u1 - u0) / abs(u0), "aperture_rel": abs(a1 - a0) / abs(a0)}
            sub[v]["pass"] = bool(sub[v]["uptake_rel"] <= 0.10 and sub[v]["aperture_rel"] <= 0.10)
    out["substitute_7_8"] = sub
    est = delta_p_star()
    out["P-I1"] = est
    if t_s is not None:
        h_on = next(h for h in ref["history"] if h["t"] >= t_s)
        out["P-I1"]["dp_fault_at_onset"] = h_on["dp_fault_res"]
        out["P-I1"]["ratio"] = h_on["dp_fault_res"] / est["dp_star"]
        out["P-I1"]["holds"] = bool(abs(out["P-I1"]["ratio"] - 1.0) <= 0.3)
    if "I-iso" in results and t_s:
        t_i = onset(results["I-iso"]["history"])
        out["P-I2"] = {"onset_iso": t_i,
                       "rel_change": abs(t_s - t_i) / t_i if t_i else None}  # fmt: skip
    out["P-I3"] = {
        v: {"sg_fault_cap_max": max(h["sg_fault_cap"] for h in r["history"]),
            "co2_above_cap_base_fault": last(r, "co2_above_cap_base_fault"),
            "co2_above_cap_base_matrix": last(r, "co2_above_cap_base_matrix"),
            "brine_above_1000_change": last(r, "brine_above_1000_fault")
            + last(r, "brine_above_1000_matrix") - r["history"][0]["brine_above_1000_fault"]
            - r["history"][0]["brine_above_1000_matrix"]}
        for v, r in results.items()
    }  # fmt: skip
    for v in ("I-L0", "I-L2a"):
        if v in results:
            out.setdefault("P-I4", {})[v] = {
                "slip_max": last(results[v], "slip_max"),
                "rel_to_ref": abs(last(results[v], "slip_max") - last(ref, "slip_max"))
                / max(last(ref, "slip_max"), 1e-300),
            }
    return out


def main(argv: list[str] | None = None) -> int:
    import sys

    argv = list(sys.argv[1:] if argv is None else argv)
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=Path("build") / "stage_i")
    ap.add_argument("--only", default="")
    ap.add_argument("--analyse", action="store_true", help="analyse the saved runs only")
    ap.add_argument("--stop-at", type=float, default=None, help="end time [s] (diagnosis)")
    ap.add_argument(
        "--checkpoint-below",
        type=float,
        default=None,
        help="write the state and stop when the step collapses below this [s]",
    )
    ap.add_argument(
        "--checkpoint-every",
        type=float,
        default=None,
        help="write <variant>_latest.npz every this many wall-clock seconds",
    )
    ap.add_argument("--restart", type=Path, default=None, help="continue from a checkpoint")
    args = ap.parse_args(argv)
    if args.analyse:
        # complete run records only (not partial records or checkpoint indices)
        res = {p.stem: json.loads(p.read_text(encoding="utf-8"))
               for p in sorted(args.out.glob("I-*.json"))
               if not p.stem.endswith(("_partial", "_latest", "_collapse"))}  # fmt: skip
        a = analyse(res)
        (args.out / "analysis.json").write_text(json.dumps(a, indent=1) + "\n", encoding="utf-8")
        print(json.dumps(a, indent=1))
        return 0
    names = [n.strip() for n in args.only.split(",") if n.strip()] or list(VARIANTS)
    for nm in names:
        r = run(
            nm, args.out, args.stop_at, args.checkpoint_below, args.checkpoint_every, args.restart
        )
        print(nm, "steps", r["steps"], "seconds", round(r["seconds"]), "onset", onset(r["history"]),
              flush=True)  # fmt: skip
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
