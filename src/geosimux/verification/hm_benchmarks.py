"""Stage E benchmarks: multiphase hydro-mechanics in 2D and 3D.

MP-E0 Liakopoulos laws vs the OpenGeoSys formulas; MP-E1 Liakopoulos drainage vs OpenGeoSys
TH2M (2D, refinement); MP-E2 the same column in 3D vs 2D; MP-E3 Bishop vs Coussy (reported);
MP-E4 partially saturated consolidation (undrained 0D and drained limits); MP-E5 Terzaghi on
hexahedra; MP-E6 Taylor test in 3D; MP-E7 3D on 1 vs 2 ranks.

Run: ``python -m geosimux.verification.hm_benchmarks [--only MP-E1,...] --out <dir>``.
"""

from __future__ import annotations

import argparse
import itertools
import json
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, cast

import numpy as np

from geosimux.fluids.properties import Constant, IdealGasDensity
from geosimux.multiphase import LiakopoulosLaw
from geosimux.verification.multiphase_benchmarks import _facet_tags

REF_DIR = Path(__file__).resolve().parents[3] / "data" / "references" / "ogs_liakopoulos"
P_ATM = 101325.0

# OpenGeoSys project liakopoulos_TH2M.prj
LIAK = {
    "H": 1.0, "W": 0.1, "phi": 0.2975, "k": 4.5e-13, "rho_l": 1000.0, "mu_l": 1e-3,
    "M_g": 0.028949, "mu_g": 1.8e-5, "T": 300.0, "E": 1.3e6, "nu": 0.4, "rho_s": 2000.0,
    "pc0": 100.0, "g": 9.81,
}  # fmt: skip
OUTPUT_TIMES = (120.0, 300.0, 4800.0, 7200.0)


def ogs_time_steps(t_end: float = 7200.0) -> list[float]:
    """The FixedTimeStepping sequence of the OGS project (the last Δt repeats to t_end)."""
    seq = [1.0] * 5 + [5.0] * 5 + [10.0] * 5 + [40.0] + [50.0] * 3 + [30.0] + [100.0] * 5
    seq += [200.0] * 13
    while sum(seq) < t_end - 1e-9:
        seq.append(200.0)
    return seq


# ============================================================================== MP-E0
def mp_e0() -> dict[str, Any]:
    """`LiakopoulosLaw` vs the OpenGeoSys formulas (MaterialLib/MPL)."""
    law = LiakopoulosLaw()
    sl = np.linspace(0.3, 1.0 - 1e-6, 50)
    a, b = 1.9722e-11, 2.4279
    pc = law.capillary_pressure(sl)[0]
    ref_pc = ((1.0 - sl) / a) ** (1.0 / b)
    back = 1.0 - a * pc**b
    krl = law.relperm_liquid(sl)[0]
    ref_krl = np.maximum(0.0, 1.0 - 2.207 * (1.0 - sl) ** 1.0121)
    se = (sl - 0.2) / 0.8
    krg = law.relperm_gas(sl)[0]
    ref_krg = np.maximum(1e-4, (1.0 - se) ** 2 * (1.0 - se ** (5.0 / 3.0)))

    def rel(x: np.ndarray, ref: np.ndarray) -> float:
        # relative where the reference is non-zero, absolute where it is zero (k_rl = 0 below
        # S_l ≈ 0.54)
        return float(np.max(np.abs(x - ref) / np.where(ref != 0.0, np.abs(ref), 1.0)))

    out: dict[str, Any] = {
        "pc_rel": rel(pc, ref_pc),
        "krl_rel": rel(krl, ref_krl),
        "krg_rel": rel(krg, ref_krg),
        "inverse_rel": float(np.max(np.abs(back - sl) / sl)),
        "S_l_at_pc0": float(1.0 - a * LIAK["pc0"] ** b),
        "criterion": "MP-E0: values ≤ 1e-12 relative; inverse ≤ 1e-10 relative",
    }
    out["passed"] = bool(
        max(out["pc_rel"], out["krl_rel"], out["krg_rel"]) <= 1e-12 and out["inverse_rel"] <= 1e-10
    )
    return out


# ============================================================================== Liakopoulos
def _moduli() -> tuple[float, float]:
    e, nu = LIAK["E"], LIAK["nu"]
    return e / (3.0 * (1.0 - 2.0 * nu)), e / (2.0 * (1.0 + nu))


def liakopoulos_model(
    n: int,
    dim: int = 2,
    effective_pressure: str = "bishop",
    flux_scheme: str = "tpfa",
    ghost: bool = True,
    model: Any = None,
) -> Any:
    """The OpenGeoSys Liakopoulos set-up with the equivalences of §2: a 100 Pa
    compressive top traction for the initial stress, the initial weight ρ̄₀ g as a body force,
    interior mobility on the pressure boundaries."""
    import ufl
    from dolfinx import mesh
    from mpi4py import MPI

    from geosimux.coupling.flow_models.compositional_fv import (
        DisplacementBC,
        FVRegion,
        NewtonSettings,
        PhaseFluid,
        Poromechanics,
        PoroRegion,
        StateBoundary,
        TractionBC,
        TwoPhaseFV,
    )

    c = LIAK
    h, w = c["H"], c["W"]
    gm = mesh.GhostMode.shared_facet if ghost else mesh.GhostMode.none
    kw: dict[str, Any] = {"ghost_mode": gm}
    if flux_scheme == "mpfa" and ghost:
        from geosimux.coupling.flow_models.mpfa import vertex_ghost_partitioner

        kw = {"partitioner": vertex_ghost_partitioner()}
    v = dim - 1  # vertical axis
    if dim == 2:
        msh = mesh.create_rectangle(
            MPI.COMM_WORLD, [[0.0, 0.0], [w, h]], [1, n], mesh.CellType.quadrilateral, **kw
        )
    else:
        msh = mesh.create_box(
            MPI.COMM_WORLD, [[0.0, 0.0, 0.0], [w, w, h]], [1, 1, n], mesh.CellType.hexahedron, **kw
        )
    # one marker per face: with one cell across, a marker "x = 0 or x = w" would also hold for
    # every vertex of the top and bottom facets (corrected after the first 3D trial)
    markers: dict[int, Callable[[Any], Any]] = {
        1: lambda x: np.isclose(x[v], h),
        2: lambda x: np.isclose(x[v], 0.0),
        3: lambda x: np.isclose(x[0], 0.0),
        5: lambda x: np.isclose(x[0], w),
    }
    if dim == 3:
        markers[4] = lambda x: np.isclose(x[1], 0.0)
        markers[6] = lambda x: np.isclose(x[1], w)
    ft = _facet_tags(msh, markers)
    law = LiakopoulosLaw()
    s_g0 = 1.9722e-11 * c["pc0"] ** 2.4279  # S_g at p_c = 100 Pa
    p_l0 = P_ATM - c["pc0"]
    kb, g = _moduli()
    dbc = [DisplacementBC(3, 0), DisplacementBC(5, 0), DisplacementBC(2, v)]
    if dim == 3:
        dbc += [DisplacementBC(4, 1), DisplacementBC(6, 1)]
    # σ(0) = σ₀ − b π₀ = 101325 − (p_g − χ p_c) with χ = S_l(p_c0)
    sig0_total = P_ATM - (P_ATM - (1.0 - s_g0) * c["pc0"])
    top_load = tuple([0.0] * v + [-sig0_total])
    mech = Poromechanics(
        [PoroRegion(kb, g, 1.0, 1e30, solid_density=c["rho_s"], model=model)],
        dbc,
        [TractionBC(1, top_load)],
        effective_pressure=effective_pressure,  # type: ignore[arg-type]
    )
    rho_g0 = P_ATM * c["M_g"] / (8.314462618 * c["T"])
    rho_bar0 = (1.0 - c["phi"]) * c["rho_s"] + c["phi"] * (
        (1.0 - s_g0) * c["rho_l"] + s_g0 * rho_g0
    )
    gvec = [0.0] * dim
    gvec[v] = -c["g"]
    fv = TwoPhaseFV(
        msh,
        [FVRegion([c["k"]] * dim, c["phi"], law, capillarity=True)],
        PhaseFluid(Constant(c["rho_l"]), Constant(c["mu_l"])),
        PhaseFluid(IdealGasDensity(c["M_g"]), Constant(c["mu_g"])),
        facet_tags=ft,
        gravity=gvec,
        temperature=c["T"],
        boundaries=[
            StateBoundary(2, p_l0, s_g0, mobility="interior"),
            StateBoundary(1, p_l0, s_g0, phases=("g",), mobility="interior"),
        ],
        mechanics=mech,
        flux_scheme=flux_scheme,  # type: ignore[arg-type]
        body_force=lambda x, t: ufl.as_vector([rho_bar0 * gc for gc in gvec]),
        # p_c ∝ S_g^0.41: relative saturation chopping. r_floor 1e-6 (default
        # 1e-8): with the OGS floor k_rg ≥ 1e-4 at S_g = 0, gas can leave a gas-free cell, which
        # S_g ≥ 0 cannot balance; the residual stagnates there (1.3e-8 at N = 400, t = 30 s).
        # The resulting gas-mass defect is measured
        newton=NewtonSettings(s_keep=0.1, max_iterations=40, r_floor=1e-6),
    )
    fv.set_initial(p_l0, s_g0)
    cast(Any, fv)._liak = {"s_g0": s_g0, "p_l0": p_l0, "law": law, "v": v}
    return fv


def _uv_at_cells(fv: Any) -> np.ndarray:
    """Vertical displacement at the owned cell centres (P2 interpolated to DG0 points)."""
    from dolfinx import fem

    v = fv._liak["v"]
    f = fem.Function(fv.V0)
    f.interpolate(fem.Expression(fv.u[v], fv.V0.element.interpolation_points))
    return f.x.array[: fv.V0.dofmap.index_map.size_local].copy()


def _profile(fv: Any) -> dict[str, np.ndarray]:
    v = fv._liak["v"]
    cv = fv.cell_values()
    s_l = 1.0 - cv["s_g"]
    pc = fv._liak["law"].capillary_pressure(s_l)[0]
    loc = {
        "y": cv["x"][:, v],
        "p_c": pc,
        "p_g": cv["p_l"] + pc,
        "p_l": cv["p_l"],
        "S_l": s_l,
        "u_y": _uv_at_cells(fv),
    }
    comm = fv.msh.comm
    g = {k: np.concatenate(comm.allgather(a)) for k, a in loc.items()}
    o = np.argsort(g["y"])
    return {k: a[o] for k, a in g.items()}


def ogs_profile(t: float) -> dict[str, np.ndarray]:
    """OpenGeoSys nodal fields along the column at time t (x = 0 nodes). S_l from the nodal
    p_c with the OGS law (the nodal saturation output is extrapolated from integration points)."""
    from geosimux.io.vtu_reader import read_vtu

    d = read_vtu(REF_DIR / f"result_liakopoulos_t_{int(t)}.vtu")
    pts = d["points"]
    sel = np.flatnonzero(np.isclose(pts[:, 0], 0.0))
    o = sel[np.argsort(pts[sel, 1])]
    pd = d["point_data"]
    pc = pd["capillary_pressure"][o]
    return {
        "y": pts[o, 1],
        "p_c": pc,
        "p_g": pd["gas_pressure"][o],
        "p_l": pd["liquid_pressure_interpolated"][o],
        "S_l": np.where(pc > 0.0, np.maximum(0.2, 1.0 - 1.9722e-11 * pc**2.4279), 1.0),
        "u_y": pd["displacement"][o, 1],
    }


def _compare(ours: dict[str, np.ndarray], ref: dict[str, np.ndarray]) -> dict[str, float]:
    """Relative L2 differences at our cell centres (reference interpolated linearly)."""
    out = {}
    transforms = {
        "p_c": lambda a: a,
        "p_atm_minus_p_g": None,
        "one_minus_S_l": None,
        "u_y": lambda a: a,
    }
    for key in transforms:
        if key == "p_atm_minus_p_g":
            a, b = P_ATM - ours["p_g"], P_ATM - np.interp(ours["y"], ref["y"], ref["p_g"])
        elif key == "one_minus_S_l":
            a, b = 1.0 - ours["S_l"], 1.0 - np.interp(ours["y"], ref["y"], ref["S_l"])
        else:
            a, b = ours[key], np.interp(ours["y"], ref["y"], ref[key])
        out[key] = float(np.sqrt(np.sum((a - b) ** 2) / np.sum(b**2)))
        out[key + "_max_abs"] = float(np.max(np.abs(a - b)))
    # extra measure, added after the first comparison: the liquid pressure, relative
    # to its deviation from p_atm. OGS keeps a gas pressure with p_c < 0 in saturated cells,
    # which the (p_l, S_g) formulation cannot represent; p_l is physical in both
    if "p_l" in ours and "p_l" in ref:
        b = np.interp(ours["y"], ref["y"], ref["p_l"])
        out["extra_p_l"] = float(np.sqrt(np.sum((ours["p_l"] - b) ** 2) / np.sum((b - P_ATM) ** 2)))
    return out


def run_liakopoulos(
    n: int,
    dim: int = 2,
    effective_pressure: str = "bishop",
    flux_scheme: str = "tpfa",
    model: Any = None,
) -> dict[str, Any]:
    """Run to 7200 s with the OGS time steps; profiles at the output times."""
    fv = liakopoulos_model(n, dim, effective_pressure, flux_scheme, model=model)
    prof: dict[str, dict[str, np.ndarray]] = {}
    iters, t0 = [], time.perf_counter()
    # absolute mass defect per step [kg per m (2D) or kg (3D)]: |Δm + Δt × outflow|. The gas mass
    # in the column is ~1e-7 at the start, so relative measures are meaningless early on
    prev, defect = fv.masses(), {"l": 0.0, "g": 0.0}
    for dt in ogs_time_steps():
        r = fv.step(dt)
        if not r.converged:
            raise RuntimeError(f"Liakopoulos n = {n}, dim = {dim}, t = {fv.t:g}: {r.reason}")
        m, out = fv.masses(), fv.boundary_outflow()
        for k in defect:
            defect[k] = max(defect[k], abs(m[k] - prev[k] + dt * out.get(k, 0.0)))
        prev = m
        iters.append(r.iterations)
        for tt in OUTPUT_TIMES:
            if abs(fv.t - tt) < 1e-6:
                prof[str(int(tt))] = _profile(fv)
    return {
        "profiles": prof,
        "newton_max": max(iters),
        "newton_mean": float(np.mean(iters)),
        "seconds": time.perf_counter() - t0,
        "mass_defect_abs": defect,
        "final_masses": prev,
        "fv": fv,
    }


def mp_e1(ns: tuple[int, ...] = (100, 200, 400)) -> dict[str, Any]:
    """Liakopoulos drainage (2D) vs OpenGeoSys TH2M; refinement N = 100, 200, 400."""
    runs = {n: run_liakopoulos(n) for n in ns}
    vs_ogs = {
        str(n): {t: _compare(r["profiles"][t], ogs_profile(float(t))) for t in r["profiles"]}
        for n, r in runs.items()
    }
    # self-differences between successive meshes (coarse cell centres, fine interpolated)
    self_diff: dict[str, dict[str, dict[str, float]]] = {}
    for a, b in itertools.pairwise(ns):
        self_diff[f"{a}-{b}"] = {
            t: _compare(runs[a]["profiles"][t], runs[b]["profiles"][t]) for t in runs[a]["profiles"]
        }
    keys = ("p_c", "p_atm_minus_p_g", "one_minus_S_l", "u_y")
    decreasing = all(
        self_diff[f"{ns[i]}-{ns[i + 1]}"][t][k] < self_diff[f"{ns[i - 1]}-{ns[i]}"][t][k]
        for i in range(1, len(ns) - 1)
        for t in self_diff[f"{ns[0]}-{ns[1]}"]
        for k in keys
    )
    finest = vs_ogs[str(ns[-1])]
    worst = {k: max(v[k] for v in finest.values()) for k in keys}
    out = {
        "vs_ogs": vs_ogs,
        "self_differences": self_diff,
        "worst_vs_ogs_finest": worst,
        "self_differences_decrease": bool(decreasing),
        "newton": {str(n): (r["newton_max"], r["newton_mean"]) for n, r in runs.items()},
        "mass_defect_abs": {str(n): r["mass_defect_abs"] for n, r in runs.items()},
        "final_masses": {str(n): r["final_masses"] for n, r in runs.items()},
        "seconds_per_run": {str(n): r["seconds"] for n, r in runs.items()},
        "final_top_settlement": {
            str(n): float(r["profiles"]["7200"]["u_y"][-1]) for n, r in runs.items()
        },
        "ogs_top_settlement": float(ogs_profile(7200.0)["u_y"][-1]),
        "criterion": "MP-E1: (a) self-differences decrease; (b) N = 400 vs OGS ≤ 5 % (relative "
        "L2) for p_c, p_atm − p_g, 1 − S_l, u_y at every output time",
    }
    out["passed"] = bool(decreasing and max(worst.values()) <= 0.05)
    return out


# ============================================================================== MP-E2/E3
def mp_e2(n: int = 100) -> dict[str, Any]:
    """The Liakopoulos column on hexahedra vs the 2D run (a 1D problem)."""
    r2, r3 = run_liakopoulos(n, 2), run_liakopoulos(n, 3)
    diff = {}
    for t in r2["profiles"]:
        a, b = r3["profiles"][t], r2["profiles"][t]
        diff[t] = {
            k: float(np.max(np.abs(a[k] - b[k])) / max(np.max(np.abs(b[k])), 1e-300))
            for k in ("p_c", "p_g", "S_l", "u_y")
        }
    worst = max(max(v.values()) for v in diff.values())
    return {
        "rel_diff": diff,
        "worst": worst,
        "seconds_2d_3d": (r2["seconds"], r3["seconds"]),
        "criterion": "MP-E2: ≤ 1e-8 relative",
        "passed": bool(worst <= 1e-8),
    }


def mp_e3(n: int = 200) -> dict[str, Any]:
    """Bishop vs Coussy equivalent pore pressure in the Liakopoulos column (reported)."""
    rb, rc = (
        run_liakopoulos(n, effective_pressure="bishop"),
        run_liakopoulos(n, effective_pressure="coussy"),
    )
    out: dict[str, Any] = {}
    for t in rb["profiles"]:
        a, b = rb["profiles"][t], rc["profiles"][t]
        out[t] = {
            "top_settlement_bishop": float(a["u_y"][-1]),
            "top_settlement_coussy": float(b["u_y"][-1]),
            "rel_diff_settlement": float(abs(a["u_y"][-1] - b["u_y"][-1]) / abs(a["u_y"][-1])),
            "max_dp_g": float(np.max(np.abs(a["p_g"] - b["p_g"]))),
            "max_dS_l": float(np.max(np.abs(a["S_l"] - b["S_l"]))),
        }
    out["passed"] = True
    out["criterion"] = "MP-E3: reported (sensitivity, R7-9)"
    return out


# ============================================================================== MP-E4
_E4 = {
    "H": 1.0, "W": 0.1, "phi": 0.3, "k": 1e-13, "K": 1e8, "G": 6e7, "s_g0": 0.2,
    "p_l0": 1e6, "T": 300.0, "M_g": 0.028949, "load": 1e5, "mu_l": 1e-3, "mu_g": 1.8e-5,
}  # fmt: skip


def _e4_model(n: int) -> Any:
    from dolfinx import mesh
    from mpi4py import MPI

    from geosimux.coupling.flow_models.compositional_fv import (
        DisplacementBC,
        FVRegion,
        PhaseFluid,
        Poromechanics,
        PoroRegion,
        StateBoundary,
        TractionBC,
        TwoPhaseFV,
    )
    from geosimux.multiphase import BrooksCorey

    c = _E4
    msh = mesh.create_rectangle(
        MPI.COMM_WORLD,
        [[0.0, 0.0], [c["W"], c["H"]]],
        [1, n],
        mesh.CellType.quadrilateral,
        ghost_mode=mesh.GhostMode.shared_facet,
    )
    ft = _facet_tags(msh, {
        1: lambda x: np.isclose(x[1], c["H"]),
        2: lambda x: np.isclose(x[1], 0.0),
        3: lambda x: np.isclose(x[0], 0.0),
        4: lambda x: np.isclose(x[0], c["W"]),
    })  # fmt: skip
    law = BrooksCorey(1e4, 2.0, 0.1, 0.0)
    pc0 = float(law.capillary_pressure(np.array([1.0 - c["s_g0"]]))[0][0])
    fv = TwoPhaseFV(
        msh,
        [FVRegion((c["k"], c["k"]), c["phi"], law)],
        PhaseFluid(Constant(1000.0), Constant(c["mu_l"])),
        PhaseFluid(IdealGasDensity(c["M_g"]), Constant(c["mu_g"])),
        facet_tags=ft,
        temperature=c["T"],
        boundaries=[StateBoundary(1, c["p_l0"], c["s_g0"])],
        mechanics=Poromechanics(
            [PoroRegion(c["K"], c["G"], 1.0, 1e30)],
            [DisplacementBC(3, 0), DisplacementBC(4, 0), DisplacementBC(2, 1)],
            [TractionBC(1, (0.0, -c["load"]))],
            effective_pressure="bishop",
        ),
    )
    fv.set_initial(c["p_l0"], c["s_g0"])
    cast(Any, fv)._e4 = {"law": law, "pc0": pc0}
    return fv


def _e4_undrained_0d(law: Any) -> tuple[float, float, float]:
    """0D undrained response (p_l, S_g, ε_zz) of a closed oedometric cell."""
    from scipy.optimize import root

    c = _E4
    m = c["K"] + 4.0 * c["G"] / 3.0
    r_m = c["M_g"] / (8.314462618 * c["T"])

    def pc(sg: float) -> float:
        return float(law.capillary_pressure(np.array([1.0 - sg]))[0][0])

    pi0 = c["p_l0"] + c["s_g0"] * pc(c["s_g0"])
    gas0 = c["phi"] * c["s_g0"] * (c["p_l0"] + pc(c["s_g0"])) * r_m
    liq0 = c["phi"] * (1.0 - c["s_g0"])

    def f(z: np.ndarray) -> np.ndarray:
        p, sg, eps = c["p_l0"] + z[0] * 1e5, z[1], z[2] * 1e-3
        phi = c["phi"] + eps  # b = 1, 1/N = 0
        pg = p + pc(sg)
        pi = p + sg * pc(sg)
        return np.array([
            (phi * (1.0 - sg) - liq0) / liq0,
            (phi * sg * pg * r_m - gas0) / gas0,
            (m * eps + c["load"] - (pi - pi0)) / c["load"],
        ])  # fmt: skip

    sol = root(f, np.array([0.5, c["s_g0"], -0.5]), tol=1e-14)
    if np.max(np.abs(f(sol.x))) > 1e-12:
        raise RuntimeError("MP-E4: 0D undrained root not converged")
    return c["p_l0"] + sol.x[0] * 1e5, float(sol.x[1]), float(sol.x[2] * 1e-3)


def mp_e4(n: int = 50) -> dict[str, Any]:
    """Partially saturated consolidation: (a) the first step vs the 0D undrained root in the
    lower half; (b) the drained settlement Δσ H/M; (c) conservation per step."""
    from dolfinx import fem

    from geosimux.verification.multiphase_benchmarks import _Balance

    c = _E4
    fv = _e4_model(n)
    m = c["K"] + 4.0 * c["G"] / 3.0
    c_ref = c["k"] / c["mu_l"] * m  # single-phase liquid c_v (upper bound) for the time scale
    t_ref = c["H"] ** 2 / c_ref
    bal = _Balance(fv)
    r = fv.step(1e-6 * t_ref)
    if not r.converged:
        raise RuntimeError(f"MP-E4 first step: {r.reason}")
    bal(fv, r)
    p0d, s0d, e0d = _e4_undrained_0d(fv._e4["law"])
    cv = fv.cell_values()
    lower = cv["x"][:, 1] < 0.5 * c["H"]
    exx = fem.Function(fv.V0)
    exx.interpolate(fem.Expression(fv.u[1].dx(1), fv.V0.element.interpolation_points))
    ezz = exx.x.array[: fv.V0.dofmap.index_map.size_local]
    und: dict[str, Any] = {
        "p_l_rel": float(np.max(np.abs(cv["p_l"][lower] - p0d)) / abs(p0d - c["p_l0"])),
        "S_g_rel": float(np.max(np.abs(cv["s_g"][lower] - s0d)) / s0d),
        "eps_rel": float(np.max(np.abs(ezz[lower] - e0d)) / abs(e0d)),
        "zero_d": {"p_l": p0d, "S_g": s0d, "eps_zz": e0d},
    }
    # to 1e6 t_ref: the trial to 50 t_ref left 6e-5 of the settlement; the last few pascals of
    # excess pressure decay over ≈ 1e4 t_ref (gas storage, low k_rl; revised before the
    # recorded run)
    for dt in np.geomspace(1e-5 * t_ref, 1e6 * t_ref, 100):
        r = fv.step(float(dt))
        if not r.converged:
            raise RuntimeError(f"MP-E4 step at t = {fv.t:g}: {r.reason}")
        bal(fv, r)
    top = float(_uv_top(fv))
    expected = -c["load"] * c["H"] / m
    out: dict[str, Any] = {
        "a_undrained": und,
        "b_drained_settlement": top,
        "b_expected": expected,
        "b_rel": abs(top - expected) / abs(expected),
        "c_conservation": bal.worst,
        "t_end_over_tref": fv.t / t_ref,
        "criterion": "MP-E4: (a) ≤ 1e-4 relative (lower half); (b) ≤ 1e-6; (c) ≤ 1e-10",
    }
    out["passed"] = bool(
        max(und["p_l_rel"], und["S_g_rel"], und["eps_rel"]) <= 1e-4
        and out["b_rel"] <= 1e-6
        and bal.worst <= 1e-10
    )
    return out


def _uv_top(fv: Any) -> float:
    """Vertical displacement at the top centre of a 2D column (P2 evaluated at the top
    facet's mid-node)."""
    from dolfinx import geometry

    msh = fv.msh
    x_top = msh.geometry.x[:, 1].max()
    w = msh.geometry.x[:, 0].max()
    pt = np.array([[0.5 * w, x_top * (1 - 1e-12), 0.0]])
    tree = geometry.bb_tree(msh, msh.topology.dim)
    cand = geometry.compute_collisions_points(tree, pt)
    cells = geometry.compute_colliding_cells(msh, cand, pt)
    val = np.nan
    if len(cells.links(0)) > 0:
        val = float(fv.u.eval(pt, cells.links(0)[:1])[1])
    vals = msh.comm.allgather(val)
    return float(next(v for v in vals if np.isfinite(v)))


# ============================================================================== MP-E5
def _terzaghi_3d(n: int, spd: int) -> dict[str, Any]:
    """Terzaghi on 1 × 1 × n hexahedra with the MP-B5 constants."""
    import math

    from dolfinx import mesh
    from mpi4py import MPI

    from geosimux.coupling.flow_models.compositional_fv import (
        DisplacementBC,
        FVRegion,
        PhaseFluid,
        Poromechanics,
        PoroRegion,
        StateBoundary,
        TractionBC,
        TwoPhaseFV,
    )
    from geosimux.multiphase import BrooksCorey
    from geosimux.verification import analytical as an
    from geosimux.verification.fem_common import _time_grid, poroelastic_properties
    from geosimux.verification.multiphase_benchmarks import _gather_sorted

    props = poroelastic_properties()
    mu = 1e-3
    k = props.mobility * mu
    height, width, load = 10.0, 0.5, 1e6
    msh = mesh.create_box(
        MPI.COMM_WORLD,
        [[0.0, 0.0, 0.0], [width, width, height]],
        [1, 1, n],
        mesh.CellType.hexahedron,
        ghost_mode=mesh.GhostMode.shared_facet,
    )
    ft = _facet_tags(msh, {
        1: lambda x: np.isclose(x[2], height),
        2: lambda x: np.isclose(x[2], 0.0),
        3: lambda x: np.isclose(x[0], 0.0),
        4: lambda x: np.isclose(x[1], 0.0),
        5: lambda x: np.isclose(x[0], width),
        6: lambda x: np.isclose(x[1], width),
    })  # fmt: skip
    mech = Poromechanics(
        [PoroRegion(props.K, props.G, props.alpha, props.M)],
        [
            DisplacementBC(3, 0),
            DisplacementBC(4, 1),
            DisplacementBC(5, 0),
            DisplacementBC(6, 1),
            DisplacementBC(2, 2),
        ],
        [TractionBC(1, (0.0, 0.0, -load))],
    )
    fv = TwoPhaseFV(
        msh,
        [FVRegion((k, k, k), 0.2, BrooksCorey(1e4, 2.0))],
        PhaseFluid(Constant(1000.0), Constant(mu)),
        None,
        facet_tags=ft,
        boundaries=[StateBoundary(1, 0.0, 0.0)],
        mechanics=mech,
    )
    fv.set_initial(0.0, 0.0)
    c_v = props.c_v
    p0 = an.terzaghi_initial_pressure(load, props.alpha, props.M, props.constrained_modulus)
    marks_tv = (0.01, 0.05, 0.2, 0.5, 1.0)
    marks = [tv * height**2 / c_v for tv in marks_tv]
    errors: dict[str, float] = {}
    profiles: dict[str, np.ndarray] = {}
    for t in _time_grid(1e-4 * height**2 / c_v, marks[-1], spd, marks)[1:]:
        r = fv.step(t - fv.t)
        if not r.converged:
            raise RuntimeError(f"MP-E5 step failed at t = {t:g}: {r.reason}")
        for tv, tm in zip(marks_tv, marks, strict=True):
            if math.isclose(t, tm, rel_tol=1e-12):
                z, p = _gather_sorted(fv, "p_l", 2)
                pe = an.terzaghi_pressure(height - z, t, p0, height, c_v)
                errors[str(tv)] = float(np.max(np.abs(p - pe)) / p0)
                profiles[str(tv)] = p
    return {"errors_by_Tv": errors, "max": max(errors.values()), "profiles": profiles}


def mp_e5(n: int = 200, spd: int = 2000) -> dict[str, Any]:
    """Terzaghi on hexahedra vs the analytical series and vs the 2D run (MP-B5 settings)."""
    r3 = _terzaghi_3d(n, spd)
    r2 = _terzaghi_2d_profiles(n, spd)
    d23 = max(float(np.max(np.abs(r3["profiles"][k] - r2[k])) / np.max(np.abs(r2[k]))) for k in r2)
    out = {
        "errors_by_Tv": r3["errors_by_Tv"],
        "max": r3["max"],
        "max_rel_diff_vs_2d": d23,
        "n": n,
        "steps_per_decade": spd,
        "criterion": "MP-E5: ≤ 1e-3 (as MP-B5) and ≤ 1e-8 vs the 2D run",
    }
    out["passed"] = bool(r3["max"] <= 1e-3 and d23 <= 1e-8)
    return out


def _terzaghi_2d_profiles(n: int, spd: int) -> dict[str, np.ndarray]:
    import math

    from geosimux.verification.fem_common import _time_grid
    from geosimux.verification.multiphase_benchmarks import _gather_sorted, _poro_case

    fv, info = _poro_case("terzaghi", n)
    height, c_v = info["H"], info["c_v"]
    marks_tv = (0.01, 0.05, 0.2, 0.5, 1.0)
    marks = [tv * height**2 / c_v for tv in marks_tv]
    out: dict[str, np.ndarray] = {}
    for t in _time_grid(1e-4 * height**2 / c_v, marks[-1], spd, marks)[1:]:
        r = fv.step(t - fv.t)
        if not r.converged:
            raise RuntimeError(f"MP-E5 (2D) step failed at t = {t:g}: {r.reason}")
        for tv, tm in zip(marks_tv, marks, strict=True):
            if math.isclose(t, tm, rel_tol=1e-12):
                out[str(tv)] = _gather_sorted(fv, "p_l", 1)[1]
    return out


# ============================================================================== MP-E6/E7
def _e6_case(
    flux_scheme: str, shear: bool, ghost: bool = True, n_cells: tuple[int, int, int] = (4, 2, 2)
) -> Any:
    """3D two-phase thermal-compositional HM case on hexahedra: two regions, Liakopoulos and
    Brooks–Corey laws, Bishop π, full tensor (MPFA), sheared cells, gravity, state boundary."""
    from dolfinx import mesh
    from mpi4py import MPI

    from geosimux.coupling.flow_models.compositional_fv import (
        DisplacementBC,
        Dissolution,
        FVRegion,
        PhaseFluid,
        Poromechanics,
        PoroRegion,
        StateBoundary,
        TractionBC,
        TwoPhaseFV,
    )
    from geosimux.fluids.properties import FunctionProperty, LinearisedDensity
    from geosimux.multiphase import BrooksCorey
    from geosimux.verification.thermal_benchmarks import _thermal, linear_enthalpy

    kw: dict[str, Any] = {"ghost_mode": mesh.GhostMode.shared_facet}
    if ghost and (flux_scheme == "mpfa" or shear):
        from geosimux.coupling.flow_models.mpfa import vertex_ghost_partitioner

        kw = {"partitioner": vertex_ghost_partitioner()}
    msh = mesh.create_box(
        MPI.COMM_WORLD, [[0, 0, 0], [2.0, 1.0, 1.0]], list(n_cells), mesh.CellType.hexahedron, **kw
    )
    tdim = 3
    nc = msh.topology.index_map(tdim).size_local + msh.topology.index_map(tdim).num_ghosts
    cells = np.arange(nc, dtype=np.int32)
    mid = mesh.compute_midpoints(msh, tdim, cells)
    ct = mesh.meshtags(msh, tdim, cells, np.where(mid[:, 0] < 1.0, 1, 2).astype(np.int32))
    ft = _facet_tags(msh, {
        1: lambda x: np.isclose(x[0], 0.0),
        2: lambda x: np.isclose(x[2], 1.0),
        3: lambda x: np.isclose(x[2], 0.0),
        4: lambda x: np.isclose(x[0], 2.0),
        5: lambda x: np.isclose(x[1], 0.0) | np.isclose(x[1], 1.0),
    })  # fmt: skip
    # shear after the facets and cells are tagged (topological tags); with the y shear the
    # faces y = 0, 1 no longer satisfy a coordinate marker (corrected after the first run of
    # MP-E7, where u_y was unconstrained)
    if shear:
        gx = msh.geometry.x
        wgt = np.where(gx[:, 0] <= 1.0, gx[:, 0], 2.0 - gx[:, 0])
        gx[:, 0] = gx[:, 0] - (gx[:, 2] - 0.5) * 0.577 * wgt
        gx[:, 1] = gx[:, 1] + 0.2 * (gx[:, 2] - 0.5) * wgt
    if flux_scheme == "mpfa":
        a = np.radians(25.0)
        r = np.array([[np.cos(a), 0, -np.sin(a)], [0, 1, 0], [np.sin(a), 0, np.cos(a)]])
        k1 = (r @ np.diag([2e-13, 1e-13, 4e-14]) @ r.T).tolist()
        k2: Any = (r.T @ np.diag([5e-13, 3e-13, 1e-13]) @ r).tolist()
    else:
        k1, k2 = (2e-13, 1e-13, 4e-14), (5e-13, 3e-13, 1e-13)
    regions = [
        FVRegion(k1, 0.25, LiakopoulosLaw(), tag=1),
        FVRegion(k2, 0.3, BrooksCorey(5e3, 2.0, 0.1, 0.05), tag=2),
    ]
    t_dep = FunctionProperty(lambda p, t: 3e-9 * p * (1.0 - 0.01 * (t - 323.15)), "X_eq", "-")
    y_dep = FunctionProperty(lambda p, t: 1e-3 + 2e-11 * p + 4e-5 * (t - 323.15), "Y", "-")
    th = _thermal(
        [(2600.0, 850.0, 2.5), (2400.0, 950.0, 1.8)],
        linear_enthalpy(4180.0, 0.0, 1e-3),
        linear_enthalpy(850.0, 4.0e5, -2e-3),
        linear_enthalpy(1900.0, 2.54e6),
    )
    return TwoPhaseFV(
        msh,
        regions,
        PhaseFluid(LinearisedDensity(1000.0, 2e9, 3e-4, 1e7, 293.15), Constant(1e-3)),
        PhaseFluid(IdealGasDensity(0.044), Constant(2e-5)),
        cell_tags=ct,
        facet_tags=ft,
        gravity=(0.0, 0.0, -9.81),
        temperature=323.15,
        boundaries=[StateBoundary(1, 1.05e7, 0.3), StateBoundary(2, 9.9e6, 0.0, phases=("l",))],
        mechanics=Poromechanics(
            [
                PoroRegion(2e9, 1e9, 0.8, 1e10, thermal_expansion=1e-5),
                PoroRegion(5e8, 3e8, 0.9, 5e9, thermal_expansion=1.5e-5),
            ],
            [DisplacementBC(3, 2), DisplacementBC(4, 0), DisplacementBC(5, 1)],
            [TractionBC(2, (0.0, 0.0, -2e5))],
            effective_pressure="bishop",
        ),
        flux_scheme=flux_scheme,  # type: ignore[arg-type]
        dissolution=Dissolution(t_dep, y_dep, diffusivity=1e-9, x_ref=0.03),
        thermal=th,
    )


def mp_e6() -> dict[str, Any]:
    """Taylor test of the full residual in 3D (p, S, X, T, u)."""
    from geosimux.verification.thermal_benchmarks import _taylor_thermal

    out: dict[str, Any] = {}
    for label, scheme, shear in (("tpfa", "tpfa", False), ("mpfa_sheared", "mpfa", True)):
        fv = _e6_case(scheme, shear)
        out[label] = _taylor_thermal(fv, True)
    out["criterion"] = "MP-E6: remainder order ≥ 1.9 for every block"
    out["passed"] = bool(
        all(
            min(min(o) for o in v["orders"].values()) >= 1.9
            for v in out.values()
            if isinstance(v, dict)
        )
    )
    return out


def e7_dump(path: Path) -> None:
    """MP-E7: three steps of the 3D MPFA sheared case; values sorted by position."""
    from mpi4py import MPI

    # 8 × 4 × 4 cells: on the 4 × 2 × 2 mesh of MP-E6 the partitioner leaves one of two ranks
    # without cells (first run of MP-E7)
    fv = _e6_case("mpfa", True, n_cells=(8, 4, 4))
    fv.set_initial(
        lambda x: 1e7 - 9.81e3 * (x[2] - 0.5),
        0.1,
        0.0,
        lambda x: 330.0 + 5.0 * np.sin(1.1 * x[0]) * np.cos(1.9 * x[2]),
    )
    # Δt = 1e3 s (2e4 s, as in the 2D checks, fails from this non-equilibrium start on the finer
    # mesh; revised before the recorded run)
    fv.newton.max_iterations = 40
    for _ in range(3):
        r = fv.step(1e3)
        if not r.converged:
            raise RuntimeError(f"MP-E7: {r.reason}")
    cv = fv.cell_values()
    comm = MPI.COMM_WORLD
    g = {k: np.concatenate(comm.allgather(v)) for k, v in cv.items()}
    if comm.rank == 0:
        x = g["x"]
        o = np.lexsort((np.round(x[:, 2], 9), np.round(x[:, 1], 9), np.round(x[:, 0], 9)))
        np.savez(path, x=x[o], p_l=g["p_l"][o], s_g=g["s_g"][o], x_l=g["x_l"][o], T=g["T"][o])


def mp_e7(workdir: Path = Path("build") / "hm") -> dict[str, Any]:
    """3D two-phase thermal HM case on 1 vs 2 ranks (subprocesses with mpirun)."""
    import os
    import subprocess
    import sys

    workdir.mkdir(parents=True, exist_ok=True)
    files = {k: workdir / f"e7_{k}.npz" for k in ("np1", "np2")}
    env = dict(os.environ)
    cmd = [sys.executable, "-m", "geosimux.verification.hm_benchmarks", "e7-dump"]
    subprocess.run([*cmd, str(files["np1"])], check=True, env=env)
    subprocess.run(["mpirun", "-n", "2", *cmd, str(files["np2"])], check=True, env=env)
    a, b = np.load(files["np1"]), np.load(files["np2"])
    diff = {
        k: float(np.max(np.abs(a[k] - b[k])) / max(np.max(np.abs(a[k])), 1e-300))
        for k in ("p_l", "s_g", "x_l", "T")
    }
    return {
        "rel_diff": diff,
        "criterion": "MP-E7: ≤ 1e-10 relative",
        "passed": bool(max(diff.values()) <= 1e-10),
    }


# ============================================================================== performance
def perf_e(ns: tuple[int, ...] = (100, 400)) -> dict[str, Any]:
    """R7-11 (reported): 2D and 3D Liakopoulos runs — unknowns, Jacobian nonzeros, wall time
    per Newton iteration (LU)."""
    out: dict[str, Any] = {}
    for dim in (2, 3):
        for n in ns:
            t0 = time.perf_counter()
            r = run_liakopoulos(n, dim)
            fv = r["fv"]
            a = fv.assemble_jacobian()
            info = a.getInfo()
            total_it = r["newton_mean"] * len(ogs_time_steps())
            out[f"{dim}D_N{n}"] = {
                "unknowns": int(a.getSize()[0]),
                "nonzeros": int(info["nz_used"]),
                "seconds": time.perf_counter() - t0,
                "seconds_per_newton_iteration": r["seconds"] / total_it,
            }
    out["passed"] = True
    return out


# ============================================================================== driver
def run_all(only: list[str] | None = None) -> dict[str, Any]:
    runs: dict[str, Callable[[], dict[str, Any]]] = {
        "MP-E0": mp_e0,
        "MP-E1": mp_e1,
        "MP-E2": mp_e2,
        "MP-E3": mp_e3,
        "MP-E4": mp_e4,
        "MP-E5": mp_e5,
        "MP-E6": mp_e6,
        "MP-E7": mp_e7,
        "perf": perf_e,
    }
    names = only if only else [k for k in runs if k != "perf"]
    out = {}
    for nm in names:
        t0 = time.perf_counter()
        out[nm] = runs[nm]()
        out[nm]["seconds"] = time.perf_counter() - t0
    return out


def main(argv: list[str] | None = None) -> int:
    import sys

    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "e7-dump":
        e7_dump(Path(argv[1]))
        return 0
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--only", default="")
    args = ap.parse_args(argv)
    only = [n.strip() for n in args.only.split(",") if n.strip()] or None
    res = run_all(only)
    for k, v in res.items():
        print(k, "passed" if v.get("passed", True) else "FAILED", flush=True)
    if args.out:
        args.out.mkdir(parents=True, exist_ok=True)
        name = "MP-E.json" if not only else "MP-E_" + "_".join(only) + ".json"
        (args.out / name).write_text(
            json.dumps(res, indent=1, ensure_ascii=False, default=_json_default) + "\n",
            encoding="utf-8",
        )
    return 0 if all(v.get("passed", True) for v in res.values()) else 1


def _json_default(o: Any) -> Any:
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, np.generic):
        return o.item()
    return str(o)


if __name__ == "__main__":
    raise SystemExit(main())
