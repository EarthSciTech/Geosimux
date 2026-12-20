"""Benchmarks of the fractured/faulted THM-creep framework (F-00 … F-12).

Criteria were fixed before the first run.
Materials are synthetic. References are closed forms or the NumPy references of
:mod:`geosimux.fractures.references`, which share no code with the UFL residual.
"""

from __future__ import annotations

import itertools
import math
import time
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Any, cast

import numpy as np

from geosimux.verification.benchmarks import BenchmarkResult
from geosimux.verification.fem_common import _comm

if TYPE_CHECKING:
    from geosimux.geometry.structured import GhostMode
    from geosimux.physics.base import FieldName

GHOST: GhostMode = "shared_facet"


# ----------------------------------------------------------------------------- helpers
def _const_normal(n: Sequence[float] | np.ndarray) -> Callable[[np.ndarray], np.ndarray]:
    v = np.asarray(n, dtype=float)
    v = v / np.linalg.norm(v)
    return lambda x: np.tile(v[:, None], (1, x.shape[1]))


def _elastic_material() -> Any:
    from geosimux.verification.thm_benchmarks import _material

    return _material()


def _E_nu(props: Any) -> tuple[float, float]:
    K, G = props.bulk_modulus, props.shear_modulus
    return 9 * K * G / (3 * K + G), (3 * K - 2 * G) / (2 * (3 * K + G))


def _free_values(prob: Any, k: int, name: str = "J") -> tuple[np.ndarray, np.ndarray]:
    """(coordinates, values) of the jump at the free (owned) nodes of interface k."""
    iface = prob.interfaces[k]
    f = prob.collapsed(iface.data["field"])
    V = f.function_space
    n_owned = V.dofmap.index_map.size_local
    x = V.tabulate_dof_coordinates()[:n_owned]
    vals = f.x.array.reshape(-1, V.dofmap.index_map_bs)[:n_owned]
    free = iface.data["mask_v"].reshape(-1, V.dofmap.index_map_bs)[:n_owned, 0]
    return x[free], vals[free]


def _gather(arr: np.ndarray) -> np.ndarray:
    parts = _comm().allgather(np.asarray(arr))
    return np.concatenate(parts, axis=0) if parts else np.asarray(arr)


def _mean_stress(prob: Any) -> np.ndarray:
    """Mean effective stress (3×3) over all integration points (uniform-stress benchmarks)."""
    from geosimux.core.tensors import from_mandel

    sig = []
    for _name, arr in prob.bridge.gather_array("sig").items():
        if arr.size:
            sig.append(arr.reshape(-1, prob.kin.n_mandel))
    local = np.concatenate(sig) if sig else np.zeros((0, prob.kin.n_mandel))
    allv = _gather(local)
    return from_mandel(allv.mean(axis=0)[None], 3)[0]


# ----------------------------------------------------------------------------- F-00
def f00_topology() -> BenchmarkResult:
    """Interface location, sides, normals, areas and tip lines on representative meshes."""
    from geosimux.fractures.geometry import InterfaceSpec, build_interface
    from geosimux.geometry.structured import (
        axis_nodes,
        grid_box,
        hex_jacobian_check,
        tilted_plane_map,
    )

    comm = _comm()
    details: dict[str, Any] = {}
    worst = 0.0
    # (a) horizontal through-going and (b) finite fault in a unit box
    m1 = grid_box(
        comm,
        axis_nodes([0, 0.5, 1], [3, 3]),
        axis_nodes([0, 1], [3]),
        axis_nodes([0, 0.5, 1], [2, 2]),
        ghost_mode=GHOST,
    )
    flat = build_interface(
        m1, InterfaceSpec("flat", lambda x: x[2] - 0.5, _const_normal([0, 0, 1]))
    )
    finite = build_interface(
        m1,
        InterfaceSpec(
            "finite",
            lambda x: x[2] - 0.5,
            _const_normal([0, 0, 1]),
            extent=lambda x: x[0] < 0.5 + 1e-9,
        ),
    )
    details["flat"] = flat.checks
    details["finite"] = finite.checks
    worst = max(worst, abs(flat.checks["area"] - 1.0), abs(finite.checks["area"] - 0.5))
    ok = flat.checks["n_tip_entities"] == 0 and finite.checks["n_tip_entities"] == 3
    # (c) dipping fault (60°), saw-cut map
    slope = math.tan(math.radians(60.0))
    m2 = grid_box(
        comm,
        axis_nodes([0, 1], [4]),
        axis_nodes([0, 0.25], [1]),
        axis_nodes([0, 1.5, 3], [3, 3]),
        mapping=tilted_plane_map(1.5, 0.0, 3.0, slope, 0.5),
        ghost_mode=GHOST,
    )
    n2 = np.array([-slope, 0.0, 1.0]) / math.sqrt(1 + slope**2)
    dip = build_interface(
        m2,
        InterfaceSpec(
            "dip60", lambda x: ((x[2] - 1.5) - slope * (x[0] - 0.5)) * n2[2], _const_normal(n2)
        ),
    )
    details["dip60"] = dip.checks
    area_dip = 0.25 * math.sqrt(1 + slope**2)
    worst = max(worst, abs(dip.checks["area"] - area_dip) / area_dip)
    details["dip60_jacobian"] = hex_jacobian_check(m2)
    ok = ok and details["dip60_jacobian"]["min_jacobian"] > 0.0
    ok = ok and dip.checks["min_normal_alignment"] > 1.0 - 1e-12
    # (d) curved fault z = 0.5 + A sin(πx) (faceted; alignment reported, not required to be 1)
    A = 0.08

    def curved_map(q: np.ndarray) -> np.ndarray:
        out = q.copy()
        w = np.where(q[:, 2] <= 0.5, q[:, 2] / 0.5, (1.0 - q[:, 2]) / 0.5)
        out[:, 2] = q[:, 2] + A * np.sin(math.pi * q[:, 0]) * np.clip(w, 0, 1)
        return out

    m3 = grid_box(
        comm,
        axis_nodes([0, 1], [8]),
        axis_nodes([0, 1], [2]),
        axis_nodes([0, 0.5, 1], [3, 3]),
        mapping=curved_map,
        ghost_mode=GHOST,
    )

    def curved_normal(x: np.ndarray) -> np.ndarray:
        n = np.stack(
            [-A * math.pi * np.cos(math.pi * x[0]), np.zeros(x.shape[1]), np.ones(x.shape[1])]
        )
        return n / np.linalg.norm(n, axis=0)

    curved = build_interface(
        m3,
        InterfaceSpec(
            "curved", lambda x: x[2] - 0.5 - A * np.sin(math.pi * x[0]), curved_normal, tol=1e-9
        ),
    )
    details["curved"] = curved.checks
    ok = ok and curved.checks["n_facets"] == 16
    # (e) two crossing faults (horizontal and vertical) in one mesh: disjoint facet sets
    from geosimux.fractures.geometry import interface_measure_tags

    vert = build_interface(
        m1, InterfaceSpec("vert", lambda x: x[0] - 0.5, _const_normal([1, 0, 0]))
    )
    interface_measure_tags(m1, [flat, vert])
    details["crossing_vertical"] = vert.checks
    ok = ok and vert.checks["n_facets"] == 12
    ok = ok and worst <= 1e-12
    return BenchmarkResult(
        "F-00",
        "Interface topology: flat, finite (tips), dipping, curved and crossing faults",
        "max relative error of planar interface areas",
        worst,
        1e-12,
        bool(ok),
        details,
    )


# ----------------------------------------------------------------------------- F-01
def _patch_problem(dip_deg: float, law: Any, sig: np.ndarray, n_cells: int = 2) -> dict[str, Any]:
    import ufl

    from geosimux.core.tensors import contract42
    from geosimux.coupling.thm_problem import THMProblem, THMSettings
    from geosimux.fractures.geometry import InterfaceSpec, build_interface
    from geosimux.fractures.interface import Interface
    from geosimux.geometry.structured import axis_nodes, boundary_facets, grid_box, tilted_plane_map
    from geosimux.verification.thm_benchmarks import single_region, step

    comm = _comm()
    mat = _elastic_material()
    n = n_cells
    if dip_deg == 0.0:
        slope = 0.0
        msh = grid_box(
            comm,
            axis_nodes([0, 1], [n + 1]),
            axis_nodes([0, 1], [n]),
            axis_nodes([0, 0.5, 1], [n, n]),
            ghost_mode=GHOST,
        )
    else:
        slope = math.tan(math.radians(dip_deg))
        msh = grid_box(
            comm,
            axis_nodes([0, 1], [2 * n]),
            axis_nodes([0, 0.5], [n]),
            axis_nodes([0, 1.5, 3], [2 * n, 2 * n]),
            mapping=tilted_plane_map(1.5, 0.0, 3.0, slope, 0.5),
            ghost_mode=GHOST,
        )
    zf = 0.5 if dip_deg == 0.0 else 1.5
    xc = 0.5
    N = np.array([-slope, 0.0, 1.0]) / math.sqrt(1 + slope**2)

    def phi(x: np.ndarray) -> np.ndarray:
        return ((x[2] - zf) - slope * (x[0] - xc)) * N[2]

    geo = build_interface(msh, InterfaceSpec("f", phi, _const_normal(N)))
    region = single_region(msh, mat)
    prob = THMProblem(
        msh, [region], THMSettings("three_dimensional", fields=("M",)), [Interface(geo, law)]
    )
    eps = contract42(region.properties.compliance(), sig[None])[0]
    bottom = boundary_facets(msh, lambda x: np.isclose(x[2], 0.0))
    allb = boundary_facets(msh, lambda x: np.ones(x.shape[1], dtype=bool))
    prob.boundary("bottom", bottom)
    prob.boundary("rest", np.setdiff1d(allb, bottom))
    for c in range(3):
        prob.add_dirichlet("M", "bottom", lambda x, t, c=c: (eps @ x)[c], component=c)
    prob.add_traction("rest", ufl.dot(ufl.as_matrix(sig.tolist()), ufl.FacetNormal(msh)))
    prob.set_initial_state(stress_free_reference=True)
    out = step(prob, 0.0, 1.0, "F-01")
    return {
        "prob": prob,
        "eps": eps,
        "N": N,
        "phi": phi,
        "geo": geo,
        "newton": out.metrics.newton_iterations,
    }


def f01_patch() -> BenchmarkResult:
    """Uniform compression and shear across a planar elastic interface (horizontal, 60° dip)."""
    from geosimux.fractures.interface import InterfaceLaw

    law = InterfaceLaw(kn=2e11, kt=8e10, friction=10.0)  # stick throughout
    sig = np.array([[-4e6, 0.0, 2e6], [0.0, -3e6, 0.0], [2e6, 0.0, -10e6]])
    details: dict[str, Any] = {}
    worst = 0.0
    for dip in (0.0, 60.0):
        r = _patch_problem(dip, law, sig)
        prob, eps, N, phi = r["prob"], r["eps"], r["N"], r["phi"]
        tN = sig @ N
        sN = -float(tN @ N)
        tau = tN + sN * N
        Jex = -sN / law.kn * N + tau / law.kt
        _, J = _free_values(prob, 0)
        errJ = float(np.max(np.abs(J - Jex), initial=0.0)) / float(np.linalg.norm(Jex))
        uc = prob.collapsed("M")
        V = uc.function_space
        n_owned = V.dofmap.index_map.size_local
        xu = V.tabulate_dof_coordinates()[:n_owned]
        uv = uc.x.array.reshape(-1, 3)[:n_owned]
        side = phi(xu.T)
        hval = np.where(side > 1e-12, 0.5, np.where(side < -1e-12, -0.5, 0.0))
        uex = (eps @ xu.T).T + (hval + 0.5)[:, None] * Jex
        erru = float(np.max(np.abs(uv - uex), initial=0.0)) / float(np.max(np.abs(uex)))
        stress = _mean_stress(prob)
        errs = float(np.max(np.abs(stress - sig))) / float(np.max(np.abs(sig)))
        errJ, erru = _gather_max(errJ), _gather_max(erru)
        details[f"dip_{dip:g}"] = {
            "jump_error": errJ,
            "u_error": erru,
            "mean_stress_error": errs,
            "newton_iterations": r["newton"],
            "checks": r["geo"].checks,
        }
        worst = max(worst, errJ, erru, errs)
    return BenchmarkResult(
        "F-01",
        "Planar elastic interface under uniform compression and shear (horizontal, 60° dip)",
        "max relative error of jump, displacement and stress",
        worst,
        1e-10,
        worst <= 1e-10,
        details,
    )


def _gather_max(v: float) -> float:
    from mpi4py import MPI

    return float(_comm().allreduce(v, op=MPI.MAX))


# ----------------------------------------------------------------------------- F-02
def _strip_load_problem(law: Any | None, n: int = 4) -> Any:
    """Block on a fixed base, horizontal interface at mid-height, strip load on half the top."""
    from geosimux.coupling.thm_problem import THMProblem, THMSettings
    from geosimux.fractures.geometry import InterfaceSpec, build_interface
    from geosimux.fractures.interface import Interface
    from geosimux.geometry.structured import axis_nodes, boundary_facets, grid_box
    from geosimux.verification.thm_benchmarks import single_region, step

    comm = _comm()
    msh = grid_box(
        comm,
        axis_nodes([0, 0.5, 1], [n, n]),
        axis_nodes([0, 0.25], [1]),
        axis_nodes([0, 0.5, 1], [n, n]),
        ghost_mode=GHOST,
    )
    interfaces = []
    if law is not None:
        geo = build_interface(
            msh, InterfaceSpec("f", lambda x: x[2] - 0.5, _const_normal([0, 0, 1]))
        )
        interfaces.append(Interface(geo, law))
    prob = THMProblem(
        msh,
        [single_region(msh, _elastic_material())],
        THMSettings("three_dimensional", fields=("M",)),
        interfaces,
    )
    prob.boundary("bottom", boundary_facets(msh, lambda x: np.isclose(x[2], 0.0)))
    prob.boundary(
        "ys", boundary_facets(msh, lambda x: np.isclose(x[1], 0.0) | np.isclose(x[1], 0.25))
    )
    prob.boundary(
        "strip", boundary_facets(msh, lambda x: np.isclose(x[2], 1.0) & (x[0] <= 0.5 + 1e-9))
    )
    prob.boundary("shear", boundary_facets(msh, lambda x: np.isclose(x[2], 1.0)))
    for c in range(3):
        prob.add_dirichlet("M", "bottom", 0.0, component=c)
    prob.add_dirichlet("M", "ys", 0.0, component=1)
    prob.add_normal_load("strip", 20e6)
    prob.add_traction("shear", [2e6, 0.0, 0.0])
    prob.set_initial_state(stress_free_reference=True)
    step(prob, 0.0, 1.0, "F-02")
    return prob


def _total_displacement_at_nodes(prob: Any) -> tuple[np.ndarray, np.ndarray]:
    """Coordinates and u = u_c + Σ H u_J evaluated on the − side at every owned node."""
    uc = prob.collapsed("M")
    V = uc.function_space
    n_owned = V.dofmap.index_map.size_local
    x = V.tabulate_dof_coordinates()[:n_owned]
    u = uc.x.array.reshape(-1, 3)[:n_owned].copy()
    for iface in prob.interfaces:
        J = prob.collapsed(iface.data["field"]).x.array.reshape(-1, 3)[:n_owned]
        side = iface.geometry.spec.level_set(x.T)
        h = np.where(side > 1e-12, 0.5, -0.5)  # nodes on Γ: − side trace
        u += h[:, None] * J
    return x, u


def _match(x_ref: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Index into ``x`` of the point equal to each point of ``x_ref`` (dof orderings differ)."""
    from scipy.spatial import cKDTree

    dist, idx = cKDTree(x).query(x_ref)
    if dist.size and float(np.max(dist)) > 1e-10:
        raise ValueError("point sets differ")
    return idx


def f02_limits() -> BenchmarkResult:
    """No-fracture limit (k → ∞, first order in 1/k) and zero-slip limit (μ large ≡ elastic)."""
    from geosimux.fractures.interface import InterfaceLaw

    ref = _strip_load_problem(None)
    xr, ur = _total_displacement_at_nodes(ref)
    scale = float(np.max(np.abs(ur)))
    diffs = []
    ks = (1e11, 1e12, 1e13)
    for k in ks:
        prob = _strip_load_problem(InterfaceLaw(kn=k, kt=k, friction=1e6))
        x, u = _total_displacement_at_nodes(prob)
        u = u[_match(xr, x)]
        diffs.append(_gather_max(float(np.max(np.abs(u - ur)))) / scale)
    orders = [math.log10(diffs[i] / diffs[i + 1]) for i in range(len(diffs) - 1)]
    # zero slip: friction 0.9 (no node reaches the bound under this load) vs stick-only law
    a = _strip_load_problem(InterfaceLaw(kn=1e11, kt=1e11, friction=0.9))
    b = _strip_load_problem(InterfaceLaw(kn=1e11, kt=1e11, friction=1e6))
    xa, ua = _total_displacement_at_nodes(a)
    xb, ub = _total_displacement_at_nodes(b)
    ub = ub[_match(xa, xb)]
    zero_slip = _gather_max(float(np.max(np.abs(ua - ub)))) / scale
    max_mode = 0.0
    from dolfinx import fem

    law_a = a._interface_law(a.interfaces[0], restricted=False)
    Vs = a.interfaces[0].data["Vs"]
    mode = fem.Function(Vs)
    mode.interpolate(fem.Expression(law_a.mode, Vs.element.interpolation_points))
    mask = a.interfaces[0].data["mask_s"]
    max_mode = _gather_max(float(np.max(mode.x.array[mask], initial=0.0)))
    ok = all(abs(o - 1.0) <= 0.05 for o in orders) and zero_slip <= 1e-12 and max_mode < 2
    return BenchmarkResult(
        "F-02",
        "Limits: no-fracture (k → ∞) and zero-slip (sub-frictional load ≡ elastic interface)",
        "worst |order − 1| in 1/k",
        max(abs(o - 1.0) for o in orders),
        0.05,
        ok,
        {
            "k": ks,
            "relative_difference_to_continuous": diffs,
            "orders": orders,
            "zero_slip_difference": zero_slip,
            "max_mode_frictional_run": max_mode,
        },
    )


# ----------------------------------------------------------------------------- F-03 / F-04a
SAWCUT = {"Lx": 1.0, "Ly": 0.25, "Lz": 3.0, "zf": 1.5, "xc": 0.5, "dip": 60.0}


def sawcut_problem(
    law: Any,
    n: int,
    region_factory: Callable[[Any], Any] | None = None,
    schedule: dict[str, Any] | None = None,
    temperature: float | None = None,
) -> tuple[Any, dict[str, Any]]:
    """FEM saw-cut sample (F-03): returns (problem, waveforms)."""
    from geosimux.coupling.thm_problem import THMProblem, THMSettings
    from geosimux.fractures.geometry import InterfaceSpec, build_interface
    from geosimux.fractures.interface import Interface
    from geosimux.fractures.references import fault_normal_xz
    from geosimux.geometry.structured import axis_nodes, boundary_facets, grid_box, tilted_plane_map
    from geosimux.verification.thm_benchmarks import single_region

    g = SAWCUT
    comm = _comm()
    slope = math.tan(math.radians(g["dip"]))
    msh = grid_box(
        comm,
        axis_nodes([0, g["Lx"]], [2 * n]),
        axis_nodes([0, g["Ly"]], [1]),
        axis_nodes([0, g["zf"], g["Lz"]], [2 * n, 2 * n]),
        mapping=tilted_plane_map(g["zf"], 0.0, g["Lz"], slope, g["xc"]),
        ghost_mode=GHOST,
    )
    N = fault_normal_xz(slope)
    geo = build_interface(
        msh,
        InterfaceSpec(
            "fault",
            lambda x: ((x[2] - g["zf"]) - slope * (x[0] - g["xc"])) * N[2],
            _const_normal(N),
        ),
    )
    region = (
        region_factory(msh)
        if region_factory is not None
        else single_region(msh, _elastic_material())
    )
    sched = schedule or {}
    settings = THMSettings(
        "three_dimensional",
        fields=("M",),
        inactive_pressure=sched["p"],
        inactive_temperature=temperature,
    )
    prob = THMProblem(msh, [region], settings, [Interface(geo, law)])
    prob.boundary("bottom", boundary_facets(msh, lambda x: np.isclose(x[2], 0.0)))
    prob.boundary("top", boundary_facets(msh, lambda x: np.isclose(x[2], g["Lz"])))
    prob.boundary(
        "ys", boundary_facets(msh, lambda x: np.isclose(x[1], 0.0) | np.isclose(x[1], g["Ly"]))
    )
    prob.boundary(
        "sides", boundary_facets(msh, lambda x: np.isclose(x[0], 0.0) | np.isclose(x[0], g["Lx"]))
    )
    prob.add_dirichlet("M", "bottom", 0.0, component=2)
    prob.add_dirichlet("M", "ys", 0.0, component=1)
    prob.add_point_dirichlet(
        "M",
        lambda x: np.isclose(x[0], 0.0) & np.isclose(x[1], 0.0) & np.isclose(x[2], 0.0),
        0.0,
        component=0,
    )
    prob.add_dirichlet("M", "top", sched["top_uz"], component=2)
    prob.add_normal_load("sides", sched["s3"])
    prob.set_initial_state(stress_free_reference=True, temperature=temperature)
    return prob, {"N": N, "slope": slope, "region": region}


def sawcut_schedule(d_ref: float, s3: float, p_end: float) -> dict[str, Any]:
    """Load path of F-03/F-04a: confine and load, slip, unload, reload, then raise p."""
    from geosimux.loading.waveforms import PiecewiseLinear

    t = (0.0, 1.0, 3.0, 4.0, 5.0, 6.0)
    d = (0.0, 0.5 * d_ref, 1.5 * d_ref, 1.2 * d_ref, 1.6 * d_ref, 1.6 * d_ref)
    return {
        "times": t,
        "top_uz": PiecewiseLinear(t, tuple(-v for v in d)),
        "d": PiecewiseLinear(t, d),
        "s3": PiecewiseLinear(t, (0.0, s3, s3, s3, s3, s3)),
        "p": PiecewiseLinear(t, (0.0, 0.0, 0.0, 0.0, 0.0, p_end)),
    }


def sawcut_compare(
    law: Any,
    n: int,
    substeps: int = 8,
    region_factory: Callable[[Any], Any] | None = None,
    bulk_reference: Any = None,
    temperature: float | None = None,
    schedule: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run the FEM saw-cut and the NumPy reference on identical steps; return histories."""
    from geosimux.fractures.references import ElasticPlaneStrain, SawCutReference

    g = SAWCUT
    mat_props = None
    if schedule is None:
        from geosimux.coupling.materials import properties_from_material

        mat_props = properties_from_material(_elastic_material())
        E, _ = _E_nu(mat_props)
        schedule = sawcut_schedule(d_ref=g["Lz"] * 31.2e6 / E, s3=10e6, p_end=6e6)
    prob, info = sawcut_problem(law, n, region_factory, schedule, temperature)
    props = info["region"].properties
    E, nu = _E_nu(props)
    bulk = bulk_reference if bulk_reference is not None else ElasticPlaneStrain(E, nu)
    ref = SawCutReference(law, bulk, g["Lz"], info["N"], alpha_bulk=props.alpha)
    times = schedule["times"]
    grid = [0.0]
    for a, b in itertools.pairwise(times):
        grid += list(np.linspace(a, b, substeps + 1)[1:])
    hist: dict[str, list[Any]] = {
        k: []
        for k in (
            "t",
            "sigma1_fem",
            "sigma1_ref",
            "J_fem",
            "J_ref",
            "mode_ref",
            "mode_fem",
            "f_rel_ref",
            "gd_ref",
            "kappa_ref",
            "jump_spread",
            "newton",
        )
    }
    t_prev = 0.0
    from dolfinx import fem

    law_expr = prob._interface_law(prob.interfaces[0], restricted=False)
    Vs = prob.interfaces[0].data["Vs"]
    mask = prob.interfaces[0].data["mask_s"]
    # A step whose Newton iteration fails is halved (up to MAX_HALVINGS times) and the halves
    # are applied to the FEM model and to the reference alike, so both still integrate the same
    # steps (amended after the Docker run of 2026-11-01: the first hold step of F-10 diverged
    # under round-off-level perturbations of the load)
    pending = list(reversed(grid[1:]))
    halvings: list[float] = []
    while pending:
        t = pending.pop()
        out = prob.try_step(t_prev, t)
        if not out.converged:
            if (t - t_prev) <= (grid[-1] - grid[0]) * 0.5**MAX_HALVINGS / len(grid) or len(
                halvings
            ) > 64:
                raise RuntimeError(f"saw-cut t={t:g}: step failed: {out.failure_reason}")
            pending += [t, 0.5 * (t_prev + t)]
            halvings.append(float(t))
            continue
        # the step's interface mode, evaluated before the states are committed (after the
        # commit a slipping node sits on the yield surface and its label is round-off)
        mode = fem.Function(Vs)
        mode.interpolate(fem.Expression(law_expr.mode, Vs.element.interpolation_points))
        mode_vals = mode.x.array[mask]
        prob.commit(t)
        r = ref.step(
            schedule["d"].value(t), schedule["s3"].value(t), schedule["p"].value(t), t - t_prev
        )
        _, J = _free_values(prob, 0)
        Jall = _gather(J)
        Jm = Jall.mean(axis=0)
        sig = _mean_stress(prob)
        p = schedule["p"].value(t)
        hist["t"].append(t)
        hist["sigma1_fem"].append(-(sig[2, 2] - props.alpha * p))
        hist["sigma1_ref"].append(r["sigma1"])
        hist["J_fem"].append(Jm)
        hist["J_ref"].append(r["J"])
        hist["mode_ref"].append(r["mode"])
        hist["f_rel_ref"].append(r["f_rel"])
        hist["gd_ref"].append(r["gd"])
        hist["kappa_ref"].append(r["kappa"])
        hist["jump_spread"].append(float(np.max(np.abs(Jall - Jm))))
        hist["newton"].append(out.metrics.newton_iterations)
        lo = -_gather_max(-float(np.min(mode_vals, initial=np.inf)))
        hi = _gather_max(float(np.max(mode_vals, initial=-np.inf)))
        hist["mode_fem"].append(hi if lo == hi else -1.0)  # -1: nodes in different modes
        t_prev = t
    return {"hist": hist, "prob": prob, "halved_steps": halvings}


MAX_HALVINGS = 6
"""Largest number of halvings of one saw-cut step (relative to the average step)."""

ON_YIELD_REL = 1e-8
"""|f_tr| / |c + μσ′_N| below which the reference state is on the yield surface: the stick/slip
label is then round-off (e.g. reloading exactly to a previous peak) and either label is accepted."""


def _modes_agree(hist: dict[str, Any]) -> tuple[bool, int]:
    """(FEM and reference modes agree at every step, number of on-yield-surface steps)."""
    fem_m = np.array(hist["mode_fem"])
    ref_m = np.array(hist["mode_ref"])
    on_yield = (np.abs(np.array(hist["f_rel_ref"])) <= ON_YIELD_REL) & (ref_m != 0)
    agree = (fem_m == ref_m) | (on_yield & np.isin(fem_m, (-1.0, 1.0, 2.0)))
    return bool(np.all(agree)), int(on_yield.sum())


def _sawcut_errors(hist: dict[str, Any]) -> dict[str, float]:
    s_f, s_r = np.array(hist["sigma1_fem"]), np.array(hist["sigma1_ref"])
    J_f, J_r = np.array(hist["J_fem"]), np.array(hist["J_ref"])
    return {
        "sigma1": float(np.max(np.abs(s_f - s_r)) / np.max(np.abs(s_r))),
        "jump": float(np.max(np.abs(J_f - J_r)) / np.max(np.abs(J_r))),
        "jump_spread": float(np.max(hist["jump_spread"]) / np.max(np.abs(J_r))),
    }


def f03_sawcut() -> BenchmarkResult:
    """Saw-cut triaxial sample: confinement, axial loading to frictional slip with dilation,
    unloading, reloading and slip triggered by a rise of pore pressure."""
    from geosimux.fractures.interface import InterfaceLaw

    law = InterfaceLaw(kn=1e11, kt=5e10, friction=0.6, tan_dilation=0.1)
    res = sawcut_compare(law, n=1)
    h = res["hist"]
    err = _sawcut_errors(h)
    modes = np.array(h["mode_ref"])
    first_slip = int(np.argmax(modes == 2)) if np.any(modes == 2) else -1
    modes_match, n_on_yield = _modes_agree(h)
    worst = max(err["sigma1"], err["jump"], err["jump_spread"])
    ok = worst <= 1e-8 and modes_match and first_slip > 0 and np.any(modes == 1)
    return BenchmarkResult(
        "F-03",
        "Saw-cut triaxial sample: Coulomb slip with dilation, unload/reload, "
        "pore-pressure-driven slip",
        "max relative error of σ₁ and jump over all steps",
        worst,
        1e-8,
        bool(ok),
        {
            **err,
            "modes_reference": modes.tolist(),
            "modes_match": modes_match,
            "on_yield_steps": n_on_yield,
            "first_slip_step": first_slip,
            "sigma1_ref_MPa": [v / 1e6 for v in h["sigma1_ref"]],
            "kappa_ref_m": h["kappa_ref"],
            "dilation_ref_m": h["gd_ref"],
            "newton": h["newton"],
        },
    )


def f04_cyclic() -> BenchmarkResult:
    """(a) cyclic axial loading of the saw-cut sample (three cycles with dilation);
    (b) pressurised plane-strain crack (Sneddon) cycled open and closed."""
    from geosimux.coupling.materials import properties_from_material
    from geosimux.fractures.interface import InterfaceLaw
    from geosimux.loading.waveforms import PiecewiseLinear

    law = InterfaceLaw(kn=1e11, kt=5e10, friction=0.6, tan_dilation=0.1, max_dilation_slip=4e-4)
    props = properties_from_material(_elastic_material())
    E, _ = _E_nu(props)
    d_ref = SAWCUT["Lz"] * 31.2e6 / E
    t = tuple(float(i) for i in range(8))
    d = (0.0, 0.5, 1.4, 1.1, 1.6, 1.3, 1.8, 1.8)
    sched = {
        "times": t,
        "top_uz": PiecewiseLinear(t, tuple(-v * d_ref for v in d)),
        "d": PiecewiseLinear(t, tuple(v * d_ref for v in d)),
        "s3": PiecewiseLinear(t, (0.0,) + (10e6,) * 7),
        "p": PiecewiseLinear(t, (0.0,) * 8),
    }
    res = sawcut_compare(law, n=1, schedule=sched)
    err_a = _sawcut_errors(res["hist"])
    modes = np.array(res["hist"]["mode_ref"])
    modes_ok, n_on_yield = _modes_agree(res["hist"])
    a_ok = max(err_a.values()) <= 1e-8 and modes_ok
    b = sneddon_cycle()
    ok = a_ok and b["passed"]
    return BenchmarkResult(
        "F-04",
        "Cyclic loading: saw-cut stick–slip cycles with bounded dilation; "
        "Sneddon crack open/closed cycles",
        "max of (a) relative error and (b) finest Sneddon error / 30 (normalised to the criteria)",
        max(max(err_a.values()) / 1e-8, b["finest_error"] / 3e-2) * 1e-8,
        1e-8,
        bool(ok),
        {
            "a": {
                **err_a,
                "modes": modes.tolist(),
                "modes_fem": res["hist"]["mode_fem"],
                "modes_match": modes_ok,
                "on_yield_steps": n_on_yield,
                "kappa_ref": res["hist"]["kappa_ref"],
                "dilation_ref": res["hist"]["gd_ref"],
            },
            "b": b,
        },
    )


# ----------------------------------------------------------------------------- Sneddon
def _sneddon_problem(n: int, half_length: float = 1.0, size: float = 20.0) -> tuple[Any, Any]:
    from geosimux.coupling.thm_problem import THMProblem, THMSettings
    from geosimux.fractures.geometry import InterfaceSpec, build_interface
    from geosimux.fractures.interface import Interface, InterfaceLaw
    from geosimux.geometry.structured import axis_nodes, boundary_facets, grid_box
    from geosimux.loading.waveforms import PiecewiseLinear
    from geosimux.verification.thm_benchmarks import single_region

    comm = _comm()
    a, W = half_length, size
    # far-field cells graded so that the cells at the crack are about a/n in both x and z
    # (amended after the first run, which graded only by 8 and 4 and left cells ≈ 0.5a tall at
    # the crack: an O(h) under-resolution of the near field)
    xs = axis_nodes([0.0, a, W], [n, n], [1.0, -32.0])
    zs = axis_nodes([-W, 0.0, W], [n, n], [64.0, -64.0])
    msh = grid_box(comm, xs, axis_nodes([0, 0.1], [1]), zs, ghost_mode=GHOST)
    geo = build_interface(
        msh,
        InterfaceSpec(
            "crack", lambda x: x[2], _const_normal([0, 0, 1]), extent=lambda x: x[0] <= a + 1e-9
        ),
    )
    sc = 10e6
    law = InterfaceLaw(kn=1e14, kt=1e14, friction=0.0)
    pf = PiecewiseLinear((0.0, 1.0, 2.0, 3.0), (0.0, 1.5 * sc, 0.5 * sc, 1.5 * sc))
    region = single_region(msh, _elastic_material())
    prob = THMProblem(
        msh,
        [region],
        THMSettings("three_dimensional", fields=("M",)),
        [Interface(geo, law, fluid_pressure=pf)],
    )
    prob.boundary("x0", boundary_facets(msh, lambda x: np.isclose(x[0], 0.0)))
    prob.boundary(
        "ys", boundary_facets(msh, lambda x: np.isclose(x[1], 0.0) | np.isclose(x[1], 0.1))
    )
    prob.boundary(
        "far", boundary_facets(msh, lambda x: np.isclose(x[0], W) | np.isclose(np.abs(x[2]), W))
    )
    prob.add_dirichlet("M", "x0", 0.0, component=0)
    prob.add_dirichlet("M", "ys", 0.0, component=1)
    prob.add_point_dirichlet(
        "M", lambda x: np.isclose(x[0], W) & np.isclose(x[2], 0.0), 0.0, component=2
    )
    prob.add_normal_load("far", sc)
    prob.set_initial_state(stress=np.diag([-sc, -sc, -sc]))
    return prob, {"sc": sc, "E_nu": _E_nu(region.properties), "a": a}


def sneddon_cycle(levels: Sequence[int] = (4, 8, 16)) -> dict[str, Any]:
    from geosimux.fractures.references import sneddon_opening
    from geosimux.verification.thm_benchmarks import step

    errors, closed = [], []
    for n in levels:
        prob, info = _sneddon_problem(n)
        E, nu = info["E_nu"]
        a, sc = info["a"], info["sc"]
        per: dict[str, float] = {}
        for t_prev, t in ((0.0, 1.0), (1.0, 2.0), (2.0, 3.0)):
            step(prob, t_prev, t, f"Sneddon n={n} t={t}")
            x, J = _free_values(prob, 0)
            x, J = _gather(x), _gather(J)
            dp = {1.0: 0.5 * sc, 2.0: -0.5 * sc, 3.0: 0.5 * sc}[t]
            w = J[:, 2]
            if dp > 0:
                w_ex = sneddon_opening(x[:, 0], a, dp, E, nu)
                sel = x[:, 0] <= 0.8 * a
                per[f"t{t:g}"] = float(
                    np.max(np.abs(w[sel] - w_ex[sel]))
                    / sneddon_opening(np.array([0.0]), a, dp, E, nu)[0]
                )
            else:
                w_open = sneddon_opening(np.array([0.0]), a, 0.5 * sc, E, nu)[0]
                per["closed_max_opening_rel"] = float(np.max(w) / w_open)
        errors.append(max(per["t1"], per["t3"]))
        closed.append(per["closed_max_opening_rel"])
    orders = [math.log2(errors[i] / errors[i + 1]) for i in range(len(errors) - 1)]
    passed = (
        errors[-1] <= 3e-2
        and all(e2 < e1 for e1, e2 in itertools.pairwise(errors))
        and max(closed) <= 1e-3
    )
    return {
        "levels": list(levels),
        "errors": errors,
        "orders": orders,
        "closed_max_opening_rel": closed,
        "finest_error": errors[-1],
        "passed": bool(passed),
    }


# ----------------------------------------------------------------------------- F-05 … F-07
def _flow_problem(
    Lx: float,
    Ly: float,
    H: float,
    nx: int,
    nz: int,
    k_matrix: float,
    hyd: Any,
    law: Any,
    z_grading: float = 1.0,
    fields: tuple[FieldName, ...] = ("M", "H"),
    overrides: dict[str, Any] | None = None,
    **settings_kw: Any,
) -> Any:
    """Box [0, Lx]×[0, Ly]×[−H, H] with a conductive horizontal fracture at z = 0."""
    from geosimux.coupling.thm_problem import THMProblem, THMSettings
    from geosimux.fractures.geometry import InterfaceSpec, build_interface
    from geosimux.fractures.interface import Interface
    from geosimux.geometry.structured import axis_nodes, grid_box
    from geosimux.verification.thm_benchmarks import single_region

    comm = _comm()
    zs = axis_nodes([-H, 0.0, H], [nz, nz], [z_grading, -z_grading])
    msh = grid_box(comm, axis_nodes([0, Lx], [nx]), axis_nodes([0, Ly], [1]), zs, ghost_mode=GHOST)
    geo = build_interface(msh, InterfaceSpec("frac", lambda x: x[2], _const_normal([0, 0, 1])))
    region = single_region(
        msh, _elastic_material(), permeability_law="constant", k0=k_matrix, **(overrides or {})
    )
    prob = THMProblem(
        msh,
        [region],
        THMSettings("three_dimensional", fields=fields, **settings_kw),
        [Interface(geo, law, hyd)],
    )
    return prob, region


def _face_flux(prob: Any, dofs_pred: Callable[[np.ndarray], np.ndarray], dt: float) -> float:
    """Outflow through the Dirichlet pressure dofs selected by ``dofs_pred`` (residual reaction)."""
    from dolfinx import fem
    from mpi4py import MPI

    vec = fem.assemble_vector(prob._residual_form)
    vec.scatter_reverse(__import__("dolfinx").la.InsertMode.add)
    sub = prob.subspace("H")
    Vp, _ = sub.collapse()
    dofs = fem.locate_dofs_geometrical((sub, Vp), dofs_pred)[0]
    n_owned = prob.W.dofmap.index_map.size_local * prob.W.dofmap.index_map_bs
    dofs = dofs[dofs < n_owned]
    return -float(_comm().allreduce(float(np.sum(vec.array[dofs])), op=MPI.SUM)) / dt


def f05_fracture_flow() -> BenchmarkResult:
    """Steady flow along a planar fracture plus matrix: Q = (k_m·2H + a_h³/12)·W·Δp/(μ L)."""
    from geosimux.fractures.interface import InterfaceHydraulics, InterfaceLaw
    from geosimux.verification.thm_benchmarks import step

    L, W, H = 10.0, 0.5, 1.0
    k_m, a0, dp = 1e-17, 1e-4, 1e6
    hyd = InterfaceHydraulics(a0=a0, a_res=1e-6, include_heat=False)
    # k_n = 1e21 Pa/m: the aperture change Δp/k_n must be negligible against a₀ for the linear
    # profile (amended after the first run with 1e18, where 3Δp/(k_n a₀) = 3e-8 made the exact
    # coupled profile deviate from linear by 6e-10 > 1e-10)
    law = InterfaceLaw(kn=1e21, kt=1e21, friction=1e6)
    prob, region = _flow_problem(L, W, H, 10, 2, k_m, hyd, law)
    msh = prob.msh
    from geosimux.geometry.structured import boundary_facets

    allb = boundary_facets(msh, lambda x: np.ones(x.shape[1], dtype=bool))
    prob.boundary("all", allb)
    prob.boundary("inlet", boundary_facets(msh, lambda x: np.isclose(x[0], 0.0)))
    prob.boundary("outlet", boundary_facets(msh, lambda x: np.isclose(x[0], L)))
    for c in range(3):
        prob.add_dirichlet("M", "all", 0.0, component=c)
    prob.add_dirichlet("H", "inlet", dp)
    prob.add_dirichlet("H", "outlet", 0.0)
    prob.set_initial_state(stress=np.diag([-10e6] * 3), pressure=0.0)
    dt = 1e12
    step(prob, 0.0, dt, "F-05 step 1")
    step(prob, dt, 2 * dt, "F-05 step 2")
    mu = region.properties.mu_f0
    q_ex = (k_m * 2 * H + a0**3 / 12.0) * W * dp / (mu * L)
    q_out = _face_flux(prob, lambda x: np.isclose(x[0], L), dt)
    q_in = -_face_flux(prob, lambda x: np.isclose(x[0], 0.0), dt)
    err_q = max(abs(q_out - q_ex), abs(q_in - q_ex)) / q_ex
    pf = prob.collapsed("H")
    V = pf.function_space
    n_owned = V.dofmap.index_map.size_local
    xp = V.tabulate_dof_coordinates()[:n_owned]
    err_p = (
        _gather_max(
            float(np.max(np.abs(pf.x.array[:n_owned] - dp * (1 - xp[:, 0] / L)), initial=0.0))
        )
        / dp
    )
    share = a0**3 / 12.0 / (k_m * 2 * H + a0**3 / 12.0)
    ok = err_q <= 1e-6 and err_p <= 1e-10
    return BenchmarkResult(
        "F-05",
        "Steady flow along a planar fracture in a low-permeability matrix (cubic law)",
        "relative error of the inlet/outlet flux",
        err_q,
        1e-6,
        bool(ok),
        {
            "q_exact_m3_s": q_ex,
            "q_out": q_out,
            "q_in": q_in,
            "pressure_error_rel": err_p,
            "fracture_share_of_flux": share,
        },
    )


def _exchange_problem(
    nz: int, kn: float, k_m: float = 1e-17, H: float = 4.0, **settings_kw: Any
) -> tuple[Any, dict[str, Any]]:
    from geosimux.fractures.interface import InterfaceHydraulics, InterfaceLaw
    from geosimux.geometry.structured import boundary_facets

    hyd = InterfaceHydraulics(a0=1e-3, a_res=1e-6, include_heat=False)
    law = InterfaceLaw(kn=kn, kt=kn, friction=1e6)
    prob, region = _flow_problem(1.0, 0.25, H, 2, nz, k_m, hyd, law, z_grading=8.0, **settings_kw)
    msh = prob.msh
    prob.boundary(
        "x", boundary_facets(msh, lambda x: np.isclose(x[0], 0.0) | np.isclose(x[0], 1.0))
    )
    prob.boundary(
        "y", boundary_facets(msh, lambda x: np.isclose(x[1], 0.0) | np.isclose(x[1], 0.25))
    )
    prob.boundary("bottom", boundary_facets(msh, lambda x: np.isclose(x[2], -H)))
    prob.boundary("top", boundary_facets(msh, lambda x: np.isclose(x[2], H)))
    prob.add_dirichlet("M", "x", 0.0, component=0)
    prob.add_dirichlet("M", "y", 0.0, component=1)
    prob.add_dirichlet("M", "bottom", 0.0, component=2)
    sc, p1 = 10e6, 2e6
    prob.add_normal_load("top", sc)
    # fracture fed at both ends (lines z = 0 on the x faces)
    prob.add_point_dirichlet(
        "H", lambda x: np.isclose(x[2], 0.0) & (np.isclose(x[0], 0.0) | np.isclose(x[0], 1.0)), p1
    )
    prob.set_initial_state(stress=np.diag([-sc] * 3), pressure=0.0)
    pr = region.properties
    K, G = pr.bulk_modulus, pr.shear_modulus
    c = k_m / pr.mu_f0 / (pr.storage + pr.alpha**2 / (K + 4.0 * G / 3.0))
    return prob, {"c": c, "p1": p1, "H": H}


def f06_exchange(
    levels: Sequence[tuple[int, int]] = ((8, 20), (16, 40), (32, 80)),
) -> BenchmarkResult:
    """Fracture held at p₁ draining into a poroelastic matrix (1D consolidation normal to Γ)."""
    from scipy.special import erfc

    from geosimux.verification.thm_benchmarks import step

    errs = []
    details: dict[str, Any] = {}
    for nz, nt in levels:
        prob, info = _exchange_problem(nz, kn=1e14)
        c, p1, H = info["c"], info["p1"], info["H"]
        t_end = (H / 4.0) ** 2 / c
        times = np.geomspace(t_end * 1e-3, t_end, nt)
        report = {t_end / 16: None, t_end / 4: None, t_end: None}
        t_prev = 0.0
        worst = 0.0
        grid = np.unique(np.concatenate([times, list(report)]))
        for t in grid:
            step(prob, t_prev, float(t), f"F-06 t={t:.3e}")
            t_prev = float(t)
            if any(math.isclose(t, r, rel_tol=1e-12) for r in report):
                pf = prob.collapsed("H")
                V = pf.function_space
                n_owned = V.dofmap.index_map.size_local
                z = V.tabulate_dof_coordinates()[:n_owned, 2]
                pex = p1 * erfc(np.abs(z) / (2.0 * math.sqrt(c * t)))
                worst = max(
                    worst, _gather_max(float(np.max(np.abs(pf.x.array[:n_owned] - pex)))) / p1
                )
        errs.append(worst)
        details[f"nz={nz},nt={nt}"] = worst
    ok = errs[-1] <= 1e-2 and errs[-1] < errs[0]
    return BenchmarkResult(
        "F-06",
        "Fracture–matrix exchange: fracture at p₁, 1D consolidation of the matrix (erfc)",
        "max |p − p_ex|/p₁ at t_end/16, t_end/4, t_end (finest level)",
        errs[-1],
        1e-2,
        bool(ok),
        {**details, "c_m2_s": info["c"]},
    )


def f07_conservation() -> BenchmarkResult:
    """Fluid balance with a compliant fracture whose aperture changes (fracture storage)."""
    from geosimux.verification.thm_benchmarks import step

    prob, info = _exchange_problem(8, kn=1e10)
    c, H = info["c"], info["H"]
    t_end = (H / 4.0) ** 2 / c
    t_prev = 0.0
    frac_storage = 0.0
    for t in np.geomspace(t_end * 1e-3, t_end, 15):
        step(prob, t_prev, float(t), f"F-07 t={t:.3e}")
        t_prev = float(t)
    cum = prob.cumulative["fluid"]
    terms = [
        abs(cum[k])
        for k in ("storage", "neumann", "dirichlet", "source", "advection", "thermoelastic")
    ]
    largest = max(terms)
    closure = abs(cum["closure"]) / largest
    imbalance = abs(cum["imbalance"]) / largest
    # fracture share of the stored volume
    from dolfinx import fem
    from mpi4py import MPI

    iface = prob.interfaces[0]
    hy = prob._interface_hydraulic_terms(iface)
    import ufl

    gN = ufl.dot(iface.data["J"]("+"), hy["N"])
    frac_storage = float(
        _comm().allreduce(fem.assemble_scalar(fem.form(gN * prob._dS_measure(1))), op=MPI.SUM)
    )
    worst = max(closure, imbalance)
    ok = worst <= 1e-8 and abs(frac_storage) > 1e-3 * abs(cum["storage"])
    return BenchmarkResult(
        "F-07",
        "Fluid-mass conservation with fracture storage and aperture change",
        "cumulative |closure| or |imbalance| / largest cumulative term",
        worst,
        1e-8,
        bool(ok),
        {**{k: float(v) for k, v in cum.items()}, "fracture_opening_volume_m3": frac_storage},
    )


def sawcut_creep_schedule(
    d_hold: float, s3: float, p_end: float, t_hold: float = 2e6, t_end: float = 3.25e6
) -> dict[str, Any]:
    """F-09/F-10 load path [s]: confine and load axially in 2000 s, hold the axial displacement
    (matrix creep relaxes σ₁ with the fault in stick), then raise the pore pressure to p_end."""
    from geosimux.loading.waveforms import PiecewiseLinear

    t = (0.0, 1e3, 2e3, t_hold, t_end)
    d = (0.0, 0.4 * d_hold, d_hold, d_hold, d_hold)
    return {
        "times": t,
        "top_uz": PiecewiseLinear(t, tuple(-v for v in d)),
        "d": PiecewiseLinear(t, d),
        "s3": PiecewiseLinear(t, (0.0, s3, s3, s3, s3)),
        "p": PiecewiseLinear(t, (0.0, 0.0, 0.0, 0.0, p_end)),
    }


def _sawcut_creep(
    benchmark_id: str, material_name: str, p_end: float, title: str
) -> BenchmarkResult:
    """Saw-cut sample with a creeping matrix (shared by F-09 and F-10)."""
    from geosimux.config.loader import load_material
    from geosimux.constitutive.registry import build_model
    from geosimux.coupling.materials import properties_from_material
    from geosimux.fractures.interface import InterfaceLaw
    from geosimux.fractures.references import ModelBulk
    from geosimux.verification.fem_common import REPO_ROOT
    from geosimux.verification.thm_benchmarks import single_region

    material = load_material(REPO_ROOT / "configs" / "materials" / f"{material_name}.yaml")
    props = properties_from_material(material)
    E, _ = _E_nu(props)
    law = InterfaceLaw(kn=1e11, kt=5e10, friction=0.6, tan_dilation=0.1)
    # axial displacement held at 85 % of the elastic slip-onset value of F-03 (scaled by E)
    schedule = sawcut_creep_schedule(d_hold=0.85 * SAWCUT["Lz"] * 31.2e6 / E, s3=10e6, p_end=p_end)
    res = sawcut_compare(
        law,
        n=1,
        region_factory=lambda msh: single_region(msh, material),
        bulk_reference=ModelBulk(build_model(material), props.t_ref),
        temperature=props.t_ref,
        schedule=schedule,
    )
    h = res["hist"]
    err = _sawcut_errors(h)
    modes = np.array(h["mode_ref"])
    modes_match, n_on_yield = _modes_agree(h)
    worst = max(err["sigma1"], err["jump"], err["jump_spread"])
    # the load path must exercise stick, creep relaxation in stick and pore-pressure-driven slip
    hold = (np.array(h["t"]) > 2e3) & (np.array(h["t"]) <= 2e6)
    s1 = np.array(h["sigma1_ref"])
    relaxed = float(s1[np.argmax(hold)] - s1[hold][-1]) if np.any(hold) else 0.0
    exercised = bool(
        np.any(modes[hold] == 1)
        and np.any(modes[~hold & (np.array(h["t"]) > 2e6)] == 2)
        and relaxed > 0
    )
    ok = worst <= 1e-8 and modes_match and exercised
    return BenchmarkResult(
        benchmark_id,
        title,
        "max relative error of σ₁ and jump over all steps",
        worst,
        1e-8,
        bool(ok),
        {
            **err,
            "material": material_name,
            "modes_reference": modes.tolist(),
            "modes_match": modes_match,
            "on_yield_steps": n_on_yield,
            "load_path_exercised": exercised,
            "sigma1_relaxation_during_hold_MPa": relaxed / 1e6,
            "sigma1_ref_MPa": [v / 1e6 for v in h["sigma1_ref"]],
            "kappa_ref_m": h["kappa_ref"],
            "newton": h["newton"],
            "halved_steps": res["halved_steps"],
        },
    )


def f09_sawcut_creep_l1() -> BenchmarkResult:
    """Saw-cut sample, Norton-Perzyna matrix (L1): relaxation in stick, then p-driven slip."""
    return _sawcut_creep(
        "F-09",
        "synthetic_verification",
        5e6,
        "Saw-cut sample with a creeping matrix (L1): relaxation in stick, "
        "pore-pressure-driven slip",
    )


def f10_sawcut_creep_l2a() -> BenchmarkResult:
    """F-09 with the hardening + static-recovery matrix (L2a)."""
    return _sawcut_creep(
        "F-10",
        "synthetic_caprock_L2a",
        7e6,
        "Saw-cut sample with a creep-hardening matrix (L2a): slip, relaxation, re-activation by p",
    )


def f11_viscous_interface(n_steps: int = 10) -> BenchmarkResult:
    """Rate-dependent interface (Perzyna, η > 0) under a constant shear traction above friction.

    Uniform stress (traction on all faces but the bottom, as F-01) with a horizontal interface:
    the backward-Euler return gives f = ηΔλ/Δt in every step, so the slip is exactly
    s(t) = τ/k_t + (τ − c − μσ′_N) t/η for any step sizes (tanψ = 0), and g_N = −σ′_N/k_n.
    """
    import ufl

    from geosimux.core.tensors import contract42
    from geosimux.coupling.thm_problem import THMProblem, THMSettings
    from geosimux.fractures.geometry import InterfaceSpec, build_interface
    from geosimux.fractures.interface import Interface, InterfaceLaw
    from geosimux.geometry.structured import axis_nodes, boundary_facets, grid_box
    from geosimux.verification.thm_benchmarks import single_region, step

    sn, tau, eta = 10e6, 8e6, 2e15
    law = InterfaceLaw(kn=1e11, kt=5e10, friction=0.6, cohesion=0.0, viscosity=eta)
    sig = np.array([[-sn, 0.0, tau], [0.0, -sn, 0.0], [tau, 0.0, -sn]])
    comm = _comm()
    msh = grid_box(
        comm,
        axis_nodes([0, 1], [3]),
        axis_nodes([0, 1], [2]),
        axis_nodes([0, 0.5, 1], [2, 2]),
        ghost_mode=GHOST,
    )
    geo = build_interface(msh, InterfaceSpec("f", lambda x: x[2] - 0.5, _const_normal([0, 0, 1])))
    region = single_region(msh, _elastic_material())
    prob = THMProblem(
        msh, [region], THMSettings("three_dimensional", fields=("M",)), [Interface(geo, law)]
    )
    eps = contract42(region.properties.compliance(), sig[None])[0]
    bottom = boundary_facets(msh, lambda x: np.isclose(x[2], 0.0))
    allb = boundary_facets(msh, lambda x: np.ones(x.shape[1], dtype=bool))
    prob.boundary("bottom", bottom)
    prob.boundary("rest", np.setdiff1d(allb, bottom))
    for c in range(3):
        prob.add_dirichlet("M", "bottom", lambda x, t, c=c: (eps @ x)[c], component=c)
    prob.add_traction("rest", ufl.dot(ufl.as_matrix(sig.tolist()), ufl.FacetNormal(msh)))
    prob.set_initial_state(stress_free_reference=True)
    rate = (tau - law.cohesion - law.friction * sn) / eta
    times = np.geomspace(1e3, 1e6, n_steps)  # uneven steps: the closed form holds for any Δt
    t_prev, errs, rows = 0.0, [], []
    for t in times:
        out = step(prob, t_prev, float(t), f"F-11 t={t:.3e}")
        t_prev = float(t)
        _, J = _free_values(prob, 0)
        Jall = _gather(J)
        s_ex = tau / law.kt + rate * t
        g_ex = -sn / law.kn
        e = (
            max(
                float(np.max(np.abs(Jall[:, 0] - s_ex))),
                float(np.max(np.abs(Jall[:, 2] - g_ex))),
                float(np.max(np.abs(Jall[:, 1]))),
            )
            / s_ex
        )
        errs.append(e)
        rows.append(
            {
                "t": float(t),
                "slip_fem": float(Jall[:, 0].mean()),
                "slip_exact": s_ex,
                "newton": out.metrics.newton_iterations,
            }
        )
    worst = max(errs)
    return BenchmarkResult(
        "F-11",
        "Rate-dependent (Perzyna) interface: constant shear traction above the friction bound",
        "max |J − J_exact| / s_exact over all free nodes and steps",
        worst,
        1e-10,
        bool(worst <= 1e-10),
        {"slip_rate_exact_m_s": rate, "steps": rows},
    )


F12_SECTORS = {  # rigid translations [m] of the four sectors (x < 1 | x > 1) × (z < 1 | z > 1)
    (-1, -1): (0.0, 0.0, 0.0),
    (1, -1): (1.0e-3, 2.0e-4, -3.0e-4),
    (-1, 1): (3.0e-4, -1.0e-4, 1.5e-3),
    (1, 1): (1.6e-3, 4.0e-4, 0.9e-3),
}
"""Chosen so that both faults open everywhere (positive normal jumps) and u_J12 ≠ 0."""


def _crossing_problem(law: Any) -> Any:
    """[0, 2]×[0, 0.5]×[0, 2] with crossing interfaces x = 1 (Γ1) and z = 1 (Γ2)."""
    from geosimux.coupling.thm_problem import THMProblem, THMSettings
    from geosimux.fractures.geometry import InterfaceSpec, build_interface
    from geosimux.fractures.interface import Interface
    from geosimux.geometry.structured import axis_nodes, grid_box
    from geosimux.verification.thm_benchmarks import single_region

    # 4 × 2 × 4 cells per quadrant pair: fine enough that two ranks both own cells and facets of
    # both interfaces (with 2 × 1 × 2 the partitioner left one rank empty)
    msh = grid_box(
        _comm(),
        axis_nodes([0, 1, 2], [4, 4]),
        axis_nodes([0, 0.5], [2]),
        axis_nodes([0, 1, 2], [4, 4]),
        ghost_mode=GHOST,
    )
    g1 = build_interface(msh, InterfaceSpec("f1", lambda x: x[0] - 1.0, _const_normal([1, 0, 0])))
    g2 = build_interface(msh, InterfaceSpec("f2", lambda x: x[2] - 1.0, _const_normal([0, 0, 1])))
    region = single_region(msh, _elastic_material())
    prob = THMProblem(
        msh,
        [region],
        THMSettings("three_dimensional", fields=("M",)),
        [Interface(g1, law), Interface(g2, law)],
    )
    return prob, region


def _pin_sector_points(prob: Any, values: Callable[[np.ndarray], np.ndarray]) -> None:
    """Prescribe u at three non-collinear nodes inside each sector (none on Γ or a junction)."""
    for sx in (-1, 1):
        for sz in (-1, 1):
            cx, cz = 1.0 + 0.5 * sx, 1.0 + 0.5 * sz
            for px, py, pz in (
                (cx - 0.25, 0.0, cz - 0.25),
                (cx + 0.25, 0.0, cz - 0.25),
                (cx - 0.25, 0.5, cz + 0.25),
            ):
                val = values(np.array([px, py, pz]))
                for c in range(3):
                    prob.add_point_dirichlet(
                        "M",
                        lambda x, px=px, py=py, pz=pz: (
                            np.isclose(x[0], px) & np.isclose(x[1], py) & np.isclose(x[2], pz)
                        ),
                        float(val[c]),
                        component=c,
                    )


def _sector_displacements(prob: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Owned nodes (coordinates), sector signs (n, 4: one row per adjacent sector) and the
    total displacement in each sector adjacent to the node: u_c + H1 J1 + H2 J2 + H1 H2 J12."""
    uc = prob.collapsed("M")
    V = uc.function_space
    n = V.dofmap.index_map.size_local
    x = V.tabulate_dof_coordinates()[:n]
    fields = {f: prob.collapsed(f).x.array.reshape(-1, 3)[:n] for f in prob.enriched_fields}
    J1, J2, J12 = fields["J1"], fields["J2"], fields["J1_2"]
    on1, on2 = np.isclose(x[:, 0], 1.0), np.isclose(x[:, 2], 1.0)
    rows_x, rows_s, rows_u = [], [], []
    for sx in (-1, 1):
        for sz in (-1, 1):
            # the node touches sector (sx, sz) if it lies in it or on its boundary
            touch = ((np.sign(x[:, 0] - 1.0) == sx) | on1) & ((np.sign(x[:, 2] - 1.0) == sz) | on2)
            h1, h2 = 0.5 * sx, 0.5 * sz
            u = uc.x.array.reshape(-1, 3)[:n] + h1 * J1 + h2 * J2 + h1 * h2 * J12
            rows_x.append(x[touch])
            rows_s.append(np.tile([sx, sz], (int(touch.sum()), 1)))
            rows_u.append(u[touch])
    return np.vstack(rows_x), np.vstack(rows_s), np.vstack(rows_u)


def f12_junction_and_zones() -> BenchmarkResult:
    """Crossing faults with junction enrichment and fault-zone regions.

    (a) kinematic: four sectors pinned to independent rigid translations, both faults open; the
        exact field (zero stress, piecewise rigid) needs the junction field u_J12;
    (b) closed junction: uniform stress, both faults in stick: u = ε·x + J1 [x > 1] + J2 [z > 1];
    (c) fault core and damage zone (regions by signed distance) with a horizontal interface in the
        core under oedometric loading: top settlement Σ h_i σ/M_i + σ/k_n.
    Run on 1 and 2 ranks for the parallel-equivalence check.
    """
    import ufl

    from geosimux.core.tensors import contract42
    from geosimux.coupling.materials import Region
    from geosimux.coupling.thm_problem import THMProblem, THMSettings
    from geosimux.fractures.geometry import InterfaceSpec, build_interface, fault_zone_cells
    from geosimux.fractures.interface import Interface, InterfaceLaw
    from geosimux.geometry.structured import axis_nodes, boundary_facets, grid_box
    from geosimux.verification.thm_benchmarks import step

    details: dict[str, Any] = {}
    # ---------------------------------------------------------------- (a) kinematic
    law = InterfaceLaw(kn=1e11, kt=1e11, friction=0.6)
    prob, _ = _crossing_problem(law)
    details["junctions"] = [
        {"field": j["field"], "intersection_entities": j["n_entities"]} for j in prob.junctions
    ]

    def sector_value(xp: np.ndarray) -> np.ndarray:
        return np.array(F12_SECTORS[(int(np.sign(xp[0] - 1.0)), int(np.sign(xp[2] - 1.0)))])

    _pin_sector_points(prob, sector_value)
    prob.set_initial_state(stress_free_reference=True)
    out = step(prob, 0.0, 1.0, "F-12a")
    xs, ss, us = _sector_displacements(prob)
    exact = np.array([F12_SECTORS[(int(a), int(b))] for a, b in ss]).reshape(-1, 3)  # empty ranks
    scale = max(np.linalg.norm(v) for v in F12_SECTORS.values())
    err_a = _gather_max(float(np.max(np.abs(us - exact), initial=0.0))) / scale
    j12_exact = (
        np.array(F12_SECTORS[(1, 1)])
        - F12_SECTORS[(1, -1)]
        - F12_SECTORS[(-1, 1)]
        + F12_SECTORS[(-1, -1)]
    )
    details["a"] = {
        "error_rel": err_a,
        "newton": out.metrics.newton_iterations,
        "J12_exact_m": j12_exact.tolist(),
    }
    prob.close()  # collective: release PETSc objects at the same point on every rank ((ix))

    # ---------------------------------------------------------------- (b) closed junction
    sig = np.array([[-8e6, 0.0, 2e6], [0.0, -5e6, 0.0], [2e6, 0.0, -10e6]])
    law_b = InterfaceLaw(kn=1e11, kt=5e10, friction=0.6)
    prob, region = _crossing_problem(law_b)
    eps = contract42(region.properties.compliance(), sig[None])[0]

    def jump_of(N: np.ndarray) -> np.ndarray:
        t = sig @ N
        return (t @ N) / law_b.kn * N + (t - (t @ N) * N) / law_b.kt

    J1, J2 = jump_of(np.array([1.0, 0, 0])), jump_of(np.array([0, 0, 1.0]))

    def u_exact(xp: np.ndarray, sx: float, sz: float) -> np.ndarray:
        return eps @ xp + (sx > 0) * J1 + (sz > 0) * J2

    # rigid modes removed at three nodes inside the (−, −) sector; tractions elsewhere
    msh = prob.msh
    for px, py, pz in ((0.25, 0.0, 0.25), (0.75, 0.0, 0.25), (0.25, 0.5, 0.75)):
        val = eps @ np.array([px, py, pz])
        for c in range(3):
            prob.add_point_dirichlet(
                "M",
                lambda x, px=px, py=py, pz=pz: (
                    np.isclose(x[0], px) & np.isclose(x[1], py) & np.isclose(x[2], pz)
                ),
                float(val[c]),
                component=c,
            )
    prob.boundary("all", boundary_facets(msh, lambda x: np.ones(x.shape[1], dtype=bool)))
    prob.add_traction("all", ufl.dot(ufl.as_matrix(sig.tolist()), ufl.FacetNormal(msh)))
    prob.set_initial_state(stress_free_reference=True)
    out = step(prob, 0.0, 1.0, "F-12b")
    xs, ss, us = _sector_displacements(prob)
    ex = np.array([u_exact(xp, a, b) for xp, (a, b) in zip(xs, ss, strict=True)]).reshape(-1, 3)
    scale_b = _gather_max(float(np.max(np.abs(ex), initial=0.0)))
    err_b = _gather_max(float(np.max(np.abs(us - ex), initial=0.0))) / scale_b
    j12 = prob.collapsed("J1_2").x.array
    details["b"] = {
        "error_rel": err_b,
        "newton": out.metrics.newton_iterations,
        "max_abs_J12_m": _gather_max(float(np.max(np.abs(j12), initial=0.0))),
    }
    prob.close()

    # ---------------------------------------------------------------- (c) fault zones
    w_c, w_d, kn = 0.2, 0.6, 1e11
    zs = axis_nodes([0.0, 0.7, 0.9, 1.0, 1.1, 1.3, 2.0], [3, 1, 1, 1, 1, 3])
    msh = grid_box(
        _comm(), axis_nodes([0, 0.5], [1]), axis_nodes([0, 0.5], [1]), zs, ghost_mode=GHOST
    )
    zones = fault_zone_cells(msh, lambda x: x[2] - 1.0, w_c, w_d)
    base = _elastic_material()
    moduli = {"core": (2e9, 1e9), "damage": (5e9, 3e9), "host": (base.elastic.K_d, base.elastic.G)}
    regions = []
    from geosimux.constitutive.registry import build_model
    from geosimux.coupling.materials import properties_from_material

    for tag, (name, cells) in enumerate(zones.items()):
        K, G = moduli[name]
        mat = base.model_copy(
            update={"elastic": base.elastic.model_copy(update={"K_d": K, "G": G})}
        )
        regions.append(
            Region(name, cells, build_model(mat), properties_from_material(mat), tag=tag)
        )
    geo = build_interface(
        msh, InterfaceSpec("fault", lambda x: x[2] - 1.0, _const_normal([0, 0, 1]))
    )
    prob = THMProblem(
        msh,
        regions,
        THMSettings("three_dimensional", fields=("M",)),
        [Interface(geo, InterfaceLaw(kn=kn, kt=kn, friction=0.6))],
    )
    prob.boundary(
        "x", boundary_facets(msh, lambda x: np.isclose(x[0], 0.0) | np.isclose(x[0], 0.5))
    )
    prob.boundary(
        "y", boundary_facets(msh, lambda x: np.isclose(x[1], 0.0) | np.isclose(x[1], 0.5))
    )
    prob.boundary("bottom", boundary_facets(msh, lambda x: np.isclose(x[2], 0.0)))
    prob.boundary("top", boundary_facets(msh, lambda x: np.isclose(x[2], 2.0)))
    prob.add_dirichlet("M", "x", 0.0, component=0)
    prob.add_dirichlet("M", "y", 0.0, component=1)
    prob.add_dirichlet("M", "bottom", 0.0, component=2)
    sload = 10e6
    prob.add_normal_load("top", sload)
    prob.set_initial_state(stress_free_reference=True)
    out = step(prob, 0.0, 1.0, "F-12c")
    thickness = {"core": w_c, "damage": w_d - w_c, "host": 2.0 - w_d}
    settle = (
        sum(thickness[n] * sload / (moduli[n][0] + 4.0 * moduli[n][1] / 3.0) for n in thickness)
        + sload / kn
    )
    uc = prob.collapsed("M")
    V = uc.function_space
    nown = V.dofmap.index_map.size_local
    x = V.tabulate_dof_coordinates()[:nown]
    top = np.isclose(x[:, 2], 2.0)
    uz = uc.x.array.reshape(-1, 3)[:nown, 2][top]
    err_c = _gather_max(float(np.max(np.abs(uz + settle), initial=0.0))) / settle
    prob.close()
    from dolfinx import mesh as dmesh
    from mpi4py import MPI

    from geosimux.coupling.materials import owned_cells

    vols = {}
    for name, cells in zones.items():
        own = owned_cells(msh, cells)
        vol = float(np.sum(_cell_volumes(msh, own)))
        vols[name] = _comm().allreduce(vol, op=MPI.SUM)
    vol_err = max(abs(vols[n] - thickness[n] * 0.25) for n in thickness) / 0.5
    _ = dmesh
    details["c"] = {
        "settlement_exact_m": settle,
        "error_rel": err_c,
        "zone_volumes_m3": vols,
        "zone_volume_error_rel": vol_err,
        "newton": out.metrics.newton_iterations,
    }
    worst = max(err_a, err_b, err_c, vol_err)
    details["ranks"] = _comm().size
    return BenchmarkResult(
        "F-12",
        "Crossing faults (junction enrichment), fault core and damage zone, parallel equivalence",
        "max relative error of (a) sector translations, (b) uniform-stress field, (c) settlement",
        worst,
        1e-10,
        bool(worst <= 1e-10),
        details,
    )


def _cell_volumes(msh: Any, cells: np.ndarray) -> np.ndarray:
    """Volumes of hexahedral cells (exact for trilinear geometry by 2×2×2 Gauss quadrature)."""
    import ufl
    from dolfinx import fem

    V0 = fem.functionspace(msh, ("DG", 0))
    v = ufl.TestFunction(V0)
    vec = fem.assemble_vector(fem.form(v * ufl.dx(metadata={"quadrature_degree": 2})))
    return vec.array[cells]


def lauwerier_theta(
    x: np.ndarray, t: float, lam: float, kappa: float, rcw: float, q: float, v: float
) -> np.ndarray:
    """Lauwerier (1955) temperature θ = (T − T₀)/(T_in − T₀) along a fracture between two
    semi-infinite conducting half-spaces (no axial conduction):
    θ = erfc(λx / (ρ_w c_w q √(κ(t − x/v)))) for t > x/v, else 0; q is the volumetric flux per
    unit width and v = q/a the fluid velocity (derivation)."""
    from scipy.special import erfc

    x = np.asarray(x, dtype=float)
    lag = t - x / v
    out = np.zeros_like(x)
    ok = lag > 0.0
    out[ok] = erfc(lam * x[ok] / (rcw * q * np.sqrt(kappa * lag[ok])))
    return out


def f08_lauwerier(nx: int = 20, nz: int = 16, n_steps: int = 120) -> BenchmarkResult:
    """Cold water injected along a planar fracture; conduction into the matrix (Lauwerier)."""
    from geosimux.fractures.interface import InterfaceHydraulics, InterfaceLaw
    from geosimux.geometry.structured import boundary_facets
    from geosimux.verification.thm_benchmarks import step

    L, W, H = 10.0, 0.25, 1.5
    a0, dp, dT = 1e-3, 1e4, -20.0
    hyd = InterfaceHydraulics(a0=a0, a_res=1e-6, include_heat=True)
    # stiff contact that never slips: the aperture stays a0 (no TM feedback on transmissivity)
    law = InterfaceLaw(kn=1e21, kt=1e21, friction=1e6)
    # constant properties (no thermal expansion, no thermal pressurisation, constant viscosity),
    # practically impermeable matrix: the reference's assumptions
    prob, region = _flow_problem(
        L,
        W,
        H,
        nx,
        nz,
        1e-20,
        hyd,
        law,
        z_grading=200.0,
        fields=("M", "H", "T"),
        overrides={"beta_s": 0.0, "beta_f": 0.0, "b_mu": 0.0},
    )
    pr = region.properties
    msh = prob.msh
    prob.boundary("all", boundary_facets(msh, lambda x: np.ones(x.shape[1], dtype=bool)))
    prob.boundary("inlet", boundary_facets(msh, lambda x: np.isclose(x[0], 0.0)))
    prob.boundary("outlet", boundary_facets(msh, lambda x: np.isclose(x[0], L)))
    for c in range(3):
        prob.add_dirichlet("M", "all", 0.0, component=c)
    prob.add_dirichlet("H", "inlet", dp)
    prob.add_dirichlet("H", "outlet", 0.0)
    T0 = pr.t_ref
    # injection temperature on the fracture inlet line only (matrix faces insulated)
    prob.add_point_dirichlet("T", lambda x: np.isclose(x[0], 0.0) & np.isclose(x[2], 0.0), T0 + dT)
    prob.set_initial_state(stress=np.diag([-10e6] * 3), pressure=0.0, temperature=T0)

    mu = pr.mu_f0
    q = a0**3 / 12.0 / mu * dp / L
    v = q / a0
    phi = pr.phi0
    rc = (1.0 - phi) * pr.rho_s * pr.c_s + phi * pr.rho_f0 * pr.c_f
    lam = (1.0 - phi) * pr.lambda_s + phi * pr.lambda_f
    kappa = lam / rc
    rcw = pr.rho_f0 * pr.c_f
    t_report = [1e4, 2e4, 4e4]
    x_report = np.array([2.5, 5.0, 7.5])
    grid = np.unique(np.concatenate([np.geomspace(10.0, t_report[-1], n_steps), t_report]))
    Tf = prob.collapsed("T")
    VT = Tf.function_space
    n_owned = VT.dofmap.index_map.size_local
    xT = VT.tabulate_dof_coordinates()[:n_owned]
    rows = []
    t_prev = 0.0
    for t in grid:
        step(prob, t_prev, float(t), f"F-08 t={t:.3e}")
        t_prev = float(t)
        if any(np.isclose(t, tr) for tr in t_report):
            Tf = prob.collapsed("T")
            theta_ref = lauwerier_theta(x_report, float(t), lam, kappa, rcw, q, v)
            for xr, th_ref in zip(x_report, theta_ref, strict=True):
                sel = np.isclose(xT[:, 0], xr) & np.isclose(xT[:, 2], 0.0)
                vals = (Tf.x.array[:n_owned][sel] - T0) / dT
                vmax = _gather_max(float(np.max(vals, initial=-np.inf)))
                vmin = -_gather_max(-float(np.min(vals, initial=np.inf)))
                rows.append(
                    {
                        "t": float(t),
                        "x": float(xr),
                        "theta_fem": 0.5 * (vmax + vmin),
                        "theta_ref": float(th_ref),
                        "spread_y": vmax - vmin,
                    }
                )
    err = max(abs(r["theta_fem"] - r["theta_ref"]) for r in rows)
    cum = prob.cumulative["energy"]
    largest = max(
        abs(cum[k])
        for k in ("storage", "neumann", "dirichlet", "source", "advection", "thermoelastic")
    )
    closure = max(abs(cum["closure"]), abs(cum["imbalance"])) / largest
    ok = err <= 5e-2 and closure <= 1e-8
    return BenchmarkResult(
        "F-08",
        "Lauwerier: cold fluid along a fracture, heat conduction into the matrix (LTE)",
        "max |θ_FEM − θ_Lauwerier| at x = 2.5, 5, 7.5 m and t = 1e4, 2e4, 4e4 s",
        err,
        5e-2,
        bool(ok),
        {
            "points": rows,
            "energy_closure_rel": closure,
            "q_m2_s": q,
            "v_m_s": v,
            "kappa_m2_s": kappa,
            "penetration_depth_at_t_end_m": float(np.sqrt(kappa * t_report[-1])),
            "nx": nx,
            "nz": nz,
            "n_steps": len(grid),
            "energy": {k: float(v_) for k, v_ in cum.items()},
        },
    )


# ----------------------------------------------------------------------------- F-13
def _multi_patch(
    n_faults: int,
    law: Any,
    sig: np.ndarray,
    enrichment: str,
    reduced: bool = True,
    refine: int = 1,
    linear_solver: str = "lu",
) -> dict[str, Any]:
    """Box [0,1]² × [0, n+1] with horizontal faults at z = 1 … n (two cells per unit height,
    so neighbouring supports are disjoint), loaded by the uniform stress ``sig``."""
    import ufl

    from geosimux.core.tensors import contract42
    from geosimux.coupling.thm_problem import THMProblem, THMSettings
    from geosimux.fractures.geometry import InterfaceSpec, build_interface
    from geosimux.fractures.interface import Interface
    from geosimux.geometry.structured import axis_nodes, boundary_facets, grid_box
    from geosimux.verification.thm_benchmarks import single_region, step

    comm = _comm()
    H = float(n_faults + 1)
    msh = grid_box(
        comm,
        axis_nodes([0, 1], [2 * refine]),
        axis_nodes([0, 1], [2 * refine]),
        axis_nodes([float(k) for k in range(n_faults + 2)], [2 * refine] * (n_faults + 1)),
        ghost_mode=GHOST,
    )
    levels = [float(k + 1) for k in range(n_faults)]
    ifaces = [
        Interface(
            build_interface(
                msh, InterfaceSpec(f"f{k + 1}", _horizontal_plane(z), _const_normal([0, 0, 1]))
            ),
            law,
        )
        for k, z in enumerate(levels)
    ]
    region = single_region(msh, _elastic_material())
    settings = THMSettings(
        "three_dimensional",
        fields=("M",),
        enrichment=cast(Any, enrichment),
        reduced_factorisation=reduced,
        linear_solver=cast(Any, linear_solver),
    )
    prob = THMProblem(msh, [region], settings, ifaces)
    eps = contract42(region.properties.compliance(), sig[None])[0]
    bottom = boundary_facets(msh, lambda x: np.isclose(x[2], 0.0))
    allb = boundary_facets(msh, lambda x: np.ones(x.shape[1], dtype=bool))
    prob.boundary("bottom", bottom)
    prob.boundary("rest", np.setdiff1d(allb, bottom))
    for c in range(3):
        prob.add_dirichlet("M", "bottom", lambda x, t, c=c: (eps @ x)[c], component=c)
    prob.add_traction("rest", ufl.dot(ufl.as_matrix(sig.tolist()), ufl.FacetNormal(msh)))
    prob.set_initial_state(stress_free_reference=True)
    out = step(prob, 0.0, 1.0, "F-13")
    return {
        "prob": prob,
        "eps": eps,
        "levels": levels,
        "H": H,
        "newton": out.metrics.newton_iterations,
        "krylov": int(prob._problem.solver.getLinearSolveIterations()),
    }


def _multi_patch_solution(r: dict[str, Any]) -> dict[str, np.ndarray]:
    """Gathered, coordinate-sorted continuous displacement and per-fault jumps."""
    prob = r["prob"]
    uc = prob.collapsed("M")
    V = uc.function_space
    n_owned = V.dofmap.index_map.size_local
    x = _gather(V.tabulate_dof_coordinates()[:n_owned])
    u = _gather(uc.x.array.reshape(-1, 3)[:n_owned])
    order = np.lexsort(np.round(x.T[::-1], 9))
    out = {"x": x[order], "u": u[order]}
    for k in range(len(prob.interfaces)):
        xj, J = _free_values(prob, k)
        xj, J = _gather(xj), _gather(J)
        o = np.lexsort(np.round(xj.T[::-1], 9))
        out[f"x{k}"], out[f"J{k}"] = xj[o], J[o]
    return out


def f13_many_faults(n_faults: int = 6) -> BenchmarkResult:
    """Patch test with many parallel faults in stick: one shared jump field."""
    from geosimux.fractures.interface import InterfaceLaw

    law = InterfaceLaw(kn=2e11, kt=8e10, friction=10.0)  # stick throughout
    sig = np.array([[-4e6, 0.0, 2e6], [0.0, -3e6, 0.0], [2e6, 0.0, -10e6]])
    N = np.array([0.0, 0.0, 1.0])
    tN = sig @ N
    sN = -float(tN @ N)
    Jex = -sN / law.kn * N + (tN + sN * N) / law.kt
    details: dict[str, Any] = {"n_faults": n_faults, "ranks": _comm().size}
    sols = {}
    worst = 0.0
    for layout in ("coloured", "per_fault"):
        r = _multi_patch(n_faults, law, sig, layout)
        prob = r["prob"]
        sol = _multi_patch_solution(r)
        sols[layout] = sol
        x = sol["x"]
        above = np.zeros(len(x))
        for z in r["levels"]:
            above += np.where(x[:, 2] > z + 1e-12, 1.0, np.where(x[:, 2] > z - 1e-12, 0.5, 0.0))
        uex = (r["eps"] @ x.T).T + above[:, None] * Jex
        erru = float(np.max(np.abs(sol["u"] - uex))) / float(np.max(np.abs(uex)))
        errJ = max(
            float(np.max(np.abs(sol[f"J{k}"] - Jex), initial=0.0)) for k in range(n_faults)
        ) / float(np.linalg.norm(Jex))
        n_free = [len(sol[f"J{k}"]) for k in range(n_faults)]
        details[layout] = {
            "u_error": erru,
            "jump_error": errJ,
            "jump_fields": list(prob.jump_fields),
            "colours": list(prob.colours),
            "n_dofs": int(prob.W.dofmap.index_map.size_global * prob.W.dofmap.index_map_bs),
            "n_active_dofs": int(getattr(prob, "n_active_dofs", -1)),
            "free_jump_nodes_per_fault": n_free,
            "newton_iterations": r["newton"],
        }
        worst = max(worst, erru, errJ)
        prob.close()
    c, p = sols["coloured"], sols["per_fault"]
    scale = float(np.max(np.abs(p["u"])))
    diff = float(np.max(np.abs(c["u"] - p["u"]))) / scale
    for k in range(n_faults):
        diff = max(diff, float(np.max(np.abs(c[f"J{k}"] - p[f"J{k}"]), initial=0.0)) / scale)
    details["coloured_vs_per_fault"] = diff
    # probe values for the 2-rank comparison: total displacement at the top corners
    top = c["x"][:, 2] > r["H"] - 1e-12
    details["top_displacement"] = c["u"][top].tolist()
    details["jump_f1"] = c["J0"].tolist()
    one_field = details["coloured"]["jump_fields"] == ["J1"]
    details["one_colour_field"] = bool(one_field)
    worst = max(worst, diff)
    return BenchmarkResult(
        "F-13",
        f"{n_faults} parallel faults in stick (patch test): one shared jump field",
        "max relative error of displacement and jumps, and coloured vs per-fault difference",
        worst,
        1e-10,
        bool(worst <= 1e-10 and one_field),
        details,
    )


# ----------------------------------------------------------------------------- F-14 … F-16
T_BLOCKS = {  # rigid translations [m] of the blocks A (z < ½), B (branch − side), C (+ side)
    "A": (1.0e-3, 2.0e-4, -2.0e-3),
    "B": (0.0, 5.0e-4, 1.0e-3),
    "C": (3.0e-3, -3.0e-4, 2.0e-3),
}
"""Chosen so that both faults open (positive normal jumps on Γ_k under B and C, and on Γ_l)."""


def _abutting_problem(
    dip_deg: float,
    law_main: Any,
    law_branch: Any | None,
    abutting: str = "enriched",
    n: int = 8,
) -> dict[str, Any]:
    """[0,1]×[0,¼]×[0,1]: main fault z = ½ through the box; branch above it through (½, ·, ½),
    vertical (dip 90°) or dipping (mapped grid). ``law_branch=None``: no branch."""
    from geosimux.coupling.thm_problem import THMProblem, THMSettings
    from geosimux.fractures.geometry import InterfaceSpec, build_interface
    from geosimux.fractures.interface import Interface
    from geosimux.geometry.structured import axis_nodes, dipping_plane_map, grid_box
    from geosimux.verification.thm_benchmarks import single_region

    mapping = None if dip_deg == 90.0 else dipping_plane_map(0.5, 0.5, dip_deg, 0.0, 1.0)
    msh = grid_box(
        _comm(),
        axis_nodes([0, 0.5, 1], [n // 2, n // 2]),
        axis_nodes([0, 0.25], [2]),
        axis_nodes([0, 0.5, 1], [n // 2, n // 2]),
        mapping=mapping,
        ghost_mode=GHOST,
    )
    cot = 0.0 if dip_deg == 90.0 else 1.0 / math.tan(math.radians(dip_deg))
    nb = np.array([1.0, 0.0, cot]) / math.hypot(1.0, cot)

    def phi_b(x: np.ndarray) -> np.ndarray:
        return ((x[0] - 0.5) + cot * (x[2] - 0.5)) / math.hypot(1.0, cot)

    gk = build_interface(msh, InterfaceSpec("main", lambda x: x[2] - 0.5, _const_normal([0, 0, 1])))
    ifaces = [Interface(gk, law_main)]
    if law_branch is not None:
        gb = build_interface(
            msh,
            InterfaceSpec("branch", phi_b, _const_normal(nb), extent=lambda x: x[2] >= 0.5 - 1e-9),
        )
        ifaces.append(Interface(gb, law_branch))
    region = single_region(msh, _elastic_material())
    prob = THMProblem(
        msh,
        [region],
        THMSettings("three_dimensional", fields=("M",), abutting=cast(Any, abutting)),
        ifaces,
    )
    return {"prob": prob, "region": region, "phi_b": phi_b, "mapping": mapping, "n": n}


def _block_of(x: np.ndarray, phi_b: Callable[[np.ndarray], np.ndarray]) -> np.ndarray:
    """Blocks a node touches: rows (node index, block) for A, B, C (nodes on Γ touch two or
    three blocks)."""
    z = x[:, 2] - 0.5
    pb = phi_b(x.T)
    tol = 1e-9
    rows: list[tuple[int, str]] = []
    for name, sel in (
        ("A", z <= tol),
        ("B", (z >= -tol) & (pb <= tol)),
        ("C", (z >= -tol) & (pb >= -tol)),
    ):
        rows.extend((int(i), name) for i in np.flatnonzero(sel))
    out = np.empty((len(rows), 2), dtype=object)
    for r, (i, name) in enumerate(rows):
        out[r] = (i, name)
    return out


def _block_displacements(prob: Any, phi_b: Callable[[np.ndarray], np.ndarray]) -> tuple:
    """Total displacement of every owned node in every block it touches:
    A: u_c − ½u_Jk; B: u_c + ½u_Jk − ½u_Jl; C: u_c + ½u_Jk + ½u_Jl (main normal +z, so B/C
    are on its + side)."""
    uc = prob.collapsed("M")
    V = uc.function_space
    n = V.dofmap.index_map.size_local
    x = V.tabulate_dof_coordinates()[:n]
    u = uc.x.array.reshape(-1, 3)[:n]
    Jk = prob.collapsed(prob.interfaces[0].data["field"]).x.array.reshape(-1, 3)[:n]
    Jl = prob.collapsed(prob.interfaces[1].data["field"]).x.array.reshape(-1, 3)[:n]
    coeff = {"A": (-0.5, 0.0), "B": (0.5, -0.5), "C": (0.5, 0.5)}
    rows = _block_of(x, phi_b)
    idx = rows[:, 0].astype(int) if len(rows) else np.zeros(0, int)
    names = rows[:, 1] if len(rows) else np.zeros(0, object)
    hk = np.array([coeff[b][0] for b in names])
    el = np.array([coeff[b][1] for b in names])
    tot = u[idx] + hk[:, None] * Jk[idx] + el[:, None] * Jl[idx] if len(idx) else np.zeros((0, 3))
    return x[idx], names, tot


def _pin_blocks(prob: Any, mapping: Any, n: int) -> None:
    """Three non-collinear grid nodes inside each block (none on Γ), pinned to its translation."""
    h = 1.0 / n
    grid_pts = {
        "A": [(2 * h, 0.0, 2 * h), (1 - 2 * h, 0.0, 2 * h), (2 * h, 0.25, h)],
        "B": [(h, 0.0, 0.5 + 2 * h), (h, 0.0, 1 - h), (2 * h, 0.25, 0.5 + 2 * h)],
        "C": [(1 - h, 0.0, 0.5 + 2 * h), (1 - h, 0.0, 1 - h), (1 - 2 * h, 0.25, 0.5 + 2 * h)],
    }
    for block, pts in grid_pts.items():
        val = T_BLOCKS[block]
        for q in pts:
            p = np.array(q, dtype=float)
            if mapping is not None:
                p = mapping(p[None, :])[0]
            for c in range(3):
                prob.add_point_dirichlet(
                    "M",
                    lambda x, p=p: (
                        np.isclose(x[0], p[0]) & np.isclose(x[1], p[1]) & np.isclose(x[2], p[2])
                    ),
                    float(val[c]),
                    component=c,
                )


def _rigid_blocks_error(dip_deg: float, abutting: str = "enriched") -> dict[str, Any]:
    from geosimux.fractures.interface import InterfaceLaw
    from geosimux.verification.thm_benchmarks import step

    law = InterfaceLaw(kn=1e11, kt=1e11, friction=0.6)
    r = _abutting_problem(dip_deg, law, law, abutting=abutting)
    prob = r["prob"]
    _pin_blocks(prob, r["mapping"], r["n"])
    prob.set_initial_state(stress_free_reference=True)
    try:
        out = step(prob, 0.0, 1.0, f"abutting {dip_deg:g}° {abutting}")
        newton = out.metrics.newton_iterations
        _, names, tot = _block_displacements(prob, r["phi_b"])
        exact = np.array([T_BLOCKS[b] for b in names]).reshape(-1, 3)
        scale = max(np.linalg.norm(v) for v in T_BLOCKS.values())
        err = _gather_max(float(np.max(np.abs(tot - exact), initial=0.0))) / scale
        _, Jl = _free_values(prob, 1)
        Jl_exact = np.array(T_BLOCKS["C"]) - np.array(T_BLOCKS["B"])
        err_jl = _gather_max(float(np.max(np.abs(Jl - Jl_exact), initial=0.0))) / scale
        result: dict[str, Any] = {
            "error_rel": max(err, err_jl),
            "block_error": err,
            "branch_jump_error": err_jl,
        }
        result["newton"] = newton
    except RuntimeError as exc:  # a failed solve is a failed check, recorded as such
        result = {"error_rel": float("inf"), "failure": str(exc)}
    result["abutments"] = [
        {"main": a["main"], "branch": a["branch"], "side": a["side"], "entities": a["n_entities"]}
        for a in prob.abutments
    ]
    result["colours"] = list(prob.colours)
    result["ranks"] = _comm().size
    prob.close()
    return result


def f14_t_junction() -> BenchmarkResult:
    """T-junction (vertical branch ending on a horizontal fault): three rigid blocks."""
    details: dict[str, Any] = {
        "enriched": _rigid_blocks_error(90.0),
        "tip": _rigid_blocks_error(90.0, "tip"),
    }
    err = details["enriched"]["error_rel"]
    control = details["tip"]["error_rel"]
    details["negative_control_fails"] = bool(control > 1e-3)
    return BenchmarkResult(
        "F-14",
        "T-junction: branch ending on a fault, three independent rigid blocks",
        "max relative error of block displacements and branch jump",
        err,
        1e-10,
        bool(err <= 1e-10 and control > 1e-3),
        details,
    )


def f15_y_junction() -> BenchmarkResult:
    """Y-junction (branch dipping 60° ending on a horizontal fault): three rigid blocks."""
    details = _rigid_blocks_error(60.0)
    err = details["error_rel"]
    return BenchmarkResult(
        "F-15",
        "Y-junction: branch dipping 60° ending on a fault, three independent rigid blocks",
        "max relative error of block displacements and branch jump",
        err,
        1e-10,
        bool(err <= 1e-10),
        details,
    )


def f16_stiff_branch(kappas: Sequence[float] = (1.0, 10.0, 100.0, 1000.0)) -> BenchmarkResult:
    """T-junction in stick under uniform stress; branch stiffness κ·k_ref → ∞ converges to the
    model without the branch, with the difference ∝ 1/κ."""
    import ufl

    from geosimux.core.tensors import contract42
    from geosimux.fractures.interface import InterfaceLaw
    from geosimux.geometry.structured import boundary_facets
    from geosimux.verification.thm_benchmarks import step

    sig = np.array([[-6e6, 0.0, 2e6], [0.0, -4e6, 0.0], [2e6, 0.0, -10e6]])
    k_main = InterfaceLaw(kn=1e11, kt=5e10, friction=10.0)  # stick

    def solve(law_b: Any | None) -> tuple[np.ndarray, np.ndarray]:
        r = _abutting_problem(90.0, k_main, law_b)
        prob, region = r["prob"], r["region"]
        msh = prob.msh
        eps = contract42(region.properties.compliance(), sig[None])[0]
        bottom = boundary_facets(msh, lambda x: np.isclose(x[2], 0.0))
        allb = boundary_facets(msh, lambda x: np.ones(x.shape[1], dtype=bool))
        prob.boundary("bottom", bottom)
        prob.boundary("rest", np.setdiff1d(allb, bottom))
        for c in range(3):
            prob.add_dirichlet("M", "bottom", lambda x, t, c=c: (eps @ x)[c], component=c)
        prob.add_traction("rest", ufl.dot(ufl.as_matrix(sig.tolist()), ufl.FacetNormal(msh)))
        prob.set_initial_state(stress_free_reference=True)
        step(prob, 0.0, 1.0, "F-16")
        # total displacement away from the branch (nodes not on Γ_l; on Γ_k use the A side)
        uc = prob.collapsed("M")
        V = uc.function_space
        nown = V.dofmap.index_map.size_local
        x = V.tabulate_dof_coordinates()[:nown]
        u = uc.x.array.reshape(-1, 3)[:nown]
        Jk = prob.collapsed(prob.interfaces[0].data["field"]).x.array.reshape(-1, 3)[:nown]
        on_k = np.isclose(x[:, 2], 0.5)
        u = u + np.where(on_k[:, None], -0.5 * Jk, 0.0)  # block-A value on Γ_k
        keep = ~(np.isclose(x[:, 0], 0.5) & (x[:, 2] > 0.5 - 1e-9))
        xs, us = _gather(x[keep]), _gather(u[keep])
        o = np.lexsort(np.round(xs.T[::-1], 9))
        prob.close()
        return xs[o], us[o]

    _, u_ref = solve(None)
    scale = float(np.max(np.abs(u_ref)))
    diffs = []
    for kap in kappas:
        law_b = InterfaceLaw(kn=kap * 1e11, kt=kap * 5e10, friction=10.0)
        _, u = solve(law_b)
        diffs.append(float(np.max(np.abs(u - u_ref))) / scale)
    orders = [
        math.log10(diffs[i] / diffs[i + 1]) / math.log10(kappas[i + 1] / kappas[i])
        for i in range(len(kappas) - 1)
    ]
    worst = max(abs(o - 1.0) for o in orders[-2:])
    return BenchmarkResult(
        "F-16",
        "T-junction in stick: stiff-branch limit equals the model without the branch",
        "worst |order − 1| in 1/κ over the last two refinements",
        worst,
        5e-2,
        bool(worst <= 5e-2),
        {"kappas": list(kappas), "differences": diffs, "orders": orders},
    )


# ----------------------------------------------------------------------------- F-17
def _sliding_crack_problem(n: int, half_length: float = 1.0, size: float = 20.0) -> tuple:
    """Full straight crack |x| ≤ a at z = 0 in [−W, W]² (quasi-2D slab), isotropic initial
    stress −σ_n, far-field shear τ applied in one step."""
    import ufl

    from geosimux.coupling.thm_problem import THMProblem, THMSettings
    from geosimux.fractures.geometry import InterfaceSpec, build_interface
    from geosimux.fractures.interface import Interface, InterfaceLaw
    from geosimux.geometry.structured import axis_nodes, boundary_facets, grid_box
    from geosimux.verification.thm_benchmarks import single_region

    a, W = half_length, size
    xs = axis_nodes([-W, -a, a, W], [n, 2 * n, n], [32.0, 1.0, -32.0])
    zs = axis_nodes([-W, 0.0, W], [n, n], [64.0, -64.0])
    msh = grid_box(_comm(), xs, axis_nodes([0, 0.1], [1]), zs, ghost_mode=GHOST)
    geo = build_interface(
        msh,
        InterfaceSpec(
            "crack",
            lambda x: x[2],
            _const_normal([0, 0, 1]),
            extent=lambda x: np.abs(x[0]) <= a + 1e-9,
        ),
    )
    sn, tau, mu = 10e6, 8e6, 0.6
    law = InterfaceLaw(kn=1e14, kt=1e14, friction=mu)
    region = single_region(msh, _elastic_material())
    prob = THMProblem(
        msh, [region], THMSettings("three_dimensional", fields=("M",)), [Interface(geo, law)]
    )
    prob.boundary(
        "ys", boundary_facets(msh, lambda x: np.isclose(x[1], 0.0) | np.isclose(x[1], 0.1))
    )
    prob.boundary(
        "far",
        boundary_facets(msh, lambda x: np.isclose(np.abs(x[0]), W) | np.isclose(np.abs(x[2]), W)),
    )
    prob.add_dirichlet("M", "ys", 0.0, component=1)
    # rigid modes in the xz plane: one corner fixed in x and z, the opposite corner in z
    for px, comps in ((-W, (0, 2)), (W, (2,))):
        for c in comps:
            prob.add_point_dirichlet(
                "M",
                cast(
                    Any,
                    lambda x, px=px: (
                        np.isclose(x[0], px) & np.isclose(x[2], -W) & np.isclose(x[1], 0.0)
                    ),
                ),
                0.0,
                component=c,
            )
    sig = [[-sn, 0.0, tau], [0.0, 0.0, 0.0], [tau, 0.0, -sn]]
    t_far = ufl.dot(ufl.as_matrix(sig), ufl.FacetNormal(msh))
    prob.add_traction("far", ufl.as_vector((t_far[0], 0.0, t_far[2])))
    prob.set_initial_state(stress=np.diag([-sn, -sn, -sn]))
    return prob, {"E_nu": _E_nu(region.properties), "a": a, "dtau": tau - mu * sn, "kt": law.kt}


def f17_sliding_crack(levels: Sequence[int] = (4, 8, 16)) -> BenchmarkResult:
    """Frictional sliding crack against the elliptical slip (B-17a)."""
    from geosimux.fractures.references import sliding_crack_slip
    from geosimux.verification.thm_benchmarks import step

    errors: list[float] = []
    details: dict[str, Any] = {}
    for n in levels:
        prob, info = _sliding_crack_problem(n)
        E, nu = info["E_nu"]
        a, dtau = info["a"], info["dtau"]
        out = step(prob, 0.0, 1.0, f"F-17 n={n}")
        x, J = _free_values(prob, 0)
        x, J = _gather(x), _gather(J)
        s_ex = sliding_crack_slip(x[:, 0], a, dtau, E, nu)
        centre = float(sliding_crack_slip(np.array([0.0]), a, dtau, E, nu)[0])
        sel = np.abs(x[:, 0]) <= 0.8 * a
        err = float(np.max(np.abs(J[sel, 0] - s_ex[sel]))) / centre
        errors.append(err)
        details[f"n{n}"] = {
            "error": err,
            "centre_slip_m": float(np.max(J[:, 0])),
            "centre_slip_exact_m": centre,
            "max_normal_jump_rel": float(np.max(np.abs(J[:, 2]))) / centre,
            "newton": out.metrics.newton_iterations,
        }
        prob.close()
    orders = [math.log2(errors[i] / errors[i + 1]) for i in range(len(errors) - 1)]
    passed = errors[-1] <= 3e-2 and all(e2 < e1 for e1, e2 in itertools.pairwise(errors))
    details |= {"levels": list(levels), "errors": errors, "orders": orders}
    return BenchmarkResult(
        "F-17",
        "Frictional sliding crack (plane strain) against the elliptical slip solution (B-17a)",
        "max |slip − exact| at |x| ≤ 0.8a / centre slip, finest level",
        errors[-1],
        3e-2,
        bool(passed),
        details,
    )


# ----------------------------------------------------------------------------- F-18
def f18_iterative(refinements: Sequence[int] = (1, 2, 3)) -> BenchmarkResult:
    """FGMRES + field split (u_c AMG, active jumps LU, inactive jumps Jacobi, p ILU) against LU
    with interfaces: F-13 (6 faults) at three refinements and the F-07 flow case."""
    from geosimux.fractures.interface import InterfaceLaw
    from geosimux.verification.thm_benchmarks import step

    law = InterfaceLaw(kn=2e11, kt=8e10, friction=10.0)
    sig = np.array([[-4e6, 0.0, 2e6], [0.0, -3e6, 0.0], [2e6, 0.0, -10e6]])
    details: dict[str, Any] = {"patch": []}
    worst = 0.0
    for r in refinements:
        sols, its = {}, {}
        n_dofs = 0
        for solver in ("lu", "fieldsplit"):
            res = _multi_patch(6, law, sig, "coloured", refine=r, linear_solver=solver)
            sols[solver] = _multi_patch_solution(res)
            its[solver] = res["krylov"]
            n_dofs = res["prob"].W.dofmap.index_map.size_global
            res["prob"].close()
        a, b = sols["lu"], sols["fieldsplit"]
        scale = float(np.max(np.abs(a["u"])))
        diff = float(np.max(np.abs(a["u"] - b["u"]))) / scale
        for k in range(6):
            diff = max(diff, float(np.max(np.abs(a[f"J{k}"] - b[f"J{k}"]), initial=0.0)) / scale)
        details["patch"].append(
            {"refine": r, "dofs": int(n_dofs), "rel_diff": diff, "krylov_iterations": its}
        )
        worst = max(worst, diff)
    # coupled u–p case with fracture flow and storage (F-07 set-up, 5 steps)
    states = {}
    for solver in ("lu", "fieldsplit"):
        prob, info = _exchange_problem(8, kn=1e10, linear_solver=solver)
        c, H = info["c"], info["H"]
        t_end = (H / 4.0) ** 2 / c
        t_prev, kry = 0.0, 0
        for t in np.geomspace(t_end * 1e-3, t_end * 1e-1, 5):
            step(prob, t_prev, float(t), f"F-18 {solver}")
            kry += int(prob._problem.solver.getLinearSolveIterations())
            t_prev = float(t)
        n = prob.W.dofmap.index_map.size_local
        states[solver] = (np.array(prob.w.x.array[:n]), kry, dict(prob._dof_index))
        prob.close()
    (wa, _, idx), (wb, kb, _) = states["lu"], states["fieldsplit"]
    flow_diff = 0.0
    for f in ("M", "H", "J1"):
        sel = idx[f]
        scale = _gather_max(float(np.max(np.abs(wa[sel]), initial=0.0)))
        flow_diff = max(
            flow_diff, _gather_max(float(np.max(np.abs(wa[sel] - wb[sel]), initial=0.0))) / scale
        )
    details["flow"] = {"rel_diff": flow_diff, "krylov_iterations_5_steps": kb}
    worst = max(worst, flow_diff)
    return BenchmarkResult(
        "F-18",
        "Iterative solver (FGMRES + field split) with interfaces equals LU",
        "max relative difference to the LU solution (F-13 at 3 refinements, F-07 flow case)",
        worst,
        1e-6,
        bool(worst <= 1e-6),
        details,
    )


FRACTURE_REGISTRY: dict[str, Callable[[], BenchmarkResult]] = {
    "F-00": f00_topology,
    "F-01": f01_patch,
    "F-02": f02_limits,
    "F-03": f03_sawcut,
    "F-04": f04_cyclic,
    "F-05": f05_fracture_flow,
    "F-06": f06_exchange,
    "F-07": f07_conservation,
    "F-08": f08_lauwerier,
    "F-09": f09_sawcut_creep_l1,
    "F-10": f10_sawcut_creep_l2a,
    "F-11": f11_viscous_interface,
    "F-12": f12_junction_and_zones,
    "F-13": f13_many_faults,
    "F-14": f14_t_junction,
    "F-15": f15_y_junction,
    "F-16": f16_stiff_branch,
    "F-17": f17_sliding_crack,
    "F-18": f18_iterative,
}


def run_fracture(benchmark_id: str) -> BenchmarkResult:
    import gc

    start = time.perf_counter()
    result = FRACTURE_REGISTRY[benchmark_id]()
    # release the benchmark's PETSc objects now, on every rank at the same point ((ix))
    gc.collect()
    result.passed = bool(result.passed)
    result.value = float(result.value)
    result.duration_s = time.perf_counter() - start
    return result


def _horizontal_plane(z0: float) -> Callable[[np.ndarray], np.ndarray]:
    """Level set z − z₀."""
    return lambda x: x[2] - z0


def performance_vs_faults(
    n_faults: Sequence[int] = (0, 1, 2, 3),
    cells: tuple[int, int, int] = (8, 8, 12),
    enrichment: str = "coloured",
    reduced_factorisation: bool = True,
    split_cell_integrals: bool = True,
) -> list[dict[str, Any]]:
    """Cost of interfaces on a fixed mesh (Stage I): dofs, Newton iterations and
    timings of one loaded step with 0..3 parallel horizontal faults (the top shear bends the
    column, so parts of the lower faults open: Newton counts differ between cases).

    Evidence, not a pass/fail benchmark: each interface adds a mesh-wide vector field (held at
    zero off Γ by constraints), so the global system grows with the number of faults.
    ``enrichment="per_fault", reduced_factorisation=False`` is that layout; the
    defaults are the one (P-01).
    """
    import ufl

    from geosimux.coupling.thm_problem import THMProblem, THMSettings
    from geosimux.fractures.geometry import InterfaceSpec, build_interface
    from geosimux.fractures.interface import Interface, InterfaceLaw
    from geosimux.geometry.structured import axis_nodes, boundary_facets, grid_box
    from geosimux.verification.thm_benchmarks import single_region

    rows = []
    nx, ny, nz = cells
    for nf in n_faults:
        zs = axis_nodes([0.0, 3.0], [nz])
        msh = grid_box(
            _comm(), axis_nodes([0, 1], [nx]), axis_nodes([0, 1], [ny]), zs, ghost_mode=GHOST
        )
        levels = [3.0 * (k + 1) / (nf + 1) for k in range(nf)]
        ifaces = []
        for k, zf in enumerate(levels):
            zg = float(zs[np.argmin(np.abs(zs - zf))])  # a grid plane
            geo = build_interface(
                msh, InterfaceSpec(f"f{k + 1}", _horizontal_plane(zg), _const_normal([0, 0, 1]))
            )
            ifaces.append(Interface(geo, InterfaceLaw(kn=1e11, kt=5e10, friction=0.6)))
        prob = THMProblem(
            msh,
            [single_region(msh, _elastic_material())],
            THMSettings(
                "three_dimensional",
                fields=("M",),
                enrichment=cast(Any, enrichment),
                reduced_factorisation=reduced_factorisation,
                split_cell_integrals=split_cell_integrals,
            ),
            ifaces,
        )
        prob.boundary("bottom", boundary_facets(msh, lambda x: np.isclose(x[2], 0.0)))
        prob.boundary("top", boundary_facets(msh, lambda x: np.isclose(x[2], 3.0)))
        prob.boundary(
            "sides", boundary_facets(msh, lambda x: np.isclose(x[0], 0.0) | np.isclose(x[0], 1.0))
        )
        prob.add_dirichlet("M", "bottom", 0.0)
        prob.add_traction("top", ufl.as_vector((1e6, 0.0, -10e6)))
        prob.add_normal_load("sides", 5e6)
        prob.set_initial_state(stress_free_reference=True)
        # build (and JIT-compile) the forms before timing: a fresh process compiles every new
        # form signature once, which inflated the first cases in the Docker run of P-01
        prob._build()
        t0 = time.perf_counter()
        out = prob.try_step(0.0, 1.0)
        wall = time.perf_counter() - t0
        if not out.converged:
            raise RuntimeError(f"performance case with {nf} faults failed: {out.failure_reason}")
        prob.commit(1.0)
        n_dofs = prob.W.dofmap.index_map.size_global * prob.W.dofmap.index_map_bs
        n_free = sum(
            _comm().allreduce(
                int(np.sum(i.data["mask_v"][: i.data["Vv"].dofmap.index_map.size_local * 3]))
            )
            for i in prob.interfaces
        )
        rows.append(
            {
                "n_faults": nf,
                "n_cells": msh.topology.index_map(3).size_global,
                "n_dofs": int(n_dofs),
                "n_free_jump_dofs": int(n_free),
                "newton": out.metrics.newton_iterations if out.metrics else 0,
                "wall_s": wall,
                **{f"{k}_s": v for k, v in prob.timings.items()},
                "ranks": _comm().size,
                "enrichment": enrichment,
                "reduced_factorisation": reduced_factorisation,
                "jump_fields": len(prob.jump_fields),
                "n_active_dofs": int(getattr(prob, "n_active_dofs", n_dofs)),
                "split_cell_integrals": split_cell_integrals,
                # solution fingerprint for equality checks between solver settings (P-02)
                "state_norm": math.sqrt(
                    _comm().allreduce(
                        float(np.sum(prob.w.x.array[: prob.W.dofmap.index_map.size_local] ** 2))
                    )
                ),
            }
        )
        prob.close()
    return rows
