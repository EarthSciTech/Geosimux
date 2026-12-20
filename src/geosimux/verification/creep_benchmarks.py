"""Stage F benchmarks: creep, hardening and recovery in the two-phase model.

MP-F0 L0 through the constitutive bridge vs the linear skeleton; MP-F1 homogeneous cube vs the
material-point driver; MP-F2 single-phase creep consolidation vs the CG solver; MP-F3 Taylor
test with L2a; MP-F4 rejected-step restoration; MP-F5 controlled comparison;
MP-F6 1 vs 2 ranks.

Run: ``python -m geosimux.verification.creep_benchmarks [--only MP-F1,...] --out <dir>``.
"""

from __future__ import annotations

import argparse
import itertools
import json
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from geosimux.fluids.properties import Constant, LinearisedDensity
from geosimux.multiphase import BrooksCorey
from geosimux.verification.multiphase_benchmarks import _facet_tags


def _json_default(o: Any) -> Any:
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, np.generic):
        return o.item()
    return str(o)


def _rel(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.max(np.abs(a - b)) / max(float(np.max(np.abs(b))), 1e-300))


# ============================================================================== models
def elastic_model(k: float, g: float, beta: float = 0.0, t_ref: float = 293.15) -> Any:
    from geosimux.constitutive.parameters import ThermoElasticParameters
    from geosimux.constitutive.thermoelastic import ThermoElastic

    return ThermoElastic(ThermoElasticParameters(k, g, beta, t_ref))


def l2a_model(k: float, g: float, beta: float, alpha: float, t_ref: float = 323.15) -> Any:
    """L2a (Norton + additive Voce hardening, static recovery, Arrhenius, β_c < 0) with the
    given elastic constants (the parameters of the point benchmarks)."""
    from geosimux.constitutive.hardening import AdditiveHardening
    from geosimux.constitutive.parameters import (
        AdditiveHardeningParameters,
        CreepParameters,
        PoroCouplingParameters,
        ThermoElasticParameters,
        VolumetricCouplingParameters,
    )

    return AdditiveHardening(
        ThermoElasticParameters(k, g, beta, t_ref),
        CreepParameters(1e-9, 3.0, 1e5, 50e3),
        isotropic=AdditiveHardeningParameters(0.5e6, 10e6, 5e9, 3600.0, 30e3),
        volumetric=VolumetricCouplingParameters("constant", beta_c=-0.05),
        poro=PoroCouplingParameters(alpha, 1.0),
    )


# ============================================================================== MP-F0
def mp_f0() -> dict[str, Any]:
    """L0 through the bridge vs the linear skeleton: (a) Liakopoulos N = 100; (b) the MP-D6
    thermal two-phase case, three steps with mechanics."""
    from geosimux.verification import hm_benchmarks as hb

    kb, g = hb._moduli()
    lin = hb.run_liakopoulos(100)
    con = hb.run_liakopoulos(100, model=elastic_model(kb, g, 0.0, hb.LIAK["T"]))
    a = {
        t: {k: _rel(con["profiles"][t][k], lin["profiles"][t][k]) for k in ("p_l", "S_l", "u_y")}
        for t in lin["profiles"]
    }
    b = _f0_thermal_case()
    worst = max(max(max(v.values()) for v in a.values()), max(b.values()))
    return {
        "a_liakopoulos": a,
        "b_thermal_two_phase": b,
        "worst": worst,
        "criterion": "MP-F0: ≤ 1e-10 relative",
        "passed": bool(worst <= 1e-10),
    }


def _f0_case(models: Any) -> Any:
    from geosimux.verification.thermal_benchmarks import _d6_case_with

    return _d6_case_with({"flux_scheme": "mpfa", "shear": True, "rotated": True}, True, models)


def _f0_thermal_case() -> dict[str, float]:
    # Δt = 1e3 s: from this non-equilibrium start the case needs Δt ≤ 1e3 s even with the
    # linear skeleton (2e4 s fails; checked before the recorded run)
    alpha1 = 1e-5
    models = [
        elastic_model(2e9, 1e9, 3.0 * alpha1, 323.15),
        elastic_model(5e8, 3e8, 3.0 * 1.5 * alpha1, 323.15),
    ]
    out = []
    for m in (None, models):
        fv = _f0_case(m)
        fv.set_initial(
            lambda x: 1e7 - 9.81e3 * (x[1] - 0.5),
            0.2,
            0.0,
            lambda x: 330.0 + 5.0 * np.sin(1.1 * x[0]) * np.cos(1.9 * x[1]),
        )
        for _ in range(3):
            r = fv.step(1e3)
            if not r.converged:
                raise RuntimeError(f"MP-F0 (b): {r.reason}")
        cv = fv.cell_values()
        cv["u"] = fv.u.x.array.copy()
        out.append(cv)
    a, b = out
    return {k: _rel(b[k], a[k]) for k in ("p_l", "s_g", "x_l", "T", "u")}


# ============================================================================== MP-F1
def _cube(model: Any, temperature: float, stress: Callable[[float], np.ndarray]) -> Any:
    from dolfinx import mesh
    from mpi4py import MPI

    from geosimux.coupling.flow_models.compositional_fv import (
        DisplacementBC,
        FVRegion,
        PhaseFluid,
        Poromechanics,
        PoroRegion,
        TractionBC,
        TwoPhaseFV,
    )

    msh = mesh.create_box(
        MPI.COMM_WORLD, [[0, 0, 0], [1, 1, 1]], [2, 2, 2], mesh.CellType.hexahedron
    )
    ft = _facet_tags(msh, {
        1: lambda x: np.isclose(x[0], 0.0), 2: lambda x: np.isclose(x[1], 0.0),
        3: lambda x: np.isclose(x[2], 0.0), 4: lambda x: np.isclose(x[0], 1.0),
        5: lambda x: np.isclose(x[1], 1.0), 6: lambda x: np.isclose(x[2], 1.0),
    })  # fmt: skip
    el = model.elastic
    fv = TwoPhaseFV(
        msh,
        [FVRegion((1e-15,) * 3, 0.1, BrooksCorey(1e4, 2.0))],
        PhaseFluid(LinearisedDensity(1000.0, 2e9, 0.0, 0.0, 293.15), Constant(1e-3)),
        None,
        facet_tags=ft,
        temperature=temperature,
        mechanics=Poromechanics(
            [PoroRegion(el.bulk_modulus, el.shear_modulus, 0.0, 1e30, model=model)],
            [DisplacementBC(1, 0), DisplacementBC(2, 1), DisplacementBC(3, 2)],
            [
                TractionBC(4, (lambda t: stress(t)[0, 0], 0.0, 0.0)),
                TractionBC(5, (0.0, lambda t: stress(t)[1, 1], 0.0)),
                TractionBC(6, (0.0, 0.0, lambda t: stress(t)[2, 2])),
            ],
        ),
    )
    fv.set_initial(0.0, 0.0)
    return fv


def _f1_compare(model: Any, stress_of_t: Callable[[float], np.ndarray], times: list[float],
                temperature: float) -> dict[str, float]:  # fmt: skip
    from geosimux.core.tensors import COMPONENTS, from_mandel
    from geosimux.driver.material_point import MaterialPointDriver
    from geosimux.loading.waveforms import Constant as ConstWave
    from geosimux.verification.thm_benchmarks import _FunctionWave

    fv = _cube(model, temperature, stress_of_t)
    channels: dict[str, Any] = {
        f"stress.{c}": _FunctionWave(lambda t, i=i, j=j: stress_of_t(t)[i, j])
        for c, (i, j) in zip(
            COMPONENTS, ((0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1)), strict=True
        )
    }
    channels["temperature"] = ConstWave(temperature)
    drv = MaterialPointDriver(
        model, dict.fromkeys(COMPONENTS, "stress"), channels, stress_rtol=1e-13, stress_atol=1e-7
    )
    diffs: dict[str, float] = {"strain": 0.0}
    scales: dict[str, float] = {"strain": 0.0}
    t_prev = times[0]
    for t in times[1:]:
        r = fv.step(t - t_prev)
        if not r.converged:
            raise RuntimeError(f"MP-F1 FEM step failed at t = {t}: {r.reason}")
        out = drv.try_step(t_prev, t)
        if not out.converged:
            raise RuntimeError(f"MP-F1 driver failed at t = {t}: {out.failure_reason}")
        drv.commit(t)
        eps_q = next(iter(fv.bridge.gather_array("eps").values()))
        eps0 = next(iter(fv.bridge.gather_array("eps0").values()))
        eps_fem = from_mandel(eps_q + eps0, 3)
        diffs["strain"] = max(diffs["strain"], float(np.max(np.abs(eps_fem - drv.strain))))
        scales["strain"] = max(scales["strain"], float(np.max(np.abs(drv.strain))))
        fem_state = next(iter(fv.constitutive_state().values()))
        drv_state = drv.store.committed_view()
        for name, arr in fem_state.items():
            ref = np.asarray(drv_state[name])[0]
            diffs[name] = max(diffs.get(name, 0.0), float(np.max(np.abs(arr - ref))))
            scales[name] = max(scales.get(name, 0.0), float(np.max(np.abs(ref))))
        t_prev = t
    return {k: v / max(scales[k], 1e-300) for k, v in diffs.items()}


def mp_f1() -> dict[str, Any]:
    """Homogeneous cube under a triaxial total-stress history (constant 2000 s, then a
    load–unload cycle) with L1, L2a and L2b at 313.15 K vs the material-point driver."""
    from geosimux.verification.thm_benchmarks import creep_models

    base = np.diag([-30e6, -15e6, -10e6])

    def stress(t: float) -> np.ndarray:
        if t <= 2000.0:
            return base
        s = min((t - 2000.0) / 500.0, 1.0) if t <= 3000.0 else max(1.0 - (t - 3000.0) / 500.0, 0.0)
        return base + s * np.diag([-20e6, 0.0, 0.0])

    times = [0.0] + [float(t) for t in np.linspace(50.0, 4000.0, 80)]
    out: dict[str, Any] = {}
    worst = 0.0
    for name, model in creep_models().items():
        rel = _f1_compare(model, stress, times, 313.15)
        out[name] = rel
        worst = max(worst, *rel.values())
    out["worst"] = worst
    out["criterion"] = "MP-F1: strain and state ≤ 1e-8 relative"
    out["passed"] = bool(worst <= 1e-8)
    return out


# ============================================================================== MP-F2
_F2 = {"p0": 1e6, "sig0": -10e6, "phi0": 0.1, "k": 1e-14, "mu": 1e-3, "K_f": 2.2e9,
       "rho_f": 1000.0, "alpha": 0.8, "t_end": 6000.0, "dt": 50.0}  # fmt: skip


def _f2_load() -> Any:
    from geosimux.loading.waveforms import TrapezoidalCycle

    return TrapezoidalCycle(
        low=10e6, high=30e6, t_ramp_up=200.0, t_hold=600.0, t_ramp_down=200.0, t_dwell=1000.0,
        n_cycles=3,
    )  # fmt: skip


def _f2_cg(n: int) -> list[tuple[float, float]]:
    """CG `THMProblem` (triangles, P2/P1): top settlement and mean excess pressure."""
    import ufl
    from dolfinx import fem
    from mpi4py import MPI

    from geosimux.coupling.thm_problem import THMProblem, THMSettings
    from geosimux.geometry.structured import boundary_facets, rectangle
    from geosimux.verification.thm_benchmarks import (
        _material,
        _plane,
        creep_models,
        single_region,
        step,
    )

    c = _F2
    model = creep_models()["L2a"]
    el = model.elastic
    msh = rectangle(MPI.COMM_WORLD, 1.0, 1.0, n, n)
    region = single_region(
        msh, _material(), model,
        bulk_modulus=el.bulk_modulus, shear_modulus=el.shear_modulus, beta_s=el.thermal_expansion,
        t_ref=el.t_ref, alpha=c["alpha"], alpha_in=1.0, K_s=el.bulk_modulus / (1.0 - c["alpha"]),
        phi0=c["phi0"], k0=c["k"], permeability_law="constant", K_f=c["K_f"],
        rho_f0=c["rho_f"], mu_f0=c["mu"],
    )  # fmt: skip
    prob = THMProblem(
        msh, [region],
        THMSettings("plane_strain", fields=("M", "H"), inactive_temperature=el.t_ref),
    )  # fmt: skip
    prob.boundary("top", boundary_facets(msh, _plane(1, 1.0)))
    prob.boundary("min0", boundary_facets(msh, _plane(0)))
    prob.boundary("min1", boundary_facets(msh, _plane(1)))
    prob.boundary("max0", boundary_facets(msh, _plane(0, 1.0)))
    prob.add_dirichlet("M", "min0", 0.0, component=0)
    prob.add_dirichlet("M", "min1", 0.0, component=1)
    prob.add_normal_load("max0", 10e6)
    prob.add_normal_load("top", _f2_load())
    prob.add_dirichlet("H", "top", c["p0"])
    prob.set_initial_state(stress=np.diag([c["sig0"]] * 3), pressure=c["p0"], temperature=el.t_ref)
    out = []
    t = 0.0
    steps = round(c["t_end"] / c["dt"])
    for k in range(1, steps + 1):
        t_new = k * c["dt"]
        step(prob, t, t_new, "MP-F2 CG")
        t = t_new
        u = prob.collapsed("M")
        p = prob.collapsed("H")
        top = fem.assemble_scalar(fem.form(u[1] * prob.ds("top")))
        pm = fem.assemble_scalar(fem.form((p - c["p0"]) * ufl.dx(domain=msh)))
        out.append((
            float(msh.comm.allreduce(top, op=MPI.SUM)),
            float(msh.comm.allreduce(pm, op=MPI.SUM)),
        ))  # fmt: skip
    prob.close()
    return out


def _f2_fv(n: int) -> list[tuple[float, float]]:
    """`TwoPhaseFV` (quadrilaterals, DG0/P2), one phase, the same case incrementally."""
    import ufl
    from dolfinx import fem, mesh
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
    from geosimux.verification.thm_benchmarks import creep_models

    c = _F2
    model = creep_models()["L2a"]
    el = model.elastic
    k_s = el.bulk_modulus / (1.0 - c["alpha"])
    msh = mesh.create_unit_square(
        MPI.COMM_WORLD, n, n, mesh.CellType.quadrilateral, ghost_mode=mesh.GhostMode.shared_facet
    )
    ft = _facet_tags(msh, {
        1: lambda x: np.isclose(x[1], 1.0), 2: lambda x: np.isclose(x[0], 0.0),
        3: lambda x: np.isclose(x[1], 0.0), 4: lambda x: np.isclose(x[0], 1.0),
    })  # fmt: skip
    load = _f2_load()
    fv = TwoPhaseFV(
        msh,
        [FVRegion((c["k"], c["k"]), c["phi0"], BrooksCorey(1e4, 2.0))],
        PhaseFluid(
            LinearisedDensity(c["rho_f"], c["K_f"], 0.0, c["p0"], el.t_ref), Constant(c["mu"])
        ),
        None,
        facet_tags=ft,
        temperature=el.t_ref,
        boundaries=[StateBoundary(1, c["p0"], 0.0)],
        mechanics=Poromechanics(
            [
                PoroRegion(
                    el.bulk_modulus,
                    el.shear_modulus,
                    c["alpha"],
                    k_s / (c["alpha"] - c["phi0"]),
                    model=model,
                )
            ],
            [DisplacementBC(2, 0), DisplacementBC(3, 1)],
            [TractionBC(1, (0.0, lambda t: -(load.value(t) - 10e6)))],
            initial_effective_stress=np.eye(3) * (c["sig0"] + c["alpha"] * c["p0"]),
        ),
    )
    fv.set_initial(c["p0"], 0.0)
    ds_top = ufl.Measure("ds", msh, subdomain_data=ft)(1)
    f_top = fem.form(fv.u[1] * ds_top)
    f_p = fem.form((fv.p - c["p0"]) * ufl.dx(domain=msh))
    out = []
    steps = round(c["t_end"] / c["dt"])
    for _ in range(steps):
        r = fv.step(c["dt"])
        if not r.converged:
            raise RuntimeError(f"MP-F2 FV n = {n}, t = {fv.t:g}: {r.reason}")
        out.append((
            float(msh.comm.allreduce(fem.assemble_scalar(f_top), op=MPI.SUM)),
            float(msh.comm.allreduce(fem.assemble_scalar(f_p), op=MPI.SUM)),
        ))  # fmt: skip
    return out


def mp_f2(ns: tuple[int, ...] = (4, 8, 16)) -> dict[str, Any]:
    """Single-phase creep consolidation (L2a, cyclic top load): DG0/P2 two-phase model vs
    the CG solver; top settlement and mean excess pressure histories."""
    rows: list[dict[str, Any]] = []
    for n in ns:
        a = np.asarray(_f2_fv(n))
        b = np.asarray(_f2_cg(n))
        d = np.abs(a - b) / np.max(np.abs(b), axis=0)
        rows.append({
            "n": n,
            "settlement_diff": float(np.max(d[:, 0])),
            "pressure_diff": float(np.max(d[:, 1])),
            "settlement_end_fv_cg": (float(a[-1, 0]), float(b[-1, 0])),
            "max_excess_pressure_fv_cg": (float(np.max(a[:, 1])), float(np.max(b[:, 1]))),
        })  # fmt: skip
    dec = all(
        rows[i + 1][k] < rows[i][k]
        for i in range(len(rows) - 1)
        for k in ("settlement_diff", "pressure_diff")
    )
    fin = rows[-1]
    out: dict[str, Any] = {
        "rows": rows,
        "decreasing": dec,
        "criterion": "MP-F2: differences decrease with refinement; ≤ 2 % at the finest pair",
    }
    out["passed"] = bool(dec and fin["settlement_diff"] <= 0.02 and fin["pressure_diff"] <= 0.02)
    return out


# ============================================================================== MP-F5
DAY = 86400.0
_F5 = {"W": 400.0, "H": 60.0, "H_res": 20.0, "top_depth": 1000.0, "rho_w": 1000.0,
       "rho_bulk": 2400.0, "g": 9.81, "K0": 0.8, "T": 323.15, "dwell": 180.0, "period": 20.0,
       "inject": 10.0, "cycles": 6, "rate": 2e-5}  # fmt: skip
CAPROCKS = {
    "L0": "synthetic_caprock_L0.yaml",
    "L1": "synthetic_caprock_L1.yaml",
    "L2a": "synthetic_caprock_L2a.yaml",
    "L2a_norec": "synthetic_caprock_L2a_norecovery.yaml",
}


def _material_model(name: str) -> tuple[Any, Any]:
    from geosimux.config.loader import load_material
    from geosimux.constitutive.registry import build_model
    from geosimux.verification.thm_benchmarks import REPO_ROOT

    mat = load_material(REPO_ROOT / "configs" / "materials" / name)
    return mat, build_model(mat)


def f5_rate(t: float, cycled: bool) -> float:
    """Gas injection rate [kg/(m² s)] on the left reservoir face."""
    c = _F5
    if not cycled:
        return 0.0
    td = t / DAY - c["dwell"]
    if td < 0.0 or td >= c["cycles"] * c["period"]:
        return 0.0
    return c["rate"] if (td % c["period"]) < c["inject"] - 1e-9 else 0.0


def _f5_model(caprock: str, cycled: bool, refine: int, graded: bool = False) -> Any:
    from dolfinx import mesh
    from mpi4py import MPI

    from geosimux.coupling.flow_models.compositional_fv import (
        DisplacementBC,
        FluxBoundary,
        FVRegion,
        PhaseFluid,
        Poromechanics,
        PoroRegion,
        StateBoundary,
        TwoPhaseFV,
    )
    from geosimux.coupling.flow_models.mpfa import vertex_ghost_partitioner
    from geosimux.fluids.properties import IdealGasDensity

    c = _F5
    w, h, hr = c["W"], c["H"], c["H_res"]
    nx, nz = 40 * refine, 12 * refine
    msh = mesh.create_rectangle(
        MPI.COMM_WORLD, [[0.0, 0.0], [w, h]], [nx, nz], mesh.CellType.quadrilateral,
        partitioner=vertex_ghost_partitioner(),
    )  # fmt: skip
    if graded:
        # caprock cells refined quadratically towards its base, where the pressure diffuses
        # over ≈ 1 m in a 10-day half-cycle (post hoc, after MP-F5 failed its mesh check)
        gx = msh.geometry.x
        sc = np.clip((gx[:, 1] - hr) / (h - hr), 0.0, 1.0)
        gx[:, 1] = np.where(gx[:, 1] > hr, hr + (h - hr) * sc**2, gx[:, 1])
    tdim = 2
    ncl = msh.topology.index_map(tdim).size_local + msh.topology.index_map(tdim).num_ghosts
    cells = np.arange(ncl, dtype=np.int32)
    mid = mesh.compute_midpoints(msh, tdim, cells)
    ct = mesh.meshtags(msh, tdim, cells, np.where(mid[:, 1] < hr, 1, 2).astype(np.int32))
    eps = 1e-9
    ft = _facet_tags(msh, {
        1: lambda x: np.isclose(x[0], 0.0) & (x[1] <= hr + eps),
        4: lambda x: np.isclose(x[0], 0.0) & (x[1] >= hr - eps),
        2: lambda x: np.isclose(x[0], w) & (x[1] <= hr + eps),
        5: lambda x: np.isclose(x[0], w) & (x[1] >= hr - eps),
        3: lambda x: np.isclose(x[1], 0.0),
        6: lambda x: np.isclose(x[1], h),
    })  # fmt: skip
    mats = {}
    for key, name in (("res", "synthetic_reservoir.yaml"), ("cap", CAPROCKS[caprock])):
        mats[key] = _material_model(name)
    regions, poro = [], []
    laws = {"res": BrooksCorey(1e4, 2.0, 0.2, 0.0), "cap": BrooksCorey(2e6, 2.0, 0.3, 0.0)}
    k_of = {"res": 1e-14, "cap": 1e-19}
    for tag, key in ((1, "res"), (2, "cap")):
        mat, model = mats[key]
        el = model.elastic
        b = 1.0 - el.bulk_modulus / mat.poro.K_s
        phi0 = float(mat.poro.phi0)
        regions.append(FVRegion((k_of[key], k_of[key]), phi0, laws[key], tag=tag))
        poro.append(PoroRegion(
            el.bulk_modulus, el.shear_modulus, b, mat.poro.K_s / (b - phi0),
            solid_density=float(mat.density.rho_s), model=model,
            alpha_in=float(mat.poro.alpha_in),
        ))  # fmt: skip
    p_top = c["rho_w"] * c["g"] * c["top_depth"]
    b_of = {"res": poro[0].biot, "cap": poro[1].biot}

    def p_hydro(z: Any) -> Any:
        return p_top + c["rho_w"] * c["g"] * (h - z)

    def sig0(x3: np.ndarray) -> np.ndarray:
        z = x3[:, 1]
        sv = -c["rho_bulk"] * c["g"] * (c["top_depth"] + h - z)
        b = np.where(z < hr, b_of["res"], b_of["cap"])
        sv_eff = sv + b * p_hydro(z)
        out = np.zeros((z.size, 3, 3))
        out[:, 0, 0] = c["K0"] * sv_eff
        out[:, 1, 1] = sv_eff
        out[:, 2, 2] = c["K0"] * sv_eff
        return out

    fv = TwoPhaseFV(
        msh,
        regions,
        PhaseFluid(LinearisedDensity(c["rho_w"], 2.2e9, 0.0, p_top, c["T"]), Constant(5e-4)),
        PhaseFluid(IdealGasDensity(0.044), Constant(2e-5)),
        cell_tags=ct,
        facet_tags=ft,
        gravity=(0.0, -c["g"]),
        temperature=c["T"],
        flux_scheme="mpfa",
        boundaries=[
            FluxBoundary(1, "g", lambda t: f5_rate(t, cycled)),
            StateBoundary(
                2,
                p_top,
                0.0,
                phases=("l",),
                field=lambda x, t: (p_hydro(x[:, 1]), np.zeros(x.shape[0])),
            ),
        ],
        mechanics=Poromechanics(
            poro,
            [
                DisplacementBC(1, 0),
                DisplacementBC(4, 0),
                DisplacementBC(2, 0),
                DisplacementBC(5, 0),
                DisplacementBC(3, 1),
            ],
            [],
            initial_effective_stress=sig0,
        ),
    )
    fv.set_initial(lambda x: p_hydro(x[1]), 0.0)
    return fv


def _f5_measures(fv: Any) -> dict[str, float]:
    """Caprock mean creep strain and hardness (committed), top uplift, caprock gas."""
    from mpi4py import MPI

    comm = fv.msh.comm
    st = fv.constitutive_state().get("region1", {})
    out = {}
    for name in ("gamma", "R_st"):
        if name in st:
            a = np.asarray(st[name])
            tot = comm.allreduce(float(a.sum()), op=MPI.SUM)
            cnt = comm.allreduce(int(a.size), op=MPI.SUM)
            out[name] = tot / max(cnt, 1)
        else:
            out[name] = 0.0
    from dolfinx import fem

    if not hasattr(fv, "_f5_top"):
        fv._f5_top = fem.form(fv.u[1] * fv.ds(6))
    out["top_uplift"] = comm.allreduce(fem.assemble_scalar(fv._f5_top), op=MPI.SUM) / _F5["W"]
    cv = fv.cell_values()
    cap = cv["x"][:, 1] >= _F5["H_res"]
    out["max_sg_caprock"] = comm.allreduce(
        float(cv["s_g"][cap].max()) if cap.any() else 0.0, op=MPI.MAX
    )
    left = cv["x"][:, 0] < _F5["W"] / 40.0 * 1.01
    res = ~cap
    sel = left & res
    out["p_left_res"] = comm.allreduce(
        float(cv["p_l"][sel].max()) if sel.any() else -np.inf, op=MPI.MAX
    )
    return out


def _advance(fv: Any, t_target: float, dt: float, log: list[Any]) -> None:
    """Steps of at most dt to t_target, halving on failure."""
    h = dt
    while fv.t < t_target - 1e-6:
        h_try = min(h, t_target - fv.t)
        r = fv.step(h_try)
        if r.converged:
            log.append(r.iterations)
            h = min(dt, 2.0 * h_try)
        else:
            h = h_try / 2.0
            if h < 1.0:
                raise RuntimeError(f"MP-F5: step below 1 s at t = {fv.t / DAY:.3f} d: {r.reason}")


def run_f5(
    caprock: str,
    cycled: bool,
    refine: int = 1,
    dt_cycle_days: float = 1.0,
    graded: bool = False,
) -> dict[str, Any]:
    """One MP-F5 run: dwell, then the cycles; measures at every cycle boundary."""
    c = _F5
    fv = _f5_model(caprock, cycled, refine, graded)
    marks = [c["dwell"] + k * c["period"] for k in range(int(c["cycles"]) + 1)]
    log: list[Any] = []
    t0 = time.perf_counter()
    _advance(fv, c["dwell"] * DAY, 2.0 * dt_cycle_days * DAY, log)
    rows = [{"t_days": marks[0], **_f5_measures(fv)}]
    for k in range(int(c["cycles"])):
        for half in (c["inject"], c["period"]):
            _advance(fv, (marks[k] + half) * DAY, dt_cycle_days * DAY, log)
        rows.append({"t_days": marks[k + 1], **_f5_measures(fv)})
    return {"rows": rows, "steps": len(log), "newton_max": max(log),
            "seconds": time.perf_counter() - t0}  # fmt: skip


def f5_analysis(runs: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """c_k, ΔR_k, b_k(L1) and e_k from the runs keyed "<caprock>_<cycled|control>"."""

    def incr(run: dict[str, Any], key: str) -> np.ndarray:
        v = np.array([r[key] for r in run["rows"]])
        return np.diff(v)

    out: dict[str, Any] = {}
    for cap in ("L1", "L2a", "L2a_norec"):
        if f"{cap}_cycled" not in runs:
            continue
        cyc, ctl = runs[f"{cap}_cycled"], runs[f"{cap}_control"]
        ck = incr(cyc, "gamma") - incr(ctl, "gamma")
        rk = np.array([r["R_st"] for r in cyc["rows"]][1:]) - np.array(
            [r["R_st"] for r in ctl["rows"]][1:]
        )
        out[cap] = {"c_k": ck.tolist(), "b_k": incr(ctl, "gamma").tolist(), "dR_k": rk.tolist()}
    if "L1" in out:
        b1 = np.asarray(out["L1"]["b_k"])
        for cap in ("L2a", "L2a_norec"):
            if cap in out:
                e = (np.asarray(out[cap]["c_k"]) - np.asarray(out["L1"]["c_k"])) / b1
                out[cap]["e_k"] = e.tolist()
    for cap in ("L0", "L1", "L2a", "L2a_norec"):
        if f"{cap}_cycled" in runs:
            up = [r["max_sg_caprock"] for r in runs[f"{cap}_cycled"]["rows"]]
            out.setdefault(cap, {})["max_sg_caprock"] = max(up)
            out[cap]["p_left_res_end"] = runs[f"{cap}_cycled"]["rows"][-1]["p_left_res"]
    return out


def f5_graded_study(refines: tuple[int, ...] = (1, 2)) -> dict[str, Any]:
    """Post hoc: c_k of L1 on caprock meshes graded towards the base."""
    out: dict[str, Any] = {}
    for r in refines:
        runs = {f"L1_{lab}": run_f5("L1", cyc, refine=r, graded=True)
                for lab, cyc in (("cycled", True), ("control", False))}  # fmt: skip
        out[f"refine_{r}"] = f5_analysis(runs)["L1"]
        out[f"refine_{r}"]["seconds"] = sum(v["seconds"] for v in runs.values())
    ks = list(out)
    for a, b in itertools.pairwise(ks):
        ca, cb_ = np.asarray(out[a]["c_k"]), np.asarray(out[b]["c_k"])
        out[f"diff_{a}_{b}"] = float(np.max(np.abs(ca - cb_)) / np.max(np.abs(cb_)))
    out["passed"] = None  # post hoc study, no criterion
    return out


def mp_f5() -> dict[str, Any]:
    """Controlled comparison: four caprocks × cycled/control at the base mesh
    and Δt; L1 and L2a again on the refined mesh and with Δt/2 for the convergence check."""
    runs: dict[str, dict[str, Any]] = {}
    for cap in CAPROCKS:
        for cycled in (True, False):
            runs[f"{cap}_{'cycled' if cycled else 'control'}"] = run_f5(cap, cycled)
    base = f5_analysis(runs)
    conv: dict[str, Any] = {}
    for label, kw in (("refined", {"refine": 2}), ("half_dt", {"dt_cycle_days": 0.5})):
        rr = {}
        for cap in ("L1", "L2a"):
            for cycled in (True, False):
                rr[f"{cap}_{'cycled' if cycled else 'control'}"] = run_f5(cap, cycled, **kw)
        conv[label] = f5_analysis(rr)
    num = {}
    for label, an in conv.items():
        for cap in ("L1", "L2a"):
            a, b = np.asarray(base[cap]["c_k"]), np.asarray(an[cap]["c_k"])
            num[f"{label}_{cap}"] = float(np.max(np.abs(a - b)) / max(np.max(np.abs(a)), 1e-300))
    out: dict[str, Any] = {
        "analysis": base,
        "convergence_runs": conv,
        "c_k_differences": num,
        "runs": {
            k: {kk: v[kk] for kk in ("rows", "steps", "newton_max", "seconds")}
            for k, v in runs.items()
        },
        "criterion": "MP-F5: c_k differences ≤ 10 % of max |c_k| (mesh and Δt); predictions "
        "P-F1 … P-F3 reported",
    }
    out["passed"] = bool(max(num.values()) <= 0.10)
    return out


# ============================================================================== MP-F3/F4/F6
def _l2a_pair() -> list[Any]:
    """L2a for the two regions of the small case (moduli, β_s = 3α_s, b as the regions)."""
    return [l2a_model(2e9, 1e9, 3.0 * 1e-5, 0.8), l2a_model(5e8, 3e8, 3.0 * 1.5e-5, 0.9)]


def mp_f3() -> dict[str, Any]:
    """Taylor test with L2a in both regions (two-phase, compositional, thermal, mechanics)."""
    from geosimux.verification.thermal_benchmarks import _d6_case_with, _taylor_thermal

    out: dict[str, Any] = {}
    for label, scheme in (
        ("tpfa", {"flux_scheme": "tpfa"}),
        ("mpfa_sheared", {"flux_scheme": "mpfa", "shear": True, "rotated": True}),
    ):
        fv = _d6_case_with(scheme, True, _l2a_pair())
        out[label] = _taylor_thermal(fv, True, deviatoric=True)
    out["criterion"] = "MP-F3: remainder order ≥ 1.9 for every block"
    out["passed"] = bool(
        all(
            min(min(o) for o in v["orders"].values()) >= 1.9
            for v in out.values()
            if isinstance(v, dict)
        )
    )
    return out


def _f4_case() -> Any:
    from geosimux.verification.thermal_benchmarks import _d6_case_with

    fv = _d6_case_with({"flux_scheme": "tpfa"}, True, _l2a_pair())
    fv.mech.initial_effective_stress = np.diag([-12e6, -20e6, -12e6])
    fv.set_initial(
        lambda x: 1e7 - 9.81e3 * (x[1] - 0.5),
        0.2,
        0.0,
        lambda x: 330.0 + 5.0 * np.sin(1.1 * x[0]) * np.cos(1.9 * x[1]),
    )
    return fv


def mp_f4() -> dict[str, Any]:
    """A rejected step restores the constitutive state, S_g^max and the fields exactly; the
    repeated step equals the same step in a fresh run."""
    ref = _f4_case()
    assert ref.step(1e3).converged
    assert ref.step(1e3).converged
    fv = _f4_case()
    assert fv.step(1e3).converged
    before = (
        fv.bridge.checksum(),
        fv.sg_max.x.array.copy(),
        [f.x.array.copy() for f in fv.unknowns],
    )
    fv.newton.max_iterations = 1  # forces a rejected step after a constitutive update
    r = fv.step(1e3)
    rejected = not r.converged
    after = (
        fv.bridge.checksum(),
        fv.sg_max.x.array.copy(),
        [f.x.array.copy() for f in fv.unknowns],
    )
    fv.newton.max_iterations = ref.newton.max_iterations
    assert fv.step(1e3).converged
    same_state = before[0] == after[0]
    same_fields = all(np.array_equal(a, b) for a, b in zip(before[2], after[2], strict=True))
    same_sgmax = np.array_equal(before[1], after[1])
    repeat = {
        "checksum_equal": fv.bridge.checksum() == ref.bridge.checksum(),
        "fields_max_diff": max(
            float(np.max(np.abs(a.x.array - b.x.array)))
            for a, b in zip(fv.unknowns, ref.unknowns, strict=True)
        ),
    }
    out = {
        "step_rejected": rejected,
        "state_restored": same_state,
        "fields_restored": same_fields,
        "sg_max_restored": same_sgmax,
        "repeat": repeat,
        "criterion": "MP-F4: checksums and fields restored bit-identically; repeat = fresh run",
    }
    out["passed"] = bool(
        rejected and same_state and same_fields and same_sgmax and repeat["checksum_equal"]
        and repeat["fields_max_diff"] == 0.0
    )  # fmt: skip
    return out


def f6_dump(path: Path) -> None:
    """MP-F6: the MP-F3 MPFA case stepped with L2a; values sorted by position."""
    from mpi4py import MPI

    from geosimux.verification.thermal_benchmarks import _d6_case_with

    fv = _d6_case_with(
        {"flux_scheme": "mpfa", "shear": True, "rotated": True}, True, _l2a_pair(), n=6
    )
    fv.mech.initial_effective_stress = np.diag([-12e6, -20e6, -12e6])
    fv.set_initial(
        lambda x: 1e7 - 9.81e3 * (x[1] - 0.5),
        0.2,
        0.0,
        lambda x: 330.0 + 5.0 * np.sin(1.1 * x[0]) * np.cos(1.9 * x[1]),
    )
    for _ in range(3):
        r = fv.step(1e3)
        if not r.converged:
            raise RuntimeError(f"MP-F6: {r.reason}")
    cv = fv.cell_values()
    comm = MPI.COMM_WORLD
    g = {k: np.concatenate(comm.allgather(v)) for k, v in cv.items()}
    if comm.rank == 0:
        x = g["x"]
        o = np.lexsort((np.round(x[:, 1], 9), np.round(x[:, 0], 9)))
        np.savez(path, x=x[o], p_l=g["p_l"][o], s_g=g["s_g"][o], x_l=g["x_l"][o], T=g["T"][o])


def mp_f6(workdir: Path = Path("build") / "creep") -> dict[str, Any]:
    """1 vs 2 ranks with L2a (subprocesses with mpirun)."""
    import os
    import subprocess
    import sys

    workdir.mkdir(parents=True, exist_ok=True)
    files = {k: workdir / f"f6_{k}.npz" for k in ("np1", "np2")}
    cmd = [sys.executable, "-m", "geosimux.verification.creep_benchmarks", "f6-dump"]
    env = dict(os.environ)
    subprocess.run([*cmd, str(files["np1"])], check=True, env=env)
    subprocess.run(["mpirun", "-n", "2", *cmd, str(files["np2"])], check=True, env=env)
    a, b = np.load(files["np1"]), np.load(files["np2"])
    diff = {k: _rel(b[k], a[k]) for k in ("p_l", "s_g", "x_l", "T")}
    return {
        "rel_diff": diff,
        "criterion": "MP-F6: ≤ 1e-10 relative",
        "passed": bool(max(diff.values()) <= 1e-10),
    }


# ============================================================================== driver
def run_all(only: list[str] | None = None) -> dict[str, Any]:
    runs: dict[str, Callable[[], dict[str, Any]]] = {
        "MP-F0": mp_f0,
        "MP-F1": mp_f1,
        "MP-F2": mp_f2,
        "MP-F3": mp_f3,
        "MP-F4": mp_f4,
        "MP-F5": mp_f5,
        "F5-graded": f5_graded_study,
        "MP-F6": mp_f6,
    }
    names = only if only else [k for k in runs if k != "F5-graded"]
    out = {}
    for nm in names:
        t0 = time.perf_counter()
        out[nm] = runs[nm]()
        out[nm]["seconds"] = time.perf_counter() - t0
    return out


def main(argv: list[str] | None = None) -> int:
    import sys

    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "f6-dump":
        f6_dump(Path(argv[1]))
        return 0
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--only", default="")
    args = ap.parse_args(argv)
    only = [n.strip() for n in args.only.split(",") if n.strip()] or None
    res = run_all(only)
    for k, v in res.items():
        ok = v.get("passed", True)
        print(k, "no criterion" if ok is None else ("passed" if ok else "FAILED"), flush=True)
    if args.out:
        args.out.mkdir(parents=True, exist_ok=True)
        name = "MP-F.json" if not only else "MP-F_" + "_".join(only) + ".json"
        (args.out / name).write_text(
            json.dumps(res, indent=1, ensure_ascii=False, default=_json_default) + "\n",
            encoding="utf-8",
        )
    return 0 if all(v.get("passed", True) is not False for v in res.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
