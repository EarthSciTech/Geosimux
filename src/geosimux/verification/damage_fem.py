"""FEM benchmarks F-D1 and F-D2 of the damage model.

F-D1: a bar 1 × 1 × L (L = 0.25 m, below the snap-back length E G_f/f_t² + h) in uniaxial
tension under displacement control, n cells along z, the bottom cell weakened (f_t − 5 %). With
the crack band, the energy dissipated per unit area equals G_f for every n; with h fixed at
L/16 (negative control) it is n/16 × G_f.

F-D2: steady flow through two layers in series, the lower one with a permeability factor of 4
(a test-double model with a constant factor). The interface pressure is the series value.
"""

from __future__ import annotations

import math
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from geosimux.constitutive.thermoelastic import ThermoElastic
from geosimux.verification.result import BenchmarkResult

ROOT = Path(__file__).resolve().parents[3]
BASE_MATERIAL = ROOT / "configs" / "materials" / "synthetic_caprock_L1.yaml"
L_BAR, F_T, G_F = 0.25, 2.0e6, 200.0
H_CONTROL = L_BAR / 16  # negative control: h fixed at the finest cell (no snap-back)


def _material(path: Path, f_t: float, band: str, h_ref: float = L_BAR, eta_d: float = 0.0) -> None:
    mat = yaml.safe_load(BASE_MATERIAL.read_text(encoding="utf-8"))
    mat["material_id"] = path.stem
    mat["description"] = "synthetic tensile-damage bar (F-D1)"
    mat["constitutive"] = {
        "level": "L0",
        "damage": {
            "tensile": {"f_t": f_t, "G_f": G_F},
            "D_max": 1.0 - 1e-6,
            "band_width": band,
            "h_ref": h_ref,
            "eta_D": eta_d,
        },
    }
    path.write_text(yaml.safe_dump(mat), encoding="utf-8")


def _bar_config(n: int, mats: tuple[Path, Path], u_end: float) -> dict[str, Any]:
    h = L_BAR / n
    return {
        "name": f"fd1_bar_{n}",
        "geometry": {"type": "box", "lengths": [1.0, 1.0, L_BAR], "cells": [1, 1, n]},
        "layers": [
            {"name": "weak", "material": str(mats[1]), "z_max": h},
            {"name": "bar", "material": str(mats[0]), "z_min": h},
        ],
        "settings": {"fields": ["M"], "max_newton": 30},
        "initial": {"stress": {"type": "uniform", "tensor": [[0.0] * 3 for _ in range(3)]}},
        "boundaries": {
            "x0": {"plane": [0, 0.0]},
            "y0": {"plane": [1, 0.0]},
            "bottom": {"plane": [2, 0.0]},
            "top": {"plane": [2, L_BAR]},
        },
        "conditions": [
            {"boundary": "x0", "type": "roller", "component": "x"},
            {"boundary": "y0", "type": "roller", "component": "y"},
            {"boundary": "bottom", "type": "roller", "component": "z"},
            {
                "boundary": "top",
                "type": "displacement",
                "component": "z",
                "value": {"type": "piecewise", "times": [0.0, 1.0], "values": [0.0, u_end]},
            },
        ],
        "time": {"t_end": 1.0},
    }


def bar_energy(
    n: int, band: str = "projected", steps: int = 400, eta_d: float = 0.0
) -> dict[str, Any]:
    """Run the F-D1 bar; return the dissipated energy per area and the force history."""
    from geosimux.driver.fem3d import build_problem
    from geosimux.solvers.time_control import TimeStepPolicy

    u_end = 1.2e-3
    h_ref = L_BAR if band == "projected" else H_CONTROL
    with tempfile.TemporaryDirectory() as tmp:
        mats = (Path(tmp) / "bar.yaml", Path(tmp) / "weak.yaml")
        _material(mats[0], F_T, band, h_ref, eta_d)
        _material(mats[1], 0.95 * F_T, band, h_ref, eta_d)
        prob, _i, _t = build_problem(_bar_config(n, mats, u_end), ROOT)
    out = prob.try_step(0.0, 0.0)
    if not out.converged:
        raise RuntimeError("F-D1: initial step failed")
    prob.commit(0.0)
    us, force = [0.0], [0.0]

    def on_accept(t: float, _m: Any) -> None:
        # uniform σ_zz along the bar (1D equilibrium): mean over the intact layer
        res = prob.bridge.last_results["bar"]
        us.append(t * u_end)
        force.append(float(np.mean(res.stress[:, 2, 2])))

    dt = 1.0 / steps
    policy = TimeStepPolicy(dt_initial=dt, dt_min=dt * 1e-6, dt_max=dt, max_dgamma=1.0)
    report = prob.run(1.0, policy, on_accept)
    if abs(prob.t - 1.0) > 1e-12:
        return {"converged": False, "failed_at": float(prob.t)}
    u = np.asarray(us)
    f = np.asarray(force)
    work = float(np.trapezoid(f, u))  # per unit area (cross-section 1 m²)
    d_weak = float(np.max(prob.bridge.regions[0].store.committed_view()["D"]))
    d_bar = float(np.max(prob.bridge.regions[1].store.committed_view()["D"]))
    return {
        "converged": True,
        "energy_J_per_m2": work,
        "peak_Pa": float(np.max(f)),
        "final_over_peak": float(f[-1] / np.max(f)),
        "D_weak": d_weak,
        "D_intact_max": d_bar,
        "h_m": L_BAR / n,
        "accepted_steps": int(report.n_accepted),
        "rejected_steps": int(report.n_rejected),
    }


def f_d1(ns: tuple[int, ...] = (4, 8, 16)) -> BenchmarkResult:
    reg = {n: bar_energy(n, "projected") for n in ns}
    ctl = {n: bar_energy(n, "reference") for n in ns}
    errs = {
        n: abs(r["energy_J_per_m2"] - G_F) / G_F if r["converged"] else math.inf
        for n, r in reg.items()
    }
    ctl_errs = {
        n: abs(r["energy_J_per_m2"] - G_F) / G_F if r["converged"] else math.inf
        for n, r in ctl.items()
    }
    localised = all(r.get("D_intact_max", 1.0) == 0.0 for r in reg.values())
    ok = max(errs.values()) <= 0.03 and max(ctl_errs.values()) > 0.30 and localised
    return BenchmarkResult(
        "F-D1",
        "FEM bar in tension: dissipated energy per area = G_f for every mesh (crack band)",
        "max relative energy error over n = 4, 8, 16",
        max(errs.values()),
        0.03,
        ok,
        {
            "regularised": {str(k): v for k, v in reg.items()},
            "negative_control": {str(k): v for k, v in ctl.items()},
            "errors": {str(k): v for k, v in errs.items()},
            "control_errors": {str(k): v for k, v in ctl_errs.items()},
            "damage_only_in_weak_cell": localised,
        },
    )


class ConstantFactorElastic(ThermoElastic):
    """Test double: L0 with a constant permeability factor (F-D2 only)."""

    provides_permeability_factor = True

    def __init__(self, elastic: Any, factor: float) -> None:
        super().__init__(elastic)
        self.factor = factor

    def update(self, inputs: Any, state_n: Any) -> Any:
        res = super().update(inputs, state_n)
        res.permeability_factor = np.full(inputs.n_points, self.factor)
        return res


def f_d2(factor: float = 4.0) -> BenchmarkResult:
    """Two layers in series (lower with ``factor``): interface pressure = series value."""
    from mpi4py import MPI

    from geosimux.config.loader import load_material
    from geosimux.constitutive.registry import build_model
    from geosimux.coupling.materials import Region, cells_where, properties_from_material
    from geosimux.coupling.thm_problem import THMProblem, THMSettings
    from geosimux.geometry import structured as st
    from geosimux.geometry.structured import boundary_facets
    from geosimux.io.thm_output import point_value

    msh = st.box(MPI.COMM_WORLD, [1.0, 1.0, 1.0], [1, 1, 8], cell="hexahedron")
    mat = load_material(BASE_MATERIAL)
    props = properties_from_material(mat, k0=1e-14, c_k=0.0)  # constant k: exact series value
    elastic = build_model(mat).elastic  # type: ignore[attr-defined]
    lower = cells_where(msh, lambda x: x[2] < 0.5)
    upper = cells_where(msh, lambda x: x[2] >= 0.5)
    regions = [
        Region("lower", lower, ConstantFactorElastic(elastic, factor), props, tag=1),
        Region("upper", upper, ThermoElastic(elastic), props, tag=2),
    ]
    settings = THMSettings("three_dimensional", fields=("M", "H"))
    prob = THMProblem(msh, regions, settings, [])
    planes = {"x0": (0, 0.0), "x1": (0, 1.0), "y0": (1, 0.0), "y1": (1, 1.0)}
    for name, (ax, val) in {**planes, "z0": (2, 0.0), "z1": (2, 1.0)}.items():

        def on_plane(x: np.ndarray, a: int = ax, v: float = val) -> np.ndarray:
            return np.asarray(np.isclose(x[a], v))

        prob.boundary(name, boundary_facets(msh, on_plane))
    for name, (ax, _) in planes.items():
        prob.add_dirichlet("M", name, 0.0, component=ax)
    prob.add_dirichlet("M", "z0", 0.0, component=2)
    prob.add_dirichlet("M", "z1", 0.0, component=2)
    p_bot, p_top = 2.0e6, 1.0e6
    prob.add_dirichlet("H", "z0", p_bot)
    prob.add_dirichlet("H", "z1", p_top)
    prob.set_initial_state(stress=np.zeros((3, 3)), pressure=p_top, temperature=None)
    t = 0.0
    out = prob.try_step(0.0, 0.0)
    prob.commit(0.0)
    for k in range(40):
        t1 = 10.0 * 2.0**k
        out = prob.try_step(t, t1)
        if not out.converged:
            raise RuntimeError("F-D2 step failed")
        prob.commit(t1)
        t = t1
        if t1 > 1e6:
            break
    p_mid = point_value("H", (0.5, 0.5, 0.5))(prob)
    expected = p_bot + (p_top - p_bot) * (1.0 / factor) / (1.0 / factor + 1.0)
    err = abs(p_mid - expected) / abs(p_bot - p_top)
    return BenchmarkResult(
        "F-D2",
        "FEM permeability factor: steady series flow through layers with k×4 and k×1",
        "relative error of the interface pressure",
        err,
        1e-8,
        err <= 1e-8,
        {"p_interface_Pa": p_mid, "expected_Pa": expected, "factor": factor},
    )


# ============================================================================ gradient
def _gradient_material(path: Path, f_t: float, bar: Any) -> None:
    """L0 with ν = 0 (K = E/3, G = E/2) and gradient-enhanced tensile damage."""
    mat = yaml.safe_load(BASE_MATERIAL.read_text(encoding="utf-8"))
    mat["material_id"] = path.stem
    mat["description"] = "synthetic gradient-damage bar (F-D3, F-D4)"
    mat["elastic"] = {"K_d": bar.young / 3.0, "G": bar.young / 2.0}
    mat["constitutive"] = {
        "level": "L0",
        "damage": {
            "regularisation": "gradient",
            "length": bar.length_scale,
            "tensile": {"f_t": f_t, "kappa_s": bar.kappa_s},
            "D_max": bar.d_max,
        },
    }
    path.write_text(yaml.safe_dump(mat), encoding="utf-8")


def gradient_bar(
    n: int, steps: int = 800, *, weak: bool = True, u_end: float | None = None
) -> dict[str, Any]:
    """The F-D3 bar (or, with ``weak=False``, the F-D4 patch) with gradient damage.

    Returns the energy per area, the force history, the damage-zone width (largest z of a
    quadrature point with D > 0.01) and, at the end, max |ē − ε_eq| over the points.
    """
    from geosimux.driver.fem3d import build_problem
    from geosimux.solvers.time_control import TimeStepPolicy
    from geosimux.verification.gradient_reference import GradientBar

    bar = GradientBar()
    u_max = bar.u_end if u_end is None else u_end
    z_weak = bar.z_weak
    if abs(z_weak * n / bar.bar_length - round(z_weak * n / bar.bar_length)) > 1e-9:
        raise ValueError("n must place a cell boundary at z_weak (a multiple of 16)")
    with tempfile.TemporaryDirectory() as tmp:
        mats = (Path(tmp) / "bar.yaml", Path(tmp) / "weak.yaml")
        _gradient_material(mats[0], bar.f_t, bar)
        _gradient_material(mats[1], (bar.weak if weak else 1.0) * bar.f_t, bar)
        cfg = _bar_config(n, mats, u_max)
        cfg["name"] = f"fd3_bar_{n}"
        cfg["layers"][0]["z_max"] = z_weak
        cfg["layers"][1]["z_min"] = z_weak
        prob, _i, _t = build_problem(cfg, ROOT)
    if "G" not in prob.fields:
        raise RuntimeError("gradient damage did not add the field 'G'")
    out = prob.try_step(0.0, 0.0)
    if not out.converged:
        raise RuntimeError("F-D3: initial step failed")
    prob.commit(0.0)
    us, force = [0.0], [0.0]

    def on_accept(t: float, _m: Any) -> None:
        res = prob.bridge.last_results["bar"]
        us.append(t * u_max)
        force.append(float(np.mean(res.stress[:, 2, 2])))

    dt = 1.0 / steps
    policy = TimeStepPolicy(dt_initial=dt, dt_min=dt * 1e-6, dt_max=dt, max_dgamma=1.0)
    report = prob.run(1.0, policy, on_accept)
    if abs(prob.t - 1.0) > 1e-12:
        return {"converged": False, "failed_at": float(prob.t), "n": n}
    u = np.asarray(us)
    f = np.asarray(force)
    zone = 0.0
    gap = 0.0
    for rd in prob.bridge.regions:
        d = np.asarray(rd.store.committed_view()["D"])
        z = prob.bridge.quadrature_coordinates(rd)[:, 2]
        if np.any(d > 0.01):
            zone = max(zone, float(np.max(z[d > 0.01])))
        ebar = prob.bridge._get("nl_eq", rd.blocks)[:, 0]
        eeq = prob.bridge._get("src_eq", rd.blocks)[:, 0]
        gap = max(gap, float(np.max(np.abs(ebar - eeq))) if ebar.size else 0.0)
    return {
        "converged": True,
        "n": n,
        "h_m": bar.bar_length / n,
        "energy_J_per_m2": float(np.trapezoid(f, u)),
        "peak_Pa": float(np.max(f)),
        "final_Pa": float(f[-1]),
        "zone_width_m": zone,
        "max_abs_ebar_minus_eeq": gap,
        "accepted_steps": int(report.n_accepted),
        "rejected_steps": int(report.n_rejected),
        "u": u.tolist(),
        "force": f.tolist(),
    }


def f_d3(ns: tuple[int, ...] = (32, 64, 128), steps: int = 800) -> BenchmarkResult:
    """Gradient bar: mesh objectivity and agreement with the 1D reference."""
    from geosimux.verification.gradient_reference import GradientBar, solve_bar

    runs = {n: gradient_bar(n, steps) for n in ns}
    return evaluate_f_d3(runs, solve_bar(GradientBar(), 800, 800))


def evaluate_f_d3(runs: dict[int, dict[str, Any]], ref: dict[str, Any]) -> BenchmarkResult:
    """Criteria (a)–(d) of F-D3 from bar runs keyed by n and the 1D reference."""
    ns = sorted(runs)
    fine, mid, coarse = runs[ns[-1]], runs[ns[-2]], runs[ns[0]]
    ok_a = all(r["converged"] for r in runs.values())
    w_ref = ref["energy_J_per_m2"]
    details: dict[str, Any] = {
        "runs": {
            str(k): {a: b for a, b in v.items() if a not in ("u", "force")} for k, v in runs.items()
        },
        "reference": {a: b for a, b in ref.items() if a not in ("u", "force")},
        "criterion_a": ok_a,
    }
    err_c = math.inf
    if ok_a:
        w_fine = fine["energy_J_per_m2"]
        d_mid = abs(mid["energy_J_per_m2"] - w_fine) / w_fine
        d_coarse = abs(coarse["energy_J_per_m2"] - w_fine) / w_fine
        err_c = abs(w_fine - w_ref) / w_ref
        width_tol = 2.0 * fine["h_m"] + 1e-3
        err_d = abs(fine["zone_width_m"] - ref["zone_width_m"])
        details.update(
            {
                "energy_J_per_m2": {str(k): v["energy_J_per_m2"] for k, v in runs.items()},
                "rel_diff_mid_fine": d_mid,
                "rel_diff_coarse_fine": d_coarse,
                "rel_error_vs_reference": err_c,
                "zone_width_error_m": err_d,
                "zone_width_tolerance_m": width_tol,
                "criterion_b": d_mid <= 0.02 and d_coarse <= 0.05,
                "criterion_c": err_c <= 0.02,
                "criterion_d": err_d <= width_tol,
            }
        )
    ok = bool(
        ok_a
        and details.get("criterion_b")
        and details.get("criterion_c")
        and details.get("criterion_d")
    )
    return BenchmarkResult(
        "F-D3",
        "FEM gradient-damage bar: mesh-objective energy and the independent 1D reference",
        "relative energy error of the finest mesh against the 1D reference",
        err_c,
        0.02,
        ok,
        details,
    )


def f_d4(n: int = 32) -> BenchmarkResult:
    """Homogeneous patch: ē = ε_eq in uniform pre-peak tension."""
    from geosimux.verification.gradient_reference import GradientBar

    bar = GradientBar()
    k0 = bar.f_t / bar.young
    r = gradient_bar(n, steps=10, weak=False, u_end=0.9 * k0 * bar.bar_length)
    gap = r.get("max_abs_ebar_minus_eeq", math.inf) if r["converged"] else math.inf
    tol = 1e-10 * k0
    return BenchmarkResult(
        "F-D4",
        "FEM gradient damage, homogeneous patch: ē equals the local ε_eq",
        "max |ē − ε_eq| over the quadrature points",
        gap,
        tol,
        gap <= tol,
        {a: b for a, b in r.items() if a not in ("u", "force")},
    )
