"""FEM benchmarks F-P2 (nonlocal softening plasticity) and F-D5 (nonlocal dilatant damage).

The bar with ν = 0 and η = ξ = η̄ = √3/2, so the 3D problem is exactly the 1D
problem of :mod:`geosimux.verification.softening_reference`. The criteria (a)–(d)
were fixed before the runs.
"""

from __future__ import annotations

import math
import tempfile
from pathlib import Path
from typing import Any, Literal

import numpy as np
import yaml

from geosimux.verification.damage_fem import BASE_MATERIAL, ROOT, _bar_config
from geosimux.verification.result import BenchmarkResult
from geosimux.verification.softening_reference import SofteningBar, solve_softening_bar

Mode = Literal["plastic", "dilatant"]
ETA = math.sqrt(3.0) / 2.0
U_END: dict[str, float] = {"plastic": 0.35e-3, "dilatant": 1.2e-3}
"""End displacement per mode. F-P2 stops at 0.35 mm (stress about 2.5 % of the peak in the
1D reference): smoke runs showed a period-2 Newton oscillation in the FEM far tail (stress
below 0.3 % of the peak, u ≈ 0.42 mm), decided before any verification run."""


def _bar(mode: Mode) -> SofteningBar:
    return SofteningBar(over_nonlocal=2.0, u_end=U_END[mode])


def _material(path: Path, c0: float, mode: Mode, bar: SofteningBar) -> None:
    mat = yaml.safe_load(BASE_MATERIAL.read_text(encoding="utf-8"))
    mat["material_id"] = path.stem
    mat["description"] = f"synthetic nonlocal softening bar ({mode})"
    mat["elastic"] = {"K_d": bar.young / 3.0, "G": bar.young / 2.0}
    plast: dict[str, Any] = {"match": "direct", "eta": ETA, "xi": ETA, "eta_bar": ETA}
    plast["cohesion"] = c0
    con: dict[str, Any] = {"level": "EP", "plasticity": plast}
    if mode == "plastic":
        plast.update(
            {
                "hardening": "exponential",
                "alpha_s": bar.kappa_s,
                "c_res": bar.c_res,
                "regularisation": "gradient",
                "length": bar.length_scale,
                "over_nonlocal": bar.over_nonlocal,
            }
        )
    else:
        plast.update({"hardening": "linear", "H": bar.h_hardening})
        con["damage"] = {
            "regularisation": "gradient",
            "length": bar.length_scale,
            "over_nonlocal": bar.over_nonlocal,
            "dilatant": {"zeta0": bar.zeta0, "zeta_D": bar.zeta_d, "D_max": bar.d_max},
            "D_max": 1.0 - 1e-6,
        }
    mat["constitutive"] = con
    path.write_text(yaml.safe_dump(mat), encoding="utf-8")


def softening_bar(mode: Mode, n: int, steps: int = 800) -> dict[str, Any]:
    """Run the FEM bar; energy per area, force history and plastic-zone width (ᾱ > 1e-6)."""
    from geosimux.driver.fem3d import build_problem
    from geosimux.solvers.time_control import TimeStepPolicy

    bar = _bar(mode)
    if abs(bar.z_weak * n / bar.bar_length - round(bar.z_weak * n / bar.bar_length)) > 1e-9:
        raise ValueError("n must place a cell boundary at z_weak (a multiple of 16)")
    with tempfile.TemporaryDirectory() as tmp:
        mats = (Path(tmp) / "bar.yaml", Path(tmp) / "weak.yaml")
        _material(mats[0], bar.c0, mode, bar)
        _material(mats[1], bar.weak * bar.c0, mode, bar)
        cfg = _bar_config(n, mats, bar.u_end)
        cfg["name"] = f"softening_{mode}_{n}"
        cfg["layers"][0]["z_max"] = bar.z_weak
        cfg["layers"][1]["z_min"] = bar.z_weak
        prob, _i, _t = build_problem(cfg, ROOT)
    expected = "Ga" if mode == "plastic" else "Gz"
    if expected not in prob.fields:
        raise RuntimeError(f"nonlocal field {expected!r} missing: {prob.fields}")
    out = prob.try_step(0.0, 0.0)
    if not out.converged:
        raise RuntimeError(f"{mode} bar: initial step failed")
    prob.commit(0.0)
    us, force = [0.0], [0.0]

    def on_accept(t: float, _m: Any) -> None:
        res = prob.bridge.last_results["bar"]
        us.append(t * bar.u_end)
        force.append(float(np.mean(res.stress[:, 2, 2])))

    dt = 1.0 / steps
    policy = TimeStepPolicy(dt_initial=dt, dt_min=dt * 1e-6, dt_max=dt, max_dgamma=1.0)
    report = prob.run(1.0, policy, on_accept)
    if abs(prob.t - 1.0) > 1e-12:
        return {"converged": False, "failed_at": float(prob.t), "n": n, "mode": mode}
    zone, kmax = 0.0, 0.0
    for rd in prob.bridge.regions:
        a = np.asarray(rd.store.committed_view()["alpha_p"])
        z = prob.bridge.quadrature_coordinates(rd)[:, 2]
        if np.any(a > 1e-6):
            zone = max(zone, float(np.max(z[a > 1e-6])))
        kmax = max(kmax, float(np.max(a)) if a.size else 0.0)
    u, f = np.asarray(us), np.asarray(force)
    return {
        "converged": True,
        "mode": mode,
        "n": n,
        "h_m": bar.bar_length / n,
        "energy_J_per_m2": float(np.trapezoid(f, u)),
        "peak_Pa": float(np.max(f)),
        "final_Pa": float(f[-1]),
        "zone_width_m": zone,
        "max_plastic_strain": kmax,
        "accepted_steps": int(report.n_accepted),
        "rejected_steps": int(report.n_rejected),
        "u": u.tolist(),
        "force": f.tolist(),
    }


def reference(mode: Mode) -> dict[str, Any]:
    """The 1D reference (N = 400, 800 steps)."""
    return solve_softening_bar(_bar(mode), mode, 400, 800)


def evaluate_bar(
    bid: str, title: str, runs: dict[int, dict[str, Any]], ref: dict[str, Any]
) -> BenchmarkResult:
    """Criteria (a)–(d) from runs keyed by n and the 1D reference."""
    ns = sorted(runs)
    fine, mid, coarse = runs[ns[-1]], runs[ns[-2]], runs[ns[0]]
    ok_a = all(r["converged"] for r in runs.values())
    details: dict[str, Any] = {
        "runs": {
            str(k): {a: b for a, b in v.items() if a not in ("u", "force")} for k, v in runs.items()
        },
        "reference": {a: b for a, b in ref.items() if a not in ("u", "force")},
        "criterion_a": ok_a,
    }
    err_c = math.inf
    if ok_a:
        w_fine, w_ref = fine["energy_J_per_m2"], ref["energy_J_per_m2"]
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
        bid,
        title,
        "relative energy error of the finest mesh vs the 1D reference",
        err_c,
        0.02,
        ok,
        details,
    )


def f_p2(ns: tuple[int, ...] = (32, 64, 128)) -> BenchmarkResult:
    runs = {n: softening_bar("plastic", n) for n in ns}
    return evaluate_bar(
        "F-P2",
        "FEM nonlocal softening plasticity bar: mesh objectivity and 1D reference",
        runs,
        reference("plastic"),
    )


def f_d5(ns: tuple[int, ...] = (32, 64, 128)) -> BenchmarkResult:
    runs = {n: softening_bar("dilatant", n) for n in ns}
    return evaluate_bar(
        "F-D5",
        "FEM nonlocal dilatant damage bar: mesh objectivity and 1D reference",
        runs,
        reference("dilatant"),
    )
