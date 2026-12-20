"""B-P16 and B-M6: the nonlocal channel ``alpha`` for creep + DP and for MCC.

Each benchmark checks (a) the fixed point s̄ = s(s̄), found by Newton, against the local model,
and (b) every tangent and channel derivative, including those in s̄, against central
differences (:func:`geosimux.verification.nonlocal_benchmarks.fd_nonlocal`).
"""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

import numpy as np

from geosimux.constitutive.base import ConstitutiveModel
from geosimux.constitutive.camclay import CamClayParameters, ModifiedCamClay
from geosimux.constitutive.creep_plasticity import CreepPlastic
from geosimux.constitutive.parameters import PoroCouplingParameters
from geosimux.verification.camclay_benchmarks import CHI, EL_TH, M_CS
from geosimux.verification.creep_plasticity_benchmarks import PORO, _l3a
from geosimux.verification.nonlocal_benchmarks import SOFT, _update, fd_nonlocal
from geosimux.verification.plasticity_benchmarks import _dp
from geosimux.verification.result import BenchmarkResult


def _fixed_point(
    local: ConstitutiveModel,
    nonloc: ConstitutiveModel,
    eps: np.ndarray,
    st: dict[str, Any],
    temp: float,
    p: float,
    dt: float,
    k0: float,
) -> tuple[float, float, int]:
    """Newton on g(k) = s(k) − k; returns (relative stress difference, k, iterations)."""
    ref = _update(local, eps, st, temp, p, dt, None)
    k, its = k0, 0
    for it_ in range(1, 51):
        its = it_
        r = _update(nonloc, eps, st, temp, p, dt, {"alpha": k})
        src = r.nonlocal_sources["alpha"]
        g = float(src.value[0]) - k
        dg = float(src.d_nonlocal["alpha"][0]) - 1.0
        k -= g / dg
        if abs(g) <= 1e-15:
            break
    r = _update(nonloc, eps, st, temp, p, dt, {"alpha": k})
    err = float(np.max(np.abs(r.stress - ref.stress)) / np.max(np.abs(ref.stress)))
    return err, k, its


# ----------------------------------------------------------------------------- B-P16
def _l3ap(nonlocal_length: float | None) -> CreepPlastic:
    kw: dict[str, Any] = {} if nonlocal_length is None else {"nonlocal_length": nonlocal_length}
    return CreepPlastic(_l3a(), _dp(**SOFT), PORO, **kw)


def bp16_nonlocal_creep_plastic() -> BenchmarkResult:
    local, nonloc = _l3ap(None), _l3ap(0.01)
    st = {k: v[0] for k, v in local.initial_state(1).items()}
    st.update(
        {
            "eps_cr": np.diag([1e-4, 1e-4, -2e-4]),
            "gamma": np.array(2e-4),
            "eps_p": np.diag([4e-4, 4e-4, -9e-4]),
            "alpha_p": np.array(0.002),
            "X": np.array([[1e6, 2e5, 0.0], [2e5, -3e6, 1e5], [0.0, 1e5, 2e6]]),
        }
    )
    eps = np.diag([2e-3, 1.5e-3, -1.2e-2]) + 3e-4 * np.array([[0, 1, 0], [1, 0, 0.5], [0, 0.5, 0]])
    fp_err, k, its = _fixed_point(local, nonloc, eps, st, 330.0, 3e6, 60.0, 0.002)
    fd = fd_nonlocal(nonloc, eps, st, 330.0, 3e6, 60.0, {"alpha": 0.003}, "alpha")
    worst = max(v for key, v in fd.items() if key != "plastic_or_growing")
    plastic = fd["plastic_or_growing"] > 0.0
    return BenchmarkResult(
        "B-P16",
        "Nonlocal creep + Drucker–Prager (L3aP, softening): fixed point = local; FD tangents",
        "max(fixed-point stress difference / 1e-10, FD error / 1e-6)",
        max(fp_err / 1e-10, worst / 1e-6),
        1.0,
        bool(fp_err <= 1e-10 and worst <= 1e-6 and plastic),
        {"fixed_point_rel": fp_err, "alpha_fixed_point": k, "iterations": its, "fd": fd},
    )


# ----------------------------------------------------------------------------- B-M6
def _mcc(nonlocal_length: float | None) -> ModifiedCamClay:
    poro = PoroCouplingParameters(alpha=0.6, alpha_in=1.0)
    kw: dict[str, Any] = {} if nonlocal_length is None else {"nonlocal_length": nonlocal_length}
    return ModifiedCamClay(EL_TH, CamClayParameters(M_CS, CHI, 250e3), poro, **kw)


def bm6_nonlocal_mcc() -> BenchmarkResult:
    local, nonloc = _mcc(None), _mcc(0.01)
    eps_p = np.diag([-1e-3, -1e-3, -2e-3])
    evc = -float(np.trace(eps_p))
    # a state consistent with the total form: p_c,n = p_c0 exp(ε_vc,n/χ)
    st = {"eps_p": eps_p, "p_c": np.array(250e3 * math.exp(evc / CHI))}
    shear = 1e-4 * np.array([[0, 1, 0], [1, 0, 0.5], [0, 0.5, 0]])
    cases: dict[str, Any] = {}
    worst_fp, worst_fd, plastic = 0.0, 0.0, True
    for name, eps in (
        ("wet_side", np.diag([-4e-3, -4e-3, -1.2e-2]) + shear),
        ("dry_side", np.diag([4e-3, 4e-3, -2.4e-2]) + shear),
    ):
        fp_err, k, its = _fixed_point(local, nonloc, eps, st, 300.0, 1e5, 1.0, evc)
        fd = fd_nonlocal(nonloc, eps, st, 300.0, 1e5, 1.0, {"alpha": evc + 1e-4}, "alpha")
        cases[name] = {"fixed_point_rel": fp_err, "evc_fixed_point": k, "iterations": its, "fd": fd}
        worst_fp = max(worst_fp, fp_err)
        worst_fd = max(worst_fd, max(v for key, v in fd.items() if key != "plastic_or_growing"))
        plastic = plastic and fd["plastic_or_growing"] > 0.0
    return BenchmarkResult(
        "B-M6",
        "Nonlocal MCC (wet and dry side): fixed point = local; FD tangents",
        "max(fixed-point stress difference / 1e-10, FD error / 1e-6)",
        max(worst_fp / 1e-10, worst_fd / 1e-6),
        1.0,
        bool(worst_fp <= 1e-10 and worst_fd <= 1e-6 and plastic),
        {"cases": cases, "plastic_in_all_cases": plastic},
    )


NONLOCAL_II_REGISTRY: dict[str, Callable[[], BenchmarkResult]] = {
    "B-P16": bp16_nonlocal_creep_plastic,
    "B-M6": bm6_nonlocal_mcc,
}
