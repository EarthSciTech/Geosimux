"""Benchmarks B-P13 … B-P15 of level MC and the Drucker–Prager tension cut-off."""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

import numpy as np

from geosimux.constitutive.mohr_coulomb import MohrCoulomb, MohrCoulombParameters
from geosimux.constitutive.parameters import PoroCouplingParameters
from geosimux.constitutive.plasticity import DruckerPragerParameters, ElastoPlastic
from geosimux.verification.nonlocal_benchmarks import _update
from geosimux.verification.plasticity_benchmarks import ELASTIC, ELASTIC_TH, triaxial
from geosimux.verification.result import BenchmarkResult

PHI, PSI, C0 = 30.0, 10.0, 2.0e6
SIG3 = -10.0e6


def _mc(h: float = 0.0, elastic: Any = ELASTIC, **kw: Any) -> MohrCoulomb:
    return MohrCoulomb(elastic, MohrCoulombParameters(PHI, PSI, C0, h), **kw)


# ----------------------------------------------------------------------------- B-P13
def bp13_triaxial_strengths() -> BenchmarkResult:
    s, c = math.sin(math.radians(PHI)), math.cos(math.radians(PHI))
    sc = (SIG3 * (1.0 + s) - 2.0 * C0 * c) / (1.0 - s)  # compression: axial is σ₃
    se = (SIG3 * (1.0 - s) + 2.0 * C0 * c) / (1.0 + s)  # extension: axial is σ₁
    comp = triaxial(_mc(), -0.02, 200, sigma3=SIG3)
    ext = triaxial(_mc(), 0.02, 200, sigma3=SIG3)
    zc = float(comp.array("effective_stress")[-1][2, 2])
    ze = float(ext.array("effective_stress")[-1][2, 2])
    err = max(abs(zc - sc), abs(ze - se)) / C0
    return BenchmarkResult(
        "B-P13",
        "MC triaxial compression (right edge) and extension (left edge) strengths",
        "max |σ_axial − σ_ref| / c₀",
        err,
        1e-10,
        err <= 1e-10,
        {"compression_Pa": [zc, sc], "extension_Pa": [ze, se]},
    )


# ----------------------------------------------------------------------------- B-P14
def bp14_tangent() -> BenchmarkResult:
    m = _mc(50e6, ELASTIC_TH, poro=PoroCouplingParameters(alpha=0.6, alpha_in=1.0))
    st = {"eps_p": np.diag([4e-4, 4e-4, -9e-4]), "alpha_p": np.array(0.002)}
    S = np.array([[0, 1, 0], [1, 0, 0.5], [0, 0.5, 0]])
    cases_eps = {
        "main": np.diag([3e-3, 0.0, -1.2e-2]) + 1e-4 * S,
        "right_edge": np.diag([3e-3, 3e-3, -1.2e-2]) + 1e-7 * S,
        "left_edge": np.diag([8e-3, -6e-3, -6e-3]) + 1e-7 * S,
        "apex": np.diag([3e-3, 3e-3, 3e-3]) + 1e-5 * S,
    }
    out: dict[str, dict[str, float]] = {}
    for name, eps in cases_eps.items():

        def up(e: np.ndarray, t: float = 330.0, p: float = 3e6) -> Any:
            return _update(m, e, st, t, p, 1.0, None)

        b = up(eps)
        h = 1e-9
        fd = np.zeros((3, 3, 3, 3))
        fdv = np.zeros((3, 3))
        for i in range(3):
            for j in range(i, 3):
                de = np.zeros((3, 3))
                de[i, j] = de[j, i] = 0.5 * h if i != j else h
                rp, rm = up(eps + de), up(eps - de)
                fd[:, :, i, j] = fd[:, :, j, i] = (rp.stress[0] - rm.stress[0]) / (2 * h)
                fdv[i, j] = fdv[j, i] = (
                    rp.inelastic_volumetric_increment[0] - rm.inelastic_volumetric_increment[0]
                ) / (2 * h)
        t = b.tangent[0]
        ts = 0.5 * (t + np.swapaxes(t, 2, 3))
        dv = b.dinelastic_volumetric_dstrain[0]
        fdt = (up(eps, 330.001).stress[0] - up(eps, 329.999).stress[0]) / 0.002
        fdp = (up(eps, 330.0, 3e6 + 10).stress[0] - up(eps, 330.0, 3e6 - 10).stress[0]) / 20.0

        def rel(a: np.ndarray, c: np.ndarray) -> float:
            return float(np.max(np.abs(a - c)) / max(float(np.max(np.abs(c))), 1e-300))

        out[name] = {
            "tangent": rel(fd, ts),
            "dstress_dT": rel(fdt, b.dstress_dtemperature[0]),
            "dstress_dp": rel(fdp, b.dstress_dpressure[0]),
            "dvin_dstrain": rel(fdv, 0.5 * (dv + dv.T)),
            "plastic": float(b.state["alpha_p"][0] > st["alpha_p"]),
        }
    worst = max(v for c in out.values() for k, v in c.items() if k != "plastic")
    plastic = all(c["plastic"] > 0.0 for c in out.values())
    return BenchmarkResult(
        "B-P14",
        "MC tangent, dσ′/dT, dσ′/dp_f, dΔε_v^in/dε vs central differences (main, edges, apex)",
        "max relative error",
        worst,
        1e-6,
        bool(worst <= 1e-6 and plastic),
        {"cases": out, "plastic_in_all_cases": plastic},
    )


# ----------------------------------------------------------------------------- B-P15
def bp15_apex_and_cutoff() -> BenchmarkResult:
    K = ELASTIC.bulk_modulus
    h = 50e6
    s, c, sp = (
        math.sin(math.radians(PHI)),
        math.cos(math.radians(PHI)),
        math.sin(math.radians(PSI)),
    )
    e = 2e-3
    m = _mc(h)
    r = _update(
        m,
        e * np.eye(3),
        {"eps_p": np.zeros((3, 3)), "alpha_p": np.array(0.0)},
        293.15,
        0.0,
        1.0,
        None,
    )
    p_tr = 3.0 * K * e
    dev_v = (p_tr - C0 * c / s) / (K + h * c / sp * c / s)
    p_ref = p_tr - K * dev_v
    err_mc = abs(float(np.trace(r.stress[0])) / 3.0 - p_ref) / C0
    # Drucker–Prager with η̄ = 0: tension cut-off at the apex p″ = ξ c/η
    d = DruckerPragerParameters.from_angles(PHI, 0.0, C0, "outer", h=h)
    ep = ElastoPlastic(ELASTIC, d)
    rc = _update(
        ep,
        e * np.eye(3) + 1e-5 * np.diag([1.0, -0.5, 0.0]),
        {"eps_p": np.zeros((3, 3)), "alpha_p": np.array(0.0)},
        293.15,
        0.0,
        1.0,
        None,
    )
    p_c = float(np.trace(rc.stress[0])) / 3.0
    s_dev = float(np.max(np.abs(rc.stress[0] - p_c * np.eye(3))))
    err_dp = abs(p_c - d.xi * d.c0 / d.eta) / C0
    err = max(err_mc, err_dp, s_dev / C0)
    ok = err <= 1e-12 and float(rc.dissipation[0]) >= 0.0 and float(rc.state["alpha_p"][0]) == 0.0
    return BenchmarkResult(
        "B-P15",
        "MC apex return with hardening (closed form); Drucker–Prager tension cut-off for η̄ = 0",
        "max |p − p_ref| / c₀ (and deviator at the cut-off)",
        err,
        1e-12,
        bool(ok),
        {
            "mc_p_Pa": float(np.trace(r.stress[0])) / 3.0,
            "mc_p_ref_Pa": p_ref,
            "dp_cutoff_p_Pa": p_c,
            "dp_cutoff_dissipation": float(rc.dissipation[0]),
        },
    )


MOHR_COULOMB_REGISTRY: dict[str, Callable[[], BenchmarkResult]] = {
    "B-P13": bp13_triaxial_strengths,
    "B-P14": bp14_tangent,
    "B-P15": bp15_apex_and_cutoff,
}
