"""Material-point benchmarks B-M1 … B-M5 of level MCC."""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

import numpy as np
from scipy import optimize

from geosimux.constitutive.base import ConstitutiveInputs, ConstitutiveModel, ConstitutiveResult
from geosimux.constitutive.camclay import CamClayParameters, ModifiedCamClay
from geosimux.constitutive.parameters import PoroCouplingParameters, ThermoElasticParameters
from geosimux.constitutive.thermoelastic import ThermoElastic
from geosimux.verification.plasticity_benchmarks import T_REF, triaxial
from geosimux.verification.result import BenchmarkResult

K_C, G_C = 50.0e6, 30.0e6  # synthetic soft-clay moduli
EL = ThermoElasticParameters(K_C, G_C, 0.0, T_REF)
EL_TH = ThermoElasticParameters(K_C, G_C, 3.0e-5, T_REF)
M_CS, CHI = 1.0, 0.02


def _model(p_c0: float, elastic: ThermoElasticParameters = EL, **kw: Any) -> ModifiedCamClay:
    return ModifiedCamClay(elastic, CamClayParameters(M_CS, CHI, p_c0), **kw)


def _path(
    model: ConstitutiveModel, strains: np.ndarray, temp: float = T_REF, pf: float = 0.0
) -> list[ConstitutiveResult]:
    """Strain-controlled path, committing every step (Δt = 1 s)."""
    state = model.initial_state(1)
    out = []
    for eps in strains:
        r = model.update(
            ConstitutiveInputs(eps[None], np.array([temp]), np.array([pf]), 1.0), state
        )
        state = r.state
        out.append(r)
    return out


def _pq(sig: np.ndarray) -> tuple[float, float]:
    p = -float(np.trace(sig)) / 3.0
    s = sig + p * np.eye(3)
    return p, math.sqrt(1.5) * float(np.sqrt(np.sum(s * s)))


# ----------------------------------------------------------------------------- B-M1
def bm1_isotropic_compression() -> BenchmarkResult:
    pc0 = 200e3
    model = _model(pc0)
    ev = np.linspace(0.0, 0.03, 301)[1:]  # compaction ε_vc
    res = _path(model, np.array([-(e / 3.0) * np.eye(3) for e in ev]))
    p_num = np.array([_pq(r.stress[0])[0] for r in res])

    def p_ref(e: float) -> float:
        if e * K_C <= pc0:
            return e * K_C
        return float(
            optimize.brentq(
                lambda p: p / K_C + CHI * math.log(p / pc0) - e,
                pc0,
                e * K_C,
                xtol=1e-14,
                rtol=1e-15,
            )
        )

    ref = np.array([p_ref(e) for e in ev])
    err = float(np.max(np.abs(p_num - ref) / ref))
    return BenchmarkResult(
        "B-M1",
        "MCC isotropic compression: virgin line ε_vc = p/K + χ ln(p/p_c0)",
        "max |p − p_ref| / p_ref over every step",
        err,
        1e-10,
        err <= 1e-10,
        {"p_end_Pa": float(p_num[-1]), "p_c_end_Pa": float(res[-1].state["p_c"][0])},
    )


# ----------------------------------------------------------------------------- B-M2
def _undrained(n: int = 400, e_a: float = 0.2) -> tuple[list[ConstitutiveResult], float]:
    p0, pc0 = 150e3, 200e3
    model = _model(pc0)
    iso = -(p0 / K_C / 3.0) * np.eye(3)  # elastic isotropic state p0
    dev = np.diag([0.5, 0.5, -1.0])  # isochoric axial compression
    strains = [iso] + [iso + (e_a * k / n) * dev for k in range(1, n + 1)]
    return _path(model, np.array(strains)), p0


def bm2_undrained_path() -> BenchmarkResult:
    res, p0 = _undrained()
    pc0 = 200e3
    errs, final = [], (0.0, 0.0)
    for r in res[1:]:
        p, q = _pq(r.stress[0])
        final = (p, q)
        if r.state["p_c"][0] > pc0 * (1.0 + 1e-14) or r.state["p_c"][0] < pc0 * (1.0 - 1e-14):
            q_cf = M_CS * math.sqrt(p * (pc0 * math.exp((p0 - p) / (K_C * CHI)) - p))
            errs.append(abs(q - q_cf) / q_cf)
    err = max(errs) if errs else math.inf
    cs = abs(final[1] / final[0] - M_CS) / M_CS
    ok = err <= 1e-10 and cs <= 1e-3 and len(errs) > 10
    return BenchmarkResult(
        "B-M2",
        "MCC undrained triaxial: plastic states on the closed-form effective stress path",
        "max relative error of q on the path",
        err,
        1e-10,
        bool(ok),
        {"plastic_steps": len(errs), "q_over_p_end": final[1] / final[0], "cs_error": cs},
    )


# ----------------------------------------------------------------------------- B-M3
def bm3_drained_critical_state() -> BenchmarkResult:
    model = _model(150e3)
    res = triaxial(model, -0.2, 2000, sigma3=-100e3)
    sig = res.array("effective_stress")[-1]
    p, q = _pq(sig)
    pc = float(res.array("p_c")[-1])
    e1 = abs(q / p - M_CS) / M_CS
    e2 = abs(pc - 2.0 * p) / (2.0 * p)
    err = max(e1, e2)
    return BenchmarkResult(
        "B-M3",
        "MCC drained triaxial compression reaches the critical state",
        "max(|q/p − M|/M, |p_c − 2p|/(2p)) at ε_a = 20 %",
        err,
        1e-3,
        err <= 1e-3,
        {"p_Pa": p, "q_Pa": q, "p_c_Pa": pc},
    )


# ----------------------------------------------------------------------------- B-M4
def _fd(model: ModifiedCamClay, eps: np.ndarray, st: dict[str, np.ndarray]) -> dict[str, float]:
    temp, pf = 300.0, 1e5

    def up(e: np.ndarray, t: float = temp, pp: float = pf) -> ConstitutiveResult:
        return model.update(
            ConstitutiveInputs(e[None], np.array([t]), np.array([pp]), 1.0),
            {k: np.asarray(v, dtype=float)[None] for k, v in st.items()},
        )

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
    fdt = (up(eps, temp + 1e-3).stress[0] - up(eps, temp - 1e-3).stress[0]) / 2e-3
    fdp = (up(eps, temp, pf + 10.0).stress[0] - up(eps, temp, pf - 10.0).stress[0]) / 20.0

    def rel(a: np.ndarray, c: np.ndarray) -> float:
        return float(np.max(np.abs(a - c)) / max(float(np.max(np.abs(c))), 1e-300))

    return {
        "tangent": rel(fd, ts),
        "dstress_dT": rel(fdt, b.dstress_dtemperature[0]),
        "dstress_dp": rel(fdp, b.dstress_dpressure[0]),
        "dvin_dstrain": rel(fdv, 0.5 * (dv + dv.T)),
        "plastic": float(b.state["p_c"][0] != st["p_c"]),
    }


def bm4_tangent() -> BenchmarkResult:
    poro = PoroCouplingParameters(alpha=0.6, alpha_in=1.0)
    m = _model(250e3, EL_TH, poro=poro)
    st = {"eps_p": np.diag([-1e-3, -1e-3, -2e-3]), "p_c": np.array(250e3)}
    shear = 1e-4 * np.array([[0, 1, 0], [1, 0, 0.5], [0, 0.5, 0]])
    cases = {
        "wet_side": _fd(m, np.diag([-4e-3, -4e-3, -1.2e-2]) + shear, st),  # p > p_c/2
        "dry_side": _fd(m, np.diag([4e-3, 4e-3, -2.4e-2]) + shear, st),  # p < p_c/2
    }
    worst = max(v for c in cases.values() for k, v in c.items() if k != "plastic")
    plastic = all(c["plastic"] > 0.0 for c in cases.values())
    return BenchmarkResult(
        "B-M4",
        "MCC tangent, dσ′/dT, dσ′/dp_f, dΔε_v^in/dε vs central differences (wet and dry side)",
        "max relative error",
        worst,
        1e-6,
        bool(worst <= 1e-6 and plastic),
        {"cases": cases, "plastic_in_all_cases": plastic},
    )


# ----------------------------------------------------------------------------- B-M5
def bm5_reduction_and_work() -> BenchmarkResult:
    eps = [np.diag([1e-3, -2e-3, 5e-4]) * k / 10 for k in range(1, 11)]
    big = _path(_model(1e15), np.array(eps))
    l0 = _path(ThermoElastic(EL), np.array(eps))
    red = max(
        float(np.max(np.abs(a.stress - b.stress)) / np.max(np.abs(b.stress)))
        for a, b in zip(big, l0, strict=True)
    )
    mins = []
    ev = np.linspace(0.0, 0.03, 101)[1:]
    for r in _path(_model(200e3), np.array([-(e / 3.0) * np.eye(3) for e in ev])):
        mins.append(float(r.dissipation[0]))
    und, _ = _undrained(100)
    mins += [float(r.dissipation[0]) for r in und]
    tri = triaxial(_model(150e3), -0.2, 200, sigma3=-100e3)
    mins += list(np.asarray(tri.array("dissipation")).ravel())
    wmin = min(mins)
    ok = red <= 1e-14 and wmin >= 0.0
    return BenchmarkResult(
        "B-M5",
        "MCC reductions (p_c0 → ∞ equals L0) and plastic work ≥ 0 on compression paths",
        "relative difference to L0",
        red,
        1e-14,
        bool(ok),
        {"min_plastic_work_rate": wmin},
    )


CAMCLAY_REGISTRY: dict[str, Callable[[], BenchmarkResult]] = {
    "B-M1": bm1_isotropic_compression,
    "B-M2": bm2_undrained_path,
    "B-M3": bm3_drained_critical_state,
    "B-M4": bm4_tangent,
    "B-M5": bm5_reduction_and_work,
}
