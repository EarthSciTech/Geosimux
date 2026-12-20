"""Benchmarks B-P10 … B-P12 of plasticity in series with hardening creep."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np

from geosimux.constitutive.base import ConstitutiveModel
from geosimux.constitutive.creep_plasticity import CreepPlastic
from geosimux.constitutive.hardening import AdditiveHardening, AdditiveKinematicHardening
from geosimux.constitutive.norton import NortonPerzyna
from geosimux.constitutive.parameters import (
    AdditiveHardeningParameters,
    CreepParameters,
    KinematicHardeningParameters,
    PoroCouplingParameters,
    VolumetricCouplingParameters,
)
from geosimux.constitutive.plasticity import NortonPlastic
from geosimux.verification.nonlocal_benchmarks import _update
from geosimux.verification.plasticity_benchmarks import ELASTIC_TH, _dp, triaxial
from geosimux.verification.result import BenchmarkResult

PORO = PoroCouplingParameters(alpha=0.6, alpha_in=1.0)
CREEP = CreepParameters(1e-12, 3.0, 0.5e6, 40e3)
VOL = VolumetricCouplingParameters("constant", beta_c=0.02)
ISO = AdditiveHardeningParameters(1.0, 3.0, 5e3, None)
KIN = KinematicHardeningParameters(5e9, 300.0, None)


def _l2a() -> AdditiveHardening:
    return AdditiveHardening(ELASTIC_TH, CREEP, isotropic=ISO, volumetric=VOL, poro=PORO)


def _l3a() -> AdditiveKinematicHardening:
    return AdditiveKinematicHardening(
        ELASTIC_TH, CREEP, isotropic=ISO, kinematic=KIN, volumetric=VOL, poro=PORO
    )


# ----------------------------------------------------------------------------- B-P10
def bp10_generic_equals_l1p() -> BenchmarkResult:
    dp = _dp(h=50e6)
    a = triaxial(NortonPlastic(ELASTIC_TH, CREEP, dp, VOL, PORO), -0.01, 100, t_end=86400.0)
    b = triaxial(CreepPlastic(NortonPerzyna(ELASTIC_TH, CREEP, VOL, PORO), dp), -0.01, 100, 86400.0)
    sa, sb = a.array("effective_stress"), b.array("effective_stress")
    err = float(np.max(np.abs(sa - sb)) / np.max(np.abs(sa)))
    plastic = float(a.array("alpha_p")[-1]) > 0.0
    return BenchmarkResult(
        "B-P10",
        "Generic creep + Drucker–Prager return with an L1 base equals level L1P",
        "max relative stress difference over a drained triaxial path",
        err,
        1e-10,
        bool(err <= 1e-10 and plastic),
        {"alpha_end": float(a.array("alpha_p")[-1])},
    )


# ----------------------------------------------------------------------------- B-P11
def _fd(
    model: ConstitutiveModel, eps: np.ndarray, st: dict[str, Any], dt: float
) -> dict[str, float]:
    def up(e: np.ndarray, t: float = 330.0, p: float = 3e6) -> Any:
        return _update(model, e, st, t, p, dt, None)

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
    vt = (
        up(eps, 330.001).inelastic_volumetric_increment[0]
        - up(eps, 329.999).inelastic_volumetric_increment[0]
    ) / 0.002

    def rel(a: np.ndarray, c: np.ndarray) -> float:
        return float(np.max(np.abs(a - c)) / max(float(np.max(np.abs(c))), 1e-300))

    return {
        "tangent": rel(fd, ts),
        "dstress_dT": rel(fdt, b.dstress_dtemperature[0]),
        "dstress_dp": rel(fdp, b.dstress_dpressure[0]),
        "dvin_dstrain": rel(fdv, 0.5 * (dv + dv.T)),
        "dvin_dT": rel(np.array(vt), np.array(b.dinelastic_volumetric_dtemperature[0])),
        "plastic": float(b.state["alpha_p"][0] > st["alpha_p"]),
    }


def bp11_tangent() -> BenchmarkResult:
    eps = np.diag([2e-3, 1.5e-3, -1.2e-2]) + 3e-4 * np.array([[0, 1, 0], [1, 0, 0.5], [0, 0.5, 0]])
    cases: dict[str, dict[str, float]] = {}
    for name, base in (("L2aP", _l2a()), ("L3aP", _l3a())):
        m = CreepPlastic(base, _dp(h=50e6), PORO)
        st = {k: v[0] for k, v in m.initial_state(1).items()}
        st.update(
            {
                "eps_cr": np.diag([1e-4, 1e-4, -2e-4]),
                "gamma": np.array(2e-4),
                "eps_p": np.diag([4e-4, 4e-4, -9e-4]),
                "alpha_p": np.array(0.002),
            }
        )
        if "X" in st:  # a back stress not coaxial with the trial deviator: non-radial return
            st["X"] = np.array([[1e6, 2e5, 0.0], [2e5, -3e6, 1e5], [0.0, 1e5, 2e6]])
        cases[name] = _fd(m, eps, st, 60.0)
    worst = max(v for c in cases.values() for k, v in c.items() if k != "plastic")
    plastic = all(c["plastic"] > 0.0 for c in cases.values())
    return BenchmarkResult(
        "B-P11",
        "Creep (L2a, L3a with back stress) + Drucker–Prager: tangents vs central differences",
        "max relative error",
        worst,
        1e-6,
        bool(worst <= 1e-6 and plastic),
        {"cases": cases, "plastic_in_all_cases": plastic},
    )


# ----------------------------------------------------------------------------- B-P12
def bp12_reduction() -> BenchmarkResult:
    errs = {}
    for name, factory in (("L2a", _l2a), ("L3a", _l3a)):
        d0 = _dp()
        never = CreepPlastic(factory(), type(d0)(eta=d0.eta, xi=d0.xi, eta_bar=d0.eta_bar, c0=1e12))
        a = triaxial(factory(), -0.01, 60, t_end=86400.0)
        b = triaxial(never, -0.01, 60, t_end=86400.0)
        sa, sb = a.array("effective_stress"), b.array("effective_stress")
        errs[name] = float(np.max(np.abs(sa - sb)) / np.max(np.abs(sa)))
    worst = max(errs.values())
    return BenchmarkResult(
        "B-P12",
        "Creep + Drucker–Prager that never yields equals the creep level (L2a, L3a)",
        "max relative stress difference",
        worst,
        1e-14,
        worst <= 1e-14,
        {"errors": errs},
    )


CREEP_PLASTIC_REGISTRY: dict[str, Callable[[], BenchmarkResult]] = {
    "B-P10": bp10_generic_equals_l1p,
    "B-P11": bp11_tangent,
    "B-P12": bp12_reduction,
}
