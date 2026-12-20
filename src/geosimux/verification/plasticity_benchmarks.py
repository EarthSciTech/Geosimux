"""Material-point benchmarks B-P1 … B-P7 of the Drucker–Prager levels EP and L1P.

Criteria were fixed before the code was written.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from itertools import pairwise
from typing import Any

import numpy as np

from geosimux.constitutive.base import ConstitutiveInputs, ConstitutiveModel
from geosimux.constitutive.norton import NortonPerzyna
from geosimux.constitutive.parameters import (
    CreepParameters,
    PoroCouplingParameters,
    ThermoElasticParameters,
    VolumetricCouplingParameters,
)
from geosimux.constitutive.plasticity import DruckerPragerParameters, ElastoPlastic, NortonPlastic
from geosimux.core.tensors import COMPONENTS
from geosimux.driver.material_point import ControlMode, MaterialPointDriver, MaterialPointResult
from geosimux.loading.waveforms import Constant, Waveform
from geosimux.verification.result import BenchmarkResult

T_REF = 293.15
K_BULK, G_SHEAR = 5.0e9, 3.0e9
E_YOUNG = 9.0 * K_BULK * G_SHEAR / (3.0 * K_BULK + G_SHEAR)
ELASTIC = ThermoElasticParameters(K_BULK, G_SHEAR, 0.0, T_REF)
ELASTIC_TH = ThermoElasticParameters(K_BULK, G_SHEAR, 3.0e-5, T_REF)
SIGMA3 = -10.0e6
C0 = 2.0e6


def _dp(**kw: Any) -> DruckerPragerParameters:
    """Outer-cone matching, φ = 30°, ψ = 10°, c₀ = 2 MPa (synthetic)."""
    return DruckerPragerParameters.from_angles(30.0, 10.0, C0, "outer", **kw)


class _Ramp(Waveform):
    def __init__(self, a: float, b: float, t1: float) -> None:
        self.a, self.b, self.t1 = a, b, t1

    def value(self, t: float) -> float:
        return self.a + (self.b - self.a) * min(t / self.t1, 1.0)

    def breakpoints(self) -> tuple[float, ...]:
        return ()


def _run(drv: MaterialPointDriver, times: np.ndarray) -> MaterialPointResult:
    drv.initialise(float(times[0]))
    for a, b in pairwise(times):
        outcome = drv.try_step(float(a), float(b))
        if not outcome.converged:
            raise RuntimeError(f"material point step {a}–{b} did not converge")
        drv.commit(float(b))
    return drv.result


def triaxial(
    model: ConstitutiveModel,
    eps_axial: float,
    n_steps: int,
    t_end: float = 1.0,
    sigma3: float = SIGMA3,
) -> MaterialPointResult:
    """Drained triaxial compression: σ_xx = σ_yy = σ₃ held, ε_zz driven from the hydrostatic
    elastic strain σ₃/(3K) by ``eps_axial`` (negative: compression)."""
    control: dict[str, ControlMode] = dict.fromkeys(COMPONENTS, "stress")
    control["zz"] = "strain"
    ch: dict[str, Waveform] = {f"stress.{c}": Constant(0.0) for c in ("xy", "xz", "yz")}
    ch["stress.xx"] = Constant(sigma3)
    ch["stress.yy"] = Constant(sigma3)
    e0 = sigma3 / (3.0 * K_BULK)
    ch["strain.zz"] = _Ramp(e0, e0 + eps_axial, t_end)
    drv = MaterialPointDriver(model, control, ch, reference_temperature=T_REF)
    return _run(drv, np.linspace(0.0, t_end, n_steps + 1))


def _q(res: MaterialPointResult) -> np.ndarray:
    sig = res.array("effective_stress")
    return np.asarray(sig[:, 0, 0] - sig[:, 2, 2])


def _qf(d: DruckerPragerParameters, c: float, s3: float = SIGMA3) -> float:
    return (d.xi * c - d.eta * s3) / (1.0 / math.sqrt(3.0) - d.eta / 3.0)


# ----------------------------------------------------------------------------- B-P1
def bp1_perfect_triaxial() -> BenchmarkResult:
    d = _dp()
    res = triaxial(ElastoPlastic(ELASTIC, d), -0.01, 200)
    q = _q(res)
    qf = _qf(d, C0)
    phi = math.radians(30.0)
    n_phi = (1.0 + math.sin(phi)) / (1.0 - math.sin(phi))
    q_mc = SIGMA3 - (SIGMA3 * n_phi - 2.0 * C0 * math.sqrt(n_phi))
    err = abs(q[-1] - qf) / qf
    err_mc = abs(qf - q_mc) / q_mc
    plateau = q[q > 0.999 * qf]
    err_plateau = float(np.max(np.abs(plateau - qf)) / qf)
    ok = err <= 1e-10 and err_plateau <= 1e-10 and err_mc <= 1e-12
    return BenchmarkResult(
        "B-P1",
        "EP perfect plasticity, drained triaxial compression: Drucker–Prager plateau",
        "relative error of the plateau q against the closed form",
        max(err, err_plateau),
        1e-10,
        ok,
        {"q_f_Pa": qf, "q_end_Pa": float(q[-1]), "mohr_coulomb_q_Pa": q_mc, "dp_vs_mc": err_mc},
    )


# ----------------------------------------------------------------------------- B-P2
def bp2_hardening_triaxial() -> BenchmarkResult:
    d = _dp(h=50e6)
    res = triaxial(ElastoPlastic(ELASTIC, d), -0.01, 137)
    q = _q(res)
    eps = res.array("strain")[:, 2, 2]
    e0 = SIGMA3 / (3.0 * K_BULK)
    a = 1.0 / math.sqrt(3.0) - d.eta / 3.0
    abar = 1.0 / math.sqrt(3.0) - d.eta_bar / 3.0
    q_y = (d.xi * d.c0 - d.eta * SIGMA3) / a
    e_t = 1.0 / (1.0 / E_YOUNG + a * abar / (d.xi**2 * d.h))
    de = -(eps - e0)  # compressive axial strain, positive
    de_y = q_y / E_YOUNG
    q_ex = np.where(de <= de_y, E_YOUNG * de, q_y + e_t * (de - de_y))
    err = float(np.max(np.abs(q - q_ex)) / np.max(np.abs(q_ex)))
    return BenchmarkResult(
        "B-P2",
        "EP linear hardening, drained triaxial compression: piecewise-linear q(ε_a)",
        "max relative error of q over every step",
        err,
        1e-10,
        err <= 1e-10,
        {"q_y_Pa": q_y, "tangent_modulus_Pa": e_t, "steps": int(q.size - 1)},
    )


# ----------------------------------------------------------------------------- B-P3
def bp3_apex() -> BenchmarkResult:
    errs: dict[str, float] = {}
    for label, h in (("perfect", 0.0), ("hardening", 80e6)):
        d = _dp(h=h)
        model = ElastoPlastic(ELASTIC, d)
        control: dict[str, ControlMode] = dict.fromkeys(COMPONENTS, "strain")
        ch: dict[str, Waveform] = {f"strain.{c}": Constant(0.0) for c in ("xy", "xz", "yz")}
        for c in ("xx", "yy", "zz"):
            ch[f"strain.{c}"] = _Ramp(0.0, 1e-3, 1.0)
        drv = MaterialPointDriver(model, control, ch, reference_temperature=T_REF)
        res = _run(drv, np.linspace(0.0, 1.0, 101))
        ev = 3.0 * res.array("strain")[:, 0, 0]
        p = np.trace(res.array("effective_stress"), axis1=1, axis2=2) / 3.0
        evp_num = np.trace(res.array("eps_p"), axis1=1, axis2=2)
        p_apex0 = d.xi * d.c0 / d.eta
        hh = d.xi**2 * h / (d.eta * d.eta_bar)
        evp = np.maximum((K_BULK * ev - p_apex0) / (K_BULK + hh), 0.0)
        p_ex = K_BULK * (ev - evp)
        errs[f"p_{label}"] = float(np.max(np.abs(p - p_ex)) / p_apex0)
        errs[f"evp_{label}"] = float(np.max(np.abs(evp_num - evp)) / max(np.max(evp), 1e-300))
    worst = max(errs.values())
    return BenchmarkResult(
        "B-P3",
        "EP apex return under isotropic extension (perfect and linear hardening)",
        "max relative error of p″ and Δε_v^p",
        worst,
        1e-10,
        worst <= 1e-10,
        errs,
    )


# ----------------------------------------------------------------------------- B-P4
def _fd_check(
    model: ConstitutiveModel,
    eps: np.ndarray,
    state: dict[str, np.ndarray],
    temp: float,
    p: float,
    dt: float,
) -> dict[str, float]:
    """Central differences of σ′ and Δε_v^in w.r.t. ε, T and p at one point."""

    def upd(e: np.ndarray, t: float, pp: float) -> Any:
        return model.update(
            ConstitutiveInputs(e[None], np.array([t]), np.array([pp]), dt),
            {k: v[None] for k, v in state.items()},
        )

    base = upd(eps, temp, p)
    h = 1e-8
    fd = np.zeros((3, 3, 3, 3))
    fdv = np.zeros((3, 3))
    for i in range(3):
        for j in range(i, 3):
            de = np.zeros((3, 3))
            de[i, j] = de[j, i] = 0.5 * h if i != j else h
            rp, rm = upd(eps + de, temp, p), upd(eps - de, temp, p)
            col = (rp.stress[0] - rm.stress[0]) / (2.0 * h)
            colv = (rp.inelastic_volumetric_increment[0] - rm.inelastic_volumetric_increment[0]) / (
                2.0 * h
            )
            if i == j:
                fd[:, :, i, i] = col
                fdv[i, i] = colv
            else:
                # symmetric perturbation: compare with ½(C_ij + C_ji)
                fd[:, :, i, j] = fd[:, :, j, i] = col
                fdv[i, j] = fdv[j, i] = colv
    tan = base.tangent[0]
    tan_sym = 0.5 * (tan + np.swapaxes(tan, 2, 3))
    dvd = base.dinelastic_volumetric_dstrain[0]
    dvd_sym = 0.5 * (dvd + dvd.T)
    ht, hp = 1e-3, 10.0
    rtp, rtm = upd(eps, temp + ht, p), upd(eps, temp - ht, p)
    rpp, rpm = upd(eps, temp, p + hp), upd(eps, temp, p - hp)
    fdt = (rtp.stress[0] - rtm.stress[0]) / (2 * ht)
    fdp = (rpp.stress[0] - rpm.stress[0]) / (2 * hp)
    fdvt = (rtp.inelastic_volumetric_increment[0] - rtm.inelastic_volumetric_increment[0]) / (
        2 * ht
    )
    fdvp = (rpp.inelastic_volumetric_increment[0] - rpm.inelastic_volumetric_increment[0]) / (
        2 * hp
    )

    def rel(a: np.ndarray, b: np.ndarray) -> float:
        return float(np.max(np.abs(a - b)) / max(np.max(np.abs(b)), 1e-300))

    return {
        "tangent": rel(fd, tan_sym),
        "dstress_dT": rel(fdt, base.dstress_dtemperature[0]),
        "dstress_dp": rel(fdp, base.dstress_dpressure[0]) if np.any(fdp) else 0.0,
        "dvin_deps": rel(fdv, dvd_sym) if np.any(fdv) else 0.0,
        "dvin_dT": abs(float(fdvt - base.dinelastic_volumetric_dtemperature[0]))
        / max(abs(float(fdvt)), 1e-300)
        if fdvt
        else 0.0,
        "dvin_dp": abs(float(fdvp - base.dinelastic_volumetric_dpressure[0]))
        / max(abs(float(fdvp)), 1e-300)
        if fdvp
        else 0.0,
        "plastic": float(np.max(np.abs(base.state["eps_p"][0] - state["eps_p"]))),
        "creep_dgamma": float(base.dgamma[0]),
    }


def _plastic_state(extra: dict[str, np.ndarray] | None = None) -> dict[str, np.ndarray]:
    st = {"eps_p": np.zeros((3, 3)), "alpha_p": np.array(0.002)}
    st["eps_p"][0, 0] = st["eps_p"][1, 1] = 4e-4
    st["eps_p"][2, 2] = -9e-4
    if extra:
        st.update(extra)
    return st


def bp4_tangent() -> BenchmarkResult:
    poro = PoroCouplingParameters(alpha=0.6, alpha_in=1.0)
    rng = np.random.default_rng(3)
    shear = rng.normal(scale=2e-4, size=(3, 3))
    shear = 0.5 * (shear + shear.T)
    compress = np.diag([2e-3, 2e-3, -6e-3]) + shear  # beyond the cone (p″ < 0, J large)
    tension = 4e-3 * np.eye(3) + 0.1 * shear  # beyond the apex
    cases: dict[str, dict[str, float]] = {}
    ep_h = ElastoPlastic(ELASTIC_TH, _dp(h=50e6), poro)
    cases["EP_cone_hardening"] = _fd_check(ep_h, compress, _plastic_state(), 330.0, 3e6, 1.0)
    ep_s = ElastoPlastic(ELASTIC_TH, _dp(hardening="exponential", c_res=0.5e6, alpha_s=0.02), poro)
    cases["EP_cone_softening"] = _fd_check(ep_s, compress, _plastic_state(), 330.0, 3e6, 1.0)
    cases["EP_apex_hardening"] = _fd_check(ep_h, tension, _plastic_state(), 330.0, 3e6, 1.0)
    creep = CreepParameters(1e-12, 3.0, 0.5e6, 40e3)  # creep active but not relaxing to yield
    l1p = NortonPlastic(
        ELASTIC_TH,
        creep,
        _dp(h=50e6),
        VolumetricCouplingParameters("constant", beta_c=-0.05),
        poro,
    )
    st = _plastic_state({"eps_cr": np.diag([1e-4, 1e-4, -2e-4]), "gamma": np.array(2e-4)})
    cases["L1P_both_active"] = _fd_check(l1p, compress, st, 330.0, 3e6, 3600.0)
    worst = max(
        v for c in cases.values() for k, v in c.items() if k not in ("plastic", "creep_dgamma")
    )
    active = all(c["plastic"] > 0.0 for c in cases.values()) and (
        cases["L1P_both_active"]["creep_dgamma"] > 0.0
    )
    return BenchmarkResult(
        "B-P4",
        "EP/L1P algorithmic tangent, dσ′/dT, dσ′/dp and Δε_v^in sensitivities vs central FD",
        "max relative error",
        worst,
        1e-6,
        bool(worst <= 1e-6 and active),
        {"cases": cases, "all_cases_plastic": active},
    )


# ----------------------------------------------------------------------------- B-P5
def _cyclic_l1p() -> MaterialPointResult:
    creep = CreepParameters(2e-12, 3.0, 0.0, 0.0)
    model = NortonPlastic(
        ELASTIC, creep, _dp(h=20e6), VolumetricCouplingParameters("constant", beta_c=-0.05)
    )
    control: dict[str, ControlMode] = dict.fromkeys(COMPONENTS, "stress")
    ch: dict[str, Waveform] = {f"stress.{c}": Constant(0.0) for c in ("xy", "xz", "yz")}
    ch["stress.xx"] = Constant(SIGMA3)
    ch["stress.yy"] = Constant(SIGMA3)

    class _Cycle(Waveform):
        def value(self, t: float) -> float:
            k = (t / 86400.0) % 20.0
            amp = 30.0e6 if k < 10.0 else 22.0e6  # above the 26.9 MPa initial strength
            return SIGMA3 - amp * min(t / 86400.0, 1.0)

        def breakpoints(self) -> tuple[float, ...]:
            return ()

    ch["stress.zz"] = _Cycle()
    drv = MaterialPointDriver(model, control, ch, reference_temperature=T_REF)
    return _run(drv, np.linspace(0.0, 60 * 86400.0, 241))


def bp5_dissipation() -> BenchmarkResult:
    paths: dict[str, MaterialPointResult] = {
        "perfect_nonassociated": triaxial(ElastoPlastic(ELASTIC, _dp()), -0.01, 100, 100.0),
        "linear_hardening": triaxial(ElastoPlastic(ELASTIC, _dp(h=50e6)), -0.01, 100, 100.0),
        "exponential_softening": triaxial(
            ElastoPlastic(ELASTIC, _dp(hardening="exponential", c_res=0.5e6, alpha_s=0.02)),
            -0.01,
            100,
            100.0,
        ),
        "L1P_cyclic": _cyclic_l1p(),
    }
    mins = {k: float(np.min(r.array("dissipation")[1:])) for k, r in paths.items()}
    plastic = {k: float(np.max(r.array("alpha_p"))) for k, r in paths.items()}
    ok = all(v >= 0.0 for v in mins.values()) and all(v > 0.0 for v in plastic.values())
    return BenchmarkResult(
        "B-P5",
        "EP/L1P intrinsic dissipation on compression-dominated paths",
        "min D_int [W/m^3]",
        min(mins.values()),
        0.0,
        ok,
        {"min_dissipation": mins, "max_alpha_p": plastic},
    )


# ----------------------------------------------------------------------------- B-P6
def bp6_reductions() -> BenchmarkResult:
    creep = CreepParameters(2e-12, 3.0, 0.0, 0.0)
    vol = VolumetricCouplingParameters("constant", beta_c=-0.05)
    control: dict[str, ControlMode] = dict.fromkeys(COMPONENTS, "stress")
    ch: dict[str, Waveform] = {f"stress.{c}": Constant(0.0) for c in ("xy", "xz", "yz")}
    ch["stress.xx"] = Constant(SIGMA3)
    ch["stress.yy"] = Constant(SIGMA3)
    ch["stress.zz"] = _Ramp(SIGMA3, SIGMA3 - 8e6, 86400.0)
    times = np.linspace(0.0, 30 * 86400.0, 121)
    r_l1 = _run(
        MaterialPointDriver(
            NortonPerzyna(ELASTIC, creep, vol), control, ch, reference_temperature=T_REF
        ),
        times,
    )
    never = DruckerPragerParameters(0.0, 1.0, 0.0, 1e12)
    r_l1p = _run(
        MaterialPointDriver(
            NortonPlastic(ELASTIC, creep, never, vol), control, ch, reference_temperature=T_REF
        ),
        times,
    )

    def rel(a: np.ndarray, b: np.ndarray) -> float:
        return float(np.max(np.abs(a - b)) / max(np.max(np.abs(b)), 1e-300))

    e1 = max(
        rel(r_l1p.array("strain"), r_l1.array("strain")),
        rel(r_l1p.array("eps_cr"), r_l1.array("eps_cr")),
    )
    d = _dp(h=50e6)
    r_ep = triaxial(ElastoPlastic(ELASTIC, d), -0.01, 80)
    r_l1p0 = triaxial(NortonPlastic(ELASTIC, CreepParameters(0.0, 3.0, 0.0, 0.0), d), -0.01, 80)
    e2 = max(
        rel(r_l1p0.array("effective_stress"), r_ep.array("effective_stress")),
        rel(r_l1p0.array("eps_p"), r_ep.array("eps_p")),
    )
    worst = max(e1, e2)
    return BenchmarkResult(
        "B-P6",
        "Reductions: L1P with c0 = 1e12 equals L1; L1P with A = 0 equals EP",
        "max relative difference of stress, strain and state",
        worst,
        1e-12,
        worst <= 1e-12,
        {"L1P_vs_L1": e1, "L1P_A0_vs_EP": e2},
    )


# ----------------------------------------------------------------------------- B-P7
def bp7_state_rollback() -> BenchmarkResult:
    model = ElastoPlastic(ELASTIC, _dp(h=50e6))
    control: dict[str, ControlMode] = dict.fromkeys(COMPONENTS, "stress")
    control["zz"] = "strain"
    ch: dict[str, Waveform] = {f"stress.{c}": Constant(0.0) for c in ("xy", "xz", "yz")}
    ch["stress.xx"] = Constant(SIGMA3)
    ch["stress.yy"] = Constant(SIGMA3)
    e0 = SIGMA3 / (3.0 * K_BULK)
    ch["strain.zz"] = _Ramp(e0, e0 - 0.01, 1.0)
    drv = MaterialPointDriver(model, control, ch, reference_temperature=T_REF)
    drv.initialise(0.0)
    for k in range(6):
        assert drv.try_step(k * 0.1, (k + 1) * 0.1).converged
        drv.commit((k + 1) * 0.1)
    before = drv.store.checksum()
    drv.try_step(0.6, 0.9)
    drv.rollback()
    after = drv.store.checksum()
    plastic = float(np.max(np.abs(drv.store.committed_view()["alpha_p"]))) > 0.0
    ok = before == after and plastic
    return BenchmarkResult(
        "B-P7",
        "EP state restoration after a rejected step",
        "checksum identical",
        float(ok),
        1.0,
        ok,
        {"checksum": before, "plastic_before": plastic},
    )


PLASTICITY_REGISTRY: dict[str, Callable[[], BenchmarkResult]] = {
    "B-P1": bp1_perfect_triaxial,
    "B-P2": bp2_hardening_triaxial,
    "B-P3": bp3_apex,
    "B-P4": bp4_tangent,
    "B-P5": bp5_dissipation,
    "B-P6": bp6_reductions,
    "B-P7": bp7_state_rollback,
}
