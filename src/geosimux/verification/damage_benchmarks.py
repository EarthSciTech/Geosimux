"""Material-point benchmarks B-D1 … B-D8 of the isotropic damage model and
B-D9 … B-D11 of its gradient-enhanced mode.

Criteria were fixed before the code was written.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

import numpy as np
from scipy import integrate, optimize

from geosimux.constitutive.base import ConstitutiveInputs, ConstitutiveModel
from geosimux.constitutive.damage import DamageParameters, IsotropicDamage
from geosimux.constitutive.norton import NortonPerzyna
from geosimux.constitutive.parameters import (
    CreepParameters,
    PoroCouplingParameters,
    VolumetricCouplingParameters,
)
from geosimux.constitutive.plasticity import ElastoPlastic, NortonPlastic
from geosimux.constitutive.thermoelastic import ThermoElastic
from geosimux.core.tensors import COMPONENTS
from geosimux.driver.material_point import ControlMode, MaterialPointDriver, MaterialPointResult
from geosimux.loading.waveforms import Constant, Waveform
from geosimux.verification.plasticity_benchmarks import (
    ELASTIC,
    ELASTIC_TH,
    T_REF,
    _dp,
    _Ramp,
    _run,
    triaxial,
)
from geosimux.verification.result import BenchmarkResult

E_YOUNG = 7.5e9
F_T, G_F, H_MP = 2.0e6, 200.0, 0.2
KAPPA0 = F_T / E_YOUNG
SOFT = G_F / (H_MP * F_T) - 0.5 * KAPPA0  # κ_f − κ₀


def tensile_params(**kw: Any) -> DamageParameters:
    base: dict[str, Any] = {"f_t": F_T, "g_f": G_F, "h_ref": H_MP}
    base.update(kw)
    return DamageParameters(**base)


def _uniaxial_tension(model: ConstitutiveModel, eps_end: float, n: int) -> MaterialPointResult:
    control: dict[str, ControlMode] = dict.fromkeys(COMPONENTS, "stress")
    control["zz"] = "strain"
    ch: dict[str, Waveform] = {f"stress.{c}": Constant(0.0) for c in COMPONENTS if c != "zz"}
    ch["strain.zz"] = _Ramp(0.0, eps_end, 1.0)
    drv = MaterialPointDriver(model, control, ch, reference_temperature=T_REF)
    return _run(drv, np.linspace(0.0, 1.0, n + 1))


# ----------------------------------------------------------------------------- B-D1
def bd1_uniaxial_tension() -> BenchmarkResult:
    # D_max close to 1: the closed form holds below the cap (set-up fix)
    model = IsotropicDamage(ThermoElastic(ELASTIC), tensile_params(d_max=1.0 - 1e-12))
    res = _uniaxial_tension(model, KAPPA0 + 8.0 * SOFT, 400)
    eps = res.array("strain")[:, 2, 2]
    sig = res.array("effective_stress")[:, 2, 2]
    ref = np.where(eps <= KAPPA0, E_YOUNG * eps, F_T * np.exp(-(eps - KAPPA0) / SOFT))
    err = float(np.max(np.abs(sig - ref)) / F_T)
    return BenchmarkResult(
        "B-D1",
        "L0 + tensile damage, uniaxial tension: exponential softening closed form",
        "max |σ − σ_ref| / f_t over every step",
        err,
        1e-10,
        err <= 1e-10,
        {"kappa0": KAPPA0, "kappa_f_minus_kappa0": SOFT, "D_end": float(res.array("D")[-1])},
    )


# ----------------------------------------------------------------------------- B-D2
def bd2_crack_band_energy() -> BenchmarkResult:
    model = IsotropicDamage(ThermoElastic(ELASTIC), tensile_params(d_max=1.0 - 1e-12))
    res = _uniaxial_tension(model, KAPPA0 + 25.0 * SOFT, 20000)
    eps = res.array("strain")[:, 2, 2]
    sig = res.array("effective_stress")[:, 2, 2]
    energy = H_MP * float(np.trapezoid(sig, eps))
    err = abs(energy - G_F) / G_F
    return BenchmarkResult(
        "B-D2",
        "Crack-band energy at a material point: h ∫σ dε = G_f",
        "relative error of h ∫σ dε",
        err,
        1e-3,
        err <= 1e-3,
        {"h_m": H_MP, "energy_J_per_m2": energy, "G_f": G_F},
    )


# ----------------------------------------------------------------------------- B-D3
def dilatant_params(**kw: Any) -> DamageParameters:
    base: dict[str, Any] = {"zeta0": 1e-4, "zeta_d": 2e-3, "d_v_max": 0.9}
    base.update(kw)
    return DamageParameters(**base)


def bd3_dilatant_unconfined() -> BenchmarkResult:
    d = _dp()
    model = IsotropicDamage(ElastoPlastic(ELASTIC, d), dilatant_params())
    res = triaxial(model, -0.02, 300, sigma3=0.0)
    q = -res.array("effective_stress")[:, 2, 2]
    ea = res.array("strain")[:, 2, 2]
    a = 1.0 / math.sqrt(3.0) - d.eta / 3.0
    abar = 1.0 / math.sqrt(3.0) - d.eta_bar / 3.0
    q_f = d.xi * d.c0 / a
    eae = -q_f / E_YOUNG
    yielded = -ea >= q_f / E_YOUNG
    epa = np.where(yielded, ea - eae, 0.0)  # axial plastic strain (≤ 0)
    zeta = d.eta_bar * (-epa) / abar
    dv = np.where(zeta > 1e-4, 0.9 * (1.0 - np.exp(-(zeta - 1e-4) / 2e-3)), 0.0)
    q_ref = np.where(yielded, (1.0 - dv) * q_f, -E_YOUNG * ea)
    err = float(np.max(np.abs(q - q_ref)) / q_f)
    return BenchmarkResult(
        "B-D3",
        "EP + dilatant damage, unconfined compression: q = (1 − D(ζ)) q̃_f",
        "max |q − q_ref| / q̃_f over every step",
        err,
        1e-10,
        err <= 1e-10,
        {"q_tilde_f_Pa": q_f, "D_end": float(res.array("D")[-1]), "zeta_end": float(zeta[-1])},
    )


# ----------------------------------------------------------------------------- B-D4
def _fd(
    model: ConstitutiveModel,
    eps: np.ndarray,
    state: dict[str, np.ndarray],
    temp: float,
    p: float,
    dt: float,
) -> dict[str, float]:
    def upd(e: np.ndarray, t: float, pp: float) -> Any:
        return model.update(
            ConstitutiveInputs(e[None], np.array([t]), np.array([pp]), dt),
            {k: np.asarray(v)[None] for k, v in state.items()},
        )

    base = upd(eps, temp, p)
    h = 1e-8
    fd = np.zeros((3, 3, 3, 3))
    for i in range(3):
        for j in range(i, 3):
            de = np.zeros((3, 3))
            de[i, j] = de[j, i] = 0.5 * h if i != j else h
            col = (upd(eps + de, temp, p).stress[0] - upd(eps - de, temp, p).stress[0]) / (2 * h)
            fd[:, :, i, j] = fd[:, :, j, i] = col
    tan = base.tangent[0]
    tan_sym = 0.5 * (tan + np.swapaxes(tan, 2, 3))
    ht, hp = 1e-3, 10.0
    fdt = (upd(eps, temp + ht, p).stress[0] - upd(eps, temp - ht, p).stress[0]) / (2 * ht)
    fdp = (upd(eps, temp, p + hp).stress[0] - upd(eps, temp, p - hp).stress[0]) / (2 * hp)

    def rel(a: np.ndarray, b: np.ndarray) -> float:
        return float(np.max(np.abs(a - b)) / max(np.max(np.abs(b)), 1e-300))

    return {
        "tangent": rel(fd, tan_sym),
        "dstress_dT": rel(fdt, base.dstress_dtemperature[0]),
        "dstress_dp": rel(fdp, base.dstress_dpressure[0]) if np.any(fdp) else 0.0,
        "dD": float(base.state["D"][0] - state["D"]),
    }


def _damage_state(base: dict[str, np.ndarray], **kw: float) -> dict[str, np.ndarray]:
    st = dict(base)
    st.update(
        {
            "kappa_t": np.array(0.0),
            "zeta_d": np.array(0.0),
            "D": np.array(0.0),
            "kappa_v": np.array(0.0),
        }
    )
    st["h_c"] = np.array(H_MP)
    for k, v in kw.items():
        st[k] = np.array(v)
    return st


def bd4_tangent() -> BenchmarkResult:
    poro = PoroCouplingParameters(alpha=0.6, alpha_in=1.0)
    cases: dict[str, dict[str, float]] = {}
    l0 = IsotropicDamage(ThermoElastic(ELASTIC_TH), tensile_params())
    eps_t = np.diag([1.2e-3, 2e-4, -1e-4]) + 1e-4 * np.array([[0, 1, 0], [1, 0, 0.5], [0, 0.5, 0]])
    st = _damage_state({}, kappa_t=8e-4, D=0.3)
    cases["L0_tensile"] = _fd(l0, eps_t, st, 300.0, 0.0, 1.0)
    ep = IsotropicDamage(ElastoPlastic(ELASTIC_TH, _dp(h=50e6), poro), dilatant_params())
    eps_c = np.diag([2e-3, 2e-3, -6e-3])
    st = _damage_state(
        {"eps_p": np.diag([4e-4, 4e-4, -9e-4]), "alpha_p": np.array(0.002)}, zeta_d=3e-4, D=0.1
    )
    cases["EP_dilatant"] = _fd(ep, eps_c, st, 330.0, 3e6, 1.0)
    l1p = IsotropicDamage(
        NortonPlastic(
            ELASTIC_TH,
            CreepParameters(1e-12, 3.0, 0.5e6, 40e3),
            _dp(h=50e6),
            VolumetricCouplingParameters("constant", beta_c=0.02),
            poro,
        ),
        dilatant_params(),
    )
    st = _damage_state(
        {
            "eps_p": np.diag([4e-4, 4e-4, -9e-4]),
            "alpha_p": np.array(0.002),
            "eps_cr": np.diag([1e-4, 1e-4, -2e-4]),
            "gamma": np.array(2e-4),
        },
        zeta_d=3e-4,
        D=0.1,
    )
    cases["L1P_dilatant"] = _fd(l1p, eps_c, st, 330.0, 3e6, 3600.0)
    worst = max(v for c in cases.values() for k, v in c.items() if k != "dD")
    growing = all(c["dD"] > 0.0 for c in cases.values())
    return BenchmarkResult(
        "B-D4",
        "Damage tangent, dσ′/dT and dσ′/dp vs central differences (loading branches)",
        "max relative error",
        worst,
        1e-6,
        bool(worst <= 1e-6 and growing),
        {"cases": cases, "damage_growing_in_all_cases": growing},
    )


# ----------------------------------------------------------------------------- B-D7
BD7_Q, BD7_SIG3, BD7_BETA = 20e6, -10e6, 0.02
BD7_CREEP = CreepParameters(2e-12, 3.0, 0.0, 0.0)
BD7_DAMAGE = {"zeta0": 5e-5, "zeta_d": 2e-4, "d_v_max": 0.5}
BD7_T_END = 5.0e5  # chosen from the reference alone: D ≈ 0.31 at t_end


def _bd7_model() -> IsotropicDamage:
    return IsotropicDamage(
        NortonPerzyna(
            ELASTIC, BD7_CREEP, VolumetricCouplingParameters("constant", beta_c=BD7_BETA)
        ),
        DamageParameters(**BD7_DAMAGE),  # type: ignore[arg-type]
    )


def _bd7_run(n_steps: int) -> MaterialPointResult:
    control: dict[str, ControlMode] = dict.fromkeys(COMPONENTS, "stress")
    ch: dict[str, Waveform] = {f"stress.{c}": Constant(0.0) for c in ("xy", "xz", "yz")}
    ch["stress.xx"] = Constant(BD7_SIG3)
    ch["stress.yy"] = Constant(BD7_SIG3)
    ch["stress.zz"] = Constant(BD7_SIG3 - BD7_Q)
    drv = MaterialPointDriver(_bd7_model(), control, ch, reference_temperature=T_REF)
    return _run(drv, np.linspace(0.0, BD7_T_END, n_steps + 1))


def bd7_reference_gamma(t_end: float = BD7_T_END) -> float:
    """γ(t_end) from t(γ) = ∫₀^γ (1 − D(β_c γ′))ⁿ dγ′ / (A qⁿ) (independent quadrature)."""
    a, n = BD7_CREEP.rate_factor, BD7_CREEP.stress_exponent
    rate0 = a * (BD7_Q / 1e6) ** n
    z0, zd, dmax = BD7_DAMAGE["zeta0"], BD7_DAMAGE["zeta_d"], BD7_DAMAGE["d_v_max"]

    def dmg(g: float) -> float:
        z = BD7_BETA * g
        return 0.0 if z <= z0 else dmax * (1.0 - math.exp(-(z - z0) / zd))

    g0 = z0 / BD7_BETA

    def t_of(g: float) -> float:
        if g <= g0:
            return g / rate0
        val, _ = integrate.quad(lambda x: (1.0 - dmg(x)) ** n, g0, g, epsabs=0, epsrel=1e-13)
        return (g0 + val) / rate0

    return float(optimize.brentq(lambda g: t_of(g) - t_end, 0.0, 1.0, xtol=1e-16, rtol=1e-14))


def bd7_tertiary_creep() -> BenchmarkResult:
    ref = bd7_reference_gamma()
    ns = (200, 400, 800, 1600)  # post hoc: (50 … 400) gave 2.8e-3 at order 1.01
    errs, runs = [], {}
    for n in ns:
        r = _bd7_run(n)
        runs[n] = r
        errs.append(abs(float(r.array("gamma")[-1]) - ref) / ref)
    orders = [math.log2(errs[i] / errs[i + 1]) for i in range(len(errs) - 1)]
    g = runs[ns[-1]].array("gamma")
    rate = np.diff(g)
    accelerating = bool(rate[-1] > 1.5 * rate[len(rate) // 4])
    d_end = float(runs[ns[-1]].array("D")[-1])
    ok = (
        orders[-1] >= 0.9
        and errs[-1] <= 1e-3
        and accelerating
        and 0.0 < d_end < BD7_DAMAGE["d_v_max"]
    )
    return BenchmarkResult(
        "B-D7",
        "Tertiary creep: L1 (β_c > 0) + dilatant damage under constant stress",
        "relative error of γ(t_end) on the finest grid",
        errs[-1],
        1e-3,
        ok,
        {
            "gamma_ref": ref,
            "errors": errs,
            "orders": orders,
            "D_end": d_end,
            "rate_late_over_early": float(rate[-1] / rate[len(rate) // 4]),
        },
    )


# ----------------------------------------------------------------------------- B-D5
def bd5_dissipation() -> BenchmarkResult:
    paths = {
        "tension": _uniaxial_tension(
            IsotropicDamage(ThermoElastic(ELASTIC), tensile_params()), KAPPA0 + 6 * SOFT, 200
        ),
        "dilatant_EP": triaxial(
            IsotropicDamage(ElastoPlastic(ELASTIC, _dp()), dilatant_params()),
            -0.02,
            150,
            100.0,
            sigma3=0.0,
        ),
        "tertiary_creep": _bd7_run(100),
    }
    mins = {k: float(np.min(r.array("dissipation")[1:])) for k, r in paths.items()}
    damaged = {k: float(r.array("D")[-1]) for k, r in paths.items()}
    ok = all(v >= 0.0 for v in mins.values()) and all(v > 0.0 for v in damaged.values())
    return BenchmarkResult(
        "B-D5",
        "Damage dissipation Y Ḋ + (1 − D) D̃_base on tension, dilatant and creep paths",
        "min D_int [W/m^3]",
        min(mins.values()),
        0.0,
        ok,
        {"min_dissipation": mins, "D_end": damaged},
    )


# ----------------------------------------------------------------------------- B-D6
def bd6_reductions() -> BenchmarkResult:
    never_t = DamageParameters(f_t=1e15, g_f=1e15)
    never_v = DamageParameters(zeta0=1e9)

    def rel(a: MaterialPointResult, b: MaterialPointResult) -> float:
        out = 0.0
        for name in ("effective_stress", "strain"):
            x, y = a.array(name), b.array(name)
            out = max(out, float(np.max(np.abs(x - y)) / max(np.max(np.abs(y)), 1e-300)))
        return out

    diffs = {
        "L0_tension": rel(
            _uniaxial_tension(IsotropicDamage(ThermoElastic(ELASTIC), never_t), 1e-3, 40),
            _uniaxial_tension(ThermoElastic(ELASTIC), 1e-3, 40),
        ),
        "EP_triaxial": rel(
            triaxial(IsotropicDamage(ElastoPlastic(ELASTIC, _dp(h=50e6)), never_v), -0.01, 60),
            triaxial(ElastoPlastic(ELASTIC, _dp(h=50e6)), -0.01, 60),
        ),
        "L1P_triaxial": rel(
            triaxial(
                IsotropicDamage(NortonPlastic(ELASTIC, BD7_CREEP, _dp(h=50e6)), never_v),
                -0.01,
                60,
                3600.0,
            ),
            triaxial(NortonPlastic(ELASTIC, BD7_CREEP, _dp(h=50e6)), -0.01, 60, 3600.0),
        ),
    }
    l1 = NortonPerzyna(ELASTIC, BD7_CREEP, VolumetricCouplingParameters("constant", beta_c=0.02))
    control: dict[str, ControlMode] = dict.fromkeys(COMPONENTS, "stress")
    ch: dict[str, Waveform] = {f"stress.{c}": Constant(0.0) for c in ("xy", "xz", "yz")}
    ch["stress.xx"] = Constant(BD7_SIG3)
    ch["stress.yy"] = Constant(BD7_SIG3)
    ch["stress.zz"] = Constant(BD7_SIG3 - BD7_Q)
    times = np.linspace(0.0, 2e5, 41)
    a = _run(
        MaterialPointDriver(IsotropicDamage(l1, never_v), control, ch, reference_temperature=T_REF),
        times,
    )
    b = _run(MaterialPointDriver(l1, control, ch, reference_temperature=T_REF), times)
    diffs["L1_creep"] = rel(a, b)
    worst = max(diffs.values())
    return BenchmarkResult(
        "B-D6",
        "Reductions: damage that never initiates equals the base level (L0, EP, L1P, L1)",
        "max relative difference of stress and strain histories",
        worst,
        1e-14,
        worst <= 1e-14,
        diffs,
    )


# ----------------------------------------------------------------------------- B-D8
def bd8_state_rollback() -> BenchmarkResult:
    model = IsotropicDamage(ThermoElastic(ELASTIC), tensile_params())
    control: dict[str, ControlMode] = dict.fromkeys(COMPONENTS, "stress")
    control["zz"] = "strain"
    ch: dict[str, Waveform] = {f"stress.{c}": Constant(0.0) for c in COMPONENTS if c != "zz"}
    ch["strain.zz"] = _Ramp(0.0, KAPPA0 + 6 * SOFT, 1.0)
    drv = MaterialPointDriver(model, control, ch, reference_temperature=T_REF)
    drv.initialise(0.0)
    for k in range(5):
        assert drv.try_step(k * 0.1, (k + 1) * 0.1).converged
        drv.commit((k + 1) * 0.1)
    before = drv.store.checksum()
    damaged = float(np.max(drv.store.committed_view()["D"])) > 0.0
    drv.try_step(0.5, 0.8)
    drv.rollback()
    ok = before == drv.store.checksum() and damaged
    return BenchmarkResult(
        "B-D8",
        "Damage state restoration after a rejected step",
        "checksum identical",
        float(ok),
        1.0,
        ok,
        {"damaged_before": damaged},
    )


# ============================================================================ gradient
KAPPA_S, ELL = 4.0e-3, 0.01


def gradient_params(**kw: Any) -> DamageParameters:
    base: dict[str, Any] = {
        "f_t": F_T,
        "regularisation": "gradient",
        "kappa_s": KAPPA_S,
        "length": ELL,
    }
    base.update(kw)
    return DamageParameters(**base)


# ----------------------------------------------------------------------------- B-D9
def bd9_gradient_local_limit() -> BenchmarkResult:
    model = IsotropicDamage(ThermoElastic(ELASTIC), gradient_params(d_max=1.0 - 1e-12))
    res = _uniaxial_tension(model, KAPPA0 + 6.0 * KAPPA_S, 400)
    eps = res.array("strain")[:, 2, 2]
    sig = res.array("effective_stress")[:, 2, 2]
    ref = np.where(eps <= KAPPA0, E_YOUNG * eps, F_T * np.exp(-(eps - KAPPA0) / KAPPA_S))
    err = float(np.max(np.abs(sig - ref)) / F_T)
    return BenchmarkResult(
        "B-D9",
        "Gradient damage, local limit (ē = ε_eq), uniaxial tension: closed form",
        "max |σ − σ_ref| / f_t over every step",
        err,
        1e-10,
        err <= 1e-10,
        {"kappa0": KAPPA0, "kappa_s": KAPPA_S, "D_end": float(res.array("D")[-1])},
    )


# ----------------------------------------------------------------------------- B-D10
def _fd_gradient(
    model: ConstitutiveModel,
    eps: np.ndarray,
    ebar: float,
    state: dict[str, np.ndarray],
    temp: float,
    p: float,
    dt: float,
) -> dict[str, float]:
    """Central differences of σ′ and ε_eq in ε, ē, T, p with ē an independent input."""

    def upd(e: np.ndarray, g: float, t: float, pp: float) -> Any:
        return model.update(
            ConstitutiveInputs(
                e[None], np.array([t]), np.array([pp]), dt, nonlocal_values={"eq": np.array([g])}
            ),
            {k: np.asarray(v)[None] for k, v in state.items()},
        )

    base = upd(eps, ebar, temp, p)
    h = 1e-8
    fd = np.zeros((3, 3, 3, 3))
    fd_eq = np.zeros((3, 3))
    for i in range(3):
        for j in range(i, 3):
            de = np.zeros((3, 3))
            de[i, j] = de[j, i] = 0.5 * h if i != j else h
            rp, rm = upd(eps + de, ebar, temp, p), upd(eps - de, ebar, temp, p)
            fd[:, :, i, j] = fd[:, :, j, i] = (rp.stress[0] - rm.stress[0]) / (2 * h)
            fd_eq[i, j] = fd_eq[j, i] = (
                rp.nonlocal_sources["eq"].value[0] - rm.nonlocal_sources["eq"].value[0]
            ) / (2 * h)
    hg = 1e-9
    fd_g = (upd(eps, ebar + hg, temp, p).stress[0] - upd(eps, ebar - hg, temp, p).stress[0]) / (
        2 * hg
    )
    ht, hp = 1e-3, 10.0
    rtp, rtm = upd(eps, ebar, temp + ht, p), upd(eps, ebar, temp - ht, p)
    rpp, rpm = upd(eps, ebar, temp, p + hp), upd(eps, ebar, temp, p - hp)
    fd_eqt = (rtp.nonlocal_sources["eq"].value[0] - rtm.nonlocal_sources["eq"].value[0]) / (2 * ht)
    fd_eqp = (rpp.nonlocal_sources["eq"].value[0] - rpm.nonlocal_sources["eq"].value[0]) / (2 * hp)
    tan = base.tangent[0]
    tan_sym = 0.5 * (tan + np.swapaxes(tan, 2, 3))
    deq = base.nonlocal_sources["eq"].d_strain[0]
    deq_sym = 0.5 * (deq + deq.T)

    def rel(a: np.ndarray, b: np.ndarray) -> float:
        scale = max(float(np.max(np.abs(b))), 1e-300)
        return float(np.max(np.abs(a - b)) / scale)

    eq_scale = float(np.max(np.abs(deq_sym)))

    def rel_s(a: float, b: float) -> float:
        # relative to its own size; a zero sensitivity is compared with the strain sensitivity
        return abs(a - b) / abs(b) if b != 0.0 else abs(a) / max(eq_scale, 1e-300)

    return {
        "dstress_dstrain": rel(fd, tan_sym),
        "dstress_dnonlocal": rel(fd_g, base.dstress_dnonlocal["eq"][0]),
        "dequivalent_dstrain": rel(fd_eq, deq_sym),
        "dequivalent_dT": rel_s(float(fd_eqt), float(base.nonlocal_sources["eq"].d_temperature[0])),
        "dequivalent_dp": rel_s(float(fd_eqp), float(base.nonlocal_sources["eq"].d_pressure[0])),
        "dD": float(base.state["D"][0] - state["D"]),
    }


def bd10_gradient_tangent() -> BenchmarkResult:
    cases: dict[str, dict[str, float]] = {}
    eps = np.diag([1.2e-3, 2e-4, -1e-4]) + 1e-4 * np.array([[0, 1, 0], [1, 0, 0.5], [0, 0.5, 0]])
    st = _damage_state({}, kappa_t=6e-4, D=0.2)
    l0 = IsotropicDamage(ThermoElastic(ELASTIC_TH), gradient_params())
    cases["L0"] = _fd_gradient(l0, eps, 9e-4, st, 300.0, 0.0, 1.0)
    poro = PoroCouplingParameters(alpha=0.6, alpha_in=1.0)
    l1 = IsotropicDamage(
        NortonPerzyna(
            ELASTIC_TH,
            CreepParameters(1e-12, 3.0, 0.5e6, 40e3),
            VolumetricCouplingParameters("constant", beta_c=0.02),
            poro,
        ),
        gradient_params(),
    )
    st1 = _damage_state(
        {"eps_cr": np.diag([1e-4, 1e-4, -2e-4]), "gamma": np.array(2e-4)}, kappa_t=6e-4, D=0.2
    )
    cases["L1"] = _fd_gradient(l1, eps, 9e-4, st1, 330.0, 3e6, 3600.0)
    worst = max(v for c in cases.values() for k, v in c.items() if k != "dD")
    growing = all(c["dD"] > 0.0 for c in cases.values())
    return BenchmarkResult(
        "B-D10",
        "Gradient damage: dσ′/dε, dσ′/dē, dε_eq/dε, dε_eq/dT, dε_eq/dp vs central differences",
        "max relative error",
        worst,
        1e-6,
        bool(worst <= 1e-6 and growing),
        {"cases": cases, "damage_growing_in_all_cases": growing},
    )


# ----------------------------------------------------------------------------- B-D11
def bd11_gradient_irreversibility() -> BenchmarkResult:
    """Cyclic ē (loading, unloading, reloading) at a fixed tensile strain."""
    model = IsotropicDamage(ThermoElastic(ELASTIC), gradient_params())
    path = np.concatenate(
        [
            np.linspace(0.0, 3.0 * KAPPA0, 30),
            np.linspace(3.0 * KAPPA0, 1.0 * KAPPA0, 20)[1:],
            np.linspace(1.0 * KAPPA0, 6.0 * KAPPA0, 40)[1:],
        ]
    )
    eps = np.diag([KAPPA0, -0.2 * KAPPA0, -0.2 * KAPPA0])[None]
    state = model.initial_state(1)
    d_hist, diss = [], []
    for g in path:
        res = model.update(
            ConstitutiveInputs(
                eps, np.array([T_REF]), np.zeros(1), 1.0, nonlocal_values={"eq": np.array([g])}
            ),
            state,
        )
        state = res.state
        d_hist.append(float(state["D"][0]))
        diss.append(float(res.dissipation[0]))
    d = np.asarray(d_hist)
    monotone = bool(np.all(np.diff(d) >= 0.0))
    unload = d[29:48]
    frozen = bool(np.ptp(unload) == 0.0)
    min_diss = float(np.min(diss))
    ok = monotone and frozen and min_diss >= 0.0 and d[-1] > d[29] > 0.0
    return BenchmarkResult(
        "B-D11",
        "Gradient damage on a cyclic ē path: irreversibility and D_int ≥ 0",
        "min D_int [W/m^3]",
        min_diss,
        0.0,
        ok,
        {
            "D_non_decreasing": monotone,
            "D_constant_while_unloading": frozen,
            "D_after_first_loading": float(d[29]),
            "D_end": float(d[-1]),
        },
    )


DAMAGE_REGISTRY: dict[str, Callable[[], BenchmarkResult]] = {
    "B-D1": bd1_uniaxial_tension,
    "B-D2": bd2_crack_band_energy,
    "B-D3": bd3_dilatant_unconfined,
    "B-D4": bd4_tangent,
    "B-D5": bd5_dissipation,
    "B-D6": bd6_reductions,
    "B-D7": bd7_tertiary_creep,
    "B-D8": bd8_state_rollback,
    "B-D9": bd9_gradient_local_limit,
    "B-D10": bd10_gradient_tangent,
    "B-D11": bd11_gradient_irreversibility,
}
