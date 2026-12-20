"""Material-point benchmarks of the nonlocal channels ``zeta`` and ``alpha``.

B-D12 (dilatant gradient damage), B-P8 (nonlocal plasticity tangent) and B-P9 (fixed point
against local plasticity). The criteria were fixed before the code.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np

from geosimux.constitutive.base import ConstitutiveInputs, ConstitutiveModel, ConstitutiveResult
from geosimux.constitutive.damage import DamageParameters, IsotropicDamage
from geosimux.constitutive.parameters import (
    CreepParameters,
    PoroCouplingParameters,
    VolumetricCouplingParameters,
)
from geosimux.constitutive.plasticity import ElastoPlastic, NortonPlastic
from geosimux.verification.plasticity_benchmarks import ELASTIC_TH, _dp
from geosimux.verification.result import BenchmarkResult

SOFT = {"hardening": "exponential", "alpha_s": 0.01, "c_res": 0.5e6}
POROC = PoroCouplingParameters(alpha=0.6, alpha_in=1.0)


def _update(
    model: ConstitutiveModel,
    eps: np.ndarray,
    state: dict[str, np.ndarray],
    temp: float,
    p: float,
    dt: float,
    nl: dict[str, float] | None,
) -> ConstitutiveResult:
    return model.update(
        ConstitutiveInputs(
            eps[None],
            np.array([temp]),
            np.array([p]),
            dt,
            nonlocal_values=None if nl is None else {k: np.array([v]) for k, v in nl.items()},
        ),
        {k: np.asarray(v, dtype=float)[None] for k, v in state.items()},
    )


def fd_nonlocal(
    model: ConstitutiveModel,
    eps: np.ndarray,
    state: dict[str, np.ndarray],
    temp: float,
    p: float,
    dt: float,
    nl: dict[str, float],
    channel: str,
) -> dict[str, float]:
    """Central differences of σ′, Δε_v^in and the channel source in ε, s̄, T and p."""

    def up(e: np.ndarray, g: float, t: float, pp: float) -> ConstitutiveResult:
        return _update(model, e, state, t, pp, dt, {**nl, channel: g})

    g0 = nl[channel]
    base = up(eps, g0, temp, p)
    src = base.nonlocal_sources[channel]
    h = 1e-8
    fd_t = np.zeros((3, 3, 3, 3))
    fd_s = np.zeros((3, 3))
    for i in range(3):
        for j in range(i, 3):
            de = np.zeros((3, 3))
            de[i, j] = de[j, i] = 0.5 * h if i != j else h
            rp, rm = up(eps + de, g0, temp, p), up(eps - de, g0, temp, p)
            fd_t[:, :, i, j] = fd_t[:, :, j, i] = (rp.stress[0] - rm.stress[0]) / (2 * h)
            fd_s[i, j] = fd_s[j, i] = (
                rp.nonlocal_sources[channel].value[0] - rm.nonlocal_sources[channel].value[0]
            ) / (2 * h)
    hg = 1e-7  # the s̄ step (1e-9 is round-off dominated for s̄ ~ 1e-3)
    rgp, rgm = up(eps, g0 + hg, temp, p), up(eps, g0 - hg, temp, p)
    fd_sg = (rgp.stress[0] - rgm.stress[0]) / (2 * hg)
    fd_vg = (rgp.inelastic_volumetric_increment[0] - rgm.inelastic_volumetric_increment[0]) / (
        2 * hg
    )
    fd_srcg = (rgp.nonlocal_sources[channel].value[0] - rgm.nonlocal_sources[channel].value[0]) / (
        2 * hg
    )
    ht, hp = 1e-3, 10.0
    fd_srct = (
        up(eps, g0, temp + ht, p).nonlocal_sources[channel].value[0]
        - up(eps, g0, temp - ht, p).nonlocal_sources[channel].value[0]
    ) / (2 * ht)
    fd_srcp = (
        up(eps, g0, temp, p + hp).nonlocal_sources[channel].value[0]
        - up(eps, g0, temp, p - hp).nonlocal_sources[channel].value[0]
    ) / (2 * hp)
    tan = base.tangent[0]
    tan_sym = 0.5 * (tan + np.swapaxes(tan, 2, 3))
    ds = 0.5 * (src.d_strain[0] + src.d_strain[0].T)
    scale_s = max(float(np.max(np.abs(ds))), 1e-300)

    def rel(a: np.ndarray, b: np.ndarray, scale: float | None = None) -> float:
        sc = scale if scale is not None else max(float(np.max(np.abs(b))), 1e-300)
        return float(np.max(np.abs(np.asarray(a) - np.asarray(b))) / sc)

    def rel_s(a: float, b: float) -> float:
        return abs(a - b) / abs(b) if b != 0.0 else abs(a) / scale_s

    stress_scale = float(np.max(np.abs(tan_sym))) * 1e-3  # a 1e-3 change of the variable
    return {
        "dstress_dstrain": rel(fd_t, tan_sym),
        "dstress_dnonlocal": rel(
            fd_sg,
            base.dstress_dnonlocal[channel][0],
            max(float(np.max(np.abs(base.dstress_dnonlocal[channel][0]))), stress_scale),
        ),
        "dvin_dnonlocal": rel_s(
            float(fd_vg), float(base.dinelastic_volumetric_dnonlocal.get(channel, [0.0])[0])
        ),
        "dsource_dstrain": rel(fd_s, ds),
        "dsource_dnonlocal": rel_s(float(fd_srcg), float(src.d_nonlocal.get(channel, [0.0])[0])),
        "dsource_dT": rel_s(float(fd_srct), float(src.d_temperature[0])),
        "dsource_dp": rel_s(float(fd_srcp), float(src.d_pressure[0])),
        "plastic_or_growing": float(np.max(np.abs(base.dstress_dnonlocal[channel][0])) > 0.0),
    }


# ----------------------------------------------------------------------------- B-D12
def _bd12_model() -> IsotropicDamage:
    return IsotropicDamage(
        ElastoPlastic(ELASTIC_TH, _dp(h=150e6), POROC),
        DamageParameters(
            zeta0=1e-4, zeta_d=2e-3, d_v_max=0.999, regularisation="gradient", length=0.01
        ),
    )


def _bd12_state(model: IsotropicDamage) -> dict[str, np.ndarray]:
    st = {k: v[0] for k, v in model.initial_state(1).items()}
    st.update(
        {
            "eps_p": np.diag([4e-4, 4e-4, -9e-4]),
            "alpha_p": np.array(0.002),
            "zeta_d": np.array(3e-4),
            "kappa_v": np.array(3e-4),
            "D": np.array(0.1),
        }
    )
    return st


def bd12_dilatant_gradient() -> BenchmarkResult:
    model = _bd12_model()
    st = _bd12_state(model)
    eps = np.diag([2e-3, 2e-3, -6e-3])
    fd = fd_nonlocal(model, eps, st, 330.0, 3e6, 1.0, {"zeta": 6e-4}, "zeta")
    # local limit: no ζ̄ equals ζ̄ = ζ_{n+1}
    loc = _update(model, eps, st, 330.0, 3e6, 1.0, None)
    zeta = float(loc.nonlocal_sources["zeta"].value[0])
    nl = _update(model, eps, st, 330.0, 3e6, 1.0, {"zeta": zeta})
    lim = float(np.max(np.abs(nl.stress - loc.stress)) / np.max(np.abs(loc.stress)))
    worst = max(v for k, v in fd.items() if k != "plastic_or_growing")
    ok = worst <= 1e-6 and lim <= 1e-14 and fd["plastic_or_growing"] > 0.0
    return BenchmarkResult(
        "B-D12",
        "Dilatant gradient damage (EP base): tangents vs central differences, local limit",
        "max relative error",
        worst,
        1e-6,
        bool(ok),
        {"fd": fd, "local_limit_rel_difference": lim, "D_local": float(loc.state["D"][0])},
    )


# ----------------------------------------------------------------------------- B-P8
def bp8_nonlocal_plasticity_tangent() -> BenchmarkResult:
    cases: dict[str, dict[str, float]] = {}
    ep = ElastoPlastic(ELASTIC_TH, _dp(**SOFT), POROC, nonlocal_length=0.01, over_nonlocal=2.0)
    st = {"eps_p": np.diag([4e-4, 4e-4, -9e-4]), "alpha_p": np.array(0.002)}
    eps_c = np.diag([1e-3, 1e-3, -6e-3]) + 1e-4 * np.array([[0, 1, 0], [1, 0, 0.5], [0, 0.5, 0]])
    cases["EP_cone"] = fd_nonlocal(ep, eps_c, st, 330.0, 3e6, 1.0, {"alpha": 0.003}, "alpha")
    eps_a = np.diag([2e-3, 2e-3, 2e-3])  # beyond the apex in hydrostatic tension
    cases["EP_apex"] = fd_nonlocal(ep, eps_a, st, 330.0, 3e6, 1.0, {"alpha": 0.003}, "alpha")
    l1p = NortonPlastic(
        ELASTIC_TH,
        CreepParameters(1e-12, 3.0, 0.5e6, 40e3),
        _dp(**SOFT),
        VolumetricCouplingParameters("constant", beta_c=0.02),
        POROC,
        nonlocal_length=0.01,
        over_nonlocal=2.0,
    )
    st1 = {
        **st,
        "eps_cr": np.diag([1e-4, 1e-4, -2e-4]),
        "gamma": np.array(2e-4),
    }
    cases["L1P_cone"] = fd_nonlocal(l1p, eps_c, st1, 330.0, 3e6, 60.0, {"alpha": 0.003}, "alpha")
    worst = max(v for c in cases.values() for k, v in c.items() if k != "plastic_or_growing")
    active = all(c["plastic_or_growing"] > 0.0 for c in cases.values())
    return BenchmarkResult(
        "B-P8",
        "Nonlocal plasticity (EP cone and apex, L1P): tangents vs central differences",
        "max relative error",
        worst,
        1e-6,
        bool(worst <= 1e-6 and active),
        {"cases": cases, "plastic_in_all_cases": active},
    )


# ----------------------------------------------------------------------------- B-P9
def bp9_fixed_point() -> BenchmarkResult:
    """ᾱ̄ iterated to the local ᾱ_{n+1}: the nonlocal-mode stress equals local EP."""
    local = ElastoPlastic(ELASTIC_TH, _dp(**SOFT), POROC)
    nonloc = ElastoPlastic(ELASTIC_TH, _dp(**SOFT), POROC, nonlocal_length=0.01, over_nonlocal=2.0)
    st = {"eps_p": np.diag([4e-4, 4e-4, -9e-4]), "alpha_p": np.array(0.002)}
    eps = np.diag([1e-3, 1e-3, -6e-3]) + 1e-4 * np.array([[0, 1, 0], [1, 0, 0.5], [0, 0.5, 0]])
    ref = _update(local, eps, st, 330.0, 3e6, 1.0, None)
    k = float(st["alpha_p"])
    its = 0
    for it_ in range(1, 51):  # Newton on g(k) = ᾱ(k) − k
        its = it_
        r = _update(nonloc, eps, st, 330.0, 3e6, 1.0, {"alpha": k})
        src = r.nonlocal_sources["alpha"]
        g = float(src.value[0]) - k
        dg = float(src.d_nonlocal["alpha"][0]) - 1.0
        k -= g / dg
        if abs(g) <= 1e-15:
            break
    r = _update(nonloc, eps, st, 330.0, 3e6, 1.0, {"alpha": k})
    err = float(np.max(np.abs(r.stress - ref.stress)) / np.max(np.abs(ref.stress)))
    plastic = float(ref.state["alpha_p"][0]) > float(st["alpha_p"])
    return BenchmarkResult(
        "B-P9",
        "Nonlocal plasticity at the fixed point ᾱ̄ = ᾱ: equals local EP (softening, m = 2)",
        "relative stress difference",
        err,
        1e-10,
        bool(err <= 1e-10 and plastic),
        {
            "alpha_local": float(ref.state["alpha_p"][0]),
            "alpha_fixed_point": k,
            "iterations": its,
            "plastic": plastic,
        },
    )


NONLOCAL_REGISTRY: dict[str, Callable[[], BenchmarkResult]] = {
    "B-D12": bd12_dilatant_gradient,
    "B-P8": bp8_nonlocal_plasticity_tangent,
    "B-P9": bp9_fixed_point,
}

_ = Any
