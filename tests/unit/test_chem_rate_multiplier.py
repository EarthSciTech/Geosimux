"""Chemical creep-rate factor: tests V1-V4.

V1  No multiplier against a multiplier of ones: every output bitwise identical, for every
    model whose update reads the multiplier.
V1b With a multiplier the algorithmic tangent still matches central differences.
V2  Norton: an update with factor F and step dt equals the update with F = 1 and step F dt
    (the factor scales the creep rate and nothing else), relative 1e-10.
V3  The same for the hardening models without static recovery (the M1 form of the sandstone
specimen cases).
V4  Factor lagged over the step, prescribed X(t), Norton under constant stress: the error of
    the creep strain against the exact integral falls at first order.
"""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from geosimux.constitutive.base import ConstitutiveInputs
from geosimux.constitutive.hardening import (
    AdditiveHardening,
    AdditiveKinematicHardening,
    MultiplicativeHardening,
    MultiplicativeKinematicHardening,
)
from geosimux.constitutive.norton import NortonPerzyna
from geosimux.constitutive.parameters import (
    AdditiveHardeningParameters,
    CreepParameters,
    KinematicHardeningParameters,
    MultiplicativeHardeningParameters,
    ThermoElasticParameters,
    VolumetricCouplingParameters,
)

ELASTIC = ThermoElasticParameters(20e9, 8e9, 3e-5, 293.15)
CREEP = CreepParameters(1e-9, 3.0, 1e6, 50e3)
COMPACTION = VolumetricCouplingParameters("compaction", beta_c0=0.8, sigma_c=1e6)


def models_all():
    """Every model class whose update applies the multiplier (with and without recovery)."""
    return {
        "norton": NortonPerzyna(ELASTIC, CREEP),
        "norton_compaction": NortonPerzyna(ELASTIC, CREEP, volumetric=COMPACTION),
        "additive_rec": AdditiveHardening(
            ELASTIC, CREEP, isotropic=AdditiveHardeningParameters(0.5e6, 10e6, 5e9, 3600.0, 30e3)
        ),
        "mult_power_rec": MultiplicativeHardening(
            ELASTIC, CREEP, isotropic=MultiplicativeHardeningParameters(4.0, 1e-4, 7200.0, 30e3)
        ),
        "mult_exp_m1": MultiplicativeHardening(
            ELASTIC,
            CREEP,
            isotropic=MultiplicativeHardeningParameters(1.0, 4e-3, None, form="exponential"),
            volumetric=COMPACTION,
        ),
        "add_kin": AdditiveKinematicHardening(
            ELASTIC,
            CREEP,
            isotropic=AdditiveHardeningParameters(0.0, 5e6, 1e9, None),
            kinematic=KinematicHardeningParameters(1e9, 100.0, 86400.0),
        ),
        "mult_kin": MultiplicativeKinematicHardening(
            ELASTIC,
            CREEP,
            isotropic=MultiplicativeHardeningParameters(9.0, 1e-5, None),
            kinematic=KinematicHardeningParameters(1e9, 100.0, None),
        ),
    }


def models_no_recovery():
    """Models in which the step enters only through the creep increment w = dt A Theta."""
    m = models_all()
    return {k: m[k] for k in ("norton", "norton_compaction", "mult_exp_m1", "mult_kin")} | {
        "mult_power": MultiplicativeHardening(
            ELASTIC, CREEP, isotropic=MultiplicativeHardeningParameters(4.0, 1e-4, None)
        )
    }


N_PTS = 3


def strain_path(n_steps=15):
    """Strain at the end of each step, (n_steps, N_PTS, 3, 3): compression with shear."""
    base = np.array(
        [[-1.0e-4, 4.0e-5, 0.0], [4.0e-5, -1.5e-4, 1.0e-5], [0.0, 1.0e-5, -4.5e-4]]
    )
    scale = np.array([0.8, 1.0, 1.2])
    out = []
    for k in range(1, n_steps + 1):
        f = min(1.0, k / 5.0)
        out.append(f * scale[:, None, None] * base[None])
    return np.array(out)


def run_path(model, mult, dt=600.0, dt_scale=1.0):
    st = {k: np.array(v, copy=True) for k, v in model.initial_state(N_PTS).items()}
    temp = np.full(N_PTS, 333.15)
    p = np.full(N_PTS, 5e6)
    outs = []
    for eps in strain_path():
        inp = ConstitutiveInputs(eps, temp, p, dt * dt_scale, rate_multiplier=mult)
        res = model.update(inp, st)
        outs.append(res)
        st = {k: np.array(v, copy=True) for k, v in res.state.items()}
    return outs


def arrays_of(res):
    out = {}
    for f in dataclasses.fields(res):
        v = getattr(res, f.name)
        if isinstance(v, np.ndarray):
            out[f.name] = v
        elif isinstance(v, dict):
            for k, a in v.items():
                if isinstance(a, np.ndarray):
                    out[f"{f.name}.{k}"] = a
    return out


@pytest.mark.parametrize("name", list(models_all()))
def test_v1_none_equals_ones_bitwise(name):
    model = models_all()[name]
    a = run_path(model, None)
    b = run_path(model, np.ones(N_PTS))
    for ra, rb in zip(a, b):
        xa, xb = arrays_of(ra), arrays_of(rb)
        assert xa.keys() == xb.keys()
        for k in xa:
            assert np.array_equal(xa[k], xb[k]), (name, k)
    # the path really creeps (otherwise the test proves nothing)
    assert np.max(np.abs(a[-1].state["eps_cr"])) > 1e-6


@pytest.mark.parametrize("name", ["norton", "mult_exp_m1", "mult_power_rec"])
def test_v1b_tangent_with_multiplier(name):
    model = models_all()[name]
    mult = np.array([0.3, 0.1, 2.0])
    path = strain_path()
    st = {k: np.array(v, copy=True) for k, v in model.initial_state(N_PTS).items()}
    temp, p, dt = np.full(N_PTS, 333.15), np.full(N_PTS, 5e6), 600.0
    for eps in path[:-1]:
        res = model.update(ConstitutiveInputs(eps, temp, p, dt, rate_multiplier=mult), st)
        st = {k: np.array(v, copy=True) for k, v in res.state.items()}
    eps = path[-1]
    res = model.update(ConstitutiveInputs(eps, temp, p, dt, rate_multiplier=mult), st)
    h = 1e-9
    num = np.zeros_like(res.tangent)
    for i in range(3):
        for j in range(3):
            d = np.zeros((3, 3))
            d[i, j] += 0.5 * h
            d[j, i] += 0.5 * h
            sp = model.update(ConstitutiveInputs(eps + d, temp, p, dt, rate_multiplier=mult), st)
            sm = model.update(ConstitutiveInputs(eps - d, temp, p, dt, rate_multiplier=mult), st)
            num[:, :, :, i, j] = (sp.stress - sm.stress) / (2 * h)
    sym_t = 0.5 * (res.tangent + np.swapaxes(res.tangent, 3, 4))
    scale = np.max(np.abs(sym_t))
    assert np.max(np.abs(sym_t - num)) < 1e-5 * scale


@pytest.mark.parametrize("factor", [0.1, 0.3, 1.5, 2.0])
@pytest.mark.parametrize("name", list(models_no_recovery()))
def test_v2_v3_factor_equals_scaled_step(name, factor):
    model = models_no_recovery()[name]
    a = run_path(model, np.full(N_PTS, factor))
    b = run_path(model, None, dt_scale=factor)
    for ra, rb in zip(a, b):
        for key in ("stress",):
            s = np.max(np.abs(rb.stress))
            assert np.max(np.abs(ra.stress - rb.stress)) <= 1e-10 * s, (name, factor)
        e = np.max(np.abs(rb.state["eps_cr"]))
        assert np.max(np.abs(ra.state["eps_cr"] - rb.state["eps_cr"])) <= 1e-10 * e, (name, factor)
    assert np.max(np.abs(a[-1].state["eps_cr"])) > 1e-6


def _uniaxial_creep(model, sigma_axial, times, mult_at):
    """Uniaxial compression at constant axial stress (lateral stress zero), one point.

    Returns the axial creep strain at each time; the factor of step n -> n+1 is mult_at(t_n).
    """
    st = {k: np.array(v, copy=True) for k, v in model.initial_state(1).items()}
    temp, p = np.full(1, 293.15), np.zeros(1)
    ez, er = 0.0, 0.0
    out = [0.0]
    for n in range(1, len(times)):
        dt = float(times[n] - times[n - 1])
        mult = np.array([mult_at(times[n - 1])])
        for _ in range(60):
            eps = np.diag([er, er, ez])[None]
            res = model.update(ConstitutiveInputs(eps, temp, p, dt, rate_multiplier=mult), st)
            s, tg = res.stress[0], res.tangent[0]
            r = np.array([s[2, 2] - sigma_axial, s[0, 0]])
            if np.max(np.abs(r)) < 1e-9 * abs(sigma_axial):
                break
            jac = np.array(
                [[tg[2, 2, 2, 2], tg[2, 2, 0, 0] + tg[2, 2, 1, 1]],
                 [tg[0, 0, 2, 2], tg[0, 0, 0, 0] + tg[0, 0, 1, 1]]]
            )
            d = np.linalg.solve(jac, -r)
            ez, er = ez + d[0], er + d[1]
        else:
            raise RuntimeError("point Newton did not converge")
        st = {k: np.array(v, copy=True) for k, v in res.state.items()}
        out.append(-float(st["eps_cr"][0][2, 2]))
    return np.array(out)


def test_v4_lagged_factor_first_order():
    model = NortonPerzyna(ELASTIC, CREEP)
    a_fac, t_end = 0.3, 3600.0
    chi = lambda t: t / t_end  # X/X_ref rising linearly to 1
    f = lambda t: a_fac ** chi(t)
    q = 5e6
    # von Mises creep rate at F = 1 (T = T_ref), with the creep threshold of CREEP
    rate_ref = CREEP.rate_factor * ((q - CREEP.threshold) / CREEP.sigma_ref) ** CREEP.stress_exponent
    exact = rate_ref * t_end * (a_fac - 1.0) / np.log(a_fac)  # axial creep strain at t_end
    errs = []
    for n in (10, 20, 40):
        times = np.linspace(0.0, t_end, n + 1)
        e = _uniaxial_creep(model, -q, times, f)[-1]
        errs.append(abs(e - exact) / exact)
    orders = [np.log2(errs[i] / errs[i + 1]) for i in range(2)]
    assert all(0.8 <= o <= 1.2 for o in orders), (errs, orders)
    assert errs[-1] < 2e-2
