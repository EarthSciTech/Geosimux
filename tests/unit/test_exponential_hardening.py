"""Exponential strain hardening of level L2b.

EH-1 backward-Euler equations; EH-2 consistent tangent and temperature sensitivity against
finite differences; EH-3 power form → exponential form in the limit c → ∞ at fixed r₀/c;
EH-4 constant stress against the closed form γ = γ* ln(1 + B t/γ*), with first-order
convergence in the step size; EH-5 non-negative dissipation; EH-6 the material schema.
"""

import math

import numpy as np
import pytest

from geosimux.constitutive.base import ConstitutiveInputs
from geosimux.constitutive.hardening import MultiplicativeHardening
from geosimux.constitutive.parameters import (
    CreepParameters,
    MultiplicativeHardeningParameters,
    ThermoElasticParameters,
)
from geosimux.core.tensors import COMPONENTS, contract42, dev, sym, von_mises
from geosimux.driver.material_point import MaterialPointDriver
from geosimux.loading.waveforms import Constant, PiecewiseLinear
from geosimux.solvers.time_control import TimeStepPolicy

ELASTIC = ThermoElasticParameters(20e9, 8e9, 3e-5, 293.15)
CREEP = CreepParameters(1e-9, 3.0, 1e6, 50e3)
GSTAR = 2e-4
EXP = MultiplicativeHardeningParameters(1.0, GSTAR, 7200.0, 30e3, form="exponential")


def model(iso=EXP, creep=CREEP):
    return MultiplicativeHardening(ELASTIC, creep, isotropic=iso)


def states(m, n=300, seed=0):
    rng = np.random.default_rng(seed)
    eps = sym(rng.normal(size=(n, 3, 3))) * 2e-3
    st = m.initial_state(n)
    st["eps_cr"] = dev(sym(rng.normal(size=(n, 3, 3)))) * 1e-5
    st["r"] = rng.uniform(0.0, 1e-3, n)
    temp = 293.15 + rng.uniform(0.0, 60.0, n)
    return eps, st, temp


def update(m, eps, st, temp, dt=600.0):
    return m.update(ConstitutiveInputs(eps, temp, np.zeros(len(temp)), dt), st)


def test_eh1_backward_euler_equations():
    m = model()
    eps, st, temp = states(m)
    dt = 600.0
    res = update(m, eps, st, temp, dt)
    act = res.dgamma > 0
    assert act.sum() > 100
    q = von_mises(dev(res.stress))
    theta_c = np.exp(-CREEP.activation_energy / 8.314462618 * (1 / temp - 1 / 293.15))
    theta_r = np.exp(-EXP.activation_energy / 8.314462618 * (1 / temp - 1 / 293.15))
    r_new = res.state["r"]
    rate = (
        dt * CREEP.rate_factor * theta_c * np.maximum((q - 1e6) / 1e6, 0) ** 3
        * np.exp(-r_new / GSTAR)
    )  # fmt: skip
    assert np.allclose(res.dgamma[act], rate[act], rtol=1e-10)
    assert np.allclose(r_new - st["r"], res.dgamma - dt * theta_r / EXP.tau_r * r_new, atol=1e-15)


def test_eh2_tangent_and_temperature_sensitivity():
    m = model()
    eps, st, temp = states(m, n=60, seed=9)
    base = update(m, eps, st, temp)
    assert np.count_nonzero(base.dgamma) > 30
    h = 1e-9
    for i, j in [(0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2)]:
        e = np.zeros((3, 3))
        e[i, j] += 0.5
        e[j, i] += 0.5
        fd = (update(m, eps + h * e, st, temp).stress - update(m, eps - h * e, st, temp).stress) / (
            2 * h
        )
        exact = contract42(base.tangent, np.broadcast_to(e, eps.shape))
        assert np.abs(fd - exact).max() <= 1e-6 * np.abs(base.tangent).max()
    ht = 1e-4
    fd_t = (update(m, eps, st, temp + ht).stress - update(m, eps, st, temp - ht).stress) / (2 * ht)
    assert (
        np.abs(fd_t - base.dstress_dtemperature).max()
        <= 1e-6 * np.abs(base.dstress_dtemperature).max()
    )


def test_eh3_power_form_tends_to_exponential():
    eps, st, temp = states(model(), n=200, seed=4)
    st["r"] = np.full(200, 3e-4)
    target = update(model(), eps, st, temp)
    errs = []
    for c in (1e2, 1e3, 1e4):
        iso = MultiplicativeHardeningParameters(c, c * GSTAR, 7200.0, 30e3)
        res = update(model(iso), eps, st, temp)
        errs.append(np.abs(res.dgamma - target.dgamma).max() / np.abs(target.dgamma).max())
    assert errs[0] > errs[1] > errs[2]
    assert errs[2] < 1e-3


def _constant_stress_run(dt_max: float) -> tuple[np.ndarray, np.ndarray, float]:
    creep = CreepParameters(1e-11, 3.0)
    iso = MultiplicativeHardeningParameters(1.0, GSTAR, None, form="exponential")
    tau = 10e6
    channels = {f"stress.{c}": Constant(0.0) for c in COMPONENTS}
    channels["stress.xy"] = PiecewiseLinear((0.0, 1.0), (0.0, tau))
    driver = MaterialPointDriver(model(iso, creep), dict.fromkeys(COMPONENTS, "stress"), channels)
    pol = TimeStepPolicy(dt_initial=1.0, dt_min=1e-4, dt_max=dt_max, max_dgamma=1.0)
    res = driver.run(pol, 20 * 86400.0)
    b = 1e-11 * (math.sqrt(3.0) * tau / 1e6) ** 3
    return res.array("time"), np.cumsum(res.dgamma), b


def test_eh4_constant_stress_closed_form_and_order():
    errs = []
    for dt_max in (4 * 3600.0, 2 * 3600.0, 3600.0):
        t, g, b = _constant_stress_run(dt_max)
        exact = GSTAR * np.log1p(b * (t - 1.0) / GSTAR)
        errs.append(abs(g[-1] - exact[-1]) / exact[-1])
    orders = [math.log2(errs[k] / errs[k + 1]) for k in range(2)]
    assert errs[-1] < 2e-3, errs
    assert all(0.8 < o < 1.3 for o in orders), orders


@pytest.mark.parametrize("seed", [11, 12])
def test_eh5_dissipation_non_negative(seed):
    m = model()
    eps, st, temp = states(m, n=2000, seed=seed)
    eps[::2] *= 1e-3
    res = update(m, eps, st, temp)
    assert res.dissipation.min() >= 0.0
    assert res.admissibility_violations == 0


def test_eh6_schema_builds_exponential_form(tmp_path):
    from geosimux.config.loader import load_material
    from geosimux.constitutive.registry import build_model

    text = """schema_version: 1
material_id: test_exponential
description: test only
synthetic: true
sign_convention: tension_positive
provenance:
  source: test
elastic:
  K_d: 10 GPa
  G: 6 GPa
density:
  rho_s: 2600 kg/m^3
thermal:
  beta_s: 3e-5 1/K
  c_s: 900 J/(kg K)
  lambda_s: 2.0 W/(m K)
  T0: 20 degC
constitutive:
  level: L2b
  creep:
    A: 1e-11 1/s
    n: 3
  isotropic:
    form: multiplicative_exponential
    c: 1
    r0: 2e-4
"""
    f = tmp_path / "m.yaml"
    f.write_text(text, encoding="utf-8")
    m = build_model(load_material(f))
    assert m.params.form == "exponential" and m.params.r0 == pytest.approx(2e-4)
