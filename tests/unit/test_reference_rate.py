"""Frozen-state reference rate and shadow strain (MP-K1)."""

from itertools import pairwise
from pathlib import Path

import numpy as np
import pytest

from geosimux.config.loader import load_material
from geosimux.constitutive.registry import build_model
from geosimux.core.tensors import COMPONENTS
from geosimux.driver.material_point import MaterialPointDriver
from geosimux.loading.waveforms import Constant, Waveform

ROOT = Path(__file__).resolve().parents[2]
MATS = ROOT / "configs" / "materials"
LEVELS = ("L1", "L2a", "L2b", "L3a", "L3b", "L3k")


def _model(level):
    return build_model(load_material(MATS / f"synthetic_caprock_{level}.yaml"))


def _random_stress(rng, n):
    a = rng.normal(scale=8e6, size=(n, 3, 3))
    return 0.5 * (a + np.swapaxes(a, 1, 2)) - 20e6 * np.eye(3)


@pytest.mark.parametrize("level", LEVELS)
def test_frozen_state_law_of_every_caprock_level_is_l1(level):
    rng = np.random.default_rng(7)
    stress = _random_stress(rng, 50)
    temp = 300.0 + 40.0 * rng.random(50)
    ref = _model("L1").reference_creep_rate(stress, temp)
    got = _model(level).reference_creep_rate(stress, temp)
    assert np.max(np.abs(got - ref)) <= 1e-14 * np.max(np.abs(ref))
    assert np.max(np.abs(ref)) > 0.0


def test_reference_rate_is_deviatoric_flow_plus_compaction():
    m = _model("L1")
    stress = np.diag([-14.4e6, -14.4e6, -20.4e6])[None]  # q = 6 MPa
    rate = m.reference_creep_rate(stress, np.array([323.15]))[0]
    gdot = 2e-12 * 6.0**3  # Θ = 1 at T0
    expected = gdot * (np.diag([-0.5, -0.5, 1.0]) * -1.0 + (-0.05 / 3.0) * np.eye(3))
    assert rate == pytest.approx(expected, rel=1e-12, abs=1e-30)


def test_thermoelastic_reference_rate_is_zero():
    m = _model("L0")
    out = m.reference_creep_rate(np.zeros((4, 3, 3)) - 1e7 * np.eye(3), np.full(4, 320.0))
    assert out.shape == (4, 3, 3) and not np.any(out)


class _Ramp(Waveform):
    def __init__(self, a, b, t1):
        self.a, self.b, self.t1 = a, b, t1

    def value(self, t):
        return self.a + (self.b - self.a) * min(t / self.t1, 1.0)

    def breakpoints(self):
        return ()


def test_shadow_integration_reproduces_l1_creep_under_stress_control():
    """MP-K1: Σ Δt ε̇^ref(σ'_{n+1}, T_{n+1}) equals L1's creep strain (backward Euler)."""
    m = _model("L1")
    control = dict.fromkeys(COMPONENTS, "stress")
    ch = {f"stress.{c}": Constant(0.0) for c in ("xy", "xz", "yz")}
    ch["stress.xx"] = _Ramp(-14.4e6, -16.3e6, 5e6)
    ch["stress.yy"] = _Ramp(-14.4e6, -16.3e6, 5e6)
    ch["stress.zz"] = _Ramp(-20.4e6, -25.2e6, 5e6)
    ch["temperature"] = _Ramp(323.15, 313.15, 8e6)
    drv = MaterialPointDriver(m, control, ch, reference_temperature=323.15)
    drv.initialise(0.0)
    grid = np.linspace(0.0, 1e7, 201)
    for a, b in pairwise(grid):
        assert drv.try_step(float(a), float(b)).converged
        drv.commit(float(b))
    res = drv.result
    t = res.array("time")
    sig = res.array("effective_stress")
    temp = res.array("temperature")
    shadow = np.zeros((3, 3))
    for k in range(1, t.size):
        rate = m.reference_creep_rate(sig[k][None], np.array([temp[k]]))[0]
        shadow += (t[k] - t[k - 1]) * rate
    eps_cr = res.array("eps_cr")[-1]
    assert np.max(np.abs(shadow - eps_cr)) <= 1e-10 * np.max(np.abs(eps_cr))
