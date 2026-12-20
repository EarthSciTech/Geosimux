"""Fault-stability indicators: closed-form checks."""

import math

import numpy as np
import pytest

from geosimux.fractures.indicators import (
    coulomb_failure_function,
    critical_pressure_increase,
    dilation_tendency,
    resolve,
    slip_tendency,
)

# tension-positive principal stresses: σ1 = 30 MPa vertical, σ3 = 10 MPa horizontal (compression)
SIG = np.diag([-10e6, -10e6, -30e6])


def _plane(dip_deg: float) -> np.ndarray:
    d = math.radians(dip_deg)
    return np.array([math.sin(d), 0.0, math.cos(d)])


def test_resolved_stress_mohr_circle():
    for dip in (0.0, 30.0, 60.0, 90.0):
        r = resolve(SIG, _plane(dip))
        two = 2.0 * math.radians(dip)
        # normal at angle θ = dip from σ1 (vertical): σn = (σ1+σ3)/2 + (σ1−σ3)/2 cos 2θ
        assert r.sigma_n[0] == pytest.approx(20e6 + 10e6 * math.cos(two), rel=1e-14)
        assert r.tau[0] == pytest.approx(10e6 * abs(math.sin(two)), rel=1e-12, abs=1e-6)


def test_pore_pressure_reduces_effective_normal_stress_only():
    r0, r1 = resolve(SIG, _plane(60.0)), resolve(SIG, _plane(60.0), pressure=4e6, biot=0.8)
    assert r1.sigma_n[0] == pytest.approx(r0.sigma_n[0] - 3.2e6, rel=1e-14)
    assert r1.tau[0] == pytest.approx(r0.tau[0], rel=1e-14)


def test_slip_tendency_and_coulomb():
    r = resolve(SIG, _plane(60.0))
    ts = slip_tendency(r)[0]
    assert ts == pytest.approx(r.tau[0] / r.sigma_n[0])
    cff = coulomb_failure_function(r, friction=ts)[0]
    assert abs(cff) < 1e-6
    # the critical pressure increase brings T_s to μ: check by re-resolving
    mu = 0.6
    dp = critical_pressure_increase(r, friction=mu)[0]
    r2 = resolve(SIG, _plane(60.0), pressure=dp)
    assert coulomb_failure_function(r2, friction=mu)[0] == pytest.approx(0.0, abs=1e-6)


def test_slip_tendency_tensile_plane_is_infinite():
    r = resolve(np.diag([5e6, -10e6, -10e6]), np.array([1.0, 0, 0]))
    assert np.isinf(slip_tendency(r)[0])


def test_dilation_tendency_limits_and_pressure_independence():
    assert dilation_tendency(SIG, _plane(90.0))[0] == pytest.approx(1.0)  # normal ∥ σ3
    assert dilation_tendency(SIG, _plane(0.0))[0] == pytest.approx(0.0)  # normal ∥ σ1
    assert dilation_tendency(-5e6 * np.eye(3), _plane(45.0))[0] == 0.0  # isotropic
    shifted = SIG + 4e6 * np.eye(3)
    assert dilation_tendency(shifted, _plane(37.0))[0] == pytest.approx(
        dilation_tendency(SIG, _plane(37.0))[0], rel=1e-12
    )


def test_vectorised_shapes():
    normals = np.array([_plane(a) for a in (10.0, 50.0, 80.0)])
    r = resolve(np.broadcast_to(SIG, (3, 3, 3)), normals, pressure=np.array([0.0, 1e6, 2e6]))
    assert r.sigma_n.shape == (3,) and r.tau.shape == (3,)
    with pytest.raises(ValueError):
        critical_pressure_increase(r, friction=0.0)


def test_dilation_tendency_geostatic_k0_equals_sin2_dip():
    """T-I2: σ_v > σ_h = K₀σ_v (+ p), plane dipping δ: T_d = sin²δ."""
    from geosimux.fractures.indicators import dilation_tendency

    for sv, k0, p, dip in ((25e6, 0.6, 10e6, 60.0), (40e6, 0.8, 0.0, 30.0)):
        sig = -np.diag([k0 * sv, k0 * sv, sv]) - p * np.eye(3)  # tension positive, total
        d = np.radians(dip)
        n = np.array([np.sin(d), 0.0, np.cos(d)])
        assert float(dilation_tendency(sig, n)[0]) == pytest.approx(np.sin(d) ** 2, abs=1e-12)


def test_conductive_run():
    """T-I1."""
    from geosimux.fractures.indicators import conductive_run

    z = np.arange(6.0)
    assert conductive_run(z, np.ones(6, bool)) == (5.0, True)
    assert conductive_run(z, np.zeros(6, bool)) == (0.0, False)
    assert conductive_run(z, np.array([1, 1, 0, 1, 1, 1], bool)) == (2.0, False)
    # two nodes per level (across the strike), unsorted: a level counts if any node conducts
    zz = np.concatenate([z, z])[::-1]
    kk = np.concatenate([[1, 0, 1, 1, 0, 0], [0, 1, 0, 0, 0, 0]]).astype(bool)[::-1]
    assert conductive_run(zz, kk) == (3.0, False)
    assert conductive_run(np.zeros(0), np.zeros(0, bool)) == (0.0, False)
