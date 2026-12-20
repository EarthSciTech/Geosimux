"""Stage J: cavern gas states and the rate schedule (NumPy only)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from geosimux.coupling.cavern import IdealGas, RateSchedule, RateSegment, TabulatedGas


def test_cyclic_schedule_returns_to_initial_mass() -> None:
    sched = RateSchedule.cyclic(30.0, 3, 120.0, start=1.0)
    dm_in, dm_out = sched.increments(1.0, 91.0)
    assert dm_in == pytest.approx(360.0) and dm_out == pytest.approx(360.0)
    # first withdrawal phase removes half the working mass in P/8
    assert sched.increments(1.0, 1.0 + 30.0 / 8)[1] == pytest.approx(60.0)
    assert sched.rate(1.0 + 30.0 * 0.5) > 0.0
    assert 1.0 + 30.0 * 0.125 in sched.breakpoints(0.0, 100.0)


def test_increments_split_by_sign() -> None:
    sched = RateSchedule([RateSegment(0.0, 1.0, 2.0), RateSegment(1.0, 3.0, -1.0)])
    assert sched.increments(0.5, 2.0) == (pytest.approx(1.0), pytest.approx(1.0))


@pytest.mark.parametrize("gas", [IdealGas(2.016e-3, 14300.0), None])
def test_internal_energy_derivatives(gas: object) -> None:
    g = gas if gas is not None else TabulatedGas("H2")
    p, t = 11e6, 310.0
    s = g.state(p, t)  # type: ignore[attr-defined]
    dp, dt = 1e3, 1e-3
    up = (g.state(p + dp, t).u - g.state(p - dp, t).u) / (2 * dp)  # type: ignore[attr-defined]
    ut = (g.state(p, t + dt).u - g.state(p, t - dt).u) / (2 * dt)  # type: ignore[attr-defined]
    assert s.u_p == pytest.approx(up, rel=1e-3, abs=1e-9)
    assert s.u_t == pytest.approx(ut, rel=1e-3)


def test_ideal_gas_internal_energy() -> None:
    g = IdealGas(2.016e-3, 14300.0)
    s = g.state(5e6, 300.0)
    assert s.u == pytest.approx(g.cv * 300.0)
    assert g.gamma == pytest.approx(14300.0 / g.cv)
    assert math.isclose(s.rho, 5e6 * 2.016e-3 / (8.314462618 * 300.0))
    assert np.isfinite(s.u_p)


def test_matching_steady_drag() -> None:
    from geosimux.applications.h2_salt_cavern import DAY, matching

    m = matching(5e6)
    l2a = m["L2a_tau30"]
    assert l2a["R_star"] == pytest.approx(0.5 * l2a["R_sat"], rel=1e-12)
    assert m["L2a_tauNone"]["R_star"] == pytest.approx(0.3 * 5e6)
    assert l2a["h_R"] * m["eps_h"] == pytest.approx(l2a["R_sat"])
    assert m["eps_h"] == pytest.approx(m["gamma_dot_ref"] * 30 * DAY)
    assert m["L2b_tau30"]["A"] == pytest.approx(4.0 * m["A"])
