import pytest

from geosimux.core.errors import TimeStepTooSmall
from geosimux.solvers.time_control import (
    StepMetrics,
    StepOutcome,
    TimeController,
    TimeStepPolicy,
    integrate,
)


def policy(**kw):
    base = dict(dt_initial=1.0, dt_min=1e-3, dt_max=10.0)
    base.update(kw)
    return TimeStepPolicy(**base)


def test_steps_land_exactly_on_breakpoints():
    tc = TimeController(policy(), 0.0, 20.0, breakpoints=[2.5, 7.0])
    visited = []
    while not tc.finished:
        t = tc.propose()
        tc.accept(t, StepMetrics(newton_iterations=1))
        visited.append(t)
    assert 2.5 in visited and 7.0 in visited and visited[-1] == 20.0


def test_step_growth_is_capped_and_reset_after_breakpoint():
    tc = TimeController(policy(dt_after_breakpoint=0.1), 0.0, 100.0, breakpoints=[50.0])
    while tc.t < 50.0:
        tc.accept(tc.propose(), StepMetrics(newton_iterations=1))
    assert tc.t == 50.0
    assert tc.dt == pytest.approx(0.1)


def test_predictive_control_respects_dgamma_limit():
    tc = TimeController(policy(max_dgamma=1e-3), 0.0, 100.0)
    tc.accept(1.0, StepMetrics(newton_iterations=1, max_dgamma=2e-3))
    assert tc.dt == pytest.approx(0.45)


def test_assess_rejects_inaccurate_steps():
    tc = TimeController(policy(max_dgamma=1e-3, max_iterations=5), 0.0, 10.0)
    assert tc.assess(StepMetrics(newton_iterations=6))[0] is False
    assert tc.assess(StepMetrics(newton_iterations=1, max_dgamma=2e-3))[0] is False
    assert tc.assess(StepMetrics(newton_iterations=1, max_recovery_increment=0.5))[0] is False
    assert tc.assess(StepMetrics(newton_iterations=1))[0] is True


def test_rejection_cuts_and_eventually_raises():
    tc = TimeController(policy(), 0.0, 10.0)
    tc.reject("test", attempted_end=1.0)
    assert tc.dt == pytest.approx(0.5)
    with pytest.raises(TimeStepTooSmall):
        for _ in range(20):
            tc.reject("test", attempted_end=tc.t + tc.dt)


class _FlakyDriver:
    """Fails every step longer than 0.3 s; records commits and rollbacks."""

    def __init__(self):
        self.commits, self.rollbacks = 0, 0

    def try_step(self, t_n, t_np1):
        if t_np1 - t_n > 0.3:
            return StepOutcome(converged=False, failure_reason="too long")
        return StepOutcome(converged=True, metrics=StepMetrics(newton_iterations=8))

    def commit(self, t_np1):
        self.commits += 1

    def rollback(self):
        self.rollbacks += 1


def test_integrate_rolls_back_every_failed_attempt():
    driver = _FlakyDriver()
    report = integrate(driver, TimeController(policy(target_iterations=6), 0.0, 3.0))
    assert driver.rollbacks == report.n_rejected > 0
    assert driver.commits == report.n_accepted


def test_slip_increment_criterion_is_off_by_default_and_limits_steps():
    """max_dslip rejects and predicts like max_dgamma; None leaves it off."""
    off = TimeController(policy(), 0.0, 10.0)
    assert off.assess(StepMetrics(newton_iterations=1, max_dslip=1.0))[0] is True
    tc = TimeController(policy(max_dslip=1e-4), 0.0, 100.0)
    ok, reason = tc.assess(StepMetrics(newton_iterations=1, max_dslip=2e-4))
    assert ok is False and "slip" in reason
    tc.accept(1.0, StepMetrics(newton_iterations=1, max_dslip=4e-4))
    assert tc.dt == pytest.approx(0.9 * 1.0 * 1e-4 / 4e-4)
    with pytest.raises(ValueError, match="max_dslip"):
        policy(max_dslip=0.0)


@pytest.mark.parametrize("name", ["max_dp", "max_dT"])
def test_transient_increment_criteria(name):
    """T-3: pressure and temperature increments reject and predict; None is off."""
    off = TimeController(policy(), 0.0, 10.0)
    assert off.assess(StepMetrics(newton_iterations=1, **{name: 1e9}))[0] is True
    tc = TimeController(policy(**{name: 1e5}), 0.0, 100.0)
    ok, reason = tc.assess(StepMetrics(newton_iterations=1, **{name: 2e5}))
    assert ok is False and "Δ" in reason
    tc.accept(1.0, StepMetrics(newton_iterations=1, **{name: 4e5}))
    assert tc.dt == pytest.approx(0.9 * 1.0 * 1e5 / 4e5)
    with pytest.raises(ValueError, match=name):
        policy(**{name: -1.0})
