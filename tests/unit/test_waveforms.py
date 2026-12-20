import pytest

from geosimux.loading.waveforms import (
    Constant,
    PiecewiseLinear,
    Sinusoidal,
    StepSequence,
    TrapezoidalCycle,
    merge_breakpoints,
)

TRAP = TrapezoidalCycle(
    low=1.0,
    high=3.0,
    t_ramp_up=2.0,
    t_hold=5.0,
    t_ramp_down=2.0,
    t_dwell=1.0,
    n_cycles=3,
    t_start=10.0,
)


def test_trapezoid_values_and_phases():
    assert TRAP.period == 10.0
    assert TRAP.value(0.0) == 1.0
    assert TRAP.value(11.0) == pytest.approx(2.0)  # middle of ramp up
    assert TRAP.value(15.0) == 3.0  # hold
    assert TRAP.value(18.0) == pytest.approx(2.0)  # middle of ramp down
    assert TRAP.value(19.5) == 1.0  # dwell
    assert TRAP.value(45.0) == 1.0  # after the last cycle
    assert TRAP.phase(25.0)[:2] == (1, "hold")
    assert TRAP.phase(5.0)[1] == "before"


def test_trapezoid_breakpoints_are_exact_corners():
    bps = TRAP.breakpoints()
    assert bps[:4] == (10.0, 12.0, 17.0, 19.0)
    assert bps[-1] == 40.0
    assert len(bps) == 3 * 4 + 1


def test_zero_duration_ramps_are_forbidden():
    with pytest.raises(ValueError, match="must be > 0"):
        TrapezoidalCycle(0.0, 1.0, 0.0, 1.0, 1.0, 1.0, 1)
    with pytest.raises(ValueError, match="must be > 0"):
        StepSequence(0.0, (1.0,), (1.0,), 0.0)


def test_step_sequence_and_piecewise():
    w = StepSequence(initial=0.0, levels=(2.0, 4.0), hold_durations=(10.0, 5.0), t_ramp=1.0)
    assert w.value(0.5) == pytest.approx(1.0)
    assert w.value(5.0) == 2.0
    assert w.value(11.5) == pytest.approx(3.0)
    assert w.value(100.0) == 4.0
    assert w.breakpoints() == (0.0, 1.0, 11.0, 12.0, 17.0)
    p = PiecewiseLinear((0.0, 1.0), (0.0, 10.0))
    assert p.value(0.25) == 2.5
    assert p.value(5.0) == 10.0


def test_sinusoid_has_only_start_and_end_breakpoints():
    s = Sinusoidal(low=0.0, high=2.0, period=4.0, n_cycles=2, t_start=1.0)
    assert s.value(3.0) == pytest.approx(2.0)
    assert s.breakpoints() == (1.0, 9.0)


def test_merge_breakpoints_filters_and_deduplicates():
    merged = merge_breakpoints(
        [TRAP, Constant(1.0), PiecewiseLinear((0.0, 12.0), (0.0, 1.0))], 0.0, 30.0
    )
    assert merged == (10.0, 12.0, 17.0, 19.0, 20.0, 22.0, 27.0, 29.0)
