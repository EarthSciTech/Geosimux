"""Phase 1 experiment layer: programs, metrics identities, comparisons, export and plotting.

Short versions of the Phase 1 experiments (3 cycles of 12 h holds) checked against
statements that follow from the model equations, not against the illustrative numbers.
"""

from dataclasses import replace
from itertools import pairwise

import numpy as np
import pytest

from geosimux.experiments import metrics as mt
from geosimux.experiments import phase1 as ph
from geosimux.experiments import programs as pg
from geosimux.postprocessing import export

DAY = 86400.0
P = replace(ph.IllustrativeParameters(), n_cycles=3, t_hold=0.5 * DAY, t_dwell=0.5 * DAY)


@pytest.fixture(scope="module")
def runs():
    return ph.main_experiments(P)


def test_program_intervals_tile_the_history_and_channels_are_complete():
    prog = ph.cyclic_program(P)
    ivs = sorted(prog.intervals, key=lambda iv: iv.t0)
    assert ivs[0].t0 == 0.0 and ivs[-1].t1 == pytest.approx(prog.t_end)
    assert all(a.t1 == pytest.approx(b.t0) for a, b in pairwise(ivs))
    control, channels = prog.driver_inputs()
    assert all(f"{mode}.{c}" in channels for c, mode in control.items())
    zz = channels["stress.zz"]
    assert zz.value(0.0) == pytest.approx(-(P.confining + P.q_low))
    assert zz.value(P.t_ramp + 1.0) == pytest.approx(-(P.confining + P.q_high))
    assert set(prog.axial.breakpoints()) <= set(zz.breakpoints())


def test_strain_controlled_program_starts_from_the_isotropic_state():
    prog = ph.supplementary_programs(P)["S3_relaxation"]
    model = ph.make_models(P)["L1"]
    r = ph.run("S3", "L1", model, prog, P.temperature)
    assert abs(r.history.deviator_signed[0]) < 1e-3 * P.q_high
    assert r.history.deviator_signed[-1] < r.history.deviator_signed.max()  # relaxation


def test_residual_strain_equals_accumulated_creep(runs):
    for key in ("E3", "E4", "E5"):
        for row in runs[key].cycles:
            assert abs(row["residual_minus_creep"]) <= 1e-12


def test_memoryless_l1_repeats_every_hold_exactly(runs):
    rows = runs["E3"].cycles
    late = [r["rate_hold_late_1_s"] for r in rows]
    creep = [r["creep_in_hold"] for r in rows]
    assert np.allclose(late, late[0], rtol=1e-6)
    assert np.allclose(creep, creep[0], rtol=1e-4)
    expected = P.rate_factor * (P.q_high / 1e6) ** P.stress_exponent  # axial = γ̇ in triaxial
    assert late[0] == pytest.approx(expected, rel=1e-6)


def test_hardening_without_recovery_has_no_dwell_effect(runs):
    """S1′: cyclic and continuous L2a agree at equal time at peak (to ramp/low-load creep)."""
    rows = [r for r in ph.equal_peak_time_comparison(runs) if r["model"] == "L2a"]
    assert all(abs(r["ratio_cyclic_to_continuous"] - 1.0) < 0.02 for r in rows)
    cyc = runs["E4"].cycles
    for row in cyc:  # hardening may only grow (a little, during the ramp down) ...
        assert row["R_st_end_hold"] <= row["R_st_end_dwell"] <= 1.02 * row["R_st_end_hold"]
    # ... and never decreases at any time: without static recovery R_st is monotone. (It is
    # not frozen in the dwell: with R0 = σ_t = 0, creep continues at q_low while R_st < q_low.)
    assert np.all(np.diff(runs["E4"].history.hardening) >= 0.0)


def test_static_recovery_follows_d14_and_renews_primary_creep(runs):
    cyc = runs["E5"].cycles
    expected = 1.0 - np.exp(-P.t_dwell / P.tau_r)
    for row in cyc[:-1]:
        # the ramp down (30 min) adds a little recovery on top of the dwell
        assert row["recovered_fraction_in_dwell"] == pytest.approx(expected, abs=0.02)
    for prev, nxt in pairwise(cyc):
        assert nxt["rate_hold_initial_1_s"] > prev["rate_hold_late_1_s"]
    assert runs["E5"].history.axial_creep[-1] > runs["E4"].history.axial_creep[-1]
    assert runs["E5"].history.axial_creep[-1] < runs["E3"].history.axial_creep[-1]


def test_energy_balance_and_dissipation_sign(runs):
    for r in runs.values():
        s = r.summary
        assert s["min_D_int_W_m3"] >= 0.0
        assert s["energy_closure_rel"] < 1e-3


def test_csv_round_trip_is_lossless(tmp_path, runs):
    h = runs["E5"].history
    path = export.write_columns(tmp_path / "h.csv", h.columns())
    back = export.read_columns(path)
    assert np.array_equal(back["axial_creep_shortening[-]"], h.axial_creep)
    assert np.array_equal(back["R_st[Pa]"], h.hardening)
    rows_path = export.write_rows(tmp_path / "c.csv", runs["E5"].cycles)
    assert rows_path.read_text().splitlines()[0].startswith("cycle,")
    j = export.write_json(tmp_path / "s.json", {"x": float("nan"), "y": np.float64(2.0)})
    assert j.read_text().replace(" ", "").replace("\n", "") == '{"x":null,"y":2.0}'


def test_time_at_peak_counts_only_holds():
    prog = ph.cyclic_program(P)
    assert mt.time_at_peak(prog, prog.t_end) == pytest.approx(P.n_cycles * P.t_hold)
    assert mt.time_at_peak(prog, P.t_ramp) == 0.0


def test_figures_render(tmp_path, runs):
    pytest.importorskip("matplotlib")
    from geosimux.experiments import figures

    paths = figures.fig_creep(tmp_path, runs) + figures.fig_per_cycle(tmp_path, runs)
    assert all(p.exists() and p.stat().st_size > 10_000 for p in paths)


def test_stepped_and_unload_reload_programs_have_expected_phases():
    sp = ph.supplementary_programs(P)
    assert [iv.kind for iv in sp["S1_stepped"].intervals].count("stage") == 4
    kinds = [iv.kind for iv in sp["S2_unload_reload"].intervals]
    assert kinds == ["ramp_up", "hold", "ramp_down", "dwell", "ramp_up", "hold"]
    assert isinstance(sp["S4_strain_cycles"], pg.TriaxialProgram)
    assert sp["S4_strain_cycles"].control == "strain"
