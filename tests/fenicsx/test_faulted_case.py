"""Example 5 (faulted caprock) set-up: the in-situ initial state is an exact equilibrium.

A first run of the example had an initial temperature (default 293.15 K) different from the
isothermal problem temperature (323.15 K): the initial step applied a 30 K thermal load and
closed the fault by 0.5 mm. The driver now refuses that mismatch.
"""

import copy
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("dolfinx")
pytest.importorskip("petsc4py")

from geosimux.config.loader import read_yaml
from geosimux.driver.fem3d import build_problem
from geosimux.io.thm_output import fault_summary

pytestmark = [pytest.mark.fenicsx]

CASES = Path(__file__).resolve().parents[2] / "configs" / "fem3d"


def _config() -> dict:
    return read_yaml(CASES / "faulted_caprock_L2a.yaml")


def test_isothermal_case_refuses_a_different_initial_temperature():
    cfg = copy.deepcopy(_config())
    cfg["initial"]["temperature"] = {"type": "uniform", "value": 293.15}
    with pytest.raises(ValueError, match="inactive_temperature"):
        build_problem(cfg, CASES)


def test_faulted_section_initial_state_is_in_equilibrium():
    prob, _, _ = build_problem(_config(), CASES)
    out = prob.try_step(0.0, 0.0)
    assert out.converged
    prob.commit(0.0)
    assert float(np.max(np.abs(prob.collapsed("M").x.array))) < 1e-9
    assert float(np.max(np.abs(prob.collapsed("J1").x.array))) < 1e-9
    s = fault_summary(prob, 0)
    assert s["fraction_stick"] == 1.0
    # in-situ effective normal stress on the fault, compression positive (≈ 10.3 MPa at the top)
    assert 9e6 < s["min_sigma_n_eff_Pa"] < 12e6


def test_close_releases_the_solver_and_forbids_further_steps():
    """(ix): problems are released collectively and explicitly, not by the GC."""
    prob, _, _ = build_problem(_config(), CASES)
    assert prob.try_step(0.0, 0.0).converged
    prob.commit(0.0)
    prob.close()
    prob.close()  # idempotent
    with pytest.raises(RuntimeError, match="closed"):
        prob.try_step(0.0, 1.0)


def test_dilation_tendency_of_the_geostatic_state(tmp_path):
    """F-19: K₀ = 0.6 geostatic stress on a 60° fault gives T_d = sin² 60° = 0.75."""
    from geosimux.io.thm_output import THMOutput

    prob, _, _ = build_problem(_config(), CASES)
    out = THMOutput(prob, tmp_path, fields=False)
    assert prob.try_step(0.0, 0.0).converged
    prob.commit(0.0)
    ind = out.fault_indicators(0)
    assert ind["max_dilation_tendency"] == pytest.approx(0.75, abs=1e-9)
    if "conductive_run_m" in ind:  # nothing has opened yet
        assert ind["conductive_run_m"] == 0.0 and ind["conductive_spans_fault"] == 0.0
    prob.close()
