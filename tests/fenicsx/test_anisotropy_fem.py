"""FEM use of level L1A: a drained creep block with TI stiffness and a Hill measure."""

import csv
from pathlib import Path

import pytest
import yaml

pytest.importorskip("dolfinx")
pytest.importorskip("petsc4py")

from geosimux.driver.fem3d import run_case

pytestmark = [pytest.mark.fenicsx]

MATS = Path(__file__).resolve().parents[2] / "configs" / "materials"


def _probe(name: str, i: int) -> dict[str, object]:
    return {"name": name, "type": "state_mean", "state": "eps_cr", "index": [i, i], "layer": "rock"}


def test_l1a_drained_creep_block(tmp_path):
    """F-A1: completes; γ > 0; ε^cr_zz < 0; ε^cr_xx = ε^cr_yy; tr ε^cr = 0."""
    sig0 = [[-10e6, 0.0, 0.0], [0.0, -10e6, 0.0], [0.0, 0.0, -10e6]]
    case = {
        "name": "creep_L1A",
        "geometry": {"type": "box", "lengths": [1.0, 1.0, 2.0], "cells": [1, 1, 4]},
        "layers": [
            {
                "name": "rock",
                "material": str(MATS / "synthetic_caprock_L1A.yaml"),
                "overrides": {"k0": 1.0e-15},
            }
        ],
        "settings": {"fields": ["M", "H"], "max_newton": 25},
        "initial": {
            "stress": {"type": "uniform", "tensor": sig0},
            "pressure": {"type": "uniform", "value": 5.0e6},
        },
        "boundaries": {
            "x0": {"plane": [0, 0.0]},
            "y0": {"plane": [1, 0.0]},
            "z0": {"plane": [2, 0.0]},
            "x1": {"plane": [0, 1.0]},
            "y1": {"plane": [1, 1.0]},
            "top": {"plane": [2, 2.0]},
        },
        "conditions": [
            {"boundary": "x0", "type": "roller", "component": "x"},
            {"boundary": "y0", "type": "roller", "component": "y"},
            {"boundary": "z0", "type": "roller", "component": "z"},
            {"boundary": "x1", "type": "normal_load", "value": "initial"},
            {"boundary": "y1", "type": "normal_load", "value": "initial"},
            {
                "boundary": "top",
                "type": "initial_traction_plus",
                "value": {
                    "type": "piecewise",
                    "times": [0.0, 86400.0, 10.0 * 86400.0],
                    "values": [0.0, 10.0e6, 10.0e6],
                },
            },
            {"boundary": "top", "type": "pressure", "value": "initial"},
        ],
        "time": {"t_end": 10.0 * 86400.0, "dt_initial": 3600.0, "dt_max": 86400.0},
        "output": {"fields": False},
        "probes": [
            {"name": "gamma", "type": "state_mean", "state": "gamma", "layer": "rock"},
            _probe("e_xx", 0),
            _probe("e_yy", 1),
            _probe("e_zz", 2),
        ],
    }
    path = tmp_path / "case.yaml"
    path.write_text(yaml.safe_dump(case), encoding="utf-8")
    manifest = run_case(path, tmp_path / "out", verbose=False)
    assert manifest["extra"]["rejected_steps"] == 0
    with open(tmp_path / "out" / "history.csv", newline="", encoding="utf-8") as fh:
        last = list(csv.DictReader(fh))[-1]
    exx, eyy, ezz = (float(last[k]) for k in ("e_xx", "e_yy", "e_zz"))
    assert float(last["gamma"]) > 0.0
    assert ezz < 0.0
    assert abs(exx - eyy) <= 1e-6 * abs(ezz)
    assert abs(exx + eyy + ezz) <= 1e-8 * abs(ezz)
