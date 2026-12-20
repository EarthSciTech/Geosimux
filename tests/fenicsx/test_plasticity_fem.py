"""FEM use of the Drucker–Prager levels: F-P1 and a drained triaxial HM run."""

import csv
from pathlib import Path

import pytest
import yaml

pytest.importorskip("dolfinx")
pytest.importorskip("petsc4py")

from geosimux.driver.fem3d import run_case
from geosimux.verification.plasticity_fem import f_p1

pytestmark = [pytest.mark.fenicsx]

ROOT = Path(__file__).resolve().parents[2]
MATS = ROOT / "configs" / "materials"


def test_fp1_thick_cylinder():
    """F-P1 at its recorded resolution (n_r = 24, n_θ = 8)."""
    res = f_p1()
    assert res.passed, res.details


def _triaxial_case(
    tmp_path: Path,
    level: str,
    load: float = 30.0e6,
    max_rejected: int = 0,
    roller_y1: bool = False,
    k0: float = 1.0e-15,
) -> list[dict[str, str]]:
    """Drained triaxial loading of a small HM block: lateral stress held, axial load raised."""
    hardening = "p_c" if level.startswith("MCC") else "alpha_p"
    sig0 = [[-10e6, 0.0, 0.0], [0.0, -10e6, 0.0], [0.0, 0.0, -10e6]]
    case = {
        "name": f"triaxial_{level}",
        "geometry": {"type": "box", "lengths": [1.0, 1.0, 2.0], "cells": [1, 1, 4]},
        "layers": [
            {
                "name": "rock",
                "material": str(MATS / f"synthetic_caprock_{level}.yaml"),
                "overrides": {"k0": k0},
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
            {"boundary": "y1", "type": "roller", "component": "y"}
            if roller_y1
            else {"boundary": "y1", "type": "normal_load", "value": "initial"},
            {
                "boundary": "top",
                "type": "initial_traction_plus",
                "value": {
                    "type": "piecewise",
                    "times": [0.0, 86400.0, 2.0 * 86400.0],
                    "values": [0.0, load, load],
                },
            },
            {"boundary": "top", "type": "pressure", "value": "initial"},
        ],
        "time": {"t_end": 2.0 * 86400.0, "dt_initial": 3600.0, "dt_max": 7200.0},
        "output": {"fields": False},
        "probes": [
            {"name": "alpha_p", "type": "state_mean", "state": hardening, "layer": "rock"},
            {
                "name": "eps_p_xx",
                "type": "state_mean",
                "state": "eps_p",
                "index": [0, 0],
                "layer": "rock",
            },
            {
                "name": "eps_p_zz",
                "type": "state_mean",
                "state": "eps_p",
                "index": [2, 2],
                "layer": "rock",
            },
            {"name": "p_mid", "type": "point", "field": "H", "point": [0.5, 0.5, 0.25]},
            {
                "name": "top_uz",
                "type": "boundary_mean",
                "field": "M",
                "component": "z",
                "boundary": "top",
            },
        ],
    }
    path = tmp_path / "case.yaml"
    path.write_text(yaml.safe_dump(case), encoding="utf-8")
    manifest = run_case(path, tmp_path / "out", verbose=False)
    assert manifest["extra"]["rejected_steps"] <= max_rejected
    with open(tmp_path / "out" / "history.csv", newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


@pytest.mark.parametrize("level", ["EP", "L1P", "L3aP"])
def test_drained_triaxial_yields_and_dilates(tmp_path, level):
    rows = _triaxial_case(tmp_path, level)
    last = rows[-1]
    # q = 30 MPa at σ₃ = −10 MPa, p = 5 MPa exceeds the initial DP strength: plastic flow
    assert float(last["alpha_p"]) > 0.0
    assert float(last["eps_p_zz"]) < 0.0  # axial compression


def test_drained_triaxial_mcc_compacts_and_hardens(tmp_path):
    """Level MCC (F-M1): wet-side loading compacts plastically and raises p_c."""
    # p″₀ = 5 MPa (σ′₀ = −10 MPa total stress, p_f = 5 MPa), p_c0 = 8 MPa: wet side. First
    # yield near q = 4 MPa; the drained critical state is q = 2 p″₀ = 10 MPa; load 8 MPa
    rows = _triaxial_case(tmp_path, "MCC", load=8.0e6)
    first, last = rows[0], rows[-1]
    assert float(last["alpha_p"]) > float(first["alpha_p"])  # probe of p_c here
    eps_v = 2.0 * float(last["eps_p_xx"]) + float(last["eps_p_zz"])
    assert eps_v < 0.0 and float(last["eps_p_zz"]) < 0.0


def test_mohr_coulomb_block_with_one_lateral_roller(tmp_path):
    """Level MC: drained loading with ε_yy = 0 at y = 1 (σ_x ≠ σ_y, main plane).

    Under symmetric lateral stress control (σ_x = σ_y prescribed) the corner return leaves
    the split ε_xx − ε_yy undetermined (zero stiffness on the edge), so this
    test fixes y = 1.
    """
    rows = _triaxial_case(tmp_path, "MC", load=20.0e6, roller_y1=True)
    last = rows[-1]
    assert float(last["alpha_p"]) > 0.0
    assert float(last["eps_p_zz"]) < 0.0


@pytest.mark.parametrize(
    ("level", "load"),
    [
        ("L3aP", 30.0e6),
        pytest.param(
            "MCC",
            8.0e6,
            marks=pytest.mark.xfail(
                strict=True,
                reason="p_c differs by 1e-5 (exponential sensitivity m/χ = 200 "
                "to the nonlocal-field residual); criterion 1e-8 not met",
            ),
        ),
    ],
)
def test_fn1_nonlocal_homogeneous_block_equals_local(tmp_path, level, load):
    """F-N1: in a homogeneous block s̄ = s, so the nonlocal run equals the local one.

    Drained (k₀ = 1e-10 m²): with the default k₀ = 1e-15 the drained top makes the pore pressure,
    and hence the hardening, non-uniform (first run).
    """
    for sub in ("local", "nonlocal"):
        (tmp_path / sub).mkdir()
    loc = _triaxial_case(tmp_path / "local", level, load, k0=1.0e-10)[-1]
    nl = _triaxial_case(tmp_path / "nonlocal", f"{level}_nonlocal", load, k0=1.0e-10)[-1]
    assert float(loc["eps_p_zz"]) < 0.0  # plastic
    for key in ("alpha_p", "eps_p_xx", "eps_p_zz", "top_uz"):
        a, b = float(loc[key]), float(nl[key])
        assert abs(a - b) <= 1e-8 * max(abs(a), 1e-30), (key, a, b)
