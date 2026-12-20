"""Set-up helpers of the coupled solver that need no FEniCSx: material properties, anisotropy
rotations, case-file waveforms and the geostatic initial state."""

import math
from pathlib import Path

import numpy as np
import pytest

from geosimux.config.loader import load_material
from geosimux.coupling.materials import principal_tensor, properties_from_material, rotation_matrix
from geosimux.driver.fem3d import InitialState, waveform
from geosimux.loading.waveforms import PiecewiseLinear, TrapezoidalCycle

ROOT = Path(__file__).resolve().parents[2]
CAPROCK = ROOT / "configs" / "materials" / "synthetic_caprock_L2a.yaml"


def test_rotation_matrix_is_orthonormal_and_z_rotation_matches():
    r = rotation_matrix((25.0, 40.0, -70.0))
    assert np.allclose(r @ r.T, np.eye(3), atol=1e-15)
    assert math.isclose(np.linalg.det(r), 1.0, rel_tol=1e-14)
    rz = rotation_matrix((30.0, 0.0, 0.0))
    c, s = math.cos(math.radians(30.0)), math.sin(math.radians(30.0))
    assert np.allclose(rz, [[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], atol=1e-15)


def test_principal_tensor_keeps_eigenvalues():
    t = principal_tensor((1.0, 0.3, 0.05), (15.0, 20.0, 35.0))
    assert np.allclose(t, t.T, atol=1e-15)
    assert np.allclose(np.sort(np.linalg.eigvalsh(t)), [0.05, 0.3, 1.0], atol=1e-14)


def test_rock_properties_from_material():
    props = properties_from_material(load_material(CAPROCK))
    assert math.isclose(props.alpha, 1.0 - 5e9 / 25e9, rel_tol=1e-12)
    expected_storage = 0.15 / 2.2e9 + (props.alpha - 0.15) / 25e9
    assert math.isclose(props.storage, expected_storage, rel_tol=1e-12)
    assert math.isclose(props.biot_modulus * props.storage, 1.0, rel_tol=1e-14)
    assert math.isclose(props.beta_d, 0.15 * 3e-4 + (props.alpha - 0.15) * 4.5e-5, rel_tol=1e-12)
    aniso = properties_from_material(load_material(CAPROCK), k_ratios=(1.0, 1.0, 0.1))
    assert np.allclose(np.diag(aniso.permeability_tensor()), [1e-19, 1e-19, 1e-20], rtol=1e-12)


def test_case_waveforms():
    assert waveform(3) == 3.0
    assert waveform("10.0e6") == 1e7  # PyYAML 1.1 reads this as a string
    w = waveform({"type": "piecewise", "times": [0, 10], "values": [0, 5]})
    assert isinstance(w, PiecewiseLinear) and w.value(4.0) == 2.0
    tr = waveform(
        {
            "type": "trapezoid",
            "low": 1,
            "high": 2,
            "t_ramp_up": 1,
            "t_hold": 2,
            "t_ramp_down": 1,
            "t_dwell": 2,
            "n_cycles": 2,
        }
    )
    assert isinstance(tr, TrapezoidalCycle) and tr.value(2.0) == 2.0
    with pytest.raises(ValueError):
        waveform({"type": "unknown"})


def test_geostatic_initial_state():
    # two layers: 0–20 m (ρ 2400) below 20–60 m (ρ 2500); 22 MPa overburden on top at z = 60
    layers = [(0.0, 20.0, 2400.0), (20.0, 60.0, 2500.0)]
    spec = {
        "stress": {
            "type": "geostatic",
            "z_surface": 60.0,
            "overburden_load": 22e6,
            "K0_x": 0.8,
            "K0_y": 0.6,
            "azimuth_deg": 30.0,
        },
        "pressure": {"type": "hydrostatic", "p_surface": 10e6},
        "temperature": {"type": "gradient", "T_surface": 323.15, "gradient": 0.03},
    }
    init = InitialState(spec, layers)
    x = np.array([[0.0, 0.0, 10.0], [5.0, 5.0, 60.0]])
    sig = init.stress_numpy(x)
    sv = -22e6 - 2500.0 * 9.81 * 40.0 - 2400.0 * 9.81 * 10.0
    assert math.isclose(sig[0, 2, 2], sv, rel_tol=1e-13)
    assert math.isclose(sig[1, 2, 2], -22e6, rel_tol=1e-13)
    # rotation about z keeps the horizontal invariants and the principal values
    h = sig[0, :2, :2]
    assert math.isclose(np.trace(h), (0.8 + 0.6) * sv, rel_tol=1e-13)
    assert np.allclose(np.sort(np.linalg.eigvalsh(h)), np.sort([0.8 * sv, 0.6 * sv]), rtol=1e-13)
    assert np.allclose(sig[0], sig[0].T)
    xyz = x.T
    assert np.allclose(init.pressure(xyz), [10e6 + 1000.0 * 9.81 * 50.0, 10e6])
    assert np.allclose(init.temperature(xyz), [323.15 + 1.5, 323.15])
