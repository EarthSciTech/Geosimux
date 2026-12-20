import numpy as np
import pytest
import yaml

from geosimux.config.loader import load_material
from geosimux.config.schema import MaterialConfig
from geosimux.constitutive.hardening import (
    AdditiveHardening,
    MultiplicativeHardening,
    MultiplicativeKinematicHardening,
)
from geosimux.constitutive.norton import NortonPerzyna
from geosimux.constitutive.registry import build_model
from geosimux.core.tensors import COMPONENTS
from geosimux.driver.material_point import MaterialPointDriver
from geosimux.loading.waveforms import Constant, PiecewiseLinear
from geosimux.solvers.time_control import TimeStepPolicy


def test_registry_builds_l1_from_config(configs_dir):
    model = build_model(load_material(configs_dir / "materials" / "synthetic_verification.yaml"))
    assert isinstance(model, NortonPerzyna)
    assert model.poro.alpha == pytest.approx(0.75)


def test_registry_builds_kinematic_level(configs_dir):
    raw = yaml.safe_load((configs_dir / "materials" / "synthetic_verification.yaml").read_text())
    raw["constitutive"]["level"] = "L3b"
    raw["constitutive"]["isotropic"] = {"form": "multiplicative_power", "c": 9, "r0": 1e-5}
    raw["constitutive"]["kinematic"] = {"C_X": "1 GPa", "gamma_X": 100}
    model = build_model(MaterialConfig.model_validate(raw))
    assert isinstance(model, MultiplicativeKinematicHardening) and model.implemented
    assert model.kin.c_x == 1e9 and model.kin.gamma_x == 100.0 and model.kin.tau_x is None


@pytest.mark.parametrize(
    ("level", "isotropic", "cls"),
    [
        (
            "L2a",
            {
                "form": "additive_voce",
                "R0": "1 MPa",
                "R_sat": "8 MPa",
                "h_R": "4 GPa",
                "tau_R": "2 day",
                "Q_R": "40 kJ/mol",
            },
            AdditiveHardening,
        ),
        ("L2b", {"form": "multiplicative_power", "c": 9, "r0": 1e-5}, MultiplicativeHardening),
    ],
)
def test_registry_builds_hardening_levels(configs_dir, level, isotropic, cls):
    raw = yaml.safe_load((configs_dir / "materials" / "synthetic_verification.yaml").read_text())
    raw["constitutive"]["level"] = level
    raw["constitutive"]["isotropic"] = isotropic
    model = build_model(MaterialConfig.model_validate(raw))
    assert isinstance(model, cls) and model.implemented
    if level == "L2a":
        assert model.params.r0 == 1e6 and model.params.tau_r == 2 * 86400.0
        assert model.params.activation_energy == 4e4


def _triaxial_driver(model, deviator=30e6, confining=10e6):
    control = {c: ("stress" if c in ("xx", "yy", "zz") else "strain") for c in COMPONENTS}
    channels = {
        "stress.xx": Constant(-confining),
        "stress.yy": Constant(-confining),
        "stress.zz": PiecewiseLinear((0.0, 120.0), (-confining, -confining - deviator)),
        "strain.yz": Constant(0.0),
        "strain.xz": Constant(0.0),
        "strain.xy": Constant(0.0),
    }
    return MaterialPointDriver(model, control, channels)


def test_mixed_control_meets_stress_targets_and_creeps_at_exact_rate(elastic):
    from geosimux.constitutive.parameters import CreepParameters

    model = NortonPerzyna(elastic, CreepParameters(1e-14, 3.0))
    driver = _triaxial_driver(model)
    res = driver.run(TimeStepPolicy(dt_initial=1.0, dt_min=1e-3, dt_max=3600.0), 86400.0)
    assert res.component("stress", "zz")[-1] == pytest.approx(-40e6, rel=1e-12)
    assert res.component("stress", "xx")[-1] == pytest.approx(-10e6, rel=1e-12)
    gamma = res.array("gamma")
    t = res.array("time")
    hold = t >= 120.0
    rate = np.diff(gamma[hold]) / np.diff(t[hold])
    assert np.allclose(rate, 1e-14 * 30.0**3, rtol=1e-9)  # q = 30 MPa exactly during the hold
    # axial creep shortening, lateral extension, isochoric
    eps_cr = res.array("eps_cr")[-1]
    assert eps_cr[2, 2] < 0 < eps_cr[0, 0]
    assert np.trace(eps_cr) == pytest.approx(0.0, abs=1e-18)


def test_history_csv_has_units_in_header(elastic, tmp_path):
    from geosimux.constitutive.parameters import CreepParameters

    model = NortonPerzyna(elastic, CreepParameters(1e-14, 3.0))
    driver = _triaxial_driver(model)
    res = driver.run(TimeStepPolicy(dt_initial=1.0, dt_min=1e-3, dt_max=3600.0), 3600.0)
    res.to_csv(tmp_path / "h.csv", {v.name: v.units for v in model.state_spec.variables})
    header = (tmp_path / "h.csv").read_text().splitlines()[0].split(",")
    assert header[:3] == ["t[s]", "T[K]", "p[Pa]"]
    assert "stress_zz[Pa]" in header and "gamma[-]" in header and "eps_cr_xx[-]" in header


def test_driver_rejects_incomplete_channels(elastic, creep):
    model = NortonPerzyna(elastic, creep)
    control = {c: "stress" for c in COMPONENTS}
    with pytest.raises(ValueError, match="missing channel"):
        MaterialPointDriver(model, control, {"stress.xx": Constant(0.0)})
