import copy

import pytest
import yaml

from geosimux.config.loader import load_case, load_material
from geosimux.config.schema import MaterialConfig
from geosimux.core.errors import ConfigurationError


@pytest.fixture
def material_dict(configs_dir):
    return yaml.safe_load((configs_dir / "materials" / "synthetic_verification.yaml").read_text())


def _validate(data, strict=False):
    return MaterialConfig.model_validate(data, context={"strict_units": strict})


def test_synthetic_material_loads_and_converts_units(configs_dir):
    m = load_material(configs_dir / "materials" / "synthetic_verification.yaml")
    assert m.elastic.bulk_modulus == 10e9
    assert m.biot_alpha == pytest.approx(0.75)
    assert pytest.approx(293.15) == m.thermal.T0
    assert m.constitutive.creep.Q == 5e4
    assert m.poro.permeability.k0 == 1e-19


def test_all_example_cases_validate(configs_dir):
    cases = sorted((configs_dir / "cases").glob("*.yaml"))
    assert cases, "no example cases found"
    for path in cases:
        loaded = load_case(path)
        assert loaded.materials


def test_elastic_benchmark_cases_use_a_creep_free_material(configs_dir):
    # B-05, B-08 and B-09 have elastic/poroelastic closed forms; creep would contaminate them.
    for name in (
        "fem_lame_quarter_annulus",
        "fem_terzaghi_column",
        "fem_mandel",
        "fem_cryer_sphere",
        "fem_lame_sphere",
    ):
        loaded = load_case(configs_dir / "cases" / f"{name}.yaml")
        assert {m.constitutive.level for m in loaded.materials.values()} == {"L0"}, name


def test_elastic_twin_matches_creep_material_except_constitutive(configs_dir):
    l0 = load_material(configs_dir / "materials" / "synthetic_poroelastic.yaml")
    l1 = load_material(configs_dir / "materials" / "synthetic_verification.yaml")
    for block in ("elastic", "density", "poro", "fluid", "thermal"):
        assert getattr(l0, block) == getattr(l1, block), block


def test_template_is_rejected_until_filled(configs_dir):
    with pytest.raises(ConfigurationError, match="validation error"):
        load_material(configs_dir / "materials" / "TEMPLATE_material.yaml")


def test_unknown_key_is_rejected(material_dict):
    material_dict["elastic"]["Kd"] = "1 GPa"  # misspelling
    with pytest.raises(Exception, match="Extra inputs are not permitted"):
        _validate(material_dict)


def test_wrong_unit_dimension_is_rejected(material_dict):
    material_dict["elastic"]["K_d"] = "10 GPa s"
    with pytest.raises(Exception, match="dimension"):
        _validate(material_dict)


def test_strict_mode_rejects_bare_numbers(material_dict):
    material_dict["elastic"]["K_d"] = 1e10
    _validate(copy.deepcopy(material_dict))  # permissive mode: bare SI number accepted
    with pytest.raises(Exception, match="strict unit mode"):
        _validate(material_dict, strict=True)


def test_inconsistent_biot_coefficient_is_rejected(material_dict):
    material_dict["poro"]["alpha"] = 0.5  # 1 - K_d/K_s = 0.75
    with pytest.raises(Exception, match="inconsistent"):
        _validate(material_dict)


def test_level_requirements(material_dict):
    material_dict["constitutive"]["level"] = "L2a"
    with pytest.raises(Exception, match="requires isotropic form"):
        _validate(material_dict)
    material_dict["constitutive"]["isotropic"] = {
        "form": "additive_voce",
        "R0": "1 MPa",
        "R_sat": "0.5 MPa",
        "h_R": "100 MPa",
    }
    with pytest.raises(Exception, match="R0 < R_sat"):
        _validate(material_dict)


def test_activation_energy_requires_thermal_block(material_dict):
    del material_dict["thermal"]
    with pytest.raises(Exception, match="thermal block"):
        _validate(material_dict)


def test_compaction_form_requires_sigma_c(material_dict):
    material_dict["constitutive"]["volumetric"] = {"form": "compaction", "beta_c0": 0.05}
    with pytest.raises(Exception, match="sigma_c"):
        _validate(material_dict)


def test_material_point_case_control_must_match_channels(configs_dir, tmp_path):
    raw = yaml.safe_load((configs_dir / "cases" / "mp_norton_creep.yaml").read_text())
    raw["material"] = str(configs_dir / "materials" / "synthetic_verification.yaml")
    raw["control"]["xx"] = "strain"
    path = tmp_path / "bad.yaml"
    path.write_text(yaml.safe_dump(raw))
    with pytest.raises(ConfigurationError, match="strain-controlled"):
        load_case(path)


def test_fem_case_rejects_bc_on_inactive_process(configs_dir, tmp_path):
    raw = yaml.safe_load((configs_dir / "cases" / "fem_terzaghi_column.yaml").read_text())
    raw["regions"][0]["material"] = str(configs_dir / "materials" / "synthetic_verification.yaml")
    raw["processes"] = ["M"]
    path = tmp_path / "bad.yaml"
    path.write_text(yaml.safe_dump(raw))
    with pytest.raises(ConfigurationError, match="needs process H"):
        load_case(path)


def test_fluid_wall_consistency(configs_dir, tmp_path):
    raw = yaml.safe_load((configs_dir / "cases" / "fem_lame_quarter_annulus.yaml").read_text())
    raw["regions"][0]["material"] = str(configs_dir / "materials" / "synthetic_verification.yaml")
    raw["boundary_conditions"][2] = {
        "type": "fluid_pressure_wall",
        "boundary": "inner",
        "wall": "leaky",
        "p_w": {"type": "constant", "value": "5 MPa"},
    }
    path = tmp_path / "bad.yaml"
    path.write_text(yaml.safe_dump(raw))
    with pytest.raises(ConfigurationError, match="leakage_coefficient"):
        load_case(path)


def test_mandel_case_uses_a_rigid_plate_with_a_pressure_waveform(configs_dir, tmp_path):
    loaded = load_case(configs_dir / "cases" / "fem_mandel.yaml")
    plates = [bc for bc in loaded.case.boundary_conditions if bc.type == "rigid_plate"]
    assert len(plates) == 1 and plates[0].component == "y"
    assert plates[0].friction == "frictionless"
    raw = yaml.safe_load((configs_dir / "cases" / "fem_mandel.yaml").read_text())
    raw["regions"][0]["material"] = str(configs_dir / "materials" / "synthetic_poroelastic.yaml")
    for bc in raw["boundary_conditions"]:
        if bc["type"] == "rigid_plate":
            bc["waveform"] = {"type": "constant", "value": "1 mm"}  # a length, not a pressure
    path = tmp_path / "bad.yaml"
    path.write_text(yaml.safe_dump(raw))
    with pytest.raises(ConfigurationError):
        load_case(path)


# ----------------------------------------------------------------------------- 3D
def test_3d_cases_validate_with_their_boundaries(configs_dir):
    cryer = load_case(configs_dir / "cases" / "fem_cryer_sphere.yaml").case
    assert cryer.geometry.dim == 3
    assert cryer.geometry.boundary_names() == {"outer", "symmetry_x", "symmetry_y", "symmetry_z"}
    lame = load_case(configs_dir / "cases" / "fem_lame_sphere.yaml").case
    assert "inner" in lame.geometry.boundary_names()


def _cryer_raw(configs_dir):
    return yaml.safe_load((configs_dir / "cases" / "fem_cryer_sphere.yaml").read_text())


@pytest.mark.parametrize(
    "mutate, message",
    [
        (lambda r: r["discretisation"].update(hypothesis="plane_strain"), "does not match"),
        (lambda r: r["geometry"].update(mesher="gmsh"), "require mesher"),
        (lambda r: r["boundary_conditions"][0].update(boundary="inner"), "not produced"),
        (lambda r: r["geometry"].update(r_inner="2 m"), "smaller than radius"),
    ],
)
def test_3d_case_rejections(configs_dir, tmp_path, mutate, message):
    raw = _cryer_raw(configs_dir)
    mutate(raw)
    path = tmp_path / "case.yaml"
    path.write_text(yaml.safe_dump(raw))
    with pytest.raises(ConfigurationError, match=message):
        load_case(path)


def test_2d_case_rejects_z_component(configs_dir, tmp_path):
    raw = yaml.safe_load((configs_dir / "cases" / "fem_lame_quarter_annulus.yaml").read_text())
    raw["boundary_conditions"][0]["component"] = "z"
    path = tmp_path / "case.yaml"
    path.write_text(yaml.safe_dump(raw))
    with pytest.raises(ConfigurationError, match="component z needs a 3D geometry"):
        load_case(path)
