"""Gradient-enhanced damage: parameters, configuration, local limit, 1D reference."""

from pathlib import Path

import numpy as np
import pytest
import yaml

from geosimux.config.loader import load_material
from geosimux.constitutive.base import ConstitutiveInputs
from geosimux.constitutive.damage import (
    DamageParameters,
    IsotropicDamage,
    equivalent_strain_sensitivities,
    mazars,
)
from geosimux.constitutive.registry import build_model
from geosimux.constitutive.thermoelastic import ThermoElastic
from geosimux.verification.damage_benchmarks import KAPPA0, gradient_params
from geosimux.verification.gradient_reference import GradientBar, solve_bar
from geosimux.verification.plasticity_benchmarks import ELASTIC

ROOT = Path(__file__).resolve().parents[2]
MATS = ROOT / "configs" / "materials"


def test_gradient_parameters_are_validated():
    with pytest.raises(ValueError, match="kappa_s, not G_f"):
        DamageParameters(f_t=1e6, g_f=100.0, regularisation="gradient", kappa_s=1e-3, length=0.1)
    with pytest.raises(ValueError, match="kappa_s > 0"):
        DamageParameters(f_t=1e6, regularisation="gradient", length=0.1)
    with pytest.raises(ValueError, match="length > 0"):
        DamageParameters(f_t=1e6, regularisation="gradient", kappa_s=1e-3)
    with pytest.raises(ValueError, match="belong to regularisation 'gradient'"):
        DamageParameters(f_t=1e6, g_f=100.0, length=0.1)
    with pytest.raises(ValueError, match="regularisation must be"):
        DamageParameters(f_t=1e6, g_f=100.0, regularisation="phase_field")


def test_gradient_block_builds_the_model(tmp_path):
    mat = yaml.safe_load((MATS / "synthetic_caprock_L1.yaml").read_text(encoding="utf-8"))
    mat["constitutive"]["damage"] = {
        "regularisation": "gradient",
        "length": "10 mm",
        "tensile": {"f_t": "2 MPa", "kappa_s": 4e-3},
    }
    path = tmp_path / "m.yaml"
    path.write_text(yaml.safe_dump(mat), encoding="utf-8")
    m = build_model(load_material(path))
    assert isinstance(m, IsotropicDamage)
    assert m.nonlocal_lengths() == {"eq": pytest.approx(0.01)}
    assert m.params.kappa_s == 4e-3 and m.params.g_f is None
    # crack band: no nonlocal length; a gradient block without length is refused
    assert (
        IsotropicDamage(
            ThermoElastic(ELASTIC), DamageParameters(f_t=1e6, g_f=1e2)
        ).nonlocal_lengths()
        == {}
    )
    mat["constitutive"]["damage"].pop("length")
    path.write_text(yaml.safe_dump(mat), encoding="utf-8")
    with pytest.raises(ValueError, match="gradient damage needs"):
        load_material(path)


def test_mazars_and_sensitivities():
    eps = np.diag([2e-4, -1e-4, 5e-5])[None]
    eq, _g = mazars(eps, 5e9, 3e9)
    assert eq[0] == pytest.approx(np.hypot(2e-4, 5e-5))
    # an elastic stress returns the same ε_eq through the compliance
    model = ThermoElastic(ELASTIC)
    res = model.update(
        ConstitutiveInputs(eps, np.array([293.15]), np.zeros(1), 1.0), model.initial_state(1)
    )
    eq2, deq, _dT, _dp = equivalent_strain_sensitivities(
        res.stress,
        res.tangent,
        res.dstress_dtemperature,
        res.dstress_dpressure,
        ELASTIC.bulk_modulus,
        ELASTIC.shear_modulus,
    )
    assert eq2[0] == pytest.approx(eq[0], rel=1e-12)
    # for an elastic base, dε_eq/dε = Σ ⟨ε_i⟩/ε_eq n_i⊗n_i
    assert deq[0] == pytest.approx(np.diag([2e-4, 0.0, 5e-5]) / eq[0], abs=1e-12)


def test_nonlocal_input_equal_to_local_reproduces_the_local_limit():
    m = IsotropicDamage(ThermoElastic(ELASTIC), gradient_params())
    eps = np.diag([1.5e-3, -2e-4, -2e-4])[None]
    state = m.initial_state(1)
    loc = m.update(ConstitutiveInputs(eps, np.array([293.15]), np.zeros(1), 1.0), state)
    nl = m.update(
        ConstitutiveInputs(
            eps,
            np.array([293.15]),
            np.zeros(1),
            1.0,
            nonlocal_values={"eq": loc.nonlocal_sources["eq"].value},
        ),
        state,
    )
    assert nl.state["D"][0] == loc.state["D"][0] > 0.0
    assert np.allclose(nl.stress, loc.stress, rtol=0.0, atol=0.0)
    # the tensile term sits in dσ′/dē with ē as input, in dσ′/dε in the local limit
    assert np.any(nl.dstress_dnonlocal["eq"] != 0.0)
    assert not np.allclose(nl.tangent, loc.tangent)


def test_no_damage_below_kappa0_for_any_local_strain():
    m = IsotropicDamage(ThermoElastic(ELASTIC), gradient_params())
    eps = np.diag([5e-3, 0.0, 0.0])[None]  # large local strain, small ē
    res = m.update(
        ConstitutiveInputs(
            eps,
            np.array([293.15]),
            np.zeros(1),
            1.0,
            nonlocal_values={"eq": np.array([0.5 * KAPPA0])},
        ),
        m.initial_state(1),
    )
    assert res.state["D"][0] == 0.0


def test_reference_solver_converges_and_is_mesh_objective():
    bar = GradientBar()
    w = [solve_bar(bar, n, 800)["energy_J_per_m2"] for n in (100, 200)]
    assert abs(w[0] - w[1]) / w[1] < 0.02  # regularised: converges with refinement
    with pytest.raises(RuntimeError, match="Newton failed"):
        solve_bar(bar, 100, 100)  # too large a step at the peak


def test_reference_localizing_option_reduces_to_the_standard_model():
    """R = 1 makes g ≡ 1, so the localizing reference equals the standard one."""
    from dataclasses import replace

    from geosimux.verification.gradient_reference import GradientBar, solve_bar

    bar = replace(GradientBar(), bar_length=0.05, z_weak=0.05 / 16, u_end=4.8e-4)
    a = solve_bar(bar, 100, 200)
    b = solve_bar(bar, 100, 200, interaction=(1.0, 2.0))
    assert b["energy_J_per_m2"] == pytest.approx(a["energy_J_per_m2"], rel=1e-12)
    # the localizing variant converges only with fine load steps here
    c = solve_bar(bar, 400, 1600, interaction=(0.05, 2.0))
    assert c["energy_J_per_m2"] < 0.5 * a["energy_J_per_m2"]  # narrower band, less dissipation
