"""Isotropic damage: parameters, configuration, element-wise drivers, B-D1 … B-D8."""

from pathlib import Path

import numpy as np
import pytest
import yaml

from geosimux.config.loader import load_material
from geosimux.constitutive.base import ConstitutiveInputs
from geosimux.constitutive.damage import DamageParameters, IsotropicDamage
from geosimux.constitutive.registry import build_model
from geosimux.constitutive.thermoelastic import ThermoElastic
from geosimux.verification.benchmarks import REGISTRY
from geosimux.verification.damage_benchmarks import DAMAGE_REGISTRY
from geosimux.verification.plasticity_benchmarks import ELASTIC

ROOT = Path(__file__).resolve().parents[2]
MATS = ROOT / "configs" / "materials"


def test_parameters_are_validated():
    with pytest.raises(ValueError, match="at least one driver"):
        DamageParameters()
    with pytest.raises(ValueError, match="both f_t and G_f"):
        DamageParameters(f_t=1e6)
    with pytest.raises(ValueError, match="D_max"):
        DamageParameters(f_t=1e6, g_f=100.0, d_max=1.0)
    with pytest.raises(ValueError, match="eta_d"):
        DamageParameters(zeta0=0.0, eta_d=-1.0)


def test_damage_block_wraps_any_level(tmp_path):
    mat = yaml.safe_load((MATS / "synthetic_caprock_EP.yaml").read_text(encoding="utf-8"))
    mat["constitutive"]["damage"] = {
        "dilatant": {"zeta0": 1e-4, "zeta_D": 2e-3},
        "tensile": {"f_t": "2 MPa", "G_f": "200 N/m"},
        "b_k": 6.9,
        "eta_D": "10 s",
    }
    path = tmp_path / "m.yaml"
    path.write_text(yaml.safe_dump(mat), encoding="utf-8")
    m = build_model(load_material(path))
    assert isinstance(m, IsotropicDamage)
    assert m.base_level == "EP"
    assert m.params.f_t == 2e6 and m.params.g_f == 200.0 and m.params.eta_d == 10.0
    assert {"kappa_t", "zeta_d", "D", "h_c", "eps_p"} <= set(m.state_spec.names)


def test_element_wise_drivers_give_one_damage_per_cell():
    """Points of one cell share D (element-wise damage)."""
    m = IsotropicDamage(ThermoElastic(ELASTIC), DamageParameters(f_t=2e6, g_f=200.0, h_ref=0.1))
    n_cells, npc = 2, 4
    eps = np.zeros((n_cells * npc, 3, 3))
    eps[:npc, 2, 2] = np.linspace(4e-4, 8e-4, npc)  # cell 1: non-uniform tension
    eps[npc:, 2, 2] = 1e-4  # cell 2: elastic
    state = {k: np.zeros(n_cells * npc) for k in ("kappa_t", "zeta_d", "D", "h_c", "kappa_v")}
    inp = ConstitutiveInputs(eps, np.full(8, 293.15), np.zeros(8), 1.0, points_per_cell=npc)
    res = m.update(inp, state)
    d = res.state["D"]
    assert np.ptp(d[:npc]) == 0.0 and d[0] > 0.0
    assert np.all(d[npc:] == 0.0)


def test_permeability_factor():
    m = IsotropicDamage(
        ThermoElastic(ELASTIC), DamageParameters(f_t=2e6, g_f=200.0, h_ref=0.1, b_k=2.0)
    )
    eps = np.zeros((1, 3, 3))
    eps[0, 2, 2] = 2e-3
    state = {k: np.zeros(1) for k in ("kappa_t", "zeta_d", "D", "h_c", "kappa_v")}
    res = m.update(ConstitutiveInputs(eps, np.array([293.15]), np.zeros(1), 1.0), state)
    assert res.permeability_factor is not None
    assert res.permeability_factor[0] == pytest.approx(np.exp(2.0 * res.state["D"][0]))


def test_viscous_regularisation_lags_and_converges_to_static():
    p_static = DamageParameters(f_t=2e6, g_f=200.0, h_ref=0.1)
    p_visc = DamageParameters(f_t=2e6, g_f=200.0, h_ref=0.1, eta_d=10.0)
    eps = np.zeros((1, 3, 3))
    eps[0, 2, 2] = 2e-3
    state = {k: np.zeros(1) for k in ("kappa_t", "zeta_d", "D", "h_c", "kappa_v")}
    d = {}
    for name, p, dt in (("static", p_static, 1.0), ("short", p_visc, 1.0), ("long", p_visc, 1e6)):
        m = IsotropicDamage(ThermoElastic(ELASTIC), p)
        d[name] = m.update(ConstitutiveInputs(eps, np.array([293.15]), np.zeros(1), dt), state)
    ds, dsh, dl = (d[k].state["D"][0] for k in ("static", "short", "long"))
    assert 0.0 < dsh < ds
    assert dl == pytest.approx(ds, rel=1e-4)


@pytest.mark.parametrize("bid", sorted(DAMAGE_REGISTRY))
def test_damage_benchmarks_pass(bid):
    assert bid in REGISTRY
    res = DAMAGE_REGISTRY[bid]()
    assert res.passed, (bid, res.value, res.details)
