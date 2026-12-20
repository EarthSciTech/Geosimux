"""Application B case set-up."""

from __future__ import annotations

import pytest

from geosimux.applications import co2_caprock_b as BB
from geosimux.materials import co2_caprock_b as B


def test_fault_reproduces_cs_d_transmissivities() -> None:
    r, a0 = BB.fault_hydraulic_ratio(), BB.fault_mechanical_aperture()
    t_before = 0.5 * sum(B.MAIN_FAULT.transmissivity_before)
    to_t = (B.RHO_W * B.G / B.MU_W) / 12.0
    assert (r * a0) ** 3 * to_t == pytest.approx(t_before, rel=1e-12)
    a_open = a0 + BB.SIGMA_N_OPEN / B.MAIN_FAULT.normal_stiffness
    assert (r * a_open) ** 3 * to_t == pytest.approx(B.MAIN_FAULT.transmissivity_after, rel=1e-12)


def test_cyclic_schedule_injects_the_continuous_mass() -> None:
    day = 86400.0
    dt = 0.25 * day  # step ends on a quarter-day grid that hits every switch
    t = dt
    mass = 0.0
    while t <= BB.T_INJ * (1 + 1e-12):
        mass += BB.cyclic_factor(t) * dt
        t += dt
    assert mass == pytest.approx(BB.T_INJ, rel=1e-12)
    assert BB.cyclic_factor(0.5 * BB.PERIOD) == 2.0  # end of an on period: on
    assert BB.cyclic_factor(BB.PERIOD) == 0.0  # end of an off period: off


def test_variants() -> None:
    assert len(BB.SET_I) == 16 and len(BB.SET_II) == 10 and len(BB.SET_III) == 8
    assert all(BB.VARIANTS[k]["refine"] in (2, 4) for k in BB.SET_I + BB.SET_II)
    assert all(BB.VARIANTS[k]["refine"] == 1 for k in BB.SET_III)
    assert sum(BB.VARIANTS[k].get("dim", 2) == 3 for k in BB.SET_III) == 4
    assert not BB.VARIANTS["B-int-cyc-L1"]["mech"] and BB.VARIANTS["B-int-cyc-L1"]["intact"]
