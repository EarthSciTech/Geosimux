"""the Duvernay PR characterisation, flash and separator train."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from geosimux.fluids.gas_mixture import GasMixtureError, PengRobinsonMixture
from geosimux.fluids.oil_eos import PSI, STANDARD, OilEOS, load_duvernay

T_RES = (230.0 - 32.0) / 1.8 + 273.15
SEPARATOR = (320.0 * PSI, (66.2 - 32.0) / 1.8 + 273.15)


@pytest.fixture(scope="module")
def eos() -> tuple[OilEOS, np.ndarray]:
    data, z = load_duvernay()
    return OilEOS(data), z


def test_guard_kept_by_default() -> None:
    data, _ = load_duvernay()
    with pytest.raises(GasMixtureError):
        PengRobinsonMixture(data)


def test_bubble_point_reproduces_publication(eos: tuple[OilEOS, np.ndarray]) -> None:
    """Hamdi et al. (2018): p_b ≈ 3724 psia at 230 °F (the stated value has four digits)."""
    e, z = eos
    pb = e.bubble_point(T_RES, z, rtol=1e-7)
    assert pb is not None
    assert abs(pb / PSI - 3724.0) <= 1.0


def test_rachford_rice_root() -> None:
    z = np.array([0.5, 0.3, 0.2])
    k = np.array([3.0, 0.8, 0.1])
    b = OilEOS.rachford_rice(z, k)
    assert abs(np.sum(z * (k - 1.0) / (1.0 + b * (k - 1.0)))) < 1e-13
    assert 0.0 < b < 1.0


def test_flash_equilibrium_and_balance(eos: tuple[OilEOS, np.ndarray]) -> None:
    e, z = eos
    p = 2000.0 * PSI
    r = e.flash(p, T_RES, z)
    assert r.two_phase
    np.testing.assert_allclose((1.0 - r.beta) * r.x + r.beta * r.y, z, atol=1e-12)
    f_l = np.log(r.x) + e.ln_phi(p, T_RES, r.x, "liquid")
    f_v = np.log(r.y) + e.ln_phi(p, T_RES, r.y, "gas")
    np.testing.assert_allclose(f_l, f_v, atol=1e-9)


def test_separator_closes_mass_balance(eos: tuple[OilEOS, np.ndarray]) -> None:
    e, z = eos
    s = e.separate(z, [SEPARATOR, STANDARD])
    np.testing.assert_allclose(s["n_oil"] * s["x_oil"] + s["n_gas"] * s["y_gas"], z, atol=1e-12)
    assert 0.0 < s["n_oil"] < 1.0


def test_recombination_returns_bubble_point(eos: tuple[OilEOS, np.ndarray]) -> None:
    """Stock-tank oil + its associated gas in the separator ratio is the reservoir fluid again."""
    e, z = eos
    s = e.separate(z, [SEPARATOR, STANDARD])
    zr = s["n_oil"] * s["x_oil"] + s["n_gas"] * s["y_gas"]
    pb0 = e.bubble_point(T_RES, z, rtol=1e-7)
    pb1 = e.bubble_point(T_RES, zr / zr.sum(), rtol=1e-7)
    assert pb0 is not None and pb1 is not None
    assert abs(pb1 / pb0 - 1.0) < 1e-6


def test_solubility_loader_interpolates_and_masks(tmp_path: Any) -> None:
    """load_oil_solubility: smooth H reproduced between nodes; invalid nodes raise."""
    import json

    from geosimux.fluids.oil_eos import load_oil_solubility
    from geosimux.fluids.properties import PropertyRangeError

    p = np.geomspace(1e6, 60e6, 41)
    t = np.arange(300.0, 420.1, 10.0)
    h = 2e-8 * p[:, None] * np.exp(-(t[None, :] - 300.0) / 400.0)
    valid = p[:, None] <= 40e6 + 0.0 * t[None, :]
    d = {
        "p": p.tolist(),
        "T": t.tolist(),
        "gases": {"R": {"H": np.where(valid, h, -1.0).tolist(), "valid": valid.tolist()}},
    }
    f = tmp_path / "s.json"
    f.write_text(json.dumps(d), encoding="utf-8")
    hr = load_oil_solubility(f)["R"]
    pq, tq = np.array([7.3e6, 21.1e6]), np.array([333.0, 377.0])
    exact = 2e-8 * pq * np.exp(-(tq - 300.0) / 400.0)
    v = hr.evaluate(pq, tq)
    assert np.max(np.abs(v.value / exact - 1.0)) < 1e-4
    with pytest.raises(PropertyRangeError):
        hr.evaluate(np.array([50e6]), np.array([350.0]))


def test_solubility_extension_above_branch(tmp_path: Any) -> None:
    """extend=True: linear continuation above the branch end, C¹-consistent derivative there."""
    import json

    from geosimux.fluids.oil_eos import load_oil_solubility

    p = np.geomspace(1e6, 60e6, 41)
    t = np.arange(300.0, 420.1, 10.0)
    h = 2e-8 * p[:, None] + 0.0 * t[None, :]
    valid = p[:, None] <= 30e6 + 0.0 * t[None, :]
    d = {
        "p": p.tolist(),
        "T": t.tolist(),
        "gases": {
            "R": {
                "H": np.where(valid, h, -1.0).tolist(),
                "valid": valid.tolist(),
                "p_bubble_branch_max": [30e6] * t.size,
            }
        },
    }
    f = tmp_path / "s.json"
    f.write_text(json.dumps(d), encoding="utf-8")
    hr = load_oil_solubility(f, extend=True)["R"]
    v = hr.evaluate(np.array([50e6]), np.array([350.0]))
    # linear continuation of a linear H; interpolation in ln p with FD nodal slopes: ~1e-5
    assert abs(v.value[0] / (2e-8 * 50e6) - 1.0) < 1e-4
    assert np.allclose(hr.branch_end(np.array([355.0])), 30e6)
