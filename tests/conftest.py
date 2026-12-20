"""Shared fixtures. Tests marked ``fenicsx`` skip automatically when DOLFINx is absent."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from geosimux.constitutive.parameters import CreepParameters, ThermoElasticParameters

REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def repo_root() -> Path:
    return REPO_ROOT


@pytest.fixture
def configs_dir() -> Path:
    return REPO_ROOT / "configs"


@pytest.fixture
def elastic() -> ThermoElasticParameters:
    return ThermoElasticParameters(
        bulk_modulus=20e9, shear_modulus=8e9, thermal_expansion=3e-5, t_ref=293.15
    )


@pytest.fixture
def creep() -> CreepParameters:
    return CreepParameters(
        rate_factor=1e-7, stress_exponent=3.0, threshold=2e6, activation_energy=50e3
    )


@pytest.fixture
def rng() -> np.random.Generator:
    return np.random.default_rng(12345)
