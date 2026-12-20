"""water viscosity correlation against IAPWS 2008 (VW-1)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from geosimux.fluids.water import VogelWaterViscosity

ROOT = Path(__file__).resolve().parents[2]
FIT = ROOT / "data" / "water" / "water_viscosity_fit.json"
GRID = ROOT / "data" / "water" / "iapws2008_viscosity_grid.json"


def test_vw1_check_grid_within_one_percent() -> None:
    model = VogelWaterViscosity.from_json(FIT)
    d = json.loads(GRID.read_text(encoding="utf-8"))
    t, p = np.meshgrid(d["check_T_K"], d["check_p_Pa"], indexing="ij")
    err = np.abs(model.viscosity(p, t) / np.asarray(d["check_mu_Pa_s"]) - 1.0)
    print(f"MEAS VW-1 max_rel={err.max():.4e}")
    assert err.max() <= 0.01


def test_vw1_reference_points() -> None:
    """Spot values against the grid nodes themselves (20 °C and 90 °C at 1 and 40 MPa)."""
    model = VogelWaterViscosity.from_json(FIT)
    d = json.loads(GRID.read_text(encoding="utf-8"))
    tg, pg, mu = np.asarray(d["T_K"]), np.asarray(d["p_Pa"]), np.asarray(d["mu_Pa_s"])
    for tk in (292.65, 362.65):
        i = int(np.argmin(np.abs(tg - tk)))
        for j in (0, len(pg) - 1):
            assert abs(model.viscosity(pg[j], tg[i]) / mu[i, j] - 1.0) <= 0.01
