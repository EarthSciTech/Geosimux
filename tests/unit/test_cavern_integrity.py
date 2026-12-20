"""IntegrityCore of the cavern integrity monitor."""

from __future__ import annotations

import numpy as np

from geosimux.applications.cavern_integrity import IntegrityCore
from geosimux.constitutive.salt_damage import K_INTACT, HouLuxMDS, peach_permeability


def _geometry() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """A wall at r = 1 (z ∈ [0, 10]) and cell centroids in rings r = 1.5, 2.5, 3.5."""
    z = np.linspace(0.5, 9.5, 10)
    wall_mid = np.column_stack([np.ones_like(z), z])
    rings = [np.column_stack([np.full_like(z, r), z]) for r in (1.5, 2.5, 3.5)]
    cent = np.vstack(rings)
    wall_cell = np.arange(10, dtype=np.int64)
    area = 2.0 * np.pi * 1.0 * np.ones(10)
    return cent, wall_cell, wall_mid, area


def _stress(q: float, s3: float, n: int) -> np.ndarray:
    """Triaxial compression (compression positive): σ₁ = s3 + q, σ₂ = σ₃ = s3 [MPa]."""
    s = np.zeros((n, 3, 3))
    s[:, 0, 0] = s3 + q
    s[:, 1, 1] = s3
    s[:, 2, 2] = s3
    return s


def test_core_matches_model_and_depths() -> None:
    cent, wc, wm, wa = _geometry()
    core = IntegrityCore(cent, wc, wm, wa)
    n = cent.shape[0]
    # only the first ring (next to the wall) damages: q above the boundary there
    sig = _stress(1.0, 5.0, n)
    sig[:10] = _stress(20.0, 2.0, 10)
    rec = {}
    for _ in range(5):
        rec = core.update(sig, 10.0)
    ref = HouLuxMDS()
    d, e = np.zeros(1), np.zeros(1)
    for _ in range(5):
        d, e, _ = ref.update(_stress(20.0, 2.0, 1), d, e, 10.0)
    assert rec["mds_D_wall_max"] == d[0]
    assert np.isclose(rec["mds_e_wall_mean"], e[0], rtol=1e-14)
    assert np.isclose(rec["mds_K_wall_max"], float(peach_permeability(e[0])), rtol=1e-14)
    assert np.all(core.d[10:] == 0.0) and np.all(core.e[10:] == 0.0)
    # the damaged ring is 0.5 m from the wall; band: |z − 5| ≤ 1
    assert rec["mds_damage_depth"] == 0.5
    assert rec["mds_dilatancy_depth"] == (0.5 if e[0] > 1e-4 else 0.0)
    # skin conductance: h = 2 × 0.5 m; ratio = K/K0
    assert np.isclose(rec["mds_skin_ratio"], float(peach_permeability(e[0])) / K_INTACT)
    assert rec["mds_flag_large_damage"] == bool(d[0] > 0.05)


def test_core_zero_dt_keeps_state() -> None:
    cent, wc, wm, wa = _geometry()
    core = IntegrityCore(cent, wc, wm, wa)
    rec = core.update(_stress(20.0, 2.0, cent.shape[0]), 0.0)
    assert rec["mds_D_max"] == 0.0 and rec["mds_skin_ratio"] == 1.0
