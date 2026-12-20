"""TPFA transmissibilities and the MP-B6 study."""

from __future__ import annotations

import numpy as np
import pytest

pytestmark = pytest.mark.fenicsx

dolfinx = pytest.importorskip("dolfinx")


def test_diagonal_and_full_tensor_paths_agree() -> None:
    from geosimux.verification.tpfa_consistency import _quad_square, tpfa_errors

    k = np.diag([1.0, 0.1])
    a = tpfa_errors(_quad_square(8), k)
    b = tpfa_errors(_quad_square(8), k, full_tensor=True)
    assert abs(a["E_q"] - b["E_q"]) <= 1e-12 and abs(a["E_p"] - b["E_p"]) <= 1e-12


def test_control_converges_and_rotated_tensor_does_not() -> None:
    from geosimux.verification.tpfa_consistency import _quad_square, rotated_tensor, tpfa_errors

    ctrl = [tpfa_errors(_quad_square(n), np.diag([1.0, 0.1]))["E_q"] for n in (8, 16)]
    rot = [tpfa_errors(_quad_square(n), rotated_tensor(30.0, 2.0))["E_q"] for n in (8, 16)]
    assert ctrl[1] < 0.5 * ctrl[0]
    assert rot[1] > 0.2 and rot[1] > 0.95 * rot[0]


def test_skewness_report() -> None:
    from geosimux.verification.tpfa_consistency import (
        _quad_square,
        constant_shear_square,
        tpfa_errors,
    )

    assert tpfa_errors(_quad_square(4), np.eye(2))["max_skewness_deg"] <= 1e-10
    skew = tpfa_errors(constant_shear_square(4), np.eye(2))["max_skewness_deg"]
    assert abs(skew - 30.0) <= 1e-8
