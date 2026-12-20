"""Application B checks."""

from __future__ import annotations

import pytest

pytest.importorskip("dolfinx")


@pytest.mark.slow
def test_b2_2_taylor_3d() -> None:
    from geosimux.verification.b_fault3d_checks import b2_2

    r = b2_2()
    print("MEAS B2-2", {k: min(v) for k, v in r["orders"].items() if v}, r["n_stick"], r["n_slip"])
    assert r["passed"]


@pytest.mark.xfail(
    strict=True,
    reason="B2-1 orders 1.74 and 1.83 on n = 16, 32, 64 (pre-asymptotic first pair)",
)
@pytest.mark.slow
def test_b2_1_in_plane_leaky_fault() -> None:
    from geosimux.verification.b_fault3d_checks import b2_1

    assert b2_1()["passed"]


@pytest.mark.slow
def test_b2_1b_in_plane_leaky_fault_finer() -> None:
    """Post hoc: n = 32, 64, 128."""
    from geosimux.verification.b_fault3d_checks import b2_1

    r = b2_1((32, 64, 128))
    print("MEAS B2-1b", r["orders"], r["linf_rel"])
    assert r["passed"]


@pytest.mark.xfail(
    strict=True,
    reason="B3-1 at Δt = 1e10 s: the storage transient (1.5e-8) exceeds 1e-10",
)
def test_b3_1_series_column() -> None:
    from geosimux.verification.b_damage_perm_checks import b3_1

    assert b3_1()["passed"]


def test_b3_1b_series_column_steady() -> None:
    """Post hoc: Δt = 1e14 s, so the storage transient is below 1e-11."""
    from geosimux.verification.b_damage_perm_checks import b3_1

    r = b3_1(1e14)
    print("MEAS B3-1b", r["err_step1"], r["err_step2"])
    assert r["passed"]


@pytest.mark.xfail(
    strict=True,
    reason="B3-2 at Δt = 1e10 s: the storage transient of steps 1 and 2",
)
def test_b3_2_sealing_sequence() -> None:
    from geosimux.verification.b_damage_perm_checks import b3_2

    assert b3_2()["passed"]


def test_b3_2b_sealing_sequence_steady() -> None:
    """Post hoc: Δt = 1e14 s, τ = 3e14 s."""
    from geosimux.verification.b_damage_perm_checks import b3_2

    r = b3_2(1e14, 3e14)
    print("MEAS B3-2b", max(r["errors"]))
    assert r["passed"]


@pytest.mark.slow
def test_b3_3_mass_balance_with_damage() -> None:
    from geosimux.verification.b_damage_perm_checks import b3_3

    r = b3_3()
    print("MEAS B3-3", r["closure_rel_mass"], r["operator_rebuilds"], r["factor_max"])
    assert r["passed"]
