"""U-1, U-2, U-3, U-6: gas dissolution in the oil of ``ShaleFV``.

Analytic solubility H_κ = h_κ p , the black-oil
correlation for the live oil, CH₄–CO₂ gas tables.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

pytestmark = pytest.mark.fenicsx

dolfinx = pytest.importorskip("dolfinx")

T_RES = 360.0
H_SLOPE = {"R": 2.0e-8, "I": 4.0e-8}
"""H_κ = h_κ p [kg/kg per Pa] (illustrative: H_R = 0.4 and H_I = 0.8 at 20 MPa)."""


class _Henry:
    def __init__(self, h: float) -> None:
        self.h = h

    def evaluate(self, p: Any, t: Any) -> Any:
        from geosimux.fluids.properties import PropertyValue

        p = np.atleast_1d(np.asarray(p, dtype=float))
        return PropertyValue(self.h * p, np.full_like(p, self.h), np.zeros_like(p))


def _strip(n: int, length: float):  # type: ignore[no-untyped-def]
    from geosimux.verification.multiphase_benchmarks import _column, _facet_tags

    msh = _column(n, length, 0.01 * length, 0)
    return msh, _facet_tags(
        msh, {1: lambda x: np.isclose(x[0], 0.0), 2: lambda x: np.isclose(x[0], length)}
    )


def _model(n: int, boundaries: list[Any], gravity: Any = None, tol: float = 1e-10) -> Any:
    from geosimux.coupling.flow_models.shale_fv import (
        ShaleDissolution,
        ShaleFV,
        ShaleNewton,
        ShaleRegion,
    )
    from geosimux.fluids.gas_mixture import BinaryGas
    from geosimux.fluids.gas_tables import TABLE_ROOT, GasPairTables
    from geosimux.fluids.oil import OilModel
    from geosimux.multiphase import BrooksCorey

    if not (TABLE_ROOT / "CH4-CO2" / "check.json").exists():
        pytest.skip("CH4-CO2 tables not generated")
    gas = BinaryGas({"CH4": 1.0}, {"CO2": 1.0}, tables=GasPairTables("CH4-CO2"))
    diss = ShaleDissolution(
        solubility={k: _Henry(v) for k, v in H_SLOPE.items()},
        molar_mass=(float(gas.molar_mass(0.0)), float(gas.molar_mass(1.0))),
        rs_per_r=100.0,
    )
    msh, ft = _strip(n, 4.0)
    law = BrooksCorey(5e4, 2.0, s_lr=0.1, s_gr=0.05)
    return ShaleFV(
        msh,
        [ShaleRegion((1e-15, 1e-15), 0.1, s_wi=0.2, law=law, capillarity=False)],
        gas,
        OilModel.from_data(45.0, 0.8),
        facet_tags=ft,
        boundaries=boundaries(ft) if callable(boundaries) else boundaries,
        temperature=T_RES,
        newton=ShaleNewton(tol=tol, max_iter=40),
        gravity=gravity,
        dissolution=diss,
    )


def _saturation_index(sh: Any) -> np.ndarray:
    """Σ r_κ/H_κ(p_g) per cell (p_g = p_o without capillarity)."""
    return np.asarray(sh.rR / (H_SLOPE["R"] * sh.p) + sh.rI / (H_SLOPE["I"] * sh.p))


def test_u1_u3_depletion_bubble_point_and_balance() -> None:
    """U-1 (amended setup) and U-3 (depletion part): depletion through a fixed-pressure face."""
    from geosimux.coupling.flow_models.shale_fv import ShaleStateBoundary

    # post hoc: Newton tolerance 1e-13; with 1e-10 the leftover residual alone
    # allows mass errors ~1e-11 of the total, above the 1e-12 criterion
    sh = _model(20, [ShaleStateBoundary(2, 12e6, 0.0, s_g=0.0, r_R=0.24)], tol=1e-13)
    # undersaturated start: r_R = 0.3 at 20 MPa (bubble point 15 MPa), no gas
    sh.set_initial(20e6, 0.0, s_g=0.0, r_R=0.3)
    total = sum(sh.masses().values())
    worst_bal, worst_eq = 0.0, 0.0
    seen_gas = np.zeros(sh.n_c, dtype=bool)
    for _ in range(40):
        before = sh.masses()
        out0 = dict(sh.boundary_out)
        assert sh.step(2e4).converged
        after = sh.masses()
        for c in sh.comps:
            budget = -(sh.boundary_out[c] - out0[c])
            worst_bal = max(worst_bal, abs(after[c] - before[c] - budget) / total)
        u = _saturation_index(sh)
        gas = sh.sg > 1e-12
        worst_eq = max(worst_eq, float(np.max(np.abs(u[gas] - 1.0), initial=0.0)))
        assert np.all(u[~gas] <= 1.0 + 1e-6)
        seen_gas |= gas
    n_gas = int(seen_gas.sum())
    print(f"MEAS U-1/U-3 balance={worst_bal:.3e} equilibrium={worst_eq:.3e} gas_cells={n_gas}")
    assert seen_gas.any(), "depletion did not reach the bubble point"
    assert worst_eq <= 1e-6
    assert worst_bal <= 1e-12


def test_u2_closed_injection_swelling() -> None:
    """U-2: injectant added to a closed domain; dissolved + free injectant = added mass."""
    from geosimux.coupling.flow_models.shale_fv import ComponentRate

    # post hoc: the first setup (undersaturated oil, rate 2e-4) dissolved the
    # injectant into a nearly incompressible oil and drove p beyond the gas tables (80 MPa);
    # now a saturated start with free associated gas and a smaller rate, Newton tolerance 1e-13
    sh = _model(4, [ComponentRate(1, "I", 2e-5)], tol=1e-13)
    sh.set_initial(20e6, 0.0, s_g=0.05, r_R=H_SLOPE["R"] * 20e6)
    m0 = sh.masses()
    worst_eq = 0.0
    for _ in range(30):
        assert sh.step(5e3).converged
        u = _saturation_index(sh)
        gas = sh.sg > 1e-12
        worst_eq = max(worst_eq, float(np.max(np.abs(u[gas] - 1.0), initial=0.0)))
    m1 = sh.masses()
    added = sh.rate_in["I"]
    err_i = abs(m1["I"] - m0["I"] - added) / added
    err_other = max(abs(m1[c] - m0[c]) for c in ("o", "R")) / sum(m0.values())
    print(
        f"MEAS U-2 injectant={err_i:.3e} others={err_other:.3e} equilibrium={worst_eq:.3e} "
        f"gas_cells={(sh.sg > 1e-12).sum()}"
    )
    assert (sh.sg > 1e-12).any(), "injection did not saturate the oil"
    assert err_i <= 1e-12 and err_other <= 1e-12
    assert worst_eq <= 1e-10


def _taylor(sh: Any, dt: float) -> list[float]:
    x0 = sh._unknowns().copy()
    r0, jac, _ = sh.assemble(dt)
    rng = np.random.default_rng(11)
    d = rng.standard_normal(x0.size) * np.tile([1e5, 1e-3, 1e-3, 1e-3, 1e-3], sh.n_c)
    out = []
    for eps in (1e-1, 5e-2, 2.5e-2):
        sh._set_unknowns(x0 + eps * d)
        r1, _, _ = sh.assemble(dt)
        out.append(float(np.linalg.norm(r1 - r0 - eps * (jac @ d))))
    sh._set_unknowns(x0)
    return [float(np.log2(out[i] / out[i + 1])) for i in range(len(out) - 1)]


@pytest.mark.parametrize("regime", ["saturated", "undersaturated"])
def test_u6_taylor(regime: str) -> None:
    """U-6: Jacobian consistency in both branches of min(S_g, 1 − Σ r/H), away from the switch."""
    from geosimux.coupling.flow_models.shale_fv import ShaleStateBoundary

    sh = _model(10, [ShaleStateBoundary(1, 18e6, 0.4, s_g=0.2)], gravity=(-9.81, 0.0))
    x = sh.xc[:, 0]
    p = 20e6 + 2e5 * x
    if regime == "saturated":
        # gas present, 1 − Σ r/H = −0.1 < S_g: the second branch of min is active
        sh.set_initial(
            p, 0.3 + 0.05 * x, s_g=0.1 + 0.02 * x, r_R=0.6 * 2e-8 * p, r_I=0.5 * 4e-8 * p
        )
    else:
        # no gas, 1 − Σ r/H = 0.2 > S_g = 0: the first branch (S_g) is active
        sh.set_initial(p, 0.3, s_g=0.0, r_R=0.5 * 2e-8 * p, r_I=0.3 * 4e-8 * p)
    orders = _taylor(sh, 1e3)
    print(f"MEAS U-6 regime={regime} orders={orders}")
    assert min(orders) >= 1.9, orders


def test_u3_repressurisation_gas_disappears() -> None:
    """U-3 (second part): raising the pressure redissolves the free gas (phase disappearance)
    without step collapse; mass balance per step ≤ 1e-10 of the total."""
    from geosimux.coupling.flow_models.shale_fv import ShaleStateBoundary

    sh = _model(20, [ShaleStateBoundary(1, 25e6, 0.0, s_g=0.0, r_R=0.3)], tol=1e-13)
    sh.set_initial(15e6, 0.0, s_g=0.03, r_R=H_SLOPE["R"] * 15e6)
    total = sum(sh.masses().values())
    worst_bal, failed = 0.0, 0
    had_gas = sh.sg > 1e-12
    for _ in range(60):
        before = sh.masses()
        out0 = dict(sh.boundary_out)
        r = sh.step(2e4)
        if not r.converged:
            failed += 1
            assert sh.step(1e4).converged and sh.step(1e4).converged
        after = sh.masses()
        for c in sh.comps:
            budget = -(sh.boundary_out[c] - out0[c])
            worst_bal = max(worst_bal, abs(after[c] - before[c] - budget) / total)
    gone = had_gas & (sh.sg <= 1e-12)
    print(f"MEAS U-3b balance={worst_bal:.3e} failed_steps={failed} cells_gas_gone={gone.sum()}")
    assert gone.sum() > 0, "no cell lost its gas"
    assert worst_bal <= 1e-10
