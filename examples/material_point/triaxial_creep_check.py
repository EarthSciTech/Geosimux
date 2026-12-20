"""Material-point example: triaxial creep and cyclic creep with the L1 (Norton–Perzyna) model.

Runs the two example cases through the public API and checks them against closed forms:

1. ``mp_norton_creep``: after the deviator ramp the axial strain rate must equal the steady
   Norton rate. For triaxial compression ``ε̇_zz^cr = −γ̇`` with
   ``γ̇ = A (q/σ_ref)^n`` at ``T = T₀`` (spec 01 eq. C.9; Arrhenius factor 1).
2. ``mp_norton_cyclic``: L1 has no internal state variable, so the creep rate late in every
   hold must be identical — the memoryless reference for the hardening hypothesis (S2).

Usage (from the repository root)::

    python examples/material_point/triaxial_creep_check.py [--plot]

Exit status 0 if both checks pass. ``--plot`` needs matplotlib (``pip install -e .[plot]``).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from geosimux.config.loader import load_case
from geosimux.config.schema import MaterialPointCase
from geosimux.constitutive.parameters import SIGMA_REF
from geosimux.driver.cli import build_driver, policy_from_case
from geosimux.driver.material_point import MaterialPointResult

REPO = Path(__file__).resolve().parents[2]
CASES = REPO / "configs" / "cases"


def run_case(name: str) -> tuple[MaterialPointCase, MaterialPointResult, dict[str, float]]:
    loaded = load_case(CASES / f"{name}.yaml")
    case = loaded.case
    assert isinstance(case, MaterialPointCase)
    material = loaded.materials["point"]
    driver = build_driver(case, material)
    result = driver.run(policy_from_case(case), case.time.t_end)
    creep = material.constitutive.creep
    assert creep is not None
    params = {"A": creep.A, "n": creep.n, "sigma_t": creep.sigma_t}
    return case, result, params


def hold_rate(t: np.ndarray, eps: np.ndarray, t0: float, t1: float) -> float:
    """Least-squares slope of ``eps`` over the last half of ``[t0, t1]``."""
    sel = (t >= 0.5 * (t0 + t1)) & (t <= t1)
    return float(np.polyfit(t[sel], eps[sel], 1)[0])


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--plot", action="store_true")
    args = parser.parse_args()
    ok = True

    # 1. constant-deviator creep against the closed-form steady rate
    case, res, p = run_case("mp_norton_creep")
    t = res.array("time")
    eps_zz = res.component("strain", "zz")
    q = 30e6  # deviator of the case file: |σ_zz − σ_xx| = 40 − 10 MPa
    expected = -p["A"] * (max(q - p["sigma_t"], 0.0) / SIGMA_REF) ** p["n"]
    measured = hold_rate(t, eps_zz, 120.0, case.time.t_end)
    err = abs(measured / expected - 1.0)
    ok &= err < 1e-6
    print(
        f"[1] axial creep rate {measured:.6e} 1/s, closed form {expected:.6e} 1/s, "
        f"relative error {err:.1e} -> {'PASS' if err < 1e-6 else 'FAIL'}"
    )

    # 2. cyclic loading: identical late-hold rates in every cycle for a memoryless law
    case_c, res_c, _ = run_case("mp_norton_cyclic")
    tc = res_c.array("time")
    ec = res_c.component("strain", "zz")
    wave = next(ch.waveform for ch in case_c.loading if ch.target == "stress.zz")
    period = wave.t_ramp_up + wave.t_hold + wave.t_ramp_down + wave.t_dwell
    rates = []
    for k in range(wave.n_cycles):
        h0 = wave.t_start + k * period + wave.t_ramp_up
        rates.append(hold_rate(tc, ec, h0, h0 + wave.t_hold))
    spread = (max(rates) - min(rates)) / abs(np.mean(rates))
    ok &= spread < 1e-6
    print(
        f"[2] hold creep rates per cycle {[f'{r:.4e}' for r in rates]}; relative spread "
        f"{spread:.1e} -> {'PASS' if spread < 1e-6 else 'FAIL'}"
    )
    rej = res.report.n_rejected if res.report else 0
    rej_c = res_c.report.n_rejected if res_c.report else 0
    print(f"    steps accepted/rejected: creep {len(t) - 1}/{rej}, cyclic {len(tc) - 1}/{rej_c}")

    if args.plot:
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
        axes[0].plot(t / 86400.0, -eps_zz * 100.0)
        axes[0].set(xlabel="time [day]", ylabel="axial shortening [%]", title="mp_norton_creep")
        axes[1].plot(tc / 86400.0, -ec * 100.0)
        axes[1].set(xlabel="time [day]", ylabel="axial shortening [%]", title="mp_norton_cyclic")
        out = REPO / "build" / "mp_examples.png"
        out.parent.mkdir(exist_ok=True)
        fig.savefig(out, dpi=150)
        print(f"figure -> {out}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
