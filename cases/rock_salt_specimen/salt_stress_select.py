"""Salt stress selection: the largest differential-stress pair that keeps the creep strain
small enough for the small-strain model.

For q_B = 18, 17, ..., 4 MPa and q_A = q_C = q_B - 2 MPa (H_B one
step 2 MPa above H_A, then down to it), 60 C, sigma_3 = 20 MPa, 47-day holds, the C-REF factor of
MD-ss is computed on R0 (q_A, 47 days) as in rock_salt_specimen.py cref, then the axial creep strain
eps_cr,zz at the end of the continuation (t_C0 + 24 h) for MD and MD-ss under H_A and H_B on the
material point. The rule (fixed before the computation):
the largest q_B for which all four strains are <= 2 %.

Usage: python3 -u cases/rock_salt_specimen/salt_stress_select.py out=results/rock_salt_specimen/stress_select.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import rock_salt_specimen as S  # noqa: E402

LIMIT = 0.02


def strain(model: Any, knots: list[tuple[float, float]], n_hold: int = 1500) -> float:
    from geosimux.driver.material_point import MaterialPointDriver
    from geosimux.loading.waveforms import Constant, PiecewiseLinear
    from geosimux.verification.plasticity_benchmarks import _run

    comps = ("xx", "yy", "zz", "yz", "xz", "xy")
    ch = {f"stress.{c}": Constant(0.0) for c in comps}
    ch["stress.xx"] = Constant(-S.SIG3)
    ch["stress.yy"] = Constant(-S.SIG3)
    kt = tuple(a for a, _ in knots)
    ch["stress.zz"] = PiecewiseLinear(kt, tuple(-S.SIG3 - b for _, b in knots))
    drv = MaterialPointDriver(model, dict.fromkeys(comps, "stress"), ch,
                              reference_temperature=S.T0)  # fmt: skip
    times = [np.linspace(kt[0], kt[1], 21)]
    for a, b in zip(kt[1:-1], kt[2:], strict=True):
        n = n_hold if b - a > S.DAY else 20
        times.append(a + (b - a) * np.linspace(0.0, 1.0, n + 1) ** 2)
    res = _run(drv, np.unique(np.concatenate(times)))
    return float(-np.asarray(res.array("eps_cr"))[-1][2, 2])


def main(argv: list[str]) -> int:
    kw = dict(a.partition("=")[::2] for a in argv)
    out = Path(kw.get("out", "results/rock_salt_specimen/stress_select.json"))
    rows = []
    chosen = None
    for qb in np.arange(18.0, 3.5, -1.0) * 1e6:
        S.Q_B, S.Q_A, S.Q_C = qb, qb - 2e6, qb - 2e6
        r0, _ = S.schedule("R0")
        e_md = strain(S.make_law("M1"), r0)
        f = e_md / strain(S.make_law("M0", factor=1.0), r0)
        row: dict[str, Any] = {"q_B_MPa": qb / 1e6, "q_A_MPa": (qb - 2e6) / 1e6,
                               "cref_factor": f, "R0_md": e_md}  # fmt: skip
        for hist in ("HA", "HB"):
            k, _ = S.schedule(hist)
            row[f"{hist}_M1"] = strain(S.make_law("M1"), k)
            row[f"{hist}_M0"] = strain(S.make_law("M0", factor=f), k)
        row["max"] = max(row[k] for k in ("HA_M1", "HA_M0", "HB_M1", "HB_M0"))
        row["ok"] = row["max"] <= LIMIT
        rows.append(row)
        print(json.dumps(row), flush=True)
        if row["ok"] and chosen is None:
            chosen = row
            break
    rec = {"limit": LIMIT, "rows": rows, "chosen": chosen}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rec, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
