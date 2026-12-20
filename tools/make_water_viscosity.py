"""IAPWS 2008 water viscosity on the grid (Docker image with CoolProp).

Usage::

    python tools/make_water_viscosity.py data/water/iapws2008_viscosity_grid.json

Writes μ(T, p) [Pa s] from CoolProp (IAPWS 2008, Huber et al. 2009) on a 2.5 K × 1 MPa grid
over 275.15–423.15 K and 1–40 MPa (the range of the density fit) and on the
staggered grid used for checking. The correlation itself is fitted
(``tools/fit_water_viscosity.py``).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np


def main(out: str) -> int:
    import CoolProp
    import CoolProp.CoolProp as CP

    tg = np.arange(275.15, 423.15 + 1e-9, 2.5)
    pg = np.arange(1e6, 40e6 + 1e-3, 1e6)
    ts = tg[:-1] + 1.25
    ps = pg[:-1] + 0.5e6

    def grid(t: np.ndarray, p: np.ndarray) -> list[list[float]]:
        return [[float(CP.PropsSI("V", "T", a, "P", b, "Water")) for b in p] for a in t]

    res = {
        "source": f"CoolProp {CoolProp.__version__}, IAPWS 2008 viscosity (Huber et al. 2009)",
        "T_K": tg.tolist(),
        "p_Pa": pg.tolist(),
        "mu_Pa_s": grid(tg, pg),
        "check_T_K": ts.tolist(),
        "check_p_Pa": ps.tolist(),
        "check_mu_Pa_s": grid(ts, ps),
    }
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(res), encoding="utf-8")
    print(f"{len(tg)} x {len(pg)} grid written to {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
