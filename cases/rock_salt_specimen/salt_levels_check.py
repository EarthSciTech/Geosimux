"""V-12: Munson-Dawson levels inside TwoPhaseFV against the material point.

A unit cube (one Q2 hexahedron), Biot 0, permeability 0, isothermal 60 C, initial stress
-20 MPa I, symmetry conditions on x = 0, y = 0, z = 0, the H_B differential history of the salt
driver as traction on z = 1 (18 MPa for 47 days, down to 16 MPa, 24 h), the same time steps as
the material-point driver under the same stresses. For MD and MD-ss (factor 1; the C-REF factor
does not matter for this comparison): max over the history of |eps_cr,zz FEM - MP| /
max |eps_cr,zz MP| and the same for the transient strain eps_tr (MD). Pass: both <= 1e-8
(acceptance fixed before the run).

Usage: python3 -u cases/rock_salt_specimen/salt_levels_check.py out=results/rock_salt_specimen/levels_check.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import rock_salt_specimen as S  # noqa: E402


def times_hb() -> np.ndarray:
    knots, t_c0 = S.schedule("HB")
    r = 1.0 / S.RAMP_RATE
    t1 = S.Q_B * r
    t2 = t1 + S.HOLD
    t3 = t2 + (S.Q_B - S.Q_C) * r
    t4 = knots[-1][0]
    parts = [np.linspace(0.0, t1, 21), t1 + S.HOLD * np.linspace(0.0, 1.0, 301) ** 2,
             np.linspace(t2, t3, 6), t3 + (t4 - t3) * np.linspace(0.0, 1.0, 51)]
    return np.unique(np.concatenate(parts))


def material_point(model: Any, times: np.ndarray) -> dict[str, np.ndarray]:
    from geosimux.driver.material_point import MaterialPointDriver
    from geosimux.loading.waveforms import Constant, PiecewiseLinear
    from geosimux.verification.plasticity_benchmarks import _run

    knots, _ = S.schedule("HB")
    comps = ("xx", "yy", "zz", "yz", "xz", "xy")
    ch = {f"stress.{c}": Constant(0.0) for c in comps}
    ch["stress.xx"] = Constant(-S.SIG3)
    ch["stress.yy"] = Constant(-S.SIG3)
    ch["stress.zz"] = PiecewiseLinear(tuple(a for a, _ in knots),
                                      tuple(-S.SIG3 - b for _, b in knots))  # fmt: skip
    drv = MaterialPointDriver(model, dict.fromkeys(comps, "stress"), ch,
                              reference_temperature=S.T0)  # fmt: skip
    res = _run(drv, times)
    ecr = np.asarray(res.array("eps_cr"))[:, 2, 2]
    out = {"ecr_zz": ecr}
    if not model.steady_only:
        out["etr"] = np.asarray(res.array("eps_tr")).reshape(ecr.size, -1)[:, 0]
    if ecr.size == times.size - 1:  # the driver records accepted steps only: add t = 0
        out = {k: np.concatenate([[0.0], v]) for k, v in out.items()}
    if out["ecr_zz"].size != times.size:
        raise RuntimeError(f"material point: {out['ecr_zz'].size} records for {times.size} times")
    return out


def fem_cube(law: str, times: np.ndarray) -> dict[str, np.ndarray]:
    from dolfinx import mesh
    from mpi4py import MPI

    from geosimux.constitutive import salt_md_sets as smd
    from geosimux.coupling.flow_models.compositional_fv import (
        DisplacementBC,
        FVRegion,
        Poromechanics,
        PoroRegion,
        TractionBC,
        TwoPhaseFV,
    )
    from geosimux.multiphase.saturation import BrooksCorey
    from geosimux.verification.fault_benchmarks import _facet_tags

    msh = mesh.create_box(MPI.COMM_SELF, [[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]], [1, 1, 1],
                          mesh.CellType.hexahedron)  # fmt: skip
    ft = _facet_tags(msh, {1: lambda x: np.isclose(x[2], 0.0), 2: lambda x: np.isclose(x[2], 1.0),
                           3: lambda x: np.isclose(x[1], 0.0), 5: lambda x: np.isclose(x[0], 0.0)})
    knots, _ = S.schedule("HB")
    q = S.q_of(knots)
    m = S.h2_models()
    model = S.make_law(law, factor=1.0 if law == "M0" else None)
    poro = Poromechanics(
        [PoroRegion(smd.BULK_MODULUS, smd.SHEAR_MODULUS, 0.0, S.BIOT_MOD,
                    solid_density=smd.DENSITY, model=model, alpha_in=0.0)],
        [DisplacementBC(1, 2), DisplacementBC(3, 1), DisplacementBC(5, 0)],
        [TractionBC(2, (0.0, 0.0, lambda t: -q(t)))],
        initial_effective_stress=lambda x3: np.broadcast_to(-S.SIG3 * np.eye(3),
                                                            (x3.shape[0], 3, 3)).copy(),
    )  # fmt: skip
    fv = TwoPhaseFV(msh, [FVRegion((0.0,) * 3, S.POROSITY_M, BrooksCorey(*S.BC_SPLIT))],
                    m["liquid"], m["gas"], facet_tags=ft, gravity=(0.0, 0.0, 0.0),
                    temperature=S.T0, mechanics=poro, dissolution=m["dis"],
                    flux_scheme="tpfa")  # fmt: skip
    fv.set_initial(S.P_MAT, 0.0, 0.0)
    rd = fv.bridge.regions[0]
    ecr, etr, spread = [], [], 0.0

    def record() -> None:
        nonlocal spread
        st = rd.store.committed_view()
        e = np.asarray(st["eps_cr"]).reshape(-1, 3, 3)[:, 2, 2]
        spread = max(spread, float(np.ptp(e)))
        ecr.append(float(e.mean()))
        if "eps_tr" in st:
            etr.append(float(np.asarray(st["eps_tr"]).ravel().mean()))

    record()
    for a, b in zip(times[:-1], times[1:], strict=True):
        r = fv.solve(float(b - a))
        if not r.converged:
            raise RuntimeError(f"FEM step {a:g}-{b:g} s did not converge: {r.reason}")
        fv.accept(float(b - a))
        record()
    out = {"ecr_zz": np.asarray(ecr), "spread_points": np.array([spread])}
    if etr:
        out["etr"] = np.asarray(etr)
    return out


def main(argv: list[str]) -> int:
    kw = dict(a.partition("=")[::2] for a in argv)
    out = Path(kw.get("out", "results/rock_salt_specimen/levels_check.json"))
    times = times_hb()
    rec: dict[str, Any] = {"steps": int(times.size - 1), "acceptance": 1e-8}
    ok = True
    for law in ("M1", "M0"):
        mp = material_point(S.make_law(law, factor=1.0 if law == "M0" else None), times)
        fe = fem_cube(law, times)
        r: dict[str, Any] = {"spread_points": float(fe["spread_points"][0])}
        for k in ("ecr_zz", "etr"):
            if k in mp and k in fe:
                d = float(np.max(np.abs(fe[k] - mp[k])) / max(float(np.max(np.abs(mp[k]))), 1e-300))
                r[f"rel_{k}"] = d
                r[f"max_{k}_mp"] = float(np.max(np.abs(mp[k])))
                ok = ok and d <= 1e-8
        rec[law] = r
    rec["pass"] = ok
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rec, indent=1) + "\n")
    print(json.dumps(rec, indent=1))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
