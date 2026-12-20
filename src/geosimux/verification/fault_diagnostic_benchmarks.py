"""Verification of the fault diagnostics (tractions MP-T;: exchange budget MP-X).

Run: ``python -m geosimux.verification.fault_diagnostic_benchmarks [--only MP-T1,...] [--out DIR]``.
"""

from __future__ import annotations

import argparse
import json
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from geosimux.verification import fault_mech_benchmarks as fm


def _rel(a: Any, b: Any) -> float:
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    return float(np.max(np.abs(a - b)) / max(float(np.max(np.abs(b))), 1e-300))


# ============================================================================== MP-T0
def mp_t0(record: Path = Path("benchmarks") / "results_multiphase" / "MP-H.json") -> dict[str, Any]:
    """The diagnostic does not change the solution: MP-H2 and MP-H3 against their records."""
    rec = json.loads(record.read_text(encoding="utf-8"))
    h2 = fm.mp_h2()
    h3 = fm.mp_h3()
    diff = {
        "MP-H2 slip": _rel(h2["slip"], rec["MP-H2"]["slip"]),
        "MP-H2 dp": _rel(h2["dp"], rec["MP-H2"]["dp"]),
        "MP-H3 slip": _rel(h3["slip"], rec["MP-H3"]["slip"]),
        "MP-H3 onset": _rel(h3["onset"], rec["MP-H3"]["onset"]),
    }
    return {
        "rel_diff": diff,
        "criterion": "MP-T0: equal to the MP-H records ≤ 1e-12 relative",
        "passed": bool(max(diff.values()) <= 1e-12),
    }


# ============================================================================== MP-T1
def mp_t1(n_steps: int = 24) -> dict[str, Any]:
    """MP-H3 column: tractions against equilibrium, the viscous return and the onset time."""
    c, h3 = fm._COL, fm._H3
    r = h3["rate"]
    fv, _ = fm.column_model(
        tau0=h3["tau0"], tanpsi=0.0, boundary_pressure=lambda t: c["p0"] + r * t
    )
    t_star, _ = fm.h3_exact(np.array([0.0]))
    dt = h3["t_end"] / n_steps
    rows = []
    kappa_prev = 0.0
    for _ in range(n_steps):
        res = fv.step(dt)
        if not res.converged:
            raise RuntimeError(f"MP-T1: {res.reason}")
        d = fv.fmech.traction_diagnostics(0)
        kappa = float(np.mean(fv.fmech.nodal_values(0)["kappa"]))
        rows.append(
            {
                "t": fv.t,
                "sigma_n": float(d["sigma_n"][0]),
                "sigma_n_eq": float(c["sigma_n0"] - c["biot"] * d["dpi"][0]),
                "tau": float(d["tau_abs"][0]),
                "U": float(d["U"][0]),
                "overstress": float(d["tau_abs"][0] - c["mu"] * d["sigma_n"][0]),
                "eta_rate": c["eta"] * (kappa - kappa_prev) / dt,
            }
        )
        kappa_prev = kappa
    e_sn = max(abs(x["sigma_n"] - x["sigma_n_eq"]) for x in rows) / c["sigma_n0"]
    e_tau = max(abs(x["tau"] - h3["tau0"]) for x in rows) / h3["tau0"]
    post = [x for x in rows if x["t"] > t_star + 1.0]
    e_visc = max(abs(x["overstress"] - x["eta_rate"]) for x in post) / h3["tau0"]
    sign_ok = all(
        (abs(x["U"] - 1.0) <= 1e-6)
        if abs(x["t"] - t_star) <= 1.0
        else (np.sign(x["U"] - 1.0) == np.sign(x["t"] - t_star))
        for x in rows
    )
    ok = e_sn <= 1e-8 and e_tau <= 1e-8 and e_visc <= 1e-6 and sign_ok
    return {
        "t_star": t_star,
        "history": rows,
        "err_sigma_n": e_sn,
        "err_tau": e_tau,
        "err_viscous_return": e_visc,
        "onset_sign_consistent": bool(sign_ok),
        "criterion": "MP-T1: σ′_N, τ ≤ 1e-8; viscous return ≤ 1e-6 τ₀; sign(U − 1) = sign(t − t*)",
        "passed": bool(ok),
    }


# ============================================================================== MP-T2
def mp_t2(workdir: Path = Path("build") / "faults") -> dict[str, Any]:
    """Tractions in parallel: the MP-H8 box, 1 vs 2 ranks."""
    import os
    import subprocess
    import sys

    workdir.mkdir(parents=True, exist_ok=True)
    files = {k: workdir / f"t2_{k}.npz" for k in ("np1", "np2")}
    cmd = [sys.executable, "-m", "geosimux.verification.fault_mech_benchmarks", "h8-dump"]
    env = dict(os.environ)
    subprocess.run([*cmd, str(files["np1"]), "traction"], check=True, env=env)
    subprocess.run(["mpirun", "-n", "2", *cmd, str(files["np2"]), "traction"], check=True, env=env)
    a, b = np.load(files["np1"]), np.load(files["np2"])
    keys = [k for k in a.files if k.startswith("t_")]
    diff = {k: _rel(b[k], a[k]) for k in keys}
    return {
        "rel_diff": diff,
        "U_max": float(np.max(a["t_U"])),
        "owned_fault_cells_per_rank_np2": b["owned_fault_cells_per_rank"].tolist(),
        "criterion": "MP-T2: σ′_N, τ, U ≤ 1e-10 relative (1 vs 2 ranks)",
        "passed": bool(len(keys) >= 4 and max(diff.values()) <= 1e-10),
    }


# ============================================================================== MP-X
X_T_END = 4e3


def _x_box(record: bool) -> Any:
    fv = fm.box_model(n=4, viscosity=2e13, thermoelastic_heat=False)
    fm._box_initial(fv)
    fv.record_fault_budget = record
    return fv


def _x_sets(fv: Any) -> dict[str, np.ndarray]:
    n_m = fv._dof_of_cell.size
    fs = fv.faults
    seg = fs.centre[:, 0] < 1.0
    return {
        "seg": seg,
        "matrix": np.concatenate([np.ones(n_m, dtype=bool), np.zeros(fs.n, dtype=bool)]),
        "fault": np.concatenate([np.zeros(n_m, dtype=bool), np.ones(fs.n, dtype=bool)]),
    }


def _x_sum(d: dict[str, dict[str, float]], k: str) -> float:
    return float(sum(v.get(k, 0.0) for v in d.values()))


def _x_run() -> dict[str, Any]:
    """The MP-X box with the budget recorded: per-step closures and consistency (X1–X3)."""
    fv = _x_box(True)
    sets = _x_sets(fv)
    worst_c: dict[str, dict[str, float]] = {"whole": {}, "segment": {}}
    consistency = [0.0]
    along_max = [0.0]
    cum: dict[str, float] = {}

    def cb(fv_: Any, _r: Any) -> None:
        for name, sel in (("whole", None), ("segment", sets["seg"])):
            b = fv_.fault_budget(sel)
            for k in b["dM"]:
                e = abs(b["defect"][k]) / b["scale"][k]
                worst_c[name][k] = max(worst_c[name].get(k, 0.0), e)
                for term in ("dM",):
                    cum[f"{name}_{term}_{k}"] = cum.get(f"{name}_{term}_{k}", 0.0) + b[term][k]
                for term in ("exchange", "along", "boundary"):
                    key = f"{name}_{term}_{k}"
                    cum[key] = cum.get(key, 0.0) + _x_sum(b[term], k)
            if name == "segment":
                along_max[0] = max(along_max[0], abs(_x_sum(b["along"], "c")))
            if name == "whole":
                to_f = fv_.transfer(sets["matrix"], sets["fault"])
                from_f = fv_.transfer(sets["fault"], sets["matrix"])
                for k in b["dM"]:
                    x = _x_sum(b["exchange"], k)
                    ref = max(abs(x), 1e-300)
                    consistency[0] = max(
                        consistency[0],
                        abs(x - _x_sum(to_f, k)) / ref,
                        abs(x + _x_sum(from_f, k)) / ref,
                    )

    fv.run(X_T_END, 1.0, callback=cb, growth=1.5, dt_max=500.0)
    worst = {"whole": worst_c["whole"], "segment": worst_c["segment"],
             "consistency": consistency[0]}  # fmt: skip
    return {"worst": worst, "along_c_max": along_max[0], "cumulative": cum, "fv": fv}


def mp_x0() -> dict[str, Any]:
    """Recording the budget does not change the solution (bit-identical fields)."""
    states = []
    for record in (False, True):
        fv = _x_box(record)
        fv.run(X_T_END, 1.0, growth=1.5, dt_max=500.0)
        states.append([a.copy() for a in fv._snapshot()] + [np.array([fv.t])])
    same = all(np.array_equal(a, b) for a, b in zip(*states, strict=True))
    return {"criterion": "MP-X0: bit-identical fields", "passed": bool(same)}


def mp_x123() -> dict[str, Any]:
    """Whole-fault and segment closures, and matrix–fault consistency (MP-X1, X2, X3)."""
    r = _x_run()
    w = r["worst"]
    ok1 = max(w["whole"].values()) <= 1e-10
    ok2 = max(w["segment"].values()) <= 1e-10 and r["along_c_max"] > 0.0
    ok3 = w["consistency"] <= 1e-12
    return {
        "MP-X1_whole": w["whole"],
        "MP-X2_segment": w["segment"],
        "MP-X2_along_c_max": r["along_c_max"],
        "MP-X3_consistency": w["consistency"],
        "cumulative": r["cumulative"],
        "passed_X1": bool(ok1),
        "passed_X2": bool(ok2),
        "passed_X3": bool(ok3),
        "criterion": "MP-X1/X2: ≤ 1e-10 per step (b, c, E), |A| > 0; MP-X3: ≤ 1e-12",
        "passed": bool(ok1 and ok2 and ok3),
    }


def x4_dump(path: Path) -> None:
    r = _x_run()
    fv = r.pop("fv")
    if fv.msh.comm.rank == 0:
        cum = r["cumulative"]
        np.savez(path, keys=np.array(sorted(cum)), vals=np.array([cum[k] for k in sorted(cum)]))
        print("dumped", path, fv.msh.comm.size)


def mp_x4(workdir: Path = Path("build") / "faults") -> dict[str, Any]:
    """Accumulated budgets, 1 vs 2 ranks."""
    import os
    import subprocess
    import sys

    workdir.mkdir(parents=True, exist_ok=True)
    files = {k: workdir / f"x4_{k}.npz" for k in ("np1", "np2")}
    cmd = [sys.executable, "-m", "geosimux.verification.fault_diagnostic_benchmarks", "x4-dump"]
    env = dict(os.environ)
    subprocess.run([*cmd, str(files["np1"])], check=True, env=env)
    subprocess.run(["mpirun", "-n", "2", *cmd, str(files["np2"])], check=True, env=env)
    a, b = np.load(files["np1"]), np.load(files["np2"])
    if list(a["keys"]) != list(b["keys"]):
        return {"passed": False, "reason": "different budget keys"}
    va, vb = a["vals"], b["vals"]
    scale = np.maximum(np.abs(va), 1e-300)
    rel = np.abs(va - vb) / scale
    big = np.abs(va) > 1e-12 * float(np.max(np.abs(va)))  # terms at round-off level excluded
    worst = float(np.max(rel[big]))
    return {
        "rel_diff_max": worst,
        "n_terms": int(big.sum()),
        "criterion": "MP-X4: ≤ 1e-10 relative (1 vs 2 ranks)",
        "passed": bool(worst <= 1e-10),
    }


# ============================================================================== driver
def _json_default(o: Any) -> Any:
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(type(o))


RUNS: dict[str, Callable[[], dict[str, Any]]] = {
    "MP-T0": mp_t0,
    "MP-T1": mp_t1,
    "MP-T2": mp_t2,
    "MP-X0": mp_x0,
    "MP-X123": mp_x123,
    "MP-X4": mp_x4,
}


def run_all(only: list[str] | None = None) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for nm in only or list(RUNS):
        t0 = time.perf_counter()
        out[nm] = RUNS[nm]()
        out[nm]["seconds"] = time.perf_counter() - t0
    return out


def main(argv: list[str] | None = None) -> int:
    import sys

    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "x4-dump":
        x4_dump(Path(argv[1]))
        return 0
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--only", default="")
    args = ap.parse_args(argv)
    only = [n.strip() for n in args.only.split(",") if n.strip()] or None
    res = run_all(only)
    for k, v in res.items():
        print(k, "passed" if v.get("passed") else "FAILED", flush=True)
    if args.out:
        args.out.mkdir(parents=True, exist_ok=True)
        name = "MP-TX.json" if not only else "MP-TX_" + "_".join(only) + ".json"
        (args.out / name).write_text(
            json.dumps(res, indent=1, ensure_ascii=False, default=_json_default) + "\n",
            encoding="utf-8",
        )
    return 0 if all(v.get("passed") for v in res.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
