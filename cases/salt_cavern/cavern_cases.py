"""Hydrogen storage cavern cases with the Munson–Dawson salt.

Usage::

    python cases/salt_cavern/cavern_cases.py CASE OUT_DIR
    python cases/salt_cavern/cavern_cases.py --analyse OUT_DIR

The hydrogen cavern (``geosimux.applications.h2_salt_cavern``) with the salt replaced by
level MD, Reedlunn (2018) Calibration 3B (Hosford a = 16): elastic constants, density and thermal
expansion of the same tables. "md" is the full law; "ss" its steady-state member (F ≡ 1).
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from geosimux.applications import h2_salt_cavern as J  # noqa: E402
from geosimux.applications.cavern_integrity import IntegrityMonitor  # noqa: E402
from geosimux.constitutive import salt_md_sets as salt_md  # noqa: E402

DAY = J.DAY
MU, BULK = salt_md.SHEAR_MODULUS, salt_md.BULK_MODULUS
J.CASE.update(
    {
        "rho_s": salt_md.DENSITY,
        "young": 9.0 * BULK * MU / (3.0 * BULK + MU),
        "nu": (3.0 * BULK - 2.0 * MU) / (2.0 * (3.0 * BULK + MU)),
        "beta_s": 3.0 * salt_md.LINEAR_EXPANSION,
    }
)
CASES: dict[str, dict[str, Any]] = {}
for per in (None, 7, 30, 360):
    for law in ("ss", "md"):
        tag = "cont" if per is None else str(per)
        CASES[f"C-{tag}-{law}"] = {"law": law, "period": per}
CASES["C-7-md-dt"] = {"law": "md", "period": 7, "dt_factor": 0.5}
CASES["C-7-md-h"] = {"law": "md", "period": 7, "refine": 2}
CASES["C-cont-md-h"] = {"law": "md", "period": None, "refine": 2}
# level RB (Reedlunn 2022), Calibrations 1C (drag + back stress) and 1A1 (drag)
for per in (None, 7, 30, 360):
    for law in ("rb1c", "rb1a1"):
        tag = "cont" if per is None else str(per)
        CASES[f"C-{tag}-{law}"] = {"law": law, "period": per}
CASES["C-7-rb1c-dt"] = {"law": "rb1c", "period": 7, "dt_factor": 0.5}
CASES["C-7-rb1c-h"] = {"law": "rb1c", "period": 7, "refine": 2}
CASES["C-cont-rb1c-h"] = {"law": "rb1c", "period": None, "refine": 2}
# brine sump of 5 % of the cavern volume, h_i = h_w, A_i = πR²
_SUMP = {"volume_fraction": 0.05, "h_i": 10.0, "area": float(np.pi * 30.0**2)}
CASES["C-7-md-sump"] = {"law": "md", "period": 7, "sump": _SUMP}
CASES["C-cont-md-sump"] = {"law": "md", "period": None, "sump": _SUMP}
J.VARIANTS.update(CASES)


def _use_rb_elasticity() -> None:
    """Elastic constants and expansion of Reedlunn (2022) for the RB cases."""
    from geosimux.constitutive import salt_rb_sets as salt_rb

    mu, bulk = salt_rb.SHEAR_MODULUS, salt_rb.BULK_MODULUS
    J.CASE.update(
        {
            "young": 9.0 * bulk * mu / (3.0 * bulk + mu),
            "nu": (3.0 * bulk - 2.0 * mu) / (2.0 * (3.0 * bulk + mu)),
            "beta_s": 3.0 * salt_rb.LINEAR_EXPANSION,
        }
    )


def build_model(variant: dict[str, Any], match: Any) -> Any:
    from geosimux.constitutive.equivalent_stress import Hosford
    from geosimux.constitutive.munson_dawson import MunsonDawson
    from geosimux.constitutive.parameters import ThermoElasticParameters

    if str(variant["law"]).startswith("rb"):
        from geosimux.constitutive import salt_rb_sets as salt_rb
        from geosimux.constitutive.reedlunn_salt import ReedlunnSalt

        el_rb = ThermoElasticParameters(
            salt_rb.BULK_MODULUS, salt_rb.SHEAR_MODULUS, J.CASE["beta_s"], J.t_ref()
        )
        return ReedlunnSalt(el_rb, salt_rb.SETS[str(variant["law"])[2:].upper()])
    el = ThermoElasticParameters(BULK, MU, J.CASE["beta_s"], J.t_ref())
    return MunsonDawson(
        el, salt_md.CAL_3B, Hosford(salt_md.HOSFORD["cal_3b"]), variant["law"] == "ss"
    )


J.build_model = build_model


def _ckpt_paths(out_dir: Path, name: str) -> tuple[Path, Path, Path]:
    base = out_dir / "checkpoints"
    return base / f"{name}_cavern", base / f"{name}_history.json", base / f"{name}_monitor.npz"


def _save_ckpt(cav: Any, monitor: Any, out_dir: Path, name: str, counts: list[int]) -> None:
    """Cavern checkpoint plus the step history and the MDS monitor state."""
    ck, hist, mon = _ckpt_paths(out_dir, name)
    ck.parent.mkdir(parents=True, exist_ok=True)
    # the hooks hold references into the problem (the MDS monitor); without them the checkpoint
    # names the entries exactly as the fresh, hook-free cavern of a restore does
    hooks, cav.on_commit = cav.on_commit, []
    try:
        cav.save_checkpoint(ck, {"accepted": counts[0], "rejected": counts[1]})
    finally:
        cav.on_commit = hooks
    hist.write_text(json.dumps(cav.history, default=J._json_default), encoding="utf-8")
    c = monitor.core
    np.savez(mon, d=c.d, e=c.e, s3=np.array([c.s3_wall_min]),
             t_last=np.array([np.nan if monitor.t_last is None else monitor.t_last]))  # fmt: skip


def run(name: str, out_dir: Path, checkpoint: bool = False) -> dict[str, Any]:
    """Run one case. With ``checkpoint`` the run is advanced in 30-day segments, each ended by
    a checkpoint, and an existing checkpoint is resumed."""
    from geosimux.solvers.time_control import TimeStepPolicy

    var = CASES[name]
    if str(var["law"]).startswith("rb"):
        _use_rb_elasticity()
    t0 = time.perf_counter()
    status, msg, rec = "completed", "", {}
    try:
        ck, hist_path, mon_path = _ckpt_paths(out_dir, name)
        resume = checkpoint and hist_path.exists() and mon_path.exists()
        cav, prob, meta = J.build(name, None, excavate=not resume)
        t_dofs = J._wall_temperature_dofs(prob, meta["facets"]["wall"])
        wall = meta["facets"]["wall"]
        monitor = IntegrityMonitor(prob, wall)
        counts = [0, 0]
        dt_next = None
        if resume:
            ck_meta = cav.restore_checkpoint(ck)
            cav.history = json.loads(hist_path.read_text(encoding="utf-8"))
            z = np.load(mon_path)
            monitor.core.d, monitor.core.e = z["d"].copy(), z["e"].copy()
            monitor.core.s3_wall_min = float(z["s3"][0])
            monitor.t_last = None if np.isnan(z["t_last"][0]) else float(z["t_last"][0])
            counts = [int(ck_meta.get("accepted", 0)), int(ck_meta.get("rejected", 0))]
            dt_next = ck_meta.get("dt_next")
            print(f"{name}: resumed at t = {cav.t / DAY:.2f} d", flush=True)
        cav.on_commit.append(lambda c: J.diagnostics(c, wall, t_dofs))
        cav.on_commit.append(monitor)
        if not resume:
            cav.history[-1].update(J.diagnostics(cav, wall, t_dofs))
            # one-way Hou/Lux-MDS integrity monitor from the start of operation
            cav.history[-1].update(monitor(cav))
        period = var.get("period")
        fac = float(var.get("dt_factor", 1.0))
        if period is None:
            dt_max, dt_bp = J.CASE["dt_max_cont"] * fac, None
        else:
            dt_max, dt_bp = period * DAY / 24.0 * fac, period * DAY / 200.0 * fac
        policy = TimeStepPolicy(
            dt_initial=600.0 * fac,
            dt_min=1.0,
            dt_max=dt_max,
            dt_after_breakpoint=dt_bp,
            max_dgamma=1e-3,
            target_iterations=6,
            max_iterations=15,
        )
        t_end = J.CASE["t_op"] + J.CASE["duration"]
        marks = [J.CASE["t_op"] + k * 30 * DAY for k in range(1, 25)]
        if not checkpoint:
            report = cav.run(t_end, policy, extra_breakpoints=marks)
            counts = [report.n_accepted, report.n_rejected]
        else:
            for t_stop in [m for m in marks if m < t_end * (1 - 1e-12)] + [t_end]:
                if cav.t >= t_stop * (1 - 1e-12):
                    continue
                report = cav.run(t_stop, policy, extra_breakpoints=marks, dt_first=dt_next)
                counts = [counts[0] + report.n_accepted, counts[1] + report.n_rejected]
                dt_next = cav.next_dt()
                _save_ckpt(cav, monitor, out_dir, name, counts)
        rec = {
            "V0_mesh": meta["volume_mesh"],
            "V0_exact": meta["info"]["volume_exact"],
            "working_mass": meta["working_mass"],
            "accepted": counts[0],
            "rejected": counts[1],
            "segmented": checkpoint,
            "history": cav.history,
        }
        rec["summary"] = J.summarise(rec)
        rec["summary"].update(integrity_summary(cav.history))
        prob.close()
    except Exception as exc:  # report, do not hide
        import traceback

        traceback.print_exc()
        status, msg = "failed", f"{type(exc).__name__}: {exc}"[:600]
    out = {"case": name, "spec": var, "status": status, "message": msg,
           "seconds": time.perf_counter() - t0, **rec}  # fmt: skip
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"{name}.json").write_text(
        json.dumps(out, indent=1, default=J._json_default) + "\n", encoding="utf-8"
    )
    print(f"{name}: {status} {msg} {out['seconds']:.0f}s")
    return out


MDS_KEYS = (
    "mds_D_wall_max", "mds_e_wall_mean", "mds_e_wall_max", "mds_K_wall_max", "mds_D_max",
    "mds_e_max", "mds_damage_depth", "mds_dilatancy_depth", "mds_skin_ratio",
)  # fmt: skip


def integrity_summary(history: list[dict[str, Any]]) -> dict[str, Any]:
    """End-of-run (two years) MDS integrity values and the one-way validity flag."""
    last = history[-1]
    out: dict[str, Any] = {f"{k}_end": float(last[k]) for k in MDS_KEYS if k in last}
    if "mds_D_max" in last:
        out["mds_flag_large_damage"] = any(bool(r.get("mds_flag_large_damage")) for r in history)
        out["mds_skin_ratio_max"] = max(float(r.get("mds_skin_ratio", 1.0)) for r in history)
        s3 = [float(r["mds_sigma3_wall_min"]) for r in history if "mds_sigma3_wall_min" in r]
        s3 = [v for v in s3 if v == v]
        out["mds_sigma3_wall_min"] = min(s3) if s3 else None
    return out


def _h_c4(s: dict[str, Any]) -> dict[str, Any]:
    """H-C4 (rule fixed in §9.4a before the runs): Ψ = e_wall(cyclic)/e_wall(cont)
    at two years; U from the 7-day RB 1C dt and mesh variants; supported if |Ψ − 1| > 2U."""
    key = "mds_e_wall_mean_end"

    def psi(cyc: str, cont: str) -> float | None:
        if cyc not in s or cont not in s or key not in s[cyc] or key not in s[cont]:
            return None
        return s[cyc][key] / s[cont][key] if s[cont][key] > 0.0 else None

    out: dict[str, Any] = {}
    base = psi("C-7-rb1c", "C-cont-rb1c")
    p_dt = psi("C-7-rb1c-dt", "C-cont-rb1c")
    p_h = psi("C-7-rb1c-h", "C-cont-rb1c-h" if "C-cont-rb1c-h" in s else "C-cont-rb1c")
    u = None
    if base is not None and p_dt is not None and p_h is not None:
        u = max(abs(base - p_dt), abs(base - p_h))
        out["U"] = {"U": u, "Psi_dt": p_dt, "Psi_h": p_h}
    for law in ("rb1c", "rb1a1"):
        for per in ("7", "30", "360"):
            v = psi(f"C-{per}-{law}", f"C-cont-{law}")
            if v is not None:
                out[f"{law}-{per}"] = {
                    "Psi": v,
                    "supported": None if u is None else bool(abs(v - 1.0) > 2.0 * u),
                }
    return out


def analyse(out_dir: Path) -> dict[str, Any]:
    s: dict[str, Any] = {}
    for p in sorted(out_dir.glob("C-*.json")):
        r = json.loads(p.read_text(encoding="utf-8"))
        if r.get("status") == "completed":
            s[r["case"]] = r["summary"]
    lam: dict[str, float] = {}
    for per in ("7", "30", "360"):
        for law in ("ss", "md", "rb1c", "rb1a1", "md-sump"):
            cyc, cont = f"C-{per}-{law}", f"C-cont-{law}"
            if cyc in s and cont in s:
                lam[f"{law}-{per}"] = s[cyc]["dV_year2"] / s[cont]["dV_year2"]
    res: dict[str, Any] = {"status": sorted(s), "Lambda": lam}
    u = None
    if all(k in s for k in ("C-7-md", "C-7-md-dt", "C-7-md-h", "C-cont-md")):
        base = lam["md-7"]
        l_dt = s["C-7-md-dt"]["dV_year2"] / s["C-cont-md"]["dV_year2"]
        cont_h = s.get("C-cont-md-h", s["C-cont-md"])
        l_h = s["C-7-md-h"]["dV_year2"] / cont_h["dV_year2"]
        u = max(abs(base - l_dt), abs(base - l_h))
        res["U_Lambda"] = {"U": u, "Lambda_dt": l_dt, "Lambda_h": l_h}
    dec: dict[str, Any] = {}
    for per in ("7", "30", "360"):
        if f"md-{per}" in lam and f"ss-{per}" in lam and u is not None:
            d = lam[f"md-{per}"] - lam[f"ss-{per}"]
            dec[per] = {"difference": d, "supported": bool(abs(d) > 2.0 * u)}
    res["H-C1"] = dec
    # H-C3: back stress changes Λ; U from the 7-day RB 1C dt and mesh variants
    u3 = None
    if all(k in s for k in ("C-7-rb1c", "C-7-rb1c-dt", "C-7-rb1c-h", "C-cont-rb1c")):
        base3 = lam["rb1c-7"]
        l_dt3 = s["C-7-rb1c-dt"]["dV_year2"] / s["C-cont-rb1c"]["dV_year2"]
        cont_h3 = s.get("C-cont-rb1c-h", s["C-cont-rb1c"])
        l_h3 = s["C-7-rb1c-h"]["dV_year2"] / cont_h3["dV_year2"]
        u3 = max(abs(base3 - l_dt3), abs(base3 - l_h3))
        res["U_Lambda_rb"] = {"U": u3, "Lambda_dt": l_dt3, "Lambda_h": l_h3}
    dec3: dict[str, Any] = {}
    for per in ("7", "30", "360"):
        if f"rb1c-{per}" in lam and f"rb1a1-{per}" in lam and u3 is not None:
            d = lam[f"rb1c-{per}"] - lam[f"rb1a1-{per}"]
            dec3[per] = {"difference": d, "supported": bool(abs(d) > 2.0 * u3)}
    res["H-C3"] = dec3
    res["indicators"] = {
        k: {key: v[key] for key in ("eff_tangential_min", "dilatancy_max", "tension_steps")}
        for k, v in s.items()
    }
    res["H-C4"] = _h_c4(s)
    res["integrity"] = {k: {kk: v[kk] for kk in v if kk.startswith("mds_")} for k, v in s.items()}
    res["summaries"] = s
    (out_dir / "c_analysis.json").write_text(
        json.dumps(res, indent=1, default=J._json_default) + "\n", encoding="utf-8"
    )
    print(json.dumps({k: res[k] for k in ("Lambda", "H-C1", "H-C3", "H-C4")}, indent=1))
    if "U_Lambda" in res:
        print(json.dumps(res["U_Lambda"]))
    return res


if __name__ == "__main__":
    if sys.argv[1] == "--analyse":
        analyse(Path(sys.argv[2]))
    elif sys.argv[1] == "--list":
        print(" ".join(CASES))
    else:
        run(sys.argv[1], Path(sys.argv[2]), checkpoint="--checkpoint" in sys.argv[3:])
    _ = np
