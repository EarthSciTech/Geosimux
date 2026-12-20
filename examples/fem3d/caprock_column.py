"""the cyclic caprock column with every level L1 → L3b, and L3k.

Usage::

    python examples/fem3d/caprock_column.py run [KEYS ...] --root build/column
    python examples/fem3d/caprock_column.py mp --out results/caprock_column
    python examples/fem3d/caprock_column.py evaluate --root build/column \\
        --out results/caprock_column

Run keys are ``CASE-LEVEL`` with CASE ∈ {W, I, C} (withdrawal, cold injection, control) and
LEVEL ∈ {L1, L2a, L2b, L3a, L3b, L3k}; ``-fine`` appended gives the refined run
(mesh ×2, time step /2). ``run`` without keys runs all 22 runs; a run whose ``history.csv``
exists is skipped, so the command is resumable. Synthetic materials: a demonstration of the
model, not a prediction for any rock.
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from itertools import pairwise
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "configs" / "fem3d" / "column" / "caprock_column_base.yaml"
LEVELS = ("L1", "L2a", "L2b", "L3a", "L3b", "L3k")
HARDENING = ("L2a", "L2b", "L3a", "L3b")  # the levels tested by H-K1 … H-K3
CASES = ("W", "I", "C")
DAY = 86400.0
T_START = 30 * DAY
RAMP, HOLD, DWELL = 7 * DAY, 60 * DAY, 30 * DAY
PERIOD = 2 * RAMP + HOLD + DWELL  # 104 d
N_CYCLES = 10
T_END = T_START + N_CYCLES * PERIOD  # 1070 d
P0, T0 = 12.0e6, 323.15
FINE_KEYS = ("W-L1-fine", "C-L1-fine", "W-L3a-fine", "C-L3a-fine")
LABEL_THRESHOLD = 0.05


def all_keys() -> list[str]:
    return [f"{c}-{lv}" for c in CASES for lv in LEVELS] + list(FINE_KEYS)


def _trapezoid(low: float, high: float) -> dict[str, Any]:
    return {
        "type": "trapezoid",
        "low": low,
        "high": high,
        "t_ramp_up": RAMP,
        "t_hold": HOLD,
        "t_ramp_down": RAMP,
        "t_dwell": DWELL,
        "n_cycles": N_CYCLES,
        "t_start": T_START,
    }


def overrides_for(key: str, base: dict[str, Any]) -> dict[str, Any]:
    """Configuration overrides of one run."""
    parts = key.split("-")
    case, level, fine = parts[0], parts[1], len(parts) > 2 and parts[2] == "fine"
    if case not in CASES or level not in LEVELS:
        raise ValueError(f"unknown run key {key!r}")
    material = f"../../materials/synthetic_caprock_{level}.yaml"
    layers = [dict(lay, material=material) for lay in base["layers"]]
    conds = [c for c in base["conditions"] if c["boundary"] != "bottom" or c["type"] == "roller"]
    p_base: Any = P0
    t_base: Any = T0
    if case == "W":
        p_base = _trapezoid(P0, 6.0e6)
    elif case == "I":
        p_base = _trapezoid(P0, 18.0e6)
        t_base = _trapezoid(T0, T0 - 15.0)
    conds += [
        {"boundary": "bottom", "type": "pressure", "value": p_base},
        {"boundary": "bottom", "type": "temperature", "value": t_base},
    ]
    out: dict[str, Any] = {"layers": layers, "conditions": conds, "name": f"caprock_column_{key}"}
    tconf = dict(base["time"], t_end=T_END)
    if fine:
        geo = dict(base["geometry"])
        geo["cells"] = [1, 1, 2 * int(geo["cells"][2])]
        out["geometry"] = geo
        tconf["dt_max"] = 0.5 * float(tconf["dt_max"])
        tconf["dt_after_breakpoint"] = 0.5 * float(tconf["dt_after_breakpoint"])
    out["time"] = tconf
    return out


def run(keys: list[str], root: Path) -> None:
    from geosimux.config.loader import read_yaml
    from geosimux.driver.fem3d import run_case

    base = read_yaml(BASE)
    for key in keys or all_keys():
        out = root / key
        if (out / "history.csv").exists():
            print(f"{key}: done, skipped", flush=True)
            continue
        start = time.perf_counter()
        manifest = run_case(BASE, out, overrides=overrides_for(key, base))
        extra = manifest.get("extra", {})
        print(
            f"{key}: {extra.get('accepted_steps')} accepted, {extra.get('rejected_steps')} "
            f"rejected, {time.perf_counter() - start:.0f} s",
            flush=True,
        )


# ----------------------------------------------------------------------------- evaluation
def read_history(run_dir: Path) -> dict[str, np.ndarray]:
    with open(run_dir / "history.csv", newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    return {
        k: np.array([float(r[k]) if r[k] not in ("", "nan") else np.nan for r in rows])
        for k in rows[0]
    }


def windows(k: int) -> dict[str, tuple[float, float]]:
    """Cycle, hold and dwell windows of cycle k = 1 … N."""
    t_k = T_START + (k - 1) * PERIOD
    return {
        "cycle": (t_k, t_k + PERIOD),
        "hold": (t_k + RAMP, t_k + RAMP + HOLD),
        "dwell": (t_k + 2 * RAMP + HOLD, t_k + PERIOD),
    }


def _at(h: dict[str, np.ndarray], name: str, t: float) -> float:
    return float(np.interp(t, h["t[s]"], h[name]))


def per_cycle(h: dict[str, np.ndarray]) -> list[dict[str, float]]:
    """κ = −ε̄^cr_zz increments per window, and end-of-cycle hardening (base zone)."""
    kappa = {"t[s]": h["t[s]"], "kappa": -h["eps_cr_zz_base"]}
    if "eps_ref_zz_base" in h:  # frozen-state reference
        kappa["kappa_ref"] = -h["eps_ref_zz_base"]
    rows = []
    for k in range(1, N_CYCLES + 1):
        row: dict[str, float] = {"cycle": float(k)}
        for name, (a, b) in windows(k).items():
            row[f"dkappa_{name}"] = _at(kappa, "kappa", b) - _at(kappa, "kappa", a)
            if "kappa_ref" in kappa:
                row[f"dkappa_ref_{name}"] = _at(kappa, "kappa_ref", b) - _at(kappa, "kappa_ref", a)
        t_end = windows(k)["cycle"][1]
        row["R_end_Pa"] = _at(h, "mean_R_st_Pa_base", t_end)
        row["r_end"] = _at(h, "r_base", t_end)
        row["X_end_Pa"] = _at(h, "X_vm_base_Pa", t_end)
        rows.append(row)
    return rows


def label(m: np.ndarray) -> str:
    """over cycles 2 … N."""
    tail = np.asarray(m[1:])
    if not np.all(np.isfinite(tail)):
        return "undefined"
    if np.all(tail <= 1.0 - LABEL_THRESHOLD):
        return "suppression"
    if np.all(np.abs(tail - 1.0) < LABEL_THRESHOLD):
        return "no memory"
    if np.all(tail >= 1.0 + LABEL_THRESHOLD):
        return "enhancement"
    return "mixed"


def measures(
    cyc: dict[str, list[dict[str, float]]], case: str, suffix: str = ""
) -> dict[str, dict[str, Any]]:
    """c_k, d_k, M_k, mechanism increments and labels for one loading case."""

    def series(key: str, q: str) -> np.ndarray:
        return np.array([r[q] for r in cyc[key]])

    def induced(level: str) -> np.ndarray:
        return series(f"{case}-{level}{suffix}", "dkappa_cycle") - series(
            f"C-{level}{suffix}", "dkappa_cycle"
        )

    background_1 = series(f"C-L1{suffix}", "dkappa_cycle")[0]
    c_l1 = induced("L1")
    out: dict[str, dict[str, Any]] = {}
    for level in LEVELS:
        run, ctl = f"{case}-{level}{suffix}", f"C-{level}{suffix}"
        if run not in cyc or ctl not in cyc:
            continue
        c = induced(level)
        d = (c - c_l1) / np.abs(c_l1)
        defined = min(abs(c[0]), abs(c_l1[0])) > 0.01 * abs(background_1)
        m = (c / c[0]) / (c_l1 / c_l1[0]) if defined else np.full_like(c, np.nan)
        entry: dict[str, Any] = {
            "c_k": c.tolist(),
            "d_k": d.tolist(),
            "M_k": m.tolist(),
            "label": label(m) if defined else "undefined",
            "dkappa_hold": series(run, "dkappa_hold").tolist(),
            "dkappa_dwell": series(run, "dkappa_dwell").tolist(),
            "dkappa_cycle": series(run, "dkappa_cycle").tolist(),
            "dkappa_cycle_control": series(ctl, "dkappa_cycle").tolist(),
        }
        for q, name in (("R_end_Pa", "dR_k_Pa"), ("r_end", "dr_k"), ("X_end_Pa", "dX_k_Pa")):
            entry[name] = (series(run, q) - series(ctl, q)).tolist()
        if "dkappa_ref_cycle" in cyc[run][0] and "dkappa_ref_cycle" in cyc[ctl][0]:
            entry.update(
                decomposition(
                    c, series(run, "dkappa_ref_cycle") - series(ctl, "dkappa_ref_cycle"), c_l1, m
                )
            )
        out[level] = entry
    return out


def decomposition(
    c: np.ndarray, c_ref: np.ndarray, c_l1: np.ndarray, m: np.ndarray
) -> dict[str, Any]:
    """K_k, M^c_k, M^s_k and the identity check M_k = M^c_k · M^s_k."""
    k_fac = c / c_ref
    m_c = k_fac / k_fac[0]
    m_s = (c_ref / c_ref[0]) / (c_l1 / c_l1[0])
    ident = float(np.nanmax(np.abs(m_c * m_s - m))) if np.all(np.isfinite(m)) else float("nan")
    return {
        "c_ref_k": c_ref.tolist(),
        "K_k": k_fac.tolist(),
        "Mc_k": m_c.tolist(),
        "Ms_k": m_s.tolist(),
        "label_Mc": label(m_c),
        "label_Ms": label(m_s),
        "identity_error": ident,
    }


def hypotheses(res: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """for case W."""
    c_l1 = np.asarray(res["L1"]["c_k"])
    ratio = float(c_l1[-1] / c_l1[1])
    dwell = {lv: np.asarray(res[lv]["dkappa_dwell"])[1:] for lv in res}
    h4_kin = all(np.all(dwell[lv] < 0.0) for lv in ("L3a", "L3b") if lv in dwell)
    h4_iso = all(np.all(dwell[lv] >= 0.0) for lv in ("L1", "L2a", "L2b") if lv in dwell)
    return {
        "H-C1": {
            "c10_over_c2_L1": ratio,
            "supported": bool(abs(ratio - 1.0) > LABEL_THRESHOLD and ratio < 1.0),
        },
        "H-C2": {"label_L2b": res.get("L2b", {}).get("label"), "supported": None},
        "H-C3": {"label_L2a": res.get("L2a", {}).get("label"), "supported": None},
        "H-C4": {
            "reverse_dwell_L3": h4_kin,
            "no_reverse_dwell_L1_L2": h4_iso,
            "supported": bool(h4_kin and h4_iso),
        },
    }


def _dwell_reverse(entry: dict[str, Any]) -> bool:
    return bool(np.all(np.asarray(entry["dkappa_dwell"])[1:] < 0.0))


def checks_33(
    root: Path,
    cyc: dict[str, list[dict[str, float]]],
    w: dict[str, dict[str, Any]],
    reference_root: Path | None = None,
) -> dict[str, Any]:
    """Verification MP-K0, MP-K2, MP-K3 and hypotheses H-K1 … H-K3, H-R2 … H-R4."""
    out: dict[str, Any] = {}
    errs, kdev = [], []
    for key in ("W-L1", "C-L1"):
        if (root / key / "history.csv").exists():
            h = read_history(root / key)
            if "eps_ref_zz_base" in h:
                kap = -h["eps_cr_zz_base"]
                errs.append(
                    float(np.max(np.abs(-h["eps_ref_zz_base"] - kap)) / np.max(np.abs(kap)))
                )
    if "K_k" in w.get("L1", {}):
        kdev.append(float(np.max(np.abs(np.asarray(w["L1"]["K_k"]) - 1.0))))
    if errs:
        out["MP-K0"] = {
            "kappa_ref_vs_kappa_L1": max(errs),
            "K_L1_minus_1": max(kdev) if kdev else None,
            "passed": bool(max(errs) <= 1e-8 and (not kdev or max(kdev) <= 1e-6)),
        }
    ident = [w[lv]["identity_error"] for lv in w if "identity_error" in w[lv]]
    if ident:
        out["MP-K2"] = {"max_identity_error": max(ident), "passed": bool(max(ident) <= 1e-12)}
    if reference_root is not None:
        diffs: dict[str, Any] = {}
        for key in ("W-L1", "C-L1", "W-L3a", "C-L3a"):
            a_p, b_p = root / key / "history.csv", reference_root / key / "history.csv"
            if not (a_p.exists() and b_p.exists()):
                continue
            a, b = read_history(root / key), read_history(reference_root / key)
            if a["t[s]"].size != b["t[s]"].size:
                diffs[key] = {"rows": [int(a["t[s]"].size), int(b["t[s]"].size)], "max": np.inf}
                continue
            worst, col = 0.0, ""
            for name in b:
                if name not in a or not np.all(np.isfinite(b[name])):
                    continue
                rng = float(np.ptp(b[name])) or max(float(np.max(np.abs(b[name]))), 1e-300)
                d = float(np.max(np.abs(a[name] - b[name]))) / rng
                if d > worst:
                    worst, col = d, name
            diffs[key] = {"max": worst, "column": col}
        if diffs:
            out["MP-K3"] = diffs | {"passed": bool(all(v["max"] <= 1e-12 for v in diffs.values()))}
    have = [lv for lv in HARDENING if "Mc_k" in w.get(lv, {})]
    if len(have) == len(HARDENING):
        mc = {lv: np.asarray(w[lv]["Mc_k"]) for lv in HARDENING}
        ms = {lv: np.asarray(w[lv]["Ms_k"]) for lv in HARDENING}
        out["H-K1"] = {
            "Ms_10": {lv: float(ms[lv][-1]) for lv in HARDENING},
            "max_Mc": {lv: float(np.max(mc[lv])) for lv in HARDENING},
            "supported": bool(
                all(ms[lv][-1] >= 1.0 + LABEL_THRESHOLD for lv in HARDENING)
                and all(np.all(mc[lv] < 1.0 + LABEL_THRESHOLD) for lv in HARDENING)
            ),
        }
        out["H-K2"] = {
            "labels_Mc": {lv: w[lv]["label_Mc"] for lv in HARDENING},
            "supported": bool(
                w["L2b"]["label_Mc"] == "suppression"
                and w["L3b"]["label_Mc"] == "suppression"
                and np.all(mc["L2a"][1:] < 1.0)
                and np.all(mc["L3a"][1:] < 1.0)
            ),
        }
        out["H-K3"] = {
            "Mc_10": {lv: float(mc[lv][-1]) for lv in HARDENING},
            "supported": bool(mc["L2b"][-1] < mc["L2a"][-1] and mc["L3b"][-1] < mc["L3a"][-1]),
        }
    if "L3k" in w:
        out["H-R2"] = {
            "dkappa_dwell_L3k": w["L3k"]["dkappa_dwell"],
            "supported": _dwell_reverse(w["L3k"]),
        }
    if (root / "C-L3k" / "history.csv").exists():
        kap = -read_history(root / "C-L3k")["eps_cr_zz_base"]
        worst = float(np.min(np.diff(kap)))
        out["H-R3"] = {"min_dkappa_between_records": worst, "supported": bool(worst >= -1e-12)}
    iso = [lv for lv in ("L1", "L2a", "L2b") if lv in w]
    if iso:
        out["H-R4"] = {
            "min_dwell": {lv: float(np.min(np.asarray(w[lv]["dkappa_dwell"])[1:])) for lv in iso},
            "supported": bool(
                all(np.all(np.asarray(w[lv]["dkappa_dwell"])[1:] >= 0.0) for lv in iso)
            ),
        }
    return out


def evaluate(root: Path, out: Path, reference_root: Path | None = None) -> dict[str, Any]:
    out.mkdir(parents=True, exist_ok=True)
    cyc = {
        key: per_cycle(read_history(root / key))
        for key in all_keys()
        if (root / key / "history.csv").exists()
    }
    report: dict[str, Any] = {"runs": sorted(cyc)}
    for case in ("W", "I"):
        if f"{case}-L1" in cyc and "C-L1" in cyc:  # a case may not have been run
            report[case] = measures(cyc, case)
    w = report["W"]
    hyp = hypotheses(w)
    hyp["H-C2"]["supported"] = w.get("L2b", {}).get("label") == "suppression"
    hyp["H-C3"]["supported"] = w.get("L2a", {}).get("label") == "no memory"
    report["hypotheses_W"] = hyp
    report["docs33"] = checks_33(root, cyc, w, reference_root)
    if all(k in cyc for k in FINE_KEYS):
        fine = measures(cyc, "W", "-fine")
        base = w
        u_m = float(np.nanmax(np.abs(np.subtract(fine["L3a"]["M_k"], base["L3a"]["M_k"]))))
        u_d = float(np.nanmax(np.abs(np.subtract(fine["L3a"]["d_k"], base["L3a"]["d_k"]))))
        report["numerical_uncertainty"] = {
            "u_M": u_m,
            "u_d": u_d,
            "label_L3a_base": base["L3a"]["label"],
            "label_L3a_fine": fine["L3a"]["label"],
            "robust": base["L3a"]["label"] == fine["L3a"]["label"],
            "c_k_L1_fine": fine["L1"]["c_k"],
            "c_k_L1_base": base["L1"]["c_k"],
        }
        if "Mc_k" in fine["L3a"] and "Mc_k" in base["L3a"]:
            nu = report["numerical_uncertainty"]
            for q in ("Mc_k", "Ms_k", "K_k"):
                nu[f"u_{q[:-2]}"] = float(
                    np.nanmax(np.abs(np.subtract(fine["L3a"][q], base["L3a"][q])))
                )
            nu["label_Mc_L3a_fine"] = fine["L3a"]["label_Mc"]
            nu["label_Ms_L3a_fine"] = fine["L3a"]["label_Ms"]
    (out / "labels.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    with open(out / "cycles.csv", "w", newline="", encoding="utf-8") as fh:
        fields = ["run", *cyc[next(iter(cyc))][0].keys()]
        wr = csv.DictWriter(fh, fieldnames=fields)
        wr.writeheader()
        for key, rows in cyc.items():
            for row in rows:
                wr.writerow({"run": key, **row})
    _figure(root, cyc, report, out)
    if "W" in report and "Mc_k" in report["W"].get("L1", {}):
        _figure_33(report, out)
    return report


def _figure_33(report: dict[str, Any], out: Path) -> None:
    """Constitutive and structural memory and the L3k dwell increments."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    w = report["W"]
    k = np.arange(1, N_CYCLES + 1)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    for level, e in w.items():
        axes[0].plot(k, e["Mc_k"], "o-", label=level)
        axes[1].plot(k, e["Ms_k"], "o-", label=level)
    for ax, name in ((axes[0], "M^c_k (constitutive)"), (axes[1], "M^s_k (structural)")):
        ax.axhspan(0.95, 1.05, color="0.9")
        ax.set(xlabel="cycle k", ylabel=name, yscale="log", title=f"W: {name}")
        ax.legend(fontsize=8)
    if "L3k" in w:
        vals = np.asarray(w["L3k"]["dkappa_dwell"]) * 1e6
        axes[2].bar(k, vals, 0.6, color=np.where(vals < 0.0, "tab:red", "tab:blue"))
        axes[2].axhline(0.0, color="k", lw=0.8)
        axes[2].set_yscale("symlog", linthresh=0.1)
        axes[2].set(
            xlabel="cycle k",
            ylabel="Δκ over the dwell [1e-6] (symlog)",
            title="W-L3k: creep over each dwell (red: reverse)",
        )
    fig.tight_layout()
    fig.savefig(out / "memory_decomposition.png", dpi=120)
    plt.close(fig)


def _figure(
    root: Path, cyc: dict[str, list[dict[str, float]]], report: dict[str, Any], out: Path
) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    for level in LEVELS:
        key = f"W-{level}"
        if (root / key / "history.csv").exists():
            h = read_history(root / key)
            axes[0].plot(h["t[s]"] / DAY, -h["eps_cr_zz_base"] * 1e3, label=level)
        if level in report["W"]:
            k = np.arange(1, N_CYCLES + 1)
            axes[1].plot(k, np.asarray(report["W"][level]["c_k"]) * 1e6, "o-", label=level)
            axes[2].plot(k, report["W"][level]["M_k"], "o-", label=level)
    axes[0].set(xlabel="t [d]", ylabel="κ base zone [1e-3]", title="W: vertical creep compaction")
    axes[1].set(xlabel="cycle k", ylabel="c_k [1e-6]", title="W: cycle-induced creep")
    axes[2].axhspan(0.95, 1.05, color="0.9")
    axes[2].set(xlabel="cycle k", ylabel="M_k", title="W: memory relative to L1")
    for ax in axes:
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "caprock_column.png", dpi=120)
    plt.close(fig)


# ----------------------------------------------------------------------------- material point
def mp_stress_path(t: float, cycled: bool) -> tuple[float, float]:
    """σ′_h, σ′_v [Pa] (tension positive)."""
    from geosimux.loading.waveforms import TrapezoidalCycle

    w = TrapezoidalCycle(0.0, 1.0, RAMP, HOLD, RAMP, DWELL, N_CYCLES, T_START).value(t)
    w = w if cycled else 0.0
    return -14.4e6 - 1.92e6 * w, -20.4e6 - 4.80e6 * w


def mp_grid() -> np.ndarray:
    """Identical grid in every cycle: 7 steps per ramp, 60 per hold, 30 per dwell."""
    pieces = [np.linspace(0.0, T_START, 31)[:-1]]
    for k in range(N_CYCLES):
        t_k = T_START + k * PERIOD
        edges = [t_k, t_k + RAMP, t_k + RAMP + HOLD, t_k + 2 * RAMP + HOLD, t_k + PERIOD]
        for (a, b), n in zip(pairwise(edges), (7, 60, 7, 30), strict=True):
            pieces.append(np.linspace(a, b, n + 1)[:-1])
    pieces.append(np.array([T_END]))
    return np.concatenate(pieces)


def mp(out: Path) -> dict[str, Any]:
    """Material-point companion: pure constitutive memory."""
    from geosimux.config.loader import load_material
    from geosimux.constitutive.registry import build_model
    from geosimux.core.tensors import COMPONENTS
    from geosimux.driver.material_point import MaterialPointDriver
    from geosimux.loading.waveforms import Constant, Waveform

    class Path_(Waveform):
        def __init__(self, comp: int, cycled: bool) -> None:
            self.comp, self.cycled = comp, cycled

        def value(self, t: float) -> float:
            return mp_stress_path(t, self.cycled)[self.comp]

        def breakpoints(self) -> tuple[float, ...]:
            return ()

    out.mkdir(parents=True, exist_ok=True)
    grid = mp_grid()
    cyc: dict[str, list[dict[str, float]]] = {}
    for level in LEVELS:
        mat = load_material(ROOT / "configs" / "materials" / f"synthetic_caprock_{level}.yaml")
        for case, cycled in (("W", True), ("C", False)):
            model = build_model(mat)
            control = dict.fromkeys(COMPONENTS, "stress")
            channels: dict[str, Waveform] = {
                f"stress.{c}": Constant(0.0) for c in ("xy", "xz", "yz")
            }
            for c in ("xx", "yy", "zz"):
                channels[f"stress.{c}"] = Path_(1 if c == "zz" else 0, cycled)
            driver = MaterialPointDriver(model, control, channels, reference_temperature=float(T0))
            driver.initialise(0.0)
            for a, b in pairwise(grid):
                outcome = driver.try_step(float(a), float(b))
                if not outcome.converged:
                    raise RuntimeError(f"MP {level} {case}: step [{a}, {b}] failed")
                driver.commit(float(b))
            res = driver.result
            t = res.array("time")
            eps_cr = res.array("eps_cr")[:, 2, 2]
            h = {"t[s]": t, "eps_cr_zz_base": eps_cr}
            st = res.state
            for name, key in (("mean_R_st_Pa_base", "R_st"), ("r_base", "r")):
                h[name] = np.array([float(s.get(key, 0.0)) for s in st])
            h["X_vm_base_Pa"] = np.array(
                [
                    float(np.sqrt(1.5 * np.sum(np.asarray(s["X"]) ** 2))) if "X" in s else 0.0
                    for s in st
                ]
            )
            cyc[f"{case}-{level}"] = per_cycle(h)
    c_l1 = [r["dkappa_cycle"] for r in cyc["W-L1"]]
    spread = (max(c_l1) - min(c_l1)) / abs(np.mean(c_l1))
    w = measures(cyc, "W")
    report: dict[str, Any] = {
        "MP-C0": {"L1_per_cycle_spread": spread, "passed": bool(spread <= 1e-9)},
        "W": w,
    }
    if "L3k" in w:
        report["H-R1"] = {
            "dkappa_dwell_L3k": w["L3k"]["dkappa_dwell"],
            "supported": _dwell_reverse(w["L3k"]),
        }
    (out / "mp_labels.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("keys", nargs="*")
    r.add_argument("--root", type=Path, default=ROOT / "build" / "column")
    m = sub.add_parser("mp")
    m.add_argument("--out", type=Path, default=ROOT / "reports" / "caprock_column")
    e = sub.add_parser("evaluate")
    e.add_argument("--root", type=Path, default=ROOT / "build" / "column")
    e.add_argument("--out", type=Path, default=ROOT / "reports" / "caprock_column")
    e.add_argument("--reference-root", type=Path, default=None, help=" records for MP-K3")
    args = ap.parse_args()
    if args.cmd == "run":
        run(args.keys, args.root)
    elif args.cmd == "mp":
        rep = mp(args.out)
        print(json.dumps({"MP-C0": rep["MP-C0"], **{k: v["label"] for k, v in rep["W"].items()}}))
        if "H-R1" in rep:
            print(json.dumps({"H-R1": rep["H-R1"]}, default=float))
    else:
        rep = evaluate(args.root, args.out, args.reference_root)
        print(json.dumps(rep.get("hypotheses_W", {}), indent=1))
        print(json.dumps(rep.get("docs33", {}), indent=1, default=float))


if __name__ == "__main__":
    main()
