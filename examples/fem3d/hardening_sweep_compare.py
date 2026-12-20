"""Evaluate the hardening sweep: recovery time × loading sign, with controls.

Usage (run directories of the Example 7 runs and of ``configs/fem3d/sweep/*.yaml``)::

    python examples/fem3d/hardening_sweep_compare.py \\
        inj_L1=… inj_L2a_60=… inj_L2a_365=… inj_L2a_nr=… \\
        wd_L1=… wd_L2a_60=… wd_L2a_365=… wd_L2a_nr=… \\
        ctl_L1=… ctl_L2a_60=… ctl_L2a_365=… ctl_L2a_nr=… --out build/sweep

Writes ``cells.json`` (per cell: c_k, ΔR_k, e_k and the label of the rule),
``cycles.csv`` and ``hardening_sweep.png``. Synthetic: a demonstration, not a site prediction.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from faulted_caprock_compare import read_history
from faulted_caprock_dwell_compare import per_cycle

TAUS = ("60", "365", "nr")
TAU_LABEL = {"60": "τ_R = 60 d", "365": "τ_R = 365 d", "nr": "no recovery"}


def label(e: list[float], dR: list[float]) -> str:
    """over cycles 2 … 6."""
    e_, d_ = np.asarray(e), np.asarray(dR)
    if np.all(e_ <= -0.05) and np.all(d_ > 0.0):
        return "effect"
    if np.all(np.abs(e_) < 0.05):
        return "no effect"
    if np.all(e_ >= 0.05):
        return "opposite effect"
    return "mixed"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("runs", nargs="+", help="KEY=run_directory")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    cyc: dict[str, list[dict[str, float]]] = {}
    for spec in args.runs:
        key, _, path = spec.partition("=")
        cyc[key] = per_cycle(read_history(Path(path)))

    def series(key: str, q: str) -> np.ndarray:
        return np.array([r[q] for r in cyc[key]])

    def induced(run: str, ctl: str) -> np.ndarray:
        q = "mean_creep_strain_increment"
        return series(run, q) - series(ctl, q)

    background = series("ctl_L1", "mean_creep_strain_increment")
    cells: dict[str, dict[str, object]] = {}
    for sign in ("inj", "wd"):
        c_l1 = induced(f"{sign}_L1", "ctl_L1")
        cells[f"{sign}_L1"] = {"c_k": c_l1.tolist()}
        for tau in TAUS:
            run, ctl = f"{sign}_L2a_{tau}", f"ctl_L2a_{tau}"
            if run not in cyc or ctl not in cyc:
                continue
            c = induced(run, ctl)
            dR = series(run, "R_end_MPa") - series(ctl, "R_end_MPa")
            e = (c - c_l1) / background
            cells[run] = {
                "c_k": c.tolist(),
                "dR_k_MPa": dR.tolist(),
                "e_k": e.tolist(),
                "R_end_cycled_MPa": series(run, "R_end_MPa").tolist(),
                "R_end_control_MPa": series(ctl, "R_end_MPa").tolist(),
                "slip_increment_m": series(run, "slip_increment_max_m").tolist(),
                "label": label(e[1:].tolist(), dR[1:].tolist()),
            }
    (args.out / "cells.json").write_text(json.dumps(cells, indent=1), encoding="utf-8")
    with open(args.out / "cycles.csv", "w", newline="", encoding="utf-8") as fh:
        first = next(iter(cyc.values()))[0]
        w = csv.DictWriter(fh, fieldnames=["run", *first])
        w.writeheader()
        for key, rows in cyc.items():
            for r in rows:
                w.writerow({"run": key, **r})
    for k, v in cells.items():
        if "label" in v:
            print(
                k,
                v["label"],
                "e_k",
                [f"{x:+.3f}" for x in v["e_k"]],
                "dR",
                [f"{x:+.3f}" for x in v["dR_k_MPa"]],
            )
        else:
            print(k, "c_k", [f"{x:+.2e}" for x in v["c_k"]])

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = {"60": "#2a78d6", "365": "#eb6834", "nr": "#1baf7a"}
    ink, muted, grid = "#2b2b2a", "#6b6a64", "#e4e3de"
    fig, axes = plt.subplots(2, 2, figsize=(9.0, 6.4), sharex=True)
    fig.patch.set_facecolor("#fcfcfb")
    k = np.arange(1, 7)
    for col, sign in enumerate(("inj", "wd")):
        ax_e, ax_r = axes[0, col], axes[1, col]
        for tau in TAUS:
            key = f"{sign}_L2a_{tau}"
            if key not in cells:
                continue
            ax_e.plot(k, cells[key]["e_k"], "o-", color=colors[tau], lw=1.6, label=TAU_LABEL[tau])
            ax_r.plot(k, cells[key]["dR_k_MPa"], "o-", color=colors[tau], lw=1.6)
        ax_e.axhspan(-0.05, 0.05, color=grid, alpha=0.6, lw=0)
        ax_e.axhline(0.0, color=muted, lw=0.8)
        ax_r.axhline(0.0, color=muted, lw=0.8)
        ax_e.set_title(
            "injection (+7 MPa)" if sign == "inj" else "withdrawal (−7 MPa)", color=ink, fontsize=9
        )
        ax_r.set_xlabel("cycle", color=muted, fontsize=8)
        for ax in (ax_e, ax_r):
            ax.set_facecolor("#fcfcfb")
            ax.grid(True, color=grid, lw=0.6)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
            ax.tick_params(colors=muted, labelsize=8)
    axes[0, 0].set_ylabel(
        "effect e_k\n(L2a − L1 cycle-induced creep,\n/ L1 background)", color=muted, fontsize=8
    )
    axes[1, 0].set_ylabel("cycle-induced hardness\nΔR_k [MPa]", color=muted, fontsize=8)
    axes[0, 0].legend(frameon=False, fontsize=8)
    fig.suptitle(
        "Hardening sweep (synthetic): grey band = no effect (|e_k| < 0.05)", color=ink, fontsize=10
    )
    fig.tight_layout()
    fig.savefig(args.out / "hardening_sweep.png", dpi=150)
    print("wrote", args.out / "hardening_sweep.png")


if __name__ == "__main__":
    main()
