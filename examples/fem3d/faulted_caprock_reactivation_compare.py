"""Compare Example 6 runs (reactivating fault; caprock L0, L1, L2a): per-cycle table and figure.

Usage::

    geosimux-thm configs/fem3d/faulted_caprock_reactivation_L0.yaml  --out build/ex6_L0
    geosimux-thm configs/fem3d/faulted_caprock_reactivation_L1.yaml  --out build/ex6_L1
    geosimux-thm configs/fem3d/faulted_caprock_reactivation_L2a.yaml --out build/ex6_L2a
    python examples/fem3d/faulted_caprock_reactivation_compare.py \
        L0=build/ex6_L0 L1=build/ex6_L1 L2a=build/ex6_L2a --out build/ex6_compare

Reads ``history.csv`` of each run and writes ``cycles.csv`` (per pressurisation cycle, the
Example 5 columns plus the slip increments at the caprock and reservoir probe nodes of the
fault) and ``faulted_caprock_reactivation.png``. Synthetic materials: a
demonstration of coupled behaviour, not a site prediction.
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from faulted_caprock_compare import CYCLE, per_cycle, read_history

# categorical slots 1–3 of the validated palette; L1 and L2a keep their Example 5 colours
COLORS = {"L1": "#2a78d6", "L2a": "#eb6834", "L0": "#1baf7a"}
POINTS = (("caprock", "slip_fault_caprock_m"), ("reservoir", "slip_fault_reservoir_m"))


def per_cycle_points(h: dict[str, np.ndarray]) -> list[dict[str, float]]:
    """Slip increment per cycle at the two probe nodes of the fault."""
    t = h["t[s]"]
    rows = []
    for c in range(round(t[-1] / CYCLE)):
        end = np.where((t > c * CYCLE) & (t <= (c + 1) * CYCLE + 1e-6))[0][-1]
        start = np.where(t <= c * CYCLE + 1e-6)[0][-1]
        row: dict[str, float] = {}
        for label, key in POINTS:
            if key in h:
                row[f"slip_increment_{label}_node_m"] = float(h[key][end] - h[key][start])
        rows.append(row)
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("runs", nargs="+", help="LABEL=run_directory, e.g. L1=build/ex6_L1")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    runs = {}
    for spec in args.runs:
        label, _, path = spec.partition("=")
        runs[label] = read_history(Path(path))

    rows = []
    for name, h in runs.items():
        for r, rp in zip(per_cycle(h), per_cycle_points(h), strict=True):
            rows.append({"caprock": name, **r, **rp})
    with open(args.out / "cycles.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print({k: (f"{v:.4g}" if isinstance(v, float) else v) for k, v in r.items()})

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    panels = [
        ("fault_max_slip_m", 1e3, "max cumulative\nslip on the fault [mm]"),
        ("slip_fault_caprock_m", 1e3, "cumulative slip,\ncaprock node [mm]"),
        ("slip_fault_reservoir_m", 1e3, "cumulative slip,\nreservoir node [mm]"),
        ("fault_fraction_slip", 1.0, "fraction of fault\nnodes slipping [–]"),
        ("p_fault_caprock_Pa", 1e-6, "fault pressure,\ncaprock point [MPa]"),
        ("top_uz_m", 1e3, "mean top\ndisplacement u_z [mm]"),
    ]
    panels = [p for p in panels if all(p[0] in h for h in runs.values())]
    ink, muted, grid = "#2b2b2a", "#6b6a64", "#e4e3de"
    fig, axes = plt.subplots(len(panels), 1, figsize=(7.5, 1.8 * len(panels) + 1.0), sharex=True)
    fig.patch.set_facecolor("#fcfcfb")
    for ax, (key, scale, label) in zip(axes, panels, strict=True):
        ax.set_facecolor("#fcfcfb")
        for name, h in runs.items():
            t = h["t[s]"] / 86400.0
            ax.plot(t, h[key] * scale, color=COLORS.get(name, ink), lw=1.8, label=f"caprock {name}")
        ax.set_ylabel(label, color=muted, fontsize=8)
        ax.grid(True, color=grid, lw=0.6)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(grid)
        ax.tick_params(colors=muted, labelsize=8)
    axes[0].legend(frameon=False, fontsize=8, loc="upper left")
    axes[-1].set_xlabel("time [days]", color=muted, fontsize=8)
    fig.suptitle(
        "Example 6 (synthetic): critically stressed fault, closed reservoir, 4 cycles of +7 MPa",
        color=ink,
        fontsize=10,
    )
    fig.align_ylabels(axes)
    fig.tight_layout()
    fig.savefig(args.out / "faulted_caprock_reactivation.png", dpi=150)
    print("wrote", args.out / "faulted_caprock_reactivation.png")


if __name__ == "__main__":
    main()
