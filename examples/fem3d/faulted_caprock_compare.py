"""Compare Example 5 runs (faulted caprock, L1 vs L2a caprock): per-cycle table and figure.

Usage::

    geosimux-thm configs/fem3d/faulted_caprock_L1.yaml  --out build/faulted_caprock_L1
    geosimux-thm configs/fem3d/faulted_caprock_L2a.yaml --out build/faulted_caprock_L2a
    python examples/fem3d/faulted_caprock_compare.py \
        build/faulted_caprock_L1 build/faulted_caprock_L2a --out build/faulted_caprock_compare

Reads ``history.csv`` of both runs (per-fault columns written by ``io/thm_output.py``) and
writes ``cycles.csv`` (per pressurisation cycle) and ``faulted_caprock_compare.png``.
Synthetic materials: a demonstration of coupled behaviour, not a site prediction.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

CYCLE = 20 * 86400.0  # cycle length of the case files [s]
COLORS = {"L1": "#2a78d6", "L2a": "#eb6834"}  # categorical slots 1–2 (validated palette)


def read_history(run: Path) -> dict[str, np.ndarray]:
    with open(run / "history.csv", newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    keys = rows[0].keys()
    return {
        k: np.array([float(r[k]) if r[k] not in ("", "nan") else np.nan for r in rows])
        for k in keys
    }


def per_cycle(h: dict[str, np.ndarray], fault: str = "fault") -> list[dict[str, float]]:
    t = h["t[s]"]
    out = []
    n_cycles = round(t[-1] / CYCLE)
    for c in range(n_cycles):
        sel = (t > c * CYCLE) & (t <= (c + 1) * CYCLE + 1e-6)
        end = np.where(sel)[0][-1]
        start = np.where(t <= c * CYCLE + 1e-6)[0][-1]
        out.append(
            {
                "cycle": c + 1,
                "slip_increment_m": float(
                    h[f"{fault}_max_slip_m"][end] - h[f"{fault}_max_slip_m"][start]
                ),
                "max_fraction_slipping": float(np.nanmax(h[f"{fault}_fraction_slip"][sel])),
                "max_slip_tendency": float(np.nanmax(h[f"{fault}_max_slip_tendency"][sel])),
                "max_transmissivity_m3": float(np.nanmax(h[f"{fault}_max_transmissivity_m3"][sel])),
                "peak_p_fault_caprock_MPa": float(np.nanmax(h["p_fault_caprock_Pa"][sel]) / 1e6),
                "end_p_fault_caprock_MPa": float(h["p_fault_caprock_Pa"][end] / 1e6),
                "max_opening_m": float(np.nanmax(h[f"{fault}_max_opening_m"][sel])),
                "min_sigma_n_eff_MPa": float(
                    np.nanmin(h[f"{fault}_min_sigma_n_eff_Pa"][sel]) / 1e6
                ),
                "end_top_uz_mm": float(h["top_uz_m"][end] * 1e3),
            }
        )
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("run_l1", type=Path)
    ap.add_argument("run_l2a", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    runs = {"L1": read_history(args.run_l1), "L2a": read_history(args.run_l2a)}

    rows = []
    for name, h in runs.items():
        for r in per_cycle(h):
            rows.append({"caprock": name, **r})
    with open(args.out / "cycles.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print({k: (f"{v:.4g}" if isinstance(v, float) else v) for k, v in r.items()})

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    slipped = any(np.nanmax(h["fault_max_slip_m"]) > 0.0 for h in runs.values())
    panels = [
        ("p_fault_caprock_Pa", 1e-6, "fault pressure,\ncaprock point [MPa]"),
        ("fault_min_sigma_n_eff_Pa", 1e-6, "min σ′_N on\nthe fault [MPa]"),
        ("fault_max_transmissivity_m3", 1e12, "max fault\ntransmissivity [10⁻¹² m³]"),
        ("top_uz_m", 1e3, "mean top\ndisplacement u_z [mm]"),
    ]
    if slipped:  # slip panels only when something slipped (else the table says 0)
        panels.insert(0, ("fault_max_slip_m", 1e3, "max cumulative\nslip [mm]"))
    ink, muted, grid = "#2b2b2a", "#6b6a64", "#e4e3de"
    fig, axes = plt.subplots(len(panels), 1, figsize=(7.5, 2.0 * len(panels) + 1.0), sharex=True)
    fig.patch.set_facecolor("#fcfcfb")
    for ax, (key, scale, label) in zip(axes, panels, strict=True):
        ax.set_facecolor("#fcfcfb")
        ends = {}
        for name, h in runs.items():
            t = h["t[s]"] / 86400.0
            ax.plot(t, h[key] * scale, color=COLORS[name], lw=2.0, label=f"caprock {name}")
            ends[name] = (t[-1], h[key][-1] * scale)
        # direct end labels; merged when the two ends would overlap
        lo, hi = ax.get_ylim()
        (t1, y1), (_, y2) = ends["L1"], ends["L2a"]
        if abs(y1 - y2) < 0.06 * (hi - lo):
            ax.annotate(
                "L1, L2a",
                (t1, 0.5 * (y1 + y2)),
                xytext=(4, 0),
                textcoords="offset points",
                color=ink,
                fontsize=8,
                va="center",
            )
        else:
            for name, (te, ye) in ends.items():
                ax.annotate(
                    name,
                    (te, ye),
                    xytext=(4, 0),
                    textcoords="offset points",
                    color=ink,
                    fontsize=8,
                    va="center",
                )
        ax.set_ylabel(label, color=muted, fontsize=8)
        ax.grid(True, color=grid, lw=0.6)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(grid)
        ax.tick_params(colors=muted, labelsize=8)
    axes[0].legend(frameon=False, fontsize=8, loc="lower right")
    axes[-1].set_xlabel("time [days]", color=muted, fontsize=8)
    title = "Example 5 (synthetic): faulted caprock, 4 cycles of +7 MPa at the reservoir face"
    if not slipped:
        title += "\n(no fault node slipped in either run)"
    fig.suptitle(title, color=ink, fontsize=10)
    fig.align_ylabels(axes)
    fig.tight_layout()
    fig.savefig(args.out / "faulted_caprock_compare.png", dpi=150)
    print("wrote", args.out / "faulted_caprock_compare.png")


if __name__ == "__main__":
    main()
