"""Compare Example 7 runs (180-day dwell, then 6 cycles; caprock L0, L1, L2a).

Usage::

    geosimux-thm configs/fem3d/faulted_caprock_dwell_L0.yaml  --out build/ex7_L0
    geosimux-thm configs/fem3d/faulted_caprock_dwell_L1.yaml  --out build/ex7_L1
    geosimux-thm configs/fem3d/faulted_caprock_dwell_L2a.yaml --out build/ex7_L2a
    python examples/fem3d/faulted_caprock_dwell_compare.py \\
        L0=build/ex7_L0 L1=build/ex7_L1 L2a=build/ex7_L2a --out build/ex7_compare

Writes ``dwell.csv`` (state at the end of the dwell), ``cycles.csv`` (per-cycle measures),
``decision.json`` (the decision rule applied to the runs) and
``faulted_caprock_dwell.png``. With the no-injection controls (labels ``L1c`` and ``L2ac``) it also
evaluates the cycle-induced increments (run minus control).
Synthetic materials: a demonstration, not a site prediction.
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

DWELL = 180 * 86400.0
CYCLE = 20 * 86400.0
N_CYCLES = 6
COLORS = {"L1": "#2a78d6", "L2a": "#eb6834", "L0": "#1baf7a"}


def _at(h: dict[str, np.ndarray], key: str, t: float) -> float:
    """Value at the last history row with time ≤ t (rows are written at accepted steps)."""
    i = int(np.searchsorted(h["t[s]"], t + 1e-6, side="right")) - 1
    return float(h[key][max(i, 0)])


def dwell_summary(h: dict[str, np.ndarray]) -> dict[str, float]:
    t = h["t[s]"]
    sel = t <= DWELL + 1e-6
    out = {
        "tendency_caprock_end": _at(h, "tendency_fault_caprock", DWELL),
        "tendency_reservoir_end": _at(h, "tendency_fault_reservoir", DWELL),
        "tendency_caprock_change_last_30d": _at(h, "tendency_fault_caprock", DWELL)
        - _at(h, "tendency_fault_caprock", DWELL - 30 * 86400.0),
        "creep_strain_caprock_end": _at(h, "max_equivalent_creep_strain_caprock", DWELL),
        "R_caprock_end_MPa": _at(h, "max_R_st_Pa_caprock", DWELL) / 1e6,
        "R_caprock_peak_dwell_MPa": float(np.nanmax(h["max_R_st_Pa_caprock"][sel]) / 1e6),
        "fault_slip_during_dwell_m": _at(h, "fault_max_slip_m", DWELL),
        "top_uz_end_mm": _at(h, "top_uz_m", DWELL) * 1e3,
    }
    return out


def per_cycle(h: dict[str, np.ndarray]) -> list[dict[str, float]]:
    rows = []
    t = h["t[s]"]
    for k in range(N_CYCLES):
        t0, t1 = DWELL + k * CYCLE, DWELL + (k + 1) * CYCLE
        sel = (t > t0 + 1e-6) & (t <= t1 + 1e-6)

        def inc(key: str, t0: float = t0, t1: float = t1) -> float:
            return _at(h, key, t1) - _at(h, key, t0)

        mean_key = "mean_equivalent_creep_strain_caprock"
        rows.append(
            {
                "cycle": k + 1,
                "creep_strain_increment": inc("max_equivalent_creep_strain_caprock"),
                "mean_creep_strain_increment": inc(mean_key) if mean_key in h else float("nan"),
                "R_end_MPa": _at(h, "max_R_st_Pa_caprock", t1) / 1e6,
                "slip_increment_max_m": inc("fault_max_slip_m"),
                "slip_increment_caprock_node_m": inc("slip_fault_caprock_m"),
                "slip_increment_reservoir_node_m": inc("slip_fault_reservoir_m"),
                "top_uz_change_mm": inc("top_uz_m") * 1e3,
                "peak_p_fault_caprock_MPa": float(np.nanmax(h["p_fault_caprock_Pa"][sel]) / 1e6),
                "max_transmissivity_m3": float(np.nanmax(h["fault_max_transmissivity_m3"][sel])),
                "max_fraction_slipping": float(np.nanmax(h["fault_fraction_slip"][sel])),
            }
        )
    return rows


def decide(ratios: list[float]) -> str:
    """applied to r_k for k = 2 … 6."""
    r = np.asarray(ratios)
    if np.any(~np.isfinite(r)):
        return "inconclusive (undefined ratio: zero increment in L1)"
    if np.all(r <= 0.9) and np.all(np.diff(r) <= 0.0):
        return "supported"
    if np.all((r > 0.9) & (r < 1.1)):
        return "not supported (no effect)"
    if np.any(r >= 1.1):
        return "contradicted"
    return "inconclusive"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("runs", nargs="+", help="LABEL=run_directory")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    runs = {}
    for spec in args.runs:
        label, _, path = spec.partition("=")
        runs[label] = read_history(Path(path))

    dwell = {name: dwell_summary(h) for name, h in runs.items()}
    cycles = {name: per_cycle(h) for name, h in runs.items()}
    with open(args.out / "dwell.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["caprock", *next(iter(dwell.values()))])
        w.writeheader()
        for name, d in dwell.items():
            w.writerow({"caprock": name, **d})
    with open(args.out / "cycles.csv", "w", newline="", encoding="utf-8") as fh:
        first = next(iter(cycles.values()))[0]
        w = csv.DictWriter(fh, fieldnames=["caprock", *first])
        w.writeheader()
        for name, rows in cycles.items():
            for r in rows:
                w.writerow({"caprock": name, **r})

    decision: dict[str, object] = {"dwell": dwell}
    if all(k in cycles for k in ("L1", "L2a", "L1c", "L2ac")):
        # cycle-induced increments = cycled run − its no-injection control
        induced: dict[str, dict[str, list[float]]] = {}
        for run, ctrl in (("L1", "L1c"), ("L2a", "L2ac")):
            induced[run] = {
                key: [a[key] - b[key] for a, b in zip(cycles[run], cycles[ctrl], strict=True)]
                for key in (
                    "mean_creep_strain_increment",
                    "slip_increment_max_m",
                    "top_uz_change_mm",
                )
            }

        def ratio(key: str) -> list[float]:
            a, b = induced["L1"][key][1:], induced["L2a"][key][1:]
            return [y / x if x != 0.0 else float("nan") for x, y in zip(a, b, strict=True)]

        decision["amended"] = {
            "cycle_induced": induced,
            "H2_ratios_mean_creep_cycles_2_6": ratio("mean_creep_strain_increment"),
            "H2": decide(ratio("mean_creep_strain_increment")),
            "H3_ratios_slip_cycles_2_6": ratio("slip_increment_max_m"),
            "H3": decide(ratio("slip_increment_max_m")),
            "ratios_top_uz_cycles_2_6": ratio("top_uz_change_mm"),
            "top_uz": decide(ratio("top_uz_change_mm")),
        }
    if "L1" in cycles and "L2a" in cycles:
        c1, c2 = cycles["L1"], cycles["L2a"]

        def ratios(key: str) -> list[float]:
            out = []
            for a, b in zip(c1[1:], c2[1:], strict=True):
                out.append(b[key] / a[key] if a[key] != 0.0 else float("nan"))
            return out

        r_creep = ratios("creep_strain_increment")
        r_slip = ratios("slip_increment_max_m")
        d1, d2 = dwell["L1"], dwell["L2a"]
        h1 = bool(
            abs(d1["tendency_caprock_end"] - d2["tendency_caprock_end"]) <= 0.02
            and d2["R_caprock_end_MPa"] <= 0.25 * d2["R_caprock_peak_dwell_MPa"]
        )
        decision |= {
            "H1_similar_start": h1,
            "H2_ratios_creep_cycles_2_6": r_creep,
            "H2": decide(r_creep),
            "H3_ratios_slip_cycles_2_6": r_slip,
            "H3": decide(r_slip),
        }
    (args.out / "decision.json").write_text(json.dumps(decision, indent=1), encoding="utf-8")
    print(json.dumps(decision, indent=1))

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    panels = [
        ("max_equivalent_creep_strain_caprock", 1e3, "max creep strain,\ncaprock [10⁻³]"),
        ("max_R_st_Pa_caprock", 1e-6, "caprock hardness\nR [MPa]"),
        ("fault_max_slip_m", 1e3, "max cumulative\nfault slip [mm]"),
        ("tendency_fault_caprock", 1.0, "slip tendency,\ncaprock node [–]"),
        ("p_fault_caprock_Pa", 1e-6, "fault pressure,\ncaprock point [MPa]"),
        ("top_uz_m", 1e3, "mean top\ndisplacement u_z [mm]"),
    ]
    ink, muted, grid = "#2b2b2a", "#6b6a64", "#e4e3de"
    fig, axes = plt.subplots(len(panels), 1, figsize=(7.5, 1.8 * len(panels) + 1.0), sharex=True)
    fig.patch.set_facecolor("#fcfcfb")
    for ax, (key, scale, label) in zip(axes, panels, strict=True):
        ax.set_facecolor("#fcfcfb")
        for name, h in runs.items():
            if key not in h:
                continue
            base = name[:-1] if name.endswith("c") and name[:-1] in COLORS else name
            control = base != name
            ax.plot(
                h["t[s]"] / 86400.0,
                h[key] * scale,
                color=COLORS.get(base, ink),
                lw=1.2 if control else 1.6,
                ls="--" if control else "-",
                label=f"caprock {base}, no injection" if control else f"caprock {name}",
            )
        ax.axvline(DWELL / 86400.0, color=muted, lw=0.8, ls="--")
        ax.set_ylabel(label, color=muted, fontsize=8)
        ax.grid(True, color=grid, lw=0.6)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(grid)
        ax.tick_params(colors=muted, labelsize=8)
    axes[0].legend(frameon=False, fontsize=8, loc="upper left")
    axes[-1].set_xlabel("time [days] (dashed: end of the 180-day dwell)", color=muted, fontsize=8)
    fig.suptitle(
        "Example 7 (synthetic): 180-day dwell, then 6 cycles of +7 MPa", color=ink, fontsize=10
    )
    fig.align_ylabels(axes)
    fig.tight_layout()
    fig.savefig(args.out / "faulted_caprock_dwell.png", dpi=150)
    print("wrote", args.out / "faulted_caprock_dwell.png")


if __name__ == "__main__":
    main()
