"""Comparison with laboratory tests, dataset B: derived tables from the Bleurswiller archive.

Source: Jefferd et al. (2025), NERC EDS National Geoscience Data Centre,
doi:10.5285/164834e4-efda-44c7-9bd2-aa0641482227 (semi-processed CSV, 1 Hz). The original files
are not modified. For every test the columns seconds, stress, strain, porevolchange, ems,
porositychange, porepressure and confiningPressure are block-averaged (mean) over ``BLOCK``
seconds and written to ``<out>/<test>.npz`` together with the constant-stress stages found by
the rule below. Units are those of the archive (stress in MPa, strain in per cent; see the
report for the unit check).

Stage rule (fixed before any fit): a creep stage is a maximal run of blocks whose stress stays
within ``TOL`` MPa of the run's median and that lasts at least ``MIN_DUR`` seconds.

Usage: python cases/creep_test_comparisons/prep_b.py <extracted dir> <out dir>
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

BLOCK, TOL, MIN_DUR = 60, 1.0, 3600.0
COLS = ["seconds", "stress", "strain", "porevolchange", "ems", "porositychange", "porepressure",
        "confiningPressure", "samplevolume"]


def stages(t: np.ndarray, s: np.ndarray) -> list[tuple[int, int, float]]:
    out, i, n = [], 0, len(s)
    while i < n:
        j = i + 1
        while j < n and abs(s[j] - np.median(s[i:j])) <= TOL:
            j += 1 if j - i < 50 else max(1, (j - i) // 50)
            j = min(j, n)
            if abs(s[j - 1] - np.median(s[i:j])) > TOL:
                while abs(s[j - 1] - np.median(s[i:j - 1])) > TOL:
                    j -= 1
                break
        if t[j - 1] - t[i] >= MIN_DUR and np.median(s[i:j]) > 5.0:
            out.append((i, j, float(np.median(s[i:j]))))
        i = j
    return out


def main(src: Path, dst: Path) -> None:
    dst.mkdir(parents=True, exist_ok=True)
    summary = {}
    for f in sorted(src.glob("SS*data.csv")):
        df = pd.read_csv(f, usecols=COLS)
        n_raw = len(df)
        dt = np.diff(df["seconds"].to_numpy())
        g = df.groupby(np.arange(n_raw) // BLOCK).mean()
        a = {c: g[c].to_numpy() for c in COLS}
        st = stages(a["seconds"], a["stress"])
        np.savez_compressed(dst / (f.stem.replace("data", "") + ".npz"), stages=np.array(st), **a)
        summary[f.stem] = {
            "rows": n_raw, "duration_h": float(df["seconds"].iloc[-1] / 3600.0),
            "dt_median_s": float(np.median(dt)), "dt_max_s": float(dt.max()), "nan_rows": int(df.isna().any(axis=1).sum()),
            "stress_max": float(df["stress"].max()), "strain_max": float(df["strain"].max()),
            "ems_range": [float(df["ems"].min()), float(df["ems"].max())],
            "pp_median": float(df["porepressure"].median()), "pc_median": float(df["confiningPressure"].median()),
            "samplevolume": float(df["samplevolume"].iloc[0]),
            "stages": [{"t0_h": float(a["seconds"][i] / 3600), "dur_h": float((a["seconds"][j - 1] - a["seconds"][i]) / 3600),
                        "stress": q, "strain0": float(a["strain"][i]), "strain1": float(a["strain"][j - 1]),
                        "dporo": float(a["porositychange"][j - 1] - a["porositychange"][i])} for i, j, q in st],
        }
        print(f.stem, n_raw, [(round(x["stress"], 1), round(x["dur_h"], 1)) for x in summary[f.stem]["stages"]], flush=True)
    (dst / "summary.json").write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
