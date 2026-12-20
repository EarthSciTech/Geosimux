"""Restart test: compare an interrupted-and-resumed run with an uninterrupted one.

Usage: ``python restart_check.py <uninterrupted.json> <resumed.json> <output.json>``.

Every numeric entry of every step record is compared except wall time and the Newton residual
histories. Two separate runs of the same case are not bit-identical in parallel (the direct
solver's summation order varies), so entries that are pure round-off (closure, imbalance) differ
by 100 % of themselves in any pair of runs. Differences are therefore scaled by the largest
magnitude that the same entry takes over the whole run, and the steps before the first resume,
which no restart can have touched, give the run-to-run noise level for comparison.

Entries whose magnitude never exceeds 1e-13 anywhere in either run (the non-dimensional physical
quantities of these problems are 1e-6 or larger) are round-off diagnostics; they are counted and
left out of the comparison.

Pass: the resumed run completed, was in fact resumed, and no scaled difference after the resume
exceeds 1e-9.
"""

from __future__ import annotations

import json
import sys

SKIP = ("wall", "residual_history")
LIMIT = 1e-9
ROUND_OFF = 1e-13


def leaves(x, pre=""):
    if isinstance(x, dict):
        for k, v in x.items():
            if k not in SKIP:
                yield from leaves(v, f"{pre}/{k}")
    elif isinstance(x, list):
        for i, v in enumerate(x):
            yield from leaves(v, f"{pre}/{i}")
    elif isinstance(x, int | float) and not isinstance(x, bool):
        yield pre, float(x)


def main() -> int:
    a, b = (json.load(open(p)) for p in sys.argv[1:3])
    ra, rb = a["records"], b["records"]
    resumed = b.get("resumed") or []
    k0 = min((r["step"] for r in resumed), default=len(rb))
    out = {"steps": [len(ra), len(rb)], "status": [a["status"], b["status"]], "resumed": resumed}
    ok = len(ra) == len(rb) and a["status"] == b["status"] == "done" and bool(resumed)
    la, lb = [dict(leaves(r)) for r in ra], [dict(leaves(r)) for r in rb]
    scale: dict[str, float] = {}
    for rows in (la, lb):
        for row in rows:
            for k, v in row.items():
                scale[k] = max(scale.get(k, 0.0), abs(v))
    worst = {"before_resume": (0.0, None), "after_resume": (0.0, None)}
    n = 0
    for i, (x, y) in enumerate(zip(la, lb, strict=False)):
        if x.keys() != y.keys():
            ok = False
            out["structure_mismatch_step"] = i + 1
            continue
        part = "before_resume" if i < k0 else "after_resume"
        for k, v in x.items():
            if scale[k] <= ROUND_OFF:
                continue
            n += 1
            d = abs(v - y[k]) / scale[k]
            if d > worst[part][0]:
                worst[part] = (d, f"step {i + 1}{k}: {v!r} against {y[k]!r}")
    out["compared"] = n
    out["round_off_entries_left_out"] = sorted(k for k, v in scale.items() if v <= ROUND_OFF)
    for part, (d, where) in worst.items():
        out[f"max_scaled_difference_{part}"] = d
        out[f"worst_{part}"] = where
    iters_equal = [r["newton"] for r in ra] == [r["newton"] for r in rb]
    out["newton_iterations_identical"] = iters_equal
    out["limit"] = LIMIT
    out["pass"] = bool(ok and iters_equal and worst["after_resume"][0] <= LIMIT)
    with open(sys.argv[3], "w") as fh:
        json.dump(out, fh, indent=1)
    print(json.dumps(out, indent=1))
    return 0 if out["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
