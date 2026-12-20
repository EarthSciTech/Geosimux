"""Run and record benchmarks.

``geosimux-benchmarks [--fem | --thm | --frac] [--out DIR] [--baseline FILE] [IDS...]``

Writes one JSON file per benchmark plus ``summary.json`` (with provenance) to ``DIR``
(default ``benchmarks/results``). Exit status 1 if any benchmark fails.

Benchmark tracking (docs/02 §7.4): with ``--baseline benchmarks/results/summary.json`` each
metric is compared with the committed baseline. A pass→fail change is always fatal (it already
fails the run). A metric that moves by more than ``--drift-rtol`` is reported as drift and is
fatal only with ``--fail-on-drift``; error metrics near round-off legitimately move between
BLAS builds, so drift is a prompt to look, not proof of a regression.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from geosimux.core.provenance import collect_versions, git_commit
from geosimux.verification.benchmarks import REGISTRY, BenchmarkResult, run


def compare_to_baseline(
    results: Sequence[dict[str, Any]], baseline: dict[str, Any], drift_rtol: float
) -> list[str]:
    """Messages describing new, missing, newly failing or drifting benchmarks."""
    old = {r["benchmark_id"]: r for r in baseline.get("results", [])}
    messages: list[str] = []
    for r in results:
        bid = r["benchmark_id"]
        if bid not in old:
            messages.append(f"NEW    {bid}: no baseline entry")
            continue
        b = old[bid]
        if b["passed"] and not r["passed"]:
            messages.append(f"REGRESSION {bid}: passed in baseline, fails now")
        if b["metric"] != r["metric"]:
            messages.append(f"CHANGED {bid}: metric {b['metric']!r} -> {r['metric']!r}")
            continue
        scale = max(abs(b["value"]), abs(r["value"]), 1e-300)
        if abs(r["value"] - b["value"]) > drift_rtol * scale:
            messages.append(f"DRIFT  {bid}: {b['value']:.6e} -> {r['value']:.6e}")
    ran = {r["benchmark_id"] for r in results}
    messages += [f"MISSING {bid}: in baseline, not run" for bid in sorted(set(old) - ran)]
    return messages


def _is_root() -> bool:
    """True unless running under MPI on a rank other than 0 (files are written by rank 0)."""
    return _rank_and_size()[0] == 0


def _n_ranks() -> int:
    return _rank_and_size()[1]


def _rank_and_size() -> tuple[int, int]:
    import importlib.util

    if importlib.util.find_spec("mpi4py") is None:
        return 0, 1
    from mpi4py import MPI

    return MPI.COMM_WORLD.rank, MPI.COMM_WORLD.size


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="geosimux-benchmarks", description=__doc__)
    parser.add_argument(
        "ids",
        nargs="*",
        help=f"benchmark ids (default: all of {sorted(REGISTRY)}, or all FEM ones)",
    )
    parser.add_argument(
        "--fem",
        action="store_true",
        help="run the FEM baselines (needs FEniCSx); default output benchmarks/results_fem",
    )
    parser.add_argument(
        "--thm",
        action="store_true",
        help="run the coupled THM-creep benchmarks B-24 … B-41 (needs FEniCSx); "
        "default output benchmarks/results_thm",
    )
    parser.add_argument(
        "--frac",
        action="store_true",
        help="run the fracture/fault interface benchmarks F-00 … F-12 (needs FEniCSx); "
        "default output benchmarks/results_frac",
    )
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument(
        "--fem-output",
        type=Path,
        default=None,
        help="with --fem: also write fields, diagnostics, state and manifests (B-05, B-08, B-09)",
    )
    parser.add_argument("--baseline", type=Path, default=None, help="summary.json to compare with")
    parser.add_argument("--drift-rtol", type=float, default=1e-6)
    parser.add_argument("--fail-on-drift", action="store_true")
    args = parser.parse_args(argv)
    baseline = json.loads(args.baseline.read_text(encoding="utf-8")) if args.baseline else None
    runner: Callable[[str], BenchmarkResult]
    if args.frac:
        from geosimux.verification.fracture_benchmarks import FRACTURE_REGISTRY, run_fracture

        registry, runner = FRACTURE_REGISTRY, run_fracture
        out = args.out or Path("benchmarks/results_frac")
    elif args.thm:
        from geosimux.verification.thm_benchmarks import THM_REGISTRY, run_thm

        registry, runner = THM_REGISTRY, run_thm
        out = args.out or Path("benchmarks/results_thm")
    elif args.fem:
        from geosimux.verification.fem_benchmarks import FEM_REGISTRY, run_fem

        registry = FEM_REGISTRY
        fem_output = args.fem_output

        def runner(bid: str) -> BenchmarkResult:
            return run_fem(bid, fem_output)

        out = args.out or Path("benchmarks/results_fem")
    else:
        registry, runner = REGISTRY, run
        out = args.out or Path("benchmarks/results")
    unknown = [bid for bid in args.ids if bid not in registry]
    if unknown:
        parser.error(f"unknown benchmark id(s) {unknown}; known: {sorted(registry)}")
    ids = args.ids or list(registry)
    out.mkdir(parents=True, exist_ok=True)
    results: list[dict[str, Any]] = []
    summary: dict[str, Any] = {
        "git_commit": git_commit("."),
        "versions": collect_versions(include_fenicsx=args.fem or args.thm or args.frac),
        "results": results,
    }
    failed = 0
    root = _is_root()
    for bid in ids:
        result = runner(bid)
        failed += not result.passed
        if root:
            (out / f"{bid}.json").write_text(json.dumps(result.to_dict(), indent=2, default=float))
        results.append(
            {
                k: getattr(result, k)
                for k in ("benchmark_id", "metric", "value", "tolerance", "passed")
            }
        )
        status = "PASS" if result.passed else "FAIL"
        print(  # every rank prints (MPI runs: identical lines)
            f"{status}  {bid:6s} {result.title}: {result.metric} = {result.value:.3e} "
            f"(tol {result.tolerance:.1e})"
        )
    if root:
        summary["mpi_ranks"] = _n_ranks()
        (out / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
    print(f"{len(ids) - failed}/{len(ids)} benchmarks passed -> {out}")
    drift = False
    if baseline is not None:
        messages = compare_to_baseline(results, baseline, args.drift_rtol)
        for m in messages:
            print(m)
        if not messages:
            print(f"no change against baseline {args.baseline} (rtol {args.drift_rtol:g})")
        drift = any(m.startswith(("DRIFT", "CHANGED")) for m in messages)
    return 1 if failed or (drift and args.fail_on_drift) else 0


if __name__ == "__main__":
    raise SystemExit(main())
