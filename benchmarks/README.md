# Benchmark results (tracked baseline)

`benchmarks/results/` is **committed on purpose**: it is the reference against which every
later run is compared (docs/02 §7.4). It is produced by

```bash
geosimux-benchmarks --out benchmarks/results          # regenerate the baseline (make baseline)
geosimux-benchmarks --out build/benchmark-results \
    --baseline benchmarks/results/summary.json        # compare a new run (make benchmarks)
```

| File | Contents |
| --- | --- |
| `summary.json` | git commit (null outside a git checkout), package versions, and one row per benchmark: id, metric, value, tolerance, pass/fail |
| `B-xx.json` | full result: title, metric, value, tolerance, pass/fail, wall time, benchmark-specific details |

## Rules

1. **Never hand-edit** a result file. Regenerate it, review the diff, commit it together with
   the code change that caused it, and say why.
2. A pass→fail change is a regression and fails CI.
3. A metric that moves by more than the drift tolerance (default relative 1e-6) is reported
   as `DRIFT`. Error metrics near round-off (B-01a at ~1e-13) can move between BLAS builds;
   treat drift as a reason to look, not as proof of a bug.
4. The register records the **status** of each benchmark;
   this directory records the **numbers**. A benchmark counts as passed in the register only
   when its row here passes.

## Current baseline (regenerated 2026-10-20, material-point layer; FEM baseline in `results_fem/`)

| ID | Metric | Value | Tolerance |
| --- | --- | --- | --- |
| B-01a | relative error γ(t_end) | 1.03e-13 | 1e-10 |
| B-01b | relative error of Richardson-extrapolated value | 1.66e-11 | 1e-06 |
| B-01c | relative error of Richardson-extrapolated value | 3.14e-07 | 1e-06 |
| B-02 | observed order (finest pair) | 0.997 | 0.1 |
| B-03b | relative error of Richardson-extrapolated value | 9.74e-08 | 1e-06 |
| B-03c | max relative error of R_st,ss and γ̇_ss | 3.56e-13 | 1e-08 |
| B-03d | min s:Δε^cr,dev [Pa] | 958 | 0 |
| B-03d-L2 | min s:Δε^cr,dev [Pa] | 159 | 0 |
| B-04 | max relative error | 2.62e-08 | 1e-06 |
| B-04-L2 | max relative error | 8.33e-09 | 1e-06 |
| B-04-CS | max relative error | 2.19e-13 | 1e-08 |
| B-15 | checksum identical and read-only | 1 | 1 |
| B-18 | min D_int [W/m^3] | 1.61 | 0 |
| B-18-L2 | min D_int [W/m^3] | 0 | 0 |
| B-19a | relative energy imbalance, finest grid | 2.44e-05 | 0.0001 |

See for what each benchmark tests. Produced in the
development container without FEniCSx (NumPy 2.5.3, SciPy 1.18.1, Python 3.13). No FEM
benchmark (B-05 onward) has been run yet.
