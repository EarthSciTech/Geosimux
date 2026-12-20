# Contributing to Geosimux

Bug reports, questions and pull requests are welcome through the GitHub issue tracker.

## Scientific rules

- Present the governing equations and assumptions before substantial code. If
  `docs/01_mathematical_specification.md` does not cover a change, extend it in the same
  pull request.
- Never commit invented parameters, data or results. Synthetic materials say
  `synthetic: true` and must not be cited as rock properties.
- A new constitutive feature comes with (a) a closed-form or independent reference, (b) a
  finite-difference check of every tangent it returns and (c) a dissipation-sign check.
- Field "validation" needs observed quantities, boundary histories, geometry and material
  properties. Without all four it is a demonstration.

## Code standards

- Python ≥ 3.12; every module starts with `from __future__ import annotations`.
- `ruff format` (line length 100) and `ruff check` (configured in `pyproject.toml`);
  `pre-commit install` runs both on every commit. `mypy src` must be clean.
- NumPy-style docstrings for public functions; cite the specification equation the code
  implements (for example `spec 01 eq. G.8`).
- SI base units everywhere downstream of `geosimux.config`; stress and strain
  tension-positive, pore pressure compression-positive. Unit conversion happens only in
  `core.units` and `core.conventions`.
- No unexplained numerical constants: name them or make them configuration parameters.
- Raise the exceptions of `core.errors` (`ConfigurationError`, `UnitError`,
  `AdmissibilityError`, `LocalSolveFailure`, `StateProtocolError`).
- Constitutive updates are vectorised over integration points and never mutate committed
  state; only the step driver calls `write_trial`, `commit` and `rollback`.
- Respect the layering of `docs/02_software_architecture.md`: `core` imports nothing from
  the package, `constitutive` does not import `fem`, and only the FEniCSx-facing modules
  import `dolfinx`, `ufl`, `basix`, `petsc4py` or `gmsh` at module level.

## Tests

| Directory | What belongs there | Marker |
| --- | --- | --- |
| `tests/unit` | single-module behaviour, fast, no FEniCSx | none |
| `tests/verification` | analytical solutions, registered benchmarks, CLI and examples end to end | `benchmark` |
| `tests/fenicsx` | anything that imports DOLFINx, PETSc or Gmsh | `fenicsx` |
| `tests/mpi` | tests to run under `mpirun` | `fenicsx` |

- A bug fix comes with a test that fails before the fix.
- Justify tolerances in a comment (round-off, truncation order or discretisation step).
- Do not weaken a tolerance to make a test pass without saying why in the test and in
  `CHANGELOG.md`.

## Benchmarks

Registered benchmarks live in `geosimux.verification`. A new benchmark needs a function
returning a `BenchmarkResult`, a tolerance fixed before its first run, and a regenerated
baseline in `benchmarks/` committed with the code (see `benchmarks/README.md`).

## Commits and pull requests

One logical change per commit, with a message that says what changed and why. CI
(`.github/workflows/ci.yml`) runs lint, types, the core tests on Python 3.12 and 3.13, the
FEniCSx tests in the pinned container and the benchmarks against the baseline.
