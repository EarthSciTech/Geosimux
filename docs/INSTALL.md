# Installing and verifying Geosimux

Version 0.1.0 (Phase 1), 2026-10-17. Pinned stack: **DOLFINx 0.11.0**, Basix 0.11, FFCx 0.11,
UFL 2026.1, PETSc/petsc4py (real, float64, with MUMPS), Gmsh 4.15, Python 3.12.

## 1. Choose a route

| Your machine | Route | Gives you |
| --- | --- | --- |
| Windows 10/11 | **A. WSL2 + conda-forge** (recommended), or B. Docker Desktop | everything |
| Linux | A. conda-forge, or B. Docker | everything |
| macOS (Apple silicon or Intel) | A. conda-forge, or B. Docker | everything |
| Windows, native Python | C. core only | material-point solver, configs, unit and verification tests; **no FEM** |

Why not native Windows for the FEM layer: the DOLFINx 0.11 installation page states that
Windows conda packages are in beta and that **PETSc and petsc4py are not available on
Windows**. Geosimux's nonlinear solver is PETSc SNES, so the FEM layer needs Linux, which WSL2
or Docker provides.

Never mix sources for the FEniCSx packages (for example conda DOLFINx with pip-installed UFL
or Basix). Their versions are locked together; a mixed install imports, then fails at form
compilation.

## 2. Route A: conda-forge (Linux, macOS, or Ubuntu under WSL2)

### 2.1 Windows only: set up WSL2

In an administrator PowerShell:

```powershell
wsl --install -d Ubuntu-24.04
```

Reboot if asked, open **Ubuntu 24.04** from the Start menu, and create your Linux user.
Your Windows project folder is visible inside Ubuntu as

```bash
/mnt/c/Users/<you>/path/to/Geosimux
```

You can work there directly. File access across the Windows–Linux boundary is slow, though,
and FEniCSx's JIT compiler writes many small files. For daily work, keep a clone in the Linux
home directory (for example `~/Geosimux`) and treat the Windows folder as the synchronised
copy.

### 2.2 Install Miniforge (conda-forge's minimal installer)

```bash
cd ~
curl -L -O "https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-$(uname)-$(uname -m).sh"
bash Miniforge3-$(uname)-$(uname -m).sh -b -p "$HOME/miniforge3"
source "$HOME/miniforge3/bin/activate"
conda init bash      # then open a new terminal
```

### 2.3 Create the environment

From the repository root:

```bash
conda env create -f environment.yml
conda activate geosimux
```

`environment.yml` installs the FEniCSx 0.11 stack, MPICH, petsc4py and python-gmsh from
conda-forge, then installs Geosimux itself in editable mode (`pip install --editable .`).

## 3. Route B: Docker (any OS with Docker)

```bash
docker build -f docker/Dockerfile -t geosimux:0.1.0 .
docker run --rm -it -v "$PWD":/work -w /work geosimux:0.1.0 bash
# inside the container:
python3 -m pip install --editable ".[test]" -q   # re-link to the mounted source
geosimux-check-env --strict
```

PowerShell uses `${PWD}` in place of `"$PWD"`. The image is built on the official
`dolfinx/dolfinx:v0.11.0` image (published 2026-06-11). Record its digest for reproducibility:

```bash
docker images --digests dolfinx/dolfinx
```

With Docker Desktop's containerd image store this listing can be empty; the digest is then in
the build log (`resolve docker.io/dolfinx/dolfinx:v0.11.0@sha256:…`). Verified digest
(2026-10-20): `sha256:2ae4bfbc0d9077268880faf04c72750528bee986c94ab223a2c159969bd56fa8`.

**Windows, one command.** With Docker Desktop running (*Engine running*), from PowerShell in
the repository root:

```powershell
powershell -ExecutionPolicy Bypass -File tools\docker_check.ps1
```

This builds the image and runs every check of §5 inside it, with logs in
`build\docker_check\`. It passed on 2026-10-20. The conda route has the
equivalent `tools\wsl_conda_check.ps1`, which needs a WSL Linux distribution
(`wsl --install -d Ubuntu-24.04`).

**VS Code devcontainer.** Open the repository in VS Code with the Dev Containers extension
installed, then run *Reopen in Container*. `.devcontainer/devcontainer.json` builds the same
image and runs `geosimux-check-env` after creation.

## 4. Freeze the solved environment (do this once, after section 5 passes)

No lock file is committed yet: the environment has not yet been solved and verified on a
machine with FEniCSx. Once `geosimux-check-env --strict` passes:

```bash
conda list --explicit > conda-linux-64.lock      # exact package URLs and hashes
docker images --digests dolfinx/dolfinx > docker-digest.txt   # Route B
```

Commit both files and record them. To recreate the identical environment
later:

```bash
conda create -n geosimux --file conda-linux-64.lock
conda activate geosimux && pip install --editable ".[dev]"
```

## 5. Verify the installation (run in this order)

Each step is also a `make` target (`make help` lists them).

| # | Command | Expected result |
| --- | --- | --- |
| 1 | `geosimux-check-env --strict` | the version table, then `PASS` for `gmsh_mesh`, `spaces`, `patch_test`, `nonlinear_snes`, `output`, then `OK`; exit 0 |
| 2 | `pytest -m "not fenicsx"` | all pass: 208 tests when this was written, including the benchmark tests, the example script and the Phase 1 experiment tests |
| 3 | `pytest -m "fenicsx and not slow" -rs` | smoke tests, 3D mesh and quadrature-mirror tests, Jacobian-reuse test, the 2D FEM baselines and the light 3D benchmarks (B-20-3D, B-22) pass; **0 skipped** (a few minutes) |
| 3b | `geosimux-benchmarks --fem --out build/bench_fem --baseline benchmarks/results_fem/summary.json` | `11/11 benchmarks passed`: 2D B-20, B-05, B-07, B-08, B-09 and 3D B-20-3D, B-21, B-22, B-23, B-10, B-10-MPI (the last runs `mpiexec -n 1` and `-n 2`); the longest step, tens of minutes |
| 3c | `geosimux-benchmarks --thm --out build/bench_thm --baseline benchmarks/results_thm/summary.json` | `18/18 benchmarks passed`: coupled THM-creep B-24 … B-41 (B-37 runs `mpiexec -n 2`); about an hour on two cores; `DRIFT` lines at round-off level are expected with MUMPS |
| 3d | `geosimux-thm configs/fem3d/cube_continuous_creep.yaml --out build/cube` | `done: 31 accepted, 0 rejected steps`; ParaView files, `history.csv`, `solver_diagnostics.json`, `manifest.json` |
| 4 | `geosimux-benchmarks --out build/bench --baseline benchmarks/results/summary.json` | `14/14 benchmarks passed`, then either `no change against baseline` or `DRIFT` lines for round-off-level metrics |
| 5 | `geosimux-mp configs/cases/mp_norton_creep.yaml --out build/mp_creep` | `61 steps accepted, 0 rejected`; writes `history.csv`, `manifest.json`, `diagnostics.jsonl` |
| 6 | `python examples/material_point/triaxial_creep_check.py` | two `PASS` lines: axial creep rate vs closed form, and identical hold rates across 5 cycles |
| 7 | `ruff check src tests examples && ruff format --check src tests examples && mypy src` | no findings |
| 8 | `geosimux-phase1 --quick --out build/phase1` | about 2 min; prints max energy-closure error ≲ 1e-3, max change under 4× step refinement ≲ 1e-2 and min D_int ≥ 0; writes CSV, figures and summary.json |

Steps 1 and 3 have so far run only in a source build without MUMPS and Gmsh (route D below), where 4/5 smoke tests and all FEM baselines pass. Running them in route A or B is
the remaining part: report the full output, and treat a failure as a defect to fix,
not as a broken installation.

## 6. Route C: native Windows, core layer only

With any Python ≥ 3.12 (python.org installer or conda):

```powershell
py -3.12 -m venv .venv
.venv\Scripts\activate
python -m pip install --editable ".[test,lint]"
pytest -m "not fenicsx"
geosimux-benchmarks --out build\bench
geosimux-mp configs\cases\mp_norton_creep.yaml --out build\mp_creep
```

`geosimux-check-env` correctly reports DOLFINx, PETSc and Gmsh as missing here (exit 1). The
FEniCSx tests skip.

## 7. Route D: source build without Docker or conda (no MUMPS, no Gmsh)

`docker/source-build.sh` records the build used for the first FEniCSx execution: every
component from GitHub, no Fortran (so SuperLU_dist replaces MUMPS), no Gmsh.
It ran once, on one Linux machine (Ubuntu 24.04, GCC 13, Python 3.13, about 1.5 h on two
cores). Use it only where routes A and B are impossible; `geosimux-check-env --strict` then
exits 1 because Gmsh is missing.

## 8. Troubleshooting

| Symptom | Likely cause | Fix |
| --- | --- | --- |
| `ERROR PETSc scalar type is complex128` | complex PETSc build active | conda: `conda install -c conda-forge "petsc=*=real*"`; Docker: use the image's default (real) environment |
| `ERROR PETSc was built without MUMPS` | minimal PETSc build | install conda-forge PETSc, or use the Docker image |
| `ImportError: libGLU.so.1` on `import gmsh` | PyPI gmsh wheel without X/GL libraries | `apt-get install libglu1-mesa libxcursor1 libxft2 libxinerama1 libxrender1 libfontconfig1` (the Dockerfile does this) |
| MPI errors at `import dolfinx` | pip-installed `mpi4py` against a different MPI | remove it (`pip uninstall mpi4py`) and use the conda-forge build |
| `WARN gmsh 4.x does not match pin 4.15.x` | different Gmsh | acceptable for development, fatal with `--strict`; install `python-gmsh=4.15` |
| `output` smoke test uses XDMF | DOLFINx built without ADIOS2 | acceptable; VTX output then falls back to XDMF (docs/02 §6) |
| FEniCSx JIT very slow on WSL2 | repository under `/mnt/c` | work in a clone under `~` (§2.1) |

## Sources

- DOLFINx 0.11 installation: https://docs.fenicsproject.org/dolfinx/v0.11.0.post0/python/installation.html
- DOLFINx release notes (0.10, 0.11 API changes): https://docs.fenicsproject.org/dolfinx/v0.11.0.post0/python/release_notes.html
- DOLFINx 0.11.0 dependency pins: https://raw.githubusercontent.com/FEniCS/dolfinx/v0.11.0/python/pyproject.toml
- Docker images: https://hub.docker.com/u/dolfinx
- conda-forge packages: https://anaconda.org/conda-forge/fenics-dolfinx, https://anaconda.org/conda-forge/python-gmsh
- Gmsh on PyPI: https://pypi.org/project/gmsh/
