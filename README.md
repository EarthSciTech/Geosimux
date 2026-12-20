# Geosimux

Geosimux is an open-source framework for coupled thermo-hydro-mechanical-chemical (THM-C)
simulation of subsurface rock. The current release is a Python finite element code built on
FEniCSx (DOLFINx 0.11), PETSc and Gmsh. It focuses on continuous and cyclic creep in intact and
fractured rock, with two-way coupling between deformation, multiphase fluid flow, heat
transport and fluid chemistry.

Geosimux is being developed into a general simulator of coupled processes for the
subsurface: oil and gas, CO₂ storage, underground energy storage, geothermal energy,
groundwater and radioactive-waste disposal. A C++ core is planned for later releases.

Release 2026.1.0.

## What it does

- **Constitutive models at the integration points**, with implicit integration and consistent
  tangents: thermoelasticity (L0), Norton–Perzyna creep (L1), creep with isotropic hardening
  and static recovery (L2a, L2b), creep with kinematic hardening (L3a, L3b), Munson–Dawson
  salt creep, elasto-plastic and creep–plastic models, damage. Every model plugs into the
  same interface and the same state commit/rollback, so models can be swapped without
  changing the finite element problem.
- **Coupled THM finite element solver**: a monolithic displacement–pressure–temperature
  problem in 2D, axisymmetric or 3D, with adaptive time steps and rollback, heterogeneous
  and anisotropic regions, initial in-situ states, resolved wells, mass and energy balances,
  checkpoint/restart and MPI.
- **Faults and fractures**: zero-thickness interfaces (Heaviside enrichment), contact,
  Coulomb friction and dilation, fracture flow with separate mechanical and hydraulic
  apertures, fracture–matrix exchange.
- **Two-phase and compositional flow** (brine, CO₂, H₂, CH₄ mixtures) in a cell-centred
  finite-volume model coupled to the mechanical problem, with thermal mode, gas
  dissolution, capillarity and liquid disappearance.
- **Verification**: material-point checks, analytical benchmarks (Terzaghi, Mandel, Cryer,
  Lamé, heat conduction and others), manufactured solutions and coupled benchmarks, run
  through `geosimux-benchmarks` and compared with the committed baselines in `benchmarks/`.

All material files under `configs/materials/` marked *synthetic* are illustrative values,
not properties of any real rock.

## Install

**Downloads for Windows, Linux and macOS** are attached to each
[release](https://github.com/EarthSciTech/Geosimux/releases): the Linux and macOS packages
install the full stack into their own folder (`bash install.sh`); the Windows package runs the
ready-made image below in Docker Desktop (`check-installation.cmd`). Each package has its own
install notes.

**Ready-made image (Windows, macOS, Linux).** With Docker installed
(Docker Desktop on Windows and macOS):

```bash
docker pull ghcr.io/earthscitech/geosimux:latest
docker run --rm -it -v "$PWD/results":/opt/geosimux/results ghcr.io/earthscitech/geosimux:latest
geosimux-check-env --strict          # inside the container
```

The image holds the full stack (FEniCSx, PETSc with MUMPS, Gmsh) and the whole repository at
`/opt/geosimux`, so the commands in `cases/*/README.md` run as written; results written to
`results/` appear in your local `results` folder. The image is built for x86-64; on Apple
silicon Macs Docker Desktop runs it through emulation (slower).

**Python package, core only (Windows, macOS, Linux).** The wheel attached to each release
installs the pure-Python core (constitutive models, material-point driver, calibration,
configuration) with `pip install geosimux-<version>-py3-none-any.whl`. The finite element layer
needs FEniCSx, which pip does not provide: use the image above, or conda-forge.

**From source.** Build the image yourself:

```bash
docker build -f docker/Dockerfile -t geosimux:dev .
docker run --rm -it -v "$PWD":/work -w /work geosimux:dev bash
python3 -m pip install --no-deps --no-build-isolation --editable .
geosimux-check-env --strict
```

conda-forge (Linux, macOS, WSL2) and other routes are described in `docs/INSTALL.md`.
On native Windows only the pure-Python core runs; use Docker or WSL2 for the finite
element layer.

## Quick start

```bash
pytest -m "not fenicsx"                       # core tests
pytest -m "fenicsx and not slow" -rs          # FEniCSx tests (in Docker or conda)
geosimux-benchmarks --out build/bench --baseline benchmarks/results/summary.json
geosimux-mp configs/cases/mp_norton_creep.yaml --out build/mp_creep        # material point
geosimux-thm configs/fem3d/cube_continuous_creep.yaml --out build/cube     # a 3D coupled run
```

## Runnable cases

`cases/` holds complete, runnable case sets with their input settings and run scripts:
3D porous viscoplastic cylinders under cyclic loading, sandstone and rock-salt specimens with
two-phase flow through a split, comparisons with published laboratory creep tests, field-scale
applications (a shale fracture stage under cyclic gas injection, hydrogen storage in a salt
cavern, a heater test and disposal drifts in claystone) and smaller standalone models. Start
with `cases/README.md`.

## Repository layout

| Path | Contents |
| --- | --- |
| `src/geosimux/` | the Python package |
| `cases/` | runnable case sets (one README per folder) |
| `configs/` | material and case YAML files (SI units) |
| `examples/` | material-point and 3D example scripts |
| `benchmarks/` | committed verification baselines |
| `data/` | fluid-property tables and digitised published data used by the models |
| `tools/` | property-table generators and helper scripts |
| `tests/` | unit, verification and FEniCSx tests |
| `docker/` | Docker images (CPU; optional GPU image) |
| `docs/01_mathematical_specification.md` | governing equations, constitutive family, thermodynamics, integration, weak forms |
| `docs/02_software_architecture.md` | package design, interfaces, state handling, outputs |
| `docs/INSTALL.md` | installation and verification steps |

## Units and conventions

SI base units throughout (Pa, m, s, K, kg, mol). Stress and strain are tension-positive;
pore pressure is compression-positive.

## Licence

MIT, see `LICENSE`.

## Developer

Amirsaman Rezaeyan

## Citation

How to cite:

Amirsaman Rezaeyan, 2026, Geosimux v.2026.1.0. https://github.com/EarthSciTech/Geosimux
