# Cases

Each folder is a complete case set: the driver scripts, the frozen input settings and the
run scripts that reproduce every run of the set. Run everything from the repository root.

| Folder | What it is | Needs |
| --- | --- | --- |
| `porous_viscoplastic_cylinder/` | 3D quarter cylinder of porous viscoplastic rock under cyclic axial load; laws L0–L3 (poroelastic, memoryless creep, creep with hardening, creep with hardening and static recovery); confined and traction-controlled lateral boundaries; history attribution and hydrostatic-rest histories | FEniCSx (Docker image) |
| `sandstone_specimen/` | 3D intact and axially split sandstone specimens, CO₂–brine coreflood at elevated temperature, memoryless against history-dependent creep, with temperature, continuation-stress and CO₂-chemistry blocks | FEniCSx |
| `rock_salt_specimen/` | 3D intact and split rock-salt specimens with brine and H₂ in the split, steady-state against full Munson–Dawson creep | FEniCSx |
| `creep_test_comparisons/` | material-point comparisons with published laboratory creep and relaxation tests on sandstone (datasets downloaded by the user) | NumPy, SciPy, openpyxl |
| `creep_consolidation_column/` | standalone 1D creep–consolidation–solute column | NumPy, SciPy |
| `cycle_averaged_flow_2d/` | standalone 2D cycle-averaged flow with creep memory | NumPy, SciPy |
| `observable_memory/` | how well creep-hardening memory can be identified from observations (material point and coupled column) | NumPy, SciPy |
| `time_integration_prototypes/` | prototypes of goal-oriented time stepping and cycle acceleration for creep with memory | NumPy, SciPy |
| `passive_solute_screening/` | 1D radial passive-solute transport on the hydrostatic-rest histories of the cylinder | FEniCSx |
| `shale_fracture_stage/` | hydraulic-fracture stage in gas and oil shale under cyclic gas injection (huff-and-puff), 2D and 3D | FEniCSx |
| `salt_cavern/` | cyclic hydrogen storage in a salt cavern, axisymmetric and 3D (row of caverns), Munson–Dawson salt | FEniCSx |
| `claystone_heater_and_drift/` | Mont Terri HE-D heater test (axisymmetric and 3D with bedding anisotropy) and heated disposal drifts (2D and 3D) in clay host rock | FEniCSx |

## Running

The FEniCSx cases run in the project Docker image (see `docs/INSTALL.md`):

```bash
docker build -f docker/Dockerfile -t geosimux:dev .
docker run --rm -it -v "$PWD":/work -w /work geosimux:dev bash
python3 -m pip install --no-deps --no-build-isolation --editable .
bash cases/porous_viscoplastic_cylinder/runs/01_smoke.sh
```

- Every FEniCSx case writes its records under `results/<folder>/` (git-ignored): one JSON
  record per run with the inputs, rank count, mesh and time-step levels, solver diagnostics,
  wall time and the balance and admissibility checks; partial records are written while it
  runs.
- Every run checkpoints periodically (two checkpoint slots and a marker). Starting the same
  command again resumes an unfinished run and skips a finished one. Resume with the same
  number of MPI ranks.
- Each run script lists the runs with the MPI rank counts they were run with. Use
  `OMP_NUM_THREADS=1` (the scripts set it). The scripts run sequentially; on a larger
  machine you can run several commands of a script at the same time.
- The full sets are large. Start with the smoke and verification scripts.
