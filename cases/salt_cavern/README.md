# Hydrogen storage in a salt cavern

A solution-mined salt cavern used for cyclic hydrogen storage: gas thermodynamics in the
cavern coupled to the creeping rock salt around it, with weekly, monthly, annual or
continuous operation. The salt follows the Munson–Dawson law (Reedlunn 2018, Calibration 3B)
or its steady-state member; further variants use other salt parameter sets. An integrity
monitor reports damage, dilatancy and permeability around the cavern. The cavern model itself is
`geosimux.applications.h2_salt_cavern`.

| File | Purpose |
| --- | --- |
| `cavern_cases.py` | axisymmetric cases `C-<period>-<law>` and refinements; `--analyse` summarises a results folder |
| `cavern3d.py` | 3D cases: a cavern in an infinite row of caverns, and an isolated cavern as a check against the axisymmetric model (MPI, checkpoint and resume) |
| `runs.sh` | every defined case |

```bash
python3 cases/salt_cavern/cavern_cases.py C-30-md results/salt_cavern
mpirun -n 8 python3 cases/salt_cavern/cavern3d.py C3D-md-30 results/salt_cavern/3d --checkpoint-every 1800
```

A completed 3D case is skipped and an interrupted one resumes from its last checkpoint (same
rank count).
