# Porous viscoplastic cylinder under cyclic loading

A drained quarter cylinder (radius R = height H = 1, non-dimensional) of porous rock under
cyclic axial load, solved with the coupled hydro-mechanical Geosimux solver (displacement and
pore pressure, monolithic, direct solver). The question is how creep with hardening and static
recovery changes fluid expulsion and the internal state over the cycles.

- **Laws:** L0 poroelastic; L1 memoryless creep; L2 creep with hardening, no recovery;
  L3 creep with hardening and static recovery. All share the rate factor A, fixed once by a
  pilot rule so that the laws start at the same creep rate.
- **Lateral boundary:** `lat=K` rigid confining wall; `lat=T` constant lateral traction;
  `lat=T0` traction with the K0 initial state. `patch=` applies the cyclic load on a part of
  the top only.
- **Histories (`hist`):** a common history to the end of a hold (state H), then rests of
  different length (states U, M, R), then the same continuation, to attribute later
  differences to the stored state.

## Files

| File | Purpose |
| --- | --- |
| `run_cylinder.py` | 3D driver: `cyc`, `v06`, `v06b`, `col`, `t6`, `xchg`, `hist` (see its docstring for the options) |
| `cylinder_model.py` | frozen parameters and model factories (the single place for case values) |
| `inputs/frozen_A.json` | rate factor A of the original parameter set |
| `inputs/amended/frozen_A.json` | rate factor A of the amended set (`CYL_AMEND=1`: K_f = 0.5, sigma_lo = 0.010) |
| `cylinder_point.py`, `cylinder_reference_1d.py`, `cylinder_memory_point.py`, `cylinder_rest_point.py` | material-point verification, independent 1D references (NumPy/SciPy only), creep and recovery budgets, rest-history screening |
| `restart_check.py` | compares an interrupted-and-resumed run with an uninterrupted one |
| `runs/*.sh` | the run sets, in the order they were run |

## Environment variables

| Variable | Effect |
| --- | --- |
| `CYL_AMEND=1` | amended parameter set; results in `results/porous_viscoplastic_cylinder/a2/` |
| `CYL_KF`, `CYL_SLO` | other fluid bulk modulus or holding load (diagnostics; own sub-folder) |
| `CYL_PB` | back pressure (reference-state demonstration) |
| `CYL_CKPT` | wall-time checkpoint interval [s] (default 1800; 0 = off) |
| `PETSC_OPTIONS` | e.g. `-thm_snes_lag_jacobian 2` as in the production runs |

## Run sets

| Script | Runs |
| --- | --- |
| `runs/00_material_point.sh` | material-point checks and 1D references (minutes, no FEniCSx) |
| `runs/01_smoke.sh` | one short run of each driver mode |
| `runs/02_verification.sh` | column and radial benchmarks, Jacobian and state-exchange checks, time-step, mesh and rank-count convergence, linear solvers |
| `runs/03_amended_verification.sh` | the same checks with the amended parameters |
| `runs/04_pilot.sh` | four-law pilot, 20 cycles |
| `runs/05_tier1.sh` | confined cylinder, laws L0–L3, with time-step and parameter variants |
| `runs/06_patch_design.sh` | loading-patch design runs |
| `runs/07_stage2.sh` | lateral restraint and loading patches, refinements and the restart test |
| `runs/08_history_attribution.sh` | common histories and continuations from the stored states |
| `runs/09_hydrostatic_rest.sh` | hydrostatic-rest histories H, U, M, R and their ten-cycle continuations |

Continuations (`role=cont`) need the stored states of the matching `role=pre` run, so keep
the order of the scripts.
