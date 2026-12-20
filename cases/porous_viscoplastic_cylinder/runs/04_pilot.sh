#!/usr/bin/env bash
# Four-run pilot, laws L0 to L3, 20 cycles (amended parameters).
# Run from anywhere; commands run from the repository root. Every run checkpoints and resumes
# when started again with the same options and rank count; a finished run is skipped.
set -u
cd "$(dirname "$0")/../../.."
export OMP_NUM_THREADS=1
P="python3 -u cases/porous_viscoplastic_cylinder/run_cylinder.py"

CYL_AMEND=1 mpirun -n 8 $P cyc law=L0 lat=K n=6 cycles=20 spc=80 dump=0.5,0.6,1.0,4.5,4.6,5.0,9.5,9.6,10.0,19.5,19.6,20.0 tag=pilot_L0
CYL_AMEND=1 PETSC_OPTIONS="-thm_snes_lag_jacobian 2" mpirun -n 8 $P cyc law=L1 lat=K n=6 cycles=20 spc=80 dump=0.5,0.6,1.0,4.5,4.6,5.0,9.5,9.6,10.0,19.5,19.6,20.0 tag=pilot_L1
CYL_AMEND=1 PETSC_OPTIONS="-thm_snes_lag_jacobian 2" mpirun -n 8 $P cyc law=L2 lat=K n=6 cycles=20 spc=80 dump=0.5,0.6,1.0,4.5,4.6,5.0,9.5,9.6,10.0,19.5,19.6,20.0 tag=pilot_L2
CYL_AMEND=1 PETSC_OPTIONS="-thm_snes_lag_jacobian 2" mpirun -n 8 $P cyc law=L3 lat=K n=6 cycles=20 spc=80 dump=0.5,0.6,1.0,4.5,4.6,5.0,9.5,9.6,10.0,19.5,19.6,20.0 tag=pilot_L3
