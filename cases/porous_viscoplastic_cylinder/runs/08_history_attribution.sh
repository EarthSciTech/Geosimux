#!/usr/bin/env bash
# History attribution in the confined configuration: common histories, then continuations from the stored states U and R.
# Run from anywhere; commands run from the repository root. Every run checkpoints and resumes
# when started again with the same options and rank count; a finished run is skipped.
set -u
cd "$(dirname "$0")/../../.."
export OMP_NUM_THREADS=1
P="python3 -u cases/porous_viscoplastic_cylinder/run_cylinder.py"

CYL_AMEND=1 PETSC_OPTIONS="-thm_snes_lag_jacobian 2" mpirun -n 4 $P hist law=L3 n=3 hold=0.5 restu=0.5 restr=1.0 cycles=1 pre=t2s_A role=pre
CYL_AMEND=1 PETSC_OPTIONS="-thm_snes_lag_jacobian 2" mpirun -n 4 $P hist law=L3 n=3 hold=0.5 restu=0.5 restr=1.0 cycles=1 pre=t2s_A role=cont base=U rfrom=U
CYL_AMEND=1 PETSC_OPTIONS="-thm_snes_lag_jacobian 2" mpirun -n 4 $P hist law=L3 n=3 hold=0.5 restu=0.5 restr=1.0 cycles=1 pre=t2s_A role=cont base=R rfrom=R
CYL_AMEND=1 PETSC_OPTIONS="-thm_snes_lag_jacobian 2" mpirun -n 4 $P hist law=L3 n=3 hold=0.5 restu=0.5 restr=1.0 cycles=1 pre=t2s_A role=cont base=U rfrom=R
CYL_AMEND=1 PETSC_OPTIONS="-thm_snes_lag_jacobian 2" mpirun -n 4 $P hist law=L3 n=3 hold=0.5 restu=0.5 restr=1.0 cycles=1 pre=t2s_A role=cont base=R rfrom=U
CYL_AMEND=1 PETSC_OPTIONS="-thm_snes_lag_jacobian 2" mpirun -n 4 $P hist law=L3 n=3 hold=0.5 restu=0.5 restr=1.0 cycles=1 pre=t2s_A role=mono base=U
CYL_AMEND=1 PETSC_OPTIONS="-thm_snes_lag_jacobian 2" mpirun -n 4 $P hist law=L3 n=3 hold=0.5 restu=0.5 restr=1.0 cycles=1 pre=t2s_B role=pre ckstep=15 halt=25
CYL_AMEND=1 PETSC_OPTIONS="-thm_snes_lag_jacobian 2" mpirun -n 4 $P hist law=L3 n=3 hold=0.5 restu=0.5 restr=1.0 cycles=1 pre=t2s_B role=pre ckstep=15
CYL_AMEND=1 PETSC_OPTIONS="-thm_snes_lag_jacobian 2" mpirun -n 4 $P hist law=L2 n=3 hold=0.5 restu=0.5 restr=1.0 cycles=1 pre=t2s_C role=pre
CYL_AMEND=1 PETSC_OPTIONS="-thm_snes_lag_jacobian 2" mpirun -n 4 $P hist law=L2 n=3 hold=0.5 restu=0.5 restr=1.0 cycles=1 pre=t2s_C role=cont base=U rfrom=U
CYL_AMEND=1 PETSC_OPTIONS="-thm_snes_lag_jacobian 2" mpirun -n 4 $P hist law=L2 n=3 hold=0.5 restu=0.5 restr=1.0 cycles=1 pre=t2s_C role=cont base=R rfrom=R
CYL_AMEND=1 PETSC_OPTIONS="-thm_snes_lag_jacobian 2" mpirun -n 8 $P hist law=L2 n=6 role=pre
CYL_AMEND=1 PETSC_OPTIONS="-thm_snes_lag_jacobian 2" mpirun -n 8 $P hist law=L2 n=6 role=cont base=R rfrom=R
CYL_AMEND=1 PETSC_OPTIONS="-thm_snes_lag_jacobian 2" mpirun -n 8 $P hist law=L3 n=6 role=pre
CYL_AMEND=1 PETSC_OPTIONS="-thm_snes_lag_jacobian 2" mpirun -n 8 $P hist law=L3 n=6 role=cont base=R rfrom=R
CYL_AMEND=1 PETSC_OPTIONS="-thm_snes_lag_jacobian 2" mpirun -n 8 $P hist law=L3 n=6 role=cont base=U rfrom=U
CYL_AMEND=1 PETSC_OPTIONS="-thm_snes_lag_jacobian 2" mpirun -n 8 $P hist law=L3 n=6 role=cont base=U rfrom=R
CYL_AMEND=1 PETSC_OPTIONS="-thm_snes_lag_jacobian 2" mpirun -n 8 $P hist law=L2 n=6 role=cont base=U rfrom=U
CYL_AMEND=1 PETSC_OPTIONS="-thm_snes_lag_jacobian 2" mpirun -n 8 $P hist law=L3 n=6 role=cont base=R rfrom=U
CYL_AMEND=1 PETSC_OPTIONS="-thm_snes_lag_jacobian 2" mpirun -n 4 $P hist law=L3 n=3 role=pre
CYL_AMEND=1 PETSC_OPTIONS="-thm_snes_lag_jacobian 2" mpirun -n 4 $P hist law=L3 n=3 role=cont base=U rfrom=U
CYL_AMEND=1 PETSC_OPTIONS="-thm_snes_lag_jacobian 2" mpirun -n 4 $P hist law=L3 n=3 role=cont base=R rfrom=R
