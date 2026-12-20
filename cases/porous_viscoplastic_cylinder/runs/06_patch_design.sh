#!/usr/bin/env bash
# Loading-patch design runs for stage 2 (equilibrium, patch geometries).
# Run from anywhere; commands run from the repository root. Every run checkpoints and resumes
# when started again with the same options and rank count; a finished run is skipped.
set -u
cd "$(dirname "$0")/../../.."
export OMP_NUM_THREADS=1
P="python3 -u cases/porous_viscoplastic_cylinder/run_cylinder.py"

CYL_AMEND=1 mpirun -n 8 $P cyc law=L0 lat=T0 hold=1 n=3 cycles=1 spc=80 dump=1.0 tag=s2d_eq_T0_L0_n3
CYL_AMEND=1 mpirun -n 8 $P cyc law=L0 lat=K hold=1 n=3 cycles=1 spc=80 tag=s2d_eq_K_L0_n3
CYL_AMEND=1 mpirun -n 8 $P cyc law=L0 lat=T0 n=3 cycles=2 spc=80 dump=1.3,1.6,2.0 tag=s2d_T0_L0_n3
CYL_AMEND=1 mpirun -n 8 $P cyc law=L0 lat=K patch=0.8,0.4 n=3 cycles=2 spc=80 dump=1.3,1.6,2.0 tag=s2d_A_L0_n3
CYL_AMEND=1 mpirun -n 8 $P cyc law=L0 lat=K patch=0.9,0.45,0.5 n=3 cycles=2 spc=80 dump=1.3,1.6,2.0 tag=s2d_B_L0_n3
CYL_AMEND=1 PETSC_OPTIONS="-thm_snes_lag_jacobian 2" mpirun -n 8 $P cyc law=L1 lat=K patch=0.8,0.4 n=3 cycles=5 spc=80 dump=4.3,5.0 tag=s2d_A_L1_n3
CYL_AMEND=1 PETSC_OPTIONS="-thm_snes_lag_jacobian 2" mpirun -n 8 $P cyc law=L1 lat=K patch=0.9,0.45,0.5 n=3 cycles=5 spc=80 dump=4.3,5.0 tag=s2d_B_L1_n3
CYL_AMEND=1 PETSC_OPTIONS="-thm_snes_lag_jacobian 2" mpirun -n 8 $P cyc law=L1 lat=K hold=1 n=3 cycles=5 spc=80 dump=5.0 tag=s2d_H_L1_n3
CYL_AMEND=1 mpirun -n 8 $P cyc law=L0 lat=K patch=0.8,0.4 n=6 cycles=2 spc=80 dump=1.3,1.6,2.0 tag=s2d_A_L0_n6
CYL_AMEND=1 mpirun -n 8 $P cyc law=L0 lat=K patch=0.9,0.45,0.5 n=6 cycles=2 spc=80 dump=1.3,1.6,2.0 tag=s2d_B_L0_n6
CYL_AMEND=1 PETSC_OPTIONS="-thm_snes_lag_jacobian 2" mpirun -n 8 $P cyc law=L1 lat=K patch=0.8,0.4 n=6 cycles=5 spc=80 dump=4.3,5.0 tag=s2d_A_L1_n6
CYL_AMEND=1 PETSC_OPTIONS="-thm_snes_lag_jacobian 2" mpirun -n 8 $P cyc law=L1 lat=K patch=0.9,0.45,0.5 n=6 cycles=5 spc=80 dump=4.3,5.0 tag=s2d_B_L1_n6
CYL_AMEND=1 PETSC_OPTIONS="-thm_snes_lag_jacobian 2" mpirun -n 8 $P cyc law=L1 lat=K hold=1 n=6 cycles=5 spc=80 dump=5.0 tag=s2d_H_L1_n6
