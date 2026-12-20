#!/usr/bin/env bash
# Tier 1: confined cylinder (K), laws L0 to L3, 20 cycles, with time-step and mobility variants.
# Run from anywhere; commands run from the repository root. Every run checkpoints and resumes
# when started again with the same options and rank count; a finished run is skipped.
set -u
cd "$(dirname "$0")/../../.."
export OMP_NUM_THREADS=1
P="python3 -u cases/porous_viscoplastic_cylinder/run_cylinder.py"

CYL_AMEND=1 PETSC_OPTIONS="-thm_snes_lag_jacobian 2" mpirun -n 8 $P cyc law=L2 lat=K n=6 spc=160 cycles=20 dump=19.5,19.6,20.0 tag=t1_L2_n6_s160
CYL_AMEND=1 mpirun -n 8 $P cyc law=L0 lat=K n=6 spc=80 kap=1/3 cycles=20 dump=19.5,19.6,20.0 tag=t1x_L0_kap13
CYL_AMEND=1 PETSC_OPTIONS="-thm_snes_lag_jacobian 2" mpirun -n 8 $P cyc law=L1 lat=K n=6 spc=80 kap=1/3 cycles=20 dump=19.5,19.6,20.0 tag=t1x_L1_kap13
CYL_AMEND=1 PETSC_OPTIONS="-thm_snes_lag_jacobian 2" mpirun -n 8 $P cyc law=L3 lat=K n=6 spc=160 cycles=20 dump=19.5,19.6,20.0 tag=t1_L3_n6_s160
CYL_AMEND=1 mpirun -n 8 $P cyc law=L0 lat=K n=6 spc=80 kap=3 cycles=20 dump=19.5,19.6,20.0 tag=t1x_L0_kap3
CYL_AMEND=1 PETSC_OPTIONS="-thm_snes_lag_jacobian 2" mpirun -n 8 $P cyc law=L1 lat=K n=6 spc=80 kap=3 cycles=20 dump=19.5,19.6,20.0 tag=t1x_L1_kap3
CYL_AMEND=1 mpirun -n 8 $P cyc law=L0 lat=K n=3 spc=80 cycles=20 tag=t1x_L0_n3
CYL_AMEND=1 PETSC_OPTIONS="-thm_snes_lag_jacobian 2" mpirun -n 8 $P cyc law=L2 lat=K n=3 spc=80 cycles=20 dump=19.5,19.6,20.0 tag=t1_L2_n3
CYL_AMEND=1 PETSC_OPTIONS="-thm_snes_lag_jacobian 2" mpirun -n 8 $P cyc law=L3 lat=K n=3 spc=80 cycles=20 dump=19.5,19.6,20.0 tag=t1_L3_n3
CYL_AMEND=1 PETSC_OPTIONS="-thm_snes_lag_jacobian 2" mpirun -n 8 $P cyc law=L1 lat=K n=6 spc=80 cont=1 cycles=20 dump=19.5,19.6,20.0 tag=t1_L1_cont
CYL_AMEND=1 PETSC_OPTIONS="-thm_snes_lag_jacobian 2" mpirun -n 8 $P cyc law=L2 lat=K n=6 spc=80 cont=1 cycles=20 dump=19.5,19.6,20.0 tag=t1_L2_cont
CYL_AMEND=1 PETSC_OPTIONS="-thm_snes_lag_jacobian 2" mpirun -n 8 $P cyc law=L3 lat=K n=6 spc=80 kap=1/3 cycles=20 dump=19.5,19.6,20.0 tag=t1_L3_kap13
CYL_AMEND=1 PETSC_OPTIONS="-thm_snes_lag_jacobian 2" mpirun -n 8 $P cyc law=L3 lat=K n=6 spc=80 cont=1 cycles=20 dump=19.5,19.6,20.0 tag=t1_L3_cont
CYL_AMEND=1 PETSC_OPTIONS="-thm_snes_lag_jacobian 2" mpirun -n 8 $P cyc law=L3 lat=K n=6 spc=80 tau=1/10 cycles=20 dump=19.5,19.6,20.0 tag=t1_L3_tau01
CYL_AMEND=1 PETSC_OPTIONS="-thm_snes_lag_jacobian 2" mpirun -n 8 $P cyc law=L2 lat=K n=6 spc=80 kap=3 cycles=20 dump=19.5,19.6,20.0 tag=t1_L2_kap3
CYL_AMEND=1 PETSC_OPTIONS="-thm_snes_lag_jacobian 2" mpirun -n 8 $P cyc law=L3 lat=K n=6 spc=80 tau=10 cycles=20 dump=19.5,19.6,20.0 tag=t1_L3_tau10
CYL_AMEND=1 PETSC_OPTIONS="-thm_snes_lag_jacobian 2" mpirun -n 8 $P cyc law=L2 lat=K n=6 spc=80 kap=1/3 cycles=20 dump=19.5,19.6,20.0 tag=t1_L2_kap13
CYL_AMEND=1 PETSC_OPTIONS="-thm_snes_lag_jacobian 2" mpirun -n 8 $P cyc law=L3 lat=K n=6 spc=80 kap=3 cycles=20 dump=19.5,19.6,20.0 tag=t1_L3_kap3
CYL_AMEND=1 PETSC_OPTIONS="-thm_snes_lag_jacobian 2" mpirun -n 20 $P cyc law=L2 lat=K n=12 spc=80 cycles=20 dump=20.0 tag=t1_L2_n12
CYL_AMEND=1 PETSC_OPTIONS="-thm_snes_lag_jacobian 2" mpirun -n 20 $P cyc law=L3 lat=K n=12 spc=80 cycles=20 dump=20.0 tag=t1_L3_n12
