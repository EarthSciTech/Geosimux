#!/usr/bin/env bash
# Stage 2: lateral restraint (T0 against K) and loading patches, laws L0 to L3, 20 cycles, with mesh and time-step refinements and a restart test.
# Run from anywhere; commands run from the repository root. Every run checkpoints and resumes
# when started again with the same options and rank count; a finished run is skipped.
set -u
cd "$(dirname "$0")/../../.."
export OMP_NUM_THREADS=1
P="python3 -u cases/porous_viscoplastic_cylinder/run_cylinder.py"

CYL_AMEND=1 PETSC_OPTIONS="-thm_snes_lag_jacobian 2" mpirun -n 8 $P cyc law=L3 lat=T0 n=3 cycles=3 spc=80 tag=s2s_T0_L3_n3
CYL_AMEND=1 PETSC_OPTIONS="-thm_snes_lag_jacobian 2" mpirun -n 8 $P cyc law=L3 lat=K patch=0.9,0.45,0.5 n=3 cycles=3 spc=80 tag=s2s_E_L3_n3
CYL_AMEND=1 PETSC_OPTIONS="-thm_snes_lag_jacobian 2" mpirun -n 8 $P cyc law=L3 lat=K patch=0.63639610306789,0.63639610306789,0.5 n=3 cycles=3 spc=80 tag=s2s_C_L3_n3
CYL_AMEND=1 PETSC_OPTIONS="-thm_snes_lag_jacobian 2" mpirun -n 8 $P cyc law=L3 lat=K patch=0.8,0.4 n=3 cycles=3 spc=80 tag=s2s_EA_L3_n3
CYL_AMEND=1 PETSC_OPTIONS="-thm_snes_lag_jacobian 2" mpirun -n 8 $P cyc law=L3 lat=K patch=0.9,0.45,0.5 n=6 cycles=1 spc=80 steps=40 tag=s2s_rt_full
CYL_AMEND=1 PETSC_OPTIONS="-thm_snes_lag_jacobian 2" mpirun -n 8 $P cyc law=L3 lat=K patch=0.9,0.45,0.5 n=6 cycles=1 spc=80 steps=40 ckstep=15 halt=25 tag=s2s_rt
CYL_AMEND=1 PETSC_OPTIONS="-thm_snes_lag_jacobian 2" mpirun -n 8 $P cyc law=L3 lat=K patch=0.9,0.45,0.5 n=6 cycles=1 spc=80 steps=40 ckstep=15 tag=s2s_rt
# restart test: the interrupted-and-resumed run against the uninterrupted one
python3 cases/porous_viscoplastic_cylinder/restart_check.py results/porous_viscoplastic_cylinder/a2/s2s_rt_full.json results/porous_viscoplastic_cylinder/a2/s2s_rt.json results/porous_viscoplastic_cylinder/a2/restart_check_s2s_rt.json
CYL_AMEND=1 mpirun -n 8 $P cyc law=L0 lat=T0 n=6 cycles=20 spc=80 dump=0.3,0.5,0.6,1.0,4.3,4.5,4.6,5.0,9.3,9.5,9.6,10.0,19.3,19.5,19.6,20.0 tag=s2_T0_L0_n6
CYL_AMEND=1 mpirun -n 8 $P cyc law=L0 lat=K patch=0.9,0.45,0.5 n=6 cycles=20 spc=80 dump=0.3,0.5,0.6,1.0,4.3,4.5,4.6,5.0,9.3,9.5,9.6,10.0,19.3,19.5,19.6,20.0 tag=s2_E_L0_n6
CYL_AMEND=1 mpirun -n 8 $P cyc law=L0 lat=K patch=0.8,0.4 n=6 cycles=20 spc=80 dump=0.3,0.5,0.6,1.0,4.3,4.5,4.6,5.0,9.3,9.5,9.6,10.0,19.3,19.5,19.6,20.0 tag=s2_EA_L0_n6
CYL_AMEND=1 PETSC_OPTIONS="-thm_snes_lag_jacobian 2" mpirun -n 8 $P cyc law=L1 lat=T0 n=6 cycles=20 spc=80 dump=0.3,0.5,0.6,1.0,4.3,4.5,4.6,5.0,9.3,9.5,9.6,10.0,19.3,19.5,19.6,20.0 tag=s2_T0_L1_n6
CYL_AMEND=1 PETSC_OPTIONS="-thm_snes_lag_jacobian 2" mpirun -n 8 $P cyc law=L2 lat=K patch=0.9,0.45,0.5 n=6 cycles=20 spc=80 dump=0.3,0.5,0.6,1.0,4.3,4.5,4.6,5.0,9.3,9.5,9.6,10.0,19.3,19.5,19.6,20.0 tag=s2_E_L2_n6
CYL_AMEND=1 PETSC_OPTIONS="-thm_snes_lag_jacobian 2" mpirun -n 8 $P cyc law=L2 lat=K patch=0.8,0.4 n=6 cycles=20 spc=80 dump=0.3,0.5,0.6,1.0,4.3,4.5,4.6,5.0,9.3,9.5,9.6,10.0,19.3,19.5,19.6,20.0 tag=s2_EA_L2_n6
CYL_AMEND=1 PETSC_OPTIONS="-thm_snes_lag_jacobian 2" mpirun -n 8 $P cyc law=L2 lat=T0 n=6 cycles=20 spc=80 dump=0.3,0.5,0.6,1.0,4.3,4.5,4.6,5.0,9.3,9.5,9.6,10.0,19.3,19.5,19.6,20.0 tag=s2_T0_L2_n6
CYL_AMEND=1 PETSC_OPTIONS="-thm_snes_lag_jacobian 2" mpirun -n 8 $P cyc law=L3 lat=K patch=0.9,0.45,0.5 n=6 cycles=20 spc=80 dump=0.3,0.5,0.6,1.0,4.3,4.5,4.6,5.0,9.3,9.5,9.6,10.0,19.3,19.5,19.6,20.0 tag=s2_E_L3_n6
CYL_AMEND=1 PETSC_OPTIONS="-thm_snes_lag_jacobian 2" mpirun -n 8 $P cyc law=L3 lat=K patch=0.8,0.4 n=6 cycles=20 spc=80 dump=0.3,0.5,0.6,1.0,4.3,4.5,4.6,5.0,9.3,9.5,9.6,10.0,19.3,19.5,19.6,20.0 tag=s2_EA_L3_n6
CYL_AMEND=1 PETSC_OPTIONS="-thm_snes_lag_jacobian 2" mpirun -n 8 $P cyc law=L3 lat=T0 n=6 cycles=20 spc=80 dump=0.3,0.5,0.6,1.0,4.3,4.5,4.6,5.0,9.3,9.5,9.6,10.0,19.3,19.5,19.6,20.0 tag=s2_T0_L3_n6
CYL_AMEND=1 mpirun -n 8 $P cyc law=L0 lat=K patch=0.63639610306789,0.63639610306789,0.5 n=6 cycles=20 spc=80 dump=0.3,0.5,0.6,1.0,4.3,4.5,4.6,5.0,9.3,9.5,9.6,10.0,19.3,19.5,19.6,20.0 tag=s2_C_L0_n6
CYL_AMEND=1 PETSC_OPTIONS="-thm_snes_lag_jacobian 2" mpirun -n 8 $P cyc law=L2 lat=K hold=1 n=6 cycles=20 spc=80 dump=0.3,0.5,0.6,1.0,4.3,4.5,4.6,5.0,9.3,9.5,9.6,10.0,19.3,19.5,19.6,20.0 tag=s2_H_L2_n6
CYL_AMEND=1 PETSC_OPTIONS="-thm_snes_lag_jacobian 2" mpirun -n 8 $P cyc law=L3 lat=K hold=1 n=6 cycles=20 spc=80 dump=0.3,0.5,0.6,1.0,4.3,4.5,4.6,5.0,9.3,9.5,9.6,10.0,19.3,19.5,19.6,20.0 tag=s2_H_L3_n6
CYL_AMEND=1 mpirun -n 8 $P cyc law=L0 lat=T0 n=3 cycles=20 spc=80 dump=0.3,0.5,0.6,1.0,4.3,4.5,4.6,5.0,9.3,9.5,9.6,10.0,19.3,19.5,19.6,20.0 tag=s2_T0_L0_n3
CYL_AMEND=1 mpirun -n 8 $P cyc law=L0 lat=K patch=0.9,0.45,0.5 n=3 cycles=20 spc=80 dump=0.3,0.5,0.6,1.0,4.3,4.5,4.6,5.0,9.3,9.5,9.6,10.0,19.3,19.5,19.6,20.0 tag=s2_E_L0_n3
CYL_AMEND=1 mpirun -n 8 $P cyc law=L0 lat=K patch=0.63639610306789,0.63639610306789,0.5 n=3 cycles=20 spc=80 dump=0.3,0.5,0.6,1.0,4.3,4.5,4.6,5.0,9.3,9.5,9.6,10.0,19.3,19.5,19.6,20.0 tag=s2_C_L0_n3
CYL_AMEND=1 PETSC_OPTIONS="-thm_snes_lag_jacobian 2" mpirun -n 8 $P cyc law=L2 lat=T0 n=3 cycles=20 spc=80 dump=0.3,0.5,0.6,1.0,4.3,4.5,4.6,5.0,9.3,9.5,9.6,10.0,19.3,19.5,19.6,20.0 tag=s2_T0_L2_n3
CYL_AMEND=1 PETSC_OPTIONS="-thm_snes_lag_jacobian 2" mpirun -n 8 $P cyc law=L2 lat=K patch=0.9,0.45,0.5 n=3 cycles=20 spc=80 dump=0.3,0.5,0.6,1.0,4.3,4.5,4.6,5.0,9.3,9.5,9.6,10.0,19.3,19.5,19.6,20.0 tag=s2_E_L2_n3
CYL_AMEND=1 PETSC_OPTIONS="-thm_snes_lag_jacobian 2" mpirun -n 8 $P cyc law=L2 lat=K patch=0.63639610306789,0.63639610306789,0.5 n=3 cycles=20 spc=80 dump=0.3,0.5,0.6,1.0,4.3,4.5,4.6,5.0,9.3,9.5,9.6,10.0,19.3,19.5,19.6,20.0 tag=s2_C_L2_n3
CYL_AMEND=1 PETSC_OPTIONS="-thm_snes_lag_jacobian 2" mpirun -n 8 $P cyc law=L3 lat=T0 n=3 cycles=20 spc=80 dump=0.3,0.5,0.6,1.0,4.3,4.5,4.6,5.0,9.3,9.5,9.6,10.0,19.3,19.5,19.6,20.0 tag=s2_T0_L3_n3
CYL_AMEND=1 PETSC_OPTIONS="-thm_snes_lag_jacobian 2" mpirun -n 8 $P cyc law=L3 lat=K patch=0.9,0.45,0.5 n=3 cycles=20 spc=80 dump=0.3,0.5,0.6,1.0,4.3,4.5,4.6,5.0,9.3,9.5,9.6,10.0,19.3,19.5,19.6,20.0 tag=s2_E_L3_n3
CYL_AMEND=1 PETSC_OPTIONS="-thm_snes_lag_jacobian 2" mpirun -n 8 $P cyc law=L3 lat=K patch=0.63639610306789,0.63639610306789,0.5 n=3 cycles=20 spc=80 dump=0.3,0.5,0.6,1.0,4.3,4.5,4.6,5.0,9.3,9.5,9.6,10.0,19.3,19.5,19.6,20.0 tag=s2_C_L3_n3
CYL_AMEND=1 PETSC_OPTIONS="-thm_snes_lag_jacobian 2" mpirun -n 8 $P cyc law=L2 lat=K hold=1 n=3 cycles=20 spc=80 dump=0.3,0.5,0.6,1.0,4.3,4.5,4.6,5.0,9.3,9.5,9.6,10.0,19.3,19.5,19.6,20.0 tag=s2_H_L2_n3
CYL_AMEND=1 PETSC_OPTIONS="-thm_snes_lag_jacobian 2" mpirun -n 8 $P cyc law=L3 lat=K hold=1 n=3 cycles=20 spc=80 dump=0.3,0.5,0.6,1.0,4.3,4.5,4.6,5.0,9.3,9.5,9.6,10.0,19.3,19.5,19.6,20.0 tag=s2_H_L3_n3
CYL_AMEND=1 mpirun -n 8 $P cyc law=L0 lat=T0 n=3 cycles=20 spc=160 dump=0.3,0.5,0.6,1.0,4.3,4.5,4.6,5.0,9.3,9.5,9.6,10.0,19.3,19.5,19.6,20.0 tag=s2_T0_L0_n3_s160
CYL_AMEND=1 mpirun -n 8 $P cyc law=L0 lat=K patch=0.9,0.45,0.5 n=3 cycles=20 spc=160 dump=0.3,0.5,0.6,1.0,4.3,4.5,4.6,5.0,9.3,9.5,9.6,10.0,19.3,19.5,19.6,20.0 tag=s2_E_L0_n3_s160
CYL_AMEND=1 PETSC_OPTIONS="-thm_snes_lag_jacobian 2" mpirun -n 8 $P cyc law=L2 lat=T0 n=3 cycles=20 spc=160 dump=0.3,0.5,0.6,1.0,4.3,4.5,4.6,5.0,9.3,9.5,9.6,10.0,19.3,19.5,19.6,20.0 tag=s2_T0_L2_n3_s160
CYL_AMEND=1 PETSC_OPTIONS="-thm_snes_lag_jacobian 2" mpirun -n 8 $P cyc law=L2 lat=K patch=0.9,0.45,0.5 n=3 cycles=20 spc=160 dump=0.3,0.5,0.6,1.0,4.3,4.5,4.6,5.0,9.3,9.5,9.6,10.0,19.3,19.5,19.6,20.0 tag=s2_E_L2_n3_s160
CYL_AMEND=1 PETSC_OPTIONS="-thm_snes_lag_jacobian 2" mpirun -n 8 $P cyc law=L3 lat=T0 n=3 cycles=20 spc=160 dump=0.3,0.5,0.6,1.0,4.3,4.5,4.6,5.0,9.3,9.5,9.6,10.0,19.3,19.5,19.6,20.0 tag=s2_T0_L3_n3_s160
CYL_AMEND=1 PETSC_OPTIONS="-thm_snes_lag_jacobian 2" mpirun -n 8 $P cyc law=L3 lat=K patch=0.9,0.45,0.5 n=3 cycles=20 spc=160 dump=0.3,0.5,0.6,1.0,4.3,4.5,4.6,5.0,9.3,9.5,9.6,10.0,19.3,19.5,19.6,20.0 tag=s2_E_L3_n3_s160
CYL_AMEND=1 PETSC_OPTIONS="-thm_snes_lag_jacobian 2" mpirun -n 8 $P cyc law=L2 lat=K patch=0.63639610306789,0.63639610306789,0.5 n=6 cycles=20 spc=80 dump=0.3,0.5,0.6,1.0,4.3,4.5,4.6,5.0,9.3,9.5,9.6,10.0,19.3,19.5,19.6,20.0 tag=s2_C_L2_n6
CYL_AMEND=1 PETSC_OPTIONS="-thm_snes_lag_jacobian 2" mpirun -n 8 $P cyc law=L3 lat=K patch=0.63639610306789,0.63639610306789,0.5 n=6 cycles=20 spc=80 dump=0.3,0.5,0.6,1.0,4.3,4.5,4.6,5.0,9.3,9.5,9.6,10.0,19.3,19.5,19.6,20.0 tag=s2_C_L3_n6
