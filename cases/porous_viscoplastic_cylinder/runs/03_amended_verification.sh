#!/usr/bin/env bash
# Verification set with the amended parameters (K_f = 0.5 and sigma_lo = 0.010).
# Run from anywhere; commands run from the repository root. Every run checkpoints and resumes
# when started again with the same options and rank count; a finished run is skipped.
set -u
cd "$(dirname "$0")/../../.."
export OMP_NUM_THREADS=1
P="python3 -u cases/porous_viscoplastic_cylinder/run_cylinder.py"

CYL_AMEND=1 mpirun -n 2 $P cyc law=L3 lat=K n=3 cycles=1 spc=10 dump=0.6 tag=smoke3
CYL_AMEND=1 $P xchg law=L3 n=3
CYL_AMEND=1 $P t6 law=L3 n=3
CYL_AMEND=1 $P t6 law=L1 n=3
CYL_AMEND=1 $P cyc law=L3 lat=K n=3 cycles=3 spc=80 c3=1 tag=v07c_L3
CYL_AMEND=1 $P cyc law=L2 lat=K n=3 cycles=3 spc=80 c3=1 tag=v07c_L2
CYL_AMEND=1 $P cyc law=L1 lat=K n=3 cycles=3 spc=80 c3=1 tag=v07c_L1
CYL_AMEND=1 CYL_PB=0.02 $P cyc law=L3 lat=K n=3 cycles=3 spc=80 c3=1 tag=v07c_L3
CYL_AMEND=1 $P cyc law=L0 lat=K n=3 cycles=10 spc=80 c3=1 tag=v07_L0_n3
CYL_AMEND=1 $P v06b lat=K n=3
CYL_AMEND=1 $P col law=L0 nz=40 spc=80 cycles=5
CYL_AMEND=1 $P col law=L0 nz=40 spc=160 cycles=5
CYL_AMEND=1 $P col law=L1 nz=40 spc=80 cycles=5
CYL_AMEND=1 $P col law=L1 nz=40 spc=160 cycles=5
CYL_AMEND=1 $P col law=L2 nz=40 spc=80 cycles=5
CYL_AMEND=1 $P col law=L2 nz=40 spc=160 cycles=5
CYL_AMEND=1 $P col law=L3 nz=40 spc=80 cycles=5
CYL_AMEND=1 $P col law=L3 nz=40 spc=160 cycles=5
CYL_AMEND=1 mpirun -n 4 $P cyc law=L0 lat=K n=3 cycles=5 spc=80 tag=tc_L0_n3_s80
CYL_AMEND=1 mpirun -n 4 $P cyc law=L0 lat=K n=3 cycles=5 spc=160 tag=tc_L0_n3_s160
CYL_AMEND=1 mpirun -n 4 $P cyc law=L2 lat=K n=3 cycles=5 spc=80 tag=tc_L2_n3_s80
CYL_AMEND=1 mpirun -n 4 $P cyc law=L2 lat=K n=3 cycles=5 spc=160 tag=tc_L2_n3_s160
CYL_AMEND=1 mpirun -n 4 $P cyc law=L3 lat=K n=3 cycles=5 spc=80 tag=tc_L3_n3_s80
CYL_AMEND=1 mpirun -n 4 $P cyc law=L3 lat=K n=3 cycles=5 spc=160 tag=tc_L3_n3_s160
CYL_AMEND=1 mpirun -n 4 $P cyc law=L3 lat=K n=3 cycles=20 spc=80 tag=mem_L3_n3
CYL_AMEND=1 mpirun -n 4 $P cyc law=L2 lat=K n=3 cycles=20 spc=80 tag=mem_L2_n3
CYL_AMEND=1 $P cyc law=L3 lat=K n=6 cycles=1 spc=80 steps=12 c3=1 tag=c3_L3_n6_serial
CYL_AMEND=1 mpirun -n 12 $P v06b lat=K n=6
CYL_AMEND=1 mpirun -n 12 $P cyc law=L3 lat=K n=6 cycles=5 spc=80 dump=0.5,0.6,0.7,1.0,4.5,4.6,4.7,5.0 tag=adm_L3_n6
CYL_AMEND=1 PETSC_OPTIONS="-thm_snes_lag_jacobian 2" mpirun -n 12 $P cyc law=L0 lat=K n=6 cycles=10 spc=80 tag=v07_L0_n6
CYL_AMEND=1 PETSC_OPTIONS="-thm_snes_lag_jacobian 2" mpirun -n 12 $P cyc law=L3 lat=K n=6 cycles=5 spc=80 dump=0.5,0.6,0.7,1.0,4.5,4.6,4.7,5.0 tag=adm_L3_n6_lag2
CYL_AMEND=1 PETSC_OPTIONS="-thm_snes_lag_jacobian 2" mpirun -n 12 $P cyc law=L2 lat=K n=6 cycles=5 spc=80 dump=0.5,0.6,0.7,1.0,4.5,4.6,4.7,5.0 tag=adm_L2_n6_lag2
CYL_AMEND=1 PETSC_OPTIONS="-thm_snes_lag_jacobian 2" mpirun -n 12 $P cyc law=L3 lat=K n=9 cycles=3 spc=80 dump=0.5,0.6,0.7,1.0,2.5,2.6,2.7,3.0 tag=adm_L3_n9_lag2
