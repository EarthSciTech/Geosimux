#!/usr/bin/env bash
# Verification set with the original parameters: uniaxial column, radial benchmark, Jacobian and state-exchange checks, time-step and mesh convergence, rank counts, linear solvers and the tension diagnostics.
# Run from anywhere; commands run from the repository root. Every run checkpoints and resumes
# when started again with the same options and rank count; a finished run is skipped.
set -u
cd "$(dirname "$0")/../../.."
export OMP_NUM_THREADS=1
P="python3 -u cases/porous_viscoplastic_cylinder/run_cylinder.py"

$P col law=L0 nz=40 spc=40 cycles=5
$P col law=L0 nz=40 spc=80 cycles=5
$P col law=L1 nz=40 spc=40 cycles=5
$P col law=L1 nz=40 spc=80 cycles=5
$P col law=L2 nz=40 spc=40 cycles=5
$P col law=L2 nz=40 spc=80 cycles=5
$P col law=L3 nz=40 spc=40 cycles=5
$P col law=L3 nz=40 spc=80 cycles=5
$P col law=L3 nz=80 spc=160 cycles=5
$P t6 law=L1 n=3
$P cyc law=L1 lat=K n=3 cycles=3 spc=40 c3=1 tag=v07c_L1
$P cyc law=L2 lat=K n=3 cycles=3 spc=40 c3=1 tag=v07c_L2
$P cyc law=L3 lat=K n=3 cycles=3 spc=40 c3=1 tag=v07c_L3
$P cyc law=L0 lat=K n=3 cycles=10 spc=40 c3=1 tag=v07_L0_n3
$P v06b lat=K n=3
$P v06b lat=T n=3
mpirun -n 4 $P v06 n=3 refine=1
mpirun -n 12 $P v06 n=6 refine=1
mpirun -n 12 $P v06 n=6 refine=2
mpirun -n 12 $P v06b lat=K n=6
mpirun -n 12 $P v06b lat=T n=6
mpirun -n 12 $P cyc law=L3 lat=K n=6 cycles=1 spc=40 tag=time_L3_n6
mpirun -n 4 $P cyc law=L3 lat=K n=3 cycles=1 spc=40 tag=time_L3_n3
mpirun -n 12 $P cyc law=L0 lat=K n=6 cycles=10 spc=40 tag=v07_L0_n6
mpirun -n 12 $P cyc law=L3 lat=K n=12 cycles=1 spc=40 tag=time_L3_n12
mpirun -n 4 $P cyc law=L3 lat=K n=6 cycles=1 spc=40 tag=time_L3_n6_r4
$P cyc law=L3 lat=K n=6 cycles=1 spc=40 c3=1 tag=time_L3_n6_r1
mpirun -n 2 $P cyc law=L0 lat=K n=3 cycles=1 spc=10 dump=0.6 tag=smoke2
mpirun -n 4 $P cyc law=L0 lat=K n=3 cycles=1 spc=40 dump=0.5,0.6,0.65,0.7,0.8,1.0 tag=ten_L0_n3
mpirun -n 12 $P cyc law=L0 lat=K n=6 cycles=1 spc=40 dump=0.5,0.6,0.65,0.7,0.8,1.0 tag=ten_L0_n6
mpirun -n 12 $P cyc law=L0 lat=K n=6 cycles=1 spc=40 kf=0.5 dump=0.5,0.6,0.65,0.7,0.8,1.0 tag=ten_L0_n6_kf05
GEOSIMUX_LU_PACKAGE=superlu_dist mpirun -n 12 $P cyc law=L3 lat=K n=6 cycles=1 spc=40 tag=sol_n6_slu_r12
mpirun -n 8 $P cyc law=L3 lat=K n=6 cycles=1 spc=40 tag=sol_n6_mumps_r8
mpirun -n 2 $P cyc law=L3 lat=K n=6 cycles=1 spc=40 tag=sol_n6_mumps_r2
PETSC_OPTIONS="-thm_snes_lag_jacobian 2" mpirun -n 4 $P cyc law=L3 lat=K n=6 cycles=1 spc=40 tag=sol_n6_mumps_r4_lag2
GEOSIMUX_LU_PACKAGE=superlu_dist mpirun -n 4 $P cyc law=L3 lat=K n=6 cycles=1 spc=40 tag=sol_n6_slu_r4
CYL_KF=0.5 mpirun -n 4 $P cyc law=L0 lat=K n=3 cycles=5 spc=40 tag=tc_L0_n3_s40
CYL_KF=0.5 mpirun -n 4 $P cyc law=L0 lat=K n=3 cycles=5 spc=80 tag=tc_L0_n3_s80
CYL_KF=0.5 mpirun -n 4 $P cyc law=L0 lat=K n=3 cycles=5 spc=160 tag=tc_L0_n3_s160
CYL_KF=0.5 mpirun -n 4 $P cyc law=L2 lat=K n=3 cycles=5 spc=40 tag=tc_L2_n3_s40
CYL_KF=0.5 mpirun -n 4 $P cyc law=L2 lat=K n=3 cycles=5 spc=80 tag=tc_L2_n3_s80
CYL_KF=0.5 mpirun -n 4 $P cyc law=L2 lat=K n=3 cycles=5 spc=160 tag=tc_L2_n3_s160
CYL_KF=0.5 mpirun -n 4 $P cyc law=L3 lat=K n=3 cycles=5 spc=40 tag=tc_L3_n3_s40
CYL_KF=0.5 mpirun -n 4 $P cyc law=L3 lat=K n=3 cycles=5 spc=80 tag=tc_L3_n3_s80
CYL_KF=0.5 mpirun -n 4 $P cyc law=L3 lat=K n=3 cycles=5 spc=160 tag=tc_L3_n3_s160
CYL_KF=0.5 $P xchg law=L3 n=3
CYL_KF=0.5 $P t6 law=L3 n=3
CYL_KF=0.5 $P col law=L0 nz=40 spc=80 cycles=5
CYL_KF=0.5 $P col law=L0 nz=40 spc=160 cycles=5
CYL_KF=0.5 $P col law=L1 nz=40 spc=80 cycles=5
CYL_KF=0.5 $P col law=L1 nz=40 spc=160 cycles=5
CYL_KF=0.5 $P col law=L2 nz=40 spc=80 cycles=5
CYL_KF=0.5 $P col law=L2 nz=40 spc=160 cycles=5
CYL_KF=0.5 $P col law=L3 nz=40 spc=80 cycles=5
CYL_KF=0.5 $P col law=L3 nz=40 spc=160 cycles=5
CYL_KF=0.5 $P cyc law=L1 lat=K n=3 cycles=3 spc=80 c3=1 tag=v07c_L1
CYL_KF=0.5 $P cyc law=L2 lat=K n=3 cycles=3 spc=80 c3=1 tag=v07c_L2
CYL_KF=0.5 $P cyc law=L3 lat=K n=3 cycles=3 spc=80 c3=1 tag=v07c_L3
CYL_KF=0.5 $P cyc law=L0 lat=K n=3 cycles=10 spc=80 c3=1 tag=v07_L0_n3
CYL_KF=0.5 $P v06b lat=K n=3
CYL_KF=0.5 $P v06b lat=T n=3
CYL_KF=0.5 mpirun -n 12 $P v06 n=6 refine=1
CYL_KF=0.5 mpirun -n 12 $P v06 n=6 refine=2
CYL_KF=0.5 mpirun -n 12 $P v06b lat=K n=6
CYL_KF=0.5 mpirun -n 4 $P cyc law=L0 lat=K n=3 cycles=1 spc=80 dump=0.5,0.6,0.65,0.7,0.8,1.0 tag=ten_L0_n3
CYL_KF=0.5 mpirun -n 12 $P cyc law=L0 lat=K n=6 cycles=1 spc=80 dump=0.5,0.6,0.65,0.7,0.8,1.0 tag=tc_L0_n6_s80
CYL_KF=0.5 mpirun -n 12 $P cyc law=L0 lat=K n=6 cycles=1 spc=160 dump=0.5,0.6,0.65,0.7,0.8,1.0 tag=tc_L0_n6_s160
CYL_KF=0.5 mpirun -n 12 $P cyc law=L3 lat=K n=6 cycles=1 spc=80 dump=0.5,0.6,0.65,0.7,0.8,1.0 tag=tc_L3_n6_s80
CYL_KF=0.5 mpirun -n 12 $P cyc law=L3 lat=K n=6 cycles=1 spc=160 dump=0.5,0.6,0.65,0.7,0.8,1.0 tag=tc_L3_n6_s160
CYL_KF=0.5 $P cyc law=L3 lat=K n=6 cycles=1 spc=80 steps=12 c3=1 tag=c3_L3_n6_serial
CYL_KF=0.5 mpirun -n 12 $P cyc law=L0 lat=K n=9 cycles=1 spc=80 dump=0.5,0.6,0.65,0.7,0.8,1.0 tag=ten_L0_n9
CYL_KF=0.5 mpirun -n 12 $P cyc law=L0 lat=K n=6 cycles=10 spc=80 tag=v07_L0_n6
GEOSIMUX_LU_PACKAGE=superlu_dist mpirun -n 12 $P cyc law=L3 lat=K n=12 cycles=1 spc=40 steps=3 tag=sol_n12_slu_r12
mpirun -n 6 $P cyc law=L3 lat=K n=12 cycles=1 spc=40 steps=3 tag=sol_n12_mumps_r6
CYL_KF=0.5 CYL_SLO=0.010 mpirun -n 4 $P cyc law=L0 lat=K n=3 cycles=1 spc=80 dump=0.5,0.6,0.65,0.7,0.8,1.0 tag=ten_L0_n3
CYL_KF=0.5 CYL_SLO=0.010 mpirun -n 12 $P cyc law=L0 lat=K n=6 cycles=1 spc=80 dump=0.5,0.6,0.65,0.7,0.8,1.0 tag=ten_L0_n6
PETSC_OPTIONS="-thm_snes_lag_jacobian 2" mpirun -n 12 $P cyc law=L3 lat=K n=12 cycles=1 spc=40 steps=3 tag=sol_n12_mumps_r12_lag2
