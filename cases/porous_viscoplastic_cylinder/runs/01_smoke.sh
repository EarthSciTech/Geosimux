#!/usr/bin/env bash
# Short smoke runs of every driver mode (minutes).
# Run from anywhere; commands run from the repository root. Every run checkpoints and resumes
# when started again with the same options and rank count; a finished run is skipped.
set -u
cd "$(dirname "$0")/../../.."
export OMP_NUM_THREADS=1
P="python3 -u cases/porous_viscoplastic_cylinder/run_cylinder.py"

$P cyc law=L3 lat=K n=3 cycles=1 spc=10 tag=smoke_cyc c3=1
mpirun -n 4 $P cyc law=L0 lat=T n=3 cycles=1 spc=10 tag=smoke_cycT
$P col law=L1 nz=10 cycles=1 spc=10
$P xchg law=L3 n=3
$P t6 law=L3 n=3
