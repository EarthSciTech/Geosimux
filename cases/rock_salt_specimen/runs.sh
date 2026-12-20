#!/usr/bin/env bash
# All salt specimen runs, as run. Each run checkpoints and resumes when started again with the
# same options and rank count; a finished run is skipped. On a machine with an NVIDIA GPU and
# the GPU image, append linear=cudss to a run to use the GPU sparse direct solver.
set -u
cd "$(dirname "$0")/../.."
export OMP_NUM_THREADS=1
P="python3 -u cases/rock_salt_specimen/rock_salt_specimen.py"

# --- verification and smoke runs
# rate factor of the memoryless law from the reference path (C-REF), on the material point
$P cref
# salt creep levels inside the two-phase model against the material point
python3 -u cases/rock_salt_specimen/salt_levels_check.py out=results/rock_salt_specimen/levels_check.json
# choice of the specimen differential stresses
python3 -u cases/rock_salt_specimen/salt_stress_select.py out=results/rock_salt_specimen/stress_select.json
# restart equivalence: V6a is stopped and resumed, V6b runs without interruption
mpirun -n 2 $P run frac=F law=M1 hist=HA mesh=coarse reuse=1 ld=1 pref=1e7 stop=4072560 id=SALT-V6a
mpirun -n 2 $P run frac=F law=M1 hist=HA mesh=coarse reuse=1 ld=1 pref=1e7 id=SALT-V6a
mpirun -n 2 $P run frac=F law=M1 hist=HA mesh=coarse reuse=1 ld=1 pref=1e7 id=SALT-V6b

# --- primary runs
mpirun -n 4 $P run frac=F law=M0 hist=HA mesh=base reuse=1 ld=1 pref=1e7 dpm=pi
mpirun -n 4 $P run frac=F law=M0 hist=HB mesh=base reuse=1 ld=1 pref=1e7 dpm=pi
mpirun -n 4 $P run frac=F law=M1 hist=HA mesh=base reuse=1 ld=1 pref=1e7 dpm=pi
mpirun -n 4 $P run frac=F law=M1 hist=HB mesh=base reuse=1 ld=1 pref=1e7 dpm=pi
mpirun -n 4 $P run frac=I law=M0 hist=HA mesh=base reuse=1 ld=1 pref=1e7 dpm=pi
mpirun -n 4 $P run frac=I law=M0 hist=HB mesh=base reuse=1 ld=1 pref=1e7 dpm=pi
mpirun -n 4 $P run frac=I law=M0 hist=R0 mesh=base reuse=1 ld=1 pref=1e7 dpm=pi
mpirun -n 4 $P run frac=I law=M1 hist=HA mesh=base reuse=1 ld=1 pref=1e7 dpm=pi
mpirun -n 4 $P run frac=I law=M1 hist=HB mesh=base reuse=1 ld=1 pref=1e7 dpm=pi
mpirun -n 4 $P run frac=I law=M1 hist=R0 mesh=base reuse=1 ld=1 pref=1e7 dpm=pi
