#!/usr/bin/env bash
# Every axisymmetric and 3D salt-cavern case.
set -u
cd "$(dirname "$0")/../.."
export OMP_NUM_THREADS=1
D=cases/salt_cavern; R=results/salt_cavern
mkdir -p $R/3d
keys() { python3 -c "import sys; sys.path[:0] = ['src', '$D']; import $1 as m; print(' '.join(m.CASES))"; }
for c in $(keys cavern_cases); do python3 -u $D/cavern_cases.py $c $R --checkpoint > $R/log_$c.txt 2>&1; done
python3 -u $D/cavern_cases.py --analyse $R
for c in $(keys cavern3d); do mpirun -n 8 python3 -u $D/cavern3d.py $c $R/3d --checkpoint-every 1800 >> $R/3d/log_$c.txt 2>&1; done
python3 -u $D/cavern3d.py --analyse $R/3d $R
