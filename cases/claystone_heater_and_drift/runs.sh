#!/usr/bin/env bash
# Every heater-test and disposal-drift case.
set -u
cd "$(dirname "$0")/../.."
export OMP_NUM_THREADS=1
D=cases/claystone_heater_and_drift; R=results/claystone
mkdir -p $R/heater $R/heater3d $R/drift $R/drift3d
keys() { python3 -c "import sys; sys.path[:0] = ['src', '$D']; import $1 as m; print(' '.join(m.CASES))"; }
for c in $(keys heater_cases); do python3 -u $D/heater_cases.py $c $R/heater > $R/heater/log_$c.txt 2>&1; done
for c in $(keys heater3d); do python3 -u $D/heater3d.py $c $R/heater3d > $R/heater3d/log_$c.txt 2>&1; done
for c in $(keys heater3d_conduction); do python3 -u $D/heater3d_conduction.py $c $R/heater3d > $R/heater3d/log_$c.txt 2>&1; done
for c in $(keys drift); do python3 -u $D/drift.py $c $R/drift > $R/drift/log_$c.txt 2>&1; done
python3 -u $D/drift.py --analyse $R/drift
for c in $(keys drift3d); do mpirun -n 4 python3 -u $D/drift3d.py $c $R/drift3d --checkpoint-every 1800 >> $R/drift3d/log_$c.txt 2>&1; done
python3 -u $D/drift3d.py --analyse $R/drift3d
