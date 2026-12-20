#!/usr/bin/env bash
# Every gas-shale and oil-shale fracture-stage case, one process per case.
set -u
cd "$(dirname "$0")/../.."
export OMP_NUM_THREADS=1
D=cases/shale_fracture_stage; R=results/shale_fracture_stage
mkdir -p $R
keys() { python3 -c "import sys; sys.path[:0] = ['src', '$D']; import $1 as m; print(' '.join(m.CASES))"; }
for c in $(keys gas_fracture_stage); do python3 -u $D/gas_fracture_stage.py $c $R > $R/log_$c.txt 2>&1; done
for c in $(keys oil_fracture_stage); do python3 -u $D/oil_fracture_stage.py $c $R > $R/log_$c.txt 2>&1; done
