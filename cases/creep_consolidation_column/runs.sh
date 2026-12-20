#!/usr/bin/env bash
set -u
cd "$(dirname "$0")/../.."
D=cases/creep_consolidation_column; R=results/creep_consolidation_column
mkdir -p $R
python3 -u $D/column_verify.py $R/verify.json
python3 -u $D/column_point.py $R/point.json
python3 -u $D/column_run.py $R/runs base conv tau duty kappa mk tcyc
python3 -u $D/column_twin.py $R/twin.json
python3 -u $D/column_checks.py $R/checks.json
python3 -u $D/column_checks2.py $R/checks2.json
