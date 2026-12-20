#!/usr/bin/env bash
set -u
cd "$(dirname "$0")/../.."
D=cases/cycle_averaged_flow_2d; R=results/cycle_averaged_flow_2d
mkdir -p $R
python3 -u $D/flow2d_smoke.py
NP=${NP:-2} python3 -u $D/flow2d_run.py $R null main conv sweep trim post
