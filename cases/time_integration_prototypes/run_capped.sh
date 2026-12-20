#!/bin/sh
# run_capped.sh OUT PART CAP_SECONDS : run one proto_envelope.py part; record a stub if the wall-time cap is hit
O=$1; J=$2; T=$3
timeout $T python3 cases/time_integration_prototypes/proto_envelope.py $O $J > $O/log_$J.txt 2>&1
rc=$?
if [ $rc -eq 124 ]; then echo "{\"timeout\": true, \"cap_s\": $T}" > $O/cap_$J.json; fi
