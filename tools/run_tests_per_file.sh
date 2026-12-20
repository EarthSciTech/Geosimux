#!/usr/bin/env bash
# Run the full test suite of one tree, one pytest process per test file, NPAR files in
# parallel (default 4; pytest-xdist is not in the image). Usage: run_tests_per_file.sh TREE OUT_DIR
set -u
tree=$1
out=$2
mkdir -p "$out"
: > "$out/exit_codes.txt"
cd "$tree" || exit 2
# keep the image PYTHONPATH (DOLFINx lives there) behind the tree under test
export OMP_NUM_THREADS=1 PYTHONPATH="$tree/src${PYTHONPATH:+:$PYTHONPATH}" RT_OUT="$out"
find tests -name 'test_*.py' | sort | xargs -P "${NPAR:-4}" -I{} sh -c '
  f="{}"; n=$(echo "$f" | tr / _)
  python3 -m pytest "$f" -q -p no:cacheprovider > "$RT_OUT/$n.log" 2>&1
  echo "$? $f" >> "$RT_OUT/exit_codes.txt"'
echo "files: $(wc -l < "$out/exit_codes.txt")"
