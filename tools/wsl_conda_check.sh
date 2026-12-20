#!/usr/bin/env bash
# Geosimux: environment check and FEniCSx tests in the conda-forge environment under WSL2
# (route A).
#
# Run from PowerShell in the repository root:
#
#     wsl bash tools/wsl_conda_check.sh
#
# What it does (logs in build/wsl_check/, one per step, plus summary.txt):
#   1. installs Miniforge into ~/miniforge3 inside WSL if it is not there (download from
#      github.com/conda-forge/miniforge, about 100 MB);
#   2. creates (or updates) the conda environment "geosimux" from environment.yml (FEniCSx
#      0.11 from conda-forge, about 1-2 GB the first time);
#   3. runs check-env --strict, the FEniCSx tests, the FEM and point benchmarks against their
#      baselines, the core suite, ruff and mypy; writes conda-linux-64.lock (docs/INSTALL.md §4).
# It changes nothing outside ~/miniforge3, the conda environment and build/wsl_check/.
set -u
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT="$ROOT/build/wsl_check"
mkdir -p "$OUT"
SUMMARY="$OUT/summary.txt"
echo "Geosimux WSL/conda check, started $(date -Is)" > "$SUMMARY"

step() {
  local name=$1; shift
  echo "== $name"
  ( "$@" ) > "$OUT/$name.log" 2>&1
  local code=$?
  echo "$name exit=$code" >> "$SUMMARY"
  echo "   exit $code"
}

MF="$HOME/miniforge3"
install_miniforge() {
  if [ -x "$MF/bin/conda" ]; then echo "Miniforge present at $MF"; return 0; fi
  local inst="/tmp/Miniforge3-Linux-$(uname -m).sh"
  curl -fsSL -o "$inst" "https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-$(uname -m).sh" &&
    bash "$inst" -b -p "$MF"
}
step 00_miniforge install_miniforge
# shellcheck disable=SC1091
source "$MF/etc/profile.d/conda.sh"

create_env() {
  cd "$ROOT" || return 1
  if conda env list | grep -q "^geosimux "; then
    conda env update -n geosimux -f environment.yml --prune
  else
    conda env create -n geosimux -f environment.yml
  fi
}
step 01_conda_env create_env
conda activate geosimux || { echo "activation failed" >> "$SUMMARY"; exit 1; }
cd "$ROOT" || exit 1

step 02_versions bash -c 'conda list | grep -Ei "dolfinx|basix|ffcx|ufl|petsc|mumps|mpich|gmsh|python " ; conda list --explicit > build/wsl_check/conda-linux-64.lock'
step 03_check_env geosimux-check-env --strict
step 04_pytest_fenicsx python -m pytest -p no:cacheprovider -m fenicsx -rs
step 05_bench_fem geosimux-benchmarks --fem --out build/wsl_check/bench_fem --baseline benchmarks/results_fem/summary.json
step 06_pytest_core python -m pytest -p no:cacheprovider -m "not fenicsx" -q
step 07_bench_point geosimux-benchmarks --out build/wsl_check/bench_point --baseline benchmarks/results/summary.json
step 08_lint_types bash -c 'ruff check src tests examples && ruff format --check src tests examples && mypy src'
echo "finished $(date -Is)" >> "$SUMMARY"
cat "$SUMMARY"
