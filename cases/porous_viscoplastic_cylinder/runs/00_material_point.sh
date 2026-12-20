#!/usr/bin/env bash
# Material-point verification and the independent 1D references (NumPy and SciPy; no FEniCSx
# needed). Without CYL_AMEND: the original parameter set; with CYL_AMEND=1: the amended set.
# cylinder_point.py re-derives the rate factor A by the pilot rule and writes it to
# results/.../point/frozen_A.json; compare it with inputs/frozen_A.json (the 3D runs read inputs/).
set -u
cd "$(dirname "$0")/../../.."
export OMP_NUM_THREADS=1
D=cases/porous_viscoplastic_cylinder

python3 -u $D/cylinder_point.py
python3 -u $D/cylinder_reference_1d.py radial
python3 -u $D/cylinder_reference_1d.py column
python3 -u $D/cylinder_memory_point.py
CYL_AMEND=1 python3 -u $D/cylinder_point.py
CYL_AMEND=1 python3 -u $D/cylinder_reference_1d.py column
CYL_AMEND=1 python3 -u $D/cylinder_memory_point.py
mkdir -p results/porous_viscoplastic_cylinder/point/a2
CYL_AMEND=1 python3 -u $D/cylinder_rest_point.py results/porous_viscoplastic_cylinder/point/a2/rest_point.json
CYL_AMEND=1 python3 -u $D/cylinder_rest_point.py results/porous_viscoplastic_cylinder/point/a2/rest_point_prep.json prep=0.9
