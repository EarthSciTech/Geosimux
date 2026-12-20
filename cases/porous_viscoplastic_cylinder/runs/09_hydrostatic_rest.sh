#!/usr/bin/env bash
# Hydrostatic-rest histories in the traction-controlled configuration T0: states H, U, M and R, then ten-cycle continuations; mesh and time-step variants.
# Run from anywhere; commands run from the repository root. Every run checkpoints and resumes
# when started again with the same options and rank count; a finished run is skipped.
set -u
cd "$(dirname "$0")/../../.."
export OMP_NUM_THREADS=1
P="python3 -u cases/porous_viscoplastic_cylinder/run_cylinder.py"

CYL_AMEND=1 PETSC_OPTIONS="-thm_snes_lag_jacobian 2" mpirun -n 4 $P hist law=L3 n=3 lat=T0 restlo=0.004 hold=0.5 restu=0.5 restm=0.25 restr=1.0 cycles=1 pre=hrs_A role=pre
CYL_AMEND=1 PETSC_OPTIONS="-thm_snes_lag_jacobian 2" mpirun -n 4 $P hist law=L3 n=3 lat=T0 restlo=0.004 hold=0.5 restu=0.5 restm=0.25 restr=1.0 cycles=1 pre=hrs_A role=cont base=U
CYL_AMEND=1 PETSC_OPTIONS="-thm_snes_lag_jacobian 2" mpirun -n 4 $P hist law=L3 n=3 lat=T0 restlo=0.004 hold=0.5 restu=0.5 restm=0.25 restr=1.0 cycles=1 pre=hrs_A role=cont base=M
CYL_AMEND=1 PETSC_OPTIONS="-thm_snes_lag_jacobian 2" mpirun -n 4 $P hist law=L3 n=3 lat=T0 restlo=0.004 hold=0.5 restu=0.5 restm=0.25 restr=1.0 cycles=1 pre=hrs_A role=cont base=R
CYL_AMEND=1 PETSC_OPTIONS="-thm_snes_lag_jacobian 2" mpirun -n 4 $P hist law=L3 n=3 lat=T0 restlo=0.004 hold=0.5 restu=0.5 restm=0.25 restr=1.0 cycles=1 pre=hrs_A role=mono base=U
CYL_AMEND=1 PETSC_OPTIONS="-thm_snes_lag_jacobian 2" mpirun -n 4 $P hist law=L3 n=3 lat=T0 restlo=0.004 hold=0.5 restu=0.5 restm=0.25 restr=1.0 cycles=1 pre=hrs_B role=pre ckstep=15 halt=25
CYL_AMEND=1 PETSC_OPTIONS="-thm_snes_lag_jacobian 2" mpirun -n 4 $P hist law=L3 n=3 lat=T0 restlo=0.004 hold=0.5 restu=0.5 restm=0.25 restr=1.0 cycles=1 pre=hrs_B role=pre ckstep=15
CYL_AMEND=1 PETSC_OPTIONS="-thm_snes_lag_jacobian 2" mpirun -n 4 $P hist law=L2 n=3 lat=T0 restlo=0.004 hold=0.5 restu=0.5 restm=0.25 restr=1.0 cycles=1 pre=hrs_C role=pre
CYL_AMEND=1 PETSC_OPTIONS="-thm_snes_lag_jacobian 2" mpirun -n 4 $P hist law=L2 n=3 lat=T0 restlo=0.004 hold=0.5 restu=0.5 restm=0.25 restr=1.0 cycles=1 pre=hrs_C role=cont base=U
CYL_AMEND=1 PETSC_OPTIONS="-thm_snes_lag_jacobian 2" mpirun -n 4 $P hist law=L2 n=3 lat=T0 restlo=0.004 hold=0.5 restu=0.5 restm=0.25 restr=1.0 cycles=1 pre=hrs_C role=cont base=R
CYL_AMEND=1 PETSC_OPTIONS="-thm_snes_lag_jacobian 2" mpirun -n 4 $P hist law=L3 n=3 lat=T0 restlo=0.004 restm=5 pre=hr_L3_n3 role=pre
CYL_AMEND=1 PETSC_OPTIONS="-thm_snes_lag_jacobian 2" mpirun -n 4 $P hist law=L2 n=3 lat=T0 restlo=0.004 restm=5 pre=hr_L2_n3 role=pre
CYL_AMEND=1 PETSC_OPTIONS="-thm_snes_lag_jacobian 2" mpirun -n 4 $P hist law=L3 pre=hr_L3_n3 n=3 lat=T0 restlo=0.004 restm=5 role=cont prep=0.9 cycles=2 base=U tag=hra_L3_U
CYL_AMEND=1 PETSC_OPTIONS="-thm_snes_lag_jacobian 2" mpirun -n 4 $P hist law=L3 pre=hr_L3_n3 n=3 lat=T0 restlo=0.004 restm=5 role=cont prep=0.9 cycles=2 base=M tag=hra_L3_M
CYL_AMEND=1 PETSC_OPTIONS="-thm_snes_lag_jacobian 2" mpirun -n 4 $P hist law=L3 pre=hr_L3_n3 n=3 lat=T0 restlo=0.004 restm=5 role=cont prep=0.9 cycles=2 base=R tag=hra_L3_R
CYL_AMEND=1 PETSC_OPTIONS="-thm_snes_lag_jacobian 2" mpirun -n 4 $P hist law=L2 pre=hr_L2_n3 n=3 lat=T0 restlo=0.004 restm=5 role=cont prep=0.9 cycles=2 base=U tag=hra_L2_U
CYL_AMEND=1 PETSC_OPTIONS="-thm_snes_lag_jacobian 2" mpirun -n 4 $P hist law=L2 pre=hr_L2_n3 n=3 lat=T0 restlo=0.004 restm=5 role=cont prep=0.9 cycles=2 base=R tag=hra_L2_R
CYL_AMEND=1 PETSC_OPTIONS="-thm_snes_lag_jacobian 2" mpirun -n 4 $P hist law=L3 pre=hr_L3_n3 n=3 lat=T0 restlo=0.004 restm=5 role=cont prep=0.9 cycles=2 base=U tag=hra_L3_U_rs ckstep=50 halt=100
CYL_AMEND=1 PETSC_OPTIONS="-thm_snes_lag_jacobian 2" mpirun -n 4 $P hist law=L3 pre=hr_L3_n3 n=3 lat=T0 restlo=0.004 restm=5 role=cont prep=0.9 cycles=2 base=U tag=hra_L3_U_rs ckstep=50
CYL_AMEND=1 PETSC_OPTIONS="-thm_snes_lag_jacobian 2" mpirun -n 4 $P hist law=L0 n=3 lat=T0 restlo=0.004 hold=0.5 restu=0.5 restm=0.25 restr=1.0 cycles=1 prep=0.9 pre=hrs_L0 role=pre
CYL_AMEND=1 PETSC_OPTIONS="-thm_snes_lag_jacobian 2" mpirun -n 4 $P hist law=L0 n=3 lat=T0 restlo=0.004 hold=0.5 restu=0.5 restm=0.25 restr=1.0 cycles=1 prep=0.9 pre=hrs_L0 role=cont base=U tag=hrs_L0_U
CYL_AMEND=1 PETSC_OPTIONS="-thm_snes_lag_jacobian 2" mpirun -n 8 $P hist law=L3 n=6 lat=T0 restlo=0.004 restm=5 pre=hr_L3_n6 role=pre
CYL_AMEND=1 PETSC_OPTIONS="-thm_snes_lag_jacobian 2" mpirun -n 8 $P hist law=L2 n=6 lat=T0 restlo=0.004 restm=5 pre=hr_L2_n6 role=pre
CYL_AMEND=1 PETSC_OPTIONS="-thm_snes_lag_jacobian 2" mpirun -n 8 $P hist law=L3 n=6 lat=T0 restlo=0.004 restm=5 pre=hr_L3_n6 prep=0.9 cycles=10 role=cont base=U tag=hrc_L3_n6_U
CYL_AMEND=1 PETSC_OPTIONS="-thm_snes_lag_jacobian 2" mpirun -n 8 $P hist law=L3 n=6 lat=T0 restlo=0.004 restm=5 pre=hr_L3_n6 prep=0.9 cycles=10 role=cont base=M tag=hrc_L3_n6_M
CYL_AMEND=1 PETSC_OPTIONS="-thm_snes_lag_jacobian 2" mpirun -n 8 $P hist law=L3 n=6 lat=T0 restlo=0.004 restm=5 pre=hr_L3_n6 prep=0.9 cycles=10 role=cont base=R tag=hrc_L3_n6_R
CYL_AMEND=1 PETSC_OPTIONS="-thm_snes_lag_jacobian 2" mpirun -n 8 $P hist law=L0 n=6 lat=T0 restlo=0.004 restm=5 pre=hr_L0_n6 role=pre
CYL_AMEND=1 PETSC_OPTIONS="-thm_snes_lag_jacobian 2" mpirun -n 8 $P hist law=L0 n=6 lat=T0 restlo=0.004 restm=5 pre=hr_L0_n6 prep=0.9 cycles=10 role=cont base=U tag=hrc_L0_n6_U
CYL_AMEND=1 PETSC_OPTIONS="-thm_snes_lag_jacobian 2" mpirun -n 8 $P hist law=L2 n=6 lat=T0 restlo=0.004 restm=5 pre=hr_L2_n6 prep=0.9 cycles=10 role=cont base=U tag=hrc_L2_n6_U
CYL_AMEND=1 PETSC_OPTIONS="-thm_snes_lag_jacobian 2" mpirun -n 8 $P hist law=L2 n=6 lat=T0 restlo=0.004 restm=5 pre=hr_L2_n6 prep=0.9 cycles=10 role=cont base=R tag=hrc_L2_n6_R
CYL_AMEND=1 PETSC_OPTIONS="-thm_snes_lag_jacobian 2" mpirun -n 4 $P hist law=L3 n=3 spc=160 lat=T0 restlo=0.004 restm=5 pre=hr_L3_n3_s160 role=pre
CYL_AMEND=1 PETSC_OPTIONS="-thm_snes_lag_jacobian 2" mpirun -n 4 $P hist law=L3 n=3 spc=160 lat=T0 restlo=0.004 restm=5 pre=hr_L3_n3_s160 prep=0.9 cycles=10 role=cont base=U tag=hrc_L3_n3s_U
CYL_AMEND=1 PETSC_OPTIONS="-thm_snes_lag_jacobian 2" mpirun -n 4 $P hist law=L3 n=3 spc=160 lat=T0 restlo=0.004 restm=5 pre=hr_L3_n3_s160 prep=0.9 cycles=10 role=cont base=R tag=hrc_L3_n3s_R
CYL_AMEND=1 PETSC_OPTIONS="-thm_snes_lag_jacobian 2" mpirun -n 4 $P hist law=L3 n=3 lat=T0 restlo=0.004 restm=5 pre=hr_L3_n3 prep=0.9 cycles=10 role=cont base=U tag=hrc_L3_n3_U
CYL_AMEND=1 PETSC_OPTIONS="-thm_snes_lag_jacobian 2" mpirun -n 4 $P hist law=L3 n=3 lat=T0 restlo=0.004 restm=5 pre=hr_L3_n3 prep=0.9 cycles=10 role=cont base=M tag=hrc_L3_n3_M
CYL_AMEND=1 PETSC_OPTIONS="-thm_snes_lag_jacobian 2" mpirun -n 4 $P hist law=L3 n=3 lat=T0 restlo=0.004 restm=5 pre=hr_L3_n3 prep=0.9 cycles=10 role=cont base=R tag=hrc_L3_n3_R
CYL_AMEND=1 PETSC_OPTIONS="-thm_snes_lag_jacobian 2" mpirun -n 4 $P hist law=L0 n=3 lat=T0 restlo=0.004 restm=5 pre=hr_L0_n3 role=pre
CYL_AMEND=1 PETSC_OPTIONS="-thm_snes_lag_jacobian 2" mpirun -n 4 $P hist law=L0 n=3 lat=T0 restlo=0.004 restm=5 pre=hr_L0_n3 prep=0.9 cycles=10 role=cont base=U tag=hrc_L0_n3_U
CYL_AMEND=1 PETSC_OPTIONS="-thm_snes_lag_jacobian 2" mpirun -n 4 $P hist law=L0 n=3 spc=160 lat=T0 restlo=0.004 restm=5 pre=hr_L0_n3_s160 role=pre
CYL_AMEND=1 PETSC_OPTIONS="-thm_snes_lag_jacobian 2" mpirun -n 4 $P hist law=L0 n=3 spc=160 lat=T0 restlo=0.004 restm=5 pre=hr_L0_n3_s160 prep=0.9 cycles=10 role=cont base=U tag=hrc_L0_n3s_U
