#!/usr/bin/env bash
# All sst specimen runs, as run. Each run checkpoints and resumes when started again with the
# same options and rank count; a finished run is skipped. On a machine with an NVIDIA GPU and
# the GPU image, append linear=cudss to a run to use the GPU sparse direct solver.
set -u
cd "$(dirname "$0")/../.."
export OMP_NUM_THREADS=1
P="python3 -u cases/sandstone_specimen/sandstone_specimen.py"

# --- verification and smoke runs
$P run frac=F law=M1 hist=HA mesh=coarse stop=600 id=SMOKE-F1
mpirun -n 4 $P run frac=F law=M1 hist=HA mesh=coarse stop=600 id=SMOKE-F4
mpirun -n 4 $P run frac=I law=M0 hist=HA mesh=coarse stop=600 id=SMOKE-I4
$P mesh
# restart equivalence: V2a is stopped and resumed, V2b runs without interruption
$P run frac=I law=M1 hist=HB mesh=coarse inject=0 reuse=1 stop=108000 id=SST-V2a
$P run frac=I law=M1 hist=HB mesh=coarse inject=0 reuse=1 id=SST-V2a
$P run frac=I law=M1 hist=HB mesh=coarse inject=0 reuse=1 id=SST-V2b
mpirun -n 4 $P run frac=F law=M1 hist=HB mesh=coarse inject=0 reuse=1 id=SST-V3
mpirun -n 4 $P run frac=F law=M1 hist=HA mesh=coarse inject=1 reuse=1 id=SST-V4
mpirun -n 4 $P run frac=I law=M1 hist=HA mesh=coarse inject=1 reuse=1 id=SST-V4-I
# rate constants of the memoryless law from the reference path (C-REF), at 75 C and at 150 C
$P cref
$P cref tc=150

# --- primary runs
mpirun -n 4 $P run frac=F law=M0 hist=HA reuse=1
mpirun -n 4 $P run frac=F law=M0 hist=HB reuse=1
mpirun -n 4 $P run frac=F law=M1 hist=HA reuse=1
mpirun -n 4 $P run frac=F law=M1 hist=HB reuse=1
mpirun -n 4 $P run frac=I law=M0 hist=HA reuse=1
mpirun -n 4 $P run frac=I law=M0 hist=HB reuse=1
mpirun -n 4 $P run frac=I law=M1 hist=HA reuse=1
mpirun -n 4 $P run frac=I law=M1 hist=HB reuse=1

# --- mesh and time-step refinements
mpirun -n 16 $P run frac=F law=M1 hist=HB mesh=hl reuse=1
mpirun -n 4 $P run frac=F law=M0 hist=HA mesh=base dt=fine inject=1 reuse=1
mpirun -n 4 $P run frac=F law=M0 hist=HA mesh=lo dt=base inject=1 reuse=1
mpirun -n 4 $P run frac=F law=M0 hist=HB mesh=base dt=fine inject=1 reuse=1
mpirun -n 4 $P run frac=F law=M0 hist=HB mesh=lo dt=base inject=1 reuse=1
mpirun -n 4 $P run frac=F law=M1 hist=HA mesh=base dt=fine inject=1 reuse=1
mpirun -n 4 $P run frac=F law=M1 hist=HA mesh=lo dt=base inject=1 reuse=1
mpirun -n 4 $P run frac=F law=M1 hist=HB mesh=base dt=fine inject=1 reuse=1
mpirun -n 4 $P run frac=F law=M1 hist=HB mesh=lo dt=base inject=1 reuse=1
mpirun -n 4 $P run frac=I law=M0 hist=HA mesh=base dt=fine inject=1 reuse=1
mpirun -n 4 $P run frac=I law=M0 hist=HA mesh=hz dt=base inject=1 reuse=1
mpirun -n 4 $P run frac=I law=M0 hist=HB mesh=base dt=fine inject=1 reuse=1
mpirun -n 4 $P run frac=I law=M0 hist=HB mesh=hz dt=base inject=1 reuse=1
mpirun -n 4 $P run frac=I law=M1 hist=HA mesh=base dt=fine inject=1 reuse=1
mpirun -n 4 $P run frac=I law=M1 hist=HA mesh=hz dt=base inject=1 reuse=1
mpirun -n 4 $P run frac=I law=M1 hist=HB mesh=base dt=fine inject=1 reuse=1
mpirun -n 4 $P run frac=I law=M1 hist=HB mesh=hz dt=base inject=1 reuse=1
mpirun -n 6 $P run frac=I law=M0 hist=HA mesh=lo dt=base inject=1 reuse=1
mpirun -n 6 $P run frac=I law=M0 hist=HB mesh=lo dt=base inject=1 reuse=1
mpirun -n 6 $P run frac=I law=M1 hist=HA mesh=lo dt=base inject=1 reuse=1
mpirun -n 6 $P run frac=I law=M1 hist=HB mesh=lo dt=base inject=1 reuse=1

# --- continuation stress
mpirun -n 4 $P run frac=F law=M0 hist=HA mesh=base dt=base inject=1 qc=58 reuse=1
mpirun -n 4 $P run frac=F law=M0 hist=HA mesh=base dt=base inject=1 qc=75 reuse=1
mpirun -n 4 $P run frac=F law=M0 hist=HB mesh=base dt=base inject=1 qc=58 reuse=1
mpirun -n 4 $P run frac=F law=M0 hist=HB mesh=base dt=base inject=1 qc=75 reuse=1
mpirun -n 4 $P run frac=F law=M1 hist=HA mesh=base dt=base inject=1 qc=58 reuse=1
mpirun -n 4 $P run frac=F law=M1 hist=HA mesh=base dt=base inject=1 qc=75 reuse=1
mpirun -n 4 $P run frac=F law=M1 hist=HB mesh=base dt=base inject=1 qc=58 reuse=1
mpirun -n 4 $P run frac=F law=M1 hist=HB mesh=base dt=base inject=1 qc=75 reuse=1
mpirun -n 4 $P run frac=F law=M1 hist=HB mesh=base dt=fine inject=1 qc=58 reuse=1
mpirun -n 4 $P run frac=F law=M1 hist=HB mesh=base dt=fine inject=1 qc=75 reuse=1
mpirun -n 4 $P run frac=F law=M1 hist=HB mesh=lo dt=base inject=1 qc=58 reuse=1
mpirun -n 4 $P run frac=F law=M1 hist=HB mesh=lo dt=base inject=1 qc=75 reuse=1
mpirun -n 4 $P run frac=I law=M0 hist=HA mesh=base dt=base inject=1 qc=58 reuse=1
mpirun -n 8 $P run frac=I law=M0 hist=HA mesh=base dt=base inject=1 qc=75 reuse=1
mpirun -n 8 $P run frac=I law=M0 hist=HB mesh=base dt=base inject=1 qc=58 reuse=1
mpirun -n 8 $P run frac=I law=M0 hist=HB mesh=base dt=base inject=1 qc=75 reuse=1
mpirun -n 8 $P run frac=I law=M1 hist=HA mesh=base dt=base inject=1 qc=58 reuse=1
mpirun -n 8 $P run frac=I law=M1 hist=HA mesh=base dt=base inject=1 qc=75 reuse=1
mpirun -n 8 $P run frac=I law=M1 hist=HB mesh=base dt=base inject=1 qc=58 reuse=1
mpirun -n 8 $P run frac=I law=M1 hist=HB mesh=base dt=base inject=1 qc=75 reuse=1

# --- temperature (heating, cooling, frozen-temperature control q0=1)
mpirun -n 4 $P run frac=F law=M0 hist=HA mesh=base dt=base inject=1 reuse=1 heat=95 qact=main
mpirun -n 4 $P run frac=I law=M0 hist=HA mesh=base dt=base inject=1 reuse=1 heat=95 qact=main
mpirun -n 4 $P run frac=I law=M0 hist=HB mesh=base dt=base inject=1 reuse=1 heat=95 q0=1
mpirun -n 4 $P run frac=I law=M0 hist=HB mesh=base dt=base inject=1 reuse=1 heat=95 qact=sens
mpirun -n 4 $P run frac=I law=M0 hist=R0 mesh=lo tc=150 reuse=1
mpirun -n 4 $P run frac=I law=M1 hist=HA mesh=base dt=base inject=1 reuse=1 heat=95 qact=main
mpirun -n 4 $P run frac=I law=M1 hist=HA mesh=base dt=base inject=1 tc=150 reuse=1
mpirun -n 4 $P run frac=I law=M1 hist=HA mesh=lo dt=base inject=1 tc=150 reuse=1
mpirun -n 4 $P run frac=I law=M1 hist=HB mesh=base dt=base inject=1 reuse=1 heat=95 q0=1
mpirun -n 4 $P run frac=I law=M1 hist=HB mesh=base dt=base inject=1 reuse=1 heat=95 qact=sens
mpirun -n 4 $P run frac=I law=M1 hist=HB mesh=base dt=base inject=1 tc=150 reuse=1
mpirun -n 4 $P run frac=I law=M1 hist=R0 mesh=base dt=base inject=1 tc=150 reuse=1
mpirun -n 8 $P run frac=F law=M0 hist=HA mesh=base dt=base inject=1 reuse=1 heat=20 qact=cold
mpirun -n 8 $P run frac=F law=M0 hist=HB mesh=base dt=base inject=1 reuse=1 heat=20 q0=1
mpirun -n 8 $P run frac=F law=M0 hist=HB mesh=base dt=base inject=1 reuse=1 heat=20 qact=cold
mpirun -n 8 $P run frac=F law=M0 hist=HB mesh=base dt=base inject=1 reuse=1 heat=95 q0=1
mpirun -n 8 $P run frac=F law=M0 hist=HB mesh=base dt=base inject=1 reuse=1 heat=95 q0=1 stop=197100
mpirun -n 8 $P run frac=F law=M0 hist=HB mesh=base dt=base inject=1 reuse=1 heat=95 qact=sens
mpirun -n 8 $P run frac=F law=M0 hist=HB mesh=base dt=base inject=1 reuse=1 heat=95 qact=sens stop=197100
mpirun -n 8 $P run frac=F law=M1 hist=HA mesh=base dt=base inject=1 reuse=1 heat=20 qact=cold
mpirun -n 8 $P run frac=F law=M1 hist=HA mesh=base dt=base inject=1 reuse=1 heat=95 qact=main
mpirun -n 8 $P run frac=F law=M1 hist=HA mesh=base dt=base inject=1 reuse=1 heat=95 qact=main stop=197100
mpirun -n 8 $P run frac=F law=M1 hist=HB mesh=base dt=base inject=1 reuse=1 heat=20 q0=1
mpirun -n 8 $P run frac=F law=M1 hist=HB mesh=base dt=base inject=1 reuse=1 heat=20 qact=cold
mpirun -n 8 $P run frac=F law=M1 hist=HB mesh=base dt=base inject=1 reuse=1 heat=95 q0=1
mpirun -n 8 $P run frac=F law=M1 hist=HB mesh=base dt=base inject=1 reuse=1 heat=95 q0=1 stop=197100
mpirun -n 8 $P run frac=F law=M1 hist=HB mesh=base dt=base inject=1 reuse=1 heat=95 qact=sens
mpirun -n 8 $P run frac=F law=M1 hist=HB mesh=base dt=base inject=1 reuse=1 heat=95 qact=sens stop=197100
mpirun -n 8 $P run frac=I law=M0 hist=HA mesh=base dt=base inject=1 reuse=1 heat=20 qact=cold
mpirun -n 8 $P run frac=I law=M0 hist=HB mesh=base dt=base inject=1 reuse=1 heat=20 q0=1
mpirun -n 8 $P run frac=I law=M0 hist=HB mesh=base dt=base inject=1 reuse=1 heat=20 qact=cold
mpirun -n 8 $P run frac=I law=M0 hist=R0 mesh=base dt=base inject=1 tc=150 reuse=1
mpirun -n 8 $P run frac=I law=M1 hist=HA mesh=base dt=base inject=1 reuse=1 heat=20 qact=cold
mpirun -n 8 $P run frac=I law=M1 hist=HB mesh=base dt=base inject=1 reuse=1 heat=20 q0=1
mpirun -n 8 $P run frac=I law=M1 hist=HB mesh=base dt=base inject=1 reuse=1 heat=20 qact=cold
mpirun -n 8 $P run frac=I law=M1 hist=HB mesh=base dt=base inject=1 reuse=1 tc=20

# --- chemistry (CO2-dependent creep-rate factor)
mpirun -n 4 $P run frac=F law=M0 hist=HB mesh=base dt=base inject=1 reuse=1 chem=0.1
mpirun -n 4 $P run frac=F law=M0 hist=HB mesh=base dt=base inject=1 reuse=1 chem=0.3
mpirun -n 4 $P run frac=F law=M0 hist=HB mesh=base dt=base inject=1 reuse=1 chem=1.5
mpirun -n 4 $P run frac=F law=M0 hist=HB mesh=base dt=base inject=1 reuse=1 chem=2.0
mpirun -n 4 $P run frac=F law=M1 hist=HB mesh=base dt=base heat=95 q0=1 inject=1 reuse=1 chem=0.3
mpirun -n 4 $P run frac=F law=M1 hist=HB mesh=base dt=base heat=95 qact=sens inject=1 reuse=1 chem=0.3
mpirun -n 4 $P run frac=F law=M1 hist=HB mesh=base dt=base heat=95 qact=sens inject=1 reuse=1 chem=0.3 chem_e=52500
mpirun -n 4 $P run frac=F law=M1 hist=HB mesh=base dt=base inject=1 reuse=1 chem=0.1
mpirun -n 4 $P run frac=F law=M1 hist=HB mesh=base dt=base inject=1 reuse=1 chem=0.3
mpirun -n 4 $P run frac=F law=M1 hist=HB mesh=base dt=base inject=1 reuse=1 chem=1.5
mpirun -n 4 $P run frac=F law=M1 hist=HB mesh=base dt=base inject=1 reuse=1 chem=2.0
mpirun -n 4 $P run frac=F law=M1 hist=HB mesh=base dt=base qc=58 inject=1 reuse=1 chem=0.3
mpirun -n 4 $P run frac=F law=M1 hist=HB mesh=base dt=base qc=75 inject=1 reuse=1 chem=0.3
mpirun -n 4 $P run frac=F law=M1 hist=HB mesh=base dt=fine inject=1 reuse=1 chem=0.1
mpirun -n 4 $P run frac=F law=M1 hist=HB mesh=lo dt=base inject=1 reuse=1 chem=0.1
mpirun -n 4 $P run frac=I law=M0 hist=HB mesh=base dt=base inject=1 reuse=1 chem=0.1
mpirun -n 4 $P run frac=I law=M0 hist=HB mesh=base dt=base inject=1 reuse=1 chem=0.3
mpirun -n 4 $P run frac=I law=M0 hist=HB mesh=base dt=base inject=1 reuse=1 chem=1.5
mpirun -n 4 $P run frac=I law=M0 hist=HB mesh=base dt=base inject=1 reuse=1 chem=2.0
mpirun -n 4 $P run frac=I law=M1 hist=HB mesh=base dt=base inject=1 reuse=1 chem=0.1
mpirun -n 4 $P run frac=I law=M1 hist=HB mesh=base dt=base inject=1 reuse=1 chem=0.3
mpirun -n 4 $P run frac=I law=M1 hist=HB mesh=base dt=base inject=1 reuse=1 chem=1.5
mpirun -n 4 $P run frac=I law=M1 hist=HB mesh=base dt=base inject=1 reuse=1 chem=2.0
mpirun -n 8 $P run frac=F law=M1 hist=HB mesh=base dt=base heat=20 q0=1 inject=1 reuse=1 chem=0.3
mpirun -n 8 $P run frac=F law=M1 hist=HB mesh=base dt=base heat=20 qact=cold inject=1 reuse=1 chem=0.3
mpirun -n 8 $P run frac=F law=M1 hist=HB mesh=base dt=base heat=20 qact=cold inject=1 reuse=1 chem=0.3 chem_e=52500
