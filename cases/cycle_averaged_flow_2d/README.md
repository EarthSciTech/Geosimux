# 2D cycle-averaged flow with creep memory (standalone)

A rectangle of creeping porous rock with cell-centred finite volumes: the local
uniaxial-strain model of the creep–consolidation column in every cell, prescribed total
vertical stress, and 2D Darcy flow with porosity-dependent permeability. Horizontal stress
redistribution is not represented. NumPy and SciPy only; imports the column model from
`cases/creep_consolidation_column`.

```bash
bash cases/cycle_averaged_flow_2d/runs.sh
```

`flow2d_smoke.py` checks the 1D limit against the column and the conservation on three
meshes; `flow2d_run.py OUTDIR [group ...]` runs the groups `null main conv sweep trim post`
(`NP` sets the number of worker processes, default 2).
