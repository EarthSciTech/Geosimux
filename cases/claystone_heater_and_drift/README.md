# Claystone: heater test and disposal drifts

Thermo-hydro-mechanical cases for radioactive-waste disposal in clay host rock, with the
claystone material files in `configs/materials/clay/` (Opalinus Clay and Callovo-Oxfordian
claystone; levels L0, L1 and the hardening level L2bE).

| File | Purpose |
| --- | --- |
| `heater_cases.py` | the HE-D heater test at Mont Terri, axisymmetric THM with IAPWS water; geometry, history and initial state after Gens et al. (2007) |
| `heater3d.py` | the same test in 3D with bedding anisotropy (quarter model in the bedding frame) |
| `heater3d_conduction.py` | conduction-only 3D cases on the same mesh (isotropic, anisotropic, refined) |
| `drift.py` | a heated disposal drift of the Mont Terri FE experiment over 100 years (2D plane strain); `--analyse` summarises a results folder |
| `drift3d.py` | long-term 3D cell of an infinite drift array with canister heat, Callovo-Oxfordian and Opalinus Clay, two buffer variants (MPI, checkpoint and resume) |
| `runs.sh` | every defined case |

```bash
python3 cases/claystone_heater_and_drift/heater_cases.py --list
python3 cases/claystone_heater_and_drift/heater_cases.py OPA-E results/claystone
mpirun -n 4 python3 cases/claystone_heater_and_drift/drift3d.py D9-COX-L2bE results/claystone/drift3d --checkpoint-every 1800
```

The measured data used for comparison in the heater cases are the digitised values in
`data/clay/` (sources are given in each file).
