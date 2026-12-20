# Shale fracture stage: cyclic gas injection

A hydraulic-fracture stage in a gas or oil shale reservoir (one planar fracture connected to
the well) under primary production followed by cycles of gas injection, soak and production
(huff-and-puff). The matrix creeps with a memoryless law (L1) or with hardening (L2b); the
injectant is CO₂, CH₄ or a lean or rich hydrocarbon mixture. The two-phase compositional shale
flow model of Geosimux is coupled to the mechanics, with tabulated gas properties and, for the
oil cases, gas dissolution in the oil. Illustrative parameters: a demonstration, not a
validation.

| File | Purpose |
| --- | --- |
| `gas_fracture_stage.py` | gas-shale cases: 2D cases `G1` … and mesh, time-step and injectant variants; 3D cases `T1` … |
| `oil_fracture_stage.py` | oil-shale cases with the Duvernay fluid and gas dissolution: `O1`, `O2`, `O3` and variants |
| `runs.sh` | every defined case |

```bash
python3 cases/shale_fracture_stage/gas_fracture_stage.py --list           # main cases
python3 cases/shale_fracture_stage/gas_fracture_stage.py G2 results/shale_fracture_stage
```

Each case writes `CASE.json` with the schedule-period and daily histories of the fracture and
well quantities, the run status and the solver statistics. The case definitions are the
`CASES` dictionaries at the top of the scripts.
