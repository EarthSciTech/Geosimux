# Creep–consolidation column (standalone)

A conservative 1D column of creeping porous rock, drained at one end and closed at the other,
with a passive solute. Finite volumes with porosity as the conserved unknown; the solute is
solved both in physical coordinates and in pore-volume coordinates as a cross-check.
NumPy and SciPy only; no Geosimux import.

```bash
bash cases/creep_consolidation_column/runs.sh
```

| Script | Purpose |
| --- | --- |
| `column_core.py` | the model |
| `column_verify.py` | verification V1–V6 |
| `column_point.py` | material-point tests T7 |
| `column_run.py OUTDIR [group ...]` | experiments T1–T6; groups `base conv tau duty kappa mk tcyc` |
| `column_twin.py` | twin test T4: identical fields, hidden state reset |
| `column_checks.py`, `column_checks2.py` | boundary-flushing and periodic-cell checks |
