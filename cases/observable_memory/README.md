# Observable memory (standalone)

Can the hardening memory of a creep law be identified from what a test or a monitoring
programme observes? Part 1 uses a material point (creep strain with noise, exact
sensitivities); part 2 a coupled 1D creep–consolidation column observed through its top
displacement and, optionally, the base pore pressure, with a semi-analytic modal reference.
NumPy and SciPy only.

```bash
R=results/observable_memory; mkdir -p $R
python3 -u cases/observable_memory/observable_point.py $R
python3 -u cases/observable_memory/observable_column.py $R      # all parts, or name some:
#   reference symmetry rank regime class pressure fading fit
python3 -u cases/observable_memory/observable_checks.py $R
```
