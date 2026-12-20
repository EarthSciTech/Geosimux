# Sandstone specimen set

Intact (`frac=I`) and axially split (`frac=F`) 3D sandstone specimens (half cylinder, radius
12.5 mm, length 52 mm) at 75 °C, 10 MPa pore pressure and 100 MPa effective confinement,
with a CO₂–brine coreflood in the continuation. The memoryless law M0 (Norton) is compared
with the history-dependent law M1 after different prior load histories (HA, HB, reference
path R0). The case uses the production two-phase compositional model (TwoPhaseFV with
thermal mode), the constitutive bridge and the Heaviside-enriched split.

## Files

| File | Purpose |
| --- | --- |
| `sandstone_specimen.py` | driver: `run`, `mesh` (mesh check), `cref` (rate constant of M0 on the reference path) |
| `chem_factor.py` | chemical creep-rate factor as a function of dissolved CO₂ and temperature |
| `inputs/SST-CREF-T150.json` | M0 rate constant for the 150 °C block (written by `cref tc=150`) |
| `runs.sh` | every run of the set, grouped: verification, primary runs, refinements, continuation stress, temperature, chemistry |

## Main options of `run`

`frac=I|F`, `law=M0|M1`, `hist=HA|HB|R0`, `mesh=base|h|hl|hz|lo|coarse`, `dt=base|fine`,
`inject=1|0`, `qc=<MPa>` (continuation stress), `tc=<°C>` (isothermal block),
`heat=<°C>` with `q0=1` (heating or cooling, frozen-temperature control), `chem=<A>`,
`chem_e=<J/mol>`, `stop=<s>`, `reuse=0|1`, `linear=lu|cudss` (GPU direct solver; needs the
GPU image), `id=<run id>`. The run ID is built from the options when `id` is not given.

Results go to `results/sandstone_specimen/`. Run from the repository root, e.g.

```bash
mpirun -n 4 python3 cases/sandstone_specimen/sandstone_specimen.py run frac=F law=M1 hist=HA mesh=coarse stop=600 id=SMOKE-F4
```
