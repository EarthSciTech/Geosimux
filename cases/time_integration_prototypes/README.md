# Time-integration prototypes (standalone)

Prototypes for long cyclic creep simulations with internal-state memory: goal-oriented step
control with a memory adjoint, and cycle acceleration (cycle jumping and implicit
cycle-envelope integration) on a coupled creep column. NumPy and SciPy only.

| Script | Usage |
| --- | --- |
| `proto_parallel_bars.py` | `python3 proto_parallel_bars.py OUT_DIR`: parallel bars sharing one global unknown; adjoint and error representation checks |
| `proto_network.py` | `python3 proto_network.py OUT_DIR [checks|refs|wp|all]`: FE-like network with a stress concentration |
| `proto_contrast.py`, `proto_sweep.py` | `python3 <script> OUT_DIR`: sharper concentration; concentration sweep |
| `proto_cycle.py` | `python3 proto_cycle.py OUT_DIR PART`, PART = `checks`, `res_<scenario>` (all cycles resolved) or `jump_<scenario>_<method>_<par>` with method `CK`, `HZ`, `GO`, `GO-p`, `GO-inst` (needs the `res_` run first) |
| `proto_envelope.py` | `python3 proto_envelope.py OUT_DIR PART`, PART = `checks`, `res_<scenario>_<K>[_2]`, `env_<scenario>_<K>_<method>_<par>` (method `IE`, `IE-GO`, `IE-GOi`, `IE-p`) or `jump_<scenario>_<K>_<method>_<par>` |
| `run_capped.sh OUT PART CAP_SECONDS` | runs one `proto_envelope.py` part with a wall-time cap |

Scenario names are the keys of `SCEN` in `proto_cycle.py` (for example `base`) and of
`scenario()` in `proto_envelope.py` (`E1`, `E2`, …). Run from the repository root, e.g.

```bash
python3 cases/time_integration_prototypes/proto_cycle.py results/time_integration_prototypes checks
python3 cases/time_integration_prototypes/proto_cycle.py results/time_integration_prototypes res_base
```
