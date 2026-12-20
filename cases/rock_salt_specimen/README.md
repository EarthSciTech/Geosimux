# Rock-salt specimen set

Intact and axially split 3D rock-salt specimens (half cylinder, radius 30 mm, length 120 mm)
at 60 °C and 20 MPa confinement. Prior histories HA, HB and the reference path R0 are
followed by a common 24-hour continuation with brine in the split and then H₂ injected in
pressure steps. The steady-state Munson–Dawson member (M0, rate set on the reference path)
is compared with the full Munson–Dawson law (M1). Intact salt is impermeable; the split
carries brine and H₂, and its fluid pressure acts on its faces.

## Files

| File | Purpose |
| --- | --- |
| `rock_salt_specimen.py` | driver: `run`, `cref` |
| `salt_levels_check.py` | Munson–Dawson levels inside the FEM model against the material point (unit cube) |
| `salt_stress_select.py` | the rule that selected the differential stresses (small-strain limit) |
| `inputs/SALT-CREF.json` | rate factor of M0 from the reference path |
| `runs.sh` | every run of the set |

The salt driver imports the checkpoint and restore functions of
`cases/sandstone_specimen/sandstone_specimen.py`; keep both folders together.
Options of `run` are listed in the driver's docstring; results go to
`results/rock_salt_specimen/`.
